"""Attribution and ablations on previously captured, unlabelled candidate traces."""

import json
import math
from statistics import mean

from researchx.neural import fused_order, search_order

from .metrics import metrics
from .qasper import ROOT, load
from .summary import interval
from .trace_search import COUNT, RUN, save


def variants(logits, locations):
    """Global, pre-specified grid. Reweight the hybrid prior against raw relevance."""
    # Fix membership at display cutoffs; test only how evidence is ordered.
    old = fused_order(logits[:16])
    tail16 = list(range(len(old), len(logits)))
    for boost in (0, 2, 4):
        head = set(old[:5])
        reordered = sorted(
            old[:10],
            key=lambda i: logits[i] - math.log1p(i) + boost * (i in head),
            reverse=True,
        )
        lead = sorted(
            reordered[:5], key=lambda i: logits[i] - math.log1p(i), reverse=True
        )
        yield f"promote_{boost}", lead + reordered[5:] + old[10:] + tail16
    for weight in (0, 0.5, 1, 2):
        first = sorted(
            old[:5], key=lambda i: logits[i] - weight * math.log1p(i), reverse=True
        )
        yield f"lead_{weight}", first + old[5:] + tail16
    for weight in (0, 0.5, 1, 2):
        local = []
        for start in range(0, len(old), 5):
            local.extend(
                sorted(
                    old[start : start + 5],
                    key=lambda i: logits[i] - weight * math.log1p(i),
                    reverse=True,
                )
            )
        yield f"bands_{weight}", local + list(range(len(old), len(logits)))
    for size in (16, 32):
        head = logits[:size]
        tail = list(range(len(head), len(logits)))
        yield f"rrf{size}", fused_order(head) + tail
        for weight in (0, 0.5, 1, 2, 4):
            yield (
                f"score{size}_{weight}",
                sorted(
                    range(len(head)),
                    key=lambda i: head[i] - weight * math.log1p(i),
                    reverse=True,
                )
                + tail,
            )
    # Check whether reinforcing nearby passages helps or simply rewards repetition.
    for weight in (0.5, 1, 2):
        prior = [value - weight * math.log1p(i) for i, value in enumerate(logits)]
        nearby = [
            max(
                (
                    max(0, prior[j] + 5) / abs(page - other_page)
                    for j, (other, other_page) in enumerate(locations)
                    if paper == other and 1 <= abs(page - other_page) <= 2
                ),
                default=0,
            )
            for paper, page in locations
        ]
        yield (
            f"neighbor_{weight}",
            sorted(
                range(len(logits)),
                key=lambda i: prior[i] + 0.3 * nearby[i],
                reverse=True,
            ),
        )


def read(start, stop):
    papers = load(COUNT)
    rows = []
    for group in range(start, stop, 4):
        trace = json.loads((RUN / f"trace-{group}.json").read_text())
        scores = json.loads((RUN / f"logits-{group}.json").read_text())
        corpus = {int(i): tuple(doc[:2]) for i, doc in trace["corpus"].items()}
        cases = {c.id: (p.id, c) for p in papers[group : group + 4] for c in p.cases}
        expected = {(key, t) for key in cases for t in ["single", "pool"]}
        if len(trace["rows"]) != len(expected):
            raise ValueError("Incomplete sample")
        legacy = {}
        if group < 96:
            file = ROOT / "challengers" / f"rerank-{group}.json"
            if file.exists():
                legacy = {
                    (r["qid"], r["task"]): r["ranking"]
                    for r in json.loads(file.read_text())
                    if r["method"] == "fusion"
                }
        for row in trace["rows"]:
            key = row["qid"], row["task"]
            expected.remove(key)
            paper, case = cases[row["qid"]]
            gold = {(paper, page) for page in case.gold}
            indexed = set(corpus.values())
            rank = row["ranking"]
            candidates = [corpus[i] for i in rank]
            logits = [scores[case.id][str(i)] for i in rank[:32]]
            dense = {corpus[i] for i in row["dense"]}
            lexical = {corpus[i] for i in row["lexical"]}
            if set(candidates) != dense | lexical or not gold <= indexed:
                raise ValueError("Missing evidence or inconsistent candidates")
            info = {
                "qid": case.id,
                "group": group,
                "task": row["task"],
                "gold": len(gold),
                "multi": int(len(gold) > 1),
                "short": int(len(case.query.split()) <= 7),
                "duplicates": len(rank[:16]) - len(set(candidates[:16])),
                "both": len(dense & lexical & gold),
                "lexical_only": len((lexical - dense) & gold),
                "dense_only": len((dense - lexical) & gold),
                "neither": len(gold - (dense | lexical)),
            }
            for k in [16, 32, 40, 80]:
                count = len(gold.intersection(candidates[:k]))
                info[f"hits{k}"] = count
                info[f"ceiling{k}"] = count / len(gold)
            rankings = {"hybrid": candidates}
            for name, idx in variants(logits, candidates[: len(logits)]):
                rankings[name] = [candidates[j] for j in idx] + candidates[len(idx) :]
            shipped = [candidates[j] for j in search_order(logits[:16])] + candidates[
                16:
            ]
            if shipped != rankings["lead_0.5"]:
                raise ValueError("Production order differs from the locked challenger")
            if (
                set(shipped[:5]) != set(rankings["rrf16"][:5])
                or shipped[5:] != rankings["rrf16"][5:]
            ):
                raise ValueError("Unexpected change to result membership")
            if legacy:
                info["parity"] = int(
                    [list(x) for x in rankings["rrf16"][:40]] == legacy[key]
                )
            for method, ordered in rankings.items():
                unique = list(dict.fromkeys(ordered))
                stats = metrics(unique, gold, 5) | metrics(unique, gold, 10)
                stats["p1"] = int(ordered[0] in gold)
                for k in (5, 10):
                    for metric, value in metrics(ordered, gold, k).items():
                        stats["slot_" + metric] = value
                stats["hit5"] = int(stats["r5"] > 0)
                stats["wrong_paper"] = int(ordered[0][0] != paper)
                stats["hits5"] = len(set(ordered[:5]) & gold)
                rows.append(info | stats | {"method": method})
    return rows


KEYS = ["p1", "p5", "r5", "r10", "mrr10", "ndcg10", "slot_r5", "slot_ndcg10", "hit5"]


def report(rows):
    result = {}
    for scope in ("single", "pool"):
        scoped = [r for r in rows if r["task"] == scope]
        base = [r for r in scoped if r["method"] == "rrf16"]
        totals = {
            k: sum(r[k] for r in base)
            for k in (
                "gold",
                "hits5",
                "hits16",
                "hits32",
                "hits40",
                "hits80",
                "both",
                "dense_only",
                "lexical_only",
                "neither",
                "wrong_paper",
            )
        }
        totals.update(
            n=len(base),
            duplicates=sum(r["duplicates"] > 0 for r in base),
            parity=sum(r.get("parity", 0) for r in base),
        )
        for k in [16, 32, 40, 80]:
            totals[f"ceiling{k}"] = mean(r[f"ceiling{k}"] for r in base)
        for flag in ["short", "multi"]:
            for val in [0, 1]:
                subset = [r for r in base if r[flag] == val]
                if subset:
                    totals[f"{flag}{val}"] = [
                        len(subset),
                        mean(r["r5"] for r in subset),
                    ]
        stats = {}
        for name in dict.fromkeys(r["method"] for r in scoped):
            arm = [r for r in scoped if r["method"] == name]
            stats[name] = {k: mean(r[k] for r in arm) for k in KEYS}
            stats[name].update(
                hits5=sum(r["hits5"] for r in arm),
                wrong_paper=sum(r["wrong_paper"] for r in arm),
                ndcg_ci=interval(arm, base),
                recall_ci=interval(arm, base, "r5"),
                first_ci=interval(arm, base, "p1"),
                first_gains=sum(
                    a["p1"] > b["p1"] for a, b in zip(arm, base, strict=True)
                ),
                first_losses=sum(
                    a["p1"] < b["p1"] for a, b in zip(arm, base, strict=True)
                ),
            )
        result[scope] = {"totals": totals, "metrics": stats}
    return result


def run():
    rows = read(0, COUNT)
    summary = {
        name: report([r for r in rows if a <= r["group"] < b])
        for name, a, b in [
            ("existing", 0, 96),
            ("fresh", 96, COUNT),
            ("combined", 0, COUNT),
        ]
    }
    save(RUN / "metrics.json", rows)
    save(RUN / "summary.json", summary)


if __name__ == "__main__":
    run()
