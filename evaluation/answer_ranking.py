"""Run the unchanged writer and reviewer over fused Ask contexts."""

import json

from dotenv import load_dotenv

from researchx.generation import gemini

from .challenge import OUT
from .frozen import original
from .grounding import trial
from .qasper import load


def run():
    neural = original().neural
    load_dotenv()
    embedding = original().library.encoder()
    ranker = neural.cross_model()
    model = gemini()
    for n, paper in enumerate(load()[::3]):
        path = OUT / f"ranked-{n}.json"
        if path.exists():
            continue
        row = json.loads((OUT / f"answers-{n}.json").read_text())
        case = paper.cases[0]
        lib = original().library.Library(embedding)
        try:
            lib.add_pages(paper.id, paper.id, paper.pages)
            docs = lib.search(row["queries"], [paper.id], limit=16, balanced=True)
            if [d.metadata["page"] for d in docs[:14]] != row["pages"]:
                raise ValueError("Different plan")
            # This historical Ask experiment predates the Search-only score adjustment.
            ranked = neural.rerank(
                ranker, case.query, docs, ordering=neural.fused_order
            )[:14]
            baseline = row["arms"]["baseline"]
            # Avoid regenerating identical inputs.
            changed = ranked != docs[:14]
            challenger = (
                trial(model, [paper.id], row["queries"][0], ranked, "baseline")
                if changed
                else baseline
            )
            row["ranked_pages"] = [d.metadata["page"] for d in ranked]
            row["arms"] = {"baseline": baseline, "ranked": challenger}
            path.write_text(json.dumps(row))
            print(n, changed, flush=True)
        except Exception as exc:  # noqa: BLE001 - keep provider errors out of logs
            print(n, type(exc).__name__, flush=True)
        finally:
            lib.close()


if __name__ == "__main__":
    run()
