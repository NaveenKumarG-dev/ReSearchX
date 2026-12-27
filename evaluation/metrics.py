from math import log2


def metrics(ranking, gold, k):
    """Binary qrels. Missing positions have zero gain."""
    if not gold or k < 1:
        raise ValueError("Positive cutoff and nonempty judgments required")
    seen = set()
    hits = []
    for rank, item in enumerate(ranking[:k], 1):
        if item in gold and item not in seen:
            hits.append(rank)
        seen.add(item)
    dcg = sum(1 / log2(i + 1) for i in hits)
    ideal = sum(1 / log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return {
        f"p{k}": len(hits) / k,
        f"r{k}": len(hits) / len(gold),
        f"mrr{k}": 1 / hits[0] if hits else 0,
        f"ndcg{k}": dcg / ideal,
    }
