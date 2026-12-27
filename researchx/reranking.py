"""Post-fusion ordering and optional paper interleaving."""

import itertools
import re
from dataclasses import dataclass


def bigrams(text):
    words = re.findall(r"\w+", text.casefold())
    return set(itertools.pairwise(words))


@dataclass(frozen=True)
class Reranker:
    repeat: float = 0.8
    phrase_weight: float = 0

    def rank(self, docs, scores, anchors, queries, scope, balanced, limit):
        phrases = bigrams(queries[0]) if self.phrase_weight else set()
        seen = set()
        ranked = []
        for idx in sorted(scores, key=scores.get, reverse=True):
            doc = docs[idx]
            page = (doc.metadata["id"], doc.metadata["page"])
            score = scores[idx] * (self.repeat if page in seen else 1)
            seen.add(page)
            if phrases:
                score *= 1 + self.phrase_weight * len(
                    phrases & bigrams(doc.page_content)
                ) / len(phrases)
            ranked.append(((idx not in anchors, -score), doc))
        ordered = [d for _, d in sorted(ranked, key=lambda item: item[0])]
        if balanced:
            groups = [[d for d in ordered if d.metadata["id"] == key] for key in scope]
            ordered = [g[i] for i in range(limit) for g in groups if i < len(g)]
        return ordered[:limit]
