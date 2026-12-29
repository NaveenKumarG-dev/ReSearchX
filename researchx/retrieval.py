from dataclasses import dataclass, field

from .domain import Embedder, Store
from .reranking import Reranker


@dataclass(frozen=True)
class Retrieval:
    dense_weight: float = 1
    lexical_weight: float = 1
    depth: int = 80
    constant: int = 20
    reranker: Reranker = field(default_factory=Reranker)

    def search(self, store: Store, model: Embedder, queries, scope, limit, balanced):
        scope = list(dict.fromkeys(scope))
        groups = [[key] for key in scope] if balanced else [scope]
        scores = {}
        anchors = set()
        embeddings = (
            model.query_embed(queries) if self.dense_weight else [None] * len(queries)
        )
        for query, embedding in zip(queries, embeddings, strict=True):
            for group in groups:
                channels = []
                if self.dense_weight:
                    channels.append(
                        (self.dense_weight, store.dense(group, embedding, self.depth))
                    )
                if self.lexical_weight:
                    channels.append(
                        (self.lexical_weight, store.lexical(group, query, self.depth))
                    )
                local = {}
                for weight, rows in channels:
                    for rank, idx in enumerate(rows, 1):
                        local[idx] = local.get(idx, 0) + weight / (self.constant + rank)
                if local and balanced:
                    anchors.add(max(local, key=local.get))
                for idx, score in local.items():
                    scores[idx] = scores.get(idx, 0) + score
        docs = store.fetch(list(scores))
        for idx, doc in docs.items():
            doc.metadata["score"] = scores[idx]
        return self.reranker.rank(
            docs, scores, anchors, queries, scope, balanced, limit
        )
