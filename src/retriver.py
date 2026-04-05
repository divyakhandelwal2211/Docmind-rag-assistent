import numpy as np
from rank_bm25 import BM25Okapi

from src.embedding import embed_query
from src.vector_store import FAISSStore


def _reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> list[str]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion (RRF).

    RRF score for a document d = Σ  1 / (k + rank(d, list_i))

    Higher is better.  k=60 is the standard default from the original paper.
    Documents that appear in multiple lists are naturally boosted.
    """
    scores: dict[str, float] = {}
    for ranked_list in rankings:
        for rank, doc in enumerate(ranked_list, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)

    return sorted(scores, key=scores.__getitem__, reverse=True)


class HybridRetriever:
    """
    Combines BM25 (lexical) and FAISS (semantic) retrieval using
    Reciprocal Rank Fusion for a more robust hybrid ranking.
    """

    def __init__(self, texts: list[str], vector_store: FAISSStore):
        self.texts = texts
        self.vector_store = vector_store

        tokenized = [text.lower().split() for text in texts]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, k: int = 10) -> list[str]:
        """
        Retrieve up to k candidates via BM25 + FAISS, merged with RRF.
        Returning more candidates (default 10) gives the reranker better
        material to work with.
        """
        fetch = max(k, 10)   # always pull at least 10 per source

        # ── BM25 ──────────────────────────────────────────────────────────
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_idx = np.argsort(bm25_scores)[-fetch:][::-1]
        bm25_results = [self.texts[i] for i in bm25_top_idx]

        # ── FAISS (semantic) ──────────────────────────────────────────────
        query_emb = embed_query(query)
        faiss_results = self.vector_store.search(query_emb, k=fetch)

        # ── Merge with RRF ────────────────────────────────────────────────
        merged = _reciprocal_rank_fusion([bm25_results, faiss_results])
        return merged[:k]