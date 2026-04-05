from sentence_transformers import CrossEncoder

_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Scores from ms-marco cross-encoders are logits (no fixed range).
# Empirically, scores below –5 are almost always irrelevant.
SCORE_THRESHOLD = -5.0


def rerank(
    query: str,
    docs: list[str],
    top_n: int | None = None,
    threshold: float = SCORE_THRESHOLD,
) -> list[str]:
    """
    Re-rank documents using a cross-encoder.

    Args:
        query:     The user's question.
        docs:      Candidate passages from the retriever.
        top_n:     Keep only the top N after ranking (None = keep all).
        threshold: Drop docs whose relevance score is below this value.

    Returns:
        Passages sorted by descending relevance, filtered by threshold.
    """
    if not docs:
        return []

    pairs = [[query, doc] for doc in docs]
    scores = _reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    # Apply threshold
    ranked = [(doc, score) for doc, score in ranked if score >= threshold]

    if top_n is not None:
        ranked = ranked[:top_n]

    return [doc for doc, _ in ranked]