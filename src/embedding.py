import numpy as np
from sentence_transformers import SentenceTransformer

# Load once at module level; reused across all calls
_model = SentenceTransformer("all-MiniLM-L6-v2")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize so dot-product == cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)   # avoid div-by-zero
    return vectors / norms


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """
    Encode a list of texts in batches.
    Returns a float32 ndarray of shape (N, dim), L2-normalized.
    """
    embeddings = _model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 200,
        convert_to_numpy=True,
    )
    return _normalize(embeddings).astype("float32")


def embed_query(query: str) -> np.ndarray:
    """
    Encode a single query string.
    Returns a 1-D float32 array, L2-normalized.
    """
    vec = _model.encode(query, convert_to_numpy=True)
    vec = vec / (np.linalg.norm(vec) or 1)
    return vec.astype("float32")