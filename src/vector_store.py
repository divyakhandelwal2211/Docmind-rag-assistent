import faiss
import numpy as np


class FAISSStore:
    """
    FAISS vector store using Inner Product (= cosine similarity on
    L2-normalized vectors).  Keeps a parallel list of texts so
    search results are returned directly as strings.
    """

    def __init__(self, dim: int):
        # IndexFlatIP gives exact cosine similarity when vectors are normalized
        self.index = faiss.IndexFlatIP(dim)
        self.texts: list[str] = []

    def add(self, embeddings: np.ndarray, texts: list[str]) -> None:
        if len(embeddings) != len(texts):
            raise ValueError("embeddings and texts must have the same length")
        self.index.add(np.array(embeddings, dtype="float32"))
        self.texts.extend(texts)

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[str]:
        k = min(k, self.index.ntotal)   # never ask for more than we have
        if k == 0:
            return []
        scores, indices = self.index.search(
            np.array([query_embedding], dtype="float32"), k
        )
        # Filter out invalid indices (-1 is FAISS's sentinel for "not found")
        return [
            self.texts[i]
            for i in indices[0]
            if 0 <= i < len(self.texts)
        ]