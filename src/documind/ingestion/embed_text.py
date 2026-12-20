"""Dense text embeddings used for document elements and query retrieval."""
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def get_dense_embedder():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors = get_dense_embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return vectors.tolist()
