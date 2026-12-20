from qdrant_client import QdrantClient, models
from src.documind.config import get_settings

settings = get_settings()
COLLECTION_NAME = "multimodal_rag"
TEXT_DIM = 384
_qdrant = None


def get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(url=settings.QDRANT_URL)
    return _qdrant


def ensure_collection() -> None:
    client = get_qdrant()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(collection_name=COLLECTION_NAME, vectors_config={
            "text": models.VectorParams(size=TEXT_DIM, distance=models.Distance.COSINE),
        })
