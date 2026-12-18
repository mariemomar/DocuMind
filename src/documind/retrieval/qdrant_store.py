import os
from qdrant_client import QdrantClient, models

from src.documind.config import get_settings

settings = get_settings()
COLLECTION_NAME = "multimodal_rag"
TEXT_DIM = 384      # BAAI/bge-small-en-v1.5
COLPALI_DIM = 128   # ColQwen2.5 patch embedding dim

_qdrant = None


def get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        url = settings.QDRANT_URL
        _qdrant = QdrantClient(url=url)
    return _qdrant


def ensure_collection() -> None:
    client = get_qdrant()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "text": models.VectorParams(
                    size=TEXT_DIM,
                    distance=models.Distance.COSINE,
                ),
                "colpali": models.VectorParams(
                    size=COLPALI_DIM,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                    hnsw_config=models.HnswConfigDiff(m=0),  #
                ),
            },
        )