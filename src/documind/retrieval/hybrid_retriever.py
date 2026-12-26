from uuid import UUID
from qdrant_client import models
from sqlalchemy.orm import Session
from src.documind.db.models import DocumentElement, ImageAsset
from documind.ingestion.embed_text import embed_texts
from src.documind.retrieval.qdrant_store import COLLECTION_NAME, get_qdrant
from src.documind.retrieval.reranker import rerank


def retrieve_multimodal(db: Session, question: str, document_id: str | None = None,
                        top_k: int = 6, use_colpali: bool = False) -> dict:
    del use_colpali
    filt = models.Filter(must=[models.FieldCondition(key="document_id",
        match=models.MatchValue(value=document_id))]) if document_id else None
    hits = get_qdrant().query_points(collection_name=COLLECTION_NAME,
        query=embed_texts([question])[0], using="text", query_filter=filt,
        limit=max(top_k * 3, top_k), with_payload=True).points
    ids = [str(hit.id) for hit in hits]
    by_id = {el.qdrant_point_id: el for el in db.query(DocumentElement)
        .filter(DocumentElement.qdrant_point_id.in_(ids)).all()} if ids else {}
    candidates = [by_id[pid] for pid in ids if pid in by_id]
    ranked = rerank(
        question=question,
        documents=[element.content for element in candidates],
        top_k=top_k,
    )
    elements = [candidates[result["index"]] for result in ranked]
    assets: list[UUID] = []
    seen = set()
    for element in elements:
        if element.image_asset_id and element.image_asset_id not in seen:
            seen.add(element.image_asset_id)
            assets.append(element.image_asset_id)
    # Add the page image only when the matching page contains a visual element.

    visual_types = {"diagram", "chart"}
    pages = {
            (e.document_id, e.page_number)
            for e in elements
            if e.element_type in visual_types
        }
    for doc_id, page_no in pages:
        asset = db.query(ImageAsset).filter(ImageAsset.document_id == doc_id,
            ImageAsset.page_number == page_no, ImageAsset.asset_type == "full_page").first()
        if asset and asset.id not in seen:
            seen.add(asset.id)
            assets.append(asset.id)
    return {"elements": elements, "image_asset_ids": assets[:4]}
