from uuid import UUID
from qdrant_client import models
from sqlalchemy.orm import Session
from src.documind.db.models import DocumentElement, ImageAsset
from src.documind.ingestion.colpali_indexer import embed_colpali_query, embed_texts
from src.documind.retrieval.qdrant_store import COLLECTION_NAME, get_qdrant


def rrf_fuse(rank_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranks in rank_lists:
        for idx, point_id in enumerate(ranks, start=1):
            scores[point_id] = scores.get(point_id, 0.0) + 1.0 / (k + idx)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def retrieve_multimodal(
    db: Session,
    question: str,
    document_id: str | None = None,
    top_k: int = 6,
    use_colpali: bool = True,
) -> dict:
    client = get_qdrant()
    q_filter = None
    if document_id:
        q_filter = models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
        )

    dense_vec = embed_texts([question])[0]
    text_hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=dense_vec,
        using="text",
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    ).points

    rank_lists = [[str(p.id) for p in text_hits]]
    visual_page_pairs: list[tuple[str, int]] = []

    if use_colpali:
        colpali_vec = embed_colpali_query(question)
        vis_hits = client.query_points(
            collection_name=COLLECTION_NAME,
            query=colpali_vec,
            using="colpali",
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        ).points
        rank_lists.append([str(p.id) for p in vis_hits])
        for p in vis_hits:
            payload = p.payload or {}
            if "document_id" in payload and "page_number" in payload:
                visual_page_pairs.append((payload["document_id"], int(payload["page_number"])))

    fused = rrf_fuse(rank_lists)[:top_k]
    point_ids = [pid for pid, _ in fused]

    elements = (
        db.query(DocumentElement)
        .filter(DocumentElement.qdrant_point_id.in_(point_ids))
        .all()
    )
    by_pid = {el.qdrant_point_id: el for el in elements}
    ordered_elements = [by_pid[pid] for pid, _ in fused if pid in by_pid]

    # Collect unique image asset IDs from diagram hits and top ColPali matched pages
    asset_ids: list[UUID] = []
    seen_assets: set[UUID] = set()

    for el in ordered_elements:
        if el.image_asset_id and el.image_asset_id not in seen_assets:
            seen_assets.add(el.image_asset_id)
            asset_ids.append(el.image_asset_id)

    for doc_uuid_str, page_num in visual_page_pairs[:3]:
        page_asset = (
            db.query(ImageAsset)
            .filter(
                ImageAsset.document_id == UUID(doc_uuid_str),
                ImageAsset.page_number == page_num,
                ImageAsset.asset_type == "full_page",
            )
            .first()
        )
        if page_asset and page_asset.id not in seen_assets:
            seen_assets.add(page_asset.id)
            asset_ids.append(page_asset.id)

    return {
        "elements": ordered_elements,
        "image_asset_ids": asset_ids,
    }