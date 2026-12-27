import hashlib
import uuid
from pathlib import Path
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from qdrant_client import models
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
from src.documind.db.models import Base, Document, DocumentElement, EmbeddingCache, EvalRun, ImageAsset
from src.documind.db.session import SessionLocal, engine
from src.documind.evaluation.sample_loader import load_eval_cases
from src.documind.evaluation.evaluator import evaluate_suite
from src.documind.generation.vlm_generator import generate_multimodal_answer
from documind.ingestion.embed_text import embed_texts
from documind.ingestion.pdf_parser import parse_pdf_bytes
from src.documind.ingestion.vlm_captioner import describe_diagram_bytes
from src.documind.retrieval.hybrid_retriever import retrieve_multimodal
from src.documind.retrieval.qdrant_store import COLLECTION_NAME, ensure_collection, get_qdrant

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Multimodal RAG (Docling + ColPali + Groq)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # adjust if main.py is shallower


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class QueryRequest(BaseModel):
    question: str
    document_id: str | None = None
    top_k: int = 6


class EvalRequest(BaseModel):
    dataset_path: str = "eval/sample_dataset.jsonl"
    top_k: int = 5


@app.on_event("startup")
def on_startup():
    ensure_collection()


def process_document_job(doc_id: uuid.UUID) -> None:
    db = SessionLocal()
    qdrant = get_qdrant()
    try:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            return
        source_hash = hashlib.sha256(doc.pdf_bytes).hexdigest()
        doc.status = "processing"
        db.commit()

        parsed = parse_pdf_bytes(doc.pdf_bytes, doc.filename)
        items = parsed["items"]
        page_images: dict[int, bytes] = parsed["page_images"]

        # Store page renders for visual context; searchable vectors index extracted content.
        page_nums = sorted(page_images.keys())
        page_png_list = [page_images[p] for p in page_nums]

        qdrant_points: list[models.PointStruct] = []

        for page_no, png_bytes in zip(page_nums, page_png_list):
            page_asset = ImageAsset(
                document_id=doc.id,
                page_number=page_no,
                asset_type="full_page",
                mime_type="image/png",
                image_bytes=png_bytes,
            )
            db.add(page_asset)
            db.flush()

        # Caption extracted figures and charts, then index their descriptions with text.
        text_candidates = []
        for it in items:
            asset_obj = None
            if it["element_type"] == "diagram" and it["image_bytes"]:
                try:
                    it["content"] = describe_diagram_bytes(it["image_bytes"])
                except Exception as caption_error:
                    # Keep indexing the rest of the PDF when the vision service
                    # is rate limited; retain the asset and a searchable fallback.
                    it["content"] = (
                        f"Figure or chart on page {it['page_number']}; "
                        "visual description unavailable during ingestion."
                    )
                    print(f"Figure caption failed on page {it['page_number']}: {caption_error}")
                asset_obj = ImageAsset(
                    document_id=doc.id,
                    page_number=it["page_number"],
                    asset_type="diagram",
                    mime_type="image/png",
                    image_bytes=it["image_bytes"],
                )
                db.add(asset_obj)
                db.flush()

            point_id = str(uuid.uuid4())
            el = DocumentElement(
                document_id=doc.id,
                qdrant_point_id=point_id,
                page_number=it["page_number"],
                element_type=it["element_type"],
                content=it["content"],
                raw_table_json=it["raw_table_json"],
                bbox=it["bbox"],
                image_asset_id=asset_obj.id if asset_obj else None,
            )
            db.add(el)
            text_candidates.append((point_id, el))

        # Reuse vectors for unchanged element text, including across documents.
        content_hashes = {
            point_id: hashlib.sha256(el.content.encode("utf-8")).hexdigest()
            for point_id, el in text_candidates
        }
        cached_rows = (
            db.query(EmbeddingCache)
            .filter(EmbeddingCache.content_hash.in_(set(content_hashes.values())))
            .all()
        ) if content_hashes else []
        vectors_by_hash = {row.content_hash: row.vector for row in cached_rows}
        missing_by_hash = {}
        for point_id, el in text_candidates:
            digest = content_hashes[point_id]
            if digest not in vectors_by_hash:
                missing_by_hash.setdefault(digest, el.content)
        if missing_by_hash:
            new_vectors = embed_texts(list(missing_by_hash.values()))
            cache_rows = []
            for digest, vector in zip(missing_by_hash, new_vectors):
                vectors_by_hash[digest] = vector
                cache_rows.append({"content_hash": digest, "vector": vector})
            db.execute(
                pg_insert(EmbeddingCache)
                .values(cache_rows)
                .on_conflict_do_nothing(index_elements=["content_hash"])
            )

        for point_id, el in text_candidates:
            vec = vectors_by_hash[content_hashes[point_id]]
            qdrant_points.append(
                models.PointStruct(
                    id=point_id,
                    vector={"text": vec},
                    payload={
                        "document_id": str(doc.id),
                        "page_number": el.page_number,
                        "element_type": el.element_type,
                    },
                )
            )

        # An update may arrive while parsing/embedding is in progress. Discard
        # this stale run so it cannot repopulate Qdrant with the old document.
        db.expire(doc, ["pdf_bytes"])
        if hashlib.sha256(doc.pdf_bytes).hexdigest() != source_hash:
            db.rollback()
            return

        if qdrant_points:
            qdrant.upsert(collection_name=COLLECTION_NAME, points=qdrant_points)

        doc.status = "completed"
        db.commit()
    except Exception as exc:
        db.rollback()
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if doc:
            doc.status = "failed"
            doc.error_message = str(exc)
            print(f"Error processing document {doc_id}: {exc}")
            db.commit()
    finally:
        db.close()


@app.post("/api/ingest")
async def ingest_pdf(background_tasks: BackgroundTasks, file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    pdf_bytes = await file.read()
    # Reuse the existing indexed document for byte-identical uploads. The
    # element-level embedding cache still handles partially changed documents.
    existing = (
        db.query(Document)
        .filter(Document.pdf_bytes == pdf_bytes)
        .order_by(Document.created_at.desc())
        .first()
    )
    if existing:
        return {
            "document_id": str(existing.id),
            "status": existing.status,
            "reused": True,
        }
    doc = Document(filename=file.filename, pdf_bytes=pdf_bytes, status="queued")
    db.add(doc)
    db.commit()
    db.refresh(doc)
    background_tasks.add_task(process_document_job, doc.id)
    return {"document_id": str(doc.id), "status": doc.status, "reused": False}


@app.put("/api/documents/{doc_id}")
async def update_document(
    doc_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    pdf_bytes = await file.read()
    if pdf_bytes == doc.pdf_bytes:
        return {"document_id": str(doc.id), "status": doc.status, "unchanged": True}

    old_hashes = {
        hashlib.sha256(element.content.encode("utf-8")).hexdigest()
        for element in doc.elements
    }
    try:
        get_qdrant().delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=str(doc_id)))
                ])
            ),
            wait=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not invalidate document vectors: {exc}") from exc

    if old_hashes:
        db.query(EmbeddingCache).filter(EmbeddingCache.content_hash.in_(old_hashes)).delete(synchronize_session=False)
    doc.elements.clear()
    doc.assets.clear()
    doc.filename = file.filename
    doc.pdf_bytes = pdf_bytes
    doc.status = "queued"
    doc.error_message = None
    db.commit()
    background_tasks.add_task(process_document_job, doc.id)
    return {"document_id": str(doc.id), "status": doc.status, "unchanged": False}


@app.get("/api/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return [
        {
            "document_id": str(doc.id),
            "filename": doc.filename,
            "status": doc.status,
            "error_message": doc.error_message,
            "element_count": len(doc.elements),
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
        }
        for doc in docs
    ]


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "document_id": str(doc.id),
        "filename": doc.filename,
        "status": doc.status,
        "error_message": doc.error_message,
        "element_count": len(doc.elements),
    }


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: uuid.UUID, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Delete vectors first so a Qdrant failure does not leave a document that
    # appears deleted while its content remains searchable.
    try:
        qdrant = get_qdrant()
        qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=str(doc_id)))]
                )
            ),
            wait=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not delete document vectors: {exc}") from exc

    db.delete(doc)
    db.commit()
    return {"document_id": str(doc_id), "deleted": True}


@app.get("/api/assets/{asset_id}")
def get_image_asset(asset_id: uuid.UUID, db: Session = Depends(get_db)):
    asset = db.query(ImageAsset).filter(ImageAsset.id == asset_id).first()
    if not asset:
        raise HTTPException(status_code=404, detail="Image asset not found.")
    return Response(content=asset.image_bytes, media_type=asset.mime_type)


@app.post("/api/query")
def query_endpoint(req: QueryRequest, db: Session = Depends(get_db)):
    retrieval = retrieve_multimodal(
        db=db,
        question=req.question,
        document_id=req.document_id,
        top_k=req.top_k,
    )
    answer, image_urls = generate_multimodal_answer(
        db=db,
        question=req.question,
        elements=retrieval["elements"],
        image_asset_ids=retrieval["image_asset_ids"],
    )
    sources = [
        {
            "page_number": el.page_number,
            "element_type": el.element_type,
            "preview": el.content[:300],
            "has_table_json": el.raw_table_json is not None,
        }
        for el in retrieval["elements"]
    ]
    return {"answer": answer, "images": image_urls, "sources": sources}


def resolve_dataset_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    # Guard against path traversal outside the project/eval directory
    if PROJECT_ROOT not in resolved.parents and resolved != PROJECT_ROOT:
        raise HTTPException(status_code=400, detail="Invalid dataset path.")
    return resolved

@app.post("/api/evaluate")
def run_evaluation(req: EvalRequest, db: Session = Depends(get_db)):
    path = resolve_dataset_path(req.dataset_path)
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"Dataset not found: {req.dataset_path}")
    cases = load_eval_cases(path)
    sample_cases = cases[:10]
    report = evaluate_suite(db=db, cases=sample_cases, top_k=req.top_k)
    print(
        f"Evaluation finished: {report['summary']['passed_cases']}/"
        f"{report['summary']['total_cases']} cases passed "
        f"(answer correctness >= {report['summary']['pass_threshold']:.1f})."
    )
    run = EvalRun(summary=report["summary"], results=report["results"])
    db.add(run)
    db.commit()
    db.refresh(run)
    return {"run_id": str(run.id), **report}


@app.get("/")
def serve_ui():
    return FileResponse("frontend/index.html")
