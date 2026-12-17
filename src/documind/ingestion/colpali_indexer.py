from io import BytesIO
import torch
from fastembed import TextEmbedding
from PIL import Image

_dense_model = None
_colpali_model = None
_colpali_processor = None

COLPALI_MODEL_ID = "vidore/colqwen2.5-v0.2"  #


def get_dense_embedder() -> TextEmbedding:
    global _dense_model
    if _dense_model is None:
        _dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _dense_model


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return [vec.tolist() for vec in get_dense_embedder().embed(texts)]


def _load_colpali():
    global _colpali_model, _colpali_processor
    if _colpali_model is None:
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        _colpali_model = ColQwen2_5.from_pretrained(
            COLPALI_MODEL_ID,
            torch_dtype=dtype,
            device_map=device,
        ).eval()
        _colpali_processor = ColQwen2_5_Processor.from_pretrained(COLPALI_MODEL_ID)
    return _colpali_model, _colpali_processor


def embed_page_images(png_bytes_list: list[bytes]) -> list[list[list[float]]]:
    """Returns a list of multi-vector matrices [num_pages][num_patches][dim]."""
    if not png_bytes_list:
        return []
    model, processor = _load_colpali()
    images = [Image.open(BytesIO(b)).convert("RGB") for b in png_bytes_list]
    with torch.no_grad():
        batch = processor.process_images(images).to(model.device)
        embeddings = model(**batch)
    return [emb.float().cpu().tolist() for emb in embeddings]


def embed_colpali_query(query: str) -> list[list[float]]:
    model, processor = _load_colpali()
    with torch.no_grad():
        batch = processor.process_queries([query]).to(model.device)
        embeddings = model(**batch)
    return embeddings[0].float().cpu().tolist()