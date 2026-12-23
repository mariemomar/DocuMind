import base64
from io import BytesIO
from PIL import Image
from sqlalchemy.orm import Session
from src.documind.db.models import DocumentElement, ImageAsset
from src.documind.ingestion.vlm_captioner import TEXT_MODEL, VISION_MODEL, get_groq_client

MAX_CONTEXT_CHARS = 9000
MAX_IMAGES = 2
IMAGE_MAX_SIDE = 768


def _compact_image(raw: bytes) -> bytes:
    image = Image.open(BytesIO(raw)).convert("RGB")
    image.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format="JPEG", quality=78, optimize=True)
    return output.getvalue()


def generate_multimodal_answer(
    db: Session,
    question: str,
    elements: list[DocumentElement],
    image_asset_ids: list,
    *,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    max_images: int = MAX_IMAGES,
) -> tuple[str, list[str]]:
    context_parts = []
    for el in elements:
        if el.element_type == "page_visual":
            continue
        tag = f"[Page {el.page_number} | {el.element_type.upper()}]"
        context_parts.append(f"{tag}\n{el.content}")

    selected_ids = image_asset_ids[:max_images] if max_images > 0 and any(
        element.element_type == "diagram" for element in elements
    ) else []
    assets = (
        db.query(ImageAsset)
        .filter(ImageAsset.id.in_(selected_ids))
        .all()
    )
    asset_map = {a.id: a for a in assets}
    ordered_assets = [asset_map[aid] for aid in selected_ids if aid in asset_map]

    retrieved_context = "\n\n".join(context_parts) if context_parts else "(No matching text context)"
    if len(retrieved_context) > max_context_chars:
        retrieved_context = retrieved_context[:max_context_chars] + "\n[Context shortened]"
    prompt_text = (
        "Answer the user's question accurately using the retrieved text, tables, and images.\n"
        "Include inline page citations like [Page X]. If the provided context does not contain the answer, state that clearly.\n\n"
        f"Retrieved Context:\n{retrieved_context}\n\n"
        f"Question: {question}"
    )

    content: list[dict] = [{"type": "text", "text": prompt_text}]
    used_asset_urls: list[str] = []

    for asset in ordered_assets:
        b64 = base64.b64encode(_compact_image(asset.image_bytes)).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
        used_asset_urls.append(f"/api/assets/{asset.id}")

    model = VISION_MODEL if ordered_assets else TEXT_MODEL
    messages = [{"role": "user", "content": content if ordered_assets else prompt_text}]
    resp = get_groq_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
    )
    answer = resp.choices[0].message.content or ""
    return answer, used_asset_urls
