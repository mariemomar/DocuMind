import base64
from sqlalchemy.orm import Session
from src.documind.db.models import DocumentElement, ImageAsset
from src.documind.ingestion.vlm_captioner import VISION_MODEL, get_groq_client


def generate_multimodal_answer(
    db: Session,
    question: str,
    elements: list[DocumentElement],
    image_asset_ids: list,
) -> tuple[str, list[str]]:
    context_parts = []
    for el in elements:
        if el.element_type == "page_visual":
            continue
        tag = f"[Page {el.page_number} | {el.element_type.upper()}]"
        context_parts.append(f"{tag}\n{el.content}")

    selected_ids = image_asset_ids[:3]
    assets = (
        db.query(ImageAsset)
        .filter(ImageAsset.id.in_(selected_ids))
        .all()
    )
    asset_map = {a.id: a for a in assets}
    ordered_assets = [asset_map[aid] for aid in selected_ids if aid in asset_map]

    prompt_text = (
        "Answer the user's question accurately using the retrieved text, tables, and images.\n"
        "Include inline page citations like [Page X]. If the provided context does not contain the answer, state that clearly.\n\n"
        f"Retrieved Context:\n{'\n\n'.join(context_parts) if context_parts else '(See attached page/diagram images)'}\n\n"
        f"Question: {question}"
    )

    content: list[dict] = [{"type": "text", "text": prompt_text}]
    used_asset_urls: list[str] = []

    for asset in ordered_assets:
        b64 = base64.b64encode(asset.image_bytes).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{asset.mime_type};base64,{b64}"},
        })
        used_asset_urls.append(f"/api/assets/{asset.id}")

    resp = get_groq_client().chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0.2,
    )
    answer = resp.choices[0].message.content or ""
    return answer, used_asset_urls