"""PDF extraction with PyMuPDF (fitz)."""
from io import BytesIO

import fitz
from PIL import Image


def _png(data: bytes) -> bytes:
    image = Image.open(BytesIO(data)).convert("RGB")
    out = BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()


def parse_pdf_bytes(pdf_bytes: bytes, filename: str) -> dict:
    del filename
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    items: list[dict] = []
    page_images: dict[int, bytes] = {}
    try:
        for page_index, page in enumerate(pdf):
            page_no = page_index + 1
            page_png = page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4), alpha=False).tobytes("png")
            page_images[page_no] = page_png
            text = page.get_text("text").strip()
            if text:
                items.append({"page_number": page_no, "element_type": "text", "content": text,
                              "raw_table_json": None, "bbox": None, "image_bytes": None})
            try:
                for table in page.find_tables().tables:
                    rows = table.extract()
                    if rows:
                        items.append({"page_number": page_no, "element_type": "table",
                            "content": "\n".join(" | ".join(str(c or "") for c in row) for row in rows),
                            "raw_table_json": rows, "bbox": list(table.bbox), "image_bytes": None})
            except (AttributeError, RuntimeError):
                pass
            seen = set()
            for image_info in page.get_images(full=True):
                xref = image_info[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    raw = pdf.extract_image(xref)["image"]
                    image_bytes = _png(raw)
                    image = Image.open(BytesIO(image_bytes))
                    if image.width < 80 or image.height < 80:
                        continue
                    rects = page.get_image_rects(xref)
                    items.append({"page_number": page_no, "element_type": "diagram", "content": "",
                        "raw_table_json": None, "bbox": list(rects[0]) if rects else None,
                        "image_bytes": image_bytes})
                except Exception:
                    continue
            # Vector charts and diagrams may have no embedded raster image. Index
            # a rendered page when it contains substantial vector drawing content.
            if page.get_drawings():
                items.append({"page_number": page_no, "element_type": "diagram", "content": "",
                    "raw_table_json": None, "bbox": None, "image_bytes": page_png})
    finally:
        pdf.close()
    return {"items": items, "page_images": page_images}
