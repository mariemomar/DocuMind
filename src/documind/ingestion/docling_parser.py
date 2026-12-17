from io import BytesIO
import pypdfium2 as pdfium
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import PictureItem, TableItem, TextItem
from PIL import Image


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_pdf_pages_png(pdf_bytes: bytes, scale: float = 2.0) -> dict[int, bytes]:
    """Returns {1_indexed_page_number: png_bytes} in memory."""
    pdf = pdfium.PdfDocument(pdf_bytes)
    pages: dict[int, bytes] = {}
    for idx in range(len(pdf)):
        page = pdf[idx]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        pages[idx + 1] = pil_to_png_bytes(pil_img)
    return pages


def parse_pdf_bytes(pdf_bytes: bytes, filename: str) -> dict:
    opts = PdfPipelineOptions(
        do_table_structure=True,
        generate_picture_images=True,
        images_scale=2.0,
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )
    stream = DocumentStream(name=filename, stream=BytesIO(pdf_bytes))
    result = converter.convert(stream)
    doc = result.document

    parsed_items = []
    for item, _level in doc.iterate_items():
        prov = item.prov[0] if item.prov else None
        page_no = prov.page_no if prov else 1
        bbox = list(prov.bbox.as_tuple()) if prov and prov.bbox else None

        if isinstance(item, TextItem) and item.text.strip():
            parsed_items.append({
                "page_number": page_no,
                "element_type": "text",
                "content": item.text.strip(),
                "raw_table_json": None,
                "bbox": bbox,
                "image_bytes": None,
            })

        elif isinstance(item, TableItem):
            df = item.export_to_dataframe(doc=doc)
            md_table = item.export_to_markdown(doc=doc)
            parsed_items.append({
                "page_number": page_no,
                "element_type": "table",
                "content": md_table,
                "raw_table_json": df.to_dict(orient="records"),
                "bbox": bbox,
                "image_bytes": None,
            })

        elif isinstance(item, PictureItem):
            pil_img = item.get_image(doc)
            if pil_img is None or pil_img.width < 120 or pil_img.height < 120:
                continue
            parsed_items.append({
                "page_number": page_no,
                "element_type": "diagram",
                "content": "",  # Filled by VLM captioner
                "raw_table_json": None,
                "bbox": bbox,
                "image_bytes": pil_to_png_bytes(pil_img),
            })

    page_images = render_pdf_pages_png(pdf_bytes, scale=1.5)
    return {"items": parsed_items, "page_images": page_images}