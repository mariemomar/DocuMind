import base64
import os
from groq import Groq

from src.documind.config import get_settings

settings = get_settings()
TEXT_MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"
_client = None


def get_groq_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=settings.GROQ_API_KEY)
    return _client


def describe_diagram_bytes(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    prompt = (
        "Summarize this document figure or chart in at most 120 words. Identify its type,"
        " readable labels/axes/units, and the main trend or relationship. Do not guess"
        " unreadable details."
    )
    resp = get_groq_client().chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        temperature=0.1,
        max_tokens=256,
    )
    return resp.choices[0].message.content or ""
