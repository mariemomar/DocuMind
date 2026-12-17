import base64
import os
from groq import Groq

VISION_MODEL = "qwen/qwen3.8-27b"
_client = None


def get_groq_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


def describe_diagram_bytes(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    prompt = (
        "You are indexing a figure from a technical document. Provide a clear, detailed summary covering:\n"
        "1. Figure type (architecture diagram, flowchart, line/bar chart, plot, etc.)\n"
        "2. All labels, axes, units, legends, and connected components\n"
        "3. Key relationships, trends, or numerical values shown."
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
    )
    return resp.choices[0].message.content or ""