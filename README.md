# DocuMind

DocuMind is a multimodal PDF question-answering app. It extracts text, tables, embedded images, and vector-drawn figures from PDFs with PyMuPDF (`fitz`), indexes extracted content in Qdrant, and stores documents, image assets, and element metadata in PostgreSQL. FastAPI provides the API and serves a small browser interface.

## Models

| Purpose | Model |
| --- | --- |
| Text answers | `openai/gpt-oss-20b` |
| Figure and chart descriptions; answers with retrieved images | `qwen/qwen3.8-27b` |
| Text embeddings | `sentence-transformers/all-MiniLM-L6-v2` |

The embedding model is downloaded to the local Hugging Face cache the first time it is initialized. Later runs can reuse the cached model files.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- Docker and Docker Compose (or equivalent PostgreSQL and Qdrant services)
- A Groq API key with access to the configured text and vision models

## Setup

Start PostgreSQL and Qdrant from the repository root:

```bash
docker compose -f docker/docker-compose.yml up -d
```

Create a `.env` file in the repository root:

```dotenv
DATABASE_URL=postgresql+psycopg2://mmrag:mmrag_password@localhost:5432/mmrag
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=http://localhost:6333
```

The database values above match the development settings in `docker/docker-compose.yml`. Change them if you use different credentials or service addresses. Keep `.env` private; it is gitignored.

Install the Python dependencies:

```bash
uv sync
```

Run the API from the repository root:

```bash
uv run uvicorn src.documind.api.main:app --reload
```

Open <http://127.0.0.1:8000/> for the web UI or <http://127.0.0.1:8000/docs> for the interactive API documentation.

## Using the app

1. Choose a PDF and select **Upload & Index**. The API responds with a document ID while background processing runs.
2. The UI polls the document status. It changes from `queued` to `processing`, then to `completed` or `failed`.
3. Ask a question. The UI scopes retrieval to the most recently uploaded document and shows the answer, retrieved images, and source previews.

Uploads must have a `.pdf` filename. The original PDF, extracted image assets, and element metadata are stored in PostgreSQL. Text, tables, and figure descriptions are embedded and stored in Qdrant. Figure captioning is performed during ingestion; if the vision call fails, ingestion keeps the image and records a fallback description.

Text embeddings are cached in PostgreSQL by SHA-256 hash of the extracted element text. Re-indexing unchanged content reuses its existing vector; changed text is embedded once and stored under its new hash. Byte-identical PDF uploads reuse the existing document record. Replacing a document invalidates its prior content cache entries and Qdrant vectors before indexing the new PDF.

## API

### `POST /api/ingest`

Multipart form upload with a `file` field containing a PDF. Returns:

```json
{"document_id":"<uuid>","status":"queued"}
```

### `GET /api/documents/{document_id}`

Returns the filename, processing status, error message when present, and number of extracted elements.

### `PUT /api/documents/{document_id}`

Multipart form upload with a `file` field containing the replacement PDF. Returns the document ID and queued status. Uploading identical PDF bytes leaves the existing index intact and returns `unchanged: true`.

### `POST /api/query`

JSON request:

```json
{
  "question": "What does the chart show?",
  "document_id": "<uuid>",
  "top_k": 6
}
```

`document_id` is optional; when omitted, retrieval can search across indexed documents. The response contains `answer`, image asset URLs in `images`, and retrieved source snippets in `sources`.

### `GET /api/assets/{asset_id}`

Returns an extracted image asset.


