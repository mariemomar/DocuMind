
from sentence_transformers import CrossEncoder

_model = None

def get_reranker():
    global _model

    if _model is None:
        _model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    return _model


def rerank(
    question: str,
    documents: list[str],
    top_k: int = 6,
):
    if not documents:
        return []

    model = get_reranker()

    pairs = [
        (question, document)
        for document in documents
    ]

    scores = model.predict(pairs)

    ranked = sorted(
        zip(range(len(documents)), scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )

    return [
        {
            "index": idx,
            "score": float(score),
            "content": documents[idx],
        }
        for idx, score in ranked[:top_k]
    ]
