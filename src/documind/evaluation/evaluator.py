import json
from collections import defaultdict
from sqlalchemy.orm import Session
from src.documind.evaluation.sample_loader import EvalCase
from src.documind.generation.vlm_generator import generate_multimodal_answer
from src.documind.ingestion.vlm_captioner import get_groq_client
from src.documind.retrieval.hybrid_retriever import retrieve_multimodal

JUDGE_MODEL = "openai/gpt-oss-120b"  
PASS_THRESHOLD = 0.7


def _judge_score(prompt: str) -> tuple[float, str]:
    resp = get_groq_client().chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    score = float(data.get("score", 0.0))
    return max(0.0, min(1.0, score)), str(data.get("reason", ""))


def evaluate_suite(db: Session, cases: list[EvalCase], top_k: int = 5) -> dict:
    per_case = []
    by_modality: dict[str, list[dict]] = defaultdict(list)

    total_cases = len(cases)
    for case_number, case in enumerate(cases, start=1):
        retrieval = retrieve_multimodal(db, question=case.question, top_k=top_k)
        elements = retrieval["elements"]
        asset_ids = retrieval["image_asset_ids"]

        retrieved_pages = [el.page_number for el in elements]
        gt_set = set(case.ground_truth_pages)
        hits = [p for p in retrieved_pages if p in gt_set]
        recall_at_k = len(set(hits)) / len(gt_set) if gt_set else 1.0

        mrr = 0.0
        for rank, page in enumerate(retrieved_pages, start=1):
            if page in gt_set:
                mrr = 1.0 / rank
                break

        # Evaluation sends many requests through the on-demand vision model.
        # Keep both text and image input modest to stay under Groq's ITPM cap.
        answer, _ = generate_multimodal_answer(
            db,
            case.question,
            elements,
            asset_ids,
            max_context_chars=3000,
            max_images=1,
        )
        context_text = "\n\n".join(f"[Page {el.page_number}] {el.content}" for el in elements)

        rel_score, rel_reason = _judge_score(
            f"Rate from 0.0 to 1.0 how relevant the retrieved context is to answering the question.\n"
            f"Return JSON: {{\"score\": float, \"reason\": str}}\n"
            f"Question: {case.question}\nContext:\n{context_text[:6000]}"
        )
        faith_score, faith_reason = _judge_score(
            f"Rate from 0.0 to 1.0 whether every claim in the generated answer is supported by the context "
            f"(no unsupported extrapolations). Return JSON: {{\"score\": float, \"reason\": str}}\n"
            f"Context:\n{context_text[:6000]}\nAnswer:\n{answer}"
        )
        corr_score, corr_reason = _judge_score(
            f"Rate from 0.0 to 1.0 how factually correct and complete the generated answer is compared to the reference answer.\n"
            f"Return JSON: {{\"score\": float, \"reason\": str}}\n"
            f"Question: {case.question}\nReference: {case.reference_answer}\nAnswer: {answer}"
        )

        record = {
            "id": case.id,
            "modality": case.modality,
            "question": case.question,
            "recall_at_k": round(recall_at_k, 4),
            "mrr": round(mrr, 4),
            "context_relevance": round(rel_score, 4),
            "faithfulness": round(faith_score, 4),
            "answer_correctness": round(corr_score, 4),
            "answer": answer,
            "reasons": {
                "context_relevance": rel_reason,
                "faithfulness": faith_reason,
                "answer_correctness": corr_reason,
            },
        }
        per_case.append(record)
        by_modality[case.modality].append(record)
        print(f"Evaluation progress: {case_number}/{total_cases} cases finished (case {case.id}).")

    def _agg(rows: list[dict]) -> dict:
        if not rows:
            return {}
        metrics = ["recall_at_k", "mrr", "context_relevance", "faithfulness", "answer_correctness"]
        return {m: round(sum(r[m] for r in rows) / len(rows), 4) for m in metrics}

    summary = {
        "overall": _agg(per_case),
        "by_modality": {mod: _agg(rows) for mod, rows in by_modality.items()},
        "passed_cases": sum(r["answer_correctness"] >= PASS_THRESHOLD for r in per_case),
        "total_cases": total_cases,
        "pass_threshold": PASS_THRESHOLD,
    }
    return {"summary": summary, "results": per_case}
