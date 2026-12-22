from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Modality = Literal["text", "table", "chart", "diagram", "multi-hop"]


class EvalCase(BaseModel):
    id: str = Field(..., min_length=1)
    modality: Modality
    question: str = Field(..., min_length=1)
    ground_truth_pages: list[int] = Field(default_factory=list)
    reference_answer: str = Field(default="")

    @field_validator("modality", mode="before")
    @classmethod
    def _normalize_modality(cls, value: str) -> str:
        normalized = value.strip().lower().replace("_", "-")
        allowed = {"text", "table", "chart", "diagram", "multi-hop"}
        if normalized not in allowed:
            raise ValueError(f"Unsupported modality '{value}'. Expected one of {sorted(allowed)}.")
        return normalized

    @field_validator("ground_truth_pages", mode="before")
    @classmethod
    def _normalize_pages(cls, value: list[int] | None) -> list[int]:
        if not value:
            return []
        return [int(p) for p in value]


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load and validate evaluation test cases from a JSONL file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    cases: list[EvalCase] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                payload = json.loads(line)
                cases.append(EvalCase.model_validate(payload))
            except Exception as exc:
                raise ValueError(f"Invalid eval case at {dataset_path}:{line_num}: {exc}") from exc

    if not cases:
        raise ValueError(f"Evaluation dataset '{dataset_path}' contains no valid cases.")

    return cases