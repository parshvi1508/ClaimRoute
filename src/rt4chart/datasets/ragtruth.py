from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel

from rt4chart.dto import Sample, TaskType


class RagTruthRecord(BaseModel):
    sample: Sample
    gold_has_any: bool
    gold_has_conflict: bool
    gold_has_baseless: bool

    # Keep raw for optional deeper analysis/debug; not used across core module boundaries.
    raw_labels: list[dict[str, Any]]


def _stable_json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _format_context(task_type: TaskType, source_info: Any) -> tuple[str, str]:
    """
    Return (context, question) for unified (C,Q,A).

    For QA: expect dict with `question` and `passages`.
    For Summary/Data2txt: context is stable JSON or string; question is empty.
    """
    if task_type == TaskType.qa:
        if not isinstance(source_info, dict):
            raise ValueError("QA source_info must be a dict")
        question = str(source_info.get("question", "")).strip()
        passages = source_info.get("passages", [])
        if isinstance(passages, list):
            context = "\n\n".join(str(p).strip() for p in passages if str(p).strip())
        else:
            context = str(passages).strip()
        return (context, question)

    # Summary / Data2txt
    question = ""
    if isinstance(source_info, str):
        context = source_info.strip()
    else:
        context = _stable_json_dumps(source_info)
    return (context, question)


def iter_ragtruth_records(
    *,
    response_jsonl: str | Path = "RAGTruth/dataset/response.jsonl",
    source_info_jsonl: str | Path = "RAGTruth/dataset/source_info.jsonl",
    split: Literal["train", "test", "all"] = "all",
    quality: Literal["good", "all"] = "good",
    task_type: TaskType | None = None,
    limit: int | None = None,
) -> Iterable[RagTruthRecord]:
    response_path = Path(response_jsonl)
    source_path = Path(source_info_jsonl)

    source_by_id: dict[str, dict[str, Any]] = {}
    with source_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            source_by_id[str(row["source_id"])] = row

    yielded = 0
    with response_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            row_split = str(row.get("split", "unknown"))
            if split != "all" and row_split != split:
                continue
            if quality != "all" and row.get("quality") != quality:
                continue

            source_id = str(row["source_id"])
            source_row = source_by_id.get(source_id)
            if source_row is None:
                continue

            try:
                record_task_type = TaskType(str(source_row.get("task_type")))
            except ValueError:
                continue
            if task_type is not None and record_task_type != task_type:
                continue

            context, question = _format_context(record_task_type, source_row.get("source_info"))
            answer = str(row.get("response", "")).strip()

            raw_labels = list(row.get("labels", []))
            label_types = {str(label.get("label_type")) for label in raw_labels}
            gold_has_conflict = any("Conflict" in lt for lt in label_types)
            gold_has_baseless = any("Baseless" in lt for lt in label_types)
            gold_has_any = bool(raw_labels)

            split_val: Literal["train", "test", "unknown"]
            if row_split == "train":
                split_val = "train"
            elif row_split == "test":
                split_val = "test"
            else:
                split_val = "unknown"

            sample = Sample(
                sample_id=str(row.get("id", f"{source_id}:{row.get('model','unknown')}")),
                dataset="RAGTruth",
                split=split_val,
                task_type=record_task_type,
                source_id=source_id,
                model=str(row.get("model")) if row.get("model") is not None else None,
                context=context,
                question=question,
                answer=answer,
            )

            yield RagTruthRecord(
                sample=sample,
                gold_has_any=gold_has_any,
                gold_has_conflict=gold_has_conflict,
                gold_has_baseless=gold_has_baseless,
                raw_labels=raw_labels,
            )

            yielded += 1
            if limit is not None and yielded >= limit:
                return
