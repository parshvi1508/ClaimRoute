from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Literal

import pandas as pd
from huggingface_hub import snapshot_download
from pydantic import BaseModel

from rt4chart.dto import Sample, TaskType


class RagTruthPlusPlusRecord(BaseModel):
    sample: Sample
    gold_has_any: bool
    gold_has_conflict: bool
    gold_has_baseless: bool

    # Normalized to be compatible with RAGTruth-style downstream reporting.
    # Keys: label_type, start, end, text, meta
    raw_labels: list[dict[str, Any]]


_QA_FIRST_LINE = "Briefly answer the following question:"
_SUMMARY_PREFIX = "Summarize the following news within"


def _safe_json_loads(s: str) -> dict[str, Any]:
    try:
        v = json.loads(s)
    except Exception:
        return {}
    return v if isinstance(v, dict) else {}


def _infer_task_type(user_prompt: str) -> TaskType:
    first = (user_prompt.splitlines()[:1] or [""])[0].strip()
    if first == _QA_FIRST_LINE:
        return TaskType.qa
    if first.startswith(_SUMMARY_PREFIX):
        return TaskType.summary
    raise ValueError(f"Unsupported RagTruth++ prompt first line: {first!r}")


def _strip_trailing_output_marker(text: str) -> str:
    # Many prompts end with a literal 'output:' marker on the last line.
    return re.sub(r"\n?\s*output:\s*$", "", text, flags=re.IGNORECASE).strip()


def _parse_qa_prompt(user_prompt: str) -> tuple[str, str]:
    """
    Return (context, question) for QA prompts.

    Expected shape (loose):
      Briefly answer the following question:
      <question>
      ...
      passage 1:<text>
      passage 2:<text>
      passage 3:<text>
    """
    lines = [ln.rstrip() for ln in user_prompt.splitlines()]
    if not lines or lines[0].strip() != _QA_FIRST_LINE:
        raise ValueError("Not a QA prompt")

    question = ""
    for ln in lines[1:]:
        if ln.strip():
            question = ln.strip()
            break
    if not question:
        raise ValueError("QA prompt missing question line")

    matches = list(
        re.finditer(
            r"(?ms)^\s*passage\s*\d+\s*:(.*?)(?=^\s*passage\s*\d+\s*:|\Z)",
            user_prompt,
        )
    )
    passages = [m.group(1).strip() for m in matches if m.group(1).strip()]
    if not passages:
        raise ValueError("QA prompt missing passages")

    context = "\n\n".join(passages)
    return (context, question)


def _parse_summary_prompt(user_prompt: str) -> tuple[str, str]:
    """
    Return (context, question) for Summary prompts.

    We treat the *news article* as context and keep question empty.
    """
    lines = user_prompt.splitlines()
    if not lines:
        raise ValueError("Empty prompt")
    first = lines[0].strip()
    if not first.startswith(_SUMMARY_PREFIX):
        raise ValueError("Not a Summary prompt")

    remainder = "\n".join(lines[1:]).strip()
    context = _strip_trailing_output_marker(remainder)
    return (context, "")


def _format_context_question(task_type: TaskType, user_prompt: str) -> tuple[str, str]:
    if task_type == TaskType.qa:
        return _parse_qa_prompt(user_prompt)
    if task_type == TaskType.summary:
        return _parse_summary_prompt(user_prompt)
    raise ValueError(f"Unsupported task_type for RagTruth++: {task_type}")


def _ensure_ragtruth_pp_dir(data_dir: str | Path | None) -> Path:
    if data_dir is None:
        data_dir = Path("data/ragtruth-plus-plus")
    data_dir = Path(data_dir)

    messages_path = data_dir / "messages.csv"
    spans_path = data_dir / "hallucination_spans.csv"
    if messages_path.exists() and spans_path.exists():
        return data_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/tmp/rt4chart_hf_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="blue-guardrails/ragtruth-plus-plus",
        repo_type="dataset",
        local_dir=str(data_dir),
        cache_dir=str(cache_dir),
    )
    return data_dir


def iter_ragtruth_plus_plus_records(
    *,
    data_dir: str | Path | None = None,
    split: Literal["test", "unknown"] = "test",
    quality: Literal["good", "bad", "all"] = "good",
    task_type: TaskType | None = None,
    limit: int | None = None,
) -> Iterable[RagTruthPlusPlusRecord]:
    """
    Load RagTruth++ (blue-guardrails/ragtruth-plus-plus) from HuggingFace.

    Notes:
    - The upstream dataset ships as two CSVs: messages + hallucination spans.
    - It does not include train/test split; we default to split='test'.
    - We infer TaskType from the prompt first line (QA vs Summary).
    """
    data_dir = _ensure_ragtruth_pp_dir(data_dir)
    messages = pd.read_csv(data_dir / "messages.csv")
    spans = pd.read_csv(data_dir / "hallucination_spans.csv")

    # Group spans by the assistant message they refer to.
    spans_by_message: dict[str, list[dict[str, Any]]] = {}
    for row in spans.to_dict(orient="records"):
        msg_id = str(row.get("message_stable_id") or "")
        if not msg_id:
            continue
        spans_by_message.setdefault(msg_id, []).append(row)

    yielded = 0
    # Each thread should be exactly (user prompt, assistant response), but keep this robust.
    for thread_id, thread_df in messages.groupby("message_thread_stable_id", sort=False):
        thread = thread_df.sort_values("position")
        user_rows = thread[thread["role"] == "user"]
        assistant_rows = thread[thread["role"] == "assistant"]
        if user_rows.empty or assistant_rows.empty:
            continue

        user = user_rows.iloc[-1]
        assistant = assistant_rows.iloc[-1]
        user_prompt = str(user.get("text") or "")
        answer = str(assistant.get("text") or "")
        meta = _safe_json_loads(str(user.get("meta") or ""))
        model = str(meta.get("model") or "") or None
        source_id = str(meta.get("original_id") or "") or None
        row_quality = str(meta.get("quality") or "").strip().lower()
        if quality != "all" and row_quality and row_quality != quality:
            continue

        try:
            record_task_type = _infer_task_type(user_prompt)
        except ValueError:
            continue
        if task_type is not None and record_task_type != task_type:
            continue

        try:
            context, question = _format_context_question(record_task_type, user_prompt)
        except ValueError:
            continue

        assistant_msg_id = str(assistant.get("stable_id") or "")
        raw_spans = spans_by_message.get(assistant_msg_id, [])

        # Normalize to RAGTruth-like label dicts (used by existing eval reports).
        raw_labels: list[dict[str, Any]] = []
        for sp in raw_spans:
            label = str(sp.get("label") or "")
            start = sp.get("start_pos")
            end = sp.get("end_pos")
            span_text = str(sp.get("span_text") or "")
            reasoning = sp.get("reasoning")
            raw_labels.append(
                {
                    "label_type": label,
                    "start": int(start) if start is not None else None,
                    "end": int(end) if end is not None else None,
                    "text": span_text,
                    "meta": str(reasoning) if reasoning is not None and str(reasoning) != "nan" else "",
                }
            )

        label_types = {str(lab.get("label_type") or "") for lab in raw_labels}
        gold_has_conflict = any("Conflict" in lt for lt in label_types) or any(
            lt.strip() == "Incorrect Refusal" for lt in label_types
        )
        gold_has_baseless = any("Baseless" in lt for lt in label_types)
        gold_has_any = bool(raw_labels)

        sample = Sample(
            sample_id=str(thread_id),
            dataset="RAGTruth++",
            split=split,
            task_type=record_task_type,
            source_id=source_id,
            model=model,
            context=context,
            question=question,
            answer=answer,
        )

        yield RagTruthPlusPlusRecord(
            sample=sample,
            gold_has_any=gold_has_any,
            gold_has_conflict=gold_has_conflict,
            gold_has_baseless=gold_has_baseless,
            raw_labels=raw_labels,
        )

        yielded += 1
        if limit is not None and yielded >= limit:
            return
