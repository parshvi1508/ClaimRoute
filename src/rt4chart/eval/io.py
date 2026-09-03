from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from rt4chart.datasets.records import GroundednessRecord
from rt4chart.dto import DetectionResult


def _json_dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _spans_to_json(spans) -> str:
    return _json_dumps([s.model_dump() for s in spans])


def _statuses_to_json(statuses) -> str:
    return _json_dumps([getattr(s, "value", str(s)) for s in statuses])


def write_claims_csv(path: str | Path, results: Iterable[DetectionResult]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "source_id",
        "split",
        "task_type",
        "model",
        "claim_id",
        "claim_text",
        "claim_type",
        "status",
        "evidence_spans",
        "instability",
        "mutation_inversion_failed",
        "notes",
        "mutation_text",
        "mutation_status",
        "mutation_evidence_spans",
        "mutation_notes",
        "selfcheck_support_prob",
        "selfcheck_n_runs",
        "selfcheck_votes",
        "selfcheck_score",
        "selfcheck_prompt_votes",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            claims_by_id = {c.claim_id: c for c in result.claims}
            for judgement in result.judgements:
                claim = claims_by_id.get(judgement.claim_id)
                writer.writerow(
                    {
                        "sample_id": result.sample.sample_id,
                        "source_id": result.sample.source_id or "",
                        "split": result.sample.split,
                        "task_type": result.sample.task_type.value,
                        "model": result.sample.model or "",
                        "claim_id": judgement.claim_id,
                        "claim_text": claim.text if claim else "",
                        "claim_type": claim.claim_type if claim else "",
                        "status": judgement.status.value,
                        "evidence_spans": _spans_to_json(judgement.evidence_spans),
                        "instability": str(bool(judgement.instability)),
                        "mutation_inversion_failed": str(bool(judgement.mutation_inversion_failed)),
                        "notes": judgement.notes or "",
                        "mutation_text": judgement.mutation_text or "",
                        "mutation_status": judgement.mutation_status.value
                        if judgement.mutation_status is not None
                        else "",
                        "mutation_evidence_spans": _spans_to_json(judgement.mutation_evidence_spans),
                        "mutation_notes": judgement.mutation_notes or "",
                        "selfcheck_support_prob": judgement.selfcheck_support_prob
                        if judgement.selfcheck_support_prob is not None
                        else "",
                        "selfcheck_n_runs": judgement.selfcheck_n_runs if judgement.selfcheck_n_runs is not None else "",
                        "selfcheck_votes": _statuses_to_json(judgement.selfcheck_votes),
                        "selfcheck_score": judgement.selfcheck_score if judgement.selfcheck_score is not None else "",
                        "selfcheck_prompt_votes": _json_dumps(list(judgement.selfcheck_prompt_votes)),
                    }
                )


def write_samples_csv(
    path: str | Path,
    *,
    records: Iterable[GroundednessRecord],
    results: dict[str, DetectionResult],
) -> None:
    """
    Write sample-level CSV by joining record.sample_id -> DetectionResult.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "source_id",
        "split",
        "task_type",
        "model",
        "skipped",
        "skip_reason",
        "gold_has_any",
        "gold_has_conflict",
        "gold_has_baseless",
        "pred_hallucinated",
        "pred_has_conflict",
        "pred_has_baseless",
        "total_claims",
        "entailed",
        "contradicted",
        "not_in_context",
        "instability_claims",
        "mutation_failed_claims",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            result = results.get(record.sample.sample_id)
            if result is None:
                continue
            skipped = bool(result.metadata.get("skipped")) if result.metadata else False
            skip_reason = str(result.metadata.get("skip_reason") or "") if skipped else ""
            pred_has_conflict = any(j.status.value == "contradicted" for j in result.judgements) if not skipped else False
            pred_has_baseless = any(j.status.value == "not_in_context" for j in result.judgements) if not skipped else False
            writer.writerow(
                {
                    "sample_id": record.sample.sample_id,
                    "source_id": record.sample.source_id or "",
                    "split": record.sample.split,
                    "task_type": record.sample.task_type.value,
                    "model": record.sample.model or "",
                    "skipped": str(skipped),
                    "skip_reason": skip_reason,
                    "gold_has_any": str(bool(record.gold_has_any)),
                    "gold_has_conflict": str(bool(record.gold_has_conflict)),
                    "gold_has_baseless": str(bool(record.gold_has_baseless)),
                    "pred_hallucinated": "" if skipped else str(bool(result.summary.hallucinated)),
                    "pred_has_conflict": "" if skipped else str(bool(pred_has_conflict)),
                    "pred_has_baseless": "" if skipped else str(bool(pred_has_baseless)),
                    "total_claims": "" if skipped else result.summary.total_claims,
                    "entailed": "" if skipped else result.summary.entailed,
                    "contradicted": "" if skipped else result.summary.contradicted,
                    "not_in_context": "" if skipped else result.summary.not_in_context,
                    "instability_claims": "" if skipped else result.summary.instability_claims,
                    "mutation_failed_claims": "" if skipped else result.summary.mutation_failed_claims,
                }
            )


def write_pred_answer_spans_csv(path: str | Path, results: Iterable[DetectionResult]) -> None:
    """
    Write predicted hallucination spans in *answer character offsets* when available.

    Detectors that produce answer spans should store a list of dicts under:
      `DetectionResult.metadata["pred_answer_spans"]`
    with keys: start, end, text, confidence(optional), label_type(optional).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "source_id",
        "split",
        "task_type",
        "model",
        "span_start",
        "span_end",
        "span_text",
        "span_confidence",
        "span_label_type",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            spans = []
            if result.metadata:
                spans = list(result.metadata.get("pred_answer_spans") or [])
            if not spans:
                continue
            for sp in spans:
                if not isinstance(sp, dict):
                    continue
                writer.writerow(
                    {
                        "sample_id": result.sample.sample_id,
                        "source_id": result.sample.source_id or "",
                        "split": result.sample.split,
                        "task_type": result.sample.task_type.value,
                        "model": result.sample.model or "",
                        "span_start": sp.get("start", ""),
                        "span_end": sp.get("end", ""),
                        "span_text": sp.get("text", ""),
                        "span_confidence": sp.get("confidence", ""),
                        "span_label_type": sp.get("label_type", "any"),
                    }
                )
