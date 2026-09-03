from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from rt4chart.datasets.records import GroundednessRecord
from rt4chart.dto import DetectionResult
from rt4chart.eval.io import write_claims_csv, write_pred_answer_spans_csv, write_samples_csv
from rt4chart.eval.metrics import binary_metrics
from rt4chart.eval.stage2_ablation import maybe_write_metrics_stage2_ablation_json


def evaluate_ragtruth(
    *,
    records: Sequence[GroundednessRecord],
    results: list[DetectionResult],
    outdir: str | Path,
) -> dict[str, float]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    results_by_id = {r.sample.sample_id: r for r in results}
    write_claims_csv(outdir / "claims.csv", results)
    write_samples_csv(outdir / "samples.csv", records=records, results=results_by_id)
    if any(isinstance(r.metadata, dict) and "pred_answer_spans" in r.metadata for r in results):
        write_pred_answer_spans_csv(outdir / "pred_answer_spans.csv", results)

    eval_records: list[GroundednessRecord] = []
    n_skipped = 0
    for r in records:
        res = results_by_id.get(r.sample.sample_id)
        if res is None:
            continue
        if bool(res.metadata.get("skipped")):
            n_skipped += 1
            continue
        eval_records.append(r)

    y_true_any = [r.gold_has_any for r in eval_records]
    y_true_conflict = [r.gold_has_conflict for r in eval_records]
    y_true_baseless = [r.gold_has_baseless for r in eval_records]

    y_pred_any = [results_by_id[r.sample.sample_id].summary.hallucinated for r in eval_records]
    y_pred_conflict = [
        any(j.status.value == "contradicted" for j in results_by_id[r.sample.sample_id].judgements)
        for r in eval_records
    ]
    y_pred_baseless = [
        any(j.status.value == "not_in_context" for j in results_by_id[r.sample.sample_id].judgements)
        for r in eval_records
    ]

    m_any = binary_metrics(y_true_any, y_pred_any)
    m_conflict = binary_metrics(y_true_conflict, y_pred_conflict)
    m_baseless = binary_metrics(y_true_baseless, y_pred_baseless)

    report = {
        "sample_any_precision": m_any.precision,
        "sample_any_recall": m_any.recall,
        "sample_any_f1": m_any.f1,
        "sample_any_accuracy": m_any.accuracy,
        "type_conflict_precision": m_conflict.precision,
        "type_conflict_recall": m_conflict.recall,
        "type_conflict_f1": m_conflict.f1,
        "type_conflict_accuracy": m_conflict.accuracy,
        "type_baseless_precision": m_baseless.precision,
        "type_baseless_recall": m_baseless.recall,
        "type_baseless_f1": m_baseless.f1,
        "type_baseless_accuracy": m_baseless.accuracy,
        "n_evaluated": float(len(y_true_any)),
        "n_samples": float(len(y_true_any)),
        "n_skipped": float(n_skipped),
        "n_total_results": float(len(results_by_id)),
    }
    (outdir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    maybe_write_metrics_stage2_ablation_json(outdir=outdir, eval_records=eval_records, results_by_id=results_by_id)
    return report


def evaluate_conflict_only(
    *,
    records: Sequence[GroundednessRecord],
    results: list[DetectionResult],
    outdir: str | Path,
) -> dict[str, float]:
    """
    Conflict-only evaluation: ignore baseless/unsupported spans and treat "hallucination"
    as "conflict present".
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    results_by_id = {r.sample.sample_id: r for r in results}
    write_claims_csv(outdir / "claims.csv", results)
    write_samples_csv(outdir / "samples.csv", records=records, results=results_by_id)
    if any(isinstance(r.metadata, dict) and "pred_answer_spans" in r.metadata for r in results):
        write_pred_answer_spans_csv(outdir / "pred_answer_spans.csv", results)

    eval_records: list[GroundednessRecord] = []
    n_skipped = 0
    for r in records:
        res = results_by_id.get(r.sample.sample_id)
        if res is None:
            continue
        if bool(res.metadata.get("skipped")):
            n_skipped += 1
            continue
        eval_records.append(r)

    y_true_conflict = [r.gold_has_conflict for r in eval_records]
    y_pred_conflict = [
        any(j.status.value == "contradicted" for j in results_by_id[r.sample.sample_id].judgements)
        for r in eval_records
    ]

    m_conflict = binary_metrics(y_true_conflict, y_pred_conflict)
    report = {
        "label_mode_conflict_only": 1.0,
        "conflict_precision": m_conflict.precision,
        "conflict_recall": m_conflict.recall,
        "conflict_f1": m_conflict.f1,
        "conflict_accuracy": m_conflict.accuracy,
        "n_evaluated": float(len(y_true_conflict)),
        "n_samples": float(len(y_true_conflict)),
        "n_skipped": float(n_skipped),
        "n_total_results": float(len(results_by_id)),
    }
    (outdir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report


def evaluate_any_only(
    *,
    records: Sequence[GroundednessRecord],
    results: list[DetectionResult],
    outdir: str | Path,
) -> dict[str, float]:
    """
    Any-only evaluation: treat "hallucination" as "any unsupported/conflicting content present".

    This uses `gold_has_any` as truth and `DetectionSummary.hallucinated` as prediction, and
    intentionally does not break down conflict vs baseless types.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    results_by_id = {r.sample.sample_id: r for r in results}
    write_claims_csv(outdir / "claims.csv", results)
    write_samples_csv(outdir / "samples.csv", records=records, results=results_by_id)
    if any(isinstance(r.metadata, dict) and "pred_answer_spans" in r.metadata for r in results):
        write_pred_answer_spans_csv(outdir / "pred_answer_spans.csv", results)

    eval_records: list[GroundednessRecord] = []
    n_skipped = 0
    for r in records:
        res = results_by_id.get(r.sample.sample_id)
        if res is None:
            continue
        if bool(res.metadata.get("skipped")):
            n_skipped += 1
            continue
        eval_records.append(r)

    y_true_any = [r.gold_has_any for r in eval_records]
    y_pred_any = [results_by_id[r.sample.sample_id].summary.hallucinated for r in eval_records]

    m_any = binary_metrics(y_true_any, y_pred_any)
    report = {
        "label_mode_any_only": 1.0,
        "any_precision": m_any.precision,
        "any_recall": m_any.recall,
        "any_f1": m_any.f1,
        "any_accuracy": m_any.accuracy,
        "n_evaluated": float(len(y_true_any)),
        "n_samples": float(len(y_true_any)),
        "n_skipped": float(n_skipped),
        "n_total_results": float(len(results_by_id)),
    }
    (outdir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report
