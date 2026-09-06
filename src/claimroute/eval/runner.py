from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from claimroute.eval.cost import CostReport
from claimroute.eval.per_type import PerTypeReport, evaluate_per_type
from claimroute.pipeline import ClaimRoutePipeline
from claimroute.types import ClaimType, VerificationResult
from rt4chart.datasets.ragtruth import RagTruthRecord, iter_ragtruth_records


def _collect_typed_results(
    pipeline: ClaimRoutePipeline,
    records: list[RagTruthRecord],
    concurrency: int = 4,
) -> tuple[list[tuple[VerificationResult, ClaimType, bool]], CostReport, list[dict]]:
    all_results: list[tuple[VerificationResult, ClaimType, bool]] = []
    cost_report = CostReport()
    raw_log: list[dict] = []

    async def _run():
        sem = asyncio.Semaphore(concurrency)

        async def _one(rec: RagTruthRecord):
            async with sem:
                t0 = time.perf_counter()
                det = await pipeline.averify(rec.sample)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                for cj in det.claims:
                    vr = VerificationResult(
                        claim_id=cj.claim.claim_id,
                        status=cj.status,
                        confidence=cj.confidence,
                        evidence_spans=cj.evidence_spans or [],
                        verifier_used=cj.verifier_used,
                    )
                    all_results.append((vr, cj.claim_type, rec.gold_has_any))
                    cost_report.add(cj.claim_type, cj.cost)

                raw_log.append({
                    "sample_id": rec.sample.sample_id,
                    "gold_hallucinated": rec.gold_has_any,
                    "predicted_hallucinated": det.hallucinated,
                    "n_claims": det.summary.n_claims,
                    "n_contradicted": det.summary.n_contradicted,
                    "elapsed_ms": round(elapsed_ms, 1),
                })

        await asyncio.gather(*[_one(r) for r in records])

    asyncio.run(_run())
    return all_results, cost_report, raw_log


def run_gate1_evaluation(
    *,
    response_jsonl: str | Path,
    source_info_jsonl: str | Path,
    output_dir: str | Path,
    split: str = "test",
    limit: int | None = None,
    concurrency: int = 4,
    calibration_dir: str | Path | None = None,
) -> PerTypeReport:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline_kwargs = {}
    if calibration_dir:
        from claimroute.calibrate.platt import PlattCalibrator
        pipeline_kwargs["calibrator"] = PlattCalibrator.load(Path(calibration_dir))

    pipeline = ClaimRoutePipeline(**pipeline_kwargs)

    records = list(iter_ragtruth_records(
        response_jsonl=response_jsonl,
        source_info_jsonl=source_info_jsonl,
        split=split,
        limit=limit,
    ))

    results, cost_report, raw_log = _collect_typed_results(pipeline, records, concurrency)
    report = evaluate_per_type(results)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(report.summary(), indent=2),
        encoding="utf-8",
    )

    cost_path = output_dir / "cost.json"
    cost_path.write_text(
        json.dumps(cost_report.summary(), indent=2),
        encoding="utf-8",
    )

    log_path = output_dir / "run_log.jsonl"
    with log_path.open("w", encoding="utf-8") as f:
        for entry in raw_log:
            f.write(json.dumps(entry) + "\n")

    routing_stats: dict[str, int] = {}
    for _, ct, _ in results:
        routing_stats[ct.value] = routing_stats.get(ct.value, 0) + 1
    routing_path = output_dir / "routing_stats.json"
    routing_path.write_text(
        json.dumps(routing_stats, indent=2),
        encoding="utf-8",
    )

    return report
