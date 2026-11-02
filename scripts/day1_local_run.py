"""
Day-1 fully-local run. No API calls. No Ollama needed.

Uses LocalSentenceExtractor (spaCy sentence split + rule-based type labeling)
and a local-only router (NLI for everything that isn't numerical/temporal/
comparative, which have deterministic verifiers).

Writes outputs to outputs/day1_local/.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import os

os.environ.setdefault("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")

from claimroute.extract.local import LocalSentenceExtractor
from claimroute.pipeline import ClaimRoutePipeline
from claimroute.router import VerificationRouter
from claimroute.types import ClaimType
from claimroute.verify.comparative import ComparativeVerifier
from claimroute.verify.nli import NLIVerifier
from claimroute.verify.numerical import NumericalVerifier
from claimroute.verify.temporal import TemporalVerifier
from rt4chart.datasets.ragtruth import iter_ragtruth_records
from rt4chart.detectors.rt.config import ChunkingConfig


def build_local_router() -> VerificationRouter:
    nli = NLIVerifier(device="cpu")
    numerical = NumericalVerifier()
    temporal = TemporalVerifier()
    comparative = ComparativeVerifier(nli=nli)
    verifiers = {
        ClaimType.FACTUAL: nli,
        ClaimType.NUMERIC: numerical,
        ClaimType.TEMPORAL: temporal,
        ClaimType.COMPARISON: comparative,
        ClaimType.ENTITY: nli,
        ClaimType.OTHER: nli,  # no LLM fallback in local mode
    }
    return VerificationRouter(verifiers=verifiers, fallback=nli)


async def main(limit: int = 5) -> None:
    out_dir = ROOT / "outputs" / "day1_local"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading {limit} RAGTruth-Enhance records...")
    records = list(
        iter_ragtruth_records(
            response_jsonl=ROOT / "RAGTruth-Enhance" / "dataset" / "response.jsonl",
            source_info_jsonl=ROOT / "RAGTruth-Enhance" / "dataset" / "source_info.jsonl",
            split="test",
            limit=limit,
        )
    )
    print(f"      got {len(records)} records")

    print("[2/4] Building local pipeline (LocalExtractor + NLI + deterministic)...")
    pipeline = ClaimRoutePipeline(
        router=build_local_router(),
        extractor=LocalSentenceExtractor(),
        chunking=ChunkingConfig(window_sentences=60, overlap_sentences=5),
    )

    print("[3/4] Running pipeline (first call downloads DeBERTa ~1.6GB, be patient)...")
    results = []
    for i, rec in enumerate(records, start=1):
        t0 = time.perf_counter()
        det = await pipeline.averify(rec.sample)
        elapsed = time.perf_counter() - t0
        results.append({
            "sample_id": rec.sample.sample_id,
            "task_type": rec.sample.task_type.value,
            "gold_hallucinated": rec.gold_has_any,
            "predicted_hallucinated": det.hallucinated,
            "n_claims": det.summary.n_claims,
            "n_entailed": det.summary.n_entailed,
            "n_contradicted": det.summary.n_contradicted,
            "n_not_in_context": det.summary.n_not_in_context,
            "p_hall_noisy_or": det.summary.p_hallucinated_noisy_or,
            "elapsed_sec": round(elapsed, 2),
            "claim_types": {
                ct: sum(1 for c in det.claims if c.claim_type.value == ct)
                for ct in sorted({c.claim_type.value for c in det.claims})
            },
            "claims": [
                {
                    "text": c.claim.text[:200],
                    "type": c.claim_type.value,
                    "status": c.status.value,
                    "confidence": round(c.confidence, 3),
                    "verifier": c.verifier_used,
                    "p_hall": c.calibrated_prob_hallucinated,
                }
                for c in det.claims
            ],
        })
        correct = "OK" if det.hallucinated == rec.gold_has_any else "MISS"
        print(
            f"      [{i}/{len(records)}] {rec.sample.sample_id} "
            f"gold={rec.gold_has_any} pred={det.hallucinated} {correct} "
            f"claims={det.summary.n_claims} contra={det.summary.n_contradicted} "
            f"t={elapsed:.1f}s"
        )

    print("[4/4] Writing outputs...")
    (out_dir / "run_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in results),
        encoding="utf-8",
    )

    # Case-level accuracy
    tp = sum(1 for r in results if r["predicted_hallucinated"] and r["gold_hallucinated"])
    fp = sum(1 for r in results if r["predicted_hallucinated"] and not r["gold_hallucinated"])
    fn = sum(1 for r in results if not r["predicted_hallucinated"] and r["gold_hallucinated"])
    tn = sum(1 for r in results if not r["predicted_hallucinated"] and not r["gold_hallucinated"])
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    summary = {
        "n_samples": len(results),
        "case_level": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
            "accuracy": round((tp + tn) / len(results), 3) if results else 0,
        },
        "total_claims": sum(r["n_claims"] for r in results),
        "total_contradicted": sum(r["n_contradicted"] for r in results),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in results) / max(len(results), 1), 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n==== SUMMARY ====")
    print(json.dumps(summary, indent=2))
    print(f"\nOutputs: {out_dir}")


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    asyncio.run(main(limit))
