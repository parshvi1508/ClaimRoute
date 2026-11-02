"""
Day-2 fully-local run with Ollama for claim extraction.

Prereq (one-time):
  1. Install Ollama from https://ollama.com/download/windows
  2. ollama pull qwen2.5:7b    (or llama3.1:8b)
  3. Make sure `ollama serve` is running (it autostarts on Windows after install)

Then:
  python scripts/day2_ollama_run.py 20

Uses the real RT4CHART LLM extractor (claim decomposition + claim_type labeling),
with Ollama's OpenAI-compat endpoint. All verification stays on-device via
DeBERTa + deterministic verifiers.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Must set env before imports touch openai client
os.environ.setdefault("OPENAI_API_KEY", "ollama-local")
os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:11434/v1")
os.environ.setdefault("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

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
    verifiers = {
        ClaimType.FACTUAL: nli,
        ClaimType.NUMERIC: NumericalVerifier(),
        ClaimType.TEMPORAL: TemporalVerifier(),
        ClaimType.COMPARISON: ComparativeVerifier(nli=nli),
        ClaimType.ENTITY: nli,
        ClaimType.OTHER: nli,
    }
    return VerificationRouter(verifiers=verifiers, fallback=nli)


async def main(limit: int = 20) -> None:
    out_dir = ROOT / "outputs" / "day2_ollama"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = list(
        iter_ragtruth_records(
            response_jsonl=ROOT / "RAGTruth-Enhance" / "dataset" / "response.jsonl",
            source_info_jsonl=ROOT / "RAGTruth-Enhance" / "dataset" / "source_info.jsonl",
            split="test",
            limit=limit,
        )
    )
    print(f"[1/3] Loaded {len(records)} records; using Ollama model={OLLAMA_MODEL}")

    pipeline = ClaimRoutePipeline(
        router=build_local_router(),
        extraction_model=OLLAMA_MODEL,
        extraction_base_url=os.environ["OPENAI_BASE_URL"],
        chunking=ChunkingConfig(window_sentences=60, overlap_sentences=5),
    )

    print("[2/3] Running...")
    results = []
    for i, rec in enumerate(records, 1):
        t0 = time.perf_counter()
        try:
            det = await pipeline.averify(rec.sample)
        except Exception as e:
            print(f"      [{i}/{len(records)}] FAILED: {e}")
            continue
        elapsed = time.perf_counter() - t0
        results.append({
            "sample_id": rec.sample.sample_id,
            "task_type": rec.sample.task_type.value,
            "gold_hallucinated": rec.gold_has_any,
            "predicted_hallucinated": det.hallucinated,
            "n_claims": det.summary.n_claims,
            "n_contradicted": det.summary.n_contradicted,
            "p_hall_noisy_or": det.summary.p_hallucinated_noisy_or,
            "elapsed_sec": round(elapsed, 2),
            "claims": [
                {"text": c.claim.text[:200], "type": c.claim_type.value,
                 "status": c.status.value, "confidence": round(c.confidence, 3),
                 "verifier": c.verifier_used}
                for c in det.claims
            ],
        })
        correct = "OK" if det.hallucinated == rec.gold_has_any else "MISS"
        print(f"      [{i}/{len(records)}] {rec.sample.sample_id} "
              f"gold={rec.gold_has_any} pred={det.hallucinated} {correct} "
              f"claims={det.summary.n_claims} t={elapsed:.1f}s")

    (out_dir / "run_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in results), encoding="utf-8")

    tp = sum(1 for r in results if r["predicted_hallucinated"] and r["gold_hallucinated"])
    fp = sum(1 for r in results if r["predicted_hallucinated"] and not r["gold_hallucinated"])
    fn = sum(1 for r in results if not r["predicted_hallucinated"] and r["gold_hallucinated"])
    tn = sum(1 for r in results if not r["predicted_hallucinated"] and not r["gold_hallucinated"])
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_ = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0.0
    type_counts: dict[str, int] = {}
    for r in results:
        for c in r["claims"]:
            type_counts[c["type"]] = type_counts.get(c["type"], 0) + 1
    summary = {
        "n_samples": len(results),
        "ollama_model": OLLAMA_MODEL,
        "case_level": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                       "precision": round(prec, 3), "recall": round(rec_, 3), "f1": round(f1, 3),
                       "accuracy": round((tp + tn) / len(results), 3) if results else 0},
        "claim_type_distribution": type_counts,
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in results) / max(len(results), 1), 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n==== SUMMARY ====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 20))
