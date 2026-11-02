"""
Full-set evaluation on Kaggle GPU. Produces real research numbers.

Runs 2 variants on RAGTruth-Enhance test set:
  A) ClaimRoute (routed) — type-router -> {NLI, numerical, temporal, comparative}
  B) NLI-only ablation    — every claim -> NLI (no routing)

For each variant:
  - Case-level TP/FP/FN/TN, Precision/Recall/F1, Accuracy
  - Per-claim-type status breakdown
  - Latency per sample
  - Bootstrap 95% CI on F1 (1000 resamples)

Writes:
  /kaggle/working/results/variant_A.jsonl
  /kaggle/working/results/variant_B.jsonl
  /kaggle/working/results/summary.json

Env knobs:
  CLAIMROUTE_LIMIT  (int)   cap samples (default 400 for a 2-3 hr run)
  CLAIMROUTE_SEED   (int)   bootstrap/sampling seed (default 7)
  NLI_MODEL         (str)   default MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
  NLI_DEVICE        (str)   default cuda
  CLAIMROUTE_WINDOW (int)   sentence-window for chunking (default 40)
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LIMIT = int(os.environ.get("CLAIMROUTE_LIMIT", "400"))
SEED = int(os.environ.get("CLAIMROUTE_SEED", "7"))
WINDOW = int(os.environ.get("CLAIMROUTE_WINDOW", "40"))
OVERLAP = int(os.environ.get("CLAIMROUTE_OVERLAP", "5"))

os.environ.setdefault("NLI_DEVICE", "cuda")
os.environ.setdefault("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")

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


def build_router_routed(nli: NLIVerifier) -> VerificationRouter:
    return VerificationRouter(
        verifiers={
            ClaimType.FACTUAL:    nli,
            ClaimType.NUMERIC:    NumericalVerifier(),
            ClaimType.TEMPORAL:   TemporalVerifier(),
            ClaimType.COMPARISON: ComparativeVerifier(nli=nli),
            ClaimType.ENTITY:     nli,
            ClaimType.OTHER:      nli,
        },
        fallback=nli,
    )


def build_router_nli_only(nli: NLIVerifier) -> VerificationRouter:
    """Ablation: every claim to NLI, bypasses routing to specialised verifiers."""
    return VerificationRouter(
        verifiers={ct: nli for ct in ClaimType},
        fallback=nli,
    )


def _bootstrap_f1(preds: list[int], golds: list[int], n_iter: int = 1000, seed: int = 7) -> dict:
    rng = random.Random(seed)
    n = len(preds)
    f1s = []
    for _ in range(n_iter):
        idx = [rng.randrange(n) for _ in range(n)]
        p = [preds[i] for i in idx]; g = [golds[i] for i in idx]
        tp = sum(1 for a, b in zip(p, g) if a and b)
        fp = sum(1 for a, b in zip(p, g) if a and not b)
        fn = sum(1 for a, b in zip(p, g) if not a and b)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    f1s.sort()
    return {"mean": round(statistics.mean(f1s), 4),
            "lo_95": round(f1s[int(0.025 * n_iter)], 4),
            "hi_95": round(f1s[int(0.975 * n_iter)], 4),
            "stdev": round(statistics.pstdev(f1s), 4)}


async def _run_variant(name: str, pipeline: ClaimRoutePipeline, records: list, out_path: Path) -> dict:
    print(f"\n{'=' * 60}\nVariant {name}: {len(records)} samples\n{'=' * 60}")
    rows = []
    t_total = time.perf_counter()
    for i, rec in enumerate(records, 1):
        t0 = time.perf_counter()
        try:
            det = await pipeline.averify(rec.sample)
        except Exception as e:
            print(f"  [{i}/{len(records)}] FAIL {rec.sample.sample_id}: {e}")
            continue
        elapsed = time.perf_counter() - t0
        row = {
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
            "claims": [
                {"text": c.claim.text[:300], "type": c.claim_type.value,
                 "status": c.status.value, "confidence": round(c.confidence, 3),
                 "verifier": c.verifier_used}
                for c in det.claims
            ],
        }
        rows.append(row)
        if i <= 10 or i % 20 == 0:
            correct = "OK" if det.hallucinated == rec.gold_has_any else "MISS"
            print(f"  [{i:>4}/{len(records)}] {rec.sample.sample_id} "
                  f"gold={int(rec.gold_has_any)} pred={int(det.hallucinated)} {correct} "
                  f"claims={det.summary.n_claims:>2} t={elapsed:>5.1f}s")

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # metrics
    preds = [int(r["predicted_hallucinated"]) for r in rows]
    golds = [int(r["gold_hallucinated"]) for r in rows]
    tp = sum(1 for p, g in zip(preds, golds) if p and g)
    fp = sum(1 for p, g in zip(preds, golds) if p and not g)
    fn = sum(1 for p, g in zip(preds, golds) if not p and g)
    tn = sum(1 for p, g in zip(preds, golds) if not p and not g)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(rows) if rows else 0.0

    # per-task
    per_task = {}
    for r in rows:
        t = r["task_type"]
        per_task.setdefault(t, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        p, g = r["predicted_hallucinated"], r["gold_hallucinated"]
        if p and g: per_task[t]["tp"] += 1
        elif p: per_task[t]["fp"] += 1
        elif g: per_task[t]["fn"] += 1
        else: per_task[t]["tn"] += 1
    for t, c in per_task.items():
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        r_ = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        c["precision"] = round(p, 3); c["recall"] = round(r_, 3)
        c["f1"] = round(2 * p * r_ / (p + r_), 3) if (p + r_) else 0.0

    # per-claim-type status
    per_type_status = {}
    verifier_counts = {}
    for r in rows:
        for c in r["claims"]:
            per_type_status.setdefault(c["type"], {}).setdefault(c["status"], 0)
            per_type_status[c["type"]][c["status"]] += 1
            verifier_counts[c["verifier"]] = verifier_counts.get(c["verifier"], 0) + 1

    bootstrap = _bootstrap_f1(preds, golds, n_iter=1000, seed=SEED)

    return {
        "variant": name,
        "n_samples": len(rows),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "precision": round(prec, 4), "recall": round(rec, 4),
                      "f1": round(f1, 4), "accuracy": round(acc, 4)},
        "bootstrap_f1_95ci": bootstrap,
        "per_task": per_task,
        "per_claim_type_status": per_type_status,
        "verifier_counts": verifier_counts,
        "latency": {
            "mean_sec": round(statistics.mean([r["elapsed_sec"] for r in rows]), 2),
            "total_sec": round(time.perf_counter() - t_total, 1),
            "p50": round(statistics.median([r["elapsed_sec"] for r in rows]), 2),
            "p95": round(sorted([r["elapsed_sec"] for r in rows])[int(0.95 * len(rows))], 2) if rows else 0,
        },
    }


async def main() -> None:
    out_dir = Path("/kaggle/working/results") if Path("/kaggle/working").exists() else ROOT / "outputs" / "kaggle_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {out_dir}")

    # Try both expected data roots (local vs Kaggle)
    data_root = None
    for cand in [ROOT / "RAGTruth-Enhance" / "dataset",
                 Path("/kaggle/input/claimroute-src") / "RAGTruth-Enhance" / "dataset"]:
        if (cand / "response.jsonl").exists():
            data_root = cand
            break
    if data_root is None:
        raise RuntimeError("Could not find RAGTruth-Enhance dataset")
    print(f"Data root: {data_root}")

    all_records = list(iter_ragtruth_records(
        response_jsonl=data_root / "response.jsonl",
        source_info_jsonl=data_root / "source_info.jsonl",
        split="test",
    ))
    print(f"Loaded {len(all_records)} test records")

    rng = random.Random(SEED)
    rng.shuffle(all_records)
    records = all_records[:LIMIT]
    halluc_rate = sum(1 for r in records if r.gold_has_any) / len(records)
    print(f"Sampled {len(records)} records; hallucination rate {halluc_rate:.3f}")

    # Shared NLI model (one load, reused across variants)
    nli = NLIVerifier(device=os.environ.get("NLI_DEVICE", "cuda"))
    nli._load()

    chunking = ChunkingConfig(window_sentences=WINDOW, overlap_sentences=OVERLAP)

    # Variant A: routed
    pipeline_A = ClaimRoutePipeline(
        router=build_router_routed(nli),
        extractor=LocalSentenceExtractor(),
        chunking=chunking,
    )
    summary_A = await _run_variant("A_routed", pipeline_A, records, out_dir / "variant_A.jsonl")

    # Variant B: NLI-only (no routing)
    pipeline_B = ClaimRoutePipeline(
        router=build_router_nli_only(nli),
        extractor=LocalSentenceExtractor(),
        chunking=chunking,
    )
    summary_B = await _run_variant("B_nli_only", pipeline_B, records, out_dir / "variant_B.jsonl")

    # Delta
    delta = {
        "A_minus_B_f1": round(summary_A["confusion"]["f1"] - summary_B["confusion"]["f1"], 4),
        "A_minus_B_accuracy": round(summary_A["confusion"]["accuracy"] - summary_B["confusion"]["accuracy"], 4),
        "A_latency_speedup_x": round(summary_B["latency"]["mean_sec"] / summary_A["latency"]["mean_sec"], 2)
            if summary_A["latency"]["mean_sec"] > 0 else None,
    }

    summary = {
        "config": {"limit": LIMIT, "seed": SEED, "window": WINDOW, "overlap": OVERLAP,
                   "nli_model": os.environ["NLI_MODEL"],
                   "nli_device": os.environ.get("NLI_DEVICE", "cuda"),
                   "n_total_test": len(all_records),
                   "halluc_rate_in_sample": round(halluc_rate, 4)},
        "A_routed": summary_A,
        "B_nli_only": summary_B,
        "delta_A_vs_B": delta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(json.dumps({"A_routed_f1": summary_A["confusion"]["f1"],
                      "B_nli_only_f1": summary_B["confusion"]["f1"],
                      "A_minus_B_f1": delta["A_minus_B_f1"],
                      "A_bootstrap_95ci": summary_A["bootstrap_f1_95ci"],
                      "B_bootstrap_95ci": summary_B["bootstrap_f1_95ci"],
                      "A_latency_mean_s": summary_A["latency"]["mean_sec"],
                      "B_latency_mean_s": summary_B["latency"]["mean_sec"],
                      "speedup_x": delta["A_latency_speedup_x"]}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
