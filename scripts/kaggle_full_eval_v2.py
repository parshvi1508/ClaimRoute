"""
Full-set evaluation v2: 3 variants x 2 corpora, bootstrap CI.

Variants (all share one DeBERTa-v3-large instance):
  A — Routed (ours):     numeric -> regex+arith, temporal -> dateutil,
                         comparison -> neg-aug NLI, factual/entity/other -> NLI
  B — NLI-only:          every claim -> NLI (ablates routing)
  C — Deterministic-only: numeric/temporal/comparison -> det verifiers;
                         everything else -> 'not_in_context' (no NLI fallback).
                         Shows the floor: routing without NLI backstop.

Corpora:
  - RAGTruth-Enhance test (reference)
  - RagTruth++ test (cross-corpus generalisation; smaller, 402 recs)

Env:
  CLAIMROUTE_LIMIT      per-corpus cap (default 1200 for Enhance, 400 for ++)
  CLAIMROUTE_PP_LIMIT   optional override for the ++ cap
  CLAIMROUTE_SEED       default 7
  NLI_MODEL             default large
  NLI_DEVICE            default cuda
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

LIMIT = int(os.environ.get("CLAIMROUTE_LIMIT", "1200"))
PP_LIMIT = int(os.environ.get("CLAIMROUTE_PP_LIMIT", "400"))
SEED = int(os.environ.get("CLAIMROUTE_SEED", "7"))
WINDOW = int(os.environ.get("CLAIMROUTE_WINDOW", "40"))
OVERLAP = int(os.environ.get("CLAIMROUTE_OVERLAP", "5"))

os.environ.setdefault("NLI_DEVICE", "cuda")
os.environ.setdefault("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")

from claimroute.extract.local import LocalSentenceExtractor
from claimroute.pipeline import ClaimRoutePipeline
from claimroute.router import VerificationRouter
from claimroute.types import ClaimType, VerificationResult, VerificationCost
from claimroute.verify.base import Verifier
from claimroute.verify.comparative import ComparativeVerifier
from claimroute.verify.nli import NLIVerifier
from claimroute.verify.numerical import NumericalVerifier
from claimroute.verify.temporal import TemporalVerifier
from rt4chart.datasets.ragtruth import iter_ragtruth_records
from rt4chart.datasets.ragtruth_pp import iter_ragtruth_plus_plus_records
from rt4chart.detectors.rt.config import ChunkingConfig
from rt4chart.dto import JudgementStatus


class _NullVerifier(Verifier):
    """Returns not_in_context with low confidence. Used by variant C for
    types with no deterministic verifier (factual/entity/other)."""

    @property
    def name(self) -> str: return "null"

    async def averify(self, claim, chunks) -> VerificationResult:
        return VerificationResult(
            claim_id=claim.claim_id,
            status=JudgementStatus.not_in_context,
            confidence=0.5,
            evidence_spans=[],
            verifier_used=self.name,
            cost=VerificationCost(api_calls=0, tokens_used=0, compute_ms=0.1),
            raw_scores={},
        )


def router_A(nli: NLIVerifier) -> VerificationRouter:
    return VerificationRouter(verifiers={
        ClaimType.FACTUAL:    nli,
        ClaimType.NUMERIC:    NumericalVerifier(),
        ClaimType.TEMPORAL:   TemporalVerifier(),
        ClaimType.COMPARISON: ComparativeVerifier(nli=nli),
        ClaimType.ENTITY:     nli,
        ClaimType.OTHER:      nli,
    }, fallback=nli)


def router_B(nli: NLIVerifier) -> VerificationRouter:
    return VerificationRouter(verifiers={ct: nli for ct in ClaimType}, fallback=nli)


def router_C() -> VerificationRouter:
    nul = _NullVerifier()
    return VerificationRouter(verifiers={
        ClaimType.FACTUAL:    nul,
        ClaimType.NUMERIC:    NumericalVerifier(),
        ClaimType.TEMPORAL:   TemporalVerifier(),
        ClaimType.COMPARISON: nul,
        ClaimType.ENTITY:     nul,
        ClaimType.OTHER:      nul,
    }, fallback=nul)


def _bootstrap_f1(preds, golds, n_iter=1000, seed=7):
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
    print(f"\n>>> variant {name}: {len(records)} samples")
    rows = []
    t0_total = time.perf_counter()
    for i, rec in enumerate(records, 1):
        t0 = time.perf_counter()
        try:
            det = await pipeline.averify(rec.sample)
        except Exception as e:
            print(f"  [{i}/{len(records)}] FAIL {rec.sample.sample_id}: {e}")
            continue
        elapsed = time.perf_counter() - t0
        rows.append({
            "sample_id": rec.sample.sample_id,
            "task_type": rec.sample.task_type.value,
            "gold_hallucinated": rec.gold_has_any,
            "predicted_hallucinated": det.hallucinated,
            "n_claims": det.summary.n_claims,
            "n_contradicted": det.summary.n_contradicted,
            "n_entailed": det.summary.n_entailed,
            "n_not_in_context": det.summary.n_not_in_context,
            "p_hall_noisy_or": det.summary.p_hallucinated_noisy_or,
            "elapsed_sec": round(elapsed, 2),
            "claims": [
                {"text": c.claim.text[:300], "type": c.claim_type.value,
                 "status": c.status.value, "confidence": round(c.confidence, 3),
                 "verifier": c.verifier_used}
                for c in det.claims
            ],
        })
        if i <= 5 or i % 50 == 0:
            correct = "OK" if det.hallucinated == rec.gold_has_any else "MISS"
            print(f"  [{i:>4}/{len(records)}] gold={int(rec.gold_has_any)} "
                  f"pred={int(det.hallucinated)} {correct} t={elapsed:>5.1f}s")

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")

    preds = [int(r["predicted_hallucinated"]) for r in rows]
    golds = [int(r["gold_hallucinated"]) for r in rows]
    tp = sum(1 for p, g in zip(preds, golds) if p and g)
    fp = sum(1 for p, g in zip(preds, golds) if p and not g)
    fn = sum(1 for p, g in zip(preds, golds) if not p and g)
    tn = sum(1 for p, g in zip(preds, golds) if not p and not g)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_ = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0.0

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

    per_type_status = {}
    verifier_counts = {}
    for r in rows:
        for c in r["claims"]:
            per_type_status.setdefault(c["type"], {}).setdefault(c["status"], 0)
            per_type_status[c["type"]][c["status"]] += 1
            verifier_counts[c["verifier"]] = verifier_counts.get(c["verifier"], 0) + 1

    return {
        "variant": name, "n_samples": len(rows),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "precision": round(prec, 4), "recall": round(rec_, 4),
                      "f1": round(f1, 4),
                      "accuracy": round((tp + tn) / max(len(rows), 1), 4)},
        "bootstrap_f1_95ci": _bootstrap_f1(preds, golds, 1000, SEED),
        "per_task": per_task,
        "per_claim_type_status": per_type_status,
        "verifier_counts": verifier_counts,
        "latency": {
            "mean_sec": round(statistics.mean([r["elapsed_sec"] for r in rows]), 2),
            "p50": round(statistics.median([r["elapsed_sec"] for r in rows]), 2),
            "p95": round(sorted([r["elapsed_sec"] for r in rows])[int(0.95 * len(rows))], 2) if rows else 0,
            "total_sec": round(time.perf_counter() - t0_total, 1),
        },
    }


def _load_enhance():
    cands = [
        ROOT / "RAGTruth-Enhance" / "dataset",
        Path("/kaggle/input/claimroute-src") / "RAGTruth-Enhance" / "dataset",
    ]
    for c in cands:
        if (c / "response.jsonl").exists():
            return list(iter_ragtruth_records(
                response_jsonl=c / "response.jsonl",
                source_info_jsonl=c / "source_info.jsonl",
                split="test"))
    raise RuntimeError("RAGTruth-Enhance not found")


def _load_pp():
    cands = [ROOT / "ragtruth-plus-plus",
             Path("/kaggle/input/claimroute-src") / "ragtruth-plus-plus"]
    for c in cands:
        if (c / "messages.csv").exists():
            try:
                return list(iter_ragtruth_plus_plus_records(data_dir=c, split="test"))
            except Exception as e:
                print(f"[warn] RagTruth++ load failed from {c}: {e}")
                return []
    print("[warn] RagTruth++ not found; skipping cross-corpus")
    return []


async def main():
    out_dir = Path("/kaggle/working/results") if Path("/kaggle/working").exists() else ROOT / "outputs" / "kaggle_full_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    enhance_all = _load_enhance()
    pp_all = _load_pp()
    print(f"[1] Enhance test={len(enhance_all)}, RagTruth++={len(pp_all)}")

    rng = random.Random(SEED)
    rng.shuffle(enhance_all)
    enhance = enhance_all[:LIMIT]
    rng.shuffle(pp_all)
    pp = pp_all[:PP_LIMIT]
    print(f"[2] Sampled Enhance={len(enhance)} (halluc {sum(r.gold_has_any for r in enhance)/max(len(enhance),1):.3f}) "
          f"PP={len(pp)} (halluc {sum(r.gold_has_any for r in pp)/max(len(pp),1):.3f})")

    nli = NLIVerifier(device=os.environ.get("NLI_DEVICE", "cuda"))
    nli._load()
    chunking = ChunkingConfig(window_sentences=WINDOW, overlap_sentences=OVERLAP)
    extractor = LocalSentenceExtractor()

    pipe_A = ClaimRoutePipeline(router=router_A(nli), extractor=extractor, chunking=chunking)
    pipe_B = ClaimRoutePipeline(router=router_B(nli), extractor=extractor, chunking=chunking)
    pipe_C = ClaimRoutePipeline(router=router_C(),    extractor=extractor, chunking=chunking)

    summary = {
        "config": {"limit_enhance": LIMIT, "limit_pp": PP_LIMIT, "seed": SEED,
                   "window": WINDOW, "overlap": OVERLAP,
                   "nli_model": os.environ["NLI_MODEL"],
                   "nli_device": os.environ.get("NLI_DEVICE", "cuda")},
        "enhance": {}, "ragtruth_pp": {},
    }

    # Enhance corpus
    print("\n########## Corpus: RAGTruth-Enhance ##########")
    summary["enhance"]["A_routed"]     = await _run_variant("A_routed",     pipe_A, enhance, out_dir / "enhance_A.jsonl")
    summary["enhance"]["B_nli_only"]   = await _run_variant("B_nli_only",   pipe_B, enhance, out_dir / "enhance_B.jsonl")
    summary["enhance"]["C_det_only"]   = await _run_variant("C_det_only",   pipe_C, enhance, out_dir / "enhance_C.jsonl")
    A, B, C = summary["enhance"]["A_routed"], summary["enhance"]["B_nli_only"], summary["enhance"]["C_det_only"]
    summary["enhance"]["deltas"] = {
        "A_minus_B_f1": round(A["confusion"]["f1"] - B["confusion"]["f1"], 4),
        "A_minus_C_f1": round(A["confusion"]["f1"] - C["confusion"]["f1"], 4),
        "A_speedup_vs_B_x": round(B["latency"]["mean_sec"] / A["latency"]["mean_sec"], 2)
            if A["latency"]["mean_sec"] > 0 else None,
    }

    # Cross-corpus
    if pp:
        print("\n########## Corpus: RagTruth++ (cross-corpus) ##########")
        summary["ragtruth_pp"]["A_routed"]   = await _run_variant("A_routed",   pipe_A, pp, out_dir / "pp_A.jsonl")
        summary["ragtruth_pp"]["B_nli_only"] = await _run_variant("B_nli_only", pipe_B, pp, out_dir / "pp_B.jsonl")
        summary["ragtruth_pp"]["C_det_only"] = await _run_variant("C_det_only", pipe_C, pp, out_dir / "pp_C.jsonl")
        A2, B2, C2 = summary["ragtruth_pp"]["A_routed"], summary["ragtruth_pp"]["B_nli_only"], summary["ragtruth_pp"]["C_det_only"]
        summary["ragtruth_pp"]["deltas"] = {
            "A_minus_B_f1": round(A2["confusion"]["f1"] - B2["confusion"]["f1"], 4),
            "A_minus_C_f1": round(A2["confusion"]["f1"] - C2["confusion"]["f1"], 4),
        }

    (out_dir / "summary_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Mirror into summary.json so the existing pull/dashboard code picks it up
    enhance = summary["enhance"]
    (out_dir / "summary.json").write_text(json.dumps({
        "config": summary["config"],
        "A_routed": enhance["A_routed"],
        "B_nli_only": enhance["B_nli_only"],
        "delta_A_vs_B": {
            "A_minus_B_f1": enhance["deltas"]["A_minus_B_f1"],
            "A_minus_B_accuracy": round(enhance["A_routed"]["confusion"]["accuracy"] - enhance["B_nli_only"]["confusion"]["accuracy"], 4),
            "A_latency_speedup_x": enhance["deltas"].get("A_speedup_vs_B_x"),
        },
        "C_det_only": enhance.get("C_det_only"),
        "cross_corpus_ragtruth_pp": summary.get("ragtruth_pp"),
    }, indent=2), encoding="utf-8")

    print("\n########## FINAL ##########")
    print(json.dumps({
        "enhance_A_f1": enhance["A_routed"]["confusion"]["f1"],
        "enhance_B_f1": enhance["B_nli_only"]["confusion"]["f1"],
        "enhance_C_f1": enhance["C_det_only"]["confusion"]["f1"],
        "enhance_delta_A_minus_B": enhance["deltas"]["A_minus_B_f1"],
        "pp_A_f1": summary.get("ragtruth_pp", {}).get("A_routed", {}).get("confusion", {}).get("f1"),
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
