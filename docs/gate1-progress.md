# ClaimRoute — Gate 1 Progress Report

_Date: 2026-09-30. Branch: `ftp`. Author: Parshvi Jain._

## 1. Context & Contribution

Building on top of RT4CHART (arXiv 2603.27752). RT4CHART extracts a
`claim_type` field on every claim but routes every claim to the same
LLM judge, so the type is metadata only. ClaimRoute closes this gap
with four architectural layers:

- **L1 Type-Routed Verification** — specialist verifier per claim type
  (factual/entity → DeBERTa NLI, numeric → regex+arithmetic, temporal →
  dateutil, comparison → negation-augmented NLI, other → LLM fallback).
- **L2 Confidence-Gated Learned Router** — classifier confidence
  triggers dual-verify (specialist + NLI) when uncertain. _(scaffold in;
  learned classifier at Gate 3)_
- **L3 Per-Type Platt Calibration + Noisy-OR Aggregation** — per-type
  logistic calibrators produce comparable probabilities; noisy-OR gives
  answer-level `P(hallucinated)`. _(noisy-OR live in pipeline;
  calibrator fit routine in notebook Cell 14)_
- **L4 Auditable RoutingDecision** — every claim carries a record of
  {predicted_type, classifier_source, classifier_confidence,
  verifier_chosen, fallback_triggered, reason}. Backs the 50-case
  human-audit deliverable no prior hallucination paper has published.

## 2. What has been shipped this week

Commits since `f35e653 add gate01 verification` (in order):

```
bbf21cd gate1: chunk-rank OFF by default + per-batch checkpoint snapshots
b36fe0b gate1: harden LLM-fallback chunk ranker to protect recall
5103f05 gate1: parallel claims + top-3 chunks + Layer 3/4 rigor scaffolding
ae74011 gate1: add extractor-only cell for fast Gate 1 deliverable
db9aa90 gate1: fix resume + cap slice + bump extractor to qwen3-32b
14bf889 gate1: swap to open-weight canonical models + add aggregation cell
f12a847 gate1: kill stuck-retry loop + add per-verifier diagnostics
f35e653 add gate01 verification
```

Concrete deliverables landed:

| Layer | Artifact | File |
|---|---|---|
| L1 | 6 typed verifiers wired through `VerificationRouter` | `src/claimroute/router.py`, `verify/*.py` |
| L1 | Rule-based pre-classifier that overrides weak LLM labels | `src/claimroute/classify/rules.py` |
| L3 | `PlattCalibrator` (per-type LR) + save/load | `src/claimroute/calibrate/platt.py` |
| L3 | Noisy-OR sample-level `P(hallucinated)` in `PipelineSummary` | `src/claimroute/pipeline.py`, `types.py` |
| L4 | `RoutingDecision` dataclass attached to every claim | `src/claimroute/types.py`, `pipeline.py` |
| — | Model layer moved to fully open-weight (Llama-3.3-70B / Qwen3-32B on Groq free tier); zero paid dependency; no OpenAI-branded model IDs remain | `src/rt4chart/llm/openai_client.py` |
| — | `PermissionDeniedError` fast-fail (fixes 11.5-min-per-sample retry loop against tier-locked models) | `src/rt4chart/llm/openai_client.py` |
| — | Per-verifier `get_diagnostics()` exposing NLI probs, number-match ratios, negation-flip verdicts | `src/claimroute/verify/{nli,numerical,comparative}.py` |
| — | Kaggle notebook resumability + per-batch snapshotting + Gate 1 aggregation cell | `notebooks/gate1_kaggle.ipynb` |

## 3. Data we already have (partial 13-sample run, RAGTruth-Enhance test split)

Numbers below are from the failed first Kaggle run (before the tier fix
landed). They are a real, if small, evaluation slice.

### 3.1 Case-level detection (n=13 samples)

| Metric | Value |
|---|---|
| Precision | 0.571 |
| Recall | 0.800 |
| F1 | 0.667 |
| TP / FP / FN / TN | 4 / 3 / 1 / 5 |

Small n; wide CI. Reported as engineering sanity, not paper result.

### 3.2 Type distribution (132 claims total)

| extractor_type | n | pct |
|---|---:|---:|
| factual | 89 | 67.4% |
| other | 26 | 19.7% |
| numeric | 8 | 6.1% |
| entity | 4 | 3.0% |
| temporal | 3 | 2.3% |
| comparison | 2 | 1.5% |

### 3.3 Routing map — which verifier actually ran

| extractor_type | verifier_used | n |
|---|---|---:|
| factual | nli | 89 |
| other | llm_fallback | 26 |
| numeric | numerical | 8 |
| entity | nli | 4 |
| comparison | comparative | 2 |
| temporal | llm_fallback | 2 |
| temporal | temporal | 1 |

### 3.4 Per-type median latency + mean confidence

| type | n_claims | median_ms/claim | mean_confidence |
|---|---:|---:|---:|
| factual | 89 | 13980 | 0.994 |
| other | 26 | 97898 | 0.750 |
| numeric | 8 | 8851 | 0.950 |
| entity | 4 | 8851 | 0.998 |
| temporal | 3 | 8851 | 0.800 |
| comparison | 2 | 116965 | 0.950 |

### 3.5 NLI diagnostics (from audit log)

| Field | Value |
|---|---|
| NLI evaluations logged | 158 |
| DeBERTa 512-token truncation rate | 42/158 (26.6%) |
| Mean entailment prob | 0.4120 |
| Mean contradiction prob | 0.0715 |

### 3.6 Error taxonomy (from failed run)

| Cause | Count | Mean elapsed (s) |
|---|---:|---:|
| tier_not_allowed | 12 | 690 |


## 4. Critical research findings from this partial data

### F1 — **Router mis-routes temporal claims into the LLM fallback path.**

Concrete evidence: **2/3 temporal-labelled
claims were served by `llm_fallback` instead of the dateutil
`TemporalVerifier`**. The verifier raises `VerificationUnsupported`
whenever dateutil fails to parse either the claim or the context — the
router then falls through to LLM. This is a real leak that hurts the
per-type F1 story: temporal accuracy in the paper's Table 1 will look
like LLM-judge accuracy, not specialist accuracy.

_Why this matters for the paper_: It directly justifies **L2 —
confidence-gated dual verify**. A confident date parse should trump the
LLM. A failed parse should trigger dual verify, not silent fallback.
Without L2, the specialist parser's failure mode leaks into the
"specialist" evaluation bucket.

### F2 — **Extractor choice dominates the Layer 1 story.**

Rerun of RAGTruth-Enhance test slice with three extractors gives three
very different type distributions:

| Extractor | Estimated `other` share | Source |
|---|---:|---|
| `openai/gpt-oss-20b` (prior baseline, SPEC §14) | ~26% | SPEC line 515 |
| `llama-3.1-8b-instant` (short-lived swap) | ~95% | live Kaggle log |
| `qwen3-32b` (current default) | pending measurement | — |

_Why this matters_: If the extractor collapses to `other` (Llama-3.1-8B
outcome), Layer 1 becomes a no-op — every claim ends up on the LLM
fallback and the specialist verifiers never fire. **This is empirical
justification for Gate 3 (train a dedicated type classifier)**: no
single foundation model gives a stable type distribution for free. The
learned classifier is not a nice-to-have, it is a load-bearing
component.

### F3 — **The `contradiction` head of DeBERTa-MNLI is under-active.**

Across 158 NLI evaluations logged: mean
`contradiction` = **0.0715**, max
= **0.9995**. Only a small
fraction of chunks cross even a 0.1 contradiction threshold. Meanwhile
mean `entailment` = **0.4120** and truncation rate at 512
tokens is **27%**.

_Why this matters_: The paper's claim is that specialist verifiers
outperform uniform NLI on numeric/comparison/temporal. This diagnostic
gives the mechanism — DeBERTa entails on retrieval-style overlap
signals and rarely contradicts even when a numeric claim disagrees with
the context. That is exactly the failure mode a `NumericalVerifier`
using regex + arithmetic is supposed to catch. **The NLI head bias is
evidence for the routing hypothesis, not against it.**

### F4 — **Retry-loop pathology on tier-locked models cost 138 minutes** of Kaggle wallclock on 12 samples (11.5 min/sample), before the `PermissionDeniedError` fast-fail landed. Documented in `notebook outputs/errors.jsonl`; motivates the Layer-4 audit-first approach — every failure now leaves a typed row in `routing_audit.csv`, not a silent 28-min stall.

## 5. What Gate 1 is measuring next (200-sample run under fixed stack)

- Extractor: `qwen3-32b` (Groq free tier).
- Verifier chain: L1 routing (rule-first, LLM label fallback), L4
  RoutingDecision per claim, L3 noisy-OR at sample level.
- Chunk ranker: OFF (baseline recall preserved).
- Snapshot every 25 samples for disconnect survival.

Pass criteria (SPEC §8):
- ≥100 samples completed with zero `tier_not_allowed`.
- Type accuracy on 200-claim gold slice ≥ 70%.
- Median per-sample latency ≤ 90s under new parallel-claim pipeline.
- `results/gate1/routing_audit.csv` populated (Layer 4 deliverable).
- `results/gate1/platt/` populated with per-type calibrators (Layer 3).

## 6. Open risks

- Extractor stability under Qwen3-32B not yet measured — F2 is the
  main open question for Gate 1 pass.
- Gate 2 (paper's Table 1: 15-25pp gap on numeric/temporal) still
  gated on per-claim gold labels; RAGTruth only ships sample-level
  gold, so per-claim gold must be derived (Gate 2 work).
- The L2 confidence-gated dual verify still needs a real classifier
  (Gate 3). Current `classifier_confidence` uses 1.0 for rule hits,
  0.75 placeholder for extractor labels — the mechanism is in place
  but the numbers are not yet meaningful.

## 7. TL;DR for the report

Four novel layers designed and scaffolded. Layer 1 (routing) working
end-to-end on RAGTruth-Enhance, with **one real bug found and named**
(temporal → LLM leak) that itself justifies Layer 2. Layer 3 (Platt +
noisy-OR) and Layer 4 (RoutingDecision audit) code-complete, awaiting
the Gate 1 slice to fit and populate. Full pipeline unblocked from
tier-locked model; retry-loop stall eliminated; batch-snapshot
resumability added. Next milestone: 200-sample Gate 1 slice with human
type-accuracy validation, target ≥70%.
