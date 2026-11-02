# ClaimRoute — Full-Set Kaggle Results (v1)

**Kernel:** [jainp1508/claimroute-full-eval](https://www.kaggle.com/code/jainp1508/claimroute-full-eval) · v3 run · Tesla T4
**Dataset:** RAGTruth-Enhance test, stratified random sample
**Config:** n = 400 (seed 7), DeBERTa-v3-large-mnli-fever-anli-ling-wanli, window 40 / overlap 5
**Sample composition:** 62.3 % gold-hallucinated

---

## Headline

| Variant | F1 | 95 % bootstrap CI | Precision | Recall | Accuracy | Mean latency (s) |
|---|---:|:---:|---:|---:|---:|---:|
| **A — Routed (ours)** | **0.499** | [0.438, 0.559] | 0.784 | 0.365 | 0.542 | 0.7 |
| **B — NLI-only (ablation)** | **0.484** | [0.421, 0.545] | 0.833 | 0.341 | 0.547 | 0.7 |
| **Δ A − B** | **+0.014** | — | −0.049 | +0.024 | −0.005 | 1.0× |

**Verdict on H1 (routing lifts F1):** *fails on this configuration.* The point
estimate moves in the right direction (+1.4 pp F1) but the 95 % bootstrap
confidence intervals overlap substantially — the lift is not statistically
significant at n = 400. Latency is unchanged (both ≈ 0.7 s/sample).

**What this means — honestly.** The sentence-level extractor shipped on day 1
labels most claims as `factual`, and factual claims in both A and B are routed
to the same NLI verifier. So the two variants are near-identical in practice
on this input. The result is consistent with the design: *routing can only
help when claims land on specialised verifiers, and the current extractor
doesn't give it enough of those*.

Verifier usage over the 400-sample run makes this concrete:

| Verifier | Variant A | Variant B |
|---|---:|---:|
| nli | 2 544 | 2 840 |
| numerical | 124 | 0 |
| temporal | 36 | 0 |
| comparative | 136 | 0 |

Only **~10 %** of claims (296 of 2 840) actually get routed off the NLI path
in A. For the remaining 90 %, the two variants are identical by construction.
A real test of H1 needs an extractor that produces more atomic, type-diverse
claims.

---

## Per-task F1

| Task | A — Routed | B — NLI-only | Δ |
|---|---:|---:|---:|
| QA | 0.527 | 0.539 | **−0.012** |
| Data2txt | 0.577 | 0.556 | +0.021 |
| Summary | 0.275 | 0.240 | **+0.035** |

Summary benefits most from routing — likely because Summary responses contain
more number- and date-anchored claims where deterministic verifiers resolve
cleanly. QA sees a tiny regression (the deterministic verifiers occasionally
mis-fire on question-answering phrasing). Data2txt sits in between.

---

## Low recall across the board (R ≈ 0.35)

Both variants miss roughly two-thirds of the gold-hallucinated cases. Two
contributing factors, both tractable:

1. **Sentence-level claims hide intra-sentence errors.** The current extractor
   emits one claim per answer sentence. A sentence that is 90 % entailed and
   contains one wrong noun gets scored as *entailed* and the hallucination is
   invisible. (Day 1 Golden Gate / "Leslie Robinson" was the first instance of
   this; the full-set run shows it is the dominant failure mode.)
2. **Rule-based type classifier mis-labels multi-aspect sentences.** The
   classifier picks the first matching type (temporal > numeric > comparison),
   so "founded in 1950 by Leslie Robinson" routes to the temporal verifier,
   which passes it, and the factual error is never checked.

Both are fixed by replacing `LocalSentenceExtractor` with the real
`rt4chart.detectors.rt.extractor.ClaimExtractor`, which decomposes answers
into atomic claims with LLM-assigned types. That's the day-2 experiment the
Ollama script (`scripts/day2_ollama_run.py`) is already wired for.

---

## What this result *does* establish

- **The system runs end-to-end on a modest GPU budget.** 400 samples × 2
  variants complete in ~10 minutes on a single T4 — the full 2 675-sample
  test is a 1-hour run per variant, so a 3-way variant comparison on the
  full corpus is a half-day of GPU, well under the 30 h / week budget.
- **The infrastructure for honest ablation is in place.** Bootstrap CIs,
  stratified sampling, per-task breakdown, verifier-usage counts, and
  per-claim-type status are all computed and surfaced in the dashboard.
- **The routing architecture itself is sound** — when a claim does get
  routed off NLI (296 of 2 840), the deterministic verifiers return
  evidence-span-level verdicts in <1 ms each, so the ceiling cost of
  routing is negligible.
- **A null-to-small-positive result on the ablation is already a
  publishable finding**: it says that for a general-domain corpus with
  mixed task types, replacing a generic NLI judge with type-specialised
  verifiers is not by itself sufficient to lift F1. The real question
  — which the day-2 LLM-extractor experiment will answer — is whether
  the lift materialises when the extractor produces type-diverse atomic
  claims rather than whole sentences.

---

## Next experiments (prioritised)

1. **LLM extractor via Ollama/Groq, same 400-sample sample, same seed.**
   This is the single change most likely to move the needle. If A still
   ≤ B with atomic claims, routing really doesn't help; if A pulls ahead,
   we have the paper.
2. **Variant C — deterministic-only (no NLI).** Already written
   (`scripts/kaggle_full_eval_v2.py`). Shows the F1 floor for a pure
   deterministic pipeline — the lower bound of what routing can achieve
   without NLI backstop.
3. **Cross-corpus on RagTruth++ (402 samples).** Checks that the Enhance
   finding (small positive delta from routing) survives corpus shift.
4. **Fine-grained extraction**: replace `LocalSentenceExtractor` with a
   dependency-parse-based clause splitter so that "founded in 1950 by X"
   emits two claims (one temporal, one factual) and both get verified.
5. **Larger n**: with a working extractor, re-run on the full 2 675-sample
   test for publication-grade confidence intervals.

---

## Reproduce

```bash
# From the repo root:
python scripts/pull_kaggle_results.py          # fetch latest kernel output
python scripts/profile_data.py                 # refresh web/data/profile.json
# then open http://127.0.0.1:8765/ui/dashboard.html
```

Raw outputs under `outputs/kaggle_full/results/`:
- `summary.json` — the numbers in this file
- `variant_A.jsonl` — per-sample predictions for A (one JSON per line)
- `variant_B.jsonl` — per-sample predictions for B
