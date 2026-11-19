# ClaimRoute — Research Plan & Measurement Design

**Last updated:** 2026-11-03

---

## Research question

RT4CHART extracts a `claim_type` for every claim (factual / numeric /
temporal / comparison / entity / other) but routes every claim through the
same LLM-based entailment judge. **Does routing claims to type-specialised
verifiers improve case-level hallucination detection on RAGTruth-Enhance,
and if so, which claim types drive the gain?**

Independent domain studies (FinGround, LegalHalluLens, RAGShield) report
that claim-type influences detection accuracy by 38–43 pp, but no general-
domain system in the reviewed literature routes verification by type.
ClaimRoute is the first to close that loop.

---

## Hypotheses

- **H1 (ablation)**: A type-routed pipeline (A) has strictly higher
  case-level F1 than a single-NLI pipeline (B) on the same samples, with
  non-overlapping 95% bootstrap CIs.
- **H2 (per-type)**: The gain in A over B is concentrated in `numeric` and
  `temporal` claims, where deterministic verifiers (regex + arithmetic,
  dateutil) outperform generic NLI.
- **H3 (cost)**: A reduces mean per-sample latency vs B because
  deterministic verifiers are 100–1000× faster than DeBERTa inference, and
  because routed NLI runs on fewer claims per sample.

A fourth hypothesis (**H4**, replacing NLI with GPT-4o-mini judge, i.e.
reproducing RT4CHART) requires a hosted LLM and is out of scope for the
on-device run. We will add it as a third variant once an LLM endpoint is
available.

---

## Design

### Dataset

RAGTruth-Enhance test split (full set is 450 unique source contexts × ~6
generator models = ~2 700 responses). We take a seeded random sample of
`LIMIT` responses (default 400) to keep the Kaggle T4 budget bounded. The
sample is drawn **once per seed** so A and B see identical cases.

### Variants (both share one DeBERTa-v3-large instance for fairness)

| Variant | Router behaviour | Verifiers in play |
|---|---|---|
| **A — Routed (ours)** | `claim_type` → specialised verifier | NLI (factual/entity/other), numerical (regex+arith), temporal (dateutil), comparative (neg-aug NLI) |
| **B — NLI-only (ablation)** | Every claim → NLI, regardless of type | DeBERTa-v3-large only |

Both use `LocalSentenceExtractor` (spaCy sentence split + rule-based type
labels). Chunking: `window=40, overlap=5`. All other hyperparameters are
held constant so any delta between A and B is attributable to routing.

### Metrics

- **Case-level**: Precision, Recall, F1, Accuracy on hallucinated-vs-clean.
- **Confidence**: 1 000-iter bootstrap 95% CI on case-level F1.
- **Per-task**: F1 broken down by task_type (QA / Summary / Data2txt).
- **Per-claim-type**: {entailed, contradicted, not_in_context} counts per
  type, verifier-usage counts.
- **Latency**: mean, p50, p95, total wall-clock per variant.

### Pass criteria

- **H1 passes** if A's bootstrap 95% CI lower bound exceeds B's point
  estimate (standard non-overlap-of-CI test).
- **H2 passes** if the A-vs-B lift in per-type contradicted/entailed
  accuracy is largest for `numeric` or `temporal`.
- **H3 passes** if A's mean latency is at least 10% lower than B's.

Negative or null results are also publishable — they would show that
routing to deterministic verifiers *does not* help on general-domain data,
which is itself a non-trivial finding against the domain-study motivation.

---

## Where the numbers come from

Local 5-sample run on CPU was a smoke test (F1 = 1.00, 23 claims, 4
verifiers used) — **not research evidence**. Real numbers come from the
Kaggle GPU run of `scripts/kaggle_full_eval.py`, pushed to kernel
`jainp1508/claimroute-full-eval`.

To fetch the results:

```bash
python scripts/pull_kaggle_results.py --wait
```

That script polls, downloads `/kaggle/working/results/` into
`outputs/kaggle_full/`, re-runs the profiler, and prints the headline
numbers for A and B with 95% CIs.

---

## Threats to validity (what the paper has to address)

1. **Rule-classifier precision**: Our local extractor labels claim types
   by regex. Mis-labelling (e.g. "founded in 1950" → temporal when the
   factual error is in "founded") can mask factual errors from NLI, as
   seen in the Day 1 Golden Gate demo. Mitigation: add a *multi-type*
   routing path that runs both deterministic AND NLI when the sentence
   contains more than one claim aspect; measure how often it fires.
2. **Dataset shift**: RAGTruth-Enhance is a single-family corpus
   (summarisation + QA + data-to-text, English, single annotator source).
   Any F1 lift may not transfer. Mitigation (future): FinQA numerical
   subset for cross-domain validation.
3. **Noisy-OR p(hall) calibration**: The current scalar p-hallucinated
   per sample is uncalibrated — it drifts high when many claims resolve to
   `not_in_context` (0.5 default). The case-level verdict is based on
   contradictions, not the scalar, so metrics are unaffected, but the
   dashboard p(hall) column is misleading until Platt is fit.
4. **Single NLI model**: Delta between A and B could change under a
   different NLI backbone. The repo already supports swapping via
   `NLI_MODEL` env; a secondary run with `nli-deberta-v3-base` would
   bound the sensitivity.

---

## What a 10-day paper submission looks like

1. **Day 2–3**: Pull Kaggle numbers for A vs B; write §4 (Results).
2. **Day 4**: Fix multi-aspect routing (Threat 1); re-run on a 100-sample
   held-out slice.
3. **Day 5**: Add RT4CHART-style LLM baseline (variant C) using a free
   Groq key; same sample ids.
4. **Day 6**: Per-type F1 figure (bar chart with 95% CIs) — the paper's
   headline figure.
5. **Day 7**: Discussion + related-work pointers (RT4CHART, FActScore,
   HHEM, LettuceDetect).
6. **Day 8**: Full write-up draft.
7. **Day 9**: Internal review + fix anything the dashboard surfaces.
8. **Day 10**: Camera-ready + arXiv upload.
