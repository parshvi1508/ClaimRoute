# Calibration + per-task significance, 2026-11-24

Source: Kaggle kernel `jainp1508/claimroute-full-eval-v2`, run 2026-11-11.
Method: sample-level Platt scaling on `p_hall_noisy_or` to `gold_hallucinated`,
Newton-Raphson on negative log-likelihood. 10-bin equal-width ECE.
Paired McNemar exact two-sided per task.

## 1. Expected Calibration Error

| Corpus | Variant | n | ECE raw | ECE after Platt | Reduction |
|---|---|---:|---:|---:|---:|
| RAGTruth-Enhance | A_routed | 1200 | 0.1521 | 0.0192 | 87.4% |
| RAGTruth-Enhance | B_nli_only | 1200 | 0.1629 | 0.0194 | 88.1% |
| RAGTruth-Enhance | C_det_only | 1200 | 0.3570 | 0.0635 | 82.2% |
| RAGTruth++ | A_routed | 400 | 0.2780 | 0.0145 | 94.8% |
| RAGTruth++ | B_nli_only | 400 | 0.3185 | 0.0244 | 92.3% |
| RAGTruth++ | C_det_only | 400 | 0.1964 | 0.0189 | 90.4% |

## 2. Per-task McNemar on RAGTruth-Enhance

| Task | n | A vs B (p) | A right / B wrong / net | A vs C (p) | A right / C wrong / net |
|---|---:|---:|---|---:|---|
| Data2txt | 441 | 0.6476 | 11/8/+3 | 0 | 134/22/+112 |
| QA | 367 | 0.3323 | 11/6/+5 | 0.02098 | 62/38/+24 |
| Summary | 392 | 1.0000 | 6/7/-1 | 0.005988 | 26/9/+17 |

## 3. Per-task McNemar on RAGTruth++

| Task | n | A vs B (p) | A vs C (p) |
|---|---:|---:|---:|
| QA | 226 | 0.1250 | 0.3833 |
| Summary | 174 | 0.2500 | 6.6e-05 |

## 4. What changed with calibration

Platt scaling adjusts the logit, not the ranking. F1 and AUPRC do not change.
ECE reduction shows how badly the raw Noisy-OR probabilities were under- or
over-confident before calibration. Large reductions mean the raw system had
a systematic bias the calibrator corrected.

## 5. Interpretation of per-task significance

The overall A vs B comparison on 1,200 samples gave p = 0.39 (not significant).
Breaking it down by task shows where, if anywhere, routing changes outcomes.
Underpowered tasks (small n) cannot reach significance even with a real effect.
