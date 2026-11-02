# ClaimRoute — Day 1 On-Device Results

**Date:** 2026-11-03
**Machine:** Windows 11, Python 3.12, CPU-only, 16 GB RAM, no GPU
**Mode:** Fully local — no API egress, no Kaggle

---

## What runs on-device today

| Component | Impl | On-device? |
|---|---|---|
| Claim extraction | `LocalSentenceExtractor` (spaCy sentence split + rule-based type labels) | ✅ no LLM |
| NLI verification (factual / entity / other) | DeBERTa-v3-base-mnli-fever-anli (184 MB) | ✅ CPU |
| Numerical verification | regex + arithmetic | ✅ deterministic |
| Temporal verification | dateutil + rule-based | ✅ deterministic |
| Comparative verification | negation-augmented NLI | ✅ CPU |
| LLM fallback (optional) | **not used in local mode** | — |
| HTTP API | FastAPI + uvicorn on `127.0.0.1:8765` | ✅ local |
| Web UI | single-page HTML served by FastAPI at `/` | ✅ local |

The pipeline makes **zero outbound requests** in local mode. Everything runs
inside the Python process + the DeBERTa cache under `~/.cache/huggingface/`.

---

## 5-sample eval — RAGTruth-Enhance test split

```
sample  gold          pred          verdict  claims  contradicted  time
24      False         False         OK       4       0             91.1 s
25      False         False         OK       5       0             71.1 s
26      False         False         OK       5       0            103.7 s
27      False         False         OK       4       0             72.6 s
28      True          True          OK       5       1             53.1 s
```

**Case-level metrics (n=5):**
- Precision 1.00, Recall 1.00, F1 1.00, Accuracy 1.00
- Avg wall-clock: **78 s/sample** on CPU

**Contradiction caught on sample 28:**
> *"Thomas purchased a ticket to Barcelona but was arrested before her trip."*
> — not supported by the source passages → correctly flagged.

---

## Type-routing demonstration (23 claims)

| Type | Count | Verifier used |
|---|---|---|
| factual | 19 | `nli` (DeBERTa) |
| numeric | 2 | `numerical` (regex+arith) |
| comparison | 1 | `comparative` (neg-aug NLI) |
| temporal | 1 | `temporal` (dateutil) |

Four of the six verifiers were exercised. **This is the first live demo of
the core novelty**: different claim types sent to different verifiers
instead of all going through the same LLM judge (which is what RT4CHART does).

---

## End-to-end UI demo (Golden Gate factsheet)

Context: 4 sentences about the real bridge.
Answer: 3 sentences with 1 injected hallucination (`"designed by Leslie Robinson"`
and `"200,000 vehicles/day"`).

Result: **hallucination detected in 3.0 s**, 3 verifiers hit:

```
TEMPORAL  entailed  verifier=temporal   "opened in 1937 and designed by Leslie Robinson"
NUMERIC   entailed  verifier=numerical  "main span is 1,280 metres long"
FACTUAL   contradicted  verifier=nli    "roughly 200,000 vehicles per day"
```

(Known limitation visible here: the Leslie Robinson error got masked because
the rule-based classifier routed that sentence to the temporal verifier on
the "1937" match. Multi-aspect sentences need multi-verifier handling —
tracked for Gate 3.)

---

## How to reproduce

```bash
# 1. venv + deps (torch CPU wheel, transformers, spaCy)
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m spacy download en_core_web_sm

# 2. Local run on 5 samples
.venv\Scripts\python scripts\day1_local_run.py 5

# 3. Serve UI on 127.0.0.1:8765
set CLAIMROUTE_MODE=local
.venv\Scripts\python -m uvicorn claimroute.api.app:app --host 127.0.0.1 --port 8765
# then open http://127.0.0.1:8765/
```

Outputs land in `outputs/day1_local/` as `run_results.jsonl` + `summary.json`.

---

## What's next (day 2–10)

1. **Day 2** — Install Ollama, swap `LocalSentenceExtractor` for the real
   RT4CHART LLM extractor via `qwen2.5:7b`. Script already prepared:
   `scripts/day2_ollama_run.py`.
2. **Day 3–4** — Run 100-sample eval, bootstrap CI, compare to RT4CHART's
   published RAGTruth numbers.
3. **Day 5–6** — Fix multi-aspect routing: run NLI as backup even when
   rule-classifier short-circuits to numeric/temporal.
4. **Day 7–8** — Per-type F1 breakdown + confusion matrix.
5. **Day 9** — Pack the UI + results into a shareable artifact.
6. **Day 10** — Write-up.

---

## Storage note

If you installed **Google Drive for Desktop**, point me at the mirrored
local folder (usually `G:\My Drive\...` or `C:\Users\DELL\Google Drive\`)
and I'll copy `outputs/day1_local/` and this file there. Without the mirror
I can't push to `drive.google.com` directly from a script.
