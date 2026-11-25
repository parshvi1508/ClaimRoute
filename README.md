# ClaimRoute

Type-routed hallucination detection for RAG faithfulness verification.

**Live showcase:** https://parshvi1508.github.io/ClaimRoute/

**Review paper:** in submission, Natural Language Engineering

The showcase runs the full pipeline client-side: paste a context plus an
answer, see each claim extracted, typed, routed to its specialist verifier,
and scored with a Noisy-OR sample-level P(hallucinated). Also carries real
numbers from the Kaggle A/B/C evaluation on RAGTruth and the 30-paper
systematic review.

Forked from RT4CHART (arXiv 2603.27752). RT4CHART labels every claim
with a `claim_type` field but routes every claim to the same LLM judge.
ClaimRoute closes this gap with four architectural layers:

1. **Type routed verification.** Specialist verifier per claim type
   (factual and entity via DeBERTa NLI, numeric via regex plus
   arithmetic, temporal via dateutil, comparison via negation augmented
   NLI, other via LLM fallback).
2. **Confidence gated router.** Rule matches win by default. Low
   confidence LLM labels can trigger dual verification.
3. **Per type Platt calibration plus noisy OR aggregation.** Every
   verifier score maps to a calibrated probability; sample level
   `P(hallucinated)` is the noisy OR over claims.
4. **Auditable RoutingDecision.** Every claim carries a record of how
   it was routed and why, for the 50 case explainability audit.

## Architecture

```
answer -> extractor (Groq qwen3-32b)
        -> typed claims
        -> VerificationRouter
              factual, entity  -> DeBERTa MNLI
              numeric          -> regex arithmetic
              temporal         -> dateutil
              comparison       -> negation augmented NLI
              other            -> Groq llama-3.3-70b fallback
        -> per type Platt calibration
        -> noisy OR aggregation
        -> verdict, evidence, cost, RoutingDecision
```

## Model policy

Open weight only, no OpenAI branded model IDs, no paid tiers. Canonical
model names live in `src/rt4chart/llm/openai_client.py`
(`_PROVIDER_MODEL_MAP`) and translate per provider (Groq, Mistral,
Together, Cerebras).

## Setup

```bash
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
cp .env.example .env
# put your Groq free tier key in .env
```

## Usage

```bash
claimroute verify \
  --context "Apple was founded in 1976 by Steve Jobs." \
  --question "When was Apple founded?" \
  --answer "Apple was founded in 1975."

claimroute batch samples.jsonl --output-file results.jsonl
claimroute serve --port 8000
```

API endpoints: `POST /verify`, `POST /batch`, `GET /health`, `GET /config`.

## Repo layout

```
src/claimroute/        ClaimRoute code (new)
  types.py             ClaimType, RoutingDecision, results
  router.py            Type to verifier dispatch
  pipeline.py          Orchestrator, noisy OR aggregation
  verify/              Specialist verifiers, one per type
  classify/rules.py    Rule based pre classifier
  calibrate/platt.py   Per type Platt scaling
  eval/                Metrics
  api/                 FastAPI service
src/rt4chart/          Forked from RT4CHART (read only)
docs/                  Research log, one file per Gate
notebooks/             Kaggle Gate 1 notebook
tests/                 pytest
results/               Runtime outputs (gitignored)
notebook outputs/      Kaggle run artifacts (gitignored)
```

## Research log

- Gate 1 progress: [docs/gate1-progress.md](docs/gate1-progress.md)
- Full build spec: [SPEC.md](SPEC.md)

## Tests

```bash
pytest tests/ -v
```

## License

MIT
