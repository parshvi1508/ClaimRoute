# ClaimRoute

Type-routed hallucination detection for RAG faithfulness verification.

Given (context, question, answer), ClaimRoute decomposes the answer into typed atomic claims and routes each to a specialized verifier based on its type.

## Architecture

```
Answer --> Claim Extraction (Groq openai/gpt-oss-20b)
             |
       Typed Claims
             |
       Verification Router
             |
    +--------+--------+--------+--------+--------+
    |        |        |        |        |        |
 factual  numeric  temporal  compare  entity   other
    |        |        |        |        |        |
  DeBERTa  regex   dateutil  neg-NLI  DeBERTa  LLM
   NLI     arith   parsing   augment   NLI    judge
             |
       Per-Type Platt Calibration
             |
       Aggregated Verdict + Evidence + Cost
```

## Setup

```bash
# Python backend
pip install -e ".[dev]"
python -m spacy download en_core_web_sm

# Environment
cp .env.example .env
# Edit .env with your Groq API key (free at console.groq.com)

# Frontend
cd web && npm install && cd ..
```

## Usage

### CLI

```bash
# Single verification
claimroute verify \
  --context "Apple was founded in 1976 by Steve Jobs." \
  --question "When was Apple founded?" \
  --answer "Apple was founded in 1975."

# Batch from JSONL
claimroute batch samples.jsonl --output-file results.jsonl

# Start API server
claimroute serve --port 8000

# Run evaluation on RAGTruth
claimroute evaluate \
  --response-jsonl data/RAGTruth-Enhance/dataset/response.jsonl \
  --source-info-jsonl data/RAGTruth-Enhance/dataset/source_info.jsonl \
  --output-dir results/gate1
```

### API

```bash
curl -X POST http://localhost:8000/verify \
  -H "Content-Type: application/json" \
  -d '{"context": "...", "question": "...", "answer": "..."}'
```

Endpoints: `POST /verify`, `POST /batch`, `GET /health`, `GET /config`

### Frontend

```bash
cd web && npm run dev
# Opens http://localhost:5173, proxied to backend at :8000
```

## Project Structure

```
src/claimroute/          New ClaimRoute code
  types.py               ClaimType enum, TypedClaim, VerificationResult
  router.py              Type -> Verifier dispatch (core novelty)
  pipeline.py            Main orchestrator
  cli.py                 Typer CLI
  verify/                Specialized verifiers
    nli.py               DeBERTa NLI (factual, entity)
    numerical.py         Regex + arithmetic (numeric)
    temporal.py          dateutil parsing (temporal)
    comparative.py       Negation-augmented NLI (comparison)
    llm_fallback.py      Groq LLM judge (other)
  classify/rules.py      Rule-based type pre-classification
  calibrate/platt.py     Per-type Platt scaling
  eval/                  Evaluation
    per_type.py          Per-type F1 metrics
    cost.py              Cost tracking
    runner.py            Gate 1 evaluation runner
  api/                   FastAPI endpoints
    app.py               Server
    schemas.py           Request/response models

src/rt4chart/            Forked from RT4CHART (read-only)
  dto.py                 Pydantic models (Sample, Claim, etc.)
  text.py                Sentence splitting (spaCy)
  datasets/              RAGTruth loaders
  detectors/rt/          Claim extractor + LLM judge
  llm/                   Groq-compatible async LLM client

web/                     React + Vite + Tailwind frontend
tests/                   pytest test suite
```

## Running Tests

```bash
# Unit tests (no API keys needed)
pytest tests/test_types.py tests/test_rules.py tests/test_eval.py tests/test_calibrate.py -v

# Integration tests (need spaCy)
pytest tests/test_numerical.py tests/test_temporal.py tests/test_router.py -v

# API tests
pytest tests/test_api.py -v
```

## Environment Variables

See `.env.example` for all required variables.

## License

MIT
