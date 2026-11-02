from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import claimroute
from claimroute.api.schemas import (
    BatchRequest,
    BatchResponse,
    ClaimResponse,
    CostResponse,
    EvidenceResponse,
    HealthResponse,
    SummaryResponse,
    VerifyRequest,
    VerifyResponse,
)
from claimroute.pipeline import ClaimRoutePipeline
from rt4chart.dto import Sample

_pipeline: ClaimRoutePipeline | None = None


def _build_pipeline() -> ClaimRoutePipeline:
    """
    Build pipeline per CLAIMROUTE_MODE env:
      local  = LocalSentenceExtractor + NLI/deterministic (no network)
      ollama = Ollama extractor at http://localhost:11434/v1 + local router
      groq   = default (needs GROQ_API_KEY)
    """
    mode = os.environ.get("CLAIMROUTE_MODE", "local").lower()
    from claimroute.router import VerificationRouter
    from claimroute.types import ClaimType
    from claimroute.verify.comparative import ComparativeVerifier
    from claimroute.verify.nli import NLIVerifier
    from claimroute.verify.numerical import NumericalVerifier
    from claimroute.verify.temporal import TemporalVerifier
    from rt4chart.detectors.rt.config import ChunkingConfig

    nli = NLIVerifier(device="cpu")
    local_router = VerificationRouter(
        verifiers={
            ClaimType.FACTUAL: nli,
            ClaimType.NUMERIC: NumericalVerifier(),
            ClaimType.TEMPORAL: TemporalVerifier(),
            ClaimType.COMPARISON: ComparativeVerifier(nli=nli),
            ClaimType.ENTITY: nli,
            ClaimType.OTHER: nli,
        },
        fallback=nli,
    )
    chunking = ChunkingConfig(window_sentences=60, overlap_sentences=5)

    if mode == "local":
        from claimroute.extract.local import LocalSentenceExtractor
        return ClaimRoutePipeline(
            router=local_router,
            extractor=LocalSentenceExtractor(),
            chunking=chunking,
        )
    if mode == "ollama":
        os.environ.setdefault("OPENAI_API_KEY", "ollama-local")
        return ClaimRoutePipeline(
            router=local_router,
            extraction_model=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
            extraction_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            chunking=chunking,
        )
    return ClaimRoutePipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    _pipeline = _build_pipeline()
    yield
    _pipeline = None


app = FastAPI(
    title="ClaimRoute",
    description="Type-routed hallucination detection for RAG faithfulness",
    version=claimroute.__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _to_verify_response(result, processing_time_ms: float) -> VerifyResponse:
    claims = []
    total_cost = CostResponse()
    for cj in result.claims:
        claims.append(
            ClaimResponse(
                claim_id=cj.claim.claim_id,
                text=cj.claim.text,
                claim_type=cj.claim_type.value,
                status=cj.status.value,
                confidence=cj.confidence,
                verifier_used=cj.verifier_used,
                evidence=[
                    EvidenceResponse(
                        sent_id=e.sent_id,
                        start=e.start,
                        end=e.end,
                        text=e.text,
                    )
                    for e in (cj.evidence_spans or [])
                ],
            )
        )
        total_cost = CostResponse(
            api_calls=total_cost.api_calls + cj.cost.api_calls,
            tokens_used=total_cost.tokens_used + cj.cost.tokens_used,
            compute_ms=total_cost.compute_ms + cj.cost.compute_ms,
            estimated_usd=total_cost.estimated_usd + cj.cost.estimated_usd,
        )
    return VerifyResponse(
        sample_id=result.sample_id,
        hallucinated=result.hallucinated,
        claims=claims,
        summary=SummaryResponse(
            n_claims=result.summary.n_claims,
            n_entailed=result.summary.n_entailed,
            n_contradicted=result.summary.n_contradicted,
            n_not_in_context=result.summary.n_not_in_context,
        ),
        cost=total_cost,
        processing_time_ms=processing_time_ms,
    )


@app.post("/verify", response_model=VerifyResponse)
async def verify(req: VerifyRequest):
    t0 = time.perf_counter()
    sample = Sample(
        sample_id=str(uuid.uuid4()),
        task_type="QA",
        context=req.context,
        question=req.question,
        answer=req.answer,
    )
    result = await _pipeline.averify(sample)
    elapsed = (time.perf_counter() - t0) * 1000
    return _to_verify_response(result, elapsed)


@app.post("/batch", response_model=BatchResponse)
async def batch(req: BatchRequest):
    samples = [
        Sample(
            sample_id=str(uuid.uuid4()),
            task_type="QA",
            context=r.context,
            question=r.question,
            answer=r.answer,
        )
        for r in req.samples
    ]
    t0 = time.perf_counter()
    results = await _pipeline.averify_batch(samples)
    elapsed = (time.perf_counter() - t0) * 1000
    responses = [_to_verify_response(r, elapsed / len(results)) for r in results]
    return BatchResponse(results=responses, total_cost=CostResponse())


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        models_loaded={
            "nli": True,
            "extractor": True,
            "fallback": True,
        },
        version=claimroute.__version__,
    )


@app.get("/config")
async def config():
    return {
        "mode": os.environ.get("CLAIMROUTE_MODE", "local"),
        "nli_model": os.environ.get("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"),
        "ollama_model": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
        "version": claimroute.__version__,
    }


_WEB_DIR = Path(__file__).resolve().parents[3] / "web"
if _WEB_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(_WEB_DIR), html=True), name="ui")


@app.get("/")
async def root():
    index = _WEB_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"name": "ClaimRoute", "endpoints": ["/verify", "/batch", "/health", "/config", "/ui"]}
