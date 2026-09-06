from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    _pipeline = ClaimRoutePipeline()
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
        "chunking": {"window_sentences": 25, "overlap_sentences": 10},
        "extraction_model": "openai/gpt-oss-20b",
        "fallback_model": "openai/gpt-oss-120b",
        "nli_model": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "version": claimroute.__version__,
    }
