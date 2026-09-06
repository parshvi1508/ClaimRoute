from __future__ import annotations

from pydantic import BaseModel, Field


class VerifyConfig(BaseModel):
    chunk_window: int = 25
    chunk_overlap: int = 10
    extraction_model: str = "openai/gpt-oss-20b"
    fallback_model: str = "openai/gpt-oss-120b"


class VerifyRequest(BaseModel):
    context: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    config: VerifyConfig | None = None


class EvidenceResponse(BaseModel):
    sent_id: int
    start: int
    end: int
    text: str | None = None


class ClaimResponse(BaseModel):
    claim_id: str
    text: str
    claim_type: str
    status: str
    confidence: float
    verifier_used: str
    evidence: list[EvidenceResponse] = []


class CostResponse(BaseModel):
    api_calls: int = 0
    tokens_used: int = 0
    compute_ms: float = 0.0
    estimated_usd: float = 0.0


class SummaryResponse(BaseModel):
    n_claims: int
    n_entailed: int
    n_contradicted: int
    n_not_in_context: int


class VerifyResponse(BaseModel):
    sample_id: str
    hallucinated: bool
    claims: list[ClaimResponse]
    summary: SummaryResponse
    cost: CostResponse
    processing_time_ms: float


class BatchRequest(BaseModel):
    samples: list[VerifyRequest] = Field(..., max_length=50)


class BatchResponse(BaseModel):
    results: list[VerifyResponse]
    total_cost: CostResponse


class HealthResponse(BaseModel):
    status: str
    models_loaded: dict[str, bool]
    version: str
