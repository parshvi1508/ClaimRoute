from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from rt4chart.dto import Claim, EvidenceSpan, JudgementStatus


class ClaimType(str, Enum):
    FACTUAL = "factual"
    NUMERIC = "numeric"
    TEMPORAL = "temporal"
    COMPARISON = "comparison"
    ENTITY = "entity"
    OTHER = "other"

    @classmethod
    def from_str(cls, value: str) -> ClaimType:
        normalized = value.strip().lower()
        try:
            return cls(normalized)
        except ValueError:
            if normalized in {"fact", "factual_claim", "statement"}:
                return cls.FACTUAL
            if normalized in {"number", "numerical", "quantity", "amount"}:
                return cls.NUMERIC
            if normalized in {"date", "time", "temporal_claim", "chronological"}:
                return cls.TEMPORAL
            if normalized in {"compare", "comparative", "causal", "cause"}:
                return cls.COMPARISON
            if normalized in {"entity_claim", "named_entity", "person", "place", "organization"}:
                return cls.ENTITY
            return cls.OTHER


@dataclass
class TypedClaim:
    claim: Claim
    claim_type: ClaimType

    @property
    def claim_id(self) -> str:
        return self.claim.claim_id

    @property
    def text(self) -> str:
        return self.claim.text


@dataclass
class VerificationCost:
    api_calls: int = 0
    tokens_used: int = 0
    compute_ms: float = 0.0
    estimated_usd: float = 0.0

    def __add__(self, other: VerificationCost) -> VerificationCost:
        return VerificationCost(
            api_calls=self.api_calls + other.api_calls,
            tokens_used=self.tokens_used + other.tokens_used,
            compute_ms=self.compute_ms + other.compute_ms,
            estimated_usd=self.estimated_usd + other.estimated_usd,
        )


@dataclass
class ClaimJudgementResult:
    claim: Claim
    claim_type: ClaimType
    status: JudgementStatus
    confidence: float
    evidence_spans: list[EvidenceSpan] = field(default_factory=list)
    verifier_used: str = "unknown"
    cost: VerificationCost = field(default_factory=VerificationCost)
    raw_scores: dict[str, float] | None = None


@dataclass
class PipelineSummary:
    n_claims: int
    n_entailed: int
    n_contradicted: int
    n_not_in_context: int

    @property
    def hallucinated(self) -> bool:
        return self.n_contradicted > 0


@dataclass
class PipelineResult:
    sample_id: str
    hallucinated: bool
    claims: list[ClaimJudgementResult]
    summary: PipelineSummary
    diagnostics: list[dict] = field(default_factory=list)


@dataclass
class VerificationResult:
    claim_id: str
    status: JudgementStatus
    confidence: float
    evidence_spans: list[EvidenceSpan] = field(default_factory=list)
    verifier_used: str = "unknown"
    cost: VerificationCost = field(default_factory=VerificationCost)
    notes: str | None = None
    raw_scores: dict[str, float] | None = None
