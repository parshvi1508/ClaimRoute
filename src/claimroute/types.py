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
class RoutingDecision:
    """Layer 4 (XAI): auditable record of how a claim was routed.

    One instance per claim. Enables the 50-case human-audit deliverable
    that no prior hallucination-detection paper has published.
    """
    predicted_type: ClaimType
    classifier_confidence: float          # 1.0 = deterministic rule hit; <1.0 = LLM-labelled
    classifier_source: str                 # "rule" | "extractor_llm"
    verifier_chosen: str                   # verifier name that actually ran
    fallback_triggered: bool               # True if we hit LLM fallback path
    dual_verified: bool = False            # Layer 2 hook: ran specialist + NLI both
    reason: str = ""                       # one-line human-readable explanation
    verifier_mode: str | None = None       # verifier-specific sub-mode (e.g. comparative: plain_nli|regex_negation|llm_negation)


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
    routing_decision: RoutingDecision | None = None    # Layer 4 (XAI)
    calibrated_prob_hallucinated: float | None = None  # Layer 3 (Platt output)


@dataclass
class PipelineSummary:
    n_claims: int
    n_entailed: int
    n_contradicted: int
    n_not_in_context: int
    p_hallucinated_noisy_or: float | None = None   # Layer 3: sample-level P(hall)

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
