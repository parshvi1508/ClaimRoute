from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    qa = "QA"
    summary = "Summary"
    data2txt = "Data2txt"


class JudgementStatus(str, Enum):
    entailed = "entailed"
    contradicted = "contradicted"
    not_in_context = "not_in_context"


class Sample(BaseModel):
    sample_id: str
    dataset: str = "RAGTruth"
    split: Literal["train", "test", "unknown"] = "unknown"
    task_type: TaskType

    source_id: str | None = None
    model: str | None = None

    context: str
    question: str
    answer: str


class Claim(BaseModel):
    claim_id: str
    text: str
    claim_type: str = "unknown"


class EvidenceSpan(BaseModel):
    sent_id: int = Field(ge=0)
    start: int = Field(ge=0, description="Sentence-internal start char offset (inclusive).")
    end: int = Field(ge=0, description="Sentence-internal end char offset (exclusive).")
    text: str | None = Field(
        default=None,
        description="Optional exact substring for auditing/debugging.",
    )


class ChunkVote(BaseModel):
    chunk_id: int
    status: JudgementStatus
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    notes: str | None = None


class AggregateRound(BaseModel):
    round_id: int
    sentence_window: int
    window_sent_ids: list[int] = Field(default_factory=list)
    anchor_sent_ids: list[int] = Field(default_factory=list)
    selected_chunk_ids: list[int] = Field(default_factory=list)
    carry_chunk_id: int | None = None

    status: JudgementStatus
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    notes: str | None = None


class ClaimJudgement(BaseModel):
    claim_id: str
    status: JudgementStatus
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    notes: str | None = None

    # Instability signal (legacy): for RT this now refers to chunk-vote polarity conflict
    # (both entailed and contradicted appear across chunks). Do not overload it with
    # mutation-check results.
    instability: bool = False
    chunk_votes: list[ChunkVote] = Field(default_factory=list)

    aggregate_used: bool = False
    aggregate_rounds: list[AggregateRound] = Field(default_factory=list)

    mutation_text: str | None = None
    mutation_status: JudgementStatus | None = None
    mutation_evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    mutation_notes: str | None = None
    mutation_inversion_failed: bool = False

    selfcheck_support_prob: float | None = None
    selfcheck_n_runs: int | None = None
    selfcheck_votes: list[JudgementStatus] = Field(default_factory=list)

    # SelfCheckGPT (upstream prompt baseline) compatibility: score in [0.0, 1.0],
    # where higher means "more likely unsupported/hallucinated".
    selfcheck_score: float | None = None
    selfcheck_prompt_votes: list[str] = Field(default_factory=list)


class DetectionSummary(BaseModel):
    total_claims: int
    entailed: int
    contradicted: int
    not_in_context: int
    instability_claims: int
    mutation_failed_claims: int = 0

    @property
    def hallucinated(self) -> bool:
        return (self.contradicted + self.not_in_context) > 0


class DetectionResult(BaseModel):
    sample: Sample
    claims: list[Claim]
    judgements: list[ClaimJudgement]
    summary: DetectionSummary
    metadata: dict[str, Any] = Field(default_factory=dict)
