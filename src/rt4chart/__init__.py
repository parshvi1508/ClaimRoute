"""RT4CHART: groundedness (context-faithfulness) detection + evaluation."""

from .dto import (
    Claim,
    ClaimJudgement,
    DetectionResult,
    EvidenceSpan,
    JudgementStatus,
    Sample,
    TaskType,
)

__all__ = [
    "Claim",
    "ClaimJudgement",
    "DetectionResult",
    "EvidenceSpan",
    "JudgementStatus",
    "Sample",
    "TaskType",
]
