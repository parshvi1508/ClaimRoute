from __future__ import annotations

from dataclasses import dataclass, field

from claimroute.types import ClaimType, VerificationResult
from rt4chart.dto import JudgementStatus


@dataclass
class TypeMetrics:
    claim_type: ClaimType
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def count(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


@dataclass
class PerTypeReport:
    metrics: dict[ClaimType, TypeMetrics] = field(default_factory=dict)
    overall: TypeMetrics = field(default_factory=lambda: TypeMetrics(claim_type=ClaimType.OTHER))

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for ct, m in self.metrics.items():
            out[ct.value] = {"precision": m.precision, "recall": m.recall, "f1": m.f1, "count": m.count}
        out["overall"] = {"precision": self.overall.precision, "recall": self.overall.recall, "f1": self.overall.f1, "count": self.overall.count}
        return out


def evaluate_per_type(
    results: list[tuple[VerificationResult, ClaimType, bool]],
) -> PerTypeReport:
    """Evaluate verification results per claim type.

    Args:
        results: list of (verification_result, claim_type, gold_is_hallucinated)
    """
    report = PerTypeReport()

    for vr, ct, gold_hall in results:
        if ct not in report.metrics:
            report.metrics[ct] = TypeMetrics(claim_type=ct)
        m = report.metrics[ct]

        predicted_hall = vr.status == JudgementStatus.contradicted

        if predicted_hall and gold_hall:
            m.tp += 1
            report.overall.tp += 1
        elif predicted_hall and not gold_hall:
            m.fp += 1
            report.overall.fp += 1
        elif not predicted_hall and gold_hall:
            m.fn += 1
            report.overall.fn += 1
        else:
            m.tn += 1
            report.overall.tn += 1

    return report
