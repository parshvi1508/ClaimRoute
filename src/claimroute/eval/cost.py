from __future__ import annotations

from dataclasses import dataclass, field

from claimroute.types import ClaimType, VerificationCost


@dataclass
class CostReport:
    per_type: dict[ClaimType, VerificationCost] = field(default_factory=dict)
    total: VerificationCost = field(default_factory=VerificationCost)

    def add(self, claim_type: ClaimType, cost: VerificationCost) -> None:
        if claim_type not in self.per_type:
            self.per_type[claim_type] = VerificationCost()
        self.per_type[claim_type] = self.per_type[claim_type] + cost
        self.total = self.total + cost

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for ct, c in self.per_type.items():
            out[ct.value] = {
                "api_calls": c.api_calls,
                "tokens_used": c.tokens_used,
                "compute_ms": c.compute_ms,
                "estimated_usd": c.estimated_usd,
            }
        out["total"] = {
            "api_calls": self.total.api_calls,
            "tokens_used": self.total.tokens_used,
            "compute_ms": self.total.compute_ms,
            "estimated_usd": self.total.estimated_usd,
        }
        return out
