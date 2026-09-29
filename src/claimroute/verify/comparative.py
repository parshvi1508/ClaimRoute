from __future__ import annotations

import re
import time

from claimroute.types import TypedClaim, VerificationCost, VerificationResult
from claimroute.verify.base import Verifier
from claimroute.verify.nli import NLIVerifier
from rt4chart.detectors.rt.judge import PreparedChunk
from rt4chart.dto import JudgementStatus

_COMPARISON_WORDS = {
    "more": "less or equal",
    "less": "more or equal",
    "larger": "smaller or equal",
    "smaller": "larger or equal",
    "greater": "less or equal",
    "higher": "lower or equal",
    "lower": "higher or equal",
    "better": "worse or equal",
    "worse": "better or equal",
    "faster": "slower or equal",
    "slower": "faster or equal",
    "increase": "decrease or stay the same",
    "decrease": "increase or stay the same",
    "above": "below or equal to",
    "below": "above or equal to",
    "exceed": "not exceed",
    "before": "after or at the same time as",
    "after": "before or at the same time as",
    "caused": "did not cause",
    "led to": "did not lead to",
}


def _negate_claim(text: str) -> str | None:
    lower = text.lower()
    for word, replacement in _COMPARISON_WORDS.items():
        pattern = re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE)
        if pattern.search(text):
            return pattern.sub(replacement, text, count=1)
    if " not " not in lower and " no " not in lower:
        return re.sub(r"\b(is|was|are|were|has|have|had|does|did)\b", r"\1 not", text, count=1)
    return None


class ComparativeVerifier(Verifier):
    """Negation-augmented NLI for comparison and causal claims."""

    def __init__(self, nli: NLIVerifier | None = None):
        self._nli = nli or NLIVerifier()
        self._diagnostics: list[dict] = []

    def get_diagnostics(self) -> list[dict]:
        return list(self._diagnostics)

    def clear_diagnostics(self) -> None:
        self._diagnostics.clear()

    @property
    def name(self) -> str:
        return "comparative"

    async def averify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        t0 = time.perf_counter()

        original_result = await self._nli.averify(claim, chunks)

        negated_text = _negate_claim(claim.text)
        if negated_text is None:
            original_result.verifier_used = self.name
            original_result.cost.compute_ms = (time.perf_counter() - t0) * 1000
            return original_result

        from rt4chart.dto import Claim
        negated_claim = TypedClaim(
            claim=Claim(claim_id=claim.claim_id + "_neg", text=negated_text, claim_type="comparison"),
            claim_type=claim.claim_type,
        )
        negated_result = await self._nli.averify(negated_claim, chunks)

        elapsed = (time.perf_counter() - t0) * 1000
        orig_status = original_result.status
        neg_status = negated_result.status

        if orig_status == JudgementStatus.entailed and neg_status == JudgementStatus.contradicted:
            final_status = JudgementStatus.entailed
            confidence = min(0.95, (original_result.confidence + negated_result.confidence) / 2)
        elif orig_status == JudgementStatus.contradicted and neg_status == JudgementStatus.entailed:
            final_status = JudgementStatus.contradicted
            confidence = min(0.95, (original_result.confidence + negated_result.confidence) / 2)
        elif orig_status == JudgementStatus.not_in_context:
            final_status = JudgementStatus.not_in_context
            confidence = original_result.confidence
        else:
            final_status = orig_status
            confidence = original_result.confidence * 0.7

        self._diagnostics.append({
            "claim_id": claim.claim_id,
            "claim_text": claim.text[:200],
            "negated_text": negated_text[:200] if negated_text else None,
            "original_verdict": orig_status.value,
            "negated_verdict": neg_status.value,
            "final_verdict": final_status.value,
            "original_confidence": round(original_result.confidence, 4),
            "negated_confidence": round(negated_result.confidence, 4),
            "final_confidence": round(confidence, 4),
        })

        return VerificationResult(
            claim_id=claim.claim_id,
            status=final_status,
            confidence=confidence,
            evidence_spans=original_result.evidence_spans,
            verifier_used=self.name,
            cost=VerificationCost(
                api_calls=0,
                compute_ms=elapsed,
            ),
            notes=f"Original={orig_status.value}, Negated={neg_status.value}",
        )
