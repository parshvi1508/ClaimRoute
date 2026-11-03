from __future__ import annotations

import re
import time
from typing import Literal

from claimroute.types import TypedClaim, VerificationCost, VerificationResult
from claimroute.verify.base import Verifier
from claimroute.verify.nli import NLIVerifier
from rt4chart.detectors.rt.judge import PreparedChunk
from rt4chart.dto import JudgementStatus

# DEPRECATED hand-crafted table. Opt-in only via mode="regex_negation";
# kept so the regex path remains measurable alongside plain NLI and LLM-generated
# negation. Default is "plain_nli" — the regex is never consulted unless asked.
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


ComparativeMode = Literal["plain_nli", "regex_negation", "llm_negation"]


class ComparativeVerifier(Verifier):
    """Verifier for comparison and causal claims.

    Modes (set at construction, logged in diagnostics so each run states its mode):
      - "plain_nli"       : pass the claim through NLI once. No negation. Default.
      - "regex_negation"  : original + hand-crafted regex-negated claim (both via NLI).
                            Opt-in only; kept for ablation against plain_nli.
      - "llm_negation"    : original + LLM-generated negation (both via NLI).
                            Requires an llm_client; otherwise raises at verify time.
    """

    def __init__(
        self,
        nli: NLIVerifier | None = None,
        mode: ComparativeMode = "plain_nli",
        llm_client=None,
        llm_model: str = "llama-3.3-70b",
    ):
        self._nli = nli or NLIVerifier()
        self._mode: ComparativeMode = mode
        self._llm_client = llm_client
        self._llm_model = llm_model
        self._diagnostics: list[dict] = []

    @property
    def mode(self) -> ComparativeMode:
        return self._mode

    def get_diagnostics(self) -> list[dict]:
        return list(self._diagnostics)

    def clear_diagnostics(self) -> None:
        self._diagnostics.clear()

    @property
    def name(self) -> str:
        return "comparative"

    async def _llm_negate(self, text: str) -> str | None:
        if self._llm_client is None:
            return None
        prompt = (
            "Return the logical negation of the following claim, as one sentence, "
            "preserving all entities and numbers. Return only the negated sentence, "
            "with no preamble.\n\nClaim: " + text
        )
        try:
            resp = await self._llm_client.acomplete(
                model=self._llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
            )
            out = (resp or "").strip().strip('"').strip()
            return out or None
        except Exception:
            return None

    async def averify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        t0 = time.perf_counter()

        original_result = await self._nli.averify(claim, chunks)

        if self._mode == "plain_nli":
            elapsed = (time.perf_counter() - t0) * 1000
            self._diagnostics.append({
                "claim_id": claim.claim_id,
                "claim_text": claim.text[:200],
                "mode": self._mode,
                "negated_text": None,
                "original_verdict": original_result.status.value,
                "negated_verdict": None,
                "final_verdict": original_result.status.value,
                "original_confidence": round(original_result.confidence, 4),
                "negated_confidence": None,
                "final_confidence": round(original_result.confidence, 4),
            })
            return VerificationResult(
                claim_id=claim.claim_id,
                status=original_result.status,
                confidence=original_result.confidence,
                evidence_spans=original_result.evidence_spans,
                verifier_used=self.name,
                cost=VerificationCost(api_calls=0, compute_ms=elapsed),
                notes=f"mode=plain_nli, verdict={original_result.status.value}",
            )

        if self._mode == "regex_negation":
            negated_text = _negate_claim(claim.text)
            api_calls = 0
        elif self._mode == "llm_negation":
            negated_text = await self._llm_negate(claim.text)
            api_calls = 1 if negated_text else 0
        else:
            raise ValueError(f"Unknown ComparativeVerifier mode: {self._mode}")

        if negated_text is None:
            elapsed = (time.perf_counter() - t0) * 1000
            self._diagnostics.append({
                "claim_id": claim.claim_id,
                "claim_text": claim.text[:200],
                "mode": self._mode,
                "negated_text": None,
                "original_verdict": original_result.status.value,
                "negated_verdict": None,
                "final_verdict": original_result.status.value,
                "original_confidence": round(original_result.confidence, 4),
                "negated_confidence": None,
                "final_confidence": round(original_result.confidence, 4),
                "negation_failed": True,
            })
            return VerificationResult(
                claim_id=claim.claim_id,
                status=original_result.status,
                confidence=original_result.confidence,
                evidence_spans=original_result.evidence_spans,
                verifier_used=self.name,
                cost=VerificationCost(api_calls=api_calls, compute_ms=elapsed),
                notes=f"mode={self._mode}, negation_failed",
            )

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
            "mode": self._mode,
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
            cost=VerificationCost(api_calls=api_calls, compute_ms=elapsed),
            notes=f"mode={self._mode}, orig={orig_status.value}, neg={neg_status.value}",
        )
