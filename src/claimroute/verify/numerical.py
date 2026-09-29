from __future__ import annotations

import re
import time

from claimroute.types import TypedClaim, VerificationCost, VerificationResult
from claimroute.verify.base import Verifier, VerificationUnsupported
from rt4chart.detectors.rt.judge import PreparedChunk
from rt4chart.dto import JudgementStatus

_NUMBER_PATTERN = re.compile(
    r"(?<!\w)"
    r"(?:[$€£¥])\s?"
    r"[-+]?\d[\d,]*(?:\.\d+)?"
    r"(?:\s?(?:billion|million|thousand|trillion|B|M|K|T|bn|mn|%|percent))?"
    r"|"
    r"[-+]?\d[\d,]*(?:\.\d+)?"
    r"(?:\s?(?:billion|million|thousand|trillion|B|M|K|T|bn|mn|%|percent))?"
    r"(?!\w)",
    re.IGNORECASE,
)

_MULTIPLIERS = {
    "trillion": 1e12, "t": 1e12,
    "billion": 1e9, "b": 1e9, "bn": 1e9,
    "million": 1e6, "m": 1e6, "mn": 1e6,
    "thousand": 1e3, "k": 1e3,
}


def _parse_number(s: str) -> float | None:
    s = s.strip().lstrip("$€£¥").strip()
    s = s.replace(",", "")

    multiplier = 1.0
    lower = s.lower()
    for suffix, mult in _MULTIPLIERS.items():
        if lower.endswith(suffix):
            s = s[: -len(suffix)].strip()
            multiplier = mult
            break

    if lower.endswith("%") or lower.endswith("percent"):
        s = re.sub(r"(%|percent)\s*$", "", s, flags=re.IGNORECASE).strip()

    try:
        return float(s) * multiplier
    except ValueError:
        return None


def _extract_numbers(text: str) -> list[float]:
    matches = _NUMBER_PATTERN.findall(text)
    nums = []
    for m in matches:
        val = _parse_number(m)
        if val is not None:
            nums.append(val)
    return nums


class NumericalVerifier(Verifier):
    """Deterministic numerical verifier using regex extraction + arithmetic comparison."""

    def __init__(self, tolerance: float = 0.01):
        self._tolerance = tolerance
        self._diagnostics: list[dict] = []

    def get_diagnostics(self) -> list[dict]:
        return list(self._diagnostics)

    def clear_diagnostics(self) -> None:
        self._diagnostics.clear()

    @property
    def name(self) -> str:
        return "numerical"

    async def averify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        t0 = time.perf_counter()

        claim_numbers = _extract_numbers(claim.text)
        if not claim_numbers:
            raise VerificationUnsupported(f"No numbers found in claim: {claim.text[:100]}")

        context_text = " ".join(ch.prompt_text for ch in chunks)
        context_numbers = _extract_numbers(context_text)

        if not context_numbers:
            elapsed = (time.perf_counter() - t0) * 1000
            return VerificationResult(
                claim_id=claim.claim_id,
                status=JudgementStatus.not_in_context,
                confidence=0.7,
                verifier_used=self.name,
                cost=VerificationCost(compute_ms=elapsed),
                notes="No numbers found in context",
            )

        matched = 0
        for cn in claim_numbers:
            for ctx_n in context_numbers:
                if ctx_n == 0 and cn == 0:
                    matched += 1
                    break
                if ctx_n != 0 and abs(cn - ctx_n) / abs(ctx_n) <= self._tolerance:
                    matched += 1
                    break

        elapsed = (time.perf_counter() - t0) * 1000
        match_ratio = matched / len(claim_numbers)

        if match_ratio >= 0.8:
            status = JudgementStatus.entailed
            confidence = min(0.95, match_ratio)
        elif match_ratio == 0.0:
            has_close_magnitude = any(
                any(
                    abs(cn) > 0 and abs(ctx_n) > 0 and 0.1 <= abs(cn / ctx_n) <= 10
                    for ctx_n in context_numbers
                )
                for cn in claim_numbers
            )
            if has_close_magnitude:
                status = JudgementStatus.contradicted
                confidence = 0.7
            else:
                status = JudgementStatus.not_in_context
                confidence = 0.6
        else:
            status = JudgementStatus.contradicted
            confidence = 0.6

        self._diagnostics.append({
            "claim_id": claim.claim_id,
            "claim_text": claim.text[:200],
            "claim_numbers": claim_numbers,
            "context_numbers": context_numbers[:20],
            "matched": matched,
            "match_ratio": round(match_ratio, 4),
            "verdict": status.value,
        })

        return VerificationResult(
            claim_id=claim.claim_id,
            status=status,
            confidence=confidence,
            verifier_used=self.name,
            cost=VerificationCost(compute_ms=elapsed),
            notes=f"Matched {matched}/{len(claim_numbers)} numbers",
        )
