from __future__ import annotations

import re
import time
from datetime import datetime

from dateutil import parser as dateutil_parser

from claimroute.types import TypedClaim, VerificationCost, VerificationResult
from claimroute.verify.base import Verifier, VerificationUnsupported
from rt4chart.detectors.rt.judge import PreparedChunk
from rt4chart.dto import JudgementStatus

_YEAR_PATTERN = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")

_RELATIVE_MARKERS = {"last", "next", "ago", "recently", "previous", "upcoming", "current"}


def _extract_dates(text: str) -> list[datetime]:
    dates: list[datetime] = []
    for m in _YEAR_PATTERN.finditer(text):
        try:
            dates.append(datetime(int(m.group(1)), 1, 1))
        except ValueError:
            continue

    for phrase in re.findall(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+\d{1,2},?\s+\d{4}\b",
        text,
        re.IGNORECASE,
    ):
        try:
            dates.append(dateutil_parser.parse(phrase, fuzzy=False))
        except (ValueError, OverflowError):
            continue

    for phrase in re.findall(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", text):
        try:
            dates.append(dateutil_parser.parse(phrase, dayfirst=False))
        except (ValueError, OverflowError):
            continue

    return dates


def _has_relative_markers(text: str) -> bool:
    words = set(text.lower().split())
    return bool(words & _RELATIVE_MARKERS)


class TemporalVerifier(Verifier):
    """Deterministic temporal verifier using dateutil parsing."""

    @property
    def name(self) -> str:
        return "temporal"

    async def averify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        t0 = time.perf_counter()

        if _has_relative_markers(claim.text):
            raise VerificationUnsupported("Relative temporal expressions not supported")

        claim_dates = _extract_dates(claim.text)
        if not claim_dates:
            raise VerificationUnsupported(f"No dates found in claim: {claim.text[:100]}")

        context_text = " ".join(ch.prompt_text for ch in chunks)
        context_dates = _extract_dates(context_text)

        elapsed = (time.perf_counter() - t0) * 1000

        if not context_dates:
            return VerificationResult(
                claim_id=claim.claim_id,
                status=JudgementStatus.not_in_context,
                confidence=0.7,
                verifier_used=self.name,
                cost=VerificationCost(compute_ms=elapsed),
                notes="No dates found in context",
            )

        matched = 0
        for cd in claim_dates:
            for ctx_d in context_dates:
                if cd.year == ctx_d.year:
                    if cd.month == 1 and cd.day == 1:
                        matched += 1
                        break
                    elif cd.month == ctx_d.month and cd.day == ctx_d.day:
                        matched += 1
                        break

        match_ratio = matched / len(claim_dates) if claim_dates else 0.0
        elapsed = (time.perf_counter() - t0) * 1000

        if match_ratio >= 0.8:
            status = JudgementStatus.entailed
            confidence = 0.9
        elif match_ratio == 0.0:
            claim_years = {d.year for d in claim_dates}
            context_years = {d.year for d in context_dates}
            if claim_years & context_years:
                status = JudgementStatus.entailed
                confidence = 0.6
            else:
                has_any_year_in_context = any(
                    abs(cy - cty) <= 2 for cy in claim_years for cty in context_years
                )
                if has_any_year_in_context:
                    status = JudgementStatus.contradicted
                    confidence = 0.7
                else:
                    status = JudgementStatus.not_in_context
                    confidence = 0.6
        else:
            status = JudgementStatus.contradicted
            confidence = 0.65

        return VerificationResult(
            claim_id=claim.claim_id,
            status=status,
            confidence=confidence,
            verifier_used=self.name,
            cost=VerificationCost(compute_ms=elapsed),
            notes=f"Matched {matched}/{len(claim_dates)} dates",
        )
