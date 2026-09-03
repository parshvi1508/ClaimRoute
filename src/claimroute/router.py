from __future__ import annotations

from claimroute.types import ClaimType, TypedClaim, VerificationResult
from claimroute.verify.base import Verifier, VerificationUnsupported
from rt4chart.detectors.rt.judge import PreparedChunk


class VerificationRouter:
    """Routes typed claims to specialized verifiers. Core novelty of ClaimRoute."""

    def __init__(
        self,
        verifiers: dict[ClaimType, Verifier],
        fallback: Verifier | None = None,
    ):
        self._verifiers = verifiers
        self._fallback = fallback

    async def verify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        verifier = self._verifiers.get(claim.claim_type)

        if verifier is None:
            if self._fallback is None:
                raise ValueError(
                    f"No verifier registered for {claim.claim_type} and no fallback configured"
                )
            return await self._fallback.averify(claim, chunks)

        try:
            return await verifier.averify(claim, chunks)
        except VerificationUnsupported:
            if self._fallback is not None:
                return await self._fallback.averify(claim, chunks)
            raise

    @property
    def registered_types(self) -> list[ClaimType]:
        return list(self._verifiers.keys())
