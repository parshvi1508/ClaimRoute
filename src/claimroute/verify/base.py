from __future__ import annotations

from abc import ABC, abstractmethod

from claimroute.types import TypedClaim, VerificationResult
from rt4chart.detectors.rt.judge import PreparedChunk


class VerificationUnsupported(Exception):
    """Raised when a verifier cannot handle a specific claim. Triggers fallback."""


class Verifier(ABC):
    @abstractmethod
    async def averify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...
