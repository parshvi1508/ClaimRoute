import pytest

from claimroute.router import VerificationRouter
from claimroute.types import ClaimType, TypedClaim, VerificationCost, VerificationResult
from claimroute.verify.base import Verifier, VerificationUnsupported
from rt4chart.detectors.rt.judge import PreparedChunk
from rt4chart.dto import Claim, JudgementStatus


class MockVerifier(Verifier):
    def __init__(self, name: str, status: JudgementStatus = JudgementStatus.entailed):
        self._name = name
        self._status = status

    @property
    def name(self) -> str:
        return self._name

    async def averify(self, claim, chunks):
        return VerificationResult(
            claim_id=claim.claim_id,
            status=self._status,
            confidence=0.9,
            verifier_used=self._name,
        )


class FailingVerifier(Verifier):
    @property
    def name(self) -> str:
        return "failing"

    async def averify(self, claim, chunks):
        raise VerificationUnsupported("can't handle this")


@pytest.mark.asyncio
async def test_routes_to_correct_verifier():
    router = VerificationRouter(
        verifiers={
            ClaimType.FACTUAL: MockVerifier("nli"),
            ClaimType.NUMERIC: MockVerifier("numerical"),
        },
        fallback=MockVerifier("fallback"),
    )
    claim = TypedClaim(
        claim=Claim(claim_id="r1", text="test", claim_type="factual"),
        claim_type=ClaimType.FACTUAL,
    )
    result = await router.verify(claim, [])
    assert result.verifier_used == "nli"


@pytest.mark.asyncio
async def test_falls_back_on_unsupported():
    fallback = MockVerifier("fallback")
    router = VerificationRouter(
        verifiers={ClaimType.NUMERIC: FailingVerifier()},
        fallback=fallback,
    )
    claim = TypedClaim(
        claim=Claim(claim_id="r2", text="test", claim_type="numeric"),
        claim_type=ClaimType.NUMERIC,
    )
    result = await router.verify(claim, [])
    assert result.verifier_used == "fallback"


@pytest.mark.asyncio
async def test_unregistered_type_uses_fallback():
    router = VerificationRouter(
        verifiers={},
        fallback=MockVerifier("fallback"),
    )
    claim = TypedClaim(
        claim=Claim(claim_id="r3", text="test", claim_type="other"),
        claim_type=ClaimType.OTHER,
    )
    result = await router.verify(claim, [])
    assert result.verifier_used == "fallback"
