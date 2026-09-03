import pytest

from claimroute.types import ClaimType, TypedClaim
from claimroute.verify.numerical import NumericalVerifier, _extract_numbers, _parse_number
from rt4chart.dto import Claim, JudgementStatus


def test_parse_number_basic():
    assert _parse_number("42") == 42.0
    assert _parse_number("3.14") == 3.14
    assert _parse_number("1,000") == 1000.0


def test_parse_number_with_units():
    assert _parse_number("4.2 billion") == 4.2e9
    assert _parse_number("$500M") == 500e6
    assert _parse_number("3K") == 3000.0


def test_extract_numbers():
    nums = _extract_numbers("Revenue was $4.2 billion and profit was $500M")
    assert len(nums) >= 2
    assert any(abs(n - 4.2e9) < 1e6 for n in nums)
    assert any(abs(n - 500e6) < 1e3 for n in nums)


@pytest.mark.asyncio
async def test_numerical_verifier_match():
    verifier = NumericalVerifier(tolerance=0.01)
    from rt4chart.detectors.rt.judge import PreparedChunk
    from rt4chart.text import Sentence

    claim = TypedClaim(
        claim=Claim(claim_id="n1", text="Revenue was $4.2 billion", claim_type="numeric"),
        claim_type=ClaimType.NUMERIC,
    )
    chunks = [
        PreparedChunk(
            chunk_id=0,
            sentences=[Sentence(sent_id=0, text="The company reported revenue of $4.2 billion.", start=0, end=47)],
            text="The company reported revenue of $4.2 billion.",
            prompt_text="The company reported revenue of $4.2 billion.",
        )
    ]
    result = await verifier.averify(claim, chunks)
    assert result.status == JudgementStatus.entailed
