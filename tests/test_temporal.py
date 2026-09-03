import pytest

from claimroute.types import ClaimType, TypedClaim
from claimroute.verify.temporal import TemporalVerifier, _extract_dates
from rt4chart.detectors.rt.judge import PreparedChunk
from rt4chart.dto import Claim, JudgementStatus
from rt4chart.text import Sentence


def test_extract_dates_years():
    dates = _extract_dates("The company was founded in 2005 and went public in 2010")
    years = {d.year for d in dates}
    assert 2005 in years
    assert 2010 in years


def test_extract_dates_full():
    dates = _extract_dates("On January 15, 2024, the deal was announced")
    assert any(d.year == 2024 and d.month == 1 and d.day == 15 for d in dates)


@pytest.mark.asyncio
async def test_temporal_verifier_match():
    verifier = TemporalVerifier()
    claim = TypedClaim(
        claim=Claim(claim_id="t1", text="Founded in 2005", claim_type="temporal"),
        claim_type=ClaimType.TEMPORAL,
    )
    chunks = [
        PreparedChunk(
            chunk_id=0,
            sentences=[Sentence(sent_id=0, text="The company was founded in 2005.", start=0, end=31)],
            text="The company was founded in 2005.",
            prompt_text="The company was founded in 2005.",
        )
    ]
    result = await verifier.averify(claim, chunks)
    assert result.status == JudgementStatus.entailed
