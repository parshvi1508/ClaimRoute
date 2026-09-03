from claimroute.types import ClaimType, VerificationCost


def test_claim_type_from_str():
    assert ClaimType.from_str("factual") == ClaimType.FACTUAL
    assert ClaimType.from_str("FACTUAL") == ClaimType.FACTUAL
    assert ClaimType.from_str("numeric") == ClaimType.NUMERIC
    assert ClaimType.from_str("number") == ClaimType.NUMERIC
    assert ClaimType.from_str("temporal") == ClaimType.TEMPORAL
    assert ClaimType.from_str("date") == ClaimType.TEMPORAL
    assert ClaimType.from_str("comparison") == ClaimType.COMPARISON
    assert ClaimType.from_str("causal") == ClaimType.COMPARISON
    assert ClaimType.from_str("entity") == ClaimType.ENTITY
    assert ClaimType.from_str("person") == ClaimType.ENTITY
    assert ClaimType.from_str("unknown") == ClaimType.OTHER
    assert ClaimType.from_str("gibberish") == ClaimType.OTHER


def test_verification_cost_add():
    a = VerificationCost(api_calls=1, tokens_used=100, compute_ms=10.0, estimated_usd=0.01)
    b = VerificationCost(api_calls=2, tokens_used=200, compute_ms=20.0, estimated_usd=0.02)
    c = a + b
    assert c.api_calls == 3
    assert c.tokens_used == 300
    assert c.compute_ms == 30.0
    assert abs(c.estimated_usd - 0.03) < 1e-9
