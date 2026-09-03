from claimroute.classify.rules import classify_by_rules
from claimroute.types import ClaimType


def test_numeric_detection():
    assert classify_by_rules("Revenue was $4.2 billion") == ClaimType.NUMERIC
    assert classify_by_rules("The stock dropped 15%") == ClaimType.NUMERIC
    assert classify_by_rules("Sales grew 3x in 2023") == ClaimType.NUMERIC


def test_temporal_detection():
    assert classify_by_rules("Founded in 2005") == ClaimType.TEMPORAL
    assert classify_by_rules("The event happened on January 15, 2024") == ClaimType.TEMPORAL
    assert classify_by_rules("The company was established in 1998") == ClaimType.TEMPORAL


def test_comparison_detection():
    assert classify_by_rules("Apple is larger than Google") == ClaimType.COMPARISON
    assert classify_by_rules("Revenue increased compared to last year") == ClaimType.COMPARISON
    assert classify_by_rules("This caused a market crash") == ClaimType.COMPARISON


def test_no_match_returns_none():
    assert classify_by_rules("The sky is blue") is None
    assert classify_by_rules("Paris is the capital of France") is None
