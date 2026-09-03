from claimroute.eval.cost import CostReport
from claimroute.eval.per_type import TypeMetrics, evaluate_per_type
from claimroute.types import ClaimType, VerificationCost, VerificationResult
from rt4chart.dto import JudgementStatus


def test_type_metrics_f1():
    m = TypeMetrics(claim_type=ClaimType.FACTUAL, tp=8, fp=2, fn=2, tn=88)
    assert abs(m.precision - 0.8) < 1e-9
    assert abs(m.recall - 0.8) < 1e-9
    assert abs(m.f1 - 0.8) < 1e-9


def test_evaluate_per_type():
    results = [
        (VerificationResult(claim_id="1", status=JudgementStatus.contradicted, confidence=0.9), ClaimType.FACTUAL, True),
        (VerificationResult(claim_id="2", status=JudgementStatus.entailed, confidence=0.9), ClaimType.FACTUAL, False),
        (VerificationResult(claim_id="3", status=JudgementStatus.contradicted, confidence=0.8), ClaimType.NUMERIC, False),
    ]
    report = evaluate_per_type(results)
    assert ClaimType.FACTUAL in report.metrics
    assert report.metrics[ClaimType.FACTUAL].tp == 1
    assert report.metrics[ClaimType.FACTUAL].tn == 1
    assert report.metrics[ClaimType.NUMERIC].fp == 1
    assert report.overall.tp == 1


def test_cost_report():
    cr = CostReport()
    cr.add(ClaimType.FACTUAL, VerificationCost(api_calls=0, compute_ms=10.0))
    cr.add(ClaimType.OTHER, VerificationCost(api_calls=1, tokens_used=500, compute_ms=200.0, estimated_usd=0.001))
    assert cr.total.api_calls == 1
    assert cr.total.compute_ms == 210.0
