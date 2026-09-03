from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rt4chart.dto import JudgementStatus


@dataclass(frozen=True)
class PremiseCheck:
    premise: str
    status: JudgementStatus
    reason: str
    evidence_clauses: list[str]


@dataclass(frozen=True)
class ParsedJudgement:
    final_status: JudgementStatus
    final_reason: str
    final_evidence_clauses: list[str]
    checks: list[PremiseCheck]
    computed_from_checks: bool


def parse_status(value: Any) -> JudgementStatus:
    s = str(value or "").strip().lower()
    if s in {"entailed", "supported", "support"}:
        return JudgementStatus.entailed
    if s in {"contradicted", "conflict", "contradiction"}:
        return JudgementStatus.contradicted
    if s in {"not_in_context", "not in context", "unsupported", "baseless"}:
        return JudgementStatus.not_in_context
    return JudgementStatus.not_in_context


def _normalize_reason(value: Any) -> str:
    return str(value or "").strip()


def _normalize_evidence_clauses(value: Any) -> list[str]:
    out: list[str] = []

    if isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
            elif isinstance(item, dict):
                # Backward compat: [{"quote": "..."}]
                quote = str(item.get("quote") or "").strip()
                if quote:
                    out.append(quote)

    # De-dupe while preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for s in out:
        if s not in seen:
            deduped.append(s)
            seen.add(s)
    return deduped


def _extract_checks(parsed: dict[str, Any]) -> list[PremiseCheck]:
    raw = parsed.get("checks")
    if not isinstance(raw, list):
        raw = parsed.get("premises")
    if not isinstance(raw, list):
        return []

    checks: list[PremiseCheck] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        premise = str(item.get("premise") or item.get("constraint") or item.get("text") or "").strip()
        if not premise:
            continue
        status = parse_status(item.get("status"))
        reason = _normalize_reason(item.get("reason") or item.get("notes") or item.get("explanation"))
        evidence_clauses = _normalize_evidence_clauses(item.get("evidence_clauses") or item.get("evidence"))
        if status == JudgementStatus.not_in_context:
            evidence_clauses = []
        checks.append(
            PremiseCheck(
                premise=premise,
                status=status,
                reason=reason,
                evidence_clauses=evidence_clauses,
            )
        )

    return checks


def _compute_final_from_checks(checks: list[PremiseCheck]) -> JudgementStatus | None:
    if not checks:
        return None
    if any(c.status == JudgementStatus.contradicted for c in checks):
        return JudgementStatus.contradicted
    if any(c.status == JudgementStatus.not_in_context for c in checks):
        return JudgementStatus.not_in_context
    return JudgementStatus.entailed


def parse_judgement_response(parsed: dict[str, Any]) -> ParsedJudgement:
    """
    Parse either:
    - Checks-only schema: {"checks":[...]}
    - New schema: {"checks":[...], "final": {"status":..., "reason":..., "evidence_clauses":[...]}}
    - Legacy schema: {"status":..., "reason":..., "evidence_clauses":[...]}
    """
    checks = _extract_checks(parsed)

    raw_final = parsed.get("final")
    if not isinstance(raw_final, dict):
        raw_final = parsed.get("verdict")
    if not isinstance(raw_final, dict):
        raw_final = {}

    computed = _compute_final_from_checks(checks)
    final_status = computed if computed is not None else parse_status(raw_final.get("status") or parsed.get("status"))

    final_reason = _normalize_reason(
        raw_final.get("reason")
        or parsed.get("reason")
        or raw_final.get("notes")
        or parsed.get("notes")
        or raw_final.get("rationale")
        or parsed.get("rationale")
        or raw_final.get("explanation")
        or parsed.get("explanation")
    )

    final_evidence_clauses = _normalize_evidence_clauses(
        raw_final.get("evidence_clauses")
        or parsed.get("evidence_clauses")
        or raw_final.get("evidence")
        or parsed.get("evidence")
    )

    if not final_evidence_clauses and checks:
        pooled: list[str] = []
        for c in checks:
            if c.status == final_status:
                pooled.extend(c.evidence_clauses)
        final_evidence_clauses = _normalize_evidence_clauses(pooled)[:3]

    if final_status == JudgementStatus.not_in_context:
        final_evidence_clauses = []

    if not final_reason and checks:
        # Best-effort: echo a failing premise reason, otherwise the first available one.
        for c in checks:
            if c.status != JudgementStatus.entailed and c.reason:
                final_reason = c.reason
                break
        if not final_reason:
            for c in checks:
                if c.reason:
                    final_reason = c.reason
                    break

    return ParsedJudgement(
        final_status=final_status,
        final_reason=final_reason,
        final_evidence_clauses=final_evidence_clauses[:3],
        checks=checks,
        computed_from_checks=computed is not None,
    )
