from __future__ import annotations

import re

from claimroute.types import ClaimType

_NUMERIC_PATTERNS = [
    re.compile(r"\d+\.?\d*\s*(%|percent|billion|million|thousand|B|M|K|T)", re.IGNORECASE),
    re.compile(r"[$€£¥]\s?\d"),
    re.compile(r"\d+\s*(times|fold|x)\b", re.IGNORECASE),
]

_TEMPORAL_PATTERNS = [
    re.compile(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(19|20)\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(r"\b(founded|established|started|launched|born|died)\s+(in|on|around)\b", re.IGNORECASE),
]

_COMPARISON_PATTERNS = [
    re.compile(
        r"\b(more|less|larger|smaller|greater|higher|lower|better|worse|faster|slower|"
        r"exceed|above|below|increase|decrease|caused|led\s+to|compared\s+to|"
        r"than|relative\s+to|outperform|surpass)\b",
        re.IGNORECASE,
    ),
]


def classify_by_rules(text: str) -> ClaimType | None:
    """Rule-based type classification. Returns None if no rule matches (defer to LLM)."""
    if any(p.search(text) for p in _NUMERIC_PATTERNS):
        return ClaimType.NUMERIC

    if any(p.search(text) for p in _TEMPORAL_PATTERNS):
        return ClaimType.TEMPORAL

    if any(p.search(text) for p in _COMPARISON_PATTERNS):
        return ClaimType.COMPARISON

    return None
