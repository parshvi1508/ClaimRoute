from __future__ import annotations

from typing import Any, Protocol

from rt4chart.dto import Sample


class GroundednessRecord(Protocol):
    sample: Sample
    gold_has_any: bool
    gold_has_conflict: bool
    gold_has_baseless: bool
    raw_labels: list[dict[str, Any]]

