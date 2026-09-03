from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


@dataclass
class TraceEvent:
    ts: float
    type: str
    payload: dict[str, Any]


@dataclass
class CaseTrace:
    sample_id: str
    events: list[TraceEvent] = field(default_factory=list)

    def emit(self, type: str, payload: dict[str, Any]) -> None:
        self.events.append(TraceEvent(ts=time.time(), type=type, payload=payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "events": [
                {"ts": e.ts, "type": e.type, "payload": e.payload}
                for e in self.events
            ],
        }


@dataclass(frozen=True)
class RunLogger:
    run_dir: Path

    @staticmethod
    def create(root_dir: str | Path, *, run_id: str | None = None) -> "RunLogger":
        root_dir = Path(root_dir)
        rid = run_id or _utc_now_id()
        run_dir = root_dir / rid
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        return RunLogger(run_dir=run_dir)

    @staticmethod
    def open_existing(run_dir: str | Path) -> "RunLogger":
        run_dir = Path(run_dir)
        if not run_dir.exists() or not run_dir.is_dir():
            raise FileNotFoundError(f"Run dir does not exist: {run_dir}")
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        return RunLogger(run_dir=run_dir)

    def write_run_meta(self, meta: dict[str, Any]) -> None:
        (self.run_dir / "run_meta.json").write_text(_json_dumps(meta), encoding="utf-8")

    def new_case(self, sample_id: str) -> CaseTrace:
        return CaseTrace(sample_id=sample_id)

    def write_case(self, trace: CaseTrace) -> Path:
        out = self.run_dir / "logs" / f"{trace.sample_id}.json"
        out.write_text(_json_dumps(trace.to_dict()), encoding="utf-8")
        return out
