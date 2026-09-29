"""Thin Weights and Biases wrapper.

Design goals:
- No hard dependency on wandb (works if `pip install wandb` was skipped).
- No hard dependency on `WANDB_API_KEY` env var (offline mode falls back
  to a no op logger, so notebook cells never crash on a missing key).
- One flat `log(dict)` call per sample: keeps the notebook loop clean.
"""
from __future__ import annotations

import os
from typing import Any


class WandbLogger:
    def __init__(self, run: Any | None = None):
        self._run = run

    @property
    def enabled(self) -> bool:
        return self._run is not None

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if self._run is None:
            return
        self._run.log(metrics, step=step)

    def log_artifact(self, path: str, name: str, artifact_type: str = "dataset") -> None:
        if self._run is None:
            return
        try:
            import wandb
            art = wandb.Artifact(name=name, type=artifact_type)
            art.add_file(path)
            self._run.log_artifact(art)
        except Exception:
            pass

    def finish(self) -> None:
        if self._run is None:
            return
        try:
            self._run.finish()
        except Exception:
            pass

    @classmethod
    def disabled(cls) -> "WandbLogger":
        return cls(run=None)

    @classmethod
    def init(
        cls,
        *,
        project: str = "claimroute",
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> "WandbLogger":
        """Best effort init. Returns a disabled logger on any failure
        (wandb missing, no API key, offline environment, network error).
        Never raises."""
        if os.environ.get("WANDB_DISABLED") == "true":
            return cls.disabled()
        try:
            import wandb  # type: ignore
        except ImportError:
            return cls.disabled()
        try:
            if not os.environ.get("WANDB_API_KEY"):
                return cls.disabled()
            run = wandb.init(
                project=project,
                name=run_name,
                config=config or {},
                tags=tags or [],
                reinit=True,
            )
            return cls(run=run)
        except Exception:
            return cls.disabled()
