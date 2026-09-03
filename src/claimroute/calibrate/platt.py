from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from claimroute.types import ClaimType


class PlattCalibrator:
    """Per-claim-type Platt scaling using sklearn LogisticRegression."""

    def __init__(self, models: dict[ClaimType, LogisticRegression] | None = None):
        self._models = models or {}

    def calibrate(self, claim_type: ClaimType, raw_score: float) -> float:
        model = self._models.get(claim_type)
        if model is None:
            return raw_score
        prob = model.predict_proba(np.array([[raw_score]]))[0, 1]
        return float(prob)

    @classmethod
    def train(cls, data: list[tuple[ClaimType, float, bool]]) -> PlattCalibrator:
        by_type: dict[ClaimType, tuple[list[float], list[int]]] = {}
        for ct, score, label in data:
            if ct not in by_type:
                by_type[ct] = ([], [])
            by_type[ct][0].append(score)
            by_type[ct][1].append(int(label))

        models: dict[ClaimType, LogisticRegression] = {}
        for ct, (scores, labels) in by_type.items():
            if len(set(labels)) < 2 or len(labels) < 10:
                continue
            X = np.array(scores).reshape(-1, 1)
            y = np.array(labels)
            lr = LogisticRegression(solver="lbfgs", max_iter=1000)
            lr.fit(X, y)
            models[ct] = lr

        return cls(models)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for ct, model in self._models.items():
            data = {
                "coef": model.coef_.tolist(),
                "intercept": model.intercept_.tolist(),
                "classes": model.classes_.tolist(),
            }
            (path / f"{ct.value}.json").write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> PlattCalibrator:
        models: dict[ClaimType, LogisticRegression] = {}
        for ct in ClaimType:
            fpath = path / f"{ct.value}.json"
            if not fpath.exists():
                continue
            data = json.loads(fpath.read_text(encoding="utf-8"))
            lr = LogisticRegression()
            lr.coef_ = np.array(data["coef"])
            lr.intercept_ = np.array(data["intercept"])
            lr.classes_ = np.array(data["classes"])
            models[ct] = lr
        return cls(models)
