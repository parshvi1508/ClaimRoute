from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from claimroute.types import TypedClaim, VerificationCost, VerificationResult
from claimroute.verify.base import Verifier
from rt4chart.detectors.rt.judge import PreparedChunk
from rt4chart.dto import EvidenceSpan, JudgementStatus

_NLI_MODEL_NAME = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
_LABEL_MAP = {0: "entailment", 1: "neutral", 2: "contradiction"}


class NLIVerifier(Verifier):
    """DeBERTa-based NLI verifier for factual and entity claims."""

    def __init__(self, model_name: str = _NLI_MODEL_NAME, device: str | None = None):
        self._model_name = model_name
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Any = None
        self._tokenizer: Any = None
        self._diagnostics: list[dict] = []

    def _load(self) -> None:
        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self._model_name)
        self._model.to(self._device)
        self._model.eval()

    @property
    def name(self) -> str:
        return "nli"

    def get_diagnostics(self) -> list[dict]:
        return list(self._diagnostics)

    def clear_diagnostics(self) -> None:
        self._diagnostics.clear()

    def _classify(self, premise: str, hypothesis: str) -> tuple[str, dict[str, float], bool]:
        self._load()
        inputs = self._tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self._device)
        truncated = inputs["input_ids"].shape[1] >= 512
        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        scores = {_LABEL_MAP[i]: probs[i] for i in range(3)}
        predicted = max(scores, key=lambda k: scores[k])
        return predicted, scores, truncated

    async def averify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        t0 = time.perf_counter()

        votes: list[tuple[JudgementStatus, float, list[EvidenceSpan], dict[str, float]]] = []

        for chunk in chunks:
            label, scores, truncated = self._classify(chunk.prompt_text, claim.text)

            self._diagnostics.append({
                "claim_id": claim.claim_id,
                "claim_text": claim.text[:200],
                "chunk_id": chunk.chunk_id,
                "chunk_text_len": len(chunk.prompt_text),
                "truncated": truncated,
                "scores": {k: round(v, 4) for k, v in scores.items()},
                "predicted": label,
            })

            if label == "entailment":
                status = JudgementStatus.entailed
                confidence = scores["entailment"]
            elif label == "contradiction":
                status = JudgementStatus.contradicted
                confidence = scores["contradiction"]
            else:
                status = JudgementStatus.not_in_context
                confidence = scores["neutral"]

            evidence: list[EvidenceSpan] = []
            if status != JudgementStatus.not_in_context and chunk.sentences:
                best_sent = chunk.sentences[0]
                evidence = [
                    EvidenceSpan(
                        sent_id=best_sent.sent_id,
                        start=0,
                        end=len(best_sent.text),
                        text=best_sent.text[:200],
                    )
                ]
            votes.append((status, confidence, evidence, scores))

        has_contra = any(s == JudgementStatus.contradicted for s, _, _, _ in votes)
        has_entail = any(s == JudgementStatus.entailed for s, _, _, _ in votes)

        if has_contra:
            final_status = JudgementStatus.contradicted
            best = max(
                [(s, c, e, sc) for s, c, e, sc in votes if s == JudgementStatus.contradicted],
                key=lambda x: x[1],
            )
        elif has_entail:
            final_status = JudgementStatus.entailed
            best = max(
                [(s, c, e, sc) for s, c, e, sc in votes if s == JudgementStatus.entailed],
                key=lambda x: x[1],
            )
        else:
            final_status = JudgementStatus.not_in_context
            best = max(votes, key=lambda x: x[1]) if votes else (JudgementStatus.not_in_context, 0.5, [], {"entailment": 0, "neutral": 1, "contradiction": 0})

        max_contra = max((sc["contradiction"] for _, _, _, sc in votes), default=0.0)
        max_entail = max((sc["entailment"] for _, _, _, sc in votes), default=0.0)
        agg_scores = {
            "entailment": round(max_entail, 4),
            "contradiction": round(max_contra, 4),
            "neutral": round(best[3].get("neutral", 0), 4),
            "best_chunk_scores": {k: round(v, 4) for k, v in best[3].items()},
        }

        elapsed = (time.perf_counter() - t0) * 1000

        return VerificationResult(
            claim_id=claim.claim_id,
            status=final_status,
            confidence=best[1],
            evidence_spans=best[2],
            verifier_used=self.name,
            cost=VerificationCost(api_calls=0, tokens_used=0, compute_ms=elapsed),
            raw_scores=agg_scores,
        )
