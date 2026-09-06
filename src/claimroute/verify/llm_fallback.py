from __future__ import annotations

import asyncio
import time

from claimroute.types import TypedClaim, VerificationCost, VerificationResult
from claimroute.verify.base import Verifier
from rt4chart.detectors.rt.config import ChunkingConfig
from rt4chart.detectors.rt.judge import EntailmentJudge, PreparedChunk
from rt4chart.dto import JudgementStatus, Sample
from rt4chart.llm.openai_client import AsyncOpenAIJsonClient, MultiProviderClient, OpenAIJsonClientConfig


class LLMFallbackVerifier(Verifier):
    """Wraps RT4CHART's EntailmentJudge for claims that don't fit deterministic verifiers."""

    def __init__(
        self,
        *,
        model: str = "openai/gpt-oss-120b",
        base_url: str | None = None,
        api_key_env: str = "GROQ_API_KEY",
        max_concurrency: int = 4,
        use_multi_provider: bool = False,
    ):
        import os

        config = OpenAIJsonClientConfig(
            model=model,
            base_url=base_url or os.environ.get("GROQ_BASE_URL"),
        )
        if use_multi_provider:
            self._llm = MultiProviderClient(config)
        else:
            self._llm = AsyncOpenAIJsonClient(config)
        self._chunking = ChunkingConfig(window_sentences=25, overlap_sentences=10)
        self._judge = EntailmentJudge(
            self._llm,
            chunking=self._chunking,
            max_concurrency=max_concurrency,
            judge_style="direct",
        )
        self._api_calls = 0

    @property
    def name(self) -> str:
        return "llm_fallback"

    async def averify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        t0 = time.perf_counter()

        sem = asyncio.Semaphore(4)
        dummy_sample = Sample(
            sample_id="fallback",
            task_type="QA",
            context="",
            question="",
            answer="",
        )

        async def _judge_chunk(chunk: PreparedChunk):
            return await self._judge._ajudge_one_chunk(
                dummy_sample,
                claim.claim,
                chunk=chunk,
                seed=42,
                trace=None,
                sem=sem,
            )

        votes = list(await asyncio.gather(*[_judge_chunk(c) for c in chunks]))
        self._api_calls += len(chunks)

        has_contra = any(v.status == JudgementStatus.contradicted for v in votes)
        has_entail = any(v.status == JudgementStatus.entailed for v in votes)

        if has_contra:
            status = JudgementStatus.contradicted
        elif has_entail:
            status = JudgementStatus.entailed
        else:
            status = JudgementStatus.not_in_context

        evidence = []
        for v in votes:
            if v.status == status and v.evidence_spans:
                evidence = v.evidence_spans
                break

        elapsed = (time.perf_counter() - t0) * 1000

        return VerificationResult(
            claim_id=claim.claim_id,
            status=status,
            confidence=0.75,
            evidence_spans=evidence,
            verifier_used=self.name,
            cost=VerificationCost(
                api_calls=len(chunks),
                tokens_used=len(chunks) * 500,
                compute_ms=elapsed,
                estimated_usd=len(chunks) * 0.0001,
            ),
        )
