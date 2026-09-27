from __future__ import annotations

import asyncio
import os
import time

from claimroute.calibrate.platt import PlattCalibrator
from claimroute.classify.rules import classify_by_rules
from claimroute.eval.cost import CostReport
from claimroute.router import VerificationRouter
from claimroute.types import (
    ClaimJudgementResult,
    ClaimType,
    PipelineResult,
    PipelineSummary,
    TypedClaim,
    VerificationCost,
    VerificationResult,
)
from claimroute.verify.comparative import ComparativeVerifier
from claimroute.verify.llm_fallback import LLMFallbackVerifier
from claimroute.verify.nli import NLIVerifier
from claimroute.verify.numerical import NumericalVerifier
from claimroute.verify.temporal import TemporalVerifier
from rt4chart.detectors.rt.config import ChunkingConfig
from rt4chart.detectors.rt.judge import PreparedChunk
from rt4chart.dto import JudgementStatus, Sample
from rt4chart.llm.openai_client import AsyncOpenAIJsonClient, MultiProviderClient, OpenAIJsonClientConfig
from rt4chart.text import split_sentences_with_offsets


def _make_prepared_chunks(context: str, chunking: ChunkingConfig) -> list[PreparedChunk]:
    from rt4chart.detectors.rt.judge import _make_chunks

    sentences = split_sentences_with_offsets(context)
    raw_chunks = _make_chunks(sentences, chunking)
    return [
        PreparedChunk(
            chunk_id=i,
            sentences=ch,
            text="\n".join(f"[{s.sent_id}] {s.text}" for s in ch),
            prompt_text="\n".join(s.text for s in ch),
        )
        for i, ch in enumerate(raw_chunks)
    ]


def build_default_router(
    *,
    nli_device: str | None = None,
    fallback_model: str = "openai/gpt-oss-120b",
    fallback_base_url: str | None = None,
    use_multi_provider: bool = False,
) -> VerificationRouter:
    nli = NLIVerifier(device=nli_device)
    numerical = NumericalVerifier()
    temporal = TemporalVerifier()
    comparative = ComparativeVerifier(nli=nli)
    fallback = LLMFallbackVerifier(
        model=fallback_model, base_url=fallback_base_url, use_multi_provider=use_multi_provider,
    )

    verifiers = {
        ClaimType.FACTUAL: nli,
        ClaimType.NUMERIC: numerical,
        ClaimType.TEMPORAL: temporal,
        ClaimType.COMPARISON: comparative,
        ClaimType.ENTITY: nli,
        ClaimType.OTHER: fallback,
    }

    return VerificationRouter(verifiers=verifiers, fallback=fallback)


class ClaimRoutePipeline:
    def __init__(
        self,
        *,
        router: VerificationRouter | None = None,
        chunking: ChunkingConfig | None = None,
        calibrator: PlattCalibrator | None = None,
        extraction_model: str = "openai/gpt-oss-20b",
        extraction_base_url: str | None = None,
        use_multi_provider: bool = False,
    ):
        self._router = router or build_default_router()
        self._chunking = chunking or ChunkingConfig(window_sentences=25, overlap_sentences=10)
        self._calibrator = calibrator

        if use_multi_provider:
            config = OpenAIJsonClientConfig(model=extraction_model)
            self._llm = MultiProviderClient(config)
        else:
            base_url = extraction_base_url or os.environ.get("GROQ_BASE_URL")
            config = OpenAIJsonClientConfig(model=extraction_model, base_url=base_url)
            self._llm = AsyncOpenAIJsonClient(config)

        from rt4chart.detectors.rt.extractor import ClaimExtractor

        self._extractor = ClaimExtractor(self._llm)

    def _collect_and_clear_diagnostics(self) -> list[dict]:
        diags: list[dict] = []
        for verifier in self._router._verifiers.values():
            if hasattr(verifier, "get_diagnostics"):
                diags.extend(verifier.get_diagnostics())
                verifier.clear_diagnostics()
        if self._router._fallback and hasattr(self._router._fallback, "get_diagnostics"):
            diags.extend(self._router._fallback.get_diagnostics())
            self._router._fallback.clear_diagnostics()
        return diags

    async def averify(self, sample: Sample) -> PipelineResult:
        t0 = time.perf_counter()

        claims = await self._extractor.aextract(sample)
        chunks = _make_prepared_chunks(sample.context, self._chunking)

        typed_claims: list[TypedClaim] = []
        for c in claims:
            rule_type = classify_by_rules(c.text)
            if rule_type is not None:
                ct = rule_type
            else:
                ct = ClaimType.from_str(c.claim_type)
            typed_claims.append(TypedClaim(claim=c, claim_type=ct))

        results: list[VerificationResult] = []
        cost_report = CostReport()

        for tc in typed_claims:
            vr = await self._router.verify(tc, chunks)

            if self._calibrator:
                vr.confidence = self._calibrator.calibrate(tc.claim_type, vr.confidence)

            cost_report.add(tc.claim_type, vr.cost)
            results.append(vr)

        claim_judgements = []
        for tc, vr in zip(typed_claims, results):
            claim_judgements.append(
                ClaimJudgementResult(
                    claim=tc.claim,
                    claim_type=tc.claim_type,
                    status=vr.status,
                    confidence=vr.confidence,
                    evidence_spans=vr.evidence_spans,
                    verifier_used=vr.verifier_used,
                    cost=vr.cost,
                    raw_scores=vr.raw_scores,
                )
            )

        n_contradicted = sum(1 for vr in results if vr.status == JudgementStatus.contradicted)

        diags = self._collect_and_clear_diagnostics()

        return PipelineResult(
            sample_id=sample.sample_id,
            hallucinated=n_contradicted > 0,
            claims=claim_judgements,
            summary=PipelineSummary(
                n_claims=len(claims),
                n_entailed=sum(1 for vr in results if vr.status == JudgementStatus.entailed),
                n_contradicted=n_contradicted,
                n_not_in_context=sum(1 for vr in results if vr.status == JudgementStatus.not_in_context),
            ),
            diagnostics=diags,
        )

    async def averify_batch(
        self, samples: list[Sample], *, concurrency: int = 4
    ) -> list[PipelineResult]:
        sem = asyncio.Semaphore(concurrency)

        async def _one(s: Sample) -> PipelineResult:
            async with sem:
                return await self.averify(s)

        return list(await asyncio.gather(*[_one(s) for s in samples]))
