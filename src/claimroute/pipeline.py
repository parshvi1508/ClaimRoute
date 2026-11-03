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
    RoutingDecision,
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
    fallback_model: str = "llama-3.3-70b",
    fallback_base_url: str | None = None,
    use_multi_provider: bool = False,
    use_chunk_rank: bool = False,   # F1-safe default; flip only for speed ablation
    top_k_chunks: int = 3,
    comparative_mode: str = "plain_nli",
    comparative_llm_client=None,
    comparative_llm_model: str = "llama-3.3-70b",
) -> VerificationRouter:
    nli = NLIVerifier(device=nli_device)
    numerical = NumericalVerifier()
    temporal = TemporalVerifier()
    comparative = ComparativeVerifier(
        nli=nli,
        mode=comparative_mode,
        llm_client=comparative_llm_client,
        llm_model=comparative_llm_model,
    )
    fallback = LLMFallbackVerifier(
        model=fallback_model, base_url=fallback_base_url, use_multi_provider=use_multi_provider,
        use_chunk_rank=use_chunk_rank, top_k_chunks=top_k_chunks,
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
        extraction_model: str = "qwen3-32b",
        extraction_base_url: str | None = None,
        use_multi_provider: bool = False,
        extractor: object | None = None,
    ):
        self._router = router or build_default_router()
        self._chunking = chunking or ChunkingConfig(window_sentences=25, overlap_sentences=10)
        self._calibrator = calibrator

        if extractor is not None:
            self._llm = None
            self._extractor = extractor
            return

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
        routing_decisions: list[RoutingDecision] = []
        for c in claims:
            rule_type = classify_by_rules(c.text)
            if rule_type is not None:
                ct = rule_type
                rd_source = "rule"
                rd_conf = 1.0
                rd_reason = f"rule-hit -> {ct.value}"
            else:
                ct = ClaimType.from_str(c.claim_type)
                rd_source = "extractor_llm"
                rd_conf = 0.75  # placeholder; extractor is single-label, no confidence exposed
                rd_reason = f"extractor label={c.claim_type!r} -> {ct.value}"
            typed_claims.append(TypedClaim(claim=c, claim_type=ct))
            routing_decisions.append(RoutingDecision(
                predicted_type=ct,
                classifier_confidence=rd_conf,
                classifier_source=rd_source,
                verifier_chosen="",     # filled after verify
                fallback_triggered=False,
                dual_verified=False,
                reason=rd_reason,
            ))

        cost_report = CostReport()

        # Verify all claims in parallel within the sample (was serial; ~10x speed win
        # on typical 10-claim samples when LLM fallback dominates).
        results: list[VerificationResult] = list(
            await asyncio.gather(*[self._router.verify(tc, chunks) for tc in typed_claims])
        )

        for tc, vr, rd in zip(typed_claims, results, routing_decisions):
            if self._calibrator:
                vr.confidence = self._calibrator.calibrate(tc.claim_type, vr.confidence)
            cost_report.add(tc.claim_type, vr.cost)
            rd.verifier_chosen = vr.verifier_used
            rd.fallback_triggered = (vr.verifier_used == "llm_fallback"
                                     and tc.claim_type != ClaimType.OTHER)
            # Layer 4: record verifier-specific sub-mode so ablations are
            # reconstructable from routing_audit.csv alone.
            verifier_instance = self._router._verifiers.get(tc.claim_type)
            if verifier_instance is not None and hasattr(verifier_instance, "mode"):
                rd.verifier_mode = str(verifier_instance.mode)

        claim_judgements = []
        for tc, vr, rd in zip(typed_claims, results, routing_decisions):
            # Layer 3: per-claim P(hallucinated). contradicted -> conf; entailed -> 1-conf;
            # not_in_context -> conservative 0.5. Calibrator (if fit) refines this later.
            if vr.status == JudgementStatus.contradicted:
                p_hall = vr.confidence
            elif vr.status == JudgementStatus.entailed:
                p_hall = 1.0 - vr.confidence
            else:
                p_hall = 0.5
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
                    routing_decision=rd,
                    calibrated_prob_hallucinated=round(p_hall, 4),
                )
            )

        n_contradicted = sum(1 for vr in results if vr.status == JudgementStatus.contradicted)

        # Layer 3: noisy-OR sample-level P(hallucinated) = 1 - prod(1 - p_i)
        prod = 1.0
        for cj in claim_judgements:
            prod *= (1.0 - (cj.calibrated_prob_hallucinated or 0.0))
        p_hall_sample = round(1.0 - prod, 4)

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
                p_hallucinated_noisy_or=p_hall_sample,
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
