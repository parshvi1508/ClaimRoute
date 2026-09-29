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
        model: str = "llama-3.3-70b",
        base_url: str | None = None,
        api_key_env: str = "GROQ_API_KEY",
        max_concurrency: int = 4,
        use_multi_provider: bool = False,
        use_chunk_rank: bool = False,   # OFF by default: safer for F1 (see _rank_chunks)
        top_k_chunks: int = 3,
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
        self._use_chunk_rank = use_chunk_rank
        self._top_k_chunks = top_k_chunks

    @property
    def name(self) -> str:
        return "llm_fallback"

    # Common English stopwords — filtered out of overlap-score to prevent
    # articles/prepositions from dominating the ranker.
    _STOPWORDS: set[str] = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "in", "on", "at", "by", "to", "for", "from", "with", "about",
        "and", "or", "but", "if", "then", "than", "as", "so", "not", "no",
        "this", "that", "these", "those", "it", "its", "he", "she", "they",
        "we", "you", "i", "me", "my", "your", "our", "their", "them", "his",
        "her", "who", "what", "when", "where", "why", "how", "which",
        "do", "does", "did", "have", "has", "had", "will", "would", "can",
        "could", "should", "may", "might", "must", "s", "t",
    }

    @classmethod
    def _rank_chunks(
        cls,
        claim_text: str,
        chunks: list[PreparedChunk],
        top_k: int = 3,
        min_chunks_to_rank: int = 5,
    ) -> list[PreparedChunk]:
        """Filter LLM-fallback chunks when many exist.

        Pass-through when len(chunks) <= min_chunks_to_rank: preserves
        full evidence pool in the common RAGTruth case (2-4 chunks per
        sample) so this cannot regress F1 vs the unfiltered baseline.

        Only when contexts are long (>=min_chunks_to_rank windows), pick
        the top_k by stopword-filtered unigram overlap. Prevents "the"
        and other function words from dominating the ranker.
        """
        if len(chunks) <= min_chunks_to_rank:
            return chunks
        import re
        raw = set(re.findall(r"[a-zA-Z0-9]+", claim_text.lower()))
        toks = raw - cls._STOPWORDS
        if not toks:                # claim is all stopwords — do not filter
            return chunks
        scored = []
        for c in chunks:
            ctoks = set(re.findall(r"[a-zA-Z0-9]+", c.prompt_text.lower())) - cls._STOPWORDS
            scored.append((len(toks & ctoks), c))
        scored.sort(key=lambda x: -x[0])
        # Safety: if top score is 0, ranker found nothing meaningful -> return all.
        if scored and scored[0][0] == 0:
            return chunks
        return [c for _, c in scored[:top_k]]

    async def averify(
        self,
        claim: TypedClaim,
        chunks: list[PreparedChunk],
    ) -> VerificationResult:
        t0 = time.perf_counter()

        # Optional pre-rank + cap. OFF by default (use_chunk_rank=False) to preserve
        # full evidence pool = baseline recall. Turn on only when speed vs recall has
        # been paired-ablated on a slice and delta-F1 is within CI. Ranker itself has
        # guardrails (pass-through <=5 chunks, stopword filter, zero-overlap safety).
        if self._use_chunk_rank:
            judge_chunks = self._rank_chunks(claim.text, chunks, top_k=self._top_k_chunks)
        else:
            judge_chunks = chunks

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

        votes = list(await asyncio.gather(*[_judge_chunk(c) for c in judge_chunks]))
        self._api_calls += len(judge_chunks)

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
                api_calls=len(judge_chunks),
                tokens_used=len(judge_chunks) * 500,
                compute_ms=elapsed,
                estimated_usd=len(judge_chunks) * 0.0001,
            ),
        )
