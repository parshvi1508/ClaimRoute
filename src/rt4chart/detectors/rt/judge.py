from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rt4chart.dto import AggregateRound, ChunkVote, Claim, ClaimJudgement, EvidenceSpan, JudgementStatus, Sample
from rt4chart.llm.openai_client import AsyncOpenAIJsonClient, ContentFilterError, OpenAIJsonError
from rt4chart.text import Sentence, match_evidence_clauses_to_sentence_spans, split_sentences_with_offsets
from rt4chart.trace import CaseTrace
from tqdm import tqdm

from .config import ChunkingConfig
_DEFAULT_JUDGE_SYSTEM_PROMPT = (
    "You are a faithful entailment judge. Given a context chunk, a question, and a claim, "
    "determine whether the claim is entailed by, contradicted by, or not present in the context. "
    "Use ONLY the provided context chunk. Do NOT use world knowledge. "
    "Return a JSON object with your analysis."
)


def get_rt_judge_system_prompt(
    prompt: str = "baseline",
    judge_style: str = "premise",
    prompt_path: "Path | None" = None,
) -> str:
    if prompt_path is not None:
        return prompt_path.read_text(encoding="utf-8").strip()
    return _DEFAULT_JUDGE_SYSTEM_PROMPT
from .structured_judgement import parse_judgement_response


def _make_chunks(sentences: list[Sentence], cfg: ChunkingConfig) -> list[list[Sentence]]:
    if not sentences:
        return [[]]
    window = max(1, cfg.window_sentences)
    overlap = max(0, min(cfg.overlap_sentences, window - 1))
    step = window - overlap
    chunks: list[list[Sentence]] = []
    start = 0
    while start < len(sentences):
        end = min(len(sentences), start + window)
        chunks.append(sentences[start:end])
        start += step
        if cfg.max_chunks is not None and len(chunks) >= cfg.max_chunks:
            break
    return chunks


@dataclass(frozen=True)
class PreparedChunk:
    chunk_id: int
    sentences: list[Sentence]
    text: str
    prompt_text: str


@dataclass(frozen=True)
class PreparedContext:
    sentences: list[Sentence]
    chunks: list[PreparedChunk]
    chunking: ChunkingConfig


def _find_content_filter(exc: BaseException) -> ContentFilterError | None:
    if isinstance(exc, ContentFilterError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            found = _find_content_filter(sub)
            if found is not None:
                return found
    return None


def _find_openai_json_error(exc: BaseException) -> OpenAIJsonError | None:
    if isinstance(exc, OpenAIJsonError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            found = _find_openai_json_error(sub)
            if found is not None:
                return found
    return None


class EntailmentJudge:
    def __init__(
        self,
        llm: AsyncOpenAIJsonClient,
        *,
        chunking: ChunkingConfig,
        max_concurrency: int,
        system_prompt_name: str = "baseline",
        system_prompt_path: Path | None = None,
        judge_style: str = "premise",
    ):
        self._llm = llm
        self._chunking = chunking
        self._max_concurrency = max(1, max_concurrency)
        self._judge_style = judge_style.strip().lower()
        self._system_prompt = get_rt_judge_system_prompt(
            prompt=system_prompt_name,
            judge_style=self._judge_style,
            prompt_path=system_prompt_path,
        )

    @property
    def llm(self) -> AsyncOpenAIJsonClient:
        return self._llm

    def prepare_context(self, sample: Sample, *, trace: CaseTrace | None = None) -> PreparedContext:
        sentences = split_sentences_with_offsets(sample.context)
        raw_chunks = _make_chunks(sentences, self._chunking)
        chunks = [
            PreparedChunk(
                chunk_id=i,
                sentences=ch,
                text="\n".join(f"[{s.sent_id}] {s.text}" for s in ch),
                prompt_text="\n".join(s.text for s in ch),
            )
            for i, ch in enumerate(raw_chunks)
        ]
        prepared = PreparedContext(sentences=sentences, chunks=chunks, chunking=self._chunking)
        if trace is not None:
            trace.emit(
                "context.sentences",
                {"n_sentences": len(sentences), "sentences": [s.__dict__ for s in sentences]},
            )
            trace.emit(
                "context.chunks",
                {
                    "chunking": {
                        "window_sentences": self._chunking.window_sentences,
                        "overlap_sentences": self._chunking.overlap_sentences,
                        "max_chunks": self._chunking.max_chunks,
                    },
                    "n_chunks": len(chunks),
                    "chunks": [
                        {
                            "chunk_id": ch.chunk_id,
                            "sent_ids": [s.sent_id for s in ch.sentences],
                            "text": ch.text,
                        }
                        for ch in chunks
                    ],
                },
            )
        return prepared

    async def ajudge_many(
        self,
        sample: Sample,
        claims: list[Claim],
        *,
        prepared: PreparedContext | None = None,
        sem: asyncio.Semaphore | None = None,
        seed: int | None = None,
        progress: bool = False,
        trace: CaseTrace | None = None,
    ) -> list[ClaimJudgement]:
        prepared = prepared or self.prepare_context(sample, trace=trace)
        sem = sem or asyncio.Semaphore(self._max_concurrency)

        judgements: list[ClaimJudgement | None] = [None] * len(claims)
        pbar = tqdm(
            total=len(claims),
            desc="Judging claims",
            unit="claim",
            disable=(not progress) or (len(claims) < 2),
        )

        async def _judge_one_claim(claim_i: int) -> None:
            claim = claims[claim_i]
            votes: list[ChunkVote | None] = [None] * len(prepared.chunks)

            async def _run_one(chunk: PreparedChunk) -> None:
                votes[chunk.chunk_id] = await self._ajudge_one_chunk(
                    sample,
                    claim,
                    chunk=chunk,
                    seed=seed,
                    trace=trace,
                    sem=sem,
                )

            async with asyncio.TaskGroup() as tg:
                for ch in prepared.chunks:
                    tg.create_task(_run_one(ch))

            votes_final = [v for v in votes if v is not None]
            if len(votes_final) != len(prepared.chunks):
                raise RuntimeError("Internal error: missing chunk votes")
            reduced = self._reduce_votes(claim, votes_final)
            if reduced.instability:
                reduced = await self._aaggregate_correct(
                    sample,
                    claim,
                    prepared=prepared,
                    votes=votes_final,
                    seed=seed,
                    trace=trace,
                    sem=sem,
                )
            judgements[claim_i] = reduced
            if trace is not None:
                trace.emit(
                    "judge.claim_reduced",
                    {
                        "claim_id": claim.claim_id,
                        "claim": claim.text,
                        "final": reduced.model_dump(),
                    },
                )

        tasks = [asyncio.create_task(_judge_one_claim(i)) for i in range(len(claims))]
        try:
            for fut in asyncio.as_completed(tasks):
                await fut
                pbar.update(1)
        except BaseExceptionGroup as eg:
            cf = _find_content_filter(eg)
            if cf is not None:
                if trace is not None:
                    trace.emit("judge.content_filter", {"error": str(cf)})
                raise cf
            oe = _find_openai_json_error(eg)
            if oe is not None:
                if trace is not None:
                    trace.emit("judge.openai_json_error", {"error": str(oe)})
                raise oe
            raise
        finally:
            pbar.close()
            await asyncio.gather(*tasks, return_exceptions=True)

        finalized = [j for j in judgements if j is not None]
        if len(finalized) != len(claims):  # pragma: no cover
            raise RuntimeError("Internal error: missing claim judgements")
        return finalized

    async def ajudge_many_votes(
        self,
        sample: Sample,
        claims: list[Claim],
        *,
        prepared: PreparedContext | None = None,
        sem: asyncio.Semaphore | None = None,
        seed: int | None = None,
        progress: bool = False,
        trace: CaseTrace | None = None,
    ) -> list[list[ChunkVote]]:
        """
        Return raw chunk-level votes for each claim without any reduction/correction.

        This is used by ablation modes that aggregate votes outside the judge to
        intentionally skip:
        - claim-level vote reduction
        - aggregate correction rounds
        """
        prepared = prepared or self.prepare_context(sample, trace=trace)
        sem = sem or asyncio.Semaphore(self._max_concurrency)

        votes_by_claim: list[list[ChunkVote] | None] = [None] * len(claims)
        pbar = tqdm(
            total=len(claims),
            desc="Judging claims (votes-only)",
            unit="claim",
            disable=(not progress) or (len(claims) < 2),
        )

        async def _judge_one_claim(claim_i: int) -> None:
            claim = claims[claim_i]
            votes: list[ChunkVote | None] = [None] * len(prepared.chunks)

            async def _run_one(chunk: PreparedChunk) -> None:
                votes[chunk.chunk_id] = await self._ajudge_one_chunk(
                    sample,
                    claim,
                    chunk=chunk,
                    seed=seed,
                    trace=trace,
                    sem=sem,
                )

            async with asyncio.TaskGroup() as tg:
                for ch in prepared.chunks:
                    tg.create_task(_run_one(ch))

            votes_final = [v for v in votes if v is not None]
            if len(votes_final) != len(prepared.chunks):
                raise RuntimeError("Internal error: missing chunk votes")
            votes_by_claim[claim_i] = votes_final
            if trace is not None:
                trace.emit(
                    "judge.claim_votes",
                    {
                        "claim_id": claim.claim_id,
                        "claim": claim.text,
                        "votes": [v.model_dump() for v in votes_final],
                    },
                )

        tasks = [asyncio.create_task(_judge_one_claim(i)) for i in range(len(claims))]
        try:
            for fut in asyncio.as_completed(tasks):
                await fut
                pbar.update(1)
        except BaseExceptionGroup as eg:
            cf = _find_content_filter(eg)
            if cf is not None:
                if trace is not None:
                    trace.emit("judge.content_filter", {"error": str(cf)})
                raise cf
            oe = _find_openai_json_error(eg)
            if oe is not None:
                if trace is not None:
                    trace.emit("judge.openai_json_error", {"error": str(oe)})
                raise oe
            raise
        finally:
            pbar.close()
            await asyncio.gather(*tasks, return_exceptions=True)

        finalized = [v for v in votes_by_claim if v is not None]
        if len(finalized) != len(claims):  # pragma: no cover
            raise RuntimeError("Internal error: missing claim votes")
        return finalized

    async def _ajudge_one_chunk(
        self,
        sample: Sample,
        claim: Claim,
        *,
        chunk: PreparedChunk,
        seed: int | None,
        trace: CaseTrace | None,
        sem: asyncio.Semaphore,
        component: str | None = None,
    ) -> ChunkVote:
        system_prompt = self._system_prompt

        if self._judge_style == "direct":
            user_prompt = (
                "<context_chunk>\n"
                f"{chunk.prompt_text}\n"
                "</context_chunk>\n\n"
                "<question>\n"
                f"{sample.question}\n"
                "</question>\n\n"
                "<claim>\n"
                f"{claim.text}\n"
                "</claim>\n\n"
                "<return_format>\n"
                '{"status":"...","reason":"...","evidence_clauses":["..."]}\n'
                "</return_format>\n\n"
                "<instructions>\n"
                "Use ONLY <context_chunk> to judge the claim. Ignore world knowledge.\n"
                "Return JSON only with keys in this order: status, reason, evidence_clauses.\n"
                "</instructions>"
            )
            schema_hint = (
                "Object with keys: status (str), reason (str), evidence_clauses (list[str]). "
                'Status is one of: "entailed", "contradicted", "not_in_context".'
            )
        else:
            user_prompt = (
                "<context_chunk>\n"
                f"{chunk.prompt_text}\n"
                "</context_chunk>\n\n"
                "<question>\n"
                f"{sample.question}\n"
                "</question>\n\n"
                "<claim>\n"
                f"{claim.text}\n"
                "</claim>\n\n"
                "<return_format>\n"
                '{"checks":[...],"final":{...}}\n'
                "</return_format>\n\n"
                "<instructions>\n"
                "Use ONLY <context_chunk> to judge the claim. Ignore world knowledge.\n"
                "Return JSON only with keys in this order: checks, final.\n"
                "</instructions>"
            )
            schema_hint = (
                "Object with keys: checks (array of objects {premise:str,status:str,reason:str,evidence_clauses:list[str]}), "
                "final (object {status:str,reason:str,evidence_clauses:list[str]})."
            )

        component = component or f"entailment_judge_chunk|claim:{claim.claim_id}|chunk:{chunk.chunk_id}"
        async with sem:
            parsed: dict[str, Any] = await self._llm.acomplete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_schema_hint=schema_hint,
                seed=seed,
                trace=trace,
                component=component,
            )

        judged = parse_judgement_response(parsed)
        status = judged.final_status
        reason = judged.final_reason
        evidence_clauses = judged.final_evidence_clauses

        spans: list[EvidenceSpan] = []
        if status != JudgementStatus.not_in_context and evidence_clauses:
            for sent_id, start, end, text in match_evidence_clauses_to_sentence_spans(
                chunk.sentences, evidence_clauses
            ):
                spans.append(EvidenceSpan(sent_id=sent_id, start=start, end=end, text=text))

        # Enforce: not_in_context => no evidence.
        if status == JudgementStatus.not_in_context:
            spans = []

        vote = ChunkVote(
            chunk_id=chunk.chunk_id,
            status=status,
            evidence_spans=spans,
            notes=reason or None,
        )
        if trace is not None:
            trace.emit(
                "judge.chunk_vote",
                {
                    "claim_id": claim.claim_id,
                    "chunk_id": chunk.chunk_id,
                    "vote": vote.model_dump(),
                    "raw_parsed": parsed,
                },
            )
        return vote

    def _evidence_sent_ids(self, votes: list[ChunkVote], status: JudgementStatus) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for v in votes:
            if v.status != status:
                continue
            for span in v.evidence_spans:
                sid = int(span.sent_id)
                if sid not in seen:
                    out.append(sid)
                    seen.add(sid)
        return out

    def _build_sentence_window(
        self,
        *,
        all_sentences: list[Sentence],
        anchor_sent_ids: list[int],
        window_sentences: int,
    ) -> list[int]:
        if not all_sentences:
            return []
        n = len(all_sentences)
        window_sentences = max(1, window_sentences)

        anchors: list[int] = []
        seen_anchor: set[int] = set()
        for sid in anchor_sent_ids:
            sid = int(sid)
            if 0 <= sid < n and sid not in seen_anchor:
                anchors.append(sid)
                seen_anchor.add(sid)
        if not anchors:
            return list(range(min(window_sentences, n)))

        selected: set[int] = set(anchors)
        dist = 1
        while len(selected) < min(window_sentences, n) and dist < n:
            grew = False
            for sid in anchors:
                for cand in (sid - dist, sid + dist):
                    if 0 <= cand < n and cand not in selected:
                        selected.add(cand)
                        grew = True
                        if len(selected) >= min(window_sentences, n):
                            break
                if len(selected) >= min(window_sentences, n):
                    break
            if not grew:
                break
            dist += 1

        return sorted(selected)[: min(window_sentences, n)]

    async def _aaggregate_correct(
        self,
        sample: Sample,
        claim: Claim,
        *,
        prepared: PreparedContext,
        votes: list[ChunkVote],
        seed: int | None,
        trace: CaseTrace | None,
        sem: asyncio.Semaphore,
    ) -> ClaimJudgement:
        """
        Resolve entailed/contradicted instability by iteratively re-judging over a compact sentence window.

        Window construction (per user spec):
        - Evidence anchor budget ("sentence_window") = window_sentences - overlap_sentences (from the base chunking).
        - Correction window size = window_sentences (sentences), filled by adding neighbors around anchors.
        - Chunk overlap across correction rounds is fixed to 1: carry the last selected chunk vote to the next round.
        - Alternate including entailed vs contradicted chunk votes while filling the evidence anchor budget.
        - Each round's output evidence sent_ids are fed as anchors in the next round.
        """
        entailed_votes = [v for v in votes if v.status == JudgementStatus.entailed and v.evidence_spans]
        contradicted_votes = [v for v in votes if v.status == JudgementStatus.contradicted and v.evidence_spans]
        if not entailed_votes or not contradicted_votes:
            return self._reduce_votes(claim, votes)

        entailed_votes.sort(key=lambda v: v.chunk_id)
        contradicted_votes.sort(key=lambda v: v.chunk_id)

        window_sentences = max(1, int(prepared.chunking.window_sentences))
        sentence_window = max(1, int(prepared.chunking.window_sentences) - int(prepared.chunking.overlap_sentences))

        by_sent_id = {s.sent_id: s for s in prepared.sentences}
        n_total_sent = len(prepared.sentences)

        i_e = 0
        i_c = 0
        carry_vote: ChunkVote | None = None
        carry_kind: JudgementStatus | None = None
        prev_anchor_from_llm: list[int] = []

        rounds: list[AggregateRound] = []

        def _add_anchor_ids_from_vote(
            vote: ChunkVote,
            *,
            anchors: list[int],
            seen: set[int],
            budget: int,
        ) -> None:
            for span in vote.evidence_spans:
                if len(anchors) >= budget:
                    return
                sid = int(span.sent_id)
                if 0 <= sid < n_total_sent and sid not in seen:
                    anchors.append(sid)
                    seen.add(sid)

        while i_e < len(entailed_votes) or i_c < len(contradicted_votes):
            anchors: list[int] = []
            seen_anchor: set[int] = set()

            # (1) First, carry forward the previous round's LLM evidence sent_ids as anchors.
            for sid in prev_anchor_from_llm:
                if len(anchors) >= sentence_window:
                    break
                sid = int(sid)
                if 0 <= sid < n_total_sent and sid not in seen_anchor:
                    anchors.append(sid)
                    seen_anchor.add(sid)

            selected_chunk_ids: list[int] = []
            selected_votes: list[ChunkVote] = []

            carry_chunk_id = None
            if carry_vote is not None:
                carry_chunk_id = carry_vote.chunk_id
                selected_votes.append(carry_vote)
                selected_chunk_ids.append(carry_vote.chunk_id)
                _add_anchor_ids_from_vote(carry_vote, anchors=anchors, seen=seen_anchor, budget=sentence_window)

            # Determine which polarity to pick next (to preserve alternation with chunk-level overlap=1).
            if carry_kind is None:
                next_kind = JudgementStatus.entailed if i_e < len(entailed_votes) else JudgementStatus.contradicted
            else:
                next_kind = (
                    JudgementStatus.contradicted
                    if carry_kind == JudgementStatus.entailed
                    else JudgementStatus.entailed
                )

            newly_added_chunk_ids: list[int] = []
            while len(anchors) < sentence_window and (i_e < len(entailed_votes) or i_c < len(contradicted_votes)):
                if next_kind == JudgementStatus.entailed:
                    if i_e >= len(entailed_votes):
                        next_kind = JudgementStatus.contradicted
                        continue
                    cand = entailed_votes[i_e]
                    i_e += 1
                else:
                    if i_c >= len(contradicted_votes):
                        next_kind = JudgementStatus.entailed
                        continue
                    cand = contradicted_votes[i_c]
                    i_c += 1

                if carry_vote is not None and cand.chunk_id == carry_vote.chunk_id:
                    next_kind = (
                        JudgementStatus.contradicted
                        if next_kind == JudgementStatus.entailed
                        else JudgementStatus.entailed
                    )
                    continue

                before = len(anchors)
                _add_anchor_ids_from_vote(cand, anchors=anchors, seen=seen_anchor, budget=sentence_window)
                if len(anchors) == before:
                    next_kind = (
                        JudgementStatus.contradicted
                        if next_kind == JudgementStatus.entailed
                        else JudgementStatus.entailed
                    )
                    continue

                selected_votes.append(cand)
                selected_chunk_ids.append(cand.chunk_id)
                newly_added_chunk_ids.append(cand.chunk_id)

                next_kind = (
                    JudgementStatus.contradicted
                    if next_kind == JudgementStatus.entailed
                    else JudgementStatus.entailed
                )

            # If we cannot add anything new beyond carry, we cannot progress; stop to avoid loops.
            if not newly_added_chunk_ids and carry_vote is not None:
                break
            if not selected_votes:
                break

            window_sent_ids = self._build_sentence_window(
                all_sentences=prepared.sentences,
                anchor_sent_ids=anchors,
                window_sentences=window_sentences,
            )
            window_sents = [by_sent_id[sid] for sid in window_sent_ids if sid in by_sent_id]

            agg_chunk = PreparedChunk(
                chunk_id=-1000 - len(rounds),
                sentences=window_sents,
                text="\n".join(f"[{s.sent_id}] {s.text}" for s in window_sents),
                prompt_text="\n".join(s.text for s in window_sents),
            )

            vote = await self._ajudge_one_chunk(
                sample,
                claim,
                chunk=agg_chunk,
                seed=seed,
                trace=trace,
                sem=sem,
                component=f"entailment_judge_aggregate|claim:{claim.claim_id}|round:{len(rounds)}",
            )

            round_obj = AggregateRound(
                round_id=len(rounds),
                sentence_window=sentence_window,
                window_sent_ids=window_sent_ids,
                anchor_sent_ids=anchors,
                selected_chunk_ids=selected_chunk_ids,
                carry_chunk_id=carry_chunk_id,
                status=vote.status,
                evidence_spans=vote.evidence_spans,
                notes=vote.notes,
            )
            rounds.append(round_obj)
            if trace is not None:
                trace.emit(
                    "judge.aggregate_round",
                    {
                        "claim_id": claim.claim_id,
                        "round": round_obj.model_dump(),
                    },
                )

            # Feed this round's evidence sent_ids into next round's anchor selection.
            prev_anchor_from_llm = [int(s.sent_id) for s in vote.evidence_spans]

            # Chunk-level overlap=1: carry the last selected chunk vote to the next round.
            carry_vote = selected_votes[-1]
            carry_kind = carry_vote.status

        base = self._reduce_votes(claim, votes)
        if not rounds:
            return base

        final_round = rounds[-1]
        final_notes = base.notes or ""
        if final_notes and not final_notes.endswith(" "):
            final_notes += " "
        final_notes += f"Aggregate correction applied: rounds={len(rounds)}."

        updated = base.model_copy(
            update={
                "status": final_round.status,
                "evidence_spans": final_round.evidence_spans,
                "notes": final_notes.strip() if final_notes.strip() else None,
                "instability": False,
                "aggregate_used": True,
                "aggregate_rounds": rounds,
            }
        )
        if trace is not None:
            trace.emit(
                "judge.aggregate_final",
                {
                    "claim_id": claim.claim_id,
                    "final": {
                        "status": updated.status,
                        "evidence_spans": [s.model_dump() for s in updated.evidence_spans],
                        "notes": updated.notes,
                        "rounds": len(rounds),
                    },
                },
            )
        return updated

    def _reduce_votes(self, claim: Claim, votes: list[ChunkVote]) -> ClaimJudgement:
        has_contra = any(v.status == JudgementStatus.contradicted for v in votes)
        has_entail = any(v.status == JudgementStatus.entailed for v in votes)
        if has_contra:
            status = JudgementStatus.contradicted
        elif has_entail:
            status = JudgementStatus.entailed
        else:
            status = JudgementStatus.not_in_context

        instability = has_contra and has_entail

        evidence_spans: list[EvidenceSpan] = []
        notes_parts: list[str] = []
        if status == JudgementStatus.contradicted:
            for v in votes:
                if v.status == JudgementStatus.contradicted and v.evidence_spans:
                    evidence_spans = v.evidence_spans
                    break
            if not evidence_spans:
                notes_parts.append("No contradicted evidence spans captured.")
        elif status == JudgementStatus.entailed:
            for v in votes:
                if v.status == JudgementStatus.entailed and v.evidence_spans:
                    evidence_spans = v.evidence_spans
                    break
            if not evidence_spans:
                notes_parts.append("No entailed evidence spans captured.")

        if instability:
            notes_parts.append("Instability: chunk votes include both entailed and contradicted.")

        notes = " ".join(notes_parts) if notes_parts else None
        return ClaimJudgement(
            claim_id=claim.claim_id,
            status=status,
            evidence_spans=evidence_spans,
            notes=notes,
            instability=instability,
            chunk_votes=votes,
        )
