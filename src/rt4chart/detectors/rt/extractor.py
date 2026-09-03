from __future__ import annotations

import re
from typing import Any

from rt4chart.dto import Claim, Sample
from rt4chart.llm.openai_client import AsyncOpenAIJsonClient
from rt4chart.text import split_sentences_with_offsets
from rt4chart.trace import CaseTrace


_LEADING_BOILERPLATE_RE = re.compile(
    r"^\s*(?:"
    r"based on (?:the )?(?:provided|given) passages[:,]?\s*"
    r"|based on (?:the )?(?:provided|given) context[:,]?\s*"
    r"|according to (?:the )?(?:provided|given) passages[:,]?\s*"
    r"|according to (?:the )?(?:provided|given) context[:,]?\s*"
    r"|in (?:conclusion|summary)[:,]?\s*"
    r"|to summarize[:,]?\s*"
    r"|overall[:,]?\s*"
    r"|therefore[:,]?\s*"
    r")",
    flags=re.IGNORECASE,
)

_DISCLAIMER_RE = re.compile(
    r"(?:"
    r"\b(i am unable to|i'm unable to|unable to)\b"
    r"|\b(i cannot|i can't|cannot|can't)\b.*\b(answer|provide|determine|say)\b"
    r"|\b(not possible to|cannot be determined|can't be determined)\b"
    r"|\b(without (?:additional|further|more) information)\b"
    r"|\b(insufficient|not enough|lack of)\b.*\b(information|details|evidence|context)\b"
    r"|\b(no (?:relevant|sufficient) (?:information|details|evidence))\b"
    r")",
    flags=re.IGNORECASE,
)


def _normalize_claim_text(text: str) -> str:
    text = text.strip()
    text = _LEADING_BOILERPLATE_RE.sub("", text).strip()
    return " ".join(text.split())


def _is_disclaimer_claim(text: str) -> bool:
    # Drop only *self* disclaimer claims ("unable to answer", "insufficient information", etc.).
    # Keep objective, verifiable statements about context like:
    # - "Passage 3 does not provide instructions for ..."
    return bool(_DISCLAIMER_RE.search(text))


def _split_answer_to_focus_units(answer: str) -> list[str]:
    """
    Split an answer into focus units for claim extraction.

    Rules:
    - Newlines are hard boundaries (good for lists/bullets).
    - Within each line, split into sentences.
    """
    if not answer:
        return []
    units: list[str] = []
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue
        sentences = split_sentences_with_offsets(line)
        if not sentences:
            units.append(line)
            continue
        for s in sentences:
            text = s.text.strip()
            if text:
                units.append(text)
    return units


class ClaimExtractor:
    def __init__(self, llm: AsyncOpenAIJsonClient, *, extract_mode: str = "focus"):
        self._llm = llm
        if extract_mode not in {"focus", "once"}:
            raise ValueError("extract_mode must be 'focus' or 'once'")
        self._extract_mode = extract_mode

    async def aextract(
        self,
        sample: Sample,
        *,
        seed: int | None = None,
        trace: CaseTrace | None = None,
    ) -> list[Claim]:
        system_prompt = (
            "You extract minimal atomic claims from an answer. "
            "Do NOT add new facts; only rewrite/split content present in the answer. "
            "Each claim must be self-contained and preserve all necessary qualifiers/constraints. "
            "The user prompt provides XML sections such as <full_answer> and <focus>. "
            "Return JSON only."
        )
        schema_hint = 'Object with key "claims": array of objects {id:str, text:str, type:str}.'

        if self._extract_mode == "once":
            focus_units = [sample.answer] if sample.answer else []
        else:
            focus_units = _split_answer_to_focus_units(sample.answer)
            if not focus_units:
                focus_units = [sample.answer] if sample.answer else []

        all_claims: list[Claim] = []
        dropped_disclaimers: list[dict[str, str]] = []
        focus_stats: list[dict[str, Any]] = []

        for focus_id, focus in enumerate(focus_units, start=1):
            user_prompt = (
                "<full_answer>\n"
                f"{sample.answer}\n"
                "</full_answer>\n\n"
                "<question>\n"
                f"{sample.question}\n"
                "</question>\n\n"
                "<focus>\n"
                f"{focus}\n"
                "</focus>\n\n"
                "<return_format>\n"
                '{"claims":[{"id":"c1","text":"...","type":"factual|numeric|temporal|comparison|entity|other"}]}\n'
                "</return_format>\n\n"
                "<instructions>\n"
                "Extract minimal atomic claims from the FOCUS only. The FULL answer is background only for coreference.\n"
                "Do NOT add new facts. Only rewrite/split content present in the FOCUS.\n"
                "Each claim must be self-contained and preserve qualifiers/constraints (time/location/negation/quantities).\n"
                "If the FOCUS includes explicit passage citations (e.g., '(Passage 2)'), preserve them verbatim.\n"
                "Do NOT output disclaimer/meta claims (e.g., 'I cannot answer', 'insufficient information').\n"
                "Return JSON only exactly matching <return_format>.\n"
                "</instructions>"
            )

            try:
                parsed: dict[str, Any] = await self._llm.acomplete_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    json_schema_hint=schema_hint,
                    seed=seed,
                    trace=trace,
                    component="claim_extractor_focus",
                )
                raw_claims = parsed.get("claims", [])
                extracted_this_focus: list[Claim] = []
                for i, rc in enumerate(raw_claims, start=1):
                    if not isinstance(rc, dict):
                        continue
                    text = _normalize_claim_text(str(rc.get("text", "")))
                    if not text:
                        continue
                    if _is_disclaimer_claim(text):
                        dropped_disclaimers.append({"id": str(rc.get("id") or f"f{focus_id}_c{i}"), "text": text})
                        continue
                    claim_type = str(rc.get("type") or "other")
                    extracted_this_focus.append(Claim(claim_id="tmp", text=text, claim_type=claim_type))
                all_claims.extend(extracted_this_focus)
                focus_stats.append({"focus_id": focus_id, "n_claims": len(extracted_this_focus)})
            except Exception:  # noqa: BLE001 - per-focus fallback is required
                # Fallback: use the focus unit itself as a single claim.
                text = _normalize_claim_text(focus)
                if text and not _is_disclaimer_claim(text):
                    all_claims.append(Claim(claim_id="tmp", text=text, claim_type="focus_fallback_sentence"))
                    focus_stats.append({"focus_id": focus_id, "n_claims": 1, "fallback": True})
                else:
                    focus_stats.append({"focus_id": focus_id, "n_claims": 0, "fallback": True})

        # Normalize, de-duplicate, and re-number.
        deduped: list[Claim] = []
        seen: set[str] = set()
        for c in all_claims:
            text = _normalize_claim_text(c.text)
            if not text:
                continue
            if _is_disclaimer_claim(text):
                dropped_disclaimers.append({"id": c.claim_id, "text": text})
                continue
            if text in seen:
                continue
            seen.add(text)
            deduped.append(Claim(claim_id="tmp", text=text, claim_type=c.claim_type))

        claims_out = [
            Claim(claim_id=f"c{i}", text=c.text, claim_type=c.claim_type) for i, c in enumerate(deduped, start=1)
        ]

        if trace is not None:
            trace.emit(
                "claims.focus_stats",
                {
                    "extract_mode": self._extract_mode,
                    "n_focus_units": len(focus_units),
                    "focus_stats": focus_stats[:200],
                },
            )
            trace.emit(
                "claims.extracted",
                {"n_claims": len(claims_out), "claims": [c.model_dump() for c in claims_out]},
            )
            if dropped_disclaimers:
                trace.emit(
                    "claims.dropped_disclaimers",
                    {"n_dropped": len(dropped_disclaimers), "dropped": dropped_disclaimers[:200]},
                )

        # If the focus-based method produced nothing, fall back to sentence-splitting the full answer.
        if claims_out:
            return claims_out

        sentences = split_sentences_with_offsets(sample.answer)
        fallback_claims: list[Claim] = []
        for s in sentences:
            text = _normalize_claim_text(s.text)
            if not text:
                continue
            if _is_disclaimer_claim(text):
                continue
            fallback_claims.append(
                Claim(
                    claim_id=f"c{len(fallback_claims) + 1}",
                    text=text,
                    claim_type="fallback_sentence",
                )
            )
        if trace is not None:
            trace.emit(
                "claims.extracted_fallback",
                {"n_claims": len(fallback_claims), "claims": [c.model_dump() for c in fallback_claims]},
            )
        return fallback_claims
