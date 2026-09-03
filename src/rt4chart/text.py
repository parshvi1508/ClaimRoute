from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any


@dataclass(frozen=True)
class Sentence:
    sent_id: int
    text: str
    global_start: int
    global_end: int


@lru_cache(maxsize=1)
def _get_spacy_nlp() -> Any:
    """
    Best-effort spaCy sentence tokenizer.

    Prefer `en_core_web_sm` if available; otherwise fall back to a blank English
    pipeline with `sentencizer`, which does not require downloading a model.
    """
    import spacy

    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp


def _split_with_spacy(text: str) -> list[Sentence]:
    nlp = _get_spacy_nlp()
    doc = nlp(text)
    sentences: list[Sentence] = []
    sent_id = 0

    for span in doc.sents:
        start = int(span.start_char)
        end = int(span.end_char)
        segment = text[int(span.start_char) : int(span.end_char)]
        if not segment.strip():
            continue

        left_trim = len(segment) - len(segment.lstrip())
        right_trim = len(segment.rstrip())
        start = start + left_trim
        end = int(span.start_char) + right_trim

        if start < end:
            sentences.append(
                Sentence(
                    sent_id=sent_id,
                    text=text[start:end],
                    global_start=start,
                    global_end=end,
                )
            )
            sent_id += 1
    return sentences


def split_sentences_with_offsets(text: str) -> list[Sentence]:
    """
    Split text into sentences with global offsets.

    Default strategy: spaCy sentence segmentation (SelfCheckGPT-style).
    """
    if not text:
        return []
    return _split_with_spacy(text)


def locate_substring(sentence_text: str, quote: str) -> tuple[int, int] | None:
    """Locate quote within sentence_text, returning (start, end) if found."""
    if not sentence_text or not quote:
        return None
    start = sentence_text.find(quote)
    if start != -1:
        return (start, start + len(quote))

    # Whitespace-normalized fallback
    norm_sentence = re.sub(r"\s+", " ", sentence_text).strip()
    norm_quote = re.sub(r"\s+", " ", quote).strip()
    start_norm = norm_sentence.find(norm_quote)
    if start_norm == -1:
        return None

    # Best-effort mapping back: when normalized match exists, fall back to whole sentence.
    return (0, len(sentence_text))


def _norm_for_similarity(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _match_clause_exact_in_single_sentence(
    sentence: Sentence, clause: str
) -> tuple[int, int, str] | None:
    loc = locate_substring(sentence.text, clause)
    if loc is None:
        return None
    start, end = loc
    if (start, end) == (0, len(sentence.text)) and sentence.text != clause:
        return (0, len(sentence.text), sentence.text)
    return (start, end, sentence.text[start:end])


def _match_clause_exact_in_two_sentence_window(
    s0: Sentence, s1: Sentence, clause: str
) -> list[tuple[int, int, int, str]] | None:
    sep = " "
    joined = f"{s0.text}{sep}{s1.text}"
    loc = locate_substring(joined, clause)
    if loc is None:
        return None

    start, end = loc
    spans: list[tuple[int, int, int, str]] = []

    # If locate_substring fell back to "whole joined window", keep it simple: record both full sentences.
    if (start, end) == (0, len(joined)) and joined != clause:
        spans.append((s0.sent_id, 0, len(s0.text), s0.text))
        spans.append((s1.sent_id, 0, len(s1.text), s1.text))
        return spans

    split_at = len(s0.text)
    s1_off = split_at + len(sep)

    # Overlap with s0 part [0, split_at)
    s0_start = max(0, start)
    s0_end = min(split_at, end)
    if s0_end > s0_start:
        spans.append((s0.sent_id, s0_start, s0_end, s0.text[s0_start:s0_end]))

    # Overlap with s1 part [s1_off, ...)
    s1_start_joined = max(s1_off, start)
    s1_end_joined = end
    if s1_end_joined > s1_start_joined:
        s1_start = s1_start_joined - s1_off
        s1_end = s1_end_joined - s1_off
        s1_start = max(0, min(len(s1.text), s1_start))
        s1_end = max(0, min(len(s1.text), s1_end))
        if s1_end > s1_start:
            spans.append((s1.sent_id, s1_start, s1_end, s1.text[s1_start:s1_end]))

    return spans or None


def match_evidence_clauses_to_sentence_spans(
    sentences: list[Sentence],
    evidence_clauses: list[str],
    *,
    sim_threshold: float = 0.75,
) -> list[tuple[int, int, int, str]]:
    """
    Match model-provided evidence clauses back to sentence spans.

    Strategy:
    1) Exact match within a single sentence.
    2) Exact match within a 2-sentence window (supports clauses spanning a boundary).
    3) Similarity fallback to the best single sentence / 2-sentence window.
    """
    if not sentences or not evidence_clauses:
        return []

    out: list[tuple[int, int, int, str]] = []
    seen: set[tuple[int, int, int]] = set()

    for clause in evidence_clauses:
        clause = clause.strip()
        if not clause:
            continue

        # 1) Exact: single sentence
        for s in sentences:
            hit = _match_clause_exact_in_single_sentence(s, clause)
            if hit is None:
                continue
            start, end, text = hit
            key = (s.sent_id, start, end)
            if key not in seen:
                out.append((s.sent_id, start, end, text))
                seen.add(key)
            break
        else:
            # 2) Exact: 2-sentence window
            matched = False
            for i in range(len(sentences) - 1):
                hits = _match_clause_exact_in_two_sentence_window(sentences[i], sentences[i + 1], clause)
                if hits is None:
                    continue
                for sid, start, end, text in hits:
                    key = (sid, start, end)
                    if key not in seen:
                        out.append((sid, start, end, text))
                        seen.add(key)
                matched = True
                break
            if matched:
                continue

            # 3) Similarity fallback: choose the best sentence or sentence pair.
            clause_norm = _norm_for_similarity(clause)
            best_score = 0.0
            best_kind: tuple[str, int] | None = None

            for i, s in enumerate(sentences):
                score = _similarity(clause_norm, _norm_for_similarity(s.text))
                if score > best_score:
                    best_score = score
                    best_kind = ("single", i)

            for i in range(len(sentences) - 1):
                joined = f"{sentences[i].text} {sentences[i+1].text}"
                score = _similarity(clause_norm, _norm_for_similarity(joined))
                if score > best_score:
                    best_score = score
                    best_kind = ("pair", i)

            if best_kind is None or best_score < sim_threshold:
                continue

            kind, idx = best_kind
            if kind == "single":
                s = sentences[idx]
                key = (s.sent_id, 0, len(s.text))
                if key not in seen:
                    out.append((s.sent_id, 0, len(s.text), s.text))
                    seen.add(key)
            else:
                s0, s1 = sentences[idx], sentences[idx + 1]
                key0 = (s0.sent_id, 0, len(s0.text))
                if key0 not in seen:
                    out.append((s0.sent_id, 0, len(s0.text), s0.text))
                    seen.add(key0)
                key1 = (s1.sent_id, 0, len(s1.text))
                if key1 not in seen:
                    out.append((s1.sent_id, 0, len(s1.text), s1.text))
                    seen.add(key1)

    return out
