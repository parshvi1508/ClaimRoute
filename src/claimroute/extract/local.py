from __future__ import annotations

from rt4chart.dto import Claim, Sample
from rt4chart.text import split_sentences_with_offsets

from claimroute.classify.rules import classify_by_rules


class LocalSentenceExtractor:
    """
    No-LLM extractor: splits answer into sentences via spaCy, labels each
    with the rule-based classifier (fallback to 'factual'). Used for
    fully on-device runs when no LLM endpoint is available.
    """

    async def aextract(self, sample: Sample, **_: object) -> list[Claim]:
        sentences = split_sentences_with_offsets(sample.answer)
        claims: list[Claim] = []
        for i, s in enumerate(sentences, start=1):
            text = s.text.strip()
            if not text:
                continue
            rule_type = classify_by_rules(text)
            label = rule_type.value if rule_type is not None else "factual"
            claims.append(Claim(claim_id=f"c{i}", text=text, claim_type=label))
        return claims
