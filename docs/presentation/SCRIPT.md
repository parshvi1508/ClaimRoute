# Presentation Script, 7 Minutes

Target audience: college panel, mix of ML-aware and non-ML faculty.
Goal: show the system works, show you know what you built, show you report honestly.

---

## Slide 0 (before you open your mouth, 10 seconds)

Open the live URL in the browser. Zoom in once (Ctrl +) if projector resolution is low. Have one terminal tab open with `scripts/analysis/calibration_2026_11_24.py` visible, in case someone asks to see code.

---

## 0:00 to 0:45 — Problem

> "Most Retrieval Augmented Generation systems retrieve the right documents, then generate an answer that quietly introduces facts the documents never contained. That is a hallucination. The field has a lot of detectors, but almost none of them explain why they flagged a claim or what type of claim it was. We built ClaimRoute to do both."

(scroll to **Problem** section, pause on the 3 findings cards)

> "These three patterns came out of reading 30 papers from the last three years. Regime transfer, granularity wall, typing gap. Our system addresses the third."

---

## 0:45 to 1:45 — Architecture

(scroll to **Architecture** section, Mermaid diagram visible)

> "The pipeline takes a sample, extracts individual claims from the answer, and routes each claim to a specialist verifier. Numeric claims to an arithmetic checker, temporal to a date parser, comparison to a negation-augmented NLI, factual to DeBERTa. Anything that does not fit, falls back to an LLM."

> "Layer 3 calibrates probabilities per claim type. Layer 4 logs one audit record per claim so we can explain every verdict after the fact."

---

## 1:45 to 3:00 — Live demo

(scroll to **Playground**, click the **Healthcare QA** gallery button)

> "Here is a real medical answer evaluated against its source. The pipeline split it into claims, tagged each one with a type, and routed each to the right verifier. You can see the numeric claim about dose went to the numerical specialist and was flagged contradicted, because the dose in the answer did not match the dose in the context."

(point at the sample verdict bar)

> "The sample-level probability of hallucination is 0.87, aggregated from per-claim verdicts via Noisy-OR."

(now click **Finance** gallery button)

> "Different domain, different claims, same mechanism."

---

## 3:00 to 4:30 — The honest numbers

(scroll to **Results** section)

> "We ran three variants on 1,200 RAGTruth-Enhance samples and 400 RAGTruth++ samples. A is ours, routed. B is uniform NLI on everything. C is the deterministic specialists alone with no NLI fallback."

(point at F1 bar chart)

> "On F1, A beats B by 2 points, 0.507 versus 0.485. We ran a paired McNemar test on the 1,200 samples. P value was 0.39. That is not statistically significant."

(pause)

> "So routing did not beat the baseline at this sample size. But look at this."

(scroll to **Attribution** cards: +24 / -17)

> "Routing caught 24 true hallucinations that uniform NLI missed. It also added 17 false positives on clean samples. Net +7 correct. The routing is doing something specific, it is trading precision for recall. That is the design justification for Layer 2, which is still future work."

---

## 4:30 to 5:30 — Specialists deep-dive

(scroll to **Specialists**, click Run on the **Numerical** card)

> "This runs in your browser. The context says 15,000 dollars. The claim says twelve thousand. The specialist extracts numbers from both sides, converts the spelled-out number, and compares within 1 percent. Contradicted."

(click Run on the **Temporal** card)

> "Same idea for dates. Q3 2024 in context, third quarter of 2024 in claim. Entailed."

(skip to **Comparative** card, click Run)

> "For comparisons, we run NLI twice: once on the original claim, once on its logical negation. Three modes, including an LLM-generated negation."

---

## 5:30 to 6:30 — Calibration + McNemar tool

(scroll to **Calibration** section)

> "Platt scaling on the raw Noisy-OR probabilities reduces Expected Calibration Error from 0.15 to 0.019. That is an 87 percent reduction. Before calibration, the system said it was 97 percent sure on samples where it was actually right 77 percent of the time."

(scroll to **McNemar tool**, click **Load demo**)

> "This computes paired McNemar in your browser. The demo loads the real 1,200-row pairing from our Kaggle run and reproduces the p equals 0.3916 we published. You can paste your own paired outcomes here."

---

## 6:30 to 7:00 — Close

(scroll to **Roadmap**)

> "Current state: review paper in submission, system paper awaiting per-claim gold. Next three months, train Layer 2, add a truly independent R3 corpus, submit to ACL or EMNLP findings."

> "Everything on this page is backed by the GitHub repository and the Kaggle run. Both links in the footer. Happy to go deeper on any section."

(stop talking, invite questions)

---

## Likely Q&A

**Q: Why didn't you compare against HHEM / Lynx / LettuceDetect directly?**
A: Different benchmarks, different setups. We reproduced their published numbers in the comparison table (on their own benchmarks). Direct head-to-head would need running them on RAGTruth-Enhance, which is future work.

**Q: p = 0.39 means your system did not work, right?**
A: It means at 1,200 samples the effect is under the noise floor. The attribution split (+24 / -17) shows there IS an effect, just small. A larger sample or a better-calibrated router (Layer 2) should resolve this. We did not hide the number.

**Q: Why open-weight models only?**
A: Reproducibility. Groq free tier means anyone can rerun our evaluation without a credit card. OpenAI-only pipelines cannot be reproduced by students.

**Q: What about proprietary models like GPT-4o or Claude?**
A: Not tested. Our scope was open-weight. A follow-up would run GPT-4o-as-judge against our routing + calibration layer.

**Q: How does this relate to RAGAS?**
A: RAGAS has a faithfulness metric that does what our pipeline does, without routing or per-claim XAI. We can wrap ClaimRoute as a custom RAGAS metric; code preview is in the Deploy section.

**Q: Who annotated the data?**
A: We used published datasets (RAGTruth-Enhance by Niu et al. 2024, RAGTruth++ by blue-guardrails). We did not annotate ourselves. The paper flags this as a limitation: per-claim gold is future work.

**Q: Why is routing only +2 F1?**
A: Specialists fire on about 1.5 percent of claims (comparative + temporal + numeric). The other 98.5 percent go to NLI or LLM fallback. Routing effect is proportional to its share of the input. A domain like finance with many numeric claims would show a larger routing effect.

---

## Time budget

If running long, cut:
- Specialist deep-dive (5:30 to 5:50 of the 6-minute version)
- Calibration mention (make it a sentence not a section)

If running short, add:
- Click 2 more gallery examples
- Walk through the Failure gallery

Target total: 7 minutes talk + 3 minutes Q&A.
