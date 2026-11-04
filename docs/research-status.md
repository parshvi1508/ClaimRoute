# ClaimRoute — Research Status Diagrams

**Date**: 2026-11-04. **Branch**: `ftp @ 4bcacba`.

All diagrams here are Mermaid; render in GitHub preview, VS Code,
Obsidian, or any paper-writing tool that supports Mermaid.

## 1. Map from review-paper findings to system components

```mermaid
flowchart LR
    subgraph REVIEW["Review Paper — three cross-pipeline findings"]
        F1["F1: Regime Transfer Gap<br/>16 of 30 papers validate on R2<br/>deploy on R3 without re-validation"]
        F2["F2: Granularity Wall<br/>20 to 21 pp gap between<br/>response-level and span-level"]
        F3["F3: Typing Gap<br/>38 to 43 pp inter-type spread<br/>zero general-domain type-routing"]
        P1["Open Problem P1<br/>R2 to R3 validation protocol"]
        P2["Open Problem P2<br/>granularity-aware reporting"]
        P3["Open Problem P3<br/>type-aware verification"]
        F1 --> P1
        F2 --> P2
        F3 --> P3
    end
    subgraph SYSTEM["ClaimRoute System Components"]
        L1S["L1 Type-Routed Verification<br/>pipeline.build_default_router"]
        L4S["L4 Auditable RoutingDecision<br/>types.RoutingDecision"]
        CMP["ComparativeVerifier 3-mode<br/>verify/comparative.py"]
        AUDIT["routing_audit.csv"]
    end
    P3 ==> L1S
    P3 ==> L4S
    P2 ==> AUDIT
    P1 -.->|needs cross-corpus run| L1S
    L4S ==> AUDIT
    L1S --> CMP
```

## 2. What is done vs blocked vs pending (as of 2026-11-04)

```mermaid
flowchart TB
    subgraph DONE["DONE — defensible today"]
        D1["Review paper draft<br/>30 papers + 3 findings"]
        D2["System architecture code-complete<br/>L1 L2 scaffold L3 L4"]
        D3["ComparativeVerifier 3-mode design"]
        D4["Leakage finding: RAGTruth++ ⊂ RAGTruth-Enhance<br/>402 of 816 byte-exact"]
        D5["PR #5 open on GitHub<br/>Parshvi author, Claude Opus 4.7 co-author"]
        D6["Repo cleaned: single data tree<br/>5.5 MB duplicate removed"]
    end
    subgraph RUNNING["RUNNING NOW"]
        R1["Kaggle kernel v7<br/>claimroute-gate-1-ablation-comparative-modes<br/>200-sample RAGTruth-Enhance slice"]
    end
    subgraph PENDING["PENDING — awaits output of R1 or user action"]
        P1X["Comparative-mode A/B/C ablation<br/>plain vs regex vs LLM negation"]
        P2X["Per-claim gold labels<br/>200 claims, LLM-as-judge + spot-check"]
        P3X["L2 learned router training"]
        P4X["FinQA loader + sample-level eval"]
        P5X["TriviaQA or FELM loader<br/>R2 cross-corpus"]
        P6X["Review paper figure files + BibTeX polish"]
        P7X["System paper writeup"]
    end
    R1 -->|on success| P1X
    P1X --> P2X
    P2X --> P3X
    P2X --> P4X
    P4X --> P5X
    P3X --> P7X
    P5X --> P7X
    P6X --> REV["Review paper submission"]
    P7X --> SYS["System paper submission"]
```

## 3. Timeline to submission

```mermaid
gantt
    title ClaimRoute delivery trajectory from 2026-11-04
    dateFormat YYYY-MM-DD
    axisFormat %b %d

    section Operational
    First 200-sample Kaggle run       :active, run1, 2026-11-04, 1d
    Comparative-mode ablation x3      :run2, after run1, 3d

    section Per-claim gold
    Judge design + spot-check protocol :gold1, after run2, 5d
    200-claim gold annotation          :gold2, after gold1, 10d

    section Datasets
    FinQA loader + eval                :finqa, after gold2, 5d
    TriviaQA or FELM loader + eval     :trivia, after finqa, 5d

    section Architecture
    L2 learned router training         :l2, after gold2, 7d

    section Review paper
    Figures + BibTeX polish            :revp, 2026-11-04, 10d
    Review paper submission            :milestone, revm, after revp, 0d

    section System paper
    Writeup + ablation tables          :sysp, after l2, 21d
    System paper submission            :milestone, sysm, after sysp, 0d
```

## 4. Venue reachability

```mermaid
flowchart LR
    subgraph REV["Review paper — ready or near-ready"]
        W1["Workshop"] --- OK1[("Submittable NOW")]
        F1["Findings of ACL"] --- OK2[("2-3 weeks of polish")]
        CSUR["ACM Comp. Surveys"] --- OK3[("3-4 weeks + full BibTeX")]
    end
    subgraph SYS["System paper — milestone-gated"]
        W2["Workshop<br/>CoNLL / ACL workshop"] --- G1[("after Milestone 1-2<br/>≈ 1 month")]
        F2["Findings of ACL/EMNLP"] --- G2[("after Milestone 1-5<br/>≈ 3 months")]
        MAIN["ACL/EMNLP main"] --- G3[("after Milestone 1-5<br/>+ real 2-corpus story<br/>≈ 4 months")]
        TACL["TACL / CL<br/>Q1 journal"] --- G4[("after L2 trained<br/>+ 2 corpora<br/>+ attribution analysis<br/>≈ 5-6 months")]
    end
```

## 5. Risk register

```mermaid
flowchart TB
    subgraph R["Risks that can block the trajectory"]
        RK1["Kaggle secret binding issue<br/>IMPACT: blocks all production runs<br/>MITIGATION: monkey-patch in v7<br/>STATUS: partially mitigated"]
        RK2["Per-claim gold requires human time<br/>IMPACT: F2 and F3 numbers unreachable<br/>MITIGATION: LLM-as-judge + spot-check<br/>STATUS: design pending"]
        RK3["Groq free-tier rate limits<br/>IMPACT: full 2675-sample run may stall<br/>MITIGATION: multi-provider mode + resume<br/>STATUS: multi-provider live in code"]
        RK4["No independent R2 corpus available<br/>IMPACT: F1 regime-transfer story weak<br/>MITIGATION: TriviaQA or FELM ingestion<br/>STATUS: not started"]
        RK5["Extractor instability per gate1-progress F2<br/>IMPACT: L1 distribution unstable<br/>MITIGATION: pin qwen3-32b + measure<br/>STATUS: pinned, awaits measurement"]
    end
```

## 6. Communication chain — who has what artefact

```mermaid
flowchart LR
    REPO["GitHub repo<br/>parshvi1508/ClaimRoute"] --> PR["PR #5 open"]
    REPO --> DOCS["docs/<br/>progress + architecture + status"]
    KAGGLE["Kaggle<br/>claimroute-gate-1-ablation<br/>kernel v7 RUNNING"] --> AUDIT_C["routing_audit.csv<br/>pending"]
    SUPER["Supervisor Sapna Jain"] -.->|will receive| MEMO["supervisor_progress_memo.md<br/>hand-off ready"]
    SUPER -.->|will receive| REVIEW_D["Review paper draft"]
    PR --> SUPER
    DOCS --> SUPER
    AUDIT_C -.->|on completion| SUPER
    MEMO --> SUPER
    REVIEW_D --> SUPER
```
