# ClaimRoute — Architecture & Pipeline Diagrams

Diagrams reflect code on branch `ftp` at commit `4bcacba` (2026-11-04). Each
diagram is a Mermaid source block, which renders inline on GitHub, GitLab,
VS Code with Mermaid preview, Obsidian, and most paper-writing tools.

## 1. System architecture — the four layers

```mermaid
flowchart TB
    SAMPLE["Sample: question, context, answer"]
    EXTRACT["RT4CHART extractor<br/>qwen3-32b"]
    SAMPLE --> EXTRACT
    EXTRACT --> CLAIMS["N typed claims"]

    subgraph L1["L1: Type-Routed Verification"]
        direction TB
        ROUTE{"Rule-based classifier<br/>then extractor label"}
        NLI["NLI<br/>DeBERTa-v3-large-mnli"]
        NUM["Numerical<br/>regex plus arithmetic"]
        TEMP["Temporal<br/>dateutil"]
        COMP["Comparative<br/>plain_nli / regex / llm"]
        FALLBACK["LLM Fallback<br/>llama-3.3-70b"]
        ROUTE -->|factual or entity| NLI
        ROUTE -->|numeric| NUM
        ROUTE -->|temporal| TEMP
        ROUTE -->|comparison| COMP
        ROUTE -->|other or unsupported| FALLBACK
    end
    CLAIMS --> ROUTE
    NLI --> VR["VerificationResult"]
    NUM --> VR
    TEMP --> VR
    COMP --> VR
    FALLBACK --> VR

    subgraph L2["L2: Confidence-Gated Router (scaffold)"]
        GATE["classifier_confidence threshold"]
        DUAL["Run specialist plus NLI, combine"]
        GATE -->|low confidence| DUAL
    end
    ROUTE -.->|dual_verified flag| GATE

    subgraph L3["L3: Calibration + Aggregation"]
        PLATT["Per-type Platt calibrator"]
        NOISYOR["Noisy-OR sample P hallucinated"]
        PLATT --> NOISYOR
    end
    VR --> PLATT
    NOISYOR --> OUT["PipelineSummary.p_hallucinated_noisy_or"]

    subgraph L4["L4: Auditable RoutingDecision (per claim)"]
        REC["predicted_type<br/>classifier_source<br/>classifier_confidence<br/>verifier_chosen<br/>verifier_mode<br/>fallback_triggered<br/>dual_verified<br/>reason"]
    end
    VR -.->|writes| REC
    REC --> AUDIT["routing_audit.csv"]
```

## 2. Routing decision at a single claim

```mermaid
flowchart TB
    IN["Claim text + chunks"]
    RULE{"Deterministic rule hit?"}
    IN --> RULE
    RULE -->|yes| TYPE_RULE["type ← rule hit<br/>classifier_source = rule<br/>classifier_confidence = 1.0"]
    RULE -->|no| EXT_LBL["type ← extractor label<br/>classifier_source = extractor_llm<br/>classifier_confidence = 0.75"]
    TYPE_RULE --> V["Call verifier for type"]
    EXT_LBL --> V
    V --> OUT["VerificationResult + RoutingDecision"]
    V -.->|VerificationUnsupported| FB["Fallback = LLM"]
    FB --> OUT
```

## 3. Comparative verifier — three modes

```mermaid
flowchart LR
    C["comparison claim"]
    C --> MODE{"ComparativeVerifier.mode"}
    MODE -->|plain_nli<br/>DEFAULT| P["one NLI pass<br/>no negation"]
    MODE -->|regex_negation<br/>opt-in| R["NLI(orig)<br/>plus NLI(regex-neg)<br/>combine via rule table"]
    MODE -->|llm_negation<br/>opt-in, requires LLM| L["NLI(orig)<br/>plus NLI(LLM-neg)<br/>combine via rule table"]
    P --> OUT["verdict, confidence,<br/>verifier_mode logged"]
    R --> OUT
    L --> OUT
```

## 4. Source acquisition on Kaggle (fail-soft)

```mermaid
flowchart TB
    START["Kernel starts"] --> TRY1{"GITHUB_TOKEN<br/>reachable?"}
    TRY1 -->|yes| CLONE["git clone --depth 1 --branch ftp<br/>→ /kaggle/working/ClaimRoute"]
    TRY1 -->|ConnectionError<br/>or missing| MIRROR
    CLONE -->|fail| MIRROR["scan /kaggle/input<br/>for src/claimroute"]
    MIRROR -->|found| SYMLINK["symlink src/ → found path"]
    MIRROR -->|found src.zip| UNZIP["extract src.zip + dataset.zip"]
    UNZIP --> SYMLINK
    MIRROR -->|nothing| RAISE["RuntimeError"]
    CLONE --> MP["monkey-patch openai_client<br/>if signatures are stale"]
    SYMLINK --> MP
    MP --> OK["source ready"]
```

## 5. Data flow and the RAGTruth++ leakage warning

```mermaid
flowchart TB
    subgraph UP["Upstream sources"]
        REH["RAGTruth-Enhance<br/>Niu et al. 2024<br/>2675 responses, 450 sources"]
        RPP["RAGTruth++<br/>blue-guardrails 2024<br/>816 messages, 865 spans"]
    end
    REH --> |committed| DRE["data/ragtruth-enhance/"]
    RPP --> |committed| DPP["data/ragtruth-plus-plus/"]
    DRE -->|iter_ragtruth_records| PIPE["ClaimRoute pipeline"]
    DPP -.->|iter_ragtruth_plus_plus_records| PIPE

    REH <-.->|402 of 816 byte-exact<br/>49% overlap| RPP
    REH -.-> LEAK(("LEAKAGE"))
    RPP -.-> LEAK
    LEAK -.->|do not report as<br/>cross-corpus eval| PIPE
```

## 6. Kaggle run state across versions

```mermaid
stateDiagram-v2
    [*] --> v1
    v1 --> ERR_PATH: RuntimeError<br/>No claimroute dataset mounted
    ERR_PATH --> v2: defensive<br/>_find_data_dir()
    v2 --> ERR_TOKEN: GITHUB_TOKEN<br/>missing
    ERR_TOKEN --> v3: add fail-soft<br/>dataset mirror
    v3 --> ERR_MIRROR: old pinned<br/>dataset version
    ERR_MIRROR --> v4: upload fresh<br/>claimroutesrcgate01 v2
    v4 --> ERR_NONE: _detect_provider(None)<br/>AttributeError
    ERR_NONE --> v6: fix base_url<br/>fallback
    v6 --> ERR_STALE: dataset pinned<br/>to old code<br/>GITHUB_TOKEN<br/>ConnectionError
    ERR_STALE --> v7: add runtime<br/>monkey-patch
    v7 --> RUNNING: now
    RUNNING --> SUCCESS: TBD
    RUNNING --> ERR_NEXT: TBD
```

## 7. What routing_audit.csv will contain (per claim row)

```mermaid
classDiagram
    class AuditRow {
        +string sample_id
        +string claim_id
        +string claim_text
        +string predicted_type
        +string classifier_source   // rule | extractor_llm
        +float  classifier_confidence
        +string verifier_chosen     // nli | numerical | temporal | comparative | llm_fallback
        +string verifier_mode       // plain_nli | regex_negation | llm_negation | null
        +bool   fallback_triggered
        +bool   dual_verified
        +string reason
        +string verdict             // entailed | contradicted | not_in_context
        +float  verdict_confidence
        +float  p_hall
    }
```

Row-level attribution enables the ablation table that the review paper's
**Finding 3** names as missing from the field: per-type recall, per-mode
delta, and routing-attributable error rate are all derivable from this
CSV alone — no in-memory diagnostics required.
