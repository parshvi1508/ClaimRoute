# data/

Pinned dataset snapshots used by ClaimRoute evaluations. Keep file names and
subdirectory names stable — pipeline configs read them by path.

| Subdir | Source | License | Used by |
|---|---|---|---|
| `ragtruth-enhance/` | Niu et al., RAGTruth-Enhance test split | MIT | `rt4chart.datasets.ragtruth.iter_ragtruth_records` |
| `ragtruth-plus-plus/` | `blue-guardrails/ragtruth-plus-plus` (HuggingFace) | MIT | `rt4chart.datasets.ragtruth_pp.iter_ragtruth_plus_plus_records` |

Files larger than 20 MB should be fetched from HuggingFace at runtime rather
than committed. The current snapshots fit the repo budget (~7 MB total).

To refresh from upstream:
- `ragtruth-enhance/`: re-download from the RAGTruth-Enhance release and copy
  `response.jsonl` and `source_info.jsonl` into this directory.
- `ragtruth-plus-plus/`: `huggingface-cli download blue-guardrails/ragtruth-plus-plus --local-dir data/ragtruth-plus-plus`.
