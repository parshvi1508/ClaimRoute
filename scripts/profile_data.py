"""
Profile RAGTruth-Enhance dataset + any pipeline run outputs under outputs/.
Dumps web/data/profile.json for the dashboard to consume.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rt4chart.datasets.ragtruth import iter_ragtruth_records


def _hist(values: list[float], bins: int = 30) -> dict:
    if not values:
        return {"bin_edges": [], "counts": []}
    lo, hi = min(values), max(values)
    if lo == hi:
        return {"bin_edges": [lo, hi], "counts": [len(values)]}
    step = (hi - lo) / bins
    edges = [lo + i * step for i in range(bins + 1)]
    counts = [0] * bins
    for v in values:
        idx = min(int((v - lo) / step), bins - 1)
        counts[idx] += 1
    return {"bin_edges": edges, "counts": counts}


def profile_dataset() -> dict:
    print("[1] Scanning RAGTruth-Enhance...")
    records = list(iter_ragtruth_records(
        response_jsonl=ROOT / "RAGTruth-Enhance" / "dataset" / "response.jsonl",
        source_info_jsonl=ROOT / "RAGTruth-Enhance" / "dataset" / "source_info.jsonl",
        split="all",
    ))
    print(f"    {len(records)} records loaded")

    by_split = Counter()
    by_task = Counter()
    by_model = Counter()
    gold_counts = Counter()
    task_gold = {}  # task -> (n_total, n_hallucinated)
    model_gold = {}
    answer_lens = []
    context_lens = []
    label_counts = Counter()
    per_sample = []

    for rec in records:
        s = rec.sample
        split = getattr(s, "split", None) or "test"
        task = s.task_type.value
        model = getattr(s, "model", None) or "unknown"

        by_split[split] += 1
        by_task[task] += 1
        by_model[model] += 1
        gold_counts["hallucinated" if rec.gold_has_any else "clean"] += 1
        task_gold.setdefault(task, [0, 0])
        task_gold[task][0] += 1
        if rec.gold_has_any:
            task_gold[task][1] += 1
        model_gold.setdefault(model, [0, 0])
        model_gold[model][0] += 1
        if rec.gold_has_any:
            model_gold[model][1] += 1

        answer_lens.append(len(s.answer or ""))
        context_lens.append(len(s.context or ""))

        for lbl in (rec.raw_labels or []):
            if isinstance(lbl, dict):
                label_type = lbl.get("label_type") or lbl.get("type") or "unknown"
                label_counts[str(label_type)] += 1

        per_sample.append({
            "id": s.sample_id,
            "task": task,
            "model": model,
            "answer_len": len(s.answer or ""),
            "context_len": len(s.context or ""),
            "gold_hallucinated": rec.gold_has_any,
            "n_gold_labels": len(rec.raw_labels or []),
        })

    return {
        "n_records": len(records),
        "by_split": dict(by_split),
        "by_task": dict(by_task),
        "by_model": dict(by_model),
        "gold_counts": dict(gold_counts),
        "hallucination_rate": round(
            gold_counts["hallucinated"] / max(len(records), 1), 4),
        "task_gold": {k: {"total": v[0], "hallucinated": v[1],
                          "rate": round(v[1] / v[0], 3)} for k, v in task_gold.items()},
        "model_gold": {k: {"total": v[0], "hallucinated": v[1],
                           "rate": round(v[1] / v[0], 3)} for k, v in model_gold.items()},
        "label_type_counts": dict(label_counts.most_common()),
        "answer_len_stats": {
            "min": min(answer_lens), "max": max(answer_lens),
            "mean": round(statistics.mean(answer_lens), 1),
            "median": statistics.median(answer_lens),
            "hist": _hist(answer_lens, 30),
        },
        "context_len_stats": {
            "min": min(context_lens), "max": max(context_lens),
            "mean": round(statistics.mean(context_lens), 1),
            "median": statistics.median(context_lens),
            "hist": _hist(context_lens, 30),
        },
        "sample_table": per_sample[:200],
    }


def profile_runs() -> dict:
    runs = {}
    for run_dir in sorted((ROOT / "outputs").glob("*/")):
        results_path = run_dir / "run_results.jsonl"
        if not results_path.exists():
            continue
        print(f"[2] Profiling run: {run_dir.name}")
        rows = [json.loads(l) for l in results_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            continue
        type_counts = Counter()
        verifier_counts = Counter()
        status_counts = Counter()
        per_type_status = {}  # type -> Counter(status)
        per_type_conf = {}    # type -> list[float]
        latencies = []
        tp = fp = fn = tn = 0
        for r in rows:
            latencies.append(r["elapsed_sec"])
            if r["predicted_hallucinated"] and r["gold_hallucinated"]: tp += 1
            elif r["predicted_hallucinated"]: fp += 1
            elif r["gold_hallucinated"]: fn += 1
            else: tn += 1
            for c in r["claims"]:
                type_counts[c["type"]] += 1
                verifier_counts[c["verifier"]] += 1
                status_counts[c["status"]] += 1
                per_type_status.setdefault(c["type"], Counter())[c["status"]] += 1
                per_type_conf.setdefault(c["type"], []).append(c["confidence"])

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        runs[run_dir.name] = {
            "n_samples": len(rows),
            "type_counts": dict(type_counts),
            "verifier_counts": dict(verifier_counts),
            "status_counts": dict(status_counts),
            "per_type_status": {k: dict(v) for k, v in per_type_status.items()},
            "per_type_confidence": {
                k: {"mean": round(statistics.mean(v), 3),
                    "n": len(v),
                    "hist": _hist(v, 20)}
                for k, v in per_type_conf.items()
            },
            "latency": {
                "mean": round(statistics.mean(latencies), 2),
                "min": min(latencies),
                "max": max(latencies),
                "total": round(sum(latencies), 1),
            },
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                          "precision": round(prec, 3),
                          "recall": round(rec, 3),
                          "f1": round(f1, 3),
                          "accuracy": round((tp + tn) / max(len(rows), 1), 3)},
            "sample_results": rows[:50],
        }
    return runs


def load_kaggle_summary() -> dict | None:
    """Pick up Kaggle A-vs-B summary if present."""
    candidates = [
        ROOT / "outputs" / "kaggle_full" / "results" / "summary.json",
        ROOT / "outputs" / "kaggle_full" / "summary.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return None


def main() -> None:
    out_dir = ROOT / "web" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = {
        "dataset": profile_dataset(),
        "runs": profile_runs(),
        "kaggle": load_kaggle_summary(),
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
    }
    out = out_dir / "profile.json"
    out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[3] Wrote {out} ({out.stat().st_size // 1024} KB)")
    if profile["kaggle"]:
        print("    kaggle summary loaded: A_f1=", profile["kaggle"]["A_routed"]["confusion"]["f1"],
              "B_f1=", profile["kaggle"]["B_nli_only"]["confusion"]["f1"])


if __name__ == "__main__":
    main()
