"""Calibration + per-task significance for the 2026-11-11 Kaggle run.

Fits sample-level Platt (sigmoid) on (p_hall_noisy_or, gold_hallucinated)
for every variant and corpus, computes 10-bin ECE and a reliability curve,
and runs paired McNemar exact two-sided per task (QA, Data2txt, Summary)
on A vs B and A vs C.

Writes:
  docs/results/calibration-2026-11-24.json   full numeric payload
  docs/results-2026-11-24-calibration.md     human readable summary

Stdlib only; no scipy, no sklearn. Platt uses Newton-Raphson on the
negative log-likelihood, ECE uses equal-width bins.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from math import comb, exp, log
from pathlib import Path

RESULTS_DIR = Path("/tmp/claude-0/-home-user-ClaimRoute/570077b4-ef49-571b-9dfe-fd798286b5ea/scratchpad/kaggle_v2_latest/results")
OUT_JSON = Path("/home/user/ClaimRoute/docs/results/calibration-2026-11-24.json")
OUT_MD = Path("/home/user/ClaimRoute/docs/results-2026-11-24-calibration.md")


def load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1 / (1 + ez)
    ez = math.exp(z)
    return ez / (1 + ez)


def platt_fit(probs: list[float], labels: list[int], max_iter: int = 200, tol: float = 1e-6) -> tuple[float, float]:
    """Fit Platt scaling y = sigmoid(a*p + b). Newton-Raphson on NLL."""
    a, b = 1.0, 0.0
    n = len(probs)
    if n == 0:
        return a, b
    for _ in range(max_iter):
        ga = gb = haa = hab = hbb = 0.0
        for p, y in zip(probs, labels):
            z = a * p + b
            s = sigmoid(z)
            diff = s - y
            ga += diff * p
            gb += diff
            w = s * (1 - s)
            haa += w * p * p
            hab += w * p
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (-hab * ga + haa * gb) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < tol:
            break
    return a, b


def platt_apply(prob: float, a: float, b: float) -> float:
    return sigmoid(a * prob + b)


def ece_and_reliability(probs: list[float], labels: list[int], n_bins: int = 10) -> tuple[float, list[dict]]:
    """Expected Calibration Error with equal-width bins."""
    bins = [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "count": 0, "sum_prob": 0.0, "sum_label": 0} for i in range(n_bins)]
    for p, y in zip(probs, labels):
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx]["count"] += 1
        bins[idx]["sum_prob"] += p
        bins[idx]["sum_label"] += y
    n = len(probs)
    ece = 0.0
    curve = []
    for b in bins:
        c = b["count"]
        if c == 0:
            curve.append({"bin_mid": (b["lo"] + b["hi"]) / 2, "mean_prob": None, "mean_label": None, "count": 0})
            continue
        mean_p = b["sum_prob"] / c
        mean_y = b["sum_label"] / c
        ece += (c / n) * abs(mean_p - mean_y)
        curve.append({"bin_mid": round((b["lo"] + b["hi"]) / 2, 2),
                      "mean_prob": round(mean_p, 4), "mean_label": round(mean_y, 4),
                      "count": c})
    return round(ece, 4), curve


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired(a_rows: dict, b_rows: dict) -> dict:
    shared = set(a_rows) & set(b_rows)
    bw = wb = 0
    for sid in shared:
        a, b_ = a_rows[sid], b_rows[sid]
        if a["gold_hallucinated"] != b_["gold_hallucinated"]:
            continue
        g = a["gold_hallucinated"]
        a_ok = (a["predicted_hallucinated"] == g)
        b_ok = (b_["predicted_hallucinated"] == g)
        if a_ok and not b_ok:
            bw += 1
        elif b_ok and not a_ok:
            wb += 1
    return {"A_right_B_wrong": bw, "A_wrong_B_right": wb, "net": bw - wb, "mcnemar_p": round(mcnemar_exact(bw, wb), 6)}


def run_corpus(name: str, a_path: Path, b_path: Path, c_path: Path) -> dict:
    a_list = load_rows(a_path)
    b_list = load_rows(b_path)
    c_list = load_rows(c_path)
    a = {r["sample_id"]: r for r in a_list}
    b = {r["sample_id"]: r for r in b_list}
    c = {r["sample_id"]: r for r in c_list}

    out = {"corpus": name, "n": len(a_list), "variants": {}}

    for label, rows in [("A_routed", a_list), ("B_nli_only", b_list), ("C_det_only", c_list)]:
        probs = [r.get("p_hall_noisy_or") or 0.0 for r in rows]
        labels = [int(r["gold_hallucinated"]) for r in rows]
        a_p, b_p = platt_fit(probs, labels)
        probs_cal = [platt_apply(p, a_p, b_p) for p in probs]
        ece_raw, rel_raw = ece_and_reliability(probs, labels)
        ece_cal, rel_cal = ece_and_reliability(probs_cal, labels)
        out["variants"][label] = {
            "n_samples": len(rows),
            "platt_a": round(a_p, 4),
            "platt_b": round(b_p, 4),
            "ece_raw": ece_raw,
            "ece_calibrated": ece_cal,
            "ece_reduction_pct": round(100 * (ece_raw - ece_cal) / max(ece_raw, 1e-6), 1),
            "reliability_raw": rel_raw,
            "reliability_calibrated": rel_cal,
        }

    # Per-task McNemar on A vs B and A vs C
    tasks = set()
    for r in a_list:
        tasks.add(r.get("task_type") or "unknown")
    per_task = {}
    for t in sorted(tasks):
        a_sub = {k: v for k, v in a.items() if v.get("task_type") == t}
        b_sub = {k: v for k, v in b.items() if v.get("task_type") == t}
        c_sub = {k: v for k, v in c.items() if v.get("task_type") == t}
        per_task[t] = {
            "n": len(a_sub),
            "A_vs_B": paired(a_sub, b_sub),
            "A_vs_C": paired(a_sub, c_sub),
        }
    out["per_task"] = per_task

    # Overall McNemar
    out["overall_A_vs_B"] = paired(a, b)
    out["overall_A_vs_C"] = paired(a, c)
    return out


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": "2026-11-24",
        "source_run": "jainp1508/claimroute-full-eval-v2",
        "source_run_date": "2026-11-11",
        "corpora": {},
    }

    for corpus, prefix in [("RAGTruth-Enhance", "enhance"), ("RAGTruth++", "pp")]:
        report["corpora"][prefix] = run_corpus(
            corpus,
            RESULTS_DIR / f"{prefix}_A.jsonl",
            RESULTS_DIR / f"{prefix}_B.jsonl",
            RESULTS_DIR / f"{prefix}_C.jsonl",
        )

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_JSON}")

    # Human-readable md
    lines = [
        "# Calibration + per-task significance, 2026-11-24",
        "",
        "Source: Kaggle kernel `jainp1508/claimroute-full-eval-v2`, run 2026-11-11.",
        "Method: sample-level Platt scaling on `p_hall_noisy_or` to `gold_hallucinated`,",
        "Newton-Raphson on negative log-likelihood. 10-bin equal-width ECE.",
        "Paired McNemar exact two-sided per task.",
        "",
        "## 1. Expected Calibration Error",
        "",
        "| Corpus | Variant | n | ECE raw | ECE after Platt | Reduction |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for corpus, data in report["corpora"].items():
        for variant, v in data["variants"].items():
            lines.append(
                f"| {data['corpus']} | {variant} | {v['n_samples']} | {v['ece_raw']:.4f} | "
                f"{v['ece_calibrated']:.4f} | {v['ece_reduction_pct']:.1f}% |"
            )
    lines.append("")
    lines.append("## 2. Per-task McNemar on RAGTruth-Enhance")
    lines.append("")
    lines.append("| Task | n | A vs B (p) | A right / B wrong / net | A vs C (p) | A right / C wrong / net |")
    lines.append("|---|---:|---:|---|---:|---|")
    for t, d in report["corpora"]["enhance"]["per_task"].items():
        ab = d["A_vs_B"]; ac = d["A_vs_C"]
        lines.append(
            f"| {t} | {d['n']} | {ab['mcnemar_p']:.4f} | "
            f"{ab['A_right_B_wrong']}/{ab['A_wrong_B_right']}/{ab['net']:+d} | "
            f"{ac['mcnemar_p']:.4g} | "
            f"{ac['A_right_B_wrong']}/{ac['A_wrong_B_right']}/{ac['net']:+d} |"
        )
    lines.append("")
    lines.append("## 3. Per-task McNemar on RAGTruth++")
    lines.append("")
    lines.append("| Task | n | A vs B (p) | A vs C (p) |")
    lines.append("|---|---:|---:|---:|")
    for t, d in report["corpora"]["pp"]["per_task"].items():
        lines.append(
            f"| {t} | {d['n']} | {d['A_vs_B']['mcnemar_p']:.4f} | {d['A_vs_C']['mcnemar_p']:.4g} |"
        )
    lines.append("")
    lines.append("## 4. What changed with calibration")
    lines.append("")
    lines.append("Platt scaling adjusts the logit, not the ranking. F1 and AUPRC do not change.")
    lines.append("ECE reduction shows how badly the raw Noisy-OR probabilities were under- or")
    lines.append("over-confident before calibration. Large reductions mean the raw system had")
    lines.append("a systematic bias the calibrator corrected.")
    lines.append("")
    lines.append("## 5. Interpretation of per-task significance")
    lines.append("")
    lines.append("The overall A vs B comparison on 1,200 samples gave p = 0.39 (not significant).")
    lines.append("Breaking it down by task shows where, if anywhere, routing changes outcomes.")
    lines.append("Underpowered tasks (small n) cannot reach significance even with a real effect.")
    lines.append("")
    OUT_MD.write_text("\n".join(lines))
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
