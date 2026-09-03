from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

from rt4chart.eval.metrics import BinaryMetrics, binary_metrics


Label = Literal["any", "conflict", "baseless"]


def _parse_bool(v: object) -> bool:
    s = str(v).strip().lower()
    return s in {"true", "1", "yes", "y", "t"}


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if q <= 0:
        return sorted_vals[0]
    if q >= 1:
        return sorted_vals[-1]
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


@dataclass(frozen=True)
class CaseSample:
    sample_id: str
    y_true: bool
    y_pred: bool


def _load_case_samples(run_dir: Path, label: Label) -> list[CaseSample]:
    samples_csv = run_dir / "samples.csv"
    if not samples_csv.exists():
        raise FileNotFoundError(f"Missing samples.csv under: {run_dir}")

    if label == "any":
        true_col = "gold_has_any"
        pred_col = "pred_hallucinated"
    elif label == "conflict":
        true_col = "gold_has_conflict"
        pred_col = "pred_has_conflict"
    else:
        true_col = "gold_has_baseless"
        pred_col = "pred_has_baseless"

    out: list[CaseSample] = []
    with samples_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = str(row.get("sample_id") or "")
            if not sid:
                continue
            if _parse_bool(row.get("skipped") or ""):
                continue
            y_true_raw = row.get(true_col)
            y_pred_raw = row.get(pred_col)
            if y_true_raw is None or y_pred_raw is None:
                continue
            y_pred_s = str(y_pred_raw).strip()
            if y_pred_s == "":
                continue
            out.append(CaseSample(sample_id=sid, y_true=_parse_bool(y_true_raw), y_pred=_parse_bool(y_pred_s)))
    return out


def _case_metrics(samples: Iterable[CaseSample]) -> BinaryMetrics:
    ys = list(samples)
    return binary_metrics([s.y_true for s in ys], [s.y_pred for s in ys])


def _bootstrap_case_metric(
    *,
    samples: list[CaseSample],
    metric: Literal["precision", "recall", "f1", "accuracy"],
    n_boot: int,
    rng: random.Random,
) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "bootstrap_n": n_boot, "ci95": [float("nan"), float("nan")], "values": []}
    n = len(samples)

    def _metric_from_counts(tp: int, fp: int, fn: int, tn: int) -> float:
        m = BinaryMetrics(tp=tp, fp=fp, fn=fn, tn=tn)
        return float(getattr(m, metric))

    vals: list[float] = []
    for _ in range(n_boot):
        tp = fp = fn = tn = 0
        for _i in range(n):
            s = samples[rng.randrange(n)]
            if s.y_true and s.y_pred:
                tp += 1
            elif (not s.y_true) and s.y_pred:
                fp += 1
            elif s.y_true and (not s.y_pred):
                fn += 1
            else:
                tn += 1
        vals.append(_metric_from_counts(tp, fp, fn, tn))
    vals_sorted = sorted(vals)
    return {
        "n": n,
        "bootstrap_n": n_boot,
        "ci95": [_quantile(vals_sorted, 0.025), _quantile(vals_sorted, 0.975)],
    }


@dataclass(frozen=True)
class SpanSampleCounts:
    sample_id: str
    tp: int
    fp: int
    fn: int


def _load_span_counts(run_dir: Path, *, per_sample_csv_name: str, span_type: Label) -> list[SpanSampleCounts]:
    per_sample_csv = run_dir / per_sample_csv_name
    if not per_sample_csv.exists():
        raise FileNotFoundError(f"Missing {per_sample_csv_name} under: {run_dir}")

    out: list[SpanSampleCounts] = []
    with per_sample_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = str(row.get("sample_id") or "")
            if not sid:
                continue
            tp = int(float(row.get(f"{span_type}_tp") or 0))
            fp = int(float(row.get(f"{span_type}_fp") or 0))
            fn = int(float(row.get(f"{span_type}_fn") or 0))
            out.append(SpanSampleCounts(sample_id=sid, tp=tp, fp=fp, fn=fn))
    return out


def _micro_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = 0.0 if (tp + fp) == 0 else tp / (tp + fp)
    r = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    f1 = 0.0 if (p + r) == 0 else (2 * p * r) / (p + r)
    return {"micro_prec": p, "micro_rec": r, "micro_f1": f1}


def _span_micro_metrics(samples: Iterable[SpanSampleCounts]) -> dict[str, float]:
    tp = fp = fn = 0
    n = 0
    for s in samples:
        tp += int(s.tp)
        fp += int(s.fp)
        fn += int(s.fn)
        n += 1
    return {"n": float(n), "tp": float(tp), "fp": float(fp), "fn": float(fn)} | _micro_prf(tp, fp, fn)


def _bootstrap_span_micro(
    *,
    samples: list[SpanSampleCounts],
    metric: Literal["micro_prec", "micro_rec", "micro_f1"],
    n_boot: int,
    rng: random.Random,
) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "bootstrap_n": n_boot, "ci95": [float("nan"), float("nan")]}
    n = len(samples)
    vals: list[float] = []
    for _ in range(n_boot):
        tp = fp = fn = 0
        for _i in range(n):
            s = samples[rng.randrange(n)]
            tp += s.tp
            fp += s.fp
            fn += s.fn
        vals.append(_micro_prf(tp, fp, fn)[metric])
    vals_sorted = sorted(vals)
    return {
        "n": n,
        "bootstrap_n": n_boot,
        "ci95": [_quantile(vals_sorted, 0.025), _quantile(vals_sorted, 0.975)],
    }


def _summarize_runs(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n_runs": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    if len(values) == 1:
        return {"n_runs": 1, "mean": values[0], "std": 0.0, "min": values[0], "max": values[0]}
    return {
        "n_runs": len(values),
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.stdev(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _paired_by_seed(run_dirs: list[Path]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for rd in run_dirs:
        meta = rd / "run_meta.json"
        if not meta.exists():
            continue
        try:
            obj = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            continue
        seed = obj.get("seed")
        if seed is None:
            continue
        try:
            seed_i = int(seed)
        except Exception:
            continue
        out[seed_i] = rd
    return out


def _paired_bootstrap_case_delta(
    *,
    a_samples_by_id: dict[str, CaseSample],
    b_samples_by_id: dict[str, CaseSample],
    metric: Literal["precision", "recall", "f1", "accuracy"],
    n_boot: int,
    rng: random.Random,
) -> dict[str, Any]:
    common_ids = sorted(set(a_samples_by_id) & set(b_samples_by_id))
    if not common_ids:
        return {"n_common": 0, "bootstrap_n": n_boot, "ci95": [float("nan"), float("nan")], "p_two_sided": None}

    # Gold must match; if it doesn't, something is inconsistent (different dataset split/filters).
    for sid in common_ids:
        if a_samples_by_id[sid].y_true != b_samples_by_id[sid].y_true:
            raise ValueError(f"Gold mismatch for sample_id={sid}; are you comparing different datasets/splits?")

    def _metric_from_counts(tp: int, fp: int, fn: int, tn: int) -> float:
        m = BinaryMetrics(tp=tp, fp=fp, fn=fn, tn=tn)
        return float(getattr(m, metric))

    deltas: list[float] = []
    n = len(common_ids)
    for _ in range(n_boot):
        a_tp = a_fp = a_fn = a_tn = 0
        b_tp = b_fp = b_fn = b_tn = 0
        for _i in range(n):
            sid = common_ids[rng.randrange(n)]
            a = a_samples_by_id[sid]
            b = b_samples_by_id[sid]
            if a.y_true and a.y_pred:
                a_tp += 1
            elif (not a.y_true) and a.y_pred:
                a_fp += 1
            elif a.y_true and (not a.y_pred):
                a_fn += 1
            else:
                a_tn += 1
            if b.y_true and b.y_pred:
                b_tp += 1
            elif (not b.y_true) and b.y_pred:
                b_fp += 1
            elif b.y_true and (not b.y_pred):
                b_fn += 1
            else:
                b_tn += 1
        deltas.append(_metric_from_counts(a_tp, a_fp, a_fn, a_tn) - _metric_from_counts(b_tp, b_fp, b_fn, b_tn))
    ds = sorted(deltas)
    lo = _quantile(ds, 0.025)
    hi = _quantile(ds, 0.975)
    # Bootstrap sign p-value proxy (two-sided): how often delta crosses 0.
    #
    # IMPORTANT: with finite bootstrap samples it is common to see 0 counts in a tail.
    # Use add-one smoothing so p-values are never exactly 0:
    #   p_tail ~= (count + 1) / (B + 1)
    # This makes the minimum non-zero two-sided p about 2/(B+1).
    n_boot_eff = len(deltas)
    n_lt0 = sum(1 for d in deltas if d < 0)
    n_gt0 = sum(1 for d in deltas if d > 0)
    # Treat exact zeros as evidence for both tails (conservative).
    n_eq0 = n_boot_eff - n_lt0 - n_gt0
    p_lt0 = (n_lt0 + n_eq0 + 1) / (n_boot_eff + 1)
    p_gt0 = (n_gt0 + n_eq0 + 1) / (n_boot_eff + 1)
    p_two = 2 * min(p_lt0, p_gt0)
    return {"n_common": n, "bootstrap_n": n_boot, "ci95": [lo, hi], "p_two_sided": p_two}


def _paired_common_case_metrics(
    *,
    a_samples_by_id: dict[str, CaseSample],
    b_samples_by_id: dict[str, CaseSample],
) -> tuple[list[str], BinaryMetrics, BinaryMetrics]:
    common_ids = sorted(set(a_samples_by_id) & set(b_samples_by_id))
    if not common_ids:
        return [], BinaryMetrics(tp=0, fp=0, fn=0, tn=0), BinaryMetrics(tp=0, fp=0, fn=0, tn=0)

    for sid in common_ids:
        if a_samples_by_id[sid].y_true != b_samples_by_id[sid].y_true:
            raise ValueError(f"Gold mismatch for sample_id={sid}; are you comparing different datasets/splits?")

    a_common = [a_samples_by_id[sid] for sid in common_ids]
    b_common = [b_samples_by_id[sid] for sid in common_ids]
    return common_ids, _case_metrics(a_common), _case_metrics(b_common)


def _paired_bootstrap_span_delta(
    *,
    a_counts_by_id: dict[str, SpanSampleCounts],
    b_counts_by_id: dict[str, SpanSampleCounts],
    metric: Literal["micro_prec", "micro_rec", "micro_f1"],
    n_boot: int,
    rng: random.Random,
) -> dict[str, Any]:
    common_ids = sorted(set(a_counts_by_id) & set(b_counts_by_id))
    if not common_ids:
        return {"n_common": 0, "bootstrap_n": n_boot, "ci95": [float("nan"), float("nan")], "p_two_sided": None}

    def _metric(tp: int, fp: int, fn: int) -> float:
        return _micro_prf(tp, fp, fn)[metric]

    deltas: list[float] = []
    n = len(common_ids)
    for _ in range(n_boot):
        a_tp = a_fp = a_fn = 0
        b_tp = b_fp = b_fn = 0
        for _i in range(n):
            sid = common_ids[rng.randrange(n)]
            a = a_counts_by_id[sid]
            b = b_counts_by_id[sid]
            a_tp += a.tp
            a_fp += a.fp
            a_fn += a.fn
            b_tp += b.tp
            b_fp += b.fp
            b_fn += b.fn
        deltas.append(_metric(a_tp, a_fp, a_fn) - _metric(b_tp, b_fp, b_fn))
    ds = sorted(deltas)
    lo = _quantile(ds, 0.025)
    hi = _quantile(ds, 0.975)
    n_boot_eff = len(deltas)
    n_lt0 = sum(1 for d in deltas if d < 0)
    n_gt0 = sum(1 for d in deltas if d > 0)
    n_eq0 = n_boot_eff - n_lt0 - n_gt0
    p_lt0 = (n_lt0 + n_eq0 + 1) / (n_boot_eff + 1)
    p_gt0 = (n_gt0 + n_eq0 + 1) / (n_boot_eff + 1)
    p_two = 2 * min(p_lt0, p_gt0)
    return {"n_common": n, "bootstrap_n": n_boot, "ci95": [lo, hi], "p_two_sided": p_two}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Aggregate multiple rt4chart run directories and report variance / bootstrap CIs.")
    ap.add_argument(
        "--run-dirs",
        nargs="+",
        type=Path,
        help="Run directories (each must contain samples.csv; for span mode also per-sample span CSV).",
    )
    ap.add_argument("--label", choices=["any", "conflict", "baseless"], default="any", help="Which label to evaluate.")
    ap.add_argument(
        "--case-metric",
        choices=["precision", "recall", "f1", "accuracy"],
        default="f1",
        help="Case-level metric computed from samples.csv.",
    )
    ap.add_argument(
        "--span-per-sample-csv-name",
        default=None,
        help="Span per-sample CSV file under each run_dir (e.g. span_per_sample_overlap_enhance.csv).",
    )
    ap.add_argument(
        "--span-metric",
        choices=["micro_prec", "micro_rec", "micro_f1"],
        default="micro_f1",
        help="Span-level micro metric computed from per-sample tp/fp/fn.",
    )
    ap.add_argument("--bootstrap-n", type=int, default=2000, help="Bootstrap resamples (0 to disable).")
    ap.add_argument("--bootstrap-seed", type=int, default=123, help="Random seed for bootstrap sampling.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")

    ap.add_argument(
        "--compare-b",
        nargs="+",
        type=Path,
        default=None,
        help="Optional group-B run directories to compare against group-A (from --run-dirs).",
    )
    ap.add_argument(
        "--pair-by-seed",
        action="store_true",
        help="When comparing A vs B, pair runs by run_meta.json seed (recommended for repeated runs).",
    )
    args = ap.parse_args(argv)

    run_dirs: list[Path] = [Path(p) for p in (args.run_dirs or [])]
    if not run_dirs:
        raise SystemExit("Missing --run-dirs")

    rng = random.Random(int(args.bootstrap_seed))
    n_boot = max(0, int(args.bootstrap_n))
    label: Label = args.label

    report: dict[str, Any] = {
        "label": label,
        "case_metric": args.case_metric,
        "span": None,
        "runs": [],
        "summary": {},
        "compare": None,
    }

    case_vals: list[float] = []
    span_vals: list[float] = []

    for rd in run_dirs:
        rd = rd.resolve()
        case_samples = _load_case_samples(rd, label)
        bm = _case_metrics(case_samples)
        case_val = float(getattr(bm, args.case_metric))
        case_vals.append(case_val)

        run_out: dict[str, Any] = {
            "run_dir": str(rd),
            "n": len(case_samples),
            "case": {
                "tp": bm.tp,
                "fp": bm.fp,
                "fn": bm.fn,
                "tn": bm.tn,
                "precision": bm.precision,
                "recall": bm.recall,
                "f1": bm.f1,
                "accuracy": bm.accuracy,
            },
        }
        if n_boot > 0:
            run_out["case_ci95"] = _bootstrap_case_metric(
                samples=case_samples, metric=args.case_metric, n_boot=n_boot, rng=rng
            )

        if args.span_per_sample_csv_name is not None:
            span_samples = _load_span_counts(rd, per_sample_csv_name=args.span_per_sample_csv_name, span_type=label)
            sm = _span_micro_metrics(span_samples)
            span_val = float(sm[args.span_metric])
            span_vals.append(span_val)
            run_out["span"] = sm
            if n_boot > 0:
                run_out["span_ci95"] = _bootstrap_span_micro(
                    samples=span_samples, metric=args.span_metric, n_boot=n_boot, rng=rng
                )

        report["runs"].append(run_out)

    report["summary"]["case"] = _summarize_runs(case_vals)
    if args.span_per_sample_csv_name is not None:
        report["span"] = {"per_sample_csv_name": args.span_per_sample_csv_name, "metric": args.span_metric}
        report["summary"]["span"] = _summarize_runs(span_vals)

    if args.compare_b is not None:
        b_dirs: list[Path] = [Path(p).resolve() for p in args.compare_b]
        if args.pair_by_seed:
            a_by_seed = _paired_by_seed(run_dirs)
            b_by_seed = _paired_by_seed(b_dirs)
            common_seeds = sorted(set(a_by_seed) & set(b_by_seed))
            pairs = [(a_by_seed[s], b_by_seed[s], s) for s in common_seeds]
        else:
            pairs = list(zip(sorted(run_dirs), sorted(b_dirs), strict=False))
            pairs = [(a, b, None) for (a, b) in pairs if a is not None and b is not None]

        if not pairs:
            raise SystemExit("No A/B run pairs found for comparison.")

        pair_rows: list[dict[str, Any]] = []
        delta_case_vals: list[float] = []
        delta_span_vals: list[float] = []

        for a_rd, b_rd, seed in pairs:
            a_case = {s.sample_id: s for s in _load_case_samples(a_rd, label)}
            b_case = {s.sample_id: s for s in _load_case_samples(b_rd, label)}
            common_ids, a_bm_common, b_bm_common = _paired_common_case_metrics(
                a_samples_by_id=a_case,
                b_samples_by_id=b_case,
            )
            a_val = float(getattr(a_bm_common, args.case_metric))
            b_val = float(getattr(b_bm_common, args.case_metric))
            delta_case_vals.append(a_val - b_val)
            row: dict[str, Any] = {
                "seed": seed,
                "a_run_dir": str(a_rd),
                "b_run_dir": str(b_rd),
                "case_n_common": len(common_ids),
                "case_a": {
                    "tp": a_bm_common.tp,
                    "fp": a_bm_common.fp,
                    "fn": a_bm_common.fn,
                    "tn": a_bm_common.tn,
                    "precision": a_bm_common.precision,
                    "recall": a_bm_common.recall,
                    "f1": a_bm_common.f1,
                    "accuracy": a_bm_common.accuracy,
                },
                "case_b": {
                    "tp": b_bm_common.tp,
                    "fp": b_bm_common.fp,
                    "fn": b_bm_common.fn,
                    "tn": b_bm_common.tn,
                    "precision": b_bm_common.precision,
                    "recall": b_bm_common.recall,
                    "f1": b_bm_common.f1,
                    "accuracy": b_bm_common.accuracy,
                },
                "case_delta": a_val - b_val,
            }
            if n_boot > 0:
                row["case_delta_ci95"] = _paired_bootstrap_case_delta(
                    a_samples_by_id=a_case, b_samples_by_id=b_case, metric=args.case_metric, n_boot=n_boot, rng=rng
                )

            if args.span_per_sample_csv_name is not None:
                a_span = {
                    s.sample_id: s for s in _load_span_counts(a_rd, per_sample_csv_name=args.span_per_sample_csv_name, span_type=label)
                }
                b_span = {
                    s.sample_id: s for s in _load_span_counts(b_rd, per_sample_csv_name=args.span_per_sample_csv_name, span_type=label)
                }
                a_sm = _span_micro_metrics(a_span.values())
                b_sm = _span_micro_metrics(b_span.values())
                d = float(a_sm[args.span_metric]) - float(b_sm[args.span_metric])
                delta_span_vals.append(d)
                row["span_delta"] = d
                if n_boot > 0:
                    row["span_delta_ci95"] = _paired_bootstrap_span_delta(
                        a_counts_by_id=a_span, b_counts_by_id=b_span, metric=args.span_metric, n_boot=n_boot, rng=rng
                    )

            pair_rows.append(row)

        compare: dict[str, Any] = {
            "paired_by_seed": bool(args.pair_by_seed),
            "n_pairs": len(pair_rows),
            "pairs": pair_rows,
            "delta_summary": {"case": _summarize_runs(delta_case_vals)},
        }
        if args.span_per_sample_csv_name is not None:
            compare["delta_summary"]["span"] = _summarize_runs(delta_span_vals)
        report["compare"] = compare

    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":  # pragma: no cover
    main()
