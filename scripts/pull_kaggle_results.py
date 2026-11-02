"""
Poll the Kaggle kernel, pull its outputs when done, and refresh the dashboard.

Usage:
  python scripts/pull_kaggle_results.py           # one check
  python scripts/pull_kaggle_results.py --wait    # poll every 60s until done

Expects KAGGLE_API_TOKEN env or ~/.kaggle/access_token on disk.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "jainp1508/claimroute-full-eval"
OUT_DIR = ROOT / "outputs" / "kaggle_full"


def _run(cmd: list[str]) -> tuple[int, str]:
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def status() -> str:
    _, out = _run(["kaggle", "kernels", "status", KERNEL])
    for word in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "FAILED", "CANCEL"):
        if word in out.upper():
            return word
    return out


def download() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    code, out = _run(["kaggle", "kernels", "output", KERNEL, "-p", str(OUT_DIR), "--force"])
    print(out)
    if code != 0:
        raise RuntimeError(f"download failed: {out}")


def refresh_dashboard() -> None:
    print("\n[refresh] copying kaggle results into outputs/kaggle_full/ and re-profiling...")
    # The profiler scans outputs/*/run_results.jsonl. Our kaggle outputs are
    # variant_A.jsonl + variant_B.jsonl + summary.json; move variant_A to the
    # expected name so the existing dashboard section picks it up.
    results = OUT_DIR / "results"
    if (results / "variant_A.jsonl").exists():
        import shutil
        shutil.copy2(results / "variant_A.jsonl", OUT_DIR / "run_results.jsonl")
        shutil.copy2(results / "summary.json", OUT_DIR / "kaggle_summary.json")
        shutil.copy2(results / "variant_B.jsonl", OUT_DIR / "variant_B.jsonl")
        print(f"  staged {OUT_DIR}/run_results.jsonl")

    code, out = _run([sys.executable, str(ROOT / "scripts" / "profile_data.py")])
    print(out)
    if code != 0:
        raise RuntimeError("profiler failed")

    summary = results / "summary.json"
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        print("\n==== KAGGLE RESULTS ====")
        print(json.dumps({
            "A_routed_f1": s["A_routed"]["confusion"]["f1"],
            "A_bootstrap_95ci": s["A_routed"]["bootstrap_f1_95ci"],
            "B_nli_only_f1": s["B_nli_only"]["confusion"]["f1"],
            "B_bootstrap_95ci": s["B_nli_only"]["bootstrap_f1_95ci"],
            "delta_f1_A_minus_B": s["delta_A_vs_B"]["A_minus_B_f1"],
            "A_latency_mean_s": s["A_routed"]["latency"]["mean_sec"],
            "B_latency_mean_s": s["B_nli_only"]["latency"]["mean_sec"],
            "speedup_x_A_over_B": s["delta_A_vs_B"]["A_latency_speedup_x"],
            "verifiers_A": s["A_routed"]["verifier_counts"],
        }, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true", help="poll until done")
    p.add_argument("--interval", type=int, default=60)
    args = p.parse_args()

    # Make sure the token is set for subcalls
    token_path = Path.home() / ".kaggle" / "access_token"
    if token_path.exists() and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = token_path.read_text(encoding="utf-8").strip()

    while True:
        s = status()
        print(f"[{time.strftime('%H:%M:%S')}] kernel status: {s}")
        if s in ("COMPLETE",):
            download()
            refresh_dashboard()
            print("\n[done] visit http://127.0.0.1:8765/ui/dashboard.html (hard refresh)")
            return
        if s in ("ERROR", "FAILED", "CANCEL"):
            print(f"[fail] kernel ended with {s}")
            # try to pull whatever is there
            try:
                download()
            except Exception as e:
                print(f"download attempt failed: {e}")
            return
        if not args.wait:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
