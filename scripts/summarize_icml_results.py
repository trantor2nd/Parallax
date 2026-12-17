"""Aggregate ICML Benchmark, Precision, and Ablation Results into Clean Tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def summarize_eval_dir(run_dir: Path) -> dict | None:
    sp = run_dir / "summary.json"
    if not sp.is_file():
        return None
    data = json.loads(sp.read_text(encoding="utf-8"))
    results = data.get("results", [])
    n = len(results)
    ok = [r for r in results if r["official"]["official_check_success"]]
    replays_ok = sum(1 for r in results if (r.get("replay") or {}).get("verified"))
    steps_ok = [r["official"]["first_official_success_step"] or r["official"]["total_osc_steps"] for r in ok]
    vlm_all = [r["report"]["vlm_calls"] for r in results]
    return {
        "name": run_dir.name,
        "suite": data.get("suite"),
        "mode": data.get("mode"),
        "success": len(ok),
        "total": n,
        "sr_pct": round(100.0 * len(ok) / max(n, 1), 1),
        "replay_verified": f"{replays_ok}/{n}",
        "avg_steps_ok": round(float(np.mean(steps_ok)), 1) if steps_ok else None,
        "avg_vlm_calls": round(float(np.mean(vlm_all)), 1) if vlm_all else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--prefix", default="icml_")
    args = ap.parse_args()

    root = Path(args.runs_root)
    eval_rows = []
    prec_rows = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not d.name.startswith(args.prefix):
            continue
        er = summarize_eval_dir(d)
        if er is not None:
            eval_rows.append(er)
        pp = d / "precision_summary.json"
        if pp.is_file():
            pdata = json.loads(pp.read_text(encoding="utf-8"))
            prec_rows.append({"name": d.name, "aggregate": pdata.get("aggregate", {}), "n_trials": len(pdata.get("trials", []))})

    if eval_rows:
        print("\n=== End-to-End LIBERO Evaluation Summary ===")
        print("| Run | Suite | Mode | Success | SR (%) | Replay | Avg Steps (OK) | Avg VLM Calls |")
        print("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for r in eval_rows:
            print(f"| {r['name']} | {r['suite']} | {r['mode']} | {r['success']}/{r['total']} | {r['sr_pct']}% | {r['replay_verified']} | {r['avg_steps_ok']} | {r['avg_vlm_calls']} |")

    if prec_rows:
        print("\n=== Paired Zero-Leakage Precision Benchmark ===")
        for p in prec_rows:
            print(f"\n[{p['name']}] ({p['n_trials']} trials)")
            print("| Mode | N | Init Err (mm) | Final Mean (mm) | Final Median (mm) | Final Rot (deg) | <20mm | <30mm |")
            print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for m, a in p["aggregate"].items():
                print(
                    f"| {m} | {a['n']} | {a['mean_init_pos_mm']} | {a['mean_final_pos_mm']} | "
                    f"{a['median_final_pos_mm']} | {a['mean_final_rot_deg']} | "
                    f"{a['sub_20mm_rate']*100:.0f}% | {a['sub_30mm_rate']*100:.0f}% |"
                )


if __name__ == "__main__":
    main()
