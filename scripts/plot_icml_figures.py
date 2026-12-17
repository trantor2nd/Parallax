"""Generate ICML Publication-Quality Summary Figures & Per-Task Breakdown Matrix."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "results"
    runs = root / "icml_runs"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # --- Figure 1: Full 10-Task LIBERO-Spatial Ablation & Baseline Comparison ---
    methods = [
        ("Direct-6DoF\n(VLM Regression)", "icml_spatial_direct_6dof", "#8C96A0"),
        ("w/o AO-Grasp\n(No 3D Affordance)", "icml_spatial_no_aff", "#C46D5E"),
        ("PIVOT-2D\n(ICML'24 2D Arrows)", "icml_spatial_pivot_2d", "#D99B52"),
        ("w/o 3D Side View\n(RGB-Ghost Only)", "icml_spatial_rgb_ghost", "#5C9EAD"),
        ("w/o Magnitude\n(Direction Only)", "icml_spatial_no_mag", "#4E79A7"),
        ("Real2Sim-3D\n(Full Harness, Ours)", "icml_spatial_real2sim_3d", "#1B7A6E"),
    ]
    labels, srs, counts, colors = [], [], [], []
    per_task = {}
    for lab, folder, col in methods:
        d = json.loads((runs / folder / "summary.json").read_text(encoding="utf-8"))
        labels.append(lab)
        srs.append(d["success_rate"] * 100.0)
        counts.append(f"{d['success_count']}/{d['total_tasks']}")
        colors.append(col)
        per_task[folder] = {r["official"]["task_index"]: bool(r["official"]["official_check_success"]) for r in d["results"]}

    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=220)
    x = np.arange(len(labels))
    bars = ax.bar(x, srs, width=0.58, color=colors, edgecolor="#1F2933", linewidth=1.0, zorder=3)
    for bar, sr, cnt in zip(bars, srs, counts):
        ax.text(
            bar.get_x() + bar.get_width() * 0.5,
            sr + 1.8,
            f"{sr:.0f}%\n({cnt})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1F2933",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Official Success Rate (%)", fontweight="bold")
    ax.set_ylim(0, 65)
    ax.set_title(
        "LIBERO-Spatial (Full 10 Tasks, Zero-Leakage, Frozen Qwen3.8-VL-27B BF16)\n"
        "All 60 Episodes 100% Independently Replay-Verified",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig1_path = root / "fig_spatial_ablation.png"
    fig.savefig(fig1_path, dpi=220)
    plt.close(fig)

    # --- Figure 2: 3-Suite Paired Precision Convergence (36 Trials) ---
    suites = [
        ("LIBERO-Spatial", "icml_prec_spatial"),
        ("LIBERO-Object", "icml_prec_object"),
        ("LIBERO-Goal", "icml_prec_goal"),
    ]
    mode_specs = [
        ("direct_6dof", "Direct-6DoF", "#8C96A0"),
        ("pivot_2d", "PIVOT-2D (ICML'24)", "#D99B52"),
        ("rgb_ghost_only", "3D RGB-Ghost Only", "#5C9EAD"),
        ("real2sim_3d", "Real2Sim-3D (Full)", "#1B7A6E"),
    ]

    pos_mat = np.zeros((len(suites), len(mode_specs)))
    rot_mat = np.zeros((len(suites), len(mode_specs)))
    for si, (_, folder) in enumerate(suites):
        agg = json.loads((runs / folder / "precision_summary.json").read_text(encoding="utf-8"))["aggregate"]
        for mi, (mkey, _, _) in enumerate(mode_specs):
            pos_mat[si, mi] = agg[mkey]["mean_final_pos_mm"]
            rot_mat[si, mi] = agg[mkey]["mean_final_rot_deg"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=220)
    gx = np.arange(len(suites) + 1)
    suite_names = [s[0] for s in suites] + ["3-Suite Mean"]
    w = 0.19
    for mi, (mkey, mlab, col) in enumerate(mode_specs):
        p_vals = list(pos_mat[:, mi]) + [float(pos_mat[:, mi].mean())]
        r_vals = list(rot_mat[:, mi]) + [float(rot_mat[:, mi].mean())]
        offset = (mi - 1.5) * w
        b1 = ax1.bar(gx + offset, p_vals, width=w, label=mlab, color=col, edgecolor="#1F2933", linewidth=0.7, zorder=3)
        b2 = ax2.bar(gx + offset, r_vals, width=w, label=mlab, color=col, edgecolor="#1F2933", linewidth=0.7, zorder=3)
        for bar, v in zip(b1, p_vals):
            ax1.text(bar.get_x() + bar.get_width() * 0.5, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
        for bar, v in zip(b2, r_vals):
            ax2.text(bar.get_x() + bar.get_width() * 0.5, v + 0.14, f"{v:.1f}°", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(gx)
    ax1.set_xticklabels(suite_names, fontsize=9)
    ax1.set_ylabel("Final Position Error (mm)  ↓", fontweight="bold")
    ax1.set_ylim(0, 160)
    ax1.set_title("Translation Error After 4 Closed-Loop Iters\n(25 mm Injected Bias)", fontsize=10.5, fontweight="bold")

    ax2.set_xticks(gx)
    ax2.set_xticklabels(suite_names, fontsize=9)
    ax2.set_ylabel("Final Orientation Error (deg)  ↓", fontweight="bold")
    ax2.set_ylim(0, 8.2)
    ax2.set_title("Rotation Error After 4 Closed-Loop Iters\n(36 Paired Zero-Leakage Trials)", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.8, loc="upper right")

    fig.tight_layout()
    fig2_path = root / "fig_precision_3suite.png"
    fig.savefig(fig2_path, dpi=220)
    plt.close(fig)

    # Print per-task matrix for report
    print("Per-task LIBERO-Spatial success matrix:")
    hdr = "Task | " + " | ".join(f.replace("icml_spatial_", "") for _, f, _ in methods)
    print(hdr)
    for t in range(10):
        row = [f"t{t:2d}"] + [("OK" if per_task[f].get(t) else "--") for _, f, _ in methods]
        print(" | ".join(row))
    print(f"Saved: {fig1_path} and {fig2_path}")


if __name__ == "__main__":
    main()
