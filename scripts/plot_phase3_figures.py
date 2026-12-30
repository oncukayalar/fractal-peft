"""Generate Paper Fig. 8 (fig10): Triton BSR-16 Scaling & 4-Stage Continual Merging (1.5B)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_fractal_peft"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "lora": "#CC79A7",
    "rosa_hybrid": "#E69F00",
    "depin_cfisher_ip": "#117733",
    "hybrid_lora_cfisher": "#882255",
    "scatter_sparse": "#7F7F7F",
    "bsr16_triton": "#0072B2",
}

TEXT_COLORS = {
    "lora": "#993D70",
    "rosa_hybrid": "#B37400",
    "depin_cfisher_ip": "#117733",
    "hybrid_lora_cfisher": "#882255",
}

METHOD_LABELS = {
    "lora": "LoRA (r=8)",
    "rosa_hybrid": "RoSA-Hybrid (1+7)",
    "depin_cfisher_ip": "Depin-CFisher-IP",
    "hybrid_lora_cfisher": "Hybrid-LoRA-CFisher",
}

METHOD_ORDER = ("lora", "rosa_hybrid", "depin_cfisher_ip", "hybrid_lora_cfisher")


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.4,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E8E8E8",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 1.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def plot_fig10(
    phase3_dir: Path,
    figures_dir: Path,
) -> tuple[Path, Path]:
    _configure_style()

    summary_path = phase3_dir / "phase3_summary.json"
    runs_path = phase3_dir / "continual_runs.jsonl"
    speed_path = phase3_dir / "triton_speed_bench.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = [
        json.loads(line)
        for line in runs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    speed_data: dict[str, Any] = (
        json.loads(speed_path.read_text(encoding="utf-8")) if speed_path.exists() else {}
    )

    tracks = sorted(summary["tracks"].keys())
    primary_track = next((t for t in tracks if "bf16" in t), tracks[0])
    q4_track = next((t for t in tracks if "q4_nf4" in t), None)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.1))
    fig.subplots_adjust(hspace=0.47, wspace=0.40, top=0.92, bottom=0.11, left=0.085, right=0.97)

    # Panel A: Triton BSR-16 Latency & Peak Workspace VRAM on Qwen2.5-7B MLP
    ax_a = axes[0, 0]
    raw_results = speed_data.get("results", [])
    if raw_results:
        mlp_rows = [r for r in raw_results if "18944" in str(r.get("layer", ""))]
        chosen = mlp_rows if mlp_rows else raw_results[:4]
        label_map = {
            "LoRALinear": "LoRA\n(r=8)",
            "SparseMaskLinear": "Scatter\n(Unfused)",
            "BSRSparseLinear": "BSR-16\n(Sparse)",
            "HybridBSRLoRALinear": "BSR-16\n(Hybrid)",
        }
        names = [label_map.get(str(e["method"]), str(e["method"])) for e in chosen]
        ms_vals = [float(e["fwd_bwd_ms"]) for e in chosen]
        mem_vals = [float(e["peak_adapter_vram_mb"]) for e in chosen]

        x = np.arange(len(names))
        w = 0.37
        ax_a2 = ax_a.twinx()
        ax_a2.spines["top"].set_visible(False)
        ax_a2.grid(False)

        b1 = ax_a.bar(
            x - w / 2, ms_vals, width=w, color="#0072B2", alpha=0.90, label="Latency (ms)"
        )
        b2 = ax_a2.bar(
            x + w / 2, mem_vals, width=w, color="#D55E00", alpha=0.84, label="Workspace (MB)"
        )

        ax_a.set_xticks(x)
        ax_a.set_xticklabels(names)
        ax_a.set_ylabel("Fwd + Bwd Latency (ms, $\\downarrow$)", color="#005588", fontweight="bold")
        ax_a2.set_ylabel("Peak Workspace (MB, $\\downarrow$)", color="#A64200", fontweight="bold")
        ax_a.set_title(
            "A. Triton BSR-16 (7B MLP, $18944\\times 3584$)\nRTX 4080S, bf16, $r=8$, $N_{\\mathrm{tok}}=1024$",
            fontsize=9.2,
        )
        ax_a.set_ylim(0, max(ms_vals) * 1.48)
        ax_a2.set_ylim(0, max(max(mem_vals), 1.0) * 1.48)

        for rect in b1:
            h = rect.get_height()
            ax_a.text(
                rect.get_x() + rect.get_width() * 0.43,
                h + max(ms_vals) * 0.03,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                color="#005588",
                fontweight="bold",
            )
        for rect in b2:
            h = rect.get_height()
            ax_a2.text(
                rect.get_x() + rect.get_width() * 0.57,
                h + max(max(mem_vals), 1.0) * 0.03,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                color="#A64200",
                fontweight="bold",
            )

        lines1, labels1 = ax_a.get_legend_handles_labels()
        lines2, labels2 = ax_a2.get_legend_handles_labels()
        ax_a.legend(
            lines1 + lines2,
            labels1 + labels2,
            loc="upper center",
            ncol=2,
            frameon=True,
            fontsize=8.6,
        )
    else:
        ax_a.text(0.5, 0.5, "No speed benchmark JSON found", ha="center", va="center")

    # Panel B: Stage-1 SQL Retention Across 4 Sequential Merges (1.5B, bf16, r=8)
    ax_b = axes[0, 1]
    p_runs = [r for r in runs if r["mode_tag"] == primary_track]
    stage_x = np.arange(4)
    stage_ticks = ["T1\n(SQL)", "T2\n(+Clin.)", "T3\n(+API)", "T4\n(+Titan)"]

    styles_b = {
        "lora": ("o", "-", 2.1, PALETTE["lora"]),
        "rosa_hybrid": ("^", "--", 2.1, PALETTE["rosa_hybrid"]),
        "depin_cfisher_ip": ("s", "-", 2.5, PALETTE["depin_cfisher_ip"]),
        "hybrid_lora_cfisher": ("D", "--", 2.2, PALETTE["hybrid_lora_cfisher"]),
    }
    z_map = {
        "lora": 5,
        "rosa_hybrid": 3,
        "depin_cfisher_ip": 4,
        "hybrid_lora_cfisher": 6,
    }
    x_j_map = {
        "lora": -0.05,
        "rosa_hybrid": 0.0,
        "depin_cfisher_ip": 0.0,
        "hybrid_lora_cfisher": 0.05,
    }
    for m in METHOD_ORDER:
        m_recs = sorted([r for r in p_runs if r["method"] == m], key=lambda z: int(z["seed"]))
        if not m_recs:
            continue
        curves = np.asarray(
            [[row[0] * 100.0 for row in r["acc_matrix"]] for r in m_recs], dtype=np.float64
        )
        mean_c = np.mean(curves, axis=0)
        std_c = np.std(curves, axis=0)
        marker, ls, lw, col = styles_b[m]
        mfc = "white" if m == "hybrid_lora_cfisher" else col
        ax_b.plot(
            stage_x + x_j_map[m],
            mean_c,
            marker=marker,
            markerfacecolor=mfc,
            markeredgewidth=1.5,
            markersize=7.2 if m == "lora" else (6.0 if m == "hybrid_lora_cfisher" else 6.6),
            linestyle=ls,
            linewidth=lw,
            color=col,
            label=METHOD_LABELS[m],
            zorder=z_map[m],
        )
        ax_b.fill_between(
            stage_x,
            np.clip(mean_c - std_c, 0.0, 100.0),
            np.clip(mean_c + std_c, 0.0, 100.0),
            color=col,
            alpha=0.13,
        )

    ax_b.set_xticks(stage_x)
    ax_b.set_xticklabels(stage_ticks)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Stage-1 SQL Exact-Match (%, $\\uparrow$)")
    ax_b.set_ylim(-3.0, 106.0)
    ax_b.set_title("B. Stage-1 SQL Retention (1.5B, bf16, $r=8$)")
    ax_b.legend(loc="lower left", frameon=True, fontsize=8.5)

    # Panel C: Final 4-Domain Avg Continual Accuracy (bf16 vs In-Place 4-bit NF4)
    ax_c = axes[1, 0]
    m_present = [m for m in METHOD_ORDER if m in summary["tracks"][primary_track]["methods"]]
    xc = np.arange(len(m_present))
    short_c = {
        "lora": "LoRA\n($r=8$)",
        "rosa_hybrid": "RoSA (1+7)\n($16\\times 16$)",
        "depin_cfisher_ip": "Depin-CF\n($16\\times 16$)",
        "hybrid_lora_cfisher": "Hybrid (1+7)\n($16\\times 16$)",
    }

    if q4_track is not None and q4_track != primary_track:
        w = 0.37
        bf_means = [
            summary["tracks"][primary_track]["methods"][m]["final_avg_acc_mean"] * 100.0
            for m in m_present
        ]
        bf_stds = [
            summary["tracks"][primary_track]["methods"][m]["final_avg_acc_std"] * 100.0
            for m in m_present
        ]
        q4_means = [
            summary["tracks"][q4_track]["methods"][m]["final_avg_acc_mean"] * 100.0
            for m in m_present
        ]
        q4_stds = [
            summary["tracks"][q4_track]["methods"][m]["final_avg_acc_std"] * 100.0
            for m in m_present
        ]

        bars_bf = ax_c.bar(
            xc - w / 2,
            bf_means,
            yerr=bf_stds,
            capsize=3,
            width=w,
            color=[PALETTE[m] for m in m_present],
            alpha=0.90,
            edgecolor="black",
            linewidth=0.6,
            label="bf16 Base Merge",
        )
        bars_q4 = ax_c.bar(
            xc + w / 2,
            q4_means,
            yerr=q4_stds,
            capsize=3,
            width=w,
            color=[PALETTE[m] for m in m_present],
            alpha=0.52,
            hatch="//",
            edgecolor="black",
            linewidth=0.6,
            label="In-Place 4-Bit NF4 Merge",
        )
        for rect, err in zip(list(bars_bf) + list(bars_q4), bf_stds + q4_stds, strict=True):
            h = rect.get_height()
            ax_c.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + err + 1.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )
        from matplotlib.patches import Patch

        ax_c.legend(
            handles=[
                Patch(
                    facecolor="#888888",
                    edgecolor="black",
                    linewidth=0.6,
                    alpha=0.90,
                    label="bf16 Base Merge",
                ),
                Patch(
                    facecolor="#BBBBBB",
                    edgecolor="black",
                    linewidth=0.6,
                    hatch="//",
                    alpha=0.75,
                    label="In-Place 4-Bit NF4 Merge",
                ),
            ],
            loc="upper left",
            frameon=True,
            fontsize=8.5,
        )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([short_c[m] for m in m_present])
    ax_c.set_ylabel("Final 4-Domain Avg Acc (%, $\\uparrow$)")
    ax_c.set_ylim(0, 82.0)
    ax_c.set_title("C. Final 4-Domain Merged Accuracy (Exact $K$)")

    # Panel D: Final Merged Accuracy vs Backward Transfer (1.5B, bf16)
    ax_d = axes[1, 1]
    offsets = {
        "rosa_hybrid": (-24, 34),
        "lora": (0, -40),
        "depin_cfisher_ip": (-155, -6),
        "hybrid_lora_cfisher": (-162, 18),
    }
    ha_map = {
        "rosa_hybrid": "left",
        "lora": "center",
        "depin_cfisher_ip": "left",
        "hybrid_lora_cfisher": "left",
    }
    for m in m_present:
        st = summary["tracks"][primary_track]["methods"][m]
        x_val = st["bwt_mean"] * 100.0
        x_err = st["bwt_std"] * 100.0
        y_val = st["final_avg_acc_mean"] * 100.0
        y_err = st["final_avg_acc_std"] * 100.0
        math_pct = st["math_ret_mean"] * 100.0
        ppl = st["wiki_ppl_mean"]

        ax_d.errorbar(
            x_val,
            y_val,
            xerr=x_err,
            yerr=y_err,
            fmt=styles_b[m][0],
            markersize=8.5,
            color=PALETTE[m],
            ecolor=PALETTE[m],
            elinewidth=1.6,
            capsize=3,
        )
        dx, dy = offsets.get(m, (-60, -16))
        short_lbl = {
            "lora": "LoRA (r=8)",
            "rosa_hybrid": "RoSA-Hybrid (1+7)",
            "depin_cfisher_ip": "Depin-CFisher-IP",
            "hybrid_lora_cfisher": "Hybrid-LoRA-CF",
        }[m]
        ax_d.annotate(
            f"{short_lbl}\n(Math {math_pct:.0f}%, PPL {ppl:.2f})",
            xy=(x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_map[m],
            fontsize=8.6,
            fontweight="bold" if m in ("hybrid_lora_cfisher", "depin_cfisher_ip") else "normal",
            color=TEXT_COLORS[m],
            arrowprops={"arrowstyle": "->", "color": TEXT_COLORS[m], "lw": 1.0},
        )

    ax_d.axvline(0.0, color="#666666", linestyle=":", linewidth=1.1, alpha=0.7)
    ax_d.text(
        -1.2,
        25.8,
        "Base PPL = 16.64\n($n=3$, $\\pm$1 SD)",
        fontsize=8.5,
        color="#444444",
        ha="right",
        va="bottom",
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.90,
        },
    )
    ax_d.set_xlabel("Backward Transfer BWT (pp, $\\to 0$ better)")
    ax_d.set_ylabel("Final 4-Domain Avg Acc (%, $\\uparrow$)")
    ax_d.set_xlim(-34.0, 4.0)
    ax_d.set_ylim(24.0, 74.0)
    ax_d.set_title("D. Final Accuracy vs. BWT (1.5B, bf16)")

    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / "fig10_phase3_triton_and_continual.png"
    pdf_path = figures_dir / "fig10_phase3_triton_and_continual.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved Figure 10 -> {png_path} & {pdf_path}", flush=True)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Paper Fig. 7 (fig10)")
    parser.add_argument("--phase3-dir", type=Path, default=Path("results/phase3"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    plot_fig10(args.phase3_dir, args.figures_dir)


if __name__ == "__main__":
    main()
