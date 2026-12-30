"""Generate Paper Fig. 8 (fig11): Qwen/Qwen2.5-7B 4-Stage Continual Merging & Public Retention."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_fractal_peft"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "lora": "#CC79A7",
    "rosa_hybrid": "#D55E00",
    "rosa_hybrid_b8": "#E69F00",
    "depin_cfisher_ip": "#44AA66",
    "depin_cfisher_ip_b8": "#117733",
    "hybrid_lora_cfisher": "#AA4477",
    "hybrid_lora_cfisher_b8": "#882255",
}

TEXT_COLORS = {
    "lora": "#993D70",
    "rosa_hybrid": "#A64200",
    "rosa_hybrid_b8": "#A66A00",
    "depin_cfisher_ip": "#2A7A44",
    "depin_cfisher_ip_b8": "#117733",
    "hybrid_lora_cfisher": "#882255",
    "hybrid_lora_cfisher_b8": "#66143D",
}

METHOD_LABELS = {
    "lora": "LoRA ($r=8$)",
    "rosa_hybrid": "RoSA ($16\\times 16$)",
    "rosa_hybrid_b8": "RoSA ($8\\times 8$)*",
    "depin_cfisher_ip": "Depin-CF ($16\\times 16$)",
    "depin_cfisher_ip_b8": "Depin-CF ($8\\times 8$)*",
    "hybrid_lora_cfisher": "Hybrid-CF ($16\\times 16$)",
    "hybrid_lora_cfisher_b8": "Hybrid-CF ($8\\times 8$)*",
}

SHORT_LABELS = {
    "lora": "LoRA\n$r=8$",
    "rosa_hybrid": "RoSA\n$16^2$",
    "rosa_hybrid_b8": "RoSA\n$8^2$*",
    "depin_cfisher_ip": "Dep\n$16^2$",
    "depin_cfisher_ip_b8": "Dep\n$8^2$*",
    "hybrid_lora_cfisher": "Hyb\n$16^2$",
    "hybrid_lora_cfisher_b8": "Hyb\n$8^2$*",
}

METHOD_ORDER = (
    "lora",
    "rosa_hybrid",
    "rosa_hybrid_b8",
    "depin_cfisher_ip",
    "depin_cfisher_ip_b8",
    "hybrid_lora_cfisher",
    "hybrid_lora_cfisher_b8",
)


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
            "legend.fontsize": 8.5,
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


def plot_fig11(results_dir: Path, figures_dir: Path) -> tuple[Path, Path]:
    _configure_style()
    if (
        not (results_dir / "continual_7b_summary.json").exists()
        and (results_dir / "out" / "continual_7b_summary.json").exists()
    ):
        results_dir = results_dir / "out"

    summary = json.loads((results_dir / "continual_7b_summary.json").read_text(encoding="utf-8"))
    runs = [
        json.loads(line)
        for line in (results_dir / "continual_7b_runs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    tracks = sorted(summary["tracks"].keys())
    primary_track = next((t for t in tracks if "bf16" in t), tracks[0])
    p_info = summary["tracks"][primary_track]
    base_metrics = p_info.get("base_metrics", {})
    m_present = [m for m in METHOD_ORDER if m in p_info["methods"]]

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.45))
    fig.subplots_adjust(hspace=0.47, wspace=0.28, top=0.84, bottom=0.10, left=0.085, right=0.98)

    # Panel A: Final 4-Domain Merged Continual Accuracy
    ax_a = axes[0, 0]
    xa = np.arange(len(m_present))
    bf_m = [p_info["methods"][m]["final_avg_acc_mean"] * 100.0 for m in m_present]
    bf_s = [p_info["methods"][m]["final_avg_acc_std"] * 100.0 for m in m_present]
    b1 = ax_a.bar(
        xa,
        bf_m,
        yerr=bf_s,
        capsize=3,
        width=0.64,
        color=[PALETTE[m] for m in m_present],
        hatch=[
            "//" if m in ("rosa_hybrid", "depin_cfisher_ip", "hybrid_lora_cfisher") else ""
            for m in m_present
        ],
        alpha=0.90,
        edgecolor="black",
        linewidth=0.6,
    )
    for rect, err in zip(b1, bf_s, strict=True):
        h = rect.get_height()
        ax_a.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + err + 1.8,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    from matplotlib.patches import Patch

    ax_a.legend(
        handles=[
            Patch(
                facecolor="#CCCCCC",
                hatch="//",
                edgecolor="black",
                linewidth=0.6,
                label="Hatched = $16\\times 16$",
            )
        ],
        loc="upper right",
        frameon=True,
        fontsize=8.4,
    )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([SHORT_LABELS[m] for m in m_present], fontsize=8.4)
    ax_a.set_ylabel("Final 4-Domain Avg Acc (%, $\\uparrow$)", fontsize=8.8)
    ax_a.set_ylim(0, 96.5)
    ax_a.set_title("A. Qwen2.5-7B Final 4-Domain Acc (*ASLR)", fontsize=9.4)

    # Panel B: Stage-1 SQL Retention Across 4 Sequential Merges
    ax_b = axes[0, 1]
    p_runs = [r for r in runs if r["mode_tag"] == primary_track]
    n_stages = len(p_runs[0]["stages"])
    sx = np.arange(n_stages)
    stage_ticks = ["T1\n(SQL)", "T2\n(+Clin.)", "T3\n(+API)", "T4\n(+Titan)"][:n_stages]

    markers_map = {
        "lora": "o",
        "rosa_hybrid": "^",
        "rosa_hybrid_b8": "v",
        "depin_cfisher_ip": "^",
        "depin_cfisher_ip_b8": "s",
        "hybrid_lora_cfisher": "D",
        "hybrid_lora_cfisher_b8": "P",
    }
    ls_map = {
        "lora": "-",
        "rosa_hybrid": "--",
        "rosa_hybrid_b8": "-.",
        "depin_cfisher_ip": "--",
        "depin_cfisher_ip_b8": "-",
        "hybrid_lora_cfisher": "--",
        "hybrid_lora_cfisher_b8": ":",
    }
    xj_map = {
        "lora": -0.05,
        "rosa_hybrid": 0.0,
        "rosa_hybrid_b8": 0.03,
        "depin_cfisher_ip": -0.03,
        "depin_cfisher_ip_b8": 0.0,
        "hybrid_lora_cfisher": 0.0,
        "hybrid_lora_cfisher_b8": 0.05,
    }
    ms_map = {
        "lora": 7.6,
        "rosa_hybrid": 6.4,
        "rosa_hybrid_b8": 6.2,
        "depin_cfisher_ip": 6.6,
        "depin_cfisher_ip_b8": 6.4,
        "hybrid_lora_cfisher": 6.4,
        "hybrid_lora_cfisher_b8": 5.6,
    }
    z_map = {
        "lora": 5,
        "rosa_hybrid": 2,
        "rosa_hybrid_b8": 3,
        "depin_cfisher_ip": 4,
        "depin_cfisher_ip_b8": 6,
        "hybrid_lora_cfisher": 3,
        "hybrid_lora_cfisher_b8": 7,
    }
    for m in m_present:
        m_recs = sorted([r for r in p_runs if r["method"] == m], key=lambda z: int(z["seed"]))
        curves = np.asarray(
            [[row[0] * 100.0 for row in r["acc_matrix"]] for r in m_recs], dtype=np.float64
        )
        mean_c = np.mean(curves, axis=0)
        std_c = np.std(curves, axis=0)
        lw = 2.2 if m in ("depin_cfisher_ip_b8", "hybrid_lora_cfisher_b8") else 1.7
        mfc = "white" if m in ("hybrid_lora_cfisher_b8", "depin_cfisher_ip") else PALETTE[m]
        ax_b.plot(
            sx + xj_map[m],
            mean_c,
            marker=markers_map[m],
            markerfacecolor=mfc,
            markeredgewidth=1.4,
            markersize=ms_map[m],
            linestyle=ls_map[m],
            linewidth=lw,
            color=PALETTE[m],
            label=METHOD_LABELS[m],
            zorder=z_map[m],
        )
        ax_b.fill_between(
            sx,
            np.clip(mean_c - std_c, 0.0, 100.0),
            np.clip(mean_c + std_c, 0.0, 100.0),
            color=PALETTE[m],
            alpha=0.10,
        )

    ax_b.set_xticks(sx)
    ax_b.set_xticklabels(stage_ticks, fontsize=8.4)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Stage-1 SQL Exact-Match (%, $\\uparrow$)", fontsize=8.8)
    ax_b.set_ylim(-5.0, 106.0)
    ax_b.set_title("B. Stage-1 SQL Retention (Qwen2.5-7B, bf16)", fontsize=9.4)
    # Shared figure-top legend frees Panel B's interior so every T1..T4 point is 100% unobstructed
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.legend(
        handles_b,
        labels_b,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=4,
        frameon=True,
        fontsize=8.4,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # Panel C: Official Public MMLU (5-Shot) & GSM8K (4-Shot) Retention
    ax_c = axes[1, 0]
    xc = np.arange(len(m_present))
    wc = 0.37
    mmlu_m = [p_info["methods"][m]["mmlu_mean"] * 100.0 for m in m_present]
    mmlu_s = [p_info["methods"][m]["mmlu_std"] * 100.0 for m in m_present]
    gsm_m = [p_info["methods"][m]["gsm8k_mean"] * 100.0 for m in m_present]
    gsm_s = [p_info["methods"][m]["gsm8k_std"] * 100.0 for m in m_present]

    bm1 = ax_c.bar(
        xc - wc / 2,
        mmlu_m,
        yerr=mmlu_s,
        capsize=2.5,
        width=wc,
        color="#3B5B7D",
        alpha=0.90,
        edgecolor="black",
        linewidth=0.5,
        label="MMLU (5-shot)",
    )
    bm2 = ax_c.bar(
        xc + wc / 2,
        gsm_m,
        yerr=gsm_s,
        capsize=2.5,
        width=wc,
        color="#2A9D8F",
        alpha=0.90,
        edgecolor="black",
        linewidth=0.5,
        label="GSM8K (4-shot)",
    )
    if "mmlu_acc" in base_metrics:
        b_mm = float(base_metrics["mmlu_acc"]) * 100.0
        ax_c.axhline(
            b_mm,
            color="#3B5B7D",
            linestyle="--",
            linewidth=1.1,
            alpha=0.75,
            label=f"Base MMLU ({b_mm:.1f}%)",
        )
    if "gsm8k_acc" in base_metrics:
        b_gm = float(base_metrics["gsm8k_acc"]) * 100.0
        ax_c.axhline(
            b_gm,
            color="#2A9D8F",
            linestyle=":",
            linewidth=1.3,
            alpha=0.85,
            label=f"Base GSM8K ({b_gm:.1f}%)",
        )

    for rect, err in zip(list(bm1) + list(bm2), mmlu_s + gsm_s, strict=True):
        h = rect.get_height()
        ax_c.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + err + 1.8,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            rotation=90,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.2},
        )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([SHORT_LABELS[m] for m in m_present], fontsize=8.4)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Zero-Replay Accuracy (%, $\\uparrow$)", fontsize=8.8)
    ax_c.set_ylim(0, 134.0)
    ax_c.set_title("C. Public MMLU & GSM8K Retention (bf16)", fontsize=9.4)
    ax_c.legend(loc="upper center", frameon=True, fontsize=8.4, ncol=2, columnspacing=0.7)

    # Panel D: Final 4-Domain Accuracy vs Backward Transfer (Qwen2.5-7B)
    ax_d = axes[1, 1]
    label_pos = {
        "depin_cfisher_ip_b8": (-9.0, 85.0, "right"),
        "depin_cfisher_ip": (-35.0, 69.0, "right"),
        "lora": (-34.0, 83.0, "right"),
        "hybrid_lora_cfisher_b8": (-2.5, 48.0, "right"),
        "rosa_hybrid_b8": (-40.0, 56.5, "right"),
        "hybrid_lora_cfisher": (-58.0, 31.5, "center"),
        "rosa_hybrid": (-52.0, 15.5, "left"),
    }
    short_d = {
        "depin_cfisher_ip_b8": "Depin-CF $8^2$*",
        "lora": "LoRA ($r=8$)",
        "depin_cfisher_ip": "Depin-CF $16^2$",
        "hybrid_lora_cfisher_b8": "Hybrid-CF $8^2$*",
        "rosa_hybrid_b8": "RoSA $8^2$*",
        "hybrid_lora_cfisher": "Hybrid-CF $16^2$",
        "rosa_hybrid": "RoSA $16^2$",
    }
    for m in m_present:
        st = p_info["methods"][m]
        xv = st["bwt_mean"] * 100.0
        xe = st["bwt_std"] * 100.0
        yv = st["final_avg_acc_mean"] * 100.0
        ye = st["final_avg_acc_std"] * 100.0
        mmlu_p = st["mmlu_mean"] * 100.0
        gsm_p = st["gsm8k_mean"] * 100.0

        mfc = "white" if m in ("depin_cfisher_ip", "hybrid_lora_cfisher_b8") else PALETTE[m]
        ax_d.errorbar(
            xv,
            yv,
            xerr=xe,
            yerr=ye,
            fmt=markers_map[m],
            markerfacecolor=mfc,
            markeredgewidth=1.5,
            markersize=7.6,
            color=PALETTE[m],
            ecolor=PALETTE[m],
            elinewidth=1.5,
            capsize=3,
        )
        tx, ty, ha_a = label_pos[m]
        ax_d.annotate(
            f"{short_d[m]}\n({mmlu_p:.1f} / {gsm_p:.1f})",
            xy=(xv, yv),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha_a,
            va="center",
            fontsize=8.4,
            fontweight="bold"
            if m in ("depin_cfisher_ip_b8", "hybrid_lora_cfisher_b8")
            else "normal",
            color=TEXT_COLORS[m],
            arrowprops={"arrowstyle": "->", "color": TEXT_COLORS[m], "lw": 0.9, "alpha": 0.85},
        )

    ax_d.axvline(0.0, color="#666666", linestyle=":", linewidth=1.1, alpha=0.7)
    ax_d.set_xlabel("Backward Transfer BWT (pp, $\\to 0$ better)", fontsize=8.8)
    ax_d.set_ylabel("Final 4-Domain Avg Acc (%, $\\uparrow$)", fontsize=8.8)
    ax_d.set_xlim(-84.0, 8.0)
    ax_d.set_ylim(8.0, 92.5)
    ax_d.set_title("D. Avg Acc vs. BWT (MMLU / GSM8K %)", fontsize=9.4)

    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / "fig11_qwen7b_public_continual.png"
    pdf_path = figures_dir / "fig11_qwen7b_public_continual.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved Figure 11 -> {png_path} & {pdf_path}", flush=True)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Paper Fig. 9 (fig11)")
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase3_7b"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    plot_fig11(args.results_dir, args.figures_dir)


if __name__ == "__main__":
    main()
