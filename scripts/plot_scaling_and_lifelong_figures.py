"""Generate Paper Figs. 9-11 (fig12: 5-Octave Scaling, fig13: 8-Stage Vein, fig14: Mistral-7B).

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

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

SCALING_PALETTE = {
    "lora": "#CC79A7",
    "lora_text": "#993D70",
    "depin_b8": "#117733",
    "depin_b16_aslr": "#44AA66",
    "depin_b16_text": "#2A7A44",
    "base": "#555555",
}

LIFELONG_PALETTE = {
    "lora": "#CC79A7",
    "rosa_hybrid_b8": "#E69F00",
    "depin_global_b8": "#117733",
    "depin_vein_b8": "#009988",
}

LIFELONG_TEXT = {
    "lora": "#993D70",
    "rosa_hybrid_b8": "#A66A00",
    "depin_global_b8": "#117733",
    "depin_vein_b8": "#007366",
}

LIFELONG_LABELS = {
    "lora": "LoRA ($r=8$)",
    "rosa_hybrid_b8": "RoSA ($8\\times 8$)",
    "depin_global_b8": "Depin-CF Global ($8\\times 8$)",
    "depin_vein_b8": "Depin-CF Vein ($8\\times 8$)",
}

LIFELONG_MARKERS = {
    "lora": "o",
    "rosa_hybrid_b8": "v",
    "depin_global_b8": "s",
    "depin_vein_b8": "D",
}

LIFELONG_ORDER = ("lora", "rosa_hybrid_b8", "depin_global_b8", "depin_vein_b8")


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 9.7,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.4,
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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _group_stats(
    rows: list[dict[str, Any]],
    key: str,
    scale: float = 1.0,
) -> tuple[float, float, int]:
    vals = [float(r[key]) * scale for r in rows]
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr)), len(vals)


def _collect_5octave_rows(results_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sub in ("out", "b1_scaling", "r_curve"):
        rows.extend(_load_jsonl(results_root / sub / "continual_7b_runs.jsonl"))
    return rows


def plot_fig12_5octave_scaling(results_root: Path, figures_dir: Path) -> tuple[Path, Path]:
    """Render Paper Fig. 9 (fig12) from raw 5-octave Qwen2.5-7B JSONLs."""
    _configure_style()
    rows = _collect_5octave_rows(results_root)
    if not rows:
        raise FileNotFoundError(f"No 7B scaling JSONL rows found under {results_root}")

    ranks = [2, 4, 8, 16, 32]
    pct_labels = {
        2: "$r=2$\n(0.08%)",
        4: "$r=4$\n(0.15%)",
        8: "$r=8$\n(0.31%)",
        16: "$r=16$\n(0.62%)",
        32: "$r=32$\n(1.24%)",
    }
    base_metrics = rows[0].get("base_metrics", {})
    base_ppl = float(base_metrics.get("wikitext_ppl", 10.3207))
    base_mmlu = float(base_metrics.get("mmlu_acc", 0.655)) * 100.0
    base_gsm = float(base_metrics.get("gsm8k_acc", 0.750)) * 100.0

    def _select(rank: int, method_set: set[str]) -> list[dict[str, Any]]:
        out = [r for r in rows if int(r["rank"]) == rank and str(r["method"]) in method_set]
        return sorted(out, key=lambda x: int(x["seed"]))

    lora_by_r = {r: _select(r, {"lora", "lora_b8", "lora_aslr"}) for r in ranks}
    dep8_by_r = {r: _select(r, {"depin_cfisher_ip_b8"}) for r in ranks}
    dep16_r8 = _select(8, {"depin_cfisher_ip"})
    dep16_r16 = _select(16, {"depin_cfisher_ip_aslr"})

    for r in ranks:
        if len(lora_by_r[r]) != 3 or len(dep8_by_r[r]) != 3:
            raise ValueError(
                f"Expected 3 seeds for LoRA and Depin-IP (8x8) at r={r}, "
                f"got lora={len(lora_by_r[r])}, dep8={len(dep8_by_r[r])}"
            )
    if len(dep16_r8) != 3 or len(dep16_r16) != 3:
        raise ValueError(
            f"Expected 3 seeds for Depin-IP (16x16) at r=8/16, "
            f"got r8={len(dep16_r8)}, r16={len(dep16_r16)}"
        )

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4))
    fig.subplots_adjust(hspace=0.49, wspace=0.28, top=0.94, bottom=0.11, left=0.085, right=0.98)

    def _curve(by_r: dict[int, list[dict[str, Any]]], key: str, scale: float = 1.0):
        ms, ss = [], []
        for r in ranks:
            m, s, _ = _group_stats(by_r[r], key, scale=scale)
            ms.append(m)
            ss.append(s)
        return np.asarray(ms), np.asarray(ss)

    x_arr = np.asarray(ranks, dtype=np.float64)
    x_dep = x_arr * 0.97
    x_lora = x_arr * 1.03

    # Panel A: Final 4-Domain Merged Accuracy vs. Rank r
    ax_a = axes[0, 0]
    lm, ls = _curve(lora_by_r, "final_avg_acc", 100.0)
    dm, ds = _curve(dep8_by_r, "final_avg_acc", 100.0)
    d16_8m, d16_8s, _ = _group_stats(dep16_r8, "final_avg_acc", 100.0)
    d16_16m, d16_16s, _ = _group_stats(dep16_r16, "final_avg_acc", 100.0)

    ax_a.errorbar(
        x_dep,
        dm,
        yerr=ds,
        fmt="s-",
        linewidth=2.2,
        markersize=6.2,
        capsize=2.8,
        color=SCALING_PALETTE["depin_b8"],
        label="Depin-CF $8^2$*",
    )
    ax_a.errorbar(
        x_lora,
        lm,
        yerr=ls,
        fmt="o--",
        linewidth=1.9,
        markersize=5.8,
        capsize=2.8,
        color=SCALING_PALETTE["lora"],
        label="LoRA (* except $r=8^\\dagger$)",
    )
    ax_a.errorbar(
        [8.0 * 1.06],
        [d16_8m],
        yerr=[d16_8s],
        fmt="^",
        markersize=7.6,
        markerfacecolor="white",
        markeredgewidth=1.7,
        capsize=2.8,
        color=SCALING_PALETTE["depin_b16_aslr"],
        label="Depin-CF $16^2$ ($r=8^\\dagger$)",
    )
    ax_a.errorbar(
        [16.0 * 1.07],
        [d16_16m],
        yerr=[d16_16s],
        fmt="^",
        markersize=7.6,
        capsize=2.8,
        color=SCALING_PALETTE["depin_b16_aslr"],
        label="Depin-CF $16^2$ ($r=16^*$)",
    )
    ax_a.annotate(
        f"$r=4$ Depin-CF ({dm[1]:.1f}%) vs.\n$r=8$ LoRA ({lm[2]:.1f}%, $p=0.30$ n.s.)",
        xy=(x_dep[1], dm[1] + ds[1]),
        xytext=(1.85, 76.4),
        fontsize=8.4,
        fontweight="bold",
        color=SCALING_PALETTE["depin_b8"],
        arrowprops={"arrowstyle": "->", "color": SCALING_PALETTE["depin_b8"], "lw": 1.0},
    )
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(ranks)
    ax_a.set_xticklabels([pct_labels[r] for r in ranks], fontsize=8.4)
    ax_a.set_xlabel("Rank $r$ (% of 6.53B Adapted Params)", fontsize=8.6)
    ax_a.set_ylabel("Final 4-Domain Avg Acc (%, $\\uparrow$)", fontsize=8.8)
    ax_a.set_ylim(54.0, 81.8)
    ax_a.set_title("A. 4-Domain Accuracy Across 5 Octaves", fontsize=9.5)
    ax_a.legend(
        loc="lower center",
        ncol=2,
        frameon=True,
        fontsize=8.4,
        columnspacing=0.65,
        handletextpad=0.35,
    )

    # Panel B: Backward Transfer (BWT) vs. Rank r
    ax_b = axes[0, 1]
    lbm, lbs = _curve(lora_by_r, "backward_transfer", 100.0)
    dbm, dbs = _curve(dep8_by_r, "backward_transfer", 100.0)
    d16_8bm, d16_8bs, _ = _group_stats(dep16_r8, "backward_transfer", 100.0)
    d16_16bm, d16_16bs, _ = _group_stats(dep16_r16, "backward_transfer", 100.0)

    ax_b.axhline(0.0, color="#666666", linestyle=":", linewidth=1.1, alpha=0.7)
    ax_b.errorbar(
        x_dep,
        dbm,
        yerr=dbs,
        fmt="s-",
        linewidth=2.3,
        markersize=6.6,
        capsize=3.0,
        color=SCALING_PALETTE["depin_b8"],
        label="Depin-CF ($8\\times 8$)",
    )
    ax_b.errorbar(
        x_lora,
        lbm,
        yerr=lbs,
        fmt="o--",
        linewidth=2.0,
        markersize=6.1,
        capsize=3.0,
        color=SCALING_PALETTE["lora"],
        label="LoRA",
    )
    ax_b.plot(
        [8.0 * 1.06, 16.0 * 1.07],
        [d16_8bm, d16_16bm],
        linestyle=":",
        linewidth=1.6,
        color=SCALING_PALETTE["depin_b16_aslr"],
        label="Depin-CF ($16\\times 16$: $r=8^\\dagger \\to 16^*$)",
    )
    ax_b.errorbar(
        [8.0 * 1.06],
        [d16_8bm],
        yerr=[d16_8bs],
        fmt="^",
        markersize=8.2,
        markerfacecolor="white",
        markeredgewidth=1.8,
        capsize=3.0,
        color=SCALING_PALETTE["depin_b16_aslr"],
        zorder=5,
    )
    ax_b.errorbar(
        [16.0 * 1.07],
        [d16_16bm],
        yerr=[d16_16bs],
        fmt="^",
        markersize=8.2,
        capsize=3.0,
        color=SCALING_PALETTE["depin_b16_aslr"],
        zorder=5,
    )
    ax_b.annotate(
        "$\\eta_{\\mathrm{rect}}$: 0.57–0.59 $\\to$ 1.14–1.19\n($r=8^\\dagger \\to 16^*$, +ASLR; $p=0.008$)",
        xy=(16.0 * 1.07, d16_16bm - d16_16bs - 0.15),
        xytext=(13.8, -12.8),
        ha="center",
        fontsize=8.4,
        color=SCALING_PALETTE["depin_b16_text"],
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
        },
        arrowprops={"arrowstyle": "->", "color": SCALING_PALETTE["depin_b16_text"], "lw": 1.0},
    )
    ax_b.annotate(
        "$r=2$ LoRA knee\n($-11.3$ pp)",
        xy=(x_lora[0], lbm[0]),
        xytext=(2.35, -14.7),
        ha="left",
        fontsize=8.4,
        color=SCALING_PALETTE["lora_text"],
        bbox={
            "boxstyle": "round,pad=0.12",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
        },
        arrowprops={"arrowstyle": "->", "color": SCALING_PALETTE["lora_text"], "lw": 1.0},
    )
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(ranks)
    ax_b.set_xticklabels([pct_labels[r] for r in ranks], fontsize=8.4)
    ax_b.set_xlabel("Rank $r$ (% of 6.53B Adapted Params)", fontsize=8.6)
    ax_b.set_ylabel("Backward Transfer BWT (pp, $\\to 0$ better)", fontsize=8.8)
    ax_b.set_ylim(-16.4, 5.8)
    ax_b.set_title("B. Backward Transfer & Coverage+ASLR Shift", fontsize=9.3)
    ax_b.legend(
        loc="upper center",
        frameon=True,
        ncol=2,
        fontsize=8.4,
        columnspacing=0.6,
        handletextpad=0.35,
    )

    # Panel C: WikiText-2 Perplexity Drift vs. Rank r
    ax_c = axes[1, 0]
    lpm, lps = _curve(lora_by_r, "final_wikitext_ppl", 1.0)
    dpm, dps = _curve(dep8_by_r, "final_wikitext_ppl", 1.0)
    d16_8pm, d16_8ps, _ = _group_stats(dep16_r8, "final_wikitext_ppl", 1.0)
    d16_16pm, d16_16ps, _ = _group_stats(dep16_r16, "final_wikitext_ppl", 1.0)

    ax_c.axhline(
        base_ppl,
        color=SCALING_PALETTE["base"],
        linestyle="--",
        linewidth=1.2,
        label=f"Base ({base_ppl:.2f})",
    )
    ax_c.errorbar(
        x_dep,
        dpm,
        yerr=dps,
        fmt="s-",
        linewidth=2.2,
        markersize=6.2,
        capsize=2.8,
        color=SCALING_PALETTE["depin_b8"],
        label="Depin-CF $8^2$ (+0.07–0.28)",
    )
    ax_c.errorbar(
        x_lora,
        lpm,
        yerr=lps,
        fmt="o--",
        linewidth=1.9,
        markersize=5.8,
        capsize=2.8,
        color=SCALING_PALETTE["lora"],
        label="LoRA (+0.50–1.58)",
    )
    ax_c.errorbar(
        [8.0 * 1.06],
        [d16_8pm],
        yerr=[d16_8ps],
        fmt="^",
        markersize=7.6,
        markerfacecolor="white",
        markeredgewidth=1.7,
        capsize=2.8,
        color=SCALING_PALETTE["depin_b16_aslr"],
        label="$16^2$ ($r=8^\\dagger$)",
    )
    ax_c.errorbar(
        [16.0 * 1.07],
        [d16_16pm],
        yerr=[d16_16ps],
        fmt="^",
        markersize=7.6,
        capsize=2.8,
        color=SCALING_PALETTE["depin_b16_aslr"],
        label="$16^2$ ($r=16^*$)",
    )
    ax_c.text(
        9.5,
        10.78,
        "$p \\leq 0.0135$ at\nall 5 octaves",
        fontsize=8.5,
        fontweight="bold",
        color=SCALING_PALETTE["depin_b8"],
    )
    ax_c.set_xscale("log", base=2)
    ax_c.set_xticks(ranks)
    ax_c.set_xticklabels([pct_labels[r] for r in ranks], fontsize=8.4)
    ax_c.set_xlabel("Rank $r$ (% of 6.53B Adapted Params)", fontsize=8.6)
    ax_c.set_ylabel("WikiText-2 Perplexity ($\\downarrow$)", fontsize=8.8)
    ax_c.set_ylim(10.1, 13.75)
    ax_c.set_title("C. Perplexity Drift After 4 Merges", fontsize=9.5)
    ax_c.legend(
        loc="upper center",
        frameon=True,
        ncol=2,
        fontsize=8.4,
        columnspacing=0.55,
        handletextpad=0.30,
    )

    # Panel D: Public MMLU & GSM8K Across ALL 5 Octaves (consistent colors & ASLR triangles)
    ax_d = axes[1, 1]
    lmm, lms = _curve(lora_by_r, "final_mmlu_acc", 100.0)
    dmm, dms = _curve(dep8_by_r, "final_mmlu_acc", 100.0)
    lgm, lgs = _curve(lora_by_r, "final_gsm8k_acc", 100.0)
    dgm, dgs = _curve(dep8_by_r, "final_gsm8k_acc", 100.0)
    d16_8mm, d16_8ms, _ = _group_stats(dep16_r8, "final_mmlu_acc", 100.0)
    d16_16mm, d16_16ms, _ = _group_stats(dep16_r16, "final_mmlu_acc", 100.0)
    d16_8gm, d16_8gs, _ = _group_stats(dep16_r8, "final_gsm8k_acc", 100.0)
    d16_16gm, d16_16gs, _ = _group_stats(dep16_r16, "final_gsm8k_acc", 100.0)

    ax_d.axhline(base_gsm, color="#117733", linestyle=":", linewidth=1.1, alpha=0.7)
    ax_d.axhline(base_mmlu, color="#555555", linestyle=":", linewidth=1.1, alpha=0.7)
    ax_d.errorbar(
        x_dep,
        dgm,
        yerr=dgs,
        fmt="s-",
        linewidth=2.0,
        markersize=6.0,
        capsize=2.8,
        color="#117733",
        label="GSM8K: Depin-CF $8^2$",
    )
    ax_d.errorbar(
        x_dep,
        dmm,
        yerr=dms,
        fmt="s--",
        linewidth=1.8,
        markersize=5.8,
        markerfacecolor="white",
        markeredgewidth=1.5,
        capsize=2.8,
        color="#117733",
        label="MMLU: Depin-CF $8^2$",
    )
    ax_d.errorbar(
        x_lora,
        lgm,
        yerr=lgs,
        fmt="o-",
        linewidth=1.8,
        markersize=5.6,
        capsize=2.8,
        color="#CC79A7",
        label="GSM8K: LoRA",
    )
    ax_d.errorbar(
        x_lora,
        lmm,
        yerr=lms,
        fmt="o:",
        linewidth=1.6,
        markersize=5.5,
        markerfacecolor="white",
        markeredgewidth=1.4,
        capsize=2.8,
        color="#CC79A7",
        label="MMLU: LoRA",
    )
    ax_d.errorbar(
        [8.0 * 1.07],
        [d16_8gm],
        yerr=[d16_8gs],
        fmt="^",
        markersize=7.0,
        color="#44AA66",
        capsize=2.4,
        markerfacecolor="white",
        markeredgewidth=1.6,
        label="GSM8K $16^2$ ($r=8^\\dagger$)",
    )
    ax_d.errorbar(
        [8.0 * 1.07],
        [d16_8mm],
        yerr=[d16_8ms],
        fmt="D",
        markersize=6.2,
        color="#44AA66",
        capsize=2.4,
        markerfacecolor="white",
        markeredgewidth=1.6,
        label="MMLU $16^2$ ($r=8^\\dagger$)",
    )
    ax_d.errorbar(
        [16.0 * 1.07],
        [d16_16gm],
        yerr=[d16_16gs],
        fmt="^",
        markersize=7.0,
        color="#44AA66",
        capsize=2.4,
        label="GSM8K $16^2$ ($r=16^*$)",
    )
    ax_d.errorbar(
        [16.0 * 1.07],
        [d16_16mm],
        yerr=[d16_16ms],
        fmt="D",
        markersize=6.2,
        color="#44AA66",
        capsize=2.4,
        label="MMLU $16^2$ ($r=16^*$)",
    )
    ax_d.text(
        1.92,
        83.2,
        f"Base GSM8K {base_gsm:.0f}%",
        ha="left",
        fontsize=8.4,
        color="#117733",
        bbox={
            "boxstyle": "round,pad=0.10",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.85,
        },
    )
    ax_d.text(
        8.6,
        59.8,
        f"Base MMLU {base_mmlu:.1f}%",
        ha="left",
        fontsize=8.4,
        color="#444444",
        bbox={
            "boxstyle": "round,pad=0.10",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.85,
        },
    )
    ax_d.set_xscale("log", base=2)
    ax_d.set_xticks(ranks)
    ax_d.set_xticklabels([pct_labels[r] for r in ranks], fontsize=8.4)
    ax_d.set_xlabel("Rank $r$ (% of 6.53B Adapted Params)", fontsize=8.6)
    ax_d.set_ylabel("Zero-Replay Accuracy (%, $\\uparrow$)", fontsize=8.8)
    ax_d.set_ylim(31.0, 88.5)
    ax_d.set_title("D. Public MMLU & GSM8K (All 5 Octaves)", fontsize=9.4)
    ax_d.legend(
        loc="lower right",
        frameon=True,
        ncol=2,
        fontsize=8.4,
        columnspacing=0.45,
        handletextpad=0.25,
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / "fig12_5octave_7b_scaling.png"
    pdf_path = figures_dir / "fig12_5octave_7b_scaling.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved Figure 12 -> {png_path} & {pdf_path}", flush=True)
    return png_path, pdf_path


def plot_fig13_8stage_lifelong(results_root: Path, figures_dir: Path) -> tuple[Path, Path] | None:
    """Render Paper Fig. 10 (fig13): 8-stage continual merging & vein precipitation."""
    b2_dir = results_root / "b2_8stage"
    runs_path = b2_dir / "continual_8stage_runs.jsonl"
    if not runs_path.exists():
        print(f"Skipping Figure 13 (missing {runs_path})", flush=True)
        return None

    _configure_style()
    runs = _load_jsonl(runs_path)
    if not runs:
        print(f"Skipping Figure 13 (empty {runs_path})", flush=True)
        return None

    methods = [m for m in LIFELONG_ORDER if any(r["method"] == m for r in runs)]
    n_stages = len(runs[0]["stages"])
    sx = np.arange(1, n_stages + 1)
    short_stage = [f"T{i}" for i in range(1, n_stages + 1)]
    base_metrics = runs[0].get("base_metrics", {})
    base_ppl = float(base_metrics.get("wikitext_ppl", 10.315))
    base_mmlu = float(base_metrics.get("mmlu_acc", 0.640)) * 100.0
    base_gsm = float(base_metrics.get("gsm8k_acc", 0.730)) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4))
    fig.subplots_adjust(hspace=0.46, wspace=0.28, top=0.94, bottom=0.10, left=0.085, right=0.98)

    # Panel A: Cumulative Seen-Domains AvgAcc across T1..T8
    ax_a = axes[0, 0]
    for m in methods:
        recs = sorted([r for r in runs if r["method"] == m], key=lambda x: int(x["seed"]))
        curves = np.asarray(
            [
                [float(sr["seen_domains_avg_acc"]) * 100.0 for sr in r["stage_records"]]
                for r in recs
            ],
            dtype=np.float64,
        )
        mc, sc = np.mean(curves, axis=0), np.std(curves, axis=0)
        ls = "--" if m == "depin_vein_b8" else "-"
        mfc = "white" if m == "depin_vein_b8" else LIFELONG_PALETTE[m]
        lw = 2.4 if m in ("depin_global_b8", "depin_vein_b8") else 1.9
        ax_a.plot(
            sx,
            mc,
            marker=LIFELONG_MARKERS[m],
            markerfacecolor=mfc,
            markeredgewidth=1.6,
            linestyle=ls,
            linewidth=lw,
            markersize=6.2,
            color=LIFELONG_PALETTE[m],
            label=f"{LIFELONG_LABELS[m]} (T8: {mc[-1]:.1f}%)",
        )
        ax_a.fill_between(sx, mc - sc, mc + sc, color=LIFELONG_PALETTE[m], alpha=0.12)
    ax_a.set_xticks(sx)
    ax_a.set_xticklabels(short_stage)
    ax_a.set_xlabel("Continual Stage")
    ax_a.set_ylabel("Seen-Domain Avg Acc (%, $\\uparrow$)")
    ax_a.set_ylim(22.0, 113.5)
    ax_a.set_title("A. Seen-Domain Accuracy ($T_1 \\to T_8$)")
    ax_a.legend(loc="upper right", frameon=True, fontsize=8.4)

    # Panel B: Cross-Stage Active Tile Collision Rate (T2..T8)
    ax_b = axes[0, 1]
    sparse_methods = [m for m in methods if m != "lora"]
    cx = np.arange(2, n_stages + 1)
    for m in sparse_methods:
        recs = sorted([r for r in runs if r["method"] == m], key=lambda x: int(x["seed"]))
        curves = np.asarray(
            [
                [
                    float(sr["tile_collision_rate"]) * 100.0
                    for sr in r["stage_records"][1:]
                    if sr.get("tile_collision_rate") is not None
                ]
                for r in recs
            ],
            dtype=np.float64,
        )
        if curves.shape[1] != len(cx):
            continue
        mc, sc = np.mean(curves, axis=0), np.std(curves, axis=0)
        ls = "--" if m == "depin_vein_b8" else "-"
        mfc = "white" if m == "depin_vein_b8" else LIFELONG_PALETTE[m]
        ax_b.plot(
            cx,
            mc,
            marker=LIFELONG_MARKERS[m],
            markerfacecolor=mfc,
            markeredgewidth=1.6,
            linestyle=ls,
            linewidth=2.3,
            markersize=6.5,
            color=LIFELONG_PALETTE[m],
            label=f"{LIFELONG_LABELS[m]} (mean: {np.mean(mc):.1f}%)",
        )
        ax_b.fill_between(cx, mc - sc, mc + sc, color=LIFELONG_PALETTE[m], alpha=0.12)
    ax_b.set_xticks(cx)
    ax_b.set_xticklabels(short_stage[1:])
    ax_b.set_xlabel("Continual Stage (vs. Prior Union)")
    ax_b.set_ylabel("Tile Collision Rate (%, $\\downarrow$)")
    ax_b.set_ylim(-2.5, 62.5)
    ax_b.set_title("B. Cross-Stage Active Tile Overlap ($T_2 \\to T_8$)")
    ax_b.legend(loc="center left", bbox_to_anchor=(0.14, 0.42), frameon=True, fontsize=8.4)

    # Panel C: WikiText-2 PPL Trajectory Across T1..T8
    ax_c = axes[1, 0]
    c_short = {
        "lora": "LoRA",
        "rosa_hybrid_b8": "RoSA",
        "depin_global_b8": "Global",
        "depin_vein_b8": "Vein",
    }
    ax_c.axhline(
        base_ppl,
        color="#555555",
        linestyle=":",
        linewidth=1.2,
        label=f"Base ({base_ppl:.2f})",
    )
    for m in methods:
        recs = sorted([r for r in runs if r["method"] == m], key=lambda x: int(x["seed"]))
        curves = np.asarray(
            [[float(sr["wikitext_ppl"]) for sr in r["stage_records"]] for r in recs],
            dtype=np.float64,
        )
        mc, sc = np.mean(curves, axis=0), np.std(curves, axis=0)
        ls = "--" if m == "depin_vein_b8" else "-"
        mfc = "white" if m == "depin_vein_b8" else LIFELONG_PALETTE[m]
        lw = 2.4 if m in ("depin_global_b8", "depin_vein_b8") else 1.9
        ax_c.plot(
            sx,
            mc,
            marker=LIFELONG_MARKERS[m],
            markerfacecolor=mfc,
            markeredgewidth=1.6,
            linestyle=ls,
            linewidth=lw,
            markersize=6.2,
            color=LIFELONG_PALETTE[m],
            label=f"{c_short[m]} ({mc[-1]:.2f})",
        )
        ax_c.fill_between(sx, mc - sc, mc + sc, color=LIFELONG_PALETTE[m], alpha=0.12)
    ax_c.set_xticks(sx)
    ax_c.set_xticklabels(short_stage)
    ax_c.set_xlabel("Continual Stage")
    ax_c.set_ylabel("WikiText-2 Perplexity ($\\downarrow$)")
    ax_c.set_ylim(9.85, 29.0)
    ax_c.set_title("C. Perplexity Drift Across 8 Merges")
    ax_c.legend(
        loc="upper left",
        frameon=True,
        fontsize=8.4,
        handlelength=1.2,
        handletextpad=0.35,
        labelspacing=0.22,
    )

    ax_ci = ax_c.inset_axes([0.55, 0.61, 0.43, 0.34])
    ax_ci.axhline(base_ppl, color="#555555", linestyle=":", linewidth=1.0)
    for m in ("lora", "depin_global_b8", "depin_vein_b8"):
        recs = sorted([r for r in runs if r["method"] == m], key=lambda x: int(x["seed"]))
        curves = np.asarray(
            [[float(sr["wikitext_ppl"]) for sr in r["stage_records"]] for r in recs],
            dtype=np.float64,
        )
        mc = np.mean(curves, axis=0)
        ls = "--" if m == "depin_vein_b8" else "-"
        mfc = "white" if m == "depin_vein_b8" else LIFELONG_PALETTE[m]
        ax_ci.plot(
            sx,
            mc,
            marker=LIFELONG_MARKERS[m],
            markerfacecolor=mfc,
            markeredgewidth=1.2,
            markersize=4.0,
            linestyle=ls,
            linewidth=1.6,
            color=LIFELONG_PALETTE[m],
        )
    ax_ci.set_ylim(10.20, 11.35)
    ax_ci.set_xticks([1, 4, 8])
    ax_ci.set_xticklabels(["T1", "T4", "T8"], fontsize=8.4)
    ax_ci.tick_params(axis="y", labelsize=8.4)
    ax_ci.text(
        0.04,
        0.93,
        "Zoom: 10.2–11.35",
        transform=ax_ci.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color="#333333",
    )
    ax_ci.grid(True, color="#EAEAEA", linewidth=0.5)

    # Panel D: Final 8-Domain Accuracy vs. Backward Transfer
    ax_d = axes[1, 1]
    label_pos = {
        "lora": (-41.0, 29.5, "center"),
        "rosa_hybrid_b8": (-52.0, 44.5, "center"),
        "depin_global_b8": (-26.0, 62.5, "right"),
        "depin_vein_b8": (-35.0, 49.0, "right"),
    }
    for m in methods:
        recs = sorted([r for r in runs if r["method"] == m], key=lambda x: int(x["seed"]))
        xm, xs, _ = _group_stats(recs, "backward_transfer", 100.0)
        ym, ys, _ = _group_stats(recs, "final_avg_acc", 100.0)
        mm, _, _ = _group_stats(recs, "final_mmlu_acc", 100.0)
        gm, _, _ = _group_stats(recs, "final_gsm8k_acc", 100.0)
        mfc = "white" if m == "depin_vein_b8" else LIFELONG_PALETTE[m]
        ax_d.errorbar(
            xm,
            ym,
            xerr=xs,
            yerr=ys,
            fmt=LIFELONG_MARKERS[m],
            markerfacecolor=mfc,
            markeredgewidth=1.6,
            markersize=8.5,
            color=LIFELONG_PALETTE[m],
            ecolor=LIFELONG_PALETTE[m],
            elinewidth=1.6,
            capsize=3.5,
        )
        tx, ty, ha_a = label_pos[m]
        short_lbl = LIFELONG_LABELS[m].replace(" ($8\\times 8$)", "")
        ax_d.annotate(
            f"{short_lbl}\n({mm:.1f} / {gm:.1f})",
            xy=(xm, ym),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha_a,
            va="center",
            fontsize=8.4,
            fontweight="bold" if m in ("depin_global_b8", "depin_vein_b8") else "normal",
            color=LIFELONG_TEXT[m],
            arrowprops={"arrowstyle": "->", "color": LIFELONG_TEXT[m], "lw": 0.9, "alpha": 0.85},
        )
    ax_d.set_xlabel("Backward Transfer BWT (pp, $\\to 0$ better)")
    ax_d.set_ylabel("Final 8-Domain Avg Acc (%, $\\uparrow$)")
    ax_d.set_xlim(-62.0, -14.0)
    ax_d.set_ylim(24.0, 68.0)
    ax_d.set_title(
        f"D. Avg Acc vs. BWT (MMLU/GSM8K %, Base {base_mmlu:.0f}/{base_gsm:.0f})", fontsize=9.0
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / "fig13_8stage_lifelong_vein.png"
    pdf_path = figures_dir / "fig13_8stage_lifelong_vein.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved Figure 13 -> {png_path} & {pdf_path}", flush=True)
    return png_path, pdf_path


def plot_fig14_mistral7b_generalization(
    results_root: Path,
    figures_dir: Path,
) -> tuple[Path, Path]:
    """Render Paper Fig. 11 (fig14): Qwen2.5-7B vs Mistral-7B-v0.3 generalization."""
    _configure_style()
    qwen_sum_path = results_root / "out" / "continual_7b_summary.json"
    mis_sum_path = results_root / "mistral7b_h12" / "continual_7b_summary.json"
    mis_calib_path = results_root / "mistral7b_h12" / "lr_calibration_7b.json"
    mis_runs_path = results_root / "mistral7b_h12" / "continual_7b_runs.jsonl"
    for p in (qwen_sum_path, mis_sum_path, mis_calib_path, mis_runs_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing Mistral plotting artifact: {p}")

    qwen_track = json.loads(qwen_sum_path.read_text(encoding="utf-8"))["tracks"][
        "Qwen2.5-7B_bf16_r8"
    ]
    mis_track = json.loads(mis_sum_path.read_text(encoding="utf-8"))["tracks"][
        "Mistral-7B-v0.3_bf16_r8"
    ]
    mis_calib = json.loads(mis_calib_path.read_text(encoding="utf-8"))["Mistral-7B-v0.3_bf16_r8"][
        "grid_scores"
    ]
    mis_runs = _load_jsonl(mis_runs_path)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.45))
    fig.subplots_adjust(hspace=0.46, wspace=0.28, top=0.94, bottom=0.10, left=0.085, right=0.98)

    # Panel A: Cross-Architecture 7B Continual Accuracy (neutral architecture colors)
    ax_a = axes[0, 0]
    cats = [
        "LoRA\n($r=8$)",
        "RoSA\n($8\\times 8$)",
        "Depin-CF\n($16\\times 16$)",
        "Depin-CF\n($8\\times 8$)",
    ]
    qwen_keys = ["lora", "rosa_hybrid_b8", "depin_cfisher_ip", "depin_cfisher_ip_b8"]
    mis_keys = ["lora_aslr", "rosa_hybrid_b8", "depin_cfisher_ip_aslr", "depin_cfisher_ip_b8"]
    qwen_dagger = [True, False, True, False]
    x = np.arange(len(cats), dtype=np.float64)
    w = 0.37

    qm = [float(qwen_track["methods"][k]["final_avg_acc_mean"]) * 100.0 for k in qwen_keys]
    qs = [float(qwen_track["methods"][k]["final_avg_acc_std"]) * 100.0 for k in qwen_keys]
    mm = [float(mis_track["methods"][k]["final_avg_acc_mean"]) * 100.0 for k in mis_keys]
    ms = [float(mis_track["methods"][k]["final_avg_acc_std"]) * 100.0 for k in mis_keys]

    b1 = ax_a.bar(
        x - w / 2,
        qm,
        w,
        yerr=qs,
        capsize=3.0,
        color="#3B5B7D",
        alpha=0.90,
        edgecolor="#222222",
        linewidth=0.6,
        label="Qwen2.5-7B (L4; $B_{\\mathrm{crit,rect}}$=9.14–9.51; $^\\dagger$non-ASLR)",
    )
    b2 = ax_a.bar(
        x + w / 2,
        mm,
        w,
        yerr=ms,
        capsize=3.0,
        color="#A6611A",
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.6,
        label="Mistral-7B (4080S; $B_{\\mathrm{crit,rect}}$=10.00–10.29)",
    )
    for bar, val, err, dag in zip(b1, qm, qs, qwen_dagger, strict=True):
        sfx = "$^\\dagger$" if dag else ""
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            val + err + 1.5,
            f"{val:.1f}{sfx}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color="#263C54",
            fontweight="bold",
        )
    for bar, val, err in zip(b2, mm, ms, strict=True):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            val + err + 1.5,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color="#754310",
            fontweight="bold",
        )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=8.4)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_ylabel("Final 4-Domain Avg Acc (%, $\\uparrow$)")
    ax_a.set_ylim(0.0, 106.0)
    ax_a.set_title("A. Cross-Architecture 4-Domain Accuracy", fontsize=9.4)
    ax_a.legend(loc="upper center", frameon=True, fontsize=8.4)

    # Panel B: Mistral-7B-v0.3 Stage-1 SQL Retention Across T1 -> T4 (true delta SQL!)
    ax_b = axes[0, 1]
    stage_x = np.arange(4, dtype=np.float64)
    stage_lbls = ["T1\n(SQL)", "T2\n(+Clin.)", "T3\n(+API)", "T4\n(+Titan)"]
    ax_b.axhline(
        83.75,
        color="#555555",
        linestyle=":",
        linewidth=1.3,
        label="112-tok SQL ceiling (83.8%)",
    )
    mis_styles = [
        ("lora_aslr", "LoRA ($r=8$)", "#CC79A7", "o", "--", -0.05, 7.2, 5),
        ("rosa_hybrid_b8", "RoSA ($8\\times 8$)", "#E69F00", "v", ":", 0.0, 6.6, 2),
        ("depin_cfisher_ip_aslr", "Depin-CF ($16\\times 16$)", "#44AA66", "^", "-.", 0.0, 6.8, 6),
        ("depin_cfisher_ip_b8", "Depin-CF ($8\\times 8$)", "#117733", "s", "-", 0.05, 5.8, 7),
    ]
    for m_key, lbl, color, marker, ls, xj, msz, zo in mis_styles:
        recs = sorted([r for r in mis_runs if r["method"] == m_key], key=lambda z: int(z["seed"]))
        curves = np.asarray(
            [[row[0] * 100.0 for row in r["acc_matrix"]] for r in recs], dtype=np.float64
        )
        mc = np.mean(curves, axis=0)
        sc = np.std(curves, axis=0)
        dsql = float(mc[-1] - mc[0])
        mfc = "white" if m_key == "depin_cfisher_ip_aslr" else color
        lw = 2.2 if m_key == "depin_cfisher_ip_b8" else 1.8
        ax_b.plot(
            stage_x + xj,
            mc,
            linestyle=ls,
            marker=marker,
            markerfacecolor=mfc,
            markeredgewidth=1.5,
            markersize=msz,
            linewidth=lw,
            color=color,
            label=f"{lbl} ($\\Delta$SQL ${dsql:+.1f}$ pp)",
            zorder=zo,
        )
        ax_b.fill_between(
            stage_x, np.clip(mc - sc, 0, 100), np.clip(mc + sc, 0, 100), color=color, alpha=0.10
        )
    ax_b.set_xticks(stage_x)
    ax_b.set_xticklabels(stage_lbls)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Stage-1 SQL Exact-Match (%, $\\uparrow$)")
    ax_b.set_ylim(-5.0, 102.0)
    ax_b.set_title("B. Mistral-7B Stage-1 SQL Retention", fontsize=9.4)
    ax_b.legend(loc="center left", bbox_to_anchor=(0.01, 0.34), frameon=True, fontsize=8.4)

    # Panel C: Mistral-7B-v0.3 Zero-Replay Public & Decimal Math Retention vs. Base
    ax_c = axes[1, 0]
    base_m = mis_track["base_metrics"]
    b_mmlu = float(base_m["mmlu_acc"]) * 100.0
    b_gsm = float(base_m["gsm8k_acc"]) * 100.0
    b_math = float(base_m["math_retention_acc"]) * 100.0
    groups = ["MMLU\n(5-shot)", "GSM8K\n(4-shot)", "Decimal\nMath"]
    gx = np.arange(len(groups), dtype=np.float64)
    bw = 0.20
    short_c_leg = {
        "lora_aslr": "LoRA ($r=8$)",
        "rosa_hybrid_b8": "RoSA ($8^2$)",
        "depin_cfisher_ip_aslr": "Depin ($16^2$)",
        "depin_cfisher_ip_b8": "Depin ($8^2$)",
    }
    for idx, (m_key, _, color, _, _, _, _, _) in enumerate(mis_styles):
        m_info = mis_track["methods"][m_key]
        vals = [
            float(m_info["mmlu_mean"]) * 100.0,
            float(m_info["gsm8k_mean"]) * 100.0,
            float(m_info["math_ret_mean"]) * 100.0,
        ]
        errs = [
            float(m_info["mmlu_std"]) * 100.0,
            float(m_info["gsm8k_std"]) * 100.0,
            float(m_info["math_ret_std"]) * 100.0,
        ]
        offset = (idx - 1.5) * bw
        hatch = "//" if m_key == "depin_cfisher_ip_aslr" else ""
        bars = ax_c.bar(
            gx + offset,
            vals,
            bw,
            yerr=errs,
            capsize=2.5,
            color=color,
            hatch=hatch,
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.5,
            label=short_c_leg[m_key],
        )
        for bar, v, e in zip(bars, vals, errs, strict=True):
            y_lbl = v + e + 1.2
            ax_c.text(
                bar.get_x() + bar.get_width() / 2,
                y_lbl,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                rotation=90,
                fontweight="bold",
                color="#222222",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.15},
            )
    for gi, base_v in enumerate((b_mmlu, b_gsm, b_math)):
        ax_c.plot(
            [gi - 0.45, gi + 0.45],
            [base_v, base_v],
            color="#333333",
            linestyle="--",
            linewidth=1.3,
            label="Frozen Base" if gi == 0 else None,
        )
    ax_c.set_xticks(gx)
    ax_c.set_xticklabels(groups, fontsize=8.4)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Zero-Replay Accuracy (%, $\\uparrow$)")
    ax_c.set_ylim(0.0, 138.0)
    ax_c.set_title("C. Mistral-7B Public & Decimal Math Retention", fontsize=9.1)
    ax_c.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.995),
        frameon=True,
        fontsize=8.4,
        ncol=2,
        columnspacing=0.45,
        handletextpad=0.3,
    )

    # Panel D: Stage-1 Post-Merge Anchor NLL Drift vs. LR + Non-Occluding PPL Box
    ax_d = axes[1, 1]
    lr_strs = ["1e-04", "3e-04", "1e-03", "3e-03"]
    lr_vals = np.asarray([1e-4, 3e-4, 1e-3, 3e-3], dtype=np.float64)
    calib_styles = [
        ("lora_aslr", "LoRA ($r=8$)", "#CC79A7", "o", "--"),
        ("rosa_hybrid_b8_aslr", "RoSA ($8^2$)", "#E69F00", "v", ":"),
        ("depin_cfisher_ip_aslr", "Depin ($16^2$)", "#44AA66", "^", "-."),
        ("depin_cfisher_ip_b8_aslr", "Depin ($8^2$)", "#117733", "s", "-"),
    ]
    for x_mult, (c_key, lbl, color, marker, ls) in zip(
        (0.955, 0.985, 1.015, 1.045), calib_styles, strict=True
    ):
        y_nll = [float(mis_calib[c_key][lr_s]["anchor_nll"]) for lr_s in lr_strs]
        mfc = "white" if c_key == "depin_cfisher_ip_aslr" else color
        lw = 2.3 if c_key == "depin_cfisher_ip_b8_aslr" else 1.8
        ax_d.plot(
            lr_vals * x_mult,
            y_nll,
            linestyle=ls,
            marker=marker,
            markerfacecolor=mfc,
            markeredgewidth=1.6,
            markersize=6.6,
            linewidth=lw,
            color=color,
            label=lbl,
        )
    ax_d.set_xscale("log")
    ax_d.set_xticks(lr_vals)
    ax_d.set_xticklabels(
        ["$10^{-4}$\n(ASLR)", "$3\\times 10^{-4}$", "$10^{-3}$", "$3\\times 10^{-3}$"]
    )
    ax_d.set_ylabel("Stage-1 Anchor NLL ($n=1$, $\\downarrow$)")
    ax_d.set_xlabel("Learning Rate (Universal Prior Anchors)")
    ax_d.set_ylim(0.6, 21.8)
    ax_d.set_title("D. Anchor Drift ($n=1$) & Post-Merge PPL ($n=3$)", fontsize=9.1)
    ax_d.legend(
        loc="upper left",
        frameon=True,
        fontsize=8.4,
        ncol=1,
        handlelength=1.4,
        handletextpad=0.35,
        labelspacing=0.22,
    )

    base_ppl = float(base_m["wikitext_ppl"])
    p_b8 = float(mis_track["paired_tests"]["depin_cfisher_ip_b8_vs_lora_aslr_wiki_ppl"]["p_ttest"])
    p_b16 = float(
        mis_track["paired_tests"]["depin_cfisher_ip_aslr_vs_lora_aslr_wiki_ppl"]["p_ttest"]
    )
    mb8 = mis_track["methods"]["depin_cfisher_ip_b8"]
    mb16 = mis_track["methods"]["depin_cfisher_ip_aslr"]
    mlo = mis_track["methods"]["lora_aslr"]
    mro = mis_track["methods"]["rosa_hybrid_b8"]
    ppl_lines = [
        f"PPL ($n=3$, mean$\\pm$SD, Base {base_ppl:.2f}):",
        f"Dep $8^2$: {mb8['wiki_ppl_mean']:.2f}$\\pm${mb8['wiki_ppl_std']:.2f} ($p$={p_b8:.3f})",
        f"Dep $16^2$: {mb16['wiki_ppl_mean']:.2f}$\\pm${mb16['wiki_ppl_std']:.2f} ($p$={p_b16:.3f})",
        f"LoRA: {mlo['wiki_ppl_mean']:.2f}$\\pm${mlo['wiki_ppl_std']:.2f} (ref.)",
        f"RoSA $8^2$: {mro['wiki_ppl_mean']:.0f}$\\pm${mro['wiki_ppl_std']:.0f}",
    ]
    ax_d.text(
        0.985,
        0.81,
        "\n".join(ppl_lines),
        transform=ax_d.transAxes,
        va="center",
        ha="right",
        fontsize=8.4,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#FFFDF7",
            "edgecolor": "#CCCCCC",
            "lw": 0.8,
        },
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / "fig14_mistral7b_generalization.png"
    pdf_path = figures_dir / "fig14_mistral7b_generalization.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved Figure 14 -> {png_path} & {pdf_path}", flush=True)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Paper Figs. 10, 11 & 12")
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase3_7b"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--only-fig12", action="store_true")
    parser.add_argument("--only-fig13", action="store_true")
    parser.add_argument("--only-fig14", action="store_true")
    args = parser.parse_args()

    any_only = args.only_fig12 or args.only_fig13 or args.only_fig14
    if not any_only or args.only_fig12:
        plot_fig12_5octave_scaling(args.results_dir, args.figures_dir)
    if not any_only or args.only_fig13:
        plot_fig13_8stage_lifelong(args.results_dir, args.figures_dir)
    if not any_only or args.only_fig14:
        plot_fig14_mistral7b_generalization(args.results_dir, args.figures_dir)


if __name__ == "__main__":
    main()
