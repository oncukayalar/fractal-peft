"""Generate publication-grade figures (300 DPI PNG + PDF) for Fractal-PEFT."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_fractal_peft"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from fractal_peft.ip_kernels import (
    CANONICAL_F_VALUES,
    DEFAULT_FIELD_BIAS,
    box_count_df_numba,
    generate_exact_k_ip_mask,
    run_inertial_ip_breakthrough,
)
from fractal_peft.metrics import spanning_metrics

# Okabe-Ito colorblind-safe publication palette
PALETTE = {
    "fractal_ip": "#0072B2",  # Blue
    "fractal_ip_grad": "#56B4E9",  # Sky blue
    "fractal_ip_permuted": "#E69F00",  # Orange
    "fisher_ip": "#009E73",  # Bluish green
    "fisher_ip_grad": "#117733",  # Dark green
    "fisher_topk": "#D55E00",  # Vermillion
    "random_sparse": "#7F7F7F",  # Gray
    "lora": "#CC79A7",  # Reddish purple
    "full_ft": "#111111",  # Near-black
    "repulsive_fractal_ip": "#332288",  # Indigo
    "depin_fractal_ip": "#4477AA",  # Steel blue
    "contrastive_fisher_topk": "#EE7733",  # Warm orange
    "contrastive_fisher_ip": "#009988",  # Teal
    "depin_cfisher_ip": "#117733",  # Forest green
    "hybrid_lora_cfisher": "#882255",  # Wine / magenta
}

TASK_TITLES = {
    "symbolic": "Symbolic Routing (New-Rule Acc)",
    "walker": "Walker2d Locomotion (Perturbed Return)",
    "eurosat": "ViT-Small EuroSAT (Top-1 Acc)",
    "dtd": "ViT-Small DTD Textures (Top-1 Acc)",
}

TASKS = ("symbolic", "walker", "eurosat", "dtd")


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E8E8E8",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 1.0,
            "font.size": 9.4,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.1,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.7,
            "ytick.labelsize": 8.7,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _load_all_runs(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    return {t: _load_jsonl(results_dir / f"{t}_runs.jsonl") for t in TASKS}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved {out_dir / (stem + '.png')}")


def _group_stats(
    rows: list[dict[str, Any]],
    method: str,
    granularity: str,
    rank: int,
    f_val: float | None = None,
    key_fn: Any = None,
) -> tuple[float, float, list[float]]:
    if key_fn is None:
        key_fn = lambda r: float(r["primary_metric"])  # noqa: E731
    f_norm = None if f_val is None else round(float(f_val), 4)
    by_seed: dict[int, float] = {}
    for r in rows:
        rf = r.get("inertia_force")
        rf_n = None if rf is None else round(float(rf), 4)
        if (
            r["method"] == method
            and r["granularity"] == granularity
            and int(r["rank"]) == int(rank)
            and rf_n == f_norm
        ):
            by_seed[int(r["seed"])] = float(key_fn(r))
    vals = [by_seed[s] for s in sorted(by_seed)]
    if not vals:
        return float("nan"), float("nan"), []
    return float(np.mean(vals)), float(np.std(vals)), vals


def plot_fig1_masks_and_df(out_dir: Path) -> None:
    """Paper Fig. 2: Exact-K fractal mask gallery across f + D_f(f) physics calibration curve."""
    fig = plt.figure(figsize=(8.6, 4.8))
    gs_top = fig.add_gridspec(1, 5, top=0.89, bottom=0.58, left=0.075, right=0.985, wspace=0.28)
    gs_bot = fig.add_gridspec(
        1, 2, width_ratios=[1.22, 1.0], top=0.43, bottom=0.11, left=0.075, right=0.92, wspace=0.36
    )

    w_demo = np.random.default_rng(7).random((256, 256))
    target_k = 8 * (256 + 256)  # 4096 (6.25% density)

    for idx, f_val in enumerate(CANONICAL_F_VALUES):
        ax = fig.add_subplot(gs_top[0, idx])
        mask, info = generate_exact_k_ip_mask(
            w_demo, target_k=target_k, inertia_force=f_val, field_bias=DEFAULT_FIELD_BIAS
        )
        ax.imshow(mask, cmap="Blues", interpolation="nearest", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"A{idx + 1}. $f = {f_val:.1f}$\n$D_f^{{\\mathrm{{int,1}}}} = {info['df_intrinsic']:.2f}$\n"
            f"$D_f^{{\\mathrm{{mask}}}} = {info['df_mask']:.2f}$",
            fontsize=8.4,
            pad=4,
        )
        ax.set_xticks([0, 255])
        ax.set_xticklabels(["0", "255"], fontsize=8.4)
        ax.set_yticks([0, 255] if idx == 0 else [])
        if idx == 0:
            ax.set_yticklabels(["0", "255"], fontsize=8.4)
            ax.set_ylabel("Sorted Output Neuron", fontsize=8.6)
        ax.grid(False)
        for sp_name in ("top", "right", "bottom", "left"):
            ax.spines[sp_name].set_visible(True)
            ax.spines[sp_name].set_linewidth(0.7)
        if idx == 2:
            ax.set_xlabel("Sorted Input Neuron", fontsize=8.8)

    # Bottom-left: D_f(f) crossover curve across 8 seeds
    ax_df = fig.add_subplot(gs_bot[0, 0])
    f_dense = [1.0, 1.5, 2.2, 3.0, 4.2, 6.0, 8.0, 12.0, 18.0]
    df_int_m, df_int_s = [], []
    df_m8_m, df_m8_s = [], []
    comp_frac_m, comp_frac_s = [], []
    comp_num_m, comp_num_s = [], []

    for fv in f_dense:
        di_l, dm_l, cf_l, cn_l = [], [], [], []
        for s in range(8):
            w = np.random.default_rng(100 + s).random((256, 256))
            st, _, _, _, _, _, _ = run_inertial_ip_breakthrough(w, fv, DEFAULT_FIELD_BIAS)
            di_l.append(box_count_df_numba(st == 2))
            mk, inf = generate_exact_k_ip_mask(w, 4096, fv, DEFAULT_FIELD_BIAS)
            dm_l.append(float(inf["df_mask"]))
            sp = spanning_metrics(mk)
            cf_l.append(float(sp["largest_component_fraction"]))
            cn_l.append(float(sp["num_components"]))
        df_int_m.append(float(np.mean(di_l)))
        df_int_s.append(float(np.std(di_l)))
        df_m8_m.append(float(np.mean(dm_l)))
        df_m8_s.append(float(np.std(dm_l)))
        comp_frac_m.append(float(np.mean(cf_l)))
        comp_frac_s.append(float(np.std(cf_l)))
        comp_num_m.append(float(np.mean(cn_l)))
        comp_num_s.append(float(np.std(cn_l)))

    ax_df.errorbar(
        f_dense,
        df_int_m,
        yerr=df_int_s,
        marker="o",
        lw=2.0,
        color=PALETTE["fractal_ip"],
        capsize=2.8,
        label="Breakthrough $D_f^{\\mathrm{int}}(f)$ (2D Surrogate)",
    )
    ax_df.errorbar(
        f_dense,
        df_m8_m,
        yerr=df_m8_s,
        marker="s",
        lw=1.8,
        ls="--",
        color="#2B5C8F",
        capsize=2.8,
        label="Exact-$K$ Mask $D_f^{\\mathrm{mask}}(f)$ ($K=4096$)",
    )
    ax_df.set_xscale("log")
    ax_df.set_xticks(list(CANONICAL_F_VALUES))
    ax_df.set_xticklabels([f"{x:.1f}" for x in CANONICAL_F_VALUES], fontsize=8.5)
    ax_df.set_xlabel("Tip Inertia Parameter $f$ (log scale)", fontsize=8.9)
    ax_df.set_ylabel("Fractal Dimension $D_f$", fontsize=8.9)
    ax_df.set_ylim(0.95, 2.22)
    ax_df.set_title("B. Fractal Dimension Crossover vs. $f$", fontsize=9.8)
    ax_df.legend(loc="upper center", frameon=True, fontsize=8.4)

    # Bottom-right: Largest connected component fraction & count (+-1 SD)
    ax_top = fig.add_subplot(gs_bot[0, 1])
    ax_top2 = ax_top.twinx()
    ax_top2.spines["top"].set_visible(False)
    cf_m = np.asarray(comp_frac_m)
    cf_s = np.asarray(comp_frac_s)
    cn_m = np.asarray(comp_num_m)
    cn_s = np.asarray(comp_num_s)
    l1 = ax_top.plot(
        f_dense,
        cf_m,
        marker="o",
        lw=2.0,
        color=PALETTE["fractal_ip"],
        label="Largest Comp. Fraction",
    )
    ax_top.fill_between(
        f_dense,
        np.clip(cf_m - cf_s, 0, 1),
        np.clip(cf_m + cf_s, 0, 1),
        color=PALETTE["fractal_ip"],
        alpha=0.14,
    )
    l2 = ax_top2.plot(
        f_dense,
        cn_m,
        marker="^",
        lw=1.8,
        ls="--",
        color=PALETTE["fisher_topk"],
        label="# Connected Components",
    )
    ax_top2.fill_between(
        f_dense, np.maximum(cn_m - cn_s, 0.0), cn_m + cn_s, color=PALETTE["fisher_topk"], alpha=0.14
    )
    ax_top.set_xscale("log")
    ax_top.set_xticks(list(CANONICAL_F_VALUES))
    ax_top.set_xticklabels([f"{x:.1f}" for x in CANONICAL_F_VALUES], fontsize=8.5)
    ax_top.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_top.set_ylim(0.0, 1.44)
    ax_top2.set_ylim(0.0, 32.0)
    ax_top.set_xlabel("Tip Inertia Parameter $f$ (log scale)", fontsize=8.9)
    ax_top.set_ylabel("Largest Comp. Fraction", color=PALETTE["fractal_ip"], fontsize=8.8)
    ax_top2.set_ylabel("# Connected Components", color=PALETTE["fisher_topk"], fontsize=8.8)
    ax_top2.grid(False)
    ax_top.set_title("C. Spanning Topology Transition", fontsize=9.8)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_top.legend(lines, labels, loc="upper center", frameon=True, fontsize=8.4)

    _save_fig(fig, out_dir, "fig1_fractal_masks_and_df")


def plot_fig2_score_vs_df_domains(all_runs: dict[str, list[dict[str, Any]]], out_dir: Path) -> None:
    """Paper Fig. 4 (H2): 2x4 grid (r=4 top, r=8 bottom) of Score vs log Tip Inertia f (+ calibrated square-lattice Df)."""
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 5.2), sharex=True)
    fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.72, bottom=0.11, left=0.08, right=0.985)

    # Calibrated 256x256 square-lattice reference D_f^{int}(f) for top twin axis
    f_ref = list(CANONICAL_F_VALUES)
    df_ref_vals = []
    for fv in f_ref:
        di_l = []
        for s in range(8):
            w = np.random.default_rng(100 + s).random((256, 256))
            st, _, _, _, _, _, _ = run_inertial_ip_breakthrough(w, fv, DEFAULT_FIELD_BIAS)
            di_l.append(box_count_df_numba(st == 2))
        df_ref_vals.append(float(np.mean(di_l)))

    short_titles = {
        "symbolic": "Symbolic (%)",
        "walker": "Walker2d Ret.",
        "eurosat": "EuroSAT (%)",
        "dtd": "DTD (%)",
    }
    scale_map = {"symbolic": 100.0, "walker": 1.0, "eurosat": 100.0, "dtd": 100.0}
    panel_letters = [["A", "B", "C", "D"], ["E", "F", "G", "H"]]
    legend_handles: dict[str, Any] = {}

    for row_idx, rank in enumerate((4, 8)):
        for col_idx, task in enumerate(TASKS):
            ax = axes[row_idx, col_idx]
            rows = all_runs[task]
            sc = scale_map[task]

            xs_fip, ys_fip, es_fip = [], [], []
            xs_perm, ys_perm, es_perm = [], [], []
            for fv in CANONICAL_F_VALUES:
                ym, ys, _ = _group_stats(rows, "fractal_ip", "element", rank, fv)
                pm, ps, _ = _group_stats(rows, "fractal_ip_permuted", "element", rank, fv)
                if not math.isnan(ym):
                    xs_fip.append(fv * 0.92)
                    ys_fip.append(ym * sc)
                    es_fip.append(ys * sc)
                    xs_perm.append(fv * 1.00)
                    ys_perm.append(pm * sc)
                    es_perm.append(ps * sc)

            xs_fish, ys_fish, es_fish = [], [], []
            for fv in (1.0, 4.2, 8.0, 18.0):
                ym, ys, _ = _group_stats(rows, "fisher_ip", "element", rank, fv)
                if not math.isnan(ym):
                    xs_fish.append(fv * 1.08)
                    ys_fish.append(ym * sc)
                    es_fish.append(ys * sc)

            if xs_fip:
                h = ax.errorbar(
                    xs_fip,
                    ys_fip,
                    yerr=es_fip,
                    marker="o",
                    markersize=4.8,
                    lw=1.8,
                    capsize=2.4,
                    color=PALETTE["fractal_ip"],
                    label="Fractal-IP (Ordered)",
                    zorder=4,
                )
                legend_handles.setdefault("Fractal-IP (Ordered)", h)
                best_i = int(np.argmax(ys_fip))
                h_star = ax.scatter(
                    [xs_fip[best_i]],
                    [ys_fip[best_i]],
                    marker="*",
                    s=128,
                    color="#FFD700",
                    edgecolor="#111111",
                    linewidth=0.8,
                    zorder=6,
                    label="Ordered Fractal-IP Peak $f^*$",
                )
                legend_handles.setdefault("Ordered Fractal-IP Peak $f^*$", h_star)
            if xs_perm:
                h = ax.errorbar(
                    xs_perm,
                    ys_perm,
                    yerr=es_perm,
                    marker="s",
                    markersize=4.3,
                    lw=1.5,
                    ls="--",
                    capsize=2.4,
                    color=PALETTE["fractal_ip_permuted"],
                    label="Fractal-IP-Perm",
                    zorder=3,
                )
                legend_handles.setdefault("Fractal-IP-Perm", h)
            if xs_fish:
                h = ax.errorbar(
                    xs_fish,
                    ys_fish,
                    yerr=es_fish,
                    marker="D",
                    markersize=4.3,
                    lw=1.5,
                    capsize=2.4,
                    color=PALETTE["fisher_ip"],
                    label="Fisher-IP",
                    zorder=3,
                )
                legend_handles.setdefault("Fisher-IP", h)

            for b_method, b_label, b_ls in (
                ("lora", "LoRA", ":"),
                ("random_sparse", "Random-Sparse", "-."),
                ("fisher_topk", "Fisher-TopK", "--"),
            ):
                bm, _, _ = _group_stats(rows, b_method, "element", rank)
                if not math.isnan(bm):
                    hl = ax.axhline(
                        bm * sc, color=PALETTE[b_method], ls=b_ls, lw=1.3, alpha=0.60, label=b_label
                    )
                    legend_handles.setdefault(b_label, hl)

            ft_m, _, _ = _group_stats(rows, "full_ft", "element", 0)
            if not math.isnan(ft_m):
                hl = ax.axhline(
                    ft_m * sc,
                    color=PALETTE["full_ft"],
                    ls="-",
                    lw=1.1,
                    alpha=0.55,
                    label="Full-FT (100%)",
                )
                legend_handles.setdefault("Full-FT (100%)", hl)

            ax.set_xscale("log")
            ax.set_xlim(0.80, 22.5)
            ax.set_xticks(f_ref)
            ax.set_xticklabels(["1", "2.2", "4.2", "8", "18"], fontsize=8.4)
            ax.tick_params(axis="y", labelsize=8.4)
            pl = panel_letters[row_idx][col_idx]
            if row_idx == 0:
                ax_top = ax.twiny()
                ax_top.set_xscale("log")
                ax_top.set_xlim(ax.get_xlim())
                ax_top.set_xticks(f_ref)
                ax_top.set_xticklabels([f"{d:.2f}" for d in df_ref_vals], fontsize=8.4, rotation=28)
                ax_top.minorticks_off()
                ax_top.spines["right"].set_visible(False)
                ax_top.tick_params(axis="x", pad=1.0)
                ax_top.set_xlabel("Ref. $256^2$ $D_f^{\\mathrm{int}}$", fontsize=8.4, labelpad=2.5)
                ax.set_title(f"{pl}. {short_titles[task]} ($r={rank}$)", fontsize=9.2, pad=36)
            else:
                ax.set_title(f"{pl}. {short_titles[task]} ($r={rank}$)", fontsize=9.2, pad=5)
                ax.set_xlabel("Tip Inertia $f$ (log)", fontsize=8.5)
            if col_idx == 0:
                ax.set_ylabel(f"Score ($r={rank}$, $\\uparrow$)", fontsize=8.9)

    fig.legend(
        list(legend_handles.values()),
        list(legend_handles.keys()),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.995),
        ncol=4,
        fontsize=8.5,
        frameon=True,
        columnspacing=1.0,
        handletextpad=0.45,
    )
    _save_fig(fig, out_dir, "fig2_score_vs_df_domains")


def plot_fig3_erank_and_spectra(all_runs: dict[str, list[dict[str, Any]]], out_dir: Path) -> None:
    """Paper Fig. 3 (H1): Effective rank erank(dW) across tasks + singular value decay spectra."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.25))
    fig.subplots_adjust(wspace=0.28, top=0.88, bottom=0.15, left=0.085, right=0.985)

    llm_runs_path = Path("results/llm_qwen15b/llm_runs.jsonl")
    llm_sum_path = Path("results/llm_qwen15b/llm_summary.json")
    llm_erank: dict[str, tuple[float, float]] = {}
    if llm_runs_path.exists():
        llm_rows_er = _load_jsonl(llm_runs_path)
        for m_k, f_k in [
            ("lora", None),
            ("fractal_ip", 4.2),
            ("fisher_ip", 4.2),
            ("random_sparse", None),
        ]:
            em_v, es_v, _ = _group_stats(
                llm_rows_er, m_k, "element", 8, f_k, lambda r: float(r["mean_erank"])
            )
            if not math.isnan(em_v):
                llm_erank[m_k] = (em_v, es_v)
    elif llm_sum_path.exists():
        ls_data = json.loads(llm_sum_path.read_text(encoding="utf-8"))
        for s in ls_data["summary"]:
            if int(s["rank"]) == 8 and s["granularity"] == "element":
                fv = s["inertia_force"]
                if s["method"] in ("lora", "random_sparse") or (
                    fv is not None and abs(float(fv) - 4.2) < 0.05
                ):
                    llm_erank[s["method"]] = (
                        float(s["erank_mean"]),
                        float(s.get("erank_std", 0.0)),
                    )

    # Panel A: Effective rank at r=8 across 4 core tasks + Qwen2.5-1.5B (centered per group!)
    ax = axes[0]
    task_cols = [*TASKS, "qwen15b"] if llm_erank else list(TASKS)
    methods_bar = [
        ("lora", "LoRA ($r=8$)", 8, None),
        ("fractal_ip", "Fractal-IP ($f=4.2$)", 8, 4.2),
        ("fisher_ip", "Fisher-IP ($f=4.2$)", 8, 4.2),
        ("random_sparse", "Random-Sparse", 8, None),
        ("full_ft", "Full-FT (100%)", 0, None),
    ]
    x = np.arange(len(task_cols), dtype=np.float64)
    width = 0.16
    used_labels: set[str] = set()
    for t_i, task in enumerate(task_cols):
        group_entries: list[tuple[str, str, float, float]] = []
        for m, label, rk, fv in methods_bar:
            if task == "qwen15b":
                if m not in llm_erank:
                    continue
                em, es = llm_erank[m]
            else:
                em, es, _ = _group_stats(
                    all_runs[task], m, "element", rk, fv, lambda r: float(r["mean_erank"])
                )
                if math.isnan(em):
                    continue
            group_entries.append((m, label, em, es))
        n_g = len(group_entries)
        for j, (m, label, em, es) in enumerate(group_entries):
            offset = (j - 0.5 * (n_g - 1)) * width
            lbl = label if label not in used_labels else None
            used_labels.add(label)
            ax.bar(
                x[t_i] + offset,
                em,
                width=width,
                yerr=es,
                capsize=2.0,
                color=PALETTE[m],
                label=lbl,
                alpha=0.90,
            )
    ax.axhline(8.0, color=PALETTE["lora"], ls=":", lw=1.3, label="LoRA Cap ($r=8$)")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 3600.0)
    ax.set_xticks(x)
    x_lbls = ["Symbolic", "Walker2d", "EuroSAT", "DTD"] + (["Qwen-1.5B"] if llm_erank else [])
    ax.set_xticklabels(x_lbls, fontsize=8.4)
    ax.tick_params(axis="y", labelsize=8.4)
    ax.set_ylabel("Effective Rank $\\mathrm{erank}(\\Delta W)$ ($\\uparrow$)", fontsize=8.9)
    ax.set_title("A. Effective Update Rank ($r=8$ & Full-FT)", fontsize=9.8)
    ax.legend(loc="upper left", ncol=2, fontsize=8.4, frameon=True, columnspacing=0.6)

    # Panel B: Normalized top-16 singular value decay on DTD (+ zoomed linear inset)
    ax2 = axes[1]
    spec_task = "dtd" if all_runs["dtd"] else "symbolic"
    rows = all_runs[spec_task]

    def _extract_top16(m: str, rk: int, fv: float | None) -> np.ndarray | None:
        f_n = None if fv is None else round(float(fv), 4)
        arrs = []
        for r in rows:
            rf = r.get("inertia_force")
            rf_n = None if rf is None else round(float(rf), 4)
            if (
                r["method"] == m
                and r["granularity"] == "element"
                and int(r["rank"]) == rk
                and rf_n == f_n
            ):
                ext = r.get("extra", {})
                if "mean_singular_spectrum_top16" in ext:
                    arrs.append(np.asarray(ext["mean_singular_spectrum_top16"], dtype=np.float64))
                elif "singular_spectrum_summary" in ext:
                    arrs.append(
                        np.asarray(
                            ext["singular_spectrum_summary"]["mean_top16_singular_values"],
                            dtype=np.float64,
                        )
                    )
        if not arrs:
            return None
        mean_s = np.mean(np.stack(arrs, axis=0), axis=0)
        return mean_s / max(float(mean_s[0]), 1e-12)

    ks = np.arange(1, 17)
    ax2.axhline(1e-7, color="#888888", ls=":", lw=1.0, zorder=1)
    spec_series = [
        ("lora", "LoRA ($r=4$)", 4, None, "--", "#CC79A7", "v", "#CC79A7"),
        ("lora", "LoRA ($r=8$)", 8, None, ":", "#CC79A7", "o", "white"),
        ("fractal_ip", "Fractal-IP ($f=1.0$)", 8, 1.0, "--", "#56B4E9", "s", "#56B4E9"),
        ("fractal_ip", "Fractal-IP ($f=4.2$)", 8, 4.2, "-", "#0072B2", "o", "#0072B2"),
        ("fisher_ip", "Fisher-IP ($f=4.2$)", 8, 4.2, "-.", "#009E73", "D", "#009E73"),
        ("random_sparse", "Random-Sparse", 8, None, "--", "#7F7F7F", "^", "#7F7F7F"),
        ("full_ft", "Full-FT (100%)", 0, None, "-", "#111111", None, "#111111"),
    ]
    for m, label, rk, fv, ls, col, mk, mfc in spec_series:
        s_vec = _extract_top16(m, rk, fv)
        if s_vec is not None:
            ax2.plot(
                ks,
                np.maximum(s_vec, 1e-7),
                marker=mk,
                markerfacecolor=mfc,
                markeredgewidth=1.2,
                markersize=4.2,
                lw=1.8,
                ls=ls,
                color=col,
                alpha=0.92,
                label=label,
            )
    ax2.text(
        1.1,
        1.65e-7,
        "$10^{-7}$ floor ($k > r$)",
        ha="left",
        va="bottom",
        fontsize=8.4,
        color="#555555",
    )
    ax2.set_yscale("log")
    ax2.set_xticks([1, 4, 8, 12, 16])
    ax2.set_xticklabels(["1", "4", "8", "12", "16"], fontsize=8.4)
    ax2.tick_params(axis="y", labelsize=8.4)
    ax2.set_ylim(5e-8, 1.8)
    ax2.set_xlabel("Singular Value Index $k$", fontsize=8.9)
    ax2.set_ylabel("Normalized $\\sigma_k / \\sigma_1$ (log scale)", fontsize=8.9)
    ax2.set_title(f"B. Singular Decay ({spec_task.upper()}, $r=4,8$ & Full-FT)", fontsize=9.8)
    # Place legend in lower-right strictly right of k=9 and below Tail Zoom inset x-ticks
    ax2.legend(
        loc="lower right",
        bbox_to_anchor=(0.995, 0.015),
        fontsize=8.4,
        frameon=True,
        handlelength=1.45,
        labelspacing=0.15,
        borderpad=0.28,
    )

    ax2_in = ax2.inset_axes([0.59, 0.59, 0.39, 0.24])
    for m, _, rk, fv, ls, col, mk, mfc in spec_series:
        if m == "lora":
            continue
        s_vec = _extract_top16(m, rk, fv)
        if s_vec is not None:
            ax2_in.plot(
                ks,
                s_vec,
                marker=mk,
                markerfacecolor=mfc,
                markersize=2.8,
                lw=1.3,
                ls=ls,
                color=col,
                alpha=0.92,
            )
    ax2_in.set_xlim(0.5, 16.6)
    ax2_in.set_ylim(0.35, 1.03)
    ax2_in.set_xticks([1, 8, 16])
    ax2_in.set_xticklabels(["1", "8", "16"], fontsize=8.4)
    ax2_in.tick_params(axis="y", labelsize=8.4)
    ax2_in.set_title(
        "Tail Zoom (0.35–1.03)",
        fontsize=8.4,
        pad=2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 0.8},
    )
    ax2_in.grid(True, color="#EAEAEA", linewidth=0.5)

    _save_fig(fig, out_dir, "fig3_erank_and_spectra")


def plot_fig4_ordered_vs_permuted_h3(
    all_runs: dict[str, list[dict[str, Any]]], out_dir: Path
) -> None:
    """Fig 4 (H3): Paired Ordered minus Permuted score delta across f, ranks, and tasks."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.subplots_adjust(hspace=0.34, wspace=0.24)

    configs = [
        ("element", 4, "1x1 Element ($r=4$)", "-o", PALETTE["fractal_ip"]),
        ("element", 8, "1x1 Element ($r=8$)", "-s", PALETTE["fisher_ip"]),
        ("block16", 8, "16x16 Block ($r=8$)", "--^", PALETTE["fisher_topk"]),
    ]

    for idx, task in enumerate(TASKS):
        ax = axes[idx // 2, idx % 2]
        rows = all_runs[task]
        x_pos = np.arange(len(CANONICAL_F_VALUES))

        for off_i, (gran, rk, label, fmt, col) in enumerate(configs):
            deltas_m, deltas_se, pvals = [], [], []
            for fv in CANONICAL_F_VALUES:
                _, _, ord_v = _group_stats(rows, "fractal_ip", gran, rk, fv)
                _, _, prm_v = _group_stats(rows, "fractal_ip_permuted", gran, rk, fv)
                if len(ord_v) == len(prm_v) and len(ord_v) >= 2:
                    diff = np.asarray(ord_v) - np.asarray(prm_v)
                    deltas_m.append(float(np.mean(diff)))
                    deltas_se.append(float(np.std(diff)))
                    p = (
                        float(stats.ttest_rel(ord_v, prm_v).pvalue)
                        if not np.allclose(diff, 0)
                        else 1.0
                    )
                    pvals.append(p)
                else:
                    deltas_m.append(float("nan"))
                    deltas_se.append(float("nan"))
                    pvals.append(1.0)

            shift = (off_i - 1) * 0.12
            ax.errorbar(
                x_pos + shift,
                deltas_m,
                yerr=deltas_se,
                fmt=fmt,
                color=col,
                lw=1.7,
                capsize=3,
                label=label,
            )
            for xi, dm, ds, pv in zip(x_pos + shift, deltas_m, deltas_se, pvals, strict=True):
                if pv < 0.05 and not math.isnan(dm):
                    y_star = dm + (ds if dm >= 0 else -ds)
                    ax.annotate(
                        "*",
                        (xi, y_star),
                        textcoords="offset points",
                        xytext=(0, 3 if dm >= 0 else -10),
                        ha="center",
                        fontsize=12,
                        fontweight="bold",
                        color=col,
                    )

        ax.axhline(0.0, color="#222222", lw=1.1, ls="-")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"f={fv:.1f}" for fv in CANONICAL_F_VALUES])
        ax.set_ylabel("$\\Delta$ Score (Ordered $-$ Permuted)")
        ax.set_title(f"{TASK_TITLES[task]} (* paired $p < 0.05$)")
        if idx == 0:
            ax.legend(loc="best")

    _save_fig(fig, out_dir, "fig4_ordered_vs_permuted_h3")


def plot_fig5_fisher_ultrasparse_h4(
    all_runs: dict[str, list[dict[str, Any]]], out_dir: Path
) -> None:
    """Paper Fig. 5 (H4): Performance scaling from ultra-sparse (r=1, 2) to r=4, 8 across all 4 tasks."""
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.1))
    fig.subplots_adjust(hspace=0.38, wspace=0.27, top=0.81, bottom=0.10, left=0.09, right=0.985)

    panel_letters = ("A", "B", "C", "D")
    short_titles = {
        "symbolic": "Symbolic Routing",
        "walker": "Walker2d Locomotion",
        "eurosat": "ViT-Small EuroSAT ($r=1,4,8$)",
        "dtd": "ViT-Small DTD ($r=1,4,8$)",
    }
    scale_map = {"symbolic": 100.0, "walker": 1.0, "eurosat": 100.0, "dtd": 100.0}
    legend_handles: dict[str, Any] = {}

    series = [
        ("fisher_ip_best", "Fisher-IP (Oracle Best $f$)", "-D", "#006B4E", 0.955, "#006B4E"),
        ("fisher_ip_42", "Fisher-IP (Fixed $f=4.2$)", "--D", "#009E73", 0.973, "white"),
        (
            "fisher_topk",
            "Fisher-TopK (FISH Mask)",
            "-^",
            PALETTE["fisher_topk"],
            0.991,
            PALETTE["fisher_topk"],
        ),
        (
            "fractal_ip_42",
            "Fractal-IP ($f=4.2$)",
            "-o",
            PALETTE["fractal_ip"],
            1.009,
            PALETTE["fractal_ip"],
        ),
        (
            "random_sparse",
            "Random-Sparse",
            "-.s",
            PALETTE["random_sparse"],
            1.027,
            PALETTE["random_sparse"],
        ),
        ("lora", "LoRA (dense)", ":o", PALETTE["lora"], 1.045, PALETTE["lora"]),
    ]

    for idx, task in enumerate(TASKS):
        ax = axes[idx // 2, idx % 2]
        rows = all_runs[task]
        sc = scale_map[task]
        ranks = sorted(
            {
                int(r["rank"])
                for r in rows
                if r["granularity"] == "element" and r["method"] == "fisher_topk"
            }
        )

        for key, label, fmt, col, mult, mfc in series:
            ym_list, ys_list = [], []
            for rk in ranks:
                if key == "fisher_ip_best":
                    cands = [
                        _group_stats(rows, "fisher_ip", "element", rk, fv)
                        for fv in (1.0, 4.2, 8.0, 18.0)
                    ]
                    valid = [c for c in cands if not math.isnan(c[0])]
                    ym, ys = (
                        max(valid, key=lambda c: c[0])[:2]
                        if valid
                        else (float("nan"), float("nan"))
                    )
                elif key == "fisher_ip_42":
                    ym, ys, _ = _group_stats(rows, "fisher_ip", "element", rk, 4.2)
                elif key == "fractal_ip_42":
                    ym, ys, _ = _group_stats(rows, "fractal_ip", "element", rk, 4.2)
                else:
                    ym, ys, _ = _group_stats(rows, key, "element", rk)
                ym_list.append(ym * sc)
                ys_list.append(ys * sc)

            h = ax.errorbar(
                [rk * mult for rk in ranks],
                ym_list,
                yerr=ys_list,
                fmt=fmt,
                color=col,
                markerfacecolor=mfc,
                markeredgewidth=1.4,
                lw=1.9,
                markersize=5.8,
                capsize=2.8,
                label=label,
            )
            legend_handles.setdefault(label, h)

        ax.set_xscale("log", base=2)
        ax.set_xticks(ranks)
        ax.set_xticklabels([f"$r={r}$" for r in ranks])
        if task == "eurosat":
            ax.set_ylim(85.0, 94.3)
        if idx >= 2:
            ax.set_xlabel("Matched Budget Rank $r$")
        ax.set_ylabel(
            "Perturbed Return ($\\uparrow$)"
            if task == "walker"
            else "Test Accuracy (%, $\\uparrow$)"
        )
        ax.set_title(f"{panel_letters[idx]}. {short_titles[task]}")

    fig.legend(
        list(legend_handles.values()),
        list(legend_handles.keys()),
        loc="upper center",
        bbox_to_anchor=(0.52, 0.99),
        ncol=3,
        fontsize=8.6,
        frameon=True,
    )
    _save_fig(fig, out_dir, "fig5_fisher_ultrasparse_h4")


def plot_fig6_forgetting_and_retention(
    all_runs: dict[str, list[dict[str, Any]]], out_dir: Path
) -> None:
    """Fig 6: Plasticity vs. Retention Pareto frontier on Symbolic Routing and Walker2d."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Symbolic Routing (r=8 element)
    ax = axes[0]
    sym_rows = all_runs["symbolic"]
    pts_sym = [
        ("lora", 8, None, "LoRA ($r=8$)", "v"),
        ("random_sparse", 8, None, "Random-Sparse ($r=8$)", "s"),
        ("fisher_topk", 8, None, "Fisher-TopK ($r=8$)", "^"),
        ("fractal_ip", 8, 1.0, "Fractal-IP ($f=1.0$)", "o"),
        ("fractal_ip", 8, 4.2, "Fractal-IP ($f=4.2$)", "o"),
        ("fractal_ip", 8, 18.0, "Fractal-IP ($f=18.0$)", "o"),
        ("fisher_ip", 8, 1.0, "Fisher-IP ($f=1.0$)", "D"),
        ("fisher_ip", 8, 4.2, "Fisher-IP ($f=4.2$)", "D"),
        ("fisher_ip", 8, 18.0, "Fisher-IP ($f=18.0$)", "D"),
        ("full_ft", 0, None, "Full-FT", "*"),
    ]
    for m, rk, fv, label, mk in pts_sym:
        xm, xs, _ = _group_stats(sym_rows, m, "element", rk, fv)
        ym, ys, _ = _group_stats(
            sym_rows, m, "element", rk, fv, lambda r: float(r["extra"]["sibling_retention_acc"])
        )
        if not math.isnan(xm):
            ax.errorbar(
                [xm],
                [ym],
                xerr=[xs],
                yerr=[ys],
                fmt=mk,
                color=PALETTE[m],
                markersize=8 if mk != "*" else 12,
                capsize=2.5,
                label=label,
            )
            if fv is not None:
                ax.annotate(
                    f"f={fv:.0f}" if fv >= 8 else f"f={fv:.1f}",
                    (xm, ym),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                )
    ax.set_xlabel("Adapted Shifted OP_0 Test Accuracy (Plasticity $\\rightarrow$)")
    ax.set_ylabel("Unseen Sibling OP_1..OP_3 Retention Accuracy (Stability $\\rightarrow$)")
    ax.set_title("A. Symbolic Compositional Routing:\nPlasticity vs. Unseen Sibling Retention")
    ax.legend(loc="best", fontsize=7.5)

    # Panel B: Walker2d Locomotion (r=8 element)
    ax2 = axes[1]
    w_rows = all_runs["walker"]
    for m, rk, fv, label, mk in pts_sym:
        xm, xs, _ = _group_stats(w_rows, m, "element", rk, fv)
        ym, ys, _ = _group_stats(
            w_rows, m, "element", rk, fv, lambda r: float(r["extra"]["clean_retention_return"])
        )
        if not math.isnan(xm):
            ax2.errorbar(
                [xm],
                [ym],
                xerr=[xs],
                yerr=[ys],
                fmt=mk,
                color=PALETTE[m],
                markersize=8 if mk != "*" else 12,
                capsize=2.5,
                label=label,
            )
            if fv is not None:
                ax2.annotate(
                    f"f={fv:.0f}" if fv >= 8 else f"f={fv:.1f}",
                    (xm, ym),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                )
    ax2.set_xlabel("Perturbed Walker2d Return (2.2x Heavy Leg + 0.45x Friction $\\rightarrow$)")
    ax2.set_ylabel("Clean Base-Environment Retention Return (Stability $\\rightarrow$)")
    ax2.set_title("B. Walker2d Locomotion:\nPerturbed Adaptation vs. Clean Retention")

    _save_fig(fig, out_dir, "fig6_forgetting_and_retention")


def plot_fig7_granularity_comparison(
    all_runs: dict[str, list[dict[str, Any]]], out_dir: Path
) -> None:
    """Fig 7: 1x1 Element-Sparse vs 16x16 Block-Sparse at bit-exact matched budget r=8."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.0))
    fig.subplots_adjust(hspace=0.36, wspace=0.22)

    methods_cmp = [
        ("random_sparse", None, "Random\nSparse"),
        ("fisher_topk", None, "Fisher\nTopK"),
        ("fractal_ip", 1.0, "Fractal-IP\n(f=1.0)"),
        ("fractal_ip", 4.2, "Fractal-IP\n(f=4.2)"),
        ("fractal_ip", 18.0, "Fractal-IP\n(f=18.0)"),
        ("fisher_ip", 4.2, "Fisher-IP\n(f=4.2)"),
    ]

    for idx, task in enumerate(TASKS):
        ax = axes[idx // 2, idx % 2]
        rows = all_runs[task]
        x = np.arange(len(methods_cmp))
        width = 0.35

        el_m, el_s, bl_m, bl_s = [], [], [], []
        for m, fv, _ in methods_cmp:
            em, es, _ = _group_stats(rows, m, "element", 8, fv)
            bm, bs, _ = _group_stats(rows, m, "block16", 8, fv)
            el_m.append(em)
            el_s.append(es)
            bl_m.append(bm)
            bl_s.append(bs)

        ax.bar(
            x - width / 2,
            el_m,
            width=width,
            yerr=el_s,
            capsize=2.5,
            color=PALETTE["fractal_ip"],
            alpha=0.9,
            label="1x1 Element-Sparse ($r=8$)",
        )
        ax.bar(
            x + width / 2,
            bl_m,
            width=width,
            yerr=bl_s,
            capsize=2.5,
            color=PALETTE["fractal_ip_permuted"],
            alpha=0.9,
            label="16x16 Block-Sparse ($r=8$)",
        )
        lora_m, _, _ = _group_stats(rows, "lora", "element", 8)
        if not math.isnan(lora_m):
            ax.axhline(lora_m, color=PALETTE["lora"], ls=":", lw=1.6, label="LoRA ($r=8$)")

        # Zoom y-axis sensibly around data range for readability
        all_vals = [v for v in el_m + bl_m + [lora_m] if not math.isnan(v)]
        if all_vals:
            lo, hi = min(all_vals), max(all_vals)
            pad = max(0.15 * (hi - lo), 0.02 * abs(hi))
            ax.set_ylim(max(0.0, lo - 2.0 * pad), hi + 1.8 * pad)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in methods_cmp], fontsize=8.5)
        ax.set_ylabel("Test Score (mean $\\pm$ std)")
        ax.set_title(TASK_TITLES[task])
        if idx == 0:
            ax.legend(loc="best", fontsize=8.0)

    _save_fig(fig, out_dir, "fig7_granularity_comparison")


def plot_fig8_dynamic_ordering_and_llm(results_dir: Path, out_dir: Path) -> None:
    """Fig 8: Dynamic Gradient-Covariance Ordering (H3-Dynamic) & Qwen2.5-1.5B Scale-Up."""
    dyn_path = results_dir / "dynamic_ordering_summary.json"
    llm_path = results_dir / "llm_qwen15b" / "llm_summary.json"
    if not dyn_path.exists() or not llm_path.exists():
        return

    dyn_data = json.loads(dyn_path.read_text(encoding="utf-8"))
    llm_data = json.loads(llm_path.read_text(encoding="utf-8"))
    llm_rows = _load_jsonl(results_dir / "llm_qwen15b" / "llm_runs.jsonl")

    fig = plt.figure(figsize=(8.6, 6.7))
    gs_top = fig.add_gridspec(1, 2, left=0.195, right=0.985, top=0.94, bottom=0.58, wspace=0.27)
    gs_bot = fig.add_gridspec(1, 2, left=0.195, right=0.985, top=0.42, bottom=0.13, wspace=0.27)

    # Panel A: Dynamic Gradient-Covariance Ordering Shift (Grad - Static, unbiased +-SEM)
    ax_a = fig.add_subplot(gs_top[0, 0])
    dyn_lookup: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for c in dyn_data["comparisons"]:
        dyn_lookup[(c["task"], c["family"], c["granularity"], round(float(c["f"]), 2))] = c

    _, _, llm_g_v = _group_stats(llm_rows, "fractal_ip_grad", "element", 8, 4.2)
    _, _, llm_s_v = _group_stats(llm_rows, "fractal_ip", "element", 8, 4.2)
    llm_diff_arr = np.asarray(llm_g_v) - np.asarray(llm_s_v)
    llm_diff_pp = (
        100.0 * float(np.mean(llm_diff_arr)) if len(llm_g_v) == len(llm_s_v) and llm_g_v else 0.0
    )
    llm_se_pp = (
        100.0 * float(np.std(llm_diff_arr, ddof=1)) / math.sqrt(len(llm_g_v))
        if len(llm_g_v) == len(llm_s_v) and len(llm_g_v) >= 2
        else 0.0
    )
    llm_p = (
        float(stats.ttest_rel(llm_g_v, llm_s_v).pvalue)
        if len(llm_g_v) == len(llm_s_v) and len(llm_g_v) >= 2
        else 1.0
    )

    panel_a_items: list[tuple[str, float, float, float, str]] = []
    specs_a = [
        ("Symb Fish-IP 1×1", ("symbolic", "fisher_ip", "element", 4.2), "pp"),
        ("Qwen Frac-IP 1×1", None, "llm"),
        ("Walker Frac 1×1 (%)", ("walker", "fractal_ip", "element", 18.0), "pct_ret"),
        ("Symb Frac 16×16", ("symbolic", "fractal_ip", "block16", 4.2), "pp"),
        ("EuroSAT Fish 1×1", ("eurosat", "fisher_ip", "element", 4.2), "pp"),
        ("Symb Frac 1×1", ("symbolic", "fractal_ip", "element", 4.2), "pp"),
        ("EuroSAT Frac 1×1", ("eurosat", "fractal_ip", "element", 4.2), "pp"),
        ("DTD Frac 16×16", ("dtd", "fractal_ip", "block16", 4.2), "pp"),
        ("DTD Fish-IP 1×1", ("dtd", "fisher_ip", "element", 4.2), "pp"),
        ("Walker Frac 16×16 (%)", ("walker", "fractal_ip", "block16", 1.0), "pct_ret"),
    ]
    for lbl, key, mode in specs_a:
        if mode == "llm":
            col_l = "#0072B2" if llm_diff_pp >= 0 else "#CC6677"
            panel_a_items.append((lbl, llm_diff_pp, llm_se_pp, llm_p, col_l))
            continue
        assert key is not None
        rec = dyn_lookup[key]
        gvs = rec["grad_vs_static"]
        # JSON std_diff is ddof=0 over n=5 seeds -> unbiased SEM = std_diff / sqrt(n - 1)
        if mode == "pct_ret":
            base_s = float(rec["static_ordered_mean"])
            dm = 100.0 * float(gvs["mean_diff"]) / base_s
            se = 100.0 * float(gvs["std_diff"]) / (base_s * math.sqrt(4.0))
        else:
            dm = 100.0 * float(gvs["mean_diff"])
            se = 100.0 * float(gvs["std_diff"]) / math.sqrt(4.0)
        pv = float(gvs["t_pvalue"])
        col = "#0072B2" if dm >= 0 else "#CC6677"
        panel_a_items.append((lbl, dm, se, pv, col))

    y_pos = np.arange(len(panel_a_items))
    dms = [it[1] for it in panel_a_items]
    ses = [it[2] for it in panel_a_items]
    cols = [it[4] for it in panel_a_items]
    ax_a.barh(y_pos, dms, xerr=ses, capsize=2.3, color=cols, alpha=0.88, height=0.68)
    ax_a.axvline(0.0, color="#222222", lw=1.1)
    for yi, (_, dm, se, pv, _) in enumerate(panel_a_items):
        if pv < 0.05:
            star = "**" if pv < 0.01 else "*"
            bonf = "$^\\dagger$" if pv < 0.00156 else ""
            x_txt = dm + (se + 0.50 if dm >= 0 else -(se + 0.50))
            ax_a.text(
                x_txt,
                yi,
                f"{star}{bonf}p={pv:.3f}",
                va="center",
                ha="left" if dm >= 0 else "right",
                fontsize=8.4,
                fontweight="bold",
                color="#111111",
            )
    ax_a.set_xlim(-23.2, 9.6)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([it[0] for it in panel_a_items], fontsize=8.4)
    ax_a.tick_params(axis="x", labelsize=8.4)
    ax_a.set_xlabel("$\\Delta$ Grad $-$ Static $W_0$ (pp or %, $\\pm$SEM)", fontsize=8.5)
    ax_a.set_title("A. Dynamic Grad-Cov (10 Key; $^\\dagger$Bonf. 32 Core)", fontsize=9.1)
    from matplotlib.patches import Patch

    ax_a.legend(
        handles=[
            Patch(facecolor="#0072B2", alpha=0.88, label="Positive"),
            Patch(facecolor="#CC6677", alpha=0.88, label="Negative ($^\\dagger$Bonf.)"),
        ],
        loc="upper left",
        frameon=True,
        fontsize=8.4,
    )

    # Panel B: Qwen2.5-1.5B Titan-23 Compositional Reasoning Accuracy (harmonized with D)
    ax_b = fig.add_subplot(gs_top[0, 1])
    llm_sum: dict[tuple[str, str, int, float | None], dict[str, Any]] = {}
    for s in llm_data["summary"]:
        fv = s["inertia_force"]
        f_key = None if fv is None else round(float(fv), 2)
        llm_sum[(s["method"], s["granularity"], int(s["rank"]), f_key)] = s

    b_bars = [
        ("Fish-IP r=1", ("fisher_ip", "element", 1, 4.2), PALETTE["fisher_ip"]),
        ("LoRA r=1", ("lora", "element", 1, None), PALETTE["lora"]),
        ("Fish-TK r=1", ("fisher_topk", "element", 1, None), PALETTE["fisher_topk"]),
        ("Frac-IP r=1", ("fractal_ip", "element", 1, 4.2), PALETTE["fractal_ip"]),
        ("Rand-Sp r=1", ("random_sparse", "element", 1, None), PALETTE["random_sparse"]),
        ("LoRA dense", ("lora", "element", 8, None), PALETTE["lora"]),
        ("Rand-Sp 1x1", ("random_sparse", "element", 8, None), PALETTE["random_sparse"]),
        ("Frac-IP 1x1", ("fractal_ip", "element", 8, 4.2), PALETTE["fractal_ip"]),
        ("Frac-IP 16x16", ("fractal_ip", "block16", 8, 4.2), "#2B5C8F"),
        ("Fish-IP 1x1", ("fisher_ip", "element", 8, 4.2), PALETTE["fisher_ip"]),
        ("Fish-TK 1x1", ("fisher_topk", "element", 8, None), PALETTE["fisher_topk"]),
    ]
    xb = np.arange(len(b_bars))
    bm_vals = [100.0 * float(llm_sum[k]["exact_match_mean"]) for _, k, _ in b_bars]
    bs_vals = [100.0 * float(llm_sum[k]["exact_match_std"]) for _, k, _ in b_bars]
    b_cols = [c for _, _, c in b_bars]
    b_hatches = ["//" if k[1] == "block16" else "" for _, k, _ in b_bars]
    ax_b.bar(
        xb,
        bm_vals,
        yerr=bs_vals,
        capsize=2.2,
        color=b_cols,
        hatch=b_hatches,
        edgecolor="#222222",
        linewidth=0.4,
        alpha=0.90,
        width=0.68,
    )
    ax_b.axvline(4.5, color="#555555", ls="--", lw=1.0)
    ax_b.text(2.0, 68.5, "$r=1$ ($K=272$k)", ha="center", fontsize=8.4, fontweight="bold")
    ax_b.text(7.5, 68.5, "$r=8$ ($K=2.18$M)", ha="center", fontsize=8.4, fontweight="bold")
    ax_b.annotate(
        "+6.9 pp*\nvs. TopK\n($p=0.035$)",
        xy=(0, bm_vals[0] + bs_vals[0] + 0.8),
        xytext=(2.3, 54.0),
        ha="center",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["fisher_ip"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["fisher_ip"], "lw": 1.0},
    )
    ax_b.set_ylim(0.0, 88.0)
    ax_b.legend(
        handles=[
            Patch(
                facecolor="#CCCCCC",
                hatch="//",
                edgecolor="#222222",
                linewidth=0.5,
                label="$16\\times 16$ block",
            )
        ],
        loc="upper right",
        fontsize=8.4,
        frameon=True,
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(
        [lbl.replace("x", "$\\times$") for lbl, _, _ in b_bars],
        fontsize=8.4,
        rotation=34,
        ha="right",
        rotation_mode="anchor",
    )
    ax_b.tick_params(axis="y", labelsize=8.4)
    ax_b.set_ylabel("Titan-23 Exact-Match (%, $\\uparrow$)", fontsize=8.8)
    ax_b.set_title("B. Qwen2.5-1.5B Titan-23 (Base 0%)", fontsize=9.6)

    # Panel C: Qwen2.5-1.5B Plasticity vs. Standard Math Retention (PROGRAMMATIC labels!)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    pareto_specs = [
        ("Frac-IP 16x16", ("fractal_ip", "block16", 8, 4.2), "s", "#2B5C8F", (35.5, 92.5), "left"),
        (
            "Frac-Perm 1x1",
            ("fractal_ip_permuted", "element", 8, 4.2),
            "^",
            PALETTE["fractal_ip_permuted"],
            (35.5, 82.0),
            "left",
        ),
        (
            "Frac-IP 1x1",
            ("fractal_ip", "element", 8, 4.2),
            "o",
            PALETTE["fractal_ip"],
            (35.5, 71.5),
            "left",
        ),
        (
            "Frac-Grad 16x16",
            ("fractal_ip_grad", "block16", 8, 4.2),
            "v",
            PALETTE["fractal_ip_grad"],
            (35.5, 61.0),
            "left",
        ),
        (
            "Rand-Sp 1x1",
            ("random_sparse", "element", 8, None),
            "P",
            PALETTE["random_sparse"],
            (35.5, 50.5),
            "left",
        ),
        ("LoRA r=8", ("lora", "element", 8, None), "o", PALETTE["lora"], (64.5, 66.0), "left"),
        (
            "Frac-Perm 16x16",
            ("fractal_ip_permuted", "block16", 8, 4.2),
            "<",
            PALETTE["fractal_ip_permuted"],
            (64.0, 34.0),
            "left",
        ),
        (
            "Frac-Grad 1x1*",
            ("fractal_ip_grad", "element", 8, 4.2),
            "X",
            PALETTE["fractal_ip_grad"],
            (35.5, 31.0),
            "left",
        ),
        (
            "Fisher-IP 1x1",
            ("fisher_ip", "element", 8, 4.2),
            "D",
            PALETTE["fisher_ip"],
            (58.5, 11.5),
            "left",
        ),
        (
            "Fisher-TK 1x1",
            ("fisher_topk", "element", 8, None),
            "^",
            PALETTE["fisher_topk"],
            (35.5, 11.5),
            "left",
        ),
    ]
    ax_c.axhline(100.0, color="#222222", ls=":", lw=1.2, label="Frozen Base (100% Math)")
    for base_lbl, key, mk, col, (tx, ty), ha_a in pareto_specs:
        s = llm_sum[key]
        xm = 100.0 * float(s["exact_match_mean"])
        xs = 100.0 * float(s["exact_match_std"])
        ym = 100.0 * float(s["std_math_retention_mean"])
        ys = 100.0 * float(s["std_math_retention_std"])
        yerr_hi = min(ys, 100.0 - ym)
        yerr_lo = min(ys, ym)
        lbl = f"{base_lbl.replace('x', '$\\times$')} ({ym:.0f}%)"
        ax_c.errorbar(
            [xm],
            [ym],
            xerr=[xs],
            yerr=[[yerr_lo], [yerr_hi]],
            fmt=mk,
            color=col,
            markersize=7.2,
            capsize=2.3,
            alpha=0.95,
            zorder=6,
        )
        ax_c.annotate(
            lbl,
            (xm, ym),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha_a,
            va="center",
            fontsize=8.4,
            fontweight="bold" if ("Frac-IP" in base_lbl or "LoRA" in base_lbl) else "normal",
            color="#111111",
            bbox={
                "boxstyle": "round,pad=0.08",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.88,
            },
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65, "alpha": 0.75},
            zorder=4,
        )
    ax_c.set_xlim(34.5, 81.0)
    ax_c.set_ylim(-6.0, 114.0)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.tick_params(labelsize=8.4)
    ax_c.set_xlabel("Titan-23 Accuracy (%, $\\uparrow$)", fontsize=8.8)
    ax_c.set_ylabel("Decimal Math Retention (%, $\\uparrow$)", fontsize=8.8)
    ax_c.set_title("C. Plasticity vs. Retention (*$p=0.023$ vs. Frac-IP)", fontsize=9.2)
    ax_c.legend(loc="upper left", fontsize=8.4, frameon=True)

    # Panel D: Qwen2.5-1.5B WikiText-2 Perplexity Preservation (harmonized with B!)
    ax_d = fig.add_subplot(gs_bot[0, 1])
    base_ppl = float(llm_data["base_metrics"]["wikitext_ppl"])

    def _ppl_seeds(m: str, g: str, rk: int, fv: float | None) -> list[float]:
        fn = None if fv is None else round(float(fv), 2)
        d: dict[int, float] = {}
        for r in llm_rows:
            rf = r.get("inertia_force")
            rfn = None if rf is None else round(float(rf), 2)
            if r["method"] == m and r["granularity"] == g and int(r["rank"]) == rk and rfn == fn:
                val = r.get("wikitext_ppl", r.get("extra", {}).get("wikitext_ppl"))
                if val is not None:
                    d[int(r["seed"])] = float(val)
        return [d[s] for s in sorted(d)]

    lora_r1_v = _ppl_seeds("lora", "element", 1, None)
    lora_r8_v = _ppl_seeds("lora", "element", 8, None)

    d_specs = [
        ("Frac-IP r=1", ("fractal_ip", "element", 1, 4.2), PALETTE["fractal_ip"]),
        ("Rand-Sp r=1", ("random_sparse", "element", 1, None), PALETTE["random_sparse"]),
        ("LoRA r=1", ("lora", "element", 1, None), PALETTE["lora"]),
        ("Rand-Sp 1x1", ("random_sparse", "element", 8, None), PALETTE["random_sparse"]),
        ("Frac-IP 16x16", ("fractal_ip", "block16", 8, 4.2), "#2B5C8F"),
        ("Frac-IP 1x1", ("fractal_ip", "element", 8, 4.2), PALETTE["fractal_ip"]),
        ("Frac-Grad 1x1", ("fractal_ip_grad", "element", 8, 4.2), PALETTE["fractal_ip_grad"]),
        ("LoRA r=8", ("lora", "element", 8, None), PALETTE["lora"]),
        ("Fish-IP r=1", ("fisher_ip", "element", 1, 4.2), PALETTE["fisher_ip"]),
        ("Fish-TK r=1", ("fisher_topk", "element", 1, None), PALETTE["fisher_topk"]),
        ("Fish-IP 1x1", ("fisher_ip", "element", 8, 4.2), PALETTE["fisher_ip"]),
        ("Fish-TK 1x1", ("fisher_topk", "element", 8, None), PALETTE["fisher_topk"]),
    ]
    d_labels = []
    for base_lbl, (m, g, rk, fv), _ in d_specs:
        star = ""
        if m != "lora":
            vs = _ppl_seeds(m, g, rk, fv)
            ref = lora_r1_v if rk == 1 else lora_r8_v
            if len(vs) == len(ref) and len(vs) >= 2:
                pv = float(stats.ttest_rel(vs, ref).pvalue)
                if np.mean(vs) < np.mean(ref):
                    star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
        d_labels.append(f"{base_lbl.replace('x', '$\\times$')}{star}")

    cap_y = 23.6
    xd = np.arange(len(d_specs))
    raw_ppls = [float(llm_sum[k]["wikitext_ppl_mean"]) for _, k, _ in d_specs]
    raw_stds = [float(llm_sum[k]["wikitext_ppl_std"]) for _, k, _ in d_specs]
    plot_ppls = [min(v, cap_y) for v in raw_ppls]
    plot_stds = [s if v < cap_y else 0.0 for v, s in zip(raw_ppls, raw_stds, strict=True)]
    d_cols = [c for _, _, c in d_specs]
    d_hatches = ["//" if k[1] == "block16" else "" for _, k, _ in d_specs]

    ax_d.bar(
        xd,
        plot_ppls,
        yerr=plot_stds,
        capsize=2.1,
        color=d_cols,
        hatch=d_hatches,
        edgecolor="#222222",
        linewidth=0.4,
        alpha=0.90,
        width=0.66,
    )
    ax_d.axhline(
        base_ppl,
        color="#111111",
        ls="--",
        lw=1.3,
        label=f"Frozen Base (PPL {base_ppl:.2f})",
    )
    cap_idx = 0
    for xi, v in enumerate(raw_ppls):
        if v >= cap_y:
            ax_d.plot(
                [xi - 0.36, xi + 0.36],
                [cap_y - 0.45, cap_y - 0.15],
                color="white",
                lw=3.0,
                zorder=4,
            )
            ax_d.plot(
                [xi - 0.36, xi + 0.36],
                [cap_y - 0.45, cap_y - 0.15],
                color="#333333",
                lw=0.9,
                zorder=5,
            )
            exp = int(math.floor(math.log10(v)))
            mant = v / (10**exp)
            lbl_v = f"{v:.0f}" if v < 1e4 else f"${mant:.1f}\\times 10^{{{exp}}}$"
            y_pos_txt = cap_y + 0.45 + 1.50 * cap_idx
            cap_idx += 1
            ax_d.plot(
                [xi, xi],
                [cap_y, y_pos_txt - 0.10],
                color="#B22222",
                ls=":",
                lw=0.75,
                alpha=0.75,
                zorder=3,
            )
            ax_d.text(
                xi,
                y_pos_txt,
                f"$\\uparrow${lbl_v}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                fontweight="bold",
                color="#B22222",
            )
    ax_d.set_ylim(16.5, 31.2)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_labels, fontsize=8.4, rotation=34, ha="right", rotation_mode="anchor")
    ax_d.tick_params(axis="y", labelsize=8.4)
    ax_d.set_ylabel("WikiText-2 Perplexity ($\\downarrow$)", fontsize=8.8)
    ax_d.set_title("D. Language Retention (*$p<0.05$, **$p<0.01$)", fontsize=9.2)
    ax_d.legend(loc="upper left", fontsize=8.4, frameon=True)

    _save_fig(fig, out_dir, "fig8_dynamic_ordering_and_llm")


def plot_fig9_phase2_pareto_breakthrough(results_dir: Path, out_dir: Path) -> None:
    """Fig 9: Phase 2 Statistical-Physics Mechanisms (H5-H8) across Symbolic, DTD, and Qwen2.5-1.5B."""
    p2_path = results_dir / "phase2" / "phase2_summary.json"
    llm_p1_path = results_dir / "llm_qwen15b" / "llm_summary.json"
    if not p2_path.exists() or not llm_p1_path.exists():
        return

    p2_data = json.loads(p2_path.read_text(encoding="utf-8"))
    llm_p1_data = json.loads(llm_p1_path.read_text(encoding="utf-8"))

    sym_p1 = _load_jsonl(results_dir / "symbolic_runs.jsonl")
    dtd_p1 = _load_jsonl(results_dir / "dtd_runs.jsonl")
    core_p2 = _load_jsonl(results_dir / "phase2" / "phase2_core_runs.jsonl")
    sym_all = sym_p1 + [r for r in core_p2 if r.get("task_key") == "symbolic"]
    dtd_all = dtd_p1 + [r for r in core_p2 if r.get("task_key") == "dtd"]

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.7))
    fig.subplots_adjust(hspace=0.58, wspace=0.28, top=0.95, bottom=0.14, left=0.085, right=0.985)

    # Panel A: Symbolic Routing Plasticity vs. Sibling Retention (r=8, includes Hybrid-CF!)
    ax_a = axes[0, 0]
    sym_pts = [
        ("LoRA ($r=8$)", "lora", "element", 8, None, "o", PALETTE["lora"], (4.0, 12.2), "left"),
        (
            "Hybrid-CF ($1\\times 1$)",
            "hybrid_lora_cfisher",
            "element",
            8,
            4.2,
            "X",
            PALETTE["hybrid_lora_cfisher"],
            (2.0, 23.0),
            "left",
        ),
        (
            "Fisher-IP ($f=4.2$)",
            "fisher_ip",
            "element",
            8,
            4.2,
            "D",
            PALETTE["fisher_ip"],
            (31.5, 8.2),
            "center",
        ),
        (
            "Fractal-IP ($f=18$)",
            "fractal_ip",
            "element",
            8,
            18.0,
            "o",
            PALETTE["fractal_ip"],
            (38.0, 20.0),
            "right",
        ),
        (
            "Depin-Frac ($f=18$)",
            "depin_fractal_ip",
            "element",
            8,
            18.0,
            "h",
            PALETTE["depin_fractal_ip"],
            (38.0, 26.2),
            "right",
        ),
        (
            "CFisher-TopK",
            "contrastive_fisher_topk",
            "element",
            8,
            None,
            "^",
            PALETTE["contrastive_fisher_topk"],
            (38.0, 31.8),
            "right",
        ),
        (
            "Repuls-IP ($f=18$)",
            "repulsive_fractal_ip",
            "element",
            8,
            18.0,
            "P",
            PALETTE["repulsive_fractal_ip"],
            (38.0, 37.2),
            "right",
        ),
        (
            "Random-Sparse",
            "random_sparse",
            "element",
            8,
            None,
            "s",
            PALETTE["random_sparse"],
            (38.0, 42.6),
            "right",
        ),
        (
            "Depin-CF ($1\\times 1$)",
            "depin_cfisher_ip",
            "element",
            8,
            4.2,
            "X",
            PALETTE["depin_cfisher_ip"],
            (38.0, 48.0),
            "right",
        ),
        (
            "CFisher-IP ($1\\times 1$)",
            "contrastive_fisher_ip",
            "element",
            8,
            4.2,
            "D",
            PALETTE["contrastive_fisher_ip"],
            (38.0, 53.4),
            "right",
        ),
        (
            "Full-FT (100%)",
            "full_ft",
            "element",
            0,
            None,
            "*",
            PALETTE["full_ft"],
            (54.8, 54.4),
            "center",
        ),
    ]
    for lbl, m, gran, rk, fv, mk, col, (tx, ty), ha_a in sym_pts:
        xm, xs, _ = _group_stats(sym_all, m, gran, rk, fv)
        ym, ys, _ = _group_stats(
            sym_all, m, gran, rk, fv, lambda r: float(r["extra"]["sibling_retention_acc"])
        )
        if math.isnan(xm):
            continue
        xm_p, xs_p, ym_p, ys_p = 100 * xm, 100 * xs, 100 * ym, 100 * ys
        ax_a.errorbar(
            [xm_p],
            [ym_p],
            xerr=[xs_p],
            yerr=[ys_p],
            fmt=mk,
            color=col,
            markersize=7.0 if mk != "*" else 10.0,
            capsize=2.2,
            alpha=0.94,
            zorder=6,
        )
        ax_a.annotate(
            lbl,
            (xm_p, ym_p),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha_a,
            va="center",
            fontsize=8.4,
            fontweight="bold" if ("CFisher-IP" in lbl or "Depin-" in lbl) else "normal",
            color="#111111",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65, "alpha": 0.75},
            zorder=4,
        )
    ax_a.annotate(
        "+34.2 pp ret.\n($p=2.3\\times 10^{-7}$)",
        xy=(52.38, 40.5),
        xytext=(55.0, 11.5),
        ha="left",
        fontsize=8.4,
        fontweight="bold",
        color="#007366",
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.90,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": "#007366",
            "lw": 1.0,
            "ls": ":",
            "connectionstyle": "arc3,rad=0.18",
        },
    )
    ax_a.set_xlim(0.0, 71.0)
    ax_a.set_ylim(1.0, 58.0)
    ax_a.tick_params(labelsize=8.4)
    ax_a.set_xlabel("Shifted OP$_0$ Acc (%, $\\uparrow$)", fontsize=8.8)
    ax_a.set_ylabel("Sibling OP$_{1\\text{--}3}$ Ret. (%, $\\uparrow$)", fontsize=8.8)
    ax_a.set_title("A. Symbolic ($r=8$; CFisher-IP vs. Fisher-IP)", fontsize=9.2)

    # Panel B: ViT-Small DTD 8-Shot — PROGRAMMATIC paired t-tests vs Fisher-TopK!
    ax_b = axes[0, 1]
    tk_dtd_seeds = _group_stats(dtd_all, "fisher_topk", "element", 8, None)[2]
    dtd_bars = [
        ("Fish-TK 1x1", "fisher_topk", "element", 8, None, PALETTE["fisher_topk"]),
        ("Fish-IP 1x1", "fisher_ip", "element", 8, 4.2, PALETTE["fisher_ip"]),
        ("Full-FT", "full_ft", "element", 0, None, PALETTE["full_ft"]),
        (
            "CF-TopK 1x1",
            "contrastive_fisher_topk",
            "element",
            8,
            None,
            PALETTE["contrastive_fisher_topk"],
        ),
        ("Frac-IP 1x1", "fractal_ip", "element", 8, 4.2, PALETTE["fractal_ip"]),
        (
            "CF-IP 16x16",
            "contrastive_fisher_ip",
            "block16",
            8,
            4.2,
            PALETTE["contrastive_fisher_ip"],
        ),
        ("Hybrid-CF 1x1", "hybrid_lora_cfisher", "element", 8, 4.2, PALETTE["hybrid_lora_cfisher"]),
        ("Depin-CF 16x16", "depin_cfisher_ip", "block16", 8, 4.2, "#44AA66"),
        ("Depin-CF 1x1", "depin_cfisher_ip", "element", 8, 4.2, PALETTE["depin_cfisher_ip"]),
        ("LoRA r=8", "lora", "element", 8, None, PALETTE["lora"]),
    ]
    xb = np.arange(len(dtd_bars))
    bm, bs, bcols, b_hatches, b_lbls = [], [], [], [], []
    for base_lbl, m, gran, rk, fv, col in dtd_bars:
        mv, sv, vs = _group_stats(dtd_all, m, gran, rk, fv)
        bm.append(100.0 * mv)
        bs.append(100.0 * sv)
        bcols.append(col)
        b_hatches.append("//" if gran == "block16" else "")
        star = ""
        if m != "fisher_topk" and len(vs) == len(tk_dtd_seeds) and len(vs) >= 2:
            pv = float(stats.ttest_rel(vs, tk_dtd_seeds).pvalue)
            if np.mean(vs) > np.mean(tk_dtd_seeds):
                star = "***" if pv < 1e-3 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
        b_lbls.append(f"{base_lbl.replace('x', '$\\times$')}{star}")
    ax_b.bar(
        xb,
        bm,
        yerr=bs,
        capsize=2.2,
        color=bcols,
        hatch=b_hatches,
        edgecolor="#222222",
        linewidth=0.4,
        alpha=0.90,
        width=0.66,
    )
    ax_b.annotate(
        "+10.5 pp*** vs. TopK\n(+6.0 pp vs. Fish-IP,\n$p=2.1\\times 10^{-5}$)",
        xy=(8, bm[8] + bs[8] + 0.25),
        xytext=(6.2, 68.3),
        ha="center",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["depin_cfisher_ip"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["depin_cfisher_ip"], "lw": 1.0},
    )
    from matplotlib.patches import Patch

    ax_b.legend(
        handles=[
            Patch(
                facecolor="#CCCCCC",
                hatch="//",
                edgecolor="#222222",
                linewidth=0.5,
                label="$16\\times 16$ block",
            )
        ],
        loc="upper left",
        fontsize=8.4,
        frameon=True,
    )
    ax_b.set_ylim(52.0, 74.2)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(b_lbls, fontsize=8.4, rotation=34, ha="right", rotation_mode="anchor")
    ax_b.tick_params(axis="y", labelsize=8.4)
    ax_b.set_ylabel("DTD 8-Shot Top-1 Acc (%, $\\uparrow$)", fontsize=8.8)
    ax_b.set_title("B. ViT-DTD (vs. TopK: **$p<0.01$, ***$p<10^{-3}$)", fontsize=9.2)

    # Panel C: Qwen2.5-1.5B Plasticity vs. Zero-Replay Math Pareto (PROGRAMMATIC labels!)
    ax_c = axes[1, 0]
    llm_lookup: dict[tuple[str, str, int, float | None], dict[str, Any]] = {}
    for s in llm_p1_data["summary"] + p2_data["llm_summary"]:
        fv = s["inertia_force"]
        fk = None if fv is None else round(float(fv), 2)
        llm_lookup[(s["method"], s["granularity"], int(s["rank"]), fk)] = s

    c_specs = [
        (
            "Fish-TK",
            ("fisher_topk", "element", 8, None),
            "^",
            PALETTE["fisher_topk"],
            (29.5, 11.5),
            "left",
        ),
        (
            "Fish-IP",
            ("fisher_ip", "element", 8, 4.2),
            "D",
            PALETTE["fisher_ip"],
            (52.5, 11.5),
            "left",
        ),
        (
            "Hybrid-CF 1x1",
            ("hybrid_lora_cfisher", "element", 8, 4.2),
            "*",
            PALETTE["hybrid_lora_cfisher"],
            (29.5, 106.5),
            "left",
        ),
        (
            "Hybrid-CF 16x16",
            ("hybrid_lora_cfisher", "block16", 8, 4.2),
            "P",
            "#AA4477",
            (29.5, 96.0),
            "left",
        ),
        (
            "Depin-CF 1x1",
            ("depin_cfisher_ip", "element", 8, 4.2),
            "X",
            PALETTE["depin_cfisher_ip"],
            (29.5, 85.5),
            "left",
        ),
        (
            "Depin-CF 16x16",
            ("depin_cfisher_ip", "block16", 8, 4.2),
            "v",
            "#44AA66",
            (29.5, 75.0),
            "left",
        ),
        (
            "CFisher-TopK",
            ("contrastive_fisher_topk", "element", 8, None),
            "^",
            PALETTE["contrastive_fisher_topk"],
            (29.5, 64.5),
            "left",
        ),
        ("Frac-IP 16x16", ("fractal_ip", "block16", 8, 4.2), "s", "#2B5C8F", (29.5, 54.0), "left"),
        (
            "Frac-IP 1x1",
            ("fractal_ip", "element", 8, 4.2),
            "o",
            PALETTE["fractal_ip"],
            (29.5, 43.5),
            "left",
        ),
        (
            "Rand-Sp 1x1",
            ("random_sparse", "element", 8, None),
            "s",
            PALETTE["random_sparse"],
            (29.5, 33.0),
            "left",
        ),
        ("LoRA (r=8)", ("lora", "element", 8, None), "o", PALETTE["lora"], (60.2, 23.0), "center"),
    ]
    ax_c.axhline(100.0, color="#222222", ls=":", lw=1.2, label="Base (100% Math)")
    for base_lbl, key, mk, col, (tx, ty), ha_a in c_specs:
        s = llm_lookup[key]
        xm = 100.0 * float(s["exact_match_mean"])
        xs = 100.0 * float(s["exact_match_std"])
        ym = 100.0 * float(s["std_math_retention_mean"])
        ys = 100.0 * float(s["std_math_retention_std"])
        yerr_hi = min(ys, 100.0 - ym)
        yerr_lo = min(ys, ym)
        lbl = f"{base_lbl.replace('x', '$\\times$')} ({xm:.1f}, {ym:.0f}%)"
        ax_c.errorbar(
            [xm],
            [ym],
            xerr=[xs],
            yerr=[[yerr_lo], [yerr_hi]],
            fmt=mk,
            color=col,
            markersize=7.2 if mk != "*" else 10.2,
            capsize=2.2,
            alpha=0.94,
            zorder=6,
        )
        is_p2_win = any(tag in base_lbl for tag in ("Hybrid-CF", "Depin-CF 1x1", "LoRA"))
        ax_c.annotate(
            lbl,
            (xm, ym),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha_a,
            va="center",
            fontsize=8.4,
            fontweight="bold" if is_p2_win else "normal",
            color="#111111",
            bbox={
                "boxstyle": "round,pad=0.06",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6, "alpha": 0.72},
            zorder=4,
        )
    ax_c.set_xlim(29.0, 69.0)
    ax_c.set_ylim(-6.0, 114.0)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.tick_params(labelsize=8.4)
    ax_c.set_xlabel("Titan-23 Accuracy (%, $\\uparrow$)", fontsize=8.8)
    ax_c.set_ylabel("Decimal Math Retention (%, $\\uparrow$)", fontsize=8.8)
    ax_c.set_title("C. Qwen2.5-1.5B ($r=8, K=2.18$M)", fontsize=9.6)
    ax_c.legend(loc="lower left", bbox_to_anchor=(0.01, 0.16), fontsize=8.4, frameon=True)

    # Panel D: Qwen2.5-1.5B WikiText-2 Perplexity Preservation (includes Rand-Sp r=8!)
    ax_d = axes[1, 1]
    base_ppl = float(llm_p1_data["base_metrics"]["wikitext_ppl"])
    llm_p1_rows = _load_jsonl(results_dir / "llm_qwen15b" / "llm_runs.jsonl")
    llm_p2_rows = _load_jsonl(results_dir / "phase2" / "phase2_llm_runs.jsonl")
    all_llm_r = llm_p1_rows + llm_p2_rows

    def _ppl_seeds_p2(m: str, g: str, rk: int, fv: float | None) -> list[float]:
        fn = None if fv is None else round(float(fv), 2)
        d: dict[int, float] = {}
        for r in all_llm_r:
            rf = r.get("inertia_force")
            rfn = None if rf is None else round(float(rf), 2)
            if r["method"] == m and r["granularity"] == g and int(r["rank"]) == rk and rfn == fn:
                val = r.get("wikitext_ppl", r.get("extra", {}).get("wikitext_ppl"))
                if val is not None:
                    d[int(r["seed"])] = float(val)
        return [d[s] for s in sorted(d)]

    lora_r8_ref = _ppl_seeds_p2("lora", "element", 8, None)

    d_specs = [
        ("Depin-CF 1x1", ("depin_cfisher_ip", "element", 8, 4.2), PALETTE["depin_cfisher_ip"]),
        (
            "CFisher-IP 1x1",
            ("contrastive_fisher_ip", "element", 8, 4.2),
            PALETTE["contrastive_fisher_ip"],
        ),
        ("Depin-CF 16x16", ("depin_cfisher_ip", "block16", 8, 4.2), "#44AA66"),
        (
            "CF-TopK 1x1",
            ("contrastive_fisher_topk", "element", 8, None),
            PALETTE["contrastive_fisher_topk"],
        ),
        (
            "Hybrid-CF 1x1",
            ("hybrid_lora_cfisher", "element", 8, 4.2),
            PALETTE["hybrid_lora_cfisher"],
        ),
        ("Hybrid-CF 16x16", ("hybrid_lora_cfisher", "block16", 8, 4.2), "#AA4477"),
        (
            "Repuls-IP 1x1",
            ("repulsive_fractal_ip", "element", 8, 4.2),
            PALETTE["repulsive_fractal_ip"],
        ),
        ("Rand-Sp 1x1", ("random_sparse", "element", 8, None), PALETTE["random_sparse"]),
        ("Frac-IP 16x16", ("fractal_ip", "block16", 8, 4.2), "#2B5C8F"),
        ("Frac-IP 1x1", ("fractal_ip", "element", 8, 4.2), PALETTE["fractal_ip"]),
        ("LoRA r=8", ("lora", "element", 8, None), PALETTE["lora"]),
    ]
    d_lbls = []
    for base_lbl, (m, g, rk, fv), _ in d_specs:
        star = ""
        if m != "lora":
            vs = _ppl_seeds_p2(m, g, rk, fv)
            if len(vs) == len(lora_r8_ref) and len(vs) >= 2:
                pv = float(stats.ttest_rel(vs, lora_r8_ref).pvalue)
                if np.mean(vs) < np.mean(lora_r8_ref):
                    star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
        d_lbls.append(f"{base_lbl.replace('x', '$\\times$')}{star}")

    xd = np.arange(len(d_specs))
    dm = [float(llm_lookup[k]["wikitext_ppl_mean"]) for _, k, _ in d_specs]
    ds = [float(llm_lookup[k]["wikitext_ppl_std"]) for _, k, _ in d_specs]
    dcols = [c for _, _, c in d_specs]
    d_hatches = ["//" if k[1] == "block16" else "" for _, k, _ in d_specs]
    ax_d.bar(
        xd,
        dm,
        yerr=ds,
        capsize=2.1,
        color=dcols,
        hatch=d_hatches,
        edgecolor="#222222",
        linewidth=0.4,
        alpha=0.90,
        width=0.66,
    )
    ax_d.axhline(
        base_ppl,
        color="#111111",
        ls="--",
        lw=1.3,
        label=f"Frozen Base (PPL {base_ppl:.2f})",
    )
    ax_d.annotate(
        "17.79 ($-3.23$ vs. LoRA,\n$p=0.0034$)",
        xy=(0, dm[0] + ds[0] + 0.06),
        xytext=(2.9, 20.15),
        ha="center",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["depin_cfisher_ip"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["depin_cfisher_ip"], "lw": 1.0},
    )
    ax_d.set_ylim(16.8, 22.1)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_lbls, fontsize=8.4, rotation=34, ha="right", rotation_mode="anchor")
    ax_d.tick_params(axis="y", labelsize=8.4)
    ax_d.set_ylabel("WikiText-2 Perplexity ($\\downarrow$)", fontsize=8.8)
    ax_d.set_title("D. Language Preservation (*$p<0.05$, **$p<0.01$)", fontsize=9.2)
    ax_d.legend(loc="upper left", fontsize=8.4, frameon=True)

    _save_fig(fig, out_dir, "fig9_phase2_pareto_breakthrough")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Fractal-PEFT publication figures")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--only-fig8", action="store_true")
    parser.add_argument("--only-fig9", action="store_true")
    args = parser.parse_args()

    _setup_style()
    if args.only_fig8:
        plot_fig8_dynamic_ordering_and_llm(args.results_dir, args.out_dir)
        return
    if args.only_fig9:
        plot_fig9_phase2_pareto_breakthrough(args.results_dir, args.out_dir)
        return
    all_runs = _load_all_runs(args.results_dir)
    plot_fig1_masks_and_df(args.out_dir)
    plot_fig2_score_vs_df_domains(all_runs, args.out_dir)
    plot_fig3_erank_and_spectra(all_runs, args.out_dir)
    plot_fig4_ordered_vs_permuted_h3(all_runs, args.out_dir)
    plot_fig5_fisher_ultrasparse_h4(all_runs, args.out_dir)
    plot_fig6_forgetting_and_retention(all_runs, args.out_dir)
    plot_fig7_granularity_comparison(all_runs, args.out_dir)
    plot_fig8_dynamic_ordering_and_llm(args.results_dir, args.out_dir)
    plot_fig9_phase2_pareto_breakthrough(args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
