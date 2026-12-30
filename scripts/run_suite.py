"""Sequential RTX 4080 SUPER benchmark runner for Fractal-PEFT (Stage 4)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

from fractal_peft.adapters import assert_exact_budget_parity
from fractal_peft.ordering import OrderedAxisCache
from fractal_peft.tasks import (
    DEFAULT_F_VALUES,
    FISHER_F_VALUES,
    LR_GRID_FULL,
    LR_GRID_PEFT,
    TaskRunResult,
)
from fractal_peft.tasks.symbolic import run_symbolic_experiment
from fractal_peft.tasks.vision import run_vision_experiment
from fractal_peft.tasks.walker import run_walker_experiment

DOMAIN_ORDER: tuple[str, ...] = ("symbolic", "walker", "eurosat", "dtd")
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CALIB_SEEDS: tuple[int, ...] = (0, 1)
ULTRASPARSE_F_VALUES: tuple[float, ...] = (1.0, 4.2, 18.0)


@dataclass(frozen=True)
class SweepSpec:
    """Single benchmark run configuration."""

    task: str
    method: str
    granularity: str
    rank: int
    inertia_force: float | None
    lr_family: str


def _task_epochs(task: str) -> dict[str, Any]:
    if task == "symbolic":
        return {"epochs": 40, "batch_size": 64}
    if task == "walker":
        return {"epochs": 40, "batch_size": 256}
    if task == "eurosat":
        return {"epochs": 30, "batch_size": 32}
    if task == "dtd":
        return {"epochs": 25, "batch_size": 32}
    raise ValueError(f"Unknown task {task!r}")


def _run_single(
    task: str,
    method: str,
    granularity: str,
    rank: int,
    inertia_force: float | None,
    lr: float,
    seed: int,
    split: str,
    device: str,
    ordering_cache: OrderedAxisCache,
) -> TaskRunResult:
    cfg = _task_epochs(task)
    f_val = 4.2 if inertia_force is None else float(inertia_force)
    eff_rank = max(1, int(rank))

    if task == "symbolic":
        res = run_symbolic_experiment(
            method=method,
            rank=eff_rank,
            granularity=granularity,
            inertia_force=f_val,
            lr=lr,
            seed=seed,
            split=split,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            device=device,
            ordering_cache=ordering_cache,
        )
    elif task == "walker":
        res = run_walker_experiment(
            method=method,
            rank=eff_rank,
            granularity=granularity,
            inertia_force=f_val,
            lr=lr,
            seed=seed,
            split=split,
            epochs=cfg["epochs"],
            device=device,
            ordering_cache=ordering_cache,
        )
    elif task in ("eurosat", "dtd"):
        res = run_vision_experiment(
            dataset_name=task,
            method=method,
            rank=eff_rank,
            granularity=granularity,
            inertia_force=f_val,
            lr=lr,
            seed=seed,
            split=split,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            device=device,
            ordering_cache=ordering_cache,
        )
    else:
        raise ValueError(f"Unknown task {task!r}")

    if not math.isfinite(res.primary_metric):
        raise RuntimeError(f"Non-finite primary_metric in {task}/{method}/seed={seed}")
    return res


def _canonical_task(rec: dict[str, Any]) -> str:
    if "task_key" in rec:
        return str(rec["task_key"])
    t = str(rec["task"])
    if t == "modular_routing_shift":
        return "symbolic"
    if t == "walker2d_perturbed":
        return "walker"
    return t


def _run_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    f_val = rec.get("inertia_force")
    f_norm = None if f_val is None else round(float(f_val), 4)
    return (
        _canonical_task(rec),
        str(rec["method"]),
        str(rec["granularity"]),
        int(rec["rank"]),
        f_norm,
        int(rec["seed"]),
        str(rec["split"]),
    )


def _calib_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    return (
        _canonical_task(rec),
        str(rec["lr_family"]),
        str(rec["granularity"]),
        round(float(rec["lr"]), 10),
        int(rec["seed"]),
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_lr_calibration(
    tasks: tuple[str, ...],
    output_dir: Path,
    device: str,
    resume: bool,
    caches: dict[str, OrderedAxisCache],
) -> dict[str, Any]:
    """Calibrate LR per task × method family (lora, sparse-element, sparse-block16, full_ft)."""
    calib_jsonl = output_dir / "lr_calibration_runs.jsonl"
    if not resume and calib_jsonl.exists():
        calib_jsonl.unlink()

    existing = _load_jsonl(calib_jsonl) if resume else []
    seen = {_calib_key(r) for r in existing}

    calib_configs: list[tuple[str, str, str, float | None, tuple[float, ...]]] = [
        ("lora", "lora", "element", None, LR_GRID_PEFT),
        ("sparse", "fractal_ip", "element", 4.2, LR_GRID_PEFT),
        ("sparse", "fractal_ip", "block16", 4.2, LR_GRID_PEFT),
        ("full_ft", "full_ft", "element", None, LR_GRID_FULL),
    ]

    for task in tasks:
        print(f"\n=== [Calibrate] Task: {task} ===", flush=True)
        for lr_family, method, granularity, f_val, grid in calib_configs:
            for lr in grid:
                for seed in CALIB_SEEDS:
                    key = (task, lr_family, granularity, round(float(lr), 10), int(seed))
                    if key in seen:
                        continue
                    res = _run_single(
                        task=task,
                        method=method,
                        granularity=granularity,
                        rank=8,
                        inertia_force=f_val,
                        lr=lr,
                        seed=seed,
                        split="val",
                        device=device,
                        ordering_cache=caches[task],
                    )
                    rec = res.to_dict()
                    rec["task_key"] = task
                    rec["lr_family"] = lr_family
                    _append_jsonl(calib_jsonl, rec)
                    existing.append(rec)
                    seen.add(key)
                    print(
                        f"  [val] {task:8s} | {lr_family:7s} {granularity:7s} lr={lr:.0e} "
                        f"seed={seed} -> {res.primary_metric_name}={res.primary_metric:.4f} "
                        f"({res.wall_time_sec:.2f}s)",
                        flush=True,
                    )
                    _cleanup_cuda()

    # Aggregate best LR per (task, lr_family, granularity)
    grouped: dict[tuple[str, str, str, float], list[float]] = defaultdict(list)
    for r in existing:
        grouped[
            (_canonical_task(r), str(r["lr_family"]), str(r["granularity"]), float(r["lr"]))
        ].append(float(r["primary_metric"]))

    selected: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    grid_summary: list[dict[str, Any]] = []
    for task in tasks:
        for lr_family, _, granularity, _, grid in calib_configs:
            best_lr = float(grid[0])
            best_score = -float("inf")
            lr_means: dict[str, float] = {}
            for lr in grid:
                vals = grouped.get((task, lr_family, granularity, float(lr)), [])
                if vals:
                    m = float(np.mean(vals))
                    s = float(np.std(vals))
                    lr_means[f"{lr:.0e}"] = m
                    grid_summary.append(
                        {
                            "task": task,
                            "lr_family": lr_family,
                            "granularity": granularity,
                            "lr": float(lr),
                            "mean_val_metric": m,
                            "std_val_metric": s,
                            "n": len(vals),
                        }
                    )
                    if m > best_score:
                        best_score = m
                        best_lr = float(lr)
            key_name = f"{lr_family}:{granularity}"
            selected[task][key_name] = {
                "best_lr": best_lr,
                "best_val_metric": best_score,
                "grid_means": lr_means,
            }

    payload = {"selected": dict(selected), "grid_summary": grid_summary}
    calib_json = output_dir / "lr_calibration.json"
    calib_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved LR calibration to {calib_json}", flush=True)
    return payload


def _build_sweep_specs(task: str) -> list[SweepSpec]:
    specs: list[SweepSpec] = []

    # 1. Primary element sweeps at r in {4, 8} (17 configs x 2 = 34)
    for rank in (4, 8):
        specs.append(SweepSpec(task, "lora", "element", rank, None, "lora"))
        specs.append(SweepSpec(task, "random_sparse", "element", rank, None, "sparse"))
        specs.append(SweepSpec(task, "fisher_topk", "element", rank, None, "sparse"))
        for f in DEFAULT_F_VALUES:
            specs.append(SweepSpec(task, "fractal_ip", "element", rank, f, "sparse"))
            specs.append(SweepSpec(task, "fractal_ip_permuted", "element", rank, f, "sparse"))
        for f in FISHER_F_VALUES:
            specs.append(SweepSpec(task, "fisher_ip", "element", rank, f, "sparse"))

    # 2. Block-sparse (16x16) at r = 8 (16 sparse/fractal configs; LoRA r=8 is shared)
    specs.append(SweepSpec(task, "random_sparse", "block16", 8, None, "sparse"))
    specs.append(SweepSpec(task, "fisher_topk", "block16", 8, None, "sparse"))
    for f in DEFAULT_F_VALUES:
        specs.append(SweepSpec(task, "fractal_ip", "block16", 8, f, "sparse"))
        specs.append(SweepSpec(task, "fractal_ip_permuted", "block16", 8, f, "sparse"))
    for f in FISHER_F_VALUES:
        specs.append(SweepSpec(task, "fisher_ip", "block16", 8, f, "sparse"))

    # 3. Full fine-tuning ceiling (1 config)
    specs.append(SweepSpec(task, "full_ft", "element", 0, None, "full_ft"))

    # 4. Ultra-sparse H1/H4 element sweep: r=1 on all 4 tasks, plus r=2 on symbolic & walker
    ultra_ranks = (1, 2) if task in ("symbolic", "walker") else (1,)
    for rank in ultra_ranks:
        specs.append(SweepSpec(task, "lora", "element", rank, None, "lora"))
        specs.append(SweepSpec(task, "random_sparse", "element", rank, None, "sparse"))
        specs.append(SweepSpec(task, "fisher_topk", "element", rank, None, "sparse"))
        for f in ULTRASPARSE_F_VALUES:
            specs.append(SweepSpec(task, "fractal_ip", "element", rank, f, "sparse"))
        for f in FISHER_F_VALUES:
            specs.append(SweepSpec(task, "fisher_ip", "element", rank, f, "sparse"))

    return specs


def _resolve_lr(calib: dict[str, Any], spec: SweepSpec) -> float:
    task_sel = calib["selected"][spec.task]
    if spec.lr_family == "lora":
        return float(task_sel["lora:element"]["best_lr"])
    if spec.lr_family == "full_ft":
        return float(task_sel["full_ft:element"]["best_lr"])
    return float(task_sel[f"sparse:{spec.granularity}"]["best_lr"])


def run_test_sweep(
    tasks: tuple[str, ...],
    output_dir: Path,
    device: str,
    resume: bool,
    calib: dict[str, Any],
    caches: dict[str, OrderedAxisCache],
) -> dict[str, list[dict[str, Any]]]:
    """Execute the 5-seed test sweep sequentially per task and verify bit-exact budget parity."""
    all_records: dict[str, list[dict[str, Any]]] = {}

    for task in tasks:
        jsonl_path = output_dir / f"{task}_runs.jsonl"
        if not resume and jsonl_path.exists():
            jsonl_path.unlink()
        rows = _load_jsonl(jsonl_path) if resume else []
        seen = {_run_key(r) for r in rows}
        specs = _build_sweep_specs(task)
        total_planned = len(specs) * len(SEEDS)
        print(
            f"\n=== [Sweep] Task: {task} ({len(specs)} configs x {len(SEEDS)} seeds = {total_planned} runs) ===",
            flush=True,
        )

        completed_now = 0
        for spec in specs:
            lr = _resolve_lr(calib, spec)
            for seed in SEEDS:
                f_norm = None if spec.inertia_force is None else round(float(spec.inertia_force), 4)
                key = (
                    spec.task,
                    spec.method,
                    spec.granularity,
                    int(spec.rank),
                    f_norm,
                    int(seed),
                    "test",
                )
                if key in seen:
                    continue
                res = _run_single(
                    task=spec.task,
                    method=spec.method,
                    granularity=spec.granularity,
                    rank=spec.rank,
                    inertia_force=spec.inertia_force,
                    lr=lr,
                    seed=seed,
                    split="test",
                    device=device,
                    ordering_cache=caches[task],
                )
                rec = res.to_dict()
                rec["task_key"] = spec.task
                rec["rank"] = int(spec.rank)
                if spec.inertia_force is None:
                    rec["inertia_force"] = None
                _append_jsonl(jsonl_path, rec)
                rows.append(rec)
                seen.add(key)
                completed_now += 1
                f_str = f"f={spec.inertia_force:.1f}" if spec.inertia_force is not None else "f=NA"
                print(
                    f"  [{len(rows):3d}/{total_planned}] {task:8s} | {spec.method:19s} "
                    f"{spec.granularity:7s} r={spec.rank} {f_str:6s} lr={lr:.0e} s={seed} "
                    f"-> {res.primary_metric_name}={res.primary_metric:.4f} "
                    f"erank={res.mean_erank:.1f} ({res.wall_time_sec:.2f}s)",
                    flush=True,
                )
                _cleanup_cuda()

        # Verify bit-exact adapter_params parity across PEFT methods per (granularity, rank)
        parity_buckets: dict[tuple[str, int], dict[str, int]] = defaultdict(dict)
        for r in rows:
            if r["method"] == "full_ft":
                continue
            gran = str(r["granularity"])
            rk = int(r["rank"])
            m_key = f"{r['method']}(f={r['inertia_force']})"
            parity_buckets[(gran, rk)][m_key] = int(r["adapter_params"])
        for (gran, rk), counts in parity_buckets.items():
            # At block16 r=8, LoRA r=8 is in element r=8 bucket; compare both together
            if gran == "block16" and rk == 8 and ("element", 8) in parity_buckets:
                merged = dict(counts)
                merged["lora(element_r8)"] = parity_buckets[("element", 8)]["lora(f=None)"]
                assert_exact_budget_parity(merged)
            else:
                assert_exact_budget_parity(counts)

        all_records[task] = rows
        print(
            f"  [Parity OK] Verified exact adapter_params parity across all {len(rows)} records for {task}.",
            flush=True,
        )

    return all_records


def _paired_stats(a: list[float], b: list[float]) -> dict[str, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff))
    if np.allclose(diff, 0.0):
        return {
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "t_stat": 0.0,
            "t_pvalue": 1.0,
            "wilcoxon_pvalue": 1.0,
        }
    t_res = stats.ttest_rel(arr_a, arr_b)
    try:
        w_res = stats.wilcoxon(arr_a, arr_b)
        w_p = float(w_res.pvalue)
    except ValueError:
        w_p = 1.0
    return {
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "t_stat": float(t_res.statistic),
        "t_pvalue": float(t_res.pvalue),
        "wilcoxon_pvalue": w_p,
    }


def _extract_seed_aligned(
    rows: list[dict[str, Any]],
    method: str,
    granularity: str,
    rank: int,
    inertia_force: float | None,
    metric_fn: Any,
) -> list[float]:
    f_target = None if inertia_force is None else round(float(inertia_force), 4)
    by_seed: dict[int, float] = {}
    for r in rows:
        rf = r.get("inertia_force")
        rf_norm = None if rf is None else round(float(rf), 4)
        if (
            r["method"] == method
            and r["granularity"] == granularity
            and int(r["rank"]) == int(rank)
            and rf_norm == f_target
        ):
            by_seed[int(r["seed"])] = float(metric_fn(r))
    return [by_seed[s] for s in SEEDS if s in by_seed]


def aggregate_and_analyze(
    output_dir: Path,
    tasks: tuple[str, ...],
) -> None:
    """Aggregate 5-seed summary CSV/JSON and compute paired hypothesis tests for H1-H4."""
    all_rows: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        p = output_dir / f"{task}_runs.jsonl"
        if p.exists():
            all_rows[task] = _load_jsonl(p)

    grouped: dict[tuple[str, str, str, int, float | None], list[dict[str, Any]]] = defaultdict(list)
    for task, rows in all_rows.items():
        for r in rows:
            rf = r.get("inertia_force")
            rf_norm = None if rf is None else round(float(rf), 4)
            grouped[
                (task, str(r["method"]), str(r["granularity"]), int(r["rank"]), rf_norm)
            ].append(r)

    summary_rows: list[dict[str, Any]] = []
    for (task, method, gran, rank, f_val), grp in sorted(
        grouped.items(),
        key=lambda kv: (kv[0][0], kv[0][2], kv[0][3], kv[0][1], kv[0][4] or 0.0),
    ):
        prim = [float(x["primary_metric"]) for x in grp]
        eranks = [float(x["mean_erank"]) for x in grp]
        df_int = [
            float(x["mean_df_intrinsic"])
            for x in grp
            if x.get("mean_df_intrinsic") is not None
            and not math.isnan(float(x["mean_df_intrinsic"]))
        ]
        df_mask = [
            float(x["mean_df_mask"])
            for x in grp
            if x.get("mean_df_mask") is not None and not math.isnan(float(x["mean_df_mask"]))
        ]
        span_frac = [
            float(x["spanning_fraction"])
            for x in grp
            if x.get("spanning_fraction") is not None
            and not math.isnan(float(x["spanning_fraction"]))
        ]

        row_out: dict[str, Any] = {
            "task": task,
            "method": method,
            "granularity": gran,
            "rank": rank,
            "inertia_force": f_val,
            "n_seeds": len(grp),
            "lr": float(grp[0]["lr"]),
            "adapter_params": int(grp[0]["adapter_params"]),
            "total_trainable_params": int(grp[0]["total_trainable_params"]),
            "primary_metric_name": str(grp[0]["primary_metric_name"]),
            "primary_mean": float(np.mean(prim)),
            "primary_std": float(np.std(prim)),
            "primary_min": float(np.min(prim)),
            "primary_max": float(np.max(prim)),
            "erank_mean": float(np.mean(eranks)),
            "erank_std": float(np.std(eranks)),
            "df_intrinsic_mean": float(np.mean(df_int)) if df_int else float("nan"),
            "df_mask_mean": float(np.mean(df_mask)) if df_mask else float("nan"),
            "spanning_fraction_mean": float(np.mean(span_frac)) if span_frac else float("nan"),
            "wall_time_mean_sec": float(np.mean([float(x["wall_time_sec"]) for x in grp])),
        }

        # Task-specific secondary metrics
        if task == "symbolic":
            sib = [float(x["extra"]["sibling_retention_acc"]) for x in grp]
            drop = [float(x["extra"]["forgetting_drop"]) for x in grp]
            comb = [float(x["extra"]["combined_score"]) for x in grp]
            row_out["sibling_retention_mean"] = float(np.mean(sib))
            row_out["sibling_retention_std"] = float(np.std(sib))
            row_out["forgetting_drop_mean"] = float(np.mean(drop))
            row_out["combined_score_mean"] = float(np.mean(comb))
            row_out["combined_score_std"] = float(np.std(comb))
        elif task == "walker":
            dmse = [float(x["extra"]["dynamics_mse"]) for x in grp]
            hor = [float(x["extra"]["survival_horizon"]) for x in grp]
            cret = [float(x["extra"]["clean_retention_return"]) for x in grp]
            row_out["dynamics_mse_mean"] = float(np.mean(dmse))
            row_out["dynamics_mse_std"] = float(np.std(dmse))
            row_out["survival_horizon_mean"] = float(np.mean(hor))
            row_out["clean_retention_mean"] = float(np.mean(cret))
            row_out["clean_retention_std"] = float(np.std(cret))

        summary_rows.append(row_out)

    # Save CSV
    all_fields: list[str] = []
    for r in summary_rows:
        for k in r:
            if k not in all_fields:
                all_fields.append(k)
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=all_fields)
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(r)

    # Compute H1-H4 paired hypothesis tests
    hyp_tests: dict[str, Any] = {"H1": [], "H2": [], "H3": [], "H4": []}
    for task, rows in all_rows.items():
        # H1: best Fractal-IP vs Random-Sparse and LoRA across element ranks present
        avail_ranks = sorted(
            {
                int(r["rank"])
                for r in rows
                if r["granularity"] == "element" and r["method"] == "fractal_ip"
            }
        )
        for rk in avail_ranks:
            f_cands = sorted(
                {
                    float(r["inertia_force"])
                    for r in rows
                    if r["granularity"] == "element"
                    and r["method"] == "fractal_ip"
                    and int(r["rank"]) == rk
                }
            )
            best_f = max(
                f_cands,
                key=lambda fv: float(
                    np.mean(
                        _extract_seed_aligned(
                            rows, "fractal_ip", "element", rk, fv, lambda x: x["primary_metric"]
                        )
                    )
                ),
            )
            fip_scores = _extract_seed_aligned(
                rows, "fractal_ip", "element", rk, best_f, lambda x: x["primary_metric"]
            )
            rnd_scores = _extract_seed_aligned(
                rows, "random_sparse", "element", rk, None, lambda x: x["primary_metric"]
            )
            lora_scores = _extract_seed_aligned(
                rows, "lora", "element", rk, None, lambda x: x["primary_metric"]
            )
            fip_erank = _extract_seed_aligned(
                rows, "fractal_ip", "element", rk, best_f, lambda x: x["mean_erank"]
            )
            lora_erank = _extract_seed_aligned(
                rows, "lora", "element", rk, None, lambda x: x["mean_erank"]
            )
            if len(fip_scores) == len(rnd_scores) == 5:
                hyp_tests["H1"].append(
                    {
                        "task": task,
                        "rank": rk,
                        "best_f": best_f,
                        "fractal_ip_mean": float(np.mean(fip_scores)),
                        "random_sparse_mean": float(np.mean(rnd_scores)),
                        "lora_mean": float(np.mean(lora_scores)),
                        "vs_random_sparse": _paired_stats(fip_scores, rnd_scores),
                        "vs_lora": _paired_stats(fip_scores, lora_scores),
                        "fractal_ip_erank": float(np.mean(fip_erank)),
                        "lora_erank": float(np.mean(lora_erank)),
                    }
                )

        # H2: Optimal f* and D_f* per task at r in {4, 8}
        for rk in (4, 8):
            curve = []
            for fv in DEFAULT_F_VALUES:
                sc = _extract_seed_aligned(
                    rows, "fractal_ip", "element", rk, fv, lambda x: x["primary_metric"]
                )
                di = _extract_seed_aligned(
                    rows, "fractal_ip", "element", rk, fv, lambda x: x["mean_df_intrinsic"]
                )
                dm = _extract_seed_aligned(
                    rows, "fractal_ip", "element", rk, fv, lambda x: x["mean_df_mask"]
                )
                if sc:
                    curve.append(
                        {
                            "f": fv,
                            "mean": float(np.mean(sc)),
                            "std": float(np.std(sc)),
                            "df_intrinsic": float(np.mean(di)),
                            "df_mask": float(np.mean(dm)),
                        }
                    )
            if curve:
                best_pt = max(curve, key=lambda c: c["mean"])
                hyp_tests["H2"].append({"task": task, "rank": rk, "best": best_pt, "curve": curve})

        # H3: Fractal-IP (Ordered) vs Fractal-IP-Permuted across f and r in {4, 8}
        for gran in ("element", "block16"):
            rks = (4, 8) if gran == "element" else (8,)
            for rk in rks:
                for fv in DEFAULT_F_VALUES:
                    ord_sc = _extract_seed_aligned(
                        rows, "fractal_ip", gran, rk, fv, lambda x: x["primary_metric"]
                    )
                    perm_sc = _extract_seed_aligned(
                        rows, "fractal_ip_permuted", gran, rk, fv, lambda x: x["primary_metric"]
                    )
                    if len(ord_sc) == len(perm_sc) == 5:
                        hyp_tests["H3"].append(
                            {
                                "task": task,
                                "granularity": gran,
                                "rank": rk,
                                "f": fv,
                                "ordered_mean": float(np.mean(ord_sc)),
                                "permuted_mean": float(np.mean(perm_sc)),
                                "paired": _paired_stats(ord_sc, perm_sc),
                            }
                        )

        # H4: Fisher-IP vs Fisher-TopK across available element ranks
        for rk in avail_ranks:
            best_f = max(
                FISHER_F_VALUES,
                key=lambda fv: float(
                    np.mean(
                        _extract_seed_aligned(
                            rows, "fisher_ip", "element", rk, fv, lambda x: x["primary_metric"]
                        )
                    )
                ),
            )
            fip_sc = _extract_seed_aligned(
                rows, "fisher_ip", "element", rk, best_f, lambda x: x["primary_metric"]
            )
            ftk_sc = _extract_seed_aligned(
                rows, "fisher_topk", "element", rk, None, lambda x: x["primary_metric"]
            )
            if len(fip_sc) == len(ftk_sc) == 5:
                hyp_tests["H4"].append(
                    {
                        "task": task,
                        "rank": rk,
                        "best_f": best_f,
                        "fisher_ip_mean": float(np.mean(fip_sc)),
                        "fisher_topk_mean": float(np.mean(ftk_sc)),
                        "paired": _paired_stats(fip_sc, ftk_sc),
                    }
                )

    summary_json = output_dir / "summary.json"
    summary_json.write_text(
        json.dumps({"summary": summary_rows, "hypothesis_tests": hyp_tests}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved aggregated summary to {csv_path} and {summary_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential Fractal-PEFT benchmark runner")
    parser.add_argument(
        "--domain",
        choices=("symbolic", "walker", "eurosat", "dtd", "all"),
        default="all",
    )
    parser.add_argument(
        "--phase",
        choices=("calibrate", "sweep", "analyze", "all"),
        default="all",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = DOMAIN_ORDER if args.domain == "all" else (args.domain,)
    caches = {t: OrderedAxisCache() for t in tasks}
    t0 = time.perf_counter()

    calib_path = args.output_dir / "lr_calibration.json"
    calib: dict[str, Any] | None = None
    if args.phase in ("calibrate", "all"):
        calib = run_lr_calibration(
            tasks=tasks,
            output_dir=args.output_dir,
            device=args.device,
            resume=args.resume,
            caches=caches,
        )
    elif calib_path.exists():
        calib = json.loads(calib_path.read_text(encoding="utf-8"))

    if args.phase in ("sweep", "all"):
        if calib is None:
            raise RuntimeError(
                f"Calibration file {calib_path} missing; run --phase calibrate first"
            )
        run_test_sweep(
            tasks=tasks,
            output_dir=args.output_dir,
            device=args.device,
            resume=args.resume,
            calib=calib,
            caches=caches,
        )

    if args.phase in ("sweep", "analyze", "all"):
        aggregate_and_analyze(output_dir=args.output_dir, tasks=DOMAIN_ORDER)

    print(f"\nDone in {(time.perf_counter() - t0) / 60.0:.2f} minutes.", flush=True)


if __name__ == "__main__":
    main()
