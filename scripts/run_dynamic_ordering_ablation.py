"""Sequential 5-seed ablation comparing Dynamic Gradient-Covariance vs. Static W0 vs. Permuted Ordering."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

from fractal_peft.adapters import assert_exact_budget_parity
from fractal_peft.ordering import OrderedAxisCache
from fractal_peft.tasks.symbolic import run_symbolic_experiment
from fractal_peft.tasks.vision import run_vision_experiment
from fractal_peft.tasks.walker import run_walker_experiment

TASKS = ("symbolic", "walker", "eurosat", "dtd")
SEEDS = (0, 1, 2, 3, 4)
DYN_CONFIGS: tuple[tuple[str, float], ...] = (
    ("fractal_ip_grad", 1.0),
    ("fractal_ip_grad", 4.2),
    ("fractal_ip_grad", 18.0),
    ("fisher_ip_grad", 4.2),
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def _key(rec: dict[str, Any]) -> tuple[Any, ...]:
    tk = str(rec.get("task_key", rec["task"]))
    return (
        tk,
        str(rec["method"]),
        str(rec["granularity"]),
        int(rec["rank"]),
        round(float(rec["inertia_force"]), 4),
        int(rec["seed"]),
    )


def _paired(a: list[float], b: list[float]) -> dict[str, float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "std_diff": 0.0, "t_pvalue": 1.0, "wilcoxon_pvalue": 1.0}
    t_p = float(stats.ttest_rel(aa, bb).pvalue)
    try:
        w_p = float(stats.wilcoxon(aa, bb).pvalue)
    except ValueError:
        w_p = 1.0
    return {
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff)),
        "t_pvalue": t_p,
        "wilcoxon_pvalue": w_p,
    }


def _seed_vals(
    rows: list[dict[str, Any]],
    method: str,
    gran: str,
    rank: int,
    f_val: float | None,
) -> list[float]:
    fn = None if f_val is None else round(float(f_val), 4)
    by_s: dict[int, float] = {}
    for r in rows:
        rf = r.get("inertia_force")
        rfn = None if rf is None else round(float(rf), 4)
        if (
            r["method"] == method
            and r["granularity"] == gran
            and int(r["rank"]) == rank
            and rfn == fn
        ):
            by_s[int(r["seed"])] = float(r["primary_metric"])
    return [by_s[s] for s in SEEDS if s in by_s]


def main() -> None:
    results_dir = Path("results")
    calib = json.loads((results_dir / "lr_calibration.json").read_text(encoding="utf-8"))
    out_jsonl = results_dir / "dynamic_ordering_runs.jsonl"
    existing = _load_jsonl(out_jsonl)
    seen = {_key(r) for r in existing}
    t0 = time.perf_counter()

    for task in TASKS:
        cache = OrderedAxisCache()
        total = len(DYN_CONFIGS) * 2 * len(SEEDS)
        done_t = sum(1 for r in existing if r.get("task_key") == task)
        print(f"\n=== [Dynamic Ordering Ablation] Task: {task} ({total} runs) ===", flush=True)

        for gran in ("element", "block16"):
            lr = float(calib["selected"][task][f"sparse:{gran}"]["best_lr"])
            for method, fv in DYN_CONFIGS:
                for seed in SEEDS:
                    k = (task, method, gran, 8, round(fv, 4), seed)
                    if k in seen:
                        continue
                    if task == "symbolic":
                        res = run_symbolic_experiment(
                            method=method,
                            rank=8,
                            granularity=gran,
                            inertia_force=fv,
                            lr=lr,
                            seed=seed,
                            split="test",
                            epochs=40,
                            batch_size=64,
                            device="cuda",
                            ordering_cache=cache,
                        )
                    elif task == "walker":
                        res = run_walker_experiment(
                            method=method,
                            rank=8,
                            granularity=gran,
                            inertia_force=fv,
                            lr=lr,
                            seed=seed,
                            split="test",
                            epochs=40,
                            device="cuda",
                            ordering_cache=cache,
                        )
                    else:
                        ep = 30 if task == "eurosat" else 25
                        res = run_vision_experiment(
                            dataset_name=task,
                            method=method,
                            rank=8,
                            granularity=gran,
                            inertia_force=fv,
                            lr=lr,
                            seed=seed,
                            split="test",
                            epochs=ep,
                            batch_size=32,
                            device="cuda",
                            ordering_cache=cache,
                        )

                    rec = res.to_dict()
                    rec["task_key"] = task
                    rec["inertia_force"] = float(fv)
                    _append_jsonl(out_jsonl, rec)
                    existing.append(rec)
                    seen.add(k)
                    done_t += 1
                    print(
                        f"  [{done_t:2d}/{total}] {task:8s} | {method:16s} {gran:7s} r=8 f={fv:4.1f} "
                        f"s={seed} -> {res.primary_metric:.4f} ({res.wall_time_sec:.2f}s)",
                        flush=True,
                    )
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    # Paired comparisons against baseline Stage 4 logs
    comparisons: list[dict[str, Any]] = []
    for task in TASKS:
        base_rows = _load_jsonl(results_dir / f"{task}_runs.jsonl")
        dyn_rows = [r for r in existing if r.get("task_key") == task]

        # Verify bit-exact adapter_params parity with Stage 4 r=8
        ref_k = int(
            next(r["adapter_params"] for r in base_rows if r["method"] == "lora" and r["rank"] == 8)
        )
        counts = {"lora_r8": ref_k}
        for r in dyn_rows:
            counts[f"{r['method']}_{r['granularity']}_f{r['inertia_force']}"] = int(
                r["adapter_params"]
            )
        assert_exact_budget_parity(counts)

        for gran in ("element", "block16"):
            for fv in (1.0, 4.2, 18.0):
                dyn_v = _seed_vals(dyn_rows, "fractal_ip_grad", gran, 8, fv)
                stat_v = _seed_vals(base_rows, "fractal_ip", gran, 8, fv)
                perm_v = _seed_vals(base_rows, "fractal_ip_permuted", gran, 8, fv)
                comparisons.append(
                    {
                        "task": task,
                        "family": "fractal_ip",
                        "granularity": gran,
                        "rank": 8,
                        "f": fv,
                        "grad_ordered_mean": float(np.mean(dyn_v)),
                        "grad_ordered_std": float(np.std(dyn_v)),
                        "static_ordered_mean": float(np.mean(stat_v)),
                        "static_ordered_std": float(np.std(stat_v)),
                        "permuted_mean": float(np.mean(perm_v)),
                        "permuted_std": float(np.std(perm_v)),
                        "grad_vs_static": _paired(dyn_v, stat_v),
                        "grad_vs_permuted": _paired(dyn_v, perm_v),
                    }
                )

            f_dyn = _seed_vals(dyn_rows, "fisher_ip_grad", gran, 8, 4.2)
            f_stat = _seed_vals(base_rows, "fisher_ip", gran, 8, 4.2)
            f_topk = _seed_vals(base_rows, "fisher_topk", gran, 8, None)
            comparisons.append(
                {
                    "task": task,
                    "family": "fisher_ip",
                    "granularity": gran,
                    "rank": 8,
                    "f": 4.2,
                    "grad_ordered_mean": float(np.mean(f_dyn)),
                    "grad_ordered_std": float(np.std(f_dyn)),
                    "static_ordered_mean": float(np.mean(f_stat)),
                    "static_ordered_std": float(np.std(f_stat)),
                    "fisher_topk_mean": float(np.mean(f_topk)),
                    "fisher_topk_std": float(np.std(f_topk)),
                    "grad_vs_static": _paired(f_dyn, f_stat),
                    "grad_vs_topk": _paired(f_dyn, f_topk),
                }
            )

    summary_path = results_dir / "dynamic_ordering_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "total_runs": len(existing),
                "wall_minutes": (time.perf_counter() - t0) / 60.0,
                "comparisons": comparisons,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved dynamic ordering summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
