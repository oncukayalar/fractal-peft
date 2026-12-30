"""Sequential single-GPU runner for Phase 2 statistical-physics PEFT mechanisms (H5-H8).

Evaluates:
  - H5: Porous-Media Contrastive Fisher Percolation (`contrastive_fisher_ip` vs `contrastive_fisher_topk` & `fisher_ip`)
  - H6: Coulomb Bipartite Degree-Repulsive Percolation (`repulsive_fractal_ip` vs `fractal_ip` & `random_sparse`)
  - H7: Backbone-Locked Thermal Depinning Regrowth (`depin_fractal_ip` & `depin_cfisher_ip`)
  - H8: Bit-Exact Matched-Budget Hybrid (`hybrid_lora_cfisher`, r_lora=1 + r_sparse=r-1)

Benchmarks (executed sequentially on RTX 4080 SUPER with resumable JSONL checkpoints):
  1. Symbolic Compositional Routing (`r=8`, `1x1` & `16x16`, 5 seeds)
  2. ViT-Small/16 Few-Shot Visual Shift (`DTD` & `EuroSAT`, `r=8`, `1x1` & `16x16`, 5 seeds)
  3. Qwen/Qwen2.5-1.5B 1.54B Causal LLM (`Titan-23` CoT + Zero-Replay WikiText-2 & Decimal Math, `r=1` & `r=8`, 3 seeds)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from fractal_peft import assert_exact_budget_parity
from fractal_peft.ordering import OrderedAxisCache
from fractal_peft.tasks.llm import (
    LLMCalibrationCache,
    build_standard_math_retention_set,
    build_titan31_splits,
    load_llm_and_tokenizer,
    load_wikitext_retention_paragraphs,
    run_llm_peft_experiment,
)
from fractal_peft.tasks.symbolic import ensure_symbolic_base, run_symbolic_experiment
from fractal_peft.tasks.vision import run_vision_experiment

LR_GRID = (3e-4, 1e-3, 3e-3, 1e-2)
LLM_LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3)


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


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()


def _run_key(rec: dict[str, Any]) -> tuple[str, str, str, int, float | None, int, str]:
    fv = rec.get("inertia_force")
    fn = None if fv is None else round(float(fv), 4)
    tkey = str(rec.get("task_key", rec.get("task", "")))
    return (
        tkey,
        str(rec["method"]),
        str(rec["granularity"]),
        int(rec["rank"]),
        fn,
        int(rec["seed"]),
        str(rec.get("split", "test")),
    )


def _paired_test(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
    arr_a = np.asarray(a_vals, dtype=np.float64)
    arr_b = np.asarray(b_vals, dtype=np.float64)
    diff = arr_a - arr_b
    if diff.size < 2 or np.allclose(diff, 0.0):
        p_t = 1.0
    else:
        p_t = float(stats.ttest_rel(arr_a, arr_b).pvalue)
    return {
        "mean_a": float(np.mean(arr_a)),
        "std_a": float(np.std(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "std_b": float(np.std(arr_b)),
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff)),
        "t_pvalue": p_t,
    }


def run_symbolic_and_vision_phase2(
    results_dir: Path,
    out_dir: Path,
    device: str,
) -> dict[str, Any]:
    base_lrs = json.loads((results_dir / "lr_calibration.json").read_text(encoding="utf-8"))[
        "selected"
    ]
    runs_path = out_dir / "phase2_core_runs.jsonl"
    lr_path = out_dir / "phase2_core_lr_calibration.json"

    existing = _load_jsonl(runs_path)
    done_keys = {_run_key(r) for r in existing}

    # 1. Calibrate hybrid_lora_cfisher LR on disjoint validation splits
    if lr_path.exists():
        hybrid_lrs: dict[str, float] = json.loads(lr_path.read_text(encoding="utf-8"))
    else:
        hybrid_lrs = {}

    ensure_symbolic_base(device=device)
    sym_cache = OrderedAxisCache()

    for task in ("symbolic", "dtd", "eurosat"):
        for gran in ("element", "block16"):
            hkey = f"{task}:hybrid:{gran}"
            if hkey in hybrid_lrs:
                continue
            best_lr = 3e-3
            best_score = -1e18
            for cand_lr in LLM_LR_GRID:
                scores: list[float] = []
                for vseed in (0, 1):
                    if task == "symbolic":
                        res = run_symbolic_experiment(
                            method="hybrid_lora_cfisher",
                            rank=8,
                            granularity=gran,
                            inertia_force=4.2,
                            lr=cand_lr,
                            seed=vseed,
                            split="val",
                            device=device,
                            ordering_cache=sym_cache,
                        )
                    else:
                        res = run_vision_experiment(
                            dataset_name=task,
                            method="hybrid_lora_cfisher",
                            rank=8,
                            granularity=gran,
                            inertia_force=4.2,
                            lr=cand_lr,
                            seed=vseed,
                            split="val",
                            device=device,
                        )
                    scores.append(float(res.primary_metric))
                mean_sc = float(np.mean(scores))
                if mean_sc > best_score:
                    best_score = mean_sc
                    best_lr = float(cand_lr)
            hybrid_lrs[hkey] = best_lr
            out_dir.mkdir(parents=True, exist_ok=True)
            lr_path.write_text(json.dumps(hybrid_lrs, indent=2), encoding="utf-8")
            print(f"[LR-Calib] {hkey} -> best_lr={best_lr} (val={best_score:.4f})", flush=True)

    def _get_lr(task: str, method: str, gran: str) -> float:
        if method == "hybrid_lora_cfisher":
            return float(hybrid_lrs[f"{task}:hybrid:{gran}"])
        fam = f"sparse:{gran}"
        t_entry = base_lrs[task]
        val = t_entry[fam]
        return float(val["best_lr"] if isinstance(val, dict) else val)

    # 2. Execute 5-seed test matrix across Symbolic, DTD, EuroSAT
    core_specs: list[tuple[str, str, str, int, float | None]] = [
        # Symbolic element r=8
        ("symbolic", "repulsive_fractal_ip", "element", 8, 4.2),
        ("symbolic", "repulsive_fractal_ip", "element", 8, 18.0),
        ("symbolic", "contrastive_fisher_topk", "element", 8, None),
        ("symbolic", "contrastive_fisher_ip", "element", 8, 4.2),
        ("symbolic", "contrastive_fisher_ip", "element", 8, 18.0),
        ("symbolic", "depin_fractal_ip", "element", 8, 4.2),
        ("symbolic", "depin_fractal_ip", "element", 8, 18.0),
        ("symbolic", "depin_cfisher_ip", "element", 8, 4.2),
        ("symbolic", "hybrid_lora_cfisher", "element", 8, 4.2),
        # Symbolic block16 r=8
        ("symbolic", "repulsive_fractal_ip", "block16", 8, 4.2),
        ("symbolic", "contrastive_fisher_ip", "block16", 8, 4.2),
        ("symbolic", "depin_cfisher_ip", "block16", 8, 4.2),
        ("symbolic", "hybrid_lora_cfisher", "block16", 8, 4.2),
        # DTD element & block16 r=8
        ("dtd", "repulsive_fractal_ip", "element", 8, 4.2),
        ("dtd", "contrastive_fisher_topk", "element", 8, None),
        ("dtd", "contrastive_fisher_ip", "element", 8, 4.2),
        ("dtd", "depin_fractal_ip", "element", 8, 4.2),
        ("dtd", "depin_cfisher_ip", "element", 8, 4.2),
        ("dtd", "hybrid_lora_cfisher", "element", 8, 4.2),
        ("dtd", "repulsive_fractal_ip", "block16", 8, 4.2),
        ("dtd", "contrastive_fisher_ip", "block16", 8, 4.2),
        ("dtd", "depin_cfisher_ip", "block16", 8, 4.2),
        ("dtd", "hybrid_lora_cfisher", "block16", 8, 4.2),
        # EuroSAT element & block16 r=8
        ("eurosat", "repulsive_fractal_ip", "element", 8, 4.2),
        ("eurosat", "contrastive_fisher_ip", "element", 8, 4.2),
        ("eurosat", "depin_cfisher_ip", "element", 8, 4.2),
        ("eurosat", "hybrid_lora_cfisher", "element", 8, 4.2),
        ("eurosat", "contrastive_fisher_ip", "block16", 8, 4.2),
        ("eurosat", "hybrid_lora_cfisher", "block16", 8, 4.2),
    ]

    for task, method, gran, rk, fv in core_specs:
        lr = _get_lr(task, method, gran)
        f_arg = 4.2 if fv is None else float(fv)
        for seed in range(5):
            rkey = (
                task,
                method,
                gran,
                rk,
                None if fv is None else round(float(fv), 4),
                seed,
                "test",
            )
            if rkey in done_keys:
                continue
            if task == "symbolic":
                res = run_symbolic_experiment(
                    method=method,
                    rank=rk,
                    granularity=gran,
                    inertia_force=f_arg,
                    lr=lr,
                    seed=seed,
                    split="test",
                    device=device,
                    ordering_cache=sym_cache,
                )
            else:
                res = run_vision_experiment(
                    dataset_name=task,
                    method=method,
                    rank=rk,
                    granularity=gran,
                    inertia_force=f_arg,
                    lr=lr,
                    seed=seed,
                    split="test",
                    device=device,
                )
            rec = res.to_dict()
            rec["task_key"] = task
            _append_jsonl(runs_path, rec)
            done_keys.add(rkey)
            existing.append(rec)
            ret_str = ""
            if "sibling_retention_acc" in rec["extra"]:
                ret_str = f" sib_ret={rec['extra']['sibling_retention_acc']:.4f}"
            print(
                f"[Core] {task:8s} | {method:23s} | {gran:7s} | f={str(fv):4s} | seed={seed} "
                f"-> score={rec['primary_metric']:.4f}{ret_str} erank={rec['mean_erank']:.1f}",
                flush=True,
            )

    # Verify exact-K parity per task across all Phase 2 + Phase 1 methods
    for task in ("symbolic", "dtd", "eurosat"):
        p1 = _load_jsonl(results_dir / f"{task}_runs.jsonl")
        p2 = [r for r in existing if r.get("task_key") == task]
        counts = {
            f"{r['method']}:{r['granularity']}": int(r["adapter_params"])
            for r in (p1 + p2)
            if int(r["rank"]) == 8 and r["method"] != "full_ft"
        }
        assert_exact_budget_parity(counts)

    return {"runs_count": len(existing), "hybrid_lrs": hybrid_lrs}


def run_llm_phase2(
    results_dir: Path,
    out_dir: Path,
    model_name: str,
    device: str,
) -> dict[str, Any]:
    llm_p1_dir = results_dir / "llm_qwen15b"
    base_metrics = json.loads((llm_p1_dir / "llm_base_metrics.json").read_text(encoding="utf-8"))
    p1_lrs = json.loads((llm_p1_dir / "llm_lr_calibration.json").read_text(encoding="utf-8"))
    sparse_el_lr = float(p1_lrs["selected"]["sparse:element"])
    sparse_bl_lr = float(p1_lrs["selected"]["sparse:block16"])

    runs_path = out_dir / "phase2_llm_runs.jsonl"
    lr_path = out_dir / "phase2_llm_lr_calibration.json"
    existing = _load_jsonl(runs_path)
    done_keys = {_run_key(r) for r in existing}

    print(f"Loading {model_name} on {device} for Phase 2 LLM evaluation...", flush=True)
    model, tok = load_llm_and_tokenizer(model_name, device=device)
    splits = build_titan31_splits(train_per_template=28, val_per_template=8, test_per_template=20)
    wiki = load_wikitext_retention_paragraphs(max_paragraphs=48)
    std_math = build_standard_math_retention_set(count=60)
    cache = LLMCalibrationCache(knn=32)
    model_tag = model_name.split("/")[-1]

    # 1. Validation LR calibration for hybrid_lora_cfisher (element & block16)
    if lr_path.exists():
        llm_hybrid_lrs: dict[str, float] = json.loads(lr_path.read_text(encoding="utf-8"))
    else:
        llm_hybrid_lrs = {}

    for gran in ("element", "block16"):
        hkey = f"hybrid:{gran}"
        if hkey in llm_hybrid_lrs:
            continue
        best_lr = 3e-3
        best_acc = -1.0
        best_nll = 1e18
        for cand_lr in LLM_LR_GRID:
            res = run_llm_peft_experiment(
                model=model,
                tokenizer=tok,
                splits=splits,
                wiki_paragraphs=wiki,
                std_math_items=std_math,
                base_metrics=base_metrics,
                method="hybrid_lora_cfisher",
                rank=8,
                granularity=gran,
                inertia_force=4.2,
                lr=cand_lr,
                seed=0,
                split="val",
                epochs=6,
                batch_size=8,
                grad_accum_steps=2,
                eval_batch_size=32,
                device=device,
                calib_cache=cache,
                model_tag=model_tag,
            )
            acc = float(res.primary_metric)
            nll = float(res.extra["completion_nll"])
            print(
                f"[LLM-LR] {hkey} lr={cand_lr} -> val_acc={acc:.4f} val_nll={nll:.4f}",
                flush=True,
            )
            if (acc > best_acc + 1e-6) or (abs(acc - best_acc) <= 1e-6 and nll < best_nll):
                best_acc = acc
                best_nll = nll
                best_lr = float(cand_lr)
        llm_hybrid_lrs[hkey] = best_lr
        out_dir.mkdir(parents=True, exist_ok=True)
        lr_path.write_text(json.dumps(llm_hybrid_lrs, indent=2), encoding="utf-8")
        print(f"[LLM-LR] Selected {hkey} -> {best_lr} (val_acc={best_acc:.4f})", flush=True)

    # 2. 3-Seed Phase 2 LLM test matrix (r=1 ultra-sparse & r=8 element + block16)
    llm_specs: list[tuple[str, str, int, float | None]] = [
        # Ultra-sparse r=1 (K = 272,384, 0.21% density)
        ("contrastive_fisher_topk", "element", 1, None),
        ("contrastive_fisher_ip", "element", 1, 4.2),
        ("depin_cfisher_ip", "element", 1, 4.2),
        # Rank-8 1x1 element (K = 2,179,072, 1.68% density)
        ("repulsive_fractal_ip", "element", 8, 4.2),
        ("contrastive_fisher_topk", "element", 8, None),
        ("contrastive_fisher_ip", "element", 8, 4.2),
        ("depin_fractal_ip", "element", 8, 4.2),
        ("depin_cfisher_ip", "element", 8, 4.2),
        ("hybrid_lora_cfisher", "element", 8, 4.2),
        # Rank-8 16x16 block16 (K = 2,179,072, 1.68% density)
        ("contrastive_fisher_ip", "block16", 8, 4.2),
        ("depin_cfisher_ip", "block16", 8, 4.2),
        ("hybrid_lora_cfisher", "block16", 8, 4.2),
    ]

    tkey = f"{model_tag}_titan31"
    for method, gran, rk, fv in llm_specs:
        if method == "hybrid_lora_cfisher":
            lr = float(llm_hybrid_lrs[f"hybrid:{gran}"])
        else:
            lr = sparse_el_lr if gran == "element" else sparse_bl_lr
        f_arg = 4.2 if fv is None else float(fv)
        for seed in range(3):
            rkey = (
                tkey,
                method,
                gran,
                rk,
                None if fv is None else round(float(fv), 4),
                seed,
                "test",
            )
            if rkey in done_keys:
                continue
            res = run_llm_peft_experiment(
                model=model,
                tokenizer=tok,
                splits=splits,
                wiki_paragraphs=wiki,
                std_math_items=std_math,
                base_metrics=base_metrics,
                method=method,
                rank=rk,
                granularity=gran,
                inertia_force=f_arg,
                lr=lr,
                seed=seed,
                split="test",
                epochs=6,
                batch_size=8,
                grad_accum_steps=2,
                eval_batch_size=32,
                device=device,
                calib_cache=cache,
                model_tag=model_tag,
            )
            rec = res.to_dict()
            rec["task_key"] = tkey
            _append_jsonl(runs_path, rec)
            done_keys.add(rkey)
            existing.append(rec)
            ext = rec["extra"]
            print(
                f"[LLM] r={rk} {gran:7s} | {method:23s} | seed={seed} -> "
                f"Titan23={rec['primary_metric']:.4f} WikiPPL={ext['wikitext_ppl']:.2f} "
                f"MathRet={ext['std_math_retention_acc']:.4f} erank={rec['mean_erank']:.1f} "
                f"({rec['wall_time_sec']:.1f}s)",
                flush=True,
            )

    p1_llm = _load_jsonl(llm_p1_dir / "llm_runs.jsonl")
    for rk in (1, 8):
        counts = {
            f"{r['method']}:{r['granularity']}": int(r["adapter_params"])
            for r in (p1_llm + existing)
            if int(r["rank"]) == rk
        }
        assert_exact_budget_parity(counts)

    return {"llm_runs_count": len(existing), "llm_hybrid_lrs": llm_hybrid_lrs}


def build_phase2_summary(results_dir: Path, out_dir: Path) -> dict[str, Any]:
    core_p2 = _load_jsonl(out_dir / "phase2_core_runs.jsonl")
    llm_p2 = _load_jsonl(out_dir / "phase2_llm_runs.jsonl")
    llm_p1 = _load_jsonl(results_dir / "llm_qwen15b" / "llm_runs.jsonl")

    def _collect(
        rows: list[dict[str, Any]],
        task_filter: str | None,
        method: str,
        gran: str,
        rank: int,
        fv: float | None = None,
        metric_fn: Any = None,
    ) -> list[float]:
        if metric_fn is None:
            metric_fn = lambda r: float(r["primary_metric"])  # noqa: E731
        fn = None if fv is None else round(float(fv), 4)
        by_s: dict[int, float] = {}
        for r in rows:
            tk = r.get("task_key", r.get("task"))
            if task_filter is not None and tk != task_filter:
                continue
            rf = r.get("inertia_force")
            rfn = None if rf is None else round(float(rf), 4)
            if (
                r["method"] == method
                and r["granularity"] == gran
                and int(r["rank"]) == rank
                and rfn == fn
            ):
                by_s[int(r["seed"])] = float(metric_fn(r))
        return [by_s[s] for s in sorted(by_s)]

    # Aggregate core groups
    core_summary: list[dict[str, Any]] = []
    for task in ("symbolic", "dtd", "eurosat"):
        p1_rows = _load_jsonl(results_dir / f"{task}_runs.jsonl")
        for r in p1_rows:
            r["task_key"] = task
        merged = p1_rows + [r for r in core_p2 if r.get("task_key") == task]
        seen_cfgs = sorted(
            {
                (
                    r["method"],
                    r["granularity"],
                    int(r["rank"]),
                    None if r["inertia_force"] is None else round(float(r["inertia_force"]), 2),
                )
                for r in core_p2
                if r.get("task_key") == task
            },
            key=lambda x: (x[1], x[0], -1.0 if x[3] is None else x[3]),
        )
        for m, gran, rk, fv in seen_cfgs:
            vals = _collect(merged, task, m, gran, rk, fv)
            ers = _collect(merged, task, m, gran, rk, fv, lambda r: float(r["mean_erank"]))
            entry: dict[str, Any] = {
                "task": task,
                "method": m,
                "granularity": gran,
                "rank": rk,
                "inertia_force": fv,
                "n_seeds": len(vals),
                "score_mean": float(np.mean(vals)),
                "score_std": float(np.std(vals)),
                "erank_mean": float(np.mean(ers)),
            }
            if task == "symbolic":
                rets = _collect(
                    merged,
                    task,
                    m,
                    gran,
                    rk,
                    fv,
                    lambda r: float(r["extra"]["sibling_retention_acc"]),
                )
                entry["sibling_retention_mean"] = float(np.mean(rets))
                entry["sibling_retention_std"] = float(np.std(rets))
                entry["combined_mean"] = 0.5 * (
                    entry["score_mean"] + entry["sibling_retention_mean"]
                )
            core_summary.append(entry)

    # Aggregate LLM groups (Phase 2)
    merged_llm = llm_p1 + llm_p2
    llm_summary: list[dict[str, Any]] = []
    seen_llm = sorted(
        {
            (
                r["method"],
                r["granularity"],
                int(r["rank"]),
                None if r["inertia_force"] is None else round(float(r["inertia_force"]), 2),
            )
            for r in llm_p2
        },
        key=lambda x: (x[2], x[1], x[0]),
    )
    for m, gran, rk, fv in seen_llm:
        acc = _collect(merged_llm, None, m, gran, rk, fv)
        ppl = _collect(
            merged_llm, None, m, gran, rk, fv, lambda r: float(r["extra"]["wikitext_ppl"])
        )
        mret = _collect(
            merged_llm, None, m, gran, rk, fv, lambda r: float(r["extra"]["std_math_retention_acc"])
        )
        er = _collect(merged_llm, None, m, gran, rk, fv, lambda r: float(r["mean_erank"]))
        sp = _collect(merged_llm, None, m, gran, rk, fv, lambda r: float(r["spanning_fraction"]))
        llm_summary.append(
            {
                "method": m,
                "granularity": gran,
                "rank": rk,
                "inertia_force": fv,
                "n_seeds": len(acc),
                "exact_match_mean": float(np.mean(acc)),
                "exact_match_std": float(np.std(acc)),
                "wikitext_ppl_mean": float(np.mean(ppl)),
                "wikitext_ppl_std": float(np.std(ppl)),
                "std_math_retention_mean": float(np.mean(mret)),
                "std_math_retention_std": float(np.std(mret)),
                "erank_mean": float(np.mean(er)),
                "spanning_fraction_mean": float(np.mean(sp)),
            }
        )

    # Key paired hypothesis tests H5-H8 on Qwen2.5-1.5B and Symbolic
    sym_p1 = _load_jsonl(results_dir / "symbolic_runs.jsonl")
    for r in sym_p1:
        r["task_key"] = "symbolic"
    sym_all = sym_p1 + [r for r in core_p2 if r.get("task_key") == "symbolic"]

    paired_tests: dict[str, Any] = {
        "H5_llm_r1_cfisher_ip_vs_cfisher_topk_acc": _paired_test(
            _collect(merged_llm, None, "contrastive_fisher_ip", "element", 1, 4.2),
            _collect(merged_llm, None, "contrastive_fisher_topk", "element", 1, None),
        ),
        "H5_llm_r1_cfisher_ip_vs_fisher_ip_math_ret": _paired_test(
            _collect(
                merged_llm,
                None,
                "contrastive_fisher_ip",
                "element",
                1,
                4.2,
                lambda r: float(r["extra"]["std_math_retention_acc"]),
            ),
            _collect(
                merged_llm,
                None,
                "fisher_ip",
                "element",
                1,
                4.2,
                lambda r: float(r["extra"]["std_math_retention_acc"]),
            ),
        ),
        "H5_llm_r8_cfisher_ip_vs_fisher_ip_math_ret": _paired_test(
            _collect(
                merged_llm,
                None,
                "contrastive_fisher_ip",
                "element",
                8,
                4.2,
                lambda r: float(r["extra"]["std_math_retention_acc"]),
            ),
            _collect(
                merged_llm,
                None,
                "fisher_ip",
                "element",
                8,
                4.2,
                lambda r: float(r["extra"]["std_math_retention_acc"]),
            ),
        ),
        "H5_symbolic_r8_cfisher_ip_vs_fisher_ip_sib_ret": _paired_test(
            _collect(
                sym_all,
                "symbolic",
                "contrastive_fisher_ip",
                "element",
                8,
                4.2,
                lambda r: float(r["extra"]["sibling_retention_acc"]),
            ),
            _collect(
                sym_all,
                "symbolic",
                "fisher_ip",
                "element",
                8,
                4.2,
                lambda r: float(r["extra"]["sibling_retention_acc"]),
            ),
        ),
        "H6_symbolic_r8_repulsive_vs_fractal_ip_f42_acc": _paired_test(
            _collect(sym_all, "symbolic", "repulsive_fractal_ip", "element", 8, 4.2),
            _collect(sym_all, "symbolic", "fractal_ip", "element", 8, 4.2),
        ),
        "H7_llm_r8_depin_cfisher_vs_cfisher_acc": _paired_test(
            _collect(merged_llm, None, "depin_cfisher_ip", "element", 8, 4.2),
            _collect(merged_llm, None, "contrastive_fisher_ip", "element", 8, 4.2),
        ),
        "H8_llm_r8_hybrid_vs_lora_acc": _paired_test(
            _collect(merged_llm, None, "hybrid_lora_cfisher", "element", 8, 4.2),
            _collect(merged_llm, None, "lora", "element", 8, None),
        ),
        "H8_llm_r8_hybrid_vs_lora_math_ret": _paired_test(
            _collect(
                merged_llm,
                None,
                "hybrid_lora_cfisher",
                "element",
                8,
                4.2,
                lambda r: float(r["extra"]["std_math_retention_acc"]),
            ),
            _collect(
                merged_llm,
                None,
                "lora",
                "element",
                8,
                None,
                lambda r: float(r["extra"]["std_math_retention_acc"]),
            ),
        ),
        "H8_llm_r8_hybrid_block16_vs_lora_math_ret": _paired_test(
            _collect(
                merged_llm,
                None,
                "hybrid_lora_cfisher",
                "block16",
                8,
                4.2,
                lambda r: float(r["extra"]["std_math_retention_acc"]),
            ),
            _collect(
                merged_llm,
                None,
                "lora",
                "element",
                8,
                None,
                lambda r: float(r["extra"]["std_math_retention_acc"]),
            ),
        ),
    }

    summary = {
        "core_runs": len(core_p2),
        "llm_runs": len(llm_p2),
        "core_summary": core_summary,
        "llm_summary": llm_summary,
        "paired_tests": paired_tests,
    }
    out_path = out_dir / "phase2_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Phase 2 summary -> {out_path}", flush=True)
    return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(repo_root / "checkpoints" / "hf_cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    parser = argparse.ArgumentParser(description="Run Phase 2 Fractal-PEFT benchmarks (H5-H8)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase2"))
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    run_symbolic_and_vision_phase2(args.results_dir, args.out_dir, device=args.device)
    run_llm_phase2(args.results_dir, args.out_dir, model_name=args.model_name, device=args.device)
    summary = build_phase2_summary(args.results_dir, args.out_dir)
    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(
        f"Phase 2 complete in {elapsed_min:.2f} min "
        f"(core={summary['core_runs']}, llm={summary['llm_runs']}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
