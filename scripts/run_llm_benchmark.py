"""Sequential Multi-Billion Causal LM PEFT Benchmark Runner (Local or Colab H100).

Evaluates `Qwen/Qwen2.5-7B` (or any GQA Causal LM / `tiny-qwen-test`) with:
  1. Fair held-out validation LR calibration (`lora`, `sparse:element`, `sparse:block16`).
  2. Multi-seed matched-budget evaluation at r=8 (`1x1` & `16x16` block-sparse) and
     ultra-sparse r=1 (`0.137%` attention density on Qwen2.5-7B).
  3. Simultaneous tracking of Titan-31 Compositional Reasoning Exact-Match, Step-1 Accuracy,
     Completion NLL, WikiText-2 Perplexity Retention, and Standard Decimal Math Retention.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

from fractal_peft.adapters import assert_exact_budget_parity
from fractal_peft.tasks.llm import (
    LLMCalibrationCache,
    build_standard_math_retention_set,
    build_titan31_splits,
    evaluate_retention_metrics,
    evaluate_titan_accuracy,
    load_llm_and_tokenizer,
    load_wikitext_retention_paragraphs,
    run_llm_peft_experiment,
)

LLM_LR_GRID: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def _run_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    fv = rec.get("inertia_force")
    fn = None if fv is None else round(float(fv), 4)
    return (
        str(rec["method"]),
        str(rec["granularity"]),
        int(rec["rank"]),
        fn,
        int(rec["seed"]),
        str(rec["split"]),
    )


def _paired(a: list[float], b: list[float]) -> dict[str, float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    if aa.size < 2 or np.allclose(diff, 0.0):
        return {"mean_diff": float(np.mean(diff)), "std_diff": 0.0, "t_pvalue": 1.0}
    return {
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff)),
        "t_pvalue": float(stats.ttest_rel(aa, bb).pvalue),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Fractal-PEFT Causal LM Benchmark")
    ap.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B")
    ap.add_argument("--output-dir", type=Path, default=Path("out"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=24)
    ap.add_argument("--train-per-template", type=int, default=32)
    ap.add_argument("--val-per-template", type=int, default=10)
    ap.add_argument("--test-per-template", type=int, default=30)
    ap.add_argument("--wiki-paragraphs", type=int, default=64)
    ap.add_argument("--std-math-count", type=int, default=80)
    ap.add_argument("--smoke-fast", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    t_start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_tag = args.model_name.split("/")[-1]
    dev = torch.device(
        args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    )

    print(f"Loading model {args.model_name} on {dev}...", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    model, tokenizer = load_llm_and_tokenizer(args.model_name, device=str(dev))

    splits = build_titan31_splits(
        train_per_template=args.train_per_template,
        val_per_template=args.val_per_template,
        test_per_template=args.test_per_template,
    )
    wiki_paras = load_wikitext_retention_paragraphs(max_paragraphs=args.wiki_paragraphs)
    std_math = build_standard_math_retention_set(count=args.std_math_count)

    # Evaluate untouched base model once
    base_file = args.output_dir / "llm_base_metrics.json"
    if args.resume and base_file.exists():
        base_metrics = json.loads(base_file.read_text(encoding="utf-8"))
    else:
        print("Evaluating zero-shot frozen base model...", flush=True)
        b_titan = evaluate_titan_accuracy(
            model, splits["test"], tokenizer, batch_size=args.eval_batch_size, device=dev
        )
        b_ret = evaluate_retention_metrics(
            model, tokenizer, wiki_paras, std_math, batch_size=args.eval_batch_size, device=dev
        )
        base_metrics = {**b_titan, **b_ret}
        base_file.write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")
    print(f"Base metrics: {base_metrics}", flush=True)

    calib_cache = LLMCalibrationCache(knn=32)

    # Phase 1: Held-out validation LR calibration (seed=0, r=8)
    calib_file = args.output_dir / "llm_lr_calibration.json"
    if args.resume and calib_file.exists():
        lr_selected = json.loads(calib_file.read_text(encoding="utf-8"))["selected"]
    else:
        print("\n=== [Phase 1] Validation LR Calibration ===", flush=True)
        lr_selected: dict[str, float] = {}
        calib_records: list[dict[str, Any]] = []
        lr_grid = (1e-3,) if args.smoke_fast else LLM_LR_GRID
        for fam_key, method, gran, fv in (
            ("lora:element", "lora", "element", 4.2),
            ("sparse:element", "fractal_ip", "element", 4.2),
            ("sparse:block16", "fractal_ip", "block16", 4.2),
        ):
            best_lr = lr_grid[0]
            best_key = (-1.0, float("inf"))  # maximize val exact_match, tie-break by lower NLL
            for lr in lr_grid:
                res = run_llm_peft_experiment(
                    model=model,
                    tokenizer=tokenizer,
                    splits=splits,
                    wiki_paragraphs=wiki_paras,
                    std_math_items=std_math,
                    base_metrics=base_metrics,
                    method=method,
                    rank=8,
                    granularity=gran,
                    inertia_force=fv,
                    lr=lr,
                    seed=0,
                    split="val",
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum_steps=args.grad_accum,
                    eval_batch_size=args.eval_batch_size,
                    device=str(dev),
                    calib_cache=calib_cache,
                    model_tag=model_tag,
                )
                nll = float(res.extra["completion_nll"])
                score_tuple = (round(res.primary_metric, 6), -nll)
                if score_tuple > best_key:
                    best_key = score_tuple
                    best_lr = lr
                calib_records.append(
                    {
                        "family": fam_key,
                        "lr": lr,
                        "val_exact_match": res.primary_metric,
                        "val_nll": nll,
                        "wall_sec": res.wall_time_sec,
                    }
                )
                print(
                    f"  [val] {fam_key:15s} lr={lr:.0e} -> acc={res.primary_metric:.4f} "
                    f"nll={nll:.4f} ({res.wall_time_sec:.1f}s)",
                    flush=True,
                )
            lr_selected[fam_key] = float(best_lr)
        calib_file.write_text(
            json.dumps({"selected": lr_selected, "records": calib_records}, indent=2),
            encoding="utf-8",
        )
    print(f"Selected LRs: {lr_selected}", flush=True)

    # Phase 2: Multi-seed matched-budget sweep (19 configs covering H1-H4, Dynamic H3, and 16x16 block-sparse)
    sweep_specs: list[tuple[str, str, int, float | None, str]] = [
        # r=8 element (1x1)
        ("lora", "element", 8, None, "lora:element"),
        ("random_sparse", "element", 8, None, "sparse:element"),
        ("fisher_topk", "element", 8, None, "sparse:element"),
        ("fractal_ip", "element", 8, 1.0, "sparse:element"),
        ("fractal_ip", "element", 8, 4.2, "sparse:element"),
        ("fractal_ip", "element", 8, 18.0, "sparse:element"),
        ("fractal_ip_grad", "element", 8, 4.2, "sparse:element"),
        ("fractal_ip_permuted", "element", 8, 4.2, "sparse:element"),
        ("fisher_ip", "element", 8, 1.0, "sparse:element"),
        ("fisher_ip", "element", 8, 4.2, "sparse:element"),
        # r=8 block16 (16x16 hardware-aligned blocks; LoRA r=8 shared)
        ("random_sparse", "block16", 8, None, "sparse:block16"),
        ("fractal_ip", "block16", 8, 4.2, "sparse:block16"),
        ("fractal_ip_grad", "block16", 8, 4.2, "sparse:block16"),
        ("fractal_ip_permuted", "block16", 8, 4.2, "sparse:block16"),
        # r=1 ultra-sparse element (0.21% attention density on 1.5B / 0.14% on 7B)
        ("lora", "element", 1, None, "lora:element"),
        ("random_sparse", "element", 1, None, "sparse:element"),
        ("fisher_topk", "element", 1, None, "sparse:element"),
        ("fractal_ip", "element", 1, 4.2, "sparse:element"),
        ("fisher_ip", "element", 1, 4.2, "sparse:element"),
    ]

    if args.smoke_fast:
        sweep_specs = [
            ("lora", "element", 8, None, "lora:element"),
            ("fractal_ip", "element", 8, 4.2, "sparse:element"),
            ("fractal_ip_grad", "element", 8, 4.2, "sparse:element"),
            ("fisher_ip", "element", 8, 4.2, "sparse:element"),
            ("fractal_ip", "block16", 8, 4.2, "sparse:block16"),
        ]

    runs_jsonl = args.output_dir / "llm_runs.jsonl"
    rows = _load_jsonl(runs_jsonl) if args.resume else []
    seen = {_run_key(r) for r in rows}
    seeds = tuple(range(args.seeds))
    total_planned = len(sweep_specs) * len(seeds)

    print(f"\n=== [Phase 2] Multi-Seed Test Sweep ({total_planned} runs) ===", flush=True)
    # Run seed-outer loop so per-seed Fisher & Grad-Cov cache is warm and can be freed after each seed!
    for seed in seeds:
        for method, gran, rk, fv, lr_key in sweep_specs:
            fn = None if fv is None else round(float(fv), 4)
            k = (method, gran, rk, fn, seed, "test")
            if k in seen:
                continue
            lr = float(lr_selected[lr_key])
            res = run_llm_peft_experiment(
                model=model,
                tokenizer=tokenizer,
                splits=splits,
                wiki_paragraphs=wiki_paras,
                std_math_items=std_math,
                base_metrics=base_metrics,
                method=method,
                rank=rk,
                granularity=gran,
                inertia_force=4.2 if fv is None else fv,
                lr=lr,
                seed=seed,
                split="test",
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                eval_batch_size=args.eval_batch_size,
                device=str(dev),
                calib_cache=calib_cache,
                model_tag=model_tag,
            )
            rec = res.to_dict()
            if fv is None:
                rec["inertia_force"] = None
            _append_jsonl(runs_jsonl, rec)
            rows.append(rec)
            seen.add(k)
            f_str = f"f={fv:.1f}" if fv is not None else "f=NA"
            print(
                f"  [{len(rows):2d}/{total_planned}] s={seed} {method:19s} {gran:7s} r={rk} {f_str:6s} "
                f"-> acc={res.primary_metric:.4f} step1={res.extra['step1_acc']:.4f} "
                f"nll={res.extra['completion_nll']:.3f} wiki_ppl={res.extra['wikitext_ppl']:.2f} "
                f"math_ret={res.extra['std_math_retention_acc']:.3f} erank={res.mean_erank:.1f} "
                f"({res.wall_time_sec:.1f}s)",
                flush=True,
            )
        # Free per-seed 3.2GB Fisher cache once all configs for `seed` finish
        calib_cache.fisher_by_seed.pop(seed, None)
        calib_cache.grad_ord_by_seed.pop(seed, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Verify bit-exact parameter-count parity per rank across element & block16
    by_rank: dict[int, dict[str, int]] = defaultdict(dict)
    for r in rows:
        rk = int(r["rank"])
        by_rank[rk][f"{r['method']}_{r['granularity']}_{r['inertia_force']}"] = int(
            r["adapter_params"]
        )
    for rk, cmap in by_rank.items():
        assert_exact_budget_parity(cmap)
        print(
            f"  [Parity OK] Rank r={rk}: exact K = {next(iter(cmap.values()))} across {len(cmap)} configs"
        )

    # Summarize mean ± std
    grouped: dict[tuple[str, str, int, float | None], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        fv = r.get("inertia_force")
        fn = None if fv is None else round(float(fv), 4)
        grouped[(str(r["method"]), str(r["granularity"]), int(r["rank"]), fn)].append(r)

    summary_rows: list[dict[str, Any]] = []
    for (method, gran, rk, fv), grp in sorted(
        grouped.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0], kv[0][3] or 0.0)
    ):
        acc = [float(x["primary_metric"]) for x in grp]
        s1 = [float(x["extra"]["step1_acc"]) for x in grp]
        nll = [float(x["extra"]["completion_nll"]) for x in grp]
        wppl = [float(x["extra"]["wikitext_ppl"]) for x in grp]
        mret = [float(x["extra"]["std_math_retention_acc"]) for x in grp]
        erk = [float(x["mean_erank"]) for x in grp]
        summary_rows.append(
            {
                "method": method,
                "granularity": gran,
                "rank": rk,
                "inertia_force": fv,
                "n_seeds": len(grp),
                "adapter_params": int(grp[0]["adapter_params"]),
                "lr": float(grp[0]["lr"]),
                "exact_match_mean": float(np.mean(acc)),
                "exact_match_std": float(np.std(acc)),
                "step1_acc_mean": float(np.mean(s1)),
                "completion_nll_mean": float(np.mean(nll)),
                "wikitext_ppl_mean": float(np.mean(wppl)),
                "wikitext_ppl_std": float(np.std(wppl)),
                "std_math_retention_mean": float(np.mean(mret)),
                "std_math_retention_std": float(np.std(mret)),
                "erank_mean": float(np.mean(erk)),
                "spanning_fraction_mean": float(
                    np.nanmean([float(x["spanning_fraction"]) for x in grp])
                ),
            }
        )

    out_summary = {
        "model_name": args.model_name,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "base_metrics": base_metrics,
        "lr_selected": lr_selected,
        "wall_minutes": (time.perf_counter() - t_start) / 60.0,
        "summary": summary_rows,
    }
    summary_file = args.output_dir / "llm_summary.json"
    summary_file.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(
        f"\nCompleted LLM benchmark in {out_summary['wall_minutes']:.2f} min -> {summary_file}",
        flush=True,
    )


if __name__ == "__main__":
    main()
