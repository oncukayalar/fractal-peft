"""Sequential single-GPU benchmark runner for Phase 3 Industry Continual Learning (H9).

Evaluates 4-stage sequential enterprise continual fine-tuning & weight merging (zero replay):
  T1 (`t1_sql`) -> T2 (`t2_clinical`) -> T3 (`t3_tool_api`) -> T4 (`t4_titan`)

Compared methods (all at bit-exact matched budget K across all 196 attention + MLP projections):
  1. `lora`: Standard dense rank-8 LoRA merged sequentially at each stage
  2. `rosa_hybrid`: RoSA-style rank-1 LoRA + rank-7 greedy task-Fisher Top-K_b BSR-16 tiles
  3. `depin_cfisher_ip`: Pure-sparse BSR-16 porous-media contrastive percolation + thermal depinning
  4. `hybrid_lora_cfisher`: Rank-1 LoRA + rank-7 cumulative porous-media contrastive percolation (BSR-16)

Evaluates both `bf16` and `4-bit NF4 QFractal` (`quantize_4bit=True`) modes with held-out validation
learning-rate calibration per method family (Scientific Integrity Protocol).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from fractal_peft import assert_exact_budget_parity
from fractal_peft.hf import FractalPeftConfig, get_fractal_peft_model
from fractal_peft.hf.anchors import default_causal_lm_loss
from fractal_peft.hf.model import resolve_target_linear_names
from fractal_peft.tasks.llm import (
    build_standard_math_retention_set,
    evaluate_retention_metrics,
    load_llm_and_tokenizer,
    load_wikitext_retention_paragraphs,
)
from fractal_peft.tasks.llm_continual import (
    DOMAIN_MAX_NEW_TOKENS,
    STAGE_ORDER,
    build_continual_domain_splits,
    collate_continual_batch,
    evaluate_continual_domain,
    restore_linear_weights_from_cpu,
    run_sequential_continual_trajectory,
    snapshot_linear_weights_cpu,
    tokenize_continual_supervised,
)

CONTINUAL_METHODS: tuple[str, ...] = (
    "lora",
    "rosa_hybrid",
    "depin_cfisher_ip",
    "hybrid_lora_cfisher",
)

LLM_LR_GRID: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3)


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
        "diff_mean": float(np.mean(diff)),
        "p_ttest": p_t,
    }


def calibrate_continual_lrs(
    model: nn.Module,
    tokenizer: Any,
    base_snapshot: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    domain_splits: dict[str, dict[str, list[Any]]],
    rank: int,
    quantize_4bit: bool,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
    eval_batch_size: int,
    device: str,
    calib_path: Path,
    mode_tag: str,
) -> dict[str, float]:
    """Calibrate per-method LR on held-out validation split of Stage 1 (`t1_sql` val)."""
    saved: dict[str, Any] = {}
    if calib_path.exists():
        saved = json.loads(calib_path.read_text(encoding="utf-8"))
    if mode_tag in saved and all(m in saved[mode_tag]["best_lr"] for m in CONTINUAL_METHODS):
        return {m: float(saved[mode_tag]["best_lr"][m]) for m in CONTINUAL_METHODS}

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    pad_id = int(tokenizer.pad_token_id)
    tok_train = tokenize_continual_supervised(domain_splits["t1_sql"]["train"], tokenizer)
    val_examples = domain_splits["t1_sql"]["val"]

    n_tr = len(tok_train)
    n_cal = min(n_tr, max(2, 2 * batch_size))
    half = max(1, n_cal // 2)
    cal_batches = [
        collate_continual_batch(tok_train[:half], pad_id, dev),
        collate_continual_batch(tok_train[half:n_cal] or tok_train[:half], pad_id, dev),
    ]

    best_lrs: dict[str, float] = {}
    grid_scores: dict[str, dict[str, float]] = {}

    for method in CONTINUAL_METHODS:
        scores_for_m: dict[str, float] = {}
        best_score = -1.0
        best_lr = LLM_LR_GRID[1]
        for lr in LLM_LR_GRID:
            restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=quantize_4bit)
            cfg = FractalPeftConfig(
                r=rank,
                method=method,
                granularity="block16",
                lora_rank=1,
                quantize_4bit=False,
                seed=777,
            )
            peft_model = get_fractal_peft_model(
                model,
                cfg,
                tokenizer=tokenizer,
                task_batches=cal_batches,
                loss_fn=default_causal_lm_loss,
            )
            params = [p for p in peft_model.parameters() if p.requires_grad]
            total_steps = max(
                1,
                math.ceil(len(tok_train) / float(batch_size * grad_accum_steps)) * int(epochs),
            )
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=total_steps, eta_min=lr * 0.1
            )
            gen = torch.Generator(device="cpu").manual_seed(4242)
            depin_ep = max(1, int(epochs) // 2)
            did_depin = False
            peft_model.train()
            for ep in range(epochs):
                order = torch.randperm(len(tok_train), generator=gen).tolist()
                opt.zero_grad(set_to_none=True)
                micro = 0
                for start in range(0, len(order), batch_size):
                    batch = collate_continual_batch(
                        [tok_train[i] for i in order[start : start + batch_size]], pad_id, dev
                    )
                    loss = default_causal_lm_loss(peft_model, batch)
                    (loss / float(grad_accum_steps)).backward()
                    micro += 1
                    if micro % grad_accum_steps == 0 or (start + batch_size) >= len(order):
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)
                if (
                    method in ("depin_cfisher_ip", "depin_fractal_ip")
                    and not did_depin
                    and (ep + 1) == depin_ep
                    and hasattr(peft_model, "thermal_depin_step")
                ):
                    peft_model.thermal_depin_step(optimizer=opt)
                    did_depin = True

            val_acc = evaluate_continual_domain(
                peft_model,
                tokenizer,
                val_examples,
                device=dev,
                batch_size=eval_batch_size,
                max_new_tokens=DOMAIN_MAX_NEW_TOKENS["t1_sql"],
            )
            del opt, sched
            model = peft_model.merge_and_unload(dequantize_4bit=True)
            scores_for_m[f"{lr:.0e}"] = val_acc
            print(
                f"  [LR-Calib {mode_tag}] method={method:20s} lr={lr:.0e} val_acc={val_acc:.4f}",
                flush=True,
            )
            if val_acc > best_score:
                best_score = val_acc
                best_lr = lr
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        best_lrs[method] = best_lr
        grid_scores[method] = scores_for_m

    saved[mode_tag] = {"best_lr": best_lrs, "grid_scores": grid_scores}
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return best_lrs


def run_continual_track(
    model_name: str,
    out_dir: Path,
    quantize_4bit: bool,
    seeds: tuple[int, ...],
    rank: int = 8,
    train_per_domain: int = 192,
    val_per_domain: int = 48,
    test_per_domain: int = 80,
    epochs_per_stage: int = 4,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    eval_batch_size: int = 16,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    mode_tag = f"{model_name.split('/')[-1]}_{'q4_nf4' if quantize_4bit else 'bf16'}_r{rank}"
    print(f"\n=== Phase 3 Continual Track: {mode_tag} ===", flush=True)

    model, tokenizer = load_llm_and_tokenizer(model_name, device=device)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    target_names = resolve_target_linear_names(
        model,
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        exclude_modules=("lm_head",),
        require_block16=True,
    )
    print(f"Resolved {len(target_names)} target block16 linear modules.", flush=True)
    base_snapshot = snapshot_linear_weights_cpu(model, target_names)

    domain_splits = build_continual_domain_splits(
        train_per_domain=train_per_domain,
        val_per_domain=val_per_domain,
        test_per_domain=test_per_domain,
    )
    wiki_paragraphs = load_wikitext_retention_paragraphs(max_paragraphs=32)
    std_math_items = build_standard_math_retention_set(count=90)

    # Evaluate frozen base model once (if not cached)
    base_path = out_dir / f"frozen_base_{mode_tag}.json"
    if base_path.exists():
        base_metrics = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=quantize_4bit)
        base_dom = {
            d: evaluate_continual_domain(
                model,
                tokenizer,
                domain_splits[d]["test"],
                device=dev,
                batch_size=eval_batch_size,
                max_new_tokens=DOMAIN_MAX_NEW_TOKENS.get(d, 112),
            )
            for d in STAGE_ORDER
        }
        ret_base = evaluate_retention_metrics(
            model=model,
            tokenizer=tokenizer,
            wiki_paragraphs=wiki_paragraphs,
            std_math_items=std_math_items,
            batch_size=eval_batch_size,
            device=dev,
        )
        base_math = float(ret_base["std_math_retention_acc"])
        base_ppl = float(ret_base["wikitext_ppl"])
        base_metrics = {
            "mode_tag": mode_tag,
            "model_name": model_name,
            "quantize_4bit": quantize_4bit,
            "domain_accuracies": base_dom,
            "math_retention_acc": base_math,
            "wikitext_ppl": base_ppl,
        }
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base_path.write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")
        print(f"Frozen base metrics ({mode_tag}): {base_metrics}", flush=True)

    calib_path = out_dir / "lr_calibration.json"
    best_lrs = calibrate_continual_lrs(
        model=model,
        tokenizer=tokenizer,
        base_snapshot=base_snapshot,
        domain_splits=domain_splits,
        rank=rank,
        quantize_4bit=quantize_4bit,
        epochs=max(2, epochs_per_stage - 1),
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        eval_batch_size=eval_batch_size,
        device=device,
        calib_path=calib_path,
        mode_tag=mode_tag,
    )
    print(f"Calibrated LRs ({mode_tag}): {best_lrs}", flush=True)

    runs_path = out_dir / "continual_runs.jsonl"
    existing = _load_jsonl(runs_path)
    done_keys = {(r["mode_tag"], r["method"], int(r["seed"])) for r in existing if "mode_tag" in r}

    track_records: list[dict[str, Any]] = [r for r in existing if r.get("mode_tag") == mode_tag]

    for seed in seeds:
        k_by_method: dict[str, int] = {}
        for method in CONTINUAL_METHODS:
            key = (mode_tag, method, int(seed))
            if key in done_keys:
                rec = next(
                    r
                    for r in track_records
                    if r["method"] == method and int(r["seed"]) == int(seed)
                )
                k_by_method[method] = int(rec["trainable_params_per_stage"])
                continue

            # Reset model to bit-identical clean base state before starting 4-stage trajectory
            restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=False)

            rec = run_sequential_continual_trajectory(
                model=model,
                tokenizer=tokenizer,
                domain_splits=domain_splits,
                wiki_paragraphs=wiki_paragraphs,
                std_math_items=std_math_items,
                method=method,
                rank=rank,
                lora_rank=1,
                lr=best_lrs[method],
                epochs_per_stage=epochs_per_stage,
                batch_size=batch_size,
                grad_accum_steps=grad_accum_steps,
                eval_batch_size=eval_batch_size,
                quantize_4bit=quantize_4bit,
                solidification_rate=0.90,
                seed=seed,
                device=device,
            )
            rec["mode_tag"] = mode_tag
            rec["model_name"] = model_name
            rec["base_metrics"] = base_metrics
            _append_jsonl(runs_path, rec)
            track_records.append(rec)
            k_by_method[method] = int(rec["trainable_params_per_stage"])
            print(
                f"  [{mode_tag} seed={seed}] {method:20s} | "
                f"K={rec['trainable_params_per_stage']:,} | "
                f"AvgAcc4={rec['final_avg_acc'] * 100:.2f}% | "
                f"BWT={rec['backward_transfer'] * 100:+.2f}pp | "
                f"MathRet={rec['final_math_retention_acc'] * 100:.2f}% | "
                f"WikiPPL={rec['final_wikitext_ppl']:.2f} | "
                f"{rec['total_elapsed_sec']:.1f}s",
                flush=True,
            )

        assert_exact_budget_parity(k_by_method)

    # Restore clean fp/bf16 linear modules before freeing model
    restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=False)
    del model, base_snapshot
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return track_records


def summarize_phase3_continual(out_dir: Path) -> dict[str, Any]:
    runs = _load_jsonl(out_dir / "continual_runs.jsonl")
    modes = sorted({str(r["mode_tag"]) for r in runs})
    summary: dict[str, Any] = {"total_trajectories": len(runs), "tracks": {}}

    for mode in modes:
        m_runs = [r for r in runs if r["mode_tag"] == mode]
        by_method: dict[str, list[dict[str, Any]]] = {}
        for r in m_runs:
            by_method.setdefault(str(r["method"]), []).append(r)

        method_stats: dict[str, Any] = {}
        for method, recs in by_method.items():
            recs_sorted = sorted(recs, key=lambda x: int(x["seed"]))
            avg_accs = [float(x["final_avg_acc"]) for x in recs_sorted]
            bwts = [float(x["backward_transfer"]) for x in recs_sorted]
            diags = [float(x["diagonal_plasticity_acc"]) for x in recs_sorted]
            maths = [float(x["final_math_retention_acc"]) for x in recs_sorted]
            ppls = [float(x["final_wikitext_ppl"]) for x in recs_sorted]
            mats = np.asarray([x["acc_matrix"] for x in recs_sorted], dtype=np.float64)
            method_stats[method] = {
                "n_seeds": len(recs_sorted),
                "trainable_params_per_stage": int(recs_sorted[0]["trainable_params_per_stage"]),
                "lr": float(recs_sorted[0]["lr"]),
                "final_avg_acc_mean": float(np.mean(avg_accs)),
                "final_avg_acc_std": float(np.std(avg_accs)),
                "bwt_mean": float(np.mean(bwts)),
                "bwt_std": float(np.std(bwts)),
                "diag_acc_mean": float(np.mean(diags)),
                "diag_acc_std": float(np.std(diags)),
                "math_ret_mean": float(np.mean(maths)),
                "math_ret_std": float(np.std(maths)),
                "wiki_ppl_mean": float(np.mean(ppls)),
                "wiki_ppl_std": float(np.std(ppls)),
                "mean_acc_matrix": np.mean(mats, axis=0).tolist(),
            }

        comparisons: dict[str, Any] = {}
        if "hybrid_lora_cfisher" in by_method and "lora" in by_method:
            hyb = sorted(by_method["hybrid_lora_cfisher"], key=lambda x: int(x["seed"]))
            lor = sorted(by_method["lora"], key=lambda x: int(x["seed"]))
            if [int(x["seed"]) for x in hyb] == [int(x["seed"]) for x in lor] and hyb:
                comparisons["hybrid_vs_lora_avg_acc"] = _paired_test(
                    [float(x["final_avg_acc"]) for x in hyb],
                    [float(x["final_avg_acc"]) for x in lor],
                )
                comparisons["hybrid_vs_lora_bwt"] = _paired_test(
                    [float(x["backward_transfer"]) for x in hyb],
                    [float(x["backward_transfer"]) for x in lor],
                )
                comparisons["hybrid_vs_lora_math_ret"] = _paired_test(
                    [float(x["final_math_retention_acc"]) for x in hyb],
                    [float(x["final_math_retention_acc"]) for x in lor],
                )
                comparisons["hybrid_vs_lora_wiki_ppl"] = _paired_test(
                    [float(x["final_wikitext_ppl"]) for x in hyb],
                    [float(x["final_wikitext_ppl"]) for x in lor],
                )
        if "hybrid_lora_cfisher" in by_method and "rosa_hybrid" in by_method:
            hyb = sorted(by_method["hybrid_lora_cfisher"], key=lambda x: int(x["seed"]))
            ros = sorted(by_method["rosa_hybrid"], key=lambda x: int(x["seed"]))
            if [int(x["seed"]) for x in hyb] == [int(x["seed"]) for x in ros] and hyb:
                comparisons["hybrid_vs_rosa_avg_acc"] = _paired_test(
                    [float(x["final_avg_acc"]) for x in hyb],
                    [float(x["final_avg_acc"]) for x in ros],
                )
                comparisons["hybrid_vs_rosa_bwt"] = _paired_test(
                    [float(x["backward_transfer"]) for x in hyb],
                    [float(x["backward_transfer"]) for x in ros],
                )
                comparisons["hybrid_vs_rosa_math_ret"] = _paired_test(
                    [float(x["final_math_retention_acc"]) for x in hyb],
                    [float(x["final_math_retention_acc"]) for x in ros],
                )

        summary["tracks"][mode] = {
            "methods": method_stats,
            "paired_tests": comparisons,
        }

    out_path = out_dir / "phase3_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 3 continual summary -> {out_path}", flush=True)
    return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(repo_root / "checkpoints" / "hf_cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    parser = argparse.ArgumentParser(
        description="Run Phase 3 4-stage sequential continual LLM benchmark"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase3"))
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs-per-stage", type=int, default=4)
    parser.add_argument("--train-per-domain", type=int, default=192)
    parser.add_argument("--test-per-domain", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--skip-bf16", action="store_true")
    parser.add_argument("--skip-q4", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = tuple(int(s) for s in args.seeds)

    if not args.skip_bf16:
        run_continual_track(
            model_name=args.model_name,
            out_dir=args.out_dir,
            quantize_4bit=False,
            seeds=seeds,
            rank=args.rank,
            train_per_domain=args.train_per_domain,
            test_per_domain=args.test_per_domain,
            epochs_per_stage=args.epochs_per_stage,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            eval_batch_size=args.eval_batch_size,
            device=args.device,
        )

    if not args.skip_q4:
        run_continual_track(
            model_name=args.model_name,
            out_dir=args.out_dir,
            quantize_4bit=True,
            seeds=seeds,
            rank=args.rank,
            train_per_domain=args.train_per_domain,
            test_per_domain=args.test_per_domain,
            epochs_per_stage=args.epochs_per_stage,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            eval_batch_size=args.eval_batch_size,
            device=args.device,
        )

    summarize_phase3_continual(args.out_dir)
    print(
        f"Phase 3 continual benchmark finished in {(time.perf_counter() - t0) / 60.0:.2f} min.",
        flush=True,
    )


if __name__ == "__main__":
    main()
