"""Flagship 7B Scale-Up (`Qwen/Qwen2.5-7B`, 7.61B params, 196 layers) 4-Stage Continual + Public MMLU & GSM8K Runner.

Designed for dedicated single-GPU execution (Colab H100 80 GB or local GPU), writing all JSONL
checkpoints, LR calibrations, and multi-seed statistical summaries into `--out-dir` (`out/`).

Evaluates:
  - 4-stage sequential zero-replay enterprise continual merging:
      T1 (`t1_sql`) -> T2 (`t2_clinical`) -> T3 (`t3_tool_api`) -> T4 (`t4_titan`)
  - Official public zero-replay retention benchmarks after EVERY stage:
      1. 5-Shot `MMLU` (`cais/mmlu`, 200 test questions across 10 academic subjects)
      2. 4-Shot `GSM8K` (`openai/gsm8k`, 100 test grade-school math CoT problems)
      3. `WikiText-2` general-English perplexity (`Salesforce/wikitext`)
      4. 2-Step standard decimal arithmetic (`MathRet`)
  - Both `bf16` (`bf16 -> bf16` merge) and `4-bit NF4 QFractal` (`4-bit NF4 -> 4-bit NF4` in-place merge)
    with fair **post-merge** validation learning-rate calibration across `{1e-4, 3e-4, 1e-3, 3e-3}`.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, Phys. Rev. E 60(6), 7600-7603 (1999).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from fractal_peft import assert_exact_budget_parity
from fractal_peft.continual import PorousObstacleRegistry
from fractal_peft.hf import FractalPeftConfig, get_fractal_peft_model
from fractal_peft.hf.anchors import build_anchor_batches, default_causal_lm_loss
from fractal_peft.hf.model import resolve_target_linear_names
from fractal_peft.quant import compute_streamed_tile_fisher, fast_nf4_eval_cache
from fractal_peft.tasks.llm import (
    build_standard_math_retention_set,
    evaluate_retention_metrics,
    load_llm_and_tokenizer,
    load_wikitext_retention_paragraphs,
    temporary_gpu_lm_head,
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
from fractal_peft.tasks.public_benchmarks import (
    GSM8KItem,
    MMLUItem,
    evaluate_gsm8k_accuracy,
    evaluate_mmlu_accuracy,
    load_public_gsm8k_eval_set,
    load_public_mmlu_eval_set,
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


@torch.no_grad()
def _evaluate_val_nll(
    model: nn.Module,
    tok_val: list[dict[str, torch.Tensor]],
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    losses: list[float] = []
    for start in range(0, len(tok_val), batch_size):
        batch = collate_continual_batch(tok_val[start : start + batch_size], pad_id, device)
        loss = default_causal_lm_loss(model, batch)
        losses.append(float(loss.detach().item()))
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def _evaluate_anchor_nll(
    model: nn.Module,
    anchor_batches: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> float:
    """Evaluate zero-leakage prior-language NLL on the 32-sample Universal Prior Anchor Pack."""
    model.eval()
    losses: list[float] = []
    for raw_b in anchor_batches:
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in raw_b.items()}
        loss = default_causal_lm_loss(model, batch)
        losses.append(float(loss.detach().item()))
    return float(np.mean(losses)) if losses else 0.0


def _method_variant_tag(method: str, granularity: str, anchor_safe_lr: bool = False) -> str:
    if granularity == "block8":
        return f"{method}_b8"
    if anchor_safe_lr:
        return f"{method}_aslr"
    return method


def _calib_cache_key(method: str, granularity: str, anchor_safe_lr: bool) -> str:
    base_tag = f"{method}_b8" if granularity == "block8" else method
    return f"{base_tag}_aslr" if anchor_safe_lr else base_tag


def calibrate_post_merge_lrs(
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
    lr_grid: tuple[float, ...] = LLM_LR_GRID,
    gradient_checkpointing: bool = False,
    granularity: str = "block16",
    methods: tuple[str, ...] = CONTINUAL_METHODS,
    anchor_safe_lr: bool = False,
) -> dict[str, float]:
    """Calibrate per-method LR **after** merging (`bf16->bf16` or `NF4->NF4`) on `t1_sql` val split."""
    tile_b = 8 if granularity == "block8" else 16
    cache_key_map = {m: _calib_cache_key(m, granularity, anchor_safe_lr) for m in methods}

    saved: dict[str, Any] = {}
    if calib_path.exists():
        saved = json.loads(calib_path.read_text(encoding="utf-8"))
    existing_best = dict(saved.get(mode_tag, {}).get("best_lr", {}))
    existing_grid = dict(saved.get(mode_tag, {}).get("grid_scores", {}))
    if all(cache_key_map[m] in existing_best for m in methods):
        return {m: float(existing_best[cache_key_map[m]]) for m in methods}

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    pad_id = int(tokenizer.pad_token_id)
    tok_train = tokenize_continual_supervised(domain_splits["t1_sql"]["train"], tokenizer)
    val_examples = domain_splits["t1_sql"]["val"]
    tok_val = tokenize_continual_supervised(val_examples, tokenizer)

    eff_bsz = max(1, int(batch_size) * int(grad_accum_steps))
    n_cal = max(1, min(len(tok_train), min(32, max(4, 2 * eff_bsz))))
    cal_slice = tok_train[:n_cal]
    if gradient_checkpointing:
        cal_micro = 1
        cal_batches = [
            collate_continual_batch(cal_slice[s : s + cal_micro], pad_id, dev)
            for s in range(0, len(cal_slice), cal_micro)
        ]
    else:
        half = max(1, len(cal_slice) // 2)
        cal_batches = [
            collate_continual_batch(cal_slice[:half], pad_id, dev),
            collate_continual_batch(cal_slice[half:], pad_id, dev),
        ]

    # Precompute 32-sample Universal Prior Anchor Pack obstacle registry once on frozen base
    restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=quantize_4bit)
    target_names = sorted(base_snapshot.keys())
    anchor_bsz = 1 if gradient_checkpointing else 8
    anchor_batches = build_anchor_batches(tokenizer, batch_size=anchor_bsz, max_length=192)
    prior_tile_fisher = compute_streamed_tile_fisher(
        model=model,
        target_names=target_names,
        batches=anchor_batches,
        loss_fn=default_causal_lm_loss,
        device=dev,
        num_batches=len(anchor_batches),
        block_size=tile_b,
    )
    cal_registry = PorousObstacleRegistry()
    cal_registry.initialize_from_prior(prior_tile_fisher, seed=777)

    best_lrs: dict[str, float] = {}
    grid_scores: dict[str, dict[str, dict[str, float]]] = dict(existing_grid)

    for method in methods:
        ckey = cache_key_map[method]
        if ckey in existing_best:
            best_lrs[method] = float(existing_best[ckey])
            continue
        scores_for_m: dict[str, dict[str, float]] = {}
        best_tuple: tuple[float, ...] = (-1.0, float("-inf"), float("-inf"))
        best_lr = lr_grid[min(1, len(lr_grid) - 1)]
        uses_porous = method in ("depin_cfisher_ip", "hybrid_lora_cfisher")

        for lr in lr_grid:
            restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=quantize_4bit)
            cfg = FractalPeftConfig(
                r=rank,
                method=method,
                granularity=granularity,
                lora_rank=1,
                quantize_4bit=False,
                calib_batches=len(cal_batches),
                auto_prior_shield=False,
                seed=777,
            )
            peft_model = get_fractal_peft_model(
                model,
                cfg,
                tokenizer=tokenizer,
                task_batches=cal_batches,
                obstacle_registry=(cal_registry if uses_porous else None),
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
            if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                if hasattr(model, "config"):
                    model.config.use_cache = False
            peft_model.train()
            try:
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
            finally:
                if gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()

            del opt, sched
            # Merge into target deployment format (bf16 OR in-place 4-bit NF4!) BEFORE evaluating val!
            model = peft_model.merge_and_unload(dequantize_4bit=False)
            with fast_nf4_eval_cache(model):
                with temporary_gpu_lm_head(model, dev):
                    val_acc = evaluate_continual_domain(
                        model,
                        tokenizer,
                        val_examples,
                        device=dev,
                        batch_size=eval_batch_size,
                        max_new_tokens=DOMAIN_MAX_NEW_TOKENS["t1_sql"],
                    )
                val_nll = _evaluate_val_nll(
                    model, tok_val, pad_id=pad_id, batch_size=eval_batch_size, device=dev
                )
                anchor_nll = _evaluate_anchor_nll(model, anchor_batches, device=dev)

            scores_for_m[f"{lr:.0e}"] = {
                "val_acc": val_acc,
                "val_nll": val_nll,
                "anchor_nll": anchor_nll,
            }
            peak_gb = (
                torch.cuda.max_memory_allocated() / (1024.0**3)
                if torch.cuda.is_available()
                else 0.0
            )
            print(
                f"  [PostMerge-LR-Calib {mode_tag}] method={ckey:25s} lr={lr:.0e} "
                f"val_acc={val_acc:.4f} val_nll={val_nll:.4f} anchor_nll={anchor_nll:.4f} "
                f"peak_vram={peak_gb:.2f}GiB",
                flush=True,
            )
            if anchor_safe_lr:
                cand = (round(val_acc, 4), -round(anchor_nll, 6), -val_nll)
            else:
                cand = (round(val_acc, 6), -val_nll, -anchor_nll)
            if cand > best_tuple:
                best_tuple = cand
                best_lr = lr
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        best_lrs[method] = best_lr
        existing_best[ckey] = best_lr
        grid_scores[ckey] = scores_for_m

    saved[mode_tag] = {"best_lr": existing_best, "grid_scores": grid_scores}
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return best_lrs


def run_7b_track(
    model_name: str,
    out_dir: Path,
    quantize_4bit: bool,
    seeds: tuple[int, ...],
    mmlu_items: list[MMLUItem],
    gsm8k_items: list[GSM8KItem],
    wiki_paragraphs: list[str],
    std_math_items: list[tuple[str, int]],
    rank: int = 8,
    train_per_domain: int = 192,
    val_per_domain: int = 48,
    test_per_domain: int = 80,
    epochs_per_stage: int = 4,
    batch_size: int = 16,
    grad_accum_steps: int = 1,
    eval_batch_size: int = 32,
    stages: tuple[str, ...] = STAGE_ORDER,
    lr_grid: tuple[float, ...] = LLM_LR_GRID,
    gradient_checkpointing: bool = False,
    gsm8k_final_only: bool = False,
    granularity: str = "block16",
    methods: tuple[str, ...] = CONTINUAL_METHODS,
    anchor_safe_lr: bool = False,
    cpu_embed_and_head: bool = False,
    cpu_offload_layers: int = 0,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    tile_b = 8 if granularity == "block8" else 16
    mode_tag = f"{model_name.split('/')[-1]}_{'q4_nf4' if quantize_4bit else 'bf16'}_r{rank}"
    print(
        f"\n=== 7B Flagship Continual + Public MMLU/GSM8K Track: {mode_tag} ({granularity}) ===",
        flush=True,
    )

    model, tokenizer = load_llm_and_tokenizer(
        model_name,
        device=device,
        cpu_embed_and_head=(cpu_embed_and_head or cpu_offload_layers > 0),
        cpu_offload_layers=cpu_offload_layers,
    )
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
        require_block16=(tile_b == 16),
        min_block_size=tile_b,
    )
    print(f"Resolved {len(target_names)} target {granularity} linear modules.", flush=True)
    base_snapshot = snapshot_linear_weights_cpu(model, target_names)

    domain_splits = build_continual_domain_splits(
        train_per_domain=train_per_domain,
        val_per_domain=val_per_domain,
        test_per_domain=test_per_domain,
    )

    base_path = out_dir / f"frozen_base_{mode_tag}.json"
    if base_path.exists():
        base_metrics = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=quantize_4bit)
        with fast_nf4_eval_cache(model):
            with temporary_gpu_lm_head(model, dev):
                base_dom = {
                    d: evaluate_continual_domain(
                        model,
                        tokenizer,
                        domain_splits[d]["test"],
                        device=dev,
                        batch_size=eval_batch_size,
                        max_new_tokens=DOMAIN_MAX_NEW_TOKENS.get(d, 112),
                    )
                    for d in stages
                }
            ret_base = evaluate_retention_metrics(
                model=model,
                tokenizer=tokenizer,
                wiki_paragraphs=wiki_paragraphs,
                std_math_items=std_math_items,
                batch_size=eval_batch_size,
                device=dev,
            )
            with temporary_gpu_lm_head(model, dev):
                base_mmlu = evaluate_mmlu_accuracy(
                    model,
                    tokenizer,
                    mmlu_items,
                    device=dev,
                    batch_size=(
                        min(2, max(1, eval_batch_size))
                        if (cpu_embed_and_head or cpu_offload_layers > 0)
                        else min(4, max(1, eval_batch_size))
                    ),
                )
                base_gsm8k = evaluate_gsm8k_accuracy(
                    model,
                    tokenizer,
                    gsm8k_items,
                    device=dev,
                    batch_size=(
                        min(2, max(1, eval_batch_size))
                        if (cpu_embed_and_head or cpu_offload_layers > 0)
                        else eval_batch_size
                    ),
                )
        base_metrics = {
            "mode_tag": mode_tag,
            "model_name": model_name,
            "quantize_4bit": quantize_4bit,
            "domain_accuracies": base_dom,
            "mmlu_acc": base_mmlu,
            "gsm8k_acc": base_gsm8k,
            "math_retention_acc": float(ret_base["std_math_retention_acc"]),
            "wikitext_ppl": float(ret_base["wikitext_ppl"]),
        }
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base_path.write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")
        print(f"Frozen base metrics ({mode_tag}): {base_metrics}", flush=True)

    calib_path = out_dir / "lr_calibration_7b.json"
    best_lrs = calibrate_post_merge_lrs(
        model=model,
        tokenizer=tokenizer,
        base_snapshot=base_snapshot,
        domain_splits=domain_splits,
        rank=rank,
        quantize_4bit=quantize_4bit,
        epochs=max(1, epochs_per_stage - 1),
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        eval_batch_size=eval_batch_size,
        device=device,
        calib_path=calib_path,
        mode_tag=mode_tag,
        lr_grid=lr_grid,
        gradient_checkpointing=gradient_checkpointing,
        granularity=granularity,
        methods=methods,
        anchor_safe_lr=anchor_safe_lr,
    )
    print(f"Calibrated Post-Merge LRs ({mode_tag}, {granularity}): {best_lrs}", flush=True)

    runs_path = out_dir / "continual_7b_runs.jsonl"
    existing = _load_jsonl(runs_path)
    done_keys = {(r["mode_tag"], r["method"], int(r["seed"])) for r in existing if "mode_tag" in r}
    track_records: list[dict[str, Any]] = [r for r in existing if r.get("mode_tag") == mode_tag]

    for seed in seeds:
        k_by_method: dict[str, int] = {
            str(r["method"]): int(r["trainable_params_per_stage"])
            for r in track_records
            if int(r["seed"]) == int(seed)
        }
        for method in methods:
            vtag = _method_variant_tag(method, granularity, anchor_safe_lr=anchor_safe_lr)
            key = (mode_tag, vtag, int(seed))
            if key in done_keys:
                rec = next(
                    r for r in track_records if r["method"] == vtag and int(r["seed"]) == int(seed)
                )
                k_by_method[vtag] = int(rec["trainable_params_per_stage"])
                continue

            restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=quantize_4bit)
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
                stages=stages,
                mmlu_items=mmlu_items,
                gsm8k_items=gsm8k_items,
                gradient_checkpointing=gradient_checkpointing,
                gsm8k_final_stage_only=gsm8k_final_only,
                granularity=granularity,
            )
            rec["base_method"] = method
            rec["method"] = vtag
            rec["granularity"] = granularity
            rec["anchor_safe_lr"] = bool(anchor_safe_lr)
            rec["mode_tag"] = mode_tag
            rec["model_name"] = model_name
            rec["base_metrics"] = base_metrics
            _append_jsonl(runs_path, rec)
            track_records.append(rec)
            k_by_method[vtag] = int(rec["trainable_params_per_stage"])
            print(
                f"  [{mode_tag} seed={seed}] {vtag:23s} | "
                f"K={rec['trainable_params_per_stage']:,} | "
                f"AvgAcc={rec['final_avg_acc'] * 100:.2f}% | "
                f"BWT={rec['backward_transfer'] * 100:+.2f}pp | "
                f"MMLU={rec['final_mmlu_acc'] * 100:.2f}% | "
                f"GSM8K={rec['final_gsm8k_acc'] * 100:.2f}% | "
                f"WikiPPL={rec['final_wikitext_ppl']:.2f} | "
                f"{rec['total_elapsed_sec']:.1f}s",
                flush=True,
            )

        assert_exact_budget_parity(k_by_method)

    restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=False)
    del model, base_snapshot
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return track_records


def summarize_7b_continual(out_dir: Path) -> dict[str, Any]:
    runs = _load_jsonl(out_dir / "continual_7b_runs.jsonl")
    modes = sorted({str(r["mode_tag"]) for r in runs})
    summary: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_trajectories": len(runs),
        "tracks": {},
    }

    for mode in modes:
        m_runs = [r for r in runs if r["mode_tag"] == mode]
        by_method: dict[str, list[dict[str, Any]]] = {}
        for r in m_runs:
            by_method.setdefault(str(r["method"]), []).append(r)

        base_info = m_runs[0].get("base_metrics", {}) if m_runs else {}
        method_stats: dict[str, Any] = {}
        for method, recs in by_method.items():
            recs_sorted = sorted(recs, key=lambda x: int(x["seed"]))
            avg_accs = [float(x["final_avg_acc"]) for x in recs_sorted]
            bwts = [float(x["backward_transfer"]) for x in recs_sorted]
            diags = [float(x["diagonal_plasticity_acc"]) for x in recs_sorted]
            mmlus = [float(x["final_mmlu_acc"]) for x in recs_sorted]
            gsm8ks = [float(x["final_gsm8k_acc"]) for x in recs_sorted]
            maths = [float(x["final_math_retention_acc"]) for x in recs_sorted]
            ppls = [float(x["final_wikitext_ppl"]) for x in recs_sorted]
            mats = np.asarray([x["acc_matrix"] for x in recs_sorted], dtype=np.float64)
            mmlu_curve = np.mean(
                np.asarray(
                    [
                        [float(sr["mmlu_retention_acc"]) for sr in x["stage_records"]]
                        for x in recs_sorted
                    ],
                    dtype=np.float64,
                ),
                axis=0,
            ).tolist()
            gsm8k_rows = [
                [
                    float(sr["gsm8k_retention_acc"])
                    for sr in x["stage_records"]
                    if "gsm8k_retention_acc" in sr
                ]
                for x in recs_sorted
            ]
            gsm8k_curve = (
                np.mean(np.asarray(gsm8k_rows, dtype=np.float64), axis=0).tolist()
                if gsm8k_rows and all(len(r) == len(gsm8k_rows[0]) for r in gsm8k_rows)
                else []
            )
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
                "mmlu_mean": float(np.mean(mmlus)),
                "mmlu_std": float(np.std(mmlus)),
                "gsm8k_mean": float(np.mean(gsm8ks)),
                "gsm8k_std": float(np.std(gsm8ks)),
                "math_ret_mean": float(np.mean(maths)),
                "math_ret_std": float(np.std(maths)),
                "wiki_ppl_mean": float(np.mean(ppls)),
                "wiki_ppl_std": float(np.std(ppls)),
                "mean_acc_matrix": np.mean(mats, axis=0).tolist(),
                "mean_mmlu_curve": mmlu_curve,
                "mean_gsm8k_curve": gsm8k_curve,
            }

        comparisons: dict[str, Any] = {}
        cand_list = (
            "hybrid_lora_cfisher",
            "depin_cfisher_ip",
            "hybrid_lora_cfisher_aslr",
            "depin_cfisher_ip_aslr",
            "hybrid_lora_cfisher_b8",
            "depin_cfisher_ip_b8",
            "rosa_hybrid_b8",
        )
        ref_list = (
            "lora",
            "rosa_hybrid",
            "lora_aslr",
            "rosa_hybrid_aslr",
            "lora_b8",
            "rosa_hybrid_b8",
            "depin_cfisher_ip",
            "hybrid_lora_cfisher",
            "depin_cfisher_ip_aslr",
            "hybrid_lora_cfisher_aslr",
        )
        for cand_m in cand_list:
            for ref_m in ref_list:
                if cand_m != ref_m and cand_m in by_method and ref_m in by_method:
                    c_recs = sorted(by_method[cand_m], key=lambda x: int(x["seed"]))
                    r_recs = sorted(by_method[ref_m], key=lambda x: int(x["seed"]))
                    if [int(x["seed"]) for x in c_recs] == [int(x["seed"]) for x in r_recs]:
                        prefix = f"{cand_m}_vs_{ref_m}"
                        for metric_key, short in (
                            ("final_avg_acc", "avg_acc"),
                            ("backward_transfer", "bwt"),
                            ("final_mmlu_acc", "mmlu"),
                            ("final_gsm8k_acc", "gsm8k"),
                            ("final_wikitext_ppl", "wiki_ppl"),
                        ):
                            comparisons[f"{prefix}_{short}"] = _paired_test(
                                [float(x[metric_key]) for x in c_recs],
                                [float(x[metric_key]) for x in r_recs],
                            )

        summary["tracks"][mode] = {
            "base_metrics": base_info,
            "methods": method_stats,
            "paired_tests": comparisons,
        }

    out_path = out_dir / "continual_7b_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved 7B continual summary -> {out_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-7B 4-stage sequential continual + public MMLU & GSM8K benchmark"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs-per-stage", type=int, default=4)
    parser.add_argument("--train-per-domain", type=int, default=192)
    parser.add_argument("--val-per-domain", type=int, default=48)
    parser.add_argument("--test-per-domain", type=int, default=80)
    parser.add_argument("--mmlu-per-subject", type=int, default=20)
    parser.add_argument("--gsm8k-count", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--skip-bf16", action="store_true")
    parser.add_argument("--skip-q4", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--gsm8k-final-only", action="store_true")
    parser.add_argument(
        "--granularity",
        type=str,
        default="block16",
        choices=["block16", "block8"],
        help="Tile granularity (block16 or super-critical block8).",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=list(CONTINUAL_METHODS),
        choices=list(CONTINUAL_METHODS),
        help="Subset of continual methods to calibrate and run.",
    )
    parser.add_argument(
        "--anchor-safe-lr",
        action="store_true",
        help="Break post-merge val_acc ties using minimal 32-sample Universal Prior Anchor NLL drift.",
    )
    parser.add_argument(
        "--cpu-embed-head",
        action="store_true",
        help="Keep embed_tokens and lm_head in CPU RAM so all 28 7B bf16 layers fit in <=13.5 GiB VRAM.",
    )
    parser.add_argument(
        "--cpu-offload-layers",
        type=int,
        default=0,
        help="Keep the first N decoder layers (plus embed_tokens/lm_head) in CPU RAM for larger 7B models.",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Fast local tiny-slice smoke verification."
    )
    parser.add_argument("--hf-home", type=str, default=None, help="Optional HF_HOME cache path.")
    parser.add_argument("--offline", action="store_true", help="Force HF offline mode.")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    precomp_dir = Path(__file__).resolve().parent / "precomputed"
    if precomp_dir.is_dir():
        for pre_file in sorted(precomp_dir.glob("*.json*")):
            dst_file = args.out_dir / pre_file.name
            if not dst_file.exists():
                shutil.copy2(pre_file, dst_file)
                print(f"Seeded precomputed checkpoint -> {dst_file}", flush=True)

    require_hub = not args.smoke
    if args.smoke:
        mmlu_items = load_public_mmlu_eval_set(per_subject=1, n_shots=1, require_public_hub=False)[
            :4
        ]
        gsm8k_items = load_public_gsm8k_eval_set(count=2, n_shots=1, require_public_hub=False)[:2]
        wiki_paragraphs = load_wikitext_retention_paragraphs(max_paragraphs=4)
        std_math_items = build_standard_math_retention_set(count=4)
        stages = ("t1_sql", "t2_clinical")
        seeds = (0,)
        lr_grid = (3e-4, 1e-3)
        train_n, val_n, test_n, ep_n = 8, 4, 4, 1
        bsz, eval_bsz = 4, 4
    else:
        mmlu_items = load_public_mmlu_eval_set(
            per_subject=args.mmlu_per_subject, n_shots=5, require_public_hub=require_hub
        )
        gsm8k_items = load_public_gsm8k_eval_set(
            count=args.gsm8k_count, n_shots=4, require_public_hub=require_hub
        )
        wiki_paragraphs = load_wikitext_retention_paragraphs(max_paragraphs=32)
        std_math_items = build_standard_math_retention_set(count=90)
        stages = STAGE_ORDER
        seeds = tuple(int(s) for s in args.seeds)
        lr_grid = LLM_LR_GRID
        train_n = args.train_per_domain
        val_n = args.val_per_domain
        test_n = args.test_per_domain
        ep_n = args.epochs_per_stage
        bsz = args.batch_size
        eval_bsz = args.eval_batch_size

    print(
        f"Loaded public retention sets: MMLU={len(mmlu_items)} items, "
        f"GSM8K={len(gsm8k_items)} items, WikiText={len(wiki_paragraphs)} paragraphs.",
        flush=True,
    )

    if not args.skip_bf16:
        run_7b_track(
            model_name=args.model_name,
            out_dir=args.out_dir,
            quantize_4bit=False,
            seeds=seeds,
            mmlu_items=mmlu_items,
            gsm8k_items=gsm8k_items,
            wiki_paragraphs=wiki_paragraphs,
            std_math_items=std_math_items,
            rank=args.rank,
            train_per_domain=train_n,
            val_per_domain=val_n,
            test_per_domain=test_n,
            epochs_per_stage=ep_n,
            batch_size=bsz,
            grad_accum_steps=args.grad_accum_steps,
            eval_batch_size=eval_bsz,
            stages=stages,
            lr_grid=lr_grid,
            gradient_checkpointing=args.gradient_checkpointing,
            gsm8k_final_only=args.gsm8k_final_only,
            granularity=args.granularity,
            methods=tuple(args.methods),
            anchor_safe_lr=args.anchor_safe_lr,
            cpu_embed_and_head=args.cpu_embed_head,
            cpu_offload_layers=args.cpu_offload_layers,
            device=args.device,
        )

    if not args.skip_q4:
        run_7b_track(
            model_name=args.model_name,
            out_dir=args.out_dir,
            quantize_4bit=True,
            seeds=seeds,
            mmlu_items=mmlu_items,
            gsm8k_items=gsm8k_items,
            wiki_paragraphs=wiki_paragraphs,
            std_math_items=std_math_items,
            rank=args.rank,
            train_per_domain=train_n,
            val_per_domain=val_n,
            test_per_domain=test_n,
            epochs_per_stage=ep_n,
            batch_size=bsz,
            grad_accum_steps=args.grad_accum_steps,
            eval_batch_size=eval_bsz,
            stages=stages,
            lr_grid=lr_grid,
            gradient_checkpointing=args.gradient_checkpointing,
            gsm8k_final_only=args.gsm8k_final_only,
            granularity=args.granularity,
            methods=tuple(args.methods),
            anchor_safe_lr=args.anchor_safe_lr,
            cpu_embed_and_head=args.cpu_embed_head,
            cpu_offload_layers=args.cpu_offload_layers,
            device=args.device,
        )

    summarize_7b_continual(args.out_dir)
    print(
        f"7B Continual + Public MMLU/GSM8K finished in {(time.perf_counter() - t0) / 60.0:.2f} min.",
        flush=True,
    )


if __name__ == "__main__":
    main()
