"""B2 (H11): 8-Stage Zero-Replay Continual Merging & Invaded-Channel Mineral Precipitation Runner.

Compares four bit-exact K = 20,185,088 floats/stage variants on `Qwen/Qwen2.5-7B` (bf16, BSR-8, r=8)
across 8 sequential enterprise domains (`STAGE_ORDER_8`):
  1. `lora` (`method="lora"`, `granularity="block8"`, `lr=3e-4`)
  2. `rosa_hybrid_b8` (`method="rosa_hybrid"`, `granularity="block8"`, `lr=1e-4`)
  3. `depin_global_b8` (`method="depin_cfisher_ip"`, `solidification_mode="global"`, `lr=1e-3`)
  4. `depin_vein_b8` (`method="depin_cfisher_ip"`, `solidification_mode="invaded"`, `vein_hardness=0.98`, `lr=1e-3`)

Learning rates reuse the Stage-1 anchor-safe post-merge validation calibration from
`results/phase3_7b/out/lr_calibration_7b.json` (provenance recorded in summary and every row).

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

from fractal_peft import assert_exact_budget_parity
from fractal_peft.hf.model import resolve_target_linear_names
from fractal_peft.quant import fast_nf4_eval_cache
from fractal_peft.tasks.llm import (
    ByteLevelTestTokenizer,
    TinyGQAQwenForCausalLM,
    build_standard_math_retention_set,
    evaluate_retention_metrics,
    load_llm_and_tokenizer,
    load_wikitext_retention_paragraphs,
    temporary_gpu_lm_head,
)
from fractal_peft.tasks.llm_continual import (
    DOMAIN_MAX_NEW_TOKENS,
    STAGE_ORDER_8,
    build_continual_domain_splits,
    evaluate_continual_domain,
    restore_linear_weights_from_cpu,
    run_sequential_continual_trajectory,
    snapshot_linear_weights_cpu,
)
from fractal_peft.tasks.public_benchmarks import (
    evaluate_gsm8k_accuracy,
    evaluate_mmlu_accuracy,
    load_public_gsm8k_eval_set,
    load_public_mmlu_eval_set,
)


@dataclass(frozen=True)
class VariantSpec:
    tag: str
    method: str
    granularity: str
    solidification_mode: str
    vein_hardness: float
    calib_key: str
    default_lr: float


VARIANT_SPECS: tuple[VariantSpec, ...] = (
    VariantSpec(
        tag="lora",
        method="lora",
        granularity="block8",
        solidification_mode="global",
        vein_hardness=0.98,
        calib_key="lora",
        default_lr=3e-4,
    ),
    VariantSpec(
        tag="rosa_hybrid_b8",
        method="rosa_hybrid",
        granularity="block8",
        solidification_mode="global",
        vein_hardness=0.98,
        calib_key="rosa_hybrid_b8_aslr",
        default_lr=1e-4,
    ),
    VariantSpec(
        tag="depin_global_b8",
        method="depin_cfisher_ip",
        granularity="block8",
        solidification_mode="global",
        vein_hardness=0.98,
        calib_key="depin_cfisher_ip_b8_aslr",
        default_lr=1e-3,
    ),
    VariantSpec(
        tag="depin_vein_b8",
        method="depin_cfisher_ip",
        granularity="block8",
        solidification_mode="invaded",
        vein_hardness=0.98,
        calib_key="depin_cfisher_ip_b8_aslr",
        default_lr=1e-3,
    ),
)

VARIANT_BY_TAG: dict[str, VariantSpec] = {v.tag: v for v in VARIANT_SPECS}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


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


def _resolve_calibrated_lrs(
    calib_source: Path | None,
    mode_key: str = "Qwen2.5-7B_bf16_r8",
) -> tuple[dict[str, float], dict[str, Any]]:
    lrs: dict[str, float] = {}
    provenance: dict[str, Any] = {"source_path": None, "mode_key": mode_key, "used_fallback": True}
    raw_best: dict[str, Any] = {}
    if calib_source is not None and calib_source.exists():
        data = json.loads(calib_source.read_text(encoding="utf-8"))
        if mode_key in data and "best_lr" in data[mode_key]:
            raw_best = dict(data[mode_key]["best_lr"])
            provenance["source_path"] = str(calib_source)
            provenance["used_fallback"] = False
    for spec in VARIANT_SPECS:
        if spec.calib_key in raw_best:
            lrs[spec.tag] = float(raw_best[spec.calib_key])
        else:
            lrs[spec.tag] = float(spec.default_lr)
    provenance["resolved_lrs"] = dict(lrs)
    return lrs, provenance


def summarize_8stage(out_dir: Path, lr_provenance: dict[str, Any]) -> dict[str, Any]:
    runs = _load_jsonl(out_dir / "continual_8stage_runs.jsonl")
    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_method.setdefault(str(r["method"]), []).append(r)

    base_metrics = runs[0].get("base_metrics", {}) if runs else {}
    method_stats: dict[str, Any] = {}
    for m_tag, recs in by_method.items():
        recs_s = sorted(recs, key=lambda x: int(x["seed"]))
        col_vals = [
            float(x["mean_tile_collision_rate"])
            for x in recs_s
            if x.get("mean_tile_collision_rate") is not None
        ]
        mmlu_curves = [
            [
                float(sr["mmlu_retention_acc"])
                for sr in x["stage_records"]
                if "mmlu_retention_acc" in sr
            ]
            for x in recs_s
        ]
        mean_mmlu_curve = (
            np.mean(np.asarray(mmlu_curves, dtype=np.float64), axis=0).tolist()
            if mmlu_curves and all(len(c) == len(mmlu_curves[0]) for c in mmlu_curves)
            else []
        )
        stat_entry: dict[str, Any] = {
            "n_seeds": len(recs_s),
            "trainable_params_per_stage": int(recs_s[0]["trainable_params_per_stage"]),
            "lr": float(recs_s[0]["lr"]),
            "solidification_mode": str(recs_s[0].get("solidification_mode", "global")),
            "final_avg_acc_mean": float(np.mean([float(x["final_avg_acc"]) for x in recs_s])),
            "final_avg_acc_std": float(np.std([float(x["final_avg_acc"]) for x in recs_s])),
            "diag_acc_mean": float(np.mean([float(x["diagonal_plasticity_acc"]) for x in recs_s])),
            "diag_acc_std": float(np.std([float(x["diagonal_plasticity_acc"]) for x in recs_s])),
            "bwt_mean": float(np.mean([float(x["backward_transfer"]) for x in recs_s])),
            "bwt_std": float(np.std([float(x["backward_transfer"]) for x in recs_s])),
            "max_forgetting_mean": float(np.mean([float(x["max_forgetting"]) for x in recs_s])),
            "max_forgetting_std": float(np.std([float(x["max_forgetting"]) for x in recs_s])),
            "mmlu_mean": float(np.mean([float(x["final_mmlu_acc"]) for x in recs_s]))
            if all("final_mmlu_acc" in x for x in recs_s)
            else None,
            "mmlu_std": float(np.std([float(x["final_mmlu_acc"]) for x in recs_s]))
            if all("final_mmlu_acc" in x for x in recs_s)
            else None,
            "gsm8k_mean": float(np.mean([float(x["final_gsm8k_acc"]) for x in recs_s]))
            if all("final_gsm8k_acc" in x for x in recs_s)
            else None,
            "gsm8k_std": float(np.std([float(x["final_gsm8k_acc"]) for x in recs_s]))
            if all("final_gsm8k_acc" in x for x in recs_s)
            else None,
            "math_ret_mean": float(np.mean([float(x["final_math_retention_acc"]) for x in recs_s])),
            "wiki_ppl_mean": float(np.mean([float(x["final_wikitext_ppl"]) for x in recs_s])),
            "wiki_ppl_std": float(np.std([float(x["final_wikitext_ppl"]) for x in recs_s])),
            "mean_tile_collision_rate": float(np.mean(col_vals)) if col_vals else None,
            "std_tile_collision_rate": float(np.std(col_vals)) if col_vals else None,
            "mean_mmlu_curve": mean_mmlu_curve,
        }
        method_stats[m_tag] = stat_entry

    paired_pairs = (
        ("depin_vein_b8", "depin_global_b8"),
        ("depin_vein_b8", "lora"),
        ("depin_vein_b8", "rosa_hybrid_b8"),
        ("depin_global_b8", "lora"),
        ("depin_global_b8", "rosa_hybrid_b8"),
    )
    paired_tests: dict[str, Any] = {}
    for cand_m, ref_m in paired_pairs:
        if cand_m not in by_method or ref_m not in by_method:
            continue
        c_recs = sorted(by_method[cand_m], key=lambda x: int(x["seed"]))
        r_recs = sorted(by_method[ref_m], key=lambda x: int(x["seed"]))
        if [int(x["seed"]) for x in c_recs] != [int(x["seed"]) for x in r_recs]:
            continue
        prefix = f"{cand_m}_vs_{ref_m}"
        for m_key, short in (
            ("final_avg_acc", "avg_acc"),
            ("backward_transfer", "bwt"),
            ("diagonal_plasticity_acc", "diag_acc"),
            ("final_wikitext_ppl", "wiki_ppl"),
            ("final_mmlu_acc", "mmlu"),
            ("final_gsm8k_acc", "gsm8k"),
            ("mean_tile_collision_rate", "collision_rate"),
        ):
            if all(x.get(m_key) is not None for x in c_recs) and all(
                x.get(m_key) is not None for x in r_recs
            ):
                paired_tests[f"{prefix}_{short}"] = _paired_test(
                    [float(x[m_key]) for x in c_recs],
                    [float(x[m_key]) for x in r_recs],
                )

    summary = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_trajectories": len(runs),
        "stages": list(runs[0]["stages"]) if runs else list(STAGE_ORDER_8),
        "lr_provenance": lr_provenance,
        "base_metrics": base_metrics,
        "methods": method_stats,
        "paired_tests": paired_tests,
    }
    out_path = out_dir / "continual_8stage_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved 8-stage summary -> {out_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="B2 (H11): 8-stage zero-replay continual merging with invaded-channel mineral precipitation"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase3_7b/b2_8stage"))
    parser.add_argument(
        "--lr-calib-source",
        type=Path,
        default=Path("results/phase3_7b/out/lr_calibration_7b.json"),
    )
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=[v.tag for v in VARIANT_SPECS],
        choices=[v.tag for v in VARIANT_SPECS],
    )
    parser.add_argument("--epochs-per-stage", type=int, default=4)
    parser.add_argument("--train-per-domain", type=int, default=192)
    parser.add_argument("--val-per-domain", type=int, default=48)
    parser.add_argument("--test-per-domain", type=int, default=80)
    parser.add_argument("--mmlu-per-subject", type=int, default=20)
    parser.add_argument("--gsm8k-count", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--cpu-embed-head",
        action="store_true",
        help="Keep embed_tokens and lm_head in CPU RAM so all 28 7B bf16 layers fit in <=13.5 GiB VRAM.",
    )
    parser.add_argument("--vein-hardness", type=float, default=0.98)
    parser.add_argument("--solidification-rate", type=float, default=0.90)
    parser.add_argument("--hf-home", type=str, default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--smoke", action="store_true")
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

    lrs, lr_provenance = _resolve_calibrated_lrs(args.lr_calib_source)
    print(f"Resolved LRs (provenance={lr_provenance})", flush=True)

    if args.smoke:
        torch.manual_seed(7)
        tokenizer: Any = ByteLevelTestTokenizer()
        model: torch.nn.Module = TinyGQAQwenForCausalLM(
            vocab_size=tokenizer.vocab_size,
            hidden_size=128,
            num_layers=2,
            n_heads=4,
            n_kv_heads=4,
            ff_size=256,
            max_len=512,
        )
        dev_str = "cpu"
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
        stages: tuple[str, ...] = ("t1_sql", "t2_clinical", "t5_cypher_graph", "t6_sec_firewall")
        seeds = (0,)
        train_n, val_n, test_n, ep_n = 8, 4, 4, 1
        bsz, accum, eval_bsz = 4, 1, 4
        wiki_paragraphs = ["Percolation clusters form spanning backbones across disordered media."]
        std_math_items = [("Question: 3 * 4 + 2?\nAnswer:", 14)]
        mmlu_items = None
        gsm8k_items = None
        model_label = "TinyGQAQwen-Smoke"
        mode_tag = "TinyGQAQwen_smoke_r8"
    else:
        model, tokenizer = load_llm_and_tokenizer(
            args.model_name,
            device=args.device,
            cpu_embed_and_head=args.cpu_embed_head,
        )
        dev_str = args.device
        target_modules = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
        stages = STAGE_ORDER_8
        seeds = tuple(int(s) for s in args.seeds)
        train_n = args.train_per_domain
        val_n = args.val_per_domain
        test_n = args.test_per_domain
        ep_n = args.epochs_per_stage
        bsz, accum, eval_bsz = args.batch_size, args.grad_accum_steps, args.eval_batch_size
        mmlu_items = load_public_mmlu_eval_set(
            per_subject=args.mmlu_per_subject, n_shots=5, require_public_hub=True
        )
        gsm8k_items = load_public_gsm8k_eval_set(
            count=args.gsm8k_count, n_shots=4, require_public_hub=True
        )
        wiki_paragraphs = load_wikitext_retention_paragraphs(max_paragraphs=32)
        std_math_items = build_standard_math_retention_set(count=90)
        model_label = args.model_name
        mode_tag = f"{args.model_name.split('/')[-1]}_bf16_r{args.rank}_8stage"

    dev = torch.device(dev_str if (dev_str != "cuda" or torch.cuda.is_available()) else "cpu")
    target_names = resolve_target_linear_names(
        model,
        target_modules=target_modules,
        exclude_modules=("lm_head",),
        require_block16=False,
        min_block_size=8,
    )
    print(f"Resolved {len(target_names)} target block8 linear modules for {mode_tag}.", flush=True)
    base_snapshot = snapshot_linear_weights_cpu(model, target_names)
    domain_splits = build_continual_domain_splits(
        train_per_domain=train_n,
        val_per_domain=val_n,
        test_per_domain=test_n,
        stages=stages,
    )

    base_path = args.out_dir / f"frozen_base_{mode_tag}.json"
    if base_path.exists():
        base_metrics = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=False)
        with fast_nf4_eval_cache(model):
            with temporary_gpu_lm_head(model, dev):
                base_dom = {
                    d: evaluate_continual_domain(
                        model,
                        tokenizer,
                        domain_splits[d]["test"],
                        device=dev,
                        batch_size=eval_bsz,
                        max_new_tokens=DOMAIN_MAX_NEW_TOKENS.get(d, 112),
                    )
                    for d in stages
                }
            ret_base = evaluate_retention_metrics(
                model=model,
                tokenizer=tokenizer,
                wiki_paragraphs=wiki_paragraphs,
                std_math_items=std_math_items,
                batch_size=eval_bsz,
                device=dev,
            )
            with temporary_gpu_lm_head(model, dev):
                base_mmlu = (
                    evaluate_mmlu_accuracy(
                        model,
                        tokenizer,
                        mmlu_items,
                        device=dev,
                        batch_size=min(4, max(1, eval_bsz)),
                    )
                    if mmlu_items is not None
                    else None
                )
                base_gsm8k = (
                    evaluate_gsm8k_accuracy(
                        model, tokenizer, gsm8k_items, device=dev, batch_size=eval_bsz
                    )
                    if gsm8k_items is not None
                    else None
                )
        base_metrics = {
            "mode_tag": mode_tag,
            "model_name": model_label,
            "quantize_4bit": False,
            "domain_accuracies": base_dom,
            "math_retention_acc": float(ret_base["std_math_retention_acc"]),
            "wikitext_ppl": float(ret_base["wikitext_ppl"]),
        }
        if base_mmlu is not None:
            base_metrics["mmlu_acc"] = base_mmlu
        if base_gsm8k is not None:
            base_metrics["gsm8k_acc"] = base_gsm8k
        base_path.write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")
        print(f"Frozen base metrics ({mode_tag}): {base_metrics}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    runs_path = args.out_dir / "continual_8stage_runs.jsonl"
    existing = _load_jsonl(runs_path)
    done_keys = {(str(r["method"]), int(r["seed"])) for r in existing}
    all_records: list[dict[str, Any]] = list(existing)

    active_variants = [VARIANT_BY_TAG[t] for t in args.methods]
    for seed in seeds:
        k_by_variant: dict[str, int] = {
            str(r["method"]): int(r["trainable_params_per_stage"])
            for r in all_records
            if int(r["seed"]) == int(seed)
        }
        for spec in active_variants:
            key = (spec.tag, int(seed))
            if key in done_keys:
                rec = next(
                    r
                    for r in all_records
                    if str(r["method"]) == spec.tag and int(r["seed"]) == int(seed)
                )
                k_by_variant[spec.tag] = int(rec["trainable_params_per_stage"])
                print(f"  [skip] {spec.tag} seed={seed} already complete.", flush=True)
                continue

            restore_linear_weights_from_cpu(model, base_snapshot, quantize_4bit=False)
            rec = run_sequential_continual_trajectory(
                model=model,
                tokenizer=tokenizer,
                domain_splits=domain_splits,
                wiki_paragraphs=wiki_paragraphs,
                std_math_items=std_math_items,
                method=spec.method,
                rank=args.rank,
                lora_rank=1,
                lr=lrs[spec.tag],
                epochs_per_stage=ep_n,
                batch_size=bsz,
                grad_accum_steps=accum,
                eval_batch_size=eval_bsz,
                quantize_4bit=False,
                solidification_rate=args.solidification_rate,
                seed=seed,
                device=dev_str,
                stages=stages,
                target_modules=target_modules,
                mmlu_items=mmlu_items,
                gsm8k_items=gsm8k_items,
                gradient_checkpointing=args.gradient_checkpointing,
                gsm8k_final_stage_only=True,
                granularity=spec.granularity,
                solidification_mode=spec.solidification_mode,
                vein_hardness=args.vein_hardness,
                eval_seen_only_intermediate=True,
                mmlu_every_n_stages=2,
            )
            rec["base_method"] = spec.method
            rec["method"] = spec.tag
            rec["mode_tag"] = mode_tag
            rec["model_name"] = model_label
            rec["lr_provenance"] = lr_provenance
            rec["base_metrics"] = base_metrics
            _append_jsonl(runs_path, rec)
            all_records.append(rec)
            done_keys.add(key)
            k_by_variant[spec.tag] = int(rec["trainable_params_per_stage"])

            coll_str = (
                f"{rec['mean_tile_collision_rate'] * 100:.2f}%"
                if rec.get("mean_tile_collision_rate") is not None
                else "n/a"
            )
            mmlu_str = (
                f"{rec['final_mmlu_acc'] * 100:.2f}%"
                if rec.get("final_mmlu_acc") is not None
                else "n/a"
            )
            gsm_str = (
                f"{rec['final_gsm8k_acc'] * 100:.2f}%"
                if rec.get("final_gsm8k_acc") is not None
                else "n/a"
            )
            diag_map = {
                sr["trained_domain"]: round(
                    float(sr["domain_accuracies"][sr["trained_domain"]]) * 100.0, 1
                )
                for sr in rec["stage_records"]
            }
            print(
                f"  [{mode_tag} seed={seed}] {spec.tag:16s} | "
                f"K={rec['trainable_params_per_stage']:,} | "
                f"AvgAcc={rec['final_avg_acc'] * 100:.2f}% | "
                f"Diag={rec['diagonal_plasticity_acc'] * 100:.2f}% | "
                f"BWT={rec['backward_transfer'] * 100:+.2f}pp | "
                f"Coll={coll_str} | MMLU={mmlu_str} | GSM8K={gsm_str} | "
                f"WikiPPL={rec['final_wikitext_ppl']:.2f} | {rec['total_elapsed_sec']:.1f}s",
                flush=True,
            )
            print(f"    [Stage-diag] {diag_map}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        assert_exact_budget_parity(k_by_variant)

    summarize_8stage(args.out_dir, lr_provenance=lr_provenance)
    print(f"B2 8-stage runner finished in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
