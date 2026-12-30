"""Offline CPU unit and parity tests for the Causal LM PEFT benchmark suite."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from fractal_peft import assert_exact_budget_parity
from fractal_peft.tasks.llm import (
    LLMCalibrationCache,
    build_standard_math_retention_set,
    build_titan31_splits,
    evaluate_retention_metrics,
    evaluate_titan_accuracy,
    get_llm_attention_target_names,
    load_llm_and_tokenizer,
    load_wikitext_retention_paragraphs,
    run_llm_peft_experiment,
)


def test_titan31_splits_disjoint_and_exact_formulas() -> None:
    splits = build_titan31_splits(train_per_template=4, val_per_template=2, test_per_template=3)
    assert len(splits["train"]) == 48
    assert len(splits["val"]) == 24
    assert len(splits["test"]) == 36

    prompts_tr = {ex.prompt for ex in splits["train"]}
    prompts_va = {ex.prompt for ex in splits["val"]}
    prompts_te = {ex.prompt for ex in splits["test"]}
    assert prompts_tr.isdisjoint(prompts_va)
    assert prompts_tr.isdisjoint(prompts_te)
    assert prompts_va.isdisjoint(prompts_te)

    for ex in splits["train"] + splits["val"] + splits["test"]:
        assert 0 <= ex.step1_val < 23
        assert 0 <= ex.final_val < 23
        assert f"Final Answer: {ex.final_val}" in ex.completion


@pytest.mark.parametrize("granularity", ["element", "block16"])
def test_llm_runner_exact_budget_parity_and_zero_base_mutation(granularity: str) -> None:
    model, tok = load_llm_and_tokenizer("tiny-qwen-test", device="cpu")
    targets = get_llm_attention_target_names(model)
    assert len(targets) == 8

    splits = build_titan31_splits(train_per_template=1, val_per_template=1, test_per_template=1)
    wiki = load_wikitext_retention_paragraphs(max_paragraphs=4)
    math_set = build_standard_math_retention_set(count=4)
    b_tit = evaluate_titan_accuracy(
        model, splits["test"], tok, batch_size=4, device=model.lm_head.weight.device
    )
    b_ret = evaluate_retention_metrics(
        model, tok, wiki, math_set, batch_size=4, device=model.lm_head.weight.device
    )
    base_metrics = {**b_tit, **b_ret}
    cache = LLMCalibrationCache(knn=16)

    methods = (
        "lora",
        "random_sparse",
        "fisher_topk",
        "fractal_ip",
        "fractal_ip_grad",
        "fractal_ip_permuted",
        "fisher_ip",
        "fisher_ip_grad",
    )
    counts: dict[str, int] = {}
    for m in methods:
        res = run_llm_peft_experiment(
            model=model,
            tokenizer=tok,
            splits=splits,
            wiki_paragraphs=wiki,
            std_math_items=math_set,
            base_metrics=base_metrics,
            method=m,
            rank=8,
            granularity=granularity,
            inertia_force=4.2,
            lr=1e-3,
            seed=0,
            split="test",
            epochs=1,
            batch_size=4,
            grad_accum_steps=1,
            eval_batch_size=4,
            device="cpu",
            calib_cache=cache,
            model_tag="tiny-qwen-test",
        )
        counts[m] = res.adapter_params
        assert res.adapter_params == res.total_trainable_params

    assert_exact_budget_parity(counts)


def test_run_llm_benchmark_cli_smoke(tmp_path: Path) -> None:
    """Smoke-test the exact CLI entrypoint used by Colab H100 before any remote job starts."""
    out_dir = tmp_path / "out"
    cmd = [
        sys.executable,
        "scripts/run_llm_benchmark.py",
        "--model-name",
        "tiny-qwen-test",
        "--output-dir",
        str(out_dir),
        "--seeds",
        "1",
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--grad-accum",
        "1",
        "--eval-batch-size",
        "6",
        "--train-per-template",
        "1",
        "--val-per-template",
        "1",
        "--test-per-template",
        "1",
        "--wiki-paragraphs",
        "4",
        "--std-math-count",
        "4",
        "--smoke-fast",
        "--device",
        "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "llm_summary.json").exists()
    assert (out_dir / "llm_runs.jsonl").exists()


def test_enable_cpu_embed_and_head_with_layer_offload() -> None:
    """Verify cpu_offload_layers pins the first N layers to CPU and runs Mistral forward cleanly."""
    import torch
    from transformers import MistralConfig, MistralForCausalLM

    from fractal_peft.tasks.llm import enable_cpu_embed_and_head, temporary_gpu_lm_head

    cfg = MistralConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
    )
    model = MistralForCausalLM(cfg)
    model = enable_cpu_embed_and_head(model, "cpu", cpu_offload_layers=2)
    assert getattr(model, "_cpu_embed_and_head", False) is True
    assert getattr(model, "_cpu_offload_layers", 0) == 2
    assert model.model.embed_tokens.weight.device.type == "cpu"
    assert model.lm_head.weight.device.type == "cpu"
    assert all(p.device.type == "cpu" for p in model.model.layers[0].parameters())
    assert all(p.device.type == "cpu" for p in model.model.layers[1].parameters())

    inp = torch.randint(0, 256, (2, 8))
    with torch.no_grad():
        with temporary_gpu_lm_head(model, "cpu"):
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp))
    assert out.logits.shape == (2, 8, 256)
    assert out.logits.device.type == "cpu"
    assert all(p.device.type == "cpu" for p in model.model.layers[0].parameters())
    assert all(p.device.type == "cpu" for p in model.model.layers[1].parameters())
