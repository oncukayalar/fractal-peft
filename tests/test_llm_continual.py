"""Unit tests for Stage 3.4 4-domain sequential continual LLM merging & evaluation (`H9`)."""

from __future__ import annotations

import torch

from fractal_peft import assert_exact_budget_parity
from fractal_peft.tasks.llm import ByteLevelTestTokenizer, TinyGQAQwenForCausalLM
from fractal_peft.tasks.llm_continual import (
    STAGE_ORDER,
    _check_domain_prediction,
    build_continual_domain_splits,
    restore_linear_weights_from_cpu,
    run_sequential_continual_trajectory,
    snapshot_linear_weights_cpu,
)


def test_continual_domain_splits_disjoint_and_well_formed() -> None:
    splits = build_continual_domain_splits(
        train_per_domain=32,
        val_per_domain=12,
        test_per_domain=16,
        seed=42,
    )
    assert tuple(splits.keys()) == STAGE_ORDER
    for dom in STAGE_ORDER:
        tr = splits[dom]["train"]
        va = splits[dom]["val"]
        te = splits[dom]["test"]
        assert len(tr) == 32
        assert len(va) == 12
        assert len(te) == 16

        tr_p = {ex.prompt for ex in tr}
        va_p = {ex.prompt for ex in va}
        te_p = {ex.prompt for ex in te}
        assert len(tr_p & va_p) == 0
        assert len(tr_p & te_p) == 0
        assert len(va_p & te_p) == 0

        # Ground-truth completion must always pass domain verifier
        for ex in te[:4]:
            assert _check_domain_prediction(dom, ex.completion, ex.expected_key)
            assert not _check_domain_prediction(dom, "invalid output 99999", ex.expected_key)


def test_sequential_continual_trajectory_smoke_and_exact_k_parity() -> None:
    torch.manual_seed(7)
    tokenizer = ByteLevelTestTokenizer()
    # hidden_size=128, n_heads=4, n_kv_heads=4 -> q,k,v,o are (128, 128), d_out+d_in=256!
    # For any integer rank (r=8 or r_lora=1 + r_sparse=7), K_layer = r * 256 -> exact BSR-16!
    model = TinyGQAQwenForCausalLM(
        vocab_size=tokenizer.vocab_size,
        hidden_size=128,
        num_layers=2,
        n_heads=4,
        n_kv_heads=4,
        ff_size=256,
        max_len=512,
    )
    target_names = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and "self_attn." in name
    ]
    base_snap = snapshot_linear_weights_cpu(model, target_names)

    splits = build_continual_domain_splits(
        train_per_domain=8,
        val_per_domain=4,
        test_per_domain=4,
        seed=11,
    )
    wiki = ["Percolation clusters form spanning backbones across disordered media."]
    math_items = [("Question: 3 * 4 + 2?\nAnswer:", 14)]

    k_counts: dict[str, int] = {}
    for method in ("lora", "rosa_hybrid", "depin_cfisher_ip", "hybrid_lora_cfisher"):
        restore_linear_weights_from_cpu(model, base_snap, quantize_4bit=False)
        res = run_sequential_continual_trajectory(
            model=model,
            tokenizer=tokenizer,
            domain_splits=splits,
            wiki_paragraphs=wiki,
            std_math_items=math_items,
            method=method,
            rank=8,
            lora_rank=1,
            lr=1e-3,
            epochs_per_stage=2,
            batch_size=4,
            grad_accum_steps=1,
            eval_batch_size=4,
            quantize_4bit=(method == "hybrid_lora_cfisher"),
            seed=0,
            device="cpu",
            stages=("t1_sql", "t2_clinical"),
            target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        )
        assert len(res["acc_matrix"]) == 2
        assert len(res["acc_matrix"][0]) == 2
        assert res["trainable_params_per_stage"] == 8 * (128 + 128) * 8  # 8 layers * 2048 = 16,384
        k_counts[method] = int(res["trainable_params_per_stage"])

    assert_exact_budget_parity(k_counts)
