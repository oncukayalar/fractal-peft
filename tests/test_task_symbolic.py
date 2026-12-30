"""Unit and smoke tests for Domain 3: Compositional modular-sequence routing."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from fractal_peft import (
    ALL_METHODS,
    OrderedAxisCache,
    adapter_float_count,
    assert_exact_budget_parity,
    compute_target_k,
    inject_adapters,
    trainable_float_count,
)
from fractal_peft.tasks import TaskRunResult
from fractal_peft.tasks.symbolic import (
    FT_TRAIN_TRIPLES_COUNT,
    FT_VAL_TRIPLES_COUNT,
    OP_TOKENS,
    P_MOD,
    PRETRAIN_TRIPLES_COUNT,
    PRETRAIN_VAL_TRIPLES_COUNT,
    SEP_TOKEN,
    TEST_NEW_TRIPLES_COUNT,
    TEST_SIBLING_TRIPLES_COUNT,
    VOCAB_SIZE,
    CausalSymbolicTransformer,
    build_symbolic_splits,
    compute_mid_ans,
    ensure_symbolic_base,
    make_sequences,
    run_symbolic_experiment,
    verify_splits_disjoint,
)

PEFT_METHODS = (
    "lora",
    "random_sparse",
    "fisher_topk",
    "fractal_ip",
    "fractal_ip_permuted",
    "fisher_ip",
)


def test_symbolic_splits_strict_disjoint_and_sizes() -> None:
    splits = build_symbolic_splits(partition_seed=42)
    verify_splits_disjoint(splits)

    assert splits.pretrain.shape == (PRETRAIN_TRIPLES_COUNT, 3)
    assert splits.pretrain_val.shape == (PRETRAIN_VAL_TRIPLES_COUNT, 3)
    assert splits.ft_train.shape == (FT_TRAIN_TRIPLES_COUNT, 3)
    assert splits.ft_val.shape == (FT_VAL_TRIPLES_COUNT, 3)
    assert splits.test_new.shape == (TEST_NEW_TRIPLES_COUNT, 3)
    assert splits.test_sibling.shape == (TEST_SIBLING_TRIPLES_COUNT, 3)

    assert len(splits.ft_train) == 512
    assert len(splits.ft_val) == 256
    assert len(splits.test_new) == 1024
    assert len(splits.test_sibling) == 1024

    # Explicit pairwise set-disjointness check
    sets = [
        {tuple(row) for row in arr.tolist()}
        for arr in (
            splits.pretrain,
            splits.pretrain_val,
            splits.ft_train,
            splits.ft_val,
            splits.test_new,
            splits.test_sibling,
        )
    ]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j]), f"Splits {i} and {j} overlap!"

    # Deterministic across calls
    splits_again = build_symbolic_splits(partition_seed=42)
    assert np.array_equal(splits.ft_train, splits_again.ft_train)
    assert np.array_equal(splits.test_new, splits_again.test_new)


def test_symbolic_sequences_and_rules() -> None:
    triples = np.array([[5, 11, 13], [0, 18, 1], [18, 17, 16]], dtype=np.int64)
    seq_pre = make_sequences(triples, (0, 1, 2, 3), shifted_op0=False)
    assert seq_pre.shape == (12, 7)
    assert int(seq_pre.min()) >= 0
    assert int(seq_pre.max()) < VOCAB_SIZE
    assert torch.all(seq_pre[:, 4] == SEP_TOKEN)
    assert torch.equal(seq_pre[:3, 0], torch.full((3,), OP_TOKENS[0]))
    assert torch.equal(seq_pre[3:6, 0], torch.full((3,), OP_TOKENS[1]))

    # Verify shifted OP_0 differs from pretrain OP_0
    seq_shift = make_sequences(triples, (0,), shifted_op0=True)
    assert seq_shift.shape == (3, 7)
    assert not torch.equal(seq_shift[:, 5:7], seq_pre[:3, 5:7])

    # Spot-check analytical rule values mod P_MOD
    mid0, ans0 = compute_mid_ans(0, 5, 11, 13, shifted=False)
    assert mid0 == (5 + 2 * 11) % P_MOD
    assert ans0 == (mid0 * 13) % P_MOD

    mid0_s, ans0_s = compute_mid_ans(0, 5, 11, 13, shifted=True)
    assert mid0_s == (2 * 5 + 3 * 11) % P_MOD
    assert ans0_s == (mid0_s + 2 * 13) % P_MOD


def test_ensure_symbolic_base_convergence() -> None:
    info = ensure_symbolic_base(cache_dir="checkpoints/symbolic", device="cuda")
    per_op = info["pretrain_val_metrics"]["per_op"]
    assert set(per_op.keys()) == {"OP_0", "OP_1", "OP_2", "OP_3"}
    for op_name, stats in per_op.items():
        assert stats["ans_acc"] >= 0.99, f"{op_name} ans_acc={stats['ans_acc']} < 0.99"
        assert stats["joint_acc"] >= 0.99, f"{op_name} joint_acc={stats['joint_acc']} < 0.99"
    assert info["pre_sibling_acc"] >= 0.99

    info_cached = ensure_symbolic_base(cache_dir="checkpoints/symbolic", device="cuda")
    assert info_cached["cached"] is True


@pytest.mark.parametrize("granularity", ["element", "block16"])
@pytest.mark.parametrize("rank", [4, 8])
def test_symbolic_exact_k_parity(granularity: str, rank: int) -> None:
    torch.manual_seed(0)
    base_model = CausalSymbolicTransformer()
    target_names = base_model.target_layer_names()
    assert len(target_names) == 16

    named = dict(base_model.named_modules())
    expected_total_k = sum(
        compute_target_k(
            int(named[n].out_features),
            int(named[n].in_features),
            rank=rank,
            granularity=granularity,
        )
        for n in target_names
    )

    rng = np.random.default_rng(99)
    fisher_dict = {n: rng.random(tuple(named[n].weight.shape)) ** 2 for n in target_names}
    cache = OrderedAxisCache()

    adapter_counts: dict[str, int] = {}
    total_counts: dict[str, int] = {}
    for method in PEFT_METHODS:
        m = copy.deepcopy(base_model)
        m, summary = inject_adapters(
            m,
            target_names=target_names,
            method=method,
            rank=rank,
            granularity=granularity,
            inertia_force=4.2,
            fisher_dict=fisher_dict,
            ordering_cache=cache,
            seed=5,
            unfreeze_prefixes=(),
        )
        adapter_counts[method] = adapter_float_count(m)
        total_counts[method] = trainable_float_count(m)
        assert summary["adapter_params"] == adapter_counts[method]
        assert adapter_counts[method] == total_counts[method]
        assert adapter_counts[method] == expected_total_k

        # Embeddings, norms, and lm_head must remain frozen
        assert not m.tok_emb.weight.requires_grad
        assert not m.pos_emb.weight.requires_grad
        assert not m.norm_f.weight.requires_grad
        assert not m.lm_head.weight.requires_grad

    assert_exact_budget_parity(adapter_counts)
    assert_exact_budget_parity(total_counts)


def test_run_symbolic_experiment_smoke_all_methods() -> None:
    cache = OrderedAxisCache()
    peft_counts: dict[str, int] = {}

    for method in ALL_METHODS:
        res = run_symbolic_experiment(
            method=method,
            rank=8,
            granularity="element",
            inertia_force=4.2,
            lr=1e-3 if method != "full_ft" else 3e-4,
            seed=0,
            split="test",
            cache_dir="checkpoints/symbolic",
            epochs=2,
            batch_size=64,
            device="cuda",
            ordering_cache=cache,
        )
        assert isinstance(res, TaskRunResult)
        assert res.domain == "symbolic"
        assert res.task == "modular_routing_shift"
        assert res.primary_metric_name == "new_rule_acc"
        assert 0.0 <= res.primary_metric <= 1.0
        assert res.mean_erank >= 0.0 and not math.isnan(res.mean_erank)
        assert "sibling_retention_acc" in res.extra
        assert "forgetting_drop" in res.extra
        assert "combined_score" in res.extra
        assert "singular_spectrum_summary" in res.extra

        if method != "full_ft":
            assert res.adapter_params == res.total_trainable_params
            peft_counts[method] = res.adapter_params
        else:
            assert res.total_trainable_params > max(peft_counts.values())

    assert_exact_budget_parity(peft_counts)

    # Also smoke-test split="val" and block16 granularity
    val_res = run_symbolic_experiment(
        method="fractal_ip",
        rank=8,
        granularity="block16",
        inertia_force=4.2,
        lr=1e-3,
        seed=0,
        split="val",
        cache_dir="checkpoints/symbolic",
        epochs=2,
        batch_size=64,
        device="cuda",
        ordering_cache=cache,
    )
    assert val_res.primary_metric_name == "val_new_acc"
    assert "val_sibling_acc" in val_res.extra
    assert val_res.adapter_params == peft_counts["fractal_ip"]
