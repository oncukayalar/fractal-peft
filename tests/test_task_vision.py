"""Tests for Vision domain task (ViT-Small/16 on DTD & EuroSAT)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch
import torch.nn as nn

from fractal_peft import (
    ALL_METHODS,
    LoRALinear,
    SparseMaskLinear,
    adapter_float_count,
    assert_exact_budget_parity,
    compute_target_k,
    inject_adapters,
    trainable_float_count,
)
from fractal_peft.tasks.vision import (
    _load_or_update_ordering_cache,
    create_vit_small_model,
    get_vision_target_names,
    load_vision_dataset,
    run_vision_experiment,
)

PEFT_METHODS = (
    "lora",
    "random_sparse",
    "fisher_topk",
    "fractal_ip",
    "fractal_ip_permuted",
    "fisher_ip",
)


@pytest.mark.parametrize(
    ("dataset_name", "expected_classes", "expected_counts", "shots_per_class"),
    [
        ("dtd", 47, (376, 188, 1880), (8, 4, 40)),
        ("eurosat", 10, (200, 100, 1000), (20, 10, 100)),
    ],
)
def test_vision_dataset_disjoint_splits_and_counts(
    dataset_name: str,
    expected_classes: int,
    expected_counts: tuple[int, int, int],
    shots_per_class: tuple[int, int, int],
) -> None:
    payload = load_vision_dataset(dataset_name, cache_dir="checkpoints/vision", data_root="data")
    assert int(payload["num_classes"]) == expected_classes

    train_x, train_y = payload["train_x"], payload["train_y"]
    val_x, val_y = payload["val_x"], payload["val_y"]
    test_x, test_y = payload["test_x"], payload["test_y"]

    n_tr, n_va, n_te = expected_counts
    assert tuple(train_x.shape) == (n_tr, 3, 224, 224)
    assert tuple(val_x.shape) == (n_va, 3, 224, 224)
    assert tuple(test_x.shape) == (n_te, 3, 224, 224)
    assert tuple(train_y.shape) == (n_tr,)
    assert tuple(val_y.shape) == (n_va,)
    assert tuple(test_y.shape) == (n_te,)

    # Normalized range with mean=0.5, std=0.5 is in [-1.0, 1.0]
    assert float(train_x.min()) >= -1.01
    assert float(train_x.max()) <= 1.01

    # Verify exact stratified shot counts per class
    s_tr, s_va, s_te = shots_per_class
    for split_y, expected_shot in ((train_y, s_tr), (val_y, s_va), (test_y, s_te)):
        counts = Counter(split_y.tolist())
        assert len(counts) == expected_classes
        assert all(v == expected_shot for v in counts.values())

    # Verify strict disjointness of source sample IDs across train / val / test
    train_ids = set(payload["train_ids"])
    val_ids = set(payload["val_ids"])
    test_ids = set(payload["test_ids"])
    assert len(train_ids) == n_tr
    assert len(val_ids) == n_va
    assert len(test_ids) == n_te
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0


def test_vit_target_layers_and_deterministic_head() -> None:
    target_names = get_vision_target_names()
    assert len(target_names) == 36

    m1 = create_vit_small_model(num_classes=47, seed=7, cache_dir="checkpoints/vision")
    m2 = create_vit_small_model(num_classes=47, seed=7, cache_dir="checkpoints/vision")
    m3 = create_vit_small_model(num_classes=47, seed=8, cache_dir="checkpoints/vision")

    mods = dict(m1.named_modules())
    for name in target_names:
        mod = mods[name]
        assert isinstance(mod, nn.Linear)
        if name.endswith("attn.qkv"):
            assert tuple(mod.weight.shape) == (1152, 384)
        elif name.endswith("mlp.fc1"):
            assert tuple(mod.weight.shape) == (1536, 384)
        elif name.endswith("mlp.fc2"):
            assert tuple(mod.weight.shape) == (384, 1536)
        else:
            raise AssertionError(f"Unexpected target layer name: {name}")

    assert torch.equal(m1.head.weight, m2.head.weight)
    assert torch.equal(m1.head.bias, m2.head.bias)
    assert not torch.equal(m1.head.weight, m3.head.weight)


@pytest.mark.parametrize("granularity", ["element", "block16"])
@pytest.mark.parametrize("rank", [4, 8])
def test_vit_exact_budget_parity_across_peft_methods(granularity: str, rank: int) -> None:
    target_names = get_vision_target_names()
    base_model = create_vit_small_model(num_classes=10, seed=0, cache_dir="checkpoints/vision")
    ordering_cache = _load_or_update_ordering_cache(
        base_model, target_names, cache_dir="checkpoints/vision", ordering_cache=None
    )

    named_base = dict(base_model.named_modules())
    expected_adapter_k = sum(
        compute_target_k(
            int(named_base[n].out_features),
            int(named_base[n].in_features),
            rank=rank,
            granularity=granularity,
        )
        for n in target_names
    )

    rng = np.random.default_rng(123)
    fisher_dict = {n: rng.random(tuple(named_base[n].weight.shape)) ** 2 for n in target_names}

    adapter_counts: dict[str, int] = {}
    total_counts: dict[str, int] = {}
    for method in PEFT_METHODS:
        m = create_vit_small_model(num_classes=10, seed=0, cache_dir="checkpoints/vision")
        m, summary = inject_adapters(
            m,
            target_names=target_names,
            method=method,
            rank=rank,
            granularity=granularity,
            inertia_force=4.2,
            fisher_dict=fisher_dict,
            ordering_cache=ordering_cache,
            seed=0,
            unfreeze_prefixes=("head.",),
        )
        adapter_counts[method] = int(summary["adapter_params"])
        total_counts[method] = int(summary["total_trainable_params"])

        assert adapter_counts[method] == expected_adapter_k
        assert adapter_float_count(m) == expected_adapter_k
        assert trainable_float_count(m) == total_counts[method]

        post_mods = dict(m.named_modules())
        for tname in target_names:
            mod = post_mods[tname]
            assert isinstance(mod, (LoRALinear, SparseMaskLinear))
            assert not mod.base.weight.requires_grad
        assert m.head.weight.requires_grad
        assert m.head.bias.requires_grad

    assert_exact_budget_parity(adapter_counts)
    assert_exact_budget_parity(total_counts)


@pytest.mark.parametrize("dataset_name", ["dtd", "eurosat"])
def test_run_vision_experiment_smoke_all_methods(dataset_name: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    peft_adapter_counts: dict[str, int] = {}
    peft_total_counts: dict[str, int] = {}

    for method in ALL_METHODS:
        res = run_vision_experiment(
            dataset_name=dataset_name,
            method=method,
            rank=8,
            granularity="element",
            inertia_force=4.2,
            lr=1e-3 if method != "full_ft" else 1e-4,
            seed=0,
            split="test",
            cache_dir="checkpoints/vision",
            epochs=2,
            batch_size=32,
            device=device,
        )
        assert res.domain == "vision"
        assert res.task == dataset_name
        assert res.method == method
        assert res.primary_metric_name == "top1_accuracy"
        assert 0.0 <= res.primary_metric <= 1.0
        assert res.mean_erank > 0.0
        assert len(res.extra["per_layer_erank"]) == 36
        assert len(res.extra["mean_singular_spectrum_top16"]) == 16

        if method != "full_ft":
            peft_adapter_counts[method] = res.adapter_params
            peft_total_counts[method] = res.total_trainable_params
        else:
            assert res.total_trainable_params > max(peft_total_counts.values())

    assert_exact_budget_parity(peft_adapter_counts)
    assert_exact_budget_parity(peft_total_counts)


def test_run_vision_experiment_val_split() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = run_vision_experiment(
        dataset_name="eurosat",
        method="fractal_ip",
        rank=4,
        granularity="block16",
        inertia_force=4.2,
        lr=1e-3,
        seed=1,
        split="val",
        cache_dir="checkpoints/vision",
        epochs=2,
        batch_size=32,
        device=device,
    )
    assert res.split == "val"
    assert res.extra["eval_size"] == 100
    assert 0.0 <= res.primary_metric <= 1.0
