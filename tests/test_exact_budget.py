"""Unit tests verifying bit-exact parameter-budget parity K across all PEFT methods."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn

from fractal_peft import (
    LoRALinear,
    OrderedAxisCache,
    SparseMaskLinear,
    adapter_float_count,
    assert_exact_budget_parity,
    compute_target_k,
    inject_adapters,
    trainable_float_count,
)

PEFT_METHODS = (
    "lora",
    "random_sparse",
    "fisher_topk",
    "fractal_ip",
    "fractal_ip_permuted",
    "fisher_ip",
)

DOMAIN_LAYER_SHAPES = (
    (256, 256),
    (384, 384),
    (1152, 384),
    (1536, 384),
    (384, 1536),
    (768, 256),
    (1024, 256),
    (256, 1024),
)


class TinyMultiLayerNet(nn.Module):
    """Test network mimicking all target layer geometries."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(256, 256),
                nn.Linear(384, 384),
                nn.Linear(384, 1152),
                nn.Linear(384, 1536),
                nn.Linear(1536, 384),
                nn.Linear(256, 768),
                nn.Linear(256, 1024),
                nn.Linear(1024, 256),
            ]
        )
        self.head = nn.Linear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


@pytest.mark.parametrize("shape", DOMAIN_LAYER_SHAPES)
@pytest.mark.parametrize("rank", [1, 2, 4, 8])
@pytest.mark.parametrize("granularity", ["element", "block16"])
def test_layer_exact_budget_parity(shape: tuple[int, int], rank: int, granularity: str) -> None:
    d_out, d_in = shape
    expected_k = compute_target_k(d_out, d_in, rank=rank, granularity=granularity)
    if granularity == "block16" and rank in (4, 8):
        assert expected_k == rank * (d_out + d_in)

    rng = np.random.default_rng(42)
    base_layer = nn.Linear(d_in, d_out, bias=True)
    fisher = rng.random((d_out, d_in)) ** 2
    cache = OrderedAxisCache()

    counts: dict[str, int] = {}
    for method in PEFT_METHODS:
        layer_copy = copy.deepcopy(base_layer)
        model = nn.Sequential(layer_copy)
        if method == "lora" and expected_k % (d_out + d_in) != 0:
            with pytest.raises(ValueError, match="cannot match"):
                inject_adapters(
                    model,
                    target_names=["0"],
                    method=method,
                    rank=rank,
                    granularity=granularity,
                    inertia_force=4.2,
                    fisher_dict={"0": fisher},
                    ordering_cache=cache,
                    seed=7,
                )
            continue
        _, summary = inject_adapters(
            model,
            target_names=["0"],
            method=method,
            rank=rank,
            granularity=granularity,
            inertia_force=4.2,
            fisher_dict={"0": fisher},
            ordering_cache=cache,
            seed=7,
        )
        counts[method] = summary["adapter_params"]
        if granularity == "element" or (rank * (d_out + d_in)) % 256 == 0:
            assert counts[method] == expected_k

    # All sparse methods must ALWAYS match expected_k to the exact integer
    sparse_counts = {m: counts[m] for m in PEFT_METHODS if m != "lora"}
    assert_exact_budget_parity(sparse_counts)
    assert all(v == expected_k for v in sparse_counts.values())

    # At r=4, 8 on all domain shapes, LoRA ALSO matches block16 & element to the exact integer
    if "lora" in counts:
        assert_exact_budget_parity(counts)


@pytest.mark.parametrize("rank", [4, 8])
@pytest.mark.parametrize("granularity", ["element", "block16"])
def test_multilayer_injection_parity_and_gradients(rank: int, granularity: str) -> None:
    torch.manual_seed(0)
    base_model = TinyMultiLayerNet()
    target_names = [f"layers.{i}" for i in range(len(base_model.layers))]
    rng = np.random.default_rng(123)
    fisher_dict = {
        name: rng.random(tuple(dict(base_model.named_modules())[name].weight.shape)) ** 2
        for name in target_names
    }
    cache = OrderedAxisCache()

    counts: dict[str, int] = {}
    total_counts: dict[str, int] = {}
    for method in PEFT_METHODS:
        m = copy.deepcopy(base_model)
        m, _ = inject_adapters(
            m,
            target_names=target_names,
            method=method,
            rank=rank,
            granularity=granularity,
            inertia_force=4.2,
            fisher_dict=fisher_dict,
            ordering_cache=cache,
            seed=11,
            unfreeze_prefixes=("head.",),
        )
        counts[method] = adapter_float_count(m)
        total_counts[method] = trainable_float_count(m)

        # Verify base weights are strictly frozen and delta_values / LoRA are trainable
        for tname in target_names:
            mod = dict(m.named_modules())[tname]
            assert isinstance(mod, (LoRALinear, SparseMaskLinear))
            assert not mod.base.weight.requires_grad
            if mod.base.bias is not None:
                assert not mod.base.bias.requires_grad

        # Verify zero-init delta_weight starts at exact zero
        for tname in target_names:
            mod = dict(m.named_modules())[tname]
            assert torch.allclose(mod.delta_weight(), torch.zeros_like(mod.delta_weight()))

    assert_exact_budget_parity(counts)
    assert_exact_budget_parity(total_counts)


def test_sparse_mask_linear_gradient_flow() -> None:
    torch.manual_seed(1)
    base = nn.Linear(64, 64, bias=True)
    m = nn.Sequential(base)
    inject_adapters(
        m,
        target_names=["0"],
        method="fractal_ip",
        rank=4,
        granularity="element",
        inertia_force=4.2,
        seed=3,
    )
    adapter = m[0]
    assert isinstance(adapter, SparseMaskLinear)
    x = torch.randn(4, 64)
    y = m(x)
    loss = (y**2).sum()
    loss.backward()

    assert adapter.base.weight.grad is None
    assert adapter.base.bias.grad is None
    assert adapter.delta_values.grad is not None
    assert adapter.delta_values.grad.shape == (compute_target_k(64, 64, 4, "element"),)
    assert torch.any(adapter.delta_values.grad != 0)
