"""Independent scientific audit tests for Fractal-PEFT (Stage 3)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from fractal_peft import (
    DEFAULT_FIELD_BIAS,
    LoRALinear,
    OrderedAxisCache,
    SparseMaskLinear,
    adapter_float_count,
    assert_exact_budget_parity,
    build_mask_for_layer,
    compute_empirical_fisher,
    compute_target_k,
    inject_adapters,
    spanning_metrics,
    trainable_float_count,
)
from fractal_peft.ordering import apply_ordering
from fractal_peft.tasks import LR_GRID_FULL, LR_GRID_PEFT
from fractal_peft.tasks import symbolic as symbolic_mod
from fractal_peft.tasks import vision as vision_mod
from fractal_peft.tasks import walker as walker_mod

PEFT_METHODS: tuple[str, ...] = (
    "lora",
    "random_sparse",
    "fisher_topk",
    "fractal_ip",
    "fractal_ip_permuted",
    "fisher_ip",
)


def _adamw_param_float_count(model: nn.Module, lr: float = 1e-3) -> int:
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    return sum(int(p.numel()) for g in opt.param_groups for p in g["params"])


# ---------------------------------------------------------------------------
# 1. Bit-Exact Parameter-Count Parity (K), Gradient Flow & Zero-Init
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _walker_parity_assets() -> tuple[nn.Module, list[str], dict[str, np.ndarray], OrderedAxisCache]:
    base = walker_mod.WalkerPolicyDynamicsNet()
    targets = list(walker_mod.TARGET_LAYER_NAMES)
    named = dict(base.named_modules())
    fisher = {n: np.ones(tuple(named[n].weight.shape), dtype=np.float64) for n in targets}
    ocache = OrderedAxisCache()
    return base, targets, fisher, ocache


@pytest.fixture(scope="module")
def _symbolic_parity_assets() -> tuple[
    nn.Module, list[str], dict[str, np.ndarray], OrderedAxisCache
]:
    base = symbolic_mod.CausalSymbolicTransformer()
    targets = base.target_layer_names()
    named = dict(base.named_modules())
    fisher = {n: np.ones(tuple(named[n].weight.shape), dtype=np.float64) for n in targets}
    ocache = OrderedAxisCache()
    return base, targets, fisher, ocache


@pytest.fixture(scope="module")
def _vision_parity_assets() -> tuple[nn.Module, list[str], dict[str, np.ndarray], OrderedAxisCache]:
    base = vision_mod.create_vit_small_model(num_classes=10, seed=0, cache_dir="checkpoints/vision")
    targets = vision_mod.get_vision_target_names()
    ocache = vision_mod._load_or_update_ordering_cache(
        base, targets, cache_dir="checkpoints/vision", ordering_cache=None
    )
    named = dict(base.named_modules())
    fisher = {n: np.ones(tuple(named[n].weight.shape), dtype=np.float64) for n in targets}
    return base, targets, fisher, ocache


@pytest.mark.parametrize("granularity", ["element", "block16"])
@pytest.mark.parametrize("rank", [1, 2, 4, 8])
def test_audit_walker_exact_k_parity_all_ranks(
    granularity: str,
    rank: int,
    _walker_parity_assets: tuple[nn.Module, list[str], dict[str, np.ndarray], OrderedAxisCache],
) -> None:
    """WalkerPolicyDynamicsNet must have exact parity across all 6 PEFT methods & AdamW."""
    base, targets, fisher, ocache = _walker_parity_assets

    adapter_counts: dict[str, int] = {}
    trainable_counts: dict[str, int] = {}
    adamw_counts: dict[str, int] = {}

    for method in PEFT_METHODS:
        m = copy.deepcopy(base)
        m, summary = inject_adapters(
            m,
            target_names=targets,
            method=method,
            rank=rank,
            granularity=granularity,
            inertia_force=4.2,
            fisher_dict=fisher,
            ordering_cache=ocache,
            seed=0,
            unfreeze_prefixes=walker_mod.UNFREEZE_PREFIXES,
        )
        adapter_counts[method] = adapter_float_count(m)
        trainable_counts[method] = trainable_float_count(m)
        adamw_counts[method] = _adamw_param_float_count(m)
        assert int(summary["adapter_params"]) == adapter_counts[method]
        assert int(summary["total_trainable_params"]) == trainable_counts[method]

    assert_exact_budget_parity(adapter_counts)
    assert_exact_budget_parity(trainable_counts)
    assert_exact_budget_parity(adamw_counts)


@pytest.mark.parametrize("granularity", ["element", "block16"])
@pytest.mark.parametrize("rank", [1, 2, 4, 8])
def test_audit_symbolic_exact_k_parity_all_ranks(
    granularity: str,
    rank: int,
    _symbolic_parity_assets: tuple[nn.Module, list[str], dict[str, np.ndarray], OrderedAxisCache],
) -> None:
    """CausalSymbolicTransformer must have exact parity across all 6 PEFT methods & AdamW."""
    base, targets, fisher, ocache = _symbolic_parity_assets

    adapter_counts: dict[str, int] = {}
    trainable_counts: dict[str, int] = {}
    adamw_counts: dict[str, int] = {}

    for method in PEFT_METHODS:
        m = copy.deepcopy(base)
        m, summary = inject_adapters(
            m,
            target_names=targets,
            method=method,
            rank=rank,
            granularity=granularity,
            inertia_force=4.2,
            fisher_dict=fisher,
            ordering_cache=ocache,
            seed=0,
            unfreeze_prefixes=(),
        )
        adapter_counts[method] = adapter_float_count(m)
        trainable_counts[method] = trainable_float_count(m)
        adamw_counts[method] = _adamw_param_float_count(m)
        assert int(summary["adapter_params"]) == adapter_counts[method]
        assert adapter_counts[method] == trainable_counts[method]

    assert_exact_budget_parity(adapter_counts)
    assert_exact_budget_parity(trainable_counts)
    assert_exact_budget_parity(adamw_counts)


@pytest.mark.parametrize(
    ("granularity", "rank"),
    [
        ("element", 1),
        ("element", 2),
        ("element", 4),
        ("element", 8),
        ("block16", 2),
        ("block16", 4),
        ("block16", 8),
    ],
)
def test_audit_vision_exact_k_parity_valid_ranks(
    granularity: str,
    rank: int,
    _vision_parity_assets: tuple[nn.Module, list[str], dict[str, np.ndarray], OrderedAxisCache],
) -> None:
    """ViT-Small/16 must have exact parity across all 6 PEFT methods (element r=1..8, block16 r=2,4,8)."""
    base, targets, fisher, ocache = _vision_parity_assets

    adapter_counts: dict[str, int] = {}
    trainable_counts: dict[str, int] = {}
    adamw_counts: dict[str, int] = {}

    for method in PEFT_METHODS:
        m = copy.deepcopy(base)
        m, summary = inject_adapters(
            m,
            target_names=targets,
            method=method,
            rank=rank,
            granularity=granularity,
            inertia_force=4.2,
            fisher_dict=fisher,
            ordering_cache=ocache,
            seed=0,
            unfreeze_prefixes=("head.",),
        )
        adapter_counts[method] = adapter_float_count(m)
        trainable_counts[method] = trainable_float_count(m)
        adamw_counts[method] = _adamw_param_float_count(m)
        assert int(summary["adapter_params"]) == adapter_counts[method]

    assert_exact_budget_parity(adapter_counts)
    assert_exact_budget_parity(trainable_counts)
    assert_exact_budget_parity(adamw_counts)


def test_audit_vision_block16_r1_lora_vs_sparse_rounding_discrepancy(
    _vision_parity_assets: tuple[nn.Module, list[str], dict[str, np.ndarray], OrderedAxisCache],
) -> None:
    """Reject ViT-Small/16 block16 r=1 LoRA mismatch (1920/256=7.5 -> 2048 vs LoRA 1920)."""
    base, targets, fisher, ocache = _vision_parity_assets

    counts: dict[str, int] = {}
    for method in PEFT_METHODS:
        m = copy.deepcopy(base)
        if method == "lora":
            with pytest.raises(ValueError, match="cannot match"):
                inject_adapters(
                    m,
                    target_names=targets,
                    method=method,
                    rank=1,
                    granularity="block16",
                    inertia_force=4.2,
                    fisher_dict=fisher,
                    ordering_cache=ocache,
                    seed=0,
                    unfreeze_prefixes=("head.",),
                )
            continue
        m, _ = inject_adapters(
            m,
            target_names=targets,
            method=method,
            rank=1,
            granularity="block16",
            inertia_force=4.2,
            fisher_dict=fisher,
            ordering_cache=ocache,
            seed=0,
            unfreeze_prefixes=("head.",),
        )
        counts[method] = adapter_float_count(m)

    # All 5 sparse methods match exact block16 rounded target_k = 67584
    assert_exact_budget_parity(counts)
    assert counts["fractal_ip"] == 67584


def test_audit_sparse_gradient_correctness_zero_init_and_frozen_base() -> None:
    """Verify SparseMaskLinear gradients match dense masked gradients and base weights stay invariant."""
    torch.manual_seed(123)
    d_out, d_in = 64, 48
    base_sparse = nn.Linear(d_in, d_out, bias=True)
    base_dense = copy.deepcopy(base_sparse)
    base_w_orig = base_sparse.weight.detach().clone()
    base_b_orig = base_sparse.bias.detach().clone()

    target_k = compute_target_k(d_out, d_in, rank=4, granularity="element")
    mask_np, _ = build_mask_for_layer(
        base_sparse.weight.detach().numpy(),
        method="fractal_ip",
        target_k=target_k,
        granularity="element",
        inertia_force=4.2,
        seed=5,
    )
    flat_idx = np.flatnonzero(mask_np)
    adapter = SparseMaskLinear(base_sparse, flat_indices=flat_idx)
    lora = LoRALinear(copy.deepcopy(base_sparse), rank=4)

    # Zero-init delta_weight at step 0 for both adapters
    assert torch.equal(adapter.delta_weight(), torch.zeros(d_out, d_in))
    assert torch.equal(lora.delta_weight(), torch.zeros(d_out, d_in))

    # Compare SparseMaskLinear gradient against explicit dense W_base + M * U_dense
    x = torch.randn(7, d_in)
    target = torch.randn(7, d_out)

    y_sparse = adapter(x)
    loss_sparse = ((y_sparse - target) ** 2).mean()
    loss_sparse.backward()

    mask_t = torch.from_numpy(mask_np).to(dtype=torch.float32)
    u_dense = nn.Parameter(torch.zeros((d_out, d_in), dtype=torch.float32))
    w_eff_ref = base_dense.weight.detach() + mask_t * u_dense
    y_ref = torch.nn.functional.linear(x, w_eff_ref, base_dense.bias.detach())
    loss_ref = ((y_ref - target) ** 2).mean()
    loss_ref.backward()

    assert adapter.base.weight.grad is None
    assert adapter.base.bias.grad is None
    assert adapter.delta_values.grad is not None
    expected_grad = u_dense.grad.reshape(-1)[torch.from_numpy(flat_idx)]
    assert torch.allclose(adapter.delta_values.grad, expected_grad, atol=1e-6, rtol=1e-5)

    # Verify frozen base weights & bias remain bit-identical across optimizer steps
    opt = torch.optim.AdamW([adapter.delta_values], lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        loss = ((adapter(x) - target) ** 2).mean()
        loss.backward()
        opt.step()

    assert torch.equal(adapter.base.weight, base_w_orig)
    assert torch.equal(adapter.base.bias, base_b_orig)
    assert not torch.equal(adapter.delta_weight(), torch.zeros(d_out, d_in))


# ---------------------------------------------------------------------------
# 2. Zero Train / Val / Test Leakage
# ---------------------------------------------------------------------------


def test_audit_walker_zero_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pairwise disjoint Walker seed partitions, cached arrays, and val-split isolation."""
    partitions = {
        "clean_pretrain": walker_mod.CLEAN_PRETRAIN_SEEDS,
        "clean_test": walker_mod.CLEAN_TEST_SEEDS,
        "pert_train": walker_mod.PERT_TRAIN_SEEDS,
        "pert_val": walker_mod.PERT_VAL_SEEDS,
        "pert_test": walker_mod.PERT_TEST_SEEDS,
        "clean_eval": walker_mod.CLEAN_EVAL_SEEDS,
        "pert_val_eval": walker_mod.PERT_VAL_EVAL_SEEDS,
        "pert_test_eval": walker_mod.PERT_TEST_EVAL_SEEDS,
    }
    all_seeds: list[int] = []
    for vals in partitions.values():
        assert len(vals) == len(set(vals))
        all_seeds.extend(vals)
    assert len(all_seeds) == len(set(all_seeds))

    manifest_path = Path("checkpoints/walker/manifest.json")
    datasets_path = Path("checkpoints/walker/datasets.npz")
    assert manifest_path.exists() and datasets_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, expected in partitions.items():
        assert tuple(manifest["seed_partitions"][key]) == expected

    data = np.load(datasets_path)
    split_row_hashes: dict[str, set[bytes]] = {}
    for split_prefix in ("train", "val", "test", "clean_test"):
        joined = np.concatenate(
            [
                data[f"{split_prefix}_obs"],
                data[f"{split_prefix}_act"],
                data[f"{split_prefix}_next_obs"],
            ],
            axis=1,
        )
        split_row_hashes[split_prefix] = {row.tobytes() for row in joined}
    names = list(split_row_hashes.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert split_row_hashes[names[i]].isdisjoint(split_row_hashes[names[j]]), (
                f"Identical transitions found between {names[i]} and {names[j]}"
            )

    # Spy on val split execution to prove test_obs and PERT_TEST_EVAL_SEEDS are never touched
    seen_rollout_seeds: list[tuple[int, ...]] = []
    seen_dyn_arrays: list[np.ndarray] = []

    def _spy_rollouts(
        model: Any, make_env_fn: Any, seeds: tuple[int, ...], device: Any
    ) -> dict[str, float]:
        seen_rollout_seeds.append(tuple(seeds))
        return {"mean_return": 1.0, "std_return": 0.0, "mean_length": 1.0, "std_length": 0.0}

    def _spy_dyn(
        model: Any, obs: np.ndarray, act: np.ndarray, nxt: np.ndarray, device: Any
    ) -> float:
        seen_dyn_arrays.append(obs)
        return 0.0

    monkeypatch.setattr(walker_mod, "_evaluate_policy_rollouts", _spy_rollouts)
    monkeypatch.setattr(walker_mod, "_evaluate_dynamics_mse", _spy_dyn)

    walker_mod.run_walker_experiment(
        method="fisher_ip",
        rank=4,
        granularity="element",
        epochs=1,
        seed=0,
        split="val",
        device="cpu",
    )
    assert seen_rollout_seeds == [walker_mod.PERT_VAL_EVAL_SEEDS]
    assert len(seen_dyn_arrays) == 1
    assert np.array_equal(seen_dyn_arrays[0], data["val_obs"])


@pytest.mark.parametrize("dataset_name", ["dtd", "eurosat"])
def test_audit_vision_zero_leakage(dataset_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify disjoint sample IDs, zero duplicate tensors across splits, and val/Fisher isolation."""
    payload = vision_mod.load_vision_dataset(
        dataset_name, cache_dir="checkpoints/vision", data_root="data"
    )
    s_tr = set(payload["train_ids"])
    s_va = set(payload["val_ids"])
    s_te = set(payload["test_ids"])
    assert len(s_tr) == len(payload["train_ids"])
    assert len(s_va) == len(payload["val_ids"])
    assert len(s_te) == len(payload["test_ids"])
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)

    # Also verify raw image tensors have zero train-set duplicates across val/test
    def _tensor_hashes(t: torch.Tensor) -> set[str]:
        return {hashlib.blake2b(row.numpy().tobytes(), digest_size=16).hexdigest() for row in t}

    h_tr = _tensor_hashes(payload["train_x"])
    h_va = _tensor_hashes(payload["val_x"])
    h_te = _tensor_hashes(payload["test_x"])
    assert h_tr.isdisjoint(h_va)
    assert h_tr.isdisjoint(h_te)
    if dataset_name == "eurosat":
        assert h_va.isdisjoint(h_te)
    else:
        # DTD upstream official dataset contains 1 byte-identical image across official val & test
        # (dotted_0173.jpg in val == dotted_0206.jpg in test); train remains 100% disjoint.
        assert len(h_va & h_te) <= 1

    # Poison test_x with NaNs on a shallow copy; val run and Fisher must be completely unaffected
    poisoned = dict(payload)
    poisoned["test_x"] = torch.full_like(payload["test_x"], float("nan"))
    monkeypatch.setattr(vision_mod, "load_vision_dataset", lambda *a, **kw: poisoned)

    res = vision_mod.run_vision_experiment(
        dataset_name=dataset_name,
        method="fisher_ip",
        rank=4,
        granularity="element",
        epochs=1,
        batch_size=32,
        seed=0,
        split="val",
        cache_dir="checkpoints/vision",
        device="cpu",
    )
    assert res.split == "val"
    assert res.extra["eval_size"] == int(payload["val_x"].shape[0])
    assert np.isfinite(res.primary_metric)


def test_audit_vision_fisher_class_coverage_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _compute_vision_fisher samples broadly across classes rather than class-sorted prefix."""
    model = vision_mod.create_vit_small_model(num_classes=47, seed=0)
    target_names = vision_mod.get_vision_target_names()[:2]
    for ds, min_classes in (("dtd", 30), ("eurosat", 9)):
        payload = vision_mod.load_vision_dataset(
            ds, cache_dir="checkpoints/vision", data_root="data"
        )
        seen_labels: list[torch.Tensor] = []

        def _spy_fisher(
            model, target_names, batches, loss_fn, device, num_batches=2, _out=seen_labels
        ):
            for _, yb in batches:
                _out.append(yb.detach().cpu())
            return {n: np.ones((1, 1), dtype=np.float64) for n in target_names}

        monkeypatch.setattr(vision_mod, "compute_empirical_fisher", _spy_fisher)
        vision_mod._compute_vision_fisher(
            model=model,
            target_names=target_names,
            train_x=payload["train_x"],
            train_y=payload["train_y"],
            batch_size=32,
            device=torch.device("cpu"),
            num_batches=2,
            seed=0,
        )
        unique_classes = torch.unique(torch.cat(seen_labels)).numel()
        assert unique_classes >= min_classes, (
            f"{ds} Fisher only covered {unique_classes} < {min_classes} classes"
        )


def test_audit_symbolic_zero_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify symbolic splits are disjoint, ft_train is 512 OP_0-only examples, and val avoids test splits."""
    splits = symbolic_mod.build_symbolic_splits(partition_seed=symbolic_mod.PARTITION_SEED)
    symbolic_mod.verify_splits_disjoint(splits)

    ft_tokens = symbolic_mod.make_sequences(splits.ft_train, (0,), shifted_op0=True)
    assert ft_tokens.shape == (512, 7)
    assert torch.all(ft_tokens[:, 0] == symbolic_mod.OP_TOKENS[0])
    for sib_op in symbolic_mod.OP_TOKENS[1:]:
        assert not torch.any(ft_tokens[:, 0] == sib_op)

    # Spy on make_sequences during split="val" to verify test_new and test_sibling are never built
    seen_triples: list[np.ndarray] = []
    orig_make_seq = symbolic_mod.make_sequences

    def _spy_make_seq(
        triples: np.ndarray, op_indices: Any, shifted_op0: bool = False
    ) -> torch.Tensor:
        seen_triples.append(triples)
        return orig_make_seq(triples, op_indices, shifted_op0=shifted_op0)

    monkeypatch.setattr(symbolic_mod, "make_sequences", _spy_make_seq)
    symbolic_mod.run_symbolic_experiment(
        method="fisher_ip",
        rank=4,
        granularity="element",
        epochs=1,
        seed=0,
        split="val",
        cache_dir="checkpoints/symbolic",
        device="cpu",
    )
    assert len(seen_triples) == 3  # ft_train, ft_val, pretrain_val
    for arr in seen_triples:
        assert not np.array_equal(arr, splits.test_new)
        assert not np.array_equal(arr, splits.test_sibling)


def test_audit_fisher_restores_state_and_weights() -> None:
    """compute_empirical_fisher must preserve weights, training mode, requires_grad, and zero grads."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16))
    model[0].weight.requires_grad_(False)
    model[2].bias.requires_grad_(False)
    model.train()

    w0_before = model[0].weight.detach().clone()
    w2_before = model[2].weight.detach().clone()

    batches = [torch.randn(8, 32), torch.randn(8, 32)]
    fisher = compute_empirical_fisher(
        model=model,
        target_names=["0", "2"],
        batches=batches,
        loss_fn=lambda m, b: (m(b) ** 2).sum(),
        device="cpu",
        num_batches=2,
    )
    assert set(fisher.keys()) == {"0", "2"}
    assert model.training is True
    assert model[0].weight.requires_grad is False
    assert model[0].bias.requires_grad is True
    assert model[2].weight.requires_grad is True
    assert model[2].bias.requires_grad is False
    for p in model.parameters():
        assert p.grad is None
    assert torch.equal(model[0].weight, w0_before)
    assert torch.equal(model[2].weight, w2_before)


# ---------------------------------------------------------------------------
# 3. Ordered vs. Permuted Ablation Integrity (H3) & Cache Digest Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("granularity", ["element", "block16"])
def test_audit_ordered_vs_permuted_ablation_integrity(granularity: str) -> None:
    """Ordered and Permuted must share exact mask_ord & degree multisets while permutation breaks Fiedler locality."""
    rng = np.random.default_rng(77)
    # Use a 384x128 correlated matrix (block16 tile grid 24x8, rank=8 -> k_tiles=16 > min_dim=8)
    d_out, d_in = 384, 128
    block_vecs = rng.normal(size=(4, 16))
    rows_clean = np.repeat(block_vecs, d_out // 4, axis=0) + 0.05 * rng.normal(size=(d_out, 16))
    cols_clean = rng.normal(size=(16, 4))
    w = rows_clean @ np.repeat(cols_clean, d_in // 4, axis=1) + 0.02 * rng.normal(
        size=(d_out, d_in)
    )
    w = w[np.ix_(rng.permutation(d_out), rng.permutation(d_in))]

    target_k = compute_target_k(d_out, d_in, rank=8, granularity=granularity)
    ocache = OrderedAxisCache()
    pi_r, pi_c = ocache.get("layer", w)

    mask_ord_native, info_ord = build_mask_for_layer(
        w,
        method="fractal_ip",
        target_k=target_k,
        granularity=granularity,
        inertia_force=4.2,
        field_bias=DEFAULT_FIELD_BIAS,
        ordering=(pi_r, pi_c),
        seed=19,
    )
    mask_perm_native, info_perm = build_mask_for_layer(
        w,
        method="fractal_ip_permuted",
        target_k=target_k,
        granularity=granularity,
        inertia_force=4.2,
        field_bias=DEFAULT_FIELD_BIAS,
        ordering=(pi_r, pi_c),
        seed=19,
    )

    assert info_ord["target_k"] == info_perm["target_k"] == target_k
    assert info_ord["actual_k"] == info_perm["actual_k"] == target_k
    assert info_ord["df_intrinsic"] == pytest.approx(info_perm["df_intrinsic"])
    assert info_ord["df_mask"] == pytest.approx(info_perm["df_mask"])

    assert np.array_equal(
        np.sort(mask_ord_native.sum(axis=1)), np.sort(mask_perm_native.sum(axis=1))
    )
    assert np.array_equal(
        np.sort(mask_ord_native.sum(axis=0)), np.sort(mask_perm_native.sum(axis=0))
    )

    # In Fiedler-ordered space, fractal_ip preserves spanning cluster whereas fractal_ip_permuted fragments it
    ord_in_fiedler = apply_ordering(mask_ord_native, pi_r, pi_c)
    perm_in_fiedler = apply_ordering(mask_perm_native, pi_r, pi_c)
    span_ord = spanning_metrics(ord_in_fiedler)
    span_perm = spanning_metrics(perm_in_fiedler)

    assert span_ord["spans_any"] is True
    assert span_perm["num_components"] > span_ord["num_components"] * 5


def test_audit_block16_square_layer_subspanning_geometry() -> None:
    """Verify exact block16 mathematical threshold: 256x256 at r=4 gives 8 tiles < 16 grid rows."""
    w = np.random.default_rng(0).normal(size=(256, 256))
    tk_r4 = compute_target_k(256, 256, rank=4, granularity="block16")
    assert tk_r4 == 2048  # 8 tiles on a 16x16 tile grid
    _, info_r4 = build_mask_for_layer(
        w, method="fractal_ip", target_k=tk_r4, granularity="block16", inertia_force=4.2, seed=0
    )
    assert info_r4["actual_k"] == 2048
    assert info_r4["spanned"] is False
    assert info_r4["regime"] == "subspanning"


def test_audit_ordering_cache_keyed_by_weight_digest() -> None:
    """OrderedAxisCache must never serve a stale permutation if weight changes even slightly."""
    w1 = np.random.default_rng(1).normal(size=(64, 64)).astype(np.float32)
    w2 = w1.copy()
    w2[0, 0] += 1e-4

    cache = OrderedAxisCache()
    p1 = cache.get("blk.0", w1)
    p1_again = cache.get("blk.0", w1.copy())
    assert np.array_equal(p1[0], p1_again[0]) and np.array_equal(p1[1], p1_again[1])

    key1 = ("blk.0", *OrderedAxisCache._tensor_digest(w1))
    key2 = ("blk.0", *OrderedAxisCache._tensor_digest(w2))
    assert key1 != key2
    cache.get("blk.0", w2)
    assert len(cache._cache) == 2


# ---------------------------------------------------------------------------
# 4. Fair Learning-Rate, Optimizer & RNG Isolation Protocol
# ---------------------------------------------------------------------------


def test_audit_lr_grids_defined() -> None:
    """Verify standard validation LR calibration grids are exported and ordered."""
    assert LR_GRID_PEFT == (3e-4, 1e-3, 3e-3, 1e-2)
    assert LR_GRID_FULL == (3e-5, 1e-4, 3e-4, 1e-3)


def test_audit_vision_rng_isolation_head_and_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vision head init, batch shuffle order, and LR must be identical across LoRA vs Fractal-IP."""
    recorded: dict[str, dict[str, Any]] = {}
    orig_adamw = torch.optim.AdamW
    orig_ce = vision_mod.F.cross_entropy
    orig_inject = vision_mod.inject_adapters

    def _run_one(method: str) -> dict[str, Any]:
        head_weights: list[torch.Tensor] = []
        batch_hashes: list[str] = []
        lrs: list[float] = []

        def _spy_ce(
            logits: torch.Tensor, target: torch.Tensor, *args: Any, **kwargs: Any
        ) -> torch.Tensor:
            batch_hashes.append(
                hashlib.blake2b(target.cpu().numpy().tobytes(), digest_size=8).hexdigest()
            )
            return orig_ce(logits, target, *args, **kwargs)

        def _spy_adamw(params: Any, lr: float = 1e-3, **kwargs: Any) -> torch.optim.AdamW:
            lrs.append(float(lr))
            return orig_adamw(params, lr=lr, **kwargs)

        def _spy_inject(
            model: nn.Module, *args: Any, **kwargs: Any
        ) -> tuple[nn.Module, dict[str, Any]]:
            head_weights.append(model.head.weight.detach().cpu().clone())
            return orig_inject(model, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(vision_mod.F, "cross_entropy", _spy_ce)
            mp.setattr(vision_mod.torch.optim, "AdamW", _spy_adamw)
            mp.setattr(vision_mod, "inject_adapters", _spy_inject)

            vision_mod.run_vision_experiment(
                dataset_name="eurosat",
                method=method,
                rank=4,
                granularity="element",
                lr=3e-3,
                seed=7,
                split="val",
                cache_dir="checkpoints/vision",
                epochs=2,
                batch_size=32,
                device="cpu",
            )
        return {"head": head_weights[0], "batches": batch_hashes, "lr": lrs}

    for method in ("lora", "fractal_ip"):
        recorded[method] = _run_one(method)

    assert torch.equal(recorded["lora"]["head"], recorded["fractal_ip"]["head"])
    assert recorded["lora"]["batches"] == recorded["fractal_ip"]["batches"]
    assert recorded["lora"]["lr"] == [3e-3]
    assert recorded["fractal_ip"]["lr"] == [3e-3]


def test_audit_symbolic_and_walker_batch_order_and_lr_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Walker and Symbolic batch order and LR must be identical across LoRA vs Fractal-IP."""
    orig_sym_loss = symbolic_mod._symbolic_loss_fn
    orig_walk_loss = walker_mod._joint_loss

    def _run_sym(method: str) -> list[str]:
        hashes: list[str] = []

        def _spy_sym_loss(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
            hashes.append(hashlib.blake2b(batch.cpu().numpy().tobytes(), digest_size=8).hexdigest())
            return orig_sym_loss(model, batch)

        with monkeypatch.context() as mp:
            mp.setattr(symbolic_mod, "_symbolic_loss_fn", _spy_sym_loss)
            res = symbolic_mod.run_symbolic_experiment(
                method=method,
                rank=4,
                granularity="element",
                lr=3e-3,
                seed=5,
                split="val",
                cache_dir="checkpoints/symbolic",
                epochs=2,
                batch_size=64,
                device="cpu",
            )
            assert res.lr == 3e-3
        return hashes

    assert _run_sym("lora") == _run_sym("fractal_ip")

    monkeypatch.setattr(
        walker_mod,
        "_evaluate_policy_rollouts",
        lambda *a, **kw: {
            "mean_return": 0.0,
            "std_return": 0.0,
            "mean_length": 0.0,
            "std_length": 0.0,
        },
    )
    monkeypatch.setattr(walker_mod, "_evaluate_dynamics_mse", lambda *a, **kw: 0.0)

    def _run_walk(method: str) -> list[str]:
        hashes: list[str] = []

        def _spy_walk_loss(model: Any, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
            hashes.append(
                hashlib.blake2b(batch[0].cpu().numpy().tobytes(), digest_size=8).hexdigest()
            )
            return orig_walk_loss(model, batch)

        with monkeypatch.context() as mp:
            mp.setattr(walker_mod, "_joint_loss", _spy_walk_loss)
            res = walker_mod.run_walker_experiment(
                method=method,
                rank=4,
                granularity="element",
                lr=3e-3,
                seed=5,
                split="val",
                cache_dir="checkpoints/walker",
                epochs=2,
                device="cpu",
            )
            assert res.lr == 3e-3
        return hashes

    assert _run_walk("lora") == _run_walk("fractal_ip")


# ---------------------------------------------------------------------------
# 5. Attribution & Code Hygiene
# ---------------------------------------------------------------------------


def test_audit_turkish_attribution_spelling() -> None:
    """Verify Öncü Kayalar and Ayşe Erzan are spelled accurately everywhere without ASCII corruption."""
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "README.md",
        root / "RESULTS.md",
        root / "DESIGN.md",
        root / "pyproject.toml",
        root / "paper" / "MANUSCRIPT.md",
        root / "paper" / "main.tex",
        *(root / "src" / "fractal_peft").rglob("*.py"),
    ]
    combined = "\n".join(p.read_text(encoding="utf-8") for p in targets)
    assert "Öncü Kayalar" in combined
    assert "Ayşe Erzan" in combined
    assert "Oncu Kayalar" not in combined
    assert "Ayse Erzan" not in combined
