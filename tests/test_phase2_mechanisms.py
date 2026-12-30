"""Unit and scientific-integrity tests for Phase 2 statistical-physics PEFT mechanisms.

Covers:
  - H5: Porous-media Contrastive Fisher Percolation (obstacle avoidance + zero split leakage)
  - H6: Coulomb Bipartite Degree-Repulsive Percolation (degree CV flattening + erank boost)
  - H7: Backbone-locked Thermal Depinning Regrowth (exact-K + spanning + AdamW state preservation)
  - H8: Matched-budget Hybrid LoRA + Contrastive-Fisher-IP (bit-exact K across all shapes)
"""

from __future__ import annotations

import copy
import hashlib

import numpy as np
import pytest
import torch
import torch.nn as nn

from fractal_peft import (
    HybridLoRASparseLinear,
    LoRALinear,
    OrderedAxisCache,
    SparseMaskLinear,
    adapter_float_count,
    assert_exact_budget_parity,
    compute_contrastive_landscape,
    compute_target_k,
    effective_rank,
    generate_exact_k_ip_mask,
    inject_adapters,
    spanning_metrics,
    thermal_depin_adapters,
    trainable_float_count,
)
from fractal_peft.tasks.llm import (
    LLMCalibrationCache,
    build_standard_math_retention_set,
    build_titan31_splits,
    evaluate_retention_metrics,
    evaluate_titan_accuracy,
    load_llm_and_tokenizer,
    load_wikitext_prior_calibration_paragraphs,
    load_wikitext_retention_paragraphs,
    run_llm_peft_experiment,
)


def test_degree_repulsive_percolation_reduces_hub_concentration_and_boosts_erank() -> None:
    rng = np.random.default_rng(2026)
    w = rng.random((256, 256))
    g = rng.standard_normal((256, 256)).astype(np.float32)

    for f_val in (1.0, 4.2, 18.0):
        m_std, _ = generate_exact_k_ip_mask(w, 4096, inertia_force=f_val, degree_repulsion=0.0)
        m_rep, info_rep = generate_exact_k_ip_mask(
            w, 4096, inertia_force=f_val, degree_repulsion=1.8
        )
        assert int(np.count_nonzero(m_rep)) == 4096
        assert bool(info_rep["spanned"])
        assert spanning_metrics(m_rep)["spans_any"]

        col_cv_std = float(m_std.sum(axis=0).std() / m_std.sum(axis=0).mean())
        col_cv_rep = float(m_rep.sum(axis=0).std() / m_rep.sum(axis=0).mean())
        assert col_cv_rep < 0.70 * col_cv_std

        er_std = effective_rank(torch.from_numpy(g * m_std))
        er_rep = effective_rank(torch.from_numpy(g * m_rep))
        assert er_rep > 1.25 * er_std


def test_contrastive_porous_media_fisher_avoids_prior_rocks_and_maintains_spanning() -> None:
    s_prior = np.zeros((128, 128), dtype=np.float64)
    s_prior[:, 40:88] = 100.0  # High-sensitivity prior hub ('rock')

    s_task = np.ones((128, 128), dtype=np.float64)
    s_task[:, 40:88] = 60.0  # Naive Fisher piles into prior rock!
    s_task[:, 12:28] = 25.0  # Clean task-only high-permeability corridor

    # Naive Fisher-IP piles >80% of budget into the prior rock
    from fractal_peft.fisher import rank_normalize_landscape

    naive_land = rank_normalize_landscape(s_task, seed=0)
    m_naive, _ = generate_exact_k_ip_mask(naive_land, 1024, inertia_force=4.2)
    naive_rock_overlap = float(m_naive[:, 40:88].sum()) / 1024.0
    assert naive_rock_overlap > 0.80

    # Contrastive Fisher-IP avoids the rock (<2% overlap) while spanning top-to-bottom
    c_land = compute_contrastive_landscape(s_task, s_prior, obstacle_exponent=2.0, seed=0)
    m_contrast, info_c = generate_exact_k_ip_mask(
        c_land, 1024, inertia_force=4.2, degree_repulsion=1.8
    )
    assert int(np.count_nonzero(m_contrast)) == 1024
    assert bool(info_c["spanned"])
    assert spanning_metrics(m_contrast)["spans_any"]

    contrast_rock_overlap = float(m_contrast[:, 40:88].sum()) / 1024.0
    assert contrast_rock_overlap < 0.02


def test_wikitext_prior_calibration_strictly_disjoint_from_retention_test() -> None:
    prior_p = load_wikitext_prior_calibration_paragraphs(max_paragraphs=16)
    test_p = load_wikitext_retention_paragraphs(max_paragraphs=48)
    assert len(prior_p) == 16
    assert len(test_p) == 48
    assert set(prior_p).isdisjoint(set(test_p))


@pytest.mark.parametrize("granularity", ["element", "block16"])
def test_thermal_depinning_preserves_exact_k_spanning_backbone_and_adamw_state(
    granularity: str,
) -> None:
    torch.manual_seed(7)
    base = nn.Linear(
        1536, 256, bias=False
    )  # Qwen2.5-1.5B k_proj shape (256, 1536): 16x96 tiles, K_tiles=56
    base_hash_before = hashlib.blake2b(base.weight.detach().numpy().tobytes()).hexdigest()

    model = nn.Sequential(base)
    cache = OrderedAxisCache(knn=16)
    rng = np.random.default_rng(11)
    prior_f = {"0": rng.random((256, 1536))}
    task_f = {"0": rng.random((256, 1536))}

    model, _ = inject_adapters(
        model,
        target_names=["0"],
        method="depin_cfisher_ip",
        rank=8,
        granularity=granularity,
        inertia_force=4.2,
        fisher_dict=task_f,
        prior_fisher_dict=prior_f,
        ordering_cache=cache,
        seed=3,
    )
    smod = model[0]
    assert isinstance(smod, SparseMaskLinear)
    k_before = trainable_float_count(model)
    assert k_before == compute_target_k(256, 1536, rank=8, granularity=granularity)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x1 = torch.randn(16, 1536)
    y1 = torch.randn(16, 256)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = ((model(x1) - y1) ** 2).mean()
        loss.backward()
        opt.step()

    old_indices = smod.flat_indices.detach().clone()
    old_values = smod.delta_values.detach().clone()
    old_exp_avg = opt.state[smod.delta_values]["exp_avg"].detach().clone()

    depin_res = thermal_depin_adapters(
        model=model,
        target_names=["0"],
        batches=[(x1, y1), (torch.randn(16, 1536), torch.randn(16, 256))],
        loss_fn=lambda m, b: ((m(b[0]) - b[1]) ** 2).mean(),
        device="cpu",
        optimizer=opt,
        prior_fisher_dict=prior_f,
        ordering_cache=cache,
        depin_fraction=0.15,
        seed=3,
    )
    assert depin_res["layers_depinned"] == 1
    assert depin_res["total_swapped_floats"] > 0

    # 1. Exact integer parameter count K & tensor identity unchanged
    assert trainable_float_count(model) == k_before
    assert adapter_float_count(model) == k_before
    assert int(torch.unique(smod.flat_indices).numel()) == k_before

    # 2. Frozen base weight untouched
    base_hash_after = hashlib.blake2b(smod.base.weight.detach().numpy().tobytes()).hexdigest()
    assert base_hash_after == base_hash_before
    assert not smod.base.weight.requires_grad

    # 3. Spanning connectivity preserved in ordered coordinates
    pi_r, pi_c = cache.get("0", smod.base.weight.detach().numpy())
    from fractal_peft.ordering import apply_ordering

    m_ord_after = apply_ordering(smod.mask_2d().numpy(), pi_r, pi_c)
    assert spanning_metrics(m_ord_after)["spans_any"]

    # 4. Surviving slots keep exact learned value & AdamW momentum; regrown slots reset to 0.0
    changed_mask = smod.flat_indices != old_indices
    survived_mask = ~changed_mask
    assert int(changed_mask.sum().item()) == depin_res["total_swapped_floats"]
    assert torch.equal(smod.delta_values.detach()[survived_mask], old_values[survived_mask])
    assert torch.equal(
        opt.state[smod.delta_values]["exp_avg"][survived_mask], old_exp_avg[survived_mask]
    )
    assert torch.all(smod.delta_values.detach()[changed_mask] == 0.0)
    assert torch.all(opt.state[smod.delta_values]["exp_avg"][changed_mask] == 0.0)


@pytest.mark.parametrize(
    "shape",
    [(256, 256), (384, 1536), (1536, 384), (256, 1536), (1536, 1536)],
)
@pytest.mark.parametrize("granularity", ["element", "block16"])
def test_phase2_methods_exact_budget_parity_across_all_architectures(
    shape: tuple[int, int],
    granularity: str,
) -> None:
    d_out, d_in = shape
    rank = 8
    expected_k = compute_target_k(d_out, d_in, rank=rank, granularity=granularity)

    rng = np.random.default_rng(99)
    base_lin = nn.Linear(d_in, d_out, bias=False)
    f_task = {"0": rng.random((d_out, d_in))}
    f_prior = {"0": rng.random((d_out, d_in))}
    cache = OrderedAxisCache(knn=16)

    methods = (
        "lora",
        "fractal_ip",
        "repulsive_fractal_ip",
        "contrastive_fisher_topk",
        "contrastive_fisher_ip",
        "depin_fractal_ip",
        "depin_cfisher_ip",
        "hybrid_lora_cfisher",
    )
    counts: dict[str, int] = {}
    for method in methods:
        m = nn.Sequential(copy.deepcopy(base_lin))
        m, summary = inject_adapters(
            m,
            target_names=["0"],
            method=method,
            rank=rank,
            granularity=granularity,
            inertia_force=4.2,
            fisher_dict=f_task,
            prior_fisher_dict=f_prior,
            ordering_cache=cache,
            seed=5,
        )
        counts[method] = int(summary["adapter_params"])
        assert counts[method] == expected_k
        assert trainable_float_count(m) == expected_k
        mod = m[0]
        assert isinstance(mod, (LoRALinear, SparseMaskLinear, HybridLoRASparseLinear))
        assert torch.allclose(mod.delta_weight(), torch.zeros_like(mod.delta_weight()))

    assert_exact_budget_parity(counts)


def test_llm_runner_phase2_methods_smoke_and_parity() -> None:
    model, tok = load_llm_and_tokenizer("tiny-qwen-test", device="cpu")
    splits = build_titan31_splits(train_per_template=1, val_per_template=1, test_per_template=1)
    wiki = load_wikitext_retention_paragraphs(max_paragraphs=4)
    math_set = build_standard_math_retention_set(count=4)
    dev = model.lm_head.weight.device
    base_metrics = {
        **evaluate_titan_accuracy(model, splits["test"], tok, batch_size=4, device=dev),
        **evaluate_retention_metrics(model, tok, wiki, math_set, batch_size=4, device=dev),
    }
    cache = LLMCalibrationCache(knn=16)

    phase2_methods = (
        "lora",
        "repulsive_fractal_ip",
        "contrastive_fisher_topk",
        "contrastive_fisher_ip",
        "depin_fractal_ip",
        "depin_cfisher_ip",
        "hybrid_lora_cfisher",
    )
    counts: dict[str, int] = {}
    for m in phase2_methods:
        res = run_llm_peft_experiment(
            model=model,
            tokenizer=tok,
            splits=splits,
            wiki_paragraphs=wiki,
            std_math_items=math_set,
            base_metrics=base_metrics,
            method=m,
            rank=8,
            granularity="element",
            inertia_force=4.2,
            lr=1e-3,
            seed=0,
            split="test",
            epochs=3,
            batch_size=4,
            grad_accum_steps=1,
            eval_batch_size=4,
            device="cpu",
            calib_cache=cache,
            model_tag="tiny-qwen-test",
        )
        counts[m] = res.adapter_params
        if m in ("depin_fractal_ip", "depin_cfisher_ip"):
            assert res.extra["depin_info"]["layers_depinned"] > 0

    assert_exact_budget_parity(counts)
