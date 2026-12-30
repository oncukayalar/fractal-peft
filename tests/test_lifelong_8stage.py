"""Tests for B2 (H11) 8-stage lifelong continual merging, vein precipitation & H10 scaling audits.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, "Dynamics of pinned interfaces
with inertia," Physical Review E 60(6), 7600-7603 (1999), DOI: 10.1103/PhysRevE.60.7600.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fractal_peft import assert_exact_budget_parity
from fractal_peft.continual import PorousObstacleRegistry
from fractal_peft.hf import UNIVERSAL_PRIOR_ANCHORS
from fractal_peft.quant.qfractal import build_bsr16_tile_mask, compute_streamed_tile_fisher
from fractal_peft.tasks.llm import (
    ByteLevelTestTokenizer,
    TinyGQAQwenForCausalLM,
    _evaluate_supervised_nll,
    enable_cpu_embed_and_head,
    temporary_gpu_lm_head,
)
from fractal_peft.tasks.llm_continual import (
    STAGE_ORDER,
    STAGE_ORDER_8,
    _build_cypher_pool,
    _build_firewall_pool,
    _build_k8s_pool,
    _build_promql_pool,
    _check_domain_prediction,
    build_continual_domain_splits,
    restore_linear_weights_from_cpu,
    run_sequential_continual_trajectory,
    snapshot_linear_weights_cpu,
)
from fractal_peft.tasks.public_benchmarks import MMLUItem, evaluate_mmlu_accuracy


def _expected_qwen7b_k(rank: int) -> int:
    return 28 * int(rank) * (2 * (3584 + 3584) + 2 * (512 + 3584) + 3 * (18944 + 3584))


def test_stage_order_8_domains_disjoint_verifiers_and_zero_anchor_overlap() -> None:
    assert len(STAGE_ORDER) == 4
    assert len(STAGE_ORDER_8) == 8
    assert STAGE_ORDER_8[:4] == STAGE_ORDER

    new_pools = {
        "t5_cypher_graph": _build_cypher_pool(),
        "t6_sec_firewall": _build_firewall_pool(),
        "t7_k8s_manifest": _build_k8s_pool(),
        "t8_promql_telemetry": _build_promql_pool(),
    }
    for dom, pool in new_pools.items():
        assert len(pool) >= 1800, f"{dom} pool too small: {len(pool)}"
        assert len({ex.prompt for ex in pool}) == len(pool), f"Duplicate prompts in {dom}"

    splits = build_continual_domain_splits(
        train_per_domain=192,
        val_per_domain=48,
        test_per_domain=80,
        seed=42,
        stages=STAGE_ORDER_8,
    )
    assert tuple(splits.keys()) == STAGE_ORDER_8

    anchor_texts = set(UNIVERSAL_PRIOR_ANCHORS)
    forbidden_markers = (
        "GraphDB: meridian_kg_v3",
        "Policy: aegis_fw_v5",
        "ClusterSpec: helios_k8s_v2",
        "Telemetry: stratos_prom_v4",
    )
    for anchor in UNIVERSAL_PRIOR_ANCHORS:
        for marker in forbidden_markers:
            assert marker not in anchor

    for dom in STAGE_ORDER_8:
        tr_p = {ex.prompt for ex in splits[dom]["train"]}
        va_p = {ex.prompt for ex in splits[dom]["val"]}
        te_p = {ex.prompt for ex in splits[dom]["test"]}
        assert tr_p.isdisjoint(va_p)
        assert tr_p.isdisjoint(te_p)
        assert va_p.isdisjoint(te_p)
        assert anchor_texts.isdisjoint(tr_p | va_p | te_p)
        for ex in splits[dom]["test"][:8]:
            assert _check_domain_prediction(dom, ex.completion, ex.expected_key)
            assert not _check_domain_prediction(dom, "invalid output 99999", ex.expected_key)


def test_solidify_stage_validation_and_history_fields() -> None:
    reg = PorousObstacleRegistry()
    prior = {"layer0": np.linspace(0.0, 1.0, 64, dtype=np.float64).reshape(8, 8)}
    task = {"layer0": np.linspace(1.0, 0.0, 64, dtype=np.float64).reshape(8, 8)}
    mask = np.zeros((8, 8), dtype=bool)
    mask[:2, :2] = True

    reg.initialize_from_prior(prior, seed=0)
    with pytest.raises(ValueError, match="solidification_mode"):
        reg.solidify_stage(task, solidification_mode="invalid")
    with pytest.raises(ValueError, match="vein_hardness"):
        reg.solidify_stage(task, solidification_mode="global", vein_hardness=1.5)
    with pytest.raises(ValueError, match="active_masks"):
        reg.solidify_stage(task, solidification_mode="invaded")
    with pytest.raises(ValueError, match="Missing active mask"):
        reg.solidify_stage(task, solidification_mode="invaded", active_masks={})
    with pytest.raises(ValueError, match="shape mismatch"):
        reg.solidify_stage(
            task,
            solidification_mode="invaded",
            active_masks={"layer0": np.zeros((4, 4), dtype=bool)},
        )

    stats = reg.solidify_stage(
        task,
        stage_name="t1_sql",
        seed=0,
        active_masks={"layer0": mask},
        solidification_mode="invaded",
        vein_hardness=0.98,
    )
    assert all(isinstance(v, float) for v in stats.values())
    assert "vein_fraction" in stats and "virgin_open_fraction" in stats
    assert "solidification_mode" not in stats
    assert reg.history[-1]["solidification_mode"] == "invaded"
    assert reg.history[-1]["vein_fraction"] == stats["vein_fraction"]
    assert reg.history[-1]["virgin_open_fraction"] == stats["virgin_open_fraction"]
    assert np.all(reg.obstacles["layer0"][mask] >= 0.98 - 1e-6)


def test_invaded_mineral_precipitation_disjoint_vs_global_64x448() -> None:
    """On Qwen2.5-7B k/v_proj BSR-8 grid (64x448), invaded precipitation keeps 0.0% collision."""
    shape = (64, 448)
    k_tiles = 512  # exact BSR-8 tile quota for (512, 3584) at r=8
    rng = np.random.default_rng(123)
    w_tile = rng.normal(size=shape).astype(np.float64)
    prior_f = rng.exponential(scale=1.0, size=shape).astype(np.float64)

    reg_global = PorousObstacleRegistry()
    reg_invaded = PorousObstacleRegistry()
    reg_global.initialize_from_prior({"kv": prior_f}, seed=0)
    reg_invaded.initialize_from_prior({"kv": prior_f}, seed=0)

    seen_g = np.zeros(shape, dtype=bool)
    seen_i = np.zeros(shape, dtype=bool)
    coll_g: list[float] = []
    coll_i: list[float] = []

    for st in range(12):
        task_f = rng.exponential(scale=1.0, size=shape).astype(np.float64)
        perm_g = reg_global.compute_stage_permeability(
            {"kv": task_f}, obstacle_exponent=2.0, seed=st
        )["kv"]
        perm_i = reg_invaded.compute_stage_permeability(
            {"kv": task_f}, obstacle_exponent=2.0, seed=st
        )["kv"]

        mask_g, _ = build_bsr16_tile_mask(
            w_tile,
            method="contrastive_fisher_ip",
            k_tiles=k_tiles,
            permeability_override_np=perm_g,
            degree_repulsion=0.35,
            seed=100 + st,
            block_size=8,
        )
        mask_i, _ = build_bsr16_tile_mask(
            w_tile,
            method="contrastive_fisher_ip",
            k_tiles=k_tiles,
            permeability_override_np=perm_i,
            degree_repulsion=0.35,
            seed=100 + st,
            block_size=8,
        )

        if st > 0:
            coll_g.append(float(np.count_nonzero(mask_g & seen_g)) / float(k_tiles))
            coll_i.append(float(np.count_nonzero(mask_i & seen_i)) / float(k_tiles))

        seen_g |= mask_g
        seen_i |= mask_i
        sg = reg_global.solidify_stage(
            {"kv": task_f}, solidification_rate=0.90, stage_name=f"s{st}", seed=st
        )
        si = reg_invaded.solidify_stage(
            {"kv": task_f},
            solidification_rate=0.90,
            stage_name=f"s{st}",
            seed=st,
            active_masks={"kv": mask_i},
            solidification_mode="invaded",
            vein_hardness=0.98,
        )

    assert all(c == 0.0 for c in coll_i), f"Invaded precipitation had collisions: {coll_i}"
    assert float(np.mean(coll_g)) > 0.15, f"Expected global collisions >15%, got {coll_g}"
    assert si["mean_saturation"] < sg["mean_saturation"]
    assert si["virgin_open_fraction"] > sg["virgin_open_fraction"]
    assert si["vein_fraction"] >= (12 * k_tiles) / float(shape[0] * shape[1]) - 1e-9

    # Eq. (4) saturation fallback: when |V^(t-1)| > N_tile - K_b, retain soft porous C^(t) > 0
    perm_sat = reg_invaded.compute_stage_permeability(
        {"kv": task_f},
        obstacle_exponent=2.0,
        seed=99,
        required_open_counts={"kv": shape[0] * shape[1] - 10},
    )["kv"]
    assert np.all(perm_sat > 0.0)
    perm_norm = reg_invaded.compute_stage_permeability(
        {"kv": task_f},
        obstacle_exponent=2.0,
        seed=99,
        required_open_counts={"kv": k_tiles},
    )["kv"]
    assert int(np.count_nonzero(perm_norm == 0.0)) == int(np.count_nonzero(seen_i))


def test_cpu_4variant_8stage_smoke_and_exact_k_parity() -> None:
    torch.manual_seed(7)
    tokenizer = ByteLevelTestTokenizer()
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
    stages = ("t1_sql", "t2_clinical", "t5_cypher_graph", "t6_sec_firewall")
    splits = build_continual_domain_splits(
        train_per_domain=8, val_per_domain=4, test_per_domain=4, seed=19, stages=stages
    )
    wiki = ["Percolation clusters form spanning backbones across disordered media."]
    math_items = [("Question: 3 * 4 + 2?\nAnswer:", 14)]

    variants = (
        ("lora", "lora", "global"),
        ("rosa_hybrid_b8", "rosa_hybrid", "global"),
        ("depin_global_b8", "depin_cfisher_ip", "global"),
        ("depin_vein_b8", "depin_cfisher_ip", "invaded"),
    )
    k_counts: dict[str, int] = {}
    for tag, method, sol_mode in variants:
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
            epochs_per_stage=1,
            batch_size=4,
            grad_accum_steps=1,
            eval_batch_size=4,
            quantize_4bit=False,
            solidification_rate=0.90,
            seed=0,
            device="cpu",
            stages=stages,
            target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
            granularity="block8",
            solidification_mode=sol_mode,
            vein_hardness=0.98,
            eval_seen_only_intermediate=True,
            mmlu_every_n_stages=2,
            gsm8k_final_stage_only=True,
        )
        assert res["trainable_params_per_stage"] == 8 * (128 + 128) * 8
        k_counts[tag] = int(res["trainable_params_per_stage"])
        # Intermediate rows skip unseen future domains with JSON-safe None
        assert res["acc_matrix"][0][1] is None
        assert res["acc_matrix"][1][2] is None
        assert all(v is not None for v in res["acc_matrix"][-1])
        if tag == "lora":
            assert res["mean_tile_collision_rate"] is None
            assert all(sr["tile_collision_rate"] is None for sr in res["stage_records"])
        elif tag == "depin_vein_b8":
            assert res["mean_tile_collision_rate"] == 0.0
            assert all(sr["tile_collision_rate"] == 0.0 for sr in res["stage_records"])
            assert res["stage_records"][0]["rock_stats"]["vein_fraction"] > 0.0

    assert_exact_budget_parity(k_counts)


def test_b1_scaling_and_r_curve_exact_k_audit() -> None:
    root = Path(__file__).resolve().parents[1] / "results" / "phase3_7b"
    sub_expected = {
        "out": 21,
        "b1_scaling": 12,
        "r_curve": 15,
    }
    all_rows: list[dict[str, object]] = []
    for sub, expected_n in sub_expected.items():
        path = root / sub / "continual_7b_runs.jsonl"
        assert path.exists(), f"Missing {path}"
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == expected_n, f"{sub}: expected {expected_n} rows, got {len(rows)}"
        for rec in rows:
            rank = int(rec["rank"])
            exp_k = _expected_qwen7b_k(rank)
            assert rec["model_name"] == "Qwen/Qwen2.5-7B"
            assert int(rec["trainable_params_per_stage"]) == exp_k
            assert [int(sr["trainable_params"]) for sr in rec["stage_records"]] == [exp_k] * 4
            assert 0.0 <= float(rec["final_mmlu_acc"]) <= 1.0
            assert 0.0 <= float(rec["final_gsm8k_acc"]) <= 1.0
            assert float(rec["final_wikitext_ppl"]) > 0.0
        all_rows.extend(rows)

    ranks_seen = {int(r["rank"]) for r in all_rows}
    assert ranks_seen == {2, 4, 8, 16, 32}
    # Verify exact seed coverage {0, 1, 2} for LoRA and Depin-IP (8x8) at every octave
    for r in (2, 4, 8, 16, 32):
        lora_seeds = {
            int(row["seed"])
            for row in all_rows
            if int(row["rank"]) == r and row["method"] in ("lora", "lora_b8", "lora_aslr")
        }
        dep8_seeds = {
            int(row["seed"])
            for row in all_rows
            if int(row["rank"]) == r and row["method"] == "depin_cfisher_ip_b8"
        }
        assert lora_seeds == {0, 1, 2}, f"Missing LoRA seeds at r={r}: {lora_seeds}"
        assert dep8_seeds == {0, 1, 2}, f"Missing Depin-IP (8x8) seeds at r={r}: {dep8_seeds}"


def test_cpu_embed_and_head_keeps_full_seq_eval_logits_on_cpu() -> None:
    class _DummyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(32, 8)
            self.lm_head = torch.nn.Linear(8, 16, bias=False)

    dummy = _DummyLM()
    enable_cpu_embed_and_head(dummy, torch.device("meta"))

    with torch.no_grad():
        out_single = dummy.lm_head(torch.zeros(2, 1, 8))
        out_pair = dummy.lm_head(torch.zeros(2, 2, 8))
        out_full = dummy.lm_head(torch.zeros(2, 16, 8))
    assert out_single.device.type == "meta"
    assert out_pair.device.type == "meta"
    assert out_full.device.type == "cpu"

    with torch.enable_grad():
        out_grad_single = dummy.lm_head(torch.zeros(2, 1, 8, requires_grad=True))
        out_grad_full = dummy.lm_head(torch.zeros(2, 16, 8, requires_grad=True))
    assert out_grad_single.device.type == "cpu"
    assert out_grad_full.device.type == "cpu"

    # Verify MMLU passes logits_to_keep=1 on generate-capable HF-like models
    seen_kwargs: dict[str, object] = {}

    class _FakeHFLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()

        def generate(self, *args: object, **kwargs: object) -> None:
            return None

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            **kwargs: object,
        ) -> object:
            seen_kwargs.update(kwargs)
            keep = int(kwargs.get("logits_to_keep", input_ids.shape[1]))
            logits = torch.zeros((input_ids.shape[0], keep, 260), dtype=torch.float32)

            class _Out:
                pass

            o = _Out()
            o.logits = logits  # type: ignore[attr-defined]
            return o

    tok = ByteLevelTestTokenizer()
    mmlu = [
        MMLUItem(
            subject="test", prompt="Question: 1+1?\nA) 1\nB) 2\nC) 3\nD) 4\nAnswer:", answer_idx=1
        )
    ]
    acc_hf = evaluate_mmlu_accuracy(
        _FakeHFLM(), tok, mmlu, device=torch.device("cpu"), batch_size=1
    )
    assert seen_kwargs.get("logits_to_keep") == 1
    assert 0.0 <= acc_hf <= 1.0

    # Verify real TinyGQAQwenForCausalLM runs both MMLU and WikiText NLL cleanly when offloaded
    torch.manual_seed(0)
    tiny = TinyGQAQwenForCausalLM(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        num_layers=1,
        n_heads=2,
        n_kv_heads=2,
        ff_size=128,
        max_len=128,
    )
    enable_cpu_embed_and_head(tiny, torch.device("cpu"))
    acc_tiny = evaluate_mmlu_accuracy(tiny, tok, mmlu, device=torch.device("cpu"), batch_size=1)
    assert 0.0 <= acc_tiny <= 1.0
    ids = torch.tensor(
        tok.encode("Percolation clusters span media.", add_special_tokens=False), dtype=torch.long
    )
    nll = _evaluate_supervised_nll(
        tiny,
        [{"input_ids": ids, "labels": ids.clone()}],
        pad_token_id=int(tok.pad_token_id),
        batch_size=1,
        device=torch.device("cpu"),
    )
    assert nll > 0.0

    # Verify _embed_pre/_head_pre follow module weight device dynamically,
    # temporary_gpu_lm_head is a safe CPU no-op and preserves CPU placement,
    # and compute_streamed_tile_fisher yields positive-finite tile scores.
    x_dummy = torch.zeros(2, 1, 8)
    with temporary_gpu_lm_head(dummy, torch.device("cpu")):
        assert dummy.lm_head.weight.device.type == "cpu"
        with torch.no_grad():
            assert dummy.lm_head(x_dummy).device.type == "meta"
    assert dummy.lm_head.weight.device.type == "cpu"
    assert dummy.model.embed_tokens.weight.device.type == "cpu"

    # Simulate head_mod temporarily moved to meta to verify _head_pre tracks _m.weight.device
    dummy.lm_head.to("meta")
    assert dummy.lm_head.weight.device.type == "meta"
    with torch.no_grad():
        assert dummy.lm_head(torch.zeros(2, 1, 8, device="cpu")).device.type == "meta"

    t_names = [
        name
        for name, mod in tiny.named_modules()
        if isinstance(mod, torch.nn.Linear) and "self_attn." in name
    ]
    batch = ids.unsqueeze(0)
    f_map = compute_streamed_tile_fisher(
        model=tiny,
        target_names=t_names,
        batches=[{"input_ids": batch, "labels": batch.clone()}],
        loss_fn=lambda m, b: m(input_ids=b["input_ids"], labels=b["labels"]).loss,
        device=torch.device("cpu"),
        num_batches=1,
        block_size=8,
    )
    assert set(f_map.keys()) == set(t_names)
    for arr in f_map.values():
        assert np.all(np.isfinite(arr)) and np.all(arr >= 0.0) and float(arr.sum()) > 0.0


def test_b2_8stage_7b_results_audit() -> None:
    root = Path(__file__).resolve().parents[1] / "results" / "phase3_7b" / "b2_8stage"
    runs_path = root / "continual_8stage_runs.jsonl"
    summary_path = root / "continual_8stage_summary.json"
    assert runs_path.exists(), f"Missing {runs_path}"
    assert summary_path.exists(), f"Missing {summary_path}"

    rows = [
        json.loads(line)
        for line in runs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 12, f"Expected 12 rows (4 methods x 3 seeds), got {len(rows)}"

    expected_k = _expected_qwen7b_k(8)
    expected_methods = {"lora", "rosa_hybrid_b8", "depin_global_b8", "depin_vein_b8"}
    seen_pairs: set[tuple[str, int]] = set()

    for rec in rows:
        method = str(rec["method"])
        seed = int(rec["seed"])
        seen_pairs.add((method, seed))
        assert rec["model_name"] == "Qwen/Qwen2.5-7B"
        assert len(rec["stages"]) == 8
        assert int(rec["trainable_params_per_stage"]) == expected_k
        assert [int(sr["trainable_params"]) for sr in rec["stage_records"]] == [expected_k] * 8
        assert 0.0 <= float(rec["final_mmlu_acc"]) <= 1.0
        assert 0.0 <= float(rec["final_gsm8k_acc"]) <= 1.0
        assert float(rec["final_wikitext_ppl"]) > 0.0
        if method == "depin_vein_b8":
            assert float(rec["mean_tile_collision_rate"]) == 0.0
            assert all(float(sr["tile_collision_rate"]) == 0.0 for sr in rec["stage_records"])
        elif method in ("depin_global_b8", "rosa_hybrid_b8"):
            assert float(rec["mean_tile_collision_rate"]) > 0.0
        elif method == "lora":
            assert rec["mean_tile_collision_rate"] is None

    assert seen_pairs == {(m, s) for m in expected_methods for s in (0, 1, 2)}
