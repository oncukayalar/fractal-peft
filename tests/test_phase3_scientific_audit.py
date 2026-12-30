"""Phase 3 Independent Scientific & Systems Audit tests (H9 / Industry Readiness).

Verifies:
1. Bit-exact parameter budget parity (K) across `lora`, `rosa_hybrid`, `depin_cfisher_ip`,
   and `hybrid_lora_cfisher` on Qwen2.5-1.5B and Qwen2.5-7B asymmetric projection shapes.
2. Fair LR calibration over identical `LLM_LR_GRID` strictly on `t1_sql` validation split,
   zero prompt/string overlap between `UNIVERSAL_PRIOR_ANCHORS` and all continual/retention
   benchmarks, and strict zero-replay stage-t Fisher & training data isolation.
3. Systems & numerical integrity: zero-init bit-exact base output at step 0 for
   `BSRSparseLinear` & `HybridBSRLoRALinear`, bit-identical `restore_linear_weights_from_cpu`
   recovery after multi-stage bf16 and NF4 merging, and Turkish attribution accuracy
   (**Öncü Kayalar** and **Ayşe Erzan**) across all Phase 3 source/script/doc files.

Author: Öncü Kayalar
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from fractal_peft.adapters import (
    adapter_float_count,
    assert_exact_budget_parity,
    compute_target_k,
    trainable_float_count,
)
from fractal_peft.hf import (
    UNIVERSAL_PRIOR_ANCHORS,
    FractalPeftConfig,
    get_fractal_peft_model,
)
from fractal_peft.kernels.triton_bsr16 import BSRSparseLinear, HybridBSRLoRALinear
from fractal_peft.quant import NF4QuantizedLinear, quantize_model_nf4
from fractal_peft.tasks.llm import (
    ByteLevelTestTokenizer,
    TinyGQAQwenForCausalLM,
    build_standard_math_retention_set,
)
from fractal_peft.tasks.llm_continual import (
    STAGE_ORDER,
    _build_clinical_pool,
    _build_sql_pool,
    _build_tool_pool,
    build_continual_domain_splits,
    restore_linear_weights_from_cpu,
    run_sequential_continual_trajectory,
    snapshot_linear_weights_cpu,
)

PHASE3_METHODS: tuple[str, ...] = (
    "lora",
    "rosa_hybrid",
    "depin_cfisher_ip",
    "hybrid_lora_cfisher",
)


def _load_continual_runner_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_phase3_continual.py"
    spec = importlib.util.spec_from_file_location("run_phase3_continual", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _QwenAsymmetricProbeBlock(nn.Module):
    """Exact Qwen2.5 projection geometry `(q,k,v,o,gate,up,down)` for parity auditing."""

    def __init__(self, d_model: int, d_kv: int, d_ff: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_kv, bias=False)
        self.v_proj = nn.Linear(d_model, d_kv, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.q_proj(x) + self.o_proj(x)
        kv = self.k_proj(x) + self.v_proj(x)
        mlp = self.down_proj(self.gate_proj(x) * self.up_proj(x))
        return (attn + mlp).sum() + kv.sum()


# ---------------------------------------------------------------------------
# 1. Rule 1: Bit-Exact Parameter Budget Parity (K) on Qwen2.5-1.5B & 7B
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_tag", "d_model", "d_kv", "d_ff", "expected_total_k"),
    [
        # 1.5B: 2*(1536+1536)*8 + 2*(256+1536)*8 + 3*(8960+1536)*8 = 49152 + 28672 + 251904 = 329728
        ("qwen2.5-1.5b", 1536, 256, 8960, 329_728),
        # 7B: 2*(3584+3584)*8 + 2*(512+3584)*8 + 3*(18944+3584)*8 = 114688 + 65536 + 540672 = 720896
        ("qwen2.5-7b", 3584, 512, 18944, 720_896),
        # Mistral-7B-v0.3: 2*(4096+4096)*8 + 2*(1024+4096)*8 + 3*(14336+4096)*8 = 131072 + 81920 + 442368 = 655360
        ("mistral-7b-v0.3", 4096, 1024, 14336, 655_360),
    ],
)
def test_phase3_exact_budget_parity_asymmetric_qwen25_shapes(
    model_tag: str,
    d_model: int,
    d_kv: int,
    d_ff: int,
    expected_total_k: int,
) -> None:
    """Assert exact K parity across all 4 continual methods on asymmetric Qwen2.5 & Mistral dimensions."""
    _ = model_tag
    torch.manual_seed(0)
    batch = [{"x": torch.randn(2, 4, d_model)}]
    counts: dict[str, int] = {}

    for method in PHASE3_METHODS:
        block = _QwenAsymmetricProbeBlock(d_model=d_model, d_kv=d_kv, d_ff=d_ff)
        cfg = FractalPeftConfig(
            r=8,
            lora_rank=1,
            method=method,
            granularity="block16",
            calib_batches=1,
            seed=42,
        )
        peft_model = get_fractal_peft_model(
            block,
            cfg,
            task_batches=batch,
            prior_batches=batch,
            loss_fn=lambda m, b: m(b["x"]),
        )
        expected_from_layers = sum(
            compute_target_k(mod.d_out, mod.d_in, rank=8, granularity="block16")
            for _, mod in peft_model._iter_adapted_modules()
        )
        afc = adapter_float_count(peft_model)
        tfc = trainable_float_count(peft_model)
        assert afc == tfc == expected_from_layers == expected_total_k
        counts[method] = afc

    assert_exact_budget_parity(counts)


def test_phase3_exact_budget_parity_mistral7b_block8() -> None:
    """Assert exact K = 655,360/block (20,971,520 across 32 layers) for Mistral-7B-v0.3 block8."""
    d_model, d_kv, d_ff, expected_total_k = 4096, 1024, 14336, 655_360
    assert 32 * expected_total_k == 20_971_520
    torch.manual_seed(0)
    batch = [{"x": torch.randn(2, 4, d_model)}]
    counts: dict[str, int] = {}

    for method in PHASE3_METHODS:
        block = _QwenAsymmetricProbeBlock(d_model=d_model, d_kv=d_kv, d_ff=d_ff)
        cfg = FractalPeftConfig(
            r=8,
            lora_rank=1,
            method=method,
            granularity="block8",
            calib_batches=1,
            seed=42,
        )
        peft_model = get_fractal_peft_model(
            block,
            cfg,
            task_batches=batch,
            prior_batches=batch,
            loss_fn=lambda m, b: m(b["x"]),
        )
        expected_from_layers = sum(
            compute_target_k(mod.d_out, mod.d_in, rank=8, granularity="block8")
            for _, mod in peft_model._iter_adapted_modules()
        )
        afc = adapter_float_count(peft_model)
        tfc = trainable_float_count(peft_model)
        assert afc == tfc == expected_from_layers == expected_total_k
        counts[method] = afc

    assert_exact_budget_parity(counts)


# ---------------------------------------------------------------------------
# 2. Rule 2: Fair LR Calibration, Prior Anchor Isolation & Zero Replay Leakage
# ---------------------------------------------------------------------------


def test_phase3_universal_prior_anchors_zero_overlap_with_continual_and_retention() -> None:
    """UNIVERSAL_PRIOR_ANCHORS must have zero overlap with t1..t4 pools and standard math set."""
    sql_pool = _build_sql_pool()
    clin_pool = _build_clinical_pool()
    tool_pool = _build_tool_pool()
    splits = build_continual_domain_splits(
        train_per_domain=240,
        val_per_domain=48,
        test_per_domain=96,
        seed=42,
    )
    math_items = build_standard_math_retention_set(count=100, seed=777)

    anchor_texts = set(UNIVERSAL_PRIOR_ANCHORS)
    assert len(anchor_texts) == 32

    all_domain_prompts = (
        {ex.prompt for ex in sql_pool}
        | {ex.prompt for ex in clin_pool}
        | {ex.prompt for ex in tool_pool}
        | {ex.prompt for sp in ("train", "val", "test") for ex in splits["t4_titan"][sp]}
        | {prompt for prompt, _ in math_items}
    )
    all_domain_completions = (
        {ex.completion.strip() for ex in sql_pool}
        | {ex.completion.strip() for ex in clin_pool}
        | {ex.completion.strip() for ex in tool_pool}
        | {
            ex.completion.strip()
            for sp in ("train", "val", "test")
            for ex in splits["t4_titan"][sp]
        }
    )

    assert anchor_texts.isdisjoint(all_domain_prompts)
    assert anchor_texts.isdisjoint(all_domain_completions)

    # Ensure zero domain-template prefix leakage into Universal Prior Anchors
    forbidden_markers = (
        "Warehouse: dw_aurora",
        "Protocol: St-Ellis-Rx-v4",
        "API: vortex_ops_v2",
        "Protocol Titan-23",
        "A facility packs",
    )
    for anchor in UNIVERSAL_PRIOR_ANCHORS:
        for marker in forbidden_markers:
            assert marker not in anchor, f"Leak marker {marker!r} found in UNIVERSAL_PRIOR_ANCHORS"


def test_phase3_lr_calibration_fair_grid_and_val_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """calibrate_continual_lrs must test every method across identical LLM_LR_GRID on t1_sql val only."""
    runner = _load_continual_runner_module()
    assert runner.CONTINUAL_METHODS == PHASE3_METHODS
    assert runner.LLM_LR_GRID == (1e-4, 3e-4, 1e-3, 3e-3)

    torch.manual_seed(0)
    tokenizer = ByteLevelTestTokenizer()
    model = TinyGQAQwenForCausalLM(
        vocab_size=tokenizer.vocab_size,
        hidden_size=128,
        num_layers=1,
        n_heads=4,
        n_kv_heads=4,
        ff_size=256,
        max_len=256,
    )
    target_names = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "self_attn." in name
    ]
    base_snap = snapshot_linear_weights_cpu(model, target_names)
    splits = build_continual_domain_splits(
        train_per_domain=16,
        val_per_domain=4,
        test_per_domain=4,
        seed=17,
    )
    # Poison every test split & t2..t4 val splits so any touch raises immediately
    poisoned_splits: dict[str, dict[str, Any]] = {
        dom: {
            "train": splits[dom]["train"] if dom == "t1_sql" else [],
            "val": splits[dom]["val"] if dom == "t1_sql" else [],
            "test": [],
        }
        for dom in STAGE_ORDER
    }

    eval_calls: list[list[str]] = []
    seen_lrs: list[float] = []
    orig_adamw = runner.torch.optim.AdamW

    def _spy_eval(
        model: nn.Module,
        tokenizer: Any,
        examples: list[Any],
        device: torch.device,
        batch_size: int = 16,
        max_new_tokens: int = 72,
    ) -> float:
        _ = model, tokenizer, device, batch_size, max_new_tokens
        eval_calls.append([ex.prompt for ex in examples])
        return 0.5

    def _spy_adamw(params: Any, lr: float = 1e-3, **kwargs: Any) -> torch.optim.AdamW:
        seen_lrs.append(float(lr))
        return orig_adamw(params, lr=lr, **kwargs)

    monkeypatch.setattr(runner, "evaluate_continual_domain", _spy_eval)
    monkeypatch.setattr(runner.torch.optim, "AdamW", _spy_adamw)

    calib_file = tmp_path / "lr_calibration.json"
    best_lrs = runner.calibrate_continual_lrs(
        model=model,
        tokenizer=tokenizer,
        base_snapshot=base_snap,
        domain_splits=poisoned_splits,
        rank=8,
        quantize_4bit=False,
        epochs=1,
        batch_size=8,
        grad_accum_steps=1,
        eval_batch_size=4,
        device="cpu",
        calib_path=calib_file,
        mode_tag="audit_test",
    )

    assert set(best_lrs.keys()) == set(PHASE3_METHODS)
    # 4 methods * 4 LRs = 16 evaluations, every one strictly on t1_sql["val"]
    assert len(eval_calls) == len(PHASE3_METHODS) * len(runner.LLM_LR_GRID)
    expected_val_prompts = [ex.prompt for ex in splits["t1_sql"]["val"]]
    for call_prompts in eval_calls:
        assert call_prompts == expected_val_prompts
    assert seen_lrs == list(runner.LLM_LR_GRID) * len(PHASE3_METHODS)


def test_phase3_sequential_trajectory_strict_zero_replay_fisher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage-t task Fisher calibration & training must read ONLY stage-t train examples (zero replay)."""
    import fractal_peft.tasks.llm_continual as lc_mod

    torch.manual_seed(11)
    tokenizer = ByteLevelTestTokenizer()
    model = TinyGQAQwenForCausalLM(
        vocab_size=tokenizer.vocab_size,
        hidden_size=128,
        num_layers=1,
        n_heads=4,
        n_kv_heads=4,
        ff_size=256,
        max_len=512,
    )
    splits = build_continual_domain_splits(
        train_per_domain=8,
        val_per_domain=4,
        test_per_domain=4,
        seed=23,
    )

    domain_markers = {
        "t1_sql": "Warehouse: dw_aurora",
        "t2_clinical": "Protocol: St-Ellis-Rx-v4",
        "t3_tool_api": "API: vortex_ops_v2",
        "t4_titan": "Protocol Titan-23",
    }

    fisher_decoded_prompts: list[list[str]] = []
    orig_streamed = lc_mod.compute_streamed_tile_fisher

    def _spy_streamed(
        model: nn.Module,
        target_names: Any,
        batches: Any,
        loss_fn: Any,
        device: Any = None,
        num_batches: int = 2,
        block_size: int = 16,
    ) -> dict[str, Any]:
        decoded_batch_texts: list[str] = []
        for b in batches:
            ids = b["input_ids"]
            for row in ids:
                decoded_batch_texts.append(tokenizer.decode(row, skip_special_tokens=True))
        fisher_decoded_prompts.append(decoded_batch_texts)
        return orig_streamed(
            model=model,
            target_names=target_names,
            batches=batches,
            loss_fn=loss_fn,
            device=device,
            num_batches=num_batches,
            block_size=block_size,
        )

    import fractal_peft.quant.qfractal as qf_mod

    monkeypatch.setattr(lc_mod, "compute_streamed_tile_fisher", _spy_streamed)
    monkeypatch.setattr(qf_mod, "compute_streamed_tile_fisher", _spy_streamed)
    monkeypatch.setattr(lc_mod, "evaluate_continual_domain", lambda *a, **kw: 0.5)
    monkeypatch.setattr(
        lc_mod,
        "evaluate_retention_metrics",
        lambda *a, **kw: {"std_math_retention_acc": 0.5, "wikitext_ppl": 10.0},
    )

    res = run_sequential_continual_trajectory(
        model=model,
        tokenizer=tokenizer,
        domain_splits=splits,
        wiki_paragraphs=["Statistical physics studies critical scaling."],
        std_math_items=[("Question: 2 * 3 + 1?\nAnswer:", 7)],
        method="hybrid_lora_cfisher",
        rank=8,
        lora_rank=1,
        lr=1e-3,
        epochs_per_stage=1,
        batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        quantize_4bit=False,
        seed=0,
        device="cpu",
        stages=STAGE_ORDER,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    )

    # Call 0 is Universal Prior Anchor initialization; calls 1..4 are Stages 1..4 task Fisher
    assert len(fisher_decoded_prompts) == 1 + len(STAGE_ORDER)
    for stage_idx, dom in enumerate(STAGE_ORDER):
        texts = fisher_decoded_prompts[1 + stage_idx]
        assert len(texts) > 0
        expected_marker = domain_markers[dom]
        other_markers = [m for k, m in domain_markers.items() if k != dom]
        for txt in texts:
            assert expected_marker in txt
            for om in other_markers:
                assert om not in txt

    # Exact K must remain constant across every stage
    stage_ks = {rec["trainable_params"] for rec in res["stage_records"]}
    assert len(stage_ks) == 1
    assert res["trainable_params_per_stage"] == next(iter(stage_ks))


# ---------------------------------------------------------------------------
# 3. Systems & Numerical Integrity: Zero-Init & Snapshot Bit-Exact Restore
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_nf4", [False, True])
def test_phase3_bsr_and_hybrid_zero_init_bit_exact_identity(use_nf4: bool) -> None:
    """BSRSparseLinear & HybridBSRLoRALinear must produce bit-exact base output at step 0."""
    torch.manual_seed(314)
    d_out, d_in = 128, 128
    base_fp32 = nn.Linear(d_in, d_out, bias=True)
    if use_nf4:
        base_mod: nn.Module = NF4QuantizedLinear.from_linear(
            base_fp32, blocksize=64, compute_dtype=torch.bfloat16
        )
    else:
        base_mod = base_fp32

    tmask = torch.zeros((d_out // 16, d_in // 16), dtype=torch.bool)
    tmask[0, 0] = True
    tmask[3, 5] = True
    tmask[7, 2] = True

    x = torch.randn(4, 6, d_in, dtype=torch.float32)
    with torch.no_grad():
        y_base = base_mod(x)
        bsr = BSRSparseLinear(base_mod, tile_mask=tmask)
        hyb = HybridBSRLoRALinear(base_mod, lora_rank=1, tile_mask=tmask)
        assert torch.equal(bsr(x), y_base)
        assert torch.equal(hyb(x), y_base)

    if torch.cuda.is_available() and not use_nf4:
        base_bf16 = nn.Linear(d_in, d_out, bias=False).to(device="cuda", dtype=torch.bfloat16)
        x_cuda = torch.randn(3, 8, d_in, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            y_cbase = base_bf16(x_cuda)
            bsr_c = BSRSparseLinear(base_bf16, tile_mask=tmask).to("cuda")
            hyb_c = HybridBSRLoRALinear(base_bf16, lora_rank=1, tile_mask=tmask).to("cuda")
            assert torch.equal(bsr_c(x_cuda), y_cbase)
            assert torch.equal(hyb_c(x_cuda), y_cbase)


@pytest.mark.parametrize("quantize_4bit", [False, True])
def test_phase3_restore_linear_weights_bit_identical_after_merge(quantize_4bit: bool) -> None:
    """restore_linear_weights_from_cpu must restore bit-identical initial weights after merging."""
    torch.manual_seed(99)
    tokenizer = ByteLevelTestTokenizer()
    model = TinyGQAQwenForCausalLM(
        vocab_size=tokenizer.vocab_size,
        hidden_size=128,
        num_layers=2,
        n_heads=4,
        n_kv_heads=4,
        ff_size=256,
        max_len=256,
    )
    target_names = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "self_attn." in name
    ]
    base_snap = snapshot_linear_weights_cpu(model, target_names)
    orig_weights = {
        name: dict(model.named_modules())[name].weight.detach().cpu().clone()
        for name in target_names
    }

    splits = build_continual_domain_splits(
        train_per_domain=8, val_per_domain=4, test_per_domain=4, seed=5
    )

    # Run a 2-stage merge trajectory (mutating model weights & possibly quantizing to NF4)
    run_sequential_continual_trajectory(
        model=model,
        tokenizer=tokenizer,
        domain_splits=splits,
        wiki_paragraphs=["Percolation clusters form spanning backbones."],
        std_math_items=[("Question: 2 * 3 + 1?\nAnswer:", 7)],
        method="hybrid_lora_cfisher",
        rank=8,
        lora_rank=1,
        lr=5e-3,
        epochs_per_stage=1,
        batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        quantize_4bit=quantize_4bit,
        seed=0,
        device="cpu",
        stages=("t1_sql", "t2_clinical"),
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    )

    # Restore back to clean nn.Linear and verify bit-exact equality with pre-merge weights
    restore_linear_weights_from_cpu(model, base_snap, quantize_4bit=False)
    restored_mods = dict(model.named_modules())
    for name in target_names:
        mod = restored_mods[name]
        assert isinstance(mod, nn.Linear)
        assert torch.equal(mod.weight.detach().cpu(), orig_weights[name])

    # Also test restoring directly from an NF4-quantized snapshot after a dequantize_4bit=True merge
    if quantize_4bit:
        quantize_model_nf4(model, target_names, blocksize=64)
        nf4_snap = snapshot_linear_weights_cpu(model, target_names)
        orig_packed = {n: nf4_snap[n][0].clone() for n in target_names}
        orig_absmax = {n: nf4_snap[n][1].clone() for n in target_names}
        # Simulate converting back to nn.Linear (e.g. merge_and_unload(dequantize_4bit=True))
        for n in target_names:
            qmod = dict(model.named_modules())[n]
            assert isinstance(qmod, NF4QuantizedLinear)
            parts = n.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], qmod.to_linear(dtype=torch.float32))
        restore_linear_weights_from_cpu(model, nf4_snap, quantize_4bit=True)
        for n in target_names:
            qmod_restored = dict(model.named_modules())[n]
            assert isinstance(qmod_restored, NF4QuantizedLinear)
            assert torch.equal(qmod_restored.packed_weight.cpu(), orig_packed[n])
            assert torch.equal(qmod_restored.absmax.cpu(), orig_absmax[n])


def test_phase3_turkish_attribution_spelling_all_py_and_md_files() -> None:
    """Verify Öncü Kayalar and Ayşe Erzan are spelled accurately across ALL .py and .md files."""
    root = Path(__file__).resolve().parents[1]
    targets = [
        *root.glob("*.md"),
        *(root / "src").rglob("*.py"),
        *(root / "scripts").rglob("*.py"),
        *(root / "tests").rglob("*.py"),
    ]
    assert any(p.name == "DESIGN_PHASE3_INDUSTRY.md" for p in targets)
    for path in targets:
        text = path.read_text(encoding="utf-8")
        # Exclude tests that explicitly assert negative substrings like `"Oncu Kayalar" not in ...`
        if path.name in ("test_scientific_audit.py", "test_phase3_scientific_audit.py"):
            continue
        assert "Oncu Kayalar" not in text, f"ASCII corruption in {path}"
        assert "Ayse Erzan" not in text, f"ASCII corruption in {path}"
        if "Kayalar" in text:
            assert (
                ("Öncü Kayalar" in text)
                or ("Kayalar & Erzan" in text)
                or ('Kayalar, {\\"O}nc{\\"u}' in text)
            ), f"Missing Turkish Ö/ü in {path}"
        if "Erzan" in text:
            assert (
                ("Ayşe Erzan" in text)
                or ("Kayalar & Erzan" in text)
                or ("Erzan, Ay{\\c{s}}e" in text)
            ), f"Missing Turkish ş in {path}"


def test_qwen7b_continual_results_exact_budget_and_lr_audit() -> None:
    """Audit 3-seed Qwen/Qwen2.5-7B continual + public MMLU/GSM8K artifacts for exact-K parity & LR fairness."""
    import json

    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "phase3_7b" / "out"
    runs_path = out_dir / "continual_7b_runs.jsonl"
    summary_path = out_dir / "continual_7b_summary.json"
    calib_path = out_dir / "lr_calibration_7b.json"

    assert runs_path.exists(), f"Missing 7B runs artifact: {runs_path}"
    assert summary_path.exists(), f"Missing 7B summary artifact: {summary_path}"
    assert calib_path.exists(), f"Missing 7B LR calibration artifact: {calib_path}"

    # Theoretical exact K for Qwen/Qwen2.5-7B (28 layers * 7 projections at r=8)
    expected_7b_k = (
        28
        * 8
        * (
            2 * (3584 + 3584)  # q_proj, o_proj
            + 2 * (512 + 3584)  # k_proj, v_proj
            + 3 * (18944 + 3584)  # gate_proj, up_proj, down_proj
        )
    )
    assert expected_7b_k == 20_185_088

    rows = [
        json.loads(line)
        for line in runs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    all_7b_methods = (
        *PHASE3_METHODS,
        "rosa_hybrid_b8",
        "depin_cfisher_ip_b8",
        "hybrid_lora_cfisher_b8",
    )
    assert len(rows) == 21, f"Expected 21 trajectories (3 seeds x 7 methods), got {len(rows)}"

    seen_pairs: set[tuple[str, int]] = set()
    for rec in rows:
        m_name = str(rec["method"])
        assert rec["model_name"] == "Qwen/Qwen2.5-7B"
        assert int(rec["trainable_params_per_stage"]) == expected_7b_k
        assert [int(sr["trainable_params"]) for sr in rec["stage_records"]] == [expected_7b_k] * 4
        expected_gran = "block8" if m_name.endswith("_b8") else "block16"
        assert rec.get("granularity", "block16") == expected_gran
        assert 0.0 <= float(rec["final_mmlu_acc"]) <= 1.0
        assert 0.0 <= float(rec["final_gsm8k_acc"]) <= 1.0
        seen_pairs.add((m_name, int(rec["seed"])))

    assert seen_pairs == {(m, s) for m in all_7b_methods for s in (0, 1, 2)}

    calib = json.loads(calib_path.read_text(encoding="utf-8"))["Qwen2.5-7B_bf16_r8"]
    expected_calib_keys = {
        *PHASE3_METHODS,
        "rosa_hybrid_b8_aslr",
        "depin_cfisher_ip_b8_aslr",
        "hybrid_lora_cfisher_b8_aslr",
    }
    assert set(calib["best_lr"].keys()) == expected_calib_keys
    for ck in expected_calib_keys:
        assert set(calib["grid_scores"][ck].keys()) == {"1e-04", "3e-04", "1e-03", "3e-03"}
        if ck.endswith("_aslr"):
            for lr_str in ("1e-04", "3e-04", "1e-03", "3e-03"):
                assert "anchor_nll" in calib["grid_scores"][ck][lr_str]

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    track = summary["tracks"]["Qwen2.5-7B_bf16_r8"]
    for m in all_7b_methods:
        assert int(track["methods"][m]["n_seeds"]) == 3
        assert int(track["methods"][m]["trainable_params_per_stage"]) == expected_7b_k
    assert (
        track["methods"]["depin_cfisher_ip_b8"]["final_avg_acc_mean"]
        > track["methods"]["lora"]["final_avg_acc_mean"]
    )
    assert track["paired_tests"]["depin_cfisher_ip_b8_vs_lora_avg_acc"]["p_ttest"] < 0.05


def test_h12_mistral7b_generalization_audit() -> None:
    """Audit 3-seed mistralai/Mistral-7B-v0.3 (H12) artifacts for exact-K parity & LR fairness."""
    import json

    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results" / "phase3_7b" / "mistral7b_h12"
    runs_path = out_dir / "continual_7b_runs.jsonl"
    summary_path = out_dir / "continual_7b_summary.json"
    calib_path = out_dir / "lr_calibration_7b.json"
    base_path = out_dir / "frozen_base_Mistral-7B-v0.3_bf16_r8.json"

    for p in (runs_path, summary_path, calib_path, base_path):
        assert p.exists(), f"Missing H12 Mistral artifact: {p}"

    expected_mistral_k = (
        32
        * 8
        * (
            2 * (4096 + 4096)  # q_proj, o_proj
            + 2 * (1024 + 4096)  # k_proj, v_proj
            + 3 * (14336 + 4096)  # gate_proj, up_proj, down_proj
        )
    )
    assert expected_mistral_k == 20_971_520

    rows = [
        json.loads(line)
        for line in runs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    h12_methods = (
        "lora_aslr",
        "depin_cfisher_ip_aslr",
        "rosa_hybrid_b8",
        "depin_cfisher_ip_b8",
    )
    assert len(rows) == 12, f"Expected 12 H12 trajectories (3 seeds x 4 methods), got {len(rows)}"

    seen_pairs: set[tuple[str, int]] = set()
    for rec in rows:
        m_name = str(rec["method"])
        assert rec["model_name"] == "mistralai/Mistral-7B-v0.3"
        assert int(rec["trainable_params_per_stage"]) == expected_mistral_k
        assert [int(sr["trainable_params"]) for sr in rec["stage_records"]] == [
            expected_mistral_k
        ] * 4
        expected_gran = "block8" if m_name.endswith("_b8") else "block16"
        assert rec.get("granularity") == expected_gran
        assert 0.0 <= float(rec["final_mmlu_acc"]) <= 1.0
        assert 0.0 <= float(rec["final_gsm8k_acc"]) <= 1.0
        seen_pairs.add((m_name, int(rec["seed"])))

    assert seen_pairs == {(m, s) for m in h12_methods for s in (0, 1, 2)}

    calib = json.loads(calib_path.read_text(encoding="utf-8"))["Mistral-7B-v0.3_bf16_r8"]
    expected_calib_keys = {
        "lora_aslr",
        "depin_cfisher_ip_aslr",
        "rosa_hybrid_b8_aslr",
        "depin_cfisher_ip_b8_aslr",
    }
    assert set(calib["best_lr"].keys()) == expected_calib_keys
    for ck in expected_calib_keys:
        assert set(calib["grid_scores"][ck].keys()) == {"1e-04", "3e-04", "1e-03", "3e-03"}
        for lr_str in ("1e-04", "3e-04", "1e-03", "3e-03"):
            assert "anchor_nll" in calib["grid_scores"][ck][lr_str]

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    track = summary["tracks"]["Mistral-7B-v0.3_bf16_r8"]
    for m in h12_methods:
        assert int(track["methods"][m]["n_seeds"]) == 3
        assert int(track["methods"][m]["trainable_params_per_stage"]) == expected_mistral_k

    for cand in ("depin_cfisher_ip_b8", "depin_cfisher_ip_aslr"):
        assert (
            track["methods"][cand]["final_avg_acc_mean"]
            > track["methods"]["lora_aslr"]["final_avg_acc_mean"]
        )
        assert track["paired_tests"][f"{cand}_vs_lora_aslr_avg_acc"]["p_ttest"] < 0.05
        assert (
            track["methods"][cand]["wiki_ppl_mean"] < track["methods"]["lora_aslr"]["wiki_ppl_mean"]
        )
        assert track["paired_tests"][f"{cand}_vs_lora_aslr_wiki_ppl"]["p_ttest"] < 0.05
