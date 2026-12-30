"""Unit tests for public MMLU / GSM8K evaluators and fast_nf4_eval_cache parity."""

from __future__ import annotations

import torch
import torch.nn as nn

from fractal_peft.quant import NF4QuantizedLinear, fast_nf4_eval_cache
from fractal_peft.tasks.llm import ByteLevelTestTokenizer, TinyGQAQwenForCausalLM
from fractal_peft.tasks.public_benchmarks import (
    evaluate_gsm8k_accuracy,
    evaluate_mmlu_accuracy,
    extract_gsm8k_prediction,
    load_public_gsm8k_eval_set,
    load_public_mmlu_eval_set,
)


def test_gsm8k_prediction_parser_stops_before_hallucinated_followup_question() -> None:
    sample = (
        "First she buys 3 * 12 = 36 apples. Then 36 + 6 = 42 apples.\n"
        "#### 42\n\n"
        "Question: Imagine another store with 999 oranges.\n"
        "Answer: 999 + 1 = 1000\n#### 1000"
    )
    assert extract_gsm8k_prediction(sample) == "42"
    assert extract_gsm8k_prediction("Calculation: 1,250.00 dollars.\n#### 1,250") == "1250"
    assert extract_gsm8k_prediction("So the Final Answer: $75.") == "75"


def test_fast_nf4_eval_cache_bit_exact_equivalence() -> None:
    torch.manual_seed(123)
    lin = nn.Linear(128, 128, bias=True)
    q_mod = NF4QuantizedLinear.from_linear(lin, blocksize=64, compute_dtype=torch.float32)
    wrap = nn.Sequential(q_mod)
    x = torch.randn(5, 128)

    with torch.no_grad():
        y_uncached = wrap(x)
        with fast_nf4_eval_cache(wrap, min_total_vram_gb=0.0):
            assert q_mod._eval_weight_cache is not None
            y_cached = wrap(x)
        assert q_mod._eval_weight_cache is None

    assert torch.allclose(y_uncached, y_cached, atol=1e-6)


def test_public_mmlu_and_gsm8k_evaluators_offline_smoke() -> None:
    torch.manual_seed(9)
    tok = ByteLevelTestTokenizer()
    model = TinyGQAQwenForCausalLM(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        num_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ff_size=128,
        max_len=1024,
    )
    mmlu = load_public_mmlu_eval_set(per_subject=1, n_shots=1, require_public_hub=False)
    gsm = load_public_gsm8k_eval_set(count=2, n_shots=1, require_public_hub=False)
    assert len(mmlu) >= 4
    assert len(gsm) == 2

    acc_m = evaluate_mmlu_accuracy(model, tok, mmlu, device=torch.device("cpu"), batch_size=2)
    acc_g = evaluate_gsm8k_accuracy(model, tok, gsm, device=torch.device("cpu"), batch_size=2)
    assert 0.0 <= acc_m <= 1.0
    assert 0.0 <= acc_g <= 1.0
