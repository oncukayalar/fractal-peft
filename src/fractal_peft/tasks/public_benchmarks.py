"""Official Public LLM Retention Benchmarks: 5-Shot MMLU (`cais/mmlu`) & 4-Shot GSM8K (`openai/gsm8k`).

Follows standard EleutherAI `lm-evaluation-harness` formatting for base Causal LMs:
  1. MMLU (Hendrycks et al., ICLR 2021): Stratified 10-subject held-out `test` split (200 questions
     by default) with official 5-shot `dev`-split exemplars per subject, scored via next-token
     log-probability over `{A, B, C, D}` choices.
  2. GSM8K (Cobbe et al., 2021): Held-out `test` split (100 problems by default) with 4 fixed
     `train`-split Chain-of-Thought exemplars (`#### <answer>`), decoded via batched KV-cached
     greedy generation with `\nQuestion:` early stopping so base LMs terminate cleanly after
     answering the target problem.

Author: Öncü Kayalar
Foundational Physics: Öncü Kayalar and Ayşe Erzan, Phys. Rev. E 60(6), 7600-7603 (1999).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

from fractal_peft.tasks.llm import TinyGQAQwenForCausalLM

MMLU_STRATIFIED_SUBJECTS: tuple[str, ...] = (
    "abstract_algebra",
    "college_computer_science",
    "college_medicine",
    "college_physics",
    "econometrics",
    "formal_logic",
    "high_school_mathematics",
    "jurisprudence",
    "machine_learning",
    "world_religions",
)

CHOICE_LETTERS: tuple[str, str, str, str] = ("A", "B", "C", "D")


@dataclass(frozen=True)
class MMLUItem:
    subject: str
    prompt: str
    answer_idx: int  # 0..3 corresponding to A..D


@dataclass(frozen=True)
class GSM8KItem:
    prompt: str
    expected_answer: str  # normalized numeric string


def _format_mmlu_question(question: str, choices: list[str], answer_idx: int | None = None) -> str:
    lines = [f"Question: {question.strip()}"]
    for idx, letter in enumerate(CHOICE_LETTERS):
        lines.append(f"{letter}. {choices[idx].strip()}")
    if answer_idx is None:
        lines.append("Answer:")
    else:
        lines.append(f"Answer: {CHOICE_LETTERS[answer_idx]}")
    return "\n".join(lines)


def load_public_mmlu_eval_set(
    per_subject: int = 20,
    n_shots: int = 5,
    seed: int = 42,
    require_public_hub: bool = True,
) -> list[MMLUItem]:
    """Load official `cais/mmlu` 5-shot evaluation items stratified across 10 diverse subjects."""
    try:
        if not require_public_hub:
            raise RuntimeError("offline_fallback_requested")
        from datasets import load_dataset

        items: list[MMLUItem] = []
        for s_idx, subj in enumerate(MMLU_STRATIFIED_SUBJECTS):
            dev_ds = load_dataset("cais/mmlu", subj, split="dev")
            test_ds = load_dataset("cais/mmlu", subj, split="test")

            subj_pretty = subj.replace("_", " ")
            header = f"The following are multiple choice questions (with answers) about {subj_pretty}.\n\n"
            shot_blocks: list[str] = []
            for i in range(min(n_shots, len(dev_ds))):
                row = dev_ds[i]
                shot_blocks.append(
                    _format_mmlu_question(
                        str(row["question"]),
                        [str(c) for c in row["choices"]],
                        int(row["answer"]),
                    )
                )
            prefix = header + ("\n\n".join(shot_blocks) + "\n\n" if shot_blocks else "")

            n_test = len(test_ds)
            take = min(per_subject, n_test)
            rng = np.random.default_rng(seed + 313 * (s_idx + 1))
            chosen_idx = sorted(int(i) for i in rng.choice(n_test, size=take, replace=False))
            for i in chosen_idx:
                row = test_ds[i]
                q_block = _format_mmlu_question(
                    str(row["question"]),
                    [str(c) for c in row["choices"]],
                    answer_idx=None,
                )
                items.append(
                    MMLUItem(
                        subject=subj,
                        prompt=prefix + q_block,
                        answer_idx=int(row["answer"]),
                    )
                )
        if items:
            return items
    except Exception as exc:
        if require_public_hub:
            raise RuntimeError(
                f"Failed to load official public `cais/mmlu` dataset: {exc}"
            ) from exc

    # Strictly offline unit-test fallback when require_public_hub=False
    fallback_raw = (
        (
            "college_physics",
            "What is the SI unit of magnetic flux?",
            ["Tesla", "Weber", "Henry", "Gauss"],
            1,
        ),
        (
            "college_computer_science",
            "Average lookup complexity of a balanced binary search tree?",
            ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
            1,
        ),
        ("abstract_algebra", "Order of the symmetric group S_4?", ["12", "16", "24", "48"], 2),
        (
            "machine_learning",
            "Which divergence is minimized by maximum likelihood estimation?",
            ["KL(p_data || p_model)", "KL(p_model || p_data)", "Wasserstein-1", "Hellinger"],
            0,
        ),
    )
    out_fb: list[MMLUItem] = []
    for subj, q, ch, ans in fallback_raw:
        out_fb.append(
            MMLUItem(
                subject=subj,
                prompt=f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
                + _format_mmlu_question(q, list(ch), answer_idx=None),
                answer_idx=ans,
            )
        )
    return out_fb


_GSM8K_ANS_RE = re.compile(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)")
_FALLBACK_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def normalize_gsm8k_number(raw: str) -> str:
    cleaned = raw.replace(",", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    if cleaned in ("", "-"):
        return ""
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return str(val)
    except ValueError:
        return cleaned


def extract_gsm8k_prediction(generated_text: str) -> str:
    """Extract predicted numeric answer from 4-shot GSM8K generation before any next `Question:`."""
    # Truncate before any hallucinated follow-up few-shot turn
    answer_part = generated_text.split("\nQuestion:")[0].split("\n\nQuestion:")[0].strip()
    m = _GSM8K_ANS_RE.search(answer_part)
    if m is not None:
        return normalize_gsm8k_number(m.group(1))
    # Secondary check for `Final Answer: <num>` or `answer is <num>`
    m_fin = re.search(
        r"(?:Final Answer|answer is)[:\s]*\$?\s*(-?[\d,]+(?:\.\d+)?)",
        answer_part,
        flags=re.IGNORECASE,
    )
    if m_fin is not None:
        return normalize_gsm8k_number(m_fin.group(1))
    nums = _FALLBACK_NUM_RE.findall(answer_part)
    return normalize_gsm8k_number(nums[-1]) if nums else ""


def load_public_gsm8k_eval_set(
    count: int = 100,
    n_shots: int = 4,
    seed: int = 42,
    require_public_hub: bool = True,
) -> list[GSM8KItem]:
    """Load official `openai/gsm8k` (`main`) held-out test set with 4 `train`-split CoT exemplars."""
    try:
        if not require_public_hub:
            raise RuntimeError("offline_fallback_requested")
        from datasets import load_dataset

        train_ds = load_dataset("openai/gsm8k", "main", split="train")
        test_ds = load_dataset("openai/gsm8k", "main", split="test")

        shots: list[str] = []
        for i in range(min(n_shots, len(train_ds))):
            row = train_ds[i]
            shots.append(
                f"Question: {str(row['question']).strip()}\nAnswer: {str(row['answer']).strip()}"
            )
        prefix = "\n\n".join(shots) + "\n\n" if shots else ""

        n_test = len(test_ds)
        take = min(count, n_test)
        rng = np.random.default_rng(seed + 8087)
        chosen_idx = sorted(int(i) for i in rng.choice(n_test, size=take, replace=False))
        items: list[GSM8KItem] = []
        for i in chosen_idx:
            row = test_ds[i]
            ans_str = str(row["answer"])
            m = _GSM8K_ANS_RE.search(ans_str)
            if m is None:
                continue
            items.append(
                GSM8KItem(
                    prompt=prefix + f"Question: {str(row['question']).strip()}\nAnswer:",
                    expected_answer=normalize_gsm8k_number(m.group(1)),
                )
            )
        if items:
            return items
    except Exception as exc:
        if require_public_hub:
            raise RuntimeError(
                f"Failed to load official public `openai/gsm8k` dataset: {exc}"
            ) from exc

    # Strictly offline unit-test fallback when require_public_hub=False
    shot = (
        "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many "
        "clips in May. How many clips did Natalia sell altogether in April and May?\n"
        "Answer: Natalia sold 48/2 = 24 clips in May. Natalia sold 48+24 = 72 clips altogether.\n#### 72\n\n"
    )
    return [
        GSM8KItem(
            prompt=shot
            + "Question: A shelf holds 15 books on top and 27 books below. Total books?\nAnswer:",
            expected_answer="42",
        ),
        GSM8KItem(
            prompt=shot
            + "Question: 9 boxes each contain 6 sensors, and 5 are spare. Total sensors?\nAnswer:",
            expected_answer="59",
        ),
    ]


@torch.no_grad()
def evaluate_mmlu_accuracy(
    model: nn.Module,
    tokenizer: Any,
    items: list[MMLUItem],
    device: torch.device,
    batch_size: int = 4,
    max_prompt_tokens: int = 1024,
) -> float:
    """Evaluate 4-choice MMLU accuracy via next-token log-probabilities over `{A, B, C, D}`."""
    if not items:
        return 0.0
    was_training = model.training
    model.eval()
    pad_id = int(tokenizer.pad_token_id)

    sp_ids = [
        int(tokenizer.encode(" " + ch, add_special_tokens=False)[-1]) for ch in CHOICE_LETTERS
    ]
    raw_ids = [int(tokenizer.encode(ch, add_special_tokens=False)[-1]) for ch in CHOICE_LETTERS]

    correct = 0
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        encoded = [
            list(tokenizer.encode(it.prompt, add_special_tokens=False))[-max_prompt_tokens:]
            for it in chunk
        ]
        bsz = len(encoded)
        max_len = max(len(seq) for seq in encoded)

        # Left-pad so index -1 is always the final `Answer:` token for every item
        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(encoded):
            inp[i, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[i, max_len - len(seq) :] = 1

        base_m = model.base_model if hasattr(model, "base_model") else model
        fwd_kwargs: dict[str, Any] = {"input_ids": inp, "attention_mask": mask}
        if hasattr(base_m, "generate") and not isinstance(base_m, TinyGQAQwenForCausalLM):
            fwd_kwargs["logits_to_keep"] = 1
        out = model(**fwd_kwargs)
        logits_last = (out.logits if hasattr(out, "logits") else out)[:, -1, :].to(torch.float32)
        log_probs = F.log_softmax(logits_last, dim=-1)

        choice_scores: list[torch.Tensor] = []
        for c_idx in range(4):
            sid = sp_ids[c_idx]
            rid = raw_ids[c_idx]
            if sid == rid:
                choice_scores.append(log_probs[:, sid])
            else:
                choice_scores.append(torch.logaddexp(log_probs[:, sid], log_probs[:, rid]))
        scores_mat = torch.stack(choice_scores, dim=-1)  # (bsz, 4)
        preds = torch.argmax(scores_mat, dim=-1).cpu().tolist()
        for pred_idx, it in zip(preds, chunk, strict=True):
            if int(pred_idx) == int(it.answer_idx):
                correct += 1

    if was_training:
        model.train()
    return float(correct) / float(len(items))


class _NextQuestionStopCriteria(StoppingCriteria):
    """Stop batched GSM8K decoding once every sequence has emitted EOS, `#### <ans>\n`, or `\nQuestion:`."""

    def __init__(self, prompt_len: int, tokenizer: Any) -> None:
        super().__init__()
        self.prompt_len = int(prompt_len)
        self.tokenizer = tokenizer
        self.eos_id = (
            int(tokenizer.eos_token_id)
            if getattr(tokenizer, "eos_token_id", None) is not None
            else -1
        )

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any
    ) -> bool:
        if input_ids.shape[1] - self.prompt_len < 12:
            return False
        # Check every sample in batch; stop early only when ALL samples have completed their answer
        for i in range(input_ids.shape[0]):
            gen_slice = input_ids[i, self.prompt_len :]
            if self.eos_id >= 0 and bool((gen_slice == self.eos_id).any().item()):
                continue
            gen_txt = self.tokenizer.decode(gen_slice, skip_special_tokens=True)
            if "\nQuestion:" in gen_txt:
                continue
            m = _GSM8K_ANS_RE.search(gen_txt)
            if m is not None and "\n" in gen_txt[m.end() :]:
                continue
            return False
        return True


@torch.no_grad()
def evaluate_gsm8k_accuracy(
    model: nn.Module,
    tokenizer: Any,
    items: list[GSM8KItem],
    device: torch.device,
    batch_size: int = 25,
    max_new_tokens: int = 192,
) -> float:
    """Evaluate 4-shot GSM8K exact numeric accuracy using KV-cached greedy decoding."""
    if not items:
        return 0.0
    was_training = model.training
    model.eval()
    gen_model = (
        model.base_model
        if hasattr(model, "base_model") and hasattr(model.base_model, "generate")
        else model
    )
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    use_hf_gen = hasattr(gen_model, "generate") and not isinstance(
        gen_model, TinyGQAQwenForCausalLM
    )

    correct = 0
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        encoded = [list(tokenizer.encode(it.prompt, add_special_tokens=False)) for it in chunk]
        bsz = len(encoded)
        max_p = max(len(seq) for seq in encoded)

        cur_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
        cur_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
        for i, seq in enumerate(encoded):
            cur_ids[i, max_p - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
            cur_mask[i, max_p - len(seq) :] = 1

        if use_hf_gen:
            was_cache = getattr(gen_model.config, "use_cache", False)
            gen_model.config.use_cache = True
            stopper = StoppingCriteriaList([_NextQuestionStopCriteria(max_p, tokenizer)])
            try:
                out_ids = gen_model.generate(
                    input_ids=cur_ids,
                    attention_mask=cur_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    stopping_criteria=stopper,
                )
            finally:
                gen_model.config.use_cache = was_cache
            new_part = out_ids[:, max_p:]
            preds = [tokenizer.decode(new_part[i], skip_special_tokens=True) for i in range(bsz)]
        else:
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            gen_tokens: list[torch.Tensor] = []
            for _ in range(min(max_new_tokens, 32)):
                logits = gen_model(input_ids=cur_ids, attention_mask=cur_mask).logits[:, -1, :]
                next_tok = torch.argmax(logits, dim=-1).to(device)
                next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
                gen_tokens.append(next_tok)
                finished = finished | (next_tok == eos_id)
                cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
                cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(1)], dim=1)
                if bool(torch.all(finished)):
                    break
            stacked = (
                torch.stack(gen_tokens, dim=1)
                if gen_tokens
                else torch.empty((bsz, 0), dtype=torch.long)
            )
            preds = [tokenizer.decode(stacked[i], skip_special_tokens=True) for i in range(bsz)]

        for pred_txt, it in zip(preds, chunk, strict=True):
            if extract_gsm8k_prediction(pred_txt) == it.expected_answer:
                correct += 1

    if was_training:
        model.train()
    return float(correct) / float(len(items))


__all__ = [
    "CHOICE_LETTERS",
    "GSM8KItem",
    "MMLUItem",
    "MMLU_STRATIFIED_SUBJECTS",
    "evaluate_gsm8k_accuracy",
    "evaluate_mmlu_accuracy",
    "extract_gsm8k_prediction",
    "load_public_gsm8k_eval_set",
    "load_public_mmlu_eval_set",
    "normalize_gsm8k_number",
]
