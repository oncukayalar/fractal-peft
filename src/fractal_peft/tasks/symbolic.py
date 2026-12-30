"""Domain 3: Compositional modular-sequence routing benchmark for Causal Transformer."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fractal_peft.adapters import (
    ALL_METHODS,
    CONTRASTIVE_METHODS,
    DEPIN_METHODS,
    GRANULARITIES,
    HybridLoRASparseLinear,
    LoRALinear,
    SparseMaskLinear,
    compute_target_k,
    inject_adapters,
    thermal_depin_adapters,
)
from fractal_peft.fisher import compute_empirical_fisher, compute_fisher_and_grad_orderings
from fractal_peft.metrics import effective_rank, forgetting_metrics, singular_spectrum
from fractal_peft.ordering import OrderedAxisCache
from fractal_peft.tasks import TaskRunResult

P_MOD: int = 19
OP_TOKENS: tuple[int, int, int, int] = (19, 20, 21, 22)
SEP_TOKEN: int = 23
VOCAB_SIZE: int = 24
SEQ_LEN: int = 7

PARTITION_SEED: int = 42
PRETRAIN_TRIPLES_COUNT: int = 3_600
PRETRAIN_VAL_TRIPLES_COUNT: int = 400
FT_TRAIN_TRIPLES_COUNT: int = 512
FT_VAL_TRIPLES_COUNT: int = 256
TEST_NEW_TRIPLES_COUNT: int = 1_024
TEST_SIBLING_TRIPLES_COUNT: int = 1_024


@dataclass(frozen=True)
class SymbolicSplits:
    """Strictly disjoint `(x, y, z)` triple partitions in `{0..18}^3`."""

    pretrain: np.ndarray
    pretrain_val: np.ndarray
    ft_train: np.ndarray
    ft_val: np.ndarray
    test_new: np.ndarray
    test_sibling: np.ndarray


def _encode_triples(triples: np.ndarray) -> np.ndarray:
    t = np.asarray(triples, dtype=np.int64)
    return t[:, 0] * (P_MOD * P_MOD) + t[:, 1] * P_MOD + t[:, 2]


def _decode_triples(indices: np.ndarray) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    x = idx // (P_MOD * P_MOD)
    rem = idx % (P_MOD * P_MOD)
    y = rem // P_MOD
    z = rem % P_MOD
    return np.stack([x, y, z], axis=1)


def verify_splits_disjoint(splits: SymbolicSplits) -> None:
    """Assert pairwise disjointness and exact cardinalities across all partitions."""
    parts = {
        "pretrain": (splits.pretrain, PRETRAIN_TRIPLES_COUNT),
        "pretrain_val": (splits.pretrain_val, PRETRAIN_VAL_TRIPLES_COUNT),
        "ft_train": (splits.ft_train, FT_TRAIN_TRIPLES_COUNT),
        "ft_val": (splits.ft_val, FT_VAL_TRIPLES_COUNT),
        "test_new": (splits.test_new, TEST_NEW_TRIPLES_COUNT),
        "test_sibling": (splits.test_sibling, TEST_SIBLING_TRIPLES_COUNT),
    }
    encoded: list[np.ndarray] = []
    for name, (arr, expected_len) in parts.items():
        if arr.shape != (expected_len, 3):
            raise AssertionError(f"{name} shape {arr.shape} != {(expected_len, 3)}")
        if np.any(arr < 0) or np.any(arr >= P_MOD):
            raise AssertionError(f"{name} contains out-of-range residues")
        codes = _encode_triples(arr)
        if np.unique(codes).size != expected_len:
            raise AssertionError(f"{name} contains duplicate triples")
        encoded.append(codes)

    all_codes = np.concatenate(encoded)
    if np.unique(all_codes).size != all_codes.size:
        raise AssertionError("Triple partitions are not pairwise disjoint")


def build_symbolic_splits(partition_seed: int = PARTITION_SEED) -> SymbolicSplits:
    """Deterministically partition `{0..18}^3` into strictly disjoint triple splits."""
    total_triples = P_MOD**3
    needed = (
        PRETRAIN_TRIPLES_COUNT
        + PRETRAIN_VAL_TRIPLES_COUNT
        + FT_TRAIN_TRIPLES_COUNT
        + FT_VAL_TRIPLES_COUNT
        + TEST_NEW_TRIPLES_COUNT
        + TEST_SIBLING_TRIPLES_COUNT
    )
    if needed > total_triples:
        raise ValueError(f"Requested {needed} triples > total {total_triples}")

    rng = np.random.default_rng(partition_seed)
    perm = rng.permutation(total_triples)

    offsets = [
        PRETRAIN_TRIPLES_COUNT,
        PRETRAIN_VAL_TRIPLES_COUNT,
        FT_TRAIN_TRIPLES_COUNT,
        FT_VAL_TRIPLES_COUNT,
        TEST_NEW_TRIPLES_COUNT,
        TEST_SIBLING_TRIPLES_COUNT,
    ]
    slices: list[np.ndarray] = []
    cursor = 0
    for count in offsets:
        slices.append(_decode_triples(perm[cursor : cursor + count]))
        cursor += count

    splits = SymbolicSplits(
        pretrain=slices[0],
        pretrain_val=slices[1],
        ft_train=slices[2],
        ft_val=slices[3],
        test_new=slices[4],
        test_sibling=slices[5],
    )
    verify_splits_disjoint(splits)
    return splits


def compute_mid_ans(
    op_idx: int,
    x: np.ndarray | int,
    y: np.ndarray | int,
    z: np.ndarray | int,
    shifted: bool = False,
) -> tuple[np.ndarray | int, np.ndarray | int]:
    """Evaluate 2-step compositional routing rule mod P_MOD for `op_idx in {0,1,2,3}`."""
    if op_idx == 0:
        if shifted:
            mid = (2 * x + 3 * y) % P_MOD
            ans = (mid + 2 * z) % P_MOD
        else:
            mid = (x + 2 * y) % P_MOD
            ans = (mid * z) % P_MOD
        return mid, ans
    if shifted:
        raise ValueError(f"Only OP_0 shifts during fine-tuning, got op_idx={op_idx}")
    if op_idx == 1:
        mid = (2 * x + y) % P_MOD
        ans = (mid + 3 * z) % P_MOD
        return mid, ans
    if op_idx == 2:
        mid = (x * y + 1) % P_MOD
        ans = (mid + z * z) % P_MOD
        return mid, ans
    if op_idx == 3:
        mid = (3 * x - y) % P_MOD
        ans = (mid * (z + 1)) % P_MOD
        return mid, ans
    raise ValueError(f"op_idx must be in {{0, 1, 2, 3}}, got {op_idx}")


def make_sequences(
    triples: np.ndarray,
    op_indices: Sequence[int],
    shifted_op0: bool = False,
) -> torch.Tensor:
    """Build length-7 token sequences `[OP, x, y, z, SEP, mid, ans]`."""
    t = np.asarray(triples, dtype=np.int64)
    x, y, z = t[:, 0], t[:, 1], t[:, 2]
    sep_col = np.full(t.shape[0], SEP_TOKEN, dtype=np.int64)

    blocks: list[np.ndarray] = []
    for op_idx in op_indices:
        mid, ans = compute_mid_ans(op_idx, x, y, z, shifted=(shifted_op0 and op_idx == 0))
        op_col = np.full(t.shape[0], OP_TOKENS[op_idx], dtype=np.int64)
        seq = np.stack([op_col, x, y, z, sep_col, mid, ans], axis=1)
        blocks.append(seq)
    combined = np.concatenate(blocks, axis=0)
    return torch.from_numpy(combined).to(dtype=torch.long)


class SymbolicMLP(nn.Module):
    """Feed-forward block with exact fc1/fc2 linear names."""

    def __init__(self, d_model: int = 256, d_ff: int = 1024) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class CausalTransformerBlock(nn.Module):
    """Pre-LayerNorm causal self-attention + MLP block."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 1024,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = SymbolicMLP(d_model=d_model, d_ff=d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.out_proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class CausalSymbolicTransformer(nn.Module):
    """4-layer Causal Transformer (`d_model=256`, `n_heads=4`, `d_ff=1024`) for mod-P routing."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 8,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff)
                for _ in range(n_layers)
            ]
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2 * self.n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for block in self.blocks:
            assert isinstance(block, CausalTransformerBlock)
            nn.init.normal_(block.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0, std=resid_std)

    def target_layer_names(self) -> list[str]:
        """Return the 16 target linear layer names across the 4 transformer blocks."""
        names: list[str] = []
        for idx in range(self.n_layers):
            names.extend(
                [
                    f"blocks.{idx}.qkv",
                    f"blocks.{idx}.out_proj",
                    f"blocks.{idx}.mlp.fc1",
                    f"blocks.{idx}.mlp.fc2",
                ]
            )
        return names

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} > max_seq_len={self.max_seq_len}")
        pos = torch.arange(seq_len, device=idx.device, dtype=torch.long)
        h = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)
        for block in self.blocks:
            h = block(h)
        h = self.norm_f(h)
        return self.lm_head(h)


def _resolve_device(device: str | torch.device) -> torch.device:
    req = torch.device(device)
    if req.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return req


def _symbolic_loss_fn(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy specifically on predicted positions (`mid` and `ans`)."""
    logits = model(batch[:, :-1])
    pred_logits = logits[:, 4:6, :]
    targets = batch[:, 5:7]
    return F.cross_entropy(pred_logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))


@torch.no_grad()
def evaluate_symbolic(
    model: nn.Module,
    tokens: torch.Tensor,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Autoregressively evaluate `mid` and `ans` exact-match accuracy and teacher-forced loss."""
    was_training = model.training
    model.eval()

    total_count = 0
    mid_hits = 0
    ans_hits = 0
    joint_hits = 0
    total_ce = 0.0

    per_op_counts: dict[int, int] = {}
    per_op_mid: dict[int, int] = {}
    per_op_ans: dict[int, int] = {}
    per_op_joint: dict[int, int] = {}

    n = int(tokens.shape[0])
    for start in range(0, n, batch_size):
        batch = tokens[start : start + batch_size].to(device)
        prefix5 = batch[:, :5]
        mid_logits = model(prefix5)[:, -1, :]
        pred_mid = mid_logits.argmax(dim=-1)

        prefix6 = torch.cat([prefix5, pred_mid.unsqueeze(1)], dim=1)
        ans_logits = model(prefix6)[:, -1, :]
        pred_ans = ans_logits.argmax(dim=-1)

        true_mid = batch[:, 5]
        true_ans = batch[:, 6]
        mid_ok = pred_mid == true_mid
        ans_ok = pred_ans == true_ans
        joint_ok = mid_ok & ans_ok

        tf_logits = model(batch[:, :-1])[:, 4:6, :]
        ce_sum = F.cross_entropy(
            tf_logits.reshape(-1, VOCAB_SIZE),
            batch[:, 5:7].reshape(-1),
            reduction="sum",
        )

        bsz = int(batch.shape[0])
        total_count += bsz
        mid_hits += int(mid_ok.sum().item())
        ans_hits += int(ans_ok.sum().item())
        joint_hits += int(joint_ok.sum().item())
        total_ce += float(ce_sum.item())

        ops = batch[:, 0]
        for op_idx, op_tok in enumerate(OP_TOKENS):
            mask = ops == op_tok
            cnt = int(mask.sum().item())
            if cnt > 0:
                per_op_counts[op_idx] = per_op_counts.get(op_idx, 0) + cnt
                per_op_mid[op_idx] = per_op_mid.get(op_idx, 0) + int(mid_ok[mask].sum().item())
                per_op_ans[op_idx] = per_op_ans.get(op_idx, 0) + int(ans_ok[mask].sum().item())
                per_op_joint[op_idx] = per_op_joint.get(op_idx, 0) + int(
                    joint_ok[mask].sum().item()
                )

    model.train(was_training)

    per_op: dict[str, dict[str, float | int]] = {}
    for op_idx, cnt in sorted(per_op_counts.items()):
        per_op[f"OP_{op_idx}"] = {
            "count": cnt,
            "mid_acc": per_op_mid[op_idx] / float(cnt),
            "ans_acc": per_op_ans[op_idx] / float(cnt),
            "joint_acc": per_op_joint[op_idx] / float(cnt),
        }

    return {
        "count": total_count,
        "mid_acc": mid_hits / float(max(1, total_count)),
        "ans_acc": ans_hits / float(max(1, total_count)),
        "joint_acc": joint_hits / float(max(1, total_count)),
        "loss": total_ce / float(max(1, 2 * total_count)),
        "per_op": per_op,
    }


def ensure_symbolic_base(
    cache_dir: str | Path = "checkpoints/symbolic",
    device: str | torch.device = "cuda",
    force_retrain: bool = False,
    max_epochs: int = 360,
    batch_size: int = 512,
    lr: float = 1e-3,
    min_val_acc: float = 0.995,
) -> dict[str, Any]:
    """Ensure cached pretrained `CausalSymbolicTransformer` exists and meets >=99.5% val accuracy."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = cache_path / "base_model.pt"

    if ckpt_path.exists() and not force_retrain:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_vocab = int(payload.get("model_config", {}).get("vocab_size", -1))
        per_op = payload.get("pretrain_val_metrics", {}).get("per_op", {})
        all_ok = (
            cfg_vocab == VOCAB_SIZE
            and len(per_op) == 4
            and all(
                float(per_op[f"OP_{i}"]["ans_acc"]) >= min_val_acc
                and float(per_op[f"OP_{i}"]["joint_acc"]) >= min_val_acc
                for i in range(4)
            )
        )
        if all_ok:
            return {
                "checkpoint_path": str(ckpt_path),
                "pretrain_val_metrics": payload["pretrain_val_metrics"],
                "pre_sibling_metrics": payload["pre_sibling_metrics"],
                "pre_sibling_acc": float(payload["pre_sibling_acc"]),
                "pre_sibling_joint_acc": float(payload["pre_sibling_joint_acc"]),
                "epochs_trained": int(payload["epochs_trained"]),
                "cached": True,
            }

    resolved_device = _resolve_device(device)
    splits = build_symbolic_splits(partition_seed=PARTITION_SEED)
    train_tokens = make_sequences(splits.pretrain, (0, 1, 2, 3), shifted_op0=False).to(
        resolved_device
    )
    val_tokens = make_sequences(splits.pretrain_val, (0, 1, 2, 3), shifted_op0=False).to(
        resolved_device
    )
    sibling_tokens = make_sequences(splits.test_sibling, (1, 2, 3), shifted_op0=False).to(
        resolved_device
    )

    torch.manual_seed(PARTITION_SEED)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(PARTITION_SEED)

    model = CausalSymbolicTransformer().to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.98))
    hold_epochs = max(1, max_epochs // 2)

    def _lr_lambda(ep: int) -> float:
        if ep < hold_epochs:
            return 1.0
        progress = min(1.0, (ep - hold_epochs) / float(max(1, max_epochs - hold_epochs)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    n_train = int(train_tokens.shape[0])
    gen = torch.Generator(device=resolved_device).manual_seed(PARTITION_SEED)
    best_val_metrics: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_min_op_acc = -1.0
    epochs_trained = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=resolved_device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            batch = train_tokens[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = _symbolic_loss_fn(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        epochs_trained = epoch

        if epoch % 10 == 0 or epoch >= 150:
            val_metrics = evaluate_symbolic(model, val_tokens, device=resolved_device)
            per_op = val_metrics["per_op"]
            min_op_joint = min(float(per_op[f"OP_{i}"]["joint_acc"]) for i in range(4))
            min_op_ans = min(float(per_op[f"OP_{i}"]["ans_acc"]) for i in range(4))
            min_op = min(min_op_joint, min_op_ans)

            if min_op > best_min_op_acc:
                best_min_op_acc = min_op
                best_val_metrics = val_metrics
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if min_op >= min_val_acc and epoch >= 20:
                break

    assert best_state is not None and best_val_metrics is not None
    if best_min_op_acc < min_val_acc:
        raise RuntimeError(
            f"Symbolic pretraining reached min_op_acc={best_min_op_acc:.4f} < {min_val_acc:.4f} "
            f"after {epochs_trained} epochs (per_op={best_val_metrics['per_op']})"
        )

    model.load_state_dict({k: v.to(resolved_device) for k, v in best_state.items()})
    sibling_metrics = evaluate_symbolic(model, sibling_tokens, device=resolved_device)

    payload = {
        "model_state_dict": best_state,
        "model_config": {
            "vocab_size": VOCAB_SIZE,
            "d_model": 256,
            "n_heads": 4,
            "n_layers": 4,
            "d_ff": 1024,
            "max_seq_len": 8,
        },
        "partition_seed": PARTITION_SEED,
        "pretrain_val_metrics": best_val_metrics,
        "pre_sibling_metrics": sibling_metrics,
        "pre_sibling_acc": float(sibling_metrics["ans_acc"]),
        "pre_sibling_joint_acc": float(sibling_metrics["joint_acc"]),
        "epochs_trained": epochs_trained,
    }
    torch.save(payload, ckpt_path)

    return {
        "checkpoint_path": str(ckpt_path),
        "pretrain_val_metrics": best_val_metrics,
        "pre_sibling_metrics": sibling_metrics,
        "pre_sibling_acc": float(sibling_metrics["ans_acc"]),
        "pre_sibling_joint_acc": float(sibling_metrics["joint_acc"]),
        "epochs_trained": epochs_trained,
        "cached": False,
    }


def _collect_delta_weights(
    model: nn.Module,
    target_names: list[str],
    method: str,
    base_weights: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    named = dict(model.named_modules())
    deltas: dict[str, torch.Tensor] = {}
    for name in target_names:
        mod = named[name]
        if isinstance(mod, (LoRALinear, SparseMaskLinear, HybridLoRASparseLinear)):
            deltas[name] = mod.delta_weight().detach()
        elif method == "full_ft" and isinstance(mod, nn.Linear) and base_weights is not None:
            deltas[name] = (mod.weight.detach().cpu() - base_weights[name]).to(torch.float32)
    return deltas


def _summarize_singular_spectra(deltas: dict[str, torch.Tensor]) -> dict[str, Any]:
    eranks: list[float] = []
    top1_energy: list[float] = []
    top8_energy: list[float] = []
    top32_energy: list[float] = []
    mean_top16_sv = np.zeros(16, dtype=np.float64)

    for dw in deltas.values():
        eranks.append(effective_rank(dw))
        s = singular_spectrum(dw)
        s_sq = s * s
        total_sq = float(np.sum(s_sq))
        if total_sq > 1e-18:
            top1_energy.append(float(s_sq[:1].sum() / total_sq))
            top8_energy.append(float(s_sq[:8].sum() / total_sq))
            top32_energy.append(float(s_sq[:32].sum() / total_sq))
        else:
            top1_energy.append(0.0)
            top8_energy.append(0.0)
            top32_energy.append(0.0)
        k = min(16, s.size)
        mean_top16_sv[:k] += s[:k]

    n_layers = max(1, len(deltas))
    mean_top16_sv /= float(n_layers)

    return {
        "mean_erank": float(np.mean(eranks)) if eranks else 0.0,
        "min_erank": float(np.min(eranks)) if eranks else 0.0,
        "max_erank": float(np.max(eranks)) if eranks else 0.0,
        "top1_energy_frac": float(np.mean(top1_energy)) if top1_energy else 0.0,
        "top8_energy_frac": float(np.mean(top8_energy)) if top8_energy else 0.0,
        "top32_energy_frac": float(np.mean(top32_energy)) if top32_energy else 0.0,
        "mean_top16_singular_values": [float(v) for v in mean_top16_sv],
    }


def run_symbolic_experiment(
    method: str,
    rank: int = 8,
    granularity: str = "element",
    inertia_force: float = 4.2,
    lr: float = 1e-3,
    seed: int = 0,
    split: str = "test",
    cache_dir: str | Path = "checkpoints/symbolic",
    epochs: int = 40,
    batch_size: int = 64,
    device: str | torch.device = "cuda",
    ordering_cache: OrderedAxisCache | None = None,
) -> TaskRunResult:
    """Run one symbolic compositional-routing fine-tuning experiment and return metrics."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {ALL_METHODS}")
    if granularity not in GRANULARITIES:
        raise ValueError(f"Unknown granularity {granularity!r}; expected one of {GRANULARITIES}")
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    t0 = time.perf_counter()
    resolved_device = _resolve_device(device)

    torch.manual_seed(seed)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    splits = build_symbolic_splits(partition_seed=PARTITION_SEED)
    ckpt_info = ensure_symbolic_base(cache_dir=cache_dir, device=resolved_device)
    payload = torch.load(ckpt_info["checkpoint_path"], map_location="cpu", weights_only=False)

    model = CausalSymbolicTransformer(**payload["model_config"]).to(resolved_device)
    model.load_state_dict(
        {k: v.to(resolved_device) for k, v in payload["model_state_dict"].items()}
    )
    target_names = model.target_layer_names()

    base_weights: dict[str, torch.Tensor] | None = None
    if method == "full_ft":
        named = dict(model.named_modules())
        base_weights = {name: named[name].weight.detach().cpu().clone() for name in target_names}

    ft_train_tokens = make_sequences(splits.ft_train, (0,), shifted_op0=True)
    fisher_dict: dict[str, np.ndarray] | None = None
    prior_fisher_dict: dict[str, np.ndarray] | None = None
    grad_ordering_dict: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if method in ("fisher_topk", "fisher_ip") or method in CONTRASTIVE_METHODS:
        half = ft_train_tokens.shape[0] // 2
        fisher_batches = [
            ft_train_tokens[:half].to(resolved_device),
            ft_train_tokens[half:].to(resolved_device),
        ]
        fisher_dict = compute_empirical_fisher(
            model=model,
            target_names=target_names,
            batches=fisher_batches,
            loss_fn=_symbolic_loss_fn,
            device=resolved_device,
            num_batches=2,
        )
    if method in CONTRASTIVE_METHODS:
        # EWC-style static prior Fisher computed on pretrain split (zero replay during fine-tuning,
        # strictly disjoint from ft_val, test_new, and test_sibling).
        prior_tokens = make_sequences(splits.pretrain[:256], (0, 1, 2, 3), shifted_op0=False)
        p_half = prior_tokens.shape[0] // 2
        prior_batches = [
            prior_tokens[:p_half].to(resolved_device),
            prior_tokens[p_half:].to(resolved_device),
        ]
        prior_fisher_dict = compute_empirical_fisher(
            model=model,
            target_names=target_names,
            batches=prior_batches,
            loss_fn=_symbolic_loss_fn,
            device=resolved_device,
            num_batches=2,
        )
    if method in ("fractal_ip_grad", "fisher_ip_grad"):
        n_tok = int(ft_train_tokens.shape[0])
        chunk = max(1, n_tok // 8)
        micro_batches = [
            ft_train_tokens[i : i + chunk].to(resolved_device) for i in range(0, n_tok, chunk)
        ][:8]
        fisher_dict, grad_ordering_dict = compute_fisher_and_grad_orderings(
            model=model,
            target_names=target_names,
            batches=micro_batches,
            loss_fn=_symbolic_loss_fn,
            device=resolved_device,
            num_batches=len(micro_batches),
            need_fisher=(method == "fisher_ip_grad"),
        )

    expected_total_k = sum(
        compute_target_k(
            int(dict(model.named_modules())[name].out_features),
            int(dict(model.named_modules())[name].in_features),
            rank=rank,
            granularity=granularity,
        )
        for name in target_names
    )

    active_cache = ordering_cache if ordering_cache is not None else OrderedAxisCache()
    model, inject_summary = inject_adapters(
        model=model,
        target_names=target_names,
        method=method,
        rank=rank,
        granularity=granularity,
        inertia_force=inertia_force,
        fisher_dict=fisher_dict,
        prior_fisher_dict=prior_fisher_dict,
        ordering_cache=active_cache,
        grad_ordering_dict=grad_ordering_dict,
        seed=seed,
        unfreeze_prefixes=(),
    )

    if method != "full_ft":
        if inject_summary["adapter_params"] != inject_summary["total_trainable_params"]:
            raise AssertionError(
                f"Expected adapter_params == total_trainable_params, got "
                f"{inject_summary['adapter_params']} != {inject_summary['total_trainable_params']}"
            )
        if inject_summary["adapter_params"] != expected_total_k:
            raise AssertionError(
                f"Exact-K parity violation for {method}: "
                f"{inject_summary['adapter_params']} != {expected_total_k}"
            )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )

    n_ft = int(ft_train_tokens.shape[0])
    final_train_loss = 0.0
    depin_epoch = max(1, int(epochs) // 3)
    depin_info: dict[str, int] | None = None
    for epoch in range(epochs):
        model.train()
        gen = torch.Generator().manual_seed(seed * 10007 + epoch)
        perm = torch.randperm(n_ft, generator=gen)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_ft, batch_size):
            batch = ft_train_tokens[perm[start : start + batch_size]].to(resolved_device)
            optimizer.zero_grad(set_to_none=True)
            loss = _symbolic_loss_fn(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        final_train_loss = epoch_loss / float(max(1, n_batches))

        if method in DEPIN_METHODS and depin_info is None and (epoch + 1) == depin_epoch:
            half = n_ft // 2
            depin_batches = [
                ft_train_tokens[:half].to(resolved_device),
                ft_train_tokens[half:].to(resolved_device),
            ]
            depin_info = thermal_depin_adapters(
                model=model,
                target_names=target_names,
                batches=depin_batches,
                loss_fn=_symbolic_loss_fn,
                device=resolved_device,
                optimizer=optimizer,
                prior_fisher_dict=prior_fisher_dict if method == "depin_cfisher_ip" else None,
                ordering_cache=active_cache,
                seed=seed,
            )

    deltas = _collect_delta_weights(model, target_names, method=method, base_weights=base_weights)
    spectrum_summary = _summarize_singular_spectra(deltas)

    if split == "val":
        ft_val_tokens = make_sequences(splits.ft_val, (0,), shifted_op0=True)
        val_new = evaluate_symbolic(model, ft_val_tokens, device=resolved_device)
        val_sib_tokens = make_sequences(
            splits.pretrain_val[:TEST_SIBLING_TRIPLES_COUNT], (1, 2, 3), shifted_op0=False
        )
        val_sib = evaluate_symbolic(model, val_sib_tokens, device=resolved_device)
        primary_metric_name = "val_new_acc"
        primary_metric = float(val_new["ans_acc"])
        extra: dict[str, Any] = {
            "val_new_acc": float(val_new["ans_acc"]),
            "val_new_joint_acc": float(val_new["joint_acc"]),
            "val_new_mid_acc": float(val_new["mid_acc"]),
            "val_sibling_acc": float(val_sib["ans_acc"]),
            "val_sibling_joint_acc": float(val_sib["joint_acc"]),
            "final_train_loss": final_train_loss,
            "epochs": int(epochs),
            "singular_spectrum_summary": spectrum_summary,
        }
    else:
        test_new_tokens = make_sequences(splits.test_new, (0,), shifted_op0=True)
        test_sibling_tokens = make_sequences(splits.test_sibling, (1, 2, 3), shifted_op0=False)
        test_new = evaluate_symbolic(model, test_new_tokens, device=resolved_device)
        test_sib = evaluate_symbolic(model, test_sibling_tokens, device=resolved_device)

        pre_sibling_acc = float(ckpt_info["pre_sibling_acc"])
        new_rule_acc = float(test_new["ans_acc"])
        sibling_retention_acc = float(test_sib["ans_acc"])
        fmetrics = forgetting_metrics(
            pre_retention_score=pre_sibling_acc,
            post_retention_score=sibling_retention_acc,
            adapted_score=new_rule_acc,
        )
        primary_metric_name = "new_rule_acc"
        primary_metric = new_rule_acc
        extra = {
            "new_rule_acc": new_rule_acc,
            "new_rule_joint_acc": float(test_new["joint_acc"]),
            "new_rule_mid_acc": float(test_new["mid_acc"]),
            "sibling_retention_acc": sibling_retention_acc,
            "sibling_retention_joint_acc": float(test_sib["joint_acc"]),
            "sibling_retention_mid_acc": float(test_sib["mid_acc"]),
            "pre_sibling_acc": pre_sibling_acc,
            "pre_sibling_joint_acc": float(ckpt_info["pre_sibling_joint_acc"]),
            "forgetting_drop": float(fmetrics["forgetting_drop"]),
            "relative_retention": float(fmetrics["relative_retention"]),
            "combined_score": float(fmetrics["combined_mean"]),
            "per_op_sibling": test_sib["per_op"],
            "final_train_loss": final_train_loss,
            "epochs": int(epochs),
            "singular_spectrum_summary": spectrum_summary,
        }

    if depin_info is not None:
        extra["depin_info"] = depin_info

    reported_f = (
        None
        if method in ("lora", "random_sparse", "fisher_topk", "contrastive_fisher_topk", "full_ft")
        else float(inertia_force)
    )
    return TaskRunResult(
        domain="symbolic",
        task="modular_routing_shift",
        method=method,
        granularity=granularity,
        rank=int(rank),
        inertia_force=reported_f,
        lr=float(lr),
        seed=int(seed),
        split=split,
        primary_metric_name=primary_metric_name,
        primary_metric=primary_metric,
        adapter_params=int(inject_summary["adapter_params"]),
        total_trainable_params=int(inject_summary["total_trainable_params"]),
        mean_erank=float(spectrum_summary["mean_erank"]),
        mean_df_intrinsic=float(inject_summary["mean_df_intrinsic"]),
        mean_df_mask=float(inject_summary["mean_df_mask"]),
        spanning_fraction=float(inject_summary["spanning_fraction"]),
        wall_time_sec=float(time.perf_counter() - t0),
        extra=extra,
    )
