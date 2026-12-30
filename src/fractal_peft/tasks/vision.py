"""Domain 2: ViT-Small/16 few-shot visual domain shift benchmark (DTD & EuroSAT)."""

from __future__ import annotations

import contextlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as tv_datasets

from fractal_peft.adapters import (
    ALL_METHODS,
    CONTRASTIVE_METHODS,
    DEPIN_METHODS,
    GRANULARITIES,
    HybridLoRASparseLinear,
    LoRALinear,
    SparseMaskLinear,
    adapter_float_count,
    compute_target_k,
    inject_adapters,
    thermal_depin_adapters,
    trainable_float_count,
)
from fractal_peft.fisher import compute_empirical_fisher, compute_fisher_and_grad_orderings
from fractal_peft.ip_kernels import DEFAULT_FIELD_BIAS
from fractal_peft.ordering import OrderedAxisCache
from fractal_peft.tasks import TaskRunResult

VISION_MODEL_NAME = "vit_small_patch16_224"
DATASET_SPLIT_SEED = 42
DATASET_NUM_CLASSES: dict[str, int] = {
    "dtd": 47,
    "eurosat": 10,
}

VISION_TARGET_LAYERS: tuple[str, ...] = tuple(
    f"blocks.{i}.{suffix}" for i in range(12) for suffix in ("attn.qkv", "mlp.fc1", "mlp.fc2")
)

_DATASET_MEMORY_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def get_vision_target_names() -> list[str]:
    """Return the 36 target linear layer names (QKV and MLP fc1/fc2) in ViT-Small/16."""
    return list(VISION_TARGET_LAYERS)


def _normalize_dataset_name(dataset_name: str) -> str:
    key = dataset_name.strip().lower()
    if key not in DATASET_NUM_CLASSES:
        raise ValueError(
            f"Unknown vision dataset {dataset_name!r}; expected one of {tuple(DATASET_NUM_CLASSES)}"
        )
    return key


def _init_head_deterministically(head: nn.Linear, seed: int) -> None:
    """Re-initialize classifier head deterministically so all methods share identical head init."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    with torch.no_grad():
        w_init = torch.empty(head.weight.shape, dtype=head.weight.dtype, device="cpu")
        nn.init.trunc_normal_(w_init, std=0.02, generator=gen)
        head.weight.copy_(w_init.to(device=head.weight.device))
        if head.bias is not None:
            head.bias.zero_()


def load_vit_small_backbone_state(
    cache_dir: str | Path = "checkpoints/vision",
) -> dict[str, torch.Tensor]:
    """Load cached pretrained ViT-Small/16 state dict (downloading only if cache is absent)."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = cache_path / f"{VISION_MODEL_NAME}_base.pt"
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        return dict(state)

    model = timm.create_model(VISION_MODEL_NAME, pretrained=True)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(state, ckpt_path)
    return state


def create_vit_small_model(
    num_classes: int,
    seed: int = 0,
    cache_dir: str | Path = "checkpoints/vision",
) -> nn.Module:
    """Instantiate pretrained ViT-Small/16 with a deterministically seeded classifier head."""
    model = timm.create_model(VISION_MODEL_NAME, pretrained=False, num_classes=int(num_classes))
    backbone_state = load_vit_small_backbone_state(cache_dir=cache_dir)
    filtered_state = {k: v for k, v in backbone_state.items() if not k.startswith("head.")}
    incompatible = model.load_state_dict(filtered_state, strict=False)
    missing = set(incompatible.missing_keys)
    if not missing.issubset({"head.weight", "head.bias"}) or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected state_dict mismatch loading {VISION_MODEL_NAME}: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    if not isinstance(model.head, nn.Linear):
        raise TypeError(f"Expected model.head to be nn.Linear, got {type(model.head)}")
    _init_head_deterministically(model.head, seed=seed)
    return model


def _build_vit_eval_transform() -> Any:
    """Build the exact timm evaluation transform for vit_small_patch16_224."""
    dummy = timm.create_model(VISION_MODEL_NAME, pretrained=False, num_classes=10)
    data_cfg = timm.data.resolve_model_data_config(dummy)
    return timm.data.create_transform(**data_cfg, is_training=False)


def _tensorize_indexed_dataset(
    dataset: Any,
    indices: list[int],
    transform: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply `transform` to selected dataset indices and stack into float16 tensors."""
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    for idx in indices:
        img, label = dataset[idx]
        tensor = transform(img).to(dtype=torch.float16)
        xs.append(tensor)
        ys.append(int(label))
    return torch.stack(xs, dim=0).contiguous(), torch.tensor(ys, dtype=torch.int64)


def _stratified_sample_indices(
    labels: list[int],
    num_classes: int,
    shots_per_split: tuple[int, ...],
    seed: int,
) -> list[list[int]]:
    """Sample strictly disjoint stratified per-class indices for each requested split."""
    rng = np.random.default_rng(int(seed))
    by_class: list[list[int]] = [[] for _ in range(num_classes)]
    for idx, label in enumerate(labels):
        by_class[int(label)].append(idx)

    needed_per_class = sum(shots_per_split)
    splits: list[list[int]] = [[] for _ in shots_per_split]
    for cls_idx in range(num_classes):
        pool = np.asarray(by_class[cls_idx], dtype=np.int64)
        if pool.size < needed_per_class:
            raise ValueError(
                f"Class {cls_idx} has only {pool.size} samples, needs {needed_per_class}"
            )
        perm = rng.permutation(pool)
        offset = 0
        for split_pos, k_shot in enumerate(shots_per_split):
            chosen = perm[offset : offset + k_shot].tolist()
            splits[split_pos].extend(chosen)
            offset += k_shot
    return splits


def _build_dtd_cache(
    cache_file: Path,
    data_root: Path,
    transform: Any,
) -> dict[str, Any]:
    """Build strictly disjoint 8-shot train / 4-shot val / official test DTD tensor cache."""
    dtd_dir = data_root / "dtd"
    need_dl = not dtd_dir.exists()
    ds_train = tv_datasets.DTD(root=str(data_root), split="train", download=need_dl)
    ds_val = tv_datasets.DTD(root=str(data_root), split="val", download=False)
    ds_test = tv_datasets.DTD(root=str(data_root), split="test", download=False)

    num_classes = len(ds_train.classes)
    if num_classes != 47:
        raise RuntimeError(f"Expected 47 DTD classes, got {num_classes}")

    # Pool official train + val; store (source_split, local_idx, path, label)
    pool_records: list[tuple[int, int, str, int]] = []
    for local_idx, (img_path, label) in enumerate(
        zip(ds_train._image_files, ds_train._labels, strict=True)
    ):
        pool_records.append((0, local_idx, str(img_path), int(label)))
    for local_idx, (img_path, label) in enumerate(
        zip(ds_val._image_files, ds_val._labels, strict=True)
    ):
        pool_records.append((1, local_idx, str(img_path), int(label)))

    # Sort deterministically by image path before stratified sampling
    pool_records.sort(key=lambda rec: rec[2])
    pool_labels = [rec[3] for rec in pool_records]
    train_pool_idx, val_pool_idx = _stratified_sample_indices(
        pool_labels,
        num_classes=num_classes,
        shots_per_split=(8, 4),
        seed=DATASET_SPLIT_SEED,
    )

    def _load_pool_subset(pool_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        xs: list[torch.Tensor] = []
        ys: list[int] = []
        ids: list[str] = []
        for pidx in pool_indices:
            src_flag, local_idx, path_str, expected_label = pool_records[pidx]
            src_ds = ds_train if src_flag == 0 else ds_val
            img, label = src_ds[local_idx]
            assert int(label) == expected_label
            xs.append(transform(img).to(dtype=torch.float16))
            ys.append(expected_label)
            ids.append(str(Path(path_str).relative_to(data_root)))
        return torch.stack(xs, dim=0).contiguous(), torch.tensor(ys, dtype=torch.int64), ids

    train_x, train_y, train_ids = _load_pool_subset(train_pool_idx)
    val_x, val_y, val_ids = _load_pool_subset(val_pool_idx)

    test_indices = list(range(len(ds_test)))
    test_x, test_y = _tensorize_indexed_dataset(ds_test, test_indices, transform)
    test_ids = [str(Path(p).relative_to(data_root)) for p in ds_test._image_files]

    _assert_disjoint_ids(train_ids, val_ids, test_ids, dataset_name="dtd")

    payload: dict[str, Any] = {
        "dataset": "dtd",
        "num_classes": num_classes,
        "classes": list(ds_train.classes),
        "split_seed": DATASET_SPLIT_SEED,
        "train_x": train_x,
        "train_y": train_y,
        "val_x": val_x,
        "val_y": val_y,
        "test_x": test_x,
        "test_y": test_y,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_file)
    return payload


def _build_eurosat_cache(
    cache_file: Path,
    data_root: Path,
    transform: Any,
) -> dict[str, Any]:
    """Build strictly disjoint 20-shot train / 10-shot val / 100-shot test EuroSAT cache."""
    eurosat_dir = data_root / "eurosat"
    need_dl = not eurosat_dir.exists()
    ds_eu = tv_datasets.EuroSAT(root=str(data_root), download=need_dl)

    num_classes = len(ds_eu.classes)
    if num_classes != 10:
        raise RuntimeError(f"Expected 10 EuroSAT classes, got {num_classes}")

    # ds_eu.samples is deterministically ordered by class folder & filename
    labels = [int(t) for t in ds_eu.targets]
    train_idx, val_idx, test_idx = _stratified_sample_indices(
        labels,
        num_classes=num_classes,
        shots_per_split=(20, 10, 100),
        seed=DATASET_SPLIT_SEED,
    )

    train_x, train_y = _tensorize_indexed_dataset(ds_eu, train_idx, transform)
    val_x, val_y = _tensorize_indexed_dataset(ds_eu, val_idx, transform)
    test_x, test_y = _tensorize_indexed_dataset(ds_eu, test_idx, transform)

    train_ids = [str(Path(ds_eu.samples[i][0]).relative_to(data_root)) for i in train_idx]
    val_ids = [str(Path(ds_eu.samples[i][0]).relative_to(data_root)) for i in val_idx]
    test_ids = [str(Path(ds_eu.samples[i][0]).relative_to(data_root)) for i in test_idx]

    _assert_disjoint_ids(train_ids, val_ids, test_ids, dataset_name="eurosat")

    payload: dict[str, Any] = {
        "dataset": "eurosat",
        "num_classes": num_classes,
        "classes": list(ds_eu.classes),
        "split_seed": DATASET_SPLIT_SEED,
        "train_x": train_x,
        "train_y": train_y,
        "val_x": val_x,
        "val_y": val_y,
        "test_x": test_x,
        "test_y": test_y,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_file)
    return payload


def _assert_disjoint_ids(
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
    dataset_name: str,
) -> None:
    s_tr = set(train_ids)
    s_va = set(val_ids)
    s_te = set(test_ids)
    if len(s_tr) != len(train_ids) or len(s_va) != len(val_ids) or len(s_te) != len(test_ids):
        raise RuntimeError(f"Duplicate sample IDs detected inside {dataset_name} splits")
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
        raise RuntimeError(f"Data leakage detected between {dataset_name} splits")


def load_vision_dataset(
    dataset_name: str,
    cache_dir: str | Path = "checkpoints/vision",
    data_root: str | Path = "data",
) -> dict[str, Any]:
    """Load pre-tensorized cached vision splits (building cache if absent)."""
    ds_key = _normalize_dataset_name(dataset_name)
    cache_path = Path(cache_dir)
    cache_file = cache_path / f"{ds_key}_cached.pt"
    mem_key = (str(cache_path.resolve()), ds_key)

    if mem_key in _DATASET_MEMORY_CACHE:
        return _DATASET_MEMORY_CACHE[mem_key]

    if cache_file.exists():
        payload = torch.load(cache_file, map_location="cpu", weights_only=True)
    else:
        transform = _build_vit_eval_transform()
        data_path = Path(data_root)
        if ds_key == "dtd":
            payload = _build_dtd_cache(cache_file, data_path, transform)
        else:
            payload = _build_eurosat_cache(cache_file, data_path, transform)

    _DATASET_MEMORY_CACHE[mem_key] = payload
    return payload


def _load_or_update_ordering_cache(
    model: nn.Module,
    target_names: list[str],
    cache_dir: str | Path,
    ordering_cache: OrderedAxisCache | None,
) -> OrderedAxisCache:
    """Populate `OrderedAxisCache` from disk cache (or compute & persist missing Fiedler pairs)."""
    cache = ordering_cache if ordering_cache is not None else OrderedAxisCache()
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    disk_file = cache_path / f"{VISION_MODEL_NAME}_ordering_cache.pt"

    if disk_file.exists():
        saved = torch.load(disk_file, map_location="cpu", weights_only=True)
        for key, pair in saved.items():
            if key not in cache._cache:
                pi_r_t, pi_c_t = pair
                cache._cache[key] = (
                    pi_r_t.numpy().astype(np.int64),
                    pi_c_t.numpy().astype(np.int64),
                )

    named_modules = dict(model.named_modules())
    updated = not disk_file.exists()
    for name in target_names:
        mod = named_modules[name]
        if isinstance(mod, nn.Linear):
            key_shape, digest = OrderedAxisCache._tensor_digest(mod.weight)
            key = (name, key_shape, digest)
            if key not in cache._cache:
                cache.get(name, mod.weight)
                updated = True

    if updated:
        serializable = {
            key: (
                torch.from_numpy(pi_r.astype(np.int64)),
                torch.from_numpy(pi_c.astype(np.int64)),
            )
            for key, (pi_r, pi_c) in cache._cache.items()
        }
        torch.save(serializable, disk_file)

    return cache


def _augment_vision_batch(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply fast vectorized horizontal flip + light random scale/crop on GPU/CPU tensors."""
    bsz = int(x.shape[0])
    dev = x.device
    flip_mask = torch.rand((bsz, 1, 1, 1), device=dev, generator=generator) < 0.5
    x_aug = torch.where(flip_mask, x.flip(-1), x)

    # Random scale in [0.85, 1.0] with random normalized offset in [-(1-s), +(1-s)]
    scales = 0.85 + 0.15 * torch.rand((bsz,), device=dev, generator=generator, dtype=torch.float32)
    max_shift = 1.0 - scales
    tx = (
        2.0 * torch.rand((bsz,), device=dev, generator=generator, dtype=torch.float32) - 1.0
    ) * max_shift
    ty = (
        2.0 * torch.rand((bsz,), device=dev, generator=generator, dtype=torch.float32) - 1.0
    ) * max_shift

    theta = torch.zeros((bsz, 2, 3), device=dev, dtype=torch.float32)
    theta[:, 0, 0] = scales
    theta[:, 1, 1] = scales
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, x_aug.size(), align_corners=False)
    return F.grid_sample(
        x_aug.float(),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )


def _compute_vision_fisher(
    model: nn.Module,
    target_names: list[str],
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    batch_size: int,
    device: torch.device,
    num_batches: int = 2,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Estimate empirical Fisher S_ij on shuffled training-split calibration mini-batches."""
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    n_total = int(train_x.shape[0])
    limit = min(n_total, int(num_batches) * int(batch_size))
    fisher_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 99_991)
    sample_idx = torch.randperm(n_total, generator=fisher_gen)[:limit]
    for start in range(0, limit, int(batch_size)):
        idx = sample_idx[start : start + int(batch_size)]
        xb = train_x[idx].to(device=device, dtype=torch.float32)
        yb = train_y[idx].to(device=device, dtype=torch.long)
        batches.append((xb, yb))

    def _loss_fn(m: nn.Module, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        xb, yb = batch
        return F.cross_entropy(m(xb), yb)

    return compute_empirical_fisher(
        model=model,
        target_names=target_names,
        batches=batches,
        loss_fn=_loss_fn,
        device=device,
        num_batches=num_batches,
    )


def _summarize_delta_spectra(
    model: nn.Module,
    target_names: list[str],
    method: str,
    initial_weights: dict[str, torch.Tensor] | None,
) -> tuple[float, dict[str, float], list[float]]:
    """Compute per-layer effective rank and mean top-16 normalized singular value spectrum."""
    named_modules = dict(model.named_modules())
    per_layer_erank: dict[str, float] = {}
    spectra_top16: list[np.ndarray] = []

    with torch.no_grad():
        for name in target_names:
            mod = named_modules[name]
            if method == "full_ft":
                assert initial_weights is not None
                assert isinstance(mod, nn.Linear)
                dw = mod.weight.detach().float() - initial_weights[name].to(
                    device=mod.weight.device, dtype=torch.float32
                )
            else:
                assert isinstance(mod, (LoRALinear, SparseMaskLinear, HybridLoRASparseLinear))
                dw = mod.delta_weight().detach().float()

            s = torch.linalg.svdvals(dw).cpu().numpy().astype(np.float64)
            s = np.sort(s)[::-1]
            s_pos = s[s > 1e-12]
            top16 = np.zeros(16, dtype=np.float64)
            if s_pos.size == 0:
                erank = 0.0
            else:
                total_s = float(np.sum(s_pos))
                if total_s <= 1e-12:
                    erank = 0.0
                else:
                    p = s_pos / total_s
                    erank = float(np.exp(-float(np.sum(p * np.log(p)))))
                    s_norm = s / float(np.sum(s))
                    take = min(16, s_norm.size)
                    top16[:take] = s_norm[:take]

            per_layer_erank[name] = erank
            spectra_top16.append(top16)

    mean_erank = float(np.mean(list(per_layer_erank.values()))) if per_layer_erank else 0.0
    mean_top16 = (
        np.mean(np.stack(spectra_top16, axis=0), axis=0).tolist() if spectra_top16 else [0.0] * 16
    )
    return mean_erank, per_layer_erank, [float(v) for v in mean_top16]


def run_vision_experiment(
    dataset_name: str,
    method: str,
    rank: int = 8,
    granularity: str = "element",
    inertia_force: float = 4.2,
    lr: float = 1e-3,
    seed: int = 0,
    split: str = "test",
    cache_dir: str | Path = "checkpoints/vision",
    epochs: int = 30,
    batch_size: int = 32,
    device: str = "cuda",
    ordering_cache: OrderedAxisCache | None = None,
    data_root: str | Path = "data",
    field_bias: float = DEFAULT_FIELD_BIAS,
) -> TaskRunResult:
    """Run a ViT-Small/16 few-shot domain-shift experiment on DTD or EuroSAT."""
    t0 = time.perf_counter()

    ds_key = _normalize_dataset_name(dataset_name)
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {ALL_METHODS}")
    if granularity not in GRANULARITIES:
        raise ValueError(f"Unknown granularity {granularity!r}; expected one of {GRANULARITIES}")
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    ds_payload = load_vision_dataset(ds_key, cache_dir=cache_dir, data_root=data_root)
    num_classes = int(ds_payload["num_classes"])
    train_x: torch.Tensor = ds_payload["train_x"]
    train_y: torch.Tensor = ds_payload["train_y"]
    eval_x: torch.Tensor = ds_payload["val_x"] if split == "val" else ds_payload["test_x"]
    eval_y: torch.Tensor = ds_payload["val_y"] if split == "val" else ds_payload["test_y"]

    model = create_vit_small_model(num_classes=num_classes, seed=int(seed), cache_dir=cache_dir)
    model.to(device_obj)

    target_names = get_vision_target_names()
    named_before = dict(model.named_modules())

    expected_adapter_k = sum(
        compute_target_k(
            int(named_before[name].out_features),
            int(named_before[name].in_features),
            rank=int(rank),
            granularity=granularity,
        )
        for name in target_names
    )

    initial_weights: dict[str, torch.Tensor] | None = None
    if method == "full_ft":
        initial_weights = {
            name: named_before[name].weight.detach().cpu().clone() for name in target_names
        }

    fisher_dict: dict[str, np.ndarray] | None = None
    prior_fisher_dict: dict[str, np.ndarray] | None = None
    grad_ordering_dict: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if method in ("fisher_topk", "fisher_ip") or method in CONTRASTIVE_METHODS:
        fisher_dict = _compute_vision_fisher(
            model=model,
            target_names=target_names,
            train_x=train_x,
            train_y=train_y,
            batch_size=int(batch_size),
            device=device_obj,
            num_batches=2,
            seed=int(seed),
        )
    if method in CONTRASTIVE_METHODS:
        # Label-free pretrained ImageNet backbone feature-energy Fisher on unlabeled train_x
        n_tot = int(train_x.shape[0])
        p_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77_773)
        p_lim = min(n_tot, 2 * int(batch_size))
        p_idx = torch.randperm(n_tot, generator=p_gen)[:p_lim]
        p_half = max(1, p_lim // 2)
        prior_batches = [
            train_x[p_idx[:p_half]].to(device=device_obj, dtype=torch.float32),
            train_x[p_idx[p_half:]].to(device=device_obj, dtype=torch.float32),
        ]

        def _backbone_energy_loss(m: nn.Module, xb: torch.Tensor) -> torch.Tensor:
            feats = m.forward_features(xb) if hasattr(m, "forward_features") else m(xb)
            return 0.5 * (feats.float() ** 2).mean()

        prior_fisher_dict = compute_empirical_fisher(
            model=model,
            target_names=target_names,
            batches=prior_batches,
            loss_fn=_backbone_energy_loss,
            device=device_obj,
            num_batches=2,
        )
    if method in ("fractal_ip_grad", "fisher_ip_grad"):
        n_total = int(train_x.shape[0])
        limit = min(n_total, 2 * int(batch_size))
        fisher_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 99_991)
        sample_idx = torch.randperm(n_total, generator=fisher_gen)[:limit]
        mb_size = max(4, limit // 8)
        micro_batches = [
            (
                train_x[sample_idx[s : s + mb_size]].to(device=device_obj, dtype=torch.float32),
                train_y[sample_idx[s : s + mb_size]].to(device=device_obj, dtype=torch.long),
            )
            for s in range(0, limit, mb_size)
        ][:8]
        fisher_dict, grad_ordering_dict = compute_fisher_and_grad_orderings(
            model=model,
            target_names=target_names,
            batches=micro_batches,
            loss_fn=lambda m, b: F.cross_entropy(m(b[0]), b[1]),
            device=device_obj,
            num_batches=len(micro_batches),
            need_fisher=(method == "fisher_ip_grad"),
        )

    active_ordering_cache: OrderedAxisCache | None = None
    if method in (
        "fractal_ip",
        "fractal_ip_permuted",
        "fisher_ip",
        "repulsive_fractal_ip",
        "contrastive_fisher_ip",
        "depin_fractal_ip",
        "depin_cfisher_ip",
        "hybrid_lora_cfisher",
    ):
        active_ordering_cache = _load_or_update_ordering_cache(
            model=model,
            target_names=target_names,
            cache_dir=cache_dir,
            ordering_cache=ordering_cache,
        )

    model, inject_summary = inject_adapters(
        model,
        target_names=target_names,
        method=method,
        rank=int(rank),
        granularity=granularity,
        inertia_force=float(inertia_force),
        field_bias=float(field_bias),
        fisher_dict=fisher_dict,
        prior_fisher_dict=prior_fisher_dict,
        ordering_cache=active_ordering_cache,
        grad_ordering_dict=grad_ordering_dict,
        seed=int(seed),
        unfreeze_prefixes=("head.",),
    )

    head_params = sum(int(p.numel()) for p in model.head.parameters() if p.requires_grad)
    if method != "full_ft":
        if int(inject_summary["adapter_params"]) != expected_adapter_k:
            raise AssertionError(
                f"Adapter budget mismatch for {method}: "
                f"{inject_summary['adapter_params']} != {expected_adapter_k}"
            )
        if adapter_float_count(model) != expected_adapter_k:
            raise AssertionError(
                f"adapter_float_count mismatch for {method}: "
                f"{adapter_float_count(model)} != {expected_adapter_k}"
            )
        if int(inject_summary["total_trainable_params"]) != expected_adapter_k + head_params:
            raise AssertionError(
                f"total_trainable_params mismatch for {method}: "
                f"{inject_summary['total_trainable_params']} != {expected_adapter_k + head_params}"
            )
        if trainable_float_count(model) != expected_adapter_k + head_params:
            raise AssertionError(
                f"trainable_float_count mismatch for {method}: "
                f"{trainable_float_count(model)} != {expected_adapter_k + head_params}"
            )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)

    n_train = int(train_x.shape[0])
    steps_per_epoch = max(1, math.ceil(n_train / int(batch_size)))
    total_steps = max(1, int(epochs) * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=float(lr) * 0.01
    )

    use_amp = device_obj.type == "cuda"
    train_x_dev = train_x.to(device=device_obj)
    train_y_dev = train_y.to(device=device_obj, dtype=torch.long)

    perm_gen = torch.Generator(device="cpu").manual_seed(int(seed))
    aug_gen = torch.Generator(device=device_obj).manual_seed(int(seed) + 17)

    last_loss = 0.0
    depin_epoch = max(1, int(epochs) // 3)
    depin_done = False
    model.train()
    for _epoch in range(int(epochs)):
        perm = torch.randperm(n_train, generator=perm_gen).to(device=device_obj)
        for start in range(0, n_train, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            xb = train_x_dev[idx].float()
            yb = train_y_dev[idx]
            xb = _augment_vision_batch(xb, generator=aug_gen)

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            last_loss = float(loss.detach().item())

        if method in DEPIN_METHODS and not depin_done and (_epoch + 1) == depin_epoch:
            d_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 55_553)
            d_lim = min(n_train, 2 * int(batch_size))
            d_idx = torch.randperm(n_train, generator=d_gen)[:d_lim]
            d_half = max(1, d_lim // 2)
            depin_batches = [
                (
                    train_x_dev[d_idx[:d_half]].float(),
                    train_y_dev[d_idx[:d_half]],
                ),
                (
                    train_x_dev[d_idx[d_half:]].float(),
                    train_y_dev[d_idx[d_half:]],
                ),
            ]
            thermal_depin_adapters(
                model=model,
                target_names=target_names,
                batches=depin_batches,
                loss_fn=lambda m, b: F.cross_entropy(m(b[0]), b[1]),
                device=device_obj,
                optimizer=optimizer,
                prior_fisher_dict=prior_fisher_dict if method == "depin_cfisher_ip" else None,
                ordering_cache=active_ordering_cache,
                seed=int(seed),
            )
            depin_done = True

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, int(eval_x.shape[0]), int(batch_size)):
            xb = eval_x[start : start + int(batch_size)].to(device=device_obj, dtype=torch.float32)
            yb = eval_y[start : start + int(batch_size)].to(device=device_obj, dtype=torch.long)
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(xb)
            preds = logits.argmax(dim=-1)
            correct += int((preds == yb).sum().item())
            total += int(yb.numel())

    top1_acc = float(correct / total) if total > 0 else 0.0
    mean_erank, per_layer_erank, mean_spectrum_top16 = _summarize_delta_spectra(
        model=model,
        target_names=target_names,
        method=method,
        initial_weights=initial_weights,
    )

    wall_time = float(time.perf_counter() - t0)
    is_ip = method not in (
        "lora",
        "random_sparse",
        "fisher_topk",
        "contrastive_fisher_topk",
        "full_ft",
    )
    return TaskRunResult(
        domain="vision",
        task=ds_key,
        method=method,
        granularity=granularity,
        rank=int(rank),
        inertia_force=float(inertia_force) if is_ip else None,
        lr=float(lr),
        seed=int(seed),
        split=split,
        primary_metric_name="top1_accuracy",
        primary_metric=top1_acc,
        adapter_params=int(inject_summary["adapter_params"]),
        total_trainable_params=int(inject_summary["total_trainable_params"]),
        mean_erank=mean_erank,
        mean_df_intrinsic=float(inject_summary["mean_df_intrinsic"]),
        mean_df_mask=float(inject_summary["mean_df_mask"]),
        spanning_fraction=float(inject_summary["spanning_fraction"]),
        wall_time_sec=wall_time,
        extra={
            "dataset": ds_key,
            "num_classes": num_classes,
            "train_size": n_train,
            "eval_size": int(eval_x.shape[0]),
            "head_params": head_params,
            "final_train_loss": last_loss,
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "per_layer_erank": per_layer_erank,
            "mean_singular_spectrum_top16": mean_spectrum_top16,
        },
    )
