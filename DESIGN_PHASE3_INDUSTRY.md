# Fractal-PEFT Phase 3: Industry-Ready Systems & 7B+ Continual-Learning Design

**Author:** **Öncü Kayalar**  
**Foundational Physics:** **Öncü Kayalar** and **Ayşe Erzan**, *"Dynamics of pinned interfaces with inertia,"* *Physical Review E* **60**(6), 7600–7603 (1999), DOI: `10.1103/PhysRevE.60.7600`.  
**Prerequisites Completed:** Phase 1 (`H1`–`H4`, `H3-Dynamic`, `Qwen2.5-1.5B` scale-up) & Phase 2 (`H5`–`H8`: Porous-Media Contrastive Percolation, Coulomb Degree Repulsion, Thermal Depinning, and `Hybrid-LoRA-CFisher` Pareto breakthrough — 1,914 validated GPU runs).

---

## 1. Executive Goal & Core Systems Bottleneck

Phase 2 solved the **scientific Pareto trade-off** (matching/beating `LoRA` on downstream adaptation while cutting zero-replay forgetting from `41.7%` down to `1.1%`). Phase 3 eliminates the **systems, memory, scale, and developer-experience gaps** between a research repository and a drop-in industry replacement for `LoRA` / `QLoRA`.

### Why Current `SparseMaskLinear` Cannot Scale Directly to 7B–70B
In `src/fractal_peft/adapters.py`, `SparseMaskLinear.forward` currently executes:
```python
w_eff = w_flat.scatter_add(0, self.flat_indices, delta).view(self.d_out, self.d_in)
return F.linear(x, w_eff, self.base.bias)
```
This creates three production blockers at `7B–70B` scale:
1. **Dense Workspace & Autograd Overhead:** Every forward pass allocates a fresh dense `(d_out, d_in)` copy of $W_0$, and PyTorch backward computes a dense `(d_out, d_in)` gradient $\nabla W_{\mathrm{eff}} = \delta Y^\top X$ before gathering `flat_indices`.
2. **Incompatibility with 4-Bit Quantized Base Weights (`QLoRA` / `NF4`):** When $W_0$ is packed in 4-bit `NF4` or `INT4`, `scatter_add` into $W_0$ is impossible; the sparse adapter **must** execute as an additive parallel branch $y = \mathrm{Base4Bit}(x) + \Delta y_{\mathrm{LoRA}}(x) + \Delta y_{\mathrm{BSR16}}(x)$.
3. **Full-Matrix Fisher OOM at 7B+:** Accumulating dense $d_{\mathrm{out}} \times d_{\mathrm{in}}$ empirical Fisher buffers across all 196–224 linear projections of a 7B/8B LLM requires `>14 GB` of extra VRAM—exceeding a 16 GB GPU before training even begins.

Phase 3 resolves all three blockers natively using **Triton `3.9` `16×16` Block-Sparse Tensor-Core kernels**, **hook-streamed `16×16` tile-pooled Fisher accumulation (`~105 MB` total for a 7B LLM)**, **4-bit `QFractal` quantization**, and a **3-line HuggingFace-compatible API** with built-in zero-config prior shielding.

---

## 2. Target Repository Architecture (Phase 3 Additions)

```text
fractal-peft/
├── DESIGN_PHASE3_INDUSTRY.md
├── src/fractal_peft/
│   ├── kernels/
│   │   ├── __init__.py
│   │   └── triton_bsr16.py     # Fused Triton 16x16 BSR SpMM forward, Transposed-SpMM dx, & SDDMM dTiles
│   ├── quant/
│   │   ├── __init__.py
│   │   └── qfractal.py         # Native groupwise NF4/INT4 frozen Linear + optional bitsandbytes wrapper
│   ├── hf/
│   │   ├── __init__.py
│   │   ├── config.py           # Zero-knob FractalPeftConfig(r=8, ...) with opinionated physics defaults
│   │   ├── model.py            # FractalPeftModel: get_fractal_peft_model, save_pretrained, from_pretrained, merge_and_unload
│   │   └── anchors.py          # Built-in 32-sample multilingual/math/code Universal Prior Anchor Pack
│   ├── continual.py            # Multi-stage cumulative porous-media obstacle registry (T1 -> T2 -> ... -> Tn)
│   └── tasks/
│       └── llm_continual_7b.py # 7B/8B sequential 4-domain continual benchmark + GSM8K/MMLU-subset/HumanEval retention
├── scripts/
│   ├── bench_triton_speed.py   # Wall-clock tokens/sec & peak VRAM profiler vs. PyTorch LoRA / QLoRA
│   └── run_7b_continual.py     # Local RTX 4080 SUPER (4-bit 7B) & Colab H100 (bf16 7B/8B) runner
└── tests/
    ├── test_triton_bsr16.py    # Forward & backward numerical parity vs. dense reference (fp32/bf16)
    ├── test_qfractal_stream.py # 4-bit NF4 base + streamed tile-Fisher peak-VRAM & zero-leakage audit
    └── test_hf_roundtrip.py    # save_pretrained (.safetensors) -> from_pretrained -> merge_and_unload bit parity
```

---

## 3. Detailed Technical Design by Pillar

### Pillar 1: Fused Triton `16×16` Block-Sparse Tensor-Core Kernels (`triton_bsr16.py`)

For `granularity="block16"`, each adapted layer $(d_{\mathrm{out}}, d_{\mathrm{in}})$ has $K_b = K_{\mathrm{sparse}} / 256$ active `16×16` tiles stored in **Block Compressed Sparse Row (BSR-16)** format:
- `tile_values`: `nn.Parameter` of shape `(K_b, 16, 16)` (`fp32` master weights, cast to `bf16`/`fp16` inside kernel loads)
- `crow_offsets`: `int32[H_b + 1]` row-block CSR pointers ($H_b = d_{\mathrm{out}} / 16$)
- `col_indices`: `int32[K_b]` column-block indices ($0 \le c_b < W_b = d_{\mathrm{in}} / 16$)
- `tile_rows`, `tile_cols`: `int32[K_b]` explicit `(r_b, c_b)` coordinates for `O(1)` SDDMM backward scheduling
- Transposed BSR buffers (`t_crow_offsets`, `t_row_indices`, `t_tile_perm`) precomputed once at mask injection (`<0.2 ms` on CPU) so backward `dx` requires **zero `atomic_add` contention**.

```mermaid
flowchart LR
    X["Input Activations X<br/>(M, d_in) bf16"] --> Base["Frozen Base W0<br/>(bf16 or 4-bit NF4)"]
    X --> LoRA1["Rank-1 LoRA Base<br/>(X @ A1.T) @ B1.T"]
    X --> BSR["Triton BSR-16 SpMM<br/>Only K_b active 16x16 tiles"]
    Base --> Sum(("Add"))
    LoRA1 --> Sum
    BSR --> Sum
    Sum --> Y["Output Y<br/>(M, d_out) bf16"]
```

1. **Forward Kernel (`_bsr16_spmm_fwd_kernel`, $Y_{\mathrm{sparse}} = X S^\top$):**
   - Launch grid: `(cdiv(M, BLOCK_M), H_b)` where $M = \text{batch} \times \text{seq\_len}$ and `BLOCK_M` $\in \{32, 64, 128\}$.
   - Program `(pid_m, r_b)` loops only over `idx in range(crow_offsets[r_b], crow_offsets[r_b + 1])`. At $r=8$ on `Qwen2.5-7B` ($3584 \times 3584$), average row-block degree is **only `~3.5` tiles out of `224`** (`1.56%` density)!
   - Accumulates `tl.dot(x_tile, tl.trans(w_tile))` in `fp32` Tensor-Core registers and writes `(BLOCK_M, 16)` once to HBM.
2. **Backward Input-Gradient Kernel (`_bsr16_spmm_bwd_dx_kernel`, $\delta X_{\mathrm{sparse}} = \delta Y S$):**
   - Identical lock-free Tensor-Core SpMM launched over `(cdiv(M, BLOCK_M), W_b)` using precomputed transposed BSR indices `t_tile_perm`.
3. **Backward Weight-Gradient Kernel (`_bsr16_sddmm_bwd_dw_kernel`, $\delta \text{Tiles}[b] = \delta Y_{:, r_b}^\top X_{:, c_b}$):**
   - Launch grid: `(K_b,)` (or `(K_b, SPLIT_K)` for small batch sizes).
   - Program `b` reads `(r_b, c_b) = (tile_rows[b], tile_cols[b])`, streams `m` across `range(0, M, BLOCK_M)`, accumulates `tl.dot(tl.trans(dy_slice), x_slice)` (`16 × BLOCK_M` by `BLOCK_M × 16`) in `fp32` registers, and writes one `(16, 16)` gradient tile.
   - **Zero `(d_out, d_in)` dense memory allocated; 98.4% fewer weight-gradient FLOPs than dense `F.linear` backward.**

---

### Pillar 2: `QFractal` (4-Bit Quantized Base) & Streamed `16×16` Tile-Fisher (`qfractal.py`)

To run `7B–14B` models comfortably on a **single 16 GB RTX 4080 SUPER** (and `32B–70B` on a single 24–80 GB GPU):

1. **4-Bit Frozen Base Compatibility (`QFractal`):**
   - Because Pillar 1 decouples $\Delta y_{\mathrm{BSR16}}(x)$ from `self.base(x)`, `HybridLoRASparseLinear` and `BSRSparseLinear` wrap **either** `bitsandbytes.nn.Linear4bit` (`NF4` double quantization) **or** a dependency-free pure-PyTorch/Triton groupwise `NF4` frozen linear layer (`blocksize=64`).
2. **Zero-OOM Hook-Streamed Tile-Fisher Calibration:**
   - Standard empirical Fisher requires $S_{ij} = \mathbb{E}[(\partial \mathcal{L} / \partial W_{ij})^2]$, which at `block16` granularity is pooled onto the `(H_b, W_b)` tile grid:
     $$\bar{S}_{r_b, c_b} = \frac{1}{256} \sum_{u=0}^{15} \sum_{v=0}^{15} \mathbb{E}\!\left[\left(\sum_{m=1}^{M} \delta Y_{m, 16 r_b + u} \, X_{m, 16 c_b + v}\right)^2\right].$$
   - Instead of enabling `.requires_grad_(True)` on base weights (which fails on 4-bit weights and OOMs at 7B), we attach temporary forward/backward hooks to target modules during the 2-microbatch calibration pass.
   - Inside each module's backward hook, we compute the `(H_b, W_b)` tile-pooled squared gradient immediately on GPU in row-block chunks and free `(X, \delta Y)` before autograd moves to layer $l - 1$.
   - **Memory Footprint on `Qwen2.5-7B` (all 196 linear projections: `q, k, v, o, gate, up, down`):**
     - Total parameters: `~6.5B` in linear layers $\implies$ `25.4M` `16×16` tiles $\implies$ **`101.6 MB` total `fp32` RAM** for the entire 7B model's Fisher landscape!

---

### Pillar 3: 3-Line HuggingFace Ergonomics & Zero-Config Anchor Pack (`hf/`)

Target developer experience—identical to HuggingFace `peft`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from fractal_peft.hf import FractalPeftConfig, get_fractal_peft_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B", torch_dtype="bfloat16", device_map="auto")
cfg = FractalPeftConfig(r=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_fractal_peft_model(model, cfg, task_calib_batches=train_loader)  # auto-runs 2s anchor + task Fisher!

# Standard HF Trainer / TRL SFTTrainer training loop ...
model.save_pretrained("checkpoints/my-fractal-adapter")   # compact .safetensors (~12 MB at r=8 on 7B)
merged = model.merge_and_unload()                         # zero-overhead standard HF model for vLLM / GGUF
```

1. **Zero-Knob Opinionated Physics Defaults (`FractalPeftConfig`):**
   - `method="hybrid_lora_cfisher"`, `granularity="block16"`, `r=8` (`lora_rank=1`, `sparse_equiv_rank=7`), `inertia_force=4.2`, `degree_repulsion=1.8`, `obstacle_exponent=2.0`, `auto_prior_shield=True`.
2. **Built-In Universal Prior Anchor Pack (`anchors.py`):**
   - Ships 32 curated, license-clean anchor sequences inside `fractal_peft` (8 encyclopedic reasoning paragraphs, 8 multi-step arithmetic/algebra derivations, 8 Python/SQL code snippets, 8 structured JSON/instruction turns; `~4,096` tokens total).
   - Runs in **`~1.8 seconds`** once before training to populate $S_{\mathrm{prior}}$ automatically whenever the user does not supply custom prior data.
3. **Compact `.safetensors` Checkpoint Format:**
   - Stores `lora_A`, `lora_B`, `tile_values` (`bf16`/`fp32`), and `(tile_rows, tile_cols)` (`uint16`, adding only `4 bytes` per `256` weights = **`<0.8%` file-size overhead** vs. a standard `LoRA` checkpoint).

---

### Pillar 4: Cumulative Multi-Stage Continual Merging ($T_1 \to T_2 \to T_3 \to T_4$) (`continual.py`)

Enterprise models rarely fine-tune once; they undergo **sequential capability updates** (e.g., Stage 1: Text-to-SQL $\to$ Stage 2: Biomedical QA $\to$ Stage 3: Python Tool-Calling $\to$ Stage 4: Domain Policy Compliance).

We formalize **Cumulative Porous-Media Solidification**:
1. Start from base prior rock map $R^{(0)}_{ij} = \mathrm{rank\_norm}(S_{\mathrm{anchor}, ij}) \in [0, 1)$.
2. At Stage $t \in \{1, \dots, T\}$:
   - Invade contrastive permeability $C^{(t)}_{ij} = r_{\mathrm{task}, ij}^{(t)} \left(1 - R^{(t-1)}_{ij}\right)^{\beta}$ around all previously solidified rocks.
   - Train `Hybrid-LoRA-CFisher` (or pure-sparse `Depin-CFisher-IP`) at exact budget $K$, then merge $\Delta W^{(t)}$ into $W^{(t)} \leftarrow W^{(t-1)} + \Delta W^{(t)}$.
   - Update the cumulative porous-media obstacle registry via soft max-envelope solidification:
     $$R^{(t)}_{ij} = \max\!\left(R^{(t-1)}_{ij},\; \lambda_t \, r_{\mathrm{task}, ij}^{(t)}\right), \qquad \lambda_t \in [0.85, 1.0].$$
3. **Falsifiable Phase 3 Hypothesis (`H9 — Sequential Continual Elasticity`):** Across a 4-stage sequential merge pipeline on `Qwen2.5-7B` (zero replay of earlier stages), cumulative porous-media percolation retains significantly higher Stage-1 through Stage-3 accuracy and general `GSM8K` / `MMLU-subset` / `WikiText-2` performance than sequential `LoRA (r=8)` merging and sequential `RoSA`-style greedy hybrid merging.

---

### Pillar 5 (Optional Cloud Stretch): `vLLM` Batched Multi-Tenant BSR Extension (`vllm_ext.py`)

- For **95% of enterprise deployments** (one merged domain model per endpoint), `model.merge_and_unload()` already runs at **100% native speed** in `vLLM`, `SGLang`, `TensorRT-LLM`, and `llama.cpp` with zero custom serving code.
- For **multi-tenant SaaS serving** (hundreds of unmerged customer adapters sharing one frozen 70B backbone in a single `vLLM` batch), we specify a segmented token-grouped BSR-16 Triton kernel (`sgmv_bsr16`) matching Punica's `sgmv_shrink`/`sgmv_expand` interface.

---

## 4. Verification & Scientific Audit Gates

Every Phase 3 stage is gated by automated `pytest` verification before benchmarking:
1. **Triton Numerical & Gradient Parity (`test_triton_bsr16.py`):**
   - Max absolute error vs. dense materialization `< 1e-5` in `fp32` and `< 2e-3` in `bf16` across asymmetric shapes (`(3584, 3584)`, `(512, 3584)`, `(18944, 3584)`), variable sequence lengths, and `torch.autograd.gradcheck`.
2. **Throughput & Peak-VRAM Gate (`bench_triton_speed.py`):**
   - Verify `BSRSparseLinear` (`block16`, $r=8$) allocates **zero** `(d_out, d_in)` autograd buffers, cuts peak adapter VRAM by `>5×` vs. Phase-2 scatter-dense `SparseMaskLinear`, and achieves within `1.0×–1.25×` of PyTorch `LoRA (r=8)` wall-clock step time on RTX 4080 SUPER.
3. **Bit-Exact Budget Parity ($K$) & Checkpoint Round-Trip (`test_hf_roundtrip.py`):**
   - Assert exact integer float count $K$ across `LoRA`, `RoSA-baseline`, `Depin-CFisher-IP (block16)`, and `Hybrid-LoRA-CFisher (block16)`, and bit-exact logits before/after `save_pretrained` $\to$ `from_pretrained` $\to$ `merge_and_unload`.
