# Fractal-PEFT: Core Experimental Design & Falsifiable Hypotheses (H1–H4)

**Core Research Question:** Does constraining neural fine-tuning updates $\Delta W = M(f) \odot U$ to a **spanning inertial invasion-percolation cluster** of tunable fractal dimension $D_f(f) \in [1.01, 1.896]$ provide a measurable inductive bias over **LoRA**, **Uniform Random Sparsity**, and **Disconnected Fisher Top-$K$**—and does the optimal fractal dimension $D_f^*$ shift systematically across task domains (locomotion vs. vision vs. symbolic routing)?

**Theoretical Foundation:**
- **Öncü Kayalar and Ayşe Erzan**, *"Dynamics of pinned interfaces with inertia,"* **Physical Review E** 60(6), 7600–7603 (1999). DOI: `10.1103/PhysRevE.60.7600`.
- Self-contained Numba implementation of inertial 2D site invasion percolation (`inertia_force`, `field_bias`, `_directional_inertia_weight`, `box_count_df_numba`) is provided in `src/fractal_peft/ip_kernels.py`.

---

## 1. Project Structure

- **Hardware:** AMD Ryzen 7 9700X (16 threads) + NVIDIA GeForce RTX 4080 SUPER (16 GB VRAM, CUDA 12.x)
- **Toolchain:** Python 3.12 via `uv`, PyTorch (CUDA), `numba`, `timm`, `torchvision`, `gymnasium[mujoco]`, `scipy`, `matplotlib`, `pytest`, `ruff`.

```text
fractal-peft/
├── pyproject.toml
├── Makefile
├── DESIGN.md
├── README.md
├── src/fractal_peft/
│   ├── __init__.py
│   ├── ip_kernels.py        # Standalone Numba O(N log N) inertial & Fisher-guided IP + exact-K masks
│   ├── ordering.py          # Cosine-similarity / spectral Fiedler row-col ordering & random-perm control
│   ├── adapters.py          # PyTorch wrappers: LoRALinear, SparseMaskLinear (1x1 & 16x16 block-sparse)
│   ├── fisher.py            # 2-minibatch empirical Fisher sensitivity landscape S_ij
│   ├── metrics.py           # Box-count D_f, effective rank erank(ΔW), spanning-path & forgetting metrics
│   └── tasks/
│       ├── __init__.py
│       ├── walker.py        # Domain 1: MuJoCo Walker2d morphological/terrain adaptation
│       ├── vision.py        # Domain 2: ViT-Small/16 fine-grained domain shift (DTD & EuroSAT)
│       └── symbolic.py      # Domain 3: Causal Transformer modular-rule & routing shift
├── scripts/
│   ├── run_suite.py         # Sequential GPU benchmark runner with JSONL/CSV logging
│   └── plot_results.py      # Publication figures: Score vs. D_f(f), erank spectra, forgetting curves
└── tests/
    ├── test_exact_budget.py # Asserts bit-exact parameter count parity K across all 7 methods
    └── test_masks_and_ip.py # Asserts spanning connectivity, D_f monotonicity, and permutation invariance
```

---

## 2. Four Falsifiable Scientific Hypotheses

| ID | Hypothesis | Prediction | Falsification Criterion |
|---|---|---|---|
| **H1** | **Spanning Full-Rank vs. Bottleneck/Islands** | At matched parameter budget $K$, spanning fractal masks avoid LoRA's rank cap ($\text{erank}(\Delta W) \gg r$) and beat disconnected `Random-Sparse` at low density ($\le 2\%$). | `Random-Sparse` $\ge$ `Fractal-IP` across all $f$ and tasks. |
| **H2** | **Task-Specific Optimal $D_f^*$** | Optimal $D_f(f)$ shifts by task structure:<br>• **Symbolic routing:** $D_f^* \approx 1.15\text{–}1.35$ ($f \in [6, 18]$)<br>• **Walker2d locomotion:** $D_f^* \approx 1.45\text{–}1.60$ ($f \in [3, 6]$)<br>• **ViT texture/domain shift:** $D_f^* \approx 1.75\text{–}1.88$ ($f \in [1.0, 2.0]$) | Best $D_f$ is invariant across all three domains within error bars. |
| **H3** | **True Functional Geometry (Permutation Ablation)** | Growing the 2D fractal mask on **spectrally sorted neuron axes** (`Fractal-IP-Ordered`) outperforms randomly permuting rows/cols of the *exact same* fractal mask (`Fractal-IP-Permuted`). | `Fractal-IP-Ordered` $\approx$ `Fractal-IP-Permuted` (meaning only degree distribution, not 2D fractal locality, mattered). |
| **H4** | **Fisher-Guided Inertial IP** | Running inertial IP over normalized empirical Fisher sensitivity $S_{ij}$ (`Fisher-IP`) beats naive disconnected `Fisher-TopK` (*FISH Mask*) in the ultra-sparse regime ($0.25\%\text{–}1\%$) by preventing severed multi-layer paths. | `Fisher-TopK` $\ge$ `Fisher-IP` at all sparsity levels. |

---

## 3. Mask Construction & Exact Parameter-Budget Matching

### Pipeline per Target Linear Layer $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$
1. **Spectral Neuron Ordering (`ordering.py`):**
   - Compute row and column cosine-similarity Laplacians of frozen $W_0$ once before fine-tuning.
   - Sort rows and columns by their **Fiedler vector** (2nd smallest Laplacian eigenvector) via $(\pi_r, \pi_c)$ so adjacent lattice coordinates $(i, i+1)$ correspond to functionally correlated features.
2. **Quenched or Fisher Substrate (`fisher.py`):**
   - `Fractal-IP`: uniform random weights $R_{ij} \sim \mathcal{U}(0, 1)$.
   - `Fisher-IP`: empirical Fisher sensitivity $S_{ij} = \mathbb{E}[(\partial \mathcal{L} / \partial W_{ij})^2]$ accumulated over 2 calibration mini-batches, rank-normalized onto $(0, 1)$ (into element grid $d_{\text{out}} \times d_{\text{in}}$ or tile-pooled grid $(d_{\text{out}}/16) \times (d_{\text{in}}/16)$).
3. **Exact-$K$ Inertial Invasion Percolation (`ip_kernels.py`):**
   - Every adapter method MUST train the **exact same integer number of floats $K$** (matching LoRA rank $r$, i.e. $K = r(d_{\text{out}} + d_{\text{in}})$, rounded to a multiple of $256$ in $16 \times 16$ block-sparse mode so even LoRA's comparison budget is exact or matched within $<0.5\%$, and strictly equal across all sparse/fractal methods).
   - **High-$f$ regime (single breakthrough mass $< K$):** After a lightning/tear filament reaches breakthrough, nucleate the next filament from the highest-weight uninvaded top-row site and continue invading until active count equals exact $K$.
   - **Low-$f$ regime (unrestricted breakthrough mass $> K$):** Extract the shortest spanning breakthrough path (via parent pointers recorded during invasion) first, then fill the remaining quota up to exact $K$ in chronological invasion-step order around the spanning backbone.
4. **Unpermute Axes:** Apply $(\pi_r^{-1}, \pi_c^{-1})$ to map the mask back onto $W_0$'s native coordinates. For the `Fractal-IP-Permuted` ablation, apply a random uniform row/column permutation instead of $(\pi_r^{-1}, \pi_c^{-1})$.

---

## 4. Benchmark Matrix (7 Methods × 2 Granularities × 3 Domains)

### Compared Methods (Matched Budget $K$ at LoRA Rank $r \in \{4, 8\}$)
1. `LoRA` — $\Delta W = \frac{\alpha}{r} B A$
2. `Random-Sparse` — Uniformly sampled $K$ entries or $K_b$ $16\times 16$ tiles
3. `Fisher-TopK` — Top-$K$ empirical Fisher entries or tiles (*FISH Mask* baseline)
4. `Fractal-IP(f)` — Quenched inertial IP on spectrally ordered $W_0$, $f \in \{1.0, 2.2, 4.2, 8.0, 18.0\}$ (with `field_bias` $E$ calibrated so $D_f$ spans $\approx \{1.84, 1.68, 1.52, 1.25, 1.03\}$)
5. `Fractal-IP-Permuted(f)` — Ablation: identical fractal cluster on randomly permuted axes
6. `Fisher-IP(f)` — Inertial IP invading the empirical Fisher landscape $S_{ij}$, $f \in \{1.0, 4.2, 8.0, 18.0\}$
7. `Full-FT` — Unconstrained 100% fine-tuning ceiling

### Task Suites
1. **Domain 1 — Articulated Walker Locomotion (`tasks/walker.py`):**
   - Pretrain a 4-layer Policy + Forward-Dynamics MLP-ResNet ($d=256$) on clean `Walker2d-v5` rollouts.
   - Adapt under morphological + surface perturbation (**2.2× heavy/weakened right leg + 0.45× low-friction floor**) from scarce adaptation trajectories.
   - Metrics: Adapted rollout return / dynamics MSE, survival horizon, and base-environment retention.
2. **Domain 2 — Visual Domain Shift (`tasks/vision.py`):**
   - Pretrained `ViT-Small/16` (`vit_small_patch16_224`, $d=384$) targeting QKV and MLP `fc1`/`fc2` linear layers (classifier head trained identically across all methods).
   - Few-shot fine-tuning on **DTD (Describable Textures)** and **EuroSAT** subsets.
   - Metrics: Top-1 test accuracy, effective update rank $\text{erank}(\Delta W) = \exp(H(\sigma / \lVert\sigma\rVert_1))$, singular spectrum decay.
3. **Domain 3 — Symbolic Compositional Routing (`tasks/symbolic.py`):**
   - 4-layer Causal Transformer ($d=256$, 4 heads) pretrained to $>99\%$ accuracy on 4 compositional modular-sequence operations.
   - Fine-tune on 512 examples where 1 operator changes its compositional routing rule while 3 sibling operators remain unchanged (not shown during fine-tuning).
   - Metrics: New-rule test accuracy + **Sibling-rule retention accuracy (catastrophic forgetting measure)**.

### Fair Learning-Rate Protocol
Product parameterization (`LoRA` $BA$) and zero-initialized sparse additive updates ($M \odot U$) have different gradient scales under AdamW. Before the 5-seed test evaluation, calibrate LR over $\{3\times 10^{-4}, 1\times 10^{-3}, 3\times 10^{-3}, 1\times 10^{-2}\}$ on a held-out validation split per method class.

---

## 5. Four-Stage Verification & Execution Workflow

1. **Stage 1 — Core Fractal Adapter Engine:**
   - Run `uv sync`, implement `ip_kernels.py`, `ordering.py`, `fisher.py`, `adapters.py`, and `metrics.py`, and pass `tests/test_exact_budget.py` + `tests/test_masks_and_ip.py`.
2. **Stage 2 — Benchmark Task Modules:**
   - Build and smoke-test `tasks/walker.py` (locomotion), `tasks/vision.py` (ViT domain shift), and `tasks/symbolic.py` (modular routing).
3. **Stage 3 — Automated Scientific Audit:**
   - Verify exact parameter-count parity (`K` identical across methods), zero train/test leakage, LR calibration fairness, and `Ordered` vs. `Permuted` ablation integrity.
4. **Stage 4 — Full RTX 4080 SUPER Sweep, Analysis & Figures:**
   - Run multi-seed benchmarks sequentially on GPU (for clean VRAM & clock stability), save raw JSONL/CSV logs under `results/`, generate publication figures (`docs/figures/`), and summarize findings honestly (including any null or surprising results) in `README.md` and `RESULTS.md`.
