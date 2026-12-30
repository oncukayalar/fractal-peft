# Spanning Inertial Invasion-Percolation Masks for Parameter-Efficient and Continual Neural Fine-Tuning

**Visual Paper Guide** · Companion to [paper/main.pdf](../paper/main.pdf) and [paper/MANUSCRIPT.md](../paper/MANUSCRIPT.md)  
**Author:** Öncü Kayalar* · December 2026  
*\*Patent pending (Dutch Priority Application No. 4003652, filed 24 December 2026).*

This guide mirrors every section, heading, equation, table, and result from the paper in plain, direct language. Every figure, supplementary diagnostic plot, custom animation, and flowchart maps directly to the algorithm actually run in the experiments.

---

## Abstract

Fine-tuning a large neural network under a tiny memory budget forces three competing needs into conflict: changing enough directions to learn hard new tasks, reaching every input and output channel, and leaving older knowledge intact. Standard low-rank adaptation (LoRA) updates every weight in a matrix through a narrow rank bottleneck, which limits complex rewiring and gently shifts existing skills. Greedy sparse selection (FISH Mask) concentrates edits on a few loud rows and columns, leaving quieter channels untouched. Unshielded hybrids (RoSA) combine both habits and collide repeatedly on shared pretrained hubs, accelerating forgetting.

Fractal-PEFT borrows a statistical-physics growth rule from pinned interfaces with inertia to carve exact-budget sparse masks (ΔW = M(f) ⊙ U) on a 2D weight grid. One knob (inertia f) smoothly shifts mask geometry from dense critical sponges (unconstrained breakthrough fractal dimension D_f^int ≈ 1.73) to narrow, straight filaments (1.08; finite-budget masks stay in [1.42, 1.56]), raising effective update rank to 17×–51× LoRA's ceiling. Across sequential tasks with no replay data, porous obstacle maps steer new edits around protected weights, Coulomb repulsion spreads connections across neurons, perimeter depinning swaps dead-end branches for stronger neighbors, and custom Triton Block Sparse Row kernels (BSR-16 and 2-tile-packed BSR-8) run sparse tiles directly on Tensor Cores.

Across 2,458 single-GPU stage and calibration runs:

- **Single-layer speed and memory:** Isolated Triton BSR-16 layers run 21%–32% faster than PyTorch LoRA with 40%–43% lower workspace memory (BSR-8 runs 19%–26% faster). Full 7B continual training trajectories take 4%–43% longer wall-clock time because frozen matrix multiplies, attention, two-pass Fisher estimation, and midpoint depinning dominate total runtime.
- **4-bit in-place merging (Qwen2.5-1.5B):** Sparse 16×16 adapters survive direct rounding back into 4-bit NormalFloat (NF4) weights (34.48% hybrid, 32.81% sparse-only), whereas dense LoRA rounds back to zero change (0.00%).
- **7B continual merging (Qwen2.5-7B, 4 stages):** Depin-CFisher-IP (8×8) reaches 73.23% 4-domain accuracy (+3.96 pp over val-NLL LoRA; +11.15 pp over matched RoSA; n=3 seeds, uncorrected p ≤ 0.0363), −0.14 pp backward transfer, and 0.00 pp loss on a 200-item 5-shot MMLU slice.
- **Scaling, 8 stages, and a second model family:** WikiText-2 perplexity stays lower across all five budget octaves (r ∈ {2,…,32}, p ≤ 0.0135), 8-stage continual merging leads LoRA by +17.97 pp, and Mistral-7B-v0.3 leads LoRA by +6.98 pp and RoSA by +46.67 pp, with a −2.50 pp (8×8) / −2.17 pp (16×16) MMLU trade-off against LoRA.

**Keywords:** Parameter-Efficient Fine-Tuning (PEFT) · Continual Learning · Invasion Percolation · Block-Sparse Tensor Cores · Model Merging · 4-Bit Quantization · Large Language Models · Statistical Physics

![LoRA vs RoSA vs Fractal-PEFT matrix animation](animations/anim1_lora_vs_rosa_vs_fractal_matrix.gif)

*Plain-English visual cue: amber clouds mark important pretrained weights (knowledge hubs). LoRA paints a thin pink wash across all 100% of coordinates. RoSA / greedy Fisher Top-K packs red dots straight onto the loud amber hubs with zero spanning paths. Fractal-PEFT grows a cyan connected network through the open dark corridors around the hubs and locks a gold spanning backbone at the exact same float budget K.*

---

## 1. Introduction

Every linear layer inside a neural network stores a pretrained weight matrix W_0 of size d_out × d_in. Fine-tuning under a strict parameter budget K ≪ d_out · d_in means choosing which small set of numbers are allowed to move.

**1. Low-Rank Adaptation (LoRA)** [1] multiplies two thin boundary strips (ΔW = (α/r) B_LoRA A_LoRA) containing K = r(d_out + d_in) numbers total. The update can move along at most r independent directions (a low-rank bottleneck), yet when multiplied together it changes 100% of entries in W_0. Without replaying old data, that global smear gradually shifts unrelated skills [2].

**2. Fixed Sparse Masks (Random-Sparse and Fisher-TopK)** [3] edit only K individual coordinates (ΔW = M ⊙ U, where M holds K ones and zeros everywhere else). Think of a linear layer y = Wx not as a pixel image where signals trudge slowly between neighbors, but as a two-sided switchboard linking every input wire directly to every output wire in a single hop. Even at 0.2%–6% density, an average neuron touches 2r ≥ 2 wires, enough to form a giant connected switchboard—which is how uniform Random-Sparse reaches high effective rank. Greedy Fisher Top-K instead picks the K largest estimated squared gradients (S_ij = E[(∂L/∂W_ij)²]). Because each sample's weight gradient is a rank-one outer product of output error times input activation, large scores cluster onto a few high-magnitude rows and columns, starving most quiet channels.

In statistical physics, invasion percolation [4] and self-organized critical depinning [5] grow a connected cluster by always stepping into the weakest adjacent barrier. In a numerical study of 1+1D driven interfaces in the directed percolation depinning (DPD) class, **Öncü Kayalar** and **Ayşe Erzan** [6] added a tip inertia factor f ≥ 1 pushing forward at the active growing edge. Stronger inertia straightens the front up to a persistence length scaling as f^ψ (ψ ≃ 1.3), shifting roughness α from ≈ 0.63 toward 1 and growth β toward 3/4. Standard 2D site invasion percolation without trapping has fractal dimension D_f = 91/48 ≈ 1.896 (≈ 1.82 with trapping). Our 2D directed-field max-heap surrogate adapts that inertia knob to weight matrices, dialing unconstrained breakthrough dimension D_f^int(f) smoothly from porous sponges (1.73 ± 0.04 at f=1.0) through branched trees (1.58 ± 0.06 at f=4.2) down to narrow filaments (1.08 ± 0.05 at f=18.0) on 256×256 uniform grids.

```mermaid
flowchart LR
    subgraph Synthesis["Offline Mask Synthesis (2D Grid Surrogate)"]
        A["Weight Shape (d_out x d_in) + Scores"] --> B["2D Inertial Percolation Growth"]
        B --> C["Exact-K Binary Mask M (100% Short-Axis Coverage)"]
    end
    subgraph Execution["Online Layer Execution (One-Hop Bipartite Map)"]
        X["Input Vector x (d_in)"] --> W["Frozen W0 + Sparse M * U"]
        C -. "Fixes active coordinates" .-> W
        W --> Y["Output Vector y (d_out) in ONE Hop"]
    end
```

*Important mental model check: the 2D grid walk only chooses which entries of the mask M are turned on before training (and once at midpoint depinning). During actual inference and training, activations never walk through a 2D maze—they cross the linear layer in one standard matrix-vector hop.*

Four core hypotheses structure the study:

| Hypothesis | Everyday Meaning | Tested Question |
| :--- | :--- | :--- |
| H1 | Escaping the rank bottleneck | Do exact-K spanning sparse masks reach far higher effective rank than LoRA and prevent collapse on discrete routing? |
| H2 | Matching shape to task | Does the best inertia f* (and fractal dimension D_f) shift systematically from sponges on smooth images to filaments on discrete symbols? |
| H3 | Does row/column sorting matter? | Does sorting weight axes by pretraining similarity (static Fiedler) or task gradient covariance beat random index shuffling? |
| H4 | Connected vs. hub-heavy Fisher | Does forcing Fisher-guided masks to span every short-axis channel beat disconnected greedy Fisher Top-K? |

We then add porous obstacle maps (protecting prior skills across stages), Coulomb repulsion (spreading load across neurons), vein sealing (hard-zeroing previously used tiles), perimeter depinning (swapping weak dead-end branches), and fused Triton BSR-16/BSR-8 kernels across Grouped-Query Attention (GQA) and SwiGLU MLP layers up to Qwen2.5-7B [8] and Mistral-7B-v0.3 [9], evaluated on public MMLU [10] and GSM8K [11] slices plus in-place 4-bit NF4 merging.

![Figure 1: Exact-K porous-media mechanism overview](figures/fig0_porous_mechanism_overview.png)

*Paper Figure 1 (synthesized 96×96 grid at K = 384, r = 2): (A) LoRA smears a rank-2 update over every cell and hub. (B) Greedy Fisher-TopK hits prior hubs on 76.8% of its active sites with 0% spanning. (C) Depin-CFisher-IP (f=4.2, β=2.0, γ=1.8) bends around hubs (0.0% hits), spans top-to-bottom via its gold backbone, swaps 58 weak perimeter sites (15%), and reaches effective rank 16.9 on synthetic i.i.d. Gaussian weights. (D) Four sequential pre-depinning stage invasions (T1–T4) route around hubs and sealed veins with 0.0% hub hits and 0.0% stage overlap.*

### 1.1 Related Work and Novelty Positioning

**(1) Sparse and Regrowth PEFT:** Previous sparse fine-tuning methods pick weights using L_0 penalties (*Diff Pruning* [12]), greedy Fisher Top-K (*FISH Mask* [3], *Child-Tuning* [13]), lottery-ticket masks (*LT-SFT* [14]), RigL-style [15] dynamic rewiring (*SpIEL* [16]), submatrix selection (*SMT* [17]), or co-permuted blocks (*S²FT* [18]). None require spanning paths across a layer, and perimeter depinning here confines regrowth to the 4-connected edge of the cluster while keeping its spanning backbone locked.

**(2) Low-Rank + Sparse Hybrids:** *RoSA* [19] pairs LoRA with greedy Top-K sparse residuals to boost single-task accuracy. Hybrid-LoRA-CFisher instead combines a rank-1 LoRA branch with a porous-media percolation mask to curb forgetting when no replay data is kept.

**(3) Flow Conservation and Expanders:** *SynFlow* [20] preserves path flow during pruning, and *Deep Expander Networks* [21] build sparse expanders at initialization. Coulomb-repulsive invasion percolation builds spanning paths and balanced degree distributions together for fine-tuning.

**(4) Low-Forgetting Continual Fine-Tuning:** *EWC* [22] penalizes movement across all weights densely via Fisher scores. *Sparse Memory Finetuning* [23] needs custom Product-Key Memory layers and TF-IDF routing. Contrastive-Fisher-IP drops straight onto standard linear layers and merges back into the base checkpoint with zero extra inference parameters.

---

## 2. Exact-K Inertial Percolation Formulation

### 2.1 Inertial Site Invasion Kernel

Every linear layer of raw shape H_raw × W_raw is viewed either element-by-element (d_out × d_in) or in square B×B hardware tiles ((d_out/B) × (d_in/B) for B ∈ {8, 16}, dividing evenly on all tested block-sparse layers). If a matrix is taller than it is wide (H_raw > W_raw), we transpose it during mask growth so growth always bridges the shorter dimension: H = min(H_raw, W_raw) and W_lat = max(H_raw, W_raw). That orientation forces every single bottleneck neuron on the short side to get at least one active connection (d_i ≥ 1). Afterward, the mask is transposed back.

Each grid site (i, j) holds a permeability score p_ij ∈ (0, 1]—high means easy to enter:

- **Fractal-IP(f):** independent uniform random draws U(0, 1).
- **Fisher-IP(f):** empirical cumulative distribution function (CDF) rank-normalization q_{S,ij} (sorting all raw Fisher scores from smallest to largest and mapping them evenly to (0, 1], erasing extreme outlier spikes).
- **Contrastive-Fisher-IP:** rank-normalized porous permeability after suppressing protected prior-knowledge regions (Section 2.4).
- **Block-sparse tiles:** Fisher scores averaged inside each B×B tile before ranking.

Growth starts with all top-row sites (i = 0) queued inside a binary max-heap and advances toward the bottom row (i = H − 1) in O((N + K) log N) time when repulsion γ = 0. Each newly entered site adds its unvisited 4-neighbors to the heap. For f > 1, right after entering (i_last, j_last), adjacent candidate sites receive a temporary directional multiplier calibrated once on uniform 256×256 grids (never retuned on tasks) with E = 0.72:

- ω(Δi; E) = 1 downward (Δi = +1); max(0, 1 − 0.55 E) = 0.604 sideways (Δi = 0); max(0, 1 − 1.35 E) = 0.028 upward (Δi = −1). **(Eq. 1)**
- p_eff(i′, j′) = [1 + (f − 1) · ω(Δi; E)] · p_rep(i′, j′). **(Eq. 2)**

Three concrete details distinguish this fast surrogate from exact classic 1/f resistance division: (i) boosted scores p_eff can exceed 1 while heap keys stay ≤ 1, guaranteeing the growing tip grabs any downward neighbor above 1/f (e.g., > 0.238 at f = 4.2); (ii) ω(Δi; E) favors the fixed downward axis rather than the previous step's velocity vector; and (iii) Coulomb degree repulsion (γ > 0) divides each site's score by [1 + γ(d_i/d̄_i + d_j/d̄_j)] using live row/column active counts and lazy heap re-keying (O((N + K + R_rekey) log N)).

![Inertial invasion percolation and perimeter depinning animation](animations/anim2_invasion_percolation_physics.gif)

*Plain-English visual cue: the exact same random grid reacts to three inertia settings at identical K = 448. Higher f pushes growth straighter downward into multiple narrow threads (multi-filament), while low f meanders sideways like a sponge. The fourth panel freezes the gold spanning path at epoch E/3, trims the weakest 15% dead-end sites (red), and regrows 67 fresh perimeter sites (green) without changing K or losing surviving AdamW momentum. Note: the displayed D_f^mask values measure finite-budget 56×56 masks, not the unconstrained 256×256 D_f^int crossover plotted in Figure 2B.*

### 2.2 Bit-Exact Budget Matching (K = r(d_out + d_in))

Real experiments require exact integer parameter parity with LoRA(r), not an approximate sparsity percentage. Because an unconstrained percolation breakthrough mass N_break(f) almost never equals the target budget K_site (K for elements, K_b = K/B² for tiles), the kernel handles both overshoot and undershoot cleanly:

**Pruned-Backbone Regime (N_break(f) > K_site, low f):** At low inertia, the cluster spreads wide before touching row H − 1 and exceeds the budget. Parent pointers trace the invasion lineage P_span back from row H − 1 to row 0. If P_span itself exceeds K_site, a 4-connected breadth-first search (BFS) shortest geodesic replaces it (truncating with spanned = false only if even the shortest straight path exceeds K_site—explaining why Walker2d r = 1 at K = 512 on 256² spans 67.5%–87.5% of layers). P_span locks in gold, and the remaining K_site − |P_span| slots expand outward along the cluster in ascending invasion-time order, trimming excess dead-end branches.

**Multi-Filament Regime (N_break(f) < K_site, high f):** At high inertia, the first thread darts across row H − 1 using far fewer than K_site entries. The kernel keeps it and launches additional threads from unvisited top-row seeds until exact support ‖M‖_0 = K_site is reached.

```mermaid
flowchart TD
    S["Run Inertial Invasion From Row 0"] --> C{"Breakthrough Mass N_break vs Budget K_site"}
    C -- "N_break > K_site (Low f)" --> L1["Trace Parent-Pointer Lineage P_span"]
    L1 --> L2{"Is |P_span| > K_site?"}
    L2 -- Yes --> L3["Replace With Shortest 4-Connected BFS Path"]
    L2 -- No --> L4["Lock Gold P_span"]
    L3 --> L4
    L4 --> L5["Expand by Ascending Invasion Time Until Exact K_site"]
    C -- "N_break < K_site (High f)" --> H1["Keep First Fast Filament"]
    H1 --> H2["Nucleate New Unvisited Row-0 Seeds"]
    H2 --> H3["Stop at Exact Integer Support = K_site"]
    L5 --> DONE["Final Exact-K Binary Mask M"]
    H3 --> DONE
```

![Exact-K two-regime matching animation](animations/anim5_exact_k_two_regimes.gif)

*Real Numba kernel trace on a 56×56 lattice at K = 448. Left (f = 1.0): unconstrained breakthrough hits 976 sites (> 448), locks the 119-site gold lineage, and refills chronologically to 448 while pruning 528 overflow sites (dim red). Right (f = 18.0): the first gold filament crosses in just 90 sites (< 448), then new emerald row-0 filaments launch sequentially until hitting exactly 448.*

![Figure 2: Exact-K inertial invasion-percolation masks and fractal crossover](figures/fig1_fractal_masks_and_df.png)

*Paper Figure 2 (256×256 uniform grids, exact K = 4,096): (A1–A5) Single realizations shifting from spongy (f = 1.0) to filamentous (f = 18.0). (B) Unconstrained breakthrough dimension D_f^int(f) drops monotonically from 1.73 to 1.08, while finite-budget D_f^mask(f) stays inside [1.42, 1.56]. (C) Connected component count peaks near f = 6.0 (~12.5 threads) as masks transition from pruned single backbones (f ≤ 1.5) to multi-filament bundles.*

### 2.3 Axis Ordering and Effective Update Rank

Two neurons placed side by side in a weight matrix can have completely arbitrary row/column indices. To test whether grouping similar neurons together helps, we apply index permutations (π_row, π_col) around the exact same 2D cluster M_ord (preserving K and row/column degree distributions identically):

**1. Static W_0 Fiedler (Fractal-IP):** Computes the Fiedler eigenvector v_2 [24]—a graph-layout coordinate placing strongly correlated rows or columns next to each other—from the k-nearest-neighbor (k_nn = 32) cosine similarity graph of frozen W_0 (using signed-RMS tile summaries for block-sparse adapters, and sparse eigsh with a 10⁻⁴ path floor when n > 2,048).

**2. Random Permutation Control (Fractal-IP-Permuted):** Shuffles rows and columns randomly instead of using v_2. Comparing Fractal-IP against this control isolates whether 2D contiguity of similar weights actually helps.

**3. Dynamic Gradient-Covariance Fiedler (Fractal-IP-Grad, Fisher-IP-Grad):** Builds the similarity graph from task gradients (C_row = E[GGᵀ], C_col = E[GᵀG]) over 8 shuffled training micro-batches, placing co-moving neurons adjacent to each other.

Adapters store only the active 1D vector θ ∈ ℝ^K, initialized to zero so the model starts identically to W_0. To measure how many independent directions an update actually uses (instead of raw parameter count), we compute Roy–Vetterli effective rank [25]: erank(ΔW) = exp(−∑ σ̃_k ln σ̃_k), where σ̃_k are normalized singular values (a rank-1 update has erank = 1; spreading energy evenly across 200 singular values gives erank = 200).

### 2.4 Porous-Media Solidification, Vein Sealing & Perimeter Depinning

All porous-media contrastive adapters lock inertia at f = 4.2, obstacle exponent β = 2.0, and Coulomb repulsion γ = 1.8. High-importance coordinates from general pretraining (q_prior) act like impermeable rocks. In a single stage, Contrastive-Fisher-IP multiplies task sensitivity by remaining openness: C_ij = q_task,ij · max(1 − q_prior,ij, 1/N)^β.

Across sequential stages t = 1,…,T, a persistent rock map R^(t) starts from the 32-sequence Universal Prior Anchor Pack and solidifies each finished stage. In **Global solidification** (Depin-CFisher-IP Global, default in Sections 4.4–4.6 and 4.8), Eq. (3) raises rock hardness across the matrix:

- C^(t)_ij = q^(t)_task,ij · max(1 − R^(t−1)_ij, 10⁻⁶)^β,
- R^(t)_ij = min(1 − 10⁻⁶, max(R^(t−1)_ij, λ_t · q^(t)_task,ij)), **(Eq. 3)**

with β = 2.0 and λ_t = 0.90. Notice pore openness (1 − R_ij) is clamped before squaring, then open pores are rank-normalized a second time onto (0, 1] so heavy-tailed Fisher scores stay evenly scaled and (f, E, γ) keep consistent behavior across layers.

In **invaded-channel mineral precipitation** (Depin-CFisher-IP Vein, Section 4.7), only tiles actually used in the final post-depinning mask supp(M^{(t)}) turn into rock, and a cumulative binary vein mask V^{(t−1)} hard-zeroes them for all later stages whenever at least K_b open tiles remain (Eq. 4):

- R^(t)_ij = min(1 − 10⁻⁶, max(R^(t−1)_ij, 0.98)) on supp(M^{(t)}), unchanged elsewhere;
- C̃^(t)_ij = 0 on V^{(t−1)} if |V^{(t−1)}| ≤ N_tile − K_b, else C^(t)_ij. **(Eq. 4)**

Because (1 − 0.98)² = 4×10⁻⁴ still leaves a tiny nonzero crack, hard-zeroing V^{(t−1)} guarantees exact 0.00% tile reuse across stages (and gracefully falls back to soft porous openness if remaining open tiles ever drop below K_b).

```mermaid
flowchart TD
    S0["Stage 0: 32-Sequence Anchor Pack -> Base Rock Map R0"] --> S1["Stage t: Estimate Task Tile-Fisher q_task"]
    S1 --> S2["Compute Openness C = q_task * (1 - R)^2 (zero on V if Vein mode)"]
    S2 --> S3["Rank-Normalize Open Pores -> Inertial IP Exact-K Mask M"]
    S3 --> S4["Train First Half -> Lock Spanning Backbone"]
    S4 --> S5["Perimeter Depinning: Prune 15% Weakest, Regrow 15% Adjacent"]
    S5 --> S6["Train Second Half -> Merge W = W + Delta W"]
    S6 --> S7["Solidify Rocks (Eq. 3 Global or Eq. 4 Vein) -> Next Stage t+1"]
    S7 --> S1
```

During **backbone-locked thermal depinning**, we lock P_span, remove round(0.15 · K_site) weakest non-backbone entries (by |ΔW_ij| for elements or Frobenius norm ‖ΔW_B‖_F for tiles), and pull in the same count of highest-permeability unvisited 4-neighbors on the cluster edge. Surviving entries keep their AdamW momentum; newly grown entries zero first moment and inherit the mean surviving second moment (exp_avg_sq). Single-stage runs depin at one-third of epochs using live gradients; continual block-sparse 7B runs depin at midpoint reusing stage-start contrastive permeability to avoid an extra 7B Fisher sweep. **Hybrid-LoRA-CFisher** picks the smallest LoRA rank c ∈ {1,…,r−1} leaving (r−c)(d_out + d_in) divisible by B², yielding a 1+(r−1) split on Symbolic and all LLMs, and a 2+6 split on the 24 ViT-Small MLP projections in 16×16 mode at r = 8.

![Continual porous merging animation](animations/anim3_continual_porous_merging.gif)

*Real PorousObstacleRegistry (Global mode, Eq. 3) routing four sequential task masks around amber Stage-0 anchor hubs without replay data, paired with measured 3-seed Qwen2.5-7B retention after all four merges.*

**Table 1:** Complete taxonomy of evaluated adapter variants at exact integer budget K = r(d_out + d_in).

| Variant (Plot Label) | Structure | Landscape | Rep. γ / Obst. R | Depin. |
| :--- | :--- | :--- | :--- | :--- |
| LoRA | Dense B_LoRA A_LoRA | None | None | No |
| Random-Sparse (Rand-Sp) | Sparse exact-K | Uniform random | None | No |
| Fisher-TopK (Fish-TK) | Sparse exact-K | Greedy top-K S_task | None | No |
| RoSA-Hybrid (RoSA) | LoRA + Top-K sparse | Greedy top-K S_task | None | No |
| Fractal-IP / Perm / Grad | Sparse IP (f ≥ 1) | Uniform U(0,1) | γ=0, none | No |
| Repulsive-Fractal-IP (Repuls-IP) | Sparse IP (f=4.2,18) | Uniform U(0,1) | γ=1.8, none | No |
| Depin-Fractal-IP (Depin-Frac) | Sparse IP (f=18) | Uniform U(0,1) | γ=1.8, none | 1/3 live |
| Fisher-IP / Grad (Fish-IP) | Sparse IP (f ≥ 1) | Rank-norm S_task | γ=0, none | No |
| Contrastive-Fisher-TopK (CFisher-TopK) | Sparse exact-K | Greedy top-K C_ij | γ=0, R^(0) (β=2) | No |
| Contrastive-Fisher-IP (CFisher-IP) | Sparse IP (f=4.2) | Rank-norm C_ij | γ=1.8, R^(0) (β=2) | No |
| Depin-CFisher-IP Global (Depin-CF) | Sparse IP (f=4.2) | Rank-norm C^(t)_ij | γ=1.8, Eq. 3 | Yes |
| Depin-CFisher-IP Vein (Vein) | Sparse IP (f=4.2) | Rank-norm C̃^(t)_ij | γ=1.8, Eq. 4 | Yes |
| Hybrid-LoRA-CFisher (Hybrid-CF) | LoRA + CFisher-IP | Rank-norm C^(t)_ij | γ=1.8, Eq. 3 | Yes |

### 2.5 Block-Spanning Ratio & Fused Triton BSR Kernels

Hardware Tensor Cores execute matrix math in square tiles (e.g., 16×16) rather than isolated single floats. Packing K = r(d_out + d_in) floats into B×B tiles yields K_b = K/B² tiles. On a wide rectangular layer, if K_b is smaller than the number of tile columns along the long side (max(d_out, d_in)/B), some long-axis channels become mathematically impossible to touch. That geometric cutoff defines the **Block-Spanning Ratio** (Eq. 5):

- η(B) = r(d_out + d_in) / (B · max(d_out, d_in)) ≥ 1  ⟺  B ≤ r(1 + min(d_out, d_in) / max(d_out, d_in)) ≡ B_crit. **(Eq. 5)**

On **Qwen2.5-7B** at r = 8, B_crit = 9.14 on the 56 GQA k,v projections (512×3584, giving sub-critical η(16) = 0.571), 9.51 on the 84 SwiGLU MLP projections (18944×3584, η(16) = 0.595), and 16.00 on the 56 square q,o projections (3584², η(16) = 1.00). Switching from 16×16 down to **8×8 tiles** multiplies tile count by 4× at identical float count K, pushing every layer into the super-critical zone (η(8) = 1.14–2.00). On **Mistral-7B-v0.3** (r = 8, wider GQA heads), B_crit = 10.00 (k,v) and 10.29 (MLP), so η(16) = 0.625–0.643.

```mermaid
flowchart LR
    X["Activations X (N_tok=1024)"] --> F["Forward SpMM (Active BSR Tiles Only)"]
    W["Frozen W0 (bf16 or 4-bit NF4)"] --> Y["Output Y = X W0^T + Delta_Y"]
    F --> Y
    DY["Upstream Grad dY"] --> BX["Lock-Free Transposed SpMM -> dX"]
    DY --> BG["Indexed SDDMM (2x 8x8 Tiles Packed Into 16x16 tl.dot) -> dU"]
    X --> BG
```

Our fused Triton 3.9 [7] kernels execute forward SpMM (sparse-by-dense multiply), lock-free transposed SpMM for input gradients, and indexed SDDMM (sampled dense-by-dense multiply) for tile gradients—packing pairs of 8×8 tiles directly into hardware 16×16 Tensor-Core instructions—alongside hook-streamed tile-Fisher accumulation (~102 MB on a 7B model).

![BSR-8 super-critical sizing and 4-bit NF4 depinning animation](animations/anim4_bsr8_and_qfractal_4bit.gif)

*Top left: 16×16 tiles on a 512×3584 Qwen2.5-7B projection run out of budget 57% across (43% of long-axis channels unreachable). Bottom left: 8×8 tiles at the exact same float count span 100% end-to-end. Right: in 4-bit NF4 merging, dense LoRA distributes tiny nudges that fall inside the shaded Voronoi deadzone around zero and round straight back to 0.000; sparse QFractal concentrates larger jumps onto fewer entries, pushing them across ±Δq/2 to lock into new 4-bit levels.*

**Table 2:** Audited bit-exact trainable adapter float budgets K across all eight benchmarks (2,458 runs total). Percentages divide K by adapted-projection parameters (Qwen2.5-1.5B: 154.1M across 112 q,k,v,o and 1.31B across 196 Attn+MLP; Qwen2.5-7B: 6.53B; Mistral-7B-v0.3: 6.98B). Identical unfrozen heads add +5,911 (Walker2d), +3,850 (EuroSAT), and +18,095 (DTD) floats to every method; Symbolic and all LLMs add 0 head floats. \*5-octave Qwen2.5-7B scaling also evaluates r ∈ {2, 4, 16, 32} (K = 5.05M, 10.09M, 40.37M, 80.74M/stage).

| Benchmark | Model (Layers) | r=1 (K) | r=8 (K) | Seeds | Metrics |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 1. Walker2d [26] | MLP-ResNet (8, 256²) | 4,096 (0.78%) | 32,768 (6.25%) | 5 | Pert. & Clean Return |
| 2. EuroSAT [27, 28] | ViT-S/16 (36, d=384) | 64,512 (0.33%) | 516,096 (2.65%) | 5 | 20-shot Top-1 Acc |
| 3. DTD [27, 29] | ViT-S/16 (36, d=384) | 64,512 (0.33%) | 516,096 (2.65%) | 5 | 8-shot Top-1 Acc |
| 4. Symbolic Shift | 4-L Causal Transf. (16, d=256) | 16,384 (0.52%) | 131,072 (4.17%) | 5 | Mod-19 OP_0, OP_1..3 |
| 5. Qwen2.5-1.5B [8] | 112 q,k,v,o (d=1536) | 272,384 (0.18%) | 2.18M (1.41%) | 3 | Titan-23, PPL, Math |
| 6. Qwen2.5-1.5B Cont. | 196 Attn+MLP | — | 9.23M (0.70%) | 3 | 4-Stg (bf16/NF4), BWT |
| 7. Qwen2.5-7B Cont. | 196 Attn+MLP | — | 20.19M (0.31%)\* | 3 | 4/8-Stg, MMLU, GSM8K |
| 8. Mistral-7B-v0.3 [9] | 224 Attn+MLP | — | 20.97M (0.30%) | 3 | 4-Stg, MMLU, GSM8K |

---

## 3. Experimental Protocol

```mermaid
flowchart LR
    TOT["2,458 Sequential Single-GPU Runs (2,150 Eval + 308 LR Calib)"] --> A["Core H1-H4: 1,448"]
    TOT --> B["Dynamic Ordering: 160"]
    TOT --> C["Qwen-1.5B Single-Task: 69"]
    TOT --> D["Porous/Depin/Hybrid: 237"]
    TOT --> E["Qwen-1.5B 4-Stg Cont.: 128"]
    TOT --> F["Qwen-7B 4-Stg (L4): 112"]
    TOT --> G["Qwen-7B 5-Octave (L4): 144"]
    TOT --> H["Qwen-7B 8-Stg (4080S): 96"]
    TOT --> I["Mistral-7B 4-Stg (4080S): 64"]
```

**Run Breakdown, Fisher Accumulation, and Hardware.** The 2,458 sequential single-GPU runs comprise 2,150 evaluation runs/stages plus 308 validation learning-rate (LR) calibration fits: 1,448 core H1–H4 (1,320 eval + 128 LR), 160 dynamic ordering, 69 Qwen2.5-1.5B single-task (57 eval + 12 LR), 237 porous/repulsion/depinning/hybrid (145 core + 36 LLM eval + 56 LR trials), 128 Qwen2.5-1.5B continual (96 stages + 32 LR), 112 Qwen2.5-7B 4-stage (84 stages + 28 LR), 144 Qwen2.5-7B 5-octave (108 stages + 36 LR across 27 trajectories), 96 Qwen2.5-7B 8-stage (12×8 stages reusing calibrated 7B LRs), and 64 Mistral-7B-v0.3 (48 stages + 16 ASLR). Empirical task Fisher uses 2 batches on core and single-task 1.5B, 8 micro-batches when co-estimating gradient covariance, and 32 examples (16 in 1.5B LR calib) on continual suites. Dedicated NVIDIA L4 (24 GB) GPUs ran 4-stage and 5-octave Qwen2.5-7B tracks; an RTX 4080 SUPER (16 GB) ran everything else. (Archive audit notes: lr_calibration_runs.jsonl holds 128 unique core fits plus 32 duplicate Walker2d alias rows; porous/hybrid JSONs store the 8 winning LRs across 56 fits; b1_scaling summary JSON stamps the local aggregation GPU name while logged base metrics confirm L4 execution.)

**Benchmarks and Evaluation Slices.** Vision uses ViT-S/16 on EuroSAT (satellite land cover) and DTD (textures). *Walker2d* stresses MuJoCo [26] bipedal locomotion under 2.2× right-leg mass/inertia, 1/2.2 weaker actuator gear, and 0.45× friction (unadapted return 357.7). *Symbolic Shift* modifies one modular-arithmetic rule OP_0 mod 19 while tracking zero-replay retention on unseen sibling rules OP_1..3. *Titan-23* generates 12 synthetic 2-step mod-23 chain-of-thought templates (336 train / 96 val / 240 test). *MathRet* checks 1-shot 2-step decimal arithmetic (60 items single-task; 90 continual). Continual suites march through disjoint enterprise domains (192 train / 48 val / 80 test each): T1_SQL, T2_Clinical, T3_Tool_API, T4_Titan, T5_Cypher_Graph, T6_Sec_Firewall, T7_K8s_Manifest, and T8_PromQL_Telemetry. Exact-match greedy decoding used a 112-token cap on T1_SQL in all logged runs (raised to 144 in current code). WikiText-2 [30] perplexity (lower is better; measures language fluency) uses 48 paragraphs (single-task 1.5B, base 17.27) or 32 paragraphs (continual 1.5B base 16.64; 7B base 10.32: L4 10.321, RTX 4080S 10.315). Public retention checks stratified 5-shot MMLU [10] (200 items, 10 subjects × 20) and 4-shot GSM8K [11] (100 items), strictly disjoint from the 32-sequence Universal Prior Anchor Pack (8 encyclopedic prose, 8 math derivations, 8 Python/SQL code, 8 JSON/tool turns truncated to 192 tokens).

**Optimization, ASLR, and Statistics.** All adapters train in bfloat16 (bf16) with AdamW [31] (α/r = 1; weight decay 10⁻⁴ Walker2d, 0.01 elsewhere; 4 epochs/stage and batch 16 in continual runs). RoSA-Hybrid (1+7) combines rank-1 LoRA with rank-7 greedy Top-K sparse residuals. Every family tunes LR separately on validation splits over 4-point grids ({3×10⁻⁴, 10⁻³, 3×10⁻³, 10⁻²} core PEFT; {3×10⁻⁵, 10⁻⁴, 3×10⁻⁴, 10⁻³} Full-FT; {10⁻⁴, 3×10⁻⁴, 10⁻³, 3×10⁻³} porous/depin and all LLMs). **Anchor-Safe LR calibration (ASLR)** on 7B tracks ranks candidates by validation accuracy first, then lowest post-merge negative log-likelihood (NLL) on the 32-sequence anchor pack—catching learning rates that silently hurt general knowledge. Non-ASLR tracks broke ties by task validation loss; 1.5B continual chose the smallest LR achieving peak Acc_val (scoring unmerged candidates on NF4). Sequential metrics track final average accuracy (AvgAcc_T), peak task accuracy right after learning it (Diag), **backward transfer** (BWT: average change from peak to final, closer to 0 = less forgetting), and mean cross-stage tile overlap (MeanColl). Tables show mean ± SD (population ddof = 0; scaling n=3 spreads by √(2/3) ≈ 0.816 vs. sample SD); paired two-sided t-tests use unbiased ddof = 1 (uncorrected p-values). Under within-track Holm–Bonferroni multiple-testing correction, all 5 octaves of Qwen2.5-7B WikiPPL shielding (max adj. p = 0.0245) and 8-stage AvgAcc_8 (+17.97 pp, p = 0.0021) stay significant; borderline r = 8/32 AvgAcc_4 gains (p ≈ 0.032–0.033) are uncorrected. Automated 375-test audits verify exact-K parity, zero leakage, and frozen base weights.

---

## 4. Empirical Results

### 4.1 Full-Rank Escape and Domain-Specific Inertia (H1 & H2)

Results confirm **H1** on update dimensionality. At identical float count K (r = 8, f = 4.2), Fractal-IP lifts effective rank 17×–51× above LoRA's rank-8 ceiling: 135.79 vs. 4.12 on Symbolic (33.0×), 110.61 vs. 6.45 on Walker2d (17.1×), 178.17 vs. 6.54 on EuroSAT (27.2×), 181.41 vs. 6.89 on DTD (26.3×; 324.54 at f = 18.0), and 291.98 vs. 5.745 on Qwen2.5-1.5B (50.8×). On modular Symbolic routing, LoRA collapses to 12.25% ± 10.98% (5.84% sibling retention), whereas Fractal-IP (f = 18.0) reaches 51.37% ± 0.74% (+39.12 pp, p = 0.0023; 26.26% retention). On Walker2d, Fractal-IP (f = 18.0) hits 3196.3 ± 49.8 vs. LoRA 3102.5 ± 85.0 (p = 0.0296) and Full-FT 2943.7 ± 139.7. On EuroSAT, Fractal-IP beats Random-Sparse in 1×1 mode (f = 2.2, +0.86 pp, p = 0.0169) and hits 91.52% ± 0.48% in 16×16 mode (f = 8.0, p = 0.7191 vs. LoRA 91.16% ± 1.92%). On single-task few-shot ViT-Small vision shifts (no forgetting or 4-bit merging), dense LoRA ties or slightly leads sparse masks through helpful low-rank regularization; on discrete Symbolic lookup routing, Random-Sparse edges out Fractal-IP (52.81% vs. 51.37%) via uniform bipartite degree balance.

![Figure 3: Effective update rank and singular spectra](figures/fig3_erank_and_spectra.png)

*Paper Figure 3: (A) Effective rank erank(ΔW) at exact r = 8 across five tasks (ddof=0; n=5 core, n=3 Qwen2.5-1.5B). (B) Singular-value spectrum on DTD drops off a vertical cliff at k = r for LoRA while sparse masks keep a long full-rank tail (exact-zero LoRA values clamped at 10⁻⁷).*

Results directionally support **H2**: optimal inertia shifts from spongy clusters on smooth imagery toward multi-filament threads on discrete symbolic rules, with individual peak-vs.-extreme tests turning statistically significant mainly at r = 8. EuroSAT peaks at f* = 2.2 (r=4: 89.50% n.s.; r=8: 90.46%, p = 0.0274 vs. f=18). Walker2d peaks at f* = 4.2 for r=4 (3124.0 n.s.) and f* = 18.0 for r=8 (3196.3, p = 0.0569 vs. f=1). DTD stays flat near f* = 4.2 (65.47% at r=4, 64.89% at r=8, all p ≥ 0.2195). Symbolic climbs cleanly toward f* = 18.0 (r=4: 41.78% n.s.; r=8: 51.37%, p = 0.0219 vs. f=1).

![Figure 4: Domain-specific optimal inertia f*](figures/fig2_score_vs_df_domains.png)

*Paper Figure 4: Multi-seed score vs. log inertia f at r = 4 (top) and r = 8 (bottom), with 256² unconstrained D_f^int(f) along the top axis. Smooth vision prefers low f (high D_f), whereas discrete Symbolic routing prefers high f (narrow filaments).*

*Supplementary Diagnostic Views for Section 4.1:*

![Supplementary Figure S2: Plasticity vs retention Pareto](figures/fig6_forgetting_and_retention.png)

*Supp. Fig. S2: Plasticity vs. zero-replay retention on Symbolic (left) and Walker2d (right). Quenched Fractal-IP and Random-Sparse occupy the upper-right Symbolic Pareto front, avoiding both LoRA's collapse and Fisher's sibling erasure.*

![Supplementary Figure S3: 1x1 element-sparse vs 16x16 block-sparse](figures/fig7_granularity_comparison.png)

*Supp. Fig. S3: At exact r = 8, hardware-friendly 16×16 block-sparse Fractal-IP matches or beats unstructured 1×1 masks on EuroSAT (91.52% vs. 90.46%), DTD (65.45% vs. 64.89%), and Walker2d (3188.0), trailing by only ~1.4 pp on Symbolic.*

### 4.2 Fisher-Guided Connectivity (H4) and Axis Ordering (H3)

Results confirm **H4**. Greedy element-level Fisher-TopK shows 0% 2D spanning on core tasks (1.2% mean on Qwen2.5-1.5B r = 1), piling updates onto loud row/column hubs. Fisher-IP replaces those severed islands with 97.2%–100.0% spanning on DTD r=1, 99%–100% on Symbolic, EuroSAT, r ≥ 4 DTD, and Qwen2.5-1.5B, and 67.5%–87.5% on Walker2d r=1 (mean 78.1%). At fixed f = 4.2 with zero test-set tuning, Fisher-IP scores **9/14 strict wins** over Fisher-TopK (6 at p < 0.05: EuroSAT r=8 p=0.0237; DTD r=1 p=0.0389, r=4 p=0.0007, r=8 p=0.0014; Symbolic r=1 p=0.0131, r=8 p=0.0021), **1 exact tie** (Symbolic r=2: both 5.21%), and 4 non-significant losses. Post-hoc oracle best-f over {1.0, 4.2, 8.0, 18.0} reaches 12/14 wins (8 at p < 0.05, up to +6.94 pp on r=8 DTD and +9.63 pp on r=8 Symbolic).

![Fisher hub trap vs surjective Fisher-IP and gradient-sorted corner trap animation](animations/anim6_fisher_hub_trap_vs_surjective_ip.gif)

*Same heavy-tailed rank-one empirical Fisher landscape S = ∑(g ⊗ a)² at exact K = 192 (4.17% density). Left: greedy Fisher-TopK leaves over half of output rows starved (48% row coverage, 0% spanning). Center: surjective Fisher-IP (f = 4.2) bridges every single bottleneck row (100% coverage, gold spanning backbone). Right: sorting axes dynamically by gradient covariance (shown at f = 1.0) packs hot neurons straight into the top-left corner (85% of mass trapped in one quadrant), recreating hub concentration.*

![Figure 5: Fisher-guided percolation vs disconnected FISH Mask](figures/fig5_fisher_ultrasparse_h4.png)

*Paper Figure 5: Fisher-IP vs. Fisher-TopK across sparsity levels (n=5, mean±1 SD). Fixed f = 4.2 (dashed green) wins 9/14 settings with zero tuning; oracle best-f (solid green) wins 12/14.*

Static **H3** is falsified: static W_0 Fiedler ordering statistically matches uniform random shuffling on 58/60 paired 5-seed tests (p ≥ 0.05; exceptions: 16×16 EuroSAT f=18.0 +0.74 pp, p=0.0036; 1×1 Symbolic f=1.0 −1.97 pp, p=0.0078). Percolation still thrives on permutation-equivariant linear layers because three properties survive shuffling: (1) short-axis spanning enforces d_i ≥ 1 across 100% of bottleneck channels; (2) effective rank, Coulomb repulsion γ, and rectangular tile reachability (η(B), B_crit) are bipartite graph invariants; and (3) porous obstacles R^(t) and veins V^(t−1) persist in fixed weight coordinates across stages. Dynamic gradient-covariance ordering (160 runs; 10 key pairs plotted out of 34) shows 2 positive and 2 negative shifts across 32 core tests—only Symbolic Fisher-IP survives Bonferroni correction (α = 0.00156): smooth vision gains slightly (EuroSAT +0.42 pp, p=0.0146; DTD Fisher-IP-Grad +0.95 pp, p=0.0194), whereas Walker2d 1×1 drops −95.3 (p=0.0405) and Symbolic Fisher-IP-Grad plunges −11.52 pp (p=0.0014) due to corner-hub trapping.

![Supplementary Figure S1: Ordered minus permuted paired delta](figures/fig4_ordered_vs_permuted_h3.png)

*Supp. Fig. S1: Paired Δ = Ordered − Permuted across 60 conditions (58/60 statistically indistinguishable from zero, confirming static H3 falsification).*

![Figure 6: Dynamic gradient-covariance ordering and Qwen2.5-1.5B evaluation](figures/fig8_dynamic_ordering_and_llm.png)

*Paper Figure 6: (A) Paired shifts from dynamic gradient-covariance ordering (±1 SEM, 10 key pairs of 34; †Bonferroni cutoff). (B–D) Qwen/Qwen2.5-1.5B results (n=3, ddof=0): Fisher-IP wins r=1 (49.31%, +6.94 pp vs. TopK, p=0.0345). At r=8, quenched Fractal-IP retains 81.1%–85.0% decimal math (vs. LoRA 58.3%, Fractal-Grad 1×1 21.1% p=0.0226) and lower WikiText-2 PPL than LoRA; unshielded Fisher masks explode past PPL 10⁴.*

**Table 3:** Complete 19-configuration 3-seed Qwen/Qwen2.5-1.5B results (112 GQA layers; Titan-23 base 0.0%; WikiText-2 base PPL 17.27; MathRet base 100.0%; ddof=0). Exploded PPL rows ≥ 10⁴ omit ±SD.

| Regime (K) | Method | Titan-23 (%) | WikiPPL (↓) | MathRet (%) | erank |
| :--- | :--- | ---: | ---: | ---: | ---: |
| r=1 (272k) | Fisher-IP (f=4.2) | **49.3±2.5** | 743.3±182.2 | 6.7±7.2 | 8.9 |
| r=1 (272k) | LoRA (r=1) | 48.5±4.0 | 19.13±0.12 | 97.8±0.8 | 1.0 |
| r=1 (272k) | Fisher-TopK | 42.4±4.3 | 2.1×10⁴ | 0.0±0.0 | 36.0 |
| r=1 (272k) | Fractal-IP (f=4.2) | 32.9±1.5 | **17.73±0.17** | **98.9±0.8** | 168.3 |
| r=1 (272k) | Random-Sparse | 31.1±1.2 | 17.94±0.05 | 98.3±0.0 | **902.9** |
| r=8, 1×1 | LoRA (r=8) | **62.1±1.8** | 21.02±0.25 | 58.3±27.3 | 5.7 |
| r=8, 1×1 | Random-Sparse | 60.8±1.2 | **19.47±0.37** | 70.6±37.0 | **1197.9** |
| r=8, 1×1 | Fractal-IP (f=1.0) | 59.7±3.4 | 19.93±0.27 | 71.1±27.3 | 440.9 |
| r=8, 1×1 | Fractal-IP (f=4.2) | 59.0±0.5 | 19.96±0.11 | 81.1±5.5 | 292.0 |
| r=8, 1×1 | Fractal-IP (f=18.0) | 58.9±2.8 | 19.68±0.55 | 68.3±25.2 | 482.8 |
| r=8, 1×1 | Fractal-Perm (f=4.2) | 57.1±3.6 | 19.74±0.11 | **83.9±0.8** | 293.0 |
| r=8, 1×1 | Fractal-Grad (f=4.2) | 53.5±2.9 | 20.39±0.93 | 21.1±18.5 | 289.3 |
| r=8, 1×1 | Fisher-IP (f=4.2) | 51.5±6.9 | 1.1×10⁶ | 0.0±0.0 | 91.1 |
| r=8, 1×1 | Fisher-IP (f=1.0) | 48.6±4.8 | 5.3×10⁷ | 0.0±0.0 | 120.5 |
| r=8, 1×1 | Fisher-TopK | 43.6±1.4 | 2.3×10⁸ | 0.0±0.0 | 139.4 |
| r=8, 16² | Fractal-Perm (f=4.2) | **61.9±3.4** | 20.34±1.18 | 46.1±31.0 | 190.5 |
| r=8, 16² | Fractal-IP (f=4.2) | 58.5±2.6 | **19.59±0.24** | **85.0±12.1** | 201.5 |
| r=8, 16² | Fractal-Grad (f=4.2) | 58.5±2.1 | 19.81±0.28 | 72.8±21.7 | 197.1 |
| r=8, 16² | Random-Sparse | 57.5±0.3 | 19.89±0.33 | 68.3±29.1 | **539.9** |

Rotating axes by gradient covariance on Qwen2.5-1.5B drops math retention from 81.1% down to 21.1% (p = 0.0226), offering direct causal proof that hub concentration drives forgetting.

### 4.3 Porous-Media Obstacles, Repulsion & Perimeter Depinning

Across 237 runs with fixed f = 4.2 on all contrastive adapters, three physics additions resolve the plasticity-forgetting deadlock at identical K:

**1. Porous-Media Contrastive Percolation:** Shielding prior hubs (16 WikiText-2 train paragraphs on Qwen2.5-1.5B; pretrain on Symbolic; label-free backbone energy on ViT) jumps Symbolic sibling retention from 7.0% to 41.16% ± 0.73% (p = 2.3×10⁻⁷; +10.64 pp vs. CFisher-TopK, p = 0.0002). ViT-DTD climbs from 55.00% (TopK) and 59.50% (Fisher-IP) to 65.51% ± 0.30% (Depin-CFisher-IP, p = 2.9×10⁻⁵ vs. TopK; +6.01 pp vs. Fisher-IP, p = 2.1×10⁻⁵). On Qwen2.5-1.5B (r = 8), Depin-CFisher-IP rescues math retention from 0.0% to 95.56% ± 2.08% (p = 0.0002) and drops WikiText-2 PPL to 17.79 ± 0.03 (−3.23 vs. LoRA, p = 0.0034).

**2. Coulomb Repulsion & Depinning:** Gradient-free Repulsive-Fractal-IP (γ = 1.8, f = 18.0) reaches 53.36% ± 1.66% on Symbolic. Adding live-gradient perimeter depinning at epoch E/3 (Depin-Fractal-IP, f = 18.0) hits 54.32% ± 1.68%—beating static Fractal-IP (51.37%, p = 0.0340) and edging past Random-Sparse (52.81%, p = 0.1371 n.s.).

**3. Hybrid-LoRA-CFisher (1+7):** Putting rank 1 into LoRA and rank 7 into Contrastive-Fisher-IP matches LoRA on Titan-23 (62.22% vs. 62.08%, p = 0.9098), retains 98.89% ± 0.79% math (+40.56 pp vs. LoRA, p = 0.1736 n.s.), and cuts WikiPPL to 18.18 ± 0.08 (p = 0.0036; 16×16: 18.61, p = 0.0154). On discrete Symbolic routing, the rank-1 LoRA branch holds performance back (17.71% acc / 17.38% ret. in 1×1; 17.19% / 15.68% in 16×16).

![Figure 7: Porous-media obstacles, Coulomb repulsion, and depinning](figures/fig9_phase2_pareto_breakthrough.png)

*Paper Figure 7 (237 runs, ddof=0; n=5 in A–B, n=3 in C–D): (A) Symbolic sibling retention leaps to 41.2% with Contrastive-Fisher-IP. (B) ViT-DTD: Depin-CFisher-IP gains +10.5 pp over Fisher-TopK (\*\*\*p < 10⁻³). (C–D) Qwen2.5-1.5B: Depin-CFisher-IP and Hybrid-LoRA-CFisher outperform LoRA simultaneously on math retention and WikiText-2 PPL.*

### 4.4 Triton BSR Kernels, 1.5B Continual Merging & 4-Bit NF4

**1. Single-Layer Speedups vs. End-to-End Wall-Clock Time:** Isolated Triton BSR-16 layers on Qwen2.5-7B shapes (bf16, r = 8, N_tok = 1,024) run 21%–32% faster than PyTorch LoRA with 40%–43% less workspace VRAM (standalone BSR-8: 19%–26% faster vs. same-session LoRA), and HybridBSRLoRALinear ties LoRA. Full 7B continual trajectories run 4%–43% slower wall-clock than LoRA because frozen dense GEMMs, attention, two-pass anchor+task tile-Fisher sweeps, and midpoint depinning dominate total runtime (Table 4).

**2. 4-Stage bf16 Merging (K = 9.23M/stage, zero replay):** Across T1_SQL → T4_Titan on Qwen2.5-1.5B (128 runs, base PPL 16.64), Hybrid-LoRA-CFisher reaches 61.46% ± 1.21%, beating LoRA (47.29% ± 0.90%, +14.17 pp, p = 0.0013) and RoSA-Hybrid (34.06% ± 4.66%, +27.40 pp, p = 0.0123). Sparse-only Depin-CFisher-IP reaches 55.00% ± 0.92% with −0.97 ± 0.39 pp BWT (11× less forgetting than LoRA's −10.83 ± 2.38 pp), 100% MathRet, and 16.98 WikiPPL.

**3. In-Place 4-Bit NF4 Merging:** Rounding directly back into 4-bit nibbles [32] wipes out dense LoRA(r=8) and RoSA completely (0.00% ± 0.00%), because tiny sub-step edits snap back to W_0. Sparse 16×16 percolation puts larger jumps on fewer weights, surviving at 34.48% ± 2.80% (Hybrid-LoRA-CFisher, p = 0.0033 vs. LoRA, 80.8% SQL retained) and 32.81% ± 7.02% (sparse-only Depin-CFisher-IP, 71.7% SQL retained). Two caveats bound this result: Stage-1 NF4 LR calibration scored unmerged adapters, and 1D row-major blocksize = 64 NF4 shares scaling factors across four adjacent 16×16 tiles.

**Table 4:** Isolated single-layer Triton kernel latency/VRAM (bf16, r = 8, N_tok = 1,024, RTX 4080 SUPER) alongside end-to-end 3-seed 7B continual wall-clock runtimes (minutes). †8-stage LoRA seed 0 ran in 62.3 min (seeds 1–2 mean 43.4 min).

| Kernel (Shape) | ms | vs. LoRA | VRAM | vs. LoRA | Track (GPU) / Method | Mean±SD | vs. LoRA |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| LoRA (3584²) | 0.812 | 1.00× | 49.0 MB | ref. | 4-Stg L4: LoRA | 27.8±0.1 | ref. |
| BSR-16 (3584²) | **0.643** | 0.79× | **29.3 MB** | −40.2% | 4-Stg L4: Depin-CF 16² | 29.0±0.4 | +4% |
| Hybrid-16 (3584²) | 0.815 | 1.00× | 56.2 MB | +14.6% | 4-Stg L4: Depin-CF 8² | 39.8±0.4 | +43% |
| BSR-8 (3584²) | 0.695 | 0.81× | — | — | 8-Stg 4080S: LoRA† | 49.7±8.9 | ref. |
| LoRA (18944×3584) | 4.622 | 1.00× | 200.0 MB | ref. | 8-Stg 4080S: Vein 8² | 56.4±0.7 | +14% |
| Scatter (18944×3584) | 4.536 | 0.98× | 313.1 MB | +56.5% | 8-Stg 4080S: Global 8² | 57.9±1.4 | +16% |
| BSR-16 (18944×3584) | **3.166** | 0.69× | **114.0 MB** | −43.0% | Mistral 4080S: LoRA | 45.1±2.2 | ref. |
| Hybrid-16 (18944×3584) | 4.594 | 0.99× | 238.0 MB | +19.0% | Mistral 4080S: Depin-CF 16² | 54.5±7.0 | +21% |
| BSR-8 (18944×3584) | 3.432 | 0.74× | — | — | Mistral 4080S: Depin-CF 8² | 58.5±0.7 | +30% |

![Figure 8: Fused Triton BSR-16 scaling and 4-stage Qwen2.5-1.5B continual merging](figures/fig10_phase3_triton_and_continual.png)

*Paper Figure 8 (128 continual runs + single-layer MLP benchmark): (A) Pure BSR-16 cuts latency 31% and workspace VRAM 43% vs. LoRA. (B) Depin-CFisher-IP and Hybrid-LoRA-CFisher hold 99%–100% SQL across 4 merges. (C) In-place 4-bit NF4 leaves LoRA and RoSA at 0.0% while sparse 16×16 percolation survives at 32.8%–34.5%. (D) Final accuracy vs. BWT.*

### 4.5 7.61B Scale-Up on Qwen/Qwen2.5-7B (4-Stage Continual Merging)

On 196 projections of Qwen/Qwen2.5-7B (K = 20,185,088/stage, 0.31%; 112 runs; Table 5), sub-critical 16×16 tiles (η_rect = 0.571–0.595, non-ASLR) already block RoSA collapse (66.77% vs. 19.27%, p = 0.0042) and tie LoRA (69.27%, p = 0.3727), though trailing on GSM8K (63.33% vs. 77.67%). Moving to super-critical 8×8 tiles (BSR-8, η = 1.14–2.00) with ASLR lifts Depin-CFisher-IP (8×8) to first place across AvgAcc_4 (73.23% ± 0.64%, +3.96 pp vs. LoRA p = 0.0323; +11.15 pp vs. matched RoSA 8×8 p = 0.0363), BWT (−0.14 ± 1.09 pp; 100.0% SQL and Tool API kept), MMLU (65.50% ± 0.41%, 0.00 pp loss vs. base; +2.33 pp vs. RoSA 8×8 p = 0.0339), and GSM8K (78.00% ± 2.16%; post-merge chain-of-thought format transfer from T4_Titan lifts GSM8K +3 to +7 pp above frozen base across Tables 5–7). WikiText-2 PPL hits 10.60 ± 0.01 (p = 0.0079 vs. LoRA; p = 0.0037 vs. RoSA 8×8); Hybrid-LoRA-CF (8²) records the lowest PPL overall (10.52 ± 0.01), and Hybrid-LoRA-CF (16²) hits peak Diag (75.00%). Because this initial r = 8 track mixed non-ASLR (LoRA, 16×16) with ASLR (8×8), Sections 4.6 and 4.8 run matched-ASLR controls to separate tile geometry from LR selection.

**Table 5:** 3-seed Qwen/Qwen2.5-7B 4-stage zero-replay merging (K = 20.19M/stage, 0.31%, ddof=0; \*ASLR). NVIDIA L4 frozen base: 65.50% MMLU, 75.00% GSM8K, 10.32 WikiPPL.

| Method (Tile) | LR | AvgAcc_4 | Diag | BWT (↑) | SQL | MMLU | GSM8K | WikiPPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depin-CFisher-IP (8²) | 1×10⁻³\* | **73.23±0.64** | 73.33±1.06 | **−0.14±1.09** | **100.0±0.0** | **65.50±0.41** | **78.00±2.16** | 10.60±0.01 |
| LoRA (r=8) | 3×10⁻⁴ | 69.27±1.47 | 70.73±2.17 | −1.94±1.61 | 98.3±1.6 | 64.50±0.41 | 77.67±0.94 | 11.08±0.06 |
| Depin-CFisher-IP (16²) | 3×10⁻³ | 66.77±2.81 | 73.23±1.74 | −8.61±1.61 | 91.2±1.8 | 61.67±1.18 | 63.33±2.87 | 11.82±0.06 |
| Hybrid-LoRA-CF (8²) | 3×10⁻⁴\* | 66.35±1.21 | 67.50±0.26 | −1.53±1.29 | **100.0±0.0** | 64.83±0.62 | 76.67±0.47 | **10.52±0.01** |
| RoSA-Hybrid (8²) | 1×10⁻⁴\* | 62.08±3.72 | 71.56±1.35 | −12.64±4.44 | 88.3±5.6 | 63.17±0.47 | 77.67±2.49 | 16.57±0.51 |
| Hybrid-LoRA-CF (16²) | 3×10⁻³ | 42.81±7.81 | **75.00±5.64** | −42.92±17.04 | 11.2±14.2 | 58.50±1.08 | 34.67±6.65 | 13.09±0.18 |
| RoSA-Hybrid (16²) [19] | 1×10⁻³ | 19.27±1.88 | 71.35±3.74 | −69.44±2.55 | 0.0±0.0 | 50.83±0.24 | 22.00±4.97 | 39.21±5.92 |

![Figure 9: Qwen2.5-7B 4-stage continual merging and public retention](figures/fig11_qwen7b_public_continual.png)

*Paper Figure 9 (112 runs, n=3, ddof=0; \*ASLR): (A) Final 4-domain accuracy. (B) Stage-1 SQL retention across 4 zero-replay merges. (C) Public 5-shot MMLU and 4-shot GSM8K vs. frozen L4 base. (D) Accuracy vs. backward transfer.*

### 4.6 5-Octave Budget Scaling and Joint Coverage–ASLR Shift

Sweeping r ∈ {2, 4, 8, 16, 32} (16× budget range: 5.05M to 80.74M floats/stage; 144 new runs, 192 plotted including r = 8; Table 6) shows two clear patterns:

**1. Scale-Invariant Perplexity Shielding:** Depin-CFisher-IP (8×8) beats LoRA in mean AvgAcc_4 at every octave (+2.29 to +8.02 pp; uncorrected p < 0.05 at r=8 [0.0323] and r=32 [0.0334]; r=4 0.0533, r=16 0.1407, r=2 0.2965; 16×16 vs. LoRA r=16 0.2642), on MMLU, and on GSM8K, while achieving significantly lower WikiText-2 PPL at all five octaves (p ≤ 0.0135; Holm–Bonferroni max adj. p = 0.0245). Its PPL drift stays nearly flat (+0.07 to +0.28), whereas LoRA's drift tracks step size primarily (+1.58 at r=2, lr=10⁻³; +0.65 at r=32, lr=10⁻⁴) and rises with rank at fixed lr = 3×10⁻⁴ (+0.50 → +0.76 → +1.28 across r ∈ {4, 8, 16}). Half-budget r=4 Depin-CFisher-IP (71.15%) directionally beats double-budget r=8 LoRA (69.27%, p = 0.3025 n.s.). At r = 32, LoRA holds slightly stronger BWT (−1.11 vs. −2.64 pp).

**2. Joint Effect of Super-Critical Tile Coverage and ASLR:** Raising 16×16 from r=8 (η_rect = 0.571–0.595, non-ASLR) to r=16 (η_rect = 1.143–1.190, ASLR) fixes BWT (−8.61 → −1.53 pp, p = 0.0080), MMLU (61.67% → 65.00%, p = 0.0310), GSM8K (63.33% → 78.67%, p = 0.0224), and PPL (11.82 → 10.46, p = 0.0019), matching r=16 BSR-8 (73.33% vs. 73.23%, p = 0.9207). Because (r=4, B=8) on Qwen2.5-7B and 16×16 on Mistral-7B-v0.3 also avoid collapse under matched ASLR, anchor-safe calibration and super-critical geometry work together to stabilize continual merging. The sharp lower knee sits at r = 2 (0.077%), where LoRA forgets heavily (BWT −11.25 pp, GSM8K 53.33%).

**Table 6:** 3-seed 5-octave Qwen/Qwen2.5-7B scaling (0.08%–1.24% of 6.53B adapted parameters, ddof=0; \*ASLR). L4 base: 65.50% MMLU, 75.00% GSM8K, 10.32 WikiPPL.

| Rank (K) | Method (Tile) | LR | AvgAcc_4 | BWT (↑) | MMLU | GSM8K | WikiPPL (p vs. LoRA) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| r=2 (5.05M) | LoRA (r=2) | 1×10⁻³\* | 63.33±2.80 | −11.25±2.07 | 63.83±1.25 | 53.33±11.09 | 11.90±0.11 |
| r=2 (5.05M) | Depin-CFisher-IP (8²) | 1×10⁻³\* | **65.62±1.11** | **−1.67±1.23** | **64.67±1.25** | **77.00±3.27** | **10.46±0.04** (0.0017) |
| r=4 (10.09M) | LoRA (r=4) | 3×10⁻⁴\* | 63.12±0.68 | −1.67±0.90 | 64.83±0.24 | 75.67±0.94 | 10.82±0.02 |
| r=4 (10.09M) | Depin-CFisher-IP (8²) | 1×10⁻³\* | **71.15±2.56** | **−1.25±1.56** | **65.33±1.03** | **77.00±2.94** | **10.52±0.03** (0.0003) |
| r=8 (20.19M) | LoRA (r=8) | 3×10⁻⁴ | 69.27±1.47 | −1.94±1.61 | 64.50±0.41 | 77.67±0.94 | 11.08±0.06 |
| r=8 (20.19M) | Depin-CFisher-IP (16²) | 3×10⁻³ | 66.77±2.81 | −8.61±1.61 | 61.67±1.18 | 63.33±2.87 | 11.82±0.06 |
| r=8 (20.19M) | Depin-CFisher-IP (8²) | 1×10⁻³\* | **73.23±0.64** | **−0.14±1.09** | **65.50±0.41** | **78.00±2.16** | **10.60±0.01** (0.0079) |
| r=16 (40.37M) | LoRA (r=16) | 3×10⁻⁴\* | 69.58±1.81 | −4.17±0.90 | 64.17±0.85 | 73.33±2.36 | 11.61±0.20 |
| r=16 (40.37M) | Depin-CFisher-IP (16²) | 3×10⁻⁴\* | **73.33±3.40** | −1.53±0.71 | 65.00±0.41 | **78.67±0.47** | 10.46±0.02 (0.0123) |
| r=16 (40.37M) | Depin-CFisher-IP (8²) | 3×10⁻⁴\* | 73.23±2.23 | **−1.11±0.52** | **65.33±0.85** | 75.33±0.47 | **10.43±0.01** (0.0135) |
| r=32 (80.74M) | LoRA (r=32) | 1×10⁻⁴\* | 65.42±0.90 | **−1.11±0.39** | 64.67±0.62 | 74.67±1.70 | 10.97±0.05 |
| r=32 (80.74M) | Depin-CFisher-IP (8²) | 1×10⁻⁴\* | **70.42±0.64** | −2.64±0.71 | **64.83±0.24** | **76.00±0.82** | **10.39±0.01** (0.0048) |

![Figure 10: 5-octave Qwen2.5-7B scaling and joint coverage-ASLR shift](figures/fig12_5octave_7b_scaling.png)

*Paper Figure 10 (192 plotted runs, n=3, ddof=0): (A) AvgAcc_4 across 16× budget range. (B) BWT showing the r = 2 LoRA drop and the r = 8† → r = 16\* 16×16 recovery. (C) Flat WikiText-2 PPL shielding (p ≤ 0.0135 everywhere). (D) Public MMLU and GSM8K curves.*

### 4.7 8-Stage Lifelong Continual Merging & Invaded-Channel Vein Sealing

Doubling the sequence to 8 disjoint enterprise domains (T1_SQL through T8_PromQL_Telemetry; 96 merge stages on RTX 4080 SUPER; exact K = 20,185,088/stage; Table 7) widens the gap dramatically. Depin-CFisher-IP Global (8×8) hits 55.94% ± 1.47% (+17.97 pp vs. LoRA p = 0.0021; +19.95 pp vs. RoSA p = 0.0272), BWT −29.70 ± 1.90 pp, MMLU 65.00%, GSM8K 80.00%, and WikiPPL 10.62 (p = 0.0104 vs. LoRA; p = 0.0053 vs. RoSA).

Invaded-channel mineral precipitation (Depin-CFisher-IP Vein, Eq. 4; cumulative disjoint coverage across 8 stages = 2.47% of adapted weights) drives cross-stage tile collision down to exact 0.00% (p = 0.00053 vs. Global 3.52%; p = 4.21×10⁻⁶ vs. RoSA 50.63%), scoring 54.27% ± 2.11% (+16.30 pp vs. LoRA, p = 0.0145). Head-to-head against Global, Vein ties statistically on AvgAcc_8 (p = 0.4787), BWT (p = 0.4001), Diag (p = 0.3774), WikiPPL (p = 0.6943), and GSM8K (p = 0.2697), while Global holds a modest MMLU edge (65.00% vs. 63.50%, p = 0.0351)—blocking direct parameter clashes prevents weight overwriting, whereas global obstacle maps also dampen indirect activation-space drift through untouched sensitive weights.

![8-stage lifelong continual merging and vein sealing animation](animations/anim7_lifelong_8stage_vein_sealing.gif)

*Real PorousObstacleRegistry run across all 8 stages (T1–T8, 56×56 tiles, K_b = 110/stage). Left: unshielded RoSA-Hybrid collides repeatedly on amber hubs (crimson clashes; 7B MeanColl 50.63%). Center: Global solidification (Eq. 3) spreads routes across open space (7B MeanColl 3.52%, MMLU 65.00%). Right: Vein precipitation (Eq. 4) hard-zeroes every past stage mask V^(t−1), guaranteeing exact 0.00% overlap across all 8 stages.*

**Table 7:** 3-seed 8-stage Qwen/Qwen2.5-7B merging (BSR-8, K = 20.19M/stage, 0.31%, 2.47% cumulative Vein footprint; ddof=0; \*reuses ASLR 7B LRs). RTX 4080S base: 64.00% MMLU, 73.00% GSM8K, 10.32 PPL (10.315 vs. L4 10.321; bf16 SDPA rounding flips 3/200 MMLU and 2/100 GSM8K items relative to Table 5). All variants keep 100.0% MathRet.

| Variant (BSR-8) | LR | AvgAcc_8 | Diag | BWT (↑) | MeanColl | MMLU | GSM8K | WikiPPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA (r=8) | 3×10⁻⁴ | 37.97±0.78 | 75.26±1.95 | −42.62±1.71 | n/a | 63.17±0.47 | 79.33±0.94 | 11.04±0.04 |
| RoSA-Hybrid (8²) | 1×10⁻⁴\* | 35.99±4.81 | 81.98±2.11 | −52.56±5.69 | 50.63±0.15 | 62.67±0.62 | 79.00±1.63 | 18.10±0.75 |
| Depin-CFisher-IP Global | 1×10⁻³\* | **55.94±1.47** | 81.93±1.09 | **−29.70±1.90** | 3.52±0.11 | **65.00±1.22** | **80.00±2.94** | **10.62±0.03** |
| Depin-CFisher-IP Vein | 1×10⁻³\* | 54.27±2.11 | **82.45±1.07** | −32.20±3.46 | **0.00±0.00** | 63.50±1.08 | 76.00±3.56 | 10.64±0.06 |

![Figure 11: 8-stage Qwen2.5-7B lifelong merging and vein sealing](figures/fig13_8stage_lifelong_vein.png)

*Paper Figure 11 (96 stages, n=3, ddof=0): (A) Seen-domain accuracy across T1 → T8. (B) Cross-stage tile overlap (Vein stays flat at 0.00%). (C) WikiText-2 PPL drift with zoom inset (10.2–11.35). (D) Final accuracy vs. BWT.*

### 4.8 Out-of-Sample 7.25B Generalization (Mistral-7B-v0.3)

Testing an independent 7.25B model family (mistralai/Mistral-7B-v0.3 [9]: 32 layers, d = 4096, d_kv = 1024, d_ff = 14336, 224 projections, exact K = 20,971,520/stage, 0.30%; 64 runs on RTX 4080 SUPER) calibrates all four methods via ASLR to lr = 1×10⁻⁴. Mistral's SentencePiece tokenizer pushes 12/48 val and 13/80 test T1_SQL targets past the 112-token decode cap, setting a uniform 83.75% test ceiling across every method without affecting pairwise deltas.

Both porous IP granularities beat LoRA on 3/3 seeds: Depin-CFisher-IP (8×8) reaches 56.04% ± 0.53% (+6.98 pp vs. LoRA p = 0.0165; +46.67 pp vs. RoSA p = 0.00048), holds Stage-1 SQL at 83.75% → 83.75% (0.00 pp loss), and keeps WikiPPL at 11.86 ± 0.01 (p = 0.0103 vs. LoRA 12.08). Depin-CFisher-IP (16×16) hits 55.10% ± 0.82% (+6.04 pp vs. LoRA p = 0.0038), 83.75% SQL kept, GSM8K 32.33% (p = 0.0494 vs. LoRA), and WikiPPL 11.86 ± 0.02 (p = 0.0060). Unshielded RoSA-Hybrid (8×8) collapses on every seed (9.38%, SQL 0.00%, WikiPPL 808.55 ± 372.74). LoRA loses 0.83 pp on SQL (83.75% → 82.92%), ties BWT (−1.11 vs. −1.25 pp), and holds a modest MMLU lead (56.33% vs. 53.83%–54.17%, p ≤ 0.0390). Under matched ASLR and wider GQA heads (B_crit = 10.00–10.29), 16×16 stays stable (p = 0.2863 vs. 8×8).

**Table 8:** 3-seed out-of-sample mistralai/Mistral-7B-v0.3 4-stage merging (224 layers, K = 20.97M/stage, all ASLR lr = 1×10⁻⁴\*, ddof=0). Uniform T1_SQL decode ceiling = 83.75%. RTX 4080S base: 54.50% MMLU, 35.00% GSM8K, 100.0% MathRet, 11.85 PPL.

| Method (Tile) | LR | AvgAcc_4 | Diag | BWT (↑) | MMLU | GSM8K | MathRet | WikiPPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depin-CFisher-IP (8²) | 1×10⁻⁴\* | **56.04±0.53** | 56.98±0.15 | −1.25±0.90 | 53.83±0.94 | 29.33±2.49 | **99.63±0.52** | **11.86±0.01** |
| Depin-CFisher-IP (16²) | 1×10⁻⁴\* | 55.10±0.82 | 55.73±1.06 | **−0.83±0.34** | 54.17±0.85 | **32.33±1.70** | 99.26±0.52 | **11.86±0.02** |
| LoRA (r=8) | 1×10⁻⁴\* | 49.06±1.33 | 49.90±0.78 | −1.11±0.86 | **56.33±0.24** | 27.33±0.47 | 99.26±0.52 | 12.08±0.04 |
| RoSA-Hybrid (8²) | 1×10⁻⁴\* | 9.38±1.93 | **57.40±3.25** | −64.03±2.55 | 26.00±1.47 | 2.00±0.82 | 0.37±0.52 | 808.55±372.74 |

![Figure 12: Out-of-sample Mistral-7B-v0.3 generalization](figures/fig14_mistral7b_generalization.png)

*Paper Figure 12 (64 runs, n=3, ddof=0): (A) Cross-architecture AvgAcc_4 (†non-ASLR Qwen2.5-7B vs. ASLR Mistral-7B). (B) Stage-1 SQL retention under the 83.75% SentencePiece ceiling. (C) Public MMLU, GSM8K, and MathRet vs. frozen base. (D) Stage-1 anchor NLL across the LR grid and final WikiText-2 PPL.*

---

## 5. Discussion, Geometric Design Rules & Limitations

**Design Rules.**

```mermaid
flowchart TD
    Q1["Choose PEFT Geometry for Your Task"] --> S1["Single-Task, Ultra-Sparse (0.2%-0.8%)"]
    S1 --> A1["Use Fisher-IP (f=4.2): 100% short-axis coverage beats Top-K hubs"]
    Q1 --> S2["Continual Zero-Replay Merging (bf16)"]
    S2 --> A2["Use Depin-CFisher-IP Global + ASLR; keep B < B_crit (BSR-8 at r=8 on 7B)"]
    Q1 --> S3["Strict Zero Coordinate Overlap Required"]
    S3 --> A3["Switch to Vein Mode (Eq. 4): exact 0.00% tile reuse"]
    Q1 --> S4["In-Place 4-Bit NF4 Weight Merging"]
    S4 --> A4["Use Sparse 16x16 QFractal (or Hybrid) to clear Voronoi deadzone"]
    Q1 --> S5["Discrete Symbolic Routing (Single Task)"]
    S5 --> A5["High inertia (f=18) + Repulsion (gamma=1.8) + Depinning; skip grad sorting"]
```

Four empirical rules condense the study: (1) surjective short-axis coverage beats greedy hub sensitivity at extreme sparsity; (2) coordinate sparsity (leaving 98.6%–99.7% of weights untouched) plus porous obstacles protects unpracticed capabilities without replay; (3) tile size B < B_crit works jointly with ASLR to keep rectangular GQA/MLP layers open and stable; and (4) static H3 falsification and dynamic ordering's split sign show that grouping high-gradient neurons helps smooth imagery but creates corner traps on discrete routing.

**Limitations.** Seven boundaries keep the claims calibrated: (1) all 7B tracks run n = 3 paired seeds (2 df), reporting uncorrected p-values (5-octave WikiPPL and 8-stage AvgAcc_8 survive Holm–Bonferroni correction); (2) Titan-23, MathRet, and T1–T8 are synthetic structured benchmarks, and public slices are finite subsets (200 MMLU, 100 GSM8K, 32–48 WikiText-2 paragraphs); (3) the 19%–32% speedups measure isolated Triton single-layer kernels (N_tok = 1,024), while full 7B trajectories take 4%–43% longer wall-clock than LoRA; (4) the initial r = 8 Qwen2.5-7B track mixed non-ASLR (16×16, LoRA) with ASLR (8×8), addressed by matched-ASLR tracks at r = 16 and Mistral-7B-v0.3; (5) LoRA keeps a 2.2–2.5 pp MMLU edge and tied BWT on Mistral-7B-v0.3, and tighter BWT at Qwen2.5-7B r = 32 (−1.11 vs. −2.64 pp); (6) 4-bit NF4 merging shares 1D blocksize = 64 scales across adjacent tiles and calibrated Stage-1 LRs on unmerged adapters; and (7) pre-stage Fisher estimation adds modest overhead (~102 MB buffer on 7B) relative to Fisher-free LoRA.

---

## 6. Conclusion

A 2D inertial invasion-percolation surrogate inspired by pinned-interface dynamics [6] resolves the conflict between sensitivity, high-rank expressivity, and full short-axis channel coverage under exact PEFT budgets. Paired with porous-media obstacle solidification, Coulomb degree repulsion, vein sealing, perimeter depinning, and fused Triton BSR-16/BSR-8 kernels, percolation adapters stop hub collapse, survive in-place 4-bit NF4 merging (34.48% hybrid / 32.81% sparse vs. LoRA 0.00%), and lead LoRA and RoSA across 4-stage, 5-octave, 8-stage lifelong, and cross-architecture 7B suites—alongside honest trade-offs on Mistral-7B MMLU (−2.50 pp at 8×8, −2.17 pp at 16×16 vs. LoRA), r = 32 BWT, and 4%–43% end-to-end 7B wall-clock overhead. Next steps include 2D tile-aligned low-bit quantization, scaling past 70B parameters, and multimodal continual adaptation.

---

## References

1. Edward J. Hu et al. LoRA: Low-rank adaptation of large language models. *ICLR*, 2022.
2. Dan Biderman et al. LoRA learns less and forgets less. *TMLR*, 2024.
3. Yi-Lin Sung, Varun Nair, and Colin A. Raffel. Training neural networks with fixed sparse masks. *NeurIPS* 34, 24193–24205, 2021.
4. David Wilkinson and Jorge F. Willemsen. Invasion percolation: A new form of percolation theory. *J. Phys. A* 16(14):3365–3376, 1983. DOI: 10.1088/0305-4470/16/14/028.
5. Per Bak, Chao Tang, and Kurt Wiesenfeld. Self-organized criticality: An explanation of the 1/f noise. *Phys. Rev. Lett.* 59(4):381–384, 1987. DOI: 10.1103/PhysRevLett.59.381.
6. Öncü Kayalar and Ayşe Erzan. Dynamics of pinned interfaces with inertia. *Phys. Rev. E* 60(6):7600–7603, 1999. DOI: 10.1103/PhysRevE.60.7600.
7. Philippe Tillet, H. T. Kung, and David Cox. Triton: An intermediate language and compiler for tiled neural network computations. *ACM MAPL*, 10–19, 2019. DOI: 10.1145/3315508.3329973.
8. An Yang et al. Qwen2.5 technical report. *arXiv:2412.15115*, 2024.
9. Albert Q. Jiang et al. Mistral 7B. *arXiv:2310.06825*, 2023.
10. Dan Hendrycks et al. Measuring massive multitask language understanding. *ICLR*, 2021.
11. Karl Cobbe et al. Training verifiers to solve math word problems. *arXiv:2110.14168*, 2021.
12. Demi Guo, Alexander M. Rush, and Yoon Kim. Parameter-efficient transfer learning with Diff Pruning. *ACL*, 4884–4896, 2021.
13. Runxin Xu et al. Raise a child in large language model: Towards effective and generalizable fine-tuning. *EMNLP*, 9514–9528, 2021.
14. Alan Ansell, Edoardo Maria Ponti, Anna Korhonen, and Ivan Vulić. Composable sparse fine-tuning for cross-lingual transfer. *ACL*, 1778–1796, 2022.
15. Utku Evci et al. Rigging the lottery: Making all tickets winners. *ICML*, 2943–2952, 2020.
16. Alan Ansell, Ivan Vulić, Hannah Sterz, Anna Korhonen, and Edoardo Maria Ponti. Scaling sparse fine-tuning to large language models. *arXiv:2401.16405*, 2024.
17. Haoze He, Juncheng B. Li, Xuan Jiang, and Heather Miller. SMT: Fine-tuning large language models with sparse matrices. *ICLR*, 2025.
18. Xinyu Yang et al. S²FT: Efficient, scalable and generalizable LLM fine-tuning by structured sparsity. *NeurIPS* 37, 59912–59947, 2024.
19. Mahdi Nikdan, Soroush Tabesh, Elvir Crnčević, and Dan Alistarh. RoSA: Accurate parameter-efficient fine-tuning via robust adaptation. *ICML* (PMLR 235), 38187–38206, 2024.
20. Hidenori Tanaka et al. Pruning neural networks without any data by iteratively conserving synaptic flow. *NeurIPS* 33, 6377–6389, 2020.
21. Ameya Prabhu, Girish Varma, and Anoop Namboodiri. Deep Expander Networks: Efficient deep networks from graph theory. *ECCV*, 20–36, 2018.
22. James Kirkpatrick et al. Overcoming catastrophic forgetting in neural networks. *PNAS* 114(13):3521–3526, 2017. DOI: 10.1073/pnas.1611835114.
23. Jessy Lin et al. Continual learning via Sparse Memory Finetuning. *arXiv:2510.15103*, 2025.
24. Miroslav Fiedler. Algebraic connectivity of graphs. *Czechoslovak Math. J.* 23(2):298–305, 1973.
25. Olivier Roy and Martin Vetterli. The effective rank: A measure of effective dimensionality. *EUSIPCO*, 606–610, 2007.
26. Emanuel Todorov, Tom Erez, and Yuval Tassa. MuJoCo: A physics engine for model-based control. *IEEE/RSJ IROS*, 5026–5033, 2012.
27. Alexey Dosovitskiy et al. An image is worth 16×16 words: Transformers for image recognition at scale. *ICLR*, 2021.
28. Patrick Helber et al. EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IEEE JSTARS* 12(7):2217–2226, 2019. DOI: 10.1109/JSTARS.2019.2918242.
29. Mircea Cimpoi et al. Describing textures in the wild. *CVPR*, 3606–3613, 2014. DOI: 10.1109/CVPR.2014.461.
30. Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. *ICLR*, 2017.
31. Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. *ICLR*, 2019.
32. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS* 36, 10088–10115, 2023.
