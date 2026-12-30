# Spanning Inertial Invasion-Percolation Masks for Parameter-Efficient and Continual Neural Fine-Tuning

**Author:** Öncü Kayalar*  
*December 2026*  
*\*Patent pending (Dutch Priority Application No. 4003652, filed 24 December 2026).*

---

## Abstract

Adapting foundation models under tight parameter budgets forces a trade-off. Low-Rank Adaptation (LoRA) hits a low-rank bottleneck while perturbing every weight upon merging. Sensitivity-selected sparse masks (*FISH Mask*) pack updates into high-norm row/column hubs, starving non-hub channels, while unshielded hybrids (RoSA) overwrite shared hubs and accelerate forgetting.

Inspired by inertial pinned-interface depinning, **Fractal-PEFT** builds exact-budget sparse masks (ΔW = M(f) ⊙ U) via a 2D invasion-percolation surrogate enforcing full short-axis coverage while tuning breakthrough geometry from sponges (D_f^int ≈ 1.73) to filaments (1.08; finite-budget D_f^mask ∈ [1.42, 1.56]) at 17×–51× LoRA's effective rank. For replay-free merging, porous-media obstacles deflect paths around solidified weights, with Coulomb repulsion, perimeter depinning, and fused Triton Block Sparse Row kernels (BSR-16, 2-tile-packed BSR-8).

Across 2,458 stage and calibration runs, single-layer BSR-16 cuts latency 21%–32% and workspace memory 40%–43% vs. LoRA (BSR-8: 19%–26% faster), though full 7B runs take 4%–43% longer wall-clock from Fisher and depinning passes. On synthetic 4-stage Qwen2.5-1.5B, 16×16 adapters enable in-place 4-bit NF4 merging (34.48% hybrid, 32.81% sparse vs. LoRA 0.00%). On Qwen2.5-7B, Depin-CFisher-IP (8×8) hits 73.23% (+3.96 pp vs. val-NLL LoRA; +11.15 pp vs. matched RoSA; n=3, uncorrected p ≤ 0.0363), −0.14 pp backward transfer, and 0.00 pp loss on 200-item 5-shot MMLU. It lowers WikiText-2 perplexity across five octaves (r ∈ {2,…,32}, p ≤ 0.0135), leading eight stages (+17.97 pp vs. LoRA) and Mistral-7B-v0.3 (+6.98 pp vs. LoRA; +46.67 pp vs. RoSA; MMLU −2.50 pp at 8×8, −2.17 pp at 16×16).

**Keywords:** Parameter-Efficient Fine-Tuning (PEFT) · Continual Learning · Invasion Percolation · Block-Sparse Tensor Cores · Model Merging · 4-Bit Quantization · Large Language Models · Statistical Physics

---

## 1. Introduction

Adapting a pretrained weight matrix W_0 ∈ ℝ^{d_out × d_in} under a strict budget of K ≪ d_out·d_in trainable floats exposes a tension between expressivity, channel coverage, and catastrophic forgetting:

1. **Low-Rank Adaptation (LoRA)** [1] sets ΔW = (α/r) B_LoRA A_LoRA with K = r(d_out + d_in). The constraint rank(ΔW) ≤ r restricts compositional rewiring to a low-dimensional bottleneck. Meanwhile, B_LoRA A_LoRA is 100% dense, perturbing every entry of W_0 and drifting on unpracticed capabilities without replay [2].
2. **Fixed Sparse Masks (Random-Sparse and Fisher-TopK)** [3] write ΔW = M ⊙ U with ‖M‖_0 = K. Because a linear layer y = Wx is a bipartite operator on K_{d_out, d_in} rather than a nearest-neighbor 2D walk, signals cross a layer in one hop and mean degree 2r ≥ 2 already exceeds the bipartite giant-component threshold (even at 0.2%–6% density, allowing Random-Sparse high effective rank). Greedy top-K empirical Fisher selection (S_ij = 𝔼[(∂ℒ/∂W_ij)²]), however, suffers from *rank-one hub concentration*: outer-product gradients pack active entries into a few high-norm rows and columns, starving most non-hub channels within the projection.

In statistical physics, invasion percolation (IP) [4] and self-organized critical (SOC) depinning [5] couple local threshold selection with global connectivity by advancing along the weakest perimeter barrier. In a numerical scaling study of 1+1D driven pinned interfaces in the directed percolation depinning (DPD) universality class, Öncü Kayalar and Ayşe Erzan [6] showed that enhancing the driving force along the active tip by an inertia factor f ≥ 1 drives a continuous crossover in the roughness exponent α (from ≈ 0.63 to 1) and growth exponent β → 3/4 up to a persistence length ~f^ψ (ψ ≃ 1.3). While standard 2D site IP without trapping has fractal dimension D_f = 91/48 ≈ 1.896 (≈ 1.82 with trapping), our 2D directed-field max-heap surrogate (Section 2.1) translates this inertia principle to weight matrices so unconstrained breakthrough dimension D_f^int(f) spans 1.73 ± 0.04 (f=1.0) and 1.58 ± 0.06 (f=4.2) down to 1.08 ± 0.05 (f=18.0) on 256×256 uniform lattices.

We map neural weight matrices onto 2D percolation lattices to construct exact-K quenched (Fractal-IP(f)), Fisher-guided (Fisher-IP(f)), and porous-media contrastive (Depin-CFisher-IP) adapters (Figure 1). We test four core hypotheses: (H1) effective update rank (erank) escape beyond low-rank bottlenecks, (H2) domain-specific optimal inertia f* and fractal dimension D_f(f*), (H3) static vs. dynamic gradient-covariance axis ordering, and (H4) surjective Fisher percolation over disconnected Top-K hubs.

We then extend the engine with porous-media obstacle registration, Coulomb degree repulsion, vein sealing, and perimeter depinning. For GPU execution, we implement fused Triton [7] Block Sparse Row (BSR-16/BSR-8) Tensor-Core kernels spanning Grouped-Query Attention (GQA) and Swish-Gated Linear Unit (SwiGLU) Multilayer Perceptron (MLP) layers. We evaluate in-place 4-bit NormalFloat (NF4) merging and sequential continual adaptation with anchor-safe learning-rate selection (ASLR) and backward transfer (BWT) across all eight benchmarks in Table 2, scaling up to Qwen2.5-7B [8] (r ∈ {2,…,32} and T=8 stages) and Mistral-7B-v0.3 [9] with public MMLU [10] (Massive Multitask Language Understanding) and GSM8K [11] (Grade School Math 8K) retention.

![Figure 1: Exact-K porous-media mechanism overview](../docs/figures/fig0_porous_mechanism_overview.png)

*Figure 1: Exact-K porous-media mechanism overview. Illustrative programmatic output of our Numba exact-K kernel, thermal depinning, and PorousObstacleRegistry on a synthetic 96×96 prior-hub landscape R^{(0)}_ij (dashed contours: top-15% hubs R^{(0)}_ij ≥ 0.85) at matched integer budget K = r(H+W) = 384 (r=2, 4.17% density) per stage; erank values use synthetic i.i.d. Gaussian weights and depinning uses synthetic proxy magnitudes. Panels C–D invade raw unnormalized porous permeability C̃^{(t)}_ij for visual contrast; Panel C includes 15% perimeter depinning while Panel D shows four sequential pre-depinning stage invasions (T1–T4). (A) LoRA smears a dense rank-2 update over 100% of coordinates and hubs. (B) Greedy Fisher-TopK packs 76.8% of active sites inside prior hubs with 0% spanning. (C) Depin-CFisher-IP (f=4.2, β=2.0, γ=1.8) deflects around hubs (0.0% hits), spans 100% via its locked gold backbone, regrows 15% perimeter sites (58 swaps), and raises effective rank to 16.9. (D) Sequential vein precipitation routes four disjoint stages (T1–T4) around hubs and prior veins with 4×100% spanning, 0.0% hub hits, and 0.0% cross-stage overlap.*

### 1.1 Related Work and Novelty Positioning

Our framework bridges four research threads:

- **(1) Sparse and Regrowth PEFT:** Prior methods select weights or blocks via L_0 penalties (*Diff Pruning* [12]), Fisher Top-K (*FISH Mask* [3], *Child-Tuning* [13]), Lottery-Ticket masks (*LT-SFT* [14]), RigL-style [15] regrowth (*SpIEL* [16]), submatrix selection (*SMT* [17]), or co-permuted blocks (*S²FT* [18]). None enforce spanning percolation paths, and our thermal depinning confines regrowth to the 4-connected cluster perimeter while locking a spanning backbone.
- **(2) Low-Rank + Sparse Hybrids:** *RoSA* [19] pairs LoRA with greedy Top-K sparse residuals (ΔW = B_LoRA A_LoRA + S_res) to improve single-task accuracy. Our Hybrid-LoRA-CFisher instead combines a rank-1 LoRA base with a porous-media percolation cluster to limit replay-free forgetting.
- **(3) Flow Conservation and Expanders:** *SynFlow* [20] conserves path flow during pruning, and *Deep Expander Networks* [21] construct sparse expanders from scratch. Our Coulomb degree-repulsive IP is the first constructive percolation engine uniting spanning paths with expander degree uniformity for PEFT.
- **(4) Low-Forgetting Continual Fine-Tuning:** Elastic Weight Consolidation (*EWC*) [22] applies dense Fisher penalties, while *Sparse Memory Finetuning* [23] relies on Product-Key Memory layers and TF-IDF routing. Contrastive-Fisher-IP operates directly on standard nn.Linear layers and merges cleanly with zero inference overhead.

---

## 2. Exact-K Inertial Percolation Formulation

### 2.1 Inertial Site Invasion Kernel

Consider a layer of raw shape H_raw × W_raw (element-level d_out × d_in, or B×B tile-level (d_out/B) × (d_in/B) for B ∈ {8, 16}, where all evaluated block-sparse layers satisfy exact divisibility B | d_out, B | d_in). Whenever H_raw > W_raw, the lattice is transposed so that invasion always spans the shorter axis: H = min(H_raw, W_raw) and W_lat = max(H_raw, W_raw), then transposed back to (H_raw, W_raw) after mask synthesis; physically, spanning the shorter axis enforces surjective row coverage (d_i ≥ 1 across 100% of bottleneck channels). The resulting lattice has N = H·W_lat sites with permeabilities p_ij ∈ (0, 1]. For Fractal-IP(f), p_ij ~ 𝒰(0,1); for Fisher-IP(f), p_ij = q_{S,ij} (empirical Cumulative Distribution Function, CDF, rank-normalization of S_ij = 𝔼[(∂ℒ/∂W_ij)²]); for Contrastive-Fisher-IP, p_ij = rank_norm(C̃_ij) (Section 2.4). For block-sparse adapters of tile size B ∈ {8, 16}, tile-level Fisher scores are mean-pooled over each non-overlapping block, S̄_ab = (1/B²) ∑_{(u,v) ∈ ℬ_ab} S_uv (benchmark-specific Fisher sample counts appear in Section 3).

Invasion initializes a binary max-heap with all sites on row i=0 and advances toward row H−1 in O((N+K) log N) time when γ=0. Unchosen 4-neighbors of each invaded site are pushed onto the max-heap with baseline keys p_rep (deduplicated via a visited-state array). For f > 1, after invading (i_last, j_last), the kernel implements a directed-field max-heap permeability surrogate inspired by Kayalar and Erzan [6], with (E=0.72, 0.55, 1.35) calibrated once on synthetic uniform 256×256 lattices and never tuned on downstream tasks:

- ω(Δi; E) = 1 if Δi = +1; max(0, 1 − 0.55 E) if Δi = 0; max(0, 1 − 1.35 E) if Δi = −1. **(Eq. 1)**
- p_eff(i′, j′) = [1 + (f − 1) ω(Δi; E)] p_rep(i′, j′). **(Eq. 2)**

The kernel compares p_eff transiently against the heap maximum without pushing boosted priorities onto the heap (at E=0.72, lateral weight is 0.604 and upward weight is 0.028). Three mathematical properties distinguish this surrogate from classic 1/f resistance division: (i) multiplicative boosting allows p_eff > 1 while heap keys satisfy p_rep ≤ 1, producing unconditional tip capture whenever a downward neighbor satisfies p_rep > 1/f (e.g., p_rep > 0.238 at f=4.2); (ii) ω(Δi; E) encodes static downward-axis persistence rather than prior-step velocity-vector memory; and (iii) under Coulomb degree repulsion (γ > 0), p_rep(i,j) = p_ij / [1 + γ(d_i/d̄_i + d_j/d̄_j)] (with live active counts d_i, d_j and means d̄_i = K_site/H, d̄_j = K_site/W_lat, K_site = K element or K_b = K/B² tile) uses lazy max-heap root re-keying in O((N + K + R_rekey) log N) time (R_rekey total re-pushes; worst-case O(K(H+W_lat))).

### 2.2 Bit-Exact Budget Matching (K = r(d_out + d_in))

To guarantee exact integer parameter parity with LoRA(r), let N_break(f) denote the unconstrained breakthrough cluster mass (sites invaded before touching row H−1). Our kernel handles both regimes (Figure 2):

- **Pruned-Backbone Regime (N_break(f) > K_site, low f):** Parent pointers trace the invasion-tree lineage 𝒫_span from row H−1 back to row 0. If |𝒫_span| > K_site, a 4-connected BFS shortest geodesic replaces it (truncating from row 0 with spanned=false if even the geodesic exceeds K_site, explaining why Walker2d r=1 at K=512 on 256² spans 67.5%–87.5% of layers). All backbone sites are locked, and the remaining K_site − |𝒫_span| slots expand 4-connectedly via a chronological min-heap keyed by invasion time.
- **Multi-Filament Regime (N_break(f) < K_site, high f):** Additional inertial filaments nucleate sequentially from unvisited row-0 seeds until exact support ‖M‖_0 = K_site is reached.

For block-sparse adapters of tile size B ∈ {8, 16}, invasion operates on the tile lattice with exact tile budget K_b = K/B² (whenever B² | K; exact across all 7B layers studied).

![Figure 2: Exact-K inertial invasion-percolation masks and fractal crossover](../docs/figures/fig1_fractal_masks_and_df.png)

*Figure 2: Exact-K inertial invasion-percolation masks and fractal crossover. (A1–A5) Synthetic uniform p_ij ~ 𝒰(0,1) 256×256 masks at exact K=4,096 (r=8) across f ∈ {1.0, 2.2, 4.2, 8.0, 18.0}; D_f^{int,1} denotes the single-seed breakthrough dimension of the displayed realization. (B) Monotonic decrease of 2D surrogate breakthrough dimension D_f^int(f) (1.73 at f=1.0, 1.58 at f=4.2, 1.08 at f=18.0) vs. finite-budget mask dimension D_f^mask(f) (n=8 seeds, mean±1 SD, ddof=0). (C) Transition from single-component pruned backbones (f ≤ 1.5) to multi-filament clusters (n=8 seeds, ±1 SD shaded, clipped to valid [0,1] and ≥ 0 bounds); mean component count peaks near f=6.0 (~12.5 components) before consolidating at f=18.0.*

### 2.3 Axis Ordering and Effective Update Rank

We compare three axis-ordering schemes sharing the exact same 2D cluster M_ord (identical K and row/column degree multisets) via row/column index permutations (π_row, π_col):

1. **Static W_0 Fiedler (Fractal-IP):** Axes follow the Fiedler eigenvector v_2 [24] of the k-Nearest-Neighbor (k-NN, k_nn = 32) positive cosine-affinity Laplacian of frozen W_0 (for BSR tile adapters, the (H_b × W_b) signed-RMS tile summary of W_0; absolute correlations with sparse eigsh and 10⁻⁴ sequential path floor when n > 2,048).
2. **Random Permutation Control (Fractal-IP-Permuted):** Uniform random permutations replace (π_row, π_col), isolating 2D Fiedler contiguity from degree structure.
3. **Dynamic Gradient-Covariance Fiedler (Fractal-IP-Grad, Fisher-IP-Grad):** Axes follow Fiedler eigenvectors of empirical gradient correlations from C_row = 𝔼[GGᵀ] and C_col = 𝔼[GᵀG] (G = ∂ℒ/∂W) over 8 shuffled training micro-batches.

Adapters store only the 1D trainable vector θ ∈ ℝ^K, zero-initialized so ΔW_0 ≡ 0. Update dimensionality is quantified via the Roy–Vetterli effective rank [25], erank(ΔW) = exp(−∑_k σ̃_k ln σ̃_k), where σ̃_k = σ_k / ∑_j σ_j with the convention 0 ln 0 = 0.

### 2.4 Porous-Media Solidification, Vein Sealing & Perimeter Depinning

Table 1 summarizes all evaluated adapter variants. Porous-media contrastive adapters fix tip inertia at f = 4.2, obstacle exponent β = 2.0, and Coulomb repulsion γ = 1.8. Let q_{task,ij}^{(t)}, q_{prior,ij} ∈ (0,1] denote empirical CDF quantiles of task Fisher S_task^{(t)} and task-agnostic prior Fisher S_prior. Single-stage Contrastive-Fisher-IP computes C_ij = q_{task,ij} · max(1 − q_{prior,ij}, 1/N)^β, treating high-q_prior coordinates as low-permeability obstacles. Across sequential stages t = 1, …, T, a cumulative obstacle registry initializes R^{(0)}_ij = min(1 − 10⁻⁶, q_{prior,ij}) from the Universal Prior Anchor Pack, computes stage-t permeability, and—in the Global solidification mode (Depin-CFisher-IP Global, default for Sections 4.4–4.6 and 4.8)—updates the rock map via **(Eq. 3)**:

- C^{(t)}_ij = q^{(t)}_{task,ij} · max(1 − R^{(t−1)}_ij, 10⁻⁶)^β,
- R^{(t)}_ij = min(1 − 10⁻⁶, max(R^{(t−1)}_ij, λ_t q^{(t)}_{task,ij})),

with β = 2.0 and solidification rate λ_t = 0.90. Here 1/N (single-stage) and 10⁻⁶ (continual) clamp *pore openness* (1 − R_ij) *before* raising to β, after which open pores undergo a second empirical-CDF rank-normalization onto {1/N_open, …, 1} (preserving exact 0 on sealed V^{(t−1)} entries): p^{(t)}_ij = rank_norm(C̃^{(t)}_ij). Because f > 1 and γ > 0 are not invariant to nonlinear monotone rescaling, this second rank-normalization actively flattens heavy-tailed Fisher spectra onto 𝒰(0,1] so (f, E, γ) preserve consistent tip-capture probabilities across layers.

Under *invaded-channel mineral precipitation* (Depin-CFisher-IP Vein), only coordinates in the post-depinning active mask support supp(M^{(t)}) are sealed, and the registry maintains a cumulative binary vein mask V^{(t−1)} = ⋃_{τ<t} supp(M^{(τ)}):

- R^{(t)}_ij = min(1 − 10⁻⁶, max(R^{(t−1)}_ij, 0.98)) if (i,j) ∈ supp(M^{(t)}), else R^{(t−1)}_ij;
- C̃^{(t)}_ij = 0 if (i,j) ∈ V^{(t−1)} and |V^{(t−1)}| ≤ N_tile − K_b, else C^{(t)}_ij, **(Eq. 4)**

where N_tile = H·W_lat is the total number of tiles in the layer. Because (1 − 0.98)² = 4×10⁻⁴ > 0 only discourages reuse, setting C̃^{(t)}_ij = 0 on V^{(t−1)} guarantees exact 0.00% cross-stage tile collision whenever at least K_b unsealed pores remain (Figure 1C–D).

For *backbone-locked thermal depinning*, we lock the spanning path 𝒫_span, prune round(ρ_depin · K_site) (ρ_depin = 0.15 of *total* active sites/tiles K_site, drawn from non-backbone active sites and capped at available non-backbone count) weakest entries scored by |ΔW_ij| (element) or tile Frobenius norm ‖ΔW_B‖_F (block), and re-invade an equal count of highest-permeability unvisited 4-neighbor perimeter sites. Surviving coordinates retain AdamW momentum; regrown coordinates reset first moment to 0 and initialize second moment (exp_avg_sq) to the mean of surviving coordinates. Single-stage runs depin at one-third of training epochs using live mid-training squared gradients; continual block-sparse runs depin at midpoint reusing stage-start contrastive tile-Fisher permeability to avoid a mid-stage 7B Fisher pass. Bit-exact Hybrid-LoRA-CFisher selects r_LoRA = min{c ∈ {1, …, r−1} : B² | (r − c)(d_out + d_in)}, yielding a 1+(r−1) split across all Symbolic and LLM layers and a 2+6 split on the 24 ViT-Small MLP projections in 16×16 mode at r=8.

**Table 1:** Taxonomy of all evaluated parameter-efficient adapter variants at matched integer budget K = r(d_out + d_in). Short plot abbreviations appear in parentheses. Standard Depin-CFisher-IP uses Global solidification (Eq. 3) unless tagged Vein (Eq. 4).

| Variant (Plot Label) | Structure | Landscape | Rep. γ / Obst. R | Depin. |
| :--- | :--- | :--- | :--- | :--- |
| LoRA | Dense B_LoRA A_LoRA | None | None | No |
| Random-Sparse (Rand-Sp) | Sparse exact-K | Uniform random | None | No |
| Fisher-TopK (Fish-TK) | Sparse exact-K | Greedy top-K S_task | None | No |
| RoSA-Hybrid (RoSA) | LoRA + Top-K sparse | Greedy top-K S_task | None | No |
| Fractal-IP / Perm / Grad | Sparse IP (f ≥ 1) | Uniform 𝒰(0,1) | γ=0, none | No |
| Repulsive-Fractal-IP (Repuls-IP) | Sparse IP (f=4.2,18) | Uniform 𝒰(0,1) | γ=1.8, none | No |
| Depin-Fractal-IP (Depin-Frac) | Sparse IP (f=18) | Uniform 𝒰(0,1) | γ=1.8, none | 1/3 live |
| Fisher-IP / Grad (Fish-IP) | Sparse IP (f ≥ 1) | Rank-norm S_task | γ=0, none | No |
| Contrastive-Fisher-TopK (CFisher-TopK) | Sparse exact-K | Greedy top-K C_ij | γ=0, R^(0) (β=2) | No |
| Contrastive-Fisher-IP (CFisher-IP) | Sparse IP (f=4.2) | Rank-norm C_ij | γ=1.8, R^(0) (β=2) | No |
| Depin-CFisher-IP Global (Depin-CF) | Sparse IP (f=4.2) | Rank-norm C^(t)_ij | γ=1.8, Eq. 3 | Yes |
| Depin-CFisher-IP Vein (Vein) | Sparse IP (f=4.2) | Rank-norm C̃^(t)_ij | γ=1.8, Eq. 4 | Yes |
| Hybrid-LoRA-CFisher (Hybrid-CF) | LoRA + CFisher-IP | Rank-norm C^(t)_ij | γ=1.8, Eq. 3 | Yes |

### 2.5 Block-Spanning Ratio & Fused Triton BSR Kernels

For tile size B×B at rank r on a layer of shape d_out × d_in (oriented so invasion spans the shorter axis), K_b = K/B² tiles can cover at most K_b of the max(d_out, d_in)/B long-axis tile columns. Thus, the long-axis tile-coverage ratio satisfies **(Eq. 5)**:

η(B) = r(d_out + d_in) / (B · max(d_out, d_in)) ≥ 1  ⟺  B ≤ r(1 + min(d_out, d_in)/max(d_out, d_in)) ≡ B_crit.

When η(B) < 1, at least 1 − η(B) of long-axis channels remain unreachable (whereas short-axis spanning K_b ≥ H_b is already satisfied at r=8, B=16). On Qwen2.5-7B at r=8, B_crit = 9.14 on the 56 GQA k,v projections (512×3584, η(16)=0.571), 9.51 on the 84 SwiGLU MLP projections (18944×3584, η(16)=0.595), and 16.00 on the 56 square q,o projections (3584², η(16)=1.00). Thus, 16×16 falls sub-critical on all 140 rectangular 7B layers, whereas 8×8 is super-critical (η(8) = 1.14–2.00). On Mistral-7B-v0.3 (r=8, 32,768-token vocabulary), wider heads yield B_crit = 10.00 (GQA k,v) and 10.29 (MLP), with η(16) = 0.625–0.643.

To execute sparse updates without materializing dense (d_out, d_in) workspaces, we implement fused Triton 3.9 [7] BSR-16 and 2-tile-packed BSR-8 Tensor-Core kernels at sequence batch size N_tok = 1,024: forward Sparse-Dense Matrix Multiplication (SpMM), lock-free transposed SpMM for input gradients δX = δY·ΔW, and indexed Sampled Dense-Dense Matrix Multiplication (SDDMM) for tile gradients (packing pairs of 8×8 tiles into 16×16 tl.dot operations), paired with hook-streamed tile-Fisher accumulation (~102 MB on a 7B model).

**Table 2:** Audited bit-exact trainable adapter float budgets K across all eight benchmarks (2,458 sequential single-GPU stage and calibration runs). Percentages divide K by the adapted-projection parameter count (Qwen2.5-1.5B: 154,140,672 across 112 q,k,v,o and 1,310,195,712 across 196 Attn+MLP; Qwen2.5-7B: 6,525,288,448; Mistral-7B-v0.3: 6,979,321,856). Identical unfrozen task output heads are co-trained across all PEFT methods on Walker2d (+5,911 floats), EuroSAT (+3,850), and DTD (+18,095); Symbolic and all LLMs add 0 head floats. *5-octave Qwen2.5-7B scaling additionally evaluates r ∈ {2, 4, 16, 32} (K = 5.05M, 10.09M, 40.37M, and 80.74M floats/stage).

| Benchmark | Model (Layers) | r=1 (K) | r=8 (K) | Seeds | Metrics |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 1. Walker2d [26] | MLP-ResNet (8, 256²) | 4,096 (0.78%) | 32,768 (6.25%) | 5 | Pert. & Clean Return |
| 2. EuroSAT [27, 28] | ViT-S/16 (36, d=384) | 64,512 (0.33%) | 516,096 (2.65%) | 5 | 20-shot Top-1 Acc |
| 3. DTD [27, 29] | ViT-S/16 (36, d=384) | 64,512 (0.33%) | 516,096 (2.65%) | 5 | 8-shot Top-1 Acc |
| 4. Symbolic Shift | 4-L Causal Transf. (16, d=256) | 16,384 (0.52%) | 131,072 (4.17%) | 5 | Mod-19 OP_0, OP_1..3 |
| 5. Qwen2.5-1.5B [8] | 112 q,k,v,o (d=1536) | 272,384 (0.18%) | 2.18M (1.41%) | 3 | Titan-23, PPL, Math |
| 6. Qwen2.5-1.5B Cont. | 196 Attn+MLP | — | 9.23M (0.70%) | 3 | 4-Stg (bf16/NF4), BWT |
| 7. Qwen2.5-7B Cont. | 196 Attn+MLP | — | 20.19M (0.31%)* | 3 | 4/8-Stg, MMLU, GSM8K |
| 8. Mistral-7B-v0.3 [9] | 224 Attn+MLP | — | 20.97M (0.30%) | 3 | 4-Stg, MMLU, GSM8K |

---

## 3. Experimental Protocol

**Run Breakdown, Fisher Accumulation, and Hardware.** The 2,458 sequential single-GPU runs comprise 2,150 evaluation runs/stages plus 308 validation LR-calibration fits: 1,448 core H1–H4 runs (1,320 evaluation + 128 LR fits), 160 dynamic-ordering runs, 69 single-task Qwen2.5-1.5B runs (57 evaluation + 12 LR fits), 237 porous/repulsion/depinning/hybrid runs (145 core + 36 LLM evaluation + 56 LR trials), 128 Qwen2.5-1.5B continual runs (96 merge stages + 32 LR fits), 112 Qwen2.5-7B 4-stage runs (84 stages + 28 LR fits), 144 Qwen2.5-7B 5-octave runs (108 stages + 36 LR fits across 27 trajectories), 96 Qwen2.5-7B 8-stage runs (12×8 stages reusing calibrated 7B LRs), and 64 Mistral-7B-v0.3 runs (48 stages + 16 ASLR fits). In the released code and data archive, raw lr_calibration_runs.jsonl contains 160 lines (128 unique core fits plus 32 duplicate Walker2d alias rows), single-task LLM LRs reside in llm_lr_calibration.json, porous/hybrid calibration JSONs persist the 8 winning scalar LRs selected across 32 grid points (56 validation fits), and the 27 five-octave trajectories split across b1_scaling/ (12 trajectories; its post-processed summary JSON stamps the local aggregation GPU string while logged base metrics confirm L4 execution) and r_curve/ (15 trajectories). Empirical task-Fisher scores use 2 training batches on core and single-task Qwen2.5-1.5B benchmarks, 8 shuffled micro-batches when co-estimating gradient covariance, and 32 examples (task or anchor; 16 in 1.5B LR calibration) on Qwen2.5-1.5B continual, Qwen2.5-7B, and Mistral-7B-v0.3. Dedicated NVIDIA L4 (24 GB) GPUs executed the 4-stage and 5-octave Qwen2.5-7B tracks; an NVIDIA GeForce RTX 4080 SUPER (16 GB) executed all other benchmarks.

**Benchmarks and Evaluation Slices.** Vision adaptation uses Vision Transformer Small (ViT-S/16) on EuroSAT and Describable Textures Dataset (DTD). *Walker2d* tests continuous MuJoCo [26] control under simultaneous 2.2× right-leg mass and body inertia scaling, 1/2.2 weakened right-leg actuator gear, and 0.45× floor friction (unadapted return 357.7). *Symbolic Shift* trains a 4-layer causal Transformer on four 2-step ℤ_19 operators, then shifts only OP_0 from (x+2y)z to (2x+3y)+2z mod 19 while measuring zero-replay retention on unseen OP_1..3. All LLM reasoning and continual suites are synthetic structured benchmarks built from deterministic generators with disjoint held-out splits. *Titan-23* generates 12 two-step ℤ_23 chain-of-thought (CoT) templates (336 train / 96 val / 240 test; 28/8/20 per template, disjoint triples). *MathRet* evaluates 1-shot decimal 2-step arithmetic (60 items in single-task Qwen2.5-1.5B; 90 items in continual suites).

Continual merging runs across disjoint enterprise domains (192 train / 48 val / 80 test per domain): T1_SQL (SQL aggregation), T2_Clinical (allergy-aware dosing protocols), T3_Tool_API (JSON API synthesis), T4_Titan (modular arithmetic CoT), T5_Cypher_Graph (Neo4j Cypher queries), T6_Sec_Firewall (zero-trust firewall policies), T7_K8s_Manifest (Kubernetes patch manifests), and T8_PromQL_Telemetry (PromQL alert expressions). All Titan-23 and T1–T8 accuracy evaluations use normalized exact-match under greedy decoding (a 112-token T1_SQL cap applied to all logged continual runs; the default cap in the released code is 144 tokens). Language retention reports perplexity (PPL) on WikiText-2 [30] test slices (48 paragraphs in single-task Qwen2.5-1.5B, base PPL 17.27; 32 paragraphs in continual suites, base PPL 16.64 on 1.5B and 10.32 on 7B: L4 10.321, RTX 4080S 10.315). Public retention uses fixed stratified slices of 5-shot MMLU [10] (200 items, 20/subject × 10) and 4-shot GSM8K [11] (100 items). Stage-0 obstacles and anchor-safe LR calibration share a built-in 32-sequence Universal Prior Anchor Pack (four 8-sequence strata truncated at 192 tokens: encyclopedic science/history prose, multi-step math derivations, Python/SQL code, and JSON/tool-use turns), strictly disjoint from WikiText-2 test, MMLU, GSM8K, and T1–T8.

**Optimization, ASLR, and Statistics.** All adapters train in bfloat16 (bf16) with AdamW [31] (weight decay 10⁻⁴ on Walker2d, 0.01 on all other benchmarks; α = r so α/r = 1; continual runs use 4 epochs/stage and effective batch size 16). RoSA-Hybrid (1+7) pairs a rank-1 LoRA base with rank-7 greedy Top-K sparse residuals. Per-family learning rates (LRs) are tuned on disjoint validation splits over 4-point grids ({3×10⁻⁴, 10⁻³, 3×10⁻³, 10⁻²} for core PEFT; {3×10⁻⁵, 10⁻⁴, 3×10⁻⁴, 10⁻³} for Full-FT; {10⁻⁴, 3×10⁻⁴, 10⁻³, 3×10⁻³} for porous/depinning and all LLMs). On 7B continual tracks, ASLR maximizes (round(Acc_val, 4), −round(ℒ_anchor, 6), −ℒ_val) using post-merge Stage-1 anchor Negative Log-Likelihood (NLL) ℒ_anchor, whereas non-ASLR maximizes (round(Acc_val, 6), −ℒ_val, −ℒ_anchor). On Qwen2.5-1.5B continual merging, calibration selected the smallest grid LR maximizing strict validation accuracy Acc_val (without NLL tie-breaking), and the 4-bit NF4 track scored unmerged candidate adapters prior to re-quantized merging.

In sequential T-stage merging with accuracy matrix A_{t,j}, we report AvgAcc_T = (1/T)∑_j A_{T,j}, Diag = (1/T)∑_j A_{j,j}, BWT = (1/(T−1))∑_{j<T}(A_{T,j} − A_{j,j}), and MeanColl (mean fraction of stage-t active tiles intersecting ⋃_{τ<t} supp(M^{(τ)}) for t ≥ 2). Automated 375-test audits verify exact-K parity, zero leakage, and bit-identical frozen base weights. Tables report mean ± std using population SD (ddof=0, which scales n=3 spreads by √(2/3) ≈ 0.816 relative to sample SD); paired two-sided t-tests use unbiased ddof=1 (uncorrected p-values). Because 7B tracks use n=3 seeds (2 degrees of freedom), moderate differences warrant cautious interpretation: under within-track Holm–Bonferroni correction, all five octaves of Qwen2.5-7B WikiText-2 PPL shielding (max adjusted p=0.0245) and 8-stage AvgAcc_8 (+17.97 pp, p=0.0021) remain significant, whereas borderline r=8 and r=32 AvgAcc_4 gains (p ≈ 0.032–0.033) are uncorrected.

---

## 4. Empirical Results

### 4.1 Full-Rank Escape and Domain-Specific Inertia (H1 & H2)

Figure 3 confirms **H1**. At r=8 with f=4.2, Fractal-IP reaches erank(ΔW) = 135.79 on Symbolic (33.0× above LoRA's 4.12), 110.61 on Walker2d (17.1× vs. 6.45), 178.17 on EuroSAT (27.2× vs. 6.54), 181.41 on DTD (26.3× vs. 6.89; 324.54 at f=18.0), and 291.98 on Qwen2.5-1.5B (50.8× vs. 5.745), whereas LoRA terminates abruptly at k = r. On modular Symbolic routing (K=131,072), LoRA collapses to 12.25% ± 10.98% (5.84% sibling retention), while Fractal-IP (f=18.0) reaches 51.37% ± 0.74% (+39.12 pp, p=0.0023; 26.26% retention). On Walker2d (K=32,768), Fractal-IP (f=18.0) attains perturbed return 3196.3 ± 49.8 vs. LoRA's 3102.5 ± 85.0 (p=0.0296) and Full-FT's 2943.7 ± 139.7. On EuroSAT (K=516,096), Fractal-IP surpasses Random-Sparse in 1×1 mode (f=2.2, +0.86 pp, p=0.0169) and achieves 91.52% ± 0.48% in 16×16 mode (f=8.0, p=0.7191, not significant [n.s.] vs. LoRA's 91.16% ± 1.92%). On single-task few-shot ViT-Small vision shifts (without forgetting or 4-bit merging), dense LoRA slightly leads or ties sparse masks via beneficial low-rank capacity regularization; on discrete Symbolic lookup routing, Random-Sparse slightly exceeds Fractal-IP (52.81% ± 1.23% vs. 51.37% ± 0.74%) via uniform bipartite expansion.

![Figure 3: Effective update rank and singular spectra](../docs/figures/fig3_erank_and_spectra.png)

*Figure 3: Effective update rank and singular spectra (H1). (A) At identical float count K (r=8, mean±1 SD, ddof=0; n=5 core tasks, n=3 Qwen2.5-1.5B with Full-FT omitted), Fractal-IP (f=4.2) exceeds LoRA's rank-8 cap by 17×–51× (291.98±4.67 vs. 5.745±0.021 on Qwen2.5-1.5B, 50.8×). (B) Normalized singular-value decay on DTD (n=5, r=4,8 & Full-FT) with linear tail zoom inset (0.35–1.03); exact-zero LoRA values (k > r) are clamped to 10⁻⁷ for log plotting.*

Figure 4 shows **H2** is *directionally supported*: mean optimal inertia shifts systematically across domains from dense sponges on smooth vision to quasi-1D filaments on discrete routing, though single-domain paired peak-vs.-extreme tests reach significance mainly at r=8. EuroSAT peaks at low inertia (f*=2.2: 89.50% at r=4, n.s.; 90.46% at r=8, p=0.0274 vs. f=18). Walker2d peaks at f*=4.2 for r=4 (3124.0, n.s.) and f*=18.0 for r=8 (3196.3, p=0.0569 vs. f=1). DTD remains flat around f*=4.2 (65.47% at r=4 and 64.89% at r=8, all p ≥ 0.2195 vs. f=1 and f=18). Symbolic climbs toward multi-filament f*=18.0 (41.78% at r=4, n.s.; 51.37% at r=8, p=0.0219 vs. f=1).

![Figure 4: Domain-specific optimal inertia f*](../docs/figures/fig2_score_vs_df_domains.png)

*Figure 4: Domain-specific optimal inertia f* (H2). Multi-seed test scores (mean±1 SD, ddof=0, n=5) vs. log tip inertia f at r=4 (A–D) and r=8 (E–H), with calibrated 256² square-lattice intrinsic dimension D_f^int(f) on the top axis. Multiplicative x-dodge separates Ordered Fractal-IP, Permuted, and Fisher-IP (f=2.2 not evaluated for Fisher-IP) at their true f coordinates.*

### 4.2 Fisher-Guided Connectivity (H4) and Axis Ordering (H3)

Confirming **H4** (Figure 5), Fisher-IP replaces disconnected element-level Fisher-TopK hubs (0% spanning across core tasks; 0.9%–1.8%, mean 1.2%, on Qwen2.5-1.5B r=1) with 97.2%–100.0% element spanning on DTD (r=1), 99%–100% on Symbolic, EuroSAT, r ≥ 4 DTD, and Qwen2.5-1.5B, and 67.5%–87.5% on Walker2d (r=1; mean 78.1% across f, 75.0% at f=4.2, 87.5% at f=8.0). With **zero test-set tuning (fixed f=4.2)**, Fisher-IP achieves **9/14 strict wins** over Fisher-TopK (6 at p<0.05: EuroSAT r=8 p=0.0237; DTD r=1 p=0.0389, r=4 p=0.0007, r=8 p=0.0014; Symbolic r=1 p=0.0131, r=8 p=0.0021), **1 exact tie** (Symbolic r=2: both 5.21%), and 4 non-significant losses (Walker2d r=2,8, EuroSAT r=4, Symbolic r=4). As a post-hoc upper-bound envelope, oracle best-f selection over {1.0, 4.2, 8.0, 18.0} reaches 12/14 wins (8 at p<0.05, including +6.94 pp on r=8 DTD and +9.63 pp on r=8 Symbolic).

![Figure 5: Fisher-guided percolation vs disconnected FISH Mask](../docs/figures/fig5_fisher_ultrasparse_h4.png)

*Figure 5: Fisher-guided percolation vs. disconnected FISH Mask (H4). Mean±1 SD (ddof=0, n=5 seeds, slight multiplicative x-dodge applied for legibility). Fixed f=4.2 (dashed green, zero test-set tuning) achieves 9/14 strict wins (6 at p<0.05), 1 exact tie (Symbolic r=2), and 4 non-significant losses against Fisher-TopK; post-hoc oracle best-f (solid dark green) reaches 12/14 wins. Note: r=2 was omitted on ViT-Small benchmarks.*

Turning to **H3**, static W_0 Fiedler ordering matches random axis permutation on 58/60 paired 5-seed conditions (p ≥ 0.05; exceptions: 16×16 EuroSAT at f=18.0, +0.74 pp, p=0.0036; 1×1 Symbolic at f=1.0, −1.97 pp, p=0.0078), falsifying static **H3**. Why does 2D inertial percolation still work so reliably on permutation-equivariant linear maps? Three bipartite invariants survive axis permutation: (1) top-to-bottom 2D spanning acts as a constructive *surjective short-axis channel-coverage regularizer* (d_i ≥ 1), preventing rank-one Fisher-TopK hub collapse; (2) effective rank (erank), Coulomb degree repulsion (γ), and rectangular long-axis tile reachability (η(B), B_crit) are strict bipartite invariants; and (3) porous obstacles (R^{(t)}) and vein sealing (V^{(t−1)}) act in fixed weight coordinates across sequential merges. Dynamic gradient-covariance ordering (160 runs; Figure 6A shows 10 key pairs out of 34 evaluated) yields 2 positive and 2 negative shifts among 32 core uncorrected paired tests; only Symbolic Fisher-IP survives Bonferroni correction (α = 0.05/32 = 0.00156). Smooth visual manifolds gain slightly (EuroSAT Fractal-IP-Grad: +0.42 pp, p=0.0146; DTD Fisher-IP-Grad: +0.95 pp, p=0.0194). Conversely, Walker2d 1×1 (f=18.0) drops −95.3 (p=0.0405), and Symbolic Fisher-IP-Grad decreases −11.52 pp (p=0.0014) because gradient-covariance sorting concentrates high-Fisher neurons inside a single corner block.

![Figure 6: Dynamic gradient-covariance ordering and Qwen2.5-1.5B evaluation](../docs/figures/fig8_dynamic_ordering_and_llm.png)

*Figure 6: Dynamic gradient-covariance ordering (A) and Qwen2.5-1.5B evaluation (B–D). (A) Unbiased paired shifts (±1 SEM, standard error of the mean, ddof=1, 10 key pairs of 34 evaluated; n=5 core, n=3 Qwen2.5-1.5B; †Bonferroni cutoff 0.05/32 on core tests). (B–D) Error bars show ±1 SD (ddof=0, n=3 seeds); upper error bars in (C) are clipped at 100%. (B) At r=1 (K=272k), Fisher-IP leads (49.31%, +6.94 pp vs. Fisher-TopK, p=0.0345). (C–D) At r=8 (K=2.18M), quenched Fractal-IP preserves 81.1%–85.0% decimal math (vs. LoRA 58.3%, Fractal-Grad 1×1 21.1%, p=0.0226; Fractal-Grad 16×16 72.8%) and lower WikiText-2 PPL than LoRA. Four exploded Fisher bars in (D) are capped at PPL 23.6 (±SD omitted; true means printed above dotted guides). Programmatic paired t-tests vs. matched-rank LoRA mark (D): \*p<0.05, \*\*p<0.01 (including Rand-Sp r=1, p=0.00334).*

**Table 3:** Complete 19-configuration 3-seed Qwen/Qwen2.5-1.5B results (112 GQA layers; 240-item Titan-23 base 0.0%; 48-paragraph WikiText-2 base PPL 17.27; 60-item MathRet base 100.0%). Values show mean±std (ddof=0); exploded PPL rows ≥ 10⁴ omit ±SD for compactness. Bold marks column-best within each budget/granularity block across all four metrics.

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

On Qwen/Qwen2.5-1.5B (Table 3, Figure 6B–D), Fisher-IP leads ultra-sparse plasticity at r=1 (49.31% ± 2.46%, +6.94 pp vs. Fisher-TopK, p=0.0345). At r=8, unshielded Fisher masks overwrite high-sensitivity pretrained projections (0.0% math retention), while dense LoRA drops math retention to 58.3% (PPL 21.02). Quenched Fractal-IP preserves 81.1% (1×1) and 85.0% (16×16) math retention with significantly lower PPL than LoRA (p=0.0288 and p=0.0203; p=0.0197 at r=1). Rotating axes via Fractal-IP-Grad (1×1) lowers math retention from 81.1% to 21.1% (p=0.0226), confirming causally that hub concentration drives forgetting.

### 4.3 Porous-Media Obstacles, Repulsion & Perimeter Depinning

Across 237 porous/repulsion/depinning/hybrid runs (Figure 7), three extensions unify plasticity and retention at exact budget K (with fixed f=4.2 on all contrastive adapters):

1. **Porous-Media Contrastive Percolation:** Using prior obstacles from 16 plain-English WikiText-2 train paragraphs on Qwen2.5-1.5B (pretrain on Symbolic; label-free backbone energy on ViT), Contrastive-Fisher-IP lifts Symbolic sibling retention from 7.0% (Fisher-IP) to 41.16% ± 0.73% (p = 2.3×10⁻⁷; +10.64 pp over CFisher-TopK, p=0.0002). On ViT-DTD, accuracy rises from 55.00% (Fisher-TopK) and 59.50% (Fisher-IP) to 65.51% ± 0.30% (Depin-CFisher-IP, p = 2.9×10⁻⁵ vs. TopK; +6.01 pp, p = 2.1×10⁻⁵ vs. Fisher-IP); every other method in Figure 7B significantly exceeds Fisher-TopK (p ≤ 0.0014, including LoRA 66.23%, p=4.6×10⁻⁵). On Qwen2.5-1.5B (r=8), Depin-CFisher-IP raises zero-replay math retention from 0.0% (Fisher-IP) to 95.56% ± 2.08% (p=0.0002) while WikiText-2 PPL falls to 17.79 ± 0.03 (−3.23 vs. LoRA, p=0.0034).
2. **Coulomb Repulsion & Depinning:** Purely gradient-free Repulsive-Fractal-IP (γ=1.8, f=18.0) reaches 53.36% ± 1.66% on Symbolic, while adding one-third-epoch live-gradient perimeter depinning (Depin-Fractal-IP, f=18.0) reaches 54.32% ± 1.68%, exceeding static Fractal-IP (51.37%, p=0.0340) and directionally exceeding Random-Sparse (52.81%, p=0.1371, n.s.).
3. **Hybrid-LoRA-CFisher (1+7):** Splitting K=2.18M into a rank-1 LoRA branch and rank-7 Contrastive-Fisher-IP matches LoRA on Titan-23 (62.22% vs. 62.08%, p=0.9098), retains 98.89% ± 0.79% math (+40.56 pp vs. LoRA, p=0.1736, n.s.), and cuts WikiText-2 PPL to 18.18 ± 0.08 (p=0.0036; 16×16: 18.61, p=0.0154). On discrete Symbolic routing, however, the rank-1 LoRA component limits performance (17.71% acc / 17.38% ret. in 1×1; 17.19% / 15.68% in 16×16).

![Figure 7: Porous-media obstacles, Coulomb repulsion, and depinning](../docs/figures/fig9_phase2_pareto_breakthrough.png)

*Figure 7: Porous-media obstacles, Coulomb repulsion, and depinning (237 runs). Mean±1 SD (ddof=0; n=5 in A–B, n=3 in C–D; upper error bars in C clipped at 100%). (A) Symbolic (r=8): Contrastive-Fisher-IP raises sibling retention to 41.2% (p=2.3×10⁻⁷), while Hybrid-LoRA-CFisher sits near LoRA. (B) ViT-DTD: programmatic paired t-tests vs. Fisher-TopK star every bar (\*\*p<0.01, \*\*\*p<10⁻³; Depin-CFisher-IP +10.5 pp, p=2.9×10⁻⁵; +6.0 pp vs. Fisher-IP, p=2.1×10⁻⁵). (C–D) Qwen2.5-1.5B (r=8): sparse-only Depin-CFisher-IP and Hybrid-LoRA-CFisher outperform LoRA on retention and PPL (C omits CFisher-IP and Repuls-IP for visual clarity; both appear in D). Programmatic paired t-tests vs. LoRA mark (D): \*p<0.05, \*\*p<0.01.*

### 4.4 Triton BSR Kernels, 1.5B Continual Merging & 4-Bit NF4

Figure 8 and Table 4 summarize fused Triton kernel benchmarks and 4-stage sequential continual merging on Qwen2.5-1.5B (T1_SQL → T4_Titan; 128 runs = 96 merge stages + 32 LR-calibration fits; 32-paragraph WikiText-2 base PPL 16.64).

1. **Single-Layer Speedups vs. End-to-End Wall-Clock Time:** Table 4 separates isolated Triton layer latency from full 7B continual training. On Qwen2.5-7B shapes (bf16, r=8, N_tok=1,024), pure-sparse BSR-16 cuts single-layer latency by 21%–32% and peak workspace VRAM (video RAM) by 40%–43% vs. LoRA (standalone BSR-8: 19%–26% faster vs. same-session LoRA), while HybridBSRLoRALinear matches LoRA speed. Conversely, full 7B continual trajectories run 4%–43% slower wall-clock than LoRA because frozen dense General Matrix Multiplications (GEMMs), attention, two-pass anchor+task tile-Fisher sweeps, and midpoint depinning dominate end-to-end runtime.
2. **4-Stage bf16 Merging (K=9.23M/stage, zero replay):** Hybrid-LoRA-CFisher reaches 61.46% ± 1.21%, surpassing LoRA (47.29% ± 0.90%, +14.17 pp, p=0.0013) and RoSA-Hybrid (34.06% ± 4.66%, +27.40 pp, p=0.0123). Sparse-only Depin-CFisher-IP attains 55.00% ± 0.92% with −0.97 ± 0.39 pp BWT (11× less forgetting than LoRA's −10.83 ± 2.38 pp), 100% MathRet, and 16.98 WikiText-2 PPL.
3. **In-Place 4-Bit NF4 Merging [32]:** Re-quantizing directly back to 4-bit nibbles pins dense LoRA(r=8) and RoSA at 0.00% ± 0.00% because sub-LSB (least significant bit) dense updates round back to W_0. Sparse 16×16 percolation concentrates update energy above the quantization step, yielding 34.48% ± 2.80% (Hybrid-LoRA-CFisher, p=0.0033 vs. LoRA, 80.8% SQL retained) and 32.81% ± 7.02% (sparse-only Depin-CFisher-IP, 71.7% SQL retained). Two caveats apply: Stage-1 NF4 LR calibration scored unmerged adapters, and 1D row-major blocksize=64 NF4 shares absmax scales across 4 horizontal 16×16 tiles.

**Table 4:** Isolated single-layer Triton kernel benchmarks (bf16, r=8, N_tok=1,024, RTX 4080 SUPER) and end-to-end 3-seed mean 7B continual wall-clock runtimes (minutes, incl. frozen GEMMs, attention, 2-pass tile-Fisher sweeps, midpoint depinning, and evaluation). BSR-16/Hybrid timings are persisted in triton_speed_bench.json (30 timed iters after 10 warmup); BSR-8 timings are from standalone RTX 4080S microbenchmarking. †8-stage LoRA seed 0 ran in 62.3 min (seeds 1–2 mean 43.4 min).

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

![Figure 8: Fused Triton BSR-16 scaling and 4-stage Qwen2.5-1.5B continual merging](../docs/figures/fig10_phase3_triton_and_continual.png)

*Figure 8: Fused Triton BSR-16 scaling and 4-stage Qwen2.5-1.5B continual merging (128 runs: 96 merge stages + 32 LR-calibration fits). (A) Single-layer latency and peak workspace VRAM on Qwen2.5-7B MLP shape (18944×3584, RTX 4080S, bf16, r=8, N_tok=1,024). (B–D) Mean±1 SD (ddof=0, n=3 seeds). (B) Stage-1 SQL retention across 4 zero-replay merges (Depin-CFisher-IP and Hybrid-LoRA-CFisher overlap near 99%–100%). (C) Final 4-domain accuracy in bf16 and in-place 4-bit NF4. (D) Final merged accuracy vs. BWT (base PPL 16.64).*

### 4.5 7.61B Scale-Up on Qwen/Qwen2.5-7B (4-Stage Continual Merging)

Scaling to 196 projections on Qwen/Qwen2.5-7B (adapted denominator 6,525,288,448; exact K=20,185,088/stage, 0.31%; 112 runs = 84 merge stages + 28 LR fits; Table 5, Figure 9) reflects the joint effect of the geometric block-spanning transition (Eq. 5) and anchor-safe LR calibration (ASLR). At sub-critical 16×16 (η_rect = 0.571–0.595, non-ASLR), Depin-CFisher-IP prevents RoSA collapse (66.77% vs. 19.27%, p=0.0042) and ties LoRA (69.27%, p=0.3727), though trailing on GSM8K (63.33% vs. 77.67%).

Crossing into super-critical 8×8 (BSR-8, η = 1.14–2.00) with ASLR propels Depin-CFisher-IP (8×8) to the lead on AvgAcc_4, BWT, MMLU, and GSM8K (tied on SQL). It achieves 73.23% ± 0.64% 4-domain accuracy (+3.96 pp vs. LoRA, p=0.0323; +11.15 pp vs. matched RoSA-Hybrid 8×8, p=0.0363), −0.14 ± 1.09 pp BWT (100.0% SQL and Tool API retained), 65.50% ± 0.41% MMLU (0.00 pp loss vs. base; +2.33 pp vs. RoSA 8×8, p=0.0339), and 78.00% ± 2.16% GSM8K (post-merge 4-shot GSM8K climbs +3 to +7 pp above frozen base across Tables 5–7, consistent with CoT format transfer from T4_Titan). Its WikiText-2 PPL reaches 10.60 ± 0.01 (p=0.0079 vs. LoRA; p=0.0037 vs. RoSA 8×8), while Hybrid-LoRA-CF (8²) achieves the lowest WikiPPL (10.52 ± 0.01, tied at 100.0% SQL) and Hybrid-LoRA-CF (16²) attains the highest Diag (75.00% ± 5.64%). In this initial r=8 track, LoRA (r=8) and 16×16 variants used non-ASLR val-NLL calibration (LoRA scored Acc_val=0.50 at 10⁻⁴ vs. 1.00 with lowest ℒ_val at 3×10⁻⁴; ℒ_anchor was not logged on that entry). Section 4.6 and Section 4.8 disentangle tile size from ASLR using matched-ASLR controls.

**Table 5:** 3-seed Qwen/Qwen2.5-7B (bf16, 196 projections, exact K=20,185,088/stage, 0.31%) 4-stage zero-replay merging (mean±std, ddof=0). \*ASLR calibration. NVIDIA L4 frozen base: 65.50% MMLU, 75.00% GSM8K, 10.32 WikiText-2 PPL.

| Method (Tile) | LR | AvgAcc_4 | Diag | BWT (↑) | SQL | MMLU | GSM8K | WikiPPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depin-CFisher-IP (8²) | 1×10⁻³\* | **73.23±0.64** | 73.33±1.06 | **−0.14±1.09** | **100.0±0.0** | **65.50±0.41** | **78.00±2.16** | 10.60±0.01 |
| LoRA (r=8) | 3×10⁻⁴ | 69.27±1.47 | 70.73±2.17 | −1.94±1.61 | 98.3±1.6 | 64.50±0.41 | 77.67±0.94 | 11.08±0.06 |
| Depin-CFisher-IP (16²) | 3×10⁻³ | 66.77±2.81 | 73.23±1.74 | −8.61±1.61 | 91.2±1.8 | 61.67±1.18 | 63.33±2.87 | 11.82±0.06 |
| Hybrid-LoRA-CF (8²) | 3×10⁻⁴\* | 66.35±1.21 | 67.50±0.26 | −1.53±1.29 | **100.0±0.0** | 64.83±0.62 | 76.67±0.47 | **10.52±0.01** |
| RoSA-Hybrid (8²) | 1×10⁻⁴\* | 62.08±3.72 | 71.56±1.35 | −12.64±4.44 | 88.3±5.6 | 63.17±0.47 | 77.67±2.49 | 16.57±0.51 |
| Hybrid-LoRA-CF (16²) | 3×10⁻³ | 42.81±7.81 | **75.00±5.64** | −42.92±17.04 | 11.2±14.2 | 58.50±1.08 | 34.67±6.65 | 13.09±0.18 |
| RoSA-Hybrid (16²) [19] | 1×10⁻³ | 19.27±1.88 | 71.35±3.74 | −69.44±2.55 | 0.0±0.0 | 50.83±0.24 | 22.00±4.97 | 39.21±5.92 |

![Figure 9: Qwen2.5-7B 4-stage continual merging and public retention](../docs/figures/fig11_qwen7b_public_continual.png)

*Figure 9: Qwen/Qwen2.5-7B 4-stage continual merging and public retention (112 runs: 84 merge stages + 28 LR-calibration fits; mean±1 SD, ddof=0, n=3 seeds; \*ASLR). (A) Final 4-domain accuracy. (B) Stage-1 SQL retention across 4 merges (top legend applies to B and D). (C) Post-4-merge 5-shot MMLU and 4-shot GSM8K vs. NVIDIA L4 frozen base. (D) Final accuracy vs. BWT.*

### 4.6 5-Octave Budget Scaling and Joint Coverage–ASLR Shift

Extending Qwen2.5-7B across r ∈ {2, 4, 8, 16, 32} (144 new scaling runs = 108 stages + 36 LR fits; 192 total plotted runs including r=8 from Figure 9; K = 5.05M–80.74M/stage, 0.077%–1.237% of the 6.53B adapted parameters; Table 6, Figure 10) establishes two scaling laws:

1. **Scale-Invariant Perplexity Shielding:** Depin-CFisher-IP (8×8) exceeds LoRA in mean 4-domain accuracy across all five octaves (+2.29 to +8.02 pp; 2/5 uncorrected p < 0.05: p=0.0323 at r=8, p=0.0334 at r=32; p=0.0533 at r=4, p=0.1407 at r=16, p=0.2965 at r=2, and p=0.2642 for 16×16 vs. LoRA at r=16), as well as MMLU and GSM8K, and achieves significantly lower WikiText-2 PPL at every rank (p ≤ 0.0135; Holm–Bonferroni max adjusted p=0.0245). Its PPL drift stays flat (+0.07 to +0.28), whereas LoRA drift tracks step size primarily—spiking to +1.58 under lr=10⁻³ (r=2) and falling to +0.65 when ASLR lowers lr to 10⁻⁴ (r=32)—while growing monotonically with rank (+0.50 → +0.76 → +1.28 across r ∈ {4, 8, 16}) at fixed lr=3×10⁻⁴. Half-budget r=4 Depin-CFisher-IP (71.15%) directionally exceeds double-budget r=8 LoRA (69.27%, p=0.3025, n.s.). At r=32, LoRA retains slightly higher BWT (−1.11 vs. −2.64 pp).
2. **Joint Effect of Super-Critical Tile Coverage and ASLR:** Scaling 16×16 from r=8 (η_rect = 0.571–0.595, non-ASLR) to r=16 (η_rect = 1.143–1.190, ASLR) shifts BWT (−8.61 → −1.53 pp, p=0.0080), MMLU (61.67% → 65.00%, p=0.0310), GSM8K (63.33% → 78.67%, p=0.0224), and PPL (11.82 → 10.46, p=0.0019), matching r=16 BSR-8 (73.33% vs. 73.23%, p=0.9207). Notably, (r=4, B=8) on Qwen2.5-7B (η_rect = 0.571–0.595) and 16×16 on Mistral-7B-v0.3 (η_rect = 0.625–0.643, Section 4.8) also avoid collapse under matched ASLR, demonstrating that anchor-safe calibration and super-critical tile geometry jointly stabilize continual merging. The global knee falls at r=2 (0.077%), where LoRA forgets sharply (BWT −11.25 pp, GSM8K 53.33%).

**Table 6:** 3-seed 5-octave Qwen/Qwen2.5-7B (bf16) scaling across r ∈ {2,4,8,16,32} (0.08%–1.24% of 6.53B adapted parameters; mean±std, ddof=0). \*ASLR calibration. NVIDIA L4 frozen base: 65.50% MMLU, 75.00% GSM8K, 10.32 WikiText-2 PPL.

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

![Figure 10: 5-octave Qwen2.5-7B scaling and joint coverage-ASLR shift](../docs/figures/fig12_5octave_7b_scaling.png)

*Figure 10: 5-octave Qwen/Qwen2.5-7B scaling and joint coverage–ASLR shift (144 new scaling runs; 192 total plotted runs including r=8 from Figure 9; mean±1 SD, ddof=0, n=3 seeds). (A) Final 4-domain accuracy (r=4 Depin-CFisher-IP vs. r=8 LoRA: p=0.30 n.s.). (B) Backward transfer showing the r=2 LoRA knee and the 16×16 shift from r=8† to r=16\* (p=0.0080). (C) Scale-invariant WikiText-2 PPL shielding (p ≤ 0.0135 at all 5 octaves). (D) Full 5-octave public MMLU and GSM8K curves with distinct triangle (GSM8K) and diamond (MMLU) 16×16 markers (open: r=8†, filled: r=16\*). \*ASLR; †non-ASLR.*

### 4.7 8-Stage Lifelong Continual Merging & Invaded-Channel Vein Sealing

Across 8 sequential enterprise domains (T1_SQL–T8_PromQL_Telemetry; 12 trajectories = 96 merge stages on RTX 4080 SUPER; exact K=20,185,088/stage; Table 7, Figure 11), both porous IP variants strongly outperform LoRA and RoSA-Hybrid (8×8). Depin-CFisher-IP Global (8×8) reaches 55.94% ± 1.47% (+17.97 pp vs. LoRA, p=0.0021; +19.95 pp vs. RoSA, p=0.0272), BWT −29.70 ± 1.90 pp, MMLU 65.00% ± 1.22%, GSM8K 80.00% ± 2.94%, and WikiPPL 10.62 ± 0.03 (p=0.0104 vs. LoRA; p=0.0053 vs. RoSA).

Invaded-channel mineral precipitation (Depin-CFisher-IP Vein, sealing post-depinning active tiles to R=0.98 with hard-zero cumulative vein mask V^{(t−1)}; cumulative disjoint coverage across 8 stages = 8 × 20,185,088 / 6,525,288,448 = 2.47%) enforces exact 0.00% cross-stage tile collision (p=0.00053 vs. Global 3.52%; p=4.21×10⁻⁶ vs. RoSA 50.63%), reaching 54.27% ± 2.11% (+16.30 pp vs. LoRA, p=0.0145). Comparing Vein vs. Global directly, the two tie statistically on 8-domain accuracy (p=0.4787), BWT (p=0.4001), Diag (p=0.3774), WikiPPL (p=0.6943), and GSM8K (p=0.2697), while Global holds a small MMLU edge (65.00% vs. 63.50%, p=0.0351). Strict disjointness eliminates direct parameter overwriting, whereas global Fisher shielding additionally dampens indirect activation-space interference.

**Table 7:** 3-seed 8-stage Qwen/Qwen2.5-7B (bf16, 196 BSR-8 layers, K=20.19M/stage, 0.31%; cumulative disjoint 8-stage vein coverage = 2.47%; mean±std, ddof=0). \*Reuses ASLR-calibrated 7B LRs. RTX 4080 SUPER base: 64.00% MMLU, 73.00% GSM8K, 10.32 PPL (10.315 vs. L4 10.321; bf16 Scaled Dot-Product Attention [SDPA] differences flip 3/200 MMLU and 2/100 GSM8K items vs. Table 5). All variants retain 100.0% MathRet.

| Variant (BSR-8) | LR | AvgAcc_8 | Diag | BWT (↑) | MeanColl | MMLU | GSM8K | WikiPPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA (r=8) | 3×10⁻⁴ | 37.97±0.78 | 75.26±1.95 | −42.62±1.71 | n/a | 63.17±0.47 | 79.33±0.94 | 11.04±0.04 |
| RoSA-Hybrid (8²) | 1×10⁻⁴\* | 35.99±4.81 | 81.98±2.11 | −52.56±5.69 | 50.63±0.15 | 62.67±0.62 | 79.00±1.63 | 18.10±0.75 |
| Depin-CFisher-IP Global | 1×10⁻³\* | **55.94±1.47** | 81.93±1.09 | **−29.70±1.90** | 3.52±0.11 | **65.00±1.22** | **80.00±2.94** | **10.62±0.03** |
| Depin-CFisher-IP Vein | 1×10⁻³\* | 54.27±2.11 | **82.45±1.07** | −32.20±3.46 | **0.00±0.00** | 63.50±1.08 | 76.00±3.56 | 10.64±0.06 |

![Figure 11: 8-stage Qwen2.5-7B lifelong merging and vein sealing](../docs/figures/fig13_8stage_lifelong_vein.png)

*Figure 11: 8-stage Qwen/Qwen2.5-7B lifelong merging and vein sealing (96 stages, mean±1 SD, ddof=0, n=3 seeds, RTX 4080 SUPER base 64.0% MMLU / 73.0% GSM8K). (A) Seen-domain accuracy across T1 → T8. (B) Cross-stage active tile overlap (Vein enforces exact 0.00% via hard-zero V^{(t−1)}; legend lists T2–T8 means). (C) WikiText-2 PPL drift with linear zoom inset (10.2–11.35). (D) Final accuracy vs. BWT (Vein vs. Global: p=0.48 on AvgAcc, p=0.035 on MMLU).*

### 4.8 Out-of-Sample 7.25B Generalization (Mistral-7B-v0.3)

We evaluate an independent 7.25B lineage (mistralai/Mistral-7B-v0.3 [9]: 32 layers, d=4096, d_kv=1024, d_ff=14336, 32,768-token vocabulary, 224 projections, exact K=20,971,520/stage, 0.30%; 64 runs = 48 stages + 16 ASLR fits on RTX 4080 SUPER; Table 8, Figure 12). All four methods calibrate via ASLR to 1×10⁻⁴. Mistral's SentencePiece tokenizer expands 12/48 validation and 13/80 test T1_SQL targets beyond the 112-token decode cap, setting a uniform 75.00% val / 83.75% test ceiling across all methods (pairwise deltas are unaffected).

Both porous IP granularities beat LoRA (r=8) on 3/3 seeds: Depin-CFisher-IP (8×8) reaches 56.04% ± 0.53% (+6.98 pp vs. LoRA, p=0.0165; +46.67 pp vs. RoSA, p=0.00048), retains Stage-1 SQL at 83.75% → 83.75% (0.00 pp loss), and reaches WikiPPL 11.86 ± 0.01 (p=0.0103 vs. LoRA 12.08 ± 0.04). Depin-CFisher-IP (16×16) reaches 55.10% ± 0.82% (+6.04 pp vs. LoRA, p=0.0038), 83.75% → 83.75% SQL retention, GSM8K 32.33% ± 1.70% (p=0.0494 vs. LoRA), and WikiPPL 11.86 ± 0.02 (p=0.0060 vs. LoRA). Conversely, unshielded RoSA-Hybrid (8×8) collapses on all seeds (9.38%, SQL 83.75% → 0.00%, WikiPPL 808.55 ± 372.74). LoRA drops Stage-1 SQL from 83.75% to 82.92% (−0.83 pp) while retaining a small MMLU advantage (56.33% vs. 53.83%–54.17%, p ≤ 0.0390) and tied BWT (−1.11 vs. −1.25 pp). Under matched ASLR and wider GQA heads (B_crit = 10.00–10.29), 16×16 does not collapse (p=0.2863 vs. 8×8).

**Table 8:** 3-seed out-of-sample 4-stage mistralai/Mistral-7B-v0.3 (bf16, 224 layers, K=20.97M/stage, 0.30%; all ASLR lr=1×10⁻⁴\*; mean±std, ddof=0). Uniform T1_SQL 112-token decode cap = 83.75% test. RTX 4080 SUPER base: 54.50% MMLU, 35.00% GSM8K, 100.0% MathRet, 11.85 PPL.

| Method (Tile) | LR | AvgAcc_4 | Diag | BWT (↑) | MMLU | GSM8K | MathRet | WikiPPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depin-CFisher-IP (8²) | 1×10⁻⁴\* | **56.04±0.53** | 56.98±0.15 | −1.25±0.90 | 53.83±0.94 | 29.33±2.49 | **99.63±0.52** | **11.86±0.01** |
| Depin-CFisher-IP (16²) | 1×10⁻⁴\* | 55.10±0.82 | 55.73±1.06 | **−0.83±0.34** | 54.17±0.85 | **32.33±1.70** | 99.26±0.52 | **11.86±0.02** |
| LoRA (r=8) | 1×10⁻⁴\* | 49.06±1.33 | 49.90±0.78 | −1.11±0.86 | **56.33±0.24** | 27.33±0.47 | 99.26±0.52 | 12.08±0.04 |
| RoSA-Hybrid (8²) | 1×10⁻⁴\* | 9.38±1.93 | **57.40±3.25** | −64.03±2.55 | 26.00±1.47 | 2.00±0.82 | 0.37±0.52 | 808.55±372.74 |

![Figure 12: Out-of-sample Mistral-7B-v0.3 generalization](../docs/figures/fig14_mistral7b_generalization.png)

*Figure 12: Out-of-sample Mistral-7B-v0.3 generalization (64 runs, mean±1 SD, ddof=0, n=3 seeds, K=20.97M/stage). (A) Cross-architecture 4-domain accuracy (†non-ASLR Qwen2.5-7B entries vs. ASLR Mistral-7B). (B) Stage-1 SQL retention showing true T4 − T1 SQL deltas and the 112-token SentencePiece decode ceiling (83.75%; LoRA and both Depin-CF variants overlap at 82.9%–83.8%). (C) Public MMLU, GSM8K, and decimal math retention vs. frozen base. (D) Stage-1 anchor NLL across the LR grid (n=1; LoRA and Depin-CF overlap near 1.4–2.4 for lr ≤ 10⁻³) and post-merge WikiText-2 PPL (n=3, p vs. LoRA).*

---

## 5. Discussion, Geometric Design Rules & Limitations

**Design Rules.** First, *surjective channel coverage outperforms greedy sensitivity*: at extreme sparsity (0.2%–0.8%) when single-task plasticity dominates, Fisher-IP replaces disconnected Fisher-TopK hubs with full short-axis coverage at identical parameter count. Second, *coordinate sparsity protects unpracticed skills*: without replay, leaving 98.6%–99.7% of weights untouched avoids dense low-rank drift, and porous-media obstacles prevent overwriting high-sensitivity pretrained projections. Third, *tile size interacts with B_crit and ASLR*: ASLR prevents sub-critical collapse while keeping B < B_crit = r(1 + min(d_out, d_in)/max(d_out, d_in)) eliminates long-axis channel blind spots across rectangular GQA/MLP layers. Fourth, *bipartite expansion suits discrete symbols*: static H3 falsification and opposing dynamic gradient-ordering signs show that grouping high-gradient neurons into blocks helps smooth visual manifolds but creates corner traps on discrete routing.

**Limitations.** Seven caveats bound our claims: (1) All 7B tracks evaluate n=3 paired seeds (2 df), and reported p-values are uncorrected; moderate differences (e.g., r=4 Depin-CFisher-IP vs. r=8 LoRA, p=0.3025) should be interpreted conservatively (5-octave WikiPPL and 8-stage AvgAcc_8 survive Holm–Bonferroni correction). (2) Reasoning and continual suites (Titan-23, MathRet, T1–T8) are synthetic structured benchmarks, and public retention slices are finite stratified subsets (200 MMLU, 100 GSM8K, 32–48 WikiText-2 paragraphs). (3) Reported 19%–32% speedups measure single-layer Triton kernel latency (N_tok=1,024), not end-to-end 7B wall-clock training time: full trajectories run 4%–43% slower than LoRA (Table 4) because of frozen GEMMs, attention, 2-pass anchor+task tile-Fisher sweeps, and midpoint depinning. (4) The initial r=8 Qwen2.5-7B comparison mixed non-ASLR (16×16, LoRA) and ASLR (8×8) runs; matched-ASLR tracks at r=16 and on Mistral-7B-v0.3 confirm robustness. (5) On Mistral-7B-v0.3, LoRA retains a 2.2–2.5 pp MMLU edge and ties BWT; on Qwen2.5-7B r=32, LoRA exhibits smaller BWT (−1.11 vs. −2.64 pp). (6) In-place 4-bit NF4 merging relies on 1D blocksize=64 absmax scales shared across adjacent tiles, and its Stage-1 LR calibration scored unmerged adapters; 2D tile-aligned quantization could reduce scale perturbation. (7) Pre-stage Fisher estimation adds modest overhead per continual stage (~102 MB tile-Fisher buffer on 7B) relative to Fisher-free LoRA.

---

## 6. Conclusion

A 2D inertial invasion-percolation surrogate inspired by pinned-interface dynamics [6] resolves the trade-off between sensitivity, high-rank expressivity, and surjective short-axis channel coverage under bit-exact PEFT budgets. Augmented with porous-media obstacle solidification, Coulomb degree repulsion, vein sealing, perimeter depinning, and fused Triton BSR-16/BSR-8 kernels, percolation adapters eliminate hub collapse, enable in-place 4-bit NF4 merging (34.48% hybrid / 32.81% sparse-only vs. LoRA 0.00%), and outperform LoRA and RoSA on accuracy and WikiText-2 perplexity across 4-stage, 5-octave, 8-stage lifelong, and cross-architecture 7B benchmarks — with transparent trade-offs on Mistral-7B MMLU (−2.50 pp at 8×8, −2.17 pp at 16×16 vs. LoRA), r=32 BWT, and 4%–43% end-to-end 7B wall-clock overhead. Promising future directions include 2D tile-aligned low-bit quantization, scaling beyond 70B parameters, and multimodal continual adaptation.

---

## References

1. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations (ICLR)*, 2022.
2. Dan Biderman, Jacob Portes, José Javier González Ortiz, Mansheej Paul, Philip Greengard, Connor Jennings, Daniel King, Sam Havens, Vitaliy Chiley, Jonathan Frankle, Cody Blakeney, and John P. Cunningham. LoRA learns less and forgets less. *Transactions on Machine Learning Research (TMLR)*, 2024.
3. Yi-Lin Sung, Varun Nair, and Colin A. Raffel. Training neural networks with fixed sparse masks. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 34, pages 24193–24205, 2021.
4. David Wilkinson and Jorge F. Willemsen. Invasion percolation: A new form of percolation theory. *Journal of Physics A: Mathematical and General*, 16(14):3365–3376, 1983. DOI: 10.1088/0305-4470/16/14/028.
5. Per Bak, Chao Tang, and Kurt Wiesenfeld. Self-organized criticality: An explanation of the 1/f noise. *Physical Review Letters*, 59(4):381–384, 1987. DOI: 10.1103/PhysRevLett.59.381.
6. Öncü Kayalar and Ayşe Erzan. Dynamics of pinned interfaces with inertia. *Physical Review E*, 60(6):7600–7603, 1999. DOI: 10.1103/PhysRevE.60.7600.
7. Philippe Tillet, H. T. Kung, and David Cox. Triton: An intermediate language and compiler for tiled neural network computations. In *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL)*, pages 10–19, 2019. DOI: 10.1145/3315508.3329973.
8. An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*, 2024.
9. Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mistral 7B. *arXiv preprint arXiv:2310.06825*, 2023.
10. Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations (ICLR)*, 2021.
11. Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Łukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.
12. Demi Guo, Alexander M. Rush, and Yoon Kim. Parameter-efficient transfer learning with Diff Pruning. In *Annual Meeting of the Association for Computational Linguistics (ACL)*, pages 4884–4896, 2021.
13. Runxin Xu, Fuli Luo, Zhiyuan Zhang, Chuanqi Tan, Baobao Chang, Songfang Huang, and Fei Huang. Raise a child in large language model: Towards effective and generalizable fine-tuning. In *Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 9514–9528, 2021.
14. Alan Ansell, Edoardo Maria Ponti, Anna Korhonen, and Ivan Vulić. Composable sparse fine-tuning for cross-lingual transfer. In *Annual Meeting of the Association for Computational Linguistics (ACL)*, pages 1778–1796, 2022.
15. Utku Evci, Trevor Gale, Jacob Menick, Pablo Samuel Castro, and Erich Elsen. Rigging the lottery: Making all tickets winners. In *Proceedings of the International Conference on Machine Learning (ICML)*, pages 2943–2952, 2020.
16. Alan Ansell, Ivan Vulić, Hannah Sterz, Anna Korhonen, and Edoardo Maria Ponti. Scaling sparse fine-tuning to large language models. *arXiv preprint arXiv:2401.16405*, 2024.
17. Haoze He, Juncheng B. Li, Xuan Jiang, and Heather Miller. SMT: Fine-tuning large language models with sparse matrices. In *International Conference on Learning Representations (ICLR)*, 2025.
18. Xinyu Yang, Jixuan Leng, Geyang Guo, Jiawei Zhao, Ryumei Nakada, Linjun Zhang, Huaxiu Yao, and Beidi Chen. S²FT: Efficient, scalable and generalizable LLM fine-tuning by structured sparsity. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 37, pages 59912–59947, 2024.
19. Mahdi Nikdan, Soroush Tabesh, Elvir Crnčević, and Dan Alistarh. RoSA: Accurate parameter-efficient fine-tuning via robust adaptation. In *Proceedings of the International Conference on Machine Learning (ICML)*, volume 235, pages 38187–38206, 2024.
20. Hidenori Tanaka, Daniel Kunin, Daniel L. K. Yamins, and Surya Ganguli. Pruning neural networks without any data by iteratively conserving synaptic flow. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 33, pages 6377–6389, 2020.
21. Ameya Prabhu, Girish Varma, and Anoop Namboodiri. Deep Expander Networks: Efficient deep networks from graph theory. In *Proceedings of the European Conference on Computer Vision (ECCV)*, pages 20–36, 2018.
22. James Kirkpatrick, Răzvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins, Andrei A. Rusu, Kieran Milan, John Quan, Tiago Ramalho, Agnieszka Grabska-Barwińska, Demis Hassabis, Claudia Clopath, Dharshan Kumaran, and Raia Hadsell. Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences (PNAS)*, 114(13):3521–3526, 2017. DOI: 10.1073/pnas.1611835114.
23. Jessy Lin, Luke Zettlemoyer, Gargi Ghosh, Wen-Tau Yih, Aram Markosyan, Vincent-Pierre Berges, and Barlas Oğuz. Continual learning via Sparse Memory Finetuning. *arXiv preprint arXiv:2510.15103*, 2025.
24. Miroslav Fiedler. Algebraic connectivity of graphs. *Czechoslovak Mathematical Journal*, 23(2):298–305, 1973.
25. Olivier Roy and Martin Vetterli. The effective rank: A measure of effective dimensionality. In *Proceedings of the 15th European Signal Processing Conference (EUSIPCO)*, pages 606–610, 2007.
26. Emanuel Todorov, Tom Erez, and Yuval Tassa. MuJoCo: A physics engine for model-based control. In *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pages 5026–5033, 2012.
27. Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16×16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations (ICLR)*, 2021.
28. Patrick Helber, Benjamin Bischke, Andreas Dengel, and Damian Borth. EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 12(7):2217–2226, 2019. DOI: 10.1109/JSTARS.2019.2918242.
29. Mircea Cimpoi, Subhransu Maji, Iasonas Kokkinos, Sammy Mohamed, and Andrea Vedaldi. Describing textures in the wild. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 3606–3613, 2014. DOI: 10.1109/CVPR.2014.461.
30. Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. In *International Conference on Learning Representations (ICLR)*, 2017.
31. Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR)*, 2019.
32. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. QLoRA: Efficient finetuning of quantized LLMs. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 36, pages 10088–10115, 2023.

---

## Appendix: Supplementary Diagnostic Figures (Not Included in Main PDF)

The repository retains three additional diagnostic figures supporting the ablations reported in Sections 4.1–4.2:

- **Figure S1 (Ordered vs. Permuted Paired Delta, H3):** ![Ordered minus permuted delta](../docs/figures/fig4_ordered_vs_permuted_h3.png)
- **Figure S2 (Plasticity vs. Retention Pareto on Symbolic & Walker2d):** ![Plasticity vs retention Pareto](../docs/figures/fig6_forgetting_and_retention.png)
- **Figure S3 (1×1 Element-Sparse vs. 16×16 Block-Sparse at Exact r=8):** ![Element vs block granularity](../docs/figures/fig7_granularity_comparison.png)
