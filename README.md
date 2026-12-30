# Fractal-PEFT

**Growing discrete, spanning networks inside frozen neural weights so models can keep learning from reality without erasing what they already know.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25803556.svg)](https://doi.org/10.5281/zenodo.25803556)

[Visual Paper Guide](docs/visual_paper_guide.md) · [Paper PDF](paper/main.pdf) · [Manuscript (Markdown)](paper/MANUSCRIPT.md) · [Full Results Ledger](RESULTS.md) · [Quickstart](#3-line-huggingface-quickstart)

---

## The Problem: Learning New Reality Without Losing the Old One

Real-world systems never sit still. A robot walks onto slicker ground with a heavier leg. A language model encounters a new database schema, clinical format, or reasoning rule. Teaching a frozen model to adapt under a tight memory budget turns into a geometric choice about where a tiny number of editable floats (K = r · (d_out + d_in)) should live inside a much larger weight matrix W_0.

Think of that budget through a **boundary-versus-bulk** (holographic) lens. Standard **LoRA** writes its r · (d_out + d_in) numbers along two thin outer boundary strips (B and A) and multiplies them across the entire matrix interior. That boundary compression forces a low-rank ceiling while gently shifting every single pretrained weight in the bulk. Greedy sparse methods (**FISH Mask**, **RoSA**) drop edits inside the interior wherever single-batch gradients look loudest, piling onto a handful of shared hub rows and columns while starving quieter channels.

**Fractal-PEFT** keeps the exact same boundary-sized float budget K = r · (d_out + d_in) and places it directly inside the bulk as a connected, discrete sparse network grown by local invasion-percolation rules. On a 7B model at r = 8, 99.69% of pretrained weights stay completely untouched, every bottleneck channel receives at least one active wire, and new tasks snake around protected regions instead of colliding on shared hubs.

![Side-by-side matrix animation comparing LoRA, RoSA/FISH, and Fractal-PEFT](docs/animations/anim1_lora_vs_rosa_vs_fractal_matrix.gif)

---

## Minimal Building Blocks, Emergent Geometry

Complex structure does not require complicated rules. Inspired by pinned interfaces moving with inertia (**Öncü Kayalar** and **Ayşe Erzan**, *Physical Review E* **60**, 7600–7603, 1999), our kernel runs one tiny local rule on a discrete 2D lattice: step into the highest-permeability neighbor along the cluster perimeter, with a single directional multiplier (inertia f ≥ 1) pushing straighter down the grid and an optional Coulomb term (γ = 1.8) spreading load away from crowded rows and columns.

Changing that single number f reshapes the emergent geometry continuously—from porous sponges (unconstrained breakthrough fractal dimension D_f^int ≈ 1.73 at f = 1.0) through branched trees (1.58 at f = 4.2) down to narrow parallel filaments (1.08 at f = 18.0)—all locked to the exact same integer budget K. Smooth image tasks (EuroSAT) favor spongier low-inertia clusters (f* = 2.2), continuous locomotion (Walker2d r = 4) and textures (DTD) sit in the branched middle (f* = 4.2), and discrete modular symbol routing climbs toward multi-filament threads (f* = 18.0). Mid-training perimeter depinning locks the gold spanning backbone, trims the weakest 15% dead-end branches, and pulls in fresh perimeter neighbors without changing K or discarding surviving optimizer state.

![Inertial invasion percolation and perimeter depinning animation](docs/animations/anim2_invasion_percolation_physics.gif)

One physical distinction keeps the picture honest. The 2D percolation lattice only decides which entries of the sparse mask M are turned on offline (and once at midpoint depinning). Once training or inference runs, signals never walk through a 2D maze: a linear layer is a bipartite switchboard linking input features directly to output features in a single hop.

```mermaid
flowchart LR
    subgraph Offline["Discrete Mask Growth (Offline 2D Lattice)"]
        A["Scores + Prior Rocks"] --> B["Inertial Percolation (f, gamma)"]
        B --> C["Exact-K Mask M (d_i >= 1 on Every Bottleneck Row)"]
    end
    subgraph Online["Actual Forward Pass (One-Hop Switchboard)"]
        X["Input x"] --> W["Frozen W0 + Sparse M * U"]
        C -. "Selects active weights" .-> W
        W --> Y["Output y in One Hop"]
    end
```

That discrete short-axis spanning property matters most when gradient scores are heavily skewed. On a real rank-one empirical Fisher landscape, greedy Top-K leaves over half of output rows idle in our 48×48 r = 2 demonstration (and achieves 0% 2D spanning on core tasks), whereas surjective Fisher-IP bridges every bottleneck row. Sorting rows and columns dynamically by gradient covariance actually hurts discrete routing (−11.52 pp on Symbolic, p = 0.0014; Qwen2.5-1.5B decimal math retention drops from 81.1% to 21.1%) because placing loud neurons next to each other packs active mass into one corner hub.

![Rank-one Fisher hub trap vs surjective Fisher-IP and gradient-sorted corner trap](docs/animations/anim6_fisher_hub_trap_vs_surjective_ip.gif)

---

## Continual Memory as Porous Rock

Forgetting happens when a new task edits the same coordinates that hold earlier knowledge. In Fractal-PEFT, the matrix itself keeps a lightweight geological memory via PorousObstacleRegistry:

- **Stage 0 (Anchor Rocks):** A 32-sequence general-purpose Universal Prior Anchor Pack marks core language, math, code, and tool-use coordinates as low-permeability rock.
- **Global Solidification (Eq. 3):** Each finished task raises rock hardness across the matrix, deflecting the next task's percolation cluster into open pores (0.00 pp MMLU loss after 4 zero-replay merges on Qwen2.5-7B; +17.97 pp over LoRA across 8 stages).
- **Invaded-Channel Vein Sealing (Eq. 4):** Only tiles actually used inside the post-depinning mask precipitate into hard-zero veins, guaranteeing exact 0.00% cross-stage tile overlap across 8 sequential merges (cumulative footprint: just 2.47% of adapted 7B weights).

Every stage merges straight back into W_0 (W ← W + ΔW), leaving one clean single checkpoint with zero multi-adapter routing overhead at inference time.

![4-stage zero-replay continual merging animation](docs/animations/anim3_continual_porous_merging.gif)

![8-stage lifelong continual merging and vein sealing animation](docs/animations/anim7_lifelong_8stage_vein_sealing.gif)

---

## Discrete Tiles, Phase Transitions, and 4-Bit Barriers

Moving from clean math onto real GPUs introduces two discrete thresholds.

The first is hardware tile size. Modern Tensor Cores multiply square B×B blocks rather than isolated floats. On a wide rectangular 7B layer, big 16×16 tiles exhaust the float budget K = r(d_out + d_in) before covering the long axis whenever B exceeds B_crit = r · (1 + min/max). On Qwen2.5-7B at r = 8, B_crit = 9.14 on GQA k,v projections and 9.51 on SwiGLU MLPs, so 16×16 leaves 40%–43% of long-axis channels unreachable. Dropping tile size to super-critical **8×8 (BSR-8)** gives 4× more tiles at the exact same float budget K, spans 100% end-to-end, and packs pairs of 8×8 tiles into native 16×16 Tensor-Core instructions.

The second is quantization granularity. Merging directly back into 4-bit NormalFloat (NF4) weights creates flat rounding steps around every stored value. Dense LoRA spreads tiny nudges across 100% of weights; nearly all of them stay inside the rounding deadzone and snap right back to zero change (0.00% accuracy after 4 in-place 4-bit merges on Qwen2.5-1.5B). Concentrating the same budget K onto sparse 16×16 entries lifts updates cleanly across the midpoint threshold, locking into new 4-bit nibbles (34.48% hybrid, 32.81% sparse-only; 71.7%–80.8% Stage-1 SQL kept).

![BSR-8 super-critical sizing and 4-bit NF4 deadzone depinning animation](docs/animations/anim4_bsr8_and_qfractal_4bit.gif)

---

## What 2,458 Single-GPU Runs Show

Every comparison below holds the trainable float count K strictly identical to LoRA(r), tunes learning rates on validation splits, and reports multi-seed means (full tables, p-values, and JSONL logs live in [RESULTS.md](RESULTS.md) and the section-by-section [Visual Paper Guide](docs/visual_paper_guide.md)).

| Question Tested | Core Result (Matched Budget K) |
| :--- | :--- |
| Full-rank escape (H1) | Effective rank hits 17×–51× LoRA's ceiling; Symbolic routing jumps from 12.25% (LoRA) to 51.37% (Fractal-IP, p = 0.0023) and 54.32% with repulsion + depinning. Random-Sparse edges out Fractal-IP on single-task Symbolic (52.81%) via uniform degree expansion. |
| Domain-tuned shape (H2) | Optimal inertia shifts from low (EuroSAT f* = 2.2) to middle (Walker2d r = 4 & DTD f* = 4.2) to high (Symbolic f* = 18.0). |
| Axis ordering (H3) | Static W_0 Fiedler sorting matches random shuffling on 58/60 tests (falsified). Dynamic gradient-covariance sorting helps smooth vision slightly (EuroSAT +0.42 pp, DTD Fisher-IP +0.95 pp) while trapping discrete Symbolic routing in a corner hub (−11.52 pp, p = 0.0014). |
| Connected Fisher (H4) | Fixed f = 4.2 Fisher-IP beats disconnected Fisher-TopK on 9/14 core regimes (1 tie, 0 test tuning; 12/14 oracle best-f) and at 0.18% sparsity on Qwen2.5-1.5B (49.31% vs. 42.36%, p = 0.0345). |
| 1.5B continual & 4-bit NF4 | 4-stage bf16: Hybrid-LoRA-CFisher hits 61.46% (+14.17 pp vs. LoRA, +27.40 pp vs. RoSA); Depin-CFisher-IP holds −0.97 pp BWT (11× less forgetting than LoRA). In-place 4-bit NF4: 34.48% hybrid / 32.81% sparse vs. LoRA 0.00%. |
| Qwen2.5-7B 4-stage (K = 20.19M) | Depin-CFisher-IP (BSR-8, ASLR) reaches 73.23% (+3.96 pp vs. val-NLL LoRA, p = 0.0323; +11.15 pp vs. matched RoSA, p = 0.0363), −0.14 pp BWT, 65.50% MMLU (0.00 pp loss), 78.00% GSM8K, and 10.60 WikiPPL (LoRA 11.08, RoSA 16.57). |
| 5-octave scaling (r = 2..32) | Significantly lower WikiText-2 PPL at every octave (p ≤ 0.0135; flat +0.07 to +0.28 drift across 16× budget), surviving Holm–Bonferroni correction (max adj. p = 0.0245). Half-budget r = 4 (71.15%) exceeds double-budget r = 8 LoRA (69.27%, p = 0.30 n.s.). |
| 8-stage lifelong (Qwen2.5-7B) | Global hits 55.94% (+17.97 pp vs. LoRA, p = 0.0021; +19.95 pp vs. RoSA) and 65.00% MMLU. Vein reaches 54.27% with exact 0.00% cross-stage tile overlap (2.47% total footprint). |
| Mistral-7B-v0.3 (7.25B) | Both 8×8 (56.04%, +6.98 pp vs. LoRA p = 0.0165) and 16×16 (55.10%, +6.04 pp p = 0.0038) crush RoSA (9.38%, PPL 808.55) and beat LoRA on SQL and WikiPPL (11.86 vs. 12.08). LoRA keeps a 2.2–2.5 pp MMLU edge and tied BWT (−1.11 vs. −1.25 pp). |
| Speed & memory (honest split) | Isolated Triton single-layer kernels run 21%–32% faster (BSR-16) and 19%–26% faster (BSR-8) with 40%–43% less workspace VRAM. End-to-end 7B continual trajectories run 4%–43% slower wall-clock than LoRA due to frozen GEMMs, attention, two-pass Fisher sweeps, and depinning. |

![Qwen2.5-7B 4-stage continual merging and public retention](docs/figures/fig11_qwen7b_public_continual.png)

![5-octave Qwen2.5-7B scaling and joint coverage-ASLR shift](docs/figures/fig12_5octave_7b_scaling.png)

---

## 3-Line HuggingFace Quickstart

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from fractal_peft.hf import FractalPeftConfig, get_fractal_peft_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B", torch_dtype="bfloat16", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")

# Super-critical 8x8 BSR-8 Tensor-Core percolation + 32-sample Prior Anchor Pack (exact LoRA r=8 budget K)
cfg = FractalPeftConfig(r=8, variant="depin_cfisher_ip", granularity="block8")
peft_model = get_fractal_peft_model(model, cfg, tokenizer=tokenizer, task_batches=calib_batches)
# ... standard HuggingFace / TRL training loop ...
peft_model.save_pretrained("checkpoints/my-fractal-adapter")   # compact .safetensors
merged_model = peft_model.merge_and_unload()                   # zero-overhead standard HF model for vLLM / GGUF
```

---

## Repository Structure

```text
fractal-peft/
├── README.md                       # Visual story, quickstart, and headline scoreboard
├── LICENSE                         # Academic & Non-Commercial Research License (patent rights reserved)
├── RESULTS.md                      # Complete 2,458-run empirical tables & statistical tests
├── DESIGN.md                       # Core experimental design & hypotheses H1-H4
├── DESIGN_PHASE3_INDUSTRY.md       # Triton BSR-16/8, QFractal 4-bit & Continual H9 design
├── docs/
│   ├── visual_paper_guide.md       # Complete section-by-section plain-English visual guide
│   ├── animations/                 # 7 Numba/registry-generated physics GIFs (anim1..anim7)
│   └── figures/                    # 12 publication figures + 3 supplementary diagnostics
├── paper/
│   ├── main.pdf                    # Compiled 22-page preprint
│   ├── MANUSCRIPT.md               # Self-contained Markdown manuscript
│   ├── main.tex                    # LaTeX source
│   └── references.bib              # 32 verified references
├── src/fractal_peft/
│   ├── kernels/triton_bsr16.py     # Fused Triton 3.9 16x16 & 2-tile-packed 8x8 BSR kernels
│   ├── quant/qfractal.py           # 4-bit NF4 frozen linear + hook-streamed tile-Fisher
│   ├── hf/{config,model,anchors}.py # 3-line HF API, .safetensors & 32-sample Anchor Pack
│   ├── continual.py                # Cumulative PorousObstacleRegistry (Global & Vein modes)
│   ├── ip_kernels.py               # Standalone Numba inertial IP + exact-K masks
│   ├── ordering.py                 # Static W0 & dynamic gradient-covariance Fiedler ordering
│   ├── fisher.py                   # Empirical Fisher & contrastive porous-media calibration
│   ├── adapters.py                 # LoRALinear, SparseMaskLinear & HybridLoRASparseLinear
│   ├── metrics.py                  # Box-count D_f, erank(dW), spanning & forgetting metrics
│   └── tasks/                      # Walker2d, EuroSAT/DTD, Symbolic, Titan-23, Continual, MMLU/GSM8K
├── scripts/
│   ├── bench_triton_speed.py       # Isolated Triton BSR vs LoRA speed & VRAM profiler
│   ├── run_*.py                    # Sequential GPU runners for all 2,458 benchmark runs
│   ├── plot_*.py                   # Generates docs/figures/ (PNG + vector PDF)
│   └── render_readme_animations.py # Renders all 7 animations in docs/animations/
└── tests/                          # 372 unit, BSR-8/16, QFractal, HF & audit tests
```

---

## Reproducing Figures, Animations, and Benchmarks

```bash
# 1. Create environment and install dependencies
make sync

# 2. Run offline unit, kernel, HuggingFace round-trip, and scientific-audit tests
make test

# 3. Run ruff linter and formatter checks
make lint

# 4. Run sequential GPU benchmark suites (logs to results/)
make suite
.venv/bin/python scripts/run_dynamic_ordering_ablation.py
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python scripts/run_llm_benchmark.py --resume
.venv/bin/python scripts/run_phase2_benchmark.py

# 5. Regenerate static figures (docs/figures/) and all 7 step-by-step animations (docs/animations/)
make plots
.venv/bin/python scripts/render_readme_animations.py
```

---

## License

All source code, Triton and Numba kernels, scripts, animations, and benchmark artifacts in this repository are released under the [Fractal-PEFT Academic & Non-Commercial Research License](LICENSE): free for academic research, peer review, teaching, and personal study, with all commercial and patent rights reserved under Dutch Priority Application No. 4003652. The companion preprint manuscript ([paper/main.pdf](paper/main.pdf)) is distributed separately under Creative Commons Attribution 4.0 International (CC BY 4.0, which grants no patent rights under Section 2(b)(2)).

---

## Reference

*Patent pending (Dutch Priority Application No. 4003652, filed 24 December 2026).*

- **Öncü Kayalar**, *"Spanning Inertial Invasion-Percolation Masks for Parameter-Efficient and Continual Neural Fine-Tuning,"* Preprint, Zenodo (2026). DOI: [10.5281/zenodo.25803556](https://doi.org/10.5281/zenodo.25803556)

```bibtex
@misc{Kayalar2026FractalPEFT,
  author    = {Kayalar, {\"O}nc{\"u}},
  title     = {Spanning Inertial Invasion-Percolation Masks for Parameter-Efficient and Continual Neural Fine-Tuning},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  version   = {v1.0},
  doi       = {10.5281/zenodo.25803556},
  url       = {https://doi.org/10.5281/zenodo.25803556},
  note      = {Preprint. Patent pending (Dutch Priority Application No. 4003652, filed 24 December 2026).}
}
```

- **Öncü Kayalar and Ayşe Erzan**, *"Dynamics of pinned interfaces with inertia,"* **Physical Review E** 60(6), 7600–7603 (1999). DOI: [10.1103/PhysRevE.60.7600](https://doi.org/10.1103/PhysRevE.60.7600)

```bibtex
@article{KayalarErzan1999,
  title     = {Dynamics of pinned interfaces with inertia},
  author    = {Kayalar, {\"O}nc{\"u} and Erzan, Ay{\c{s}}e},
  journal   = {Physical Review E},
  volume    = {60},
  issue     = {6},
  pages     = {7600--7603},
  numpages  = {4},
  year      = {1999},
  month     = {Dec},
  publisher = {American Physical Society},
  doi       = {10.1103/PhysRevE.60.7600},
  url       = {https://link.aps.org/doi/10.1103/PhysRevE.60.7600}
}
```
