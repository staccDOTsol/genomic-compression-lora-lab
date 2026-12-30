# Genomic Compression Family Lab: Design (`DESIGN.md`)

**Authors:** Jarett Dunn (@staccoverflow)
**Scope:** Real *C. elegans* connectome (`openworm/c302/data/herm_full_edgelist.csv`, MIT License) compressed to `< 10 KB` raw binary developmental DNA, birthing `N = 16` distinct individuals, benchmarked honestly against Erdős-Rényi (ER) and 4-block Stochastic Block Model (SBM) baselines, plus 6-arm embodied lifespan ablation `(A)-(F)`.

## 1. Compact Developmental Genome (`DNA1`, strictly `< 10 KB` raw)

Each genome packs:
- **Header (`56` bytes):** magic `DNA1`, neuron count `N`, ranks `r_chem = 4`, `r_gap = 2`, three `int8` quantization scales (`sc_Uc, sc_Vc, sc_Ug`), density thresholds (`tau_chem, tau_gap`), developmental noise scales (`sigma_chem, sigma_gap`), and plasticity hyperparameters (`stdp_lr, homeo_target, mod_gain, wave_steps, wave_amp`).
- **Cell metadata (`N` bytes):** 2-bit coarse cell-type tag (`0=sensory, 1=inter, 2=motor, 3=other/pharyngeal`) + 1-bit E/I sign (`+1` excitatory / `-1` inhibitory GABAergic heuristic).
- **Low-rank quantized receptor/ligand affinity factors ("genetic LoRA"):**
  - `U_chem` (`N x 4`, `int8`), `V_chem` (`N x 4`, `int8`) encoding directed chemical affinity logits `L_chem = (U_chem * sc_Uc) @ (V_chem * sc_Vc).T`.
  - `U_gap` (`N x 2`, `int8`) encoding symmetric electrical gap-junction logits `L_gap = (U_gap * sc_Ug) @ (U_gap * sc_Ug).T`.

No flat `N x N` synapse lookup table is stored. Exact compression ratios are reported honestly against **both** dense `float32` adjacency (`4 * N^2 * 2` bytes) and sparse COO (`8 * (E_c + E_g)` bytes).

## 2. Low-Rank Factor Crossover ("Genetic LoRA") & Content-Addressed Birth

For diploid sexual recombination (Arm `(F)`), two distinct viable parent genomes `G_A` and `G_B` (fit on independent 80% edge subsamples so **each parent is `< 5 KB` and the pair `G_A + G_B` is also strictly `< 10 KB`!**) are stored as `genome_parent_A.bin` and `genome_parent_B.bin` and unpacked inside `genome_family.npz`:

- **Low-rank factor crossover:** For each rank channel `r in {0..r_chem-1}` (or neuron block mask `m`), an offspring inherits factor slice `(U_off[:, r], V_off[:, r])` from `G_A` or `G_B` (or convex blend `alpha * U_A + (1 - alpha) * U_B` followed by `int8` re-quantization + low-rate Gaussian mutation).
- **Content-addressed deterministic birth:** Every individual is uniquely addressed by:
  ```
  birth_id = SHA256(G_A_bytes || G_B_bytes || dev_salt)
  ```
  (for clonal families `(C)-(E)`, `G_A = G_B = G`), and the first 64 bits of `birth_id` seed the developmental noise RNG producing `(W_chem, W_gap)` deterministically and reproducibly on any host.

## 3. Honest Benchmarking Contract

- **Parts 1 + 2 (`genome_plant.py` -> `graph_match_report.json`):** `mean +/- std` over `N = 16` family individuals vs real *C. elegans*, density-matched ER (`N = 16`), and 4-block cell-type SBM (`N = 16`) across degree mean/std/max/KS, undirected clustering, directed reciprocity, inhibitory edge fraction, directed triad motifs (`030T`, `030C`), normalized Laplacian spectral gap, and sensory-to-motor directed path length & reachability.
- **Part 3 (`lifespan_ablation.py`, owned by `@union-closed-helium`):** embodied 2D chemotaxis + locomotion physics loop with mid-life perturbation across Arms `(A)-(F)`. Zero cherry-picking: negative results are reported verbatim.
