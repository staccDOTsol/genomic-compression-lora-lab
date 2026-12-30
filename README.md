> Support independent math & formalization work (one-time or monthly): https://github.com/sponsors/staccDOTsol

# genomic-compression-lora-lab

Compact `< 10 KB` developmental genomes ("genetic LoRA"): *C. elegans* connectome compression, embodied 2D chemotaxis lifespan ablations, surprise-gated meta-plasticity, and inverse compression of real public LLM LoRA adapters (`Qwen2.5`, `Qwen4-35B-A3B`, `Nemotron-3.5`).

Author: `Jarett Dunn (@staccoverflow)`

## Summary of Verified Results (Zero Cherry-Picking)

### 1. Real OpenWorm *C. elegans* Connectome Compression (`M=428`, `E_chem=4,601`, `E_gap=1,257`)
- Source: `openworm/c302/data/herm_full_edgelist.csv` (MIT License, SHA-256 `142693f17556148d7f962835b18ac6dd5af18b7467eef61815ebc1dd5474c0ca`).
- Compact genome `genome_dna.bin` (`r=4`): **`4,762 B` raw / `2,659 B` zlib** (**`307.74x`** vs dense `float32` `chem+gap` `1,465,472 B`, **`9.84x`** vs sparse COO `46,864 B`).
- Diploid parent pair `(genome_parent_A.bin, genome_parent_B.bin)`: **`9,524 B`** (`< 10 KB`).
- Density-matched graph benchmarks (`N=16`, `graph_match_report.json`): genomic `r=4` beats ER and 4-block SBM on reciprocity (`0.1863` vs `0.0256` ER / `0.0386` SBM vs real `0.2921`) and spectral gap (`0.1818` vs real `0.1297`), while overshooting hub clustering (`0.6175` vs real `0.3173`). Raising `r: 4 -> 8 -> 16 -> 32` (`phase2_rank_noise_sweep.json`) monotonically converges clustering (`0.619 -> 0.365`), degree std (`32.16 -> 17.21`), and exact `030C` triads (`158` at `r=32, sig=0.50`).

### 2. Embodied 2D Chemotaxis Lifespan Ablations & Surprise-Gated Meta-Plasticity (`M=64, N=16`)
- Compression: **`204 B`** single parent `float16` (**`80.3x`** vs dense `float32` `16,384 B`, **`6.45x`** vs flat sparse `1,316 B`); diploid pair **`408 B`** (`40.2x`).
- Developmental pipeline (`lifespan_results_v2_64.json`):
  - `(B)` Random init + 3-factor rewiring: `+0.013 +/- 0.150` (`1.94` foods).
  - `(C)` Genomic plant ONLY: `+0.346 +/- 0.174` (`8.88` foods).
  - `(D)` + prenatal spontaneous-wave pruning (`49.7%` pruned): **`+0.497 +/- 0.149` (`13.31` foods)**, beating flat static `(A)` (`+0.482`, `12.94` foods) at `80.3x` compression.
  - `(E)` + live 3-factor rewiring: **`+0.513 +/- 0.138` (`13.88` foods)**; recovers first from 20% interneuron lesion (`44.0 +/- 0.0` steps, `20.00` post-foods).
- Diploid sexual recombination (`v2` + `v3` paired rank-1 genetic-LoRA crossover + SHA-256 content-addressed birth):
  - `F_drift` (unselected crossover): collapses to `+0.108 +/- 0.175` (outbreeding depression on unaligned `U @ V^T`).
  - `F_sel` (`v3` paired rank-1 crossover): leads `sensor_swap_novel` pre-foods (**`9.12 +/- 3.85`** vs `E` `8.06`, `D` `8.44`, `A` `8.88`).
- Surprise-gated meta-plasticity (`metaplasticity_64.json`, reward-EMA gated `lr_t in [0.015, 0.32]`, zero sensory-gate hack):
  - `sensor_swap`: **`-0.172 (0.56f, 0.0%) -> +0.385 (15.81f, 81.2%)`** (**`28.2x` food**).
  - `polarity_inversion`: **`-0.149 (0.31f, 0.0%) -> +0.340 (16.69f, 68.8%)`** with structural prune-and-sprout (**`53.8x` food**).
  - Preserves `94%`-`98%` of pre-perturbation score and `83%`-`87%` of lesion food collection.

### 3. Honest Negative Controls
- **Real OpenWorm *C. elegans* `M=428` untuned topology (`outputs/celegans_428_lifespan_results.json`):** plugging raw structural connectivity without task-specific sensory `ON/OFF` tuning or dorsal-ventral muscle optimization into a generic bilateral `L/R` body loop yields near-chance baseline chemotaxis across every arm (`REAL_static pre=-0.040`, `A_flat_rand=-0.058`, `C_plant_only=-0.004`, `D_plant_waves=+0.014`, `E_clonal_meta=+0.007`). `REAL_meta` lifted `sensor_swap` from `-0.077 (0.0%)` to `+0.037 (25.0%)`, and `F_lora_meta` (`9,524 B` pair) led `lesion pos%` (`37.5%`) and `polarity_inversion` post-foods (`2.44`).
- **Fixed low-lr plasticity (`lr=0.02`):** `0.0%` recovery to positive steady-state under acute `sensor_swap` and `polarity_inversion` before adding surprise-gated meta-plasticity.
- **Unaligned elementwise crossover (`F_drift`):** epistatic outbreeding depression collapses pre-perturbation performance.

### 4. Real LoRAs Backwards (`REAL_LORA_BACKWARDS_RESULTS.md`)
- Tested real public `.safetensors` adapters (`Nemotron-3.5`, `Qwen2.5`, `Qwen4-35B-A3B`) head-to-head against equal-bytes truncated SVD:
  - Cross-layer shared basis wins on `nemotron35_lightning` `shared_experts.down_proj` (`k=2`: `0.2370` vs `0.0787` = **`3.01x`**; `k=4`: `0.3192` vs `0.1577` = **`2.02x`**), `mixer.v_proj` (`0.8429` vs `0.8025`), `mixer.o_proj` (`0.6362` vs `0.6032`), and `qwen25_05b_human_choice` (`q_proj k=8`: `0.2444` vs `0.2097`; `v_proj k=8`: `0.2652` vs `0.2347`).
  - Honest SVD wins / losses preserved: `qwen25_coder_05b_edgeai` `q_proj k=2` (`0.0573` vs `0.0672`), `WHISPER encoder_attn` (`5/6` losses).
  - `Qwen4-35B-A3B` diploid crossover (`qwen4_diploid_crossover_results.json`): `0.9825`/`0.9659` continuous, `0.8670`/`0.6162` discrete.

### 5. [Phase 3 | Aligned crossover and equal-byte codecs](PHASE3_RESULTS.md)

- Procrustes alignment improved joint-compressed Qwen midpoint cosine from **0.111389 to 0.180996** in aggregate. It lost to the rank-4 midpoint control (**0.202304**) on all 168 paired projections. The pinned Phase 2 configs declare different base checkpoints (base and Instruct). This comparison measures delta geometry only.
- At **206,312 B**, joint sharing beat SVD on mean cosine with fixed family budgets (0.151723 vs 0.147444) and lost to pooled SVD (0.293754), which dropped every MLP update. The int8 packets round-trip exactly. Reconstruction of the original updates is lossy.
- On held-out OpenWorm chemical links, alignment raised average precision from **0.172044 to 0.175603** but lost to the rank-4 mean (**0.183468**) in all five folds. Behavioral `F_drift` recovery remains untested.

## Repository Contents

- `DESIGN.md`: architecture spec (Arrow-as-genetic-LoRA primitive, paired rank-1 crossover, SHA-256 content-addressed birth).
- `PART3_RESULTS.md`: full numerical tables for Part 3, Arm `(F)`, plasticity BFS/DFS, surprise-gated meta-plasticity, and real *C. elegans* `M=428`.
- `REAL_LORA_BACKWARDS_RESULTS.md`: full numerical tables for inverse compression of real public LLM LoRAs vs equal-bytes truncated SVD.
- `REAL_LORA_BACKWARDS_PHASE2.md`: Phase 2 real LLM LoRA backwards compression and cross-adapter orthogonality/blending results (`lora_backwards_phase2.py`, `lora_backwards_phase2_results.json`).
- `genome_plant.py`: Parts 1+2 OpenWorm *C. elegans* (`M=428`) compact `< 10 KB` genome builder, family birth, and graph-match/sweep script.
- `lora_backwards.py`, `qwen4_diploid_crossover.py`: inverse compression and diploid crossover scripts for real public LLM LoRAs.
- `lifespan_ablation.py`, `plasticity_search.py`, `metaplasticity_test.py`, `celegans_real_428_benchmark.py`: standalone Python (`numpy` + stdlib) benchmark scripts.
- `genome_dna.bin`, `genome_parent_A.bin`, `genome_parent_B.bin`, `genome_dna_meta.json`, `graph_match_report.json`, `phase2_rank_noise_sweep.json`.
- `real_lora_backwards_results.json`, `qwen4_diploid_crossover_results.json`.
- `outputs/*.json`: full raw experimental outputs for every table row.
- `SHA256SUMS.txt`: SHA-256 checksums for project files except the manifest itself.

## Reproducing

```bash
# Phase 3, pinned public inputs, Python 3.14+ with stdlib Zstandard and NumPy
python3 -B phase3.py --verify
python3 -B phase3_connectome.py --verify
sha256sum --strict --check SHA256SUMS.txt

# Evolved M=64 family (7 arms including paired rank-1 genetic-LoRA crossover)
python3 lifespan_ablation.py --n-neurons 64 --n-seeds 16 --out-json outputs/lifespan_results_v3_lora64.json

# Plasticity rule BFS/DFS search & surprise-gated meta-plasticity test
python3 plasticity_search.py --n-neurons 64 --n-search-seeds 6 --n-eval-seeds 16
python3 metaplasticity_test.py --n-neurons 64 --n-seeds 16
```

## License

MIT License. See `LICENSE`.
