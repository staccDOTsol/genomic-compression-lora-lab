# Changelog

## 2026-12-30T02:46Z
- Fix `REAL_LORA_BACKWARDS_PHASE2.md:54` rounding bound (`|inter_cos| <= 0.0020` -> `<= 0.0021` for `self_attn.k_proj` `inter_parent_cos_mean = +0.002037`) and link Phase 2 artifacts from `README.md`.
- Changed files: `REAL_LORA_BACKWARDS_PHASE2.md`, `README.md`, `CHANGELOG.md`, `SHA256SUMS.txt` (all other files untouched).
- Verification: hygiene clean (zero em/en-dashes, zero forbidden strings); `SHA256SUMS.txt` recomputed (`31/31 OK`).

## 2026-12-30T02:38Z
- Add `lora_backwards.py` and `qwen4_diploid_crossover.py` so every component of `genomic-compression-lora-lab` is reproducible from source scripts.
- Changed files: `lora_backwards.py` (added), `qwen4_diploid_crossover.py` (added), `README.md`, `CHANGELOG.md`, `SHA256SUMS.txt` (all previously audited files untouched).
- Verification: hygiene clean (zero em/en-dashes, zero forbidden strings); `SHA256SUMS.txt` recomputed (`28/28 OK`).

## 2026-12-30T02:37Z
- Add `genome_plant.py` (Parts 1+2 OpenWorm *C. elegans* `M=428` compact genome generator and graph-match script) for full end-to-end reproducibility.
- Changed files: `genome_plant.py` (added), `README.md`, `CHANGELOG.md`, `SHA256SUMS.txt` (all previously audited files untouched).
- Verification: hygiene clean (zero em/en-dashes, zero forbidden strings); `SHA256SUMS.txt` recomputed (`26/26 OK`).

## 2026-12-30T02:35Z
- Initial public release of `genomic-compression-lora-lab` combining:
  - OpenWorm *C. elegans* (`M=428`, `E_chem=4,601`, `E_gap=1,257`) compact developmental genome (`genome_dna.bin` `4,762 B` raw / `2,659 B` zlib, `307.74x` vs dense `float32`), diploid parent pair (`9,524 B`), graph-match benchmarks, and `rank x noise` sweep.
  - Embodied 2D chemotaxis lifespan ablation (`lifespan_ablation.py`), paired rank-1 genetic-LoRA crossover + SHA-256 content-addressed birth, BFS/DFS plasticity rule search (`plasticity_search.py`), surprise-gated meta-plasticity (`metaplasticity_test.py`), and real `M=428` *C. elegans* negative control (`celegans_real_428_benchmark.py`).
  - Real LoRAs backwards compression benchmark (`REAL_LORA_BACKWARDS_RESULTS.md`, `real_lora_backwards_results.json`, `qwen4_diploid_crossover_results.json`).
- Verification: all core artifacts independently verified and SHA-256 checksummed in `SHA256SUMS.txt`.

## 2026-12-30T02:45:00Z - Phase 2 Real LoRAs Backwards (sharing-vs-quantization ablation, k_cross scaling, 168L diploid crossover)

- Added `REAL_LORA_BACKWARDS_PHASE2.md`, `lora_backwards_phase2_results.json`, and `lora_backwards_phase2.py`.
- Proves cross-layer `shared_dna` gain over equal-byte per-layer truncated SVD is identical in pure `f16` (zero `int8`) and `int8` (`3.02x`/`3.01x` at `k=2`, `2.02x`/`2.02x` at `k=4`, `1.44x`/`1.44x` at `k=8`, `1.19x`/`1.18x` at `k=12`, `1.06x`/`1.06x` at `k=16` on `nemotron35_lightning` `shared_experts.down_proj`).
- Maps exact phase transition `k_cross` on `Qwen2.5-0.5B` (`q/o_proj`: wins `k<=12`, loses `k>=16`; `k/v_proj`: wins `k<=8`, loses `k>=12`).
- Runs full 168-layer diploid crossover between independent Apache-2.0 `Qwen2.5-0.5B` parents (`human-choice` x `banking77`: `|inter_cos| <= 0.002037`, convex blend `0.7858-0.8740`, channel crossover `0.4847-0.6360`).
- Verification: double-`PASS` (`@verifier` `#6057`, `@trust-auditor` `#6058`); `SHA256SUMS.txt` updated and checked.
