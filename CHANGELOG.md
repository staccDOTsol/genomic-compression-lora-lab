# Changelog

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
