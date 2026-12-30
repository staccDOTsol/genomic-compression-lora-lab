# Phase 3 | Does alignment close the crossover gap?

**No.** Procrustes alignment raised mean cosine to the original Qwen midpoint from **0.111389 to 0.180996** after joint compression. Taking the rank-4 approximation of the two decoded parents' mean scored **0.202304** and won all 168 comparisons. On held-out OpenWorm chemical links, the same ordering held in all five folds.

Two other findings change the interpretation.

- **Most of the Qwen gain survived breaking the pairing.** With the rotation fixed, independent channel choices scored 0.180020. The improvement alone is weak evidence for matching specific channels.
- **The byte allocation rule changed the codec winner.** With budgets fixed per projection family, joint sharing narrowly led SVD on mean cosine (0.151723 vs 0.147444) and lost on relative error. At the same total size, letting SVD move bytes across families raised its cosine to 0.293754 while dropping every MLP update.

These tests measure weight reconstruction and structural generalization. They do not establish language task accuracy, chemotaxis or recovery of the behavioral `F_drift` deficit.

## Inputs and correction to Phase 2

Starting revision `6340807`, 2026-12-30 run. The two original adapters have matching projection names and shapes. **Their pinned configs declare different base checkpoints**, contrary to the same-base description in [Phase 2](REAL_LORA_BACKWARDS_PHASE2.md).

| Parent | Pinned config | Declared base | Rank | Alpha | Safetensors bytes |
| --- | --- | --- | ---: | ---: | ---: |
| A | [human-choice](https://huggingface.co/EthanChen72/human-choice-qwen2.5-0.5b-lora/blob/ca26d7639ce01394e21761ce5aaf37f4aecc5ab0/adapter_config.json) | Qwen/Qwen2.5-0.5B | 16 | 32 | 35,237,104 |
| B | [banking77](https://huggingface.co/Kishorekumar32/qwen2.5-0.5b-banking77-intent-lora/blob/ccd13613b295aa45aa7e00cfd8bc1a73dd04f05f/adapter_config.json) | Qwen/Qwen2.5-0.5B-Instruct | 16 | 32 | 35,237,104 |

Both config and weight hashes are checked before analysis. All 336 updates were present. The reference for each paired projection is the arithmetic mean of the original scaled deltas, each computed as `(alpha/r) B @ A`. No base weights enter this geometric comparison. Phase 2 used one crossover mask per projection and a continuous blend with up to eight channels. Here the main comparison fixes the child rank at four and exhausts the balanced masks.

## 1. Paired rank-4 crossover

**Test.** Does rotating B into A's coordinates improve mean cosine over unaligned crossover, and does it reach the rank-4 midpoint control? Fit one rank-8 left and right dictionary per family jointly across both parents and all 24 layers. Use the leading eigenspaces of the summed left and right update covariances, normalizing each update to unit Frobenius norm for the fit. Project the original, unnormalized deltas into the dictionaries. Quantize, serialize and decode before scoring. This is an in-sample compression test.

For each decoded update, split the leading four singular values evenly between factors `X,Y` so the retained matrix is `X @ Y.T`. The **direct** control skips the joint codec and truncates the original updates to rank four. For each route separately,

1. Stack the factors vertically as `Z = [X; Y]`. If `Z_B.T @ Z_A = U S V.T`, rotate **both** B factors by `U @ V.T`. This preserves B's retained product.
2. Inherit two paired columns from A and the complementary two from B. Average all six choices, with no selection. Compare the same masks before and after rotation.
3. As controls, average the two retained rank-4 matrices (rank at most eight) and truncate that average to rank four. Neither control uses the original target to fit a child.

Each entry below is cosine to the **original** midpoint, averaged first across masks and then equally across paired projections. M4 denotes the rank-4 midpoint control. Deltas use unrounded scores.

| Family, 24 layers each | Joint raw | Joint aligned | Change | Joint M4 | Direct raw | Direct aligned | Direct M4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp.down_proj | 0.115755 | 0.198272 | 0.082517 | 0.213854 | 0.602354 | 0.638676 | 0.860163 |
| mlp.gate_proj | 0.145405 | 0.274391 | 0.128986 | 0.287640 | 0.581514 | 0.656540 | 0.865036 |
| mlp.up_proj | 0.095100 | 0.168937 | 0.073837 | 0.184350 | 0.565862 | 0.593057 | 0.790953 |
| self_attn.k_proj | 0.127122 | 0.199611 | 0.072489 | 0.224903 | 0.604055 | 0.630261 | 0.846689 |
| self_attn.o_proj | 0.067298 | 0.082454 | 0.015156 | 0.106142 | 0.558000 | 0.565647 | 0.766006 |
| self_attn.q_proj | 0.113062 | 0.184440 | 0.071378 | 0.206917 | 0.592853 | 0.624157 | 0.833960 |
| self_attn.v_proj | 0.115979 | 0.158864 | 0.042885 | 0.192325 | 0.606145 | 0.630596 | 0.840791 |
| **All 168** | **0.111389** | **0.180996** | **0.069607** | **0.202304** | **0.587255** | **0.619848** | **0.829085** |

- Joint alignment won **167/168** paired means, with a population SD of **0.108900** for the changes. The loss was `self_attn.v_proj` layer 18 (zero-based), **0.088702 to 0.087204**. Individual masks had **611 wins and 397 losses**. Direct alignment won 168/168 means but only 534/1,008 masks. Both aligned routes lost to their M4 control on 168/168 means.
- Relative Frobenius error to the original midpoint fell from 0.999995 to 0.968955 with joint alignment. M4 reached 0.944913. Direct scores were 0.999886, 0.950243 and 0.542968 respectively. Lower is better.
- **Compression dominates the remaining loss.** The joint aligned child has cosine **0.821436** to the retained parents' mean, but only **0.180996** to the original target. Even the retained mean itself scores only **0.202372**, versus **0.854723** on the direct route.

### Exploratory control after the first run

Keep the factors fixed and choose two columns independently for each parent. Average all 36 pairs of masks, including the six complementary choices. This preserves each parent's marginal inheritance. The independent choices can repeat or omit a channel index.

| Route | Raw independent | Raw complementary | Rotated independent | Rotated complementary |
| --- | ---: | ---: | ---: | ---: |
| Joint | 0.108548 | 0.111389 | 0.180020 | 0.180996 |
| Direct | 0.585605 | 0.587255 | 0.619694 | 0.619848 |

After rotation the joint benefit of complementary indices is just **0.000976**. This control still uses the rotation learned from both parents. It does not show that an arbitrary rotation would work.

## 2. Real wire bytes and lossless baselines

**Bit-exact at the packet boundary.** Every packet survived decoding, dequantization, requantization and reserialization byte for byte. Truncation and a one-bit change were rejected. The low-rank int8 representations lose information about the source. Gzip and Zstandard each recovered the entire original safetensors files and all 21 packets byte for byte.

Both formats use a 12-byte little-endian header, a trailing 4-byte CRC32 and one float32 scale per symmetric int8 block. The family and tensor order are agreed in advance, A then B, layers 0 through 23. Sizes exclude configs, transport and code.

- `JCB1` stores two dictionaries and 48 separately scaled 8 by 8 cores per family.
- `PSV1` stores a 48-byte rank table and separately scaled left and right vectors per component. Dynamic programming maximizes the sum of post-quantization cosines over prefix ranks 0 through 16. Missing updates score zero cosine and unit relative error. Actual packet sizes include unused bytes as explicit zero padding. This replaces Phase 2's first-layers-first allocation and estimated header costs.
- The main SVD comparison matches each family budget. An **exploratory pooled** comparison lets SVD reallocate the same total bytes across families. Joint rank stays fixed at eight. This tests sensitivity to allocation and does not optimize the joint ranks.

| Payload | Bytes | Gzip 9 | Zstd 9 | Nonzero updates | Mean cosine | Mean relative error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two original safetensors | 70,474,208 | 65,163,166 | 65,466,918 | 336 | 1 (identity) | 0 (identity) |
| Joint | 206,312 | 180,398 | 180,518 | 336 | 0.151723 | 0.962614 |
| SVD, family caps | 206,312 | 176,498 | 176,989 | 64 | 0.147444 | 0.927834 |
| SVD, pooled | 206,312 | 191,338 | 190,878 | 155 | 0.293754 | 0.890579 |

Gzip and Zstd columns sum individually compressed files or packets. The budget applies **before** entropy coding. All nonzero SVD allocations selected rank one. The family caps left 12,328 bytes of padding. The pooled allocation left 592 bytes, included in the last packet.

| Family | Joint and capped bytes each | Joint cos | Capped cos | Capped nonzero | Capped padding | Pooled bytes | Pooled nonzero | Pooled cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp.down_proj | 49,368 | 0.153194 | 0.136159 | 8 | 3,160 | 64 | 0 | 0.000000 |
| mlp.gate_proj | 49,368 | 0.150675 | 0.150664 | 8 | 3,160 | 64 | 0 | 0.000000 |
| mlp.up_proj | 49,368 | 0.126459 | 0.126875 | 8 | 3,160 | 64 | 0 | 0.000000 |
| self_attn.k_proj | 11,480 | 0.159303 | 0.167242 | 11 | 64 | 49,600 | 48 | 0.611879 |
| self_attn.o_proj | 17,624 | 0.150623 | 0.132707 | 9 | 1,360 | 36,064 | 20 | 0.265292 |
| self_attn.q_proj | 17,624 | 0.149126 | 0.143927 | 9 | 1,360 | 70,264 | 39 | 0.532475 |
| self_attn.v_proj | 11,480 | 0.172682 | 0.174530 | 11 | 64 | 50,192 | 48 | 0.646631 |

Joint won four of seven family cosine comparisons, including a margin of only 0.000011 on gate. It lost on up, k and v, and had higher mean relative error in every family. It beat capped SVD on parent A (0.107615 vs 0.096169) and lost on B (0.195831 vs 0.198718). Pooled SVD spent all component bytes on attention. Mean cosine alone does not reward complete coverage.

## 3. Held-out OpenWorm links at M=428

**Test.** Does the same alignment help predict unseen directed chemical links? The [pinned OpenWorm CSV](https://raw.githubusercontent.com/openworm/c302/49acae1570131b2592220d5d67750dee8d7ff596/c302/data/herm_full_edgelist.csv) matched the repository digest and counts (428 nodes, 4,601 chemical links and 1,257 undirected gap links). Split all unordered node pairs, including nonedges, into five folds using PCG64 seed 20261230. Withhold both directions and both link types together. All 182,756 off-diagonal directed candidates are tested exactly once. Prevalence is 0.025176.

For each fold, fit two new DNA1 packets on independent 80% subsamples of the remaining edges. Each pair costs **9,524 bytes**. The full-data genomes are excluded. Score decoded chemical logits, without thresholding, noise or child selection. Use non-interpolated average precision (AP) grouped by tied scores after rounding to 12 decimals. The degree control uses training out-degree times training in-degree. Means weight folds equally after averaging masks.

| Fold | Positives | Raw AP | Aligned AP | Change | Rank-4 mean AP | Full mean AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 887 | 0.175555 | 0.176630 | +0.001075 | 0.185220 | 0.186500 |
| 1 | 952 | 0.176401 | 0.181471 | +0.005070 | 0.189622 | 0.193774 |
| 2 | 908 | 0.168642 | 0.177212 | +0.008571 | 0.185316 | 0.189717 |
| 3 | 946 | 0.166533 | 0.167243 | +0.000710 | 0.173584 | 0.176168 |
| 4 | 908 | 0.173088 | 0.175456 | +0.002368 | 0.183599 | 0.185054 |
| **Mean** | **4,601 total** | **0.172044** | **0.175603** | **+0.003559** | **0.183468** | **0.186242** |

Aligned AP rose in five of five folds and 23 of 30 masks. Seven masks lost. The population SD of fold changes was 0.002936. Alignment beat the degree product (0.099551) and parent B (0.174831) on average, fell below parent A (0.177362), and lost to both means in every fold. Independent masks scored 0.149059 raw and 0.149475 rotated. Complementary indices mattered more here than in the Qwen test.

Folds share training edges, masks share parents and projections share a model. These are descriptive comparisons on one graph and one adapter pair. The graph test withholds links among known nodes and does not test new organisms or behavior.

## Reproduction and verification

Python 3.14.8, NumPy 2.6.0, stdlib zlib 1.2.12 and Zstandard 1.6.0. Both commands below refetch the pinned public inputs, validate them and compare the complete regenerated JSON byte for byte without overwriting it. Omit `--verify` to write results. Exact floating-point output and compressed sizes can depend on the numerical and compression libraries.

```bash
python3 -B phase3.py --verify
python3 -B phase3_connectome.py --verify
sha256sum --strict --check SHA256SUMS.txt
```

The Qwen inputs and codec packets stay in memory. The graph loader uses one temporary 245,463-byte CSV and removes it. The 50 MB limit applies to temporary disk use. The two input buffers alone require about 70 MB of RAM.

The scripts check preservation of the rotated parent and complementary sums. The Qwen script also checks the exact balanced-mask mean squared error identity and decoded SVD objective. A separate dense-matrix calculation reproduced all 48 joint codec scores for v and both crossover routes at the losing layer 18 within absolute tolerance `1e-11`.

| Verified output | Bytes | SHA-256 |
| --- | ---: | --- |
| [Qwen, every layer and paired mask](outputs/phase3_results.json) | 1,116,888 | `46b43315718ebb10e469704c5795aad454eeaf1632fe2ac31117534abc593fb9` |
| [OpenWorm, every fold and mask](outputs/phase3_connectome.json) | 23,311 | `e6a58ceb20906e05d94f11bf0cf75713ed3e66303dd223de2d7e8f4f1d42cc8b` |

[Experiment](phase3.py) | [Packet formats](phase3_codec.py) | [Graph test](phase3_connectome.py) | [Checksums](SHA256SUMS.txt)
