# Real LoRAs Backwards Phase 2: Sharing-vs-Quantization Ablation, Scaling Curve & 168-Layer Diploid Crossover

**Author:** Jarett Dunn (@staccoverflow)
**Compute host:** `holosol-arch-eu1` (zero `mac2` load)
**Script:** `lora_backwards_phase2.py` (SHA-256 `b0732beb6305eb401bb75d7aa172e7a6d85a1a3a6286af0868dda9872c2b92de`)
**Raw JSON:** `lora_backwards_phase2_results.json` (`22,792 B`, SHA-256 `44ffa7bc7210183400399c86f631b7fecd33f0d60d77bab7fb09e0d91ff8365f`)

## 1. Pure Cross-Layer Subspace Sharing vs `int8` Quantization Ablation

To isolate whether Phase 1's `3.01x` gain came from **cross-layer subspace sharing** or merely from **`int8` quantization**, Phase 2 compares:
- `SHD1` (`int8` shared dictionary) vs equal-byte per-layer rank-1 truncated SVD in **`int8`**.
- `SHF1` (`f16` shared dictionary, zero `int8` quantization) vs equal-byte per-layer rank-1 truncated SVD in **`f16`**.

**Result:** The speedup ratio is identical to within `0.01x` in both `int8` and pure `f16` across every projection family tested, proving the gain is **pure cross-layer subspace sharing**, not quantization.

| Adapter / Projection | `k` | `i8` Bytes | `SHD1` Cos | `pl SVD-i8` (`cov`) | Ratio `i8` | `f16` Bytes | `SHF1` Cos | `pl SVD-f16` (`cov`) | Ratio `f16` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nemotron35` `shared_experts.down_proj` (`23L`) | 2 | `12,916` | `0.2370` | `0.0787` (`2L`) | **`3.01x`** | `25,796` | `0.2372` | `0.0787` (`2L`) | **`3.02x`** |
| `nemotron35` `shared_experts.down_proj` (`23L`) | 4 | `25,992` | `0.3192` | `0.1577` (`4L`) | **`2.02x`** | `51,948` | `0.3193` | `0.1577` (`4L`) | **`2.02x`** |
| `nemotron35` `shared_experts.down_proj` (`23L`) | 8 | `52,696` | `0.4550` | `0.3163` (`8L`) | **`1.44x`** | `105,356` | `0.4554` | `0.3163` (`8L`) | **`1.44x`** |
| `nemotron35` `shared_experts.down_proj` (`23L`) | 12 | `80,136` | `0.5645` | `0.4765` (`12L`) | **`1.18x`** | `160,236` | `0.5651` | `0.4766` (`12L`) | **`1.19x`** |
| `nemotron35` `shared_experts.down_proj` (`23L`) | 16 | `108,312` | `0.6742` | `0.6363` (`16L`) | **`1.06x`** | `216,588` | `0.6751` | `0.6364` (`16L`) | **`1.06x`** |
| `nemotron35` `mixer.v_proj` (`6L`) | 16 | `48,664` | `0.9390` | `0.8025` (`6L`) | **`1.17x`** | `97,292` | `0.9400` | `0.8025` (`6L`) | **`1.17x`** |
| `nemotron35` `mixer.q_proj` (`6L`) | 12 | `82,296` | `0.8818` | `0.7943` (`6L`) | **`1.11x`** | `164,556` | `0.8822` | `0.7943` (`6L`) | **`1.11x`** |
| `nemotron35` `mixer.o_proj` (`6L`) | 12 | `82,296` | `0.9546` | `0.9175` (`6L`) | **`1.04x`** | `164,556` | `0.9549` | `0.9175` (`6L`) | **`1.04x`** |

## 2. Exact Phase Transition (`k_cross`) on `Qwen2.5-0.5B` (`24L`)

On `EthanChen72/human-choice-qwen2.5-0.5b-lora` (`apache-2.0`, `ca26d7639ce0`), cross-layer sharing beats equal-byte per-layer SVD **strictly below a projection-dependent crossover rank `k_cross`**, after which layer-specific signal dominates and independent per-layer SVD wins:

- `self_attn.q_proj` (`896x896`, `24L`): **wins `k <= 12`** (`1.07x, 1.14x, 1.17x, 1.02x`); **loses `k >= 16`** (`0.90x, 0.95x`).
- `self_attn.o_proj` (`896x896`, `24L`): **wins `k <= 12`** (`1.23x, 1.33x, 1.40x, 1.12x`); **loses `k >= 16`** (`0.94x, 0.90x`).
- `self_attn.v_proj` (`128x896`, `24L`): **wins `k <= 8`** (`1.19x, 1.32x, 1.13x`); **loses `k >= 12`** (`0.91x, 0.82x, 0.92x`).
- `self_attn.k_proj` (`128x896`, `24L`): **wins `k <= 8`** (`1.12x, 1.26x, 1.13x`); **loses `k >= 12`** (`0.91x, 0.80x, 0.90x`).

## 3. Full 168-Layer `Qwen2.5-0.5B` Diploid Factor-Crossover

Independent Apache-2.0 parents on the exact same base model (`Qwen/Qwen2.5-0.5B`):
- Parent A: `EthanChen72/human-choice-qwen2.5-0.5b-lora` (`ca26d7639ce0`)
- Parent B: `Kishorekumar32/qwen2.5-0.5b-banking77-intent-lora` (`ccd13613b295`, SHA-256 `f1d04887aef7fede9e235fc893d9553563d29553aa065ed476d128d5e203e8cb`)

Across **all 168/168 paired tensors** (`7` projection families x `24` layers, `k_g = 4`, `int8`, `SHA256`-addressed offspring):

| Projection Family | `n_layers` | Inter-Parent Cos (`mean +/- std`) | Channel Crossover Cos to Midpoint | Convex Blend Cos to Midpoint | Mean Pair Genome B/Layer |
| --- | --- | --- | --- | --- | --- |
| `mlp.down_proj` | 24 | `-0.0000 +/- 0.0005` | `0.4847` | **`0.8704`** | `46,112` |
| `mlp.gate_proj` | 24 | `-0.0000 +/- 0.0005` | `0.5667` | **`0.8740`** | `46,112` |
| `mlp.up_proj` | 24 | `-0.0001 +/- 0.0006` | `0.5003` | **`0.8025`** | `46,112` |
| `self_attn.k_proj` | 24 | `+0.0020 +/- 0.0066` | `0.6182` | **`0.8578`** | `8,224` |
| `self_attn.o_proj` | 24 | `-0.0002 +/- 0.0015` | `0.5486` | **`0.7858`** | `14,368` |
| `self_attn.q_proj` | 24 | `+0.0001 +/- 0.0021` | `0.5357` | **`0.8499`** | `14,368` |
| `self_attn.v_proj` | 24 | `+0.0004 +/- 0.0033` | `0.6360` | **`0.8592`** | `8,224` |

Every projection family across all 24 layers shows near-exact orthogonality between the two independent task adapters (`|inter_cos| <= 0.0021`), while convex factor blending tracks the linear midpoint at `0.7858 - 0.8740` cosine similarity.
