# Real LoRAs Backwards: Inverse Genetic Compression Results (`REAL_LORA_BACKWARDS_RESULTS.md`)

**Authors:** Jarett Dunn (@staccoverflow)
**Compute host:** `holosol-arch-eu1` (zero `mac2` load)
**Method:** Exact thin QR-SVD (`O((d_out + d_in) r^2 + r^3)`) and Gram `eigh` cross-layer dictionary extraction (`lora_backwards.py`, `qwen4_diploid_crossover.py`).
**Raw artifacts:**
- `real_lora_backwards_results.json` (`112,508 B`, SHA-256 `69c6115ba9e099f071fe7791272bd1f0b88888dc5e6d64bf05ade6aa86bfef97`)
- `qwen4_diploid_crossover_results.json` (`2,600 B`, SHA-256 `2d62a26254e50540a6cda502fa078827d21b9f67e8b2fd342298b7257a0c846c`)

## 1. Public Adapters Evaluated (All Real HuggingFace PEFT `.safetensors`, `< 50 MB`)

| Slug | HF Repo | Commit SHA | License | File Bytes | Rank / Alpha | Paired Layers |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen25_05b_human_choice` | `EthanChen72/human-choice-qwen2.5-0.5b-lora` | `ca26d7639ce0` | `apache-2.0` | `35,237,104` | `16 / 32` | `168` (`q/k/v/o + gate/up/down`, 24L) |
| `qwen25_coder_05b_edgeai` | `eoinedge/edgeai-docs-qwen2.5-coder-0.5b-lora` | `a735a51018d9` | `apache-2.0` | `2,175,168` | `8 / 32` | `48` (`q/v`, 24L) |
| `nemotron35_lightning` | `sleepyeldrazi/Nemotron-3.5-Lightning-30B-A3B-REAP-20B-LoRA-IQ4NL` | `ff3b3fdd2db0` | `openmdw-1.1` | `27,743,176` | `8 / 16` | `116` (`mixer + shared_experts`) |
| `atomicchat_qwen4_pi` | `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` | `main` (`583dc98069`) | `unknown` | `410,152` | `8 / 16` | `2` (`layers.39.{q,v}_proj`) |
| `qwen4_pi_agent` | `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` | `4e91e6bb7510` | `apache-2.0` | `42,427,880` | `8 / 16` | `310` (diploid parent B) |
| `qwen4_multilingual_fix` | `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` | `7aa8b663942e` | `apache-2.0` | `18,527,454` | `37 / 37` | `1` (`lm_head` only) |
| `whisper_small_fa` | `MatinAminsabouri/whisper-small-fa-lora` | `main` | `unknown` | `7,098,064` | `16 / 32` | `72` (enc/dec `q/v`) |
| `ybelkada_opt350m` | `ybelkada/opt-350m-lora` | `main` | `unknown` | `6,304,960` | `16 / 32` | `48` (all zero product) |

## 2. Headline Finding: Cross-Layer Shared Developmental Genome (`SHD1`, `int8`) vs Equal-Byte Per-Layer Truncated SVD

The shared grammar encodes ONE `(U_dict, V_dict)` basis in symmetric `int8` shared across all `L` layers of a given `(proj_type, shape)`, plus one tiny `int8` `k x k` core matrix per layer. The equal-byte baseline spends the exact same total byte budget on independent per-layer rank-1 truncated SVD (`int8` and `f16`).

### Strongest Verified Wins (Real Trained `Nemotron-3.5-Lightning` & `Qwen2.5`)

| Adapter | Projection Group | `L` | `k` | Genome B | Ratio vs `raw_AB` | `shared_dna` Cos | Equal-Byte `SVD-i8` Cos (`cov`) | Equal-Byte `SVD-f16` Cos (`cov`) | `rel_frob_err` | Winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nemotron35_lightning` | `shared_experts.down_proj` `(2688,3712)` | 23 | 2 | `12,916` | `0.00274` | **`0.2370`** | `0.0787` (2L) | `0.0399` (1L) | `0.9581` | **`shared_dna` (`3.01x` vs i8)** |
| `nemotron35_lightning` | `shared_experts.down_proj` `(2688,3712)` | 23 | 4 | `25,992` | `0.00552` | **`0.3192`** | `0.1577` (4L) | `0.0787` (2L) | `0.9212` | **`shared_dna` (`2.02x` vs i8)** |
| `nemotron35_lightning` | `mixer.v_proj` `(256,2688)` | 6 | 8 | `23,960` | `0.04239` | **`0.8429`** | `0.8025` (6L) | `0.5026` (4L) | `0.5101` | **`shared_dna`** |
| `nemotron35_lightning` | `mixer.o_proj` `(2688,4096)` | 6 | 4 | `27,256` | `0.02093` | **`0.6362`** | `0.6032` (4L) | `0.3003` (2L) | `0.5857` | **`shared_dna`** |
| `nemotron35_lightning` | `mixer.q_proj` `(4096,2688)` | 6 | 4 | `27,256` | `0.02093` | **`0.5565`** | `0.4985` (4L) | `0.2370` (2L) | `0.6978` | **`shared_dna`** |
| `qwen25_05b_human_choice` | `self_attn.q_proj` `(896,896)` | 24 | 8 | `15,896` | `0.00578` | **`0.2444`** | `0.2097` (8L) | `0.1103` (4L) | `0.9246` | **`shared_dna`** |
| `qwen25_05b_human_choice` | `self_attn.v_proj` `(128,896)` | 24 | 8 | `9,752` | `0.00620` | **`0.2652`** | `0.2347` (9L) | `0.1099` (4L) | `0.9316` | **`shared_dna`** |
| `qwen25_coder_05b_edgeai` | `self_attn.v_proj` `(128,896)` | 24 | 2 | `2,168` | `0.00276` | **`0.0811`** | `0.0448` (2L) | `0.0205` (1L) | `0.9667` | **`shared_dna` (`1.81x` vs i8)** |

### Honest Negative Controls & Losses (Zero Cherry-Picking)

1. **2D DCT smooth harmonic grammar (`DCT1`, `int8`) fails completely on real LoRAs:** `cos = 0.0089` to `0.0858`, `rel_frob_err = 0.9963` to `1.0000`. Real trained LoRA weight matrices are not spatially smooth in row/column index order.
2. **Single-layer `dna_r*_int8` equals `int8`-quantized truncated SVD:** cosine matches `f32`/`f16` truncated SVD to within `0.0001` at `1/4` the bytes of `f32` and `1/2` the bytes of `f16`. This is purely a quantization win, not a structural grammar advantage.
3. **`whisper_small_fa` `encoder_attn.{q,v}_proj`:** per-layer SVD beats `shared_dna` on 5/6 rows (only `encoder_attn.v_proj k=2` wins: `0.1632` vs `0.1444`).
4. **`qwen25_coder_05b_edgeai` `q_proj k=2` (`3,704 B`):** per-layer `SVD-i8` (`0.0672`) beats `shared_dna` (`0.0573`).
5. **Published zero-product tensors:** `ybelkada/opt-350m-lora` (`dl=12,641`) yields `cos = 0.0000`, `err = 1.0000` across all 48 layers; `nemotron35_lightning` `mixer.out_proj` (23 layers) likewise yields `0.0000` across all rows.

## 3. Real `Qwen4-35B-A3B` Diploid Factor-Crossover (`Pi` x `Pi-Agent` x `Multilingual-Fix`)

- `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` only adapts `lm_head` (`r=37`): **0 shared layers** with `Pi` or `Pi-Agent`.
- `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` x `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` share **`layers.39.self_attn.{q,v}_proj`**, and the two independently trained parents are **nearly orthogonal** (`inter_cos = -0.0004` on `q_proj`, `-0.0012` on `v_proj`).
- `N = 8` offspring addressed deterministically by `SHA256(g1 || g2 || salt)` (`k=4`, `int8` genomes):
  - `q_proj` (`81,952 B` pair): convex factor blend **`0.9825`** cos to midpoint (discrete channel crossover **`0.8670`**).
  - `v_proj` (`20,512 B` pair): convex factor blend **`0.9659`** cos to midpoint (discrete channel crossover **`0.6162`**).

## 4. Note on Companion Lane (`commit-golf`)

`eigenlabs/commit-golf/product` (`W64-C7+d14+d8`: `36,072,496,461,672`, `-224.04B` / `0.617%` vs live `#1` `newjordan` `36,296,533,057,254`) remains parked cleanly at **45/45 `W64C7*` Lean `v4.35.0` modules GREEN (`4591 jobs`, `0` errors, `0` `sorry`s)** on `holosol-arch-us1`.
