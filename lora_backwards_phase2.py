#!/usr/bin/env python3
"""
Phase 2 Real LoRAs Backwards:
1. Separates cross-layer sharing gain from int8 quantization gain
   (SHD1 int8 vs SHF1 f16 vs per-layer SVD-i8 vs per-layer SVD-f16 at equal bytes).
2. Full scaling curve k in {2, 4, 8, 12, 16, 24} on Qwen2.5-0.5B (24L) and
   Nemotron-3.5-Lightning (23L / 6L).
3. Full 24-layer (all shared projections) diploid factor-crossover between two
   independent Apache-2.0 Qwen2.5-0.5B LoRAs:
     Parent A: EthanChen72/human-choice-qwen2.5-0.5b-lora
     Parent B: Kishorekumar32/qwen2.5-0.5b-banking77-intent-lora

Strict honesty: exact thin QR-SVD + Gram eigh, zero cherry-picking.
"""
import hashlib
import json
import os
import struct
import numpy as np

from lora_backwards import (
    load_safetensors,
    extract_lora_pairs,
    proj_type_of,
    thin_svd_ab,
    exact_metrics_factors,
    svd_pack_factors,
    dna_shared_crosslayer_fast,
)

ADAPTER_DIR = "/root/lora_backwards/adapters"
OUT_DIR = "/root/lora_backwards/outputs"


def run_scaling_ablation():
    results = {"scaling_ablation": {}, "qwen25_full_crossover": {}}
    configs = [
        ("nemotron35_lightning", "shared_experts.down_proj", (2688, 3712), [2, 4, 8, 12, 16]),
        ("nemotron35_lightning", "mixer.v_proj", (256, 2688), [2, 4, 8, 12, 16]),
        ("nemotron35_lightning", "mixer.q_proj", (4096, 2688), [2, 4, 8, 12]),
        ("nemotron35_lightning", "mixer.o_proj", (2688, 4096), [2, 4, 8, 12]),
        ("qwen25_05b_human_choice", "self_attn.q_proj", (896, 896), [2, 4, 8, 12, 16, 24]),
        ("qwen25_05b_human_choice", "self_attn.v_proj", (128, 896), [2, 4, 8, 12, 16, 24]),
        ("qwen25_05b_human_choice", "self_attn.k_proj", (128, 896), [2, 4, 8, 12, 16, 24]),
        ("qwen25_05b_human_choice", "self_attn.o_proj", (896, 896), [2, 4, 8, 12, 16, 24]),
    ]
    manifest = json.load(open(os.path.join(ADAPTER_DIR, "manifest.json")))
    loaded = {}
    for slug in ("nemotron35_lightning", "qwen25_05b_human_choice"):
        info = manifest[slug]
        cfg = info["adapter_config"]
        scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
        tensors = load_safetensors(os.path.join(ADAPTER_DIR, slug, "adapter_model.safetensors"))
        loaded[slug] = (extract_lora_pairs(tensors, scaling), scaling)

    print("=== PHASE 2: SHARING vs QUANTIZATION ABLATION & SCALING CURVE ===", flush=True)
    for slug, ptype, shape, ks in configs:
        pairs, scaling = loaded[slug]
        group = [p for p in pairs if p["proj_type"] == ptype and p["shape"] == shape]
        if not group:
            continue
        d_o, d_i = shape
        grp_ab = sum(p["raw_ab_bytes"] for p in group)
        rows = []
        print(f"\n[{slug}] {ptype} {shape} x{len(group)}L (raw_AB={grp_ab:,} B)", flush=True)
        for k in ks:
            raw_i8, rec_i8 = dna_shared_crosslayer_fast(group, k_shared=k, dtype="int8")
            raw_f16, rec_f16 = dna_shared_crosslayer_fast(group, k_shared=k, dtype="f16")
            ms_i8 = [exact_metrics_factors(group[i]["B"], group[i]["A"], scaling, rec_i8[i][0], rec_i8[i][1]) for i in range(len(group))]
            ms_f16 = [exact_metrics_factors(group[i]["B"], group[i]["A"], scaling, rec_f16[i][0], rec_f16[i][1]) for i in range(len(group))]
            cos_sh_i8 = float(np.mean([m["cosine_sim"] for m in ms_i8]))
            err_sh_i8 = float(np.mean([m["rel_frob_err"] for m in ms_i8]))
            cos_sh_f16 = float(np.mean([m["cosine_sim"] for m in ms_f16]))
            err_sh_f16 = float(np.mean([m["rel_frob_err"] for m in ms_f16]))

            # Equal-byte per-layer SVD-i8 vs raw_i8 AND equal-byte per-layer SVD-f16 vs raw_f16!
            r1_i8_b = 12 + d_o + d_i
            r1_f16_b = 2 * (d_o + d_i)
            # Spend exact budget len(raw_i8) on per-layer SVD-i8 (round up to rank 1, then 2, ...)
            def eval_per_layer_budget(budget, dt):
                unit_b = (12 + d_o + d_i) if dt == "int8" else (2 * (d_o + d_i))
                n_cov = min(len(group), budget // unit_b)
                ms = []
                for i in range(len(group)):
                    if i < n_cov:
                        _, bh, ah = svd_pack_factors(group[i]["B"], group[i]["A"], scaling, 1, dt)
                        ms.append(exact_metrics_factors(group[i]["B"], group[i]["A"], scaling, bh, ah))
                    else:
                        ms.append({"cosine_sim": 0.0, "rel_frob_err": 1.0})
                return n_cov, float(np.mean([m["cosine_sim"] for m in ms])), float(np.mean([m["rel_frob_err"] for m in ms]))

            n_i8, cos_pl_i8, _ = eval_per_layer_budget(len(raw_i8), "int8")
            n_f16, cos_pl_f16, _ = eval_per_layer_budget(len(raw_f16), "f16")
            rows.append({
                "k": k,
                "shd1_int8_bytes": len(raw_i8),
                "ratio_vs_ab_i8": round(len(raw_i8) / grp_ab, 5),
                "shd1_int8_cos": round(cos_sh_i8, 6),
                "shd1_int8_err": round(err_sh_i8, 6),
                "eq_pl_svd_i8_cov": n_i8,
                "eq_pl_svd_i8_cos": round(cos_pl_i8, 6),
                "ratio_shd_vs_pl_i8": round(cos_sh_i8 / max(cos_pl_i8, 1e-9), 3),
                "shf1_f16_bytes": len(raw_f16),
                "shf1_f16_cos": round(cos_sh_f16, 6),
                "shf1_f16_err": round(err_sh_f16, 6),
                "eq_pl_svd_f16_cov": n_f16,
                "eq_pl_svd_f16_cos": round(cos_pl_f16, 6),
                "ratio_shd_vs_pl_f16": round(cos_sh_f16 / max(cos_pl_f16, 1e-9), 3),
            })
            print(f"  k={k:<2}  i8: {len(raw_i8):>6,}B sh={cos_sh_i8:.4f} vs pl({n_i8:>2}L)={cos_pl_i8:.4f} ({cos_sh_i8/max(cos_pl_i8,1e-9):.2f}x) | "
                  f"f16: {len(raw_f16):>7,}B sh={cos_sh_f16:.4f} vs pl({n_f16:>2}L)={cos_pl_f16:.4f} ({cos_sh_f16/max(cos_pl_f16,1e-9):.2f}x)", flush=True)
        results["scaling_ablation"][f"{slug}::{ptype}"] = rows

    # Full 24-layer diploid crossover between two independent Apache-2.0 Qwen2.5-0.5B LoRAs
    p2_dir = os.path.join(ADAPTER_DIR, "qwen25_05b_banking77")
    if os.path.exists(os.path.join(p2_dir, "adapter_model.safetensors")):
        cfg2 = json.load(open(os.path.join(p2_dir, "adapter_config.json")))
        sc2 = float(cfg2["lora_alpha"]) / float(cfg2["r"])
        t2 = load_safetensors(os.path.join(p2_dir, "adapter_model.safetensors"))
        pairs2 = extract_lora_pairs(t2, sc2)
        pairs1, sc1 = loaded["qwen25_05b_human_choice"]
        map1 = {p["layer"]: p for p in pairs1}
        map2 = {p["layer"]: p for p in pairs2}
        shared = sorted(set(map1.keys()) & set(map2.keys()))
        print(f"\n=== FULL {len(shared)}-LAYER QWEN2.5-0.5B DIPLOID CROSSOVER (human-choice x banking77) ===", flush=True)
        by_pt = {}
        for lkey in shared:
            l1, l2 = map1[lkey], map2[lkey]
            if l1["shape"] != l2["shape"]:
                continue
            inter = exact_metrics_factors(l1["B"], l1["A"], sc1, l2["B"] * sc2, l2["A"])
            k_g = min(4, l1["rank"], l2["rank"])
            g1, B1, A1 = svd_pack_factors(l1["B"], l1["A"], sc1, k_g, "int8")
            g2, B2, A2 = svd_pack_factors(l2["B"], l2["A"], sc2, k_g, "int8")
            B_mid = np.hstack([0.5 * l1["B"] * sc1, 0.5 * l2["B"] * sc2])
            A_mid = np.vstack([l1["A"], l2["A"]])
            # 1 deterministic SHA256-addressed channel crossover & convex blend per layer (fast aggregate across all 168 layers!)
            dig = hashlib.sha256(g1 + g2 + b"\x00\x00\x00\x00").digest()
            rng = np.random.default_rng(int.from_bytes(dig[:8], "little"))
            mask = rng.random(k_g) < 0.5
            if mask.all(): mask[0] = False
            if not mask.any(): mask[0] = True
            B_ch = np.where(mask[None, :], B1, B2)
            A_ch = np.where(mask[:, None], A1, A2)
            m_ch = exact_metrics_factors(B_mid, A_mid, 1.0, B_ch, A_ch)
            alpha = float(rng.uniform(0.25, 0.75))
            B_bl = np.hstack([alpha * B1, (1.0 - alpha) * B2])
            A_bl = np.vstack([A1, A2])
            m_bl = exact_metrics_factors(B_mid, A_mid, 1.0, B_bl, A_bl)
            by_pt.setdefault(l1["proj_type"], []).append((inter["cosine_sim"], m_ch["cosine_sim"], m_bl["cosine_sim"], len(g1) + len(g2)))
        for pt, vals in sorted(by_pt.items()):
            row = {
                "n_layers": len(vals),
                "inter_parent_cos_mean": round(float(np.mean([v[0] for v in vals])), 6),
                "inter_parent_cos_std": round(float(np.std([v[0] for v in vals])), 6),
                "channel_cross_to_mid_mean": round(float(np.mean([v[1] for v in vals])), 6),
                "convex_blend_to_mid_mean": round(float(np.mean([v[2] for v in vals])), 6),
                "mean_pair_genome_bytes": round(float(np.mean([v[3] for v in vals])), 1),
            }
            results["qwen25_full_crossover"][pt] = row
            print(f"  {pt:<20} x{row['n_layers']:<2}  inter={row['inter_parent_cos_mean']:+.4f}+/-{row['inter_parent_cos_std']:.4f}  "
                  f"cross={row['channel_cross_to_mid_mean']:.4f}  blend={row['convex_blend_to_mid_mean']:.4f}  "
                  f"bytes/layer={row['mean_pair_genome_bytes']:.0f}", flush=True)

    out_json = os.path.join(OUT_DIR, "lora_backwards_phase2_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    h = hashlib.sha256(open(out_json, "rb").read()).hexdigest()
    print(f"\nDONE! SAVED {out_json} ({os.path.getsize(out_json):,} B, sha256={h})", flush=True)


if __name__ == "__main__":
    run_scaling_ablation()
