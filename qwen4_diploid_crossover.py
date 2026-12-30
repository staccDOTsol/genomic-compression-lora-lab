#!/usr/bin/env python3
"""
Real Qwen4-35B-A3B Diploid Factor-Crossover Benchmark
Authors: Jarett Dunn (@staccoverflow)

Tests low-rank factor crossover ("Genetic LoRA") between REAL public
Apache-2.0 Qwen4-35B-A3B LoRA parent adapters on shared layer tensors:
  - Parent A: AtomicChat/Qwen4-35B-A3B-Pi-LoRA (commit 583dc98069...)
  - Parent B: LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA (commit 7aa8b66394...)
  - Parent C: jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA (commit 4e91e6bb75...)

Compresses each parent's shared layer matrix into a < 10 KB int8 rank-k genome,
computes exact inter-parent cosine similarity (orthogonality vs alignment),
then births N=8 diploid offspring via SHA256(G_A || G_B || salt)-addressed
channel-wise crossover and convex factor blend, measuring exact cosine similarity
and relative Frobenius error to BOTH parents and the linear midpoint.
"""
import hashlib
import json
import math
import os
import struct
import numpy as np

from lora_backwards import (
    load_safetensors,
    extract_lora_pairs,
    thin_svd_ab,
    exact_metrics_factors,
    quant_int8_symmetric,
    svd_pack_factors,
)

ADAPTER_DIR = "/root/lora_backwards/adapters"
OUT_DIR = "/root/lora_backwards/outputs"


def normalize_layer_key(name):
    """Canonicalize layer + projection name across different PEFT naming conventions."""
    import re
    m = re.search(r"layers\.(\d+)\.((?:self_attn|mlp|shared_experts)\.[a-z_]+_proj)", name)
    if m:
        return f"layers.{m.group(1)}.{m.group(2)}"
    return name


def load_adapter(slug):
    d = os.path.join(ADAPTER_DIR, slug)
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    scaling = float(cfg.get("lora_alpha", cfg["r"])) / float(cfg["r"])
    st_path = os.path.join(d, "adapter_model.safetensors")
    sha = hashlib.sha256(open(st_path, "rb").read()).hexdigest()
    tensors = load_safetensors(st_path)
    pairs = extract_lora_pairs(tensors, scaling)
    by_key = {normalize_layer_key(p["layer"]): p for p in pairs}
    return {"slug": slug, "cfg": cfg, "scaling": scaling, "sha256": sha, "pairs": by_key, "bytes": os.path.getsize(st_path)}


def main():
    a = load_adapter("atomicchat_qwen4_pi")
    b = load_adapter("qwen4_multilingual_fix")
    c = load_adapter("qwen4_pi_agent")

    print("=== LOADED QWEN4-35B-A3B PARENTS ===")
    for p in (a, b, c):
        print(f"  {p['slug']}: {p['bytes']:,} B, r={p['cfg']['r']}, alpha={p['cfg']['lora_alpha']}, "
              f"n_layers={len(p['pairs'])}, sample_keys={list(p['pairs'].keys())[:3]}")

    results = {
        "benchmark": "qwen4_35b_a3b_diploid_crossover",
        "authors": "Jarett Dunn (@staccoverflow)",
        "parents": {
            p["slug"]: {"sha256": p["sha256"], "bytes": p["bytes"], "r": p["cfg"]["r"], "lora_alpha": p["cfg"]["lora_alpha"], "n_layers": len(p["pairs"])}
            for p in (a, b, c)
        },
        "pairwise_overlaps": {},
    }

    for p1, p2 in ((a, b), (a, c), (b, c)):
        shared = sorted(set(p1["pairs"].keys()) & set(p2["pairs"].keys()))
        label = f"{p1['slug']}__X__{p2['slug']}"
        print(f"\n--- {label}: {len(shared)} shared layers ---")
        if not shared:
            results["pairwise_overlaps"][label] = {"shared_layers": 0, "tests": []}
            continue

        tests = []
        for key in shared[:6]:
            l1 = p1["pairs"][key]
            l2 = p2["pairs"][key]
            if l1["shape"] != l2["shape"]:
                continue
            # Inter-parent cosine similarity (full exact factors)
            inter = exact_metrics_factors(l1["B"], l1["A"], l1["scaling"], l2["B"] * l2["scaling"], l2["A"])
            # Compress each parent to int8 rank-k genome (< 10 KB combined for k=1..2 on 8192x2048!)
            # For shape (8192, 2048): r=1 int8 = 10,252 B (or 20,504 B pair). Use r=1 int8 for single test + r=4 int8.
            k_g = min(4, l1["rank"], l2["rank"])
            g1_raw, B1, A1 = svd_pack_factors(l1["B"], l1["A"], l1["scaling"], k_g, "int8")
            g2_raw, B2, A2 = svd_pack_factors(l2["B"], l2["A"], l2["scaling"], k_g, "int8")
            # Linear midpoint target: 0.5 * W1 + 0.5 * W2
            B_mid = np.hstack([0.5 * l1["B"] * l1["scaling"], 0.5 * l2["B"] * l2["scaling"]])
            A_mid = np.vstack([l1["A"], l2["A"]])

            # Birth N=8 offspring via SHA256(g1 || g2 || salt):
            # (a) channel-wise crossover (pick channel j from parent 1 or 2)
            # (b) convex factor blend (alpha * W1 + (1-alpha) * W2, alpha in [0.2, 0.8])
            cross_m = []
            blend_m = []
            for idx in range(8):
                digest = hashlib.sha256(g1_raw + g2_raw + struct.pack("<I", idx)).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
                # Channel-wise crossover
                mask = rng.random(k_g) < 0.5
                if mask.all(): mask[0] = False
                if not mask.any(): mask[0] = True
                B_ch = np.where(mask[None, :], B1, B2)
                A_ch = np.where(mask[:, None], A1, A2)
                m1 = exact_metrics_factors(l1["B"], l1["A"], l1["scaling"], B_ch, A_ch)
                m2 = exact_metrics_factors(l2["B"], l2["A"], l2["scaling"], B_ch, A_ch)
                mm = exact_metrics_factors(B_mid, A_mid, 1.0, B_ch, A_ch)
                cross_m.append((m1["cosine_sim"], m2["cosine_sim"], mm["cosine_sim"], mm["rel_frob_err"]))

                # Convex blend
                alpha = float(rng.uniform(0.25, 0.75))
                B_bl = np.hstack([alpha * B1, (1.0 - alpha) * B2])
                A_bl = np.vstack([A1, A2])
                bm1 = exact_metrics_factors(l1["B"], l1["A"], l1["scaling"], B_bl, A_bl)
                bm2 = exact_metrics_factors(l2["B"], l2["A"], l2["scaling"], B_bl, A_bl)
                bmm = exact_metrics_factors(B_mid, A_mid, 1.0, B_bl, A_bl)
                blend_m.append((bm1["cosine_sim"], bm2["cosine_sim"], bmm["cosine_sim"], bmm["rel_frob_err"]))

            row = {
                "layer": key,
                "shape": list(l1["shape"]),
                "k_genome": k_g,
                "pair_genome_bytes": len(g1_raw) + len(g2_raw),
                "inter_parent_cosine": inter["cosine_sim"],
                "channel_crossover_n8": {
                    "cos_to_p1_mean": round(float(np.mean([x[0] for x in cross_m])), 6),
                    "cos_to_p2_mean": round(float(np.mean([x[1] for x in cross_m])), 6),
                    "cos_to_midpoint_mean": round(float(np.mean([x[2] for x in cross_m])), 6),
                    "cos_to_midpoint_std": round(float(np.std([x[2] for x in cross_m])), 6),
                    "err_to_midpoint_mean": round(float(np.mean([x[3] for x in cross_m])), 6),
                },
                "convex_blend_n8": {
                    "cos_to_p1_mean": round(float(np.mean([x[0] for x in blend_m])), 6),
                    "cos_to_p2_mean": round(float(np.mean([x[1] for x in blend_m])), 6),
                    "cos_to_midpoint_mean": round(float(np.mean([x[2] for x in blend_m])), 6),
                    "cos_to_midpoint_std": round(float(np.std([x[2] for x in blend_m])), 6),
                    "err_to_midpoint_mean": round(float(np.mean([x[3] for x in blend_m])), 6),
                },
            }
            tests.append(row)
            print(f"  {key:<42} inter_cos={inter['cosine_sim']:+.4f}  "
                  f"cross->mid={row['channel_crossover_n8']['cos_to_midpoint_mean']:.4f}  "
                  f"blend->mid={row['convex_blend_n8']['cos_to_midpoint_mean']:.4f}  "
                  f"pair_bytes={row['pair_genome_bytes']:,}")
        results["pairwise_overlaps"][label] = {"shared_layers": len(shared), "tests": tests}

    out_json = os.path.join(OUT_DIR, "qwen4_diploid_crossover_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    h = hashlib.sha256(open(out_json, "rb").read()).hexdigest()
    print(f"\nDONE! SAVED {out_json} ({os.path.getsize(out_json):,} B, sha256={h})")


if __name__ == "__main__":
    main()
