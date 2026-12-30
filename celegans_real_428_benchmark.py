#!/usr/bin/env python3
"""
Genomic Compression Family Lab - Real OpenWorm C. elegans (N=428) Benchmark:
Consumes outputs/genome_family.npz produced by Parts 1+2 (stacc-stack-nxn):
  - Real C. elegans connectome: OpenWorm herm_full_edgelist.csv (MIT)
    N=428, E_chem=4,601, E_gap=1,257
  - Compact genomic DNA1 (r=4): 4,762 B raw / 2,659 B zlib (307.74x vs dense f32)
  - Diploid parent pair (G_A, G_B): 4,762 B + 4,762 B = 9,524 B (< 10 KB)

Evaluates 8 arms across N=16 seeds and 3 mid-life perturbations
(sensor_swap, polarity_inversion, lesion) with zero cherry-picking:
  - REAL_static:    Real biological C. elegans connectome (frozen)
  - REAL_meta:      Real biological C. elegans connectome + surprise-gated meta-plasticity
  - A_flat_rand:    Matched-sparsity random static baseline (frozen)
  - B_rand_3fac:    Random init + conservative live 3-factor rewiring (lr=0.02)
  - C_plant_only:   Genomic r=4 plant (4,762 B) ONLY (no waves, no live rewire)
  - D_plant_waves:  Genomic r=4 plant + prenatal spontaneous-wave pruning
  - E_clonal_low:   Genomic r=4 plant + waves + conservative 3-factor (lr=0.02)
  - E_clonal_meta:  Genomic r=4 plant + waves + surprise-gated meta-plasticity
  - F_lora_meta:    Diploid paired rank-1 factor crossover (G_A x G_B, 9,524 B)
                    + waves + surprise-gated meta-plasticity

Uses SHA-256 content-addressed birth for every diploid offspring.
Heavy compute runs on holosol-lt-1 (nice -n 19), NOT mac2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def split_bilateral(names: np.ndarray, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split neuron index array into left/right using real C. elegans names ending in L/R."""
    left, right = [], []
    for k, i in enumerate(idx):
        nm = str(names[int(i)])
        if nm.endswith("L") or "L" in nm[-2:]:
            left.append(int(i))
        elif nm.endswith("R") or "R" in nm[-2:]:
            right.append(int(i))
        else:
            if (k % 2) == 0:
                left.append(int(i))
            else:
                right.append(int(i))
    return np.array(left, dtype=np.int32), np.array(right, dtype=np.int32)


def norm_chem(W: np.ndarray, target_l1: float = 1.65) -> np.ndarray:
    W = W.astype(np.float32).copy()
    np.fill_diagonal(W, 0.0)
    l1 = np.abs(W).sum(axis=1, keepdims=True)
    # Only scale nonzero rows gently to keep uniform dynamical regime across real/genomic/random
    scale = np.where(l1 > 1e-6, target_l1 / np.maximum(l1, 1e-6), 0.0)
    return (W * scale).astype(np.float32)


def norm_gap(W: np.ndarray, target_scale: float = 0.06) -> np.ndarray:
    W = W.astype(np.float32).copy()
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    mx = float(np.max(np.abs(W)))
    if mx > 1e-6:
        W = (W / mx) * target_scale
    return W.astype(np.float32)


def sha256_birth_seed(pa_bytes: bytes, pb_bytes: bytes, salt: str) -> Tuple[str, int]:
    h = hashlib.sha256()
    h.update(pa_bytes)
    h.update(pb_bytes)
    h.update(salt.encode("utf-8"))
    dig = h.hexdigest()
    return dig, int.from_bytes(bytes.fromhex(dig[:16]), "little")


def birth_from_factors(
    Uc: np.ndarray,
    Vc: np.ndarray,
    Ug: np.ndarray,
    e_i_sign: np.ndarray,
    seed: int,
    target_e_chem: int = 4601,
    target_e_gap: int = 1257,
    noise_std: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Develop a sparse (W_chem, W_gap) matrix from compact int8 low-rank factors."""
    rng = np.random.default_rng(seed)
    M = Uc.shape[0]
    r = Uc.shape[1]
    u = Uc.astype(np.float32) / 32.0
    v = Vc.astype(np.float32) / 32.0
    logits = (u @ v.T) / math.sqrt(max(1, r))
    logits += rng.normal(0.0, noise_std, size=(M, M)).astype(np.float32)
    np.fill_diagonal(logits, -1e9)
    flat = logits.ravel()
    k = min(flat.size - M, max(M, target_e_chem))
    thr = np.partition(flat, flat.size - k)[flat.size - k]
    mask = (logits >= thr)
    np.fill_diagonal(mask, False)
    mag = np.maximum(0.05, np.log1p(np.exp(np.clip(logits - float(np.median(logits[mask])), -10, 10))))
    Wc = norm_chem((mag * mask) * e_i_sign[None, :].astype(np.float32))

    ug = Ug.astype(np.float32) / 32.0
    g_log = (ug @ ug.T) / math.sqrt(max(1, Ug.shape[1]))
    g_log = 0.5 * (g_log + g_log.T) + rng.normal(0.0, noise_std * 0.5, size=(M, M)).astype(np.float32)
    g_log = 0.5 * (g_log + g_log.T)
    np.fill_diagonal(g_log, -1e9)
    g_flat = g_log.ravel()
    kg = min(g_flat.size - M, max(M // 2, target_e_gap))
    g_thr = np.partition(g_flat, g_flat.size - kg)[g_flat.size - kg]
    g_mask = (g_log >= g_thr)
    g_mask = np.logical_or(g_mask, g_mask.T)
    np.fill_diagonal(g_mask, False)
    Wg = norm_gap(g_mask.astype(np.float32))
    return Wc, Wg


def prenatal_wave_prune(
    W_chem: np.ndarray,
    sensory_idx: np.ndarray,
    inter_idx: np.ndarray,
    motor_idx: np.ndarray,
    seed: int,
    steps: int = 55,
    wave_lr: float = 0.03,
    prune_q: float = 0.28,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = W_chem.copy().astype(np.float32)
    M = W.shape[0]
    ap = np.full(M, 0.5, dtype=np.float32)
    ap[sensory_idx] = np.linspace(0.0, 0.3, len(sensory_idx))
    ap[inter_idx] = np.linspace(0.25, 0.70, len(inter_idx))
    ap[motor_idx] = np.linspace(0.65, 1.0, len(motor_idx))

    sign_m = np.sign(W)
    nz = np.abs(W) > 0
    x = np.zeros(M, dtype=np.float32)
    corr = np.zeros((M, M), dtype=np.float32)
    for t in range(steps):
        c_ap = (t % 14) / 13.0
        wave = np.exp(-((ap - c_ap) ** 2) / 0.07).astype(np.float32)
        wave += rng.normal(0.0, 0.08, size=M).astype(np.float32)
        x_prev = x
        x = np.tanh(0.45 * (W @ x_prev) + 0.85 * wave).astype(np.float32)
        corr += np.outer(x, x_prev)
    corr /= float(max(1, steps))
    mag = np.abs(W) + wave_lr * np.abs(corr) * nz
    vals = mag[nz]
    if vals.size > 0:
        cut = float(np.quantile(vals, prune_q))
        mag = np.where((mag >= cut) & nz, mag, 0.0)
    return norm_chem(mag * sign_m)


def run_worm_428(
    W_init: np.ndarray,
    W_gap: np.ndarray,
    s_left: np.ndarray,
    s_right: np.ndarray,
    m_left: np.ndarray,
    m_right: np.ndarray,
    inter_idx: np.ndarray,
    seed: int,
    perturbation: str,
    mode: str,
    t_pre: int = 380,
    t_post: int = 720,
    homeo_target: float = 1.85,
    arena_r: float = 1.0,
    food_r: float = 0.14,
    max_ep_steps: int = 120,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    W = W_init.copy().astype(np.float32)
    M = W.shape[0]
    nz_mask = np.abs(W) > 0
    elig = np.zeros((M, M), dtype=np.float32)
    lesion_mask = np.ones(M, dtype=np.float32)
    g_deg = W_gap.sum(axis=1).astype(np.float32)

    def spawn_ep() -> Tuple[float, float, float, float, float]:
        ang_f = float(rng.uniform(0.0, 2.0 * math.pi))
        rad_f = float(rng.uniform(0.45, 0.78))
        return (
            float(rng.uniform(-0.2, 0.2)),
            float(rng.uniform(-0.2, 0.2)),
            float(rng.uniform(-math.pi, math.pi)),
            rad_f * math.cos(ang_f),
            rad_f * math.sin(ang_f),
        )

    def conc(x: float, y: float, fx: float, fy: float) -> float:
        return math.exp(-((x - fx) ** 2 + (y - fy) ** 2) / (2.0 * 0.62 * 0.62))

    px, py, th, fx, fy = spawn_ep()
    prev_c = conc(px, py, fx, fy)
    prev_dist = math.hypot(px - fx, py - fy)
    ep_steps = 0
    h = np.zeros(M, dtype=np.float32)
    rew_base = 0.0
    rew_ema = 0.0
    swapped = False
    inverted = False
    pre_align: List[float] = []
    post_align: List[float] = []
    pre_foods = 0
    post_foods = 0

    for t in range(t_pre + t_post):
        if t == t_pre:
            if perturbation == "sensor_swap":
                swapped = True
            elif perturbation == "polarity_inversion":
                inverted = True
            elif perturbation == "lesion":
                n_les = max(1, int(round(0.20 * len(inter_idx))))
                dead = rng.choice(inter_idx, size=n_les, replace=False)
                lesion_mask[dead] = 0.0

        hx = px + 0.075 * math.cos(th)
        hy = py + 0.075 * math.sin(th)
        cl = conc(hx - 0.055 * math.sin(th), hy + 0.055 * math.cos(th), fx, fy)
        cr = conc(hx + 0.055 * math.sin(th), hy - 0.055 * math.cos(th), fx, fy)
        cc = conc(hx, hy, fx, fy)
        dc_lr = (cl - cr) * 18.0
        dc_dt = (cc - prev_c) * 20.0
        if swapped:
            dc_lr = -dc_lr
        if inverted:
            dc_lr = -dc_lr
            dc_dt = -dc_dt
        prev_c = cc

        wall_pen = max(0.0, math.hypot(px, py) - (arena_r - 0.12)) * 5.0
        inp = np.zeros(M, dtype=np.float32)
        inp[s_left] = np.clip(dc_lr + 0.5 * dc_dt - wall_pen, -2.5, 2.5)
        inp[s_right] = np.clip(-dc_lr + 0.5 * dc_dt - wall_pen, -2.5, 2.5)

        h_prev = h
        chem_in = 1.20 * (W @ h_prev)
        gap_in = 0.15 * (W_gap @ h_prev - g_deg * h_prev)
        h = np.tanh(0.55 * h_prev + chem_in + gap_in + 0.90 * inp) * lesion_mask

        ml = float(h[m_left].mean()) if m_left.size > 0 else 0.0
        mr = float(h[m_right].mean()) if m_right.size > 0 else 0.0
        dth = 2.0 * (ml - mr) * 0.25 + float(rng.normal(0.0, 0.04))
        speed = 0.042 * (0.72 + 0.25 * math.tanh(0.5 * (ml + mr)))
        th += dth
        npx = px + speed * math.cos(th)
        npy = py + speed * math.sin(th)
        r_now = math.hypot(npx, npy)
        if r_now > arena_r:
            ang_w = math.atan2(npy, npx)
            npx = arena_r * math.cos(ang_w)
            npy = arena_r * math.sin(ang_w)
            th = ang_w + math.pi + float(rng.normal(0.0, 0.25))

        new_dist = math.hypot(npx - fx, npy - fy)
        progress = (prev_dist - new_dist) / max(1e-6, speed)
        px, py = npx, npy
        ep_steps += 1
        reached = new_dist <= food_r
        reward = progress + (1.5 if reached else 0.0)
        rew_base = 0.94 * rew_base + 0.06 * reward
        rew_ema = 0.96 * rew_ema + 0.04 * progress

        if mode != "static":
            outer = np.outer(h, h_prev)
            if mode == "low_3fac":
                lr_t, mg, ed = 0.02, 1.0, 0.80
            elif mode == "meta":
                stress = float(np.clip((0.02 - rew_ema) / 0.10, 0.0, 1.0))
                lr_t = 0.015 + stress * (0.32 - 0.015)
                mg = 1.0 + stress * 4.0
                ed = 0.92
            else:
                raise ValueError(mode)
            mod = (reward - rew_base) * mg
            elig = ed * elig + (1.0 - ed) * outer
            W = np.clip(W + lr_t * mod * elig * nz_mask, -2.0, 2.0)
            if (t % 5) == 0:
                l1 = np.abs(W).sum(axis=1, keepdims=True)
                sc = np.where(l1 > homeo_target * 1.15, homeo_target / np.maximum(l1, 1e-6), 1.0)
                W *= sc
                np.fill_diagonal(W, 0.0)

        if t < t_pre:
            pre_align.append(progress)
        else:
            post_align.append(progress)

        if reached or ep_steps >= max_ep_steps:
            if reached:
                if t < t_pre:
                    pre_foods += 1
                else:
                    post_foods += 1
            px, py, th, fx, fy = spawn_ep()
            prev_c = conc(px, py, fx, fy)
            prev_dist = math.hypot(px - fx, py - fy)
            ep_steps = 0
        else:
            prev_dist = new_dist

    post_late = float(np.mean(post_align[-200:]))
    return {
        "pre_score": float(np.mean(pre_align)),
        "post_late": post_late,
        "pre_foods": float(pre_foods),
        "post_foods": float(post_foods),
        "pos_steady": 1.0 if post_late > 0.10 else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family-npz", type=str, default="outputs/genome_family.npz")
    ap.add_argument("--out-json", type=str, default="outputs/celegans_428_lifespan_results.json")
    ap.add_argument("--n-seeds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    t0 = time.time()
    d = np.load(args.family_npz, allow_pickle=False)
    names = d["neuron_names"]
    e_i_sign = d["e_i_sign"].astype(np.float32)
    sensory_idx = d["sensory_idx"].astype(np.int32)
    inter_idx = d["inter_idx"].astype(np.int32)
    motor_idx = d["motor_idx"].astype(np.int32)
    s_left, s_right = split_bilateral(names, sensory_idx)
    m_left, m_right = split_bilateral(names, motor_idx)

    W_real_c = norm_chem(d["W_real_chem"])
    W_real_g = norm_gap(d["W_real_gap"])
    W_fam_c = d["W_chem"]
    W_fam_g = d["W_gap"]
    M = W_real_c.shape[0]
    N = min(args.n_seeds, W_fam_c.shape[0])

    # Diploid parent factors for genetic-LoRA paired rank-1 crossover
    pA_Uc, pA_Vc, pA_Ug = d["parent_A_Uc"], d["parent_A_Vc"], d["parent_A_Ug"]
    pB_Uc, pB_Vc, pB_Ug = d["parent_B_Uc"], d["parent_B_Vc"], d["parent_B_Ug"]
    pa_bytes = pA_Uc.tobytes() + pA_Vc.tobytes() + pA_Ug.tobytes()
    pb_bytes = pB_Uc.tobytes() + pB_Vc.tobytes() + pB_Ug.tobytes()

    # Prepare normalized clonal family + prenatal-wave-pruned family + diploid LoRA family
    clonal_raw = [(norm_chem(W_fam_c[i]), norm_gap(W_fam_g[i])) for i in range(N)]
    clonal_pruned = [
        (prenatal_wave_prune(clonal_raw[i][0], sensory_idx, inter_idx, motor_idx, seed=args.seed + 3000 + i), clonal_raw[i][1])
        for i in range(N)
    ]

    lora_hashes: List[str] = []
    lora_pruned: List[Tuple[np.ndarray, np.ndarray]] = []
    rng_x = np.random.default_rng(args.seed + 777)
    r = pA_Uc.shape[1]
    for i in range(N):
        b_hash, b_seed = sha256_birth_seed(pa_bytes, pb_bytes, f"celegans428_lora:{args.seed}:{i}")
        lora_hashes.append(b_hash)
        col_mask = rng_x.random(r) < 0.5
        Uc_c = np.where(col_mask[None, :], pA_Uc, pB_Uc)
        Vc_c = np.where(col_mask[None, :], pA_Vc, pB_Vc)
        g_mask = rng_x.random(pA_Ug.shape[1]) < 0.5
        Ug_c = np.where(g_mask[None, :], pA_Ug, pB_Ug)
        Wc_l, Wg_l = birth_from_factors(Uc_c, Vc_c, Ug_c, e_i_sign, seed=b_seed)
        Wp_l = prenatal_wave_prune(Wc_l, sensory_idx, inter_idx, motor_idx, seed=args.seed + 5000 + i)
        lora_pruned.append((Wp_l, Wg_l))

    # Matched-sparsity random baseline
    density = float(np.count_nonzero(W_real_c)) / float(M * (M - 1))
    rand_fam: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(N):
        rr = np.random.default_rng(args.seed + 9000 + i)
        mask = rr.random((M, M)) < density
        np.fill_diagonal(mask, False)
        Wr = norm_chem((rr.uniform(0.1, 1.0, size=(M, M)).astype(np.float32) * mask) * e_i_sign[None, :])
        rand_fam.append((Wr, np.zeros((M, M), dtype=np.float32)))

    arms = [
        ("REAL_static",   [(W_real_c, W_real_g)] * N, "static"),
        ("REAL_meta",     [(W_real_c, W_real_g)] * N, "meta"),
        ("A_flat_rand",   rand_fam,                   "static"),
        ("B_rand_3fac",   rand_fam,                   "low_3fac"),
        ("C_plant_only",  clonal_raw,                 "static"),
        ("D_plant_waves", clonal_pruned,              "static"),
        ("E_clonal_low",  clonal_pruned,              "low_3fac"),
        ("E_clonal_meta", clonal_pruned,              "meta"),
        ("F_lora_meta",   lora_pruned,                "meta"),
    ]

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for pert in ["sensor_swap", "polarity_inversion", "lesion"]:
        results[pert] = {}
        print(f"\n=== REAL C. ELEGANS (M={M}, N={N}) | PERTURBATION: {pert} ===")
        print(f"{'Arm':>14} | {'pre_score':>13} | {'post_late':>13} | {'pre_foods':>5} | {'post_foods':>11} | {'pos%':>6}")
        for name, fam, mode in arms:
            recs = [
                run_worm_428(
                    fam[i][0], fam[i][1], s_left, s_right, m_left, m_right, inter_idx,
                    seed=args.seed + 40000 + i * 31,
                    perturbation=pert, mode=mode,
                )
                for i in range(N)
            ]
            s = {
                "pre_score_mean": float(np.mean([x["pre_score"] for x in recs])),
                "pre_score_std": float(np.std([x["pre_score"] for x in recs])),
                "post_late_mean": float(np.mean([x["post_late"] for x in recs])),
                "post_late_std": float(np.std([x["post_late"] for x in recs])),
                "pre_foods_mean": float(np.mean([x["pre_foods"] for x in recs])),
                "post_foods_mean": float(np.mean([x["post_foods"] for x in recs])),
                "post_foods_std": float(np.std([x["post_foods"] for x in recs])),
                "pos_steady_frac": float(np.mean([x["pos_steady"] for x in recs])),
            }
            results[pert][name] = s
            print(
                f"{name:>14} | "
                f"{s['pre_score_mean']:+6.3f}+/-{s['pre_score_std']:.3f} | "
                f"{s['post_late_mean']:+6.3f}+/-{s['post_late_std']:.3f} | "
                f"{s['pre_foods_mean']:5.2f} | "
                f"{s['post_foods_mean']:5.2f}+/-{s['post_foods_std']:.2f} | "
                f"{100*s['pos_steady_frac']:5.1f}%"
            )

    report = {
        "meta": {
            "n_neurons": M,
            "n_seeds": N,
            "n_sensory_L": int(s_left.size),
            "n_sensory_R": int(s_right.size),
            "n_motor_L": int(m_left.size),
            "n_motor_R": int(m_right.size),
            "n_inter": int(inter_idx.size),
            "genome_bytes": int(d["genome_bytes"]),
            "genome_zlib_bytes": int(d["genome_zlib_bytes"]),
            "parent_A_bytes": int(d["parent_A_bytes"]),
            "parent_B_bytes": int(d["parent_B_bytes"]),
            "pair_bytes": int(d["parent_A_bytes"]) + int(d["parent_B_bytes"]),
            "dense_chem_plus_gap_f32_bytes": 2 * 4 * M * M,
            "compression_ratio_vs_dense_f32": round((2 * 4 * M * M) / float(d["genome_bytes"]), 2),
            "pair_compression_ratio_vs_dense_f32": round((2 * 4 * M * M) / float(int(d["parent_A_bytes"]) + int(d["parent_B_bytes"])), 2),
            "lora_birth_hashes_sample": lora_hashes[:4],
            "runtime_sec": round(time.time() - t0, 3),
        },
        "scenarios": results,
    }
    raw = json.dumps(report, indent=2) + "\n"
    Path(args.out_json).write_text(raw, encoding="utf-8")
    print(f"\nSAVED {args.out_json} ({len(raw)}B, sha256={hashlib.sha256(raw.encode()).hexdigest()}, runtime={report['meta']['runtime_sec']}s)")


if __name__ == "__main__":
    main()
