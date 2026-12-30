#!/usr/bin/env python3
"""
Genomic Compression Family Lab - Phase 2 Meta-Plasticity Test:
Tests whether surprise-gated meta-plasticity (low lr when reward EMA is healthy,
high lr when sustained negative reward EMA occurs) resolves the exact
stability-plasticity dilemma discovered in plasticity_bfs_dfs_64.json.

Compares 5 pure regimes on the exact same held-out N=16 seeds (zero sensory-gate hack):
  1. static_none (frozen)
  2. low_fixed (lr=0.02, mod=1.0, decay=0.80) - high stability, zero inversion recovery
  3. high_fixed (lr=0.32, mod=5.0, decay=0.92) - rescues swap/inv, hurts pre/lesion
  4. metaplastic_fixed_mask (surprise-gated lr in [0.015, 0.32], mod=5.0, decay=0.92)
  5. metaplastic_structural (surprise-gated lr + prune/sprout on negative EMA)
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

from lifespan_ablation import (
    birth_from_genome,
    content_addressed_birth_seed,
    food_concentration,
    make_default_template,
    prenatal_wave_pruning,
    quick_evolve_genome,
)


def run_meta_lifespan(
    W_init: np.ndarray,
    W_gap: np.ndarray,
    tpl: Dict[str, np.ndarray],
    seed: int,
    perturbation: str,
    mode: str,
    homeo_target: float = 2.0,
    gain_chem: float = 1.25,
    gain_gap: float = 0.20,
    motor_gain: float = 1.8,
    speed_gain: float = 0.65,
    t_pre: int = 450,
    t_post: int = 800,
    arena_r: float = 1.0,
    food_r: float = 0.14,
    max_ep_steps: int = 120,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    W = W_init.copy().astype(np.float32)
    M = W.shape[0]
    sensory_idx = tpl["sensory_idx"]
    inter_idx = tpl["inter_idx"]
    motor_idx = tpl["motor_idx"]
    coords = tpl["coords"]

    s_left = sensory_idx[coords[sensory_idx, 1] < 0]
    s_right = sensory_idx[coords[sensory_idx, 1] >= 0]
    m_left = motor_idx[coords[motor_idx, 1] < 0]
    m_right = motor_idx[coords[motor_idx, 1] >= 0]

    nz_mask = (np.abs(W) > 0)
    target_edges = int(np.count_nonzero(nz_mask))
    elig = np.zeros((M, M), dtype=np.float32)
    act_corr = np.zeros((M, M), dtype=np.float32)
    lesion_mask = np.ones(M, dtype=np.float32)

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

    px, py, th, fx, fy = spawn_ep()
    sigma_c = 0.62
    prev_c = food_concentration(px, py, fx, fy, sigma_c)
    prev_dist = math.hypot(px - fx, py - fy)
    ep_steps = 0

    h = np.zeros(M, dtype=np.float32)
    rew_base = 0.0
    rew_ema = 0.0
    g_deg = W_gap.sum(axis=1).astype(np.float32) if gain_gap > 0.0 else np.zeros(M, dtype=np.float32)
    swapped = False
    inverted = False
    pre_align: List[float] = []
    post_align: List[float] = []
    pre_foods = 0
    post_foods = 0
    n_rewire = 0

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
        cl = food_concentration(hx - 0.055 * math.sin(th), hy + 0.055 * math.cos(th), fx, fy, sigma_c)
        cr = food_concentration(hx + 0.055 * math.sin(th), hy - 0.055 * math.cos(th), fx, fy, sigma_c)
        cc = food_concentration(hx, hy, fx, fy, sigma_c)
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
        if s_left.size > 0:
            inp[s_left] = np.clip(dc_lr + 0.5 * dc_dt - wall_pen, -2.5, 2.5)
        if s_right.size > 0:
            inp[s_right] = np.clip(-dc_lr + 0.5 * dc_dt - wall_pen, -2.5, 2.5)

        h_prev = h
        chem_in = gain_chem * (W @ h_prev)
        gap_in = gain_gap * (W_gap @ h_prev - g_deg * h_prev) if gain_gap > 0.0 else 0.0
        h = np.tanh(0.55 * h_prev + chem_in + gap_in + 0.9 * inp) * lesion_mask

        ml = float(h[m_left].mean()) if m_left.size > 0 else 0.0
        mr = float(h[m_right].mean()) if m_right.size > 0 else 0.0
        dth = motor_gain * (ml - mr) * 0.24 + float(rng.normal(0.0, 0.04))
        speed = 0.042 * (0.72 + speed_gain * 0.35 * math.tanh(0.5 * (ml + mr)))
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
        reached = (new_dist <= food_r)
        reward = progress + (1.5 if reached else 0.0)
        rew_base = 0.94 * rew_base + 0.06 * reward
        rew_ema = 0.96 * rew_ema + 0.04 * progress

        if mode != "static_none":
            outer = np.outer(h, h_prev)
            if mode == "low_fixed":
                lr_t, mg, ed = 0.02, 1.0, 0.80
            elif mode == "high_fixed":
                lr_t, mg, ed = 0.32, 5.0, 0.92
            elif mode in ("metaplastic_fixed_mask", "metaplastic_structural"):
                # Smooth norepinephrine/dopamine surprise gate driven strictly by reward EMA
                # rew_ema >= 0.05 -> lr ~ 0.015 (protect working circuit)
                # rew_ema <= -0.08 -> lr ~ 0.32 (unlock acute rewiring)
                stress = float(np.clip((0.02 - rew_ema) / 0.10, 0.0, 1.0))
                lr_t = 0.015 + stress * (0.32 - 0.015)
                mg = 1.0 + stress * 4.0
                ed = 0.92
            else:
                raise ValueError(mode)

            mod = (reward - rew_base) * mg
            elig = ed * elig + (1.0 - ed) * outer
            W = np.clip(W + lr_t * mod * elig * nz_mask, -2.0, 2.0)

            if mode == "metaplastic_structural":
                act_corr = 0.96 * act_corr + 0.04 * (outer * float(np.tanh(mod)))
                if (t % 50) == 0 and t > 80 and rew_ema < -0.06:
                    n_swap = max(1, int(round(0.10 * target_edges)))
                    active_idx = np.argwhere(nz_mask)
                    if active_idx.shape[0] > n_swap:
                        weak_order = np.argsort(np.abs(W[nz_mask]))[:n_swap]
                        for wi in weak_order:
                            ri, ci = int(active_idx[wi, 0]), int(active_idx[wi, 1])
                            nz_mask[ri, ci] = False
                            W[ri, ci] = 0.0
                        cand = np.where(~nz_mask, np.abs(act_corr), -1.0)
                        np.fill_diagonal(cand, -1.0)
                        fc = cand.ravel()
                        top_idx = np.argpartition(fc, fc.size - n_swap)[fc.size - n_swap:]
                        for ti in top_idx:
                            ri, ci = divmod(int(ti), M)
                            if ri != ci:
                                nz_mask[ri, ci] = True
                                W[ri, ci] = float((1.0 if act_corr[ri, ci] >= 0 else -1.0) * 0.25)
                        n_rewire += 1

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
            prev_c = food_concentration(px, py, fx, fy, sigma_c)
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
        "n_rewire": float(n_rewire),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-neurons", type=int, default=64)
    ap.add_argument("--n-seeds", type=int, default=16)
    ap.add_argument("--out-json", type=str, default="outputs/metaplasticity_64.json")
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    t0 = time.time()
    tpl = make_default_template(args.n_neurons, seed=args.seed)
    G_A = quick_evolve_genome(tpl, seed=args.seed + 11, n_gens=8, pop_size=10)
    family = []
    for i in range(args.n_seeds):
        _, b_seed = content_addressed_birth_seed(G_A, G_A, f"clonal:{args.seed}:{i}")
        Wc, Wg = birth_from_genome(G_A, tpl, seed=b_seed)
        Wp, _ = prenatal_wave_pruning(
            Wc, tpl, seed=args.seed + 3000 + i,
            wave_lr=G_A.wave_lr, prune_q=G_A.wave_prune_q, homeo_target=G_A.homeo_target,
        )
        family.append((Wp, Wg))

    modes = ["static_none", "low_fixed", "high_fixed", "metaplastic_fixed_mask", "metaplastic_structural"]
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m in modes:
        out[m] = {}
        print(f"\n[{m}]")
        for pert in ["sensor_swap", "polarity_inversion", "lesion"]:
            recs = [
                run_meta_lifespan(
                    Wp, Wg, tpl, seed=args.seed + 90000 + i * 31,
                    perturbation=pert, mode=m,
                    homeo_target=G_A.homeo_target,
                    gain_chem=G_A.gain_chem, gain_gap=G_A.gain_gap,
                    motor_gain=G_A.motor_gain, speed_gain=G_A.speed_gain,
                )
                for i, (Wp, Wg) in enumerate(family)
            ]
            s = {
                "pre_score_mean": float(np.mean([r["pre_score"] for r in recs])),
                "pre_foods_mean": float(np.mean([r["pre_foods"] for r in recs])),
                "post_late_mean": float(np.mean([r["post_late"] for r in recs])),
                "post_late_std": float(np.std([r["post_late"] for r in recs])),
                "post_foods_mean": float(np.mean([r["post_foods"] for r in recs])),
                "post_foods_std": float(np.std([r["post_foods"] for r in recs])),
                "pos_steady_frac": float(np.mean([r["pos_steady"] for r in recs])),
                "rewire_mean": float(np.mean([r["n_rewire"] for r in recs])),
            }
            out[m][pert] = s
            print(
                f"  {pert:20s} | pre={s['pre_score_mean']:+.3f} ({s['pre_foods_mean']:4.1f}f) | "
                f"post_late={s['post_late_mean']:+.3f}+/-{s['post_late_std']:.3f} | "
                f"foods={s['post_foods_mean']:5.2f}+/-{s['post_foods_std']:.2f} | "
                f"pos={100*s['pos_steady_frac']:5.1f}% | rew={s['rewire_mean']:3.1f}"
            )

    report = {
        "meta": {"n_neurons": args.n_neurons, "n_seeds": args.n_seeds, "seed": args.seed, "runtime_sec": round(time.time() - t0, 3)},
        "results": out,
    }
    raw = json.dumps(report, indent=2) + "\n"
    Path(args.out_json).write_text(raw, encoding="utf-8")
    print(f"\nSAVED {args.out_json} ({len(raw)}B, sha256={hashlib.sha256(raw.encode()).hexdigest()}, runtime={report['meta']['runtime_sec']}s)")


if __name__ == "__main__":
    main()
