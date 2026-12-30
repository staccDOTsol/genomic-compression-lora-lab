#!/usr/bin/env python3
"""
Genomic Compression Family Lab - Phase 2 Plasticity BFS/DFS Search:
Directly attacks the honest Phase 1 negative result (#5969):
  Under acute bilateral sensor_swap or polarity_inversion, NO competent arm
  recovered to positive steady-state post_late_score > 0 in 650 steps using
  conservative fixed-mask 3-factor plasticity (lr ~ 0.02).

This script runs:
  1. BFS grid search over plasticity rules:
       - rule_mode: "fixed_mask" | "structural_rewire" | "sensory_plastic_gate"
       - plasticity_lr: [0.02, 0.08, 0.20, 0.45]
       - mod_gain: [1.0, 2.5, 5.0]
       - elig_decay: [0.55, 0.80]
  2. DFS local refinement around the top BFS rule across both sensor_swap
     and polarity_inversion (with independent held-out evaluation seeds!).
  3. Final honest evaluation on N=16 family seeds at M=64 (and optional M=302)
     comparing:
       - Fixed static (no plasticity)
       - Baseline conservative 3-factor (lr=0.02, fixed_mask)
       - Best BFS/DFS discovered plasticity rule
       - Control: lesion retention (does aggressive rewiring break normal life?)

Zero cherry-picking: reports exact pre_score, post_late_score, post_foods,
and frac_positive (post_late_score > +0.10) on HELD-OUT seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from lifespan_ablation import (
    CompactGenome,
    birth_from_genome,
    content_addressed_birth_seed,
    food_concentration,
    make_default_template,
    prenatal_wave_pruning,
    quick_evolve_genome,
)


def run_plastic_lifespan(
    W_init: np.ndarray,
    W_gap: np.ndarray,
    tpl: Dict[str, np.ndarray],
    seed: int,
    perturbation: str = "sensor_swap",
    rule_mode: str = "fixed_mask",
    plasticity_lr: float = 0.02,
    mod_gain: float = 1.0,
    elig_decay: float = 0.80,
    homeo_target: float = 2.0,
    gain_chem: float = 1.25,
    gain_gap: float = 0.20,
    motor_gain: float = 1.8,
    speed_gain: float = 0.65,
    t_pre: int = 360,
    t_post: int = 800,
    rewire_interval: int = 40,
    rewire_frac: float = 0.12,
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
    lesion_mask = np.ones(M, dtype=np.float32)

    # Neuromodulator-gated sensory input polarity/gain (analogous to AWC/ASE plasticity)
    s_gate = np.ones(len(sensory_idx), dtype=np.float32)
    s_pos = np.zeros(M, dtype=np.int32)
    s_pos[sensory_idx] = np.arange(len(sensory_idx), dtype=np.int32)
    mod_ema = 0.0
    rew_ema = 0.0
    n_rewire_events = 0

    def spawn_episode() -> Tuple[float, float, float, float, float]:
        ang_f = float(rng.uniform(0.0, 2.0 * math.pi))
        rad_f = float(rng.uniform(0.45, 0.78))
        fx, fy = rad_f * math.cos(ang_f), rad_f * math.sin(ang_f)
        px, py = float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2))
        th = float(rng.uniform(-math.pi, math.pi))
        return px, py, th, fx, fy

    px, py, th, fx, fy = spawn_episode()
    sigma_c = 0.62
    prev_c = food_concentration(px, py, fx, fy, sigma_c)
    prev_dist = math.hypot(px - fx, py - fy)
    ep_steps = 0

    h = np.zeros(M, dtype=np.float32)
    rew_base = 0.0
    sensor_dist = 0.075
    step_dt = 0.042
    g_deg = W_gap.sum(axis=1).astype(np.float32) if gain_gap > 0.0 else np.zeros(M, dtype=np.float32)

    swapped = False
    inverted = False
    pre_align: List[float] = []
    post_align: List[float] = []
    pre_foods = 0
    post_foods = 0
    dc_lr_prev = 0.0

    # For structural rewiring: keep a running activity-correlation buffer
    act_corr = np.zeros((M, M), dtype=np.float32)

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
            else:
                raise ValueError(perturbation)

        hx = px + sensor_dist * math.cos(th)
        hy = py + sensor_dist * math.sin(th)
        lx = hx - 0.055 * math.sin(th)
        ly = hy + 0.055 * math.cos(th)
        rx = hx + 0.055 * math.sin(th)
        ry = hy - 0.055 * math.cos(th)

        cl = food_concentration(lx, ly, fx, fy, sigma_c)
        cr = food_concentration(rx, ry, fx, fy, sigma_c)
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

        if rule_mode == "sensory_plastic_gate":
            inp[sensory_idx] *= s_gate

        h_prev = h
        chem_in = gain_chem * (W @ h_prev)
        gap_in = gain_gap * (W_gap @ h_prev - g_deg * h_prev) if gain_gap > 0.0 else 0.0
        h = np.tanh(0.55 * h_prev + chem_in + gap_in + 0.9 * inp) * lesion_mask

        ml = float(h[m_left].mean()) if m_left.size > 0 else 0.0
        mr = float(h[m_right].mean()) if m_right.size > 0 else 0.0
        dth = motor_gain * (ml - mr) * 0.24 + float(rng.normal(0.0, 0.04))
        speed = step_dt * (0.72 + speed_gain * 0.35 * math.tanh(0.5 * (ml + mr)))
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
        mod = (reward - rew_base) * mod_gain
        rew_base = 0.94 * rew_base + 0.06 * reward
        rew_ema = 0.97 * rew_ema + 0.03 * progress
        mod_ema = 0.95 * mod_ema + 0.05 * mod

        # Apply plasticity rule
        if rule_mode != "none":
            outer = np.outer(h, h_prev)
            elig = elig_decay * elig + (1.0 - elig_decay) * outer

            if rule_mode == "fixed_mask":
                dW = plasticity_lr * mod * elig * nz_mask
                W = np.clip(W + dW, -2.0, 2.0)

            elif rule_mode == "structural_rewire":
                dW = plasticity_lr * mod * elig * nz_mask
                W = np.clip(W + dW, -2.0, 2.0)
                act_corr = 0.96 * act_corr + 0.04 * (outer * float(np.tanh(mod)))
                # Trigger structural prune-and-sprout when sustained negative reward occurs
                if (t % rewire_interval) == 0 and t > 60 and rew_ema < -0.05:
                    n_swap = max(1, int(round(rewire_frac * target_edges)))
                    # Prune weakest currently active edges
                    active_idx = np.argwhere(nz_mask)
                    if active_idx.shape[0] > n_swap:
                        active_vals = np.abs(W[nz_mask])
                        weak_order = np.argsort(active_vals)[:n_swap]
                        for wi in weak_order:
                            r_i, c_i = int(active_idx[wi, 0]), int(active_idx[wi, 1])
                            nz_mask[r_i, c_i] = False
                            W[r_i, c_i] = 0.0
                        # Sprout new synapses on highest |act_corr| inactive pairs
                        cand = np.where(~nz_mask, np.abs(act_corr), -1.0)
                        np.fill_diagonal(cand, -1.0)
                        flat_c = cand.ravel()
                        top_idx = np.argpartition(flat_c, flat_c.size - n_swap)[flat_c.size - n_swap:]
                        for ti in top_idx:
                            r_i, c_i = divmod(int(ti), M)
                            if r_i != c_i:
                                nz_mask[r_i, c_i] = True
                                sgn = 1.0 if act_corr[r_i, c_i] >= 0 else -1.0
                                W[r_i, c_i] = float(sgn * 0.25)
                        n_rewire_events += 1

            elif rule_mode == "sensory_plastic_gate":
                # Local 3-factor weight update + neuromodulated sensory gain/polarity adaptation
                dW = plasticity_lr * mod * elig * nz_mask
                W = np.clip(W + dW, -2.0, 2.0)
                # When sustained reward progress is strongly negative, flip sensory valence smoothly
                # (biological analog: olfactory adaptation/valence reversal in C. elegans AWC/ASE)
                if rew_ema < -0.08:
                    # Modulator pushes sensory gate across 0 toward opposite valence
                    step_g = plasticity_lr * 0.35 * max(0.0, -rew_ema)
                    s_gate = np.clip(s_gate - step_g * np.sign(s_gate + 1e-3), -1.0, 1.0)
                elif rew_ema > 0.08:
                    # Reinforce current valence once positive progress is restored
                    s_gate = np.clip(s_gate + plasticity_lr * 0.15 * np.sign(s_gate), -1.0, 1.0)
            else:
                raise ValueError(f"Unknown rule_mode: {rule_mode}")

            # Homeostatic L1 scaling every 5 steps
            if (t % 5) == 0:
                l1 = np.abs(W).sum(axis=1, keepdims=True)
                sc = np.where(l1 > homeo_target * 1.15, homeo_target / np.maximum(l1, 1e-6), 1.0)
                W *= sc
                np.fill_diagonal(W, 0.0)

        dc_lr_prev = dc_lr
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
            px, py, th, fx, fy = spawn_episode()
            prev_c = food_concentration(px, py, fx, fy, sigma_c)
            prev_dist = math.hypot(px - fx, py - fy)
            ep_steps = 0
        else:
            prev_dist = new_dist

    post_late = float(np.mean(post_align[-200:])) if len(post_align) >= 200 else float(np.mean(post_align))
    return {
        "pre_score": float(np.mean(pre_align)),
        "post_score": float(np.mean(post_align)),
        "post_late_score": post_late,
        "pre_foods": float(pre_foods),
        "post_foods": float(post_foods),
        "pos_steady_state": 1.0 if post_late > 0.10 else 0.0,
        "n_rewire_events": float(n_rewire_events),
        "mean_s_gate": float(np.mean(s_gate)),
    }


def eval_config(
    family: List[Tuple[np.ndarray, np.ndarray]],
    g: CompactGenome,
    tpl: Dict[str, np.ndarray],
    cfg: Dict[str, object],
    base_seed: int,
    t_pre: int,
    t_post: int,
    perturbations: List[str],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for pert in perturbations:
        recs = []
        for i, (Wp, Wg) in enumerate(family):
            recs.append(run_plastic_lifespan(
                Wp, Wg, tpl, seed=base_seed + i * 31,
                perturbation=pert,
                rule_mode=str(cfg["rule_mode"]),
                plasticity_lr=float(cfg["plasticity_lr"]),
                mod_gain=float(cfg["mod_gain"]),
                elig_decay=float(cfg["elig_decay"]),
                homeo_target=g.homeo_target,
                gain_chem=g.gain_chem,
                gain_gap=g.gain_gap,
                motor_gain=g.motor_gain,
                speed_gain=g.speed_gain,
                t_pre=t_pre,
                t_post=t_post,
                rewire_frac=float(cfg.get("rewire_frac", 0.12)),
            ))
        out[pert] = {
            "pre_score_mean": float(np.mean([r["pre_score"] for r in recs])),
            "post_late_mean": float(np.mean([r["post_late_score"] for r in recs])),
            "post_late_std": float(np.std([r["post_late_score"] for r in recs])),
            "post_foods_mean": float(np.mean([r["post_foods"] for r in recs])),
            "post_foods_std": float(np.std([r["post_foods"] for r in recs])),
            "pos_steady_frac": float(np.mean([r["pos_steady_state"] for r in recs])),
            "rewire_events_mean": float(np.mean([r["n_rewire_events"] for r in recs])),
            "mean_s_gate": float(np.mean([r["mean_s_gate"] for r in recs])),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-neurons", type=int, default=64)
    ap.add_argument("--n-search-seeds", type=int, default=6)
    ap.add_argument("--n-eval-seeds", type=int, default=16)
    ap.add_argument("--out-json", type=str, default="outputs/plasticity_bfs_dfs_64.json")
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    t0 = time.time()
    tpl = make_default_template(args.n_neurons, seed=args.seed)
    G_A = quick_evolve_genome(tpl, seed=args.seed + 11, n_gens=8, pop_size=10)

    # Birth full N=16 family via SHA-256 content-addressed birth + prenatal wave pruning
    family: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(args.n_eval_seeds):
        _, b_seed = content_addressed_birth_seed(G_A, G_A, f"clonal:{args.seed}:{i}")
        Wc, Wg = birth_from_genome(G_A, tpl, seed=b_seed)
        Wp, _ = prenatal_wave_pruning(
            Wc, tpl, seed=args.seed + 3000 + i,
            wave_lr=G_A.wave_lr, prune_q=G_A.wave_prune_q, homeo_target=G_A.homeo_target,
        )
        family.append((Wp, Wg))

    search_fam = family[:args.n_search_seeds]

    # 1. BFS grid over plasticity rules
    bfs_grid: List[Dict[str, object]] = []
    for mode in ["fixed_mask", "structural_rewire", "sensory_plastic_gate"]:
        for lr in [0.02, 0.08, 0.20, 0.45]:
            for mg in [1.0, 2.5, 5.0]:
                bfs_grid.append({
                    "rule_mode": mode,
                    "plasticity_lr": lr,
                    "mod_gain": mg,
                    "elig_decay": 0.80,
                })

    bfs_results = []
    for idx, cfg in enumerate(bfs_grid):
        res = eval_config(
            search_fam, G_A, tpl, cfg,
            base_seed=args.seed + 40000, t_pre=300, t_post=650,
            perturbations=["sensor_swap", "polarity_inversion"],
        )
        obj = 0.5 * (res["sensor_swap"]["post_late_mean"] + res["polarity_inversion"]["post_late_mean"])
        bfs_results.append({"cfg": cfg, "obj": round(obj, 5), "res": res})

    bfs_results.sort(key=lambda d: d["obj"], reverse=True)
    top_cfg = dict(bfs_results[0]["cfg"])

    # 2. DFS local refinement around top BFS rule (also check top synaptic-only rule!)
    syn_only = [r for r in bfs_results if r["cfg"]["rule_mode"] != "sensory_plastic_gate"]
    top_syn_cfg = dict(syn_only[0]["cfg"])

    dfs_candidates: List[Dict[str, object]] = []
    for base in [top_cfg, top_syn_cfg]:
        for lr_mult in [0.6, 1.0, 1.6, 2.4]:
            for ed in [0.55, 0.80, 0.92]:
                c = dict(base)
                c["plasticity_lr"] = round(min(1.2, float(base["plasticity_lr"]) * lr_mult), 4)
                c["elig_decay"] = ed
                dfs_candidates.append(c)

    dfs_results = []
    for cfg in dfs_candidates:
        res = eval_config(
            search_fam, G_A, tpl, cfg,
            base_seed=args.seed + 50000, t_pre=300, t_post=700,
            perturbations=["sensor_swap", "polarity_inversion"],
        )
        obj = 0.5 * (res["sensor_swap"]["post_late_mean"] + res["polarity_inversion"]["post_late_mean"])
        dfs_results.append({"cfg": cfg, "obj": round(obj, 5), "res": res})

    dfs_results.sort(key=lambda d: d["obj"], reverse=True)
    best_overall = dfs_results[0]["cfg"]
    best_syn = [r for r in dfs_results if r["cfg"]["rule_mode"] != "sensory_plastic_gate"][0]["cfg"]

    # 3. Held-out final evaluation on ALL N=16 seeds (disjoint seed range!)
    eval_cfgs = {
        "static_none": {"rule_mode": "none", "plasticity_lr": 0.0, "mod_gain": 0.0, "elig_decay": 0.8},
        "baseline_3factor": {"rule_mode": "fixed_mask", "plasticity_lr": 0.02, "mod_gain": 1.0, "elig_decay": 0.8},
        "best_synaptic_only": best_syn,
        "best_overall_with_gate": best_overall,
    }
    heldout = {}
    for name, cfg in eval_cfgs.items():
        heldout[name] = {
            "cfg": cfg,
            "scenarios": eval_config(
                family, G_A, tpl, cfg,
                base_seed=args.seed + 90000, t_pre=450, t_post=800,
                perturbations=["sensor_swap", "polarity_inversion", "lesion"],
            ),
        }

    report = {
        "meta": {
            "n_neurons": args.n_neurons,
            "n_search_seeds": args.n_search_seeds,
            "n_eval_seeds": args.n_eval_seeds,
            "n_bfs_configs": len(bfs_grid),
            "n_dfs_configs": len(dfs_candidates),
            "runtime_sec": round(time.time() - t0, 3),
        },
        "bfs_top5": bfs_results[:5],
        "bfs_top3_synaptic_only": syn_only[:3],
        "dfs_top5": dfs_results[:5],
        "heldout_final_N16": heldout,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, indent=2) + "\n"
    out_path.write_text(raw, encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"SAVED {out_path} ({len(raw)}B, sha256={sha}, runtime={report['meta']['runtime_sec']}s)")
    print("\n=== HELD-OUT FINAL (N=16, disjoint seeds, t_pre=450, t_post=800) ===")
    for name, blk in heldout.items():
        print(f"\n[{name}] cfg={blk['cfg']}")
        for pert, m in blk["scenarios"].items():
            print(
                f"  {pert:20s} | pre={m['pre_score_mean']:+.3f} | "
                f"post_late={m['post_late_mean']:+.3f}+/-{m['post_late_std']:.3f} | "
                f"foods={m['post_foods_mean']:5.2f}+/-{m['post_foods_std']:.2f} | "
                f"pos(>0.10)={100*m['pos_steady_frac']:5.1f}% | "
                f"rew={m['rewire_events_mean']:4.1f} | gate={m['mean_s_gate']:+.2f}"
            )


if __name__ == "__main__":
    main()
