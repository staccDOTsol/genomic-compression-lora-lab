#!/usr/bin/env python3
"""
Genomic Compression Family Lab - Part 3 + Arm (F):
Embodied 2D chemotaxis + locomotion physics loop with mid-life perturbation
and honest 6-arm lifespan ablation:

  (A) Flat direct-trained static weights (zero prenatal waves, zero live rewire)
  (B) Random init + live 3-factor rewiring (eligibility * neuromodulator + homeostasis)
  (C) Genomic plant (family init) ONLY
  (D) Genomic plant + prenatal spontaneous-wave pruning
  (E) Full 3-stage clonal: genomic plant + prenatal wave pruning + live 3-factor rewiring
  (F) Diploid sexual recombination: two distinct <10 KB parent genomes (G_A, G_B),
      multi-generation crossover + low mutation, prenatal wave pruning + live 3-factor rewiring

Also tests novel-environment transfer (shifted gradient + distractor peak).
Reports honest mean +/- std across N >= 16 family seeds, exact compression ratios
(per_parent_bytes AND pair_bytes for Arm F), censored recovery steps + recovery
fractions, and zero cherry-picking.

Zero external dependencies beyond numpy (stdlib json/argparse/time/hashlib/pathlib).
Run heavy sweeps on holosol-lt-1 / us1 / eu1 with nice -n 19.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Compact <10 KB developmental genome (used for Arm F and standalone fallback)
# ---------------------------------------------------------------------------

@dataclass
class CompactGenome:
    """
    Low-rank receptor/ligand + spatial/lineage gradient developmental genome.
    Total packed float16 size << 10 KB even for M = 302 neurons.
    """
    rank: int
    n_types: int
    receptor: np.ndarray        # (n_types, rank)
    ligand: np.ndarray          # (n_types, rank)
    type_bias: np.ndarray       # (n_types, n_types)
    gap_affinity: np.ndarray    # (n_types, rank)
    spatial_scale: float        # distance decay for wiring
    dev_noise_std: float        # developmental noise per birth seed
    wave_prune_q: float         # quantile threshold for prenatal pruning
    wave_lr: float              # prenatal Hebbian/STDP rate
    plasticity_lr: float        # online 3-factor learning rate
    homeo_target: float         # target L1 incoming synaptic norm
    gain_chem: float            # chemical synapse drive gain
    gain_gap: float             # gap junction coupling gain
    motor_gain: float           # turn readout gain
    speed_gain: float           # forward speed modulation gain
    # Compact gene vector for crossover/mutation (excludes fixed discrete dims)

    def to_vector(self) -> np.ndarray:
        return np.concatenate([
            self.receptor.ravel(),
            self.ligand.ravel(),
            self.type_bias.ravel(),
            self.gap_affinity.ravel(),
            np.array([
                self.spatial_scale,
                self.dev_noise_std,
                self.wave_prune_q,
                self.wave_lr,
                self.plasticity_lr,
                self.homeo_target,
                self.gain_chem,
                self.gain_gap,
                self.motor_gain,
                self.speed_gain,
            ], dtype=np.float32),
        ]).astype(np.float32)

    @classmethod
    def from_vector(cls, vec: np.ndarray, rank: int, n_types: int) -> "CompactGenome":
        idx = 0
        s = n_types * rank
        receptor = vec[idx:idx + s].reshape(n_types, rank).copy()
        idx += s
        ligand = vec[idx:idx + s].reshape(n_types, rank).copy()
        idx += s
        s2 = n_types * n_types
        type_bias = vec[idx:idx + s2].reshape(n_types, n_types).copy()
        idx += s2
        gap_affinity = vec[idx:idx + s].reshape(n_types, rank).copy()
        idx += s
        scalars = vec[idx:idx + 10]
        return cls(
            rank=rank,
            n_types=n_types,
            receptor=receptor,
            ligand=ligand,
            type_bias=type_bias,
            gap_affinity=gap_affinity,
            spatial_scale=float(np.clip(scalars[0], 0.15, 2.5)),
            dev_noise_std=float(np.clip(scalars[1], 0.01, 0.35)),
            wave_prune_q=float(np.clip(scalars[2], 0.10, 0.70)),
            wave_lr=float(np.clip(scalars[3], 0.002, 0.08)),
            plasticity_lr=float(np.clip(scalars[4], 0.001, 0.06)),
            homeo_target=float(np.clip(scalars[5], 0.5, 4.0)),
            gain_chem=float(np.clip(scalars[6], 0.3, 3.0)),
            gain_gap=float(np.clip(scalars[7], 0.0, 1.5)),
            motor_gain=float(np.clip(scalars[8], 0.2, 4.0)),
            speed_gain=float(np.clip(scalars[9], 0.1, 2.0)),
        )

    def byte_size_f16(self) -> int:
        # float16 packed genes + 8-byte header (rank, n_types)
        return 8 + 2 * int(self.to_vector().size)

    def byte_size_f32(self) -> int:
        return 8 + 4 * int(self.to_vector().size)

    def pack_f16(self) -> bytes:
        header = int(self.rank).to_bytes(4, "little") + int(self.n_types).to_bytes(4, "little")
        return header + self.to_vector().astype(np.float16).tobytes()


def content_addressed_birth_seed(ga: CompactGenome, gb: CompactGenome, dev_salt: str) -> Tuple[str, int]:
    """SHA-256 content-addressed birth: SHA-256(pack_f16(G_A) || pack_f16(G_B) || dev_salt)."""
    h = hashlib.sha256()
    h.update(ga.pack_f16())
    h.update(gb.pack_f16())
    h.update(dev_salt.encode("utf-8"))
    digest = h.hexdigest()
    seed = int.from_bytes(bytes.fromhex(digest[:16]), "little")
    return digest, seed


def factor_crossover_genomes(
    ga: CompactGenome,
    gb: CompactGenome,
    seed: int,
    mut_std: float = 0.05,
) -> CompactGenome:
    """
    Paired rank-1 mode crossover ('genetic LoRA'): for each rank index k,
    inherits the entire co-adapted pair (ligand[:, k], receptor[:, k]) jointly
    from either parent A or B, preserving rank-1 outer products u_k v_k^T.
    """
    rng = np.random.default_rng(seed)
    r = ga.rank
    col_mask = rng.random(r) < 0.5
    rec = np.where(col_mask[None, :], ga.receptor, gb.receptor).astype(np.float32)
    lig = np.where(col_mask[None, :], ga.ligand, gb.ligand).astype(np.float32)
    gap = np.where(col_mask[None, :], ga.gap_affinity, gb.gap_affinity).astype(np.float32)
    tb_mask = rng.random(ga.type_bias.shape) < 0.5
    tb = np.where(tb_mask, ga.type_bias, gb.type_bias).astype(np.float32)
    child = CompactGenome(
        rank=r,
        n_types=ga.n_types,
        receptor=rec,
        ligand=lig,
        type_bias=tb,
        gap_affinity=gap,
        spatial_scale=ga.spatial_scale if rng.random() < 0.5 else gb.spatial_scale,
        dev_noise_std=ga.dev_noise_std if rng.random() < 0.5 else gb.dev_noise_std,
        wave_prune_q=ga.wave_prune_q if rng.random() < 0.5 else gb.wave_prune_q,
        wave_lr=ga.wave_lr if rng.random() < 0.5 else gb.wave_lr,
        plasticity_lr=ga.plasticity_lr if rng.random() < 0.5 else gb.plasticity_lr,
        homeo_target=ga.homeo_target if rng.random() < 0.5 else gb.homeo_target,
        gain_chem=ga.gain_chem if rng.random() < 0.5 else gb.gain_chem,
        gain_gap=ga.gain_gap if rng.random() < 0.5 else gb.gain_gap,
        motor_gain=ga.motor_gain if rng.random() < 0.5 else gb.motor_gain,
        speed_gain=ga.speed_gain if rng.random() < 0.5 else gb.speed_gain,
    )
    vec = child.to_vector() + rng.normal(0.0, mut_std, size=child.to_vector().size).astype(np.float32)
    return CompactGenome.from_vector(vec, r, ga.n_types)


def make_default_template(n_neurons: int, seed: int = 0) -> Dict[str, np.ndarray]:
    """
    Create a structured C. elegans-inspired sensor-inter-motor template:
      - 0: Sensory (bilateral left/right chemical + temporal + mechano)
      - 1: Interneuron (excitatory)
      - 2: Interneuron (inhibitory)
      - 3: Motor left/right/forward/reverse
    """
    rng = np.random.default_rng(seed)
    n_s = max(8, int(round(0.24 * n_neurons)))
    n_m = max(6, int(round(0.22 * n_neurons)))
    n_i = n_neurons - n_s - n_m
    n_ie = int(round(0.75 * n_i))

    cell_types = np.zeros(n_neurons, dtype=np.int32)
    cell_types[:n_s] = 0
    cell_types[n_s:n_s + n_ie] = 1
    cell_types[n_s + n_ie:n_s + n_i] = 2
    cell_types[n_s + n_i:] = 3

    e_i_sign = np.ones(n_neurons, dtype=np.float32)
    e_i_sign[cell_types == 2] = -1.0

    # Anterior-posterior (AP) + left-right (LR) coordinates in [0, 1] x [-1, 1]
    ap = np.zeros(n_neurons, dtype=np.float32)
    lr = np.zeros(n_neurons, dtype=np.float32)
    ap[:n_s] = np.linspace(0.0, 0.25, n_s)
    ap[n_s:n_s + n_i] = np.linspace(0.20, 0.70, n_i)
    ap[n_s + n_i:] = np.linspace(0.60, 1.00, n_m)
    # Strict bilateral alternation so left/right pathways exist
    lr[:] = np.where((np.arange(n_neurons) % 2) == 0, -0.7, 0.7).astype(np.float32)
    lr += rng.normal(0.0, 0.08, size=n_neurons).astype(np.float32)
    coords = np.stack([ap, lr], axis=1)

    sensory_idx = np.arange(0, n_s, dtype=np.int32)
    inter_idx = np.arange(n_s, n_s + n_i, dtype=np.int32)
    motor_idx = np.arange(n_s + n_i, n_neurons, dtype=np.int32)
    return {
        "cell_types": cell_types,
        "e_i_sign": e_i_sign,
        "coords": coords,
        "sensory_idx": sensory_idx,
        "inter_idx": inter_idx,
        "motor_idx": motor_idx,
    }


def make_random_genome(rank: int = 6, n_types: int = 4, seed: int = 1) -> CompactGenome:
    rng = np.random.default_rng(seed)
    type_bias = np.array([
        [0.0,  0.8,  0.5,  0.3],
        [0.1,  0.4,  0.5,  0.9],
        [0.1, -0.3, -0.2, -0.6],
        [0.0,  0.2,  0.2,  0.1],
    ], dtype=np.float32)[:n_types, :n_types]
    if type_bias.shape != (n_types, n_types):
        pad = np.zeros((n_types, n_types), dtype=np.float32)
        h, w = type_bias.shape
        pad[:h, :w] = type_bias
        type_bias = pad
    return CompactGenome(
        rank=rank,
        n_types=n_types,
        receptor=rng.normal(0.0, 0.65, size=(n_types, rank)).astype(np.float32),
        ligand=rng.normal(0.0, 0.65, size=(n_types, rank)).astype(np.float32),
        type_bias=type_bias + rng.normal(0.0, 0.15, size=(n_types, n_types)).astype(np.float32),
        gap_affinity=rng.normal(0.0, 0.5, size=(n_types, rank)).astype(np.float32),
        spatial_scale=float(rng.uniform(0.35, 0.85)),
        dev_noise_std=float(rng.uniform(0.06, 0.16)),
        wave_prune_q=float(rng.uniform(0.25, 0.45)),
        wave_lr=float(rng.uniform(0.015, 0.04)),
        plasticity_lr=float(rng.uniform(0.012, 0.032)),
        homeo_target=float(rng.uniform(1.4, 2.6)),
        gain_chem=float(rng.uniform(0.9, 1.8)),
        gain_gap=float(rng.uniform(0.1, 0.5)),
        motor_gain=float(rng.uniform(1.0, 2.2)),
        speed_gain=float(rng.uniform(0.4, 1.0)),
    )


def birth_from_genome(
    genome: CompactGenome,
    tpl: Dict[str, np.ndarray],
    seed: int,
    target_density: float = 0.085,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Develop (W_chem, W_gap) from a compact genome + developmental noise seed.
    Respects bilateral LR polarity tendency and Dale's law e_i_sign.
    """
    rng = np.random.default_rng(seed)
    cell_types = tpl["cell_types"]
    e_i_sign = tpl["e_i_sign"]
    coords = tpl["coords"]
    M = len(cell_types)

    # Low-rank affinity: ligand(pre) @ receptor(post)^T + type_bias
    rec = genome.receptor[cell_types]      # (M, r)
    lig = genome.ligand[cell_types]        # (M, r)
    aff = (lig @ rec.T) / math.sqrt(max(1, genome.rank))
    aff += genome.type_bias[np.ix_(cell_types, cell_types)]

    # Spatial + bilateral ipsilateral preference
    diff_ap = coords[:, 0:1] - coords[None, :, 0]
    diff_lr = coords[:, 1:2] - coords[None, :, 1]
    dist2 = (diff_ap ** 2) + 0.35 * (diff_lr ** 2)
    spatial = np.exp(-dist2 / (2.0 * max(0.05, genome.spatial_scale) ** 2))

    # Bilateral logit keeps left-sensory -> left-motor & right-sensory -> right-motor distinguishable
    same_side = np.tanh(coords[:, 1:2] * coords[None, :, 1])  # +1 same, -1 opp
    logits = aff * spatial + 0.45 * same_side + rng.normal(0.0, genome.dev_noise_std, size=(M, M)).astype(np.float32)
    np.fill_diagonal(logits, -1e9)

    # Sparse top-k wiring matching C. elegans-like density
    k_keep = max(M, int(round(target_density * M * M)))
    flat = logits.ravel()
    thresh = np.partition(flat, flat.size - k_keep)[flat.size - k_keep]
    mask = (logits >= thresh)
    np.fill_diagonal(mask, False)

    # Positive magnitude scaled by e_i_sign of presynaptic neuron (Dale's law)
    mag = np.maximum(0.05, np.log1p(np.exp(logits - np.median(logits[mask]))))
    W_chem = (mag * mask).astype(np.float32)
    # Row-normalize incoming/outgoing gently before sign
    row_sum = W_chem.sum(axis=1, keepdims=True) + 1e-6
    W_chem = W_chem / row_sum * (genome.homeo_target * 0.65)
    W_chem = W_chem * e_i_sign[None, :]  # presynaptic sign on columns (W @ x)

    # Gap junctions (symmetric, sparse, local)
    gap_f = genome.gap_affinity[cell_types]
    gap_logits = (gap_f @ gap_f.T) / math.sqrt(max(1, genome.rank))
    gap_logits = 0.5 * (gap_logits + gap_logits.T) * spatial
    gap_logits += rng.normal(0.0, genome.dev_noise_std * 0.5, size=(M, M)).astype(np.float32)
    gap_logits = 0.5 * (gap_logits + gap_logits.T)
    np.fill_diagonal(gap_logits, -1e9)
    k_gap = max(M // 2, int(round(0.025 * M * M)))
    g_flat = gap_logits.ravel()
    g_thresh = np.partition(g_flat, g_flat.size - k_gap)[g_flat.size - k_gap]
    g_mask = (gap_logits >= g_thresh)
    g_mask = np.logical_or(g_mask, g_mask.T)
    np.fill_diagonal(g_mask, False)
    W_gap = (g_mask.astype(np.float32) * 0.08).astype(np.float32)
    return W_chem, W_gap


def crossover_genomes(
    ga: CompactGenome,
    gb: CompactGenome,
    seed: int,
    mut_std: float = 0.06,
) -> CompactGenome:
    """Uniform gene-level crossover between two distinct parent genomes + low Gaussian mutation."""
    rng = np.random.default_rng(seed)
    va = ga.to_vector()
    vb = gb.to_vector()
    mask = rng.random(va.size) < 0.5
    vc = np.where(mask, va, vb).astype(np.float32)
    vc += rng.normal(0.0, mut_std, size=vc.size).astype(np.float32)
    return CompactGenome.from_vector(vc, ga.rank, ga.n_types)


def load_external_family(npz_path: Path) -> Optional[Dict[str, np.ndarray]]:
    """Load genome_family.npz produced by Parts 1+2 if available and compatible."""
    if not npz_path.exists():
        return None
    data = np.load(npz_path, allow_pickle=False)
    required = {"W_chem", "sensory_idx", "motor_idx"}
    if not required.issubset(set(data.files)):
        return None
    return {k: data[k] for k in data.files}


# ---------------------------------------------------------------------------
# Prenatal spontaneous-wave pruning (Stage 2)
# ---------------------------------------------------------------------------

def prenatal_wave_pruning(
    W_chem: np.ndarray,
    tpl: Dict[str, np.ndarray],
    seed: int,
    wave_steps: int = 80,
    wave_lr: float = 0.025,
    prune_q: float = 0.30,
    homeo_target: float = 2.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Simulate traveling spontaneous waves across AP x LR body coordinates BEFORE birth.
    Strengthens co-active pathways (Hebbian/STDP-like), prunes weak bottom quantile,
    and applies homeostatic incoming L1 norm scaling while preserving Dale's law signs.
    """
    rng = np.random.default_rng(seed)
    W = W_chem.copy().astype(np.float32)
    M = W.shape[0]
    coords = tpl["coords"]
    e_i_sign = tpl["e_i_sign"]
    orig_nz = int(np.count_nonzero(W))
    sign_mask = np.sign(W)
    nz_mask = (np.abs(W) > 0)

    x = np.zeros(M, dtype=np.float32)
    corr = np.zeros((M, M), dtype=np.float32)

    for t in range(wave_steps):
        # Traveling anterior -> posterior wave on one side at a time (spontaneous L/R)
        side = -0.7 if ((t // 16) % 2 == 0) else 0.7
        center_ap = (t % 16) / 15.0
        wave = np.exp(
            -((coords[:, 0] - center_ap) ** 2) / 0.06
            - ((coords[:, 1] - side) ** 2) / 0.25
        ).astype(np.float32)
        wave += rng.normal(0.0, 0.08, size=M).astype(np.float32)
        x_prev = x.copy()
        x = np.tanh(0.45 * (W @ x_prev) + 0.85 * wave).astype(np.float32)
        # STDP-like causal correlation: post(t) * pre(t-1)
        corr += np.outer(x, x_prev)

    corr /= float(max(1, wave_steps))
    # Update magnitudes on existing structural mask
    mag = np.abs(W)
    delta = wave_lr * corr * (sign_mask != 0)
    # Only reinforce connections aligned with sign; gently decay mismatched
    mag = np.maximum(0.0, mag + np.where(sign_mask >= 0, delta, -delta))

    # Prune bottom prune_q quantile of active edges
    active_vals = mag[nz_mask]
    if active_vals.size > 0:
        cut = float(np.quantile(active_vals, prune_q))
        keep = (mag >= cut) & nz_mask
        mag = np.where(keep, mag, 0.0)

    # Homeostatic incoming L1 scaling per neuron
    row_l1 = mag.sum(axis=1, keepdims=True)
    scale = np.where(row_l1 > 1e-6, homeo_target / np.maximum(row_l1, 1e-6), 0.0)
    mag = mag * scale
    W_out = (mag * np.where(sign_mask != 0, sign_mask, e_i_sign[None, :])).astype(np.float32)
    np.fill_diagonal(W_out, 0.0)
    pruned_nz = int(np.count_nonzero(W_out))
    return W_out, {
        "orig_edges": float(orig_nz),
        "pruned_edges": float(pruned_nz),
        "prune_frac": float(1.0 - pruned_nz / max(1, orig_nz)),
    }


# ---------------------------------------------------------------------------
# Embodied 2D chemotaxis + locomotion environment
# ---------------------------------------------------------------------------

def food_concentration(
    x: float,
    y: float,
    food_x: float,
    food_y: float,
    sigma: float = 0.55,
    distractor: Optional[Tuple[float, float, float]] = None,
) -> float:
    d2 = (x - food_x) ** 2 + (y - food_y) ** 2
    c = math.exp(-d2 / (2.0 * sigma * sigma))
    if distractor is not None:
        dx, dy, amp = distractor
        c += amp * math.exp(-((x - dx) ** 2 + (y - dy) ** 2) / (2.0 * 0.40 * 0.40))
    return c


def run_lifespan(
    W_init: np.ndarray,
    W_gap: np.ndarray,
    tpl: Dict[str, np.ndarray],
    seed: int,
    perturbation: str = "sensor_swap",
    live_rewire: bool = False,
    plasticity_lr: float = 0.02,
    homeo_target: float = 2.0,
    gain_chem: float = 1.25,
    gain_gap: float = 0.20,
    motor_gain: float = 1.8,
    speed_gain: float = 0.65,
    t_pre: int = 450,
    t_post: int = 650,
    novel_env: bool = False,
    arena_r: float = 1.0,
    food_r: float = 0.14,
    max_ep_steps: int = 120,
) -> Dict[str, float]:
    """
    Simulate an embodied 2D worm with bilateral chemical sensors (left/right),
    temporal concentration derivative sensor, and wall mechanosensors.

    Perturbations applied at step t == t_pre:
      - "sensor_swap": swap left/right sensory channels
      - "polarity_inversion": invert chemical gradient polarity (attraction <-> repulsion)
      - "lesion": permanently silence 20% of interneurons (fixed deterministic mask)
    """
    rng = np.random.default_rng(seed)
    W = W_init.copy().astype(np.float32)
    M = W.shape[0]
    sensory_idx = tpl["sensory_idx"]
    inter_idx = tpl["inter_idx"]
    motor_idx = tpl["motor_idx"]

    # Split sensory/motor neurons symmetrically by LR coordinate
    coords = tpl["coords"]
    s_left = sensory_idx[coords[sensory_idx, 1] < 0]
    s_right = sensory_idx[coords[sensory_idx, 1] >= 0]
    m_left = motor_idx[coords[motor_idx, 1] < 0]
    m_right = motor_idx[coords[motor_idx, 1] >= 0]

    # Active structural mask for online 3-factor rewiring (keeps sparse graph topology)
    e_i_sign = tpl["e_i_sign"]
    row_sign = np.sign(W)
    nz_mask = (np.abs(W) > 0)
    # Allow limited sprouting on weak/zero edges only if live_rewire is on
    if live_rewire:
        elig = np.zeros((M, M), dtype=np.float32)
    lesion_mask = np.ones(M, dtype=np.float32)

    # Environment state
    def spawn_episode() -> Tuple[float, float, float, float, float, Optional[Tuple[float, float, float]]]:
        ang_f = float(rng.uniform(0.0, 2.0 * math.pi))
        rad_f = float(rng.uniform(0.45, 0.78))
        fx, fy = rad_f * math.cos(ang_f), rad_f * math.sin(ang_f)
        px, py = float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2))
        th = float(rng.uniform(-math.pi, math.pi))
        dist_p = None
        if novel_env:
            ang_d = ang_f + float(rng.uniform(1.8, 4.4))
            dist_p = (0.62 * math.cos(ang_d), 0.62 * math.sin(ang_d), 0.55)
        return px, py, th, fx, fy, dist_p

    px, py, th, fx, fy, distractor = spawn_episode()
    sigma_c = 0.42 if novel_env else 0.62
    prev_c = food_concentration(px, py, fx, fy, sigma_c, distractor)
    prev_dist = math.hypot(px - fx, py - fy)
    ep_steps = 0

    h = np.zeros(M, dtype=np.float32)
    rew_base = 0.0
    total_steps = t_pre + t_post
    sensor_dist = 0.075
    step_dt = 0.042

    pre_foods = 0
    post_foods = 0
    pre_food_steps: List[int] = []
    post_food_steps: List[int] = []
    pre_align: List[float] = []
    post_align: List[float] = []

    # Perturbation flags
    swapped = False
    inverted = False
    lesioned = False

    # Pre-perturbation rolling alignment for recovery definition
    win = 45
    post_hist: List[float] = []
    recovery_step: Optional[int] = None
    recovery_abs025: Optional[int] = None
    pre_target = 0.0

    # Pre-compute constant Laplacian for gap junctions
    if gain_gap > 0.0:
        g_deg = W_gap.sum(axis=1).astype(np.float32)
    else:
        g_deg = np.zeros(M, dtype=np.float32)

    for t in range(total_steps):
        if t == t_pre:
            pre_target = float(np.mean(pre_align[-120:])) if pre_align else 0.0
            if perturbation == "sensor_swap":
                swapped = True
            elif perturbation == "polarity_inversion":
                inverted = True
            elif perturbation == "lesion":
                lesioned = True
                n_les = max(1, int(round(0.20 * len(inter_idx))))
                dead = rng.choice(inter_idx, size=n_les, replace=False)
                lesion_mask[dead] = 0.0
            else:
                raise ValueError(f"Unknown perturbation: {perturbation}")

        # Bilateral chemical sensor positions (head +/- lateral offset)
        hx = px + sensor_dist * math.cos(th)
        hy = py + sensor_dist * math.sin(th)
        lx = hx - 0.055 * math.sin(th)
        ly = hy + 0.055 * math.cos(th)
        rx = hx + 0.055 * math.sin(th)
        ry = hy - 0.055 * math.cos(th)

        cl = food_concentration(lx, ly, fx, fy, sigma_c, distractor)
        cr = food_concentration(rx, ry, fx, fy, sigma_c, distractor)
        cc = food_concentration(hx, hy, fx, fy, sigma_c, distractor)
        dc_lr = (cl - cr) * 18.0
        dc_dt = (cc - prev_c) * 20.0
        if swapped:
            dc_lr = -dc_lr
        if inverted:
            dc_lr = -dc_lr
            dc_dt = -dc_dt
        prev_c = cc

        # Wall mechanosensor
        wall_pen = max(0.0, math.hypot(px, py) - (arena_r - 0.12)) * 5.0

        # Sensory injection
        inp = np.zeros(M, dtype=np.float32)
        if s_left.size > 0:
            inp[s_left] = np.clip(dc_lr + 0.5 * dc_dt - wall_pen, -2.5, 2.5)
        if s_right.size > 0:
            inp[s_right] = np.clip(-dc_lr + 0.5 * dc_dt - wall_pen, -2.5, 2.5)

        h_prev = h
        chem_in = gain_chem * (W @ h_prev)
        gap_in = gain_gap * (W_gap @ h_prev - g_deg * h_prev) if gain_gap > 0.0 else 0.0
        h = np.tanh(0.55 * h_prev + chem_in + gap_in + 0.9 * inp) * lesion_mask

        # Differential motor readout (left vs right turn + forward speed)
        ml = float(h[m_left].mean()) if m_left.size > 0 else 0.0
        mr = float(h[m_right].mean()) if m_right.size > 0 else 0.0
        dth = motor_gain * (ml - mr) * 0.24 + float(rng.normal(0.0, 0.04))
        speed = step_dt * (0.72 + speed_gain * 0.35 * math.tanh(0.5 * (ml + mr)))
        th += dth
        npx = px + speed * math.cos(th)
        npy = py + speed * math.sin(th)

        # Arena boundary reflection
        r_now = math.hypot(npx, npy)
        if r_now > arena_r:
            ang_w = math.atan2(npy, npx)
            npx = arena_r * math.cos(ang_w)
            npy = arena_r * math.sin(ang_w)
            th = ang_w + math.pi + float(rng.normal(0.0, 0.25))

        new_dist = math.hypot(npx - fx, npy - fy)
        progress = (prev_dist - new_dist) / max(1e-6, speed)  # cosine alignment in [-1, 1]
        px, py = npx, npy
        ep_steps += 1

        reached = (new_dist <= food_r)
        reward = progress + (1.5 if reached else 0.0)
        mod = reward - rew_base
        rew_base = 0.95 * rew_base + 0.05 * reward

        # Online 3-factor rewiring: pre * post eligibility * neuromodulator + homeostatic L1 norm
        if live_rewire:
            elig = 0.80 * elig + 0.20 * np.outer(h, h_prev)
            # Only modulate existing active mask (keeps sparsity & fast biological plausibility)
            # Signed update allows polarity flip of effective gain when needed!
            dW = plasticity_lr * mod * elig * nz_mask
            W += dW
            # Clip individual weights softly and apply homeostatic L1 scaling
            W = np.clip(W, -1.8, 1.8)
            if (t % 5) == 0:
                l1 = np.abs(W).sum(axis=1, keepdims=True)
                sc = np.where(l1 > homeo_target * 1.15, homeo_target / np.maximum(l1, 1e-6), 1.0)
                W *= sc
                np.fill_diagonal(W, 0.0)

        if t < t_pre:
            pre_align.append(progress)
        else:
            post_align.append(progress)
            post_hist.append(progress)
            if len(post_hist) > win:
                post_hist.pop(0)
            if recovery_step is None and len(post_hist) == win:
                thr = max(0.25, 0.80 * pre_target)
                if pre_target >= 0.20 and float(np.mean(post_hist)) >= thr:
                    recovery_step = t - t_pre
            if recovery_abs025 is None and len(post_hist) == win:
                if float(np.mean(post_hist)) >= 0.25:
                    recovery_abs025 = t - t_pre

        if reached or ep_steps >= max_ep_steps:
            if reached:
                if t < t_pre:
                    pre_foods += 1
                    pre_food_steps.append(ep_steps)
                else:
                    post_foods += 1
                    post_food_steps.append(ep_steps)
            px, py, th, fx, fy, distractor = spawn_episode()
            prev_c = food_concentration(px, py, fx, fy, sigma_c, distractor)
            prev_dist = math.hypot(px - fx, py - fy)
            ep_steps = 0
        else:
            prev_dist = new_dist

    return {
        "pre_score": float(np.mean(pre_align)) if pre_align else 0.0,
        "post_score": float(np.mean(post_align)) if post_align else 0.0,
        "post_late_score": float(np.mean(post_align[-200:])) if len(post_align) >= 200 else float(np.mean(post_align) if post_align else 0.0),
        "pre_foods": float(pre_foods),
        "post_foods": float(post_foods),
        "pre_steps_to_food": float(np.mean(pre_food_steps)) if pre_food_steps else float(max_ep_steps),
        "post_steps_to_food": float(np.mean(post_food_steps)) if post_food_steps else float(max_ep_steps),
        "recovery_steps": float(recovery_step) if recovery_step is not None else float(t_post),
        "recovered": 1.0 if recovery_step is not None else 0.0,
        "recov_abs025_steps": float(recovery_abs025) if recovery_abs025 is not None else float(t_post),
        "recov_abs025": 1.0 if recovery_abs025 is not None else 0.0,
        "lesioned_flag": 1.0 if lesioned else 0.0,
    }


def quick_evolve_genome(
    tpl: Dict[str, np.ndarray],
    seed: int,
    n_gens: int = 8,
    pop_size: int = 10,
    rank: int = 6,
    n_types: int = 4,
) -> CompactGenome:
    """
    Compact evolutionary optimization of a <10 KB developmental genome on the
    baseline pre-perturbation chemotaxis task (fast ES/elitist search).
    """
    rng = np.random.default_rng(seed)
    best_g = make_random_genome(rank=rank, n_types=n_types, seed=seed)
    best_fit = -1e9

    for gen in range(n_gens):
        sigma = 0.18 * (0.85 ** gen)
        candidates = [best_g]
        for k in range(pop_size - 1):
            v = best_g.to_vector() + rng.normal(0.0, sigma, size=best_g.to_vector().size).astype(np.float32)
            candidates.append(CompactGenome.from_vector(v, rank, n_types))

        for k, g in enumerate(candidates):
            eval_seed = seed * 1000 + gen * 31 + k
            W, Wg = birth_from_genome(g, tpl, seed=eval_seed)
            res = run_lifespan(
                W, Wg, tpl, seed=eval_seed + 7,
                perturbation="sensor_swap",
                live_rewire=False,
                gain_chem=g.gain_chem, gain_gap=g.gain_gap,
                motor_gain=g.motor_gain, speed_gain=g.speed_gain,
                t_pre=180, t_post=1,
            )
            fit = res["pre_score"] + 0.12 * res["pre_foods"]
            if fit > best_fit:
                best_fit = fit
                best_g = g
    return best_g


def train_flat_static(
    tpl: Dict[str, np.ndarray],
    seed: int,
    n_evals: int = 80,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Arm (A): Flat direct-trained static weights (zero developmental compression,
    zero prenatal waves, zero live rewiring). Searches directly over a sparse
    flat weight matrix with matched evaluation budget to quick_evolve_genome.
    """
    rng = np.random.default_rng(seed)
    M = len(tpl["cell_types"])
    e_i_sign = tpl["e_i_sign"]
    # Random sparse skeleton
    mask = rng.random((M, M)) < 0.085
    np.fill_diagonal(mask, False)
    W_best = (rng.uniform(0.05, 0.45, size=(M, M)).astype(np.float32) * mask) * e_i_sign[None, :]
    W_gap = np.zeros((M, M), dtype=np.float32)
    flat_bytes = 4 * int(np.count_nonzero(mask))  # float32 nonzero synaptic weights

    best_fit = -1e9
    for k in range(n_evals):
        W_try = W_best + (rng.normal(0.0, 0.14, size=(M, M)).astype(np.float32) * mask)
        res = run_lifespan(
            W_try, W_gap, tpl, seed=seed * 997 + k,
            perturbation="sensor_swap",
            live_rewire=False,
            t_pre=180, t_post=1,
        )
        fit = res["pre_score"] + 0.12 * res["pre_foods"]
        if fit > best_fit:
            best_fit = fit
            W_best = W_try
    return W_best, W_gap, flat_bytes


def weight_diversity(ws: List[np.ndarray]) -> float:
    """Mean pairwise cosine distance across a family of birth weight matrices."""
    if len(ws) < 2:
        return 0.0
    vecs = np.stack([w.ravel() for w in ws], axis=0).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    unit = vecs / norms
    sim = unit @ unit.T
    n = unit.shape[0]
    iu = np.triu_indices(n, k=1)
    return float(np.mean(1.0 - sim[iu]))


def summarize(records: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = [
        "pre_score", "post_score", "post_late_score", "pre_foods", "post_foods",
        "pre_steps_to_food", "post_steps_to_food", "recovery_steps", "recovered",
        "recov_abs025_steps", "recov_abs025",
    ]
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        arr = np.array([r[k] for r in records], dtype=np.float64)
        out[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Genomic Compression Family Lab: Part 3 + Arm (F)")
    ap.add_argument("--family-npz", type=str, default="outputs/genome_family.npz")
    ap.add_argument("--out-json", type=str, default="outputs/lifespan_results.json")
    ap.add_argument("--n-neurons", type=int, default=64)
    ap.add_argument("--n-seeds", type=int, default=16)
    ap.add_argument("--t-pre", type=int, default=450)
    ap.add_argument("--t-post", type=int, default=650)
    ap.add_argument("--evol-gens", type=int, default=8)
    ap.add_argument("--evol-pop", type=int, default=10)
    ap.add_argument("--recomb-gens", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    t0 = time.time()
    ext = load_external_family(Path(args.family_npz))
    used_external = ext is not None

    if used_external:
        M = int(ext["W_chem"].shape[-1])
        tpl = make_default_template(M, seed=args.seed)
        if "sensory_idx" in ext:
            tpl["sensory_idx"] = ext["sensory_idx"].astype(np.int32)
        if "motor_idx" in ext:
            tpl["motor_idx"] = ext["motor_idx"].astype(np.int32)
        if "e_i_sign" in ext:
            tpl["e_i_sign"] = ext["e_i_sign"].astype(np.float32)
        ext_source = str(args.family_npz)
    else:
        M = args.n_neurons
        tpl = make_default_template(M, seed=args.seed)
        ext_source = "standalone_synthetic_fallback (genome_family.npz not yet present)"

    full_dense_f32_bytes = 4 * M * M
    full_dense_f16_bytes = 2 * M * M

    # Evolve two distinct <10 KB parent genomes (G_A, G_B)
    G_A = quick_evolve_genome(tpl, seed=args.seed + 11, n_gens=args.evol_gens, pop_size=args.evol_pop)
    G_B = quick_evolve_genome(tpl, seed=args.seed + 97, n_gens=args.evol_gens, pop_size=args.evol_pop)
    per_parent_f16 = G_A.byte_size_f16()
    per_parent_f32 = G_A.byte_size_f32()
    pair_f16 = per_parent_f16 + G_B.byte_size_f16()
    pair_f32 = per_parent_f32 + G_B.byte_size_f32()

    # Arm (A): Flat direct-trained static baseline
    W_flat, Wg_flat, flat_bytes = train_flat_static(
        tpl, seed=args.seed + 5, n_evals=args.evol_gens * args.evol_pop
    )

    # Birth clonal family (E/C/D) from G_A using SHA-256 content-addressed birth
    clonal_births: List[Tuple[np.ndarray, np.ndarray]] = []
    clonal_birth_hashes: List[str] = []
    for i in range(args.n_seeds):
        b_hash, b_seed = content_addressed_birth_seed(G_A, G_A, f"clonal:{args.seed}:{i}")
        clonal_birth_hashes.append(b_hash)
        if used_external and i < ext["W_chem"].shape[0]:
            Wc = ext["W_chem"][i].astype(np.float32)
            Wg = ext["W_gap"][i].astype(np.float32) if "W_gap" in ext else np.zeros((M, M), dtype=np.float32)
        else:
            Wc, Wg = birth_from_genome(G_A, tpl, seed=b_seed)
        clonal_births.append((Wc, Wg))

    # Multi-generation diploid sexual recombination (Arm F_sel: paired rank-1 factor crossover + stabilizing selection)
    # AND Arm F_drift (unselected elementwise crossover measuring epistatic disruption / outbreeding depression)
    pop_drift: List[CompactGenome] = [G_A, G_B]
    recomb_drift_div_by_gen: List[float] = []
    for g_idx in range(args.recomb_gens):
        next_pop: List[CompactGenome] = []
        gen_ws: List[np.ndarray] = []
        for i in range(args.n_seeds):
            p1 = pop_drift[(i + g_idx) % len(pop_drift)]
            p2 = pop_drift[(i * 3 + 1 + g_idx) % len(pop_drift)]
            child = crossover_genomes(p1, p2, seed=args.seed + 5000 + g_idx * 100 + i, mut_std=0.06)
            next_pop.append(child)
            Wc_c, _ = birth_from_genome(child, tpl, seed=args.seed + 7000 + g_idx * 100 + i)
            gen_ws.append(Wc_c)
        recomb_drift_div_by_gen.append(weight_diversity(gen_ws))
        pop_drift = next_pop

    pop_genomes: List[CompactGenome] = [G_A, G_B]
    recomb_diversity_by_gen: List[float] = []
    for g_idx in range(args.recomb_gens):
        next_pop_sel: List[CompactGenome] = []
        gen_ws_sel: List[np.ndarray] = []
        gen_fits: List[float] = []
        for i in range(args.n_seeds):
            p1 = pop_genomes[(i + g_idx) % len(pop_genomes)]
            p2 = pop_genomes[(i * 3 + 1 + g_idx) % len(pop_genomes)]
            child = factor_crossover_genomes(p1, p2, seed=args.seed + 15000 + g_idx * 100 + i, mut_std=0.05)
            _, c_seed = content_addressed_birth_seed(p1, p2, f"fsel:g{g_idx}:{args.seed}:{i}")
            Wc_c, Wg_c = birth_from_genome(child, tpl, seed=c_seed)
            fit_res = run_lifespan(
                Wc_c, Wg_c, tpl, seed=args.seed + 18000 + g_idx * 100 + i,
                perturbation="sensor_swap", live_rewire=False,
                gain_chem=child.gain_chem, gain_gap=child.gain_gap,
                motor_gain=child.motor_gain, speed_gain=child.speed_gain,
                t_pre=160, t_post=1,
            )
            next_pop_sel.append(child)
            gen_ws_sel.append(Wc_c)
            gen_fits.append(fit_res["pre_score"] + 0.12 * fit_res["pre_foods"])
        recomb_diversity_by_gen.append(weight_diversity(gen_ws_sel))
        # Stabilizing selection: keep top 50% as breeders for next generation
        top_k = max(2, args.n_seeds // 2)
        order = np.argsort(gen_fits)[::-1]
        if g_idx < args.recomb_gens - 1:
            pop_genomes = [next_pop_sel[int(idx)] for idx in order[:top_k]]
        else:
            pop_genomes = next_pop_sel

    recomb_drift_births = [
        birth_from_genome(pop_drift[i], tpl, seed=args.seed + 8500 + i)
        for i in range(args.n_seeds)
    ]
    recomb_birth_hashes: List[str] = []
    recomb_births: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(args.n_seeds):
        b_hash, b_seed = content_addressed_birth_seed(G_A, G_B, f"fsel_final:{args.seed}:{i}")
        recomb_birth_hashes.append(b_hash)
        recomb_births.append(birth_from_genome(pop_genomes[i], tpl, seed=b_seed))

    # Measure birth weight diversity
    clonal_div = weight_diversity([w for w, _ in clonal_births])
    recomb_drift_div = weight_diversity([w for w, _ in recomb_drift_births])
    recomb_div = weight_diversity([w for w, _ in recomb_births])

    # Prenatal spontaneous-wave pruning for D, E, F_drift, F_sel
    clonal_pruned: List[Tuple[np.ndarray, Dict[str, float]]] = [
        prenatal_wave_pruning(
            clonal_births[i][0], tpl, seed=args.seed + 3000 + i,
            wave_lr=G_A.wave_lr, prune_q=G_A.wave_prune_q, homeo_target=G_A.homeo_target,
        )
        for i in range(args.n_seeds)
    ]
    recomb_drift_pruned: List[Tuple[np.ndarray, Dict[str, float]]] = [
        prenatal_wave_pruning(
            recomb_drift_births[i][0], tpl, seed=args.seed + 3500 + i,
            wave_lr=pop_drift[i].wave_lr, prune_q=pop_drift[i].wave_prune_q,
            homeo_target=pop_drift[i].homeo_target,
        )
        for i in range(args.n_seeds)
    ]
    recomb_pruned: List[Tuple[np.ndarray, Dict[str, float]]] = [
        prenatal_wave_pruning(
            recomb_births[i][0], tpl, seed=args.seed + 4000 + i,
            wave_lr=pop_genomes[i].wave_lr, prune_q=pop_genomes[i].wave_prune_q,
            homeo_target=pop_genomes[i].homeo_target,
        )
        for i in range(args.n_seeds)
    ]

    # Evaluate all 6 arms across 3 perturbations + novel environment
    scenarios = [
        ("sensor_swap", False),
        ("polarity_inversion", False),
        ("lesion", False),
        ("sensor_swap_novel", True),
    ]
    results: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for sc_name, is_novel in scenarios:
        pert = "sensor_swap" if sc_name == "sensor_swap_novel" else sc_name
        arm_records: Dict[str, List[Dict[str, float]]] = {k: [] for k in ["A", "B", "C", "D", "E", "F_drift", "F_sel"]}

        for i in range(args.n_seeds):
            run_s = args.seed + 20000 + i * 17

            # (A) Flat direct-trained static
            arm_records["A"].append(run_lifespan(
                W_flat, Wg_flat, tpl, seed=run_s,
                perturbation=pert, live_rewire=False,
                t_pre=args.t_pre, t_post=args.t_post, novel_env=is_novel,
            ))

            # (B) Random init + live 3-factor rewiring
            rng_b = np.random.default_rng(args.seed + 15000 + i)
            mb = rng_b.random((M, M)) < 0.085
            np.fill_diagonal(mb, False)
            W_rand = (rng_b.uniform(0.05, 0.45, size=(M, M)).astype(np.float32) * mb) * tpl["e_i_sign"][None, :]
            arm_records["B"].append(run_lifespan(
                W_rand, np.zeros((M, M), dtype=np.float32), tpl, seed=run_s,
                perturbation=pert, live_rewire=True,
                plasticity_lr=G_A.plasticity_lr, homeo_target=G_A.homeo_target,
                t_pre=args.t_pre, t_post=args.t_post, novel_env=is_novel,
            ))

            # (C) Genomic plant ONLY
            Wc_c, Wg_c = clonal_births[i]
            arm_records["C"].append(run_lifespan(
                Wc_c, Wg_c, tpl, seed=run_s,
                perturbation=pert, live_rewire=False,
                gain_chem=G_A.gain_chem, gain_gap=G_A.gain_gap,
                motor_gain=G_A.motor_gain, speed_gain=G_A.speed_gain,
                t_pre=args.t_pre, t_post=args.t_post, novel_env=is_novel,
            ))

            # (D) Genomic plant + prenatal wave pruning
            Wp_d, _ = clonal_pruned[i]
            arm_records["D"].append(run_lifespan(
                Wp_d, Wg_c, tpl, seed=run_s,
                perturbation=pert, live_rewire=False,
                gain_chem=G_A.gain_chem, gain_gap=G_A.gain_gap,
                motor_gain=G_A.motor_gain, speed_gain=G_A.speed_gain,
                t_pre=args.t_pre, t_post=args.t_post, novel_env=is_novel,
            ))

            # (E) Full 3-stage clonal
            arm_records["E"].append(run_lifespan(
                Wp_d, Wg_c, tpl, seed=run_s,
                perturbation=pert, live_rewire=True,
                plasticity_lr=G_A.plasticity_lr, homeo_target=G_A.homeo_target,
                gain_chem=G_A.gain_chem, gain_gap=G_A.gain_gap,
                motor_gain=G_A.motor_gain, speed_gain=G_A.speed_gain,
                t_pre=args.t_pre, t_post=args.t_post, novel_env=is_novel,
            ))

            # (F_drift) Unselected diploid recombination (tests epistatic disruption)
            Wp_fd, _ = recomb_drift_pruned[i]
            _, Wg_fd = recomb_drift_births[i]
            gfd = pop_drift[i]
            arm_records["F_drift"].append(run_lifespan(
                Wp_fd, Wg_fd, tpl, seed=run_s,
                perturbation=pert, live_rewire=True,
                plasticity_lr=gfd.plasticity_lr, homeo_target=gfd.homeo_target,
                gain_chem=gfd.gain_chem, gain_gap=gfd.gain_gap,
                motor_gain=gfd.motor_gain, speed_gain=gfd.speed_gain,
                t_pre=args.t_pre, t_post=args.t_post, novel_env=is_novel,
            ))

            # (F_sel) Diploid sexual recombination + stabilizing selection + waves + live 3-factor rewiring
            Wp_f, _ = recomb_pruned[i]
            _, Wg_f = recomb_births[i]
            gf = pop_genomes[i]
            arm_records["F_sel"].append(run_lifespan(
                Wp_f, Wg_f, tpl, seed=run_s,
                perturbation=pert, live_rewire=True,
                plasticity_lr=gf.plasticity_lr, homeo_target=gf.homeo_target,
                gain_chem=gf.gain_chem, gain_gap=gf.gain_gap,
                motor_gain=gf.motor_gain, speed_gain=gf.speed_gain,
                t_pre=args.t_pre, t_post=args.t_post, novel_env=is_novel,
            ))

        results[sc_name] = {arm: summarize(recs) for arm, recs in arm_records.items()}

    report = {
        "meta": {
            "n_neurons": M,
            "n_seeds": args.n_seeds,
            "t_pre": args.t_pre,
            "t_post": args.t_post,
            "evol_gens": args.evol_gens,
            "evol_pop": args.evol_pop,
            "recomb_gens": args.recomb_gens,
            "seed": args.seed,
            "used_external_genome_family": used_external,
            "external_source": ext_source,
            "runtime_sec": round(time.time() - t0, 3),
        },
        "compression_bytes": {
            "per_parent_f16_bytes": per_parent_f16,
            "per_parent_f32_bytes": per_parent_f32,
            "arm_f_pair_f16_bytes": pair_f16,
            "arm_f_pair_f32_bytes": pair_f32,
            "arm_a_flat_sparse_f32_bytes": flat_bytes,
            "full_dense_f16_bytes": full_dense_f16_bytes,
            "full_dense_f32_bytes": full_dense_f32_bytes,
            "clonal_ratio_vs_dense_f32": round(per_parent_f16 / max(1, full_dense_f32_bytes), 6),
            "pair_ratio_vs_dense_f32": round(pair_f16 / max(1, full_dense_f32_bytes), 6),
            "clonal_ratio_vs_flat_sparse_f32": round(per_parent_f16 / max(1, flat_bytes), 6),
            "pair_ratio_vs_flat_sparse_f32": round(pair_f16 / max(1, flat_bytes), 6),
        },
        "diversity": {
            "clonal_birth_cosine_dist": round(clonal_div, 5),
            "recomb_drift_birth_cosine_dist": round(recomb_drift_div, 5),
            "recomb_sel_birth_cosine_dist": round(recomb_div, 5),
            "recomb_drift_diversity_by_gen": [round(x, 5) for x in recomb_drift_div_by_gen],
            "recomb_sel_diversity_by_gen": [round(x, 5) for x in recomb_diversity_by_gen],
            "mean_prune_frac_clonal": round(float(np.mean([d["prune_frac"] for _, d in clonal_pruned])), 5),
            "mean_prune_frac_recomb_drift": round(float(np.mean([d["prune_frac"] for _, d in recomb_drift_pruned])), 5),
            "mean_prune_frac_recomb_sel": round(float(np.mean([d["prune_frac"] for _, d in recomb_pruned])), 5),
        },
        "content_addressed_birth": {
            "g_a_sha256": hashlib.sha256(G_A.pack_f16()).hexdigest(),
            "g_b_sha256": hashlib.sha256(G_B.pack_f16()).hexdigest(),
            "clonal_birth_hashes_sample": clonal_birth_hashes[:4],
            "recomb_sel_birth_hashes_sample": recomb_birth_hashes[:4],
            "f_sel_crossover_operator": "paired_rank1_factor_crossover",
            "f_drift_crossover_operator": "elementwise_uniform_crossover",
        },
        "scenarios": results,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, indent=2) + "\n"
    out_path.write_text(raw, encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"SAVED {out_path} ({len(raw)}B, sha256={sha})")
    print(f"META: M={M}, N={args.n_seeds}, external={used_external}, runtime={report['meta']['runtime_sec']}s")
    print("COMPRESSION:", json.dumps(report["compression_bytes"]))
    print("DIVERSITY:", json.dumps(report["diversity"]))
    for sc_name, sc in results.items():
        print(f"\n=== SCENARIO: {sc_name} ===")
        print(f"{'Arm':>7} | {'pre_score':>13} | {'post_late':>13} | {'pre_foods':>11} | {'post_foods':>11} | {'abs025_step':>13} | {'abs025%':>7}")
        for arm in ["A", "B", "C", "D", "E", "F_drift", "F_sel"]:
            a = sc[arm]
            print(
                f"{arm:>7} | "
                f"{a['pre_score']['mean']:+6.3f}+/-{a['pre_score']['std']:.3f} | "
                f"{a['post_late_score']['mean']:+6.3f}+/-{a['post_late_score']['std']:.3f} | "
                f"{a['pre_foods']['mean']:5.2f}+/-{a['pre_foods']['std']:.2f} | "
                f"{a['post_foods']['mean']:5.2f}+/-{a['post_foods']['std']:.2f} | "
                f"{a['recov_abs025_steps']['mean']:6.1f}+/-{a['recov_abs025_steps']['std']:5.1f} | "
                f"{100.0 * a['recov_abs025']['mean']:6.1f}%"
            )


if __name__ == "__main__":
    main()
