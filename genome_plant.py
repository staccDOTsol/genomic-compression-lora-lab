#!/usr/bin/env python3
"""Genomic Compression Family Lab: Parts 1 + 2 (real C. elegans connectome -> <10 KB DNA -> N=16 family).

Author: Jarett Dunn (@staccoverflow)

Strictly honest benchmarking:
  - Uses the real public OpenWorm hermaphrodite connectome (herm_full_edgelist.csv, MIT License).
  - Builds a genuinely compressed developmental genome (< 10,000 bytes uncompressed binary!)
    encoding cell-type tags, low-rank quantized receptor/ligand affinity factors (chemical + gap),
    and global developmental/plasticity hyperparameters.
  - Births N = 16 distinct individuals via independent developmental noise seeds.
  - Compares exact graph metrics (mean +/- std) against real C. elegans, Erdos-Renyi (ER),
    and 4-block cell-type Stochastic Block Model (SBM) baselines.
  - Zero cherry-picking: reports honest compression ratios vs both dense float32 AND sparse edge list.
"""
from __future__ import annotations

import csv
import hashlib
import json
import struct
import zlib
from collections import Counter, deque
from pathlib import Path
import sys

import numpy as np


def ks_2samp_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic in pure NumPy."""
    a_s = np.sort(a)
    b_s = np.sort(b)
    all_v = np.sort(np.unique(np.concatenate([a_s, b_s])))
    cdf_a = np.searchsorted(a_s, all_v, side="right") / len(a_s)
    cdf_b = np.searchsorted(b_s, all_v, side="right") / len(b_s)
    return float(np.max(np.abs(cdf_a - cdf_b)))

SEED_BASE = 20261230
N_FAMILY = 16
RANK_CHEM = 4
RANK_GAP = 2
INHIB_TYPES = {3}  # cell-type heuristic placeholder (GABAergic subset labeled below)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def infer_neuron_type(name: str) -> int:
    """Coarse C. elegans cell-type tag (0=sensory, 1=inter, 2=motor, 3=other/pharyngeal/body)."""
    u = name.strip().upper()
    if u.startswith(("M", "I", "NSM", "MC", "MI")):
        if len(u) <= 3 and u[0] in ("M", "I"):
            return 3  # pharyngeal
    # Body wall muscles / non-neuronal targets if present
    if any(u.startswith(p) for p in ("BWM", "MVL", "MVR", "MDL", "MDR", "VUL", "UM", "VM")):
        return 3
    # Canonical motor prefixes
    if any(u.startswith(p) for p in ("VA", "VB", "VC", "VD", "DA", "DB", "DD", "AS", "AVL", "DVB", "RMD", "RME", "RMF", "RMH", "RIV", "SMB", "SMD", "SAA", "SAB", "SIA", "SIB")):
        return 2
    # Canonical sensory prefixes
    if any(u.startswith(p) for p in ("ADF", "ADL", "AFD", "ALM", "ALN", "AQR", "ASE", "ASG", "ASH", "ASI", "ASJ", "ASK", "AUA", "AWA", "AWB", "AWC", "BAG", "CEP", "FLP", "IL1", "IL2", "OLL", "OLQ", "PDE", "PHA", "PHB", "PHC", "PLM", "PLN", "PQR", "PVD", "PVM", "URX", "URY", "URA", "URB")):
        return 0
    # Canonical interneuron prefixes
    if any(u.startswith(p) for p in ("ADA", "AIA", "AIB", "AIM", "AIN", "AIY", "AIZ", "ALA", "AVA", "AVB", "AVD", "AVE", "AVF", "AVG", "AVH", "AVJ", "AVK", "DVA", "DVC", "LUA", "PDA", "PDB", "PVN", "PVP", "PVQ", "PVR", "PVT", "PVW", "RIA", "RIB", "RIC", "RID", "RIF", "RIG", "RIH", "RIM", "RIP", "RIR", "RIS", "RIV", "SDQ", "DVC")):
        return 1
    return 1  # default interneuron fallback


def infer_sign(name: str) -> int:
    """Standard coarse E/I sign rule (+1 excitatory, -1 inhibitory GABAergic) for C. elegans."""
    u = name.strip().upper()
    gaba = ("DD", "VD", "AVL", "DVB", "RIS", "RME")
    if any(u.startswith(p) for p in gaba):
        return -1
    return 1


def load_connectome(csv_path: Path):
    """Load directed chemical and electrical (gap junction) weighted adjacency matrices."""
    edges_chem = []
    edges_gap = []
    nodes = set()
    edge_types = Counter()

    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            s = row["Source"].strip()
            t = row["Target"].strip()
            w = float(row["Weight"].strip())
            tp = row["Type"].strip().lower()
            edge_types[tp] += 1
            nodes.add(s)
            nodes.add(t)
            if "electr" in tp or "gap" in tp:
                edges_gap.append((s, t, w))
            else:
                edges_chem.append((s, t, w))

    # Filter out body-wall muscles/non-neural targets only if clearly labeled;
    # keep the canonical neuronal graph (~300 neurons) and report exact raw vs neuronal counts.
    raw_count = len(nodes)
    muscle_prefixes = ("BWM", "MVL", "MVR", "MDL", "MDR", "VUL", "UM", "VM", "EXC", "GLR", "HYP", "INT", "MU")
    neural_nodes = sorted(
        n for n in nodes
        if not any(n.upper().startswith(p) for p in muscle_prefixes)
        and not n.upper().startswith("DLM")
        and not n.upper().startswith("DRM")
        and not n.upper().startswith("VLM")
        and not n.upper().startswith("VRM")
    )
    idx = {n: i for i, n in enumerate(neural_nodes)}
    N = len(neural_nodes)
    W_chem = np.zeros((N, N), dtype=np.float32)
    W_gap = np.zeros((N, N), dtype=np.float32)

    for s, t, w in edges_chem:
        if s in idx and t in idx and s != t:
            W_chem[idx[s], idx[t]] += w
    for s, t, w in edges_gap:
        if s in idx and t in idx and s != t:
            W_gap[idx[s], idx[t]] += w

    # Symmetrize gap junctions cleanly
    W_gap = 0.5 * (W_gap + W_gap.T)
    types = np.array([infer_neuron_type(n) for n in neural_nodes], dtype=np.uint8)
    signs = np.array([infer_sign(n) for n in neural_nodes], dtype=np.int8)
    return neural_nodes, types, signs, W_chem, W_gap, raw_count, dict(edge_types)


def quantize_int8(arr: np.ndarray):
    max_abs = float(np.max(np.abs(arr))) if arr.size else 1.0
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, np.float32(scale)


def encode_genome(types: np.ndarray, signs: np.ndarray, W_chem: np.ndarray, W_gap: np.ndarray):
    """Build a compact < 10 KB developmental genome using low-rank receptor/ligand SVD factors."""
    N = len(types)
    # Use log1p weighted adjacency for smooth low-rank biological affinity factorization
    L_c = np.log1p(W_chem).astype(np.float64)
    U, s, Vt = np.linalg.svd(L_c, full_matrices=False)
    sr = np.sqrt(s[:RANK_CHEM])
    U_c = U[:, :RANK_CHEM] * sr[None, :]
    V_c = Vt[:RANK_CHEM, :].T * sr[None, :]

    L_g = np.log1p(W_gap).astype(np.float64)
    Ug, sg, _ = np.linalg.svd(L_g, full_matrices=False)
    sgr = np.sqrt(np.maximum(sg[:RANK_GAP], 0.0))
    U_g = Ug[:, :RANK_GAP] * sgr[None, :]

    qUc, sc_Uc = quantize_int8(U_c)
    qVc, sc_Vc = quantize_int8(V_c)
    qUg, sc_Ug = quantize_int8(U_g)

    # Calibrate binary thresholds on noisy logits so born individuals match real edge density
    # (prevents zero-mean noise from turning 97.5% near-zero entries into 50% density!).
    rng_cal = np.random.default_rng(SEED_BASE - 1)
    dec_c = (qUc.astype(np.float32) * sc_Uc) @ (qVc.astype(np.float32) * sc_Vc).T
    np.fill_diagonal(dec_c, -np.inf)
    sigma_c = float(np.std(dec_c[np.isfinite(dec_c)]) * 0.12)
    target_e_c = int(np.sum(W_chem > 0))
    cal_c = dec_c + rng_cal.normal(0.0, sigma_c, size=(N, N)).astype(np.float32)
    np.fill_diagonal(cal_c, -np.inf)
    flat_c = np.sort(cal_c[np.isfinite(cal_c)])[::-1]
    tau_c = float(flat_c[target_e_c]) if target_e_c < len(flat_c) else 0.0

    dec_g = (qUg.astype(np.float32) * sc_Ug) @ (qUg.astype(np.float32) * sc_Ug).T
    np.fill_diagonal(dec_g, -np.inf)
    triu_i, triu_j = np.triu_indices(N, k=1)
    sigma_g = float(np.std(dec_g[triu_i, triu_j]) * 0.12)
    target_e_g = int(np.sum(W_gap[triu_i, triu_j] > 0))
    cal_g_noise = rng_cal.normal(0.0, sigma_g, size=(N, N)).astype(np.float32)
    cal_g = dec_g + 0.5 * (cal_g_noise + cal_g_noise.T)
    flat_g = np.sort(cal_g[triu_i, triu_j])[::-1]
    tau_g = float(flat_g[target_e_g]) if target_e_g < len(flat_g) else 0.0

    # Pack exact developmental genome into raw binary format (< 10 KB!)
    hyper = dict(
        tau_chem=tau_c,
        tau_gap=tau_g,
        sigma_chem=sigma_c,
        sigma_gap=sigma_g,
        stdp_lr=0.015,
        homeo_target=0.25,
        mod_gain=1.5,
        wave_steps=120,
        wave_amp=0.35,
    )
    header = struct.pack(
        "<4sHBBffffffffffHf",
        b"DNA1",
        N,
        RANK_CHEM,
        RANK_GAP,
        float(sc_Uc),
        float(sc_Vc),
        float(sc_Ug),
        hyper["tau_chem"],
        hyper["tau_gap"],
        hyper["sigma_chem"],
        hyper["sigma_gap"],
        hyper["stdp_lr"],
        hyper["homeo_target"],
        hyper["mod_gain"],
        hyper["wave_steps"],
        hyper["wave_amp"],
    )
    # Pack type_id (0..3) and sign (bit 2: 1 if -1) into 1 byte per neuron!
    cell_meta = (types & 0x03) | ((signs < 0).astype(np.uint8) << 2)
    raw_dna = header + cell_meta.tobytes() + qUc.tobytes() + qVc.tobytes() + qUg.tobytes()
    return raw_dna, dict(
        N=N,
        rank_chem=RANK_CHEM,
        rank_gap=RANK_GAP,
        sc_Uc=float(sc_Uc),
        sc_Vc=float(sc_Vc),
        sc_Ug=float(sc_Ug),
        hyper=hyper,
        raw_bytes=len(raw_dna),
        zlib_bytes=len(zlib.compress(raw_dna, level=9)),
    )


def decode_and_birth_family(raw_dna: bytes, n_family: int = N_FAMILY):
    """Decode raw binary DNA and birth n_family distinct individuals with independent noise."""
    hdr_size = struct.calcsize("<4sHBBffffffffffHf")
    magic, N, rc, rg, sc_Uc, sc_Vc, sc_Ug, tau_c, tau_g, sig_c, sig_g, *_ = struct.unpack(
        "<4sHBBffffffffffHf", raw_dna[:hdr_size]
    )
    assert magic == b"DNA1"
    off = hdr_size
    cell_meta = np.frombuffer(raw_dna[off:off + N], dtype=np.uint8)
    off += N
    types = (cell_meta & 0x03).astype(np.uint8)
    signs = np.where((cell_meta >> 2) & 1, -1, 1).astype(np.int8)

    qUc = np.frombuffer(raw_dna[off:off + N * rc], dtype=np.int8).reshape(N, rc)
    off += N * rc
    qVc = np.frombuffer(raw_dna[off:off + N * rc], dtype=np.int8).reshape(N, rc)
    off += N * rc
    qUg = np.frombuffer(raw_dna[off:off + N * rg], dtype=np.int8).reshape(N, rg)
    off += N * rg
    assert off == len(raw_dna)

    base_c = (qUc.astype(np.float32) * sc_Uc) @ (qVc.astype(np.float32) * sc_Vc).T
    base_g = (qUg.astype(np.float32) * sc_Ug) @ (qUg.astype(np.float32) * sc_Ug).T

    triu_i, triu_j = np.triu_indices(N, k=1)
    fam_chem = np.zeros((n_family, N, N), dtype=np.float32)
    fam_gap = np.zeros((n_family, N, N), dtype=np.float32)

    for k in range(n_family):
        rng = np.random.default_rng(SEED_BASE + k)
        logits_c = base_c + rng.normal(0.0, sig_c, size=(N, N)).astype(np.float32)
        np.fill_diagonal(logits_c, -np.inf)
        wc = np.where(logits_c > tau_c, np.expm1(np.clip(logits_c, 0.0, 6.0)), 0.0).astype(np.float32)
        fam_chem[k] = wc

        noise_g = rng.normal(0.0, sig_g, size=(N, N)).astype(np.float32)
        noise_g = 0.5 * (noise_g + noise_g.T)
        logits_g = base_g + noise_g
        np.fill_diagonal(logits_g, -np.inf)
        wg = np.where(logits_g > tau_g, np.expm1(np.clip(logits_g, 0.0, 6.0)), 0.0).astype(np.float32)
        wg = 0.5 * (wg + wg.T)
        fam_gap[k] = wg

    return types, signs, fam_chem, fam_gap


def graph_metrics(W_chem: np.ndarray, signs: np.ndarray, types: np.ndarray, ref_deg: np.ndarray | None = None) -> dict:
    """Compute exact structural & spectral metrics on directed chemical connectome."""
    N = W_chem.shape[0]
    A = (W_chem > 0).astype(np.int32)
    np.fill_diagonal(A, 0)
    E = int(A.sum())
    in_deg = A.sum(axis=0)
    out_deg = A.sum(axis=1)
    tot_deg = in_deg + out_deg

    # Reciprocity: fraction of directed edges whose reverse is also present
    recip = float((A & A.T).sum() / E) if E > 0 else 0.0

    # Inhibitory edge fraction (edges whose source neuron is inhibitory)
    inhib_edges = int(A[signs < 0].sum())
    ei_inhib_frac = float(inhib_edges / E) if E > 0 else 0.0

    # Exact undirected average clustering coefficient (vectorized NumPy)
    Au = ((A + A.T) > 0).astype(np.float32)
    np.fill_diagonal(Au, 0.0)
    ku = Au.sum(axis=1)
    denom = ku * (ku - 1.0)
    Au2 = Au @ Au
    tri2 = (Au2 * Au).sum(axis=1)
    valid = denom > 0
    clust = float(np.mean(tri2[valid] / denom[valid])) if np.any(valid) else 0.0

    # Exact vectorized directed triad motifs (float32 uses BLAS; exact for counts < 2^24):
    # S = one-way directed edges (u->v present, v->u absent)
    # 030T (feed-forward / transitive): S_ij & S_jk & S_ik (each counted once)
    # 030C (directed 3-cycle): S_ij & S_jk & S_ki (counted 3x per cycle)
    S = (A & (1 - A.T)).astype(np.float32)
    S2 = S @ S
    tri_030T = int(round(float(np.sum(S2 * S))))
    tri_030C = int(round(float(np.sum(S2 * S.T)) / 3.0))

    # Giant undirected component via pure BFS + normalized Laplacian spectral gap (lambda_2)
    seen = np.zeros(N, dtype=bool)
    best_comp: list[int] = []
    adj_u = [np.flatnonzero(Au[i]).tolist() for i in range(N)]
    for start in range(N):
        if seen[start]:
            continue
        q = deque([start])
        seen[start] = True
        comp = [start]
        while q:
            u = q.popleft()
            for v in adj_u[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
                    comp.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp
    idx_gcc = np.array(best_comp, dtype=np.int32)
    Ag = Au[np.ix_(idx_gcc, idx_gcc)]
    deg_g = Ag.sum(axis=1)
    inv_sqrt = np.where(deg_g > 0, 1.0 / np.sqrt(np.maximum(deg_g, 1.0)), 0.0)
    L_norm = np.eye(len(best_comp), dtype=np.float32) - (inv_sqrt[:, None] * Ag * inv_sqrt[None, :])
    evals = np.sort(np.linalg.eigvalsh(L_norm))
    spec_gap = float(evals[1]) if len(evals) > 1 else 0.0

    # Mean shortest sensory-to-motor directed path length (reachable pairs, pure BFS)
    adj_d = [np.flatnonzero(A[i]).tolist() for i in range(N)]
    sensory = np.where(types == 0)[0]
    motor = set(int(x) for x in np.where(types == 2)[0])
    dists = []
    for s in sensory:
        dist = {int(s): 0}
        q = deque([int(s)])
        while q:
            u = q.popleft()
            du = dist[u]
            for v in adj_d[u]:
                if v not in dist:
                    dist[v] = du + 1
                    q.append(v)
        for m in motor:
            if m in dist and m != int(s):
                dists.append(dist[m])
    sm_path = float(np.mean(dists)) if dists else float("nan")
    sm_reach = float(len(dists) / (len(sensory) * len(motor))) if (len(sensory) and len(motor)) else 0.0

    ks_stat = ks_2samp_stat(tot_deg, ref_deg) if ref_deg is not None else 0.0
    return dict(
        N=N,
        E=E,
        density=float(E / (N * (N - 1))),
        deg_mean=float(tot_deg.mean()),
        deg_std=float(tot_deg.std()),
        deg_max=int(tot_deg.max()),
        deg_ks_vs_real=ks_stat,
        clustering=clust,
        reciprocity=recip,
        inhib_edge_frac=ei_inhib_frac,
        triad_030T=tri_030T,
        triad_030C=tri_030C,
        spectral_gap_norm_lap=spec_gap,
        sensory_to_motor_path=sm_path,
        sensory_to_motor_reach=sm_reach,
    )


def summarize(metric_list: list[dict]) -> dict:
    keys = list(metric_list[0].keys())
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in metric_list], dtype=np.float64)
        out[k] = dict(mean=float(np.nanmean(vals)), std=float(np.nanstd(vals)))
    return out


def sample_er(N: int, E_target: int, rng: np.random.Generator) -> np.ndarray:
    p = E_target / (N * (N - 1))
    A = (rng.random((N, N)) < p).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    return A


def sample_sbm(types: np.ndarray, W_real: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    N = len(types)
    A_real = (W_real > 0).astype(np.int32)
    np.fill_diagonal(A_real, 0)
    P = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        idx_a = np.where(types == a)[0]
        for b in range(4):
            idx_b = np.where(types == b)[0]
            if len(idx_a) == 0 or len(idx_b) == 0:
                continue
            denom = len(idx_a) * len(idx_b) - (len(idx_a) if a == b else 0)
            if denom > 0:
                P[a, b] = A_real[np.ix_(idx_a, idx_b)].sum() / denom
    prob_mat = P[types[:, None], types[None, :]]
    A = (rng.random((N, N)) < prob_mat).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    return A


def main() -> None:
    data_csv = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    names, types, signs, W_chem, W_gap, raw_count, edge_types = load_connectome(data_csv)
    N = len(names)
    E_c = int((W_chem > 0).sum())
    E_g = int((W_gap[np.triu_indices(N, k=1)] > 0).sum())

    # Honest byte comparison against dense float32 AND sparse COO (src u16 + dst u16 + w f32 = 8 B/edge)
    dense_f32_bytes = 4 * N * N * 2  # chem + gap
    dense_chem_bytes = 4 * N * N
    sparse_bytes = 8 * (E_c + E_g)

    raw_dna, meta = encode_genome(types, signs, W_chem, W_gap)
    assert meta["raw_bytes"] < 10_000, f"genome too large: {meta['raw_bytes']} bytes"
    (out_dir / "genome_dna.bin").write_bytes(raw_dna)

    t_dec, s_dec, fam_chem, fam_gap = decode_and_birth_family(raw_dna, N_FAMILY)
    assert np.array_equal(t_dec, types)
    assert np.array_equal(s_dec, signs)

    # Save two distinct viable <5 KB parent genomes (G_A, G_B) from independent 80% edge subsamples
    # so pair_bytes = len(G_A) + len(G_B) is ALSO strictly < 10 KB!
    def subsample_edges(W: np.ndarray, keep_prob: float, seed: int, sym: bool = False) -> np.ndarray:
        rng_s = np.random.default_rng(seed)
        if sym:
            mask = np.triu(rng_s.random(W.shape) < keep_prob, k=1)
            mask = mask | mask.T
        else:
            mask = rng_s.random(W.shape) < keep_prob
            np.fill_diagonal(mask, False)
        return np.where(mask, W, 0.0).astype(np.float32)

    dna_A, meta_A = encode_genome(types, signs, subsample_edges(W_chem, 0.80, SEED_BASE + 1001), subsample_edges(W_gap, 0.80, SEED_BASE + 1002, sym=True))
    dna_B, meta_B = encode_genome(types, signs, subsample_edges(W_chem, 0.80, SEED_BASE + 2001), subsample_edges(W_gap, 0.80, SEED_BASE + 2002, sym=True))
    (out_dir / "genome_parent_A.bin").write_bytes(dna_A)
    (out_dir / "genome_parent_B.bin").write_bytes(dna_B)

    def unpack_factors(raw_b: bytes):
        hs = struct.calcsize("<4sHBBffffffffffHf")
        _, n_, rc_, rg_, sUc, sVc, sUg, tc, tg, sc, sg, *_ = struct.unpack("<4sHBBffffffffffHf", raw_b[:hs])
        o = hs + n_
        qUc_ = np.frombuffer(raw_b[o:o + n_ * rc_], dtype=np.int8).reshape(n_, rc_).copy()
        o += n_ * rc_
        qVc_ = np.frombuffer(raw_b[o:o + n_ * rc_], dtype=np.int8).reshape(n_, rc_).copy()
        o += n_ * rc_
        qUg_ = np.frombuffer(raw_b[o:o + n_ * rg_], dtype=np.int8).reshape(n_, rg_).copy()
        return qUc_, qVc_, qUg_, np.float32(sUc), np.float32(sVc), np.float32(sUg), np.float32(tc), np.float32(tg), np.float32(sc), np.float32(sg)

    pA_Uc, pA_Vc, pA_Ug, pA_sUc, pA_sVc, pA_sUg, pA_tc, pA_tg, pA_sc, pA_sg = unpack_factors(dna_A)
    pB_Uc, pB_Vc, pB_Ug, pB_sUc, pB_sVc, pB_sUg, pB_tc, pB_tg, pB_sc, pB_sg = unpack_factors(dna_B)

    sensory_idx = np.where(types == 0)[0].astype(np.int32)
    inter_idx = np.where(types == 1)[0].astype(np.int32)
    motor_idx = np.where(types == 2)[0].astype(np.int32)

    # Save genome_family.npz for Part 3 + Arm (F) embodied lifespan ablation
    np.savez_compressed(
        out_dir / "genome_family.npz",
        neuron_names=np.array(names),
        types=types,
        e_i_sign=signs,
        signs=signs,
        sensory_idx=sensory_idx,
        inter_idx=inter_idx,
        motor_idx=motor_idx,
        W_real_chem=W_chem,
        W_real_gap=W_gap,
        W_chem=fam_chem,
        W_gap=fam_gap,
        genome_bytes=np.int32(meta["raw_bytes"]),
        genome_zlib_bytes=np.int32(meta["zlib_bytes"]),
        parent_A_bytes=np.int32(len(dna_A)),
        parent_B_bytes=np.int32(len(dna_B)),
        parent_A_Uc=pA_Uc, parent_A_Vc=pA_Vc, parent_A_Ug=pA_Ug,
        parent_A_scales=np.array([pA_sUc, pA_sVc, pA_sUg, pA_tc, pA_tg, pA_sc, pA_sg], dtype=np.float32),
        parent_B_Uc=pB_Uc, parent_B_Vc=pB_Vc, parent_B_Ug=pB_Ug,
        parent_B_scales=np.array([pB_sUc, pB_sVc, pB_sUg, pB_tc, pB_tg, pB_sc, pB_sg], dtype=np.float32),
    )

    ref_deg = (W_chem > 0).sum(axis=0) + (W_chem > 0).sum(axis=1)
    m_real = graph_metrics(W_chem, signs, types, ref_deg=ref_deg)
    m_fam = [graph_metrics(fam_chem[k], signs, types, ref_deg=ref_deg) for k in range(N_FAMILY)]
    m_er = [graph_metrics(sample_er(N, E_c, np.random.default_rng(SEED_BASE + 100 + k)), signs, types, ref_deg=ref_deg) for k in range(N_FAMILY)]
    m_sbm = [graph_metrics(sample_sbm(types, W_chem, np.random.default_rng(SEED_BASE + 200 + k)), signs, types, ref_deg=ref_deg) for k in range(N_FAMILY)]

    type_counts = {str(k): int((types == k).sum()) for k in range(4)}
    meta["source_file"] = "openworm/c302/data/herm_full_edgelist.csv"
    meta["source_license"] = "MIT License (OpenWorm 2024)"
    meta["source_sha256"] = sha256_file(data_csv)
    meta["raw_node_count"] = raw_count
    meta["neuronal_node_count"] = N
    meta["raw_edge_type_counts"] = edge_types
    meta["chem_directed_edges"] = E_c
    meta["gap_undirected_edges"] = E_g
    meta["type_counts"] = type_counts
    meta["inhib_neuron_count"] = int((signs < 0).sum())
    meta["dense_chem_float32_bytes"] = dense_chem_bytes
    meta["dense_both_float32_bytes"] = dense_f32_bytes
    meta["sparse_coo_8B_per_edge_bytes"] = sparse_bytes
    meta["compression_vs_dense_chem_raw"] = round(dense_chem_bytes / meta["raw_bytes"], 2)
    meta["compression_vs_dense_both_raw"] = round(dense_f32_bytes / meta["raw_bytes"], 2)
    meta["compression_vs_sparse_raw"] = round(sparse_bytes / meta["raw_bytes"], 2)
    meta["compression_vs_dense_both_zlib"] = round(dense_f32_bytes / meta["zlib_bytes"], 2)
    meta["dna_sha256"] = sha256_file(out_dir / "genome_dna.bin")
    meta["parent_A_bytes"] = len(dna_A)
    meta["parent_B_bytes"] = len(dna_B)
    meta["pair_bytes"] = len(dna_A) + len(dna_B)
    meta["parent_A_sha256"] = sha256_file(out_dir / "genome_parent_A.bin")
    meta["parent_B_sha256"] = sha256_file(out_dir / "genome_parent_B.bin")
    meta["n_family"] = N_FAMILY
    (out_dir / "genome_dna_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = dict(
        author="Jarett Dunn (@staccoverflow)",
        seed_base=SEED_BASE,
        n_family=N_FAMILY,
        genome_meta=meta,
        real_celegans=m_real,
        genomic_family=summarize(m_fam),
        baseline_er=summarize(m_er),
        baseline_sbm_4block=summarize(m_sbm),
    )
    (out_dir / "graph_match_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(dict(
        N=N,
        E_chem=E_c,
        E_gap=E_g,
        dna_raw_bytes=meta["raw_bytes"],
        dna_zlib_bytes=meta["zlib_bytes"],
        comp_vs_dense_both=meta["compression_vs_dense_both_raw"],
        comp_vs_sparse=meta["compression_vs_sparse_raw"],
        real_clust=round(m_real["clustering"], 4),
        fam_clust=round(report["genomic_family"]["clustering"]["mean"], 4),
        er_clust=round(report["baseline_er"]["clustering"]["mean"], 4),
        sbm_clust=round(report["baseline_sbm_4block"]["clustering"]["mean"], 4),
        real_recip=round(m_real["reciprocity"], 4),
        fam_recip=round(report["genomic_family"]["reciprocity"]["mean"], 4),
        sbm_recip=round(report["baseline_sbm_4block"]["reciprocity"]["mean"], 4),
        fam_ks=round(report["genomic_family"]["deg_ks_vs_real"]["mean"], 4),
        er_ks=round(report["baseline_er"]["deg_ks_vs_real"]["mean"], 4),
        sbm_ks=round(report["baseline_sbm_4block"]["deg_ks_vs_real"]["mean"], 4),
    ), indent=2))


if __name__ == "__main__":
    main()
