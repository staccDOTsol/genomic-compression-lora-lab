"""Held-out chemical link prediction on the 428-node OpenWorm graph."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import struct
import tempfile
from urllib.request import urlopen

import numpy as np

from genome_plant import encode_genome, load_connectome


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/phase3_connectome.json"
URL = ("https://raw.githubusercontent.com/openworm/c302/"
       "49acae1570131b2592220d5d67750dee8d7ff596/c302/data/herm_full_edgelist.csv")
HEADER = struct.Struct("<4sHBBffffffffffHf")
SEED = 20261230
MASKS = list(itertools.combinations(range(4), 2))


def source():
    meta = json.loads((ROOT / "genome_dna_meta.json").read_bytes())
    with urlopen(URL, timeout=45) as response:
        data = response.read(245464)
    digest = hashlib.sha256(data).hexdigest()
    if digest != meta["source_sha256"] or len(data) != 245463:
        raise ValueError("OpenWorm CSV integrity failure")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "herm_full_edgelist.csv"
        path.write_bytes(data)
        names, types, signs, chem, gap, *_ = load_connectome(path)
    counts = len(names), int((chem > 0).sum()), int(np.triu(gap > 0, 1).sum())
    if counts != (428, 4601, 1257):
        raise ValueError(f"unexpected graph counts {counts}")
    return dict(url=URL, sha256=digest, bytes=len(data), nodes=counts[0],
                directed_chemical=counts[1], undirected_gap=counts[2]), types, signs, chem, gap


def parent(types, signs, train_chem, train_gap, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    chem = train_chem * (rng.random(train_chem.shape) < 0.8)
    keep = np.triu(rng.random(train_gap.shape) < 0.8, 1)
    gap = train_gap * (keep | keep.T)
    packet, _ = encode_genome(types, signs, chem, gap)
    magic, n, rc, rg, su, sv, *_ = HEADER.unpack_from(packet)
    if (magic, n, rc, rg, len(packet)) != (b"DNA1", 428, 4, 2, 4762):
        raise ValueError("unexpected DNA1 format")
    # Skip cell metadata. Stack decoded chemical factors as [U; V].
    uv = np.frombuffer(packet, np.int8, 2*n*rc, HEADER.size+n).reshape(2*n, rc).astype(float)
    uv[:n] *= su
    uv[n:] *= sv
    info = dict(seed=seed, chemical_edges=int((chem > 0).sum()),
                gap_edges=int(np.triu(gap > 0, 1).sum()), bytes=len(packet),
                sha256=hashlib.sha256(packet).hexdigest())
    return uv, info


def average_precision(labels, scores):
    """Non-interpolated AP. Group tied thresholds after removing floating-point noise."""
    if not np.isfinite(scores).all() or not labels.any():
        raise ValueError("invalid evaluation set")
    values = np.round(scores, 12)
    order = np.argsort(-values)
    ends = np.flatnonzero(np.r_[np.diff(values[order]) != 0, True])
    tp = np.cumsum(labels[order])[ends]
    return float(np.dot(np.diff(tp, prepend=0), tp / (ends + 1)) / tp[-1])


def logits(uv):
    u, v = np.vsplit(uv, 2)
    return u @ v.T


def evaluate(fold, test, types, signs, chem, gap):
    train_c, train_g = chem * ~test, gap * ~test
    if not np.array_equal(test, test.T) or test.diagonal().any() or train_c[test].any() or train_g[test].any():
        raise ValueError("dyad leakage")
    a, info_a = parent(types, signs, train_c, train_g, SEED + 2*fold + 1)
    b, info_b = parent(types, signs, train_c, train_g, SEED + 2*fold + 2)
    left, _, right = np.linalg.svd(b.T @ a)
    rotation = left @ right
    aligned = b @ rotation
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(4), atol=1e-12, rtol=0)
    la, lb = logits(a), logits(b)
    np.testing.assert_allclose(logits(aligned), lb, atol=1e-12, rtol=0)
    midpoint = (la + lb) * 0.5
    u, s, vt = np.linalg.svd(midpoint, full_matrices=False)
    rank4 = (u[:, :4] * s[:4]) @ vt[:4]
    edges = train_c > 0
    degree = np.outer(edges.sum(axis=1), edges.sum(axis=0))
    labels = chem[test] > 0
    scores = dict(out_in_degree=degree, parent_a=la, parent_b=lb, mean_logits=midpoint,
                  mean_logits_rank4=rank4)
    ap = {key: average_precision(labels, score[test]) for key, score in scores.items()}
    masks = {}
    independent = {}
    for arm, other in (("raw", b), ("procrustes", aligned)):
        values = []
        for indices in MASKS:
            take_a = np.isin(np.arange(4), indices)
            child = logits(np.where(take_a, a, other))
            complement = logits(np.where(take_a, other, a))
            np.testing.assert_allclose(child + complement, la + lb, atol=1e-12, rtol=0)
            values.append(average_precision(labels, child[test]))
        masks[arm] = values
        ap[arm] = float(np.mean(values))
        # Exploratory control for the pairing itself. Keep each parent's
        # marginal inheritance identical and average the entire Cartesian product.
        halves_a = [logits(a[:, idx])[test] for idx in MASKS]
        halves_b = [logits(other[:, idx])[test] for idx in MASKS]
        independent[arm] = [[average_precision(labels, x+y) for y in halves_b] for x in halves_a]
        ap[arm+"_independent"] = float(np.mean(independent[arm]))
    ap["procrustes_minus_raw"] = ap["procrustes"] - ap["raw"]
    return dict(fold=fold, parent_a=info_a, parent_b=info_b, candidates=labels.size,
                positives=int(labels.sum()), prevalence=float(labels.mean()),
                ap=ap, ap_by_mask=masks, ap_independent_a_by_b=independent)


def run():
    src, types, signs, chem, gap = source()
    i, j = np.triu_indices(len(types), 1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    folds = []
    for fold, indices in enumerate(np.array_split(rng.permutation(len(i)), 5)):
        test = np.zeros_like(chem, dtype=bool)
        test[i[indices], j[indices]] = True
        folds.append(evaluate(fold, test | test.T, types, signs, chem, gap))
    candidates = sum(f["candidates"] for f in folds)
    positives = sum(f["positives"] for f in folds)
    if candidates != len(types) * (len(types) - 1) or positives != src["directed_chemical"]:
        raise ValueError("incomplete test coverage")
    summary = {}
    for key in folds[0]["ap"]:
        values = [f["ap"][key] for f in folds]
        summary[key] = dict(mean=float(np.mean(values)), std=float(np.std(values)))
    return dict(source=src, numpy=np.__version__, split_seed=SEED, rng="PCG64",
                split="5 folds of shuffled unordered dyads, both directions and types withheld",
                parent_sampling="Independent Bernoulli 0.8 on training chemical edges and gap dyads",
                metric="Directed chemical average precision, tied scores rounded to 12 decimals",
                aggregation="Mean over all masks then unweighted mean and population SD across folds",
                candidates=candidates, positives=positives, prevalence=positives/candidates,
                channels_from_a=MASKS, folds=folds, ap_summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recompute and compare without writing")
    args = parser.parse_args()
    result = run()
    data = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.verify:
        if OUTPUT.read_bytes() != data:
            raise SystemExit("recomputed connectome results differ")
    else:
        OUTPUT.write_bytes(data)
    print(json.dumps(result["ap_summary"], indent=2))
    print(OUTPUT.name, len(data), hashlib.sha256(data).hexdigest())
