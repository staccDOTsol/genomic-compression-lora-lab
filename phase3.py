#!/usr/bin/env python3
"""Phase 3. Real, pinned Qwen delta geometry and exact packet accounting.

Run using Python 3.14+ (stdlib zstd) and NumPy. All weights stay in RAM.
"""
import argparse
from compression import zstd
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import struct
from urllib.request import urlopen
import zlib

import numpy as np

import phase3_codec as wire


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/phase3_results.json"
SOURCES = [
    ("EthanChen72/human-choice-qwen2.5-0.5b-lora",
     "ca26d7639ce01394e21761ce5aaf37f4aecc5ab0",
     "dc4f3b98f8c46d75cef3f1e74c401c55840f877b7592a91404305f8dd73b5a7e",
     "fa79d83c669d70d099717f2d12149f38ba3a854995bf161b79c9928676905a53"),
    ("Kishorekumar32/qwen2.5-0.5b-banking77-intent-lora",
     "ccd13613b295aa45aa7e00cfd8bc1a73dd04f05f",
     "25fedebe710b23e9631b34740d1fe77fcc902cdc9a48a3b943c5cb0ab611c462",
     "f1d04887aef7fede9e235fc893d9553563d29553aa065ed476d128d5e203e8cb"),
]
SHAPES = {
    "mlp.down_proj": (896, 4864), "mlp.gate_proj": (4864, 896),
    "mlp.up_proj": (4864, 896), "self_attn.k_proj": (128, 896),
    "self_attn.o_proj": (896, 896), "self_attn.q_proj": (896, 896),
    "self_attn.v_proj": (128, 896),
}
LAYERS, K, R = 24, 8, 4
MASKS = list(itertools.combinations(range(R), R // 2))
TOL = 1e-12


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lossless(data):
    """Stream real gzip and Zstandard frames, verify every byte including EOF."""
    result = {"bytes": len(data), "sha256": sha(data)}
    for name, encoder, decoder in [
        ("gzip9", zlib.compressobj(9, wbits=31), zlib.decompressobj(wbits=31)),
        ("zstd9", zstd.ZstdCompressor(level=9), zstd.ZstdDecompressor()),
    ]:
        encoded = decoded = 0
        view = memoryview(data)
        for i in range(0, len(data) + 262144, 262144):
            frame = encoder.compress(view[i:i+262144]) if i < len(data) else encoder.flush()
            encoded += len(frame)
            block = decoder.decompress(frame)
            check(block == view[decoded:decoded+len(block)], name + " round trip")
            decoded += len(block)
        check(decoder.eof and not decoder.unused_data and decoded == len(data), name + " EOF")
        result[name + "_bytes"] = encoded
    return result


def check_packet(packet, unpack):
    # Exercise failures on the measured packets, without writing any payload.
    damaged = bytearray(packet)
    damaged[len(damaged)//2] ^= 1
    for invalid in (damaged, packet[:-1]):
        try:
            unpack(invalid)
        except ValueError:
            continue
        raise ValueError("corrupt packet accepted")
    return unpack(packet)


def requantize(block):
    return wire.quantize(wire.dequantize(block))


def read_parent(repo, revision, config_hash, model_hash):
    def fetch(name, limit, expected):
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with urlopen(url, timeout=90) as response:
            data = response.read(limit + 1)
        check(len(data) <= limit and sha(data) == expected, f"invalid source {url}")
        return data

    cfg = json.loads(fetch("adapter_config.json", 16384, config_hash))
    check(cfg["peft_type"] == "LORA" and cfg["r"] == 16 and cfg["lora_alpha"] == 32
          and not any(cfg[k] for k in ("rank_pattern", "alpha_pattern", "use_rslora",
                                      "use_dora", "fan_in_fan_out")), "unexpected adapter")
    raw = fetch("adapter_model.safetensors", 35237104, model_hash)
    info = dict(repo=repo, revision=revision, config_sha256=config_hash,
                base=cfg["base_model_name_or_path"], rank=cfg["r"], alpha=cfg["lora_alpha"],
                safetensors=lossless(raw))
    start = 8 + struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:start])
    header.pop("__metadata__", None)

    def tensor(name, shape):
        entry = header.pop(name)
        i, j = entry["data_offsets"]
        check(entry["dtype"] == "F32" and tuple(entry["shape"]) == shape
              and 0 <= i < j <= len(raw)-start and j-i == math.prod(shape)*4, name)
        x = np.frombuffer(raw, "<f4", math.prod(shape), start+i).reshape(shape)
        check(np.isfinite(x).all(), name)
        return x

    groups = {}
    for family, (m, n) in SHAPES.items():
        groups[family] = []
        for i in range(LAYERS):
            key = f"base_model.model.model.layers.{i}.{family}.lora_"
            b = tensor(key + "B.weight", (m, cfg["r"]))
            a = tensor(key + "A.weight", (cfg["r"], n))
            groups[family].append((b, a.T))
    check(not header, "unexpected tensors")
    return info, groups


def spectrum(x, y):
    """Exact thin SVD of x y^T. Left and right singular vectors are columns."""
    q, a = np.linalg.qr(x)
    p, b = np.linalg.qr(y)
    u, s, vt = np.linalg.svd(a @ b.T, full_matrices=False)
    return q @ u, s, p @ vt.T


def basis(spectra, side):
    # Each update has equal energy in the fit, matching macro-average scoring.
    d, r = spectra[0][side].shape
    stack = np.empty((d, len(spectra) * r))
    for i, triple in enumerate(spectra):
        s = triple[1]
        stack[:, i*r:(i+1)*r] = triple[side] * (s / np.linalg.norm(s))
    if d <= stack.shape[1]:
        _, u = np.linalg.eigh(stack @ stack.T)
        basis = u[:, -K:][:, ::-1]
    else:
        values, u = np.linalg.eigh(stack.T @ stack)
        basis = (stack @ u[:, -K:] / np.sqrt(values[-K:]))[:, ::-1]
    # Canonicalize signs before serialization.
    return basis * np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(K)])


def joint_packet(rows, spectra):
    u, v = basis(spectra, 0), basis(spectra, 2)
    blocks = [wire.quantize((u.T @ x) @ (y.T @ v)) for x, y in rows]
    return wire.pack_joint(wire.quantize(u), wire.quantize(v), blocks)


def factor_metrics(target, approx):
    """Cosine and relative Frobenius error of two factored updates."""
    def dot(a, b):
        return float(np.sum((a[0].T @ b[0]) * (a[1].T @ b[1])))

    t, h, ip = dot(target, target), dot(approx, approx), dot(target, approx)
    check(t > 0, "zero target")
    cos = ip / math.sqrt(t*h) if h > 0 else 0.
    return [cos, math.sqrt(max(0., (t+h-2*ip)/t))]


def svd_factors(m, n, components):
    if not components:
        return np.empty((m, 0)), np.empty((n, 0))
    return tuple(np.column_stack([wire.dequantize(b) for b in side])
                 for side in zip(*components))


def svd_menu(rows, spectra):
    """All 17 decoded prefix choices per update, including the zero matrix."""
    m, n = rows[0][0].shape[0], rows[0][1].shape[0]
    menu = []
    for target, (u, s, v) in zip(rows, spectra, strict=True):
        components = [(wire.quantize(u[:, i]*np.sqrt(si)), wire.quantize(v[:, i]*np.sqrt(si)))
                      for i, si in enumerate(s)]
        scores = [factor_metrics(target, svd_factors(m, n, components[:r]))[0]
                  for r in range(len(components)+1)]
        menu.append((components, scores))
    return menu


def allocate(menus, budget):
    """Maximize total cosine for one family or all seven, with all overheads."""
    prices = {f: wire.svd_size(*SHAPES[f], len(menu), 1)
              - wire.svd_size(*SHAPES[f], len(menu), 0) for f, menu in menus.items()}
    size = sum(wire.svd_size(*SHAPES[f], len(menu), 0) for f, menu in menus.items())
    unit = math.gcd(*prices.values())
    check(budget >= size, "rank tables exceed budget")
    cap = (budget-size)//unit
    # dp[b] is the maximum sum for processed tensors using at most b units.
    dp = np.zeros(cap+1)
    history = []
    for family, menu in menus.items():
        price = prices[family]//unit
        for _, scores in menu:
            best = dp.copy()
            choice = np.zeros(cap+1, np.uint8)
            for r, score in enumerate(scores[1:], 1):
                cost = r*price
                if cost > cap:
                    break
                trial = dp[:-cost]+score
                choice[cost:][trial > best[cost:]] = r
                np.maximum(best[cost:], trial, out=best[cost:])
            history.append((family, choice))
            dp = best
    chosen = {f: [] for f in menus}
    remain = cap
    for family, choice in reversed(history):
        rank = int(choice[remain])
        chosen[family].append(rank)
        remain -= rank*(prices[family]//unit)
    return {f: ranks[::-1] for f, ranks in chosen.items()}, dp[cap]


def measure_svd(rows, menu, ranks, budget, name):
    m, n = rows[0][0].shape[0], rows[0][1].shape[0]
    selected = [c[:r] for (c, _), r in zip(menu, ranks, strict=True)]
    packet = wire.pack_svd(m, n, selected, budget)
    dout, din, decoded = check_packet(packet, wire.unpack_svd)
    repacked = [[(requantize(x), requantize(y)) for x, y in row] for row in decoded]
    check((dout, din) == (m, n) and len(packet) == budget
          and wire.pack_svd(m, n, repacked, budget) == packet, "SVD round trip")
    metrics = [factor_metrics(a, svd_factors(m, n, c)) for a, c in zip(rows, decoded, strict=True)]
    return {name: lossless(packet), name+"_ranks": list(map(len, decoded)),
            name+"_padding": budget-wire.svd_size(m, n, len(rows), sum(ranks)),
            name+"_metrics": metrics}


def measure_codecs(family, rows):
    spectra = [spectrum(*pair) for pair in rows]
    joint = joint_packet(rows, spectra)
    u, v, cores = check_packet(joint, wire.unpack_joint)
    check(wire.pack_joint(requantize(u), requantize(v), [requantize(c) for c in cores])
          == joint, "joint round trip")
    u, v = wire.dequantize(u), wire.dequantize(v)
    decoded = [(u @ wire.dequantize(c), v) for c in cores]
    jm = [factor_metrics(a, b) for a, b in zip(rows, decoded, strict=True)]
    stats = dict(joint=lossless(joint), joint_metrics=jm)
    menu = svd_menu(rows, spectra)
    ranks, optimum = allocate({family: menu}, len(joint))
    stats.update(measure_svd(rows, menu, ranks[family], len(joint), "svd"))
    check(abs(sum(x[0] for x in stats["svd_metrics"]) - optimum) < TOL, "decoded SVD objective")
    return stats, decoded, menu


def balanced(matrix):
    """Rank-R SVD with sqrt singular values on both sides."""
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    root = np.sqrt(s[:R])
    return u[:, :R]*root, vt[:R].T*root


def product(pair):
    return pair[0] @ pair[1].T


def halves(pair):
    return [pair[0][:, idx] @ pair[1][:, idx].T for idx in MASKS]


def crossover(target, parents):
    a, b = map(balanced, parents)
    left, _, right = np.linalg.svd(np.vstack(b).T @ np.vstack(a))
    rotation = left @ right
    aligned = tuple(x @ rotation for x in b)
    total = product(a) + product(b)
    mid = total * 0.5
    norm = np.linalg.norm
    nt, nm = norm(target), norm(mid)
    check(nt > 0 and nm > 0, "degenerate midpoint")
    check(norm(rotation.T @ rotation - np.eye(R)) < TOL and
          norm(product(aligned) - product(b)) < TOL*nm, "rotation changed parent")

    def score(child):
        nc = norm(child)
        check(nc > 0, "zero child")
        return [np.sum(child*target)/(nt*nc), norm(child-target)/nt,
                np.sum(child*mid)/(nm*nc), norm(child-mid)/nm]

    results = {"midpoint": score(mid), "midpoint_rank4": score(product(balanced(mid)))}
    for name, other in (("raw", b), ("procrustes", aligned)):
        children = []
        for indices in MASKS:
            mask = np.isin(np.arange(R), indices)
            children.append(product([np.where(mask, x, y) for x, y in zip(a, other)]))
        # The lexicographic reverse of each balanced mask is its complement.
        check(all(norm(c+d-total) < TOL*nm for c, d in zip(children, reversed(children))),
              "complementary children")
        # For balanced +/- signs, off-diagonal covariance is -1/(R-1).
        diffs = [np.outer(a[0][:, j], a[1][:, j]) - np.outer(other[0][:, j], other[1][:, j])
                 for j in range(R)]
        variance = (R*sum(norm(d)**2 for d in diffs)-norm(sum(diffs))**2)/(4*(R-1))
        mse = np.mean([norm(c-target)**2 for c in children])
        check(abs(mse - norm(mid-target)**2 - variance) < TOL*nt**2, "mask variance")
        results[name] = [score(c) for c in children]
        # Exploratory pairing control. Keep the exact same B basis, but choose
        # its two channels independently of A. Integrate over all 6 x 6 choices.
        results[name+"_independent"] = np.mean(
            [score(x+y) for x, y in itertools.product(halves(a), halves(other))], axis=0
        ).tolist()
    return results


def pair_test(a, b, ja, jb):
    # Orthonormal coordinates preserve all products' inner products and SVD.
    # They keep even the largest dense comparison here at only 48 x 48.
    factors = [a, b, ja, jb]
    q, p = [np.linalg.qr(np.hstack(side))[0] for side in zip(*factors)]
    x, y, jx, jy = [(q.T @ u) @ (p.T @ v).T for u, v in factors]
    target = (x+y)*0.5
    check(abs(factor_metrics(a, b)[0] - np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y)))
          < TOL, "coordinate projection")
    return {"joint": crossover(target, [jx, jy]), "direct": crossover(target, [x, y])}


def summarize(families):
    layers = [l for f in families for l in f["layers"]]
    result = {}
    for setting in ("joint", "direct"):
        values = [l[setting] for l in layers]
        raw = np.mean([v["raw"] for v in values], axis=1)
        aligned = np.mean([v["procrustes"] for v in values], axis=1)
        diff = aligned - raw
        ctrl = np.array([v["midpoint_rank4"] for v in values])
        result[setting] = dict(
            raw=raw.mean(axis=0).tolist(), procrustes=aligned.mean(axis=0).tolist(),
            raw_independent=np.mean([v["raw_independent"] for v in values], axis=0).tolist(),
            procrustes_independent=np.mean([v["procrustes_independent"] for v in values], axis=0).tolist(),
            midpoint_rank4=ctrl.mean(axis=0).tolist(),
            midpoint=np.mean([v["midpoint"] for v in values], axis=0).tolist(),
            paired_delta=diff.mean(axis=0).tolist(), delta_sd=diff.std(axis=0).tolist(),
            wins=int(sum(diff[:, 0] > TOL)), losses=int(sum(diff[:, 0] < -TOL)),
            wins_over_rank4=int(sum(aligned[:, 0] > ctrl[:, 0]+TOL)))
    codecs = [f["codec"] for f in families]
    for name in ("joint", "svd", "pooled"):
        metrics = np.array([c[name+"_metrics"] for c in codecs])
        result[name+"_codec"] = dict(
            mean=metrics.mean(axis=(0, 1)).tolist(),
            per_parent=metrics.reshape(-1, 2, LAYERS, 2).mean(axis=(0, 2)).tolist(),
            **{k: sum(c[name][k] for c in codecs) for k in ("bytes", "gzip9_bytes", "zstd9_bytes")})
    for name in ("svd", "pooled"):
        result[name+"_padding"] = sum(c[name+"_padding"] for c in codecs)
    return result


def run():
    sources, groups = zip(*(read_parent(*src) for src in SOURCES))

    def originals(family):
        return [(b.astype(float)*(src["alpha"]/src["rank"]), a.astype(float))
                for src, parent in zip(sources, groups) for b, a in parent[family]]

    families, menus = {}, {}
    for family, shape in SHAPES.items():
        print("Running", family, flush=True)
        rows = originals(family)
        codec, decoded, menus[family] = measure_codecs(family, rows)
        layers = [pair_test(rows[i], rows[LAYERS+i], decoded[i], decoded[LAYERS+i])
                  for i in range(LAYERS)]
        families[family] = dict(shape=shape, codec=codec, layers=layers)

    # Sensitivity to removing the seven separate caps. Charge all seven
    # headers and rank tables, put any remaining padding in the last packet.
    budget = sum(f["codec"]["joint"]["bytes"] for f in families.values())
    ranks, optimum = allocate(menus, budget)
    remaining = budget
    score = 0.
    for family, entry in families.items():
        r = ranks[family]
        cap = (remaining if family == next(reversed(families)) else
               wire.svd_size(*SHAPES[family], len(r), sum(r)))
        pooled = measure_svd(originals(family), menus[family], r, cap, "pooled")
        remaining -= pooled["pooled"]["bytes"]
        score += sum(x[0] for x in pooled["pooled_metrics"])
        entry["codec"].update(pooled)
        entry["summary"] = summarize([entry])
    check(remaining == 0 and abs(score-optimum) < TOL, "pooled SVD objective")

    return dict(
        sources=sources,
        runtime=dict(python=platform.python_version(), numpy=np.__version__,
                     zlib=zlib.ZLIB_RUNTIME_VERSION, zstd=zstd.zstd_version),
        settings=dict(joint_rank=K, crossover_rank=R, layers=LAYERS, channels_from_a=MASKS,
                      order="A layers 0..23, B layers 0..23",
                      metric_order=["cos_original", "rel_frob_original", "cos_mid", "rel_frob_mid"],
                      codec_metric_order=["cos_original", "rel_frob_original"],
                      win_tolerance=TOL, checks="CRC, packet identity, gzip/zstd byte identity, "
                      "decoded SVD optimum, orthogonality, parent invariance, complements, mask MSE"),
        families=families, summary=summarize(list(families.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recompute and compare without writing")
    args = parser.parse_args()
    results = run()
    data = (json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.verify:
        check(OUT.read_bytes() == data, "recomputed Qwen results differ")
    else:
        OUT.write_bytes(data)
    print(json.dumps(results["summary"], indent=2))
    print(OUT.name, len(data), sha(data))
