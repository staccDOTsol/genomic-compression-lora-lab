"""Phase 3 little-endian packets. Only the quantized representation is lossless.

Both formats use a 12-byte header and a trailing CRC32 over all preceding
bytes. Each block is a positive float32 scale followed by C-order int8 data.
"""
import math
import struct
import zlib

import numpy as np


_HEADER = struct.Struct("<4sHHHH")
_CRC = struct.Struct("<I")
_SCALE = struct.Struct("<f")


def quantize(x):
    x = np.asarray(x, dtype=np.float64)
    peak = float(np.max(np.abs(x)))
    scale = np.float32(peak / 127 if peak else 1)
    if not 0 < scale < math.inf:
        raise ValueError("invalid float32 scale")
    return scale, np.clip(np.rint(x / scale), -127, 127).astype(np.int8, order="C")


def dequantize(block):
    scale, q = block
    return q.astype(np.float64) * scale


def _start(magic, n, dout, din, k):
    if not all(1 <= d <= 65535 for d in (n, dout, din)) or not 0 <= k <= 65535:
        raise ValueError("invalid packet dimensions")
    if magic == b"JCB1" and not 1 <= k <= min(dout, din):
        raise ValueError("invalid joint rank")
    return bytearray(_HEADER.pack(magic, n, dout, din, k))


def _finish(body):
    body.extend(_CRC.pack(zlib.crc32(body)))
    return bytes(body)


def _read(packet, expected):
    if len(packet) < _HEADER.size + _CRC.size:
        raise ValueError("truncated packet")
    body = memoryview(packet)[:-_CRC.size]
    if zlib.crc32(body) != _CRC.unpack_from(packet, len(body))[0]:
        raise ValueError("packet CRC mismatch")
    magic, n, dout, din, k = _HEADER.unpack_from(body)
    if magic != expected:
        raise ValueError("unexpected packet type")
    _start(magic, n, dout, din, k)
    return body[_HEADER.size:], n, dout, din, k


def _check(scale, q):
    if not 0 < scale < math.inf or np.any(q == -128):
        raise ValueError("invalid quantized block")


def _put(body, block, shape):
    scale, q = block
    if q.dtype != np.int8 or q.shape != shape:
        raise ValueError("wrong block type or shape")
    scale = np.float32(scale)
    _check(scale, q)
    body.extend(_SCALE.pack(scale))
    body.extend(q.tobytes())


def _take(data, shape):
    size = _SCALE.size + math.prod(shape)
    scale = np.float32(_SCALE.unpack_from(data)[0])
    q = np.frombuffer(data[_SCALE.size:size], dtype=np.int8).reshape(shape)
    _check(scale, q)
    return (scale, q), data[size:]


def pack_joint(u, v, cores):
    """U[dout,k], V[din,k], then one core[k,k] per layer."""
    dout, k = u[1].shape
    din = v[1].shape[0]
    body = _start(b"JCB1", len(cores), dout, din, k)
    _put(body, u, (dout, k))
    _put(body, v, (din, k))
    for core in cores:
        _put(body, core, (k, k))
    return _finish(body)


def unpack_joint(packet):
    data, n, dout, din, k = _read(packet, b"JCB1")
    if len(data) != (n + 2) * _SCALE.size + k * (dout + din + n * k):
        raise ValueError("wrong joint payload length")
    u, data = _take(data, (dout, k))
    v, data = _take(data, (din, k))
    cores = []
    for _ in range(n):
        core, data = _take(data, (k, k))
        cores.append(core)
    return u, v, cores


def svd_size(dout, din, n, total_rank):
    """Unpadded bytes including the rank table, all scales and CRC."""
    return _HEADER.size + n + total_rank * (dout + din + 2 * _SCALE.size) + _CRC.size


def pack_svd(dout, din, rows, budget):
    """One rank byte per layer, paired left/right vectors, then zero padding."""
    ranks = [len(row) for row in rows]
    body = _start(b"PSV1", len(rows), dout, din, sum(ranks))
    if max(ranks) > min(16, dout, din):
        raise ValueError("invalid layer rank")
    padding = budget - svd_size(dout, din, len(rows), sum(ranks))
    if padding < 0:
        raise ValueError("SVD exceeds budget")
    body.extend(ranks)
    for row in rows:
        for left, right in row:
            _put(body, left, (dout,))
            _put(body, right, (din,))
    body.extend(bytes(padding))
    return _finish(body)


def unpack_svd(packet):
    data, n, dout, din, total_rank = _read(packet, b"PSV1")
    if len(packet) < svd_size(dout, din, n, total_rank):
        raise ValueError("truncated SVD payload")
    ranks, data = data[:n], data[n:]
    if sum(ranks) != total_rank or max(ranks) > min(16, dout, din):
        raise ValueError("invalid SVD rank table")
    rows = []
    for rank in ranks:
        row = []
        for _ in range(rank):
            left, data = _take(data, (dout,))
            right, data = _take(data, (din,))
            row.append((left, right))
        rows.append(row)
    if any(data):
        raise ValueError("nonzero SVD padding")
    return dout, din, rows
