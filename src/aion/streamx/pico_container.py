"""AION-STREAM-X: Verified PICO v1, canonical ASCENT PIC2 (and legacy PROMETHEUS PIC2), and PROMPK01 container runtime."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import mmap
from pathlib import Path
import struct
import time
from typing import Any
import numpy as np

MAGIC_V1 = b"PICO"
MAGIC_V2 = b"PIC2"
PROMPK_MAGIC = b"PROMPK01"
VERSION_V1 = 1
MAX_HEADER = 65536
MAX_DIM = 1 << 16
DTYPE_BYTES = {"i8": 1.0, "i4": 0.5, "f16": 2.0, "f32": 4.0}
PIC2_GRU_NAMES = ("w_ih", "w_hh", "b_ih", "b_hh", "head_w", "head_b")
BLOCK_ALIGN = 64


class PicoFormatError(ValueError):
    """Raised when a PICO v1, PIC2, or PROMPK01 container fails structural or checksum validation."""


def pack_i4(q: np.ndarray) -> bytes:
    flat = np.asarray(q, dtype=np.int8).ravel()
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
    lo = (flat[0::2].astype(np.int16) & 0x0F).astype(np.uint8)
    hi = ((flat[1::2].astype(np.int16) & 0x0F) << 4).astype(np.uint8)
    return (lo | hi).tobytes()


def unpack_i4(buf: bytes | memoryview, n: int) -> np.ndarray:
    b = np.frombuffer(buf, dtype=np.uint8)
    lo = (b & 0x0F).astype(np.int8)
    hi = (b >> 4).astype(np.int8)
    v = np.empty(b.size * 2, dtype=np.int8)
    v[0::2] = lo
    v[1::2] = hi
    v[v > 7] -= 16
    return v[:n]


def pack_bitstream_signed(q: np.ndarray, bits: int) -> bytes:
    """LSB-first packed signed integer bitstream (supports INT2, INT3, INT4, INT5)."""
    flat = np.asarray(q, dtype=np.int16).ravel()
    mask = (1 << bits) - 1
    codes = (flat & mask).astype(np.uint16)
    n = flat.size
    total_bits = n * bits
    out = np.zeros((total_bits + 7) // 8, dtype=np.uint8)
    if n == 0:
        return out.tobytes()
    bit_offsets = np.arange(n, dtype=np.int64)[:, None] * bits + np.arange(bits, dtype=np.int64)[None, :]
    bit_vals = ((codes[:, None] >> np.arange(bits, dtype=np.uint16)[None, :]) & 1).astype(np.uint8)
    nz = np.nonzero(bit_vals)
    pos = bit_offsets[nz]
    np.bitwise_or.at(out, pos >> 3, (1 << (pos & 7)).astype(np.uint8))
    return out.tobytes()


def unpack_bitstream_signed(buf: bytes | memoryview, n: int, bits: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.int8)
    b_arr = np.frombuffer(buf, dtype=np.uint8)
    need_bytes = (n * bits + 7) // 8
    if b_arr.size < need_bytes:
        raise PicoFormatError("Truncated bitstream payload")
    bit_offsets = np.arange(n, dtype=np.int64)[:, None] * bits + np.arange(bits, dtype=np.int64)[None, :]
    extracted = ((b_arr[bit_offsets >> 3] >> (bit_offsets & 7)) & 1).astype(np.int16)
    weights = (1 << np.arange(bits, dtype=np.int16))[None, :]
    vals = (extracted * weights).sum(axis=1)
    sign_bit = 1 << (bits - 1)
    vals = np.where(vals >= sign_bit, vals - (1 << bits), vals)
    return vals.astype(np.int8)


def quantize_scaled(
    w: np.ndarray,
    bits: int = 4,
    mode: str = "row",
    group_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantise 2D float32 matrix with matrix-wise, row-wise, or group-wise FP16 scales."""
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    rows, cols = arr.shape
    if bits == 1:
        # Binary control {-1, +1}
        sc = np.maximum(np.mean(np.abs(arr), axis=1), 2.0**-24).astype("<f2")
        q = np.where(arr >= 0, 1, -1).astype(np.int8)
        return q, sc
    if bits == 158:
        # Balanced ternary {-1, 0, +1} (BitNet b1.58 / PleccNet control)
        sc = np.maximum(np.mean(np.abs(arr), axis=1), 2.0**-24).astype("<f2")
        q = np.clip(np.rint(arr / sc.astype(np.float32)[:, None]), -1, 1).astype(np.int8)
        return q, sc

    qmax = (1 << (bits - 1)) - 1
    # Clamp the final scale, not the peak, so f16 serialization cannot round it to zero.
    min_scale = 2.0**-24
    if mode == "matrix":
        peak = max(float(np.max(np.abs(arr))), 2.0**-24)
        sc_f16 = np.full(rows, np.float16(max(peak / qmax, min_scale)), dtype="<f2")
        q = np.clip(np.rint(arr / sc_f16.astype(np.float32)[:, None]), -qmax, qmax).astype(np.int8)
        return q, sc_f16
    if mode == "group":
        n_groups = (cols + group_size - 1) // group_size
        sc_f16 = np.zeros((rows, n_groups), dtype="<f2")
        q = np.zeros((rows, cols), dtype=np.int8)
        for g in range(n_groups):
            c0, c1 = g * group_size, min(cols, (g + 1) * group_size)
            peaks = np.maximum(np.max(np.abs(arr[:, c0:c1]), axis=1), 2.0**-24)
            sg = np.maximum(peaks / qmax, min_scale).astype("<f2")
            sc_f16[:, g] = sg
            q[:, c0:c1] = np.clip(np.rint(arr[:, c0:c1] / sg.astype(np.float32)[:, None]), -qmax, qmax).astype(np.int8)
        return q, sc_f16

    peaks = np.maximum(np.max(np.abs(arr), axis=1), 2.0**-24)
    sc_f16 = np.maximum(peaks / qmax, min_scale).astype("<f2")
    q = np.clip(np.rint(arr / sc_f16.astype(np.float32)[:, None]), -qmax, qmax).astype(np.int8)
    return q, sc_f16


def parse_pico(data: bytes | memoryview, verify: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Parse either PICO v1 or PIC2 v2 (auto-detecting canonical ASCENT PIC2 and legacy PROMETHEUS PIC2)."""
    raw = bytes(data)
    if len(raw) < 16:
        raise PicoFormatError("File too small for PICO/PIC2 header")
    if raw[:4] == MAGIC_V2:
        return parse_pico_v2(raw, verify=verify)
    if raw[:4] == MAGIC_V1:
        return parse_pico_v1(raw, verify=verify)
    raise PicoFormatError(f"Invalid magic {raw[:4]!r}")


def parse_pico_v1(raw_bytes: bytes, verify: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if len(raw_bytes) < 12 + 32:
        raise PicoFormatError("PICO v1 file too small")
    magic, ver, flags, hlen = struct.unpack_from("<4sHHI", raw_bytes, 0)
    if magic != MAGIC_V1 or ver != VERSION_V1 or flags != 0:
        raise PicoFormatError(f"Unsupported PICO v1 header: magic={magic!r} ver={ver} flags={flags}")
    if hlen == 0 or hlen > MAX_HEADER or 12 + hlen > len(raw_bytes) - 32:
        raise PicoFormatError("Invalid PICO v1 header length")
    if verify and hashlib.sha256(raw_bytes[:-32]).digest() != raw_bytes[-32:]:
        raise PicoFormatError("PICO v1 SHA-256 checksum mismatch")
    try:
        hdr = json.loads(raw_bytes[12 : 12 + hlen].decode("utf-8"))
    except Exception as exc:
        raise PicoFormatError(f"Invalid PICO v1 JSON header: {exc}") from exc
    if not isinstance(hdr, dict) or "model" not in hdr or "tensors" not in hdr:
        raise PicoFormatError("Missing model or tensors in PICO v1 header")
    p0 = ((12 + hlen + 7) // 8) * 8
    plen = len(raw_bytes) - 32 - p0
    if plen < 0:
        raise PicoFormatError("Negative payload length")
    tensors: dict[str, np.ndarray] = {}
    for t in hdr["tensors"]:
        shape = t.get("shape")
        dt = t.get("dtype")
        if dt not in DTYPE_BYTES or not isinstance(shape, list) or len(shape) != 2:
            raise PicoFormatError(f"Invalid tensor descriptor {t}")
        rows, cols = shape
        if not (isinstance(rows, int) and isinstance(cols, int) and 0 < rows <= MAX_DIM and 0 < cols <= MAX_DIM):
            raise PicoFormatError("Tensor dimensions out of bounds")
        n = rows * cols
        need = int(np.ceil(n * DTYPE_BYTES[dt]))
        o, nb = int(t["offset"]), int(t["nbytes"])
        if nb != need or o < 0 or o + nb > plen:
            raise PicoFormatError(f"Out-of-bounds payload for {t.get('name')}")
        sl = raw_bytes[p0 + o : p0 + o + nb]
        if dt == "f32":
            w = np.frombuffer(sl, dtype="<f4").astype(np.float32)
        elif dt == "f16":
            w = np.frombuffer(sl, dtype="<f2").astype(np.float32)
        else:
            q = np.frombuffer(sl, dtype=np.int8) if dt == "i8" else unpack_i4(sl, n)
            s = t.get("scale")
            if not isinstance(s, dict) or s.get("nbytes") != 2 * rows:
                raise PicoFormatError(f"Invalid scale descriptor for {t.get('name')}")
            so, snb = int(s["offset"]), int(s["nbytes"])
            if so < 0 or so + snb > plen:
                raise PicoFormatError(f"Out-of-bounds scale for {t.get('name')}")
            sc = np.frombuffer(raw_bytes[p0 + so : p0 + so + snb], dtype="<f2").astype(np.float32)
            w = (q.astype(np.float32).reshape(rows, cols) * sc[:, None]).ravel()
        if not np.all(np.isfinite(w)):
            raise PicoFormatError(f"Non-finite decoded values in {t.get('name')}")
        tensors[t["name"]] = w.reshape(rows, cols).copy()
    return hdr, tensors


def export_pico_v1(
    path: str | Path | None,
    model_cfg: dict[str, Any],
    tensors: dict[str, np.ndarray],
    dtypes: dict[str, str] | None = None,
    scale_mode: str = "row",
    meta: dict[str, Any] | None = None,
) -> bytes:
    dtypes = dtypes or {}
    payload_chunks: list[bytes] = []
    entries: list[dict[str, Any]] = []
    off = 0
    for name, arr in tensors.items():
        w = np.asarray(arr, dtype=np.float32)
        if w.ndim == 1:
            w = w[None, :]
        rows, cols = w.shape
        dt = dtypes.get(name, "f16" if rows == 1 else "i4")
        ent: dict[str, Any] = {"name": name, "dtype": dt, "shape": [int(rows), int(cols)]}
        if dt == "f32":
            raw = w.astype("<f4").tobytes()
            ent["offset"], ent["nbytes"] = off, len(raw)
            payload_chunks.append(raw)
            off += len(raw)
        elif dt == "f16":
            raw = w.astype("<f2").tobytes()
            ent["offset"], ent["nbytes"] = off, len(raw)
            payload_chunks.append(raw)
            off += len(raw)
        elif dt in ("i8", "i4"):
            bits = 8 if dt == "i8" else 4
            q, sc = quantize_scaled(w, bits=bits, mode=scale_mode)
            sc_b = sc.tobytes()
            ent["scale"] = {"offset": off, "nbytes": len(sc_b)}
            payload_chunks.append(sc_b)
            off += len(sc_b)
            raw = q.astype(np.int8).tobytes() if dt == "i8" else pack_i4(q)
            ent["offset"], ent["nbytes"] = off, len(raw)
            payload_chunks.append(raw)
            off += len(raw)
        else:
            raise PicoFormatError(f"Unsupported PICO v1 dtype {dt!r}")
        entries.append(ent)
    hdr_b = json.dumps({"model": model_cfg, "tensors": entries, "meta": meta or {}}, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack("<4sHHI", MAGIC_V1, VERSION_V1, 0, len(hdr_b)) + hdr_b
    pad = ((len(prefix) + 7) // 8) * 8 - len(prefix)
    body = prefix + (b"\x00" * pad) + b"".join(payload_chunks)
    blob = body + hashlib.sha256(body).digest()
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    return blob


def export_pico_v2(
    path: str | Path | None,
    in_dim: int,
    hidden: int,
    out_dim: int,
    tensors: dict[str, np.ndarray],
    dtypes: dict[str, int] | None = None,
    default_weight_bits: int = 4,
    default_bias_bits: int = 16,
) -> bytes:
    """Export canonical ASCENT PIC2 container (docs/PICO_V2.md, 60-byte total framing overhead)."""
    if not (1 <= in_dim <= 4096 and 1 <= hidden <= 4096 and 1 <= out_dim <= 256):
        raise PicoFormatError("PIC2 dimensions out of canonical range")
    dtypes = dtypes or {}
    expected_shapes = [
        (3 * hidden, in_dim),
        (3 * hidden, hidden),
        (1, 3 * hidden),
        (1, 3 * hidden),
        (out_dim, hidden),
        (1, out_dim),
    ]
    header = struct.pack("<4sBBHHHBBH", MAGIC_V2, 2, 0, in_dim, hidden, out_dim, 6, 0, 0)
    descs: list[bytes] = []
    chunks: list[bytes] = []
    for tid, (name, exp_shape) in enumerate(zip(PIC2_GRU_NAMES, expected_shapes)):
        w = np.asarray(tensors[name], dtype=np.float32)
        if w.ndim == 1:
            w = w[None, :]
        if w.shape != exp_shape:
            raise PicoFormatError(f"PIC2 shape mismatch for {name}: got {w.shape}, expected {exp_shape}")
        rows, cols = exp_shape
        code = int(dtypes.get(name, default_bias_bits if rows == 1 else default_weight_bits))
        if code == 32:
            raw = w.astype("<f4").tobytes()
        elif code == 16:
            raw = w.astype("<f2").tobytes()
        elif code == 8:
            q, sc = quantize_scaled(w, bits=8, mode="row")
            raw = sc.tobytes() + q.astype(np.int8).tobytes()
        elif code in (2, 3, 4):
            q, sc = quantize_scaled(w, bits=code, mode="row")
            raw = sc.tobytes() + pack_bitstream_signed(q, bits=code)
        else:
            raise PicoFormatError(f"Unsupported PIC2 dtype code {code}")
        descs.append(struct.pack("<BBHH", tid, code, rows, cols))
        chunks.append(raw)
    body = header + b"".join(descs) + b"".join(chunks)
    blob = body + hashlib.sha256(body).digest()[:8]
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    return blob


def parse_pico_v2(raw: bytes, verify: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Parse canonical ASCENT PIC2 (n_tensors==6 at byte 12) or legacy PROMETHEUS PIC2 (byte 12==0)."""
    if len(raw) < 16 + 36 + 8:
        raise PicoFormatError("PIC2 file too small")
    if raw[:4] != MAGIC_V2:
        raise PicoFormatError("Bad PIC2 magic")
    if verify and hashlib.sha256(raw[:-8]).digest()[:8] != raw[-8:]:
        raise PicoFormatError("PIC2 8-byte SHA-256 checksum mismatch")

    expected_shapes_fn = lambda i_d, h_d, o_d: [
        (3 * h_d, i_d),
        (3 * h_d, h_d),
        (1, 3 * h_d),
        (1, 3 * h_d),
        (o_d, h_d),
        (1, o_d),
    ]

    if raw[12] == 6:
        # Canonical ASCENT PIC2
        _m, ver, kind, in_dim, hidden, out_dim, n_t, flags, resv = struct.unpack_from("<4sBBHHHBBH", raw, 0)
        if ver != 2 or kind != 0 or n_t != 6 or flags != 0 or resv != 0:
            raise PicoFormatError("Unsupported ASCENT PIC2 header fields")
        if not (1 <= in_dim <= 4096 and 1 <= hidden <= 4096 and 1 <= out_dim <= 256):
            raise PicoFormatError("PIC2 dimensions out of bounds")
        exp_shapes = expected_shapes_fn(in_dim, hidden, out_dim)
        p_off = 16 + 36
        payload_end = len(raw) - 8
        tensors: dict[str, np.ndarray] = {}
        t_meta: list[dict[str, Any]] = []
        for idx, (name, exp_s) in enumerate(zip(PIC2_GRU_NAMES, exp_shapes)):
            tid, code, rows, cols = struct.unpack_from("<BBHH", raw, 16 + 6 * idx)
            if tid != idx or (rows, cols) != exp_s or code not in (2, 3, 4, 8, 16, 32):
                raise PicoFormatError(f"Invalid PIC2 descriptor at slot {idx}")
            n = rows * cols
            if code == 32:
                nb = 4 * n
                if p_off + nb > payload_end:
                    raise PicoFormatError("Truncated PIC2 f32 tensor")
                arr = np.frombuffer(raw[p_off : p_off + nb], dtype="<f4").astype(np.float32).reshape(rows, cols).copy()
            elif code == 16:
                nb = 2 * n
                if p_off + nb > payload_end:
                    raise PicoFormatError("Truncated PIC2 f16 tensor")
                arr = np.frombuffer(raw[p_off : p_off + nb], dtype="<f2").astype(np.float32).reshape(rows, cols).copy()
            else:
                sc_nb = 2 * rows
                q_nb = n if code == 8 else (n * code + 7) // 8
                nb = sc_nb + q_nb
                if p_off + nb > payload_end:
                    raise PicoFormatError("Truncated PIC2 quantised tensor")
                sc = np.frombuffer(raw[p_off : p_off + sc_nb], dtype="<f2").astype(np.float32)
                q_buf = raw[p_off + sc_nb : p_off + nb]
                q = np.frombuffer(q_buf, dtype=np.int8) if code == 8 else unpack_bitstream_signed(q_buf, n, code)
                arr = (q.astype(np.float32).reshape(rows, cols) * sc[:, None]).astype(np.float32)
            p_off += nb
            tensors[name] = arr
            t_meta.append({"name": name, "dtype_code": code, "shape": [rows, cols], "nbytes": nb})
        if p_off != payload_end:
            raise PicoFormatError("Trailing unexpected bytes in PIC2 payload")
        return {"format": "PIC2_ASCENT", "model": {"kind": "gru", "in_dim": in_dim, "hidden": hidden, "out_dim": out_dim}, "tensors": t_meta}, tensors

    # Legacy PROMETHEUS-PRIME PIC2 fallback
    _m, ver, in_dim, hidden, out_dim, r0, r1 = struct.unpack_from("<4sHHHHHH", raw, 0)
    if ver != 2 or r0 != 0 or r1 != 0:
        raise PicoFormatError("Invalid legacy PIC2 header")
    exp_shapes = expected_shapes_fn(in_dim, hidden, out_dim)
    p_off = 16 + 36
    payload_end = len(raw) - 8
    tensors = {}
    t_meta = []
    for idx, (name, (rows, cols)) in enumerate(zip(PIC2_GRU_NAMES, exp_shapes)):
        code, z, nb = struct.unpack_from("<BBI", raw, 16 + 6 * idx)
        if z != 0 or p_off + nb > payload_end:
            raise PicoFormatError("Invalid legacy PIC2 descriptor")
        chunk = raw[p_off : p_off + nb]
        n = rows * cols
        if code == 32:
            arr = np.frombuffer(chunk, dtype="<f4").astype(np.float32).reshape(rows, cols).copy()
        elif code == 16:
            arr = np.frombuffer(chunk, dtype="<f2").astype(np.float32).reshape(rows, cols).copy()
        elif code == 8:
            sc = np.frombuffer(chunk[: 2 * rows], dtype="<f2").astype(np.float32)
            q = np.frombuffer(chunk[2 * rows :], dtype=np.int8)
            arr = (q.astype(np.float32).reshape(rows, cols) * sc[:, None]).astype(np.float32)
        elif code in (2, 3, 4):
            sc = np.frombuffer(chunk[: 2 * rows], dtype="<f2").astype(np.float32)
            q = unpack_bitstream_signed(chunk[2 * rows :], n, code)
            arr = (q.astype(np.float32).reshape(rows, cols) * sc[:, None]).astype(np.float32)
        else:
            raise PicoFormatError(f"Unknown legacy PIC2 code {code}")
        p_off += nb
        tensors[name] = arr
        t_meta.append({"name": name, "dtype_code": code, "shape": [rows, cols], "nbytes": nb})
    if p_off != payload_end:
        raise PicoFormatError("Trailing bytes in legacy PIC2")
    return {"format": "PIC2_LEGACY_PROMETHEUS", "model": {"kind": "gru", "in_dim": in_dim, "hidden": hidden, "out_dim": out_dim}, "tensors": t_meta}, tensors


class PicoNumpyAgent:
    """Compatible standalone NumPy GRU / Connectome runtime matching SONAPSE-PICO & C99 bit-parity."""

    def __init__(self, path_or_bytes: str | Path | bytes) -> None:
        if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
            raw = bytes(path_or_bytes)
        else:
            raw = Path(path_or_bytes).read_bytes()
        self.file_bytes = len(raw)
        self.file_sha256 = hashlib.sha256(raw).hexdigest()
        self.hdr, self.t = parse_pico(raw, verify=True)
        self.cfg = self.hdr["model"]
        self.kind = self.cfg["kind"]
        if self.kind == "connectome":
            self.R = int(self.cfg["regions"])
            self.Hr = int(self.cfg["region_size"])
            self.edges = [tuple(e) for e in self.cfg["edges"]]
            for d, s in self.edges:
                if not (0 <= d < self.R and 0 <= s < self.R):
                    raise PicoFormatError("Connectome edge out of range")
        self.h: np.ndarray | None = None
        self.logits: np.ndarray | None = None

    @property
    def param_count(self) -> int:
        return sum(int(arr.size) for arr in self.t.values())

    def reset(self, batch: int = 1) -> None:
        n = int(self.cfg["hidden"]) if self.kind == "gru" else (self.R * self.Hr)
        self.h = np.zeros((int(batch), n), dtype=np.float32)

    def step_logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        if self.h is None or self.h.shape[0] != x.shape[0]:
            self.reset(x.shape[0])
        assert self.h is not None
        T = self.t
        if self.kind == "gru":
            H = int(self.cfg["hidden"])
            gi = x @ T["w_ih"].T + T["b_ih"][0]
            gh = self.h @ T["w_hh"].T + T["b_hh"][0]
            r = 1.0 / (1.0 + np.exp(-np.clip(gi[:, :H] + gh[:, :H], -40.0, 40.0)))
            z = 1.0 / (1.0 + np.exp(-np.clip(gi[:, H : 2 * H] + gh[:, H : 2 * H], -40.0, 40.0)))
            n = np.tanh(gi[:, 2 * H :] + r * gh[:, 2 * H :])
            self.h = ((1.0 - z) * n + z * self.h).astype(np.float32)
            out = self.h
        else:
            R, H = self.R, self.Hr
            N = R * H
            xi = x @ T["w_in"].T + T["b_in"][0]
            hr = self.h.reshape(-1, R, H)
            zc = np.zeros((x.shape[0], R, H), dtype=np.float32)
            zg = np.zeros_like(zc)
            for k, (d, s) in enumerate(self.edges):
                W = T[f"blk{k}"]
                zc[:, d] += hr[:, s] @ W[:H].T
                zg[:, d] += hr[:, s] @ W[H:].T
            g = 1.0 / (1.0 + np.exp(-np.clip(xi[:, N:] + zg.reshape(-1, N), -40.0, 40.0)))
            self.h = ((1.0 - g) * self.h + g * np.tanh(xi[:, :N] + zc.reshape(-1, N))).astype(np.float32)
            out = self.h[:, -H:]
        logits = (out @ T["head_w"].T + T["head_b"][0]).astype(np.float32)
        self.logits = logits
        return logits[0] if single else logits

    def step(self, obs: np.ndarray) -> np.ndarray | int:
        logits = self.step_logits(obs)
        if logits.ndim == 1:
            return int(np.argmax(logits))
        return logits.argmax(axis=-1)


def _align64(n: int) -> int:
    return ((n + BLOCK_ALIGN - 1) // BLOCK_ALIGN) * BLOCK_ALIGN


def write_prompk01(
    path: str | Path,
    resident_tensors: dict[str, np.ndarray],
    expert_blocks: dict[str, dict[str, np.ndarray]],
    precision_map: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write 64-byte-aligned SHA-256-verified PROMPK01 specialist package compatible with PROMETHEUS-PRIME."""
    precision_map = precision_map or {}
    all_blocks: dict[str, dict[str, np.ndarray]] = {"resident": resident_tensors, **expert_blocks}
    encoded: list[tuple[str, bytes, list[dict[str, Any]]]] = []
    for bname, tensors in all_blocks.items():
        b_chunks: list[bytes] = []
        t_descs: list[dict[str, Any]] = []
        off = 0
        default_dt = "f16" if bname == "resident" else precision_map.get(bname, "i4")
        for tname, arr in tensors.items():
            w = np.asarray(arr, dtype=np.float32)
            if w.ndim == 1:
                w = w[None, :]
            rows, cols = w.shape
            dt = precision_map.get(f"{bname}.{tname}", "f16" if rows == 1 else default_dt)
            if dt in ("f32", "f16"):
                raw = w.astype("<f4" if dt == "f32" else "<f2").tobytes()
                t_descs.append({"name": tname, "dtype": dt, "shape": [rows, cols], "offset": off, "nbytes": len(raw)})
                b_chunks.append(raw)
                off += len(raw)
            elif dt in ("i8", "i4"):
                bits = 8 if dt == "i8" else 4
                q, sc = quantize_scaled(w, bits=bits, mode="row")
                sc_b = sc.tobytes()
                q_b = q.astype(np.int8).tobytes() if dt == "i8" else pack_i4(q)
                raw = sc_b + q_b
                t_descs.append({"name": tname, "dtype": dt, "shape": [rows, cols], "offset": off, "nbytes": len(raw), "scale_nbytes": len(sc_b)})
                b_chunks.append(raw)
                off += len(raw)
            else:
                raise PicoFormatError(f"Unsupported PROMPK01 dtype {dt}")
        encoded.append((bname, b"".join(b_chunks), t_descs))

    block_entries = []
    rel_off = 0
    padded: list[bytes] = []
    for bname, blob, t_descs in encoded:
        block_entries.append({
            "block": bname,
            "rel_offset": rel_off,
            "byte_length": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "tensors": t_descs,
        })
        plen = _align64(len(blob))
        padded.append(blob + b"\x00" * (plen - len(blob)))
        rel_off += plen

    idx_b = json.dumps({"format": "PROMPK01", "metadata": metadata or {}, "blocks": block_entries}, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack("<8sII", PROMPK_MAGIC, len(idx_b), 0) + idx_b
    start = _align64(len(prefix))
    full = prefix + (b"\x00" * (start - len(prefix))) + b"".join(padded)
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(full)
    return {
        "path": str(out_p),
        "total_disk_bytes": len(full),
        "file_sha256": hashlib.sha256(full).hexdigest(),
        "num_blocks": len(block_entries),
        "block_region_start": start,
    }


class DiskBackedPromPack:
    """Memory-mapped PROMPK01 reader with bounded LRU specialist residency and strict Disk vs Resident RAM separation."""

    def __init__(self, path: str | Path, max_cached_experts: int = 2) -> None:
        self.path = Path(path)
        self.max_cached_experts = max(1, int(max_cached_experts))
        self._fh = self.path.open("rb")
        self.total_disk_bytes = self.path.stat().st_size
        if self.total_disk_bytes < 16:
            self._fh.close()
            raise PicoFormatError("PROMPK01 file too small")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        magic, idx_len, _flags = struct.unpack_from("<8sII", self._mm, 0)
        if magic != PROMPK_MAGIC or 16 + idx_len > self.total_disk_bytes:
            self.close()
            raise PicoFormatError("Corrupt PROMPK01 header")
        try:
            self.index = json.loads(bytes(self._mm[16 : 16 + idx_len]).decode("utf-8"))
            if not isinstance(self.index, dict) or not isinstance(self.index.get("blocks"), list):
                raise PicoFormatError("Malformed PROMPK01 index schema")
            self.block_region_start = _align64(16 + idx_len)
            self.blocks_meta = {b["block"]: b for b in self.index["blocks"]}
            self._verified: set[str] = set()
            self._lru: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
            self.cache_hits = 0
            self.cache_misses = 0
            self.evictions = 0
            self.load_latencies_us: list[float] = []
            self.resident = self._decode_block("resident")
        except PicoFormatError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise PicoFormatError(f"Malformed PROMPK01 package: {exc}") from exc

    def _decode_block(self, bname: str) -> dict[str, np.ndarray]:
        if bname not in self.blocks_meta:
            raise KeyError(f"Unknown block {bname!r}")
        t0 = time.perf_counter()
        bm = self.blocks_meta[bname]
        s = self.block_region_start + int(bm["rel_offset"])
        e = s + int(bm["byte_length"])
        if e > self.total_disk_bytes:
            raise PicoFormatError("PROMPK01 block exceeds file size")
        raw = bytes(self._mm[s:e])
        if bname not in self._verified:
            if hashlib.sha256(raw).hexdigest() != bm["sha256"]:
                raise PicoFormatError(f"SHA-256 mismatch on PROMPK01 block {bname}")
            self._verified.add(bname)
        out: dict[str, np.ndarray] = {}
        for td in bm["tensors"]:
            r, c = td["shape"]
            o, nb = int(td["offset"]), int(td["nbytes"])
            chunk = raw[o : o + nb]
            dt = td["dtype"]
            if dt == "f32":
                arr = np.frombuffer(chunk, dtype="<f4").astype(np.float32).reshape(r, c).copy()
            elif dt == "f16":
                arr = np.frombuffer(chunk, dtype="<f2").astype(np.float32).reshape(r, c).copy()
            else:
                s_nb = int(td["scale_nbytes"])
                sc = np.frombuffer(chunk[:s_nb], dtype="<f2").astype(np.float32)
                q = np.frombuffer(chunk[s_nb:], dtype=np.int8) if dt == "i8" else unpack_i4(chunk[s_nb:], r * c)
                arr = (q.astype(np.float32).reshape(r, c) * sc[:, None]).astype(np.float32)
            out[td["name"]] = arr
        self.load_latencies_us.append((time.perf_counter() - t0) * 1e6)
        return out

    @property
    def active_resident_ram_bytes(self) -> int:
        res_b = sum(int(v.nbytes) for v in self.resident.values())
        lru_b = sum(sum(int(v.nbytes) for v in blk.values()) for blk in self._lru.values())
        return res_b + lru_b

    def get_expert(self, bname: str) -> dict[str, np.ndarray]:
        if bname == "resident":
            return self.resident
        if bname in self._lru:
            self.cache_hits += 1
            self._lru.move_to_end(bname)
            return self._lru[bname]
        self.cache_misses += 1
        blk = self._decode_block(bname)
        self._lru[bname] = blk
        while len(self._lru) > self.max_cached_experts:
            self._lru.popitem(last=False)
            self.evictions += 1
        return blk

    def evict_oldest(self) -> bool:
        if self._lru:
            self._lru.popitem(last=False)
            self.evictions += 1
            return True
        return False

    def close(self) -> None:
        try:
            self._mm.close()
        except Exception:
            pass
        try:
            self._fh.close()
        except Exception:
            pass
