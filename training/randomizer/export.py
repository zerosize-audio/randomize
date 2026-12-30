"""Binary `.igfx` v1 exporter, quantizer (`f32`/`f16`/`q8_0`), loader, and Rust parity helper."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np

from .manifest import SynthManifest
from .weights import FlowBlockWeights, FlowConfig, IgfxWeights

IGFX_MAGIC = b"IGFX"
IGFX_VERSION = 1

DTYPE_TO_CODE = {"f32": 0, "f16": 1, "q8": 2, "q8_0": 2}


def _pack_matrix(buf: bytearray, mat: np.ndarray, dtype_code: int) -> None:
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    rows, cols = arr.shape
    if dtype_code == 0:
        buf.extend(arr.astype("<f4").tobytes())
    elif dtype_code == 1:
        buf.extend(arr.astype("<f2").tobytes())
    elif dtype_code == 2:
        # Per-row symmetric int8 quantization: [f32 scale][cols x i8]
        for r in range(rows):
            row = arr[r]
            max_abs = float(np.max(np.abs(row)))
            scale = max_abs / 127.0 if max_abs > 1e-12 else 0.0
            buf.extend(struct.pack("<f", scale))
            if scale > 0.0:
                q = np.clip(np.rint(row / scale), -127, 127).astype(np.int8)
            else:
                q = np.zeros(cols, dtype=np.int8)
            buf.extend(q.tobytes())
    else:
        raise ValueError(f"Unsupported weight_dtype code: {dtype_code}")


def _pack_bias(buf: bytearray, vec: np.ndarray) -> None:
    buf.extend(np.ascontiguousarray(vec, dtype="<f4").tobytes())


def export_igfx_file(
    weights: IgfxWeights,
    manifest: SynthManifest,
    out_path: str | Path,
    dtype: str = "q8_0",
    model_name: str | None = None,
) -> Path:
    """Exports trained `IgfxWeights` + `SynthManifest` to a verified `.igfx` v1 binary file."""
    dtype_code = DTYPE_TO_CODE[dtype.lower()]
    cfg = weights.cfg
    name_str = model_name or f"igfx-{manifest.synth}"
    name_bytes = name_str.encode("utf-8")[:30]
    name_padded = name_bytes + b"\x00" * (30 - len(name_bytes))
    flags = 1 if cfg.use_midpoint else 0

    buf = bytearray()
    # Section A: 64-byte header
    buf.extend(
        struct.pack(
            "<4sHHQHHHHHHHHBB30s",
            IGFX_MAGIC,
            IGFX_VERSION,
            flags,
            manifest.schema_hash,
            cfg.num_categories,
            len(manifest.active_params),
            cfg.vec_dim,
            cfg.hidden_dim,
            cfg.ff_dim,
            cfg.num_layers,
            cfg.time_dim,
            cfg.flow_steps,
            dtype_code,
            len(name_bytes),
            name_padded,
        )
    )
    assert len(buf) == 64

    # Section B: Parameter Descriptor Table (24 bytes each)
    for p in manifest.active_params:
        buf.extend(
            struct.pack(
                "<HBBHHfffI",
                p.param_index,
                p.kind_code,
                p.scope_id,
                p.vec_offset,
                p.vec_width,
                float(p.min_val),
                float(p.max_val),
                float(p.default_val),
                p.name_hash,
            )
        )

    # Section C: Canonical Weights Stream
    _pack_matrix(buf, weights.cat_emb, dtype_code)
    _pack_matrix(buf, weights.time_w1, dtype_code)
    _pack_bias(buf, weights.time_b1)
    _pack_matrix(buf, weights.time_w2, dtype_code)
    _pack_bias(buf, weights.time_b2)
    _pack_matrix(buf, weights.in_w, dtype_code)
    _pack_bias(buf, weights.in_b)

    for blk in weights.blocks:
        _pack_matrix(buf, blk.film_w, dtype_code)
        _pack_bias(buf, blk.film_b)
        _pack_matrix(buf, blk.w1, dtype_code)
        _pack_bias(buf, blk.b1)
        _pack_matrix(buf, blk.w2, dtype_code)
        _pack_bias(buf, blk.b2)

    _pack_matrix(buf, weights.out_w, dtype_code)
    _pack_bias(buf, weights.out_b)

    # Section D: Trailing IEEE CRC32
    crc = zlib.crc32(buf) & 0xFFFFFFFF
    buf.extend(struct.pack("<I", crc))

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(buf))
    return target


def load_igfx_file(path: str | Path) -> tuple[dict[str, object], IgfxWeights]:
    """Reads and CRC-verifies an `.igfx` v1 binary back into dequantized `IgfxWeights`."""
    raw = Path(path).read_bytes()
    if len(raw) < 68:
        raise ValueError("IGFX binary truncated")
    expected_crc = struct.unpack_from("<I", raw, len(raw) - 4)[0]
    actual_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
    if expected_crc != actual_crc:
        raise ValueError(f"CRC mismatch: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}")

    (
        magic,
        version,
        flags,
        schema_hash,
        num_categories,
        num_params,
        vec_dim,
        hidden_dim,
        ff_dim,
        num_layers,
        time_dim,
        flow_steps,
        dtype_code,
        name_len,
        name_raw,
    ) = struct.unpack_from("<4sHHQHHHHHHHHBB30s", raw, 0)

    if magic != IGFX_MAGIC or version != IGFX_VERSION:
        raise ValueError(f"Bad IGFX header: magic={magic!r}, version={version}")
    model_name = name_raw[:name_len].decode("utf-8")

    pos = 64
    params_meta = []
    for _ in range(num_params):
        p_idx, kind_code, scope_id, vec_off, vec_w, min_v, max_v, def_v, name_h = struct.unpack_from(
            "<HBBHHfffI", raw, pos
        )
        pos += 24
        params_meta.append(
            {
                "param_index": p_idx,
                "kind_code": kind_code,
                "scope_id": scope_id,
                "vec_offset": vec_off,
                "vec_width": vec_w,
                "min_val": min_v,
                "max_val": max_v,
                "default_val": def_v,
                "name_hash": name_h,
            }
        )

    def read_mat(rows: int, cols: int) -> np.ndarray:
        nonlocal pos
        if dtype_code == 0:
            nbytes = rows * cols * 4
            arr = np.frombuffer(raw, dtype="<f4", count=rows * cols, offset=pos).reshape(rows, cols).copy()
            pos += nbytes
            return arr
        if dtype_code == 1:
            nbytes = rows * cols * 2
            arr = (
                np.frombuffer(raw, dtype="<f2", count=rows * cols, offset=pos)
                .astype(np.float32)
                .reshape(rows, cols)
            )
            pos += nbytes
            return arr
        if dtype_code == 2:
            out = np.zeros((rows, cols), dtype=np.float32)
            for r in range(rows):
                scale = struct.unpack_from("<f", raw, pos)[0]
                pos += 4
                q = np.frombuffer(raw, dtype=np.int8, count=cols, offset=pos)
                pos += cols
                out[r] = q.astype(np.float32) * scale
            return out
        raise ValueError(f"Unknown dtype_code {dtype_code}")

    def read_vec(length: int) -> np.ndarray:
        nonlocal pos
        arr = np.frombuffer(raw, dtype="<f4", count=length, offset=pos).copy()
        pos += length * 4
        return arr

    cat_emb = read_mat(num_categories, hidden_dim)
    time_w1 = read_mat(hidden_dim, time_dim)
    time_b1 = read_vec(hidden_dim)
    time_w2 = read_mat(hidden_dim, hidden_dim)
    time_b2 = read_vec(hidden_dim)
    in_w = read_mat(hidden_dim, vec_dim)
    in_b = read_vec(hidden_dim)

    blocks = []
    for _ in range(num_layers):
        blocks.append(
            FlowBlockWeights(
                film_w=read_mat(2 * hidden_dim, hidden_dim),
                film_b=read_vec(2 * hidden_dim),
                w1=read_mat(ff_dim, hidden_dim),
                b1=read_vec(ff_dim),
                w2=read_mat(hidden_dim, ff_dim),
                b2=read_vec(hidden_dim),
            )
        )

    out_w = read_mat(vec_dim, hidden_dim)
    out_b = read_vec(vec_dim)
    if pos != len(raw) - 4:
        raise ValueError(f"Unconsumed bytes in IGFX file: pos={pos}, end={len(raw) - 4}")

    cfg = FlowConfig(
        num_categories=num_categories,
        vec_dim=vec_dim,
        hidden_dim=hidden_dim,
        ff_dim=ff_dim,
        num_layers=num_layers,
        time_dim=time_dim,
        flow_steps=flow_steps,
        use_midpoint=(flags & 1) != 0,
    )
    weights = IgfxWeights(
        cfg=cfg,
        cat_emb=cat_emb,
        time_w1=time_w1,
        time_b1=time_b1,
        time_w2=time_w2,
        time_b2=time_b2,
        in_w=in_w,
        in_b=in_b,
        blocks=blocks,
        out_w=out_w,
        out_b=out_b,
    )
    header = {
        "model_name": model_name,
        "schema_hash": schema_hash,
        "dtype_code": dtype_code,
        "params": params_meta,
    }
    return header, weights
