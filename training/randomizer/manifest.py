"""The parameter list: loading, the vector codec and the schema hash."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

KIND_TO_CODE = {
    "continuous": 0,
    "integer": 1,
    "switch": 2,
    "enum": 3,
}
MIN_VEC_DIM = 92
CODE_TO_KIND = {v: k for k, v in KIND_TO_CODE.items()}


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


@dataclass(frozen=True)
class ActiveParam:
    param_index: int
    id: str
    name: str
    kind: str
    kind_code: int
    min_val: float
    max_val: float
    default_val: float
    scope: str
    scope_id: int
    vec_offset: int
    vec_width: int
    role: str
    cc: int | None = None

    @property
    def name_hash(self) -> int:
        return fnv1a_32(self.id.encode("utf-8"))


@dataclass
class SynthManifest:
    synth: str
    plugin_crate: str
    core_crate: str
    polyphony: int
    sample_rate: int
    requires_byo_firmware: bool
    scopes: list[str]
    active_params: list[ActiveParam]
    vec_dim: int
    schema_hash: int
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "SynthManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        scopes = list(data.get("scopes", ["ALL"]))
        scope_to_id = {s: idx for idx, s in enumerate(scopes)}

        active: list[ActiveParam] = []
        offset = 0
        for idx, p in enumerate(data["params"]):
            if not p.get("randomize", True):
                continue
            kind = str(p["kind"]).lower()
            if kind not in KIND_TO_CODE:
                raise ValueError(f"Unknown parameter kind '{kind}' for '{p['id']}'")
            min_v = float(p["min"])
            max_v = float(p["max"])
            def_v = float(p.get("default", min_v))

            if kind == "enum":
                card = int(round(max_v - min_v)) + 1
                if card < 2:
                    kind = "integer"
                    width = 1
                elif card > 16:
                    # Large wave tables encode as integer in [-1, 1] to keep vec_dim compact
                    kind = "integer"
                    width = 1
                else:
                    width = card
            else:
                width = 1

            scope_name = str(p.get("scope", "ALL"))
            scope_id = int(p.get("scope_id", scope_to_id.get(scope_name, 0)))

            active.append(
                ActiveParam(
                    param_index=idx,
                    id=str(p["id"]),
                    name=str(p.get("name", p["id"])),
                    kind=kind,
                    kind_code=KIND_TO_CODE[kind],
                    min_val=min_v,
                    max_val=max_v,
                    default_val=def_v,
                    scope=scope_name,
                    scope_id=scope_id,
                    vec_offset=offset,
                    vec_width=width,
                    role=str(p.get("role", "other")),
                    cc=p.get("cc"),
                )
            )
            offset += width

        if not active:
            raise ValueError("Manifest has zero active (randomize=true) parameters")

        schema_buf = "".join(
            f"{p.id}:{p.kind}:{p.min_val:.6f}:{p.max_val:.6f}:{p.vec_width}\n"
            for p in active
        ).encode("ascii")
        schema_hash = fnv1a_64(schema_buf)

        return cls(
            synth=str(data["synth"]),
            plugin_crate=str(data.get("plugin_crate", f"{data['synth']}-plugin")),
            core_crate=str(data.get("core_crate", f"{data['synth']}-core")),
            polyphony=max(1, int(data.get("polyphony", 8))),
            sample_rate=int(data.get("sample_rate", 44100)),
            requires_byo_firmware=bool(data.get("requires_byo_firmware", False)),
            scopes=scopes,
            active_params=active,
            # The input keys and macros take 92 places, so a small synth is padded.
            vec_dim=max(offset, MIN_VEC_DIM),
            schema_hash=schema_hash,
            raw=data,
        )

    @property
    def schema_hash_hex(self) -> str:
        return f"0x{self.schema_hash:016X}"

    def encode_params(self, values: np.ndarray) -> np.ndarray:
        """Encodes [N, P] or [P] real parameter values -> [N, D] or [D] latent vector in [-1, 1]."""
        single = values.ndim == 1
        vals = values[None, :] if single else values
        n = vals.shape[0]
        out = np.zeros((n, self.vec_dim), dtype=np.float32)

        for i, p in enumerate(self.active_params):
            col = vals[:, i].astype(np.float32)
            off = p.vec_offset
            if p.kind in ("continuous", "integer"):
                span = max(1e-7, p.max_val - p.min_val)
                u = np.clip((col - p.min_val) / span, 0.0, 1.0)
                out[:, off] = u * 2.0 - 1.0
            elif p.kind == "switch":
                out[:, off] = np.where(col >= 0.5, 1.0, -1.0)
            elif p.kind == "enum":
                out[:, off : off + p.vec_width] = -1.0
                idx = np.clip(np.rint(col - p.min_val).astype(np.int64), 0, p.vec_width - 1)
                out[np.arange(n), off + idx] = 1.0

        return out[0] if single else out

    def decode_latent(self, x: np.ndarray) -> np.ndarray:
        """Decodes [N, D] or [D] latent vector -> [N, P] or [P] typed parameter values.
        Matches `IgfxModel::decode_latent` in `igfx_runtime.rs` identically.
        """
        single = x.ndim == 1
        arr = x[None, :] if single else x
        n = arr.shape[0]
        out = np.zeros((n, len(self.active_params)), dtype=np.float32)

        for i, p in enumerate(self.active_params):
            off = p.vec_offset
            if p.kind == "continuous":
                u = np.clip((arr[:, off] + 1.0) * 0.5, 0.0, 1.0)
                out[:, i] = np.clip(p.min_val + u * (p.max_val - p.min_val), p.min_val, p.max_val)
            elif p.kind == "integer":
                u = np.clip((arr[:, off] + 1.0) * 0.5, 0.0, 1.0)
                out[:, i] = np.clip(
                    np.rint(p.min_val + u * (p.max_val - p.min_val)), p.min_val, p.max_val
                )
            elif p.kind == "switch":
                out[:, i] = np.where(arr[:, off] >= 0.0, 1.0, 0.0)
            elif p.kind == "enum":
                logits = arr[:, off : off + p.vec_width]
                best = np.argmax(logits, axis=1).astype(np.float32) + p.min_val
                out[:, i] = np.clip(best, p.min_val, p.max_val)

        return out[0] if single else out

    def default_vector(self) -> np.ndarray:
        return np.array([p.default_val for p in self.active_params], dtype=np.float32)
