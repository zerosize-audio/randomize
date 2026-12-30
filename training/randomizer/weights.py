"""The network's weights and its NumPy reference, which the Rust runtime has to match."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class FlowConfig:
    num_categories: int = 17
    vec_dim: int = 64
    hidden_dim: int = 128
    ff_dim: int = 192
    num_layers: int = 3
    time_dim: int = 32
    flow_steps: int = 8
    use_midpoint: bool = True


@dataclass
class FlowBlockWeights:
    film_w: np.ndarray  # [2*H, H]
    film_b: np.ndarray  # [2*H]
    w1: np.ndarray      # [F, H]
    b1: np.ndarray      # [F]
    w2: np.ndarray      # [H, F]
    b2: np.ndarray      # [H]


@dataclass
class IgfxWeights:
    """Canonical float32 weight bundle matching `MODEL_FORMAT_SPEC.md` tensor order."""

    cfg: FlowConfig
    cat_emb: np.ndarray  # [C, H]
    time_w1: np.ndarray  # [H, T]
    time_b1: np.ndarray  # [H]
    time_w2: np.ndarray  # [H, H]
    time_b2: np.ndarray  # [H]
    in_w: np.ndarray     # [H, D]
    in_b: np.ndarray     # [H]
    blocks: list[FlowBlockWeights]
    out_w: np.ndarray    # [D, H]
    out_b: np.ndarray    # [D]

    def forward_velocity_np(self, x_t: np.ndarray, t: float, cat_id: int) -> np.ndarray:
        """Exact NumPy reference forward pass matching `IgfxModel::forward_velocity` in Rust."""
        cfg = self.cfg
        x = x_t.astype(np.float32, copy=False)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        bsz = x.shape[0]
        h_dim = cfg.hidden_dim

        # 1. Sinusoidal time embedding
        half = cfg.time_dim // 2
        denom = float(max(1, half - 1))
        k = np.arange(half, dtype=np.float32)
        freqs = np.exp(-math.log(10000.0) * k / denom)
        angles = np.float32(t) * np.float32(1000.0) * freqs
        tau = np.concatenate([np.sin(angles), np.cos(angles)], axis=0).astype(np.float32)

        # 2. Time MLP + Category embedding -> cond
        e_t1 = _silu_np(self.time_w1 @ tau + self.time_b1)
        e_t2 = self.time_w2 @ e_t1 + self.time_b2
        c_idx = min(max(0, int(cat_id)), cfg.num_categories - 1)
        cond = _silu_np(e_t2 + self.cat_emb[c_idx])  # [H]

        # 3. Input projection
        h = x @ self.in_w.T + self.in_b[None, :]  # [B, H]

        # 4. AdaLN / FiLM Residual Blocks
        for blk in self.blocks:
            h_norm = _rms_norm_np(h)
            film = blk.film_w @ cond + blk.film_b  # [2H]
            gamma = film[:h_dim][None, :]
            beta = film[h_dim:][None, :]
            h_mod = h_norm * (1.0 + gamma) + beta
            u = _silu_np(h_mod @ blk.w1.T + blk.b1[None, :])
            delta = u @ blk.w2.T + blk.b2[None, :]
            h = h + delta

        # 5. Output projection
        v = _rms_norm_np(h) @ self.out_w.T + self.out_b[None, :]
        return v[0] if single else v

    def sample_latent_np(
        self,
        cat_ids: np.ndarray,
        rng: np.random.Generator,
        temperature: float = 1.0,
        z0: np.ndarray | None = None,
    ) -> np.ndarray:
        """ODE integration from Gaussian noise -> latent parameter vectors `[N, D]`."""
        n = len(cat_ids)
        if z0 is None:
            x = rng.normal(0.0, float(temperature), size=(n, self.cfg.vec_dim)).astype(np.float32)
        else:
            x = z0.astype(np.float32, copy=True)

        steps = self.cfg.flow_steps
        dt = np.float32(1.0 / float(steps))
        unique_cats = np.unique(cat_ids)

        for c in unique_cats:
            mask = cat_ids == c
            xc = x[mask]
            for s in range(steps):
                t = float(s) / float(steps)
                v1 = self.forward_velocity_np(xc, t, int(c))
                if self.cfg.use_midpoint:
                    x_mid = xc + np.float32(0.5) * dt * v1
                    v2 = self.forward_velocity_np(x_mid, t + 0.5 / float(steps), int(c))
                    xc = xc + dt * v2
                else:
                    xc = xc + dt * v1
            x[mask] = xc
        return x


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _rms_norm_np(x: np.ndarray) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + np.float32(1e-5))
