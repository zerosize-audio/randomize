"""Teaches the bank to a network small enough to ship, then takes its constant errors out."""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .audio import Listener
from .categories import NUM_CATEGORIES
from .export import export_igfx_file, load_igfx_file
from .profile import KEY, MACRO0, MACROS, RACK_KEY, Profile
from .weights import FlowBlockWeights, FlowConfig, IgfxWeights

M64 = (1 << 64) - 1


# --- What goes in: the same in igfx.rs ---------------------------------------------------------


def sign_key(tag: int, i: int, n: int) -> np.ndarray:
    z = (((tag << 32) | i) + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    z ^= z >> 31
    return np.array([1.0 if (z >> k) & 1 else -1.0 for k in range(n)], np.float32)


def slot_keys(n: int) -> np.ndarray:
    return np.stack([sign_key(1, i, KEY) for i in range(n)])


def rack_keys(n: int) -> np.ndarray:
    return np.stack([sign_key(2, i, RACK_KEY) for i in range(n)])


def noise(dim: int, slot: np.ndarray, rack: np.ndarray, macro: np.ndarray) -> np.ndarray:
    z = np.zeros((len(slot), dim), np.float32)
    z[:, :KEY] = slot_keys(int(slot.max()) + 1)[slot]
    z[:, KEY:MACRO0] = rack_keys(int(rack.max()) + 1)[rack]
    z[:, MACRO0 : MACRO0 + MACROS] = macro
    return z


def draw(rng: np.random.Generator, cats: np.ndarray, slots: int, racks: int):
    """As the plugin draws: every slot once before any repeats, 3 in 10 with their own effects."""
    slot = np.zeros(len(cats), int)
    for c in np.unique(cats):
        m = np.where(cats == c)[0]
        slot[m] = np.concatenate([rng.permutation(slots) for _ in range(len(m) // slots + 1)])[: len(m)]
    rack = np.where(rng.random(len(cats)) < 0.3, 0, rng.integers(1, racks, len(cats))) if racks > 1 else 0 * slot
    return slot, rack, rng.normal(size=(len(cats), MACROS)).astype(np.float32)


class Bank:
    def __init__(self, p: Profile, order: np.ndarray | None = None) -> None:
        d = np.load(p.work / "bank.npz")
        if str(d["schema"]) != p.man.schema_hash_hex:
            raise SystemExit("bank.npz was made with another parameter list: run `bank` again")
        self.p, self.K = p, p.size["slots"]
        self.all, self.all_macro, self.count = d["bank"], d["macro"], d["count"]
        self.racks, self.rack_ok = d["racks"], d["rack_ok"]
        self.reorder(np.tile(np.arange(self.K), (NUM_CATEGORIES, 1)) if order is None else order)

    def reorder(self, order: np.ndarray) -> None:
        """Which of the proven sounds each slot holds."""
        self.order = order
        self.sounds = np.take_along_axis(self.all, order[..., None], 1)
        self.macro = np.take_along_axis(self.all_macro, order, 1)

    def target(self, c, s, r, macro) -> np.ndarray:
        y, m, fx = self.sounds[c, s].copy(), self.rack_ok[c, r], self.p.fx
        y[np.ix_(m, fx)] = self.racks[c[m], r[m]][:, fx]
        return np.clip(y + self.macro[c, s][:, None] * (np.tanh(0.8 * macro) @ self.p.macros), -1, 1).astype(np.float32)


def latent(p: Profile, w: IgfxWeights, c, s, r, macro) -> np.ndarray:
    return w.sample_latent_np(np.asarray(c, np.int64), np.random.default_rng(0), z0=noise(p.man.vec_dim, s, r, macro))


def play(p: Profile, w: IgfxWeights, c, s, r, macro, tune: bool = True) -> np.ndarray:
    """The parameters the plugin would set."""
    V = p.man.decode_latent(latent(p, w, c, s, r, macro))
    for k in np.unique(c) if tune else []:
        V[c == k] = p.tune(int(k), V[c == k])
    return V


# --- The network -------------------------------------------------------------------------------


def q8(w: torch.Tensor) -> torch.Tensor:
    """The weights as the file stores them, with the gradient passed through."""
    scale = w.detach().abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127
    return w + (torch.clamp(torch.round(w / scale), -127, 127) * scale - w).detach()


def linear(x: torch.Tensor, layer: torch.nn.Linear, quant: bool) -> torch.Tensor:
    return F.linear(x, q8(layer.weight) if quant else layer.weight, layer.bias)


def norm(h: torch.Tensor) -> torch.Tensor:
    return h * torch.rsqrt((h * h).mean(-1, keepdim=True) + 1e-5)


class Net(torch.nn.Module):
    def __init__(self, cfg: FlowConfig) -> None:
        super().__init__()
        h, L = cfg.hidden_dim, torch.nn.Linear
        self.cfg = cfg
        self.cat = torch.nn.Embedding(cfg.num_categories, h)
        self.t1, self.t2, self.inp, self.out = L(cfg.time_dim, h), L(h, h), L(cfg.vec_dim, h), L(h, cfg.vec_dim)
        self.blocks = torch.nn.ModuleList(torch.nn.ModuleList([L(h, 2 * h), L(h, cfg.ff_dim), L(cfg.ff_dim, h)]) for _ in range(cfg.num_layers))
        half = cfg.time_dim // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1)))

    def forward(self, x: torch.Tensor, t: float, c: torch.Tensor, quant: bool = False) -> torch.Tensor:
        a = t * 1000.0 * self.freqs
        e = linear(F.silu(linear(torch.cat([a.sin(), a.cos()])[None], self.t1, quant)), self.t2, quant)
        cond = F.silu(e + F.embedding(c, q8(self.cat.weight) if quant else self.cat.weight))
        h = linear(x, self.inp, quant)
        for film, w1, w2 in self.blocks:
            gamma, beta = linear(cond, film, quant).chunk(2, -1)
            h = h + linear(F.silu(linear(norm(h) * (1 + gamma) + beta, w1, quant)), w2, quant)
        return linear(norm(h), self.out, quant)

    def tensors(self) -> list[torch.Tensor]:
        layers = [self.t1, self.t2, self.inp, *(m for b in self.blocks for m in b), self.out]
        return [self.cat.weight, *(t for m in layers for t in (m.weight, m.bias))]

    def weights(self) -> IgfxWeights:
        cat, *a = [t.detach().cpu().numpy().astype(np.float32, copy=True) for t in self.tensors()]
        return IgfxWeights(self.cfg, cat, *a[:6], [FlowBlockWeights(*a[i : i + 6]) for i in range(6, len(a) - 2, 6)], *a[-2:])

    def load(self, w: IgfxWeights) -> None:
        a = [w.cat_emb, w.time_w1, w.time_b1, w.time_w2, w.time_b2, w.in_w, w.in_b]
        a += [x for b in w.blocks for x in (b.film_w, b.film_b, b.w1, b.b1, b.w2, b.b2)] + [w.out_w, w.out_b]
        with torch.no_grad():
            for t, x in zip(self.tensors(), a, strict=True):
                t.copy_(torch.from_numpy(np.asarray(x)))


def config(p: Profile) -> FlowConfig:
    """The largest network that fits. A small synth needs less than the cap."""
    D, L, P = p.man.vec_dim, p.size["layers"], len(p.params)
    each = p.size["bits"] // 8
    want = p.size["model_bytes"] or each * max(400_000, int(1.15 * NUM_CATEGORIES * p.size["slots"] * D))
    want = min(want, p.size["max_bytes"] - 40_000)

    def size(h: int, ff: int) -> int:
        m = lambda rows, cols: rows * (each * cols + 8)  # the weights, a scale and a bias a row
        return 68 + 24 * P + m(NUM_CATEGORIES, h) + m(h, 32) + m(h, h) + m(h, D) + L * (m(2 * h, h) + m(ff, h) + m(h, ff)) + m(D, h)

    h = max(h for h in range(32, 2048, 8) if h == 32 or size(h, int(0.9 * h) // 8 * 8) <= want)
    return FlowConfig(NUM_CATEGORIES, D, h, int(0.9 * h) // 8 * 8, L, 32, p.size["flow_steps"], False)


def fit(p: Profile, b: Bank, steps: int, init: IgfxWeights | None = None, slot_p: np.ndarray | None = None, seed: int = 0) -> IgfxWeights:
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
    C, K, D = b.sounds.shape
    R, B = b.racks.shape[1], 1024
    sounds, racks, rok, macro, moves, weight = T(b.sounds), T(b.racks), torch.tensor(b.rack_ok, device=dev), T(b.macro), T(p.macros), T(p.weight)
    fx, sk, rk = torch.tensor(p.fx, device=dev), T(slot_keys(K)), T(rack_keys(R))
    level, has = torch.tensor(np.maximum(p.level_of, 0), device=dev), torch.tensor(p.level_of >= 0, device=dev)
    pick = T(np.ones(C * K) if slot_p is None else slot_p.ravel())
    torch.manual_seed(seed)
    net = Net(init.cfg if init else config(p)).to(dev)
    if init:
        net.load(init)
    ema = Net(net.cfg).to(dev)
    ema.load_state_dict(net.state_dict())
    lr0 = 1.2e-3 if init else 2.5e-3
    opt, flow, t0 = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=1e-5), net.cfg.flow_steps, time.time()
    print(f"network {net.cfg.hidden_dim}/{net.cfg.ff_dim}x{net.cfg.num_layers} on {dev}, {steps} steps", flush=True)
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr0 * min(1, step / 200) * (0.499 * (1 + math.cos(math.pi * step / steps)) + 0.002)
        k = torch.multinomial(pick, B, replacement=True)
        c, s = k // K, k % K
        r = torch.randint(0, R, (B,), device=dev) * (torch.rand(B, device=dev) < 0.7)
        z = torch.randn(B, MACROS, device=dev)
        # Effects that didn't suit the category were never kept: the sound has its own there.
        y = torch.where(fx & rok[c, r][:, None], racks[c, r], sounds[c, s])
        y = (y + macro[c, s][:, None] * (torch.tanh(0.8 * z) @ moves)).clamp(-1, 1)
        x = torch.zeros(B, D, device=dev)
        x[:, :KEY], x[:, KEY:MACRO0], x[:, MACRO0 : MACRO0 + MACROS] = sk[s], rk[r], z
        late = step > 0.6 * steps
        quant = late and p.size["bits"] == 8
        for i in range(flow):
            x = x + net(x, i / flow, c, quant) / flow
        # Beyond the end of the range is as good as at the end.
        e = x - y
        e = torch.where(((y >= 1) & (e > 0)) | ((y <= -1) & (e < 0)), 0.02 * e, e)
        heard = torch.where(has, ((y[:, level] + 1) / 1.4).clamp(0.12, 1), 1.0)
        loss = (F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.004 if late else 0.02, reduction="none") * weight * heard).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - min(0.998, step / (step + 20)))
        if step % max(1, steps // 6) == 0:
            print(f"  {step}/{steps} loss {loss.item():.5f} error {e.abs()[:, weight > 0].mean().item():.4f} {time.time() - t0:.0f}s", flush=True)
    return ema.weights()


def center(p: Profile, w: IgfxWeights, b: Bank) -> None:
    """A tiny constant error on a transposition can round every sound to the next semitone, which
    no quality score notices. So the median error of each output comes off its bias."""
    c = np.repeat(np.arange(NUM_CATEGORIES), 256)
    s, r, macro = draw(np.random.default_rng(5), c, b.K, b.racks.shape[1])
    y = b.target(c, s, r, macro)
    for _ in range(4):
        e = latent(p, w, c, s, r, macro) - y
        e[((y >= 1) & (e > 0)) | ((y <= -1) & (e < 0))] = np.nan
        few = np.isfinite(e).sum(0) < 200
        off = np.where(few, 0, np.nanmedian(np.where(few, 0, e), 0))
        w.out_b = (w.out_b - off).astype(np.float32)
    print(f"centred: the largest constant error was {np.abs(off).max():.5f} at the last pass")


def recall(p: Profile, w: IgfxWeights, b: Bank) -> None:
    """How exactly the network says what it was taught, before anything is played."""
    c = np.repeat(np.arange(NUM_CATEGORIES), 96)
    s, r, macro = draw(np.random.default_rng(4242), c, b.K, b.racks.shape[1])
    said, meant = play(p, w, c, s, r, macro, tune=False), p.man.decode_latent(b.target(c, s, r, macro))
    pick = sorted({i for i, q in enumerate(p.params) if q.kind in ("enum", "switch")} | set(p.redraw) | {x[0] for x in p.steps})
    near = np.abs(said - meant) <= np.maximum(1e-6, 0.02 * (p.hi - p.lo))
    exact = (np.abs(said - meant) < 0.5)[:, pick].mean(0) if pick else np.ones(1)
    print(f"recall: numbers within 2% {near.mean():.1%}, choices exact {exact.mean():.1%}" + (f", worst {p.ids[pick[int(exact.argmin())]]} {exact.min():.1%}" if pick else ""), flush=True)


def load(p: Profile, name: str) -> tuple[IgfxWeights, Bank]:
    header, w = load_igfx_file(p.work / f"{name}.igfx")
    if header["schema_hash"] != p.man.schema_hash:
        raise SystemExit(f"{name}.igfx was made with another parameter list")
    return w, Bank(p, np.load(p.work / f"{name}.order.npy"))


def finish(p: Profile, w: IgfxWeights, b: Bank, name: str) -> None:
    center(p, w, b)
    f = export_igfx_file(w, p.man, p.work / f"{name}.igfx", dtype="q8" if p.size["bits"] == 8 else "f16")
    np.save(p.work / f"{name}.order.npy", b.order)
    print(f"{f.name}: {f.stat().st_size:,} bytes, at most {p.size['max_bytes']:,}")
    if f.stat().st_size > p.size["max_bytes"]:
        raise SystemExit("too large: set sizes.model_bytes lower")
    recall(p, load(p, name)[0], b)


def run(p: Profile, name: str, steps: int = 0) -> None:
    b = Bank(p)
    finish(p, fit(p, b, steps or p.size["steps"]), b, name)


def refine(p: Profile, old: str, name: str, steps: int = 0, workers: int = 0) -> None:
    """Play every slot as the network has it, swap the ones that break for spares, train on."""
    w, b = load(p, old)
    N, K, C = 3, b.K, NUM_CATEGORIES
    c, s = np.repeat(np.arange(C), K * N), np.tile(np.repeat(np.arange(K), N), C)
    _, r, macro = draw(np.random.default_rng(99), c, K, b.racks.shape[1])
    with Listener(p, workers) as ears:
        ok = ears.listen(play(p, w, c, s, r, macro), c).passes(c).reshape(C, K, N).sum(2)
    chance, order, swapped = np.where(ok == N, 1.0, 2.5), b.order.copy(), 0
    for k in range(C):
        spare = [i for i in range(b.count[k]) if i not in set(order[k])]
        for i in np.where(ok[k] <= 1)[0]:
            if spare:
                order[k, i], chance[k, i], swapped = spare.pop(0), 4, swapped + 1
    print(f"{ok.mean() / N:.1%} of draws pass, {swapped} of {C * K} slots swapped", flush=True)
    b.reorder(order)
    finish(p, fit(p, b, steps or p.size["steps"], w, chance), b, name)
