"""Compares models on the same draws with the same checks, and hands the chosen one to the plugin."""

from __future__ import annotations

import json
import shutil

import numpy as np

from .audio import Listener
from .categories import CATEGORIES, NUM_CATEGORIES
from .profile import Profile
from .train import draw, latent, load, noise, play


def distinct(clap: np.ndarray) -> float:
    """How many really different sounds these amount to (Vendi score)."""
    w = np.linalg.eigvalsh(np.exp(-(1 - clap @ clap.T) / 0.08) / len(clap))
    w = w[w > 1e-10]
    return float(np.exp(-(w * np.log(w)).sum()))


def run(p: Profile, names: list[str], each: int = 192, workers: int = 0) -> dict:
    c, out = np.repeat(np.arange(NUM_CATEGORIES), each), {}
    with Listener(p, workers) as ears:
        for name in names:
            w, b = load(p, name)
            s, r, macro = draw(np.random.default_rng(4242), c, b.K, b.racks.shape[1])
            raw, P = play(p, w, c, s, r, macro, tune=False), play(p, w, c, s, r, macro)
            h = ears.listen(P, c)
            like = h.passes(c)
            out[name] = {}
            for k, cat in enumerate(CATEGORIES):
                m = np.where(c == k)[0]
                near = h.clap[m] @ h.clap[m].T - 9 * np.eye(len(m))
                cents = h.cents[m][np.isfinite(h.cents[m])]
                out[name][cat] = {
                    "good": float(h.good[m].mean() * 100),
                    "like": float(like[m].mean() * 100),
                    "tune": float(np.mean([p.in_tune(k, v) for v in raw[m]]) * 100),
                    "pitch": float((np.abs(cents) < 30).mean() * 100) if k in p.pitched and len(cents) >= max(1, each // 8) else None,
                    "clones": float((near.max(1) > 0.95).mean() * 100),
                    "distinct": distinct(h.clap[m]),
                }
    print(f"\n{each} draws each, so one category is within about {98 / each**0.5:.0f} points.\ngood: passes its category's checks. like: also recognisable. tune: in tune before the plugin corrects it.\npitch: measured within 30 cents, where a pitch is clear. clones: % with a near-twin. distinct: really different sounds.")
    for name, rows in out.items():
        cols = list(rows["synth"])
        show = lambda v: "        -" if v is None else f"{v:9.1f}"
        print(f"\n{name:13s}" + "".join(f"{k:>9s}" for k in cols))
        for cat, r in rows.items():
            print(f"  {cat:11s}" + "".join(show(v) for v in r.values()))
        have = [[r[k] for r in rows.values() if r[k] is not None] for k in cols]
        print("  MEAN       " + "".join(show(float(np.mean(v)) if v else None) for v in have), flush=True)
        (p.work / f"{name}.eval.json").write_text(json.dumps(rows, indent=1))
    return out


def install(p: Profile, name: str) -> None:
    """Model and parity vectors to the plugin, and the constants for igfx_map.rs."""
    w, b = load(p, name)
    c = np.arange(NUM_CATEGORIES)
    s, r, macro = draw(np.random.default_rng(7), c, b.K, b.racks.shape[1])
    z, x = noise(p.man.vec_dim, s, r, macro), latent(p, w, c, s, r, macro)
    cases = [{"cat_id": int(k), "z0": z[k].tolist(), "x1": x[k].tolist(), "decoded": v} for k, v in zip(c, p.man.decode_latent(x).tolist())]
    (p.work / "parity_vectors.json").write_text(json.dumps({"schema_hash": p.man.schema_hash_hex, "cases": cases}))
    p.model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p.work / f"{name}.igfx", p.model_path)
    print(f"installed {p.model_path}\n\n// For igfx_map.rs\n{p.rust()}")
