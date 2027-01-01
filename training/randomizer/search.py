"""Finds as many different good sounds as the synth can make, in every category."""

from __future__ import annotations

import json
import time

import numpy as np

from .audio import CLOSE, NEAR, RANDOM, Listener
from .categories import CATEGORIES, NUM_CATEGORIES
from .profile import Profile

NEW = 0.05  # CLAP distance from the nearest sound that's already there
KEYS = ("X", "Y", "clap", "timbre", "scores", "margin")


class Breeder:
    """Makes new sounds out of old ones."""

    def __init__(self, p: Profile, rng: np.random.Generator, donors: np.ndarray) -> None:
        self.p, self.rng, self.donors = p, rng, donors
        self.number = np.zeros(p.man.vec_dim, bool)  # may be moved a little
        for i, q in enumerate(p.params):
            if q.kind in ("continuous", "integer") and i not in p.redraw:
                self.number[q.vec_offset] = True
        masks = p.sections or {s: p.dims("|".join(q.id.replace(".", r"\.") for q in p.params if q.scope == s)) for s in {q.scope for q in p.params}}
        self.sections = {k: (m, [q for q in p.params if m[q.vec_offset]]) for k, m in masks.items()}

    def fresh(self, x: np.ndarray, q) -> None:
        """A new value for one parameter, anywhere in its range."""
        s = slice(q.vec_offset, q.vec_offset + q.vec_width)
        if q.kind == "enum":
            x[s] = -1
            x[q.vec_offset + self.rng.integers(q.vec_width)] = 1
        else:
            x[s] = self.rng.choice([-1.0, 1.0]) if q.kind == "switch" else self.rng.uniform(-1, 1)

    def start(self, c: int) -> np.ndarray:
        """A first sound: a preset or the default sound, partly redrawn, then the category's recipe."""
        r, p = self.rng, self.p
        x = self.donors[r.integers(len(self.donors))].copy()
        share = r.choice([0.1, 0.3, 0.7, 1.0])
        for q in p.params:
            if r.random() < share:
                self.fresh(x, q)
        v = p.man.decode_latent(x)
        for idx, limits in p.recipes.get(CATEGORIES[c], []):
            for i in idx:
                v[i] = r.uniform(*limits) if isinstance(limits, list) else limits
        return p.man.encode_params(p.tune(c, np.clip(v, p.lo, p.hi)))

    def child(self, c: int, a: np.ndarray, b: np.ndarray, d: np.ndarray) -> np.ndarray:
        r, p, x = self.rng, self.p, a.copy()
        how = r.random()
        if how < 0.65:  # whole sections from other sounds
            for mask, _ in self.sections.values():
                if r.random() < 0.4:
                    x[mask] = (b if r.random() < 0.5 else d)[mask]
        elif how < 0.75:  # between two sounds
            t = r.uniform(0.25, 0.6)
            x = np.where(self.number & ~p.fx, (1 - t) * a + t * b, a)
        for i in p.redraw:
            if r.random() < 0.3 / len(p.redraw) ** 0.5:
                self.fresh(x, p.params[i])
        if r.random() < 0.9:  # one to three sections, as another sound has them or anew
            names = list(self.sections)
            for k in r.choice(len(names), min(len(names), r.integers(1, 4)), replace=False):
                donor, how, amount = self.donors[r.integers(len(self.donors))], r.random(), r.choice([0.15, 0.35, 0.7])
                for q in self.sections[names[k]][1]:
                    if r.random() > 0.55:
                        continue
                    s = slice(q.vec_offset, q.vec_offset + q.vec_width)
                    if how < 0.4:
                        x[s] = donor[s]
                    elif self.number[q.vec_offset]:
                        x[s] = np.clip(x[s] + r.normal(0, amount), -1, 1)
                    elif r.random() < 0.5:
                        self.fresh(x, q)
        some = self.number & (r.random(len(x)) < r.uniform(0.02, 0.12))
        x = x + some * r.normal(0, r.choice([0.06, 0.15]), len(x)) + np.tanh(r.normal(size=len(p.macros))) @ p.macros
        return p.man.encode_params(p.tune(c, p.man.decode_latent(np.clip(x, -1, 1).astype(np.float32))))


def presets(p: Profile) -> tuple[np.ndarray, list[int]]:
    """The synth's own presets. They're parents only: none is ever stored as a result."""
    if not p.seeds:
        return p.man.encode_params(p.default[None]), []
    rows = json.loads(p.seeds.read_text())
    X = p.man.encode_params(np.clip(np.array([r["values"] for r in rows], np.float32), p.lo, p.hi))
    return X, [CATEGORIES.index(r["category"]) if r.get("category") in CATEGORIES else -1 for r in rows]


def run(p: Profile, seconds: float, seed: int = 0, batch: int = 1800, workers: int = 0) -> None:
    out, rng = p.work / "archive.npz", np.random.default_rng(seed)
    donors, _ = presets(p)
    if out.exists():
        d = np.load(out)
        if d["X"].shape[1] != p.man.vec_dim or str(d["schema"]) != p.man.schema_hash_hex:
            raise SystemExit(f"{out} was made with another parameter list. Move it away, or convert its sounds to the new list.")
        A = {k: list(d[k]) for k in KEYS}
    else:
        A = {k: [] for k in KEYS}
    save = lambda: np.savez(out, schema=p.man.schema_hash_hex, **{k: np.array(v) for k, v in A.items()})
    breeder, tried, rounds, t0 = Breeder(p, rng, donors), 0, 0, time.time()
    of = [[k for k, y in enumerate(A["Y"]) if y == c] for c in range(NUM_CATEGORIES)]
    with Listener(p, workers) as ears:
        while time.time() - t0 < seconds or not rounds:
            count = np.array([len(s) for s in of])
            # Few sounds so far: start new ones, and take whatever category they turn out to be.
            starting = np.clip((40 - count) / 40, 0.03, 1)
            w = 1 / np.sqrt(np.maximum(count, 4))
            w[RANDOM] = 0
            QY, QX, chance = rng.choice(NUM_CATEGORIES, batch, p=w / w.sum()), [], {}
            want = QY.copy()
            for n, c in enumerate(QY):
                if count[c] < 3 or rng.random() < starting[c]:
                    if count[c] < 3 and count.sum() >= 3 and rng.random() < 0.5:  # from a neighbour
                        a, b, e = rng.integers(len(A["X"]), size=3)
                        QX.append(breeder.child(c, A["X"][a], A["X"][b], A["X"][e]))
                    else:
                        QX.append(breeder.start(c))
                    want[n] = -1
                    continue
                if c not in chance:  # prefer parents in thinly settled places
                    e = np.array([A["clap"][k] for k in of[c]])
                    s = np.sort(e @ e.T, 1)
                    v = 1 - s[:, -min(6, len(e)) :].mean(1) + 1e-3
                    chance[c] = v / v.sum()
                a, b, e = rng.choice(of[c], 3, p=chance[c])
                b = rng.integers(len(A["Y"])) if rng.random() < 0.12 else b
                QX.append(breeder.child(c, A["X"][a], A["X"][b], A["X"][e]))
            P = p.man.decode_latent(np.array(QX))
            ids, got, heard = ears.screen(P, want)
            tried, rounds, added = tried + len(P), rounds + 1, 0
            margin = heard.margin(got) if len(ids) else []
            for j in np.argsort(-np.asarray(margin)):
                c = int(got[j])
                if margin[j] < (-0.06 if c in CLOSE else min(0, NEAR[c] + 0.05)) or heard.scores[j, c] < 0.5:
                    continue
                if of[c] and max(A["clap"][k] @ heard.clap[j] for k in of[c]) > 1 - NEW:
                    continue
                of[c].append(len(A["Y"]))
                for k, v in zip(KEYS, (p.man.encode_params(P[ids[j]]), c, heard.clap[j], heard.timbre[j], heard.scores[j], margin[j])):
                    A[k].append(v)
                added += 1
            if rounds % 4 == 0 or batch < 1000:  # a slow synth has more to lose
                save()
            t = time.time() - t0
            print(f"[{t:5.0f}s] tried {tried} ({tried / t:.0f}/s), good {len(ids) / len(P):.0%}, new {added}, total {len(A['Y'])} | " + " ".join(f"{n[:5]}:{len(of[k])}" for k, n in enumerate(CATEGORIES) if k != RANDOM), flush=True)
    save()
