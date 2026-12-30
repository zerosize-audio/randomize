"""Breeds one category towards its checks, keeping the best of every kind.

`search` only keeps what passes, so it can't climb towards a target that nearly nothing meets by
chance. This one knows how far each sound misses, and goes on from near misses. Left alone, that
ends in copies of one winner. So sounds only compete with their own kind."""

from __future__ import annotations

import time

import numpy as np

from .audio import NEW_KIND, PRIMARY, PROBES, Listener, facts, plain_pool
from .categories import CATEGORIES
from .profile import Profile
from .search import KEYS, NEW, Breeder, presets


def _measure(job):
    from .audio import _W

    params, c = job
    names = sorted({PROBES[PRIMARY[c]], "mid_hold"})
    return [facts(c, sound) for sound in _W["synth"].render_batch(params, names)[1]]


def run(p: Profile, category: str, seconds: float = 120, seed: int = 0, batch: int = 1800, workers: int = 0) -> None:
    from .gates import ANY, miss

    c, rng, t0 = CATEGORIES.index(category), np.random.default_rng(seed), time.time()
    rule, kinds = p.gates.get(category, {}), p.kinds.get(category, NEW_KIND.get(category, {}))
    out = p.work / "archive.npz"
    d = dict(np.load(out)) if out.exists() else {}
    donors, of = presets(p)
    breeder = Breeder(p, rng, donors)
    mine = list(d["X"][d["Y"] == c]) if d else []
    mine += [x for x, k in zip(donors, of) if k == c]
    X = np.array(mine + [breeder.start(c) for _ in range(2 * batch)], np.float32)
    M: list[dict] = []
    with plain_pool(p, workers) as pool:
        hear = lambda X: [m for rows in pool.imap(_measure, [(p.man.decode_latent(X[i : i + 24]), c) for i in range(0, len(X), 24)]) for m in rows]
        M, tried = hear(X), len(X)
        while True:
            far = np.array([miss(ANY, m) + miss(rule, m) for m in M])
            kind = [tuple(int(np.digitize(m[k], edges)) for k, edges in kinds.items()) for m in M]
            seen: dict[tuple, int] = {}
            keep = []
            for i in np.argsort(far, kind="stable"):
                if np.isfinite(far[i]) and seen.get(kind[i], 0) < (10 if kinds else 1500):
                    seen[kind[i]] = seen.get(kind[i], 0) + 1
                    keep.append(i)
            X, M, far = X[keep], [M[i] for i in keep], far[keep]
            hit = far == 0
            print(f"[{time.time() - t0:4.0f}s] tried {tried}, meet every check {hit.sum()}, kinds {len({kind[i] for i, h in zip(keep, hit) if h})}, middle miss {np.median(far):.1f}", flush=True)
            if time.time() - t0 > seconds:
                break
            w = np.exp(-far / 1.5) / np.array([seen[kind[i]] for i in keep]) + 1e-9
            w /= w.sum()
            new = np.array([breeder.child(c, *X[rng.choice(len(X), 3, p=w)]) for _ in range(batch)], np.float32)
            X, M, tried = np.concatenate([X, new]), M + hear(new), tried + batch
    if not hit.any():
        names = [k for k in rule if k != "either"]
        worst = {k: float(np.mean([miss({k: rule[k]}, m) > 0 for m in M[:200]])) for k in names}
        print("nothing meets every check. Of the 200 nearest, this share fails:", {k: round(v, 2) for k, v in worst.items() if v})
        return
    X = X[hit]
    with Listener(p, workers) as ears:
        cats = np.full(len(X), c)
        P = p.man.decode_latent(X)
        h = ears.listen(P, cats)
        ok, margin = h.passes(cats), h.margin(cats)
    have = d["clap"][d["Y"] == c] if d else np.zeros((0, h.clap.shape[1]), np.float32)
    add = []
    for i in np.where(ok)[0]:
        if not len(have) or (have @ h.clap[i]).max() < 1 - NEW:
            have = np.vstack([have, h.clap[i]])
            add.append(i)
    print(f"{category}: {hit.sum()} meet the checks, {ok.sum()} are also recognised, {len(add)} are new")
    rows = dict(zip(KEYS, (X[add], cats[add], h.clap[add], h.timbre[add], h.scores[add], margin[add])))
    if add:
        np.savez(out, schema=p.man.schema_hash_hex, **{k: np.concatenate([d[k], v]) if d else v for k, v in rows.items()})
