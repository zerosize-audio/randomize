"""Picks the most different sounds of each category and proves how far each may be varied."""

from __future__ import annotations

import numpy as np

from .audio import RANDOM, Listener
from .categories import CATEGORIES, NUM_CATEGORIES
from .profile import MACROS, Profile


def spread(clap: np.ndarray, timbre: np.ndarray, quality: np.ndarray, k: int) -> np.ndarray:
    """One after the other, the sound farthest from all chosen ones, the better one if in doubt."""
    dist = lambda i: (1 - clap @ clap[i]) / 0.30 + np.sqrt(((timbre - timbre[i]) ** 2).mean(1)) / 0.15
    chosen = [int(quality.argmax())]
    near = dist(chosen[0])
    while len(chosen) < min(k, len(quality)):
        v = np.minimum(near, 1.6) + 0.8 * quality
        v[chosen] = -9
        chosen.append(int(v.argmax()))
        near = np.minimum(near, dist(chosen[-1]))
    return np.array(chosen)


def run(p: Profile, seed: int = 13, workers: int = 0) -> None:
    d, rng = np.load(p.work / "archive.npz"), np.random.default_rng(seed)
    X, Y = p.man.encode_params(p.reset_inaudible(p.man.decode_latent(d["X"]))), d["Y"]
    K, R = p.size["slots"] + p.size["spares"], p.size["racks"] if p.fx.any() else 1
    vary = lambda x, amount: np.clip(x + amount * np.tanh(0.8 * rng.normal(size=(len(x), MACROS))) @ p.macros, -1, 1).astype(np.float32)
    quality = lambda c, m: np.clip(d["scores"][m, c] if c != RANDOM else d["scores"][m].max(1), 0, 1)
    with Listener(p, workers) as ears:
        ids, cs = [], []
        for c in range(NUM_CATEGORIES):
            m = np.arange(len(Y)) if c == RANDOM else np.where(Y == c)[0]
            if len(m):
                q = quality(c, m) + 0.5 * np.clip(d["margin"][m], -0.1, 0.4)
                ids.extend(m[spread(d["clap"][m], d["timbre"][m], q, int(K * 1.35))])
                cs.extend([c] * (len(ids) - len(cs)))
        ids, cs, scale = np.array(ids), np.array(cs), np.zeros(len(ids))
        todo = np.arange(len(ids))
        for amount in (1.6, 0.9, 0.4):  # the most variation that three draws in a row survive
            if len(todo):
                rep = np.repeat(todo, 3)
                P = p.man.decode_latent(vary(X[ids[rep]], amount))
                ok = ears.listen(P, cs[rep]).passes(cs[rep]).reshape(-1, 3).all(1)
                scale[todo[ok]] = amount
                todo = todo[~ok]
                print(f"variation {amount}: {ok.mean():.0%} pass, {len(todo)} left", flush=True)

        D = p.man.vec_dim
        bank, macro, count = np.zeros((NUM_CATEGORIES, K, D), np.float32), np.zeros((NUM_CATEGORIES, K), np.float32), np.zeros(NUM_CATEGORIES, int)
        for c in range(NUM_CATEGORIES):
            m = np.where((cs == c) & (scale > 0))[0]
            if len(m):
                m = m[spread(d["clap"][ids[m]], d["timbre"][ids[m]], quality(c, ids[m]) + 0.15 * scale[m], K)]
                pick, amount = ids[m], scale[m]
                note = "" if len(m) >= p.size["slots"] else "  <- fewer than there are slots: search longer or give it a recipe"
            else:  # nothing of its own: the nearest thing the synth can do
                pick = np.argsort(-d["scores"][:, c])[: p.size["slots"]]
                amount, note = np.full(len(pick), 0.4), "  <- NONE. Filled with other categories' sounds"
            count[c], fill = len(pick), np.arange(K) % len(pick)
            bank[c], macro[c] = X[pick[fill]], amount[fill]
            print(f"  {CATEGORIES[c]:12s} {len(m):3d} proven of {(Y == c).sum():5d} found{note}", flush=True)

        # Other sounds' effects, kept if they suit many different sounds of the category.
        racks, rack_ok = np.zeros((NUM_CATEGORIES, R, D), np.float32), np.zeros((NUM_CATEGORIES, R), bool)
        if R > 1:
            tries, plays, donors, Z, J = 18, 8, [], [], []
            types = [p.params[i].vec_offset for i in p.fx_types]
            for c in range(NUM_CATEGORIES):
                pool = X[np.where(Y == c)[0]] if c != RANDOM and (Y == c).any() else X
                pool = pool[rng.permutation(len(pool))]
                _, first = np.unique(pool[:, types].round(3), axis=0, return_index=True)
                donors.append(pool[np.resize(rng.permutation(first), tries)])
                for r in range(tries):
                    x = bank[c, rng.integers(0, count[c], plays)].copy()
                    x[:, p.fx] = donors[c][r][p.fx]
                    Z.append(vary(x, 0.7)), J.extend([(c, r)] * plays)
            J = np.array(J)
            ok = ears.listen(p.man.decode_latent(np.concatenate(Z)), J[:, 0]).passes(J[:, 0]).reshape(NUM_CATEGORIES, tries, plays).mean(2)
            for c in range(NUM_CATEGORIES):
                best = [r for r in np.argsort(-ok[c], kind="stable")[: R - 1] if ok[c, r] >= 0.85]
                racks[c, 1 : len(best) + 1], rack_ok[c, 1 : len(best) + 1] = donors[c][best], True
            print("effects that suit a category:", {CATEGORIES[c]: int(rack_ok[c].sum()) for c in range(NUM_CATEGORIES)}, flush=True)
    np.savez(p.work / "bank.npz", schema=p.man.schema_hash_hex, bank=bank, macro=0.45 * macro, count=count, racks=racks, rack_ok=rack_ok)
