"""Finds the mistakes in a harness and a profile that would otherwise surface after hours."""

from __future__ import annotations

import time

import numpy as np

from .audio import NOTE, PROBES, RATE, open_synth
from .gates import cents_off
from .profile import Profile


def run(p: Profile) -> None:
    kinds = {k: sum(q.kind == k for q in p.params) for k in ("continuous", "integer", "enum", "switch")}
    print(f"{p.man.synth}: {len(p.params)} parameters {kinds}, vector {p.man.vec_dim}, schema {p.man.schema_hash_hex}")
    left = [q["id"] for q in p.man.raw["params"] if not q.get("randomize", True)]
    print(f"not randomized ({len(left)}): {', '.join(left[:40])}")
    bad, rng = [], np.random.default_rng(1)
    rand = p.lo + rng.random((64, len(p.params))) * (p.hi - p.lo)
    rand = np.where([q.kind == "continuous" for q in p.params], rand, np.rint(rand)).astype(np.float32)
    with open_synth(p) as synth:
        a = synth.render_batch(np.concatenate([p.default[None], rand]), PROBES)[1]
        b = synth.render_batch(np.concatenate([rand[::-1], p.default[None]]), PROBES)[1][::-1]
        off = [float(max(np.abs(x[k] - y[k]).max() for k in PROBES)) for x, y in zip(a, b)]
        if max(off) > 1e-4:
            bad.append(f"the same sound differs between renders by up to {max(off):.3f} ({sum(o > 1e-4 for o in off)} of 65): something isn't reset between patches")
        if not all(np.isfinite(x[k]).all() for x in a for k in PROBES):
            bad.append("some audio isn't finite")
        if np.abs(a[0]["mid_hold"]).max() < 1e-3:
            bad.append("the default sound is silent")
        for k, x in a[0].items():
            if x.shape[0] % (RATE // 100) or x.shape[0] > 3.3 * RATE:
                bad.append(f"probe {k} is {x.shape[0]} frames: use whole 10 ms, at most 3.3 s")
        cents = cents_off(a[0]["mid_hold"], RATE, NOTE["mid_hold"])
        print(f"default sound: {'no clear pitch' if cents is None else f'{cents:+.0f} cents from the key'}")
        if cents is not None and abs(cents) > 30:
            bad.append("the default sound isn't at the key's pitch: check the sample rate and the tuning defaults")
        loud = np.mean([np.abs(x["mid_hold"]).max() > 0.01 for x in a[1:]])
        print(f"{loud:.0%} of random sounds are audible")

        # Every parameter should be heard somewhere: at both ends, on several sounds.
        base = np.concatenate([p.default[None], rand[np.argsort([-np.sqrt((x["mid_hold"] ** 2).mean()) for x in a[1:]])[:5]]])
        t0, deaf = time.time(), []
        P = np.repeat(np.repeat(base, 2, 0)[None], len(p.params), 0)
        for i in range(len(p.params)):
            P[i, ::2, i], P[i, 1::2, i] = p.lo[i], p.hi[i]
        for n in range(0, len(P), 16):
            part = P[n : n + 16]
            sounds = synth.render_batch(part.reshape(-1, len(p.params)), ["mid_hold", "perc_hit"])[1]
            for j in range(len(part)):
                pairs = [(sounds[12 * j + 2 * m], sounds[12 * j + 2 * m + 1]) for m in range(6)]
                if all(np.abs(x[k] - y[k]).max() < 1e-4 for x, y in pairs for k in x):
                    deaf.append(p.ids[n + j])
        print(f"{len(P) * 12 / (time.time() - t0):.0f} sounds a second")
        if deaf:
            print(f"never heard ({len(deaf)}): {', '.join(deaf)}\n  Each is either not applied (fix the harness) or needs another parameter to be on (add an [[inaudible]] rule).")
    if not p.steps:
        print("no [tuning.octaves]: right only if nothing transposes")
    if not p.macros.any():
        print("no [[macros]]: every slot will always sound the same")
    if bad:
        raise SystemExit("\n".join(f"FAIL: {x}" for x in bad))
    print("OK")
