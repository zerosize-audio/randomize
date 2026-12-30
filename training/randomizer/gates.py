"""What a sound has to be like, by category, measured on the synth's own audio."""

from __future__ import annotations

import numpy as np

INF = float("inf")
ANY = {"peak": (0.13, 0.985)}
#: {category: {measurement: (least, most)}}. "a+b" adds measurements; "either" needs one of its sets.
GATES: dict[str, dict] = {
    # Low, short and dark also fits a weak little thump. The second line is what makes it hit.
    "kick": {"peak": (0.30, 1), "sub+bass": (0.55, 9), "length": (0.12, 0.72), "sustain": (0, 0.28), "layer": (-INF, -24), "layer_high": (-INF, -46), "echo": (-INF, -44),
             "loud": (-17, 0), "end_pitch": (36, 72), "drop": (1.5, 9), "held_drop": (1.3, 9), "drop_ms": (8, 160), "drive": (-34, 3), "click": (-38, 3), "body_ms": (75, 420)},
    "snare": {"peak": (0.18, 1), "bass+lowmid": (0.10, 9), "highmid+air": (0.22, 9), "length": (0.09, 0.48), "sustain": (0, 0.18), "layer": (-INF, -38), "layer_high": (-INF, -40)},
    "hat": {"peak": (0.15, 1), "air": (0.22, 1), "brightness": (4200, INF), "sub+bass": (0, 0.10), "length": (0.04, 0.44), "sustain": (0, 0.20), "layer": (-INF, -38), "layer_high": (-INF, -40)},
    "percussion": {"peak": (0.17, 1), "sub": (0, 0.18), "length": (0, 0.46), "sustain": (0, 0.18), "brightness": (420, INF), "layer": (-INF, -34), "layer_high": (-INF, -40)},
    "cymbal": {"peak": (0.16, 1), "air": (0.24, 1), "brightness": (4400, INF), "sub+bass": (0, 0.10), "length": (0.42, INF)},
    # Any sound is a bass on a low enough key. `body` asks whether it still is one from the middle of the keyboard.
    "bass": {"length": (0.2, INF), "attack": (0, 0.14), "brightness": (40, 2400),
             "register": (-2.2, -0.8), "low_mid_key": (0.45, 1), "audible": (0.10, 1), "loud": (-20, 0), "loud_mid_key": (-24, 0), "ring": (-INF, -20), "low_width": (0, 0.12)},
    "keys": {"attack": (0, 0.10), "brightness": (220, 3400)},
    "synth": {"attack": (0, 0.28), "brightness": (240, 4200)},
    "pad": {"peak": (0.16, 1), "attack": (0.14, INF), "sustain": (0.44, 9), "fade": (-20, 3)},
    "sequence": {"peak": (0.2, 1), "attack": (0, 0.03), "brightness": (100, 6000), "loud_tap": (-22, 0), "left": (-INF, -20), "re_attack": (0, 2), "even": (0, 10)},
    "ambient": {"peak": (0.15, 1), "attack": (0.26, INF), "length": (1.05, INF), "tail": (0.15, 9)},
    "experimental": {"peak": (0.18, 1), "length": (0.65, INF), "either": [{"movement": (140, INF)}, {"brightness": (1100, INF)}]},
    "atonal": {"peak": (0.18, 1), "brightness": (900, INF), "either": [{"highmid+air": (0.20, 9)}, {"movement": (180, INF)}]},
}


def measure(stereo: np.ndarray, sr: int) -> dict[str, float]:
    x = stereo.mean(1).astype(np.float64)
    hop = sr // 100
    env = np.sqrt((x[: len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    top = env.max() + 1e-12
    at = lambda sec: min(len(env) - 1, round(sec * 100))
    loud = np.where(env >= 0.12 * top)[0]
    x = np.pad(x, (0, max(0, 2048 - len(x))))
    frames = np.lib.stride_tricks.sliding_window_view(x, 2048)[::512] * np.hanning(2048)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    f = np.fft.rfftfreq(2048, 1 / sr)
    total = power.sum() + 1e-18
    band = lambda lo, hi: float(power[:, (f >= lo) & (f < hi)].sum() / total)
    each = power.sum(1)
    w = np.where(each >= 0.03 * each.max(), each, 0) + 1e-18
    center = power @ f / (each + 1e-18)
    mean = float((center * w).sum() / w.sum())
    return {
        "peak": float(np.abs(x).max()), "attack": env.argmax() / 100, "length": (loud[-1] - loud[0] + 1) / 100 if len(loud) else 0.0,
        "sustain": float(env[at(0.25) : max(at(0.25) + 1, at(0.85))].mean() / top), "tail": float(env[at(0.95) :].mean() / top),
        "sub": band(20, 90), "bass": band(90, 250), "lowmid": band(250, 1000), "highmid": band(1000, 4000), "air": band(4000, 20001),
        "brightness": mean, "movement": float(np.sqrt((w * (center - mean) ** 2).sum() / w.sum())),
    }  # fmt: skip


def punch(stereo: np.ndarray, sr: int) -> dict[str, float]:
    """How hard a drum hits.
    loud: dBFS over its first 200 ms. end_pitch: Hz it settles at. drop: octaves it falls from the
    start, over drop_ms. drive: dB of harmonics against the body. click: dB of what's above 1.5 kHz
    in the first 10 ms against all of it. body_ms: time to -10 dB."""
    x = stereo.mean(1).astype(np.float64)
    top = np.abs(x).max()
    if top < 1e-4:
        return dict.fromkeys(("loud", "end_pitch", "drop", "drop_ms", "drive", "click", "body_ms"), float("nan"))
    x = x[int(np.argmax(np.abs(x) > 0.1 * top)) :][:sr]
    x = np.pad(x, (0, sr - len(x)))
    hop, db = sr // 200, lambda a, b: float(10 * np.log10((a + 1e-15) / (b + 1e-12)))
    env = np.sqrt((x[: sr // hop * hop].reshape(-1, hop) ** 2).mean(1))
    f = np.fft.rfftfreq(2 * sr, 1 / sr)
    low = np.fft.irfft(np.fft.rfft(x, 2 * sr) * (f > 20) / (1 + (f / 500) ** 6))[:sr]
    up = np.where((low[:-1] < 0) & (low[1:] >= 0))[0]  # one per cycle
    cycles, at = sr / np.maximum(np.diff(up), 1), up[:-1] / sr
    settled, early = cycles[(at > 0.08) & (at < 0.25)], cycles[(at < 0.03) & (cycles < 1200)]
    end = float(np.median(settled)) if len(settled) else float("nan")
    start = float(early.max()) if len(early) else end
    there = np.where(cycles < 1.15 * end)[0]
    body = np.abs(np.fft.rfft(x[sr // 20 : sr // 4] * np.hanning(sr // 4 - sr // 20), 1 << 16)) ** 2
    g = np.fft.rfftfreq(1 << 16, 1 / sr)
    split = 1.55 * (end if end == end else 60)
    first = np.abs(np.fft.rfft(x[: sr // 100] * np.hanning(sr // 100), 4096)) ** 2
    return {
        "loud": db((x[: sr // 5] ** 2).mean(), 1), "end_pitch": end, "drop": float(np.log2(start / end)),
        "drop_ms": 1000 * float(at[there[0]]) if len(there) else 0.0,
        "drive": db(body[(g > split) & (g < 2500)].sum(), body[(g > 25) & (g < split)].sum()),
        "click": db(first[np.fft.rfftfreq(4096, 1 / sr) > 1500].sum(), first.sum()),
        "body_ms": 5.0 * (np.where(env > env.max() * 10**-0.5)[0][-1] + 1),
    }  # fmt: skip


def body(low_key: np.ndarray, mid_key: np.ndarray, sr: int) -> dict[str, float]:
    """What makes a bass, on C2 (held 0.6 s) and on C4.
    register: octaves between the C4 key and the lowest strong partial it plays; -1 is an octave under
    the key. low_mid_key: share under 340 Hz on C4. audible: share over 60 Hz on C2, what small speakers
    play. loud, loud_mid_key: dBFS over half a second. ring: dB left 0.15 s after the C2 key is up.
    low_width: side against mid under 150 Hz."""
    names = ("register", "low_mid_key", "audible", "loud", "loud_mid_key", "ring", "low_width")
    a, b = low_key.mean(1).astype(np.float64), mid_key.mean(1).astype(np.float64)
    if min(np.abs(a).max(), np.abs(b).max()) < 1e-3:
        return dict.fromkeys(names, float("nan"))
    f, n = np.fft.rfftfreq(1 << 16, 1 / sr), sr // 2
    power = lambda x: np.abs(np.fft.rfft(x[sr // 32 : n] * np.hanning(n - sr // 32), 1 << 16)) ** 2
    share = lambda P, lo, hi: float(P[(f >= lo) & (f < hi)].sum() / (P[f > 20].sum() + 1e-18))
    db = lambda v: float(10 * np.log10(v + 1e-15))
    A, B = power(a), power(b)
    octaves = [k for k in (-3, -2, -1, 0, 1, 2) if share(B, 261.6 * 2**k * 0.94, 261.6 * 2**k * 1.06) > 0.10]
    hop = sr // 100
    env = (a[: len(a) // hop * hop].reshape(-1, hop) ** 2).mean(1)
    side, mid = power((low_key[:, 0] - low_key[:, 1]).astype(np.float64)), power(low_key.sum(1).astype(np.float64))
    lows = (f > 20) & (f < 150)
    values = (float(octaves[0]) if octaves else float("nan"), share(B, 20, 340), share(A, 60, 9000), db((a[:n] ** 2).mean()), db((b[:n] ** 2).mean()),
              db(env[75:].max() / env.max()) if len(env) > 75 else -150.0, float(np.sqrt(side[lows].sum() / (mid[lows].sum() + 1e-12))))  # fmt: skip
    return dict(zip(names, values))


def fade(held: np.ndarray, sr: int) -> float:
    """dB lost 0.3 to 0.4 s after the key is up, for a note held for 1.1 s."""
    x = held.mean(1).astype(np.float64)
    level = lambda a, b: (x[int(a * sr) : int(b * sr)] ** 2).mean() + 1e-15
    return float(10 * np.log10(level(1.4, 1.5) / level(0.95, 1.1)))


def steady(tap: np.ndarray, held: np.ndarray, sr: int) -> dict[str, float]:
    """Whether a sound can be sequenced: a 60 ms tap and a note held for 1.1 s.
    loud_tap: dBFS over the tap's first 120 ms. left: dB left 0.2 s after the tap. re_attack: the most
    the held note rises again after its top, in dB; tremolo, gates and echoes do. even: dB between both."""
    t, h = tap.mean(1).astype(np.float64), held.mean(1).astype(np.float64)
    if min(np.abs(t).max(), np.abs(h).max()) < 1e-3:
        return dict.fromkeys(("loud_tap", "left", "re_attack", "even"), float("nan"))
    db = lambda v: float(10 * np.log10(v + 1e-15))
    on = lambda x: int(np.argmax(np.abs(x) > 0.05 * np.abs(x).max()))
    first = lambda x: db((x[on(x) : on(x) + sr * 12 // 100] ** 2).mean())
    top = (t[: len(t) // 480 * 480].reshape(-1, 480) ** 2).mean(1)
    step = sr // 50
    env = (h[: int(1.1 * sr) // step * step].reshape(-1, step) ** 2).mean(1)
    env = 10 * np.log10(env / env.max() + 1e-12)
    env = env[env.argmax() :]
    rise = max((v - env[:i].min() for i, v in enumerate(env) if i and v > -35), default=0.0)
    return {"loud_tap": first(t), "left": db(top[26:36].max() / top.max()), "re_attack": float(rise), "even": abs(first(t) - first(h))}


def layer_under_hit(stereo: np.ndarray, sr: int) -> dict[str, float]:
    """What still sounds 0.45 to 1.05 s into a held note, in dB against the hit: all of it, and
    what's above 150 Hz. A kick may boom, but a pitched layer isn't part of it. `echo` is the
    loudest 50 ms of the highs from 0.6 s on: a single repeat of a delay disappears in the mean."""
    n, F, f = len(stereo), np.fft.rfft(stereo, axis=0), np.fft.rfftfreq(len(stereo), 1 / sr)
    hop, out, hit = sr // 20, {}, 0.0
    for name, cut in (("layer", 20), ("layer_high", 150)):
        y = np.fft.irfft(F * (1 / (1 + (cut / np.maximum(f, 1e-3)) ** 8))[:, None], n, axis=0)
        env = np.sqrt((y[: n // hop * hop].reshape(-1, hop, y.shape[1]) ** 2).mean((1, 2)))
        hit = hit or env.max()
        out[name] = float(20 * np.log10(np.sqrt((env[9:21] ** 2).mean()) / (hit + 1e-9) + 1e-6))
    out["echo"] = float(20 * np.log10(env[12:21].max() / (hit + 1e-9) + 1e-6))
    return out


def cents_off(stereo: np.ndarray, sr: int, note: int) -> float | None:
    """How far the sound is from the key's pitch class, or None if it has no clear pitch."""
    x = stereo.mean(1)[int(0.3 * sr) : int(0.3 * sr) + sr // 3].astype(np.float64)
    x = x - x.mean()
    if len(x) < sr // 4 or np.abs(x).max() < 1e-3:
        return None
    n = len(x)
    ac = np.fft.irfft(np.abs(np.fft.rfft(x * np.hanning(n), 2 * n)) ** 2)[:n]
    win = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(n), 2 * n)) ** 2)[:n]
    r = (ac / ac[0]) / (win / win[0]).clip(1e-3)
    lo, hi = sr // 2000, sr // 25
    best = r[lo:hi].max()
    if best < 0.9:
        return None
    peaks = np.where((r[lo:hi] >= 0.95 * best) & (r[lo:hi] >= r[lo - 1 : hi - 1]) & (r[lo:hi] >= r[lo + 1 : hi + 1]))[0]
    if not len(peaks):
        return None
    k = lo + int(peaks[0])
    bend = r[k - 1] - 2 * r[k] + r[k + 1]
    period = k + (0.5 * (r[k - 1] - r[k + 1]) / bend if bend else 0)
    off = 1200 * np.log2(sr / period / (440 * 2 ** ((note - 69) / 12)))
    return float((off + 600) % 1200 - 600)


def gates_for(overrides: dict) -> dict[str, dict]:
    """The checks with a synth's own limits put over them."""
    return {c: GATES.get(c, {}) | {k: tuple(v) for k, v in overrides.get(c, {}).items()} for c in GATES.keys() | overrides.keys()}


def miss(rule: dict, m: dict[str, float]) -> float:
    """How far a sound is outside a rule: 0 if it holds, about 1 for each limit missed by a fifth of its range."""
    total = 0.0
    for name, limit in rule.items():
        if name == "either":
            total += min(miss(r, m) for r in limit)
            continue
        (lo, hi), v = limit, sum(m[k] for k in name.split("+"))
        if not np.isfinite(v):
            return INF
        size = hi - lo if np.isfinite(hi - lo) else abs(lo if np.isfinite(lo) else hi)
        total += max(lo - v, v - hi, 0) / (0.2 * size + 1e-9)
    return total


def passes(category: str, m: dict[str, float], gates: dict[str, dict]) -> bool:
    def holds(rule: dict) -> bool:
        return all(
            any(holds(r) for r in limit) if name == "either" else limit[0] <= sum(m[k] for k in name.split("+")) <= limit[1]
            for name, limit in rule.items()
        )

    return holds(ANY) and holds(gates.get(category, {}))
