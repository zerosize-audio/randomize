"""Plays many sounds on the real synth at once and judges what comes out."""

from __future__ import annotations

import os
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np

from . import gates
from .categories import CATEGORIES, CATEGORY_SPECS, NUM_CATEGORIES, score_dsp_category
from .features import ClapScorer, probe_features
from .profile import Profile
from .synth_bridge import SynthHarnessBridge

PROBES = ["perc_hit", "mid_hold", "bass_note", "chord"]
NOTE = {"mid_hold": 60, "bass_note": 36}  # the probes with a single held note
RATE = 48000
CLAP = "laion/clap-htsat-unfused"
RANDOM = CATEGORIES.index("random")
PRIMARY = [PROBES.index(CATEGORY_SPECS[c].primary_probe) for c in CATEGORIES]
CLAP_PROBE = [p if PROBES[p] in ("perc_hit", "bass_note") else PROBES.index("chord" if c in ("pad", "ambient", "synth", "keys") else "mid_hold") for c, p in zip(CATEGORIES, PRIMARY)]
#: Neighbours such as pad and ambient overlap, so these may lose narrowly to another category.
CLOSE = [CATEGORIES.index(c) for c in ("synth", "bass", "pad", "lead", "keys", "ambient")]
#: How narrowly a category may lose. A driven kick is often heard as an effect and a plucked bass as keys; their checks know better.
NEAR = np.array([-0.30 if c in ("kick", "bass") else -0.10 if k in CLOSE else -0.05 for k, c in enumerate(CATEGORIES)])
#: What makes kinds of a category, for `breed`: measurements and where one kind ends and the next begins.
NEW_KIND = {"sequence": {"brightness": (250, 600, 1400), "movement": (60, 200), "length": (0.15, 0.3), "bass": (0.2, 0.6)}, "bass": {"sustain": (0.2, 0.5), "brightness": (90, 160, 300), "movement": (40, 120), "audible": (0.3, 0.6)}, "kick": {"end_pitch": (44, 50, 57), "drop": (2.4, 3.2), "drop_ms": (40, 80), "drive": (-22, -13, -6), "click": (-24, -12), "body_ms": (140, 230)}}

_W: dict = {}


def _start(path: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    from transformers import ClapProcessor

    p = _W["profile"] = Profile(path)
    _W["synth"] = open_synth(p, threads=1)
    _W["synth"].kept = {}
    _W["mel"] = ClapProcessor.from_pretrained(CLAP).feature_extractor


def open_synth(p: Profile, threads: int = 0) -> SynthHarnessBridge:
    synth = SynthHarnessBridge(p.harness, p.manifest_path, sample_rate=RATE, threads=threads, extra=p.harness_args)
    if synth.info.num_params != len(p.params) or synth.info.sample_rate != RATE:
        raise RuntimeError(f"harness has {synth.info.num_params} parameters at {synth.info.sample_rate} Hz, expected {len(p.params)} at {RATE}")
    return synth


def _timbre(mono: np.ndarray) -> np.ndarray:
    """40 log bands by 12 stretches of time, without loudness: a second opinion beside CLAP."""
    x = np.pad(mono, (0, max(0, 2048 - len(mono))))
    power = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, 2048)[::512] * np.hanning(2048).astype(np.float32), axis=1)) ** 2
    f, edges = np.fft.rfftfreq(2048, 1 / RATE), np.geomspace(40, 18000, 41)
    bands = np.stack([power[:, (f >= lo) & (f < max(hi, lo + 24))].sum(1) for lo, hi in zip(edges, edges[1:])], 1)
    db = 10 * np.log10(np.stack([s.mean(0) for s in np.array_split(bands, 12)]) + 1e-9)
    return np.clip(db - db.max(), -60, 0).astype(np.float32).ravel() / 60


def _clap_mel(mono: np.ndarray) -> np.ndarray:
    """What ClapProcessor makes of a clip it repeats to fill 10 s, with only 3 repeats computed."""
    fe = _W["mel"]
    hop, total = fe.hop_length, fe.nb_max_samples
    n, period = total // len(mono), len(mono) // hop
    if len(mono) % hop or n < 3:
        raise ValueError("probes have to be whole 10 ms long and at most 3.3 s")
    pad = 0 if n * len(mono) == total else 2 * fe.fft_window_size
    m = fe._np_extract_fbank_features(np.concatenate([np.tile(mono, 3), np.zeros(pad, mono.dtype)]), fe.mel_filters_slaney)
    out = np.full((1, total // hop + 1, m.shape[1]), -100.0, np.float32)
    out[0, :period] = m[:period]
    out[0, period : (n - 1) * period] = np.tile(m[period : 2 * period], (n - 2, 1))
    tail = min(period + 2, out.shape[1] - (n - 1) * period)
    out[0, (n - 1) * period : (n - 1) * period + tail] = m[2 * period : 2 * period + tail]
    return out


def facts(c: int, sound: dict) -> dict[str, float]:
    """Everything the checks can ask about a sound."""
    x = sound[PROBES[PRIMARY[c]]]
    m = gates.measure(x, RATE) | gates.layer_under_hit(sound["mid_hold"], RATE)
    if CATEGORIES[c] in ("kick", "snare", "hat", "percussion"):
        m |= gates.punch(x, RATE)
        held = gates.punch(sound["mid_hold"], RATE)
        m["held_drop"] = held["drop"]  # not only because the key goes up
        m["key_shift"] = float(abs(12 * np.log2(held["end_pitch"] / m["end_pitch"])))  # some drums don't follow the keys
    if CATEGORIES[c] == "bass":
        m |= gates.body(sound["bass_note"], sound["mid_hold"], RATE)
    if CATEGORIES[c] == "pad":
        m["fade"] = gates.fade(sound["mid_hold"], RATE)
    if CATEGORIES[c] == "sequence":
        m |= gates.steady(sound["perc_hit"], sound["mid_hold"], RATE)
    return m


def _gate(p: Profile, c: int, sound: dict, params: np.ndarray) -> bool:
    return gates.passes(CATEGORIES[c], facts(c, sound), p.gates) and p.in_tune(c, params)


def _start_plain(path: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    _W["profile"] = Profile(path)
    _W["synth"] = open_synth(_W["profile"], threads=1)


def plain_pool(p: Profile, workers: int = 0):
    """Processes that only play and measure, without CLAP: several times as fast."""
    return get_context("spawn").Pool(workers or min(11, max(1, (os.cpu_count() or 2) - 1)), _start_plain, (str(p.path),))


def _describe(params: np.ndarray, cats: np.ndarray) -> list[tuple]:
    p, out = _W["profile"], []
    for sound, c, v in zip(_W["synth"].render_batch(params, PROBES)[1], cats, params):
        feats = {k: f for k in PROBES for ok, _, f in [probe_features(sound[k], RATE)] if ok}
        dsp = np.zeros(NUM_CATEGORIES, np.float32)
        if feats:
            any_ = next(iter(feats.values()))
            dsp[:] = [score_dsp_category(feats.get(CATEGORY_SPECS[k].primary_probe, any_), k, mid_features=feats.get("mid_hold", any_)) for k in CATEGORIES]
        mono = [sound[k].mean(1).astype(np.float32) for k in PROBES]
        prim = PROBES[PRIMARY[c]]
        note = prim if prim in NOTE else "mid_hold"
        cents = gates.cents_off(sound[note], RATE, NOTE[note])
        good = prim in feats and _gate(p, c, sound, v)
        out.append((good, dsp, np.nan if cents is None else cents, _timbre(mono[PRIMARY[c]]), np.stack([_clap_mel(m) for m in mono])))
    return out


def _work(job):
    return _describe(*job)


def _screen(job):
    """The deciding probes first, everything else only for what passes them. Category -1 takes
    whichever category the sound is best at."""
    params, cats, least = job
    p, synth, keep = _W["profile"], _W["synth"], {}
    for c in np.unique(cats):
        ids = np.where(cats == c)[0]
        names = PROBES if c < 0 else sorted({PROBES[PRIMARY[c]], "mid_hold"})
        for i, sound in zip(ids, synth.render_batch(params[ids], names)[1]):
            feats = {k: f for k in names for ok, _, f in [probe_features(sound[k], RATE)] if ok}
            best = (least, None)
            for k in range(NUM_CATEGORIES) if c < 0 else [c]:
                prim = PROBES[PRIMARY[k]]
                if (c < 0 and k == RANDOM) or prim not in feats or "mid_hold" not in feats:
                    continue
                score = score_dsp_category(feats[prim], CATEGORIES[k], mid_features=feats["mid_hold"])
                if score >= best[0] and _gate(p, k, sound, params[i]):
                    best = (score, k)
            if best[1] is not None:
                keep[int(i)] = best[1]
    ids = np.array(sorted(keep), np.int64)
    got = np.array([keep[i] for i in ids], np.int64)
    return ids, got, _describe(params[ids], got) if len(ids) else []


@dataclass
class Heard:
    good: np.ndarray  # healthy, and everything its category asks for
    scores: np.ndarray  # [N, 17] how much it's like each category
    cents: np.ndarray  # off the key's pitch class, NaN without a clear pitch
    timbre: np.ndarray
    clap: np.ndarray

    def margin(self, cats: np.ndarray) -> np.ndarray:
        s = self.scores.copy()
        s[:, RANDOM] = -1
        own = s[np.arange(len(s)), cats]
        s[np.arange(len(s)), cats] = -1
        return own - s.max(1)

    def passes(self, cats: np.ndarray) -> np.ndarray:
        """Good, and recognisable as its category."""
        own = self.scores[np.arange(len(cats)), cats]
        return self.good & ((cats == RANDOM) | ((own >= 0.45) & (self.margin(cats) >= NEAR[cats])))


class Listener:
    def __init__(self, p: Profile, workers: int = 0) -> None:
        workers = workers or min(11, max(1, (os.cpu_count() or 2) - 1))
        self.scorer = ClapScorer(CLAP)
        self.pool = get_context("spawn").Pool(workers, _start, (str(p.path),))

    def __enter__(self) -> "Listener":
        return self

    def __exit__(self, *_: object) -> None:
        self.pool.terminate()
        self.pool.join()

    def _embed(self, mel: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = torch.from_numpy(mel.astype(np.float32)).to(self.scorer.device)
            e = self.scorer.model.get_audio_features(input_features=x, is_longer=torch.zeros(len(x), 1, dtype=torch.bool, device=x.device))
            e = e if isinstance(e, torch.Tensor) else e.pooler_output
            return (e / e.norm(dim=-1, keepdim=True).clamp(min=1e-6)).cpu().numpy()

    def _collect(self, chunks) -> Heard:
        good, scores, cents, timbre, clap = [], [], [], [], []
        s = self.scorer
        for cats, rows in chunks:
            for c, r, a in zip(cats, rows, self._embed(np.concatenate([r[4] for r in rows])).reshape(len(rows), len(PROBES), -1)):
                like = (0.75 * (a @ s.pos_centered.T - 0.25 * (a @ s.neg_centered.T)) + 0.25 * (a @ s.pos_embs.T)) * 7
                like[:, RANDOM] = (a @ s.pos_embs[RANDOM] - 0.35 * (a @ s.neg_embs[RANDOM])) * 4.5
                fused = 0.7 * r[1] + 0.3 * (1 / (1 + np.exp(-like)))[CLAP_PROBE, np.arange(NUM_CATEGORIES)]
                good.append(r[0]), scores.append(fused if r[1].any() else 0 * fused), cents.append(r[2]), timbre.append(r[3]), clap.append(a[PRIMARY[c]])
        n = len(good)
        return Heard(np.array(good, bool), np.array(scores, np.float32).reshape(n, -1), np.array(cents), np.array(timbre).reshape(n, -1), np.array(clap).reshape(n, -1))

    def listen(self, params: np.ndarray, cats: np.ndarray, chunk: int = 8) -> Heard:
        jobs = [(params[i : i + chunk], cats[i : i + chunk]) for i in range(0, len(params), chunk)]
        return self._collect((j[1], rows) for j, rows in zip(jobs, self.pool.imap(_work, jobs)))

    def screen(self, params: np.ndarray, cats: np.ndarray, least: float = 0.5, chunk: int = 24) -> tuple[np.ndarray, np.ndarray, Heard]:
        """(which passed, their categories, what they sound like)"""
        ids, got = [], []

        def chunks():
            jobs = [(params[i : i + chunk], cats[i : i + chunk], least) for i in range(0, len(params), chunk)]
            for n, (k, c, rows) in enumerate(self.pool.imap(_screen, jobs)):
                if rows:
                    ids.extend(k + n * chunk), got.extend(c)
                    yield c, rows

        heard = self._collect(chunks())
        return np.array(ids, np.int64), np.array(got, np.int64), heard
