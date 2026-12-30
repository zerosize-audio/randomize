"""Canonical 17 IGFX sound categories, CLAP prompt ensembles, and DSP acoustic scoring rules."""

from __future__ import annotations

import math
from dataclasses import dataclass

CATEGORIES: tuple[str, ...] = (
    "synth",
    "bass",
    "pad",
    "lead",
    "keys",
    "sfx",
    "sequence",
    "ambient",
    "experimental",
    "snare",
    "kick",
    "percussion",
    "hat",
    "cymbal",
    "random",
    "atonal",
    "weird",
)

NUM_CATEGORIES: int = len(CATEGORIES)
CATEGORY_INDEX: dict[str, int] = {name: i for i, name in enumerate(CATEGORIES)}


@dataclass(frozen=True)
class CategorySpec:
    name: str
    primary_probe: str
    clap_prompts: tuple[str, ...]
    negative_prompts: tuple[str, ...]


CATEGORY_SPECS: dict[str, CategorySpec] = {
    "synth": CategorySpec(
        name="synth",
        primary_probe="chord",
        clap_prompts=(
            "classic analog polyphonic synthesizer chord",
            "warm rich sustained electronic polysynth pad brass",
            "vintage hardware polyphonic synthesizer patch",
        ),
        negative_prompts=("drum hit", "pure white noise", "short plucked electric piano", "silence"),
    ),
    "bass": CategorySpec(
        name="bass",
        primary_probe="bass_note",
        clap_prompts=(
            "deep punchy sustained analog synthesizer bass note",
            "warm sub bass FM synth bassline tone",
            "electronic bassline synthesizer sound",
        ),
        negative_prompts=("short kick drum hit", "hi-hat cymbal", "high pitched bell", "bright pad"),
    ),
    "pad": CategorySpec(
        name="pad",
        primary_probe="chord",
        clap_prompts=(
            "lush slow attack warm synthesizer pad chord",
            "sustained lush string pad chord",
            "soft warm evolving polyphonic synth pad",
        ),
        negative_prompts=("short percussive drum hit", "snare", "kick drum", "plucked piano"),
    ),
    "lead": CategorySpec(
        name="lead",
        primary_probe="mid_hold",
        clap_prompts=(
            "fat rich expressive analog sawtooth synth lead melody",
            "cutting monophonic synthesizer lead solo tone",
            "classic bright analog synthesizer lead",
        ),
        negative_prompts=("pure sine whistle", "drum percussion", "sub bass rumble", "ambient drone"),
    ),
    "keys": CategorySpec(
        name="keys",
        primary_probe="chord",
        clap_prompts=(
            "FM electric piano Rhodes keyboard chord",
            "plucked polyphonic synth keys clavinet chord",
            "vintage keyboard electric piano tine tone",
        ),
        negative_prompts=("slow attack pad", "noise sweep", "kick drum", "hi-hat"),
    ),
    "sfx": CategorySpec(
        name="sfx",
        primary_probe="mid_hold",
        clap_prompts=(
            "sci-fi electronic sound effect synthesizer laser sweep",
            "dramatic pitch drop riser or swoosh synth sound effect",
            "cinematic synthetic sci-fi zap or sweep effect",
        ),
        negative_prompts=("plain organ chord", "simple static tone", "steady drum"),
    ),
    # Ready to be sequenced. The rhythm comes from the sequencer, never from the sound.
    "sequence": CategorySpec(
        name="sequence",
        primary_probe="perc_hit",
        clap_prompts=(
            "single short tight synthesizer pluck note",
            "clean punchy staccato analog synth stab, one note",
            "dry snappy electronic bass or pluck note for a techno sequence",
        ),
        negative_prompts=("arpeggio with many notes", "tremolo pulsing gate", "slow ambient pad", "drum hit"),
    ),
    "ambient": CategorySpec(
        name="ambient",
        primary_probe="chord",
        clap_prompts=(
            "vast spacious slow fading ethereal ambient drone soundscape",
            "deep cavernous atmospheric cinematic dark ambient texture",
            "long decaying airy reverberant ambient synth wash",
        ),
        negative_prompts=("short kick drum", "sharp snare snap", "staccato pluck", "fast attack lead"),
    ),
    "experimental": CategorySpec(
        name="experimental",
        primary_probe="mid_hold",
        clap_prompts=(
            "experimental avant-garde modular formant synthesizer texture",
            "complex evolving vowel formant FM electronic sound design",
            "abstract evolving spectral modular synthesizer timbre",
        ),
        negative_prompts=("plain white noise hiss", "conventional piano", "simple sine wave"),
    ),
    "snare": CategorySpec(
        name="snare",
        primary_probe="perc_hit",
        clap_prompts=(
            "electronic synthesizer snare drum hit",
            "crisp punchy analog snare drum with white noise snap",
            "drum machine 808 909 snare percussion sound",
        ),
        negative_prompts=("long sustained pad", "melodic bass note", "high hat"),
    ),
    "kick": CategorySpec(
        name="kick",
        primary_probe="perc_hit",
        clap_prompts=(
            "punchy analog synthesizer kick drum thump impact",
            "deep electronic bass drum 808 909 techno kick hit",
            "hard hitting sub bass drum kick",
        ),
        negative_prompts=("hi-hat noise", "sustained bass note", "sustained synth chord", "bright cymbal"),
    ),
    "percussion": CategorySpec(
        name="percussion",
        primary_probe="perc_hit",
        clap_prompts=(
            "electronic synthesizer percussion hit tom conga or woodblock",
            "tuned woody or metallic percussive synth strike",
            "short punchy drum machine tom rimshot percussion",
        ),
        negative_prompts=("white noise snare", "slow attack sustained pad", "ambient drone"),
    ),
    "hat": CategorySpec(
        name="hat",
        primary_probe="perc_hit",
        clap_prompts=(
            "crisp closed electronic hi-hat drum machine hit",
            "short tight metallic high frequency hi-hat tick",
            "analog synthesizer closed hi-hat noise burst",
        ),
        negative_prompts=("deep bass note", "kick drum", "long crash cymbal", "warm pad"),
    ),
    "cymbal": CategorySpec(
        name="cymbal",
        primary_probe="perc_hit",
        clap_prompts=(
            "shimmering electronic crash cymbal metallic wash",
            "long decaying bright synthesizer ride crash cymbal",
            "metallic high frequency cymbal shimmer sustain",
        ),
        negative_prompts=("deep bass", "short dry kick", "short closed hi-hat", "warm low-pass tone"),
    ),
    "random": CategorySpec(
        name="random",
        primary_probe="mid_hold",
        clap_prompts=(
            "creative musical hardware synthesizer sound",
            "interesting expressive electronic instrument tone",
            "usable studio synthesizer preset",
        ),
        negative_prompts=("silence", "broken glitch click"),
    ),
    "atonal": CategorySpec(
        name="atonal",
        primary_probe="mid_hold",
        clap_prompts=(
            "atonal inharmonic metallic FM bell gong clang synthesizer",
            "non-pitched dissonant ring modulated industrial metal synth",
            "dissonant inharmonic metallic clang electronic timbre",
        ),
        negative_prompts=("clean harmonic major chord", "pure tuned piano", "white noise hiss"),
    ),
    "weird": CategorySpec(
        name="weird",
        primary_probe="mid_hold",
        clap_prompts=(
            "bizarre alien chaotic weird sample and hold glitch synthesizer",
            "crazy stepped sci-fi robot bubbling synth modulation",
            "strange mutated surreal electronic alien creature sound",
        ),
        negative_prompts=("plain conventional electric piano", "simple clean sine", "static chord"),
    ),
}


def _gauss(val: float, target: float, sigma: float) -> float:
    return math.exp(-0.5 * ((val - target) / max(sigma, 1e-6)) ** 2)


def _range_score(val: float, lo: float, hi: float, soft: float) -> float:
    if lo <= val <= hi:
        return 1.0
    dist = (lo - val) if val < lo else (val - hi)
    return math.exp(-0.5 * (dist / max(soft, 1e-6)) ** 2)


def score_dsp_category(
    features: dict[str, float],
    category: str,
    mid_features: dict[str, float] | None = None,
) -> float:
    """Deterministic physical/acoustic score in [0, 1] for a single category from DSP features.

    Uses `mid_features` (from the 1.1s held C4 `mid_hold` probe) for cross-probe invariants:
      - One-shot drums (`kick`/`snare`/`percussion`/`hat`/`cymbal`) MUST decay on a held key
        (`mid_sus <= 0.08`), making it impossible for sustained synths/pads to win drum classes.
      - `bass` MUST stay dark, fast-attack, low-reverb, and sustained even on `mid_hold`,
        making it impossible for lush slow pads or bright leads to win `bass`!
    """
    mf = mid_features if mid_features is not None else features
    c = features["centroid_hz"]
    flat = features["flatness"]
    flux = features["flux"]
    pitch = features["pitch_conf"]
    sub = features["sub_ratio"]
    low = features["low_ratio"]
    mid = features["mid_ratio"]
    high = features["high_ratio"]
    atk = features["attack_ms"]
    dec = features["decay_ms"]
    sus = features["sustain_ratio"]
    tail = features["tail_ratio"]
    rhy = features["rhythm_mod"]
    env_mod = features.get("env_mod_depth", 0.0)
    fund = features.get("fund_anchor", low + 0.5 * mid)
    glide = features.get("pitch_glide", 0.0)
    ent = features.get("spec_entropy", 0.4)
    c_std = features.get("centroid_std", 0.1)
    width = features["stereo_width"]

    # Cross-probe held-note invariants from `mid_hold`
    m_c = mf["centroid_hz"]
    m_atk = mf["attack_ms"]
    m_sus = mf["sustain_ratio"]
    m_dec = mf["decay_ms"]
    m_width = mf["stereo_width"]
    m_env_mod = mf.get("env_mod_depth", 0.0)

    if category == "synth":
        # Rich sustained polyphonic polysynth/brass/digital-FM chord:
        # spans warm dark analog brass (350Hz) to bright crisp FM poly (2600Hz)!
        gate = (
            _range_score(sus, 0.36, 1.0, 0.14)
            * _range_score(atk, 18.0, 145.0, 42.0)
            * _range_score(tail, 0.0, 0.24, 0.12)
            * _range_score(env_mod, 0.0, 0.55, 0.18)
        )
        core = (
            0.30 * _range_score(c, 350.0, 2600.0, 650.0)
            + 0.25 * _range_score(pitch, 0.55, 1.0, 0.18)
            + 0.25 * _range_score(sus, 0.45, 1.0, 0.16)
            + 0.20 * _range_score(atk, 24.0, 125.0, 35.0)
        )
        return float(core * (0.20 + 0.80 * gate))
    if category == "bass":
        # Deep sustained low-end bassline:
        # spans warm 808 sub (70Hz), punchy DX100 FM bass (240Hz), and gritty acid/reese (520Hz)!
        gate = (
            _range_score(m_sus, 0.36, 1.0, 0.10)
            * _range_score(m_c, 55.0, 580.0, 130.0)
            * _range_score(m_atk, 1.0, 34.0, 16.0)
            * _range_score(m_width, 0.0, 0.28, 0.12)
        )
        core = (
            0.34 * _range_score(sub + low, 0.70, 1.0, 0.16)
            + 0.24 * _range_score(m_c, 65.0, 480.0, 150.0)
            + 0.22 * _range_score(pitch, 0.68, 1.0, 0.16)
            + 0.20 * _range_score(dec, 260.0, 1400.0, 100.0)
        )
        return float(core * (0.12 + 0.88 * gate))
    if category == "pad":
        # Lush medium-slow synth pad: spans dark warm analog (280Hz) to bright choir/glass FM pad (2500Hz)!
        gate = (
            _range_score(atk, 130.0, 380.0, 52.0)
            * _range_score(sus, 0.40, 1.0, 0.14)
            * _range_score(tail, 0.0, 0.26, 0.10)
        )
        core = (
            0.34 * _range_score(atk, 150.0, 350.0, 55.0)
            + 0.26 * _range_score(sus, 0.48, 1.0, 0.16)
            + 0.22 * _range_score(c, 280.0, 2500.0, 750.0)
            + 0.18 * _range_score(pitch, 0.50, 1.0, 0.20)
        )
        return float(core * (0.15 + 0.85 * gate))
    if category == "lead":
        # Fat, singing, harmonically-rich solo synth lead (instant attack, bright C4 harmonics,
        # real C4 fundamental anchor, sustained, NOT pulsing sequence or dark bass!)
        gate = (
            _range_score(c, 850.0, 3600.0, 350.0)
            * _range_score(fund, 0.20, 0.92, 0.10)
            * _range_score(sus, 0.42, 1.0, 0.14)
            * _range_score(atk, 1.0, 55.0, 26.0)
            * _range_score(env_mod, 0.0, 0.62, 0.18)
        )
        core = (
            0.28 * _range_score(c, 950.0, 3200.0, 650.0)
            + 0.24 * _range_score(pitch, 0.78, 1.0, 0.12)
            + 0.24 * _range_score(fund, 0.28, 0.90, 0.12)
            + 0.24 * _range_score(atk, 1.0, 30.0, 16.0)
        )
        return float(core * (0.15 + 0.85 * gate))
    if category == "keys":
        # Instant-attack decaying FM electric piano / clav / bell-keys chord:
        # gated on fast attack + medium decay (140..500 ms) + low-mid sustain + melodic centroid (>=400Hz)!
        gate = (
            _range_score(atk, 1.0, 32.0, 14.0)
            * _range_score(dec, 140.0, 540.0, 70.0)
            * _range_score(sus, 0.06, 0.38, 0.09)
            * _range_score(c, 420.0, 3200.0, 150.0)
        )
        core = (
            0.28 * _range_score(atk, 1.0, 22.0, 12.0)
            + 0.26 * _range_score(dec, 170.0, 480.0, 85.0)
            + 0.24 * _range_score(pitch, 0.55, 1.0, 0.18)
            + 0.22 * _range_score(c, 500.0, 2500.0, 700.0)
        )
        return float(core * (0.12 + 0.88 * gate))
    if category == "sfx":
        # Dramatic sci-fi sweep / riser / laser zap (strong pitch/centroid glide + high flux)
        gate = (
            _range_score(glide, 0.45, 3.0, 0.18)
            * _range_score(flux, 0.22, 1.8, 0.09)
            * _range_score(high, 0.0, 0.52, 0.15)
        )
        core = (
            0.38 * _range_score(glide, 0.55, 3.0, 0.20)
            + 0.34 * _range_score(flux, 0.28, 1.8, 0.10)
            + 0.28 * _range_score(c_std, 0.40, 2.5, 0.22)
        )
        return float(core * (0.12 + 0.88 * gate))
    if category == "sequence":
        # One tight pitched note. That it doesn't pulse is measured by gates.steady on a held note.
        gate = _range_score(atk, 0.0, 30.0, 20.0) * _range_score(pitch, 0.50, 1.0, 0.20) * _range_score(tail, 0.0, 0.08, 0.08)
        core = 0.6 * _range_score(pitch, 0.62, 1.0, 0.18) + 0.4 * _range_score(c, 200.0, 3200.0, 700.0)
        return float(core * (0.10 + 0.90 * gate))
    if category == "ambient":
        # Vast slow-blooming reverberant atmospheric soundscape:
        # HARD gate on cavernous release/reverb tail (`tail >= 0.20`) + slow bloom (`atk >= 220 ms`)!
        gate = (
            _range_score(tail, 0.20, 1.0, 0.07)
            * _range_score(atk, 220.0, 1050.0, 75.0)
            * _range_score(env_mod, 0.0, 0.45, 0.16)
        )
        core = (
            0.44 * _range_score(tail, 0.26, 1.0, 0.09)
            + 0.34 * _range_score(atk, 260.0, 950.0, 85.0)
            + 0.12 * _range_score(sus, 0.36, 1.0, 0.18)
            + 0.10 * _range_score(width, 0.06, 1.0, 0.08)
        )
        return float(core * (0.08 + 0.92 * gate))
    if category == "experimental":
        # Evolving formant/BPF modular FM texture (spectral movement `flux` + `c_std`, moderate entropy, NOT static synth!)
        gate = (
            _range_score(flux, 0.18, 1.5, 0.08)
            * _range_score(c_std, 0.34, 1.5, 0.14)
            * _range_score(m_sus, 0.20, 1.0, 0.12)
            * _range_score(env_mod, 0.05, 0.62, 0.14)
        )
        core = (
            0.32 * _range_score(flux, 0.22, 1.4, 0.09)
            + 0.32 * _range_score(c_std, 0.42, 1.3, 0.16)
            + 0.20 * _range_score(ent, 0.34, 0.72, 0.12)
            + 0.16 * _range_score(c, 500.0, 3000.0, 650.0)
        )
        return float(core * (0.12 + 0.88 * gate))
    if category == "snare":
        # Punchy one-shot snare drum: spans tight 808 snap, fat 909 mid crack, metallic FM & dub snare!
        gate = (
            _range_score(m_sus, 0.0, 0.08, 0.05)
            * _range_score(flat, 0.08, 0.85, 0.07)
            * _range_score(mid, 0.16, 0.82, 0.12)
        )
        core = (
            0.28 * _range_score(atk, 0.5, 12.0, 7.0)
            + 0.24 * _range_score(dec, 40.0, 320.0, 85.0)
            + 0.26 * _range_score(flat, 0.10, 0.80, 0.08)
            + 0.22 * _range_score(c, 900.0, 5800.0, 1400.0)
        )
        return float(core * (0.12 + 0.88 * gate))
    if category == "kick":
        # Diverse one-shot kicks: spans booming 808 sub (300ms), punchy 909 click, distorted FM techno,
        # minimal knock (25-60ms), psytrance zap, lo-fi MPC, and amp-driven industrial kicks!
        # Hard-gated on one-shot decay (`m_sus <= 0.10`) + dominant low/sub weight (`sub+low >= 0.64`)!
        gate = (
            _range_score(m_sus, 0.0, 0.10, 0.045)
            * _range_score(sub, 0.34, 0.99, 0.14)
            * _range_score(sub + low, 0.64, 1.0, 0.12)
            * _range_score(m_dec, 20.0, 380.0, 80.0)
        )
        core = (
            0.32 * _range_score(sub + low, 0.72, 1.0, 0.14)
            + 0.26 * _range_score(dec, 25.0, 340.0, 75.0)
            + 0.22 * _range_score(atk, 0.5, 10.0, 6.0)
            + 0.20 * _range_score(c, 45.0, 480.0, 140.0)
        )
        return float(core * (0.10 + 0.90 * gate))
    if category == "percussion":
        # Diverse one-shot percussion: 808/909 toms, congas, woodblocks, metallic cowbells, FM kalimbas!
        gate = (
            _range_score(m_sus, 0.0, 0.07, 0.04)
            * _range_score(flat, 0.0, 0.14, 0.07)
            * _range_score(sub, 0.0, 0.45, 0.14)
            * _range_score(mid, 0.32, 1.0, 0.15)
        )
        core = (
            0.28 * _range_score(atk, 0.5, 12.0, 7.0)
            + 0.26 * _range_score(dec, 28.0, 280.0, 75.0)
            + 0.24 * _range_score(mid, 0.42, 1.0, 0.16)
            + 0.22 * _range_score(c, 260.0, 3200.0, 800.0)
        )
        return float(core * (0.12 + 0.88 * gate))
    if category == "hat":
        # Crisp tight one-shot high-frequency hi-hat (`m_sus <= 0.05`, `dec <= 140 ms`)!
        gate = (
            _range_score(m_sus, 0.0, 0.05, 0.04)
            * _range_score(high, 0.68, 1.0, 0.12)
            * _range_score(dec, 10.0, 140.0, 45.0)
        )
        core = (
            0.34 * _range_score(high, 0.72, 1.0, 0.12)
            + 0.30 * _range_score(c, 5000.0, 14000.0, 1200.0)
            + 0.20 * _range_score(dec, 15.0, 120.0, 45.0)
            + 0.16 * _range_score(atk, 0.5, 8.0, 5.0)
        )
        return float(core * (0.10 + 0.90 * gate))
    if category == "cymbal":
        # Long shimmering metallic crash/ride wash (high freq + long perc decay + instant hit!)
        gate = (
            _range_score(high, 0.52, 1.0, 0.14)
            * _range_score(dec, 280.0, 780.0, 110.0)
            * _range_score(atk, 0.5, 45.0, 20.0)
        )
        core = (
            0.32 * _range_score(high, 0.56, 1.0, 0.14)
            + 0.28 * _range_score(c, 3500.0, 11500.0, 1200.0)
            + 0.26 * _range_score(dec, 320.0, 760.0, 120.0)
            + 0.14 * _range_score(flat, 0.10, 1.0, 0.09)
        )
        return float(core * (0.10 + 0.90 * gate))
    if category == "atonal":
        # Dense inharmonic metallic/industrial FM bell/gong clang:
        # Spectral entropy >= 0.36 + low pitch + sustained clang (distinct from clean synth & white noise!)
        gate = (
            _range_score(ent, 0.36, 0.78, 0.09)
            * _range_score(1.0 - pitch, 0.26, 1.0, 0.14)
            * _range_score(high, 0.04, 0.56, 0.14)
            * _range_score(m_sus, 0.15, 1.0, 0.10)
            * _range_score(m_env_mod, 0.0, 0.55, 0.15)
        )
        core = (
            0.40 * _range_score(ent, 0.44, 0.76, 0.10)
            + 0.34 * _range_score(1.0 - pitch, 0.36, 1.0, 0.16)
            + 0.26 * _range_score(c, 650.0, 4200.0, 850.0)
        )
        return float(core * (0.10 + 0.90 * gate))
    if category == "weird":
        # Chaotic stepped S&H alien creature glitch (HUGE centroid jumping + high entropy + lower pitch than tonal sequence!)
        gate = (
            _range_score(c_std, 0.70, 3.0, 0.20)
            * _range_score(ent, 0.42, 0.90, 0.10)
            * _range_score(flux, 0.28, 1.8, 0.10)
        )
        core = (
            0.36 * _range_score(c_std, 0.90, 3.0, 0.22)
            + 0.32 * _range_score(ent, 0.48, 0.85, 0.12)
            + 0.32 * _range_score(flux, 0.32, 1.8, 0.10)
        )
        return float(core * (0.10 + 0.90 * gate))
    # "random": rewards any vivid, dynamically healthy, musically interesting sound
    return (
        0.35 * _range_score(features["rms"], 0.04, 0.55, 0.05)
        + 0.30 * _range_score(c, 150.0, 6500.0, 1500.0)
        + 0.20 * _range_score(features["crest"], 1.5, 14.0, 4.0)
        + 0.15 * _range_score(flux, 0.04, 1.2, 0.10)
    )
