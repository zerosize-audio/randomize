"""What can be measured from a sound: DSP features of one probe, and CLAP scores."""

from __future__ import annotations

import math

import numpy as np

from .categories import CATEGORIES, CATEGORY_SPECS, NUM_CATEGORIES


def probe_features(stereo: np.ndarray, sr: int) -> tuple[bool, str, dict[str, float]]:
    """Checks hard usability and extracts fast pure-NumPy acoustic features for one probe."""
    if stereo.size == 0:
        return False, "empty", {}
    if not np.all(np.isfinite(stereo)):
        return False, "non_finite", {}

    mono = 0.5 * (stereo[:, 0] + stereo[:, 1]) if stereo.ndim == 2 else stereo
    mono = mono.astype(np.float32, copy=False)

    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    dc = float(abs(np.mean(mono)))
    clip_frac = float(np.mean(np.abs(mono) >= 0.995))

    if peak < 0.01 or rms < 0.0025:
        return False, "silent", {}
    if dc > 0.12:
        return False, "dc_offset", {}
    if clip_frac > 0.25:
        return False, "clipping", {}

    crest = peak / max(rms, 1e-6)
    if crest < 1.05 or crest > 40.0:
        return False, "bad_crest", {}

    # Remove tiny DC before spectral analysis
    sig = mono - float(np.mean(mono))
    n = sig.shape[0]

    # Envelope (10 ms RMS frames)
    hop_env = max(1, int(sr * 0.010))
    n_env = max(1, n // hop_env)
    trimmed = sig[: n_env * hop_env].reshape(n_env, hop_env)
    env = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    env_peak = float(np.max(env))
    env_peak_idx = int(np.argmax(env))

    # Attack time: ms from onset (>10% peak) to first sustained peak/shoulder (>=75% peak).
    # Using 0.75*peak avoids false 150ms attacks when chorus/vibrato nudges an instant-attack
    # lead or bass from 0.88 to 1.00 later in the held note.
    onset_candidates = np.where(env >= 0.10 * env_peak)[0]
    onset_idx = int(onset_candidates[0]) if onset_candidates.size else 0
    reach75 = np.where(env[onset_idx:] >= 0.75 * env_peak)[0]
    atk_frames = int(reach75[0]) if reach75.size else max(0, env_peak_idx - onset_idx)
    attack_ms = float(max(1.0, atk_frames * 10.0))

    # Decay time (ms after peak until dropping below 25% of peak)
    post = env[env_peak_idx:]
    drop25 = np.where(post <= 0.25 * env_peak)[0]
    decay_ms = float((int(drop25[0]) if drop25.size else len(post)) * 10.0)

    # Sustain ratio (mid-body RMS vs peak) and tail ratio (last 20% vs peak)
    body_start = min(n_env - 1, env_peak_idx + max(1, n_env // 8))
    body_end = max(body_start + 1, int(n_env * 0.65))
    sustain_ratio = float(np.mean(env[body_start:body_end]) / max(env_peak, 1e-6))
    tail_start = max(1, int(n_env * 0.80))
    tail_rms = float(np.mean(env[tail_start:]))
    tail_ratio = float(tail_rms / max(env_peak, 1e-6))

    # Rhythmic modulation energy (2..16 Hz envelope FFT band power) + body pulsing depth
    rhythm_mod = 0.0
    env_mod_depth = 0.0
    if env.size >= 16:
        env_ac = env - float(np.mean(env))
        env_spec = np.abs(np.fft.rfft(env_ac * np.hanning(env.size)))
        env_freqs = np.fft.rfftfreq(env.size, d=hop_env / float(sr))
        band = (env_freqs >= 2.0) & (env_freqs <= 16.0)
        tot = float(np.sum(env_spec) + 1e-8)
        if np.any(band):
            # Capture fundamental + harmonics of square/saw rhythmic gates
            rhythm_mod = float(np.sum(env_spec[band]) / tot) * 1.45
            rhythm_mod = min(1.0, rhythm_mod)
        # Sustained rhythmic pulsing depth inside the held body (15%..72%)
        m_lo = max(1, int(env.size * 0.15))
        m_hi = max(m_lo + 4, int(env.size * 0.72))
        body_env = env[m_lo:m_hi]
        b_mean = float(np.mean(body_env))
        if b_mean > 0.08 * env_peak:
            env_mod_depth = float(np.clip(np.std(body_env) / max(b_mean, 1e-6), 0.0, 1.5))

    # STFT spectral descriptors (window 1024, hop 512)
    win_len = 1024
    hop = 512
    if n < win_len:
        sig_pad = np.pad(sig, (0, win_len - n))
    else:
        sig_pad = sig
    n_frames = max(1, 1 + (sig_pad.shape[0] - win_len) // hop)
    frames = np.lib.stride_tricks.as_strided(
        sig_pad,
        shape=(n_frames, win_len),
        strides=(sig_pad.strides[0] * hop, sig_pad.strides[0]),
    )
    window = np.hanning(win_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * window[None, :], axis=1)).astype(np.float32)
    power = mag * mag + 1e-12
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr)).astype(np.float32)

    # Focus on active frames (> 15% of max frame energy)
    frame_e = np.sum(power, axis=1)
    active_mask = frame_e >= 0.02 * float(np.max(frame_e))
    if not np.any(active_mask):
        active_mask[:] = True
    p_act = power[active_mask]
    m_act = mag[active_mask]

    p_sum = np.sum(p_act, axis=1) + 1e-12
    centroid_hz = float(np.mean(np.sum(p_act * freqs[None, :], axis=1) / p_sum))

    # Spectral flatness (geometric / arithmetic mean)
    geo = np.exp(np.mean(np.log(p_act), axis=1))
    arith = np.mean(p_act, axis=1)
    flatness = float(np.mean(geo / np.maximum(arith, 1e-12)))

    # Spectral rolloff (85%)
    cdf = np.cumsum(p_act, axis=1) / p_sum[:, None]
    roll_idx = np.argmax(cdf >= 0.85, axis=1)
    rolloff_hz = float(np.mean(freqs[roll_idx]))

    # Spectral flux across consecutive active frames
    if m_act.shape[0] >= 2:
        m_norm = m_act / (np.linalg.norm(m_act, axis=1, keepdims=True) + 1e-8)
        flux = float(np.mean(np.linalg.norm(np.diff(m_norm, axis=0), axis=1)))
    else:
        flux = 0.0

    # Frequency band ratios + fundamental anchor (140..700 Hz) + early-to-body spectral glide
    mean_p = np.mean(p_act, axis=0)
    tot_p = float(np.sum(mean_p) + 1e-12)
    sub_ratio = float(np.sum(mean_p[freqs < 140.0]) / tot_p)
    low_ratio = float(np.sum(mean_p[(freqs >= 140.0) & (freqs < 400.0)]) / tot_p)
    mid_ratio = float(np.sum(mean_p[(freqs >= 400.0) & (freqs < 2500.0)]) / tot_p)
    high_ratio = float(np.sum(mean_p[freqs >= 2500.0]) / tot_p)
    fund_anchor = float(np.sum(mean_p[(freqs >= 140.0) & (freqs < 700.0)]) / tot_p)

    # Spectral entropy (0 = pure tone, 0.2..0.4 = harmonic synth, 0.5..0.8 = dense inharmonic FM clang, >0.85 = noise)
    p_prob = mean_p / tot_p
    spec_entropy = float(-np.sum(p_prob * np.log(p_prob + 1e-12)) / math.log(max(2, mean_p.size)))

    # Frame-to-frame log-centroid variability (captures S&H weird / sweeping sfx / evolving experimental)
    c_frames_all = np.sum(p_act * freqs[None, :], axis=1) / p_sum
    centroid_std = float(np.std(np.log2(np.maximum(c_frames_all, 30.0)))) if c_frames_all.size >= 3 else 0.0

    # Pitch/centroid glide: relative log-centroid shift between onset (first ~50ms) and body
    pitch_glide = 0.0
    if p_act.shape[0] >= 6:
        early_n = min(4, max(2, p_act.shape[0] // 8))
        c_early = float(np.mean(c_frames_all[:early_n]))
        c_body = float(np.mean(c_frames_all[early_n : max(early_n + 2, p_act.shape[0] // 2)]))
        pitch_glide = float(np.clip(abs(math.log2(max(c_early, 30.0) / max(c_body, 30.0))), 0.0, 3.0))

    # Pitch confidence via normalized autocorrelation on active peak slice
    ac_len = min(4096, n)
    start_ac = min(max(0, env_peak_idx * hop_env), max(0, n - ac_len))
    seg = sig[start_ac : start_ac + ac_len]
    seg = seg - float(np.mean(seg))
    pitch_conf = 0.0
    if seg.size >= 512:
        f_seg = np.fft.rfft(seg, n=2 * seg.size)
        ac = np.fft.irfft(f_seg * np.conj(f_seg))[: seg.size]
        ac0 = float(ac[0])
        if ac0 > 1e-8:
            min_lag = max(2, int(sr / 2000.0))
            max_lag = min(seg.size // 2, int(sr / 30.0))
            if max_lag > min_lag:
                pitch_conf = float(np.clip(np.max(ac[min_lag:max_lag]) / ac0, 0.0, 1.0))

    # Stereo width
    stereo_width = 0.0
    if stereo.ndim == 2 and stereo.shape[1] == 2:
        diff_rms = float(np.sqrt(np.mean((stereo[:, 0] - stereo[:, 1]) ** 2) + 1e-12))
        sum_rms = float(np.sqrt(np.mean((stereo[:, 0] + stereo[:, 1]) ** 2) + 1e-12))
        stereo_width = float(np.clip(diff_rms / max(sum_rms, 1e-6), 0.0, 1.0))

    feats = {
        "rms": rms,
        "peak": peak,
        "crest": crest,
        "centroid_hz": centroid_hz,
        "rolloff_hz": rolloff_hz,
        "flatness": flatness,
        "flux": flux,
        "pitch_conf": pitch_conf,
        "sub_ratio": sub_ratio,
        "low_ratio": low_ratio,
        "mid_ratio": mid_ratio,
        "high_ratio": high_ratio,
        "attack_ms": attack_ms,
        "decay_ms": decay_ms,
        "sustain_ratio": sustain_ratio,
        "tail_ratio": tail_ratio,
        "rhythm_mod": rhythm_mod,
        "env_mod_depth": env_mod_depth,
        "fund_anchor": fund_anchor,
        "pitch_glide": pitch_glide,
        "spec_entropy": spec_entropy,
        "centroid_std": centroid_std,
        "stereo_width": stereo_width,
    }
    return True, "", feats


class ClapScorer:
    """Optional zero-shot CLAP audio-text scorer using `laion/clap-htsat-unfused`."""

    def __init__(self, model_id: str = "laion/clap-htsat-unfused") -> None:
        import torch
        from transformers import ClapModel, ClapProcessor
        from transformers.utils import logging

        logging.disable_progress_bar()

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.torch = torch
        self.processor = ClapProcessor.from_pretrained(model_id)
        self.model = ClapModel.from_pretrained(model_id).to(self.device)
        self.model.eval()

        # Precompute normalized text embeddings per category (positive & negative ensembles)
        self.pos_embs = np.zeros((NUM_CATEGORIES, 512), dtype=np.float32)
        self.neg_embs = np.zeros((NUM_CATEGORIES, 512), dtype=np.float32)

        with torch.no_grad():
            for idx, name in enumerate(CATEGORIES):
                spec = CATEGORY_SPECS[name]
                p_in = self.processor(text=list(spec.clap_prompts), return_tensors="pt", padding=True)
                p_in = {k: v.to(self.device) for k, v in p_in.items()}
                p_emb = self.model.get_text_features(**p_in)
                if not isinstance(p_emb, torch.Tensor):
                    p_emb = p_emb.pooler_output
                p_emb = p_emb / p_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                p_mean = p_emb.mean(dim=0)
                p_mean = p_mean / p_mean.norm().clamp(min=1e-6)
                self.pos_embs[idx] = p_mean.cpu().numpy()

                n_in = self.processor(
                    text=list(spec.negative_prompts), return_tensors="pt", padding=True
                )
                n_in = {k: v.to(self.device) for k, v in n_in.items()}
                n_emb = self.model.get_text_features(**n_in)
                if not isinstance(n_emb, torch.Tensor):
                    n_emb = n_emb.pooler_output
                n_emb = n_emb / n_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                n_mean = n_emb.mean(dim=0)
                n_mean = n_mean / n_mean.norm().clamp(min=1e-6)
                self.neg_embs[idx] = n_mean.cpu().numpy()

        # Text-prompt centering cancels CLAP's prompt-prior bias (where e.g. "bass"/"hat"
        # sit closer to generic synth audio than "cymbal"/"ambient" by +0.35!).
        spec_mask = np.arange(NUM_CATEGORIES) != 14
        pos_mean = np.mean(self.pos_embs[spec_mask], axis=0, keepdims=True)
        neg_mean = np.mean(self.neg_embs[spec_mask], axis=0, keepdims=True)
        self.pos_centered = self.pos_embs - pos_mean
        self.neg_centered = self.neg_embs - neg_mean

    def score_batch(self, mono_audios: list[np.ndarray], sr: int, chunk_size: int = 32) -> np.ndarray:
        """Scores a batch of mono audio clips -> [B, 17] bias-calibrated scores in [0, 1]."""
        target_sr = 48000
        a_chunks: list[np.ndarray] = []
        for start in range(0, len(mono_audios), chunk_size):
            sub = mono_audios[start : start + chunk_size]
            resampled = [_resample_linear(a, sr, target_sr) for a in sub]
            inputs = self.processor(
                audio=resampled, sampling_rate=target_sr, return_tensors="pt", padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.no_grad():
                a_emb = self.model.get_audio_features(**inputs)
                if not isinstance(a_emb, self.torch.Tensor):
                    a_emb = a_emb.pooler_output
                a_emb = a_emb / a_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                a_chunks.append(a_emb.cpu().numpy())
        a_np = np.concatenate(a_chunks, axis=0)

        # Blend zero-centered relative semantic match (eliminates +0.35 prompt bias!)
        # with mild absolute quality anchor so non-musical sounds stay low.
        rel_pos = a_np @ self.pos_centered.T  # [B, 17] zero-mean across categories
        rel_neg = a_np @ self.neg_centered.T  # [B, 17]
        abs_pos = a_np @ self.pos_embs.T      # [B, 17]
        # Wildcard "random" uses pure absolute quality score
        margin = (0.75 * (rel_pos - 0.25 * rel_neg) + 0.25 * abs_pos) * 7.0
        margin[:, 14] = (abs_pos[:, 14] - 0.35 * (a_np @ self.neg_embs[14])) * 4.5
        return (1.0 / (1.0 + np.exp(-margin))).astype(np.float32)


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    dst_len = max(1, int(round(x.shape[0] * dst_sr / float(src_sr))))
    xp = np.linspace(0.0, 1.0, num=x.shape[0], dtype=np.float32)
    fp = np.linspace(0.0, 1.0, num=dst_len, dtype=np.float32)
    return np.interp(fp, xp, x).astype(np.float32)
