"""Subprocess streaming client for the compiled Rust real-synth `igfx_harness`."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


KEEP = 48  # patches


@dataclass
class HarnessInfo:
    synth: str
    sample_rate: int
    polyphony: int
    num_params: int
    seed_presets: int


class SynthHarnessBridge:
    """Keeps a warm multi-core Rust `igfx_harness` process alive across closed-loop training rounds."""

    def __init__(
        self,
        harness_bin: str | Path,
        manifest_path: str | Path,
        sample_rate: int = 44100,
        firmware_path: str | Path | None = None,
        threads: int = 0,
        extra: list[str] | None = None,
    ) -> None:
        cmd = [
            str(harness_bin),
            "--manifest",
            str(manifest_path),
            "--sample-rate",
            str(sample_rate),
        ]
        if firmware_path:
            cmd.extend(["--firmware", str(firmware_path)])
        if threads > 0:
            cmd.extend(["--threads", str(threads)])
        cmd.extend(extra or [])

        #: {(patch, probe): audio} of the last sounds, or None. A sound that passes the screening is
        #: described right after, and an engine that emulates its hardware plays it only once.
        self.kept: dict[tuple[bytes, str], np.ndarray] | None = None

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # stream harness diagnostics directly to stderr
            bufsize=0,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("igfx_harness exited before emitting ready handshake")
        info = json.loads(ready_line.decode("utf-8"))
        if not info.get("ready"):
            raise RuntimeError(f"igfx_harness failed to boot: {info}")
        self.info = HarnessInfo(
            synth=str(info["synth"]),
            sample_rate=int(info["sample_rate"]),
            polyphony=int(info["polyphony"]),
            num_params=int(info["num_params"]),
            seed_presets=int(info.get("seed_presets", 0)),
        )

    def render_batch(
        self,
        param_batch: np.ndarray,
        probes: list[str] | None = None,
    ) -> tuple[int, list[dict[str, np.ndarray]]]:
        """`render`, without playing again what is still kept."""
        names = probes or ["bass_note", "mid_hold", "perc_hit", "chord"]
        if self.kept is None:
            return self.render(param_batch, names)
        keys = [np.asarray(row, np.float32).tobytes() for row in param_batch]
        missing: dict[tuple[str, ...], list[int]] = {}
        for i, k in enumerate(keys):
            missing.setdefault(tuple(n for n in names if (k, n) not in self.kept), []).append(i)
        for new, rows in missing.items():
            if new:
                for i, sound in zip(rows, self.render(param_batch[rows], list(new))[1]):
                    self.kept.update({(keys[i], n): x for n, x in sound.items()})
        out = [{name: self.kept[k, name] for name in names} for k in keys]
        while len(self.kept) > 4 * KEEP:  # the oldest first
            del self.kept[next(iter(self.kept))]
        return self.info.sample_rate, out

    def render(
        self,
        param_batch: np.ndarray,
        probes: list[str] | None = None,
    ) -> tuple[int, list[dict[str, np.ndarray]]]:
        """Renders `[B, P]` patches on the real synth -> `(sample_rate, list[probe -> stereo [T, 2]])`."""
        assert self.proc.stdin is not None and self.proc.stdout is not None
        probe_list = probes or ["bass_note", "mid_hold", "perc_hit", "chord"]
        req = {
            "cmd": "render_batch",
            "probes": probe_list,
            "patches": [
                {"id": i, "values": [float(v) for v in row]}
                for i, row in enumerate(param_batch)
            ],
        }
        payload = (json.dumps(req) + "\n").encode("utf-8")
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

        hdr_line = self.proc.stdout.readline()
        if not hdr_line:
            raise RuntimeError("igfx_harness terminated unexpectedly during render_batch")
        hdr = json.loads(hdr_line.decode("utf-8"))
        if not hdr.get("ok"):
            raise RuntimeError(f"igfx_harness error: {hdr}")

        sr = int(hdr["sample_rate"])
        ch = int(hdr.get("channels", 2))
        probe_frames: dict[str, int] = hdr["probe_frames"]

        # Read exact binary PCM bytes for each patch
        out_by_id: dict[int, dict[str, np.ndarray]] = {}
        for meta in hdr["results"]:
            byte_len = int(meta["byte_len"])
            raw = _read_exact(self.proc.stdout, byte_len)
            floats = np.frombuffer(raw, dtype="<f4")
            cursor = 0
            patch_probes: dict[str, np.ndarray] = {}
            for p_name in probe_list:
                n_frames = int(probe_frames[p_name])
                count = n_frames * ch
                seg = floats[cursor : cursor + count].reshape(n_frames, ch).copy()
                patch_probes[p_name] = seg
                cursor += count
            out_by_id[int(meta["id"])] = patch_probes

        return sr, [out_by_id[i] for i in range(len(param_batch))]

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(b'{"cmd":"quit"}\n')
                self.proc.stdin.flush()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self) -> "SynthHarnessBridge":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _read_exact(stream: object, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)  # type: ignore[attr-defined]
        if not chunk:
            raise RuntimeError(f"Unexpected EOF from igfx_harness ({remaining} bytes remaining)")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
