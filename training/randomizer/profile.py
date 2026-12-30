"""Everything about one synth that the parameter list doesn't say: igfx/profile.toml."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import numpy as np

from .categories import CATEGORIES
from .gates import gates_for
from .manifest import SynthManifest

KEY, RACK_KEY, MACROS = 64, 16, 12  # the network's input: sound key, effects key, macros
MACRO0 = KEY + RACK_KEY
SIZES = {"steps": 40000, "model_bytes": 0, "slots": 128, "spares": 64, "racks": 8, "layers": 4, "flow_steps": 3, "bits": 16, "max_bytes": 4 << 20}
PATHS = {"manifest": "igfx/param_manifest.json", "work": ".igfx-factory", "harness_args": [], "seeds": ""}


class Profile:
    def __init__(self, path: str | Path) -> None:
        path = Path(path).resolve()
        self.path, self.repo = path, path.parent.parent
        self.raw = tomllib.loads(path.read_text())
        paths = PATHS | self.raw["paths"]
        self.manifest_path = self.repo / paths["manifest"]
        self.harness = self.repo / paths["harness"]
        self.harness_args = [str(a) for a in paths["harness_args"]]
        self.model_path = self.repo / paths["model"]
        self.seeds = self.repo / paths["seeds"] if paths["seeds"] else None
        self.work = self.repo / paths["work"]
        self.work.mkdir(exist_ok=True)
        self.size = SIZES | self.raw.get("sizes", {})
        if self.size["slots"] > 256:
            raise ValueError("at most 256 slots: the plugin's deck stores them as u8")
        self.man = SynthManifest.load(self.manifest_path)
        self.params = self.man.active_params
        self.ids = [p.id for p in self.params]
        self.ix = {k: i for i, k in enumerate(self.ids)}
        self.lo = np.array([p.min_val for p in self.params], np.float32)
        self.hi = np.array([p.max_val for p in self.params], np.float32)
        self.default = np.array([p.default_val for p in self.params], np.float32)
        self._read_tuning()
        self._read_effects()
        self._read_macros()
        self._read_inaudible()
        self._read_loudness()
        self.sections = {k: self.dims(v) for k, v in self.raw.get("sections", {}).items()}
        self.redraw = [self._id(k) for k in self.raw.get("search", {}).get("redraw", [])]
        self.recipes = {c: [(self._match(k), v) for k, v in r.items()] for c, r in self.raw.get("recipes", {}).items()}
        self.kinds = self.raw.get("kinds", {})
        for c in [*self.recipes, *self.raw.get("gates", {}), *self.kinds]:
            self._category(c)
        self.gates = gates_for(self.raw.get("gates", {}))

    # Names in the profile have to exist: a typo would silently switch a rule off.
    def _id(self, name: str) -> int:
        if name not in self.ix:
            raise ValueError(f"{self.path.name}: no parameter {name!r}")
        return self.ix[name]

    def _match(self, pattern: str) -> list[int]:
        found = [i for i, k in enumerate(self.ids) if re.fullmatch(pattern, k)]
        if not found:
            raise ValueError(f"{self.path.name}: no parameter matches {pattern!r}")
        return found

    def _category(self, name: str) -> int:
        if name not in CATEGORIES:
            raise ValueError(f"{self.path.name}: no category {name!r}")
        return CATEGORIES.index(name)

    def dims(self, pattern: str) -> np.ndarray:
        """The places in the vector of all parameters that match."""
        mask = np.zeros(self.man.vec_dim, bool)
        for i in self._match(pattern):
            p = self.params[i]
            mask[p.vec_offset : p.vec_offset + p.vec_width] = True
        return mask

    def _read_tuning(self) -> None:
        t = self.raw.get("tuning", {})
        self.pitched = [self._category(c) for c in t.get("pitched", ["synth", "keys", "lead", "pad", "bass"])]
        #: (parameter, middle, step, categories): transposition that may only move in whole steps
        self.steps = [(self._id(k), r["center"], r.get("step", 12), [self._category(c) for c in r["for"]]) for k, r in t.get("octaves", {}).items()]
        #: (parameter, value, tolerance, categories)
        self.neutral = [(i, r["value"], r.get("within", 0), [self._category(c) for c in r["for"]]) for k, r in t.get("neutral", {}).items() for i in self._match(k)]

    def _read_effects(self) -> None:
        fx = self.raw.get("effects", {})
        self.fx = self.dims(fx["params"]) if fx else np.zeros(self.man.vec_dim, bool)
        self.fx_types = [self._id(k) for k in fx.get("types", [])]

    def _read_macros(self) -> None:
        self.macros = np.zeros((MACROS, self.man.vec_dim), np.float32)
        rules = self.raw.get("macros", [])
        if len(rules) > MACROS:
            raise ValueError(f"at most {MACROS} macros")
        for m, macro in enumerate(rules):
            for pattern, amount in macro["move"].items():
                for i in self._match(pattern):
                    if self.params[i].kind in ("continuous", "integer"):
                        self.macros[m, self.params[i].vec_offset] = amount
        self.weight = np.full(self.man.vec_dim, 2.0, np.float32)
        for p in self.params:
            if p.kind in ("enum", "switch"):
                self.weight[p.vec_offset : p.vec_offset + p.vec_width] = 9
        for pattern, w in self.raw.get("weights", {}).items():
            self.weight[self.dims(pattern)] = w
        for i, *_ in self.steps + self.neutral:
            self.weight[self.params[i].vec_offset] = max(28, self.weight[self.params[i].vec_offset])
        used = sum(p.vec_width for p in self.params)
        self.weight[used:] = 0  # padding
        self.weight /= self.weight[:used].mean()

    def _read_inaudible(self) -> None:
        """[(conditions, parameters)]: when all hold, nobody hears the parameters."""
        self.inaudible = []
        for rule in self.raw.get("inaudible", []):
            when = rule["when"] if isinstance(rule["when"], list) else [rule["when"]]
            for first in self._match(when[0]["id"]):
                m = re.fullmatch(when[0]["id"], self.ids[first])
                conds = [(first, when[0]["equals"])] + [(self._id(m.expand(w["id"])), w["equals"]) for w in when[1:]]
                self.inaudible.append((conds, [i for i in self._match(m.expand(rule["reset"])) if i not in {c for c, _ in conds}]))

    def _read_loudness(self) -> None:
        """For each place, the place of the level that decides how much it's heard, or -1."""
        self.level_of = np.full(self.man.vec_dim, -1)
        for rule in self.raw.get("loudness", []):
            for i in self._match(rule["level"]):
                m = re.fullmatch(rule["level"], self.ids[i])
                mask = self.dims(m.expand(rule["of"]))
                mask[self.params[i].vec_offset] = False
                self.level_of[mask] = self.params[i].vec_offset

    # --- What the rules do -------------------------------------------------------------------

    def in_tune(self, c: int, p: np.ndarray) -> bool:
        """The parameters say it plays the note that's pressed, but for a hundredth of their range."""
        slack = 0.01 * (self.hi - self.lo)
        return all(abs((p[i] - mid + step / 2) % step - step / 2) < 1e-3 for i, mid, step, cs in self.steps if c in cs) and all(
            abs(p[i] - v) <= tol + slack[i] for i, v, tol, cs in self.neutral if c in cs
        )

    def tune(self, c: int, P: np.ndarray) -> np.ndarray:
        """Put a sound in tune. The plugin does the same with what the network says."""
        P = P.copy()
        for i, mid, step, cs in self.steps:
            if c in cs:
                v = mid + np.rint((P[..., i] - mid) / step) * step
                P[..., i] = np.where(v > self.hi[i], v - step, np.where(v < self.lo[i], v + step, v))
        for i, v, tol, cs in self.neutral:
            if c in cs:
                P[..., i] = np.clip(P[..., i], v - tol, v + tol)
        return P

    def reset_inaudible(self, P: np.ndarray) -> np.ndarray:
        """What can't be heard goes to its default, so that the network needn't learn noise."""
        out = P.copy()
        for conds, idx in self.inaudible:
            rows = np.all([P[:, i] == v for i, v in conds], 0)
            out[np.ix_(rows, idx)] = self.default[idx]
        return out

    def rust(self) -> str:
        """The constants the plugin needs, to paste into igfx_map.rs."""
        rows = "".join(
            f"    OctaveParam {{ index: {i}, center: {float(mid)}, step: {float(step)}, categories: &[{', '.join(str(c) for c in cs)}] }}, // {self.ids[i]}\n"
            for i, mid, step, cs in self.steps
        )
        still = "".join(
            f"    NeutralParam {{ index: {i}, value: {float(v)}, within: {float(tol)}, categories: &[{', '.join(str(c) for c in cs)}] }}, // {self.ids[i]}\n"
            for i, v, tol, cs in self.neutral
        )
        return (
            f"pub const IGFX_PARAM_COUNT: usize = {len(self.params)};\n"
            f"pub const IGFX_SCHEMA_HASH: u64 = {self.man.schema_hash_hex};\n"
            f"pub const IGFX_SCOPES: [&str; {len(self.man.scopes)}] = [{', '.join(chr(34) + s + chr(34) for s in self.man.scopes)}];\n"
            f"pub const IGFX_SLOTS: usize = {self.size['slots']};\n"
            f"pub const IGFX_RACKS: usize = {self.size['racks'] if self.fx.any() else 1};\n"
            f"pub const OCTAVE_PARAMS: &[OctaveParam] = &[\n{rows}];\n"
            f"pub const NEUTRAL_PARAMS: &[NeutralParam] = &[\n{still}];\n"
        )
