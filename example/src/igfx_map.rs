//! The one place that knows the synth's randomized parameters: their list, how to read them from
//! a patch and how to write them back. The manifest for training is generated from it, so the
//! network and the plugin can't disagree about the order.

use zerosize_randomize::{NeutralParam, OctaveParam};

use crate::synth::Patch;

pub struct Param {
    pub id: &'static str,
    pub kind: &'static str,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    /// Index into [`IGFX_SCOPES`].
    pub scope: u8,
}

const fn p(
    id: &'static str,
    kind: &'static str,
    min: f32,
    max: f32,
    default: f32,
    scope: u8,
) -> Param {
    Param {
        id,
        kind,
        min,
        max,
        default,
        scope,
    }
}

/// The order is part of the model: change anything here and it has to be trained again.
#[rustfmt::skip]
pub const PARAMS: &[Param] = &[
    p("osc1.wave", "enum", 0.0, 3.0, 1.0, 1), p("osc1.semitones", "integer", -24.0, 24.0, 0.0, 1),
    p("osc2.wave", "enum", 0.0, 3.0, 1.0, 1), p("osc2.semitones", "integer", -24.0, 24.0, 0.0, 1),
    p("osc2.level", "continuous", 0.0, 1.0, 0.0, 1), p("osc2.detune", "continuous", -50.0, 50.0, 6.0, 1),
    p("osc2.fm", "continuous", 0.0, 1.0, 0.0, 1), p("noise.level", "continuous", 0.0, 1.0, 0.0, 1),
    p("pitch_env.amount", "continuous", -48.0, 48.0, 0.0, 1), p("pitch_env.decay", "continuous", 0.0, 1.0, 0.3, 1),
    p("filter.type", "enum", 0.0, 2.0, 0.0, 2), p("filter.cutoff", "continuous", 0.0, 1.0, 0.8, 2),
    p("filter.resonance", "continuous", 0.0, 1.0, 0.1, 2), p("filter.env", "continuous", -1.0, 1.0, 0.0, 2),
    p("filter.decay", "continuous", 0.0, 1.0, 0.4, 2),
    p("amp.attack", "continuous", 0.0, 1.0, 0.0, 3), p("amp.decay", "continuous", 0.0, 1.0, 0.5, 3),
    p("amp.sustain", "continuous", 0.0, 1.0, 0.8, 3), p("amp.release", "continuous", 0.0, 1.0, 0.3, 3),
    p("lfo.rate", "continuous", 0.0, 1.0, 0.4, 3), p("lfo.pitch", "continuous", 0.0, 1.0, 0.0, 3),
    p("lfo.filter", "continuous", 0.0, 1.0, 0.0, 3),
    p("delay.on", "switch", 0.0, 1.0, 0.0, 4), p("delay.time", "continuous", 0.0, 1.0, 0.4, 4),
    p("delay.feedback", "continuous", 0.0, 1.0, 0.3, 4), p("delay.mix", "continuous", 0.0, 1.0, 0.3, 4),
];

/// The randomized parameters of `patch`, in list order.
#[must_use]
pub fn extract_igfx_params(patch: &Patch) -> Vec<f32> {
    patch.values.to_vec()
}

/// Writes them back, only those of `scope` unless it's 0.
pub fn apply_igfx_params_scoped(patch: &mut Patch, values: &[f32], scope: u8) {
    for ((slot, &v), p) in patch.values.iter_mut().zip(values).zip(PARAMS) {
        if scope == 0 || p.scope == scope {
            *slot = v;
        }
    }
}

/// `igfx/param_manifest.json`.
#[must_use]
pub fn manifest_json() -> String {
    let params: Vec<_> = PARAMS
        .iter()
        .map(|p| {
            serde_json::json!({"id": p.id, "name": p.id, "kind": p.kind, "min": p.min, "max": p.max,
                "default": p.default, "scope": IGFX_SCOPES[p.scope as usize], "randomize": true})
        })
        .chain([
            serde_json::json!({"id": "master.volume", "name": "Volume", "kind": "continuous",
            "min": 0, "max": 1, "default": 0.7, "scope": "ALL", "randomize": false}),
        ])
        .collect();
    serde_json::to_string_pretty(
        &serde_json::json!({"synth": "example", "plugin_crate": "my_plugin",
        "polyphony": 8, "sample_rate": 48_000, "scopes": IGFX_SCOPES, "params": params}),
    )
    .expect("plain data")
}

// ---- Printed by `randomizer install` ---------------------------------------------------------
//GENERATED
pub const IGFX_PARAM_COUNT: usize = 26;
pub const IGFX_SCHEMA_HASH: u64 = 0x62BE2274B8002BB4;
pub const IGFX_SCOPES: [&str; 5] = ["ALL", "OSC", "FILTER", "MOD", "FX"];
pub const IGFX_SLOTS: usize = 16;
pub const IGFX_RACKS: usize = 4;
pub const OCTAVE_PARAMS: &[OctaveParam] = &[
    OctaveParam {
        index: 1,
        center: 0.0,
        step: 12.0,
        categories: &[0, 1, 2, 3, 4, 6, 7],
    }, // osc1.semitones
    OctaveParam {
        index: 3,
        center: 0.0,
        step: 12.0,
        categories: &[0, 1, 2, 3, 4],
    }, // osc2.semitones
];
pub const NEUTRAL_PARAMS: &[NeutralParam] = &[
    NeutralParam {
        index: 8,
        value: 0.0,
        within: 0.0,
        categories: &[0, 1, 2, 3, 4, 7],
    }, // pitch_env.amount
    NeutralParam {
        index: 20,
        value: 0.0,
        within: 0.15,
        categories: &[0, 1, 2, 3, 4],
    }, // lfo.pitch
    NeutralParam {
        index: 5,
        value: 0.0,
        within: 12.0,
        categories: &[0, 1, 2, 3, 4],
    }, // osc2.detune
    NeutralParam {
        index: 20,
        value: 0.0,
        within: 0.0,
        categories: &[6],
    }, // lfo.pitch
    NeutralParam {
        index: 21,
        value: 0.0,
        within: 0.0,
        categories: &[6],
    }, // lfo.filter
    NeutralParam {
        index: 22,
        value: 0.0,
        within: 0.0,
        categories: &[6],
    }, // delay.on
];
