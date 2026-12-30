//! The randomizer of this synth: the shared code with this synth's parameter list and model.

pub use zerosize_randomize::*;

use crate::igfx_map::{IGFX_RACKS, IGFX_SCHEMA_HASH, IGFX_SLOTS, NEUTRAL_PARAMS, OCTAVE_PARAMS};

/// The trained model, as `randomizer install` wrote it.
pub const MODEL_BYTES: &[u8] = include_bytes!("../assets/igfx.igfx");

pub const SYNTH: IgfxSynth = IgfxSynth {
    schema_hash: IGFX_SCHEMA_HASH,
    slots: IGFX_SLOTS,
    racks: IGFX_RACKS,
    octaves: OCTAVE_PARAMS,
    neutral: NEUTRAL_PARAMS,
    limits: no_limits,
};

/// # Panics
/// If the model isn't of this parameter list, which the tests rule out.
#[must_use]
pub fn load_model() -> IgfxModel {
    IgfxModel::from_bytes(MODEL_BYTES, SYNTH).expect("the model is of this parameter list")
}
