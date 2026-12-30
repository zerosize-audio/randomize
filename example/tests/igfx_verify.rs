//! What has to hold for the shipped randomizer. See `zerosize_randomize::checks`.

use std::path::Path;

use my_plugin::igfx::{MODEL_BYTES, load_model};
use my_plugin::igfx_map::{
    IGFX_PARAM_COUNT, IGFX_SCOPES, apply_igfx_params_scoped, extract_igfx_params,
};
use my_plugin::synth::{Patch, Synth};
use zerosize_randomize::checks;

const PARITY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/.igfx-factory/parity_vectors.json"
);

/// What half of the kicks have to reach, in dBFS over 200 ms: about 2 dB under the bank's middle.
const KICK_LOUD: f32 = -24.0;

/// The randomized parameters of the default patch.
fn default_values() -> Vec<f32> {
    extract_igfx_params(&Patch::default())
}

/// `seconds` of a held note on the real engine, mono at 48 kHz.
fn play(values: &[f32], note: u8, seconds: f32) -> Vec<f32> {
    let mut patch = Patch::default();
    apply_igfx_params_scoped(&mut patch, values, 0);
    let mut synth = Synth::new(48_000.0);
    synth.load(&patch);
    synth.note_on(note, 110);
    let n = (seconds * 48_000.0) as usize;
    let (mut l, mut r) = (vec![0.0; n], vec![0.0; n]);
    synth.render(&mut l, &mut r);
    l.iter().zip(&r).map(|(l, r)| 0.5 * (l + r)).collect()
}

#[test]
fn the_model_fits_the_plugin() {
    checks::fits_the_plugin(&load_model(), MODEL_BYTES, IGFX_PARAM_COUNT);
}

#[test]
fn a_scope_changes_nothing_outside_it() {
    checks::scopes_are_separate(&load_model(), &default_values(), IGFX_SCOPES.len());
}

#[test]
fn amount_zero_changes_nothing() {
    checks::amount_zero_changes_nothing(&load_model(), &default_values());
}

#[test]
fn every_category_makes_sound() {
    checks::every_category_makes_sound(&load_model(), play);
}

#[test]
fn nothing_sounds_on_under_a_held_kick() {
    checks::nothing_sounds_on_under_a_kick(&load_model(), play);
}

#[test]
fn kicks_hit_hard() {
    checks::kicks_hit_hard(&load_model(), KICK_LOUD, play);
}

#[test]
fn a_bass_is_still_a_bass_from_the_middle_of_the_keyboard() {
    checks::basses_are_deep_on_c4(&load_model(), play);
}

#[test]
fn pitched_sounds_play_the_note_that_was_pressed() {
    checks::pitched_sounds_are_in_tune(&load_model(), &default_values());
}

#[test]
fn rust_and_python_agree() {
    checks::agrees_with_the_training(&load_model(), Path::new(PARITY));
}
