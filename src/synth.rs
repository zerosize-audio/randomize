// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::IgfxCategory;

/// What the randomizer has to know about one synth besides its model file. `randomizer install`
/// prints the values.
#[derive(Debug, Clone, Copy)]
pub struct IgfxSynth {
    /// The hash of the parameter list. A model for another list isn't loaded.
    pub schema_hash: u64,
    /// How many sounds the model knows of each category.
    pub slots: usize,
    /// How many sets of effects the model knows of each category.
    pub racks: usize,
    /// The transpositions.
    pub octaves: &'static [OctaveParam],
    /// What has to stay near a value.
    pub neutral: &'static [NeutralParam],
    /// The synth's own limits, applied last to every generated sound: for example no send to the
    /// reverb from a bass. [`no_limits`] if it has none.
    pub limits: fn(IgfxCategory, &mut [f32]),
}

/// For a synth without limits of its own.
pub fn no_limits(_: IgfxCategory, _: &mut [f32]) {}

/// A transposition. In its categories it moves in whole steps from `center`. The network can miss by a
/// semitone, which is little to it but not to the ear.
#[derive(Debug, Clone, Copy)]
pub struct OctaveParam {
    /// Its place in the parameter list.
    pub index: usize,
    pub center: f32,
    pub step: f32,
    /// By [`IgfxCategory::index`].
    pub categories: &'static [usize],
}

/// A pitch envelope or the like, which stays near `value` in its categories.
#[derive(Debug, Clone, Copy)]
pub struct NeutralParam {
    /// Its place in the parameter list.
    pub index: usize,
    pub value: f32,
    pub within: f32,
    /// By [`IgfxCategory::index`].
    pub categories: &'static [usize],
}
