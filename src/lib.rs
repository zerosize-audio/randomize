// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The preset randomizer of the Zerosize Audio synths. A small network in the plugin makes a new sound
//! of the chosen type, offline and in under 2 ms.
//!
//! Nothing in here is about one synth. A synth brings its parameter list, its trained model and an
//! [`IgfxSynth`], and gets back values for its parameters:
//!
//! ```no_run
//! use zerosize_randomize::{IgfxCategory, IgfxModel, IgfxRng, IgfxSynth, no_limits};
//!
//! # const FILE: &[u8] = &[];
//! let synth = IgfxSynth {
//!     schema_hash: 0x75A9_68F0_27C8_7CF1,
//!     slots: 128,
//!     racks: 8,
//!     octaves: &[],
//!     neutral: &[],
//!     limits: no_limits,
//! };
//! let model = IgfxModel::from_bytes(FILE, synth).expect("the model fits the plugin");
//! let values = model.generate(IgfxCategory::Kick, &mut IgfxRng::from_clock());
//! ```
//!
//! Call it on the UI thread, never in the audio callback: it allocates.
//!
//! Features: `ui` for the controls ([`ui`]), and `dev` for the program that plays sounds for the
//! training ([`harness`]) and the tests of a trained model ([`checks`]).

mod category;
#[cfg(feature = "dev")]
pub mod checks;
mod deck;
#[cfg(feature = "dev")]
pub mod harness;
mod model;
mod rng;
mod synth;
#[cfg(feature = "ui")]
pub mod ui;
#[cfg(feature = "ui")]
mod value_entry;

pub use category::{IgfxCategory, NUM_CATEGORIES};
pub use deck::IgfxDeck;
pub use model::{
    IGFX_MAGIC, IGFX_VERSION, IgfxError, IgfxModel, IgfxScratch, ParamDesc, ParamKind, crc32_ieee,
    f16_to_f32, fnv1a_32, fnv1a_64,
};
pub use rng::IgfxRng;
pub use synth::{IgfxSynth, NeutralParam, OctaveParam, no_limits};
