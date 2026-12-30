// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

//! What has to hold for a synth's trained model. Each function panics with the reason if it doesn't, so
//! call them from tests, each from one of its own.
//!
//! `play` renders the values on the synth's real engine: a held note, mono at 48 kHz, for some seconds.

use std::path::Path;
use std::time::Instant;

use serde::Deserialize;

use crate::{IgfxCategory, IgfxModel, IgfxRng, NUM_CATEGORIES};

const RATE: usize = 48_000;

/// The file is small enough to ship, and has the synth's `params` and all categories.
pub fn fits_the_plugin(model: &IgfxModel, file: &[u8], params: usize) {
    assert!(file.len() <= 4 << 20, "{} bytes", file.len());
    assert_eq!(model.params.len(), params);
    assert_eq!(model.num_categories, NUM_CATEGORIES);
}

/// Each of the `scopes`, ALL included, leaves the other parameters at `current`.
pub fn scopes_are_separate(model: &IgfxModel, current: &[f32], scopes: usize) {
    let mut rng = IgfxRng::new(1);
    for scope in 1..scopes as u8 {
        let new = model.generate_blended(IgfxCategory::Weird, 1.0, scope, current, &mut rng);
        for ((desc, old), new) in model.params.iter().zip(current).zip(&new) {
            assert!(desc.scope_id == scope || old == new, "scope {scope}");
        }
    }
}

/// **AMOUNT** at 0% leaves everything at `current`.
pub fn amount_zero_changes_nothing(model: &IgfxModel, current: &[f32]) {
    let new = model.generate_blended(IgfxCategory::Bass, 0.0, 0, current, &mut IgfxRng::new(2));
    for (a, b) in current.iter().zip(&new) {
        assert!((a - b).abs() < 1e-3, "{a} became {b}");
    }
}

/// At least 4 of 6 sounds of every type can be heard.
pub fn every_category_makes_sound(model: &IgfxModel, play: impl Fn(&[f32], u8, f32) -> Vec<f32>) {
    let mut rng = IgfxRng::new(3);
    for category in IgfxCategory::ALL {
        let heard = (0..6)
            .filter(|_| {
                let audio = play(&model.generate(category, &mut rng), 60, 1.0);
                assert!(audio.iter().all(|s| s.is_finite()), "{category:?}");
                audio.iter().fold(0.0_f32, |m, s| m.max(s.abs())) > 0.005
            })
            .count();
        assert!(heard >= 4, "{category:?}: {heard} of 6 can be heard");
    }
}

/// What's left above 150 Hz half a second to a second into a held note, in dB against the hit.
fn layer_under_hit(audio: &[f32]) -> f32 {
    // Four one-pole high-passes take a low boom out: a kick may have one.
    let keep = (-std::f32::consts::TAU * 150.0 / RATE as f32).exp();
    let mut poles = [0.0_f32; 4];
    let (mut hit, mut under) = (0.0_f32, vec![]);
    for (n, block) in audio
        .as_chunks::<{ RATE / 100 }>()
        .0
        .iter()
        .take(105)
        .enumerate()
    {
        let (mut all, mut high) = (0.0, 0.0);
        for &x in block {
            let y = poles.iter_mut().fold(x, |x, low| {
                *low = x + (*low - x) * keep;
                x - *low
            });
            all += x * x;
            high += y * y;
        }
        hit = hit.max(all);
        if n >= 45 {
            under.push(high);
        }
    }
    let under = under.iter().sum::<f32>() / under.len() as f32;
    10.0 * (under / hit.max(1e-12) + 1e-12).log10()
}

/// At most 3 of 64 held kicks have a layer under them.
pub fn nothing_sounds_on_under_a_kick(
    model: &IgfxModel,
    play: impl Fn(&[f32], u8, f32) -> Vec<f32>,
) {
    let mut rng = IgfxRng::new(4);
    let layers: Vec<f32> = (0..64)
        .map(|_| {
            layer_under_hit(&play(
                &model.generate(IgfxCategory::Kick, &mut rng),
                60,
                1.05,
            ))
        })
        .collect();
    let heard = layers.iter().filter(|&&db| db > -40.0).count();
    assert!(heard <= 3, "{heard} of 64 kicks ring on: {layers:.0?}");
}

/// Where each cycle under about `cut` Hz starts, and its frequency.
fn cycles(audio: &[f32], cut: f32) -> Vec<(usize, f32)> {
    let keep = (-std::f32::consts::TAU * cut / RATE as f32).exp();
    let (mut poles, mut before, mut last, mut found) = ([0.0_f32; 4], 0.0, None, vec![]);
    for (n, &x) in audio.iter().enumerate() {
        let now = poles.iter_mut().fold(x, |x, low| {
            *low = x + (*low - x) * keep;
            *low
        });
        if before < 0.0
            && now >= 0.0
            && let Some(m) = last.replace(n)
        {
            found.push((m, RATE as f32 / (n - m) as f32));
        }
        before = now;
    }
    found
}

/// dBFS over the first 200 ms, and the octaves the pitch falls from the start to 80-250 ms.
fn punch(audio: &[f32]) -> (f32, f32) {
    let top = audio.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    let on = audio.iter().position(|x| x.abs() > 0.1 * top).unwrap_or(0);
    let hit = &audio[on..(on + RATE / 4).min(audio.len())];
    let first = &hit[..(RATE / 5).min(hit.len())];
    let loud = 10.0 * (first.iter().map(|x| x * x).sum::<f32>() / first.len() as f32).log10();
    // The start may be fast. For the body, overtones have to go, or they count as cycles.
    let start = cycles(hit, 500.0)
        .iter()
        .filter(|(n, _)| *n < RATE * 3 / 100)
        .map(|c| c.1)
        .fold(0.0, f32::max);
    let mut end: Vec<f32> = cycles(hit, 90.0)
        .iter()
        .filter(|(n, _)| *n > RATE * 8 / 100)
        .map(|c| c.1)
        .collect();
    end.sort_by(f32::total_cmp);
    let end = end.get(end.len() / 2).copied().unwrap_or(f32::INFINITY);
    (loud, (start / end).log2())
}

/// Half of the kicks are over `loud` dBFS in their first 200 ms, about 2 dB under the middle of the bank,
/// and the pitch of 48 of 64 falls by an octave or more.
pub fn kicks_hit_hard(model: &IgfxModel, loud: f32, play: impl Fn(&[f32], u8, f32) -> Vec<f32>) {
    let mut rng = IgfxRng::new(7);
    let mut hits: Vec<_> = (0..64)
        .map(|_| {
            punch(&play(
                &model.generate(IgfxCategory::Kick, &mut rng),
                48,
                0.3,
            ))
        })
        .collect();
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    let sweeping = hits.iter().filter(|h| h.1 > 1.0).count();
    assert!(
        hits[32].0 > loud,
        "half are quieter than {:.1} dB",
        hits[32].0
    );
    assert!(
        sweeping >= 48,
        "only {sweeping} of 64 fall by an octave or more"
    );
}

/// On a low key anything is a bass, so this plays C4. A bass sounds at least an octave under it.
pub fn basses_are_deep_on_c4(model: &IgfxModel, play: impl Fn(&[f32], u8, f32) -> Vec<f32>) {
    let mut rng = IgfxRng::new(9);
    let deep = (0..64)
        .filter(|_| {
            let audio = play(&model.generate(IgfxCategory::Bass, &mut rng), 60, 0.5);
            let mut hz: Vec<f32> = cycles(&audio, 300.0).iter().map(|c| c.1).collect();
            hz.sort_by(f32::total_cmp);
            hz.get(hz.len() / 2).is_some_and(|&hz| hz < 180.0)
        })
        .count();
    assert!(deep >= 48, "only {deep} of 64 basses are deep on C4");
}

/// Transpositions are whole steps, at half the amount from `current` too.
pub fn pitched_sounds_are_in_tune(model: &IgfxModel, current: &[f32]) {
    let mut rng = IgfxRng::new(5);
    for category in IgfxCategory::ALL {
        for amount in [1.0, 0.5] {
            for _ in 0..512 {
                let values = model.generate_blended(category, amount, 0, current, &mut rng);
                for p in model.synth.octaves {
                    if p.categories.contains(&category.index()) {
                        let off = (values[p.index] - p.center) % p.step;
                        assert!(off.abs() < 1e-3, "{category:?} at {amount}: {off} off");
                    }
                }
            }
        }
    }
}

#[derive(Deserialize)]
struct Parity {
    schema_hash: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    cat_id: usize,
    z0: Vec<f32>,
    x1: Vec<f32>,
    decoded: Vec<f32>,
}

/// The network says the same here as in training. `vectors` is the training's `parity_vectors.json`. It
/// isn't in a synth's repository, so without it this only prints that it was skipped.
pub fn agrees_with_the_training(model: &IgfxModel, vectors: &Path) {
    let Ok(raw) = std::fs::read_to_string(vectors) else {
        eprintln!("skipped: no {}", vectors.display());
        return;
    };
    let parity: Parity = serde_json::from_str(&raw).expect("the training wrote the vectors");
    assert_eq!(parity.schema_hash, format!("0x{:016X}", model.schema_hash));
    let mut scratch = model.make_scratch();
    for case in &parity.cases {
        let Some(category) = IgfxCategory::from_index(case.cat_id) else {
            continue; // the one that the list leaves out
        };
        let x1 = model.sample_latent_from_noise(&case.z0, category, &mut scratch);
        for (a, b) in x1.iter().zip(&case.x1) {
            assert!(
                (a - b).abs() <= 1e-3,
                "{category:?}: {a} here, {b} in training"
            );
        }
        // From the same x1, or a value halfway between two steps could round either way.
        for (i, (a, b)) in (model.decode_latent(&case.x1).iter().zip(&case.decoded)).enumerate() {
            assert!(
                (a - b).abs() <= 1e-3,
                "{category:?}, parameter {i}: {a} here, {b}"
            );
        }
    }
}

/// A sound takes less than 2 ms in a release build. Give this test a file of its own: the tests of one
/// file run at the same time, and the ones that render audio would slow it down.
pub fn is_fast(model: &IgfxModel) {
    let mut scratch = model.make_scratch();
    let mut rng = IgfxRng::new(77);

    // The fastest of several rounds: the others can only be slower because of something else.
    let fastest = (0..10)
        .map(|_| {
            let start = Instant::now();
            for category in IgfxCategory::ALL {
                let _ = model.generate_with_scratch(category, 1.0, &mut rng, &mut scratch);
            }
            start.elapsed().as_secs_f64() * 1000.0 / IgfxCategory::ALL.len() as f64
        })
        .fold(f64::INFINITY, f64::min);
    eprintln!("{fastest:.3} ms per sound");
    if cfg!(not(debug_assertions)) {
        assert!(
            fastest < 2.0,
            "{fastest:.3} ms per sound, the limit is 2 ms"
        );
    }
}
