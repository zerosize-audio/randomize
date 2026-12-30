// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Plays patches on the real engine for the training. A synth implements [`Player`] in
//! `examples/igfx_harness.rs` and calls [`run`].
//!
//! It reads one JSON command a line, and answers with one JSON line and then raw little-endian `f32`
//! stereo. Logs go to stderr.
//!
//! `--manifest FILE`, `--sample-rate HZ`, `--threads N`; `--write-manifest FILE` and
//! `--write-presets FILE` write the parameter list and the synth's own presets, and end.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufWriter, Write};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// What the harness needs of a synth. Use the engine that the plugin ships, never a simplified one: the
/// network learns what it plays.
pub trait Player: Send {
    /// Boots an engine. Called once a thread.
    fn new(sample_rate: u32) -> Self;
    /// Silences everything, reverbs and delays included, sets `values` (the randomized parameters
    /// in list order) over the default patch, and lets the engine settle for some 50 ms. The same
    /// values must give the same audio, whatever was played before.
    fn load(&mut self, values: &[f32]);
    fn note_on(&mut self, note: u8, velocity: u8);
    fn note_off(&mut self, note: u8);
    fn render(&mut self, left: &mut [f32], right: &mut [f32]);
}

/// A preset for the search to start from.
#[derive(Serialize)]
pub struct Preset {
    pub name: String,
    /// One of the randomizer's categories, or empty.
    pub category: String,
    pub values: Vec<f32>,
}

#[derive(Deserialize)]
struct Manifest {
    synth: String,
    polyphony: usize,
    params: Vec<Param>,
}

#[derive(Deserialize)]
struct Param {
    #[serde(default = "yes")]
    randomize: bool,
}

const fn yes() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum Command {
    RenderBatch {
        probes: Vec<String>,
        patches: Vec<Request>,
    },
    Quit,
}

#[derive(Deserialize)]
struct Request {
    id: usize,
    values: Vec<f32>,
}

#[derive(Serialize)]
struct Header {
    ok: bool,
    sample_rate: u32,
    channels: usize,
    probe_frames: BTreeMap<String, usize>,
    results: Vec<Rendered>,
}

#[derive(Serialize)]
struct Rendered {
    id: usize,
    byte_len: usize,
}

/// (notes, velocity, milliseconds held, milliseconds after). Training depends on these.
fn probe(name: &str) -> (&'static [u8], u8, usize, usize) {
    match name {
        "bass_note" => (&[36], 108, 600, 400),
        "mid_hold" => (&[60], 100, 1100, 600),
        "perc_hit" => (&[48], 120, 60, 740),
        "chord" => (&[57, 60, 64, 67], 92, 1100, 600),
        other => panic!("unknown probe {other}"),
    }
}

fn frames(ms: usize, sample_rate: u32) -> usize {
    ms * sample_rate as usize / 1000
}

fn play<P: Player>(synth: &mut P, name: &str, sample_rate: u32, out: &mut Vec<f32>) {
    let (notes, velocity, held, after) = probe(name);
    for &n in notes {
        synth.note_on(n, velocity);
    }
    render(synth, frames(held, sample_rate), out);
    for &n in notes {
        synth.note_off(n);
    }
    render(synth, frames(after, sample_rate), out);
}

fn render<P: Player>(synth: &mut P, frames: usize, out: &mut Vec<f32>) {
    let (mut l, mut r) = (vec![0.0; frames], vec![0.0; frames]);
    for (l, r) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
        synth.render(l, r);
    }
    out.extend(l.iter().zip(&r).flat_map(|(&l, &r)| [l, r]));
}

/// The harness's `main`: `manifest` is the synth's parameter list, and `presets` its own presets, if any.
pub fn run<P: Player>(
    manifest: &str,
    presets: impl FnOnce() -> Vec<Preset>,
) -> Result<(), Box<dyn std::error::Error>> {
    let own: Manifest = serde_json::from_str(manifest)?;
    let args: Vec<String> = std::env::args().collect();
    let option = |name: &str| {
        let at = args.iter().position(|a| a == name)?;
        args.get(at + 1).cloned()
    };
    if let Some(file) = option("--write-manifest") {
        return Ok(std::fs::write(file, manifest)?);
    }
    if let Some(file) = option("--write-presets") {
        return Ok(std::fs::write(file, serde_json::to_string(&presets())?)?);
    }
    let sample_rate: u32 = option("--sample-rate").map_or(Ok(48_000), |s| s.parse())?;
    if let Some(n) = option("--threads") {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n.parse()?)
            .build_global()?;
    }
    let file = option("--manifest").unwrap_or_else(|| "igfx/param_manifest.json".into());
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    let count = |m: &Manifest| m.params.iter().filter(|p| p.randomize).count();
    if count(&manifest) != count(&own) {
        return Err("the manifest is not of this synth's parameter list: write it again".into());
    }
    let count = count(&own);

    let mut out = BufWriter::new(io::stdout().lock());
    let ready = serde_json::json!({"ready": true, "synth": manifest.synth,
        "sample_rate": sample_rate, "polyphony": manifest.polyphony, "num_params": count});
    writeln!(out, "{ready}")?;
    out.flush()?;

    // Engines are kept: booting one can take longer than playing a sound.
    let engines: Vec<_> = (0..rayon::current_num_threads())
        .map(|_| std::sync::Mutex::new(None::<P>))
        .collect();
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let Command::RenderBatch { probes, patches } = serde_json::from_str(&line)? else {
            break;
        };
        let audio: Vec<Vec<f32>> = patches
            .par_iter()
            .map(|patch| {
                assert_eq!(patch.values.len(), count, "a value for every parameter");
                let at = rayon::current_thread_index().unwrap_or(0);
                let mut engine = engines[at].lock().expect("no other thread uses it");
                let engine = engine.get_or_insert_with(|| P::new(sample_rate));
                let mut pcm = Vec::new();
                for name in &probes {
                    // Each probe on its own, so that the last one's tail isn't in it.
                    engine.load(&patch.values);
                    play(engine, name, sample_rate, &mut pcm);
                }
                pcm
            })
            .collect();
        let header = Header {
            ok: true,
            sample_rate,
            channels: 2,
            probe_frames: probes
                .iter()
                .map(|p| {
                    let (_, _, held, after) = probe(p);
                    (
                        p.clone(),
                        frames(held, sample_rate) + frames(after, sample_rate),
                    )
                })
                .collect(),
            results: patches
                .iter()
                .zip(&audio)
                .map(|(p, a)| Rendered {
                    id: p.id,
                    byte_len: a.len() * 4,
                })
                .collect(),
        };
        writeln!(out, "{}", serde_json::to_string(&header)?)?;
        for s in audio.iter().flatten() {
            out.write_all(&s.to_le_bytes())?;
        }
        out.flush()?;
    }
    Ok(())
}
