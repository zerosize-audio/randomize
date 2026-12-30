//! Plays patches for the randomizer's training. See `zerosize_randomize::harness`.

use my_plugin::igfx_map::{apply_igfx_params_scoped, manifest_json};
use my_plugin::synth::{Patch, Synth};
use zerosize_randomize::harness::{Player, Preset, run};

struct Engine(Synth);

impl Player for Engine {
    fn new(sample_rate: u32) -> Self {
        Self(Synth::new(sample_rate as f32))
    }
    fn load(&mut self, values: &[f32]) {
        let mut patch = Patch::default();
        apply_igfx_params_scoped(&mut patch, values, 0);
        self.0.load(&patch);
    }
    fn note_on(&mut self, note: u8, velocity: u8) {
        self.0.note_on(note, velocity);
    }
    fn note_off(&mut self, note: u8) {
        self.0.note_off(note);
    }
    fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.0.render(left, right);
    }
}

fn presets() -> Vec<Preset> {
    let set = |name: &str, category: &str, edits: &[(&str, f32)]| {
        let values = my_plugin::igfx_map::PARAMS.iter().map(|p| {
            edits
                .iter()
                .find(|e| e.0 == p.id)
                .map_or(p.default, |e| e.1)
        });
        Preset {
            name: name.into(),
            category: category.into(),
            values: values.collect(),
        }
    };
    vec![
        set("Saw", "synth", &[]),
        set(
            "Boom",
            "kick",
            &[
                ("osc1.wave", 0.0),
                ("pitch_env.amount", 36.0),
                ("amp.sustain", 0.0),
            ],
        ),
    ]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::<Engine>(&manifest_json(), presets)
}
