//! The synth itself.

use crate::igfx_map::PARAMS;

#[derive(Clone)]
pub struct Patch {
    pub values: [f32; PARAMS.len()],
}

impl Default for Patch {
    fn default() -> Self {
        Self {
            values: std::array::from_fn(|i| PARAMS[i].default),
        }
    }
}

#[derive(Clone, Default)]
struct Voice {
    note: u8,
    level: f32,
    held: bool,
    age: f32,
    amp: f32,
    released_at: f32,
    phase: [f32; 2],
    svf: [f32; 2],
    on: bool,
}

pub struct Synth {
    rate: f32,
    patch: Patch,
    voices: Vec<Voice>,
    delay: Vec<f32>,
    write: usize,
    noise: u32,
    clock: f32,
}

fn wave(kind: f32, x: f32) -> f32 {
    match kind as u8 {
        0 => (x * std::f32::consts::TAU).sin(),
        1 => 2.0 * x - 1.0,
        2 => {
            if x < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
        _ => 4.0 * (x - 0.5).abs() - 1.0,
    }
}

/// 1 ms to 4 s.
fn seconds(x: f32) -> f32 {
    0.001 * 4000.0_f32.powf(x)
}

impl Synth {
    #[must_use]
    pub fn new(rate: f32) -> Self {
        Self {
            rate,
            patch: Patch::default(),
            voices: vec![Voice::default(); 8],
            delay: vec![0.0; rate as usize],
            write: 0,
            noise: 1,
            clock: 0.0,
        }
    }

    /// Sets the patch and forgets everything that was playing.
    pub fn load(&mut self, patch: &Patch) {
        *self = Self::new(self.rate);
        self.patch = patch.clone();
    }

    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if let Some(v) = self.voices.iter_mut().find(|v| !v.on) {
            *v = Voice {
                note,
                level: f32::from(velocity) / 127.0,
                held: true,
                on: true,
                ..Voice::default()
            };
        }
    }

    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut().filter(|v| v.note == note && v.held) {
            v.held = false;
            v.released_at = v.amp;
            v.age = 0.0;
        }
    }

    pub fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
        let [
            w1,
            s1,
            w2,
            s2,
            l2,
            det,
            fm,
            noise,
            pe,
            pd,
            ft,
            cut,
            res,
            fe,
            fd,
            a,
            d,
            s,
            r,
            lr,
            lp,
            lf,
            don,
            dt,
            dfb,
            dmix,
        ] = self.patch.values;
        let step = 1.0 / self.rate;
        let hz = |semis: f32| 440.0 * ((semis - 69.0) / 12.0).exp2();
        for (l, r_) in left.iter_mut().zip(right) {
            self.clock += step;
            let lfo = (self.clock * 0.1 * 200.0_f32.powf(lr) * std::f32::consts::TAU).sin();
            let mut mix = 0.0;
            for v in self.voices.iter_mut().filter(|v| v.on) {
                v.age += step;
                if v.held {
                    let (at, de) = (seconds(a), seconds(d));
                    v.amp = if v.age < at {
                        v.age / at
                    } else {
                        s + (1.0 - s) * (-(v.age - at) / de * 3.0).exp()
                    };
                } else {
                    v.amp = v.released_at * (-v.age / seconds(r) * 3.0).exp();
                    v.on = v.amp > 1e-5;
                }
                let bend = pe * (-v.age / seconds(pd) * 3.0).exp() * f32::from(v.held)
                    + lp * lp * 6.0 * lfo;
                let key = f32::from(v.note) + bend;
                v.phase[1] = (v.phase[1] + hz(key + s2 + det / 100.0) * step).fract();
                let o2 = wave(w2, v.phase[1]);
                v.phase[0] =
                    (v.phase[0] + hz(key + s1) * step * (1.0 + 4.0 * fm * fm * o2)).rem_euclid(1.0);
                self.noise ^= self.noise << 13;
                self.noise ^= self.noise >> 17;
                self.noise ^= self.noise << 5;
                let x = wave(w1, v.phase[0]) * (1.0 - noise)
                    + l2 * o2
                    + noise * (self.noise as f32 / 2.0_f32.powi(31) - 1.0);
                let c = (cut
                    + fe * (-v.age / seconds(fd) * 3.0).exp() * f32::from(v.held)
                    + 0.3 * lf * lfo)
                    .clamp(0.0, 1.0);
                let g = (std::f32::consts::PI
                    * (30.0 * 500.0_f32.powf(c)).min(self.rate * 0.45)
                    * step)
                    .tan();
                let k = 2.0 - 1.9 * res;
                let v1 = (v.svf[0] + g * (x - v.svf[1])) / (1.0 + g * (g + k));
                let v2 = v.svf[1] + g * v1;
                v.svf = [2.0 * v1 - v.svf[0], 2.0 * v2 - v.svf[1]];
                mix += v.amp
                    * v.level
                    * match ft as u8 {
                        0 => v2,
                        1 => v1 * k,
                        _ => x - k * v1 - v2,
                    };
            }
            let back = (0.02 + 0.6 * dt) * self.rate;
            let n = self.delay.len();
            let wet = self.delay[(self.write + n - back as usize) % n];
            self.delay[self.write] = mix + 0.85 * dfb * wet;
            self.write = (self.write + 1) % n;
            *l = (0.35 * mix).tanh();
            *r_ = *l;
            if don > 0.5 {
                *l = (0.35 * (mix + dmix * wet)).tanh();
                *r_ = (0.35 * (mix + 0.7 * dmix * wet)).tanh();
            }
        }
    }
}
