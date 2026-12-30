// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;
use std::sync::OnceLock;

use crate::{IgfxCategory, IgfxDeck, IgfxRng, IgfxSynth};

/// Magic bytes at offset 0 of every `.igfx` file.
pub const IGFX_MAGIC: [u8; 4] = *b"IGFX";
/// Supported binary format version.
pub const IGFX_VERSION: u16 = 1;
/// Parameter value encoding kind stored in `.igfx` descriptor table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ParamKind {
    Continuous = 0,
    Integer = 1,
    Switch = 2,
    Enum = 3,
}

impl ParamKind {
    fn from_u8(v: u8) -> Result<Self, IgfxError> {
        match v {
            0 => Ok(Self::Continuous),
            1 => Ok(Self::Integer),
            2 => Ok(Self::Switch),
            3 => Ok(Self::Enum),
            _ => Err(IgfxError::InvalidFormat("unknown param kind")),
        }
    }
}

/// Active parameter descriptor embedded in `.igfx`.
#[derive(Debug, Clone, Copy)]
pub struct ParamDesc {
    pub param_index: u16,
    pub kind: ParamKind,
    pub scope_id: u8,
    pub vec_offset: u16,
    pub vec_width: u16,
    pub min_val: f32,
    pub max_val: f32,
    pub default_val: f32,
    pub name_hash: u32,
}

/// Load or verification errors for `.igfx` models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IgfxError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u16),
    ChecksumMismatch { expected: u32, actual: u32 },
    SchemaMismatch { expected: u64, actual: u64 },
    InvalidFormat(&'static str),
}

impl fmt::Display for IgfxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => write!(f, "igfx buffer truncated"),
            Self::BadMagic => write!(f, "invalid IGFX magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported IGFX version {v}"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "IGFX CRC32 mismatch: expected 0x{expected:08X}, got 0x{actual:08X}"
                )
            }
            Self::SchemaMismatch { expected, actual } => {
                write!(
                    f,
                    "IGFX schema hash mismatch: expected 0x{expected:016X}, got 0x{actual:016X}"
                )
            }
            Self::InvalidFormat(msg) => write!(f, "invalid IGFX model: {msg}"),
        }
    }
}

impl std::error::Error for IgfxError {}

/// Layout of the generator's input vector `z0`, fixed at training time (`randomizer/train.py`).
///
/// `z0[..64]` is the `±1` key of an archetype slot, `z0[64..80]` the `±1` key of an FX rack,
/// `z0[80..92]` twelve `N(0, 1)` macros. Every other entry is zero.
mod noise {
    pub const SLOT_KEY: usize = 64;
    pub const RACK_KEY: usize = 16;
    pub const MACROS: usize = 12;
    pub const SLOT_TAG: u64 = 1;
    pub const RACK_TAG: u64 = 2;
    pub const USED: usize = SLOT_KEY + RACK_KEY + MACROS;
}

/// Fills `out` with the `±1` key of entry `index` in the key family `tag`.
fn write_sign_key(tag: u64, index: usize, out: &mut [f32]) {
    let bits = IgfxRng::new((tag << 32) | index as u64).next_u64();
    for (k, v) in out.iter_mut().enumerate() {
        *v = if (bits >> k) & 1 == 1 { 1.0 } else { -1.0 };
    }
}

#[derive(Debug, Clone)]
struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    fn matvec_add(&self, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        // Rows in groups of 8, so that the additions of one don't wait for each other.
        let (tiles, rest) = out.as_chunks_mut::<8>();
        let done = tiles.len() * 8;
        for (i, tile) in tiles.iter_mut().enumerate() {
            *tile = self.dot_rows(i * 8, x, bias);
        }
        for (i, out) in rest.iter_mut().enumerate() {
            [*out] = self.dot_rows(done + i, x, bias);
        }
    }

    /// `N` rows from `first` times `x`. How many rows there are makes no difference to the result.
    #[inline]
    fn dot_rows<const N: usize>(&self, first: usize, x: &[f32], bias: Option<&[f32]>) -> [f32; N] {
        let (x4, x_rest) = x.as_chunks::<4>();
        let rows: [&[f32]; N] = std::array::from_fn(|i| self.row(first + i));
        let rows4 = rows.map(|row| &row.as_chunks::<4>().0[..x4.len()]);

        let mut sums = [[0.0_f32; 4]; N];
        if let Some(bias) = bias {
            for (sum, &b) in sums.iter_mut().zip(&bias[first..first + N]) {
                sum[0] = b;
            }
        }
        for (c, x4) in x4.iter().enumerate() {
            for (sum, row) in sums.iter_mut().zip(&rows4) {
                let w = &row[c];
                for lane in 0..4 {
                    sum[lane] += w[lane] * x4[lane];
                }
            }
        }
        std::array::from_fn(|i| {
            let [s0, s1, s2, s3] = sums[i];
            let tail = &rows[i][x.len() - x_rest.len()..];
            tail.iter()
                .zip(x_rest)
                .fold((s0 + s1) + (s2 + s3), |acc, (w, x)| acc + w * x)
        })
    }

    #[inline]
    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

#[derive(Debug, Clone)]
struct FlowBlock {
    film_w: Matrix,
    film_b: Vec<f32>,
    w1: Matrix,
    b1: Vec<f32>,
    w2: Matrix,
    b2: Vec<f32>,
}

/// Reusable scratch buffers to keep inference fast and lean.
#[derive(Debug, Clone)]
pub struct IgfxScratch {
    x: Vec<f32>,
    h: Vec<f32>,
    h_norm: Vec<f32>,
    h_mod: Vec<f32>,
    ff: Vec<f32>,
    delta: Vec<f32>,
}

/// A loaded model: a conditional rectified flow network that makes presets.
#[derive(Debug, Clone)]
pub struct IgfxModel {
    /// The synth it makes presets for.
    pub synth: IgfxSynth,
    pub model_name: String,
    pub schema_hash: u64,
    pub flags: u16,
    pub num_categories: usize,
    pub vec_dim: usize,
    pub hidden_dim: usize,
    pub ff_dim: usize,
    pub num_layers: usize,
    pub time_dim: usize,
    pub flow_steps: usize,
    pub params: Vec<ParamDesc>,
    cat_emb: Matrix,
    time_w1: Matrix,
    time_b1: Vec<f32>,
    time_w2: Matrix,
    time_b2: Vec<f32>,
    in_w: Matrix,
    in_b: Vec<f32>,
    blocks: Vec<FlowBlock>,
    out_w: Matrix,
    out_b: Vec<f32>,
    /// By category: what [`IgfxModel::modulation`] gives at each time the sampler visits.
    modulations: Vec<OnceLock<Vec<Vec<f32>>>>,
}

impl IgfxModel {
    /// Loads an `.igfx` file and checks that it's whole and made for `synth`'s parameter list.
    ///
    /// # Errors
    /// If the file is damaged, of another version or for another parameter list.
    #[allow(clippy::similar_names)]
    #[allow(clippy::too_many_lines)]
    pub fn from_bytes(bytes: &[u8], synth: IgfxSynth) -> Result<Self, IgfxError> {
        if bytes.len() < 68 {
            return Err(IgfxError::TooShort);
        }
        if bytes[0..4] != IGFX_MAGIC {
            return Err(IgfxError::BadMagic);
        }

        let payload_len = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes(bytes[payload_len..].try_into().unwrap());
        let actual_crc = crc32_ieee(&bytes[..payload_len]);
        if expected_crc != actual_crc {
            return Err(IgfxError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut cur = Cursor::new(&bytes[..payload_len]);
        let _magic = cur.read_bytes(4)?;
        let version = cur.read_u16()?;
        if version != IGFX_VERSION {
            return Err(IgfxError::UnsupportedVersion(version));
        }
        let flags = cur.read_u16()?;
        let schema_hash = cur.read_u64()?;
        let num_categories = cur.read_u16()? as usize;
        let num_params = cur.read_u16()? as usize;
        let vec_dim = cur.read_u16()? as usize;
        let hidden_dim = cur.read_u16()? as usize;
        let ff_dim = cur.read_u16()? as usize;
        let num_layers = cur.read_u16()? as usize;
        let time_dim = cur.read_u16()? as usize;
        let flow_steps = cur.read_u16()? as usize;
        let weight_dtype = cur.read_u8()?;
        let name_len = (cur.read_u8()? as usize).min(30);
        let name_raw = cur.read_bytes(30)?;
        let model_name = std::str::from_utf8(&name_raw[..name_len])
            .map_err(|_| IgfxError::InvalidFormat("non-UTF8 model name"))?
            .to_owned();

        if num_categories == 0
            || vec_dim == 0
            || hidden_dim == 0
            || ff_dim == 0
            || time_dim < 2
            || !time_dim.is_multiple_of(2)
            || flow_steps == 0
        {
            return Err(IgfxError::InvalidFormat("invalid network dimensions"));
        }

        let mut params = Vec::with_capacity(num_params);
        for _ in 0..num_params {
            let param_index = cur.read_u16()?;
            let kind = ParamKind::from_u8(cur.read_u8()?)?;
            let scope_id = cur.read_u8()?;
            let vec_offset = cur.read_u16()?;
            let vec_width = cur.read_u16()?;
            let min_val = cur.read_f32()?;
            let max_val = cur.read_f32()?;
            let default_val = cur.read_f32()?;
            let name_hash = cur.read_u32()?;
            if (vec_offset as usize) + (vec_width as usize) > vec_dim || vec_width == 0 {
                return Err(IgfxError::InvalidFormat(
                    "param descriptor out of vec_dim bounds",
                ));
            }
            params.push(ParamDesc {
                param_index,
                kind,
                scope_id,
                vec_offset,
                vec_width,
                min_val,
                max_val,
                default_val,
                name_hash,
            });
        }

        let cat_emb = cur.read_matrix(num_categories, hidden_dim, weight_dtype)?;
        let time_w1 = cur.read_matrix(hidden_dim, time_dim, weight_dtype)?;
        let time_b1 = cur.read_f32_vec(hidden_dim)?;
        let time_w2 = cur.read_matrix(hidden_dim, hidden_dim, weight_dtype)?;
        let time_b2 = cur.read_f32_vec(hidden_dim)?;
        let in_w = cur.read_matrix(hidden_dim, vec_dim, weight_dtype)?;
        let in_b = cur.read_f32_vec(hidden_dim)?;

        let mut blocks = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let film_w = cur.read_matrix(2 * hidden_dim, hidden_dim, weight_dtype)?;
            let film_b = cur.read_f32_vec(2 * hidden_dim)?;
            let w1 = cur.read_matrix(ff_dim, hidden_dim, weight_dtype)?;
            let b1 = cur.read_f32_vec(ff_dim)?;
            let w2 = cur.read_matrix(hidden_dim, ff_dim, weight_dtype)?;
            let b2 = cur.read_f32_vec(hidden_dim)?;
            blocks.push(FlowBlock {
                film_w,
                film_b,
                w1,
                b1,
                w2,
                b2,
            });
        }

        let out_w = cur.read_matrix(vec_dim, hidden_dim, weight_dtype)?;
        let out_b = cur.read_f32_vec(vec_dim)?;

        if cur.remaining() != 0 {
            return Err(IgfxError::InvalidFormat(
                "unexpected trailing payload bytes",
            ));
        }

        let model = Self {
            synth,
            model_name,
            schema_hash,
            flags,
            num_categories,
            vec_dim,
            hidden_dim,
            ff_dim,
            num_layers,
            time_dim,
            flow_steps,
            params,
            cat_emb,
            time_w1,
            time_b1,
            time_w2,
            time_b2,
            in_w,
            in_b,
            blocks,
            out_w,
            out_b,
            modulations: vec![OnceLock::new(); num_categories],
        };
        model.verify_schema(synth.schema_hash)?;
        let octaves = synth.octaves.iter().map(|p| p.index);
        let neutral = synth.neutral.iter().map(|p| p.index);
        if octaves.chain(neutral).any(|i| i >= model.params.len()) {
            return Err(IgfxError::InvalidFormat("tuning of a missing parameter"));
        }
        if synth.slots == 0 || synth.racks == 0 || vec_dim < noise::USED {
            return Err(IgfxError::InvalidFormat("no room for slots and racks"));
        }
        Ok(model)
    }

    fn verify_schema(&self, expected_hash: u64) -> Result<(), IgfxError> {
        if self.schema_hash == expected_hash {
            Ok(())
        } else {
            Err(IgfxError::SchemaMismatch {
                expected: expected_hash,
                actual: self.schema_hash,
            })
        }
    }

    /// A deck of this model's sounds.
    #[must_use]
    pub fn new_deck(&self, rng: &mut IgfxRng) -> IgfxDeck {
        IgfxDeck::new(self.synth.slots, rng)
    }

    /// Allocates reusable scratch memory for fast repeated generation.
    #[must_use]
    pub fn make_scratch(&self) -> IgfxScratch {
        IgfxScratch {
            x: vec![0.0; self.vec_dim],
            h: vec![0.0; self.hidden_dim],
            h_norm: vec![0.0; self.hidden_dim],
            h_mod: vec![0.0; self.hidden_dim],
            ff: vec![0.0; self.ff_dim],
            delta: vec![0.0; self.hidden_dim],
        }
    }

    /// The scales and shifts of every block, one block after the other, for `category_id` at time
    /// `t`. They don't depend on the noise.
    fn modulation(&self, category_id: usize, t: f32) -> Vec<f32> {
        // 1. Sinusoidal time embedding
        let half = self.time_dim / 2;
        let denom = (half.saturating_sub(1).max(1)) as f32;
        let mut tau = vec![0.0; self.time_dim];
        for k in 0..half {
            let freq = (-(10_000.0_f32.ln()) * (k as f32) / denom).exp();
            let angle = t * 1_000.0 * freq;
            tau[k] = angle.sin();
            tau[half + k] = angle.cos();
        }

        // 2. Time MLP + Category embedding -> cond
        let mut e_time_h = vec![0.0; self.hidden_dim];
        self.time_w1
            .matvec_add(&tau, Some(&self.time_b1), &mut e_time_h);
        for v in &mut e_time_h {
            *v = silu(*v);
        }
        let mut cond = vec![0.0; self.hidden_dim];
        self.time_w2
            .matvec_add(&e_time_h, Some(&self.time_b2), &mut cond);
        for (cond_v, &cat_v) in cond.iter_mut().zip(self.cat_emb.row(category_id)) {
            *cond_v = silu(*cond_v + cat_v);
        }

        let mut film = vec![0.0; self.blocks.len() * 2 * self.hidden_dim];
        for (block, out) in self
            .blocks
            .iter()
            .zip(film.chunks_exact_mut(2 * self.hidden_dim))
        {
            block.film_w.matvec_add(&cond, Some(&block.film_b), out);
        }
        film
    }

    /// Evaluates the velocity network at `x_t` into `out_v`, for the category and time of
    /// `modulation`.
    fn forward_velocity(
        &self,
        x_t: &[f32],
        modulation: &[f32],
        scratch: &mut IgfxScratch,
        out_v: &mut [f32],
    ) {
        let h_dim = self.hidden_dim;

        // 3. Input projection
        self.in_w.matvec_add(x_t, Some(&self.in_b), &mut scratch.h);

        // 4. AdaLN / FiLM Residual Blocks
        for (block, film) in self.blocks.iter().zip(modulation.chunks_exact(2 * h_dim)) {
            rms_norm(&scratch.h, &mut scratch.h_norm);
            for i in 0..h_dim {
                let gamma = film[i];
                let beta = film[h_dim + i];
                scratch.h_mod[i] = scratch.h_norm[i] * (1.0 + gamma) + beta;
            }
            block
                .w1
                .matvec_add(&scratch.h_mod, Some(&block.b1), &mut scratch.ff);
            for v in &mut scratch.ff {
                *v = silu(*v);
            }
            block
                .w2
                .matvec_add(&scratch.ff, Some(&block.b2), &mut scratch.delta);
            for i in 0..h_dim {
                scratch.h[i] += scratch.delta[i];
            }
        }

        // 5. Output projection
        rms_norm(&scratch.h, &mut scratch.h_norm);
        self.out_w
            .matvec_add(&scratch.h_norm, Some(&self.out_b), out_v);
    }

    /// Runs the ODE sampler from initial noise `z0` (`len == vec_dim`) to final latent vector `x1`.
    pub fn sample_latent_from_noise(
        &self,
        z0: &[f32],
        category: IgfxCategory,
        scratch: &mut IgfxScratch,
    ) -> Vec<f32> {
        debug_assert_eq!(z0.len(), self.vec_dim);
        scratch.x.copy_from_slice(z0);
        let steps = self.flow_steps;
        let dt = 1.0 / (steps as f32);
        let use_midpoint = (self.flags & 1) != 0;
        let evals = if use_midpoint { 2 } else { 1 };
        let cat_idx = category.index().min(self.num_categories - 1);
        let modulations = self.modulations[cat_idx].get_or_init(|| {
            (0..steps)
                .flat_map(|s| {
                    let t = (s as f32) * dt;
                    [t, t + 0.5 * dt].into_iter().take(evals)
                })
                .map(|t| self.modulation(cat_idx, t))
                .collect()
        });

        let mut x_cur = vec![0.0_f32; self.vec_dim];
        let mut v_buf = vec![0.0_f32; self.vec_dim];
        let mut x_mid = vec![0.0_f32; self.vec_dim];
        x_cur.copy_from_slice(z0);

        for step in modulations.chunks_exact(evals) {
            self.forward_velocity(&x_cur, &step[0], scratch, &mut v_buf);
            if use_midpoint {
                for i in 0..self.vec_dim {
                    x_mid[i] = x_cur[i] + 0.5 * dt * v_buf[i];
                }
                self.forward_velocity(&x_mid, &step[1], scratch, &mut v_buf);
            }
            for i in 0..self.vec_dim {
                x_cur[i] += dt * v_buf[i];
            }
        }
        scratch.x.copy_from_slice(&x_cur);
        x_cur
    }

    /// Generates a fresh decoded parameter vector (one `f32` per active parameter in `self.params`).
    #[must_use]
    pub fn generate(&self, category: IgfxCategory, rng: &mut IgfxRng) -> Vec<f32> {
        let mut scratch = self.make_scratch();
        self.generate_with_scratch(category, 1.0, rng, &mut scratch)
    }

    /// Draws the generator input for archetype `slot` with a random FX rack and random macros.
    fn draw_noise(&self, slot: usize, macro_amount: f32, rng: &mut IgfxRng) -> Vec<f32> {
        // Three draws in ten keep the archetype's own effects; the rest swap in another rack.
        let racks = self.synth.racks;
        let rack = if racks < 2 || rng.unit_open() < 0.3 {
            0
        } else {
            1 + rng.below(racks - 1)
        };
        let mut z0 = vec![0.0_f32; self.vec_dim];
        let (slot_key, rest) = z0.split_at_mut(noise::SLOT_KEY);
        let (rack_key, rest) = rest.split_at_mut(noise::RACK_KEY);
        write_sign_key(noise::SLOT_TAG, slot, slot_key);
        write_sign_key(noise::RACK_TAG, rack, rack_key);
        for pair in rest[..noise::MACROS].as_chunks_mut::<2>().0 {
            let (a, b) = rng.normal_pair();
            pair[0] = a * macro_amount;
            pair[1] = b * macro_amount;
        }
        z0
    }

    /// Generates a fresh decoded parameter vector using caller-owned `IgfxScratch`. `temperature`
    /// (`0.0..=1.0`) scales the macro variation around the chosen archetype.
    pub fn generate_with_scratch(
        &self,
        category: IgfxCategory,
        temperature: f32,
        rng: &mut IgfxRng,
        scratch: &mut IgfxScratch,
    ) -> Vec<f32> {
        let z0 = self.draw_noise(
            rng.below(self.synth.slots),
            temperature.clamp(0.0, 1.0),
            rng,
        );
        let x1 = self.sample_latent_from_noise(&z0, category, scratch);
        self.decode_in_tune(&x1, category)
    }

    /// Generates a patch blended with `current` according to `amount` (`0.0..=1.0`) and `scope_id`
    /// (`0` = ALL scopes, `1..=N` = restrict edits to matching `ParamDesc::scope_id`).
    #[must_use]
    pub fn generate_blended(
        &self,
        category: IgfxCategory,
        amount: f32,
        scope_id: u8,
        current: &[f32],
        rng: &mut IgfxRng,
    ) -> Vec<f32> {
        let mut scratch = self.make_scratch();
        let target = self.generate_with_scratch(category, 1.0, rng, &mut scratch);
        self.blend_target(amount, scope_id, current, &target, rng)
    }

    /// Generates a patch whose archetype comes from the per-category anti-repeat `deck`, with a
    /// random FX rack and random macros.
    #[must_use]
    pub fn generate_blended_stratified(
        &self,
        category: IgfxCategory,
        amount: f32,
        scope_id: u8,
        current: &[f32],
        deck: &mut IgfxDeck,
        rng: &mut IgfxRng,
    ) -> Vec<f32> {
        let slot = deck.next_slot(category, rng);
        let z0 = self.draw_noise(slot, 1.0, rng);
        let mut scratch = self.make_scratch();
        let x1 = self.sample_latent_from_noise(&z0, category, &mut scratch);
        let target = self.decode_in_tune(&x1, category);
        self.blend_target(amount, scope_id, current, &target, rng)
    }

    fn blend_target(
        &self,
        amount: f32,
        scope_id: u8,
        current: &[f32],
        target: &[f32],
        rng: &mut IgfxRng,
    ) -> Vec<f32> {
        let amt = amount.clamp(0.0, 1.0);
        let mut out = Vec::with_capacity(self.params.len());

        for (i, desc) in self.params.iter().enumerate() {
            let cur = current.get(i).copied().unwrap_or(desc.default_val);
            if scope_id != 0 && desc.scope_id != scope_id {
                out.push(cur);
                continue;
            }
            let tgt = target[i];
            let blended = match desc.kind {
                // Halfway between two octaves is out of tune, so it's one or the other.
                _ if self.synth.octaves.iter().any(|p| p.index == i) => {
                    if amt >= 0.999 || rng.unit_open() < amt {
                        tgt
                    } else {
                        cur
                    }
                }
                ParamKind::Continuous => {
                    (cur + amt * (tgt - cur)).clamp(desc.min_val, desc.max_val)
                }
                ParamKind::Integer => (cur + amt * (tgt - cur))
                    .round()
                    .clamp(desc.min_val, desc.max_val),
                ParamKind::Switch | ParamKind::Enum => {
                    if amt >= 0.999 || rng.unit_open() < amt {
                        tgt
                    } else {
                        cur
                    }
                }
            };
            out.push(blended);
        }
        out
    }

    /// Decodes `x1` with transpositions at whole octaves and pitch envelopes at rest, as in every pitched
    /// sound the model has learned, and within the synth's own limits.
    #[must_use]
    pub fn decode_in_tune(&self, x1: &[f32], category: IgfxCategory) -> Vec<f32> {
        let mut values = self.decode_latent(x1);
        for p in self.synth.octaves {
            if p.categories.contains(&category.index()) {
                let desc = &self.params[p.index];
                let mut v = p.center + ((values[p.index] - p.center) / p.step).round() * p.step;
                if v > desc.max_val {
                    v -= p.step;
                } else if v < desc.min_val {
                    v += p.step;
                }
                values[p.index] = v;
            }
        }
        for p in self.synth.neutral {
            if p.categories.contains(&category.index()) {
                let v = &mut values[p.index];
                *v = v.clamp(p.value - p.within, p.value + p.within);
            }
        }
        (self.synth.limits)(category, &mut values);
        values
    }

    /// Decodes a raw flow vector `x1` into typed numeric parameter values.
    #[must_use]
    pub fn decode_latent(&self, x1: &[f32]) -> Vec<f32> {
        let mut values = Vec::with_capacity(self.params.len());
        for desc in &self.params {
            let off = desc.vec_offset as usize;
            let w = desc.vec_width as usize;
            let val = match desc.kind {
                ParamKind::Continuous => {
                    let u = f32::midpoint(x1[off], 1.0).clamp(0.0, 1.0);
                    (desc.min_val + u * (desc.max_val - desc.min_val))
                        .clamp(desc.min_val, desc.max_val)
                }
                ParamKind::Integer => {
                    let u = f32::midpoint(x1[off], 1.0).clamp(0.0, 1.0);
                    (desc.min_val + u * (desc.max_val - desc.min_val))
                        .round()
                        .clamp(desc.min_val, desc.max_val)
                }
                ParamKind::Switch => {
                    if x1[off] >= 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                ParamKind::Enum => {
                    let mut best_k = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    for k in 0..w {
                        let v = x1[off + k];
                        if v > best_v {
                            best_v = v;
                            best_k = k;
                        }
                    }
                    (desc.min_val + best_k as f32).clamp(desc.min_val, desc.max_val)
                }
            };
            values.push(val);
        }
        values
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn rms_norm(x: &[f32], out: &mut [f32]) {
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / (sum_sq / (x.len() as f32) + 1e-5).sqrt();
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v * inv_rms;
    }
}

/// FNV-1a 64-bit hash helper matching `MODEL_FORMAT_SPEC.md`.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// FNV-1a 32-bit hash helper for parameter IDs.
#[must_use]
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// IEEE 802.3 CRC32 (matches Python `zlib.crc32`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Decodes IEEE-754 binary16 (`f16`) bit pattern to `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f32_exp | (mant << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], IgfxError> {
        if self.remaining() < n {
            return Err(IgfxError::TooShort);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, IgfxError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, IgfxError> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, IgfxError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, IgfxError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32, IgfxError> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_f32_vec(&mut self, len: usize) -> Result<Vec<f32>, IgfxError> {
        let raw = self.read_bytes(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    fn read_matrix(&mut self, rows: usize, cols: usize, dtype: u8) -> Result<Matrix, IgfxError> {
        let mut data = Vec::with_capacity(rows * cols);
        match dtype {
            0 => {
                let raw = self.read_bytes(rows * cols * 4)?;
                for chunk in raw.as_chunks::<4>().0 {
                    data.push(f32::from_le_bytes(*chunk));
                }
            }
            1 => {
                let raw = self.read_bytes(rows * cols * 2)?;
                for chunk in raw.as_chunks::<2>().0 {
                    data.push(f16_to_f32(u16::from_le_bytes(*chunk)));
                }
            }
            2 => {
                for _ in 0..rows {
                    let scale = self.read_f32()?;
                    let qbytes = self.read_bytes(cols)?;
                    for &qb in qbytes {
                        data.push((qb as i8 as f32) * scale);
                    }
                }
            }
            _ => return Err(IgfxError::InvalidFormat("unsupported weight_dtype")),
        }
        Ok(Matrix { rows, cols, data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NUM_CATEGORIES, NeutralParam, OctaveParam, no_limits};

    const HASH: u64 = 0x1234;
    const COUNT: u16 = 100;

    fn synth() -> IgfxSynth {
        IgfxSynth {
            schema_hash: HASH,
            slots: 16,
            racks: 4,
            octaves: &[OctaveParam {
                index: 1,
                center: 0.0,
                step: 12.0,
                categories: &[1],
            }],
            neutral: &[NeutralParam {
                index: 2,
                value: 0.0,
                within: 1.0,
                categories: &[1],
            }],
            limits: no_limits,
        }
    }

    /// A small model with random weights: integers from -24 to 24, in two scopes.
    fn file() -> Vec<u8> {
        let mut out = IGFX_MAGIC.to_vec();
        let (hidden, ff, time) = (8_u16, 12, 6);
        out.extend(IGFX_VERSION.to_le_bytes());
        out.extend(1_u16.to_le_bytes()); // midpoint steps
        out.extend(HASH.to_le_bytes());
        for n in [NUM_CATEGORIES as u16, COUNT, COUNT, hidden, ff, 1, time, 4] {
            out.extend(n.to_le_bytes());
        }
        out.extend([0, 4]); // f32 weights, and the length of the name
        let mut name = [0; 30];
        name[..4].copy_from_slice(b"tiny");
        out.extend(name);
        for i in 0..COUNT {
            out.extend(i.to_le_bytes());
            out.extend([ParamKind::Integer as u8, 1 + (i % 2) as u8]);
            out.extend(i.to_le_bytes());
            out.extend(1_u16.to_le_bytes());
            for v in [-24.0_f32, 24.0, 0.0] {
                out.extend(v.to_le_bytes());
            }
            out.extend(fnv1a_32(&i.to_le_bytes()).to_le_bytes());
        }
        let (n, h, f, t) = (
            usize::from(COUNT),
            usize::from(hidden),
            usize::from(ff),
            usize::from(time),
        );
        let weights = NUM_CATEGORIES * h
            + (h * t + h)
            + (h * h + h)
            + (h * n + h)
            + (2 * h * h + 2 * h)
            + (f * h + f)
            + (h * f + h)
            + (n * h + n);
        let mut rng = IgfxRng::new(3);
        for _ in 0..weights {
            out.extend((0.3 * rng.normal_pair().0).to_le_bytes());
        }
        out.extend(crc32_ieee(&out).to_le_bytes());
        out
    }

    fn model() -> IgfxModel {
        IgfxModel::from_bytes(&file(), synth()).expect("the file is whole")
    }

    #[test]
    fn a_damaged_or_foreign_model_is_refused() {
        let mut damaged = file();
        damaged[200] ^= 1;
        assert!(matches!(
            IgfxModel::from_bytes(&damaged, synth()),
            Err(IgfxError::ChecksumMismatch { .. })
        ));
        let other = IgfxSynth {
            schema_hash: HASH + 1,
            ..synth()
        };
        assert!(matches!(
            IgfxModel::from_bytes(&file(), other),
            Err(IgfxError::SchemaMismatch { .. })
        ));
    }

    #[test]
    fn a_used_model_generates_what_a_fresh_one_does() {
        let used = model();
        for category in IgfxCategory::ALL {
            let _ = used.generate(category, &mut IgfxRng::new(1));
        }
        for category in IgfxCategory::ALL {
            assert_eq!(
                used.generate(category, &mut IgfxRng::new(2)),
                model().generate(category, &mut IgfxRng::new(2)),
                "{category:?}"
            );
        }
    }

    #[test]
    fn transpositions_are_whole_octaves_at_any_amount() {
        let (model, mut rng) = (model(), IgfxRng::new(4));
        let current = vec![0.0; usize::from(COUNT)];
        for amount in [0.3, 1.0] {
            for _ in 0..200 {
                let bass =
                    model.generate_blended(IgfxCategory::Bass, amount, 0, &current, &mut rng);
                assert_eq!(bass[1] % 12.0, 0.0);
                assert!(bass[2].abs() <= 1.0);
            }
        }
    }

    #[test]
    fn a_scope_changes_nothing_outside_it() {
        let (model, mut rng) = (model(), IgfxRng::new(5));
        let current = vec![7.0; usize::from(COUNT)];
        let new = model.generate_blended(IgfxCategory::Weird, 1.0, 2, &current, &mut rng);
        assert_ne!(new, current);
        for (desc, new) in model.params.iter().zip(new) {
            assert!(desc.scope_id == 2 || new == 7.0);
        }
    }

    #[test]
    fn the_limits_of_the_synth_come_last() {
        let limited = IgfxSynth {
            limits: |category, values| {
                if category == IgfxCategory::Bass {
                    values[1] = 5.0;
                }
            },
            ..synth()
        };
        let model = IgfxModel::from_bytes(&file(), limited).unwrap();
        let bass = model.generate(IgfxCategory::Bass, &mut IgfxRng::new(6));
        assert_eq!(bass[1], 5.0);
    }

    #[test]
    fn half_floats_decode() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
    }

    #[test]
    fn the_checksum_is_the_one_of_zlib() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn slot_keys_are_distinct() {
        let keys: std::collections::HashSet<_> = (0..128)
            .map(|slot| {
                let mut key = [0.0_f32; noise::SLOT_KEY];
                write_sign_key(noise::SLOT_TAG, slot, &mut key);
                key.map(|v| v > 0.0)
            })
            .collect();
        assert_eq!(keys.len(), 128);
    }
}
