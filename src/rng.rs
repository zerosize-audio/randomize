// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Deterministic `SplitMix64` PRNG with Box-Muller Gaussian sampling.
#[derive(Debug, Clone)]
pub struct IgfxRng(u64);

impl IgfxRng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[must_use]
    pub fn from_clock() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x5EED_CAFE_BABE_1234, |d| d.as_nanos() as u64);
        Self(nanos ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform index in `0..n`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Uniform float in `(0, 1)`.
    pub fn unit_open(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        ((bits as f32) + 0.5) / ((1u32 << 24) as f32)
    }

    /// Standard normal sample `N(0, 1)` via Box-Muller transform.
    pub fn normal_pair(&mut self) -> (f32, f32) {
        let u1 = self.unit_open().max(1e-7);
        let u2 = self.unit_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }
}
