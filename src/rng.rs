//! Deterministic pseudo-random number generation (SplitMix64).

/// SplitMix64 generator: tiny, fast, fully deterministic across platforms.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform integer in `lo..=hi_inclusive`. Panics if the range is empty.
    pub fn range(&mut self, lo: u64, hi_inclusive: u64) -> u64 {
        assert!(
            lo <= hi_inclusive,
            "empty RNG range {}..={}",
            lo,
            hi_inclusive
        );
        let span = hi_inclusive - lo + 1;
        lo + self.next_u64() % span
    }
}

/// Derive a stable sub-seed from a base seed, a label, and a counter.
pub fn mix_seed(base: u64, label: &str, counter: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in label.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    let mut x = base ^ h.rotate_left(17) ^ counter.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
