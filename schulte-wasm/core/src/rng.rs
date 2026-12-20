//! Deterministic PRNG used for shuffling.
//!
//! Deliberately hand-rolled instead of pulling `rand`: the core crate must stay
//! dependency-light, must be reproducible across platforms/versions for tests,
//! and shuffle quality only needs to be "no positional bias", not cryptographic.
//!
//! Algorithm: SplitMix64. Chosen because it is tiny (10 lines), has no warm-up
//! state, passes BigCrush, and is trivially reproducible in a test vector.

/// SplitMix64 state.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a generator from an explicit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Draw the next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform value in `0..bound`.
    ///
    /// Returns `0` when `bound == 0` (callers guard, but never panic).
    ///
    /// Uses Lemire's multiply-shift rejection method rather than `% bound`,
    /// which would introduce modulo bias for non-power-of-two bounds.
    pub fn below(&mut self, bound: u32) -> u32 {
        if bound <= 1 {
            return 0;
        }
        let bound = bound as u64;
        // Number of values in the low range that are equally likely.
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            let product = (r as u128) * (bound as u128);
            let low = product as u64;
            if low >= threshold {
                return (product >> 64) as u32;
            }
        }
    }
}

/// In-place Fisher–Yates shuffle.
///
/// `O(n)`, exactly `n-1` draws, no allocation. Every permutation is equally
/// likely because each `below()` call is unbiased.
pub fn shuffle<T>(slice: &mut [T], rng: &mut SplitMix64) {
    if slice.len() < 2 {
        return;
    }
    // Walk from the end; swap with a random index in `0..=i`.
    for i in (1..slice.len()).rev() {
        let j = rng.below((i as u32) + 1) as usize;
        slice.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_matches_reference_vector() {
        // Reference values from the SplitMix64 paper / reference C
        // implementation, seeded with 0. Guards against accidental algorithm
        // drift that would silently break seed reproducibility for users.
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(rng.next_u64(), 0x06C4_5D18_8009_454F);
    }

    #[test]
    fn below_respects_bound() {
        let mut rng = SplitMix64::new(42);
        for bound in [1u32, 2, 3, 7, 9, 25, 49] {
            for _ in 0..1000 {
                let v = rng.below(bound);
                assert!(v < bound, "below({bound}) returned {v}");
            }
        }
    }

    #[test]
    fn below_zero_does_not_panic() {
        let mut rng = SplitMix64::new(1);
        assert_eq!(rng.below(0), 0);
    }

    #[test]
    fn shuffle_is_deterministic_for_same_seed() {
        let mut a: Vec<u8> = (0..25).collect();
        let mut b: Vec<u8> = (0..25).collect();
        shuffle(&mut a, &mut SplitMix64::new(12345));
        shuffle(&mut b, &mut SplitMix64::new(12345));
        assert_eq!(a, b);
    }

    #[test]
    fn shuffle_preserves_elements() {
        let mut v: Vec<u8> = (0..49).collect();
        shuffle(&mut v, &mut SplitMix64::new(7));
        let mut sorted = v.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..49).collect::<Vec<u8>>());
    }

    #[test]
    fn shuffle_handles_degenerate_sizes() {
        let mut empty: [u8; 0] = [];
        shuffle(&mut empty, &mut SplitMix64::new(1));
        let mut one = [9u8];
        shuffle(&mut one, &mut SplitMix64::new(1));
        assert_eq!(one, [9]);
    }

    /// Rough uniformity check: over many shuffles, each element must land in
    /// each position a plausible number of times. This catches off-by-one
    /// biases (e.g. shuffling with `0..i` instead of `0..=i`) that a pure
    /// "elements preserved" test would miss.
    #[test]
    fn shuffle_has_no_positional_bias() {
        const N: usize = 9;
        const TRIALS: usize = 90_000;
        let expected = TRIALS as f64 / N as f64;
        let mut counts = vec![vec![0usize; N]; N];
        let mut rng = SplitMix64::new(0xDEAD_BEEF);

        for _ in 0..TRIALS {
            let mut v: Vec<u8> = (0..N as u8).collect();
            shuffle(&mut v, &mut rng);
            for (pos, &val) in v.iter().enumerate() {
                counts[val as usize][pos] += 1;
            }
        }

        // Chi-square with df = (N-1)^2 = 64. Critical value at p=0.001 is
        // ~112. A correct shuffle lands well under it; a biased one blows past.
        let mut chi2 = 0.0f64;
        for row in &counts {
            for &c in row {
                let d = c as f64 - expected;
                chi2 += d * d / expected;
            }
        }
        assert!(
            chi2 < 112.0,
            "shuffle looks biased: chi2 = {chi2:.2} (df=64, p<0.001)"
        );
    }
}
