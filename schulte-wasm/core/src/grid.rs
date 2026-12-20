//! The shuffled board.
//!
//! Stored as a flat `Vec<u8>` of *values* (`1..=size²`), indexed row-major.
//! A flat byte vector rather than a `Vec<Vec<_>>` because:
//!   * one allocation instead of `size + 1`,
//!   * no pointer chasing on the tap hot path,
//!   * `size ≤ 10` means every value fits in `u8` (`10² = 100`).
//!
//! Cells are addressed by `u32` index in the public API to keep the FFI layer
//! simple; internally everything is `usize`.

use crate::rng::{shuffle, SplitMix64};

/// Smallest supported grid side length.
pub const MIN_SIZE: u8 = 3;
/// Largest supported grid side length.
///
/// 10×10 = 100 cells, which still fits in `u8` (max 255). Going past 10 would
/// need `u16` values and a wider cell buffer for no training benefit.
pub const MAX_SIZE: u8 = 10;

/// A value printed in a cell, `1..=size²`.
pub type CellValue = u8;

/// How aggressively the board is scrambled.
///
/// This is a property of the *board*, not of the training rule, which is why it
/// lives here instead of in [`crate::rule`]. Both variants always produce a
/// valid permutation of `1..=len`; they differ only in how far a value is
/// allowed to travel from its "natural" position.
///
///   * [`Shuffle::Easy`] — a light scramble. Values stay near their original
///     row-major position, so a 5×5 board still has numbers roughly in order and
///     the eye can follow them. Useful for beginners and for warming up.
///   * [`Shuffle::Normal`] — a full Fisher–Yates shuffle. Every permutation is
///     equally likely, which is the classic Schulte behaviour.
///
/// Why "easy" is implemented as a bounded random walk rather than "fewer swap
/// rounds": a fixed number of random swaps does not actually bound how far a
/// value can drift (one swap can already move a value across the board), so it
/// would not deliver a visibly gentler board. The walk below moves each value
/// at most [`EASY_MAX_DISPLACEMENT`] cells away from where it started, which is
/// a property the player can actually feel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Shuffle {
    /// Gentle: values stay close to their original positions.
    Easy,
    /// Full random permutation.
    #[default]
    Normal,
}

impl Shuffle {
    /// Parse a persisted shuffle id. Unknown ids fall back to [`Shuffle::Normal`].
    pub fn from_id(id: &str) -> Self {
        match id {
            "easy" => Shuffle::Easy,
            _ => Shuffle::Normal,
        }
    }

    /// Stable identifier used by persistence and the FFI layer.
    pub fn id(self) -> &'static str {
        match self {
            Shuffle::Easy => "easy",
            Shuffle::Normal => "normal",
        }
    }
}

/// How far a value may move from its natural position in [`Shuffle::Easy`].
///
/// Scales with the board so a 3×3 board is not scrambled into a different
/// board entirely: `size` cells is one full row for any size, which keeps the
/// gentle mode meaningfully easier at every supported size.
const EASY_MAX_DISPLACEMENT_FACTOR: usize = 1;

/// An immutable shuffled board.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grid {
    size: u8,
    /// Row-major values. Invariant: `cells.len() == (size as usize).pow(2)`
    /// and `cells` is a permutation of `1..=len`.
    cells: Vec<CellValue>,
}

impl Grid {
    /// Generate a shuffled grid of `size × size`.
    ///
    /// Sizes outside [`MIN_SIZE`]..=[`MAX_SIZE`] are clamped rather than
    /// rejected, so a corrupted settings value cannot brick the app.
    pub fn generate(size: u8, rng: &mut SplitMix64) -> Self {
        Self::generate_with(size, Shuffle::Normal, rng)
    }

    /// Generate a grid with an explicit shuffle strength.
    pub fn generate_with(size: u8, mode: Shuffle, rng: &mut SplitMix64) -> Self {
        let size = size.clamp(MIN_SIZE, MAX_SIZE);
        let len = (size as usize) * (size as usize);
        let mut cells: Vec<CellValue> = (1..=len as CellValue).collect();
        match mode {
            Shuffle::Normal => shuffle(&mut cells, rng),
            Shuffle::Easy => easy_shuffle(&mut cells, size, rng),
        }
        Self { size, cells }
    }

    /// Re-scramble the board in place.
    ///
    /// Used by the reshuffle modes: after each correct tap the numbers move, so
    /// the player cannot lock onto positions and has to re-scan every time.
    ///
    /// Always a full Fisher–Yates shuffle, regardless of the [`Shuffle`] the
    /// board was *created* with: "easy" constrains a value to stay near its
    /// natural position, which is meaningless once the board has already moved
    /// away from that position.
    pub fn reshuffle(&mut self, rng: &mut SplitMix64) {
        shuffle(&mut self.cells, rng);
    }

    /// Build a grid from an explicit value order. Test/restore helper.
    ///
    /// Returns `None` if `cells` is not a permutation of `1..=cells.len()`
    /// whose length is a perfect square within the supported range.
    pub fn from_values(cells: Vec<CellValue>) -> Option<Self> {
        let len = cells.len();
        let size = (len as f64).sqrt() as u8;
        if (size as usize) * (size as usize) != len {
            return None;
        }
        if !(MIN_SIZE..=MAX_SIZE).contains(&size) {
            return None;
        }
        let mut seen = vec![false; len + 1];
        for &v in &cells {
            if v == 0 || v as usize > len || seen[v as usize] {
                return None;
            }
            seen[v as usize] = true;
        }
        Some(Self { size, cells })
    }

    /// Side length.
    #[inline]
    pub fn size(&self) -> u8 {
        self.size
    }

    /// Total number of cells.
    #[inline]
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// Always `false` for a valid grid; present to satisfy clippy's `len`
    /// pairing lint.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Value at `cell`, or `None` when out of bounds.
    #[inline]
    pub fn value_at(&self, cell: u32) -> Option<CellValue> {
        self.cells.get(cell as usize).copied()
    }

    /// Position of `value`, or `None` when absent.
    ///
    /// Linear scan: `len ≤ 100`, so this is a handful of cache-resident
    /// comparisons and is faster than building a reverse index.
    #[inline]
    pub fn find_value(&self, value: CellValue) -> Option<u32> {
        if value == 0 {
            return None;
        }
        self.cells
            .iter()
            .position(|&v| v == value)
            .map(|i| i as u32)
    }

    /// Read-only view of the values, row-major.
    #[inline]
    pub fn values(&self) -> &[CellValue] {
        &self.cells
    }
}

/// A gentle scramble: every value ends up at most `size` cells away from its
/// original row-major position.
///
/// Implemented as bounded swaps *per value*, not as a reduced number of random
/// swaps. That distinction matters: one unrestricted swap can already fling a
/// value across the whole board, so "fewer swaps" does not produce a visibly
/// gentler board. Here each value's final displacement is measured against its
/// own origin and clamped to the budget, which is a property the player feels.
///
/// The result is always a permutation because only swaps are performed.
fn easy_shuffle(cells: &mut [CellValue], size: u8, rng: &mut SplitMix64) {
    let len = cells.len();
    if len < 2 {
        return;
    }
    let budget = (size as usize).max(1) * EASY_MAX_DISPLACEMENT_FACTOR;

    // `pos[v]` is the current index of value `v` (values are 1..=len, so slot 0
    // is unused). Keeping this map means a swap is O(1) to record, and the
    // displacement check reads the value's real position rather than guessing.
    let mut pos = vec![0usize; len + 1];
    for (i, &v) in cells.iter().enumerate() {
        pos[v as usize] = i;
    }

    // Visit values in a shuffled order so the gentle scramble has no positional
    // bias (always starting from cell 0 would favour the top-left corner).
    let mut order: Vec<CellValue> = (1..=len as CellValue).collect();
    shuffle(&mut order, rng);

    for v in order {
        let from = pos[v as usize];
        // The value's home is its original index, which is `v - 1` because the
        // pre-shuffle board is exactly `[1, 2, 3, ...]`.
        let home = v as usize - 1;
        // Allowed window: within `budget` of home, and inside the board.
        let lo = home.saturating_sub(budget);
        let hi = (home + budget).min(len - 1);
        if hi <= lo {
            continue;
        }
        // Pick a target inside this value's allowed window.
        //
        // A swap moves *two* values, so the partner has to stay inside its own
        // window as well — otherwise a value can be dragged far from home by
        // somebody else's swap and the displacement guarantee breaks. Retry a
        // bounded number of times, then give up on this value rather than
        // accepting an illegal move.
        let span = (hi - lo + 1) as u32;
        let mut placed = false;
        for _ in 0..8 {
            let target = lo + rng.below(span) as usize;
            if target == from {
                continue;
            }
            let other = cells[target];
            let other_home = other as usize - 1;
            let other_budget_lo = other_home.saturating_sub(budget);
            let other_budget_hi = (other_home + budget).min(len - 1);
            if from < other_budget_lo || from > other_budget_hi {
                // Swapping would push `other` outside its window.
                continue;
            }
            cells.swap(from, target);
            pos[v as usize] = target;
            pos[other as usize] = from;
            placed = true;
            break;
        }
        if !placed {
            continue;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(size: u8) -> Grid {
        Grid::generate(size, &mut SplitMix64::new(99))
    }

    #[test]
    fn generate_produces_a_full_permutation() {
        for size in MIN_SIZE..=MAX_SIZE {
            let g = grid(size);
            assert_eq!(g.size(), size);
            assert_eq!(g.len(), (size as usize).pow(2));

            let mut sorted = g.values().to_vec();
            sorted.sort_unstable();
            let expected: Vec<CellValue> = (1..=g.len() as CellValue).collect();
            assert_eq!(sorted, expected, "size {size} is not a permutation");
        }
    }

    #[test]
    fn generate_clamps_out_of_range_sizes() {
        assert_eq!(grid(0).size(), MIN_SIZE);
        assert_eq!(grid(1).size(), MIN_SIZE);
        assert_eq!(grid(2).size(), MIN_SIZE);
        assert_eq!(grid(200).size(), MAX_SIZE);
    }

    #[test]
    fn generate_is_reproducible_for_a_seed() {
        assert_eq!(grid(5), grid(5));
    }

    #[test]
    fn find_value_round_trips() {
        let g = grid(7);
        for v in 1..=g.len() as CellValue {
            let cell = g.find_value(v).expect("value must exist");
            assert_eq!(g.value_at(cell), Some(v));
        }
    }

    #[test]
    fn find_value_rejects_absent_values() {
        let g = grid(3);
        assert_eq!(g.find_value(0), None);
        assert_eq!(g.find_value(10), None); // 3x3 max is 9
        assert_eq!(g.find_value(u8::MAX), None);
    }

    #[test]
    fn value_at_rejects_out_of_bounds() {
        let g = grid(3);
        assert_eq!(g.value_at(0), Some(g.values()[0]));
        assert_eq!(g.value_at(8), Some(g.values()[8]));
        assert_eq!(g.value_at(9), None);
        assert_eq!(g.value_at(u32::MAX), None);
    }

    #[test]
    fn from_values_accepts_a_valid_permutation() {
        let g = Grid::from_values(vec![1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        assert_eq!(g.size(), 3);
        assert_eq!(g.values(), &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn from_values_rejects_bad_input() {
        // Not a perfect square.
        assert!(Grid::from_values(vec![1, 2, 3]).is_none());
        // Duplicate.
        assert!(Grid::from_values(vec![1, 1, 2, 3, 4, 5, 6, 7, 8]).is_none());
        // Zero.
        assert!(Grid::from_values(vec![0, 2, 3, 4, 5, 6, 7, 8, 9]).is_none());
        // Out of range for 3x3.
        assert!(Grid::from_values(vec![1, 2, 3, 4, 5, 6, 7, 8, 10]).is_none());
        // Too small side: 2x2 is below MIN_SIZE.
        assert!(Grid::from_values(vec![1, 2, 3, 4]).is_none());
        // Too large side: 11x11 = 121 is above MAX_SIZE. 81 values is a legal
        // 9x9 board now that MAX_SIZE is 10, so the boundary moved up.
        assert!(Grid::from_values((1..=121).collect()).is_none());
        // 100 values is a legal 10x10 board, which is the current ceiling.
        assert!(Grid::from_values((1..=100).collect()).is_some());
    }

    #[test]
    fn easy_shuffle_is_still_a_permutation() {
        for size in MIN_SIZE..=MAX_SIZE {
            let g = Grid::generate_with(size, Shuffle::Easy, &mut SplitMix64::new(7));
            assert_eq!(g.size(), size);
            let mut sorted = g.values().to_vec();
            sorted.sort_unstable();
            let expected: Vec<CellValue> = (1..=g.len() as CellValue).collect();
            assert_eq!(
                sorted, expected,
                "size {size} easy shuffle broke the permutation"
            );
        }
    }

    #[test]
    fn easy_shuffle_keeps_values_near_their_home() {
        // The defining property of the gentle mode: no value travels further
        // than one row away from where it started.
        for size in MIN_SIZE..=MAX_SIZE {
            let budget = size as usize;
            for seed in 0..8u64 {
                let g = Grid::generate_with(size, Shuffle::Easy, &mut SplitMix64::new(seed));
                for (idx, &v) in g.values().iter().enumerate() {
                    let home = v as usize - 1;
                    let moved = idx.abs_diff(home);
                    assert!(
                        moved <= budget,
                        "size {size} seed {seed}: value {v} moved {moved} > {budget}"
                    );
                }
            }
        }
    }

    #[test]
    fn easy_shuffle_actually_changes_the_board() {
        // A "gentle" shuffle that returns the identity board would be a bug:
        // the player would see 1..N in reading order every single time.
        let mut changed = 0;
        for seed in 0..8u64 {
            let g = Grid::generate_with(5, Shuffle::Easy, &mut SplitMix64::new(seed));
            let identity: Vec<CellValue> = (1..=25).collect();
            if g.values() != identity.as_slice() {
                changed += 1;
            }
        }
        assert!(
            changed >= 7,
            "easy shuffle barely scrambled anything: {changed}/8"
        );
    }

    #[test]
    fn easy_and_normal_differ_for_the_same_seed() {
        let easy = Grid::generate_with(5, Shuffle::Easy, &mut SplitMix64::new(3));
        let normal = Grid::generate_with(5, Shuffle::Normal, &mut SplitMix64::new(3));
        assert_ne!(
            easy.values(),
            normal.values(),
            "the two strengths must not produce the same board"
        );
    }

    #[test]
    fn normal_shuffle_spreads_values_further_than_easy() {
        // Sanity check that the two modes really are different strengths, not
        // just different permutations: average displacement must be larger.
        let size = 8u8;
        let budget = size as usize;
        let avg_moved = |mode: Shuffle| {
            let mut total = 0usize;
            let mut n = 0usize;
            for seed in 0..8u64 {
                let g = Grid::generate_with(size, mode, &mut SplitMix64::new(seed));
                for (idx, &v) in g.values().iter().enumerate() {
                    total += idx.abs_diff(v as usize - 1);
                    n += 1;
                }
            }
            total as f64 / n as f64
        };
        let easy = avg_moved(Shuffle::Easy);
        let normal = avg_moved(Shuffle::Normal);
        assert!(easy <= budget as f64, "easy average {easy} exceeds budget");
        assert!(
            normal > easy,
            "normal shuffle ({normal}) should spread values more than easy ({easy})"
        );
    }

    #[test]
    fn shuffle_ids_round_trip() {
        assert_eq!(Shuffle::from_id("easy"), Shuffle::Easy);
        assert_eq!(Shuffle::from_id("normal"), Shuffle::Normal);
        assert_eq!(Shuffle::from_id("nonsense"), Shuffle::Normal);
        assert_eq!(Shuffle::Easy.id(), "easy");
        assert_eq!(Shuffle::Normal.id(), "normal");
    }

    #[test]
    fn from_values_accepts_every_supported_size() {
        for size in MIN_SIZE..=MAX_SIZE {
            let len = (size as usize).pow(2);
            let g = Grid::from_values((1..=len as CellValue).collect()).unwrap();
            assert_eq!(g.size(), size);
        }
    }
}
