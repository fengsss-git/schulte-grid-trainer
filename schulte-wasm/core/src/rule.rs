//! Pluggable training rules.
//!
//! This is the main extension seam of the engine. A rule answers exactly one
//! question: *"given that the player has already tapped `progress` correct
//! cells, which cell should they tap next?"*
//!
//! Everything else — shuffling, timing, error counting, persistence — is owned
//! by [`crate::game::Game`] and never changes when a mode is added. Adding a
//! new mode therefore means adding one struct that implements [`Rule`] plus one
//! line in [`rule_from_id`]. No `if mode == ...` chains anywhere.
//!
//! Rules must be pure and stateless with respect to the board: the same
//! `(grid, progress)` input must always produce the same target. State that
//! depends on the run (timers, streaks) lives in `Game`, not in the rule.

use crate::grid::{CellValue, Grid};

/// A training mode.
pub trait Rule: Send + Sync {
    /// Stable identifier used by persistence and the FFI layer.
    ///
    /// Never change an existing id: saved records reference it.
    fn id(&self) -> &'static str;

    /// Human-readable name, for settings UI.
    fn name(&self) -> &'static str;

    /// Which cell should be tapped next, given `progress` already-correct taps.
    ///
    /// Must return `None` once the run is complete (`progress >= grid.len()`).
    /// Must never return an index out of bounds for `grid`.
    fn target(&self, grid: &Grid, progress: u32) -> Option<u32>;

    /// Whether the value at `cell` is the correct next tap.
    ///
    /// Default implementation derives this from [`Rule::target`], so a rule
    /// only has to implement `target`. Rules with an unusual matching rule
    /// (e.g. "any of these cells is acceptable") may override it.
    fn is_correct(&self, grid: &Grid, progress: u32, cell: u32) -> bool {
        self.target(grid, progress) == Some(cell)
    }

    /// Whether the player may see the value in an already-completed cell.
    ///
    /// Some modes hide cleared cells to increase difficulty. Default: visible.
    fn keeps_cleared_visible(&self) -> bool {
        true
    }

    /// Direction hint for UI copy ("tap 1..N in order" vs "N..1").
    fn description(&self) -> &'static str {
        "Tap the numbers in ascending order."
    }

    /// Whether the board must be re-shuffled after every correct tap.
    ///
    /// A rule cannot shuffle the board itself — [`Rule::target`] takes `&Grid`
    /// and rules must stay pure — so it declares the intent here and
    /// [`crate::game::Game`] performs the mutation.
    ///
    /// Cleared cells survive a reshuffle: "cleared" is a property of the value,
    /// not of the position, so a value the player already found stays found no
    /// matter where it lands.
    fn reshuffles_on_hit(&self) -> bool {
        false
    }

    /// Whether the numbers are drawn on the board at all.
    ///
    /// Blind mode returns `false`: the UI renders empty cells and the player has
    /// to work from memory. The ordering logic is unchanged, so a blind run is
    /// still a valid ascending walk and its records stay comparable with the
    /// non-blind board of the same size.
    fn shows_values(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Built-in rules
// ---------------------------------------------------------------------------

/// Classic mode: tap 1, 2, 3, ... N² in order.
#[derive(Debug, Clone, Copy, Default)]
pub struct Ascending;

impl Rule for Ascending {
    fn id(&self) -> &'static str {
        "asc"
    }

    fn name(&self) -> &'static str {
        "Ascending"
    }

    fn target(&self, grid: &Grid, progress: u32) -> Option<u32> {
        // The board stores the *value* at each cell; `find_value` maps the
        // expected ordinal back to a position.
        let len = grid.len() as u32;
        if progress >= len {
            return None;
        }
        let wanted = progress.saturating_add(1);
        grid.find_value(wanted as CellValue)
    }

    fn description(&self) -> &'static str {
        "Tap 1, 2, 3 ... in ascending order."
    }
}

/// Reverse mode: tap N², N²-1, ... 1.
#[derive(Debug, Clone, Copy, Default)]
pub struct Descending;

impl Rule for Descending {
    fn id(&self) -> &'static str {
        "desc"
    }

    fn name(&self) -> &'static str {
        "Descending"
    }

    fn target(&self, grid: &Grid, progress: u32) -> Option<u32> {
        let len = grid.len() as u32;
        if progress >= len {
            return None;
        }
        // `progress < len` was just checked, so this cannot underflow.
        let wanted = len - progress;
        grid.find_value(wanted as CellValue)
    }

    fn description(&self) -> &'static str {
        "Tap the numbers in descending order."
    }
}

/// Alternating mode: 1, N², 2, N²-1, ... meeting in the middle.
///
/// Uses two independent cursors (low/high) derived from `progress`, so it stays
/// stateless and resumable.
#[derive(Debug, Clone, Copy, Default)]
pub struct Alternating;

impl Rule for Alternating {
    fn id(&self) -> &'static str {
        "alt"
    }

    fn name(&self) -> &'static str {
        "Alternating"
    }

    fn target(&self, grid: &Grid, progress: u32) -> Option<u32> {
        let len = grid.len() as u32;
        if progress >= len {
            return None;
        }
        // progress 0 -> 1, 1 -> N, 2 -> 2, 3 -> N-1, ...
        let low = progress / 2 + 1;
        let high = len - progress / 2;
        let wanted = if progress % 2 == 0 { low } else { high };
        grid.find_value(wanted as CellValue)
    }

    fn description(&self) -> &'static str {
        "Alternate between lowest and highest remaining number."
    }
}

/// Odd-even mode: tap all odd values ascending (1,3,5,...), then all even
/// values ascending (2,4,6,...).
///
/// This trains task-switching (set-shifting) and selective attention: the
/// player must hold two ascending sequences and switch from one to the other
/// at the odd/even boundary. Like [`Alternating`], it derives the wanted value
/// from `progress` with two cursors, so it stays pure and stateless.
///
/// For an `n`-cell board there are `ceil(n/2)` odd values and `floor(n/2)`
/// even values. Progress below the odd count walks odds; from there it walks
/// evens. Every value `1..=n` is visited exactly once.
#[derive(Debug, Clone, Copy, Default)]
pub struct OddEven;

impl Rule for OddEven {
    fn id(&self) -> &'static str {
        "oddeven"
    }

    fn name(&self) -> &'static str {
        "Odd-Even"
    }

    fn target(&self, grid: &Grid, progress: u32) -> Option<u32> {
        let len = grid.len() as u32;
        if progress >= len {
            return None;
        }
        // ceil(len/2) odd values come first, then floor(len/2) even values.
        let odd_count = (len + 1) / 2;
        let wanted = if progress < odd_count {
            // 1, 3, 5, ... -> 2*p + 1
            progress.saturating_mul(2).saturating_add(1)
        } else {
            // 2, 4, 6, ... -> 2*(p - odd_count + 1)
            (progress - odd_count + 1).saturating_mul(2)
        };
        grid.find_value(wanted as CellValue)
    }

    fn description(&self) -> &'static str {
        "Tap odd numbers ascending, then even numbers ascending."
    }
}

/// Hidden mode: ascending, but cleared cells are blanked out by the UI.
///
/// Note this only flips [`Rule::keeps_cleared_visible`]; the ordering logic is
/// shared with [`Ascending`] by delegation rather than copy-paste.
#[derive(Debug, Clone, Copy, Default)]
pub struct Hidden;

impl Rule for Hidden {
    fn id(&self) -> &'static str {
        "hidden"
    }

    fn name(&self) -> &'static str {
        "Hidden"
    }

    fn target(&self, grid: &Grid, progress: u32) -> Option<u32> {
        Ascending.target(grid, progress)
    }

    fn keeps_cleared_visible(&self) -> bool {
        false
    }

    fn description(&self) -> &'static str {
        "Ascending order, cleared cells are blanked out."
    }
}

/// Blind mode: ascending order with the numbers hidden.
///
/// Unlike [`Hidden`], which blanks cells *after* they are cleared, this hides
/// every number from the very first frame. The player has to build a mental map
/// of the board, which is the actual training goal of this variant.
///
/// The ordering is delegated to [`Ascending`] rather than reimplemented: the
/// only difference is presentation, and duplicating the walk would let the two
/// drift apart.
#[derive(Debug, Clone, Copy, Default)]
pub struct Blind;

impl Rule for Blind {
    fn id(&self) -> &'static str {
        "blind"
    }

    fn name(&self) -> &'static str {
        "Blind"
    }

    fn target(&self, grid: &Grid, progress: u32) -> Option<u32> {
        Ascending.target(grid, progress)
    }

    fn shows_values(&self) -> bool {
        false
    }

    fn description(&self) -> &'static str {
        "Numbers are hidden from the start; tap 1, 2, 3 ... from memory."
    }
}

/// Random mode: the board is re-shuffled after every correct tap.
///
/// This is a *presentation* mode, not an ordering mode. The player still walks
/// `1..N` (or `N..1` for [`RandomDescending`]), but the numbers move under them
/// after each hit, so positions cannot be memorised — every tap is a fresh scan.
///
/// The reshuffle itself lives in [`crate::game::Game`] (it mutates the board,
/// which a rule must not do), driven by [`Rule::reshuffles_on_hit`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RandomAscending;

impl Rule for RandomAscending {
    fn id(&self) -> &'static str {
        "random"
    }

    fn name(&self) -> &'static str {
        "Random"
    }

    fn target(&self, grid: &Grid, progress: u32) -> Option<u32> {
        Ascending.target(grid, progress)
    }

    fn reshuffles_on_hit(&self) -> bool {
        true
    }

    fn description(&self) -> &'static str {
        "The board re-shuffles after every correct tap. Ascending."
    }
}

/// Random mode, descending: same reshuffle, but the walk runs `N..1`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RandomDescending;

impl Rule for RandomDescending {
    fn id(&self) -> &'static str {
        "random_desc"
    }

    fn name(&self) -> &'static str {
        "Random (descending)"
    }

    fn target(&self, grid: &Grid, progress: u32) -> Option<u32> {
        Descending.target(grid, progress)
    }

    fn reshuffles_on_hit(&self) -> bool {
        true
    }

    fn description(&self) -> &'static str {
        "The board re-shuffles after every correct tap. Descending."
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

/// All rule ids the build knows about, in settings-display order.
pub const RULE_IDS: &[&str] = &[
    "asc",
    "desc",
    "alt",
    "oddeven",
    "hidden",
    "blind",
    "random",
    "random_desc",
];

/// Resolve a persisted rule id to a boxed rule.
///
/// Unknown ids fall back to [`Ascending`] rather than erroring: a saved record
/// from a newer build must never make the app fail to open. The fallback is
/// reported by the caller through [`resolve_rule`] if it cares.
pub fn rule_from_id(id: &str) -> Box<dyn Rule> {
    match id {
        "desc" => Box::new(Descending),
        "alt" => Box::new(Alternating),
        "oddeven" => Box::new(OddEven),
        "hidden" => Box::new(Hidden),
        "blind" => Box::new(Blind),
        "random" => Box::new(RandomAscending),
        "random_desc" => Box::new(RandomDescending),
        // "asc" and any unknown id.
        _ => Box::new(Ascending),
    }
}

/// Resolve a rule id, reporting whether it was recognised.
pub fn resolve_rule(id: &str) -> (Box<dyn Rule>, bool) {
    (rule_from_id(id), RULE_IDS.contains(&id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    fn grid(size: u8) -> Grid {
        Grid::generate(size, &mut SplitMix64::new(1))
    }

    /// Walk a rule to completion, asserting each step is in bounds and that
    /// every cell is visited exactly once.
    fn walk(rule: &dyn Rule, g: &Grid) -> Vec<u32> {
        let mut visited = Vec::new();
        for progress in 0..g.len() as u32 {
            let cell = rule
                .target(g, progress)
                .unwrap_or_else(|| panic!("{}: no target at progress {progress}", rule.id()));
            assert!(
                (cell as usize) < g.len(),
                "{}: target {cell} out of bounds",
                rule.id()
            );
            assert!(
                !visited.contains(&cell),
                "{}: cell {cell} targeted twice",
                rule.id()
            );
            visited.push(cell);
        }
        assert!(
            rule.target(g, g.len() as u32).is_none(),
            "{}: still has a target after completion",
            rule.id()
        );
        visited
    }

    #[test]
    fn ascending_visits_every_cell_once() {
        let g = grid(5);
        let order = walk(&Ascending, &g);
        assert_eq!(order.len(), 25);
        for (progress, &cell) in order.iter().enumerate() {
            assert_eq!(g.value_at(cell), Some((progress + 1) as CellValue));
        }
    }

    #[test]
    fn descending_starts_at_max() {
        let g = grid(4);
        let order = walk(&Descending, &g);
        assert_eq!(g.value_at(order[0]), Some(16));
        assert_eq!(g.value_at(order[15]), Some(1));
    }

    #[test]
    fn alternating_meets_in_the_middle() {
        let g = grid(3); // values 1..=9
        let values: Vec<CellValue> = walk(&Alternating, &g)
            .iter()
            .map(|&c| g.value_at(c).unwrap())
            .collect();
        assert_eq!(values, vec![1, 9, 2, 8, 3, 7, 4, 6, 5]);
    }

    #[test]
    fn alternating_works_for_even_sized_grids() {
        // 4x4 = 16 cells: 1,16,2,15,...,8,9 then done.
        let g = grid(4);
        let values: Vec<CellValue> = walk(&Alternating, &g)
            .iter()
            .map(|&c| g.value_at(c).unwrap())
            .collect();
        assert_eq!(values.len(), 16);
        assert_eq!(&values[..4], &[1, 16, 2, 15]);
        assert_eq!(&values[14..], &[8, 9]);
    }

    #[test]
    fn oddeven_walks_odds_then_evens_ascending() {
        // 5x5 = 1..25 -> odds 1,3,...,25 then evens 2,4,...,24
        let g = grid(5);
        let values: Vec<CellValue> = walk(&OddEven, &g)
            .iter()
            .map(|&c| g.value_at(c).unwrap())
            .collect();
        let expected: Vec<CellValue> = (1..=25).filter(|v| v % 2 == 1)
            .chain((1..=25).filter(|v| v % 2 == 0))
            .collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn oddeven_works_for_even_sized_grids() {
        // 4x4 = 1..16 -> odds 1,3,...,15 then evens 2,4,...,16
        let g = grid(4);
        let values: Vec<CellValue> = walk(&OddEven, &g)
            .iter()
            .map(|&c| g.value_at(c).unwrap())
            .collect();
        assert_eq!(values.len(), 16);
        assert_eq!(&values[..8], &[1, 3, 5, 7, 9, 11, 13, 15]);
        assert_eq!(&values[8..], &[2, 4, 6, 8, 10, 12, 14, 16]);
    }

    #[test]
    fn blind_orders_like_ascending_but_shows_no_values() {
        let g = grid(4);
        assert_eq!(walk(&Blind, &g), walk(&Ascending, &g));
        assert!(!Blind.shows_values());
        assert!(Ascending.shows_values());
        // Blind hides from the first frame, so it must not also rely on the
        // "hide cleared cells" behaviour.
        assert!(Blind.keeps_cleared_visible());
    }

    #[test]
    fn hidden_orders_like_ascending_but_hides_cleared() {
        let g = grid(3);
        assert_eq!(walk(&Hidden, &g), walk(&Ascending, &g));
        assert!(!Hidden.keeps_cleared_visible());
        assert!(Ascending.keeps_cleared_visible());
    }

    #[test]
    fn is_correct_default_matches_target() {
        let g = grid(3);
        for progress in 0..9u32 {
            let expected = Ascending.target(&g, progress).unwrap();
            assert!(Ascending.is_correct(&g, progress, expected));
            // Pick any other cell and confirm it is rejected.
            let other = (0..9u32).find(|&c| c != expected).unwrap();
            assert!(!Ascending.is_correct(&g, progress, other));
        }
    }

    #[test]
    fn all_registered_rules_are_walkable_on_every_supported_size() {
        for id in RULE_IDS {
            let rule = rule_from_id(id);
            assert_eq!(rule.id(), *id, "registry id mismatch");
            for size in crate::grid::MIN_SIZE..=crate::grid::MAX_SIZE {
                let g = grid(size);
                let order = walk(rule.as_ref(), &g);
                assert_eq!(order.len(), g.len(), "{id} on {size}x{size}");
            }
        }
    }

    #[test]
    fn unknown_rule_id_falls_back_to_ascending() {
        let (rule, known) = resolve_rule("this-mode-does-not-exist");
        assert_eq!(rule.id(), "asc");
        assert!(!known);
    }

    #[test]
    fn every_rule_id_is_unique() {
        let mut ids: Vec<&str> = RULE_IDS.to_vec();
        let before = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), before, "duplicate rule id in RULE_IDS");
    }
}
