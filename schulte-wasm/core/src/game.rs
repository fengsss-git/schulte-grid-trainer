//! The game state machine.
//!
//! `Game` owns everything that changes during a run: the board, progress,
//! error count, and timing. The training mode is delegated to a [`Rule`], so
//! this file never grows when a mode is added.
//!
//! Invariants maintained by every public method:
//!   * `progress <= grid.len()`
//!   * `errors` only increases
//!   * `state == Finished` implies `progress == grid.len()`
//!   * no method panics on hostile input (out-of-range cell, overflow, clock
//!     going backwards). The FFI layer relies on this.

use crate::clock::{Clock, Micros};
use crate::grid::{CellValue, Grid, Shuffle, MAX_SIZE, MIN_SIZE};
use crate::rng::SplitMix64;
use crate::rule::{rule_from_id, Rule, RULE_IDS};

/// Configuration for a single run.
#[derive(Debug, Clone)]
pub struct GameConfig {
    /// Side length, clamped to [`MIN_SIZE`]..=[`MAX_SIZE`].
    pub size: u8,
    /// Rule id; unknown ids fall back to ascending (see [`rule_from_id`]).
    pub rule_id: String,
    /// Seed for the shuffle. `None` means "derive from the clock".
    pub seed: Option<u64>,
    /// How strongly the board is scrambled.
    pub shuffle: Shuffle,
}

impl Default for GameConfig {
    fn default() -> Self {
        Self {
            size: 5,
            rule_id: RULE_IDS[0].to_string(),
            seed: None,
            shuffle: Shuffle::default(),
        }
    }
}

impl GameConfig {
    /// Normalised size actually used.
    pub fn effective_size(&self) -> u8 {
        self.size.clamp(MIN_SIZE, MAX_SIZE)
    }
}

/// Lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Board shown, no tap yet, clock not started.
    Ready,
    /// Timer running.
    Running,
    /// All cells cleared.
    Finished,
}

/// Result of a single tap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapOutcome {
    /// Correct cell; `progress` is the new count of cleared cells.
    Correct { progress: u32 },
    /// Wrong cell; `expected` is the cell that should have been tapped.
    Wrong { expected: u32 },
    /// This tap completed the board.
    Finished,
    /// Tap ignored: out of bounds, or the run is already over.
    Ignored,
}

impl TapOutcome {
    /// Machine-readable code for the FFI boundary.
    pub fn code(self) -> u8 {
        match self {
            TapOutcome::Correct { .. } => 0,
            TapOutcome::Wrong { .. } => 1,
            TapOutcome::Finished => 2,
            TapOutcome::Ignored => 3,
        }
    }
}

/// Immutable view of the game for the UI.
///
/// `#[repr(C)]` so the FFI layer can memcpy it out without allocation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GameSnapshot {
    /// Grid side length.
    pub size: u8,
    /// Lifecycle phase as a `u8` (see [`Phase`]).
    pub phase: u8,
    /// Cleared cells so far.
    pub progress: u32,
    /// Total cells.
    pub total: u32,
    /// Mistakes made.
    pub errors: u32,
    /// Elapsed microseconds (frozen once finished).
    pub elapsed_micros: Micros,
    /// Next cell to tap, or `u32::MAX` when finished.
    pub next_cell: u32,
}

impl GameSnapshot {
    /// Next cell as an `Option`, for ergonomic Rust callers.
    pub fn next_cell_opt(&self) -> Option<u32> {
        if self.next_cell == u32::MAX {
            None
        } else {
            Some(self.next_cell)
        }
    }

    /// Progress in `0.0..=1.0`.
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            return 0.0;
        }
        self.progress as f32 / self.total as f32
    }
}

/// The running game.
pub struct Game {
    grid: Grid,
    rule: Box<dyn Rule>,
    progress: u32,
    errors: u32,
    phase: Phase,
    started_at: Micros,
    finished_at: Option<Micros>,
    /// Cleared cells, indexed by cell. `len == grid.len()`.
    cleared: Vec<bool>,
    /// Counts cleared cells; `O(1)` completion check.
    cleared_count: u32,
    /// Cumulative elapsed micros at each correct tap, in tap order.
    ///
    /// This is what makes the result screen's per-step chart possible: the
    /// difference between consecutive entries is how long that single cell
    /// took to find. Recording it here (rather than reconstructing it in the
    /// UI) keeps the timing authoritative in one place.
    step_micros: Vec<Micros>,
    /// Cell index of each correct tap, in tap order.
    ///
    /// Stored so the UI can replay a run exactly as it happened. Deriving the
    /// order from the rule instead would duplicate rule logic in the UI.
    tap_order: Vec<u32>,
    /// Scramble strength this run was created with.
    ///
    /// Kept so the saved record can be filtered by strength: "easy" and
    /// "normal" runs are not comparable and must not share an average.
    shuffle: Shuffle,
    /// Drives the re-shuffle used by `random` modes.
    ///
    /// Seeded from the same run seed, so a given seed still reproduces the whole
    /// run — including every intermediate board — which is what makes the
    /// reshuffling modes testable at all.
    rng: SplitMix64,
}

impl Game {
    /// Start a new run.
    ///
    /// `clock` is sampled immediately for the seed (when `cfg.seed` is `None`)
    /// but the timer does not start until the first tap.
    pub fn new(cfg: &GameConfig, clock: &dyn Clock) -> Self {
        let now = clock.now_micros();
        let seed = cfg.seed.unwrap_or_else(|| {
            // Mix the clock so two runs started in the same microsecond still
            // differ; SplitMix64 does the avalanche for us.
            SplitMix64::new(now ^ 0x5DEE_CE66_D000_0000).next_u64()
        });
        let mut rng = SplitMix64::new(seed);
        let grid = Grid::generate_with(cfg.effective_size(), cfg.shuffle, &mut rng);
        let cells = grid.len();
        let cleared = vec![false; cells];
        Self {
            grid,
            rule: rule_from_id(&cfg.rule_id),
            progress: 0,
            errors: 0,
            phase: Phase::Ready,
            started_at: 0,
            finished_at: None,
            cleared,
            cleared_count: 0,
            step_micros: Vec::with_capacity(cells),
            tap_order: Vec::with_capacity(cells),
            shuffle: cfg.shuffle,
            rng,
        }
    }

    /// Read-only board access.
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Current phase.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Active rule.
    pub fn rule(&self) -> &dyn Rule {
        self.rule.as_ref()
    }

    /// Whether `cell` has been cleared.
    pub fn is_cleared(&self, cell: u32) -> bool {
        self.cleared.get(cell as usize).copied().unwrap_or(false)
    }

    /// Whether the UI should hide this cell's value.
    ///
    /// Two independent reasons to blank a cell, and the UI needs only one answer:
    ///   * the rule shows no values at all (blind mode) — every cell is hidden
    ///     from the first frame;
    ///   * the rule hides cleared cells (`hidden` mode) and this cell is cleared.
    ///
    /// Folding both into one predicate keeps the Kotlin side from having to know
    /// which rule it is looking at.
    pub fn is_hidden(&self, cell: u32) -> bool {
        if (cell as usize) >= self.grid.len() {
            return false;
        }
        if !self.rule.shows_values() {
            // Blind mode: the board is readable during the countdown so the
            // player can build a mental map, then goes blank the moment the
            // clock starts. Hiding it from the very first frame (the old
            // behaviour) meant there was nothing to memorise, which made the
            // mode pointless rather than hard.
            return self.phase != Phase::Ready;
        }
        !self.rule.keeps_cleared_visible() && self.is_cleared(cell)
    }

    /// Explicitly start the timer, e.g. the moment the board becomes visible.
    ///
    /// Preferred over relying on the first tap: the first tap only records time
    /// *after* the player has already found "1", which under-measures the run.
    /// Calling `begin` makes the measured interval cover the whole search.
    ///
    /// Idempotent; a no-op once running or finished.
    pub fn begin(&mut self, clock: &dyn Clock) -> bool {
        if self.phase != Phase::Ready {
            return false;
        }
        self.started_at = clock.now_micros();
        self.phase = Phase::Running;
        true
    }

    /// Apply a tap.
    ///
    /// Never panics: out-of-range cells and taps after completion both yield
    /// [`TapOutcome::Ignored`].
    pub fn tap(&mut self, cell: u32, clock: &dyn Clock) -> TapOutcome {
        // Reject hostile input before touching any state.
        if cell as usize >= self.grid.len() {
            return TapOutcome::Ignored;
        }
        if self.phase == Phase::Finished {
            return TapOutcome::Ignored;
        }
        if self.is_cleared(cell) {
            // Re-tapping a cleared cell is a no-op, not an error: the player
            // already earned it, and double-taps on a slow device would
            // otherwise be punished.
            return TapOutcome::Ignored;
        }

        let now = clock.now_micros();
        // Fallback for hosts that never call `begin`: start on the first tap.
        if self.phase == Phase::Ready {
            self.started_at = now;
            self.phase = Phase::Running;
        }

        if !self.rule.is_correct(&self.grid, self.progress, cell) {
            self.errors = self.errors.saturating_add(1);
            let expected = self.rule.target(&self.grid, self.progress).unwrap_or(0);
            return TapOutcome::Wrong { expected };
        }

        self.cleared[cell as usize] = true;
        self.cleared_count += 1;
        self.progress = self.cleared_count;

        // Record the moment this cell was found, before any early return.
        self.step_micros.push(now.saturating_sub(self.started_at));
        self.tap_order.push(cell);

        if self.progress as usize >= self.grid.len() {
            self.finished_at = Some(now);
            self.phase = Phase::Finished;
            return TapOutcome::Finished;
        }

        // Re-shuffle modes: move the numbers before the player looks again.
        // `cleared` is indexed by cell, so it has to be rebuilt by *value* —
        // otherwise the cells the player just earned would light up again at
        // their new positions and the run could never finish.
        if self.rule.reshuffles_on_hit() {
            let found: Vec<CellValue> = self
                .grid
                .values()
                .iter()
                .enumerate()
                .filter(|(i, _)| self.cleared[*i])
                .map(|(_, &v)| v)
                .collect();
            self.grid.reshuffle(&mut self.rng);
            for c in self.cleared.iter_mut() {
                *c = false;
            }
            for value in found {
                if let Some(cell) = self.grid.find_value(value) {
                    self.cleared[cell as usize] = true;
                }
            }
        }

        TapOutcome::Correct {
            progress: self.progress,
        }
    }

    /// Elapsed time in microseconds at `clock`'s current reading.
    ///
    /// Frozen once finished. Defends against a clock that moves backwards by
    /// clamping the delta to zero instead of underflowing.
    pub fn elapsed_micros(&self, clock: &dyn Clock) -> Micros {
        match self.phase {
            Phase::Ready => 0,
            Phase::Running => clock.now_micros().saturating_sub(self.started_at),
            Phase::Finished => self
                .finished_at
                .map(|f| f.saturating_sub(self.started_at))
                .unwrap_or(0),
        }
    }

    /// Snapshot for the UI.
    pub fn snapshot(&self, clock: &dyn Clock) -> GameSnapshot {
        let next = if self.phase == Phase::Finished {
            None
        } else {
            self.rule.target(&self.grid, self.progress)
        };
        GameSnapshot {
            size: self.grid.size(),
            phase: match self.phase {
                Phase::Ready => 0,
                Phase::Running => 1,
                Phase::Finished => 2,
            },
            progress: self.progress,
            total: self.grid.len() as u32,
            errors: self.errors,
            elapsed_micros: self.elapsed_micros(clock),
            next_cell: next.unwrap_or(u32::MAX),
        }
    }

    /// Cumulative elapsed micros at each correct tap, in tap order.
    pub fn step_micros(&self) -> &[Micros] {
        &self.step_micros
    }

    /// Cell index of each correct tap, in tap order.
    pub fn tap_order(&self) -> &[u32] {
        &self.tap_order
    }

    /// Produce a persistable record. Call only when finished; returns `None`
    /// otherwise so a half-run can never be saved as a result.
    ///
    /// `recorded_at_ms` is the host's wall clock (epoch millis). The core has
    /// no wall clock of its own — it only ever reads a monotonic [`Clock`] —
    /// so "which day was this run?" has to come from the host.
    pub fn to_record(&self, recorded_at_ms: u64) -> Option<crate::store::Record> {
        if self.phase != Phase::Finished {
            return None;
        }
        Some(crate::store::Record {
            rule_id: self.rule.id().to_string(),
            size: self.grid.size(),
            errors: self.errors,
            elapsed_micros: self.elapsed_micros(&NoopClock),
            recorded_at_ms,
            step_micros: self
                .step_micros
                .iter()
                .map(|&m| m.min(u32::MAX as u64) as u32)
                .collect(),
            tap_order: self
                .tap_order
                .iter()
                .map(|&c| c.min(u16::MAX as u32) as u16)
                .collect(),
            shuffle_id: match self.shuffle {
                Shuffle::Easy => "easy".to_string(),
                Shuffle::Normal => "normal".to_string(),
            },
        })
    }
}

/// Clock used only where time is already frozen (finished games).
struct NoopClock;
impl Clock for NoopClock {
    fn now_micros(&self) -> Micros {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::FakeClock;
    use crate::rule::RULE_IDS;

    fn game(size: u8, seed: u64) -> (Game, FakeClock) {
        let clock = FakeClock::new();
        let cfg = GameConfig {
            size,
            rule_id: "asc".into(),
            seed: Some(seed),
            shuffle: Shuffle::Normal,
        };
        (Game::new(&cfg, &clock), clock)
    }

    /// Play the whole board correctly, returning elapsed micros.
    fn play_all(g: &mut Game, clock: &mut FakeClock, step_ms: u64) -> Micros {
        let total = g.grid().len() as u32;
        for _ in 0..total {
            let next = g.snapshot(clock).next_cell;
            assert_ne!(next, u32::MAX, "ran out of targets early");
            clock.advance_ms(step_ms);
            g.tap(next, clock);
        }
        g.elapsed_micros(clock)
    }

    #[test]
    fn new_game_starts_ready_with_no_time() {
        let (g, clock) = game(3, 1);
        assert_eq!(g.phase(), Phase::Ready);
        let s = g.snapshot(&clock);
        assert_eq!(s.progress, 0);
        assert_eq!(s.total, 9);
        assert_eq!(s.errors, 0);
        assert_eq!(s.elapsed_micros, 0);
        assert_eq!(s.phase, 0);
    }

    #[test]
    fn first_tap_starts_the_timer() {
        let (mut g, mut clock) = game(3, 1);
        let next = g.snapshot(&clock).next_cell;
        clock.advance_ms(500); // time before first tap must not count
        g.tap(next, &clock);
        assert_eq!(g.phase(), Phase::Running);
        assert_eq!(g.elapsed_micros(&clock), 0);

        clock.advance_ms(250);
        assert_eq!(g.elapsed_micros(&clock), 250_000);
    }

    #[test]
    fn correct_tap_advances_progress() {
        let (mut g, clock) = game(3, 1);
        let next = g.snapshot(&clock).next_cell;
        let outcome = g.tap(next, &clock);
        assert_eq!(outcome, TapOutcome::Correct { progress: 1 });
        assert!(g.is_cleared(next));
    }

    #[test]
    fn wrong_tap_counts_an_error_and_does_not_advance() {
        let (mut g, clock) = game(3, 1);
        let next = g.snapshot(&clock).next_cell;
        let wrong = (0..9u32).find(|&c| c != next).unwrap();
        let outcome = g.tap(wrong, &clock);
        assert!(matches!(outcome, TapOutcome::Wrong { .. }));
        assert_eq!(g.snapshot(&clock).progress, 0);
        assert_eq!(g.snapshot(&clock).errors, 1);
        assert!(!g.is_cleared(wrong));
    }

    #[test]
    fn wrong_tap_reports_the_expected_cell() {
        let (mut g, clock) = game(3, 1);
        let expected = g.snapshot(&clock).next_cell;
        let wrong = (0..9u32).find(|&c| c != expected).unwrap();
        assert_eq!(g.tap(wrong, &clock), TapOutcome::Wrong { expected });
    }

    #[test]
    fn re_tapping_a_cleared_cell_is_ignored_not_an_error() {
        let (mut g, clock) = game(3, 1);
        let first = g.snapshot(&clock).next_cell;
        g.tap(first, &clock);
        let errors_before = g.snapshot(&clock).errors;
        assert_eq!(g.tap(first, &clock), TapOutcome::Ignored);
        assert_eq!(g.snapshot(&clock).errors, errors_before);
    }

    #[test]
    fn out_of_bounds_taps_are_ignored_without_panicking() {
        let (mut g, clock) = game(3, 1);
        for cell in [9u32, 100, u32::MAX] {
            assert_eq!(g.tap(cell, &clock), TapOutcome::Ignored);
        }
        assert_eq!(g.snapshot(&clock).errors, 0);
        assert_eq!(g.phase(), Phase::Ready, "bad tap must not start the clock");
    }

    #[test]
    fn finishing_returns_finished_and_freezes_the_clock() {
        let (mut g, mut clock) = game(3, 1);
        g.begin(&clock);
        for i in 0..9 {
            let next = g.snapshot(&clock).next_cell;
            clock.advance_ms(100);
            let outcome = g.tap(next, &clock);
            if i == 8 {
                assert_eq!(outcome, TapOutcome::Finished);
            } else {
                assert_eq!(outcome, TapOutcome::Correct { progress: i + 1 });
            }
        }
        assert_eq!(g.phase(), Phase::Finished);
        let frozen = g.elapsed_micros(&clock);
        assert_eq!(frozen, 900_000);

        // Time keeps passing, but the recorded result must not.
        clock.advance_ms(5_000);
        assert_eq!(g.elapsed_micros(&clock), frozen);
    }

    #[test]
    fn taps_after_finish_are_ignored() {
        let (mut g, mut clock) = game(3, 1);
        play_all(&mut g, &mut clock, 10);
        assert_eq!(g.tap(0, &clock), TapOutcome::Ignored);
        assert_eq!(g.tap(8, &clock), TapOutcome::Ignored);
        assert_eq!(g.snapshot(&clock).errors, 0);
    }

    #[test]
    fn snapshot_reports_no_next_cell_when_finished() {
        let (mut g, mut clock) = game(3, 1);
        play_all(&mut g, &mut clock, 10);
        let s = g.snapshot(&clock);
        assert_eq!(s.next_cell, u32::MAX);
        assert!(s.next_cell_opt().is_none());
        assert_eq!(s.phase, 2);
        assert_eq!(s.progress, s.total);
    }

    #[test]
    fn fraction_is_bounded() {
        let (mut g, mut clock) = game(3, 1);
        assert_eq!(g.snapshot(&clock).fraction(), 0.0);
        play_all(&mut g, &mut clock, 10);
        assert_eq!(g.snapshot(&clock).fraction(), 1.0);
    }

    #[test]
    fn every_rule_can_complete_a_run() {
        for rule_id in RULE_IDS {
            for size in MIN_SIZE..=MAX_SIZE {
                let clock = FakeClock::new();
                let cfg = GameConfig {
                    size,
                    rule_id: rule_id.to_string(),
                    seed: Some(7),
                    shuffle: Shuffle::Normal,
                };
                let mut g = Game::new(&cfg, &clock);
                let mut clock = clock;
                let total = g.grid().len() as u32;
                for _ in 0..total {
                    let next = g.snapshot(&clock).next_cell;
                    assert_ne!(next, u32::MAX, "{rule_id} {size}x{size} stalled");
                    clock.advance_ms(1);
                    g.tap(next, &clock);
                }
                assert_eq!(g.phase(), Phase::Finished, "{rule_id} {size}x{size}");
                assert_eq!(g.snapshot(&clock).errors, 0);
            }
        }
    }

    #[test]
    fn clock_going_backwards_does_not_underflow() {
        let (mut g, mut clock) = game(3, 1);
        let next = g.snapshot(&clock).next_cell;
        clock.set(10_000_000);
        g.tap(next, &clock);
        clock.set(1_000_000); // hostile: time jumped backwards
        assert_eq!(g.elapsed_micros(&clock), 0);
        // Must not panic, and must not produce a huge value.
        let s = g.snapshot(&clock);
        assert_eq!(s.elapsed_micros, 0);
    }

    #[test]
    fn error_count_saturates_instead_of_overflowing() {
        let (mut g, clock) = game(3, 1);
        let next = g.snapshot(&clock).next_cell;
        let wrong = (0..9u32).find(|&c| c != next).unwrap();
        // Directly set near the ceiling to avoid a 4-billion-iteration test.
        g.errors = u32::MAX - 1;
        g.tap(wrong, &clock);
        g.tap(wrong, &clock);
        assert_eq!(g.errors, u32::MAX);
    }

    #[test]
    fn every_shuffle_works_for_every_rule_and_size() {
        // The mode matrix the UI can actually produce: 5 rules × 8 sizes × 2
        // shuffle strengths. A board that cannot be finished would strand the
        // player with no way out, so this walks each combination to completion.
        for rule_id in RULE_IDS {
            for size in MIN_SIZE..=MAX_SIZE {
                for shuffle in [Shuffle::Normal, Shuffle::Easy] {
                    let mut clock = FakeClock::new();
                    let cfg = GameConfig {
                        size,
                        rule_id: rule_id.to_string(),
                        seed: Some(size as u64 * 31 + 7),
                        shuffle,
                    };
                    let mut g = Game::new(&cfg, &clock);
                    let total = g.grid().len() as u32;
                    for _ in 0..total {
                        let next = g.snapshot(&clock).next_cell;
                        assert_ne!(
                            next,
                            u32::MAX,
                            "{rule_id} {size}x{size} {:?} stalled",
                            shuffle
                        );
                        clock.advance(1_000);
                        g.tap(next, &clock);
                    }
                    assert_eq!(
                        g.phase(),
                        Phase::Finished,
                        "{rule_id} {size}x{size} {:?} did not finish",
                        shuffle
                    );
                }
            }
        }
    }

    #[test]
    fn random_mode_moves_the_board_after_each_correct_tap() {
        // The whole point of the mode: positions must not stay put. Compare the
        // board before and after one hit — it has to differ, or the player could
        // just memorise where everything is.
        let clock = FakeClock::new();
        let cfg = GameConfig {
            size: 5,
            rule_id: "random".into(),
            seed: Some(7),
            shuffle: Shuffle::Normal,
        };
        let mut g = Game::new(&cfg, &clock);
        let before: Vec<CellValue> = g.grid().values().to_vec();
        let next = g.snapshot(&clock).next_cell;
        g.tap(next, &clock);
        let after: Vec<CellValue> = g.grid().values().to_vec();
        assert_ne!(before, after, "random mode did not reshuffle");
    }

    #[test]
    fn random_mode_never_revives_a_cleared_value() {
        // `cleared` is indexed by cell, so a naive reshuffle would leave the
        // flag on the wrong number: the board would look like it forgot the
        // player's progress, and the run could never finish.
        let mut clock = FakeClock::new();
        let cfg = GameConfig {
            size: 4,
            rule_id: "random".into(),
            seed: Some(11),
            shuffle: Shuffle::Normal,
        };
        let mut g = Game::new(&cfg, &clock);
        let mut found: Vec<CellValue> = Vec::new();
        for _ in 0..g.grid().len() as u32 {
            let next = g.snapshot(&clock).next_cell;
            found.push(g.grid().value_at(next).unwrap());
            clock.advance(1_000);
            g.tap(next, &clock);
            // Every value earned so far must still read as cleared, wherever
            // the shuffle has since moved it.
            for &v in &found {
                let pos = g.grid().find_value(v).unwrap();
                assert!(
                    g.is_cleared(pos),
                    "value {v} was revived at cell {pos} after a reshuffle"
                );
            }
        }
        assert_eq!(g.phase(), Phase::Finished);
    }

    #[test]
    fn random_descending_walks_from_the_top_down() {
        let clock = FakeClock::new();
        let cfg = GameConfig {
            size: 4,
            rule_id: "random_desc".into(),
            seed: Some(3),
            shuffle: Shuffle::Normal,
        };
        let g = Game::new(&cfg, &clock);
        let total = g.grid().len() as CellValue;
        let first = g.snapshot(&clock).next_cell;
        assert_eq!(g.grid().value_at(first), Some(total), "must start at N");
    }

    #[test]
    fn seeded_games_are_identical() {
        let a = Game::new(
            &GameConfig {
                size: 5,
                rule_id: "asc".into(),
                seed: Some(42),
                shuffle: Shuffle::Normal,
            },
            &FakeClock::new(),
        );
        let b = Game::new(
            &GameConfig {
                size: 5,
                rule_id: "asc".into(),
                seed: Some(42),
                shuffle: Shuffle::Normal,
            },
            &FakeClock::new(),
        );
        assert_eq!(a.grid().values(), b.grid().values());
    }

    #[test]
    fn unknown_rule_id_still_produces_a_playable_game() {
        let clock = FakeClock::new();
        let cfg = GameConfig {
            size: 3,
            rule_id: "no-such-mode".into(),
            seed: Some(1),
            shuffle: Shuffle::Normal,
        };
        let mut g = Game::new(&cfg, &clock);
        for _ in 0..9 {
            let next = g.snapshot(&clock).next_cell;
            g.tap(next, &clock);
        }
        assert_eq!(g.phase(), Phase::Finished);
    }

    #[test]
    fn begin_starts_the_timer_without_a_tap() {
        let (mut g, mut clock) = game(3, 1);
        clock.advance_ms(1_000); // board hidden, must not count
        assert!(g.begin(&clock));
        assert_eq!(g.phase(), Phase::Running);
        clock.advance_ms(250);
        assert_eq!(g.elapsed_micros(&clock), 250_000);
    }

    #[test]
    fn begin_is_idempotent_and_does_not_reset_elapsed() {
        let (mut g, mut clock) = game(3, 1);
        g.begin(&clock);
        clock.advance_ms(500);
        assert!(!g.begin(&clock), "second begin must be a no-op");
        assert_eq!(g.elapsed_micros(&clock), 500_000);
    }

    #[test]
    fn begin_is_a_noop_after_finishing() {
        let (mut g, mut clock) = game(3, 1);
        play_all(&mut g, &mut clock, 10);
        let frozen = g.elapsed_micros(&clock);
        assert!(!g.begin(&clock));
        assert_eq!(g.elapsed_micros(&clock), frozen);
    }

    #[test]
    fn begin_measures_the_time_spent_finding_the_first_cell() {
        // The whole point of `begin`: a player who stares at the board for 3s
        // before tapping "1" must have those 3s counted.
        let (mut g, mut clock) = game(3, 1);
        g.begin(&clock);
        clock.advance_ms(3_000);
        let next = g.snapshot(&clock).next_cell;
        g.tap(next, &clock);
        assert_eq!(g.elapsed_micros(&clock), 3_000_000);
    }

    #[test]
    fn to_record_returns_none_before_finishing() {
        let (mut g, clock) = game(3, 1);
        assert!(g.to_record(0).is_none());
        let next = g.snapshot(&clock).next_cell;
        g.tap(next, &clock);
        assert!(g.to_record(0).is_none());
    }

    #[test]
    fn to_record_captures_the_result() {
        let (mut g, mut clock) = game(3, 1);
        g.begin(&clock);
        play_all(&mut g, &mut clock, 100);
        let rec = g
            .to_record(1_700_000_000_000)
            .expect("finished game must record");
        assert_eq!(rec.size, 3);
        assert_eq!(rec.errors, 0);
        assert_eq!(rec.elapsed_micros, 900_000);
        assert_eq!(rec.rule_id, "asc");
        assert_eq!(rec.recorded_at_ms, 1_700_000_000_000);
        assert_eq!(rec.step_micros.len(), 9, "one entry per cell");
        assert_eq!(rec.tap_order.len(), 9);
    }

    #[test]
    fn blind_rule_shows_the_board_until_the_clock_starts() {
        let clock = FakeClock::new();
        let cfg = GameConfig {
            size: 4,
            rule_id: "blind".into(),
            seed: Some(1),
            shuffle: Shuffle::Normal,
        };
        let mut g = Game::new(&cfg, &clock);
        let total = g.grid().len() as u32;

        // Ready phase: readable, so the player can memorise the layout during
        // the countdown. Hiding it here (the old behaviour) left nothing to
        // memorise, which made the mode trivial instead of demanding.
        for cell in 0..total {
            assert!(
                !g.is_hidden(cell),
                "blind mode must be readable before the run starts (cell {cell})"
            );
        }

        // Once the clock starts the board goes blank.
        g.begin(&clock);
        for cell in 0..total {
            assert!(
                g.is_hidden(cell),
                "blind mode must hide cell {cell} once running"
            );
        }

        // Out of range stays "not hidden": it does not exist, so it is not a
        // hidden cell either.
        assert!(!g.is_hidden(total));
        assert!(!g.is_hidden(u32::MAX));
    }

    #[test]
    fn blind_rule_keeps_its_cells_hidden_after_a_tap() {
        let clock = FakeClock::new();
        let cfg = GameConfig {
            size: 3,
            rule_id: "blind".into(),
            seed: Some(2),
            shuffle: Shuffle::Normal,
        };
        let mut g = Game::new(&cfg, &clock);
        g.begin(&clock);
        let next = g.snapshot(&clock).next_cell;
        g.tap(next, &clock);
        // Cleared or not, blind mode shows nothing.
        assert!(g.is_hidden(next));
    }

    #[test]
    fn hidden_rule_hides_only_cleared_cells() {
        let clock = FakeClock::new();
        let cfg = GameConfig {
            size: 3,
            rule_id: "hidden".into(),
            seed: Some(1),
            shuffle: Shuffle::Normal,
        };
        let mut g = Game::new(&cfg, &clock);
        let next = g.snapshot(&clock).next_cell;
        assert!(!g.is_hidden(next), "uncleared cell must be visible");
        g.tap(next, &clock);
        assert!(g.is_hidden(next), "cleared cell must be hidden");
    }

    #[test]
    fn is_cleared_rejects_out_of_bounds() {
        let (g, _clock) = game(3, 1);
        assert!(!g.is_cleared(9));
        assert!(!g.is_cleared(u32::MAX));
        assert!(!g.is_hidden(u32::MAX));
    }

    #[test]
    fn step_micros_record_the_time_each_cell_took() {
        let (mut g, mut clock) = game(3, 1);
        g.begin(&clock);
        // Vary the pace so a constant-value bug is visible.
        let paces = [100u64, 300, 50, 200, 400, 100, 100, 250, 500];
        for &ms in &paces {
            let next = g.snapshot(&clock).next_cell;
            clock.advance_ms(ms);
            g.tap(next, &clock);
        }
        let steps = g.step_micros();
        assert_eq!(steps.len(), 9);
        let mut running = 0u64;
        for (i, &ms) in paces.iter().enumerate() {
            running += ms * 1_000;
            assert_eq!(steps[i], running, "step {i} cumulative time");
        }
    }

    #[test]
    fn wrong_taps_do_not_create_steps() {
        let (mut g, clock) = game(3, 1);
        let next = g.snapshot(&clock).next_cell;
        let wrong = (0..9u32).find(|&c| c != next).unwrap();
        g.tap(wrong, &clock);
        assert!(g.step_micros().is_empty(), "a mistake is not a step");
        assert!(g.tap_order().is_empty());
    }

    #[test]
    fn tap_order_matches_the_cells_that_were_tapped() {
        let (mut g, mut clock) = game(3, 1);
        g.begin(&clock);
        let mut expected = Vec::new();
        for _ in 0..9 {
            let next = g.snapshot(&clock).next_cell;
            expected.push(next);
            clock.advance_ms(10);
            g.tap(next, &clock);
        }
        assert_eq!(g.tap_order(), expected.as_slice());
    }
}
