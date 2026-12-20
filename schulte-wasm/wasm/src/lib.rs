//! Schulte grid WASM engine.
//!
//! The authoritative game logic — board shuffling and, most importantly, the
//! target sequence for every training mode — lives in Rust. The web UI only
//! renders the board and forwards taps; it never decides what the next target
//! is. This mirrors the design of the upstream `YYEWEI/schulte` core
//! (GPL-3.0-or-later), whose pure-logic modules (`rule`, `grid`, `rng`) are
//! reused here directly.
//!
//! Modes exposed to the UI:
//!   * `classic`  -> ascending 1..N      (core rule `asc`)
//!   * `reverse`  -> descending N..1     (core rule `desc`)
//!   * `oddeven`  -> odds asc, evens asc (core rule `oddeven`)
//!   * `color`    -> red cells ascending, then blue cells ascending. Color is
//!     a per-run random tag; the target walk is built here because the upstream
//!     rule registry has no color concept.

use wasm_bindgen::prelude::*;

use schulte_core::grid::{CellValue, Grid};
use schulte_core::rng::SplitMix64;
use schulte_core::rule::{rule_from_id, Rule};

/// Stable mode ids shared with the web UI and persistence.
const MODES: &[&str] = &["classic", "reverse", "oddeven", "color"];

/// One cell as seen by the UI.
#[derive(Clone)]
struct Cell {
    value: CellValue,
    /// 0 = none, 1 = red, 2 = blue. Only meaningful in `color` mode.
    color: u8,
}

/// The wasm-side game engine. One instance == one run.
#[wasm_bindgen]
pub struct WasmGame {
    cells: Vec<Cell>,
    /// Ordered list of cell indices the player must tap.
    targets: Vec<u32>,
    mode: String,
    size: u8,
}

#[wasm_bindgen]
impl WasmGame {
    /// Build a new run.
    ///
    /// `seed == 0` means "derive from a fixed constant" for reproducibility;
    /// the UI passes a varying seed for real runs.
    #[wasm_bindgen(constructor)]
    pub fn new(size: u8, mode: &str, seed: u64) -> WasmGame {
        let size = size.clamp(3, 6);
        let mode = if MODES.contains(&mode) {
            mode
        } else {
            "classic"
        };
        let n = (size as usize) * (size as usize);

        // Reuse the upstream shuffler so the board has no positional bias.
        let mut rng = SplitMix64::new(if seed == 0 { 1 } else { seed });
        let grid = Grid::generate(size, &mut rng);
        let values = grid.values();

        // Assign colors for the color mode: roughly half red / half blue, but
        // guarantee at least one of each.
        let mut colors = vec![0u8; n];
        if mode == "color" {
            for (i, c) in colors.iter_mut().enumerate() {
                *c = if rng.next_u64() % 2 == 0 { 1 } else { 2 };
                let _ = i;
            }
            let has_red = colors.iter().any(|&c| c == 1);
            let has_blue = colors.iter().any(|&c| c == 2);
            if !has_red || !has_blue {
                colors[0] = 1;
                colors[n - 1] = 2;
            }
        }

        let cells: Vec<Cell> = (0..n)
            .map(|i| Cell {
                value: values[i],
                color: colors[i],
            })
            .collect();

        // Build the target walk. For rule-backed modes we ask the upstream core
        // rule to resolve each step's cell, keeping ordering logic in one place.
        let targets = match mode {
            "color" => {
                let mut t = Vec::with_capacity(n);
                for color in [1u8, 2u8] {
                    let mut group: Vec<usize> = (0..n).filter(|&i| colors[i] == color).collect();
                    group.sort_by_key(|&i| values[i]);
                    t.extend(group.into_iter().map(|i| i as u32));
                }
                t
            }
            _ => {
                let rule: Box<dyn Rule> = match mode {
                    "reverse" => rule_from_id("desc"),
                    "oddeven" => rule_from_id("oddeven"),
                    _ => rule_from_id("asc"),
                };
                (0..n as u32)
                    .map(|p| rule.target(&grid, p).unwrap_or(0))
                    .collect()
            }
        };

        WasmGame {
            cells,
            targets,
            mode: mode.to_string(),
            size,
        }
    }

    /// Cell values in board order, as a JSON array string.
    pub fn values(&self) -> String {
        let arr: Vec<CellValue> = self.cells.iter().map(|c| c.value).collect();
        serde_json::to_string(&arr).unwrap_or_else(|_| "[]".to_string())
    }

    /// Cell color tags in board order (0 none / 1 red / 2 blue), JSON string.
    pub fn colors(&self) -> String {
        let arr: Vec<u8> = self.cells.iter().map(|c| c.color).collect();
        serde_json::to_string(&arr).unwrap_or_else(|_| "[]".to_string())
    }

    /// The target cell index for a given progress, or `u32::MAX` when done.
    #[wasm_bindgen(js_name = targetCell)]
    pub fn target_cell(&self, progress: u32) -> u32 {
        self.targets
            .get(progress as usize)
            .copied()
            .unwrap_or(u32::MAX)
    }

    /// The target value (number shown to the player) for a given progress.
    #[wasm_bindgen(js_name = targetValue)]
    pub fn target_value(&self, progress: u32) -> u32 {
        match self.targets.get(progress as usize) {
            Some(&cell) => self.cells[cell as usize].value as u32,
            None => 0,
        }
    }

    /// Color tag of the current target cell (color mode only).
    #[wasm_bindgen(js_name = targetColor)]
    pub fn target_color(&self, progress: u32) -> u8 {
        match self.targets.get(progress as usize) {
            Some(&cell) => self.cells[cell as usize].color,
            None => 0,
        }
    }

    /// Total number of cells to tap.
    pub fn total(&self) -> u32 {
        self.targets.len() as u32
    }

    /// Whether tapping `cell` at `progress` is correct.
    pub fn correct(&self, cell: u32, progress: u32) -> bool {
        self.targets.get(progress as usize).copied() == Some(cell)
    }

    /// Mode id of this run.
    pub fn mode(&self) -> String {
        self.mode.clone()
    }

    /// Grid side length.
    pub fn size(&self) -> u8 {
        self.size
    }
}

/// Mode ids the UI can use, as a JSON array string.
#[wasm_bindgen(js_name = supportedModes)]
pub fn supported_modes() -> String {
    serde_json::to_string(&MODES).unwrap_or_else(|_| "[]".to_string())
}

/// Engine version string, for cache-busting / diagnostics.
#[wasm_bindgen(js_name = engineVersion)]
pub fn engine_version() -> String {
    format!("rust-wasm/{}", env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(size: u8, mode: &str) -> WasmGame {
        WasmGame::new(size, mode, 12345)
    }

    #[test]
    fn values_are_a_full_permutation() {
        for size in [3u8, 4, 5, 6] {
            let g = game(size, "classic");
            let vals: Vec<u32> = serde_json::from_str(&g.values()).unwrap();
            let mut sorted = vals.clone();
            sorted.sort();
            let n = (size as u32) * (size as u32);
            assert_eq!(sorted, (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn targets_visit_every_cell_once_all_modes() {
        for mode in MODES {
            let g = game(5, mode);
            let mut seen = vec![false; g.total() as usize];
            for p in 0..g.total() {
                let cell = g.target_cell(p);
                assert!(cell < g.total(), "{mode}: target out of range");
                assert!(!seen[cell as usize], "{mode}: duplicate target {cell}");
                seen[cell as usize] = true;
            }
            assert!(seen.iter().all(|&s| s), "{mode}: not all cells targeted");
            assert_eq!(g.target_cell(g.total()), u32::MAX);
        }
    }

    #[test]
    fn classic_target_values_are_ascending() {
        let g = game(5, "classic");
        let got: Vec<u32> = (0..g.total()).map(|p| g.target_value(p)).collect();
        assert_eq!(got, (1..=25).collect::<Vec<_>>());
    }

    #[test]
    fn reverse_target_values_are_descending() {
        let g = game(5, "reverse");
        let got: Vec<u32> = (0..g.total()).map(|p| g.target_value(p)).collect();
        assert_eq!(got, (1..=25).rev().collect::<Vec<_>>());
    }

    #[test]
    fn oddeven_target_values_are_odds_then_evens() {
        let g = game(5, "oddeven");
        let got: Vec<u32> = (0..g.total()).map(|p| g.target_value(p)).collect();
        let expected: Vec<u32> = (1..=25).filter(|v| v % 2 == 1)
            .chain((1..=25).filter(|v| v % 2 == 0))
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn color_targets_are_red_then_blue_and_sorted_within_group() {
        let g = game(5, "color");
        let colors: Vec<u8> = serde_json::from_str(&g.colors()).unwrap();
        let mut last_color = 0u8;
        let mut last_value = 0u32;
        for p in 0..g.total() {
            let cell = g.target_cell(p);
            let c = colors[cell as usize];
            let v = g.target_value(p);
            assert!(c >= last_color, "color order broken");
            if c == last_color {
                assert!(v > last_value, "value order within group broken");
            }
            last_color = c;
            last_value = v;
        }
        assert!(colors.iter().any(|&c| c == 1));
        assert!(colors.iter().any(|&c| c == 2));
    }

    #[test]
    fn correct_matches_target_cell() {
        let g = game(4, "classic");
        for p in 0..g.total() {
            let cell = g.target_cell(p);
            assert!(g.correct(cell, p));
            let wrong = (cell + 1) % g.total();
            assert!(!g.correct(wrong, p));
        }
    }
}
