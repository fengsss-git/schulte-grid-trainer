//! Versioned persistence.
//!
//! The on-disk format is JSON with an explicit `schemaVersion`. Every read goes
//! through [`migrate`], so adding a field in a future build cannot corrupt an
//! existing user's history — the old payload is upgraded, not rejected.
//!
//! Why JSON and not SQLite: the whole dataset is a few KB (a personal best plus
//! the last N runs), so a single atomic file rewrite is simpler, has no native
//! dependency, and is trivially inspectable when a user reports a bug. SQLite
//! becomes worth it only at thousands of records, which this app never reaches.
//!
//! The module is I/O-free: it parses and serialises `&str`/`String`. Writing to
//! disk is the host's job, which keeps the core testable everywhere and lets
//! Android use its own file APIs.

use serde::{Deserialize, Serialize};

use crate::clock::Micros;

/// Current schema version. Bump this whenever the shape changes.
pub const SCHEMA_VERSION: u32 = 2;

/// How many runs to retain. Older entries are dropped on save.
pub const MAX_HISTORY: usize = 50;

/// One completed run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Record {
    /// Rule id (see [`crate::rule::RULE_IDS`]).
    pub rule_id: String,
    /// Grid side length.
    pub size: u8,
    /// Mistakes made.
    pub errors: u32,
    /// Total time in microseconds.
    pub elapsed_micros: Micros,
    /// Wall-clock time the run finished, epoch milliseconds.
    ///
    /// Zero for records migrated from v1, which had no timestamp — those runs
    /// are simply excluded from "today" statistics rather than being guessed at.
    #[serde(default)]
    pub recorded_at_ms: u64,
    /// Cumulative elapsed micros at each correct tap, in tap order.
    #[serde(default)]
    pub step_micros: Vec<u32>,
    /// Cell index of each correct tap, in tap order (for replay).
    #[serde(default)]
    pub tap_order: Vec<u16>,
    /// Board scramble strength in effect for this run.
    ///
    /// Empty for records written before this field existed. Such records are
    /// counted under *every* strength rather than being dropped: they are real
    /// runs, and hiding them would make the history look shorter than it is.
    #[serde(default)]
    pub shuffle_id: String,
}

impl Record {
    /// Average microseconds per cell. `None` for an impossible size.
    pub fn average_micros(&self) -> Option<Micros> {
        let cells = (self.size as u64).checked_mul(self.size as u64)?;
        if cells == 0 {
            return None;
        }
        Some(self.elapsed_micros / cells)
    }

    /// Display-friendly duration.
    pub fn display(&self) -> crate::clock::ElapsedDisplay {
        crate::clock::ElapsedDisplay::from_micros(self.elapsed_micros)
    }
}

/// A single best-result entry, keyed by `(rule, size)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Best {
    /// Rule id.
    pub rule_id: String,
    /// Grid side length.
    pub size: u8,
    /// Fastest recorded time.
    pub elapsed_micros: Micros,
    /// Errors on that run.
    pub errors: u32,
}

/// The whole persisted document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Store {
    /// Schema version of this payload.
    pub schema_version: u32,
    /// Personal bests, keyed by `(rule_id, size)`.
    pub bests: Vec<Best>,
    /// Recent runs, newest first.
    pub history: Vec<Record>,
    /// Optional user-chosen settings that must survive reinstall-free updates.
    #[serde(default)]
    pub prefs: Prefs,
}

/// User preferences persisted alongside results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Prefs {
    /// Last chosen grid size.
    pub size: u8,
    /// Last chosen rule id.
    pub rule_id: String,
    /// Haptics enabled.
    pub haptics: bool,
    /// Sound enabled.
    pub sound: bool,
    /// Follow system dark mode.
    pub follow_system_theme: bool,
}

impl Default for Prefs {
    fn default() -> Self {
        Self {
            size: 5,
            rule_id: "asc".to_string(),
            haptics: true,
            sound: true,
            follow_system_theme: true,
        }
    }
}

impl Default for Store {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            bests: Vec::new(),
            history: Vec::new(),
            prefs: Prefs::default(),
        }
    }
}

/// Aggregated statistics for the result screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stats {
    /// Runs finished within the day window for this `(rule, size)`.
    pub today_count: u32,
    /// Fastest run within the day window.
    pub today_best: Option<Micros>,
    /// Mean time within the day window.
    pub today_avg: Option<Micros>,
    /// All-time best for this `(rule, size)`.
    pub all_best: Option<Micros>,
    /// Runs stored in total, across every rule and size.
    pub total_runs: u32,
}

/// Errors from [`Store::from_json`]. Deliberately coarse: the host only needs
/// "use defaults" versus "the file is fine".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreError {
    /// Not valid JSON, or the shape does not match.
    Malformed,
    /// Written by a newer build; refusing to guess.
    FutureVersion(u32),
}

impl Store {
    /// Parse a stored document, migrating older versions.
    ///
    /// A missing/zero `schemaVersion` is treated as v0 and migrated, which
    /// covers the case of a hand-edited file.
    pub fn from_json(raw: &str) -> Result<Self, StoreError> {
        // Parse as a generic value first so we can read the version before
        // committing to a concrete shape.
        let value: serde_json::Value =
            serde_json::from_str(raw).map_err(|_| StoreError::Malformed)?;
        let version = value
            .get("schemaVersion")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            .min(u32::MAX as u64) as u32;

        if version > SCHEMA_VERSION {
            return Err(StoreError::FutureVersion(version));
        }

        let migrated = migrate(value, version)?;
        serde_json::from_value(migrated).map_err(|_| StoreError::Malformed)
    }

    /// Serialise to JSON.
    pub fn to_json(&self) -> String {
        // Serialisation of a plain struct cannot fail; fall back to an empty
        // document rather than panicking at the FFI boundary.
        serde_json::to_string(self).unwrap_or_else(|_| {
            serde_json::to_string(&Store::default()).unwrap_or_else(|_| "{}".to_string())
        })
    }

    /// Load, or fall back to defaults when the payload is unusable.
    ///
    /// The host should prefer this: a corrupt save file must never stop the
    /// app from opening.
    pub fn from_json_or_default(raw: &str) -> Self {
        Self::from_json(raw).unwrap_or_default()
    }

    /// Record a finished run, updating history and bests.
    ///
    /// Returns `true` if this run set a new personal best for its
    /// `(rule, size)` pair.
    pub fn record(&mut self, rec: Record) -> bool {
        let is_best = self.update_best(&rec);
        self.history.insert(0, rec);
        if self.history.len() > MAX_HISTORY {
            self.history.truncate(MAX_HISTORY);
        }
        is_best
    }

    /// Fold a run into the personal-best table without touching history.
    ///
    /// Shared by [`Self::record`] and by CSV import, where history is merged in
    /// one sorted pass but bests must still be updated per run.
    fn update_best(&mut self, rec: &Record) -> bool {
        match self
            .bests
            .iter_mut()
            .find(|b| b.rule_id == rec.rule_id && b.size == rec.size)
        {
            Some(best) => {
                if rec.elapsed_micros < best.elapsed_micros {
                    best.elapsed_micros = rec.elapsed_micros;
                    best.errors = rec.errors;
                    true
                } else {
                    false
                }
            }
            None => {
                self.bests.push(Best {
                    rule_id: rec.rule_id.clone(),
                    size: rec.size,
                    elapsed_micros: rec.elapsed_micros,
                    errors: rec.errors,
                });
                true
            }
        }
    }

    /// Best time for a `(rule, size)` pair.
    pub fn best_for(&self, rule_id: &str, size: u8) -> Option<&Best> {
        self.bests
            .iter()
            .find(|b| b.rule_id == rule_id && b.size == size)
    }

    /// Aggregate statistics for one `(rule, size, strength)` triple plus a day
    /// window.
    ///
    /// `shuffle_id` narrows to a single scramble strength, because an "easy"
    /// board is a different task from a fully shuffled one and averaging the two
    /// together makes the number meaningless. Pass `""` to ignore the strength —
    /// that is what records written before the field existed carry, and they are
    /// deliberately counted under every strength rather than being dropped.
    ///
    /// `day_start_ms..day_end_ms` is a half-open wall-clock window supplied by
    /// the host, because "today" depends on the user's timezone and DST — facts
    /// the core deliberately does not know about.
    pub fn stats_for(
        &self,
        rule_id: &str,
        size: u8,
        shuffle_id: &str,
        day_start_ms: u64,
        day_end_ms: u64,
    ) -> Stats {
        let strength_matches = |r: &&Record| {
            shuffle_id.is_empty() || r.shuffle_id.is_empty() || r.shuffle_id == shuffle_id
        };
        self.stats_filtered(rule_id, size, day_start_ms, day_end_ms, &strength_matches)
    }

    /// Statistics for one `(rule, size)` pair, ignoring scramble strength.
    /// Kept for callers that predate the strength split.
    pub fn stats(&self, rule_id: &str, size: u8, day_start_ms: u64, day_end_ms: u64) -> Stats {
        // A zero timestamp means "migrated from v1, unknown". Such a record
        // must not be attributed to any day — counting it would silently
        // inflate "today" for anyone upgrading.
        self.stats_filtered(rule_id, size, day_start_ms, day_end_ms, &|_| true)
    }

    fn stats_filtered(
        &self,
        rule_id: &str,
        size: u8,
        day_start_ms: u64,
        day_end_ms: u64,
        extra: &dyn Fn(&&Record) -> bool,
    ) -> Stats {
        let in_day = |r: &&Record| {
            r.recorded_at_ms > 0
                && r.recorded_at_ms >= day_start_ms
                && r.recorded_at_ms < day_end_ms
        };

        let today: Vec<&Record> = self
            .history
            .iter()
            .filter(|r| r.rule_id == rule_id && r.size == size)
            .filter(in_day)
            .filter(extra)
            .collect();

        let today_count = today.len() as u32;
        let today_best = today.iter().map(|r| r.elapsed_micros).min();
        let today_avg = if today.is_empty() {
            None
        } else {
            // Saturating add: a hostile import could otherwise push the sum
            // past u64 (panic in debug, wrong average in release).
            let sum = today
                .iter()
                .fold(0u64, |acc, r| acc.saturating_add(r.elapsed_micros));
            Some(sum / today_count as u64)
        };

        let all_best = self
            .bests
            .iter()
            .find(|b| b.rule_id == rule_id && b.size == size)
            .map(|b| b.elapsed_micros);

        Stats {
            today_count,
            today_best,
            today_avg,
            all_best,
            total_runs: self.history.len() as u32,
        }
    }

    /// 导出全部成绩为 CSV。
    ///
    /// 放在这里而不是 Kotlin：导出格式同样是 schema 的一部分，两边各写一份
    /// 迟早不一致。时间戳保持 epoch 毫秒（机器可读），本地化展示交给宿主。
    ///
    /// 行序是**按时间正序**（最早在前）。`history` 内部是最新在前，这里反过来，
    /// 因为表格从上往下读应当是时间推进的方向。
    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "ruleId,size,errors,elapsedMicros,elapsedSeconds,recordedAtMs,shuffleId\n",
        );
        for r in self.history.iter().rev() {
            out.push_str(&csv_field(&r.rule_id));
            out.push(',');
            out.push_str(&r.size.to_string());
            out.push(',');
            out.push_str(&r.errors.to_string());
            out.push(',');
            out.push_str(&r.elapsed_micros.to_string());
            out.push(',');
            // 秒，保留三位小数，方便直接丢进表格。
            out.push_str(&format!("{:.3}", r.elapsed_micros as f64 / 1_000_000.0));
            out.push(',');
            out.push_str(&r.recorded_at_ms.to_string());
            out.push(',');
            out.push_str(&csv_field(&r.shuffle_id));
            out.push('\n');
        }
        out
    }

    /// Import runs from CSV text, merging them into this store.
    ///
    /// Used by the history-import UI. The parser is deliberately forgiving:
    /// a file exported by an older/newer build, hand-edited in a spreadsheet, or
    /// produced by a different app all have to work, because the user cannot be
    /// expected to know the schema. Rules:
    ///
    ///   * The header row is optional; if the first row does not parse as a
    ///     record it is skipped.
    ///   * Columns are matched **by name** when a header is present, so extra
    ///     columns and reordered columns are both fine. Without a header the
    ///     documented column order is assumed.
    ///   * `elapsedSeconds` is accepted as an alternative to `elapsedMicros`,
    ///     because a spreadsheet user will happily delete the micros column.
    ///   * Rows that cannot be parsed are counted and skipped, never fatal.
    ///   * Duplicates are rejected: same `(ruleId, size, recordedAtMs,
    ///     elapsedMicros)` is treated as the same run, so importing the same
    ///     file twice does not double the history.
    ///
    /// Returns a summary so the UI can tell the user what actually happened
    /// instead of a bare "imported".
    pub fn import_csv(&mut self, raw: &str) -> ImportSummary {
        let mut summary = ImportSummary::default();

        let rows = parse_csv_rows(raw);
        if rows.is_empty() {
            return summary;
        }

        // Decide whether row 0 is a header, and build the column index map.
        let header = &rows[0];
        let has_header = header.iter().any(|c| {
            let c = c.trim().to_ascii_lowercase();
            c == "ruleid" || c == "size" || c == "elapsedmicros" || c == "elapsedseconds"
        });
        let col = if has_header {
            ColumnMap::from_header(header)
        } else {
            ColumnMap::positional()
        };
        let body = if has_header { &rows[1..] } else { &rows[..] };

        let existing: Vec<(String, u8, u64, Micros)> = self
            .history
            .iter()
            .map(|r| {
                (
                    r.rule_id.clone(),
                    r.size,
                    r.recorded_at_ms,
                    r.elapsed_micros,
                )
            })
            .collect();

        // Collect first, then sort, then insert: `record()` pushes to the front,
        // so importing newest-last would leave the history in reverse order.
        let mut parsed: Vec<Record> = Vec::new();
        for row in body {
            if row.iter().all(|c| c.trim().is_empty()) {
                continue;
            }
            summary.rows += 1;
            let Some(rec) = col.parse_row(row) else {
                summary.skipped += 1;
                continue;
            };
            let key = (
                rec.rule_id.clone(),
                rec.size,
                rec.recorded_at_ms,
                rec.elapsed_micros,
            );
            if existing.contains(&key)
                || parsed.iter().any(|p| {
                    p.rule_id == key.0
                        && p.size == key.1
                        && p.recorded_at_ms == key.2
                        && p.elapsed_micros == key.3
                })
            {
                summary.duplicates += 1;
                continue;
            }
            parsed.push(rec);
        }

        let wanted = parsed.len();

        // Update personal bests from every imported run, even ones that will be
        // evicted from the 50-entry history — a best is a lasting fact, not a
        // sliding-window statistic.
        for rec in &parsed {
            self.update_best(rec);
        }

        // Sort newest-first, then append to the existing history and do a single
        // stable merge sort + truncate. Inserting one-by-one via `record()` would
        // leave imported records in front of newer existing ones and truncate
        // the wrong end of the list.
        let existing_count = self.history.len();
        self.history.extend(parsed);
        self.history
            .sort_by_key(|r| std::cmp::Reverse(r.recorded_at_ms));
        if self.history.len() > MAX_HISTORY {
            self.history.truncate(MAX_HISTORY);
        }
        summary.imported = wanted;

        // Report every record that did not survive the merge: an import of 40
        // runs into a 30-run history keeps only 50, so 20 are gone. Comparing
        // only `wanted` against the final length hid those evicted existing
        // runs and lied to the user.
        let survived = existing_count + wanted;
        if survived > self.history.len() {
            summary.dropped = survived - self.history.len();
        }
        summary
    }

    /// Drop all results, keeping preferences.
    pub fn clear_results(&mut self) {
        self.bests.clear();
        self.history.clear();
    }
}

/// Outcome of [`Store::import_csv`], for user-facing feedback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImportSummary {
    /// Data rows examined (header excluded).
    pub rows: usize,
    /// Rows that became records.
    pub imported: usize,
    /// Rows already present, so not imported again.
    pub duplicates: usize,
    /// Rows that could not be parsed.
    pub skipped: usize,
    /// Imported rows pushed out again by the history cap.
    ///
    /// Non-zero only for large imports: the store keeps the newest
    /// [`MAX_HISTORY`] runs, so importing more than that evicts the oldest.
    pub dropped: usize,
}

impl ImportSummary {
    /// One-line description for the UI.
    pub fn describe(&self) -> String {
        if self.rows == 0 {
            return "文件里没有可读的记录".to_string();
        }
        let mut parts = vec![format!("导入 {}", self.imported)];
        if self.duplicates > 0 {
            parts.push(format!("重复 {}", self.duplicates));
        }
        if self.skipped > 0 {
            parts.push(format!("跳过 {}", self.skipped));
        }
        if self.dropped > 0 {
            parts.push(format!("超出上限舍弃 {}", self.dropped));
        }
        parts.join(" · ")
    }
}

/// Where each known column lives inside a row.
struct ColumnMap {
    rule: usize,
    size: usize,
    errors: usize,
    micros: Option<usize>,
    seconds: Option<usize>,
    recorded_at: usize,
    /// Optional: absent in files exported before scramble strength was recorded.
    shuffle: Option<usize>,
}

impl ColumnMap {
    /// Documented column order, used when the file has no header row.
    fn positional() -> Self {
        Self {
            rule: 0,
            size: 1,
            errors: 2,
            micros: Some(3),
            seconds: Some(4),
            recorded_at: 5,
            shuffle: None,
        }
    }

    /// Match by header name, case-insensitively, ignoring spaces/underscores.
    fn from_header(header: &[String]) -> Self {
        let find = |names: &[&str]| -> Option<usize> {
            header.iter().position(|cell| {
                let norm: String = cell
                    .trim()
                    .to_ascii_lowercase()
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .collect();
                names.iter().any(|n| norm == *n)
            })
        };
        Self {
            rule: find(&["ruleid", "rule"]).unwrap_or(0),
            size: find(&["size", "grid", "gridsize"]).unwrap_or(1),
            errors: find(&["errors", "mistakes", "error"]).unwrap_or(2),
            micros: find(&["elapsedmicros", "micros"]),
            seconds: find(&["elapsedseconds", "seconds", "elapsed"]),
            recorded_at: find(&["recordedatms", "recordedat", "timestamp", "time"]).unwrap_or(5),
            shuffle: find(&["shuffleid", "shuffle", "scramble"]),
        }
    }

    fn cell(row: &[String], idx: usize) -> &str {
        row.get(idx).map(|s| s.trim()).unwrap_or("")
    }

    /// Parse one row. `None` means "not a usable record".
    fn parse_row(&self, row: &[String]) -> Option<Record> {
        let rule_id = Self::cell(row, self.rule);
        let rule_id = if rule_id.is_empty() { "asc" } else { rule_id };
        // Unknown rule ids are kept as-is: `rule_from_id` already falls back to
        // ascending at play time, and rewriting the id here would silently
        // re-label imported data.
        let size: u8 = Self::cell(row, self.size).parse().ok()?;
        if !(crate::grid::MIN_SIZE..=crate::grid::MAX_SIZE).contains(&size) {
            return None;
        }
        let errors: u32 = Self::cell(row, self.errors).parse().unwrap_or(0);

        // Prefer micros; fall back to seconds. A spreadsheet round-trip often
        // loses the micros column but keeps the human-readable one.
        let elapsed_micros: Micros = if let Some(idx) = self.micros {
            match Self::cell(row, idx).parse::<u64>() {
                Ok(v) => v,
                Err(_) => self.parse_seconds(row)?,
            }
        } else {
            self.parse_seconds(row)?
        };
        if elapsed_micros == 0 {
            return None;
        }

        let recorded_at_ms: u64 = Self::cell(row, self.recorded_at).parse().unwrap_or(0);

        Some(Record {
            rule_id: rule_id.to_string(),
            size,
            errors,
            elapsed_micros,
            recorded_at_ms,
            step_micros: Vec::new(),
            tap_order: Vec::new(),
            shuffle_id: self
                .shuffle
                .map(|i| Self::cell(row, i).to_string())
                .unwrap_or_default(),
        })
    }

    fn parse_seconds(&self, row: &[String]) -> Option<Micros> {
        let idx = self.seconds?;
        let secs: f64 = Self::cell(row, idx).parse().ok()?;
        if !secs.is_finite() || secs <= 0.0 {
            return None;
        }
        let micros = (secs * 1_000_000.0).round();
        // f64 -> u64 saturates in Rust; without an upper bound a value like
        // "1e300" becomes u64::MAX and permanently poisons bests and stats.
        if micros >= Micros::MAX as f64 {
            return None;
        }
        Some(micros as Micros)
    }
}

/// Split CSV text into rows of fields, honouring quoted fields.
///
/// Hand-rolled rather than pulling a `csv` dependency: the format we emit is a
/// strict subset (RFC 4180 without embedded newlines in unquoted fields), and
/// the core crate stays dependency-light by design.
fn parse_csv_rows(raw: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = raw.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            }
            '"' if field.is_empty() => in_quotes = true,
            ',' if !in_quotes => row.push(std::mem::take(&mut field)),
            '\r' if !in_quotes => {}
            '\n' if !in_quotes => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            _ => field.push(c),
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

/// CSV 字段转义：含逗号/引号/换行时用双引号包裹，内部引号翻倍。
fn csv_field(raw: &str) -> String {
    if raw.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", raw.replace('"', "\"\""))
    } else {
        raw.to_string()
    }
}

/// Upgrade a parsed document to [`SCHEMA_VERSION`].
///
/// Each arm is written as an explicit step so the migration history stays
/// readable as the schema grows.
fn migrate(mut value: serde_json::Value, from: u32) -> Result<serde_json::Value, StoreError> {
    let obj = value.as_object_mut().ok_or(StoreError::Malformed)?;

    // v1 -> v2: records gained `recordedAtMs`, `stepMicros` and `tapOrder`.
    // `#[serde(default)]` fills them in, so no structural rewrite is needed;
    // this arm exists to document the change and to keep old payloads loadable.
    if from < 2 {
        // Nothing to move: the fields are additive and defaulted.
    }

    // v0 -> v1: `prefs` did not exist; `bests` used snake_case keys.
    if from < 1 {
        if !obj.contains_key("prefs") {
            obj.insert(
                "prefs".to_string(),
                serde_json::to_value(Prefs::default()).map_err(|_| StoreError::Malformed)?,
            );
        }
        if !obj.contains_key("bests") {
            obj.insert("bests".to_string(), serde_json::Value::Array(Vec::new()));
        }
        if !obj.contains_key("history") {
            obj.insert("history".to_string(), serde_json::Value::Array(Vec::new()));
        }
    }

    obj.insert(
        "schemaVersion".to_string(),
        serde_json::Value::from(SCHEMA_VERSION),
    );
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(rule: &str, size: u8, micros: Micros, errors: u32) -> Record {
        Record {
            rule_id: rule.to_string(),
            size,
            errors,
            elapsed_micros: micros,
            recorded_at_ms: 0,
            step_micros: Vec::new(),
            tap_order: Vec::new(),
            shuffle_id: String::new(),
        }
    }

    fn rec_at(rule: &str, size: u8, micros: Micros, at_ms: u64) -> Record {
        Record {
            recorded_at_ms: at_ms,
            ..rec(rule, size, micros, 0)
        }
    }

    #[test]
    fn round_trips_through_json() {
        let mut s = Store::default();
        s.record(rec("asc", 5, 30_000_000, 2));
        s.prefs.size = 7;
        let json = s.to_json();
        let back = Store::from_json(&json).unwrap();
        assert_eq!(s, back);
    }

    #[test]
    fn empty_document_is_valid() {
        let s = Store::from_json(&Store::default().to_json()).unwrap();
        assert_eq!(s, Store::default());
    }

    #[test]
    fn malformed_json_is_rejected() {
        assert_eq!(Store::from_json("{"), Err(StoreError::Malformed));
        assert_eq!(Store::from_json("null"), Err(StoreError::Malformed));
        assert_eq!(Store::from_json("[]"), Err(StoreError::Malformed));
        assert_eq!(
            Store::from_json(r#"{"schemaVersion":1,"bests":"nope"}"#),
            Err(StoreError::Malformed)
        );
    }

    #[test]
    fn corrupt_payload_falls_back_to_default_instead_of_panicking() {
        let s = Store::from_json_or_default("<<<not json>>>");
        assert_eq!(s, Store::default());
    }

    #[test]
    fn future_version_is_refused() {
        let json = r#"{"schemaVersion":999,"bests":[],"history":[]}"#;
        assert_eq!(Store::from_json(json), Err(StoreError::FutureVersion(999)));
    }

    #[test]
    fn v0_document_is_migrated() {
        // A pre-versioning file: no schemaVersion, no prefs.
        let json = r#"{"bests":[],"history":[]}"#;
        let s = Store::from_json(json).expect("v0 must migrate");
        assert_eq!(s.schema_version, SCHEMA_VERSION);
        assert_eq!(s.prefs, Prefs::default());
    }

    #[test]
    fn v0_document_with_results_migrates_without_data_loss() {
        let json = r#"{
            "bests":[{"ruleId":"asc","size":5,"elapsedMicros":30000000,"errors":1}],
            "history":[{"ruleId":"asc","size":5,"errors":1,"elapsedMicros":30000000}]
        }"#;
        let s = Store::from_json(json).unwrap();
        assert_eq!(s.bests.len(), 1);
        assert_eq!(s.history.len(), 1);
        assert_eq!(s.bests[0].elapsed_micros, 30_000_000);
    }

    #[test]
    fn unknown_fields_are_ignored_for_forward_compatibility() {
        // A future build added "streak"; this build must still load it.
        let json = r#"{"schemaVersion":1,"bests":[],"history":[],"streak":42}"#;
        assert!(Store::from_json(json).is_ok());
    }

    #[test]
    fn missing_optional_fields_use_defaults() {
        let json = r#"{"schemaVersion":1,"bests":[],"history":[]}"#;
        let s = Store::from_json(json).unwrap();
        assert_eq!(s.prefs, Prefs::default());
    }

    #[test]
    fn first_record_is_always_a_best() {
        let mut s = Store::default();
        assert!(s.record(rec("asc", 5, 30_000_000, 0)));
        assert_eq!(s.best_for("asc", 5).unwrap().elapsed_micros, 30_000_000);
    }

    #[test]
    fn faster_run_updates_the_best() {
        let mut s = Store::default();
        s.record(rec("asc", 5, 30_000_000, 0));
        assert!(s.record(rec("asc", 5, 20_000_000, 3)));
        let best = s.best_for("asc", 5).unwrap();
        assert_eq!(best.elapsed_micros, 20_000_000);
        assert_eq!(best.errors, 3);
    }

    #[test]
    fn slower_run_keeps_the_best_but_still_logs_history() {
        let mut s = Store::default();
        s.record(rec("asc", 5, 20_000_000, 0));
        assert!(!s.record(rec("asc", 5, 30_000_000, 0)));
        assert_eq!(s.best_for("asc", 5).unwrap().elapsed_micros, 20_000_000);
        assert_eq!(s.history.len(), 2);
        assert_eq!(s.history[0].elapsed_micros, 30_000_000, "newest first");
    }

    #[test]
    fn bests_are_tracked_per_rule_and_size() {
        let mut s = Store::default();
        s.record(rec("asc", 5, 30_000_000, 0));
        s.record(rec("desc", 5, 20_000_000, 0));
        s.record(rec("asc", 7, 60_000_000, 0));
        assert_eq!(s.bests.len(), 3);
        assert_eq!(s.best_for("asc", 5).unwrap().elapsed_micros, 30_000_000);
        assert_eq!(s.best_for("desc", 5).unwrap().elapsed_micros, 20_000_000);
        assert_eq!(s.best_for("asc", 7).unwrap().elapsed_micros, 60_000_000);
        assert!(s.best_for("desc", 7).is_none());
    }

    #[test]
    fn history_is_capped() {
        let mut s = Store::default();
        for i in 0..(MAX_HISTORY + 20) {
            s.record(rec("asc", 5, 10_000_000 + i as u64, 0));
        }
        assert_eq!(s.history.len(), MAX_HISTORY);
    }

    #[test]
    fn clear_results_keeps_preferences() {
        let mut s = Store::default();
        s.record(rec("asc", 5, 30_000_000, 0));
        s.prefs.size = 6;
        s.clear_results();
        assert!(s.bests.is_empty());
        assert!(s.history.is_empty());
        assert_eq!(s.prefs.size, 6, "prefs must survive a results reset");
    }

    #[test]
    fn average_handles_degenerate_sizes() {
        assert_eq!(
            rec("asc", 5, 25_000_000, 0).average_micros(),
            Some(1_000_000)
        );
        // size 0 would divide by zero; must return None, not panic.
        assert_eq!(rec("asc", 0, 100, 0).average_micros(), None);
    }

    #[test]
    fn corrupt_file_does_not_lose_the_ability_to_save() {
        // Simulates: read fails -> defaults -> write works again.
        let mut s = Store::from_json_or_default("garbage");
        s.record(rec("asc", 3, 5_000_000, 0));
        let json = s.to_json();
        assert!(Store::from_json(&json).is_ok());
    }

    #[test]
    fn stats_count_only_the_requested_rule_and_size() {
        let mut s = Store::default();
        s.record(rec_at("asc", 5, 30_000_000, 1_000));
        s.record(rec_at("asc", 5, 20_000_000, 2_000));
        s.record(rec_at("desc", 5, 10_000_000, 3_000));
        s.record(rec_at("asc", 7, 40_000_000, 4_000));

        let st = s.stats("asc", 5, 0, 10_000);
        assert_eq!(st.today_count, 2);
        assert_eq!(st.today_best, Some(20_000_000));
        assert_eq!(st.today_avg, Some(25_000_000));
        assert_eq!(st.all_best, Some(20_000_000));
        assert_eq!(st.total_runs, 4, "total counts every rule and size");
    }

    #[test]
    fn stats_separate_the_scramble_strengths() {
        // An "easy" board and a fully shuffled one are different tasks; their
        // times must never be averaged together.
        let mut s = Store::default();
        s.record(Record {
            shuffle_id: "normal".into(),
            ..rec_at("asc", 5, 10_000_000, 1_000)
        });
        s.record(Record {
            shuffle_id: "normal".into(),
            ..rec_at("asc", 5, 20_000_000, 2_000)
        });
        s.record(Record {
            shuffle_id: "easy".into(),
            ..rec_at("asc", 5, 40_000_000, 3_000)
        });

        let normal = s.stats_for("asc", 5, "normal", 0, 10_000);
        assert_eq!(normal.today_count, 2);
        assert_eq!(normal.today_best, Some(10_000_000));
        assert_eq!(normal.today_avg, Some(15_000_000));

        let easy = s.stats_for("asc", 5, "easy", 0, 10_000);
        assert_eq!(easy.today_count, 1);
        assert_eq!(easy.today_avg, Some(40_000_000));

        // Passing "" ignores the strength and sees everything.
        let all = s.stats_for("asc", 5, "", 0, 10_000);
        assert_eq!(all.today_count, 3);
    }

    #[test]
    fn legacy_records_count_under_every_strength() {
        // Records written before `shuffle_id` existed carry "". They are real
        // runs — dropping them would silently shorten the history.
        let mut s = Store::default();
        s.record(rec_at("asc", 5, 30_000_000, 1_000));
        for strength in ["normal", "easy"] {
            let st = s.stats_for("asc", 5, strength, 0, 10_000);
            assert_eq!(st.today_count, 1, "legacy run missing from {strength}");
        }
    }

    #[test]
    fn stats_respect_the_day_window_half_open() {
        let mut s = Store::default();
        s.record(rec_at("asc", 5, 10_000_000, 999)); // just before the window
        s.record(rec_at("asc", 5, 20_000_000, 1_000)); // first instant inside
        s.record(rec_at("asc", 5, 30_000_000, 2_000)); // last instant inside
        s.record(rec_at("asc", 5, 40_000_000, 2_001)); // just after

        let st = s.stats("asc", 5, 1_000, 2_001);
        assert_eq!(st.today_count, 2);
        assert_eq!(st.today_best, Some(20_000_000));
    }

    #[test]
    fn stats_on_an_empty_store_are_all_none() {
        let st = Store::default().stats("asc", 5, 0, u64::MAX);
        assert_eq!(st.today_count, 0);
        assert_eq!(st.today_best, None);
        assert_eq!(st.today_avg, None);
        assert_eq!(st.all_best, None);
    }

    #[test]
    fn v1_records_load_without_timestamps() {
        // A v1 payload has no recordedAtMs / stepMicros / tapOrder.
        let json = r#"{"schemaVersion":1,"bests":[],"history":[
            {"ruleId":"asc","size":5,"errors":1,"elapsedMicros":30000000}]}"#;
        let s = Store::from_json(json).expect("v1 must migrate");
        assert_eq!(s.schema_version, SCHEMA_VERSION);
        assert_eq!(s.history[0].recorded_at_ms, 0);
        assert!(s.history[0].step_micros.is_empty());
        // Old runs must not be counted as "today".
        assert_eq!(s.stats("asc", 5, 0, u64::MAX).today_count, 0);
    }

    #[test]
    fn per_step_timing_round_trips() {
        let mut s = Store::default();
        let mut r = rec("asc", 3, 900_000, 0);
        r.recorded_at_ms = 1_700_000_000_000;
        r.step_micros = vec![100_000, 200_000, 300_000];
        r.tap_order = vec![4, 0, 8];
        s.record(r);
        let back = Store::from_json(&s.to_json()).unwrap();
        assert_eq!(back.history[0].step_micros, vec![100_000, 200_000, 300_000]);
        assert_eq!(back.history[0].tap_order, vec![4, 0, 8]);
        assert_eq!(back.history[0].recorded_at_ms, 1_700_000_000_000);
    }

    #[test]
    fn csv_has_a_header_and_one_row_per_run() {
        let mut s = Store::default();
        s.record(rec_at("asc", 5, 21_712_000, 1_700_000_000_000));
        s.record(rec_at("desc", 3, 5_000_000, 1_700_000_001_000));
        let csv = s.to_csv();
        let lines: Vec<&str> = csv.trim_end().split('\n').collect();
        assert_eq!(lines.len(), 3, "header + 2 rows");
        assert_eq!(
            lines[0],
            "ruleId,size,errors,elapsedMicros,elapsedSeconds,recordedAtMs,shuffleId"
        );
        // `shuffleId` is empty here because `rec_at` builds a legacy-shaped
        // record; the column still has to be present so a round trip preserves it.
        assert_eq!(lines[1], "asc,5,0,21712000,21.712,1700000000000,");
        assert_eq!(lines[2], "desc,3,0,5000000,5.000,1700000001000,");
    }

    #[test]
    fn csv_of_an_empty_store_is_just_the_header() {
        let csv = Store::default().to_csv();
        assert_eq!(csv.trim_end().lines().count(), 1);
    }

    #[test]
    fn csv_escapes_hostile_rule_ids() {
        assert_eq!(csv_field("plain"), "plain");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("q\"q"), "\"q\"\"q\"");
        assert_eq!(csv_field("line\nbreak"), "\"line\nbreak\"");
    }

    // --- import ------------------------------------------------------------

    #[test]
    fn import_round_trips_an_export() {
        let mut a = Store::default();
        a.record(rec_at("asc", 5, 9_000_000, 1_000));
        a.record(rec_at("desc", 4, 7_500_000, 2_000));
        let csv = a.to_csv();

        let mut b = Store::default();
        let summary = b.import_csv(&csv);
        assert_eq!(summary.imported, 2, "{summary:?}");
        assert_eq!(summary.skipped, 0);
        assert_eq!(summary.duplicates, 0);
        assert_eq!(b.history.len(), 2);
        // Newest first, matching how a freshly recorded store orders history.
        assert_eq!(b.history[0].recorded_at_ms, 2_000);
        assert_eq!(b.history[1].recorded_at_ms, 1_000);
    }

    #[test]
    fn importing_the_same_file_twice_adds_nothing() {
        let mut a = Store::default();
        a.record(rec_at("asc", 5, 9_000_000, 1_000));
        let csv = a.to_csv();

        let mut b = Store::default();
        b.import_csv(&csv);
        let again = b.import_csv(&csv);
        assert_eq!(again.imported, 0);
        assert_eq!(again.duplicates, 1);
        assert_eq!(b.history.len(), 1);
    }

    #[test]
    fn csv_round_trip_preserves_the_scramble_strength() {
        // Without this column an export/import cycle would silently flatten
        // "easy" runs into "normal" ones and corrupt the per-strength averages.
        let mut s = Store::default();
        s.record(Record {
            shuffle_id: "easy".into(),
            ..rec_at("asc", 5, 10_000_000, 1_700_000_000_000)
        });
        let csv = s.to_csv();
        assert!(csv.contains("easy"), "strength missing from export: {csv}");

        let mut back = Store::default();
        back.import_csv(&csv);
        let st = back.stats_for("asc", 5, "easy", 0, u64::MAX);
        assert_eq!(st.today_count, 1, "easy run lost in the round trip");
        assert_eq!(
            back.stats_for("asc", 5, "normal", 0, u64::MAX).today_count,
            0
        );
    }

    #[test]
    fn import_accepts_a_headerless_file() {
        let mut s = Store::default();
        let summary = s.import_csv("asc,5,0,9000000,9.000,1000\n");
        assert_eq!(summary.imported, 1, "{summary:?}");
        assert_eq!(s.history[0].rule_id, "asc");
        assert_eq!(s.history[0].size, 5);
        assert_eq!(s.history[0].elapsed_micros, 9_000_000);
    }

    #[test]
    fn import_matches_columns_by_name_not_position() {
        // Reordered plus an extra column: what a spreadsheet user produces.
        let csv = "recordedAtMs,note,elapsedSeconds,size,errors,ruleId\n\
                   5000,hello,8.5,4,1,desc\n";
        let mut s = Store::default();
        let summary = s.import_csv(csv);
        assert_eq!(summary.imported, 1, "{summary:?}");
        let r = &s.history[0];
        assert_eq!(r.rule_id, "desc");
        assert_eq!(r.size, 4);
        assert_eq!(r.errors, 1);
        assert_eq!(r.recorded_at_ms, 5000);
        assert_eq!(r.elapsed_micros, 8_500_000);
    }

    #[test]
    fn import_falls_back_to_seconds_when_micros_are_missing() {
        let csv = "ruleId,size,errors,elapsedSeconds,recordedAtMs\nasc,3,0,4.250,10\n";
        let mut s = Store::default();
        assert_eq!(s.import_csv(csv).imported, 1);
        assert_eq!(s.history[0].elapsed_micros, 4_250_000);
    }

    #[test]
    fn import_skips_junk_without_failing() {
        let csv = "ruleId,size,errors,elapsedMicros,elapsedSeconds,recordedAtMs\n\
                   asc,5,0,9000000,9.000,1000\n\
                   not,a,row,at,all,here\n\
                   asc,99,0,1000,0.001,2000\n\
                   \n";
        let mut s = Store::default();
        let summary = s.import_csv(csv);
        assert_eq!(summary.imported, 1, "{summary:?}");
        assert_eq!(summary.skipped, 2, "{summary:?}");
        assert_eq!(s.history.len(), 1);
    }

    #[test]
    fn import_of_empty_input_is_a_no_op() {
        let mut s = Store::default();
        let summary = s.import_csv("");
        assert_eq!(summary, ImportSummary::default());
        assert_eq!(s.history.len(), 0);
        assert!(summary.describe().contains("没有"));
    }

    #[test]
    fn import_handles_quoted_fields_with_commas() {
        let csv = "ruleId,size,errors,elapsedMicros,elapsedSeconds,recordedAtMs\n\
                   \"a,b\",5,0,9000000,9.000,1000\n";
        let mut s = Store::default();
        assert_eq!(s.import_csv(csv).imported, 1);
        assert_eq!(s.history[0].rule_id, "a,b");
    }

    #[test]
    fn import_updates_bests() {
        let mut s = Store::default();
        s.import_csv(
            "ruleId,size,errors,elapsedMicros,elapsedSeconds,recordedAtMs\n\
             asc,5,0,9000000,9.000,1000\n\
             asc,5,1,6000000,6.000,2000\n",
        );
        let best = s.best_for("asc", 5).expect("best must exist after import");
        assert_eq!(best.elapsed_micros, 6_000_000);
    }

    #[test]
    fn import_reports_rows_evicted_by_the_history_cap() {
        // Build a CSV with more rows than the store can keep.
        let mut csv =
            String::from("ruleId,size,errors,elapsedMicros,elapsedSeconds,recordedAtMs\n");
        let total = MAX_HISTORY + 7;
        for i in 0..total {
            csv.push_str(&format!(
                "asc,5,0,{},{:.3},{}\n",
                5_000_000 + i,
                5.0,
                1_000 + i
            ));
        }
        let mut s = Store::default();
        let summary = s.import_csv(&csv);
        assert_eq!(summary.imported, total);
        assert_eq!(s.history.len(), MAX_HISTORY);
        assert_eq!(summary.dropped, total - MAX_HISTORY);
        // The newest runs must be the ones that survived.
        assert_eq!(s.history[0].recorded_at_ms, (total - 1) as u64 + 1_000);
        assert!(summary.describe().contains("舍弃"));
    }

    #[test]
    fn import_of_old_runs_never_evicts_newer_existing_runs() {
        // Existing history holds a recent run; importing a batch of older runs
        // must not push it out or mark it as if nothing was dropped.
        let mut s = Store::default();
        s.record(rec_at("asc", 5, 10_000_000, 2_000_000));

        let mut csv = String::from("ruleId,size,errors,elapsedMicros,recordedAtMs\n");
        for i in 0..MAX_HISTORY {
            csv.push_str(&format!("asc,5,0,{},{}", 9_000_000 + i as u64, 1_000 + i));
            csv.push('\n');
        }
        let summary = s.import_csv(&csv);

        // The recent run survives and stays newest-first.
        assert_eq!(s.history[0].recorded_at_ms, 2_000_000);
        assert!(s.history.iter().any(|r| r.recorded_at_ms == 2_000_000));
        assert_eq!(s.history.len(), MAX_HISTORY);
        // 1 existing + MAX_HISTORY imported - MAX_HISTORY kept = 1 evicted.
        assert_eq!(summary.dropped, 1);
    }

    #[test]
    fn import_rejects_absurd_seconds_instead_of_poisoning_bests() {
        let mut s = Store::default();
        let csv = "ruleId,size,errors,elapsedMicros,elapsedSeconds,recordedAtMs\n\
                   asc,5,0,,1e300,1000\n";
        let summary = s.import_csv(csv);
        assert_eq!(summary.skipped, 1);
        assert_eq!(summary.imported, 0);
        assert!(s.best_for("asc", 5).is_none());
    }

    #[test]
    fn import_summary_describes_each_counter() {
        let s = ImportSummary {
            rows: 5,
            imported: 3,
            duplicates: 1,
            skipped: 1,
            dropped: 0,
        };
        let text = s.describe();
        assert!(text.contains('3') && text.contains('1'), "{text}");
    }
}
