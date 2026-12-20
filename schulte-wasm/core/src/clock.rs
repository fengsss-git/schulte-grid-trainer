//! Monotonic clock abstraction.
//!
//! The engine never calls `Instant::now()` directly. That keeps gameplay
//! deterministic under test (a fake clock can advance instantly) and lets the
//! Android host substitute a clock that pauses when the app backgrounds.
//!
//! Time is represented as whole microseconds since an arbitrary origin, as a
//! `u64`. Microseconds (not `Duration`) keeps the FFI struct `#[repr(C)]`-safe
//! and trivially copyable.

use core::fmt;

/// Microseconds on a monotonic timeline.
pub type Micros = u64;

/// A monotonic source of time.
///
/// Implementations must be non-decreasing. Returning a value smaller than a
/// previous call is a contract violation; the engine defends against it anyway
/// (see [`crate::game::Game::snapshot`]) so a buggy host clock cannot produce
/// a negative or absurd elapsed time.
pub trait Clock {
    /// Current time in microseconds.
    fn now_micros(&self) -> Micros;
}

/// Wall-clock-backed clock, for the real app.
#[cfg(feature = "std-clock")]
#[derive(Debug, Clone, Default)]
pub struct InstantClock {
    // `Cell` lets the first `now_micros()` lazily fix the origin through a
    // shared reference. With a plain `Option<Instant>` there was no way to
    // write `Some(...)`, so the clock was frozen at zero forever.
    origin: std::cell::Cell<Option<std::time::Instant>>,
}

#[cfg(feature = "std-clock")]
impl InstantClock {
    /// Create a clock whose origin is the first call to [`Clock::now_micros`].
    pub const fn new() -> Self {
        Self {
            origin: std::cell::Cell::new(None),
        }
    }
}

#[cfg(feature = "std-clock")]
impl Clock for InstantClock {
    fn now_micros(&self) -> Micros {
        // `Instant::now()` is monotonic on every supported platform, unlike
        // `SystemTime` which can jump backwards on NTP correction.
        let now = std::time::Instant::now();
        let origin = match self.origin.get() {
            Some(origin) => origin,
            None => {
                self.origin.set(Some(now));
                return 0;
            }
        };
        now.saturating_duration_since(origin)
            .as_micros()
            .min(Micros::MAX as u128) as Micros
    }
}

/// Manually driven clock for tests and for host-controlled pause.
#[derive(Debug, Clone, Copy, Default)]
pub struct FakeClock {
    now: Micros,
}

impl FakeClock {
    /// Create a clock at time zero.
    pub const fn new() -> Self {
        Self { now: 0 }
    }

    /// Create a clock at an arbitrary starting point.
    pub const fn starting_at(now: Micros) -> Self {
        Self { now }
    }

    /// Advance by `delta` microseconds.
    pub fn advance(&mut self, delta: Micros) {
        self.now = self.now.saturating_add(delta);
    }

    /// Advance by milliseconds (test convenience).
    pub fn advance_ms(&mut self, ms: u64) {
        self.advance(ms.saturating_mul(1_000));
    }

    /// Set the clock to an absolute value.
    pub fn set(&mut self, now: Micros) {
        self.now = now;
    }
}

impl Clock for FakeClock {
    fn now_micros(&self) -> Micros {
        self.now
    }
}

/// Formats microseconds as `M:SS.mmm` for UI display.
///
/// Kept in the core so the formatting is unit-tested once and shared by every
/// host instead of being reimplemented in Kotlin and drifting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElapsedDisplay {
    pub minutes: u64,
    pub seconds: u64,
    pub millis: u64,
}

impl ElapsedDisplay {
    /// Split `micros` into display components.
    pub fn from_micros(micros: Micros) -> Self {
        let total_ms = micros / 1_000;
        let millis = total_ms % 1_000;
        let total_s = total_ms / 1_000;
        let seconds = total_s % 60;
        let minutes = total_s / 60;
        Self {
            minutes,
            seconds,
            millis,
        }
    }
}

impl fmt::Display for ElapsedDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{:02}.{:03}", self.minutes, self.seconds, self.millis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_clock_advances() {
        let mut c = FakeClock::new();
        assert_eq!(c.now_micros(), 0);
        c.advance(1_500);
        assert_eq!(c.now_micros(), 1_500);
        c.advance_ms(2);
        assert_eq!(c.now_micros(), 3_500);
    }

    #[cfg(feature = "std-clock")]
    #[test]
    fn instant_clock_is_monotonic_after_first_sample() {
        let c = InstantClock::new();
        assert_eq!(c.now_micros(), 0, "first call fixes the origin");
        // Busy-wait briefly so the monotonic clock has something to report.
        let target = std::time::Instant::now() + std::time::Duration::from_millis(2);
        while std::time::Instant::now() < target {}
        let later = c.now_micros();
        assert!(later >= 1_000, "clock must advance, got {later}");
        assert!(c.now_micros() >= later, "clock must not go backwards");
    }

    #[test]
    fn fake_clock_saturates_instead_of_overflowing() {
        let mut c = FakeClock::starting_at(Micros::MAX - 1);
        c.advance(1_000);
        assert_eq!(c.now_micros(), Micros::MAX);
    }

    #[test]
    fn display_splits_correctly() {
        let d = ElapsedDisplay::from_micros(0);
        assert_eq!((d.minutes, d.seconds, d.millis), (0, 0, 0));

        let d = ElapsedDisplay::from_micros(1_234_567);
        assert_eq!((d.minutes, d.seconds, d.millis), (0, 1, 234));

        let d = ElapsedDisplay::from_micros(61_500_000);
        assert_eq!((d.minutes, d.seconds, d.millis), (1, 1, 500));

        let d = ElapsedDisplay::from_micros(3_600_000_000);
        assert_eq!((d.minutes, d.seconds, d.millis), (60, 0, 0));
    }

    #[test]
    fn display_formats_with_zero_padding() {
        assert_eq!(ElapsedDisplay::from_micros(0).to_string(), "0:00.000");
        assert_eq!(
            ElapsedDisplay::from_micros(1_007_000).to_string(),
            "0:01.007"
        );
        assert_eq!(
            ElapsedDisplay::from_micros(83_456_000).to_string(),
            "1:23.456"
        );
    }

    #[test]
    fn display_does_not_panic_on_max() {
        // Must not overflow when converting an extreme value.
        let d = ElapsedDisplay::from_micros(Micros::MAX);
        assert!(d.minutes > 0);
    }
}
