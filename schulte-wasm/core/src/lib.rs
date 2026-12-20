//! Schulte grid engine — pure logic, no platform dependencies.
#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(dead_code))]

pub mod clock;
pub mod game;
pub mod grid;
pub mod rng;
pub mod rule;
pub mod store;

pub use clock::{Clock, ElapsedDisplay, FakeClock, Micros};
pub use game::{Game, GameConfig, GameSnapshot, TapOutcome};
pub use grid::{Grid, MAX_SIZE, MIN_SIZE};
pub use rng::SplitMix64;
pub use rule::{resolve_rule, rule_from_id, OddEven, Rule, RULE_IDS};
