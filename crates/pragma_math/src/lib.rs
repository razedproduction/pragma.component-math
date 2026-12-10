//! Deterministic math for the pragma ecosystem.
//!
//! **Status: M1** — the deterministic scalar layer, vectors and `Rect`. Quaternions, matrices,
//! transforms and bounds follow in M2–M3 (`docs/roadmap.md`).
//!
//! - **The scalar layer** ([`scalar`]): deterministic elementary, rounding and interpolation
//!   functions for `f32` and `f64` — the same bits on every supported platform (DECISIONS #9,
//!   #22).
//! - **Value types**: vectors in one coordinate convention (right-handed, +Y up, −Z forward;
//!   DECISIONS #8, #25).
//!
//! No panics, no `unsafe`, no allocation, no global state. `#![no_std]`; the default `std`
//! feature only reaches the correctly rounded, vectorizable `sqrt` instruction (DECISIONS #22).
//!
//! ```
//! use pragma_math::scalar;
//! assert_eq!(scalar::sqrt(2.0_f64) * scalar::sqrt(2.0_f64), 2.000_000_000_000_000_4);
//! ```

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
extern crate std;

pub mod scalar;
