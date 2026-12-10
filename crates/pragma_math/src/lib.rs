//! Deterministic math for the pragma ecosystem.
//!
//! **Status: M1 in progress.** The design is in `docs/architecture.md` and `DECISIONS.md`; the
//! implementation lands milestone by milestone (`docs/roadmap.md`).
//!
//! No panics, no `unsafe`, no allocation, no global state. `#![no_std]`; the default `std`
//! feature only reaches the correctly rounded, vectorizable `sqrt` instruction (DECISIONS #22).

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
extern crate std;
