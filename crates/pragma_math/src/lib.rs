//! Deterministic math for the pragma ecosystem.
//!
//! **Status: M0, design only.** This crate is an empty skeleton that keeps the workspace, CI,
//! `cargo deny` and the layer audit working. The design is in `docs/architecture.md` and
//! `DECISIONS.md`; the implementation lands milestone by milestone (`docs/roadmap.md`), starting
//! with the deterministic scalar layer and the vectors in M1.
//!
//! What this crate will own:
//!
//! - **The scalar layer** (`scalar`): deterministic elementary, rounding and interpolation
//!   functions for `f32` and `f64` — the same bits on every supported platform (DECISIONS.md #9,
//!   #22).
//! - **Value types**: vectors, quaternions, matrices, `Affine2`/`Affine3`, `Transform`,
//!   `Isometry3`, `LargeTransform`, `Rect`, `Aabb`, `Sphere`, `Plane`, `Ray`, `Frustum`, in one coordinate
//!   convention (right-handed, +Y up, −Z forward; DECISIONS.md #8, #25).
//! - **Batch functions** over slices for the engine's hot loops (DECISIONS.md #12, #19).
//!
//! No panics, no `unsafe`, no allocation, no global state.

#![no_std]
#![forbid(unsafe_code)]
