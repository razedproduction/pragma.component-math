//! Deterministic math for the pragma ecosystem.
//!
//! `pragma_math` is the bottom layer of pragma: value types and functions that every other
//! component — `pragma_ecs` components, `pragma_rhi` uploads, the runtime's transforms, physics,
//! audio, input — shares, so one engine has one notion of a vector, a rotation and a bound.
//!
//! # The contract
//!
//! - **Determinism.** Every function returns the same bits for the same input bits on every
//!   supported platform (Windows and Linux, x86_64), in debug and release builds, whatever
//!   `-C target-cpu` is. The crate is `#![no_std]`, so the platform's `libm` (whose `sin` differs
//!   between glibc and the MSVC CRT) cannot be called by accident: transcendental functions come
//!   from the pure-Rust [`libm`](https://docs.rs/libm) crate, pinned to an exact version. Only
//!   IEEE 754 correctly rounded operations are used otherwise; no fused multiply-add, no
//!   reassociation, a fixed evaluation order. NaN payload bits are not part of the contract (see
//!   [`scalar::canonical_bits`]).
//! - **No panics.** Every function is total: a degenerate input (normalizing a zero vector,
//!   inverting a singular matrix) gives `None` from a `try_*` function or a documented fallback,
//!   never a panic, and non-finite inputs propagate as non-finite outputs.
//! - **No `unsafe`, no allocation, no global state.**
//!
//! # Conventions
//!
//! Right-handed coordinates, +X right, +Y up, −Z forward. Angles are in radians. Matrices are
//! column-major and act on column vectors (`m * v`); `a * b` applies `b` first. Quaternions are
//! stored `(x, y, z, w)`. Clip space is the one of `pragma_rhi` (wgpu): x and y in −1..1 with +Y
//! up, depth in 0..1. See `docs/architecture.md` §2 for the full list.
//!
//! # Status
//!
//! 0.0.1 (roadmap M0): the deterministic scalar layer ([`scalar`]). Vectors, quaternions,
//! matrices, transforms and bounds follow in M1–M3.
//!
//! ```
//! use pragma_math::scalar;
//!
//! // The same bits on Windows and Linux, in debug and release.
//! let (s, c) = scalar::sin_cos(0.5_f32);
//! assert!(scalar::abs_diff_eq(s * s + c * c, 1.0, 1e-6));
//! ```

#![no_std]
#![forbid(unsafe_code)]

pub mod scalar;

pub use scalar::Real;
