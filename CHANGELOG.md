# Changelog

The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning is [SemVer](https://semver.org/).

## [Unreleased]

### Added

- `docs/adoption.md`: a survey of every pragma component's own and planned math and how each
  moves onto `pragma_math`; DECISIONS #19 (`Affine2`, `Rect`, `LargeTransform`, optional far
  plane, SoA batches, `projected_radius`), #20 (the adoption rule), #21 (colors, open).
- DECISIONS #22–#26, the findings of the design review: exact operations and own kernels with
  measured speedups, the `std` feature and the two-part guard (#22); natural alignment (#23);
  NaN canonicalization on integer bits (#24); Euler YXZ, `FACING_FLIP`, WGSL writers (#25); the
  full scalar function list and golden coverage (#26).

### Removed

- All code: M0 is design only. The scalar layer, its tests and the golden file were a design
  prototype; they return in M1 per DECISIONS #22–#26. The crate is an empty `#![no_std]`
  skeleton, without dependencies.

## [0.0.1] - 2026-12-08

Repository foundation (roadmap M0), unpublished.

### Added

- The design: `docs/architecture.md`, `docs/roadmap.md`, `DECISIONS.md` #1–#18 (boundaries,
  conventions, the determinism model, layout, failure model, verification).
- Workspace with strict lints, `#![no_std]`, `#![forbid(unsafe_code)]`; `deny.toml`,
  `layers.toml`, `tools/audit_workspace.py`; CI on Windows and Linux (debug, release,
  `target-cpu=native`), MSRV 1.88, cargo-deny, audit.
- A first `pragma_math::scalar` with its golden suite (removed in Unreleased: M0 has no code).
