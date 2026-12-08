# Changelog

The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning is [SemVer](https://semver.org/).

## [Unreleased]

### Added

- DECISIONS #27: `Isometry3`/`DIsometry3`, the rigid pose (rotation and translation, no scale)
  for physics bodies, audio's physics contract and snapshots; planned for M3.

## [0.0.1] - 2026-12-08

Repository foundation (roadmap M0): design only, no code; unpublished.

### Added

- The design: `docs/architecture.md`, `docs/roadmap.md`, `DECISIONS.md` #1–#18 (boundaries,
  conventions, the determinism model, layout, failure model, verification).
- `docs/adoption.md`: a survey of every pragma component's own and planned math and how each
  moves onto `pragma_math`; DECISIONS #19 (`Affine2`, `Rect`, `LargeTransform`, optional far
  plane, SoA batches, `projected_radius`), #20 (the adoption rule), #21 (colors, open).
- DECISIONS #22–#26, the findings of the design review, measured on design prototypes that are
  not kept: exact operations and own kernels with their speedups, the `std` feature and the
  two-part guard (#22); natural alignment (#23); NaN canonicalization on integer bits (#24);
  Euler YXZ, `FACING_FLIP`, WGSL writers (#25); the full scalar function list and golden
  coverage (#26).
- Workspace with strict lints and an empty `#![no_std]`, `#![forbid(unsafe_code)]` crate;
  `deny.toml`, `layers.toml`, `tools/audit_workspace.py`; CI on Windows and Linux (debug,
  release, `target-cpu=native`, a `--no-default-features` clippy build), MSRV 1.88, cargo-deny,
  audit.
