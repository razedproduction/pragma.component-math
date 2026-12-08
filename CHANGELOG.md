# Changelog

The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning is [SemVer](https://semver.org/).

## [Unreleased]

### Added

- `docs/adoption.md`: a survey of every pragma component's own and planned math and how each
  moves onto `pragma_math`; DECISIONS #19 (`Affine2`, `Rect`, `LargeTransform`, optional far
  plane, SoA batches, `projected_radius`), #20 (the adoption rule), #21 (colors, open).

## [0.0.1] - 2026-12-08

Repository foundation (roadmap M0), unpublished.

### Added

- The design: `docs/architecture.md`, `docs/roadmap.md`, `DECISIONS.md` #1–#18 (boundaries,
  conventions, the determinism model, layout, failure model, verification).
- Workspace with strict lints, `#![no_std]`, `#![forbid(unsafe_code)]`; `deny.toml`,
  `layers.toml`, `tools/audit_workspace.py`; CI on Windows and Linux (debug, release,
  `target-cpu=native`), MSRV 1.88, cargo-deny, audit.
- `pragma_math::scalar`: the sealed `Real` trait (`f32`, `f64`) and deterministic `sin`, `cos`,
  `sin_cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `exp2`, `ln`, `log2`, `log10`, `pow`,
  `sqrt`, `cbrt`, `hypot`, `floor`, `ceil`, `round`, `trunc`, `fract`, `abs`, `copysign`, `min`,
  `max`, `clamp`, `saturate`, `lerp`, `inverse_lerp`, `remap`, `smoothstep`, `wrap_angle`,
  `to_radians`, `to_degrees`, `abs_diff_eq`, `ulp_distance`, `canonical_bits`.
- The determinism golden suite (one hash file for every platform and profile) and property
  tests for accuracy and edge cases.
