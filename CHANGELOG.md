# Changelog

The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning is [SemVer](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-14

Roadmap M3: transforms, bounds, intersection and culling, batch functions — the transforms of
the editor's stage E1, the picking and gizmo queries of E3, and the large-world transforms and
culling of the renderer's slice R1; unpublished (DECISIONS #4).

### Added

- `Affine3`/`DAffine3`: a 3×3 linear part and a translation; exact composition, `try_inverse`,
  `transform_point3`/`transform_vector3` (the operations and order of `Mat4`), `Mat4` and TRS
  conversions, the byte encoding (DECISIONS #16, #31).
- `Transform`/`DTransform` (40 / 80 bytes): TRS with the documented product and inverse (exact
  for uniform scale), the exact `to_affine`/`to_mat4`, `try_from_affine`/`try_from_mat4`,
  `rigid_part` (DECISIONS #16, #31).
- `Isometry3`/`DIsometry3` (28 / 56 bytes): composition, total `inverse`, `renormalize`,
  `interpolate`, conversions, `DIsometry3::relative_to` (DECISIONS #27).
- `LargeTransform` (56 bytes): an `f64` translation with an `f32` rotation and scale;
  `relative_to(origin) -> Affine3` computed in `f64` and rounded once, `* Transform`,
  `to_dtransform`, `to_daffine3` (DECISIONS #19, #31).
- Bounds with `D*` forms: closed `Aabb` (`EMPTY`, `try_from_points`, containment, intersection,
  union, `transform` by Arvo's method), `Sphere` (`from_aabb`, `try_from_points`, overlaps,
  `transform`, `projected_radius`), `Plane`, `Ray` (`intersect_aabb`, `intersect_sphere`,
  `intersect_plane`, `intersect_triangle`, `transform` keeping `t`), `Frustum` from a
  view-projection matrix (reverse-Z aware, optional far plane) with `contains_point`,
  `test_sphere`/`test_aabb` → `Containment` and the `intersects_*` culling tests
  (DECISIONS #19, #31).
- Batch functions over slices: `Affine3::transform_points`/`transform_vectors`/
  `transform_aabbs`/`mul_transforms`, `Transform::mul_transforms`/`to_affines`,
  `Frustum::cull_spheres`/`cull_aabbs` and their `_soa` forms — bit-identical to the scalar
  functions per element (DECISIONS #12, #31).
- Tests: 225 new golden hashes (1360 in all; the 1135 of M1–M2 unchanged); property tests of the
  transform identities (`tests/transform_props.rs`), brute-force `f64` oracles for every query
  (`tests/bounds_props.rs`), batch = scalar (`tests/batch_props.rs`); a doctest on every new
  public item.
- DECISIONS #31: the details of the M3 implementation.

### Fixed

- Found by the new oracles before release: `Sphere::from_aabb` measured the radius from the
  exact center, so far from the origin the rounded center left a corner of the box outside.

## [0.2.0] - 2026-12-10

Roadmap M2: quaternions, matrices, projections and `Affine2` — the cameras of the renderer's
slice R1 and the editor's stages E0–E1; unpublished (DECISIONS #4).

### Added

- `Quat`/`DQuat`: axis-angle and per-axis constructors, Euler YXZ `from_euler`/`to_euler`
  (roll = 0 at the poles), `FACING_FLIP`, `from_rotation_arc` (antiparallel handled),
  `from_mat3`/`from_mat4`, the view rotation `look_to_rh`/`look_at_rh` and their `try_` forms,
  `conjugate`/`inverse`, shortest-path `slerp`/`nlerp`, `angle_between`, `to_axis_angle`,
  normalization, the byte encoding, precision conversions (DECISIONS #8, #25, #30).
- `Mat2`/`Mat3`/`Mat4` and `DMat2`/`DMat3`/`DMat4` from one macro family: products in a fixed
  order, `transpose`, `determinant`, `try_inverse` with a singularity test relative to the
  determinant's own rounding error, `col`/`row` → `Option`, rotations from quaternions and
  angles, `from_scale_rotation_translation` and `to_scale_rotation_translation` → `Option`,
  `transform_point3`/`transform_vector3`, `project_point3`/`try_project_point3`, the byte
  encoding, `Mat3::write_wgsl_bytes` (48 bytes; DECISIONS #25), precision conversions.
- Projections and views on `Mat4`/`DMat4` in wgpu's clip space (depth 0..1): `perspective_rh`,
  `perspective_infinite_reverse_rh`, `orthographic_rh`; total `look_to_rh`/`look_at_rh` (also
  on `Mat3` and `Quat`) with `try_` forms for degenerate directions (DECISIONS #8, #30).
- `Affine2`/`DAffine2`: translation, rotation, scale, shear, composition, `try_inverse`,
  `transform_point2`/`transform_vector2`, `transform_rect` (bounding rectangle), the
  homogeneous `Mat3` form, the byte encoding (DECISIONS #19, #30).
- Tests: 248 new golden hashes (1135 in all; the 887 of M1 unchanged), property tests of the
  identities (`q·q⁻¹`, `m·m⁻¹`, Euler, matrix and TRS round trips), of projections against
  hand-derived clip-space values and views against their definition (`tests/mat_props.rs`),
  and a doctest on every new public item.
- DECISIONS #30: the details of the M2 implementation.

### Fixed

- Found by the new property tests before release: a near-parallel `up` gave `look_to_rh` a
  non-orthonormal basis; `from_rotation_arc` returned the identity for unit vectors whose dot
  rounds just above −1; a column-norm singularity threshold rejected affine matrices with large
  translations and accepted matrices with proportional columns.

## [0.1.0] - 2026-12-10

Roadmap M1: the deterministic scalar layer, vectors and `Rect`; unpublished (DECISIONS #4).

### Added

- `pragma_math::scalar`: the sealed `Real` trait (`f32`, `f64`) and the functions of
  architecture §4 and DECISIONS #26 — elementary functions on the pinned `libm`; `sqrt` through
  `llvm.sqrt` under the new default `std` feature; an own branch-free `f32` `sin`/`cos`/`sin_cos`
  kernel and the vectorizing `sin_cos_slice`; magic-number `floor`/`ceil`/`round`/`trunc`, bit
  `abs`/`copysign`, `rem_euclid` on the exact `fmod`, `powi` in a fixed order; `min`/`max`,
  the two-select `clamp`, `saturate`, `lerp`, `inverse_lerp`/`remap` → `Option`, `smoothstep`,
  `wrap_angle`, `to_radians`/`to_degrees`; `abs_diff_eq`, `ulp_distance`, `canonical_bits` on
  integer bits (DECISIONS #9, #22, #24).
- Vectors `Vec2/3/4`, `DVec2/3/4`, `IVec2/3/4`, `UVec2/3/4`, `BVec2/3/4` from one macro family:
  natural alignment, operators in every form, wrapping integer operators with `checked_*` /
  `saturating_*` / `wrapping_*` / Euclidean forms, the vector functions of the roadmap, the
  convention constants (`FORWARD` = −Z), explicit conversions with saturating and `try_` forms,
  the little-endian byte encoding and `write_wgsl_bytes` for 3D vectors (DECISIONS #10, #11,
  #14, #18, #23, #25).
- `Rect`/`DRect`: half-open axis-aligned rectangles for UI layout, clipping and scissors
  (DECISIONS #19, #29).
- The guard of DECISIONS #22: clippy `disallowed-methods` for the platform's float methods, and
  a CI test run without default features.
- Tests: the determinism golden suite (`tests/determinism.rs`, one file of 887 hashes for every
  platform), exhaustive comparisons with `libm` over all 2^32 `f32` inputs
  (`tests/exhaustive.rs`, `#[ignore]`, run in the release CI job), property tests of accuracy,
  edge cases and identities, and a doctest on every public item.
- DECISIONS #27: `Isometry3`/`DIsometry3`, the rigid pose (rotation and translation, no scale)
  for physics bodies, audio's physics contract and snapshots; planned for M3.
- DECISIONS #28: the implementation details #1–#27 left open; #29: `Rect` semantics.

### Fixed

- Found by the new tests before release: the `f32` kernel returned `+0` for `sin(−0)`;
  `Rect::intersect` let an operand with a NaN corner through.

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
