# pragma.component-math roadmap

The principle, as in pragma.core and the other components: **a vertical slice before breadth**.
The order of M1–M3 follows the consumers found in [adoption.md](adoption.md) (DECISIONS #20):
ui's M1 needs M1 here, the renderer's M2–M3 needs M2–M3, audio's public API (`Vec3`, `Quat`,
`Transform`) needs M1–M3 before audio's own M1 exposes its forked types.
M0 was **design only**: no code, only the decisions, the docs and the infrastructure that checks
the code. The central promise — the same bits on every platform — is built first, on the
scalar layer (M1), and every later milestone extends the same golden suite instead of adding a
new kind of check.

Legend: ✅ done · 🚧 in progress · 📋 planned

| Milestone | Version | Essence | Status |
|---|---|---|---|
| M0 | 0.0.1 | Design and infrastructure, no code | ✅ |
| M1 | 0.1.0 | The deterministic scalar layer, vectors, `Rect` — what the UI's M1 needs | ✅ |
| M2 | 0.2.0 | Quaternions, matrices, projections, `Affine2` — cameras for the renderer's and editor's slices | ✅ |
| M3 | 0.3.0 | Transforms (incl. `LargeTransform`, `Isometry3`), bounds, intersection and culling, batch functions | ✅ |
| M4 | 0.4.0 | Interop and an integration example with the siblings | 📋 |
| M5 | 0.5.0 | Hardening: accuracy suite, benchmarks and the bench gate, semver | 📋 |
| M6 | 1.0.0 | API review, publication | 📋 |

**Editor first.** The ecosystem's first goal is a minimal working editor (pragma.engine `docs/roadmap.md`).
It needs M1 and M2 in full, early (renderer and UI slices), and a small part of M3 for
transforms, picking and gizmos — all three are done: see the [editor slice](#editor-slice).

---

## M0 — Foundation ✅

- [x] Workspace, edition 2024, pinned toolchain 1.99.0, MSRV 1.88, strict lints (no panics,
      no integer side effects), `#![forbid(unsafe_code)]`, `#![no_std]`
- [x] `deny.toml`, `layers.toml`, `tools/audit_workspace.py` (from pragma.component-rhi)
- [x] CI: Windows + Linux, fmt, clippy, test in debug / release / release with
      `target-cpu=native`, doc, MSRV, deny, audit
- [x] Docs: README, architecture, roadmap, adoption survey, DECISIONS (#1–#27), CONTRIBUTING,
      CHANGELOG
- [x] **Decisions:** boundaries, no dependency on pragma.core, conventions, determinism model,
      layout, failure model, verification (DECISIONS #1–#18); the ecosystem survey and adoption
      (#19–#21); the findings of the design review — exact operations and own kernels, natural
      alignment, NaN canonicalization, Euler and GPU writers, the full scalar list (#22–#26); the rigid
      pose `Isometry3` (#27)
- [x] A design prototype (not kept) that measured the determinism model and the speedups of #22
      and #23
- [x] The crate is an empty `#![no_std]` skeleton so that CI, `cargo deny` and the audit run

## M1 — Scalar layer and vectors (0.1.0) ✅

- [x] `scalar` (DECISIONS #9, #22, #26): the sealed `Real` trait, the functions of
      architecture §4 on the pinned `libm`; `sqrt` via `llvm.sqrt` under the `std` feature, magic
      roundings, bit `abs`/`copysign`, two-select `clamp`; the own f32 `sin`/`cos`/`sin_cos`
      kernel and `sin_cos_slice`; `powi` by square-and-multiply; `canonical_bits` on integer bits
      (#24)
- [x] Every exact operation that differs from `libm` verified bit-for-bit against it,
      exhaustively over all 2^32 `f32` inputs (an `#[ignore]` test run in the release CI job)
- [x] The guard (#22): clippy `disallowed-methods` for the inherent float transcendentals and the
      `--no-default-features` CI build
- [x] The determinism golden suite (`tests/determinism.rs`, one hash file for every platform):
      every public function, integer results hashed as integers (#26); accuracy and edge-case
      property tests

- [x] A macro family generating `Vec2/3/4`, `DVec2/3/4`, `IVec2/3/4`, `UVec2/3/4`, `BVec2/3/4`
      with natural alignment (DECISIONS #11, #23; compile-time `size_of`/`align_of` assertions)
- [x] Operators (vector ∘ vector, vector ∘ scalar, scalar ∘ vector, assign forms, `Neg`);
      wrapping integer operators, `checked_*` / `saturating_*` / `wrapping_*`, `checked_div`
- [x] `dot`, `cross`, `length`, `length_squared`, `distance`, `try_normalize`, `normalize_or`,
      `normalize_or_zero`, `is_normalized`, `lerp`, `project_onto`, `reject_from`, `reflect`,
      `min`/`max`/`clamp`/`abs`/`floor`/… component-wise, `min_element`, `max_element`,
      `cmplt`… → `BVec`, `select`, `any`/`all`, `is_finite`, `is_nan`
- [x] Constants: `ZERO`, `ONE`, `X`, `Y`, `Z`, `NEG_*`, and the convention names `RIGHT`, `UP`,
      `FORWARD` (= −Z), `BACK`
- [x] Conversions: arrays, tuples, `as_dvec*` / `as_vec*` (explicit narrowing),
      `as_ivec*` (saturating, `None`-returning `try_` variants), `extend` / `truncate`, swizzles for
      the common cases (`xy`, `xz`, `xyz`) — not the full combinatorial set
- [x] Byte encoding: `to_array`, `write_le_bytes`, `from_le_bytes` (DECISIONS #18);
      `write_wgsl_bytes` (`Vec3` padded to 16 bytes; DECISIONS #25)
- [x] `Rect`/`DRect` (DECISIONS #19): `from_min_size`, `size`, `center`, `contains`,
      `intersect` → `Option`, `union`, `inflate`, `round_out` / `round_in` to pixels
- [x] Golden suite and proptests extended to every vector function
- [x] **Decisions:** the details #1–#27 left open — scalar `min`/`max`, `lerp`, `fract`, the
      kernel's signed zero, total `project_onto`, conversions, the prefix byte API, the clippy
      setting (DECISIONS #28); `Rect` semantics: half-open, touching is not intersecting (#29)
- [x] Measured on the implementation: the exhaustive run reproduces #22 — every exact operation
      equals `libm` on all 2^32 `f32` inputs, the kernel differs from `libm::sinf` only at
      ±3.006105 and never from `cosf`; 887 golden hashes identical in debug, release,
      `target-cpu=native`, `opt-level=1`, without `std`, and on Rust 1.88 and 1.99

## M2 — Quaternions, matrices, projections (0.2.0) ✅

- [x] `Quat`/`DQuat`: `from_axis_angle`, `from_rotation_x/y/z`, `from_euler(yaw, pitch, roll)` /
      `to_euler` (YXZ intrinsic, `q = q_y·q_x·q_z`, roll = 0 at the poles; #25), `FACING_FLIP`, `from_rotation_arc` (antiparallel inputs handled), `from_mat3`,
      `look_to_rh`, `mul_vec3`, `conjugate`, `inverse`, `slerp` (shortest path), `nlerp`,
      `angle_between`, `to_axis_angle`; also `from_mat4`, `look_at_rh`, the `try_look_*` forms,
      `try_normalize` / `normalize_or`, the byte encoding
- [x] `Mat2/3/4` and `DMat*`: products, `transpose`, `determinant`, `try_inverse` (with a
      relative singularity threshold), `from_cols`, `from_quat`, `from_scale_rotation_translation`
      and back (`to_scale_rotation_translation` → `Option` for degenerate scale),
      `transform_point3`, `transform_vector3`, `project_point3`; `Mat3::write_wgsl_bytes`
      (48 bytes; #25); also `col`/`row` → `Option`, `try_project_point3`, `Mat3::look_to_rh`,
      the 2D homogeneous `Mat3::transform_point2`/`transform_vector2`, precision conversions
- [x] Projections and views (DECISIONS #8): `perspective_rh`, `perspective_infinite_reverse_rh`,
      `orthographic_rh`, `look_to_rh`, `look_at_rh` (on `Mat4` and `DMat4`); tests against
      hand-derived clip-space values (depth 0..1, +Y up, counter-clockwise front faces).
      The cross-check against the `pragma_rhi` null backend's depth convention moves to M4's
      integration example: `pragma_math` has no dependency on `pragma_rhi` (DECISIONS #2)
- [x] `Affine2`/`DAffine2` (DECISIONS #19): translation, rotation, scale, shear, composition,
      `try_inverse`, `transform_point2`, `transform_rect` (bounding rect), `to_mat3`/`from_mat3`
- [x] Identity proptests: `q * q⁻¹`, `m * m⁻¹`, Euler and matrix round trips (`tests/mat_props.rs`),
      and the golden suite extended to every new public function (248 hashes)
- [x] **Decisions:** the details the roadmap left open — the view rotation of `Quat::look_to_rh`,
      total views with fallbacks and `try_` forms, the singularity test relative to the
      determinant's own rounding error, unchecked projection parameters, `from_rotation_arc` by the
      half vector, `transform_rect` of empty rectangles (DECISIONS #30)
- [x] Measured on the implementation: the 887 hashes of M1 did not move; all 1135 hashes are
      identical in debug, release, `target-cpu=native`, `opt-level=1`, without `std`, and on Rust
      1.88 and 1.99

## M3 — Transforms, bounds, batch functions (0.3.0) ✅

- [x] `Affine3`/`DAffine3` and `Transform`/`DTransform` (DECISIONS #16; 40 bytes, #23): composition, inverse,
      `transform_point3`, `transform_vector3` (the names of `Mat4`; #31), conversions between them and to `Mat4`;
      also `try_from_affine`/`try_from_mat4`, `to_scale_rotation_translation`, the byte encoding
- [x] `Isometry3`/`DIsometry3` (DECISIONS #27): composition, total `inverse`, `renormalize`,
      `interpolate`, `transform_point3`/`transform_vector3`, `to_transform`/`to_affine`/`to_mat4`,
      `Transform::rigid_part`, `DIsometry3::relative_to`; proptests: `a * a.inverse() ≈ IDENTITY`,
      bit-for-bit agreement with `Transform` at unit scale
- [x] `LargeTransform` (DECISIONS #19): `relative_to(origin: DVec3) -> Affine3` (computed in `f64`,
      rounded once), composition with `Transform`, `to_dtransform`, `to_daffine3`
- [x] `Aabb`, `Sphere`, `Plane`, `Ray`, `Frustum` (from a view-projection matrix, reverse-Z
      aware, far plane optional for infinite projections), with `D*` variants;
      `projected_radius`
- [x] Queries: ray vs AABB / sphere / plane / triangle with distances; AABB–AABB, sphere–AABB,
      sphere–sphere; frustum vs AABB / sphere (inside / intersecting / outside); containment;
      `Aabb::transform` (Arvo); bounds of point sets
- [x] Batch functions over slices (DECISIONS #12): `transform_points`, `transform_vectors`,
      `transform_aabbs`, `cull_aabbs`, `cull_spheres`, `mul_transforms` (and `Transform::to_affines`),
      over arrays of structs and SoA slices; the result per element is bit-identical to the scalar
      function (property-tested, also for any split of the slice)
- [x] Oracles: brute-force reference implementations for every query (proptest,
      `tests/bounds_props.rs`): ray casts against the box's faces, the sphere's quadratic and
      barycentrics; frustum tests against the clip-space inequalities of the matrix itself
- [x] **Decisions:** the details the roadmap left open — method names, layouts, the TRS product
      and inverse, `relative_to` in `f64`, closed bounds and their empty forms, ray parameters,
      the frustum's depth planes, `projected_radius`, the batch API (DECISIONS #31)
- [x] Measured on the implementation: 225 new golden hashes; the 1135 of M1–M2 did not move; all
      1360 identical in debug, release, `target-cpu=native`, without `std`, and on Rust 1.88 and 1.99.
      Found by the oracles before release: `Sphere::from_aabb` left a corner outside far from the
      origin (DECISIONS #31)

## M4 — Interop and integration (0.4.0) 📋

- [ ] An example that uses `pragma_math` with `pragma_ecs` (transforms as components, a system
      that integrates velocities) and `pragma_rhi` (a camera `Mat4` uploaded to a uniform buffer
      on the null backend) and prints one determinism hash on 1 and N workers
- [ ] **Decision:** optional features (`serde`, `mint`, `bytemuck`) — each is accepted or
      rejected with a reason
- [ ] **Decision:** colors (DECISIONS #21), with the owners of ui and the renderer
- [ ] Adoption (docs/adoption.md): the API changes proposed to ui, renderer and audio are made in
      their repositories by their own process
- [ ] Ask the sibling repositories (runtime, input, assets) for the types they need; adjust only
      by adding

## M5 — Hardening (0.5.0) 📋

- [ ] Accuracy suite: documented ULP bounds for every function with a transcendental inside
- [ ] `criterion` benchmarks with `glam` (SIMD and `scalar-math`) as the reference in every
      group; `tools/bench_gate.py` from the siblings in PRs on Windows and Linux
- [ ] Performance targets: no measurement slower than glam's `scalar-math` build; the gap to glam's
      SIMD build reported in `docs/architecture.md`, and closed by batch functions where it matters
- [ ] `cargo semver-checks` in PRs; the version becomes 0.5.0
- [ ] Optional, only if the glam SIMD gap remains in batch functions: an intrinsics path for
      the batch kernels (point and vector transforms over slices), now allowed by the owner for
      measured optimizations (coordinator workspace `AGENTS.md`, "Component unsafe budgets").
      Value types such as `Vec3` and `Mat4` stay scalar. Requires a decision amending #6 and #12
      with the measured gain over the auto-vectorized batch code, a dedicated module or crate
      with exact per-file counts in `[unsafe_budget]`, bit-identical results to the scalar path
      (fixed reduction order, no `mul_add`; physics and replay depend on it), equivalence tests
      and Miri on the scalar fallback

## M6 — 1.0.0 📋

- [ ] API review (naming against glam, missing `try_*`/`_or` forms, docs)
- [ ] Rustdoc example on every public type; "Semver guarantees" and "Conventions" sections in the
      crate docs
- [ ] The crate's own README and LICENSE, `publish = false` removed; the owner tags and publishes

## Editor slice

Stages E0–E3 of pragma.engine `docs/roadmap.md`.

- [x] E0: M1 complete (the UI's slice U1 and the runtime's M1 build on it)
- [x] E0–E1: M2 complete (cameras, projections, the renderer's slice R1); `Affine2` for the UI's
      widget transforms; screen → world unprojection through `Mat4::try_inverse` and
      `project_point3`
- [x] E1: from M3, `Affine3` / `Transform` (the runtime's transforms; the runtime can switch from
      its private `math` module, runtime DECISIONS #22); for the renderer's slice R1 also
      `LargeTransform::relative_to` and `Frustum` culling
- [x] E3: from M3, `Aabb`, `Sphere`, `Plane`, `Ray` and ray vs AABB / sphere / plane / triangle
      (picking fallback and gizmo hit tests in the editor; `Ray::transform` keeps `t` in an
      object's local space), with their oracles

## Out of scope

See DECISIONS #1 and `docs/architecture.md` §8: physics, the transform hierarchy, colors, random
numbers and noise, curves, mesh processing, fixed-point, generic linear algebra.
