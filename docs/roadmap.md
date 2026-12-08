# pragma.component-math roadmap

The principle, as in pragma.core and the other components: **a vertical slice before breadth**.
The order of M1–M3 follows the consumers found in [adoption.md](adoption.md) (DECISIONS #20):
ui's M1 needs M1 here, the renderer's M2–M3 needs M2–M3, audio's public API (`Vec3`, `Quat`,
`Transform`) needs M1–M3 before audio's own M1 exposes its forked types.
The central promise — the same bits on every platform — was proven first, on the scalar layer
(M0), and every later milestone extends the same golden suite instead of adding a new kind of
check.

Legend: ✅ done · 🚧 in progress · 📋 planned

| Milestone | Version | Essence | Status |
|---|---|---|---|
| M0 | 0.0.1 | Foundation and the deterministic scalar layer | ✅ |
| M1 | 0.1.0 | Vectors, `Rect` — what the UI's M1 needs | 📋 |
| M2 | 0.2.0 | Quaternions, matrices, projections, `Affine2` | 📋 |
| M3 | 0.3.0 | Transforms (incl. `LargeTransform`), bounds, intersection and culling, batch functions | 📋 |
| M4 | 0.4.0 | Interop and an integration example with the siblings | 📋 |
| M5 | 0.5.0 | Hardening: accuracy suite, benchmarks and the bench gate, semver | 📋 |
| M6 | 1.0.0 | API review, publication | 📋 |

---

## M0 — Foundation ✅

- [x] Workspace, edition 2024, pinned toolchain 1.99.0, MSRV 1.88, strict lints (no panics,
      no integer side effects), `#![forbid(unsafe_code)]`, `#![no_std]`
- [x] `deny.toml`, `layers.toml`, `tools/audit_workspace.py` (from pragma.component-rhi)
- [x] CI: Windows + Linux, fmt, clippy, test in debug / release / release with
      `target-cpu=native`, doc, MSRV, deny, audit
- [x] Docs: README, architecture, roadmap, DECISIONS (#1–#18), CONTRIBUTING, CHANGELOG
- [x] **Decisions:** boundaries, no dependency on pragma.core, conventions, determinism model,
      layout, failure model, verification (DECISIONS #1–#18)
- [x] `scalar`: the sealed `Real` trait and deterministic elementary, rounding and interpolation
      functions on the pinned `libm`
- [x] The determinism golden suite (`tests/determinism.rs`, one hash file for every platform)
      and accuracy / edge-case property tests

## M1 — Vectors (0.1.0) 📋

- [ ] A macro family generating `Vec2/3/4`, `DVec2/3/4`, `IVec2/3/4`, `UVec2/3/4`, `BVec2/3/4`
      with the layout of DECISIONS #11 (compile-time `size_of`/`align_of` assertions)
- [ ] Operators (vector ∘ vector, vector ∘ scalar, scalar ∘ vector, assign forms, `Neg`);
      wrapping integer operators, `checked_*` / `saturating_*` / `wrapping_*`, `checked_div`
- [ ] `dot`, `cross`, `length`, `length_squared`, `distance`, `try_normalize`, `normalize_or`,
      `normalize_or_zero`, `is_normalized`, `lerp`, `project_onto`, `reject_from`, `reflect`,
      `min`/`max`/`clamp`/`abs`/`floor`/… component-wise, `min_element`, `max_element`,
      `cmplt`… → `BVec`, `select`, `any`/`all`, `is_finite`, `is_nan`
- [ ] Constants: `ZERO`, `ONE`, `X`, `Y`, `Z`, `NEG_*`, and the convention names `RIGHT`, `UP`,
      `FORWARD` (= −Z), `BACK`
- [ ] Conversions: arrays, tuples, `as_dvec*` / `as_vec*` (explicit narrowing),
      `as_ivec*` (saturating, `None`-returning `try_` variants), `extend` / `truncate`, swizzles for
      the common cases (`xy`, `xz`, `xyz`) — not the full combinatorial set
- [ ] Byte encoding: `to_array`, `write_le_bytes`, `from_le_bytes` (DECISIONS #18)
- [ ] `Rect`/`DRect` (DECISIONS #19): `from_min_size`, `size`, `center`, `contains`,
      `intersect` → `Option`, `union`, `inflate`, `round_out` / `round_in` to pixels
- [ ] Golden suite and proptests extended to every vector function

## M2 — Quaternions, matrices, projections (0.2.0) 📋

- [ ] `Quat`/`DQuat`: `from_axis_angle`, `from_rotation_x/y/z`, `from_euler(yaw, pitch, roll)` /
      `to_euler` (YXZ), `from_rotation_arc` (antiparallel inputs handled), `from_mat3`,
      `look_to_rh`, `mul_vec3`, `conjugate`, `inverse`, `slerp` (shortest path), `nlerp`,
      `angle_between`, `to_axis_angle`
- [ ] `Mat2/3/4` and `DMat*`: products, `transpose`, `determinant`, `try_inverse` (with a
      relative singularity threshold), `from_cols`, `from_quat`, `from_scale_rotation_translation`
      and back (`to_scale_rotation_translation` → `Option` for degenerate scale),
      `transform_point3`, `transform_vector3`, `project_point3`
- [ ] Projections and views (DECISIONS #8): `perspective_rh`, `perspective_infinite_reverse_rh`,
      `orthographic_rh`, `look_to_rh`, `look_at_rh`; tests against hand-derived clip-space values
      and against the `pragma_rhi` null backend's depth convention
- [ ] `Affine2`/`DAffine2` (DECISIONS #19): translation, rotation, scale, shear, composition,
      `try_inverse`, `transform_point`, `transform_rect` (bounding rect)
- [ ] Identity proptests: `q * q⁻¹`, `m * m⁻¹`, Euler and matrix round trips

## M3 — Transforms, bounds, batch functions (0.3.0) 📋

- [ ] `Affine3`/`DAffine3` and `Transform`/`DTransform` (DECISIONS #16): composition, inverse,
      `transform_point`, `transform_vector`, conversions between them and to `Mat4`
- [ ] `LargeTransform` (DECISIONS #19): `relative_to(origin: DVec3) -> Affine3`, composition with
      `Transform`, `to_dtransform`
- [ ] `Aabb`, `Sphere`, `Plane`, `Ray`, `Frustum` (from a view-projection matrix, reverse-Z
      aware, far plane optional for infinite projections), with `D*` variants;
      `projected_radius`
- [ ] Queries: ray vs AABB / sphere / plane / triangle with distances; AABB–AABB, sphere–AABB,
      sphere–sphere; frustum vs AABB / sphere (inside / intersecting / outside); containment;
      `Aabb::transform` (Arvo); bounds of point sets
- [ ] Batch functions over slices (DECISIONS #12): `transform_points`, `transform_vectors`,
      `transform_aabbs`, `cull_aabbs`, `cull_spheres`, `mul_transforms`, over arrays of structs
      and SoA slices; the result per element is bit-identical to the scalar function
- [ ] Oracles: brute-force reference implementations for every query (proptest)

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

## M6 — 1.0.0 📋

- [ ] API review (naming against glam, missing `try_*`/`_or` forms, docs)
- [ ] Rustdoc example on every public type; "Semver guarantees" and "Conventions" sections in the
      crate docs
- [ ] The crate's own README and LICENSE, `publish = false` removed; the owner tags and publishes

## Out of scope

See DECISIONS #1 and `docs/architecture.md` §8: physics, the transform hierarchy, colors, random
numbers and noise, curves, mesh processing, fixed-point, generic linear algebra.
