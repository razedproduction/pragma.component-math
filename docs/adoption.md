# Adoption across the ecosystem

Which pragma components have, or are about to grow, math of their own, and how each moves onto
`pragma_math` (DECISIONS #19–#21). Surveyed on 2026-12-08 at these commits: pragma.core `34d3393`,
pragma.component-ecs `227dc77`, -rhi `1f0ef4e`, -audio `6e04c76`, -ui `8bf1cc1`, -renderer
`f273fe2`; -runtime, -input, -platform, -assets and -editor contain only a README.

## Summary

| Component | Own math today | Planned own math | Verdict | Needs from `pragma_math` | Earliest milestone that needs it |
|---|---|---|---|---|---|
| **pragma.component-ui** | — (M0) | `Vec2`, `Rect`, `Affine2` in `pragma_ui_core`; a direct `libm` dependency for deterministic `sin`/`cos`/`exp`/`powf` (ui #53); `f64` scroll offsets (ui #43); world-anchored UI projected by a view-projection matrix (ui #29) | **Replace** all of it | `Vec2`, `DVec2`, `Rect`/`DRect`, `Affine2`, `Mat4` + `Vec3`/`DVec3` for world anchors, `scalar::*` instead of `libm` | ui M1 (geometry and determinism are M1 there) |
| **pragma.component-renderer** | — (M0) | scene transforms with an **`f64` translation and `f32` rotation/scale**, camera-relative `f32` upload (renderer #29); reversed-Z infinite projection; frustum culling of spheres then AABBs over SoA; projected sphere size for LOD and small-object culling (#31, #46); dequantization folded into transforms computed in `f64` (#44) | **Use** `pragma_math` for all of it; keep GPU encodings (octahedral normals, `f16`, quantization) in the renderer | `LargeTransform` and `relative_to`, `Affine3`, `Mat4` (`perspective_infinite_reverse_rh`), `Frustum` with an optional far plane, `Sphere`, `Aabb`, batch culling over SoA slices, `projected_radius` | renderer M2 (formats) / M3 (scene, culling) |
| **pragma.component-audio** | — (M0) | a **fork of Steam Audio's math** (`Vec3`, `Quat`, `CoordinateSpace`, AABB/ray/sphere, SH, FFT) in `pragma_audio_core`, held **bit-exact to the C++ goldens on Windows** (audio #24, #30: AVX arithmetic order, truncated π); `mint` conversions on the API; a physics contract with `Vec3`/`Transform` (docs/physics.md); `Plane2D::lift` of `Vec2` (#54) | **Split**: the forked math stays as a *private* implementation detail (parity is its purpose); the **public API** — `AudioCommands`, listener and emitter transforms, the physics contract, 2D lifting — uses `pragma_math` types, converted once at `audio.apply`. The `mint` feature becomes unnecessary | `Vec2`, `Vec3`, `Quat`, `Transform`, `Ray`, `Aabb` | audio M1 (S2 math slice) — decide before the fork's types become public |
| **pragma.component-runtime** | README only | transforms and hierarchy (its repository description) | **Use** from the start | `Transform` (local), `Affine3` or `LargeTransform` (global), batch `mul_transforms` | its M1 |
| **pragma.component-input** | README only | pointer and stick positions, dead zones, gesture math | **Use** from the start | `Vec2`, `DVec2`, `IVec2`, `scalar::*` | its M1 |
| **pragma.component-platform** | README only | window sizes and positions, DPI scaling | **Use** from the start | `UVec2`, `IVec2`, `DVec2`, `Vec2` | its M1 |
| **pragma.component-assets** | README only | glTF node transforms (TRS or column-major matrices), mesh bounds | **Use** from the start: glTF's conventions are this crate's (right-handed, +Y up, column-major) | `Transform`, `Mat4`, `Quat`, `Aabb`, `Sphere` | its glTF decoder |
| **pragma.component-editor** | README only | gizmos, picking rays, snapping, large worlds | **Use** from the start | `Ray`, intersection queries, `DVec3`, `LargeTransform`, projections | its M1 |
| physics (`pragma.component-physics`: a Rapier fork, no work on it yet; the contract is specified by audio's docs/physics.md) | — | the largest future math user: rigid poses, contacts, velocities | **Use** in the public API; collision algorithms and solver math stay in physics (DECISIONS #1, #20) | everything above plus `Isometry3`/`DIsometry3` (DECISIONS #27), `DQuat`, `DMat3` | — |
| **pragma.core** | `examples/frame_sim` uses `std` `sin`/`cos`/`sqrt` on `[f32; 2]` | — | **Optional**: the library needs no math; the example's tick hash is only compared within one platform. A dev-dependency on `pragma_math` would make it comparable across platforms | `Vec2`, `scalar::*` (dev only) | — |
| **pragma.component-ecs** | — | — | **No change**: components are any `Send + Sync + 'static` type (blanket `Component` impl), so every `pragma_math` type is a component as is | — | — |
| **pragma.component-rhi** | — (WGSL `vec3` only, uniforms as bytes) | — | **No change**: the RHI takes bytes; `Mat4`/`Vec4` layouts equal WGSL's, `write_le_bytes` fills uploads | — | — |

## Gaps this survey found in the original design

All closed by DECISIONS #19 and the roadmap:

1. **2D transforms and rectangles** (ui, renderer 2D, input, platform): `Affine2` (2×2 + translation)
   and `Rect` (min/max, with `f64` `DRect`) were missing.
2. **Large-world transforms** (renderer #29, editor, runtime): neither `Transform` (all `f32`) nor
   `DTransform` (all `f64`) is the renderer's layout — `f64` translation, `f32` rotation and scale.
   Added: `LargeTransform` with `relative_to(origin: DVec3) -> Affine3`.
3. **Frustum of an infinite projection** (renderer #29): reversed-Z with an infinite far plane has no
   far plane; `Frustum` keeps it optional.
4. **SoA batch inputs** (renderer culling "over SoA"): batch functions take separate slices
   (`centers: &[Vec3]`, `radii: &[f32]`), not only arrays of structs.
5. **Projected size** (renderer #31, #46): `projected_radius` of a sphere for LOD and small-object
   culling.

## Open question: colors

Both **ui** (`pragma_ui_core`: "color (linear and sRGB)", interpolation in linear space) and the
**renderer** need color types and sRGB ↔ linear conversion, which uses `powf` and therefore needs
the deterministic `libm` path to keep ui's mesh hashes and the renderer's captures equal across
platforms. DECISIONS #1 keeps colors out of `pragma_math`. Two ways: a small `color` module here
(`LinearRgba`, `Srgba`, conversions only, no color science), or one shared type in the renderer
that the UI's bridge converts to. To be decided with the owners of both components (DECISIONS #21).

## How a component adopts it

1. Depend on `pragma_math` from `[workspace.dependencies]` with an exact version, as for any pragma
   crate; it adds only `libm` to the tree, already allowed by every `deny.toml`.
2. Use its types in **public** APIs; never define another public `Vec3`/`Quat`/`Rect`.
3. Replace direct `libm` or `std` transcendental calls in code that feeds a determinism hash with
   `pragma_math::scalar::*`.
4. Keep algorithm-specific math private and local (audio's parity fork, the renderer's GPU
   encodings); convert at the boundary, once per object per tick or frame.
5. Re-export `pragma_math` from the component's facade, as components re-export `pragma_core`, so
   users name exactly the version the component takes.
