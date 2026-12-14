# Architecture

Status: **M3 implemented** — the scalar layer (§4); the vectors, `Rect`/`DRect`, quaternions,
matrices with the projections and views, `Affine2`/`DAffine2`, the 3D transforms and the bounds
(§5), and the batch functions (§6). Interop follows in M4 (see the [roadmap](roadmap.md)). Every rule here has a row in
[`DECISIONS.md`](../DECISIONS.md).

## 1. Place in the stack

```
engine / game            game loop, systems, gameplay
pragma_runtime           transform hierarchy, fixed/variable time steps
pragma_ecs  pragma_rhi  pragma_input  pragma_assets  physics  audio  …
pragma_core (1.x)        thread pool, frame graph, async tasks
pragma_math              scalars, vectors, quaternions, matrices, transforms, bounds  <- this repository
```

`pragma_math` is the **bottom** of the ecosystem and depends on no pragma crate, the core
included (DECISIONS #2): value types need no threads, and anything — the core, a tool, a build
script — can use them. Its only runtime dependency is `libm` (#5, #9). It owns no threads, no
global state and allocates nothing; `#![no_std]`, with an optional `std` feature used only to
reach the correctly rounded `sqrt` instruction (DECISIONS #22).

Parallelism belongs to the caller: batch functions take slices, and an engine splits a slice into
pragma.core tasks. Because results are deterministic per element and no batch function reduces
across elements in an unspecified order, the result is identical on 1 or N workers.

## 2. Conventions (DECISIONS #8)

| Topic | Rule |
|---|---|
| Handedness, axes | Right-handed. +X right, +Y up, **−Z forward** (cameras and "forward" vectors look down −Z), +Z back |
| Angles | Radians. `scalar::to_radians` / `to_degrees` |
| Matrices | Column-major storage (`x_axis`, `y_axis`, `z_axis`, `w_axis` columns), column vectors: `m * v`. `a * b` applies `b` first; world = `parent * local` |
| Quaternions | `(x, y, z, w)`, Hamilton product, `q * v` rotates `v`; `a * b` applies `b` first. Unit length is the caller's invariant; `normalize` / `is_normalized` exist |
| Rotation direction | Counter-clockwise when looking from the positive end of the axis toward the origin (right-hand rule) |
| Euler angles | One order: **YXZ** — `yaw` about +Y, then `pitch` about +X, then `roll` about +Z |
| Clip space | `pragma_rhi` / wgpu: x, y ∈ −1..1 with +Y up; depth 0..1 |
| Projections | `perspective_rh` (near → 0, far → 1), `perspective_infinite_reverse_rh` (near → 1, far at infinity — the recommended one), `orthographic_rh` (depth 0..1). Nothing else, so mismatched pairs cannot exist |
| View | `look_to_rh(eye, dir, up)`, `look_at_rh(eye, target, up)`; the view matrix maps the camera's −Z to forward. Total: a direction without length is −Z, an `up` parallel to it is replaced by a fixed perpendicular; `try_look_*` report these (DECISIONS #30) |
| Winding | Front faces counter-clockwise |
| Texture space | Origin top-left, +V down (wgpu); `uv` helpers convert from NDC explicitly |

## 3. Determinism (DECISIONS #9)

**The contract.** For the same input bits every public function returns the same output bits on
Windows and Linux x86_64, in debug and release, at any `opt-level`, with any `-C target-cpu`, with
any Rust version ≥ the MSRV. NaN payloads and the sign of a NaN are excluded
(`scalar::canonical_bits` maps every NaN to one pattern for hashing); so is a floating-point
environment changed by foreign code (MXCSR FTZ/DAZ or rounding mode set by a C library through
FFI — Rust code never changes it).

**Why it holds.**

1. **IEEE 754 basic operations are exact-rounded.** `+ − × ÷ √` and conversions give one defined
   result on every x86_64 CPU (SSE2 is the baseline; x87 is never used on x86_64). Rust does not
   contract `a * b + c` into an FMA and does not reassociate (there is no fast-math), at any
   optimization level; LLVM's auto-vectorizer only vectorizes **across** independent elements and
   keeps the order of operations, so vector and scalar code give the same bits.
2. **Everything else comes from one pure-Rust implementation.** `sin`, `exp`, `atan2`, `pow`, …
   from `std` call the platform's C library (glibc vs the MSVC CRT), which differ in the last
   bit. Transcendentals go through `scalar::*`, backed by `libm` pinned to `=0.2.16`, except
   where an own kernel is faster with the same accuracy (f32 `sin`/`cos`/`sin_cos`, #22). Only
   exactly rounded operations may be implemented differently from `libm`: `sqrt` through the
   `llvm.sqrt` intrinsic (`std` feature; vectorizable, unlike `libm`'s inline-asm `sqrtss`),
   `floor`/`ceil`/`round`/`trunc` with the 2^23 / 2^52 magic numbers, `abs`/`copysign` on bits —
   each verified bit-for-bit against `libm` (exhaustively for `f32`). `#![no_std]` alone does
   **not** keep `f32::sin` out: it resolves whenever `std` is anywhere in the build graph. The
   guard is therefore two-part: clippy `disallowed-methods` for every inherent float
   transcendental, and a CI build with `--no-default-features` (#22).
3. **Fixed evaluation order.** Every multi-term expression is written in one documented order
   (`dot = (x*x + y*y) + z*z`, matrix products row by column left to right). Nothing sums in a
   data-dependent or thread-dependent order.
4. **No `mul_add`.** It would be deterministic too (FMA is exactly rounded), but it is a different
   result from `a * b + c` and on CPUs without FMA it is a slow software routine; one rule
   everywhere avoids both problems.

**How it is checked.** One golden file of FNV-1a hashes over a fixed input corpus, the same for
every platform, run in CI on Windows and Linux in three builds (§6). A design prototype (M0, not kept)
showed it passing in debug, release, `target-cpu=native`, and with Rust 1.88 and 1.99 (two
different LLVM versions). NaN payloads are outside the contract; `canonical_bits` canonicalizes
on the integer bits (`bits & !sign > inf_bits`), because LLVM may fold a float-domain check
(#24).

## 4. Scalar layer (M1)

`pragma_math::scalar` — free functions generic over the sealed trait `Real` (`f32`, `f64`):

- elementary: `sin cos sin_cos tan asin acos atan atan2 exp exp2 exp_m1 ln ln_1p log2 log10 pow
  powi sqrt cbrt hypot sinh cosh tanh` (#26);
- rounding and sign: `floor ceil round trunc fract rem_euclid abs copysign`;
- comparison and interpolation: `min max` (IEEE `minNum`/`maxNum`), `clamp` (never panics; NaN
  stays NaN), `saturate`, `lerp` (exact at both ends), `inverse_lerp` and `remap` (`None` on an
  empty range), `smoothstep`, `wrap_angle` (−π..π), `to_radians`, `to_degrees`; `clamp` is two
  selects, so it vectorizes (#22);
- slices: `sin_cos_slice` (branch-free kernel, vectorized; #22);
- verification helpers: `abs_diff_eq`, `ulp_distance`, `canonical_bits`.

They are free functions on purpose: a trait method `x.sin()` would be shadowed by the inherent
`f32::sin` of `std` in user code, which would silently pick the non-deterministic one.

## 5. Types (M1–M3)

Concrete types generated by macros for each precision (DECISIONS #10, #11):

| Type (`f32` / `f64`) | Layout | Notes |
|---|---|---|
| `Vec2` / `DVec2` | 2 × scalar | |
| `Vec3` / `DVec3` | 3 × scalar, **12 / 24 bytes** | no padding: dense ECS columns, vertices, packets |
| `Vec4` / `DVec4` | 4 × scalar, natural alignment (4 / 8) | (DECISIONS #23) |
| `IVec2..4`, `UVec2..4` | `i32` / `u32` | wrapping operators, no `/` `%` (DECISIONS #14) |
| `BVec2..4` | `bool` | results of component-wise comparisons, `select` |
| `Quat` / `DQuat` | `(x, y, z, w)`, natural alignment | `from_axis_angle`, `from_rotation_arc` (antiparallel handled), `from_euler`/`to_euler` (YXZ intrinsic, `q = q_y·q_x·q_z`, #25), `FACING_FLIP` (glTF +Z facing), `slerp`, `nlerp`, `look_to_rh` (the view rotation; the camera's orientation is its `conjugate`, #30) |
| `Mat2`, `Mat3`, `Mat4` / `DMat*` | column-major columns | `try_inverse` (`None` when the determinant is within its own rounding error of 0, #30), `determinant`, `transpose`, TRS composition and decomposition, projections and total views on `Mat4` (`try_` forms report degenerate views, #30) |
| `Affine3` / `DAffine3` | `Mat3` + `Vec3` | exact composition, any scale/shear (DECISIONS #16) |
| `Transform` / `DTransform` | `Vec3` translation, `Quat` rotation, `Vec3` scale | what editors and ECS store; `to_affine`, `to_mat4`, `try_inverse`; the TRS product exact for uniform scale (DECISIONS #16, #31) |
| `Isometry3` / `DIsometry3` | `Quat` rotation, `Vec3` translation, no scale (28 / 56 bytes) | rigid poses: physics bodies, audio's `BodyState`, snapshots; exact-form `inverse`, `interpolate`, `to_transform` (DECISIONS #27) |
| `LargeTransform` | `DVec3` translation, `Quat` rotation, `Vec3` scale | large worlds (renderer #29): `relative_to(origin) -> Affine3` in `f32` near the camera (DECISIONS #19) |
| `Affine2` / `DAffine2` | `Mat2` + `Vec2` | 2D: UI transforms, sprites, 2D cameras |
| `Rect` / `DRect` | `min`, `max` | 2D bounds: UI layout and clipping, scissors, window areas; `DRect` for `f64` scroll extents |
| `Aabb`, `Sphere`, `Plane`, `Ray`, `Frustum` (+ `D*`) | `min`/`max`; `center`/`radius`; `normal`/`d`; `origin`/`direction`; named planes | closed sets (touching intersects), empty forms that intersect nothing; ray hits as the parameter `t`; `Frustum`'s far plane is optional (infinite reversed-Z); conservative `Containment` (DECISIONS #31) |

Common traits: `Copy, Clone, Debug, Default, PartialEq, Send, Sync, 'static`; `Hash + Eq` only on
integer and bool vectors. Fields are public; there are no `Index` impls (they panic) — `get`,
`to_array` and named fields instead.

**Bounds and queries (M3)**: ray vs AABB / sphere / plane / triangle (with the hit distance), AABB
vs AABB, sphere vs AABB, AABB and sphere vs frustum (inside / intersecting / outside), point
containment, `Aabb::transform` (Arvo's method), bounding sphere and AABB of points,
`projected_radius` of a sphere (LOD and small-object culling). Collision
response and broad phases are physics, out of scope (DECISIONS #1).

## 6. Robustness and performance

**Failure model** (DECISIONS #13): every function is total; degenerate input → `try_*` returns
`None`, or `*_or(fallback)` / `*_or_zero`; non-finite input propagates; no `Index`, no panicking
`clamp`, integer operators wrap. The crate lints deny `unwrap`, `expect`, `panic!`, indexing,
`unreachable!` and integer `arithmetic_side_effects`, as in every pragma crate.

**Performance** (DECISIONS #12):

- `#[inline]` on every small function; no allocation, no dynamic dispatch, no branches in hot
  paths (`select` over `BVec`).
- Natural alignment everywhere (DECISIONS #23): `Transform` is 40 bytes, `LargeTransform` 56;
  over-aligning to 16 cost 14–28 % in transform composition in the prototype. GPU layouts come
  from explicit writers (`write_wgsl_bytes`: `Vec3` padded to 16, `Mat3` as 48 bytes; #25), not
  from the in-memory layout. Dense 12-byte `Vec3`.
- No intrinsics: scalar code that LLVM auto-vectorizes, which preserves the order of operations
  and therefore determinism. The vectorization that matters for an engine — across thousands of
  objects — comes from **batch functions** over slices: `transform_points`, `transform_vectors`,
  `transform_aabbs`, `cull_aabbs` / `cull_spheres` against a `Frustum` (writing a visibility
  mask), `mul_transforms` (hierarchy propagation in topological order is the runtime's). Inputs
  come as arrays of structs or as SoA slices (`centers`, `radii`), the layout the renderer culls
  from (DECISIONS #19).
- Measured against `glam` (with and without its SIMD) in every criterion group; the bench gate of
  the siblings fails a PR that regresses beyond noise (M5).

## 7. Interop with the other components

The survey of every component, what each has or plans of its own and how it moves onto
`pragma_math`, is in [adoption.md](adoption.md) (DECISIONS #20).

- **pragma_ecs**: every type is `Copy + Send + Sync + 'static`, so it is a component as is
  (`Transform`, `Aabb`, velocities as `Vec3`).
- **pragma_rhi**: `Mat4`/`Vec4` layouts equal WGSL's `mat4x4<f32>`/`vec4<f32>`; byte encoding
  through `write_le_bytes` into upload buffers (DECISIONS #18). std140/std430 struct layout and
  padding are the renderer's job.
- **pragma.component-runtime**: owns the hierarchy; uses `Transform` (local, edited) and
  `Affine3` (global, propagated) and the batch functions.
- **pragma.component-input**: `Vec2` for pointer and stick positions, `IVec2` for pixels.
- Optional crate features for other ecosystems (`serde`, `mint`, `bytemuck`) are each a future
  decision; none is in the initial design.

## 8. Out of scope (DECISIONS #1)

Physics and collision manifolds, the transform hierarchy, colors and color spaces, random numbers
and noise, curves and splines, mesh processing, fixed-point numbers, generic N-dimensional linear
algebra, SIMD-wide "lane" types (`Vec3x4`) — the last one may come as a new decision if M5's
benchmarks show batch functions are not enough.
