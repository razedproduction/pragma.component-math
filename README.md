# pragma.component-math

[![CI](https://github.com/razedproduction/pragma.component-math/actions/workflows/ci.yml/badge.svg)](https://github.com/razedproduction/pragma.component-math/actions/workflows/ci.yml)
![MSRV](https://img.shields.io/badge/MSRV-1.88-orange)
![License](https://img.shields.io/badge/license-MIT-blue)

**pragma.component-math** is the shared math of the pragma ecosystem: vectors, quaternions,
matrices, transforms and bounds in `f32` and `f64`, with one coordinate convention (right-handed,
+Y up, −Z forward), **deterministic across platforms**: the same input bits give the same output
bits on Windows and Linux, in debug and release, with any CPU features.

It is designed as the bottom layer of the ecosystem: `#![no_std]`, no allocation, no `unsafe`, no panics, one
dependency (the pure-Rust `libm`, pinned exactly). It does not depend on
[pragma.core](https://github.com/razedproduction/pragma.core); every other component can depend
on it.

## The pragma ecosystem

| Component | Crate | What it is |
|---|---|---|
| [pragma.core](https://github.com/razedproduction/pragma.core) | `pragma_core` | Threads, jobs, the frame graph, async tasks |
| [pragma.component-ecs](https://github.com/razedproduction/pragma.component-ecs) | `pragma_ecs` | Entity Component System |
| [pragma.component-rhi](https://github.com/razedproduction/pragma.component-rhi) | `pragma_rhi` | Render Hardware Interface (Vulkan, D3D12 via wgpu) |
| **pragma.component-math** (this repository) | `pragma_math` | Deterministic vectors, rotations, matrices, transforms, bounds |

## Status

**M1 — the deterministic scalar layer, vectors and `Rect` (0.1.0).** `pragma_math::scalar`
(elementary, rounding and interpolation functions for `f32`/`f64`, the same bits on every
platform), `Vec2/3/4`, `DVec*`, `IVec*`, `UVec*`, `BVec*`, `Rect`/`DRect`, with a golden hash
file checked in every build and exhaustive `f32` checks against `libm`. Quaternions and matrices
(M2), transforms and bounds (M3) follow — see the [roadmap](docs/roadmap.md).

```rust
use pragma_math::{scalar, Rect, Vec2, Vec3};

assert_eq!(Vec3::FORWARD, -Vec3::Z); // right-handed, +Y up, −Z forward
let (s, c) = scalar::sin_cos(0.5_f32); // the same bits on Windows and Linux
assert_eq!((s, c), (scalar::sin(0.5), scalar::cos(0.5)));
let button = Rect::from_min_size(Vec2::new(10.0, 10.0), Vec2::new(80.0, 24.0));
assert!(button.contains(Vec2::new(10.0, 33.9)));
```

## Conventions

Right-handed, +X right, +Y up, −Z forward; radians; column-major matrices acting on column
vectors (`m * v`, `a * b` applies `b` first); quaternions `(x, y, z, w)`; clip space of
`pragma_rhi` (depth 0..1). The full table is in [architecture §2](docs/architecture.md#2-conventions-decisions-8).

## Reliability

- **Deterministic.** Lints and a `no_std` CI build keep the platform's `sin`/`exp`/`pow` out;
  transcendentals come from a pinned pure-Rust `libm` or own kernels verified against it; only exactly-rounded IEEE operations otherwise, in a fixed
  order, no FMA. One golden hash file is checked on Windows and Linux in debug, release and
  `target-cpu=native` builds ([DECISIONS #9, #17](DECISIONS.md)).
- **No panics.** Total functions; degenerate input → `try_*` returns `None` or a documented
  fallback; `unwrap`/`expect`/`panic!`/indexing and integer overflow are denied by lints.
- **No `unsafe`.** `#![forbid(unsafe_code)]`, no intrinsics.
- **Fast without SIMD intrinsics.** Inlined, branch-free, auto-vectorizable code; batch functions
  over slices for the hot loops; benchmarked against `glam` with a regression gate (M5).

## Building

```bash
cargo test --workspace
```

The toolchain is pinned in `rust-toolchain.toml` (1.99.0); the MSRV is 1.88. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the full check list.

## Documentation

- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Adoption across the ecosystem](docs/adoption.md)
- [Decision log](DECISIONS.md)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE) © 2026 razed
