//! Deterministic math for the pragma ecosystem.
//!
//! **Status: M3** — the deterministic scalar layer, vectors, `Rect`, quaternions, matrices with
//! projections and views, `Affine2`, 3D transforms, bounds with intersection and culling, and
//! batch functions (`docs/roadmap.md`).
//!
//! - **The scalar layer** ([`scalar`]): deterministic elementary, rounding and interpolation
//!   functions for `f32` and `f64` — the same bits on every supported platform (DECISIONS #9,
//!   #22).
//! - **Value types**: vectors ([`Vec3`], [`DVec3`], [`IVec2`], …), rectangles ([`Rect`],
//!   [`DRect`]), quaternions ([`Quat`], [`DQuat`]), column-major matrices ([`Mat2`], [`Mat3`],
//!   [`Mat4`], `DMat*`) and 2D affine transforms ([`Affine2`], [`DAffine2`]) in one coordinate
//!   convention: right-handed, +Y up, −Z forward, `m * v`, `a * b` applies `b` first, Euler
//!   angles YXZ, clip-space depth 0..1 (DECISIONS #8, #25, #30).
//! - **3D transforms**: [`Affine3`] (exact composition), [`Transform`] (TRS), the rigid
//!   [`Isometry3`] and the large-world [`LargeTransform`] with its camera-relative
//!   [`relative_to`](LargeTransform::relative_to), each in `f64` too (DECISIONS #16, #19, #27).
//! - **Bounds and queries**: [`Aabb`], [`Sphere`], [`Plane`], [`Ray`], [`Frustum`] — ray casts,
//!   overlaps, containment, culling, [`Sphere::projected_radius`] (DECISIONS #19, #31).
//! - **Batch functions** over slices, bit-identical to the scalar ones per element:
//!   [`Affine3::transform_points`], [`Frustum::cull_spheres_soa`], … (DECISIONS #12, #31).
//!
//! No panics, no `unsafe`, no allocation, no global state. `#![no_std]`; the default `std`
//! feature only reaches the correctly rounded, vectorizable `sqrt` instruction (DECISIONS #22).
//!
//! ```
//! use pragma_math::scalar;
//! assert_eq!(scalar::sqrt(2.0_f64) * scalar::sqrt(2.0_f64), 2.000_000_000_000_000_4);
//! ```

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
extern crate std;

pub mod scalar;
#[macro_use]
mod vec;
mod affine2;
mod affine3;
mod batch;
mod bounds;
mod mat;
mod quat;
mod rect;
mod transform;

pub use affine2::{Affine2, DAffine2};
pub use affine3::{Affine3, DAffine3};
pub use bounds::{
    Aabb, Containment, DAabb, DFrustum, DPlane, DRay, DSphere, Frustum, Plane, Ray, Sphere,
};
pub use mat::{DMat2, DMat3, DMat4, Mat2, Mat3, Mat4};
pub use quat::{DQuat, Quat};
pub use rect::{DRect, Rect};
pub use transform::{DIsometry3, DTransform, Isometry3, LargeTransform, Transform};

pub use vec::{
    BVec2, BVec3, BVec4, DVec2, DVec3, DVec4, IVec2, IVec3, IVec4, UVec2, UVec3, UVec4, Vec2, Vec3,
    Vec4,
};
