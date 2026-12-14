//! Bounds and queries: `Aabb`, `Sphere`, `Plane`, `Ray`, `Frustum` and their `f64` forms
//! (DECISIONS #1, #19, #31).
//!
//! Intersection, containment and culling tests between them, `Aabb::transform` (Arvo's
//! method), bounds of point sets, ray casts with the hit parameter, and the projected size of a
//! sphere. Collision response and broad phases are physics, out of scope (DECISIONS #1).
//!
//! **Closed sets.** An [`Aabb`] contains its faces and a [`Sphere`] its surface: touching
//! bounds intersect (unlike the half-open [`Rect`](crate::Rect) of the UI). An empty box
//! ([`Aabb::EMPTY`], an inverted or NaN one) and an empty sphere (negative or NaN radius, NaN
//! center) contain and intersect nothing, and a frustum reports them outside.
//!
//! Every test that decides on a NaN decides "no": NaN input never reaches a `true` or `Inside`
//! by accident of a comparison (DECISIONS #13). Every multi-term expression is evaluated in the
//! order written in its documentation (DECISIONS #9).

use crate::scalar;
use crate::{Affine3, DAffine3, DMat4, DVec3, DVec4, Mat4, Vec3, Vec4};

/// The result of a containment test against a [`Frustum`]: the bound is entirely outside,
/// crosses the boundary, or is entirely inside.
///
/// Culling keeps everything that is not [`Outside`](Self::Outside). The tests are conservative:
/// a bound reported `Outside` is outside, one reported `Inside` is inside, and near the corners
/// of the frustum a bound that is in fact outside may be reported `Intersecting`.
///
/// ```
/// use pragma_math::{Containment, Frustum, Mat4, Sphere, Vec3};
/// let f = Frustum::from_view_projection(Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));
/// assert_eq!(f.test_sphere(Sphere::new(Vec3::new(0.0, 0.0, -5.0), 0.5)), Containment::Inside);
/// assert_eq!(f.test_sphere(Sphere::new(Vec3::new(1.0, 0.0, -5.0), 0.5)), Containment::Intersecting);
/// assert_eq!(f.test_sphere(Sphere::new(Vec3::new(5.0, 0.0, -5.0), 0.5)), Containment::Outside);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Containment {
    /// Entirely outside: culled.
    Outside = 0,
    /// Crosses the boundary (or, near the frustum's corners, may lie just outside it).
    Intersecting = 1,
    /// Entirely inside.
    Inside = 2,
}

macro_rules! bounds {
    ($T:ident, $V3:ident, $V4:ident, $M4:ident, $A:ident,
     $Aabb:ident, $Sphere:ident, $Plane:ident, $Ray:ident, $Frustum:ident) => {
        // --- Aabb ------------------------------------------------------------------------

        impl $Aabb {
            /// The empty box: `min` = +∞, `max` = −∞ — the identity of
            /// [`union`](Self::union) and the start of a fold over points. It contains and
            /// intersects nothing. [`Default`] is this.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert!(B::EMPTY.is_empty());", "let b = B::from_min_max(V3::ZERO, V3::ONE);", "assert_eq!(B::EMPTY.union(b), b);")]
            pub const EMPTY: Self = Self { min: $V3::INFINITY, max: $V3::splat($T::NEG_INFINITY) };

            /// The box with these corners, taken as given (`min > max` on an axis makes it
            /// empty).
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let b = B::from_min_max(V3::ZERO, V3::ONE);", "assert!(b.contains_point(V3::splat(0.5)));")]
            #[inline]
            #[must_use]
            pub const fn from_min_max(min: $V3, max: $V3) -> Self {
                Self { min, max }
            }

            /// The box spanned by two opposite corners in any order: their component-wise
            /// `min` and `max`.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert_eq!(B::from_corners(V3::ONE, V3::ZERO), B::from_min_max(V3::ZERO, V3::ONE));")]
            #[inline]
            #[must_use]
            pub fn from_corners(a: $V3, b: $V3) -> Self {
                Self { min: a.min(b), max: a.max(b) }
            }

            /// The box `center ± half_extents`.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert_eq!(B::from_center_half_extents(V3::ONE, V3::ONE), B::from_min_max(V3::ZERO, V3::splat(2.0)));")]
            #[inline]
            #[must_use]
            pub fn from_center_half_extents(center: $V3, half_extents: $V3) -> Self {
                Self { min: center - half_extents, max: center + half_extents }
            }

            /// The smallest box around `points`, folded in slice order; points with a NaN
            /// component are skipped. `None` for no (usable) points.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let b = B::try_from_points(&[V3::X, V3::NEG_Y, V3::Z]).unwrap();", "assert_eq!(b, B::from_min_max(V3::new(0.0, -1.0, 0.0), V3::new(1.0, 0.0, 1.0)));", "assert_eq!(B::try_from_points(&[]), None);")]
            #[inline]
            #[must_use]
            pub fn try_from_points(points: &[$V3]) -> Option<Self> {
                let mut b = Self::EMPTY;
                for &p in points {
                    if !p.is_nan() {
                        b.min = b.min.min(p);
                        b.max = b.max.max(p);
                    }
                }
                if b.is_empty() { None } else { Some(b) }
            }

            /// `true` if the box contains no point: `min > max` on an axis, or a NaN
            /// component.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert!(B::EMPTY.is_empty());", "assert!(!B::from_min_max(V3::ONE, V3::ONE).is_empty()); // a point")]
            #[inline]
            #[must_use]
            pub fn is_empty(self) -> bool {
                let ok = self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z;
                !ok
            }

            /// `(min + max) · 0.5`; meaningless for an empty box.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert_eq!(B::from_min_max(V3::ZERO, V3::splat(2.0)).center(), V3::ONE);")]
            #[inline]
            #[must_use]
            pub fn center(self) -> $V3 {
                (self.min + self.max) * 0.5
            }

            /// `(max − min) · 0.5`; meaningless for an empty box.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert_eq!(B::from_min_max(V3::ZERO, V3::splat(2.0)).half_extents(), V3::ONE);")]
            #[inline]
            #[must_use]
            pub fn half_extents(self) -> $V3 {
                (self.max - self.min) * 0.5
            }

            /// `max − min`; meaningless for an empty box.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert_eq!(B::from_min_max(V3::ZERO, V3::new(1.0, 2.0, 3.0)).size(), V3::new(1.0, 2.0, 3.0));")]
            #[inline]
            #[must_use]
            pub fn size(self) -> $V3 {
                self.max - self.min
            }

            /// The eight corners; corner `i` takes `max` on X if bit 0 of `i` is set, on Y if
            /// bit 1 is, on Z if bit 2 is (so `corners()[0]` is `min` and `[7]` is `max`).
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let c = B::from_min_max(V3::ZERO, V3::ONE).corners();", "assert_eq!((c[0], c[1], c[6], c[7]), (V3::ZERO, V3::X, V3::new(0.0, 1.0, 1.0), V3::ONE));")]
            #[inline]
            #[must_use]
            pub fn corners(self) -> [$V3; 8] {
                let (a, b) = (self.min, self.max);
                [
                    $V3::new(a.x, a.y, a.z),
                    $V3::new(b.x, a.y, a.z),
                    $V3::new(a.x, b.y, a.z),
                    $V3::new(b.x, b.y, a.z),
                    $V3::new(a.x, a.y, b.z),
                    $V3::new(b.x, a.y, b.z),
                    $V3::new(a.x, b.y, b.z),
                    $V3::new(b.x, b.y, b.z),
                ]
            }

            /// `true` if `min ≤ p ≤ max` on every axis (closed: the faces belong to the box).
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let b = B::from_min_max(V3::ZERO, V3::ONE);", "assert!(b.contains_point(V3::ONE) && !b.contains_point(V3::splat(1.5)));")]
            #[inline]
            #[must_use]
            pub fn contains_point(self, p: $V3) -> bool {
                self.min.x <= p.x && p.x <= self.max.x
                    && self.min.y <= p.y && p.y <= self.max.y
                    && self.min.z <= p.z && p.z <= self.max.z
            }

            /// `true` if every point of `other` is in `self`; an empty `other` is contained in
            /// every box, a non-empty one in no empty box.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let b = B::from_min_max(V3::ZERO, V3::splat(4.0));", "assert!(b.contains_aabb(B::from_min_max(V3::ONE, V3::splat(4.0))));", "assert!(!b.contains_aabb(B::from_min_max(V3::ONE, V3::splat(5.0))));")]
            #[inline]
            #[must_use]
            pub fn contains_aabb(self, other: Self) -> bool {
                other.is_empty() || (self.contains_point(other.min) && self.contains_point(other.max))
            }

            /// `true` if the boxes share a point — touching faces count (closed sets); `false`
            /// if either is empty.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let a = B::from_min_max(V3::ZERO, V3::ONE);", "assert!(a.intersects_aabb(B::from_min_max(V3::ONE, V3::splat(2.0))));", "assert!(!a.intersects_aabb(B::from_min_max(V3::splat(1.5), V3::splat(2.0))));")]
            #[inline]
            #[must_use]
            pub fn intersects_aabb(self, other: Self) -> bool {
                !self.is_empty()
                    && !other.is_empty()
                    && self.min.x <= other.max.x && other.min.x <= self.max.x
                    && self.min.y <= other.max.y && other.min.y <= self.max.y
                    && self.min.z <= other.max.z && other.min.z <= self.max.z
            }

            /// The common part of the boxes (the larger `min`, the smaller `max`), or `None` if
            /// they do not intersect. Boxes touching along a face give a flat box.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let a = B::from_min_max(V3::ZERO, V3::splat(2.0));", "let b = B::from_min_max(V3::ONE, V3::splat(3.0));", "assert_eq!(a.intersect(b), Some(B::from_min_max(V3::ONE, V3::splat(2.0))));", "assert_eq!(a.intersect(B::EMPTY), None);")]
            #[inline]
            #[must_use]
            pub fn intersect(self, other: Self) -> Option<Self> {
                if self.intersects_aabb(other) {
                    Some(Self { min: self.min.max(other.min), max: self.max.min(other.max) })
                } else {
                    None
                }
            }

            /// The smallest box around both; an empty operand is ignored (the union with an
            /// empty box is the other box, [`EMPTY`](Self::EMPTY) if both are empty).
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let a = B::from_min_max(V3::ZERO, V3::ONE);", "let b = B::from_min_max(V3::splat(2.0), V3::splat(3.0));", "assert_eq!(a.union(b), B::from_min_max(V3::ZERO, V3::splat(3.0)));")]
            #[inline]
            #[must_use]
            pub fn union(self, other: Self) -> Self {
                match (self.is_empty(), other.is_empty()) {
                    (true, true) => Self::EMPTY,
                    (true, false) => other,
                    (false, true) => self,
                    (false, false) => Self { min: self.min.min(other.min), max: self.max.max(other.max) },
                }
            }

            /// The box grown by `amount` on every side (`min − amount`, `max + amount`); a
            /// negative amount shrinks it and may leave it empty.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert_eq!(B::from_min_max(V3::ZERO, V3::ONE).inflate(1.0), B::from_min_max(V3::NEG_ONE, V3::splat(2.0)));")]
            #[inline]
            #[must_use]
            pub fn inflate(self, amount: $T) -> Self {
                Self { min: self.min - $V3::splat(amount), max: self.max + $V3::splat(amount) }
            }

            /// The point of the box nearest to `p`: `p` clamped to `min..=max` on each axis
            /// (`p` itself when inside). Meaningless for an empty box.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let b = B::from_min_max(V3::ZERO, V3::ONE);", "assert_eq!(b.closest_point(V3::new(2.0, 0.5, -1.0)), V3::new(1.0, 0.5, 0.0));")]
            #[inline]
            #[must_use]
            pub fn closest_point(self, p: $V3) -> $V3 {
                p.clamp(self.min, self.max)
            }

            /// The squared distance from `p` to the box (0 inside):
            /// `(closest_point(p) − p).length_squared()`.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "let b = B::from_min_max(V3::ZERO, V3::ONE);", "assert_eq!(b.distance_squared_to_point(V3::new(3.0, 0.5, 0.5)), 4.0);")]
            #[inline]
            #[must_use]
            pub fn distance_squared_to_point(self, p: $V3) -> $T {
                (self.closest_point(p) - p).length_squared()
            }

            #[doc = concat!("The box around `self` transformed by `m` (Arvo's method on the center and the half")]
            /// extents): the center `m.transform_point3(center)`, the half extents
            /// `(|x_axis|·h.x + |y_axis|·h.y) + |z_axis|·h.z` with the absolute columns of the
            /// linear part. Exact up to rounding: the smallest axis-aligned box around the
            /// transformed one. An empty box, or a result with a NaN component, gives
            /// [`EMPTY`](Self::EMPTY).
            ///
            #[doc = exm!([$Aabb as B, $A as A, $V3 as V3], $T, "let b = B::from_min_max(V3::ZERO, V3::new(2.0, 1.0, 1.0));", "let moved = b.transform(A::from_translation(V3::splat(10.0)));", "assert_eq!(moved, B::from_min_max(V3::splat(10.0), V3::new(12.0, 11.0, 11.0)));", "let turned = b.transform(A::from_rotation_z(T::FRAC_PI_2));", "assert!(turned.min.abs_diff_eq(V3::new(-1.0, 0.0, 0.0), 1e-6) && turned.max.abs_diff_eq(V3::new(0.0, 2.0, 1.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn transform(self, m: $A) -> Self {
                if self.is_empty() {
                    return Self::EMPTY;
                }
                let c = m.transform_point3(self.center());
                let h = self.half_extents();
                let l = m.matrix3;
                let e = (l.x_axis.abs() * h.x + l.y_axis.abs() * h.y) + l.z_axis.abs() * h.z;
                let out = Self { min: c - e, max: c + e };
                if out.min.is_nan() || out.max.is_nan() { Self::EMPTY } else { out }
            }

            /// `[min.x, min.y, min.z, max.x, max.y, max.z]`.
            ///
            #[doc = exm!([$Aabb as B, $V3 as V3], $T, "assert_eq!(B::from_min_max(V3::ZERO, V3::ONE).to_array(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; 6] {
                [self.min.x, self.min.y, self.min.z, self.max.x, self.max.y, self.max.z]
            }

            /// The inverse of [`to_array`](Self::to_array).
            ///
            #[doc = exm!([$Aabb as B], $T, "assert_eq!(B::from_array(B::EMPTY.to_array()), B::EMPTY);")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; 6]) -> Self {
                let [x0, y0, z0, x1, y1, z1] = a;
                Self { min: $V3 { x: x0, y: y0, z: z0 }, max: $V3 { x: x1, y: y1, z: z1 } }
            }

            /// The size of the byte encoding: six scalars.
            ///
            #[doc = exm!([$Aabb as B], $T, "assert_eq!(B::BYTE_LEN, 6 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_array`](Self::to_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18); `None`, writing
            /// nothing, if `out` is shorter.
            ///
            #[doc = exm!([$Aabb as B], $T, "let mut buf = [0u8; 64];", "assert_eq!(B::EMPTY.write_le_bytes(&mut buf), Some(()));", "assert_eq!(B::from_le_bytes(&buf), Some(B::EMPTY));", "assert_eq!(B::EMPTY.write_le_bytes(&mut buf[..B::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::BYTE_LEN)?;
                let (a, b) = out.split_at_mut_checked($V3::BYTE_LEN)?;
                self.min.write_le_bytes(a)?;
                self.max.write_le_bytes(b)
            }

            /// Reads a box written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$Aabb as B], $T, "assert_eq!(B::from_le_bytes(&[0u8; 5]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let bytes = bytes.get(..Self::BYTE_LEN)?;
                let (a, b) = bytes.split_at_checked($V3::BYTE_LEN)?;
                Some(Self { min: $V3::from_le_bytes(a)?, max: $V3::from_le_bytes(b)? })
            }
        }

        impl Default for $Aabb {
            /// [`EMPTY`](Self::EMPTY).
            #[inline]
            fn default() -> Self {
                Self::EMPTY
            }
        }

        // --- Sphere ----------------------------------------------------------------------

        impl $Sphere {
            /// The empty sphere: center 0, radius −∞. It contains and intersects nothing.
            ///
            #[doc = exm!([$Sphere as S], $T, "assert!(S::EMPTY.is_empty());")]
            pub const EMPTY: Self = Self { center: $V3::ZERO, radius: $T::NEG_INFINITY };

            /// The sphere with this center and radius, taken as given (a negative or NaN radius
            /// makes it empty).
            ///
            #[doc = exm!([$Sphere as S, $V3 as V3], $T, "assert!(S::new(V3::ZERO, 1.0).contains_point(V3::X));")]
            #[inline]
            #[must_use]
            pub const fn new(center: $V3, radius: $T) -> Self {
                Self { center, radius }
            }

            /// `true` if the sphere contains no point: a negative or NaN radius, or a NaN
            /// center. A radius of 0 is a point, not empty.
            ///
            #[doc = exm!([$Sphere as S, $V3 as V3], $T, "assert!(S::new(V3::ZERO, -1.0).is_empty());", "assert!(!S::new(V3::ZERO, 0.0).is_empty());")]
            #[inline]
            #[must_use]
            pub fn is_empty(self) -> bool {
                let ok = self.radius >= 0.0;
                !ok || self.center.is_nan()
            }

            #[doc = concat!("The sphere around an [`", stringify!($Aabb), "`]: its center `c` and the length of")]
            /// `max(max − c, c − min)` (component-wise) — the half extents measured from the
            /// rounded center, so every corner is inside however far the box is from the
            /// origin; [`EMPTY`](Self::EMPTY) for an empty box.
            ///
            #[doc = exm!([$Sphere as S, $Aabb as B, $V3 as V3], $T, "let s = S::from_aabb(B::from_min_max(V3::splat(-1.0), V3::ONE));", "assert_eq!((s.center, s.radius), (V3::ZERO, T::sqrt(3.0)));")]
            #[inline]
            #[must_use]
            pub fn from_aabb(b: $Aabb) -> Self {
                if b.is_empty() {
                    Self::EMPTY
                } else {
                    let c = b.center();
                    Self { center: c, radius: (b.max - c).max(c - b.min).length() }
                }
            }

            /// A sphere around `points` (NaN points skipped): the center of their bounding box,
            /// the radius the largest distance from it, raised by one ULP where rounding would
            /// leave the farthest point outside — so [`contains_point`](Self::contains_point)
            /// holds for every point. Not the minimal sphere (at most √3 times its radius), but
            /// independent of the order of the points. `None` for no (usable) points.
            ///
            #[doc = exm!([$Sphere as S, $V3 as V3], $T, "let pts = [V3::X, V3::NEG_X, V3::Y * 0.5];", "let s = S::try_from_points(&pts).unwrap();", "assert!(pts.iter().all(|&p| s.contains_point(p)));", "assert_eq!(S::try_from_points(&[]), None);")]
            #[inline]
            #[must_use]
            pub fn try_from_points(points: &[$V3]) -> Option<Self> {
                let center = $Aabb::try_from_points(points)?.center();
                let mut d2: $T = 0.0;
                for &p in points {
                    if !p.is_nan() {
                        d2 = scalar::max(d2, (p - center).length_squared());
                    }
                }
                let mut radius = scalar::sqrt(d2);
                if radius * radius < d2 {
                    radius = radius.next_up();
                }
                Some(Self { center, radius })
            }

            /// `true` if `|p − center|² ≤ radius²` (closed: the surface belongs to the sphere);
            /// `false` for an empty sphere.
            ///
            #[doc = exm!([$Sphere as S, $V3 as V3], $T, "let s = S::new(V3::ZERO, 2.0);", "assert!(s.contains_point(V3::new(0.0, 2.0, 0.0)) && !s.contains_point(V3::splat(2.0)));")]
            #[inline]
            #[must_use]
            pub fn contains_point(self, p: $V3) -> bool {
                !self.is_empty() && (p - self.center).length_squared() <= self.radius * self.radius
            }

            /// `true` if the spheres share a point: `|c₁ − c₂|² ≤ (r₁ + r₂)²`, touching counts;
            /// `false` if either is empty.
            ///
            #[doc = exm!([$Sphere as S, $V3 as V3], $T, "let a = S::new(V3::ZERO, 1.0);", "assert!(a.intersects_sphere(S::new(V3::X * 2.0, 1.0)));", "assert!(!a.intersects_sphere(S::new(V3::X * 3.0, 1.0)));")]
            #[inline]
            #[must_use]
            pub fn intersects_sphere(self, other: Self) -> bool {
                let r = self.radius + other.radius;
                !self.is_empty()
                    && !other.is_empty()
                    && (other.center - self.center).length_squared() <= r * r
            }

            #[doc = concat!("`true` if the sphere and the box share a point: the box's")]
            #[doc = concat!("[`distance_squared_to_point`](", stringify!($Aabb), "::distance_squared_to_point) from the center is at most `radius²`;")]
            /// `false` if either is empty.
            ///
            #[doc = exm!([$Sphere as S, $Aabb as B, $V3 as V3], $T, "let b = B::from_min_max(V3::ZERO, V3::ONE);", "assert!(S::new(V3::new(2.0, 0.5, 0.5), 1.0).intersects_aabb(b));", "assert!(!S::new(V3::splat(2.0), 1.0).intersects_aabb(b));")]
            #[inline]
            #[must_use]
            pub fn intersects_aabb(self, b: $Aabb) -> bool {
                !self.is_empty()
                    && !b.is_empty()
                    && b.distance_squared_to_point(self.center) <= self.radius * self.radius
            }

            /// A sphere around `self` transformed by `m`: the center
            #[doc = concat!("`m.transform_point3(center)`, the radius times the largest column length of the linear")]
            /// part. A bound exactly where the columns are orthogonal — every rotation and
            /// (non-uniform) scale, so every `Transform`, `Isometry3` and `LargeTransform` — and
            /// tight for a uniform scale; under a shear it may be too small (bound the box
            #[doc = concat!("instead, [`", stringify!($Aabb), "::transform`]). An empty sphere stays [`EMPTY`](Self::EMPTY).")]
            ///
            #[doc = exm!([$Sphere as S, $A as A, $V3 as V3], $T, "let s = S::new(V3::X, 1.0).transform(A::from_scale(V3::new(1.0, 3.0, 2.0)));", "assert_eq!((s.center, s.radius), (V3::X, 3.0));")]
            #[inline]
            #[must_use]
            pub fn transform(self, m: $A) -> Self {
                if self.is_empty() {
                    return Self::EMPTY;
                }
                let l = m.matrix3;
                let s2 = scalar::max(
                    scalar::max(l.x_axis.length_squared(), l.y_axis.length_squared()),
                    l.z_axis.length_squared(),
                );
                Self { center: m.transform_point3(self.center), radius: self.radius * scalar::sqrt(s2) }
            }

            /// The radius of the sphere's image on the screen, in normalized device
            /// coordinates (1 = half the viewport height; multiply by `height / 2` for pixels),
            /// for a sphere given in **view space** (the camera at the origin looking down −Z)
            #[doc = concat!("and one of the projections of [`", stringify!($M4), "`] (DECISIONS #8, #19). With `h = proj.y_axis.y`:")]
            /// a perspective projection (`proj.z_axis.w ≠ 0`) gives `h·r / sqrt(d² − r²)` with
            /// `d = |center|` — exact for a sphere on the view axis, the usual level-of-detail
            /// metric elsewhere — and +∞ when the camera is inside the sphere (`d ≤ r`); an
            /// orthographic one gives `|h|·r`. An empty sphere gives 0.
            ///
            #[doc = exm!([$Sphere as S, $M4 as M4, $V3 as V3], $T, "let proj = M4::perspective_infinite_reverse_rh(T::FRAC_PI_2, 1.0, 0.1);", "// A unit sphere 10 units ahead: tan of its angular radius, as h = 1 here.", "let r = S::new(V3::new(0.0, 0.0, -10.0), 1.0).projected_radius(proj);", "assert!((r - 1.0 / T::sqrt(99.0)).abs() < 1e-6);", "assert_eq!(S::new(V3::ZERO, 1.0).projected_radius(proj), T::INFINITY);")]
            #[inline]
            #[must_use]
            pub fn projected_radius(self, proj: $M4) -> $T {
                if self.is_empty() {
                    return 0.0;
                }
                let h = proj.y_axis.y;
                if proj.z_axis.w == 0.0 {
                    return scalar::abs(h) * self.radius;
                }
                let r2 = self.radius * self.radius;
                let d2 = self.center.length_squared();
                if d2 <= r2 {
                    return $T::INFINITY;
                }
                scalar::abs(h) * self.radius / scalar::sqrt(d2 - r2)
            }

            /// `[center.x, center.y, center.z, radius]`.
            ///
            #[doc = exm!([$Sphere as S, $V3 as V3], $T, "assert_eq!(S::new(V3::X, 2.0).to_array(), [1.0, 0.0, 0.0, 2.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; 4] {
                [self.center.x, self.center.y, self.center.z, self.radius]
            }

            /// The inverse of [`to_array`](Self::to_array).
            ///
            #[doc = exm!([$Sphere as S, $V3 as V3], $T, "assert_eq!(S::from_array([1.0, 0.0, 0.0, 2.0]), S::new(V3::X, 2.0));")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; 4]) -> Self {
                let [x, y, z, r] = a;
                Self { center: $V3 { x, y, z }, radius: r }
            }

            /// The size of the byte encoding: four scalars.
            ///
            #[doc = exm!([$Sphere as S], $T, "assert_eq!(S::BYTE_LEN, 4 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_array`](Self::to_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18; the bytes of WGSL's
            /// `vec4`); `None`, writing nothing, if `out` is shorter.
            ///
            #[doc = exm!([$Sphere as S, $V3 as V3], $T, "let mut buf = [0u8; 64];", "let s = S::new(V3::X, 2.0);", "assert_eq!(s.write_le_bytes(&mut buf), Some(()));", "assert_eq!(S::from_le_bytes(&buf), Some(s));", "assert_eq!(s.write_le_bytes(&mut buf[..S::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                $V4::from_array(self.to_array()).write_le_bytes(out)
            }

            /// Reads a sphere written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$Sphere as S], $T, "assert_eq!(S::from_le_bytes(&[0u8; 5]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                $V4::from_le_bytes(bytes).map(|v| Self::from_array(v.to_array()))
            }
        }

        impl Default for $Sphere {
            /// [`EMPTY`](Self::EMPTY).
            #[inline]
            fn default() -> Self {
                Self::EMPTY
            }
        }

        // --- Plane -----------------------------------------------------------------------

        impl $Plane {
            /// The plane `normal·p + d = 0`, taken as given. Signed distances are metric only
            /// for a unit `normal`.
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "let ground = P::from_normal_d(V3::Y, 0.0);", "assert_eq!(ground.signed_distance(V3::new(5.0, 2.0, 1.0)), 2.0);")]
            #[inline]
            #[must_use]
            pub const fn from_normal_d(normal: $V3, d: $T) -> Self {
                Self { normal, d }
            }

            /// The plane through `point` with this `normal` (taken as given): `d = −normal·point`.
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "let p = P::from_point_normal(V3::new(0.0, 3.0, 0.0), V3::Y);", "assert_eq!(p.signed_distance(V3::new(1.0, 5.0, 2.0)), 2.0);")]
            #[inline]
            #[must_use]
            pub fn from_point_normal(point: $V3, normal: $V3) -> Self {
                Self { normal, d: -normal.dot(point) }
            }

            /// The plane through three points with the unit normal `(b − a) × (c − a)`
            /// normalized — the side from which `a, b, c` run counter-clockwise, the front
            /// face of DECISIONS #8 — and `d = −normal·a`; `None` if the points are collinear,
            /// coincide or are not finite.
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "let p = P::try_from_points(V3::ZERO, V3::X, V3::NEG_Z).unwrap();", "assert!(p.normal.abs_diff_eq(V3::Y, 1e-6));", "assert_eq!(P::try_from_points(V3::ZERO, V3::X, V3::X * 2.0), None);")]
            #[inline]
            #[must_use]
            pub fn try_from_points(a: $V3, b: $V3, c: $V3) -> Option<Self> {
                let normal = (b - a).cross(c - a).try_normalize()?;
                let p = Self { normal, d: -normal.dot(a) };
                if p.d.is_finite() { Some(p) } else { None }
            }

            /// The same plane with a unit normal (`normal` and `d` divided by `|normal|`), or
            /// `None` if the normal's length is 0, infinite or NaN.
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "let p = P::from_normal_d(V3::Y * 2.0, 4.0).try_normalize().unwrap();", "assert_eq!((p.normal, p.d), (V3::Y, 2.0));")]
            #[inline]
            #[must_use]
            pub fn try_normalize(self) -> Option<Self> {
                let len = self.normal.length();
                if len > 0.0 && len < $T::INFINITY {
                    Some(Self { normal: self.normal / len, d: self.d / len })
                } else {
                    None
                }
            }

            /// `normal·p + d`: positive on the side the normal points to, the distance to the
            /// plane for a unit normal.
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "assert_eq!(P::from_normal_d(V3::X, -1.0).signed_distance(V3::ZERO), -1.0);")]
            #[inline]
            #[must_use]
            pub fn signed_distance(self, p: $V3) -> $T {
                self.normal.dot(p) + self.d
            }

            /// The point of the plane nearest to `p`, for a unit normal:
            /// `p − normal · signed_distance(p)`.
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "assert_eq!(P::from_normal_d(V3::Y, 0.0).project_point(V3::new(1.0, 5.0, 2.0)), V3::new(1.0, 0.0, 2.0));")]
            #[inline]
            #[must_use]
            pub fn project_point(self, p: $V3) -> $V3 {
                p - self.normal * self.signed_distance(p)
            }

            #[doc = concat!("The plane as a [`", stringify!($V4), "`] `(normal, d)` — the form a shader takes.")]
            ///
            #[doc = exm!([$Plane as P, $V3 as V3, $V4 as V4], $T, "assert_eq!(P::from_normal_d(V3::Y, 2.0).to_vec4(), V4::new(0.0, 1.0, 0.0, 2.0));")]
            #[inline]
            #[must_use]
            pub const fn to_vec4(self) -> $V4 {
                $V4 { x: self.normal.x, y: self.normal.y, z: self.normal.z, w: self.d }
            }

            #[doc = concat!("The plane of a [`", stringify!($V4), "`] `(normal, d)`, taken as given.")]
            ///
            #[doc = exm!([$Plane as P, $V3 as V3, $V4 as V4], $T, "assert_eq!(P::from_vec4(V4::new(0.0, 1.0, 0.0, 2.0)), P::from_normal_d(V3::Y, 2.0));")]
            #[inline]
            #[must_use]
            pub const fn from_vec4(v: $V4) -> Self {
                Self { normal: $V3 { x: v.x, y: v.y, z: v.z }, d: v.w }
            }

            /// `[normal.x, normal.y, normal.z, d]`.
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "assert_eq!(P::from_normal_d(V3::Y, 2.0).to_array(), [0.0, 1.0, 0.0, 2.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; 4] {
                [self.normal.x, self.normal.y, self.normal.z, self.d]
            }

            /// The inverse of [`to_array`](Self::to_array).
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "assert_eq!(P::from_array([0.0, 1.0, 0.0, 2.0]), P::from_normal_d(V3::Y, 2.0));")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; 4]) -> Self {
                let [x, y, z, d] = a;
                Self { normal: $V3 { x, y, z }, d }
            }

            /// The size of the byte encoding: four scalars.
            ///
            #[doc = exm!([$Plane as P], $T, "assert_eq!(P::BYTE_LEN, 4 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_array`](Self::to_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18; the bytes of WGSL's
            /// `vec4`); `None`, writing nothing, if `out` is shorter.
            ///
            #[doc = exm!([$Plane as P, $V3 as V3], $T, "let mut buf = [0u8; 64];", "let p = P::from_normal_d(V3::Y, 2.0);", "assert_eq!(p.write_le_bytes(&mut buf), Some(()));", "assert_eq!(P::from_le_bytes(&buf), Some(p));", "assert_eq!(p.write_le_bytes(&mut buf[..P::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                self.to_vec4().write_le_bytes(out)
            }

            /// Reads a plane written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$Plane as P], $T, "assert_eq!(P::from_le_bytes(&[0u8; 5]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                $V4::from_le_bytes(bytes).map(Self::from_vec4)
            }
        }

        // --- Ray -------------------------------------------------------------------------

        impl $Ray {
            /// The ray from `origin` along `direction`, taken as given (not normalized). Hit
            /// parameters `t` are in units of `direction`'s length: the hit point is
            /// [`at(t)`](Self::at), and with a unit direction `t` is the distance.
            ///
            #[doc = exm!([$Ray as R, $V3 as V3], $T, "let r = R::new(V3::ZERO, V3::FORWARD);", "assert_eq!(r.at(2.0), V3::new(0.0, 0.0, -2.0));")]
            #[inline]
            #[must_use]
            pub const fn new(origin: $V3, direction: $V3) -> Self {
                Self { origin, direction }
            }

            /// The point `origin + direction · t`.
            ///
            #[doc = exm!([$Ray as R, $V3 as V3], $T, "assert_eq!(R::new(V3::X, V3::Y).at(3.0), V3::new(1.0, 3.0, 0.0));")]
            #[inline]
            #[must_use]
            pub fn at(self, t: $T) -> $V3 {
                self.origin + self.direction * t
            }

            /// The ray transformed by `m`: the origin as a point, the direction as a vector,
            /// **not** renormalized — so hit parameters `t` are the same in both spaces, and a
            /// picking ray can be taken into an object's local space by the inverse of its
            /// world transform.
            ///
            #[doc = exm!([$Ray as R, $A as A, $Aabb as B, $V3 as V3], $T, "let world = A::from_scale_rotation_translation(V3::splat(2.0), Default::default(), V3::X * 10.0);", "let ray = R::new(V3::new(10.0, 0.0, 10.0), V3::FORWARD);", "let local = ray.transform(world.try_inverse().unwrap());", "let unit_box = B::from_min_max(V3::splat(-1.0), V3::ONE);", "// The same t in both spaces: the world-space box face is at z = 2.", "assert_eq!(local.intersect_aabb(unit_box), Some(8.0));")]
            #[inline]
            #[must_use]
            pub fn transform(self, m: $A) -> Self {
                Self { origin: m.transform_point3(self.origin), direction: m.transform_vector3(self.direction) }
            }

            #[doc = concat!("The first point of the closed box hit by the ray (the slab method): the smallest")]
            /// `t ≥ 0` with `at(t)` in the box, `0` when the origin is inside. On each axis with a
            /// zero direction component the ray hits only if the origin lies within the slab;
            /// otherwise the slab's entry and exit parameters `(min − o)/d`, `(max − o)/d`
            /// narrow the interval `[0, +∞)`, in the order X, Y, Z. `None` for a miss, a hit
            /// only behind the origin, an empty box, or a NaN ray.
            ///
            #[doc = exm!([$Ray as R, $Aabb as B, $V3 as V3], $T, "let b = B::from_min_max(V3::splat(-1.0), V3::ONE);", "assert_eq!(R::new(V3::new(0.0, 0.0, 5.0), V3::FORWARD).intersect_aabb(b), Some(4.0));", "assert_eq!(R::new(V3::new(0.0, 0.0, 5.0), V3::BACK).intersect_aabb(b), None);", "assert_eq!(R::new(V3::ZERO, V3::X).intersect_aabb(b), Some(0.0));")]
            #[inline]
            #[must_use]
            pub fn intersect_aabb(self, b: $Aabb) -> Option<$T> {
                if b.is_empty() || self.origin.is_nan() || self.direction.is_nan() {
                    return None;
                }
                let mut t0: $T = 0.0;
                let mut t1: $T = $T::INFINITY;
                let (o, d) = (self.origin, self.direction);
                for (o, d, lo, hi) in [
                    (o.x, d.x, b.min.x, b.max.x),
                    (o.y, d.y, b.min.y, b.max.y),
                    (o.z, d.z, b.min.z, b.max.z),
                ] {
                    if d == 0.0 {
                        let inside = lo <= o && o <= hi;
                        if !inside {
                            return None;
                        }
                    } else {
                        let inv = 1.0 / d;
                        let ta = (lo - o) * inv;
                        let tb = (hi - o) * inv;
                        let (near, far) = if ta <= tb { (ta, tb) } else { (tb, ta) };
                        t0 = scalar::max(t0, near);
                        t1 = scalar::min(t1, far);
                        let open = t0 <= t1;
                        if !open {
                            return None;
                        }
                    }
                }
                Some(t0)
            }

            /// The first point of the closed sphere hit by the ray: the smaller root `t ≥ 0`
            /// of `|o + t·d − c|² = r²`, `0` when the origin is inside. With `a = d·d`,
            /// `m = o − c`, `b = m·d`, `k = m·m − r²`: inside (`k ≤ 0`) gives 0; pointing away
            /// (`b ≥ 0`) misses; otherwise, with the discriminant `D = a·(r² − |l|²)` from the
            /// perpendicular `l = m − d·(b/a)` (cancellation-free), a hit is `D ≥ 0` at
            /// `t = k / (−b + √D)` (the near root without subtracting close numbers). `None`
            /// for a miss, an empty sphere, a zero, infinite or NaN direction.
            ///
            #[doc = exm!([$Ray as R, $Sphere as S, $V3 as V3], $T, "let s = S::new(V3::new(0.0, 0.0, -10.0), 2.0);", "assert_eq!(R::new(V3::ZERO, V3::FORWARD).intersect_sphere(s), Some(8.0));", "assert_eq!(R::new(V3::X * 3.0, V3::FORWARD).intersect_sphere(s), None);", "assert_eq!(R::new(V3::new(0.0, 0.0, -9.0), V3::X).intersect_sphere(s), Some(0.0));")]
            #[inline]
            #[must_use]
            pub fn intersect_sphere(self, s: $Sphere) -> Option<$T> {
                let d = self.direction;
                let a = d.dot(d);
                let usable = a > 0.0 && a < $T::INFINITY;
                if s.is_empty() || !usable || self.origin.is_nan() {
                    return None;
                }
                let m = self.origin - s.center;
                let b = m.dot(d);
                let r2 = s.radius * s.radius;
                let k = m.dot(m) - r2;
                if k <= 0.0 {
                    return Some(0.0);
                }
                let toward = b < 0.0;
                if !toward {
                    return None;
                }
                let l = m - d * (b / a);
                let disc = a * (r2 - l.dot(l));
                let hit = disc >= 0.0;
                if !hit {
                    return None;
                }
                let t = k / (-b + scalar::sqrt(disc));
                if t.is_finite() { Some(t) } else { None }
            }

            /// Where the ray crosses the plane, from either side: `t = −(n·o + d) / (n·dir)`
            /// if `t ≥ 0` (a `−0` becomes `+0`). `None` if the ray is parallel to the plane
            /// (lying in it included), the crossing is behind the origin, or `t` is not finite.
            ///
            #[doc = exm!([$Ray as R, $Plane as P, $V3 as V3], $T, "let ground = P::from_normal_d(V3::Y, 0.0);", "assert_eq!(R::new(V3::new(1.0, 5.0, 2.0), V3::NEG_Y).intersect_plane(ground), Some(5.0));", "assert_eq!(R::new(V3::Y, V3::X).intersect_plane(ground), None);")]
            #[inline]
            #[must_use]
            pub fn intersect_plane(self, p: $Plane) -> Option<$T> {
                let denom = p.normal.dot(self.direction);
                let t = -p.signed_distance(self.origin) / denom;
                let ahead = (0.0..$T::INFINITY).contains(&t);
                if ahead { Some(scalar::max(t, 0.0)) } else { None }
            }

            /// Where the ray hits the triangle `a, b, c` from either side (Möller–Trumbore):
            /// with `e1 = b − a`, `e2 = c − a`, `p = dir × e2`, `det = e1·p`, `s = o − a`,
            /// `q = s × e1`: `u = (s·p)/det`, `v = (dir·q)/det`, `t = (e2·q)/det`, a hit if
            /// `u ≥ 0`, `v ≥ 0`, `u + v ≤ 1` (edges and corners included) and `t ≥ 0`. `None`
            /// for a miss, a ray parallel to the triangle's plane (`det = 0`), a degenerate
            /// triangle or non-finite input. Not watertight: a ray through a shared edge may hit
            /// both triangles or, rarely, neither.
            ///
            #[doc = exm!([$Ray as R, $V3 as V3], $T, "let (a, b, c) = (V3::new(-1.0, -1.0, -5.0), V3::new(1.0, -1.0, -5.0), V3::new(0.0, 1.0, -5.0));", "assert_eq!(R::new(V3::ZERO, V3::FORWARD).intersect_triangle(a, b, c), Some(5.0));", "assert_eq!(R::new(V3::X * 2.0, V3::FORWARD).intersect_triangle(a, b, c), None);")]
            #[inline]
            #[must_use]
            pub fn intersect_triangle(self, a: $V3, b: $V3, c: $V3) -> Option<$T> {
                let e1 = b - a;
                let e2 = c - a;
                let p = self.direction.cross(e2);
                let det = e1.dot(p);
                let usable = det != 0.0 && det.is_finite();
                if !usable {
                    return None;
                }
                let s = self.origin - a;
                let u = s.dot(p) / det;
                let in_u = (0.0..=1.0).contains(&u);
                if !in_u {
                    return None;
                }
                let q = s.cross(e1);
                let v = self.direction.dot(q) / det;
                let in_v = v >= 0.0 && u + v <= 1.0;
                if !in_v {
                    return None;
                }
                let t = e2.dot(q) / det;
                let ahead = (0.0..$T::INFINITY).contains(&t);
                if ahead { Some(scalar::max(t, 0.0)) } else { None }
            }

            /// `[origin.x, origin.y, origin.z, direction.x, direction.y, direction.z]`.
            ///
            #[doc = exm!([$Ray as R, $V3 as V3], $T, "assert_eq!(R::new(V3::X, V3::Y).to_array(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; 6] {
                let (o, d) = (self.origin, self.direction);
                [o.x, o.y, o.z, d.x, d.y, d.z]
            }

            /// The inverse of [`to_array`](Self::to_array).
            ///
            #[doc = exm!([$Ray as R, $V3 as V3], $T, "assert_eq!(R::from_array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), R::new(V3::X, V3::Y));")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; 6]) -> Self {
                let [ox, oy, oz, dx, dy, dz] = a;
                Self { origin: $V3 { x: ox, y: oy, z: oz }, direction: $V3 { x: dx, y: dy, z: dz } }
            }

            /// The size of the byte encoding: six scalars.
            ///
            #[doc = exm!([$Ray as R], $T, "assert_eq!(R::BYTE_LEN, 6 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_array`](Self::to_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18); `None`, writing
            /// nothing, if `out` is shorter.
            ///
            #[doc = exm!([$Ray as R, $V3 as V3], $T, "let mut buf = [0u8; 64];", "let r = R::new(V3::X, V3::Y);", "assert_eq!(r.write_le_bytes(&mut buf), Some(()));", "assert_eq!(R::from_le_bytes(&buf), Some(r));", "assert_eq!(r.write_le_bytes(&mut buf[..R::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::BYTE_LEN)?;
                let (a, b) = out.split_at_mut_checked($V3::BYTE_LEN)?;
                self.origin.write_le_bytes(a)?;
                self.direction.write_le_bytes(b)
            }

            /// Reads a ray written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$Ray as R], $T, "assert_eq!(R::from_le_bytes(&[0u8; 5]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let bytes = bytes.get(..Self::BYTE_LEN)?;
                let (a, b) = bytes.split_at_checked($V3::BYTE_LEN)?;
                Some(Self { origin: $V3::from_le_bytes(a)?, direction: $V3::from_le_bytes(b)? })
            }
        }

        // --- Frustum ---------------------------------------------------------------------

        impl $Frustum {
            /// The frustum of a view-projection matrix `proj * view` (or of a projection alone,
            /// in view space) in the clip space of DECISIONS #8 — x, y in −w..w, depth 0..w —
            /// by the Gribb–Hartmann rows `r0..r3`: left `r3 + r0`, right `r3 − r0`, bottom
            /// `r3 + r1`, top `r3 − r1`, and the depth planes `r2` (depth ≥ 0) and `r3 − r2`
            /// (depth ≤ 1), each normalized to a unit normal pointing inside.
            ///
            /// **Reverse-Z and infinite projections** (DECISIONS #19): a depth plane whose
            /// normal vanishes against its offset (`|n| ≤ ε·|d|`) lies at infinity and is
            /// dropped. The depth-0 plane is the near one — unless it is at infinity, as in
            #[doc = concat!("[`", stringify!($M4), "::perspective_infinite_reverse_rh`] (far at depth 0): then the depth-1")]
            /// plane is `near` and `far` is `None`. A side plane that cannot be normalized
            /// (a degenerate matrix) is kept as computed.
            ///
            #[doc = exm!([$Frustum as F, $M4 as M4, $V3 as V3], $T, "let view = M4::look_at_rh(V3::new(0.0, 0.0, 5.0), V3::ZERO, V3::UP);", "let f = F::from_view_projection(M4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1) * view);", "assert!(f.far.is_none());", "assert!(f.contains_point(V3::ZERO) && f.contains_point(V3::new(0.0, 0.0, -1e6)));", "assert!(!f.contains_point(V3::new(0.0, 0.0, 6.0))); // behind the camera", "let g = F::from_view_projection(M4::perspective_rh(1.0, 1.0, 0.1, 10.0) * view);", "assert!(g.far.is_some() && !g.contains_point(V3::new(0.0, 0.0, -6.0)));")]
            #[inline]
            #[must_use]
            pub fn from_view_projection(m: $M4) -> Self {
                let t = m.transpose();
                let (r0, r1, r2, r3) = (t.x_axis, t.y_axis, t.z_axis, t.w_axis);
                let side = |v: $V4| {
                    let p = $Plane::from_vec4(v);
                    p.try_normalize().unwrap_or(p)
                };
                let depth = |v: $V4| {
                    let p = $Plane::from_vec4(v);
                    let finite = p.normal.length() > $T::EPSILON * scalar::abs(p.d);
                    if finite { p.try_normalize() } else { None }
                };
                let (d0, d1) = (depth(r2), depth(r3 - r2));
                let (near, far) = match d0 {
                    Some(n) => (n, d1),
                    None => (d1.unwrap_or($Plane::from_vec4(r3 - r2)), None),
                };
                Self {
                    left: side(r3 + r0),
                    right: side(r3 - r0),
                    bottom: side(r3 + r1),
                    top: side(r3 - r1),
                    near,
                    far,
                }
            }

            /// `true` if `p` is on the inner side (signed distance ≥ 0) of every plane, tested
            /// in the order left, right, bottom, top, near, far.
            ///
            #[doc = exm!([$Frustum as F, $M4 as M4, $V3 as V3], $T, "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "assert!(f.contains_point(V3::new(1.0, 0.0, -10.0)) && !f.contains_point(V3::new(0.0, 0.0, 1.0)));")]
            #[inline]
            #[must_use]
            pub fn contains_point(&self, p: $V3) -> bool {
                let sides = [self.left, self.right, self.bottom, self.top, self.near];
                let ok = sides.iter().all(|pl| pl.signed_distance(p) >= 0.0);
                ok && self.far.is_none_or(|pl| pl.signed_distance(p) >= 0.0)
            }

            /// Where the sphere lies: `Outside` if its signed distance to some plane is below
            /// `−radius`, `Inside` if it is at least `radius` for every plane, `Intersecting`
            /// otherwise — the planes in the order left, right, bottom, top, near, far. Exact
            /// against each plane; near the frustum's edges a sphere outside may be reported
            /// `Intersecting` (DECISIONS #31). An empty sphere is `Outside`.
            ///
            #[doc = exm!([$Frustum as F, $Sphere as S, $M4 as M4, $V3 as V3], $T, "use pragma_math::Containment;", "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "assert_eq!(f.test_sphere(S::new(V3::new(0.0, 0.0, -5.0), 0.5)), Containment::Inside);", "assert_eq!(f.test_sphere(S::EMPTY), Containment::Outside);")]
            #[inline]
            #[must_use]
            pub fn test_sphere(&self, s: $Sphere) -> Containment {
                if s.is_empty() {
                    return Containment::Outside;
                }
                let mut crossing = false;
                for pl in self.plane_list().into_iter().flatten() {
                    let dist = pl.signed_distance(s.center);
                    let not_outside = dist >= -s.radius;
                    if !not_outside {
                        return Containment::Outside;
                    }
                    let inside = dist >= s.radius;
                    crossing |= !inside;
                }
                if crossing { Containment::Intersecting } else { Containment::Inside }
            }

            /// `test_sphere(s) != Outside`, without tracking `Inside`: the culling test.
            ///
            #[doc = exm!([$Frustum as F, $Sphere as S, $M4 as M4, $V3 as V3], $T, "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "assert!(f.intersects_sphere(S::new(V3::new(1.4, 0.0, -5.0), 0.5)));", "assert!(!f.intersects_sphere(S::new(V3::new(1.6, 0.0, -5.0), 0.5)));")]
            #[inline]
            #[must_use]
            pub fn intersects_sphere(&self, s: $Sphere) -> bool {
                !s.is_empty()
                    && self
                        .plane_list()
                        .into_iter()
                        .flatten()
                        .all(|pl| pl.signed_distance(s.center) >= -s.radius)
            }

            /// Where the box lies, by its center `c` and half extents `h` against each plane:
            /// with the projected radius `e = (|n.x|·h.x + |n.y|·h.y) + |n.z|·h.z` and
            /// `s = n·c + d` — the signed distances of the nearest and the farthest corner are
            /// `s − e` and `s + e` — `Outside` if `s < −e` for some plane, `Inside` if `s ≥ e`
            /// for every plane, `Intersecting` otherwise, in the order left, right, bottom,
            /// top, near, far. Conservative near the edges like
            /// [`test_sphere`](Self::test_sphere). An empty box is `Outside`.
            ///
            #[doc = exm!([$Frustum as F, $Aabb as B, $M4 as M4, $V3 as V3], $T, "use pragma_math::Containment;", "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "let b = |c: V3| B::from_center_half_extents(c, V3::splat(0.5));", "assert_eq!(f.test_aabb(b(V3::new(0.0, 0.0, -5.0))), Containment::Inside);", "assert_eq!(f.test_aabb(b(V3::new(1.0, 0.0, -5.0))), Containment::Intersecting);", "assert_eq!(f.test_aabb(b(V3::new(2.0, 0.0, -5.0))), Containment::Outside);")]
            #[inline]
            #[must_use]
            pub fn test_aabb(&self, b: $Aabb) -> Containment {
                if b.is_empty() {
                    return Containment::Outside;
                }
                let (c, h) = (b.center(), b.half_extents());
                let mut crossing = false;
                for pl in self.plane_list().into_iter().flatten() {
                    let e = pl.normal.abs().dot(h);
                    let s = pl.signed_distance(c);
                    let not_outside = s >= -e;
                    if !not_outside {
                        return Containment::Outside;
                    }
                    let inside = s >= e;
                    crossing |= !inside;
                }
                if crossing { Containment::Intersecting } else { Containment::Inside }
            }

            /// `test_aabb(b) != Outside`, without tracking `Inside`: the culling test.
            ///
            #[doc = exm!([$Frustum as F, $Aabb as B, $M4 as M4, $V3 as V3], $T, "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "assert!(f.intersects_aabb(B::from_min_max(V3::new(0.9, 0.0, -1.0), V3::new(2.0, 1.0, 0.0))));", "assert!(!f.intersects_aabb(B::from_min_max(V3::new(1.1, 0.0, -1.0), V3::new(2.0, 1.0, 0.0))));")]
            #[inline]
            #[must_use]
            pub fn intersects_aabb(&self, b: $Aabb) -> bool {
                if b.is_empty() {
                    return false;
                }
                let (c, h) = (b.center(), b.half_extents());
                self.plane_list()
                    .into_iter()
                    .flatten()
                    .all(|pl| pl.signed_distance(c) >= -pl.normal.abs().dot(h))
            }

            /// The planes in test order; the far one optional.
            #[inline]
            fn plane_list(&self) -> [Option<$Plane>; 6] {
                [
                    Some(self.left),
                    Some(self.right),
                    Some(self.bottom),
                    Some(self.top),
                    Some(self.near),
                    self.far,
                ]
            }
        }

        // No padding (DECISIONS #23).
        const _: () = assert!(core::mem::size_of::<$Aabb>() == 6 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::size_of::<$Sphere>() == 4 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::size_of::<$Plane>() == 4 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::size_of::<$Ray>() == 6 * core::mem::size_of::<$T>());
    };
}

/// An axis-aligned bounding box of `f32`: `min` and `max` corners, 24 bytes, aligned to 4. A
/// **closed** box (faces included); [`Aabb::EMPTY`] (+∞, −∞) is the empty box and the identity
/// of [`union`](Aabb::union).
///
/// ```
/// use pragma_math::{Aabb, Affine3, Vec3};
/// let mesh = Aabb::try_from_points(&[Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 2.0, 1.0)]).unwrap();
/// let world = mesh.transform(Affine3::from_translation(Vec3::new(10.0, 0.0, 0.0)));
/// assert_eq!(world.center(), Vec3::new(10.0, 1.0, 0.0));
/// assert!(world.intersects_aabb(Aabb::from_min_max(Vec3::new(11.0, 2.0, 1.0), Vec3::splat(20.0))));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Aabb {
    /// The corner with the smallest coordinates.
    pub min: Vec3,
    /// The corner with the largest coordinates.
    pub max: Vec3,
}

/// An axis-aligned bounding box of `f64`: 48 bytes, aligned to 8.
///
/// ```
/// use pragma_math::{DAabb, DVec3};
/// let b = DAabb::from_center_half_extents(DVec3::new(1e9, 0.0, 0.0), DVec3::ONE);
/// assert!(b.contains_point(DVec3::new(1e9 + 0.5, 0.0, 0.0)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DAabb {
    /// The corner with the smallest coordinates.
    pub min: DVec3,
    /// The corner with the largest coordinates.
    pub max: DVec3,
}

/// A sphere of `f32`: center and radius, 16 bytes, aligned to 4. **Closed** (the surface
/// included); a negative or NaN radius makes it empty.
///
/// ```
/// use pragma_math::{Ray, Sphere, Vec3};
/// let s = Sphere::new(Vec3::new(0.0, 0.0, -10.0), 1.0);
/// assert!(s.contains_point(Vec3::new(0.0, 1.0, -10.0)));
/// assert_eq!(Ray::new(Vec3::ZERO, Vec3::FORWARD).intersect_sphere(s), Some(9.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Sphere {
    /// The center.
    pub center: Vec3,
    /// The radius; negative or NaN: empty.
    pub radius: f32,
}

/// A sphere of `f64`: 32 bytes, aligned to 8.
///
/// ```
/// use pragma_math::{DSphere, DVec3};
/// assert!(DSphere::new(DVec3::ZERO, 1.0).intersects_sphere(DSphere::new(DVec3::X * 2.0, 1.0)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DSphere {
    /// The center.
    pub center: DVec3,
    /// The radius; negative or NaN: empty.
    pub radius: f64,
}

/// A plane of `f32`: the points `p` with `normal·p + d = 0`, 16 bytes, aligned to 4; the
/// signed distance `normal·p + d` is positive on the side the normal points to (metric for a
/// unit normal).
///
/// ```
/// use pragma_math::{Plane, Ray, Vec3};
/// let ground = Plane::from_point_normal(Vec3::ZERO, Vec3::UP);
/// let ray = Ray::new(Vec3::new(0.0, 10.0, 0.0), Vec3::new(1.0, -1.0, 0.0));
/// assert_eq!(ray.intersect_plane(ground).map(|t| ray.at(t)), Some(Vec3::new(10.0, 0.0, 0.0)));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Plane {
    /// The normal; unit length for metric distances.
    pub normal: Vec3,
    /// The offset: `−normal·p` for any point `p` of the plane.
    pub d: f32,
}

/// A plane of `f64`: 32 bytes, aligned to 8.
///
/// ```
/// use pragma_math::{DPlane, DVec3};
/// assert_eq!(DPlane::from_normal_d(DVec3::Y, -1.0).signed_distance(DVec3::ZERO), -1.0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct DPlane {
    /// The normal; unit length for metric distances.
    pub normal: DVec3,
    /// The offset: `−normal·p` for any point `p` of the plane.
    pub d: f64,
}

/// A ray of `f32`: an origin and a direction (not necessarily unit), 24 bytes, aligned to 4.
/// Hits are reported as the parameter `t ≥ 0` of [`at`](Ray::at) — picking and gizmo hit tests
/// compare `t` across objects.
///
/// ```
/// use pragma_math::{Aabb, Ray, Vec3};
/// let ray = Ray::new(Vec3::new(0.0, 1.0, 10.0), Vec3::FORWARD);
/// let crate_box = Aabb::from_min_max(Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 2.0, 1.0));
/// assert_eq!(ray.intersect_aabb(crate_box).map(|t| ray.at(t)), Some(Vec3::new(0.0, 1.0, 1.0)));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Ray {
    /// The start of the ray.
    pub origin: Vec3,
    /// The direction; hit parameters are in units of its length.
    pub direction: Vec3,
}

/// A ray of `f64`: 48 bytes, aligned to 8.
///
/// ```
/// use pragma_math::{DRay, DVec3};
/// assert_eq!(DRay::new(DVec3::ZERO, DVec3::X).at(2.0), DVec3::X * 2.0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct DRay {
    /// The start of the ray.
    pub origin: DVec3,
    /// The direction; hit parameters are in units of its length.
    pub direction: DVec3,
}

/// A view frustum of `f32` (DECISIONS #19): five planes and an optional far plane, normals
/// pointing inside — a reverse-Z infinite projection has no far plane.
///
/// Built from a view-projection matrix by
/// [`from_view_projection`](Frustum::from_view_projection); tests points, spheres and boxes
/// (`Inside` / `Intersecting` / `Outside`), conservatively near the edges. [`Default`] has
/// zero planes: every bound is `Intersecting`, nothing is culled.
///
/// ```
/// use pragma_math::{Aabb, Containment, Frustum, Mat4, Sphere, Vec3};
/// let view = Mat4::look_at_rh(Vec3::new(0.0, 2.0, 10.0), Vec3::ZERO, Vec3::UP);
/// let proj = Mat4::perspective_infinite_reverse_rh(1.0, 16.0 / 9.0, 0.1);
/// let frustum = Frustum::from_view_projection(proj * view);
/// assert!(frustum.far.is_none());
/// assert_eq!(frustum.test_sphere(Sphere::new(Vec3::ZERO, 1.0)), Containment::Inside);
/// assert_eq!(frustum.test_aabb(Aabb::from_center_half_extents(Vec3::new(0.0, 0.0, 20.0), Vec3::ONE)), Containment::Outside);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frustum {
    /// The plane of `x = −w` in clip space.
    pub left: Plane,
    /// The plane of `x = w`.
    pub right: Plane,
    /// The plane of `y = −w`.
    pub bottom: Plane,
    /// The plane of `y = w`.
    pub top: Plane,
    /// The near plane: depth 0, or depth 1 for a reverse-Z infinite projection.
    pub near: Plane,
    /// The far plane; `None` when it is at infinity.
    pub far: Option<Plane>,
}

/// A view frustum of `f64`, from a [`DMat4`] view-projection matrix.
///
/// ```
/// use pragma_math::{DFrustum, DMat4, DVec3};
/// let f = DFrustum::from_view_projection(DMat4::perspective_rh(1.0, 1.0, 0.1, 100.0));
/// assert!(f.contains_point(DVec3::new(0.0, 0.0, -50.0)) && !f.contains_point(DVec3::new(0.0, 0.0, -150.0)));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DFrustum {
    /// The plane of `x = −w` in clip space.
    pub left: DPlane,
    /// The plane of `x = w`.
    pub right: DPlane,
    /// The plane of `y = −w`.
    pub bottom: DPlane,
    /// The plane of `y = w`.
    pub top: DPlane,
    /// The near plane: depth 0, or depth 1 for a reverse-Z infinite projection.
    pub near: DPlane,
    /// The far plane; `None` when it is at infinity.
    pub far: Option<DPlane>,
}

bounds!(
    f32, Vec3, Vec4, Mat4, Affine3, Aabb, Sphere, Plane, Ray, Frustum
);
bounds!(
    f64, DVec3, DVec4, DMat4, DAffine3, DAabb, DSphere, DPlane, DRay, DFrustum
);
