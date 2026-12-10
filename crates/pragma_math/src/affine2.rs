//! 2D affine transforms: `Affine2` (`f32`) and `DAffine2` (`f64`) (DECISIONS #19, #30).
//!
//! A 2×2 linear part and a translation: `p ↦ matrix2 * p + translation`. Composition is exact
//! in form (any scale, rotation and shear), `a * b` applies `b` first — the UI's widget
//! transforms, sprites, 2D cameras.

use crate::{DMat2, DMat3, DRect, DVec2, Mat2, Mat3, Rect, Vec2};

macro_rules! affine2 {
    ($A:ident, $T:ident, $V2:ident, $M2:ident, $M3:ident, $R:ident) => {
        impl $A {
            /// The identity.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "assert_eq!(A::IDENTITY.transform_point2(V2::ONE), V2::ONE);")]
            pub const IDENTITY: Self = Self { matrix2: $M2::IDENTITY, translation: $V2::ZERO };

            /// All zeros: maps every point to the origin.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "assert_eq!(A::ZERO.transform_point2(V2::ONE), V2::ZERO);")]
            pub const ZERO: Self = Self { matrix2: $M2::ZERO, translation: $V2::ZERO };

            /// All components NaN.
            ///
            #[doc = exm!([$A as A], $T, "assert!(A::NAN.is_nan());")]
            pub const NAN: Self = Self { matrix2: $M2::NAN, translation: $V2::NAN };

            /// The transform with the linear part `matrix2` and the translation
            /// `translation`.
            ///
            #[doc = exm!([$A as A, $M2 as M2, $V2 as V2], $T, "assert_eq!(A::from_mat2_translation(M2::IDENTITY, V2::ZERO), A::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_mat2_translation(matrix2: $M2, translation: $V2) -> Self {
                Self { matrix2, translation }
            }

            /// The linear map `matrix2`, no translation.
            ///
            #[doc = exm!([$A as A, $M2 as M2], $T, "assert_eq!(A::from_mat2(M2::IDENTITY), A::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_mat2(matrix2: $M2) -> Self {
                Self { matrix2, translation: $V2::ZERO }
            }

            /// The translation by `translation`.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "assert_eq!(A::from_translation(V2::X).transform_point2(V2::Y), V2::ONE);")]
            #[inline]
            #[must_use]
            pub const fn from_translation(translation: $V2) -> Self {
                Self { matrix2: $M2::IDENTITY, translation }
            }

            #[doc = concat!("The rotation by `angle` radians, counter-clockwise ([`", stringify!($M2), "::from_angle`]).")]
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "assert!(A::from_angle(T::FRAC_PI_2).transform_point2(V2::X).abs_diff_eq(V2::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_angle(angle: $T) -> Self {
                Self::from_mat2($M2::from_angle(angle))
            }

            /// The scale by `scale.x` along X and `scale.y` along Y.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "assert_eq!(A::from_scale(V2::new(2.0, 3.0)).transform_point2(V2::ONE), V2::new(2.0, 3.0));")]
            #[inline]
            #[must_use]
            pub fn from_scale(scale: $V2) -> Self {
                Self::from_mat2($M2::from_scale(scale))
            }

            /// The shear `(x, y) ↦ (x + shear.x·y, y + shear.y·x)`: columns `(1, shear.y)`
            /// and `(shear.x, 1)`.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "let a = A::from_shear(V2::new(0.5, 0.0));", "assert_eq!(a.transform_point2(V2::new(0.0, 2.0)), V2::new(1.0, 2.0));")]
            #[inline]
            #[must_use]
            pub fn from_shear(shear: $V2) -> Self {
                Self::from_mat2($M2::from_cols($V2::new(1.0, shear.y), $V2::new(shear.x, 1.0)))
            }

            /// Scale, then rotation, then translation:
            #[doc = concat!("`translation * rotation * scale`, the linear part [`", stringify!($M2), "::from_scale_angle`].")]
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "let a = A::from_scale_angle_translation(V2::splat(2.0), T::FRAC_PI_2, V2::X);", "assert!(a.transform_point2(V2::X).abs_diff_eq(V2::new(1.0, 2.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_scale_angle_translation(scale: $V2, angle: $T, translation: $V2) -> Self {
                Self { matrix2: $M2::from_scale_angle(scale, angle), translation }
            }

            #[doc = concat!("The affine part of a 2D homogeneous [`", stringify!($M3), "`]: the upper-left 2×2 block and")]
            /// the `xy` of the last column. The last row is ignored (assumed `(0, 0, 1)`).
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "let a = A::from_translation(V2::new(3.0, 4.0));", "assert_eq!(A::from_mat3(a.to_mat3()), a);")]
            #[inline]
            #[must_use]
            pub fn from_mat3(m: $M3) -> Self {
                Self {
                    matrix2: $M2::from_cols(m.x_axis.xy(), m.y_axis.xy()),
                    translation: m.z_axis.xy(),
                }
            }

            #[doc = concat!("The 2D homogeneous [`", stringify!($M3), "`]: columns `(matrix2.x_axis, 0)`,")]
            /// `(matrix2.y_axis, 0)`, `(translation, 1)` — in `f32`, a WGSL `mat3x3<f32>`
            /// uniform through [`Mat3::write_wgsl_bytes`](crate::Mat3::write_wgsl_bytes).
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "let a = A::from_translation(V2::new(3.0, 4.0));", "assert_eq!(a.to_mat3().transform_point2(V2::ZERO), V2::new(3.0, 4.0));")]
            #[inline]
            #[must_use]
            pub fn to_mat3(self) -> $M3 {
                $M3::from_cols(
                    self.matrix2.x_axis.extend(0.0),
                    self.matrix2.y_axis.extend(0.0),
                    self.translation.extend(1.0),
                )
            }

            /// The point `p` transformed: `matrix2 * p + translation`, i.e.
            /// `(x_axis·p.x + y_axis·p.y) + translation`.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "let a = A::from_scale_angle_translation(V2::ONE, 0.0, V2::new(5.0, 0.0));", "assert_eq!(a.transform_point2(V2::ONE), V2::new(6.0, 1.0));")]
            #[inline]
            #[must_use]
            pub fn transform_point2(self, p: $V2) -> $V2 {
                self.matrix2.mul_vec(p) + self.translation
            }

            /// The direction `v` transformed by the linear part only.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "assert_eq!(A::from_translation(V2::X).transform_vector2(V2::Y), V2::Y);")]
            #[inline]
            #[must_use]
            pub fn transform_vector2(self, v: $V2) -> $V2 {
                self.matrix2.mul_vec(v)
            }

            /// `self * rhs`, applying `rhs` first: the linear part `self.matrix2 *
            /// rhs.matrix2`, the translation `self.matrix2 * rhs.translation +
            /// self.translation`.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "let a = A::from_translation(V2::X);", "let b = A::from_scale(V2::splat(2.0));", "assert_eq!((a * b).transform_point2(V2::ONE), a.transform_point2(b.transform_point2(V2::ONE)));")]
            #[inline]
            #[must_use]
            pub fn mul_affine(self, rhs: Self) -> Self {
                Self {
                    matrix2: self.matrix2.mul_mat(rhs.matrix2),
                    translation: self.transform_point2(rhs.translation),
                }
            }

            #[doc = concat!("The inverse transform, or `None` if the linear part is singular ([`", stringify!($M2), "::try_inverse`],")]
            /// the relative test of DECISIONS #30) or the result is not finite: the linear part
            /// `m⁻¹`, the translation `−(m⁻¹ * translation)`.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "let a = A::from_scale_angle_translation(V2::new(2.0, 0.5), 0.3, V2::new(4.0, -1.0));", "let p = V2::new(1.0, 2.0);", "assert!(a.try_inverse().unwrap().transform_point2(a.transform_point2(p)).abs_diff_eq(p, 1e-5));", "assert_eq!(A::from_scale(V2::new(1.0, 0.0)).try_inverse(), None);")]
            #[inline]
            #[must_use]
            pub fn try_inverse(self) -> Option<Self> {
                let m = self.matrix2.try_inverse()?;
                let inv = Self { matrix2: m, translation: -m.mul_vec(self.translation) };
                if inv.is_finite() { Some(inv) } else { None }
            }

            /// The bounding rectangle of the transformed `rect`: the component-wise `min` and
            /// `max` of its four transformed corners (`min`, `(max.x, min.y)`,
            /// `(min.x, max.y)`, `max`, folded in that order). Exact for translations and
            /// scales; for rotations and shears it is the smallest axis-aligned rectangle around
            /// the transformed one. An empty `rect` — or a transformed corner that is NaN — gives
            #[doc = concat!("[`", stringify!($R), "::ZERO`], the empty rectangle that [`", stringify!($R), "::union`] ignores (DECISIONS #29, #30).")]
            ///
            #[doc = exm!([$A as A, $V2 as V2, $R as R], $T, "let r = R::from_min_max(V2::ZERO, V2::new(2.0, 1.0));", "let moved = A::from_translation(V2::new(10.0, 20.0)).transform_rect(r);", "assert_eq!(moved, R::from_min_max(V2::new(10.0, 20.0), V2::new(12.0, 21.0)));", "let turned = A::from_angle(T::FRAC_PI_2).transform_rect(r);", "assert!(turned.min.abs_diff_eq(V2::new(-1.0, 0.0), 1e-6) && turned.max.abs_diff_eq(V2::new(0.0, 2.0), 1e-6));", "assert_eq!(A::IDENTITY.transform_rect(R::ZERO), R::ZERO);")]
            #[inline]
            #[must_use]
            pub fn transform_rect(self, rect: $R) -> $R {
                if rect.is_empty() {
                    return $R::ZERO;
                }
                let a = self.transform_point2(rect.min);
                let b = self.transform_point2($V2::new(rect.max.x, rect.min.y));
                let c = self.transform_point2($V2::new(rect.min.x, rect.max.y));
                let d = self.transform_point2(rect.max);
                if a.is_nan() || b.is_nan() || c.is_nan() || d.is_nan() {
                    return $R::ZERO;
                }
                $R::from_min_max(a.min(b).min(c).min(d), a.max(b).max(c).max(d))
            }

            /// `true` if every component is finite.
            ///
            #[doc = exm!([$A as A], $T, "assert!(A::IDENTITY.is_finite());", "assert!(!A::NAN.is_finite());")]
            #[inline]
            #[must_use]
            pub fn is_finite(self) -> bool {
                self.matrix2.is_finite() && self.translation.is_finite()
            }

            /// `true` if any component is NaN.
            ///
            #[doc = exm!([$A as A], $T, "assert!(A::NAN.is_nan());", "assert!(!A::IDENTITY.is_nan());")]
            #[inline]
            #[must_use]
            pub fn is_nan(self) -> bool {
                self.matrix2.is_nan() || self.translation.is_nan()
            }

            /// `true` if every component differs from `rhs`'s by at most `max_abs_diff`.
            ///
            #[doc = exm!([$A as A, $V2 as V2], $T, "assert!(A::IDENTITY.abs_diff_eq(A::from_translation(V2::X * 1e-7), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: $T) -> bool {
                self.matrix2.abs_diff_eq(rhs.matrix2, max_abs_diff)
                    && self.translation.abs_diff_eq(rhs.translation, max_abs_diff)
            }

            /// `[m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y, t.x, t.y]`: the columns of
            /// the linear part, then the translation.
            ///
            #[doc = exm!([$A as A], $T, "assert_eq!(A::IDENTITY.to_cols_array(), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_cols_array(self) -> [$T; 6] {
                let (m, t) = (self.matrix2, self.translation);
                [m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y, t.x, t.y]
            }

            /// The inverse of [`to_cols_array`](Self::to_cols_array).
            ///
            #[doc = exm!([$A as A], $T, "assert_eq!(A::from_cols_array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]), A::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_cols_array(a: [$T; 6]) -> Self {
                let [m00, m10, m01, m11, tx, ty] = a;
                Self {
                    matrix2: $M2 { x_axis: $V2 { x: m00, y: m10 }, y_axis: $V2 { x: m01, y: m11 } },
                    translation: $V2 { x: tx, y: ty },
                }
            }

            /// The size of the byte encoding: six scalars.
            ///
            #[doc = exm!([$A as A], $T, "assert_eq!(A::BYTE_LEN, 6 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_cols_array`](Self::to_cols_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18); `None`, writing
            /// nothing, if `out` is shorter.
            ///
            #[doc = exm!([$A as A], $T, "let mut buf = [0u8; 64];", "assert_eq!(A::IDENTITY.write_le_bytes(&mut buf), Some(()));", "assert_eq!(A::from_le_bytes(&buf), Some(A::IDENTITY));", "assert_eq!(A::IDENTITY.write_le_bytes(&mut buf[..A::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::BYTE_LEN)?;
                let (m, t) = out.split_at_mut_checked($M2::BYTE_LEN)?;
                self.matrix2.write_le_bytes(m)?;
                self.translation.write_le_bytes(t)
            }

            /// Reads a transform written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$A as A], $T, "assert_eq!(A::from_le_bytes(&[0u8; 5]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let bytes = bytes.get(..Self::BYTE_LEN)?;
                let (m, t) = bytes.split_at_checked($M2::BYTE_LEN)?;
                Some(Self { matrix2: $M2::from_le_bytes(m)?, translation: $V2::from_le_bytes(t)? })
            }
        }

        impl Default for $A {
            /// [`IDENTITY`](Self::IDENTITY).
            #[inline]
            fn default() -> Self {
                Self::IDENTITY
            }
        }

        impl core::ops::Mul for $A {
            type Output = Self;
            /// [`mul_affine`](Self::mul_affine).
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                self.mul_affine(rhs)
            }
        }

        impl core::ops::MulAssign for $A {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = self.mul_affine(rhs);
            }
        }

        // The linear part, then the translation; no padding (DECISIONS #23).
        const _: () = assert!(core::mem::size_of::<$A>() == 6 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::align_of::<$A>() == core::mem::align_of::<$T>());
    };
}

/// A 2D affine transform of `f32` (DECISIONS #19): a 2×2 linear part and a translation, 24
/// bytes, aligned to 4. `p ↦ matrix2 * p + translation`; `a * b` applies `b` first.
///
/// ```
/// use pragma_math::{Affine2, Rect, Vec2};
/// let widget = Affine2::from_translation(Vec2::new(100.0, 50.0)) * Affine2::from_scale(Vec2::splat(2.0));
/// assert_eq!(widget.transform_point2(Vec2::ONE), Vec2::new(102.0, 52.0));
/// let local = widget.try_inverse().unwrap().transform_point2(Vec2::new(102.0, 52.0));
/// assert_eq!(local, Vec2::ONE);
/// let bounds = widget.transform_rect(Rect::from_min_size(Vec2::ZERO, Vec2::new(10.0, 5.0)));
/// assert_eq!(bounds.size(), Vec2::new(20.0, 10.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Affine2 {
    /// The linear part: scale, rotation, shear.
    pub matrix2: Mat2,
    /// The translation, applied after the linear part.
    pub translation: Vec2,
}

/// A 2D affine transform of `f64`: 48 bytes, aligned to 8. For large canvases and tools.
///
/// ```
/// use pragma_math::{DAffine2, DVec2};
/// let a = DAffine2::from_translation(DVec2::new(1e9, 0.0));
/// assert_eq!(a.transform_point2(DVec2::new(0.5, 0.0)).x, 1_000_000_000.5);
/// assert_eq!(a.as_affine2().as_daffine2(), a);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DAffine2 {
    /// The linear part: scale, rotation, shear.
    pub matrix2: DMat2,
    /// The translation, applied after the linear part.
    pub translation: DVec2,
}

affine2!(Affine2, f32, Vec2, Mat2, Mat3, Rect);
affine2!(DAffine2, f64, DVec2, DMat2, DMat3, DRect);

impl Affine2 {
    /// To [`DAffine2`]: exact.
    ///
    /// ```
    /// use pragma_math::{Affine2, DAffine2};
    /// assert_eq!(Affine2::IDENTITY.as_daffine2(), DAffine2::IDENTITY);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_daffine2(self) -> DAffine2 {
        DAffine2 {
            matrix2: self.matrix2.as_dmat2(),
            translation: self.translation.as_dvec2(),
        }
    }
}

impl DAffine2 {
    /// To [`Affine2`]: each component rounded to the nearest `f32` (the explicit narrowing of
    /// DECISIONS #10).
    ///
    /// ```
    /// use pragma_math::{DAffine2, DVec2};
    /// assert_eq!(DAffine2::from_translation(DVec2::splat(0.1)).as_affine2().translation.x, 0.1f32);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_affine2(self) -> Affine2 {
        Affine2 {
            matrix2: self.matrix2.as_mat2(),
            translation: self.translation.as_vec2(),
        }
    }
}

impl From<Affine2> for DAffine2 {
    #[inline]
    fn from(a: Affine2) -> Self {
        a.as_daffine2()
    }
}
