//! 3D affine transforms: `Affine3` (`f32`) and `DAffine3` (`f64`) (DECISIONS #16, #31).
//!
//! A 3×3 linear part and a translation: `p ↦ matrix3 * p + translation`. Composition is exact
//! in form (any scale, rotation and shear), `a * b` applies `b` first, so a world transform is
//! `parent * local` — the global transforms of the runtime's hierarchy, camera-relative
//! transforms of the renderer ([`LargeTransform::relative_to`](crate::LargeTransform::relative_to)).
//! [`Mat4`](crate::Mat4) stays for projections and GPU upload.

use crate::{DMat3, DMat4, DQuat, DVec3, Mat3, Mat4, Quat, Vec3};

macro_rules! affine3 {
    ($A:ident, $T:ident, $V3:ident, $M3:ident, $M4:ident, $Q:ident) => {
        impl $A {
            /// The identity.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert_eq!(A::IDENTITY.transform_point3(V3::ONE), V3::ONE);")]
            pub const IDENTITY: Self = Self { matrix3: $M3::IDENTITY, translation: $V3::ZERO };

            /// All zeros: maps every point to the origin.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert_eq!(A::ZERO.transform_point3(V3::ONE), V3::ZERO);")]
            pub const ZERO: Self = Self { matrix3: $M3::ZERO, translation: $V3::ZERO };

            /// All components NaN.
            ///
            #[doc = exm!([$A as A], $T, "assert!(A::NAN.is_nan());")]
            pub const NAN: Self = Self { matrix3: $M3::NAN, translation: $V3::NAN };

            /// The transform with the linear part `matrix3` and the translation `translation`.
            ///
            #[doc = exm!([$A as A, $M3 as M3, $V3 as V3], $T, "assert_eq!(A::from_mat3_translation(M3::IDENTITY, V3::ZERO), A::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_mat3_translation(matrix3: $M3, translation: $V3) -> Self {
                Self { matrix3, translation }
            }

            /// The linear map `matrix3`, no translation.
            ///
            #[doc = exm!([$A as A, $M3 as M3], $T, "assert_eq!(A::from_mat3(M3::IDENTITY), A::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_mat3(matrix3: $M3) -> Self {
                Self { matrix3, translation: $V3::ZERO }
            }

            /// The translation by `translation`.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert_eq!(A::from_translation(V3::X).transform_point3(V3::Y), V3::new(1.0, 1.0, 0.0));")]
            #[inline]
            #[must_use]
            pub const fn from_translation(translation: $V3) -> Self {
                Self { matrix3: $M3::IDENTITY, translation }
            }

            /// The scale by `scale` along each axis.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert_eq!(A::from_scale(V3::new(2.0, 3.0, 4.0)).transform_point3(V3::ONE), V3::new(2.0, 3.0, 4.0));")]
            #[inline]
            #[must_use]
            pub fn from_scale(scale: $V3) -> Self {
                Self::from_mat3($M3::from_scale(scale))
            }

            #[doc = concat!("The rotation of a **unit** quaternion ([`", stringify!($M3), "::from_quat`]).")]
            ///
            #[doc = exm!([$A as A, $Q as Q, $V3 as V3], $T, "let a = A::from_quat(Q::from_rotation_y(T::FRAC_PI_2));", "assert!(a.transform_vector3(V3::Z).abs_diff_eq(V3::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_quat(rotation: $Q) -> Self {
                Self::from_mat3($M3::from_quat(rotation))
            }

            #[doc = concat!("The rotation by `angle` radians about the **unit** `axis` ([`", stringify!($M3), "::from_axis_angle`]).")]
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert!(A::from_axis_angle(V3::Z, T::FRAC_PI_2).transform_vector3(V3::X).abs_diff_eq(V3::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_axis_angle(axis: $V3, angle: $T) -> Self {
                Self::from_mat3($M3::from_axis_angle(axis, angle))
            }

            #[doc = concat!("The rotation by `angle` radians about +X ([`", stringify!($M3), "::from_rotation_x`]).")]
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert!(A::from_rotation_x(T::FRAC_PI_2).transform_vector3(V3::Y).abs_diff_eq(V3::Z, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_x(angle: $T) -> Self {
                Self::from_mat3($M3::from_rotation_x(angle))
            }

            #[doc = concat!("The rotation by `angle` radians about +Y ([`", stringify!($M3), "::from_rotation_y`]).")]
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert!(A::from_rotation_y(T::FRAC_PI_2).transform_vector3(V3::Z).abs_diff_eq(V3::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_y(angle: $T) -> Self {
                Self::from_mat3($M3::from_rotation_y(angle))
            }

            #[doc = concat!("The rotation by `angle` radians about +Z ([`", stringify!($M3), "::from_rotation_z`]).")]
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert!(A::from_rotation_z(T::FRAC_PI_2).transform_vector3(V3::X).abs_diff_eq(V3::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_z(angle: $T) -> Self {
                Self::from_mat3($M3::from_rotation_z(angle))
            }

            /// Rotation, then translation: `translation * rotation`.
            ///
            #[doc = exm!([$A as A, $Q as Q, $V3 as V3], $T, "let a = A::from_rotation_translation(Q::from_rotation_z(T::FRAC_PI_2), V3::X);", "assert!(a.transform_point3(V3::X).abs_diff_eq(V3::new(1.0, 1.0, 0.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_translation(rotation: $Q, translation: $V3) -> Self {
                Self { matrix3: $M3::from_quat(rotation), translation }
            }

            /// Scale, then rotation, then translation (TRS, glTF's order):
            /// `translation * rotation * scale`. The linear columns are the rotation's columns
            #[doc = concat!("times `scale.x`, `scale.y`, `scale.z`, as in [`", stringify!($M4), "::from_scale_rotation_translation`].")]
            ///
            #[doc = exm!([$A as A, $Q as Q, $V3 as V3], $T, "let a = A::from_scale_rotation_translation(V3::splat(2.0), Q::IDENTITY, V3::Y);", "assert_eq!(a.transform_point3(V3::X), V3::new(2.0, 1.0, 0.0));")]
            #[inline]
            #[must_use]
            pub fn from_scale_rotation_translation(scale: $V3, rotation: $Q, translation: $V3) -> Self {
                let r = $M3::from_quat(rotation);
                Self {
                    matrix3: $M3::from_cols(r.x_axis * scale.x, r.y_axis * scale.y, r.z_axis * scale.z),
                    translation,
                }
            }

            #[doc = concat!("The affine part of a [`", stringify!($M4), "`]: the upper-left 3×3 block and the `xyz` of")]
            /// the last column. The last row is ignored (assumed `(0, 0, 0, 1)`), so a
            /// projection loses its perspective here.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "let a = A::from_translation(V3::new(3.0, 4.0, 5.0));", "assert_eq!(A::from_mat4(a.to_mat4()), a);")]
            #[inline]
            #[must_use]
            pub fn from_mat4(m: $M4) -> Self {
                Self { matrix3: $M3::from_mat4(m), translation: m.w_axis.truncate() }
            }

            #[doc = concat!("The [`", stringify!($M4), "`] with columns `(matrix3.x_axis, 0)`, `(matrix3.y_axis, 0)`,")]
            /// `(matrix3.z_axis, 0)`, `(translation, 1)`: for GPU upload and for composing with
            /// a view-projection matrix.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "let a = A::from_translation(V3::new(3.0, 4.0, 5.0));", "assert_eq!(a.to_mat4().transform_point3(V3::ZERO), V3::new(3.0, 4.0, 5.0));")]
            #[inline]
            #[must_use]
            pub fn to_mat4(self) -> $M4 {
                $M4::from_cols(
                    self.matrix3.x_axis.extend(0.0),
                    self.matrix3.y_axis.extend(0.0),
                    self.matrix3.z_axis.extend(0.0),
                    self.translation.extend(1.0),
                )
            }

            /// The scale, rotation and translation of an affine transform without shear,
            #[doc = concat!("as [`", stringify!($M4), "::to_scale_rotation_translation`] (a mirror is a negative X scale);")]
            /// `None` if the linear part is singular by the relative test of DECISIONS #30 or
            /// not finite.
            ///
            #[doc = exm!([$A as A, $Q as Q, $V3 as V3], $T, "let q = Q::from_rotation_x(0.5);", "let a = A::from_scale_rotation_translation(V3::new(1.0, 2.0, 3.0), q, V3::Z);", "let (s, r, t) = a.to_scale_rotation_translation().unwrap();", "assert!(s.abs_diff_eq(V3::new(1.0, 2.0, 3.0), 1e-5) && r.abs_diff_eq(q, 1e-5) && t == V3::Z);", "assert_eq!(A::ZERO.to_scale_rotation_translation(), None);")]
            #[inline]
            #[must_use]
            pub fn to_scale_rotation_translation(self) -> Option<($V3, $Q, $V3)> {
                self.to_mat4().to_scale_rotation_translation()
            }

            /// The point `p` transformed: `matrix3 * p + translation`, i.e.
            /// `((x_axis·p.x + y_axis·p.y) + z_axis·p.z) + translation` — the same operations,
            #[doc = concat!("in the same order, as [`", stringify!($M4), "::transform_point3`] of [`to_mat4`](Self::to_mat4).")]
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "let a = A::from_translation(V3::new(5.0, 0.0, 0.0));", "assert_eq!(a.transform_point3(V3::ONE), V3::new(6.0, 1.0, 1.0));")]
            #[inline]
            #[must_use]
            pub fn transform_point3(self, p: $V3) -> $V3 {
                self.matrix3.mul_vec(p) + self.translation
            }

            /// The direction `v` transformed by the linear part only:
            /// `(x_axis·v.x + y_axis·v.y) + z_axis·v.z`. Normals need the inverse transpose.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert_eq!(A::from_translation(V3::X).transform_vector3(V3::Y), V3::Y);")]
            #[inline]
            #[must_use]
            pub fn transform_vector3(self, v: $V3) -> $V3 {
                self.matrix3.mul_vec(v)
            }

            /// `self * rhs`, applying `rhs` first: the linear part `self.matrix3 *
            /// rhs.matrix3`, the translation `self.matrix3 * rhs.translation +
            /// self.translation`. Exact in form: any scale, rotation and shear compose
            /// (DECISIONS #16).
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "let parent = A::from_translation(V3::X);", "let local = A::from_scale(V3::splat(2.0));", "let p = V3::ONE;", "assert_eq!((parent * local).transform_point3(p), parent.transform_point3(local.transform_point3(p)));")]
            #[inline]
            #[must_use]
            pub fn mul_affine(self, rhs: Self) -> Self {
                Self {
                    matrix3: self.matrix3.mul_mat(rhs.matrix3),
                    translation: self.transform_point3(rhs.translation),
                }
            }

            #[doc = concat!("The inverse transform, or `None` if the linear part is singular ([`", stringify!($M3), "::try_inverse`],")]
            /// the relative test of DECISIONS #30) or the result is not finite: the linear part
            /// `m⁻¹`, the translation `−(m⁻¹ * translation)`.
            ///
            #[doc = exm!([$A as A, $Q as Q, $V3 as V3], $T, "let a = A::from_scale_rotation_translation(V3::new(2.0, 0.5, 1.0), Q::from_rotation_y(0.3), V3::new(4.0, -1.0, 2.0));", "let p = V3::new(1.0, 2.0, 3.0);", "assert!(a.try_inverse().unwrap().transform_point3(a.transform_point3(p)).abs_diff_eq(p, 1e-5));", "assert_eq!(A::from_scale(V3::new(1.0, 0.0, 1.0)).try_inverse(), None);")]
            #[inline]
            #[must_use]
            pub fn try_inverse(self) -> Option<Self> {
                let m = self.matrix3.try_inverse()?;
                let inv = Self { matrix3: m, translation: -m.mul_vec(self.translation) };
                if inv.is_finite() { Some(inv) } else { None }
            }

            /// `true` if every component is finite.
            ///
            #[doc = exm!([$A as A], $T, "assert!(A::IDENTITY.is_finite());", "assert!(!A::NAN.is_finite());")]
            #[inline]
            #[must_use]
            pub fn is_finite(self) -> bool {
                self.matrix3.is_finite() && self.translation.is_finite()
            }

            /// `true` if any component is NaN.
            ///
            #[doc = exm!([$A as A], $T, "assert!(A::NAN.is_nan());", "assert!(!A::IDENTITY.is_nan());")]
            #[inline]
            #[must_use]
            pub fn is_nan(self) -> bool {
                self.matrix3.is_nan() || self.translation.is_nan()
            }

            /// `true` if every component differs from `rhs`'s by at most `max_abs_diff`.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "assert!(A::IDENTITY.abs_diff_eq(A::from_translation(V3::X * 1e-7), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: $T) -> bool {
                self.matrix3.abs_diff_eq(rhs.matrix3, max_abs_diff)
                    && self.translation.abs_diff_eq(rhs.translation, max_abs_diff)
            }

            /// The twelve components: the columns of the linear part, then the translation.
            ///
            #[doc = exm!([$A as A], $T, "assert_eq!(A::IDENTITY.to_cols_array(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_cols_array(self) -> [$T; 12] {
                let (m, t) = (self.matrix3, self.translation);
                let (x, y, z) = (m.x_axis, m.y_axis, m.z_axis);
                [x.x, x.y, x.z, y.x, y.y, y.z, z.x, z.y, z.z, t.x, t.y, t.z]
            }

            /// The inverse of [`to_cols_array`](Self::to_cols_array).
            ///
            #[doc = exm!([$A as A], $T, "assert_eq!(A::from_cols_array(A::IDENTITY.to_cols_array()), A::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_cols_array(a: [$T; 12]) -> Self {
                let [m00, m10, m20, m01, m11, m21, m02, m12, m22, tx, ty, tz] = a;
                Self {
                    matrix3: $M3 {
                        x_axis: $V3 { x: m00, y: m10, z: m20 },
                        y_axis: $V3 { x: m01, y: m11, z: m21 },
                        z_axis: $V3 { x: m02, y: m12, z: m22 },
                    },
                    translation: $V3 { x: tx, y: ty, z: tz },
                }
            }

            /// The size of the byte encoding: twelve scalars.
            ///
            #[doc = exm!([$A as A], $T, "assert_eq!(A::BYTE_LEN, 12 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_cols_array`](Self::to_cols_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18); `None`, writing
            /// nothing, if `out` is shorter.
            ///
            #[doc = exm!([$A as A], $T, "let mut buf = [0u8; 128];", "assert_eq!(A::IDENTITY.write_le_bytes(&mut buf), Some(()));", "assert_eq!(A::from_le_bytes(&buf), Some(A::IDENTITY));", "assert_eq!(A::IDENTITY.write_le_bytes(&mut buf[..A::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::BYTE_LEN)?;
                let (m, t) = out.split_at_mut_checked($M3::BYTE_LEN)?;
                self.matrix3.write_le_bytes(m)?;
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
                let (m, t) = bytes.split_at_checked($M3::BYTE_LEN)?;
                Some(Self { matrix3: $M3::from_le_bytes(m)?, translation: $V3::from_le_bytes(t)? })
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

        impl From<$A> for $M4 {
            #[doc = concat!("[`", stringify!($A), "::to_mat4`].")]
            #[inline]
            fn from(a: $A) -> Self {
                a.to_mat4()
            }
        }

        // The linear part, then the translation; no padding (DECISIONS #23).
        const _: () = assert!(core::mem::size_of::<$A>() == 12 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::align_of::<$A>() == core::mem::align_of::<$T>());
    };
}

/// A 3D affine transform of `f32` (DECISIONS #16): a 3×3 linear part and a translation, 48
/// bytes, aligned to 4. `p ↦ matrix3 * p + translation`; `a * b` applies `b` first, so a world
/// transform is `parent * local`. Composition is exact for any scale, rotation and shear.
///
/// ```
/// use pragma_math::{Affine3, Quat, Vec3};
/// let parent = Affine3::from_rotation_translation(Quat::from_rotation_y(0.5), Vec3::new(0.0, 1.0, 0.0));
/// let local = Affine3::from_scale(Vec3::new(1.0, 2.0, 3.0));
/// let world = parent * local;
/// let p = Vec3::new(1.0, 1.0, 1.0);
/// assert!(world.transform_point3(p).abs_diff_eq(parent.transform_point3(local.transform_point3(p)), 1e-6));
/// let back = world.try_inverse().unwrap().transform_point3(world.transform_point3(p));
/// assert!(back.abs_diff_eq(p, 1e-5));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Affine3 {
    /// The linear part: rotation, scale, shear.
    pub matrix3: Mat3,
    /// The translation, applied after the linear part.
    pub translation: Vec3,
}

/// A 3D affine transform of `f64`: 96 bytes, aligned to 8. For tools, physics and large worlds
/// before narrowing to [`Affine3`].
///
/// ```
/// use pragma_math::{DAffine3, DVec3};
/// let a = DAffine3::from_translation(DVec3::new(1e9, 0.0, 0.0));
/// assert_eq!(a.transform_point3(DVec3::new(0.5, 0.0, 0.0)).x, 1_000_000_000.5);
/// assert_eq!(a.as_affine3().as_daffine3(), a);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DAffine3 {
    /// The linear part: rotation, scale, shear.
    pub matrix3: DMat3,
    /// The translation, applied after the linear part.
    pub translation: DVec3,
}

affine3!(Affine3, f32, Vec3, Mat3, Mat4, Quat);
affine3!(DAffine3, f64, DVec3, DMat3, DMat4, DQuat);

impl Affine3 {
    /// To [`DAffine3`]: exact.
    ///
    /// ```
    /// use pragma_math::{Affine3, DAffine3};
    /// assert_eq!(Affine3::IDENTITY.as_daffine3(), DAffine3::IDENTITY);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_daffine3(self) -> DAffine3 {
        DAffine3 {
            matrix3: self.matrix3.as_dmat3(),
            translation: self.translation.as_dvec3(),
        }
    }
}

impl DAffine3 {
    /// To [`Affine3`]: each component rounded to the nearest `f32` (the explicit narrowing of
    /// DECISIONS #10).
    ///
    /// ```
    /// use pragma_math::{DAffine3, DVec3};
    /// assert_eq!(DAffine3::from_translation(DVec3::splat(0.1)).as_affine3().translation.x, 0.1f32);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_affine3(self) -> Affine3 {
        Affine3 {
            matrix3: self.matrix3.as_mat3(),
            translation: self.translation.as_vec3(),
        }
    }
}

impl From<Affine3> for DAffine3 {
    #[inline]
    fn from(a: Affine3) -> Self {
        a.as_daffine3()
    }
}
