//! TRS transforms and rigid poses: `Transform`/`DTransform`, `Isometry3`/`DIsometry3` and the
//! large-world `LargeTransform` (DECISIONS #16, #19, #27, #31).
//!
//! - [`Transform`] — translation, rotation, scale: what an editor and an ECS store. Applies
//!   scale, then rotation, then translation. `Transform * Transform` is exact for uniform scale
//!   and the usual TRS approximation otherwise (shear dropped); [`Transform::to_affine`] and
//!   `Affine3 * Affine3` are exact (DECISIONS #16).
//! - [`Isometry3`] — rotation and translation, no scale: physics bodies, audio's listener and
//!   emitter poses, snapshots (DECISIONS #27).
//! - [`LargeTransform`] — an `f64` translation with an `f32` rotation and scale: the renderer's
//!   scene layout for large worlds, narrowed to camera-relative `f32` by
//!   [`relative_to`](LargeTransform::relative_to) (DECISIONS #19).
//!
//! Every multi-term expression is evaluated in the order written in its documentation
//! (DECISIONS #9).

use crate::{Affine3, DAffine3, DMat4, DQuat, DVec3, Mat4, Quat, Vec3};

macro_rules! transform {
    ($Tr:ident, $T:ident, $V3:ident, $Q:ident, $M3:ident, $M4:ident, $A:ident, $I:ident) => {
        impl $Tr {
            /// The identity: no translation, no rotation, scale 1.
            ///
            #[doc = exm!([$Tr as Tr, $V3 as V3], $T, "assert_eq!(Tr::IDENTITY.transform_point3(V3::ONE), V3::ONE);")]
            pub const IDENTITY: Self =
                Self { translation: $V3::ZERO, rotation: $Q::IDENTITY, scale: $V3::ONE };

            /// All components NaN.
            ///
            #[doc = exm!([$Tr as Tr], $T, "assert!(Tr::NAN.is_nan());")]
            pub const NAN: Self = Self { translation: $V3::NAN, rotation: $Q::NAN, scale: $V3::NAN };

            /// The translation by `translation`.
            ///
            #[doc = exm!([$Tr as Tr, $V3 as V3], $T, "assert_eq!(Tr::from_translation(V3::X).transform_point3(V3::Y), V3::new(1.0, 1.0, 0.0));")]
            #[inline]
            #[must_use]
            pub const fn from_translation(translation: $V3) -> Self {
                Self { translation, rotation: $Q::IDENTITY, scale: $V3::ONE }
            }

            /// The rotation by a **unit** quaternion.
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let t = Tr::from_rotation(Q::from_rotation_z(T::FRAC_PI_2));", "assert!(t.transform_point3(V3::X).abs_diff_eq(V3::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub const fn from_rotation(rotation: $Q) -> Self {
                Self { translation: $V3::ZERO, rotation, scale: $V3::ONE }
            }

            /// The scale by `scale` along each axis.
            ///
            #[doc = exm!([$Tr as Tr, $V3 as V3], $T, "assert_eq!(Tr::from_scale(V3::splat(2.0)).transform_point3(V3::ONE), V3::splat(2.0));")]
            #[inline]
            #[must_use]
            pub const fn from_scale(scale: $V3) -> Self {
                Self { translation: $V3::ZERO, rotation: $Q::IDENTITY, scale }
            }

            /// Rotation, then translation; scale 1.
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let t = Tr::from_rotation_translation(Q::IDENTITY, V3::X);", "assert_eq!(t, Tr::from_translation(V3::X));")]
            #[inline]
            #[must_use]
            pub const fn from_rotation_translation(rotation: $Q, translation: $V3) -> Self {
                Self { translation, rotation, scale: $V3::ONE }
            }

            /// Scale, then rotation, then translation — the fields as given (the argument
            #[doc = concat!("order of [`", stringify!($A), "::from_scale_rotation_translation`]).")]
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let t = Tr::from_scale_rotation_translation(V3::splat(2.0), Q::IDENTITY, V3::Y);", "assert_eq!(t.transform_point3(V3::X), V3::new(2.0, 1.0, 0.0));")]
            #[inline]
            #[must_use]
            pub const fn from_scale_rotation_translation(scale: $V3, rotation: $Q, translation: $V3) -> Self {
                Self { translation, rotation, scale }
            }

            #[doc = concat!("The decomposition of an [`", stringify!($A), "`] without shear ([`", stringify!($A), "::to_scale_rotation_translation`]:")]
            /// a mirror becomes a negative X scale); `None` if its linear part is singular or
            /// not finite. A shear is lost: the result is the TRS nearest in the sense of that
            /// decomposition, not an exact equivalent.
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let t = Tr::from_scale_rotation_translation(V3::new(1.0, 2.0, 3.0), Q::from_rotation_y(0.5), V3::X);", "assert!(Tr::try_from_affine(t.to_affine()).unwrap().abs_diff_eq(t, 1e-5));")]
            #[inline]
            #[must_use]
            pub fn try_from_affine(a: $A) -> Option<Self> {
                let (scale, rotation, translation) = a.to_scale_rotation_translation()?;
                Some(Self { translation, rotation, scale })
            }

            #[doc = concat!("The decomposition of an affine [`", stringify!($M4), "`] ([`", stringify!($M4), "::to_scale_rotation_translation`]);")]
            /// `None` if its linear part is singular or not finite.
            ///
            #[doc = exm!([$Tr as Tr, $V3 as V3], $T, "let t = Tr::from_translation(V3::new(1.0, 2.0, 3.0));", "assert_eq!(Tr::try_from_mat4(t.to_mat4()), Some(t));")]
            #[inline]
            #[must_use]
            pub fn try_from_mat4(m: $M4) -> Option<Self> {
                let (scale, rotation, translation) = m.to_scale_rotation_translation()?;
                Some(Self { translation, rotation, scale })
            }

            #[doc = concat!("The exact [`", stringify!($A), "`]: the columns of [`", stringify!($M3), "::from_quat`](crate::", stringify!($M3), "::from_quat) times `scale.x`,")]
            /// `scale.y`, `scale.z`, and the translation (DECISIONS #16).
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let t = Tr::from_scale_rotation_translation(V3::new(1.0, 2.0, 3.0), Q::from_rotation_x(0.5), V3::Z);", "let p = V3::new(1.0, -2.0, 0.5);", "assert!(t.to_affine().transform_point3(p).abs_diff_eq(t.transform_point3(p), 1e-5));")]
            #[inline]
            #[must_use]
            pub fn to_affine(self) -> $A {
                $A::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
            }

            #[doc = concat!("The [`", stringify!($M4), "`] of [`to_affine`](Self::to_affine) ([`", stringify!($M4), "::from_scale_rotation_translation`]),")]
            /// for GPU upload.
            ///
            #[doc = exm!([$Tr as Tr, $V3 as V3], $T, "assert_eq!(Tr::from_translation(V3::X).to_mat4().transform_point3(V3::ZERO), V3::X);")]
            #[inline]
            #[must_use]
            pub fn to_mat4(self) -> $M4 {
                $M4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
            }

            #[doc = concat!("The rigid part: rotation and translation, the scale dropped (DECISIONS #27). The exact")]
            #[doc = concat!("way back is [`", stringify!($I), "::to_transform`] only when the scale is 1.")]
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let t = Tr::from_scale_rotation_translation(V3::splat(2.0), Q::IDENTITY, V3::X);", "assert_eq!(t.rigid_part().translation, V3::X);")]
            #[inline]
            #[must_use]
            pub fn rigid_part(self) -> $I {
                $I { rotation: self.rotation, translation: self.translation }
            }

            /// The point `p` transformed: scaled, rotated, translated —
            /// `rotation * (scale * p) + translation` (the component-wise product, then
            #[doc = concat!("[`", stringify!($Q), "::mul_vec3`], then the sum).")]
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let t = Tr::from_scale_rotation_translation(V3::splat(2.0), Q::from_rotation_y(T::FRAC_PI_2), V3::Y);", "assert!(t.transform_point3(V3::Z).abs_diff_eq(V3::new(2.0, 1.0, 0.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn transform_point3(self, p: $V3) -> $V3 {
                self.rotation.mul_vec3(self.scale * p) + self.translation
            }

            /// The direction `v` scaled and rotated, not translated: `rotation * (scale * v)`.
            ///
            #[doc = exm!([$Tr as Tr, $V3 as V3], $T, "assert_eq!(Tr::from_translation(V3::X).transform_vector3(V3::Y), V3::Y);")]
            #[inline]
            #[must_use]
            pub fn transform_vector3(self, v: $V3) -> $V3 {
                self.rotation.mul_vec3(self.scale * v)
            }

            /// `self * rhs`, applying `rhs` first, in TRS form: translation
            /// `self.transform_point3(rhs.translation)`, rotation `self.rotation *
            /// rhs.rotation`, scale `self.scale * rhs.scale` (component-wise). Exact for a
            /// uniform `self.scale`; with a non-uniform scale under a rotation the true product
            /// has a shear, which TRS cannot hold, and is dropped — use
            #[doc = concat!("`to_affine() * to_affine()` (exact) where that matters (DECISIONS #16).")]
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let parent = Tr::from_scale_rotation_translation(V3::splat(2.0), Q::from_rotation_y(0.5), V3::X);", "let child = Tr::from_translation(V3::Z);", "let p = V3::new(1.0, 2.0, 3.0);", "assert!((parent * child).transform_point3(p).abs_diff_eq(parent.transform_point3(child.transform_point3(p)), 1e-5));")]
            #[inline]
            #[must_use]
            pub fn mul_transform(self, rhs: Self) -> Self {
                Self {
                    translation: self.transform_point3(rhs.translation),
                    rotation: self.rotation.mul_quat(rhs.rotation),
                    scale: self.scale * rhs.scale,
                }
            }

            /// The inverse in TRS form, or `None` if the result is not finite (a zero scale
            /// component, a non-finite input): rotation `rotation.conjugate()`, scale
            /// `1 / scale` (component-wise), translation `−(rotation⁻¹ * (scale⁻¹ * translation))`
            /// — the new rotation and scale applied to the translation, negated. Exact for a
            /// uniform scale and a unit rotation; with a non-uniform scale the true inverse is
            #[doc = concat!("not a TRS, use [`to_affine`](Self::to_affine)`.try_inverse()` (DECISIONS #16).")]
            ///
            #[doc = exm!([$Tr as Tr, $Q as Q, $V3 as V3], $T, "let t = Tr::from_scale_rotation_translation(V3::splat(2.0), Q::from_rotation_x(0.7), V3::new(1.0, 2.0, 3.0));", "let p = V3::new(-1.0, 0.5, 4.0);", "assert!(t.try_inverse().unwrap().transform_point3(t.transform_point3(p)).abs_diff_eq(p, 1e-5));", "assert_eq!(Tr::from_scale(V3::new(1.0, 0.0, 1.0)).try_inverse(), None);")]
            #[inline]
            #[must_use]
            pub fn try_inverse(self) -> Option<Self> {
                let rotation = self.rotation.conjugate();
                let scale = $V3::ONE / self.scale;
                let translation = -rotation.mul_vec3(scale * self.translation);
                let inv = Self { translation, rotation, scale };
                if inv.is_finite() { Some(inv) } else { None }
            }

            /// `true` if every component is finite.
            ///
            #[doc = exm!([$Tr as Tr], $T, "assert!(Tr::IDENTITY.is_finite());", "assert!(!Tr::NAN.is_finite());")]
            #[inline]
            #[must_use]
            pub fn is_finite(self) -> bool {
                self.translation.is_finite() && self.rotation.is_finite() && self.scale.is_finite()
            }

            /// `true` if any component is NaN.
            ///
            #[doc = exm!([$Tr as Tr], $T, "assert!(Tr::NAN.is_nan());", "assert!(!Tr::IDENTITY.is_nan());")]
            #[inline]
            #[must_use]
            pub fn is_nan(self) -> bool {
                self.translation.is_nan() || self.rotation.is_nan() || self.scale.is_nan()
            }

            /// `true` if every component differs from `rhs`'s by at most `max_abs_diff`
            /// (`q` and `−q` are the same rotation but differ here).
            ///
            #[doc = exm!([$Tr as Tr, $V3 as V3], $T, "assert!(Tr::IDENTITY.abs_diff_eq(Tr::from_translation(V3::X * 1e-7), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: $T) -> bool {
                self.translation.abs_diff_eq(rhs.translation, max_abs_diff)
                    && self.rotation.abs_diff_eq(rhs.rotation, max_abs_diff)
                    && self.scale.abs_diff_eq(rhs.scale, max_abs_diff)
            }

            /// The ten components in field order: translation `x, y, z`, rotation
            /// `x, y, z, w`, scale `x, y, z`.
            ///
            #[doc = exm!([$Tr as Tr], $T, "assert_eq!(Tr::IDENTITY.to_array(), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; 10] {
                let (t, r, s) = (self.translation, self.rotation, self.scale);
                [t.x, t.y, t.z, r.x, r.y, r.z, r.w, s.x, s.y, s.z]
            }

            /// The inverse of [`to_array`](Self::to_array).
            ///
            #[doc = exm!([$Tr as Tr], $T, "assert_eq!(Tr::from_array(Tr::IDENTITY.to_array()), Tr::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; 10]) -> Self {
                let [tx, ty, tz, rx, ry, rz, rw, sx, sy, sz] = a;
                Self {
                    translation: $V3 { x: tx, y: ty, z: tz },
                    rotation: $Q { x: rx, y: ry, z: rz, w: rw },
                    scale: $V3 { x: sx, y: sy, z: sz },
                }
            }

            /// The size of the byte encoding: ten scalars.
            ///
            #[doc = exm!([$Tr as Tr], $T, "assert_eq!(Tr::BYTE_LEN, 10 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_array`](Self::to_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18); `None`, writing
            /// nothing, if `out` is shorter.
            ///
            #[doc = exm!([$Tr as Tr], $T, "let mut buf = [0u8; 128];", "assert_eq!(Tr::IDENTITY.write_le_bytes(&mut buf), Some(()));", "assert_eq!(Tr::from_le_bytes(&buf), Some(Tr::IDENTITY));", "assert_eq!(Tr::IDENTITY.write_le_bytes(&mut buf[..Tr::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::BYTE_LEN)?;
                let (t, rest) = out.split_at_mut_checked($V3::BYTE_LEN)?;
                let (r, s) = rest.split_at_mut_checked($Q::BYTE_LEN)?;
                self.translation.write_le_bytes(t)?;
                self.rotation.write_le_bytes(r)?;
                self.scale.write_le_bytes(s)
            }

            /// Reads a transform written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$Tr as Tr], $T, "assert_eq!(Tr::from_le_bytes(&[0u8; 5]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let bytes = bytes.get(..Self::BYTE_LEN)?;
                let (t, rest) = bytes.split_at_checked($V3::BYTE_LEN)?;
                let (r, s) = rest.split_at_checked($Q::BYTE_LEN)?;
                Some(Self {
                    translation: $V3::from_le_bytes(t)?,
                    rotation: $Q::from_le_bytes(r)?,
                    scale: $V3::from_le_bytes(s)?,
                })
            }
        }

        impl Default for $Tr {
            /// [`IDENTITY`](Self::IDENTITY).
            #[inline]
            fn default() -> Self {
                Self::IDENTITY
            }
        }

        impl core::ops::Mul for $Tr {
            type Output = Self;
            /// [`mul_transform`](Self::mul_transform).
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                self.mul_transform(rhs)
            }
        }

        impl core::ops::MulAssign for $Tr {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = self.mul_transform(rhs);
            }
        }

        impl From<$Tr> for $A {
            #[doc = concat!("[`", stringify!($Tr), "::to_affine`]: exact.")]
            #[inline]
            fn from(t: $Tr) -> Self {
                t.to_affine()
            }
        }

        // Translation, rotation, scale; no padding: 40 / 80 bytes (DECISIONS #23).
        const _: () = assert!(core::mem::size_of::<$Tr>() == 10 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::align_of::<$Tr>() == core::mem::align_of::<$T>());
    };
}

macro_rules! isometry {
    ($I:ident, $T:ident, $V3:ident, $Q:ident, $M4:ident, $A:ident, $Tr:ident) => {
        impl $I {
            /// The identity: no rotation, no translation.
            ///
            #[doc = exm!([$I as I, $V3 as V3], $T, "assert_eq!(I::IDENTITY.transform_point3(V3::ONE), V3::ONE);")]
            pub const IDENTITY: Self = Self { rotation: $Q::IDENTITY, translation: $V3::ZERO };

            /// All components NaN.
            ///
            #[doc = exm!([$I as I], $T, "assert!(I::NAN.is_nan());")]
            pub const NAN: Self = Self { rotation: $Q::NAN, translation: $V3::NAN };

            /// The translation by `translation`.
            ///
            #[doc = exm!([$I as I, $V3 as V3], $T, "assert_eq!(I::from_translation(V3::X).transform_point3(V3::Y), V3::new(1.0, 1.0, 0.0));")]
            #[inline]
            #[must_use]
            pub const fn from_translation(translation: $V3) -> Self {
                Self { rotation: $Q::IDENTITY, translation }
            }

            /// The rotation by a **unit** quaternion.
            ///
            #[doc = exm!([$I as I, $Q as Q, $V3 as V3], $T, "let a = I::from_rotation(Q::from_rotation_z(T::FRAC_PI_2));", "assert!(a.transform_point3(V3::X).abs_diff_eq(V3::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub const fn from_rotation(rotation: $Q) -> Self {
                Self { rotation, translation: $V3::ZERO }
            }

            /// Rotation, then translation: `p ↦ rotation * p + translation`.
            ///
            #[doc = exm!([$I as I, $Q as Q, $V3 as V3], $T, "let a = I::from_rotation_translation(Q::from_rotation_z(T::FRAC_PI_2), V3::X);", "assert!(a.transform_point3(V3::X).abs_diff_eq(V3::new(1.0, 1.0, 0.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub const fn from_rotation_translation(rotation: $Q, translation: $V3) -> Self {
                Self { rotation, translation }
            }

            /// The point `p` transformed: `rotation * p + translation`. Bit-identical to
            #[doc = concat!("[`", stringify!($Tr), "::transform_point3`] of [`to_transform`](Self::to_transform) (scale 1 is exact).")]
            ///
            #[doc = exm!([$I as I, $Q as Q, $V3 as V3], $T, "let a = I::from_rotation_translation(Q::from_rotation_y(0.5), V3::X);", "let p = V3::new(1.0, 2.0, 3.0);", "assert_eq!(a.transform_point3(p), a.to_transform().transform_point3(p));")]
            #[inline]
            #[must_use]
            pub fn transform_point3(self, p: $V3) -> $V3 {
                self.rotation.mul_vec3(p) + self.translation
            }

            /// The direction `v` rotated, not translated: `rotation * v`.
            ///
            #[doc = exm!([$I as I, $V3 as V3], $T, "assert_eq!(I::from_translation(V3::X).transform_vector3(V3::Y), V3::Y);")]
            #[inline]
            #[must_use]
            pub fn transform_vector3(self, v: $V3) -> $V3 {
                self.rotation.mul_vec3(v)
            }

            /// `self * rhs`, applying `rhs` first: rotation `self.rotation * rhs.rotation`,
            /// translation `self.rotation * rhs.translation + self.translation`, in that order
            /// (DECISIONS #27). Exact in form: rigid motions compose to a rigid motion.
            ///
            #[doc = exm!([$I as I, $Q as Q, $V3 as V3], $T, "let a = I::from_rotation_translation(Q::from_rotation_x(0.3), V3::Y);", "let b = I::from_rotation_translation(Q::from_rotation_z(1.1), V3::X);", "let p = V3::new(1.0, 2.0, 3.0);", "assert!((a * b).transform_point3(p).abs_diff_eq(a.transform_point3(b.transform_point3(p)), 1e-5));")]
            #[inline]
            #[must_use]
            pub fn mul_isometry(self, rhs: Self) -> Self {
                Self {
                    rotation: self.rotation.mul_quat(rhs.rotation),
                    translation: self.transform_point3(rhs.translation),
                }
            }

            /// The inverse, total (DECISIONS #27): rotation `rotation.conjugate()`, translation
            /// `−(rotation.conjugate() * translation)`. Valid for a **unit** rotation; after many
            /// products restore it with [`renormalize`](Self::renormalize).
            ///
            #[doc = exm!([$I as I, $Q as Q, $V3 as V3], $T, "let a = I::from_rotation_translation(Q::from_euler(0.3, 0.2, 0.1), V3::new(1.0, -2.0, 3.0));", "assert!((a * a.inverse()).translation.abs_diff_eq(V3::ZERO, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn inverse(self) -> Self {
                let rotation = self.rotation.conjugate();
                Self { rotation, translation: -rotation.mul_vec3(self.translation) }
            }

            #[doc = concat!("The rotation brought back to unit length ([`", stringify!($Q), "::normalize_or`] with the")]
            /// identity as the fallback: a rotation of length 0, ∞ or NaN becomes the identity);
            /// the translation unchanged.
            ///
            #[doc = exm!([$I as I, $Q as Q], $T, "let a = I::from_rotation(Q::from_xyzw(0.0, 0.0, 0.0, 2.0));", "assert_eq!(a.renormalize(), I::IDENTITY);")]
            #[inline]
            #[must_use]
            pub fn renormalize(self) -> Self {
                Self { rotation: self.rotation.normalize_or($Q::IDENTITY), translation: self.translation }
            }

            /// The pose between `self` (`t = 0`) and `end` (`t = 1`): the translations by the
            /// exact-ended vector `lerp`, the rotations by the shortest-path
            #[doc = concat!("[`", stringify!($Q), "::slerp`] — rendering between physics steps (DECISIONS #27). `t` is not clamped.")]
            ///
            #[doc = exm!([$I as I, $Q as Q, $V3 as V3], $T, "let a = I::IDENTITY;", "let b = I::from_rotation_translation(Q::from_rotation_y(1.0), V3::X * 2.0);", "let m = a.interpolate(b, 0.5);", "assert!(m.rotation.abs_diff_eq(Q::from_rotation_y(0.5), 1e-6) && m.translation == V3::X);", "assert_eq!(a.interpolate(b, 0.0), a);")]
            #[inline]
            #[must_use]
            pub fn interpolate(self, end: Self, t: $T) -> Self {
                Self {
                    rotation: self.rotation.slerp(end.rotation, t),
                    translation: self.translation.lerp(end.translation, t),
                }
            }

            #[doc = concat!("The [`", stringify!($Tr), "`] with scale 1: exact.")]
            ///
            #[doc = exm!([$I as I, $V3 as V3], $T, "assert_eq!(I::from_translation(V3::X).to_transform().scale, V3::ONE);")]
            #[inline]
            #[must_use]
            pub fn to_transform(self) -> $Tr {
                $Tr { translation: self.translation, rotation: self.rotation, scale: $V3::ONE }
            }

            #[doc = concat!("The [`", stringify!($A), "`]: [`", stringify!($A), "::from_rotation_translation`].")]
            ///
            #[doc = exm!([$I as I, $V3 as V3], $T, "assert_eq!(I::from_translation(V3::X).to_affine().transform_point3(V3::ZERO), V3::X);")]
            #[inline]
            #[must_use]
            pub fn to_affine(self) -> $A {
                $A::from_rotation_translation(self.rotation, self.translation)
            }

            #[doc = concat!("The [`", stringify!($M4), "`]: [`", stringify!($M4), "::from_rotation_translation`].")]
            ///
            #[doc = exm!([$I as I, $V3 as V3], $T, "assert_eq!(I::from_translation(V3::X).to_mat4().transform_point3(V3::ZERO), V3::X);")]
            #[inline]
            #[must_use]
            pub fn to_mat4(self) -> $M4 {
                $M4::from_rotation_translation(self.rotation, self.translation)
            }

            /// `true` if every component is finite.
            ///
            #[doc = exm!([$I as I], $T, "assert!(I::IDENTITY.is_finite());", "assert!(!I::NAN.is_finite());")]
            #[inline]
            #[must_use]
            pub fn is_finite(self) -> bool {
                self.rotation.is_finite() && self.translation.is_finite()
            }

            /// `true` if any component is NaN.
            ///
            #[doc = exm!([$I as I], $T, "assert!(I::NAN.is_nan());", "assert!(!I::IDENTITY.is_nan());")]
            #[inline]
            #[must_use]
            pub fn is_nan(self) -> bool {
                self.rotation.is_nan() || self.translation.is_nan()
            }

            /// `true` if every component differs from `rhs`'s by at most `max_abs_diff`
            /// (`q` and `−q` are the same rotation but differ here).
            ///
            #[doc = exm!([$I as I, $V3 as V3], $T, "assert!(I::IDENTITY.abs_diff_eq(I::from_translation(V3::X * 1e-7), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: $T) -> bool {
                self.rotation.abs_diff_eq(rhs.rotation, max_abs_diff)
                    && self.translation.abs_diff_eq(rhs.translation, max_abs_diff)
            }

            /// The seven components in field order: rotation `x, y, z, w`, translation
            /// `x, y, z`.
            ///
            #[doc = exm!([$I as I], $T, "assert_eq!(I::IDENTITY.to_array(), [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; 7] {
                let (r, t) = (self.rotation, self.translation);
                [r.x, r.y, r.z, r.w, t.x, t.y, t.z]
            }

            /// The inverse of [`to_array`](Self::to_array).
            ///
            #[doc = exm!([$I as I], $T, "assert_eq!(I::from_array(I::IDENTITY.to_array()), I::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; 7]) -> Self {
                let [rx, ry, rz, rw, tx, ty, tz] = a;
                Self { rotation: $Q { x: rx, y: ry, z: rz, w: rw }, translation: $V3 { x: tx, y: ty, z: tz } }
            }

            /// The size of the byte encoding: seven scalars.
            ///
            #[doc = exm!([$I as I], $T, "assert_eq!(I::BYTE_LEN, 7 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_array`](Self::to_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18); `None`, writing
            /// nothing, if `out` is shorter.
            ///
            #[doc = exm!([$I as I], $T, "let mut buf = [0u8; 64];", "assert_eq!(I::IDENTITY.write_le_bytes(&mut buf), Some(()));", "assert_eq!(I::from_le_bytes(&buf), Some(I::IDENTITY));", "assert_eq!(I::IDENTITY.write_le_bytes(&mut buf[..I::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::BYTE_LEN)?;
                let (r, t) = out.split_at_mut_checked($Q::BYTE_LEN)?;
                self.rotation.write_le_bytes(r)?;
                self.translation.write_le_bytes(t)
            }

            /// Reads a pose written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$I as I], $T, "assert_eq!(I::from_le_bytes(&[0u8; 5]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let bytes = bytes.get(..Self::BYTE_LEN)?;
                let (r, t) = bytes.split_at_checked($Q::BYTE_LEN)?;
                Some(Self { rotation: $Q::from_le_bytes(r)?, translation: $V3::from_le_bytes(t)? })
            }
        }

        impl Default for $I {
            /// [`IDENTITY`](Self::IDENTITY).
            #[inline]
            fn default() -> Self {
                Self::IDENTITY
            }
        }

        impl core::ops::Mul for $I {
            type Output = Self;
            /// [`mul_isometry`](Self::mul_isometry).
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                self.mul_isometry(rhs)
            }
        }

        impl core::ops::MulAssign for $I {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = self.mul_isometry(rhs);
            }
        }

        impl From<$I> for $Tr {
            #[doc = concat!("[`", stringify!($I), "::to_transform`]: exact.")]
            #[inline]
            fn from(i: $I) -> Self {
                i.to_transform()
            }
        }

        impl From<$I> for $A {
            #[doc = concat!("[`", stringify!($I), "::to_affine`].")]
            #[inline]
            fn from(i: $I) -> Self {
                i.to_affine()
            }
        }

        // Rotation, translation; no padding: 28 / 56 bytes (DECISIONS #23, #27).
        const _: () = assert!(core::mem::size_of::<$I>() == 7 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::align_of::<$I>() == core::mem::align_of::<$T>());
    };
}

/// A TRS transform of `f32` (DECISIONS #16): translation, rotation, scale — 40 bytes, aligned
/// to 4 (DECISIONS #23). Applies scale, then rotation, then translation; what an editor and an
/// ECS store as an object's local transform. `a * b` applies `b` first.
///
/// ```
/// use pragma_math::{Quat, Transform, Vec3};
/// let parent = Transform::from_rotation_translation(Quat::from_rotation_y(0.5), Vec3::X);
/// let child = Transform::from_scale_rotation_translation(Vec3::splat(2.0), Quat::IDENTITY, Vec3::Y);
/// let world = parent * child;
/// let p = Vec3::new(1.0, 2.0, 3.0);
/// assert!(world.transform_point3(p).abs_diff_eq(parent.transform_point3(child.transform_point3(p)), 1e-5));
/// assert!(world.to_affine().transform_point3(p).abs_diff_eq(world.transform_point3(p), 1e-5));
/// assert_eq!(size_of::<Transform>(), 40);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Transform {
    /// The translation, applied last.
    pub translation: Vec3,
    /// The rotation (unit length), applied after the scale.
    pub rotation: Quat,
    /// The scale along the local axes, applied first.
    pub scale: Vec3,
}

/// A TRS transform of `f64`: 80 bytes, aligned to 8. For tools and large-world computations
/// before narrowing ([`DTransform::as_transform`]).
///
/// ```
/// use pragma_math::{DQuat, DTransform, DVec3};
/// let t = DTransform::from_rotation_translation(DQuat::IDENTITY, DVec3::new(1e9, 0.0, 0.0));
/// assert_eq!(t.transform_point3(DVec3::new(0.5, 0.0, 0.0)).x, 1_000_000_000.5);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DTransform {
    /// The translation, applied last.
    pub translation: DVec3,
    /// The rotation (unit length), applied after the scale.
    pub rotation: DQuat,
    /// The scale along the local axes, applied first.
    pub scale: DVec3,
}

/// A rigid pose of `f32` (DECISIONS #27): rotation and translation, no scale — 28 bytes, aligned
/// to 4. `p ↦ rotation * p + translation`; `a * b` applies `b` first. Physics bodies, audio's
/// listener and emitter poses, snapshots.
///
/// ```
/// use pragma_math::{Isometry3, Quat, Vec3};
/// let body = Isometry3::from_rotation_translation(Quat::from_rotation_z(0.25), Vec3::new(1.0, 2.0, 3.0));
/// let p = Vec3::new(0.5, -1.0, 2.0);
/// assert!(body.inverse().transform_point3(body.transform_point3(p)).abs_diff_eq(p, 1e-6));
/// let halfway = Isometry3::IDENTITY.interpolate(body, 0.5);
/// assert!(halfway.translation.abs_diff_eq(Vec3::new(0.5, 1.0, 1.5), 1e-6));
/// assert_eq!(size_of::<Isometry3>(), 28);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Isometry3 {
    /// The rotation (unit length), applied first.
    pub rotation: Quat,
    /// The translation, applied after the rotation.
    pub translation: Vec3,
}

/// A rigid pose of `f64`: 56 bytes, aligned to 8. For physics in `f64` and large worlds;
/// [`DIsometry3::relative_to`] narrows it near an origin.
///
/// ```
/// use pragma_math::{DIsometry3, DQuat, DVec3, Vec3};
/// let body = DIsometry3::from_rotation_translation(DQuat::IDENTITY, DVec3::new(1e9, 0.0, 0.25));
/// let near = body.relative_to(DVec3::new(1e9, 0.0, 0.0));
/// assert_eq!(near.translation, Vec3::new(0.0, 0.0, 0.25));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DIsometry3 {
    /// The rotation (unit length), applied first.
    pub rotation: DQuat,
    /// The translation, applied after the rotation.
    pub translation: DVec3,
}

transform!(Transform, f32, Vec3, Quat, Mat3, Mat4, Affine3, Isometry3);
transform!(
    DTransform, f64, DVec3, DQuat, DMat3, DMat4, DAffine3, DIsometry3
);
isometry!(Isometry3, f32, Vec3, Quat, Mat4, Affine3, Transform);
isometry!(DIsometry3, f64, DVec3, DQuat, DMat4, DAffine3, DTransform);

impl Transform {
    /// To [`DTransform`]: exact.
    ///
    /// ```
    /// use pragma_math::{DTransform, Transform};
    /// assert_eq!(Transform::IDENTITY.as_dtransform(), DTransform::IDENTITY);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_dtransform(self) -> DTransform {
        DTransform {
            translation: self.translation.as_dvec3(),
            rotation: self.rotation.as_dquat(),
            scale: self.scale.as_dvec3(),
        }
    }
}

impl DTransform {
    /// To [`Transform`]: each component rounded to the nearest `f32` (the explicit narrowing of
    /// DECISIONS #10).
    ///
    /// ```
    /// use pragma_math::{DTransform, DVec3};
    /// assert_eq!(DTransform::from_translation(DVec3::splat(0.1)).as_transform().translation.x, 0.1f32);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_transform(self) -> Transform {
        Transform {
            translation: self.translation.as_vec3(),
            rotation: self.rotation.as_quat(),
            scale: self.scale.as_vec3(),
        }
    }
}

impl From<Transform> for DTransform {
    #[inline]
    fn from(t: Transform) -> Self {
        t.as_dtransform()
    }
}

impl Isometry3 {
    /// To [`DIsometry3`]: exact.
    ///
    /// ```
    /// use pragma_math::{DIsometry3, Isometry3};
    /// assert_eq!(Isometry3::IDENTITY.as_disometry3(), DIsometry3::IDENTITY);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_disometry3(self) -> DIsometry3 {
        DIsometry3 {
            rotation: self.rotation.as_dquat(),
            translation: self.translation.as_dvec3(),
        }
    }
}

impl DIsometry3 {
    /// To [`Isometry3`]: each component rounded to the nearest `f32` (the explicit narrowing of
    /// DECISIONS #10).
    ///
    /// ```
    /// use pragma_math::{DIsometry3, DVec3};
    /// assert_eq!(DIsometry3::from_translation(DVec3::splat(0.1)).as_isometry3().translation.x, 0.1f32);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_isometry3(self) -> Isometry3 {
        Isometry3 {
            rotation: self.rotation.as_quat(),
            translation: self.translation.as_vec3(),
        }
    }

    /// The pose relative to `origin`, narrowed to `f32` (DECISIONS #19, #27): the translation
    /// `translation − origin` computed in `f64`, then rounded; the rotation rounded. Near the
    /// origin the result keeps `f32`'s full precision however far both are from zero.
    ///
    /// ```
    /// use pragma_math::{DIsometry3, DVec3, Vec3};
    /// let a = DIsometry3::from_translation(DVec3::new(4e9, 1.0, 0.0));
    /// assert_eq!(a.relative_to(DVec3::new(4e9, 0.0, 0.0)).translation, Vec3::Y);
    /// ```
    #[inline]
    #[must_use]
    pub fn relative_to(self, origin: DVec3) -> Isometry3 {
        Isometry3 {
            rotation: self.rotation.as_quat(),
            translation: (self.translation - origin).as_vec3(),
        }
    }
}

impl From<Isometry3> for DIsometry3 {
    #[inline]
    fn from(i: Isometry3) -> Self {
        i.as_disometry3()
    }
}

// --- LargeTransform --------------------------------------------------------------------------

/// A large-world transform (DECISIONS #19, the layout of renderer #29): an `f64` translation
/// with an `f32` rotation and scale — 56 bytes (52 of data, padded to the alignment of 8;
/// DECISIONS #23). Applies scale, then rotation, then translation, like [`Transform`].
///
/// Positions far from the world origin keep their precision in `f64`; the GPU gets `f32`
/// transforms relative to the camera (or a region origin) from
/// [`relative_to`](Self::relative_to), computed in `f64` and narrowed once.
///
/// ```
/// use pragma_math::{DVec3, LargeTransform, Quat, Vec3};
/// // An object 10 000 km from the origin, half a metre from the camera.
/// let object = LargeTransform::new(DVec3::new(1e7, 0.0, 0.5), Quat::IDENTITY, Vec3::ONE);
/// let camera = DVec3::new(1e7, 0.0, 0.0);
/// let model = object.relative_to(camera);
/// assert_eq!(model.transform_point3(Vec3::ZERO), Vec3::new(0.0, 0.0, 0.5));
/// assert_eq!(size_of::<LargeTransform>(), 56);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct LargeTransform {
    /// The translation in `f64`, applied last.
    pub translation: DVec3,
    /// The rotation (unit length), applied after the scale.
    pub rotation: Quat,
    /// The scale along the local axes, applied first.
    pub scale: Vec3,
}

const _: () = assert!(core::mem::size_of::<LargeTransform>() == 56);
const _: () = assert!(core::mem::align_of::<LargeTransform>() == 8);

impl LargeTransform {
    /// The identity: no translation, no rotation, scale 1.
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform};
    /// assert_eq!(LargeTransform::IDENTITY.transform_point3(DVec3::ONE), DVec3::ONE);
    /// ```
    pub const IDENTITY: Self = Self {
        translation: DVec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// All components NaN.
    ///
    /// ```
    /// use pragma_math::LargeTransform;
    /// assert!(LargeTransform::NAN.is_nan());
    /// ```
    pub const NAN: Self = Self {
        translation: DVec3::NAN,
        rotation: Quat::NAN,
        scale: Vec3::NAN,
    };

    /// The transform with these fields.
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform, Quat, Vec3};
    /// assert_eq!(LargeTransform::new(DVec3::ZERO, Quat::IDENTITY, Vec3::ONE), LargeTransform::IDENTITY);
    /// ```
    #[inline]
    #[must_use]
    pub const fn new(translation: DVec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// The translation by `translation`.
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform};
    /// assert_eq!(LargeTransform::from_translation(DVec3::X).transform_point3(DVec3::Y), DVec3::new(1.0, 1.0, 0.0));
    /// ```
    #[inline]
    #[must_use]
    pub const fn from_translation(translation: DVec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    /// A [`Transform`] with its translation widened to `f64`: exact.
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform, Transform, Vec3};
    /// assert_eq!(LargeTransform::from_transform(Transform::from_translation(Vec3::X)).translation, DVec3::X);
    /// ```
    #[inline]
    #[must_use]
    pub fn from_transform(t: Transform) -> Self {
        Self {
            translation: t.translation.as_dvec3(),
            rotation: t.rotation,
            scale: t.scale,
        }
    }

    /// A [`DTransform`] with its rotation and scale rounded to `f32` (the explicit narrowing of
    /// DECISIONS #10); the translation stays `f64`.
    ///
    /// ```
    /// use pragma_math::{DTransform, DVec3, LargeTransform};
    /// let t = DTransform::from_translation(DVec3::new(1e12, 0.0, 0.0));
    /// assert_eq!(LargeTransform::from_dtransform(t).translation.x, 1e12);
    /// ```
    #[inline]
    #[must_use]
    pub fn from_dtransform(t: DTransform) -> Self {
        Self {
            translation: t.translation,
            rotation: t.rotation.as_quat(),
            scale: t.scale.as_vec3(),
        }
    }

    /// The [`DTransform`]: rotation and scale widened, exact.
    ///
    /// ```
    /// use pragma_math::{DTransform, LargeTransform};
    /// assert_eq!(LargeTransform::IDENTITY.to_dtransform(), DTransform::IDENTITY);
    /// ```
    #[inline]
    #[must_use]
    pub fn to_dtransform(self) -> DTransform {
        DTransform {
            translation: self.translation,
            rotation: self.rotation.as_dquat(),
            scale: self.scale.as_dvec3(),
        }
    }

    /// The [`DAffine3`] in `f64`: [`DAffine3::from_scale_rotation_translation`] of the widened
    /// fields — the place to fold `f64` work (dequantization, a region origin) into a
    /// transform before narrowing.
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform};
    /// let a = LargeTransform::from_translation(DVec3::new(1e10, 0.0, 0.0)).to_daffine3();
    /// assert_eq!(a.transform_point3(DVec3::X).x, 1e10 + 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn to_daffine3(self) -> DAffine3 {
        DAffine3::from_scale_rotation_translation(
            self.scale.as_dvec3(),
            self.rotation.as_dquat(),
            self.translation,
        )
    }

    /// The `f32` [`Affine3`] relative to `origin` — usually the camera position — computed in
    /// `f64` and narrowed once (DECISIONS #19): the linear part is
    /// [`to_daffine3`](Self::to_daffine3)'s rounded to `f32`, the translation
    /// `translation − origin` computed in `f64` and rounded. Near `origin` the result keeps
    /// `f32`'s full precision however far both are from the world origin; `relative_to` the
    /// same origin for every object gives the camera-relative model matrices of renderer #29.
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform, Quat, Vec3};
    /// let t = LargeTransform::new(DVec3::new(5e8, 2.0, 0.0), Quat::from_rotation_z(core::f32::consts::FRAC_PI_2), Vec3::splat(2.0));
    /// let a = t.relative_to(DVec3::new(5e8, 0.0, 0.0));
    /// assert!(a.transform_point3(Vec3::X).abs_diff_eq(Vec3::new(0.0, 4.0, 0.0), 1e-6));
    /// ```
    #[inline]
    #[must_use]
    pub fn relative_to(self, origin: DVec3) -> Affine3 {
        Affine3 {
            matrix3: self.to_daffine3().matrix3.as_mat3(),
            translation: (self.translation - origin).as_vec3(),
        }
    }

    /// The point `p` transformed in `f64`: `rotation * (scale * p) + translation` with the
    /// rotation and scale widened ([`DTransform::transform_point3`] of
    /// [`to_dtransform`](Self::to_dtransform)).
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform};
    /// let t = LargeTransform::from_translation(DVec3::new(1e12, 0.0, 0.0));
    /// assert_eq!(t.transform_point3(DVec3::new(0.25, 0.0, 0.0)).x, 1_000_000_000_000.25);
    /// ```
    #[inline]
    #[must_use]
    pub fn transform_point3(self, p: DVec3) -> DVec3 {
        self.to_dtransform().transform_point3(p)
    }

    /// The direction `v` scaled and rotated in `f64`, not translated.
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform};
    /// assert_eq!(LargeTransform::from_translation(DVec3::X).transform_vector3(DVec3::Y), DVec3::Y);
    /// ```
    #[inline]
    #[must_use]
    pub fn transform_vector3(self, v: DVec3) -> DVec3 {
        self.to_dtransform().transform_vector3(v)
    }

    /// `self * child` for a child [`Transform`] given relative to `self`, in TRS form as
    /// [`Transform::mul_transform`]: the translation `self.transform_point3(child.translation)`
    /// in `f64`, the rotation `self.rotation * child.rotation` and the scale
    /// `self.scale * child.scale` in `f32`. Exact for a uniform `self.scale` up to the rounding
    /// of `f32` products (DECISIONS #16).
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform, Transform, Vec3};
    /// let parent = LargeTransform::from_translation(DVec3::new(1e9, 0.0, 0.0));
    /// let world = parent * Transform::from_translation(Vec3::new(0.5, 0.0, 0.0));
    /// assert_eq!(world.translation, DVec3::new(1_000_000_000.5, 0.0, 0.0));
    /// ```
    #[inline]
    #[must_use]
    pub fn mul_transform(self, child: Transform) -> Self {
        Self {
            translation: self.transform_point3(child.translation.as_dvec3()),
            rotation: self.rotation.mul_quat(child.rotation),
            scale: self.scale * child.scale,
        }
    }

    /// `true` if every component is finite.
    ///
    /// ```
    /// use pragma_math::LargeTransform;
    /// assert!(LargeTransform::IDENTITY.is_finite());
    /// assert!(!LargeTransform::NAN.is_finite());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.translation.is_finite() && self.rotation.is_finite() && self.scale.is_finite()
    }

    /// `true` if any component is NaN.
    ///
    /// ```
    /// use pragma_math::LargeTransform;
    /// assert!(LargeTransform::NAN.is_nan());
    /// assert!(!LargeTransform::IDENTITY.is_nan());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_nan(self) -> bool {
        self.translation.is_nan() || self.rotation.is_nan() || self.scale.is_nan()
    }

    /// `true` if every component differs from `rhs`'s by at most `max_abs_diff` (the `f32`
    /// components compared after widening, exactly).
    ///
    /// ```
    /// use pragma_math::{DVec3, LargeTransform};
    /// assert!(LargeTransform::IDENTITY.abs_diff_eq(LargeTransform::from_translation(DVec3::X * 1e-9), 1e-8));
    /// ```
    #[inline]
    #[must_use]
    pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: f64) -> bool {
        self.to_dtransform()
            .abs_diff_eq(rhs.to_dtransform(), max_abs_diff)
    }

    /// The size of the byte encoding: three `f64` and seven `f32`, 52 bytes (the in-memory
    /// padding is not written).
    ///
    /// ```
    /// use pragma_math::LargeTransform;
    /// assert_eq!(LargeTransform::BYTE_LEN, 52);
    /// ```
    pub const BYTE_LEN: usize = 52;

    /// Writes the translation (`f64` `x, y, z`), the rotation (`f32` `x, y, z, w`) and the
    /// scale (`f32` `x, y, z`), little-endian, to the first [`BYTE_LEN`](Self::BYTE_LEN) bytes
    /// of `out` (DECISIONS #18); `None`, writing nothing, if `out` is shorter.
    ///
    /// ```
    /// use pragma_math::LargeTransform;
    /// let mut buf = [0u8; 64];
    /// assert_eq!(LargeTransform::IDENTITY.write_le_bytes(&mut buf), Some(()));
    /// assert_eq!(LargeTransform::from_le_bytes(&buf), Some(LargeTransform::IDENTITY));
    /// assert_eq!(LargeTransform::IDENTITY.write_le_bytes(&mut buf[..51]), None);
    /// ```
    #[inline]
    pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
        let out = out.get_mut(..Self::BYTE_LEN)?;
        let (t, rest) = out.split_at_mut_checked(DVec3::BYTE_LEN)?;
        let (r, s) = rest.split_at_mut_checked(Quat::BYTE_LEN)?;
        self.translation.write_le_bytes(t)?;
        self.rotation.write_le_bytes(r)?;
        self.scale.write_le_bytes(s)
    }

    /// Reads a transform written by [`write_le_bytes`](Self::write_le_bytes); `None` if `bytes`
    /// is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
    ///
    /// ```
    /// use pragma_math::LargeTransform;
    /// assert_eq!(LargeTransform::from_le_bytes(&[0u8; 51]), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::BYTE_LEN)?;
        let (t, rest) = bytes.split_at_checked(DVec3::BYTE_LEN)?;
        let (r, s) = rest.split_at_checked(Quat::BYTE_LEN)?;
        Some(Self {
            translation: DVec3::from_le_bytes(t)?,
            rotation: Quat::from_le_bytes(r)?,
            scale: Vec3::from_le_bytes(s)?,
        })
    }
}

impl Default for LargeTransform {
    /// [`IDENTITY`](Self::IDENTITY).
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl core::ops::Mul<Transform> for LargeTransform {
    type Output = Self;
    /// [`mul_transform`](Self::mul_transform).
    #[inline]
    fn mul(self, rhs: Transform) -> Self {
        self.mul_transform(rhs)
    }
}

impl core::ops::MulAssign<Transform> for LargeTransform {
    #[inline]
    fn mul_assign(&mut self, rhs: Transform) {
        *self = self.mul_transform(rhs);
    }
}

impl From<Transform> for LargeTransform {
    /// [`LargeTransform::from_transform`]: exact.
    #[inline]
    fn from(t: Transform) -> Self {
        Self::from_transform(t)
    }
}
