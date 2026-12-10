//! Matrices: `Mat2`, `Mat3`, `Mat4` (`f32`) and `DMat2`, `DMat3`, `DMat4` (`f64`)
//! (DECISIONS #8, #10, #23, #25, #30).
//!
//! **Column-major** storage (`x_axis`, `y_axis`, … are the columns), **column vectors**:
//! `m * v`, and `a * b` applies `b` first, so a world matrix is `parent * local`. The memory
//! layout of `Mat4` equals WGSL's `mat4x4<f32>`; `Mat3` gets the padded
//! [`write_wgsl_bytes`](Mat3::write_wgsl_bytes) (DECISIONS #25).
//!
//! Every product sums in column order: `m * v = ((x_axis·v.x + y_axis·v.y) + z_axis·v.z) + …`,
//! and `a * b` is `a * b.x_axis`, `a * b.y_axis`, … (DECISIONS #9). Projections and views
//! follow the clip space of `pragma_rhi` / wgpu: right-handed, x, y in −1..1 with +Y up, depth
//! **0..1** (DECISIONS #8).

use crate::scalar;
use crate::{DQuat, DVec2, DVec3, DVec4, Quat, Vec2, Vec3, Vec4};

/// Items of every matrix type.
macro_rules! mat_common {
    ($M:ident, $T:ident, $V:ident, $N:literal, $NN:literal, [$($c:ident),+], [$($i:literal),+], diag: [$($d:ident),+]) => {
        impl $M {
            /// All zeros.
            ///
            #[doc = exm!([$M as M], $T, "assert_eq!(M::ZERO.determinant(), 0.0);")]
            pub const ZERO: Self = Self { $($c: $V::ZERO),+ };

            /// All components NaN.
            ///
            #[doc = exm!([$M as M], $T, "assert!(M::NAN.is_nan());")]
            pub const NAN: Self = Self { $($c: $V::NAN),+ };

            /// A matrix from its columns.
            ///
            #[doc = exm!([$M as M], $T, concat!("assert_eq!(M::from_cols(", $("M::IDENTITY.", stringify!($c), ", ",)+ "), M::IDENTITY);"))]
            #[inline]
            #[must_use]
            pub const fn from_cols($($c: $V),+) -> Self {
                Self { $($c),+ }
            }

            /// The components column after column (the memory order, and WGSL's).
            ///
            #[doc = exm!([$M as M], $T, "let a = M::IDENTITY.to_cols_array();", "assert_eq!(a[0], 1.0);", "assert_eq!(M::from_cols_array(a), M::IDENTITY);")]
            #[inline]
            #[must_use]
            pub fn to_cols_array(self) -> [$T; $NN] {
                let mut out = [0.0; $NN];
                let mut k = out.iter_mut();
                $(
                    for v in self.$c.to_array() {
                        if let Some(o) = k.next() {
                            *o = v;
                        }
                    }
                )+
                out
            }

            /// The inverse of [`to_cols_array`](Self::to_cols_array).
            ///
            #[doc = exm!([$M as M], $T, "assert_eq!(M::from_cols_array(M::IDENTITY.to_cols_array()), M::IDENTITY);")]
            #[inline]
            #[must_use]
            pub fn from_cols_array(a: [$T; $NN]) -> Self {
                let mut k = a.into_iter();
                let mut col = || $V::from_array(core::array::from_fn(|_| k.next().unwrap_or(0.0)));
                Self { $($c: col()),+ }
            }

            /// A diagonal matrix: `diagonal` on the diagonal, zeros elsewhere.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::from_diagonal(V::ONE), M::IDENTITY);")]
            #[inline]
            #[must_use]
            pub fn from_diagonal(diagonal: $V) -> Self {
                let d = diagonal.to_array();
                let mut cols = [$V::ZERO; $N];
                for (k, (col, v)) in cols.iter_mut().zip(d).enumerate() {
                    let mut a = [0.0; $N];
                    if let Some(x) = a.get_mut(k) {
                        *x = v;
                    }
                    *col = $V::from_array(a);
                }
                let [$($c),+] = cols;
                Self { $($c),+ }
            }

            /// The column at `index` (0 = `x_axis`), or `None` past the last one. There is no
            /// `Index` implementation: indexing would panic (DECISIONS #13).
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::IDENTITY.col(0), Some(V::X));", concat!("assert_eq!(M::IDENTITY.col(", stringify!($N), "), None);"))]
            #[inline]
            #[must_use]
            pub fn col(self, index: usize) -> Option<$V> {
                [$(self.$c),+].get(index).copied()
            }

            /// The row at `index` (0 = the first components of every column), or `None` past
            /// the last one.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::IDENTITY.row(1), Some(V::Y));", concat!("assert_eq!(M::IDENTITY.row(", stringify!($N), "), None);"))]
            #[inline]
            #[must_use]
            pub fn row(self, index: usize) -> Option<$V> {
                Some($V::new($(self.$c.get(index)?),+))
            }

            /// The transpose: rows become columns.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "let m = M::from_cols_array(core::array::from_fn(|i| i as T));", "assert_eq!(m.transpose().col(0), m.row(0));", "assert_eq!(m.transpose().transpose(), m);")]
            #[inline]
            #[must_use]
            pub fn transpose(self) -> Self {
                let r = |i: usize| self.row(i).unwrap_or($V::NAN);
                Self { $($c: r($i)),+ }
            }

            /// `m * v`: the columns weighted by the components of `v`, summed in column order
            /// (`((x_axis·v.x + y_axis·v.y) + z_axis·v.z) + …`).
            ///
            #[doc = exm!([$M as M, $V as V], $T, "let v = V::ONE * 2.0;", "assert_eq!(M::IDENTITY.mul_vec(v), v);", "assert_eq!(M::from_diagonal(v) * V::ONE, v);")]
            #[inline]
            #[must_use]
            pub fn mul_vec(self, v: $V) -> $V {
                fold!(core::ops::Add::add; $(self.$c * v.$d),+)
            }

            /// `self * rhs`: applies `rhs` first. Column `k` of the product is
            /// `self * rhs.col(k)`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "let a = M::from_diagonal(V::ONE * 2.0);", "let b = M::from_diagonal(V::ONE * 3.0);", "assert_eq!(a.mul_mat(b), M::from_diagonal(V::ONE * 6.0));")]
            #[inline]
            #[must_use]
            pub fn mul_mat(self, rhs: Self) -> Self {
                Self { $($c: self.mul_vec(rhs.$c)),+ }
            }

            /// `true` if every component is finite.
            ///
            #[doc = exm!([$M as M], $T, "assert!(M::IDENTITY.is_finite());", "assert!(!M::NAN.is_finite());")]
            #[inline]
            #[must_use]
            pub fn is_finite(self) -> bool {
                $(self.$c.is_finite())&&+
            }

            /// `true` if any component is NaN.
            ///
            #[doc = exm!([$M as M], $T, "assert!(M::NAN.is_nan());", "assert!(!M::ZERO.is_nan());")]
            #[inline]
            #[must_use]
            pub fn is_nan(self) -> bool {
                $(self.$c.is_nan())||+
            }

            /// `true` if every component differs from `rhs`'s by at most `max_abs_diff`.
            ///
            #[doc = exm!([$M as M], $T, "assert!(M::IDENTITY.abs_diff_eq(M::IDENTITY * 1.000_001, 1e-5));", "assert!(!M::IDENTITY.abs_diff_eq(M::ZERO, 0.5));")]
            #[inline]
            #[must_use]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: $T) -> bool {
                $(self.$c.abs_diff_eq(rhs.$c, max_abs_diff))&&+
            }

            /// The size of the byte encoding: the columns, packed.
            ///
            #[doc = exm!([$M as M], $T, concat!("assert_eq!(M::BYTE_LEN, ", stringify!($NN), " * size_of::<T>());"))]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_cols_array`](Self::to_cols_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18); `None`, writing
            /// nothing, if `out` is shorter.
            ///
            #[doc = exm!([$M as M], $T, "let mut buf = [0u8; 160];", "assert_eq!(M::IDENTITY.write_le_bytes(&mut buf), Some(()));", "assert_eq!(M::from_le_bytes(&buf), Some(M::IDENTITY));", "assert_eq!(M::IDENTITY.write_le_bytes(&mut buf[..M::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let mut out = out.get_mut(..Self::BYTE_LEN)?;
                $(
                    let (head, rest) = out.split_at_mut_checked($V::BYTE_LEN)?;
                    self.$c.write_le_bytes(head)?;
                    out = rest;
                )+
                let _ = out;
                Some(())
            }

            /// Reads a matrix written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$M as M], $T, "assert_eq!(M::from_le_bytes(&[0u8; 3]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let mut bytes = bytes.get(..Self::BYTE_LEN)?;
                $(
                    let (head, rest) = bytes.split_at_checked($V::BYTE_LEN)?;
                    let $c = $V::from_le_bytes(head)?;
                    bytes = rest;
                )+
                let _ = bytes;
                Some(Self { $($c),+ })
            }

            /// The singularity test of the `try_inverse` functions (DECISIONS #30): `true` if
            /// `|det| > 4·N·ε·perm(|m|)`, where `perm(|m|)` — the determinant's expansion with
            /// every term made positive — bounds the rounding error of the computed `det`. The
            /// test is relative (invariant under scaling the matrix, its rows or its columns)
            /// and rejects exactly the determinants that are indistinguishable from rounding
            /// noise, and zero, NaN and overflowing ones; an affine matrix with a large
            /// translation stays invertible.
            #[inline]
            fn invertible(self, det: $T) -> bool {
                scalar::abs(det) > (4.0 * $N as $T) * $T::EPSILON * self.det_noise_bound()
            }
        }

        impl Default for $M {
            /// [`IDENTITY`](Self::IDENTITY).
            #[inline]
            fn default() -> Self {
                Self::IDENTITY
            }
        }

        impl core::ops::Mul for $M {
            type Output = Self;
            /// [`mul_mat`](Self::mul_mat).
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                self.mul_mat(rhs)
            }
        }
        impl core::ops::MulAssign for $M {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = self.mul_mat(rhs);
            }
        }
        impl core::ops::Mul<$V> for $M {
            type Output = $V;
            /// [`mul_vec`](Self::mul_vec).
            #[inline]
            fn mul(self, rhs: $V) -> $V {
                self.mul_vec(rhs)
            }
        }
        impl core::ops::Mul<$T> for $M {
            type Output = Self;
            /// Every component times `rhs`.
            #[inline]
            fn mul(self, rhs: $T) -> Self {
                Self { $($c: self.$c * rhs),+ }
            }
        }
        impl core::ops::Mul<$M> for $T {
            type Output = $M;
            /// Every component times `self`.
            #[inline]
            fn mul(self, rhs: $M) -> $M {
                $M { $($c: self * rhs.$c),+ }
            }
        }
        impl core::ops::Add for $M {
            type Output = Self;
            /// Component-wise.
            #[inline]
            fn add(self, rhs: Self) -> Self {
                Self { $($c: self.$c + rhs.$c),+ }
            }
        }
        impl core::ops::Sub for $M {
            type Output = Self;
            /// Component-wise.
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self { $($c: self.$c - rhs.$c),+ }
            }
        }
        impl core::ops::Neg for $M {
            type Output = Self;
            /// Component-wise.
            #[inline]
            fn neg(self) -> Self {
                Self { $($c: -self.$c),+ }
            }
        }
        impl From<$M> for [$T; $NN] {
            #[inline]
            fn from(m: $M) -> Self {
                m.to_cols_array()
            }
        }

        // The columns, packed; the scalar's alignment (DECISIONS #11, #23).
        const _: () = assert!(core::mem::size_of::<$M>() == $NN * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::align_of::<$M>() == core::mem::align_of::<$T>());
    };
}

/// 2×2 items.
macro_rules! mat2 {
    ($M:ident, $T:ident, $V:ident) => {
        mat_common!($M, $T, $V, 2, 4, [x_axis, y_axis], [0, 1], diag: [x, y]);

        impl $M {
            /// The identity.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::IDENTITY * V::new(1.0, 2.0), V::new(1.0, 2.0));")]
            pub const IDENTITY: Self = Self { x_axis: $V::X, y_axis: $V::Y };

            /// The scale by `scale.x` along X and `scale.y` along Y.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::from_scale(V::new(2.0, 3.0)) * V::ONE, V::new(2.0, 3.0));")]
            #[inline]
            #[must_use]
            pub fn from_scale(scale: $V) -> Self {
                Self::from_diagonal(scale)
            }

            /// The rotation by `angle` radians, counter-clockwise (+X toward +Y): columns
            /// `(cos, sin)` and `(−sin, cos)`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert!((M::from_angle(T::FRAC_PI_2) * V::X).abs_diff_eq(V::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_angle(angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle);
                Self { x_axis: $V::new(c, s), y_axis: $V::new(-s, c) }
            }

            /// Scale, then rotation: `from_angle(angle) * from_scale(scale)`, i.e. the
            /// columns `(cos, sin)·scale.x` and `(−sin, cos)·scale.y`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "let m = M::from_scale_angle(V::new(2.0, 1.0), T::FRAC_PI_2);", "assert!((m * V::X).abs_diff_eq(V::new(0.0, 2.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_scale_angle(scale: $V, angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle);
                Self { x_axis: $V::new(c * scale.x, s * scale.x), y_axis: $V::new(-s * scale.y, c * scale.y) }
            }

            /// The determinant, `x_axis.x·y_axis.y − y_axis.x·x_axis.y`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::from_scale(V::new(2.0, 3.0)).determinant(), 6.0);")]
            #[inline]
            #[must_use]
            pub fn determinant(self) -> $T {
                self.x_axis.x * self.y_axis.y - self.y_axis.x * self.x_axis.y
            }

            /// `|x_axis.x·y_axis.y| + |y_axis.x·x_axis.y|`: the error bound of
            /// [`determinant`](Self::determinant).
            #[inline]
            fn det_noise_bound(self) -> $T {
                scalar::abs(self.x_axis.x * self.y_axis.y) + scalar::abs(self.y_axis.x * self.x_axis.y)
            }

            /// The inverse, or `None` if the matrix is singular by the relative test of
            /// DECISIONS #30 (the determinant is within its own rounding error of 0, or is NaN
            /// or infinite) or the result is not finite. Computed as the adjugate times
            /// `1/det`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "let m = M::from_scale_angle(V::new(2.0, 0.5), 0.75);", "assert!((m * m.try_inverse().unwrap()).abs_diff_eq(M::IDENTITY, 1e-6));", "assert_eq!(M::ZERO.try_inverse(), None);")]
            #[inline]
            #[must_use]
            pub fn try_inverse(self) -> Option<Self> {
                let det = self.determinant();
                if !self.invertible(det) {
                    return None;
                }
                let k = 1.0 / det;
                let inv = Self {
                    x_axis: $V::new(self.y_axis.y * k, -self.x_axis.y * k),
                    y_axis: $V::new(-self.y_axis.x * k, self.x_axis.x * k),
                };
                if inv.is_finite() { Some(inv) } else { None }
            }
        }
    };
}

/// 3×3 items.
macro_rules! mat3 {
    ($M:ident, $T:ident, $V:ident, $V2:ident, $Q:ident, $M2:ident, $M4:ident) => {
        mat_common!($M, $T, $V, 3, 9, [x_axis, y_axis, z_axis], [0, 1, 2], diag: [x, y, z]);

        impl $M {
            /// The identity.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::IDENTITY * V::new(1.0, 2.0, 3.0), V::new(1.0, 2.0, 3.0));")]
            pub const IDENTITY: Self = Self { x_axis: $V::X, y_axis: $V::Y, z_axis: $V::Z };

            /// The scale by `scale` along each axis.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::from_scale(V::new(2.0, 3.0, 4.0)) * V::ONE, V::new(2.0, 3.0, 4.0));")]
            #[inline]
            #[must_use]
            pub fn from_scale(scale: $V) -> Self {
                Self::from_diagonal(scale)
            }

            /// The rotation matrix of a **unit** quaternion. With `x2 = x + x` etc.:
            /// columns `(1 − (yy + zz), xy + wz, xz − wy)`, `(xy − wz, 1 − (xx + zz), yz + wx)`,
            /// `(xz + wy, yz − wx, 1 − (xx + yy))`, where `xy = x·y2`, `wz = w·z2`, …
            ///
            #[doc = exm!([$M as M, $Q as Q, $V as V], $T, "let q = Q::from_rotation_z(T::FRAC_PI_2);", "assert!((M::from_quat(q) * V::X).abs_diff_eq(V::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_quat(q: $Q) -> Self {
                let (x2, y2, z2) = (q.x + q.x, q.y + q.y, q.z + q.z);
                let (xx, xy, xz) = (q.x * x2, q.x * y2, q.x * z2);
                let (yy, yz, zz) = (q.y * y2, q.y * z2, q.z * z2);
                let (wx, wy, wz) = (q.w * x2, q.w * y2, q.w * z2);
                Self {
                    x_axis: $V::new(1.0 - (yy + zz), xy + wz, xz - wy),
                    y_axis: $V::new(xy - wz, 1.0 - (xx + zz), yz + wx),
                    z_axis: $V::new(xz + wy, yz - wx, 1.0 - (xx + yy)),
                }
            }

            /// The rotation by `angle` radians about the **unit** `axis`:
            #[doc = concat!("`from_quat(", stringify!($Q), "::from_axis_angle(axis, angle))`.")]
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert!((M::from_axis_angle(V::Y, T::FRAC_PI_2) * V::Z).abs_diff_eq(V::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_axis_angle(axis: $V, angle: $T) -> Self {
                Self::from_quat($Q::from_axis_angle(axis, angle))
            }

            /// The rotation by `angle` radians about +X: columns `(1, 0, 0)`,
            /// `(0, cos, sin)`, `(0, −sin, cos)`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert!((M::from_rotation_x(T::FRAC_PI_2) * V::Y).abs_diff_eq(V::Z, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_x(angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle);
                Self { x_axis: $V::X, y_axis: $V::new(0.0, c, s), z_axis: $V::new(0.0, -s, c) }
            }

            /// The rotation by `angle` radians about +Y: columns `(cos, 0, −sin)`,
            /// `(0, 1, 0)`, `(sin, 0, cos)`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert!((M::from_rotation_y(T::FRAC_PI_2) * V::Z).abs_diff_eq(V::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_y(angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle);
                Self { x_axis: $V::new(c, 0.0, -s), y_axis: $V::Y, z_axis: $V::new(s, 0.0, c) }
            }

            /// The rotation by `angle` radians about +Z: columns `(cos, sin, 0)`,
            /// `(−sin, cos, 0)`, `(0, 0, 1)`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert!((M::from_rotation_z(T::FRAC_PI_2) * V::X).abs_diff_eq(V::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_z(angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle);
                Self { x_axis: $V::new(c, s, 0.0), y_axis: $V::new(-s, c, 0.0), z_axis: $V::Z }
            }

            #[doc = concat!("The upper-left 3×3 part of a [`", stringify!($M4), "`] (its linear part).")]
            ///
            #[doc = exm!([$M as M, $M4 as M4], $T, "assert_eq!(M::from_mat4(M4::IDENTITY), M::IDENTITY);")]
            #[inline]
            #[must_use]
            pub fn from_mat4(m: $M4) -> Self {
                Self { x_axis: m.x_axis.truncate(), y_axis: m.y_axis.truncate(), z_axis: m.z_axis.truncate() }
            }

            #[doc = concat!("A [`", stringify!($M2), "`] as the upper-left part, with `(0, 0, 1)` as the last row and")]
            /// column (a 2D linear map in homogeneous form).
            ///
            #[doc = exm!([$M as M, $M2 as M2], $T, "assert_eq!(M::from_mat2(M2::IDENTITY), M::IDENTITY);")]
            #[inline]
            #[must_use]
            pub fn from_mat2(m: $M2) -> Self {
                Self { x_axis: m.x_axis.extend(0.0), y_axis: m.y_axis.extend(0.0), z_axis: $V::Z }
            }

            /// The view rotation of [`look_to_rh`](crate::Mat4::look_to_rh): rows `s`, `u`,
            /// `−f` with `f = dir/|dir|`, `s = (f × up)/|f × up|`, `u = s × f`. Total with the
            /// fallbacks of DECISIONS #30 (a `dir` without direction is −Z; an `up` parallel to
            /// it is replaced by a fixed perpendicular).
            ///
            #[doc = exm!([$M as M, $V as V], $T, "let m = M::look_to_rh(V::NEG_X, V::Y);", "assert!((m * V::NEG_X).abs_diff_eq(V::FORWARD, 1e-6));", "assert!((M::look_to_rh(V::Y, V::Y) * V::Y).abs_diff_eq(V::FORWARD, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn look_to_rh(dir: $V, up: $V) -> Self {
                let (f, s, u) = $V::look_basis(dir, up);
                Self::from_basis_rows(f, s, u)
            }

            /// [`look_to_rh`](Self::look_to_rh), or `None` if `dir` has no direction or is
            /// parallel to `up`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::try_look_to_rh(V::ZERO, V::Y), None);", "assert_eq!(M::try_look_to_rh(V::X, V::Y), Some(M::look_to_rh(V::X, V::Y)));")]
            #[inline]
            #[must_use]
            pub fn try_look_to_rh(dir: $V, up: $V) -> Option<Self> {
                let (f, s, u) = $V::try_look_basis(dir, up)?;
                Some(Self::from_basis_rows(f, s, u))
            }

            /// The matrix with rows `s`, `u`, `−f`.
            #[inline]
            fn from_basis_rows(f: $V, s: $V, u: $V) -> Self {
                Self {
                    x_axis: $V::new(s.x, u.x, -f.x),
                    y_axis: $V::new(s.y, u.y, -f.y),
                    z_axis: $V::new(s.z, u.z, -f.z),
                }
            }

            /// The determinant, the triple product `x_axis · (y_axis × z_axis)`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::from_scale(V::new(2.0, 3.0, 4.0)).determinant(), 24.0);", "assert!((M::from_rotation_y(1.0).determinant() - 1.0).abs() < 1e-6);")]
            #[inline]
            #[must_use]
            pub fn determinant(self) -> $T {
                self.x_axis.dot(self.y_axis.cross(self.z_axis))
            }

            /// `|a| · (|b| ×₊ |c|)` on the absolute columns, with every product of the cross
            /// product added: the error bound of [`determinant`](Self::determinant).
            #[inline]
            fn det_noise_bound(self) -> $T {
                let (a, b, c) = (self.x_axis.abs(), self.y_axis.abs(), self.z_axis.abs());
                a.dot($V::new(b.y * c.z + b.z * c.y, b.z * c.x + b.x * c.z, b.x * c.y + b.y * c.x))
            }

            /// The inverse, or `None` if the matrix is singular by the relative test of
            /// DECISIONS #30 (the determinant is within its own rounding error of 0, or is NaN
            /// or infinite) or the result is not finite. With columns `a, b, c`: the rows of
            /// the inverse are `b × c`, `c × a`, `a × b`, each times `1/det`.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "let m = M::from_rotation_x(0.5) * M::from_scale(V::new(2.0, 3.0, 0.5));", "assert!((m * m.try_inverse().unwrap()).abs_diff_eq(M::IDENTITY, 1e-5));", "assert_eq!(M::from_scale(V::new(1.0, 0.0, 1.0)).try_inverse(), None);")]
            #[inline]
            #[must_use]
            pub fn try_inverse(self) -> Option<Self> {
                let (a, b, c) = (self.x_axis, self.y_axis, self.z_axis);
                let (r0, r1, r2) = (b.cross(c), c.cross(a), a.cross(b));
                let det = a.dot(r0);
                if !self.invertible(det) {
                    return None;
                }
                let k = 1.0 / det;
                let inv = Self::from_cols(r0 * k, r1 * k, r2 * k).transpose();
                if inv.is_finite() { Some(inv) } else { None }
            }

            /// `self * (p, 1)` for a 2D homogeneous matrix: the point `p` transformed, without
            /// the division by the third component (an affine 2D map).
            ///
            #[doc = exm!([$M as M, $V2 as V2, $V as V], $T, "let m = M::from_cols(V::X, V::Y, V::new(5.0, 6.0, 1.0));", "assert_eq!(m.transform_point2(V2::ONE), V2::new(6.0, 7.0));")]
            #[inline]
            #[must_use]
            pub fn transform_point2(self, p: $V2) -> $V2 {
                (self.x_axis.xy() * p.x + self.y_axis.xy() * p.y) + self.z_axis.xy()
            }

            /// `self * (v, 0)` for a 2D homogeneous matrix: the direction `v` transformed,
            /// without the translation.
            ///
            #[doc = exm!([$M as M, $V2 as V2, $V as V], $T, "let m = M::from_cols(V::X, V::Y, V::new(5.0, 6.0, 1.0));", "assert_eq!(m.transform_vector2(V2::ONE), V2::ONE);")]
            #[inline]
            #[must_use]
            pub fn transform_vector2(self, v: $V2) -> $V2 {
                self.x_axis.xy() * v.x + self.y_axis.xy() * v.y
            }
        }
    };
}

/// 4×4 items, projections and views.
macro_rules! mat4 {
    ($M:ident, $T:ident, $V:ident, $V3:ident, $Q:ident, $M3:ident) => {
        mat_common!($M, $T, $V, 4, 16, [x_axis, y_axis, z_axis, w_axis], [0, 1, 2, 3], diag: [x, y, z, w]);

        impl $M {
            /// The identity.
            ///
            #[doc = exm!([$M as M, $V as V], $T, "assert_eq!(M::IDENTITY * V::ONE, V::ONE);")]
            pub const IDENTITY: Self = Self { x_axis: $V::X, y_axis: $V::Y, z_axis: $V::Z, w_axis: $V::W };

            #[doc = concat!("A [`", stringify!($M3), "`] as the linear part, no translation, `(0, 0, 0, 1)` as the last")]
            /// row.
            ///
            #[doc = exm!([$M as M, $M3 as M3], $T, "assert_eq!(M::from_mat3(M3::IDENTITY), M::IDENTITY);")]
            #[inline]
            #[must_use]
            pub fn from_mat3(m: $M3) -> Self {
                Self { x_axis: m.x_axis.extend(0.0), y_axis: m.y_axis.extend(0.0), z_axis: m.z_axis.extend(0.0), w_axis: $V::W }
            }

            #[doc = concat!("The translation by `translation`: [`IDENTITY`](Self::IDENTITY) with `(translation, 1)` as")]
            /// the last column.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert_eq!(M::from_translation(V3::X).transform_point3(V3::ZERO), V3::X);")]
            #[inline]
            #[must_use]
            pub fn from_translation(translation: $V3) -> Self {
                Self { w_axis: translation.extend(1.0), ..Self::IDENTITY }
            }

            /// The scale by `scale` along each axis.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert_eq!(M::from_scale(V3::splat(2.0)).transform_point3(V3::ONE), V3::splat(2.0));")]
            #[inline]
            #[must_use]
            pub fn from_scale(scale: $V3) -> Self {
                Self::from_diagonal(scale.extend(1.0))
            }

            #[doc = concat!("The rotation of a **unit** quaternion: [`", stringify!($M3), "::from_quat`] as the linear part.")]
            ///
            #[doc = exm!([$M as M, $Q as Q, $V3 as V3], $T, "let m = M::from_quat(Q::from_rotation_y(T::FRAC_PI_2));", "assert!(m.transform_vector3(V3::Z).abs_diff_eq(V3::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_quat(rotation: $Q) -> Self {
                Self::from_mat3($M3::from_quat(rotation))
            }

            /// The rotation by `angle` radians about the **unit** `axis`.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert!(M::from_axis_angle(V3::Z, T::FRAC_PI_2).transform_vector3(V3::X).abs_diff_eq(V3::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_axis_angle(axis: $V3, angle: $T) -> Self {
                Self::from_mat3($M3::from_axis_angle(axis, angle))
            }

            #[doc = concat!("The rotation by `angle` radians about +X ([`", stringify!($M3), "::from_rotation_x`]).")]
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert!(M::from_rotation_x(T::FRAC_PI_2).transform_vector3(V3::Y).abs_diff_eq(V3::Z, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_x(angle: $T) -> Self {
                Self::from_mat3($M3::from_rotation_x(angle))
            }

            #[doc = concat!("The rotation by `angle` radians about +Y ([`", stringify!($M3), "::from_rotation_y`]).")]
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert!(M::from_rotation_y(T::FRAC_PI_2).transform_vector3(V3::Z).abs_diff_eq(V3::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_y(angle: $T) -> Self {
                Self::from_mat3($M3::from_rotation_y(angle))
            }

            #[doc = concat!("The rotation by `angle` radians about +Z ([`", stringify!($M3), "::from_rotation_z`]).")]
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert!(M::from_rotation_z(T::FRAC_PI_2).transform_vector3(V3::X).abs_diff_eq(V3::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_z(angle: $T) -> Self {
                Self::from_mat3($M3::from_rotation_z(angle))
            }

            /// Rotation then translation: `translation * rotation`.
            ///
            #[doc = exm!([$M as M, $Q as Q, $V3 as V3], $T, "let m = M::from_rotation_translation(Q::from_rotation_z(T::FRAC_PI_2), V3::X);", "assert!(m.transform_point3(V3::X).abs_diff_eq(V3::new(1.0, 1.0, 0.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_translation(rotation: $Q, translation: $V3) -> Self {
                Self { w_axis: translation.extend(1.0), ..Self::from_quat(rotation) }
            }

            /// Scale, then rotation, then translation (TRS, glTF's order):
            /// `translation * rotation * scale`. The linear columns are the rotation's
            /// columns times `scale.x`, `scale.y`, `scale.z`.
            ///
            #[doc = exm!([$M as M, $Q as Q, $V3 as V3], $T, "let m = M::from_scale_rotation_translation(V3::splat(2.0), Q::IDENTITY, V3::Y);", "assert_eq!(m.transform_point3(V3::X), V3::new(2.0, 1.0, 0.0));")]
            #[inline]
            #[must_use]
            pub fn from_scale_rotation_translation(scale: $V3, rotation: $Q, translation: $V3) -> Self {
                let r = $M3::from_quat(rotation);
                Self {
                    x_axis: (r.x_axis * scale.x).extend(0.0),
                    y_axis: (r.y_axis * scale.y).extend(0.0),
                    z_axis: (r.z_axis * scale.z).extend(0.0),
                    w_axis: translation.extend(1.0),
                }
            }

            /// The inverse of
            /// [`from_scale_rotation_translation`](Self::from_scale_rotation_translation) for
            /// an affine matrix (last row `(0, 0, 0, 1)`, which is not checked) without shear:
            /// scale = the lengths of the linear columns, the X one negated when the linear
            /// part's determinant is negative (a mirror); rotation = the columns divided by the
            /// scale ([`from_mat3`](crate::Quat::from_mat3)); translation = `w_axis.xyz`.
            /// `None` if the linear part is singular by the relative test of DECISIONS #30 or
            /// not finite — then no rotation is meaningful (DECISIONS #13).
            ///
            #[doc = exm!([$M as M, $Q as Q, $V3 as V3], $T, "let q = Q::from_rotation_x(0.5);", "let m = M::from_scale_rotation_translation(V3::new(1.0, 2.0, 3.0), q, V3::Z);", "let (s, r, t) = m.to_scale_rotation_translation().unwrap();", "assert!(s.abs_diff_eq(V3::new(1.0, 2.0, 3.0), 1e-5) && r.abs_diff_eq(q, 1e-5) && t == V3::Z);", "assert_eq!(M::from_scale(V3::ZERO).to_scale_rotation_translation(), None);")]
            #[inline]
            #[must_use]
            pub fn to_scale_rotation_translation(self) -> Option<($V3, $Q, $V3)> {
                let linear = $M3::from_mat4(self);
                let det = linear.determinant();
                if !linear.invertible(det) || !linear.is_finite() {
                    return None;
                }
                let sx = scalar::copysign(linear.x_axis.length(), det);
                let scale = $V3::new(sx, linear.y_axis.length(), linear.z_axis.length());
                let rotation = $Q::from_mat3($M3::from_cols(
                    linear.x_axis / scale.x,
                    linear.y_axis / scale.y,
                    linear.z_axis / scale.z,
                ));
                Some((scale, rotation, self.w_axis.truncate()))
            }

            /// The point `p` transformed by an **affine** matrix:
            /// `((x_axis·p.x + y_axis·p.y) + z_axis·p.z) + w_axis`, on the `xyz` parts of the
            /// columns. The last row is ignored — no division by `w`; for a projection use
            /// [`project_point3`](Self::project_point3).
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let m = M::from_translation(V3::new(1.0, 2.0, 3.0));", "assert_eq!(m.transform_point3(V3::ONE), V3::new(2.0, 3.0, 4.0));")]
            #[inline]
            #[must_use]
            pub fn transform_point3(self, p: $V3) -> $V3 {
                ((self.x_axis.truncate() * p.x + self.y_axis.truncate() * p.y)
                    + self.z_axis.truncate() * p.z)
                    + self.w_axis.truncate()
            }

            /// The direction `v` transformed by the linear part:
            /// `(x_axis·v.x + y_axis·v.y) + z_axis·v.z` on the `xyz` parts; no translation.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let m = M::from_translation(V3::new(1.0, 2.0, 3.0));", "assert_eq!(m.transform_vector3(V3::ONE), V3::ONE);")]
            #[inline]
            #[must_use]
            pub fn transform_vector3(self, v: $V3) -> $V3 {
                (self.x_axis.truncate() * v.x + self.y_axis.truncate() * v.y)
                    + self.z_axis.truncate() * v.z
            }

            /// The point `p` through a projective matrix: `c = self * (p, 1)`, then
            /// `c.xyz / c.w` (three divisions). A point with `c.w = 0` (on the camera's plane)
            /// has no projection: the result is then ±∞ or NaN, as IEEE division gives it;
            /// [`try_project_point3`](Self::try_project_point3) reports it instead.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let proj = M::perspective_rh(T::FRAC_PI_2, 1.0, 1.0, 100.0);", "let ndc = proj.project_point3(V3::new(0.0, 0.0, -1.0));", "assert_eq!(ndc.z, 0.0); // the near plane maps to depth 0")]
            #[inline]
            #[must_use]
            pub fn project_point3(self, p: $V3) -> $V3 {
                let c = self.mul_vec(p.extend(1.0));
                c.truncate() / c.w
            }

            /// [`project_point3`](Self::project_point3), or `None` if the result is not finite
            /// (`c.w = 0`, or a non-finite input or matrix).
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let proj = M::perspective_rh(T::FRAC_PI_2, 1.0, 1.0, 100.0);", "assert_eq!(proj.try_project_point3(V3::ZERO), None);", "assert!(proj.try_project_point3(V3::FORWARD).is_some());")]
            #[inline]
            #[must_use]
            pub fn try_project_point3(self, p: $V3) -> Option<$V3> {
                let r = self.project_point3(p);
                if r.is_finite() { Some(r) } else { None }
            }

            /// The determinant, by the Laplace expansion along the first two rows: with
            /// `sₖ` the 2×2 minors of rows 0–1 and `cₖ` those of rows 2–3,
            /// `det = s0·c5 − s1·c4 + s2·c3 + s3·c2 − s4·c1 + s5·c0`, summed left to right.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert_eq!(M::from_scale(V3::new(2.0, 3.0, 4.0)).determinant(), 24.0);", "assert_eq!(M::from_translation(V3::ONE).determinant(), 1.0);")]
            #[inline]
            #[must_use]
            pub fn determinant(self) -> $T {
                let ([s0, s1, s2, s3, s4, s5], [c0, c1, c2, c3, c4, c5]) = self.minors();
                s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
            }

            /// The 2×2 minors of rows 0–1 (`s`) and rows 2–3 (`c`), in the order of
            /// [`determinant`](Self::determinant).
            #[inline]
            #[allow(clippy::many_single_char_names, reason = "the standard names of the expansion")]
            fn minors(self) -> ([$T; 6], [$T; 6]) {
                let (a, b, c, d) = (self.x_axis, self.y_axis, self.z_axis, self.w_axis);
                (
                    [
                        a.x * b.y - b.x * a.y,
                        a.x * c.y - c.x * a.y,
                        a.x * d.y - d.x * a.y,
                        b.x * c.y - c.x * b.y,
                        b.x * d.y - d.x * b.y,
                        c.x * d.y - d.x * c.y,
                    ],
                    [
                        a.z * b.w - b.z * a.w,
                        a.z * c.w - c.z * a.w,
                        a.z * d.w - d.z * a.w,
                        b.z * c.w - c.z * b.w,
                        b.z * d.w - d.z * b.w,
                        c.z * d.w - d.z * c.w,
                    ],
                )
            }

            /// The determinant's expansion on the absolute values with every sign `+`: the
            /// error bound of [`determinant`](Self::determinant).
            #[inline]
            fn det_noise_bound(self) -> $T {
                let m = Self {
                    x_axis: self.x_axis.abs(),
                    y_axis: self.y_axis.abs(),
                    z_axis: self.z_axis.abs(),
                    w_axis: self.w_axis.abs(),
                };
                let (a, b, c, d) = (m.x_axis, m.y_axis, m.z_axis, m.w_axis);
                let s = [
                    a.x * b.y + b.x * a.y,
                    a.x * c.y + c.x * a.y,
                    a.x * d.y + d.x * a.y,
                    b.x * c.y + c.x * b.y,
                    b.x * d.y + d.x * b.y,
                    c.x * d.y + d.x * c.y,
                ];
                let c = [
                    a.z * b.w + b.z * a.w,
                    a.z * c.w + c.z * a.w,
                    a.z * d.w + d.z * a.w,
                    b.z * c.w + c.z * b.w,
                    b.z * d.w + d.z * b.w,
                    c.z * d.w + d.z * c.w,
                ];
                let ([s0, s1, s2, s3, s4, s5], [c0, c1, c2, c3, c4, c5]) = (s, c);
                s0 * c5 + s1 * c4 + s2 * c3 + s3 * c2 + s4 * c1 + s5 * c0
            }

            /// The inverse, or `None` if the matrix is singular by the relative test of
            /// DECISIONS #30 (the determinant is within its own rounding error of 0, or is NaN
            /// or infinite) or the result is not finite. The
            /// adjugate from the minors of [`determinant`](Self::determinant) (each entry three
            /// products summed left to right), times `1/det`. Projection matrices are
            /// invertible: unprojecting a screen point is
            /// `view_proj.try_inverse()?.project_point3(ndc)`.
            ///
            #[doc = exm!([$M as M, $Q as Q, $V3 as V3], $T, "let m = M::from_scale_rotation_translation(V3::new(1.0, 2.0, 0.5), Q::from_rotation_y(0.5), V3::ONE);", "assert!((m * m.try_inverse().unwrap()).abs_diff_eq(M::IDENTITY, 1e-5));", "assert_eq!(M::ZERO.try_inverse(), None);")]
            #[inline]
            #[must_use]
            #[allow(clippy::similar_names, reason = "the standard names of the expansion")]
            pub fn try_inverse(self) -> Option<Self> {
                let det = self.determinant();
                if !self.invertible(det) {
                    return None;
                }
                let k = 1.0 / det;
                // a_rc: row r, column c.
                let (a00, a10, a20, a30) = (self.x_axis.x, self.x_axis.y, self.x_axis.z, self.x_axis.w);
                let (a01, a11, a21, a31) = (self.y_axis.x, self.y_axis.y, self.y_axis.z, self.y_axis.w);
                let (a02, a12, a22, a32) = (self.z_axis.x, self.z_axis.y, self.z_axis.z, self.z_axis.w);
                let (a03, a13, a23, a33) = (self.w_axis.x, self.w_axis.y, self.w_axis.z, self.w_axis.w);
                let ([s0, s1, s2, s3, s4, s5], [c0, c1, c2, c3, c4, c5]) = self.minors();
                let inv = Self {
                    x_axis: $V::new(
                        (a11 * c5 - a12 * c4 + a13 * c3) * k,
                        (-a10 * c5 + a12 * c2 - a13 * c1) * k,
                        (a10 * c4 - a11 * c2 + a13 * c0) * k,
                        (-a10 * c3 + a11 * c1 - a12 * c0) * k,
                    ),
                    y_axis: $V::new(
                        (-a01 * c5 + a02 * c4 - a03 * c3) * k,
                        (a00 * c5 - a02 * c2 + a03 * c1) * k,
                        (-a00 * c4 + a01 * c2 - a03 * c0) * k,
                        (a00 * c3 - a01 * c1 + a02 * c0) * k,
                    ),
                    z_axis: $V::new(
                        (a31 * s5 - a32 * s4 + a33 * s3) * k,
                        (-a30 * s5 + a32 * s2 - a33 * s1) * k,
                        (a30 * s4 - a31 * s2 + a33 * s0) * k,
                        (-a30 * s3 + a31 * s1 - a32 * s0) * k,
                    ),
                    w_axis: $V::new(
                        (-a21 * s5 + a22 * s4 - a23 * s3) * k,
                        (a20 * s5 - a22 * s2 + a23 * s1) * k,
                        (-a20 * s4 + a21 * s2 - a23 * s0) * k,
                        (a20 * s3 - a21 * s1 + a22 * s0) * k,
                    ),
                };
                if inv.is_finite() { Some(inv) } else { None }
            }

            // --- Projections and views (DECISIONS #8, #30) --------------------------------

            /// The standard perspective projection: right-handed, the camera looks down −Z,
            /// depth **0 at `near`, 1 at `far`** (wgpu's clip space). `fov_y` is the vertical
            /// field of view in radians, `aspect` = width / height. With
            /// `h = cos(fov_y/2) / sin(fov_y/2)`, `w = h / aspect`, `r = far / (near − far)`:
            /// columns `(w, 0, 0, 0)`, `(0, h, 0, 0)`, `(0, 0, r, −1)`, `(0, 0, r·near, 0)`.
            ///
            /// Valid for `0 < near < far`, `aspect > 0`, `0 < fov_y < π`. Like every
            /// projection here it never panics: other parameters give the formula's values,
            /// ±∞ or NaN (e.g. `near = far` divides by zero), not a checked error
            /// (DECISIONS #30). Prefer
            /// [`perspective_infinite_reverse_rh`](Self::perspective_infinite_reverse_rh).
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let p = M::perspective_rh(T::FRAC_PI_2, 2.0, 0.5, 10.0);", "assert_eq!(p.project_point3(V3::new(0.0, 0.0, -0.5)).z, 0.0);", "assert!((p.project_point3(V3::new(0.0, 0.0, -10.0)).z - 1.0).abs() < 1e-6);", "assert!(p.project_point3(V3::new(1.0, 0.5, -0.5)).abs_diff_eq(V3::new(1.0, 1.0, 0.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn perspective_rh(fov_y: $T, aspect: $T, near: $T, far: $T) -> Self {
                let (s, c) = scalar::sin_cos(0.5 * fov_y);
                let h = c / s;
                let w = h / aspect;
                let r = far / (near - far);
                Self {
                    x_axis: $V::new(w, 0.0, 0.0, 0.0),
                    y_axis: $V::new(0.0, h, 0.0, 0.0),
                    z_axis: $V::new(0.0, 0.0, r, -1.0),
                    w_axis: $V::new(0.0, 0.0, r * near, 0.0),
                }
            }

            /// The **reverse-Z infinite** perspective projection, the engine's recommended one
            /// (DECISIONS #8): right-handed, depth **1 at `near`**, falling toward 0 at
            /// infinity — the best depth precision on 0..1 depth. Use it with a
            /// `GreaterEqual` depth test and a depth clear of 0. With `h` and `w` as in
            /// [`perspective_rh`](Self::perspective_rh): columns `(w, 0, 0, 0)`,
            /// `(0, h, 0, 0)`, `(0, 0, 0, −1)`, `(0, 0, near, 0)`, so depth = `near / −z`.
            ///
            /// Valid for `near > 0`, `aspect > 0`, `0 < fov_y < π`; other parameters give the
            /// formula's values (DECISIONS #30). A frustum built from it has no far plane
            /// (DECISIONS #19, M3).
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let p = M::perspective_infinite_reverse_rh(T::FRAC_PI_2, 1.0, 0.1);", "assert_eq!(p.project_point3(V3::new(0.0, 0.0, -0.1)).z, 1.0);", "assert!((p.project_point3(V3::new(0.0, 0.0, -1000.0)).z - 1e-4).abs() < 1e-9);")]
            #[inline]
            #[must_use]
            pub fn perspective_infinite_reverse_rh(fov_y: $T, aspect: $T, near: $T) -> Self {
                let (s, c) = scalar::sin_cos(0.5 * fov_y);
                let h = c / s;
                let w = h / aspect;
                Self {
                    x_axis: $V::new(w, 0.0, 0.0, 0.0),
                    y_axis: $V::new(0.0, h, 0.0, 0.0),
                    z_axis: $V::new(0.0, 0.0, 0.0, -1.0),
                    w_axis: $V::new(0.0, 0.0, near, 0.0),
                }
            }

            /// The orthographic projection of the box `left..right` × `bottom..top` ×
            /// `−near..−far` (view space, the camera looks down −Z) to x, y in −1..1 and depth
            /// **0 at `near`, 1 at `far`**. With `rw = 1/(right − left)`,
            /// `rh = 1/(top − bottom)`, `r = 1/(near − far)`: columns `(2·rw, 0, 0, 0)`,
            /// `(0, 2·rh, 0, 0)`, `(0, 0, r, 0)`,
            /// `(−(left + right)·rw, −(top + bottom)·rh, r·near, 1)`.
            ///
            /// Valid for `left ≠ right`, `bottom ≠ top`, `near ≠ far`; other parameters give
            /// ±∞ or NaN (DECISIONS #30). `near` may be negative or 0.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let p = M::orthographic_rh(-2.0, 2.0, -1.0, 1.0, 0.0, 10.0);", "assert_eq!(p.transform_point3(V3::new(2.0, 1.0, 0.0)), V3::new(1.0, 1.0, 0.0));", "assert_eq!(p.transform_point3(V3::new(-2.0, -1.0, -10.0)), V3::new(-1.0, -1.0, 1.0));")]
            #[inline]
            #[must_use]
            pub fn orthographic_rh(left: $T, right: $T, bottom: $T, top: $T, near: $T, far: $T) -> Self {
                let rw = 1.0 / (right - left);
                let rh = 1.0 / (top - bottom);
                let r = 1.0 / (near - far);
                Self {
                    x_axis: $V::new(rw + rw, 0.0, 0.0, 0.0),
                    y_axis: $V::new(0.0, rh + rh, 0.0, 0.0),
                    z_axis: $V::new(0.0, 0.0, r, 0.0),
                    w_axis: $V::new(-(left + right) * rw, -(top + bottom) * rh, r * near, 1.0),
                }
            }

            /// The **view** matrix of a camera at `eye` looking along `dir` with `up` roughly
            /// up: world → view space, where the camera looks down −Z with +Y up. With
            #[doc = concat!("`f, s, u` the basis of [`", stringify!($M3), "::look_to_rh`] (rows `s`, `u`, `−f`), the last column")]
            /// is `(−eye·s, −eye·u, eye·f, 1)`. `dir` and `up` need not be unit.
            ///
            /// Total (DECISIONS #30): a `dir` without direction is taken as −Z, an `up`
            /// parallel to `dir` is replaced by a fixed perpendicular — an orbit camera passing
            /// a pole keeps a valid matrix; [`try_look_to_rh`](Self::try_look_to_rh) reports
            /// these cases instead.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let view = M::look_to_rh(V3::new(0.0, 0.0, 5.0), V3::FORWARD, V3::UP);", "assert_eq!(view.transform_point3(V3::ZERO), V3::new(0.0, 0.0, -5.0));")]
            #[inline]
            #[must_use]
            pub fn look_to_rh(eye: $V3, dir: $V3, up: $V3) -> Self {
                let (f, s, u) = $V3::look_basis(dir, up);
                Self::view_from_basis(eye, f, s, u)
            }

            /// [`look_to_rh`](Self::look_to_rh), or `None` if `dir` has no direction (zero,
            /// infinite, NaN) or is parallel to `up`.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert_eq!(M::try_look_to_rh(V3::ZERO, V3::Y, V3::Y), None);", "assert!(M::try_look_to_rh(V3::ZERO, V3::X, V3::Y).is_some());")]
            #[inline]
            #[must_use]
            pub fn try_look_to_rh(eye: $V3, dir: $V3, up: $V3) -> Option<Self> {
                let (f, s, u) = $V3::try_look_basis(dir, up)?;
                Some(Self::view_from_basis(eye, f, s, u))
            }

            /// [`look_to_rh`](Self::look_to_rh) with `dir = target − eye`: the camera at `eye`
            /// looks at `target`.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "let view = M::look_at_rh(V3::new(3.0, 0.0, 0.0), V3::ZERO, V3::UP);", "assert!(view.transform_point3(V3::ZERO).abs_diff_eq(V3::new(0.0, 0.0, -3.0), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn look_at_rh(eye: $V3, target: $V3, up: $V3) -> Self {
                Self::look_to_rh(eye, target - eye, up)
            }

            /// [`try_look_to_rh`](Self::try_look_to_rh) with `dir = target − eye`; `None` also
            /// when `target == eye`.
            ///
            #[doc = exm!([$M as M, $V3 as V3], $T, "assert_eq!(M::try_look_at_rh(V3::ONE, V3::ONE, V3::Y), None);")]
            #[inline]
            #[must_use]
            pub fn try_look_at_rh(eye: $V3, target: $V3, up: $V3) -> Option<Self> {
                Self::try_look_to_rh(eye, target - eye, up)
            }

            /// The view matrix of the basis `f, s, u` at `eye`.
            #[inline]
            fn view_from_basis(eye: $V3, f: $V3, s: $V3, u: $V3) -> Self {
                Self {
                    x_axis: $V::new(s.x, u.x, -f.x, 0.0),
                    y_axis: $V::new(s.y, u.y, -f.y, 0.0),
                    z_axis: $V::new(s.z, u.z, -f.z, 0.0),
                    w_axis: $V::new(-eye.dot(s), -eye.dot(u), eye.dot(f), 1.0),
                }
            }
        }
    };
}

/// The precision conversions of one matrix pair: exact widening, rounding narrowing
/// (DECISIONS #10).
macro_rules! mat_prec {
    ($M:ident, $DM:ident, $as_d:ident, $as_f:ident, $vd:ident, $vf:ident, [$($c:ident),+]) => {
        impl $M {
            #[doc = concat!("To [`", stringify!($DM), "`]: exact.")]
            ///
            #[doc = exm!([$M as M], f32, concat!("assert_eq!(M::IDENTITY.", stringify!($as_d), "(), pragma_math::", stringify!($DM), "::IDENTITY);"))]
            #[inline]
            #[must_use]
            pub fn $as_d(self) -> $DM {
                $DM { $($c: self.$c.$vd()),+ }
            }
        }

        impl $DM {
            #[doc = concat!("To [`", stringify!($M), "`]: each component rounded to the nearest `f32` (the explicit")]
            /// narrowing of DECISIONS #10).
            ///
            #[doc = exm!([$DM as M], f64, concat!("assert_eq!((M::IDENTITY * 0.1).", stringify!($as_f), "().x_axis.x, 0.1f32);"))]
            #[inline]
            #[must_use]
            pub fn $as_f(self) -> $M {
                $M { $($c: self.$c.$vf()),+ }
            }
        }

        impl From<$M> for $DM {
            #[inline]
            fn from(m: $M) -> Self {
                m.$as_d()
            }
        }
    };
}

/// A 2×2 matrix of `f32`, column-major: 16 bytes, aligned to 4; the same bytes as WGSL's
/// `mat2x2<f32>`. The linear part of [`Affine2`](crate::Affine2).
///
/// ```
/// use pragma_math::{Mat2, Vec2};
/// let r = Mat2::from_angle(core::f32::consts::FRAC_PI_2);
/// assert!((r * Vec2::X).abs_diff_eq(Vec2::Y, 1e-6));
/// assert_eq!(Mat2::from_scale(Vec2::new(2.0, 4.0)).try_inverse().map(|m| m * Vec2::ONE), Some(Vec2::new(0.5, 0.25)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat2 {
    /// The first column: the image of +X.
    pub x_axis: Vec2,
    /// The second column: the image of +Y.
    pub y_axis: Vec2,
}

/// A 3×3 matrix of `f32`, column-major: 36 bytes, aligned to 4 (DECISIONS #11, #23). In a GPU
/// buffer WGSL's `mat3x3<f32>` takes 48 bytes: use [`write_wgsl_bytes`](Self::write_wgsl_bytes)
/// (DECISIONS #25).
///
/// ```
/// use pragma_math::{Mat3, Quat, Vec3};
/// let m = Mat3::from_quat(Quat::from_rotation_z(core::f32::consts::FRAC_PI_2));
/// assert!((m * Vec3::X).abs_diff_eq(Vec3::Y, 1e-6));
/// assert!((m.transpose() * m).abs_diff_eq(Mat3::IDENTITY, 1e-6));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat3 {
    /// The first column: the image of +X.
    pub x_axis: Vec3,
    /// The second column: the image of +Y.
    pub y_axis: Vec3,
    /// The third column: the image of +Z.
    pub z_axis: Vec3,
}

/// A 4×4 matrix of `f32`, column-major: 64 bytes, aligned to 4; the same bytes as WGSL's
/// `mat4x4<f32>`. For projections, views and GPU upload (DECISIONS #16); transforms of objects
/// are `Affine3` / `Transform` (M3).
///
/// ```
/// use pragma_math::{Mat4, Vec3};
/// let view = Mat4::look_at_rh(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, Vec3::UP);
/// let proj = Mat4::perspective_infinite_reverse_rh(1.0, 16.0 / 9.0, 0.1);
/// let ndc = (proj * view).project_point3(Vec3::ZERO);
/// assert!(ndc.x.abs() < 1e-6 && ndc.y.abs() < 1e-6 && ndc.z > 0.0 && ndc.z < 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat4 {
    /// The first column: the image of +X.
    pub x_axis: Vec4,
    /// The second column: the image of +Y.
    pub y_axis: Vec4,
    /// The third column: the image of +Z.
    pub z_axis: Vec4,
    /// The fourth column: the translation of an affine matrix.
    pub w_axis: Vec4,
}

/// A 2×2 matrix of `f64`, column-major: 32 bytes, aligned to 8.
///
/// ```
/// use pragma_math::{DMat2, DVec2};
/// assert_eq!(DMat2::from_scale(DVec2::new(2.0, 3.0)).determinant(), 6.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DMat2 {
    /// The first column: the image of +X.
    pub x_axis: DVec2,
    /// The second column: the image of +Y.
    pub y_axis: DVec2,
}

/// A 3×3 matrix of `f64`, column-major: 72 bytes, aligned to 8. For physics (inertia, rotations
/// in `f64`) and tools.
///
/// ```
/// use pragma_math::{DMat3, DVec3};
/// let m = DMat3::from_rotation_y(0.5);
/// assert!((m * m.try_inverse().unwrap()).abs_diff_eq(DMat3::IDENTITY, 1e-15));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DMat3 {
    /// The first column: the image of +X.
    pub x_axis: DVec3,
    /// The second column: the image of +Y.
    pub y_axis: DVec3,
    /// The third column: the image of +Z.
    pub z_axis: DVec3,
}

/// A 4×4 matrix of `f64`, column-major: 128 bytes, aligned to 8. For editors and tools that
/// build cameras in `f64` before narrowing to [`Mat4`] for upload.
///
/// ```
/// use pragma_math::{DMat4, DVec3};
/// let view = DMat4::look_at_rh(DVec3::new(1e6, 0.0, 0.0), DVec3::ZERO, DVec3::Y);
/// assert!(view.transform_point3(DVec3::ZERO).abs_diff_eq(DVec3::new(0.0, 0.0, -1e6), 1e-6));
/// let upload = view.as_mat4();
/// assert_eq!(upload.w_axis.w, 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DMat4 {
    /// The first column: the image of +X.
    pub x_axis: DVec4,
    /// The second column: the image of +Y.
    pub y_axis: DVec4,
    /// The third column: the image of +Z.
    pub z_axis: DVec4,
    /// The fourth column: the translation of an affine matrix.
    pub w_axis: DVec4,
}

mat2!(Mat2, f32, Vec2);
mat2!(DMat2, f64, DVec2);
mat3!(Mat3, f32, Vec3, Vec2, Quat, Mat2, Mat4);
mat3!(DMat3, f64, DVec3, DVec2, DQuat, DMat2, DMat4);
mat4!(Mat4, f32, Vec4, Vec3, Quat, Mat3);
mat4!(DMat4, f64, DVec4, DVec3, DQuat, DMat3);

mat_prec!(
    Mat2,
    DMat2,
    as_dmat2,
    as_mat2,
    as_dvec2,
    as_vec2,
    [x_axis, y_axis]
);
mat_prec!(
    Mat3,
    DMat3,
    as_dmat3,
    as_mat3,
    as_dvec3,
    as_vec3,
    [x_axis, y_axis, z_axis]
);
mat_prec!(
    Mat4,
    DMat4,
    as_dmat4,
    as_mat4,
    as_dvec4,
    as_vec4,
    [x_axis, y_axis, z_axis, w_axis]
);

impl Mat3 {
    /// The size of WGSL's `mat3x3<f32>` in a uniform or storage buffer: 48 bytes (three
    /// columns of 16; DECISIONS #25).
    ///
    /// ```
    /// use pragma_math::Mat3;
    /// assert_eq!(Mat3::WGSL_BYTE_LEN, Mat3::BYTE_LEN + 12);
    /// ```
    pub const WGSL_BYTE_LEN: usize = 48;

    /// Writes WGSL's `mat3x3<f32>` layout to the first 48 bytes of `out`: each column as
    /// [`Vec3::write_wgsl_bytes`] (12 data bytes, 4 zero bytes of padding) (DECISIONS #25).
    /// Returns `None`, writing nothing, if `out` is shorter.
    ///
    /// ```
    /// use pragma_math::{Mat3, Vec3};
    /// let mut buf = [0xffu8; 48];
    /// assert_eq!(Mat3::IDENTITY.write_wgsl_bytes(&mut buf), Some(()));
    /// assert_eq!(Vec3::from_le_bytes(&buf[16..]), Some(Vec3::Y));
    /// assert_eq!(buf[44..], [0, 0, 0, 0]);
    /// assert_eq!(Mat3::IDENTITY.write_wgsl_bytes(&mut buf[..47]), None);
    /// ```
    #[inline]
    pub fn write_wgsl_bytes(self, out: &mut [u8]) -> Option<()> {
        let out = out.get_mut(..Self::WGSL_BYTE_LEN)?;
        let (a, rest) = out.split_at_mut_checked(Vec3::WGSL_BYTE_LEN)?;
        let (b, c) = rest.split_at_mut_checked(Vec3::WGSL_BYTE_LEN)?;
        self.x_axis.write_wgsl_bytes(a)?;
        self.y_axis.write_wgsl_bytes(b)?;
        self.z_axis.write_wgsl_bytes(c)
    }
}
