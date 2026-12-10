//! Quaternions: `Quat` (`f32`) and `DQuat` (`f64`) (DECISIONS #8, #10, #25, #30).
//!
//! `(x, y, z, w)` with the vector part first, Hamilton product, `q * v` rotates `v`, `a * b`
//! applies `b` first. Positive angles rotate counter-clockwise looking from the positive end of
//! the axis toward the origin (right-hand rule). Unit length is the caller's invariant: the
//! rotation functions assume it and say so; [`Quat::try_normalize`] and
//! [`Quat::is_normalized`] exist to restore and check it.
//!
//! Every multi-term expression is evaluated in the order written in its documentation
//! (DECISIONS #9); transcendental functions come from [`scalar`](crate::scalar).

use crate::scalar;
use crate::{DMat3, DMat4, DVec3, DVec4, Mat3, Mat4, Vec3, Vec4};

/// The `|sin(pitch)|` above which [`Quat::to_euler`] treats the rotation as a pole (gimbal
/// lock) and returns roll = 0: `1 − 8ε` of the type (DECISIONS #30).
macro_rules! pole {
    (f32) => {
        1.0 - 8.0 * f32::EPSILON
    };
    (f64) => {
        1.0 - 8.0 * f64::EPSILON
    };
}

/// Items of `Vec3`/`DVec3` used by the rotation code.
macro_rules! orthonormal {
    ($V3:ident, $T:ident) => {
        impl $V3 {
            /// A unit vector orthogonal to the unit vector `self`, branch-free (Duff et al.,
            /// "Building an Orthonormal Basis, Revisited", 2017): with `s = copysign(1, z)`,
            /// `a = −1 / (s + z)`, the result is `(x·y·a, s + y·y·a, −y)`.
            #[inline]
            pub(crate) fn any_orthonormal(self) -> Self {
                let s = scalar::copysign(1.0, self.z);
                let a = -1.0 / (s + self.z);
                Self::new(self.x * self.y * a, s + self.y * self.y * a, -self.y)
            }

            /// The side vector of a camera basis: `f × up` with its (rounding) component
            /// along `f` removed (`s − f·(f·s)`), normalized; `None` if `|f × up| ≤ ε·|up|`
            /// (`up` parallel to the unit `f` within rounding, zero or not finite), where the
            /// cross product is rounding noise without a direction (DECISIONS #30).
            #[inline]
            fn try_side(f: Self, up: Self) -> Option<Self> {
                let c = f.cross(up);
                if c.length() > $T::EPSILON * up.length() {
                    (c - f * f.dot(c)).try_normalize()
                } else {
                    None
                }
            }

            /// The orthonormal camera basis `(f, s, u)` of a view direction and an up vector:
            /// `f = dir / |dir|`, `s` from [`try_side`](Self::try_side), `u = s × f`; `None`
            /// if `dir` has no direction or is parallel to `up`.
            #[inline]
            pub(crate) fn try_look_basis(dir: Self, up: Self) -> Option<(Self, Self, Self)> {
                let f = dir.try_normalize()?;
                let s = Self::try_side(f, up)?;
                Some((f, s, s.cross(f)))
            }

            /// [`try_look_basis`](Self::try_look_basis) with the fallbacks of DECISIONS #30:
            /// a `dir` without direction is [`FORWARD`](Self::FORWARD); an `up` parallel to it
            /// (or without direction) is replaced by `f.any_orthonormal()`, so
            /// `s = f × f.any_orthonormal()`.
            #[inline]
            pub(crate) fn look_basis(dir: Self, up: Self) -> (Self, Self, Self) {
                let f = dir.normalize_or(Self::FORWARD);
                let s = match Self::try_side(f, up) {
                    Some(s) => s,
                    None => f.cross(f.any_orthonormal()),
                };
                (f, s, s.cross(f))
            }
        }
    };
}
orthonormal!(Vec3, f32);
orthonormal!(DVec3, f64);

macro_rules! quat {
    ($Q:ident, $T:ident, $V3:ident, $V4:ident, $M3:ident, $M4:ident) => {
        impl $Q {
            /// The identity rotation, `(0, 0, 0, 1)`.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "assert_eq!(Q::IDENTITY * V3::X, V3::X);")]
            pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

            /// All components NaN.
            ///
            #[doc = exm!([$Q as Q], $T, "assert!(Q::NAN.is_nan());")]
            pub const NAN: Self = Self { x: $T::NAN, y: $T::NAN, z: $T::NAN, w: $T::NAN };

            /// A half turn about +Y, `(0, 1, 0, 0)`: turns a model authored facing +Z (glTF) to
            /// the engine's forward, −Z, and back (DECISIONS #25). `pragma_math` changes no data
            /// by itself; the importer or the gameplay code applies it.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "assert!((Q::FACING_FLIP * V3::Z).abs_diff_eq(V3::FORWARD, 1e-6));")]
            pub const FACING_FLIP: Self = Self { x: 0.0, y: 1.0, z: 0.0, w: 0.0 };

            /// A quaternion from its components, taken as given (not normalized).
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::from_xyzw(0.0, 0.0, 0.0, 1.0), Q::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_xyzw(x: $T, y: $T, z: $T, w: $T) -> Self {
                Self { x, y, z, w }
            }

            /// `[x, y, z, w]`.
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::IDENTITY.to_array(), [0.0, 0.0, 0.0, 1.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; 4] {
                [self.x, self.y, self.z, self.w]
            }

            /// The inverse of [`to_array`](Self::to_array).
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::from_array([0.0, 0.0, 0.0, 1.0]), Q::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; 4]) -> Self {
                let [x, y, z, w] = a;
                Self { x, y, z, w }
            }

            #[doc = concat!("The components as a [`", stringify!($V4), "`] `(x, y, z, w)`.")]
            ///
            #[doc = exm!([$Q as Q, $V4 as V4], $T, "assert_eq!(Q::IDENTITY.to_vec4(), V4::W);")]
            #[inline]
            #[must_use]
            pub const fn to_vec4(self) -> $V4 {
                $V4 { x: self.x, y: self.y, z: self.z, w: self.w }
            }

            #[doc = concat!("A quaternion from a [`", stringify!($V4), "`] `(x, y, z, w)`, taken as given.")]
            ///
            #[doc = exm!([$Q as Q, $V4 as V4], $T, "assert_eq!(Q::from_vec4(V4::W), Q::IDENTITY);")]
            #[inline]
            #[must_use]
            pub const fn from_vec4(v: $V4) -> Self {
                Self { x: v.x, y: v.y, z: v.z, w: v.w }
            }

            /// The vector part `(x, y, z)`.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "assert_eq!(Q::FACING_FLIP.xyz(), V3::Y);")]
            #[inline]
            #[must_use]
            pub const fn xyz(self) -> $V3 {
                $V3 { x: self.x, y: self.y, z: self.z }
            }

            /// The rotation by `angle` radians about the **unit** `axis`:
            /// `(axis · sin(angle/2), cos(angle/2))`. A non-unit axis gives a non-unit
            /// quaternion.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let q = Q::from_axis_angle(V3::Z, T::FRAC_PI_2);", "assert!((q * V3::X).abs_diff_eq(V3::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_axis_angle(axis: $V3, angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle * 0.5);
                Self { x: axis.x * s, y: axis.y * s, z: axis.z * s, w: c }
            }

            /// The rotation by `angle` radians about +X (`Y` toward `Z`).
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let q = Q::from_rotation_x(T::FRAC_PI_2);", "assert!((q * V3::Y).abs_diff_eq(V3::Z, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_x(angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle * 0.5);
                Self { x: s, y: 0.0, z: 0.0, w: c }
            }

            /// The rotation by `angle` radians about +Y (`Z` toward `X`): yaw.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let q = Q::from_rotation_y(T::FRAC_PI_2);", "assert!((q * V3::Z).abs_diff_eq(V3::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_y(angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle * 0.5);
                Self { x: 0.0, y: s, z: 0.0, w: c }
            }

            /// The rotation by `angle` radians about +Z (`X` toward `Y`).
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let q = Q::from_rotation_z(T::FRAC_PI_2);", "assert!((q * V3::X).abs_diff_eq(V3::Y, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_z(angle: $T) -> Self {
                let (s, c) = scalar::sin_cos(angle * 0.5);
                Self { x: 0.0, y: 0.0, z: s, w: c }
            }

            /// The rotation of Euler angles in the engine's one order, **YXZ intrinsic**: yaw
            /// about +Y, then pitch about the rotated X, then roll about the twice-rotated Z,
            /// `q = q_y(yaw) * q_x(pitch) * q_z(roll)`, multiplied left to right
            /// (DECISIONS #8, #25).
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "// Yaw a quarter turn left: forward (−Z) turns to −X.", "let q = Q::from_euler(T::FRAC_PI_2, 0.0, 0.0);", "assert!((q * V3::FORWARD).abs_diff_eq(V3::NEG_X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_euler(yaw: $T, pitch: $T, roll: $T) -> Self {
                Self::from_rotation_y(yaw) * Self::from_rotation_x(pitch) * Self::from_rotation_z(roll)
            }

            /// The YXZ Euler angles `(yaw, pitch, roll)` of a **unit** quaternion, the inverse
            /// of [`from_euler`](Self::from_euler) (DECISIONS #25, #30). Pitch is in
            /// −π/2..=π/2, yaw and roll in −π..=π. With `sp = 2(w·x − y·z)` (= sin pitch,
            /// clamped to −1..=1): pitch = `asin(sp)`; away from the poles yaw =
            /// `atan2(2(x·z + w·y), 1 − 2(x² + y²))` and roll = `atan2(2(x·y + w·z),
            /// 1 − 2(x² + z²))`. At a pole (`|sp| ≥ 1 − 8ε`) yaw and roll turn about the same
            /// axis, so roll = 0 and yaw = `atan2(2(w·y − x·z), 1 − 2(y² + z²))`.
            ///
            #[doc = exm!([$Q as Q], $T, "let (yaw, pitch, roll) = Q::from_euler(0.5, -0.25, 1.0).to_euler();", "assert!((yaw - 0.5).abs() < 1e-5 && (pitch + 0.25).abs() < 1e-5 && (roll - 1.0).abs() < 1e-5);", "// Looking straight up: roll is folded into yaw.", "let (yaw, pitch, roll) = Q::from_euler(0.5, T::FRAC_PI_2, 0.25).to_euler();", "assert!((yaw - 0.25).abs() < 1e-3 && (pitch - T::FRAC_PI_2).abs() < 1e-3 && roll == 0.0);")]
            #[inline]
            #[must_use]
            pub fn to_euler(self) -> ($T, $T, $T) {
                let Self { x, y, z, w } = self;
                let sp = scalar::clamp(2.0 * (w * x - y * z), -1.0, 1.0);
                let pitch = scalar::asin(sp);
                if scalar::abs(sp) >= pole!($T) {
                    let yaw = scalar::atan2(2.0 * (w * y - x * z), 1.0 - 2.0 * (y * y + z * z));
                    (yaw, pitch, 0.0)
                } else {
                    let yaw = scalar::atan2(2.0 * (x * z + w * y), 1.0 - 2.0 * (x * x + y * y));
                    let roll = scalar::atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z));
                    (yaw, pitch, roll)
                }
            }

            /// The shortest rotation that turns the **unit** vector `from` to the **unit**
            /// vector `to`, by the half vector: with `h = from + to`, if `|h|² ≤ ε` the inputs
            /// are antiparallel within `√ε` radians, every perpendicular axis is shortest, and
            /// the result is a half turn about one fixed axis orthogonal to `from`; otherwise
            /// `h` is normalized and the result is `(from × h, from·h)`, normalized. The error
            /// stays below about `√ε` radians next to the antiparallel case, and parallel
            /// inputs give the identity up to rounding.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let q = Q::from_rotation_arc(V3::X, V3::Y);", "assert!((q * V3::X).abs_diff_eq(V3::Y, 1e-6));", "let flip = Q::from_rotation_arc(V3::X, V3::NEG_X);", "assert!((flip * V3::X).abs_diff_eq(V3::NEG_X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_rotation_arc(from: $V3, to: $V3) -> Self {
                let h = from + to;
                let hl2 = h.length_squared();
                if hl2 <= $T::EPSILON {
                    let axis = from.any_orthonormal();
                    return Self { x: axis.x, y: axis.y, z: axis.z, w: 0.0 };
                }
                let h = h / scalar::sqrt(hl2);
                let c = from.cross(h);
                Self { x: c.x, y: c.y, z: c.z, w: from.dot(h) }.normalize_or(Self::IDENTITY)
            }

            /// The rotation of a 3×3 **rotation** matrix (orthonormal columns, determinant +1),
            /// by Shepperd's method: the largest of `4w², 4x², 4y², 4z²` is computed from the
            /// diagonal and the others from off-diagonal sums, so no square root of a small
            /// number is taken. A matrix with scale or shear gives a meaningless result.
            ///
            #[doc = exm!([$Q as Q, $M3 as M3], $T, "let q = Q::from_rotation_y(1.0);", "assert!(Q::from_mat3(M3::from_quat(q)).abs_diff_eq(q, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_mat3(m: $M3) -> Self {
                // m_rc: row r, column c.
                let (m00, m10, m20) = (m.x_axis.x, m.x_axis.y, m.x_axis.z);
                let (m01, m11, m21) = (m.y_axis.x, m.y_axis.y, m.y_axis.z);
                let (m02, m12, m22) = (m.z_axis.x, m.z_axis.y, m.z_axis.z);
                if m22 <= 0.0 {
                    let d = m11 - m00;
                    let omz = 1.0 - m22;
                    if d <= 0.0 {
                        let f = omz - d; // 4x²
                        let k = 0.5 / scalar::sqrt(f);
                        Self { x: f * k, y: (m10 + m01) * k, z: (m02 + m20) * k, w: (m21 - m12) * k }
                    } else {
                        let f = omz + d; // 4y²
                        let k = 0.5 / scalar::sqrt(f);
                        Self { x: (m10 + m01) * k, y: f * k, z: (m21 + m12) * k, w: (m02 - m20) * k }
                    }
                } else {
                    let s = m00 + m11;
                    let opz = 1.0 + m22;
                    if s <= 0.0 {
                        let f = opz - s; // 4z²
                        let k = 0.5 / scalar::sqrt(f);
                        Self { x: (m02 + m20) * k, y: (m21 + m12) * k, z: f * k, w: (m10 - m01) * k }
                    } else {
                        let f = opz + s; // 4w²
                        let k = 0.5 / scalar::sqrt(f);
                        Self { x: (m21 - m12) * k, y: (m02 - m20) * k, z: (m10 - m01) * k, w: f * k }
                    }
                }
            }

            /// The rotation of the upper-left 3×3 part of a 4×4 matrix, as
            /// [`from_mat3`](Self::from_mat3): the part must be a rotation.
            ///
            #[doc = exm!([$Q as Q, $M4 as M4], $T, "let q = Q::from_rotation_x(0.5);", "assert!(Q::from_mat4(M4::from_quat(q)).abs_diff_eq(q, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn from_mat4(m: $M4) -> Self {
                Self::from_mat3($M3::from_mat4(m))
            }

            /// The **view** rotation of a camera at the origin looking along `dir` with `up`
            /// roughly up: it maps world directions to view space, where the camera looks down
            /// −Z with +Y up — the rotation part of
            #[doc = concat!("[`", stringify!($M4), "::look_to_rh`]. The camera's own orientation (the")]
            /// rotation of its transform) is its [`conjugate`](Self::conjugate). `dir` and `up`
            /// need not be unit. Total (DECISIONS #30): a `dir` without direction is taken as
            /// −Z, an `up` parallel to `dir` is replaced by a fixed perpendicular;
            /// [`try_look_to_rh`](Self::try_look_to_rh) reports these cases instead.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let view = Q::look_to_rh(V3::X, V3::Y);", "assert!((view * V3::X).abs_diff_eq(V3::FORWARD, 1e-6));", "assert!((view.conjugate() * V3::FORWARD).abs_diff_eq(V3::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn look_to_rh(dir: $V3, up: $V3) -> Self {
                Self::from_mat3($M3::look_to_rh(dir, up))
            }

            /// [`look_to_rh`](Self::look_to_rh), or `None` if `dir` has no direction (zero,
            /// infinite, NaN) or is parallel to `up`.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "assert!(Q::try_look_to_rh(V3::X, V3::Y).is_some());", "assert_eq!(Q::try_look_to_rh(V3::Y, V3::Y), None);")]
            #[inline]
            #[must_use]
            pub fn try_look_to_rh(dir: $V3, up: $V3) -> Option<Self> {
                Some(Self::from_mat3($M3::try_look_to_rh(dir, up)?))
            }

            /// [`look_to_rh`](Self::look_to_rh) with `dir = target − eye`.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let view = Q::look_at_rh(V3::ONE, V3::ONE + V3::X, V3::Y);", "assert!(view.abs_diff_eq(Q::look_to_rh(V3::X, V3::Y), 1e-6));")]
            #[inline]
            #[must_use]
            pub fn look_at_rh(eye: $V3, target: $V3, up: $V3) -> Self {
                Self::look_to_rh(target - eye, up)
            }

            /// [`try_look_to_rh`](Self::try_look_to_rh) with `dir = target − eye`.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "assert_eq!(Q::try_look_at_rh(V3::ONE, V3::ONE, V3::Y), None);")]
            #[inline]
            #[must_use]
            pub fn try_look_at_rh(eye: $V3, target: $V3, up: $V3) -> Option<Self> {
                Self::try_look_to_rh(target - eye, up)
            }

            /// `(−x, −y, −z, w)`: the inverse rotation of a unit quaternion.
            ///
            #[doc = exm!([$Q as Q], $T, "let q = Q::from_rotation_z(1.0);", "assert!((q * q.conjugate()).abs_diff_eq(Q::IDENTITY, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn conjugate(self) -> Self {
                Self { x: -self.x, y: -self.y, z: -self.z, w: self.w }
            }

            /// The inverse rotation, for a **unit** quaternion: the
            /// [`conjugate`](Self::conjugate) (glam's meaning). Total; a non-unit quaternion's
            /// true inverse is `conjugate / length²`.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let q = Q::from_euler(0.3, 0.2, 0.1);", "assert!((q.inverse() * (q * V3::X)).abs_diff_eq(V3::X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn inverse(self) -> Self {
                self.conjugate()
            }

            /// The 4D dot product, `((x·x′ + y·y′) + z·z′) + w·w′`; for unit quaternions the
            /// cosine of half the angle between them (up to sign).
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::IDENTITY.dot(Q::IDENTITY), 1.0);")]
            #[inline]
            #[must_use]
            pub fn dot(self, rhs: Self) -> $T {
                self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
            }

            /// `self.dot(self)`.
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::from_xyzw(1.0, 1.0, 1.0, 1.0).length_squared(), 4.0);")]
            #[inline]
            #[must_use]
            pub fn length_squared(self) -> $T {
                self.dot(self)
            }

            /// `sqrt(length_squared)`.
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::from_xyzw(1.0, 1.0, 1.0, 1.0).length(), 2.0);")]
            #[inline]
            #[must_use]
            pub fn length(self) -> $T {
                scalar::sqrt(self.length_squared())
            }

            /// Each component divided by the length, or `None` if the length is 0, infinite or
            /// NaN (DECISIONS #13).
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::from_xyzw(0.0, 0.0, 0.0, 2.0).try_normalize(), Some(Q::IDENTITY));", "assert_eq!(Q::from_xyzw(0.0, 0.0, 0.0, 0.0).try_normalize(), None);")]
            #[inline]
            #[must_use]
            pub fn try_normalize(self) -> Option<Self> {
                let len = self.length();
                if len > 0.0 && len < $T::INFINITY {
                    Some(Self { x: self.x / len, y: self.y / len, z: self.z / len, w: self.w / len })
                } else {
                    None
                }
            }

            /// [`try_normalize`](Self::try_normalize), or `fallback` where it gives `None`.
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::NAN.normalize_or(Q::IDENTITY), Q::IDENTITY);")]
            #[inline]
            #[must_use]
            pub fn normalize_or(self, fallback: Self) -> Self {
                match self.try_normalize() {
                    Some(q) => q,
                    None => fallback,
                }
            }

            /// `true` if the length is 1 within `|length² − 1| ≤ 2·10⁻⁴` (glam's tolerance, as
            /// for vectors).
            ///
            #[doc = exm!([$Q as Q], $T, "assert!(Q::IDENTITY.is_normalized());", "assert!(!Q::from_xyzw(0.0, 0.0, 0.0, 2.0).is_normalized());")]
            #[inline]
            #[must_use]
            pub fn is_normalized(self) -> bool {
                scalar::abs(self.length_squared() - 1.0) <= 2e-4
            }

            /// `true` if every component is finite.
            ///
            #[doc = exm!([$Q as Q], $T, "assert!(Q::IDENTITY.is_finite());", "assert!(!Q::NAN.is_finite());")]
            #[inline]
            #[must_use]
            pub fn is_finite(self) -> bool {
                self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
            }

            /// `true` if any component is NaN.
            ///
            #[doc = exm!([$Q as Q], $T, "assert!(Q::NAN.is_nan());", "assert!(!Q::IDENTITY.is_nan());")]
            #[inline]
            #[must_use]
            pub fn is_nan(self) -> bool {
                self.x.is_nan() || self.y.is_nan() || self.z.is_nan() || self.w.is_nan()
            }

            /// `true` if every component differs from `rhs`'s by at most `max_abs_diff`. `q` and
            /// `−q` are the same rotation but are not equal here.
            ///
            #[doc = exm!([$Q as Q], $T, "assert!(Q::IDENTITY.abs_diff_eq(Q::from_rotation_x(1e-7), 1e-6));", "assert!(!Q::IDENTITY.abs_diff_eq(-Q::IDENTITY, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: $T) -> bool {
                self.to_vec4().abs_diff_eq(rhs.to_vec4(), max_abs_diff)
            }

            /// `v` rotated by `self` (the operator `q * v`), for a **unit** quaternion. With
            /// `u = xyz` and `t = 2·(u × v)`: `v + w·t + u × t`, evaluated in that order (two
            /// cross products; a non-unit quaternion also scales).
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let q = Q::from_rotation_y(T::PI);", "assert!(q.mul_vec3(V3::X).abs_diff_eq(V3::NEG_X, 1e-6));")]
            #[inline]
            #[must_use]
            pub fn mul_vec3(self, v: $V3) -> $V3 {
                let u = self.xyz();
                let t = u.cross(v) * 2.0;
                v + t * self.w + u.cross(t)
            }

            /// The Hamilton product `self * rhs` (applies `rhs` first), each component summed
            /// left to right as written:
            /// `x = w·x′ + x·w′ + y·z′ − z·y′`, `y = w·y′ − x·z′ + y·w′ + z·x′`,
            /// `z = w·z′ + x·y′ − y·x′ + z·w′`, `w = w·w′ − x·x′ − y·y′ − z·z′`.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let a = Q::from_rotation_x(0.5);", "let b = Q::from_rotation_y(0.25);", "let v = V3::new(1.0, 2.0, 3.0);", "assert!((a.mul_quat(b) * v).abs_diff_eq(a * (b * v), 1e-5));")]
            #[inline]
            #[must_use]
            pub fn mul_quat(self, rhs: Self) -> Self {
                let (a, b) = (self, rhs);
                Self {
                    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
                }
            }

            /// Normalized linear interpolation along the **shorter** path: `end` is negated
            /// when `self·end < 0`, the components are interpolated with the exact-ended scalar
            /// [`lerp`](crate::scalar::lerp), and the result is divided by its length. For unit
            /// inputs the length is at least `√2/2`; inputs of length 0 give NaN. `t` is not
            /// clamped. Faster than [`slerp`](Self::slerp), not constant-speed.
            ///
            #[doc = exm!([$Q as Q], $T, "let a = Q::IDENTITY;", "let b = Q::from_rotation_z(1.0);", "assert!(a.nlerp(b, 0.5).abs_diff_eq(Q::from_rotation_z(0.5), 1e-6));", "assert_eq!(a.nlerp(b, 0.0), a);")]
            #[inline]
            #[must_use]
            pub fn nlerp(self, end: Self, t: $T) -> Self {
                let end = if self.dot(end) < 0.0 { -end } else { end };
                let q = Self::from_vec4(self.to_vec4().lerp(end.to_vec4(), t));
                let len = q.length();
                Self { x: q.x / len, y: q.y / len, z: q.z / len, w: q.w / len }
            }

            /// Spherical linear interpolation along the **shorter** path, constant angular
            /// speed, for unit inputs. With `d = self·end` (`end` negated if `d < 0`, then
            /// `d = −d`): if `d > 0.9995` the rotations are too close for `acos`, and the result
            /// is [`nlerp`](Self::nlerp); otherwise, with `θ = acos(d)`,
            /// `(self·sin((1 − t)θ) + end·sin(tθ)) / sin θ`. Exact at `t = 0` (`self`) and
            /// `t = 1` (`end`, or `−end` when it was negated: the same rotation) in the `acos`
            /// branch; in the `nlerp` branch the ends are reproduced up to the rounding of the
            /// final normalization. `t` is not clamped.
            ///
            #[doc = exm!([$Q as Q], $T, "let a = Q::from_rotation_y(0.25);", "let b = Q::from_rotation_y(2.25);", "assert!(a.slerp(b, 0.5).abs_diff_eq(Q::from_rotation_y(1.25), 1e-6));", "assert_eq!(a.slerp(b, 0.0), a);")]
            #[inline]
            #[must_use]
            pub fn slerp(self, end: Self, t: $T) -> Self {
                let mut d = self.dot(end);
                let mut end = end;
                if d < 0.0 {
                    end = -end;
                    d = -d;
                }
                if d > 0.9995 {
                    return self.nlerp(end, t);
                }
                let theta = scalar::acos(d);
                let s = scalar::sin(theta);
                let a = scalar::sin((1.0 - t) * theta) / s;
                let b = scalar::sin(t * theta) / s;
                Self {
                    x: self.x * a + end.x * b,
                    y: self.y * a + end.y * b,
                    z: self.z * a + end.z * b,
                    w: self.w * a + end.w * b,
                }
            }

            /// The angle in radians (0..=π) of the rotation that turns `self` into `rhs`, for
            /// unit inputs: `2·acos(min(|self·rhs|, 1))`.
            ///
            #[doc = exm!([$Q as Q], $T, "let a = Q::from_rotation_x(0.25);", "let b = Q::from_rotation_x(1.25);", "assert!((a.angle_between(b) - 1.0).abs() < 1e-3);")]
            #[inline]
            #[must_use]
            pub fn angle_between(self, rhs: Self) -> $T {
                2.0 * scalar::acos(scalar::min(scalar::abs(self.dot(rhs)), 1.0))
            }

            /// The unit axis and the angle (0..=2π, radians) of a **unit** quaternion:
            /// `angle = 2·atan2(|xyz|, w)`, `axis = xyz / |xyz|`, or `(X, 0)` when the vector
            /// part has no direction (the identity). A quaternion with `w < 0` gives an angle
            /// above π about the same axis.
            ///
            #[doc = exm!([$Q as Q, $V3 as V3], $T, "let (axis, angle) = Q::from_axis_angle(V3::Y, 0.5).to_axis_angle();", "assert!(axis.abs_diff_eq(V3::Y, 1e-6) && (angle - 0.5).abs() < 1e-6);", "assert_eq!(Q::IDENTITY.to_axis_angle(), (V3::X, 0.0));")]
            #[inline]
            #[must_use]
            pub fn to_axis_angle(self) -> ($V3, $T) {
                let v = self.xyz();
                let len = v.length();
                match v.try_normalize() {
                    Some(axis) => (axis, 2.0 * scalar::atan2(len, self.w)),
                    None => ($V3::X, 0.0),
                }
            }

            /// The size of the byte encoding: four scalars.
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::BYTE_LEN, 4 * size_of::<T>());")]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes `[x, y, z, w]` little-endian to the first [`BYTE_LEN`](Self::BYTE_LEN)
            /// bytes of `out` (DECISIONS #18); `None`, writing nothing, if `out` is shorter.
            /// The same bytes as WGSL's `vec4`.
            ///
            #[doc = exm!([$Q as Q], $T, "let mut buf = [0u8; 64];", "assert_eq!(Q::IDENTITY.write_le_bytes(&mut buf), Some(()));", "assert_eq!(Q::from_le_bytes(&buf), Some(Q::IDENTITY));", "assert_eq!(Q::IDENTITY.write_le_bytes(&mut buf[..3]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                self.to_vec4().write_le_bytes(out)
            }

            /// Reads a quaternion written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = exm!([$Q as Q], $T, "assert_eq!(Q::from_le_bytes(&[0u8; 3]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                $V4::from_le_bytes(bytes).map(Self::from_vec4)
            }
        }

        impl Default for $Q {
            /// [`IDENTITY`](Self::IDENTITY).
            #[inline]
            fn default() -> Self {
                Self::IDENTITY
            }
        }

        impl core::ops::Mul for $Q {
            type Output = Self;
            /// [`mul_quat`](Self::mul_quat).
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                self.mul_quat(rhs)
            }
        }

        impl core::ops::MulAssign for $Q {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = self.mul_quat(rhs);
            }
        }

        impl core::ops::Mul<$V3> for $Q {
            type Output = $V3;
            /// [`mul_vec3`](Self::mul_vec3).
            #[inline]
            fn mul(self, rhs: $V3) -> $V3 {
                self.mul_vec3(rhs)
            }
        }

        impl core::ops::Neg for $Q {
            type Output = Self;
            /// Every component negated: the same rotation.
            #[inline]
            fn neg(self) -> Self {
                Self { x: -self.x, y: -self.y, z: -self.z, w: -self.w }
            }
        }

        impl From<$Q> for [$T; 4] {
            #[inline]
            fn from(q: $Q) -> Self {
                q.to_array()
            }
        }

        // Four scalars, no padding, the scalar's alignment (DECISIONS #23).
        const _: () = assert!(core::mem::size_of::<$Q>() == 4 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::align_of::<$Q>() == core::mem::align_of::<$T>());
    };
}

/// A rotation quaternion of `f32`: `(x, y, z, w)`, 16 bytes, aligned to 4 (DECISIONS #8, #23).
///
/// Hamilton product, `q * v` rotates `v`, `a * b` applies `b` first; the rotation functions
/// assume unit length. [`Default`] is [`IDENTITY`](Self::IDENTITY).
///
/// ```
/// use pragma_math::{Quat, Vec3};
/// let yaw = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2);
/// assert!((yaw * Vec3::FORWARD).abs_diff_eq(Vec3::NEG_X, 1e-6));
/// let q = Quat::from_euler(0.5, 0.25, 0.0);
/// assert!((q * q.inverse()).abs_diff_eq(Quat::IDENTITY, 1e-6));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Quat {
    /// The `x` component of the vector part.
    pub x: f32,
    /// The `y` component of the vector part.
    pub y: f32,
    /// The `z` component of the vector part.
    pub z: f32,
    /// The scalar part.
    pub w: f32,
}

/// A rotation quaternion of `f64`: 32 bytes, aligned to 8. For physics, tools and large worlds.
///
/// ```
/// use pragma_math::{DQuat, DVec3};
/// let q = DQuat::from_axis_angle(DVec3::Z, core::f64::consts::FRAC_PI_2);
/// assert!((q * DVec3::X).abs_diff_eq(DVec3::Y, 1e-15));
/// assert_eq!(q.as_quat().as_dquat().w, f64::from(q.w as f32));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DQuat {
    /// The `x` component of the vector part.
    pub x: f64,
    /// The `y` component of the vector part.
    pub y: f64,
    /// The `z` component of the vector part.
    pub z: f64,
    /// The scalar part.
    pub w: f64,
}

quat!(Quat, f32, Vec3, Vec4, Mat3, Mat4);
quat!(DQuat, f64, DVec3, DVec4, DMat3, DMat4);

impl Quat {
    /// To [`DQuat`]: exact.
    ///
    /// ```
    /// use pragma_math::Quat;
    /// assert_eq!(Quat::IDENTITY.as_dquat().w, 1.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_dquat(self) -> DQuat {
        DQuat {
            x: f64::from(self.x),
            y: f64::from(self.y),
            z: f64::from(self.z),
            w: f64::from(self.w),
        }
    }
}

impl DQuat {
    /// To [`Quat`]: each component rounded to the nearest `f32` (the explicit narrowing of
    /// DECISIONS #10; the result may need [`Quat::try_normalize`] for exact unit length).
    ///
    /// ```
    /// use pragma_math::DQuat;
    /// assert_eq!(DQuat::from_xyzw(0.1, 0.0, 0.0, 1.0).as_quat().x, 0.1f32);
    /// ```
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation, reason = "documented narrowing")]
    pub fn as_quat(self) -> Quat {
        Quat {
            x: self.x as f32,
            y: self.y as f32,
            z: self.z as f32,
            w: self.w as f32,
        }
    }
}

impl From<Quat> for DQuat {
    #[inline]
    fn from(q: Quat) -> Self {
        q.as_dquat()
    }
}
