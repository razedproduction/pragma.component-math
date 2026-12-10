//! Conversions between the vector types: explicit `as_*` methods, `try_as_*` where a value may
//! not fit, and `From` only where nothing is lost (DECISIONS #10).

use super::{DVec2, DVec3, DVec4, IVec2, IVec3, IVec4, UVec2, UVec3, UVec4, Vec2, Vec3, Vec4};

/// The `i32` that `trunc(v)` is, if it is one (`None` for NaN and out of range). Every `f32` is
/// an exact `f64`, so one helper serves both precisions.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the range is checked first"
)]
fn try_i32(v: f64) -> Option<i32> {
    if v > -2_147_483_649.0 && v < 2_147_483_648.0 {
        Some(v as i32)
    } else {
        None
    }
}

/// The `u32` that `trunc(v)` is, if it is one.
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the range is checked first"
)]
fn try_u32(v: f64) -> Option<u32> {
    if v > -1.0 && v < 4_294_967_296.0 {
        Some(v as u32)
    } else {
        None
    }
}

/// The conversions of a float vector to the integer vectors.
macro_rules! float_to_int {
    ($V:ident, $T:ident, [$($f:ident),+],
     $IV:ident, $as_i:ident, $try_i:ident, $UV:ident, $as_u:ident, $try_u:ident) => {
        impl $V {
            #[doc = concat!("To [`", stringify!($IV), "`], each component truncated toward zero")]
            /// and **saturated**: NaN becomes 0, values beyond the `i32` range its limits (Rust's
            /// `as`, the same on every platform).
            ///
            #[doc = ex!($V, "let v = V::splat(-2.7);", concat!("assert_eq!(v.", stringify!($as_i), "(), pragma_math::", stringify!($IV), "::splat(-2));"), concat!("assert_eq!(V::NAN.", stringify!($as_i), "(), pragma_math::", stringify!($IV), "::ZERO);"))]
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation, reason = "documented saturating conversion")]
            pub fn $as_i(self) -> $IV {
                $IV { $($f: self.$f as i32),+ }
            }

            #[doc = concat!("To [`", stringify!($IV), "`], each component truncated toward zero;")]
            /// `None` if any component is NaN or outside the `i32` range after truncation.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::splat(2.5).", stringify!($try_i), "(), Some(pragma_math::", stringify!($IV), "::splat(2)));"), concat!("assert_eq!(V::splat(3e9).", stringify!($try_i), "(), None);"), concat!("assert_eq!(V::NAN.", stringify!($try_i), "(), None);"))]
            #[inline]
            #[must_use]
            pub fn $try_i(self) -> Option<$IV> {
                Some($IV { $($f: try_i32(f64::from(self.$f))?),+ })
            }

            #[doc = concat!("To [`", stringify!($UV), "`], each component truncated toward zero")]
            /// and **saturated**: NaN and negative values become 0, values beyond `u32::MAX`
            /// `u32::MAX` (Rust's `as`).
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::splat(-2.7).", stringify!($as_u), "(), pragma_math::", stringify!($UV), "::ZERO);"), concat!("assert_eq!(V::splat(2.7).", stringify!($as_u), "(), pragma_math::", stringify!($UV), "::splat(2));"))]
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "documented saturating conversion")]
            pub fn $as_u(self) -> $UV {
                $UV { $($f: self.$f as u32),+ }
            }

            #[doc = concat!("To [`", stringify!($UV), "`], each component truncated toward zero;")]
            /// `None` if any component is NaN or outside the `u32` range after truncation
            /// (−0.5 truncates to 0 and is accepted).
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::splat(-0.5).", stringify!($try_u), "(), Some(pragma_math::", stringify!($UV), "::ZERO));"), concat!("assert_eq!(V::splat(-1.0).", stringify!($try_u), "(), None);"))]
            #[inline]
            #[must_use]
            pub fn $try_u(self) -> Option<$UV> {
                Some($UV { $($f: try_u32(f64::from(self.$f))?),+ })
            }
        }
    };
}

float_to_int!(
    Vec2,
    f32,
    [x, y],
    IVec2,
    as_ivec2,
    try_as_ivec2,
    UVec2,
    as_uvec2,
    try_as_uvec2
);
float_to_int!(
    Vec3,
    f32,
    [x, y, z],
    IVec3,
    as_ivec3,
    try_as_ivec3,
    UVec3,
    as_uvec3,
    try_as_uvec3
);
float_to_int!(
    Vec4,
    f32,
    [x, y, z, w],
    IVec4,
    as_ivec4,
    try_as_ivec4,
    UVec4,
    as_uvec4,
    try_as_uvec4
);
float_to_int!(
    DVec2,
    f64,
    [x, y],
    IVec2,
    as_ivec2,
    try_as_ivec2,
    UVec2,
    as_uvec2,
    try_as_uvec2
);
float_to_int!(
    DVec3,
    f64,
    [x, y, z],
    IVec3,
    as_ivec3,
    try_as_ivec3,
    UVec3,
    as_uvec3,
    try_as_uvec3
);
float_to_int!(
    DVec4,
    f64,
    [x, y, z, w],
    IVec4,
    as_ivec4,
    try_as_ivec4,
    UVec4,
    as_uvec4,
    try_as_uvec4
);

/// `f32` ↔ `f64` vectors: widening is exact (and a `From`), narrowing rounds.
macro_rules! float_precision {
    ($V:ident, $DV:ident, [$($f:ident),+], $as_d:ident, $as_v:ident) => {
        impl $V {
            #[doc = concat!("To [`", stringify!($DV), "`]: exact.")]
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::splat(0.1).", stringify!($as_d), "().x, f64::from(0.1f32));"))]
            #[inline]
            #[must_use]
            pub fn $as_d(self) -> $DV {
                $DV { $($f: f64::from(self.$f)),+ }
            }
        }

        impl $DV {
            #[doc = concat!("To [`", stringify!($V), "`]: each component rounded to the nearest `f32`")]
            /// (the explicit narrowing of DECISIONS #10); beyond the `f32` range ±∞.
            ///
            #[doc = ex!($DV, concat!("assert_eq!(V::splat(0.1).", stringify!($as_v), "().x, 0.1f32);"), concat!("assert!(!V::splat(1e300).", stringify!($as_v), "().is_finite());"))]
            #[inline]
            #[must_use]
            #[allow(clippy::cast_possible_truncation, reason = "documented narrowing")]
            pub fn $as_v(self) -> $V {
                $V { $($f: self.$f as f32),+ }
            }
        }

        impl From<$V> for $DV {
            #[inline]
            fn from(v: $V) -> Self {
                v.$as_d()
            }
        }
    };
}

float_precision!(Vec2, DVec2, [x, y], as_dvec2, as_vec2);
float_precision!(Vec3, DVec3, [x, y, z], as_dvec3, as_vec3);
float_precision!(Vec4, DVec4, [x, y, z, w], as_dvec4, as_vec4);

/// The conversions of an integer vector to the float vectors and to the other integer type.
macro_rules! int_conv {
    ($V:ident, $T:ident, [$($f:ident),+], $Vf:ident, $as_v:ident, $DV:ident, $as_d:ident,
     $Other:ident, $OT:ident, $as_o:ident, $try_o:ident, $sat:expr,
     ex: ($bad:literal, $saturated:literal)) => {
        impl $V {
            #[doc = concat!("To [`", stringify!($Vf), "`]: each component rounded to the nearest `f32`")]
            /// (exact up to 2^24 in magnitude).
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::splat(3).", stringify!($as_v), "(), pragma_math::", stringify!($Vf), "::splat(3.0));"))]
            #[inline]
            #[must_use]
            #[allow(clippy::cast_precision_loss, reason = "documented rounding")]
            pub fn $as_v(self) -> $Vf {
                $Vf { $($f: self.$f as f32),+ }
            }

            #[doc = concat!("To [`", stringify!($DV), "`]: exact.")]
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::MAX.", stringify!($as_d), "().x, f64::from(", stringify!($T), "::MAX));"))]
            #[inline]
            #[must_use]
            pub fn $as_d(self) -> $DV {
                $DV { $($f: f64::from(self.$f)),+ }
            }

            #[doc = concat!("To [`", stringify!($Other), "`], each component **saturated** to the `",
                stringify!($OT), "` range.")]
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::", $bad, ".", stringify!($as_o), "(), pragma_math::", stringify!($Other), "::", $saturated, ");"), concat!("assert_eq!(V::ONE.", stringify!($as_o), "(), pragma_math::", stringify!($Other), "::ONE);"))]
            #[inline]
            #[must_use]
            pub fn $as_o(self) -> $Other {
                $Other { $($f: $OT::try_from(self.$f).unwrap_or($sat(self.$f))),+ }
            }

            #[doc = concat!("To [`", stringify!($Other), "`]; `None` if any component is outside the `",
                stringify!($OT), "` range.")]
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::ONE.", stringify!($try_o), "(), Some(pragma_math::", stringify!($Other), "::ONE));"), concat!("assert_eq!(V::", $bad, ".", stringify!($try_o), "(), None);"))]
            #[inline]
            #[must_use]
            pub fn $try_o(self) -> Option<$Other> {
                Some($Other { $($f: $OT::try_from(self.$f).ok()?),+ })
            }
        }

        impl From<$V> for $DV {
            #[inline]
            fn from(v: $V) -> Self {
                v.$as_d()
            }
        }
    };
}

/// The saturation limit of an `i32` that does not fit `u32`: it is negative.
#[inline]
fn i32_to_u32_limit(_: i32) -> u32 {
    0
}

/// The saturation limit of a `u32` that does not fit `i32`: it is too large.
#[inline]
fn u32_to_i32_limit(_: u32) -> i32 {
    i32::MAX
}

int_conv!(IVec2, i32, [x, y], Vec2, as_vec2, DVec2, as_dvec2, UVec2, u32, as_uvec2, try_as_uvec2, i32_to_u32_limit, ex: ("MIN", "ZERO"));
int_conv!(IVec3, i32, [x, y, z], Vec3, as_vec3, DVec3, as_dvec3, UVec3, u32, as_uvec3, try_as_uvec3, i32_to_u32_limit, ex: ("MIN", "ZERO"));
int_conv!(IVec4, i32, [x, y, z, w], Vec4, as_vec4, DVec4, as_dvec4, UVec4, u32, as_uvec4, try_as_uvec4, i32_to_u32_limit, ex: ("MIN", "ZERO"));
int_conv!(UVec2, u32, [x, y], Vec2, as_vec2, DVec2, as_dvec2, IVec2, i32, as_ivec2, try_as_ivec2, u32_to_i32_limit, ex: ("MAX", "MAX"));
int_conv!(UVec3, u32, [x, y, z], Vec3, as_vec3, DVec3, as_dvec3, IVec3, i32, as_ivec3, try_as_ivec3, u32_to_i32_limit, ex: ("MAX", "MAX"));
int_conv!(UVec4, u32, [x, y, z, w], Vec4, as_vec4, DVec4, as_dvec4, IVec4, i32, as_ivec4, try_as_ivec4, u32_to_i32_limit, ex: ("MAX", "MAX"));
