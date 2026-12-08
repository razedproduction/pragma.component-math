//! Deterministic scalar functions for `f32` and `f64`.
//!
//! Every function here is generic over [`Real`], which only `f32` and `f64` implement, and gives
//! the same bits on every supported platform (DECISIONS.md #9). Use these instead of the inherent
//! `f32::sin`, `f64::exp`, …: those call the platform's C library, whose results differ between
//! glibc and the MSVC CRT in the last bit.
//!
//! They are free functions on purpose. A method `x.sin()` from a trait would be shadowed by the
//! inherent std method of the same name, and a caller would get the non-deterministic one without
//! a warning.
//!
//! ```
//! use pragma_math::scalar;
//!
//! let a = scalar::atan2(1.0_f64, -1.0);
//! assert!(scalar::abs_diff_eq(a, 3.0 * core::f64::consts::FRAC_PI_4, 1e-15));
//! assert_eq!(scalar::clamp(f32::NAN, 0.0, 1.0).is_nan(), true);
//! ```

// Clippy cannot see that a generic `T: Real` is always a float (the trait is sealed to `f32` and
// `f64`), whose arithmetic has no side effects. Integer arithmetic stays denied elsewhere.
#![allow(
    clippy::arithmetic_side_effects,
    reason = "`Real` is sealed to f32 and f64; float operators never panic or wrap"
)]

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// A floating-point type of the crate: `f32` or `f64`. Sealed.
///
/// The methods are the building blocks of the free functions in [`scalar`](self); call those.
/// Every implementation is either an IEEE 754 correctly rounded operation or a function of the
/// pinned pure-Rust `libm`, so the result is the same on every platform.
///
/// ```
/// use pragma_math::{Real, scalar};
///
/// fn half_turn<T: Real>() -> T {
///     T::PI
/// }
/// assert_eq!(scalar::cos(half_turn::<f32>()), -1.0);
/// ```
pub trait Real:
    sealed::Sealed
    + Copy
    + PartialEq
    + PartialOrd
    + core::fmt::Debug
    + core::fmt::Display
    + Default
    + Send
    + Sync
    + 'static
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Div<Output = Self>
    + core::ops::Neg<Output = Self>
{
    /// The unsigned integer type of the same width (`u32` or `u64`).
    type Bits: Copy + Eq + core::hash::Hash + core::fmt::Debug;

    /// 0.
    const ZERO: Self;
    /// 1.
    const ONE: Self;
    /// 0.5.
    const HALF: Self;
    /// 2.
    const TWO: Self;
    /// π.
    const PI: Self;
    /// 2π.
    const TAU: Self;
    /// π / 2.
    const FRAC_PI_2: Self;
    /// The difference between 1 and the next larger representable number.
    const EPSILON: Self;
    /// Positive infinity.
    const INFINITY: Self;
    /// The quiet NaN every NaN is canonicalized to by [`canonical_bits`].
    const NAN: Self;
    /// π / 180, rounded once.
    const DEG_TO_RAD: Self;
    /// 180 / π, rounded once.
    const RAD_TO_DEG: Self;

    /// `sin` from the pinned `libm`.
    fn r_sin(self) -> Self;
    /// `cos` from the pinned `libm`.
    fn r_cos(self) -> Self;
    /// `sincos` from the pinned `libm`.
    fn r_sin_cos(self) -> (Self, Self);
    /// `tan` from the pinned `libm`.
    fn r_tan(self) -> Self;
    /// `asin` from the pinned `libm`.
    fn r_asin(self) -> Self;
    /// `acos` from the pinned `libm`.
    fn r_acos(self) -> Self;
    /// `atan` from the pinned `libm`.
    fn r_atan(self) -> Self;
    /// `atan2(self, x)` from the pinned `libm`.
    fn r_atan2(self, x: Self) -> Self;
    /// `exp` from the pinned `libm`.
    fn r_exp(self) -> Self;
    /// `exp2` from the pinned `libm`.
    fn r_exp2(self) -> Self;
    /// `log` from the pinned `libm`.
    fn r_ln(self) -> Self;
    /// `log2` from the pinned `libm`.
    fn r_log2(self) -> Self;
    /// `log10` from the pinned `libm`.
    fn r_log10(self) -> Self;
    /// `pow` from the pinned `libm`.
    fn r_powf(self, e: Self) -> Self;
    /// IEEE 754 square root (correctly rounded).
    fn r_sqrt(self) -> Self;
    /// `cbrt` from the pinned `libm`.
    fn r_cbrt(self) -> Self;
    /// `hypot` from the pinned `libm`.
    fn r_hypot(self, y: Self) -> Self;
    /// Rounds toward −∞.
    fn r_floor(self) -> Self;
    /// Rounds toward +∞.
    fn r_ceil(self) -> Self;
    /// Rounds to the nearest integer, ties away from zero.
    fn r_round(self) -> Self;
    /// Rounds toward zero.
    fn r_trunc(self) -> Self;
    /// The absolute value (clears the sign bit).
    fn r_abs(self) -> Self;
    /// `self` with the sign bit of `sign`.
    fn r_copysign(self, sign: Self) -> Self;
    /// `true` for NaN.
    fn r_is_nan(self) -> bool;
    /// `true` for a number that is neither infinite nor NaN.
    fn r_is_finite(self) -> bool;
    /// The raw bits.
    fn r_to_bits(self) -> Self::Bits;
    /// The position of the value on the number line as an ordered integer: adjacent
    /// representable values differ by 1, `-0.0` and `+0.0` map to the same position. `None` for
    /// NaN.
    fn r_ordinal(self) -> Option<i64>;
}

macro_rules! impl_real {
    (
        $t:ident, $bits:ident, $consts:ident,
        sin = $sin:ident, cos = $cos:ident, sincos = $sincos:ident, tan = $tan:ident,
        asin = $asin:ident, acos = $acos:ident, atan = $atan:ident, atan2 = $atan2:ident,
        exp = $exp:ident, exp2 = $exp2:ident, ln = $ln:ident, log2 = $log2:ident,
        log10 = $log10:ident, pow = $pow:ident, sqrt = $sqrt:ident, cbrt = $cbrt:ident,
        hypot = $hypot:ident, floor = $floor:ident, ceil = $ceil:ident, round = $round:ident,
        trunc = $trunc:ident, fabs = $fabs:ident, copysign = $copysign:ident $(,)?
    ) => {
        impl Real for $t {
            type Bits = $bits;

            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const HALF: Self = 0.5;
            const TWO: Self = 2.0;
            const PI: Self = core::$consts::consts::PI;
            const TAU: Self = core::$consts::consts::TAU;
            const FRAC_PI_2: Self = core::$consts::consts::FRAC_PI_2;
            const EPSILON: Self = $t::EPSILON;
            const INFINITY: Self = $t::INFINITY;
            const NAN: Self = $t::NAN;
            const DEG_TO_RAD: Self = core::$consts::consts::PI / 180.0;
            const RAD_TO_DEG: Self = 180.0 / core::$consts::consts::PI;

            #[inline]
            fn r_sin(self) -> Self {
                libm::$sin(self)
            }
            #[inline]
            fn r_cos(self) -> Self {
                libm::$cos(self)
            }
            #[inline]
            fn r_sin_cos(self) -> (Self, Self) {
                libm::$sincos(self)
            }
            #[inline]
            fn r_tan(self) -> Self {
                libm::$tan(self)
            }
            #[inline]
            fn r_asin(self) -> Self {
                libm::$asin(self)
            }
            #[inline]
            fn r_acos(self) -> Self {
                libm::$acos(self)
            }
            #[inline]
            fn r_atan(self) -> Self {
                libm::$atan(self)
            }
            #[inline]
            fn r_atan2(self, x: Self) -> Self {
                libm::$atan2(self, x)
            }
            #[inline]
            fn r_exp(self) -> Self {
                libm::$exp(self)
            }
            #[inline]
            fn r_exp2(self) -> Self {
                libm::$exp2(self)
            }
            #[inline]
            fn r_ln(self) -> Self {
                libm::$ln(self)
            }
            #[inline]
            fn r_log2(self) -> Self {
                libm::$log2(self)
            }
            #[inline]
            fn r_log10(self) -> Self {
                libm::$log10(self)
            }
            #[inline]
            fn r_powf(self, e: Self) -> Self {
                libm::$pow(self, e)
            }
            #[inline]
            fn r_sqrt(self) -> Self {
                libm::$sqrt(self)
            }
            #[inline]
            fn r_cbrt(self) -> Self {
                libm::$cbrt(self)
            }
            #[inline]
            fn r_hypot(self, y: Self) -> Self {
                libm::$hypot(self, y)
            }
            #[inline]
            fn r_floor(self) -> Self {
                libm::$floor(self)
            }
            #[inline]
            fn r_ceil(self) -> Self {
                libm::$ceil(self)
            }
            #[inline]
            fn r_round(self) -> Self {
                libm::$round(self)
            }
            #[inline]
            fn r_trunc(self) -> Self {
                libm::$trunc(self)
            }
            #[inline]
            fn r_abs(self) -> Self {
                libm::$fabs(self)
            }
            #[inline]
            fn r_copysign(self, sign: Self) -> Self {
                libm::$copysign(self, sign)
            }
            #[inline]
            fn r_is_nan(self) -> bool {
                self.is_nan()
            }
            #[inline]
            fn r_is_finite(self) -> bool {
                self.is_finite()
            }
            #[inline]
            fn r_to_bits(self) -> $bits {
                self.to_bits()
            }
            #[inline]
            fn r_ordinal(self) -> Option<i64> {
                if self.is_nan() {
                    return None;
                }
                // Sign-magnitude to two's complement: negative numbers count down from zero.
                // The masked magnitude has at most 63 bits, so the conversion cannot fail.
                let magnitude =
                    i64::try_from(self.to_bits() & ($bits::MAX >> 1)).unwrap_or(i64::MAX);
                if self.is_sign_negative() {
                    Some(magnitude.wrapping_neg())
                } else {
                    Some(magnitude)
                }
            }
        }
    };
}

impl_real!(
    f32,
    u32,
    f32,
    sin = sinf,
    cos = cosf,
    sincos = sincosf,
    tan = tanf,
    asin = asinf,
    acos = acosf,
    atan = atanf,
    atan2 = atan2f,
    exp = expf,
    exp2 = exp2f,
    ln = logf,
    log2 = log2f,
    log10 = log10f,
    pow = powf,
    sqrt = sqrtf,
    cbrt = cbrtf,
    hypot = hypotf,
    floor = floorf,
    ceil = ceilf,
    round = roundf,
    trunc = truncf,
    fabs = fabsf,
    copysign = copysignf,
);

impl_real!(
    f64,
    u64,
    f64,
    sin = sin,
    cos = cos,
    sincos = sincos,
    tan = tan,
    asin = asin,
    acos = acos,
    atan = atan,
    atan2 = atan2,
    exp = exp,
    exp2 = exp2,
    ln = log,
    log2 = log2,
    log10 = log10,
    pow = pow,
    sqrt = sqrt,
    cbrt = cbrt,
    hypot = hypot,
    floor = floor,
    ceil = ceil,
    round = round,
    trunc = trunc,
    fabs = fabs,
    copysign = copysign,
);

// ---------------------------------------------------------------------------------------------
// Elementary functions.
// ---------------------------------------------------------------------------------------------

/// The sine of `x` (radians).
#[inline]
pub fn sin<T: Real>(x: T) -> T {
    x.r_sin()
}

/// The cosine of `x` (radians).
#[inline]
pub fn cos<T: Real>(x: T) -> T {
    x.r_cos()
}

/// `(sin(x), cos(x))`, computed together; bit-identical to the separate calls is **not**
/// promised, only determinism across platforms.
#[inline]
pub fn sin_cos<T: Real>(x: T) -> (T, T) {
    x.r_sin_cos()
}

/// The tangent of `x` (radians).
#[inline]
pub fn tan<T: Real>(x: T) -> T {
    x.r_tan()
}

/// The arcsine of `x`, in −π/2..=π/2; NaN outside −1..=1.
#[inline]
pub fn asin<T: Real>(x: T) -> T {
    x.r_asin()
}

/// The arccosine of `x`, in 0..=π; NaN outside −1..=1.
#[inline]
pub fn acos<T: Real>(x: T) -> T {
    x.r_acos()
}

/// The arctangent of `x`, in −π/2..=π/2.
#[inline]
pub fn atan<T: Real>(x: T) -> T {
    x.r_atan()
}

/// The angle of the point `(x, y)`, in −π..=π. Note the argument order: `y` first, as in C.
#[inline]
pub fn atan2<T: Real>(y: T, x: T) -> T {
    y.r_atan2(x)
}

/// eˣ.
#[inline]
pub fn exp<T: Real>(x: T) -> T {
    x.r_exp()
}

/// 2ˣ.
#[inline]
pub fn exp2<T: Real>(x: T) -> T {
    x.r_exp2()
}

/// The natural logarithm; −∞ at 0, NaN below 0.
#[inline]
pub fn ln<T: Real>(x: T) -> T {
    x.r_ln()
}

/// The base-2 logarithm.
#[inline]
pub fn log2<T: Real>(x: T) -> T {
    x.r_log2()
}

/// The base-10 logarithm.
#[inline]
pub fn log10<T: Real>(x: T) -> T {
    x.r_log10()
}

/// `base` raised to `exponent`.
#[inline]
pub fn pow<T: Real>(base: T, exponent: T) -> T {
    base.r_powf(exponent)
}

/// The square root (IEEE 754, correctly rounded); NaN below 0, `-0.0` for `-0.0`.
#[inline]
pub fn sqrt<T: Real>(x: T) -> T {
    x.r_sqrt()
}

/// The cube root.
#[inline]
pub fn cbrt<T: Real>(x: T) -> T {
    x.r_cbrt()
}

/// `sqrt(x² + y²)` without intermediate overflow or underflow.
#[inline]
pub fn hypot<T: Real>(x: T, y: T) -> T {
    x.r_hypot(y)
}

// ---------------------------------------------------------------------------------------------
// Rounding and sign.
// ---------------------------------------------------------------------------------------------

/// Rounds toward −∞.
#[inline]
pub fn floor<T: Real>(x: T) -> T {
    x.r_floor()
}

/// Rounds toward +∞.
#[inline]
pub fn ceil<T: Real>(x: T) -> T {
    x.r_ceil()
}

/// Rounds to the nearest integer, ties away from zero (`round(2.5) == 3.0`).
#[inline]
pub fn round<T: Real>(x: T) -> T {
    x.r_round()
}

/// Rounds toward zero.
#[inline]
pub fn trunc<T: Real>(x: T) -> T {
    x.r_trunc()
}

/// `x - floor(x)`, in 0..1 for finite `x` (it can round up to exactly 1 for tiny negative `x`).
#[inline]
pub fn fract<T: Real>(x: T) -> T {
    x - x.r_floor()
}

/// The absolute value.
#[inline]
pub fn abs<T: Real>(x: T) -> T {
    x.r_abs()
}

/// `magnitude` with the sign of `sign`.
#[inline]
pub fn copysign<T: Real>(magnitude: T, sign: T) -> T {
    magnitude.r_copysign(sign)
}

// ---------------------------------------------------------------------------------------------
// Comparison and interpolation.
// ---------------------------------------------------------------------------------------------

/// The smaller of `a` and `b`; if one is NaN, the other (IEEE 754 `minNum`).
#[inline]
pub fn min<T: Real>(a: T, b: T) -> T {
    if a.r_is_nan() || b < a { b } else { a }
}

/// The larger of `a` and `b`; if one is NaN, the other (IEEE 754 `maxNum`).
#[inline]
pub fn max<T: Real>(a: T, b: T) -> T {
    if a.r_is_nan() || b > a { b } else { a }
}

/// `x` limited to `lo..=hi`. Unlike `f32::clamp` it never panics: a NaN `x` stays NaN, and if
/// `lo > hi` the result is `hi` for `x > hi` and `lo` for `x < lo`, checked in that order.
#[inline]
pub fn clamp<T: Real>(x: T, lo: T, hi: T) -> T {
    if x > hi {
        hi
    } else if x < lo {
        lo
    } else {
        x
    }
}

/// `x` limited to `0..=1`.
#[inline]
pub fn saturate<T: Real>(x: T) -> T {
    clamp(x, T::ZERO, T::ONE)
}

/// Linear interpolation, exact at both ends: `lerp(a, b, 0) == a`, `lerp(a, b, 1) == b`.
/// `t` is not clamped.
#[inline]
pub fn lerp<T: Real>(a: T, b: T, t: T) -> T {
    a * (T::ONE - t) + b * t
}

/// The `t` for which `lerp(a, b, t) == x`; `None` if `a == b`.
#[inline]
pub fn inverse_lerp<T: Real>(a: T, b: T, x: T) -> Option<T> {
    let d = b - a;
    if d == T::ZERO {
        None
    } else {
        Some((x - a) / d)
    }
}

/// Maps `x` from `from_a..from_b` to `to_a..to_b` linearly, unclamped; `None` if
/// `from_a == from_b`.
#[inline]
pub fn remap<T: Real>(x: T, from_a: T, from_b: T, to_a: T, to_b: T) -> Option<T> {
    inverse_lerp(from_a, from_b, x).map(|t| lerp(to_a, to_b, t))
}

/// Hermite smoothstep: 0 at `edge0` and below, 1 at `edge1` and above, `3t² − 2t³` between.
/// With `edge0 == edge1` it is a step: 0 below the edge, 1 at and above it.
#[inline]
pub fn smoothstep<T: Real>(edge0: T, edge1: T, x: T) -> T {
    match inverse_lerp(edge0, edge1, x) {
        Some(t) => {
            let t = saturate(t);
            t * t * (T::TWO + T::ONE - T::TWO * t)
        }
        None => {
            if x < edge0 {
                T::ZERO
            } else {
                T::ONE
            }
        }
    }
}

/// `angle` wrapped into −π..π (radians). Non-finite angles give NaN.
#[inline]
pub fn wrap_angle<T: Real>(angle: T) -> T {
    if !angle.r_is_finite() {
        return T::NAN;
    }
    let shifted = angle + T::PI;
    let wrapped = shifted - T::TAU * (shifted / T::TAU).r_floor() - T::PI;
    // Rounding can land exactly on +π; the range is half-open.
    if wrapped >= T::PI { -T::PI } else { wrapped }
}

/// `true` if `|a − b| <= max_diff`. NaN is never equal to anything.
#[inline]
pub fn abs_diff_eq<T: Real>(a: T, b: T, max_diff: T) -> bool {
    (a - b).r_abs() <= max_diff
}

/// The number of representable values between `a` and `b` (0 if equal, `-0.0` and `+0.0`
/// included); `None` if either is NaN. Used by the accuracy tests and for tolerant comparisons
/// that scale with magnitude.
///
/// ```
/// use pragma_math::scalar::ulp_distance;
///
/// assert_eq!(ulp_distance(1.0_f32, f32::from_bits(1.0_f32.to_bits() + 3)), Some(3));
/// assert_eq!(ulp_distance(-0.0_f64, 0.0), Some(0));
/// assert_eq!(ulp_distance(f32::NAN, 0.0), None);
/// ```
#[inline]
pub fn ulp_distance<T: Real>(a: T, b: T) -> Option<u64> {
    let (a, b) = (a.r_ordinal()?, b.r_ordinal()?);
    Some(a.abs_diff(b))
}

/// The bits of `x` with every NaN replaced by [`Real::NAN`]. Use it to hash or compare results
/// for determinism checks (replays, lockstep networking): NaN payloads are not part of the
/// determinism contract, every other bit is.
///
/// ```
/// use pragma_math::scalar::canonical_bits;
///
/// let odd_nan = f32::from_bits(0xffc0_1234);
/// assert_eq!(canonical_bits(odd_nan), canonical_bits(f32::NAN));
/// assert_ne!(canonical_bits(0.0_f32), canonical_bits(-0.0_f32));
/// ```
#[inline]
pub fn canonical_bits<T: Real>(x: T) -> T::Bits {
    if x.r_is_nan() {
        T::NAN.r_to_bits()
    } else {
        x.r_to_bits()
    }
}

/// Degrees to radians.
#[inline]
pub fn to_radians<T: Real>(degrees: T) -> T {
    degrees * T::DEG_TO_RAD
}

/// Radians to degrees.
#[inline]
pub fn to_degrees<T: Real>(radians: T) -> T {
    radians * T::RAD_TO_DEG
}
