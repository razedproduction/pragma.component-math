//! The deterministic scalar layer (DECISIONS #9, #22, #24, #26).
//!
//! Free functions generic over the sealed trait [`Real`] (`f32` and `f64`). For the same input
//! bits each returns the same output bits on every supported platform, in every build profile
//! and with any `-C target-cpu` (NaN payloads and the sign of a NaN excepted; hash results through
//! [`canonical_bits`]).
//!
//! Where the results come from:
//!
//! - **Exactly specified operations** (`sqrt`, `floor`, `ceil`, `trunc`, `round`, `abs`,
//!   `copysign`, `rem_euclid`'s `fmod`) have one correct result; they are implemented in the
//!   fastest correct way and verified bit for bit against `libm` on all 2^32 `f32` inputs.
//! - **`f32` `sin`, `cos`, `sin_cos`** use an own branch-free kernel (musl's polynomials, reduced
//!   in `f64`) below 2^20 and `libm` above; the inputs where it differs from `libm` are listed by
//!   an exhaustive test.
//! - **Everything else** comes from the `libm` crate, pinned exactly.
//!
//! They are free functions on purpose: a trait method `x.sin()` would be shadowed by `std`'s
//! inherent `f32::sin` in user code, which would silently pick the platform's implementation.
//!
//! ```
//! use pragma_math::scalar;
//!
//! let (s, c) = scalar::sin_cos(0.5_f32);
//! assert_eq!(s, scalar::sin(0.5));
//! assert_eq!(c, scalar::cos(0.5));
//! assert_eq!(scalar::floor(-1.5_f64), -2.0);
//! ```

mod imp;
mod trig_f32;

use core::fmt::Debug;
use core::hash::Hash;
use core::ops::{Add, Div, Mul, Neg, Rem, Sub};

pub(crate) mod sealed {
    /// The implementation behind [`Real`](super::Real). Its methods are reachable only through
    /// the free functions of [`scalar`](super): the trait cannot be named outside the crate.
    pub trait Sealed: Sized + Copy {
        /// The sign bit.
        const SIGN: Self::RawBits;
        /// The bits of +∞.
        const INF_BITS: Self::RawBits;
        /// The bits of the canonical quiet NaN.
        const CANONICAL_NAN: Self::RawBits;
        /// 2^(mantissa bits).
        const MAGIC: Self;

        /// The unsigned integer of the same width.
        type RawBits;

        fn r_sin(self) -> Self;
        fn r_cos(self) -> Self;
        fn r_sin_cos(self) -> (Self, Self);
        fn r_sin_cos_slice(x: &[Self], s: &mut [Self], c: &mut [Self]) -> Option<()>;
        fn r_tan(self) -> Self;
        fn r_asin(self) -> Self;
        fn r_acos(self) -> Self;
        fn r_atan(self) -> Self;
        fn r_atan2(self, x: Self) -> Self;
        fn r_exp(self) -> Self;
        fn r_exp2(self) -> Self;
        fn r_exp_m1(self) -> Self;
        fn r_ln(self) -> Self;
        fn r_ln_1p(self) -> Self;
        fn r_log2(self) -> Self;
        fn r_log10(self) -> Self;
        fn r_pow(self, y: Self) -> Self;
        fn r_powi(self, n: i32) -> Self;
        fn r_sqrt(self) -> Self;
        fn r_cbrt(self) -> Self;
        fn r_hypot(self, y: Self) -> Self;
        fn r_sinh(self) -> Self;
        fn r_cosh(self) -> Self;
        fn r_tanh(self) -> Self;
        fn r_floor(self) -> Self;
        fn r_ceil(self) -> Self;
        fn r_round(self) -> Self;
        fn r_trunc(self) -> Self;
        fn r_rem_euclid(self, rhs: Self) -> Self;
        fn r_fract(self) -> Self;
        fn r_lerp(self, b: Self, t: Self) -> Self;
        fn r_inverse_lerp(self, b: Self, v: Self) -> Option<Self>;
        fn r_smoothstep(self, edge1: Self, x: Self) -> Self;
        fn r_wrap_angle(self) -> Self;
        fn r_abs_diff_eq(self, b: Self, max_abs_diff: Self) -> bool;
        fn r_abs(self) -> Self;
        fn r_copysign(self, sign: Self) -> Self;
        fn r_to_radians(self) -> Self;
        fn r_to_degrees(self) -> Self;
        fn r_ulp_distance(self, other: Self) -> Self::RawBits;
        fn r_is_nan_bits(self) -> bool;
        fn r_canonical_bits(self) -> Self::RawBits;
    }
}

use sealed::Sealed;

/// A floating-point scalar of the deterministic layer: `f32` or `f64`. Sealed: no other type
/// can implement it.
///
/// ```
/// use pragma_math::scalar::{self, Real};
///
/// fn half_turn<T: Real>() -> T {
///     scalar::to_degrees(T::PI)
/// }
/// assert_eq!(half_turn::<f64>(), 180.0);
/// assert_eq!(f32::ONE + f32::ZERO, 1.0);
/// ```
pub trait Real:
    Sealed<RawBits = Self::Bits>
    + Copy
    + Debug
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + Neg<Output = Self>
{
    /// The unsigned integer of the same width (`u32` for `f32`, `u64` for `f64`): the type of
    /// [`canonical_bits`] and [`ulp_distance`].
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// let bits: <f32 as Real>::Bits = 0x3f80_0000_u32;
    /// assert_eq!(f32::from_bits(bits), 1.0);
    /// ```
    type Bits: Copy + Debug + Eq + Ord + Hash + Send + Sync + 'static;

    /// 0.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f32 as Real>::ZERO, 0.0);
    /// ```
    const ZERO: Self;
    /// 1.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f64 as Real>::ONE, 1.0);
    /// ```
    const ONE: Self;
    /// 0.5.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f32 as Real>::HALF, 0.5);
    /// ```
    const HALF: Self;
    /// π, rounded to the type.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f32 as Real>::PI, core::f32::consts::PI);
    /// ```
    const PI: Self;
    /// 2π (exactly `2 · PI`).
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f64 as Real>::TAU, 2.0 * core::f64::consts::PI);
    /// ```
    const TAU: Self;
    /// π/2 (exactly `PI / 2`).
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f32 as Real>::FRAC_PI_2, core::f32::consts::FRAC_PI_2);
    /// ```
    const FRAC_PI_2: Self;
    /// The difference between 1 and the next larger value.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f32 as Real>::EPSILON, f32::EPSILON);
    /// ```
    const EPSILON: Self;
    /// +∞.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert!(<f64 as Real>::INFINITY > f64::MAX);
    /// ```
    const INFINITY: Self;
    /// −∞.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert!(<f64 as Real>::NEG_INFINITY < f64::MIN);
    /// ```
    const NEG_INFINITY: Self;
    /// The canonical quiet NaN (the value whose bits [`canonical_bits`] returns for every NaN).
    ///
    /// ```
    /// use pragma_math::scalar::{self, Real};
    /// assert_eq!(scalar::canonical_bits(<f32 as Real>::NAN), 0x7fc0_0000);
    /// ```
    const NAN: Self;
    /// The largest finite value.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f32 as Real>::MAX, f32::MAX);
    /// ```
    const MAX: Self;
    /// The smallest (most negative) finite value.
    ///
    /// ```
    /// use pragma_math::scalar::Real;
    /// assert_eq!(<f32 as Real>::MIN, -f32::MAX);
    /// ```
    const MIN: Self;
}

macro_rules! real_consts {
    ($t:ident, $bits:ty) => {
        impl Real for $t {
            type Bits = $bits;
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const HALF: Self = 0.5;
            const PI: Self = core::$t::consts::PI;
            const TAU: Self = core::$t::consts::TAU;
            const FRAC_PI_2: Self = core::$t::consts::FRAC_PI_2;
            const EPSILON: Self = $t::EPSILON;
            const INFINITY: Self = $t::INFINITY;
            const NEG_INFINITY: Self = $t::NEG_INFINITY;
            const NAN: Self = $t::from_bits(<$t as Sealed>::CANONICAL_NAN);
            const MAX: Self = $t::MAX;
            const MIN: Self = $t::MIN;
        }
    };
}
real_consts!(f32, u32);
real_consts!(f64, u64);

// ---------------------------------------------------------------------------------------------
// Elementary functions.
// ---------------------------------------------------------------------------------------------

/// Sine of `x` (radians).
///
/// `f32`: the own kernel for |x| < 2^20, `libm::sinf` otherwise; `f64`: `libm::sin`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::sin(0.0_f32), 0.0);
/// assert!((scalar::sin(core::f64::consts::FRAC_PI_2) - 1.0).abs() < 1e-15);
/// ```
#[inline]
pub fn sin<T: Real>(x: T) -> T {
    x.r_sin()
}

/// Cosine of `x` (radians).
///
/// `f32`: the own kernel for |x| < 2^20, `libm::cosf` otherwise; `f64`: `libm::cos`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::cos(0.0_f32), 1.0);
/// ```
#[inline]
pub fn cos<T: Real>(x: T) -> T {
    x.r_cos()
}

/// `(sin x, cos x)`, bit-identical to `(sin(x), cos(x))` and cheaper for `f32`.
///
/// ```
/// use pragma_math::scalar;
/// let (s, c) = scalar::sin_cos(1.0_f32);
/// assert_eq!((s, c), (scalar::sin(1.0), scalar::cos(1.0)));
/// ```
#[inline]
pub fn sin_cos<T: Real>(x: T) -> (T, T) {
    x.r_sin_cos()
}

/// Sine and cosine of every element of `x`, written to `sin_out` and `cos_out`.
///
/// Every element is bit-identical to [`sin_cos`]. For `f32` the loop runs the branch-free kernel
/// over the whole slice first, so it vectorizes, then fixes the elements with |x| ≥ 2^20.
/// Returns `None`, writing nothing, if the three lengths differ.
///
/// ```
/// use pragma_math::scalar;
/// let x = [0.0_f32, 1.0, 2.0];
/// let (mut s, mut c) = ([0.0; 3], [0.0; 3]);
/// assert_eq!(scalar::sin_cos_slice(&x, &mut s, &mut c), Some(()));
/// assert_eq!((s[1], c[1]), scalar::sin_cos(1.0));
/// assert_eq!(scalar::sin_cos_slice(&x, &mut s[..2], &mut c), None);
/// ```
#[inline]
pub fn sin_cos_slice<T: Real>(x: &[T], sin_out: &mut [T], cos_out: &mut [T]) -> Option<()> {
    T::r_sin_cos_slice(x, sin_out, cos_out)
}

/// Tangent of `x` (radians), from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::tan(0.0_f32), 0.0);
/// ```
#[inline]
pub fn tan<T: Real>(x: T) -> T {
    x.r_tan()
}

/// Arcsine of `x`, in −π/2..=π/2; NaN outside −1..=1. From `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::asin(0.0_f64), 0.0);
/// assert!(scalar::asin(2.0_f32).is_nan());
/// ```
#[inline]
pub fn asin<T: Real>(x: T) -> T {
    x.r_asin()
}

/// Arccosine of `x`, in 0..=π; NaN outside −1..=1. From `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::acos(1.0_f32), 0.0);
/// ```
#[inline]
pub fn acos<T: Real>(x: T) -> T {
    x.r_acos()
}

/// Arctangent of `x`, in −π/2..=π/2. From `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::atan(0.0_f32), 0.0);
/// ```
#[inline]
pub fn atan<T: Real>(x: T) -> T {
    x.r_atan()
}

/// The angle of the point `(x, y)` from the +X axis, in −π..=π. From `libm`.
///
/// Note the argument order, `atan2(y, x)`, as in C and `std`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::atan2(0.0_f32, 1.0), 0.0);
/// assert_eq!(scalar::atan2(1.0_f64, 0.0), core::f64::consts::FRAC_PI_2);
/// ```
#[inline]
pub fn atan2<T: Real>(y: T, x: T) -> T {
    y.r_atan2(x)
}

/// e^x, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::exp(0.0_f32), 1.0);
/// ```
#[inline]
pub fn exp<T: Real>(x: T) -> T {
    x.r_exp()
}

/// 2^x, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::exp2(3.0_f32), 8.0);
/// ```
#[inline]
pub fn exp2<T: Real>(x: T) -> T {
    x.r_exp2()
}

/// e^x − 1, accurate near 0, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::exp_m1(0.0_f64), 0.0);
/// assert_eq!(scalar::exp_m1(1e-20_f64), 1e-20);
/// ```
#[inline]
pub fn exp_m1<T: Real>(x: T) -> T {
    x.r_exp_m1()
}

/// The natural logarithm; −∞ at 0, NaN below 0. From `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::ln(1.0_f32), 0.0);
/// assert_eq!(scalar::ln(0.0_f32), f32::NEG_INFINITY);
/// ```
#[inline]
pub fn ln<T: Real>(x: T) -> T {
    x.r_ln()
}

/// ln(1 + x), accurate near 0, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::ln_1p(0.0_f32), 0.0);
/// assert_eq!(scalar::ln_1p(1e-20_f64), 1e-20);
/// ```
#[inline]
pub fn ln_1p<T: Real>(x: T) -> T {
    x.r_ln_1p()
}

/// The base-2 logarithm, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::log2(8.0_f32), 3.0);
/// ```
#[inline]
pub fn log2<T: Real>(x: T) -> T {
    x.r_log2()
}

/// The base-10 logarithm, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::log10(1000.0_f64), 3.0);
/// ```
#[inline]
pub fn log10<T: Real>(x: T) -> T {
    x.r_log10()
}

/// x^y, from `libm` (C99 special cases: `pow(x, 0) = 1` even for NaN `x`).
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::pow(2.0_f32, 10.0), 1024.0);
/// assert_eq!(scalar::pow(f64::NAN, 0.0), 1.0);
/// ```
#[inline]
pub fn pow<T: Real>(x: T, y: T) -> T {
    x.r_pow(y)
}

/// x^n for an integer `n`, by square-and-multiply in a fixed order (DECISIONS #26).
///
/// The order: `acc = 1`; for each bit of |n| from the lowest, `acc = acc · base` if the bit is
/// set, then `base = base · base`; for a negative `n` the result is `1 / acc`. So `powi(x, 0)` is
/// 1 for every `x` (NaN included), and for a negative `n` an intermediate overflow gives 0.
/// Each multiplication is rounded, so the result can differ from [`pow`] in the last bits.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::powi(3.0_f32, 4), 81.0);
/// assert_eq!(scalar::powi(2.0_f64, -2), 0.25);
/// assert_eq!(scalar::powi(f32::NAN, 0), 1.0);
/// ```
#[inline]
pub fn powi<T: Real>(x: T, n: i32) -> T {
    x.r_powi(n)
}

/// The square root, correctly rounded; NaN below −0, and `sqrt(−0) = −0`.
///
/// With the `std` feature it is `llvm.sqrt` (vectorizable), without it `libm`; both give the
/// same bits (DECISIONS #22).
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::sqrt(16.0_f32), 4.0);
/// assert!(scalar::sqrt(-1.0_f64).is_nan());
/// ```
#[inline]
pub fn sqrt<T: Real>(x: T) -> T {
    x.r_sqrt()
}

/// The cube root, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::cbrt(-27.0_f64), -3.0);
/// ```
#[inline]
pub fn cbrt<T: Real>(x: T) -> T {
    x.r_cbrt()
}

/// √(x² + y²) without intermediate overflow, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::hypot(3.0_f32, 4.0), 5.0);
/// assert_eq!(scalar::hypot(3e300_f64, 4e300), 5e300);
/// ```
#[inline]
pub fn hypot<T: Real>(x: T, y: T) -> T {
    x.r_hypot(y)
}

/// Hyperbolic sine, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::sinh(0.0_f32), 0.0);
/// ```
#[inline]
pub fn sinh<T: Real>(x: T) -> T {
    x.r_sinh()
}

/// Hyperbolic cosine, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::cosh(0.0_f32), 1.0);
/// ```
#[inline]
pub fn cosh<T: Real>(x: T) -> T {
    x.r_cosh()
}

/// Hyperbolic tangent, in −1..=1, from `libm`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::tanh(0.0_f32), 0.0);
/// assert_eq!(scalar::tanh(100.0_f64), 1.0);
/// ```
#[inline]
pub fn tanh<T: Real>(x: T) -> T {
    x.r_tanh()
}

// ---------------------------------------------------------------------------------------------
// Rounding and sign.
// ---------------------------------------------------------------------------------------------

/// The largest integer ≤ `x`. Exact; equal to `libm::floor` bit for bit.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::floor(-1.5_f32), -2.0);
/// assert_eq!(scalar::floor(2.7_f64), 2.0);
/// ```
#[inline]
pub fn floor<T: Real>(x: T) -> T {
    x.r_floor()
}

/// The smallest integer ≥ `x`. Exact; equal to `libm::ceil` bit for bit (`ceil(−0.5) = −0`).
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::ceil(1.2_f32), 2.0);
/// assert!(scalar::ceil(-0.5_f64).is_sign_negative());
/// ```
#[inline]
pub fn ceil<T: Real>(x: T) -> T {
    x.r_ceil()
}

/// The nearest integer, ties away from zero. Exact; equal to `libm::round` bit for bit.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::round(2.5_f32), 3.0);
/// assert_eq!(scalar::round(-2.5_f64), -3.0);
/// ```
#[inline]
pub fn round<T: Real>(x: T) -> T {
    x.r_round()
}

/// The integer part of `x`, toward zero. Exact; equal to `libm::trunc` bit for bit.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::trunc(-1.7_f32), -1.0);
/// ```
#[inline]
pub fn trunc<T: Real>(x: T) -> T {
    x.r_trunc()
}

/// The fractional part, `x − trunc(x)`, with the sign of `x` (as `std`'s `fract`). Exact; NaN
/// for ±∞.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::fract(2.25_f32), 0.25);
/// assert_eq!(scalar::fract(-2.25_f64), -0.25);
/// ```
#[inline]
pub fn fract<T: Real>(x: T) -> T {
    x.r_fract()
}

/// The least non-negative remainder of `x / rhs`: `r = fmod(x, rhs)`, plus |rhs| if `r < 0`
/// (as `std`'s `rem_euclid`). The `fmod` is exact (`libm`); the addition can round up to
/// |rhs| for a tiny negative `r`. NaN for `rhs = 0` or infinite `x`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::rem_euclid(-1.0_f32, 4.0), 3.0);
/// assert_eq!(scalar::rem_euclid(7.0_f64, -4.0), 3.0);
/// ```
#[inline]
pub fn rem_euclid<T: Real>(x: T, rhs: T) -> T {
    x.r_rem_euclid(rhs)
}

/// The absolute value: the sign bit cleared (also of a NaN).
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::abs(-3.0_f32), 3.0);
/// assert!(scalar::abs(-0.0_f64).is_sign_positive());
/// ```
#[inline]
pub fn abs<T: Real>(x: T) -> T {
    x.r_abs()
}

/// The magnitude of `x` with the sign bit of `sign` (also of a zero or a NaN).
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::copysign(3.0_f32, -0.0), -3.0);
/// ```
#[inline]
pub fn copysign<T: Real>(x: T, sign: T) -> T {
    x.r_copysign(sign)
}

// ---------------------------------------------------------------------------------------------
// Comparison and interpolation.
// ---------------------------------------------------------------------------------------------

/// The smaller of `x` and `y` (IEEE 754 `minNum`): a NaN argument is ignored unless both are
/// NaN. Defined as `if x < y || y is NaN { x } else { y }`, so for equal values (also +0 and −0)
/// it returns `y`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::min(1.0_f32, 2.0), 1.0);
/// assert_eq!(scalar::min(f64::NAN, 2.0), 2.0);
/// ```
#[inline]
pub fn min<T: Real>(x: T, y: T) -> T {
    #[allow(clippy::eq_op, reason = "y != y is the NaN test")]
    let y_nan = y != y;
    if x < y || y_nan { x } else { y }
}

/// The larger of `x` and `y` (IEEE 754 `maxNum`): a NaN argument is ignored unless both are
/// NaN. Defined as `if x > y || y is NaN { x } else { y }`, so for equal values (also +0 and −0)
/// it returns `y`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::max(1.0_f32, 2.0), 2.0);
/// assert_eq!(scalar::max(2.0, f64::NAN), 2.0);
/// ```
#[inline]
pub fn max<T: Real>(x: T, y: T) -> T {
    #[allow(clippy::eq_op, reason = "y != y is the NaN test")]
    let y_nan = y != y;
    if x > y || y_nan { x } else { y }
}

/// `x` limited to `lo..=hi`, as two selects: `t = if x < lo { lo } else { x }`, then
/// `if t > hi { hi } else { t }`.
///
/// Never panics (unlike `f32::clamp`): for `lo > hi` the result is `hi`; a NaN `x` stays NaN; a
/// NaN bound is ignored.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::clamp(5.0_f32, 0.0, 1.0), 1.0);
/// assert_eq!(scalar::clamp(-5.0_f64, 0.0, 1.0), 0.0);
/// assert!(scalar::clamp(f32::NAN, 0.0, 1.0).is_nan());
/// assert_eq!(scalar::clamp(0.5_f32, 1.0, 0.0), 0.0);
/// ```
#[inline]
pub fn clamp<T: Real>(x: T, lo: T, hi: T) -> T {
    let t = if x < lo { lo } else { x };
    if t > hi { hi } else { t }
}

/// `clamp(x, 0, 1)`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::saturate(1.5_f32), 1.0);
/// assert_eq!(scalar::saturate(0.25_f64), 0.25);
/// ```
#[inline]
pub fn saturate<T: Real>(x: T) -> T {
    clamp(x, T::ZERO, T::ONE)
}

/// Linear interpolation from `a` (at `t = 0`) to `b` (at `t = 1`), exact at both ends.
///
/// Defined as `a + (b − a)·t` for `t < 0.5` and `b − (b − a)·(1 − t)` otherwise (both computed,
/// one selected): for finite `a` and `b` it returns exactly `a` at `t = 0`, exactly `b` at
/// `t = 1`, and `a` for every `t` when `a == b`. `t` is not clamped.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::lerp(0.1_f32, 0.7, 1.0), 0.7);
/// assert_eq!(scalar::lerp(2.0_f64, 4.0, 0.5), 3.0);
/// ```
#[inline]
pub fn lerp<T: Real>(a: T, b: T, t: T) -> T {
    a.r_lerp(b, t)
}

/// The `t` for which `lerp(a, b, t) = v`: `(v − a) / (b − a)`, or `None` for an empty range
/// (`a == b`).
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::inverse_lerp(2.0_f32, 4.0, 3.0), Some(0.5));
/// assert_eq!(scalar::inverse_lerp(1.0_f64, 1.0, 3.0), None);
/// ```
#[inline]
pub fn inverse_lerp<T: Real>(a: T, b: T, v: T) -> Option<T> {
    a.r_inverse_lerp(b, v)
}

/// `v` mapped from the range `from_a..from_b` to `to_a..to_b`:
/// `lerp(to_a, to_b, inverse_lerp(from_a, from_b, v)?)`; `None` for an empty source range.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::remap(5.0_f32, 0.0, 10.0, 100.0, 200.0), Some(150.0));
/// assert_eq!(scalar::remap(5.0_f64, 1.0, 1.0, 0.0, 1.0), None);
/// ```
#[inline]
pub fn remap<T: Real>(v: T, from_a: T, from_b: T, to_a: T, to_b: T) -> Option<T> {
    inverse_lerp(from_a, from_b, v).map(|t| lerp(to_a, to_b, t))
}

/// Hermite smooth step: 0 at or below `edge0`, 1 at or above `edge1`, `t²(3 − 2t)` between,
/// with `t = saturate((x − edge0) / (edge1 − edge0))`.
///
/// `edge0 > edge1` mirrors the curve. For `edge0 == edge1` it is a step: 0 below the edge, 1 at
/// and above it. A NaN `x` gives NaN.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::smoothstep(0.0_f32, 1.0, 0.5), 0.5);
/// assert_eq!(scalar::smoothstep(0.0_f64, 1.0, 2.0), 1.0);
/// assert_eq!(scalar::smoothstep(1.0_f32, 1.0, 1.0), 1.0);
/// ```
#[inline]
pub fn smoothstep<T: Real>(edge0: T, edge1: T, x: T) -> T {
    edge0.r_smoothstep(edge1, x)
}

/// The angle `x` wrapped into `−PI..=PI` (the constants of the type).
///
/// Values already in the range are returned unchanged; others become
/// `rem_euclid(x + PI, TAU) − PI`. NaN for ±∞ and NaN.
///
/// ```
/// use pragma_math::scalar::{self, Real};
/// assert_eq!(scalar::wrap_angle(1.0_f32), 1.0);
/// let w = scalar::wrap_angle(3.0 * f64::PI);
/// assert!((w.abs() - f64::PI).abs() < 1e-12);
/// ```
#[inline]
pub fn wrap_angle<T: Real>(x: T) -> T {
    x.r_wrap_angle()
}

/// Degrees to radians: `x · (π / 180)`, the constant and the single rounding of `std`'s
/// `to_radians`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::to_radians(180.0_f32), core::f32::consts::PI);
/// ```
#[inline]
pub fn to_radians<T: Real>(x: T) -> T {
    x.r_to_radians()
}

/// Radians to degrees: `x · (180 / π)`, the constant and the single rounding of `std`'s
/// `to_degrees`.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::to_degrees(core::f64::consts::PI), 180.0);
/// ```
#[inline]
pub fn to_degrees<T: Real>(x: T) -> T {
    x.r_to_degrees()
}

// ---------------------------------------------------------------------------------------------
// Verification helpers.
// ---------------------------------------------------------------------------------------------

/// `|a − b| ≤ max_abs_diff`. `false` if anything is NaN.
///
/// ```
/// use pragma_math::scalar;
/// assert!(scalar::abs_diff_eq(1.0_f32, 1.0 + 1e-7, 1e-6));
/// assert!(!scalar::abs_diff_eq(f64::NAN, f64::NAN, 1.0));
/// ```
#[inline]
pub fn abs_diff_eq<T: Real>(a: T, b: T, max_abs_diff: T) -> bool {
    a.r_abs_diff_eq(b, max_abs_diff)
}

/// The number of representable values between `a` and `b` (0 if equal; +0 and −0 are equal);
/// the maximum of the integer type if either is NaN. ±∞ count as the values after ±MAX.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::ulp_distance(1.0_f32, 1.0 + f32::EPSILON), 1);
/// assert_eq!(scalar::ulp_distance(-0.0_f64, 0.0), 0);
/// assert_eq!(scalar::ulp_distance(f32::NAN, 1.0), u32::MAX);
/// ```
#[inline]
pub fn ulp_distance<T: Real>(a: T, b: T) -> T::Bits {
    a.r_ulp_distance(b)
}

/// The bits of `x` with every NaN mapped to one canonical quiet NaN: the form to hash or
/// compare results by (DECISIONS #9, #24).
///
/// The NaN test is made on the integer bits (`bits & !sign > infinity_bits`), never by a float
/// comparison that an optimizer may fold.
///
/// ```
/// use pragma_math::scalar;
/// assert_eq!(scalar::canonical_bits(1.0_f32), 0x3f80_0000);
/// assert_eq!(scalar::canonical_bits(-f64::NAN), scalar::canonical_bits(f64::NAN));
/// ```
#[inline]
pub fn canonical_bits<T: Real>(x: T) -> T::Bits {
    x.r_canonical_bits()
}
