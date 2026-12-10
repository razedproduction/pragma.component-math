//! The own `f32` `sin`/`cos` kernel (DECISIONS #22, rule 2).
//!
//! Reduction by π/2 in `f64` with musl's two-part constant (25 + 53 bits), musl's `f64`
//! polynomial kernels `__sindf`/`__cosdf`, one rounding to `f32`. This is the medium-size path of
//! the pinned `libm`'s `sinf`/`cosf` without their special cases for small arguments, so it is
//! branch-free and vectorizes. It is used for |x| < 2^20; larger arguments, ±∞ and NaN go to
//! `libm`. The constants are copied, digit for digit, from `libm` 0.2.16
//! (`src/math/{rem_pio2f,k_sinf,k_cosf}.rs`, origin FreeBSD msun, © Sun Microsystems, "permission
//! to use, copy, modify, and distribute this software is freely granted").
//!
//! The exhaustive test `tests/exhaustive.rs` compares the result with `libm::sinf`/`libm::cosf`
//! on every `f32` and pins the complete list of inputs where they differ.

// The constants are kept as `libm` writes them, so that they can be compared by eye.
#![allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    reason = "constants copied digit for digit from libm"
)]

/// `1.5 · 2^52`: adding and subtracting it rounds an `f64` of magnitude < 2^51 to an integer.
const TOINT: f64 = 1.5 / f64::EPSILON;
/// 2/π.
const INV_PIO2: f64 = 6.366_197_723_675_813_824_33e-1;
/// The first 25 bits of π/2.
const PIO2_1: f64 = 1.570_796_310_901_641_845_70e0;
/// π/2 − `PIO2_1`.
const PIO2_1T: f64 = 1.589_325_477_352_819_669_16e-8;

// |sin(x)/x - s(x)| < 2**-37.5 (~[-4.89e-12, 4.824e-12]).
const S1: f64 = -0.166_666_666_416_265_235_595;
const S2: f64 = 0.008_333_329_385_889_463_175_6;
const S3: f64 = -0.000_198_393_348_360_966_317_347;
const S4: f64 = 0.000_002_718_311_493_989_821_906_4;

// |cos(x) - c(x)| < 2**-34.1 (~[-5.37e-11, 5.295e-11]).
const C0: f64 = -0.499_999_997_251_031_003_120;
const C1: f64 = 0.041_666_623_323_739_063_189_4;
const C2: f64 = -0.001_388_676_377_460_992_946_92;
const C3: f64 = 0.000_024_390_448_796_277_409_065_4;

/// The bits of 2^20: the kernel is used below it.
const KERNEL_LIMIT_BITS: u32 = 0x4980_0000;

/// musl's `__sindf`, without the final rounding.
#[inline(always)]
fn sindf(x: f64) -> f64 {
    let z = x * x;
    let w = z * z;
    let r = S3 + z * S4;
    let s = z * x;
    (x + s * (S1 + z * S2)) + s * w * r
}

/// musl's `__cosdf`, without the final rounding.
#[inline(always)]
fn cosdf(x: f64) -> f64 {
    let z = x * x;
    let w = z * z;
    let r = C2 + z * C3;
    ((1.0 + z * C0) + w * C1) + (w * z) * r
}

/// `true` if the kernel is used for `x` (|x| < 2^20); `false` for larger values, ±∞ and NaN.
#[inline(always)]
pub(crate) fn in_kernel_range(x: f32) -> bool {
    x.to_bits() & 0x7fff_ffff < KERNEL_LIMIT_BITS
}

/// `(sin x, cos x)` by the kernel. Meaningful only where [`in_kernel_range`] holds; elsewhere it
/// returns some value without panicking (the callers replace it with `libm`'s).
#[inline(always)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the one rounding of the f64 kernel to f32 is the algorithm"
)]
pub(crate) fn kernel(x: f32) -> (f32, f32) {
    let xd = f64::from(x);
    // A specialized rint(): the integer n = rint(x · 2/π) ends up in the low mantissa bits of
    // `t`, so `n mod 4` is read from the bits without a float-to-int conversion.
    let t = xd * INV_PIO2 + TOINT;
    let quadrant = t.to_bits() & 3;
    let n = t - TOINT;
    let y = xd - n * PIO2_1 - n * PIO2_1T;
    let s = sindf(y);
    let c = cosdf(y);
    // Quadrant 0: (s, c), 1: (c, −s), 2: (−s, −c), 3: (−c, s). `sindf` is odd, so
    // `sindf(−y) = −sindf(y)` exactly, as in musl's `__sindf(-y)`.
    let swap = quadrant & 1 != 0;
    let neg_sin = quadrant & 2 != 0;
    let neg_cos = (quadrant ^ (quadrant >> 1)) & 1 != 0;
    let sin = if swap { c } else { s };
    let cos = if swap { s } else { c };
    let sin = if neg_sin { -sin } else { sin };
    let cos = if neg_cos { -cos } else { cos };
    // sin(±0) = ±0: for x = −0 the polynomial sums −0 and +0 to +0 (musl returns x itself for
    // |x| < 2^-12, the polynomial's value there in every other case).
    let sin = if x == 0.0 { xd } else { sin };
    (sin as f32, cos as f32)
}

/// `sin x`: the kernel below 2^20, `libm` elsewhere.
#[inline]
pub(crate) fn sin(x: f32) -> f32 {
    if in_kernel_range(x) {
        kernel(x).0
    } else {
        libm::sinf(x)
    }
}

/// `cos x`: the kernel below 2^20, `libm` elsewhere.
#[inline]
pub(crate) fn cos(x: f32) -> f32 {
    if in_kernel_range(x) {
        kernel(x).1
    } else {
        libm::cosf(x)
    }
}

/// `(sin x, cos x)`, bit-identical to `(sin(x), cos(x))`.
#[inline]
pub(crate) fn sin_cos(x: f32) -> (f32, f32) {
    if in_kernel_range(x) {
        kernel(x)
    } else {
        (libm::sinf(x), libm::cosf(x))
    }
}

/// The batch form: the kernel over every element first (a branch-free loop that vectorizes),
/// then `libm` for the few elements outside the kernel's range.
#[inline]
pub(crate) fn sin_cos_slice(x: &[f32], sin_out: &mut [f32], cos_out: &mut [f32]) -> Option<()> {
    if x.len() != sin_out.len() || x.len() != cos_out.len() {
        return None;
    }
    for ((&v, s), c) in x.iter().zip(sin_out.iter_mut()).zip(cos_out.iter_mut()) {
        (*s, *c) = kernel(v);
    }
    for ((&v, s), c) in x.iter().zip(sin_out.iter_mut()).zip(cos_out.iter_mut()) {
        if !in_kernel_range(v) {
            *s = libm::sinf(v);
            *c = libm::cosf(v);
        }
    }
    Some(())
}
