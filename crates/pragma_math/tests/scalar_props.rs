//! Property tests of the scalar layer: exactness against `libm` for `f64` (the `f32` side is
//! exhaustive, `tests/exhaustive.rs`), accuracy of the `f32` functions against an `f64`
//! reference, and the documented edge cases (DECISIONS #13, #17, #22).

#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test code: the library's no-panic lints do not apply to the harness"
)]

use pragma_math::scalar;
use proptest::prelude::*;

/// Any `f64` bit pattern: subnormals, infinities and NaNs included.
fn any_f64() -> impl Strategy<Value = f64> {
    any::<u64>().prop_map(f64::from_bits)
}

/// Any `f32` bit pattern.
fn any_f32() -> impl Strategy<Value = f32> {
    any::<u32>().prop_map(f32::from_bits)
}

/// Mostly ordinary values, sometimes raw bits.
fn mixed_f32() -> impl Strategy<Value = f32> {
    prop_oneof![3 => -1e4f32..1e4, 1 => any_f32()]
}

/// Equal results: the same bits, or both NaN.
fn same64(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn same32(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// The distance in `f32` ULPs between `got` and the `f64` reference rounded to `f32`.
fn ulps(got: f32, reference: f64) -> u32 {
    let r = reference as f32;
    if got.is_nan() && r.is_nan() {
        0
    } else {
        scalar::ulp_distance(got, r)
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    // -- f64 exact operations equal libm (DECISIONS #22, rule 1) --------------------------------

    #[test]
    fn f64_roundings_equal_libm(x in any_f64()) {
        prop_assert!(same64(scalar::floor(x), libm::floor(x)));
        prop_assert!(same64(scalar::ceil(x), libm::ceil(x)));
        prop_assert!(same64(scalar::trunc(x), libm::trunc(x)));
        prop_assert!(same64(scalar::round(x), libm::round(x)));
    }

    #[test]
    fn f64_roundings_equal_libm_near_integers(k in -1i64 << 53..1i64 << 53, d in -2i64..=2) {
        let x = f64::from_bits((k as f64).to_bits().wrapping_add_signed(d));
        let h = k as f64 + 0.5;
        for v in [x, h, -h] {
            prop_assert!(same64(scalar::floor(v), libm::floor(v)));
            prop_assert!(same64(scalar::ceil(v), libm::ceil(v)));
            prop_assert!(same64(scalar::trunc(v), libm::trunc(v)));
            prop_assert!(same64(scalar::round(v), libm::round(v)));
        }
    }

    #[test]
    fn f64_bit_operations_equal_libm(x in any_f64(), y in any_f64()) {
        prop_assert_eq!(scalar::abs(x).to_bits(), libm::fabs(x).to_bits());
        prop_assert_eq!(scalar::copysign(x, y).to_bits(), libm::copysign(x, y).to_bits());
    }

    #[test]
    fn f64_sqrt_equals_libm(x in any_f64()) {
        prop_assert!(same64(scalar::sqrt(x), libm::sqrt(x)));
    }

    // -- Consistency of the trig forms ---------------------------------------------------------

    #[test]
    fn sin_cos_equals_sin_and_cos(x in any_f32(), y in any_f64()) {
        let (s, c) = scalar::sin_cos(x);
        prop_assert!(same32(s, scalar::sin(x)) && same32(c, scalar::cos(x)));
        let (s, c) = scalar::sin_cos(y);
        prop_assert!(same64(s, scalar::sin(y)) && same64(c, scalar::cos(y)));
    }

    #[test]
    fn sin_cos_slice_equals_sin_cos(xs in prop::collection::vec(mixed_f32(), 0..64)) {
        let mut s = vec![0.0; xs.len()];
        let mut c = vec![0.0; xs.len()];
        prop_assert_eq!(scalar::sin_cos_slice(&xs, &mut s, &mut c), Some(()));
        for (i, &x) in xs.iter().enumerate() {
            let (s1, c1) = scalar::sin_cos(x);
            prop_assert!(same32(s[i], s1) && same32(c[i], c1));
        }
        let ys: Vec<f64> = xs.iter().map(|&x| f64::from(x) * 1e3).collect();
        let mut s = vec![0.0; ys.len()];
        let mut c = vec![0.0; ys.len()];
        prop_assert_eq!(scalar::sin_cos_slice(&ys, &mut s, &mut c), Some(()));
        for (i, &y) in ys.iter().enumerate() {
            let (s1, c1) = scalar::sin_cos(y);
            prop_assert!(same64(s[i], s1) && same64(c[i], c1));
        }
    }

    #[test]
    fn sin_cos_slice_rejects_mismatched_lengths(n in 1usize..16) {
        let x = vec![1.0f32; n];
        let mut s = vec![7.0f32; n - 1];
        let mut c = vec![7.0f32; n];
        prop_assert_eq!(scalar::sin_cos_slice(&x, &mut s, &mut c), None);
        prop_assert!(s.iter().chain(&c).all(|&v| v == 7.0));
    }

    // -- Accuracy of f32 against an f64 reference (ULPs of the f32 result) ---------------------

    #[test]
    fn f32_trig_is_within_one_ulp(x in -1e6f32..1e6) {
        let xd = f64::from(x);
        prop_assert!(ulps(scalar::sin(x), libm::sin(xd)) <= 1);
        prop_assert!(ulps(scalar::cos(x), libm::cos(xd)) <= 1);
        prop_assert!(ulps(scalar::tan(x), libm::tan(xd)) <= 1);
    }

    #[test]
    fn f32_inverse_trig_is_within_one_ulp(x in -1.0f32..=1.0, y in -1e3f32..1e3) {
        let (xd, yd) = (f64::from(x), f64::from(y));
        prop_assert!(ulps(scalar::asin(x), libm::asin(xd)) <= 1);
        prop_assert!(ulps(scalar::acos(x), libm::acos(xd)) <= 1);
        prop_assert!(ulps(scalar::atan(y), libm::atan(yd)) <= 1);
        prop_assert!(ulps(scalar::atan2(x, y), libm::atan2(xd, yd)) <= 2);
    }

    #[test]
    fn f32_exp_log_are_within_one_ulp(x in -80.0f32..80.0, p in 1e-30f32..1e30) {
        let (xd, pd) = (f64::from(x), f64::from(p));
        prop_assert!(ulps(scalar::exp(x), libm::exp(xd)) <= 1);
        prop_assert!(ulps(scalar::exp2(x), libm::exp2(xd)) <= 1);
        prop_assert!(ulps(scalar::exp_m1(x), libm::expm1(xd)) <= 1);
        prop_assert!(ulps(scalar::ln(p), libm::log(pd)) <= 1);
        prop_assert!(ulps(scalar::ln_1p(p), libm::log1p(pd)) <= 1);
        prop_assert!(ulps(scalar::log2(p), libm::log2(pd)) <= 1);
        prop_assert!(ulps(scalar::log10(p), libm::log10(pd)) <= 1);
    }

    #[test]
    fn f32_roots_and_hyperbolics_are_within_two_ulps(x in -80.0f32..80.0, y in -1e18f32..1e18) {
        let (xd, yd) = (f64::from(x), f64::from(y));
        prop_assert!(ulps(scalar::cbrt(y), libm::cbrt(yd)) <= 1);
        prop_assert!(ulps(scalar::hypot(x, y), libm::hypot(xd, yd)) <= 1);
        prop_assert!(ulps(scalar::sinh(x), libm::sinh(xd)) <= 2);
        prop_assert!(ulps(scalar::cosh(x), libm::cosh(xd)) <= 2);
        prop_assert!(ulps(scalar::tanh(x), libm::tanh(xd)) <= 2);
    }

    #[test]
    fn f32_pow_is_within_one_ulp(x in 1e-3f32..1e3, y in -10.0f32..10.0) {
        prop_assert!(ulps(scalar::pow(x, y), libm::pow(f64::from(x), f64::from(y))) <= 1);
    }

    #[test]
    fn powi_follows_pow_closely(x in 0.5f64..2.0, n in -40i32..=40) {
        // Every multiplication rounds once, by half an epsilon at most, but a square doubles the
        // error of its base: together |n| − 1 roundings, as if multiplied one by one. The
        // reciprocal adds one, `libm` two, and one is for the terms of higher order.
        let bound = f64::from(n.abs() + 3) * 0.5 * f64::EPSILON;
        let got = scalar::powi(x, n);
        let want = libm::pow(x, f64::from(n));
        prop_assert!((got - want).abs() <= want.abs() * bound, "{} {}", got, want);
        prop_assert_eq!(scalar::powi(x, 0), 1.0);
        prop_assert_eq!(scalar::powi(x, 1), x);
        prop_assert_eq!(scalar::powi(x, 2), x * x);
        prop_assert_eq!(scalar::powi(x, -1), 1.0 / x);
    }

    // -- Rounding, sign, remainders ------------------------------------------------------------

    #[test]
    fn fract_is_x_minus_trunc(x in any_f32()) {
        prop_assert!(same32(scalar::fract(x), x - scalar::trunc(x)));
        if x.is_finite() {
            prop_assert!(scalar::fract(x).abs() < 1.0);
        }
    }

    #[test]
    fn rem_euclid_is_in_range_and_equals_std(x in mixed_f32(), y in mixed_f32()) {
        let r = scalar::rem_euclid(x, y);
        prop_assert!(same32(r, x.rem_euclid(y)));
        if x.is_finite() && y.is_finite() && y != 0.0 {
            prop_assert!(r >= 0.0 && r <= y.abs(), "{} {} {}", x, y, r);
        }
    }

    // -- Comparison and interpolation ----------------------------------------------------------

    #[test]
    fn min_max_ignore_one_nan_and_order(x in mixed_f32(), y in mixed_f32()) {
        let (lo, hi) = (scalar::min(x, y), scalar::max(x, y));
        if x.is_nan() && y.is_nan() {
            prop_assert!(lo.is_nan() && hi.is_nan());
        } else if x.is_nan() {
            prop_assert!(lo.to_bits() == y.to_bits() && hi.to_bits() == y.to_bits());
        } else if y.is_nan() {
            prop_assert!(lo.to_bits() == x.to_bits() && hi.to_bits() == x.to_bits());
        } else {
            prop_assert!(lo <= hi && (lo == x || lo == y) && (hi == x || hi == y));
            prop_assert_eq!(lo, x.min(y));
            prop_assert_eq!(hi, x.max(y));
        }
    }

    #[test]
    fn clamp_never_panics_and_keeps_its_documented_rules(
        x in mixed_f32(), a in mixed_f32(), b in mixed_f32()
    ) {
        let c = scalar::clamp(x, a, b);
        if x.is_nan() {
            prop_assert!(c.is_nan());
        } else if a <= b {
            prop_assert!(a <= c && c <= b);
        } else if a > b {
            // An inverted range gives `hi` once `x` reaches either bound.
            let t = if x < a { a } else { x };
            prop_assert_eq!(c.to_bits(), if t > b { b } else { t }.to_bits());
        }
        prop_assert!(same32(scalar::saturate(x), scalar::clamp(x, 0.0, 1.0)));
    }

    #[test]
    fn lerp_is_exact_at_both_ends(a in -1e6f64..1e6, b in -1e6f64..1e6, t in -2.0f64..2.0) {
        prop_assert_eq!(scalar::lerp(a, b, 0.0), a);
        prop_assert_eq!(scalar::lerp(a, b, 1.0), b);
        prop_assert_eq!(scalar::lerp(a, a, t), a);
        let v = scalar::lerp(a, b, t);
        prop_assert!((v - (a + (b - a) * t)).abs() <= 1e-9 * (a.abs() + b.abs() + 1.0));
    }

    #[test]
    fn inverse_lerp_inverts_lerp(a in -1e3f64..1e3, b in -1e3f64..1e3, t in 0.0f64..1.0) {
        prop_assume!((b - a).abs() > 1e-3);
        let back = scalar::inverse_lerp(a, b, scalar::lerp(a, b, t)).unwrap();
        prop_assert!((back - t).abs() < 1e-9);
        prop_assert_eq!(scalar::inverse_lerp(a, a, t), None);
        prop_assert_eq!(scalar::remap(t, a, a, 0.0, 1.0), None);
        let r = scalar::remap(a, a, b, 10.0, 20.0).unwrap();
        prop_assert_eq!(r, 10.0);
    }

    #[test]
    fn smoothstep_is_monotone_in_unit_range(e0 in -1e3f32..1e3, w in 1e-3f32..1e3, x in mixed_f32(), d in 0.0f32..1.0) {
        let e1 = e0 + w;
        let s = scalar::smoothstep(e0, e1, x);
        if x.is_nan() {
            prop_assert!(s.is_nan());
        } else {
            prop_assert!((0.0..=1.0).contains(&s));
            prop_assert!(scalar::smoothstep(e0, e1, x + d * w) >= s || x + d * w == x);
        }
        prop_assert_eq!(scalar::smoothstep(e0, e1, e0), 0.0);
        prop_assert_eq!(scalar::smoothstep(e0, e1, e1), 1.0);
        prop_assert_eq!(scalar::smoothstep(e0, e0, e0), 1.0);
    }

    #[test]
    fn wrap_angle_lands_in_range(x in -1e6f64..1e6) {
        let w = scalar::wrap_angle(x);
        let pi = core::f64::consts::PI;
        prop_assert!((-pi..=pi).contains(&w), "{} -> {}", x, w);
        if (-pi..=pi).contains(&x) {
            prop_assert_eq!(w, x);
        }
        // The same angle: sin and cos agree to the reduction's rounding.
        let tol = 1e-15 * x.abs().max(1.0) * 8.0;
        prop_assert!((libm::sin(w) - libm::sin(x)).abs() <= tol);
        prop_assert!((libm::cos(w) - libm::cos(x)).abs() <= tol);
    }

    #[test]
    fn degree_conversions_equal_std(x in any_f32(), y in any_f64()) {
        prop_assert!(same32(scalar::to_radians(x), x.to_radians()));
        prop_assert!(same32(scalar::to_degrees(x), x.to_degrees()));
        prop_assert!(same64(scalar::to_radians(y), y.to_radians()));
        prop_assert!(same64(scalar::to_degrees(y), y.to_degrees()));
    }

    // -- Verification helpers ------------------------------------------------------------------

    #[test]
    fn ulp_distance_is_a_metric(a in any_f32(), b in any_f32(), c in any_f32()) {
        let (ab, ba) = (scalar::ulp_distance(a, b), scalar::ulp_distance(b, a));
        prop_assert_eq!(ab, ba);
        if a.is_nan() || b.is_nan() {
            prop_assert_eq!(ab, u32::MAX);
        } else {
            prop_assert_eq!(ab == 0, a == b);
            if !c.is_nan() {
                let (ac, cb) = (scalar::ulp_distance(a, c), scalar::ulp_distance(c, b));
                prop_assert!(u64::from(ab) <= u64::from(ac) + u64::from(cb));
            }
            if a.is_finite() && a != f32::MAX {
                prop_assert_eq!(scalar::ulp_distance(a, a.next_up()), 1);
            }
        }
    }

    #[test]
    fn canonical_bits_maps_every_nan_to_one_pattern(x in any_f32(), y in any_f64()) {
        let c = scalar::canonical_bits(x);
        if x.is_nan() {
            prop_assert_eq!(c, 0x7fc0_0000);
        } else {
            prop_assert_eq!(c, x.to_bits());
        }
        let c = scalar::canonical_bits(y);
        if y.is_nan() {
            prop_assert_eq!(c, 0x7ff8_0000_0000_0000);
        } else {
            prop_assert_eq!(c, y.to_bits());
        }
    }

    #[test]
    fn abs_diff_eq_matches_its_definition(a in mixed_f32(), b in mixed_f32(), e in 0.0f32..10.0) {
        prop_assert_eq!(scalar::abs_diff_eq(a, b, e), (a - b).abs() <= e);
    }
}

#[test]
fn special_values() {
    assert!(scalar::sin(-0.0f32).is_sign_negative());
    assert!(scalar::sin(-0.0f64).is_sign_negative());
    assert!(scalar::sqrt(-0.0f32).is_sign_negative());
    assert!(scalar::sin(f32::INFINITY).is_nan());
    assert!(scalar::cos(f32::NAN).is_nan());
    assert_eq!(scalar::sin(1e30f32), libm::sinf(1e30));
    assert_eq!(scalar::floor(-0.0f32).to_bits(), (-0.0f32).to_bits());
    assert_eq!(scalar::round(-0.4f32).to_bits(), (-0.0f32).to_bits());
    assert_eq!(scalar::powi(0.0f32, -1), f32::INFINITY);
    assert_eq!(scalar::powi(-2.0f64, 3), -8.0);
    assert!(scalar::wrap_angle(f32::INFINITY).is_nan());
    assert!(scalar::rem_euclid(1.0f32, 0.0).is_nan());
    assert_eq!(scalar::clamp(2.0f32, f32::NAN, 1.0), 1.0);
    assert_eq!(scalar::ulp_distance(f64::MAX, f64::INFINITY), 1);
}
