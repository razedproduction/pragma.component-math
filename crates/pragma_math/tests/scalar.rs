//! Properties of the scalar layer: accuracy against the platform's f64 functions, contract edge
//! cases (no panics, NaN rules) and identities.

#![allow(
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test harness: the no-panic rules are for the library"
)]

use pragma_math::scalar;
use proptest::prelude::*;

/// Max error in ULPs of the f32 functions against the correctly rounded-ish f64 reference.
/// musl-derived f32 functions are within 1 ULP; 2 leaves room for the reference's own rounding.
const F32_MAX_ULPS: u64 = 2;

fn ulps_f32(actual: f32, reference: f64) -> u64 {
    scalar::ulp_distance(actual, reference as f32).unwrap_or(u64::MAX)
}

proptest! {
    #[test]
    fn f32_trig_accuracy(x in -1.0e4_f32..1.0e4) {
        prop_assert!(ulps_f32(scalar::sin(x), f64::from(x).sin()) <= F32_MAX_ULPS);
        prop_assert!(ulps_f32(scalar::cos(x), f64::from(x).cos()) <= F32_MAX_ULPS);
        let (s, c) = scalar::sin_cos(x);
        prop_assert!(ulps_f32(s, f64::from(x).sin()) <= F32_MAX_ULPS);
        prop_assert!(ulps_f32(c, f64::from(x).cos()) <= F32_MAX_ULPS);
    }

    #[test]
    fn f32_exp_log_accuracy(x in 1.0e-3_f32..80.0) {
        prop_assert!(ulps_f32(scalar::exp(x), f64::from(x).exp()) <= F32_MAX_ULPS);
        prop_assert!(ulps_f32(scalar::ln(x), f64::from(x).ln()) <= F32_MAX_ULPS);
        prop_assert!(ulps_f32(scalar::sqrt(x), f64::from(x).sqrt()) <= 1);
    }

    #[test]
    fn f32_atan2_accuracy(y in -1.0e3_f32..1.0e3, x in -1.0e3_f32..1.0e3) {
        prop_assert!(ulps_f32(scalar::atan2(y, x), f64::from(y).atan2(f64::from(x))) <= F32_MAX_ULPS);
    }

    #[test]
    fn sqrt_is_correctly_rounded(bits in any::<u32>()) {
        // IEEE sqrt is correctly rounded on every platform, so it must equal std's bit for bit.
        // NaN results are only compared as NaN: payloads are outside the contract, and LLVM
        // rewrites NaN checks around std's (transparent) `llvm.sqrt` differently in release.
        let x = f32::from_bits(bits);
        let (ours, reference) = (scalar::sqrt(x), x.sqrt());
        if reference.is_nan() {
            prop_assert!(ours.is_nan());
        } else {
            prop_assert_eq!(ours.to_bits(), reference.to_bits());
        }
    }

    #[test]
    fn lerp_is_exact_at_ends(a in -1.0e6_f64..1.0e6, b in -1.0e6_f64..1.0e6) {
        prop_assert_eq!(scalar::lerp(a, b, 0.0), a);
        prop_assert_eq!(scalar::lerp(a, b, 1.0), b);
    }

    #[test]
    fn clamp_never_panics_and_stays_in_range(x in any::<f32>(), lo in any::<f32>(), hi in any::<f32>()) {
        let c = scalar::clamp(x, lo, hi);
        if !x.is_nan() && lo <= hi {
            prop_assert!(c >= lo && c <= hi);
        }
    }

    #[test]
    fn wrap_angle_range(a in -1.0e5_f64..1.0e5) {
        let w = scalar::wrap_angle(a);
        prop_assert!((-core::f64::consts::PI..core::f64::consts::PI).contains(&w));
        // Same direction.
        prop_assert!((scalar::sin(w) - scalar::sin(a)).abs() < 1e-9);
        prop_assert!((scalar::cos(w) - scalar::cos(a)).abs() < 1e-9);
    }

    #[test]
    fn ulp_distance_is_symmetric(a in any::<f64>(), b in any::<f64>()) {
        prop_assert_eq!(scalar::ulp_distance(a, b), scalar::ulp_distance(b, a));
    }
}

#[test]
fn edge_cases() {
    assert!(scalar::clamp(f32::NAN, 0.0, 1.0).is_nan());
    assert_eq!(scalar::min(f32::NAN, 1.0), 1.0);
    assert_eq!(scalar::max(2.0, f64::NAN), 2.0);
    assert_eq!(scalar::inverse_lerp(1.0_f32, 1.0, 5.0), None);
    assert_eq!(scalar::smoothstep(1.0_f32, 1.0, 0.5), 0.0);
    assert_eq!(scalar::smoothstep(1.0_f32, 1.0, 1.0), 1.0);
    assert_eq!(scalar::round(2.5_f32), 3.0);
    assert_eq!(scalar::round(-2.5_f64), -3.0);
    assert!(scalar::wrap_angle(f32::INFINITY).is_nan());
    assert_eq!(scalar::ulp_distance(f32::MAX, f32::INFINITY), Some(1));
    assert_eq!(
        scalar::ulp_distance(-f32::from_bits(1), f32::from_bits(1)),
        Some(2)
    );
    assert_eq!(scalar::to_degrees(core::f64::consts::PI), 180.0);
}
