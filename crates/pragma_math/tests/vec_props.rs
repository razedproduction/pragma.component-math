//! Property tests of the vectors and rectangles: component-wise agreement with the scalar
//! operations, algebraic identities, conversions and byte round trips, and `Rect` queries
//! against brute-force oracles (DECISIONS #13, #14, #17, #18, #29).

#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test code: the library's no-panic lints do not apply to the harness"
)]

use pragma_math::scalar;
use pragma_math::{
    BVec2, BVec3, BVec4, DRect, DVec2, DVec3, DVec4, IVec2, IVec3, IVec4, Rect, UVec2, UVec3,
    UVec4, Vec2, Vec3, Vec4,
};
use proptest::prelude::*;

/// Equal results: the same bits, or both NaN.
fn same32(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}
fn same64(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn any_f32() -> impl Strategy<Value = f32> {
    prop_oneof![3 => -1e3f32..1e3, 1 => any::<u32>().prop_map(f32::from_bits)]
}
fn any_f64() -> impl Strategy<Value = f64> {
    prop_oneof![3 => -1e3f64..1e3, 1 => any::<u64>().prop_map(f64::from_bits)]
}
fn ordinary_f32() -> impl Strategy<Value = f32> {
    -1e3f32..1e3
}
fn ordinary_f64() -> impl Strategy<Value = f64> {
    -1e3f64..1e3
}

/// The property tests that every float vector type shares, one module per type.
macro_rules! float_props {
    ($m:ident, $V:ident, $T:ident, $N:literal, $any:ident, $ordinary:ident, $same:ident, $eps:expr,
     ivec: $IV:ident $as_i:ident $try_i:ident, uvec: $UV:ident $as_u:ident $try_u:ident) => {
        mod $m {
            use super::*;

            fn any_v() -> impl Strategy<Value = $V> {
                prop::array::uniform::<_, $N>($any()).prop_map($V::from_array)
            }
            fn ordinary_v() -> impl Strategy<Value = $V> {
                prop::array::uniform::<_, $N>($ordinary()).prop_map($V::from_array)
            }
            fn all_same(a: $V, b: [$T; $N]) -> bool {
                a.to_array().iter().zip(b).all(|(&x, y)| $same(x, y))
            }

            proptest! {
                #![proptest_config(ProptestConfig::with_cases(1024))]

                #[test]
                fn operators_are_component_wise(a in any_v(), b in any_v(), s in $any()) {
                    let (aa, ba) = (a.to_array(), b.to_array());
                    prop_assert!(all_same(a + b, core::array::from_fn(|i| aa[i] + ba[i])));
                    prop_assert!(all_same(a - b, core::array::from_fn(|i| aa[i] - ba[i])));
                    prop_assert!(all_same(a * b, core::array::from_fn(|i| aa[i] * ba[i])));
                    prop_assert!(all_same(a / b, core::array::from_fn(|i| aa[i] / ba[i])));
                    prop_assert!(all_same(a * s, core::array::from_fn(|i| aa[i] * s)));
                    prop_assert!(all_same(s - a, core::array::from_fn(|i| s - aa[i])));
                    prop_assert!(all_same(s / a, core::array::from_fn(|i| s / aa[i])));
                    prop_assert!(all_same(-a, core::array::from_fn(|i| -aa[i])));
                    let mut r = a;
                    r += b;
                    r *= s;
                    prop_assert!(all_same(r, ((a + b) * s).to_array()));
                }

                #[test]
                fn functions_are_component_wise(a in any_v(), b in any_v(), c in any_v(), t in $any()) {
                    let (aa, ba, ca) = (a.to_array(), b.to_array(), c.to_array());
                    prop_assert!(all_same(a.min(b), core::array::from_fn(|i| scalar::min(aa[i], ba[i]))));
                    prop_assert!(all_same(a.max(b), core::array::from_fn(|i| scalar::max(aa[i], ba[i]))));
                    prop_assert!(all_same(a.clamp(b, c), core::array::from_fn(|i| scalar::clamp(aa[i], ba[i], ca[i]))));
                    prop_assert!(all_same(a.lerp(b, t), core::array::from_fn(|i| scalar::lerp(aa[i], ba[i], t))));
                    prop_assert!(all_same(a.abs(), aa.map(scalar::abs)));
                    prop_assert!(all_same(a.floor(), aa.map(scalar::floor)));
                    prop_assert!(all_same(a.ceil(), aa.map(scalar::ceil)));
                    prop_assert!(all_same(a.round(), aa.map(scalar::round)));
                    prop_assert!(all_same(a.trunc(), aa.map(scalar::trunc)));
                    prop_assert!(all_same(a.fract(), aa.map(scalar::fract)));
                    let mask = a.cmplt(b);
                    let sel = $V::select(mask, a, b);
                    for i in 0..$N {
                        prop_assert_eq!(mask.get(i), Some(aa[i] < ba[i]));
                        let want = if aa[i] < ba[i] { aa[i] } else { ba[i] };
                        prop_assert!($same(sel.get(i).unwrap(), want));
                        prop_assert_eq!(a.cmpge(b).get(i), Some(aa[i] >= ba[i]));
                        prop_assert_eq!(a.is_nan_mask().get(i), Some(aa[i].is_nan()));
                    }
                    prop_assert_eq!(a.is_nan(), aa.iter().any(|x| x.is_nan()));
                    prop_assert_eq!(a.is_finite(), aa.iter().all(|x| x.is_finite()));
                }

                #[test]
                fn reductions_run_in_field_order(a in any_v(), b in any_v()) {
                    let (aa, ba) = (a.to_array(), b.to_array());
                    let mut dot = aa[0] * ba[0];
                    let mut sum = aa[0];
                    let mut lo = aa[0];
                    for i in 1..$N {
                        dot += aa[i] * ba[i];
                        sum += aa[i];
                        lo = scalar::min(lo, aa[i]);
                    }
                    prop_assert!($same(a.dot(b), dot));
                    prop_assert!($same(b.dot(a), dot));
                    prop_assert!($same(a.element_sum(), sum));
                    prop_assert!($same(a.min_element(), lo));
                    prop_assert!($same(a.length(), scalar::sqrt(a.dot(a))));
                }

                #[test]
                fn normalization(a in ordinary_v()) {
                    match a.try_normalize() {
                        Some(n) => {
                            prop_assert!((n.length() - 1.0).abs() < $eps);
                            prop_assert!(n.is_normalized());
                            prop_assert_eq!(a.normalize_or_zero(), n);
                        }
                        None => {
                            prop_assert_eq!(a.length(), 0.0);
                            prop_assert_eq!(a.normalize_or($V::X), $V::X);
                        }
                    }
                    prop_assert_eq!($V::ZERO.try_normalize(), None);
                    prop_assert_eq!($V::NAN.try_normalize(), None);
                    prop_assert_eq!(($V::X * $T::MAX).try_normalize(), None);
                }

                #[test]
                fn projection_and_reflection(a in ordinary_v(), b in ordinary_v()) {
                    let scale = 1.0 + a.length() * (1.0 + b.length());
                    let sum = a.project_onto(b) + a.reject_from(b);
                    prop_assert!(sum.abs_diff_eq(a, $eps * scale), "{:?} {:?}", sum, a);
                    if b.length_squared() > 1e-3 {
                        prop_assert!(a.reject_from(b).dot(b).abs() <= $eps * scale * b.length());
                        let nb = b.normalize_or_zero();
                        let r = a.reflect(nb);
                        prop_assert!((r.length() - a.length()).abs() <= $eps * scale);
                        prop_assert!(r.reflect(nb).abs_diff_eq(a, $eps * scale));
                    }
                    prop_assert_eq!(a.project_onto($V::ZERO), $V::ZERO);
                    prop_assert_eq!(a.reject_from($V::ZERO), a);
                }

                #[test]
                fn lerp_is_exact_at_the_ends(a in ordinary_v(), b in ordinary_v()) {
                    prop_assert_eq!(a.lerp(b, 0.0), a);
                    prop_assert_eq!(a.lerp(b, 1.0), b);
                    prop_assert_eq!(a.distance(b), (a - b).length());
                }

                #[test]
                fn conversions(a in any_v()) {
                    let aa = a.to_array();
                    prop_assert_eq!($V::from(aa).to_array().map(|x| x.to_bits()), aa.map(|x| x.to_bits()));
                    prop_assert_eq!(a.$as_i().to_array(), aa.map(|x| x as i32));
                    prop_assert_eq!(a.$as_u().to_array(), aa.map(|x| x as u32));
                    let fits_i = aa.iter().all(|&x| {
                        let t = scalar::trunc(f64::from(x));
                        t >= f64::from(i32::MIN) && t <= f64::from(i32::MAX)
                    });
                    prop_assert_eq!(a.$try_i().is_some(), fits_i);
                    if let Some(iv) = a.$try_i() {
                        prop_assert_eq!(iv, a.$as_i());
                    }
                    let fits_u = aa.iter().all(|&x| {
                        let t = scalar::trunc(f64::from(x));
                        t >= 0.0 && t <= f64::from(u32::MAX)
                    });
                    prop_assert_eq!(a.$try_u().is_some(), fits_u);
                    if let Some(uv) = a.$try_u() {
                        prop_assert_eq!(uv, a.$as_u());
                    }
                    for i in 0..$N {
                        prop_assert!($same(a.get(i).unwrap(), aa[i]));
                    }
                    prop_assert_eq!(a.get($N), None);
                }

                #[test]
                fn bytes_round_trip_bit_exactly(a in any_v(), pad in 0usize..8) {
                    let mut buf = vec![0xaau8; $V::BYTE_LEN + pad];
                    prop_assert_eq!(a.write_le_bytes(&mut buf), Some(()));
                    prop_assert!(buf[$V::BYTE_LEN..].iter().all(|&b| b == 0xaa));
                    let back = $V::from_le_bytes(&buf).unwrap();
                    prop_assert_eq!(back.to_array().map(|x| x.to_bits()), a.to_array().map(|x| x.to_bits()));
                    let expect: Vec<u8> = a.to_array().iter().flat_map(|x| x.to_le_bytes()).collect();
                    prop_assert_eq!(&buf[..$V::BYTE_LEN], &expect[..]);
                    let mut short = vec![0x55u8; $V::BYTE_LEN - 1];
                    prop_assert_eq!(a.write_le_bytes(&mut short), None);
                    prop_assert!(short.iter().all(|&b| b == 0x55));
                    prop_assert_eq!($V::from_le_bytes(&short), None);
                }
            }
        }
    };
}

float_props!(vec2, Vec2, f32, 2, any_f32, ordinary_f32, same32, 1e-3,
    ivec: IVec2 as_ivec2 try_as_ivec2, uvec: UVec2 as_uvec2 try_as_uvec2);
float_props!(vec3, Vec3, f32, 3, any_f32, ordinary_f32, same32, 1e-3,
    ivec: IVec3 as_ivec3 try_as_ivec3, uvec: UVec3 as_uvec3 try_as_uvec3);
float_props!(vec4, Vec4, f32, 4, any_f32, ordinary_f32, same32, 1e-3,
    ivec: IVec4 as_ivec4 try_as_ivec4, uvec: UVec4 as_uvec4 try_as_uvec4);
float_props!(dvec2, DVec2, f64, 2, any_f64, ordinary_f64, same64, 1e-9,
    ivec: IVec2 as_ivec2 try_as_ivec2, uvec: UVec2 as_uvec2 try_as_uvec2);
float_props!(dvec3, DVec3, f64, 3, any_f64, ordinary_f64, same64, 1e-9,
    ivec: IVec3 as_ivec3 try_as_ivec3, uvec: UVec3 as_uvec3 try_as_uvec3);
float_props!(dvec4, DVec4, f64, 4, any_f64, ordinary_f64, same64, 1e-9,
    ivec: IVec4 as_ivec4 try_as_ivec4, uvec: UVec4 as_uvec4 try_as_uvec4);

/// The property tests of every integer vector type.
macro_rules! int_props {
    ($m:ident, $V:ident, $T:ident, $N:literal) => {
        mod $m {
            use super::*;

            fn any_v() -> impl Strategy<Value = $V> {
                prop::array::uniform::<_, $N>(prop_oneof![any::<$T>(), (0 as $T)..(8 as $T)])
                    .prop_map($V::from_array)
            }

            proptest! {
                #![proptest_config(ProptestConfig::with_cases(1024))]

                #[test]
                fn operators_wrap_component_wise(a in any_v(), b in any_v(), s in any::<$T>()) {
                    let (aa, ba) = (a.to_array(), b.to_array());
                    prop_assert_eq!((a + b).to_array(), core::array::from_fn(|i| aa[i].wrapping_add(ba[i])));
                    prop_assert_eq!((a - b).to_array(), core::array::from_fn(|i| aa[i].wrapping_sub(ba[i])));
                    prop_assert_eq!((a * b).to_array(), core::array::from_fn(|i| aa[i].wrapping_mul(ba[i])));
                    prop_assert_eq!((s * a).to_array(), aa.map(|x| s.wrapping_mul(x)));
                    prop_assert_eq!((a - s).to_array(), aa.map(|x| x.wrapping_sub(s)));
                    prop_assert_eq!(a.wrapping_add(b), a + b);
                    prop_assert_eq!(a.dot(b), (0..$N).fold(0 as $T, |acc, i| acc.wrapping_add(aa[i].wrapping_mul(ba[i]))));
                }

                #[test]
                fn checked_forms_match_the_scalar_ones(a in any_v(), b in any_v()) {
                    let (aa, ba) = (a.to_array(), b.to_array());
                    let all = |f: fn($T, $T) -> Option<$T>| -> Option<[$T; $N]> {
                        let r: Option<Vec<$T>> = (0..$N).map(|i| f(aa[i], ba[i])).collect();
                        r.map(|v| core::array::from_fn(|i| v[i]))
                    };
                    prop_assert_eq!(a.checked_add(b).map($V::to_array), all(<$T>::checked_add));
                    prop_assert_eq!(a.checked_sub(b).map($V::to_array), all(<$T>::checked_sub));
                    prop_assert_eq!(a.checked_mul(b).map($V::to_array), all(<$T>::checked_mul));
                    prop_assert_eq!(a.checked_div(b).map($V::to_array), all(<$T>::checked_div));
                    prop_assert_eq!(a.checked_rem(b).map($V::to_array), all(<$T>::checked_rem));
                    prop_assert_eq!(a.div_euclid(b).map($V::to_array), all(<$T>::checked_div_euclid));
                    prop_assert_eq!(a.rem_euclid(b).map($V::to_array), all(<$T>::checked_rem_euclid));
                    prop_assert_eq!(a.saturating_add(b).to_array(), core::array::from_fn(|i| aa[i].saturating_add(ba[i])));
                    prop_assert_eq!(a.saturating_mul(b).to_array(), core::array::from_fn(|i| aa[i].saturating_mul(ba[i])));
                }

                #[test]
                fn min_max_clamp_never_panic(a in any_v(), b in any_v(), c in any_v()) {
                    let (aa, ba, ca) = (a.to_array(), b.to_array(), c.to_array());
                    prop_assert_eq!(a.min(b).to_array(), core::array::from_fn(|i| aa[i].min(ba[i])));
                    prop_assert_eq!(a.max(b).to_array(), core::array::from_fn(|i| aa[i].max(ba[i])));
                    let cl = a.clamp(b, c).to_array();
                    for i in 0..$N {
                        let t = if aa[i] < ba[i] { ba[i] } else { aa[i] };
                        prop_assert_eq!(cl[i], if t > ca[i] { ca[i] } else { t });
                        if ba[i] <= ca[i] {
                            prop_assert_eq!(cl[i], aa[i].clamp(ba[i], ca[i]));
                        }
                    }
                    prop_assert_eq!(a.min_element(), aa.iter().copied().min().unwrap());
                    prop_assert_eq!(a.max_element(), aa.iter().copied().max().unwrap());
                }

                #[test]
                fn conversions_and_bytes(a in any_v(), pad in 0usize..8) {
                    let aa = a.to_array();
                    prop_assert_eq!(a.widen().to_array(), aa.map(f64::from));
                    prop_assert_eq!(a.narrow().to_array(), aa.map(|x| x as f32));
                    prop_assert_eq!(a.widen().try_as_int(), Some(a));
                    let mut buf = vec![0xaau8; $V::BYTE_LEN + pad];
                    prop_assert_eq!(a.write_le_bytes(&mut buf), Some(()));
                    prop_assert_eq!($V::from_le_bytes(&buf), Some(a));
                    prop_assert_eq!($V::from_le_bytes(&buf[..$V::BYTE_LEN - 1]), None);
                }
            }
        }
    };
}

/// Lets the integer macro name the dimension-specific conversions generically.
trait IntConv: Sized {
    type D: TryInt<Self>;
    type F;
    fn widen(self) -> Self::D;
    fn narrow(self) -> Self::F;
}
trait TryInt<I> {
    fn try_as_int(self) -> Option<I>;
}
macro_rules! int_conv {
    ($V:ident, $D:ident, $F:ident, $as_d:ident, $as_f:ident, $try:ident) => {
        impl IntConv for $V {
            type D = $D;
            type F = $F;
            fn widen(self) -> $D {
                self.$as_d()
            }
            fn narrow(self) -> $F {
                self.$as_f()
            }
        }
        impl TryInt<$V> for $D {
            fn try_as_int(self) -> Option<$V> {
                self.$try()
            }
        }
    };
}
int_conv!(IVec2, DVec2, Vec2, as_dvec2, as_vec2, try_as_ivec2);
int_conv!(IVec3, DVec3, Vec3, as_dvec3, as_vec3, try_as_ivec3);
int_conv!(IVec4, DVec4, Vec4, as_dvec4, as_vec4, try_as_ivec4);
int_conv!(UVec2, DVec2, Vec2, as_dvec2, as_vec2, try_as_uvec2);
int_conv!(UVec3, DVec3, Vec3, as_dvec3, as_vec3, try_as_uvec3);
int_conv!(UVec4, DVec4, Vec4, as_dvec4, as_vec4, try_as_uvec4);

int_props!(ivec2, IVec2, i32, 2);
int_props!(ivec3, IVec3, i32, 3);
int_props!(ivec4, IVec4, i32, 4);
int_props!(uvec2, UVec2, u32, 2);
int_props!(uvec3, UVec3, u32, 3);
int_props!(uvec4, UVec4, u32, 4);

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    #[test]
    fn cross_product_identities(a in prop::array::uniform3(-1e3f64..1e3), b in prop::array::uniform3(-1e3f64..1e3)) {
        let (a, b) = (DVec3::from_array(a), DVec3::from_array(b));
        let c = a.cross(b);
        // Anti-commutative exactly: each component is a difference of the same two products.
        prop_assert_eq!(c, -b.cross(a));
        let scale = a.length() * b.length() * (a.length() + b.length() + 1.0);
        prop_assert!(c.dot(a).abs() <= 1e-12 * scale);
        prop_assert!(c.dot(b).abs() <= 1e-12 * scale);
        let fa = a.as_vec3();
        let fb = b.as_vec3();
        prop_assert_eq!(fa.cross(fb), -fb.cross(fa));
    }

    #[test]
    fn integer_conversions_saturate(a in prop::array::uniform3(any::<i32>()), b in prop::array::uniform3(any::<u32>())) {
        let (a, b) = (IVec3::from_array(a), UVec3::from_array(b));
        prop_assert_eq!(a.as_uvec3().to_array(), a.to_array().map(|x| u32::try_from(x).unwrap_or(0)));
        prop_assert_eq!(b.as_ivec3().to_array(), b.to_array().map(|x| i32::try_from(x).unwrap_or(i32::MAX)));
        prop_assert_eq!(a.try_as_uvec3().is_some(), a.to_array().iter().all(|&x| x >= 0));
        prop_assert_eq!(b.try_as_ivec3().is_some(), b.to_array().iter().all(|&x| x <= i32::MAX as u32));
        prop_assert_eq!(-(-a), a);
        prop_assert_eq!(a.abs().to_array(), a.to_array().map(i32::wrapping_abs));
    }

    #[test]
    fn precision_conversions_round_trip(a in prop::array::uniform3(any::<u32>())) {
        let v = Vec3::from_array(a.map(f32::from_bits));
        let back = v.as_dvec3().as_vec3();
        prop_assert!(back.to_array().iter().zip(v.to_array()).all(|(&x, y)| same32(x, y)));
        prop_assert_eq!(DVec3::from(v).to_array().map(f64::to_bits), v.as_dvec3().to_array().map(f64::to_bits));
    }

    #[test]
    fn wgsl_bytes_pad_with_zeros(a in prop::array::uniform3(any::<u32>())) {
        let v = Vec3::from_array(a.map(f32::from_bits));
        let mut wgsl = [0xffu8; 16];
        prop_assert_eq!(v.write_wgsl_bytes(&mut wgsl), Some(()));
        let mut packed = [0u8; 12];
        v.write_le_bytes(&mut packed).unwrap();
        prop_assert_eq!(&wgsl[..12], &packed[..]);
        prop_assert_eq!(&wgsl[12..], &[0u8; 4][..]);
        let i = IVec3::from_array(a.map(|x| x as i32));
        let u = UVec3::from_array(a);
        let (mut bi, mut bu) = ([0xffu8; 16], [0xffu8; 16]);
        i.write_wgsl_bytes(&mut bi).unwrap();
        u.write_wgsl_bytes(&mut bu).unwrap();
        prop_assert_eq!(bi, bu);
        prop_assert_eq!(IVec3::from_le_bytes(&bi), Some(i));
    }

    #[test]
    fn bool_vectors(bits in any::<u32>(), other in any::<u32>()) {
        let (a, b) = (BVec4::from_bitmask(bits), BVec4::from_bitmask(other));
        prop_assert_eq!(a.bitmask(), bits & 0xf);
        prop_assert_eq!((a & b).bitmask(), a.bitmask() & b.bitmask());
        prop_assert_eq!((a | b).bitmask(), a.bitmask() | b.bitmask());
        prop_assert_eq!((a ^ b).bitmask(), a.bitmask() ^ b.bitmask());
        prop_assert_eq!((!a).bitmask(), !a.bitmask() & 0xf);
        prop_assert_eq!(a.any(), a.bitmask() != 0);
        prop_assert_eq!(a.all(), a.bitmask() == 0xf);
        prop_assert_eq!(BVec3::from_bitmask(bits).bitmask(), bits & 0x7);
        prop_assert_eq!(BVec2::from_bitmask(bits).bitmask(), bits & 0x3);
        prop_assert_eq!(a.truncate().extend(a.w), a);
    }
}

// ---------------------------------------------------------------------------------------------
// Rect.
// ---------------------------------------------------------------------------------------------

/// Small integer-valued coordinates make the half-open rules testable on exact grid points.
fn grid() -> impl Strategy<Value = f32> {
    (-8i32..8).prop_map(|i| i as f32 * 0.5)
}
fn grid_rect() -> impl Strategy<Value = Rect> {
    [grid(), grid(), grid(), grid()].prop_map(Rect::from_array)
}
fn grid_point() -> impl Strategy<Value = Vec2> {
    (grid(), grid()).prop_map(Vec2::from)
}

/// The oracle of `contains`: the definition, coordinate by coordinate.
fn inside(r: Rect, p: Vec2) -> bool {
    r.min.x <= p.x && p.x < r.max.x && r.min.y <= p.y && p.y < r.max.y
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    #[test]
    fn intersect_contains_exactly_the_common_points(a in grid_rect(), b in grid_rect(), p in grid_point()) {
        let both = inside(a, p) && inside(b, p);
        match a.intersect(b) {
            Some(r) => {
                prop_assert!(!r.is_empty());
                prop_assert_eq!(r.contains(p), both);
                prop_assert!(a.contains_rect(r) && b.contains_rect(r));
            }
            None => prop_assert!(!both),
        }
        prop_assert_eq!(a.intersect(b), b.intersect(a));
    }

    #[test]
    fn union_contains_both(a in grid_rect(), b in grid_rect(), p in grid_point()) {
        let u = a.union(b);
        if inside(a, p) || inside(b, p) {
            prop_assert!(u.contains(p));
        }
        prop_assert!(u.contains_rect(a) && u.contains_rect(b));
        prop_assert_eq!(Rect::ZERO.union(a), a);
        if !a.is_empty() {
            prop_assert_eq!(a.union(Rect::ZERO), a);
        }
    }

    #[test]
    fn is_empty_and_area(a in grid_rect(), p in grid_point()) {
        prop_assert_eq!(a.is_empty(), !(a.width() > 0.0 && a.height() > 0.0));
        if a.is_empty() {
            prop_assert!(!a.contains(p));
            prop_assert_eq!(a.area(), 0.0);
        } else {
            prop_assert_eq!(a.area(), a.width() * a.height());
        }
        prop_assert_eq!(a.contains(p), inside(a, p));
    }

    #[test]
    fn constructors(a in grid_point(), b in grid_point()) {
        let r = Rect::from_corners(a, b);
        prop_assert_eq!(r, Rect::from_corners(b, a));
        prop_assert_eq!(r.min, a.min(b));
        prop_assert_eq!(r.max, a.max(b));
        prop_assert_eq!(Rect::from_min_size(r.min, r.size()), r);
        prop_assert_eq!(Rect::from_center_size(r.center(), r.size()), r);
        prop_assert_eq!(r.translate(a).size(), r.size());
    }

    #[test]
    fn pixel_rounding(a in [any_f32(), any_f32(), any_f32(), any_f32()], p in grid_point()) {
        let r = Rect::from_array(a.map(|x| scalar::clamp(x, -100.0, 100.0)));
        let out = r.round_out();
        let inn = r.round_in();
        if !r.is_empty() {
            prop_assert!(out.contains_rect(r));
            prop_assert!(r.contains_rect(inn));
        }
        for c in out.to_array().iter().chain(inn.to_array().iter()) {
            prop_assert!(same32(*c, scalar::trunc(*c)));
        }
        let q = p * 3.0;
        if inside(r, q) {
            prop_assert!(out.contains(q));
        }
    }

    #[test]
    fn inflate_grows_every_side(a in grid_rect(), d in 0.0f32..4.0) {
        let g = a.inflate(d);
        prop_assert_eq!(g.min, a.min - d);
        prop_assert_eq!(g.max, a.max + d);
        if !a.is_empty() {
            prop_assert!(g.contains_rect(a));
        }
        prop_assert!(a.inflate(-100.0).is_empty());
    }

    #[test]
    fn rect_bytes_and_precision(a in [any::<u32>(), any::<u32>(), any::<u32>(), any::<u32>()]) {
        let r = Rect::from_array(a.map(f32::from_bits));
        let mut buf = [0u8; 20];
        prop_assert_eq!(r.write_le_bytes(&mut buf), Some(()));
        let back = Rect::from_le_bytes(&buf).unwrap();
        prop_assert_eq!(back.to_array().map(f32::to_bits), r.to_array().map(f32::to_bits));
        let mut d = [0u8; 32];
        let dr = r.as_drect();
        dr.write_le_bytes(&mut d).unwrap();
        prop_assert!(DRect::from_le_bytes(&d).unwrap().as_rect().to_array().iter().zip(r.to_array()).all(|(&x, y)| same32(x, y)));
        prop_assert_eq!(DRect::from(r).to_array().map(f64::to_bits), dr.to_array().map(f64::to_bits));
        prop_assert!(DVec2::from(r.min).as_vec2().to_array().iter().zip(r.min.to_array()).all(|(&x, y)| same32(x, y)));
    }
}

#[test]
fn rect_edge_cases() {
    let unit = Rect::from_min_max(Vec2::ZERO, Vec2::ONE);
    let right = unit.translate(Vec2::X);
    // Touching is not intersecting; a point on the shared edge belongs to one rectangle only.
    assert_eq!(unit.intersect(right), None);
    assert!(!unit.contains(Vec2::new(1.0, 0.5)) && right.contains(Vec2::new(1.0, 0.5)));
    // A NaN corner makes a rectangle empty.
    let nan = Rect::from_min_max(Vec2::ZERO, Vec2::new(f32::NAN, 1.0));
    assert!(nan.is_empty());
    assert_eq!(nan.union(unit), unit);
    assert_eq!(unit.intersect(nan), None);
    assert!(same64(DRect::ZERO.area(), 0.0));
    assert_eq!(Rect::from_le_bytes(&[0; 15]), None);
}
