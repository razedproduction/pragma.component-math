//! Property tests of the 3D transforms (DECISIONS #16, #19, #27, #31): `a * a⁻¹ = I` for
//! `Affine3`, `Transform` and `Isometry3`; composition against applying in sequence; agreement
//! between `Transform`, its exact `Affine3` and the `Mat4` paths; the TRS approximation exact
//! for uniform scale; `Isometry3` bit-identical to `Transform` at unit scale; `LargeTransform`
//! and `DIsometry3::relative_to` against an `f64` oracle far from the origin.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test code: the library's no-panic lints do not apply to the harness"
)]

use pragma_math::{
    Affine3, DAffine3, DIsometry3, DMat3, DQuat, DTransform, DVec3, Isometry3, LargeTransform,
    Mat3, Quat, Transform, Vec3,
};
use proptest::prelude::*;

macro_rules! transform_props {
    ($m:ident, $T:ident, $Q:ident, $V3:ident, $M3:ident, $A:ident, $Tr:ident,
     $I:ident, eps: $eps:expr) => {
        mod $m {
            use super::*;

            const EPS: $T = $eps;

            fn coord() -> impl Strategy<Value = $T> {
                -100.0 as $T..100.0
            }
            fn v3() -> impl Strategy<Value = $V3> {
                (coord(), coord(), coord()).prop_map(|(x, y, z)| $V3::new(x, y, z))
            }
            fn unit_quat() -> impl Strategy<Value = $Q> {
                (-10.0 as $T..10.0, -10.0 as $T..10.0, -10.0 as $T..10.0)
                    .prop_map(|(a, b, c)| $Q::from_euler(a, b, c))
            }
            fn scale_component() -> impl Strategy<Value = $T> {
                prop_oneof![0.2 as $T..5.0, -5.0 as $T..-0.2]
            }
            fn scale3() -> impl Strategy<Value = $V3> {
                (scale_component(), scale_component(), scale_component())
                    .prop_map(|(x, y, z)| $V3::new(x, y, z))
            }
            fn trs() -> impl Strategy<Value = $Tr> {
                (scale3(), unit_quat(), v3())
                    .prop_map(|(s, r, t)| $Tr::from_scale_rotation_translation(s, r, t))
            }
            fn uniform_trs() -> impl Strategy<Value = $Tr> {
                (0.2 as $T..5.0, unit_quat(), v3())
                    .prop_map(|(s, r, t)| $Tr::from_scale_rotation_translation($V3::splat(s), r, t))
            }
            /// A general affine transform: a TRS followed by a moderate shear.
            fn affine() -> impl Strategy<Value = $A> {
                (trs(), -0.5 as $T..0.5, -0.5 as $T..0.5).prop_map(|(t, a, b)| {
                    let shear = $A::from_mat3($M3::from_cols($V3::X, $V3::new(a, 1.0, 0.0), $V3::new(0.0, b, 1.0)));
                    t.to_affine() * shear
                })
            }
            fn iso() -> impl Strategy<Value = $I> {
                (unit_quat(), v3()).prop_map(|(r, t)| $I::from_rotation_translation(r, t))
            }
            /// The tolerance for a point of magnitude `m` after a few products.
            fn tol(m: $T) -> $T {
                EPS * (1.0 + m)
            }

            proptest! {
                #![proptest_config(ProptestConfig::with_cases(512))]

                #[test]
                fn affine_inverse_and_composition(a in affine(), b in affine(), p in v3()) {
                    let inv = a.try_inverse().unwrap();
                    prop_assert!((a * inv).abs_diff_eq($A::IDENTITY, 1e3 * EPS));
                    prop_assert!((inv * a).abs_diff_eq($A::IDENTITY, 1e3 * EPS));
                    let q = (a * b).transform_point3(p);
                    prop_assert!(q.abs_diff_eq(a.transform_point3(b.transform_point3(p)), tol(1e4)));
                    // The Mat4 path: the same operations in the same order.
                    prop_assert_eq!(a.to_mat4().transform_point3(p), a.transform_point3(p));
                    prop_assert_eq!(a.to_mat4().transform_vector3(p), a.transform_vector3(p));
                    prop_assert_eq!($A::from_mat4(a.to_mat4()), a);
                    prop_assert!((a * b).to_mat4().abs_diff_eq(a.to_mat4() * b.to_mat4(), tol(1e4)));
                }

                #[test]
                fn affine_singular_is_none(t in trs(), k in 0usize..3) {
                    let mut a = t.to_affine();
                    match k {
                        0 => a.matrix3.x_axis = a.matrix3.y_axis * 3.0,
                        1 => a.matrix3.z_axis = $V3::ZERO,
                        _ => a.matrix3.y_axis = a.matrix3.x_axis + a.matrix3.z_axis,
                    }
                    prop_assert_eq!(a.try_inverse(), None);
                }

                #[test]
                fn transform_agrees_with_its_affine(t in trs(), p in v3()) {
                    let a = t.to_affine();
                    prop_assert!(a.transform_point3(p).abs_diff_eq(t.transform_point3(p), tol(1e3)));
                    prop_assert!(a.transform_vector3(p).abs_diff_eq(t.transform_vector3(p), tol(1e3)));
                    prop_assert_eq!(t.to_mat4(), a.to_mat4());
                    prop_assert_eq!($A::from(t), a);
                    // The decomposition gives back the same transform, up to the sign of the
                    // mirror: the X scale carries it.
                    let back = $Tr::try_from_affine(a).unwrap();
                    prop_assert!(back.to_affine().abs_diff_eq(a, tol(1e2)));
                    prop_assert!(back.transform_point3(p).abs_diff_eq(t.transform_point3(p), tol(1e3)));
                }

                #[test]
                fn transform_product_exact_for_uniform_scale(a in uniform_trs(), b in trs(), p in v3()) {
                    let c = a * b;
                    prop_assert!(c.transform_point3(p).abs_diff_eq(a.transform_point3(b.transform_point3(p)), tol(1e4)));
                    prop_assert!(c.to_affine().abs_diff_eq(a.to_affine() * b.to_affine(), tol(1e3)));
                    let inv = a.try_inverse().unwrap();
                    prop_assert!(inv.transform_point3(a.transform_point3(p)).abs_diff_eq(p, tol(1e3)));
                    prop_assert!((a * inv).to_affine().abs_diff_eq($A::IDENTITY, 1e2 * EPS * 1e2));
                }

                #[test]
                fn transform_product_matches_trs_rule(a in trs(), b in trs()) {
                    // The documented TRS rule, also for non-uniform scale (shear dropped).
                    let c = a * b;
                    prop_assert_eq!(c.rotation, a.rotation * b.rotation);
                    prop_assert_eq!(c.scale, a.scale * b.scale);
                    prop_assert_eq!(c.translation, a.transform_point3(b.translation));
                }

                #[test]
                fn transform_zero_scale_has_no_inverse(t in trs(), k in 0usize..3) {
                    let mut t = t;
                    match k {
                        0 => t.scale.x = 0.0,
                        1 => t.scale.y = 0.0,
                        _ => t.scale.z = 0.0,
                    }
                    prop_assert_eq!(t.try_inverse(), None);
                    prop_assert_eq!($Tr::try_from_affine(t.to_affine()), None);
                }

                #[test]
                fn isometry_inverse_and_agreement(a in iso(), b in iso(), p in v3(), t in 0.0 as $T..1.0) {
                    let i = a * a.inverse();
                    prop_assert!(i.translation.abs_diff_eq($V3::ZERO, tol(1e2)));
                    prop_assert!(i.rotation.abs_diff_eq($Q::IDENTITY, 10.0 * EPS) || i.rotation.abs_diff_eq(-$Q::IDENTITY, 10.0 * EPS));
                    prop_assert!(a.inverse().transform_point3(a.transform_point3(p)).abs_diff_eq(p, tol(1e3)));
                    // Bit-identical to Transform at unit scale (multiplying by 1 is exact).
                    let at = a.to_transform();
                    prop_assert_eq!(a.transform_point3(p), at.transform_point3(p));
                    prop_assert_eq!(a.transform_vector3(p), at.transform_vector3(p));
                    prop_assert_eq!((a * b).to_transform(), at * b.to_transform());
                    prop_assert_eq!(at.rigid_part(), a);
                    prop_assert_eq!(a.to_affine(), at.to_affine());
                    prop_assert_eq!(a.to_mat4(), at.to_mat4());
                    prop_assert!((a * b).transform_point3(p).abs_diff_eq(a.transform_point3(b.transform_point3(p)), tol(1e3)));
                    // Interpolation: exact at t = 0, the right rotation at t = 1.
                    // Exact at t = 0 for the translation; the rotation up to the rounding of `slerp`'s
                    // nlerp branch (DECISIONS #30).
                    let s0 = a.interpolate(b, 0.0);
                    prop_assert_eq!(s0.translation, a.translation);
                    prop_assert!(s0.rotation.abs_diff_eq(a.rotation, 10.0 * EPS));
                    let e = a.interpolate(b, 1.0);
                    prop_assert_eq!(e.translation, b.translation);
                    prop_assert!(e.rotation.abs_diff_eq(b.rotation, 10.0 * EPS) || e.rotation.abs_diff_eq(-b.rotation, 10.0 * EPS));
                    let m = a.interpolate(b, t);
                    prop_assert!(m.rotation.is_normalized());
                }

                #[test]
                fn isometry_renormalize_after_many_products(a in iso(), n in 1usize..200) {
                    let mut acc = $I::IDENTITY;
                    for _ in 0..n {
                        acc *= a;
                    }
                    let r = acc.renormalize();
                    prop_assert!((r.rotation.length() - 1.0).abs() <= 4.0 * EPS);
                    prop_assert_eq!(r.translation, acc.translation);
                }
            }
        }
    };
}

transform_props!(f32_props, f32, Quat, Vec3, Mat3, Affine3, Transform, Isometry3, eps: 1e-5);
transform_props!(f64_props, f64, DQuat, DVec3, DMat3, DAffine3, DTransform, DIsometry3, eps: 1e-12);

fn unit_quat() -> impl Strategy<Value = Quat> {
    (-10.0f32..10.0, -10.0f32..10.0, -10.0f32..10.0).prop_map(|(a, b, c)| Quat::from_euler(a, b, c))
}

fn far() -> impl Strategy<Value = DVec3> {
    (-1e9f64..1e9, -1e9f64..1e9, -1e9f64..1e9).prop_map(|(x, y, z)| DVec3::new(x, y, z))
}

fn near() -> impl Strategy<Value = DVec3> {
    (-100.0f64..100.0, -100.0f64..100.0, -100.0f64..100.0).prop_map(|(x, y, z)| DVec3::new(x, y, z))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// The f64 oracle: `relative_to` is the `f64` transform, translated by `−origin`, rounded
    /// once. Far from the world origin the camera-relative `f32` result keeps `f32` precision.
    #[test]
    fn large_transform_relative_to_matches_f64(
        origin in far(),
        offset in near(),
        r in unit_quat(),
        s in 0.2f32..5.0,
        p in (-10.0f32..10.0, -10.0f32..10.0, -10.0f32..10.0),
    ) {
        let t = LargeTransform::new(origin + offset, r, Vec3::new(s, s * 0.5, s * 2.0));
        let p = Vec3::new(p.0, p.1, p.2);
        let rel = t.relative_to(origin);
        let oracle = t.transform_point3(p.as_dvec3()) - origin;
        let got = rel.transform_point3(p).as_dvec3();
        // A few f32 roundings of values up to ~200.
        prop_assert!(got.abs_diff_eq(oracle, 1e-4), "{got:?} vs {oracle:?}");
        // The linear part is the f64 one rounded once.
        prop_assert_eq!(rel.matrix3, t.to_daffine3().matrix3.as_mat3());
        prop_assert_eq!(rel.translation, (t.translation - origin).as_vec3());
        // Composition with a child, in f64, against the DTransform product.
        let child = Transform::from_scale_rotation_translation(Vec3::splat(0.5), r, p);
        let world = t * child;
        let oracle = t.to_dtransform() * child.as_dtransform();
        prop_assert!(world.translation.abs_diff_eq(oracle.translation, 1e-6 * (1.0 + origin.length())));
        prop_assert!(world.rotation.as_dquat().abs_diff_eq(oracle.rotation, 1e-6));
        prop_assert_eq!(LargeTransform::from_dtransform(t.to_dtransform()), t);
    }

    #[test]
    fn disometry_relative_to_matches_f64(origin in far(), offset in near(), r in unit_quat()) {
        let a = DIsometry3::from_rotation_translation(r.as_dquat(), origin + offset);
        let rel = a.relative_to(origin);
        prop_assert_eq!(rel.translation, (a.translation - origin).as_vec3());
        prop_assert!(rel.translation.as_dvec3().abs_diff_eq(offset, 1e-5));
        prop_assert_eq!(rel.rotation, r);
    }
}

#[test]
fn large_transform_beats_f32_far_from_the_origin() {
    // 1e7 m from the origin f32 has a spacing of 1 m; relative to a camera nearby, the
    // centimetre survives.
    let object = LargeTransform::from_translation(DVec3::new(1e7 + 0.01, 0.0, 0.0));
    let camera = DVec3::new(1e7, 0.0, 0.0);
    let rel = object.relative_to(camera);
    assert!((rel.translation.x - 0.01).abs() < 1e-9);
    let naive = (object.translation.as_vec3() - camera.as_vec3()).x;
    assert_eq!(naive, 0.0);
}
