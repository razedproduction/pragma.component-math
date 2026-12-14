//! Property tests of the batch functions (DECISIONS #12, #31): every element of the output is
//! bit-identical to the scalar function on that element, whatever the slice length and wherever
//! a caller splits the slice; mismatched lengths return `None` and leave the output untouched.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test code: the library's no-panic lints do not apply to the harness"
)]

use pragma_math::{
    Aabb, Affine3, DAabb, DAffine3, DFrustum, DMat4, DQuat, DSphere, DTransform, DVec3, Frustum,
    Mat4, Quat, Sphere, Transform, Vec3,
};
use proptest::prelude::*;

macro_rules! batch_props {
    ($m:ident, $T:ident, $Q:ident, $V3:ident, $M4:ident, $A:ident, $Tr:ident, $Aabb:ident,
     $Sphere:ident, $Frustum:ident) => {
        mod $m {
            use super::*;

            fn v3() -> impl Strategy<Value = $V3> {
                (-20.0 as $T..20.0, -20.0 as $T..20.0, -20.0 as $T..20.0).prop_map(|(x, y, z)| $V3::new(x, y, z))
            }
            fn tr() -> impl Strategy<Value = $Tr> {
                (v3(), (-3.0 as $T..3.0, -3.0 as $T..3.0, -3.0 as $T..3.0), v3()).prop_map(|(s, (a, b, c), t)| {
                    $Tr::from_scale_rotation_translation(s * 0.1, $Q::from_euler(a, b, c), t)
                })
            }
            fn frustum() -> impl Strategy<Value = $Frustum> {
                (v3(), 0usize..3).prop_map(|(eye, k)| {
                    let view = $M4::look_at_rh(eye, $V3::ZERO, $V3::UP);
                    $Frustum::from_view_projection(match k {
                        0 => $M4::perspective_infinite_reverse_rh(1.0, 1.5, 0.1) * view,
                        1 => $M4::perspective_rh(0.8, 1.0, 0.1, 20.0) * view,
                        _ => $M4::orthographic_rh(-5.0, 5.0, -5.0, 5.0, 0.0, 20.0) * view,
                    })
                })
            }

            proptest! {
                #![proptest_config(ProptestConfig::with_cases(256))]

                #[test]
                fn batch_equals_scalar(
                    pts in prop::collection::vec(v3(), 0..80),
                    ts in prop::collection::vec(tr(), 0..80),
                    t in tr(),
                    f in frustum(),
                    split in 0usize..80,
                ) {
                    let a = t.to_affine();
                    let n = pts.len();
                    let mut out = vec![$V3::ZERO; n];
                    prop_assert_eq!(a.transform_points(&pts, &mut out), Some(()));
                    for (o, &p) in out.iter().zip(&pts) {
                        prop_assert_eq!(o.to_array().map(<$T>::to_bits), a.transform_point3(p).to_array().map(<$T>::to_bits));
                    }
                    // Split anywhere: the same bits (the caller's tasks).
                    let k = split.min(n);
                    let mut halves = vec![$V3::ZERO; n];
                    let (h0, h1) = halves.split_at_mut(k);
                    a.transform_points(&pts[..k], h0).unwrap();
                    a.transform_points(&pts[k..], h1).unwrap();
                    prop_assert_eq!(&halves, &out);
                    prop_assert_eq!(a.transform_vectors(&pts, &mut out), Some(()));
                    for (o, &p) in out.iter().zip(&pts) {
                        prop_assert_eq!(*o, a.transform_vector3(p));
                    }
                    // Mismatched lengths: None, the output untouched.
                    let mut long = vec![$V3::X; n + 1];
                    prop_assert_eq!(a.transform_points(&pts, &mut long), None);
                    prop_assert!(long.iter().all(|&v| v == $V3::X));

                    let boxes: Vec<$Aabb> = pts.windows(2).map(|w| $Aabb::from_corners(w[0], w[1])).collect();
                    let mut ob = vec![$Aabb::EMPTY; boxes.len()];
                    prop_assert_eq!(a.transform_aabbs(&boxes, &mut ob), Some(()));
                    for (o, &b) in ob.iter().zip(&boxes) {
                        prop_assert_eq!(*o, b.transform(a));
                    }

                    let m = ts.len();
                    let rhs: Vec<$Tr> = ts.iter().rev().copied().collect();
                    let mut ot = vec![$Tr::IDENTITY; m];
                    prop_assert_eq!($Tr::mul_transforms(&ts, &rhs, &mut ot), Some(()));
                    for i in 0..m {
                        prop_assert_eq!(ot[i], ts[i] * rhs[i]);
                    }
                    let la: Vec<$A> = ts.iter().map(|x| x.to_affine()).collect();
                    let ra: Vec<$A> = rhs.iter().map(|x| x.to_affine()).collect();
                    let mut oa = vec![$A::IDENTITY; m];
                    prop_assert_eq!($Tr::to_affines(&ts, &mut oa), Some(()));
                    prop_assert_eq!(&oa, &la);
                    prop_assert_eq!($A::mul_transforms(&la, &ra, &mut oa), Some(()));
                    for i in 0..m {
                        prop_assert_eq!(oa[i], la[i] * ra[i]);
                    }
                    prop_assert_eq!($A::mul_transforms(&la, &ra[..m.saturating_sub(1)], &mut oa), if m == 0 { Some(()) } else { None });

                    // Culling: AoS and SoA agree with the scalar tests.
                    let radii: Vec<$T> = pts.iter().map(|p| p.x.abs() * 0.1).collect();
                    let spheres: Vec<$Sphere> = pts.iter().zip(&radii).map(|(&c, &r)| $Sphere::new(c, r)).collect();
                    let (mut v0, mut v1) = (vec![false; n], vec![false; n]);
                    prop_assert_eq!(f.cull_spheres(&spheres, &mut v0), Some(()));
                    prop_assert_eq!(f.cull_spheres_soa(&pts, &radii, &mut v1), Some(()));
                    prop_assert_eq!(&v0, &v1);
                    for (v, &s) in v0.iter().zip(&spheres) {
                        prop_assert_eq!(*v, f.intersects_sphere(s));
                    }
                    let mins: Vec<$V3> = boxes.iter().map(|b| b.min).collect();
                    let maxs: Vec<$V3> = boxes.iter().map(|b| b.max).collect();
                    let (mut w0, mut w1) = (vec![false; boxes.len()], vec![false; boxes.len()]);
                    prop_assert_eq!(f.cull_aabbs(&boxes, &mut w0), Some(()));
                    prop_assert_eq!(f.cull_aabbs_soa(&mins, &maxs, &mut w1), Some(()));
                    prop_assert_eq!(&w0, &w1);
                    for (v, &b) in w0.iter().zip(&boxes) {
                        prop_assert_eq!(*v, f.intersects_aabb(b));
                    }
                    let mut short = vec![true; n.saturating_sub(1)];
                    if n > 0 {
                        prop_assert_eq!(f.cull_spheres_soa(&pts, &radii, &mut short), None);
                        prop_assert!(short.iter().all(|&v| v));
                    }
                }
            }
        }
    };
}

batch_props!(
    f32_props, f32, Quat, Vec3, Mat4, Affine3, Transform, Aabb, Sphere, Frustum
);
batch_props!(
    f64_props, f64, DQuat, DVec3, DMat4, DAffine3, DTransform, DAabb, DSphere, DFrustum
);
