//! Property tests of the quaternions, matrices, projections and `Affine2` (DECISIONS #8, #13,
//! #17, #25, #30): the identities `q * q⁻¹ = 1`, `m * m⁻¹ = I`, Euler, matrix and TRS round
//! trips, agreement between the quaternion and the matrix paths, projections against
//! hand-derived clip-space values, views against their definition, and the bounds of
//! `Affine2::transform_rect` against a brute-force oracle.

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
    Affine2, DAffine2, DMat2, DMat3, DMat4, DQuat, DRect, DVec2, DVec3, DVec4, Mat2, Mat3, Mat4,
    Quat, Rect, Vec2, Vec3, Vec4,
};
use proptest::prelude::*;

/// The tests shared by both precisions, one module per precision.
macro_rules! rotation_props {
    ($m:ident, $T:ident, $Q:ident, $V2:ident, $V3:ident, $V4:ident, $M2:ident, $M3:ident,
     $M4:ident, $A:ident, $R:ident, eps: $eps:expr, tiny: $tiny:expr) => {
        mod $m {
            use super::*;

            const EPS: $T = $eps;
            /// A scale whose 4th power is still a normal number.
            const TINY: $T = $tiny;

            fn angle() -> impl Strategy<Value = $T> {
                -10.0 as $T..10.0
            }
            fn coord() -> impl Strategy<Value = $T> {
                -100.0 as $T..100.0
            }
            fn v2() -> impl Strategy<Value = $V2> {
                (coord(), coord()).prop_map(|(x, y)| $V2::new(x, y))
            }
            fn v3() -> impl Strategy<Value = $V3> {
                (coord(), coord(), coord()).prop_map(|(x, y, z)| $V3::new(x, y, z))
            }
            fn unit3() -> impl Strategy<Value = $V3> {
                v3().prop_filter_map("no direction", |v| v.try_normalize())
            }
            /// A unit quaternion from a random axis and angle.
            fn unit_quat() -> impl Strategy<Value = $Q> {
                (unit3(), angle()).prop_map(|(a, t)| $Q::from_axis_angle(a, t))
            }
            fn scale3() -> impl Strategy<Value = $V3> {
                let s = || prop_oneof![0.1 as $T..10.0, -10.0 as $T..-0.1];
                (s(), s(), s()).prop_map(|(x, y, z)| $V3::new(x, y, z))
            }
            fn mat4() -> impl Strategy<Value = $M4> {
                prop::array::uniform16(-10.0 as $T..10.0).prop_map($M4::from_cols_array)
            }
            fn mat3() -> impl Strategy<Value = $M3> {
                prop::array::uniform9(-10.0 as $T..10.0).prop_map($M3::from_cols_array)
            }
            fn mat2() -> impl Strategy<Value = $M2> {
                prop::array::uniform4(-10.0 as $T..10.0).prop_map($M2::from_cols_array)
            }
            /// `a` and `b` are the same rotation: equal up to the sign of the quaternion.
            fn same_rotation(a: $Q, b: $Q, eps: $T) -> bool {
                a.abs_diff_eq(b, eps) || a.abs_diff_eq(-b, eps)
            }

            proptest! {
                #![proptest_config(ProptestConfig::with_cases(512))]

                #[test]
                fn quaternion_inverse_and_products(a in unit_quat(), b in unit_quat(), v in v3()) {
                    prop_assert!(same_rotation(a * a.inverse(), $Q::IDENTITY, EPS));
                    prop_assert!(same_rotation(a.inverse() * a, $Q::IDENTITY, EPS));
                    prop_assert_eq!(a.inverse(), a.conjugate());
                    // `a * b` applies `b` first; rotations keep lengths.
                    prop_assert!(((a * b) * v).abs_diff_eq(a * (b * v), EPS * 1e3));
                    prop_assert!(scalar::abs((a * v).length() - v.length()) <= EPS * 1e3);
                    // The quaternion and the matrix paths agree.
                    prop_assert!((a * v).abs_diff_eq($M3::from_quat(a) * v, EPS * 1e3));
                    prop_assert!((a * v).abs_diff_eq($M4::from_quat(a).transform_vector3(v), EPS * 1e3));
                    prop_assert!(($M3::from_quat(a * b)).abs_diff_eq($M3::from_quat(a) * $M3::from_quat(b), EPS * 10.0));
                    prop_assert!((-a * v).abs_diff_eq(a * v, EPS * 1e3));
                    prop_assert!(a.is_normalized() && (a * b).is_normalized());
                }

                #[test]
                fn quaternion_matrix_round_trip(q in unit_quat()) {
                    let m = $M3::from_quat(q);
                    prop_assert!((m * m.transpose()).abs_diff_eq($M3::IDENTITY, EPS * 10.0));
                    prop_assert!(scalar::abs(m.determinant() - 1.0) <= EPS * 10.0);
                    prop_assert!(same_rotation($Q::from_mat3(m), q, EPS * 10.0));
                    prop_assert!(same_rotation($Q::from_mat4($M4::from_quat(q)), q, EPS * 10.0));
                }

                #[test]
                fn euler_round_trip(yaw in -3.1 as $T..3.1, pitch in -1.5 as $T..1.5, roll in -3.1 as $T..3.1) {
                    let q = $Q::from_euler(yaw, pitch, roll);
                    // The composition is the intrinsic YXZ one of DECISIONS #25.
                    let m = $M3::from_rotation_y(yaw) * $M3::from_rotation_x(pitch) * $M3::from_rotation_z(roll);
                    prop_assert!($M3::from_quat(q).abs_diff_eq(m, EPS * 10.0));
                    let (y2, p2, r2) = q.to_euler();
                    prop_assert!(scalar::abs(p2) <= <$T as scalar::Real>::FRAC_PI_2);
                    prop_assert!(same_rotation($Q::from_euler(y2, p2, r2), q, EPS * 100.0));
                    prop_assert!(scalar::abs(p2 - pitch) <= EPS * 100.0);
                }

                #[test]
                fn euler_any_rotation(q in unit_quat()) {
                    let (yaw, pitch, roll) = q.to_euler();
                    prop_assert!(same_rotation($Q::from_euler(yaw, pitch, roll), q, EPS * 1e3));
                }

                #[test]
                fn euler_at_the_poles(yaw in -3.0 as $T..3.0, roll in -3.0 as $T..3.0, up in any::<bool>()) {
                    let half_pi = <$T as scalar::Real>::FRAC_PI_2;
                    let pitch = if up { half_pi } else { -half_pi };
                    let q = $Q::from_euler(yaw, pitch, roll);
                    let (y2, p2, r2) = q.to_euler();
                    prop_assert_eq!(r2, 0.0);
                    prop_assert!(scalar::abs(scalar::abs(p2) - half_pi) <= 1e-3);
                    // Roll folds into yaw: the rotation is kept.
                    let back = $Q::from_euler(y2, p2, 0.0);
                    let v = $V3::new(0.3, -0.5, 0.8);
                    prop_assert!((back * v).abs_diff_eq(q * v, 2e-3));
                }

                #[test]
                fn rotation_arc(from in unit3(), to in unit3()) {
                    let q = $Q::from_rotation_arc(from, to);
                    prop_assert!(q.is_normalized());
                    prop_assert!((q * from).abs_diff_eq(to, EPS * 1e3));
                    // Antiparallel inputs: a half turn that still maps `from` to `to`.
                    let flip = $Q::from_rotation_arc(from, -from);
                    prop_assert!((flip * from).abs_diff_eq(-from, EPS * 100.0));
                    prop_assert!($Q::from_rotation_arc(from, from).abs_diff_eq($Q::IDENTITY, EPS * 10.0));
                    // Nearly antiparallel: still close to `to`.
                    let near = (-from + from.cross(to) * (EPS * 10.0)).try_normalize().unwrap();
                    prop_assert!(($Q::from_rotation_arc(from, near) * from).abs_diff_eq(near, scalar::sqrt(EPS) * 10.0));
                }

                #[test]
                fn axis_angle_round_trip(axis in unit3(), angle in 0.01 as $T..3.1) {
                    let q = $Q::from_axis_angle(axis, angle);
                    let (a2, t2) = q.to_axis_angle();
                    prop_assert!(a2.abs_diff_eq(axis, EPS * 1e3));
                    prop_assert!(scalar::abs(t2 - angle) <= EPS * 1e3);
                    prop_assert!(scalar::abs($Q::IDENTITY.angle_between(q) - angle) <= 1e-3);
                }

                #[test]
                fn slerp_and_nlerp(a in unit_quat(), b in unit_quat(), t in 0.0 as $T..1.0, v in v3()) {
                    prop_assert!(a.slerp(b, 0.0).abs_diff_eq(a, EPS));
                    prop_assert!(same_rotation(a.slerp(b, 1.0), b, EPS));
                    if a.dot(b).abs() <= 0.9995 {
                        // The `acos` branch is exact at the ends.
                        prop_assert_eq!(a.slerp(b, 0.0), a);
                        let end = a.slerp(b, 1.0);
                        prop_assert!(end == b || end == -b);
                    }
                    prop_assert!(a.nlerp(b, 0.0).abs_diff_eq(a, EPS));
                    let s = a.slerp(b, t);
                    prop_assert!(s.is_normalized());
                    // Constant speed along the shorter arc.
                    let total = a.angle_between(b);
                    prop_assert!(scalar::abs(a.angle_between(s) - t * total) <= 2e-3);
                    let n = a.nlerp(b, t);
                    prop_assert!(n.is_normalized());
                    prop_assert!(a.angle_between(n) <= total + 2e-3);
                    let _ = v;
                }

                #[test]
                fn look_to_quat_matches_the_matrix(dir in unit3(), up in unit3()) {
                    if let Some(m) = $M3::try_look_to_rh(dir, up) {
                        let q = $Q::try_look_to_rh(dir, up).unwrap();
                        prop_assert!($M3::from_quat(q).abs_diff_eq(m, EPS * 100.0));
                        // The view rotation maps `dir` to forward; the conjugate is the camera.
                        prop_assert!((q * dir).abs_diff_eq($V3::FORWARD, EPS * 100.0));
                        prop_assert!((q.conjugate() * $V3::FORWARD).abs_diff_eq(dir, EPS * 100.0));
                    }
                    // The total form always gives a rotation.
                    let m = $M3::look_to_rh(dir, dir);
                    prop_assert!((m * m.transpose()).abs_diff_eq($M3::IDENTITY, EPS * 10.0));
                    prop_assert!((m * dir).abs_diff_eq($V3::FORWARD, EPS * 10.0));
                }

                #[test]
                fn mat4_inverse(m in mat4()) {
                    if let Some(inv) = m.try_inverse() {
                        // Accuracy scales with the condition of `m`; check a well-conditioned
                        // product only.
                        let p = m * inv;
                        let det = m.determinant();
                        if scalar::abs(det) > 1.0 {
                            prop_assert!(p.abs_diff_eq($M4::IDENTITY, EPS * 1e5), "{:?}", p);
                        }
                        prop_assert!(inv.is_finite());
                    }
                    prop_assert_eq!(m.transpose().transpose(), m);
                    prop_assert!(scalar::abs(m.transpose().determinant() - m.determinant()) <= EPS * 1e5);
                }

                #[test]
                fn mat3_and_mat2_inverse(m in mat3(), n in mat2()) {
                    if let Some(inv) = m.try_inverse() {
                        if scalar::abs(m.determinant()) > 1.0 {
                            prop_assert!((m * inv).abs_diff_eq($M3::IDENTITY, EPS * 1e4));
                        }
                    }
                    if let Some(inv) = n.try_inverse() {
                        if scalar::abs(n.determinant()) > 1.0 {
                            prop_assert!((n * inv).abs_diff_eq($M2::IDENTITY, EPS * 1e3));
                        }
                    }
                    // The 3×3 determinant agrees with the 4×4 one of the embedding.
                    prop_assert!(scalar::abs($M4::from_mat3(m).determinant() - m.determinant()) <= EPS * 1e5);
                }

                #[test]
                fn singular_matrices_have_no_inverse(m in mat4(), k in -10.0 as $T..10.0) {
                    // A column that is a multiple of another.
                    let s = $M4::from_cols(m.x_axis, m.y_axis, m.z_axis, m.x_axis * k);
                    prop_assert_eq!(s.try_inverse(), None);
                    let s3 = $M3::from_cols(m.x_axis.truncate(), m.y_axis.truncate(), m.x_axis.truncate() * k);
                    prop_assert_eq!(s3.try_inverse(), None);
                    prop_assert_eq!($M2::from_cols(m.x_axis.xy(), m.x_axis.xy() * k).try_inverse(), None);
                    // The test is relative: a uniformly scaled invertible matrix stays invertible.
                    let r = $M4::from_quat($Q::from_rotation_y(k));
                    prop_assert!((r * TINY).try_inverse().is_some());
                    prop_assert!((r * (1.0 / TINY)).try_inverse().is_some());
                    // An affine matrix with a large translation is invertible.
                    let far = $M4::from_rotation_translation($Q::from_rotation_y(k), $V3::splat(1.0 / TINY));
                    prop_assert!(far.try_inverse().is_some());
                }

                #[test]
                fn scale_rotation_translation_round_trip(s in scale3(), q in unit_quat(), t in v3(), p in v3()) {
                    let m = $M4::from_scale_rotation_translation(s, q, t);
                    let (s2, q2, t2) = m.to_scale_rotation_translation().unwrap();
                    prop_assert_eq!(t2, t);
                    // A mirror is reported on X; the matrix is reproduced either way.
                    let back = $M4::from_scale_rotation_translation(s2, q2, t2);
                    prop_assert!(back.abs_diff_eq(m, EPS * 1e3));
                    prop_assert!(s2.abs().abs_diff_eq(s.abs(), EPS * 1e3));
                    // TRS order: scale, then rotation, then translation.
                    prop_assert!(m.transform_point3(p).abs_diff_eq(q * (s * p) + t, EPS * 1e5));
                    prop_assert!(m.transform_point3(p).abs_diff_eq(
                        ($M4::from_translation(t) * $M4::from_quat(q) * $M4::from_scale(s)).transform_point3(p), EPS * 1e5));
                    let inv = m.try_inverse().unwrap();
                    prop_assert!(inv.transform_point3(m.transform_point3(p)).abs_diff_eq(p, EPS * 1e5));
                }

                #[test]
                fn perspective_clip_space(fov in 0.2 as $T..2.8, aspect in 0.2 as $T..5.0, near in 0.01 as $T..10.0, ratio in 1.5 as $T..1e4) {
                    let far = near * ratio;
                    let p = $M4::perspective_rh(fov, aspect, near, far);
                    // Hand-derived: depth 0 at the near plane, 1 at the far plane, the frustum's
                    // edges at ±1.
                    let h = scalar::tan(fov * 0.5);
                    let at = |x: $T, y: $T, z: $T| p.project_point3($V3::new(x, y, z));
                    prop_assert!(scalar::abs(at(0.0, 0.0, -near).z) <= EPS * 10.0);
                    prop_assert!(scalar::abs(at(0.0, 0.0, -far).z - 1.0) <= EPS * 1e3);
                    let corner = at(near * h * aspect, near * h, -near);
                    prop_assert!(corner.abs_diff_eq($V3::new(1.0, 1.0, 0.0), EPS * 100.0), "{:?}", corner);
                    let corner = at(-far * h * aspect, -far * h, -far);
                    prop_assert!(corner.abs_diff_eq($V3::new(-1.0, -1.0, 1.0), EPS * 1e3), "{:?}", corner);
                    // The clip w is the view-space distance −z.
                    prop_assert_eq!(p.mul_vec($V4::new(0.0, 0.0, -near, 1.0)).w, near);
                    // Depth grows monotonically with distance.
                    prop_assert!(at(0.0, 0.0, -near * 1.1).z < at(0.0, 0.0, -near * 1.2).z);
                }

                #[test]
                fn reverse_z_infinite_clip_space(fov in 0.2 as $T..2.8, aspect in 0.2 as $T..5.0, near in 0.01 as $T..10.0, d in 1.0 as $T..1e6) {
                    let p = $M4::perspective_infinite_reverse_rh(fov, aspect, near);
                    let h = scalar::tan(fov * 0.5);
                    let at = |x: $T, y: $T, z: $T| p.project_point3($V3::new(x, y, z));
                    // Depth 1 at the near plane, near / distance beyond, toward 0 at infinity.
                    prop_assert_eq!(at(0.0, 0.0, -near).z, 1.0);
                    let z = -near * d;
                    prop_assert!(scalar::abs(at(0.0, 0.0, z).z - 1.0 / d) <= EPS * 10.0);
                    prop_assert!(at(0.0, 0.0, z).z > 0.0);
                    let corner = at(-z * h * aspect, -z * h, z);
                    prop_assert!(corner.abs_diff_eq($V3::new(1.0, 1.0, 1.0 / d), EPS * 100.0), "{:?}", corner);
                    // Unprojection through the inverse.
                    let inv = p.try_inverse().unwrap();
                    let back = inv.project_point3(at(1.0, -2.0, z));
                    prop_assert!(back.abs_diff_eq($V3::new(1.0, -2.0, z), scalar::abs(z) * EPS * 100.0), "{:?}", back);
                }

                #[test]
                fn orthographic_clip_space(l in -100.0 as $T..100.0, w in 0.1 as $T..100.0, b in -100.0 as $T..100.0, h in 0.1 as $T..100.0, near in -10.0 as $T..10.0, depth in 0.1 as $T..100.0) {
                    let (r, t, far) = (l + w, b + h, near + depth);
                    let p = $M4::orthographic_rh(l, r, b, t, near, far);
                    let lo = p.project_point3($V3::new(l, b, -near));
                    let hi = p.project_point3($V3::new(r, t, -far));
                    prop_assert!(lo.abs_diff_eq($V3::new(-1.0, -1.0, 0.0), EPS * 1e4), "{:?}", lo);
                    prop_assert!(hi.abs_diff_eq($V3::new(1.0, 1.0, 1.0), EPS * 1e4), "{:?}", hi);
                    prop_assert_eq!(p.w_axis.w, 1.0);
                }

                #[test]
                fn view_matrices(eye in v3(), dir in unit3(), up in unit3(), p in v3()) {
                    // Accuracy degrades as `up` approaches `dir` (the side vector is a short
                    // cross product); the identities are checked away from that case.
                    let well_posed = dir.cross(up).length() > 0.1;
                    if let Some(view) = $M4::try_look_to_rh(eye, dir, up).filter(|_| well_posed) {
                        // The eye goes to the origin, the view direction to −Z, distances keep.
                        prop_assert!(view.transform_point3(eye).abs_diff_eq($V3::ZERO, EPS * 1e3));
                        prop_assert!(view.transform_vector3(dir).abs_diff_eq($V3::FORWARD, EPS * 100.0));
                        prop_assert!(scalar::abs(view.transform_point3(p).distance($V3::ZERO) - p.distance(eye)) <= EPS * 1e4);
                        // Up stays in the upper half (+Y), right-handed basis.
                        prop_assert!(view.transform_vector3(up).y >= -EPS * 100.0);
                        prop_assert!(scalar::abs($M3::from_mat4(view).determinant() - 1.0) <= EPS * 100.0);
                        // look_at is look_to with target − eye; the rotation agrees with Quat.
                        let target = eye + dir * 3.0;
                        prop_assert!($M4::look_at_rh(eye, target, up).abs_diff_eq(view, EPS * 1e3 * (1.0 + eye.length())));
                        let q = $Q::look_to_rh(dir, up);
                        let rot = $M4 { w_axis: $V4::W, ..view };
                        prop_assert!($M4::from_quat(q).abs_diff_eq(rot, EPS * 100.0));
                    }
                    // Degenerate input: the total form keeps a rigid view, the try_ form says no.
                    prop_assert_eq!($M4::try_look_to_rh(eye, $V3::ZERO, up), None);
                    prop_assert_eq!($M4::try_look_to_rh(eye, dir, dir * -2.0), None);
                    let v = $M4::look_to_rh(eye, dir, dir);
                    prop_assert!(v.transform_point3(eye).abs_diff_eq($V3::ZERO, EPS * 1e3));
                    prop_assert!(v.transform_vector3(dir).abs_diff_eq($V3::FORWARD, EPS * 100.0));
                    prop_assert_eq!($M4::look_to_rh(eye, $V3::ZERO, up).transform_vector3($V3::FORWARD).z < 0.0, true);
                }

                #[test]
                fn affine2_identities(s in v2(), angle in angle(), t in v2(), sh in v2(), p in v2(), q in v2()) {
                    let s = s.abs() * 0.1 + $V2::splat(0.1);
                    let a = $A::from_scale_angle_translation(s, angle, t) * $A::from_shear(sh * 0.01);
                    let b = $A::from_angle(-angle) * $A::from_translation(q);
                    // Composition applies the right operand first, through the matrix form too.
                    prop_assert!((a * b).transform_point2(p).abs_diff_eq(a.transform_point2(b.transform_point2(p)), EPS * 1e5));
                    prop_assert!((a.to_mat3() * b.to_mat3()).abs_diff_eq((a * b).to_mat3(), EPS * 1e5));
                    prop_assert_eq!($A::from_mat3(a.to_mat3()), a);
                    prop_assert_eq!(a.to_mat3().transform_point2(p), a.transform_point2(p));
                    prop_assert_eq!(a.transform_vector2(p), a.matrix2 * p);
                    let inv = a.try_inverse().unwrap();
                    prop_assert!(inv.transform_point2(a.transform_point2(p)).abs_diff_eq(p, EPS * 1e5));
                    prop_assert!((a * inv).abs_diff_eq($A::IDENTITY, EPS * 1e4));
                    prop_assert_eq!($A::from_scale($V2::new(s.x, 0.0)).try_inverse(), None);
                }

                #[test]
                fn affine2_transform_rect_bounds_the_corners(a in v2(), b in v2(), angle in angle(), t in v2(), u in 0.0 as $T..=1.0, v in 0.0 as $T..=1.0) {
                    let r = $R::from_corners(a, b);
                    let x = $A::from_scale_angle_translation($V2::new(1.5, 0.5), angle, t);
                    let out = x.transform_rect(r);
                    if r.is_empty() {
                        prop_assert_eq!(out, $R::ZERO);
                    } else {
                        // Brute force: every transformed point of the rectangle lies inside the
                        // bounds (closed: the bounds of a half-open area), and each bound is
                        // reached by a corner.
                        let p = x.transform_point2(r.min + r.size() * $V2::new(u, v));
                        let tol = EPS * 1e3;
                        prop_assert!(p.x >= out.min.x - tol && p.x <= out.max.x + tol && p.y >= out.min.y - tol && p.y <= out.max.y + tol);
                        let corners = [r.min, $V2::new(r.max.x, r.min.y), $V2::new(r.min.x, r.max.y), r.max].map(|c| x.transform_point2(c));
                        prop_assert!(corners.iter().any(|c| c.x == out.min.x));
                        prop_assert!(corners.iter().any(|c| c.y == out.max.y));
                    }
                    // Translations and scales are exact.
                    let moved = $A::from_translation(t).transform_rect(r);
                    if !r.is_empty() {
                        prop_assert_eq!(moved, r.translate(t));
                    }
                }

                #[test]
                fn bytes_and_arrays(m in mat4(), q in unit_quat(), pad in 0usize..8) {
                    let mut buf = vec![0u8; $M4::BYTE_LEN + pad];
                    prop_assert_eq!(m.write_le_bytes(&mut buf), Some(()));
                    prop_assert_eq!($M4::from_le_bytes(&buf), Some(m));
                    prop_assert_eq!($M4::from_cols_array(m.to_cols_array()), m);
                    let a = m.to_cols_array();
                    for (k, chunk) in buf.chunks(size_of::<$T>()).take(16).enumerate() {
                        prop_assert_eq!($T::from_le_bytes(chunk.try_into().unwrap()), a[k]);
                    }
                    for c in 0..4 {
                        for r in 0..4 {
                            prop_assert_eq!(m.col(c).unwrap().get(r), m.row(r).unwrap().get(c));
                            prop_assert_eq!(m.transpose().col(c), m.row(c));
                        }
                    }
                    let m3 = $M3::from_mat4(m);
                    let mut b3 = vec![0u8; $M3::BYTE_LEN];
                    m3.write_le_bytes(&mut b3).unwrap();
                    prop_assert_eq!($M3::from_le_bytes(&b3), Some(m3));
                    let mut bq = [0u8; 32];
                    q.write_le_bytes(&mut bq).unwrap();
                    prop_assert_eq!($Q::from_le_bytes(&bq), Some(q));
                    prop_assert_eq!($Q::from_array(q.to_array()), q);
                    let a2 = $A::from_cols_array([a[0], a[1], a[2], a[3], a[4], a[5]]);
                    let mut ba = [0u8; 48];
                    a2.write_le_bytes(&mut ba).unwrap();
                    prop_assert_eq!($A::from_le_bytes(&ba), Some(a2));
                    prop_assert_eq!(a2.to_cols_array(), [a[0], a[1], a[2], a[3], a[4], a[5]]);
                }
            }
        }
    };
}

rotation_props!(f32_props, f32, Quat, Vec2, Vec3, Vec4, Mat2, Mat3, Mat4, Affine2, Rect, eps: 1e-6, tiny: 1e-8);
rotation_props!(f64_props, f64, DQuat, DVec2, DVec3, DVec4, DMat2, DMat3, DMat4, DAffine2, DRect, eps: 1e-14, tiny: 1e-60);

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// Widening is exact and narrowing rounds each component: the `f32` and `f64` types agree.
    #[test]
    fn precision_conversions(a in prop::array::uniform16(any::<u32>())) {
        let m = Mat4::from_cols_array(a.map(f32::from_bits));
        let same = |x: f32, y: f32| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        let back = m.as_dmat4().as_mat4().to_cols_array();
        prop_assert!(back.iter().zip(m.to_cols_array()).all(|(&x, y)| same(x, y)));
        prop_assert_eq!(DMat4::from(Mat4::IDENTITY), DMat4::IDENTITY);
        let m3 = Mat3::from_mat4(m);
        let back3 = m3.as_dmat3().as_mat3().to_cols_array();
        prop_assert!(back3.iter().zip(m3.to_cols_array()).all(|(&x, y)| same(x, y)));
        let m2 = Mat2::from_cols(m.x_axis.xy(), m.y_axis.xy());
        let back2 = DMat2::from(m2).as_mat2().to_cols_array();
        prop_assert!(back2.iter().zip(m2.to_cols_array()).all(|(&x, y)| same(x, y)));
        let q = Quat::from_vec4(m.x_axis);
        let bq = DQuat::from(q).as_quat().to_array();
        prop_assert!(bq.iter().zip(q.to_array()).all(|(&x, y)| same(x, y)));
        let af = Affine2::from_cols_array([a[0], a[1], a[2], a[3], a[4], a[5]].map(f32::from_bits));
        let ba = DAffine2::from(af).as_affine2().to_cols_array();
        prop_assert!(ba.iter().zip(af.to_cols_array()).all(|(&x, y)| same(x, y)));
        let _ = (DMat3::IDENTITY, DVec4::W);
    }

    /// `Mat3::write_wgsl_bytes` writes three 16-byte columns with zero padding (DECISIONS #25).
    #[test]
    fn mat3_wgsl_layout(a in prop::array::uniform9(any::<u32>())) {
        let m = Mat3::from_cols_array(a.map(f32::from_bits));
        let mut buf = [0xffu8; 52];
        prop_assert_eq!(m.write_wgsl_bytes(&mut buf), Some(()));
        for (k, col) in [m.x_axis, m.y_axis, m.z_axis].into_iter().enumerate() {
            let at = k * 16;
            let mut packed = [0u8; 12];
            col.write_le_bytes(&mut packed).unwrap();
            prop_assert_eq!(&buf[at..at + 12], &packed[..]);
            prop_assert_eq!(&buf[at + 12..at + 16], &[0u8; 4][..]);
        }
        prop_assert_eq!(&buf[48..], &[0xffu8; 4][..]);
        prop_assert_eq!(m.write_wgsl_bytes(&mut buf[..47]), None);
    }
}

/// Values pinned by hand: the conventions of DECISIONS #8 and #25 in single cases.
#[test]
fn conventions() {
    let half_pi = core::f32::consts::FRAC_PI_2;
    // Positive angles are counter-clockwise looking down the axis toward the origin.
    assert!((Quat::from_rotation_x(half_pi) * Vec3::Y).abs_diff_eq(Vec3::Z, 1e-6));
    assert!((Quat::from_rotation_y(half_pi) * Vec3::Z).abs_diff_eq(Vec3::X, 1e-6));
    assert!((Quat::from_rotation_z(half_pi) * Vec3::X).abs_diff_eq(Vec3::Y, 1e-6));
    // Yaw left (+), pitch up (+), roll: the camera's YXZ.
    let yaw_left = Quat::from_euler(half_pi, 0.0, 0.0);
    assert!((yaw_left * Vec3::FORWARD).abs_diff_eq(Vec3::NEG_X, 1e-6));
    let pitch_up = Quat::from_euler(0.0, 0.5, 0.0);
    assert!((pitch_up * Vec3::FORWARD).y > 0.0);
    // Intrinsic: pitch happens about the yawed X axis.
    let q = Quat::from_euler(half_pi, 0.5, 0.0);
    let f = q * Vec3::FORWARD;
    assert!(f.y > 0.0 && f.x < 0.0 && f.z.abs() < 1e-6);
    // glTF facing: +Z authored models face −Z after the flip.
    assert!((Quat::FACING_FLIP * Vec3::Z).abs_diff_eq(Vec3::FORWARD, 1e-6));
    assert_eq!(Quat::FACING_FLIP * Quat::FACING_FLIP, -Quat::IDENTITY);
    // Column-major: the translation lives in `w_axis`, `a * b` applies `b` first.
    let t = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(t.w_axis, Vec4::new(1.0, 2.0, 3.0, 1.0));
    let s = Mat4::from_scale(Vec3::splat(2.0));
    assert_eq!(
        (t * s).transform_point3(Vec3::ONE),
        Vec3::new(3.0, 4.0, 5.0)
    );
    assert_eq!(
        (s * t).transform_point3(Vec3::ONE),
        Vec3::new(4.0, 6.0, 8.0)
    );
    assert_eq!(t.to_cols_array()[12..15], [1.0, 2.0, 3.0]);
    // The view looks down −Z: a point in front of the camera has negative view z and a
    // positive clip w; reverse-Z puts it at depth in 0..1.
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::UP);
    let proj = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1);
    let clip = (proj * view).mul_vec(Vec4::new(0.0, 0.0, 0.0, 1.0));
    assert!(clip.w > 0.0);
    assert!((clip.z / clip.w - 0.01).abs() < 1e-6);
    // +Y up in clip space: a point above the target projects to positive y.
    assert!((proj * view).project_point3(Vec3::Y).y > 0.0);
    // Front faces are counter-clockwise: X, Y in view stay X, Y on screen (no mirror).
    let a = (proj * view).project_point3(Vec3::ZERO);
    let b = (proj * view).project_point3(Vec3::X);
    let c = (proj * view).project_point3(Vec3::Y);
    let cross_z = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    assert!(cross_z > 0.0);
}

/// Degenerate inputs of the total functions: no panic, the documented result.
#[test]
fn degenerate_inputs() {
    assert_eq!(Mat4::NAN.try_inverse(), None);
    assert_eq!(Mat4::from_scale(Vec3::splat(f32::MAX)).try_inverse(), None);
    assert_eq!(Mat3::ZERO.try_inverse(), None);
    assert_eq!(Mat2::NAN.try_inverse(), None);
    assert_eq!(Mat4::NAN.to_scale_rotation_translation(), None);
    assert_eq!(
        Mat4::from_scale(Vec3::new(1.0, 1.0, 0.0)).to_scale_rotation_translation(),
        None
    );
    assert_eq!(Mat4::IDENTITY.col(4), None);
    assert_eq!(Mat4::IDENTITY.row(4), None);
    assert_eq!(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0).try_normalize(), None);
    assert_eq!(Quat::IDENTITY.to_axis_angle(), (Vec3::X, 0.0));
    assert_eq!(Quat::from_rotation_arc(Vec3::Y, Vec3::Y), Quat::IDENTITY);
    assert!(Quat::look_to_rh(Vec3::ZERO, Vec3::ZERO).is_normalized());
    assert!(Quat::look_to_rh(Vec3::NAN, Vec3::Y).is_normalized());
    assert_eq!(Quat::try_look_to_rh(Vec3::NAN, Vec3::Y), None);
    // A projection of degenerate parameters is not checked, but never panics.
    let _ = Mat4::perspective_rh(0.0, 0.0, 1.0, 1.0);
    let _ = Mat4::orthographic_rh(1.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    assert_eq!(
        Mat4::perspective_rh(1.0, 1.0, 1.0, 10.0).try_project_point3(Vec3::new(1.0, 1.0, 0.0)),
        None
    );
    assert_eq!(
        Affine2::NAN.transform_rect(Rect::from_min_max(Vec2::ZERO, Vec2::ONE)),
        Rect::ZERO
    );
    assert_eq!(Affine2::ZERO.try_inverse(), None);
    assert_eq!(DAffine2::IDENTITY.transform_rect(DRect::ZERO), DRect::ZERO);
}
