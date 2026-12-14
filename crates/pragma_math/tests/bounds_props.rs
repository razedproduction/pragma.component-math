//! Property tests of the bounds and queries against brute-force oracles (DECISIONS #17, #31).
//!
//! Every query is checked against an independent reference evaluated in `f64`: ray casts
//! against the faces of the box, the quadratic of the sphere, the plane and barycentric
//! coordinates of the triangle; frustum tests against the clip-space inequalities of the
//! view-projection matrix itself (`−w ≤ x, y ≤ w`, `0 ≤ z ≤ w`) on corners and sample points;
//! `Aabb::transform` against the box of the eight transformed corners. Borderline cases are
//! decided by margins: a hit of a slightly shrunk bound must be a hit, a miss of a slightly
//! grown one must be a miss.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test code: the library's no-panic lints do not apply to the harness"
)]

use pragma_math::{
    Aabb, Affine3, Containment, DAabb, DAffine3, DFrustum, DMat3, DMat4, DPlane, DQuat, DRay,
    DSphere, DVec3, Frustum, Mat3, Mat4, Plane, Quat, Ray, Sphere, Vec3,
};
use proptest::prelude::*;

// ---------------------------------------------------------------------------------------------
// f64 oracles on plain arrays.
// ---------------------------------------------------------------------------------------------

type P = [f64; 3];

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: P, k: f64) -> P {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: P, b: P) -> P {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The first `t ≥ 0` where the ray meets the closed box, by trying every face.
fn oracle_ray_box(o: P, d: P, lo: P, hi: P) -> Option<f64> {
    let inside = |p: P| (0..3).all(|a| lo[a] <= p[a] && p[a] <= hi[a]);
    if inside(o) {
        return Some(0.0);
    }
    let mut best: Option<f64> = None;
    for a in 0..3 {
        if d[a] == 0.0 {
            continue;
        }
        for f in [lo[a], hi[a]] {
            let t = (f - o[a]) / d[a];
            if t < 0.0 {
                continue;
            }
            let p = add(o, mul(d, t));
            let on_face = (0..3).all(|b| b == a || (lo[b] <= p[b] && p[b] <= hi[b]));
            if on_face {
                best = Some(best.map_or(t, |x: f64| x.min(t)));
            }
        }
    }
    best
}

/// The near root `t ≥ 0` of `|o + t·d − c|² = r²` (0 inside), by the textbook formula.
fn oracle_ray_sphere(o: P, d: P, c: P, r: f64) -> Option<f64> {
    let m = sub(o, c);
    let (a, b, k) = (dot(d, d), 2.0 * dot(m, d), dot(m, m) - r * r);
    if k <= 0.0 {
        return Some(0.0);
    }
    let disc = b * b - 4.0 * a * k;
    if disc < 0.0 {
        return None;
    }
    let t = (-b - libm::sqrt(disc)) / (2.0 * a);
    if t >= 0.0 { Some(t) } else { None }
}

/// The ray against the triangle: the plane hit, then the barycentric coordinates by areas.
fn oracle_ray_triangle(o: P, d: P, a: P, b: P, c: P) -> Option<f64> {
    let n = cross(sub(b, a), sub(c, a));
    let nn = dot(n, n);
    let denom = dot(n, d);
    if nn == 0.0 || denom == 0.0 {
        return None;
    }
    let t = dot(n, sub(a, o)) / denom;
    if t < 0.0 {
        return None;
    }
    let p = add(o, mul(d, t));
    let w = |x: P, y: P| dot(cross(sub(y, x), sub(p, x)), n) / nn;
    let (u, v, s) = (w(b, c), w(c, a), w(a, b));
    if u >= 0.0 && v >= 0.0 && s >= 0.0 {
        Some(t)
    } else {
        None
    }
}

/// The clip-space margin of `p` under `m` (column-major 16 values): positive inside the
/// frustum `−w ≤ x, y ≤ w`, `0 ≤ z ≤ w`, `w > 0`, in units of `w` (NDC).
fn clip_margin(m: &[f64; 16], p: P) -> f64 {
    let c: [f64; 4] =
        core::array::from_fn(|r| m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
    let w = c[3];
    if w <= 0.0 {
        return -1.0;
    }
    let ms = [w - c[0], w + c[0], w - c[1], w + c[1], c[2], w - c[2]];
    ms.into_iter().fold(f64::INFINITY, f64::min) / w
}

/// Points on a sphere: 64 directions of a Fibonacci spiral.
fn sphere_samples(c: P, r: f64) -> Vec<P> {
    (0..64)
        .map(|i| {
            let y = 1.0 - (f64::from(i) + 0.5) / 32.0;
            let rad = libm::sqrt(1.0 - y * y);
            let phi = f64::from(i) * 2.399_963_229_728_653;
            add(c, mul([libm::cos(phi) * rad, y, libm::sin(phi) * rad], r))
        })
        .collect()
}

/// A grid of `n³` points of a box, corners included.
fn box_grid(lo: P, hi: P, n: usize) -> Vec<P> {
    let mut v = Vec::new();
    let f = |a: usize, k: usize| lo[a] + (hi[a] - lo[a]) * (k as f64) / ((n - 1) as f64);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                v.push([f(0, i), f(1, j), f(2, k)]);
            }
        }
    }
    v
}

macro_rules! bounds_props {
    ($m:ident, $T:ident, $Q:ident, $V3:ident, $M3:ident, $M4:ident, $A:ident, $Aabb:ident,
     $Sphere:ident, $Plane:ident, $Ray:ident, $Frustum:ident, tol: $tol:expr) => {
        mod $m {
            use super::*;

            /// The margin by which borderline cases are excluded, in the units of the scene
            /// (coordinates up to ~20).
            const TOL: f64 = $tol;

            fn p(v: $V3) -> P {
                [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
            }
            fn coord() -> impl Strategy<Value = $T> {
                -10.0 as $T..10.0
            }
            fn v3() -> impl Strategy<Value = $V3> {
                (coord(), coord(), coord()).prop_map(|(x, y, z)| $V3::new(x, y, z))
            }
            fn aabb() -> impl Strategy<Value = $Aabb> {
                (v3(), (0.1 as $T..4.0, 0.1 as $T..4.0, 0.1 as $T..4.0))
                    .prop_map(|(c, (x, y, z))| $Aabb::from_center_half_extents(c, $V3::new(x, y, z)))
            }
            fn sphere() -> impl Strategy<Value = $Sphere> {
                (v3(), 0.1 as $T..4.0).prop_map(|(c, r)| $Sphere::new(c, r))
            }
            /// A ray from a random point toward a random point near the origin (so roughly
            /// half the casts hit), with a unit or a scaled direction.
            fn ray() -> impl Strategy<Value = $Ray> {
                (v3(), v3(), prop_oneof![Just(1.0 as $T), 0.1 as $T..5.0]).prop_map(|(o, t, k)| {
                    let d = (t * 0.3 - o * 2.0).normalize_or($V3::X) * k;
                    $Ray::new(o * 2.0, d)
                })
            }
            fn unit_quat() -> impl Strategy<Value = $Q> {
                (-4.0 as $T..4.0, -4.0 as $T..4.0, -4.0 as $T..4.0)
                    .prop_map(|(a, b, c)| $Q::from_euler(a, b, c))
            }
            fn trs() -> impl Strategy<Value = $A> {
                (
                    (0.2 as $T..3.0, 0.2 as $T..3.0, 0.2 as $T..3.0),
                    unit_quat(),
                    v3(),
                )
                    .prop_map(|((x, y, z), r, t)| $A::from_scale_rotation_translation($V3::new(x, y, z), r, t))
            }
            /// A view-projection of one of the three projections, a camera looking at a point
            /// near the origin.
            fn view_proj() -> impl Strategy<Value = $M4> {
                (v3(), v3(), 0usize..3, 0.4 as $T..2.0, 0.5 as $T..2.0).prop_map(|(eye, at, k, fov, aspect)| {
                    let view = $M4::look_at_rh(eye * 2.0, at * 0.2, $V3::UP);
                    let proj = match k {
                        0 => $M4::perspective_infinite_reverse_rh(fov, aspect, 0.1),
                        1 => $M4::perspective_rh(fov, aspect, 0.1, 30.0),
                        _ => $M4::orthographic_rh(-6.0, 6.0, -4.0, 4.0, 0.5, 30.0),
                    };
                    proj * view
                })
            }
            fn mat_f64(m: $M4) -> [f64; 16] {
                let a = m.to_cols_array();
                core::array::from_fn(|i| f64::from(a[i]))
            }
            fn inflate_box(b: $Aabb, k: f64) -> (P, P) {
                (sub(p(b.min), [k; 3]), add(p(b.max), [k; 3]))
            }

            proptest! {
                #![proptest_config(ProptestConfig { cases: 2048, max_global_rejects: 1 << 20, ..ProptestConfig::default() })]

                #[test]
                fn ray_aabb_against_faces(r in ray(), b in aabb()) {
                    let (o, d) = (p(r.origin), p(r.direction));
                    let got = r.intersect_aabb(b);
                    let (slo, shi) = inflate_box(b, -TOL);
                    let (glo, ghi) = inflate_box(b, TOL);
                    let shrunk = oracle_ray_box(o, d, slo, shi);
                    let grown = oracle_ray_box(o, d, glo, ghi);
                    if shrunk.is_some() { prop_assert!(got.is_some(), "missed a sure hit"); }
                    if grown.is_none() { prop_assert!(got.is_none(), "hit a sure miss"); }
                    if let Some(t) = got {
                        let t = f64::from(t);
                        let k = libm::sqrt(dot(d, d));
                        prop_assert!(grown.unwrap() <= t + TOL * 10.0 / k);
                        if let Some(ts) = shrunk {
                            prop_assert!(t <= ts + TOL * 10.0 / k);
                        }
                        prop_assert!(b.inflate(TOL as $T).contains_point(r.at(t as $T)));
                    }
                }

                #[test]
                fn ray_sphere_against_quadratic(r in ray(), s in sphere()) {
                    let (o, d, c) = (p(r.origin), p(r.direction), p(s.center));
                    let rad = f64::from(s.radius);
                    let got = r.intersect_sphere(s);
                    let shrunk = oracle_ray_sphere(o, d, c, rad - TOL);
                    let grown = oracle_ray_sphere(o, d, c, rad + TOL);
                    if shrunk.is_some() { prop_assert!(got.is_some(), "missed a sure hit"); }
                    if grown.is_none() { prop_assert!(got.is_none(), "hit a sure miss"); }
                    if let Some(t) = got {
                        let t = f64::from(t);
                        let k = libm::sqrt(dot(d, d));
                        prop_assert!(grown.unwrap() <= t + TOL * 10.0 / k);
                        if let Some(ts) = shrunk {
                            prop_assert!(t <= ts + TOL * 10.0 / k);
                        }
                    }
                }

                #[test]
                fn ray_plane_against_formula(r in ray(), n in v3(), q in v3()) {
                    let Some(n) = n.try_normalize() else { return Ok(()) };
                    let pl = $Plane::from_point_normal(q, n);
                    let (o, d) = (p(r.origin), p(r.direction));
                    let denom = dot(p(n), d);
                    prop_assume!(denom.abs() > 1e-3);
                    let t = dot(p(n), sub(p(q), o)) / denom;
                    match r.intersect_plane(pl) {
                        Some(got) => {
                            prop_assert!(t >= -TOL);
                            prop_assert!((f64::from(got) - t).abs() <= TOL * (1.0 + t.abs()) / denom.abs());
                        }
                        None => prop_assert!(t <= TOL),
                    }
                }

                #[test]
                fn ray_triangle_against_barycentrics(r in ray(), a in v3(), b in v3(), c in v3()) {
                    let (pa, pb, pc) = (p(a), p(b), p(c));
                    let n = cross(sub(pb, pa), sub(pc, pa));
                    let area = libm::sqrt(dot(n, n));
                    prop_assume!(area > 1.0);
                    let (o, d) = (p(r.origin), p(r.direction));
                    prop_assume!(dot(n, d).abs() > 1e-2 * area * libm::sqrt(dot(d, d)));
                    let g = mul(add(add(pa, pb), pc), 1.0 / 3.0);
                    let scaled = |k: f64| {
                        let f = |x: P| add(g, mul(sub(x, g), k));
                        oracle_ray_triangle(o, d, f(pa), f(pb), f(pc))
                    };
                    let got = r.intersect_triangle(a, b, c);
                    if let (Some(x), Some(y)) = (got, r.intersect_triangle(a, c, b)) {
                        // Two-sided: the other winding hits at the same point, up to rounding.
                        prop_assert!((f64::from(x) - f64::from(y)).abs() <= TOL * (1.0 + f64::from(x)));
                    }
                    if scaled(1.0 - 1e-3).is_some() { prop_assert!(got.is_some(), "missed a sure hit"); }
                    if scaled(1.0 + 1e-3).is_none() { prop_assert!(got.is_none(), "hit a sure miss"); }
                    if let (Some(t), Some(want)) = (got, scaled(1.0)) {
                        prop_assert!((f64::from(t) - want).abs() <= TOL * (1.0 + want));
                    }
                }

                #[test]
                fn box_and_sphere_overlaps(a in aabb(), b in aabb(), s in sphere(), s2 in sphere()) {
                    // Box–box: a sampled point of `a` inside `b` is an intersection, and an
                    // intersection has its middle in both.
                    let hit = a.intersects_aabb(b);
                    prop_assert_eq!(hit, b.intersects_aabb(a));
                    prop_assert_eq!(hit, a.intersect(b).is_some());
                    let (lo, hi) = (p(a.min), p(a.max));
                    if box_grid(lo, hi, 5).iter().any(|&q| b.contains_point($V3::new(q[0] as $T, q[1] as $T, q[2] as $T))) {
                        prop_assert!(hit);
                    }
                    if let Some(i) = a.intersect(b) {
                        prop_assert!(a.contains_aabb(i) && b.contains_aabb(i));
                    }
                    prop_assert!(a.union(b).contains_aabb(a) && a.union(b).contains_aabb(b));
                    // Sphere–box: the distance to the box by per-axis excess.
                    let c = p(s.center);
                    let ex: f64 = (0..3)
                        .map(|k| (lo[k] - c[k]).max(0.0).max(c[k] - hi[k]))
                        .map(|e| e * e)
                        .sum::<f64>();
                    let dist = libm::sqrt(ex);
                    let r = f64::from(s.radius);
                    if dist < r - TOL { prop_assert!(s.intersects_aabb(a)); }
                    if dist > r + TOL { prop_assert!(!s.intersects_aabb(a)); }
                    // Sphere–sphere.
                    let dd = libm::sqrt(dot(sub(c, p(s2.center)), sub(c, p(s2.center))));
                    let rr = r + f64::from(s2.radius);
                    if dd < rr - TOL { prop_assert!(s.intersects_sphere(s2)); }
                    if dd > rr + TOL { prop_assert!(!s.intersects_sphere(s2)); }
                    // The bounding sphere of a box contains its corners.
                    let bs = $Sphere::from_aabb(a);
                    for q in a.corners() {
                        prop_assert!((q - bs.center).length() <= bs.radius);
                    }
                }

                #[test]
                fn aabb_transform_is_the_box_of_the_corners(b in aabb(), m in trs(), sh in -0.5 as $T..0.5) {
                    let m = m * $A::from_mat3($M3::from_cols($V3::X, $V3::new(sh, 1.0, 0.0), $V3::Z));
                    let got = b.transform(m);
                    let mut lo = [f64::INFINITY; 3];
                    let mut hi = [f64::NEG_INFINITY; 3];
                    for q in b.corners() {
                        let t = p(m.transform_point3(q));
                        for k in 0..3 {
                            lo[k] = lo[k].min(t[k]);
                            hi[k] = hi[k].max(t[k]);
                        }
                    }
                    let scale = 1.0 + lo.iter().chain(hi.iter()).fold(0.0f64, |a, &x| a.max(x.abs()));
                    for k in 0..3 {
                        prop_assert!((p(got.min)[k] - lo[k]).abs() <= TOL * scale);
                        prop_assert!((p(got.max)[k] - hi[k]).abs() <= TOL * scale);
                    }
                }

                #[test]
                fn bounds_of_point_sets(pts in prop::collection::vec(v3(), 1..24), m in trs()) {
                    let b = $Aabb::try_from_points(&pts).unwrap();
                    prop_assert!(pts.iter().all(|&q| b.contains_point(q)));
                    for k in 0..3 {
                        let get = |v: $V3| [v.x, v.y, v.z][k];
                        prop_assert!(pts.iter().any(|&q| get(q) == get(b.min)));
                        prop_assert!(pts.iter().any(|&q| get(q) == get(b.max)));
                    }
                    let s = $Sphere::try_from_points(&pts).unwrap();
                    prop_assert!(pts.iter().all(|&q| s.contains_point(q)));
                    // A transformed sphere (no shear) bounds the transformed points.
                    let ts = s.transform(m);
                    for q in &pts {
                        let t = m.transform_point3(*q);
                        prop_assert!((t - ts.center).length() <= ts.radius * (1.0 + 1e3 * <$T>::EPSILON) + TOL as $T);
                    }
                }

                #[test]
                fn plane_through_points(a in v3(), b in v3(), c in v3(), q in v3()) {
                    let n = cross(sub(p(b), p(a)), sub(p(c), p(a)));
                    prop_assume!(dot(n, n) > 1e-2);
                    let pl = $Plane::try_from_points(a, b, c).unwrap();
                    prop_assert!(pl.normal.is_normalized());
                    for x in [a, b, c] {
                        prop_assert!(pl.signed_distance(x).abs() <= (TOL * 10.0) as $T);
                    }
                    prop_assert!(dot(p(pl.normal), n) > 0.0, "counter-clockwise faces the normal");
                    prop_assert!(pl.signed_distance(pl.project_point(q)).abs() <= (TOL * 10.0) as $T);
                }

                #[test]
                fn frustum_against_clip_space(vp in view_proj(), q in v3(), b in aabb(), s in sphere()) {
                    let f = $Frustum::from_view_projection(vp);
                    let m = mat_f64(vp);
                    let margin = |x: P| clip_margin(&m, x);
                    // Points (spread over a larger region than the bounds).
                    let pt = p(q * 2.0);
                    let mg = margin(pt);
                    if mg > TOL { prop_assert!(f.contains_point(q * 2.0)); }
                    if mg < -TOL { prop_assert!(!f.contains_point(q * 2.0)); }
                    // Boxes.
                    let (lo, hi) = (p(b.min), p(b.max));
                    let corners: Vec<P> = box_grid(lo, hi, 2);
                    let grid = box_grid(lo, hi, 5);
                    match f.test_aabb(b) {
                        Containment::Inside => prop_assert!(corners.iter().all(|&x| margin(x) >= -TOL)),
                        Containment::Outside => prop_assert!(grid.iter().all(|&x| margin(x) <= TOL)),
                        Containment::Intersecting => {}
                    }
                    if corners.iter().all(|&x| margin(x) > TOL) {
                        prop_assert_eq!(f.test_aabb(b), Containment::Inside);
                    }
                    if grid.iter().any(|&x| margin(x) > TOL) {
                        prop_assert!(f.test_aabb(b) != Containment::Outside);
                    }
                    prop_assert_eq!(f.intersects_aabb(b), f.test_aabb(b) != Containment::Outside);
                    // Spheres.
                    let (c, r) = (p(s.center), f64::from(s.radius));
                    let surface = sphere_samples(c, r);
                    let inner = sphere_samples(c, r * 0.5);
                    match f.test_sphere(s) {
                        Containment::Inside => prop_assert!(surface.iter().all(|&x| margin(x) >= -TOL)),
                        Containment::Outside => {
                            prop_assert!(margin(c) <= TOL);
                            prop_assert!(surface.iter().chain(inner.iter()).all(|&x| margin(x) <= TOL));
                        }
                        Containment::Intersecting => {}
                    }
                    if surface.iter().chain([c].iter()).any(|&x| margin(x) > TOL) {
                        prop_assert!(f.test_sphere(s) != Containment::Outside);
                    }
                    prop_assert_eq!(f.intersects_sphere(s), f.test_sphere(s) != Containment::Outside);
                }

                #[test]
                fn projected_radius_on_axis(d in 2.0 as $T..100.0, r in 0.1 as $T..1.9, fov in 0.3 as $T..2.5) {
                    let s = $Sphere::new($V3::new(0.0, 0.0, -d), r);
                    let proj = $M4::perspective_infinite_reverse_rh(fov, 1.0, 0.1);
                    let h = 1.0 / libm::tan(f64::from(fov) * 0.5);
                    let want = h * libm::tan(libm::asin(f64::from(r) / f64::from(d)));
                    let got = f64::from(s.projected_radius(proj));
                    prop_assert!((got - want).abs() <= TOL * want, "{} vs {}", got, want);
                    // The image of the tangent cone's edge, through the matrix itself.
                    let theta = libm::asin(f64::from(r) / f64::from(d));
                    let edge = $V3::new(0.0, (libm::tan(theta) * f64::from(d)) as $T, -d);
                    let ndc = proj.project_point3(edge).y;
                    prop_assert!((f64::from(ndc) - want).abs() <= TOL * want);
                    let ortho = $M4::orthographic_rh(-2.0, 2.0, -4.0, 4.0, 0.0, 10.0);
                    prop_assert!((f64::from(s.projected_radius(ortho)) - f64::from(r) * 0.25).abs() <= TOL);
                }
            }
        }
    };
}

bounds_props!(f32_props, f32, Quat, Vec3, Mat3, Mat4, Affine3, Aabb, Sphere, Plane, Ray, Frustum, tol: 2e-3);
bounds_props!(f64_props, f64, DQuat, DVec3, DMat3, DMat4, DAffine3, DAabb, DSphere, DPlane, DRay, DFrustum, tol: 1e-6);
