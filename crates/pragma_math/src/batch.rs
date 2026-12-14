//! Batch functions over slices (DECISIONS #12, #19, #31).
//!
//! The hot loops of an engine — transforming points and bounds, culling, composing transforms —
//! over whole slices: each loop body is the scalar function, so the result for every element is
//! **bit-identical** to calling that function on it, and no reduction crosses elements, so a
//! caller may split a slice into tasks of any size and get the same bits on 1 or N workers
//! (DECISIONS #2). Inputs come as arrays of structs or, for culling, as separate slices
//! (structure of arrays: `centers`, `radii`), the layout the renderer culls from.
//!
//! Every function checks that the lengths of its slices agree and returns `None`, writing
//! nothing, if they do not (as [`scalar::sin_cos_slice`](crate::scalar::sin_cos_slice);
//! DECISIONS #13). The output may not alias an input: the borrow checker enforces it.

use crate::{
    Aabb, Affine3, DAabb, DAffine3, DFrustum, DSphere, DTransform, DVec3, Frustum, Sphere,
    Transform, Vec3,
};

/// `Some(())` if every length equals the first.
#[inline]
fn same_len(lens: &[usize]) -> Option<()> {
    let first = lens.first().copied().unwrap_or(0);
    if lens.iter().all(|&l| l == first) {
        Some(())
    } else {
        None
    }
}

macro_rules! batch {
    ($T:ident, $V3:ident, $M4:ident, $A:ident, $Tr:ident, $Aabb:ident, $Sphere:ident, $Frustum:ident) => {
        impl $A {
            /// [`transform_point3`](Self::transform_point3) of every point:
            /// `out[i] = self.transform_point3(points[i])`. `None`, writing nothing, if the
            /// lengths differ.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "let a = A::from_translation(V3::X);", "let mut out = [V3::ZERO; 2];", "assert_eq!(a.transform_points(&[V3::ZERO, V3::Y], &mut out), Some(()));", "assert_eq!(out, [V3::X, V3::new(1.0, 1.0, 0.0)]);", "assert_eq!(a.transform_points(&[V3::ZERO], &mut out), None);")]
            #[inline]
            pub fn transform_points(self, points: &[$V3], out: &mut [$V3]) -> Option<()> {
                same_len(&[points.len(), out.len()])?;
                for (o, &p) in out.iter_mut().zip(points) {
                    *o = self.transform_point3(p);
                }
                Some(())
            }

            /// [`transform_vector3`](Self::transform_vector3) of every vector. `None`, writing
            /// nothing, if the lengths differ.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "let a = A::from_translation(V3::X);", "let mut out = [V3::ZERO; 1];", "assert_eq!(a.transform_vectors(&[V3::Y], &mut out), Some(()));", "assert_eq!(out, [V3::Y]);")]
            #[inline]
            pub fn transform_vectors(self, vectors: &[$V3], out: &mut [$V3]) -> Option<()> {
                same_len(&[vectors.len(), out.len()])?;
                for (o, &v) in out.iter_mut().zip(vectors) {
                    *o = self.transform_vector3(v);
                }
                Some(())
            }

            #[doc = concat!("[`", stringify!($Aabb), "::transform`] of every box by `self`. `None`, writing nothing, if the")]
            /// lengths differ.
            ///
            #[doc = exm!([$A as A, $Aabb as B, $V3 as V3], $T, "let a = A::from_translation(V3::X);", "let mut out = [B::EMPTY; 1];", "assert_eq!(a.transform_aabbs(&[B::from_min_max(V3::ZERO, V3::ONE)], &mut out), Some(()));", "assert_eq!(out[0], B::from_min_max(V3::X, V3::new(2.0, 1.0, 1.0)));")]
            #[inline]
            pub fn transform_aabbs(self, aabbs: &[$Aabb], out: &mut [$Aabb]) -> Option<()> {
                same_len(&[aabbs.len(), out.len()])?;
                for (o, &b) in out.iter_mut().zip(aabbs) {
                    *o = b.transform(self);
                }
                Some(())
            }

            /// `out[i] = lhs[i] * rhs[i]` ([`mul_affine`](Self::mul_affine)) — one level of a
            /// hierarchy: `parents` worlds times `locals`. The order of propagation through a
            /// tree is the caller's (the runtime's). `None`, writing nothing, if the lengths
            /// differ.
            ///
            #[doc = exm!([$A as A, $V3 as V3], $T, "let parents = [A::from_translation(V3::X); 2];", "let locals = [A::IDENTITY, A::from_translation(V3::Y)];", "let mut out = [A::IDENTITY; 2];", "assert_eq!(A::mul_transforms(&parents, &locals, &mut out), Some(()));", "assert_eq!(out[1].translation, V3::new(1.0, 1.0, 0.0));")]
            #[inline]
            pub fn mul_transforms(lhs: &[Self], rhs: &[Self], out: &mut [Self]) -> Option<()> {
                same_len(&[lhs.len(), rhs.len(), out.len()])?;
                for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                    *o = a.mul_affine(b);
                }
                Some(())
            }
        }

        impl $Tr {
            /// `out[i] = lhs[i] * rhs[i]` ([`mul_transform`](Self::mul_transform), the TRS
            /// product). `None`, writing nothing, if the lengths differ.
            ///
            #[doc = exm!([$Tr as Tr, $V3 as V3], $T, "let mut out = [Tr::IDENTITY; 1];", "assert_eq!(Tr::mul_transforms(&[Tr::from_translation(V3::X)], &[Tr::from_scale(V3::splat(2.0))], &mut out), Some(()));", "assert_eq!(out[0].transform_point3(V3::ONE), V3::new(3.0, 2.0, 2.0));")]
            #[inline]
            pub fn mul_transforms(lhs: &[Self], rhs: &[Self], out: &mut [Self]) -> Option<()> {
                same_len(&[lhs.len(), rhs.len(), out.len()])?;
                for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                    *o = a.mul_transform(b);
                }
                Some(())
            }

            /// [`to_affine`](Self::to_affine) of every transform: local TRS to the matrices a
            /// hierarchy propagates. `None`, writing nothing, if the lengths differ.
            ///
            #[doc = exm!([$Tr as Tr, $A as A, $V3 as V3], $T, "let mut out = [A::IDENTITY; 1];", "assert_eq!(Tr::to_affines(&[Tr::from_translation(V3::X)], &mut out), Some(()));", "assert_eq!(out[0], A::from_translation(V3::X));")]
            #[inline]
            pub fn to_affines(transforms: &[Self], out: &mut [$A]) -> Option<()> {
                same_len(&[transforms.len(), out.len()])?;
                for (o, &t) in out.iter_mut().zip(transforms) {
                    *o = t.to_affine();
                }
                Some(())
            }
        }

        impl $Frustum {
            /// `visible[i] = self.intersects_sphere(spheres[i])`: the culling mask (`false` =
            /// culled). `None`, writing nothing, if the lengths differ.
            ///
            #[doc = exm!([$Frustum as F, $Sphere as S, $M4 as M4, $V3 as V3], $T, "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "let spheres = [S::new(V3::new(0.0, 0.0, -5.0), 0.5), S::new(V3::new(5.0, 0.0, -5.0), 0.5)];", "let mut visible = [false; 2];", "assert_eq!(f.cull_spheres(&spheres, &mut visible), Some(()));", "assert_eq!(visible, [true, false]);", "assert_eq!(f.cull_spheres(&spheres, &mut visible[..1]), None);")]
            #[inline]
            pub fn cull_spheres(&self, spheres: &[$Sphere], visible: &mut [bool]) -> Option<()> {
                same_len(&[spheres.len(), visible.len()])?;
                for (v, &s) in visible.iter_mut().zip(spheres) {
                    *v = self.intersects_sphere(s);
                }
                Some(())
            }

            /// [`cull_spheres`](Self::cull_spheres) over separate slices of centers and radii
            /// (structure of arrays): `visible[i] = self.intersects_sphere(Sphere::new(centers[i],
            /// radii[i]))`. `None`, writing nothing, if the lengths differ.
            ///
            #[doc = exm!([$Frustum as F, $M4 as M4, $V3 as V3], $T, "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "let centers = [V3::new(0.0, 0.0, -5.0), V3::new(5.0, 0.0, -5.0)];", "let mut visible = [false; 2];", "assert_eq!(f.cull_spheres_soa(&centers, &[0.5, 0.5], &mut visible), Some(()));", "assert_eq!(visible, [true, false]);")]
            #[inline]
            pub fn cull_spheres_soa(&self, centers: &[$V3], radii: &[$T], visible: &mut [bool]) -> Option<()> {
                same_len(&[centers.len(), radii.len(), visible.len()])?;
                for ((v, &c), &r) in visible.iter_mut().zip(centers).zip(radii) {
                    *v = self.intersects_sphere($Sphere::new(c, r));
                }
                Some(())
            }

            /// `visible[i] = self.intersects_aabb(aabbs[i])`: the culling mask. `None`, writing
            /// nothing, if the lengths differ.
            ///
            #[doc = exm!([$Frustum as F, $Aabb as B, $M4 as M4, $V3 as V3], $T, "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "let boxes = [B::from_min_max(V3::new(0.5, 0.0, -2.0), V3::new(2.0, 1.0, -1.0)), B::from_min_max(V3::new(1.5, 0.0, -2.0), V3::new(2.0, 1.0, -1.0))];", "let mut visible = [false; 2];", "assert_eq!(f.cull_aabbs(&boxes, &mut visible), Some(()));", "assert_eq!(visible, [true, false]);")]
            #[inline]
            pub fn cull_aabbs(&self, aabbs: &[$Aabb], visible: &mut [bool]) -> Option<()> {
                same_len(&[aabbs.len(), visible.len()])?;
                for (v, &b) in visible.iter_mut().zip(aabbs) {
                    *v = self.intersects_aabb(b);
                }
                Some(())
            }

            /// [`cull_aabbs`](Self::cull_aabbs) over separate slices of `min` and `max` corners
            /// (structure of arrays). `None`, writing nothing, if the lengths differ.
            ///
            #[doc = exm!([$Frustum as F, $M4 as M4, $V3 as V3], $T, "let f = F::from_view_projection(M4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0));", "let mins = [V3::new(0.5, 0.0, -2.0), V3::new(1.5, 0.0, -2.0)];", "let maxs = [V3::new(2.0, 1.0, -1.0); 2];", "let mut visible = [false; 2];", "assert_eq!(f.cull_aabbs_soa(&mins, &maxs, &mut visible), Some(()));", "assert_eq!(visible, [true, false]);")]
            #[inline]
            pub fn cull_aabbs_soa(&self, mins: &[$V3], maxs: &[$V3], visible: &mut [bool]) -> Option<()> {
                same_len(&[mins.len(), maxs.len(), visible.len()])?;
                for ((v, &lo), &hi) in visible.iter_mut().zip(mins).zip(maxs) {
                    *v = self.intersects_aabb($Aabb::from_min_max(lo, hi));
                }
                Some(())
            }
        }
    };
}

batch!(f32, Vec3, Mat4, Affine3, Transform, Aabb, Sphere, Frustum);
batch!(
    f64, DVec3, DMat4, DAffine3, DTransform, DAabb, DSphere, DFrustum
);
