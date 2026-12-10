//! The macros that generate the vector types (DECISIONS #10, #11, #23).
//!
//! Layers: `common_vec!` (every vector, `bool` included), `numeric_vec!` (arithmetic shared by
//! the float and integer vectors), `float_vec!`, `int_vec!`, `bool_vec!`, and the
//! per-dimension macros in `dims.rs`. Every documented item carries a doctest built by `ex!`,
//! which aliases the concrete type to `V`, so one example serves every dimension.

/// A doctest for the type `$V`, aliased to `V`: one line per string.
macro_rules! ex {
    ($V:ident, $($line:expr),* $(,)?) => {
        concat!("```\nuse pragma_math::", stringify!($V), " as V;\n", $($line, "\n",)* "```")
    };
}

/// A doctest that imports several types under short aliases and names the scalar type `T`:
/// `exm!([Quat as Q, Vec3 as V3], f32, "line", …)`. One example then serves both precisions.
macro_rules! exm {
    ([$($ty:ident as $alias:ident),+ $(,)?], $T:ident, $($line:expr),* $(,)?) => {
        concat!(
            "```\n",
            $("use pragma_math::", stringify!($ty), " as ", stringify!($alias), ";\n",)+
            "#[allow(unused_imports)] use pragma_math::scalar::Real as _;\n",
            "#[allow(dead_code)] type T = ", stringify!($T), ";\n",
            $($line, "\n",)*
            "```"
        )
    };
}

/// `a + b + c + …` in source order: `(a + b) + c` (DECISIONS #9: one fixed order).
macro_rules! fold {
    ($op:path; $a:expr) => { $a };
    ($op:path; $a:expr, $b:expr $(, $rest:expr)*) => { fold!($op; $op($a, $b) $(, $rest)*) };
}

/// Items of every vector type.
macro_rules! common_vec {
    ($V:ident, $T:ty, $N:literal, [$($f:ident),+], ex_splat: $s:literal) => {
        impl $V {
            /// The number of components.
            ///
            #[doc = ex!($V, "assert_eq!(V::LEN, V::splat(Default::default()).to_array().len());")]
            pub const LEN: usize = $N;

            /// All components set to `v`.
            ///
            #[doc = ex!($V, concat!("let v = V::splat(", $s, ");"), concat!("assert!(v.to_array().iter().all(|&c| c == ", $s, "));"))]
            #[inline]
            #[must_use]
            pub const fn splat(v: $T) -> Self {
                Self { $($f: v),+ }
            }

            /// The components as an array, in field order.
            ///
            #[doc = ex!($V, concat!("let v = V::splat(", $s, ");"), concat!("assert_eq!(v.to_array(), [", $s, "; V::LEN]);"))]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; $N] {
                [$(self.$f),+]
            }

            /// A vector from an array, in field order.
            ///
            #[doc = ex!($V, concat!("let a = [", $s, "; V::LEN];"), "assert_eq!(V::from_array(a).to_array(), a);")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; $N]) -> Self {
                let [$($f),+] = a;
                Self { $($f),+ }
            }

            /// The component at `index` (0 = `x`), or `None` past the last one. The vector has
            /// no `Index` implementation: indexing would panic (DECISIONS #13).
            ///
            #[doc = ex!($V, concat!("let v = V::splat(", $s, ");"), concat!("assert_eq!(v.get(0), Some(", $s, "));"), "assert_eq!(v.get(V::LEN), None);")]
            #[inline]
            #[must_use]
            pub fn get(self, index: usize) -> Option<$T> {
                self.to_array().get(index).copied()
            }
        }

        impl From<[$T; $N]> for $V {
            #[inline]
            fn from(a: [$T; $N]) -> Self {
                Self::from_array(a)
            }
        }

        impl From<$V> for [$T; $N] {
            #[inline]
            fn from(v: $V) -> Self {
                v.to_array()
            }
        }

        // The layout is part of the API (DECISIONS #11, #23): packed, natural alignment.
        const _: () = assert!(core::mem::size_of::<$V>() == $N * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::align_of::<$V>() == core::mem::align_of::<$T>());
    };
}

/// One component-wise binary operator in its three forms (vector ∘ vector, vector ∘ scalar,
/// scalar ∘ vector) and its assign forms. `$func` computes one component.
macro_rules! binop {
    ($V:ident, $T:ty, [$($f:ident),+], $Op:ident, $op:ident, $OpAssign:ident, $op_assign:ident, $func:path) => {
        impl core::ops::$Op for $V {
            type Output = Self;
            #[inline]
            fn $op(self, rhs: Self) -> Self {
                Self { $($f: $func(self.$f, rhs.$f)),+ }
            }
        }
        impl core::ops::$Op<$T> for $V {
            type Output = Self;
            #[inline]
            fn $op(self, rhs: $T) -> Self {
                Self { $($f: $func(self.$f, rhs)),+ }
            }
        }
        impl core::ops::$Op<$V> for $T {
            type Output = $V;
            #[inline]
            fn $op(self, rhs: $V) -> $V {
                $V { $($f: $func(self, rhs.$f)),+ }
            }
        }
        impl core::ops::$OpAssign for $V {
            #[inline]
            fn $op_assign(&mut self, rhs: Self) {
                *self = core::ops::$Op::$op(*self, rhs);
            }
        }
        impl core::ops::$OpAssign<$T> for $V {
            #[inline]
            fn $op_assign(&mut self, rhs: $T) {
                *self = core::ops::$Op::$op(*self, rhs);
            }
        }
    };
}

/// Items shared by the float and integer vectors: constants, component-wise `min`/`max`/`clamp`,
/// reductions, comparisons to a `BVec`, `select`, the byte encoding (DECISIONS #18).
macro_rules! numeric_vec {
    (
        $V:ident, $T:ident, $BV:ident, [$($f:ident),+],
        zero: $zero:literal, one: $one:literal, two: $two:literal,
        min: $min:path, max: $max:path, clamp: $clamp:path,
        add: $add:path, mul: $mul:path,
    ) => {
        impl $V {
            /// All zeros.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::ZERO, V::splat(", $zero, "));"))]
            pub const ZERO: Self = Self::splat($zero);
            /// All ones.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::ONE, V::splat(", $one, "));"))]
            pub const ONE: Self = Self::splat($one);
            /// All components the smallest value of the scalar type.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::MIN.x, ", stringify!($T), "::MIN);"))]
            pub const MIN: Self = Self::splat($T::MIN);
            /// All components the largest value of the scalar type.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::MAX.x, ", stringify!($T), "::MAX);"))]
            pub const MAX: Self = Self::splat($T::MAX);

            /// The dot product, summed in field order: `(x·x′ + y·y′) + z·z′ …` (DECISIONS #9).
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::splat(", $two, ").dot(V::X), ", $two, ");"), concat!("assert_eq!(V::ONE.dot(V::ONE), V::ONE.element_sum());"))]
            #[inline]
            #[must_use]
            pub fn dot(self, rhs: Self) -> $T {
                fold!($add; $($mul(self.$f, rhs.$f)),+)
            }

            /// `self.dot(self)`.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::splat(", $two, ").length_squared(), V::splat(", $two, ").dot(V::splat(", $two, ")));"))]
            #[inline]
            #[must_use]
            pub fn length_squared(self) -> $T {
                self.dot(self)
            }

            /// The sum of the components, in field order.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::X.element_sum(), ", $one, ");"))]
            #[inline]
            #[must_use]
            pub fn element_sum(self) -> $T {
                fold!($add; $(self.$f),+)
            }

            /// The product of the components, in field order.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::X.element_product(), ", $zero, ");"), concat!("assert_eq!(V::ONE.element_product(), ", $one, ");"))]
            #[inline]
            #[must_use]
            pub fn element_product(self) -> $T {
                fold!($mul; $(self.$f),+)
            }

            /// The component-wise minimum.
            ///
            #[doc = ex!($V, "assert_eq!(V::ONE.min(V::X), V::X);")]
            #[inline]
            #[must_use]
            pub fn min(self, rhs: Self) -> Self {
                Self { $($f: $min(self.$f, rhs.$f)),+ }
            }

            /// The component-wise maximum.
            ///
            #[doc = ex!($V, "assert_eq!(V::ZERO.max(V::X), V::X);")]
            #[inline]
            #[must_use]
            pub fn max(self, rhs: Self) -> Self {
                Self { $($f: $max(self.$f, rhs.$f)),+ }
            }

            /// Each component limited to `lo..=hi`, never panicking: where `lo > hi` the result
            /// is `hi`, as in the scalar `clamp`.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::splat(", $two, ").clamp(V::ZERO, V::ONE), V::ONE);"), "assert_eq!(V::ZERO.clamp(V::ONE, V::ZERO), V::ZERO);")]
            #[inline]
            #[must_use]
            pub fn clamp(self, lo: Self, hi: Self) -> Self {
                Self { $($f: $clamp(self.$f, lo.$f, hi.$f)),+ }
            }

            /// The smallest component (folded in field order with the scalar `min`).
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::X.min_element(), ", $zero, ");"))]
            #[inline]
            #[must_use]
            pub fn min_element(self) -> $T {
                fold!($min; $(self.$f),+)
            }

            /// The largest component (folded in field order with the scalar `max`).
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::X.max_element(), ", $one, ");"))]
            #[inline]
            #[must_use]
            pub fn max_element(self) -> $T {
                fold!($max; $(self.$f),+)
            }

            /// Component-wise `==`.
            ///
            #[doc = ex!($V, "assert!(V::ONE.cmpeq(V::ONE).all());", "assert!(!V::ONE.cmpeq(V::ZERO).any());")]
            #[inline]
            #[must_use]
            pub fn cmpeq(self, rhs: Self) -> $BV {
                $BV { $($f: self.$f == rhs.$f),+ }
            }

            /// Component-wise `!=`.
            ///
            #[doc = ex!($V, "assert!(V::ONE.cmpne(V::ZERO).all());")]
            #[inline]
            #[must_use]
            pub fn cmpne(self, rhs: Self) -> $BV {
                $BV { $($f: self.$f != rhs.$f),+ }
            }

            /// Component-wise `<`.
            ///
            #[doc = ex!($V, "assert!(V::ZERO.cmplt(V::ONE).all());")]
            #[inline]
            #[must_use]
            pub fn cmplt(self, rhs: Self) -> $BV {
                $BV { $($f: self.$f < rhs.$f),+ }
            }

            /// Component-wise `<=`.
            ///
            #[doc = ex!($V, "assert!(V::ONE.cmple(V::ONE).all());")]
            #[inline]
            #[must_use]
            pub fn cmple(self, rhs: Self) -> $BV {
                $BV { $($f: self.$f <= rhs.$f),+ }
            }

            /// Component-wise `>`.
            ///
            #[doc = ex!($V, "assert!(V::ONE.cmpgt(V::ZERO).all());")]
            #[inline]
            #[must_use]
            pub fn cmpgt(self, rhs: Self) -> $BV {
                $BV { $($f: self.$f > rhs.$f),+ }
            }

            /// Component-wise `>=`.
            ///
            #[doc = ex!($V, "assert!(V::ONE.cmpge(V::ONE).all());")]
            #[inline]
            #[must_use]
            pub fn cmpge(self, rhs: Self) -> $BV {
                $BV { $($f: self.$f >= rhs.$f),+ }
            }

            /// Per component, `if_true` where `mask` is set and `if_false` elsewhere: a
            /// branch-free select (DECISIONS #12).
            ///
            #[doc = ex!($V, "let mask = V::X.cmpgt(V::ZERO);", "assert_eq!(V::select(mask, V::ONE, V::ZERO), V::X);")]
            #[inline]
            #[must_use]
            pub fn select(mask: $BV, if_true: Self, if_false: Self) -> Self {
                Self { $($f: if mask.$f { if_true.$f } else { if_false.$f }),+ }
            }

            /// The size of the little-endian byte encoding: `LEN` scalars, no padding.
            ///
            #[doc = ex!($V, concat!("assert_eq!(V::BYTE_LEN, V::LEN * size_of::<", stringify!($T), ">());"))]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes the components, little-endian and in field order, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18). Returns `None`,
            /// writing nothing, if `out` is shorter.
            ///
            #[doc = ex!($V, "let mut buf = [0u8; 64];", "assert_eq!(V::ONE.write_le_bytes(&mut buf), Some(()));", "assert_eq!(V::from_le_bytes(&buf), Some(V::ONE));", "assert_eq!(V::ONE.write_le_bytes(&mut buf[..V::BYTE_LEN - 1]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::BYTE_LEN)?;
                let size = core::mem::size_of::<$T>();
                for (chunk, v) in out.chunks_exact_mut(size).zip(self.to_array()) {
                    for (d, s) in chunk.iter_mut().zip(v.to_le_bytes()) {
                        *d = s;
                    }
                }
                Some(())
            }

            /// Reads a vector written by [`write_le_bytes`](Self::write_le_bytes) from the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `bytes`; `None` if there are fewer.
            ///
            #[doc = ex!($V, "let mut buf = [0u8; 64];", "V::X.write_le_bytes(&mut buf);", "assert_eq!(V::from_le_bytes(&buf), Some(V::X));", "assert_eq!(V::from_le_bytes(&buf[..1]), None);")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let bytes = bytes.get(..Self::BYTE_LEN)?;
                let size = core::mem::size_of::<$T>();
                let mut a = Self::ZERO.to_array();
                for (v, chunk) in a.iter_mut().zip(bytes.chunks_exact(size)) {
                    *v = $T::from_le_bytes(chunk.try_into().ok()?);
                }
                Some(Self::from_array(a))
            }
        }
    };
}

/// The float vectors (`Vec*` for `f32`, `DVec*` for `f64`).
macro_rules! float_vec {
    ($V:ident, $T:ident, $BV:ident, [$($f:ident),+]) => {
        numeric_vec! {
            $V, $T, $BV, [$($f),+],
            zero: 0.0, one: 1.0, two: 2.0,
            min: $crate::scalar::min, max: $crate::scalar::max, clamp: $crate::scalar::clamp,
            add: core::ops::Add::add, mul: core::ops::Mul::mul,
        }
        binop!($V, $T, [$($f),+], Add, add, AddAssign, add_assign, core::ops::Add::add);
        binop!($V, $T, [$($f),+], Sub, sub, SubAssign, sub_assign, core::ops::Sub::sub);
        binop!($V, $T, [$($f),+], Mul, mul, MulAssign, mul_assign, core::ops::Mul::mul);
        binop!($V, $T, [$($f),+], Div, div, DivAssign, div_assign, core::ops::Div::div);

        impl core::ops::Neg for $V {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                Self { $($f: -self.$f),+ }
            }
        }

        impl $V {
            /// All components −1.
            ///
            #[doc = ex!($V, "assert_eq!(V::NEG_ONE, -V::ONE);")]
            pub const NEG_ONE: Self = Self::splat(-1.0);
            /// All components NaN (the canonical quiet NaN).
            ///
            #[doc = ex!($V, "assert!(V::NAN.is_nan());")]
            pub const NAN: Self = Self::splat($T::NAN);
            /// All components +∞.
            ///
            #[doc = ex!($V, "assert!(!V::INFINITY.is_finite());")]
            pub const INFINITY: Self = Self::splat($T::INFINITY);

            /// The length, `sqrt(length_squared)`.
            ///
            #[doc = ex!($V, "assert_eq!(V::X.length(), 1.0);", "assert_eq!((V::X * -3.0).length(), 3.0);")]
            #[inline]
            #[must_use]
            pub fn length(self) -> $T {
                $crate::scalar::sqrt(self.length_squared())
            }

            /// The distance to `rhs`: `(self − rhs).length()`.
            ///
            #[doc = ex!($V, "assert_eq!(V::X.distance(V::X * 4.0), 3.0);")]
            #[inline]
            #[must_use]
            pub fn distance(self, rhs: Self) -> $T {
                (self - rhs).length()
            }

            /// The squared distance to `rhs`: `(self − rhs).length_squared()`.
            ///
            #[doc = ex!($V, "assert_eq!(V::X.distance_squared(V::X * 4.0), 9.0);")]
            #[inline]
            #[must_use]
            pub fn distance_squared(self, rhs: Self) -> $T {
                (self - rhs).length_squared()
            }

            /// The vector divided by its length, or `None` if the length is 0, infinite or NaN
            /// (which includes a squared length that overflows) (DECISIONS #13).
            ///
            #[doc = ex!($V, "assert_eq!((V::X * 5.0).try_normalize(), Some(V::X));", "assert_eq!(V::ZERO.try_normalize(), None);", "assert_eq!(V::NAN.try_normalize(), None);")]
            #[inline]
            #[must_use]
            pub fn try_normalize(self) -> Option<Self> {
                let len = self.length();
                if len > 0.0 && len < $T::INFINITY { Some(self / len) } else { None }
            }

            /// [`try_normalize`](Self::try_normalize), or `fallback` where it gives `None`.
            ///
            #[doc = ex!($V, "assert_eq!(V::ZERO.normalize_or(V::Y), V::Y);", "assert_eq!((V::X * 2.0).normalize_or(V::Y), V::X);")]
            #[inline]
            #[must_use]
            pub fn normalize_or(self, fallback: Self) -> Self {
                match self.try_normalize() {
                    Some(v) => v,
                    None => fallback,
                }
            }

            /// [`try_normalize`](Self::try_normalize), or [`ZERO`](Self::ZERO) where it gives
            /// `None`.
            ///
            #[doc = ex!($V, "assert_eq!(V::ZERO.normalize_or_zero(), V::ZERO);")]
            #[inline]
            #[must_use]
            pub fn normalize_or_zero(self) -> Self {
                self.normalize_or(Self::ZERO)
            }

            /// `true` if the length is 1 within the tolerance of `|length² − 1| ≤ 2·10⁻⁴`
            /// (glam's).
            ///
            #[doc = ex!($V, "assert!(V::X.is_normalized());", "assert!(!(V::X * 2.0).is_normalized());")]
            #[inline]
            #[must_use]
            pub fn is_normalized(self) -> bool {
                $crate::scalar::abs(self.length_squared() - 1.0) <= 2e-4
            }

            /// Component-wise linear interpolation, exact at both ends (the scalar
            /// [`lerp`](crate::scalar::lerp)); `t` is not clamped.
            ///
            #[doc = ex!($V, "assert_eq!(V::ZERO.lerp(V::X * 2.0, 0.5), V::X);", "assert_eq!(V::ZERO.lerp(V::ONE, 1.0), V::ONE);")]
            #[inline]
            #[must_use]
            pub fn lerp(self, rhs: Self, t: $T) -> Self {
                Self { $($f: $crate::scalar::lerp(self.$f, rhs.$f, t)),+ }
            }

            /// The projection of `self` onto the line of `rhs`:
            /// `rhs · (self·rhs / rhs·rhs)`; [`ZERO`](Self::ZERO) if `rhs` has length 0.
            ///
            #[doc = ex!($V, "assert_eq!(V::ONE.project_onto(V::X * 3.0), V::X);", "assert_eq!(V::ONE.project_onto(V::ZERO), V::ZERO);")]
            #[inline]
            #[must_use]
            pub fn project_onto(self, rhs: Self) -> Self {
                let d = rhs.length_squared();
                let s = if d > 0.0 { self.dot(rhs) / d } else { 0.0 };
                rhs * s
            }

            /// The part of `self` perpendicular to `rhs`: `self − self.project_onto(rhs)`;
            /// `self` if `rhs` has length 0.
            ///
            #[doc = ex!($V, "assert_eq!(V::ONE.reject_from(V::X), V::ONE - V::X);")]
            #[inline]
            #[must_use]
            pub fn reject_from(self, rhs: Self) -> Self {
                self - self.project_onto(rhs)
            }

            /// `self` reflected off a surface with the unit `normal`:
            /// `self − normal · (2 · self·normal)`. `normal` is assumed normalized.
            ///
            #[doc = ex!($V, "assert_eq!((V::X - V::Y).reflect(V::Y), V::X + V::Y);")]
            #[inline]
            #[must_use]
            pub fn reflect(self, normal: Self) -> Self {
                self - normal * (2.0 * self.dot(normal))
            }

            /// The component-wise absolute value (the sign bit cleared).
            ///
            #[doc = ex!($V, "assert_eq!(V::NEG_ONE.abs(), V::ONE);")]
            #[inline]
            #[must_use]
            pub fn abs(self) -> Self {
                Self { $($f: $crate::scalar::abs(self.$f)),+ }
            }

            /// The component-wise [`floor`](crate::scalar::floor).
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(-0.5).floor(), V::NEG_ONE);")]
            #[inline]
            #[must_use]
            pub fn floor(self) -> Self {
                Self { $($f: $crate::scalar::floor(self.$f)),+ }
            }

            /// The component-wise [`ceil`](crate::scalar::ceil).
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(0.5).ceil(), V::ONE);")]
            #[inline]
            #[must_use]
            pub fn ceil(self) -> Self {
                Self { $($f: $crate::scalar::ceil(self.$f)),+ }
            }

            /// The component-wise [`round`](crate::scalar::round) (ties away from zero).
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(0.5).round(), V::ONE);")]
            #[inline]
            #[must_use]
            pub fn round(self) -> Self {
                Self { $($f: $crate::scalar::round(self.$f)),+ }
            }

            /// The component-wise [`trunc`](crate::scalar::trunc).
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(-1.5).trunc(), V::NEG_ONE);")]
            #[inline]
            #[must_use]
            pub fn trunc(self) -> Self {
                Self { $($f: $crate::scalar::trunc(self.$f)),+ }
            }

            /// The component-wise [`fract`](crate::scalar::fract): `x − trunc(x)`.
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(-1.25).fract(), V::splat(-0.25));")]
            #[inline]
            #[must_use]
            pub fn fract(self) -> Self {
                Self { $($f: $crate::scalar::fract(self.$f)),+ }
            }

            /// `true` if every component is finite.
            ///
            #[doc = ex!($V, "assert!(V::ONE.is_finite());", "assert!(!(V::X + V::INFINITY).is_finite());")]
            #[inline]
            #[must_use]
            pub fn is_finite(self) -> bool {
                $(self.$f.is_finite())&&+
            }

            /// `true` if any component is NaN.
            ///
            #[doc = ex!($V, "assert!(V::NAN.is_nan());", "assert!(!V::ONE.is_nan());")]
            #[inline]
            #[must_use]
            pub fn is_nan(self) -> bool {
                $(self.$f.is_nan())||+
            }

            /// Per component: finite?
            ///
            #[doc = ex!($V, "assert!(V::ONE.is_finite_mask().all());")]
            #[inline]
            #[must_use]
            pub fn is_finite_mask(self) -> $BV {
                $BV { $($f: self.$f.is_finite()),+ }
            }

            /// Per component: NaN?
            ///
            #[doc = ex!($V, "assert!(V::NAN.is_nan_mask().all());")]
            #[inline]
            #[must_use]
            pub fn is_nan_mask(self) -> $BV {
                $BV { $($f: self.$f.is_nan()),+ }
            }

            /// `true` if every component differs from `rhs`'s by at most `max_abs_diff`.
            ///
            #[doc = ex!($V, "assert!(V::ONE.abs_diff_eq(V::ONE * 1.000_001, 1e-5));", "assert!(!V::ONE.abs_diff_eq(V::ZERO, 0.5));")]
            #[inline]
            #[must_use]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: $T) -> bool {
                $($crate::scalar::abs_diff_eq(self.$f, rhs.$f, max_abs_diff))&&+
            }
        }
    };
}

/// The integer vectors (`IVec*` for `i32`, `UVec*` for `u32`): wrapping operators, explicit
/// `checked_*` / `saturating_*` / `wrapping_*` forms, no `/` and `%` operators (DECISIONS #14).
macro_rules! int_vec {
    ($V:ident, $T:ident, $BV:ident, [$($f:ident),+]) => {
        numeric_vec! {
            $V, $T, $BV, [$($f),+],
            zero: 0, one: 1, two: 2,
            min: core::cmp::Ord::min, max: core::cmp::Ord::max, clamp: $crate::vec::int_clamp,
            add: $T::wrapping_add, mul: $T::wrapping_mul,
        }
        binop!($V, $T, [$($f),+], Add, add, AddAssign, add_assign, $T::wrapping_add);
        binop!($V, $T, [$($f),+], Sub, sub, SubAssign, sub_assign, $T::wrapping_sub);
        binop!($V, $T, [$($f),+], Mul, mul, MulAssign, mul_assign, $T::wrapping_mul);

        impl $V {
            /// Component-wise addition, `None` if any component overflows.
            ///
            #[doc = ex!($V, "assert_eq!(V::ONE.checked_add(V::ONE), Some(V::splat(2)));", "assert_eq!(V::MAX.checked_add(V::ONE), None);")]
            #[inline]
            #[must_use]
            pub fn checked_add(self, rhs: Self) -> Option<Self> {
                Some(Self { $($f: self.$f.checked_add(rhs.$f)?),+ })
            }

            /// Component-wise subtraction, `None` if any component overflows.
            ///
            #[doc = ex!($V, "assert_eq!(V::ONE.checked_sub(V::ONE), Some(V::ZERO));", "assert_eq!(V::MIN.checked_sub(V::ONE), None);")]
            #[inline]
            #[must_use]
            pub fn checked_sub(self, rhs: Self) -> Option<Self> {
                Some(Self { $($f: self.$f.checked_sub(rhs.$f)?),+ })
            }

            /// Component-wise multiplication, `None` if any component overflows.
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(3).checked_mul(V::splat(2)), Some(V::splat(6)));", "assert_eq!(V::MAX.checked_mul(V::splat(2)), None);")]
            #[inline]
            #[must_use]
            pub fn checked_mul(self, rhs: Self) -> Option<Self> {
                Some(Self { $($f: self.$f.checked_mul(rhs.$f)?),+ })
            }

            /// Component-wise division truncating toward zero, `None` if any divisor is 0 or a
            /// component overflows (`i32::MIN / −1`). There is no `/` operator (DECISIONS #14).
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(7).checked_div(V::splat(2)), Some(V::splat(3)));", "assert_eq!(V::ONE.checked_div(V::ZERO), None);")]
            #[inline]
            #[must_use]
            pub fn checked_div(self, rhs: Self) -> Option<Self> {
                Some(Self { $($f: self.$f.checked_div(rhs.$f)?),+ })
            }

            /// Component-wise remainder of the truncating division, `None` where
            /// [`checked_div`](Self::checked_div) is `None`.
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(7).checked_rem(V::splat(4)), Some(V::splat(3)));", "assert_eq!(V::ONE.checked_rem(V::ZERO), None);")]
            #[inline]
            #[must_use]
            pub fn checked_rem(self, rhs: Self) -> Option<Self> {
                Some(Self { $($f: self.$f.checked_rem(rhs.$f)?),+ })
            }

            /// Component-wise Euclidean division (the quotient for a non-negative remainder),
            /// `None` if any divisor is 0 or a component overflows.
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(7).div_euclid(V::splat(2)), Some(V::splat(3)));", "assert_eq!(V::ONE.div_euclid(V::ZERO), None);")]
            #[inline]
            #[must_use]
            pub fn div_euclid(self, rhs: Self) -> Option<Self> {
                Some(Self { $($f: self.$f.checked_div_euclid(rhs.$f)?),+ })
            }

            /// Component-wise Euclidean remainder (never negative), `None` where
            /// [`div_euclid`](Self::div_euclid) is `None`.
            ///
            #[doc = ex!($V, "assert_eq!(V::splat(7).rem_euclid(V::splat(4)), Some(V::splat(3)));", "assert_eq!(V::ONE.rem_euclid(V::ZERO), None);")]
            #[inline]
            #[must_use]
            pub fn rem_euclid(self, rhs: Self) -> Option<Self> {
                Some(Self { $($f: self.$f.checked_rem_euclid(rhs.$f)?),+ })
            }

            /// Component-wise saturating addition.
            ///
            #[doc = ex!($V, "assert_eq!(V::MAX.saturating_add(V::ONE), V::MAX);")]
            #[inline]
            #[must_use]
            pub fn saturating_add(self, rhs: Self) -> Self {
                Self { $($f: self.$f.saturating_add(rhs.$f)),+ }
            }

            /// Component-wise saturating subtraction.
            ///
            #[doc = ex!($V, "assert_eq!(V::MIN.saturating_sub(V::ONE), V::MIN);")]
            #[inline]
            #[must_use]
            pub fn saturating_sub(self, rhs: Self) -> Self {
                Self { $($f: self.$f.saturating_sub(rhs.$f)),+ }
            }

            /// Component-wise saturating multiplication.
            ///
            #[doc = ex!($V, "assert_eq!(V::MAX.saturating_mul(V::splat(2)), V::MAX);")]
            #[inline]
            #[must_use]
            pub fn saturating_mul(self, rhs: Self) -> Self {
                Self { $($f: self.$f.saturating_mul(rhs.$f)),+ }
            }

            /// Component-wise wrapping addition (the same as `+`).
            ///
            #[doc = ex!($V, "assert_eq!(V::MAX.wrapping_add(V::ONE), V::MIN);")]
            #[inline]
            #[must_use]
            pub fn wrapping_add(self, rhs: Self) -> Self {
                self + rhs
            }

            /// Component-wise wrapping subtraction (the same as `-`).
            ///
            #[doc = ex!($V, "assert_eq!(V::MIN.wrapping_sub(V::ONE), V::MAX);")]
            #[inline]
            #[must_use]
            pub fn wrapping_sub(self, rhs: Self) -> Self {
                self - rhs
            }

            /// Component-wise wrapping multiplication (the same as `*`).
            ///
            #[doc = ex!($V, "assert_eq!(V::MAX.wrapping_mul(V::splat(2)), V::MAX + V::MAX);")]
            #[inline]
            #[must_use]
            pub fn wrapping_mul(self, rhs: Self) -> Self {
                self * rhs
            }
        }

    };
}

/// The boolean vectors: results of comparisons, masks for `select`.
macro_rules! bool_vec {
    ($V:ident, [$($f:ident),+], [$($bit:literal),+]) => {
        impl $V {
            /// All `false`.
            ///
            #[doc = ex!($V, "assert!(!V::FALSE.any());")]
            pub const FALSE: Self = Self::splat(false);
            /// All `true`.
            ///
            #[doc = ex!($V, "assert!(V::TRUE.all());")]
            pub const TRUE: Self = Self::splat(true);

            /// `true` if any component is `true`.
            ///
            #[doc = ex!($V, "assert!(V::TRUE.any());", "assert!(!V::FALSE.any());")]
            #[inline]
            #[must_use]
            pub const fn any(self) -> bool {
                $(self.$f)||+
            }

            /// `true` if every component is `true`.
            ///
            #[doc = ex!($V, "assert!(V::TRUE.all());", "assert!(!(V::TRUE ^ V::from_bitmask(1)).all());")]
            #[inline]
            #[must_use]
            pub const fn all(self) -> bool {
                $(self.$f)&&+
            }

            /// The components as bits: bit 0 is `x`, bit 1 `y`, and so on.
            ///
            #[doc = ex!($V, "assert_eq!(V::FALSE.bitmask(), 0);", "assert_eq!(V::TRUE.bitmask(), (1 << V::LEN) - 1);")]
            #[inline]
            #[must_use]
            pub const fn bitmask(self) -> u32 {
                0 $(| ((self.$f as u32) << $bit))+
            }

            /// The inverse of [`bitmask`](Self::bitmask); bits past the last component are
            /// ignored.
            ///
            #[doc = ex!($V, "assert_eq!(V::from_bitmask(u32::MAX), V::TRUE);", "assert_eq!(V::from_bitmask(1).bitmask(), 1);")]
            #[inline]
            #[must_use]
            pub const fn from_bitmask(bits: u32) -> Self {
                Self { $($f: (bits >> $bit) & 1 != 0),+ }
            }
        }

        impl core::ops::BitAnd for $V {
            type Output = Self;
            #[inline]
            fn bitand(self, rhs: Self) -> Self {
                Self { $($f: self.$f & rhs.$f),+ }
            }
        }
        impl core::ops::BitOr for $V {
            type Output = Self;
            #[inline]
            fn bitor(self, rhs: Self) -> Self {
                Self { $($f: self.$f | rhs.$f),+ }
            }
        }
        impl core::ops::BitXor for $V {
            type Output = Self;
            #[inline]
            fn bitxor(self, rhs: Self) -> Self {
                Self { $($f: self.$f ^ rhs.$f),+ }
            }
        }
        impl core::ops::Not for $V {
            type Output = Self;
            #[inline]
            fn not(self) -> Self {
                Self { $($f: !self.$f),+ }
            }
        }
        impl core::ops::BitAndAssign for $V {
            #[inline]
            fn bitand_assign(&mut self, rhs: Self) {
                *self = *self & rhs;
            }
        }
        impl core::ops::BitOrAssign for $V {
            #[inline]
            fn bitor_assign(&mut self, rhs: Self) {
                *self = *self | rhs;
            }
        }
        impl core::ops::BitXorAssign for $V {
            #[inline]
            fn bitxor_assign(&mut self, rhs: Self) {
                *self = *self ^ rhs;
            }
        }
    };
}
