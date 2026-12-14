//! The determinism golden suite (DECISIONS #9, #17, #26).
//!
//! Every public function runs over a fixed corpus — special values, values around multiples of
//! π/4, raw random bits (subnormals, NaN and infinities included) and ordinary random values —
//! and its results are hashed with FNV-1a 64: floats through `scalar::canonical_bits`, integer
//! and boolean results as integers. The hashes are compared with **one** file,
//! `tests/golden/determinism.txt`, for every platform, build profile and `-C target-cpu`.
//!
//! A changed hash is either a bug or a deliberate change of results. Re-bless only the latter,
//! with the reason in the PR:
//!
//! ```text
//! PRAGMA_MATH_BLESS=1 cargo test -p pragma_math --test determinism
//! ```
//!
//! Never bless a platform-specific result: the file is the same everywhere.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test code: the library's no-panic lints do not apply to the harness"
)]

use pragma_math::scalar::{self, Real};
use pragma_math::{
    Aabb, Containment, DAabb, DFrustum, DPlane, DRay, DSphere, Frustum, Plane, Ray, Sphere,
};
use pragma_math::{
    Affine2, Affine3, BVec2, BVec3, BVec4, DAffine2, DAffine3, DIsometry3, DMat2, DMat3, DMat4,
    DQuat, DRect, DTransform, DVec2, DVec3, DVec4, IVec2, IVec3, IVec4, Isometry3, LargeTransform,
    Mat2, Mat3, Mat4, Quat, Rect, Transform, UVec2, UVec3, UVec4, Vec2, Vec3, Vec4,
};
use std::fmt::Write as _;

// ---------------------------------------------------------------------------------------------
// Hashing.
// ---------------------------------------------------------------------------------------------

/// FNV-1a, 64 bits.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// A value that feeds its bits into the hash: floats canonicalized, integers and booleans as
/// they are (#26).
trait Feed {
    fn feed(&self, h: &mut Fnv);
}

impl Feed for f32 {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&scalar::canonical_bits(*self).to_le_bytes());
    }
}
impl Feed for f64 {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&scalar::canonical_bits(*self).to_le_bytes());
    }
}
impl Feed for u32 {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&self.to_le_bytes());
    }
}
impl Feed for u64 {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&self.to_le_bytes());
    }
}
impl Feed for i32 {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&self.to_le_bytes());
    }
}
impl Feed for u8 {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&[*self]);
    }
}
impl Feed for usize {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&(*self as u64).to_le_bytes());
    }
}
impl Feed for bool {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&[u8::from(*self)]);
    }
}
impl Feed for () {
    fn feed(&self, h: &mut Fnv) {
        h.bytes(&[0xee]);
    }
}
impl<T: Feed> Feed for Option<T> {
    fn feed(&self, h: &mut Fnv) {
        match self {
            None => h.bytes(&[0]),
            Some(v) => {
                h.bytes(&[1]);
                v.feed(h);
            }
        }
    }
}
impl<T: Feed, const N: usize> Feed for [T; N] {
    fn feed(&self, h: &mut Fnv) {
        for v in self {
            v.feed(h);
        }
    }
}
impl<T: Feed> Feed for Vec<T> {
    fn feed(&self, h: &mut Fnv) {
        self.len().feed(h);
        for v in self {
            v.feed(h);
        }
    }
}

macro_rules! feed_via_array {
    ($($V:ident),+) => {
        $(
            impl Feed for $V {
                fn feed(&self, h: &mut Fnv) {
                    self.to_array().feed(h);
                }
            }
        )+
    };
}
feed_via_array!(Vec2, Vec3, Vec4, DVec2, DVec3, DVec4, IVec2, IVec3, IVec4);
feed_via_array!(
    UVec2, UVec3, UVec4, BVec2, BVec3, BVec4, Rect, DRect, Quat, DQuat
);

macro_rules! feed_via_cols {
    ($($V:ident),+) => {
        $(
            impl Feed for $V {
                fn feed(&self, h: &mut Fnv) {
                    self.to_cols_array().feed(h);
                }
            }
        )+
    };
}
feed_via_cols!(Mat2, Mat3, Mat4, DMat2, DMat3, DMat4, Affine2, DAffine2);
feed_via_cols!(Affine3, DAffine3);
feed_via_array!(Transform, DTransform, Isometry3, DIsometry3);

feed_via_array!(Aabb, DAabb, Sphere, DSphere, Plane, DPlane, Ray, DRay);

impl Feed for Containment {
    fn feed(&self, h: &mut Fnv) {
        (*self as u8).feed(h);
    }
}

macro_rules! feed_frustum {
    ($($F:ident),+) => {
        $(
            impl Feed for $F {
                fn feed(&self, h: &mut Fnv) {
                    (self.left, self.right, self.bottom, self.top, self.near, self.far).feed(h);
                }
            }
        )+
    };
}
feed_frustum!(Frustum, DFrustum);

impl Feed for LargeTransform {
    fn feed(&self, h: &mut Fnv) {
        (self.translation, self.rotation, self.scale).feed(h);
    }
}

macro_rules! feed_tuple {
    ($($name:ident . $i:tt),+) => {
        impl<$($name: Feed),+> Feed for ($($name,)+) {
            fn feed(&self, h: &mut Fnv) {
                $(self.$i.feed(h);)+
            }
        }
    };
}
feed_tuple!(A.0, B.1);
feed_tuple!(A.0, B.1, C.2);
feed_tuple!(A.0, B.1, C.2, D.3);
feed_tuple!(A.0, B.1, C.2, D.3, E.4);
feed_tuple!(A.0, B.1, C.2, D.3, E.4, F.5);

// ---------------------------------------------------------------------------------------------
// The corpus.
// ---------------------------------------------------------------------------------------------

/// SplitMix64: a fixed, platform-independent stream of random bits.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// A uniform value in `lo..hi`, computed in `f64` from 53 random bits.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        lo + (hi - lo) * u
    }
}

/// The corpus of one float type, as `f64` bit patterns converted by the caller.
trait Corpus: Real + Feed {
    fn from_f64(v: f64) -> Self;
    fn from_raw(bits: u64) -> Self;
    fn next_up(self) -> Self;
    fn next_down(self) -> Self;
    /// Interesting values of this type: zeros, units, halves, the rounding magic number,
    /// subnormals, limits, infinities, NaNs of both signs.
    fn specials() -> Vec<Self>;
}

impl Corpus for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn from_raw(bits: u64) -> Self {
        f32::from_bits(bits as u32)
    }
    fn next_up(self) -> Self {
        f32::from_bits(self.to_bits().wrapping_add(1))
    }
    fn next_down(self) -> Self {
        f32::from_bits(self.to_bits().wrapping_sub(1))
    }
    fn specials() -> Vec<Self> {
        vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            0.499_999_97,
            8_388_607.5,
            8_388_608.0,
            -8_388_609.0,
            1_048_576.0,
            -1_048_575.9,
            3.006_105,
            -3.006_105,
            1e-20,
            1e20,
            f32::EPSILON,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x007f_ffff),
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0x7f80_0001),
            2_147_483_520.0,
            -2_147_483_648.0,
            4_294_967_040.0,
        ]
    }
}

impl Corpus for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn from_raw(bits: u64) -> Self {
        f64::from_bits(bits)
    }
    fn next_up(self) -> Self {
        f64::from_bits(self.to_bits().wrapping_add(1))
    }
    fn next_down(self) -> Self {
        f64::from_bits(self.to_bits().wrapping_sub(1))
    }
    fn specials() -> Vec<Self> {
        vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            0.499_999_999_999_999_94,
            4_503_599_627_370_495.5,
            4_503_599_627_370_496.0,
            -4_503_599_627_370_497.0,
            1e-300,
            1e300,
            f64::EPSILON,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0000),
            f64::from_bits(0xfff8_0000_0000_0000),
            f64::from_bits(0x7ff0_0000_0000_0001),
            2_147_483_647.9,
            -2_147_483_648.9,
            4_294_967_295.9,
        ]
    }
}

/// The corpus: specials, k·π/4 for k in −64..=64 with their neighbours, 1024 raw bit patterns,
/// 1024 values in −10..10 and 512 in −1e6..1e6.
fn corpus<T: Corpus>(seed: u64) -> Vec<T> {
    let mut v = T::specials();
    for k in -64i32..=64 {
        let x = T::from_f64(f64::from(k) * core::f64::consts::FRAC_PI_4);
        v.extend([x.next_down(), x, x.next_up()]);
    }
    let mut rng = Rng(seed);
    for _ in 0..1024 {
        v.push(T::from_raw(rng.next()));
    }
    for _ in 0..1024 {
        v.push(T::from_f64(rng.uniform(-10.0, 10.0)));
    }
    for _ in 0..512 {
        v.push(T::from_f64(rng.uniform(-1e6, 1e6)));
    }
    v
}

/// Integers for `powi` and the integer vectors: small, boundary and random values.
fn int_corpus(seed: u64) -> Vec<i32> {
    let mut v = vec![
        0,
        1,
        -1,
        2,
        -2,
        3,
        7,
        -7,
        31,
        -31,
        64,
        i32::MAX,
        i32::MIN,
        i32::MIN + 1,
    ];
    let mut rng = Rng(seed);
    for _ in 0..256 {
        v.push(rng.next() as i32);
    }
    for _ in 0..256 {
        v.push((rng.next() % 41) as i32 - 20);
    }
    v
}

// ---------------------------------------------------------------------------------------------
// The golden file.
// ---------------------------------------------------------------------------------------------

/// The computed hashes, in registration order.
struct Golden {
    entries: Vec<(String, u64)>,
}

impl Golden {
    fn new() -> Self {
        Golden {
            entries: Vec::new(),
        }
    }

    /// Hashes `f` over every element of `inputs`.
    fn map<I, R: Feed>(&mut self, name: &str, inputs: &[I], f: impl Fn(&I) -> R) {
        let mut h = Fnv::new();
        for i in inputs {
            f(i).feed(&mut h);
        }
        self.push(name, h.0);
    }

    fn push(&mut self, name: &str, hash: u64) {
        assert!(
            !self.entries.iter().any(|(n, _)| n == name),
            "duplicate golden entry {name}"
        );
        self.entries.push((name.to_owned(), hash));
    }

    fn check(self) {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/determinism.txt");
        let mut text = String::from(
            "# The determinism golden hashes (DECISIONS #17): one file for every platform.\n\
             # Generated by `PRAGMA_MATH_BLESS=1 cargo test -p pragma_math --test determinism`.\n",
        );
        for (name, hash) in &self.entries {
            writeln!(text, "{name} {hash:016x}").unwrap();
        }
        if std::env::var_os("PRAGMA_MATH_BLESS").is_some() {
            std::fs::write(path, text).expect("cannot write the golden file");
            return;
        }
        let stored = std::fs::read_to_string(path)
            .expect("no golden file: bless it with PRAGMA_MATH_BLESS=1");
        let stored: Vec<(&str, &str)> = stored
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| l.split_once(' ').expect("malformed golden line"))
            .collect();
        let mut problems = Vec::new();
        for (name, hash) in &self.entries {
            let hash = format!("{hash:016x}");
            match stored.iter().find(|(n, _)| n == name) {
                None => problems.push(format!("{name}: new, not in the golden file")),
                Some((_, h)) if *h != hash => {
                    problems.push(format!("{name}: {hash}, golden {h}"));
                }
                Some(_) => {}
            }
        }
        for (name, _) in &stored {
            if !self.entries.iter().any(|(n, _)| n == name) {
                problems.push(format!("{name}: in the golden file, no longer computed"));
            }
        }
        assert!(
            problems.is_empty(),
            "{} of {} golden hashes differ (a bug, or a deliberate change: re-bless with \
             PRAGMA_MATH_BLESS=1 and explain it in the PR):\n{}",
            problems.len(),
            self.entries.len(),
            problems.join("\n")
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The scalar layer.
// ---------------------------------------------------------------------------------------------

/// Pairs and triples are taken from the corpus with co-prime strides, so every value meets
/// several partners.
fn pairs<T: Copy>(v: &[T]) -> Vec<(T, T)> {
    let n = v.len();
    (0..n).map(|i| (v[i], v[(i * 7 + 3) % n])).collect()
}

fn triples<T: Copy>(v: &[T]) -> Vec<(T, T, T)> {
    let n = v.len();
    (0..n)
        .map(|i| (v[i], v[(i * 7 + 3) % n], v[(i * 13 + 5) % n]))
        .collect()
}

fn scalar_suite<T: Corpus>(g: &mut Golden, ty: &str, seed: u64)
where
    T::Bits: Feed,
{
    let x: Vec<T> = corpus(seed);
    let p = pairs(&x);
    let t = triples(&x);
    let n = |f: &str| format!("scalar::{f}::<{ty}>");

    g.map(&n("sin"), &x, |&v| scalar::sin(v));
    g.map(&n("cos"), &x, |&v| scalar::cos(v));
    g.map(&n("sin_cos"), &x, |&v| scalar::sin_cos(v));
    {
        let mut s = vec![T::ZERO; x.len()];
        let mut c = vec![T::ZERO; x.len()];
        let ok = scalar::sin_cos_slice(&x, &mut s, &mut c);
        let mut h = Fnv::new();
        ok.feed(&mut h);
        s.feed(&mut h);
        c.feed(&mut h);
        scalar::sin_cos_slice(&x, &mut s[1..], &mut c).feed(&mut h);
        g.push(&n("sin_cos_slice"), h.0);
    }
    g.map(&n("tan"), &x, |&v| scalar::tan(v));
    g.map(&n("asin"), &x, |&v| scalar::asin(v));
    g.map(&n("acos"), &x, |&v| scalar::acos(v));
    g.map(&n("atan"), &x, |&v| scalar::atan(v));
    g.map(&n("atan2"), &p, |&(a, b)| scalar::atan2(a, b));
    g.map(&n("exp"), &x, |&v| scalar::exp(v));
    g.map(&n("exp2"), &x, |&v| scalar::exp2(v));
    g.map(&n("exp_m1"), &x, |&v| scalar::exp_m1(v));
    g.map(&n("ln"), &x, |&v| scalar::ln(v));
    g.map(&n("ln_1p"), &x, |&v| scalar::ln_1p(v));
    g.map(&n("log2"), &x, |&v| scalar::log2(v));
    g.map(&n("log10"), &x, |&v| scalar::log10(v));
    g.map(&n("pow"), &p, |&(a, b)| scalar::pow(a, b));
    {
        let ints = int_corpus(seed ^ 1);
        let ip: Vec<(T, i32)> = (0..x.len())
            .map(|i| (x[i], ints[(i * 5 + 1) % ints.len()]))
            .collect();
        g.map(&n("powi"), &ip, |&(a, k)| scalar::powi(a, k));
    }
    g.map(&n("sqrt"), &x, |&v| scalar::sqrt(v));
    g.map(&n("cbrt"), &x, |&v| scalar::cbrt(v));
    g.map(&n("hypot"), &p, |&(a, b)| scalar::hypot(a, b));
    g.map(&n("sinh"), &x, |&v| scalar::sinh(v));
    g.map(&n("cosh"), &x, |&v| scalar::cosh(v));
    g.map(&n("tanh"), &x, |&v| scalar::tanh(v));

    g.map(&n("floor"), &x, |&v| scalar::floor(v));
    g.map(&n("ceil"), &x, |&v| scalar::ceil(v));
    g.map(&n("round"), &x, |&v| scalar::round(v));
    g.map(&n("trunc"), &x, |&v| scalar::trunc(v));
    g.map(&n("fract"), &x, |&v| scalar::fract(v));
    g.map(&n("rem_euclid"), &p, |&(a, b)| scalar::rem_euclid(a, b));
    g.map(&n("abs"), &x, |&v| scalar::abs(v));
    g.map(&n("copysign"), &p, |&(a, b)| scalar::copysign(a, b));

    g.map(&n("min"), &p, |&(a, b)| scalar::min(a, b));
    g.map(&n("max"), &p, |&(a, b)| scalar::max(a, b));
    g.map(&n("clamp"), &t, |&(a, b, c)| scalar::clamp(a, b, c));
    g.map(&n("saturate"), &x, |&v| scalar::saturate(v));
    g.map(&n("lerp"), &t, |&(a, b, c)| scalar::lerp(a, b, c));
    g.map(&n("inverse_lerp"), &t, |&(a, b, c)| {
        scalar::inverse_lerp(a, b, c)
    });
    {
        let q: Vec<(T, T, T, T, T)> = t
            .iter()
            .enumerate()
            .map(|(i, &(a, b, c))| {
                (
                    a,
                    b,
                    c,
                    x[(i * 3 + 11) % x.len()],
                    x[(i * 17 + 2) % x.len()],
                )
            })
            .collect();
        g.map(&n("remap"), &q, |&(a, b, c, d, e)| {
            scalar::remap(a, b, c, d, e)
        });
    }
    g.map(&n("smoothstep"), &t, |&(a, b, c)| {
        scalar::smoothstep(a, b, c)
    });
    g.map(&n("wrap_angle"), &x, |&v| scalar::wrap_angle(v));
    g.map(&n("to_radians"), &x, |&v| scalar::to_radians(v));
    g.map(&n("to_degrees"), &x, |&v| scalar::to_degrees(v));

    g.map(&n("abs_diff_eq"), &t, |&(a, b, c)| {
        scalar::abs_diff_eq(a, b, c)
    });
    g.map(&n("ulp_distance"), &p, |&(a, b)| scalar::ulp_distance(a, b));
    g.map(&n("canonical_bits"), &x, |&v| scalar::canonical_bits(v));
}

// ---------------------------------------------------------------------------------------------
// Vectors.
// ---------------------------------------------------------------------------------------------

/// Vectors built from consecutive corpus values, after a few named ones.
fn vectors<T: Copy, V, const N: usize>(named: &[V], s: &[T], from: impl Fn([T; N]) -> V) -> Vec<V>
where
    V: Copy,
{
    let mut v = named.to_vec();
    for i in 0..s.len() {
        let a: [T; N] = core::array::from_fn(|k| s[(i * 3 + k * 7) % s.len()]);
        v.push(from(a));
    }
    v
}

/// Raw byte strings for `from_le_bytes`: random, short and long.
fn byte_corpus(seed: u64) -> Vec<Vec<u8>> {
    let mut rng = Rng(seed);
    (0..256)
        .map(|i| (0..(i % 40)).map(|_| rng.next() as u8).collect())
        .collect()
}

/// The items every numeric vector has (float and integer).
macro_rules! numeric_items {
    ($g:ident, $V:ident, $T:ty, $BV:ident, $v:ident, $p:ident, $t:ident, $sc:ident, $bytes:ident) => {{
        let n = |f: &str| format!("{}::{f}", stringify!($V));
        $g.map(&n("consts"), &[()], |_| {
            (
                $V::ZERO,
                $V::ONE,
                $V::MIN,
                $V::MAX,
                ($V::X, $V::Y, $V::LEN, $V::BYTE_LEN),
            )
        });
        $g.map(&n("splat"), &$sc, |&a| $V::splat(a));
        $g.map(&n("to_array"), &$v, |a| a.to_array());
        $g.map(&n("from_array"), &$v, |a| $V::from_array(a.to_array()));
        $g.map(&n("from_into_array"), &$v, |&a| {
            $V::from(<[$T; $V::LEN]>::from(a))
        });
        $g.map(&n("get"), &$v, |a| {
            (0..=$V::LEN).map(|i| a.get(i)).collect::<Vec<_>>()
        });
        $g.map(&n("dot"), &$p, |&(a, b)| a.dot(b));
        $g.map(&n("length_squared"), &$v, |a| a.length_squared());
        $g.map(&n("element_sum"), &$v, |a| a.element_sum());
        $g.map(&n("element_product"), &$v, |a| a.element_product());
        $g.map(&n("min"), &$p, |&(a, b)| a.min(b));
        $g.map(&n("max"), &$p, |&(a, b)| a.max(b));
        $g.map(&n("clamp"), &$t, |&(a, b, c)| a.clamp(b, c));
        $g.map(&n("min_element"), &$v, |a| a.min_element());
        $g.map(&n("max_element"), &$v, |a| a.max_element());
        $g.map(&n("cmpeq"), &$p, |&(a, b)| a.cmpeq(b));
        $g.map(&n("cmpne"), &$p, |&(a, b)| a.cmpne(b));
        $g.map(&n("cmplt"), &$p, |&(a, b)| a.cmplt(b));
        $g.map(&n("cmple"), &$p, |&(a, b)| a.cmple(b));
        $g.map(&n("cmpgt"), &$p, |&(a, b)| a.cmpgt(b));
        $g.map(&n("cmpge"), &$p, |&(a, b)| a.cmpge(b));
        $g.map(&n("select"), &$t, |&(a, b, c)| $V::select(a.cmplt(c), b, c));
        $g.map(&n("add"), &$p, |&(a, b)| a + b);
        $g.map(&n("sub"), &$p, |&(a, b)| a - b);
        $g.map(&n("mul"), &$p, |&(a, b)| a * b);
        $g.map(&n("add_scalar"), &$p, |&(a, b)| (a + b.x, b.x + a));
        $g.map(&n("sub_scalar"), &$p, |&(a, b)| (a - b.x, b.x - a));
        $g.map(&n("mul_scalar"), &$p, |&(a, b)| (a * b.x, b.x * a));
        $g.map(&n("assign_ops"), &$p, |&(a, b)| {
            let mut r = a;
            r += b;
            r -= b.y;
            r *= b;
            r += a.x;
            r *= b.y;
            r -= a;
            r
        });
        $g.map(&n("write_le_bytes"), &$v, |a| {
            let mut buf = [0u8; 40];
            (
                a.write_le_bytes(&mut buf),
                buf,
                a.write_le_bytes(&mut buf[..$V::BYTE_LEN - 1]),
            )
        });
        $g.map(&n("from_le_bytes"), &$bytes, |b| $V::from_le_bytes(b));
    }};
}

macro_rules! float_suite {
    ($g:ident, $V:ident, $T:ident, $BV:ident, $N:literal, $seed:expr,
     ivec: $as_i:ident $try_i:ident, uvec: $as_u:ident $try_u:ident, prec: $as_p:ident,
     extra: |$ev:ident, $ep:ident, $en:ident| $extra:block) => {{
        let s: Vec<$T> = corpus($seed);
        let named = [
            $V::ZERO,
            $V::ONE,
            $V::NEG_ONE,
            $V::X,
            $V::Y,
            $V::NEG_X,
            $V::NAN,
            $V::INFINITY,
            $V::MAX,
            $V::MIN,
            $V::splat($T::MIN_POSITIVE),
            $V::splat(1e-30),
            $V::X * 1e30,
        ];
        let v: Vec<$V> = vectors::<$T, $V, $N>(&named, &s, $V::from_array);
        let p: Vec<($V, $V)> = pairs(&v);
        let t: Vec<($V, $V, $V)> = triples(&v);
        let sc: Vec<$T> = s.clone();
        let vt: Vec<($V, $V, $T)> = (0..v.len())
            .map(|i| (v[i], v[(i * 7 + 3) % v.len()], s[(i * 5 + 1) % s.len()]))
            .collect();
        let bytes = byte_corpus($seed ^ 0xb);
        numeric_items!($g, $V, $T, $BV, v, p, t, sc, bytes);
        let n = |f: &str| format!("{}::{f}", stringify!($V));
        $g.map(&n("float_consts"), &[()], |_| {
            ($V::NEG_ONE, $V::NAN, $V::INFINITY, $V::NEG_X)
        });
        $g.map(&n("div"), &p, |&(a, b)| a / b);
        $g.map(&n("div_scalar"), &p, |&(a, b)| (a / b.x, b.x / a));
        $g.map(&n("div_assign"), &p, |&(a, b)| {
            let mut r = a;
            r /= b;
            r /= a.x;
            r
        });
        $g.map(&n("neg"), &v, |&a| -a);
        $g.map(&n("length"), &v, |a| a.length());
        $g.map(&n("distance"), &p, |&(a, b)| a.distance(b));
        $g.map(&n("distance_squared"), &p, |&(a, b)| a.distance_squared(b));
        $g.map(&n("try_normalize"), &v, |a| a.try_normalize());
        $g.map(&n("normalize_or"), &p, |&(a, b)| a.normalize_or(b));
        $g.map(&n("normalize_or_zero"), &v, |a| a.normalize_or_zero());
        $g.map(&n("is_normalized"), &v, |a| {
            (a.is_normalized(), a.normalize_or_zero().is_normalized())
        });
        $g.map(&n("lerp"), &vt, |&(a, b, t)| a.lerp(b, t));
        $g.map(&n("project_onto"), &p, |&(a, b)| a.project_onto(b));
        $g.map(&n("reject_from"), &p, |&(a, b)| a.reject_from(b));
        $g.map(&n("reflect"), &p, |&(a, b)| {
            a.reflect(b.normalize_or_zero())
        });
        $g.map(&n("abs"), &v, |a| a.abs());
        $g.map(&n("floor"), &v, |a| a.floor());
        $g.map(&n("ceil"), &v, |a| a.ceil());
        $g.map(&n("round"), &v, |a| a.round());
        $g.map(&n("trunc"), &v, |a| a.trunc());
        $g.map(&n("fract"), &v, |a| a.fract());
        $g.map(&n("is_finite"), &v, |a| (a.is_finite(), a.is_finite_mask()));
        $g.map(&n("is_nan"), &v, |a| (a.is_nan(), a.is_nan_mask()));
        $g.map(&n("abs_diff_eq"), &vt, |&(a, b, t)| a.abs_diff_eq(b, t));
        $g.map(&n(stringify!($as_i)), &v, |a| a.$as_i());
        $g.map(&n(stringify!($try_i)), &v, |a| a.$try_i());
        $g.map(&n(stringify!($as_u)), &v, |a| a.$as_u());
        $g.map(&n(stringify!($try_u)), &v, |a| a.$try_u());
        $g.map(&n(stringify!($as_p)), &v, |a| a.$as_p());
        {
            let ($ev, $ep, $en) = (&v, &p, &n);
            $extra
        }
    }};
}

macro_rules! int_suite {
    ($g:ident, $V:ident, $T:ident, $BV:ident, $N:literal, $seed:expr,
     to_float: $as_v:ident $as_d:ident, other: $as_o:ident $try_o:ident,
     extra: |$ev:ident, $ep:ident, $en:ident| $extra:block) => {{
        let s: Vec<$T> = int_corpus($seed).into_iter().map(|i| i as $T).collect();
        let named = [
            $V::ZERO,
            $V::ONE,
            $V::X,
            $V::Y,
            $V::MAX,
            $V::MIN,
            $V::splat(2),
        ];
        let v: Vec<$V> = vectors::<$T, $V, $N>(&named, &s, $V::from_array);
        let p: Vec<($V, $V)> = pairs(&v);
        let t: Vec<($V, $V, $V)> = triples(&v);
        let sc: Vec<$T> = s.clone();
        let bytes = byte_corpus($seed ^ 0xb);
        numeric_items!($g, $V, $T, $BV, v, p, t, sc, bytes);
        let n = |f: &str| format!("{}::{f}", stringify!($V));
        $g.map(&n("checked_add"), &p, |&(a, b)| a.checked_add(b));
        $g.map(&n("checked_sub"), &p, |&(a, b)| a.checked_sub(b));
        $g.map(&n("checked_mul"), &p, |&(a, b)| a.checked_mul(b));
        $g.map(&n("checked_div"), &p, |&(a, b)| a.checked_div(b));
        $g.map(&n("checked_rem"), &p, |&(a, b)| a.checked_rem(b));
        $g.map(&n("div_euclid"), &p, |&(a, b)| a.div_euclid(b));
        $g.map(&n("rem_euclid"), &p, |&(a, b)| a.rem_euclid(b));
        $g.map(&n("saturating_add"), &p, |&(a, b)| a.saturating_add(b));
        $g.map(&n("saturating_sub"), &p, |&(a, b)| a.saturating_sub(b));
        $g.map(&n("saturating_mul"), &p, |&(a, b)| a.saturating_mul(b));
        $g.map(&n("wrapping_add"), &p, |&(a, b)| a.wrapping_add(b));
        $g.map(&n("wrapping_sub"), &p, |&(a, b)| a.wrapping_sub(b));
        $g.map(&n("wrapping_mul"), &p, |&(a, b)| a.wrapping_mul(b));
        $g.map(&n(stringify!($as_v)), &v, |a| a.$as_v());
        $g.map(&n(stringify!($as_d)), &v, |a| a.$as_d());
        $g.map(&n(stringify!($as_o)), &v, |a| a.$as_o());
        $g.map(&n(stringify!($try_o)), &v, |a| a.$try_o());
        {
            let ($ev, $ep, $en) = (&v, &p, &n);
            $extra
        }
    }};
}

macro_rules! bool_suite {
    ($g:ident, $V:ident, $N:literal, $seed:expr, extra: |$ev:ident, $en:ident| $extra:block) => {{
        let mut rng = Rng($seed);
        let v: Vec<$V> = (0..64)
            .map(|_| $V::from_bitmask(rng.next() as u32))
            .collect();
        let p: Vec<($V, $V)> = pairs(&v);
        let n = |f: &str| format!("{}::{f}", stringify!($V));
        $g.map(&n("consts"), &[()], |_| ($V::FALSE, $V::TRUE, $V::LEN));
        $g.map(&n("splat"), &[false, true], |&b| $V::splat(b));
        $g.map(&n("to_array"), &v, |a| a.to_array());
        $g.map(&n("from_array"), &v, |a| $V::from_array(a.to_array()));
        $g.map(&n("from_into_array"), &v, |&a| {
            $V::from(<[bool; $N]>::from(a))
        });
        $g.map(&n("get"), &v, |a| {
            (0..=$V::LEN).map(|i| a.get(i)).collect::<Vec<_>>()
        });
        $g.map(&n("any"), &v, |a| a.any());
        $g.map(&n("all"), &v, |a| a.all());
        $g.map(&n("bitmask"), &v, |a| a.bitmask());
        $g.map(&n("from_bitmask"), &(0..64u32).collect::<Vec<_>>(), |&b| {
            $V::from_bitmask(b.wrapping_mul(0x9e37_79b9))
        });
        $g.map(&n("bit_ops"), &p, |&(a, b)| (a & b, a | b, a ^ b, !a));
        $g.map(&n("bit_assign_ops"), &p, |&(a, b)| {
            let mut r = a;
            r &= b;
            r |= !a;
            r ^= b;
            r
        });
        {
            let ($ev, $en) = (&v, &n);
            $extra
        }
    }};
}

fn vector_suite(g: &mut Golden) {
    // Vec2 / DVec2.
    float_suite!(g, Vec2, f32, BVec2, 2, 0x2_0032,
    ivec: as_ivec2 try_as_ivec2, uvec: as_uvec2 try_as_uvec2, prec: as_dvec2,
    extra: |v, _p, n| {
        g.map(&n("new_tuple"), v, |a| (Vec2::new(a.x, a.y), Vec2::from((a.x, a.y)), <(f32, f32)>::from(*a)));
        g.map(&n("extend"), v, |a| a.extend(a.x));
        g.map(&n("from_vec2_for_dvec2"), v, |&a| DVec2::from(a));
    });
    float_suite!(g, DVec2, f64, BVec2, 2, 0x2_0064,
    ivec: as_ivec2 try_as_ivec2, uvec: as_uvec2 try_as_uvec2, prec: as_vec2,
    extra: |v, _p, n| {
        g.map(&n("new_tuple"), v, |a| (DVec2::new(a.x, a.y), DVec2::from((a.x, a.y)), <(f64, f64)>::from(*a)));
        g.map(&n("extend"), v, |a| a.extend(a.y));
    });
    // Vec3 / DVec3.
    float_suite!(g, Vec3, f32, BVec3, 3, 0x3_0032,
    ivec: as_ivec3 try_as_ivec3, uvec: as_uvec3 try_as_uvec3, prec: as_dvec3,
    extra: |v, p, n| {
        g.map(&n("dir_consts"), &[()], |_| (Vec3::Z, Vec3::NEG_Y, Vec3::NEG_Z, (Vec3::RIGHT, Vec3::UP, Vec3::FORWARD, Vec3::BACK)));
        g.map(&n("new_tuple"), v, |a| (Vec3::new(a.x, a.y, a.z), Vec3::from((a.x, a.y, a.z)), <(f32, f32, f32)>::from(*a)));
        g.map(&n("cross"), p, |&(a, b)| a.cross(b));
        g.map(&n("extend_truncate"), v, |a| (a.extend(a.y), a.truncate()));
        g.map(&n("swizzles"), v, |a| (a.xy(), a.xz(), a.yz()));
        g.map(&n("write_wgsl_bytes"), v, |a| {
            let mut buf = [0xffu8; 20];
            (a.write_wgsl_bytes(&mut buf), buf, a.write_wgsl_bytes(&mut buf[..15]))
        });
        g.map(&n("from_vec3_for_dvec3"), v, |&a| DVec3::from(a));
    });
    float_suite!(g, DVec3, f64, BVec3, 3, 0x3_0064,
    ivec: as_ivec3 try_as_ivec3, uvec: as_uvec3 try_as_uvec3, prec: as_vec3,
    extra: |v, p, n| {
        g.map(&n("dir_consts"), &[()], |_| (DVec3::Z, DVec3::NEG_Y, DVec3::NEG_Z, (DVec3::RIGHT, DVec3::UP, DVec3::FORWARD, DVec3::BACK)));
        g.map(&n("new_tuple"), v, |a| (DVec3::new(a.x, a.y, a.z), DVec3::from((a.x, a.y, a.z)), <(f64, f64, f64)>::from(*a)));
        g.map(&n("cross"), p, |&(a, b)| a.cross(b));
        g.map(&n("extend_truncate"), v, |a| (a.extend(a.y), a.truncate()));
        g.map(&n("swizzles"), v, |a| (a.xy(), a.xz(), a.yz()));
    });
    // Vec4 / DVec4.
    float_suite!(g, Vec4, f32, BVec4, 4, 0x4_0032,
    ivec: as_ivec4 try_as_ivec4, uvec: as_uvec4 try_as_uvec4, prec: as_dvec4,
    extra: |v, _p, n| {
        g.map(&n("axes"), &[()], |_| (Vec4::Z, Vec4::W, Vec4::NEG_Z, Vec4::NEG_W));
        g.map(&n("new_tuple"), v, |a| (Vec4::new(a.x, a.y, a.z, a.w), Vec4::from((a.x, a.y, a.z, a.w)), <(f32, f32, f32, f32)>::from(*a)));
        g.map(&n("truncate_swizzles"), v, |a| (a.truncate(), a.xy(), a.xyz()));
        g.map(&n("from_vec4_for_dvec4"), v, |&a| DVec4::from(a));
    });
    float_suite!(g, DVec4, f64, BVec4, 4, 0x4_0064,
    ivec: as_ivec4 try_as_ivec4, uvec: as_uvec4 try_as_uvec4, prec: as_vec4,
    extra: |v, _p, n| {
        g.map(&n("axes"), &[()], |_| (DVec4::Z, DVec4::W, DVec4::NEG_Z, DVec4::NEG_W));
        g.map(&n("new_tuple"), v, |a| (DVec4::new(a.x, a.y, a.z, a.w), DVec4::from((a.x, a.y, a.z, a.w)), <(f64, f64, f64, f64)>::from(*a)));
        g.map(&n("truncate_swizzles"), v, |a| (a.truncate(), a.xy(), a.xyz()));
    });

    // Integer vectors.
    int_suite!(g, IVec2, i32, BVec2, 2, 0x2_1032,
    to_float: as_vec2 as_dvec2, other: as_uvec2 try_as_uvec2,
    extra: |v, _p, n| {
        g.map(&n("signed"), v, |&a| (-a, a.abs(), IVec2::NEG_ONE, (IVec2::NEG_X, IVec2::NEG_Y)));
        g.map(&n("new_tuple"), v, |a| (IVec2::new(a.x, a.y), IVec2::from((a.x, a.y)), <(i32, i32)>::from(*a)));
        g.map(&n("extend"), v, |a| a.extend(a.x));
        g.map(&n("from_ivec2_for_dvec2"), v, |&a| DVec2::from(a));
    });
    int_suite!(g, IVec3, i32, BVec3, 3, 0x3_1032,
    to_float: as_vec3 as_dvec3, other: as_uvec3 try_as_uvec3,
    extra: |v, _p, n| {
        g.map(&n("signed"), v, |&a| (-a, a.abs(), IVec3::NEG_ONE, (IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z, IVec3::Z)));
        g.map(&n("new_tuple"), v, |a| (IVec3::new(a.x, a.y, a.z), IVec3::from((a.x, a.y, a.z)), <(i32, i32, i32)>::from(*a)));
        g.map(&n("extend_truncate"), v, |a| (a.extend(a.y), a.truncate()));
        g.map(&n("swizzles"), v, |a| (a.xy(), a.xz(), a.yz()));
        g.map(&n("write_wgsl_bytes"), v, |a| {
            let mut buf = [0xffu8; 20];
            (a.write_wgsl_bytes(&mut buf), buf, a.write_wgsl_bytes(&mut buf[..15]))
        });
        g.map(&n("from_ivec3_for_dvec3"), v, |&a| DVec3::from(a));
    });
    int_suite!(g, IVec4, i32, BVec4, 4, 0x4_1032,
    to_float: as_vec4 as_dvec4, other: as_uvec4 try_as_uvec4,
    extra: |v, _p, n| {
        g.map(&n("signed"), v, |&a| (-a, a.abs(), IVec4::NEG_ONE, (IVec4::NEG_X, IVec4::NEG_Y, IVec4::NEG_Z, IVec4::NEG_W)));
        g.map(&n("new_tuple"), v, |a| (IVec4::new(a.x, a.y, a.z, a.w), IVec4::from((a.x, a.y, a.z, a.w)), <(i32, i32, i32, i32)>::from(*a)));
        g.map(&n("truncate_swizzles"), v, |a| (a.truncate(), a.xy(), a.xyz(), (IVec4::Z, IVec4::W)));
        g.map(&n("from_ivec4_for_dvec4"), v, |&a| DVec4::from(a));
    });
    int_suite!(g, UVec2, u32, BVec2, 2, 0x2_2032,
    to_float: as_vec2 as_dvec2, other: as_ivec2 try_as_ivec2,
    extra: |v, _p, n| {
        g.map(&n("new_tuple"), v, |a| (UVec2::new(a.x, a.y), UVec2::from((a.x, a.y)), <(u32, u32)>::from(*a)));
        g.map(&n("extend"), v, |a| a.extend(a.x));
        g.map(&n("from_uvec2_for_dvec2"), v, |&a| DVec2::from(a));
    });
    int_suite!(g, UVec3, u32, BVec3, 3, 0x3_2032,
    to_float: as_vec3 as_dvec3, other: as_ivec3 try_as_ivec3,
    extra: |v, _p, n| {
        g.map(&n("new_tuple"), v, |a| (UVec3::new(a.x, a.y, a.z), UVec3::from((a.x, a.y, a.z)), <(u32, u32, u32)>::from(*a), UVec3::Z));
        g.map(&n("extend_truncate"), v, |a| (a.extend(a.y), a.truncate()));
        g.map(&n("swizzles"), v, |a| (a.xy(), a.xz(), a.yz()));
        g.map(&n("write_wgsl_bytes"), v, |a| {
            let mut buf = [0xffu8; 20];
            (a.write_wgsl_bytes(&mut buf), buf, a.write_wgsl_bytes(&mut buf[..15]))
        });
        g.map(&n("from_uvec3_for_dvec3"), v, |&a| DVec3::from(a));
    });
    int_suite!(g, UVec4, u32, BVec4, 4, 0x4_2032,
    to_float: as_vec4 as_dvec4, other: as_ivec4 try_as_ivec4,
    extra: |v, _p, n| {
        g.map(&n("new_tuple"), v, |a| (UVec4::new(a.x, a.y, a.z, a.w), UVec4::from((a.x, a.y, a.z, a.w)), <(u32, u32, u32, u32)>::from(*a)));
        g.map(&n("truncate_swizzles"), v, |a| (a.truncate(), a.xy(), a.xyz(), (UVec4::Z, UVec4::W)));
        g.map(&n("from_uvec4_for_dvec4"), v, |&a| DVec4::from(a));
    });

    // Boolean vectors.
    bool_suite!(g, BVec2, 2, 0x2_3000, extra: |v, n| {
        g.map(&n("new_tuple"), v, |a| (BVec2::new(a.x, a.y), BVec2::from((a.x, a.y)), <(bool, bool)>::from(*a)));
        g.map(&n("extend"), v, |a| a.extend(a.x));
    });
    bool_suite!(g, BVec3, 3, 0x3_3000, extra: |v, n| {
        g.map(&n("new_tuple"), v, |a| (BVec3::new(a.x, a.y, a.z), BVec3::from((a.x, a.y, a.z)), <(bool, bool, bool)>::from(*a)));
        g.map(&n("extend_truncate"), v, |a| (a.extend(a.y), a.truncate()));
        g.map(&n("swizzles"), v, |a| (a.xy(), a.xz(), a.yz()));
    });
    bool_suite!(g, BVec4, 4, 0x4_3000, extra: |v, n| {
        g.map(&n("new_tuple"), v, |a| (BVec4::new(a.x, a.y, a.z, a.w), BVec4::from((a.x, a.y, a.z, a.w)), <(bool, bool, bool, bool)>::from(*a)));
        g.map(&n("truncate_swizzles"), v, |a| (a.truncate(), a.xy(), a.xyz()));
    });
}

// ---------------------------------------------------------------------------------------------
// Rectangles.
// ---------------------------------------------------------------------------------------------

macro_rules! rect_suite {
    ($g:ident, $R:ident, $V:ident, $T:ident, $seed:expr, prec: $as_p:ident) => {{
        let s: Vec<$T> = corpus($seed);
        // Mostly ordinary rectangles, from corpus values in −10..10, plus raw ones.
        let ordinary: Vec<$T> = s.iter().copied().filter(|x| x.abs() <= 10.0).collect();
        let mut r: Vec<$R> = vec![$R::ZERO];
        for i in 0..ordinary.len() {
            let a: [$T; 4] = core::array::from_fn(|k| ordinary[(i * 3 + k * 7) % ordinary.len()]);
            r.push($R::from_array(a));
            r.push($R::from_corners($V::new(a[0], a[1]), $V::new(a[2], a[3])));
        }
        for i in 0..256 {
            let a: [$T; 4] = core::array::from_fn(|k| s[(i * 5 + k * 11) % s.len()]);
            r.push($R::from_array(a));
        }
        let p: Vec<($R, $R)> = pairs(&r);
        let pts: Vec<($R, $V)> = (0..r.len())
            .map(|i| {
                (
                    r[i],
                    $V::new(
                        ordinary[(i * 3 + 1) % ordinary.len()],
                        ordinary[(i * 7 + 2) % ordinary.len()],
                    ),
                )
            })
            .collect();
        let rt: Vec<($R, $T)> = (0..r.len())
            .map(|i| (r[i], s[(i * 13 + 4) % s.len()]))
            .collect();
        let bytes = byte_corpus($seed ^ 0xb);
        let n = |f: &str| format!("{}::{f}", stringify!($R));
        $g.map(&n("consts"), &[()], |_| ($R::ZERO, $R::BYTE_LEN));
        $g.map(&n("from_min_max"), &p, |&(a, b)| {
            $R::from_min_max(a.min, b.max)
        });
        $g.map(&n("from_corners"), &p, |&(a, b)| {
            $R::from_corners(a.min, b.max)
        });
        $g.map(&n("from_min_size"), &p, |&(a, b)| {
            $R::from_min_size(a.min, b.max)
        });
        $g.map(&n("from_center_size"), &p, |&(a, b)| {
            $R::from_center_size(a.min, b.max)
        });
        $g.map(&n("size"), &r, |a| a.size());
        $g.map(&n("width"), &r, |a| a.width());
        $g.map(&n("height"), &r, |a| a.height());
        $g.map(&n("area"), &r, |a| a.area());
        $g.map(&n("center"), &r, |a| a.center());
        $g.map(&n("is_empty"), &r, |a| a.is_empty());
        $g.map(&n("contains"), &pts, |&(a, q)| {
            (a.contains(q), a.contains(a.min), a.contains(a.max))
        });
        $g.map(&n("contains_rect"), &p, |&(a, b)| a.contains_rect(b));
        $g.map(&n("intersect"), &p, |&(a, b)| a.intersect(b));
        $g.map(&n("union"), &p, |&(a, b)| a.union(b));
        $g.map(&n("inflate"), &rt, |&(a, t)| a.inflate(t));
        $g.map(&n("translate"), &p, |&(a, b)| a.translate(b.min));
        $g.map(&n("round_out"), &r, |a| a.round_out());
        $g.map(&n("round_in"), &r, |a| a.round_in());
        $g.map(&n("to_array"), &r, |a| a.to_array());
        $g.map(&n("from_array"), &r, |a| $R::from_array(a.to_array()));
        $g.map(&n("write_le_bytes"), &r, |a| {
            let mut buf = [0u8; 40];
            (
                a.write_le_bytes(&mut buf),
                buf,
                a.write_le_bytes(&mut buf[..$R::BYTE_LEN - 1]),
            )
        });
        $g.map(&n("from_le_bytes"), &bytes, |b| $R::from_le_bytes(b));
        $g.map(&n(stringify!($as_p)), &r, |a| a.$as_p());
    }};
}

fn rect_suite(g: &mut Golden) {
    rect_suite!(g, Rect, Vec2, f32, 0x5_0032, prec: as_drect);
    rect_suite!(g, DRect, DVec2, f64, 0x5_0064, prec: as_rect);
    g.map(
        "DRect::from_rect",
        &[Rect::from_array([0.1, 0.2, 0.3, 0.4])],
        |&r| DRect::from(r),
    );
}

// ---------------------------------------------------------------------------------------------
// Quaternions, matrices, projections, `Affine2` (M2).
// ---------------------------------------------------------------------------------------------

/// Quaternions, matrices and 2D transforms of one precision. The corpus mixes raw corpus values
/// (subnormals, infinities, NaN included) with structured inputs: unit quaternions from Euler
/// angles, TRS matrices, singular matrices, near-pole and antiparallel cases.
macro_rules! rotation_suite {
    ($g:ident, $T:ident, $Q:ident, $V2:ident, $V3:ident, $V4:ident, $M2:ident, $M3:ident,
     $M4:ident, $A:ident, $R:ident, $seed:expr,
     prec: $as_q:ident $as_m2:ident $as_m3:ident $as_m4:ident $as_a:ident) => {{
        let s: Vec<$T> = corpus($seed);
        let ordinary: Vec<$T> = s.iter().copied().filter(|x| x.abs() <= 10.0).collect();
        let pick = |i: usize, k: usize| ordinary[(i * 7 + k * 13 + 1) % ordinary.len()];
        let raw = |i: usize, k: usize| s[(i * 5 + k * 11 + 3) % s.len()];
        let half_pi = <$T as Real>::FRAC_PI_2;

        // Scalars and vectors.
        let sc: Vec<$T> = s.clone();
        let v3: Vec<$V3> = vectors::<$T, $V3, 3>(
            &[
                $V3::ZERO,
                $V3::X,
                $V3::Y,
                $V3::NEG_Y,
                $V3::FORWARD,
                $V3::NAN,
                $V3::INFINITY,
                $V3::splat(1e-30),
            ],
            &s,
            $V3::from_array,
        );
        let v2: Vec<$V2> =
            vectors::<$T, $V2, 2>(&[$V2::ZERO, $V2::ONE, $V2::NAN], &s, $V2::from_array);
        let v4: Vec<$V4> =
            vectors::<$T, $V4, 4>(&[$V4::ZERO, $V4::W, $V4::NAN], &s, $V4::from_array);
        let units: Vec<$V3> = v3.iter().filter_map(|v| v.try_normalize()).collect();

        // Quaternions: named, raw, unit (from Euler angles, at and near the poles).
        let mut q: Vec<$Q> = vec![
            $Q::IDENTITY,
            -$Q::IDENTITY,
            $Q::NAN,
            $Q::FACING_FLIP,
            $Q::from_xyzw(0.0, 0.0, 0.0, 0.0),
            $Q::from_euler(0.5, half_pi, 0.25),
            $Q::from_euler(-0.5, -half_pi, 0.25),
            $Q::from_euler(1.0, half_pi * (1.0 - 1e-7), 2.0),
        ];
        for i in 0..s.len() / 2 {
            q.push($Q::from_array(core::array::from_fn(|k| raw(i, k))));
            q.push($Q::from_euler(pick(i, 0), pick(i, 1), pick(i, 2)));
        }
        let qp: Vec<($Q, $Q)> = pairs(&q);
        let qt: Vec<($Q, $Q, $T)> = (0..q.len())
            .map(|i| (q[i], q[(i * 7 + 3) % q.len()], sc[(i * 3 + 1) % sc.len()]))
            .collect();
        let qv: Vec<($Q, $V3)> = (0..q.len())
            .map(|i| (q[i], v3[(i * 5 + 2) % v3.len()]))
            .collect();
        let vv: Vec<($V3, $V3)> = pairs(&v3);
        let uu: Vec<($V3, $V3)> = {
            let mut u = pairs(&units);
            // Parallel, antiparallel, nearly antiparallel.
            for &a in units.iter().take(64) {
                u.push((a, a));
                u.push((a, -a));
                u.push((
                    a,
                    (-a + a.cross(if a.x.abs() < 0.9 { $V3::X } else { $V3::Y }) * 1e-4)
                        .normalize_or_zero(),
                ));
            }
            u
        };
        let vvv: Vec<($V3, $V3, $V3)> = triples(&v3);
        let angles: Vec<($V3, $T)> = (0..units.len())
            .map(|i| (units[i], sc[(i * 11 + 5) % sc.len()]))
            .collect();
        let euler: Vec<($T, $T, $T)> = (0..sc.len())
            .map(|i| (raw(i, 0), raw(i, 1), raw(i, 2)))
            .chain((0..512).map(|i| (pick(i, 0), pick(i, 1), pick(i, 2))))
            .collect();
        let bytes = byte_corpus($seed ^ 0xb);

        let n = |f: &str| format!("{}::{f}", stringify!($Q));
        $g.map(&n("consts"), &[()], |_| {
            (
                $Q::IDENTITY,
                $Q::NAN,
                $Q::FACING_FLIP,
                $Q::BYTE_LEN,
                $Q::default(),
            )
        });
        $g.map(&n("from_xyzw"), &q, |a| $Q::from_xyzw(a.x, a.y, a.z, a.w));
        $g.map(&n("to_from_array"), &q, |a| {
            (
                a.to_array(),
                $Q::from_array(a.to_array()),
                <[$T; 4]>::from(*a),
            )
        });
        $g.map(&n("to_from_vec4"), &q, |a| {
            (a.to_vec4(), $Q::from_vec4(a.to_vec4()), a.xyz())
        });
        $g.map(&n("from_axis_angle"), &angles, |&(a, t)| {
            $Q::from_axis_angle(a, t)
        });
        $g.map(&n("from_rotation_xyz"), &sc, |&t| {
            (
                $Q::from_rotation_x(t),
                $Q::from_rotation_y(t),
                $Q::from_rotation_z(t),
            )
        });
        $g.map(&n("from_euler"), &euler, |&(a, b, c)| {
            $Q::from_euler(a, b, c)
        });
        $g.map(&n("to_euler"), &q, |a| a.to_euler());
        $g.map(&n("from_rotation_arc"), &uu, |&(a, b)| {
            $Q::from_rotation_arc(a, b)
        });
        $g.map(&n("from_mat3"), &q, |a| $Q::from_mat3($M3::from_quat(*a)));
        $g.map(&n("from_mat4"), &q, |a| $Q::from_mat4($M4::from_quat(*a)));
        $g.map(&n("look_to_rh"), &vv, |&(a, b)| {
            (
                $Q::look_to_rh(a, b),
                $Q::try_look_to_rh(a, b),
                $Q::look_to_rh(a, a),
            )
        });
        $g.map(&n("look_at_rh"), &vvv, |&(a, b, c)| {
            ($Q::look_at_rh(a, b, c), $Q::try_look_at_rh(a, b, c))
        });
        $g.map(&n("conjugate_inverse"), &q, |a| {
            (a.conjugate(), a.inverse(), -*a)
        });
        $g.map(&n("dot"), &qp, |&(a, b)| a.dot(b));
        $g.map(&n("length"), &q, |a| (a.length_squared(), a.length()));
        $g.map(&n("normalize"), &qp, |&(a, b)| {
            (a.try_normalize(), a.normalize_or(b), a.is_normalized())
        });
        $g.map(&n("is_finite_nan"), &q, |a| (a.is_finite(), a.is_nan()));
        $g.map(&n("abs_diff_eq"), &qt, |&(a, b, t)| a.abs_diff_eq(b, t));
        $g.map(&n("mul_vec3"), &qv, |&(a, v)| (a.mul_vec3(v), a * v));
        $g.map(&n("mul_quat"), &qp, |&(a, b)| {
            let mut c = a;
            c *= b;
            (a.mul_quat(b), a * b, c)
        });
        $g.map(&n("nlerp"), &qt, |&(a, b, t)| a.nlerp(b, t));
        $g.map(&n("slerp"), &qt, |&(a, b, t)| a.slerp(b, t));
        $g.map(&n("slerp_unit"), &qt, |&(a, b, t)| {
            let (a, b) = (a.normalize_or($Q::IDENTITY), b.normalize_or($Q::IDENTITY));
            (a.slerp(b, t), a.slerp(b, 0.25), a.nlerp(b, 0.75))
        });
        $g.map(&n("angle_between"), &qp, |&(a, b)| a.angle_between(b));
        $g.map(&n("to_axis_angle"), &q, |a| a.to_axis_angle());
        $g.map(&n("write_le_bytes"), &q, |a| {
            let mut buf = [0u8; 40];
            (
                a.write_le_bytes(&mut buf),
                buf,
                a.write_le_bytes(&mut buf[..$Q::BYTE_LEN - 1]),
            )
        });
        $g.map(&n("from_le_bytes"), &bytes, |b| $Q::from_le_bytes(b));
        $g.map(&n(stringify!($as_q)), &q, |a| a.$as_q());

        // Matrices: named, raw, structured (TRS, rotations, projections), singular.
        let mut m4: Vec<$M4> = vec![
            $M4::IDENTITY,
            $M4::ZERO,
            $M4::NAN,
            $M4::from_translation($V3::splat(1e7)),
            $M4::from_scale($V3::new(1.0, 0.0, 1.0)),
            $M4::perspective_infinite_reverse_rh(1.0, 1.5, 0.1),
        ];
        for i in 0..s.len() / 4 {
            m4.push($M4::from_cols_array(core::array::from_fn(|k| raw(i, k))));
            m4.push($M4::from_cols_array(core::array::from_fn(|k| pick(i, k))));
            let qq = $Q::from_euler(pick(i, 1), pick(i, 2), pick(i, 3));
            m4.push($M4::from_scale_rotation_translation(
                $V3::new(pick(i, 4), pick(i, 5), pick(i, 6)),
                qq,
                $V3::new(pick(i, 7), pick(i, 8), pick(i, 9)),
            ));
            let c = $V4::new(pick(i, 10), pick(i, 11), pick(i, 12), pick(i, 13));
            m4.push($M4::from_cols(
                c,
                $V4::new(pick(i, 14), pick(i, 15), pick(i, 0), pick(i, 1)),
                c * pick(i, 2),
                $V4::W,
            ));
        }
        let m3: Vec<$M3> = m4.iter().map(|m| $M3::from_mat4(*m)).collect();
        let m2: Vec<$M2> = m4
            .iter()
            .map(|m| $M2::from_cols(m.x_axis.xy(), m.y_axis.xy()))
            .collect();
        let tv3: Vec<($T, $V3)> = (0..v3.len())
            .map(|i| (sc[(i * 3 + 2) % sc.len()], v3[i]))
            .collect();
        let persp: Vec<($T, $T, $T, $T)> = (0..sc.len())
            .map(|i| (raw(i, 0), raw(i, 1), raw(i, 2), raw(i, 3)))
            .chain((0..512).map(|i| {
                (
                    pick(i, 0).abs() * 0.3 + 0.1,
                    pick(i, 1).abs() + 0.2,
                    pick(i, 2).abs() * 0.1 + 1e-3,
                    pick(i, 3).abs() * 100.0 + 2.0,
                )
            }))
            .collect();
        let ortho: Vec<[$T; 6]> = (0..sc.len())
            .map(|i| core::array::from_fn(|k| raw(i, k)))
            .chain((0..512).map(|i| core::array::from_fn(|k| pick(i, k) * 10.0)))
            .collect();

        macro_rules! mat_items {
            ($M:ident, $V:ident, $m:ident, $v:ident) => {{
                let n = |f: &str| format!("{}::{f}", stringify!($M));
                let mp: Vec<($M, $M)> = pairs(&$m);
                let mv: Vec<($M, $V)> = (0..$m.len())
                    .map(|i| ($m[i], $v[(i * 5 + 1) % $v.len()]))
                    .collect();
                let mt: Vec<($M, $M, $T)> = (0..$m.len())
                    .map(|i| {
                        (
                            $m[i],
                            $m[(i * 7 + 3) % $m.len()],
                            sc[(i * 3 + 1) % sc.len()],
                        )
                    })
                    .collect();
                $g.map(&n("consts"), &[()], |_| {
                    ($M::ZERO, $M::NAN, $M::IDENTITY, $M::BYTE_LEN, $M::default())
                });
                $g.map(&n("from_to_cols_array"), &$m, |a| {
                    (
                        a.to_cols_array(),
                        $M::from_cols_array(a.to_cols_array()),
                        <[$T; { $M::BYTE_LEN / size_of::<$T>() }]>::from(*a),
                    )
                });
                $g.map(&n("from_diagonal"), &$v, |&d| $M::from_diagonal(d));
                $g.map(&n("col_row"), &$m, |a| {
                    (0..=$V::LEN)
                        .map(|i| (a.col(i), a.row(i)))
                        .collect::<Vec<_>>()
                });
                $g.map(&n("transpose"), &$m, |a| a.transpose());
                $g.map(&n("determinant"), &$m, |a| a.determinant());
                $g.map(&n("try_inverse"), &$m, |a| a.try_inverse());
                $g.map(&n("mul_vec"), &mv, |&(a, v)| (a.mul_vec(v), a * v));
                $g.map(&n("mul_mat"), &mp, |&(a, b)| {
                    let mut c = a;
                    c *= b;
                    (a.mul_mat(b), a * b, c)
                });
                $g.map(&n("scalar_ops"), &mt, |&(a, b, t)| {
                    (a * t, t * a, a + b, a - b, -a)
                });
                $g.map(&n("is_finite_nan"), &$m, |a| (a.is_finite(), a.is_nan()));
                $g.map(&n("abs_diff_eq"), &mt, |&(a, b, t)| a.abs_diff_eq(b, t));
                $g.map(&n("write_le_bytes"), &$m, |a| {
                    let mut buf = vec![0u8; $M::BYTE_LEN + 3];
                    let ok = a.write_le_bytes(&mut buf);
                    let short = a.write_le_bytes(&mut buf[..$M::BYTE_LEN - 1]);
                    (ok, buf, short)
                });
                $g.map(&n("from_le_bytes"), &bytes, |b| $M::from_le_bytes(b));
                let big: Vec<Vec<u8>> = (0..64usize)
                    .map(|i| {
                        (0..$M::BYTE_LEN + i % 3)
                            .map(|k| (k * 31 + i * 7) as u8)
                            .collect()
                    })
                    .collect();
                $g.map(&n("from_le_bytes_full"), &big, |b| $M::from_le_bytes(b));
            }};
        }
        mat_items!($M2, $V2, m2, v2);
        mat_items!($M3, $V3, m3, v3);
        mat_items!($M4, $V4, m4, v4);

        let n = |f: &str| format!("{}::{f}", stringify!($M2));
        $g.map(&n("from_scale"), &v2, |&v| $M2::from_scale(v));
        $g.map(&n("from_angle"), &sc, |&t| $M2::from_angle(t));
        $g.map(
            &n("from_scale_angle"),
            &(0..v2.len())
                .map(|i| (v2[i], sc[(i * 3 + 1) % sc.len()]))
                .collect::<Vec<_>>(),
            |&(v, t)| $M2::from_scale_angle(v, t),
        );
        $g.map(&n(stringify!($as_m2)), &m2, |a| a.$as_m2());

        let n = |f: &str| format!("{}::{f}", stringify!($M3));
        $g.map(&n("from_scale"), &v3, |&v| $M3::from_scale(v));
        $g.map(&n("from_quat"), &q, |&a| $M3::from_quat(a));
        $g.map(&n("from_axis_angle"), &angles, |&(a, t)| {
            $M3::from_axis_angle(a, t)
        });
        $g.map(&n("from_rotation_xyz"), &sc, |&t| {
            (
                $M3::from_rotation_x(t),
                $M3::from_rotation_y(t),
                $M3::from_rotation_z(t),
            )
        });
        $g.map(&n("from_mat4"), &m4, |&a| $M3::from_mat4(a));
        $g.map(&n("from_mat2"), &m2, |&a| $M3::from_mat2(a));
        $g.map(&n("look_to_rh"), &vv, |&(a, b)| {
            (
                $M3::look_to_rh(a, b),
                $M3::try_look_to_rh(a, b),
                $M3::look_to_rh(a, a),
            )
        });
        $g.map(
            &n("transform_2d"),
            &(0..m3.len())
                .map(|i| (m3[i], v2[(i * 3 + 1) % v2.len()]))
                .collect::<Vec<_>>(),
            |&(m, p)| (m.transform_point2(p), m.transform_vector2(p)),
        );
        $g.map(&n(stringify!($as_m3)), &m3, |a| a.$as_m3());

        let n = |f: &str| format!("{}::{f}", stringify!($M4));
        $g.map(&n("from_mat3"), &m3, |&a| $M4::from_mat3(a));
        $g.map(&n("from_translation_scale"), &v3, |&v| {
            ($M4::from_translation(v), $M4::from_scale(v))
        });
        $g.map(&n("from_quat"), &q, |&a| $M4::from_quat(a));
        $g.map(&n("from_axis_angle"), &angles, |&(a, t)| {
            $M4::from_axis_angle(a, t)
        });
        $g.map(&n("from_rotation_xyz"), &sc, |&t| {
            (
                $M4::from_rotation_x(t),
                $M4::from_rotation_y(t),
                $M4::from_rotation_z(t),
            )
        });
        $g.map(&n("from_rotation_translation"), &qv, |&(a, v)| {
            $M4::from_rotation_translation(a, v)
        });
        $g.map(
            &n("from_scale_rotation_translation"),
            &(0..q.len())
                .map(|i| (v3[(i * 3 + 1) % v3.len()], q[i], v3[(i * 7 + 2) % v3.len()]))
                .collect::<Vec<_>>(),
            |&(s, r, t)| $M4::from_scale_rotation_translation(s, r, t),
        );
        $g.map(&n("to_scale_rotation_translation"), &m4, |a| {
            a.to_scale_rotation_translation()
        });
        let mp3: Vec<($M4, $V3)> = (0..m4.len())
            .map(|i| (m4[i], v3[(i * 5 + 1) % v3.len()]))
            .collect();
        $g.map(&n("transform_point3"), &mp3, |&(m, p)| {
            m.transform_point3(p)
        });
        $g.map(&n("transform_vector3"), &mp3, |&(m, p)| {
            m.transform_vector3(p)
        });
        $g.map(&n("project_point3"), &mp3, |&(m, p)| {
            (m.project_point3(p), m.try_project_point3(p))
        });
        $g.map(&n("perspective_rh"), &persp, |&(a, b, c, d)| {
            $M4::perspective_rh(a, b, c, d)
        });
        $g.map(
            &n("perspective_infinite_reverse_rh"),
            &persp,
            |&(a, b, c, _)| $M4::perspective_infinite_reverse_rh(a, b, c),
        );
        $g.map(&n("orthographic_rh"), &ortho, |&[a, b, c, d, e, f]| {
            $M4::orthographic_rh(a, b, c, d, e, f)
        });
        $g.map(&n("look_to_rh"), &vvv, |&(a, b, c)| {
            (
                $M4::look_to_rh(a, b, c),
                $M4::try_look_to_rh(a, b, c),
                $M4::look_to_rh(a, b, b),
            )
        });
        $g.map(&n("look_at_rh"), &vvv, |&(a, b, c)| {
            ($M4::look_at_rh(a, b, c), $M4::try_look_at_rh(a, b, c))
        });
        $g.map(&n("clip_space_of_points"), &persp, |&(a, b, c, d)| {
            // The same projections applied to fixed points: the full camera path.
            let view = $M4::look_at_rh($V3::new(1.0, 2.0, 5.0), $V3::ZERO, $V3::UP);
            let p = (
                $M4::perspective_rh(a, b, c, d) * view,
                $M4::perspective_infinite_reverse_rh(a, b, c) * view,
            );
            let pts = [$V3::ZERO, $V3::ONE, $V3::new(-3.0, 0.5, -20.0)];
            (
                pts.map(|x| p.0.project_point3(x)),
                pts.map(|x| p.1.project_point3(x)),
                p.1.try_inverse()
                    .map(|i| i.project_point3($V3::new(0.25, -0.5, 0.5))),
            )
        });
        $g.map(&n("tv3"), &tv3, |&(t, v)| $M4::from_axis_angle(v, t));
        $g.map(&n(stringify!($as_m4)), &m4, |a| a.$as_m4());

        // Affine2.
        let mut af: Vec<$A> = vec![
            $A::IDENTITY,
            $A::ZERO,
            $A::NAN,
            $A::from_scale($V2::new(1.0, 0.0)),
        ];
        for i in 0..s.len() / 2 {
            af.push($A::from_cols_array(core::array::from_fn(|k| raw(i, k))));
            af.push(
                $A::from_scale_angle_translation(
                    $V2::new(pick(i, 0), pick(i, 1)),
                    pick(i, 2),
                    $V2::new(pick(i, 3), pick(i, 4)),
                ) * $A::from_shear($V2::new(pick(i, 5), pick(i, 6)) * 0.1),
            );
        }
        let ap: Vec<($A, $A)> = pairs(&af);
        let apt: Vec<($A, $V2)> = (0..af.len())
            .map(|i| (af[i], v2[(i * 3 + 2) % v2.len()]))
            .collect();
        let at: Vec<($A, $A, $T)> = (0..af.len())
            .map(|i| {
                (
                    af[i],
                    af[(i * 7 + 3) % af.len()],
                    sc[(i * 5 + 1) % sc.len()],
                )
            })
            .collect();
        let rects: Vec<($A, $R)> = (0..af.len())
            .map(|i| {
                (
                    af[i],
                    $R::from_array(core::array::from_fn(|k| {
                        if i % 3 == 0 {
                            raw(i, k + 1)
                        } else {
                            pick(i, k + 1)
                        }
                    })),
                )
            })
            .collect();
        let n = |f: &str| format!("{}::{f}", stringify!($A));
        $g.map(&n("consts"), &[()], |_| {
            ($A::IDENTITY, $A::ZERO, $A::NAN, $A::BYTE_LEN, $A::default())
        });
        $g.map(&n("from_mat2_translation"), &apt, |&(a, v)| {
            (
                $A::from_mat2_translation(a.matrix2, v),
                $A::from_mat2(a.matrix2),
                $A::from_translation(v),
            )
        });
        $g.map(&n("from_angle"), &sc, |&t| $A::from_angle(t));
        $g.map(&n("from_scale_shear"), &v2, |&v| {
            ($A::from_scale(v), $A::from_shear(v))
        });
        $g.map(
            &n("from_scale_angle_translation"),
            &(0..v2.len())
                .map(|i| {
                    (
                        v2[i],
                        sc[(i * 3 + 1) % sc.len()],
                        v2[(i * 7 + 2) % v2.len()],
                    )
                })
                .collect::<Vec<_>>(),
            |&(s, t, v)| $A::from_scale_angle_translation(s, t, v),
        );
        $g.map(&n("mat3"), &af, |a| {
            (a.to_mat3(), $A::from_mat3(a.to_mat3()))
        });
        $g.map(&n("from_mat3"), &m3, |&m| $A::from_mat3(m));
        $g.map(&n("transform"), &apt, |&(a, p)| {
            (a.transform_point2(p), a.transform_vector2(p))
        });
        $g.map(&n("mul_affine"), &ap, |&(a, b)| {
            let mut c = a;
            c *= b;
            (a.mul_affine(b), a * b, c)
        });
        $g.map(&n("try_inverse"), &af, |a| a.try_inverse());
        $g.map(&n("transform_rect"), &rects, |&(a, r)| a.transform_rect(r));
        $g.map(&n("is_finite_nan"), &af, |a| (a.is_finite(), a.is_nan()));
        $g.map(&n("abs_diff_eq"), &at, |&(a, b, t)| a.abs_diff_eq(b, t));
        $g.map(&n("to_from_cols_array"), &af, |a| {
            (a.to_cols_array(), $A::from_cols_array(a.to_cols_array()))
        });
        $g.map(&n("write_le_bytes"), &af, |a| {
            let mut buf = [0u8; 56];
            (
                a.write_le_bytes(&mut buf),
                buf,
                a.write_le_bytes(&mut buf[..$A::BYTE_LEN - 1]),
            )
        });
        $g.map(&n("from_le_bytes"), &bytes, |b| $A::from_le_bytes(b));
        $g.map(&n(stringify!($as_a)), &af, |a| a.$as_a());
        m3
    }};
}

fn rotation_suite(g: &mut Golden) {
    let m3 = rotation_suite!(g, f32, Quat, Vec2, Vec3, Vec4, Mat2, Mat3, Mat4, Affine2, Rect, 0x6_0032,
        prec: as_dquat as_dmat2 as_dmat3 as_dmat4 as_daffine2);
    g.map("Mat3::write_wgsl_bytes", &m3, |a| {
        let mut buf = [0xffu8; 52];
        (
            a.write_wgsl_bytes(&mut buf),
            buf,
            a.write_wgsl_bytes(&mut buf[..47]),
            Mat3::WGSL_BYTE_LEN,
        )
    });
    rotation_suite!(g, f64, DQuat, DVec2, DVec3, DVec4, DMat2, DMat3, DMat4, DAffine2, DRect, 0x6_0064,
        prec: as_quat as_mat2 as_mat3 as_mat4 as_affine2);
    g.map("From::<f32>::for_f64_rotations", &[()], |_| {
        let q = Quat::from_rotation_y(0.1);
        let a = Affine2::from_angle(0.1);
        (
            DQuat::from(q),
            DMat2::from(Mat2::from_angle(0.1)),
            DMat3::from(Mat3::from_quat(q)),
            DMat4::from(Mat4::from_quat(q)),
            DAffine2::from(a),
        )
    });
}

// ---------------------------------------------------------------------------------------------
// Transforms: `Affine3`, `Transform`, `Isometry3`, `LargeTransform` (M3).
// ---------------------------------------------------------------------------------------------

/// The 3D transforms of one precision. Raw corpus values (subnormals, infinities, NaN) mixed with
/// structured inputs: unit rotations from Euler angles, TRS with positive, negative and zero
/// scales, singular linear parts.
/// Byte buffers of `len` to `len + 2` random bytes: every one decodes.
fn full_bytes(len: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = Rng(seed);
    (0..64)
        .map(|i| (0..len + i % 3).map(|_| rng.next() as u8).collect())
        .collect()
}

macro_rules! transform_suite {
    ($g:ident, $T:ident, $Q:ident, $V3:ident, $M3:ident, $M4:ident, $A:ident, $Tr:ident,
     $I:ident, $seed:expr, prec: $as_a:ident $as_tr:ident $as_i:ident) => {{
        let s: Vec<$T> = corpus($seed);
        let ordinary: Vec<$T> = s.iter().copied().filter(|x| x.abs() <= 10.0).collect();
        let pick = |i: usize, k: usize| ordinary[(i * 7 + k * 13 + 1) % ordinary.len()];
        let raw = |i: usize, k: usize| s[(i * 5 + k * 11 + 3) % s.len()];
        let sc: Vec<$T> = s.clone();
        let v3: Vec<$V3> = vectors::<$T, $V3, 3>(
            &[$V3::ZERO, $V3::X, $V3::NEG_Y, $V3::NAN, $V3::INFINITY],
            &s,
            $V3::from_array,
        );
        let units: Vec<$V3> = v3.iter().filter_map(|v| v.try_normalize()).collect();
        let mut q: Vec<$Q> = vec![$Q::IDENTITY, $Q::NAN, $Q::FACING_FLIP];
        for i in 0..s.len() / 2 {
            q.push($Q::from_array(core::array::from_fn(|k| raw(i, k))));
            q.push($Q::from_euler(pick(i, 0), pick(i, 1), pick(i, 2)));
        }
        let qv: Vec<($Q, $V3)> = (0..q.len())
            .map(|i| (q[i], v3[(i * 5 + 2) % v3.len()]))
            .collect();
        let srt: Vec<($V3, $Q, $V3)> = (0..q.len())
            .map(|i| (v3[(i * 3 + 1) % v3.len()], q[i], v3[(i * 7 + 2) % v3.len()]))
            .collect();
        let angles: Vec<($V3, $T)> = (0..units.len())
            .map(|i| (units[i], sc[(i * 11 + 5) % sc.len()]))
            .collect();
        let bytes = byte_corpus($seed ^ 0xc);

        // Affine3.
        let mut af: Vec<$A> = vec![
            $A::IDENTITY,
            $A::ZERO,
            $A::NAN,
            $A::from_scale($V3::new(1.0, 0.0, 1.0)),
            $A::from_translation($V3::splat(1e7)),
        ];
        for i in 0..s.len() / 2 {
            af.push($A::from_cols_array(core::array::from_fn(|k| raw(i, k))));
            af.push($A::from_cols_array(core::array::from_fn(|k| pick(i, k))));
            af.push($A::from_scale_rotation_translation(
                $V3::new(pick(i, 3), pick(i, 4), pick(i, 5)),
                $Q::from_euler(pick(i, 0), pick(i, 1), pick(i, 2)),
                $V3::new(pick(i, 6), pick(i, 7), pick(i, 8)) * 100.0,
            ));
        }
        let ap: Vec<($A, $A)> = pairs(&af);
        let av: Vec<($A, $V3)> = (0..af.len())
            .map(|i| (af[i], v3[(i * 3 + 2) % v3.len()]))
            .collect();
        let at: Vec<($A, $A, $T)> = (0..af.len())
            .map(|i| {
                (
                    af[i],
                    af[(i * 7 + 3) % af.len()],
                    sc[(i * 5 + 1) % sc.len()],
                )
            })
            .collect();
        let m4: Vec<$M4> = af
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let m = a.to_mat4();
                if i % 4 == 3 {
                    $M4::from_cols_array(core::array::from_fn(|k| raw(i, k)))
                } else {
                    m
                }
            })
            .collect();

        let n = |f: &str| format!("{}::{f}", stringify!($A));
        $g.map(&n("consts"), &[()], |_| {
            ($A::IDENTITY, $A::ZERO, $A::NAN, $A::BYTE_LEN, $A::default())
        });
        $g.map(&n("from_mat3_translation"), &av, |&(a, v)| {
            (
                $A::from_mat3_translation(a.matrix3, v),
                $A::from_mat3(a.matrix3),
                $A::from_translation(v),
            )
        });
        $g.map(&n("from_scale"), &v3, |&v| $A::from_scale(v));
        $g.map(&n("from_quat"), &q, |&r| $A::from_quat(r));
        $g.map(&n("from_axis_angle"), &angles, |&(a, t)| {
            $A::from_axis_angle(a, t)
        });
        $g.map(&n("from_rotation_xyz"), &sc, |&t| {
            (
                $A::from_rotation_x(t),
                $A::from_rotation_y(t),
                $A::from_rotation_z(t),
            )
        });
        $g.map(&n("from_rotation_translation"), &qv, |&(r, v)| {
            $A::from_rotation_translation(r, v)
        });
        $g.map(&n("from_scale_rotation_translation"), &srt, |&(a, r, t)| {
            $A::from_scale_rotation_translation(a, r, t)
        });
        $g.map(&n("from_mat4"), &m4, |&m| $A::from_mat4(m));
        $g.map(&n("to_mat4"), &af, |a| (a.to_mat4(), $M4::from(*a)));
        $g.map(&n("to_scale_rotation_translation"), &af, |a| {
            a.to_scale_rotation_translation()
        });
        $g.map(&n("transform"), &av, |&(a, p)| {
            (a.transform_point3(p), a.transform_vector3(p))
        });
        $g.map(&n("mul_affine"), &ap, |&(a, b)| {
            let mut c = a;
            c *= b;
            (a.mul_affine(b), a * b, c)
        });
        $g.map(&n("try_inverse"), &af, |a| a.try_inverse());
        $g.map(&n("is_finite_nan"), &af, |a| (a.is_finite(), a.is_nan()));
        $g.map(&n("abs_diff_eq"), &at, |&(a, b, t)| a.abs_diff_eq(b, t));
        $g.map(&n("to_from_cols_array"), &af, |a| {
            (a.to_cols_array(), $A::from_cols_array(a.to_cols_array()))
        });
        $g.map(&n("write_le_bytes"), &af, |a| {
            let mut buf = [0u8; 100];
            (
                a.write_le_bytes(&mut buf),
                buf,
                a.write_le_bytes(&mut buf[..$A::BYTE_LEN - 1]),
            )
        });
        $g.map(
            &n("from_le_bytes"),
            &[bytes.clone(), full_bytes($A::BYTE_LEN, $seed)].concat(),
            |b| $A::from_le_bytes(b),
        );
        $g.map(&n(stringify!($as_a)), &af, |a| a.$as_a());

        // Transform.
        let mut tr: Vec<$Tr> = vec![
            $Tr::IDENTITY,
            $Tr::NAN,
            $Tr::from_scale($V3::new(1.0, 0.0, 1.0)),
            $Tr::from_scale($V3::new(-1.0, 2.0, 0.5)),
        ];
        for i in 0..s.len() / 2 {
            tr.push($Tr::from_array(core::array::from_fn(|k| raw(i, k))));
            let r = $Q::from_euler(pick(i, 0), pick(i, 1), pick(i, 2));
            let t = $V3::new(pick(i, 3), pick(i, 4), pick(i, 5)) * 10.0;
            let u = pick(i, 6);
            let sc = if i % 3 == 0 {
                $V3::splat(u)
            } else {
                $V3::new(u, pick(i, 7), pick(i, 8))
            };
            tr.push($Tr::from_scale_rotation_translation(sc, r, t));
        }
        let tp: Vec<($Tr, $Tr)> = pairs(&tr);
        let tv: Vec<($Tr, $V3)> = (0..tr.len())
            .map(|i| (tr[i], v3[(i * 3 + 2) % v3.len()]))
            .collect();
        let tt: Vec<($Tr, $Tr, $T)> = (0..tr.len())
            .map(|i| {
                (
                    tr[i],
                    tr[(i * 7 + 3) % tr.len()],
                    sc[(i * 5 + 1) % sc.len()],
                )
            })
            .collect();
        let n = |f: &str| format!("{}::{f}", stringify!($Tr));
        $g.map(&n("consts"), &[()], |_| {
            ($Tr::IDENTITY, $Tr::NAN, $Tr::BYTE_LEN, $Tr::default())
        });
        $g.map(&n("from_parts"), &srt, |&(a, r, t)| {
            (
                $Tr::from_translation(t),
                $Tr::from_rotation(r),
                $Tr::from_scale(a),
                $Tr::from_rotation_translation(r, t),
                $Tr::from_scale_rotation_translation(a, r, t),
            )
        });
        $g.map(&n("try_from_affine"), &af, |&a| $Tr::try_from_affine(a));
        $g.map(&n("try_from_mat4"), &m4, |&m| $Tr::try_from_mat4(m));
        $g.map(&n("to_affine"), &tr, |t| (t.to_affine(), $A::from(*t)));
        $g.map(&n("to_mat4"), &tr, |t| t.to_mat4());
        $g.map(&n("rigid_part"), &tr, |t| t.rigid_part());
        $g.map(&n("transform"), &tv, |&(t, p)| {
            (t.transform_point3(p), t.transform_vector3(p))
        });
        $g.map(&n("mul_transform"), &tp, |&(a, b)| {
            let mut c = a;
            c *= b;
            (a.mul_transform(b), a * b, c)
        });
        $g.map(&n("try_inverse"), &tr, |t| t.try_inverse());
        $g.map(&n("is_finite_nan"), &tr, |t| (t.is_finite(), t.is_nan()));
        $g.map(&n("abs_diff_eq"), &tt, |&(a, b, t)| a.abs_diff_eq(b, t));
        $g.map(&n("to_from_array"), &tr, |t| {
            (t.to_array(), $Tr::from_array(t.to_array()))
        });
        $g.map(&n("write_le_bytes"), &tr, |t| {
            let mut buf = [0u8; 90];
            (
                t.write_le_bytes(&mut buf),
                buf,
                t.write_le_bytes(&mut buf[..$Tr::BYTE_LEN - 1]),
            )
        });
        $g.map(
            &n("from_le_bytes"),
            &[bytes.clone(), full_bytes($Tr::BYTE_LEN, $seed)].concat(),
            |b| $Tr::from_le_bytes(b),
        );
        $g.map(&n(stringify!($as_tr)), &tr, |t| t.$as_tr());

        // Isometry3.
        let iso: Vec<$I> = tr.iter().map(|t| t.rigid_part()).collect();
        let ip: Vec<($I, $I)> = pairs(&iso);
        let iv: Vec<($I, $V3)> = (0..iso.len())
            .map(|i| (iso[i], v3[(i * 3 + 2) % v3.len()]))
            .collect();
        let it: Vec<($I, $I, $T)> = (0..iso.len())
            .map(|i| {
                (
                    iso[i],
                    iso[(i * 7 + 3) % iso.len()],
                    sc[(i * 5 + 1) % sc.len()],
                )
            })
            .collect();
        let n = |f: &str| format!("{}::{f}", stringify!($I));
        $g.map(&n("consts"), &[()], |_| {
            ($I::IDENTITY, $I::NAN, $I::BYTE_LEN, $I::default())
        });
        $g.map(&n("from_parts"), &qv, |&(r, t)| {
            (
                $I::from_translation(t),
                $I::from_rotation(r),
                $I::from_rotation_translation(r, t),
            )
        });
        $g.map(&n("transform"), &iv, |&(a, p)| {
            (a.transform_point3(p), a.transform_vector3(p))
        });
        $g.map(&n("mul_isometry"), &ip, |&(a, b)| {
            let mut c = a;
            c *= b;
            (a.mul_isometry(b), a * b, c)
        });
        $g.map(&n("inverse"), &iso, |a| a.inverse());
        $g.map(&n("renormalize"), &iso, |a| a.renormalize());
        $g.map(&n("interpolate"), &it, |&(a, b, t)| {
            (
                a.interpolate(b, t),
                a.interpolate(b, 0.0),
                a.interpolate(b, 1.0),
            )
        });
        $g.map(&n("conversions"), &iso, |a| {
            (
                a.to_transform(),
                a.to_affine(),
                a.to_mat4(),
                $Tr::from(*a),
                $A::from(*a),
            )
        });
        $g.map(&n("is_finite_nan"), &iso, |a| (a.is_finite(), a.is_nan()));
        $g.map(&n("abs_diff_eq"), &it, |&(a, b, t)| a.abs_diff_eq(b, t));
        $g.map(&n("to_from_array"), &iso, |a| {
            (a.to_array(), $I::from_array(a.to_array()))
        });
        $g.map(&n("write_le_bytes"), &iso, |a| {
            let mut buf = [0u8; 60];
            (
                a.write_le_bytes(&mut buf),
                buf,
                a.write_le_bytes(&mut buf[..$I::BYTE_LEN - 1]),
            )
        });
        $g.map(
            &n("from_le_bytes"),
            &[bytes.clone(), full_bytes($I::BYTE_LEN, $seed)].concat(),
            |b| $I::from_le_bytes(b),
        );
        $g.map(&n(stringify!($as_i)), &iso, |a| a.$as_i());
        (tr, iv.iter().map(|&(_, v)| v).collect::<Vec<$V3>>())
    }};
}

fn transform_suite(g: &mut Golden) {
    let (tr, v3) = transform_suite!(g, f32, Quat, Vec3, Mat3, Mat4, Affine3, Transform, Isometry3,
        0x6_0033, prec: as_daffine3 as_dtransform as_disometry3);
    let (dtr, dv3) = transform_suite!(g, f64, DQuat, DVec3, DMat3, DMat4, DAffine3, DTransform,
        DIsometry3, 0x6_0065, prec: as_affine3 as_transform as_isometry3);
    g.map("From::<f32>::for_f64_transforms", &[()], |_| {
        let t = Transform::from_rotation_translation(Quat::from_rotation_y(0.1), Vec3::X);
        (
            DAffine3::from(t.to_affine()),
            DTransform::from(t),
            DIsometry3::from(t.rigid_part()),
        )
    });
    let diso: Vec<(DIsometry3, DVec3)> = (0..dtr.len())
        .map(|i| (dtr[i].rigid_part(), dv3[(i * 5 + 1) % dv3.len()]))
        .collect();
    g.map("DIsometry3::relative_to", &diso, |&(a, o)| {
        (
            a.relative_to(o),
            a.relative_to(a.translation + DVec3::new(0.5, -0.25, 1e-3)),
        )
    });

    // LargeTransform: f32 rotation and scale with an f64 translation, far from the origin.
    let mut lt: Vec<LargeTransform> = vec![LargeTransform::IDENTITY, LargeTransform::NAN];
    for i in 0..tr.len() {
        let t = tr[i];
        let far = dv3[(i * 3 + 1) % dv3.len()] * if i % 2 == 0 { 1.0 } else { 1e6 };
        lt.push(LargeTransform::new(far, t.rotation, t.scale));
    }
    let lp: Vec<(LargeTransform, Transform)> = (0..lt.len())
        .map(|i| (lt[i], tr[(i * 7 + 3) % tr.len()]))
        .collect();
    let lv: Vec<(LargeTransform, DVec3)> = (0..lt.len())
        .map(|i| (lt[i], dv3[(i * 5 + 2) % dv3.len()]))
        .collect();
    let ld: Vec<(LargeTransform, f64)> = (0..lt.len())
        .map(|i| (lt[i], [0.0, 1e-9, 1e-3, 1.0, f64::NAN][i % 5]))
        .collect();
    g.map("LargeTransform::consts", &[()], |_| {
        (
            LargeTransform::IDENTITY,
            LargeTransform::NAN,
            LargeTransform::BYTE_LEN,
            LargeTransform::default(),
        )
    });
    g.map("LargeTransform::from_parts", &lv, |&(a, v)| {
        (
            LargeTransform::new(v, a.rotation, a.scale),
            LargeTransform::from_translation(v),
        )
    });
    g.map("LargeTransform::from_transform", &tr, |&t| {
        (LargeTransform::from_transform(t), LargeTransform::from(t))
    });
    g.map("LargeTransform::from_dtransform", &dtr, |&t| {
        LargeTransform::from_dtransform(t)
    });
    g.map("LargeTransform::to_dtransform", &lt, |a| a.to_dtransform());
    g.map("LargeTransform::to_daffine3", &lt, |a| a.to_daffine3());
    g.map("LargeTransform::relative_to", &lv, |&(a, o)| {
        (
            a.relative_to(o),
            a.relative_to(a.translation + DVec3::new(0.5, -0.25, 1e-3)),
        )
    });
    g.map("LargeTransform::transform", &lv, |&(a, p)| {
        (a.transform_point3(p), a.transform_vector3(p))
    });
    g.map("LargeTransform::mul_transform", &lp, |&(a, b)| {
        let mut c = a;
        c *= b;
        (a.mul_transform(b), a * b, c)
    });
    g.map("LargeTransform::is_finite_nan", &lt, |a| {
        (a.is_finite(), a.is_nan())
    });
    g.map("LargeTransform::abs_diff_eq", &ld, |&(a, t)| {
        (
            a.abs_diff_eq(a, t),
            a.abs_diff_eq(LargeTransform::IDENTITY, t),
            a.abs_diff_eq(
                LargeTransform::from_translation(a.translation + DVec3::X * 1e-6),
                t,
            ),
        )
    });
    g.map("LargeTransform::write_le_bytes", &lt, |a| {
        let mut buf = [0u8; 60];
        (
            a.write_le_bytes(&mut buf),
            buf,
            a.write_le_bytes(&mut buf[..LargeTransform::BYTE_LEN - 1]),
        )
    });
    g.map(
        "LargeTransform::from_le_bytes",
        &[
            byte_corpus(0x6_0099),
            full_bytes(LargeTransform::BYTE_LEN, 0x6_0099),
        ]
        .concat(),
        |b| LargeTransform::from_le_bytes(b),
    );
    let _ = v3;
}

// ---------------------------------------------------------------------------------------------
// Bounds and queries: `Aabb`, `Sphere`, `Plane`, `Ray`, `Frustum` (M3).
// ---------------------------------------------------------------------------------------------

/// The bounds of one precision. Raw corpus values mixed with structured inputs: boxes and
/// spheres near each other so that every query has hits and misses, empty and NaN bounds, rays
/// aimed at the bounds, the three projections with a view.
macro_rules! bounds_suite {
    ($g:ident, $T:ident, $Q:ident, $V3:ident, $V4:ident, $M4:ident, $A:ident, $Aabb:ident,
     $Sphere:ident, $Plane:ident, $Ray:ident, $Frustum:ident, $seed:expr) => {{
        let s: Vec<$T> = corpus($seed);
        let ordinary: Vec<$T> = s.iter().copied().filter(|x| x.abs() <= 10.0).collect();
        let pick = |i: usize, k: usize| ordinary[(i * 7 + k * 13 + 1) % ordinary.len()];
        let raw = |i: usize, k: usize| s[(i * 5 + k * 11 + 3) % s.len()];
        let sc: Vec<$T> = s.clone();
        let n_items = s.len() / 2;
        let pv = |i: usize, k: usize| $V3::new(pick(i, k), pick(i, k + 1), pick(i, k + 2));
        let v3: Vec<$V3> = vectors::<$T, $V3, 3>(
            &[$V3::ZERO, $V3::X, $V3::NEG_Y, $V3::NAN, $V3::INFINITY],
            &s,
            $V3::from_array,
        );
        let bytes = byte_corpus($seed ^ 0xd);

        // Boxes.
        let mut boxes: Vec<$Aabb> = vec![
            $Aabb::EMPTY,
            $Aabb::from_min_max($V3::ONE, $V3::ZERO),
            $Aabb::from_min_max($V3::ZERO, $V3::NAN),
            $Aabb::from_min_max($V3::ONE, $V3::ONE),
            $Aabb::from_min_max($V3::splat(-1.0), $V3::ONE),
        ];
        for i in 0..n_items {
            boxes.push($Aabb::from_array(core::array::from_fn(|k| raw(i, k))));
            boxes.push($Aabb::from_center_half_extents(
                pv(i, 0),
                pv(i, 3).abs() * 0.5,
            ));
        }
        // Spheres.
        let mut spheres: Vec<$Sphere> = vec![
            $Sphere::EMPTY,
            $Sphere::new($V3::ZERO, 0.0),
            $Sphere::new($V3::ZERO, -1.0),
            $Sphere::new($V3::NAN, 1.0),
            $Sphere::new($V3::ONE, 2.0),
        ];
        for i in 0..n_items {
            spheres.push($Sphere::from_array(core::array::from_fn(|k| raw(i, k))));
            spheres.push($Sphere::new(pv(i, 1), pick(i, 4).abs() * 0.5));
        }
        // Planes.
        let mut planes: Vec<$Plane> = vec![
            $Plane::default(),
            $Plane::from_normal_d($V3::Y, 0.0),
            $Plane::from_normal_d($V3::NAN, 1.0),
        ];
        for i in 0..n_items {
            planes.push($Plane::from_array(core::array::from_fn(|k| raw(i, k))));
            planes.push($Plane::from_point_normal(
                pv(i, 0),
                pv(i, 3).normalize_or($V3::Y),
            ));
        }
        // Rays: raw, and aimed from a random point at a random point near the bounds.
        let mut rays: Vec<$Ray> = vec![
            $Ray::default(),
            $Ray::new($V3::ZERO, $V3::FORWARD),
            $Ray::new($V3::NAN, $V3::X),
            $Ray::new($V3::ZERO, $V3::new(0.0, 0.0, 0.0)),
        ];
        for i in 0..n_items {
            rays.push($Ray::from_array(core::array::from_fn(|k| raw(i, k))));
            let from = pv(i, 2) * 3.0;
            let to = pv(i, 5);
            let d = if i % 2 == 0 {
                (to - from).normalize_or($V3::X)
            } else {
                to - from
            };
            rays.push($Ray::new(from, d));
        }
        // Affine transforms.
        let mut af: Vec<$A> = vec![$A::IDENTITY, $A::ZERO, $A::NAN];
        for i in 0..n_items / 2 {
            af.push($A::from_cols_array(core::array::from_fn(|k| raw(i, k))));
            af.push($A::from_scale_rotation_translation(
                pv(i, 0),
                $Q::from_euler(pick(i, 3), pick(i, 4), pick(i, 5)),
                pv(i, 6),
            ));
        }
        // Frustums: the three projections with views, raw and NaN matrices.
        let mut fr: Vec<$Frustum> = vec![
            $Frustum::default(),
            $Frustum::from_view_projection($M4::NAN),
            $Frustum::from_view_projection($M4::IDENTITY),
        ];
        for i in 0..256 {
            fr.push($Frustum::from_view_projection($M4::from_cols_array(
                core::array::from_fn(|k| raw(i, k)),
            )));
            let view = $M4::look_at_rh(pv(i, 0) * 3.0, pv(i, 3), $V3::UP);
            let fov = pick(i, 6).abs() * 0.25 + 0.2;
            let aspect = pick(i, 7).abs() * 0.3 + 0.5;
            let proj = match i % 3 {
                0 => $M4::perspective_infinite_reverse_rh(fov, aspect, 0.1),
                1 => $M4::perspective_rh(fov, aspect, 0.1, 50.0),
                _ => $M4::orthographic_rh(-5.0, 5.0, -4.0, 4.0, -1.0, 30.0),
            };
            fr.push($Frustum::from_view_projection(proj * view));
        }
        let mats: Vec<$M4> = (0..512)
            .map(|i| {
                if i % 4 == 0 {
                    $M4::from_cols_array(core::array::from_fn(|k| raw(i, k)))
                } else {
                    let view = $M4::look_at_rh(pv(i, 0) * 3.0, pv(i, 3), $V3::UP);
                    match i % 4 {
                        1 => $M4::perspective_infinite_reverse_rh(0.9, 1.5, 0.05) * view,
                        2 => $M4::perspective_rh(1.2, 0.75, 0.5, 100.0) * view,
                        _ => $M4::orthographic_rh(-2.0, 2.0, -1.0, 1.0, 0.5, 9.0) * view,
                    }
                }
            })
            .collect();

        let bb: Vec<($Aabb, $Aabb)> = pairs(&boxes);
        let bv: Vec<($Aabb, $V3)> = (0..boxes.len())
            .map(|i| (boxes[i], v3[(i * 3 + 2) % v3.len()]))
            .collect();
        let bt: Vec<($Aabb, $T)> = (0..boxes.len())
            .map(|i| (boxes[i], sc[(i * 5 + 1) % sc.len()]))
            .collect();
        let ba: Vec<($Aabb, $A)> = (0..boxes.len())
            .map(|i| (boxes[i], af[(i * 3 + 1) % af.len()]))
            .collect();
        let point_sets: Vec<Vec<$V3>> = (0..256usize)
            .map(|i| {
                (0..i % 9)
                    .map(|k| v3[(i * 11 + k * 5) % v3.len()])
                    .collect()
            })
            .collect();
        let ss: Vec<($Sphere, $Sphere)> = pairs(&spheres);
        let sv: Vec<($Sphere, $V3)> = (0..spheres.len())
            .map(|i| (spheres[i], v3[(i * 3 + 2) % v3.len()]))
            .collect();
        let sb: Vec<($Sphere, $Aabb)> = (0..spheres.len())
            .map(|i| (spheres[i], boxes[(i * 5 + 3) % boxes.len()]))
            .collect();
        let sa: Vec<($Sphere, $A)> = (0..spheres.len())
            .map(|i| (spheres[i], af[(i * 3 + 1) % af.len()]))
            .collect();
        let sm: Vec<($Sphere, $M4)> = (0..spheres.len())
            .map(|i| {
                let proj = match i % 4 {
                    0 => {
                        $M4::perspective_infinite_reverse_rh(pick(i, 0).abs() * 0.2 + 0.3, 1.0, 0.1)
                    }
                    1 => $M4::perspective_rh(1.0, 1.5, 0.1, 10.0),
                    2 => $M4::orthographic_rh(-1.0, 1.0, -2.0, 2.0, 0.0, 10.0),
                    _ => mats[i % mats.len()],
                };
                (spheres[i], proj)
            })
            .collect();
        let pv3: Vec<($Plane, $V3)> = (0..planes.len())
            .map(|i| (planes[i], v3[(i * 3 + 2) % v3.len()]))
            .collect();
        let tri: Vec<($V3, $V3, $V3)> = triples(&v3);
        let rb: Vec<($Ray, $Aabb)> = (0..rays.len())
            .map(|i| (rays[i], boxes[(i * 3 + 1) % boxes.len()]))
            .collect();
        let rs: Vec<($Ray, $Sphere)> = (0..rays.len())
            .map(|i| (rays[i], spheres[(i * 3 + 1) % spheres.len()]))
            .collect();
        let rp: Vec<($Ray, $Plane)> = (0..rays.len())
            .map(|i| (rays[i], planes[(i * 3 + 1) % planes.len()]))
            .collect();
        let rtri: Vec<($Ray, ($V3, $V3, $V3))> = (0..rays.len())
            .map(|i| {
                let t = if i % 2 == 0 {
                    tri[i % tri.len()]
                } else {
                    (pv(i, 0), pv(i, 1), pv(i, 2))
                };
                (rays[i], t)
            })
            .collect();
        let ra: Vec<($Ray, $A)> = (0..rays.len())
            .map(|i| (rays[i], af[(i * 3 + 1) % af.len()]))
            .collect();
        let rt: Vec<($Ray, $T)> = (0..rays.len())
            .map(|i| (rays[i], sc[(i * 5 + 1) % sc.len()]))
            .collect();
        let fv: Vec<($Frustum, $V3)> = (0..fr.len())
            .flat_map(|i| (0..8).map(move |k| (i, k)))
            .map(|(i, k)| (fr[i], v3[(i * 3 + k * 7) % v3.len()]))
            .collect();
        let fs: Vec<($Frustum, $Sphere)> = (0..fr.len())
            .flat_map(|i| (0..8).map(move |k| (i, k)))
            .map(|(i, k)| (fr[i], spheres[(i * 5 + k * 3) % spheres.len()]))
            .collect();
        let fb: Vec<($Frustum, $Aabb)> = (0..fr.len())
            .flat_map(|i| (0..8).map(move |k| (i, k)))
            .map(|(i, k)| (fr[i], boxes[(i * 5 + k * 3) % boxes.len()]))
            .collect();

        let n = |f: &str| format!("{}::{f}", stringify!($Aabb));
        $g.map(&n("consts"), &[()], |_| {
            ($Aabb::EMPTY, $Aabb::BYTE_LEN, $Aabb::default())
        });
        $g.map(&n("constructors"), &bv, |&(b, v)| {
            (
                $Aabb::from_min_max(b.min, v),
                $Aabb::from_corners(b.min, v),
                $Aabb::from_center_half_extents(b.max, v),
            )
        });
        $g.map(&n("try_from_points"), &point_sets, |p| {
            $Aabb::try_from_points(p)
        });
        $g.map(&n("measures"), &boxes, |b| {
            (b.is_empty(), b.center(), b.half_extents(), b.size())
        });
        $g.map(&n("corners"), &boxes, |b| b.corners());
        $g.map(&n("contains_point"), &bv, |&(b, p)| {
            (b.contains_point(p), b.contains_point(b.center()))
        });
        $g.map(&n("contains_aabb"), &bb, |&(a, b)| {
            (a.contains_aabb(b), a.contains_aabb(a))
        });
        $g.map(&n("intersects_aabb"), &bb, |&(a, b)| a.intersects_aabb(b));
        $g.map(&n("intersect"), &bb, |&(a, b)| a.intersect(b));
        $g.map(&n("union"), &bb, |&(a, b)| a.union(b));
        $g.map(&n("inflate"), &bt, |&(b, t)| b.inflate(t));
        $g.map(&n("closest_point"), &bv, |&(b, p)| {
            (b.closest_point(p), b.distance_squared_to_point(p))
        });
        $g.map(&n("transform"), &ba, |&(b, a)| b.transform(a));
        $g.map(&n("to_from_array"), &boxes, |b| {
            (b.to_array(), $Aabb::from_array(b.to_array()))
        });
        $g.map(&n("write_le_bytes"), &boxes, |b| {
            let mut buf = [0u8; 60];
            (
                b.write_le_bytes(&mut buf),
                buf,
                b.write_le_bytes(&mut buf[..$Aabb::BYTE_LEN - 1]),
            )
        });
        $g.map(
            &n("from_le_bytes"),
            &[bytes.clone(), full_bytes($Aabb::BYTE_LEN, $seed)].concat(),
            |b| $Aabb::from_le_bytes(b),
        );

        let n = |f: &str| format!("{}::{f}", stringify!($Sphere));
        $g.map(&n("consts"), &[()], |_| {
            ($Sphere::EMPTY, $Sphere::BYTE_LEN, $Sphere::default())
        });
        $g.map(&n("new_is_empty"), &sv, |&(s, v)| {
            ($Sphere::new(v, s.radius), s.is_empty())
        });
        $g.map(&n("from_aabb"), &boxes, |&b| $Sphere::from_aabb(b));
        $g.map(&n("try_from_points"), &point_sets, |p| {
            $Sphere::try_from_points(p)
        });
        $g.map(&n("contains_point"), &sv, |&(s, p)| {
            (s.contains_point(p), s.contains_point(s.center))
        });
        $g.map(&n("intersects_sphere"), &ss, |&(a, b)| {
            a.intersects_sphere(b)
        });
        $g.map(&n("intersects_aabb"), &sb, |&(s, b)| s.intersects_aabb(b));
        $g.map(&n("transform"), &sa, |&(s, a)| s.transform(a));
        $g.map(&n("projected_radius"), &sm, |&(s, m)| s.projected_radius(m));
        $g.map(&n("to_from_array"), &spheres, |s| {
            (s.to_array(), $Sphere::from_array(s.to_array()))
        });
        $g.map(&n("write_le_bytes"), &spheres, |s| {
            let mut buf = [0u8; 40];
            (
                s.write_le_bytes(&mut buf),
                buf,
                s.write_le_bytes(&mut buf[..$Sphere::BYTE_LEN - 1]),
            )
        });
        $g.map(&n("from_le_bytes"), &bytes, |b| $Sphere::from_le_bytes(b));

        let n = |f: &str| format!("{}::{f}", stringify!($Plane));
        $g.map(&n("consts"), &[()], |_| {
            ($Plane::BYTE_LEN, $Plane::default())
        });
        $g.map(&n("constructors"), &pv3, |&(p, v)| {
            (
                $Plane::from_normal_d(v, p.d),
                $Plane::from_point_normal(v, p.normal),
            )
        });
        $g.map(&n("try_from_points"), &tri, |&(a, b, c)| {
            $Plane::try_from_points(a, b, c)
        });
        $g.map(&n("try_normalize"), &planes, |p| p.try_normalize());
        $g.map(&n("signed_distance"), &pv3, |&(p, v)| {
            (p.signed_distance(v), p.project_point(v))
        });
        $g.map(&n("vec4_array"), &planes, |p| {
            (
                p.to_vec4(),
                $Plane::from_vec4(p.to_vec4()),
                p.to_array(),
                $Plane::from_array(p.to_array()),
            )
        });
        $g.map(&n("write_le_bytes"), &planes, |p| {
            let mut buf = [0u8; 40];
            (
                p.write_le_bytes(&mut buf),
                buf,
                p.write_le_bytes(&mut buf[..$Plane::BYTE_LEN - 1]),
            )
        });
        $g.map(&n("from_le_bytes"), &bytes, |b| $Plane::from_le_bytes(b));

        let n = |f: &str| format!("{}::{f}", stringify!($Ray));
        $g.map(&n("consts"), &[()], |_| ($Ray::BYTE_LEN, $Ray::default()));
        $g.map(&n("new_at"), &rt, |&(r, t)| {
            ($Ray::new(r.direction, r.origin), r.at(t))
        });
        $g.map(&n("transform"), &ra, |&(r, a)| r.transform(a));
        $g.map(&n("intersect_aabb"), &rb, |&(r, b)| r.intersect_aabb(b));
        $g.map(&n("intersect_sphere"), &rs, |&(r, s)| r.intersect_sphere(s));
        $g.map(&n("intersect_plane"), &rp, |&(r, p)| r.intersect_plane(p));
        $g.map(&n("intersect_triangle"), &rtri, |&(r, (a, b, c))| {
            (r.intersect_triangle(a, b, c), r.intersect_triangle(a, c, b))
        });
        $g.map(&n("to_from_array"), &rays, |r| {
            (r.to_array(), $Ray::from_array(r.to_array()))
        });
        $g.map(&n("write_le_bytes"), &rays, |r| {
            let mut buf = [0u8; 60];
            (
                r.write_le_bytes(&mut buf),
                buf,
                r.write_le_bytes(&mut buf[..$Ray::BYTE_LEN - 1]),
            )
        });
        $g.map(
            &n("from_le_bytes"),
            &[bytes.clone(), full_bytes($Ray::BYTE_LEN, $seed)].concat(),
            |b| $Ray::from_le_bytes(b),
        );

        let n = |f: &str| format!("{}::{f}", stringify!($Frustum));
        $g.map(&n("default"), &[()], |_| $Frustum::default());
        $g.map(&n("from_view_projection"), &mats, |&m| {
            $Frustum::from_view_projection(m)
        });
        $g.map(&n("contains_point"), &fv, |&(f, p)| f.contains_point(p));
        $g.map(&n("test_sphere"), &fs, |&(f, s)| {
            (f.test_sphere(s), f.intersects_sphere(s))
        });
        $g.map(&n("test_aabb"), &fb, |&(f, b)| {
            (f.test_aabb(b), f.intersects_aabb(b))
        });
        let _ = $V4::ZERO;
    }};
}

fn bounds_suite(g: &mut Golden) {
    bounds_suite!(
        g, f32, Quat, Vec3, Vec4, Mat4, Affine3, Aabb, Sphere, Plane, Ray, Frustum, 0x6_0034
    );
    bounds_suite!(
        g, f64, DQuat, DVec3, DVec4, DMat4, DAffine3, DAabb, DSphere, DPlane, DRay, DFrustum,
        0x6_0066
    );
}

// ---------------------------------------------------------------------------------------------
// Batch functions over slices (M3).
// ---------------------------------------------------------------------------------------------

/// The batch functions of one precision over slices of several lengths (0 to 300), with a
/// mismatched output length for every one.
macro_rules! batch_suite {
    ($g:ident, $T:ident, $Q:ident, $V3:ident, $M4:ident, $A:ident, $Tr:ident, $Aabb:ident,
     $Sphere:ident, $Frustum:ident, $seed:expr) => {{
        let s: Vec<$T> = corpus($seed);
        let ordinary: Vec<$T> = s.iter().copied().filter(|x| x.abs() <= 10.0).collect();
        let pick = |i: usize, k: usize| ordinary[(i * 7 + k * 13 + 1) % ordinary.len()];
        let raw = |i: usize, k: usize| s[(i * 5 + k * 11 + 3) % s.len()];
        let pv = |i: usize, k: usize| $V3::new(pick(i, k), pick(i, k + 1), pick(i, k + 2));
        let item = |i: usize, k: usize| if i % 5 == 0 { raw(i, k) } else { pick(i, k) };
        let lens = [0usize, 1, 3, 17, 64, 300];
        let affine = |i: usize| {
            if i % 7 == 0 {
                $A::from_cols_array(core::array::from_fn(|k| raw(i, k)))
            } else {
                $A::from_scale_rotation_translation(
                    pv(i, 0),
                    $Q::from_euler(pick(i, 3), pick(i, 4), pick(i, 5)),
                    pv(i, 6),
                )
            }
        };
        let trs = |i: usize| $Tr::from_array(core::array::from_fn(|k| item(i, k)));
        let point = |i: usize| $V3::new(item(i, 0), item(i, 1), item(i, 2)) * 2.0;
        let cases: Vec<(usize, usize)> = lens
            .iter()
            .enumerate()
            .flat_map(|(j, &n)| [(j, n), (j + 100, n)])
            .collect();

        let n = |f: &str| format!("{}::{f}", stringify!($A));
        $g.map(&n("batch_transform"), &cases, |&(j, len)| {
            let a = affine(j + 1);
            let pts: Vec<$V3> = (0..len).map(|i| point(i + j)).collect();
            let boxes: Vec<$Aabb> = (0..len)
                .map(|i| $Aabb::from_corners(point(i + j), point(i + j + 9)))
                .collect();
            let mut o1 = vec![$V3::ZERO; len];
            let mut o2 = vec![$V3::ZERO; len];
            let mut o3 = vec![$Aabb::EMPTY; len];
            let mut bad = vec![$V3::ZERO; len + 1];
            let r = (
                a.transform_points(&pts, &mut o1),
                a.transform_vectors(&pts, &mut o2),
                a.transform_aabbs(&boxes, &mut o3),
                a.transform_points(&pts, &mut bad),
            );
            (r, o1, o2, o3)
        });
        $g.map(&n("mul_transforms"), &cases, |&(j, len)| {
            let l: Vec<$A> = (0..len).map(|i| affine(i + j)).collect();
            let r: Vec<$A> = (0..len).map(|i| affine(i * 3 + j + 1)).collect();
            let mut out = vec![$A::IDENTITY; len];
            let ok = $A::mul_transforms(&l, &r, &mut out);
            let bad = $A::mul_transforms(&l, &r[..len.saturating_sub(1)], &mut out);
            (ok, bad, out)
        });
        let n = |f: &str| format!("{}::{f}", stringify!($Tr));
        $g.map(&n("batch"), &cases, |&(j, len)| {
            let l: Vec<$Tr> = (0..len).map(|i| trs(i + j)).collect();
            let r: Vec<$Tr> = (0..len).map(|i| trs(i * 3 + j + 1)).collect();
            let mut out = vec![$Tr::IDENTITY; len];
            let mut aff = vec![$A::IDENTITY; len];
            let ok = (
                $Tr::mul_transforms(&l, &r, &mut out),
                $Tr::to_affines(&l, &mut aff),
            );
            let bad = $Tr::to_affines(&l, &mut vec![$A::IDENTITY; len + 2]);
            (ok, bad, out, aff)
        });
        let n = |f: &str| format!("{}::{f}", stringify!($Frustum));
        $g.map(&n("cull"), &cases, |&(j, len)| {
            let view = $M4::look_at_rh(pv(j, 0) * 3.0, pv(j, 3), $V3::UP);
            let f = $Frustum::from_view_projection(match j % 3 {
                0 => $M4::perspective_infinite_reverse_rh(1.0, 1.5, 0.1) * view,
                1 => $M4::perspective_rh(0.8, 1.0, 0.1, 20.0) * view,
                _ => $M4::orthographic_rh(-5.0, 5.0, -5.0, 5.0, 0.0, 20.0) * view,
            });
            let centers: Vec<$V3> = (0..len).map(|i| point(i + j) * 2.0).collect();
            let radii: Vec<$T> = (0..len).map(|i| item(i + j, 4)).collect();
            let spheres: Vec<$Sphere> = centers
                .iter()
                .zip(&radii)
                .map(|(&c, &r)| $Sphere::new(c, r))
                .collect();
            let maxs: Vec<$V3> = (0..len)
                .map(|i| centers[i] + point(i + j + 5).abs())
                .collect();
            let boxes: Vec<$Aabb> = centers
                .iter()
                .zip(&maxs)
                .map(|(&a, &b)| $Aabb::from_min_max(a, b))
                .collect();
            let mut v = [
                vec![false; len],
                vec![false; len],
                vec![false; len],
                vec![false; len],
            ];
            let [v0, v1, v2, v3] = &mut v;
            let r = (
                f.cull_spheres(&spheres, v0),
                f.cull_spheres_soa(&centers, &radii, v1),
                f.cull_aabbs(&boxes, v2),
                f.cull_aabbs_soa(&centers, &maxs, v3),
                f.cull_spheres(&spheres, &mut vec![false; len + 1]),
            );
            (r, v.to_vec())
        });
    }};
}

fn batch_suite(g: &mut Golden) {
    batch_suite!(
        g, f32, Quat, Vec3, Mat4, Affine3, Transform, Aabb, Sphere, Frustum, 0x6_0035
    );
    batch_suite!(
        g, f64, DQuat, DVec3, DMat4, DAffine3, DTransform, DAabb, DSphere, DFrustum, 0x6_0067
    );
}

// ---------------------------------------------------------------------------------------------
// The suite.
// ---------------------------------------------------------------------------------------------

#[test]
fn golden() {
    let mut g = Golden::new();
    scalar_suite::<f32>(&mut g, "f32", 0x5eed_0032);
    scalar_suite::<f64>(&mut g, "f64", 0x5eed_0064);
    vector_suite(&mut g);
    rect_suite(&mut g);
    rotation_suite(&mut g);
    transform_suite(&mut g);
    bounds_suite(&mut g);
    batch_suite(&mut g);
    g.check();
}
