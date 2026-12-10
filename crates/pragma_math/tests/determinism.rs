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
    BVec2, BVec3, BVec4, DRect, DVec2, DVec3, DVec4, IVec2, IVec3, IVec4, Rect, UVec2, UVec3,
    UVec4, Vec2, Vec3, Vec4,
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
feed_via_array!(UVec2, UVec3, UVec4, BVec2, BVec3, BVec4, Rect, DRect);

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
// The suite.
// ---------------------------------------------------------------------------------------------

#[test]
fn golden() {
    let mut g = Golden::new();
    scalar_suite::<f32>(&mut g, "f32", 0x5eed_0032);
    scalar_suite::<f64>(&mut g, "f64", 0x5eed_0064);
    vector_suite(&mut g);
    rect_suite(&mut g);
    g.check();
}
