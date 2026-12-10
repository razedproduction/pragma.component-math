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
impl<A: Feed, B: Feed> Feed for (A, B) {
    fn feed(&self, h: &mut Fnv) {
        self.0.feed(h);
        self.1.feed(h);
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
// The suite.
// ---------------------------------------------------------------------------------------------

#[test]
fn golden() {
    let mut g = Golden::new();
    scalar_suite::<f32>(&mut g, "f32", 0x5eed_0032);
    scalar_suite::<f64>(&mut g, "f64", 0x5eed_0064);
    g.check();
}
