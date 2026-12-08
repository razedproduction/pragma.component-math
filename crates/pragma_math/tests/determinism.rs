//! The determinism golden suite (DECISIONS.md #17).
//!
//! Every public function runs over a fixed corpus of inputs — special values, values around
//! interesting points and raw random bit patterns (subnormals, huge magnitudes, NaNs) — and the
//! canonical bits of every output are hashed with FNV-1a 64. The hashes in `golden/scalar.txt`
//! are **one set for all platforms**: CI runs this test on Windows and Linux, in debug and
//! release, and any difference fails. That is the crate's central promise.
//!
//! A deliberate change of results (a new `libm`, a new formula) re-blesses the file:
//! `PRAGMA_MATH_BLESS=1 cargo test -p pragma_math --test determinism`, and the PR says why.

#![allow(
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test harness: the no-panic rules are for the library"
)]

use pragma_math::scalar::{self, Real, canonical_bits};
use std::collections::BTreeMap;
use std::fmt::Write as _;

const GOLDEN: &str = include_str!("golden/scalar.txt");
const RANDOM_INPUTS: usize = 4096;

/// FNV-1a 64 over little-endian bytes.
#[derive(Clone, Copy)]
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

/// xorshift64*: a fixed, platform-independent input stream.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

trait Corpus: Real {
    fn corpus() -> Vec<Self>;
    fn hash_into(self, h: &mut Fnv);
}

macro_rules! corpus {
    ($t:ident, $bits:ident) => {
        impl Corpus for $t {
            fn corpus() -> Vec<$t> {
                let mut v: Vec<$t> = vec![
                    0.0,
                    -0.0,
                    1.0,
                    -1.0,
                    0.5,
                    -0.5,
                    2.0,
                    10.0,
                    100.0,
                    1e-3,
                    1e6,
                    $t::MIN_POSITIVE,
                    -$t::MIN_POSITIVE,
                    $t::MAX,
                    $t::MIN,
                    $t::EPSILON,
                    $t::INFINITY,
                    $t::NEG_INFINITY,
                    $t::NAN,
                    $t::from_bits(1), // smallest subnormal
                ];
                // Around multiples of π/4, where argument reduction is hardest.
                for k in -64_i32..=64 {
                    let x = $t::from(k as i16) * core::$t::consts::FRAC_PI_4;
                    v.extend([
                        x,
                        $t::from_bits(x.to_bits().wrapping_add(1)),
                        $t::from_bits(x.to_bits().wrapping_sub(1)),
                    ]);
                }
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
                for i in 0..RANDOM_INPUTS {
                    let r = rng.next();
                    let x = if i % 2 == 0 {
                        // Raw bits: every exponent, subnormals, NaNs.
                        $t::from_bits(r as $bits)
                    } else {
                        // Uniform-ish in -1000..1000, where game values live.
                        ((r >> 11) as f64 / (1u64 << 53) as f64 * 2000.0 - 1000.0) as $t
                    };
                    v.push(x);
                }
                v
            }
            fn hash_into(self, h: &mut Fnv) {
                h.bytes(&canonical_bits(self).to_le_bytes());
            }
        }
    };
}
corpus!(f32, u32);
corpus!(f64, u64);

fn hashes<T: Corpus>() -> BTreeMap<&'static str, u64> {
    let xs = T::corpus();
    let mut out = BTreeMap::new();
    let mut unary = |name: &'static str, f: &dyn Fn(T) -> T| {
        let mut h = Fnv::new();
        for &x in &xs {
            f(x).hash_into(&mut h);
        }
        out.insert(name, h.0);
    };
    unary("sin", &scalar::sin);
    unary("cos", &scalar::cos);
    unary("tan", &scalar::tan);
    unary("asin", &scalar::asin);
    unary("acos", &scalar::acos);
    unary("atan", &scalar::atan);
    unary("exp", &scalar::exp);
    unary("exp2", &scalar::exp2);
    unary("ln", &scalar::ln);
    unary("log2", &scalar::log2);
    unary("log10", &scalar::log10);
    unary("sqrt", &scalar::sqrt);
    unary("cbrt", &scalar::cbrt);
    unary("floor", &scalar::floor);
    unary("ceil", &scalar::ceil);
    unary("round", &scalar::round);
    unary("trunc", &scalar::trunc);
    unary("fract", &scalar::fract);
    unary("abs", &scalar::abs);
    unary("saturate", &scalar::saturate);
    unary("wrap_angle", &scalar::wrap_angle);
    unary("to_radians", &scalar::to_radians);
    unary("to_degrees", &scalar::to_degrees);
    unary("sin_cos.sin", &|x| scalar::sin_cos(x).0);
    unary("sin_cos.cos", &|x| scalar::sin_cos(x).1);

    // Binary and ternary functions take neighbouring corpus entries.
    let mut nary = |name: &'static str, f: &dyn Fn(T, T, T) -> T| {
        let mut h = Fnv::new();
        for w in xs.windows(3) {
            f(w[0], w[1], w[2]).hash_into(&mut h);
        }
        out.insert(name, h.0);
    };
    nary("atan2", &|a, b, _| scalar::atan2(a, b));
    nary("pow", &|a, b, _| scalar::pow(a, b));
    nary("hypot", &|a, b, _| scalar::hypot(a, b));
    nary("min", &|a, b, _| scalar::min(a, b));
    nary("max", &|a, b, _| scalar::max(a, b));
    nary("copysign", &|a, b, _| scalar::copysign(a, b));
    nary("clamp", &|a, b, c| scalar::clamp(a, b, c));
    nary("lerp", &|a, b, c| scalar::lerp(a, b, c));
    nary("inverse_lerp", &|a, b, c| {
        scalar::inverse_lerp(a, b, c).unwrap_or(T::INFINITY)
    });
    nary("smoothstep", &|a, b, c| scalar::smoothstep(a, b, c));
    out
}

fn render() -> String {
    let mut s = String::from(
        "# Determinism golden hashes (tests/determinism.rs): one set for every platform and profile.\n\
         # <type> <function> <FNV-1a 64 of the canonical output bits>\n",
    );
    for (ty, map) in [("f32", hashes::<f32>()), ("f64", hashes::<f64>())] {
        for (name, h) in map {
            writeln!(s, "{ty} {name} {h:016x}").unwrap();
        }
    }
    s
}

#[test]
fn golden_hashes() {
    let actual = render();
    if std::env::var_os("PRAGMA_MATH_BLESS").is_some() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/scalar.txt");
        std::fs::write(path, &actual).unwrap();
        return;
    }
    let expected: Vec<&str> = GOLDEN.lines().filter(|l| !l.starts_with('#')).collect();
    let actual_lines: Vec<&str> = actual.lines().filter(|l| !l.starts_with('#')).collect();
    let mismatches: Vec<String> = actual_lines
        .iter()
        .filter(|l| !expected.contains(l))
        .map(|l| format!("  got {l}"))
        .collect();
    assert!(
        mismatches.is_empty() && expected.len() == actual_lines.len(),
        "results differ from tests/golden/scalar.txt (a determinism break, or a deliberate \
         change that needs PRAGMA_MATH_BLESS=1):\n{}",
        mismatches.join("\n")
    );
}

/// The same inputs twice in one process give the same bits: no hidden state.
#[test]
fn repeatable_in_process() {
    assert_eq!(render(), render());
}
