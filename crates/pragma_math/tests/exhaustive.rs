//! Exhaustive checks over all 2^32 `f32` bit patterns (DECISIONS #22).
//!
//! Every operation of `scalar` implemented differently from `libm` — the exactly specified ones
//! (`sqrt` through `llvm.sqrt`, the magic-number roundings, the bit `abs`/`copysign`) and the own
//! `sin`/`cos` kernel — is compared with the pinned `libm` on every `f32` input. The exact
//! operations must match everywhere; the kernel must differ exactly on the pinned list.
//!
//! The tests are `#[ignore]`: each takes seconds in a release build and many minutes in debug. CI
//! runs them in the release job (`cargo test --release -- --include-ignored`). Locally:
//!
//! ```text
//! cargo test -p pragma_math --release --test exhaustive -- --include-ignored
//! ```

#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test code: the library's no-panic lints do not apply to the harness"
)]

use pragma_math::scalar;
use std::sync::Mutex;
use std::thread;

/// At most this many differing inputs are collected per check (the report, not the check, is
/// truncated: the count is always complete).
const MAX_REPORTED: usize = 64;

fn threads() -> u64 {
    thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 64) as u64
}

/// Runs `differs` on every `f32` bit pattern on all cores; returns the number of inputs where it
/// returned `true` and the first [`MAX_REPORTED`] of them, sorted.
fn scan(differs: impl Fn(f32) -> bool + Sync) -> (u64, Vec<u32>) {
    let threads = threads();
    let total: u64 = 1 << 32;
    let chunk = total.div_ceil(threads);
    let found = Mutex::new((0u64, Vec::new()));
    thread::scope(|s| {
        for t in 0..threads {
            let differs = &differs;
            let found = &found;
            s.spawn(move || {
                let start = t * chunk;
                let end = ((t + 1) * chunk).min(total);
                let mut count = 0u64;
                let mut list = Vec::new();
                for bits in start..end {
                    let bits = bits as u32;
                    if differs(f32::from_bits(bits)) {
                        count += 1;
                        if list.len() < MAX_REPORTED {
                            list.push(bits);
                        }
                    }
                }
                let mut f = found.lock().unwrap();
                f.0 += count;
                f.1.extend(list);
            });
        }
    });
    let (count, mut list) = found.into_inner().unwrap();
    list.sort_unstable();
    list.truncate(MAX_REPORTED);
    (count, list)
}

/// Equal results: the same bits, or both NaN (NaN payloads are outside the contract, #9).
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn show(list: &[u32]) -> Vec<String> {
    list.iter()
        .map(|&b| format!("{:#010x} ({:e})", b, f32::from_bits(b)))
        .collect()
}

fn assert_none(name: &str, (count, list): (u64, Vec<u32>)) {
    assert_eq!(
        count,
        0,
        "{name}: {count} inputs differ from libm, first: {:#?}",
        show(&list)
    );
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn floor_equals_libm_on_every_f32() {
    assert_none("floor", scan(|x| !same(scalar::floor(x), libm::floorf(x))));
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn ceil_equals_libm_on_every_f32() {
    assert_none("ceil", scan(|x| !same(scalar::ceil(x), libm::ceilf(x))));
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn trunc_equals_libm_on_every_f32() {
    assert_none("trunc", scan(|x| !same(scalar::trunc(x), libm::truncf(x))));
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn round_equals_libm_on_every_f32() {
    assert_none("round", scan(|x| !same(scalar::round(x), libm::roundf(x))));
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn sqrt_equals_libm_on_every_f32() {
    assert_none("sqrt", scan(|x| !same(scalar::sqrt(x), libm::sqrtf(x))));
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn abs_equals_libm_bitwise_on_every_f32() {
    // A bit operation: equal also on NaN payloads.
    assert_none(
        "abs",
        scan(|x| scalar::abs(x).to_bits() != libm::fabsf(x).to_bits()),
    );
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn copysign_equals_libm_bitwise_on_every_f32() {
    let signs = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0000),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x8000_0001),
    ];
    assert_none(
        "copysign",
        scan(|x| {
            signs
                .iter()
                .any(|&s| scalar::copysign(x, s).to_bits() != libm::copysignf(x, s).to_bits())
        }),
    );
}

/// The inputs where the own `sin` kernel and `libm::sinf` differ (DECISIONS #22). At each, the
/// true value lies within 0.5 ULP + a hair of the kernel's result
/// ([`pinned_differences_are_correctly_rounded_or_nearly`]).
const SIN_DIFFERS: &[u32] = &[
    0x4040_6406, // 3.006105
    0xc040_6406, // -3.006105
];

/// The inputs where the own `cos` kernel and `libm::cosf` differ.
const COS_DIFFERS: &[u32] = &[];

fn check_kernel_list(name: &str, pinned: &[u32], (count, list): (u64, Vec<u32>)) {
    assert_eq!(
        (count, list.as_slice()),
        (pinned.len() as u64, pinned),
        "{name}: the differing inputs changed: {:#?}",
        show(&list)
    );
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn sin_kernel_differs_from_libm_only_on_the_pinned_list() {
    check_kernel_list(
        "sin",
        SIN_DIFFERS,
        scan(|x| !same(scalar::sin(x), libm::sinf(x))),
    );
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn cos_kernel_differs_from_libm_only_on_the_pinned_list() {
    check_kernel_list(
        "cos",
        COS_DIFFERS,
        scan(|x| !same(scalar::cos(x), libm::cosf(x))),
    );
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run in release"]
fn sin_cos_and_the_slice_equal_sin_and_cos_on_every_f32() {
    assert_none(
        "sin_cos",
        scan(|x| {
            let (s, c) = scalar::sin_cos(x);
            !(same(s, scalar::sin(x)) && same(c, scalar::cos(x)))
        }),
    );
    // The batch form, in blocks, against the scalar form.
    let threads = threads();
    let total: u64 = 1 << 32;
    let chunk = total.div_ceil(threads);
    let bad = Mutex::new(Vec::new());
    thread::scope(|s| {
        for t in 0..threads {
            let bad = &bad;
            s.spawn(move || {
                const BLOCK: usize = 4096;
                let mut x = vec![0.0f32; BLOCK];
                let mut sn = vec![0.0f32; BLOCK];
                let mut cs = vec![0.0f32; BLOCK];
                let end = ((t + 1) * chunk).min(total);
                let mut b = t * chunk;
                while b < end {
                    let n = ((end - b) as usize).min(BLOCK);
                    for (i, v) in x[..n].iter_mut().enumerate() {
                        *v = f32::from_bits((b + i as u64) as u32);
                    }
                    scalar::sin_cos_slice(&x[..n], &mut sn[..n], &mut cs[..n]).unwrap();
                    for i in 0..n {
                        let (s1, c1) = scalar::sin_cos(x[i]);
                        if !(same(s1, sn[i]) && same(c1, cs[i])) {
                            bad.lock().unwrap().push(x[i].to_bits());
                        }
                    }
                    b += n as u64;
                }
            });
        }
    });
    let bad = bad.into_inner().unwrap();
    assert!(
        bad.is_empty(),
        "sin_cos_slice differs from sin_cos at {} inputs: {:#?}",
        bad.len(),
        show(&bad[..bad.len().min(16)])
    );
}

/// At every pinned input the kernel's result is within 0.5001 ULP of the true value (the `f64`
/// `libm` result as the reference): the kernel is as accurate as `libm` there, it only rounds a
/// near-tie the other way.
#[test]
fn pinned_differences_are_correctly_rounded_or_nearly() {
    type Pair = (fn(f32) -> f32, fn(f64) -> f64);
    let cases: [(&[u32], Pair); 2] = [
        (SIN_DIFFERS, (scalar::sin::<f32>, libm::sin)),
        (COS_DIFFERS, (scalar::cos::<f32>, libm::cos)),
    ];
    for (pinned, (f32_fn, f64_fn)) in cases {
        for &bits in pinned {
            let x = f32::from_bits(bits);
            let got = f32_fn(x);
            let exact = f64_fn(f64::from(x));
            let ulp = f64::from(f32::from_bits(got.abs().to_bits() + 1) - got.abs());
            let err = (f64::from(got) - exact).abs() / ulp;
            assert!(err <= 0.5001, "{x:e}: error {err} ULP");
        }
    }
}
