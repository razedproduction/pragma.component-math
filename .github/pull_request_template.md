## What and why

<!-- Briefly: what changes and which roadmap milestone / task it closes. -->

## Checklist

- [ ] `cargo fmt`, `clippy -D warnings`, `cargo test` (debug **and** `--release`) pass locally
- [ ] `python tools/audit_workspace.py .` is clean
- [ ] New public items are documented, with a doctest example
- [ ] Tests: unit / property tests for invariants; new functions are in the determinism golden suite
- [ ] Golden hashes changed only on purpose, with the reason in the PR (DECISIONS #17)
- [ ] No `unsafe` (`#![forbid(unsafe_code)]`, DECISIONS #6)
- [ ] A new dependency or exception is recorded in `DECISIONS.md`
- [ ] `CHANGELOG.md` is updated (for notable changes)
