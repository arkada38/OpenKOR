# Contributing to OpenKOR

Thank you for your interest in contributing to OpenKOR!

## Prerequisites

- Rust `stable` (MSRV **1.89**, Edition **2024**) with `rustfmt` and `clippy` (configured automatically via `rust-toolchain.toml`).
- Python 3.11+ (stdlib only) to run `tools/rust_audit.py`, `tools/gpu_harness.py`, and `tools/run_scenarios.py`.

## Required Checks Before Opening a PR

Run all workspace quality gates from the repository root:

```bash
cargo fmt --all -- --check
cargo fmt --manifest-path tools/steam-bridge/Cargo.toml -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --manifest-path tools/steam-bridge/Cargo.toml --all-targets -- -D warnings
cargo test --workspace
cargo test --manifest-path tools/steam-bridge/Cargo.toml
python3 tools/rust_audit.py
python3 tools/rust_audit.py --self-test
python3 tools/gpu_harness.py --self-test
cargo build --release -p openkor-app --bin openkor --bin openkor-headless
```

If you have a local copy of the retail game and modified simulation, save/load, rendering, or gameplay code, also run the headless scenario suite (and optionally point `OPENKOR_GAME_DIR` at your retail folder during `cargo test`):

```bash
OPENKOR_GAME_DIR=/path/to/game cargo test --workspace
python3 tools/run_scenarios.py --game-dir /path/to/game --save-roundtrip pr_check
```

## Core Guidelines

- **Zero `unsafe` code**: Every crate under `crates/` uses `#![forbid(unsafe_code)]`, except `crates/openkor-android` which uses `#![deny(unsafe_code)]` solely for `#[unsafe(no_mangle)] pub fn android_main`. Zero `unsafe` blocks/functions and zero `extern "C"`. Optional Steamworks FFI is isolated out-of-process in the standalone `tools/steam-bridge` crate.
- **Headless domain layering**: Domain crates (`openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-net`, `openkor-oracle`, `openkor-terrain`, `openkor-marine`, `openkor-road`, `openkor-script`, `openkor-scene`, `openkor-physics`, `openkor-ai`, `openkor-world`, `openkor-ui`) must not depend on GPU, audio, windowing, or Android crates. Enforced by `tools/rust_audit.py`.
- **Determinism**: Do not rely on `HashMap` or `HashSet` iteration order in simulation, AI, script, or serialization code; use `BTreeMap` / `BTreeSet` or sorted `Vec`.
- **CP1251 ↔ UTF-8 boundary**: Keep all internal Rust strings UTF-8; perform Windows-1251 conversion exclusively at `openkor-formats` I/O boundaries.
- **Case-insensitive `Vfs`**: Never hardcode direct `std::fs` paths for game assets or saves in domain crates; route I/O through `openkor_vfs::Vfs`.
- **No copyrighted assets**: Never commit retail game files, `.pl1` saves, `TRUCK.INI`, screenshots of proprietary artwork, or disassembly dumps.
- **Document intentional behavior changes**: Record deliberate departures from retail `v8.0` behavior in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) with a matching `DEV-XXX` code comment.
