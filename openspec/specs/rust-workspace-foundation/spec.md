# rust-workspace-foundation Specification

## Purpose

Establishes the Edition 2024 Cargo workspace structure, strict safe-Rust domain boundaries, FFI ABI/ownership/panic contract, headless layering and determinism rules, initial pure-Rust `World_MathErr` math bridge, automated migration audit gate, and updated project guidelines for migrating `OpenKOR` to idiomatic pure Rust across Windows, Linux, macOS, and Android.

## Requirements

### Requirement: Cargo workspace layout, Edition 2024 toolchain, and strict crate safety boundary
The repository SHALL define a root Edition 2024 Cargo workspace (`rust-version = "1.88"`, paired with `rust-toolchain.toml` tracking `channel = "stable"` with `rustfmt` and `clippy`) under `crates/` where every crate enforces `#![forbid(unsafe_code)]`, avoids legacy decompiled C++ identifiers (`FUN_*`, `Ht2_Global_*`), and inherits workspace lints denying stdout/stderr printing in library crates.

#### Scenario: Domain crate compiles under Edition 2024 with unsafe and stdout printing forbidden
- **WHEN** `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` run on a 64-bit host
- **THEN** all 16 crates under `crates/` (including `crates/openkor-math`) declare `rust-version.workspace = true` (`"1.88"`), compile under Edition 2024, and pass all tests with `#![forbid(unsafe_code)]`, `clippy::print_stdout = "deny"`, `clippy::print_stderr = "deny"`, and zero Clippy warnings

#### Scenario: Toolchain configuration pins exact compiler and components across hosts
- **WHEN** Cargo runs on macOS, Linux, or Windows via `rustup`
- **THEN** `rust-toolchain.toml` selects `channel = "stable"` (`>= 1.88`) with `rustfmt` and `clippy` installed so Edition 2024 `let`-chains, `wgpu 31` (`MSRV 1.87`), and Clippy lints stay consistent across hosts

### Requirement: FFI boundary ownership, panic safety, and ABI contract
All `extern "C"` exports and `unsafe` FFI glue SHALL live exclusively in `crates/legacy-ffi` (`staticlib`), enforcing `unsafe_op_in_unsafe_fn = "deny"` and `clippy::undocumented_unsafe_blocks = "deny"`, non-unwinding `extern "C"` calls, POD/slice/opaque-handle ABI types only, and symmetric allocator ownership (Rust-allocated memory is freed only by `legacy-ffi`).

#### Scenario: FFI crate exports documented C-ABI static library only
- **WHEN** `crates/legacy-ffi` is checked with `cargo clippy --workspace --all-targets -- -D warnings`
- **THEN** it produces a `staticlib` with declarations in `crates/legacy-ffi/include/openkor_ffi.h`, every `unsafe` block carries a `// SAFETY:` comment, no Rust unwinds can cross `extern "C"`, and no other crate defines `extern "C"` bridge exports

#### Scenario: FFI boundary contract forbids cross-allocator free and Rust-internal ABI types
- **WHEN** reviewing the `crates/legacy-ffi` contract and project guidelines
- **THEN** FFI signatures expose only `#[repr(C)]` POD types, primitives, `(ptr, len)` slices, or opaque handles with paired Rust deallocators and status-code error reporting

### Requirement: Pure-Rust domain-clamped math helpers replacing x87 FPU emulation
`crates/openkor-math` SHALL provide pure-Rust IEEE-754 `f64` `safe_sqrt` and `safe_acos` functions preserving retail `World_MathErr` domain clamping without x87 FPU emulation, and `src/common/x87.cpp` SHALL delegate `x87_sqrt` and `x87_acos` to `crates/openkor-math` through `crates/legacy-ffi`.

#### Scenario: Negative square root clamps to zero while preserving `-0.0` and `NaN`
- **WHEN** `safe_sqrt` is called via Rust unit tests or through `x87_sqrt` in C++ with `-1e-7`, `-1.0`, `-inf`, `0.0`, `-0.0`, and `qNaN`
- **THEN** negative finite inputs and `-inf` return `+0.0`, `+0.0` returns `+0.0`, `-0.0` preserves sign bit `0x8000000000000000`, and `qNaN` returns `NaN`

#### Scenario: Slightly out-of-range arccosine clamps to `World_MathErr` constants
- **WHEN** `safe_acos` is called via Rust unit tests or through `x87_acos` in C++ with values in `(-1.01, -1.0)`, `(1.0, 1.01)`, `[-1.0, 1.0]`, and outside `(-1.01, 1.01)`
- **THEN** values in `(-1.01, -1.0)` return `f64::from_bits(0x400921fb4d12d84a)`, values in `(1.0, 1.01)` return `0.0`, in-range values return standard IEEE-754 `acos`, and values at or beyond `±1.01` or `NaN` return `NaN`

### Requirement: Automated Rust migration audit gate and headless layering enforcement
`tools/rust_audit.py` SHALL fail non-zero on missing `#![forbid(unsafe_code)]`, `unsafe` blocks/fns, `extern "C"`, legacy identifier leaks, or GPU/audio/UI/Android deps in headless crates. Sole exception: `crates/openkor-android` MAY declare `#![deny(unsafe_code)]` (all 5 workspace lints explicit in `Cargo.toml`) and one `#[allow(unsafe_code)] #[unsafe(no_mangle)] pub fn android_main` in `src/lib.rs`, with zero `unsafe` blocks/fns or `extern "C"`.

#### Scenario: Audit gate passes on compliant headless workspace
- **WHEN** `uv run python tools/rust_audit.py` executes against a compliant `crates/` workspace
- **THEN** it exits with code `0` and prints crate safety checks, dependency-layering checks, and pure-Rust LOC

#### Scenario: Audit gate fails on unsafe crate, legacy leak, or layering violation
- **WHEN** a domain crate lacks `#![forbid(unsafe_code)]`, references or `Ht2_Global_`, or lists `wgpu`/`winit`/`legacy-ffi` in its `Cargo.toml`
- **THEN** `uv run python tools/rust_audit.py` exits non-zero and prints the offending file and violation

#### Scenario: Audit gate passes on compliant workspace including openkor-android entry point
- **WHEN** `uv run python tools/rust_audit.py` executes against a compliant `crates/` workspace containing `crates/openkor-android` with explicit 5-lint manifest and `src/lib.rs` exporting only Rust-ABI `android_main`
- **THEN** it exits with code `0` and reports `0` violations across all workspace crates

#### Scenario: Audit gate fails on unsafe blocks, extern "C", missing manifest lints in openkor-android, or Android deps in headless crates
- **WHEN** `crates/openkor-android` contains an `unsafe {}` block, an `unsafe fn`, any `extern "C"`, an `unsafe` token in a secondary `.rs` file, or omits any of the 5 required manifest lints, or a headless crate depends on `openkor-android`/`android-activity`/`android_logger`
- **THEN** `uv run python tools/rust_audit.py` exits non-zero and prints the offending file and violation

### Requirement: Codified pure-Rust cross-platform architecture guidelines
Project instructions (`AGENTS.md`, `openspec/config.yaml`, `README.md`, `docs/WORKFLOW.md`, and `docs/SMOKE_TEST.md`) SHALL codify the Stage 0–5 pure-Rust roadmap (`winit` + `wgpu` + `cpal` + `symphonia` + `gilrs`) for Windows, Linux, macOS, and Android, event-driven lifecycle and VFS rules retention through Stage 4, and 64-bit Cargo + Oracle verification gates.

#### Scenario: OpenSpec configuration provides active Rust migration context
- **WHEN** OpenSpec tooling loads `openspec/config.yaml`
- **THEN** the `context` block specifies the 4 target OSes, pure-Rust crate DAG and headless layering rules, `#![forbid(unsafe_code)]` and FFI ABI contract, `wgpu`/VFS/step-driven lifecycle constraints, and 64-bit Rust+Oracle verification gates

#### Scenario: Developer and agent docs match active 64-bit Rust hybrid workflow
- **WHEN** reviewing `AGENTS.md`, `README.md`, `docs/WORKFLOW.md`, and `docs/SMOKE_TEST.md`
- **THEN** all documents reflect 64-bit-only active builds (original v8.0 baseline freezing `x86`), Edition 2024 Cargo + CMake commands, pure-Rust Stage 0–5 roadmap, FFI/logging rules, and cross-platform smoke checks without contradictory legacy `x86`-primary or `HT2_ENABLE_SDL3=OFF` instructions

### Requirement: Simulation determinism and UTF-8/CP1251 text boundary
Project guidelines and OpenSpec context SHALL mandate deterministic collections (`BTreeMap`/`BTreeSet` or sorted `Vec`) instead of relying on randomized `HashMap`/`HashSet` iteration order in simulation, AI, script, and serialization crates, and SHALL mandate UTF-8 strings internally with CP1251 conversion isolated to `openkor-formats` IO boundaries.

#### Scenario: Determinism and encoding constraints are enforced in project rules
- **WHEN** inspecting `AGENTS.md` and `openspec/config.yaml`
- **THEN** both explicitly forbid depending on `HashMap`/`HashSet` iteration order in simulation/AI/save code and require internal UTF-8 with CP1251 conversion restricted to `openkor-formats` parsers and writers
