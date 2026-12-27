# AGENTS.md — OpenKOR

Architectural invariants, coding rules, and verification gates for AI agents working on **OpenKOR** (pure-Rust engine reimplementation of *Hard Truck 2: King of the Road*, `v8.0 30.01.03`).

---

## 1. Workspace Architecture

- **100% Pure Rust** (Edition `2024`, `resolver = "3"`, Rust `stable` via `rust-toolchain.toml`, MSRV `1.89`), targeting **Windows (`x64`/`ARM64`)**, **Linux (`x64`/`ARM64`)**, **macOS (`ARM64`/`x64`)**, and **Android (`ARM64`)**.
- **18 crates under `crates/openkor-*`** (strict acyclic DAG; centralize all internal and third-party dependencies in root `[workspace.dependencies]`):
  - Headless domain crates: `openkor-math` → `openkor-vfs`, `openkor-formats`, `openkor-net`, `openkor-oracle` → `openkor-terrain`, `openkor-marine`, `openkor-road`, `openkor-script`, `openkor-scene` → `openkor-physics`, `openkor-ai`, `openkor-world`, `openkor-ui`.
  - Platform / GPU / Audio crates: `openkor-render` (`wgpu 31` + WGSL), `openkor-audio` (`cpal` + `symphonia`), `openkor-app` (`winit` + `gilrs`; binaries `openkor` and `openkor-headless`), `openkor-android` (thin `cdylib` `android_main` entry shell for `GameActivity`).
- **Standalone helper workspace**: `tools/steam-bridge` (`openkor-steam-bridge`) lives in its own Cargo workspace outside `crates/` so optional Steamworks dynamic loading / C flat-API FFI stays isolated out-of-process from the `#![forbid(unsafe_code)]` workspace.
- When bumping `rust-version` (MSRV) in `Cargo.toml`, update MSRV references in `README.md`, `README.ru.md`, `CONTRIBUTING.md`, `AGENTS.md`, `openspec/config.yaml`, and `tools/steam-bridge/Cargo.toml`.
- When bumping the release version, update all 18 `crates/openkor-*/Cargo.toml` + `Cargo.lock`, `tools/steam-bridge/Cargo.{toml,lock}`, `android/app/build.gradle.kts` (`versionCode` and `versionName`), and `tools/package_macos_app.py`.

---

## 2. Hard Invariants

1. **Zero `unsafe` code (`#![forbid(unsafe_code)]`)**:
   - Mandatory on 17 workspace crates.
   - Single narrowly audited exception: `crates/openkor-android` declares `#![deny(unsafe_code)]` (mirroring every root `[workspace.lints]` entry explicitly in its `Cargo.toml`) solely for `#[allow(unsafe_code)] #[unsafe(no_mangle)] pub fn android_main` in `src/lib.rs`. Zero `unsafe` blocks/fns, zero `extern "C"`. Enforced by `tools/rust_audit.py`.
2. **Headless Domain Layering**:
   - Headless domain crates MUST NOT depend on `openkor-render`, `openkor-audio`, `openkor-app`, `openkor-android`, `winit`, `wgpu`, `cpal`, `gilrs`, `android-activity`, or `android_logger`.
3. **Simulation Determinism**:
   - Never depend on `std::collections::HashMap` / `HashSet` iteration order in simulation, AI, script, or serialization code. Use `BTreeMap` / `BTreeSet` or sorted `Vec`.
4. **IEEE-754 + Retail Math Guards**:
   - Use standard IEEE-754 `f32`/`f64`, preserving `openkor_math::safe_sqrt` (`x < 0` → `0.0`, preserving `-0.0` and `NaN`) and `openkor_math::safe_acos` (`(-1.01, -1.0)` → `WORLD_MATHERR_PI`, `(1.0, 1.01)` → `0.0`) so dot-product overshoots do not inject `NaN` into vehicle/camera math.
5. **CP1251 ↔ UTF-8 Boundary**:
   - Retail game files (`.b3d`, `.res`, `.pl1`, `.tr`, `TRUCK.INI`, scripts, UI strings) use Windows-1251. Inside Rust crates, all strings MUST be UTF-8; CP1251 conversion lives exclusively in `openkor-formats` at I/O boundaries.
6. **Case-Insensitive `Vfs` & Android Lifecycle**:
   - Never hardcode direct `std::fs` paths in game logic; route asset and save I/O through `openkor_vfs::Vfs` so Linux `ext4` and Android scoped storage work seamlessly.
   - Keep simulation step-driven (no blocking modal loops) so Android `Suspended`/`Resumed` and GPU surface recreation work cleanly. Forward `winit`'s `OwnedDisplayHandle` (never a cloned `Arc<Window>`) into `wgpu::InstanceDescriptor::new_with_display_handle`.
7. **Android-Safe Logging & Error Handling**:
   - Library crates forbid `println!`/`eprintln!` (`clippy::print_stdout = "deny"`, `clippy::print_stderr = "deny"`); use `log`.
   - Trust boundaries (corrupt files, malformed `.pl1`/`.b3d`/`.ini`, user input) MUST validate and return typed `Result<T, E>` errors. Never silently mask internal engine invariant bugs with `.unwrap_or_default()`.
8. **Domain Quirks, Config Separation & Graphics Direction**:
   - Helicopters (`CopterManager` in `openkor-world`) are strictly police vehicles; the `911` service is road recovery/tow and does not involve a helicopter.
   - Preserve binary compatibility of retail formats (`.pl1`, `.tr`, CFBF, `.b3d`, `.res`, `.txr`, `TRUCK.INI`). Never write OpenKOR-only keys to `TRUCK.INI`, and do not add `serde`/`toml` for config parsing (use `openkor-formats::ini` over `Vfs`). OpenKOR user preferences live in `openkor.ini` (`[GRAPHICS]`, `[DISPLAY]`, `[CAMERA]`, `[HUD]`, `[PHYSICS]`, `[STEAM]`, `[TOUCH]`), local achievement state lives in `achievements.ini`, `dev_menu.ini` is reserved strictly for `F11` debug tools (`[DEBUG]`) and teleport bookmarks (`[BOOKMARKS]`), and the optional CFBF `OKOR_VEH` stream is written to `.pl1` only when a save references mod vehicles.
   - Rendering modernization follows [`docs/ROADMAP.md`](docs/ROADMAP.md) (Vulkan / Metal / DX12 only, no `gles`; Phases 0–7 build a single unified Clustered Forward+ `FramePipeline` with `Classic` as a feature-flag preset, preserving the grounded, non-glossy 2001 atmosphere with satin/matte default truck paint and no mirror clearcoat by default). Respect Vulkan 1.1 mobile limits (`<= 2` SSBOs per shader stage — fragment `@group(0)` already binds `lights` and `cluster_data` — and compute workgroups `<= 128` invocations), and keep all render views (main, mirrors, shadows, probes) strictly read-only over `&SceneGraph` + `SceneOverrides` / `PreparedRenderFrame` without mutating simulation or physics collider state.
   - In GPU/offscreen tests, never assume `2×` MSAA is supported (Linux CI uses Mesa `lavapipe`, which exposes `1×`/`4×` without `MULTISAMPLE_X2`) — check the effective count returned by `set_msaa_samples(4)` / `resolve_msaa_samples(...)` and handle `1×`-only fallback cleanly. In `tools/steam-bridge`, keep platform-gated helpers warning-free under `-D warnings` on both Unix and Windows (`x64`/`i686`).
   - Check [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) before changing an intentional departure from retail `v8.0`, and record any new deliberate departure there with an ID (`DEV-XXX`) and matching `// Deviation DEV-XXX:` comment.
   - Never commit retail game files, `.pl1` fixtures, `TRUCK.INI`, or copyrighted assets.

---

## 3. Verification Gates

Run all workspace gates on every change:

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

When a local retail game directory is available and simulation, save/load, or rendering changed:

```bash
OPENKOR_GAME_DIR=/path/to/game cargo test --workspace
python3 tools/run_scenarios.py --game-dir /path/to/game --save-roundtrip local_check
```

For offscreen GPU regression / undrawn-pixel checks, use `openkor --benchmark <cutscene_id|list>` and `tools/gpu_harness.py` (`run`, `compare`, `magenta`). For manual GUI verification, follow [`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md).

---

## 4. OpenSpec Workflow

- Active subsystem specs live in `openspec/specs/` and project rules in `openspec/config.yaml`.
- Available OpenSpec skills in `.agents/skills/` cover proposing, updating, applying, syncing, and archiving changes.
- Keep specs focused on observable behavior and testable scenarios; separate refactors from intentional gameplay behavior changes.
