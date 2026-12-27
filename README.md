# OpenKOR

*English | [Русский](README.ru.md)*

**OpenKOR** is an open-source, **100% pure-Rust** (`#![forbid(unsafe_code)]`, Edition 2024) engine reimplementation of **Hard Truck 2: King of the Road** (*«Дальнобойщики 2»*, `v8.0 30.01.03`).

It replaces the original 32-bit Windows Direct3D 7 / DirectSound / DirectInput / DirectPlay engine with a portable 64-bit Rust stack (`wgpu`, `winit`, `cpal`, `symphonia`, `gilrs`, and pure-Rust ENet-compatible UDP networking) while maintaining binary compatibility with original retail assets, `.pl1` saves, and `.tr` replays.

> **Disclaimer — No Game Assets Included**
>
> OpenKOR contains **no** copyrighted assets, binaries, textures, models, audio, videos, configuration files (`TRUCK.INI`), or save files (`DRIVER.pl1`) from *Hard Truck 2: King of the Road*. You must supply your own legally obtained copy of the original game and point OpenKOR to it via `--game-dir` (or import it through the Android setup screen).
>
> *Hard Truck 2: King of the Road* and *Дальнобойщики 2* are trademarks of their respective owners. OpenKOR is an independent, non-commercial community project and is not affiliated with or endorsed by SoftLab-NSK, 1C, or JoWooD.

---

## Key Features

- **100% Pure Rust**: 18 modular crates under `crates/openkor-*`; 17 strictly `#![forbid(unsafe_code)]` plus a thin `openkor-android` `cdylib` entry shell under `#![deny(unsafe_code)]` (zero `unsafe` blocks/functions, zero `extern "C"`).
- **Modern Graphics (`wgpu` + WGSL)**: Metal, Vulkan, and DirectX 12 backends (no legacy GLES); unified **Clustered Forward+ HDR** pipeline with a built-in **Classic** preset, Reversed-Z depth, sun/moon CSM + headlight/spotlight shadow atlas, dynamic `EnvProbe` cubemap reflections, rain puddles & Desktop Half/Full-Res SSR, HDR Bloom, Desktop GTAO, MSAA (`1×`/`2×`/`4×`) & 3D-only FXAA, HiDPI `Auto` render scale, GPU instancing, fused swapchain present blit, atmospheric fog, widescreen Hor+ camera/HUD, and fixed-timestep 60 Hz simulation with full `120–240+ Hz` interpolation.
- **Modding, PBR Overlays & 3D/CubeMap Assets**: Layered `--mod-dir` VFS overlays with stacked `materials.ini` rules, optional sidecar PBR PNG maps (`*_normal.png`, `*_roughness.png`, `*_metallic.png`, `*_emissive.png`), remastered retail CubeMap cabins (`COMMON/cabs/`), modular glTF 2.0 `.glb` 3D cabins and vehicles (`vehicles/<id>/`) with shell-locked side mirrors, and `Ctrl+F5` hot reload.
- **Controls, Camera & Photo Mode**: Multi-turn steering wheel animation, mouse/trackpad/touch camera look, `F7` Photo Mode, and an `F11` Dev Menu with a multi-track TBDR CPU/GPU profiler, Chrome/Perfetto trace export, multi-view render debug inspector, and offscreen benchmark/regression harness.
- **Achievements & Optional Steam Sync**: 31 pure-Rust local achievements with localized RU/EN HUD toast notifications (`achievements.ini`), plus an optional out-of-process `openkor-steam-bridge` helper bundled in desktop releases for Steamworks synchronization (configured under `[STEAM]` in `openkor.ini`).
- **Audio & Video**: Pure-Rust audio playback (`cpal` + `symphonia`) and pure-Rust `.avi`/`.bne` movie decoders (Cinepak / Indeo 5).
- **Retail Compatibility**: Case-insensitive virtual filesystem (`openkor-vfs`) supporting Linux `ext4` and Android scoped storage, CP1251 ↔ UTF-8 boundary codecs, and binary-compatible `.b3d`, `.res`, `.txr`, `.msk`, `.pl1`, `.tr`, and `TRUCK.INI` handling (OpenKOR settings live separately in `openkor.ini`).
- **Multiplayer**: Pure-Rust ENet 1.3.18 wire-compatible UDP transport and LAN discovery (`openkor-net`), replacing legacy DirectPlay 4A.
- **Intentional Enhancements**: Documented in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) (modern graphics pipeline, widescreen UI, anti-aliased map, unlocked FPS interpolation, ABS/gearbox/traffic/collision fixes, achievements & Steam bridge, PNG screenshots, ENet multiplayer).

---

## Platform Status

| Platform | Architecture | Graphics / Audio / Input | Status |
|---|---|---|---|
| **macOS** | `ARM64` / `x64` | `wgpu` (Metal) / `cpal` / `winit` + `gilrs` | Working (prebuilt `.app` bundles; primary dev platform on Apple Silicon) |
| **Windows** | `x64` / `ARM64` | `wgpu` (DX12 / Vulkan) / `cpal` / `winit` + `gilrs` | Supported (prebuilt `.zip` releases & builds from source) |
| **Linux** | `x64` / `ARM64` | `wgpu` (Vulkan) / `cpal` / `winit` + `gilrs` | Supported (prebuilt `.tar.gz` releases; case-insensitive VFS for `ext4`) |
| **Android** | `ARM64` (`arm64-v8a`) | `GameActivity` + `wgpu` (Vulkan) / `cpal` (AAudio) | Working (prebuilt APK; SAF `.zip`/folder importer in `android/`) |

---

## Requirements

- **Rust**: `stable` toolchain (MSRV **1.89**, Edition **2024** — pinned via `rust-toolchain.toml`) with `rustfmt` and `clippy`.
- **Python 3.11+**: optional, for `tools/rust_audit.py`, `tools/run_scenarios.py`, and `tools/gpu_harness.py` (standard library only, no third-party packages required).
- **Android (optional)**: Android SDK / NDK, JDK 21, and [`cargo-ndk`](https://github.com/bbqsrc/cargo-ndk).
- **Retail game data**: a directory containing `TRUCK.INI`, `COMMON/`, `ENV/`, etc. from *Hard Truck 2: King of the Road* (`v8.0`).

---

## Building & Running

### Desktop (macOS / Linux / Windows)

```bash
# Build interactive and headless release binaries
cargo build --release -p openkor-app --bin openkor --bin openkor-headless

# Launch the game pointing at your retail game directory
cargo run --release -p openkor-app --bin openkor -- --game-dir /path/to/king_of_the_road
```

Useful runtime flags (graphics presets and options can also be configured in-game via **Options → Graphics** and persisted in `openkor.ini`):
- `--game-dir <path>` — path to the retail game directory (auto-detected from `$OPENKOR_GAME_DIR`, `.`, the executable/`OpenKOR.app` directory, or `../game`)
- `--mod-dir <path>` — mount one or more read-only mod overlay directories (repeatable; later entries take priority, merging `materials.ini` and optional sidecar PBR PNG maps)
- `--msaa <1|2|4>`, `--render-scale <0.50..1.50>`, `--no-lod` / `--lod` — anti-aliasing, internal 3D render scale, and LOD overrides
- `--shadows <off|low|medium|high|ultra>`, `--reflections <off|low|medium|high|ultra>` — dynamic shadow (CSM + headlight/spot atlas) and reflection (EnvProbe + wet roads/SSR) quality
- `--bloom <on|off>`, `--ao <on|off>`, `--fxaa <on|off>` — HDR Bloom, Desktop GTAO, and 1× 3D FXAA overrides
- `--vsync` / `--no-vsync`, `--max-fps <N>`, `--no-interp`, `--lockstep` — frame pacing and interpolation controls
- `--fullscreen` / `--windowed`, `--width <W> --height <H>` — window configuration
- `--collision-patches <on|off>` — toggle surgical collision fixes (`DEV-052`)
- `--no-movies`, `--no-music`, `--silent-audio` — media toggles
- `--benchmark <id|list>`, `--debug-view <views>`, `--magenta` — offscreen showcase cutscene benchmark, tiled render debug views (`1..=4` simultaneous modes), and magenta undrawn-pixel diagnostics

Desktop release archives also bundle the optional `openkor-steam-bridge` helper binary alongside `openkor` (inside `OpenKOR.app/Contents/MacOS/` on macOS) for Steamworks achievement syncing; OpenKOR runs completely standalone without Steam if disabled or absent.

### macOS (`.app` Bundle)

```bash
# Build and package target/macos/OpenKOR.app with Retina icon and ad-hoc signature
python3 tools/package_macos_app.py
```

Place `OpenKOR.app` directly inside your retail game folder (next to `TRUCK.INI` and `COMMON/`) and launch it via Finder, or launch with `open target/macos/OpenKOR.app --args --game-dir /path/to/king_of_the_road`. If macOS Gatekeeper quarantines an unsigned release archive downloaded from a browser, clear quarantine once via `xattr -cr OpenKOR.app` (or allow it under *System Settings → Privacy & Security*).

### Android (`arm64-v8a`)

```bash
rustup target add aarch64-linux-android
cd android && ./gradlew :app:assembleDebug
```

On first launch, `SetupActivity` lets you select a `.zip` archive or folder with the original game files and imports them once into app-private storage. Release APK signing is configured via Gradle properties (`openkor.keystoreFile`, `openkor.keystorePassword`, `openkor.keyAlias`, `openkor.keyPassword`) or the corresponding `OPENKOR_KEYSTORE_*` / `OPENKOR_KEY_*` environment variables.

### Verification & Headless Scenarios

```bash
# Workspace formatting, lints, unit tests, and safety/layering audit
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python3 tools/rust_audit.py
python3 tools/gpu_harness.py --self-test

# Optional: run declarative gameplay scenarios against your local game directory
python3 tools/run_scenarios.py --game-dir /path/to/king_of_the_road
```

---

## Documentation

- [`docs/ROADMAP.md`](docs/ROADMAP.md) — graphics and rendering modernization roadmap (Clustered Forward+, dynamic shadows, lighting, reflections, and modding)
- [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) — intentional improvements and bugfixes relative to retail `v8.0`
- [`docs/CABIN_3D_AUTHORING.md`](docs/CABIN_3D_AUTHORING.md) — authoring guide for 3D `.glb` and remastered CubeMap cabins
- [`docs/VEHICLE_3D_AUTHORING.md`](docs/VEHICLE_3D_AUTHORING.md) — authoring guide for modular `.glb` vehicles and `vehicle.ini` manifests
- [`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md) — manual and cross-platform verification checklist
- [`docs/mechanics/`](docs/mechanics/) — detailed subsystem reference notes (physics, AI/economy, sky/weather, VFX, audio, dynamic objects, UI/render, multiplayer)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — contributor workflow and code quality requirements

---

## Credits & Acknowledgments

- Thanks to the author of **`ht2-rev`**, whose clean-room pure-Rust reconstruction forms the foundation of OpenKOR.
- Thanks to the **King of the Road: Enhanced** (`king_enhanced`) project and community for sharing subsystem knowledge, documenting original engine quirks, and defining the ENet multiplayer wire protocol that OpenKOR interoperates with.
- Thanks to the original developers at SoftLab-NSK for creating *Hard Truck 2: King of the Road*.

## License

OpenKOR is licensed under the [MIT License](LICENSE).
