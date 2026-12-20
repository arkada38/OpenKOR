# Proposal

## Why

Phase 4 completed dynamic sun/moon and headlight/spotlight shadows and specialized the single-pass TBDR pipeline for 90–108 FPS on Apple Silicon and mobile-safe Vulkan 1.1 limits, but OpenKOR's surfaces still render purely diffuse with retail static sky-reflection planes: wet night highways lack specular light streaks, rain creates no puddles or ripples on asphalt, and rivers/lakes/glass cannot reflect live surrounding sky, terrain, or buildings. Implementing **Phase 5 Milestone 5.1** now introduces dynamic cubemap reflections, weather-driven wet roads and puddles, and analytic GGX night-light specular highlights entirely inside the existing single unbroken MSAA Forward+ pass — giving both Desktop (macOS/Windows/Linux) and Android Vulkan GPUs a dramatic atmospheric upgrade with zero prepass and zero MSAA pass split.

## What Changes

- **Dynamic Environment Cubemap Probe (`EnvProbe`) in `openkor-render`**:
  - Add `ReflectionQuality` (`Off`, `Low`, `Medium`, `High`, `Ultra`) managing a single `Rgba16Float` environment cubemap (`64×64` on `Low`/`Medium`, `128×128` on `High`/`Ultra`, `1×1` fallback when `Off`) with render-pass mipmap generation (zero storage textures, preserving Vulkan 1.1 `max_storage_textures = 0` compliance) bound at `@group(0) @binding(8)` (`t_env_cubemap`) and `@binding(9)` (`s_env_linear`) — zero extra storage buffers (`<= 2` SSBOs/stage preserved).
  - Add pure-Rust `EnvProbeCache` driving 6-face Z-up cube matrices, amortized `1` face/frame updates during normal driving, synchronous 6-face rebuilds on world load/teleport/weather jump/quality switch, and an aggregated `"EnvProbe"` row in `PassProfiler`.
- **Weather-Driven Surface Wetness, Procedural Puddles, Raindrop Ripples & Analytic GGX Specular**:
  - Add presentation-only continuous wetness & drying inertia in `LiveWorldRenderer` (zero `.pl1` save or `openkor-oracle` perturbation), passed via existing `FrameUniforms::frame_meta` + padding fields without growing uniform buffer size.
  - Ensure `SemanticMaterial` marks retail asphalt roads (`SurfaceClass::Asphalt`) with `SurfaceFlags::WET_SURFACE` while preserving authentic matte/satin default vehicle paint (`roughness = 0.55`, `clearcoat = 0.0`, no mirror lacquer unless opted in via `materials.ini`).
  - Extend `scene_3d.wgsl` with compile-time `override REFLECTIONS_ON: bool` specialization (keeping `Classic`, `Off`, sky, unlit FX, and cab pipelines free of reflection ALU/register cost): world-space procedural puddles on wet upward-facing asphalt (albedo darkening, roughness drop, animated raindrop ripples during active rain), Fresnel-weighted mip-sampled cubemap reflections on wet asphalt/puddles, `IS_WATER`, `Glass`, `Chrome`, and soft satin sky bounce on `CarPaint`, plus energy-conserving GGX specular highlights from directional and clustered local lights (streetlamps, headlights, taillights, police beacons).
- **User Settings (`openkor.ini`), Graphics UI, CLI `--reflections`, and F11 Debug Views**:
  - Persist `[GRAPHICS] reflections=<off|low|medium|high|ultra>` in `openkor.ini` (never `TRUCK.INI`), map presets (`Classic -> Off`, `Low -> Low`, `Medium -> Medium`, `High -> High`, `Ultra -> Ultra`), support `--reflections <level>` non-destructive CLI override, extend `UiAction::SetOpenKorGraphics`, and add `"Отражения"` to the unified Main Menu and ESC/MP ESC Graphics Settings screens.
  - Extend transient `RenderDebugView` with `PuddleMask` (`"Лужи"`) and `Roughness` (`"Шерохов."`) in `F11` Tab 5 (`Отладка`).

### Architecture & 4-OS Portability
All new code is 100% pure Rust (`#![forbid(unsafe_code)]`) respecting OpenKOR's strict crate DAG (`openkor-ui` remains GPU-free, `openkor-world`/`openkor-scene` remain headless). Cubemap targets use standard `Rgba16Float` render attachments and render-pass mip downsampling (zero storage textures, `<= 2` SSBOs/stage, zero MSAA split), running identically across Windows (DX12/Vulkan), Linux (Vulkan), macOS (Metal), and Android `arm64-v8a` (Vulkan 1.1).

### Out of Scope (Deferred to Milestone 5.2 and Phase 6)
- Optional Desktop Depth + Compact Normal/Roughness Prepass and single-pass MSAA `Depth32Float` Depth Resolve.
- Screen-Space Reflections (SSR) raymarching, `ssr_tex` additive composite, temporal SSR denoising, and `Normals` / `SSRConfidence` debug views.
- HDR Bloom, GTAO/SSAO, volumetric light shafts, FXAA, and Phase 7 PBR sidecar texture maps (`*_normal.png`, `*_roughness.png`).

## Capabilities

### New Capabilities
*(None — extends existing `rust-render`, `rust-ui`, and `rust-app` specifications cleanly.)*

### Modified Capabilities
- `rust-render`: Add `ReflectionQuality`, dynamic `Rgba16Float` `EnvProbe` cubemap + render-pass mip chain at `@group(0) @binding(8..9)`, `EnvProbeCache` amortized/synchronous face scheduling, `REFLECTIONS_ON` WGSL specialization, procedural wet-road puddles/ripples, GGX analytic light specular, cubemap IBL across wet asphalt/water/glass/satin vehicles, `Asphalt` `WET_SURFACE` classification, and `PuddleMask`/`Roughness` debug views.
- `rust-ui`: Add `[GRAPHICS] reflections` persistence in `openkor.ini` with preset mapping, legacy INI upgrade, CLI override isolation, atomic `UiAction::SetOpenKorGraphics`, `"Отражения"` row in unified Graphics Settings, and transient `PuddleMask` / `Roughness` debug view options in `F11` Tab 5.
- `rust-app`: Orchestrate read-only `"EnvProbe"` cubemap passes before `engine.clear()`, presentation-only continuous wetness/drying state, `--reflections` CLI flag, live `ReflectionQuality` and `PuddleMask`/`Roughness` synchronization, and bit-exact `openkor-oracle` invariance.

## Impact

- **Crates affected**: `crates/openkor-render` (new `env_probe.rs`, `engine/`, `shaders/`, `semantic_material.rs`, `math.rs`, `types.rs`, `tests/gpu_offscreen.rs`), `crates/openkor-ui` (`openkor_settings.rs`, `menus/graphics_panel.rs`, `menus/tests.rs`, `dev_menu.rs`, `input.rs`, `lib.rs`), `crates/openkor-app` (`live_game/renderer/`, `live_game/session/`, `bin/openkor.rs`, `live_game/tests.rs`), and `docs/DEVIATIONS.md` (new `DEV-037` entry for dynamic cubemap reflections, procedural puddles, and GGX wet-road specular).
- **Zero impact on**: `openkor-world`, `openkor-physics`, `openkor-ai`, `openkor-oracle`, `openkor-net`, `openkor-formats`, `.pl1` save files, `.tr` replays, or `TRUCK.INI`.
