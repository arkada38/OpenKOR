# Proposal: Phase 6.1 — HDR Bloom, Desktop GTAO, and FXAA Post-Processing

## Why

With Phases 0–5 complete (Reversed-Z HDR, Clustered Forward+, Sun/Moon CSM + Spotlight Atlas, Dynamic Cubemap IBL, and Hi-Z Desktop SSR), OpenKOR has physically grounded lighting and crisp wet-road reflections, yet three high-impact visual polish gaps remain:
1. High-intensity emissives (headlights, brake/marker lights, streetlamps, police beacons, storm lightning, and fire) clip cleanly via the `ResolveLinear` shoulder without natural optical glow.
2. Exterior geometry under truck chassis, wheel arches, bridges, and roadside curbs lacks grounded screen-space contact ambient occlusion (`GTAO`), leaving diffuse ambient shading slightly flat even when Desktop Prepass + Depth Resolve already produces `scene_depth_1x` and `normal_rough_1x`.
3. Users running `msaa = 1` (notably `Low` preset, Android/mobile GPUs, or performance-tuned desktops) have no lightweight post-process anti-aliasing fallback (`FXAA`) to smooth jagged 3D edges without blurring sharp 2D HUD/fonts.

## What Changes

- **Pure-Rust Architecture & 4-OS Portability**: All new GPU shaders (`bloom_downsample.wgsl`, `bloom_upsample.wgsl`, `gtao.wgsl`, `gtao_blur.wgsl`, `fxaa.wgsl`) and Rust plumbing remain 100% pure Rust (`#![forbid(unsafe_code)]`, zero storage textures, `<= 2` SSBOs/stage, Vulkan 1.1 mobile floor). **HDR Bloom** and **`FXAA`** run identically across **Windows, Linux, macOS, and Android** (zero Prepass dependency). **GTAO** is strictly Desktop-only (`!cfg!(target_os = "android")`), auto-disabled on Android/Mobile and `Classic`/`Low`/`Medium` presets so Android remains single-pass TBDR.
- **Energy-Conserving Multi-Mip HDR Bloom (`openkor-render`)**:
  - Lazily allocate a 5-mip `Rgba16Float` bloom pyramid (`1/2..1/32` HDR resolution, zero VRAM when disabled) and run Jimenez/Karis 13-tap box-tent downsample (soft-knee threshold `1.05`, knee `0.50`) + hardware-additive 9-tap tent upsample strictly before `ResolveHdrToLdr`.
  - Fold bloom cleanly into Pass 9 `ResolveHdrToLdr` (`scene_hdr + bloom * intensity` before `resolve_linear_shoulder` + sRGB OETF), suppressing bloom automatically on F11 render debug views and keeping `Classic` / `bloom = off` bit-identical.
  - Aggregate all bloom passes under `"Bloom"` in `PassProfiler`.
- **Desktop Prepass-Fed GTAO (`openkor-render`)**:
  - Generalize `desktop_prepass_active() = desktop_ssr_active() || desktop_ao_active()` so Desktop users can enable AO alongside SSR (sharing Pass 3 Prepass + Pass 3.5 Depth Resolve with zero extra geometry pass) OR independently when `reflections < High` (without allocating SSR Hi-Z/ping-pong targets).
  - Run half-res `gtao.wgsl` (horizon-based screen-space AO reading `scene_depth_1x` + `normal_rough_1x` via `textureLoad`) + depth-aware separable bilateral blur (`gtao_blur.wgsl`) into `R8Unorm` right after `end_prepass()` (and after `DepthResolve` when `msaa > 1`), profiled under `"GTAO"`.
  - Bind `@group(0) @binding(10) var t_ao: texture_2d<f32>` (reusing `s_env_linear`; `1×1` white dummy when inactive) and attenuate Pass 5 exterior `hemi_amb` + indirect cubemap IBL only (never direct sun/headlights, emissives, sky, mirrors, `EnvProbe`, or Pass 8 3D cabins).
  - Add transient F11 debug view `RenderDebugView::AmbientOcclusion` (`"AO"`).
- **3D-Only `FXAA` Fallback When `msaa == 1` (`openkor-render`)**:
  - When `fxaa_enabled && msaa_samples == 1 && render_debug_view == Off`, resolve tonemapped sRGB 3D output (with Rec.709 perceptual luma in `.a`) into a lazily allocated `fxaa_src_ldr` (`Rgba8Unorm`), then run `fxaa.wgsl` (FXAA 3.11) into `scene_ldr` inside `LdrPass` strictly **before** 2D HUD, menus, and sharp fonts draw (zero UI/text blur, zero overhead when `msaa >= 2` or `fxaa = off`), profiled under `"FXAA"`.
- **Settings, Presets, CLI, and UI (`openkor-ui`, `openkor-app`)**:
  - Persist `[GRAPHICS] bloom=<0|1>`, `ao=<0|1>`, `fxaa=<0|1>` in `openkor.ini` (never touching `TRUCK.INI`), with preset defaults (`Classic`: all off; `Low`/`Medium`: `bloom=on, ao=off, fxaa=on`; `High`/`Ultra`: `bloom=on, ao=on [Desktop], fxaa=on`), pre-Phase-6 INI upgrade from `preset`, tri-state CLI overrides (`--bloom`, `--ao`, `--fxaa`) with non-destructive CLI shadow tracking, atomic `UiAction::SetOpenKorGraphics`, and 3 toggle rows in the unified scrollable Graphics Settings screen.

### Out of Scope (Deferred to Phase 6.2 & Phase 7)

- Volumetric headlight/streetlamp shafts and height/horizon atmospheric fog upgrades (Phase 6.2).
- Full `120–240+ Hz` interpolation audit for Phase 3–5 dynamic render entities (local lights, shadow transforms, particles, probe state) (Phase 6.2).
- Anti-aliased map/minimap road lines, wider `Home`/`End` unified zoom, opt-in asphalt wheel-slip tire smoke, and windshield raindrop distortion polish (Phase 6.2).
- GPU instancing (`@group(2)`), sidecar PBR mod texture maps, and Android 60/90/120 Hz pacing profiles (Phase 7).

## Capabilities

### New Capabilities

*(None — extends existing `rust-render`, `rust-ui`, and `rust-app` capabilities cleanly.)*

### Modified Capabilities

- `rust-render`: Add energy-conserving multi-mip HDR Bloom, Desktop Prepass-fed half-res GTAO with bilateral blur and `@group(0) @binding(10)` Pass 5 ambient/IBL attenuation, `AmbientOcclusion` render debug view, and 3D-only `FXAA` fallback when `msaa == 1`.
- `rust-ui`: Persist `[GRAPHICS] bloom`, `ao`, and `fxaa` in `openkor.ini` with preset defaults, legacy INI upgrade, CLI shadow tracking, Graphics Settings rows, atomic `UiAction::SetOpenKorGraphics`, and F11 `AmbientOcclusion` (`"AO"`) debug view cycling.
- `rust-app`: Wire `--bloom`, `--ao`, `--fxaa` CLI flags, live `SetOpenKorGraphics` / `RenderDebugView::AmbientOcclusion` synchronization, and Desktop Prepass orchestration when `desktop_prepass_active()` (`SSR || AO`) while keeping `openkor-oracle` bit-exact.

## Impact

- **Crates modified**: `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app`. Zero changes to headless simulation/physics/format/AI/network crates; `openkor-android` inherits Bloom + FXAA automatically while keeping GTAO disabled.
- **Compatibility**: `TRUCK.INI`, `.pl1`, `.tr`, `.b3d`, `.res`, `.txr` remain untouched; `openkor.ini` upgrades seamlessly from pre-Phase-6 configs; `Classic` preset remains 100% free of Bloom, GTAO, and FXAA.
