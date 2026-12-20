# Proposal: Phase 6.2 — Atmospheric Fog & Soft Beams, High-Refresh Interpolation, Map AA, Unified Zoom & FX Polish

## Why

Phase 6.1 delivered HDR Bloom, Desktop GTAO, and 3D-only FXAA, completing the core post-processing stack. To finish Phase 6 of [`docs/ROADMAP.md`](../../../docs/ROADMAP.md) before moving into Phase 7 bandwidth optimization and GPU instancing, five cohesive visual and feel gaps remain:
1. Distance fog in `scene_3d.wgsl` is still evaluated per-vertex as a pure camera-Z ramp with no altitude/horizon attenuation across weather zones `W1..W8`, and streetlamps lack soft rain/fog volumetric light glow cones.
2. While camera, vehicles, cab gauges, wipers, and scene nodes already interpolate at `120–240+ Hz`, presentation particles (`VehicleParticle` exhaust/spray/smoke/dust/fire, `SprayDropFx`, `DebrisChunkFx`) and `build_live_weather_params`'s `main_view_time` still step at the 60 Hz simulation cadence, causing subtle 60 Hz judder on high-refresh displays.
3. Full-map and minimap road lines are rasterized as sharp, aliased 1-quad strips (`UiDrawCmd::Line` with `alpha_blend = false` for opaque road colors) with hardcoded thickness and icon scale.
4. Retail `Home`/`End` FOV zoom (`xpyramid`, `1.2..=2.0`) only applies to cabin view and cannot span wider bounds or keep consistent FOV across cabin and exterior chase views.
5. Dry-asphalt burnouts/skids lack opt-in rubber tire smoke (beyond hard braking), and cabin windshield raindrops render as flat monochrome `2×2` alpha squares whose Stage 0 RGB is discarded by retail Stage 1 `SelectArg1` (`glass_env.txr`).

## What Changes

- **Pure-Rust 4-OS Architecture Fit**: All changes stay 100% pure Rust (`#![forbid(unsafe_code)]`, zero `unsafe`, zero new third-party dependencies, zero new fragment SSBOs — preserving `<= 2` SSBOs/stage and `0` storage textures on Vulkan 1.1 / Metal / DX12 across Windows, Linux, macOS, and Android) and strictly presentation-only so `openkor-oracle` simulation stays bit-exact.
- **Per-Pixel Atmospheric Height/Horizon Fog & Soft Streetlamp Volumetric Cones (`openkor-render`, `openkor-app`)**:
  - Gate per-pixel atmospheric fog via a new `POST_FLAG_ATMOS_FOG` bit (`1 << 2`) in `FrameUniforms.frame_flags.w` (zero `FrameUniforms` size growth; disabled under `Classic` so retail vertex fog remains bit-identical).
  - Compute smooth per-pixel distance + altitude-attenuated fog in `scene_3d.wgsl` (converging cleanly to full fog before `fog_end` so mountain terrain never hard-clips against the sky, with a mid-distance horizon scatter bell converging back to exact `fog_color` at the horizon, explicit `IS_SKY` / `is_rhw` exclusion, and `EnvProbe` + `ssr.wgsl` parity).
  - Add bounded, additive (`SrcAlpha / One`) distance- and angle-softened volumetric mist cones for the nearest active outdoor downward streetlamps (`<= 16` within `85 m`) during rain/fog nights (`is_night && !under_roof && (stillness > 0.25 || raining || rain_intensity > 0.15)`), plus near-camera attenuation on vehicle headlight cones, gated off in `Classic`.
- **Full `120–240+ Hz` High-Refresh Interpolation Audit (`openkor-app`)**:
  - Feed interpolated `render_frame_time` into `build_live_weather_params` so weather strobe timing stays aligned with interpolated frame time.
  - Record previous-tick render state on `VehicleParticle` (`prev_pos`, `prev_age`, `prev_swirl_rad`), `SprayDropFx` (`prev_pos`), and `DebrisChunkFx` (`prev_pos`, `prev_spin_angle`) and blend with `eff_alpha` in `render_fx_overlay` (both main view and mirrors) so particles match 120+ Hz camera and vehicle motion with zero 60 Hz judder (snapping cleanly on spawn/pause/reset/lockstep).
- **Anti-Aliased Map & Minimap Road Lines + Configurable Scale (`openkor-render`, `openkor-ui`, `openkor-app`)**:
  - Force `alpha_blend = true` on `UiDrawCmd::Line` in `UiRenderer` and upgrade `push_line_quad` to emit a 3-strip alpha-feathered anti-aliased line (`core + 1 px left/right fade fringes`) with zero new shaders or draw calls.
  - Add `[HUD] map_line_width_pct` (`75..=200`, default `100`) and `map_icon_scale_pct` (`75..=175`, default `100`) to `openkor.ini` (`OpenKorSettings`), wire them into `draw_retail_map` (scaling icons, labels, and label offsets), and expose them in the scrollable Graphics Settings panel.
- **Optional Unified Cabin + World Zoom (`Home`/`End`) (`openkor-ui`, `openkor-app`)**:
  - Add opt-in `[DISPLAY] unified_zoom=<0|1>` (default `false`) and `[DISPLAY] zoom_xpyramid` (stored as integer `zoom_xpyramid_centi: u32` in `100..=240`, default `160`, serialized as `1.00..=2.40`) in `openkor.ini`.
  - When enabled, `Home`/`End` in cabin view smoothly adjusts `zoom_xpyramid` across `1.00..=2.40` and applies that unified FOV across both cabin (`camera_mode_1400 == 0`) and exterior chase/bumper (`camera_mode_1400 == 1`) views while keeping retail chase-camera `Home`/`End` dolly untouched (Oracle-invariant), pinning the Pass 5.6 3D chase speedometer panel to retail `xpyr = 2.0`, and clamping any `TRUCK.INI` `xpyramid` write strictly to `1.2..=2.0`.
- **Opt-In Asphalt Tire Smoke & Shaded Windshield Raindrop Optics (`openkor-render`, `openkor-ui`, `openkor-app`)**:
  - Add `[GRAPHICS] tire_smoke=<0|1>` (default `false` in `Classic`, `true` in `Low..=Ultra`) to `openkor.ini` and the Graphics Settings panel; emit throttled, presentation-only light-grey rubber smoke from slipping tires on dry/damp asphalt (`skid_21036 > 0.35`, `0.5 < skid_21032 <= 1.5`, `surface_wetness.wetness < 0.45`) during burnouts and skids.
  - Upgrade `WindscreenRainState` (`glass.txr`, `256×256`) to rounded `3×4` teardrop beads with height-gradient specular/refractive shading centered at `0.5` linear (`188/255` sRGB), modulated onto Stage 1 `glass_env.txr` via `t1.rgb * (t0.rgb * 2.0)` in `scene_3d.wgsl` when `POST_FLAG_ATMOS_FOG` is active (zero extra GPU passes, preserving retail `SelectArg1` in `Classic` and exact wiper clearing).
- **Out of Scope**:
  - HiDPI/4K MSAA Prepass target compaction (`Rgba16Float -> 32-bit`), GPU instancing, PBR sidecar texture overlays, and platform frame-pacing preset retuning (deferred to Phase 7).
  - Full raymarched volumetric god-rays / shadow-map froxel fog volumes (avoided to protect Apple Silicon and Android Vulkan budgets) and `openkor-world` `SparksPool` simulation changes.
  - Any modification to retail `.pl1`, `.tr`, `.b3d`, `.res`, or `TRUCK.INI` schemas, or any simulation/physics/Oracle state change.

## Capabilities

### New Capabilities
- *(none — extends existing crate specifications)*

### Modified Capabilities
- `rust-render`: Add per-pixel atmospheric height/horizon fog (`POST_FLAG_ATMOS_FOG`) across `scene_3d.wgsl`, `EnvProbe`, and `ssr.wgsl`, optical `SURFACE_REFRACTIVE_GLASS` Stage 1 droplet modulation, bounded additive streetlamp volumetric cones with near-camera fade, and alpha-blended 3-strip anti-aliased `UiDrawCmd::Line` rasterization in `UiRenderer`.
- `rust-ui`: Add `openkor.ini` persistence (`OpenKorSettings`, preserving `Eq`) and scrollable Graphics Settings rows (`15..=19`) for `atmospheric_fog` / `tire_smoke` (`[GRAPHICS]`), `unified_zoom` / `zoom_xpyramid` (`[DISPLAY]`), and `map_line_width_pct` / `map_icon_scale_pct` (`[HUD]`), and wire configurable map road thickness and icon/label scaling in `draw_retail_map`.
- `rust-app`: Wire atmospheric fog, outdoor rainy-night streetlamp volumetric cones, `120–240+ Hz` particle/weather interpolation in main and mirror views, unified `Home`/`End` zoom (with pinned chase-panel projection), dry-asphalt wheel-slip tire smoke, and shaded windshield raindrop beads in `LiveGameSession`/`LiveWorldRenderer` while keeping `openkor-oracle` bit-exact.

## Impact

- **Crates modified**: `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app`, plus `docs/DEVIATIONS.md` (`DEV-040`).
- **Headless domain crates untouched**: `openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-scene`, `openkor-physics`, `openkor-ai`, `openkor-world`, `openkor-oracle` remain unmodified (zero risk to simulation determinism).
- **Dependencies**: Zero new crate dependencies.
