# Design: Phase 6.2 — Atmospheric Fog & Soft Beams, High-Refresh Interpolation, Map AA, Unified Zoom & FX Polish

## Context

See [`proposal.md`](proposal.md) for motivation and scope. OpenKOR's Phase 6.1 pipeline already renders Clustered Forward+ lighting, Sun/Moon CSM + Spotlight Shadow Atlas, Dynamic `EnvProbe` + wet-road puddles + optional Desktop Prepass/SSR/GTAO, HDR Bloom, and 3D-only FXAA while keeping all 17 library/app crates under `#![forbid(unsafe_code)]` and `<= 2` SSBOs/stage + `0` storage textures (Vulkan 1.1 mobile floor).

Phase 6.2 completes Phase 6 of [`docs/ROADMAP.md`](../../../docs/ROADMAP.md) strictly inside `openkor-render`, `openkor-ui`, and `openkor-app` (zero edits to headless simulation/world/physics/Oracle crates) and adds zero new fullscreen render passes or GPU memory allocations that would penalize 4K Retina or Android bandwidth.

## Goals / Non-Goals

**Goals:**
- Deliver smooth per-pixel atmospheric distance + altitude/horizon fog across all 8 weather zones (`W1..W8`) in `scene_3d.wgsl`, `EnvProbe`, and `ssr.wgsl` with zero `FrameUniforms` expansion, zero far-clip mountain pop-in, zero sky-horizon seam, and bit-exact `Classic` parity.
- Add bounded, additive streetlamp volumetric mist cones in outdoor rainy/foggy nights and near-camera attenuation on vehicle headlight cones with zero extra render passes.
- Close the remaining `120–240+ Hz` interpolation gaps (`build_live_weather_params` frame time + `VehicleParticle`/`SprayDropFx`/`DebrisChunkFx` sub-tick blending in `render_fx_overlay` for main and mirror views) with zero simulation mutation.
- Upgrade 2D `UiDrawCmd::Line` rasterization to alpha-blended 3-strip anti-aliased quads with configurable map road thickness and icon/label scaling in `openkor.ini` `[HUD]`.
- Provide opt-in unified cabin + chase FOV (`zoom_xpyramid`, `1.00..=2.40`) without breaking retail `TRUCK.INI` `xpyramid` (`1.2..=2.0`), retail chase-camera dolly (Oracle-invariant), or Pass 5.6 3D chase panel framing.
- Add opt-in dry-asphalt wheel-slip tire smoke and shaded optical windshield raindrop beads (`glass.txr` modulating Stage 1 `glass_env.txr` via `t0.rgb * 2.0` when modern optics are active) with zero extra GPU passes or MSAA splits.

**Non-Goals:**
- Compressing Prepass targets (`Rgba16Float -> 32-bit`), GPU instancing, or HiDPI MSAA auto-budgets (Phase 7).
- Raymarched volumetric shadow-map god-rays or froxel fog grids (avoided to protect Apple Silicon and Android Vulkan budgets), or modifying `openkor-world`'s `SparksPool`.
- Changing simulation physics, weather formulas, `.pl1` saves, `.b3d`/`.res` formats, or `TRUCK.INI` keys.

## Decisions

### 1. Per-Pixel Atmospheric Height/Horizon Fog via `POST_FLAG_ATMOS_FOG` (`openkor-render`)
- **Decision**: Encode `POST_FLAG_ATMOS_FOG = 4u` (`1 << 2`) in the existing `post` byte of `FrameUniforms.frame_flags.w` (`common_frame.wgsl`, currently using bit 0 `AO` and bit 1 `BLOOM`). Keep `FrameUniforms` at its exact `624`-byte layout (`0` new bindings, `<= 2` SSBOs/stage, `0` storage textures). Stamp `POST_FLAG_ATMOS_FOG` unconditionally (including `in_env_probe` draws, while keeping `AO`/`BLOOM` off inside `EnvProbe`) so cubemap reflections match world atmospheric fog.
- **Math (`scene_3d.wgsl` + `ssr.wgsl`)**:
  - Guard all fog application on `!is_sky && mat.flags0.x == 0u` when `POST_FLAG_ATMOS_FOG` is active so `SURFACE_IS_SKY` sky domes and `is_rhw` 2D overlays are never fogged even if a caller passes `fog_enable = true`.
  - When `POST_FLAG_ATMOS_FOG == 0` (`Classic` mode or disabled): preserve exact vertex-interpolated `in.fog_factor` (`out.fog_factor` in `vs_main`).
  - When `POST_FLAG_ATMOS_FOG != 0` and `frame.frame_flags.y != 0u && frame.frame_flags.z != 0u && !is_sky && mat.flags0.x == 0u`:
    - Evaluate per-pixel Euclidean camera distance `eye_dist = length(in.world_pos - frame.cam_world_pos.xyz)` (eliminating angular distortion on wide FOVs and vertex-interpolation banding on large terrain triangles). Note: `in.world_pos` is already passed into `fs_main` for all 3D vertices, and both Pass 5.5 3D cabin (`fog_override_disabled: true`) and Pass 5.6 chase panel (`fog_start = 1000`, also enforce `fog_override_disabled: true`) disable fog cleanly.
    - Guard linear fog bounds against WGSL `smoothstep` UB: `let fog_start = frame.fog_params.x; let fog_end = max(frame.fog_params.y, fog_start + 0.001); let dist_norm = clamp((eye_dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);`.
    - Compute elevation attenuation `height_scale = clamp(exp(-max(in.world_pos.z - frame.cam_world_pos.z, 0.0) * 0.0045) * clamp(1.0 - max(in.world_pos.z - 180.0, 0.0) * 0.0018, 0.45, 1.0), 0.35, 1.0)`.
    - **Converge to full fog before far-clip**: blend `let eff_height = mix(height_scale, 1.0, smoothstep(0.65, 1.0, dist_norm));` so mountain ridges at mid-range stay clearer than lowlands, yet distant chunks approaching `fog_end` reach `fog_f = 0.0` smoothly without hard far-clip pop-in:
      - `fog_mode == 1u` (Exp): `fog_f = clamp(exp(-frame.fog_params.z * eye_dist * eff_height), 0.0, 1.0)`.
      - `fog_mode == 2u` (Exp2): `let fd = frame.fog_params.z * eye_dist * eff_height; fog_f = clamp(exp(-(fd * fd)), 0.0, 1.0)`.
      - `fog_mode == 3u` (Linear): `let base_fog = smoothstep(fog_start, fog_end, eye_dist); fog_f = 1.0 - clamp(base_fog * eff_height, 0.0, 1.0)`.
    - **Seam-free horizon scatter**: weight the subtle ambient scatter tint with a mid-distance bell `let scatter_w = 0.22 * (4.0 * fog_f * (1.0 - fog_f)); let fog_rgb = mix(frame.fog_color.rgb, frame.ambient_color.rgb, scatter_w);`, so at `fog_f == 0.0` (far horizon) fog color converges back to exact `frame.fog_color.rgb` (matching `BACKFILES` backdrops and sky clear color with zero silhouette seam).
    - **Mirror in `ssr.wgsl`**: pack `atmos_fog` in bit 16 of `u.ssr_flags.y` (`max_steps | (u32(atmos_fog) << 16u)`), mask `let base_max_steps = clamp(u.ssr_flags.y & 0xFFFFu, 16u, 64u);` and `let atmos_fog = (u.ssr_flags.y >> 16u) != 0u;` in `ssr.wgsl` (preserving `u.ssr_flags.x = scale_divisor`, `.z = debug_view_id`, `.w = frame_index`), and evaluate the matching per-pixel height/distance fog attenuation for SSR reflections.
- **Alternative considered**: Fullscreen depth-fog post pass. Rejected because Desktop Prepass / `DepthResolve` is disabled on Mobile Vulkan and `reflections < High` without AO; inline fragment fog works identically across all 4 OSes, MSAA levels, mirrors, and `EnvProbe` with zero extra VRAM/bandwidth.

### 2. Soft Additive Streetlamp Volumetric Cones (`openkor-render`, `openkor-app`)
- **Decision**: Reuse the existing Pass 5.1 additive (`SrcAlpha / One`) volumetric beam batch (`mat_l_noiseHEAD` in `TRUCKS.RES`) and add a pure-Rust deterministic emitter `VehicleVisuals::append_streetlamp_glow_cone_quads(...)` in `crates/openkor-render/src/world_emitters/vehicles.rs`.
- **Wiring & Selection**:
  - Pass `main_scene_lamps: &[LightDesc]` from `LiveWorldRenderer::render_inner` (`renderer/mod.rs:1862`) through `render_post_vehicle_world_fx` into `render_headlight_beams_pass` (`passes.rs:1559`). (When `self.clustered_lighting == false`, `main_scene_lamps` is empty and streetlamp cones are skipped cleanly.)
  - Activate only when `self.atmospheric_fog_enabled && ctx.fx_q.volumetric_cones && ctx.live_weather.is_night && !under_roof` and `haze = ((ctx.live_weather.stillness - 0.25) / 0.75).max(self.surface_wetness.rain_intensity).clamp(0.0, 1.0) > 0.05` (using `!under_roof` so indoor tunnels never emit outdoor rain mist cones).
  - Filter `scene_lamps` to eligible lamps within `85.0 m` of `cam_pos` (`range >= 8.0`, non-zero diffuse, and for `LightType::Spot` strictly downward `direction.z < -0.25`, avoiding any global `cam_ground + 2.5` hill/valley heuristic), sort deterministically by `(dist_sq.total_cmp, original_idx)`, and cap at `<= 16` nearest lamps.
  - For each selected lamp, emit 4 softly overlapping billboarded cone slices stepping downward (`0.4 m..4.8 m`) along `light.direction` (for `Spot`) or `-Z` (for `Point`), tinted by normalized `light.diffuse`, fading smoothly with camera distance (`60..85 m`), near-camera proximity (`1.5..4.0 m`), and low peak additive alpha (`<= 0.14`) so Bloom stays clean.
  - Add `cam_pos: Option<Vec3>` to `VehicleVisuals::append_veh_glow_cone_quads` so vehicle headlight cones apply smooth `1.5..3.5 m` near-camera attenuation when oncoming trucks pass the camera (updating callers in `passes.rs` and unit tests in `world_emitters/tests.rs`).

### 3. Full `120–240+ Hz` Interpolation Audit (`openkor-app`)
- **Decision**:
  - Pass interpolated `render_frame_time` (from `self.interp.interpolate_game_time(sim_game_time, eff_alpha)`) into `build_live_weather_params(...)` at `renderer/mod.rs:1358` instead of raw 60 Hz `host.env.clock.main_view_time` (note `main_view_time == game_time` in `native_host/types.rs:184-185`, aligning lightning strobe timing with interpolated frame time; keep `sim_game_time` strictly for fixed-tick spawn guards `welding_tick` and `last_lightning_spawn_time`).
  - Add previous-tick fields to presentation particle structs in `crates/openkor-app/src/live_game/renderer/fx.rs`:
    - `VehicleParticle`: `prev_pos: Vec3`, `prev_age: f32`, `prev_swirl_rad: f32`.
    - `SprayDropFx`: `prev_pos: Vec3`.
    - `DebrisChunkFx`: `prev_pos: Vec3`, `prev_spin_angle: f32`.
  - Initialize `prev_* = curr_*` on spawn (preventing backward jumps on birth), copy `prev_* = curr_*` at the top of `step_vehicle_particles` and `step_bullet_fx` before integrating `dt`, pass `eff_alpha` into `render_fx_overlay` at BOTH call sites (main view `renderer/mod.rs:2858` and mirror view `renderer/mod.rs:1224`), and snap `prev_* = curr_*` across all 3 particle pools inside `clear_interp_poses()`.
  - Keep `openkor-world`'s `SparksPool` untouched for Oracle determinism.
- **Verified already-interpolated Phase 3–5 entities**: Vehicle local lights, headlight/spotlight shadow projectors, `effect_Shadow` decals, `EnvProbe` origin, CSM sun direction, camera/eye matrices, cab gauges, wipers, police siren beacons, sky cloud scrolling (`DrawCompileOptions::frame_time`), precipitation (`render_frame_time`), and shader ripple time (`engine.set_frame_time`).

### 4. Anti-Aliased Alpha-Blended 3-Strip 2D Map Lines & Configurable Scale (`openkor-render`, `openkor-ui`)
- **Decision**:
  - In `crates/openkor-render/src/ui_renderer.rs:860-865`, force `alpha_blend = true` for every `UiDrawCmd::Line` batch (including opaque `color.a == 255` road lines; `dl.rect_outline` uses `SolidRect`, so crisp UI/minimap borders remain unaffected).
  - Upgrade `push_line_quad` (`ui_renderer.rs:1390`) to emit 3 parallel strips along the unit segment normal (`18` vertices = `6` triangles, zero new shaders/bind groups/draw calls):
    - Core strip: `±core_half` where `core_half = ((thickness - 0.5).max(0.5)) * 0.5` at full `rgba`.
    - Left & right AA fringes: extending `1.0 px` outward from `±core_half` to `±(core_half + 1.0)`, tapering alpha from `rgba[3]` to `0.0` (preserving RGB to prevent dark alpha borders).
  - Add `[HUD] map_line_width_pct: u32` (`75..=200`, default `100`, presets `[75, 100, 125, 150, 200]`) and `[HUD] map_icon_scale_pct: u32` (`75..=175`, default `100`, presets `[75, 100, 125, 150, 175]`) as dedicated fields directly on `OpenKorSettings` (`openkor.ini`, NOT inside `TopHudConfig` so `UiOptions::save_openkor_ini`'s `self.openkor.top_hud = self.top_hud.clamped()` never clobbers them) and dedicated fields on `HudSnapshot`, and apply them inside `draw_retail_map` (`crates/openkor-ui/src/hud/map_touch_vtr.rs`):
    - `road_thick = (if minimap { 1.5 } else { 1.25 }) * map_line_scale`
    - `icon_scale = (vh / 768.0).clamp(0.75, 2.0) * map_icon_scale`
    - Scale town/race-ring label offsets `(-20.0 * map_icon_scale, -5.0 * map_icon_scale)` so enlarged `175%` icons never overlap labels.

### 5. Optional Unified Cabin + World Zoom (`Home`/`End`) (`openkor-ui`, `openkor-app`)
- **Decision**:
  - Add `[DISPLAY] unified_zoom: bool` (default `false`) and `[DISPLAY] zoom_xpyramid_centi: u32` (`100..=240`, default `160`, preserving `#[derive(Eq)]` on `OpenKorSettings`; serialized as `[DISPLAY] zoom_xpyramid=1.60` with `zoom_xpyramid(&self) -> f32` helper).
  - **Oracle-safe chase-camera interaction**: Because `openkor-world/src/player_view.rs:1596-1602` binds `Home`/`End` (`action 24`/`25`) to chase-camera dolly distance (`11.5..25 m`, `allow_zoom: camera_mode_1400 != 0`), we MUST NOT intercept or suppress `action 24`/`25` in chase view (which would break Oracle parity) nor combine FOV + dolly simultaneously (dolly-zoom vertigo). Therefore:
    - When `unified_zoom == false`: exact 1:1 retail behavior (`Home`/`End` adjusts `cab_xpyramid` in `1.2..=2.0` in cab view `camera_mode_1400 == 0`; chase/exterior uses `2.0`).
    - When `unified_zoom == true`:
      - In **cab view (`camera_mode_1400 == 0`)**, `Home`/`End` accumulates continuous `f32` zoom directly in `self.renderer.zoom_xpyramid` (initialized from `openkor.zoom_xpyramid()`, clamped to `1.00..=2.40`, avoiding `u32` centi-rounding stall on `0.004167`/tick steps), mirrors `(next * 100.0).round() as u32` to `self.ui.options.openkor.zoom_xpyramid_centi`, and sets `self.openkor_zoom_dirty = true` (flushed via `self.ui.options.save_openkor_ini(&self.host.env.vfs)` inside `flush_cab_fov_if_dirty()` without unnecessarily writing `TRUCK.INI`).
      - The active `zoom_xpyramid` (`1.00..=2.40`) is applied to **both** cab (`camera_mode_1400 == 0`) and exterior chase/bumper (`camera_mode_1400 == 1`, excluding tipped-cab `2` and FreeCam) world projections so switching `F1` views keeps a unified consistent FOV, while chase-view `Home`/`End` preserves retail camera dolly (`11.5..25 m`).
      - Widen `retail_side_mirror_rects` (`renderer/mod.rs:3210`) from `xpyr.clamp(1.2, 2.0)` to `(1.6 / xpyr.clamp(1.0, 2.4)).clamp(0.66, 1.60)` (mathematically identical on retail `1.2..=2.0`) so side-mirror bezels scale smoothly across `1.00..=2.40`.
      - **Pin Pass 5.6 3D chase speedometer panel**: in `render_chase_panel_pass` (`passes.rs:2731`), compute `panel_cam.proj_mat` using retail `xpyr = 2.0` (`build_perspective_proj(2.0, 1.5, false, Some(aspect))`) and `fog_override_disabled: true` so the bottom-left 3D speedometer panel never shifts or clips off-screen regardless of `zoom_xpyramid`.
      - `TRUCK.INI` `xpyramid` writes remain strictly clamped to retail `1.2..=2.0`.

### 6. Opt-In Dry-Asphalt Tire Smoke & Shaded Windshield Raindrop Optics (`openkor-render`, `openkor-ui`, `openkor-app`)
- **Decision**:
  - **Tire Smoke**: Add `[GRAPHICS] tire_smoke: bool` (default `false` in `Classic`, `true` in `Low..=Ultra`; legacy INI derives from `preset`). Inside `step_vehicle_particles` (`fx.rs:955`), compute `let fx_q = EffectsQualityTable::from_settings(self.quality_level, self.detail_level);` locally; when `self.tire_smoke_enabled && fx_q.vapor_smoke && self.surface_wetness.wetness < 0.45`, read each active vehicle's read-only `v.skid_21036` and `v.skid_21032` (`0.5 < skid_21032 <= 1.5` = asphalt; `0.0` = none, `2.0` = dirt/gravel); when `v.skid_21036 > 0.35`, emit throttled (every `3` ticks per wheel, bounded by `MAX_VEHICLE_PARTICLES`) soft light-grey `VehicleParticleKind::BrakeSmoke` puffs (`alpha0 = 0.22..0.34`, gentle rise `+0.35 m/s`, swirl). Zero simulation or Oracle perturbation.
  - **Windshield Raindrop Optics (`windscreen.rs` + `scene_3d.wgsl`)**:
    - Retail `COMMON/CABINES.RES` sets Stage 1 `glass_env.txr` `color_op = SelectArg1`, which overwrites Stage 0 `glass.txr` RGB in `scene_3d.wgsl:1081`.
    - In `scene_3d.wgsl:1076-1082`, when `HAS_STAGE1 && mat.stage1_op.x == 2u && (mat.flags2.w & SURFACE_REFRACTIVE_GLASS) != 0u && has_tex0 != 0u && has_tex1 != 0u && (post_flags & POST_FLAG_ATMOS_FOG) != 0u`, modulate `t1 = vec4<f32>(t1.rgb * (t0.rgb * 2.0), t1.a);` BEFORE `run_stage(mat.stage1_op, ...)` — strictly restricting modulation to `SelectArg1` (`2u`) windshield refraction so world/building windows using `RoomEnvLightmap` (`Modulate` `4u`) are untouched, preserving exact `SelectArg1` behavior when `POST_FLAG_ATMOS_FOG == 0` (`Classic`), and avoiding any dependence on `lit_diffuse`.
    - In `WindscreenRainState` (`windscreen.rs`), keep `alpha_buf: Box<[u8; 256 * 256]>` and `wiper_blade_segment`/`clear_blade_line` 100% intact. Upgrade `mark_droplet(..., large: true)` to stamp a soft rounded `3×4` teardrop bead (`alpha` nibble `15` core, `10` side/top rim, `6` lower tail). On dirty `upload_textures`, compute the local alpha height gradient `(gx, gy)` from immediate `alpha_buf` neighbors and shade `rgba_buf` (`TextureColorSpace::Srgb`) centered at neutral `0.50` linear (`188/255` sRGB -> `t0 * 2.0 = 1.0x`): upper-left specular meniscus `[242, 248, 255]` (`~1.8x` crisp rim catchlight), neutral body `[186, 190, 194]` (`~1.0x`), and lower-right refractive shadow rim `[146, 158, 172]` (`~0.65x`). Zero extra GPU passes, zero MSAA splits.

### 7. Settings Panel & Atomic Action Contract (`openkor-ui`, `openkor-app`)
- Append 5 compact rows at indices `15..=19` (`GFX_ROW_COUNT`: `15 -> 20`, leaving existing rows `0..=14` untouched so existing row-index tests stay valid; visible viewport stays `7` rows with existing scrollbar):
  - Row 15 (`[GRAPHICS]`, sets `preset = Custom`): `"Атмосферный туман"` (`atmospheric_fog`).
  - Row 16 (`[GRAPHICS]`, sets `preset = Custom`): `"Дым от шин"` (`tire_smoke`).
  - Row 17 (`[DISPLAY]`, preserves `preset`): `"Единый зум (Home/End)"` (`unified_zoom`).
  - Row 18 (`[HUD]`, preserves `preset`): `"Толщина дорог карты"` (`map_line_width_pct`).
  - Row 19 (`[HUD]`, preserves `preset`): `"Масштаб иконок карты"` (`map_icon_scale_pct`).
- Extend `UiAction::SetOpenKorGraphics` with `atmospheric_fog: bool` and `tire_smoke: bool`, and add `UiAction::SetOpenKorDisplayHudPolish { unified_zoom: bool, zoom_xpyramid_centi: u32, map_line_width_pct: u32, map_icon_scale_pct: u32 }` so `[DISPLAY]`/`[HUD]` edits stay cleanly decoupled from graphics preset mutation.
- Wire full UI/session lifecycle parity:
  - `reset_graphics_defaults` (`CMD_GFX_DEFAULT`, `graphics_panel.rs:552`) resets `unified_zoom = false`, `zoom_xpyramid_centi = 160`, `map_line_width_pct = 100`, `map_icon_scale_pct = 100` and emits `SetOpenKorDisplayHudPolish`.
  - `CMD_CANCEL` / `Esc` rollback (`pointer.rs:1730-1753`) checks whether any polish field changed and emits `SetOpenKorDisplayHudPolish` on revert so `LiveGameSession` never drifts out of sync with rolled-back `options.openkor`.
  - Route `UiAction::SetOpenKorDisplayHudPolish` in `execute_ui_actions` (`ui_actions.rs:141`), and initialize `renderer.atmospheric_fog_enabled`, `renderer.tire_smoke_enabled`, `renderer.unified_zoom`, `renderer.zoom_xpyramid`, and initial `RenderEngine` atmospheric fog sync in `LiveGameSession::new` (`session/mod.rs:334-345`).
- Record Phase 6.2 intentional visual departures in `docs/DEVIATIONS.md` as `DEV-040` with matching `// Deviation DEV-040:` comments.

## Crate DAG & Invariants Check

- **Layering**: Only `openkor-render`, `openkor-ui`, and `openkor-app` are touched. Headless domain crates (`openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-scene`, `openkor-physics`, `openkor-ai`, `openkor-world`, `openkor-oracle`) remain untouched.
- **Safety**: `#![forbid(unsafe_code)]` preserved across all modified crates; zero `unsafe`, zero `println!`/`eprintln!`.
- **Determinism**: Streetlamp volumetric cone sorting uses `(dist_sq.total_cmp, idx)` over deterministic `Vec`; `openkor-oracle` remains bit-exact; zero `HashMap`/`HashSet` iteration dependence.
- **4-OS Portability**: No storage textures, `<= 2` SSBOs/stage, zero extra fullscreen render passes, pure-Rust CPU droplet/line math, case-insensitive `Vfs` `openkor.ini` persistence.

## Risks / Trade-offs

- **[Risk] Per-pixel height fog causing far-clip mountain pop-in or horizon sky seam** → Mitigation: converge `eff_height` smoothly back to `1.0` across `dist_norm ∈ [0.65, 1.0]`, weight horizon ambient scatter with mid-distance bell `4.0 * fog_f * (1.0 - fog_f)`, guard `fog_end_safe = max(fog_end, fog_start + 0.001)`, and keep `Classic` mode bit-identical via `POST_FLAG_ATMOS_FOG == 0`.
- **[Risk] Streetlamp volumetric cones firing in dry tunnels or flashing near the camera** → Mitigation: require `is_night && !under_roof` and downward `Spot` `direction.z < -0.25`, cap at `<= 16` nearest lamps within `85 m`, keep peak additive alpha `<= 0.14`, and fade across `1.5..4.0 m` near the camera.
- **[Risk] Unified zoom clipping the Pass 5.6 3D chase panel or conflicting with chase dolly** → Mitigation: pin Pass 5.6 `panel_cam.proj_mat` to retail `xpyr = 2.0`, bound `zoom_xpyramid` to `1.00..=2.40` (stored in `openkor.ini`), adjust FOV via `Home`/`End` in cab view while preserving retail chase-camera `Home`/`End` dolly untouched for Oracle parity, and clamp `TRUCK.INI` `xpyramid` writes to `1.2..=2.0`.
- **[Risk] 3-strip AA `UiDrawCmd::Line` inflating dynamic 2D VB or blurring UI borders** → Mitigation: `RectOutline` uses `SolidRect` (unaffected); full-map ~1,500 road segments × 18 verts × 28 B ≈ 750 KB transient dynamic VB only while map overlay is open.
- **[Risk] Particle interpolation stretching newly spawned particles from `(0,0,0)`** → Mitigation: initialize `prev_* = curr_*` on spawn and snap all 3 particle pools inside `clear_interp_poses()`.
