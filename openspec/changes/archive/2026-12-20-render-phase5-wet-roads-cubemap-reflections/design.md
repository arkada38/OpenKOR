# Design — Phase 5.1: Dynamic Env Cubemap, Wet Roads / Procedural Puddles & Analytic GGX Night Specular

## Context

See `proposal.md` for motivation and scope. OpenKOR's renderer (`crates/openkor-render`) runs a unified Clustered Forward+ `Rgba16Float` linear-HDR pipeline with `Depth32Float` Reversed-Z, Sun/Moon CSM (`@group(0) @binding(3..5)`), Headlight/Spotlight Shadow Atlas (`@group(0) @binding(6..7)`), and compile-time WGSL pipeline specialization (`ALPHA_TO_COVERAGE`, `MAY_DISCARD`, `SHADING_MODE`, `SHADOW_MODE`, `HAS_STAGE1`, `DEBUG_VIEW_ON`) delivering 90–108 FPS on Apple Silicon with `<= 2` storage buffers per shader stage and `max_storage_textures_* = 0` for Vulkan 1.1 mobile compliance.

All design decisions preserve:
- Strict `#![forbid(unsafe_code)]` across all rendering/UI/app crates and zero stdout/stderr prints in library crates.
- Strict acyclic crate DAG (`openkor-ui` remains GPU-free; `openkor-scene`/`openkor-world` remain headless and unmutated during render).
- Bit-exact `openkor-oracle`, `.pl1` save, `.tr` replay, and `TRUCK.INI` compatibility.
- 4-OS portability across Windows (DX12/Vulkan), Linux (Vulkan), macOS (Metal), and Android `arm64-v8a` (Vulkan 1.1).

## Goals / Non-Goals

**Goals:**
- Provide a single lightweight dynamic `Rgba16Float` environment cubemap (`EnvProbe`) with mipmaps generated via render-pass downsampling (zero storage textures, zero extra SSBOs, zero WGPU read-write texture hazards).
- Deliver convincing weather-driven wet asphalt, procedural world-space puddles with raindrop ripples, and crisp GGX night specular highlights from directional and clustered local lights inside the existing single unbroken MSAA Forward+ pass.
- Preserve authentic matte/satin default vehicle paint (`roughness = 0.55`, `clearcoat = 0.0`) while applying crisp reflections to wet roads/puddles, water (`IS_WATER`), glass (`REFRACTIVE_GLASS`), and chrome (`Chrome`).
- Keep `ReflectionQuality::Off` and `Classic` free of reflection GPU cost via compile-time `override REFLECTIONS_ON: bool`.
- Expose `[GRAPHICS] reflections` in `openkor.ini`, unified Graphics Settings UI, `--reflections` CLI flag, and transient `PuddleMask` / `Roughness` F11 debug views.

**Non-Goals:**
- Optional Desktop Normal/Roughness Prepass, MSAA Depth Resolve, Screen-Space Reflections (SSR), or `Normals` / `SSRConfidence` debug views (deferred to Milestone 5.2).
- HDR Bloom, GTAO/SSAO, volumetric light shafts, FXAA, or sidecar PBR texture packs (deferred to Phases 6–7).
- Persisting procedural puddle masks or surface wetness inside `.pl1` saves.

## Decisions

### 1. `@group(0)` Binding Layout, Capability Guard & Zero-Growth `FrameUniforms` / `MaterialUniforms` Packing
- **Choice**:
  - Raise the `adapter_limits.max_texture_array_layers` guard in `crates/openkor-render/src/engine/init.rs` from `< 4` to `< 6` so 6-layer cubemaps are verified at device creation on every backend.
  - Bind `t_env_cubemap: texture_cube<f32>` at `@group(0) @binding(8)` and `s_env_linear: sampler` (trilinear clamp-to-edge) at `@group(0) @binding(9)`, with a pass-cleared `1×1×6` neutral dummy cubemap fallback whenever `ReflectionQuality::Off`.
  - Pack live reflection inputs into existing `FrameUniforms` padding fields (keeping `FRAME_UNIFORMS_SIZE == 624` bytes unchanged):
    - `frame_meta`: `[time_wrapped_secs, wetness, exposure, rain_intensity]` (reuses `.x` and `.w`).
    - `fog_params.w`: `env_mip_max` (`0.0` when `Off`, `6.0` for `64²`, `7.0` for `128²`).
    - `frame_flags.w`: `(lighting_mode & 0xFF) | ((debug_view & 0xFF) << 8) | ((reflection_flags & 0xFF) << 16)`, where `reflection_flags` bits encode: bit 0 `env_enabled`, bit 1 `puddles_enabled`, bit 2 `ripples_enabled`, bit 3 `ggx_enabled`.
  - Pack `(sem.class as u32) << 24` into the unused upper 8 bits of `MaterialUniforms::flags2.z` (`alpha_packed`, where bits `0..18` are used), allowing `scene_3d.wgsl` to distinguish `SurfaceClass::CarPaint` (`4u`) from `Default`/`Terrain`/`Dirt` explicitly (including `materials.ini` `class = car_paint` overrides) with zero UBO size growth.
- **Why**: Keeps fragment stage at `2` SSBOs (`<= 2`), `0` storage textures (`== 0`), `5` sampled textures (`<= 16`), `4` samplers (`<= 16`), `4` UBOs (`<= 12`), and zero uniform growth.

### 2. Companion `env_probe_frame_bg` (Zero Read-Write Texture Hazard)
- **Choice**: Maintain a companion `env_probe_frame_bg: Option<wgpu::BindGroup>` (same `scene_frame_bgl`, rebuilt/invalidated everywhere `frame_bg` is invalidated: `ensure_frame_buffers_and_bg`, `ensure_cluster_data_full`, `ensure_compute_buffers_and_bg`, `set_shadow_quality`, `set_reflection_quality`) whose `@binding(8)` **always** binds the `1×1×6` `dummy_cubemap_view`. Bind `env_probe_frame_bg` inside `encode_env_probe_face_pass`. Leave `texture_binding_view_dimension: None` on the active cubemap `TextureDescriptor` so both `Cube` sampling views (`@group(0)`) and per-`(layer, mip)` `D2` downsample views are valid (mip `m-1` read → mip `m` write is subresource-disjoint in WebGPU).
- **Why**: WebGPU/`wgpu-core` validates resource usage at the bind-group level before shader dead-code elimination; binding `frame_bg` (which references `t_env_cubemap`) while rendering into mip `0` of `t_env_cubemap` would trigger an immediate read-write hazard validation error.

### 3. Right-Handed Z-Up Cube-Face Camera Basis & Swizzle Bijection
- **Choice**: Map HT2 Z-up world direction `d_ws = (wx, wy, wz)` to WebGPU/Vulkan/Metal/DX12 left-handed Y-up cube lookup vector via `d_cube = vec3<f32>(d_ws.x, d_ws.z, d_ws.y)`. Render the 6 cube faces (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z` in cube space) with exact 90° FOV (`build_perspective_proj(2.0, 2.0, false, Some(1.0))` → `sx = 1.0, sy = 1.0`) right-handed (`det = +1`) HT2 camera bases `(right, fwd, up)`:
  - Face 0 (`+X_cube = +X_ws`): `right = (0,-1,0)`, `fwd = (1,0,0)`, `up = (0,0,1)`
  - Face 1 (`-X_cube = -X_ws`): `right = (0,1,0)`, `fwd = (-1,0,0)`, `up = (0,0,1)`
  - Face 2 (`+Y_cube = +Z_ws`, sky): `right = (1,0,0)`, `fwd = (0,0,1)`, `up = (0,-1,0)`
  - Face 3 (`-Y_cube = -Z_ws`, ground): `right = (1,0,0)`, `fwd = (0,0,-1)`, `up = (0,1,0)`
  - Face 4 (`+Z_cube = +Y_ws`, north): `right = (1,0,0)`, `fwd = (0,1,0)`, `up = (0,0,1)`
  - Face 5 (`-Z_cube = -Y_ws`, south): `right = (-1,0,0)`, `fwd = (0,-1,0)`, `up = (0,0,1)`
- **Why**: Every face has `det(right, fwd, up) = +1`, preserving standard HT2 `FrontFace::Ccw` triangle winding and cull modes with zero face flips, and matches WebGPU's `sc/tc` cube sampling equations on all 6 faces (verified by a 2×2 quadrant off-axis GPU test catching any intra-face U/V mirroring or rotation).

### 4. Render-Pass Mipmap Generation, `1×` Probe Pipelines, Clear Routing, Mid-Frame Flush Safety & Profiler Capacity
- **Choice**:
  - Allocate `t_env_cubemap` as `Rgba16Float` with `RENDER_ATTACHMENT | TEXTURE_BINDING`, `mip_level_count = res.ilog2() + 1` (`7` for `64²`, `8` for `128²`), plus a single `res × res` `Depth32Float` scratch attachment (`sample_count = 1`).
  - Maintain `env_probe_pipelines: BTreeMap<ScenePipelineKey, wgpu::RenderPipeline>` (deterministic `BTreeMap`, matching `scene_pipelines`, at `sample_count = 1`, `Rgba16Float`, `Depth32Float`), dedicated `sample_count = 1` `env_probe_clear_{color,depth,both}_pipeline`s, and a dedicated `blit_env_mip_pipeline` (`create_blit_pipeline(..., SCENE_HDR_FORMAT, false, 1)`, unaffected by `rebuild_for_msaa`).
  - While `self.active_env_probe_face.is_some()`:
    - `RenderEngine::clear` routes to `PendingOp::ClearEnvProbe` clamped to `(env_res, env_res)` using the `1×` clear pipeline (so `render_sky_pass_with_overrides`'s internal `engine.clear(ClearFlags::DEPTH, ...)` works cleanly inside probe passes without splitting into a `ScenePass` or hitting MSAA sample-count mismatch).
    - `draw_2d_quads_scissored` early-returns as a no-op so sky/room `sprites_2d` never split the probe pass or write onto `scene_ldr`.
    - `draw_3d` / `draw_3d_static` clamp viewports to `(env_res, env_res)`, pass `msaa_samples = 1` to `ScenePipelineKey::from_draw_state` (so `OpaqueCutout` foliage/fences use `may_discard = true` instead of invalid `alpha_to_coverage` at `1×`), force `REFLECTIONS_ON = false` / `SHADOW_MODE = 0` / `DEBUG_VIEW_ON = false` and `FrameLightingPack::debug_view = RenderDebugView::Off`, skip latching `self.curr_view_proj` / `primary_view_proj_latched`, and never set `self.hdr_dirty = true`.
    - `ensure_active_env_probe_face_staged()` runs strictly **after** `maybe_flush_for_staging`, `ensure_tex_bind_group`, and `ensure_active_lighting_view_staged` (`ForwardHemi` light staging) so no mid-frame flush can orphan `BeginEnvProbeFace`.
    - Mid-frame `flush()` keeps `StoreOp::Store` on both the open face color attachment and the scratch `Depth32Float` attachment (resuming via `LoadOp::Load`). In `end_env_probe_face()`, emit `PendingOp::EndEnvProbeFace` only when `active_face.staged`, and **unconditionally** emit `PendingOp::GenerateEnvProbeMips { face }` so trailing mid-frame flushes never skip mip generation. All new `PendingOp::*EnvProbe*` variants are matched explicitly above the `ScenePass` catch-all in `submit.rs`.
    - Lifecycle methods (`resize()`, `suspend_surface()`, `set_reflection_quality()`, `present()`) clear `self.active_env_probe_face = None`.
  - Generate mips `1..mip_count` for the updated face only via `blit_env_mip_pipeline` using a distinct `resolve_blit.wgsl` mode (`u.flags.w == 2u`, 4-tap bilinear tent downsample using `textureDimensions(t_src)` while keeping `u.flags.w == 1u` 1:1 for `msaa_seed`) backed by a 3rd static slot in `identity_blit_ub` and pre-cached per-`(face, mip)` `D2` views + `blit_tex_bgl` bind groups in `ActiveEnvProbe` (zero storage textures).
  - In `PassProfiler`: register `ENV_PROBE_PASS_LABEL = "EnvProbe"` in `is_aggregated_pass_label`, aggregate matching labels in-place inside `flush_cpu` before checking capacity, bump `MAX_PROFILED_PASSES` from `32` to `64`, and reserve GPU timestamps on the face passes while accumulating mip downsample CPU time into `"EnvProbe"` (so a synchronous 6-face `128²` rebuild never overflows or drops `SceneHDR`/`Resolve+UI` timings).

### 5. `EnvProbeCache` Scheduling & Read-Only `ForwardHemi` Traversal
- **Choice**: `EnvProbeCache` schedules:
  - `ReflectionQuality::Off`: 0 faces, disabled.
  - `Low`: `64²`, `1` face/frame, cubemap + wet asphalt sheen + GGX (procedural puddles/ripples off for mobile headroom).
  - `Medium`: `64²`, `1` face/frame, cubemap + procedural puddles + ripples + GGX.
  - `High` / `Ultra`: `128²`, `1` face/frame, cubemap + full procedural puddles + ripples + GGX (and cubemap fallback for Phase 5.2 SSR).
  - Synchronous 6-face refresh on initial frame, `invalidate()` (called on `LiveWorldRenderer::reset_transient_fx()` and `faza8_cache_sig` room-stream change), quality change, probe teleport (`> 18 m`), or weather/day-night flip (`is_night` change or `|stillness_delta| > 0.35`).
  - Each face pass runs BEFORE `engine.clear()` using `begin_forward_hemi_view` (directional sun/moon + hemisphere ambient + up to 16 nearest local lights — falling back to `compute_hemisphere_ambient` + `weather_out.directional_light` under `Custom` Classic-lighting + Reflections, consuming zero compute-cull slots from `MAX_CLUSTERED_VIEWS_PER_FLUSH = 8`), reading `&SceneGraph` + `&PreparedRenderFrame` strictly read-only: sky dome + terrain + rooms within `400 m` intersecting each face's 90° frustum (via `room_caster_spheres`), excluding the player tractor (keeping a hitched trailer) and skipping small `< 15 m` clutter around the probe center.

### 6. Presentation-Only `SurfaceWetnessState` & Procedural World-Space Puddles
- **Choice**: Track `SurfaceWetnessState { wetness: f32, rain_intensity: f32, last_game_time: Option<f64> }` inside `LiveWorldRenderer` (never persisted in `.pl1`, zero simulation/Oracle mutation):
  - Compute `dt` strictly from `render_frame_time` (`(t - prev).clamp(0.0, 0.25)`, zero while paused in ESC menu; snap directly to target on `None`, `t < prev`, `t - prev > 10.0`, teleport, or abrupt dev weather jump).
  - Forward wrapped time `(render_frame_time.rem_euclid(3600.0)) as f32` into `FrameUniforms::frame_meta.x` so raindrop ripples never lose `f32` precision over long careers.
  - Tag all `SurfaceClass::Asphalt` materials (`mat_road*`, `mat_refl_road`, `asphalt`, `asfalt`, `road`, `highway`) with `SurfaceFlags::WET_SURFACE` in `semantic_material.rs`.
  - In `scene_3d.wgsl`:
    - Gate **all** wet-asphalt effects (damp darkening, roughness drop, puddles, ripples, wet Fresnel) on `WET_SURFACE && !IS_WATER && world_norm.z > 0.75` so vertical roadside guardrails (`mat_road_fence`) stay dry and non-glossy.
    - Calibrate soaked-asphalt diffuse darkening conservatively (`~0.72` damp asphalt, `~0.55` puddles) accounting for retail `root_palette_grey` rain darkening so wet night roads stay legible.
    - World-space multi-octave value noise `puddle_noise(world_pos.xy)` (fading smoothly beyond `160 m`) drives puddle masks (`puddle_mask ∈ [0, 1]`) and animated concentric raindrop ripples when `rain_intensity > 0.01 && puddle_mask > 0.15`.
    - Suppress retail `mat_refl_road` planar sky-stretch (`reflect = 0.0` in `WeatherVisuals::populate_overrides`) when dynamic reflections are active so wet asphalt never double-reflects a static bitmap.

### 7. Separate Specular Accumulation, GGX, Cubemap IBL, Custom/Mirror Policy & Debug Views
- **Choice**:
  - Add compile-time `override REFLECTIONS_ON: bool = false;` to `ScenePipelineKey` and `scene_3d.wgsl`, set `true` ONLY when `self.reflection_quality != ReflectionQuality::Off && lighting_pack.lighting_mode != 2 && !is_sky && !state.is_rhw && (lighting_on || is_water)`. Keep `PuddleMask` / `Roughness` debug views decoupled from `REFLECTIONS_ON` (sharing the pure `eval_wet_surface` helper when `REFLECTIONS_ON || DEBUG_VIEW_ON` so `F11` inspection works even at `ReflectionQuality::Off`).
  - **Separate `spec: vec3<f32>` in `LitResult`**: Pass base surface albedo (`t0.rgb * mat_diff.rgb`) into `eval_per_pixel_lights` and accumulate GGX specular separately into `LitResult.spec` (never into `lit_diffuse` before `run_stage`, which would crush dielectric specular by dark asphalt `t0.rgb`). Apply Stage 0 / Stage 1 combiners and wet diffuse darkening first, then add `lit.spec` + cubemap IBL **after** `run_stage` and **before** fog/alpha-test.
  - Evaluate clamped Trowbridge-Reitz GGX (`D * G * F`, `F0 = mix(0.04, albedo, metallic)`, `alpha = max(eff_roughness^2, 0.025)`) using true `max(dot(N, L), 0.0)` (not headlight wrapped Lambert), multiplied by light shadow (`dir_shadow`/`light_shadow`), suppressed on `IS_FOLIAGE`, and enabled in both `SHADING_MODE == 2u` (`ClusteredForward`) and `SHADING_MODE == 1u` (`Custom` with `Classic` lighting + `ReflectionQuality != Off`).
  - Propagate `primary_dir_shadow = water_csm;` on unlit water (`SHADING_MODE == 0u && is_water`) so unlit river/lake cubemap reflections also attenuate cleanly under bridges/trees.
  - **Cubemap IBL** (`textureSampleLevel(t_env_cubemap, s_env_linear, refl_cube, eff_roughness * env_mip_max)`):
    - `WET_SURFACE && !IS_WATER` (`world_norm.z > 0.75`): Fresnel reflection scaled by `wetness` and `puddle_mask`.
    - `IS_WATER`: Fresnel reflection blended cleanly over base water, modulated by `primary_dir_shadow`.
    - `REFRACTIVE_GLASS` / `REFLECTIVE`: Fresnel cubemap reflection using material `roughness` / `metallic`.
    - `CarPaint` (`surface_class == 4u`, default `roughness = 0.55`, `clearcoat = 0.0`): rough-mip soft sky bounce attenuated by `(1.0 - eff_roughness)^2 * 0.35` so retail trucks stay authentically matte/satin; opt-in `clearcoat > 0.0` via `materials.ini` adds a sharper clearcoat lobe.
  - **Rear-view mirrors** (`render_mirror_subview`): reuse the already-bound cubemap, wetness, and GGX directly (`mirror_parity` only flips `proj_mat.m[0]`, so world-space `reflect(-V, N)` is automatically mirror-correct).

### 8. Settings, CLI, UI & F11 Debug Views
- **Choice**:
  - Add `ReflectionQuality` (`Off`/`Low`/`Medium`/`High`/`Ultra`) to `crates/openkor-ui/src/openkor_settings.rs`, persisted in `openkor.ini` `[GRAPHICS] reflections`, with preset defaults, pre-Phase-5 INI upgrade from `preset`, CLI `--reflections` shadow tracking, and atomic `UiAction::SetOpenKorGraphics` in `crates/openkor-ui/src/input.rs`.
  - Insert `"Отражения"` into `crates/openkor-ui/src/menus/graphics_panel.rs` (`GFX_ROW_COUNT`: `11 -> 12`), updating row indices in `menus/tests.rs` and all `UiAction::SetOpenKorGraphics` destructuring sites (`ui_actions.rs`, `live_game/tests.rs`).
  - Extend `RenderDebugView` with `PuddleMask = 5` (`"Лужи"`) and `Roughness = 6` (`"Шерохов."` — fits comfortably inside `227 px` at `620 px` minimum `dev_menu` width without clipping).

## Risks / Trade-offs

- **Risk**: 6-face synchronous rebuilds on teleports could hitch if too many small rooms enter the probe.
  → **Mitigation**: Probe renders at `64²`/`128²`, `sample_count = 1`, `ForwardHemi`, `SHADOW_MODE = 0`, `REFLECTIONS_ON = false`, skips `< 15 m` clutter, caps room radius at `400 m`, and frustum-culls via `room_caster_spheres`.
- **Risk**: Wet-road darkening could over-darken asphalt at night on top of retail `root_palette_grey`.
  → **Mitigation**: Calibrate damp darkening conservatively (`~0.72` damp, `~0.55` puddles) and gate strictly on `world_norm.z > 0.75`.
- **Risk**: `ScenePipelineKey` adding `reflections_on: bool` adds ~8–12 PSOs.
  → **Mitigation**: Only enabled on lit/water world draws when `ReflectionQuality != Off`, and prewarmed in `warmup_core_pipelines`.
- **Risk**: `openkor-render` vs `openkor-ui` enum drift on `ReflectionQuality` / `RenderDebugView`.
  → **Mitigation**: Exhaustive `match` mappers in `openkor-app` + round-trip unit tests.
