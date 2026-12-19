# Design — Phase 4.1: Shadow Infrastructure & Sun/Moon Cascaded Shadow Maps (CSM)

## Context

See `proposal.md` for motivation and scope.

After Phases 0–3, `openkor-render` executes a single unified linear-HDR Clustered Forward+ `FramePipeline` on `wgpu 31` (Vulkan / Metal / DX12 only) with three stage-split bind groups:
- `@group(0)` Frame/View (`scene_frame_bgl`): `@binding(0)` dynamic `FrameUniforms`, `@binding(1)` read-only `FRAGMENT` SSBO `lights`, `@binding(2)` read-only `FRAGMENT` SSBO `cluster_data`.
- `@group(1)` Material Textures (`scene_tex_bgl`): `t_tex0`, `s_tex0`, `t_tex1`, `s_tex1`.
- `@group(2)` Object/Material (`scene_obj_mat_bgl`): `@binding(0)` read-only `VERTEX` SSBO `objects`, `@binding(1)` dynamic `MaterialUniforms`.

Hard architectural constraints shaping this design:
1. **Vulkan 1.1 mobile floor**: `<= 2` storage buffers per shader stage (`1` VERTEX, `2` FRAGMENT, `2` COMPUTE). Fragment `@group(0)` already uses both allowed SSBOs, so CSM data MUST use uniform buffers + depth textures + comparison samplers only.
2. **WGSL/Naga uniform control flow**: `textureSampleCompare` is illegal inside per-fragment non-uniform cascade selection or after `discard`; CSM sampling MUST use **`textureSampleCompareLevel(..., 0.0)`**.
3. **Strict `#![forbid(unsafe_code)]`, `large_enum_variant = "deny"`, & headless crate DAG**: `openkor-scene` and `openkor-ui` remain GPU-free; `PendingOp` shadow variants stay compact via staging byte offsets.
4. **Read-only & Oracle-invariant**: Shadow views run strictly over `&SceneGraph` + `SceneOverrides` (`PreparedRenderFrame`) and never mutate `SceneGraph`, `TerrainRenderer::last_solid_trees`, physics colliders, or simulation RNG.
5. **4-OS portability**: Windows (DX12/Vulkan), Linux (Vulkan), macOS (Metal), Android `arm64-v8a` (Vulkan), including mobile GPUs without `DEPTH_CLIP_CONTROL` or `TIMESTAMP_QUERY`.

## Goals / Non-Goals

**Goals:**
- Deliver crisp, shimmer-free sun and moon Cascaded Shadow Maps (`2`–`4` cascades) across desktop and mobile presets with zero extra fragment SSBOs, mid-frame flush resilience, and intact single-pass TBDR MSAA/depth `StoreOp::Discard` on the main `ScenePass`.
- Guarantee complete shadow coverage across retail one-way room portals, behind-camera `mode == 1` LOD casters, bridges/overpasses (`Asphalt`), cliffs/mountains (`Terrain`/`Dirt`), opaque `"window"` facades, single-plane forest walls/fences, light-aligned `$$TreeGenerator1` and `$$People` billboards, `ENV/aa` terrain + foliage, and live vehicles (including the player's exterior truck in cab view) without phantom shadows or physics side effects.
- Provide `is_night`-aware sun/moon horizon handoff, staggered far-cascade matrix caching, `blobShadows=auto` (plus the `retail_tree_shadow_spec` parity fix), `openkor.ini` + Graphics UI + `--shadows` CLI controls, and `F11` `ShadowCascades` debug visualization.

**Non-Goals:**
- Milestone 4.2 Headlight & Spotlight Shadow Atlas (player/AI/streetlamp spot shadows and `ShadowAtlas` debug preview).
- Water reflection dimming / glass shadow reception (deferred to Milestone 4.2 / Phase 5).
- Deferred G-buffer or mandatory depth prepass.

## Decisions

### 1. `@group(0)` Uniform + `Texture2DArray` Shadow Binding (Exact `320`-Byte Layout, Zero Extra SSBOs)

- **Decision**: Extend `@group(0)` (`scene_frame_bgl`) with three non-SSBO bindings:
  - `@binding(3)` `var<uniform> shadow: ShadowUniforms` (`FRAGMENT`, `320` bytes = `80` `u32` words, verified by compile/unit tests):
    - `light_view_proj: array<mat4x4<f32>, 4>` (`offset 0`, `256` bytes)
    - `cascade_texel_size: vec4<f32>` (`offset 256`, `16` bytes)
    - `shadow_cam_pos: vec4<f32>` (`offset 272`, `16` bytes: `xyz = main_cam_world_pos`, `w = fade_start`)
    - `shadow_params: vec4<f32>` (`offset 288`, `16` bytes: `strength`, `fade_end`, `normal_bias_scale`, `foliage_bias_scale`)
    - `shadow_meta: vec4<u32>` (`offset 304`, `16` bytes: `cascade_count`, `filter_mode`, `csm_enabled`, `pad`)
  - `@binding(4)` `var t_csm_shadow: texture_depth_2d_array` (`Depth32Float`, `2..=4` layers when active; a persistent `1×1×1` dummy `Depth32Float` array when `ShadowQuality::Off`).
  - `@binding(5)` `var s_shadow_cmp: sampler_comparison` (`CompareFunction::LessEqual`, `FilterMode::Linear`, `AddressMode::ClampToEdge`).
- **`wgpu 31` view/clear invariants**:
  - Both the `1×1×1` dummy texture and active CSM `Texture2DArray` sampling views MUST explicitly specify `dimension: Some(wgpu::TextureViewDimension::D2Array)` (since `depth_or_array_layers: 1` defaults to `D2` and would fail bind-group validation).
  - Each cascade depth attachment view specifies `dimension: Some(wgpu::TextureViewDimension::D2)`, `base_array_layer: c`, `array_layer_count: Some(1)`.
  - Initialize the `1×1×1` dummy depth texture to `1.0` via a one-time empty `RenderPass` (`LoadOp::Clear(1.0)`, `StoreOp::Store`) in `init_common` (`queue.write_texture` is forbidden for `Depth32Float`).
  - Validate `adapter_limits.max_texture_array_layers >= 4` in `engine/init.rs`, and clamp requested CSM map resolution to `self.adapter_info.max_texture_dimension_2d`.
  - When `set_shadow_quality()` reallocates `csm_shadow_tex`, call `self.flush_internal(false)` first and invalidate `self.buffers.frame_bg = None` so `@group(0)` rebinds cleanly.

### 2. Standard `[0, 1]` Orthographic Depth, Generous Near Pullback & Opportunistic `DEPTH_CLIP_CONTROL`

- **Decision**: Render CSM shadow maps using standard `[0, 1]` orthographic depth (`clear = 1.0`, `CompareFunction::LessEqual`, hardware `DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.02 }`).
- **Avoiding triangle warping without `DEPTH_CLIP_CONTROL`**:
  - Probe `wgpu::Features::DEPTH_CLIP_CONTROL` in `engine/init.rs` (`AdapterInfo::supports_depth_clip_control`); enable `unclipped_depth: true` on shadow pipelines when supported.
  - Independently pull the orthographic light-space near plane back generously (`near_pullback >= 500 m`, spanning `~900–1100 m` total light-space depth around the cascade sphere). Because orthographic `Depth32Float` is linear, a `1000 m` depth span retains `~0.06 mm` 24-bit mantissa precision while keeping tall mountains, cliffs, bridges, and buildings strictly inside `z_ndc >= 0.0` so vertex-shader clamping (`max(clip.z, 0.0)` when `!supports_depth_clip_control`) never bends or warps real geometry!

### 3. Depth-Only `shadow_depth.wgsl` Pipeline, Dedicated `shadow_obj_bgl` & Mid-Frame Flush Safety

- **Decision**: Create `crates/openkor-render/shaders/shadow_depth.wgsl` reusing `Vertex3D` (`36` bytes) and `objects_sb`, with clean bind groups that avoid dynamic-offset mismatches:
  - `@group(0)` `shadow_pass_bgl`: `@binding(0)` dynamic uniform `ShadowPassUniforms { light_view_proj: mat4x4<f32>, params: vec4<f32> }` (`80` bytes: `alpha_ref = 15.0 / 255.0`, `clamp_near_in_vs`, `pad`, `pad`).
  - `@group(1)` (BOTH opaque and cutout variants): dedicated 1-entry `shadow_obj_bgl` (`@binding(0)` read-only `VERTEX` `objects_sb`, **no dynamic offset**; cached `shadow_obj_bg` alongside `objects_sb` in `GpuBuffers` and recreated whenever `objects_sb` grows!). Fixing `objects` at `@group(1)` allows a single `shadow_depth.wgsl` shader module and keeps `@group(0)` + `@group(1)` permanently bound across opaque↔cutout draws.
  - `@group(2)` (cutout variant only): reuse `scene_tex_bgl` (`t_tex0`, `s_tex0`, `t_tex1`, `s_tex1`) directly (`[shadow_pass_bgl, shadow_obj_bgl]` for opaque; `[shadow_pass_bgl, shadow_obj_bgl, scene_tex_bgl]` for cutout) so existing cached `self.tex_bind_groups` bind with zero extra bind-group allocations!
  - **Eager PSO compilation**: Shadow passes always render at `sample_count = 1`; compile all 4 tiny shadow PSOs (`opaque_none`, `opaque_cw`, `cutout_none`, `cutout_cw`) once in `FramePipeline::new` and never rebuild them on `rebuild_for_msaa()` or `resize()`.
  - **Compact `PendingOp` & mid-frame flush recovery**: Keep `PendingOp` variants compact (`BeginShadowCascade { layer: u8, clear: bool, pass_ub_off: u32 }`, `DrawShadow { ... }`, `EndShadowCascade`) to satisfy `clippy::large_enum_variant = "deny"`. Track `active_shadow_cascade: Option<ActiveShadowCascade>` on `RenderEngine`; in `draw_shadow_3d*`, call `ensure_active_shadow_cascade_staged()` **strictly after** both `maybe_flush_for_staging` AND `ensure_tex_bind_group` (which can flush at `MAX_TEX_BIND_GROUPS`). If a mid-frame `flush_internal(false)` fires while a cascade is open, close and submit the open cascade with `StoreOp::Store`, then resume that same layer with **`clear: false` (`LoadOp::Load`)** so partially drawn casters are never wiped! Clear `active_shadow_cascade = None` in `set_shadow_quality`, `present`, `resize`, and `suspend_surface`; in `set_csm_shadow_uniforms`, flush first if `pending_ops` already contains `DrawScene` ops before overwriting `shadow_ub`.

### 4. Texel-Snapped Bounding-Sphere Cascades, Staggered Caching & Coordinate Conventions

- **Decision**: Implement pure-Rust headless CSM math in `crates/openkor-render/src/shadows.rs`:
  - **Quality presets (`ShadowQuality`)**:
    | `ShadowQuality` | Cascades | Resolution | Max Dist | Filter | Staggered Far Cascade |
    |---|---|---|---|---|---|
    | `Off` | 0 | — | 0 m | — | — |
    | `Low` | 2 | `1024²` | `120 m` | 4-tap PCF | Cascade 1 every 2nd frame |
    | `Medium` | 3 | `1024²` | `200 m` | 4-tap PCF | Cascade 2 every 2nd frame |
    | `High` | 3 | `2048²` | `260 m` | 9-tap IGN Poisson | Cascade 2 every 2nd frame |
    | `Ultra` | 4 | `2048²` | `360 m` | 12-tap IGN Poisson | Cascade 3 every 2nd frame |
  - **Practical splits**: `lambda = 0.65` from `near = 0.5 m` to `effective_far = min(preset_max_dist, fog_end * 0.95)`, monotonically clamped.
  - **Exact coordinate conventions**:
    - OpenKOR world is Z-up; `light_dir` points from light toward ground (`z < 0`).
    - Light-view reference up is `(0, 0, 1)`, switching cleanly to `(0, 1, 0)` whenever `abs(light_dir.z) > 0.99` (near-zenith sun).
    - Column-major `light_view_proj` maps world points into clip `x ∈ [-1, 1]`, `y ∈ [-1, 1]`, `z ∈ [0, 1]`; WGSL shadow UV flips Y: `uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)`.
    - Extract 6 world-space orthographic frustum planes (`[Plane; 6]`) from `light_view_proj` matching `openkor-scene::visibility`'s exact inward-normal convention (`normal.dot(p) + d >= -r` for inside, unit-tested).
  - **Rotation-invariant sphere fit & texel snapping**: Fit a bounding sphere `(center, radius)` around each cascade slice's 8 frustum corners, round `radius` up to a `0.25 m` quantum, transform `center` into light-view space, and snap `(cx, cy)` to exact multiples of `texel_world_size = (2.0 * radius) / map_size`.
  - **Staggered far-cascade matrix cache (`CsmCascadeCache`)**: Store `(cached_view_proj, cached_texel_size, last_frame, valid)` per cascade. When a staggered far cascade skips depth rendering on odd frames, upload its **last rendered `cached_view_proj`** into `ShadowUniforms`! Invalidate all cached cascades on camera teleports (`> 25 m`), large camera-forward angle cuts (`prev_fwd.dot(curr_fwd) < 0.5`, e.g., rear-look or camera-mode switch), `is_night` caster flip, `ShadowQuality` change, `reset()`, or world load.

### 5. `is_night`-Driven Sun / Moon Handoff

- **Decision**: Because `build_live_weather_params` (`crates/openkor-app/src/live_game/renderer/mod.rs:2136-2148`) already flips `raw_sun` antipodally whenever `d.z > 0.0`, `weather_out.directional_light.direction.z` is **always `<= 0.0`** both day and night:
  - Use `weather_out.directional_light.direction` directly as the downward `caster_dir` (never double-flipping!).
  - Determine Sun vs. Moon mode strictly from `live_weather.is_night`: `max_strength = if live_weather.is_night { 0.55 } else { 1.0 }`.
  - Apply smooth horizon fade `elev_fade = smoothstep(0.04, 0.18, -caster_dir.z)` and overcast/storm attenuation `weather_fade = 1.0 - 0.55 * live_weather.stillness.clamp(0.0, 1.0)`.
  - Compute `csm_strength = max_strength * elev_fade * weather_fade`; when `csm_strength <= 0.01`, skip all CSM depth passes and upload `csm_enabled = 0`.

### 6. Portal-Free Shadow Traversal (`openkor-scene`), Shadow-Safe LODs, `SemanticMaterial` Fixes & Billboard Alignment

- **Decision**:
  - **Shadow-safe LOD selection (`crates/openkor-scene/src/visibility.rs`)**: Add `select_lod_slot_for_shadow` (or `for_shadow: bool` flag on `select_lod_slot`) that evaluates **both `mode == 0` and `mode == 1`** using **unsigned Euclidean distance `(world_center - lod_cam_pos).length()`** instead of signed camera-forward depth (`dist + q <= 1.0`) — so buildings, bridges, and trees behind the player still cast shadows forward at the right LOD — and returns only `primary_slot` (no dual-LOD `fade_neighbor`).
  - **Portal-free collector (`collect_shadow_casters_with_overrides`)**: Walks all loaded rooms whose conservative world-space caster sphere (aggregating `Mesh`, `VertexGroup`, `FlatFaceChain`, transformed `Instance` child spheres, `ProceduralTree`, and `People` — never dropping instanced buildings or tree groves!) intersects the 6-plane orthographic bounds (`ortho_planes`), evaluates LODs against `lod_cam`, applies `LayeredOverrides`, skips `Portal` recursion, `COMMON` sky dome, and hidden nodes, and deduplicates deterministically via `BTreeSet`.
  - **`SemanticMaterial` shadow/foliage fixes (`crates/openkor-render/src/semantic_material.rs`)**:
    - Enable `SurfaceFlags::CASTS_SHADOW` on `Asphalt` (bridges/overpasses/viaducts), `Dirt`, and `Terrain` (cliffs/mountains/`ter000`/`ter100`), plus **both `CASTS_SHADOW | RECEIVES_SHADOW`** on opaque `Glass`/building facades (`*window*` when `alpha_kind != Some(TextureAlphaKind::SoftTranslucent) && spec.alpha <= 0.01`, since `MaterialSpec::alpha` is retail transparency `1.0 - opacity`).
    - Keep `CASTS_SHADOW` disabled on `IS_SKY`, `IS_DECAL`, `Water`, `Emissive`, and soft-translucent glass/alpha batches.
    - Move `"grass"` (plus `"ter0"`/`"ter1"`) into `Terrain` so flat ground `mat_grass*` and `ter000`/`ter100` classify as `SurfaceClass::Terrain` (preserving full normal-offset bias on grassy hills), while `tree*`, `kust*`, `bush*`, `leaf*`, `vetk*`, `mat_forest*`, `for22`, and exact-stem `"aa2"`/`"aa3"` classify as `Foliage` (`IS_FOLIAGE | CASTS_SHADOW | RECEIVES_SHADOW | DOUBLE_SIDED`).
  - **Cab-view player truck shadow**: In the CSM shadow pass, ignore `VehicleRenderItem::hidden_in_retail_cam` when `item.is_player` is true so the player's tractor casts its real shadow ahead of the trailer even in cab view (while `Pass 5.5` cab interior stays in `ForwardHemi` and never self-shadows).
  - **Light-aligned shadow billboards**: Orient upright `$$TreeGenerator1` (`still == false`) and `$$People` shadow quads facing the horizontal light direction (`right = normalize(cross(light_dir, Z_UP))`) so side-lit trees and pedestrians never collapse to 1-pixel razor shadows; fallen trees (`still == true`) already use 4 crossed planes.
  - **Phantom-tree suppression**: Capture `main_visible_trees: BTreeSet<NodeId>` in Pass 4a; skip any `ProceduralTree` shadow caster whose sphere lies strictly inside the main camera frustum (`view_sphere_clip(...) == FrustumClipFlags::INSIDE`, i.e. `64`, NOT `0` which is `OUTSIDE`!) yet was absent from `main_visible_trees` (portal-culled in main view), while keeping behind/beside-camera trees as active casters.

### 7. Exact Frame Ordering, `TerrainRenderer` Split & `PassProfiler` Aggregation

- **Decision**: Enforce deterministic, single-`ScenePass`, side-effect-free frame ordering in `LiveWorldRenderer::render` so CSM depth passes **never** split `ScenePass` or break main TBDR MSAA/depth `StoreOp::Discard`:
  1. Compute camera, `live_weather`, `csm_strength`, and CSM cascade plan (`CsmCascadeCache`) right after `build_live_weather_params`.
  2. **Pass 4a (CPU-only, BEFORE `engine.clear()`)**: Run `collect_visible_interpolated_with_overrides` across active roots → populates `collected_vis`, `all_seen_rooms`, and `main_visible_trees`.
  3. **`TerrainRenderer` preparation (once per frame, BEFORE CSM & `ScenePass`)**: When `terrain_room_visible || near_plateau`, call `terrain.ensure_gpu_slab(engine)` and `terrain.update_main_camera_foliage(&main_cam_ctx)` (updating `scratch_decal_lists` and `last_solid_trees` strictly once from the main camera; `sync_terrain_solid_trees` still skips during `skip_terrain_solid_trees` warmup). Mirror passes call read-only terrain rendering without touching `last_solid_trees`; `TerrainRenderer::render_shadow_casters` builds light-aligned `ENV/aa` foliage quads into a dedicated `scratch_shadow_decal_lists` using `PlacePlantsConfig { cam_yaw1: main_cam_yaw, cam_yaw2: light_yaw, .. }` with `out_solid_trees: &mut []` (keeping both `last_solid_trees` and `scratch_decal_lists` 100% untouched!).
  4. **CSM Shadow Passes (BEFORE `engine.clear()` and Pass 0.5/1/3)**: Execute `begin_shadow_cascade` .. `end_shadow_cascade` for each cascade scheduled this frame (rooms, terrain + light-aligned foliage, vehicles/trailers/player truck, falling trees, light-aligned `$$TreeGenerator1` & `$$People`), then call `engine.set_csm_shadow_uniforms(&shadow_uniforms)`.
  5. **One Unbroken Main `ScenePass`**: `engine.clear(COLOR_AND_DEPTH)` → Pass 0.5 backdrop → Pass 1 sky dome → Pass 3 storm lightning → Pass 4b terrain (using cached `scratch_decal_lists`) → Pass 4c rooms → Pass 4d marine → Pass 4.5 falling trees → Pass 5 vehicles (with `blobShadows=auto` vehicle decal alpha scale) → Pass 5.1 headlights → Pass 5.1b/5.1c parked & tree blobs (with `blobShadows=auto` tree alpha scale) → Pass 5.2–5.5 cab & mirrors.
- **`PassProfiler`**: Raise `MAX_PROFILED_PASSES` from `16` to `32` in `crates/openkor-render/src/engine/profiler.rs` and aggregate `"ShadowCSM"` in **both** `drain_ready_slots` (summing all `"ShadowCSM"` GPU samples in `parsed` into one entry) and `after_submit` (summing `"ShadowCSM"` CPU spans and merging into any existing `"ShadowCSM"` `PassTimingSample` in `self.last_timings` across mid-frame flushes without double-counting GPU samples).

### 8. `scene_3d.wgsl` Sampling, `Classic` + CSM Compatibility, Mirror Safety & `blobShadows=auto`

- **Decision**:
  - In `scene_3d.wgsl`, evaluate CSM whenever `shadow.shadow_meta.z != 0u`, `eff_mode != 2u` (active in both `ClusteredForward` `eff_mode == 1u` AND `Classic` `eff_mode == 0u`, disabled in truck-local `ForwardHemi` `Pass 5.5` cab interior!), `!is_sky`, and `(mat.flags2.w & SURFACE_RECEIVES_SHADOW) != 0u`.
  - **Order after cutout `discard`**: Perform alpha-test `discard` before shadow PCF/Poisson sampling when possible, OR sample via **`textureSampleCompareLevel(..., 0.0)`** (which requires zero screen derivatives and is 100% valid in non-uniform control flow and after `discard`!).
  - **Mirror-safe cascade selection & blending**: Select the first cascade `c` in `0..cascade_count` whose projected light-space UV lies in `[0.02, 0.98]` and `ndc.z` in `[0.0, 1.0]` (using world-space projection directly — completely independent of `frag_view_z` sign so rear-view mirrors work cleanly!). Let `edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5))`; when `edge > 0.42` and `c + 1 < cascade_count`, verify that `c + 1`'s UV is also inside `[0.01, 0.99]` and `ndc.z ∈ [0.0, 1.0]` before smoothly blending `c` → `c + 1` with `blend = smoothstep(0.42, 0.48, edge)` (reaching `1.0` right at the `0.48` cutoff so transitions never pop). Compute far-distance fade from `length(world_pos - shadow.shadow_cam_pos.xyz)` over `fade_start..fade_end`.
  - **Bias & filtering**: Apply normal-offset bias `n_bias = shadow.shadow_params.z * cascade_texel_size[c] * clamp(1.0 - abs(ndotl_raw), 0.15, 1.0)`, scaled by `shadow.shadow_params.w` (`0.25`) on `IS_FOLIAGE | DOUBLE_SIDED`. Filter with 4-tap PCF (`filter_mode == 0`), 9-tap IGN-rotated Poisson disk (`filter_mode == 1`), or 12-tap IGN-rotated Poisson disk (`filter_mode == 2`). Pass `dir_shadow = mix(1.0, shadow_vis, shadow.shadow_params.x)` into `eval_single_light` for the primary directional light (`d == 0u` in `ClusteredForward`, first `lt == 3u` in `Classic`) so **only** its diffuse term is attenuated while `l.ambient` stays untouched.
  - **`RenderDebugView::ShadowCascades` (`debug_view == 3u`)**: Color-code the selected cascade (`0 = green`, `1 = yellow`, `2 = orange`, `3 = magenta`, outside = dim blue) over scene luminance (`0.72` overlay).
  - **`blobShadows=auto` & `retail_tree_shadow_spec` parity**:
    - Tree blobs (`Pass 5.1c`): multiply alpha by `(1.0 - csm_strength).clamp(0.0, 1.0)` (skip when `<= 0.02`).
    - Vehicle ground decals (`effect_Shadow` & parked cars): multiply alpha by `(1.0 - 0.58 * csm_strength).clamp(0.42, 1.0)` using the `csm_strength` computed in Step 1 (before vehicle snapshots) so both live and parked shadows stay synchronized.
    - Fix `retail_tree_shadow_spec` in `crates/openkor-render/src/world_emitters/vehicles.rs:2359` so `0 | 4 => (false, ...)` (`shadtree0`) and `1 | 2 | 3 | 5 | _ => (true, ...)` (`shadtree1`) matches retail `TreeRender.cpp`.

### 9. `ShadowQuality` in `openkor.ini`, `UiAction::SetOpenKorGraphics`, Graphics UI & CLI `--shadows`

- **Decision**:
  - Add `ShadowQuality { Off, Low, Medium, High, Ultra }` to `openkor-ui` and `openkor-render`.
  - Add `shadows: ShadowQuality` directly into `OpenKorSettings` (`openkor.ini` `[GRAPHICS] shadows`), `CliOverrides`, and **`UiAction::SetOpenKorGraphics`** (preserving atomic preset updates — no fragmented separate action).
  - In `parse_openkor_ini`, default `shadows` from the parsed `preset` (`Classic`/`Custom` → `Off`, `Low` → `Low`, `Medium` → `Medium`, `High` → `High`, `Ultra` → `Ultra`) before applying an explicit `shadows=` key, so existing pre-Phase-4 `openkor.ini` files upgrade cleanly!
  - Insert `"Тени"` row into `graphics_panel.rs` (`GFX_ROW_COUNT`: `10 → 11`) right after `"Освещение"`.
  - Add optional non-destructive `--shadows <off|low|medium|high|ultra>` CLI flag in `crates/openkor-app/src/bin/openkor.rs` (matching `--msaa`, `--render-scale`, `--no-lod`) for deterministic headless/automated shadow verification.

## Risks / Trade-offs

- **[Risk] Shadow pass CPU/GPU cost on dense city rooms (`ap`, `bd`, `ba`) on Android Vulkan** → **Mitigation**: Reuse GPU-resident `StaticBufferId` slabs (`draw_shadow_3d_static`) and cached `tex_bind_groups`, skip non-shadow-casters early, cap `Low` preset to `2` cascades (`1024²`, `120 m`) with staggered cascade 1, and monitor aggregated `"ShadowCSM"` timings in `PassProfiler`.
- **[Risk] Shadow acne vs. peter-panning on sloped hills, bridges, and thin forest walls** → **Mitigation**: Clean road normals (Phase 3), flat ground grass kept out of `IS_FOLIAGE`, texel-scaled normal-offset bias + hardware slope-scale depth bias, clamped to `0.25×` only on genuine `IS_FOLIAGE`/`DOUBLE_SIDED` surfaces, verified with offscreen GPU tests.
- **[Risk] Mid-frame `RenderEngine::flush()` during an active cascade** → **Mitigation**: `active_shadow_cascade` tracking flushes open layers with `StoreOp::Store` and resumes with `LoadOp::Load` + re-staged `ShadowPassUniforms`.
- **[Risk] Stale cascade matrices after teleport (`F11`, `911`, save load) or `ShadowQuality` change** → **Mitigation**: Invalidate `CsmCascadeCache` on jumps `> 25 m`, `is_night` flip, `ShadowQuality` change, `reset()`, or world load.
