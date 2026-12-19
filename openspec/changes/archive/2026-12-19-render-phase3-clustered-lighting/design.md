# Design: Render Phase 3 — Reworked Per-Pixel Lighting (Clustered Forward+)

## Context

See [proposal.md](proposal.md) for motivation and scope. Phase 2 established linear HDR rendering (`Rgba16Float` `scene_hdr` → `ResolveLinear` → `scene_ldr`), 36-byte `Vertex3D`, `SemanticMaterial` + `SurfaceFlags`, immutable per-frame `SceneOverrides` (`PreparedRenderFrame`), modular WGSL shaders (`crates/openkor-render/shaders/`), `FrameTargets` / `FramePipeline` / `PassProfiler`, and three stage-split bind groups with placeholder `@group(0) @binding(2) cluster_data: array<u32>`.

Phase 3 activates Clustered Forward+ on top of that foundation while preserving every OpenKOR architectural invariant:
- `#![forbid(unsafe_code)]` across all 17 non-Android crates (`crates/openkor-scene`, `openkor-render`, `openkor-ui`, `openkor-app`).
- Strict acyclic crate DAG (headless `openkor-scene` and `openkor-ui` remain free of `wgpu`/`winit`/audio dependencies).
- Deterministic ordering (`BTreeMap`/`BTreeSet`, fixed-stride non-atomic cluster slices, bit-exact `openkor-oracle` invariance).
- 4-OS portability across Windows (DX12/Vulkan), Linux (Vulkan), macOS (Metal), and Android (Vulkan 1.1 mobile floor: `<= 128` compute invocations/workgroup, `<= 2` SSBOs/shader stage, zero depth prepass, unbroken TBDR `ScenePass`es).

## Goals / Non-Goals

**Goals:**
- Lift the 8-light-per-object ceiling across main view, terrain, marine, vehicles, transparents, water, and rear-view mirrors via an analytical 3D frustum-cluster WGSL compute pass requiring zero depth prepass.
- Preserve single-`ScenePass` TBDR `StoreOp::Discard` by hoisting all clustered compute culls for a flush before the `ScenePass`es start, while surviving implicit mid-frame `flush()` cleanly.
- Reduce CPU/staging overhead in Clustered mode by skipping per-draw `state.lights` copies and per-mesh `choose_top_lights` sorting.
- Fix retail lighting blindness: promote `global_pass == false` non-sky lamps, collect offscreen lamps whose radii intersect each view's frustum, add hemisphere ambient + downward storm lightning pulses, replace the floating 30 m overhead headlight hack (and Layer 1 road headlight decals) with socket-origin `BeamShape` headlights + brake/reverse/siren lights, add spherical-crown foliage normals + soft wrap diffuse, and light the 3D cabin interior from nearby world lamps transformed into `CABINES.B3D` (`cam_origin`) space.
- Keep `Classic` as a zero-overhead preset toggle inside the single unified `FramePipeline`.
- Surface `LightClusterHeatmap` and `LinearDepth` debug views in `F11` (`dev_menu` Tab 5) and `"LightCull"` timings in `PassProfiler`.

**Non-Goals:**
- Shadow mapping (CSM, spotlight shadow atlas, PCF/Poisson) — Phase 4.
- Depth/Normal prepass, depth resolve, environment cubemap probes, rain puddles, SSR — Phase 5.
- HDR Bloom, GTAO, volumetric shafts, FXAA — Phase 6.
- GPU instancing or PBR sidecar textures — Phase 7.

## Decisions

### Decision 1: Analytical `16 × 8 × 24` Cluster Grid, Fixed-Stride Non-Atomic SSBO, Pre-Pass Compute Hoisting & Mid-Frame Flush Safety

- **Choice**:
  - Grid dimensions: `CLUSTER_X = 16`, `CLUSTER_Y = 8`, `CLUSTER_Z = 24` (`3,072` clusters).
  - Compute workgroup size: `@workgroup_size(4, 4, 4)` = `64` threads/workgroup (`4 × 2 × 6 = 48` workgroups per view, zero wasted threads, zero `var<workgroup>` shared memory, strictly `<= 128` and matching 32/64-wide GPU wave sizes on Apple Silicon, desktop, and Adreno/Mali/Xclipse).
  - Fixed-stride cluster layout in `@group(0) @binding(2) cluster_data: array<u32>`: each cluster occupies `CLUSTER_STRIDE_WORDS = 64` `u32`s (`word[0] = light_count <= 63`, `words[1..=count] = local light indices`). Each cluster view slot occupies `3,072 × 64 × 4 = 786,432 B` (`768 KiB`).
  - Support up to `MAX_CLUSTERED_VIEWS_PER_FLUSH = 8` view slots per flush (`8 × 768 KiB = 6.0 MiB`, lazy-allocated at the exact `6_291_456`-byte size on first clustered view; Classic mode keeps the tiny 16-byte placeholder buffer). Per-view `CullParams` (`<= 256 B`) live in a dynamic-offset staging arena (`staging.cull_uniforms` / `buffers.cull_ub`). Rebuild `self.buffers.frame_bg` whenever `cluster_data_sb` grows (`cluster_data_grew = true`), and rebuild `compute_bg` whenever `cull_ub`, `lights_sb`, or `cluster_data_sb` grows. If a 9th clustered view is requested in one flush, `RenderEngine` auto-flushes first.
  - **Pre-Pass Compute Hoisting**: when `RenderEngine::flush()` encodes `PendingOp`s, ensure `lights_sb` + `cluster_data_sb` + `cull_ub` + `compute_bg` are uploaded/created whenever `PendingOp::CullClusteredView` is present (not gated solely on `!staging.frame_uniforms.is_empty()`), and encode all `CullClusteredView` dispatches in one compute pass (instrumented as `"LightCull"` via a new `PassProfiler::compute_timestamp_writes` helper) **before** any `ScenePass` begins. Skip orphaned culls only if zero scene draws exist in the flush.
  - **Mid-Frame Flush Recovery (`ActiveLightingView`)**: `RenderEngine::flush()` can fire implicitly mid-view (from `maybe_flush_for_staging`, `ensure_tex_bind_group`, texture upload, or `capture_glass_refraction`). Therefore `RenderEngine` retains a CPU-side `ActiveLightingView` enum (`Clustered { .. }` or `ForwardHemi { .. }`) holding the open view's camera/projection params (for `Clustered`), `hemi_up`, `ground_ambient`, and directional + local `LightDesc` slices. Immediately after `self.staging.clear()` inside `flush_internal`, if `active_lighting_view.is_some()`, reset `clustered_view_slots = 0`, re-stage its directional + local lights into `staging.lights`, refresh its offsets, and (for `Clustered`) reserve slot `0` and re-queue `PendingOp::CullClusteredView` for the remainder of the view. `end_clustered_view()` / `end_forward_hemi_view()` clear `active_lighting_view` (wrapped in an error-safe closure/scope guard so early `?` returns never leak an open view; `present()` also clears it as a safety net).
  - **Zero Per-Draw Light Bloat**: while `active_lighting_view` is open (and matches the draw's `view_matrix`), `prepare_3d_draw` skips copying per-draw `state.lights` into `staging.lights` (`light_count = 0`) — **except** for draws flagged with `SurfaceFlags::IS_SKY`, which still copy their own `state.lights` (e.g. `sky_lamp`/`sky_lamp1`) so sky lighting stays intact even inside an active clustered view. In Clustered mode, `LiveWorldRenderer` passes `&[]` `extra_lights` into `compile_scene_draws` / emitters (and in `Pass 5.5` under `ForwardHemi`), saving hundreds of per-mesh `choose_top_lights` sorts and ~384 KiB/frame of staging traffic.
- **Rationale**:
  - **Zero `ScenePass` splits**: Main world, transparents, side mirrors (`Pass 5.25b`), 3D cab (`Pass 5.5`), and top mirror (`Pass 6`) remain in ONE unbroken TBDR `ScenePass` with full MSAA `StoreOp::Discard` and zero MSAA seed blits.
  - **Zero atomics & 100% determinism**: every compute thread writes exclusively to its own `64`-word cluster slice in ascending light-index order, guaranteeing byte-identical readbacks across runs and GPU vendors.
  - **Vulkan 1.1 SSBO budget**: Compute uses a dedicated `COMPUTE`-only `@group(0)` (`cull_params` uniform + `lights` `read` SSBO + `cluster_data` `read_write` SSBO = 2 SSBOs); Fragment uses `@group(0)` (`lights` `read` + `cluster_data` `read` = 2 SSBOs); Vertex uses `@group(2)` (`objects` `read` = 1 SSBO).
- **Alternatives considered**:
  - *Global atomic light-index list*: requires an atomic counter reset pass, introduces non-deterministic light order across threads, and risks index-list overflow on dense scenes.
  - *Interleaved compute passes mid-flush*: would split the single TBDR `ScenePass` before every mirror subview, triggering expensive MSAA tile stores and reseeds on mobile GPUs.

### Decision 2: Mirror-Safe, Portal-Safe & Overhang-Safe Frustum Cluster Math

- **Choice**:
  - In `begin_clustered_view`, run `clamp_pixel_viewport` on the view's `pixel_viewport` and fold any non-identity `clip_remap = [sx, sy, ox, oy]` directly into the cull projection's `(proj_00, proj_11, proj_20, proj_21)` (matching `scene_3d.wgsl`'s `clip.x * vp_remap.x + clip.w * vp_remap.z`, `clip.y * vp_remap.y + clip.w * vp_remap.w`) so overhanging side-mirror viewports align pixel-for-pixel with clusters.
  - Index clusters in `scene_3d.wgsl` from `@builtin(position).xy` normalized against `frame.cluster_view_rect` (`(vx, vy, vw, vh)` — the clamped clustered view rect, invariant across narrowed portal sub-viewports!) and linear camera depth `view_z` (positive forward in D3D7 LH view space, computed cheaply from `VsOut` or the Z-row dot product `dot(vec4(world_pos, 1.0), vec4(view[0].z, view[1].z, view[2].z, view[3].z))` rather than a full `mat4 * vec4`).
  - Exponential Z slice: `slice_z = clamp(u32(floor(log(max(view_z, z_near)) * scale + bias)), 0u, 23u)` where `z_near = max(near_z, 0.05)` (accommodating `build_mirror_camera`'s `near_z = 0.20` without clamping), `scale = 24.0 / log(z_far / z_near)`, `bias = -log(z_near) * scale`.
  - In `light_cull.wgsl`, explicitly preserve top-down pixel Y vs up-pointing NDC Y:
    - `ndc_x_0 = (f32(tile_x) / 16.0) * 2.0 - 1.0`, `ndc_x_1 = (f32(tile_x + 1u) / 16.0) * 2.0 - 1.0`
    - `ndc_y_top = 1.0 - (f32(tile_y) / 8.0) * 2.0`, `ndc_y_bot = 1.0 - (f32(tile_y + 1u) / 8.0) * 2.0`
    - Derive view-space tile frustum slopes directly from `(proj_00, proj_11, proj_20, proj_21)`:
      - `rx_a = (ndc_x_0 - proj_20) / proj_00`, `rx_b = (ndc_x_1 - proj_20) / proj_00` → `min(rx_a, rx_b)` / `max(rx_a, rx_b)` (handles negative `proj_00` in rear-view mirrors automatically!)
      - `ry_a = (ndc_y_bot - proj_21) / proj_11`, `ry_b = (ndc_y_top - proj_21) / proj_11` → `min(ry_a, ry_b)` / `max(ry_a, ry_b)`
    - Build exact tight view-space AABB `[aabb_min, aabb_max]` over `[z_min, z_max]`.
  - **Sphere-AABB & Exact Apex-Safe Spot Cone Test**:
    - For every local light (`Point` and `Spot`): test squared distance from view-space `l_pos_vs` to `[aabb_min, aabb_max]` against `range * range`.
    - Additionally for `Spot` lights with `cos_half_phi > 1e-4`: compute cluster bounding sphere `(c = 0.5 * (aabb_min + aabb_max), r = length(0.5 * (aabb_max - aabb_min)))`, transform `spot_dir` into view space (`dir`), and let `v = c - l_pos_vs`, `v1 = dot(v, dir)`, `sin_phi = sqrt(max(1.0 - cos_phi * cos_phi, 0.0))`, `d_closest = cos_phi * sqrt(max(dot(v, v) - v1 * v1, 0.0)) - v1 * sin_phi`; cull if `d_closest > r || v1 < -r || v1 > range + r`. Skip cone test when `cos_half_phi <= 1e-4` (wide `>= 90°` cones rely on sphere-AABB).
  - **In-World Planar Mirror Portal Safety**: in `prepare_3d_draw`, if `ActiveLightingView::Clustered` is open but `state.view_matrix != active_clustered_view.view_matrix` (e.g., an in-world planar mirror portal where `mirror_parity` differs from root view), fall back to `ForwardHemi` (`lighting_mode = 2`) referencing the active clustered view's already-staged directional lights (`dir_light_offset..+dir_light_count`, `local_light_count = 0`) + hemisphere ambient — zero extra staging, full directional + hemisphere illumination, and zero cluster-grid mismatch.
  - **Mirror Subview Pass Ordering**: in `render_mirror_subview`, call `begin_clustered_view` **after** rendering the mirrored sky dome and **before** `terrain.render` / rooms / vehicles, wrapped in an error-safe closure calling `end_clustered_view`.

### Decision 3: Three Unified `LightingMode` Paths in `scene_3d.wgsl` (`Classic`, `ClusteredForward`, `ForwardHemi`) & `CABINES.B3D` Origin

- **Choice**:
  - Pack `lighting_mode` (`u8`) and `debug_view` (`u8`) into `FrameUniforms::frame_flags.w`, and extend `FrameUniforms` from `544 B` to `624 B` (fitting inside the existing `768 B` 256-byte-aligned dynamic uniform stride) with:
    - `ground_ambient: vec4<f32>` (nadir linear RGB)
    - `hemi_up: vec4<f32>` (world-up direction in the pass's shading space)
    - `cluster_view_rect: vec4<f32>`
    - `cluster_z_params: vec4<f32>` (`z_near, z_far, scale, bias`)
    - `cluster_meta: vec4<u32>` (`cluster_base_word, dir_light_offset, dir_light_count, local_light_offset`)
  - Three modes in `scene_3d.wgsl`:
    - `0 = Classic`: per-object `lights[obj.light_offset..+min(count, 8)]`, flat `frame.ambient_color`, retail attenuation — bit-faithful `Classic` preset and legacy unit-test parity.
    - `1 = ClusteredForward`: Z-up hemisphere ambient (`mix(ground_ambient, ambient_color, dot(N, hemi_up) * 0.5 + 0.5)`), global directional lights `[dir_light_offset..+dir_light_count]`, and clustered local lights from `cluster_data[cluster_base_word + cluster_idx * 64]` indexing `lights[local_light_offset + idx]` with smooth `(1 - (d/R)^2)^2` range windowing.
    - `2 = ForwardHemi`: Z-up hemisphere ambient (using `hemi_up = truck_inv_rot * (0,0,1)`) + view-scoped global directional lights `[dir_light_offset..+dir_light_count]` + up to `16` view-scoped local lights `[local_light_offset..+min(cluster_meta.x, 16)]` with smooth range windowing. Entered via `RenderEngine::begin_forward_hemi_view(hemi_up, ground_ambient, dir_lights, local_lights)` / `end_forward_hemi_view()` (unified into `ActiveLightingView` for automatic mid-frame flush recovery) so `Draw3DState::lights` stays at `MAX_SHADER_LIGHTS = 8` (zero `+640 B` struct bloat!) while `Pass 5.5` (3D cabin in truck-local `cab_cam` space) receives world-aligned hemisphere ambient, directional sun/moon + storm lightning, and up to 16 nearest transformed streetlamps/headlights/sirens without wasting a 3,072-cluster compute dispatch on ~10 interior meshes.
  - **`CABINES.B3D` Exact Origin (`Pass 5.5`)**: retail `CABINES.B3D` geometry is centered at the driver's eye rest offset `cam_origin` (`player_view.camera_origin_604()`), NOT the truck body origin. Store `cam_origin: Vec3` on `CabRenderInfo` and transform world local light positions into cab-model space via `p_cab = p_world.transform_point(&cab.truck_inv_rot) - cab.cam_origin` and directions via `d_cab = d_world.transform_dir(&cab.truck_inv_rot)` (including both `cab_sun` and active storm lightning direction).
  - **`IS_SKY` & Heatmap Safety**: stamp `SurfaceFlags::IS_SKY` inside `SceneSubmitter` when `FrameRenderParams::is_sky_pass` is true (and support `is_sky` in `materials.ini`). In `scene_3d.wgsl`, check `(mat.flags2.w & SURFACE_IS_SKY) != 0u` directly so sky draws always evaluate Classic lighting/ambient using their copied `state.lights` even if submitted while a clustered view is active (preserving `FrameUniforms` deduplication). In `LightClusterHeatmap` (`debug_view == 1u`), guard all `cluster_data[...]` reads strictly behind `lighting_mode == 1u` so non-clustered draws (`Classic`, `ForwardHemi`, `IS_SKY`, `is_rhw`) never read out-of-bounds on the 16-byte placeholder buffer (displaying a neutral tint or per-object light count instead).

### Decision 4: Per-Cluster `OffscreenLamps` Index & Local-Subtree Lamp Promotion (`openkor-scene`)

- **Choice**:
  - Add `has_light_in_subtree: bool` on `SceneNode`, initialized in `insert_node`, propagated upward in `attach_child` / `append_child`, and recomputed to a fixed point via `SceneGraph::recompute_has_light_in_subtree(&mut self)` at the end of `resolve_links` and `unmount_cluster` (covering multi-hop `Instance -> Group -> Instance -> Light` chains and stale detach/unmount cleanup).
  - Expose read-only `collect_cluster_lights_in_frustum(graph, overrides, exclude_clusters, camera, max_dist, pose_alpha) -> Vec<SceneLightDesc>` in `crates/openkor-scene/src/visibility.rs`:
    - Iterates mounted alive clusters in deterministic `ClusterId` order, applying `exclude_clusters` **only** to the outer cluster-root loop (skipping `COMMON`, `TRUCKS`, `CABINES` roots so `sky_lamp*`, `sun_lamp`, `moon_lamp`, and vehicle prototype lamps never leak, while still allowing recursive traversal to follow `Instance -> target_node` into excluded prototype clusters when an instanced streetlamp resides in `COMMON`).
    - Walks each cluster's root nodes descending **only** into branches where `has_light_in_subtree == true`, respecting `LayeredOverrides` (`hidden`, `Switch` / `ILLUM_LEVEL_*` / `refer_*`, `Instance.switch_overrides`, `TransformGroup.world_node`, `VertexGroup2.world_node`, `Matrix` modes, `Light` enabled/alpha/rgb). For `Lod` nodes, descends into the highest-detail slot (never calling screen-projected `select_lod_slot`, which rejects `mode == 1` nodes behind the camera!).
    - Collects every enabled `Point` and `Spot` `SceneNodeKind::Light` (both `global_pass == true` AND `global_pass == false` — lifting retail's lexical lamp trap!).
    - **Finite Linear-Only Range**: retail `atten_range(0.0)` returns `DIR_LIGHT_RANGE` (`10_000.0 m`). For local `Point`/`Spot` lights in `collect_cluster_lights_in_frustum`, when `att2 <= 1e-9 && att1 > 1e-6`, compute finite effective range `((16.0 - att0) / att1).clamp(4.0, 200.0)`, and cap all local cluster-lamp cull radii to `<= 250.0 m` so no single lamp floods all 3,072 clusters.
    - Tests world sphere `BoundingSphere::new(desc.position, desc.range)` against `cam_mvp = camera.view_mat.mul_mat(&camera.proj_mat)` via `view_sphere_clip` (within `max_dist` of `camera_world_pos`).
    - Deduplicates deterministically via a `BTreeSet<(NodeId, [i32; 3])>` (quantized world position in centimeters).
  - **Per-View Collection**: `LiveWorldRenderer` runs `collect_cluster_lights_in_frustum` for `main_cam` AND for each active `mirror_cam` (O(lamps) visits ~10–150 nodes, `< 0.05 ms`), so streetlamps behind the truck illuminate rear-view mirrors accurately without polluting the forward frustum's 512-light budget.

### Decision 5: Reworked Vehicle `BeamShape`, Hemisphere Ambient, Storm Lightning, and Lit Foliage

- **Vehicle Lights (`BeamShape`)**:
  - Add `pub grazing_lift: f32` (default `0.0`) on `openkor_render::LightDesc` and pack it into `GpuLight::spot_params.w` (previously unused padding — zero GPU struct size increase and zero churn in headless `openkor-scene`!).
  - Always extract `stop_lamp_locals[0..2]` and `rev_lamp_locals[0..2]` from `CarTypeRecord` in `passes.rs` regardless of `glare_weather` (leaving only `rear_siren_lamps` glare billboards gated on `glare_weather`), and store `taillights_on: bool` (`ds.sync_lights_night != 0`) on `VehicleRenderItem`.
  - Under `ClusteredForward`, `VehicleVisuals::build_world_vehicle_lights_clustered` returns `Vec<LightDesc>` emitting:
    - **Headlights**: 1 forward `Spot` per intact socket (`headlight_left`, `headlight_right`, offset `+0.15 m` forward along vehicle axis), low beam (`range = 75 m`, pitch `-0.085`, inner `16°`/outer `34°`, `grazing_lift = 0.42`) or high beam (`range = 145 m`, pitch `-0.035`, inner `12°`/outer `28°`, `grazing_lift = 0.42`).
    - **Brake & Tail lights**: rear-facing wide `Spot` (`range = 10 m`, warm red, `grazing_lift = 0.25`) from active `stop_lamp_locals` when `brakes_on` (plus subtle `4.5 m` low-intensity night taillight pool when `taillights_on && !brakes_on` for nearby vehicles).
    - **Reverse lights**: rear-facing `Spot` (`range = 14 m`, warm white, `grazing_lift = 0.25`) from active `rev_lamp_locals` when `reversing`.
    - **Police Siren Beacons**: existing rotating `cl1`/`cl2` red/blue spotlights tagged with `grazing_lift = 0.28`.
  - Under `ClusteredForward`, disable Layer 1 additive `road_headlight_beams` decals (`passes.rs`) to avoid double-brightening and harsh 15.5 m cutoffs over socket-origin `BeamShape` beams (preserving Layer 2 lens glares and Layer 3 volumetric cones). Under `Classic`, retain retail overhead spotlights and Layer 1 road decals.
- **Hemisphere Ambient & Storm Lightning**:
  - Derive linear `sky_ambient` from weather `env_amb_rgb` softly tinted by `sky_color_rgb`, and linear `ground_ambient` as earthy bounce (`~0.52×` of `env_amb_rgb` with a subtle dark-scene floor so shadowed olive/dark truck sides retain readable form without washing out night contrast).
  - When `weather_out.lightning_flash_active` or an active `LightningBoltFx` is in its initial flash phase (`age < 0.22 s`), inject a brief, decaying cool-blue-white directional lightning light whose direction points **downward** (`z < 0`, matching `sun_dir` convention where shader computes `l_vec = -dir`) into the global directional list.
- **Foliage Normals, `color_vertex` & Wrap Diffuse**:
  - In `crates/openkor-scene/src/draw_compile/sprites.rs`, compute spherical-crown normals on `$$TreeGenerator1` canopy vertices (`normalize(mix(normalize(pos - crown_center), (0, 0, 1), 0.45))`) and radial outward normals on trunk vertices.
  - Add `DrawCompileOptions::lit_procedural_trees: bool` (default `false` for Classic/tests; `true` under Clustered Forward+): when `true`, set **both** `mat_state.lighting_enable = true` AND `mat_state.color_vertex = true` with neutral grayscale vertical-AO vertex colors `[1.0, 0.84, 0.66]`.
  - In `crates/openkor-render/src/scene_submit.rs`, wire `color_vertex: batch.material.color_vertex`, `diff_mat_src: u32::from(batch.material.color_vertex)`, `amb_mat_src: u32::from(batch.material.color_vertex)` (non-tree lit batches keep `color_vertex == false`, zero regression).
  - Add `SurfaceFlags::IS_FOLIAGE = 1 << 9` and `SurfaceFlags::IS_SKY = 1 << 10` in `semantic_material.rs`, setting `IS_FOLIAGE` automatically in `classify_retail_material` for `SurfaceClass::Foliage` and supporting `is_foliage` in `materials.ini`. In `scene_3d.wgsl`, `IS_FOLIAGE` surfaces evaluate soft wrap diffuse `clamp((dot(N, L) + 0.5) / 1.5, 0.0, 1.0)` under Clustered Forward+.

### Decision 6: Settings & `F11` Debug Views (`openkor-ui`, `openkor-render`, `openkor-app`)

- Add `clustered_lighting: bool` to `OpenKorSettings` (`openkor.ini` `[GRAPHICS] clustered_lighting=<0|1>`) and `UiAction::SetOpenKorGraphics`:
  - `Classic` preset -> `clustered_lighting = false`.
  - `Low` / `Medium` / `High` / `Ultra` presets -> `clustered_lighting = true`.
  - Add `"Освещение"` (`Классика` / `Кластерное`) row to the unified Graphics Settings screen (`GFX_ROW_COUNT: 9 -> 10`); toggling manually sets `preset = GraphicsPreset::Custom`.
- Add decoupled 3-variant `RenderDebugView` enums (`Off`, `LightClusterHeatmap`, `LinearDepth`) in `openkor-ui` (`DevMenuState`, transient — never saved to INI) and `openkor-render` (mapped cleanly in `openkor-app`, preserving strict headless layering).
- In `dev_menu` Tab 5 right column, tighten vertical spacing (`r_fps` at `cy + 60, h = 24`, `HudGap` at `cy + 88`/`104`, `HudScale` at `cy + 124`/`140`) to place `"Отладка рендера: Выкл / Кластеры / Глубина"` cleanly at `cy + 162..186` (`h = 24`), preserving `box_y = cy + 216.0` at both `440 px` and `540 px` panel heights. Track `last_active_lights_count: u32` separately from `last_lights: Vec<DevLightInspectRow>` (keeping `last_lights` capped at `<= 32` rows to avoid cloning 512 inspector rows/frame into `HudSnapshot`) so `F11` Tab 5 shows the true full clustered light count at zero allocation cost.

### Decision 7: Vulkan 1.1 Compute Limit Validation (`engine/init.rs`)

- Explicitly validate and request Vulkan-1.1-safe compute limits in `engine/init.rs` (clamped via `or_worse_values_from(&adapter_limits)`):
  - Validate `adapter_limits.max_compute_invocations_per_workgroup >= 64`, `max_compute_workgroup_size_x >= 4`, `y >= 4`, `z >= 4`, `max_compute_workgroups_per_dimension >= 64`, `max_storage_buffers_per_shader_stage >= 2`, `max_storage_buffer_binding_size >= 6_291_456`.
  - Set `base_limits.max_compute_invocations_per_workgroup = 128`, `max_compute_workgroup_size_x = 128`, `y = 128`, `z = 64`, `max_compute_workgroup_storage_size = 0`.
  - Leave `base_limits.max_storage_buffer_binding_size` at `downlevel_defaults()` (`128 MiB`, clamped via `.or_worse_values_from(&adapter_limits)`) — never artificially lowering it to `6 MiB` — so `objects_sb`/`lights_sb` under `MAX_STAGING_BYTES_PER_FLUSH = 16 MiB` never trip device binding limits, while allocating `cluster_data_sb` at the exact `6_291_456` bytes (`8 × 768 KiB`).
  - Keep `max_storage_textures_* = 0`.
  - Adapters failing these minimums return `Err(RenderError::DeviceRequest(_))` so `request_adapter_and_device` falls back cleanly to software adapter (consistent with Phase 2's SSBO check).

## Risks / Trade-offs

- **[Risk] Bright or over-lit scenes when promoting previously trapped `global_pass == false` retail lamps** → **Mitigation**: Smooth quadratic range windowing `(1 - (d/R)^2)^2`, finite linear-only range derivation capped at `<= 250 m`, exact `ILLUM_LEVEL_*` switch gating, exclusion of `COMMON`/`TRUCKS`/`CABINES` roots, and deterministic 512-light per-view cap sorted by distance/priority.
- **[Risk] Mid-frame `flush()` inside an active clustered or `ForwardHemi` view invalidating offsets** → **Mitigation**: Retain CPU `ActiveLightingView` on `RenderEngine` and auto-re-stage lights (and re-queue `CullClusteredView` into slot `0` for `Clustered`) after `staging.clear()`, plus `cluster_data_grew` `frame_bg` and `compute_bg` rebuilds.
- **[Risk] Rear-view mirror negative `proj[0][0]`, overhanging viewports (`vp_remap`), or in-world planar mirror portals misaligning clusters** → **Mitigation**: `min`/`max` corner slopes with `vp_remap` folded into cull `proj`, `z_near = max(near_z, 0.05)`, and automatic `ForwardHemi` directional+hemisphere fallback when `state.view_matrix != active_clustered_view.view_matrix`.
- **[Risk] Adapters failing compute or 6 MiB SSBO limits** → **Mitigation**: Strict `4×4×4 = 64 <= 128` workgroups, `<= 2` SSBOs, zero atomics, zero workgroup shared memory, and explicit `adapter_limits` validation triggering software-adapter fallback rather than panicking.
- **[Risk] `Pass 5.5` 3D cab receiving exterior player headlight self-glare or shifted lamp positions** → **Mitigation**: Exclude player headlights from `Pass 5.5` local lights and transform remaining world lamps via `p_world.transform_point(&cab.truck_inv_rot) - cab.cam_origin`.

## Migration Plan

1. No save-format (`.pl1`), replay (`.tr`), or `TRUCK.INI` migration needed.
2. Existing `openkor.ini` files without `clustered_lighting` infer the default from their saved `preset` (`false` for `Classic` or legacy `Custom`, `true` for `Low`/`Medium`/`High`/`Ultra`).
3. Record intentional visual upgrades (`DEV-034`: GPU Clustered Forward+ lighting, global/offscreen lamps, hemisphere ambient, socket-origin headlight `BeamShape`, brake/reverse road lights, procedural foliage wrap lighting, cab-space local lights) in `docs/DEVIATIONS.md`.
