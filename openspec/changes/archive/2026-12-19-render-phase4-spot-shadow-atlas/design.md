# Design: Phase 4.2 — Headlight & Spotlight Shadow Atlas + Transparent Reception

## Context

See `proposal.md` for motivation. Phase 4.1 (`render-phase4-csm-shadows`, archived) established:
- Read-only shadow caster traversal in `openkor-scene` (`collect_shadow_casters_with_room_bounds`, `collect_subtree_shadow_casters_with_overrides`) accepting arbitrary `[Plane; 6]` inward-normal frustum planes and `O(1)` cached `room_caster_spheres`.
- `@group(0)` bindings `0..=5` (`FrameUniforms`, `lights` SSBO, `cluster_data` SSBO, `ShadowUniforms`, `t_csm_shadow`, `s_shadow_cmp`) — strictly `<= 2` SSBOs/stage.
- Depth-only `shadow_depth.wgsl` PSOs (`opaque_none`, `opaque_cw`, `cutout_none`, `cutout_cw`) at `sample_count = 1`, `Depth32Float`, `CompareFunc::LessEqual` (standard `[0..1]` depth in shadow passes, independent of main Reversed-Z).
- `GpuLight` (`96` bytes in `common_lights.wgsl`) with unused `pos_dir.w`, `diffuse.w`, and `ambient.w` fields.
- `LiveWorldRenderer::render_inner` currently runs Pass 4a → terrain prep → CSM shadow passes → `engine.clear()` → Pass 0.5/1 → Pass 2 (CPU light gathering + `begin_clustered_view`) → Pass 3..6.

## Goals / Non-Goals

**Goals:**
- Render real-time shadows for player headlights, nearby AI headlights, and static B3D street/building spotlights inside a single shared `Depth32Float` `texture_depth_2d` atlas while keeping `<= 2` SSBOs/stage and `<= 16 KiB` UBOs for Vulkan 1.1 mobile compliance.
- Prevent slot popping via deterministic priority hysteresis + smooth `shadow_strength` fade, and eliminate wasted GPU work via static spotlight caching with incremental per-tile depth clears.
- Enable directional and spotlight shadow reception on translucent `Glass`, and directional CSM sky-reflection / brightness attenuation on `IS_WATER` (rivers, lakes, `MarineRenderer` sea) under bridges and trees.
- Provide a clear `F11` `ShadowAtlas` linearized depth preview overlay on `scene_ldr`.
- Preserve 100% pure Rust (`#![forbid(unsafe_code)]`), zero `openkor-scene` API churn, 4-OS portability, single-`ScenePass` TBDR `StoreOp::Discard`, and bit-exact Oracle invariance.

**Non-Goals:**
- Omnidirectional point-light cubemap shadows (only `LightType::Spot` casts atlas shadows).
- Separate INI keys for spot shadows (controlled cleanly by existing `[GRAPHICS] shadows=` and `--shadows`).
- Phase 5–7 reflections/cubemaps/SSR/prepass/instancing.

## Decisions

### 1. Atlas Geometry & `ShadowQuality` Slot Scaling
- Use uniform square `512×512` tiles (halved proportionally only if `adapter.max_texture_dimension_2d < 2048`):
  - `Off`: disabled (`0` slots; `1×1` pass-cleared `Depth32Float` dummy bound at `@binding(6)`).
  - `Low`: `512×512` (`1×1` grid = `1` slot, `1 MiB` VRAM) — reserved strictly for player merged headlights.
  - `Medium`: `1024×1024` (`2×2` grid = `4` slots, `4 MiB` VRAM).
  - `High`: `2048×1024` (`4×2` grid = `8` slots, `8 MiB` VRAM).
  - `Ultra`: `2048×2048` (`4×4` grid = `16` slots, `16 MiB` VRAM).
- **Rationale**: Uniform square tiles ensure consistent texel density, zero aspect distortion for symmetric perspective spot frustums, half the VRAM of `2048²` on `High`, and simple integer grid math `(col = slot % cols, row = slot / cols)`.
- **Alternative considered**: Variable-sized quadtree/bin-packed atlas (`1024²` + `512²` + `256²`). Rejected because repacking invalidates cached static tiles whenever a neighbor changes size, causing frame spikes and complex defragmentation logic.

### 2. Vulkan 1.1 Zero-Extra-SSBO Bindings, `ShadowUniforms` (`336 B`), & `SpotShadowUniforms` (`1552 B`)
- Extend `@group(0)` (`scene_frame_bgl` in `common_frame.wgsl` & `engine/pipeline.rs`):
  - `@binding(6) var t_spot_shadow_atlas: texture_depth_2d;`
  - `@binding(7) var<uniform> spot_shadow: SpotShadowUniforms;`
  - Reuses existing `@binding(5) var s_shadow_cmp: sampler_comparison;` (zero extra sampler slots; fragment stage remains strictly at `2` SSBOs: `lights` at `@binding(1)` and `cluster_data` at `@binding(2)`).
- Append `sun_dir: vec4<f32>` to existing `ShadowUniforms` (`320 → 336` bytes, storing normalized light-to-ground direction with `z <= 0`, default `[0.0, 0.0, -1.0, 0.0]`, matching `CsmPlanInput::light_dir` in `shadows.rs` and `sample_csm_shadow`'s `-light_dir` convention in `scene_3d.wgsl`, uploaded by `set_csm_shadow_uniforms` whenever CSM is active) so unlit `IS_WATER` CSM sampling always has the active directional caster vector independent of `SpotShadowUniforms` or `Classic` vs `ClusteredForward`.
- `SpotShadowUniforms` (`MAX_SPOT_SHADOWS = 16`, exactly **`1552` bytes**, `10×` below Vulkan 1.1's `16384`-byte `maxUniformBufferBindingSize` floor):
  ```wgsl
  struct SpotShadowSlot {
      light_view_proj: mat4x4<f32>, // 64 bytes
      uv_rect: vec4<f32>,           // 16 bytes: (u_min, v_min, u_scale, v_scale) in [0..1]
      bias_params: vec4<f32>,       // 16 bytes: (texel_world_per_m, depth_bias_ndc, filter_radius_texels, inv_tile_res)
  }; // 96 bytes/slot -> 16 * 96 = 1536 bytes
  struct SpotShadowUniforms {
      slots: array<SpotShadowSlot, 16>, // offset 0    (1536 bytes)
      meta: vec4<u32>,                  // offset 1536 (16 bytes: active_slot_mask, filter_mode, atlas_enabled, grid_cols | (grid_rows << 8))
  }; // 1552 bytes total
  ```
  - `meta.x = active_slot_mask` is a 16-bit occupancy bitmask (bit `i` = slot `i` active this frame), supporting sparse cached static tile indices (`{0, 3}`) cleanly in both `scene_3d.wgsl` and `spot_atlas_preview.wgsl` (which binds the same `spot_shadow_ub` directly).
- Per-light binding inside existing `96`-byte `GpuLight` (`common_lights.wgsl` & `LightDesc` in `types.rs`):
  - Add `pub shadow_slot: i32` (default `-1`) and `pub shadow_strength: f32` (default `0.0`) to `LightDesc`.
  - In `push_gpu_light` (`shaders.rs`), for `LightType::Spot` pack `pos_dir[3] = l.shadow_slot as f32` and `ambient[3] = if l.shadow_slot >= 0 { l.shadow_strength.clamp(0.0, 1.0) } else { 0.0 }`; for `Point` and `Directional` explicitly force `pos_dir[3] = -1.0` and `ambient[3] = 0.0`. Document both repurposed `.w` lanes in `common_lights.wgsl`; `GPU_LIGHT_SIZE` stays `96` bytes unchanged.

### 3. Dedicated Perspective PSOs, Incremental Single-Pass Updates & Scissored Depth-Clear Quad
- **Dedicated Perspective Spot-Shadow PSOs (`engine/pipeline.rs`)**:
  - Do NOT reuse CSM PSOs (`unclipped_depth: true`, `DepthBiasState.clamp: 0.02`), because `unclipped_depth: true` clamps geometry behind `near` onto `z = 0.0` (blocking the entire tile) and `0.02` NDC bias on perspective depth `[0..1]` shifts `20 m` shadows by `~39 m`!
  - Create 4 dedicated perspective PSOs (`spot_shadow_opaque_none`, `spot_shadow_opaque_cw`, `spot_shadow_cutout_none`, `spot_shadow_cutout_cw`) sharing `shadow_depth.wgsl` with `unclipped_depth: false`, `clamp_near_in_vs = false` in `ShadowPassUniforms`, and perspective-safe `DepthBiasState { constant: 1, slope_scale: 1.5, clamp: 0.0005 }`.
- **Unified `ActiveShadowPass` State Machine & Scissored Tile Clearing**:
  - Replace `active_shadow_cascade: Option<usize>` on `RenderEngine` with `enum ActiveShadowPass { Csm(usize), Spot(u32) }` so `draw_shadow_3d` / `draw_shadow_3d_static` route uniformly and enforce mutual exclusion.
  - Immediately pass-clear newly allocated `SpotShadowTargets` (`LoadOp::Clear(1.0)`) on creation inside `set_shadow_quality` (matching `create_active_shadow_array`, so daytime frames with 0 active spotlights never display `0.0` white garbage in `ShadowAtlas` debug preview), and track `atlas_needs_full_clear: bool` for `invalidate_spot_shadow_atlas()` (which flushes any pending spot-shadow ops before setting `atlas_needs_full_clear = true`). Similarly, `set_spot_shadow_uniforms()` flushes pending `DrawScene` ops before uploading (matching `set_csm_shadow_uniforms`).
  - In `submit.rs`, coalesce contiguous `BeginSpotShadowTile | DrawShadow | EndSpotShadowTile` ops into a single `PlannedSegment::ShadowSpotPass { full_clear, start, end }` so multiple dirty tiles execute inside **one** `"ShadowSpot"` `RenderPass` per flush:
    - If `full_clear` (`atlas_needs_full_clear`) is `true`, open with `LoadOp::Clear(1.0)` and reset `atlas_needs_full_clear = false`.
    - Otherwise, open with `LoadOp::Load` so all untouched cached tiles retain their depth verbatim.
  - For each dirty tile `(viewport_x, viewport_y, tile_w, tile_h)` inside the pass:
    - Set `pass.set_viewport(vx, vy, tw, th, 0.0, 1.0)` and `pass.set_scissor_rect(vx, vy, tw, th)`.
    - If `needs_tile_clear` is `true` (pass opened with `LoadOp::Load`), **always** issue a 1-triangle vertexless depth-clear draw (`spot_tile_clear` PSO: empty pipeline layout `&[]`, `front_face: Ccw`, `cull_mode: None`, `depth_write_enabled: true`, `depth_compare: Always`, `bias: DepthBiasState::default()`, `unclipped_depth: false`, outputs `vec4(xy, 1.0, 1.0)` clipped to the tile scissor rect) **even when the tile has 0 casters or `shadow_obj_bg` is `None`**, so empty dirty tiles never retain stale occluder depth.
    - Immediately after the clear draw, if `!draws.is_empty()` and `shadow_obj_bg` exists, re-bind `@group(0)` (`pass_bg`) and `@group(1)` (`obj_bg`) — because switching from the empty-layout clear PSO invalidates bind-group compatibility — reset `last_pso = None; last_tex_bg = None;`, and replay the tile's `ShadowDrawDesc` draws with the 4 `spot_shadow_*` PSOs.
  - **Mid-frame flush recovery** (matching Phase 4.1's `ensure_active_shadow_cascade_staged` invariant): track `ActiveSpotShadowTile { slot, viewport, light_view_proj, staged, needs_tile_clear }`; flush staging BEFORE setting `active_shadow_pass = Some(ActiveShadowPass::Spot(slot))` in `begin_spot_shadow_tile`, and in `flush_internal(false)` clear `needs_tile_clear = false` ONLY when `tile.staged` is `true`, resuming with `LoadOp::Load` and NO tile re-clear so earlier casters in that tile are never erased.
  - **Profiler**: aggregate `SHADOW_SPOT_PASS_LABEL = "ShadowSpot"` dynamically by label in **both** CPU (`after_submit`) and GPU timestamp (`drain_ready_slots`) paths of `PassProfiler` into `last_timings: Vec<PassTimingSample>`, producing one aggregated `"ShadowSpot"` row across any mid-frame flushes (automatically rendered by `dev_menu.rs`).

### 4. Perspective Spotlight Math, Merged Vehicle Headlights, Hysteresis & Static Caching
- **Perspective Light Matrix (`build_spot_shadow_matrix`)**:
  - Uses the exact same left-handed `light_view_basis` (`det = -1`) from `shadows.rs` so triangle winding and `CullMode::Cw` match main and CSM passes identically.
  - Standard `[0..1]` perspective projection (`far = range.max(4.0)`):
    - **Paired L+R vehicle headlights** (owning tractor excluded via `exclude_owner_key`): place virtual projector slightly behind the lamps inside the excluded engine bay (`origin = (orig_l + orig_r) * 0.5 - fwd * 0.65`, `near = 0.90 m` so the near plane still sits `0.25 m` in front of the lamps and clips nothing ahead of the bumper, `fov = clamp(max(phi_l, phi_r) * 1.18, 40°, 115°)`) — enclosing 100% of both left/right headlight beams starting at `~2.2–3.1 m` instead of clipping outer edges for `9–12 m`.
    - **Single surviving vehicle headlight** (broken lamp): `origin = orig + fwd * 0.15`, `near = 0.45 m`, `fov = clamp(phi * 1.08, 35°, 110°)`.
    - **Static B3D street/building spotlights**: `origin = light.pos`, `near = 0.40 m`, `fov = clamp(phi * 1.05, 30°, 115°)`.
  - Extracts 6 inward-normal frustum planes directly from the rows of `light_view_proj` (Gribb-Hartmann method for `[0..1]` Z: `left = r3 + r0`, `right = r3 - r0`, `bottom = r3 + r1`, `top = r3 - r1`, `near = r2`, `far = r3 - r2`, normalized by `|normal|`) so `openkor-scene`'s existing `collect_shadow_casters_with_room_bounds` and `collect_subtree_shadow_casters_with_overrides` cull spotlight frustums in `O(1)` per room with zero changes to `openkor-scene`!
- **Tagged Vehicle Lights & Merged Virtual Headlight Projector (`vehicles.rs`)**:
  - Update `build_world_vehicle_lights_clustered` to return `Vec<ClusteredVehicleLight>` (`owner_key`, `is_player`, `role: VehicleLightRole { HeadlightLeft, HeadlightRight, TailBrake, Reverse, Siren }`, `light: LightDesc`).
  - Only `HeadlightLeft` / `HeadlightRight` form vehicle spotlight shadow candidates; wide-angle taillights (`130°`), brake lights, reverse lights, and rotating police roof beacons are explicitly excluded from the shadow atlas in Phase 4.2.
  - Both intact headlight `LightDesc`s of a vehicle receive the same `(shadow_slot, shadow_strength)`.
  - During caster submission for a vehicle's headlight tile, skip ONLY that vehicle's own tractor `owner_key` so the tractor never self-occludes its own headlights; **coupled trailers** and all other vehicles remain active shadow casters (physically accurate on tight jackknife turns).
- **Terrain Culling for Spot Tiles**:
  - Frustum-cull the conservative Almazny heightfield AABB (`TERRAIN_GRID_BOUNDS` XY with conservative Z `[0.0, 800.0]`) against each dirty spot tile's 6 frustum planes before calling `terrain_renderer.render_shadow_casters_prepared(engine, /* draw_foliage */ false)` (skipping the `73,728`-tri heightfield across ~90% of the map where the spot frustum does not intersect it, and keeping sun-aligned `ENV/aa` foliage shadow quads disabled with zero `terrain.rs` API changes).
- **Slot Priority, Hysteresis, Smooth Fade-In/Fade-Out & Static Caching (`SpotShadowAtlasCache`)**:
  - Stable deterministic keys (`SpotShadowKey`): `PlayerHeadlights`, `VehicleHeadlights(u64 /* owner_key */)`, `StaticSpot([i32; 3] /* pos_5cm */, [i32; 3] /* dir_1pct */)`.
  - Player headlights always reserve slot `0` when active (no eviction, immediate full strength `1.0`).
  - Remaining slots (`1..max_slots`) rank candidates by `score = (diffuse_lum * range) / (dist_to_cam + 8.0)` with a `+25%` hysteresis bonus for currently-resident keys so boundary jitter never causes slot thrashing.
  - **Smooth Fade-In & Eviction Fade-Out**:
    - Use real clamped wall-clock `dt_secs.clamp(0.0, 0.1)` (never `.max(1.0 / 60.0)`).
    - On the first frame after startup, `invalidate()`, teleport, or `ShadowQuality` change (`seed_full_strength = true`), newly assigned slots start directly at `shadow_strength = 1.0` so paused Esc-menu switches and screenshot scenarios show full shadows immediately.
    - During live motion, newly assigned non-player slots ramp `shadow_strength` smoothly `0.0 → 1.0` over `0.15 s`; when a higher-priority candidate wants to displace an active non-player slot, mark that slot `evicting = true` and ramp its `shadow_strength` `1.0 → 0.0` over `0.15 s` while the outgoing `key` keeps ownership of the slot (`uv_rect`, continuing to update `light_view_proj` / mark dirty if dynamic while still present in `candidates`, cancelling `evicting = false` if it regains top-N priority, and releasing to the challenger only once `shadow_strength == 0.0` or the outgoing key disappears from `candidates`; lights that turn off or leave range drop immediately).
  - **Static Spotlight Caching**: For `StaticSpot`, retain `last_light_view_proj` and `had_dynamic_occluder: bool`. Each frame, test active dynamic mover bounding spheres (player truck, player trailer, AI trucks, AI trailers, traffic cars, police cars, helicopters, and falling trees — padded by `+0.5 m`) against the spotlight's 6 frustum planes. Skip rendering that static tile when `tile_valid && !has_dynamic_occluder && !had_dynamic_occluder && pose_unchanged`. When a mover enters (`has_dynamic_occluder`), re-render each frame; on the first frame after it exits (`had_dynamic_occluder && !has_dynamic_occluder`), re-render once to clear its silhouette, then resume caching.
  - **Invalidation & Mode Guards**: Call `spot_cache.invalidate()` at every `csm_cache.invalidate()` call site (teleport, save load, new game, `ShadowQuality` change) **plus** whenever `faza_sig` changes (newly streamed B3D rooms entering a cached static spotlight's cone). When `!self.clustered_lighting` (`Classic` preset), skip `"ShadowSpot"` and upload `SpotShadowUniforms::default()` (`meta.z = 0`). Defensively clear `l.shadow_slot = -1; l.shadow_strength = 0.0;` when transforming `cab_locals` for cab-interior `ForwardHemi`.
- **Hoisting CPU Light Gathering Before `engine.clear()` (`openkor-app`)**:
  - In `LiveWorldRenderer::render_inner`, move `gather_clustered_frame_lights`, `collect_cluster_lights_in_frustum`, and `prioritize_clustered_local_lights` right after Pass 4a + `compute_frame_overrides` + terrain prep and BEFORE `render_csm_shadow_passes` + `render_spot_shadow_atlas_passes` + `engine.clear()`.
  - Because `gather_clustered_frame_lights` is 100% pure CPU (reads only `host`, `weather_out`, `base_overrides`, `main_cam`, `cam_pos`, `eff_alpha`, `exclude_clusters`, `sky_amb`/`gnd_amb`, and `vehicle_items`), hoisting it has zero GPU ordering impact while allowing `SpotShadowAtlasCache::plan_frame` to stamp `(shadow_slot, shadow_strength)` onto `main_local_lights` (and mirror lights via `BTreeMap<SpotShadowKey, (i32, f32)>`) BEFORE both `"ShadowSpot"` and `engine.clear()`!

### 5. Water & Translucent Glass Shadow Reception + Spot PCF Sampling
- **Split Shadow Reception Predicates (`scene_3d.wgsl`)**:
  - Split `can_receive_shadow` so dusk/dawn CSM fade-out (`shadow.shadow_meta.z == 0u`) never disables headlight/spotlight shadows:
    ```wgsl
    let base_receives_shadow = eff_mode != 2u && !is_sky && mat.flags0.x == 0u
        && (mat.flags2.w & SURFACE_RECEIVES_SHADOW) != 0u;
    let can_receive_csm  = base_receives_shadow && shadow.shadow_meta.z != 0u;
    let can_receive_spot = base_receives_shadow && spot_shadow.meta.z != 0u;
    ```
  - Pass `can_receive_csm` and `can_receive_spot` separately into `eval_per_pixel_lights`.
- **`SurfaceFlags::IS_WATER` (`1 << 11`) & `MaterialOverrides`**:
  - Added to `SurfaceClass::Water` in `crates/openkor-render/src/semantic_material.rs` (also applied by `MaterialOverrideRule::apply_to` when `class = water`, with optional `is_water = true/false` parsing) and mirrored as `const SURFACE_IS_WATER: u32 = 2048u;` in `common_frame.wgsl`.
  - In `scene_3d.wgsl`, split unlit vs lit `IS_WATER` shadow hook points so `mat_sea0` never double-darkens Stage 0:
    - Return `struct LitResult { color: vec4<f32>, dir_shadow: f32 }` from `eval_per_pixel_lights` (capturing directional light 0's `dir_shadow`, default `1.0`).
    - For **lit** `IS_WATER` (`(mat.flags2.w & SURFACE_IS_WATER) != 0u && mat.flags0.z != 0u && can_receive_csm`, i.e., `MarineRenderer` `mat_sea0` with stage-1 sky reflection `mat_refl_water`): attenuate `t1 = vec4<f32>(t1.rgb * mix(0.68, 1.0, lit.dir_shadow), t1.a)` **before** `run_stage(mat.stage1_op, cur, t1, has_tex1, lit_diffuse)` so ONLY the unlit stage-1 sky reflection is shadowed with zero extra CSM taps and zero Stage-0 double-darkening.
    - For **unlit** `IS_WATER` (`(mat.flags2.w & SURFACE_IS_WATER) != 0u && mat.flags0.z == 0u && can_receive_csm`, i.e., retail `mat_water`/`mat_river_*`, whose B3D meshes carry safe upward `normal = (0, 0, 1)`): **after** Stage 0 + Stage 1 (before fog), sample `water_csm = sample_csm_shadow(in.world_pos, in.world_norm, shadow.sun_dir.xyz, in.clip_pos.xy, false)` once and multiply `cur.rgb *= mix(0.45, 1.0, water_csm)`.
- **Translucent Glass (`SurfaceClass::Glass`)**:
  - In `semantic_material.rs`, set `SurfaceFlags::RECEIVES_SHADOW` on **all** `SurfaceClass::Glass` materials (keeping `SurfaceFlags::CASTS_SHADOW` strictly on opaque glass facades where `alpha_kind != SoftTranslucent && spec.alpha <= 0.01`, and updating `phase4_shadow_and_foliage_classification_invariants` to assert both `Glass` and `Water` invariants).
  - Lit translucent glass (`mat.flags0.z != 0u`) automatically receives both CSM directional shadows and `t_spot_shadow_atlas` spotlight shadows inside `eval_per_pixel_lights`, without casting solid shadows itself.
- **Spot Shadow Filtering in `scene_3d.wgsl` (`eval_single_light` + `sample_spot_shadow`)**:
  - Rename `dir_shadow` → `light_shadow` in `eval_single_light` and multiply the `Point`/`Spot` diffuse term by `light_shadow`: `att * (l.ambient.rgb * mat_amb + (ndotl * light_shadow) * l.diffuse.rgb * mat_diff)`.
  - For each local light in `ClusteredForward` (`eff_mode == 1u`) when `can_receive_spot`:
    - Read `slot_f = l.pos_dir.w` and `strength = l.ambient.w`; if `slot_f >= 0.0 && strength > 0.001`:
      - Let `slot_idx = u32(slot_f)`; verify `slot_idx < 16u && (spot_shadow.meta.x & (1u << slot_idx)) != 0u`.
      - Project unbiased `clip0 = slot.light_view_proj * vec4(world_pos, 1.0)`; if `clip0.w <= 1e-4`, return `1.0`.
      - Compute distance-scaled perspective normal bias `n_bias = clamp(clip0.w * slot.bias_params.x * n_bias_texels, 0.015, 0.35)` (with `n_bias_texels = 1.25`, halved for `is_foliage_or_ds`), then project `clip = slot.light_view_proj * vec4(world_pos + world_norm * n_bias, 1.0)`.
      - Reject out-of-frustum points before clamping: if `clip.w <= 1e-4`, `ndc.z <= 0.0 || ndc.z >= 1.0`, or `any(uv_raw < vec2(0.0)) || any(uv_raw > vec2(1.0))` (where `uv_raw = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)`), return `1.0`.
      - Clamp `uv_tile = clamp(uv_raw, vec2(margin), vec2(1.0 - margin))` where `margin = (slot.bias_params.z + 0.5) * slot.bias_params.w` (`>= 1.5 * inv_tile_res` for 4-tap PCF radius `1.0`, `>= 2.0 * inv_tile_res` for 9-tap Poisson radius `1.5`, guaranteeing zero cross-tile bleed under `FilterMode::Linear`).
      - Map `uv_atlas = uv_rect.xy + uv_tile * uv_rect.zw` and sample via `textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + offset, clamp(ndc.z - slot.bias_params.y, 0.0, 1.0))` (4-tap PCF on `Low`/`Medium`, 9-tap IGN-rotated Poisson on `High`/`Ultra`), blend `mix(1.0, pcf, strength)`, and pass as `light_shadow` into `eval_single_light`.

### 6. `RenderDebugView::ShadowAtlas` Preview Overlay
- Add `RenderDebugView::ShadowAtlas = 4` in `openkor-render/src/types.rs` and `openkor-ui/src/dev_menu.rs` (`"Атлас"` in Tab 5, updating the existing cycle test in `dev_menu.rs` and exhaustive match in `live_game/tests.rs`).
- Add `crates/openkor-render/shaders/spot_atlas_preview.wgsl` binding the **existing** `self.spot_shadow_ub` (`SpotShadowUniforms` at `@group(0) @binding(0)`, already carrying `meta.x = active_slot_mask`, `meta.z = atlas_enabled`, `meta.w = grid_cols | (grid_rows << 8)`) + `t_spot_shadow_atlas: texture_depth_2d` at `@binding(1)`, reading atlas dimensions via WGSL `textureDimensions(t_spot_shadow_atlas)` and sampling via clamped `textureLoad` (zero extra uniform buffer/upload path, zero samplers, zero SSBOs, rebuilt only when `SpotShadowTargets` reallocates, targeting `SCENE_LDR_FORMAT` at `sample_count = 1`).
- During `resolve_hdr_to_ldr()` **only when `discard_hdr == true`** (skipping `snapshot_scene()` Esc-menu backgrounds and `.pl1` thumbnails) and `self.render_debug_view == RenderDebugView::ShadowAtlas`:
  - If `spot_atlas_enabled` (`ShadowQuality != Off`), render a bottom-right corner preview on `scene_ldr` preserving atlas aspect ratio (`1:1` or `2:1`), targeting width `<= 38%` of `scene_ldr` width (preferred `>= 128 px`) while strictly clamping `(pw, ph)` inside `(scene_width.saturating_sub(2 * margin).max(1), scene_height.saturating_sub(2 * margin).max(1))` so `pw >= 1 && ph >= 1 && px + pw <= scene_width && py + ph <= scene_height` holds even on tiny offscreen test targets (`64×64`, `128×96`), visualizing linearized depth `(1.0 - depth)^0.35`, 1-px dark tile borders, and green border highlights on active slots (`(active_slot_mask & (1u << idx)) != 0u`).
  - If `ShadowQuality::Off` (`spot_atlas_enabled == false`, `grid_cols == 0`), skip drawing (or guard `max(grid_cols, 1u)`) so zero division-by-zero ever occurs.
  - Because it runs strictly once on final `scene_ldr`, it never corrupts mirrors, 3D cab, thumbnails, or `F11` UI readability.

### 7. Invariant Audit
- **Crate DAG**: `openkor-scene` unchanged; `openkor-render` → `openkor-ui` → `openkor-app` strictly preserved.
- **`#![forbid(unsafe_code)]`**: 100% safe Rust across all files.
- **Determinism**: `BTreeMap`/`BTreeSet` and deterministic tie-breaking by `SpotShadowKey` everywhere.
- **4-OS Compatibility**: Vulkan 1.1 (`<= 2` SSBOs/stage, `336 B` `ShadowUniforms` + `1552 B` `SpotShadowUniforms` `<< 16 KiB`, `textureSampleCompareLevel`, clamped `textureLoad`, `max_texture_dimension_2d` clamping, `LoadOp::Load` + scissored depth-clear quad, TBDR `StoreOp::Discard` preserved on main `ScenePass`).

## Risks / Trade-offs

- **[Risk] Perspective depth bias & near-plane depth clamping breaking spot shadows** → Mitigation: Dedicated perspective `spot_shadow_*` PSOs (`unclipped_depth: false`, `clamp_near_in_vs = false`, `DepthBiasState.clamp = 0.0005`) plus distance-scaled perspective normal bias (`clip0.w * texel_world_per_m * n_bias_texels`).
- **[Risk] PCF taps bleeding across atlas tiles or smearing out-of-frustum pixels** → Mitigation: Reject `clip.w <= 1e-4`, `ndc.z ∉ (0, 1)`, and `uv_raw ∉ [0, 1]` BEFORE clamping `uv_tile` strictly to `[margin, 1.0 - margin]` where `margin = (filter_radius_texels + 0.5) * inv_tile_res`.
- **[Risk] Merged L+R headlight projector clipping beam outer edges in the first 2–12 m or self-shadowing** → Mitigation: Exclude owning tractor (`exclude_owner_key`, keeping coupled trailers as casters) and place paired L+R virtual projector `0.65 m` behind midpoint inside the excluded engine bay (`near = 0.90 m`, `fov = max(phi) * 1.18`), covering both cones from `~2.2–3.1 m`.
- **[Risk] Terrain shadow draw overhead per dirty spot tile** → Mitigation: Frustum-cull `TERRAIN_GRID_BOUNDS` against each spot tile's 6 planes and disable sun-aligned `ENV/aa` foliage quads in spot shadow passes.
- **[Risk] Static spotlight cache leaving stale vehicle shadow or missing newly streamed rooms** → Mitigation: Track `had_dynamic_occluder` over all dynamic movers (`+0.5 m` padded spheres) forcing one clean re-render on `true -> false`, and call `spot_cache.invalidate()` on `faza_sig` changes, teleports, loads, and quality switches.
- **[Risk] Mid-frame staging flush during a dirty tile re-clearing earlier casters or empty dirty tile skipping clear** → Mitigation: Always execute the scissored clear quad for every dirty tile before checking `draws.is_empty()` / `shadow_obj_bg`, flush staging BEFORE opening `ActiveSpotShadowTile`, and only reset `needs_tile_clear = false` inside `flush_internal` if `tile.staged == true`.
