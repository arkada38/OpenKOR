# Design

## Context

`scene_3d.wgsl`, `prepass.wgsl`, and `shadow_depth.wgsl` already read per-instance transforms and tints via `@builtin(instance_index)` from the read-only `VERTEX` storage buffer `objects: array<ObjectInstance>` (`96` bytes: `world_matrix`, `tint_rgba`, `obj_meta`), yet `RenderEngine` currently hardcodes `instance_count = 1` (`object_index..(object_index + 1)`) on every draw call, `SceneSubmitter` submits every `SceneDrawBatch` one by one per room, and `RenderEngine` pushes a fresh `MaterialUniforms` slot and re-binds `@group(2)` on every draw.

Audit of live `openkor-app` emitters confirmed that `precipitation.rs` (rain/snow/splashes/puffs), `fx.rs` (skid/smoke/dust/spray/debris/particles), `terrain.rs` (`aa` terrain + foliage slabs), and `vehicles.rs` (blob shadows, headlight cones) are already single-buffer batched. The 600–1,900+ 3D draw calls in dense retail towns and forests come almost entirely from:
1. Repeated `StaticMeshKey` world props & sub-meshes (`Ref` streetlamps, traffic signs, utility poles, guardrails, fences, buildings, vehicle wheels) submitted 1 instance at a time across Prepass, SceneHDR, EnvProbe, Mirrors, CSM (up to 4 cascades), and Spot Shadows (up to 16 tiles).
2. Per-node `Dynamic` `TriangleList` batches (`$$TreeGenerator1` procedural roadside trees — 50–300 separate draws per pass across color and shadow passes).

## Goals / Non-Goals

- **Goals**:
  - Enable true hardware GPU instancing (`instance_count > 1`) in `RenderEngine` across all 3D render phases (`Prepass`, `SceneHDR`, `PostSsr1x`, `CabMsaa`, `EnvProbe`, `ShadowCSM`, `ShadowSpot`) with zero shader or bind-group changes.
  - Eliminate redundant `MaterialUniforms` staging copies and `@group(2)` bind-group switches on consecutive identical materials across all four 3D pass encoders (`encode_scene_pass`, `encode_hdr_subpass_ops`, `encode_prepass`, `encode_env_probe_face_pass`).
  - Deterministically consolidate repeated static meshes (via GPU instancing) and matching dynamic `TriangleList` batches (via world-space scratch vertex/index merging) across all visible rooms, EnvProbe faces, shadows, and vehicles in `SceneSubmitter` while strictly preserving Pass 3 ↔ Pass 5 depth-equal invariance, `force_dynamic_static_meshes` pixel-equality, and exact order on `!z_write_enable` Pass 0 decals, Pass 1 transparents, and Pass 2 overlays.
  - Measure real draw-call reduction deterministically via `PassStoreStats` and `SceneSubmitStats` on offscreen GPU and retail live tests.
- **Non-Goals**:
  - Rewriting `openkor-scene` visibility/B3D compilers or adding GPU indirect draw / compute culling.
  - Changing any visual appearance, lighting, shading, or simulation/Oracle state.

## Decisions

### 1. Multi-Instance `RenderEngine` APIs & `MaterialUniforms` Deduplication (`openkor-render`)
- **Public types (`crates/openkor-render/src/types.rs`)**:
  - Add `#[derive(Debug, Clone, Copy, PartialEq)] pub struct InstanceTransform { pub world_matrix: [f32; 16], pub tint_rgba: [f32; 4] }` with `InstanceTransform::from_world(world_matrix)` defaulting `tint_rgba` to `[1.0, 1.0, 1.0, 1.0]`.
  - Extend `PassStoreStats` with per-flush `pub draw_calls_3d: u32`, `pub instanced_draw_calls_3d: u32`, and `pub instances_drawn_3d: u32` (reset on every `flush_internal`, following `last_flush_stats()` per-flush semantics; multi-flush synthetic chunk tests observe stats across chunks or on the final chunk's flush).
- **Safe `objects_sb` chunk sizing & per-flush binding cap (`submit.rs`)**:
  - Compute `max_obj_bytes = (MAX_STAGING_BYTES_PER_FLUSH / 2).min((self.device.limits().max_storage_buffer_binding_size as usize) / 2)` (respecting the `6 MiB` mobile storage-buffer binding floor in `init.rs:82` and `ensure_raw_buffer_grown`'s power-of-two growth).
  - For static/shadow instancing: `max_instances_per_chunk = (max_obj_bytes / (OBJECT_INSTANCE_WORDS * 4)).max(1)`.
  - Use a shared `maybe_flush_for_staging_with_objects(total_bytes, chunk_obj_bytes)` helper that flushes whenever total staging exceeds `MAX_STAGING_BYTES_PER_FLUSH` **OR** `!self.pending_ops.is_empty() && (self.staging.objects.len() * 4).saturating_add(chunk_obj_bytes) > max_obj_bytes` — preventing multiple chunks from accumulating past `max_storage_buffer_binding_size` on `6–15 MiB` mobile Vulkan adapters. Include `self.shadow_pass_uniform_stride_words * 4` in `draw_shadow_3d_static_instanced`'s `total_bytes`.
- **Engine entry points (`crates/openkor-render/src/engine/submit.rs`)**:
  - `pub fn draw_3d_static_instanced(&mut self, state: &Draw3DState, buffer: StaticBufferId, first_index: u32, index_count: u32, instances: &[InstanceTransform]) -> Result<(), RenderError>`:
    - Empty `instances` is a clean `Ok(())` no-op.
    - Validates `buffer`, `first_index..end_index`, `TriangleFan` rejection, viewport clamp, and `min_vertices()` once.
    - For each chunk in `instances.chunks(max_instances_per_chunk)`: reserves staging (`frame + mat + lights + chunk.len() * OBJECT_INSTANCE_WORDS`), calls `prepare_prepass_draw_instanced` / `prepare_3d_draw_instanced` (pushing `chunk.len()` consecutive `ObjectInstance` records sharing `light_offset`, `light_count`, and `semantic_material.flags`, each with its own `world_matrix` and `tint_rgba`), stamps `static_buffer.used_in_epoch = self.submit_epoch` strictly AFTER `prepare_*` (which may flush in `ensure_tex_bind_group`), and enqueues the matching `PendingOp` with `instance_count: chunk.len() as u32`.
    - Single-instance `draw_3d_static` delegates directly with `&[InstanceTransform { world_matrix: state.world_matrix, tint_rgba: state.unlit_tint_rgba }]`.
  - `pub fn draw_3d_instanced(&mut self, state: &Draw3DState, vertices: &[Vertex3D], indices: Option<&[u32]>, instances: &[InstanceTransform]) -> Result<(), RenderError>`:
    - Empty `instances` or below `min_vertices()` is a clean `Ok(())` no-op.
    - Pre-triangulates `TriangleFan` into a local index buffer once before chunking if needed.
    - Computes `verts_bytes` + `idx_bytes` per draw, derives `avail_obj_bytes = max_obj_bytes.saturating_sub(verts_bytes + idx_bytes)` and `chunk_cap = (avail_obj_bytes / (OBJECT_INSTANCE_WORDS * 4)).max(1)` (never panicking with `.chunks(0)`).
    - **Inside each chunk** (strictly after `maybe_flush_for_staging(verts_bytes + idx_bytes + uniform_and_light_bytes + chunk.len() * OBJECT_INSTANCE_WORDS * 4)` and `prepare_*`, since `flush_internal` clears `self.staging.scene_verts` and `self.staging.scene_indices`!), stages `vertices` and `indices` into `self.staging.scene_verts` / `scene_indices` and enqueues the `PendingOp` with `instance_count: chunk.len() as u32`. Single-instance `draw_3d` keeps its exact fast path (`instance_count: 1`).
  - `pub fn draw_shadow_3d_static_instanced(&mut self, desc: &ShadowDrawDesc, buffer: StaticBufferId, first_index: u32, index_count: u32, world_matrices: &[[f32; 16]]) -> Result<(), RenderError>`:
    - Empty `world_matrices` or inactive `active_shadow_pass` is a clean `Ok(())` no-op.
    - **Inside each chunk**: reserves staging (`chunk.len() * OBJECT_INSTANCE_WORDS * 4`), calls `resolve_shadow_cutout_bg`, `ensure_active_shadow_pass_staged`, `mark_texture_used_in_epoch`, and stamps `entry.used_in_epoch = self.submit_epoch` strictly AFTER any potential flush (preventing orphaned `PendingOp::DrawShadow` ops if a mid-loop flush resets `active_shadow_pass.staged = false`!), pushes `chunk.len()` `ObjectInstance` records into `self.staging.objects`, and enqueues `PendingOp::DrawShadow` (used by both CSM and Spot shadows — there is no separate `DrawSpotShadow` variant) with `instance_count: chunk.len() as u32`. Single-instance `draw_shadow_3d_static` delegates directly with `&[desc.world_matrix]`.
  - **Command encoding (`submit.rs`)**:
    - Every 3D `PendingOp` (`DrawScene`, `DrawPrepass`, `DrawEnvProbe`, `DrawPostSsr1x`, `DrawCabMsaa`, `DrawShadow`) carries `instance_count: u32` and encodes `let inst = *object_index..(*object_index + *instance_count);` into `pass.draw_indexed(..., inst)` / `pass.draw(..., inst)`.
    - Pass `&mut PassStoreStats` into `encode_scene_pass`, `encode_hdr_subpass_ops`, `encode_prepass`, `encode_env_probe_face_pass`, `encode_shadow_cascade_pass`, and `encode_spot_shadow_pass` (or helper `encode_shadow_draw_op`) so only non-skipped GPU 3D draw calls increment `stats.draw_calls_3d += 1`, `stats.instances_drawn_3d += instance_count`, and (when `instance_count > 1`) `stats.instanced_draw_calls_3d += 1`.
  - **Material uniform deduplication (`engine/mod.rs`, `submit.rs`)**:
    - Add `last_mat_uniform: Option<(PackedMaterialUniforms, u32)>` on `RenderEngine` (cleared alongside `last_frame_uniform` on `flush_internal`; `PackedMaterialUniforms` derives `PartialEq, Eq`).
    - When `self.last_mat_uniform == Some((packed_mat, off))`, reuse `off` instead of pushing another 256-byte aligned copy into `self.staging.mat_uniforms`.
    - Track `last_mat_off: Option<u32>` in **all four** 3D pass encoders (`encode_scene_pass`, `encode_hdr_subpass_ops`, `encode_prepass`, `encode_env_probe_face_pass`), resetting `last_mat_off = None` on `Clear*` and `Draw*2D` ops and gating `pass.set_bind_group(2, obj_mat_bg, &[*mat_uniform_offset])` on `switching_layout || last_mat_off != Some(*mat_uniform_offset)`.
  - **Light-mode query (`submit.rs`)**:
    - Add `pub fn uses_per_draw_lights(&self, is_sky: bool) -> bool`:
      - Returns `false` whenever Prepass is active (`self.active_env_probe_face.is_none() && matches!(self.active_render_phase, ActiveRenderPhase::Prepass { .. })`), because `prepare_prepass_draw` never copies per-draw lights (`light_offset = 0, light_count = 0`) even though `begin_prepass()` runs before `begin_main_clustered_view()`.
      - Otherwise returns `self.active_lighting_view.is_none() || is_sky` (matching the exact `copy_per_draw_lights` condition in `prepare_3d_draw`).

### 2. Deterministic Static Instancing & Dynamic Consolidation in `SceneSubmitter` (`openkor-render`)
- **Multi-frame API (`crates/openkor-render/src/scene_submit.rs`)**:
  - Add `pub fn submit_compiled_frames_masked(&mut self, engine, assets, graph, frames: &[(&VisibilityFrame, &CompiledSceneFrame)], params, vfs, mask) -> Result<SceneSubmitStats, RenderError>` and `pub fn submit_compiled_shadow_frames(&mut self, engine, assets, graph, frames: &[&CompiledSceneFrame], vfs) -> Result<usize, RenderError>`.
  - Existing single-frame `submit_compiled_frame`, `submit_compiled_frame_masked`, and `submit_compiled_shadow_frame` delegate directly to the slice variants.
  - Extend `SceneSubmitStats`: `batches_submitted` counts post-consolidation GPU draw calls emitted; add `pub instanced_batches: usize` (GPU static draw calls with `>= 2` instances), `pub total_instances: usize` (total static instances across instanced calls), `pub dynamic_batches_merged: usize` (count of extra dynamic batches eliminated by consolidation), and `pub const fn accounted_raw_batches(&self) -> usize` (`self.batches_submitted + self.total_instances.saturating_sub(self.instanced_batches) + self.dynamic_batches_merged`).
  - Widen `scratch_people_order` from `Vec<(usize, f32)>` to `Vec<(usize, usize, f32)>` (`(frame_idx, batch_idx, depth)`) so `$$People` sort globally back-to-front across all frames in the slice, and loop `for (vis, frame) in frames` for `sprites_2d` using each frame's own `vis`/`root_view`.
- **Exhaustive State Keys (`Draw3DGroupKey` & `ShadowGroupKey`)**:
  - Construct `Draw3DGroupKey` by **exhaustive struct destructuring** of `Draw3DState` (excluding only `world_matrix` and `unlit_tint_rgba`), covering every field including `hud_xform` and `StageState::{planar_refl_active, planar_refl_scale}`, canonicalizing both `-0.0` → `+0.0` and any `NaN` → `0x7fc0_0000` in float-bit helpers for total `Ord`/`Eq` soundness, and keying enums via `PartialOrd, Ord` (or `u8`/`u32` discriminants). Include `lights[..light_count]` ONLY when `state.lighting_enable && engine.uses_per_draw_lights(is_sky)`.
  - `ShadowGroupKey` derives `PartialEq, Eq, PartialOrd, Ord` from `(cull_mode, cutout_texture, address_u, address_v)`.
  - **Determinism (`AGENTS.md` Hard Invariant #3)**: Use `BTreeMap<Key, usize>` indexing into a first-seen insertion-ordered `Vec<Group>` so group submission order is 100% deterministic across platforms and runs.
- **Strict Order-Independence & Prepass Depth-Equal Rules**:
  - **Reorder-safe consolidation** (groups across the entire `frames` slice):
    - **Pass 0 Z-writers ONLY (`pass == 0 && state.z_write_enable`)**: opaque and Z-writing A2C/alpha-test cutouts. Any `!state.z_write_enable` Pass 0 batch (e.g. opaque `nozw` / `IS_DECAL` decals) is NOT reordered ahead of Z-writers — it stays in original submission order after Z-writing Pass 0 groups (coalescing only consecutive identical keys).
    - **Shadow passes (`submit_compiled_shadow_frames`)**: both repeated `Static` meshes (`draw_shadow_3d_static_instanced`) AND matching `Dynamic` `TriangleList` meshes (world-space merged `draw_shadow_3d`, collapsing 150–1,200 `$$TreeGenerator1` shadow draws across 4 CSM cascades and Spot shadow tiles!).
  - **Order-preserving coalescing** (NEVER reorders; merges strictly consecutive identical-key runs only):
    - All **Pass 1** draws (note: `SceneSubmitter` uses `SrcAlpha / InvSrcAlpha` for all blended draws including `PreSsrEmissive`, water, glass, decals, and sorted `$$People`, never `dst_blend == One`).
    - All **Pass 2** (`!z_enable` sky dome, 3D cabin interior, `noz_*` overlays).
  - **Static fallback pixel-equality guard (`force_dynamic_static_meshes`)**:
    - When `SceneBatchGeometry::Static(key)` falls back to dynamic compilation (`force_dynamic_static_meshes` or `lookup_or_bake_static_mesh == None`), keep the same deterministic group keyed by `StaticMeshKey` and submit via `engine.draw_3d_instanced` (preserving local-space `Snorm8x4` normals and exact group order) rather than CPU world-space vertex merging, keeping `scene_submit.rs:2579-2862` byte-identical (`diff_px == 0`).
- **Dynamic `TriangleList` World-Space Consolidation**:
  - Eligible when `batch.primitive == ScenePrimitive::TriangleList`, `state.unlit_tint_rgba == [1.0, 1.0, 1.0, 1.0]`, and `!state.is_rhw` (in color passes), plus Pass 3 ↔ Pass 5 depth-equal guard: in Pass 0, gate dynamic world-space merge strictly on `!engine.desktop_prepass_active() || state.light_count == 0` (covering 100% of standing and fallen `$$TreeGenerator1` trees while guaranteeing identical dynamic group membership in Prepass and Pass 5 across all presets including `Custom` `clustered_lighting = false`).
  - Transforms each vertex `pos` by `batch.world_mat` (`x' = m0*x + m3*y + m6*z + m9`, matching `mat3x4_to_col_major_4x4` / `scene_3d.wgsl`) and `normal` by `world_mat3` (normalized if `len > 1e-6`, else `[0.0, 0.0, 1.0]`, matching `scene_3d.wgsl:121-133` & `prepass.wgsl:79-90`).
  - Safe index synthesis/rebasing: when `indices.is_empty()`, synthesize `0..((verts.len() / 3) * 3)`; when indexed, truncate to `(indices.len() / 3) * 3` and bounds-check `idx < verts.len()` before rebasing by `base_vtx`; cap each merged draw at `65_536` vertices; submit with `world_matrix = StageState::identity_matrix()`.
  - Single-batch dynamic groups submit directly with their original `batch.world_mat` (zero CPU transform overhead when unmerged).

### 3. Multi-Room, EnvProbe & Multi-Vehicle Consolidated Submission (`openkor-app`)
- In `crates/openkor-app/src/live_game/renderer/mod.rs` and `passes.rs`:
  - Route room + falling-tree submissions across `Prepass`, `Pass 5 MainOpaque`, `Pass 5b PreSsrEmissive`, `Pass 7 BlendedZWriters`, `Pass 7 SoftTransparent`, and single-pass TBDR `All` through `submit_compiled_frames_masked` (keeping `marine.render` after Pass 7 rooms/falling trees or keeping exact ordering for water; note moving Z-writing falling trees ahead of soft-transparent `marine.render` is strictly cleaner for depth occlusion).
  - Mirrors (`mod.rs:1078-1103`) already submit a single compiled frame and inherit instancing automatically via single-frame delegation.
  - EnvProbe (`passes.rs:3215-3275`): collect per-face `Vec<(VisibilityFrame, CompiledSceneFrame)>` across visible rooms before calling `submit_compiled_frames_masked` once per face.
  - Vehicles:
    - Desktop prepass/SSR (`passes.rs:1446-1555`): submit compiled vehicle frames via `submit_compiled_frames_masked` (`PrepassOpaque`, `MainOpaque`, `PreSsrEmissive` followed by all `render_police_siren_glows`, `BlendedZWriters`, and all `render_shadow_quads` followed by `SoftTransparent`).
    - Single-pass TBDR (`passes.rs:1273-1330`, `render_live_vehicles_pass`): submit `compiled_vehicles` via `submit_compiled_frames_masked(..., All)` (emitting vehicle `render_shadow_quads` and `render_police_siren_glows` cleanly around it) so `Classic` and Android also gain multi-vehicle instancing.
  - Shadow passes (`passes.rs:3391-3528`): combine room casters (`compiled`) and `tree_frame` (when non-empty) via `submit_compiled_shadow_frames` so standing and falling trees consolidate together across CSM and Spot shadow passes.
  - Record per-frame aggregated `last_scene_submit_stats: SceneSubmitStats` on `LiveWorldRenderer` (exposed via `LiveGameSession::last_scene_submit_stats()`) so live tests can verify exact raw-vs-consolidated draw reduction alongside `engine.last_flush_stats()`.

## Risks / Trade-offs

- **[Risk] Pass 3 Prepass vs Pass 5 `@invariant` depth-equal 1-ULP mismatch on dynamic merged batches** → Mitigation: `uses_per_draw_lights` returns `false` during Prepass, AND Pass 0 dynamic world-space merge is gated strictly on `!engine.desktop_prepass_active() || state.light_count == 0`, ensuring bit-identical group membership and transform paths in Prepass and Pass 5 across all presets including `Custom`.
- **[Risk] Mid-chunk staging flush invalidating `staging.scene_verts`/`scene_indices` or `active_shadow_pass.staged`, or multi-chunk accumulation exceeding `max_storage_buffer_binding_size`** → Mitigation: stage vertices/indices inside each chunk in `draw_3d_instanced`; re-stage cutout BG, shadow pass, texture epoch, and static buffer epoch inside each chunk in `draw_shadow_3d_static_instanced`; flush via `maybe_flush_for_staging_with_objects` whenever accumulated `staging.objects` bytes would exceed `min(MAX_STAGING_BYTES_PER_FLUSH / 2, max_storage_buffer_binding_size / 2)`; verified via multi-chunk test in `gpu_offscreen.rs`.
- **[Risk] Existing golden / pixel-equality tests (`scene_render_golden.rs:1181-1289`, `scene_submit.rs:2579-2862`) breaking** → Mitigation: keep static fallback using `draw_3d_instanced` (local-space `Snorm8x4` normals, exact `diff_px == 0` in `scene_submit.rs`), and update `scene_render_golden.rs:1181-1289` batch-count assertions to verify `accounted_raw_batches()` and `triangles_submitted`.
- **[Risk] Opaque `!z_write_enable` decals (`Pass 0`) or non-additive transparents (`Pass 1`/`Pass 2`) flickering if reordered** → Mitigation: reorder-grouping is strictly restricted to `pass == 0 && state.z_write_enable` and Shadow passes; all `!z_write_enable` Pass 0 decals, all Pass 1 transparents (including `PreSsrEmissive`), and all Pass 2 overlays strictly preserve draw order (coalescing only consecutive identical runs).
