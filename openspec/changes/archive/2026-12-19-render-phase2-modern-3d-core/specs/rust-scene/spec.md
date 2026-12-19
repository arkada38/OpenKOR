# Spec Delta: rust-scene

## MODIFIED Requirements

### Requirement: Static B3D Mesh Cacheability Classification and On-Demand Compilation
`crates/openkor-scene` SHALL classify static `.b3d` draws (`Triangles`/`Polygons` without `RoomEnvLightmap` or dynamic CPU UVs, treating `planar_refl_active` stage 1 as GPU-computed) as `SceneBatchGeometry::Static(StaticMeshKey)` without per-frame allocation, baking grayscale intensity `k` with neutral `alpha = 255` for uniform unlit palette meshes and emitting `unlit_tint_rgba` on `SceneDrawBatch`, while keeping dynamic draws on `SceneBatchGeometry::Dynamic`.

#### Scenario: Static lit, unlit, instanced, and planar-reflection road meshes emit exact keys
- **WHEN** `compile_scene_draws` compiles a `SceneGraph` containing static `Triangles` and `Polygons` nodes (including instanced meshes, untextured `col` materials referencing shared weather palette slots `4` or `8` with per-vertex intensity `k` and translucent `base_alpha`, single/two-stage `ClusterTexture` materials, `mat_road*` with `planar_refl_active` stage 1, and `intensity_enabled` on/off) before and after mutating shared palette slots `4` and `8`
- **THEN** each eligible draw emits a stable `SceneBatchGeometry::Static(key)` independent of transient weather palette RGB values, `SceneDrawBatch::unlit_tint_rgba` carries `[base_col.r, base_col.g, base_col.b, base_alpha]`, `compile_static_mesh_into` bakes `mp_color([1.0, 1.0, 1.0], k, 1.0)` preserving per-vertex `k` without squaring `base_alpha`, and zero per-frame vertex/index allocations occur

#### Scenario: Dynamic-UV, room-env, and procedural batches stay dynamic
- **WHEN** `compile_scene_draws` processes a mesh with scrolling/rotating/wave or non-planar `env` UVs, a `RoomEnvLightmap` stage, a `$$TreeGenerator1` procedural tree, a `$$People` billboard, an `EffectPool` particle, or a `GlareEmitterDesc`
- **THEN** each such draw emits `SceneBatchGeometry::Dynamic { vertices, indices }` with up-to-date per-frame vertices and indices without attempting static caching

## ADDED Requirements

### Requirement: Read-Only Scene Overrides for Multi-View Visibility and Compilation
`crates/openkor-scene` SHALL provide a deterministic `BTreeMap`-backed `SceneOverrides` container (overriding node local matrices, switch slots, hidden flags, `EnvFog`, `Light`, and stage-0/stage-1 material reflect/color overrides) consumed by read-only `collect_visible_interpolated_with_overrides` and `compile_scene_draws_with_overrides` without mutating `SceneGraph` or introducing non-deterministic iteration order.

#### Scenario: Multi-view traversal applies transform, switch, visibility, fog, light, and material overrides without mutating SceneGraph
- **WHEN** a caller populates `SceneOverrides` with a vehicle wheel matrix override (including recursive `matrix_parent` / `Instance` chains), a `Faza8Key`/`ILLUM_LEVEL`/`refer_*` switch override, a hidden exterior truck override, an `EnvFog` (`sky_env`) and `Light` (`sun_lamp`/`moon_lamp`) override, and a stage-1 `att_idx` (`mat_refl_road`) wet-road material override, then runs `collect_visible_interpolated_with_overrides` and `compile_scene_draws_with_overrides` against `&SceneGraph`
- **THEN** both `GlobalLightWalk` and `VisibilityWalk` plus `compile_material_state_with_overrides` reflect every override identically to temporary `SceneGraph` mutation, empty `SceneOverrides` matches the non-override path bit-for-bit, and `&SceneGraph` remains completely unmutated and deterministic
