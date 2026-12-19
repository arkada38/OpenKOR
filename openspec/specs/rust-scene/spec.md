# rust-scene Specification

## Purpose

Provides the pure-Rust, `#![forbid(unsafe_code)]`, headless scene graph, room/portal/cluster hierarchy, transform propagation, spatial collision/ray/sweep query engine, camera/particle/fader world objects, read-only visibility/LOD culling, D3D7-parity material/UV/8-light compiler, and 3D/sprite/backdrop draw-batch compiler in `crates/openkor-scene` without GPU, audio, UI, or FFI dependencies.

## Requirements

### Requirement: Headless crate layering and deterministic scene graph assembly
`crates/openkor-scene` SHALL enforce `#![forbid(unsafe_code)]`, depend exclusively on `openkor-math`, `openkor-vfs`, `openkor-formats`, and `openkor-terrain`, and assemble parsed `.b3d`/`.res`/`.ovl` clusters into a deterministic `SceneGraph` with typed generational/newtype IDs, `BTreeMap`-backed name indices, multi-slot child hierarchies, cross-cluster name/portal/switch linking, and merged bounding spheres.

#### Scenario: Assemble retail clusters with deterministic lookup and portal linking
- **WHEN** retail `.b3d`, `.res`, and `.ovl` clusters (such as `ENV/ap.b3d`, `ENV/aa.b3d`, `COMMON/trucks.b3d`) are loaded into `SceneGraph`
- **THEN** all nodes, rooms, switches, `refer_*` targets, road-control `way*` paths, and cross-room `room:obj` portals link deterministically regardless of run order, and merged bounding spheres match `Sce_ChildBounds`

#### Scenario: Crate DAG and audit compliance
- **WHEN** `python tools/rust_audit.py` and `cargo tree -p openkor-scene` run
- **THEN** `openkor-scene` reports zero `unsafe` code, zero forbidden GPU/audio/UI/FFI dependencies, zero stdout/stderr prints, and zero `HashMap`/`HashSet` iteration-order dependencies

### Requirement: Hierarchical transform propagation and interpolation pose slots
`crates/openkor-scene` SHALL evaluate hierarchical world transforms matching `Node_GetWorld` (local-only, world-only, and parent-composed matrix modes) and store `(prev, curr)` dynamic pose pairs (`DynamicPoseSlot`) per mutable transform node for future frame-rate-independent render interpolation.

#### Scenario: Transform composition matches Node_GetWorld and interpolates cleanly
- **WHEN** nested matrix nodes with modes `0`, `1`, and `2` are evaluated via `node_world_matrix`, or a `DynamicPoseSlot` is advanced across simulation ticks and sampled at alpha `0.0`, `0.5`, and `1.0`
- **THEN** `node_world_matrix` matches C++ `Node_GetWorld` within `1e-5`, and `DynamicPoseSlot::interpolate` returns exact endpoints at `0.0`/`1.0` and smooth linear/orthonormal intermediate poses at `0.5`

### Requirement: Retail-parity volume, sweep, ray, portal, and terrain spatial queries
`crates/openkor-scene` SHALL implement retail-parity spatial queries covering `Volume_Contains` (kinds `0..5`), `Shape_SweepHit` (kinds `0..7`), `Poly_SweepHit`, `Poly_SweepEdges`, `Wall_SweepHit`, `Obj_RayHit`, `Face_RayHit`, cross-room portal hits, `Slot_SegmentCast`, `Slot_CastRay` (including nearest-hit flag `8` and room-transition flag `2`), `Sce_PlaneOrder`, transform/instance hit dispatch, and a terrain callback hook (`$$CollisionOfTerrain`) delegating to `openkor-terrain`.

#### Scenario: Formula and golden-vector parity against C++ scene spatial primitives
- **WHEN** synthetic edge-case fixtures (spheres, cylinders, planes, convex polygons, polygon edges/corners, vertical walls, portal quads, volume splits, BSP plane ordering, nearest-hit flag `8`, room transitions, nested transforms, and self-owner exclusion) are evaluated by `openkor-scene` against golden reference outputs derived from `src/engine/scene.cpp` (with zero new FFI exports in `crates/legacy-ffi`)
- **THEN** hit flags, hit points, hit normals, hit material/info payloads, and room-transition names match within `1e-4` on every case

#### Scenario: Terrain callback delegates cleanly to openkor-terrain
- **WHEN** a ray or sphere sweep traverses a kind-40 callback node whose `event_fn` target is `$$CollisionOfTerrain` with a `TerrainCollisionHook` implementation backed by `openkor_terrain::collision::segment_hits`
- **THEN** the query passes untransformed world segment endpoints and returns the exact terrain surface hit point, normal, and material without requiring global state or C++ pointers

### Requirement: Read-only frustum, portal, and LOD visibility traversal
`crates/openkor-scene` SHALL provide pure read-only visibility traversal matching `View_SphereClip`, `Clip_InFront`, `Render_PortalView` (frustum quad clipping, NDC box narrowing, behind-eye fallback, mirror flag, and max depth cap), `Lod_Draw` (modes `0`, `1`, and `2` with optional fade alpha), and `Sce_5f8f10` volume LOD, emitting a deterministic draw packet list without mutating simulation state.

#### Scenario: Frustum clipping, portal narrowing, and LOD selection match retail behavior
- **WHEN** visibility traversal runs on test camera matrices, bounding spheres (inside, straddling, outside, zero-radius), portal quads (front-facing, back-facing, clipped, behind-eye, mirror), and multi-level LOD/volume nodes
- **THEN** clip bitmasks (`0`, `1..32`, `31`, `64`), narrowed portal view matrices, selected LOD slots/fade alphas, and emitted draw packets match `renderer.cpp`/`scene.cpp` without mutating scene transforms or simulation flags

### Requirement: C++ scene seam isolation with zero new FFI exports
External C++ translation units (`scenario.cpp`, `dev_menu.cpp`, `game_shell.cpp`, `truck_world_host_bridge.cpp`, and targeted runtime orchestration paths in `framework.cpp`) SHALL access scene nodes, rooms, clusters, overlay sizes, cameras, sound-instance status, and spatial/event queries through `src/engine/scene_seam.h` opaque handles and POD snapshots without exposing `clusters.h` or `scene.h` struct layouts, adding zero exports to `crates/legacy-ffi`.

#### Scenario: External callers decouple from raw scene and cluster structs
- **WHEN** `scenario.cpp`, `dev_menu.cpp`, `game_shell.cpp`, and `truck_world_host_bridge.cpp` are compiled and audited
- **THEN** none of those files includes `clusters.h` or `scene.h` directly or references raw `CluNode`, `CluLeafBase`, `CluNodeBase`, `CluRoom`, `CluClusterFile`, `CluDoorNode`, `CluOverlayItem`, `CluCamera`, `SceInstanceNode`, `SceQuery208`, `SceInts3`, `SceSoundInst`, `Ht2SceneNodeView`, `ht2::sce::`, or `ht2::clu::`, while `renderer.cpp` and `oracle.{h,cpp}` remain verified free of scene-graph struct accesses

#### Scenario: Zero new FFI exports and standalone seam test coverage
- **WHEN** `crates/legacy-ffi` is checked against the pre-change baseline and `test_scene_seam` runs under CTest
- **THEN** `crates/legacy-ffi` has zero added exports or LOC, and `test_scene_seam` links `src/engine/scene_seam.cpp` standalone without engine stubs to verify opaque node metadata, matrix/switch/flag helpers, overlay sizes, camera helpers, and null-handle safety

### Requirement: Dynamic cluster mounting, entity placement, and BSP/portal splitting
`crates/openkor-scene` SHALL support dynamic cluster mounting, unmounting (with bidirectional cross-cluster portal unlinking, duplicate-name shadowing restoration, and append-only `NodeId`/`ClusterId` stability with internal split-piece slot reuse), cluster refcount transitions (`0->1` / `1->0`), child attach/detach (auto-cleaning split siblings), room insertion with BSP/portal straddle splitting, world-matrix relocation, switch/flag/light updates, and retail-exact `probe_walk`.

#### Scenario: Cluster mount, unmount, duplicate-name shadowing, and refcount lifecycle stay deterministic
- **WHEN** two clusters linked by a cross-cluster portal share a duplicate node name and one cluster is unmounted or refcount-cycled between `0` and `1`
- **THEN** `acquire_cluster`/`release_cluster` report exact `0->1` and `1->0` residency edges, unmounting clears incoming `resolved_target` links, restores lookup of surviving identically named nodes in other clusters without invalidating surviving `NodeId`s, and spatial/visibility traversals skip tombstoned nodes

#### Scenario: Room insertion splits straddling instances and detach cleans up pieces
- **WHEN** a dynamic `Instance` node is placed via `place_world_relink` or `insert_into_room` straddling a `PlaneOrder` BSP plane or a `Portal` opening and is subsequently detached or moved to another room
- **THEN** a split sibling (referencing the original instance with opposing `clip_plane` on both nodes) is inserted into the opposite BSP side or target room when splitting is enabled, and detaching or relinking clears `clip_plane` and recycles the internal split sibling without leaking orphan nodes

#### Scenario: Runtime node mutations and retail-exact probe_walk match C++ semantics
- **WHEN** `apply_matrix` (modes `0`, `1`, `2`), `select_switch` (with `refer_*` indirection), `set_node_hidden`, `set_light_color` (`extra[0..3]`), `set_light_alpha` (`color[3]`), `reap_pending_deletes`, and `probe_walk` (exact retail kind/flag dispatch) are invoked on a `SceneGraph`
- **THEN** local/world transforms, `DynamicPoseSlot` `(prev, curr)` pairs, effective switch slots, visibility/collision skip flags, light RGB/alpha/`global_pass` behavior, and triggered `B3dInts3` payloads match `scene.cpp` and `framework.cpp`

### Requirement: Headless TV and chase camera controllers with scene occlusion
`crates/openkor-scene` SHALL provide pure-Rust headless `TvCamera` (modes `0..=5`, follow lag, variable-speed circle orbit, road `WayPath` framing, shot cycling with trackside proximity, and timers), `ChaseCamera` (wheel offset, zoom/orbit limits, exponential smoothing, and smoothed look-at), persistent `CamAvoidState` hysteresis, `trace_ray_pushout`, `cam_avoid_objects`, and `compute_pyramid_fov` operating over `&SceneGraph` without global state or GPU dependencies.

#### Scenario: TV camera modes and shot cycling match retail world_objects behavior
- **WHEN** `TvCamera` steps across follow (`mode 1`), circle (`mode 2`), road-path (`modes 3/4` with ground ray), trackside (`mode 5` within `20.0` units), and timeout transitions
- **THEN** camera poses, look-at aim matrices, room tracking, and shot-cycle order `[2, 4, 1, 0, 3, 1]` match `world_objects.cpp` formulas deterministically

#### Scenario: Chase camera smoothing and occlusion push-out avoid geometry with hysteresis
- **WHEN** `ChaseCamera::step`, `trace_ray_pushout`, and `cam_avoid_objects` run against a `SceneGraph` with neighbor nodes, blocking walls, or portals
- **THEN** zoom respects trailer vs non-trailer thresholds (`8..15` vs `18..25`), `trace_ray_pushout` pushes contacts back by `1.01 * radius` (resetting to start on the 10th hit), and `cam_avoid_objects` preserves cross-frame turn hysteresis in `CamAvoidState` and selects an unobstructed probe pose

### Requirement: Headless particle effects, glow frustum cones, switch animators, and fading lights
`crates/openkor-scene` SHALL provide deterministic headless `EffectPool` simulation covering all retail `WobEffect` kinematics (billboard size animation, drift/drag, leaf wind, swirl, smoke, smoke puff duration override, spark counter, ballistic flake/piece with trail spawns, circular/blow puffs, splash drift, and fade alpha curves) using injected RNG, `VehGlowTable` (50-slot 6-plane frustum cones), `SwitchAnimator`, and `FaderManager` (`"ThrowLamp"` global-pass fading point lights).

#### Scenario: Effect kinematics, glow cone clipping, and switch animation are deterministic
- **WHEN** `EffectPool::step_all`, `VehGlowTable` (`cone_set_planes`, `clip_segment`, `distance_ratio`, `pack`), and `SwitchAnimator::step` run with deterministic RNG and timestep inputs
- **THEN** particle positions, UV spins, quad dimensions, spark counts, spawned trail descriptors (including `n == 1` safety), clipped cone entry ratios, and selected switch frames match `world_objects.cpp` identically across runs

#### Scenario: FaderManager spawns, decays, and cleans up fading point lights in SceneGraph
- **WHEN** `FaderManager::start` is called with `NaN`, `< 0.05`, `0.5`, and `1.5` strength, then stepped across `[start_time, start_time + duration]` and past expiry (including `duration <= 0.0`)
- **THEN** `NaN` and sub-threshold spawns are ignored, strength above `1.0` clamps to `1.0`, valid faders attach global-pass (`i140 == 1`) `"ThrowLamp"` point lights to the scene container, decay `color[3]` linearly as `1.0 - (t - t0) / duration`, and detach/tombstone the light node once expired

### Requirement: Generic Callback-Backed Camera Occlusion, Chase Step, and Fader Lifecycle
`crates/openkor-scene` SHALL expose callback-driven `cam_avoid_objects_with<R, F>`, `ChaseCamera::step_with<R, F>` (distinguishing `car_node_mat` from `car_body_mat`, Phase 1 vs Phase 2 skip flags, and retail `WorldObj_Reset` seeding), generic `FaderList<H>` (`start_with`, `step_with`, `clear_with`), and retail-exact `VehGlowTable` (`MAX_CONES` guard, active-only upsert, `clip_and_ratio_active`, `clear`).

#### Scenario: Generic camera avoidance, fader list, and glow clip/ratio match retail behavior identically
- **WHEN** `ChaseCamera::step_with` / `reset_with` (with `CamAvoidState`), `FaderList::start_with`/`step_with`/`clear_with`, and `VehGlowTable::upsert`/`clip_and_ratio_active`/`pack`/`clear` execute against synthetic room/probe closures and 4-corner frustum queries
- **THEN** chase camera poses, push-out hysteresis, NaN-safe clamping, fader strength threshold/clamping/linear decay/expiry, active-only upsert preserving prior-frame `hit_count`, and 4-corner clip ratios + `hit_count` increments match `world_objects.cpp` identically

### Requirement: Retail-Parity Sharp-Point and Sharp-Sphere Enumeration on SceneGraph
`crates/openkor-scene` SHALL provide `SceneGraph::query_sharp_points(root, center, radius)` matching `Enum_56f3f0`, `Enum_56f650`, `Enum_SharpCallback`, and `Sce_Visit` (`src/truck/helicopter.cpp`, `src/engine/scene.cpp`): returning up to 30 non-hidden kind-9 `"sharp*"` wall-chain triggers within `radius + trigger_radius`, resolving world frames from kind-4 parents or active kind-17 instances, descending hidden groups per `Sce_Visit`, and clamping visible kind-18 switches.

#### Scenario: Sharp-point enumeration handles instances, switches, hidden flags, and 30-entry cap
- **WHEN** `SceneGraph::query_sharp_points` traverses a room containing `"sharp*"` wall-chain triggers inside kind-4 transform groups (with and without `world_node`), non-hidden/hidden/probe-skip kind-17 instances, visible/hidden/empty kind-18 switches, and >30 nearby triggers
- **THEN** hidden triggers (`flags & 1`) and hidden/probe-skip instances (`flags & 1` or `8`) are skipped, kind-4 parents with no `world_node` use identity, visible switches descend only into their clamped active slot, radii (`info.b * 0.01`) match `Enum_56f650`, and results cap deterministically at 30 entries

### Requirement: Portal, fog, noz, and light lexical scoping in read-only visibility traversal
`crates/openkor-scene` visibility traversal SHALL compute `i64`-widened `12.20` fixed-point portal viewports and pixel/projection remaps matching `Render_SetDeviceView`, preserve each packet's portal view slot, lexically scope `EnvFog`, `"noz*"` `Group` Z-overrides, and `enabled` local `Light` nodes around their subtrees, collect unculled `enabled` `global_pass` lights across non-mirror portals, scope room `env` metadata per room, and support `(prev, curr)` `alpha` pose interpolation.

#### Scenario: Nested portals, EnvFog, noz groups, room env, and local vs global lights scope cleanly
- **WHEN** `collect_visible_interpolated` traverses portal-linked rooms (including QHD/4K/5K viewports and rear-view cameras) containing nested `EnvFog` groups, `"noz*"` groups, `enabled`/disabled local and `global_pass` lights, and room environment parameters at `alpha` in `{0.0, 0.5, 1.0}`
- **THEN** narrowed portal viewports match `Render_SetDeviceView` without overflow or false clamping, `EnvFog`/`"noz*"`/local-light scopes apply only inside their subtrees, disabled lights are ignored, `RoomEnvMap` resets across portals, global lights cross non-mirror portals within `1000.0` units, and `SceneGraph` is unmutated

### Requirement: Headless D3D7-parity material, multi-stage combiner, UV, camera, and 8-light compiler
`crates/openkor-scene` SHALL compile headless material, 2-stage combiner (`par_idx`/`att_idx`, `!bump_env_supported` `bumpcoord`->`wave` fallback, `/256` `usecol`, `>0.99` opacity snap, planar road reflection, room `env` lightmap), per-vertex UV/alpha (`move`, `rot`, `env` `0..=3`, `wave`, room projection, col-1 distance alpha), Z-up-to-LH Hor+ camera, fog, and `D3DLIGHTTYPE`-ranked 8-light descriptors (`210`/`130`/`70` static priority) without `wgpu` or FFI dependencies.

#### Scenario: Material stage chains, UV generators, and 8-light priority ranking match retail formulas
- **WHEN** the material and lighting compilers evaluate quality/attachment chains, `bumpcoord` fallback, cutout/alpha/Z/fog/clamp flags, `mat_refl_road`, animated/environment/wobble UVs, Z-up cameras, and >8 mixed directional/point/spot/fading lights
- **THEN** stage ops, blend/depth/fog states, planar reflection flags, generated UVs (via `safe_acos`) and col-1 alphas, Hor+ matrices, and top-8 light ranking (retaining directional sun/moon at `115 + (1 - dist_xy/far_clip)*75` + `2*Cl_Lum` above spots/points) match retail within `1e-5`

### Requirement: Read-only mesh, billboard, EffectPool, glare-flare, and sky/backdrop batch compiler
`crates/openkor-scene` SHALL compile a `VisibilityFrame`, `&SceneGraph`, `&EffectPool`, and glare descriptors into deterministic headless 3D/sprite draw batches (`u16` indices, material/light/fog/cull/view state, and 2D backdrop strips + fill bands) covering `.b3d` meshes (`aux_idx` materials, `intensity`-gated fixed-light baking, `((flags & 4) != 0) ^ mirror_parity` `Cw`↔`Ccw` culling, sorted reverse order), billboards/particles (`mirror_parity` reversal), `Fx_GlareDraw`, and sky/backdrop poses.

#### Scenario: Retail room meshes, billboards, particles, cone glares, and sky/backdrop compile cleanly
- **WHEN** the batch compiler runs on retail rooms (`ENV/ap`, `ENV/aa`, `COMMON/trucks`) and synthetic scenes with polygons/odd-even strips/triangles, `flags & 4` and mirrored portals, `intensity` on/off, `EffectPool` upright/camera-facing/tinted/opaque particles, `Fx_GlareDraw` glares, sky overrides, and `Backdrop_Place` strips
- **THEN** all batches emit in-range `u16` indices, exact `Cw`/`Ccw` cull modes (`Never` `None`), fixed-light baking only when `!intensity`, retail-matching sprite/glare quads, fog-disabled `far_z=30000` sky poses, top/bottom backdrop fill bands, and zero simulation mutations

### Requirement: V8U8 Bump-Link Skipping, Cross-Cluster Room Lightmaps, and External Global Light Injection
`crates/openkor-scene` SHALL skip `TxrPixelFormat::V8U8` attachment links in material compilation (propagating `force_wave_uv`), tag `StageTextureSource::RoomEnvLightmap` with its owning `ClusterId`, and support injecting external global `SceneLightDesc` lights into `compile_scene_draws_with_lights` so weather sun/moon and vehicle spotlights rank deterministically through `choose_top_lights`.

#### Scenario: Retail mat_sea0 skips V8U8 mat_bump_water to bind mat_refl_water and external lights rank cleanly
- **WHEN** `compile_material_state` compiles a 3-material chain where the middle attachment uses a `V8U8` texture without an explicit `bumpcoord` flag, and `compile_scene_draws_with_lights` compiles a lit mesh with an external directional sun light and vehicle spotlights
- **THEN** stage 1 skips the `V8U8` bump material and binds the trailing reflection material with `force_wave_uv`, `RoomEnvLightmap` records the room's `ClusterId`, and external lights participate in `light_reaches_sphere` and top-8 priority ranking

### Requirement: Visibility Collection of B3D SoundSource and Callback Nodes
`openkor-scene/src/visibility.rs` SHALL collect visible `SceneNodeKind::SoundSource` (B3D Kind 25 ambient audio emitters) and `SceneNodeKind::Callback` nodes (`$$People`, `$$DynamicGlow`, `$$StaticGlow`, `$$WeldingSparkles`) into `VisibleFrame` without mutating simulation state.

#### Scenario: Visible Kind 25 SoundSource nodes are reported in VisibleFrame
- **WHEN** visibility traversal visits a non-hidden `SceneNodeKind::SoundSource` node inside the view frustum or audible range
- **THEN** `VisibleFrame` records its sound name, world position, and min/max attenuation radii for downstream `openkor-audio` presentation.

#### Scenario: Visible People, Glow, and Welding Callback nodes emit DrawPackets
- **WHEN** visibility traversal visits a non-hidden `SceneNodeKind::Callback` node named `$$People`, `$$DynamicGlow`, `$$StaticGlow`, or `$$WeldingSparkles` within the frustum
- **THEN** `VisibleFrame` emits a typed `DrawPacket` carrying its world matrix, clip flags, and scope state without affecting deterministic scene/simulation state.

### Requirement: Wet-Road Reflection Flag, Sky_LightColours, and Spring Tree Sway Compilation
`openkor-scene` SHALL honor runtime `0x2000` reflection flags on `mat_refl_road` (`BlendFactorAlpha` + `stage1_planar_refl`), apply `Sky_LightColours` (`sky + 0.5 * (sun + amb)`) tinting and optional presentation-only `Sign_Swing` spring offsets to compiled `$$TreeGenerator1` batches, and support Layer 2 `kind = 1` vertical headlight beam glares.

#### Scenario: Dry vs wet mat_refl_road modulates BlendFactorAlpha texture factor
- **WHEN** `mat_refl_road` has flag `0x2000` set with `reflect = 0.0` (dry) versus `reflect = 0.2` (rain)
- **THEN** `compile_material_state` selects `BlendFactorAlpha` with `texture_factor` alpha `0` when dry and `51` when wet, enabling `stage1_planar_refl` without breaking Oracle determinism.


### Requirement: Cluster Road Material Palette Slot Override
`SceneGraph` MUST expose a deterministic helper that applies palette color index `4` (`root_palette_grey`) to every valid `SceneCluster::road_materials[0..6]` slot across mounted clusters and returns the previous `(ClusterId, usize, i32)` entries for clean restoration.

#### Scenario: Road material color index 4 applies and restores cleanly
- **WHEN** a mounted cluster records road material indices in `road_materials[0..6]`
- **THEN** applying the override sets `material.color = 4` on each recorded road material and restoring the saved records returns every material's original palette index.

### Requirement: Tick-Boundary Dynamic Pose Lifecycle and Scale-Safe Matrix Interpolation
`SceneGraph` SHALL provide `begin_sim_tick()` (O(K) over mutated dynamic `Matrix` nodes) and `snap_dynamic_poses()` (snapping all live `Matrix` nodes to `prev == curr` on load/reset) while preserving standalone `apply_matrix(..., false)` compatibility, and `DynamicPoseSlot::interpolate` SHALL preserve per-row scale magnitudes and fall back to `self.curr` on degenerate ~180° antipodal midpoints.

#### Scenario: Multi-write ticks preserve start-of-tick prev and stationary stops snap cleanly
- **WHEN** `SceneGraph::begin_sim_tick()` starts Tick 1, a dynamic `Matrix` node receives two `apply_matrix(..., false)` updates `A -> B1 -> B2`, and `begin_sim_tick()` then starts Tick 2 with no further updates to that node
- **THEN** during Tick 1 `node_world_matrix_interpolated(..., 0.5)` blends between `A` and `B2`, and during Tick 2 `node_world_matrix_interpolated(..., 0.5)` returns exact `B2` with zero backward jitter

#### Scenario: Boot/load snap covers pre-tick nodes and scaled/180-degree poses interpolate safely
- **WHEN** `snap_dynamic_poses()` runs after pre-tick `place_world_relink` placements, or `DynamicPoseSlot::interpolate(0.5)` runs on a `2.0x` scaled matrix or a `180°` opposite-facing wheel rotation
- **THEN** `snap_dynamic_poses()` sets `prev == curr` for every live `Matrix` node including pre-tick placements, scaled interpolation retains `2.0x` row lengths, and degenerate antipodal rotation returns `self.curr` without flattening

### Requirement: Unclipped Frustum Culling for Visible Boundary-Straddling Dynamic Instances (`DEV-022`)
When traversing a dynamic `Instance` (`owner_tag.is_some()` and `transform_node.is_some()`) through a narrowed non-mirror room portal, `crates/openkor-scene` SHALL test its bounding sphere against the narrowed portal frustum, and if visible SHALL traverse its target subtree using the unclipped base view (`views[0]`). Planar mirror portals (`portal.mirror == true`) SHALL keep narrowed portal culling.

#### Scenario: Vehicle straddling a non-mirror room portal retains protruding parts while off-portal vehicles remain culled
- **WHEN** `collect_visible` traverses a non-mirror portal into an adjacent room containing two dynamic vehicle instances — one intersecting the portal frustum with a child mesh protruding outside the portal window (but inside the base camera view), and another wholly outside the portal window
- **THEN** the off-portal vehicle is culled completely, while the straddling vehicle emits packets for both its in-portal and protruding child meshes using `view_idx == 0`

#### Scenario: Planar mirror portal keeps narrowed portal culling for reflected dynamic instances
- **WHEN** `collect_visible` traverses a `portal.mirror == true` portal containing a dynamic vehicle instance with a child mesh protruding outside the mirror quad
- **THEN** the protruding child mesh remains culled by the narrowed mirror portal frustum

### Requirement: 32-bit scene draw indices and unbounded high-poly mesh compilation
`crates/openkor-scene` SHALL store compiled draw batch indices as `Vec<u32>` and mesh node material indices as `i32`, SHALL compile polygon faces, indexed triangle meshes, and flat-face strips exceeding `65535` vertices without 16-bit truncation, and SHALL raise the per-frame glow compilation headroom cap (`MAX_GLOWS`) to at least `1024`.

#### Scenario: High-poly polygon and triangle meshes with > 65535 vertices compile with exact 32-bit indices
- **WHEN** `compile_scene_draws` compiles a vertex group with `> 65535` vertices referenced by polygon faces or indexed triangle faces
- **THEN** all faces emit valid `Vec<u32>` triangle indices referencing vertices beyond `65535` without silently dropping geometry or wrapping indices

#### Scenario: Dense scenes with > 100 glow emitters compile without premature truncation
- **WHEN** a visible scene frame contains between `101` and `1024` valid glow callbacks
- **THEN** all emitters up to the raised cap compile into glow descriptors deterministically

### Requirement: Uniform alpha-channel material compilation for 16-bit and 32-bit formats
`crates/openkor-scene` SHALL enable alpha blending, stage-1 `Modulate` alpha, and `BlendTextureAlpha` in `compile_material_state` for every texture format reporting `TxrPixelFormat::has_alpha_channel()` (`Argb4444` and `Argb8888`) while keeping opaque 24-bit/32-bit `Xrgb8888` textures unblended unless explicit `transp` or LOD fade applies.

#### Scenario: 32-bit Argb8888 textures activate blending and stage-1 combiners identically to Argb4444
- **WHEN** `compile_material_state` compiles a material binding a stage-0 or stage-1 `Argb8888` texture (without `alphamirr` or `reflect` override) versus a `24/32-bit Xrgb8888` texture
- **THEN** `Argb8888` enables `alpha_blend_enable`, stage-1 `BlendTextureAlpha` (and `Modulate` alpha with flag `64`), while `Xrgb8888` stays opaque and honors `"ttx"` color keying

### Requirement: Static B3D Mesh Cacheability Classification and On-Demand Compilation
`crates/openkor-scene` SHALL classify static `.b3d` draws (`Triangles`/`Polygons` without `RoomEnvLightmap` or dynamic CPU UVs, treating `planar_refl_active` stage 1 as GPU-computed) as `SceneBatchGeometry::Static(StaticMeshKey)` without per-frame allocation, baking grayscale intensity `k` with neutral `alpha = 255` for uniform unlit palette meshes and emitting `unlit_tint_rgba` on `SceneDrawBatch`, while keeping dynamic draws on `SceneBatchGeometry::Dynamic`.

#### Scenario: Static lit, unlit, instanced, and planar-reflection road meshes emit exact keys
- **WHEN** `compile_scene_draws` compiles a `SceneGraph` containing static `Triangles` and `Polygons` nodes (including instanced meshes, untextured `col` materials referencing shared weather palette slots `4` or `8` with per-vertex intensity `k` and translucent `base_alpha`, single/two-stage `ClusterTexture` materials, `mat_road*` with `planar_refl_active` stage 1, and `intensity_enabled` on/off) before and after mutating shared palette slots `4` and `8`
- **THEN** each eligible draw emits a stable `SceneBatchGeometry::Static(key)` independent of transient weather palette RGB values, `SceneDrawBatch::unlit_tint_rgba` carries `[base_col.r, base_col.g, base_col.b, base_alpha]`, `compile_static_mesh_into` bakes `mp_color([1.0, 1.0, 1.0], k, 1.0)` preserving per-vertex `k` without squaring `base_alpha`, and zero per-frame vertex/index allocations occur

#### Scenario: Dynamic-UV, room-env, and procedural batches stay dynamic
- **WHEN** `compile_scene_draws` processes a mesh with scrolling/rotating/wave or non-planar `env` UVs, a `RoomEnvLightmap` stage, a `$$TreeGenerator1` procedural tree, a `$$People` billboard, an `EffectPool` particle, or a `GlareEmitterDesc`
- **THEN** each such draw emits `SceneBatchGeometry::Dynamic { vertices, indices }` with up-to-date per-frame vertices and indices without attempting static caching

### Requirement: SceneGraph Cluster and Node Payload Reclamation
`SceneGraph` SHALL release heap-allocated geometry, polygon, material, group, room-descriptor, overlay, and name buffers immediately when clusters are unmounted or dynamic nodes are destroyed, prune `dirty_pose_nodes`, and avoid full-graph node scans on cluster teardown while keeping non-generational `NodeId` and `ClusterId` monotonic (restricting slot recycling to internal `split_piece == true` nodes).

#### Scenario: Unmounting clusters and destroying dynamic nodes reclaims heap payloads without ABA hazards
- **WHEN** map clusters are repeatedly mounted and unmounted and dynamic vehicle nodes are spawned and destroyed
- **THEN** dead clusters clear their material/group/room/overlay/node-list collections, dead nodes drop their geometry payloads and name/slot buffers, stale external `NodeId` references continue resolving to `None` cleanly (no ABA), and Oracle v2 snapshots remain bit-exact

### Requirement: Optional "No LOD" Full-Detail Visibility Override
`LodConfig` SHALL include `no_lod: bool` (default `false`); when `no_lod == true`, `select_lod_slot` (`Lod_Draw`) SHALL select the highest-detail slot without fade blending (`n - 1` for `mode == 1` while preserving its `le_or_nan(dist + q, 1.0)` behind-camera/NaN guard, `0` for `mode == 0` and other modes) and `select_volume_lod` (`Sce_5f8f10`) SHALL force slot `0` on unnamed `SphereInside` volume LODs while leaving named room/trigger volumes and retail `no_lod == false` behavior untouched.

#### Scenario: No LOD retains full vehicle and prop detail across distance without altering named volumes
- **WHEN** `select_lod_slot` (modes `0`, `1` both in-front and behind camera/NaN, and `2` with `fade = true`) and `select_volume_lod` (for an unnamed `SphereInside` truck-detail volume vs a named `SphereInside` trigger volume and a non-sphere volume) run with `LodConfig { no_lod: true, .. }` at far distances
- **THEN** `select_lod_slot` returns `None` for behind-camera/NaN `mode == 1`, otherwise returns `primary_slot = n - 1` (`mode == 1`) or `0` (`mode == 0`/`2`) with `primary_alpha = 255` and `fade_neighbor = None`, `select_volume_lod` returns slot `0` for the unnamed `SphereInside` volume with slot-0 children while preserving normal `volume_contains` selection for named or non-sphere volumes, and `no_lod == false` remains bit-identical to retail

### Requirement: Read-Only Scene Overrides for Multi-View Visibility and Compilation
`crates/openkor-scene` SHALL provide a deterministic `BTreeMap`-backed `SceneOverrides` container (overriding node local matrices, switch slots, hidden flags, `EnvFog`, `Light`, and stage-0/stage-1 material reflect/color overrides) consumed by read-only `collect_visible_interpolated_with_overrides` and `compile_scene_draws_with_overrides` without mutating `SceneGraph` or introducing non-deterministic iteration order.

#### Scenario: Multi-view traversal applies transform, switch, visibility, fog, light, and material overrides without mutating SceneGraph
- **WHEN** a caller populates `SceneOverrides` with a vehicle wheel matrix override (including recursive `matrix_parent` / `Instance` chains), a `Faza8Key`/`ILLUM_LEVEL`/`refer_*` switch override, a hidden exterior truck override, an `EnvFog` (`sky_env`) and `Light` (`sun_lamp`/`moon_lamp`) override, and a stage-1 `att_idx` (`mat_refl_road`) wet-road material override, then runs `collect_visible_interpolated_with_overrides` and `compile_scene_draws_with_overrides` against `&SceneGraph`
- **THEN** both `GlobalLightWalk` and `VisibilityWalk` plus `compile_material_state_with_overrides` reflect every override identically to temporary `SceneGraph` mutation, empty `SceneOverrides` matches the non-override path bit-for-bit, and `&SceneGraph` remains completely unmutated and deterministic

### Requirement: Global Subtree Lamp Promotion and Read-Only OffscreenLamps Frustum Query
`crates/openkor-scene` SHALL track per-node `has_light_in_subtree` flags (recomputed to a fixed point across `Instance` links) and expose a read-only `collect_cluster_lights_in_frustum` query honoring `LayeredOverrides` that collects enabled `Point`/`Spot` lights (`global_pass` true or false, with finite linear-only ranges `<= 250 m`) intersecting the camera frustum even when offscreen, excluding specified outer roots and deduplicating deterministically.

#### Scenario: Offscreen, linear-only, behind-camera Lod, and instanced streetlamps illuminate frustum without mutating SceneGraph
- **WHEN** a `SceneGraph` mounts a map cluster containing a `global_pass == false` streetlamp behind the camera (including inside a `mode == 1` `Lod` node), a linear-only (`att2 == 0, att1 > 0`) lamp, an `Instance` lamp whose target resides in excluded `COMMON`, an `ILLUM_LEVEL`-switched lamp toggled on via `SceneOverrides`, and an excluded `COMMON` sky-dome `sky_lamp`
- **THEN** `collect_cluster_lights_in_frustum` returns the behind-camera, `Lod`, finite-range linear-only, instanced, and switch-enabled world lamps with exact world transforms and `<= 250 m` radii, skips excluded `COMMON` root sky lights and disabled switches, deduplicates repeated visits deterministically, and leaves `&SceneGraph` unmutated

### Requirement: Procedural Tree Spherical-Crown Normals and Lit Foliage Mode
`crates/openkor-scene` SHALL compute deterministic outward spherical-crown normals blended toward `+Z` on `$$TreeGenerator1` canopy vertices (and radial outward normals on trunk prism vertices), and when `DrawCompileOptions::lit_procedural_trees` is enabled SHALL emit lit tree batches (`lighting_enable == true`, `color_vertex == true`) carrying vertical ambient-occlusion vertex colors (`1.0 / 0.84 / 0.66`) instead of pre-baked `Sky_LightColours`.

#### Scenario: Procedural tree emits outward spherical-crown normals and switches cleanly between Classic baked and Clustered lit modes
- **WHEN** `compile_procedural_tree_batch_with_sway` compiles an upright (`still == false`) and a fallen (`still == true`) `$$TreeGenerator1` tree with `lit_procedural_trees == false` versus `lit_procedural_trees == true`
- **THEN** all crown vertices carry finite unit-length normals pointing outward from the canopy center blended toward `+Z`, trunk vertices carry outward radial normals, `lit_procedural_trees == false` reproduces retail `Sky_LightColours` vertex colors with `lighting_enable == false`, and `lit_procedural_trees == true` sets `lighting_enable == true` and `color_vertex == true` with neutral grayscale vertical-AO vertex colors

### Requirement: Portal-Free Read-Only Shadow Caster Traversal with Behind-Camera LOD Parity
`crates/openkor-scene` SHALL expose a read-only `collect_shadow_casters_with_overrides` query honoring `LayeredOverrides` that visits loaded rooms whose conservative caster bounds (including `Instance`, `ProceduralTree`, and `People`) intersect inward-normal orthographic planes without portal clipping, evaluates LODs via unsigned Euclidean main-camera distance (`primary_slot` only, never culling behind-camera `mode == 1` casters), skips sky/hidden subtrees, and leaves `SceneGraph` unmutated.

#### Scenario: One-way portals, behind-camera mode-1 LODs, instanced buildings, and SceneOverrides produce complete deterministic casters
- **WHEN** `collect_shadow_casters_with_overrides` runs over a `SceneGraph` containing two rooms joined by a back-facing/one-way portal, a `mode == 1` `Lod` building behind the main camera, a cross-fading `Lod` prop, a room containing only transformed `Instance` / `ProceduralTree` / `People` casters, a dynamic vehicle overridden via `SceneOverrides`, and an excluded `COMMON` sky dome
- **THEN** casters in all intersecting rooms (including the behind-camera `mode == 1` `Lod` and instanced/tree-only room) are collected with `primary_slot` only (no duplicate `fade_neighbor`), `SceneOverrides` transforms and switches apply cleanly, sky/hidden nodes are excluded, repeated calls return identical deterministic ordering, and `&SceneGraph` remains unmutated
