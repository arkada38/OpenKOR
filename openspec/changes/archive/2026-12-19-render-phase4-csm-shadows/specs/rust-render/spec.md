# Spec Delta: rust-render

## ADDED Requirements

### Requirement: GPU Cascaded Shadow Map Targets, Depth-Only Pipeline, and Vulkan 1.1 Binding Compliance
`RenderEngine` SHALL manage `Depth32Float` `Texture2DArray` CSM targets (`D2Array` views plus a `1×1×1` pass-cleared dummy fallback), bind CSM state via a `320`-byte `@group(0)` uniform buffer (`ShadowUniforms`) + depth array + comparison sampler (keeping `<= 2` SSBOs/stage), execute `shadow_depth.wgsl` passes (opaque + cutout `discard`, dedicated `@group(1)` `shadow_obj_bgl`, mid-frame flush `LoadOp::Load` recovery, opportunistic `DEPTH_CLIP_CONTROL`), and preserve main TBDR `StoreOp::Discard`.

#### Scenario: CSM depth pass renders opaque and cutout casters across mid-frame flushes with zero extra SSBOs
- **WHEN** an offscreen `RenderEngine` enables CSM shadows (`2`–`4` cascades), submits opaque and `OpaqueCutout` shadow casters (including a tall caster behind the cascade near plane, a `DOUBLE_SIDED` fence, and a forced mid-frame `flush()` partway through a cascade) via `begin_shadow_cascade` / `draw_shadow_3d*` / `end_shadow_cascade`, and then renders a main 3D scene pass and calls `present()`
- **THEN** shadow passes execute before `ScenePass` without breaking single-pass main TBDR `StoreOp::Discard`, no shader stage exceeds `2` storage buffers, mid-frame flush resumes the open cascade with `LoadOp::Load` without erasing prior casters, tall casters stamp valid depth without warping, cutout alpha `<= 15/255` discards at `sample_count = 1`, `PassProfiler` aggregates cascades into one `"ShadowCSM"` row, and repeated runs produce byte-identical RGBA8 readbacks

### Requirement: Texel-Snapped Sun/Moon CSM Math, Staggered Caching, `textureSampleCompareLevel` Filtering, and Debug View
`crates/openkor-render` SHALL compute texel-snapped orthographic cascades with cached staggered matrices, sample directional shadows in `scene_3d.wgsl` via `textureSampleCompareLevel` (PCF/Poisson, UV-bounds cascade selection + border blend, world-distance far fade, normal-offset bias clamped on `IS_FOLIAGE`/`DOUBLE_SIDED`) in `ClusteredForward` and `Classic` modes (excluding `ForwardHemi`/`IS_SKY`), and render `RenderDebugView::ShadowCascades`.

#### Scenario: Occluder casts stable directional shadows across ClusteredForward, Classic, mirrors, and ShadowCascades debug view
- **WHEN** an offscreen `RenderEngine` renders a lit floor occluded by an overhead blocker under directional sun light + hemisphere ambient + a local point light across `ShadowQuality::Off`, `Low` (`2` cascades), `High` (`3` cascades), `Classic` lighting with shadows enabled, a mirrored subview, a staggered skipped cascade update, and `RenderDebugView::ShadowCascades`
- **THEN** shadowed floor pixels darken primary directional light while retaining hemisphere ambient and local point illumination (in both `ClusteredForward` and `Classic` modes, leaving `ForwardHemi` and `IS_SKY` unshadowed), `ShadowQuality::Off` matches unshadowed output, texel snapping and cached staggered matrices prevent edge swimming, UV-bounds selection + world-distance fade prevent mirror/border artifacts, and `ShadowCascades` tints distinct cascade bands cleanly

### Requirement: Semantic Shadow/Foliage Classification, Side-Effect-Free TerrainRenderer Split, and Tree Shadow Parity
`SemanticMaterial` SHALL enable `CASTS_SHADOW` on opaque `Asphalt`, `Dirt`, `Terrain`, and non-translucent `Glass` facades while keeping ground `mat_grass*` out of `IS_FOLIAGE` and classifying `mat_forest*` as `Foliage`; `TerrainRenderer` SHALL separate once-per-frame `ensure_gpu_slab`/`update_main_camera_foliage` from read-only terrain/shadow rendering; and `retail_tree_shadow_spec` SHALL match retail `shadtree0` (`types 0, 4`) vs `shadtree1` (`types 1, 2, 3, 5, 6`).

#### Scenario: Semantic material flags, TerrainRenderer collider isolation, and retail tree shadow spec behave accurately
- **WHEN** `SemanticMaterial` classifies `mat_road`, `ter100`, `mat_grass_1`, `mat_forest1`, opaque `mat_window`, and translucent glass, `TerrainRenderer::update_main_camera_foliage` runs once followed by shadow and mirror terrain renders, and `retail_tree_shadow_spec` runs for types `0..=6`
- **THEN** `mat_road`, `ter100`, `mat_grass_1`, and opaque `mat_window` carry `CASTS_SHADOW` (with `mat_grass_1` not `IS_FOLIAGE` and `mat_forest1` carrying `IS_FOLIAGE | DOUBLE_SIDED`), `TerrainRenderer::last_solid_trees` stays unchanged across shadow and mirror renders, and `retail_tree_shadow_spec` routes types `0`/`4` to `shadtree0` (`use_st1 == false`) and types `1`/`2`/`3`/`5`/`6` to `shadtree1` (`use_st1 == true`)
