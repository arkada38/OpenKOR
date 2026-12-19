# Spec Delta: rust-render

## ADDED Requirements

### Requirement: GPU Clustered Light Culling Compute Pass and Single-ScenePass TBDR Preservation
`RenderEngine` SHALL validate Vulkan-1.1-safe compute limits (`<= 128` invocations/workgroup, `<= 2` SSBOs/stage, `>= 6 MiB` storage binding) and run an analytical `16×8×24` (`@workgroup_size(4, 4, 4)`) frustum-cluster WGSL compute pass with zero depth prepass, writing deterministic fixed-stride slices into `cluster_data` before `ScenePass` execution while surviving mid-frame flushes and keeping one unbroken TBDR `ScenePass`.

#### Scenario: Clustered compute cull handles > 8 lights, mirrors, overhanging viewports, and mid-frame flushes cleanly
- **WHEN** an offscreen `RenderEngine` submits a clustered view with 16 simultaneous local point/spot lights (forcing a mid-frame `flush()` partway through the view), followed by a mirrored negative-X subview (including overhanging `vp_remap`) in the same flush, and calls `present()`
- **THEN** `light_cull.wgsl` compiles and dispatches using `<= 2` SSBOs per stage with top-down `NDC Y` parity and apex-safe spot-cone culling, lazy `cluster_data` growth rebuilds `frame_bg`, mid-frame flush re-stages the open clustered view cleanly, all 16 lights contribute beyond the legacy 8-light ceiling, non-flushed multi-view frames report `scene_passes == 1` with MSAA discard preserved, and repeated runs produce byte-identical RGBA8 readbacks

### Requirement: Unified Clustered Forward+ Per-Pixel HDR Lighting, Hemisphere Ambient, and Foliage Wrap
`scene_3d.wgsl` SHALL evaluate directional lights globally and clustered local lights per fragment when `LightingMode::ClusteredForward` is active (supporting `Classic` 8-light parity and `ForwardHemi` for cab-local passes), apply Z-up sky-over-ground hemisphere ambient via `hemi_up`, apply soft wrap diffuse lighting with `color_vertex` support to `SurfaceFlags::IS_FOLIAGE`, and isolate `SurfaceFlags::IS_SKY` from world clustered lights.

#### Scenario: Hemisphere ambient, foliage wrap diffuse with vertex AO, IS_SKY isolation, ForwardHemi, and Classic fallback render deterministically
- **WHEN** an offscreen `RenderEngine` renders upward-facing, downward-facing, `IS_FOLIAGE` (`color_vertex == true`), and lit `IS_SKY` quads under `LightingMode::ClusteredForward` (with distinct sky vs ground ambient and directional + local lights), a `ForwardHemi` view with 12 view-scoped local lights, and `LightingMode::Classic`
- **THEN** upward-facing surfaces reflect sky ambient while downward-facing surfaces reflect ground ambient, `IS_FOLIAGE` surfaces receive soft wrap illumination modulated by vertex AO without NaN, `IS_SKY` preserves its own sky lights while ignoring clustered world lights even inside an active clustered view, `ForwardHemi` evaluates all 12 view-scoped local lights without inflating `Draw3DState`, and `LightingMode::Classic` preserves exact 8-light flat-ambient parity

### Requirement: Reworked Socket-Origin Vehicle Headlight BeamShape, Brake, Reverse, and Siren Lights
`VehicleVisuals` SHALL provide a Clustered Forward+ vehicle light builder emitting dual forward-aimed headlight spotlights from intact `headlight_left`/`headlight_right` sockets with grazing-angle softened `N·L` (`BeamShape`) and smooth range falloff, plus road-illuminating rear brake lights, night taillights, reverse lights, and sweeping police roof siren spotlights, while retaining retail overhead spotlights under `LightingMode::Classic`.

#### Scenario: Socket-origin headlights, broken-lamp asymmetry, brake/reverse lights, and police sirens illuminate road surfaces
- **WHEN** `VehicleVisuals` builds clustered lights for a truck with low/high beam (both intact vs left broken), active brake/tail lights, active reverse lights, and an active police cruiser siren, and submits them to an offscreen flat road scene
- **THEN** intact headlight sockets emit forward beams illuminating grazing-angle asphalt smoothly without a floating 30 m overhead source, a broken headlight emits only the surviving side, active brake and reverse lights cast red and warm-white pools behind the rear axle, police beacons cast sweeping red/blue light, and Classic mode retains retail overhead spotlights

### Requirement: Light-Cluster Heatmap and Linear Depth Debug Views
`RenderEngine` SHALL expose a transient `RenderDebugView` (`Off`, `LightClusterHeatmap`, `LinearDepth`) forwarded in `FrameUniforms`, causing `scene_3d.wgsl` to visualize per-cluster light density (strictly guarding `cluster_data` reads on `lighting_mode == 1u`) or exponential linear camera depth when active, with zero visual change when `Off`.

#### Scenario: Heatmap and linear depth debug modes produce distinct deterministic visualizations across clustered and non-clustered draws
- **WHEN** an offscreen `RenderEngine` renders clustered world geometry alongside a non-clustered `Classic`/`IS_SKY` quad under `RenderDebugView::Off`, `LightClusterHeatmap`, and `LinearDepth`
- **THEN** `Off` renders normal tone-mapped HDR colors, `LightClusterHeatmap` highlights high-light-count tiles in warmer colors than empty tiles without out-of-bounds reads on non-clustered draws, `LinearDepth` maps nearer geometry darker and farther geometry brighter across cluster depth slices, and all modes produce byte-identical repeated readbacks
