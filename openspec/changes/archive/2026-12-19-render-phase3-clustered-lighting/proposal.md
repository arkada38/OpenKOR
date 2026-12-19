# Proposal: Render Phase 3 — Reworked Per-Pixel Lighting (Clustered Forward+)

## Why

Even after Phase 2 introduced linear HDR shading, semantic materials, modular WGSL, and per-pixel evaluation inside `scene_3d.wgsl`, OpenKOR still carries Direct3D 7's 8-light-per-object ceiling (`MAX_SHADER_LIGHTS = 8`), lexically trapped streetlamps (`SceneNodeKind::Light { global_pass: false }`) that never illuminate roads or vehicles outside their tiny subtrees, missing light sources whose parent lampposts are frustum-culled behind/beside the camera, flat grey ambient lighting that crushes shadowed vehicle/world surfaces, floating 30 m overhead headlight spotlights, flat-unlit procedural trees, and a 3D cabin interior blind to nearby streetlights/headlights/police sirens.

Phase 3 replaces that D3D7 lighting bottleneck with **GPU Clustered Forward+ per-pixel HDR lighting** inside the unified `FramePipeline` — without requiring any depth prepass, keeping Mobile Vulkan TBDR fast and keeping `Classic` as a pure preset toggle.

## What Changes

1. **GPU Clustered Light Culling (`openkor-render`)**:
   - Add an analytical 3D frustum-cluster WGSL compute pass (`shaders/light_cull.wgsl`, `16 × 8 × 24 = 3,072` clusters, `@workgroup_size(4, 4, 4)` = `64 <= 128` threads/workgroup) dividing screen tiles × exponential camera depth (`view_z`) with zero depth prepass.
   - Pack all cluster counts and light indices into the single existing `@group(0) @binding(2) cluster_data` SSBO using fixed per-cluster slices (zero atomic contention, deterministic ascending light-index order), keeping every shader stage strictly within the Vulkan 1.1 mobile floor (`<= 2` storage buffers per stage: `lights` + `cluster_data` in `COMPUTE` and `FRAGMENT`, `objects` in `VERTEX`).
   - Run all clustered view culls for a flush before `ScenePass`es so main world, terrain, marine, vehicles, transparents, water, and rear-view mirrors share a single unbroken TBDR `ScenePass` without splitting MSAA `StoreOp::Discard`.
   - Evaluate directional lights (sun, moon, storm lightning) globally alongside clustered local point/spot/vehicle-beam lights; keep `LightingMode::Classic` (8-light per-object parity) as the `Classic` preset path inside the same unified shader and pipeline.
   - Validate and request Vulkan-1.1-safe compute workgroup limits in `engine/init.rs`.

2. **Scene-Wide Retail Lamp Discovery & `OffscreenLamps` Index (`openkor-scene`)**:
   - Lift lexical scoping for non-sky retail streetlamps and building lights (`SceneNodeKind::Light { global_pass: false }`) when clustered world light collection is enabled, while keeping `sky_root` (`sky_lamp` / `sky_lamp1`) and `TRUCKS`/`CABINES` prototype lights strictly isolated from world geometry.
   - Add a deterministic per-cluster `OffscreenLamps` index (`has_light_in_subtree` + read-only frustum-sphere query over mounted map clusters honoring `LayeredOverrides` for `Switch`/`hidden`/`Matrix`/`Light`) so streetlamps and building lights illuminate roads and trucks even when their parent lamppost/building is culled behind or beside the camera, deduplicated deterministically against visible lights.

3. **Atmosphere, Vehicle `BeamShape`, Foliage & 3D Cabin Lighting (`openkor-scene`, `openkor-render`, `openkor-app`)**:
   - **Hemisphere Ambient & Storm Lightning**: replace flat grey ambient under Clustered Forward+ with Z-up sky-over-ground hemisphere ambient fill so shadowed surfaces retain readable form and depth, plus brief directional lightning light pulses synchronized with storm thunderbolts.
   - **Reworked Vehicle Lights (`BeamShape`)**: replace D3D7's floating overhead spotlight hack (under Clustered Forward+) with dual forward-aimed beams originating from actual intact headlight sockets (`headlight_left` / `headlight_right`) with grazing-angle softened `N·L` and smooth range falloff (`BeamShape`), plus road-illuminating brake lights, reverse lights, and sweeping police roof siren spotlights.
   - **Procedural Foliage Normals & Wrap Lighting**: generate spherical-crown normals blended toward `+Z` on `$$TreeGenerator1` canopies (and radial trunk normals), flag foliage with `SurfaceFlags::IS_FOLIAGE`, and evaluate soft wrap diffuse HDR lighting on foliage while preserving retail vertex-baked `Sky_LightColours` in `Classic` mode.
   - **Unified Transparents, Mirrors & 3D Cabin Space**: apply Clustered Forward+ uniformly across opaque, `OpaqueCutout`, `SolidHighAlpha`, `$$People`, translucent water/glass, terrain, marine, and rear-view mirror views; transform nearby world local lights (streetlamps, oncoming headlights, sirens, flashes) plus hemisphere up-vector into truck-local `cab_cam` space for `Pass 5.5` so passing lamps illuminate the 3D dashboard and steering wheel.

4. **Settings & `F11` Debug Views (`openkor-ui`, `openkor-render`, `openkor-app`)**:
   - Add `[GRAPHICS] clustered_lighting` to `openkor.ini` and the Graphics Settings menu (`false` on `Classic`, `true` on `Low`/`Medium`/`High`/`Ultra`; manual toggle switches preset to `Custom`).
   - Add transient `F11` (`dev_menu` Tab 5) render debug view cycling (`Выкл` / `Кластеры` Light-Cluster Heatmap / `Глубина` Linear Depth) rendered in `scene_3d.wgsl` with zero gameplay overhead when `Off`.

### Pure-Rust Architecture & 4-OS Portability

- **100% Pure Rust (`#![forbid(unsafe_code)]`)**: all new cluster math, `OffscreenLamps` traversal, WGSL compute/fragment code, and UI controls live strictly inside existing workspace crates with zero `unsafe`, zero FFI, and zero new external crate dependencies (`openkor-formats::ini` + `Vfs` only).
- **Headless Layering & Determinism**: `OffscreenLamps`, foliage normal generation, and `SceneOverrides` live in headless `openkor-scene` (zero GPU/UI/audio dependencies, `BTreeMap`/`BTreeSet` deterministic ordering, zero `&mut SceneGraph` mutations during rendering, bit-exact `openkor-oracle` invariance).
- **4-OS Portability (Windows DX12/Vulkan, Linux Vulkan, macOS Metal, Android Vulkan 1.1)**: compute workgroup size (`4×4×4 = 64 <= 128`), `<= 2` SSBOs per stage, zero depth prepass, zero atomics, and single-`ScenePass` TBDR preservation ensure full compatibility and smooth performance on Apple Silicon, desktop GPUs, and mobile Adreno/Mali/Xclipse Vulkan 1.1 drivers.

### Out of Scope (Deferred to Later Phases)

- Dynamic shadow maps: Sun/Moon Cascaded Shadow Maps (CSM), headlight/spotlight shadow atlas, PCF/Poisson filtering, and `blobShadows=auto` (**Phase 4**).
- Depth/Normal Prepass, hardware Depth Resolve, dynamic environment cubemap probes, procedural rain puddles, and Screen-Space Reflections (SSR) (**Phase 5**).
- HDR Bloom, GTAO/SSAO, volumetric light shafts, FXAA, and 120–240 Hz interpolation audit (**Phase 6**).
- GPU instancing and community PBR texture pack overlays (**Phase 7**).
- Any changes to simulation physics, `.pl1` saves, `.tr` replays, `TRUCK.INI` schema, or `openkor-oracle` determinism.

## Capabilities

### New Capabilities

*(None — extends existing crate-aligned specifications.)*

### Modified Capabilities

- `rust-scene`: Add `OffscreenLamps` per-cluster light index and read-only frustum light collection (lifting `global_pass == false` retail lamps while isolating `sky_root`/prototype clusters), plus procedural spherical-crown normals and lit-mode support for `$$TreeGenerator1`.
- `rust-render`: Add GPU Clustered Forward+ compute light culling (`light_cull.wgsl`, `<= 128` threads/workgroup, `<= 2` SSBOs/stage, single-`ScenePass` TBDR preservation), hemisphere ambient + storm lightning pulses, `BeamShape` vehicle headlight/brake/reverse/siren lights, `IS_FOLIAGE` soft wrap diffuse lighting, `Classic` vs `ClusteredForward` unified shader switching, and `LightClusterHeatmap` / `LinearDepth` debug views.
- `rust-ui`: Add `clustered_lighting` preference to `openkor.ini` / `GraphicsPreset` / Graphics Settings screen and transient `RenderDebugView` (`Off` / `LightClusterHeatmap` / `LinearDepth`) toggle to `dev_menu` Tab 5.
- `rust-app`: Wire `LightingMode`, `OffscreenLamps`, hemisphere ambient & lightning pulses, reworked vehicle lights, multi-view clustered culling (main + mirrors), truck-local cab light transformation (`Pass 5.5`), and `dev_menu` debug view into `LiveWorldRenderer` and `LiveGameSession` while preserving bit-exact Oracle invariance.

## Impact

- **Crates modified**: `crates/openkor-scene`, `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app`.
- **Docs**: Record intentional Phase 3 lighting upgrades (`DEV-034`) in `docs/DEVIATIONS.md`.
- **Dependencies**: Zero new workspace dependencies; zero `unsafe` code; zero retail asset additions.
