# Proposal

## Why

After Phase 3 (`Clustered Forward+` per-pixel HDR lighting), daylight and moonlit scenes still rely exclusively on flat 2001 blob decals under trucks and trees, leaving buildings, bridges, overpasses, cliffs, trees, and vehicles without real directional shadows. Delivering **Phase 4 — Milestone 4.1 (Shadow Infrastructure & Sun/Moon Cascaded Shadow Maps)** adds crisp, shimmer-free sun and moon dynamic shadows across all four target platforms (Windows DX12/Vulkan, Linux Vulkan, macOS Metal, Android Vulkan) while keeping simulation, physics colliders, and `openkor-oracle` 100% deterministic and untouched.

## What Changes

- **Pure-Rust Architecture & 4-OS Portability**: All shadow traversal, cascade math, depth rendering, WGSL filtering, and UI settings remain 100% pure Rust under `#![forbid(unsafe_code)]`, strictly obeying the headless crate DAG (`openkor-scene` and `openkor-ui` stay GPU-free) and Vulkan 1.1 mobile limits (`<= 2` SSBOs per shader stage — passing CSM data via a dedicated `@group(0)` uniform buffer + `texture_depth_2d_array` + `sampler_comparison`, never a third fragment SSBO). Hardware depth clamping (`wgpu::Features::DEPTH_CLIP_CONTROL`) is enabled opportunistically alongside a generous light-space near pullback (`>= 500 m`) so mobile GPUs lacking `DEPTH_CLIP_CONTROL` never clip or warp triangles.
- **Side-Effect-Free Shadow Traversal (`openkor-scene`, `openkor-render`, `openkor-app`)**:
  - Add a read-only, portal-free room-sphere shadow visibility collector (`collect_shadow_casters_with_overrides`) in `openkor-scene` that visits every loaded room intersecting a shadow frustum (building conservative room caster bounds that include `Instance`, `ProceduralTree`, and `People`), evaluates distance/volume LODs using a shadow-safe Euclidean distance helper (`primary_slot` only, never culling behind-camera `mode == 1` casters), and skips sky/hidden nodes cleanly.
  - Split `TerrainRenderer` into once-per-frame `ensure_gpu_slab()` + `update_main_camera_foliage()` (which populates `last_solid_trees` for physics, honoring warmup `skip_terrain_solid_trees`) and read-only `render_terrain_and_foliage()` / `render_shadow_casters()` so shadow and mirror views never mutate physics colliders or Oracle state.
  - Fix `SemanticMaterial` shadow/foliage flags (`Asphalt`, `Dirt`, `Terrain`, and opaque `"window"` facades cast shadows; flat ground `mat_grass*` does not receive `IS_FOLIAGE` bias reduction while `mat_forest*` does), cast player-truck exterior shadows even in cab view (`hidden_in_retail_cam`), orient upright `$$TreeGenerator1` and `$$People` shadow billboards perpendicular to the horizontal light direction, and suppress phantom shadows from portal-culled trees inside the main frustum.
- **Sun & Moon Cascaded Shadow Maps (`openkor-render`, `openkor-app`)**:
  - Single active directional shadow caster using `weather_out.directional_light.direction` directly (already downward both day and night) with Sun vs. Moon max-strength mode (`1.0` vs. `0.55`) driven explicitly by `live_weather.is_night` and smooth horizon elevation + overcast fading.
  - Texel-snapped rotation-invariant orthographic cascades (`Off`, `Low` 2×`1024²`, `Medium` 3×`1024²`, `High` 3×`2048²`, `Ultra` 4×`2048²`) with **staggered far-cascade updates** caching each cascade's last-rendered `view_proj` matrix.
  - Depth-only `shadow_depth.wgsl` pipeline (`sample_count = 1`, opaque + cutout `discard` variants, dedicated 1-entry `shadow_obj_bgl` + reused `scene_tex_bgl`, mid-frame flush recovery with `LoadOp::Load`) keeping main TBDR MSAA/depth `StoreOp::Discard` intact.
  - `textureSampleCompareLevel`-based PCF / screen-noise-rotated Poisson disk sampling in `scene_3d.wgsl` with UV-bounds cascade selection + border blending, world-distance far fade (safe in both main view and rear-view mirrors), texel-scaled normal-offset bias (clamped on `IS_FOLIAGE`/`DOUBLE_SIDED`), active in both `ClusteredForward` and `Classic` lighting modes (when `shadows != Off`) while excluded from truck-local `ForwardHemi` cab interiors and `IS_SKY`.
- **`blobShadows=auto`, `shadtree0`/`shadtree1` Parity Fix, Settings UI, CLI & `F11` Debug Overlay (`openkor-render`, `openkor-ui`, `openkor-app`)**:
  - Smoothly fade retail tree ground blobs (`shadtree0`/`shadtree1`) and soften vehicle ground decals (`effect_Shadow` / parked cars) proportionally to live CSM shadow strength whenever CSM shadows are active; fix the inverted `shadtree0`/`shadtree1` tree-type mapping in `retail_tree_shadow_spec`.
  - Persist `[GRAPHICS] shadows=<off|low|medium|high|ultra>` in `openkor.ini` (never touching `TRUCK.INI`; preset-derived defaults for pre-Phase-4 `openkor.ini`; CLI `--shadows` non-destructive override), route `shadows` atomically inside `UiAction::SetOpenKorGraphics`, and expose `"Тени: Выкл / Низкие / Средние / Высокие / Ультра"` in the unified Main Menu and ESC/MP ESC Graphics Settings screen.
  - Extend transient `RenderDebugView` with `ShadowCascades` (`Каскады`) in `F11` Tab 5 (`Отладка`), aggregate cascade pass timings into a single `"ShadowCSM"` `PassProfiler` row (raising `MAX_PROFILED_PASSES` to `32`), and record `DEV-035` in `docs/DEVIATIONS.md`.

### Out of Scope

- **Milestone 4.2 — Headlight & Spotlight Shadow Atlas** (player/AI headlight shadow slots, streetlamp static-shadow caching, hysteresis/fade, and `ShadowAtlas` debug preview — deferred cleanly to the next OpenSpec change).
- **Water & transparent glass shadow reception** (dimming water sky reflections under bridges and shadowing lit glass/transparents — paired with Milestone 4.2 / Phase 5).
- **Phase 5–7 features**: optional depth/normal prepass, depth resolve, environment cubemap, procedural puddles, SSR, bloom, GTAO, FXAA, GPU instancing, and sidecar PBR mod maps.

## Capabilities

### New Capabilities
<!-- None; this change extends existing subsystem specifications. -->

### Modified Capabilities
- `rust-scene`: Add read-only portal-free room-sphere shadow caster traversal (`collect_shadow_casters_with_overrides`) with shadow-safe Euclidean main-camera LOD evaluation (never culling behind-camera `mode == 1` casters), conservative room caster bounds including `Instance`/`ProceduralTree`/`People`, and `SceneOverrides` support.
- `rust-render`: Add `ShadowUniforms` (`320` bytes), `shadow_depth.wgsl`, `Texture2DArray` CSM targets (`D2Array` views + dummy pass clear), mid-frame flush cascade recovery, texel-snapped cascade math with staggered cached `view_proj` updates, `textureSampleCompareLevel` PCF/Poisson sampling in `scene_3d.wgsl` (both `ClusteredForward` and `Classic`), `SemanticMaterial` shadow/foliage fixes, `TerrainRenderer` read-only foliage split, aggregated `"ShadowCSM"` `PassProfiler`, `ShadowCascades` debug view, and `retail_tree_shadow_spec` parity fix.
- `rust-ui`: Add `ShadowQuality` (`Off`/`Low`/`Medium`/`High`/`Ultra`) persistence in `openkor.ini` (with preset-derived fallback for existing files and CLI shadow tracking), atomic `UiAction::SetOpenKorGraphics` field, Graphics Settings `"Тени"` row, and `RenderDebugView::ShadowCascades` in `dev_menu` Tab 5.
- `rust-app`: Wire `ShadowQuality`, `--shadows` CLI override, `CsmCascadeCache`, `RenderDebugView::ShadowCascades`, exact Pass-4a-before-CSM frame ordering, cab-view player-truck shadows, light-aligned tree/people shadow billboards, `is_night`-driven sun/moon handoff, `blobShadows=auto` attenuation, and `TerrainRenderer` collider isolation with bit-exact Oracle invariance.

## Impact

- **Crates modified**: `crates/openkor-scene`, `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app`.
- **New files**: `crates/openkor-render/src/shadows.rs`, `crates/openkor-render/shaders/shadow_depth.wgsl`.
- **Docs**: `docs/DEVIATIONS.md` (`DEV-035`).
- **Compatibility**: Zero changes to `TRUCK.INI`, `.pl1`, `.tr`, networking, `openkor-oracle`, or `openkor-headless` simulation determinism; `Classic` preset (`shadows = Off`) preserves exact Phase 3 / retail behavior.
