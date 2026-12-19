# Proposal: Phase 4.2 — Headlight & Spotlight Shadow Atlas + Transparent Reception

## Why

Phase 4.1 delivered Sun/Moon Cascaded Shadow Maps (CSM) for directional daylight and moonlight, yet at night and inside tunnels headlights and street spotlights still illuminate through solid trucks, trailers, tunnel pillars, and roadside walls, while retail water (`mat_water`, `mat_river_*`, `MarineRenderer`) and translucent glass ignore directional shadows under bridges and canopies. Implementing Milestone 4.2 from `docs/ROADMAP.md` completes Phase 4 Dynamic Shadows with a Vulkan-1.1-safe shared spotlight shadow atlas, smooth slot hysteresis and static spotlight caching, water/glass shadow reception, and an `F11` Shadow Atlas Preview debug view.

## What Changes

- **Shared Headlight & Spotlight Shadow Atlas (`openkor-render`)**:
  - Add pure-Rust spotlight shadow atlas math, tile layout, priority ranking with **hysteresis and smooth `shadow_strength` fade-in/fade-out**, **static spotlight caching** (re-rendering a static tile only on allocation/invalidation or when a dynamic mover enters/leaves its frustum cone), and perspective 6-plane frustum extraction (`SpotShadowAtlasCache`, `SpotShadowUniforms`, `MAX_SPOT_SHADOWS = 16`).
  - Scale atlas resolution and active slot budget directly from `ShadowQuality` using uniform square tiles (`512²`, proportionally scaled if `max_texture_dimension_2d < 2048`): `Off` → disabled (`0` slots), `Low` → `1` slot (player headlights only, `512×512` `1×1`), `Medium` → up to `4` slots (`1024×1024` `2×2`), `High` → up to `8` slots (`2048×1024` `4×2`), `Ultra` → up to `16` slots (`2048×2048` `4×4`).
  - Bind the atlas into `@group(0)` **without adding a third storage buffer** (strictly honoring Vulkan 1.1 mobile `<= 2` SSBOs/stage): `@binding(6)` `t_spot_shadow_atlas: texture_depth_2d` (with a `1×1` pass-cleared dummy fallback), `@binding(7)` `SpotShadowUniforms` (`<= 2 KiB` UBO), reusing `@binding(5)` `s_shadow_cmp`, and packing per-light `(shadow_slot, shadow_strength)` into existing unused `.w` channels of `GpuLight` (`96` bytes unchanged).
  - Support incremental single-`RenderPass` atlas updates (`LoadOp::Load` + scissored depth-clear triangle per dirty tile so cached static spotlight tiles stay intact, with one-time `LoadOp::Clear(1.0)` on allocation/invalidation), using 4 dedicated perspective `shadow_depth.wgsl` PSOs (`unclipped_depth = false`, perspective-safe depth bias) and aggregating all spot shadow CPU + GPU timings into one `"ShadowSpot"` row in `PassProfiler`.
- **Water & Translucent Glass Shadow Reception (`openkor-render`)**:
  - Add `SurfaceFlags::IS_WATER` on `SurfaceClass::Water` and enable `SurfaceFlags::RECEIVES_SHADOW` on translucent `SurfaceClass::Glass` (keeping `CASTS_SHADOW` disabled on translucent glass).
  - In `scene_3d.wgsl`, sample spotlight shadows from `t_spot_shadow_atlas` via `textureSampleCompareLevel` inside `ClusteredForward` local-light evaluation, apply CSM + spot-atlas reception to lit translucent glass, and attenuate `IS_WATER` unlit surfaces and stage-1 sky reflections smoothly via CSM coverage so rivers, lakes, and coastal sea darken naturally under bridges and overhanging trees.
- **Shadow Atlas Preview Debug View (`openkor-render`, `openkor-ui`, `openkor-app`)**:
  - Extend transient `RenderDebugView` with `ShadowAtlas` (`"Атлас"` in `F11` Tab 5 `Отладка`: `Выкл` → `Кластеры` → `Глубина` → `Каскады` → `Атлас` → `Выкл`), rendering a linearized corner depth preview of `t_spot_shadow_atlas` with tile borders onto `scene_ldr` during final `resolve_hdr_to_ldr()` (`discard_hdr == true`) without disturbing mirrors, cab, `snapshot_scene()` thumbnails, or HUD.
- **Live World Spot-Shadow Orchestration (`openkor-app`, `docs`)**:
  - Hoist pure-CPU light gathering before `engine.clear()`, pair each vehicle's forward headlights into **1 merged virtual shadow projector** (respecting broken-lamp origin shifts, reserving slot `0` for the player's headlights, and excluding the owning vehicle from casting self-shadows on its own headlight tile), reuse Phase 4.1's `O(1)` `room_caster_spheres` cache for perspective spotlight culling, execute `"ShadowSpot"` strictly before `engine.clear()` (keeping one unbroken main HDR `ScenePass`), stamp `(shadow_slot, shadow_strength)` onto main and mirror local lights, preserve bit-exact Oracle invariance, and record `DEV-036` in `docs/DEVIATIONS.md`.

### Architecture & 4-OS Portability Fit

- **100% Pure Rust & Zero `unsafe`**: All atlas scheduling, frustum math, WGSL shaders, and UI updates stay strictly under `#![forbid(unsafe_code)]`, with deterministic `BTreeMap`/`BTreeSet` ordering and zero changes to headless domain crates (`openkor-scene` already exposes generic 6-plane `collect_shadow_casters_with_room_bounds` and `collect_subtree_shadow_casters_with_overrides`).
- **4-OS Portability (Windows DX12/Vulkan, Linux Vulkan, macOS Metal, Android Vulkan)**: Respects Vulkan 1.1 mobile hardware floors (`<= 2` SSBOs/stage, `<= 16 KiB` UBOs, `textureSampleCompareLevel` in non-uniform fragment flow, `textureLoad` on `texture_depth_2d` for atlas preview, `max_texture_dimension_2d` clamping, and TBDR `StoreOp::Discard` preservation on the main scene pass). Zero changes to retail formats (`.pl1`, `.tr`, `TRUCK.INI`) or `openkor.ini` schema (`ShadowQuality` already drives shadow tiers).

### Out of Scope

- Point-light omnidirectional cubemap shadows, vehicle tail/brake/reverse lights, and rotating police roof beacons (only forward vehicle headlights and static B3D street/building `LightType::Spot` sources use the atlas in Phase 4.2).
- Separate per-feature INI toggle for spot shadows (governed cleanly by existing `openkor.ini [GRAPHICS] shadows=off|low|medium|high|ultra` and `--shadows`).
- Phase 5 features (Prepass, Depth Resolve, Dynamic Environment Cubemap, Procedural Puddles, SSR).
- Phase 6–7 features (Bloom, GTAO, Volumetric Light Beams, GPU Instancing, PBR Mod Overlays).

## Capabilities

### New Capabilities

*(None — extends existing subsystem capabilities cleanly.)*

### Modified Capabilities

- `rust-render`: Add `Depth32Float` `texture_depth_2d` spotlight shadow atlas (`@binding(6..7)` + aligned `GpuLight` slot/strength fields, `<= 2` SSBOs/stage), pure-Rust `SpotShadowAtlasCache` (priority + hysteresis + fade + static cone caching), scissored incremental depth clears, `"ShadowSpot"` `PassProfiler` aggregation, `scene_3d.wgsl` spot-shadow PCF sampling + `IS_WATER` / translucent glass shadow reception, and `RenderDebugView::ShadowAtlas` preview overlay.
- `rust-ui`: Extend transient `RenderDebugView` with `ShadowAtlas` (`"Атлас"`) in `F11` Tab 5 (`Отладка`) with zero hitbox overlap at `440 px` and `540 px` and zero INI persistence.
- `rust-app`: Hoist CPU light gathering before `engine.clear()`, orchestrate merged-headlight & cached static-spotlight shadow atlas passes before the main `ScenePass` reusing `room_caster_spheres`, wire `RenderDebugView::ShadowAtlas`, preserve bit-exact Oracle invariance, and document `DEV-036`.

## Impact

- **Modified crates**:
  - `crates/openkor-render`: `shadows.rs`, `spot_shadows.rs`, `types.rs`, `semantic_material.rs`, `shaders.rs`, `shaders/{common_frame.wgsl,common_lights.wgsl,scene_3d.wgsl,shadow_depth.wgsl,spot_atlas_preview.wgsl}`, `engine/{mod.rs,init.rs,pipeline.rs,profiler.rs,resources.rs,submit.rs}`, `world_emitters/{vehicles.rs,tests.rs}`, `tests/gpu_offscreen.rs`.
  - `crates/openkor-ui`: `dev_menu.rs`.
  - `crates/openkor-app`: `live_game/{renderer/{mod.rs,passes.rs},session/ui_actions.rs,tests.rs}`.
  - `docs/DEVIATIONS.md`: append `DEV-036`.
- **Unchanged**: All headless simulation/domain crates (`openkor-scene`, `openkor-world`, `openkor-physics`, `openkor-ai`, `openkor-formats`, `openkor-vfs`, `openkor-oracle`), retail binary formats, `TRUCK.INI`, and `openkor.ini` schema.
