# Spec Delta: rust-render

## ADDED Requirements

### Requirement: Shared Spotlight Shadow Atlas Targets, Vulkan 1.1 Binding Layout, and Incremental Tile Clearing
`RenderEngine` SHALL allocate a `Depth32Float` spotlight shadow atlas scaled by `ShadowQuality` (`0`/`1`/`4`/`8`/`16` slots, clamped to `max_texture_dimension_2d`) with a `1×1` dummy fallback, bind `@binding(6)` `t_spot_shadow_atlas` and `@binding(7)` `SpotShadowUniforms` (`<= 2` SSBOs/stage), clear only dirty tiles via scissored quads without wiping cached tiles, and report one `"ShadowSpot"` row in `PassProfiler`.

#### Scenario: Incremental atlas rendering preserves cached static tiles across frames and mid-frame flushes with <= 2 SSBOs/stage
- **WHEN** an offscreen `RenderEngine` enables `ShadowQuality::High`, renders two spotlight tiles (`0` and `1`) using perspective `spot_shadow_*` PSOs (`unclipped_depth = false`) on frame 1, then on frame 2 re-renders dirty tile `0` (forcing a mid-frame `flush()` partway through) and an empty dirty tile `2` while leaving cached tile `1` untouched, and submits a clustered 3D pass
- **THEN** no shader stage exceeds `2` storage buffers, tile `0` clears and updates cleanly without losing earlier casters across the mid-frame flush, empty dirty tile `2` still clears its depth to `1.0`, cached tile `1` preserves its frame-1 depth intact with sparse `active_slot_mask`, `PassProfiler` emits one aggregated `"ShadowSpot"` entry, main TBDR `StoreOp::Discard` stays intact, and repeated runs produce byte-identical RGBA8 readbacks

### Requirement: Pure-Rust Spotlight Shadow Scheduler with Hysteresis, Strength Fade, and Static Cone Caching
`crates/openkor-render` SHALL provide a deterministic `SpotShadowAtlasCache` that computes perspective spotlight matrices and 6-plane frustums, pins the player headlight projector to slot `0`, ranks AI headlights and static spotlights with hysteresis and smooth `shadow_strength` fading, packs slot/strength into `96`-byte `GpuLight`, and caches static spotlight tiles until invalidated or disturbed by dynamic movers.

#### Scenario: Hysteresis, smooth strength fade, and static spotlight caching prevent popping and redundant static renders
- **WHEN** `SpotShadowAtlasCache::plan_frame` runs over a player merged headlight projector, competing AI headlight projectors near the priority boundary (including a higher-priority challenger displacing an active non-player slot), and a static B3D street spotlight across frames where a dynamic truck enters and later exits the static spotlight's cone
- **THEN** the player projector stays pinned to slot `0`, competing lights do not thrash slots under small distance jitter, newly assigned live lights ramp `shadow_strength` smoothly `0.0 -> 1.0` while displaced slots fade `1.0 -> 0.0` before release (with initial post-`invalidate()` frames seeding at `1.0`), the static spotlight renders on initial assignment, skips rendering while undisturbed, re-renders while the truck intersects its cone and for one clean frame after exit, and resets cleanly on `invalidate()`

### Requirement: Spotlight Atlas Sampling, Water/Glass Shadow Reception, and Shadow Atlas Preview Debug View
`scene_3d.wgsl` SHALL sample `t_spot_shadow_atlas` via `textureSampleCompareLevel` for shadowed `ClusteredForward` spotlights independently of CSM availability, apply CSM and spot shadows to translucent `SurfaceClass::Glass` (with `CASTS_SHADOW` off), attenuate `IS_WATER` unlit and sky-reflection terms via CSM without double-sampling, and `RenderEngine` SHALL draw a corner atlas preview on final `scene_ldr` when `ShadowAtlas` is active.

#### Scenario: Spotlights cast shadows, water and translucent glass receive shadows, and ShadowAtlas preview renders on scene_ldr
- **WHEN** an offscreen `RenderEngine` renders (a) a floor lit by a shadowed spotlight occluded by a blocker with CSM disabled (dusk/dawn/spot-only), (b) an unlit `IS_WATER` quad and a lit translucent `Glass` quad beneath an overhead bridge under CSM sunlight, and (c) `RenderDebugView::ShadowAtlas` during final `resolve_hdr_to_ldr()` (`discard_hdr = true`) vs `snapshot_scene()` (`discard_hdr = false`) and `ShadowQuality::Off`
- **THEN** pixels behind the spotlight blocker darken cleanly even when CSM is inactive while out-of-frustum pixels stay unshadowed with zero cross-tile bleed, both `IS_WATER` and translucent `Glass` darken smoothly under the bridge without casting self-shadows from translucent glass, `ShadowAtlas` draws a deterministic linearized depth preview only on final `scene_ldr` (never corrupting mirrors, `snapshot_scene()`, or crashing when `ShadowQuality::Off`), and `ShadowQuality::Off` restores full unshadowed output
