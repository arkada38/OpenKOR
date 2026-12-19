# Spec Delta: rust-app

## ADDED Requirements

### Requirement: Live Sun/Moon CSM Shadow Pass, CLI `--shadows`, `blobShadows=auto`, and Oracle-Invariant Integration
`LiveWorldRenderer`, `LiveGameSession`, and `openkor` SHALL wire `ShadowQuality` (including `--shadows` CLI override) and `RenderDebugView::ShadowCascades` live, run Pass 4a + `TerrainRenderer` prep before side-effect-free `is_night`-aware sun/moon CSM passes (including cab-view player truck, light-aligned tree/people billboards, and phantom-tree suppression), apply `blobShadows=auto` attenuation, and keep Oracle snapshots bit-exact.

#### Scenario: Live frame renders sun/moon CSM shadows, cab-view player shadow, and blob fading with Oracle invariance
- **WHEN** `LiveGameSession` runs with `ShadowQuality::High` (plus `Low`/`Ultra`/`Off`, `--shadows`, and `ShadowCascades`) across daytime sun, dusk horizon fade, night moon (`is_night == true` capped at `0.55` without double-flipping direction), cab view (`hidden_in_retail_cam == true`), and Almazny (`ENV/aa`) terrain alongside an unrendered headless session
- **THEN** Pass 4a and `TerrainRenderer::ensure_gpu_slab`/`update_main_camera_foliage` execute before CSM passes (honoring `skip_terrain_solid_trees` during warmup), `PassProfiler` reports one aggregated `"ShadowCSM"` row, the player's truck casts its shadow in cab view, upright trees/people orient perpendicular to light without phantom shadows from portal-culled trees, `blobShadows=auto` fades tree blobs and softens live/parked `effect_Shadow` decals proportionally to live CSM strength, and every `OracleFrameSnapshot` matches headless stepping bit-for-bit
