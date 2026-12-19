# Spec Delta: rust-app

## ADDED Requirements

### Requirement: Live Headlight & Spotlight Shadow Atlas Orchestration with Oracle Invariance
`LiveWorldRenderer` and `LiveGameSession` SHALL hoist CPU light gathering before `engine.clear()`, merge each vehicle's intact headlights into one virtual shadow projector (pinning the player to slot `0` and skipping owner self-shadowing), run incremental `"ShadowSpot"` passes using cached `room_caster_spheres` before `engine.clear()`, forward slot/strength to main and mirror lights, wire `ShadowAtlas`, and preserve Oracle invariance.

#### Scenario: Live nighttime frame renders headlight/spotlight atlas shadows, water/glass shadows, and ShadowAtlas preview with Oracle invariance
- **WHEN** `LiveGameSession` runs at night (`hour = 23.0`) with headlights enabled across `ShadowQuality::High`, `ShadowQuality::Low`, `ShadowQuality::Off`, `Classic` (`!clustered_lighting`), and `RenderDebugView::ShadowAtlas` alongside an unrendered headless session
- **THEN** CPU light gathering and `"ShadowSpot"` execute strictly before `engine.clear()` (preserving one unbroken main HDR `ScenePass`, culling terrain bounds and skipping sun-aligned `ENV/aa` foliage in spot passes), `PassProfiler` emits one aggregated `"ShadowSpot"` row when active (and none when `Off` or `Classic`), the player tractor never self-shadows its own headlights (while coupled trailers still cast shadows), cab-local lights have cleared shadow slots, `RenderDebugView::ShadowAtlas` synchronizes cleanly, and every `OracleFrameSnapshot` matches headless stepping bit-for-bit
