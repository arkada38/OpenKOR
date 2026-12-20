## ADDED Requirements

### Requirement: Live Dynamic EnvProbe Orchestration, Presentation-Only Wetness Inertia, CLI `--reflections`, and Oracle Invariance
`LiveWorldRenderer`, `LiveGameSession`, and `openkor` SHALL wire `ReflectionQuality` (including `--reflections` CLI override) and `PuddleMask`/`Roughness` debug views live, step presentation-only surface wetness/drying inertia, execute read-only `"EnvProbe"` cubemap passes before `engine.clear()`, forward wetness and reflection state into main/mirror views, and keep `openkor-oracle` snapshots bit-exact.

#### Scenario: Live EnvProbe rendering, wetness ramp/drying, CLI --reflections, and debug views keep Oracle snapshots bit-exact
- **WHEN** `LiveGameSession` launches with `--reflections high`, renders rainy and dry frames (plus a teleport jump, `RenderDebugView::PuddleMask`, `RenderDebugView::Roughness`, and switching to `GraphicsPreset::Classic` / `ReflectionQuality::Off`) alongside an identical headless `LiveGameSession`
- **THEN** `ReflectionQuality::High` executes `"EnvProbe"` passes (amortized 1 face/frame in steady motion, 6 faces on load/teleport) before `engine.clear()` without breaking single-pass main TBDR, `PassProfiler` reports one `"EnvProbe"` row, wetness ramps up in rain and dries after rain stops, switching to `Classic`/`Off` drops `"EnvProbe"` cleanly, and `oracle_frame_snapshot` stays bit-exact against headless on every frame
