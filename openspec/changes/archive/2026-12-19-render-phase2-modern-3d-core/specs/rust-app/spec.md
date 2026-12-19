# Spec Delta: rust-app

## ADDED Requirements

### Requirement: Immutable PreparedRenderFrame Multi-View Rendering, materials.ini Loading, and PassProfiler Wiring
`LiveWorldRenderer` and `LiveGameSession` SHALL build an immutable `PreparedRenderFrame` (`SceneOverrides`) once per frame so sky, weather, vehicles, cab interior, chase panel, and mirror passes traverse `&SceneGraph` read-only with zero `&mut SceneGraph` mutations during render, load optional `materials.ini` overrides via `Vfs` (`--mod-dir` aware), warm core PSOs in `GpuLoadStep::WarmupGpuScene`, and forward `PassProfiler` snapshots into `HudSnapshot` while preserving Oracle bit-exactness.

#### Scenario: Live multi-view frame renders read-only over SceneGraph and surfaces PassProfiler timings with Oracle invariance
- **WHEN** `LiveGameSession` boots with an optional `materials.ini` overlay in `--mod-dir`, completes `GpuLoadStep::WarmupGpuScene`, and renders live frames (main view, sky, weather, vehicles, mirrors, 3D cab, and `F11` Tab 5 open) alongside an unrendered headless session
- **THEN** `LiveWorldRenderer::render` performs zero `&mut SceneGraph` node/material mutations, `materials.ini` overrides apply deterministically, `GpuLoadStep::WarmupGpuScene` warms core pipelines cleanly, `HudSnapshot::pass_timings` populates non-empty finite CPU pass durations, and every `OracleFrameSnapshot` matches headless stepping bit-for-bit
