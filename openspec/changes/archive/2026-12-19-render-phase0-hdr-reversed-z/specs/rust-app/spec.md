# Spec Delta: rust-app

## ADDED Requirements

### Requirement: Explicit HDR-to-LDR Boundary in Live Frame Rendering
`LiveGameSession::render` and `GpuLoadStep::WarmupGpuScene` SHALL invoke `RenderEngine::resolve_hdr_to_ldr()` immediately after 3D scene rendering (`LiveWorldRenderer::render` / `render_warmup`) and before `snapshot_scene`, `72x54` `.pl1` thumbnail readback, `UiRenderer::submit`, and `F6` PNG readback, while keeping loading screens, frozen-backdrop modals, and front-end frames on `scene_ldr` without mutating Oracle state.

#### Scenario: Live frame and GPU warmup resolve HDR before snapshot, loading UI, HUD, and PNG readback without affecting Oracle state
- **WHEN** `GpuLoadStep::WarmupGpuScene` runs `render_warmup` followed by `UiScreen::Loading`, and later `LiveGameSession::render` renders a live driving frame (with side-mirror bezels, 3D cab, HUD, and an `F6` screenshot request) followed by entering a frozen ESC modal that captures `GrabbedScene` and a `72x54` `.pl1` thumbnail
- **THEN** `render_warmup` and `LiveWorldRenderer::render` draw into `scene_hdr` and call `resolve_hdr_to_ldr()` immediately afterward (warming up the resolve pipeline and clearing `hdr_dirty`), `UiScreen::Loading` and frozen modal frames draw directly onto `scene_ldr` without re-rendering 3D, `GrabbedScene` / `.pl1` thumbnail / PNG readback contain valid LDR colors, and simulation `OracleFrameSnapshot` remains bit-identical
