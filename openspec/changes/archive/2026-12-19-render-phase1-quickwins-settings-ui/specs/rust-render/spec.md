# Spec Delta: rust-render

## ADDED Requirements

### Requirement: Decoupled 3D Render Scale with Native LDR Presentation
`RenderConfig` and `RenderEngine` SHALL support `render_scale: f32` clamped to `[0.50, 1.50]` (default `1.0`), sizing `scene_hdr`, `scene_hdr_msaa`, and `scene_depth` to scaled `(hdr_w, hdr_h)` while keeping `scene_ldr`, `GrabbedScene`, UI/HUD, `present_2d`, overlays, and readbacks at native `(scene_w, scene_h)`, exposing `hdr_size()`, `render_scale()`, `set_render_scale()`, and `active_2d_target_size()`, and scaling `scene_hdr` into `scene_ldr` inside `resolve_hdr_to_ldr()`.

#### Scenario: Runtime render scale changes resize HDR/depth targets and scale cleanly to native LDR
- **WHEN** an offscreen `RenderEngine` at native `320x240` sets `render_scale` to `0.50` (`160x120`), draws 3D geometry + an in-world 2D quad (querying `active_2d_target_size()`), calls `resolve_hdr_to_ldr()`, draws a post-resolve UI quad on `scene_ldr`, reads back `Scene` (`320x240`), then switches `render_scale` to `1.50` (`480x360`) and back to `1.00` (`320x240`)
- **THEN** `hdr_size()` reports `(160, 120)` → `(480, 360)` → `(320, 240)` while `scene_size()` stays `(320, 240)`, `active_2d_target_size()` reports `hdr_size()` while `hdr_dirty` is true and `scene_size()` when false, `UiRenderer::submit` invokes `clear_ldr` before querying `active_2d_target_size()` so full-screen UI always sizes to `scene_size()` while in-world bezels size to `hdr_size()`, `set_msaa_samples` allocates MSAA/depth at `hdr_size()`, `set_render_scale` leaves `hdr_dirty = false`, `resolve_hdr_to_ldr()` scales `scene_hdr` into native `scene_ldr` cleanly in one `LdrPass`, textures and static slabs remain valid across scale changes, and out-of-range/non-finite scale inputs clamp safely to `[0.50, 1.50]`
