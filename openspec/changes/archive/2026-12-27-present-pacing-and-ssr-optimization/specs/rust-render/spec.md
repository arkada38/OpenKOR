# rust-render Delta Specification

## MODIFIED Requirements

### Requirement: Screen-Space Reflections Pass, Energy-Conserving Cubemap Fallback, and Bilateral Composite
`RenderEngine` SHALL execute `ssr.wgsl` (`High` Half-Res, `Ultra` Full-Res, `0` SSBOs, `0` storage textures, testing compact `normal_rough` before `Depth32Float`, hoisted Hi-Z dims, adaptive distance/roughness raymarch budget, and cubemap fallback) and `ssr_composite.wgsl` (skipping zero-weight bilateral taps), apply `(1 - refl_w)` transmission in Pass 5 strictly when `effective_ssr_frame_active()`, and keep dry frames (`wetness <= 0.001`) target-preserving without splitting MSAA passes.

#### Scenario: On-screen vehicle/pillar reflects in wet puddle with cubemap fallback, intact Chrome/Glass IBL, and zero curb bleed
- **WHEN** an offscreen Desktop `RenderEngine` at `ReflectionQuality::High` (Half-Res) and `Ultra` (Full-Res) runs Prepass + Pass 5 + Pass 6 SSR over a wet horizontal `WET_SURFACE` road (`wetness = 1.0`) beneath a brightly colored pillar, an adjacent matte curb (`roughness = 0.85`), and a metallic `Chrome` quad (`roughness = 0.20`) under a blue sky cubemap, plus a mid-frame flush and `High <-> Ultra` toggle
- **THEN** puddle pixels hitting the pillar reflect its color accurately while off-screen miss pixels match the sky cubemap with zero brightness double-counting, `Chrome` retains full metallic Pass 5 cubemap IBL without wet-road misclassification, the adjacent matte curb has zero half-res reflection bleed or dark halo, zero-weight bilateral taps are skipped identically, `High <-> Ultra` resizes SSR buffers without rebuilding the cubemap, and `PassProfiler` reports `"Prepass"` and `"SSR"` (plus `"DepthResolve"` when `msaa_samples > 1`)

## ADDED Requirements

### Requirement: Single-Submit Fused Swapchain Present, Static Blit Uniforms, Mailbox Selection, and Acquire Timing
`RenderEngine` SHALL select `PresentMode::Mailbox` when `!vsync` and supported by the surface (falling back to `AutoNoVsync`, preserving `AutoVsync` when `vsync`), pre-allocate static present-blit uniform slots in `identity_blit_ub`, fuse the final swapchain blit pass into the single end-of-frame `CommandEncoder` (one `queue.submit` per windowed frame, caching `present_pipeline` before acquire and reconfiguring `Suboptimal` strictly after `queue.present`), and expose `last_present_acquire_ms()`.

#### Scenario: Present mode selection prefers Mailbox when uncapped and single-submit present preserves Suboptimal/Timeout safety
- **WHEN** `select_present_mode` evaluates surface capabilities with and without `PresentMode::Mailbox` for `vsync = false` vs `true`, and `RenderEngine::present()` runs in windowed (including `Suboptimal` / `Timeout` / `Occluded`) and offscreen modes
- **THEN** `vsync = true` selects `AutoVsync`, `vsync = false` selects `Mailbox` when supported and `AutoNoVsync` otherwise (both on init and runtime `set_vsync`), windowed `present()` encodes frame passes plus swapchain blit in one `queue.submit` using static `identity_blit_ub` offsets with zero per-frame uniform writes, `Suboptimal` reconfigures strictly after `queue.present(frame)`, `Timeout`/`Occluded` still flush pending frame ops cleanly, and `last_present_acquire_ms()` reports finite non-negative swapchain acquire time (`0.0` offscreen)

### Requirement: Dry-Frame Unbroken-MSAA Execution Predicates Without Target Reallocation
`RenderEngine` SHALL expose `effective_ssr_frame_active()`, `effective_prepass_frame_active()`, and `finish_prepass_frame_without_ssr()` (clearing prepass/AO readiness without closing MSAA `ScenePass`), reset `ssr_history_valid = false` inside `set_surface_wetness()` whenever `wetness <= 0.001`, and keep target allocation bound to `desktop_ssr_active()` / `desktop_prepass_active()`.

#### Scenario: Dry-to-wet and wet-to-dry transitions toggle SSR execution without reallocating GPU targets or ghosting
- **WHEN** a Desktop `RenderEngine` with `ReflectionQuality::High` renders a dry frame (`wetness = 0.0`, `debug = Off`), transitions to a wet frame (`wetness = 0.9`), returns to dry (`wetness = 0.0`, skipping both Prepass and SSR), transitions back to wet (`wetness = 0.9`), and later enables `RenderDebugView::Normals` or `SSRConfidence` while dry
- **THEN** `effective_ssr_frame_active()` is `false` on the dry `Off` frame and `true` on wet frames and dry `Normals`/`SSRConfidence` frames, `has_ssr_targets()` and `estimated_target_vram_bytes()` remain unchanged across every dry/wet transition, and `set_surface_wetness(0.0, ..)` resets `ssr_history_valid = false` even when AO is off so subsequent wet frames start without stale reprojection ghosting
