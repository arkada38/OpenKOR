# Proposal: Present Pacing & Desktop SSR Pipeline Optimization

## Why

Perfetto traces captured with OpenKOR's new multi-track TBDR profiler revealed two concrete frame-time bottlenecks on Apple Silicon / Desktop GPUs:
1. **`present()` double-submission and swapchain stalls (`1% Low` drops)**: Every windowed frame submits two separate GPU command buffers (`openkor-frame-enc` and `openkor-present-enc`), performs a per-frame `queue.write_buffer` for constant present-blit uniforms, picks `AutoNoVsync` (`Immediate`) even on Vulkan/DX12/Wayland surfaces that support tear-free `Mailbox`, and bundles swapchain `nextDrawable()` wait inside `Present` without isolating swapchain acquire time.
2. **Dry-frame & wet-frame `SSR` GPU overhead**: Under `High`/`Ultra` reflections, dry frames (`wetness <= 0.001`) still split the main MSAA `ScenePass` into `PostSsr1x` + `CabMsaa`/`cab_1x` composite (and still run `Prepass` + `DepthResolve` when AO is off) even though `SSR` performs zero raymarching; on rainy frames, `ssr.wgsl` and `ssr_composite.wgsl` incur avoidable texture loads (`Depth32Float` on non-road pixels, zero-weight bilateral taps, in-loop `textureDimensions`, and unscaled far-field raymarch steps).

## What Changes

- **Single-Submit Fused Swapchain Present & Static Present Uniforms (`openkor-render`)**:
  - Pre-allocate two static present-blit uniform slots (`linearize_srgb = false | true`) in `identity_blit_ub`, removing per-frame `queue.write_buffer` inside `present()` and splash presentation.
  - Pre-warm the swapchain `present_pipeline` before `acquire_surface_frame()`, fuse `openkor-present-pass` directly into the single end-of-frame `CommandEncoder` (`flush_internal_with_present`), and submit once per frame while strictly preserving `Suboptimal` reconfigure-after-present and `Timeout`/`Occluded`/error flush safety.
  - Prefer `wgpu::PresentMode::Mailbox` when `!vsync` and advertised by `surface.get_capabilities(adapter)` (falling back to `AutoNoVsync` on platforms without `Mailbox` such as macOS Metal; preserving `AutoVsync` when `vsync == true`), both at surface creation and runtime `set_vsync`.
  - Measure exact `acquire_surface_frame()` duration on `RenderEngine::last_present_acquire_ms(&self) -> f32`.
- **Swapchain Acquire Telemetry (`openkor-ui`, `openkor-app`)**:
  - Add `swap_acquire_ms: f32` to `FramePhaseBreakdown` (headless POD), surface it in `dev_menu` Tab 6 (`Acq`) and `classify_bottleneck`, and emit a nested `SwapAcquire` child scope inside `Present` in `FrameProfiler` (preserving zero-spill Perfetto export).
- **Dry-Frame Unbroken-MSAA Fast Path (`openkor-render`, `openkor-app`)**:
  - Add `RenderEngine::effective_ssr_frame_active()`, `effective_prepass_frame_active()`, and `finish_prepass_frame_without_ssr()` without altering target allocation (`desktop_ssr_active()` / `desktop_prepass_active()` stay unchanged so rain onset/drying causes zero target reallocation or stutter).
  - Route dry frames (`wetness <= 0.001` outside `Normals`/`SSRConfidence`) in `LiveWorldRenderer::render` through the existing unbroken MSAA `ScenePass` path (skipping `PostSsr1x`, `CabMsaa`/`cab_1x` composite, and `Prepass`/`DepthResolve` when AO is off) while resetting `ssr_history_valid = false` to prevent stale reprojection when rain resumes.
- **Wet-Frame `SSR` & Bilateral Composite Shader Optimization (`openkor-render`)**:
  - Guard zero-weight bilateral taps in `ssr_composite.wgsl` (`if (b_weights[k] > 0.0)`), cutting `High` (`div == 2`) composite texture loads by 43.75% with bit-identical output.
  - Optimize `ssr.wgsl`: test compact 32-bit `t_normal_rough` before loading `t_depth_1x`, early-return `vec4(0.0)` when `refl_w < 0.004` before sampling `t_env_cubemap`, hoist `textureDimensions` out of the raymarch loop, tighten adaptive step budgets/Hi-Z promotion for half-res `High` and distant/rough damp asphalt, and use 3-step binary refinement on rough non-puddle asphalt while preserving 4-step refinement on standing puddles.

## Pure-Rust Architecture & 4-OS Portability

All changes stay 100% pure Rust (Edition `2024`, MSRV `1.89`, `#![forbid(unsafe_code)]`, zero new dependencies, `<= 2` SSBOs/stage, `0` storage textures). Portable across Windows (DX12/Vulkan), Linux (Vulkan/Wayland/X11), macOS (Metal), and Android (Vulkan — Desktop Prepass/SSR stays gated off by `!cfg!(target_os = "android")`, while single-submit fused `present()` and static present uniforms benefit all 4 OSes). Strictly presentation-only: zero changes to `.pl1`, `.tr`, `TRUCK.INI`, `openkor.ini`, or `openkor-oracle`.

## Out of Scope

- Changing `openkor.ini` or `dev_menu.ini` schemas or adding new user settings.
- Multi-threaded render submission or background worker-thread culling (separate future change).
- Replacing `wgpu` or adding platform-specific `unsafe` Metal/Vulkan/DX12 FFI (`CAMetalLayer` Objective-C calls, etc.).
- Changing visual artistic look of wet puddles, cubemap reflections, or `Classic` mode.

## Capabilities

### New Capabilities
<!-- None — extends existing render, ui, and app capabilities -->

### Modified Capabilities
- `rust-render`: Single-submit fused swapchain present with static uniforms, `Mailbox` preference when `!vsync`, `last_present_acquire_ms`, dry-frame `effective_ssr_frame_active()` / `effective_prepass_frame_active()` fast path, and `ssr.wgsl` / `ssr_composite.wgsl` bandwidth/raymarch optimizations.
- `rust-ui`: `FramePhaseBreakdown::swap_acquire_ms` headless POD field surfaced on Tab 6 (`6. Профайлер`) and `classify_bottleneck`.
- `rust-app`: `LiveWorldRenderer` dry-frame unbroken-MSAA routing on `effective_ssr_frame_active()` / `effective_prepass_frame_active()` and `FrameProfiler` `SwapAcquire` child scope inside `Present`.

## Impact

- `crates/openkor-render`: `src/engine/init.rs`, `src/engine/mod.rs`, `src/engine/submit.rs`, `shaders/ssr.wgsl`, `shaders/ssr_composite.wgsl`, `tests/gpu_offscreen.rs`
- `crates/openkor-ui`: `src/hud/profiler.rs`, `src/dev_menu/tabs/profiler.rs`, `src/dev_menu/tests.rs`
- `crates/openkor-app`: `src/live_game/profiler.rs`, `src/live_game/renderer/mod.rs`, `src/live_game/tests.rs`
