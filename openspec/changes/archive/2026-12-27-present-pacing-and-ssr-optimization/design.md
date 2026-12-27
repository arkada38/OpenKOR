# Design: Present Pacing & Desktop SSR Pipeline Optimization

## Context

See `proposal.md` for profiler-backed motivation. Currently:
- `RenderEngine::present()` calls `flush_internal(true)` (`queue.submit` #1), acquires the swapchain texture (`acquire_surface_frame`), then calls `present_blit_frame()` which writes 32 bytes to `blit_ub` (`queue.write_buffer`), opens a second `CommandEncoder`, and calls `queue.submit` (#2) + `queue.present(frame)`.
- `select_surface_config()` and `set_vsync()` pick `AutoNoVsync` (`Immediate` -> `Mailbox` -> `Fifo`) when `!vsync`, skipping tear-free `Mailbox` on Vulkan/DX12/Wayland adapters that advertise it.
- `LiveWorldRenderer::render` gates Prepass and `PostSsr1x`/`CabMsaa` splits on `engine.effective_ssr_active()`, which stays `true` even on dry frames (`wetness <= 0.001`), splitting the MSAA `ScenePass` and running `PostSsr1x` + `CabMsaa`/`cab_1x` composite for an inert SSR pass.
- `ssr_composite.wgsl` executes all 4 bilateral taps unconditionally even when `b_weights[k] == 0.0` (43.75% of taps at `div == 2`), and `ssr.wgsl` loads `Depth32Float` before testing compact `normal_rough`, queries `textureDimensions` inside the inner raymarch loop, and uses unscaled far-field step counts.

Hard invariants: 100% pure Rust (`#![forbid(unsafe_code)]`), zero new dependencies, strict crate DAG (`openkor-ui` stays headless), `<= 2` SSBOs/stage, `0` storage textures, 4-OS portability (Windows/Linux/macOS/Android), zero config schema changes, and `openkor-oracle` bit-exactness.

## Goals / Non-Goals

**Goals:**
- Reduce windowed `present()` submissions from 2 `queue.submit` calls + 1 `queue.write_buffer` per frame down to 1 `queue.submit` + 0 uniform writes.
- Prefer `PresentMode::Mailbox` when `!vsync` and supported by the surface, while retaining `AutoNoVsync` on macOS Metal (with `desired_maximum_frame_latency: 2` → 3 drawables) and `AutoVsync` when `vsync == true`.
- Isolate swapchain acquire blocking time (`last_present_acquire_ms`) in `RenderEngine`, `FrameProfiler` (`SwapAcquire` nested in `Present`), and `dev_menu` Tab 6 (`Acq`).
- Keep dry `High`/`Ultra` frames (`wetness <= 0.001`, `debug` not in `{Normals, SSRConfidence}`) on one unbroken MSAA `ScenePass` (zero `PostSsr1x`, zero `CabMsaa`/`cab_1x` composite, and zero `Prepass`/`DepthResolve` when AO is off) without freeing/reallocating SSR targets.
- Reduce wet-frame `ssr.wgsl` and `ssr_composite.wgsl` GPU cost without regressing reflection fidelity or golden offscreen tests.

**Non-Goals:**
- Adding new `openkor.ini` or `dev_menu.ini` keys.
- Introducing multi-threaded rendering or unsafe platform FFI.
- Changing SSR visual look on wet puddles or disabling targets on dry frames (which would cause reallocation hitches when rain begins).

## Decisions

### 1. Single-Submit Fused Present Blit with Static Uniforms (`openkor-render`)
- **Choice**: Extend `identity_blit_ub` from 4 slots to 6 slots at engine init:
  - Slot 4 (`identity_present_blit_offset`): `pack_blit_uniforms([0.0, 0.0, 1.0, 1.0], true, false)`
  - Slot 5 (`identity_present_srgb_blit_offset`): `pack_blit_uniforms([0.0, 0.0, 1.0, 1.0], true, true)`
- In `RenderEngine::present()`:
  1. Reset `self.last_present_acquire_ms = 0.0`, finalize open passes, and enqueue `auto_resolve_hdr_if_dirty(true)`.
  2. If a non-paused surface is attached, pre-ensure `present_pipeline` for `surf_format` BEFORE calling `acquire_surface_frame(...)` so PSO compilation never happens while holding a swapchain drawable.
  3. Time ONLY `acquire_surface_frame(...)` into `self.last_present_acquire_ms`.
     - On `Ok(None)` (`Timeout`/`Occluded`): still run `flush_internal_with_present(true, None)` and update frame stats/profiler so queued ops never leak across skipped frames, then return `Ok(())`.
     - On `Err(e)`: still run `flush_internal_with_present(true, None)` and update frame stats/profiler, then return `Err(e)`.
     - On `Ok(Some((frame, suboptimal)))`: call `flush_internal_with_present(true, Some((&frame, surf_format)))`, which:
       - If `self.pending_ops.is_empty()`, encodes ONLY `openkor-present-pass` via a shared `encode_present_blit_pass` helper and submits once without touching `staging`, `profiler`, `last_flush_stats`, or `frame_flush_count`;
       - Otherwise encodes all queued passes, runs `self.profiler.resolve_before_submit(&mut encoder)`, appends `openkor-present-pass` directly onto the SAME `encoder` using `self.identity_blit_bg` at slot 4 or 5, submits **once** (`self.queue.submit`), and runs `self.profiler.after_submit(&self.device)`.
  4. Immediately after `flush_internal_with_present` returns, `present()` consumes `frame` via `self.queue.present(frame)`.
  5. If `suboptimal`, call `active.surface.configure(&self.device, &active.config)` strictly AFTER `self.queue.present(frame)` (guaranteeing no live `SurfaceTexture` during reconfigure).
- Also reuse `encode_present_blit_pass` and the static slots in splash `present_blit_frame`, removing `ensure_blit_ub` + `queue.write_buffer` there too.
- **Alternative considered**: Acquiring the drawable at the very start of `LiveWorldRenderer::render`. Rejected because holding a `CAMetalDrawable` across 3+ ms of CPU scene traversal increases swapchain contention on macOS/iOS. Acquiring right before `flush_internal_with_present` holds the drawable for only ~0.17 ms of CPU pass encoding while eliminating the second command buffer submission.

### 2. Surface `PresentMode` Selection Helper (`openkor-render`)
- **Choice**: Extract pure helper `select_present_mode(vsync: bool, supported_modes: &[wgpu::PresentMode]) -> wgpu::PresentMode`:
  - `vsync == true` → `wgpu::PresentMode::AutoVsync`
  - `vsync == false` and `supported_modes.contains(&wgpu::PresentMode::Mailbox)` → `wgpu::PresentMode::Mailbox`
  - Otherwise → `wgpu::PresentMode::AutoNoVsync`
- Store `supports_mailbox: bool` on `ActiveSurface` so both `select_surface_config()` and runtime `set_vsync()` use the exact same rule consistently.
- **Alternative considered**: Always using `AutoNoVsync`. Rejected because `AutoNoVsync` prioritizes tearing `Immediate` over tear-free, stall-free `Mailbox` on Vulkan/DX12/Wayland.

### 3. Dry-Frame Unbroken-MSAA Execution Predicates (`openkor-render` + `openkor-app`)
- **Choice**: Keep target lifecycle bound strictly to `desktop_ssr_active()` / `desktop_prepass_active()` (no target teardown on dry frames), and separate per-frame execution predicates:
  - `effective_ssr_frame_active(&self) -> bool`: `self.effective_ssr_active() && (self.surface_wetness > 0.001 || matches!(self.render_debug_view, RenderDebugView::Normals | RenderDebugView::SSRConfidence))`
  - `effective_prepass_frame_active(&self) -> bool`: `self.effective_ssr_frame_active() || self.effective_ao_active()`
  - `finish_prepass_frame_without_ssr(&mut self)`: clears `prepass_ready_this_frame = false`, `ao_ready_this_frame = false`, and sets `ssr.ssr_history_valid = false` (when `targets.ssr` exists) without closing the open MSAA `ScenePass` or enqueuing `PendingOp::ExecuteSsr`.
  - In `RenderEngine::set_surface_wetness()`, clear `ssr.ssr_history_valid = false` whenever `self.surface_wetness <= 0.001`, ensuring wet → dry → wet transitions invalidate temporal history even on the AO-off dry single-pass TBDR path where neither Prepass nor `finish_prepass_frame_without_ssr()` runs.
- Gate `LiveWorldRenderer::render` on `effective_prepass_frame_active()` and `effective_ssr_frame_active()`, and gate `scene_3d.wgsl`'s Pass-5 `REFLECTION_FLAG_SSR_ACTIVE` (`submit.rs`) on `effective_ssr_frame_active()`.
- Keep low-level `RenderEngine::begin_prepass()` and `RenderEngine::execute_ssr_pass()` gated on `effective_prepass_active()` / `effective_ssr_active()` so existing low-level offscreen tests (`gpu_offscreen.rs`, `phase7_golden_regression.rs`) remain unaffected.
- **Alternative considered**: Freeing SSR targets when dry. Rejected because rain onset/drying would cause texture allocation hitches and `FrameTargets` rebuilds mid-driving.

### 4. Wet-Frame `ssr_composite.wgsl` & `ssr.wgsl` Optimizations (`openkor-render`)
- **`ssr_composite.wgsl`**: In `sample_ssr_bilateral`, add `if (b_weights[k] > 0.0)` before loading `t_normal_rough` and `t_ssr_curr`. At `div == 2`, 25% of pixels have 1 non-zero weight and 50% have 2 non-zero weights, eliminating 7 of 16 loads per 2×2 quad (43.75% bandwidth savings) with bit-identical math.
- **`ssr.wgsl`**:
  1. Load `nr = textureLoad(t_normal_rough, full_coord, 0)` first and early-return `vec4(0.0)` on `nr.w <= 0.0 || nr.z > SSR_MAX_ROUGHNESS` before loading `t_depth_1x` (saves `Depth32Float` fetches on ~70–85% non-road screen pixels).
  2. Early-return `vec4(0.0)` when `debug_view != 8u && refl_w < 0.004` before sampling `t_env_cubemap`.
  3. Hoist `hiz0_max` and `hiz1_max` (`textureDimensions(...) - 1`) before the raymarch `for` loop.
  4. Tune raymarch step progression & caps:
     - `execute_ssr_pass()` sets `max_steps = 32` (`Ultra`, `div <= 1`) and `24` (`High`, `div >= 2`).
     - In `ssr.wgsl`: `step_size = select(0.22, 0.15, is_ultra)`, `step_growth = select(1.14, 1.10, is_ultra)`, `fine_steps_left = 1u`, promote to Hi-Z mip 0 at `t > 0.6` when `px_per_unit_step <= 3.0`.
     - Distant road early-out: when `debug_view != 8u && cam_dist > 85.0`, return `vec4(env_col * refl_w, 0.0)` directly without raymarching; when `cam_dist > 45.0`, cap `max_steps` to `min(max_steps, 14u)`; on rough non-puddle damp asphalt (`puddle_mask < 0.05 && nr.z > 0.22`), cap `max_steps` to `min(max_steps, 14u)`.
     - Binary refinement: `let refine_steps = select(4u, 3u, puddle_mask < 0.05 && nr.z > 0.18);` (full 4-step precision on puddles, 3-step on blurred rough asphalt).
- **Alternative considered**: Quarter-res (`div == 4`) SSR on `High`. Rejected because quarter-res noticeably degrades puddle sharpness around truck tires and lamp posts; optimizing half-res raymarch + composite keeps `High` crisp while cutting real GPU cost.

### 5. `SwapAcquire` Instrumentation (`openkor-ui` + `openkor-app`)
- Add `pub swap_acquire_ms: f32` to `FramePhaseBreakdown` (`openkor-ui`, zero GPU deps).
- `FrameProfiler::commit_frame` already receives `engine: Option<&RenderEngine>`; read `engine.map_or(0.0, RenderEngine::last_present_acquire_ms)` there and forward it into `pub(crate) commit_frame_raw` (no edits needed in `session/mod.rs` or `interactive.rs`).
- When `swap_acquire_ms > 0.0`, record a nested `ProfileScopeSample` `"SwapAcquire"` at `depth: 1` inside `"Present"` (`depth: 0`, clamped to `present_dur`), ensuring zero Perfetto spill errors.
- Format `dev_menu` Tab 6's phase-box line 2 as `"Pres:{:.1} Acq:{:.1} Wt:{:.1} UI:{:.1}"` (preserving `UI` within the 35-char width) and prefer `swap_acquire_ms` inside `classify_bottleneck` when `> 0.0`.

## Risks / Trade-offs

- **[Risk] Existing `live_game::tests::phase5_desktop_prepass_ssr_timings_debug_views_and_oracle_invariance` runs frame 0 dry (`wetness = 0.0`) and expects `"SSR"`/`"PostSsr1x"`/`"Cab3D"`** → Mitigation: Update that test to verify BOTH the dry unbroken-MSAA fast path (`wetness = 0.0`, `Off` → no `"SSR"`/`"PostSsr1x"`/`"Cab3D"`) and the rainy wet-road SSR path (`wetness = 1.0`, plus dry `Normals`/`SSRConfidence` → full `"Prepass"`/`"DepthResolve"`/`"SSR"`/`"PostSsr1x"`/`"Cab3D"` + Oracle bit-exactness).
- **[Risk] Relaxed Hi-Z promotion or step size in `ssr.wgsl` could miss thin near-field occluders or fail golden pillar reflection tests** → Mitigation: Keep `stride_mul` strictly clamped to `<= 1` Hi-Z cell, keep 1 full-res near step + 4-step binary refinement on puddles, and verify all existing `gpu_offscreen.rs` and `phase7_golden_regression.rs` SSR pillar/cubemap/curb-bleed tests pass unchanged.
- **[Risk] `present()` calling `flush_internal_with_present` after `acquire_surface_frame` might hold drawable if `flush_internal` panicked or errored** → Mitigation: `flush_internal_with_present` is infallible (`-> ()`), takes ~0.17 ms CPU, always calls `queue.present(frame)` immediately after `queue.submit`, and reconfigures `Suboptimal` strictly after `queue.present(frame)`.
