# Design

## Context

See `proposal.md` for motivation and scope.

Current architectural constraints shaping the design:
- **Crate DAG**: `openkor-ui` is strictly headless (depends on `openkor-formats`, `openkor-vfs`, `openkor-math`, `openkor-world` — never `openkor-render` or `wgpu`). `openkor-render` owns `wgpu` and `PassProfiler`. `openkor-app` sits at the top and bridges `openkor-world`, `openkor-render`, and `openkor-ui`.
- **Zero `unsafe` & Zero New Dependencies**: All workspace crates enforce `#![forbid(unsafe_code)]` (except `openkor-android`'s `android_main` symbol), forbid `println!`/`eprintln!`, forbid `serde`/`toml`, and preserve 4-OS portability (Windows DX12/Vulkan, Linux Vulkan, macOS Metal, Android Vulkan).
- **Determinism & Config Separation**: No `HashMap`/`HashSet` iteration order dependence; `openkor.ini` stores user settings, `dev_menu.ini` stores strictly `F11` `[DEBUG]` flags and `[BOOKMARKS]`, and `TRUCK.INI` is never touched by OpenKOR keys. All file writes route through `Vfs::write_atomic`.
- **Observed Profiler Bottlenecks**: On Apple Silicon Metal (and mobile Vulkan TBDR), `wgpu::RenderPassTimestampWrites` measures vertex-start through fragment-end while adjacent passes overlap on the GPU. `PassProfiler` previously summed `(end - start)` across sub-passes of aggregated labels (`SSR`, `PostSsr1x`, `Cab3D`, `GTAO`, `ShadowSpot`), double-counting overlaps (`47 ms` summed inside a `13.3 ms` frame), dropped `Resolve+UI` on multi-flush frames because `last_timings` reset mid-frame, and lacked CPU timing outside `flush_internal()`.

## Goals / Non-Goals

**Goals:**
- Provide accurate, overlap-free GPU pass timing (exact `u64` tick interval union + wall-clock span + overlap ratio + timeline spans), multi-flush completed-frame aggregation, and `RenderResourceStats` in `openkor-render::PassProfiler`.
- Provide a future-proof, multi-track hierarchical `FrameProfiler` in `openkor-app` (supporting `Main`, reserved `Worker(u8)`, and `Gpu` tracks, 240-frame rolling history, `Avg`/`P95`/`1% Low`/`Max`, `Freeze Frame`, post-`present()` commit, and Perfetto-compatible Chrome Trace JSON export via `Vfs`).
- Replace monolithic `crates/openkor-ui/src/dev_menu.rs` with a maintainable `crates/openkor-ui/src/dev_menu/` module using a single-source layout helper (shared between draw and hit-test), corner window resize, responsive compact tab labels at `620 px`, and pointer-targeted scrollable tables.
- Split overcrowded Tab 5 into clean `5. Рендер` (preserving all existing debug controls, adding live transient A/B pass-bypass switches, removing duplicate user HUD sliders) and `6. Профайлер` (visual frametime graph, CPU/GPU breakdown, GPU timeline, resource/VRAM counters, Freeze/Export), plus a persistent multi-mode Profiler HUD overlay active on both gameplay and front-end/loading screens.

**Non-Goals:**
- Introducing actual multithreaded rendering/culling or a background render thread (deferred until profiling proves CPU bottlenecks on target hardware; this design only builds the multi-track telemetry model).
- Rewriting `openkor-ui`'s `UiDrawList` renderer or adding third-party UI/serialization crates.
- Changing any gameplay, physics, AI, save/replay, or shader math behavior.

## Decisions

### 1. Exact `u64`-Tick GPU Interval Union & Multi-Flush Completed-Frame Telemetry (`openkor-render`)
- **Decision**: Retain raw GPU timestamps per pass strictly in exact `u64` ticks as `(label: &'static str, start_tick: u64, end_tick: u64)`. Filter invalid/runaway spans (`end_tick >= start_tick` and `((end_tick - start_tick) as f64) * timestamp_period_ns <= 10e9`). Compute `frame_min_tick`, `frame_max_tick`, and merge overlapping `[start_tick, end_tick]` intervals per label strictly in exact `u64` integer arithmetic; convert **only relative deltas** (`tick - frame_min_tick`, `union_ticks`, `wall_ticks`, `sum_ticks`) via `timestamp_period_ns` into `us`/`ms`.
- **Rationale**: Converting absolute `u64` GPU counters to `f64` nanoseconds before subtracting `frame_min_tick` loses sub-µs precision (53-bit `f64` mantissa) or overflows `u64` on long-uptime GPUs. Exact `u64` interval union eliminates both precision loss and TBDR overlap inflation on Metal/Vulkan without requiring `TIMESTAMP_QUERY_INSIDE_ENCODERS`.
- **Multi-Flush & Offscreen Test Compatibility**:
  - Tag each readback ring slot (grown from `3` to `6` slots) with a monotonically increasing `frame_id: u64` and `is_frame_end: bool`.
  - Keep `last_timings()` updated per-flush so existing offscreen GPU tests (`gpu_offscreen.rs` calling `read_rgba()` → `flush()` without `present()`) remain 100% compatible.
  - Accumulate CPU pass timings, `PassStoreStats`, and per-frame staged vertex bytes across all flushes of a logical frame and publish them atomically into double-buffered `completed_frame_timings()` + `completed_gpu_frame()` (`GpuFrameTelemetry`) + `last_frame_resource_stats()` (`RenderResourceStats`) when `mark_frame_complete()` runs at `present()`.

### 2. Multi-Track Hierarchical `FrameProfiler` & Post-Present Commit (`openkor-app`)
- **Decision**: Place `FrameProfiler` (uses `std::time::Instant` + Chrome Trace serializer) in `crates/openkor-app/src/live_game/profiler.rs` owned by `LiveGameSession`, and place pure-data headless POD structs (`FrameProfileSnapshot`, `ProfileTrackId`, `ProfileScopeSample`, `PassProfileRow`, `GpuTimelineSpan`, `ProfilerResourceStats`, `ProfilerHudMode`, `DevRenderOverrides`) in `crates/openkor-ui/src/hud/profiler.rs` (distinct name `ProfilerResourceStats` avoids import collision with `openkor-render::RenderResourceStats` in `openkor-app`).
- **Frame Boundary Wiring**: `InteractiveGameApp::on_render()` runs `session.render(eng, alpha)`, times `eng.present()`, times `FramePacer` wait, and then calls `session.commit_frame_profile(eng, present_dur, pacer_dur)` so the finalized frame includes `Sim`, `Render CPU` sub-phases, `Upload/Encode`, `Present`, `Pacer/Wait`, and `eng.completed_frame_timings()` / `completed_gpu_frame()` / `last_frame_resource_stats()`. On the next frame, `hud_bridge.rs` copies the latest completed `FrameProfileSnapshot` onto `HudSnapshot` **before** the `!self.is_world_ready()` early return whenever `dev_menu.open || dev_menu.profiler_hud != Off`, so the profiler works cleanly on Main Menu and Loading screens too.
- **Future Multithreading Readiness**: Each scope carries `(track: ProfileTrackId, depth: u8, name: &'static str, start_us: f32, dur_us: f32)` where `ProfileTrackId` is `Main | Worker(u8) | Gpu`. `Main` and `Gpu` are populated live; `Worker(u8)` is supported across the data model, UI track grouping, and Chrome Trace `tid` export and covered by unit tests.
- **Zero-Overhead When Unobserved**: Recording ~15 `Instant::now()` phase scopes per frame costs `< 2 µs/frame` and keeps the 240-frame rolling history warm at all times; snapshot cloning/formatting runs only when `dev_menu.open || profiler_hud != Off`.
- **Freeze Frame Semantics**: `frozen: bool` latches the latest completed `FrameProfileSnapshot` inside `FrameProfiler` so the developer can inspect spikes, scroll tables, or export that exact frame while the game keeps running (or while paused via `|| Пауза сим.`).

### 3. Pure-Rust Chrome Trace JSON Export via `Vfs`
- **Decision**: Serialize the captured history window (up to the last 60 frames, or the frozen frame + preceding context) into Chrome Trace Event Format (`{"traceEvents":[...]}`) using a deterministic `String` builder (`ph: "X"`, `cat`, `name`, `pid: 1`, `tid` per `ProfileTrackId`, `ts` in µs, `dur` in µs, plus `ph: "M"` thread-name metadata events). Choose the next unused sequential filename `openkor_trace_NNNN.json` (`0000..=9999`, mirroring `next_screenshot_path` in `crates/openkor-app/src/live_game/config.rs`) and write atomically via `Vfs::write_atomic`.
- **Rationale**: Zero `serde` dependency (honoring `AGENTS.md`), zero `unsafe`, 4-OS compatible (works identically on Windows/Linux/macOS/Android scoped storage), and opens directly in `ui.perfetto.dev` and `chrome://tracing`.

### 4. Target-Preserving Live Transient A/B Render-Pass Overrides (`DevRenderOverrides`)
- **Decision**: Introduce a compact `Copy` struct `DevRenderOverrides` (10 `bool` bypass flags, all `false` by default): `disable_shadow_csm`, `disable_shadow_spot`, `disable_env_probe`, `disable_side_mirrors`, `disable_top_mirror`, `disable_gtao`, `disable_ssr`, `disable_bloom`, `disable_fxaa`, `disable_cab_3d`.
  - **Target Allocation vs Execution Split in `RenderEngine`**: Keep existing target-lifecycle predicates (`desktop_ssr_active()`, `desktop_ao_active()`, `desktop_prepass_active()`, `bloom_enabled`, `fxaa_active()`) tied strictly to user settings so `sync_desktop_and_post_targets()` / `sync_bloom_targets()` never free or reallocate GPU targets on resize/MSAA while an A/B bypass is active. Introduce separate **effective execution predicates** (`effective_ssr_active()`, `effective_ao_active()`, `effective_prepass_active()`, `effective_bloom_active()`, `effective_fxaa_active()`) used by `submit.rs` (including gating `POST_FLAG_BLOOM_ACTIVE` and returning early before emitting the dry-road `0.00 ms` `"SSR"` profiler row) and `LiveWorldRenderer`, binding safe `1×1` white/zero fallback textures when bypassed.
  - **Clean Bypass Semantics in `LiveWorldRenderer` & `LiveGameSession`**:
    - `disable_shadow_csm`: force `csm_strength = 0.0`, push `CsmShadowUniforms::default()` (clearing `shadow_meta` so shaders never sample stale cascades), and invalidate `csm_cache` when re-enabled.
    - `disable_shadow_spot`: push `SpotShadowUniforms::default()` and return empty spot-shadow slot assignments so headlights do not sample stale atlas tiles.
    - `disable_env_probe`: skip `render_env_probe_passes` cleanly.
    - `disable_cab_3d`: skip `render_cab_interior_pass` specifically without suppressing `cab_render_info` construction so `SideMirrors` RTT remains independent.
    - `disable_side_mirrors` / `disable_top_mirror`: skip side mirror RTT+bezel / top mirror passes cleanly.
    - Frozen-backdrop refresh: in `ui_actions.rs`, applying `UiAction::SetDevRenderOverrides` while `was_frozen_backdrop` is true sets `self.needs_scene_grab = true` (matching `SetRenderDebugView`).
  - Never mutates `OpenKorSettings`, `openkor.ini`, `dev_menu.ini`, or `TRUCK.INI`; resets automatically on `on_world_unloaded()` and via `"Сбросить всё"`.

### 5. Modular `crates/openkor-ui/src/dev_menu/` Architecture & Immediate-Mode Layout
- **Decision**: Replace `crates/openkor-ui/src/dev_menu.rs` with a structured module directory:
  - `dev_menu/mod.rs`: `DevMenuState`, `DevMenuTab` (7 tabs), `DevBookmark`, `RenderDebugView`, INI load/save (`[DEBUG]` + `[BOOKMARKS]`), window drag & bottom-right `16×16` resize grip, tab bar, header, footer (status text clipped to `foot.w - 28.0` away from resize grip), input routing.
  - `dev_menu/layout.rs`: Lightweight single-source `PanelLayout` / `ScrollArea` / `Columns` geometry helpers shared identically between draw and hit-testing.
  - `dev_menu/widgets.rs`: Styled pure-Rust widgets (`button`, `toggle_pill`, `checkbox`, `slider`, `editbox`, `section_header`, `scrollbar`, `frametime_graph`, `stacked_bar`, `timeline_lane`).
  - `dev_menu/overlay.rs`: Persistent overlays — upgraded multi-mode `ProfilerHudMode` (`Off`, `Compact`, `Graph`, `Detailed`), 3D traffic/light projected tags, scenario banner.
  - `dev_menu/tabs/{vehicles,player,environment,teleport,render,profiler,scenarios}.rs`: Focused per-tab UI and interaction handlers.
- **Preserved Controls & Tab 5 (`5. Рендер`)**: Keep every existing debug control (`3D-метки ИИ-трафика`, `3D-метки света`, `Wireframe`, `Сбросить ИИ-трафик рядом`, `Камера Каб`, `VSync`, `Интерполяция`, `Лимит FPS`, `MSAA`, `Reload PBR/Каб`, `АвтоКаб`, `Отладка рендера`, scrollable Light Inspector), add the compact 2-row `DevRenderOverrides` A/B toggle pills + `"Сбросить всё"` + `ProfilerHUD` mode selector, and remove only the redundant user HUD sliders (`Пробел HUD`, `Масштаб HUD`).
- **Window Sizing, Responsive 7-Tab Bar & Pointer-Targeted Scrolling**:
  - Default size increases from `760×540` to `900×600` (clamped cleanly to viewport minus margins, down to `620×440` minimum).
  - Tab bar switches to compact labels when `win.w < 740.0` (`"1.Трансп."`, `"2.Игрок"`, `"3.Среда"`, `"4.Телеп."`, `"5.Рендер"`, `"6.Проф."`, `"7.Сцен."`, max `72 px` <= `81.7 px` per tab at `620 px`) and full labels (`"1. Транспорт"`, `"2. Игрок"`, `"3. Среда"`, `"4. Телепорт"`, `"5. Рендер"`, `"6. Профайлер"`, `"7. Сценарии"`) at `win.w >= 740.0`, always drawn with `text_clipped`.
  - Pass `(cw, ch)` into `dev_menu.handle_wheel(delta_y, snap, cw, ch)` (and cache `last_canvas_size` for keyboard `Up`/`Down` in `handle_nav`) so scrolling uses live resized visible-row counts and scrolls only the list/table under `pointer_pos`.
- **Persistent Overlay & INI Compatibility**:
  - `DevMenuState` owns `profiler_hud: ProfilerHudMode` directly (no redundant `UiAction::SetDevProfilerHudMode` needed; updates in-place and writes `dev_menu.ini` like `world_traffic`/`world_lights`).
  - `UiController::build_draw_list` invokes `dev_menu.draw(...)` whenever `self.dev_menu.open || self.dev_menu.profiler_hud != ProfilerHudMode::Off`, enabling the detachable HUD overlay on front-end/loading screens as well as in-game.
  - `load_ini` tracks `saw_profiler_hud: bool` so an explicit `profiler_hud=<0..3>` always wins over `mini_hud=<0|1>` regardless of INI line order, while legacy `mini_hud=1` (with no `profiler_hud`) migrates cleanly to `ProfilerHudMode::Compact`; `save_ini` writes both `mini_hud` and `profiler_hud` under `[DEBUG]`.

### 6. Verification of Invariants
- **Crate DAG**: `openkor-ui` remains free of `openkor-render`/`wgpu`/`winit`/`cpal`; `openkor-render` remains free of `openkor-ui`/`openkor-app`.
- **`#![forbid(unsafe_code)]`**: Zero `unsafe` anywhere; `tools/rust_audit.py` passes cleanly.
- **Determinism**: No `HashMap`/`HashSet` iteration in telemetry aggregation, INI encoding, or Chrome Trace serialization (`BTreeMap` or sorted `Vec` only). Zero simulation mutations from profiling or A/B render overrides.
- **4-OS Portability**: Works identically on Windows, Linux, macOS, and Android (including adapters without `TIMESTAMP_QUERY` and viewports down to `620×440`).

## Risks / Trade-offs

- **[Existing UI tests hardcode old 6-tab indices or Tab 5 pixel coordinates]** → Update `dev_menu` unit tests and `live_game` tests to use the new 7-tab enum (`DevMenuTab::Render`, `DevMenuTab::Profiler`, `DevMenuTab::Scenarios`) and single-source layout helpers, and add comprehensive geometry/non-overlap tests at `620×440`, `760×540`, and `900×600`.
- **[Bypassing `Prepass`/`SSR`/`GTAO`/`CSM`/`Spot` via `DevRenderOverrides` could leave stale texture/uniform state]** → Keep target-lifecycle predicates tied to user settings, gate execution on `effective_*` predicates, push default zeroed shadow uniforms (`CsmShadowUniforms::default()` / `SpotShadowUniforms::default()`) with `csm_cache` invalidation on re-enable, and verify with dedicated offscreen GPU & `live_game` tests.
- **[Multi-flush GPU timestamps on mobile/slow GPUs may lag 1–2 frames behind CPU frames]** → Tag 6 ring slots with monotonically increasing `frame_id` and surface the latest fully resolved GPU frame alongside current CPU timings (clearly marking `GPU: N/A` when unsupported or pending) without ever calling blocking `device.poll(Wait)`.
- **[Chrome Trace file writes on read-only VFS]** → Handle `Vfs::write_atomic` errors gracefully by surfacing a Russian error toast in the `dev_menu` footer without panicking.

## Migration Plan

1. Upgrade `openkor-render::PassProfiler`, `RenderResourceStats`, and effective pass-bypass predicates + GPU tests.
2. Add headless telemetry PODs (`FrameProfileSnapshot`, `ProfilerResourceStats`, `ProfilerHudMode`, `DevRenderOverrides`) to `openkor-ui` and wire `FrameProfiler` + Chrome Trace export + post-`present()` commit + live A/B overrides in `openkor-app`.
3. Refactor `crates/openkor-ui/src/dev_menu.rs` into `crates/openkor-ui/src/dev_menu/` with shared layout, 7 tabs, Tab 5 (`5. Рендер`), Tab 6 (`6. Профайлер`), detachable Profiler HUD overlay, corner resize, and pointer-targeted scrolling.
4. Update `dev_menu` & `live_game` tests and run full workspace verification gates (`fmt`, `clippy`, `test`, `rust_audit.py`, release builds).
