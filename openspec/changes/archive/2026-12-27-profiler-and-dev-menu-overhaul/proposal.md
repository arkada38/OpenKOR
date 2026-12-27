# Proposal

## Why

OpenKOR's current diagnostics have two structural bottlenecks that now hinder rendering and CPU optimization:
1. **`PassProfiler` gives an incomplete and distorted view of frame cost**: it only times `wgpu` command encoding inside `flush_internal()` (~0.3 ms) while omitting simulation, scene culling/compilation, upload, and present/wait time, and it sums raw `(end - start)` GPU timestamps per aggregated label (`SSR`, `PostSsr1x`, `Cab3D`, `GTAO`, `ShadowSpot`), which double-counts overlapping TBDR passes on Apple Silicon/Metal and mobile Vulkan (reporting e.g. `47 ms` GPU sum inside a `13.3 ms` frame). It also lacks frame history, percentiles, spike freezing, resource counters, and external trace export.
2. **`dev_menu` (`F11`) has outgrown its 1:1 C++ port**: `crates/openkor-ui/src/dev_menu.rs` is a 3,654-line monolith with hardcoded `760×540` pixel coordinates duplicated between draw and hit-test code, and Tab 5 (`Отладка`) mixes user HUD preferences (already in OpenKOR Settings), hot-reload tools, debug views, light inspector, and an 11-row unscrollable profiler table with no live A/B toggles for modern render passes.

Overhauling both together establishes a future-proof, multi-track profiler (ready for future worker threads and parallel culling/loading) and a clean, maintainable developer menu without adding external UI or serialization dependencies.

## What Changes

- **Overlap-Safe GPU & Resource Telemetry (`openkor-render`)**:
  - Extend `PassProfiler` to retain raw GPU timestamp intervals `(start_tick, end_tick)` in exact `u64` ticks per pass across multi-flush frames, computing overlap-free union durations per aggregated label, total GPU wall-clock span (`max(end) - min(start)`), overlap ratio, and normalized timeline spans (converting only relative tick deltas via `timestamp_period_ns`), while keeping per-flush `last_timings()` intact for offscreen tests and publishing completed-frame telemetry on `mark_frame_complete()`.
  - Expose per-frame GPU resource and accumulated pass-store telemetry (`RenderResourceStats`: accumulated `PassStoreStats`, live texture/static-buffer/pipeline counts, per-frame staged bytes, `estimated_target_vram_bytes()`, adapter/backend summary).
- **Multi-Track Hierarchical `FrameProfiler` & Export (`openkor-app`)**:
  - Introduce a zero-`unsafe`, pure-Rust `FrameProfiler` owned by `LiveGameSession` recording hierarchical CPU scopes across tracks (`Main`, reserved `Worker(u8)`, and `Gpu`), covering `Frame Total`, `Sim`, `Render CPU` sub-phases (`Cull/Compile`, `Shadows`, `EnvProbe`, `Mirrors`, `Main/Prepass`, `Cab`, `UI`), `Upload/Encode`, `Submit/Present`, and `Pacer/Wait`, committed cleanly after `present()`/`FramePacer`.
  - Maintain a bounded 240-frame ring buffer with rolling `Avg`, `P95`, `1% Low`, and `Max` metrics, transient **Freeze Frame** capture (freezes profiler inspection on demand without pausing the game unless requested), and manual pure-Rust **Chrome Trace Event JSON** export (`openkor_trace_NNNN.json` via `Vfs`, directly loadable in `ui.perfetto.dev`) with zero `serde` dependency.
- **Live Transient A/B Render-Pass Overrides (`openkor-ui` + `openkor-app` + `openkor-render`)**:
  - Add transient (never persisted to `openkor.ini`, `dev_menu.ini`, or `TRUCK.INI`) developer pass-bypass switches (`ShadowCSM`, `ShadowSpot`, `EnvProbe`, `SideMirrors`, `TopMirror`, `GTAO`, `SSR`, `Bloom`, `FXAA`, `Cab3D`) gated via dedicated effective-execution predicates without tearing down user render targets or leaving stale shadow uniforms.
- **Modular `dev_menu` Overhaul & Detachable Profiler HUD Overlay (`openkor-ui`)**:
  - Refactor monolithic `crates/openkor-ui/src/dev_menu.rs` into a cohesive `crates/openkor-ui/src/dev_menu/` module (`mod.rs`, `layout.rs`, `widgets.rs`, `overlay.rs`, and per-tab modules) backed by a shared immediate-mode layout cursor (eliminating draw vs hit-test coordinate drift), corner window resizing, responsive compact/full tab labels at `620 px`, and pointer-targeted mouse-wheel scrolling in all list/table panels.
  - **BREAKING (tab numbering & Tab 5 layout)**: Expand `dev_menu` from 6 tabs to **7 tabs**: `1. Транспорт`, `2. Игрок`, `3. Среда`, `4. Телепорт`, `5. Рендер`, `6. Профайлер`, `7. Сценарии` (keyboard shortcuts `1..7`, `Left`/`Right`, `Tab`).
  - **BREAKING (removed duplicate user sliders)**: Remove redundant user HUD controls (`Пробел HUD`, `Масштаб HUD`) from `dev_menu` (they remain authoritative in OpenKOR Settings / `openkor.ini`), while preserving all existing debug controls (`3D-метки ИИ-трафика`, `3D-метки света`, `Wireframe`, `Сбросить ИИ-трафик рядом`, `Камера Каб`, `VSync`, `Лимит FPS`, `Интерполяция`, `MSAA`, `Reload PBR/Каб`, `АвтоКаб`, `Отладка рендера`, Light Inspector) and adding live transient A/B pass toggles on `5. Рендер`.
  - Build `6. Профайлер` with frametime graph (60/120 FPS reference lines), CPU/GPU phase breakdown bars, GPU timeline lanes (showing true overlap), scrollable pass table, resource/VRAM summary, `Freeze / Resume`, `Сброс`, and `Экспорт Trace`.
  - Upgrade persistent `Mini-HUD` into a multi-mode **Detachable Profiler HUD Overlay** (`Выкл` → `Компакт` → `График` → `Детально`, persisted via `dev_menu.ini [DEBUG] profiler_hud=<0..3>` alongside `mini_hud=<0|1>`) visible across both gameplay and front-end/loading screens when `F11` is closed.

### Architecture & 4-OS Portability Fit

- **100% Pure Rust & Zero New Dependencies**: Built strictly with existing `UiDrawList` primitives (`SolidRect`, `Line`, `text`, `text_clipped`, `Mono8x16`) and standard library timing (`std::time::Instant`). No `egui`, no `serde`, no `unsafe` (`#![forbid(unsafe_code)]` preserved across all 17 crates).
- **Strict Crate DAG & Headless Purity**: `openkor-ui` remains 100% headless with POD telemetry snapshots (`FrameProfileSnapshot`, `ProfilerResourceStats`, `DevRenderOverrides`); `openkor-render` owns GPU timestamp tick resolution and `RenderResourceStats`; `openkor-app` orchestrates `FrameProfiler`, Chrome Trace export via `Vfs`, and read-only `LiveWorldRenderer` pass gating.
- **4-OS Portability (Windows, Linux, macOS, Android)**:
  - Gracefully handles adapters without `wgpu::Features::TIMESTAMP_QUERY` (e.g., certain Android Vulkan drivers or software adapters) by displaying full CPU breakdown and `GPU: N/A` cleanly.
  - Adapts default/clamped window dimensions, tab label density (`< 740 px` compact labels), and corner-resize bounds to viewport size (`620×440` minimum, `900×600` desktop default clamped cleanly on smaller Android screens).
  - Routes all `dev_menu.ini` and trace export I/O through case-insensitive `Vfs` (`write_atomic`), preserving Android scoped storage and Linux case-sensitivity.
  - Strictly presentation-only: zero impact on `openkor-oracle` determinism, `.pl1` saves, `.tr` replays, or `TRUCK.INI`.

### Out of Scope

- Implementing multithreaded scene culling, background asset streaming, or a dedicated render thread (this change only prepares the multi-track profiler data model for future parallel work).
- Adding external immediate-mode GUI libraries (`egui`, `imgui`) or serialization crates (`serde`, `toml`).
- Modifying retail formats (`TRUCK.INI`, `.pl1`, `.tr`) or changing `openkor.ini` user settings schema.
- Adding full-text search/filter input boxes inside Vehicle/Town/Bookmark/Scenario lists or live 3D entity/material property editors (can follow cleanly on top of the new `dev_menu/` layout engine).
- Changing GPU shader algorithms or optimizing `SSR`/`PostSsr1x`/`Cab3D` performance directly (this change builds the accurate measurement & A/B isolation tools first).

## Capabilities

### New Capabilities
<!-- None: all new behaviors extend existing workspace crate capabilities cleanly. -->

### Modified Capabilities
- `rust-render`: Extend `PassProfiler` with exact `u64` GPU `(start_tick, end_tick)` interval recording, overlap-free union aggregation, GPU wall-clock & overlap telemetry, completed-frame multi-flush accumulation, `RenderResourceStats`, and target-preserving effective pass-bypass predicates on `RenderEngine`.
- `rust-ui`: Refactor `dev_menu` into a modular immediate-mode layout UI with 7 tabs (`1..7`), resizable window & pointer-targeted scrollable tables, dedicated `5. Рендер` (preserving all debug controls, adding transient A/B pass-bypass toggles, removing duplicate user HUD sliders) and `6. Профайлер` (frametime graph, CPU/GPU breakdown, GPU timeline, Freeze Frame, trace export trigger), plus a multi-mode detachable Profiler HUD overlay persisted in `dev_menu.ini [DEBUG]`.
- `rust-app`: Add multi-track hierarchical `FrameProfiler` with 240-frame ring history, `Avg`/`P95`/`1% Low`/`Max` statistics, Freeze Frame capture, pure-Rust Chrome Trace JSON export (`openkor_trace_NNNN.json`) via `Vfs`, live transient render-pass A/B override wiring in `LiveWorldRenderer`/`RenderEngine`, and `FrameProfileSnapshot` forwarding into `HudSnapshot` (including front-end/loading screens) while preserving bit-exact `openkor-oracle` invariance.

## Impact

- **`crates/openkor-render`**: `src/engine/profiler.rs`, `src/engine/mod.rs`, `src/engine/submit.rs`, `src/types.rs`, `src/lib.rs`, GPU offscreen tests.
- **`crates/openkor-ui`**: Replace monolithic `src/dev_menu.rs` with `src/dev_menu/` directory module; update `src/hud/mod.rs` + `src/hud/profiler.rs` (`HudSnapshot`, `FrameProfileSnapshot`, `ProfilerResourceStats`, `ProfilerHudMode`, `DevRenderOverrides`), `src/input.rs` (`UiAction` variants), `src/controller.rs`, `src/lib.rs`, and `dev_menu` unit tests.
- **`crates/openkor-app`**: Add `src/live_game/profiler.rs` (`FrameProfiler` + Chrome Trace JSON serializer), wire CPU scope recording and post-present commit in `src/interactive.rs`, `src/live_game/session/mod.rs`, `src/live_game/renderer/mod.rs`, `src/live_game/renderer/passes.rs`, `src/live_game/session/hud_bridge.rs`, and `src/live_game/session/ui_actions.rs`, plus unit/integration tests.
- **Documentation / Specs**: Update `openspec/specs/{rust-render,rust-ui,rust-app}/spec.md` via deltas; no new `DEVIATIONS.md` entries required (pure developer diagnostics/UI tooling).
