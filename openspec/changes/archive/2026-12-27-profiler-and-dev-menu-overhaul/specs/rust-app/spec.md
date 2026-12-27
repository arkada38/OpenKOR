# rust-app Delta Specification

## MODIFIED Requirements

### Requirement: Immutable PreparedRenderFrame Multi-View Rendering, materials.ini Loading, and PassProfiler Wiring
`LiveWorldRenderer` and `LiveGameSession` SHALL build an immutable `PreparedRenderFrame` once per frame so all render views traverse `&SceneGraph` read-only with zero `&mut SceneGraph` mutations, load optional `materials.ini` overrides via `Vfs`, warm core PSOs in `WarmupGpuScene`, and forward completed-frame `FrameProfileSnapshot` telemetry into `HudSnapshot` (including front-end/loading screens when observed) while preserving Oracle bit-exactness.

#### Scenario: Live multi-view frame renders read-only over SceneGraph and surfaces PassProfiler timings with Oracle invariance
- **WHEN** `LiveGameSession` boots with an optional `materials.ini` overlay in `--mod-dir`, completes `GpuLoadStep::WarmupGpuScene`, and renders live frames (main view, sky, weather, vehicles, mirrors, 3D cab, front-end/loading screens with Profiler HUD active, and `F11` Tab 6 open) alongside an unrendered headless session
- **THEN** `LiveWorldRenderer::render` performs zero `&mut SceneGraph` node/material mutations, `materials.ini` overrides apply deterministically, `GpuLoadStep::WarmupGpuScene` warms core pipelines cleanly, `HudSnapshot::frame_profile` populates completed-frame CPU phase durations, overlap-safe GPU timings, rolling stats, and resource counters (even before world load), and every `OracleFrameSnapshot` matches headless stepping bit-for-bit

## ADDED Requirements

### Requirement: Multi-Track Hierarchical FrameProfiler, Rolling Statistics, Freeze Frame, and Chrome Trace Export
`crates/openkor-app` SHALL provide a pure-Rust `FrameProfiler` owned by `LiveGameSession` recording hierarchical scopes across `Main`, reserved `Worker(u8)`, and `Gpu` tracks, committing completed frames after `present()`/`FramePacer` into a `240`-frame ring (`Avg`/`P95`/`1% Low`/`Max`), supporting non-pausing `Freeze Frame` and `Reset`, and exporting `openkor_trace_NNNN.json` via `Vfs` without `serde` or `unsafe`.

#### Scenario: FrameProfiler computes rolling percentiles, freezes capture cleanly, and exports Chrome Trace JSON via Vfs
- **WHEN** `FrameProfiler` records multi-phase frames (`Sim`, `Cull/Compile`, `Shadows`, `EnvProbe`, `Mirrors`, `Main/Prepass`, `Cab`, `UI`, `Upload/Encode`, `Present`, `Pacer/Wait`) across `Main` and `Gpu` tracks (plus synthetic `Worker(0)` test scopes), commits after `present()`, freezes capture on a spike frame, continues recording live frames without overwriting the frozen snapshot, and triggers `DevExportProfileTrace`
- **THEN** rolling `Avg`, `P95`, `1% Low`, and `Max` match the ring buffer accurately, the frozen `FrameProfileSnapshot` remains stable until unfrozen or reset, and `Vfs` receives an atomic sequential `openkor_trace_NNNN.json` file containing well-formed `traceEvents` (`ph:"X"`, `pid`, `tid`, `ts`, `dur`, `name`) parseable by Perfetto/Chrome Tracing with zero `serde` or `unsafe`.

### Requirement: Live Transient Render-Pass A/B Override Wiring with Oracle Invariance
`LiveGameSession` and `LiveWorldRenderer` SHALL apply transient `DevRenderOverrides` live without mutating `OpenKorSettings` or `openkor.ini`, gating `ShadowCSM`, `ShadowSpot`, `EnvProbe`, `SideMirrors`, `TopMirror`, `GTAO`, `SSR`, `Bloom`, `FXAA`, and `Cab3D` cleanly without stale shadow uniforms or breaking side mirrors, re-arming frozen-backdrop grabs on toggle, clearing on unload, and keeping `openkor-oracle` bit-exact.

#### Scenario: Bypassing render passes live reduces executed passes while keeping simulation and saved settings untouched
- **WHEN** `LiveGameSession` receives `UiAction::SetDevRenderOverrides` disabling `ShadowCSM`, `ShadowSpot`, `SSR`, `GTAO`, and `Cab3D` on a live High-preset frame (and while a frozen backdrop is active), renders alongside a headless session, and later resets overrides or unloads the world
- **THEN** bypassed passes are skipped (with default zeroed CSM/Spot shadow uniforms and `csm_strength = 0`, `SideMirrors` staying intact when only `Cab3D` is bypassed, and `needs_scene_grab` re-armed under frozen backdrops), bypassed passes disappear from `FrameProfileSnapshot`, restoring overrides immediately resumes them cleanly (invalidating `csm_cache`), `openkor.ini` and `TRUCK.INI` remain untouched, and every `OracleFrameSnapshot` stays bit-exact identical to headless execution.
