# rust-app Delta Specification

## MODIFIED Requirements

### Requirement: Live Desktop Prepass, Depth Resolve, SSR, and Split Pass 7/8 Orchestration with Oracle Invariance
`LiveWorldRenderer` and `LiveGameSession` SHALL compile visible rooms, vehicles, and falling trees once per frame, gate Prepass on `effective_prepass_frame_active()` and Pass 6–8 SSR split (`PostSsr1x` / `CabMsaa`) on `effective_ssr_frame_active()`, keep dry High/Ultra frames (`wetness <= 0.001` outside `Normals`/`SSRConfidence`) in one unbroken MSAA `ScenePass` (and single-pass TBDR when AO is off), and preserve `openkor-oracle` bit-exactness across all modes.

#### Scenario: Live Desktop High/Ultra frame executes Prepass, DepthResolve, SSR, and Pass 7/8 while preserving Oracle invariance
- **WHEN** `LiveGameSession` runs on Desktop with `--reflections high` (and `ultra`) on a dry frame (`wetness = 0.0`), then in rain (`wetness = 1.0`) with vehicles, side/top mirrors, and 3D cab active, cycles `RenderDebugView::Normals` and `RenderDebugView::SSRConfidence`, and switches to `ReflectionQuality::Medium` and `Classic`/`Off` alongside an identical headless `LiveGameSession`
- **THEN** dry `High`/`Ultra` frames with `debug = Off` stay in an unbroken MSAA `ScenePass` without `"SSR"`, `"PostSsr1x"`, or `"Cab3D"` passes (and skip `"Prepass"`/`"DepthResolve"` when AO is off) while retaining allocated SSR targets, rainy frames and `Normals`/`SSRConfidence` execute `"Prepass"`, `"DepthResolve"` (at `msaa > 1`), `"SSR"`, `"PostSsr1x"`, and `"Cab3D"` with `msaa_seed_blits == 0`, switching to `Medium`/`Classic`/`Off` frees SSR targets cleanly, and every `oracle_frame_snapshot` matches headless bit-for-bit

### Requirement: Multi-Track Hierarchical FrameProfiler, Rolling Statistics, Freeze Frame, and Chrome Trace Export
`crates/openkor-app` SHALL provide a pure-Rust `FrameProfiler` recording hierarchical scopes across `Main` (including nested `SwapAcquire` inside `Present`), `Worker(u8)`, and `Gpu` tracks, committing completed frames into a `240`-frame ring (`Avg`/`P95`/`1% Low`/`Max`), supporting `Freeze Frame`/`Reset`, and exporting zero-spill `openkor_trace_NNNN.json` via `Vfs` without `serde` or `unsafe`.

#### Scenario: FrameProfiler computes rolling percentiles, freezes capture cleanly, and exports Chrome Trace JSON via Vfs
- **WHEN** `FrameProfiler` records multi-phase frames (`Sim`, `Cull/Compile`, `Shadows`, `EnvProbe`, `Mirrors`, `Main/Prepass`, `Cab`, `UI`, `Upload/Encode`, `Present` with nested `SwapAcquire`, `Pacer/Wait`) across `Main` and `Gpu` tracks (plus synthetic `Worker(0)` test scopes), commits after `present()`, freezes capture on a spike frame, continues recording live frames without overwriting the frozen snapshot, and triggers `DevExportProfileTrace`
- **THEN** rolling `Avg`, `P95`, `1% Low`, and `Max` match the ring buffer accurately, `FramePhaseBreakdown::swap_acquire_ms` reflects `RenderEngine::last_present_acquire_ms()`, `SwapAcquire` nests cleanly inside `Present` with zero Perfetto spill errors, the frozen `FrameProfileSnapshot` remains stable until unfrozen or reset, and `Vfs` receives an atomic sequential `openkor_trace_NNNN.json` file containing well-formed non-spilling `traceEvents` (`ph:"X"`, `pid`, `tid`, `ts`, `dur`, `name`, `GPU Tail`, packed `GPU Raw` lanes) parseable by Perfetto/Chrome Tracing with zero `serde` or `unsafe`.
