# rust-render Delta Specification

## MODIFIED Requirements

### Requirement: FrameTargets, FramePipeline Warmup, and PassProfiler Telemetry
`crates/openkor-render` SHALL encapsulate render-target lifecycle (resize, MSAA, render scale, suspend/resume, TBDR `StoreOp::Discard`) in `FrameTargets`, expose `FramePipeline::warmup_core_pipelines` for safe loading-screen PSO pre-warming without `unsafe` caches, and provide `PassProfiler` reporting per-pass CPU encoding durations alongside overlap-safe optional `TIMESTAMP_QUERY` GPU intervals and wall-clock span when supported by the adapter.

#### Scenario: FrameTargets lifecycle, PSO warmup, and PassProfiler work across adapters with or without GPU timestamps
- **WHEN** `RenderEngine` runs `warmup_core_pipelines()`, executes a multi-pass frame with `PassProfiler` enabled on adapters with and without `wgpu::Features::TIMESTAMP_QUERY`, resizes, toggles MSAA/render scale, and suspends/resumes
- **THEN** core 3D, 2D, and resolve pipelines compile without validation errors, `PassProfiler` always reports finite non-negative CPU pass durations and populates GPU interval/union timings only when `TIMESTAMP_QUERY` is supported (silently `None` otherwise), and target recreation preserves textures and static slabs

## ADDED Requirements

### Requirement: Overlap-Safe GPU Pass Interval Union, Wall-Clock Span, and Resource Telemetry
`PassProfiler` SHALL retain raw GPU `[start_tick, end_tick]` `u64` tick intervals across multi-flush frames, merge overlapping intervals in exact ticks before converting relative deltas via `timestamp_period_ns` into union GPU duration, wall-clock span, overlap ratio, and timeline spans, publish completed-frame snapshots on `mark_frame_complete()` while keeping per-flush `last_timings()`, and expose `RenderResourceStats` plus target-preserving pass-bypass predicates on `RenderEngine`.

#### Scenario: Overlapping sub-passes merge into union GPU duration bounded by GPU wall-clock span
- **WHEN** `PassProfiler` aggregates overlapping GPU tick intervals under one label (e.g., `"SSR"` sub-passes `[100, 400]` and `[250, 500]` at a high `u64` counter base) alongside `[450, 700]` across two flushes of one frame, and `RenderEngine` toggles transient pass bypasses (`disable_gtao`, `disable_ssr`, `disable_bloom`, `disable_fxaa`)
- **THEN** merged `"SSR"` GPU duration equals exact union (`400` ticks, not `550`), frame GPU wall-clock equals `600` ticks without `f64` mantissa loss or `u64` overflow, `completed_frame_timings()` and accumulated `RenderResourceStats` retain all flushes on `mark_frame_complete()` while `last_pass_timings()` still updates per flush for offscreen tests, and transient pass bypasses skip pass execution/flags with safe `1×1` fallbacks without freeing user targets
