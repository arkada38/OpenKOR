## ADDED Requirements

### Requirement: Live Desktop Prepass, Depth Resolve, SSR, and Split Pass 7/8 Orchestration with Oracle Invariance
`LiveWorldRenderer` and `LiveGameSession` SHALL compile visible rooms, vehicles, and falling trees once per frame and, when Desktop SSR (`High | Ultra`, non-Android) is active, execute Pass 3 Prepass, Depth Resolve, Pass 5 MSAA opaque, Pass 6 SSR + composite, Pass 7 `1×` transparents + side mirrors, Pass 8 MSAA-preserving 3D cab, and trailing top mirror, keeping Android and `< High`/`Classic` on single-pass TBDR and `openkor-oracle` bit-exact.

#### Scenario: Live Desktop High/Ultra frame executes Prepass, DepthResolve, SSR, and Pass 7/8 while preserving Oracle invariance
- **WHEN** `LiveGameSession` runs on Desktop with `--reflections high` (and `ultra`) in rain with vehicles, side/top mirrors, and 3D cab active, cycles `RenderDebugView::Normals` and `RenderDebugView::SSRConfidence`, then switches to `ReflectionQuality::Medium` and `Classic`/`Off` alongside an identical headless `LiveGameSession`
- **THEN** `High` and `Ultra` execute `"Prepass"`, `"DepthResolve"` (at `msaa > 1`), `"SSR"`, and `"Cab3D"` with single-compile room/vehicle/tree reuse and `msaa_seed_blits == 0`, side mirrors render behind cab A-pillars and the top mirror renders over the cab roof, switching to `Medium`/`Classic`/`Off` drops Prepass/SSR passes and restores single-pass TBDR, and every `oracle_frame_snapshot` matches headless bit-for-bit
