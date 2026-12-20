## ADDED Requirements

### Requirement: Consolidated Multi-Room and Multi-Vehicle Submission in `LiveWorldRenderer` with Oracle Invariance
`LiveWorldRenderer` SHALL submit visible room batches (plus falling trees), EnvProbe faces, shadows, and compiled vehicle frames (across both Desktop prepass/SSR and single-pass TBDR/`Classic`/Android paths) through `SceneSubmitter::submit_compiled_frames_masked` and `submit_compiled_shadow_frames`, exposing aggregated `SceneSubmitStats` telemetry while measurably reducing 3D GPU draw calls and keeping `openkor-oracle` bit-exact.

#### Scenario: Dense retail world frame reduces 3D draw calls via instancing and dynamic consolidation with Oracle parity
- **WHEN** `LiveGameSession` renders a retail world frame (across `High` Clustered + CSM + Desktop SSR/GTAO and `Classic` modes, cab and chase views) on an offscreen `RenderEngine` alongside an unrendered headless `LiveGameSession`
- **THEN** `engine.last_flush_stats().instanced_draw_calls_3d > 0`, `engine.last_flush_stats().instances_drawn_3d > engine.last_flush_stats().draw_calls_3d`, `session.last_scene_submit_stats()` reports `instanced_batches > 0` or `dynamic_batches_merged > 0` with `batches_submitted` strictly fewer than accounted raw scene batches, and every `oracle_frame_snapshot` matches headless stepping bit-for-bit
