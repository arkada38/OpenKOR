## ADDED Requirements

### Requirement: Per-Pass Emissive Gain Override in `SceneSubmitter`
`FrameRenderParams` SHALL expose an optional `emissive_gain_override: Option<f32>` (default `None`) applied by `SceneSubmitter` to submitted batches carrying `PBR_MAP_EMISSIVE`: leaving `None` unchanged, clearing `PBR_MAP_EMISSIVE` cleanly when `Some(g)` with `g <= 1e-4`, and clamping `semantic_material.emissive_gain` to `1e-3..=8.0` when `g > 1e-4` with zero extra GPU pipelines, shaders, or SSBOs.

#### Scenario: Sidecar emissive map is suppressed at zero gain and scaled cleanly when enabled
- **WHEN** `SceneSubmitter` submits a compiled 3D batch whose cluster texture has an uploaded `*_emissive.png` sidecar under `emissive_gain_override = Some(0.0)`, `Some(1.4)`, and `None` onto an offscreen `RenderEngine` in Modern mode (and again in `Classic`)
- **THEN** `Some(0.0)` clears `PBR_MAP_EMISSIVE` so the unlit dark surface shows zero emissive glow, `Some(1.4)` illuminates only the emissive mask texels cleanly above the unlit baseline, `None` preserves default sidecar emissive behavior, `Classic` bypasses sidecar maps altogether, and repeated renders stay byte-identical

### Requirement: Read-Only Curved Cylindrical Rain-Glass Mesh Builder with Live Refraction UVs
`crates/openkor-render` SHALL provide a pure-Rust `#![forbid(unsafe_code)]` curved rain-glass builder that projects a 4-vertex retail `CABINES.B3D` `Glass` quad onto a `32×8` cylinder at `cab_radius * 1.02`, restores degenerate zero-`front` `Mat3x4` row 1 (`front = up.cross(right).normalized()`) without mutating `&SceneGraph`, preserves `uv0` droplets, and evaluates per-frame `env_kind == 3` refraction `uv1` from `cab_view_mat * proj_mat`.

#### Scenario: Degenerate retail GlassSpace quad projects onto a 32×8 cylinder with valid dynamic refraction UVs
- **WHEN** the curved rain-glass builder receives a retail 4-vertex `Glass` quad, a degenerate `Mat3x4` with zero row 1 (`m[3..6] == [0, 0, 0]`, as in `ZilGlassSpace`/`DafGlassSpace`/`GazelGlassSpace`), `cab_radius = 1.750`, and a live `cab_view_mat * proj_mat`
- **THEN** the builder recovers a right-handed `front` row (`det > 0`), emits 297 finite vertices (`33×9`) and 1536 indices (`32×8×2` triangles) with cab-space horizontal radii `1.750 * 1.02 ± 1e-4`, preserves `uv0` monotonically across `[u0..u1, v0..v1]`, populates `uv1` via `env_kind == 3` refraction (`u1 = p.x / 7 + 0.5`, `v1 = 0.6 - p.z * 0.25`, non-constant `v1`), and returns `None` cleanly on invalid inputs without panicking
