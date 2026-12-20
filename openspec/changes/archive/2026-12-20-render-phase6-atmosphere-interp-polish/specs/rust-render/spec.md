## ADDED Requirements

### Requirement: Per-Pixel Atmospheric Height/Horizon Fog and Refractive Droplet Shading with Classic Parity
`RenderEngine` SHALL support `atmospheric_fog_enabled` (default `false`), encoding `POST_FLAG_ATMOS_FOG` (`1 << 2`) in `FrameUniforms.frame_flags.w` without growing `FrameUniforms` or adding bindings, evaluating per-pixel distance and altitude-attenuated fog (converging to full `fog_color` by `fog_end`, skipping `IS_SKY`/`is_rhw`, mirrored in `EnvProbe` and `ssr.wgsl`) plus `SURFACE_REFRACTIVE_GLASS` droplet shading in `scene_3d.wgsl` while preserving `Classic` parity when `false`.

#### Scenario: Atmospheric fog smoothly blends distance and elevation without sky seams or Classic regression
- **WHEN** an offscreen `RenderEngine` renders low-elevation (`z = 0`), high-elevation (`z = 320`) mid-range, far-horizon (`eye_dist >= fog_end`), `IS_SKY`, and `SURFACE_REFRACTIVE_GLASS` multi-stage quads under `fog_enable = true` with `atmospheric_fog_enabled = true` vs `false`
- **THEN** when `atmospheric_fog_enabled = true`, mid-range mountain geometry has less fog than valley geometry at equal distance while far-horizon mountain geometry still reaches full `fog_color` without pop-in or sky-seam tint, `IS_SKY` stays unaffected, `SURFACE_REFRACTIVE_GLASS` with Stage 1 `SelectArg1` (`2u`) modulates `t1.rgb` by `t0.rgb * 2.0` while Stage 1 `Modulate` (`4u`) room-lightmap glass remains unmodified, `@group(0)` keeps `<= 2` SSBOs/stage with `0` storage textures, and `atmospheric_fog_enabled = false` restores bit-identical retail vertex fog and `SelectArg1` glass

### Requirement: Soft Additive Volumetric Streetlamp Glow Cones in Rain and Fog
`openkor-render` SHALL provide a pure-Rust emitter for bounded, camera-aligned additive (`SrcAlpha / One`) volumetric light cones on nearby downward streetlamps (capped at `<= 16` lamps within `85 m`, requiring `Spot` direction `z < -0.25`, fading smoothly with distance, weather intensity, and near-camera proximity) plus optional near-camera fade on vehicle headlight cones with zero extra render passes.

#### Scenario: Rainy nighttime streetlamps emit bounded soft volumetric glow cones that exclude upward lights and fade near camera
- **WHEN** the streetlamp volumetric cone emitter is evaluated with 24 candidate lights (mixing downward spotlights, upward spotlights, and point lamps across `2..120 m`) under rainy night (`intensity = 0.85`) and clear dry day (`intensity = 0.0`) conditions
- **THEN** upward spotlights are excluded, at most 16 nearest eligible lamps within `85 m` emit deterministic additive vertices (sorted by distance then index), lamps beyond `85 m` or under clear dry weather emit zero vertices, and cones within `1.5..4.0 m` of the camera attenuate smoothly to prevent screen-filling flashes

### Requirement: Anti-Aliased Alpha-Blended 3-Strip 2D Line Rasterization in `UiRenderer`
`UiRenderer` SHALL enable alpha blending on all `UiDrawCmd::Line` batches (including opaque colors) and rasterize each segment as 3 parallel strips (solid core flanked by `1 px` outer fringes tapering alpha linearly to `0.0`) using the existing 2D pipeline with zero extra shaders, bind groups, or draw calls.

#### Scenario: Opaque diagonal 2D map road lines render with smooth anti-aliased fringes and finite vertex coverage
- **WHEN** `UiRenderer` draws an opaque (`a = 255`) diagonal `UiDrawCmd::Line` at thickness `1.25 px` onto an offscreen `RenderEngine` target alongside an axis-aligned rectangle outline
- **THEN** the line batch runs with alpha blending enabled, emits 18 vertices (3 strips: core + 2 feathered fringes) producing smooth intermediate edge alpha pixels along the diagonal, skips degenerate segments (`< 1e-4`), leaves `RectOutline` crisp, and adds `0` extra GPU pipelines or textures
