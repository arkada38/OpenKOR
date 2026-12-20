## ADDED Requirements

### Requirement: Live Atmospheric Fog, Outdoor Streetlamp Cones, Unified Zoom, Dry-Asphalt Tire Smoke, and Shaded Windshield Beads with Oracle Invariance
`LiveGameSession` and `LiveWorldRenderer` SHALL wire `atmospheric_fog` (with outdoor rainy-night streetlamp cones from `main_scene_lamps`), opt-in `unified_zoom` (`1.00..=2.40` across cab and chase views while keeping retail chase dolly and `TRUCK.INI` `1.2..=2.0` intact and pinning the 3D chase panel to `xpyr = 2.0`), opt-in dry-asphalt `tire_smoke`, and height-shaded `WindscreenRainState` beads while keeping `openkor-oracle` bit-exact.

#### Scenario: Live session exercises Phase 6.2 visuals, unified zoom, tire smoke, and shaded windshield beads without perturbing Oracle state
- **WHEN** `LiveGameSession` runs with `atmospheric_fog=true`, `tire_smoke=true`, `unified_zoom=true`, outdoor rainy night streetlamps, dry-asphalt wheel slip, active windshield rain, and `Home`/`End` zoom inputs across cab and chase views alongside an unrendered headless `LiveGameSession`
- **THEN** `RenderEngine` receives `atmospheric_fog_enabled = true` (off under `Classic`), outdoor rainy-night streetlamps emit bounded additive cones (suppressed under roofs/tunnels), `unified_zoom` applies `zoom_xpyramid` (`1.00..=2.40`) to cab and chase views without clipping the 3D chase speedometer panel or writing outside `1.2..=2.0` to `TRUCK.INI`, dry-asphalt wheel slip (`0.5 < skid_21032 <= 1.5`, `skid_21036 > 0.35`, `wetness < 0.45`) emits bounded tire smoke puffs, `WindscreenRainState` stamps rounded height-shaded beads cleanly cleared by wipers, and every `oracle_frame_snapshot` matches headless stepping bit-for-bit

### Requirement: Full 120–240+ Hz Sub-Tick Interpolation for Weather Time and Presentation Particles
`LiveWorldRenderer` SHALL pass interpolated `render_frame_time` into `build_live_weather_params` and interpolate presentation-only `VehicleParticle` (`pos`, `age`, `swirl_rad`), `SprayDropFx` (`pos`), and `DebrisChunkFx` (`pos`, `spin_angle`) across fixed 60 Hz ticks using `eff_alpha` in `render_fx_overlay` (both main view and mirrors, snapping cleanly on spawn, pause, reset, or `--lockstep-60hz`), with zero simulation state mutation.

#### Scenario: Sub-tick alpha blending advances weather time and active particles monotonically between 60 Hz ticks
- **WHEN** `LiveWorldRenderer` steps one 60 Hz simulation tick with active `VehicleParticle`, `SprayDropFx`, and `DebrisChunkFx` instances and evaluates presentation state at `eff_alpha = 0.0`, `0.5`, and `1.0`
- **THEN** particle positions, ages, swirl/spin angles, and weather frame time blend smoothly and monotonically from start-of-tick (`alpha = 0.0`) to end-of-tick (`alpha = 1.0`) in both main and mirror renders, freshly spawned particles and `clear_interp_poses()` snap cleanly without backward jumps, and `--lockstep-60hz` / paused renders stay exact at `alpha = 1.0`
