# Spec Delta: rust-ui

## ADDED Requirements

### Requirement: PassProfiler Frame Timing Telemetry in Dev Menu
`crates/openkor-ui` SHALL carry headless `PassTimingEntry` records (`label`, `cpu_ms`, `gpu_ms: Option<f32>`) on `HudSnapshot` and display a compact pass-timing readout side-by-side with Light Inspector inside the height-clamped bottom region of `dev_menu` Tab 5 (`Отладка`) without overlapping or overflowing at minimum (`440 px`) or default (`540 px`) panel height.

#### Scenario: Dev Menu Tab 5 renders CPU and optional GPU pass timings cleanly without hitbox overlap
- **WHEN** `HudSnapshot` provides `pass_timings` (both with `gpu_ms: Some(..)` and `gpu_ms: None`) and `dev_menu` Tab 5 (`Отладка`) builds its draw list at minimum (`440 px`) and default (`540 px`) panel heights
- **THEN** Tab 5 renders Light Inspector (left) and formatted pass timings (`CPU` and optional `GPU` ms, right) strictly inside panel bounds with zero overlap against interactive Tab 5 controls and zero GPU dependencies in `openkor-ui`
