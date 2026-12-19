# Spec Delta: rust-scene

## ADDED Requirements

### Requirement: Optional "No LOD" Full-Detail Visibility Override
`LodConfig` SHALL include `no_lod: bool` (default `false`); when `no_lod == true`, `select_lod_slot` (`Lod_Draw`) SHALL select the highest-detail slot without fade blending (`n - 1` for `mode == 1` while preserving its `le_or_nan(dist + q, 1.0)` behind-camera/NaN guard, `0` for `mode == 0` and other modes) and `select_volume_lod` (`Sce_5f8f10`) SHALL force slot `0` on unnamed `SphereInside` volume LODs while leaving named room/trigger volumes and retail `no_lod == false` behavior untouched.

#### Scenario: No LOD retains full vehicle and prop detail across distance without altering named volumes
- **WHEN** `select_lod_slot` (modes `0`, `1` both in-front and behind camera/NaN, and `2` with `fade = true`) and `select_volume_lod` (for an unnamed `SphereInside` truck-detail volume vs a named `SphereInside` trigger volume and a non-sphere volume) run with `LodConfig { no_lod: true, .. }` at far distances
- **THEN** `select_lod_slot` returns `None` for behind-camera/NaN `mode == 1`, otherwise returns `primary_slot = n - 1` (`mode == 1`) or `0` (`mode == 0`/`2`) with `primary_alpha = 255` and `fade_neighbor = None`, `select_volume_lod` returns slot `0` for the unnamed `SphereInside` volume with slot-0 children while preserving normal `volume_contains` selection for named or non-sphere volumes, and `no_lod == false` remains bit-identical to retail
