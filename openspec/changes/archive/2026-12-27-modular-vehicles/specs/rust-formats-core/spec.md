# rust-formats-core Specification (Delta: modular-vehicles)

## ADDED Requirements

### Requirement: Pure-Rust Modular Vehicle Manifest Parsing (`vehicle.ini`)
`openkor-formats` SHALL provide a `#![forbid(unsafe_code)]`, zero-`serde` parser for `vehicles/<id>/vehicle.ini` (`schema_version = 1`) over `IniDocument`, validating ASCII `[a-z0-9_-]` IDs (`<= 29` bytes), required `inherit` and `category` (`car`, `lorry`, `tractor`), `1..=6` `paint_presets`, path traversal safety, and finite numeric bounds across `[VEHICLE]`, `[PHYSICS]`, `[ECONOMY]`, `[PAINT]`, `[LIGHTS]`, `[AUDIO]`, and `[CABIN]`, returning typed errors on malformed input.

#### Scenario: Valid vehicle manifest parses cleanly and malformed inputs fail closed
- **WHEN** `VehicleModManifest::parse_ini` parses a valid `schema_version = 1` INI (`inherit = Zil`, `category = tractor`, `price = 85000`, `power_hp = 360`, `paint_presets` of 1..=6 RGB entries, `buyable = true`, `ai_traffic = false`) plus invalid inputs (`schema_version = 2`, `model = ../bad.glb`, `mass_kg = -10`, `7` paint presets, `id` > 29 bytes)
- **THEN** the valid manifest decodes deterministically with defaults, and every malformed or out-of-range input returns a typed `Err` without panicking

### Requirement: Headless CPU `.glb` Vehicle Geometry and Marker Probe
`openkor-formats::gltf` SHALL provide a pure-CPU vehicle geometry probe (`probe_glb_vehicle_geometry`) extracting sorted `Wheel0..5` world rest hubs and radii (validating 4- or 6-wheel symmetry constraints), non-wheel/non-marker hull `bbox_min`/`bbox_max`, `Hitch`, `Cam_Driver`, optional `MirrorL`/`MirrorR`, and `Lamp_Head`/`Tail`/`Brake`/`Reverse` emitter poses in OpenKOR Z-up meters without GPU dependencies.

#### Scenario: Probing a Z-up converted `.glb` returns exact wheel, mirror, hitch, eye, lamp, and hull metrics
- **WHEN** `probe_glb_vehicle_geometry` inspects a `.glb` scene containing body meshes, 4 or 6 symmetric `Wheel0..5` cylinders at known offsets and radius `0.55 m`, `Hitch`, `Cam_Driver`, `MirrorL`/`MirrorR`, and `Lamp_HeadL`/`Lamp_ReverseL` empties
- **THEN** it extracts exact wheel hub positions and `0.55 m` radius, rejects asymmetric 6-wheel or unsupported 8-wheel layouts with a typed error, excludes wheels and markers from body `bbox`, and returns deterministic sorted marker metadata
