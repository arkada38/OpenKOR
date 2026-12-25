# rust-app Specification (Delta: modular-vehicles)

## ADDED Requirements

### Requirement: Live World Integration of `Vehicle3dBank`, Paired `cabin.glb`, Lights, and `Classic` Policy
`LiveWorldRenderer` and `LiveGameSession` SHALL render mod vehicles via `Vehicle3dBank` across Prepass, Main Opaque, `PostSsr1x` (`Glass_Ext` after `ExteriorInterior`), Shadows, Mirrors, and `EnvProbe` (preserving light cones, glares, smoke, and `ShadowQuality::Off` shadows), pass `Lamp_ReverseL/R` and `Lamp_BrakeL/R` directly, pair `vehicles/<id>/cabin.glb`, reload all banks and VFS PNGs on `Ctrl+F5`, and revert retail overrides in `Classic` while keeping added mods rendered.

#### Scenario: Added mod vehicle drives, casts shadows, emits lights, pairs its cabin, and hot-reloads
- **WHEN** a player spawns an added mod vehicle (`vehicles/test_truck/` with `exterior.glb`, `cabin.glb`, `Lamp_HeadL/R`, and `Lamp_ReverseL/R`) via `F11` or CB Radio, switches between 1st- and 3rd-person, toggles headlights/reverse, triggers `Ctrl+F5`, and switches to `Classic`
- **THEN** Pass 3 `Prepass` + Pass 5 + Pass 7 `PostSsr1x` render hull, `ExteriorInterior`, and transparent `Glass_Ext` cleanly, headlights and reverse lamps emit from `exterior.glb` coordinates, `vehicles/test_truck/cabin.glb` loads without colliding with `inherit`, `Ctrl+F5` reloads exterior/cabin/thumbnails atomically, `Classic` keeps the added vehicle visible while reverting retail overrides to B3D, and vanilla Oracle v2 trajectories stay bit-exact

### Requirement: Donor Vehicle Blender Adapter Tooling and Authoring Guide
The workspace SHALL provide `tools/adapt_vehicle_to_openkor.py` (Blender CLI donor adapter for ETS2, BeamNG `.dae`, and Sketchfab `.glb`/`.fbx` that auto-converts embedded JPEG textures to PNG, validates 4/6-wheel symmetry and glTF size/vertex limits, and emits `vehicles/<id>/`) and `docs/VEHICLE_3D_AUTHORING.md` documenting the `vehicle.ini` schema, `exterior.glb` node/material conventions, and hot-reload workflow, without committing any retail or third-party 3D assets.

#### Scenario: Adapter script validates CLI options and authoring guide covers full vehicle package schema
- **WHEN** `tools/adapt_vehicle_to_openkor.py --help` runs via `uv run python` and `docs/VEHICLE_3D_AUTHORING.md` is inspected
- **THEN** the script documents ETS2/BeamNG/Sketchfab mapping presets, JPEG-to-PNG conversion, and 4/6-wheel symmetry/budget checks, and the guide documents every supported node role, manifest key, and budget limit
