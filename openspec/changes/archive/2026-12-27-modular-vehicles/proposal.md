# Proposal

## Why

OpenKOR already supports modular 3D `.glb` interior cabins (`Cabin3dBank`), but exterior vehicles are still bound exclusively to retail `COMMON/TRUCKS.B3D` meshes with opaque windows and fixed 27-slot CB Radio ordering. Adding self-contained, zero-conflict modular vehicle packages (`vehicles/<id>/`) unlocks adding brand-new drivable tractors, lorries, and cars (as well as optional full exterior+interior upgrades of retail trucks) with transparent exterior glass revealing `ExteriorInterior` (`LOD1`), live animated wheels/lights, automatic physics derivation from `.glb`, safe `.pl1` save compatibility, and direct donor conversion from ETS2, BeamNG, and Sketchfab.

## What Changes

- **Self-contained modular vehicle packages (`vehicles/<id>/`)**:
  - Auto-discover `vehicles/*/vehicle.ini` (`schema_version = 1`, parsed via `openkor-formats::ini` over `Vfs` in deterministic `BTreeMap` order; zero `serde`/`toml`; ASCII `[a-z0-9_-]` IDs `<= 29` bytes; `1..=6` `paint_presets`).
  - Support all drivable classes (`tractor`, `lorry`, `car`) with 4-wheel and 6-wheel physical layouts: a new `<id>` appends cleanly to `CarCatalog` at `>= retail_count` (`< 1000` cap, preserving all retail indices and `type_groups[1..=7]` untouched), while an `<id>` matching a retail vehicle applies an opt-in exterior/parameter override.
  - Derive physics/drivetrain/sound profile from `inherit = <RetailName>` (e.g. `Zil`, `Kamaz`, `Volvo`, `Bmw`) with human-readable overrides (`display_name`, `category`, `price`, `power_hp`, `mass_kg`, `top_speed_kmh`, `gear_count`, `payload_kg`, `paint_presets`, `buyable`, `ai_traffic`).
  - Automatically extract `Wheel0..5` mount coordinates and radii (with 6-wheel symmetry validation), body collision `bbox` (synthesizing `pts_a`, `pts_4`, and 6 AABB `planes`), `Hitch` fifth-wheel point, `Cam_Driver` eye origin, optional `MirrorL`/`MirrorR` camera mounts, and `Lamp_*` emitter positions directly from `exterior.glb` on CPU in `openkor-formats` (headless-safe, zero GPU dependency) when not explicitly overridden in `vehicle.ini`.
- **Category-safe world, economy, and `.pl1` save integration (`openkor-ai` + `openkor-world` + `openkor-ui`)**:
  - Introduce `CarTypeCatalog::category_of(car_type)` and migrate all runtime `type_groups` classification checks (`vehicle/types.rs`, `cab/lifecycle.rs`, `cab/drivetrain.rs`, `DmCatalog`, `env.rs`, `vehicle/setup.rs`, `ui_hooks.rs`, `hud_bridge.rs`, `passes.rs`) without altering `type_groups[1..=7]`.
  - Synthesize valid `CarModelRuntime` (`body_frame_704`, `wheel_frames_272`, `has_cluster_984[0..6]`) for added vehicles and preserve `Classic`-compatible retail geometry for overrides.
  - Register `buyable = true` mod vehicles dynamically in `AiWorld` (`VehicleDescr` with explicit `is_mod_buyable` / `allow_ai_traffic` flags, cloned `trailer_indices`, re-registered after every `AiWorld::initialize`, keeping `world_rng` untouched when `ai_traffic = false`) and extend CB Radio ordering (`EconomyDialog`, `CbVehicleOrderSnapshot`) beyond 27 models and 4 colors with aspect-fitted `UiPackId::VfsPng` `preview.png` thumbnails.
  - Add an optional CFBF stream `OKOR_VEH` inside `.pl1` save slots written **only** when a save references mod vehicles: remaps `ANM` `type_and_variant` and all `XAI` `TotlStream` vehicle refs (`Pveh`, `Sveh`, `PresentSubchunk::Vhcl`; both `vehicle_a` and `vehicle_b`) stably by string `vehicle_id` across mod reorderings and falls back safely to `inherit` (with `sub_variant` reset) if a mod is removed, leaving vanilla `.pl1` saves 100% byte-identical.
- **Unified 3D exterior vehicle renderer (`Vehicle3dBank` in `openkor-render` + `openkor-app`)**:
  - Render `vehicles/<id>/exterior.glb` across Pass 3 `Prepass` (opaque hull + `ExteriorInterior`), Pass 5 `MainOpaque` (`LessEqual`), Pass 7 `PostSsr1x` / translucent (`Glass_Ext` strictly after `ExteriorInterior`), CSM & Spot Shadows, Mirrors, and `EnvProbe`, with hub-normalized `Wheel0..5` animation, optional `Cab` suspension rock (`rock_x`/`rock_y`), `CabPaint` tinting, emissive `Light_Head`/`Tail`/`Brake`/`Reverse`, direct `Lamp_ReverseL/R` & `Lamp_BrakeL/R` wiring, and optional `Hood_dmg1/2` / `Bumper_dmg1/2` damage swaps.
  - Pair `vehicles/<id>/cabin.glb` (+ `cabin.ini`) into `Cabin3dBank` keyed by `(vehicle_id, fallback_prefix)` (no cache collision with retail `inherit`), reload `Vehicle3dBank`, `Cabin3dBank`, and `UiRenderer` VFS PNGs atomically on `Ctrl+F5`, and revert retail overrides to B3D in `Classic` while keeping added (`>= retail_count`) mod vehicles rendered.
- **Donor vehicle conversion tooling (`tools/adapt_vehicle_to_openkor.py`) & documentation (`docs/VEHICLE_3D_AUTHORING.md`)**:
  - Provide a pure-Python Blender adapter script automating coordinate/scale alignment, wheel/light/mirror/camera node mapping from ETS2, BeamNG (`.dae`), and Sketchfab (`.glb`/`.fbx`), PNG texture conversion/packing (avoiding unsupported JPEG in `.glb`), 6-wheel symmetry + budget validation, and `vehicle.ini` / `cabin.ini` generation.
- **Pure-Rust & 4-OS Portability**:
  - All engine code lives in the existing 18-crate workspace under `#![forbid(unsafe_code)]`, zero `serde`/`toml`, deterministic `BTreeMap`/`BTreeSet` iteration, `Vfs`-only I/O (case-insensitive on Linux/Android), and Vulkan 1.1 mobile shader limits (`<= 2` SSBOs/stage, `<= 128` compute invocations), running identically on Windows, Linux, macOS, and Android.

### Out of Scope (Deferred to Later Stages)
- Adding new semi-trailers or trailers (`SEMI-TRAILERS` / `TRAILERS` categories) or 8-wheel physical axle layouts (`wheel_count == 8`).
- Custom per-vehicle audio samples (`sounds/engine.wav`, `sounds/horn.wav`) — Stage 1 inherits the base vehicle's retail sound profile.
- Mandatory multi-stage dented damage geometry meshes or procedural mesh deformation.
- Multiplayer protocol extension for transmitting custom mod vehicle catalogs across mismatched clients (`kNetProtocolVersion` unchanged; vanilla MP stays bit-exact).
- Committing any third-party or copyrighted `.glb`/`.blend`/donor vehicle assets into git.

## Capabilities

### New Capabilities
- None (all requirements extend existing crate-level capabilities).

### Modified Capabilities
- `rust-formats-core`: Add pure-Rust `vehicle.ini` (`schema_version = 1`) manifest parsing and headless CPU `.glb` vehicle geometry/marker probing (`Wheel0..5`, `Hitch`, `Cam_Driver`, `MirrorL/R`, `Lamp_*`, `bbox`).
- `rust-world`: Add deterministic VFS discovery of `vehicles/<id>/`, `CarTypeCatalog::category_of` classification and mod appending/overriding, `CarModelRuntime` + `CarTypeRecord` physics/collision synthesis, `AiWorld` / CB Radio / `DmCatalog` dynamic registration (`buyable`, `ai_traffic`), and conditional `OKOR_VEH` `.pl1` CFBF remapping (`ANM` + `XAI` `Pveh`/`Sveh`/`Vhcl`) with safe fallback.
- `rust-render`: Add `Vehicle3dBank` for GPU-resident `exterior.glb` loading, hub-normalized `Wheel0..5` animation, `Cab` rock, `CabPaint` tinting, emissive/damage nodes, Pass 3 `Prepass` / Pass 5 `MainOpaque` / Pass 7 `Glass_Ext` ordering, shadow submission, `Cabin3dBank` `(vehicle_id, fallback_prefix)` caching, `UiRenderer` `VfsPng` upload/eviction, and leak-free hot reload.
- `rust-ui`: Extend `CbVehicleOrderSnapshot` (`total_models`, `total_colors`, `preview_vfs_path`) and `EconomyDialog` beyond the hardcoded 27 retail models / 4 colors with aspect-fitted `UiPackId::VfsPng` thumbnails.
- `rust-app`: Wire `Vehicle3dBank` across Prepass/SSR, Main Opaque, Translucent (`Glass_Ext` after `ExteriorInterior`), CSM/spot shadows, mirrors, `EnvProbe`, `Lamp_*` dynamic lighting, `cabin.glb` pairing, `Ctrl+F5` hot reload, `Classic` policy, and `tools/adapt_vehicle_to_openkor.py` + `docs/VEHICLE_3D_AUTHORING.md`.

## Impact

- **Crates modified**: `openkor-formats`, `openkor-ai`, `openkor-world`, `openkor-render`, `openkor-ui`, `openkor-app`.
- **No new workspace dependencies**: Zero `serde`/`toml`, zero `unsafe`, acyclic crate DAG preserved (`openkor-world` and `openkor-ai` stay strictly headless).
- **Tooling & docs**: `tools/adapt_vehicle_to_openkor.py`, `docs/VEHICLE_3D_AUTHORING.md`, `docs/DEVIATIONS.md` (`DEV-048`).
- **Vanilla compatibility**: Zero behavioral, RNG, save-file, replay, or Oracle v2 changes when no `vehicles/<id>/` mod packages are mounted.
