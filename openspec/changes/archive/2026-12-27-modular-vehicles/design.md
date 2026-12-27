# Design

## Context

See `proposal.md` for motivation and scope. OpenKOR already has a pure-Rust, zero-`serde`, `#![forbid(unsafe_code)]` glTF 2.0 `.glb` parser (`openkor-formats::gltf`), dynamic `CarTypeCatalog` storage beyond 80 entries (`openkor-world`), and a modular 3D cabin renderer (`Cabin3dBank` in `openkor-render` supporting `space = vehicle`, `Cam_*`, and `ExteriorInterior` `LOD1`). However, exterior vehicles are coupled to retail `COMMON/TRUCKS.B3D`, `CarModelRuntime` wheel hubs and paint clusters are populated solely from `TRUCKS.B3D`, several gameplay checks classify vehicle types by `type_groups` ranges, CB Radio ordering hardcodes 27 retail models / 4 colors and checks dealer assortments, and `.pl1` saves store raw `car_type` / `VehicleDescr` indices without mod-ID remapping.

All architectural invariants from `AGENTS.md` apply: strict acyclic 18-crate DAG (headless domain crates `openkor-formats`, `openkor-ai`, `openkor-world` free of GPU/audio/UI/Android crates), `#![forbid(unsafe_code)]`, zero `serde`/`toml`, deterministic `BTreeMap`/`BTreeSet` iteration, case-insensitive `Vfs` I/O, Vulkan 1.1 mobile limits (`<= 2` SSBOs/stage, `<= 128` compute invocations), read-only `SceneGraph` traversal, and 4-OS portability (Windows, Linux, macOS, Android).

## Goals / Non-Goals

**Goals:**
- Allow zero-conflict addition of new drivable `tractor`, `lorry`, and `car` packages (4- or 6-wheel rigs) under `vehicles/<id>/` (plus opt-in overrides when `<id>` matches a retail vehicle) with zero edits to retail files or `TRUCK.INI`.
- Synthesize valid `CarTypeRecord` physics, collision hulls, and `CarModelRuntime` wheel frames / paint clusters from `inherit = <RetailName>` + `exterior.glb` (`Wheel0..5`, `bbox`, `Hitch`, `Cam_Driver`, `MirrorL/R`, `Lamp_*`) purely on CPU inside headless domain crates.
- Render modular `.glb` exteriors seamlessly across the unified Clustered Forward+ `FramePipeline` (Pass 3 `Prepass`, Pass 5 `MainOpaque`, Pass 7 `PostSsr1x` / translucent `Glass_Ext` over `ExteriorInterior`, CSM & Spot Shadows, Mirrors, `EnvProbe`, `Cab` suspension rock, `CabPaint`, `Lamp_*` lights) with leak-free `Ctrl+F5` hot reload.
- Preserve 100% byte-identical vanilla `.pl1` saves and `world_rng` trajectories when no mod vehicles are present, while giving modded saves stable string-ID remapping across `ANM` and `XAI` (`Pveh`, `Sveh`, `PresentSubchunk::Vhcl`) and safe fallback when mods are removed.
- Provide a repeatable donor conversion tool (`tools/adapt_vehicle_to_openkor.py`) for ETS2, BeamNG (`.dae`), and Sketchfab (`.glb`/`.fbx`) assets plus `docs/VEHICLE_3D_AUTHORING.md`.

**Non-Goals:**
- New semi-trailers/trailers (`SEMI-TRAILERS` / `TRAILERS`), 8-wheel physical axle kinematics, custom per-vehicle audio files (Stage 2), procedural mesh denting, or network protocol changes (`kNetProtocolVersion`).

## Decisions

### 1. Crate DAG Layering & Headless Geometry Probe (`openkor-formats` → `openkor-world`)
- **Decision**: Place `VehicleModManifest` (`vehicle.ini` parser via `IniDocument`) and `probe_glb_vehicle_geometry(&GltfScene)` inside `crates/openkor-formats/src/vehicle_mod.rs` (reusing `openkor_formats::gltf::parse_glb_vfs`). Validate `id` as ASCII `[a-z0-9_-]` (`<= 29` bytes, fitting retail 30-byte C-string `type_name`), `paint_presets` length `1..=6` (matching `CarModelRuntime::has_cluster_984: [bool; 6]`), and `wheel_count ∈ {4, 6}` (rejecting unsupported 8-wheel rigs and checking `PhysBody_Construct` 6-wheel symmetry: `h[0,2,4].x <= 0`, `h[1,3,5].x >= 0`, `h[0,1].y >= 0`, `h[2,3,4,5].y <= 0`, `|h[2k].y - h[2k+1].y| <= 0.2 * |h[2k].y|`).
- **Extracted geometry**: sorted `Wheel0..5` world rest hubs & radii, non-wheel/non-marker hull `bbox_min`/`bbox_max`, `Hitch`, `Cam_Driver`, optional `MirrorL`/`MirrorR`, and `Lamp_HeadL/R`, `Lamp_TailL/R`, `Lamp_BrakeL/R`, `Lamp_ReverseL/R`.
- **Rationale**: Preserves Hard Invariant #2 (headless domain layering) and validates 6-wheel geometry up front so `cab/lifecycle.rs:307` (`host.on_fatal`) can never trigger at runtime.

### 2. Appending Mod Vehicles Without Mutating `type_groups[1..=7]`
- **Decision**: Append newly added mod vehicles at `catalog.types` indices `>= retail_count` in deterministic lowercase `<id>` (`BTreeMap`) order, enforcing `active_count < 1000` (hard ceiling of retail `type_and_variant = car_type + sub_model * 1000`).
  - Keep `type_groups[1..=7]` **100% untouched** (`type_groups[7] == retail_count`); update ONLY `type_groups[0]` = total `active_count`. (Never mutate `type_groups[7]`, which would cause `car_type_class` in `vehicle/types.rs:222` to classify appended vehicles as helicopters!)
  - Introduce `CarTypeCatalog::category_of(&self, car_type: i32) -> Option<i32>`: for `0 <= car_type < self.type_groups[7]` evaluate exact retail `type_groups[1..=7]` boundaries (preserving 100% parity with retail and synthetic unit tests where `rec.category == 0`); for `car_type >= self.type_groups[7]` return `self.records[car_type as usize].category`.
  - Migrate all runtime vehicle-class checks to `category_of`: `vehicle/types.rs:222` (`car_type_class`), `cab/lifecycle.rs:261`, `cab/drivetrain.rs:1725-1726` (pass explicit `is_semitrailer: bool` into `openkor-physics::ground_placement`), `scenario_runner/mod.rs:62` (`DmCatalog::build`), `native_host/env.rs:1319`, `vehicle/setup.rs:241/296/665`, `ui_hooks.rs:1530`, `hud_bridge.rs:312`, and `passes.rs:2400`. Leave `fleet/sweeps.rs:1809` untouched (scenery `car_type_number` lookup).

### 3. Physics, Collision Hull, and `CarModelRuntime` Synthesis (`openkor-world`)
- **Decision**: Every mod vehicle declares `inherit = <RetailName>` (resolved against retail `0..retail_count`; unknown names fail closed and skip the pack with `log::warn!`).
  - **Physics & economy mapping**: Clone the inherited `CarTypeRecord`, set `type_name = id`, `tech_name = display_name`, `cab_cl_name = id`, `category`, and apply explicit overrides:
    - `[ECONOMY] price` → `base_cost`; `payload_kg` → `capacity` (with explicit CB Radio display mapping documented in `ui_hooks.rs`).
    - `[PHYSICS] power_hp` → stored on `VehicleDescr::value_param` and scaled proportionally into `max_torque` (`inherit.max_torque * (power_hp / inherit_hp)`); `mass_kg` → `mass_96`; `top_speed_kmh` → `top_speed_124` + proportional `final_drive` scaling; `gear_count` → when increased above `inherit.gear_count`, interpolate monotonically decreasing `gear_ratio[1..=gear_count]` (never leaving `0.0` ratios).
  - **Added vehicles (`>= retail_count`)**:
    - Populate `wheel_mounts_424[0..n]`, `wheel_count_2144 = n`, `total_wheel_count_2148 = n`, `wheel_radius`, and `wheel_drive/steer/brake_flags` from `.glb` probe; when a 6-wheel mod inherits a 4-wheel donor, copy `susp_min_716[2..4]`, `susp_travel_748[2..4]`, `wheel_stiffness_780[2..4]`, and `wheel_damping_812[2..4]` into `[4..6]`.
    - When `bbox_min`/`bbox_max` comes from `.glb`, explicitly synthesize the 8 AABB hull corners into `pts_a[0..8]` (`num_pts_a = 8`), 4 lower corners into `pts_4[0..4]` (`num_pts_4 = 4`), and 6 outward AABB planes into `planes[0..6]` (`num_planes = 6`), then call `compute_object_bbox_inertia` + `finalize_object_planes_and_shadow`.
    - Map `Hitch` → `tractor_pt`/`hitch_z`, `Cam_Driver` → `cg_offset_396`, `MirrorL`/`MirrorR` → `points[0]`/`points[2]`, and `Lamp_HeadL/R`, `Lamp_BrakeL/R`, `Lamp_TailL/R` → `cam_lamp_vecs_1856[5..=10]`.
    - **Explicit `CarModelRuntime` synthesis** (run immediately **after** `load_car_models_from_scene()`): allocate `car_models[car_type]` with `body_frame_704 = Mat3x4::IDENTITY`, `body_frame_inv_752 = Mat3x4::IDENTITY`, `init_mat = Mat3x4::IDENTITY`, `has_init_pos_860 = 1`, `wheel_frames_272[i] = Mat3x4::translation(probed_wheel_hub[i])`, `has_cluster_984[0..paint_presets.len()] = true`, `body_node_radius = rec.outer_radius.max(1.0)`, and `NativeHostEnv::car_body_node(car_type)` bound to the inherited retail template root (so headless physics/room lifecycle works identically while `LiveWorldRenderer` renders `Vehicle3dBank`).
  - **Retail overrides (`< retail_count`)**:
    - Keep `CarTypeRecord` wheel mounts and `CarModelRuntime::body_frame_704` / `wheel_frames_272` **unchanged** so toggling `GraphicsPreset::Classic` at runtime restores the vanilla `TRUCKS.B3D` truck with exact wheel positions and pivot! Store `glb_wheel_hubs` and `Lamp_*` overrides on `ModVehicleEntry` for `Vehicle3dBank` to apply cleanly in Modern mode.
  - **Cache ordering**: Build `CatalogAiCache::from_catalog` strictly **after** mod vehicle discovery and synthesis completes.

### 4. `Vehicle3dBank`, Prepass/SSR Pass Ordering, `Cab` Rock & `Cabin3dBank` Pairing (`openkor-render`, `openkor-app`)
- **Decision**: Extract shared glTF PBR swizzling, texture upload, and `COLOR_0 * baseColorFactor` baking helpers from `cabin_3d.rs` into `crates/openkor-render/src/gltf_upload.rs`, and implement `crates/openkor-render/src/vehicle_3d.rs` (`Vehicle3dBank`).
  - **Wheel hub normalization & retail override delta**: On `exterior.glb` upload, center each `Wheel{0..5}` mesh around `(0, 0, 0)` (recording `glb_rest_hub[i]`). At render time:
    - For added vehicles (`cm.wheel_frames_272[i].pos == glb_rest_hub[i]`): use `truck_world_col * wheel_mats[i]` directly (zero double-translation, zero wobble).
    - For retail overrides: extract rotation + suspension delta `(wheel_mats[i].pos - retail_rest_hub[i])` and apply onto `glb_rest_hub[i]` so the `.glb` wheels align visually with `.glb` wheel arches while keeping `Classic` retail physics untouched.
  - **Suspension rock (`rock_x`, `rock_y`)**: Support optional `Cab` / `CabBody` node role inside `exterior.glb` receiving chassis suspension rock (`rock_x` / `rock_y`), keeping `Wheel0..5` grounded identically to retail `*BoothSpace`.
  - **Exact FramePipeline pass integration**:
    1. *CSM & Spot Shadows*: `Vehicle3dBank::render_shadows` calls `draw_shadow_3d_static` on opaque/cutout hull + wheels (skipping `Glass_Ext` and `ExteriorInterior`).
    2. *Pass 3 `Prepass` (when `prepass_active`)*: Call `Vehicle3dBank::render_opaque(..., include_exterior_interior)` AND opaque-only `Cabin3dBank::render_exterior_lod_interior_opaque` so depth/normals behind `Glass_Ext` are populated before Pass 6 SSR/GTAO!
    3. *Pass 5 `MainOpaque`*: Same opaque calls with `z_func = CompareFunc::LessEqual, z_write_enable = true` (matching `submit.rs:1971`, where `RenderEngine` disables `z_write_enable` automatically when `prepass_ready_this_frame`).
    4. *Pass 7 `PostSsr1x` (when `ssr_active`, or after opaque when `!ssr_active`)*: Call `Vehicle3dBank::render_translucent` (`Glass_Ext` / `BLEND`, `z_enable = true, z_write_enable = false`) strictly AFTER `ExteriorInterior` (avoiding double-draw when `exterior.glb` already owns `ExteriorInterior`). Also submit `render_opaque` + `render_translucent` inside `render_mirror_subview` (flipping cull on `mirror_parity ^ det_negative`) and `render_env_probe_passes`.
  - **Preserved world effects & lamps**: Bypassing B3D exterior draw for a mod vehicle preserves road headlight cones, lamp glares, exhaust/smoke particles, and the `ShadowQuality::Off` fallback ground shadow. Pass `Lamp_ReverseL/R` and `Lamp_BrakeL/R` directly into `VehicleRenderItem` from `ModVehicleEntry` (bypassing inherited B3D `car_parts_cache`).
  - **Paired `Cabin3dBank` caching**: Upgrade `Cabin3dBank` active/missing cache keys from `prefix_key` to `(vehicle_id, fallback_prefix)` and store the resolved base directory (`vehicles/<id>/` vs `cabins/<Prefix>/`) so switching between a mod vehicle (`inherit = Zil`) and vanilla `Zil` never collides and hot-reloads cleanly.
  - **Classic preset policy**: Retail overrides (`< retail_count`) revert to vanilla B3D in `Classic`; added vehicles (`>= retail_count`) continue rendering via `Vehicle3dBank` in `Classic` shading mode (no PBR/SSR) because no retail B3D exists.

### 5. Economy, CB Radio (`> 27` models, dynamic colors, VFS PNG), `F11`, and `ai_traffic` (`openkor-ai`, `openkor-world`, `openkor-ui`)
- **Decision**: Add `is_mod_buyable: bool` (retail `false`) and `allow_ai_traffic: bool` (retail `true`) on `AiWorld`'s `VehicleDescr`.
  - `build_vehicle_queues`, `markets_fill_assortments`, `create_player`, and `create_player_random` filter strictly by `allow_ai_traffic`, ensuring `ai_traffic = false` never consumes `world_rng` or changes vanilla AI/Oracle behavior.
  - `prepare_vehicle_order` (`queries.rs:1827`) accepts `asst.contains(&veh_idx) || v.is_mod_buyable`, making `buyable = true` mods orderable at any dealer in both new games and loaded saves.
  - Centralize mod `VehicleDescr` registration in one idempotent helper called after **every** `AiWorld::initialize` (`boot_assets` and `ensure_ai_roads_subdir` on MP↔SP switch), cloning `trailer_indices` from `inherit` for `VehicleClass::Tractor`.
  - **UI & Thumbnails**: Keep `UiImageRef` as a `struct`, add `UiPackId::VfsPng` + `UiImageRef::vfs_png(path)` (preserving VFS forward slashes), give `UiRenderer` access to `Arc<dyn Vfs>` with lazy PNG texture caching + `evict_vfs_pngs(engine)` on `Ctrl+F5`, add `total_models: usize`, `total_colors: usize`, and `preview_vfs_path: Option<String>` to `CbVehicleOrderSnapshot`, and render `preview.png` aspect-fitted inside the CB Radio preview card bounds (`dl.image`, not `image_native`), falling back cleanly to `mask_name`.

### 6. Conditional CFBF `OKOR_VEH` Save Stream (`openkor-world`)
- **Decision**: Define `SAVE_STREAM_OKOR_VEH = "OKOR_VEH"` inside each `.pl1` save slot directory alongside `XAI`/`ENV`/`STAT`/`ANM`/`CONT`, written in `crates/openkor-world/src/native_host/world_host.rs` (`save_slot`) and read in `crates/openkor-world/src/native_host/load_session.rs` (`load_slot`) via `crates/openkor-world/src/pl1_save.rs`.
  - **Write**: Scan saved `ANM` `VehicleResDesc300.type_and_variant` and `XAI` `TotlStream` (`Pveh`, `Sveh`, `PresentSubchunk::Vhcl` — both `vehicle_a` and `vehicle_b`). If **zero** entries reference `car_type >= retail_count` or `vehicle_descr_idx >= retail_descr_count`, **omit `OKOR_VEH` completely** (100% byte-identical vanilla `.pl1`). Otherwise write two deterministic sections: `[CAR_TYPES]` (`saved_car_type = vehicle_id | inherit_retail_name`) and `[VEHICLE_DESCRS]` (`saved_descr_idx = vehicle_id | paint_slot | inherit_retail_name`).
  - **Load**: If `OKOR_VEH` exists, build deterministic `BTreeMap` remap tables against the currently mounted catalog & `AiWorld`:
    - Remap `ANM` `type_and_variant` (`car_type` → current index, clamping/resetting `sub_variant = 0` when falling back to `inherit`).
    - Decode `TotlStream`, remap `vehicle_a` and `vehicle_b` across `PlydSubchunk::Pveh`, `PlydSubchunk::Sveh`, and `PresentSubchunk::Vhcl`, re-encode `xai_bytes`, and pass to `AiStartGameStepper`.
    - Push a non-fatal status warning whenever a removed mod falls back to its `inherit` retail vehicle.

### 7. Donor Conversion Script (`tools/adapt_vehicle_to_openkor.py`)
- **Decision**: Ship a pure-Python Blender CLI script supporting `--preset ets2|beamng|sketchfab` that imports `.glb`/`.fbx`/`.dae`/`.blend`, applies Z-up metric scaling, maps common donor wheel/light/mirror/camera nodes, automatically converts any embedded JPEG/WebP textures into PNG (required by `openkor-formats::png`), validates 4/6-wheel symmetry and glTF caps (`<= 250k` verts, `<= 64 MiB`), warns on negative scale / double-sided issues, grounds excessive glossy roughness (`>= 0.42` paint, `>= 0.78` trim), exports `exterior.glb` (+ optional `cabin.glb`), and writes a validated `vehicle.ini`.

## Risks / Trade-offs

- **Risk**: `openkor-world` unit tests construct synthetic `CarTypeCatalog` instances with `type_groups` set manually while leaving `rec.category = 0`.
  → **Mitigation**: `CarTypeCatalog::category_of(ct)` uses `type_groups[1..=7]` for `0 <= ct < type_groups[7]` and `rec.category` only for `ct >= type_groups[7]`, guaranteeing zero regressions on all existing tests.
- **Risk**: Heavy donor `.glb` models in AI traffic could multiply GPU memory on Android.
  → **Mitigation**: Default `ai_traffic = false`, enforce `openkor-formats::gltf` hard caps (`64 MiB`, `250k` verts), lazily load `Vehicle3dBank` entries on first visible draw, and release all GPU slabs on `unload_all` / `suspend_surface`.
- **Risk**: `Vfs::list_dir("vehicles")` on Android APK assets returns `mtime_nanos == 0`.
  → **Mitigation**: Preserve the `mtime_nanos == 0` no-op guard in hot-reload polling and rely on `OverlayVfs::list_dir`'s existing deterministic `BTreeMap` layer union.
