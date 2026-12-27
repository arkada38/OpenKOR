# rust-world Specification

## Purpose

Pure-Rust headless world domain crate (`crates/openkor-world`) providing typed world handles, the 300-slot object ID pool, moving-item rigid-body/frame kinematics, the complete weather simulation engine (settings, zone mixing, daylight/sky/fog/switches, clock/demo cycle, water wave math, `.pl1` time conversion, and windscreen/sheet/flare kinematics), pure world geometry/angle/quadratic/2D sound panning, the timed history ring filter (`HistoryFilter`), and ground/object surface-height & decal mesh builders with a minimal C-ABI bridge in `crates/legacy-ffi`.

## Requirements

### Requirement: Pure-Rust Headless World Crate Layering and Safety
The `crates/openkor-world` crate SHALL declare `#![forbid(unsafe_code)]`, inherit workspace lints (`print_stdout`/`print_stderr` denied), depend strictly on headless domain crates (`openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-physics`), keep internal strings UTF-8 with CP1251 only via `openkor-formats`, forbid randomized hash iteration, legacy identifiers, and library `std::fs` I/O, and build on Windows, Linux, macOS, and Android.

#### Scenario: Workspace audit and lint gates pass with openkor-world
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `python tools/rust_audit.py` run
- **THEN** `openkor-world` builds cleanly with zero warnings, enforces `#![forbid(unsafe_code)]`, depends only on allowed headless domain crates (`openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-physics`), and reports zero audit violations

### Requirement: Deterministic Object ID Pool Parity
`crates/openkor-world` SHALL provide a typed `ObjectId` handle and 300-slot `ObjectIdPool` (`[100..400)`) matching `Id_New`, `Id_Free6f6380`, and `Ids_Reset`: allocation increments `next_id`, claims the lowest free slot `i + 100` (setting `next_id = i + 100`), or returns the incremented `next_id` when full; freeing ignores IDs outside `[100..400)`; reset clears all 300 slots and restores `next_id = 100`.

#### Scenario: Allocation, reuse, exhaustion, out-of-range free, and reset match retail
- **WHEN** `ObjectIdPool` allocates 300 IDs, frees slot `105` and out-of-range IDs (`99`, `400`, `-1`), allocates again, exhausts all 300 slots to allocate a 301st ID, and resets
- **THEN** IDs allocate `100..399` in order, freeing out-of-range IDs is a safe no-op, freeing `105` reuses `105` and sets `next_id = 105`, exhaustion increments `next_id` past `399` (`>= 400`), and reset restores `next_id = 100` with all 300 slots free

### Requirement: Moving-Item Rigid-Body and Frame Kinematics Parity
`crates/openkor-world` SHALL implement pure moving-item kinematics with 1:1 original v8.0 baseline parity (`object_ids.cpp`): `hold_on_rail`, `body_surface_response`, `bodies_impulse` (reading both `v416`/`v428` and `v3300`/`v3312`, reporting pre-impulse 2D checkpoint failures and post-impulse out-of-box dumps), `compute_spin` (preserving `prev_spin` on `> 10000` z-only overflow), `compute_frame`, and `check_frame_validity` (`NaN` treated as unit by `Ck_Unit`, `vec3_out_of_box` returning `false` on `NaN`).

#### Scenario: Rail constraint, surface bounce, two-body impulse, spin, and frame checks match original v8.0 baseline
- **WHEN** `hold_on_rail`, `body_surface_response`, `bodies_impulse`, `compute_spin` (including `[0, 0, 20000]` with non-zero `prev_spin`), `compute_frame`, and `check_frame_validity` run across normal, sticking vs sliding, high-speed clamped, energy-clamped, out-of-box, and `NaN` inputs
- **THEN** resulting frames, velocities, spins, pre-check/out-of-box statuses, and validity verdicts match `src/truck/object_ids.cpp` bit-for-bit

### Requirement: VFS-Backed Weather INI Settings and Zone Blending Parity
`crates/openkor-world` SHALL load `WEATHER1..8` presets from any `openkor_vfs::Vfs` (`Result<WeatherSettings, VfsError>`) or raw INI bytes via `openkor_formats::ini::IniDocument` with retail defaults, C `atoi`/`atof` prefix parsing tolerating inline `;` comments, `'N'` double sentinels, and case-sensitive `"on"` flags, and evaluate `color_parse`, `color_lerp`, `blend4`, `gradient3`, `sky_color`, `mix_sky_color`, `mix_scalar`, and `set_zone_mix`.

#### Scenario: Retail WEATHER.INI with inline comments and missing keys loads and blends identically
- **WHEN** `WeatherSettings` parses retail `WEATHER.INI` (including `;` comments, `".\\weather.ini"` case-insensitive VFS lookup, missing keys with defaults `frpl=1.0`, `fogn=[20,50,500,800]`, `fogf=[100,250,800,1300]`, `flags=7`, `'N'` sentinels, and `"ON"` vs `"on"` flags) and `WeatherMix` evaluates all `u`/`v` regimes (`< 0.01`, `[0.01, 0.99)`, `>= 0.99`), `mode = 0`/`1`, and `a > 0.5` folding
- **THEN** parsed colors, fog/far-plane distances, flags, blended RGB colors, and scalar values match `weather.cpp`

### Requirement: Weather Wave, Daylight, Sky, Frame Clock, and Save-Time Parity
`crates/openkor-world` SHALL implement `WeatherState` with 1:1 original v8.0 baseline parity: `wave_value`, `set_schedule`, `apply_sky` (zone flags, `0.05_f32` transition, lightning flash, lights, sun dir, `Fog_Set`, 16 switches with `67e848` offsets), `compute_daylight`, two-phase `prepare_frame`/`advance_frame` plus `step_frame` (7-phase demo cycle, finite-guarded wrap, `0.0f` lamp ramp, night sounds), and `openkor_formats::wire::truck::Pl1TimeStream` + net-955 conversion.

#### Scenario: Wave, sky mix, two-phase frame clock, demo cycle, switches, and Pl1TimeStream match original v8.0 baseline
- **WHEN** `WeatherState` runs `wave_value`, `prepare_frame` -> `apply_sky` (`zone[v > 0.95 ? 3 : 2]` flags, `day_phase < f64::from(0.05_f32)` transition, lightning flash, lights, sun dir, `Fog_Set` grey word, 16 hour-switches) -> `compute_daylight` -> `advance_frame` ( = 0.0f` lamp ramp parity) across day/night/storm/paused/demo/non-finite inputs and converts `Pl1TimeStream` / net-955 tuples
- **THEN** wave values, zone transitions, sky/light/fog outputs, 16 switch states, wrapped clock/sun/moon angles (without hanging on `±Inf`), lamp/wind/cricket levels, and `.pl1` `Time` round-trips match `weather.cpp`

### Requirement: Water Surface and Auxiliary Weather Kinematics Parity
`crates/openkor-world` SHALL implement pure water wave math (`water_height`, `water_height_normal`, and wind smoothing initialized at `1.0` with `0.998` decay), windscreen wiper/drop/splash kinematics (wiper update before early returns, finite-guarded sweep endpoints), flake drift/trail steps (accepting caller `rand_mod8`), sprite-sheet UV framing (guarding non-positive counts), sun-flare wrap/strength math (finite-guarded), and `layer_follow_offset`.

#### Scenario: Water height/normal and windscreen/sheet/flare kinematics match weather.cpp safely
- **WHEN** `water_height`, `water_height_normal`, wind smoothing from `1.0`, windscreen sweep/drop accumulation, flake drift, sheet-anim UV generation (including `<= 0` count guards), sun-flare wrap/strength (including `±Inf`), and layer-follow offset run
- **THEN** finite inputs match `weather.cpp` bit-for-bit and invalid/non-finite inputs fail safely without divide-by-zero or infinite loops

### Requirement: Minimal Opaque and POD World FFI Bridge and C++ Cutover
`crates/legacy-ffi` SHALL retain active `object_ids` physics exports and pure stateless weather geometry helpers (`world.rs`, `include/openkor_ffi.h`) with `#[repr(C)]` PODs (no `bool`, no `rand`/`srand`), paired Rust/C++ layout checks, and zero zero-caller exports while delegating live `ObjectIdPool` and weather runtime state through the opaque `Ht2TruckWorld` handle with 100% Oracle v2 parity.

#### Scenario: C++ cutover passes differential CTest, 4x 64-bit builds, and 3-platform Oracle v2
- **WHEN** `test_world` and all existing `ctest` targets run across `ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, and WSL2 `linux-arm64`, followed by `tools/run_scenarios.py` (`3/3` replays, `full_gauntlet (x2)`, and `arm64 -> x64` `.pl1` round-trip)
- **THEN** all unit, FFI layout, differential, and Oracle v2 regression checks pass with zero diffs, zero zero-caller FFI exports, and no `crash.txt` or `hang.txt`

### Requirement: World Geometry, Angle Wrap, Quadratic, and Sound-Panning Parity
`crates/openkor-world` SHALL implement pure world math (`world_math.rs`) with 1:1 original v8.0 baseline/ parity: `vec3_reject_from`, `vec3_plane_hit_t`, `line_project` (`!(len >= 0.001)` fallback), `obj_transform_query_vecs`, `matrix_from_pos_angles`, `angle_f2pi` (per-turn `f32` loop, `None` outside `[-1000, 1000]` or `NaN`), `solve_quadratic` (f32 discr, `a == 0` unguarded, `NaN` -> 2 roots), `sound_pan_shares`, and `sound_play_2d_gains` (`Sound2DError`).

#### Scenario: World geometry, angle wrap, quadratic roots, and 2D sound panning match retail
- **WHEN** `vec3_reject_from`, `vec3_plane_hit_t`, `line_project` (short, `NaN`, and normal segments), `obj_transform_query_vecs`, `matrix_from_pos_angles`, `angle_f2pi` (in-range, `-0.0`, multi-turn, `±1001`, `NaN`), `solve_quadratic` (0/1/2 roots, `a == 0`, `discr = NaN`), `sound_pan_shares` (including `(0, 0, z)`), and `sound_play_2d_gains` (in-range, clamped, out-of-norm, `NaN` `dv`) execute
- **THEN** outputs, `None`/`Sound2DError` fatal sentinels, and IEEE-754 rounding match `src/truck/world.cpp` bit-for-bit

### Requirement: Timed History Ring Filter and Window Functions Parity
`crates/openkor-world` SHALL provide `FilterWindow` (`Box`, `Ramp`, `Parabola`, `Root`, `Cosine` with exact `0x4009_21fb_5444_2eea` pi) over `(-1.0, 0.001]` and an opaque `HistoryFilter` (`history.rs`) replacing C++ `HistoryBuf`: `new` rejects non-positive/non-finite/`> 1000.0` lengths and supports `count == 0`, `fill` writes all slots, `record` updates matching/expired/oldest slots or reports overflow diagnostics, and `filter_value` computes the weighted mean.

#### Scenario: Window evaluation, sample recording, overflow diagnostics, and weighted filtering match retail
- **WHEN** `FilterWindow` evaluates inside/outside `(-1.0, 0.001]` (including `Cosine` with `0x4009_21fb_5444_2eea`) and `HistoryFilter` runs `new` (valid, `0 < length < 0.03` giving `count == 0`, negative/`0`/`NaN`/`+inf`), `fill`, `record` (same timestamp, expired, oldest, and overflow), and `filter_value` (single and dual window, `NaN` skip)
- **THEN** weights, slot selection, overflow diagnostic entries, and filtered values match `src/truck/world.cpp`

### Requirement: Ground Surface Heights and Decal Mesh Builder Parity
`crates/openkor-world` SHALL implement surface-height and decal builders (`decals.rs`) with 1:1 `force_feedback.cpp` parity: `point_in_triangle_xy`, `plane_height`, `plane_height_after`, `plane_height_x` ( `y`-independent formula), `tris_height`, `records_height` (empty-slice safe -> `NO_HEIGHT`), distinct `build_ground_decal` (`f32`-truncated terrain) and `build_object_decal` (`f64` terrain, up to 40 tris, post-offset `-9999.9f` plane check, OOB-safe `e + 2 < rows` gap fill).

#### Scenario: Plane/triangle/record heights and ground/object decal grids match force_feedback.cpp safely
- **WHEN** `point_in_triangle_xy`, `plane_height_after`, `plane_height_x`, `tris_height`, `records_height` (empty, normal, `NaN` dist), `build_ground_decal` (`rows` `0`/`1`/`16`, records vs `f64` terrain callback, sharp-angle inset), and `build_object_decal` (mean-height gate, mesh tris, terrain, vertical `Plane_HeightX`, and start/middle/end gaps including `e == rows - 2`) run
- **THEN** heights, `f64::from(-9999.9_f32)` vertical sentinels, `6 * rows` vertices, and gap heights match `src/truck/force_feedback.cpp` without OOB panics

### Requirement: Stage 4b-1b World, History, and Decal FFI Bridge and C++ Cutover
`crates/legacy-ffi` SHALL retain minimal non-unwinding `extern "C"` exports for active `world_math` and `decals` callers (single optional `double`-returning `Ht2TerrainHeightCb`, `ptr::write` capacity-checked outputs, zero zero-caller exports, paired layout checks) while delegating `HistoryFilter` ownership through `Ht2TruckWorld` and preserving 100% Oracle v2 parity.

#### Scenario: C++ cutover of world.cpp and force_feedback.cpp passes all builds, CTest, and Oracle v2
- **WHEN** `test_world` and all `ctest` suites run on `ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, and WSL2 `linux-arm64`, followed by sequential 3-platform Oracle v2 (`3/3` replays, `full_gauntlet (x2)`, `arm64 -> x64` `.pl1` round-trip)
- **THEN** all unit, FFI, differential, and Oracle v2 checks pass with zero diffs, zero zero-caller FFI exports, zero `rust_audit` violations, and no `crash.txt` or `hang.txt`

### Requirement: VFS-Backed TRUCK.INI Startup Configuration Parity
`crates/openkor-world` SHALL load startup options from any `openkor_vfs::Vfs` or raw bytes via `openkor_formats::ini::IniDocument` with 1:1 `startup.cpp` parity: `[ENV]` strict `"on"` flags and `"N"`-prefix 95-byte base-0 `joydeadzone`; `[CAR]` required `tch_file`, `".\\<tch_file>"` path, flags, fixed constants, and four 5-int mask arrays (`Stream_ReadWord`/`#` `continue`/base-0); and `[INSTALL]` `mode` (omitted -> `Minimal`).

#### Scenario: Retail TRUCK.INI, defaults, invalid int tokens, and missing tch_file match startup.cpp
- **WHEN** `StartupConfig` parses retail `TRUCK.INI`, an INI with missing optional keys (`kmph=on`, `helicopters=on`, `joydeadzone=-1`, mask defaults `0/10/380/430`, fixed `1.4f`/`0.5f`/`1`/`1.5f`), `[ENV]` `joydeadzone` edge cases (`"None"` -> default, `"n"`/`"12abc"` -> permissive base-0, 95-byte cap), `[CAR]` mask edge cases (`#` mid-line `continue`, `"off"`, empty, octal `"08"` rejection), missing `[CAR] tch_file`, and `[INSTALL] mode` variants (omitted/missing-file -> `Minimal (0)`, `"minimal"` -> `0`, `"medium"` -> `1`, `"maximum"`/`""`/other -> `2`)
- **THEN** parsed flags (`prn_joy`, `prn_slave`, `prn_dynamics`, `prn_time_statistics`, `f5f6f7`, `bolvan_show`, `trace_road`, `trace_veh`, `kmph`, `ASSS`, `ASTS`, `ASBS`, `helicopters`, `turnHead`, `show_guilty`), deadzone, formatted `tch_path`, mask arrays, install mode, and typed errors match `src/truck/startup.cpp`

### Requirement: Pure Startup Utilities, Wire Payloads, and Sound-Slot Resolution Parity
`crates/openkor-world` SHALL implement pure startup helpers with 1:1 `startup.cpp`/`world.cpp` parity: CP1251-safe `st_path_join`, 360-entry sine table + finite-guarded `table360_at`, `vec3_div_scalar`, `startup_window_rect`, `scene_texture_advance`, CP1251-safe `net_create_by_id_payload`, `check_object_still`, `tree_box_slope_impulse`, `bus_on_fare_step`, and 45-slot `VEHICLE_SOUND_SLOTS` + fallback resolver.

#### Scenario: Startup math, wire builders, tree-box impulse, bus fare, and sound fallbacks match retail
- **WHEN** `st_path_join` (ASCII and CP1251), `build_sin_table_360` (`2.0 * 3.1415926 / 360.0`) + `table360_at` (`NaN`/`±Inf`/negative/in-range), `vec3_div_scalar`, `startup_window_rect`, `scene_texture_advance` (loop, clamped one-shot, expired, `frame_count <= 0`, `i32::MIN % -1` guard), `net_create_by_id_payload` (`SceneryCarRes156` class 2, `PlacedObjRes160` class 3 with `oid = low + 300000` and `room_name[5..7]` code), `check_object_still` (normal/`NaN`), `tree_box_slope_impulse`, `bus_on_fare_step` (`!(money < 1000.0)` with `msg_952 = [3, t_le[0], t_le[1]]`), and 45-slot sound fallback resolution (`22<-19`, `29<-17`, `30<-24`, `31<-28`, `32<-23`) run
- **THEN** outputs, encoded 156/160-byte wire payloads, `NaN` behavior, and fallback slot bindings match `src/truck/startup.cpp` bit-for-bit

### Requirement: Typed CarModelDesc Catalog and vehicle.tech Decoding Parity
`crates/openkor-world` SHALL provide a typed `CarModelDesc` (lossless 876-byte codec preserving raw `[0..72]` tail bytes and UTF-8 names via `openkor_formats::cp1251`) and dynamically sized `CarModelCatalog` supporting stock 35-slot `vehicle.tech` VFS/slice decoding matching `VehTech_Load`, arbitrary `> 35` runtime counts from `.tch` catalogs, two-phase `ObjTypes_Read` geometry helpers, and `find_by_name`, `type_number`, `type_from_number`, and `classify_trash_kind` queries.

#### Scenario: Retail vehicle.tech decodes losslessly and classification/geometry match game_shell.cpp and scenery.cpp
- **WHEN** `CarModelCatalog` decodes retail `vehicle.tech` (224 205 bytes, `car_type_count = 43`, offset `name_len + car_type_count * 4 + 193324`, `obj_record_size == 876`, 8 group counts, 35 records), rejects truncated/bad-size/overflow inputs, runs `find_by_name`, `type_number`, `type_from_number`, `classify_trash_kind`, and runs two-phase object geometry (`compute_object_bbox_inertia` with `group == 3` skip and `±10000.0f` sentinels; `finalize_object_planes_and_shadow` with `inner_radius`, `damp_param` clamp, and ASCII case-insensitive `circular_shadow`)
- **THEN** all 35 876-byte records round-trip bit-identically (including non-zero post-NUL bytes), UTF-8 names and 8 group counts match retail (`29` active models), and lookups/classifications/geometry match `VehTech_Load`, `ObjTypes_Read`, `CarType_Number`, `CarType_FromNumber`, `Tb_Kind`, and `Bridge_CarModelIndexByName`

### Requirement: Stage 4b-2a Startup and CarModelCatalog FFI Bridge and C++ Cutover
`crates/legacy-ffi` SHALL retain minimal non-unwinding `extern "C"` exports for active `catalog` and pure stateless Stage 4c/4d startup helpers (`#[repr(C)]` PODs, no `bool`/`rand`/`srand`, `ptr::write` aliasing-safe outputs, paired layout checks, zero zero-caller exports) while routing `StartupRuntime` configuration, 360-entry sine table, and sound resolution through `Ht2TruckWorld` with 100% Oracle v2 parity.

#### Scenario: Stage 4b-2a cutover passes differential CTest, 4x 64-bit builds, and 3-platform Oracle v2
- **WHEN** `test_world` and all `ctest` suites run across `ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, and WSL2 `linux-arm64`, followed by sequential 3-platform Oracle v2 (`3/3` replays, `full_gauntlet (x2)`, `arm64 -> x64` `.pl1` round-trip)
- **THEN** all unit, FFI layout, differential, and Oracle v2 checks pass with zero diffs, zero zero-caller FFI exports, zero `rust_audit` violations, and no `crash.txt` or `hang.txt`

### Requirement: Wave-3 Typed Entity Handles and SurfaceQueryHit Seam
`crates/openkor-world` SHALL define strongly typed deterministic handles `ModelId` (non-negative catalog index validated by `CarModelCatalog` bounds), `BodyId`, and `ItemId` (convertible from `ObjectId`), plus a canonical `SurfaceQueryHit` POD in `ids.rs`, reusable without exposing raw pointers or `usize` layout assumptions.

#### Scenario: Typed handles preserve ordering and bounds validation and SurfaceQueryHit holds geometry/material fields
- **WHEN** `ModelId`, `BodyId`, and `ItemId` are constructed across negative, stock (`0..35`), and extended (`>= 35`) values and stored in `BTreeSet`, and `SurfaceQueryHit` is constructed with hit geometry and surface material flags
- **THEN** `ModelId::from_catalog` accepts any non-negative `i32` (including `>= 35`) and rejects `< 0`, `ModelId::catalog_index` returns `Some(idx)` for non-negative indices and `None` for `< 0`, `ItemId::from(ObjectId)` preserves raw IDs, handle ordering is deterministic, and `SurfaceQueryHit` preserves exact contact geometry and surface metadata

### Requirement: Scenery Collision Slots, Shadow Quad, Hit/Debris, Damping, Key Presets, and Wire Save Parity
`crates/openkor-world` SHALL implement pure scenery domain logic (`scenery.rs`) with 1:1 `scenery.cpp`/ parity: 5-slot refcount transitions (`slot_construct_step`, `car_part_select_step`, `part_release_step`), `parked_car_shadow_quad`, `scenery_hit_impact` + `scenery_hit_debris`, `scenery_step_damping`, `scenery_key_preset_init` + `CONTROL_PRESET_KEY_BINDINGS`, and `scenery_car_res_key` + `encode_scenery_car_res156`.

#### Scenario: Scenery refcounts, 6-face shadows, hit/debris, damping, key presets, and 156-byte wire records match retail
- **WHEN** `slot_construct_step`, `car_part_select_step` (no-op/invalid/valid/mode-0 vs mode-1), `part_release_step` (normal/zero/underflow), `parked_car_shadow_quad` (all 6 orientation branches + out-of-range), `scenery_hit_impact` + `scenery_hit_debris` (weak/bottom/side/corner/finished), `scenery_step_damping`, `scenery_key_preset_init` + language selection, and `scenery_car_res_key` + `encode_scenery_car_res156` run
- **THEN** action flags, quad corners and marks, damage impulses and debris bursts, damped velocity/spin, preset flags/bindings, resource keys, and 156-byte wire payloads match `src/truck/scenery.cpp` bit-for-bit

### Requirement: Patch Segment Intersection, Wheel Contact Aggregation, and Car Damage Wobble Parity
`crates/openkor-world` SHALL implement world-coupled vehicle geometry helpers (`scenery.rs`) reusing `world_math` and `startup`: `patch_segment_hits` ( 4-edge quarter-turn normals + `vec3_plane_hit_t`), `wheel_contact_aggregate` ( mean point/normal + `line_project`), and `car_check_damage` ( wheel wobble via `angle_f2pi` + `table360_at`, drive shares, and gear-box damage tiers, returning `Err` on fatal angle wrap).

#### Scenario: Patch hit test, wheel contact projection, and car damage wobble match vehicle_setup.cpp
- **WHEN** `patch_segment_hits` (endpoint inside, edge crossing, miss, zero-length segment), `wheel_contact_aggregate` (0, 1, and multi-wheel contacts with `w0.query.pb100` present vs null selecting line endpoints), and `car_check_damage` (levels `0, 1, 2, max`, fatal angle out of `[-1000, 1000]`, gearbox wear `0/1/2` with `i7684 - 3 < 1` clamp) execute
- **THEN** boolean hits, selected first wheel index and projected contact points/normals, wobble radii, drive shares, gear limits/shift times, and fatal angle errors match `src/truck/vehicle_setup.cpp` bit-for-bit

### Requirement: Stage 4b-2b Scenery and World-Geometry FFI Bridge and C++ Cutover
`crates/legacy-ffi` SHALL expose minimal non-unwinding `extern "C"` exports for `openkor_world::scenery` (`#[repr(C)]` PODs, no `bool`/`rand`/`srand`, zero host callbacks, paired Rust `size_of`/`offset_of!` and C++ `static_assert`s, aliasing-safe `ptr::write`, zero zero-caller exports); `src/truck/scenery.cpp` and `src/truck/vehicle_setup.cpp` SHALL cut over cleanly while preserving 100% Oracle v2 parity.

#### Scenario: Scenery and world-geometry cutover passes differential CTest, 4x 64-bit builds, and 3-platform Oracle v2
- **WHEN** `test_world` (including new scenery/patch/contact/damage differential cases) and all `ctest` suites run across `ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, and WSL2 `linux-arm64`, followed by sequential 3-platform Oracle v2 (`3/3` replays, `full_gauntlet (x2)`, `arm64 -> x64` `.pl1` round-trip)
- **THEN** all unit, FFI layout, differential, and Oracle v2 checks pass with zero diffs, zero zero-caller FFI exports, zero `rust_audit` violations, and no `crash.txt` or `hang.txt`

### Requirement: Signed Body Level Stepping and Progress Primitives Parity
`crates/openkor-world` SHALL implement `DamageProgress` (`set_step`, `set_part`, `advance`, `advance_indexed`) and `body_level_step` (`-1..1` signed notch stepping with `amount`/`rate` zero/NaN guards, `f32` `qf` vs `f64` `q` sign checks, `f64` clamp comparisons, positive `max_step` on `-1.0` saturation, and residual `amount` tracking) with 1:1 `moving_bodies.cpp`/ parity.

#### Scenario: Progress helpers and signed body level stepping match retail
- **WHEN** `DamageProgress` runs `set_step`, `set_part`, `advance`, and `advance_indexed`, and `body_level_step` runs across zero/NaN `amount`, zero `rate`, positive `amount` (partial and full consumption for positive/negative `part`), and negative `amount` (partial and full saturation to `+1.0` and `-1.0` setting positive `step = max_step`)
- **THEN** updated `step`, `part`, `amount`, return flags, and `changed`/`finished` counters match `src/truck/moving_bodies.cpp` bit-for-bit

### Requirement: Body Plane, Bounding-Volume, and Convex Overlap Solvers Parity
`crates/openkor-world` SHALL implement body plane and collision geometry (`moving_bodies.rs`) with 1:1 `moving_bodies.cpp` parity: `plane_set_with_point`, `body_update_planes` (`[minX, maxX, maxY, minY, maxZ, minZ]` AABB, `f64` `minZ` and `-d`), `body_contains_point`, `body_segment_near_box`, `bodies_touch`, `bodies_touch_test`, `bodies_overlap` (trailing-point re-test, cross-loop `pt` carry-over, conditional cursor reset), and `body_point_contact` (`best_pt` zero default, `Err` on missing plane).

#### Scenario: Plane updates, AABB bounds, containment, overlap, and point contact match moving_bodies.cpp
- **WHEN** `body_update_planes` (0 and multi-plane bodies with first/active points), `body_contains_point`, `body_segment_near_box` (`f64` `ay`/`c1` vs `f32` `ax`/`bx`/`by`), `bodies_touch`, `bodies_touch_test` (early-out cursor preservation), `bodies_overlap` (inner overlap, trailing-point re-test, 0-point body-b carry-over, center `d - r` update, nearest separation), and `body_point_contact` (deepest plane, all-planes-deeper-than-`-r_inner` keeping `best_pt = [0,0,0]`, non-zero cursor, missing plane error) execute
- **THEN** transformed planes, AABB bounds, cursor reset verdicts, hit/miss results, overlap/separation depths, world contact points/normals, and missing-plane errors match `src/truck/moving_bodies.cpp` bit-for-bit

### Requirement: Rigid-Body Ground Bounce, Plane Settling, Ground Step, and Lying State Parity
`crates/openkor-world` SHALL implement rigid-body ground solvers (`moving_bodies.rs`) with 1:1 `moving_bodies.cpp` parity: `body_bounce`, `body_settle_on_plane` (up to 4 tilt iterations with `f64::asin`/`safe_sqrt`), `body_ground_step` (distinct `dt`/`bounce_dt`/`gravity`, post-vcall high-speed halve), `body_onto_plane_pose`, `body_reset_points_lift` (shared with `MovingItem_Place`), `body_update_lying`, `body_nearest_contact_select`, and `moving_body_settle`.

#### Scenario: Bounce, plane settle, ground step, alignment, reset lift, lying transitions, and body settle match retail
- **WHEN** `body_bounce`, `body_settle_on_plane` (flat lift vs tilted 1..4 iterations, non-zero cursor), `body_ground_step` (bounce, plane projection, quadratic root `t1`/`t2` + `dt` clamp, fallback move, high-speed halve leaving post-vcall `v3148 = P * dt` to caller), `body_onto_plane_pose`, `body_reset_points_lift` (kinds `1..4`, steep unconditional wheel lift, `f32` vs `f64` `d`), `body_update_lying`, `body_nearest_contact_select` (0/1/multi contacts, reverse-order mean), and `moving_body_settle` (`f32` intermediates, post-vcall-35 `rest_pos`, post-probe `g_bp6f6568` flag) run
- **THEN** resulting velocities, spins, poses, ray endpoints, mode actions, and contact bitflags match `src/truck/moving_bodies.cpp` bit-for-bit

### Requirement: Moving-Item Relative Pose, Flight, Contact-Fraction, and Settle Parity
`crates/openkor-world` SHALL implement moving-item kinematics (`moving_items.rs`) with 1:1 `moving_items.cpp` parity: `scene_obj_relative`, `points_below_plane` (up to 20 points, unused filled `0`/`1.0`), `item_flight_speeds` (`n x v` projection), `item_end_leg` (`f64` `L` softening), `item_move_fraction` (`f32` `l2 / l1`), unified `record_contact` (point and sphere modes, miss-slot writes, `NaN` length guard), and `moving_item_settle`.

#### Scenario: Relative pose, points below plane, flight speeds, end-leg, contact recording, and settle match retail
- **WHEN** `scene_obj_relative`, `points_below_plane` (nullable flags/dist, 0..20 points), `item_flight_speeds` (thrown surface projection vs plain), `item_end_leg` (`> 35`/`> 5` `f64` softening), `item_move_fraction`, `record_contact` (point and sphere hit/miss/negative-depth/`NaN` length), and `moving_item_settle` run
- **THEN** all poses, velocities, spins, contact depths/shares, miss-slot defaults, and settle branch decisions match `src/truck/moving_items.cpp` bit-for-bit

### Requirement: Moving-Item Multi-Stage Step, Frame Easing, and Knock-Over Parity
`crates/openkor-world` SHALL implement the pure stages of `MovingItem_Step` (`step_pose`, `step_ground_pushout` + out-of-box diagnostics, `step_contact_gate`, `step_history_unwind`), `point_bounce_friction`, `body_contact_motion_frame`, `moving_item_frame` (`frame_carried` with IEEE `pi` wrap and `f64` `dt` pow, `frame_timeout_drag`), and `item_knock_over` (`knock_over_impact`, `knock_over_probe`, `knock_over_tilt`) with 1:1 `moving_items.cpp` parity.

#### Scenario: Multi-stage step, point-bounce friction, carried frame, and knock-over match retail
- **WHEN** `moving_item_step` (rail vs relative pose, `f32` `1.0f - k` damp, `f32` slope push-out + out-of-box diagnostics, unnormalized contact gate, `f32` history unwind), `point_bounce_friction` (`(e+e)/mass`), `body_contact_motion_frame`, `moving_item_frame` (carried loop-1 pose mutation even when loop-2 misses, IEEE `pi` wrap, `f64` `dt` pow, timeout drag), and `item_knock_over` (`q x w`, `-atan2(mv.x, mv.y)`, ground-adjusted hinge tilt and 4-way tip-over) run
- **THEN** resulting transforms, velocities, spins, damping factors, diagnostics, and tip-over verdicts match `src/truck/moving_items.cpp` bit-for-bit

### Requirement: Stage 4b-3a Zero-Callback Moving Kinematics FFI Bridge and C++ Cutover
`crates/legacy-ffi` SHALL expose minimal, zero-callback, non-unwinding `extern "C"` exports in dedicated `moving_bodies.rs` and `moving_items.rs` submodules (`include/openkor_ffi.h`, `#[repr(C)]` PODs, no `bool`/`rand`/`srand`, paired Rust `size_of`/`offset_of!` and C++ `static_assert`s, aliasing-safe `ptr::write`, zero zero-caller exports); `src/truck/moving_bodies.cpp` and `src/truck/moving_items.cpp` SHALL cut over cleanly while preserving 100% Oracle v2 parity.

#### Scenario: Stage 4b-3a cutover passes differential CTest, 4x 64-bit builds, and 3-platform Oracle v2
- **WHEN** `test_world` (including new moving-bodies and moving-items FFI/differential cases) and all `ctest` suites run across `ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, and WSL2 `linux-arm64`, followed by sequential 3-platform Oracle v2 (`3/3` replays, `full_gauntlet (x2)`, `arm64 -> x64` `.pl1` round-trip)
- **THEN** all unit, FFI layout, differential, and Oracle v2 checks pass with zero diffs, zero zero-caller FFI exports, zero `rust_audit` violations, and no `crash.txt` or `hang.txt`

### Requirement: External Weather State Seam Isolation
All external C++ translation units outside `src/truck/weather.cpp` SHALL access active weather state exclusively through narrow typed C/C++ seam accessors and pointer-free POD snapshots rather than dereferencing `WeatherObjLayout`/`WeatherObj` or aliasing `Ht2_Global_6f33ac`/`Ht2_Global_7025b8` directly.

#### Scenario: External callers read and update weather via seam accessors
- **WHEN** `oracle.cpp`, `main_loop.cpp`, `dev_menu.cpp`, `scenario.cpp`, `media.cpp`, `marine_core.cpp`, `ai_host_bridge.cpp`, or non-Cutover-1 `src/truck/` units query or mutate weather fields (`hour`, `sunAngle`, `waveScale`, `lampLevel`, `brightness`, `stillness`, `cricketGain`, `fogFlag`)
- **THEN** every access goes through typed weather seam functions that preserve exact existing behavior and guard safely when no active weather object exists

#### Scenario: Oracle snapshot captures weather state without weather header coupling
- **WHEN** `src/engine/oracle.cpp` populates an Oracle v2 state snapshot
- **THEN** it reads a pointer-free `OracleWeatherSnapshot` populated via the weather seam without including `src/truck/weather.h` or holding a `WeatherObjLayout*` in `OracleStateRefs`

### Requirement: External Police Helicopter Seam Isolation
All external C++ translation units outside `src/truck/helicopter.cpp` SHALL access police helicopter state and police-ignore flags exclusively through narrow typed C/C++ seam functions and pointer-free snapshots rather than dereferencing `TruckCopter`, `Copter561310`, `RouteStack`, or `Ht2_Global_6f33f0` directly.

#### Scenario: Vehicle, scenario, and dev-menu query police helicopter via seam
- **WHEN** `vehicle.cpp`, `scenario.cpp`, or `dev_menu.cpp` inspects or updates police helicopter mode, velocity, target list, room, car-body link, flag `3488`, or ignore-police state
- **THEN** all accesses go through typed helicopter seam functions with identical observable gameplay behavior and safe null handling

### Requirement: Cutover-1 Utility Decoupling and Zero-New-FFI Invariant
General-purpose non-domain runtime helpers currently residing inside Cutover-1 units (`src/truck/{world,weather,scenery,object_ids,startup,moving_bodies,moving_items,helicopter,copter_step}.cpp`) that are linked by non-Cutover-1 units SHALL be relocated into `src/engine/legacy_runtime_thunks.cpp` or isolated behind narrow typed seam functions, and `Stage 4b-6a` SHALL add zero new `extern "C"` exports to `crates/legacy-ffi`.

#### Scenario: Cutover-1 link boundary is audited and decoupled with zero FFI growth
- **WHEN** `Stage 4b-6a` is compiled and verified across Tier 1 (`arm64` CTest + Oracle v2 + `rust_audit.py`)
- **THEN** `crates/legacy-ffi` export count does not increase, no non-Cutover-1 TU dereferences internal Cutover-1 structs or raw weather/copter globals, and Oracle v2 remains 100% identical to original v8.0 baseline

### Requirement: Opaque TruckWorld Aggregate and Live Domain Ownership
`crates/openkor-world` SHALL provide a pure-Rust `TruckWorld` aggregate and `TruckHost` trait owning deterministic live state for Police Helicopters, Weather Runtime, `ObjectIdPool`, `HistoryRegistry` (generational `u64` handles with internal overflow diagnostic formatting), `StartupRuntime` (`StartupConfig`, 360-entry sine table, vehicle sound fallback resolution), and `SparksPool` without `HashMap`/`HashSet` iteration order or global mutable state.

#### Scenario: TruckWorld owns and resets live world-core domains deterministically
- **WHEN** `TruckWorld` creates and mutates helicopters, weather state, object IDs, history filters, startup tables, and sparks, then resets or destroys instances
- **THEN** all entity handles remain valid and deterministic, destroyed handles reject subsequent use safely without leaking slots, history overflow invokes `host.fatal` with retail diagnostics, and repeated identical runs yield bit-identical state

### Requirement: Live Police Helicopter Simulation Ownership
`crates/openkor-world` SHALL own all live `PoliceCopter` instances (`CopterId`), `RouteStack`, `CopterAxesState`, and the police-ignore flag inside `TruckWorld`, composing `openkor-physics::copter` and `openkor-physics::copter_controller` directly in pure Rust to eliminate internal copter-to-copter FFI re-entrancy while preserving exact original v8.0 baseline flight, chase, radio warning, turret, landing, and sync-frame parity.

#### Scenario: Police helicopter lifecycle, chase, warnings, turret fire, and sync frame match retail
- **WHEN** `TruckWorld` creates a helicopter, clears axes (`Copter561310`), binds its car body and lights, steps `update_all` across patrol, target acquisition, chase stages `6`/`7`/`10`, radio warnings (`car_set_wanted_state`), turret fire, landing, and sync-frame extraction, and destroys the helicopter on failure or vehicle teardown
- **THEN** all poses, velocities, chase state transitions, warning counts, radio commands, scenario snapshots, and `CopterSyncFrame` outputs match original v8.0 baseline bit-for-bit across `01_explosion_chase` and `04_hud_radio_env`

### Requirement: Live Weather Runtime and Single-Call Frame Stepping
`crates/openkor-world` SHALL own live weather state (`WeatherSettings` via `Vfs`, `WeatherMix`, `WeatherState`, water-wind smoother, and dual active/world slot presence matching `6f33ac`/`7025b8`) inside `TruckWorld`, serving all weather seam queries, lifecycle/flag mutations, and `OracleWeatherSnapshot` directly and executing `prepare_frame` -> `apply_sky` -> `compute_daylight` -> `advance_frame` in one call emitting a `WeatherFrameOutput` POD.

#### Scenario: Weather runtime single-call stepping and dual-slot seam queries match retail
- **WHEN** `TruckWorld` loads `WEATHER.INI` via `Vfs`, binds/clears active and world weather slots, applies `.pl1` `Time` stream values, net-955 updates, and `Game_PlayerMessage` flag/fog mutations, steps weather frames, and serves oracle/dev-menu/media/marine/water seam queries
- **THEN** dual-slot presence semantics, `OracleWeatherSnapshot`, `WeatherFrameOutput` sky/fog/light/switch/sound outputs, and `.pl1` `Time` round-trips match original v8.0 baseline bit-for-bit

### Requirement: Live Sparks Particle Pool Parity
`crates/openkor-world` SHALL own the 256-slot deterministic intrusive-list `SparksPool` inside `TruckWorld` implementing `reset`, `burst` (returning whether `Fader_Start` must trigger), `spawn`, `step_frame`, and packed line-segment vertex export (`<= 4095` segments) with 1:1 `moving_bodies.cpp` parity, preserving LIFO free-list recycling, `prev == None` child-orphaning, and skip-one-after-free traversal.

#### Scenario: Sparks burst, gravity step, child spawn, and line-segment vertex export match retail
- **WHEN** `SparksPool` resets, executes `burst` (both with available free slots and exhausted free list), steps frames under gravity until expiration (triggering child `spawn`, `prev == None` head-freeing, and free-list recycling), and exports packed D3D7-ready line vertices
- **THEN** `Fader_Start` trigger flags, active particle counts, positions, velocities, lifetimes, colors, and exported segment vertices match `src/truck/moving_bodies.cpp` bit-for-bit

### Requirement: Opaque Ht2TruckWorld FFI Cutover and Stateless FFI Purge
`crates/legacy-ffi` SHALL expose one opaque `Ht2TruckWorld` handle and one flat validated `Ht2TruckHostVtable` (`truck_world.rs`, `openkor_ffi.h`) enforcing the full FFI safety and re-entrancy contract, while purging 41 superseded/dead stateless FFI exports and deleting the superseded C++ simulation code for strictly negative net LOC in both `src/` and `crates/legacy-ffi`.

#### Scenario: Stage 4b-6b cutover passes 4x 64-bit builds, CTest, Oracle v2, and scenarios with negative net LOC
- **WHEN** `copter_controller.rs` (15 exports), `openkor_physics_copter_step` (1 export), 25 stateful/dead `world.rs` exports, `copter_step.{h,cpp}`, helicopter Group A, weather simulation core, sparks pool simulation, and dead `world.cpp` code (including zero-caller `Table360_At`) are deleted and replaced by `Ht2TruckWorld` + `Ht2TruckHostVtable` (with `with_world_mut` re-entrancy guard, `// SAFETY:`, zero `bool`/`rand`/`srand`, paired layout checks, and `ptr::write` out-buffers), and Tier 1 + Tier 2 (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg` `/RTCsu`, WSL2 `linux-arm64`, Oracle v2 `arm64`/`x64`, `arm64 -> x64` `.pl1` round-trip, and scenarios `01_explosion_chase` and `04_hud_radio_env`) run
- **THEN** all tests and oracle checks pass with zero diffs, zero zero-caller FFI exports, zero `crash.txt`/`hang.txt`, and strictly negative net LOC in both `src/` and `crates/legacy-ffi`

### Requirement: External Vehicle, Cab, and PlayerView Seam Isolation
All external C++ translation units outside Cutover-2 simulation units SHALL access `TruckCar`, `TruckCarCab`, the active vehicle list (`6ef1f8`), and `PlayerView` (`6d2078`) vehicle/camera fields exclusively through narrow typed C/C++ seam accessors, opaque factory wrappers, and pointer-free POD snapshots rather than dereferencing internal layouts or raw globals directly.

#### Scenario: Oracle captures player car state without truck entity header coupling
- **WHEN** `src/engine/oracle.cpp` records an Oracle v2 frame snapshot
- **THEN** it reads a pointer-free `OraclePlayerCarSnapshot` populated via the vehicle seam without including `src/truck/truck_entities.h` or storing a `TruckCar*` pointer in `OracleStateRefs`

#### Scenario: External callers inspect and mutate vehicles, cabs, and factories via seam
- **WHEN** `dev_menu.cpp`, `scenario.cpp`, `game_shell.cpp`, `world_objects.cpp`, `helicopter.cpp`, `startup.cpp`, `world.cpp`, `king_app.cpp`, or `truck_world_host_bridge.cpp` reads or updates vehicle/cab state, active car iteration, camera mode, or vehicle creation
- **THEN** all accesses go through typed vehicle seam functions with safe null guards and identical observable gameplay behavior

### Requirement: External Car Model and Tech Catalog Seam Isolation
All external C++ translation units outside Cutover-2 units SHALL query vehicle model and tech catalog metadata (`6ce32c`, `6ce34c`, `6c6b68`, `6978*`, `697f9c`, `g_carTypes`) exclusively through narrow typed `CarCatalog_*` seam functions rather than indexing raw catalog globals or struct offsets directly.

#### Scenario: AI bridge and host modules query car catalog via seam
- **WHEN** `ai_host_bridge.cpp`, `dev_menu.cpp`, `game_shell.cpp`, `helicopter.cpp`, `startup.cpp`, or `world_objects.cpp` looks up car type/model counts, names, costs, fuel factors, categories, or hitch offsets
- **THEN** every lookup goes through typed `CarCatalog_*` seam functions with bounds checks and zero raw catalog global dereferences

### Requirement: External MovingItem, MovingBody, and Scenery Seam Isolation
All external C++ translation units outside Cutover-2 units SHALL access `MovingItem`, `MovingBody`, and `Scenery` records and factories exclusively through narrow typed seam functions rather than computing `offsetof(MovingItem, listItem)` or allocating raw `SceneryEventItem`/`MovingBody` objects directly, and `Stage 4b-7a` SHALL add zero new `extern "C"` exports to `crates/legacy-ffi`.

#### Scenario: Cutover-2 external boundary is isolated with zero FFI growth
- **WHEN** `Stage 4b-7a` is compiled and verified across Tier 1 (`arm64` CTest + Oracle v2 + `rust_audit.py`)
- **THEN** `weather.cpp`, `startup.cpp`, and `world_objects.cpp` use typed mover/scenery seam accessors and factories, `crates/legacy-ffi` export count does not increase, and Oracle v2 remains 100% identical to original v8.0 baseline

### Requirement: Direct Rust TruckWorld and AiWorld Composition
`crates/openkor-world` SHALL compose and own `openkor_ai::world::AiWorld` directly alongside `TruckCore` (`copters`, `weather`, `catalog`, `id_pool`, `histories`, `startup`, `sparks`) under `#![forbid(unsafe_code)]`, routing Police Helicopter road-graph queries directly to `AiWorld` and routing `AiHost` weather/catalog/clock queries directly to `TruckCore` and `TruckHost` without cross-world C++ callbacks.

#### Scenario: Police Helicopter queries AiWorld road graph directly in pure Rust
- **WHEN** `TruckWorld` creates or steps a police helicopter requiring room IDs, road `PositionId` projections, road parameters/coordinates, road edge nodes, node positions, or room/module names
- **THEN** `CopterManager` queries `TruckWorld::ai` directly in pure Rust with zero AI callbacks on `TruckHost`, preserving exact original v8.0 baseline copter trajectories, chase states, and fallback diagnostics

#### Scenario: AiWorld queries WeatherRuntime and CarCatalog directly from TruckCore
- **WHEN** `AiWorld` runs `initialize`, `load_game_world`, `start_game`, `tick`, `on_module_load_x`, or economy/vehicle lookups needing time-of-day hours, weather wave values, car type/model indices, car type costs, or fuel factors
- **THEN** `TruckAiHost` satisfies those queries directly from `TruckCore::weather` and `TruckCore::catalog` in pure Rust with zero host callbacks and bit-identical simulation results

### Requirement: Owned CarCatalog in TruckWorld
`crates/openkor-world` SHALL own dynamically sized `CarTypeCatalog` (2416-byte `CarTypeRecord` entries, `[i32; 8]` groups) and `CarModelCatalog` (876-byte `CarModelDesc` entries, `[i32; 8]` groups) inside `TruckCore::catalog`, supporting `Vfs`-backed `vehicle.tech` (fixed 80/35 wire tables) and `.tch` (unbounded counts) loading, raw startup sync, and exact retail name/cost/fuel/category/hitch/point/classification queries.

#### Scenario: Retail vehicle.tech and CarType queries match C++ tables bit-for-bit
- **WHEN** `CarCatalog` loads `vehicle.tech` or `.tch` via `Vfs` or ingests synced startup `CarType` and `CarModelDesc` tables and serves name lookups (`+2342`, `+2302`, model `+0`), costs, fuel factor, category, fuel flag, hitch offsets, points, `CarType_Number`, `CarType_FromNumber`, and `Tb_Kind`
- **THEN** all decoded values, bounds checks, and classification results match retail `vehicle.tech` and original v8.0 baseline identically, extended `> 80` / `> 35` entries are addressable without truncation, and malformed inputs return typed errors without panicking

### Requirement: Unified Opaque Ht2TruckWorld FFI, Single Host Bridge, and Catalog FFI Purge
`crates/legacy-ffi` SHALL unify `Ht2AiWorld` into `Ht2TruckWorld` behind one flat validated `Ht2TruckHostVtable` with sound dual-pointer re-entrancy (`reentrant_core`, `reentrant_ai`) across all re-entrant truck and AI callbacks, SHALL delete `src/ai/ai_host_bridge.cpp` and all 6 `Bridge_Ai*` / 6 cross-domain AI callbacks, and SHALL purge superseded stateless catalog exports from `world.rs` for strictly negative net LOC in both `src/` and `crates/legacy-ffi`.

#### Scenario: Unified Ht2TruckWorld passes 4-target builds, CTest, Oracle v2, and scenarios with negative net LOC
- **WHEN** `Ht2AiWorld`, `Ht2AiHostVtable`, `openkor_ai_world_{create,destroy}`, `src/ai/ai_host_bridge.cpp`, and the 5 stateless catalog exports (`openkor_world_load_obj_tech_file`, `openkor_world_car_type_number`, `openkor_world_car_type_from_number`, `openkor_world_trash_box_kind`, `openkor_world_car_model_find_by_name`) are removed and replaced by unified `Ht2TruckWorld` + `truck_world_host_bridge.cpp`, and Tier 1 + Tier 2 (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`, Oracle v2 `arm64`/`x64`, `arm64 -> x64` `.pl1` round-trip, and `scenario-suite-v2`) run
- **THEN** all Rust tests, CTests, Oracle v2 replays, cross-arch `.pl1` round-trips, and scenario checks pass with zero diffs, zero zero-caller FFI exports, zero `crash.txt`/`hang.txt`, and strictly negative net LOC in both `src/` and `crates/legacy-ffi`

### Requirement: Complete 2416-Byte CarTypeRecord Decoding and Drivetrain Queries
`CarTypeRecord` in `crates/openkor-world` SHALL decode all physics, drivetrain (`+96..+272`), suspension/wheel, collision hull (points, bounding box, planes, radii), hitch, camera/lamp, gauge, and CP1251-to-UTF-8 string fields from the 2416-byte `vehicle.tech` wire layout and SHALL expose pure-Rust drivetrain queries via `openkor_physics::drivetrain`.

#### Scenario: Retail vehicle.tech drivetrain and hull fields decode accurately
- **WHEN** `CarTypeCatalog::parse_vehicle_tech` decodes retail `vehicle.tech` or a synthetic 2416-byte `CarTypeRecord`
- **THEN** `init_mat`, `init_inv_mat`, `DrivetrainSpec` fields (`wheel_radius`, `fuel_coeff_12`, `fuel_coeff_16`, `gear_count`, `roll_speed_factor`, `air_drag`, `max_torque`, `engine_brake`, `final_drive`, `gear_ratio[15]`, `torque_rpm`), 8-slot wheel/suspension arrays (`+424`, `+520`, `+716`, `+748`, `+780`, `+812`), wheel counts (`+2144`, `+2148`), collision points/planes/radii, and strings decode at exact retail byte offsets, and `CarCatalog` drivetrain queries match `openkor_physics::drivetrain` directly

### Requirement: Headless SceneHost Spatial and Outbound Event Seam
`crates/openkor-world` SHALL define a headless `SceneHost` trait and pointer-free spatial/event PODs (`SceneQueryKind`, `SceneQueryHit`, `SceneFxEvent`, `SceneKnockOverCmd`) covering node/room lookups, out-of-world room checks, transforms/switches, spatial queries, and outbound hooks without modifying `TruckHost` or `crates/legacy-ffi`.

#### Scenario: Mover and scenery orchestration executes against a pure-Rust SceneHost implementation
- **WHEN** owned mover/body/scenery operations invoke room transitions (`Query_HitObject` / `Obj_Lookup4e5b22`), local/world node matrices, spatial queries carrying mover identity and surface material kind, switch selections, or debris/knock-over hooks through `SceneHost`
- **THEN** all operations run headlessly under `#![forbid(unsafe_code)]` with zero GPU, audio, UI, or FFI dependencies and zero changes to `crates/legacy-ffi`

### Requirement: Owned Deterministic MoverFleet for MovingItem, MovingBody, and Scenery
`TruckCore` SHALL own a deterministic `MoverFleet` registry keyed by generational `MoverId` handles in `BTreeMap` storage with explicit reverse-insertion active traversal order, owning `MovingItemState`, `MovingBodyState`, `SceneryBodyExtra`, `CarCollisionSlots`, and `RaceResetState` and composing existing `openkor-world` and `openkor-physics` pure kernels directly.

#### Scenario: Mover lifecycle preserves ObjectIdPool allocation, reverse traversal, and non-compacting slot cleanup
- **WHEN** moving bodies are spawned via `MoverFleet` (including parked/model-backed scenery bodies) and later destroyed
- **THEN** `ObjectIdPool` allocates and recycles `[100..400)` IDs with the `>= 400` retail fatal guard, active iteration follows exact reverse-insertion order, stale `MoverId` handles are rejected safely, and destroying a body clears matching `contact_slots` entries in place without compacting subsequent slots and clears `attached_body` links

#### Scenario: Owned body and item physics compose existing Rust kernels directly
- **WHEN** `MoverFleet` executes `set_frame`, `set_velocity`, `set_spin`, `check_frame_validity`, `hold_on_rail`, `surface_response`, `resolve_bodies_impulse`, `update_planes`, `reset_points`, `find_neighbours`, `ground_step`, `update_lying`, `settle_body`, `frame_moving_item`, `step_moving_item`, `settle_moving_item`, `point_bounce`, or `body_contact`
- **THEN** state updates, velocity/spin/box checks, fixed/moving point impulses, history unwind, carrier blending, and inter-body impulses match the underlying pure-Rust kernels and retail original v8.0 baseline semantics deterministically

#### Scenario: Owned scenery hit, damping, run steps, and collision slots compose cleanly
- **WHEN** `MoverFleet` sets up a parked/scenery model from `CarModelCatalog`, applies `scenery_hit`, runs `ftree_run` / `trash_box_run` / `scenery_run`, packs parked-car (`i392 == 1`) or scenery (`i392 == 2`) 156-byte snapshots, or updates `CarCollisionSlots` (`car_part_select` / `part_release`)
- **THEN** hull points/planes/mass/inertia initialize from `CarModelDesc`, damage progress stages update switches and emit debris FX via `SceneHost`, spin damping and `Sr32_Run` branches match retail, `CarCollisionSlots` returns explicit acquire/release/net actions, and 156-byte resource snapshots pack bit-identically

### Requirement: Zero FFI Growth During Pure-Rust Fleet Wave
Stage `4b-7b2-1` SHALL add zero `extern "C"` exports and make zero modifications to `crates/legacy-ffi` or `src/`, preserving 100% build, CTest, `rust_audit.py`, and Oracle v2 parity across all supported targets.

#### Scenario: Workspace gates and native builds remain green with zero FFI delta
- **WHEN** Stage `4b-7b2-1` is built and verified via Cargo gates, `tools/rust_audit.py`, CTest, and Oracle v2
- **THEN** `crates/legacy-ffi` retains its exact 632 exports with zero violations, `openkor-world` remains `#![forbid(unsafe_code)]`, and all existing tests and replays pass identically

### Requirement: Generational CabId Handles and Cab SceneHost Extensions
`crates/openkor-world` SHALL define a deterministic generational `CabId` (`index: u32`, `generation: u32`, `generation == 0` invalid sentinel, `to_u64`/`from_u64`) and extend `SceneHost` with `SurfaceMaterial` on `SceneQueryHit`, 5 cab raycast `SceneQueryKind` variants (`VehicleRayTest`, `WheelGroundParts1`, `WheelGroundParts2`, `WheelGroundDefault`, `SlideMove`), and 15-bit `rng_i32` without modifying `TruckHost` or `crates/legacy-ffi`.

#### Scenario: CabId ordering and SceneHost surface/raycast/RNG queries run headlessly
- **WHEN** `CabId` handles are created, packed/unpacked, and ordered in `BTreeSet`, and cab ground/surface/slide/hit operations invoke `SceneHost::query_scene` (returning `Some(hit)` whenever `raw_flags != 0` so `(raw_flags & 2)` room transitions survive misses) and `SceneHost::rng_i32`
- **THEN** stale or zero-generation `CabId` values are rejected safely, `SurfaceMaterial` carries `(kind0, kind1, param_count, params_bits)` without raw pointers under `#![forbid(unsafe_code)]`, and `TruckHost` / `crates/legacy-ffi` remain unchanged

### Requirement: Owned CabPhysicsGlobals and Deterministic CabFleet Registry
`TruckCore` SHALL own a deterministic `CabFleet` (`BTreeMap`-backed storage keyed by `CabId`) and `CabPhysicsGlobals` (all 13 bit-exact retail physics constants, runtime switches, `pd_scale`, and initialized `tuning_26`/`tuning_78` surface tables), managing typed `VehicleCabState` (`TruckCarCab`) instances linked to `HistoryRegistry` `u64` force/RPM filters, `MoverId`, and `HostNodeHandle` rooms.

#### Scenario: Cab lifecycle initializes retail defaults, history fill, and releases handles on destroy
- **WHEN** a cab is spawned via `TruckCore::spawn_cab` (`PhysBody_Construct`) with a `CarTypeRecord`, `body_frame_704`, and `SceneHost`, and later destroyed via `TruckCore::destroy_cab`
- **THEN** `HistoryRegistry` allocates `Window_Parabola(0.5)` and `Window_Cosine(0x3f333333)` handles pre-filled via `Arrays_FillLongAgo` (`(main_view_time - 1e10) as f32`), 6-wheel symmetry and `>= 8` fatal guards match retail, all 7 `ControlRamp`s, 27 `WearRamp`s, `[CabNoiseTrigger; 4]`, `[7024..7516)` -> `[7516..8008)` backup arrays, and initial `Body_SetMass`/`Body_PutDown`/`Body_PrepareSteps`/`Body_Step` state match `vehicle_physics.cpp`, and destroying the cab frees both history handles and rejects stale `CabId` lookups

### Requirement: Pure-Rust Cab Drivetrain, Wear, Ground, and Chassis Step Orchestration
`CabFleet` SHALL compose `openkor-physics` and `openkor-world` kernels directly in pure Rust to execute cab drivetrain/tach/drive-step, 27-slot wear/settings and wheel-wobble damage, water buoyancy, wheel surface/rolling drag/ground probes, ramp controls, forward-ordered noise triggers, and full chassis stepping (`Body_StateStep`, `Body_PlainStep`, `Body_StartSteps`, `Body_PrepareSteps`, `Body_SubStep`, `Body_EndSteps`, `Body_NextFrame`, `Body_PhysicsFrame`, `Car_PedalStep`, `Wheels_FrameSpin`).

#### Scenario: Cab drivetrain, wear, damage, ground probes, and multi-substep stepping match retail semantics
- **WHEN** `CabFleet` runs `start_engine`, `update_tach`, `car_drive_step` (recording/filtering against `main_view_time`), `check_damage` (reading backed-up `+7520`/`+7552` wheel radii and `StartupRuntime::sin_table`), `cab_hit`, `wheel_surface` (indexing `tuning_26`/`tuning_78` by original `mat1`), `wheel_roll_drag`, `wheel_find_ground` (including `WheelGroundParts1` `kind0=1, kind1=12` fallback and two-frame touch debounce), `wheels_find_ground`, `car_place_on_ground`, `body_slide_move`, `pedal_step` (with post-drive-step flag clears), `state_step` (both plain and substep paths with `Body_SubStep` diagnostics), and `step_noise_triggers` (forward `0..4` order)
- **THEN** all state mutations, force/RPM filter updates, damage/puncture/water effects, steering/tyre/suspension forces, and tipped-over transitions execute deterministically in pure Rust matching `vehicle_setup.cpp` and `vehicle_physics.cpp`

### Requirement: Pure-Rust Fifth-Wheel Hitch and Towed Engine Sync Orchestration
`CabFleet` SHALL implement pure-Rust fifth-wheel hitch solving (`solve_hitch`) and `trailer_saddle_load` by implementing `openkor_physics::hitch::HitchHost` directly over two distinct owned `CabId` instances plus a 2-method `HitchBridge` trait (`solve_exact_joint`, `align_and_place`), and SHALL implement `copy_to_towed` and tractor/trailer hitch cab state helpers directly over `openkor_physics::vehicle_engine`.

#### Scenario: Tractor-trailer hitch solve, saddle load, and towed control sync compose directly in pure Rust
- **WHEN** `CabFleet::solve_hitch` couples distinct tractor and trailer `CabId`s with `HitchPairParams`, `&mut hitch_state`, `CarCatalog` (using offset `+2048` `tractor_hitch_len`), `HistoryRegistry`, `StartupRuntime`, `SceneHost`, and `HitchBridge`, and `CabFleet::copy_to_towed` synchronizes tractor engine controls (bit-exact `f9996`/`f10000`) onto a towed trailer cab
- **THEN** saddle load, contact/push slots, `Body_Matrix22a4`/`2274` matrices, sub-step integration, `hitch_state` updates, and exact-joint handoff match `src/truck/hitch_solver.cpp` and `Trailer_SaddleLoad`, and `copy_to_towed` plus attach/unhitch helpers match `src/truck/vehicle_engine.cpp` with zero FFI callbacks

### Requirement: Zero FFI Growth During Pure-Rust VehicleCab Wave
Stage `4b-7b2-2` SHALL add zero `extern "C"` exports and make zero modifications to `crates/legacy-ffi` or `src/`, preserving exact FFI export/callback counts, zero audit violations, and 100% Tier 1 + Tier 2 parity across all supported targets.

#### Scenario: All 64-bit targets, CTest, rust_audit, and Oracle v2 remain green with zero FFI delta
- **WHEN** Stage `4b-7b2-2` is verified via Cargo gates, `tools/rust_audit.py`, 4-target CMake/CTest (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`), and Oracle v2
- **THEN** `crates/legacy-ffi` retains its exact 632 exports and 48 `Ht2TruckHostVtable` callbacks with zero violations, `openkor-world` stays `#![forbid(unsafe_code)]`, and all tests and replays pass identically

### Requirement: Owned CabAiDriverState and AiDriverGlobals Runtime
`VehicleCabState` SHALL embed a typed `CabAiDriverState` covering the retail `TruckCarCab` AI-driver tail (`+16424..+16575`) with exact `Effect4d2790_Construct` defaults (`lane_step_16552 = 3.5`, `room_left_16560 = -1.0`, `swing_steps_16480 = 10`, `i16512 = -1`, `i16516 = -1`), and `TruckCore` SHALL own `AiDriverGlobals` for driver/police state without raw pointers or FFI changes.

#### Scenario: Cab AI-driver defaults and initializer match retail constructor
- **WHEN** a cab is spawned via `CabFleet::spawn_cab` and initialized via `init_ai_driver_defaults`
- **THEN** `lane_step_16552` is `3.5`, `room_left_16560` is `-1.0`, `swing_steps_16480` is `10`, `i16512`/`i16516` are `-1`, `max_lane_16508` is `rng % 4`, `lane_slot_16476` is `max_lane_16508 * 2`, `full_sim_10088` reflects `!is_multiplayer_slave`, and `auto_pedal_9988`/`cruise_9990` are set to `1` via `engine_set_keys(true, true)`

### Requirement: Pure-Rust Road Geometry, Lifting, Steering, and Speed Planning Parity
`crates/openkor-world` SHALL compose `AiWorld`, `CabFleet`, `CarCatalog`, and `openkor-physics::ai_driver` directly to execute `effect_direction`, `fx_turn_rate`, `road_lateral_offset` (unpacking `RoomInfo::d24` from `(param_a, param_b)`), `road_turn_ahead`, `fx_even_step`, `fx_lifted_matrix` (along `AXIS_X`), `fx_vehicle_matrix`, `fx_vehicle_matrix_at`, `car_set_steer_shown`, `fx_level_for_height`, `fx_steer_from_swing`, `ai_target_speed`, and `ai_throttle_brake`.

#### Scenario: Road lateral offset, turn ahead, lifted matrix, and target speed compose directly with AiWorld
- **WHEN** `road_lateral_offset`, `road_turn_ahead`, `fx_turn_rate`, `fx_vehicle_matrix`, `fx_vehicle_matrix_at`, `ai_target_speed`, and `ai_throttle_brake` run against an owned `AiWorld` road graph and `VehicleCabState`
- **THEN** flattened normalized tangents, signed lateral offsets, `RoomInfo::d24 * 10.0`, turn/slope/left flags (`1`/`4`), lateral `AXIS_X` lift offsets, and throttle/brake outputs match `src/truck/effects.cpp` bit-for-bit

### Requirement: Pure-Rust Lane Blocking, Gear Choice, Swing Step, and Lookahead Obstacle Parity
`crates/openkor-world` SHALL implement `car_gear_block_mask` (using `CarTypeRecord::bbox_size[0..2]` and `AXIS_Y` alignment), `gear_choose` (9-slot 2-bit mask with shifting/free/pedal-off priority), `fx_swing_step` (emitting hard-bump spatial sound when `flags & 8` and `room_left < 0`), and `ai_look_ahead` (3 bumper probes from `MovingBodyState::active_pts` plus sharp-sphere obstacle scan) directly in pure Rust.

#### Scenario: Gear blocking, lane choice, swing bump sound, and lookahead probes match retail
- **WHEN** `car_gear_block_mask`, `gear_choose`, `fx_swing_step`, and `ai_look_ahead` execute over neighbouring vehicles, bumper points (`active_pts[0..2]` for forward, `active_pts[2..4]` for reverse), `SceneHost` rays, and sharp-sphere obstacle hits
- **THEN** blocked lane bitmasks (`0..=8`), selected lane slots, following-speed caps, hard-bump sound coordinates in player frame, and lookahead flags (`1`/`2`/`4`/`8`/`16` with middle-only fold to `2`) match `src/truck/effects.cpp`

### Requirement: Pure-Rust Vehicle Parking, Launching, Attachment, and AI Driver/Frame Step Parity
`crates/openkor-world` SHALL implement `effect_too_far` (preserving the 300m hitched scenario convoy tractor rule), `fx_near_truck`, `fx_vehicle_near`, `fx_park_vehicle`, `car_launch`, `fx_attach_vehicle`, `ai_car_frame`, `ai_driver_step`, and `ai_car_target_speed` directly composing `TruckCore` (`cabs`, `fleet`, `catalog`, `weather`, `ai_drivers`), `AiWorld`, and a headless `AiDriverHost` trait.

#### Scenario: AI car frame handles day/night lamps, park/launch thresholds, convoy tractors, and event 29
- **WHEN** `ai_car_frame` steps an AI vehicle across day/night weather hours (`> 22.0` or `< 6.0`), near/far distances (`< 80`, `[100, 300]`, `> 300` including hitched kind-8 convoy tractors), rail smoothing, and event-29 speed-cap records
- **THEN** lamp flags, park/launch transitions, convoy tractor 300m retention, smoothed `AXIS_X` rail matrix, `player_set_road_slot`, and `player_set_976` match `src/truck/effects.cpp`

#### Scenario: AI driver step handles human player margin, stopped player braking, vehicle-id fatal check, and 4-state FSM
- **WHEN** `ai_driver_step` runs for the local human player (demo race mode `2` vs road lateral margin), a stopped AI player (`flags & 4`), a mismatched `vehicle_id`, or an active AI vehicle across parked/driving/reversing/turning states
- **THEN** `player_lat_margin_696348` updates cleanly, stopped vehicles brake fully, mismatched vehicle IDs trigger `on_fatal`, active AI vehicles advance through `openkor_physics::ai_driver::ai_driver_step_compute` + `ai_throttle_brake` + `CabFleet::take_mode`, and `ai_car_target_speed` matches

### Requirement: Pure-Rust Hit-Law Tally, Route Matrix Sync, and Police Cruiser Controller Parity
`crates/openkor-world` SHALL implement `eff_kind_flag`, `car_hits_and_frame` (vehicle/police/present-231/scenery-201..202 hit tallies, `180000.0` ms law expiry, `warn_cnt` 0/1/11/21 state transitions, and room-aware `set_player_matrix`/`set_player_matrix_in_room`), and `cop_step` (working-order stop, radar/speeding fine `6f3488`/`6f348c`, warning radio commands, bullet firing, ambush trigger, lane selection, and `car_hits_and_frame` tail).

#### Scenario: Player hit-law evaluation, expiry, and route matrix sync match Car_HitsAndFrame
- **WHEN** `car_hits_and_frame` evaluates hits against civilian cars, police/bandit vehicles (`kind 5/6`), present cargo (`id / 1000 == 231`), and scenery (`201`/`202`), advances `now_ms` past `last_hit_16544 + 180000.0`, and syncs route-following matrices
- **THEN** `GiltChunk` tallies (`cglt0`/`cglt1`), `Eff_KindFlag` bits (`1, 16, 2, 4, 8, 32`), `warn_cnt_20944` escalation/calm resets, and `AiWorld::set_player_matrix_in_room` / `set_player_matrix` calls match `src/truck/effects.cpp`

#### Scenario: Police cruiser step executes chasing, speeding fine, stopping, shooting, and ambush parity
- **WHEN** `cop_step` runs for a damaged cruiser (`working_order <= 0.3`), a chasing cruiser (`kind == 5`) detecting a speeding player without radar bypass (`slot 16`), or a stopping cruiser (`kind == 6`) with nearby/distant police probe
- **THEN** `fine_limit_6f3488`, `fine_speed_6f348c`, `GiltChunk::tail.d40`, `warn_cnt_20944`, `warn_stamp_16536`, radio commands, `bullet_fly` rays (`power = 0.1f`), `AiWorld::ambush_attack`, lane selection `i16500`, and `brake_flags_16488` match `Cop_Step` bit-for-bit

### Requirement: Zero FFI Growth During Pure-Rust AI Driver and Police Wave
Stage `4b-7b2-3a` SHALL add zero `extern "C"` exports and make zero modifications to `crates/legacy-ffi` or `src/`, preserving exact FFI export/callback counts, zero audit violations, and 100% Tier 1 + Tier 2 parity across all supported targets.

#### Scenario: All 64-bit targets, CTest, rust_audit, and Oracle v2 remain green with zero FFI delta
- **WHEN** Stage `4b-7b2-3a` is verified via Cargo gates, `tools/rust_audit.py`, 4-target CMake/CTest (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`), and Oracle v2
- **THEN** `crates/legacy-ffi` retains its exact 632 exports and 48 `Ht2TruckHostVtable` callbacks with zero violations, `openkor-world` stays `#![forbid(unsafe_code)]`, and all tests and replays pass identically

### Requirement: Deterministic Vehicle Fleet Ownership and Seam Snapshots
`crates/openkor-world` SHALL define a generational `TruckCarId` handle (convertible with `AiVehicleId`) and an owned `VehicleFleet` (`BTreeMap` storage, reverse-insertion active list, dynamically sized `CarModelRuntime` table defaulting to at least 80 slots and growing to match loaded `CarTypeCatalog` counts) on `TruckCore` holding typed `VehicleState`, producing all six `vehicle_seam.h` snapshots, and providing default `AiDriverHost` vehicle methods directly on `TruckCore` without raw pointers.

#### Scenario: Vehicle lifecycle, reverse active traversal, seam snapshots, and AI adapters match retail
- **WHEN** `VehicleFleet` spawns, resets (`car_reset`), mutates (`switch3_set` upgrades, cab claim/release/park/refuel/puncture mask, bullet hits, fire effects, cargo hold), iterates active vehicles, fills all six `vehicle_seam.h` snapshots (`OraclePlayerCarSnapshot` with `in_step_1440` matrix and `cab.ramps[1].pos`, `VehicleHudLightsSnapshot`, `VehicleDashSnapshot`, `VehicleBulletKinematics`, `VehicleWaterSnapshot` checking surface kinds `4|7|9`, `VehicleDebugRow` checking `i9548 == 5 || copter.is_some()`), and answers `AiDriverHost` via `TruckCore`
- **THEN** active traversal runs in strict reverse-insertion order, stale `TruckCarId` handles are rejected safely, all snapshots and `AiVehicleInfo`/`AiVehicleSync` match `src/truck/vehicle_seam.cpp` and `vehicle.cpp` bit-for-bit, and `TruckCore` holds zero raw pointers

### Requirement: Vehicle Kinematics, Contacts, Hits, Damage, and Road Placement Parity
`crates/openkor-world` SHALL implement pure-Rust vehicle orchestration in `vehicle.rs` composing `MoverFleet`, `CabFleet`, `CopterManager`, `CarCatalog`, `SparksPool`, `AiWorld`, and `openkor-physics::vehicle_state` with 1:1 `vehicle.cpp` parity for mode switching, inertia/mass updates, step/contacts/hits/events/frame-step, give-way fault classification, leader following, repair stepping, and road placement.

#### Scenario: Mode transitions, inertia/mass, step/contacts/hits/events, give-way, and placement match vehicle.cpp
- **WHEN** `VehicleFleet` runs `car_set_in_mode` (`0..=5`), `car_set_inertia` + `car_add_mass`, `car_step` + `vehicle_frame_step` (`Standard`/`Tractor`/`Trailer` and `PhysicsOnly`/`AiDriver` cab dispatch) + `car_take_contacts` + `car_after_physics`, `car_hit` (calling `car_give_way`, `AiWorld::hit_player` with tractor vs trailer multiplier, `CabFleet::cab_hit`, 11 hit slots, and `SceneFxEvent::DebrisBurst`), `car_hit_events`, `car_handle_event` (`4`/`9`/`12`/`31`/`32`), `car_give_way` (`0..=6`), `car_follow_leader`, `vehicle_lower_step` (tractor chaining to trailer), `car_working_order` (using `body.mat500.m[8]`), `car_54f000` (non-mutating), `car_can_sleep`, `car_pack_state`, and `car_drop_to_ground`/`car_place_on_road`
- **THEN** inertia tensors, CG shifts, telemetry, contact planes, hit slots, damage steps, fault codes, sleep/working-order outputs, and ground/road poses match `src/truck/vehicle.cpp` deterministically without `unsafe`

### Requirement: Articulated Tractor-Trailer Hitching and Joint Solver Parity
`crates/openkor-world` SHALL implement pure-Rust tractor-trailer coupling in `vehicle.rs` composing `CabFleet::solve_hitch` (with split-borrow `HitchBridge<H: SceneHost>`) and `openkor-physics::vehicle_engine` with 1:1 `vehicle.cpp` parity for exact joint impulse (`body_pair_impulse`), hitch checks, alignment/placement (`hitch_align`, `car_place_with_trailer`, `truck_place_with_trailer`), coupled stepping, and unhitch state transitions.

#### Scenario: Tractor-trailer hitch check, exact joint impulse, alignment, frame stepping, and unhitch match vehicle.cpp
- **WHEN** a tractor and trailer execute `find_trailer_taker`/`trailer_hitch_check` (`0..=7`), `truck_hitch_trailer`, `truck_place_with_trailer`, `tractor_frame` in mode `1` (`tractor_place_trailer`) and mode `3` (`CabFleet::solve_hitch` invoking `body_pair_impulse`, `hitch_align`, and `car_place_with_trailer` via `HitchBridge`), `tractor_move` + `car_hitch_impulse`, and separation unhitch (`i21892` `-1 -> 0 -> 1 -> 2 -> detached`)
- **THEN** rejection codes, joint velocity/spin impulses, yaw/roll clamping and detach triggers, coupled collision step ordering, and trailer unhitch state restoration match `src/truck/vehicle.cpp` bit-for-bit without borrow-checker aliasing

### Requirement: Owned PlayerView Camera, Cab Sway, Controls, Input, and StartLights Parity
`crates/openkor-world` SHALL own `PlayerViewState`, `StartLightsState`, and `GameInputState` in `player_view.rs` on `TruckCore` behind a lean headless `VehicleHost: SceneHost` seam with 1:1 `vehicle.cpp` parity for vehicle attach/detach, cab sway/camera (`openkor-physics::cab_dynamics` + 5 `HistoryRegistry` filters), controls, input, and start lights, with zero edits to `src/` or `crates/legacy-ffi/`.

#### Scenario: PlayerView attach/detach, cab sway, pedal/steer/gearbox controls, input, and start lights pass pure-Rust checks
- **WHEN** `PlayerViewState` runs `attach_vehicle`/`detach_car`/`sync_road_checkpoint`, `cab_sway`/`cab_felt_gravity`/`cab_eye_frame`/`cab_view_update`/`cab_view_sway`, `player_controls` (split vs combined `-v^3` pedals, signed `fv < 0.5` steering cubic, `!(mf > 0.0)` sign flip, start-light brake lock, auto/manual gearbox), `player_frame`, `game_input` (WM key/mouse/cheats), and `start_lights_update` (`0 -> 2 -> 3 -> 4`), and Rust workspace + Linux ARM64 `openkor-world` tests and `rust_audit.py` run
- **THEN** all camera matrices, needle/sway/lean outputs, cab control inputs, start-light states, and tests pass cleanly with zero `rust_audit` violations and zero diff in `src/` and `crates/legacy-ffi/`

### Requirement: Rigid-Body Flight Loop, Contact Sweeps, and Gate/Sign Dispatch
`crates/openkor-world` SHALL implement pure-Rust rigid-body flight substepping, hull/neighbor/sharp-point contact sweeps, pure-math sphere sweep (`Shape_SweepHit` case 1), sign/race-gate message dispatch, slave event sync, hit propagation, and `2xxxxx` scenery unload filtering in `fleet.rs` with explicit `MoverKind` dispatch and zero `unsafe`.

#### Scenario: Flight substep loop, 63-contact sweeps, race gates, and wake-on-hit match retail
- **WHEN** `MoverFleet` executes `run_steps_with_hit`/`item_apply_84_with_hit`, `plain_item_place`, `body_collide`/`movite_585d30`, `bodies_pair`, `sweep_points` (up to 63 contacts with `flags & 16/32/512`), `neighbour_contacts` (`break` on `arr3532[i] > d*d`, `box_point_contacts` with `-0.01` backoff and local `lq` fallback, `item_sphere_contact`, `body_segment_contact`), `item_point_contacts` -> `item_on_message` (kinds `1..=6`, gate `k == 3` speed check & `on_gate_passed`), `item_after_events`, `item_send_contact`, `box_receive_hit_set`, `item_ground_normal`, `object_query_shape`, `cars_apply_update`, `scene_obj_on_message`, and `find_scenery_for_deliver`
- **THEN** contact rankings, `MoverKind` vtable overrides (`PlainItem`/`RigidBody`/`TrashBox`/`ParkedCar`/`FallingTree`/`SceneryEvent`/`VehicleBody`), race-gate triggers, sign knock-over state, wake-up hops, and `2xxxxx` teardown match `src/truck/{moving_items,moving_bodies,scenery}.cpp` deterministically

### Requirement: Vehicle Frame Stepping, History Ring, and `.pl1` Persistence Parity
`crates/openkor-world` SHALL implement `car_body_step`, `car_apply_found`, `vehicle_record_history` (50-slot ring + 5-stable-sample road reset checkpoint), `car_apply_setup` + `cab_read_settings` (49-float `.pl1` restore), `openkor-formats` wire packers (`VehicleResDesc300`, `PlacedObjRes160`, `SceneryCarRes156`) for `car_store_state`/`eff_parked_car_store`/`fx_place_objects`, full `vehicle_destruct_full`, and high-level vehicle/scenery constructors.

#### Scenario: Vehicle frame step, history reset point, `.pl1` setup round-trip, and teardown match retail
- **WHEN** `TruckWorld` executes `car_body_step` (sleep-vs-active branch with `10000.0` leader threshold, leader settle `move_mode = 3`, lamp-shadow trigger, `vehicle_record_history` using `mat596.m[1,4,7]`), `car_get_state` <-> `car_apply_setup` (49 floats + bit-cast `9596` + `write_settings_35`), `car_store_state`/`eff_parked_car_store`/`fx_place_objects` (using `node_owner` and `resource_id_344`) via `openkor_formats::wire::truck`, and `vehicle_destruct_full` (copter `PlacedObjRes160` at `copter_res_id_20948 + 300000` with `i364` and `TruckCarId` target, cluster refcount release, cab/body destroy)
- **THEN** `.pl1` 49-float setup round-trips losslessly, 300-byte, 160-byte, and 156-byte wire payloads match retail layout, road reset checkpoints update identically to `vehicle.cpp`, and destroyed vehicles free all owned handles cleanly

### Requirement: Service Screen, Cargo Hold, Direct AI Queries, Net Sync, and Presentation Snapshots
`crates/openkor-world` SHALL implement 7-button ServiceScreen query/repair (`amount: &mut f32`), CargoHold operations (including scaled slots `41..44` and tractor `Car_PullCab`), direct Rust AI-bridge vehicle queries (`vehicle_exists_by_res_id`, `vehicle_value_by_res_id`, `fallback_camera_player`), 58-byte `net_veh_in_get` + message routers, and `Car_Draw`/`Car_LampShadows`/`Vehicle_Sounds` presentation snapshots with zero edits to `src/` or `crates/legacy-ffi/`.

#### Scenario: Service screen, cargo chaining, direct AI queries, net unpack, and render/sound snapshots pass pure-Rust checks
- **WHEN** `TruckWorld` runs 7-button (`0..=6`) ServiceScreen queries (`Car_PlusTrailer` `f32`-before-`f64` sum) and repairs (`amount: &mut f32`), CargoHold standard/tractor/scaled (`41..44`) ops with `Car_PullCab`, direct AI-bridge queries (`vehicle_exists_by_res_id`, live/offline `vehicle_value_by_res_id`, `fallback_camera_player`), `net_veh_in_get` (3-bit dust, `lamp_pos.z`, `z = 1 - sqrt(x^2+y^2)`, nibbles, `kind <= 4`) + `car_apply_settings` (preserving `net_wear_10416` and non-player telemetry) + `car_on_message`/`scene_obj_dispatch_command`, and extracts `VehicleDrawSnapshot`/`VehicleLampSnapshot`/`VehicleSoundSnapshot` + `consume_sound_frame_events`, and Cargo gates + `rust_audit.py` run
- **THEN** repair costs/effects, tractor+trailer sums, AI queries, unpacked net telemetry, and presentation snapshots match `src/truck/{vehicle,effects,moving_items}.cpp` with zero `rust_audit` violations and zero diff in `src/` and `crates/legacy-ffi/`

### Requirement: Unified Cutover-2 Opaque Ht2TruckWorld FFI and Stateless Purge
`crates/legacy-ffi` SHALL unify `TruckHost`, `SceneHost`, `VehicleHost`, and `AiDriverHost` under one validated `Ht2TruckHostVtable` (deleting obsolete temporary vehicle/ray/AI-bridge callbacks) with sound `reentrant_core`/`reentrant_ai` and `FatalGuard` protection, expose opaque `Ht2TruckWorld` Cutover-2 entrypoints with zero new stateless per-function exports, and purge all 7 obsolete stateless FFI modules plus 20 obsolete `world.rs` exports (169 total).

#### Scenario: Cutover-2 FFI passes safety, layout, and strictly negative net LOC gates
- **WHEN** `ai_driver.rs`, `chassis_step.rs`, `moving_bodies.rs`, `moving_items.rs`, `physics.rs`, `vehicle_dynamics.rs`, `vehicle_physics.rs`, and 20 obsolete `world.rs` exports are deleted, `truck_world.rs` + `openkor_ffi.h` expose opaque `Ht2TruckWorld` Cutover-2 methods and bundled `Ht2TruckHostVtable` (zero `bool`, zero `rand`/`srand`, `// SAFETY:` on every `unsafe`, paired layout checks), and `rust_audit.py` + `cargo clippy --workspace --all-targets -- -D warnings` + `cargo test --workspace` run
- **THEN** `crates/legacy-ffi` achieves strictly negative net LOC and export count, zero zero-caller FFI exports, zero audit violations, and `#![forbid(unsafe_code)]` holds across all domain crates

### Requirement: Live TruckWorld Ownership via Thin Stage-4c/4d C++ Shells and Mass C++ Deletion
The live 64-bit runtime SHALL execute all vehicle, cab, hitch, mover, scenery, AI-driver, police-cruiser, and player-view simulation inside opaque `Ht2TruckWorld` via thin C++ Stage-4c/4d shells (`Ht2MoverShell`, `Ht2VehicleShell`, `Ht2PlayerViewShell`) preserving `MedNetItem` (`+256` node, `+344` resource ID) and `+0`/`+16` car/body `node->pb72` invariants, deleting 9 legacy `src/truck/` simulation TUs and the simulation halves of `vehicle.cpp` and `effects.cpp`.

#### Scenario: Atomic Cutover 2 passes 4-target builds, CTest, deep Oracle v2, and cross-arch save round-trip
- **WHEN** `vehicle_physics.cpp`, `vehicle_setup.cpp`, `vehicle_engine.cpp`, `drivetrain.cpp`, `hitch_solver.cpp`, `moving_bodies.cpp`, `moving_items.cpp`, `scenery.cpp`, `object_ids.cpp`, simulation halves of `vehicle.cpp`/`effects.cpp`, and `tests/test_physics.cpp` are deleted, staying render/sound/HUD functions consume `Ht2TruckWorld` snapshots, and `ninja-arm64` (`--suite deep`: 3 `.rec` + scenarios `01..10` + `full_gauntlet x2`), `ninja-x64` (+ `arm64 -> x64` `.pl1`), `ninja-arm64-dbg` (`/RTCsu`), and WSL2 `linux-arm64` CTest run
- **THEN** all builds, CTests, deep Oracle v2 replays/scenarios, and cross-arch `.pl1` round-trips pass with zero diffs, strictly negative `src/` net LOC, and no `crash.txt` or `hang.txt`

### Requirement: Direct openkor-world Composition with openkor-scene for Chase Camera, Faders, and Glow Cones
`crates/openkor-world` SHALL depend directly on `crates/openkor-scene` (Layer 4 → Layer 2) and own `ChaseCamera` (including `CamAvoidState`) on `PlayerViewState`, plus re-entrancy-disjoint `FaderList<i32>` (driven from `SparksPool` burst/step/reset with exact retail constants `0.01f`/`0.5f`/`0.08f`) and `VehGlowTable` sibling fields on `TruckWorld`, executing all three in pure Rust without `unsafe`.

#### Scenario: Chase camera, sparks faders, and glow table run inside TruckWorld with zero chase_camera_op FFI
- **WHEN** `PlayerViewState::frame` runs in exterior chase mode (with or without pre-frame TV override), `SparksPool` bursts/steps/resets (including re-entrant bursts from `Bullet_Fly`/`SkidFx`), and `VehGlowTable` upserts/clips/packs/clears glow cones inside `TruckWorld`
- **THEN** chase camera zoom/orbit/avoidance (raw `Car_AskNear` probes with distinct node vs body matrices), `"ThrowLamp"` light spawn/decay/teardown, and glow frustum clipping/packing match retail `world_objects.cpp` deterministically without calling `chase_camera_op` or triggering re-entrancy panics

### Requirement: Strictly Net-Negative Legacy C++ and legacy-ffi Footprint with Audio Separation
Stage `4c-2b` SHALL remove `chase_camera_op` from `Ht2TruckHostVtable` (`57 -> 56`), delete superseded chase-camera, fader, and glow-cone simulation from `src/truck/world_objects.{h,cpp}`, strictly reduce both `src/` LOC and `crates/legacy-ffi` LOC/export count via `Ht2TruckWorld` export consolidation, and extract standalone audio/music engine functions from `src/engine/scene.cpp` into `src/engine/scene_audio.cpp`.

#### Scenario: FFI shrinks, audio separates cleanly, and all 64-bit targets and Oracle v2 stay green
- **WHEN** Cargo quality gates, `tools/rust_audit.py`, `ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64` CTest, Oracle v2 (`arm64` + `x64`), and cross-arch `.pl1` round-trip (`arm64 -> x64`) run
- **THEN** `Ht2TruckHostVtable` has 56 callbacks (no `chase_camera_op`), total `crates/legacy-ffi` exports (`-2`) and LOC and total `src/` LOC strictly decrease, `scene.cpp` contains zero standalone `Sound_*`/`Music_*` engine definitions, and all tests and replays pass with 100% parity

### Requirement: Pure-Rust WorldResourceTable and Binary `anm` Stream Codec Parity
`crates/openkor-world` SHALL provide a deterministic `WorldResourceTable` (`resource_table.rs`) matching retail `ResourcesTable` (`400` rows x `500` slots indexed by `id / 1000` and `id % 1000`, per-module `ResTable` states, `total_bytes` budget, `pending_count`, `locked`/flags, and create/set/rehome/delete/charge/unload/load operations) and an exact little-endian `anm` binary codec (`encode_anm`/`decode_anm`, zeroing bytes `296..300` on 300-byte records) with typed trust-boundary validation.

#### Scenario: Retail `anm` streams round-trip and budget/state transitions match framework.cpp
- **WHEN** `WorldResourceTable` decodes every retail `anm` stream from `a retail `.pl1` profile (via `OPENKOR_GAME_DIR`)`, re-encodes them via `encode_anm`, and exercises row allocation, entry create/set/rehome/delete, `unload_module` (`state 2 -> 1` charging non-flagged entries against `total_bytes`), `load_module` (`state 1 -> 2` refunding `total_bytes`), and malformed/truncated `anm` inputs
- **THEN** decoded entry IDs, module names, and payloads match retail bit-for-bit (with `VehicleResDesc300` tail bytes `296..300` zeroed on encode), re-encoded `anm` bytes round-trip identically on re-decode, budget/status transitions match `src/engine/framework.cpp`, and malformed inputs return typed errors without panicking

### Requirement: Direct VFS-Backed `.pl1` CFBF Profile and Save Package Orchestration
`crates/openkor-world` SHALL provide VFS-backed `.pl1` profile and save-entry orchestration (`pl1_save.rs`) over `openkor_formats::cfbf::CfbfStorage`, `openkor_formats::cp1251`, and `openkor_formats::wire::truck::*`: reading profile root metadata (`settings`, `ver`, `$dev_000`/`$dev_001` `KeyBindings376`), enumerating/deleting `listofgames` entries (preserving CP1251 save names such as `"Прицеп3"`), and reading/writing all five save streams (`XAI`, `env`, `stat`, `anm`, `cont`) atomically with typed errors.

#### Scenario: Retail `DRIVER.pl1` decodes all saves and writes a retail-compatible `.pl1` round-trip
- **WHEN** `Pl1Profile` opens `a retail `.pl1` profile (via `OPENKOR_GAME_DIR`)` via `Vfs`, reads `settings`/`ver`/`$dev_000`, lists all `listofgames` entries, loads `QSAVE`, `Helicopter`, and `Прицеп3` (`XAI`, `env`, `stat`, `anm`, `cont`), writes a new save entry into a writable `.pl1` via `Vfs`, deletes a test entry, and re-opens the written `.pl1`
- **THEN** all retail saves decode with valid `Pl1TimeStream`, `Pl1StateStreamV6` (retail modulo clamping on load), `WorldResourceTable`, `XAI` bytes, and `3988`-byte `cont` thumbnails, CP1251 save names survive lossless round-trips, newly written saves re-read identically, and missing/corrupt streams return typed errors

### Requirement: Pure-Rust NativeSceneAdapter Spatial Queries and Dynamic Room Streaming
`crates/openkor-world` SHALL provide `NativeSceneAdapter` (`native_scene.rs`) bridging `openkor_scene::SceneGraph` and `openkor_terrain` (`Ht2TerrainHook`) to `TruckWorld`, encoding `HostNodeHandle` <-> `NodeId`/cluster tags, executing all 21 `SceneQueryKind` queries with retail `Query_Parts1`/`Query_Parts2` precedence, and streaming `ENV/<mod>.b3d` map modules via hard jumps and trigger `4095`.

#### Scenario: Spatial queries, terrain hook, and room module streaming execute purely in Rust
- **WHEN** `NativeSceneAdapter` mounts `COMMON/{COMMON,TRUCKS,CABINES}.B3D`, loads `ENV/terrain0..2.raw`, jumps to a retail map room via `load_room`, executes all 21 `SceneQueryKind` queries (`Query_Parts1` `"obj%s"`, `Query_Parts2` `"dynamical"`->`"road%s"`, portal fallback `| 2`, `B3dInts3` -> `SurfaceMaterial`, `ignore_owner_tag`, sharp points, world events, shape overlap), and triggers a neighbor module transition (`a == 4095`)
- **THEN** all spatial queries resolve cleanly against `SceneGraph` and `Ht2TerrainHook`, neighbor modules mount/link portals cleanly while prior neighbor modules deactivate/unmount, and zero `unsafe` or `std::fs` calls occur

### Requirement: Pure-Rust NativeWorldHost Composition, Entity Lifecycle, and Frame Stepper
`crates/openkor-world` SHALL provide `NativeWorldHost` (`native_host.rs`) directly composing `TruckWorld`, `NativeSceneAdapter`, `WorldResourceTable`, MSVC 15-bit LCG RNG, `View_BeginFrame` clock, `KeyProfile` input, and interactive road items (`rows 1..=4`), implementing `TruckHost`/`SceneHost`/`VehicleHost`/`AiDriverHost` safely with retail entity lifecycle glue, priority-ordered frame stepping, `.pl1` load/save, and `OracleFrameSnapshot` extraction.

#### Scenario: Retail new game and `.pl1` saves boot, step deterministically, and round-trip in pure Rust
- **WHEN** `NativeWorldHost` initializes from `..\game` via `Vfs`, boots a new game and retail `.pl1` saves (`"Helicopter"`, `"Прицеп3"`), executes retail AI/present/resource/bullet/cargo/hazard hooks (`Media_AiEvent`, `Present_OnEvent`, `Game_CreateObject`, `MissionObj_Event`, `Bullet_Fly`, `Copter_ApplyCargo`), steps 60+ deterministic frames, extracts `OracleFrameSnapshot`, writes a `.pl1` save via `Pl1Profile`, and reloads that save
- **THEN** player and AI vehicles spawn with finite kinematics, weather/AI/physics/copters advance deterministically across repeated runs with identical inputs, `OracleFrameSnapshot` reports live `world_loaded = 1`, `has_truck = 1`, `has_player_car = 1`, `player_count > 0`, and saved `.pl1` entries reload cleanly

### Requirement: Pure-Rust Headless Menu Shell and `.scn` Scenario Runner
`crates/openkor-world` SHALL provide a deterministic `800×600` `HeadlessMenuShell`, `HeadlessSession`, and pure-Rust `ScenarioRunner` (`scenario_runner.rs`) executing `openkor_oracle::scenario::ScnScript` over `NativeWorldHost`, covering all 70 `ScnOp`s, 27 `ScnCond`s, `ScnEntityTracker`, watchdog checks, 4 `sweep_*` modes, virtual clock, repeats, non-zero fatal exit codes, and `ScenarioSnapshot` capture.

#### Scenario: Headless menu shell drives retail `.rec` replays and `.scn` runner executes all modular scenarios cleanly
- **WHEN** `HeadlessMenuShell` processes `menu_idle.rec`, `short_drive.rec`, and `ai_traffic.rec` in retail `v_Execute -> ProcessInput -> Oracle_EndFrame` order, and `ScenarioRunner` executes `01..10.scn` and `full_gauntlet.scn` (repeated `x2`) over `NativeWorldHost`
- **THEN** `short_drive.rec` loads `"Helicopter"` on frame `332`, `ai_traffic.rec` loads `"Прицеп3"` on frame `407` and freezes/exits on `Esc -> Exit`, all 11 `.scn` scripts pass watchdog/assertion checks with `tracked=0`, and fatal start/load/save errors return a non-zero exit code

### Requirement: Live Presentation Snapshots, Analog Driving Axes, and Cluster Metadata on `NativeWorldHost`
`NativeHostEnv` SHALL retain the latest simulated `WeatherFrameOutput` from `step_frame` (cleared on `unload_world`) without altering simulation state or PRNG, `KeyInputState` SHALL store clamped analog axes forwarded to `PlayerControlInput` alongside an opt-in gamepad analog enable on `NativeWorldHost`, and `NativeSceneAdapter` SHALL expose read-only mounted cluster `.res` metadata for deterministic GPU asset synchronization.

#### Scenario: Live weather snapshot and mounted cluster metadata stay synchronized without perturbing simulation
- **WHEN** `NativeWorldHost` boots retail assets, starts a new game, steps multiple frames, and unloads the world
- **THEN** `env.last_weather` is `None` before stepping, `Some(WeatherFrameOutput)` after `step_frame` on `queue_tick >= 1`, and `None` after `unload_world`; `env.scene.mounted_cluster_res_paths()` lists every currently mounted common and map cluster with its `.res` path and base-cluster flag in deterministic `ClusterId` order; and `openkor-headless` Oracle v2 snapshots remain bit-for-bit unchanged

#### Scenario: Analog steering and combined pedal axes drive vehicle controls when gamepad mode is enabled
- **WHEN** `NativeWorldHost::set_gamepad_analog_enabled(true)` activates `auto_pedal`/`cruise` on the player cab and `KeyInputState` supplies `steer_axis` (`[-1.0, 1.0]`) and combined `gas_axis` (`[-1.0, 1.0]`, `split_pedals = false`)
- **THEN** `NativeWorldHost::step_frame` forwards those axes into `PlayerControlInput` so analog steering and triggers accelerate, brake, and turn the player vehicle without phantom throttle at rest, while keeping gamepad mode disabled (`false`) preserves exact keyboard-only Oracle parity

### Requirement: Complete Pure-Rust Economy, Proximity Context, End-Game, and DevMenu World Hooks
`NativeWorldHost` SHALL expose non-stubbed pure-Rust query and mutation APIs backed by `AiWorld`, `TruckWorld`, and promoted `ScenarioRunner` helpers for retail context panels (warehouse/town/present/sale/hire), Gas/Service stations (cab park/restore, 20 upgrades, 7 repairs), F4 Exchange (swap/fire), F5 CB Radio (100 m scan, bribe/order), Delivery/Fine/End-Game event queues, and all 6 `dev_menu` tabs while preserving bit-exact headless Oracle v2 invariance.

#### Scenario: Real economy mutations execute without stubs and preserve Oracle determinism
- **WHEN** `NativeWorldHost` executes order loading/forfeit, service upgrade/repair, gas refuel, driver hire/swap/fire, CB bribe/truck order, or `dev_menu` vehicle/trailer/weather/teleport/hazard commands
- **THEN** `AiWorld` and `TruckWorld` state updates identically to retail rules while read-only snapshot/trigger inspection leaves simulation RNG and headless Oracle v2 dumps bit-identical.

### Requirement: Presentation-Only World FX, Skidmark, Horn, and Map-Discovery Event Queues
`NativeHostEnv` SHALL capture skidmarks (`on_trail_follow`), debris/spray/skid/crash FX (`on_fx_event`, `on_wheel_spray`, `on_skid_fx`, `on_crash_burst`), AI bump horns (`play_vehicle_bump_sound`), and secret-road discoveries (`on_road_discovered`) into bounded presentation-only queues/flags without mutating simulation RNG or physics.

#### Scenario: Secret road discovery marks map dirty without perturbing Oracle trajectories
- **WHEN** the player drives onto an undiscovered secret road or triggers skid/debris hooks
- **THEN** `UiWorldEvents` records bounded presentation events and sets `map_roads_dirty`, while deterministic simulation state and Oracle v2 snapshots remain bit-exact

### Requirement: Periodic 60-Second AI Traffic Refuel and Repair
`NativeWorldHost` SHALL match retail 60-second periodic refuel and repair of active non-player AI vehicles (`world_objects.cpp:4340-4358`) while preserving bit-exact Oracle v2 regression parity.

#### Scenario: AI traffic vehicles replenish fuel and health at 60-second intervals
- **WHEN** simulation time crosses a 60-second boundary with damaged or low-fuel AI vehicles active
- **THEN** active non-player AI vehicles are refueled to tank capacity and repaired, while the player's vehicle remains untouched

### Requirement: Live Replay Recording/Playback Streams and Paused Cheat Dispatch
`crates/openkor-world` SHALL support live `.tr` replay stream recording and playback framing on `NativeWorldHost` via `Vfs`, and expose paused classic retail cheat-code input dispatch (`GameInputState::process_event`).

#### Scenario: Recorded `.tr` replay round-trips deterministically
- **WHEN** a short driving session is recorded to a `.tr` stream via `Vfs` and played back from the same initial state
- **THEN** the playback feeds identical per-frame control frames and cleanly ends at EOF without crashing or leaking world state

### Requirement: Ring-Race Player Trigger Handling
`NativeWorldHost::handle_player_world_event` SHALL process retail ring-race triggers `case 7` (checkpoint sequence validation, `AI_MarkHuman`, lap completion, `Ai_FinishPlayer`, and lap/wrong-way HUD notices) and `case 26` (race start light trigger `Ai_RacePending` and finish trigger `Ai_HumanFinished`).

#### Scenario: Player completes three ring-race laps through checkpoints
- **WHEN** an active ring-race player passes trigger `case 7` checkpoints `1..4` across 3 laps
- **THEN** `NativeWorldHost` invokes `AI_MarkHuman` on each sequential checkpoint, emits lap notices for laps 1–2, and invokes `Ai_FinishPlayer` on lap 3 completion.

#### Scenario: Player hits ring-race start or finish gate
- **WHEN** a player crosses trigger `case 26` with `sub == 0` while `Ai_RacePending` is true, or `sub != 0` with active race flag `0x4000`
- **THEN** `NativeWorldHost` triggers the start countdown / `Ai_HumanFinished` transition without panicking or breaking Oracle v2 determinism.

### Requirement: Physical TrashBox Registration and Sleeping-Mover Skip
`NativeWorldHost` SHALL register `anmobj0201..0209` (`kind == 2`) module instances as physical `MoverKind::TrashBox` entries and SHALL skip per-frame physics integration for sleeping `MovingBody` entries (`state_1200 == 0`) in `step_free_movers` until awakened by a collision hit.

#### Scenario: Sleeping TrashBox bodies stay idle until struck
- **WHEN** a module containing `anmobj0201..0209` loads and a frame steps with `state_1200 == 0`
- **THEN** the `TrashBox` bodies are registered in the resource/mover pools without running per-frame integration until struck, preserving Oracle v2 invariance.

### Requirement: Player Roof Occlusion and Smooth Weather Zone Triggers
`NativeWorldHost::handle_player_world_event` SHALL handle trigger `case 22` (suppressing windscreen rain/wipers and sun flare under roofs/tunnels) and trigger `case 23` (computing the `50 m` plane-distance blend factor for `Set6fb3e8` across `WEATHER5..8` zones).

#### Scenario: Entering a tech tunnel blends into WEATHER5 and clears roof rain
- **WHEN** the player vehicle crosses a `case 23` (`WEATHER5`) plane trigger and a `case 22` roof trigger
- **THEN** the active weather target blends smoothly across `50 m` toward `WEATHER5` and windscreen rain and sun flare are suppressed while under cover.

### Requirement: Headlight Protection, Trailer Service Pricing, and Arcade Auto-Repair
`TruckWorld` SHALL evaluate `PR_HEADLIGHT_PROTECTION` from `ramps_21152[7].range != 0.0`; `NativeWorldHost` SHALL compute `ui_compute_load_factor` and `ui_query_service_screen` using combined tractor-plus-trailer wear without artificial `1.0` clamping, unconditionally reset `cab.wear.ramps[2..3]` on STO checkout, and expose `ui_arcade_auto_repair` matching retail `case 15`.

#### Scenario: Installed headlight protection scales front collision damage by 0.2
- **WHEN** `PR_HEADLIGHT_PROTECTION` (slot `17`) is installed via `apply_upgrade_switches` and the vehicle suffers a front impact
- **THEN** `car_hit` receives a non-zero headlight protection flag from `ramps_21152[7].range` and scales front/headlight part damage by `0.2`.

#### Scenario: STO checkout resets brake and tire wear ramps and Arcade auto-repairs
- **WHEN** a player completes a Service Station transaction or enters a Service Station zone in Arcade mode with vehicle damage above threshold
- **THEN** `cab.wear.ramps[2]` and `cab.wear.ramps[3]` reset to `1.0`, combined tractor+trailer repair cost is computed without clamping at `$5000`, and Arcade mode performs full or cash-limited partial auto-repair.

### Requirement: Snow-Altitude Rain Fade and Missing Gameplay SFX Events
`NativeWorldHost` SHALL attenuate `rainSound` gain (`cricket_sound_vol`) linearly to zero across `470..475 m` snow altitude and SHALL emit presentation-only audio events for order deadline timeout (`timeoutSound`), fire extinguisher activation (`shieldSound`), and burning wreck pops (`blowgazstation0/1Sound`).

#### Scenario: Rain audio fades to silence in high-altitude snow
- **WHEN** the active camera rises from `470 m` to `475 m` during precipitation (`cloud_dark > 0.70`)
- **THEN** the exposed rain sound volume ramps linearly from `cricket_sound_vol` to `0.0`.

### Requirement: Tunnel/Surf Triggers, Module-Load Visual Hooks, and Gas Pump Offset Parity
`NativeWorldHost` SHALL handle `case 4, 5, 6, 28` triggers, set runtime `0x2000` on `mat_refl_road` and update `skyMirrorKey` and `weather.state.fog_flag` (`skyIdx76`) on module load, fix `PUMP_OFFSETS[0].x = -8.0`, unify `show_event_banner` fine fields, and record presentation-only `Sign_Swing` and impact-position metadata without perturbing Oracle v2 state.

#### Scenario: Module load enables mat_refl_road reflection flag and triggers 4/5/6/28 update weather/surf state
- **WHEN** a retail map cluster mounts or the player crosses triggers `4`, `5`, `6`, or `28`
- **THEN** `mat_refl_road` receives flag `0x2000` with initial dry `reflect = 0.0`, `fog_flag` and tunnel roof/sun flags update cleanly, and Oracle v2 snapshots remain bit-exact.


### Requirement: Retail TRUCK.INI Weather Demo Flag
`NativeWorldHost` MUST parse `[EFFECTS] wdemo` (`on` case-insensitive) from `TRUCK.INI` into `WeatherRuntime::state.demo_mode` (preserving it across `bind_world_presenter`) while defaulting to `false` when absent or `off`.

#### Scenario: Weather demo mode activates only when explicitly enabled in TRUCK.INI
- **WHEN** `NativeWorldHost` loads a `TRUCK.INI` containing `[EFFECTS] wdemo = on` and binds the world weather presenter
- **THEN** `weather.state.demo_mode` remains `true`
- **AND** when `wdemo` is absent or `off`, `weather.state.demo_mode` remains `false` with zero Oracle v2 trajectory drift.

### Requirement: Presentation-only in-game movie trigger queue on NativeWorldHost
`NativeWorldHost` SHALL record bounded, presentation-only `UiMovieKind` entries in `UiWorldEvents.pending_movies` for the 4 mid-game retail `.bne` triggers (`\trp.bne` arrest, `\trml.bne` mafia cargo seizure, `\trmm.bne` mafia money tribute, `\trw.bne` singleplayer race/license win), cleared on world reset/load, without altering simulation ticks, RNG, physics, AI, saves, or Oracle v2 outputs.

#### Scenario: Law enforcement and mafia encounters queue the matching cutscene
- **WHEN** police arrest (`cmd == 2`) or a mafia attack (`cmd == 3`) resolves on the human player
- **THEN** `UiWorldEvents.pending_movies` records `Arrest` (`\trp.bne`), `MafiaCargo` (`\trml.bne`, banner `21`), or `MafiaMoney` (`\trmm.bne`, banner `20`), while simulation state remains bit-exact

#### Scenario: Singleplayer race win queues clip while headless runs stay bounded and invariant
- **WHEN** the human player wins a singleplayer race/license (`flags & 1` with `net_game_mode == 0`) or headless scenarios run without draining UI events
- **THEN** `UiWorldEvents.pending_movies` queues `RaceWin` (`\trw.bne`) within a bounded cap (preventing unbounded growth in `openkor-headless`) and leaves Oracle v2 outputs bit-exact

### Requirement: Default Compact Secondary Keybindings and Legacy `.pl1` Load Fallback
`crates/openkor-world` SHALL populate the 6 compact-keyboard secondary VKs in `KeyInputState::retail_default_bindings()` while keeping all 43 retail `primary_keys` unchanged. Both `load_profile_bindings` and `load_save_cp1251` SHALL reset to defaults when `$dev_000` is missing or empty across both `primary_keys` and `secondary_keys`, accept secondary-only profiles, and apply `apply_compact_alt_fallbacks()` in memory without mutating `.pl1` on disk.

#### Scenario: Default bindings accept both full-size and compact keys
- **WHEN** `KeyInputState` is initialized with `retail_default_bindings()` and `=` (`0xBB`), `-` (`0xBD`), `Q` (`0x51`), `E` (`0x45`), `[` (`0xDB`), or `]` (`0xDD`) is pressed
- **THEN** `action_pressed` reports pressed (`1`) for actions `33`, `34`, `26`, `27`, `24`, and `25` respectively, while the original primary keys (`Num+`, `Num-`, `Del`, `PgDn`, `Home`, `End`) continue to work identically

#### Scenario: Legacy `.pl1` load applies compact alternates and resets missing/empty `$dev_000`
- **WHEN** `load_profile_bindings` or `load_save_cp1251` opens a retail `.pl1` with all-`-1` `secondary_keys` and default `primary_keys`, or opens a `.pl1` whose `$dev_000` is missing or all-`<= 0`
- **THEN** the legacy profile gains the 6 compact secondary VKs in memory without modifying disk, missing/empty `$dev_000` resets cleanly to `retail_default_bindings()` instead of leaking stale bindings, and profiles with only secondary bindings remain active

### Requirement: Steered-Wheel Mud Spray Orientation (`DEV-018`)
When emitting wheel mud/dirt spray (`VehicleHost::on_wheel_spray`), `TruckVehicles::vehicle_step` SHALL rotate the spray direction by the vehicle's live steering angle if and only if that wheel's steering flag (`cab.wheels.steered_7124[k]`) from vehicle tech data is non-zero, rather than hardcoding steering rotation to wheel indices `0` and `1`.

#### Scenario: Non-front steered wheel rotates mud spray direction
- **WHEN** a vehicle with `wheel_steer_flags` enabled on wheel index `2` (and disabled on wheel index `0`) steers on a mud or gravel surface (`kind0 == 1`, `kind1 == 2 | 6`) with spray active
- **THEN** `on_wheel_spray` receives a yaw-rotated spray direction for wheel `2` and an unrotated body-aligned spray direction for wheel `0`

#### Scenario: Standard front-steered vehicle preserves front-wheel spray angle
- **WHEN** a standard vehicle has `wheel_steer_flags` set to `[1, 1, 0, 0, ...]` and steers on mud
- **THEN** wheels `0` and `1` rotate spray by the live steering angle and rear wheels `2..` do not

### Requirement: Shifted Three-Pump Gas Station Fire Ignition (`DEV-023`)
`crates/openkor-world` SHALL evaluate all three gas station pump slots (`0`, `1`, `2`) in `CarSceneEvent::FireZone` by shifting the live pump bitmask (`((mask >> (pump * 2)) & 3) == 1`), transforming each blown pump's local X offset (`-9.0`, `-1.0`, `+8.0`) by the station's world matrix (`station_mat`, defaulting to `Mat3x4::IDENTITY`), and igniting the vehicle when its world flame point (`transform_point_mat(&mat500, lamp_local)`) lies within `7.0 m` (`dist_sq < 49.0`) of any burning pump.

#### Scenario: Blown pumps 1 and 2 ignite a nearby vehicle in world space while burnt-out or distant pumps do not
- **WHEN** `CarSceneEvent::FireZone` fires with pump 1 (`mask = 0b00_01_00`) or pump 2 (`mask = 0b01_00_00`) burning at a translated `station_mat`
- **THEN** a vehicle whose world flame point is within `7.0 m` of that pump ignites (`effect_21568`), whereas burnt-out pumps (`0b11`) or vehicles farther than `7.0 m` do not ignite

### Requirement: Singleplayer License Award Movie Plays Once per Playthrough (`DEV-025`)
`crates/openkor-world` SHALL emit `UiMovieKind::RaceWin` (`trw.bne`) in `record_player_finish_event` at most once per singleplayer playthrough by checking and setting `AiWorld::player_licence_movie_shown` on the local human player, while continuing to enqueue the `DeliveryOrLicense` HUD notice card on every competition win.

#### Scenario: Second singleplayer competition win suppresses repeat movie while keeping the HUD notice card
- **WHEN** `record_player_finish_event` processes two consecutive singleplayer `fin.flags & 1 != 0` competition wins for the local human player
- **THEN** the first win enqueues `UiMovieKind::RaceWin` and sets `licence_movie_shown = true`, the second win enqueues no movie, and both wins enqueue `UiNoticeCardEvent::DeliveryOrLicense`

### Requirement: Extended 150m/170m Traffic Full-Physics Activation Radius (`DEV-027`)
`crates/openkor-world` SHALL enter full vehicle physics (`fx_near_truck`) when the player truck is within `150.0 m` of an AI vehicle (previously `80.0 m`) and SHALL keep live physics (`effect_too_far`) until distance exceeds `170.0 m` (previously `100.0 m`), preserving the `20.0 m` hysteresis band, the `300.0 m` forced-park ceiling, and the `300.0 m` hitched convoy tractor rule.

#### Scenario: Traffic vehicle enters full physics at 150m and stays live until 170m
- **WHEN** `fx_near_truck` and `effect_too_far` evaluate a standard AI traffic vehicle at `140.0 m`, `160.0 m`, `180.0 m`, and `310.0 m` from the player truck
- **THEN** `fx_near_truck` returns `true` at `140.0 m` and `false` at `160.0 m`, while `effect_too_far` returns `false` at `140.0 m` and `160.0 m` and returns `true` at `180.0 m` (when centered in lane) and `310.0 m`

### Requirement: Retail .rmp -> .res -> .pro cluster resource pack resolution
`crates/openkor-world` SHALL resolve cluster resource pack files in retail `OpenAndLoadModuleRes` extension priority (`.rmp`, then `.res`, then `.pro`, case-insensitively through `Vfs`) across both common clusters (`common`, `trucks`, `cabines`) and streamed map clusters (preserving detail-level stem priority).

#### Scenario: Mod cluster providing .rmp overrides .res and .pro fallback works when .res is absent
- **WHEN** a `Vfs` contains `COMMON/TRUCKS.RMP` alongside `COMMON/TRUCKS.RES`, or a map cluster provides only `ENV/ap.rmp` or `ENV/ap.pro`
- **THEN** `NativeSceneAdapter` selects `COMMON/TRUCKS.RMP` over `COMMON/TRUCKS.RES`, selects `ENV/ap.rmp` over `ENV/ap.res`, falls back to `.pro` when neither `.rmp` nor `.res` exists, and records the resolved path for GPU asset registration

#### Scenario: Stock retail directories without .rmp files retain identical resolution
- **WHEN** `NativeSceneAdapter` mounts retail common and map clusters in `../game` where only `.res` files exist
- **THEN** resolution picks the exact same `.res` paths as before with zero behavioral change

### Requirement: VFS-Backed Textual .tch Vehicle and Trashbox Catalog Parsing
`crates/openkor-world` SHALL parse textual `.tch` vehicle and trashbox catalogs directly from any `openkor_vfs::Vfs` via `openkor_formats::ini::IniDocument` without requiring `qhdll.dll` or mutating `vehicle.tech` on disk, matching retail `CarTypes_Read` and `ObjTypes_Read` defaults, unit conversions, word-stream `#` skips, drivetrain/fuel calculations, and `[TECH%02d]` grouping while supporting arbitrary counts beyond 80 vehicle types and 35 scenery models.

#### Scenario: Master .tch and per-vehicle sub-.tch files populate CarCatalog with retail parity
- **WHEN** `openkor-world` loads a master `.tch` referencing `[CARS]`, `[LORRIES]`, `[TRACTORS]`, `[SEMI-TRAILERS]`, `[TRAILERS]`, `[HELICOPTERS]` (`%dveh`/`%dtch`, defaulting omitted `%dtch` to the master file), per-vehicle INI sections (including `#` token skips, CP1251 strings, `Fara_*` slot order, `TachScale`/`SpeedScale`/`FuelScale`, `trailer_type`, and retail fuel/drivetrain recomputation), and `[TECH%02d]` trashbox sections across categories `0..8`
- **THEN** `CarTypeCatalog` and `CarModelCatalog` populate matching `type_groups`, `obj_groups`, records, drivetrain/fuel stats, bounding boxes, and inertias deterministically with zero external DLL or filesystem write calls

#### Scenario: Malformed or empty .tch files return typed errors instead of panicking
- **WHEN** a `.tch` file defines zero vehicles and zero `[TECH%02d]` models, a vehicle section omits `CenterMassInB3D`, defines 1–3 of `rs0..rs3`, omits both `prefix` and `car_node`, references a missing `%dtch` file, contains a non-numeric token in a float/int array, or defines a trashbox with bounding-box extent `< 1.0`
- **THEN** the loader returns a typed `TchError` identifying the offending file/section/key without panicking or terminating the process

#### Scenario: .tch catalog lifts retail 80-vehicle and 35-scenery ceilings end-to-end
- **WHEN** a `.tch` catalog defines more than 80 vehicle types (e.g. 90) and more than 35 `[TECH%02d]` scenery models within `TECH01..TECH90` (e.g. 45) and is loaded into `NativeWorldHost`
- **THEN** `CarTypeCatalog`, `CarModelCatalog`, `ModelId`, `car_type_number`/`car_type_from_number`, `VehicleFleet::car_models`, and `NativeWorldHost` cluster/node/resource-row tables cover all entries without truncation or out-of-bounds panics

### Requirement: Pure-Rust 3D Convex-Hull Collision Plane Generation
When a `.tch` vehicle or trashbox section omits `CollisionPlane0..19` while defining collision corners, `crates/openkor-world` SHALL generate up to 20 outward unit-normal collision planes (`n · x + d <= 0`) deterministically in pure Rust (`#![forbid(unsafe_code)]`), fall back to 6 point-derived AABB planes for degenerate/coplanar hulls, and compute `inner_radius` from the resulting planes.

#### Scenario: Missing CollisionPlane keys synthesize valid outward convex-hull planes
- **WHEN** a `.tch` vehicle or `[TECH%02d]` section provides 3D `Corner_Mark` vertices without `CollisionPlane0..19`
- **THEN** the loader generates up to 20 normalized outward collision planes containing all input vertices (`n · p + d <= 1e-4`), computes `0.0 <= inner_radius <= outer_radius` (positive when `CollisionCenter` is strictly interior), and preserves exact `CollisionPlane0..19` values when explicitly present in the `.tch`

#### Scenario: Coplanar or degenerate corner vertices fall back to AABB planes cleanly
- **WHEN** a `.tch` section provides fewer than 4 non-coplanar vertices with positive extent along at least one axis and omits `CollisionPlane0..19`
- **THEN** the loader generates 6 valid outward AABB planes without NaN, infinite normals, or panics

### Requirement: VFS-First .tch Precedence with Fail-Closed Parsing and Stock Fallback
During `NativeWorldHost::boot_assets`, when `[CAR] tch_file` from `TRUCK.INI` exists as a non-directory file in `Vfs` (including `--mod-dir` `OverlayVfs`), `NativeWorldHost` SHALL parse `.tch` in memory and fail closed on parse/I/O errors; when `.tch` supplies only vehicles or only `[TECH%02d]` models and `vehicle.tech` exists in `Vfs`, the omitted half SHALL fall back to `vehicle.tech`; when `tch_file` is absent (`NotFound` or directory), `NativeWorldHost` SHALL load `vehicle.tech` unchanged.

#### Scenario: Stock retail install without .tch loads vehicle.tech with bit-exact Oracle v2 parity
- **WHEN** `NativeWorldHost::boot_assets` runs against a stock retail game directory where `[CAR] tch_file` (`truck2.tch`) does not exist in `Vfs`
- **THEN** `CarTypeCatalog` and `CarModelCatalog` decode `vehicle.tech` identically to stock behavior and all Oracle v2 deep checks pass with zero diffs

#### Scenario: Mod overlay supplying .tch overrides vehicle.tech without modifying disk and fails closed on errors
- **WHEN** an `OverlayVfs` (`--mod-dir`) supplies a valid `truck2.tch` (full, vehicle-only, or scenery-only) over a read-only base game directory containing `vehicle.tech`, or supplies a malformed/empty `truck2.tch`
- **THEN** valid overlays load `.tch` entries in memory (falling back to `vehicle.tech` only for the omitted catalog half without writing to disk), while malformed or empty `.tch` files fail closed with `NativeHostError::Fatal` instead of silently falling back to `vehicle.tech`

### Requirement: Reset Map Reveal Flag on World Unload
`NativeWorldHost::unload_world` SHALL reset `ui_events.map_reveal` to `false` alongside `ui_events.map_roads_dirty` so activating `SLMAP`, `SLALLCHEATS`, or DevMenu map reveal cannot leak revealed hidden roads into a subsequent new game or loaded save.

#### Scenario: Starting a new game or loading a save after SLMAP restores hidden roads
- **WHEN** `host.ui_set_map_reveal(true)` is set during an active session and `host.unload_world()` (or successful `start_new_game` / `load_save`) executes
- **THEN** `host.env.ui_events.map_reveal` is `false` and undiscovered hidden roads remain hidden

### Requirement: Synchronize PassCar Role on Vehicle Swap
`NativeWorldHost::ui_swap_vehicle_with_driver` SHALL update `cop_kind_21880` on both the released previous vehicle and the newly claimed vehicle to match their new owning player's `kind` (resetting stale siren and pursuit timer/shot fields when the role changes) while preserving retail `PassCar` (`type_groups[1]..type_groups[2]`) step dispatch.

#### Scenario: Swapping vehicles updates cop_kind_21880 for both vehicles
- **WHEN** `ui_swap_vehicle_with_driver` swaps the local human player (`kind == 1`) with a parked or hired driver (`kind != 1`)
- **THEN** the newly claimed player vehicle has `cop_kind_21880 == 1`, the released vehicle's `cop_kind_21880` matches the target driver's `kind`, and any stale pursuit timer/shot/siren fields clear on role change

### Requirement: Multiplayer Map and Mode Initialization (`MENV`, `MTR`, `MTB`)
`NativeWorldHost` SHALL support starting multiplayer sessions for Ring (`0`, `MENV/`, `dr`, `scenario = 1`), Trial (`1`, `MTR/`, `tr`, `scenario = 2`), and Truckball (`2`, `MTB/`, `tb`, no `GAME.CNF`/`.way`/AI), loading `MTR/terrain0..2.raw` for all multiplayer modes and restoring singleplayer `"ENV/"` cleanly on subsequent singleplayer starts.

#### Scenario: Ring and Trial initialize AI and terrain from MENV and MTR
- **WHEN** `NativeWorldHost::start_multiplayer_game` starts a host or client in Ring (`0`) or Trial (`1`)
- **THEN** it initializes `AiWorld` from `"MENV/"` or `"MTR/"` with network flags (`3` host / `1` client), loads `MTR/terrain0..2.raw`, mounts `dr` or `tr`, and spawns the local player's chosen tractor and color.

#### Scenario: Truckball starts without AI and spawns player truck and host ball
- **WHEN** `NativeWorldHost::start_multiplayer_game` starts Truckball (`2`) on host (`slot = 0`) and client (`slot = 1`)
- **THEN** both skip `AiWorld`, mount `MTB/tb.b3d` at `room_tb_000`, spawn players at `(40*(slot%2)-20, 10*slot-40, 0)` with `yaw = ±1.5707963` and `vr_id = 100000 + slot`, and only the host creates the authoritative ball `anmobj0251000`.

### Requirement: King Enhanced Wire-Compatible World Replication
When multiplayer is active, `NativeWorldHost` SHALL pump `InetMessage` packets over `&mut dyn SessionTransport` at the configured send cadence (default `30 Hz`), replicating AI (`991`/`992`/`994`), host/guest `NetItem` lifecycles (`900`/`903`/`904`/death `0x2D`), `BlockSpace` pose (`+1`), room (`+2`), 24-byte velocity + angular velocity (`+3`), contact flags (`+4` `0x78`), `NetVehIn` (`+5`), start lights (`981` `0x78`), weather (`955`), and discrete events (`951`–`963`, `980/*` at `net_id + 3`).

#### Scenario: Host and client replicate vehicles, AI, start lights, and weather over loopback
- **WHEN** a host and client `NativeWorldHost` pair step frames while pumping packets through `openkor-net`
- **THEN** each side spawns the other's guest vehicle (`net_slave_372 = 1`) from `900`, updates its pose, room, velocity/spin, and `NetVehIn` wheel/steer/lamp state, synchronizes AI racers (`991`/`992`/`994`), replicates traffic light state (`981`), and syncs host weather (`955`).

#### Scenario: Singleplayer remains invariant when multiplayer is inactive
- **WHEN** `NativeWorldHost` runs singleplayer (`mp_sync` inactive)
- **THEN** zero network packets are emitted or processed and Oracle v2 (`14/14` `--suite deep`) passes unchanged.

### Requirement: Smooth Guest Pose Interpolation
`NativeWorldHost` SHALL interpolate incoming guest `NetItem` poses (`key + 1`) between network updates using `NetPoseTrack` (wrapping angular shortest-path blend, 5–250 ms duration, immediate snap above `20.0 m`) whenever `send_interval_ms > 0`.

#### Scenario: Remote vehicle pose lerps smoothly and snaps on teleport
- **WHEN** a guest vehicle receives two pose blocks `50 ms` apart within `20 m` and later receives a pose jump `> 20 m`
- **THEN** intermediate frames interpolate position and wrapped Euler angles smoothly between the two poses, and the `> 20 m` jump snaps immediately without sliding across the map.

### Requirement: Trial Checkpoints and Multiplayer Race Results
`NativeWorldHost` SHALL enforce Trial checkpoint rules (`2` checkpoints × `1` lap) alongside Ring (`4` checkpoints × `3` laps) and compute multiplayer race scoreboards via `build_net_race_results` (Ring/Trial sorted ascending by finish time `m:ss`; Truckball sorted descending by `$score`, win/loss determined by rank `0` name match).

#### Scenario: Trial completes after 2 checkpoints and ranks finishers ascending
- **WHEN** a player crosses Trial checkpoints `1` and `2` during an active race
- **THEN** the race finishes on checkpoint `2` (1 lap), clears the racing flag, and `build_net_race_results` orders finished racers ascending by time and reports win/loss for the local driver.

### Requirement: Truckball Goals, Scoring, Match End, and Free 911
In Truckball mode, the host SHALL track last vehicle contact on ball `anmobj0251000`, detect contact with the 9 `tb.b3d` gate triggers (`$50`/`$100`/`$200`/`$400`), broadcast `980/10` goal notifications, blink `tbLamp*Key` for `2.0 s`, emit `ovation1Sound`, respawn the ball at `+10 m` Z, credit the owning player via `953` (ending the match at `>= $1000` with `952(3)`), and provide free instant `911` recovery with full repair and full fuel.

#### Scenario: Ball goal credits scorer, blinks gate lamp, respawns ball, and ends match at $1000
- **WHEN** a player hits the Truckball into a `$400` gate (`s_g4` → `tbLamp3Key`) repeatedly until reaching `>= $1000`
- **THEN** the host broadcasts `980/10`, resets the ball `+10 m` above spawn with zero velocity, activates `tbLamp3Key` for `2.0 s`, triggers `ovation1Sound`, updates `953` scores on all peers, and signals end-of-match `952(3)` once `$1000` is reached.

#### Scenario: Truckball 911 recovery is free with full repair and fuel
- **WHEN** a player invokes `911` recovery during Truckball
- **THEN** no fee is deducted, the vehicle is restored to full health (`1.0`) and full fuel, and its pose is placed upright cleanly.

### Requirement: Step-Driven World Load Session for NewGame, LoadSave, and Multiplayer
`crates/openkor-world` SHALL expose a step-driven `WorldLoadSession` for `NewGame`, `LoadSave`, and `Multiplayer` (`Circuit`, `Trial`, `Truckball`) with typed `WorldLoadPhase` milestones, pre-validating `.pl1` saves before unloading active world state, capturing `reset_ms` once at load start, and sharing execution with synchronous start/load methods for bit-identical `NativeWorldHost` state.

#### Scenario: Stepped NewGame and LoadSave match synchronous methods bit-for-bit
- **WHEN** two identical `NativeWorldHost` instances execute `start_new_game` (default `TRUCK.INI` options), `start_new_game_with_options`, and `load_save` on a retail `.pl1` save via the synchronous method versus stepping `WorldLoadSession` to completion
- **THEN** `WorldLoadSession` yields distinct typed milestones (save read, optional AI road subdir reload, world config/modules, town route costs, AI spawn/restore, terrain/marine load, initial room load) without clobbering `TRUCK.INI` defaults when retail options are omitted, and produces bit-identical `NativeWorldHost` state and `OracleFrameSnapshot`s.

#### Scenario: Missing or corrupt `.pl1` save fails before unloading active world
- **WHEN** `WorldLoadSession` starts a `LoadSave` targeting a nonexistent profile or missing save slot while a world is already loaded
- **THEN** the initial save-read step returns a typed `NativeHostError` without calling `unload_world()` or corrupting the currently active world state.

#### Scenario: Multiplayer Circuit, Trial, and Truckball step through their mode-specific milestones
- **WHEN** `WorldLoadSession` runs for `Circuit` (`MENV/`), `Trial` (`MTR/`), and `Truckball` (`MTB/`)
- **THEN** `Circuit` and `Trial` include AI road-subdir reload when `ai_loaded_subdir` differs plus AI world startup, `Truckball` skips `GAME.CNF`/`AiWorld` steps and loads `MTB/` terrain and `room_tb_000`, and all three leave `start_lights` and weather clock held identically to `start_multiplayer_game`.

### Requirement: Multiplayer Guest Room Sync, Disconnect Cleanup, Spawn Cap, and Net Flag Parity
`NativeWorldHost` multiplayer synchronization SHALL reparent remote guest vehicles and respawned Truckball balls in `SceneGraph` on room changes, remove all guest items owned by a disconnecting peer, cap total spawned guest items (`64`), and enable `core.ai_drivers.net_game_1316` during multiplayer sessions (resetting `core.ai_drivers` on unload).

#### Scenario: Remote guest changing rooms remains visible and disappears on disconnect
- **WHEN** a remote peer spawns a guest vehicle (`MSG_ITEM_BIRTH`), sends a `NetItemRoomPayload` moving it to another room, and later disconnects (`TransportEvent::PlayerLeft`)
- **THEN** the guest's `SceneGraph` node is reparented into the new room on arrival and fully removed from the fleet and scene on peer disconnect

#### Scenario: Guest spawn flood is capped and multiplayer net flag is active
- **WHEN** a multiplayer session starts and peers send more than 64 distinct `MSG_ITEM_BIRTH` net IDs
- **THEN** `core.ai_drivers.net_game_1316` is `true` while in multiplayer (and `false` after `unload_world()`), and spawns beyond 64 guest items are rejected safely

### Requirement: Clean World Teardown, Safe Save Persistence, STO Tire Guard, and Bounded Headless Queues
`NativeWorldHost::unload_world` SHALL reset `env.game_state`, `pending_tree_swings`, `world.faders`, `core.ai_drivers`, `env.paused`, and `env.log`; `.pl1` saves SHALL create a new profile only on `VfsError::NotFound`; `.tr` replays SHALL use `write_atomic`; `ui_apply_service_transaction` SHALL reject simultaneous tire slots `9` and `10`; and unconsumed headless event/log queues SHALL remain bounded.

#### Scenario: Reloading and starting a new game leaves no residual session state
- **WHEN** a session loads a save with active handbrake/camera overrides, faders, and tree swings, then calls `unload_world()` and starts a New Game
- **THEN** the new game starts with default `Pl1GameState`, empty `pending_tree_swings`, empty `world.faders`, and cleared `env.log`

#### Scenario: Transient stat error does not overwrite an existing .pl1 profile
- **WHEN** `vfs.stat(profile_path)` fails with a non-`NotFound` I/O error during save
- **THEN** `NativeWorldHost` returns the I/O error without calling `Pl1Profile::create` over the existing file

### Requirement: Ring and Trial Race Finish Broadcast
When the local human player completes the final checkpoint and lap in multiplayer Ring (`MENV/`) or Trial (`MTR/`), `NativeWorldHost` SHALL mark the player's net state dirty, clear the racing flag (`0x4000`), and broadcast `992` (`MSG_PLAYER_STATE`) followed by `952` (`MSG_END_GAME`, phase `3`) in one ordered `InetMessage` so every peer receives the finish time and opens the scoreboard.

#### Scenario: Client finishing Trial notifies host and all peers
- **WHEN** a client finishes the final Trial checkpoint in a 3-player session
- **THEN** the host and other clients receive the finisher's `d800` time via `992`, receive `952` phase `3`, and transition to the multiplayer end-game state.

### Requirement: Multiplayer Wreck and Drown Recovery
While `mp_sync` is active, critical vehicle wear (`health > 0.9`) or water/out-of-world triggers (`ev 16`, `ev 3264`) SHALL recover the local player vehicle via free 911 recovery (`ui_call_911_recovery(false)`, falling back to upright recovery if unmoved or still submerged) instead of triggering `trirr.bne` or `UiEndGameKind::Wrecked`.

#### Scenario: Player driving into water during Trial recovers without Game Over
- **WHEN** a player's truck hits a water trigger (`ev 16`) or exceeds `0.9` wear during a multiplayer match
- **THEN** `play_trirr_movie` remains `false`, `pending_end_game` remains `None`, and the truck is repaired and recovered cleanly so multiplayer simulation continues uninterrupted.

### Requirement: Sender Ownership and Host Authority Enforcement
Incoming multiplayer blocks SHALL enforce sender ownership and host authority: guest `Pose`, `+2..+5`, `904`, `951` (with host-slot and uniqueness guards), `953` (Truckball non-negative sender slot), and `991`/`992` (capped at 64 players, pinning `dw712 = from` and `0x100`) MUST match the sender, while `954`, `955`, `981`, `994`, `952` phases `4`/`6`, `980/10` goals, and `900` Truckball ball (`vr_index` or `net_id`) MUST require `!is_host && from == HOST_PLAYER_ID`.

#### Scenario: Client cannot spoof host controls, Truckball ball/goals/scores, slots, or foreign player state
- **WHEN** a non-host peer sends `952(4)`, `954`, `994`, `951`/`953` for another slot, `900` squatting on `TRUCKBALL_BALL_VR_ID` or its `net_id`, `980/10` goal, a `Pose` for another peer's truck, or `991`/`992` claiming local `dw712`
- **THEN** the receiver rejects every unauthorized block and pins foreign `991`/`992` ownership to the sender without exiting to menu, restarting, hijacking the ball/slots/scores, or mutating another player's state.

### Requirement: Incoming MSG_ITEM_BASE Command Hardening
Incoming `MSG_ITEM_BASE (980)` commands SHALL reject unknown or zero `cmd_id` values and remote `kind == 12` (`SceneObj_PlaceByName`), allow only validated `kind == 1` collision impulses (finite bounded `hit_pt`, `hit_nrm`, `vel <= 100`, `spin <= 25`, length `>= 296`) on hosted items, require `owner_peer() == from` on guest items (`5` with finite `mass`/`inertia > 1.0`, `7`, `8`, `9`, `11`), and bounds-check `kind == 9` offsets before fatal guards.

#### Scenario: Malformed or unauthorized 980 commands cannot mutate local trucks or call on_fatal
- **WHEN** a remote peer sends `980` with `cmd_id == 0`, `kind == 12`, `kind == 1` containing `NaN`/non-finite floats, or `kind == 9` targeting the host's fuel or an out-of-range offset
- **THEN** the command is rejected without modifying any local vehicle/scene node or triggering `on_fatal`.

### Requirement: Mid-Match Peer Departure Cleanup and Normalized Truckball Winner Matching
On `TransportEvent::PlayerLeft`, `NativeWorldHost` SHALL remove the departed peer's foreign `AiWorld` player records without mutating `world_rng` via `go_idle`, blank their `lobby_nicknames[slot]`, and clear their ready flag; `build_net_race_results` SHALL normalize `local_driver_name` to `MAX_NICK_BYTES` CP1251 and skip empty nickname slots.

#### Scenario: Departed player is removed from AI scoreboard and lobby slot on disconnect
- **WHEN** a remote peer disconnects mid-match during Ring or Trial
- **THEN** their guest vehicle and foreign `AiWorld` player record are removed and their `lobby_nicknames` slot is cleared without disturbing singleplayer RNG behavior.

#### Scenario: Long driver nickname still wins Truckball
- **WHEN** a player with an 18-character nickname finishes first in Truckball where `RaceSetupRecord` truncated `lobby_nicknames` to 15 CP1251 bytes
- **THEN** `build_net_race_results` returns `MpMatchResult::Won` for that player.

### Requirement: Outbound Hazard and Effect Broadcasts
In multiplayer, local road-hazard state changes (`956` mine detonation `state = 2`, `961` spikes, `962` radar alarm/cooldown, `963` gas pumps) and throttled (`100 ms`) local scrape sparks (`957`) SHALL broadcast without echo loops; incoming `956(2)` SHALL spawn `MineExplosionVisualEvent`, incoming `962` (`> 0`) SHALL refresh `trigger_time`, and incoming `963` SHALL update `lit_mask` via `is_gate_reset = true`.

#### Scenario: Local mine detonation and gas pump sync without echo loop
- **WHEN** a peer locally detonates a road mine or triggers a gas pump/radar in multiplayer
- **THEN** it broadcasts the corresponding hazard state once, and receiving peers apply the state (spawning `MineExplosionVisualEvent` for `956(2)` and updating `lit_mask` for `963`) without re-broadcasting.

### Requirement: Lean Frame Sync, Batched Births and Deaths, and Shared Wheel Matrices
`append_hosted_items_to_frame_packet` SHALL skip sleeping stationary non-ball scenery props and emit `NetItemRoomPayload` (`+2`) on room change or 1 Hz refresh; vehicle spawns (`900`/`904`/`980/8`) and item deaths (`IntPair`/`904`) SHALL each batch into one `InetMessage`; and guest and local wheel matrices SHALL share `VehicleFleet::rebuild_wheel_mats`.

#### Scenario: Sleeping scenery props and unchanged rooms do not bloat 30 Hz frame packets
- **WHEN** a multiplayer station steps multiple 30 Hz ticks while a scenery prop is stationary and a vehicle remains in the same room
- **THEN** subsequent frame packets omit the stationary prop and suppress redundant room payloads until room change or the 1 Hz refresh interval.

### Requirement: Opt-In Collision Physics Patches Mode on `MoverFleet`
`openkor-world` SHALL expose a runtime-toggleable `collision_patches` flag on `MoverFleet` (default `false`, via `collision_patches()` and `set_collision_patches(bool)`). When `false`, every collision sweep, substep, bounce, and settle path SHALL execute the exact retail `v8.0` logic with zero drift.

#### Scenario: Default mode preserves exact retail parity
- **WHEN** a new `MoverFleet` is created with default settings (e.g., `openkor-headless` or `openkor-oracle`)
- **THEN** `fleet.collision_patches()` returns `false` and all vehicle sweeps, wall bounces, substep fallbacks, and settles follow the exact retail `v8.0` path.

#### Scenario: Runtime toggling switches patched behavior immediately
- **WHEN** the host toggles `fleet.set_collision_patches(true)` and later back to `false`
- **THEN** subsequent collision sweeps, substeps, wall bounces, and settles immediately apply or bypass the collision patches without requiring a world reload.

### Requirement: Convex Vehicle-to-Vehicle Hulls, Entry-Face Selection, and Corner Deflection
When `collision_patches` is `true`, vehicle-to-vehicle sweeps (`VehicleBody`/`ParkedCar` targets with `>= 6` `planes`, excluding tractor↔trailer pairs) SHALL clip segments against convex `planes` with world-space endpoints (catching both entering and corner-piercing segments), gate already-inside motion, and deflect outer front/rear corners laterally.

#### Scenario: Glancing overtake avoids concave rear-bar snag and deflects laterally
- **WHEN** a truck overtakes a passenger car with `collision_patches = true` and a hull vertex clips the outer `<= min(0.25, 0.35 * half_w)` corner of the opposing front/rear bumper
- **THEN** the sweep resolves against convex `planes` (ignoring decorative B3D taillight bars) and produces a horizontally deflected normal (up to `55°`) rather than a dead-stop head-on normal.

#### Scenario: Centered bumper collision and fast corner-piercing segment resolve cleanly
- **WHEN** a vehicle strikes the center of a bumper (`dist_to_side >= min(0.25, 0.35 * half_w)`), or a fast vertex starts and ends outside while clipping through a convex corner (`t_enter <= t_exit`)
- **THEN** centered impacts retain the exact head-on plane normal, and fast corner-piercing segments return a valid entry-face hit instead of tunneling through.

#### Scenario: Tractor-to-semitrailer coupling keeps retail B3D clearance
- **WHEN** a tractor approaches or couples to a semitrailer (`is_tractor` vs `is_trailer`) with `collision_patches = true`
- **THEN** the pair retains retail B3D `BodyLocalSegment` sweeps so the tractor fifth-wheel frame slides under the trailer nose without premature convex-box blocking.

#### Scenario: Already-inside sliding vertex does not trigger false floor/side hits
- **WHEN** a hull vertex starts inside a neighbor's expanded convex hull and moves tangentially (`along >= -max(0.05 * |seg|, 1e-4)`)
- **THEN** `body_segment_contact_patched` returns `None`, preventing false floor-normal or zero-progress sticking contacts.

### Requirement: Anti-Sticking Substep Projection, Safe Pose Commit, and Mass-Weighted Overlap Separation
When `collision_patches` is `true`, `MoverFleet` SHALL project remaining substep translation out of hit-mover normals, commit `mat1792` (`step_room`) on mover-contact substep exhaustion, apply wall-checked horizontal mass-weighted overlap push-out before `settle_body`, suppress `RestPose` rollback on lateral mover contacts or overlap shifts, and sync shifted poses to `CabFleet`.

#### Scenario: Side-by-side vehicles separate cleanly without freezing
- **WHEN** two awake trucks rub side-by-side with `collision_patches = true` and exhaust substeps or slow near rest
- **THEN** remaining step translation slides tangentially past the neighbor, `end_leg` preserves `mat1792`, `settle_body` skips `RestPose` rollback (both on lateral mover contacts and whenever overlap push-out shifted the body), and horizontal push-out (`slop = 0.01 m`, `fraction = 0.25`, `max_speed = 1.5 m/s * dt`) gently separates the hulls without altering velocity or kicking suspension.

#### Scenario: Mass-weighted separation pushes lighter vehicle further and respects static walls
- **WHEN** a heavy truck overlaps a lighter awake car with `collision_patches = true`
- **THEN** the mutual share uses `inv_m_self / (inv_m_self + inv_m_other)` clamped to `[0.15, 0.85]` (or `1.0` against resting/parked movers), and any shift whose swept hull hits a static wall is cancelled.

#### Scenario: Coupled tractor-trailer separates from third-party traffic without self-pushing
- **WHEN** a coupled tractor-trailer (`attached_body = Some(...)`) overlaps an unrelated traffic vehicle with `collision_patches = true`
- **THEN** overlap separation skips the `attached_body` partner while still horizontally pushing the rig out of the third-party vehicle and syncing the shifted pose to `CabFleet` even when `flags_892 == 0`.

### Requirement: Anti-Catapult Lateral Wall Response, Wheel-Point Support Filter, and Vertical-Wall Friction
When `collision_patches` is `true`, wheeled vehicles on suspension SHALL apply lateral static-wall smooth bounce impacts (`|n.z| <= 0.6`, `|n · right| > |n · front|`) at center-of-mass height, ignore upward road-support hits (`n · body_up > 0.5`) on wheel-mount hull points (`first_vals == 3`), and use vertical-wall friction `μ = 0.35` (`|n.z| < 0.5`).

#### Scenario: Scraping a guardrail slides smoothly without upward catapult
- **WHEN** a wheeled truck scrapes its side along a vertical guardrail (`|n.z| < 0.5`) with `collision_patches = true`
- **THEN** the bounce applies at COM height, wheel-hull points (`first_vals == 3`) ignore upward asphalt support hits under body roll (still allowing lateral `HullSceneFallback` wall hits), and tangential wall friction uses `μ = 0.35` so the truck slides along the rail without launching skyward or halting abruptly.

#### Scenario: Ground and overturned roof contacts retain retail friction and pitch
- **WHEN** a vehicle hits the ground or slides on its roof (`|n.z| >= 0.5`), or hits a wall head-on (`|n · front| >= |n · right|`), with `collision_patches = true`
- **THEN** `point_bounce_friction` retains retail `μ = 2.0` on `|n.z| >= 0.5` surfaces and head-on wall impacts preserve the true impact height and longitudinal pitch.

### Requirement: Deterministic VFS Discovery, Physics Synthesis, and `CarModelRuntime` Generation
`openkor-world` SHALL deterministically scan `vehicles/*/vehicle.ini` via `Vfs` (`BTreeMap` by lowercase `<id>`, `active_count < 1000`), synthesize `CarTypeRecord` physics (from `inherit`, scaled torque/speed/gears, `.glb` wheel/axle suspension, 8-corner `pts_a` / 6-plane AABB hull, `Hitch`, `Cam_Driver`, `MirrorL/R`, `Lamp_*`) and `CarModelRuntime` (`IDENTITY` frame, `wheel_frames_272`, `has_cluster_984[0..6]`) for appended mods while keeping retail overrides `Classic`-safe.

#### Scenario: Appended and overridden mod vehicles boot with valid wheel hubs, collision planes, and paint slots
- **WHEN** a VFS overlay mounts `vehicles/kamaz_custom/` (`inherit = Zil`, 6 symmetric wheels, 3 paint presets) and `vehicles/zil/` (override) atop retail `vehicle.tech`
- **THEN** retail indices `0..retail_count` and `type_groups[1..=7]` stay untouched, `kamaz_custom` appends at `retail_count` with synthesized `CarModelRuntime` (`wheel_frames_272`, `has_cluster_984[0..3] = true`), valid 6-wheel suspension and 6 AABB collision planes, `zil` preserves `Classic`-safe retail wheel frames, and invalid/asymmetric packs are skipped with warnings

### Requirement: Category-Safe Classification Across Appended Mod Vehicles
`CarTypeCatalog` SHALL keep retail `type_groups[1..=7]` unchanged (`type_groups[0]` updated to total count), expose `category_of(car_type: i32) -> Option<i32>` using `type_groups[1..=7]` for retail `0..type_groups[7]` and `rec.category` for appended mods (`>= type_groups[7]`), and route all runtime class checks (`car_type_class`, `cab/lifecycle`, `cab/drivetrain`, `DmCatalog`, `env`, `vehicle/setup`, `ui_hooks`, HUD, mirrors) through `category_of`.

#### Scenario: Appended tractor and passenger car classify accurately without breaking retail or synthetic tests
- **WHEN** an appended `tractor` and an appended `car` are registered at `>= type_groups[7]`
- **THEN** `category_of` returns `2` for the tractor (never helicopter `5`; eligible for semi-trailer hitching and excluded from F4 car swap) and `0` for the car (passenger F3 HUD and car mirrors), while all retail and synthetic `type_groups` tests stay bit-exact

### Requirement: Dynamic CB Radio, Dealer, `F11`, and `ai_traffic` Gating
`openkor-world` and `openkor-ai` SHALL register mod `VehicleDescr` entries with explicit `is_mod_buyable` and `allow_ai_traffic` flags (re-registered after every `AiWorld::initialize`, cloning `trailer_indices` for tractors, rebuilding `CatalogAiCache` after catalog boot), allowing `buyable = true` mods in `F11` and CB Radio ordering at any dealer without perturbing `world_rng` when `ai_traffic = false`.

#### Scenario: Buyable mod vehicle is orderable via CB Radio in new and loaded saves without perturbing AI RNG
- **WHEN** a mod tractor sets `buyable = true` and `ai_traffic = false` and `AiWorld::initialize` runs across SP/MP transitions
- **THEN** it remains orderable at legal dealers and mafia via CB Radio with accurate price/power/payload/color count and trailer compatibility, appears in `DmCatalog` (`F11`), and never spawns in AI traffic or shifts `world_rng`

### Requirement: Conditional CFBF `OKOR_VEH` Save-Slot Remapping and Safe Fallback
`pl1_save` and `NativeWorldHost` SHALL write an optional CFBF stream `OKOR_VEH` (`[CAR_TYPES]` and `[VEHICLE_DESCRS]`) inside a `.pl1` save slot only when the save references mod vehicles, remapping `ANM` `type_and_variant` and all `XAI` `TotlStream` subchunks (`Pveh`, `Sveh`, `PresentSubchunk::Vhcl`, both `vehicle_a` and `vehicle_b`) by `vehicle_id` on load and falling back safely to `inherit` (with `sub_variant` reset) if a mod is removed, keeping vanilla `.pl1` saves byte-identical.

#### Scenario: Reordered or removed vehicle mods remap parked, ordered, and player vehicles safely
- **WHEN** a session with a player-owned and a dealer-ordered mod vehicle saves to `.pl1`, then reloads once with another mod inserted alphabetically ahead of it and once with the mod unmounted, alongside a vanilla save
- **THEN** the vanilla `.pl1` omits `OKOR_VEH` byte-identically, the reordered load remaps both player and `PresentSubchunk::Vhcl` vehicles cleanly, and the unmounted load substitutes `inherit` with valid `sub_variant = 0` and a non-fatal warning

### Requirement: Presentation-Only World Achievement Signal Queue and Tanker Ignition Bridge
`crates/openkor-world` SHALL buffer presentation-only `WorldAchievementSignal` entries in a bounded `VecDeque` (max 256) on `NativeHostEnv`, forwarding `AiAchievementSignal` across all three `AiHost` adapters (gating `RaceWon` on singleplayer `net_game_mode == 0`) and recording initial `fuel_flag == 3` tanker ignitions via `VehicleHost`, with zero effect on physics, RNG, headless scenarios, or `.pl1`/`.tr` formats.

#### Scenario: Tanker ignition emits a signal only for fuel-tanker vehicles on initial ignition
- **WHEN** a vehicle with `fuel_flag == 3` (`kTrailerTypeTank`) transitions its fire effect state from `0` to burning across any of the three ignition paths while a non-tanker semitrailer (`category == 3`, `fuel_flag != 3`) also ignites
- **THEN** `drain_achievement_signals` yields a `TankerIgnited` signal only for the `fuel_flag == 3` vehicle on its initial `0 -> 1` transition and never mutates simulation RNG or physics outputs.

#### Scenario: All AI bridges, bounded overflow, and reset preserve headless Oracle invariance
- **WHEN** `NativeHostEnv` receives signals through `TruckAiHost`, `BorrowedNativeAiHost`, or `SplitNativeAiHost`, overflows past 256 undrained entries in headless mode, or resets a session
- **THEN** all three bridges forward signals consistently, `RaceWon` gates on `net_game_mode == 0`, overflow evicts the oldest entry in O(1) memory, reset clears the queue, and simulation snapshots remain bit-exact identical.
