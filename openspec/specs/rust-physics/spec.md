# rust-physics Specification

## Purpose

Headless pure-Rust physics domain crate (`crates/openkor-physics`) providing deterministic vehicle drivetrain/gearbox curves, vehicle engine/hitch state transitions, fifth-wheel hitch constraint solving, and police helicopter autopilot stepping across Windows, Linux, macOS, and Android.

## Requirements

### Requirement: Headless Pure-Rust Crate Invariants
`crates/openkor-physics` SHALL declare `#![forbid(unsafe_code)]`, depend exclusively on `openkor-math` (no UI, GPU, audio, FFI, or external crates), avoid `HashMap`/`HashSet` and stdout/stderr printing, and contain zero legacy decompiled identifiers.

#### Scenario: Workspace safety and layering audit passes
- **WHEN** `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `python tools/rust_audit.py` run
- **THEN** `openkor-physics` compiles cleanly with `#![forbid(unsafe_code)]`, zero warnings, and zero audit violations.

### Requirement: Drivetrain Curve and Gear Selection Parity
`openkor-physics` SHALL implement all 11 drivetrain functions (`rolling_factor`, `engine_brake`, `engine_torque`, `throttle_torque`, `wheel_force`, `resistance`, `top_speed_in_gear`, `best_gear`, `cruise_gear`, `top_speed_ratio`, `cruise_ratio`) matching `src/truck/drivetrain.cpp` and, using `openkor_math::safe_sqrt` in both `engine_brake` and `engine_torque`, safe bounds checking on gears, non-hanging guards on non-finite/non-positive `torque_rpm`, and exact untouched-output semantics.

#### Scenario: Differential parity across retail, edge-case, and NaN inputs
- **WHEN** all 11 drivetrain functions run via delegated `src/truck/drivetrain.cpp` and directly in Rust on retail specs, zero/out-of-range gears, `NaN` inputs, and non-positive speeds
- **THEN** return values and outputs match C++ parity, `Car_CruiseGear` leaves `*gear` untouched on entry validation failure and sets `0` on search failure, `Car_TopSpeedRatio`/`Car_CruiseRatio` leave `*inverse` untouched and skip decrementing `*gear` when `v <= 0`, and non-finite `torque_rpm` returns `(0, 0)` without hanging.

### Requirement: Vehicle Engine Sync and Hitch State Transition Parity
`openkor-physics` SHALL implement `Car_CopyToTowed`, `Car_558930`, `Car_55ed50`, `Vehicle_Attach55ec70`, and `Vehicle_FindTaker` with fine-grained host callbacks preserving exact field writes, full 64-bit `i21892`/`i21884` width, validation return codes (`1, 2, 3, 4, 8, 0`), and side-effect ordering without clobbering fields mutated by `Engine_4eec20` or `Car_CountType`.

#### Scenario: Towed sync, attach/unhitch ordering, and taker selection parity
- **WHEN** `Car_CopyToTowed`, `Car_558930`, `Car_55ed50`, `Vehicle_Attach55ec70`, and `Vehicle_FindTaker` execute through `src/truck/vehicle_engine.cpp`→`openkor_ffi` delegation with mocked vehicle state and candidate lists
- **THEN** null `towed21880` returns without dereferencing `engine21600`, `i21892 != 0` (including high-32-bit values) zeroes `gear22` and `ctrl16`, `Engine_4eec20` writes to `f10000`/`s10006` survive `Car_558930`, `Car_CountType` runs before zeroing `i10000..i21884`, and `Vehicle_FindTaker` returns `1, 2, 3, 4, 8`, last failed `Trailer_HitchCheck` code, or `0` after upright/hitch dispatch.

### Requirement: FFI Boundary Safety and Oracle v2 Determinism
`crates/legacy-ffi` SHALL expose non-unwinding `extern "C"` exports using `#[repr(C)]` PODs (integer flags, no `bool` fields) and `Option<unsafe extern "C" fn(...)>` callback slots validated non-null before use, verified by paired Rust `size_of`/`offset_of!` tests, C++ `static_assert` checks, and `3/3` Oracle v2 plus `.pl1` save round-trip parity.

#### Scenario: Headless Oracle v2 and cross-architecture save round-trip pass
- **WHEN** `tools/run_scenarios.py` runs `menu_idle`, `short_drive`, and `ai_traffic` on `king_rev_arm64.exe` and `king_rev_x64.exe` plus the `arm64`→`x64` `.pl1` round-trip
- **THEN** all three Oracle v2 scenarios pass within `tests/oracle/tolerances.json`, the save round-trip succeeds, and no `crash.txt` is produced.

### Requirement: Fifth-Wheel Hitch Constraint Solver Parity
`openkor-physics` SHALL execute the full fifth-wheel hitch constraint solver loop (`Hitch_Solve`) in `#![forbid(unsafe_code)]` Rust over a host callback trait, preserving anchor transforms, spring/damping/arm-projection forces, articulation limit and yaw-spin damping torques, pull-in mid-loop 64-bit `i21892` snap, detached push-off, dynamic `i13124` queries, slot write asymmetry (`10244`-only on pull-in/detached), exact joint dispatch, and in-place trailer alignment.

#### Scenario: Golden parity suites H1 through H8 and edge regressions pass
- **WHEN** `test_hitch_copter` executes `TestHitchSolve` and `TestHitchParity` (`H1`..`H8`) plus pull-in slot non-clobber and dynamic `i13124` regressions via `src/truck/hitch_solver.cpp`→`openkor_ffi` delegation
- **THEN** all return codes, contact/push slot writes, mid-loop `i21892` transitions, integration counts, and exact joint solver outputs match frozen golden expectations with zero clobbering of untouched slots.

### Requirement: Police Helicopter Autopilot Step Parity
`openkor-physics` SHALL execute the police helicopter flight and obstacle-avoidance autopilot (`Copter_Step`) in `#![forbid(unsafe_code)]` Rust over a host callback trait, flushing `f3212..f3228` before `Copter_SideDrift`, using a cross-OS 15-bit `0..=32767` `rand_i32` contract, preserving 4-pass ground probing, yaw PID + wobble, NaN-safe slope/arc selection, bounded side-tagged `sim_turn` loops, sticky recovery, and altitude-hold PID.

#### Scenario: Golden parity suites C1 through C9 and live damping flush pass
- **WHEN** `crates/openkor-physics` executes golden parity suites `C1`..`C9`, live `f3216`/`f3228` flush, `& 1` query bitmasking, end-to-end true `slopeRatio = NaN` climb, side-tagged fatal termination checks, and bounded `sim_turn` (`dw <= 0`, non-finite, `f32` stagnation, `step > max_steps`) unit tests directly in pure Rust, and `openkor-world::TruckWorld` drives live helicopters through `step_copter`
- **THEN** all outputs, full 64-bit `i96`/`i3480` query parameters, `& 1` hit masks, read-modify-write fields, and NaN branches match frozen golden expectations and `Copter_SideDrift` observes freshly written `f3216` and `f3228`.

### Requirement: Vehicle Setup Wear Ramps, Settings, and Pure Drivetrain Parity
`crates/openkor-physics` SHALL provide a `#[repr(C)]` 20-byte `WearRamp` POD matching `CabWearRamp` and pure `vehicle_setup.rs` parity with `vehicle_setup.cpp`/: `wear_ramp_set`/`set_raw`/`step`, `wheel_advance_ramps`, `wheel_step_level`, `control_move` (gear `3..11` cap), `car_min_wear_factor`, `car_wheel_speed`, `car_drive_force`, `car_engine_brake_torque`, `car_calc_throttle_cap`, and `car_tach_target`.

#### Scenario: Wear ramps, wheel/drive/brake/throttle math, and tach targets match retail
- **WHEN** `wear_ramp_set`/`set_raw`/`step`, `wheel_advance_ramps` (positive/zero/negative sign), `wheel_step_level` (zero amount/rate, negative frac, notch clamping, `x <= 0` `v > 0` clamp), `control_move` (positive/negative amount, gear `3..11` cap leaving `*amount` unzeroed), `car_min_wear_factor` (4-wheel vs 6-wheel weights, `f32` loop vs `f64` final), `car_wheel_speed` (neutral `gear == 1` -> `0`, 0 driven -> `0`, 5% min clamp), `car_drive_force`, `car_engine_brake_torque`, `car_calc_throttle_cap` (`gear == 0/1/2`, `NaN`, `0.9_f32` clamp), and `car_tach_target` run
- **THEN** all ramp mutations, return codes, and floating-point outputs match `src/truck/vehicle_setup.cpp` bit-for-bit without out-of-bounds panics

### Requirement: Axle Flatness, Ground Normal, Water Buoyancy, Rolling Drag, and Tuning Defaults Parity
`crates/openkor-physics` SHALL implement `car_axle_flat` (`< 4` wheels -> `1`, `k > 3` -> `0`, exact dot/plane tolerances), `body_ground_normal` (4 triangle cross-product variants + fallback gates), `body_in_water` (buoyancy, deep-cab flag, velocity/spin damping), `wheel_water_drag_force` + `wheel_roll_drag` (kinds `1..=13`, `Wr_Limit`, spike puncture timer, rut push), and both default tuning tables (`apply_tuning_defaults_26`, `apply_tuning_defaults_78`).

#### Scenario: Suspension, water buoyancy, rolling/water drag, and tuning tables match retail
- **WHEN** `car_axle_flat`, `body_ground_normal` (all 4 wheel-touch combinations, `need=0/1`, `i2232`), `body_in_water` (above/below water, deep player cab `> 3.0`), `wheel_roll_drag` (kinds `1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13`, rut vs airborne, water height param present vs absent, spike puncture trigger, flat-tyre drag), and both tuning default tables execute
- **THEN** computed normals, buoyancy/damping vectors, drag forces, puncture timestamps, and exact bit-patterns of all 26 and 78 tuning slots match `src/truck/vehicle_setup.cpp`

### Requirement: Stage 4b-2b Vehicle Setup FFI Bridge and C++ Cutover
`crates/legacy-ffi` SHALL expose minimal non-unwinding `extern "C"` exports for `openkor_physics::vehicle_setup` (`#[repr(C)]` PODs, no `bool`/`rand`/`srand`, zero host callbacks, paired Rust `size_of`/`offset_of!` and C++ `static_assert`s, indexed `ptr::write` for tuning tables, zero zero-caller exports); `src/truck/vehicle_setup.cpp` SHALL cut over cleanly with replaced logic deleted while keeping header-only `Wheel_WaterDragForce` for `test_phase7b_pointers` and 100% Oracle v2 parity.

#### Scenario: Vehicle setup cutover passes differential CTest, 4x 64-bit builds, and 3-platform Oracle v2
- **WHEN** `test_physics` (including new `vehicle_setup` differential cases) and all `ctest` suites run across `ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, and WSL2 `linux-arm64`, followed by sequential 3-platform Oracle v2 (`3/3` replays, `full_gauntlet (x2)`, `arm64 -> x64` `.pl1` round-trip)
- **THEN** all unit, FFI layout, differential, and Oracle v2 checks pass with zero diffs, zero zero-caller FFI exports, zero `rust_audit` violations, and no `crash.txt` or `hang.txt`

### Requirement: Control Ramp, Load Distribution, and Chassis Kinematics Parity
`crates/openkor-physics` SHALL provide `#[repr(C)]` 52-byte `ControlRamp` (matching `CabRamp52`) and pure `vehicle_physics.rs` parity (depending only on `openkor-math`) for ramp operations, `wheels_load_shares`, `body_set_load`, `body_set_mass`, `body_is_tipped`, `steering_update`, `body_steer_angle`, `wheels_min_grip`, `body_update_grip`, `body_frame_terms`, `body_slope_lean`, `body_spin_axis`, `body_step_vectors`, `body_integrate`, `wheels_on_plane`, `wheels_step_frames`, and `wheel_segment_contact`.

#### Scenario: Control ramps, load shares, steering, and wheel kinematics match retail
- **WHEN** `ControlRamp` methods (rising/falling/degenerate ranges, `NaN`/clamp bounds), `wheels_load_shares` (`n < 3` error, `n = 3..=6` fixed ratios, `n > 6` moments), `body_set_load`/`body_set_mass`, `body_is_tipped`, `steering_update`, `body_steer_angle`, `wheels_min_grip`, `body_update_grip`, `body_frame_terms`, `body_slope_lean`, `body_spin_axis`, `body_step_vectors`, `body_integrate`, `wheels_on_plane`, `wheels_step_frames` (`mode <= 1` vs `> 1`), and `wheel_segment_contact` execute
- **THEN** all outputs, edge-case guards, and `f32`/`f64` rounding match `src/truck/vehicle_physics.cpp` and with zero `unsafe` code and zero `openkor-world` dependency.

### Requirement: Tyre Forces, Drive/Brake Limiting, Wheel Frame Spin, and Pedal Control Parity
`crates/openkor-physics` SHALL implement `tyre_grip` (internal curves `0..=7`), `wheels_drive_forces`, `tyre_forces`, `wheels_force_torque`, `body_limit_change`, `wheels_frame_spin` (integrating `wheels_drive_forces`, local `angle_f2pi` error reporting, and brake/engine ramps), and `car_pedal_step` (returning updated `pd67484c`, pedal/cruise/reverse state) matching `src/truck/vehicle_physics.cpp` and.

#### Scenario: Tyre curves, force/torque sums, limit cuts, spin wrap, and pedal easing match retail
- **WHEN** `tyre_grip` (curves `0..=7`), `wheels_drive_forces`, `tyre_forces` (`i10088 == 0/1`, 6/8-wheel halves, slip clamping), `wheels_force_torque` (`i10088 == 0/1`), `body_limit_change` (zero-impulse reset, linear/angular cuts), `wheels_frame_spin` (airborne driven/free, grounded cap `> 8*pi`, out-of-range angle error, locked wheels, brake ramp drain), and `car_pedal_step` (cruise, handbrake `b9985`, throttle/brake push, reverse transitions) run
- **THEN** all force/torque vectors, slip flags, wheel spins/angles, ramp positions, and pedal states match retail parity bit-for-bit.

### Requirement: Cab Impact, Wheel Surface Response, and Gearbox Drive Step Parity
`crates/openkor-physics::vehicle_setup` SHALL implement `cab_hit`, `wheel_surface`, and `car_drive_step` using `drivetrain`, `vehicle_setup`, `ControlRamp`, cross-OS 15-bit `rand_i32` (`0..=32767`), and a 2-callback `DriveStepHost` trait for RPM (`hist6992`) and drive-force (`hist6960`) history filtering.

#### Scenario: Cab hits, wheel surface kinds, and automatic/manual drive step match retail
- **WHEN** `cab_hit` (side/front/underbody hits, deterministic 15-bit `rand_i32` roll sequence, ramp 0 drain on level 2/3), `wheel_surface` (material kinds `1..=13`, patch override `13`, kind `8` gravel contact payload, slip marks, shake clamping, weather/mode grip scaling), and `car_drive_step` (engine off, idle/stalled, manual vs automatic gear selection, shift timer interpolation/completion, fuel ramp drain, clutch states `0/1/2/3`) execute
- **THEN** all wear/control ramps, surface grip/roughness/shake outputs, contact payloads, gear/shift/clutch transitions, and history-filter calls match `src/truck/vehicle_setup.cpp` and.

### Requirement: Stage 4b-3b Vehicle Physics FFI Bridge and C++ Cutover
`crates/legacy-ffi` SHALL expose minimal non-unwinding `extern "C"` exports in `vehicle_physics.rs` + `openkor_ffi.h` (`#[repr(C)]` PODs, no `bool`/`rand`/`srand`, `ptr::write` outputs, validated callbacks, paired layout checks, zero zero-caller exports); `vehicle_physics.cpp` and `vehicle_setup.cpp` SHALL cut over cleanly with superseded math deleted, preserving header-only `Wheel_WaterDragForce` and Oracle v2 parity.

#### Scenario: Cutover passes differential CTest, 4x 64-bit builds, and 3-platform Oracle v2
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `python tools/rust_audit.py`, 4x 64-bit `ctest` (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`), and sequential 3-platform Oracle v2 (`3/3` replays, `full_gauntlet (x2)`, `arm64 -> x64` `.pl1` round-trip) run
- **THEN** all unit, layout, differential, and Oracle v2 checks pass with zero diffs, zero zero-caller FFI exports, zero `rust_audit` violations, and no `crash.txt` or `hang.txt`.

### Requirement: Rigid-Body Contact Impulse Solvers Parity
`crates/openkor-physics::vehicle_physics` SHALL implement `body_moving_point_impulse` (..) and `body_fixed_point_impulse` (.., with internal 4x4 `DMat4` matching `DMat_Determinant`/`DMat_Cofactor` `f32`-minor rounding), returning explicit diagnostic bitmasks/scalars instead of calling C++ `World_Fatal`/`Frame_Report` directly, while preserving rim-slide, `LI(292)=0`, `L(804)==0` fall-through, pre-soften `raw_w`, and `Vec3_Soften`.

#### Scenario: Moving-point and fixed-point impulses match retail across rim, quadratic, fall-through, and diagnostic paths
- **WHEN** `body_moving_point_impulse` (separating, rim-slide, non-positive inertia early return, out-of-range ratio + energy-ratio diagnostic bitmask, normal push-out, `outP == pc` / `outV == vc` aliasing) and `body_fixed_point_impulse` (`L(804) == 0` fall-through reporting `arm_zero`, collinear normal fallback axes, 4x4 solve, spin friction clamp, and pre-soften `raw_w` + `w_out_of_box`) execute
- **THEN** resulting linear/angular velocities, `Vec3_Soften` outputs, diagnostic bitmasks/scalars, and C++ `Frame_Report`/`World_Fatal` dispatch match `src/truck/vehicle_physics.cpp` and bit-for-bit without reading uninitialized memory.

### Requirement: Chassis Frame Preparation, Integration, End-Steps, and Next-Frame Parity
`crates/openkor-physics::vehicle_physics` SHALL implement `body_reset_motion`, `body_axis_restart`, `body_prepare_steps`, `body_frame_integrate` ( core), `body_end_steps` (`Body_EndSteps`..), and `body_next_frame` (..) in `#![forbid(unsafe_code)]` Rust using only `openkor-math`, preserving exact `f32`/`f64` rounding, `safe_acos`/`angle_f2pi` guards, and conditional output writes (`write_vel_64`, `bad_angle`).

#### Scenario: Frame prepare, integrate, end-steps, axis-restart, and next-frame match retail
- **WHEN** `body_reset_motion`, `body_axis_restart` (preserving untouched grip flags for `n < 4`), `body_prepare_steps` (`f64` `frame_time`, `full=0/1`, 2/4-wheel overrides, untouched `f3524`/`f9240`), `body_frame_integrate` (`0..=5` contacts/pushes + input `v9060`), `body_end_steps` (`frame_dt_9500` vs `game_frame_time`, `bad_angle` status, `!keep` upright easing), and `body_next_frame` (`write_vel_64`, 7 support cases, free-flight easing) execute
- **THEN** all output matrices, inverse frames, velocities, accelerations, wheel contacts, and load shares match `src/truck/vehicle_physics.cpp` and.

### Requirement: Suspension and Contact Sub-Step Integrator Parity
`crates/openkor-physics::vehicle_physics` SHALL implement callback-free `body_sub_step` (`Body_SubStep`..) composing `wheels_step_frames`, `body_slope_lean`, `tyre_forces`, `wheels_drive_forces`, `wheel_roll_drag`, `wheels_force_torque`, `body_limit_change`, `body_reset_motion`, `wheel_segment_contact`, `body_moving_point_impulse`, and `body_integrate`, preserving `hit == 0` wheel normal retention, unconditional hang `f9244 = f8092`, `i16204` tri-state, and diagnostic flags.

#### Scenario: Multi-substep suspension, bump-stop impulse, damper, and body contact resolution match retail
- **WHEN** `body_sub_step` executes on `step_idx == 1` and `step_idx > 1` with `Wheel_SegmentContact` hit vs `hit == 0` (retaining `out.normal`), `Body_ResetMotion` zeroing `v3216` mid-step, full `Wheel_RollDrag` puncture updates, bump-stop impulses (`i15336`/`i15368`/`i15372`), hang droop (`i10092`/`i16204` + reset), body contacts/pushes (`0..=5`) with anti-pullback clamping, and frozen vs active integration
- **THEN** all wheel travel/force/slip states, frame transforms, body momenta, puncture flags, XY `World_CheckPoint` / impulse diagnostic flags, and remaining-step return values match `src/truck/vehicle_physics.cpp` and.

### Requirement: Slide-Move and Ground-Contact Placement Parity
`crates/openkor-physics::vehicle_setup` SHALL implement `body_slide_move` (1-callback `SlideMoveHost` without raw pointers), `wheels_find_ground` (1-callback `WheelsGroundHost` calling `body_in_water`, `car_find_parts`, and `body_ground_normal` in Rust), and `car_place_on_ground` (2-callback `PlaceOnGroundHost` calling `car_axle_flat` and `body_ground_normal` in Rust), preserving sticky `i15444`, mid-loop flush, `R[i] == 2`, and `i2236`/`i2244`.

#### Scenario: Slide-move casts, ground probing, and multi-wheel ground placement match retail
- **WHEN** `body_slide_move` (0/1/2/3 hits reusing `SceQuery208`, sticky `i15444` on null hit room, `update_room_244`), `wheels_find_ground` (hit/miss/over-travel, mid-loop `i15444` partial flush returning `0` vs `w6564 + n`, `car_find_parts` refreshing `i2232` before `body_ground_normal`, 4-wheel vs 6-wheel flags), and `car_place_on_ground` (pre-probe reset preservation, `R[i] == 2`, `i2236`/`i2244` preservation, extreme hubs, plane projection, 3-wheel special range) execute
- **THEN** all resulting wheel hubs, springs, loads, axle flags, normals, inverse matrices, and host call sequences match `src/truck/vehicle_setup.cpp` and.

### Requirement: Stage 4b-4a Chassis and Contacts FFI Cutover
`crates/legacy-ffi` SHALL expose minimal non-unwinding `extern "C"` exports for the 12 Stage 4b-4a functions (`#[repr(C)]` PODs, no `bool`/`rand`/`srand`, `ptr::write` outputs, validated callbacks, paired Rust `size_of`/`offset_of!` + C++ `static_assert`s, zero zero-caller exports); `vehicle_physics.cpp` and `vehicle_setup.cpp` SHALL cut over cleanly with replaced logic and dead `Body_ContactImpulseB` deleted while preserving `Wheel_WaterDragForce` and Oracle v2 parity.

#### Scenario: Cutover passes differential CTest, 4x 64-bit builds, and 3-platform Oracle v2
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `python tools/rust_audit.py`, 4x 64-bit `ctest` (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`), and sequential 3-platform Oracle v2 (`3/3` replays, `full_gauntlet x2`, `arm64 -> x64` `.pl1` round-trip) run
- **THEN** all unit, layout, differential, and Oracle v2 checks pass with zero diffs, zero zero-caller FFI exports, zero `rust_audit` violations, and no `crash.txt` or `hang.txt`.

### Requirement: Police Helicopter Circle Geometry, Tilt, Drift, and Flight Kinematics Parity
`crates/openkor-physics::copter_controller` SHALL implement `copter_circle_touch`, `copter_plane_circle`, `copter_tilt`, `copter_side_drift`, `copter_update_axes` (84-byte `CopterAxesState`), `copter_flight_step`, `copter_set_state`, `copter_update_lights`, `copter_update_warning`, `turret_fire`, and two-phase `Bullet_Fly` car-hit math in `#![forbid(unsafe_code)]` Rust using only `openkor-math`, returning explicit diagnostics instead of calling `World_Fatal`.

#### Scenario: Circle intersection, drift stopping, flight integration, lights, and two-phase turret/bullet math match retail
- **WHEN** `copter_circle_touch` (both `|n.y| < |n.x|` branches, miss, off-circle radius diagnostic), `copter_plane_circle` (bad axis diagnostic, tiny/NaN `r`), `copter_tilt` (speed shrink, NaN/unordered clamps), `copter_side_drift` (`dt = frame_time * 3.0`, 1000-step overflow diagnostic, restored `f128`), `copter_update_axes`, `copter_flight_step` (`i3488` reversal, clamps, slip rotation, damping, roll decay), `copter_set_state`, `copter_update_lights`, `copter_update_warning`, `turret_fire`, and two-phase `Bullet_Fly` car-hit math run
- **THEN** all resulting poses, velocities, spins, diagnostics, light/gun selectors, and post-vcall bullet impulses/scrape/flasher decisions match `src/truck/helicopter.cpp` and bit-for-bit without panicking on degenerate inputs.

### Requirement: Police Helicopter Route Stack Parity
`crates/openkor-physics::copter_controller` SHALL provide a `#[repr(C)]` 3,004-byte `RouteStack` POD (`items: [i16; 1000]`, `flags: [u8; 1000]`, `top: i32`) implementing `reset`, `init`, `peek`, `below`, `pop`, `push`, `push_pair`, `swap_top`, `drop_to` (returning a used-flag diagnostic instead of calling `World_Fatal`), and `push_road_edge` (`Route_PushRoad` core), with safe capacity (`998`/`999`) and corrupt-`top`/negative-`n` bounds guards.

#### Scenario: Route stack operations and road-edge pushing match retail without OOB panics
- **WHEN** `RouteStack` executes init, push (`top == -1` allowed, `top >= 999` rejected), push_pair (`top >= 998` rejected), pop (single vs pair vs protected bottom), swap_top, drop_to (clean vs used-flag diagnostic vs negative `n`), and `push_road_edge` (already at top `0`, drop-back `1`, push-pair `2`, push-a `3`, push-b `4`, full `-3`, fatal `-4`, plus corrupt negative/`>= 1000` `top`)
- **THEN** stack contents, pair flags, top index, return codes, and diagnostic flags match `src/truck/helicopter.cpp` and without out-of-bounds panics or memory clobbering.

### Requirement: Police Helicopter Navigation, Chase, Warnings, and Landing Controller Parity
`crates/openkor-physics::copter_controller` SHALL implement `copter_head_for_target`, `copter_climb_state`, `copter_target_state`, `copter_nearest_visible_select` (zero-alloc sequential fold), `copter_frame` (`<= 5` callbacks with `cur_state` sync into `Copter_566550`, zero-copy `RouteStack`), `copter_warnings` (`<= 3` callbacks, lazy player-car inverse matrix, both clocks), and `copter_find_landing_decide`, preserving retail chase stages, radio sequencing, LOS timeouts, and landing thresholds.

#### Scenario: Police chase states, radio warnings, sequential visibility selection, and landing placement match retail
- **WHEN** `copter_head_for_target` (with propagated `SideDrift` diagnostic), `copter_climb_state`, `copter_target_state` (`<= 1s`, `> 60s`, `(b+a)*0.2 + 25` timeout, LOS hit), `copter_nearest_visible_select` (both wanted-then-closer-non-wanted and non-wanted-then-far-wanted orderings, `>= 250000` skip-LOS), `copter_frame` (states `1..=11`, mid-frame `Copter_566550` acquisition syncing `cur_state` without clobbering `i3344`, radius give-up, lead/aim, sub-state `0/1` hysteresis, lean, pending `i3240`), `copter_warnings` (`i3344` stages `0..6`, `money20944` increments, stopped-target front cone, radio `0/1/2`, `Chase6/7/10`/`GiveUp`), and `copter_find_landing_decide` run
- **THEN** all state transitions, steering/aim outputs, radio commands, warning counts, and landing decisions match `src/truck/helicopter.cpp` and.

### Requirement: Vehicle Cab Dynamics and View Sway Parity
`crates/openkor-physics::cab_dynamics` SHALL implement `cab_sway`, `cab_felt_gravity`, `cab_eye_frame`, `cab_view_update`, `cab_view_sway_bounce`, `cab_view_sway_apply_filters`, `cab_view_sway_lean_angles`, and `cab_view_sway_lean_apply` in `#![forbid(unsafe_code)]` Rust using only `openkor-math`, preserving retail rounding, x87 unordered/NaN clamps, needle stepping (`0..=38`), conditional RNG consumption, and eye matrices.

#### Scenario: Cab sway, felt gravity, eye frame, view needle/shake, and road-sway transforms match retail
- **WHEN** `cab_sway` (zero-cab identity, wheel-arm tilt, `v13104 < 3.0` scaling, lean/bounce easing), `cab_felt_gravity` (no-car/no-cab fallback, `i13124 != 0` normalized tilt vs default flipped XY), `cab_eye_frame` (free-view `keep=0/1` and fixed-look `-2..=2`), `cab_view_update` (needle bins `0..=38`, `shake == 0` without RNG calls vs `shake != 0`, `look < 0 / == 0 / > 0`), and `cab_view_sway_bounce`/`cab_view_sway_apply_filters`/`cab_view_sway_lean_angles`/`cab_view_sway_lean_apply` run
- **THEN** all resulting matrices, lean/bounce/offset states, needle frames, and view-sway offsets match `src/truck/vehicle.cpp` and bit-for-bit.

### Requirement: Vehicle Sleep, Working Order, Cargo, Damage, and Packet Packing Parity
`crates/openkor-physics::vehicle_state` SHALL implement `clamp_542250`, `car_can_sleep`, `car_working_order`, `car_control_sum4`, `car_control_sum9`, `car_wheel_loads`, `car_wheel_sum`, `car_effect_curve`, `tanks_fill`, `limit_share`, `cargo_take`, `car_hit_events_compute`, `car_hit_plan`, `car_hit_debris`, `car_follow_leader_decide`, and `vehicle_pack_state` in `#![forbid(unsafe_code)]` Rust using only `openkor-math`, returning typed diagnostic codes.

#### Scenario: Sleep, health, cargo, hit damage, leader-follow, and 58-byte packet packing match retail
- **WHEN** `car_can_sleep` (held, cab throttle/diff, velocity/spin thresholds, 6 neighbor slots), `car_working_order` (fuel `< 0.5`, active repair, 9 weighted damage pairs), `car_effect_curve` (kinds `0..=4`), `tanks_fill`/`limit_share`/`cargo_take` (floor buffer + binding tank `0/1/2`, `t <= 0`/NaN no-op), `car_hit_events_compute` (impulse/scrape/front/rear/side/part-damage/hit-mode slots), `car_hit_plan`/`car_hit_debris` (strength curve, 8 directional damages, debris velocity/size/kind), `car_follow_leader_decide`, and `vehicle_pack_state` (non-player + player packets, bad-angle/size/gear error codes, clamped wheel count) execute
- **THEN** all outputs, packed bytes, and error diagnostics match `src/truck/vehicle.cpp` and without panicking on degenerate inputs.

### Requirement: AI and Police Car Driver Controller Parity
`crates/openkor-physics::ai_driver` SHALL implement `car_set_steer_shown`, `fx_steer_from_swing`, `fx_level_for_height`, `ai_target_speed_pre_road`, `ai_target_speed_post_road`, `ai_throttle_brake_up`, `ai_throttle_brake_apply`, `ai_driver_step_compute`, `cop_step_compute`, `cop_lane_select`, `cop_ambush_check`, and `cop_shoot_ray` in `#![forbid(unsafe_code)]` Rust using only `openkor-math`, preserving steering, speed caps, stuck recovery, lazy `kind == 6` probing, and police chase/stop sequencing.

#### Scenario: AI driver steering, speed limits, stuck recovery, and police car chase/stop controllers match retail
- **WHEN** `car_set_steer_shown` (speed `< 10` vs damped `>= 10`, reverse sign flip), `fx_steer_from_swing`, `fx_level_for_height` (`0x4000`/`0x80000`/`0x8000000`/capped), `ai_target_speed_pre_road`/`ai_target_speed_post_road` (catch-up `0x80`, turn/slope/end/upright/lateral/room caps), `ai_throttle_brake_up`/`ai_throttle_brake_apply`, `ai_driver_step_compute` (states `0..=3`, `Ai_LookAhead` obstacle avoidance), and `cop_step_compute` (broken down, kind 5 speeding fine levels `1..=3` + warnings `1..=19`, kind 6 stopping mode `1/2` + lazy `dist < 100.0` probe + warnings `20..=29`, conditional shoot RNG, lane/ambush, brake flags) execute
- **THEN** all steering/throttle/brake values, state transitions, warning counts, radio commands, shoot rays, and brake flags match `src/truck/effects.cpp` and.

### Requirement: Stage 4b-5 Vehicle Dynamics and AI Driver FFI Cutover
`crates/legacy-ffi` SHALL expose 36 minimal non-unwinding `extern "C"` exports in `vehicle_dynamics.rs`, `ai_driver.rs`, and `openkor_ffi.h` (`#[repr(C)]` PODs, `ptr::write` outputs, `<= 2` callbacks per export, paired Rust + C++ layout checks, zero zero-caller exports); `src/truck/vehicle.cpp` and `src/truck/effects.cpp` SHALL cut over cleanly with superseded C++ deleted.

#### Scenario: Cutover passes differential CTest, 4x 64-bit builds, and cross-arch Oracle v2
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `python tools/rust_audit.py`, 4x 64-bit `ctest` (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`), and sequential Oracle v2 (`arm64`, `x64`, and `arm64 -> x64` `.pl1` round-trip) run
- **THEN** all unit, layout, differential, and Oracle v2 checks pass with zero diffs, zero zero-caller FFI exports, zero `rust_audit` violations, and no `crash.txt` or `hang.txt`.
