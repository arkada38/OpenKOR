# scenario-verification-suite Specification

## Purpose

Defines the end-to-end declarative gameplay verification engine, entity cleanup lifecycle, approach-aligned base/warehouse navigation, road hazards, AI tractor-trailer spawning, runtime invariant watchdog, deterministic telemetry snapshots, and tiered scenario test suites that surpass the legacy recorded oracle across all 64-bit targets.

## Requirements

### Requirement: Approach-aligned base, warehouse, and order-destination teleportation
`tp_town`, `tp_warehouse`, and `tp_order_dest` SHALL position the player vehicle along the incoming road lane a configurable distance (`approach_m`, default `5 m`) before the target base/warehouse unload or load node, oriented straight toward the trigger so driving forward enters the zone naturally. Teleporting to every retail town, base, warehouse, and fuel depot — including Almazny (`id=10`) — SHALL succeed without heap corruption, silent exit, or invalid room placement.

#### Scenario: Teleporting to Almazny and every retail base/warehouse succeeds cleanly
- **WHEN** a scenario executes `sweep_bases` and `sweep_warehouses` (including Almazny `id=10`, Gorny `id=9`, all regular bases, hidden/special warehouses, and fuel depots)
- **THEN** every target loads its module/room cleanly without `0xC0000374` heap corruption, `crash.txt`, or falling out of the world, and places the player on-road facing the dock trigger

#### Scenario: Driving forward from approach teleport enters unload zone naturally
- **WHEN** a scenario loads cargo, executes `tp_order_dest 5`, verifies `assert has_cargo` immediately on arrival (no premature auto-delivery), and drives straight forward via `key_down act_gas`
- **THEN** the vehicle enters the unloading trigger naturally, delivers the cargo (`assert_not has_cargo`), and increases player money (`assert money_increased`)

### Requirement: Heading-by-target teleportation and Ring ford traversal
The scenario engine SHALL provide `tp_toward <x> <y> <z> <tx> <ty> [snap|free] [room]` and `face_xyz <tx> <ty>` to orient the player vehicle directly toward `(tx, ty)` using the engine's left-handed heading basis (`yaw = -atan2(tx - x, ty - y)`). A dedicated Ring ford scenario SHALL drive from `(-2922.1, -3051.7, -1.5)` toward `(-2884.5, -3052.1, -0.2)`, verifying water entry, drag, survival without wrecking, and dry exit separately from deep-water drowning.

#### Scenario: Ring ford traversal enters water, survives, and exits onto dry road
- **WHEN** the Ring ford scenario runs `tp_toward -2922.1 -3051.7 -1.5 -2884.5 -3052.1 free` and drives forward across the ford
- **THEN** `player_in_water` becomes true mid-crossing, `ui_wrecked` remains false throughout, and the vehicle reaches the dry bank (`assert_not player_in_water`) near `(-2884.5, -3052.1)`

#### Scenario: Deep-water drowning remains distinct from ford traversal
- **WHEN** the deep-water scenario drives into deep water (`room_af_016`)
- **THEN** `player_in_water` and `ui_wrecked` trigger as expected, and `recover_wrecked` plus `call_911` restore drivable state on road

### Requirement: Scenario entity tracking and automatic world cleanup
The scenario engine SHALL track every transient entity created during a run — spawned helicopters (`300xxx`), loose/detached semitrailers (`101xxx`), mines (`1xxx`), spike strips (`2xxx`), and spawned AI drivers — and expose a `cleanup` command plus automatic cleanup on pass, failure, and manual stop (`Scenario_Stop`). Cleanup SHALL unload tracked entities (including helicopters), clear police/mafia wanted state, and restore baseline weather/time/UI state.

#### Scenario: Completing or stopping a scenario leaves Yuzhny clean
- **WHEN** `full_gauntlet` or `explosion_chase` spawns a helicopter, loose tanker trailers, mines/spikes, and AI traffic near Yuzhny and then finishes or is manually stopped from Dev Menu
- **THEN** all scenario-spawned helicopters, loose/detached semitrailers, mines, spike strips, and spawned AI drivers are unloaded, wanted level is cleared, and no leftover trailers or Ka-50 remain in Yuzhny

### Requirement: Road hazards (mines and spike strips) and live assertions
The scenario engine SHALL support `spawn_mine_ahead <dist_m> [lat_m]` (resource `kind=1`, `1000+n`) and `spawn_spikes_ahead <dist_m> [lat_m]` (resource `kind=2`, `2000+n`), placed flush on the road ahead of the player and tracked for cleanup, together with assertions `tire_punctured` and `mine_exploded`.

#### Scenario: Driving over spawned spike strip punctures tires
- **WHEN** a scenario spawns a spike strip ahead on the road with `set_ignore_police 0` and drives across it
- **THEN** `tire_punctured` becomes true on at least one wheel (`cab->i9920[i] != 0`), speed/handling degrades, and `repair_all` clears the puncture

#### Scenario: Driving over a spawned mine triggers mine detonation and damage
- **WHEN** a scenario spawns a mine ahead on the road with `set_god_mode 0` and `set_ignore_police 0`, marks wear, and drives over it
- **THEN** `mine_exploded` triggers (`Mine_Explode` executes without crashing) and `player_damaged` becomes true

### Requirement: Spawning AI truckers with attached semitrailers
The scenario engine SHALL support `spawn_ai_trucker <tractor_spec> <trailer_spec> <dist_m> [lat_m] [role]` to spawn an AI driver (`kind=2`) driving a tractor with a hitched cargo or tanker semitrailer ahead of the player and tracked for cleanup, and SHALL upgrade `summon_ai` so summoned AI tractors relocate together with their attached semitrailers.

#### Scenario: Spawned AI trucker drives with hitched semitrailer and cleans up cleanly
- **WHEN** a scenario executes `spawn_ai_trucker tractor cargo 45 3.5` and simulates 120 frames of traffic alongside the player
- **THEN** the spawned AI driver and its attached semitrailer remain present, hitched, finite in kinematics, and are completely unloaded on `cleanup`

### Requirement: Comprehensive vehicle, base, warehouse, weather, and trailer-driving sweeps
The scenario engine SHALL support matrix verification covering: (1) every catalog vehicle in both 1st-person (`set_camera 0`) and 3rd-person (`set_camera 1`) views (`sweep_vehicles`), (2) every base and warehouse (`sweep_bases`, `sweep_warehouses`), (3) all 8 `WEATHER1..8` zones across clear/fog/rain/storm intensities and morning/noon/sunset/night hours (`sweep_weather_time`), and (4) real live-input driving (`act_gas`, `act_left`, `act_right`, `act_brake`) with an attached semitrailer.

#### Scenario: Full vehicle sweep exercises 1st-person and 3rd-person views across entire catalog
- **WHEN** `sweep_vehicles 6` executes across all catalog vehicles (cars, lorries, tractors)
- **THEN** every vehicle spawns cleanly, renders/ticks in both cabin (1st-person) and chase (3rd-person) camera modes without crashes or NaN kinematics, and returns to a valid player vehicle

#### Scenario: Live-input semitrailer driving verifies hitch, acceleration, steering, and braking
- **WHEN** a scenario attaches a cargo semitrailer to a tractor and drives using live `key_down act_gas`, `key_tap act_left`/`act_right`, and `key_down act_brake`
- **THEN** the tractor-trailer accelerates past `45 km/h`, maintains `has_trailer` throughout steering maneuvers without physics divergence, and decelerates cleanly below `5 km/h`

### Requirement: Continuous per-frame invariant watchdog, deterministic snapshots, and hot save/load
Every running scenario SHALL run a per-frame invariant watchdog failing immediately on `NaN`/`Inf` in player/trailer/camera/AI poses or velocities, underground fall-through (`z < -100` or unexpected large discontinuities outside `tp_*`), or `FATAL`/`AiError` log entries. Scenarios SHALL support `snapshot <tag>` emitting canonical telemetry snapshots comparable across builds/architectures, and `reload_save <name>` for hot-state `.pl1` round-trip verification mid-scenario.

#### Scenario: Watchdog catches NaN kinematics and resource leaks automatically
- **WHEN** a scenario executes with watchdog active and concludes after `cleanup`
- **THEN** zero frames exhibit non-finite player/trailer/camera/AI state, zero `FATAL dynamic error` entries appear in `warn.log`, and post-cleanup tracked entity count returns to `0`

#### Scenario: Hot-state save/load preserves attached trailer, cargo, weather, and hired drivers
- **WHEN** a scenario configures tractor + attached trailer + active cargo + hired driver + night rain + wheel puncture, executes `save_game scn_hot` and `reload_save scn_hot`, and checks assertions
- **THEN** the reloaded world restores `has_trailer`, `has_cargo`, `drivers_gt 0`, and consistent telemetry snapshot fields without crashes

### Requirement: Single source of truth for scenario files and tiered Tier-1/Tier-2 runner profiles
Built-in Dev Menu scenarios SHALL load from `tests/scenarios/` (or share generated/canonical script definitions without manual drift from `tests/scenarios/*.scn`). `tools/run_scenarios.py` SHALL expose a fast Tier-1 default suite (`--suite fast`, default for micro-stages) and a comprehensive Tier-2 deep suite (`--suite deep`, covering all vehicles × cameras, all bases/warehouses, full weather×time matrix, Ring ford, mines/spikes, AI truckers, hot save/load, and snapshot comparison).

#### Scenario: Tier-1 fast suite and Tier-2 deep suite both pass headless verification
- **WHEN** `tools/run_scenarios.py --exe ../game/king_rev_arm64.exe` runs Tier-1 by default and `tools/run_scenarios.py --exe ../game/king_rev_arm64.exe --suite deep` runs the full suite
- **THEN** Tier-1 finishes within standard micro-stage latency while covering ford/hazards/cleanup/watchdog, and Tier-2 passes 100% vehicle/base/warehouse/weather/AI/hot-save verification with zero crashes or snapshot diffs
