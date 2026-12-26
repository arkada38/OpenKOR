# Proposal

## Why

Retail *Hard Truck 2: King of the Road* (`v8.0`) vehicle collisions suffer from several severe playability defects while preserving an otherwise stable TOI-sweep and `Car_V` wheel-suspension architecture:
1. Vehicle-to-vehicle ray sweeps test against raw concave visual B3D meshes (`model_node`), so decorative protrusions such as the ZIL rear taillight bar (`BackBumper1`), mirrors, and frame steps act as rigid hooks whose end-cap normals bring heavy trucks to a dead stop against passenger cars.
2. Even on convex `vehicle.tech` hulls, sharp 90° rear/front corners return full head-on normals on glancing side-by-side overtakes.
3. Side-by-side vehicles stick together permanently because `MovingItem_Step` exhausts its 5 substeps and `Item_EndLeg` rolls back to the frame-start pose (`mat548`), `MovingBody_Settle` freezes low-speed lateral contacts into `RestPose`, `Body_SegmentContact` picks misleading floor/side planes on box edges, and there is no gentle overlap separation.
4. Grazing vertical walls and guardrails applies an excessive friction coefficient (`μ = 2.0`), applies side impact forces below the center of mass (rolling the chassis into the wall), and lets wheel-mount hull points (`first_vals == 3`) bounce upward off the road surface, catapulting trucks into the air.

Applying targeted, surgical patches directly on top of the retail TOI + `Car_V` collision loop fixes all four failure modes without breaking suspension stability, parked-car ground raycasts, trailer hitching, or deterministic replay compatibility.

## What Changes

- **Opt-in / default-on collision patches mode (`collision_patches: bool` on `MoverFleet`)**:
  - Defaults to `false` (exact retail `v8.0`) in `MoverFleet::default()`, `openkor-headless`, `openkor-oracle`, and whenever `.tr` replay playback or recording is active.
  - Defaults to `true` (patched collisions) in interactive `openkor` gameplay, configurable via `openkor.ini` `[PHYSICS] collision_patches=1|0` (never written to `TRUCK.INI`), a new row in the Graphics/Settings UI panel, and a tri-state `--collision-patches <on|off>` CLI override (following `OpenKorCliShadow` semantics).
- **Convex vehicle-to-vehicle hulls + corner deflection (`openkor-world`)**:
  - For `VehicleBody`/`ParkedCar` vs `VehicleBody`/`ParkedCar` pairs where the target has `>= 6` convex `planes` from `vehicle.tech`, route `box_point_contacts` directly through the enhanced `body_segment_contact_patched` (`planes`) instead of raw concave visual B3D meshes (`BodyLocalSegment`), skipping only tractor↔semitrailer pairs (`(is_tractor && is_trailer) || (is_trailer && is_tractor)`) so fifth-wheel hitch approach and coupling keep exact retail B3D clearance.
  - Enhance `body_segment_contact_patched` with Cyrus-Beck convex slab clipping (catching both outside→inside and fast corner-piercing segments on the true entry face), inward-motion gating (`along < -max(0.05 * |seg|, 1e-4)`) across near-surface planes (`<= 2 * eps`) for already-inside segments, and horizontal corner deflection (virtual vertical-edge chamfer) when a front/rear face hit lands within the outer corner band (`<= min(0.25, 0.35 * half_x)`) while keeping centered bumper impacts 100% head-on.
- **Anti-sticking step commit, settle guard, and mass-weighted overlap push-out (`openkor-world`)**:
  - Project remaining substep translation out of hit-mover contact normals (`exclude_step_into_item_contacts`) so vehicles slide tangentially instead of burning all 5 substeps against the same neighbor.
  - In `end_leg`, when substep budget is exhausted on a live mover contact, commit the last safe pre-contact pose (`mat1792` / `step_room`) instead of rolling back to frame-start `mat548`.
  - In `settle_body`, run a wall-checked horizontal `shift_out_of_neighbour_overlap` pass beforehand (position-only, no velocity/suspension kick, mass-weighted via `inv_mass` clamped to `[0.15, 0.85]` for awake mutual movers or `1.0` against resting/parked movers, skipping `attached_body` hitch partners so coupled rigs still separate from third-party traffic), and suppress `RestPose` rollback whenever a lateral mover contact (`|normal.z| <= 0.6`) or overlap shift occurred.
  - Sync `overlap_shifted` poses back to `CabFleet` via both `sync_dirty_cab_poses` and `car_54c8d0` even when `flags_892 == 0`.
- **Anti-catapult and realistic side-wall friction (`openkor-world`)**:
  - Apply lateral static-wall smooth bounce impacts at the body's center-of-mass height (`wall_response_point`) for wheeled vehicles on suspension (`on_wheel_suspension`), preserving longitudinal pitch on head-on impacts.
  - Drop upward road-support hits (`normal · body_up > 0.5`) on wheel-mount hull points (`first_vals == 3`) during `sweep_points` (both `HullScene` and `HullSceneFallback`) for wheeled vehicles on suspension so body roll into a guardrail does not bounce wheel-hull vertices off the asphalt.
  - Reduce tangential wall friction in `point_bounce_friction` from retail `μ = 2.0` (`(e + e) / mass`) to `μ = 0.35` strictly for vertical walls (`|normal.z| < 0.5`), keeping retail `μ = 2.0` for ground/roof contacts (`|normal.z| >= 0.5`).
- **Documentation (`docs/DEVIATIONS.md`)**:
  - Document the deliberate, opt-out departure under a new `DEV-052` entry with matching `// Deviation DEV-052:` comments in code.

### Architecture & 4-OS Portability

All changes are 100% pure Rust (`#![forbid(unsafe_code)]`, Edition 2024, MSRV 1.89) confined to headless `openkor-world`, `openkor-ui`, and `openkor-app`. No new external dependencies, no `serde`/`toml`, no `unsafe`, no `HashMap` iteration dependencies, and zero platform-specific code — preserving identical deterministic behavior across Windows, Linux, macOS, and Android.

### Out of Scope

- Replacing the retail TOI sweep, `Car_V` wheel suspension, or `Bodies_Impulse` solver with a separate physics engine (e.g., PGS / Split Impulse).
- Modifying `TRUCK.INI`, `.pl1`, `.tr`, `.b3d`, or `vehicle.tech` binary formats.
- Altering helicopter (`CopterManager`), marine/water, road-sign knockover, or coupled hitch-joint (`hitch.rs`) physics formulas.
- Changing damage-curve tuning (`Car_Hit`) or AI pathfinding logic.

## Capabilities

### New Capabilities

_(None — extends existing world, UI, and app capabilities.)_

### Modified Capabilities

- `rust-world`: Add opt-in surgical collision-physics patches on `MoverFleet`/`VehicleFleet` (convex `planes` vehicle-to-vehicle sweep with tractor↔trailer B3D exclusion, Cyrus-Beck entry-face + inward-gated `body_segment_contact_patched` with vertical-corner deflection, substep translation projection, safe `mat1792` substep fallback, lateral-contact/overlap-shift `RestPose` guard, wall-checked mass-weighted horizontal overlap push-out with `CabFleet` pose sync, COM-height lateral wall impact, wheel-point road-support filtering, and `μ = 0.35` vertical-wall friction) while keeping `collision_patches = false` bit-exact retail.
- `rust-ui`: Persist `[PHYSICS] collision_patches` in `openkor.ini` via `OpenKorSettings` / `OpenKorCliShadow`, expose `UiAction::SetOpenKorCollisionPatches(bool)`, and add a toggle row to the shared Graphics/Settings panel.
- `rust-app`: Add `--collision-patches <on|off>` CLI override on `openkor` (and `--collision-patches` on `openkor-headless` defaulting to `false`), wire `LiveGameSession` synchronization so interactive play defaults to patched collisions while `.tr` replay playback/recording automatically forces exact retail physics (`false`).

## Impact

- **Affected crates**: `crates/openkor-world`, `crates/openkor-ui`, `crates/openkor-app`.
- **Documentation**: `docs/DEVIATIONS.md` (`DEV-052`), `AGENTS.md` (add `[PHYSICS]` to `openkor.ini` sections list).
- **Compatibility**: Zero format changes to `.pl1`, `.tr`, `TRUCK.INI`, or `vehicle.tech`; 100% bit-exact retail execution when `collision_patches == false` (including `openkor-headless`, `openkor-oracle`, and all `.tr` replays).
