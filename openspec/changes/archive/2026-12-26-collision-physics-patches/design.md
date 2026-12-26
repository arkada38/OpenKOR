# Design

## Context

See `proposal.md` (Why) for the four retail collision failure modes. OpenKOR's retail simulation loop (`MoverFleet` + `VehicleFleet` + `CabFleet` in `crates/openkor-world`) preserves exact `v8.0` swept-TOI collision stepping and `Car_V` wheel suspension (`QueryFlags::HIT_DYNAMIC`). Earlier experimentation showed that replacing TOI sweeps with a separate PGS / Split Impulse solver allowed vehicles to overlap across frames so `Car_V` wheel ground raycasts climbed parked cars' hoods and catapulted trucks.

By contrast, patching the retail loop directly — keeping TOI sweeps, `Car_V` suspension, and `Bodies_Impulse` intact while fixing the 6 root bugs — eliminates concave snagging, side-by-side sticking, and wall catapults in ~350 lines of deterministic pure Rust with zero crate-graph changes.

## Goals / Non-Goals

**Goals:**
- Fix concave B3D vehicle-to-vehicle snagging (e.g., ZIL `BackBumper1`) and glancing 90° corner dead-stops across all 43 retail vehicles and modded vehicles.
- Fix side-by-side vehicle sticking, substep exhaustion rollback, and low-speed `RestPose` freezing without disturbing suspension or velocity.
- Fix lateral guardrail catapults and overly sticky (`μ = 2.0`) vertical wall scraping while keeping ground/overturned friction and head-on bumper physics authentic.
- Preserve 100% bit-exact retail `v8.0` behavior whenever `collision_patches == false` (default in `MoverFleet`, `openkor-headless`, `openkor-oracle`, and all `.tr` replays).
- Maintain strict crate DAG layering, `#![forbid(unsafe_code)]`, determinism (zero `HashMap` iteration dependencies), IEEE-754 + `safe_sqrt`, and 4-OS portability (Windows, Linux, macOS, Android).

**Non-Goals:**
- Replacing `Bodies_Impulse`, `Car_V` suspension, or `hitch.rs` fifth-wheel joint physics.
- Adding a new crate, external dependency, or `serde`/`toml` parser.
- Modifying `.pl1`, `.tr`, `TRUCK.INI`, `.b3d`, or `vehicle.tech` binary formats.

## Decisions

### 1. Architecture & Layering: All Physics Patches Inside `openkor-world`
- **Decision**: Place `collision_patches: bool` on `MoverFleet` (default `false`) and keep all 6 patches inside `crates/openkor-world` (`fleet/{registry.rs,types.rs,sweeps.rs,item_step.rs,body_motion.rs}`, `moving_items.rs`, `vehicle/{setup.rs,lifecycle_ops.rs,cargo_service.rs,hitch.rs}`, `native_host/env.rs`, `scenario_runner/session.rs`), plus lightweight settings/UI/CLI wiring in `openkor-ui` and `openkor-app`.
- **Rationale**: Every touched function (`box_point_contacts`, `body_segment_contact`, `sweep_points`, `step_moving_item_with_hit`, `flight_speeds`, `end_leg`, `settle_body`, `point_bounce`, `point_bounce_friction`, `sync_dirty_cab_poses`, `car_54c8d0`) already lives in `openkor-world`. No `openkor-physics` API changes or new crates are needed, keeping the workspace DAG unchanged and 100% headless-safe.
- **Alternative considered**: Putting collision helpers in `openkor-physics`. Rejected because all state (`planes`, `first_pts`, `first_vals`, `box_bounds`, `contact_slots`, `attached_body`, `step_queries`, `SceneHost`) lives in `openkor-world`.

### 2. Per-Body Metadata on `MovingBodyState` & Lifecycle Synchronization
Add 5 lightweight, deterministic `bool` fields to `MovingBodyState` (all `false` by default):
- `on_wheel_suspension: bool`, `is_tractor: bool`, `is_trailer: bool`: synchronized via a single helper `VehicleFleet::sync_mover_collision_meta(&self, id: TruckCarId, fleet: &mut MoverFleet)` setting:
  - `on_wheel_suspension = v.cab.is_some() && v.copter.is_none()`
  - `is_tractor = v.kind == VehicleKind::Tractor`
  - `is_trailer = v.kind == VehicleKind::Trailer`
  Called from:
  1. `VehicleFleet::car_reset_inner` (`crates/openkor-world/src/vehicle/setup.rs`),
  2. Immediately after `v.kind = veh_kind` in `NativeHostEnv::spawn_ai_vehicle` (`crates/openkor-world/src/native_host/env.rs:1429`, because `car_reset_geometry` runs while `v.kind` is still `VehicleKind::Standard`),
  3. `VehicleFleet::spawn_trailer_truck` and `VehicleFleet::spawn_tractor_full` (`crates/openkor-world/src/vehicle/lifecycle_ops.rs:1360-1435`),
  4. `VehicleFleet::car_step_pre` (`physics_step.rs`) and `VehicleFleet::tractor_move` (`hitch.rs`) so any direct test mutation of `v.kind` stays synced cleanly.
- `is_at_rest: bool`: set `true` inside `VehicleFleet::car_body_step_sleep` (`crates/openkor-world/src/vehicle/cargo_service.rs:1204`) and cleared to `false` at the start of `MoverFleet::item_apply_84_with_hit` (`crates/openkor-world/src/fleet/sweeps.rs:1553`) and `VehicleFleet::tractor_move` (`crates/openkor-world/src/vehicle/hitch.rs:850`, for both tractor and trailer bodies). This covers standalone vehicles (`car_body_step_with_driver` and `car_body_step`), coupled tractor-trailers, AI, and unit tests without going stale when a sleeping trailer couples.
- `overlap_shifted: bool`: cleared at the start of `shift_out_of_neighbour_overlap`, set `true` when a horizontal shift is applied, and consumed via `std::mem::take(&mut b.overlap_shifted)` in **both** `VehicleFleet::sync_dirty_cab_poses` (`cargo_service.rs:947`) and `VehicleFleet::car_54c8d0` (`lifecycle_ops.rs:570`), keeping `drain_dirty_vehicle_pos()`'s signature unchanged while ensuring `CabFleet::put_down` syncs shifted poses even when `flags_892 == 0`.

### 3. Convex `planes` for Vehicle-to-Vehicle Sweeps + Cyrus-Beck Entry-Face Selection + Corner Deflection
- **Convex `planes` bypass (`sweeps.rs::box_point_contacts`)**:
  - When `self.collision_patches` is `true`, both `b` and `o` have `matches!(kind, MoverKind::VehicleBody | MoverKind::ParkedCar)`, `o_type == 2`, `o.planes.len() >= 6`, and `!((b.is_tractor && o.is_trailer) || (b.is_trailer && o.is_tractor))`, bypass `SceneQueryKind::BodyLocalSegment` and call `body_segment_contact_patched(p, q, o_id, BX_SEG_EPS)`.
  - Crucially, set `seg_hit.dir = v3(q)` (world-space segment end `q`, NOT local `lq`) so the TOI fraction `share = (|hit - p| - 0.01) / |q - p|` in `box_point_contacts` is geometrically exact.
  - **Why exclude tractor↔trailer**: Inspection of retail `vehicle.tech` showed all 43 vehicles already carry 11–17-face convex `planes` (including sloped hoods/roofs and raised semitrailer front undersides), so `planes` accurately bounds every vehicle without decorative concave protrusions (`BackBumper1`, mirrors, steps). Excluding tractor↔trailer pairs guarantees zero regression when backing any tractor under an unhitched semitrailer nose for fifth-wheel coupling, while coupled pairs are already excluded by `attached_body` in `find_neighbours`.
- **Cyrus-Beck entry-face & inward-gated `body_segment_contact_patched`**:
  - Transform `(a, b)` into `o_id`'s local space via `mat2 = o.active_inv_matrix()`, `seg = b_loc - a_loc`. Evaluate all `o.planes` (up to 20) expanded outward by `eps = 0.01`: `da = (a_loc - pl.point)·n - eps`, `db = (b_loc - pl.point)·n - eps`, `along = seg·n`.
  - If any plane has `da > 0.0 && db > 0.0`, the segment lies entirely outside that half-space -> return `None` immediately.
  - Track `from_inside` (all `da <= 0.0`), `t_enter = 0.0_f64` / `enter_idx = None` (for `da > 0.0 && db <= 0.0`: `t = da / (da - db)`, keeping maximum `t_enter`), `t_exit = 1.0_f64` (for `da <= 0.0 && db > 0.0`: `t = da / (da - db)`, keeping minimum `t_exit`), and `nearest_dist` (maximum `da <= 0.0`).
  - **Outside (`!from_inside`)**: require `enter_idx.is_some() && t_enter <= t_exit` (standard Cyrus-Beck clipping — identical to `to_inside` when `b_loc` ends inside, AND catches fast vertices that pierce a convex corner and exit within one substep). Set `hit_local = a_loc + seg * t_enter`.
  - **Already Inside (`from_inside`)**: require genuine inward travel `along < -max(0.05 * |seg|, 1e-4)` across near-surface planes (`da > nearest_dist - 2.0 * eps`), picking the plane with the most negative `along` (preventing floor planes on side-bottom edges from hijacking lateral contacts and preventing tangential sliding/suspension jitter from sticking). Set `hit_local = a_loc`.
- **Virtual Vertical-Edge Chamfer (Corner Deflection)**:
  - Applied inside `body_segment_contact_patched` strictly for vertical front/rear faces (`|n_loc.y| > 0.7 && |n_loc.z| < 0.5`) when `o.box_bounds` (`[min_x, max_x, min_y, max_y, min_z, max_z]`, in body-local CG space) has valid width `half_x = 0.5 * (max_x - min_x) > 0.4`.
  - Compute `bevel = 0.25_f64.min(half_x * 0.35)` and `dist_to_side = (max_x - hit_local.x).min(hit_local.x - min_x)`.
  - Only when `dist_to_side < bevel` (outer corner band, leaving centered bumper strikes 100% untouched): compute `u = ((bevel - dist_to_side) / bevel).clamp(0.0, 1.0)`, deflection angle `theta = u * 55°_to_rad`, and side sign `sx = if hit_local.x >= 0.5 * (min_x + max_x) { 1.0 } else { -1.0 }`.
  - Blend in XY: `n_deflected = normalize([sx * sin(theta), sign(n_loc.y) * cos(theta), n_loc.z * cos(theta)])`.
  - Guard: only accept `n_deflected` if `n_deflected · n_loc > 0.4` and (for `from_inside`) `seg · n_deflected < 0.0`.
  - Sign verification: Because `r_a` points from CG to the corner and `n_deflected` points outward from the corner (both `±X` and `±Y` opposing `r_a` after `sign` negation in `box_point_contacts`), `r_a · n < 0` holds in both `sign = +1` and `sign = -1` directions, so `Bodies_Impulse` never flips the deflected normal.

### 4. Anti-Sticking Substep Projection, Safe `end_leg`, Lateral/Overlap `RestPose` Guard, and Mass-Weighted Overlap Separation
- **Substep translation projection (`exclude_step_into_item_contacts` in `flight_speeds`)**:
  - After retail `item_flight_speeds` computes remaining `frame_move_3148`, when `self.collision_patches` is `true`, iterate `step_queries[0..=hist_idx.min(4)]` with a live `hit_mover` (`self.get(mover).is_some()`). Orient normal `n` outward from `mat1792` (`if (pt - pos1792)·n > 0 { n = -n }`), and if `frame_move · n < 0`, subtract `(frame_move · n) * n` from `frame_move_3148`. Velocity `vel` is untouched; only remaining step travel is projected so the vehicle slides tangentially instead of burning all 5 substeps against the same neighbor.
- **Safe `end_leg` fallback (`body_motion.rs::end_leg`)**:
  - When `self.collision_patches` is `true` and `hist_idx > limit` (substep budget exhausted), if `b.item.q912.hit_mover.is_some_and(|m| self.get(m).is_some())`, commit `chosen_mat = b.item.mat1792`, compute `(found, oow) = host.lookup_room_with_flag(saved_room, pos584, pos1792)` with `next_room = found.unwrap_or(b.item.step_room)`, update `b.item.out_of_world_b1132 = oow`, and refresh `b.item.speed_888 = v3(vel).length() as f32` (while still returning `done = true` so the substep loop terminates cleanly).
- **Mass-weighted horizontal overlap separation (`shift_out_of_neighbour_overlap` at start of `settle_body`)**:
  - Eligible mover (`can_shift_out_of_overlap`): `net_slave_372 == 0`, `body_type_392 == 2`, `move_mode == 3`, `kind != MoverKind::FallingTree`, `!planes.is_empty()`, `!first_pts.is_empty()`.
  - Neighbor self-shifting predicate (`shifts_out_of_overlap_itself`):
    - For `MoverKind::VehicleBody`: `!nb.is_at_rest && nb.item.settled_1192 == 0 && nb.can_shift_out_of_overlap()` (critical because active driving `VehicleBody` movers keep `state_1200 == 0` until `receive_hit`/`item_rest`).
    - For non-`VehicleBody`: `nb.item.state_1200 != 0 && nb.item.settled_1192 == 0 && nb.can_shift_out_of_overlap()`.
  - Iterate `contact_slots[0..6]` deterministically (breaking on `None` as in retail), skipping `b.attached_body == Some(nb_id)` and ineligible neighbors.
  - Coarse sphere test (`dist_sq <= (r_a + r_b)^2`), then convex face-SAT `find_hull_penetration` across `planes` + `first_pts` (`<= 20` each) of both bodies: test `nb.planes` with outward normal `+n_nb` (sign `+1.0`) against `self` points and `self.planes` with `-n_self` (sign `-1.0`) against `nb` points so the returned minimum-penetration `normal` always points from `nb` toward `self`.
  - Skip if `depth <= 0.01` (`OVERLAP_SLOP`) or `|normal.z| > 0.5` (`OVERLAP_MAX_NORMAL_Z`).
  - Flatten normal to horizontal (`flat = normalize([n.x, n.y, 0.0])`).
  - Mass-weighted share: if neighbor `shifts_out_of_overlap_itself()`, compute `inv_self = 1.0 / b.item.mass_3268.max(1.0)`, `inv_nb = 1.0 / nb.item.mass_3268.max(1.0)`, `share = (inv_self / (inv_self + inv_nb)).clamp(0.15, 0.85)`; otherwise `share = 1.0`.
  - Accumulate `delta += flat * ((depth - 0.01) * 0.25 * share)`, clamp total `|delta| <= 1.5 * frame_dt`, and verify against static world geometry: for each vertex in `first_pts`, compute `top = mat500 * pt`, `bottom = top + delta + normalize(delta) * 0.01`, resolve `hit_room = host.query_room_transition(room, pos500, top).unwrap_or(room)`, and test `HullScene` and `HullSceneFallback`. If any vertex hits static world geometry, cancel the shift.
  - Otherwise apply `mat500.pos += delta`, update `b.item.room` / `out_of_world_b1132` via `host.lookup_room_with_flag(room, old_pos, new_pos)`, recompute `mat596 = mat500.inverse()`, and set `overlap_shifted = true`.
- **Lateral & overlap-shift `RestPose` guard (`body_motion.rs::settle_body`)**:
  - Define `has_lateral_item_contact`: `b.item.q912.normal.z.abs() <= 0.6 && b.item.q912.hit_mover.is_some_and(|m| self.get(m).is_some())`.
  - When `self.collision_patches` is `true` and `res.branch == BodySettleBranch::RestPose` and `(has_lateral_item_contact || shifted_out_of_overlap)`, treat the branch as `PlaceCurrent` (`set_position_v35(id, room, &m500, host)` without reverting to `mat548` or setting `settled_1192 = 1`). This guarantees a flat ground contact on `q912` cannot undo an active horizontal overlap shift.

### 5. Anti-Catapult Lateral Wall Response, Wheel-Point Support Filter, and Vertical-Wall Friction
- **COM-height lateral wall bounce (`wall_response_point` in `item_step.rs`)**:
  - Before calling `self.point_bounce` for static-world contact (`step_moving_item_with_hit`, after `contact_gate == false`), if `self.collision_patches && b.on_wheel_suspension && |n.z| <= 0.6` and `|n · mat3172.right| > |n · mat3172.front|`, project `point.z` to `mat3172.pos.z` (`point - AXIS_UP * ((point - mat3172.pos)·AXIS_UP)`). Longitudinal head-on impacts and non-wheeled bodies keep the exact contact point.
- **Wheel-point road-support filter (`sweep_points` in `sweeps.rs`)**:
  - When `self.collision_patches && b.on_wheel_suspension`, for hull points where `b.first_vals.get(pt_idx) == Some(&3)` (`kColPointKindWheel`, both `flags & 512` center sweep and `contact_mode_3588 == 0` sweep), discard any hit whose surface normal faces upward relative to the body (`hit.normal · body_up > 0.5`). Apply this filter **immediately after `HullScene`** (so a discarded road hit still lets `HullSceneFallback` catch a guardrail/curb) and **again after `HullSceneFallback`**, while preserving all lateral wall hits on those points.
- **Vertical-wall tangential friction (`point_bounce_friction` in `moving_items.rs` / `body_motion.rs::point_bounce`)**:
  - Add a parameterized helper `point_bounce_friction_mu(old_vel, post_vel, nb, mass, mu)` (keeping retail `point_bounce_friction` unchanged for `collision_patches == false` so existing bit-exact tests stay untouched).
  - When `self.collision_patches && |nb[2]| < 0.5`, pass `mu = 0.35`; otherwise use retail `point_bounce_friction` (`mu = 2.0` via `(e + e) / mass`).

### 6. UI / INI / CLI / Replay Guard
- **`openkor-ui`**:
  - `OpenKorSettings::collision_patches: bool` (default `true`), serialized in `openkor.ini` under `[PHYSICS]` as `collision_patches=1|0` (parsed via existing `openkor-formats::ini`, zero `serde`).
  - `OpenKorCliShadow::collision_patches: Option<bool>` + `override_collision_patches`.
  - `UiAction::SetOpenKorCollisionPatches(bool)` + `UiOptions::collision_patches_action()`.
  - `GFX_ROW_COUNT` bumped from `25` to `26`; fix row 24 match arm (`_ =>` -> `24 =>`) and add row 25 (`"Физика столкн."` with `"Улучш."` / `"Оригинал"`, preset-independent, clearing `openkor_cli_shadow.collision_patches = None` on user toggle). Wire `reset_graphics_defaults` (`graphics_panel.rs`) and `CMD_CANCEL` rollback (`menus/pointer.rs`) to restore/re-emit `collision_patches_action()`.
- **`openkor-app` & `openkor-world` headless**:
  - `LiveGameConfig::collision_patches_override: Option<bool>` populated by `--collision-patches <on|off>` in `openkor.rs`.
  - `HeadlessSessionConfig::collision_patches: bool` (default `false`, `crates/openkor-world/src/scenario_runner/session.rs`), applied in `HeadlessSession::new` via `host.world.core.fleet.set_collision_patches(config.collision_patches)`, and exposed via `--collision-patches` on `openkor-headless.rs`.
  - `LiveGameSession::sync_effective_collision_patches(&mut self)` sets `fleet.set_collision_patches(false)` whenever `self.playing_replay.is_some() || self.recording_replay.is_some()`, otherwise applies `self.ui.options.openkor.collision_patches`. Route `UiAction::SetOpenKorCollisionPatches(_)` through `execute_ui_actions` (`ui_actions.rs:142` match arm) into `exec_dev_action`, and invoke `sync_effective_collision_patches` at session init, world load completion/failure, replay start/EOF/finalize, game start/restart/load/menu-return/quit, and UI toggle.

## Risks / Trade-offs

- **[Risk] Convex `planes` might differ slightly from visual B3D overhangs on a few vehicles (e.g., long bumpers or semitrailer noses)** → Verified all 43 retail `vehicle.tech` records: every vehicle has a fitted 11–17-plane convex hull (including raised semitrailer front undersides), and tractor↔trailer pairs keep retail B3D sweeps so fifth-wheel hitching is never blocked.
- **[Risk] Corner deflection angle too aggressive could let vehicles glance past narrow cars instead of colliding head-on** → Bounded strictly to `dist_to_side < min(0.25, 0.35 * half_w)` with smooth ramp `0°..55°` and `n_deflected · n_face > 0.4`, leaving `>= 65%` of every bumper width (`0.91 m` on Oka, `2.10 m` on ZIL) 100% pure head-on.
- **[Risk] Overlap push-out could nudge a vehicle into a bridge railing or tunnel wall** → Every non-zero `delta` is swept across all `first_pts` vertices with per-vertex `query_room_transition` and `+0.01 m` slop against `HullScene` and `HullSceneFallback` before applying; any hit aborts the shift cleanly.
- **[Risk] `openkor-app` replay determinism regression** → `sync_effective_collision_patches()` unconditionally forces `collision_patches = false` during `.tr` playback/recording and restores user preference cleanly afterward, verified by a dedicated `LiveGameSession` unit test.
- **[Risk] `Car_V` wheel raycasts climbing overlapping parked cars (regression seen in removed `DEV-049`)** → Retail swept TOI (`box_point_contacts` with Cyrus-Beck clipping, world-space `dir = q`, and `0.01 m` backoff) still halts vehicles at the hull boundary before wheels enter another vehicle's mesh, and overlap push-out is strictly horizontal (`|n.z| <= 0.5`, flattened to XY).
