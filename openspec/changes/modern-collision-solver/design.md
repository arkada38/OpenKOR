# Design

## Context

See `proposal.md` for motivation and root-cause analysis. In `NativeWorldHost::step_frame` (`crates/openkor-world/src/native_host/world_host.rs:1138-1141`), one retail tick executes:

1. `step_active_vehicles()`: iterates active `TruckCarId`s sequentially. Each vehicle runs `car_step` (`Car_V` suspension/drivetrain) -> `car_54ef20` (`item_apply_84_with_hit` or `tractor_move`, clearing `hit_slots[0..11]` and sweeping walls, sharp triggers, and neighbour B3D `hit_*` meshes) -> `car_after_physics` (`car_update_cargo`, cab rock recoil, `car_hit_events` for crash SFX/lamps, `fleet.item_rest` clearing `flags_892 = 0`, `car_give_way` clearing `pending_20600 = 0`, `car_pack_state`) -> `car_hits_and_frame` (consuming `pending_20600` for police pursuit/fines and syncing `AiWorld` matrix) -> `vehicle_record_history`.
2. `drain_pending_tree_knocks()` and `step_free_movers()`: steps awake `FallingTree`, `ParkedCar`, `TrashBox`, and `SceneryEvent` movers.
3. `player_frame()`: updates camera, triggers, and streaming.

Key workspace invariants (`AGENTS.md`):
- Acyclic 18-crate DAG: `openkor-math -> openkor-physics -> openkor-world -> openkor-app`; `openkor-ui` depends strictly on leaf headless crates (`openkor-math`, `openkor-vfs`, `openkor-formats`) and MUST NOT depend on `openkor-physics`.
- `#![forbid(unsafe_code)]` across all modified crates; zero `print_stdout`/`print_stderr`; zero `serde`/`toml`.
- Strict determinism: zero `HashMap`/`HashSet` iteration order dependence; `f64` internal precision with `openkor_math::safe_sqrt`/`safe_acos`.
- 4-OS portability (Windows, Linux, macOS, Android): pure CPU math, VFS-only config persistence (`openkor.ini`, never `TRUCK.INI`), no blocking modal loops.

## Goals / Non-Goals

**Goals:**
- Eliminate concave rear-beam/bumper snagging (e.g. ZIL `BackBumper1`), side-by-side vehicle gluing, mass-ratio violations, 4-substep rollback dead-stops, and guardrail wall-scrape catapults.
- Preserve `Car_V` driving/suspension feel, fifth-wheel trailer coupling/hitching, roadside sign/tree/race-gate triggers, damage zones, sparks, crash audio, cab rocking, AI fault/guilt, police pursuit, and MP hit broadcasts.
- Guarantee 100% bit-exact `Classic` parity for `openkor-headless`, `openkor-oracle`, and `.tr` replay recording/playback.
- Maintain O(1) lazy cached collider lookup per body and bounded deterministic iteration cost suitable for 60 Hz simulation on desktop and Android ARM64.

**Non-Goals:**
- Rewriting `Car_V` wheel suspension/tyre physics or fifth-wheel `solve_hitch` suspension springs.
- Full triangle-mesh CCD against arbitrary static B3D rooms.
- Breaking `.pl1`, `.tr`, `TRUCK.INI`, or multiplayer wire compatibility.

## Decisions

### Decision 1: Place pure geometry & solver in `openkor-physics::collision_solver`
- **Choice**: Create `crates/openkor-physics/src/collision_solver.rs` depending exclusively on `openkor-math`. Define a leaf `CollisionPhysicsMode` enum in `openkor-ui::openkor_settings` and map it to `openkor_physics::collision_solver::CollisionSolverMode` in `openkor-app`.
- **Rationale**: Preserves OpenKOR's acyclic crate DAG (`openkor-ui` stays leaf-only), enforces `#![forbid(unsafe_code)]` and determinism, and enables isolated pure-Rust unit testing of every math edge case without scene graphs or game assets.
- **Alternatives considered**:
  - External crate (`parry3d`/`rapier3d`): rejected to avoid heavy third-party dependencies, potential `unsafe` internals, and impedance mismatch with OpenKOR's row-major `Mat3x4` (`+X` right, `+Y` front, `+Z` up) and `Car_V`.

### Decision 2: Lazy Cached Beveled `ConvexHull` in CG Space + Sphere Fallback
- **Choice**: Store `cached_hull: Option<ConvexHull>` + `hull_dirty: bool` (default `true`) on `MovingBodyState`. Mark `hull_dirty = true` on `update_planes`, `reset_points`, `car_set_model`, and `.pl1` load restoration; lazily rebuild only when accessed in `Modern` mode (zero overhead in `Classic`).
  - **Exact retail conventions respected**:
    - `body.planes` (`PlaneRecord`) are already transformed into CG (`mat500`) space by `mat692`, using inside sign **`n · p + d <= 0`** (`n` outward unit normal, `d = -n · point`).
    - `body.box_bounds` uses retail order **`[minX, maxX, maxY, minY, maxZ, minZ]`** (indices `2/3` and `4/5` are swapped!) and sentinel values `[1e6, -1e6, -1e6, 1e6, -1e6, 1e6]` when empty. Normalize to `[b[0], b[1], b[3], b[2], b[5], b[4]]` and validate finite `min < max` before box fallback.
    - Movers with `body_type_392 == 1` or `move_mode == 2` (spherical props/far-detail movers whose `planes`/`first_pts` may be empty) use `ColliderShape::Sphere { center: center_3436, radius: radius_3272.max(0.25) }`.
    - Wheeled vehicles (`VehicleBody`, `ParkedCar`) add 45-degree XY corner chamfer planes (`bevel_xy = 0.18 m`, clamped to `<= 16%` of `min(width, length)`) intersected with `body.planes`, eliminating concave `hit_<Vehicle>` pockets while preserving sloped tractor decks.
- **Alternatives considered**:
  - Eagerly rebuilding only in `update_planes`: rejected because `.pl1` restore and `car_set_model` can mutate planes/bounds independently and `Classic` mode shouldn't pay hull-build cost.

### Decision 3: Full 3D SAT + Sutherland-Hodgman 4-Point Manifold + Radial 2D Friction + 3-DOF Kingpin Joint
- **Choice**:
  - **Narrowphase (`collide_shapes`)**: 3D SAT over face normals of A, face normals of B (face-over-edge bias `0.95` rel + `0.004 m` abs), and deduplicated edge cross axes `eA × eB` (skipping near-parallel edges `|eA × eB| < 1e-4`, using closest-points-on-segments for edge-edge manifolds). Face-face contacts clip the most anti-parallel incident face against reference face side planes via Sutherland-Hodgman and reduce to at most 4 area-maximizing points. For upright nearly-parallel vehicles (`up_A · up_B > 0.85`, `|front_A · front_B| > 0.82`), shallow longitudinal corner clips (`lat_overlap < 0.28 m`) smoothly deflect laterally.
  - **Velocity PGS (`solve_contact_island`, 8 iterations)**:
    - Clamped accumulated normal impulses (`lambda_n >= 0`), restitution `e = 0.18` (body-body) / `0.12` (wall) gated by `RESTITUTION_SLOP = 1.5 m/s`.
    - **True radial 2D Coulomb friction cone** (`mu = 0.12` body-body, `0.18` wall): solve `(d_t1, d_t2)` in tangent plane and radially project `(lambda_t1, lambda_t2)` onto disk `|lambda_t| <= mu * lambda_n` (isotropic drag, no diagonal `sqrt(2)` bias).
    - **Anti-catapult lateral arm clamp**: on horizontal contacts (`|n.z| < 0.6`) involving a wheeled vehicle (`is_wheeled_vehicle`), clamp vertical lever arm `r.z` to `±0.22 m` around CG.
    - **Coupled tractor-trailer 3-DOF ball-and-socket kingpin constraint** (`HitchConstraintInput`): solved jointly inside the same 8 velocity + 4 Split Impulse iterations at world anchor `(p_tr, p_tl)` (`C = p_tl - p_tr = 0`, 3x3 effective mass inverse solved analytically via Cramer/cofactor in `f64`), replacing dead retail `car_hitch_impulse` (whose `i21888` flag is never set and which reads stale `mat1792` fields).
  - **Split Impulse depenetration (4 iterations)**: `dt`-normalized `target_sep_vel = min((depth - 0.015) * 0.28 / dt, 6.0)` accumulated strictly in `(pseudo_vel, pseudo_omega)` so real velocities get zero phantom bounce, with roll/pitch attenuated (`0.15x`) on wheeled vehicles.
- **Alternatives considered**:
  - Independent 1D tangent clamps: rejected (anisotropic square friction cone causes unnatural yaw drag on angled slides).
  - Calling retail `car_hitch_impulse`: rejected (dead code; `hitch.i21888` is never set nonzero anywhere in OpenKOR).

### Decision 4: Three-Phase Vehicle Tick (`Phase A -> Phase B -> Phase C`) in `NativeWorldHost`
- **Choice**: In `Modern` mode ONLY (`Classic` stays 100% untouched), restructure `NativeWorldHost::step_frame` around three clean phases so all downstream retail hooks fire in the exact same tick without overwriting or leaking state:
  - **Phase A (Per-vehicle `Car_V` + static wall/trigger sweep + free movers)**:
    - Each active vehicle runs `car_step_pre` -> `vehicle_frame_step` (`Car_V`) -> `car_step_post` -> `car_54ef20` (`item_apply_84_with_hit` / `tractor_move`), stopping *before* `car_after_physics`, `car_hits_and_frame`, `vehicle_record_history`, and `sleep_cache`.
    - `drain_pending_tree_knocks()` and awake free movers (`FallingTree`, `ParkedCar`, `TrashBox`, `SceneryEvent`) run their static sweeps.
    - Inside `Modern` static sweeps (`sweeps.rs`, `item_step.rs`, `body_motion.rs`):
      1. Skip legacy concave `sweep_neighbours` (`box_point_contacts`).
      2. Keep `item_point_contacts` (signs, lamps, trees, race gates) and `sweep_points` (walls, guardrails, terrain, static tree knock triggers).
      3. Suppress grazing upward road-seam snags (`normal.z > 0.7`, closing speed `< 1.5 m/s`) ONLY when `contact_mode_3588 == 0` (so `first_vals[pt_idx]` indexes `first_pts` validly, never `active_pts`), the mover is an upright wheeled `VehicleBody` (`mat500.m[8] > 0.7` and `!tipped`), so flipped/tumbling trucks never lose ground contacts.
      4. Resolve wall impacts (`normal.z <= 0.7`) via `solve_static_wall_contact`, advance the substep base pose (`mat548`/`mat644` or continuation pose `mat1888`) to `mat1792` with remaining `rem_dt` and project remaining `frame_move_3148` out of already-hit wall normals so vehicles slide smoothly along guardrails instead of restarting every substep from pre-frame `mat548`.
      5. Bypass `moving_item_step_history_unwind` on `Modern` wall hits, commit valid `mat1792` (with room transition update via `lookup_room_with_flag`) on substep budget exhaustion, and restrict `settle_body` `RestPose` rollback to upward support surfaces (`q912.normal.z > 0.6`).
  - **Phase B (`resolve_modern_body_collisions()` joint multi-body island)**:
    - Runs across all active collidable movers in deterministic `MoverId` order (excluding helicopters and `move_mode == 0`).
    - Broadphase skips: `a == b`, coupled `attached_body` pairs (handled via 3-DOF kingpin constraint instead of self-collision), sleeping-vs-sleeping pairs, bounding-sphere misses, and **trailer-local unhitched docking corridor** for `(Tractor, Trailer)` pairs (when both are unhitched, `front_tr · front_tl > 0.85`, relative speed `< 4.0 m/s`, trailer-local saddle offset has `|dx_lat| < 1.1 m`, `-3.5 m < dy_lon < 0.8 m`, `|dz| < 1.2 m`, and tractor cab front does not penetrate trailer front bulkhead).
    - High-speed anti-tunneling: if `|(v_A - v_B)| * dt > 0.5 * min_extent` and `t = 1.0` misses (or penetrates deeply), run a 3-step TOI bisection on `t ∈ (0, 1]` between `mat548` and `mat500` to catch fast grazing/head-on impacts cleanly.
    - **Remote MP vehicles (`net_slave_372 != 0`)**: participate in PGS using their **real mass & inertia** (never `inv_mass = 0` concrete walls), apply solved velocity/depenetration **only to the local body**, and emit the remote `net_id` hit notification (matching `item_send_contact`).
    - **Wall-guarded Split Impulse depenetration**: add `SceneQueryKind::StaticSegment` to `host.rs` + `native_scene.rs` (`cast_with_terrain(rid, QueryFlags(0), &mut q)` with `unpack_hit(&q, r, true)`, ignoring dynamic movers!). Before committing each dynamic body's Split Impulse `dpos`, probe `StaticSegment` from center & bounding corners along `dpos` (+`0.02 m` margin); if blocked by a static wall, skip/clamp that body's translation.
    - **Exact `MoverFleet` + `CabFleet` state synchronization**:
      - Convert solved world angular velocity `omega_world` -> body-local `local_spin = R^T * omega_world` -> world angular momentum `world_spin = R * (I_local * local_spin)`.
      - Update `MovingBodyState` via `set_velocity` / `set_spin` (updating `vel`, `local_spin`, `world_spin`), room transition via `lookup_room_with_flag`, and `set_frame` + `place_world`.
      - Sync `CabFleet`: call `cabs.set_position(cid, vel, host)` (which writes `cab.pose.vel_64` linear velocity!), `cabs.set_velocity(cid, world_spin)` (which writes `cab.pose.world_spin_76` angular momentum & `body_spin_88`!), and for pose shifts call a dedicated `CabFleet::apply_collision_shift(cid, room, &new_mat, delta_pos)` that translates `mat16`, `mat2304`, `mat2256`, `mat2352`, `snap.mat10736`, `wheel_hubs_100`, and `wheels[i].point` without clobbering `surface_grip_9840`/`rough_load_9872` (falling back to `cabs.put_down(cid, 1, ...)` for large shifts `> 0.15 m` or yaw shifts `> 0.05 rad`).
      - Wake sleeping movers (`state_1200 = 1`, `settled_1192 = 0`, and wake `VehicleBody` sleep cache) when `total_normal_impulse > 50.0 N·s`.
      - Set contact metadata (`q912.point`, `q912.normal`, `q912.hit_mover`, `q912.hit_node`, `flags_892 |= 1 | 2`, `flags_896 |= 1 | 2`, `last_contact_904 = now`, `last_body_contact_3144 = now`, `step_flags_3464 |= 8`) and dispatch `vehicles.car_hit(car, rep_point, total_impulse_ns, ...)` once per struck vehicle with total accumulated impulse vector `J` in `N·s` (`|J| > 150.0 N·s`).
  - **Phase C (Per-vehicle finalization)**:
    - Run `car_after_physics` (`car_update_cargo`, cab rock recoil, `car_hit_events` for crash SFX/lamps, `fleet.item_rest` clearing `flags_892 = 0`, `car_give_way`, `car_pack_state`), `car_hits_and_frame` (consuming `pending_20600` for police pursuit/fines and syncing `AiWorld` matrix), `car_body_step_post_awake` (`sleep_cache`), and `vehicle_record_history`.
    - Because `car_give_way` in `car_after_physics` resets `pending_20600 = 0` at `physics_step.rs:148`, preserve `pending_20600` written during Phase B's `car_hit` (or skip redundant `car_give_way` overwrite in Phase C when Phase B already set `pending_20600 != 0` on the same tick) so `car_hits_and_frame` reliably triggers police pursuit/fines!

### Decision 5: `openkor.ini` `[PHYSICS]`, `OpenKorCliShadow`, Dedicated `UiAction`, and Replay/Oracle Isolation
- **Choice**:
  - Persist `[PHYSICS] collision_solver=modern|classic` in `openkor.ini` (`OpenKorSettings::default()` = `Modern`, orthogonal to `GraphicsPreset::apply_preset`).
  - Add `collision_solver: Option<CollisionPhysicsMode>` to `OpenKorCliShadow` (`openkor_settings.rs`) so `--collision-solver` never clobbers disk `openkor.ini` when other settings are saved; manual toggle in `GraphicsPanel` row 25 clears the shadow; `"ПО УМОЛЧАНИЮ"` resets `collision_solver = Modern` and clears the shadow.
  - Emit dedicated `UiAction::SetOpenKorCollisionSolver(CollisionPhysicsMode)` (mirroring `SetOpenKorCameraFeel` / `SetOpenKorDisplayHudPolish`) instead of widening `SetOpenKorGraphics`.
  - Add `LiveGameSession::sync_effective_collision_mode(&mut self)` computing `Classic` whenever `playing_replay.is_some() || recording_replay.is_some()`, called on init, world-load completion, `SetOpenKorCollisionSolver`, replay start/stop/EOF, and recording finalize.
  - Keep `MoverFleet::default()` and `openkor-headless` defaulting to `Classic`, and add opt-in `--collision-solver` / `OPENKOR_COLLISION_SOLVER` to `openkor-headless` so automated scenarios can verify both `Classic` parity and `Modern` retail stability.

## Risks / Trade-offs

- **[Risk] Splitting `step_active_vehicles()` in `Modern` mode diverges from `Classic` execution order** → Mitigation: keep the existing `Classic` loop completely untouched behind `if self.world.core.fleet.collision_solver() == CollisionSolverMode::Classic`; only the `Modern` branch uses Phase A / B / C.
- **[Risk] `car_after_physics` calls `car_give_way` which resets `pending_20600 = 0` before `car_hits_and_frame` reads it** → Mitigation: guard `car_give_way` in Phase C (when `Modern` Phase B already computed fault for the current tick) so `car_hits_and_frame` receives the exact Phase B fault verdict.
- **[Risk] `CabFleet` next-tick overwrite or stale wheel contact recoil after Split Impulse shift** → Mitigation: always update `vel_64` via `cabs.set_position`, `world_spin_76`/`body_spin_88` via `cabs.set_velocity` (converting `omega_body -> L`), and shift both cab matrices and `wheels[i].point` cleanly via `CabFleet::apply_collision_shift` (or `put_down(cid, 1, ...)` for larger shifts).
- **[Risk] Coupled tractor-trailer kingpin drift under heavy pileup** → Mitigation: solve the 3-DOF ball-and-socket kingpin constraint jointly inside the same PGS + Split Impulse island.
- **[Risk] Unhitched tractor ghosting through parked semi-trailer front/sides** → Mitigation: restrict docking exemption to a tight trailer-local corridor (`|dx_lat| < 1.1 m`, `-3.5 m < dy_lon < 0.8 m`, `|dz| < 1.2 m`, `front_dot > 0.85`, `rel_speed < 4.0 m/s`, cab front clear of trailer bulkhead).
- **[Risk] `SceneQueryKind::StaticSegment` exhaustiveness across mock `SceneHost` implementations** → Mitigation: update every `SceneHost` match arm in `openkor-world` tests and `native_scene.rs` in the same task.
- **[Risk] Remote MP cars acting like immovable walls or missing collision packets** → Mitigation: solve with remote real mass/inertia, apply only to local mover, and emit the remote `net_id` hit notification.
