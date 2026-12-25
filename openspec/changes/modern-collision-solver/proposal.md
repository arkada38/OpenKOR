# Proposal

## Why

Retail *Hard Truck 2: King of the Road* (`v8.0`) — and OpenKOR's current 1:1 parity collision layer — resolves vehicle collisions by tracing up to 20 discrete body points against concave `hit_<Vehicle>` B3D meshes (`box_point_contacts`), feeding one contact per substep into a damped `* 0.2` 1D impulse formula (`bodies_impulse`) with a 4-substep cap that rolls back the entire frame pose (`mat500 = mat548`) on exhaustion, and scraping static walls with hardcoded `mu = 2.0` friction and unclamped low-bumper lever arms. In practice this makes tractors like the ZIL dead-stop whenever their protruding rear taillight bar (`BackBumper1`) clips another vehicle, glues side-by-side trucks together, and catapults vehicles off guardrails.

Replacing the body-vs-body and body-vs-wall collision layer with a deterministic modern convex-hull SAT + 4-point Contact Manifold + joint Sequential Impulse (PGS) + Split Impulse solver (including a 3-DOF fifth-wheel kingpin joint inside the island) — while preserving `Car_V` suspension/drivetrain feel, trailer hitching, damage/FX/AI/police hooks, and an opt-in `Classic` fallback — fixes snagging, sticking, mass-ratio, and guardrail-catapult failures across every vehicle without breaking retail saves, replays, or `openkor-oracle`.

## What Changes

- **Pure-Rust Modern Rigid-Body Collision Engine (`openkor-physics`)**:
  - Introduce `CollisionSolverMode` (`Classic` | `Modern`) and a deterministic `#![forbid(unsafe_code)]` module `crates/openkor-physics/src/collision_solver.rs` depending solely on `openkor-math` (`f64` internal precision, `safe_sqrt`/`safe_acos`, zero `HashMap`/`HashSet`, zero external crates).
  - Build watertight beveled `ConvexHull` colliders from CG-space retail half-space `planes` (`n·p + d <= 0`) and normalized local `box_bounds` (with 45-degree XY corner chamfering for wheeled vehicles and sphere/box fallbacks), completely removing concave B3D `hit_<Vehicle>` pockets (such as ZIL's rear taillight bar).
  - Implement 3D Separating Axis Theorem (SAT) narrowphase with face-contact preference, Sutherland-Hodgman polygon clipping reduced to up to 4 maximally-spread manifold points, closest-segment edge-edge fallback, convex-sphere / sphere-sphere support, and parallel-overtake glancing corner deflection.
  - Implement a joint multi-body Iterative Sequential Impulse (PGS) velocity solver (8 iterations, true radial 2D Coulomb friction cone, velocity-thresholded restitution, anti-catapult vertical lever-arm clamping on horizontal wheeled-vehicle impacts, plus 3-DOF ball-and-socket kingpin constraints for coupled tractor-trailers) paired with a `dt`-normalized Split Impulse (4 iterations) positional depenetration solver that resolves overlap without injecting phantom bounce energy.
  - Implement a physically accurate 1-body static wall/guardrail contact solver (`solve_static_wall_contact`) with realistic sliding friction (`mu = 0.18` vs retail `2.0`), velocity-thresholded restitution, and CG-height lateral torque clamping.
- **Phased World & Multi-Body Collision Integration (`openkor-world`)**:
  - Add `collision_solver: CollisionSolverMode` (default `Classic` on `MoverFleet::default()` / `NativeWorldHost` so headless tests, `openkor-headless`, and Oracle v2 stay bit-exact unless enabled), lazy `hull_dirty` cached `ConvexHull` on `MovingBodyState`, and a dedicated static-only ray query `SceneQueryKind::StaticSegment` (`QueryFlags(0)` ignoring dynamic movers).
  - In `Modern` mode during per-vehicle static stepping (`item_apply_84_with_hit` / `tractor_move`):
    - Skip legacy concave `sweep_neighbours` (`box_point_contacts`) so body-vs-body collisions are solved jointly and symmetrically.
    - Guard grazing road-seam filtering (`normal.z > 0.7`, upright non-tipped vehicle, low closing speed) with proper `contact_mode_3588 == 0` indexing so `Car_V` retains wheel-ground support while flipped/tumbling vehicles still collide safely with terrain.
    - Route static wall contacts through `solve_static_wall_contact`, advance the substep base pose to `mat1792` with remaining `rem_dt` so vehicles slide smoothly along guardrails instead of restarting from `mat548`, bypass retail `history_unwind`, restrict `settle_body` `RestPose` rollback to upward support surfaces (`normal.z > 0.6`), and preserve all retail sharp-point triggers (signs, lamps, trees, race gates).
  - Split `step_active_vehicles()` in `Modern` mode into **Phase A** (vehicle `Car_V` + static wall sweeps and awake free movers), **Phase B** (`resolve_modern_body_collisions()` joint island solve + `CabFleet` velocity/angular-momentum/pose+wheel sync + `car_hit`), and **Phase C** (`car_after_physics`, `car_hits_and_frame`, `vehicle_record_history`, `sleep_cache`) so damage switches, crash/scrape SFX (`hit_slots`), cab recoil, police guilt (`pending_20600`), AI matrix sync, and MP state packing all observe the collision in the exact same tick without `flags_892` leakage.
  - Inside `resolve_modern_body_collisions()`:
    - Deterministic `MoverId`-ordered pair broadphase excluding self, coupled `attached_body` pairs (coupled via a 3-DOF kingpin constraint inside the same PGS island instead of dead `car_hitch_impulse`), helicopters, sleeping-vs-sleeping pairs, and a tight trailer-local unhitched tractor-under-trailer kingpin docking corridor.
    - High-speed anti-tunneling (`3–4` step TOI bisection between `mat548` and `mat500` when closing displacement exceeds `0.5 * min_extent`).
    - Realistic mass-ratio interaction with remote MP vehicles (`net_slave_372 != 0`): solve with remote vehicle's real mass/inertia, apply results only to the local body, and emit the remote `net_id` hit notification.
    - Wake sleeping dynamic movers (`VehicleBody`, `ParkedCar`, `TrashBox`, `FallingTree`) on impact, guard Split Impulse depenetration with `SceneQueryKind::StaticSegment` so bodies are never pushed through walls, and pass exact accumulated impulse `J` (`N·s`) once per struck vehicle into `car_hit`.
- **User Preferences, Settings UI, CLI & Replay Safeguard (`openkor-ui`, `openkor-app`, `docs/`)**:
  - Persist `[PHYSICS] collision_solver=modern|classic` in `openkor.ini` (never `TRUCK.INI`; zero `serde`/`toml`; defaults to `modern` in interactive `OpenKorSettings::default()`, tracked cleanly through `OpenKorCliShadow` and orthogonal to `GraphicsPreset`).
  - Expose a live `"Физика столкн."` (`"Современная"` / `"Классическая"`) toggle row in the shared scrollable Settings panel (`GraphicsPanel` in both Main Menu and in-game ESC modal) via a dedicated `UiAction::SetOpenKorCollisionSolver`, plus `--collision-solver <modern|classic>` in `openkor` and optional `--collision-solver` / `OPENKOR_COLLISION_SOLVER` in `openkor-headless` (still defaulting to `Classic`).
  - Centralize effective-mode synchronization in `LiveGameSession` so `.tr` replay playback and `.tr` replay recording automatically force `Classic` (even if the user edits the UI toggle mid-replay) and restore the user's preference afterward.
  - Record intentional deviation `DEV-049` in `docs/DEVIATIONS.md` and update the `openkor.ini` section list (`[PHYSICS]`) in `AGENTS.md`.
- **Pure-Rust & 4-OS Portability**:
  - Fits cleanly inside OpenKOR's acyclic 18-crate DAG (`openkor-math -> openkor-physics -> openkor-world -> openkor-app`; `openkor-ui` remains strictly leaf-only), `#![forbid(unsafe_code)]`, zero new external dependencies, deterministic iteration (`BTreeMap`/sorted `Vec`), VFS-only config I/O, running identically on Windows (`x64`/`ARM64`), Linux (`x64`/`ARM64`), macOS (`ARM64`/`x64`), and Android (`ARM64`).

### Out of Scope

- Replacing or retuning `Car_V` wheel suspension, tyre grip curves, drivetrain, steering geometry, or fifth-wheel `solve_hitch` spring/damper mechanics outside collision island coupling.
- Continuous Collision Detection (CCD) time-of-impact root-finding against arbitrary static B3D triangle meshes.
- Procedural mesh deformation / soft-body crumple physics beyond dispatching impulses into retail damage zones (`car_hit`).
- Modifying retail binary file formats (`.pl1`, `.tr`, `.b3d`, `vehicle.tech`, `TRUCK.INI`) or multiplayer wire protocol (`kNetProtocolVersion`).
- Changing `openkor-oracle` baseline expectations or breaking `Classic` bit-exact simulation parity.

## Capabilities

### New Capabilities
- None (all requirements extend existing crate-level capabilities).

### Modified Capabilities
- `rust-physics`: Add `CollisionSolverMode`, beveled `ConvexHull` construction, 3D SAT + Sutherland-Hodgman 4-point Contact Manifold narrowphase (with parallel glancing corner deflection and sphere support), iterative Sequential Impulse (PGS) + Split Impulse island solver with 3-DOF kingpin joint constraints, and 1-body static wall impulse solver.
- `rust-world`: Add `CollisionSolverMode`, lazy `ConvexHull` caching, `SceneQueryKind::StaticSegment`, Modern static-wall substep continuation and `settle_body` guard, and phased `step_active_vehicles()` integrating the joint `resolve_modern_body_collisions()` island pass before `car_after_physics` / `car_hits_and_frame`.
- `rust-ui`: Add leaf `CollisionPhysicsMode`, `[PHYSICS] collision_solver` persistence in `openkor.ini` with `OpenKorCliShadow` tracking, dedicated `UiAction::SetOpenKorCollisionSolver`, and the `"Физика столкн."` row in `GraphicsPanel`.
- `rust-app`: Wire `OpenKorSettings.collision_solver`, `--collision-solver` CLI override (`openkor` and opt-in `openkor-headless`), centralized `.tr` replay playback/recording `Classic` guard, `DEV-049` in `docs/DEVIATIONS.md`, and `[PHYSICS]` in `AGENTS.md`.

## Impact

- **Crates modified**: `openkor-physics`, `openkor-world`, `openkor-ui`, `openkor-app`.
- **Dependencies**: Zero new workspace crates or third-party dependencies; strictly `#![forbid(unsafe_code)]` and headless domain layering preserved.
- **Documentation**: `docs/DEVIATIONS.md` (`DEV-049`), `AGENTS.md` (`openkor.ini` `[PHYSICS]` section).
- **Compatibility**: `Classic` mode remains 100% bit-exact for `.tr` replays, `openkor-headless`, and Oracle v2; `.pl1` saves, `TRUCK.INI`, and multiplayer protocol stay unchanged.
