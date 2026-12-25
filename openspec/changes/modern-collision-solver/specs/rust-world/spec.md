# rust-world Specification (Delta: modern-collision-solver)

## ADDED Requirements

### Requirement: Selectable Collision Solver Mode, Lazy Hull Cache, and Static-Only Ray Query
`MoverFleet` SHALL expose a configurable `CollisionSolverMode` defaulting to `Classic`, lazily cache each body's beveled convex hull (invalidated on plane, point, model, and `.pl1` load updates, decoding retail `box_bounds` order `[minX, maxX, maxY, minY, maxZ, minZ]` and sphere movers safely), and `SceneHost` SHALL provide `SceneQueryKind::StaticSegment` ignoring dynamic movers.

#### Scenario: Classic default, lazy cache invalidation, and static-only depenetration probe work cleanly
- **WHEN** a `MoverFleet` spawns a vehicle, updates planes or loads a `.pl1` save, and probes a static wall next to an adjacent dynamic vehicle via `SceneQueryKind::StaticSegment`
- **THEN** default mode remains bit-exact `Classic`, dirty hulls rebuild deterministically on `Modern` use without stale bounds, and `StaticSegment` hits only static walls/terrain while ignoring neighboring dynamic movers.

### Requirement: Modern Static-Wall Substep Continuation and Sharp-Trigger Preservation
In `Modern` mode, per-vehicle stepping SHALL skip `sweep_neighbours`, resolve static walls via the modern wall solver, advance the substep base pose along hit walls (bypassing retail `history_unwind`), restrict `settle_body` `RestPose` rollback to upward support (`normal.z > 0.6`), suppress grazing upright road-seam snags safely, and preserve all sharp triggers (signs, lamps, trees, race gates).

#### Scenario: Guardrail sliding, flipped-truck ground contact, and roadside props work reliably
- **WHEN** an upright vehicle scrapes a guardrail at speed and hits a sign, tree, or race gate, and a flipped truck (`tipped != 0`) tumbles across terrain
- **THEN** the upright vehicle slides along the guardrail without snapping back to `mat548` or catapulting, roadside props and race gates still trigger identically, and the flipped truck retains solid ground contacts.

### Requirement: Phased Joint Multi-Body Collision Pass with Cab Sync and Full Event Delivery
In `Modern` mode, `NativeWorldHost` SHALL run vehicle/mover stepping before `car_after_physics`/`car_hits_and_frame`, solve active movers jointly via SAT + PGS + 3-DOF kingpin + wall-guarded Split Impulse (with high-speed TOI bisection, tight trailer-local docking corridor, remote-MP mass ratio + hit broadcast, sleeper waking, `CabFleet` velocity/angular-momentum/pose+wheel sync, and `car_hit`), then finalize `car_after_physics` and `car_hits_and_frame`.

#### Scenario: ZIL overtake, pileup, trailer coupling, MP contact, and police guilt/SFX all work in one tick
- **WHEN** in `Modern` mode a ZIL rear-corner clips an adjacent car, a truck hits a sleeping parked car or remote MP vehicle, and an unhitched tractor backs into a semi-trailer kingpin corridor
- **THEN** the ZIL glides past without dead-stopping, `CabFleet` keeps updated velocity/spin/wheels without next-tick overwrite, `car_hit`/`car_hit_events`/`car_give_way` fire damage, SFX, and police guilt in the same tick without `flags_892` leak, remote MP impacts broadcast hits with true mass ratio, and trailer coupling succeeds cleanly.
