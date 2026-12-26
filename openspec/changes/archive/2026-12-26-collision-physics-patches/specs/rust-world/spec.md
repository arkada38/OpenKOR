## ADDED Requirements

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
