# rust-physics Specification (Delta: modern-collision-solver)

## ADDED Requirements

### Requirement: Beveled Convex Hull Collider Construction
`openkor-physics` SHALL build deterministic watertight convex polyhedron colliders from CG-space half-space planes (`n·p + d <= 0`) and local bounds with optional 45-degree XY corner chamfering for wheeled vehicles and safe box/sphere fallback on empty or degenerate inputs, using `#![forbid(unsafe_code)]` and `openkor-math` only.

#### Scenario: Sloped tractor planes and fallback bounds produce snag-free beveled hulls
- **WHEN** a collider is built from a tractor's sloped cab/rear-deck planes with XY corner beveling, and another is built from empty/degenerate planes with valid bounds
- **THEN** both colliders yield watertight convex polyhedra with finite outward unit face normals, CCW face winding, deduplicated edge directions, positive bounding radii, and chamfered XY corners with zero concave pockets.

### Requirement: 3D SAT and 4-Point Contact Manifold Narrowphase
`openkor-physics` SHALL detect overlaps between convex hulls and spheres via 3D SAT (face axes with face-over-edge bias plus guarded edge-edge cross axes) and clip face contacts via Sutherland-Hodgman into at most 4 maximally-spread manifold points, with glancing lateral deflection for shallow corner clips between nearly-parallel upright vehicles.

#### Scenario: Side-by-side contact yields multi-point manifold and parallel rear-corner clip deflects sideways
- **WHEN** two vehicles overlap side-by-side by `0.10 m`, and when an overtaking tractor's rear corner clips an adjacent parallel car's front corner by `0.08 m`
- **THEN** the side-by-side collision returns a laterally oriented normal with 2–4 well-spread contact points, and the rear-corner overtake clip deflects predominantly sideways instead of returning a longitudinal braking normal.

### Requirement: Joint Sequential Impulse (PGS), Kingpin Constraint, and Split Impulse Solver
`openkor-physics` SHALL jointly solve colliding rigid-body pairs and coupled 3-DOF tractor-trailer kingpin constraints over deterministic velocity iterations (clamped normal impulses, velocity-thresholded restitution, radial 2D Coulomb friction cone, and lateral vertical arm clamping) plus `dt`-normalized Split Impulse depenetration without injecting bounce energy.

#### Scenario: Heavy truck vs compact car, 3-car pileup, coupled trailer, and resting overlap solve cleanly
- **WHEN** a 12 t truck rear-ends a 1.5 t car at 20 m/s, three queued cars collide in one tick, a coupled tractor-trailer takes a side impact, and two resting cars overlap by `0.20 m`
- **THEN** linear momentum is conserved across mass ratios, chain impulse propagates through the queue in one tick, the kingpin joint stays tightly coupled, and the resting overlap produces zero real-velocity bounce while generating separating Split Impulse shifts.

### Requirement: Anti-Catapult Static Wall Contact Impulse Solver
`openkor-physics` SHALL provide a 1-body static wall/guardrail impulse solver using physically grounded restitution (`0.12` above closing slop) and low sliding friction (`0.18`), clamping the vertical lever arm on horizontal wheeled-vehicle impacts so low bumper/skirt wall scrapes slide smoothly without rolling or launching the chassis upward.

#### Scenario: High-speed guardrail scrape slides without vertical launch or excessive roll
- **WHEN** a 9 t truck moving 30 m/s forward and 3 m/s laterally strikes a vertical guardrail at a low bumper contact point `1.0 m` below CG
- **THEN** inward lateral velocity is removed, forward speed stays above 28 m/s, vertical velocity remains near zero, and roll angular velocity stays bounded.
