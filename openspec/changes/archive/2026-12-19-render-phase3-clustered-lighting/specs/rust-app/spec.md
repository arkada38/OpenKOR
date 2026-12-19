# Spec Delta: rust-app

## ADDED Requirements

### Requirement: Live Clustered Lighting Integration, Multi-View Culling, Storm Lightning, and Cab-Space Local Lights
`LiveWorldRenderer` and `LiveGameSession` SHALL sync `clustered_lighting` and `RenderDebugView` into `RenderEngine`, gather directional (sun/moon/downward lightning), reworked vehicle, and per-view `OffscreenLamps` lights, run error-safe clustered culling for main and mirror views, transform nearby world lights into `cam_origin`-centered `Pass 5.5` cab space (`ForwardHemi`), and preserve bit-exact Oracle invariance.

#### Scenario: Live clustered multi-view frame lights world, mirrors, foliage, and 3D cabin with Oracle invariance
- **WHEN** `LiveGameSession` runs with `clustered_lighting = true` (e.g., `High` preset) across day, dusk/tunnels (with active brake/reverse lights), night (with offscreen streetlamps ahead and behind in mirrors, socket-origin headlights without Layer 1 road decals, and police sirens), and storm lightning alongside an unrendered headless session
- **THEN** main world, terrain, marine, vehicles, transparents, water, and rear-view mirrors render via Clustered Forward+ with hemisphere ambient and downward storm lightning pulses (skipping per-draw `extra_lights` sorting), `Pass 5.5` transforms nearby non-player-headlight world lamps via `p_world.transform_point(&truck_inv_rot) - cam_origin` onto the dashboard/steering wheel, toggling `Classic` restores 8-light retail parity cleanly, `F11` reports full clustered light counts and switches debug views live, and every `OracleFrameSnapshot` matches headless stepping bit-for-bit
