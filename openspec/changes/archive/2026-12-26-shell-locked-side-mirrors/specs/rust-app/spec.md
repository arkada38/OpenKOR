## MODIFIED Requirements

### Requirement: Frustum-Culled True 3D RTT Side Mirrors Across Retail and `.glb` Cabins
`LiveWorldRenderer` SHALL render frustum-culled pre-scene `ForwardHemi` 3D RTT side mirrors under non-`Classic` presets: depth-disabled painter-ordered cab-FOV-aligned, shell-locked 3D quads (glass + sRGB bezel, `phys_w.max(1e-4)` aspect guard, physical `shell_dist / phys_dist` scaling, truck-donor sizing, optional CubeMap overrides) for non-`.glb` cabins without `look_t` warping, `MirrorGlassL`/`R` for `.glb`, retail 2D in `Classic`, and unchanged top mirror.

#### Scenario: Turning cab camera preserves exact 3D mirror perspective across trucks and passenger cars while frustum-culling offscreen mirrors
- **WHEN** `LiveWorldRenderer` renders a retail `ZilCab` (portrait mirrors), a retail passenger car (landscape mirrors), and a `.glb` cabin in Modern mode at forward (`0°`), left-turn (`+50°`), and rearward (`180°`) cab look angles, and then switches to `GraphicsPreset::Classic`
- **THEN** in Modern mode each visible side mirror renders via pre-scene `ForwardHemi` RTT with aspect-matched projection (`(phys_h / phys_w.max(1e-4)).clamp(0.25, 4.0)`), non-`.glb` Pass 5.25b quads render glass-then-sRGB-bezel on the cabin shell with `z_enable = false` (no world depth Z-clipping, no duplicate `last_side_mirrors` HUD overlay) and exact `1 / z_view` perspective without `look_t` width warping, rearward `180°` skips both side mirror RTT passes via frustum culling, `Classic` switches back to retail 2D `m16\mirrLL/RL.msk` and frees RTT targets, and Oracle v2 simulation state remains bit-exact unchanged

## ADDED Requirements

### Requirement: Retail Cab-FOV Side-Mirror Alignment and Cabin-Shell Depth Locking
In non-`Classic` presets for non-`.glb` cabins, `LiveWorldRenderer` SHALL remap side-mirror rays at `Drivers_neck_Angles` (`90°` + `50/768` top bar -> `4:3` cab FOV), derive equal-height right pitch (`atan(tan(pitch_L) * D_L / D_R)`), clear A-pillars via a cached 1° `CabinWindowMap` (unless manually overridden), snap quads onto the cabin shell, and scale identical L/R mirrors by `shell_dist / phys_dist` (with truck-donor sizing for `BUS`/`GAZELLE`) for zero sway drift.

#### Scenario: Truck mirrors lift into windows, narrow cars clear the A-pillar, sway parallax matches the shell, and Classic/.glb stay untouched
- **WHEN** `LiveWorldRenderer` resolves Modern 3D side mirrors for retail `ZilCab` (cylinder and active CubeMap), `OffroadCab`/`OkaCab` (narrow-yaw passenger cars), and `BmwCab`, evaluates head-sway translation (`Δhead`) across Pass 1.5 frustum culling and Pass 5.25b rendering, and switches to `Classic` or an active `.glb` cabin
- **THEN** Pass 1.5 and Pass 5.25b share the exact same shell-locked quad (`hypot(x, y) == cab_radius` on cylinder shells; `max(|x|, |y|, |z|) == half_extent` on CubeMap shells), `ZilCab` left/right mirrors sit inside their side windows rather than below the door sill, narrow passenger cars and thick A-pillar trucks (`Peterbilt`, `International`, `Mack`, `Bus`, `Gazelle`) clear their A-pillars/frames via `CabinWindowMap`, the right mirror preserves its smaller angular size (`shell_dist / phys_dist`) and equal mounting height, mirror and window frame shift identically under head sway, Pass 1.5 RTT world cameras stay at the true exterior vehicle offset, and `Classic` 2D scissor rects and `.glb` `MirrorGlassL/R` meshes remain unchanged

### Requirement: Optional CubeMap `[MIRROR_L]` / `[MIRROR_R]` Live Placement Overrides
When a native CubeMap cabin (`CubeMapCabinBank`) is active in non-`Classic` presets, `LiveWorldRenderer` SHALL apply any present `[MIRROR_L]` / `[MIRROR_R]` override from `cabin_cube.ini` (disabling both Pass 1.5 RTT and Pass 5.25b when `enabled = false`, overriding `yaw_deg`/`pitch_deg`/`width`/`height`/`tilt_deg`, and snapping onto the CubeMap cube face) and reflect edits immediately on `Ctrl+F5` / `F11` `[x] АвтоКаб` hot reload.

#### Scenario: CubeMap mirror overrides reposition, resize, disable, and hot-reload side mirrors on the cube shell
- **WHEN** a CubeMap cabin active in Modern preset defines `[MIRROR_L]` (`yaw_deg`, `pitch_deg`, `width`, `height`, `tilt_deg`) and `[MIRROR_R]` (`enabled = 0`) in `cabin_cube.ini`, and later updates `[MIRROR_L]` and reloads
- **THEN** the left mirror quad snaps onto the CubeMap cube face at the configured direction, angular dimensions, and tilt across both Pass 1.5 culling and Pass 5.25b drawing, the disabled right mirror skips both Pass 1.5 RTT rendering and Pass 5.25b drawing cleanly, and reloading `cabin_cube.ini` applies the updated coordinates on the next frame
