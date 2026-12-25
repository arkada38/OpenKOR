# Spec Delta

## ADDED Requirements

### Requirement: Frustum-Culled True 3D RTT Side Mirrors Across Retail and `.glb` Cabins
`LiveWorldRenderer` SHALL render frustum-culled pre-scene `ForwardHemi` 3D RTT side mirrors under non-`Classic` presets: drawing depth-disabled painter-ordered fixed-meter 3D mirror quads (glass + sRGB asymmetric bezel, aspect-matched projection) at vehicle `p0`/`p2` for retail `CABINES.B3D` cabins without `look_t` warping, binding live RTT textures to `MirrorGlassL`/`MirrorGlassR` for `.glb` cabins, preserving retail 2D mirrors in `Classic`, and keeping the top HUD mirror unchanged.

#### Scenario: Turning cab camera preserves exact 3D mirror perspective across trucks and passenger cars while frustum-culling offscreen mirrors
- **WHEN** `LiveWorldRenderer` renders a retail `ZilCab` (portrait mirrors), a retail passenger car (landscape mirrors), and a `.glb` cabin in Modern mode at forward (`0°`), left-turn (`+50°`), and rearward (`180°`) cab look angles, and then switches to `GraphicsPreset::Classic`
- **THEN** in Modern mode each visible side mirror renders via pre-scene `ForwardHemi` RTT with aspect-matched projection, retail Pass 5.25b quads render glass-then-sRGB-bezel with `z_enable = false` (no world depth Z-clipping, no duplicate `last_side_mirrors` HUD overlay) and exact `1 / z_view` perspective without `look_t` width warping, rearward `180°` skips both side mirror RTT passes via frustum culling, `Classic` switches back to retail 2D `m16\mirrLL/RL.msk` and frees RTT targets, and Oracle v2 simulation state remains bit-exact unchanged

### Requirement: Live 3D `.glb` Cabin Integration, Hybrid Retail Hood/Wipers, 360° Look, and `b3d_to_glb` Tool
`LiveWorldRenderer` and `LiveGameSession` SHALL mount `cabins/<Prefix>/cabin.glb` in `Pass 5.5` (`CabMsaa` + always-on `ForwardHemi` for all non-`Classic` presets) with read-only `SceneOverrides` depth-enforced hybrid `retail_b3d` or `glb` hood/wipers, forward-gated `glass_env.txr` upload and capture, 360° wrapped `CabLookLimits`, unified `Ctrl+F5` / `F11` / wall-clock `0.5 s` auto-reload, `Classic` teardown, and `tools/b3d_to_glb.py`.

#### Scenario: 3D GLB cabin integrates with retail hood damage, non-clustered Custom preset, rearward rain guard, hot reload, and Classic bypass
- **WHEN** a live session mounts a `cabins/Zil/cabin.glb` mod in Modern and `Custom` (`clustered_lighting = false`) modes, rotates the cab camera across `±180°`, toggles rain while looking rearward, triggers `DamageFCKey` hood tear-off, invokes `Ctrl+F5` / wall-clock `0.5 s` auto-reload after modifying `cabin.ini`, and toggles `Modern → Classic`
- **THEN** hybrid `ZilCapot` and `retail_b3d` wipers write depth cleanly (`noz` overridden) and `ZilCapot` hides on max front damage, `ForwardHemi` activates even under `Custom`, camera yaw wraps seamlessly across `±180°`, both `upload_textures_guarded` and `capture_env_post_scene` freeze while looking rearward, hot reload picks up changes cleanly (safe no-op when `mtime_nanos == 0`), `Classic` unloads all `Cabin3dBank` GPU resources and restores vanilla `ZilCab`, `tools/b3d_to_glb.py` resolves `kind 18` links + `COMMON.RES` palettes to export a valid ZIL `.glb`, and Oracle v2 trajectories stay bit-exact
