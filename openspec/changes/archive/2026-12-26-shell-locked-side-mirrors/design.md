# Design: Shell-Locked 3D Side Mirrors & CubeMap Mirror Anchors

## Context

See `proposal.md` — Why for problem motivation.

Current relevant architecture:
- `crates/openkor-world/src/catalog.rs` already decodes every vehicle's `tvCameraPosition1` (`rec.point(0)`), `tvCameraPosition3` (`rec.point(2)`), `OV` (`cg_offset_396`, adjusted by `av_sink` into `player_view.camera_origin_604()`), and `Drivers_neck_Angles` (`rec.gauge_params_2056[15..22]`, where `[15]` = left full turn in degrees e.g. `+45°..+75°` and `[21]` = right full turn e.g. `-60°..-75°`; see `DEFAULT_DRIVERS_NECK_ANGLES` in `crates/openkor-world/src/tch.rs`).
- `crates/openkor-app/src/live_game/renderer/passes.rs` computes `PlayerMirrorGeom` (`compute_player_mirror_geom`), runs Pass 1.5 (`render_side_mirror_rtt_passes`) to render offscreen `ForwardHemi` RTTs when the side-mirror AABB intersects the cab frustum, and runs Pass 5.25b (`render_cab_side_mirrors_pass`) strictly before Pass 5.5 (`render_cab_interior_pass`) with `z_enable = false` so the cabin shell naturally occludes the mirrors.
- `crates/openkor-app/src/live_game/renderer/passes.rs` also caches each retail cabin's measured cylinder shell radius (`CachedRetailCylinderInfo::cab_radius`, from direct `VertexGroup` descendants of `cab.cab_root`) in `self.retail_cylinder_cache`, and passes `half_extent = info.cab_radius.max(0.5)` into `CubeMapCabinBank::render`.
- `crates/openkor-render/src/cubemap_cabin.rs` parses `COMMON/cabs/<Prefix>/cabin_cube.ini` via `openkor-formats::ini` over `Vfs` and already reloads it atomically on `Ctrl+F5` / `F11` `[x] АвтоКаб`.

## Goals / Non-Goals

**Goals:**
- Eliminate all head-sway / bump parallax drift between Modern 3D side mirrors and the adjacent retail cylinder or CubeMap window frame.
- Match retail `v8.0` vertical and lateral mirror placement inside the side windows across all 28 retail cabins (lifting low truck mirrors like ZIL and clearing the left A-pillar on narrow-yaw passenger cars like `Offroad`, `Oka`, `Gazelle`).
- Preserve natural depth scale (right mirror stays smaller than left mirror) and natural 3D foreshortening when turning the driver's head.
- Keep Pass 1.5 frustum culling and Pass 5.25b rendering mathematically guaranteed to use the exact same 3D quad, and preserve RTT reflection aspect ratio even for compact shell-scaled or `cabin_cube.ini` mirrors.
- Allow CubeMap cabin remasters to optionally override or disable left/right mirror placement in `cabin_cube.ini` with live hot reload.

**Non-Goals:**
- Modifying `GraphicsPreset::Classic` 2D scissor-rect side mirrors (`side_mirror_outward_offset` stays untouched).
- Modifying `.glb` 3D cabins (`Cabin3dBank`), WGSL shaders, SSBO counts, or simulation/physics/Oracle crates.
- Changing the world-space position of the Pass 1.5 rear-view RTT camera (`pm.delta + mounted_off`).

## Decisions

### 1. Crate Layering, `#![forbid(unsafe_code)]`, Determinism, and 4-OS Portability
- `openkor-render` (`src/cubemap_cabin.rs`, `src/formats_upload.rs`, `src/lib.rs`) gains a pure-Rust `CubeMapMirrorOverride` data struct (with manual `Default` setting `enabled: true`), `[MIRROR_L]`/`[MIRROR_R]` parsing in `CubeMapCabinManifest::parse`, `CabinWindowMap` (1° `240 × 70` angular transparency grid built once per cabin from CubeMap PNG alpha or retail cylinder cutout tiles), `SceneAssetBank::decode_material_cutout_mask`, and read-only `CubeMapCabinBank::active_mirror_override` / `active_window_map` getters. No new dependencies, no `unsafe`, no `HashMap` iteration, no platform-specific code.
- `openkor-app` (`src/live_game/renderer/passes.rs`, `src/live_game/tests.rs`) hosts all projection/shell-locking math using standard IEEE-754 `f32` pure functions with finite/epsilon guards. Zero headless domain crates (`openkor-math`, `openkor-physics`, `openkor-world`, `openkor-ai`, `openkor-oracle`) are modified, so Oracle v2 determinism and 4-OS portability (Windows, Linux, macOS, Android) are preserved unconditionally.

### 2. Retail `90° -> Cab 4:3` Mirror Ray Remapping (`remap_retail_mirror_ray`)
- **Problem**: Retail `v8.0` authored `tvCameraPosition1/3` for a `90°` (`tan = 1.0`) 2D projection centered on the full screen (`H/2`), whereas the cab camera renders at retail `4:3` baseline `kCabViewScaleX = 1.6` (`tanX = 0.8`), `kCabViewScaleY = 1.2` (`tanY = 0.6`) below a `50 px` top HUD bar (`50 / 768` at `1024×768`).
- **Choice**: Carry per-vehicle `neck_left_deg` and `neck_right_deg` on `PlayerMirrorGeom` with signed range guards:
  - `neck_left_deg`: accept `rec.gauge_params_2056[15]` if `v.is_finite() && (10.0..=120.0).contains(&v)`, else `+60.0`.
  - `neck_right_deg`: accept `rec.gauge_params_2056[21]` if `v.is_finite() && (-120.0..=-10.0).contains(&v)`, else `-65.0`.
- In the Modern 3D path (`remap_retail_mirror_ray`):
  1. Compute `modern_outward_x = pm.outward_x + if pm.passenger { 0.06 } else { 0.0 }` (adds 6 cm door-stalk clearance strictly in the Modern 3D path so `Oka`/`Offroad`/`Gazelle` clear their `-42°/-43°` A-pillars while leaving `Classic`'s `side_mirror_outward_offset` bit-identical).
  2. Form `eye_to_mirror = Vec3::new(off.x + side_sign * modern_outward_x, off.y, off.z) - pm.cam_origin` and compute calibrated physical mirror distance `phys_dist = physical_side_mirror_distance(bbox_width_m, is_left, passenger)` (`D_L = 1.20 m`, `D_R = 2.35 + t * 1.65 m` for trucks/truck-donor cabins like `BUS`/`GAZELLE`, `0.85 / 1.55 m` for passenger cars), plus equal-height right-mirror elevation `pitch_R = atan(tan(pitch_L) * (D_L / D_R))`.
  3. Rotate `eye_to_mirror` (`d`) into the full-neck-turn camera frame `ang = neck_deg.to_radians()` (`c = ang.cos()`, `s = ang.sin()`):
     - `lk_x = d.x * c + d.y * s`
     - `lk_y = -d.x * s + d.y * c`
     - `lk_z = d.z`
  4. When `lk_y > 0.1`, remap from `90°` full-screen projection into retail `4:3` cab FOV with the `50 / (768 - 50)` top-bar vertical bias:
     - `nx = lk_x * 0.8`
     - `nz = ((50.0 / 718.0) * lk_y + (768.0 / 718.0) * lk_z) * 0.6`
     - Rotate `(nx, lk_y, nz)` back to cab space via exact inverse Z rotation (`ang`):
       - `out_x = nx * c - lk_y * s`
       - `out_y = nx * s + lk_y * c`
       - `out_z = nz`
     - `remapped_ray = Vec3::new(out_x, out_y, out_z)`
  5. Otherwise (`lk_y <= 0.1`) fall back to `remapped_ray = eye_to_mirror`.
- **Alternative considered**: Hardcoding a per-vehicle lookup table of 39 offsets. Rejected because the analytical projection remap derives directly from retail `vehicle.tech` data (`tvCameraPosition`, `OV`, `Drivers_neck_Angles`) and automatically supports custom/modded vehicles too.

### 3. Cabin-Shell Depth Locking (`CabinMirrorShell`) with Angular-Size Preservation
- **Problem**: `cab.cab_view_mat` translates the driver's head by `Δhead` during `cab_eye_frame` seat bounce and `cab_sway`. Any mirror sitting at `R_mirror ≠ R_shell` drifts relative to the adjacent window frame on every bump.
- **Choice**: Define `CabinMirrorShell`:
  - Guard degenerate rays first: if `!remapped_ray.x.is_finite() || !remapped_ray.y.is_finite() || !remapped_ray.z.is_finite() || (remapped_ray.length() as f32) < 1e-4`, return `None` (never place a mirror at `(0, 0, 0)` inside the driver's eye).
  - Normalize `dir = remapped_ray.normalized()`.
  - `CabinMirrorShell::Cylinder { radius }` for retail `CABINES.B3D` cabins (`radius = info.cab_radius`, fallback `1.75` if `<= 0.25`): snap `dir` to `shell_anchor = dir * (radius / dir.x.hypot(dir.y).max(0.01))`.
  - `CabinMirrorShell::Cube { half_extent }` for active CubeMap cabins (`half_extent = info.cab_radius.max(0.5)`, matching `CubeMapCabinFrameState::half_extent` identically): snap `dir` to `shell_anchor = dir * (half_extent / dir.x.abs().max(dir.y.abs()).max(dir.z.abs()).max(0.01))`.
  - Compute `shell_dist = (shell_anchor.length() as f32).max(0.1)` and scale the identical physical left/right mirror dimensions (`0.18 × 0.44 m` trucks/truck-donor cabins, `0.16 × 0.11 m` passenger cars, clamping incidence angle to `±75°` and cropping `m16\mirrlh.msk`'s baked `x = 168` 1-px right-edge artifact to `166/169`) by `shell_dist / phys_dist`.
  - When no manual `[MIRROR_L]`/`[MIRROR_R]` direction override is set, query the cabin's cached 1° `CabinWindowMap` (`fit_mirror_in_window`) to minimally nudge A-pillar/frame-occluded mirrors into transparent glass (horizontal-first cost `1.0×` vs vertical `2.5×`), leaving already-clear mirrors (`vis >= 0.90`) untouched.
  - Because `shell_anchor` lies on the exact same 3D surface as the painted window edge (while rendered strictly before Pass 5.5 with `z_enable = false` for clean A-pillar occlusion), any head sway `Δhead` shifts mirror and window frame identically (zero drift), while the right mirror remains naturally smaller than the left mirror at equal mounting height and retains 3D foreshortening on head turns.
- **Lazy cache warmup**: `active_cabin_mirror_shell(&mut self, graph: &SceneGraph, cab_root: NodeId, vfs: Option<&dyn Vfs>, need_retail_window_map: bool) -> CabinMirrorShell` queries/populates `self.retail_cylinder_cache` read-only from `graph` (only decoding/rasterizing the retail `CabinWindowMap` when needed — skipped for `.glb` cabins owning both mirrors or active CubeMap cabins with their own `active_window_map()`), so Pass 1.5 on frame 0 matches Pass 5.25b and Pass 5.5 identically.
- **Alternative considered**: Subtracting head translation from the mirror view matrix. Rejected because that would glue the mirror to the driver's head instead of the cabin shell, causing the mirror to still slide against the swaying window frame.

### 4. Shared Pass 1.5 / Pass 5.25b Quad Resolver, RTT Aspect Guard, & CubeMap `[MIRROR_L]`/`[MIRROR_R]` Schema
- Both `render_side_mirror_rtt_passes` (Pass 1.5) and `render_cab_side_mirrors_pass` (Pass 5.25b) call a single pure helper `resolve_modern_side_mirror_quad(...) -> Option<SideMirrorQuad3d>`.
- In Pass 1.5 (`render_side_mirror_rtt_passes`), relax `unclipped_fov_w: (phys_h / phys_w.max(0.05)).clamp(0.25, 4.0)` to `(phys_h / phys_w.max(1e-4)).clamp(0.25, 4.0)` so compact shell-scaled or `width = 0.04` `[MIRROR_L]`/`[MIRROR_R]` overrides never squash the reflection aspect ratio.
- When a CubeMap cabin is active and `cubemap_cabin.active_mirror_override(is_left)` returns `Some(ov)`:
  - If `!ov.enabled`, return `None` (skips both Pass 1.5 RTT rendering and Pass 5.25b drawing, saving GPU cost).
  - Derive `(base_yaw, base_pitch)` from `remapped_ray` (`base_yaw = remapped_ray.x.atan2(remapped_ray.y)`, `base_pitch = remapped_ray.z.atan2(remapped_ray.x.hypot(remapped_ray.y))`), substitute any present `ov.yaw_deg` / `ov.pitch_deg` (radians; sign conventions: `yaw_deg` `+right`/`-left` matching `tools/cubemap_cab.py`, `pitch_deg` `+up`/`-down`), reconstruct unit `dir = Vec3::new(p.cos() * y.sin(), p.cos() * y.cos(), p.sin())`, snap onto `CabinMirrorShell::Cube`, and apply optional `ov.width` / `ov.height` (meters at `1.0 m` reference distance, multiplied by `shell_dist`) and `ov.tilt_deg` (positive = inward toe-in toward the driver on both sides, matching `right = (cos(tilt), if is_left { sin(tilt) } else { -sin(tilt) }, 0)`).
- `CubeMapCabinManifest` keeps `schema_version = 1` so existing `cabin_cube.ini` files remain valid without changes. All 6 keys in `[MIRROR_L]` / `[MIRROR_R]` are optional; a section with none of those 6 keys produces `None`; when any key is present and `enabled` is omitted, `enabled` defaults to `true`.
- Note on RTT camera: Pass 1.5's `mirror_forward_world` continues to use `pm.delta + Vec3::new(off.x + side_sign * pm.outward_x, off.y, off.z)` in exterior truck coordinates so the rear-view reflection itself stays faithful and never clips inside the truck hull.

## Risks / Trade-offs

- **[Risk] Mirror quad edges extend slightly in front of / behind a curved cylinder or cube corner when tilted by `tilt_deg`** → **Mitigation**: Pass 5.25b draws with `z_enable = false` strictly before Pass 5.5, so depth fighting is impossible and the center sits exactly on the shell surface; `±0.10 m` edge depth offset produces negligible (< 1 px) parallax under typical `±0.05 m` cabin sway.
- **[Risk] A vehicle with zero, wrong-sign, or corrupt `Drivers_neck_Angles` in a mod `.tch`** → **Mitigation**: Signed range guards (`10.0..=120.0` left, `-120.0..=-10.0` right) fall back cleanly to `+60.0°` / `-65.0°`, `lk_y <= 0.1` falls back to raw `eye_to_mirror`, and zero/non-finite rays return `None`.
- **[Risk] Existing unit tests for `build_retail_3d_side_mirror_quad` or `side_mirror_outward_offset`** → **Mitigation**: Keep `side_mirror_outward_offset` unchanged and keep `build_retail_3d_side_mirror_quad` cleanly callable (delegating to an explicit-size builder) while adding comprehensive unit tests covering retail projection remap, shell locking (cylinder & cube), sway parallax invariance, RTT aspect preservation for small widths, and `[MIRROR_L]`/`[MIRROR_R]` parsing/hot-reload.
