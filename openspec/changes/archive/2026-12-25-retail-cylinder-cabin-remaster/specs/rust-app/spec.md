## ADDED Requirements

### Requirement: Per-Cabin Measured Widescreen-Safe Retail Cylinder Look Clamping
`LiveWorldRenderer`, `LiveGameSession`, and `CameraFeelState` SHALL measure each retail cabin's cylinder angular arc read-only from its direct `VertexGroup` descendants (with a `3°` safety margin) and clamp discrete side-look and combined `slewed_discrete_yaw + free_yaw` inside Hor+ frustum-safe bounds when `!classic_mode && !cabin_3d.has_active_cabin() && aspect > 1.34`, always subtracting `Cab_EyeFrame`'s unclamped retail yaw while leaving `4:3`, `Classic`, and 360° `.glb` cabins unchanged.

#### Scenario: Combined discrete and mouse look stays inside measured cylinder walls on 16:9 and 21:9 without double-yaw
- **WHEN** `LiveGameSession` and `LiveWorldRenderer` evaluate full left/right look (`look_dir = ±2`) combined with maximum mouse-look and look-to-apex on retail `ZilCab` (`±118°` arc) and narrowest `GazelCab` (`±115.7°` arc) at `16:9`, `21:9`, and `4:3` across Modern, `Classic`, and 360° `.glb` modes
- **THEN** on `16:9` and `21:9` in Modern retail cylinder mode the combined camera yaw (`effective_cab_look_yaw` and `cab_view_mat`) never lets `|yaw| + half_hfov` exceed the cabin's measured cylinder wall minus `3°` (no double-yaw stacking and no rear void), `4:3` and `Classic` preserve exact retail `±90°`, and 360° `.glb` cabins wrap freely across `±180°`

### Requirement: Live Retail Cylinder Rain-Glass Curving, Unconditional Modern `ForwardHemi`, and Night Backlighting
In all non-`Classic` presets (including `Custom` with `clustered_lighting = false`), `LiveWorldRenderer::render_cab_interior_pass` SHALL enter `ForwardHemi`, swap the compiled retail `Glass` batch read-only to the cached `32×8` curved cylinder mesh with live `env_kind == 3` refraction `uv1`, drive `emissive_gain_override` and a warm night interior fill light (within the 16-light budget) from time-of-day and headlights, bypass all overrides in `Classic`, and keep `openkor-oracle` bit-exact.

#### Scenario: All 28 retail cabins curve rain glass and ZilCab renders night-only emissive gauges across Modern, Custom, and Classic
- **WHEN** `LiveGameSession` runs against retail `COMMON/CABINES.B3D` (probing all 28 `*Cab` roots) and renders `ZilCab` with loose HD `COMMON/txr/CabZil_*.png` + `*_emissive.png` across rainy `16:9` daylight (headlights off), `23:00` night (headlights on), `Custom` (`clustered_lighting = false`), and `Classic`, alongside an unrendered headless session
- **THEN** all 28 retail cabins resolve a valid `32×8` curved rain-glass mesh (`cab_radius` from direct `VertexGroup` descendants only), daytime emissive gauges stay off, `23:00` night illuminates `*_emissive.png` dials and warm interior fill even under `Custom` (`clustered_lighting = false`), `Classic` restores untouched retail `.txr` tiles and flat `Glass`, and every `OracleFrameSnapshot` matches headless bit-for-bit

### Requirement: Seam-Free Offline Barycentric Retail Cabin Tile Remaster Tool (`tools/remaster_cab_tiles.py`)
The repository SHALL provide a pure-Python tool (`tools/remaster_cab_tiles.py`) that parses any of the 28 retail cabins from `--game-dir`, stitches multi-island and 90°-rotated UV atlases via per-triangle barycentric rasterization (`stitch`), remasters/upscales faithfully while preserving non-cylinder UV islands (needles, wheels), and emits seam-free `COMMON/txr/<stem>.png` plus PBR sidecars (`slice`/`remaster`) without committing retail assets.

#### Scenario: Barycentric remaster tool round-trips ZilCab with intact rotated A-pillar, gauge needles, and window alpha
- **WHEN** `uv run python tools/remaster_cab_tiles.py --game-dir <retail_game> --cabin ZilCab --out-dir <tmp_mod>` executes against retail `COMMON/CABINES.B3D` and `COMMON/CABINES.RES`
- **THEN** the tool writes deterministic 4× `COMMON/txr/CabZil_*.png` (including intact 90°-rotated left A-pillar and intact gauge needle UV regions in `CabZil_14.png`, edge-dilated window alpha cutouts, and seamless borders), paired `_normal.png`, `_roughness.png`, and dial-masked `_emissive.png` sidecars, passes self-validation (`--self-test`), and loads in OpenKOR with zero warnings
