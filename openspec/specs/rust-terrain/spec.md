# rust-terrain Specification

## Purpose

Pure-Rust headless terrain tile addressing, startup trig/linear lookup tables, DirectX error name formatting, ROAM geometry/priority/frame math, grid/heightfield/view/collision math, gradient noise tables, and procedural foliage (`crates/openkor-terrain`), bridged via `crates/legacy-ffi` to `src/terrain/` and verified differentially by `test_terrain`.

## Requirements

### Requirement: Pure-Rust Headless Terrain Crate Layering and Safety
The `crates/openkor-terrain` crate SHALL declare `#![forbid(unsafe_code)]`, inherit workspace lints, depend strictly on `openkor-math`, forbid stdout/stderr printing and randomized hash iteration order, contain zero legacy decompiled identifiers or direct OS filesystem I/O, and compile cleanly across Windows, Linux, macOS, and Android.

#### Scenario: Workspace safety and layering audit passes with openkor-terrain
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `python tools/rust_audit.py` run
- **THEN** `openkor-terrain` compiles with zero warnings, declares `#![forbid(unsafe_code)]`, depends strictly on `openkor-math`, and reports zero audit violations

### Requirement: 3x3 Diagonal Tile Addressing and Cell Indexing Parity
`crates/openkor-terrain` SHALL map arbitrary `u32` grid coordinates `(x, y)` onto the 3×3 257×257 terrain tile index (`0`, `1`, or `2`) and flat cell index `(x % 257) * 257 + (y % 257)` using wrapping `u32` subtraction matching, including diagonal corners and border coordinates without debug overflow panics.

#### Scenario: Tile selector matches retail 3x3 layout across seams, corners, and large u32 inputs
- **WHEN** `Tiles_Table`, `Tile_Height`, and `Tile_Normal` evaluate interior points, tile seams (`256`, `257`, `513`, `514`, `770`), diagonal corners (`tx == 0 && ty == 2`, `tx == 2 && ty == 0`), border rows/columns (`tx == 3 || ty == 3`), and out-of-range `u32` inputs (`x >= 1028`, `u32::MAX`)
- **THEN** the selected tile slot (`0`, `1`, `2`) and cell offset match identically with zero overflow panics

### Requirement: Startup Tables and DirectX Error Name Formatting Parity
`crates/openkor-terrain` SHALL generate the 360-entry degree sine/cosine tables (`Tables_InitSin` → `g_mc_cosine.v`, `Tables_InitCos` → `g_mc_sine.v`), the 300-entry pre-incremented `f64` linear ramp (`Tables_InitLinear`), retail startup constants, and format all 169 DirectX/DirectDraw/App error codes plus `"Unknown Error #<low16>"` matching `Grd_DxErrorName`.

#### Scenario: Lookup tables and DirectX error formatting match retail C++
- **WHEN** `Tables_InitSin`, `Tables_InitCos`, `Tables_InitLinear`, and `Grd_DxErrorName` run on known codes (including `DD_OK`, `D3DERR_MAXTRIX_GETDATA_FAILED`, `DDERR_CONFLICTINGTEXTUREFILTER`, `APPERR_NOTFOUND`), unknown codes, small buffers (`size == 1`, truncated), and null/zero buffers
- **THEN** generated table entries match retail IEEE-754 values, `Grd_DxErrorName` returns `0` on null/zero size and `1` otherwise with exact NUL-terminated truncation (`size == 1` leaves buffer untouched as in retail)

### Requirement: Camera Normalization, Geometry Helpers, and Dirty Frame UVs
`crates/openkor-terrain` SHALL implement raw `f64` direction normalization (`GridBase_SetCameraAndOrigin`), unsigned grid coordinate midpoint (`Gs_Mid`), unsigned `is_fine_depth` (`depth >= 10u32`), `Circle_Outside`, `Point_InWedge`, unified `u32 as f64` triangle bounding circles (`Fs_Circle`/`Gn_Circle`/`Grid_NewCell`), `cell_height_error` (preserving `-0.0`), and `GridMesh_Frame` dirty vertex UVs.

#### Scenario: Normalization, bounding circles, height error, wedges, and dirty UVs match retail numerics
- **WHEN** `GridBase_SetCameraAndOrigin`, `Circle_Outside`, `Point_InWedge`, `triangle_bounding_circle`, `cell_height_error`, `grid_coord_midpoint`, and `dirty_vertex_uvs` run across standard, inside-circle, wedge-boundary, `-0.0`, `NaN`, and large-coordinate inputs
- **THEN** all outputs match including mixed `f64`/`f32` rounding and `-0.0` sign preservation

### Requirement: ROAM Refinement Priority and Step-Decision Parity
`crates/openkor-terrain` SHALL implement `GridCamera_NodePriority`, `GridCamera_PairPriority`, unified `cell_node_priority` (`GridMesh_Reprioritise`/`Grid_RefreshPriorities`/`Grid_NewCell`), `work_edge_refresh_priority` (returning unrounded `f64` for retail `f32 != f64` trigger parity), `split_node_priority` (`Grid_NewSplit` single/pair paths), and `refine50_step` (`GridMesh_Refine50` with `0.0002_f64` threshold).

#### Scenario: Priority bands, f32-vs-f64 thresholds, and Refine50 actions match retail numerics
- **WHEN** priority and refinement functions run across `dd <= 0`, `< 50`, `50..500`, `500..1500` (inside/outside near and far wedges), `> 1500`, `depth < 8`, `depth >= deepestLevel`, `NaN`, single vs paired edges, `top_deferred_prio == 0.0002_f32` (`< 0.0002_f64`), and `cell_count > max_dist`
- **THEN** returned priorities match, `work_edge_refresh_priority` preserves `f32 != f64` reprioritization triggers, and `refine50_step` selects `RemoveEdge` for `0.0002_f32` and matches

### Requirement: Sound Terrain FFI Bridge and Differential CTest Target
`crates/legacy-ffi/src/terrain.rs` and `crates/legacy-ffi/include/openkor_ffi.h` SHALL expose only non-unwinding `extern "C"` exports using C primitives, `#[repr(C)]` PODs, and opaque handles (`Ht2TerrainNoiseTables` create/destroy, zero `bool` fields/callbacks, `Option` callback checks, `ptr::write` on uninitialized buffers, paired layout assertions, null/disjoint guards, zero unused exports), keep `terrain_bridge.cpp` minimal, and verify all five `src/terrain/*.cpp` units in `test_terrain`.

#### Scenario: test_terrain, test_terrain_script, test_marine, and regression oracle pass
- **WHEN** `cargo test --workspace`, `ctest --output-on-failure` on Windows ARM64/x64/ARM64-dbg and Linux ARM64, and `tools/run_scenarios.py` (`3/3` scenarios + `.pl1` save round-trip) run
- **THEN** `test_terrain` links all five `src/terrain/*.cpp` units without `terrain_bridge.cpp`, `test_terrain_script`, `test_marine`, and `test_marine_core` pass, and all oracle checks pass with zero diffs and no `crash.txt`

### Requirement: Terrain Grid Config, Vertex Synthesis, Camera Following, and Water Split Parity
`crates/openkor-terrain` SHALL implement retail `TerrainGridConfig` defaults (`Grid61c0f0_Construct`), `TGridMesh_Build` grid parameters and `Tb_CellA` rounded-A bounding circle, `GridNode_Midpoint`, `TGridCamera_NodePriority` (`f64` return with `f32` far-wedge deltas), `TGrid_MakeNode` vertex synthesis, `TGrid_ViewEdges`, `TGrid_FollowCamera` (`gx: f64` vs `gy: f32`, preserving `dirty` when unchanged), and `Tgr_AddTriangle` water-level classification.

#### Scenario: Grid config, vertex synthesis, camera follow, priority, and water split match retail numerics
- **WHEN** `Grid61c0f0_Construct`, `GridNode_Midpoint`, `TGridCamera_NodePriority`, `TGrid_MakeNode`, `TGrid_FollowCamera`, `Tgr_AddTriangle`, `Tb_CellA`/`Tb_CellB`, and `TGridMesh_Build` parameter helpers run across standard, step-jump (`< 2*step` vs `>= 2*step`), unchanged `dirty`, zero-direction `NaN`, far-wedge, below/at/above water, and `NaN` inputs
- **THEN** all outputs match identically and `TGrid_MakeNode` retains its `g_tileNormal724378` update

### Requirement: Terrain Heightfield Decoding, Tile Normals, and Surface Sampling Parity
`crates/openkor-terrain` SHALL decode 257×257 16-bit tile heights (`Tile_ReadHeights`), compute 771×771 neighbor-slope tile normals in strict `(i = 0..771, j = 0..771)` order with host PRNG level-normal tilt (`Terrain_ReadTiles`), unify 3×3 tile lookups in `TGrid_Height`/`Terrain_Sample`, interpolate 4×4 checkered triangle heights (`Terrain_HeightAt`/`Grid_HeightAt`, `450.0` outside), and bilinearly blend 4×4 normals without renormalization (`Terrain_NormalAt`, `(0, 0, 1)` outside).

#### Scenario: Height decoding, 771x771 tile normals, height sampling, and normal blending match retail
- **WHEN** `Tile_ReadHeights`, `Terrain_ReadTiles`, `Terrain_HeightAt`, `Grid_HeightAt`, and `Terrain_NormalAt` run across tile seams, 3x-aliased normal cells, `i == 0`/`j == 0`/`770` edges, both checker diagonal parities (`diag == 0`/`1`, `tri == 2`/`3`), row edges (`fv == 0.0`/`1.0`), level-normal PRNG tilt, and out-of-bounds/`NaN` coordinates
- **THEN** decoded heights, generated normals, sampled heights, and blended normals match

### Requirement: Terrain View Detail, Visibility, Focus Planning, and Ground Collision Parity
`crates/openkor-terrain` SHALL implement `Terrain_SetDetail` (`< 5` clamped to `0` and IEEE `+inf` steps), `Terrain_InView` (60-unit margin and retail `NaN` polarity), `TerrainView_Move` quick vs drain/override look planning, `TerrainView_Place` bounds check (preserving retail `hf` on Y and `NaN` behavior), `Ground_SweepSphere` with explicit probe offsets and `e2.cross(e1)` upward normal, and `Terrain_SegmentHits` 5-meter stepping (safe `n = 0` on `NaN`).

#### Scenario: View detail, visibility, move/place planning, and sphere/segment collision match retail
- **WHEN** `Terrain_SetDetail`, `Terrain_InView`, `TerrainView_Move`, `TerrainView_Place`, `Ground_SweepSphere`, and `Terrain_SegmentHits` run across low-detail (`n < 5`), margin edges, quick vs far/aa-fixed-point moves, inside/outside/equidistant/`NaN` placements, real `(0.1, 0, 0)`/`(0, 0.1, 0)` and zero probe offsets, and grazing/penetrating/behind/multi-step collision segments
- **THEN** all outputs and decisions match while preserving original v8.0 baseline oracle parity

### Requirement: Stateful Terrain Gradient Noise Tables Parity
`crates/openkor-terrain` SHALL provide an owned zero-global `NoiseTables` implementing stateful multi-call `Noise_Seed` (preserving `perm[256]` across consecutive reseeds and mirroring `perm`, `grad`, `sign`, `kind`, and `scale_bits` across indices `256..512`, `DEV-024`) and `Noise_Lattice`/`Noise_Lattice2` returning raw IEEE-754 float bits with `wrapping_neg()` safety on `i32::MIN`.

#### Scenario: Consecutive reseeds and negative/extreme lattice coordinates match retail and original v8.0 baseline
- **WHEN** `Noise_Seed` runs multiple times sequentially (as in `Terrain_CreateDecals`) and `Noise_Lattice`/`Noise_Lattice2` evaluate positive, negative, zero, `i32::MIN`, `z > 1` (`i in 256..512`), and unseeded table inputs (including zero/negative mock RNG outputs)
- **THEN** unit gradients, signs, kinds, scales, and raw bit patterns mirror cleanly across `256..512` (`kind[256 + i] == kind[i]` and `scale_bits[256 + i] == scale_bits[i]`), zero signed-overflow panics occur, and host PRNG advancement matches

### Requirement: Procedural Plant Vertex Generation and Foliage Placement Parity
`crates/openkor-terrain` SHALL implement `Patch_AddPlant` vertex synthesis for types `0..=8` (rejecting `< 0` and `> 8`, parity mirroring, unmasked retail ARGB packing from three `Fx_Scale75` shades) and `Terrain_PlacePlants` grass/tree sweeps (`Vec3::AXIS_Z.cross(f3)` side vector, snow/tree height bands, `n.x < 0.2 && n.y < 0.2` slope check, `stepX` jitter, per-vertex decal clamping, and up to 10 solid near-tree AABBs) while keeping D3D7 draw and scene attachment in C++.

#### Scenario: Plant quads, grass/tree sweeps, solid near-tree cap, and null zero-capacity decals match original v8.0 baseline
- **WHEN** `Patch_AddPlant` runs on types `0..=8` (odd/even parity) and invalid types `-1`/`9`, and `Terrain_PlacePlants` runs across non-zero yaw, grass (`h < 457`), `h == 457`, flat/steep trees (including negative normals), partial capacities, `grassNx == 0` (`+inf` step), null zero-capacity decals, and sparse/10-cap solid trees
- **THEN** emitted decal vertices, colors, counts, `Fx_Scale75` call counts, solid tree bounds, and lazy room attachment match `src/terrain/terrain.cpp` and preserve oracle parity
