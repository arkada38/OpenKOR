# rust-marine Specification

## Purpose

Provides the pure-Rust headless water/waves subsystem (`crates/openkor-marine`) replacing C++ `src/marine/` calculations while preserving exact retail numerics, deterministic PRNG draw ordering, `#![forbid(unsafe_code)]` safety, and 4-OS portability across Windows, Linux, macOS, and Android.

## Requirements

### Requirement: Headless pure-Rust `crates/openkor-marine` crate invariants
`crates/openkor-marine` SHALL declare `#![forbid(unsafe_code)]`, inherit `[lints] workspace = true`, depend strictly on `openkor-math`, contain zero `HashMap`/`HashSet`, zero `println!`/`eprintln!`, and zero legacy decompiled identifiers, and pass `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test`, and `tools/rust_audit.py`.

#### Scenario: Workspace safety and layering audit passes with `openkor-marine`
- **WHEN** `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `python tools/rust_audit.py` run
- **THEN** `openkor-marine` compiles with zero warnings, declares `#![forbid(unsafe_code)]`, depends only on `openkor-math`, and reports zero audit violations

### Requirement: Startup defaults, degree trig tables, and refinement math parity
`openkor-marine` SHALL implement `MarineConfig::default_limits`, `mat4_identity`, retail degree-lookup trigonometry (`angle_sine`/`angle_cosine` matching), coordinate mapping (`map_x`/`map_y`/`unmap`), `triangle_weight`, `surface_weight`, `reflection_uv`, `ripple_height`, and `material_update_frame` with exact observable parity to `src/marine/marine_startup.cpp`, `src/marine/refinement_math.cpp`, and.

#### Scenario: Differential parity of refinement weights, reflection UVs, ripple height, and material animation
- **WHEN** C++ `MarineGrid_TriangleWeight`, `MarineGrid_SurfaceWeight` (both with second triangle and with `hasSecond == 0` / null second-triangle pointers), `MarineGrid_ReflectionUV` (including negative and near-zero `rz`), `MarineGrid_RippleHeight`, `MarineMaterial_UpdateFrame` (signed `i32` duration including `0` and negative values), `MarineGrid_SetTime`, `MarineInit_Identity`, and `MarineInit_DefaultLimits` delegate to `openkor_marine_*` FFI across standard, behind-camera, depth-capped, near-zero-Z, high-amplitude vs low-amplitude ripple, and wrap-around tick inputs
- **THEN** outputs match the pre-migration C++/ reference formulas within floating-point parity (exact for integers and `u32` bit patterns), null second-triangle pointers are never dereferenced when `hasSecond == 0`, and `frame_duration == 0` / extreme angles do not panic

### Requirement: Wave vertex generation, foam burst emission, and triangle index output parity
`openkor-marine` SHALL implement wave-displaced and flat vertex generation, lazy 17-particle foam emission, `g_mv_normal` writeback, and `[a, c, b]` triangle index output for `MarineGrid_UpdateVertex`, `MarineGrid_WriteVertex`, and `MarineGrid_EmitTriangle`, reading only initialized 12-byte vertex positions for pending checks (`99999.8984375f` / `NaN`) and resolving duplicate vertex IDs once.

#### Scenario: Pending vertices resolve once, update normal strictly on wave resolution, and emit foam particles in exact retail order
- **WHEN** `MarineGrid_EmitTriangle` processes pending vertices (including `NaN`) at `depth > 7` (wave path) and `depth <= 7` (flat path), including degenerate triangles with duplicate vertex IDs and crests exceeding `0.95`
- **THEN** only the initialized 12-byte vertex position is read during pending checks, each pending vertex is resolved at most once, `g_mv_normal` updates only when `depth > 7` and at least one vertex was pending (matching the last resolved wave vertex's normal), `can_add_particles` is strictly short-circuited when `height <= 0.95`, foam particles emit in the exact 17-point retail offset sequence once allowed, and indices append in `[a, c, b]` order to `indices1` (`depth > 7`) or `indices0` (`depth <= 7`)

### Requirement: Grid camera tracking, random direction noise, initial mesh topology, and trim orchestration
`openkor-marine` SHALL implement `desired_work`, `track_camera`, in-place `build_random_directions` (exact 15-bit host PRNG sequence and cross-call `perm[256]` persistence), `compute_initial_grid_spec` + zero-allocation `emit_initial_grid_topology` / `fill_initial_grid_topology` (column-major points, checkerboard windings, neighbor indices), and live-re-reading `trim_grid` orchestration with retail error hooks.

#### Scenario: Initial grid topology, random directions, and live-mutating trim match retail geometry and PRNG consumption
- **WHEN** `MarineMesh_ConstructGrid` (including non-square retail `4500 x 2000` -> `10 x 5` grids), `MarineGrid_BuildRandomDirections` (across repeated calls), and `MarineGrid_Trim` (including both `first` and `last` rings) delegate to `openkor-marine`
- **THEN** initial grid bounds, step sizes, column-major vertex coordinates (`id = x * (ny + 1) + y`), checkerboard triangle windings, and symmetric neighbor links (`left->right == self`, `right->left == self`, `opp->opp == self`) match `src/marine/mesh_construct.cpp`, `trim_grid` re-reads live child/edge links across `refine_branch`/`create_edge` mutations and preserves `g_gridTrimLimit`, and `build_random_directions` consumes the exact same C `rand()` sequence so headless oracle runs (`menu_idle`, `short_drive`, `ai_traffic`) and `.pl1` save round-trip pass on Windows ARM64 and x64

### Requirement: Sound C-ABI FFI bridge and C++↔Rust differential test suite
`crates/legacy-ffi/src/marine.rs` and `crates/legacy-ffi/include/openkor_ffi.h` SHALL expose only C primitives and `#[repr(C)]` PODs (zero `bool` in structs or callbacks, POSIX-macro-safe field names such as `srand_u32`), upfront callback validation, direct `ptr::write` initialization of uninitialized C output buffers, paired Rust `size_of`/`offset_of!` and C++ `static_assert` layout guards, file-local `extern "C" { static ... }` C++ callbacks, and standalone CTest target `test_marine`.

#### Scenario: FFI layout guards, null-callback panics, and `test_marine` pass across all 64-bit targets
- **WHEN** `cargo test -p legacy-ffi` and `ctest --output-on-failure` run on `ninja-arm64`, `ninja-arm64-dbg`, `ninja-x64`, and WSL2 `linux-arm64`
- **THEN** all `size_of`/`offset_of!` assertions, Edition 2024 panic-safe `from_raw`/`*_checked` `#[should_panic]` tests, and `test_marine` C++↔Rust differential tests pass with zero warnings or crashes

### Requirement: 4x4 matrix math, coordinate classification, and terrain-transition parity
`openkor-marine` SHALL implement 4x4 marine matrices (`mat4_zero`, `mat4_rotate_z`, `mat4_translate_bits`, `mat4_mul`), `MarineGridCoords::{is_outside, classify_triangle}`, and vertex transition interpolation (`interpolate_vertex` with deterministic bit-22 sNaN quieting, `transition_spec`, `advance_transition`) with exact observable parity to `src/marine/marine_core.cpp` and.

#### Scenario: Matrix composition, outside classification, and transition interpolation match retail numerics
- **WHEN** `MarineAngle_Sine`, `MarineAngle_Cosine`, `MarineGrid_MapX`, `MarineGrid_MapY`, `MarineGrid_Unmap`, `MarineGrid_Outside`, `MarineGrid_ClassifyTriangle`, `MarineMatrix_Zero`, `MarineMatrix_RotateZ`, `MarineMatrix_Translate`, `MarineMatrix_Multiply` (including aliased `out == right`/`left`), `MarineTransition_Create`, and `MarineTransition_Advance` delegate to `openkor_marine_*`
- **THEN** outputs match the pre-migration C++/ reference formulas including signed `start_time` subtraction and strict `elapsed > duration` completion in `advance_transition`, VC6 normal/position rounding and bit-22 sNaN quieting in `interpolate_vertex`, and `1`/`2`/`4` triangle classification

### Requirement: Motion response, exponential wave smoothing, and foam particle pool simulation
`openkor-marine` SHALL implement motion response (`create_motion_response`, `update_motion_response`, `step_motion_frame`, `is_foam_range_active`) and particle pool simulation (`start_particle`, `update_particle`, zero-allocation `emit_particle_quad_geometry`, `can_add_particle`, `add_particle_to_pool`, `remove_particle_swap`, and `render_particle_pool` behind `ParticleRenderHost`) preserving retail PRNG draw counts and D3D7 isolation.

#### Scenario: Motion response and particle pool preserve PRNG consumption, retirement quirk, and render seam
- **WHEN** `MarineMesh_CreateMotionResponse`, `MarineTask_UpdateMotion`, `MarineTask_Frame`, `MarineParticlePool_BuildGeometry`, `MarineParticlePool_Add`, `MarineParticlePool_CanAdd`, and `MarineParticlePool_Render` delegate to `openkor-marine`
- **THEN** `emit_particle_quad_geometry` consumes 7 host 15-bit `rand()` draws per vertex writing directly into uninitialized C memory via `ptr::write`, `add_particle_to_pool` lazily invokes `now`/`rand` only when accepted and preserves `expire_tick = existing_lifetime.wrapping_add(now)`, `render_particle_pool` skips `now`/`restore_transform` when disabled while preserving post-swap-remove slot updates and delegating D3D7 draws through the C++ adapter

### Requirement: Camera FOV, pending-quad geometry, and task state-machine parity
`openkor-marine` SHALL implement `camera_horizontal_angle`, `camera_vertical_angle`, `compute_pending_quad`, `task_activate`, `task_deactivate`, `transform_axis_y`, and `normalize_planar_direction`, with `ht2::marine_bridge` split into `src/marine/marine_bridge.cpp` so standalone `test_marine_core` links all 6 `src/marine/*.cpp` modules cleanly.

#### Scenario: Pending quad, task activation, and cross-module `test_marine_core` pass oracle parity
- **WHEN** `MarineCamera_HorizontalAngle`, `MarineTask_Activate_Impl`, `MarineTask_Deactivate_Impl`, `MarineTask_DrawPending` (quad geometry), and `MarineTask_DeferredBounds`/`DispatchUpdate` (axis transform & planar normalization) delegate to `openkor_marine_*`
- **THEN** `test_marine_core`, `test_marine`, and `test_marine_sound` pass across `ninja-arm64`, `ninja-arm64-dbg`, `ninja-x64`, and WSL2 `linux-arm64`, and headless regression oracle (`menu_idle`, `short_drive`, `ai_traffic`) plus `.pl1` save round-trip pass on Windows ARM64 and x64 without crashes
