# rust-road Specification

## Purpose

Pure-Rust headless road graph topology, position validation, Knuth subtractive RNG, double-precision geometry, MSB-first CRC32, control smoothing filters, and Dijkstra route search / route-table cost evaluation (`crates/openkor-road`), bridged via `crates/legacy-ffi` to `src/ai/road_graph.cpp` and `src/ai/route_search.cpp` and verified differentially by `test_road`.

## Requirements

### Requirement: Pure-Rust Road Crate Layering and Safety
The `crates/openkor-road` crate SHALL declare `#![forbid(unsafe_code)]`, depend strictly on `openkor-math`, forbid stdout/stderr printing and randomized hash iteration order, contain no legacy decompiled identifiers or direct OS filesystem I/O, and compile identically on Windows, Linux, macOS, and Android.

#### Scenario: Workspace audit passes with openkor-road
- **WHEN** `python tools/rust_audit.py` and `cargo clippy --workspace --all-targets -- -D warnings` run
- **THEN** `openkor-road` reports zero safety, layering, legacy-leak, or print-macro violations

### Requirement: Double-Precision Geometry Parity
`crates/openkor-road` SHALL compute double-precision 3D cross products (`DVec3::cross`), 4x3 affine matrix multiplication (`DMatrix::multiply` with retail `(a[i][2]*b[2][j] + a[i][0]*b[0][j]) + a[i][1]*b[1][j]` associativity and row-3 translation), and bounding boxes (`DBox`) preserving asymmetric NaN rules (`Init` swaps on `!(b >= a)`; `Extend` updates `min` on `!(p >= min)` and `max` only on `p > max`).

#### Scenario: Aliasing outputs and asymmetric NaN bounding box corner
- **WHEN** `DVec3_Cross`, `DMatrix_Multiply`, or `DBox::Init`/`Extend` writes to an aliased output or processes NaN coordinates
- **THEN** results match without aliasing corruption

### Requirement: MSB-First CRC32 Parity
`crates/openkor-road` SHALL compute MSB-first non-reflected CRC32 (`0x04C11DB7`) with table generation, incremental byte updates, bitwise finalization (`!crc`), and chunked `Read` streaming retrying `ErrorKind::Interrupted`. `Crc_Update` SHALL lazily initialize the host table even when `len <= 0`, and `Crc_File` SHALL preserve return codes (`0`/`1`/`2`), byte counts, and 0-byte inversion without leaking buffers.

#### Scenario: Zero-length updates, 0-byte files, and multi-chunk CRC32
- **WHEN** `Crc_Update` runs with `len <= 0` or multi-chunk slices, or `Crc_File` hashes empty, missing, and multi-block files
- **THEN** the lookup table, running/inverted CRC, byte count, and status codes match

### Requirement: Control Smoothing Filter Parity
`crates/openkor-road` SHALL provide 1st-order (`Filter1`) and 2nd-order Butterworth-like IIR (`Filter2`) smoothing filters matching retail initialization, `SetLength` (`n <= 0` passthrough), `SetPoles` (`re * -re - (-im) * (-im)`), `SetResponse` left-to-right products (`(t * -1.5) * 0.7353265585246408` and `(t * 0.866) * 0.7353265585246408`), `Reset`, `Set`, and `Update`.

#### Scenario: Step response of Filter1 and Filter2 matches retail C++
- **WHEN** `Filter1` and `Filter2` are configured with lengths, poles, and response times and stepped over an input sequence
- **THEN** internal coefficients and returned outputs match (–)

### Requirement: Knuth Subtractive RNG and Random Road Position Selection
`crates/openkor-road` SHALL implement the 55-word Knuth subtractive RNG (`{ table: [u32; 55], index1, index2 }`, seed `161803398`, wrapping index increment, `limit == 0` guard) and random edge selection (`Road_RandomPosition`) matching retail scaling (`(last_cum * 100.0) as i32`), clamping (`!(x >= 0.0) => 0.0`), linear cumulative scan, `along >= 0.0` advance trigger, and safe `Nowhere` fallback when `edges` is empty or `range <= 0`/NaN.

#### Scenario: Deterministic RNG initialization and random edge selection
- **WHEN** `SubtractiveRng::init_default` initializes the 55-word state and `Road_RandomPosition` samples across valid, empty, and zero-length edge lists
- **THEN** table contents, indices, drawn offsets, selected edge, and `flags & 8` bit propagation match without panicking

### Requirement: Road Graph Lookups, Position Validation, and Stable Sorts
`crates/openkor-road` SHALL construct `PositionId` (`m_28 = -1`), emit all applicable validation diagnostics in retail order without OOB indexing for `Road_EdgeStart`/`Road_EdgeEnd`/`Road_StartOf`/`Road_EndOf`/`Road_Between`, compute `Road_CommonNode` (`a.from` priority on parallel/identical edges), and provide deterministic stable sorts matching `Road40_StableSort` and `Doubles_StableSortBuf` (`-0.0 == +0.0` total preorder descending).

#### Scenario: Valid, parallel, and multi-error road graph queries
- **WHEN** `Road_CommonNode`, `Road_Between`, `Road_EdgeStart`, `Road_EdgeEnd`, `Road_StartOf`, `Road_EndOf`, `Road40_StableSort`, and `Doubles_StableSortBuf` run on valid, parallel, disconnected, out-of-range, and NaN/`-0.0` inputs
- **THEN** returned IDs, positions (`m_28 == -1`), sorted order, and all emitted error line/kind diagnostics match (–)

### Requirement: Dijkstra Route Search and Route Tables
`crates/openkor-road` SHALL implement route-table lookup, caching, and unreachable marking (`127`), $O((V + E) \log V)$ priority-queue Dijkstra (`find_route`) with retail ascending `node_id` tie-breaking, at-most-once incremental ancestor-column writes (omitting unsettled leaf columns), uncached-only `computed_costs` writeback, cycle-guarded `route_waypoints`/`route_cost` (`code == 255` safe bail), and `node_cost`/`node_cost_best` (`10x` side-1 override).

#### Scenario: Cached, uncached, tied, and cyclic route table queries
- **WHEN** `find_route`, `route_cost`, `route_waypoints`, `store_route`, `mark_unknown`, and `node_cost*` run on weighted graphs, equal-cost ties, cached hits, disconnected nodes, and corrupt/cyclic tables
- **THEN** returned hops, route-table bytes, uncached-only `computed_costs` updates, error severities/lines, and costs match (–)

#### Scenario: Bit-exact parity across adversarial edge weights, ties, and partial tables
- **WHEN** `find_route` runs on weighted graphs with equal-cost ties, `-0.0` vs `+0.0` costs, zero-weight or negative-weight synthetic edges, `-inf` (including `-inf` tie-breaking and `-inf + +inf` `NaN`), parallel edges, self-loops, `NaN`/`+inf`/`>= NO_ROUTE_COST` edges, pre-populated partial route tables, and disconnected targets
- **THEN** returned `hops`, `cost`, `computed_costs` (exact `f64` bits), final `route_table` bytes across all `(node, side, target)` cells, and emitted `RoadError` diagnostics match the reference retail ascending-`open` Dijkstra bit-for-bit

#### Scenario: At-most-once incremental ancestor-column caching without writing unsettled leaf columns
- **WHEN** `find_route` explores a deep chain or branching tree with shared ancestors while searching for an unreachable target `to` (or terminating early on reaching `to`)
- **THEN** every `(node, side, target)` cell written during the search is written at most once via `route_table_set`, strict ancestor columns of settled nodes match retail caching while unsettled leaf columns stay `ROUTE_UNKNOWN`, and reaching `to` writes both its parent column (if not yet written) and the `to` column before returning reconstructed `hops`

#### Scenario: Public `store_route` API and cached/trivial fast paths remain intact
- **WHEN** callers invoke `store_route` directly, or call `find_route` with `from == to`, out-of-range node IDs (`-1`, `>= node_count`), or an already-cached `route_table_get(from, side, to) != ROUTE_UNKNOWN` entry
- **THEN** `store_route` preserves its existing contract and `find_route` returns the exact retail fast-path result with `computed_costs: None` and identical `FindRouteFrom435`/`FindRouteTo436` diagnostics

### Requirement: Position Routing, Hop Orientation, and Turn Cosine
`crates/openkor-road` SHALL implement `Road_FindPositionRoute` and `Road_PositionCost*` (`0.1` snap, same-edge with `node != -1`, `NaN` equality, empty-route fallback, `10x` side-1 override), `Road_OrientHops` (bit-0 mask `0x01`, mid-loop sync, error continuation), `Road_MinTurnCos` (`openkor_math::safe_sqrt`), and UTF-8 hop formatting (`i16 -> i32 -> u32` hex).

#### Scenario: Position routing, mid-loop hop orientation dumps, and turn cosine
- **WHEN** `Road_FindPositionRoute`, `Road_PositionCost*`, `Road_OrientHops`, and `Road_MinTurnCos` run on near-endpoint (`< 0.1`), same-edge mixed-node, NaN, and mid-route mismatch inputs
- **THEN** returned routes, costs, updated `dir` bits during mid-loop dumps, turn cosines, and error severities/lines match (––)

### Requirement: Sound FFI Bridge and Differential CTest Verification
`crates/legacy-ffi` SHALL expose non-unwinding `extern "C"` exports for `openkor-road` using `#[repr(C)]` PODs (no `bool` fields/callbacks, paired Rust/C++ layout assertions, null/`len == 0`/`cap == 0`/invalid-`side` guards, symmetric `openkor_road_free_hops`, `DWORD`↔`uint32_t` marshaling, zero unused exports), and CTest target `test_road` SHALL link `src/ai/road_graph.cpp` and `src/ai/route_search.cpp` cleanly to verify C++↔Rust parity.

#### Scenario: test_road and regression oracle pass across all active 64-bit targets
- **WHEN** `test_road` runs on Windows ARM64/x64/ARM64-dbg and Linux ARM64 and `tools/run_scenarios.py` runs 3/3 headless scenarios plus `.pl1` save round-trip
- **THEN** all unit, differential, audit, and regression oracle checks pass with zero diffs and no `crash.txt`

### Requirement: Route Waypoints FFI Export
`crates/legacy-ffi` SHALL expose a non-unwinding `openkor_road_route_waypoints` C-ABI export in `src/road.rs` and `include/openkor_ffi.h` reusing `Ht2RoadGraphHost` and `Ht2OwnedRoadHops` (`openkor_road_free_hops`), delegating to `openkor_road::route::route_waypoints` with null/invalid-`side` guards and upfront `NO_ROUTE_COST` initialization on `*out_cost`.

#### Scenario: openkor_road_route_waypoints handles valid, unreachable, error-255, and null inputs safely
- **WHEN** `openkor_road_route_waypoints` runs on forward/reversed cached routes, unreachable `127` entries, uninitialized `255` entries, cycles, invalid `side`, and null `host`/`out_cost` pointers
- **THEN** it returns Rust-owned hops freed via `openkor_road_free_hops`, writes exact path cost or `NO_ROUTE_COST` to `*out_cost`, emits `RoadError::Waypoints7892` (`7`) on `255` and bails safely, and fails closed without panicking on invalid inputs

### Requirement: Unified Polynomial, B-Spline, Road-Curve, and Polyline Primitives
`crates/openkor-road` SHALL host `poly` and `curve` using unified `openkor_math::DVec3` (`safe_sqrt`), adding `polyline_lerp` (`a*(1-t)+b*t`), `polyline_segment`, `polyline_nearest` (sphere cull, `(y,z,x)` lengths vertex/interior comparisons), and `polyline_advance` (forward `y,z,x` / backward `x,y,z`, `dist == 0.0` returning `true`, OOB/short-slice guards).

#### Scenario: Polyline lerp, segment tangent, nearest projection, and advancement match retail
- **WHEN** `polyline_lerp`, `polyline_segment`, `polyline_nearest`, and `polyline_advance` run on multi-segment polylines, degenerate zero-length segments, culled points, endpoint vs interior projections, `dist == 0.0`/`NaN`/overshoot distances, and `< 2`-point or OOB-index inputs
- **THEN** evaluated points (`a*(1-t)+b*t`), tangents, distances, indices, clamped `t` values, and boundary flags (`dist == 0.0 -> true`) match `src/ai/ai_world.cpp` and without panicking or hanging

### Requirement: Owned RoadNetwork Spatial Model, Finalization, Cost Cache, and Room Indexing
`crates/openkor-road` SHALL provide an owned, deterministic, VC6-free `RoadNetwork` (`RoadNodeGeom`, `RoadObjectShape::{Polyline, Curves}` with single-swap NaN-safe curve range search and bounds-checked curve advance/length, `RoadObjectGeom`, `RoadEdgeGeom` with `DBox::EMPTY` bounds and `cached_cost[2][2]`, `RoomGeom`), idempotent `finish_network` (`0.05001` step-before-extend) and `collect_room_edges` (sorted/deduplicated by `edge_id`), cost-cache reset, and flag mutators.

#### Scenario: Network finalization, curve-object ops, cost cache, room-edge collection, and flag updates operate deterministically
- **WHEN** a `RoadNetwork` containing polyline and curve objects runs `finish_network`, `collect_room_edges`, `reverse`, curve `nearest_in_range` (including `i0 == i1` with `NaN` `t`), `advance`/`step_param`/`segment_len`, `edge_cost`/`reset_edge_costs*`, `set_edge_flags`, `or_edge_object_flags`, and `clear_edge_object_obstacle_flag`
- **THEN** edge lengths, cumulative lengths, `DBox::EMPTY`-seeded `0.05001` bounding boxes, room object/edge lists (sorted/deduplicated by `edge_id`), cached edge costs and side/global resets, and flag mutations (`128`-protected `64`, `4 <-> 8` swap) match (–) without OOB or recursion overflow

### Requirement: Road Validation, Evaluation, Parameters, Distances, and Node Queries
`RoadNetwork` SHALL implement `position_valid`, `check_position_arg`, `pos_before` (`403`), `position_keys` (`11534`), `node_at`, `nearest_node`, `point_of`/`coordinates_f32` (`15378`->`14389`), `tangent`/`tangent_f32` (`15371`->`15353`), `road_parameters` (`15320`, `0x200` clears `0x20`), `distance_between` (`2075`/`2086`), `edge_priced_length` (`2127`/`2138`), and `right_direction_of` (`18145`) with retail NaN and OOB-safe diagnostic semantics.

#### Scenario: Evaluation, parameters, ordering, distances, node queries, and diagnostics match retail across edge cases
- **WHEN** `RoadNetwork` evaluates valid, `t = 0.0 / 1.0`, `node != -1` vs `node == -1`, `flags & 1` reversed, `0x200`-discovered, `o_end == objects.len()` (`t_end = 0.0`), `NaN`, and invalid/OOB `PositionId` inputs across polyline and curve edges
- **THEN** coordinates, tangents, interpolated widths, priced/unpriced distances, keys, `node_at`/`nearest_node`, `pos_before`, `right_direction_of` bits `4`/`8`, and ordered `SpatialDiag` line/code diagnostics (`15378`->`14389`, `15371`->`15353`, `18145`->`15320`, `2075`/`2086`, `2127`/`2138`, `403`, `11534`) match without OOB panics

### Requirement: Road Orientation and Smoothed Heading Matrix Parity
`RoadNetwork` SHALL implement `orientation_from` (`f` `y,z,x`, `up` `y,z,x`, `side` `x,y,z` normalization, `[side, f, up, point]`), `orientation_to_f32`, `orientation` (`15408`, `tangent` before `point_of`), `orientation_f32` (`15566`->`15408`), and stepper-parameterized `orientation_smoothed`/`orientation_smoothed_f32` (`15422`, up to 15 steps back/ahead, `steps == 1` ring path, finite-guarded `PI_RETAIL` unwrap, unscaled `d.z = sum.z`).

#### Scenario: Orientation and smoothed orientation match retail and never hang on NaN
- **WHEN** `orientation_from`, `orientation`, `orientation_f32`, `orientation_smoothed*`, and `orientation_smoothed_with_stepper` run on straight, curved, reversed, `steps == 1` vs `steps <= 0`, target-reached, and `NaN`/`±inf` tangent inputs
- **THEN** 4x3 double and 12-float matrices (including unscaled `d.z = sum.z` before `orientation_from`) and diagnostic order (`15566`->`15408`->`15353`->`14389`; no extra check on `orientation_smoothed_f32`) match and terminate cleanly on `NaN`/`±inf`

### Requirement: Road and Multi-Hop Position Advancement Parity
`RoadNetwork` SHALL implement `advance_position_road` (`14404`->`point_of`->`14432`, `pos.road == -1` safe passthrough, `eps = 0.1`, direction flip/unflip), `find_position_hops` (safe `0..len` edge-then-node scan), and `advance_position_hops` (`lines[0]` `position_valid` only, `eq_or_unordered(offset, 0.0)`, singleton hop snap preserving `*offset`, `r == 0` second-occurrence lookup, same-edge dump bail, disconnected-hop termination guard, `on_node_pass`->`lines[3]`->`on_set_position` order).

#### Scenario: Single-edge and multi-hop advancement handle direction flips, transitions, and bad hops safely
- **WHEN** `advance_position_road`, `find_position_hops`, and `advance_position_hops` advance forward and backward across multi-object edges, `pos.road == -1`, reversed hops (`dir == 1`), multi-hop junctions, singleton routes, `offset == 0.0`/`NaN`, repeated start nodes, same-edge hops, and disconnected hops
- **THEN** resulting `PositionId`, remaining `offset`, `m_28`, callback ordering, `DumpHopsRequested`, and diagnostics match without OOB reads or infinite loops

### Requirement: 3D Spatial Projections and Trajectory Search Parity
`RoadNetwork` SHALL implement `find_between_objects` (single-swap NaN-safe), `find_closest_hops` (in-out `out`), `find_position_on_trajectory2` (`09623`–`09626`), `find_player_position` (2-pass NaN-safe retry, `0.1` snap), `get_position_id_all` (`14766`/`14780`), `get_position_id_room`/`vroom` (`best == 0` non-empty fallback), `get_position_id_ex` (`14730`/`14744`), `get_position_id_v`, and `get_position_id_rv` (`14878`->`14790`).

#### Scenario: World, room, and trajectory projections handle empty rooms, all-skipped rooms, NaNs, and reversed hops safely
- **WHEN** `find_between_objects`, `find_closest_hops`, `find_position_on_trajectory2`, `find_player_position`, and `get_position_id_{all,room,vroom,ex,v,rv}` run on populated networks, empty rooms, non-empty rooms where all objects have `0x20` or `v` is `NaN`, node-only `road == -1` positions on terminal hops, empty networks, reversed hops, and OOB rooms
- **THEN** projected positions, in-out `out` retention vs same-hop write, `best == 0` non-empty room fallback, `Nowhere` empty-room/OOB results, double `14878`->`14790` diagnostics, `level = 1` `09623`–`09626` diagnostics, and `14744`/`14780` fail-closed returns match without panics or infinite loops

### Requirement: Opaque Ht2RoadNetwork FFI Bridge and Spatial Cutover
`crates/openkor-road` SHALL back `RoadEdgeGeom::cached_cost` with `Cell` (`#![forbid(unsafe_code)]`, single-threaded) so `edge_cost(&self)` is re-entrancy-safe; `crates/legacy-ffi/src/road.rs` and `include/openkor_ffi.h` SHALL expose active-caller-only `Ht2RoadNetwork` builder/sync/query exports (zero `bool`, `read_road_curve_raw`, explicit in-out vs `ptr::write` pure-out, paired layout asserts); `ai_world.cpp` and `route_search.cpp` SHALL cut over spatial/cost routines without touching `road.h`.

#### Scenario: Ht2RoadNetwork FFI, route_search sync, and test_road differential/negative checks pass
- **WHEN** `cargo test -p legacy-ffi` and `test_road` exercise `Ht2RoadNetwork` lifecycle (`add_node`->`add_edge` adjacency population, `finish`, `destroy`), polyline and B-spline curve (`read_road_curve_raw`) evaluation, orientation, advancement (`HOPS`/`PLAYER` presets), projections (`find_closest_hops` in-out preservation, `find_player_position` `diag_line`/`target_node_override`, 4 room modes), `Road_ResetSide` single-side `[side][0..1]` cache invalidation, flag mutators, null/OOB/`NaN` inputs, uninitialized stack outputs under `/RTCsu`, and throwing `AiError` cleanup
- **THEN** all C-ABI layouts match `static_assert`s, C++↔Rust outputs and diagnostic ordering (including `GraphError` sub-encoding) match, `edge_cost` re-enters safely without aliasing UB, `Road_FinishNetwork` preserves C++ bboxes before `Ai_CollectRoomEdges`, `Road_GetRoadParameters` preserves partial `RoomInfo` writes and dual `module` pointer sources, throwing `AiError` never unwinds across `extern "C"` or leaks RAII handles, and `test_phase7b_pointers`/`test_phase7c_narrowing` stay free of `openkor_ffi.h`
