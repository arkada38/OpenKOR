# rust-ai Specification

## Purpose

Pure-Rust headless AI domain crate (`crates/openkor-ai`) providing strongly typed entity handles, a thin `AiHost` world seam, retail-parity cargo order and driver economy calculations, player flags/licences/deadlines/waypoints, deterministic multiplayer station management, and bounds-checked little-endian `.pl1` AI save-chunk codecs.

## Requirements

### Requirement: Pure-Rust Headless AI Crate Layering and Safety
The `crates/openkor-ai` crate SHALL declare `#![forbid(unsafe_code)]`, inherit workspace lints (`print_stdout`/`print_stderr` denied), depend strictly on `openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-road`, and `openkor-script`, keep internal strings UTF-8 with CP1251 only via `openkor-formats::cp1251` at I/O boundaries, forbid randomized hash iteration, legacy identifiers, and library `std::fs` I/O, and build on Windows, Linux, macOS, and Android.

#### Scenario: Workspace audit and lint gates pass with openkor-ai
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `python tools/rust_audit.py` run
- **THEN** `openkor-ai` builds cleanly with zero warnings, enforces `#![forbid(unsafe_code)]`, has zero forbidden platform/FFI dependencies, and reports zero audit violations

### Requirement: Typed Domain Handles and Thin AiHost World Seam
`crates/openkor-ai` SHALL expose deterministic `Ord` newtype handles (`PlayerId`, `TownId`, `OrderId`, `VehicleId`, `RoomId`, `CargoId`) with fail-closed `Option<Self> <-> i32` (`-1` sentinel) conversions, a thin `AiHost` trait (clock/weather/level, switches, screen/HUD/banner/finish/audio/light/road/cargo/loading hooks, vehicle/car-tech/waypoint/camera lookups, network transport, `(kind, code, line)` diagnostics), and a configurable recording `NullAiHost`.

#### Scenario: Handle conversions, overflow rejection, and NullAiHost operate deterministically
- **WHEN** handles convert across `0`, positive IDs, `i32::MAX`, `-1`/negative raw values, and `> i32::MAX as u32`, are stored in `BTreeMap`/`BTreeSet`, and `NullAiHost` receives host calls and diagnostics
- **THEN** `0..=i32::MAX` round-trip losslessly, negative raw values map to `None` and back to `-1`, values `> i32::MAX as u32` fail closed without colliding with `-1`, ordering is deterministic, and `NullAiHost` records events safely

#### Scenario: Extended AiHost car-tech and sys-log hooks operate deterministically on NullAiHost
- **WHEN** `NullAiHost` is configured with `weather_wave`, `car_types`, `car_models`, and `car_type_costs`, and `AiWorld` invokes `car_type_index_by_name`, `car_model_index_by_name`, `car_type_costs`, and `on_sys_log`
- **THEN** car-type/model lookups match case-sensitively, vehicle costs return configured `(f100, f112 * f108)` pairs, `on_sys_log` records `(label, value)` in order, and default `NullAiHost::new()` remains a safe no-op

#### Scenario: Simulation AiHost hooks and retail sentinel defaults operate deterministically on NullAiHost
- **WHEN** `NullAiHost` is configured with car-type fuel factors, vehicle flags/target speeds, fallback camera player, waypoints, and network peers, and `AiWorld` calls `car_type_fuel_factor`, `fallback_camera_player`, `on_loading_step`, `on_hud_message`, `on_apply_cargo`, `on_road_discovered`, `on_service_sound`, `on_ambush_light`, `on_player_finish_event` (`Some` and `None`), `on_net_send`, and `net_poll_peers`
- **THEN** unset defaults match retail (`vehicle_target_speed == -1.0`, `vehicle_flag_4012 == true`, `vehicle_time_over == true`, `fallback_camera_player == None`), `FinishEventInfo` carries no raw pointers, and all outgoing calls record deterministically in order

### Requirement: Cargo Order Construction, Valuation, Pay, and Route Price Parity
`crates/openkor-ai` SHALL implement pure order economy functions matching `cargo_orders.cpp` and using `openkor_math::safe_sqrt` and retail NaN semantics (`eq_or_unordered(late, 0.0)`, strict `price > 0.0`) for `OrderRecord::construct`, `order_value`, `order_full_value`, `order_pay`, `order_pay_total`, and `order_calc_route_price`.

#### Scenario: Valuation, bonus pay, total pay, route duration, and NaN inputs match retail
- **WHEN** `OrderRecord::construct`, `order_value`, `order_full_value`, `order_pay`, `order_pay_total`, and `order_calc_route_price` run on normal, partial, zero, negative-product, `late == 0.0`/`-0.0`/`NaN`, non-positive/`NaN` price, and `order_kind != 1` inputs
- **THEN** computed values, evaluation order, default fields (`deadline = now + 900.0`, `route_duration = 900.0`, `remaining_fraction = 1.0`), `route_duration = route_price_rate * route_len` (without unload-node diagnostics), and bonus gating match bit-for-bit

### Requirement: Order Pricing and Route-Cost Resolution Parity
`crates/openkor-ai` SHALL implement `order_set_price` matching: lazily resolving `route_cost` only when `eq_or_unordered(route_cost, 0.0)` (emitting line-135 missing-unload-node diagnostic even if `src_town` is set, and still calling unload-cost resolution with `None` when `src_town` is absent), applying `115.0`/`40.0` vehicle multipliers, zeroing when `eq_or_unordered(quantity, 0.0)`, and applying `direct`/`urgent`/`special` factors.

#### Scenario: Lazy route-cost fallback, multipliers, and edge values match retail
- **WHEN** `order_set_price` runs across nonzero vs `0.0`/`NaN` `route_cost`, `src_town` present vs absent, missing unload node, sentinel vs heavy (`2`/`3`) vs light/missing vehicles, `quantity == 0.0`/`-0.0`/`NaN`, and all `direct`/`urgent`/`order_kind` combinations
- **THEN** resolvers are skipped when `route_cost` is nonzero finite, missing unload nodes emit `(45, 100, 135)` while still invoking unload-cost resolution when `src_town` is absent, and final prices match

### Requirement: Order Margin Validation and Template Initialization Parity
`crates/openkor-ai` SHALL implement `order_margin` and in-place `order_init_from_template` matching, emitting 0..=2 ordered diagnostics per call: value range `(0, 200, 187)` on `v > 1e8 || !(v >= 0.0)`, margin `(0, 200, 201)` on `!(d >= -1e-8)`, quantity `(0, 512, 244)` on `!(q >= 0.0)`, and missing unload node `(45, 100, 248)` while still resolving unload cost and preserving untouched fields.

#### Scenario: Dual diagnostics, threshold boundaries, and untouched fields match retail
- **WHEN** `order_margin` runs on `v == 1e8`, `v == -0.0`, `v > 1e8`, `v = NaN`, `d == -1e-8`, and `d < -1e-8`, and `order_init_from_template` runs on `q == -0.0`, `q < 0.0`, `q = NaN`, and missing unload nodes
- **THEN** dual diagnostics fire in exact retail order (`187` then `201`; `244` then `248`), threshold comparisons preserve exact inequalities, `resolve_unload_cost` still receives `None` on missing unload nodes, and untouched fields (`price`, `i136`) remain unchanged

### Requirement: Retail Save-Time Rebasing and Player Name Parsing Parity
`crates/openkor-ai` SHALL implement `rebase_time(saved_time, current_now, saved_now)` preserving bitwise `f64::MAX` (`0x7FEFFFFFFFFFFFFF`) unchanged and otherwise computing `(current_now - saved_now) + saved_time`, and bounds-checked `read_player_name` supporting `< 4`-byte slices, distinguishing empty `"\0"` from legacy `"PLYD"` 0-byte recovery (`$$$_REC_<seq>` without consuming `"PLYD"`), and decoding CP1251 to UTF-8.

#### Scenario: Rebase time sentinel and player name edge cases match retail safely
- **WHEN** `rebase_time` processes `f64::MAX`, `-f64::MAX`, finite values, and `NaN`, and `read_player_name` parses normal, CP1251 Cyrillic, short (`"A\0"`, `"\0"`), legacy `"PLYD"`-prefixed, and unterminated buffers
- **THEN** `f64::MAX` stays bitwise identical, finite values rebase as `(current_now - saved_now) + saved_time`, short/empty names consume their NUL terminator, legacy `"PLYD"` headers remain unconsumed with incremented sequence names, and unterminated buffers return a typed error

### Requirement: Fixed Little-Endian AI Save Wire Records
`crates/openkor-ai` SHALL implement explicit little-endian `WireCodec` records reusing `openkor-formats::wire` for `ChunkHeaderWire` (8B), `OrderNodeWire` (40B), `TownNodeWire` (44B), `PresentHeaderWire` (89B), `AmbushFlagsWire` (2B), `ServiceSlotWire` (12B), `RouteEntryWire` (36B), `WaypointWire` (10B), `CgltWire` (12B), `GiltTailWire` (27B), and `PlayerXWire` (31B, signed `i16` position fields), preserving shared `PositionId` wire order and IEEE-754 bits.

#### Scenario: All fixed wire records round-trip and reject truncated or oversized buffers
- **WHEN** every wire record encodes and decodes across boundary values, `PositionId` sentinel `-1` fields (including signed `i16` in `PlayerXWire`), and truncated/trailing-byte slices
- **THEN** wire sizes match `ai_saveload_format.h` and `ai_drivers.cpp`, `PositionId` wire ordering `(flags, node, road, t, segment, object, m_28)` round-trips losslessly, and invalid lengths return typed `SaveLoadError`

### Requirement: Bounds-Checked AI Save-Chunk Container Codecs
`crates/openkor-ai` SHALL decode and encode `TOTL`, `GLBL` (raw non-rebasing decode + explicit 6+1 rebase helper, 0..=3 optional tail fields), `OrderWire` (preserving all counted refs + runtime `len > 1` filter helper), `DriverRecWire`, `ROAD`, `OBST`, `AMBU`, `TOWN`/`TNDE`, `PRNT`/`ORDR`/`VHCL`, and `PLYR` (`PLYD`/`PVEH`/`SVEH`/`DSST`/`NBLK`/`SBLK` with aligned mid-payload `GILT`/`RBOX`/`PLYX`) with pre-allocation count checks and `None` (`len == 0`) vs `Some("")` (`len == 1, [0]`) distinction.

#### Scenario: All 11 retail DRIVER.pl1 XAI streams round-trip byte-for-byte and corrupt inputs fail safely
- **WHEN** all 11 real `XAI` streams in `a retail `.pl1` profile (via `OPENKOR_GAME_DIR`)` (resolved via `CARGO_MANIFEST_DIR`), synthetic `NBLK`/`PLYX`/`GLBL`-tail/CP1251 buffers, and truncated/negative-size/overflow/wrong-tag/bogus-count/partial-tail inputs are decoded and re-encoded
- **THEN** every retail `XAI` stream re-encodes byte-for-byte identically to the original, rebase helpers touch only retail-rebased timestamps, and every malformed input returns a typed `SaveLoadError` without panicking or excessive allocation

### Requirement: Flat C-ABI AI Bridge Contract in legacy-ffi
`crates/legacy-ffi` SHALL expose a flat, non-unwinding `extern "C"` bridge (`src/ai.rs` + `include/openkor_ffi.h`) for `crates/openkor-ai` using strictly `#[repr(C)]` PODs (zero `bool`, reusing `Ht2RoadPosition` and `Ht2OwnedBytes`), wire-size constants, `// SAFETY:` comments, `ptr::write` (zeroing outputs on error), `len <= isize::MAX` guards, paired Rust/C++ layout checks, symmetric deallocators (`openkor_free_bytes`, `openkor_ai_free_decoded_town`), and zero zero-caller exports.

#### Scenario: FFI layout, null-pointer guards, error zeroing, and symmetric deallocation pass Rust tests
- **WHEN** `cargo test -p legacy-ffi` runs layout assertions, internal `*_checked` null-pointer/null-callback `#[should_panic]` checks, oversized/empty-slice checks, decode error zeroing, round-trip encode/decode calls, and `openkor_free_bytes`/`openkor_ai_free_decoded_town` cleanup (including null/double-free safety)
- **THEN** all POD sizes and offsets match C++ `static_assert`s, invariant violations fail closed via internal checked helpers, decode errors zero output structs before returning status codes, valid calls round-trip losslessly, and every exported symbol has an active C++ caller

### Requirement: C++ Cargo Orders Cutover via legacy-ffi
`src/ai/cargo_orders.cpp` SHALL delegate `Order_Construct`, `Order_Value`, `Order_FullValue`, `Order_Pay` (masking `(bonus & 0xFF)`), `Order_PayTotal`, `Order_SetPrice`, `Order_Margin`, `Order_Init4715f0`, `Order_CalcRoutePrice`, `Order_Save` (104-byte LE head), and `Carord_RngInit` (via `openkor_road_rng_init_default` preserving `seed == a + 54` aliasing) to `openkor_ffi.h`, using non-unwinding callbacks, named-field partial marshaling, and exact retail diagnostic order.

#### Scenario: C++ cargo order functions match pure-Rust openkor-ai and retail semantics bit-for-bit
- **WHEN** `cargo_orders.cpp` executes `Order_Construct`, `Order_Value`, `Order_FullValue`, `Order_Pay` (including `bonus = 0x100`), `Order_PayTotal`, `Order_SetPrice`, `Order_Margin`, `Order_Init4715f0`, `Order_CalcRoutePrice`, `Order_Save`, and `CarordInit_*` across normal, boundary, NaN, missing-node, and partially initialized order inputs
- **THEN** returned values, mutated fields, untouched fields (`price`, `i136`), zeroed tail fields (`vec120`, `i132`, `i140`), lazy resolver counts, `AiError` ordering, 104-byte LE head bytes, and Knuth RNG tables (including aliased `a[54]`) match `crates/openkor-ai` and without MSVC `/RTCsu` traps

### Requirement: C++ AI Save-Chunk Codec Cutover and Bounds Safety
`src/ai/ai_saveload.cpp` SHALL delegate `Save_RebaseTime`, `Save_Road`/`Load_Road`, `Save_Obstacle`/`Load_Obstacle`, `Save_Ambush`/`Load_Ambush`, `Save_Town`/`Load_Town`, and `Save_Present`/`Load_Present` (89B header + 40B `ORDR`) to `openkor_ffi.h` using RAII guards, preserving `reserved1` offsets and `AiError`/`Sys_Log` order, skipping NULL `None`-name lookups, validating `Load_Town` entry indices, and preventing negative/overflow chunk-size cursor rewinds.

#### Scenario: C++ save/load chunk helpers round-trip retail bytes and reject malformed chunks safely
- **WHEN** `ai_saveload.cpp` runs `Save_RebaseTime` and saves/loads `ROAD`, `OBST`, `AMBU`, `TOWN`/`TNDE`, and `PRNT`/`ORDR` chunks across CP1251 names, empty/`None` names, non-zero `outer.pos`/`outer.mark`, `f64::MAX` timestamps, `0xFFFFFFFF` town nodes, out-of-bounds `entry_index`, duplicate `ORDR`, missing entities, throwing post-FFI `AiError`, and negative/overflow/truncated chunk sizes
- **THEN** encoded bytes match `crates/openkor-ai` and retail `DRIVER.pl1` byte-for-byte, `AiError`/`Sys_Log` fire in exact retail order without leaking Rust buffers or `AiOrderNode32`, `None` names never dereference NULL or match `""`, and malformed sizes never rewind `*cur` or read OOB

### Requirement: Standalone Differential C++ Test and 3-Platform Oracle Parity
The CMake `test_ai` target SHALL link `tests/test_ai.cpp` with all 6 migrated AI translation units (`cargo_orders`, `ai_saveload`, `ai_stl_legacy`, `ai_drivers`, `ai_traffic`, `ai_task`) and `openkor_ffi` (without `ai_world.cpp`, with `OPENKOR_GAME_DIR`) to verify C++↔Rust parity and retail `DRIVER.pl1` round-trips, while 64-bit `king_rev` passes 3-platform Oracle v2 and cross-arch `.pl1` round-trip.

#### Scenario: All 64-bit builds, test_ai, and 3-platform Oracle v2 pass with zero regressions
- **WHEN** `build/ninja-arm64`, `build/ninja-x64`, `build/ninja-arm64-dbg`, and WSL2 `build/linux-arm64` build and run `ctest`, and `tools/run_scenarios.py` runs across Windows ARM64, Windows x64, Linux ARM64, and cross-arch `.pl1` save round-trip
- **THEN** all `ctest` targets including expanded 6-TU `test_ai` pass with zero MSVC `/RTCsu` traps and real `DriverRec_Load`/`Rec4722c0_Save` execution on `DRIVER.pl1`, Oracle v2 passes `3/3` replays + `full_gauntlet (x2)` + `.pl1` round-trip on all three platforms, and no `crash.txt` or `hang.txt` is produced

### Requirement: Driver Cargo Valuation, Profit, Cargo Factor, and Load Parity
`crates/openkor-ai` SHALL implement pure driver economy functions matching `ai_drivers.cpp` and: `cargo_items_value`, `player_cargo_value`, `player_profit`, `driver_cargo_factor`, and `driver_load` with exact short-circuit rules, depreciation compounding, missing-rating defaults (`f = 1.0`), and IEEE-754 evaluation order.

#### Scenario: Driver cargo value, profit, cargo factor, and load match retail across flags and NaNs
- **WHEN** `cargo_items_value`, `player_cargo_value`, `player_profit`, `driver_cargo_factor`, and `driver_load` run across missing vehicles (with `NaN` items), flag bits `0`/`1`/`2`/`3`, missing vs present human rating (`d760`), `base = 1000.0`, all-`-0.0` items, and `NaN` inputs
- **THEN** missing vehicles return `0.0` without propagating `NaN` items, bit `1` compounds into bit `2` (`0.45 * (base * 0.65)`), `driver_cargo_factor` returns `0.0` unless bit `1` is set and yields exact `224.0` for `base = 1000.0`, `driver_load` uses `f = 1.0` when rating is absent and `(d760 * 4.0 + 1.0) * base * (1.0 / 1024.0)` otherwise, and `cargo_items_value` accumulates from `+0.0` left-to-right

### Requirement: Player Summary Flags, Licence Scheduling, and Deadlines Parity
`crates/openkor-ai` SHALL implement `player_update_flags` (managing bits `0x80`, `0x800`, `0x1000`, `0x2000`, `0x02000000` with missing-state fail-closed and preserving other bits), descending-sorted licence helpers (`player_expire_licences*`, `player_licence_time_left*`, `player_pop_licence*`), and deadline helpers (`player_set_deadline`, `player_clear_deadline`, `driver_set_deadline`) matching (–).

#### Scenario: Player flags, licence expiry/time-left/pop, and deadlines preserve retail NaN and bit rules
- **WHEN** `player_update_flags`, `player_expire_licences*`, `player_licence_time_left*`, `player_pop_licence*`, `player_set_deadline`, `player_clear_deadline`, and `driver_set_deadline` run on missing state, all 5 flag predicates, empty/unsorted/equal/`-0.0`/`+NaN`/`-NaN` licence lists, and `f64::MAX`/`NaN`/`±f64::INFINITY`/finite deadlines
- **THEN** unrelated bits stay intact and missing state clears `0x2000`/`0x02000000`, licences sort descending with earliest expiry at tail, `now == last` and `NaN` stop expiry without popping, `-0.0` remaining time stays `-0.0` while `< 0.0`/`NaN` clamp to `0.0`, `f64::MAX`/`NaN` deadlines skip clock lookup, and `±f64::INFINITY`/finite deadlines invoke clock lookup and set `0x4`/`0x08000000`

### Requirement: Retail-Parity Waypoint List Operations
`crates/openkor-ai` SHALL provide `Waypoint` (`PositionId`, `id: i32`, `aux: i32`), `waypoint_same_place`, and `WaypointList` plus in-place slice helpers (`add`/`replace`/`remove_id`/`remove_node`/`clear`) matching (–), preserving ascending signed `id` stable sorting, `NaN` `t` equality, and retail `std::unique`-without-erase compaction on `add`.

#### Scenario: Waypoint equality, retail compaction, replace, remove, and NaN t match
- **WHEN** `waypoint_same_place`, `WaypointList` methods, and in-place slice helpers run on duplicate `node != -1`, `node == -1` road positions, non-transitive `NaN` triples `[1.0, NaN, 2.0]`, ignored `flags`/`m_28`/`id`/`aux`, `remove_node(-1)`, colliding `id`s, and empty/singleton lists
- **THEN** `add` stably sorts by ascending signed `id` and compacts adjacent equal places against the last retained element without shrinking length (`[1.0, NaN, 2.0]` → `[1.0, 2.0, 2.0]`), `replace` removes all matching `id`s before adding, and `remove_id`/`remove_node` (including `-1`) remove all matches returning whether any matched

### Requirement: Deterministic Network Machine Table and Message Validation
`crates/openkor-ai` SHALL implement `NetMachine`, `NetMachineTable`, `NetMessageKind`, and all 6 `NetDiagnostic` variants matching `ai_traffic.cpp` and with unsigned `u32` ID sorting, signed `i32` load balancing, `0x100` foreign bit handling, `991..=999` / `0x82345638` validation, and fail-closed empty/missing guards.

#### Scenario: Network station sorting, load balancing, counts, foreign flags, and messages match retail safely
- **WHEN** `NetMachineTable` (`rebuild`, `select_host_by_id`, `assign_player_station`, `mult_local_index`, `mult_player_count`, accessors) and net helpers (`apply_foreign_flag`, `classify_net_message`, `is_compatible_net_version`, `should_finish_racing_on_sync`, `should_retire_on_join`) run across high-bit `u32` IDs, duplicate `local_id`, tied/negative loads, human vs AI players, dual-diagnostic `994` (`110` then `116`), prior-host retention, empty tables, racing flag `1 -> 0` transitions, and IDs `990..=1000`
- **THEN** stations sort stably by unsigned `u32` `id`, `mult_local_index`/`mult_player_count` return `0`/`1` when offline and `local_index`/`len` when online, human players take `local_id` without mutating load/flags while AI players pick earliest min signed load and OR `0x100` only if `best.id != local.id`, `apply_foreign_flag` sets/clears `0x100`, `select_host_by_id` emits `110` then `116` and fails closed when missing while keeping prior `is_host` bits on hit, `should_finish_racing_on_sync` triggers only on `0x4000` clearing `1 -> 0`, and `classify_net_message` accepts `991..=999` while rejecting others

### Requirement: Flat C-ABI Bridge for AI Drivers, Waypoints, Net Table, and Player/Global Codecs
`crates/legacy-ffi` SHALL extend `src/ai.rs` and `include/openkor_ffi.h` with flat non-unwinding `extern "C"` exports for driver economy/flags/licences/deadlines/waypoints, an opaque `Ht2AiNetTable` with station/message helpers, and remaining `.pl1` player/global codecs using zero-`bool` PODs, `ptr::write` error zeroing, symmetric deallocators, paired Rust/C++ layout assertions, and zero unused exports.

#### Scenario: New AI FFI exports pass layout, null/overflow, error-zeroing, and lifecycle tests
- **WHEN** `cargo test -p legacy-ffi` verifies all new POD sizes/offsets, internal `*_checked` null-pointer/null-callback/invalid-`tail_count` `#[should_panic]` guards, `Ht2AiNetTable` create/rebuild/select/assign/apply_foreign/clear/destroy lifecycle, `openkor_ai_read_player_name` error preservation of `*legacy_seq`, `openkor_ai_is_non_empty_player_ref` `len <= 1` filtering (`[]`, `[0]`, `[b'A']`), `openkor_ai_decode_order_head` negative-ID preservation, decode error zeroing, and symmetric `openkor_ai_free_decoded_globals`/`openkor_ai_free_decoded_nblk`/`openkor_free_bytes` cleanup (incl. null/double-free)
- **THEN** every POD matches C++ `static_assert`s, decode errors zero `*out` before returning status codes, opaque and owned resources free symmetrically without leaks or UB, and every exported symbol has an active C++ caller

### Requirement: C++ AI Drivers and Waypoints Cutover via legacy-ffi
`src/ai/ai_drivers.cpp` SHALL delegate driver economy (`Cargo_ItemsValue`, `Player_CargoValue`, `Player_Profit`, `Driver_CargoFactor`, `Driver_Load`), flags (`Player_UpdateFlags`), licences (`Player_ExpireLicences`, `Player_LicenceTimeLeft`, `Player_PopTime`), deadlines (`Player_SetDeadline`, `Player_ClearDeadline`, `Driver_SetDeadline`), and `WaypointVec::{Add,RemoveId,RemoveNode}` to `openkor_ffi.h`, preserving retail side-effect order and strict-aliasing/alignment safety.

#### Scenario: C++ driver economy, flags, licences, deadlines, and waypoints match Rust and
- **WHEN** `ai_drivers.cpp` runs economy, flag, licence, deadline, and waypoint operations across missing vehicles, `NaN` values, flag combinations, unsorted/empty licence vectors (copied via aligned local buffers with `AI_Time()` skipped when empty and called once when non-empty), `DBL_MAX`/`NaN`/`±INFINITY`/finite deadlines (skipping `AI_Time()` on `DBL_MAX`/`NaN`), colliding waypoint IDs, and non-transitive `NaN` triples
- **THEN** all return values, mutated flags/deadlines/vectors, side-effect order (`Player_FirstGoods`, `Vehicle_Value4cd730`, `Player_FromId`, `Driver_CargoFactor` bit-0 short-circuit), retail `std::unique`-without-erase waypoint length, and MSVC `/RTCsu` checks match `crates/openkor-ai` and bit-for-bit

### Requirement: C++ Remaining XAI Save/Load Codecs Cutover and Bounds Safety
`src/ai/ai_stl_legacy.cpp`, `src/ai/ai_drivers.cpp`, and `src/ai/ai_saveload.cpp` SHALL delegate `GLBL`, `NamedRecs_Load`/`vec152`, `read_player_name`, `Waypoint`, `ServiceSlot`, `RouteEntry`, `CGLT`/`GILT`, `PLYX`, `RBOX`, `NBLK`, `Rec4710a0_Load` (104B head), and `PVEH`/`SVEH`/`VHCL` validation to `openkor_ffi.h` with RAII guards, full chunk/subchunk bounds checks, and zero `openkor_ffi.h` includes in `ai_saveload_format.h` or `road.h`.

#### Scenario: Remaining XAI codecs round-trip retail saves byte-for-byte and reject corrupt chunks safely
- **WHEN** `Ai_SaveGlobals`/`Ai_LoadGlobals`, `Player_Save`/`Player_Load`/`Player_LoadBounded`/`Player_SaveX`/`Player_SaveRecord`, `Rec4722c0_Save`/`DriverRec_Load`, `Gilt_Save`/`Load`, `Cglt_Save`/`Load`, `Waypoint_Save`/`Load`, `Rec471b10_*`, `Rec471bf0_Save`/`Rec471cf0_Load`, and `NamedRecs_Load` execute on all 11 retail `DRIVER.pl1` saves and synthetic/corrupt inputs (truncated/negative/overflow sizes, bogus `DSST`/`SBLK`/`VHCL` counts, inner `CGLT` OOB sizes, OOB `edge_id`, bad `GLBL` version/CRC, legacy `"PLYD"` names, throwing post-FFI `AiError`)
- **THEN** valid retail `GLBL`, `GILT`, `PLYX`, `PVEH`/`SVEH`/`VHCL`, `DSST`, `NBLK`, `RBOX`, and `Waypoint` payloads round-trip byte-for-byte, `GLBL` rebases exact 6+1 timestamps and emits version/CRC diagnostics in retail order without leaking RAII buffers, `PLYX` normalizes `b504 != 0` and sign-extends `i16` positions, `NBLK` invokes `Player_SetPosition`, corrupt chunks fail closed without OOM/OOB/cursor rewind/slice UB, and `test_phase7b_pointers`/`test_phase7c_narrowing` still build without `openkor_ffi.h`

### Requirement: C++ Network Station Table, Route Waypoints, and Knuth RNG Cutover
`src/ai/ai_traffic.cpp` and `src/ai/ai_task.cpp` SHALL replace legacy station globals and dead helpers with an opaque `Ht2AiNetTable` for `Static68d308_Init`/`Traffic_Init68d308`/`Mult_46e120`/`Mult_PlayerCount`/`Net_ListMachines`/`Net_SendPlayer`/`Pm_SetForeign`/`Ai_NetMessage`, delegate `Route_Waypoints` to `openkor_road_route_waypoints` (deferring `AiError` 7892 post-FFI), and delegate `Aitra_RngInit` and `AI_ShuffleState_Init` to `openkor_road_rng_init_default`.

#### Scenario: C++ net table, Route_Waypoints, and Knuth RNG initializers match Rust and retail
- **WHEN** `ai_traffic.cpp` and `ai_task.cpp` execute `Net_ListMachines`, `Mult_46e120`, `Mult_PlayerCount`, `Net_SendPlayer` (including empty-table fail-closed), `Ai_NetMessage` (`991`/`992` with `existing -> incoming` racing check and null-safe `AI_ListData`/`994`/out-of-range), `Route_Waypoints` (forward, reversed `dir == 1`, `127` unreachable, `255` error with throwing `AiError` and zero leak, cycle), `AitraInit_46d450`/`AitraInit_484090`, and `AI_ShuffleState_Init`
- **THEN** station sorting, signed load balancing, `0x100` foreign flag, dual `994` diagnostics (`110` then `116`), route hops/costs/7892 errors, and 55-word Knuth RNG tables (preserving non-aliased `seed == 161803398` in `Aitra_RngInit`) match `crates/openkor-ai`, `crates/openkor-road`, and

### Requirement: Pure-Rust Player Spatial Helpers on RoadNetwork
`crates/openkor-ai` SHALL expose `spatial` helpers (`#![forbid(unsafe_code)]`) integrating `openkor_road::RoadNetwork` with typed `RoomId` (`try_to_raw` overflow-safe) and 3-state player lookup (`Sentinel`/`Invalid`/`Valid`) for `advance_player_position` (`15894`/`15895`/`15899`), trajectory projection, `orientation_smoothed_for_player*` (`15422`/`15425`), room lookup, and `right_direction_for_player` (`18163`/`18168`).

#### Scenario: Player spatial helpers preserve retail validation order, 3-state player handling, and overflow safety
- **WHEN** `openkor_ai::spatial` runs `advance_player_position`, `find_player_position_on_trajectory`, `find_player_position_on_trajectory2`, `orientation_smoothed_for_player*`, `room_position_id`, and `right_direction_for_player` across `Sentinel` vs `Invalid` vs `Valid` players, at-target players, empty vs non-empty routes, one-way rooms (`flags & 4`/`8`), `RoomId` `> i32::MAX as u32`, and invalid `PositionId` inputs
- **THEN** `Sentinel` players fall back cleanly without diagnostics, `Invalid` players emit `15894`/`15425`/`18168` in retail order, `orientation_smoothed_for_player` steps via `advance_player_position`, oversized `RoomId` fails closed without wrapping to `-1`, and `right_direction_for_player` applies `first_hop.dir & 1` over room flags or falls back to `right_direction_of`

### Requirement: Non-AI Runtime Thunk Decoupling from ai_world.cpp
Non-AI VC6/STL/allocator/`bad_alloc`/`Array_ForEach`/`List_Erase`/`Vec*`/`StrRef`/`DVec3_Assign`/`Filter1_*` forwarding thunks in `src/ai/ai_world.cpp` SHALL be extracted verbatim into `src/engine/legacy_runtime_thunks.cpp` (reading `Ht2_Global_{64b960,68d20c,659d60}` directly with zero reverse dependency into `ai_world.cpp`) so external non-AI translation units linking `ai_world.cpp` reference strictly AI API, AI vtables, AI static initializers, or `Ai_Report`.

#### Scenario: Linker audit confirms non-AI runtime thunks are decoupled from ai_world.cpp
- **WHEN** `king_rev` builds across all 4 active 64-bit targets (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`) and an `nm` linker audit inspects `openkor_core` object dependencies on `ai_world.cpp.o`
- **THEN** `engine/legacy_runtime_thunks.cpp.o`, `engine/media.cpp.o`, `engine/scene.cpp.o`, `engine/sound_files.cpp.o`, `script/evaluator.cpp.o`, `script/script_bridge.cpp.o`, and `truck/{force_feedback,object_ids,vehicle_physics,vehicle_setup,weather}.cpp.o` have zero undefined symbols resolved by `ai_world.cpp.o`, and all 21/21 `ctest` targets pass

### Requirement: Player Spatial FFI Bridge, ai_world Cutover, and 3-Platform Oracle Parity
`crates/legacy-ffi/src/ai.rs` and `include/openkor_ffi.h` SHALL expose strictly 3 flat non-unwinding player-spatial exports (`openkor_ai_advance_player_position`, `openkor_ai_orientation_smoothed_for_player_f32`, `openkor_ai_right_direction_for_player`) using `Ht2RoadPlayerTarget` (zero `bool`, zero unused exports, paired layout asserts); `ai_world.cpp` and `ai_saveload.cpp` SHALL cut over player spatial queries (non-eager `Player_FirstGoods`, `Load_Road` flag sync) preserving 3-platform Oracle v2 parity.

#### Scenario: Player spatial FFI, Load_Road flag sync, test_ai checks, and 3-platform Oracle v2 pass
- **WHEN** `test_ai` tests all 3 player spatial FFI exports across 3-state `Sentinel`/`Invalid`/`Valid` targets (without eager `Player_FirstGoods` on advance/orientation), non-unwinding `send_cb`/`dir_cb` under `g_throwOnAiError`, `Load_Road` flag sync, `NaN`/invalid `PositionId`, `/RTCsu`, and throwing `AiError`, and `tools/run_scenarios.py` runs sequentially on Windows ARM64, Windows x64, Linux ARM64, and cross-arch `.pl1` round-trip
- **THEN** all `test_ai` differential/negative/RAII checks pass with zero leaks, Oracle v2 passes `3/3` replays + `full_gauntlet (x2)` on all 3 platforms plus `arm64 -> x64` `.pl1` round-trip with zero diffs, and no `crash.txt` or `hang.txt` is generated

### Requirement: Owned AiWorld State, Knuth RNGs, and TaskScheduler Parity
`crates/openkor-ai` SHALL expose an owned `AiWorld` (`world` module) holding `RoadNetwork` with lockstep node/edge metadata, `NetMachineTable`, typed world/catalog registries, first-wins `BTreeMap` name indices, Knuth 55-word RNGs, and `TaskScheduler` matching `Tasks_RunDue`, `Task_RunAndReschedule`, and `Ai_RescheduleLoadTask` (`active` gate, `now > due`, `due += period`, catch-up reset, one-shot deletion vs tail requeue, and `ObstaclesTask` `600..899` s reschedule).

#### Scenario: TaskScheduler active gate, due selection, catch-up, one-shot deletion, and ObstaclesTask reschedule match retail
- **WHEN** `TaskScheduler` runs with `active == false` vs `true`, across periodic, one-shot, behind-schedule (`!(period * 8.0 + due >= now)`), already-overdue vs future `reschedule_load_task`, and `ObstaclesTask` entries under advancing clocks and `world_rng` draws
- **THEN** inactive ticks execute nothing; active ticks execute only the first `now > due` task and clear `active`; periodic tasks requeue at tail and one-shots drop; catch-up resets `due = now + period`; `reschedule_load_task` resets load counters and adjusts `due = now - period * 0.01` only when `!(now > due)`; and `ObstaclesTask` draws `600..899` s from `world_rng` and snapshots prior `due` into `obstacle_next_time` before `due += period`

### Requirement: VFS-Backed Catalog, Road Network (.way), and World (.sch / game.cnf) Loaders
`AiWorld` SHALL load root catalogs (`ms.sch`, `vd.sch`, `names.sch`, `merchandise.sch`, `restable.sch`, `evehicles.sch`, optional `etrashboxes.sch`) and `world_dir` assets (ASCII-nocase-sorted `*.way` with chained per-file MSB CRC32 and iterative post-order DFS edge assembly, `game.cnf`, and sorted `mod_*.sch`) via `openkor_vfs::Vfs` or byte slices, preserving retail diagnostics, `0.1` anchor-weld epsilon, first-wins name maps, and 2003 SGI introsort order.

#### Scenario: Synthetic VFS world, catalogs, .way roads, and game.cnf load deterministically
- **WHEN** `AiWorld::initialize` and `AiWorld::load_game_world` load synthetic SDTE/plain root `.sch` files (including missing optional `etrashboxes.sch` vs missing required `evehicles.sch`), `game.cnf`, mixed-case `*.way` (B-splines, polylines with `< 1e-10` dedup and `> 10000` spans, duplicate `RNOD`, anchor junctions), and `mod_*.sch` (`town` with merchandise indices, `parking`, `service`, `obstacle`, `people`, `ambush`, `nodeevent`) from `MemoryVfs`
- **THEN** `way_crc` chains `!crc32_update` per file starting from `0xFFFF_FFFF`, `Ai_BuildEdgesFrom` assigns post-order edge IDs (`$$$_road_<id>`) iteratively without recursion overflow, `RoadNetwork` bounds/costs/rooms and first-wins `BTreeMap` indices match retail, `towns`/`parkings`/`services` match 2003 SGI introsort order, post-load passes (`vehicles_resolve_models`, `vehicles_average_ratio`, `ambushes_link`, `towns_costs`, `towns_mark_nodes`, `parkings_mark_nodes`, `markets_fill_assortments`, `towns_mark_special`, `cars_check_count`, `build_vehicle_queues`) succeed deterministically, and invalid/missing required inputs emit retail `AiDiagnostic`s

### Requirement: AiWorld Reset, Clear World, Start-Game Setup, and Module Switch Activation
`AiWorld` SHALL implement `clear_world` (`Ai_ClearWorld`), `reset` (`Ai_Reset`), split pre/post-spawn start-game setup (`prepare_start_game` / `finalize_start_game` covering `start_rng`, `StartKey`, `cars_check_count`, `reset_player_rooms`, `players_clear_flags_440`, and all 20 periodic tasks), and `on_module_load_x` (case-sensitive module switch matching, level-3 weather/daylight probabilistic `people` rolls, and case-insensitive `"dr"` `"StartKey"`).

#### Scenario: Reset, clear_world, start_game setup, and on_module_load_x preserve retail invariants
- **WHEN** `clear_world`, `reset`, `prepare_start_game`/`finalize_start_game` (scenarios `0`/`1`/`2`, with and without `saved_xai`), and `on_module_load_x` run across road levels `< 3` vs `>= 3`, daylight (`8.0 < h < 21.0`) vs night, low (`!(grip >= 0.2)`) vs normal grip, and `"DR"`/`"dr"` modules
- **THEN** `clear_world` resets kind names, `"DRIVER"`, and road/catalog registries; `reset` re-seeds `world_rng`, resets settings/market classes/counters/players/presents and `NameEntry` usage counters; `prepare_start_game`/`finalize_start_game` seed `start_rng`, enforce `cars_check_count`, set `StartKey`, clear `0x440` when `(flags & 4) == 0`, and register 20 tasks (with `ObstaclesTask` `due = obstacle_next_time` and 1 `world_rng` draw) only for scenario `0`; and `on_module_load_x` matches module switches case-sensitively and `"dr"` case-insensitively

### Requirement: Full AiWorld XAI Save/Load Orchestration and Post-Load Relinking
`AiWorld` SHALL implement `save_to_xai` (`AI_SaveToStorage`) and `load_from_xai` (`AI_LoadFromStorage`) over `saveload::TotlStream`, checking `GLBL` version/`way_crc`, restoring `world_rng.table` without mutating indices, rebasing exact retail timestamps, applying `ROAD`/`OBST`/`AMBU`/`TOWN`/`PRNT`/`PLYR` records (preserving `OrderNodeWire` `reserved0`/`reserved1`, `set_vr_id`/`set_place`/`set_position`), and running `resolve_player_refs`, bounds-checked `relink_players`, and `fix_players`.

#### Scenario: All 11 retail DRIVER.pl1 XAI streams round-trip through AiWorld and malformed inputs fail safely
- **WHEN** all 11 retail `XAI` streams from `a retail `.pl1` profile (via `OPENKOR_GAME_DIR`)` load into scaffolded `AiWorld` instances via `load_from_xai`, are inspected for restored players/links/towns/presents/roads/ambushes/obstacles/globals/RNG/counters/host events, and re-serialize via `save_to_xai` (plus tests for time-rebasing, `GLBL` RNG index preservation, `Load_Town` `05381` `f8`-then-`f4` `on_sys_log`, duplicate `vr_id`, OOB `parking_id`/`slot_index` lines `653..656`/`676..679`, human skip on `MarkListed`/`Retire`, `Load_FixPlayers` `1`/`9`/`08457`, and truncated/corrupt streams)
- **THEN** all 11 retail saves load cleanly without panicking, preserve all links/counters/flags/`reserved1` values and re-encode identically at the same clock, time-rebasing shifts only retail-rebased fields, and corrupt or missing-entity inputs fail closed with typed `SaveLoadError` or retail `AiDiagnostic`s

### Requirement: Runtime Simulation State, Filter Save/Load Sync, and Task Queue Extensions
`AiWorld` SHALL parse `game.cnf` per-kind player descriptor tuples into `PlayerDescrSpec`, initialize `Player` `Filter1`/`Filter2` states to `Player_Construct` defaults synced bidirectionally with `SBLK` (`filter368 <-> speed_filter`, `filter728 <-> rating_filter`), support `TaskKind::Forfeit { amount_bits }` and `TaskScheduler::push_front` (for `PickPresent` only), route `fix_players` through `ai_player_event` (setting `b792`), and unify serialized `WorldGlobals` (`d6a0 = 20.0`, `kind_ids_a`).

#### Scenario: Retail DRIVER.pl1 saves round-trip byte-for-byte with live Filter1/Filter2 sync and post-load events
- **WHEN** all 11 retail `XAI` streams from `a retail `.pl1` profile (via `OPENKOR_GAME_DIR`)` load into `AiWorld`, live `filter368`/`filter728` states are inspected, `ai_player_event` delivers post-load events, `game.cnf` descriptor tuples parse into `PlayerDescrSpec`, and `TaskScheduler::push_front`/`push_back` schedule `PickPresent` vs `Forfeit`/`Bankrupt`/`Bribe`
- **THEN** all 11 retail streams re-encode identically, `filter368`/`filter728` match decoded `speed_filter`/`rating_filter` bit-for-bit, loaded players have `b792 == true` and receive events unless `events_disabled`/`suppress_events`/`0x40000` gate them, `PlayerDescrSpec` captures `(vehicle_name, owner, pos)`, and only `PickPresent` inserts at queue front

### Requirement: Pure-Rust Driver Helpers, Economy Calculators, Queries, and Core Cargo/Law Mutations
`AiWorld` SHALL implement pure-Rust driver lifecycle helpers (`player_alloc/release_logo`, `player_place`, `player_go_to`, `player_replan*`, `player_swap_vehicles`, `player_hire`, `player_give_back_cargo`, `go_idle`, `net_list_machines`), town/merchandise selectors (`ai_random_order` via `start_rng`), typed world/order/player/bribe/vehicle-order queries (`get_order_list` seeded by `(game_time * 0.0002)`), and cargo/forfeit/damage/guilt/fine mutations matching `src/ai/` and.

#### Scenario: Driver vehicle swap, hiring, order queries, guilt, forfeits, bribe query, and fines match retail
- **WHEN** `get_order_list`, `get_order_info*`, `get_player_order_info`, `get_player_data`, `get_town/parking/merchandise/service/obstacle_info`, `prepare_vehicle_order`, `query_bribe_sum`, `player_swap_vehicles`, `player_hire`/`give_back_cargo`, `go_idle`, `take_order`, `drop_orders_forfeit`, `hit_player`, `orders_remove_expired`, `account_for_guilt`, `fine_for_speeding`, and `cancel_illegal_orders` run on `AiWorld`
- **THEN** local RNG order listing, `start_rng` `ai_random_order`, `crate::orders`/`crate::drivers` valuation, `banner_value` flush, `TOWN_AA` `0x8000`, `0x10000` bankruptcy scheduling, bribe rounding/refusal codes (`0`/`1`/`2`), swap balance checks (`-1`/`-2`), cargo integrity reduction, and `keyed_list_refill`/`drivers_list_carrying` match retail semantics

### Requirement: Pure-Rust Player Positioning, Navigator, Road Discovery, Speeds/Fares, and Relaxation
`AiWorld` SHALL implement pure-Rust player positioning (`set_player_position_all`/`room`/`limited`/`v`, `set_player_matrix*`, `player_place_at_dealer`, `go_to_town_smooth`), junction navigation (`update_navigator`, `navigator_turn` returning `14..=17`), `0x200` road-discovery bounding boxes (`update_player_boxes`), `Filter2` speed/fare updates (`calculate_player_speeds_and_fares`), and `world_rng` anti-overlap position relaxation (`provide_noncontradictory_positions`, `re_uncontradict`).

#### Scenario: Positioning, navigator turns, road discovery, speeds/fares, and anti-overlap relaxation match retail
- **WHEN** `set_player_position_limited`/`room`/`v`, `set_player_matrix*`, `go_to_town_smooth`, `update_navigator`, `navigator_turn`, `update_player_boxes`, `calculate_player_speeds_and_fares`, `provide_noncontradictory_positions`, `get_noncontradictory_position`, and `re_uncontradict` (via `reschedule_load_task`) run across valid, near/far, hired/independent, and tied-position players
- **THEN** limited projection falls back to full projection when outside `[3m, 50m]`/vertical bounds, `navigator_turn` emits `14`/`15`/`16`/`17`, `update_player_boxes` sets edge flag `0x200` and fires `on_road_discovered(0, road)` only when non-flag-16 and span exceeds threshold, `calculate_player_speeds_and_fares` updates `filter368`/`filter408`/`globals.d6a0` and dismisses unpaid drivers with `NO_MONEY_FOR_ADVANCE`, and relaxation consumes exact `world_rng` draws

### Requirement: Pure-Rust Actor Spawning, Markets, Orders, Arrivals, and Competition Lifecycle
`AiWorld` SHALL implement actor lifecycle in `world::actors`: vehicle/name selection, player spawning (`start_world`, `create_players_*`), markets/dealers/hire places, immediate `remove_player` with `0x20000`-driven `kill_delayed_players` and retail `unregister_player`, cargo generation/arrivals (`new_goods`, `load_order`, `act_on_*arrival`, `prescribe_advance`, `player_idle`), and competition standings (`Player::b840`, `last_numbered_message_time`).

#### Scenario: Spawning, orders, arrivals, dealers, competitors, and removal match retail
- **WHEN** `start_world`, `create_player_random` (truck from passed RNG, trailer from `world_rng`), `new_goods` (1-in-5 disguised roll when human rating > `0.25`), `load_order`, `act_on_arrival` (with event-10 return gate and scenario-2 `None` finish payload), `act_on_semi_arrival`, `prescribe_advance` (`human_lead`/`b840`), `add_competitor`, `recalculate_competition_place` (`±12.0` offsets), `report_competition_state` (`YOU_ARE_%d`), `finish_player` (`YOU_CAME_%d`), `order_vehicle`, `markets_grow_once`, `fill_hire_places`, `remove_player`, and `kill_delayed_players` execute
- **THEN** vehicle/name draws stay deterministic, `create_players_regular` sets `filter728 = 0.0` on non-1/2 kinds, `unregister_player` preserves retail `active_count += 1`/`kind_counts -= 1`, `remove_player` flags `0x40000`, emits event `7`, detaches links, and immediately erases the player while `kill_delayed_players` removes `(flags & 0x20000) != 0` players, and order/delivery/competition outputs match `src/ai/ai_world.cpp` and

### Requirement: Pure-Rust Node-Pass, Law, Ambushes, Obstacles, Presents, Races, and Cheats
`AiWorld` SHALL implement world interaction handlers in `world::law_events`: `on_node_pass` with direct navigation wrappers, law/bribe/mafia/chase flows (`offer_bribe`, `clean_before_law`, `mafia_attack`, `update_chased_cars`), ambushes and lights, obstacles (`set_obstacle_active`, `activate_only_obstacle`, `switch_obstacle_to_random`), presents and stray trailers, races (`start_races`, `fill_start_grid`, `race_*`), and `cheat_code`.

#### Scenario: Law, bribes, mafia, ambushes, obstacles, presents, races, and cheats match retail
- **WHEN** `on_node_pass`, `offer_bribe` (pay/refuse/2 s `Bribe` task), `clean_before_law` (overwrite `Fine_ViolationText`), `mafia_attack` (tail `Forfeit` task vs debt pay), `update_chased_cars`, `set_ambush_active` (`state = 0` on both activate/deactivate) vs `ambush_attack` (`state = 1`), `activate_only_obstacle` (bit-64/128 flags + route-table clear + `player_check_route_start`), `switch_obstacle_to_random`, `place_presents`, `pick_present_later` (`push_front`), `loose_semitrailer`, `destroy_present`, `start_races`/`fill_start_grid`/`race_next_checkpoint`/`human_race_tick`, and `cheat_code(2/3)` run
- **THEN** banners, HUD/screen notices, scene switches, ambush lights, present hooks (`on_present_changed` `true`/`false`), trashbox counts, race countdowns (`RACES_TO_TAKE_PLACE_IN`), and violation strings match `src/ai/ai_world.cpp` and

### Requirement: Pure-Rust Multiplayer Wire Sync and External Entry-Point Accessors
`AiWorld` SHALL implement multiplayer sync (`net_send_player` `991`, `net_add_player_states` `992` `PLYD`/`NBLK` vs `PLYX`, and `net_handle_message` `991`/`992`/`994` updating in place without `saved_now` rebasing) plus Stage 4a-6 external accessors (`set_present_vehicle_id`, `present_state_flags`, `query_speed_limit`, `player_set_vehicle_id`, `player_set_money`, `player_flags*`, `player_set_*`, `route_trace_between_nodes`, `clear_world_and_tasks`).

#### Scenario: Multiplayer 991/992/994 round-trips, fail-closed parsing, and external accessors match retail
- **WHEN** `net_send_player`, `net_add_player_states`, and `net_handle_message` process valid and truncated/malformed `991`/`992`/`994` payloads across dirty (`DSST`+`NBLK`) and clean (`PLYX`) players, and external accessors mutate vehicle/present handles, money, flags, slots, and routes
- **THEN** `991` checks `NET_PROTOCOL_VERSION`, duplicates, applies `0x100`, emits events `1`/`9`, and retires on join when needed; `992` checks `should_finish_racing_on_sync` before mutating in place without rebasing; malformed payloads fail closed without panicking; `set_present_vehicle_id`/`player_set_vehicle_id` mirror handles into `vehicle.id0`; `player_set_money` triggers bankruptcy check; and `query_speed_limit` returns ambush `distance_limit` for kind `5`

### Requirement: Pure-Rust Entity Streaming, Full Task Dispatch, `AiWorld::tick`, and `AiWorld::start_game`
`AiWorld` SHALL implement `load_entities` (9-tick throttle, `get_noncontradictory_position`, eviction/load), `check_players`, `process_move`, `check_players_near`, all 20 periodic + 4 one-shot task callbacks, `AiWorld::tick` in exact `Ai_Tick` order (`last_police_time`, `player_idle`, relaxation -> `human_race_tick` -> speeds/fares -> `load_entities`), and unified `AiWorld::start_game`.

#### Scenario: Multi-tick determinism and start_game -> tick -> save -> reload -> tick integration pass
- **WHEN** two independent `AiWorld` instances run `initialize -> start_game -> tick` across identical `MemoryVfs` data and `NullAiHost` timelines, and an `AiWorld` runs `start_game -> tick x N -> save_to_xai -> load_from_xai -> tick x M` exercising all 20 periodic tasks, all 4 one-shot tasks, and `load_entities` streaming/eviction
- **THEN** both deterministic runs produce bit-identical state, RNG tables, globals (`last_police_time`/`last_speed_time`), and host event logs; all 20 periodic and 4 one-shot tasks dispatch cleanly; `load_entities` respects `get_noncontradictory_position`, `vehicle_time_over`, and `vehicle_flag_4012`; and post-reload ticks continue cleanly with preserved links and counters

### Requirement: Complete Non-AI Runtime Helper Extraction from src/ai
All remaining general-purpose non-AI helpers in `src/ai/*` (`Ai_Nothing401d80`, `Ai_Report`, `Rec440dd0_FreeVectors`, `Construct8`, `ConstructStrRef`, `UninitCopyDwords`, `UninitCopyStrRefs`, `Bytes_Clone`, `CharVec_Assign_Impl`, `CharVec_Construct_Impl`, `CharVec_InsertRange_Impl`, `CopyBytes`, `Ai_Abort`, `Filter1_Construct`, `Filter1_SetLength_Impl`, `Filter1_Update_Impl`) SHALL live in `src/engine/legacy_runtime_thunks.cpp` with zero reverse dependencies into `src/ai/*`.

#### Scenario: Linker audit confirms zero non-AI dependencies from script, sound, scene, and thunks into src/ai
- **WHEN** `openkor_core` builds across all 4 active 64-bit targets (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`) and an `nm` audit inspects external undefined symbols resolved by `src/ai/*.o`
- **THEN** `src/script/*`, `src/sound/*`, `src/engine/legacy_runtime_thunks.cpp`, `src/engine/scene.cpp`, `src/engine/media.cpp`, `src/engine/sound_files.cpp`, and `src/engine/oracle.cpp` have zero symbols resolved by `src/ai/*.o`, and `test_ai`, `test_road`, `test_platform_sdl`, `test_phase7b_pointers`, `test_phase7c_narrowing`, and `test_terrain_script` all pass

### Requirement: Isolated External C++ AI, Road, and Oracle Seam
External TUs (`dev_menu`, `scenario`, `main_loop`, `oracle`, `effects`, `game_shell`, `helicopter`, `vehicle`, `world_objects`, `test_platform_sdl`) SHALL access AI/Road state exclusively via clean C/C++ seam functions and pointer-free PODs (`AiLawSnapshot`, `OracleAiSnapshot`), with zero direct dereferences of internal legacy AI structs or legacy AI vector/race globals.

#### Scenario: External TUs build cleanly without internal AI struct derefs and preserve 3-platform Oracle v2 parity
- **WHEN** external TUs use the isolated seam functions (`Ai_RoadEdgeNodeIdsById`, `Ai_RoadObjectCount`, `Ai_RoadObjectAdvance`, `Node_Flags`, `Rec_Field0`, `Player_*` accessors/law/dev-menu helpers, `Ai_RaceState`/`Ai_RacePending`, `Ai_Town*`/`Ai_VehicleDescr*`, `Ai_FillOracleSnapshot`) and all 4 64-bit targets plus 3-platform Oracle v2 (`3/3` replays + `full_gauntlet (x2)` + `arm64 -> x64` `.pl1` round-trip) run
- **THEN** `oracle.cpp` and `test_platform_sdl.cpp` compile without `#include "../ai/ai.h"`, no external TU dereferences internal legacy AI structs or internal vectors, `ctest` passes `21/21` across all 4 targets, Oracle v2 matches with zero diffs, and no `crash.txt` or `hang.txt` is produced

### Requirement: Re-entrancy-Safe AiHost and Complete External AiWorld Accessors
`openkor_ai::AiHost` SHALL pass `&mut AiWorld` into all 7 re-entrant host callbacks (`on_ai_event`, `on_player_finish_event`, `on_present_changed`, `vehicle_load_resource`, `vehicle_release`, `on_apply_cargo`, `vehicle_target_speed`), and `AiWorld` SHALL expose deterministic pure-Rust accessors covering all external C++ AI, road, town, service, vehicle-descriptor, player, present, and oracle seam operations.

#### Scenario: Nested re-entrant host callbacks and external accessors execute soundly in pure Rust
- **WHEN** `AiWorld` invokes re-entrant `AiHost` callbacks during `start_game`, `tick`, `load_entities`, `prescribe_advance`, or any mutating seam call, and callers query or mutate road, node, town, service, vehicle, player, present, and oracle state
- **THEN** `crates/openkor-ai` remains `#![forbid(unsafe_code)]` with zero `std::fs` usage, nested re-entrant callbacks observe and mutate `AiWorld` cleanly via valid Rust reborrows, and unit tests verify all new accessors and parity fixes

### Requirement: Opaque Ht2AiWorld FFI Bridge and Zero Dead Intermediate Exports
`crates/legacy-ffi` SHALL expose all `openkor_ai_world_*` operations on the unified opaque `Ht2TruckWorld` handle (deleting standalone `Ht2AiWorld`, `Ht2AiHostVtable`, `openkor_ai_world_create`, and `openkor_ai_world_destroy`), SHALL enforce fail-closed dual-pointer re-entrancy across all exports via valid Rust reborrows, and SHALL maintain zero dead or zero-caller exports in `crates/legacy-ffi` and `include/openkor_ffi.h`.

#### Scenario: Ht2AiWorld FFI passes layout, re-entrancy, error, and DRIVER.pl1 round-trip tests with zero unused exports
- **WHEN** Rust tests and `tests/test_ai.cpp` (linking `src/ai/ai_host_adapter.cpp` and `src/truck/truck_world_host_adapter.cpp`) exercise unified `Ht2TruckWorld` creation, vtable validation, cross-domain nested re-entrancy (AI <-> Truck), `DRIVER.pl1` `XAI` save/load round-trip, and RAII cleanup across all 4 active 64-bit targets (`ninja-arm64`, `ninja-x64`, `ninja-arm64-dbg`, WSL2 `linux-arm64`)
- **THEN** all `size_of`/`offset_of!` and C++ `static_assert` checks pass, `/RTCsu` passes with zero uninitialized-read traps, `Ht2AiHostVtable` and `Ht2AiWorld` no longer exist, and zero `openkor_ai_*`/`openkor_road_*` exports lack an active C++ caller

### Requirement: Thin C++ AI Adapter, Legacy src/ai Deletion, and 3-Platform Oracle v2 Parity
`king_rev` SHALL route all external AI/Road/Oracle calls through `src/ai/ai_host_adapter.cpp` backed by the shared `Ht2TruckWorld` configured in `src/truck/truck_world_host_bridge.cpp` (deleting `src/ai/ai_host_bridge.cpp` as well as all legacy C++ AI implementation files) and SHALL achieve 100% headless Oracle v2 parity across Windows ARM64, Windows x64, and Linux ARM64.

#### Scenario: Legacy src/ai deletion builds cleanly across 4 targets and passes 3-platform Oracle v2
- **WHEN** `src/ai/ai_host_bridge.cpp` is deleted, `static_inits.cpp` initializes the unified `Ht2TruckWorld` host bridge (configuring AI sentinels, XAI storage callbacks, copter tuning, and `XCycleTask_Run` linkage), and full Rust/CTest/Oracle v2 gates run
- **THEN** `cargo fmt`, `cargo clippy -D warnings`, `cargo test`, `rust_audit.py` (0 violations), `ctest` across all 4 64-bit targets, 3-platform Oracle v2 (`3/3` replays + `full_gauntlet (x2)`), and `arm64 -> x64` `.pl1` round-trip all pass with zero diffs and no `crash.txt`/`hang.txt`

### Requirement: Pure-Rust Town and Warehouse Approach-Pose and Metadata Accessors
`AiWorld` in `crates/openkor-ai` SHALL classify towns into regular bases (`(flags & 3) == 0`), warehouses (`flags & 2`), and fuel depots (`flags & 1`), enumerate `TownEntry` nodes, and compute an on-road approach pose `(position, forward_tangent, room_module, room_name)` backed off `approach_dist_m` meters along the incoming road lane into a town's unload or entry node, exposed via `crates/legacy-ffi/src/ai_world.rs`.

#### Scenario: Approach-pose query resolves incoming road lane before unload node
- **WHEN** `AiWorld::town_approach_pose(town_idx, approach_dist_m, host)` is queried for a town with a valid `unload_node` or entry node connected to the road network
- **THEN** it returns a finite on-road position approximately `approach_dist_m` meters before the target node with tangent pointing into the node, and falls back deterministically to the town node coordinates if no incoming road segment exists

#### Scenario: Base, warehouse, and fuel-depot classification matches retail map flags
- **WHEN** `AiWorld` classifies all loaded retail towns using `Town::extra_i96` flags and exposes entry/unload node IDs through `legacy-ffi`
- **THEN** every regular base, warehouse, and fuel depot is deterministically categorized with zero `HashMap` iteration dependence and matches retail `Town_Flags` semantics

### Requirement: Deterministic AI Trucker-with-Semitrailer Spawn and Cleanup Accessors
`AiWorld` in `crates/openkor-ai` SHALL expose deterministic helpers to spawn a registered AI trucker (`kind=2`) at a specified road `PositionId` with a chosen tractor and semitrailer descriptor (or resolve an existing AI driver's attached trailer resource ID), and cleanly unregister/remove scenario-spawned AI drivers on cleanup without leaking player or trailer records.

#### Scenario: Spawning and removing a scenario AI trucker leaves AiWorld clean
- **WHEN** a scenario spawns an AI trucker with tractor and semitrailer descriptors via `AiWorld` and later removes it during cleanup
- **THEN** the spawned driver holds valid `primary_vehicle` and `trailer_vehicle` entries while active and leaves zero lingering players, vehicle reservations, or stale trailer records after removal

### Requirement: Complete Traffic Violation Fine Text (`DEV-019`)
`AiWorld::fine_violation_text` SHALL append every active traffic violation flag in `law_flags` (`0x01` wrong side, `0x02` reverse gear, `0x04` illegal parking, `0x08` crossing full line, `0x10` changing lane, `0x20` negligence) in ascending bit order, each terminated with `\n`, instead of overwriting earlier lines or omitting the trailing newline on negligence.

#### Scenario: Multiple simultaneous traffic violations are all listed
- **WHEN** `AiWorld::fine_violation_text` is called with `law_flags = 0x01 | 0x08 | 0x20`
- **THEN** the returned string contains the localized text for `VIOLATION_WRONG_SIDE`, `VIOLATION_CROSSING_FULL_LINE`, and `VIOLATION_NEGLIGENCE` in that order, each followed by `\n`

#### Scenario: No active traffic violation flags yields an empty string
- **WHEN** `AiWorld::fine_violation_text` is called with `law_flags = 0`
- **THEN** it returns an empty string without querying violation message keys

### Requirement: License Win Movie Shown Persistence in SBLK (`DEV-025`)
`crates/openkor-ai` SHALL track `licence_movie_shown: bool` per `Player` and persist shown state as `1.0_f64` in `SBLK::reserved24[0..8]` when marked shown or when saving with `licence_movie_shown && licences.is_empty()`, preserving untouched bytes (`0.0` or `-1.0`) and bytes `8..24` for byte-exact retail `.pl1` round-trips. On load, `mark > 0.0` SHALL restore `true`, `mark < 0.0` SHALL restore `false`, and legacy retail `0.0` SHALL infer `!pl.licences.is_empty()`.

#### Scenario: Save/load round-trip preserves licence_movie_shown and infers legacy retail saves
- **WHEN** `AiWorld` saves and reloads players marked shown (`1.0`), carrying an explicit unshown marker (`-1.0`), and legacy retail `SBLK` entries with `reserved24[0..8] == 0.0` both with and without active licences
- **THEN** untouched retail saves keep `reserved24[0..8] == 0.0` byte-for-byte, marked-shown players encode `1.0` without changing `SBLK` size, and loaded flags restore `true` for `1.0` and `0.0` with licences, and `false` for `-1.0` and `0.0` without licences

### Requirement: Same-Road Lane Sharing and Leader-Limited Rail Advance (`DEV-026`)
`crates/openkor-ai` SHALL require `pa.pos.road >= 0 && pa.pos.road == pb.pos.road` alongside matching `current_road_slot` and direction bit (`(flags & 1)`) in `provide_noncontradictory_positions_with` (`shares_lane`), and SHALL clamp each rail-mode player's `prescribe_advance` step in `process_move` (`limit_advance_by_leader`) so it stays strictly outside the `20.0 m` push-apart zone (`20.0 + 1e-3 m`) behind any unfinished same-lane leader ahead along the road tangent.

#### Scenario: Junction traffic on distinct roads does not push apart backward
- **WHEN** two rail-mode AI players occupy different `pos.road` edges with the same `current_road_slot` and direction bit within `20.0 m` of each other at a junction
- **THEN** `provide_noncontradictory_positions_with` does not treat them as lane neighbors and neither vehicle is pushed backward

#### Scenario: Rail-mode follower stops smoothly behind a slower or stopped same-lane leader
- **WHEN** a rail-mode AI player trails a slower or stationary leader on the same `pos.road`, `current_road_slot`, and direction within `20.0 m + advance` (including diagonal and reversed-direction roads across repeated ticks)
- **THEN** `limit_advance_by_leader` clamps the follower's forward step to `(dist - 20.001).max(0.0)` so it queues cleanly without penetrating the `20.0 m` separation zone or oscillating backward

### Requirement: Incremental Deterministic AI World Startup Stepping
`crates/openkor-ai` SHALL expose a step-driven AI startup state machine supporting `NewGame`, `LoadSave`, and `Multiplayer` that executes `load_game_cnf`, sorted `mod_*.sch` parsing in bounded batches, pairwise `towns_costs` pair-by-pair in row-major order, post-load node/market/queue passes (or `load_xai`), and `start_world`/presents/finalize across caller-driven steps, producing bit-for-bit identical `AiWorld` state and RNG sequences to `AiWorld::start_game`.

#### Scenario: Stepped AI startup matches monolithic `AiWorld::start_game` bit-for-bit
- **WHEN** two identical initialized `AiWorld` instances start a fresh game (or restore a saved `XAI` stream) — one via `AiWorld::start_game` and the other by stepping the incremental loader one sub-step at a time until completion
- **THEN** the incremental loader yields multiple intermediate progress steps (across `mod_*.sch` batches, `towns_costs` pairs, and spawn/finalize), reports monotonic progress in `0.0..=1.0`, and ends with identical `start_rng`, `world_rng`, towns, route tables, orders, players, and diagnostics to `AiWorld::start_game`.

#### Scenario: Empty or minimal synthetic worlds complete cleanly without divide-by-zero
- **WHEN** the incremental AI loader runs on a synthetic world with zero `mod_*.sch` files or zero towns
- **THEN** it completes cleanly with finite monotonic progress in `0.0..=1.0` and zero panics or division-by-zero errors.

### Requirement: Complete Session Reset of Road Graph Flags and Spawn Counters
`AiWorld::reset()` SHALL clear obstacle bit `64` on affected `road_net` edges, invalidate cached `route_tables`, clear secret-road discovery bit `512` across `road_net.edges`, and reset per-session `vehicles[*].{active_count, cost_ratio}` and `trashboxes[*].active_count`.

#### Scenario: Restarting on the same map clears prior obstacles, secret roads, and spawn counters
- **WHEN** an active session has a roadblock obstacle, a discovered secret road, spawned presents (`cost_ratio < 1.0`), and active vehicles, and `AiWorld::reset()` runs before a New Game
- **THEN** road edges no longer carry obstacle bit `64` or discovery bit `512`, `route_tables` are cleared, and every vehicle/trashbox resets `active_count = 0` and `cost_ratio = 1.0`

### Requirement: Zero-Side-Effect AI Achievement Signals
`crates/openkor-ai` SHALL define a pure-Rust `AiAchievementSignal` enum and a default no-op `AiHost::on_achievement_signal` callback emitting signals for cargo loads/damage/losses, competitor arrivals, deliveries, fine banners, trip aborts, cash updates, road-node passes, career ring-race wins, and Mafia bribes without perturbing deterministic simulation or `.pl1` state.

#### Scenario: Delivery, cargo damage, and sole Pentium loss emit exact signals
- **WHEN** a local human player loads cargo, takes partial cargo damage, loses a sole `PENTIUM_III` order, or delivers multiple orders with different remaining fractions
- **THEN** `AiHost::on_achievement_signal` receives `CargoLoaded` (with `at_start_money` and active order count), `CargoDamaged`, `OrderLost { is_pentium_iii: true }` (captured before order removal), and `Delivery` carrying total earnings and the minimum integer integrity percentage across all delivered orders.

#### Scenario: Node pass, ring-race win, traffic fines, trip aborts, and Mafia bribe emit signals
- **WHEN** a local human player passes a road node, finishes a career ring race (`scenario == 0`) in first place, receives a traffic-violation banner (`10/11/12/14/15/16`), expires/drops/loses illegal orders, or pays a Mafia protection bribe (`role == 6`, `flags & 8 != 0`)
- **THEN** `AiHost::on_achievement_signal` receives the corresponding typed signal with `safe_sqrt` distance to node `0` where applicable, while `NullAiHost` and deterministic Oracle simulation state remain bit-exact unchanged.
