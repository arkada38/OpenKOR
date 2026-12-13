# rust-oracle Specification

## Purpose

Provides `#![forbid(unsafe_code)]`, deterministic pure-Rust oracle `.dump`/`.rec` codecs, dump comparison, replay session state machine, and declarative `.scn` scenario parsing in `crates/openkor-oracle`, backing `src/engine/oracle.cpp` and `src/engine/scenario_core.h` through `crates/legacy-ffi`.

## Requirements

### Requirement: Deterministic pure-Rust oracle .dump parser, formatter, tolerance loader, and comparator
`crates/openkor-oracle` SHALL parse `.dump` streams (`FRAME`, base-0 `i`, `f`, 64 MiB cap), format v2 `OracleFrameSnapshot` frames (separate `has_players`, total `player_count`, up to 8 logged slots with `p{i}_x/y/z` world positions, and optional `has_player_car` kinematics/fuel/wear fields, `i64` frame index, compact floats), parse `tolerances.json` into `BTreeMap<String, f64>`, and deterministically compare dumps matching `tools/oracle_compare.py`.

#### Scenario: Retail oracle reference dumps and comparator edge cases match oracle_compare.py
- **WHEN** `openkor-oracle` loads `tests/oracle/tolerances.json` and all `tests/oracle/*.ref.dump` fixtures via `Vfs`, asserts v2 field presence (`has_player_car`, `pcar_*`, `p0_x/y/z` in live frames and `has_player_car == 0` in `menu_idle`), self-compares them, formats synthetic `OracleFrameSnapshot` records (including >8 AI players, `has_players = true` with `player_count = 0`, `has_player_car = 0` and `1`, and logged AI slot positions), and runs negative comparison tests (int diff, float diff beyond tolerance, NaN/Inf, negative tolerance, type mismatch, missing/unexpected field, frame index/count mismatch, malformed lines)
- **THEN** all retail v2 dumps parse with finite floats and self-compare cleanly, formatted v2 snapshots round-trip losslessly, and every negative case produces the exact deterministic failure classification without `HashMap`/`HashSet` iteration-order dependence

#### Scenario: Player vehicle and AI position telemetry round-trips through C++ and legacy-ffi
- **WHEN** `Oracle_EndFrame` emits a frame via `openkor_oracle_format_dump_frame` with a live `TruckCar` (covering both `i1440 == 0`/`mat500` and `i1440 != 0`/`mat1792`, cab fuel ramp vs `f20988` fallback, and `f20992` aggregate wear/damage) and `AiPlayerNode` slots (both 3D `dw88 & 1` `pos616` and on-rails `data304`)
- **THEN** the emitted `.dump` text contains `i has_player_car 1`, all deterministic `pcar_*` fields, and `f p{i}_x/y/z` in canonical order without mutating game state or dereferencing stale `PlayerView`/vehicle pointers

### Requirement: Pure-Rust .rec stream parser, formatter, and replay session backing oracle.cpp
`crates/openkor-oracle` SHALL parse and format `.rec` streams (`F <idx> <ms>` rejecting non-finite timestamps, `E <msg> <x> <y> <key>`, 64 MiB cap) and provide a step-driven `ReplaySession` (per-frame `RecEvent` slices, `+0.001` ms clock, EOF quit) backing `src/engine/oracle.cpp` via `legacy-ffi` while preserving binary reading, `CloseFiles()` cleanup, `g_injecting`, replay precedence, and `g_timeOverrideHook`.

#### Scenario: Record, replay, virtual time stepping, dump emission, and max-frames parity
- **WHEN** `openkor-oracle` tests parse all `tests/oracle/*.rec` fixtures via `Vfs` and `test_platform_sdl` exercises `Oracle_EnsureInit`, `Oracle_BeginFrame`, `Oracle_RecordEvent`, `Oracle_OverrideTime`, `Oracle_EndFrame` (with `OPENKOR_ORACLE_DUMP`), replay EOF, env precedence, and `g_timeOverrideHook` persistence across `Oracle_Shutdown`, followed by full `tools/run_scenarios.py` regression runs
- **THEN** recorded `.rec` and `.dump` files parse cleanly, replay injects identical `InputEvent` sequences and monotonic `+0.001` ms timestamps, `OPENKOR_ORACLE_MAX_FRAMES` clears replay state and triggers quit on the exact boundary frame, and all 3 headless oracle scenarios pass across Windows ARM64 and x64

### Requirement: Pure-Rust declarative .scn scenario parser and pager CP1251 encoder backing scenario_core.h
`crates/openkor-oracle` SHALL parse `.scn` scripts via text or `Vfs` (256 KiB cap, `SCN_MAX_STEPS = 2048`, UTF-8 with CP1251 fallback) supporting all v1 and v2 `ScnOp`/`ScnCond`, `ScnAiRole`, `"..."`/`\"` tokenization, 10-token cap, `parse_key_spec`, MSRV-1.85 UTF-8 truncation, and whole-slice UTF-8/CP1251 pager encoding, backing `src/engine/scenario_core.h` via callback FFI without stack spikes or strict-aliasing casts.

#### Scenario: All retail .scn scripts, unit parser cases, raw CP1251 inputs, and error line numbers match C++ behavior
- **WHEN** `openkor-oracle` parses all scripts in `tests/scenarios/*.scn` via `Vfs` and `test_platform_sdl` runs `test_scenario_core` (key/action specs including `vk_` octal/hex, `act_46`, rejected `f11`, conditions, 7-token `tp_xyz`, `SCN_MAX_STEPS`, NULL pointers, raw CP1251 bytes `0x80..=0xFF`, invalid commands/args/line numbers, and UTF-8→CP1251 pager conversion)
- **THEN** every valid script parses with identical opcodes, operands, defaults, and UTF-8/CP1251 strings, and every invalid script fails with the exact 1-based line number and diagnostic message

#### Scenario: New v2 scenario opcodes, conditions, and expanded step limits parse cleanly
- **WHEN** `openkor-oracle` and `test_scenario_core` parse `tp_toward`, `face_xyz`, `tp_warehouse`, `tp_town <spec> [approach_m]`, `tp_order_dest [approach_m]`, `cleanup`, `spawn_mine_ahead`, `spawn_spikes_ahead`, `spawn_ai_trucker`, `sweep_vehicles`, `sweep_bases`, `sweep_warehouses`, `sweep_weather_time`, `snapshot`, `reload_save`, `tire_punctured`, `mine_exploded`, `near_xyz`, and >512-step scripts
- **THEN** every valid v2 directive parses with exact defaults and error diagnostics while preserving 100% backward compatibility with v1 `.scn` scripts

### Requirement: Deterministic scenario telemetry snapshot codec and cross-build comparator
`crates/openkor-oracle` SHALL provide pure-Rust (`#![forbid(unsafe_code)]`, `BTreeMap`-ordered) formatting, parsing, and tolerance-aware comparison for named scenario telemetry checkpoints (`SNAPSHOT <tag>` with player kinematics, trailer, punctures, fuel, wear, money, cargo, weather/hour/zone, camera, and entity counts), exposed via `crates/legacy-ffi/src/oracle.rs`.

#### Scenario: Scenario snapshots round-trip and detect cross-build regressions deterministically
- **WHEN** `openkor-oracle` formats a sequence of `ScenarioSnapshot` records, parses them back, and compares identical vs perturbed snapshots (float drift beyond tolerance, missing tag, puncture/trailer/cargo mismatch, NaN/Inf)
- **THEN** canonical snapshots round-trip losslessly, identical cross-arch snapshots pass within configured tolerances, and any divergence reports the exact snapshot tag, field name, and both values deterministically

### Requirement: Sound FFI bridge, crate layering, and cross-target verification
`crates/openkor-oracle` SHALL declare `#![forbid(unsafe_code)]`, depend exclusively on `openkor-vfs` and `openkor-formats`, forbid `println!`/`eprintln!`, and expose non-unwinding, uninit-safe C-ABI helpers with explicit NULL/empty-slice/lifetime contracts solely through `crates/legacy-ffi/src/oracle.rs` with symmetric `openkor_free_bytes` / `openkor_oracle_replay_free` ownership.

#### Scenario: Workspace audit, multi-architecture builds, ctest, and oracle checks pass
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `python tools/rust_audit.py`, `python -m unittest tests/test_oracle_compare.py`, sequential Windows MSVC (`ninja-arm64`, `ninja-arm64-dbg`, `ninja-x64`) + WSL2 `linux-arm64` builds/`ctest`, and `tools/run_scenarios.py` execute
- **THEN** all Rust, Python, CTest, and headless oracle gates pass with 0 audit violations and no `../game/crash.txt`
