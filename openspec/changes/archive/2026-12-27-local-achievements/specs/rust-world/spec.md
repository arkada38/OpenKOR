# rust-world Delta Specification

## ADDED Requirements

### Requirement: Presentation-Only World Achievement Signal Queue and Tanker Ignition Bridge
`crates/openkor-world` SHALL buffer presentation-only `WorldAchievementSignal` entries in a bounded `VecDeque` (max 256) on `NativeHostEnv`, forwarding `AiAchievementSignal` across all three `AiHost` adapters (gating `RaceWon` on singleplayer `net_game_mode == 0`) and recording initial `fuel_flag == 3` tanker ignitions via `VehicleHost`, with zero effect on physics, RNG, headless scenarios, or `.pl1`/`.tr` formats.

#### Scenario: Tanker ignition emits a signal only for fuel-tanker vehicles on initial ignition
- **WHEN** a vehicle with `fuel_flag == 3` (`kTrailerTypeTank`) transitions its fire effect state from `0` to burning across any of the three ignition paths while a non-tanker semitrailer (`category == 3`, `fuel_flag != 3`) also ignites
- **THEN** `drain_achievement_signals` yields a `TankerIgnited` signal only for the `fuel_flag == 3` vehicle on its initial `0 -> 1` transition and never mutates simulation RNG or physics outputs.

#### Scenario: All AI bridges, bounded overflow, and reset preserve headless Oracle invariance
- **WHEN** `NativeHostEnv` receives signals through `TruckAiHost`, `BorrowedNativeAiHost`, or `SplitNativeAiHost`, overflows past 256 undrained entries in headless mode, or resets a session
- **THEN** all three bridges forward signals consistently, `RaceWon` gates on `net_game_mode == 0`, overflow evicts the oldest entry in O(1) memory, reset clears the queue, and simulation snapshots remain bit-exact identical.
