# rust-ui Delta Specification

## ADDED Requirements

### Requirement: Pure-Rust 31-Achievement Tracker and VFS INI Persistence
`crates/openkor-ui` SHALL implement a deterministic `#![forbid(unsafe_code)]` achievement engine (`AchievementId`, `AchievementStatId`, `AchievementStore`, `AchievementTracker`) covering all 31 achievements and 4 cumulative statistics matching Steamworks App ID `4487840`, persisting `[STATS]` and `[UNLOCKED]` to `achievements.ini` via `openkor_formats::ini` and `Vfs::write_atomic` without touching `TRUCK.INI` or `.pl1`.

#### Scenario: All 12 stat-threshold and 19 event achievements evaluate and persist deterministically
- **WHEN** `AchievementTracker` processes cargo loads, deliveries (including `ACH_BIG_PROFIT_5K >= 10_000`, `ACH_BIG_PROFIT_10K >= 25_000`, and ignoring `earnings < 1.0`), trip faults/clean runs, sole `PENTIUM_III` loss, cash peaks, empty Almazny mountain runs, `>= 142 km/h` (and `<= 100 m/s`) speeds, player tanker explosions, STO used-car service, Peterbilt/Gazelle1C purchases, singleplayer race wins, ZIL career victory, and Mafia bribes
- **THEN** exact matching achievements unlock once, cumulative stats increment monotonically, and `AchievementStore` round-trips cleanly through `achievements.ini` via `Vfs` while falling back safely on missing or corrupt files.

#### Scenario: Replay playback and cheated sessions suppress unlocks and stat mutations
- **WHEN** `AchievementTracker` is marked suppressed for replay playback or cheat activation in the active session
- **THEN** gameplay signals neither unlock achievements nor increment persisted statistics until a clean non-cheated session starts or restarts.

### Requirement: Locale Auto-Detection, HUD Toast Setting, and Animated Toast Overlay
`crates/openkor-ui` SHALL expose `MessTable::is_russian(&self) -> bool`, persist `[HUD] achievement_toasts=1|0` (default `true`) in `openkor.ini`, manage a FIFO toast queue stepped by frame `dt`, pass the active toast view through `HudSnapshot::active_achievement_toast`, and render localized Russian/English animated toast cards on `LogicalCanvas::FullViewport` via `UiDrawList` (`SolidRect` + `UiFontId::Mono8x16`) on non-front-end screens.

#### Scenario: Multiple simultaneous unlocks queue sequentially and localize by `MessTable`
- **WHEN** three achievements unlock on the same delivery with a Russian vs English `MessTable`, `tick_toasts` advances across slide-in, hold, and fade-out durations, and `UiController::build_draw_list` runs on `InGame`, `EndGame`, or `MainMenu` (`800×600`)
- **THEN** toasts display one at a time in unlock order with Cyrillic Russian or English titles on `FullViewport` (`InGame` and `EndGame`), leave the `800×600` front-end canvas untouched, and suppress rendering when `achievement_toasts` is disabled or Photo Mode is active.
