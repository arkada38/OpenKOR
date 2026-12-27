# rust-ui Delta Specification

## ADDED Requirements

### Requirement: Steam Integration Preferences in `openkor.ini`
`crates/openkor-ui` SHALL persist `[STEAM]` user preferences (`enabled=1|0` and `auto_discover=1|0`, both defaulting to `true`) in `OpenKorSettings` via `openkor_formats::ini` and `Vfs` without modifying `TRUCK.INI`, `.pl1`, or adding `serde`/`toml`.

#### Scenario: `[STEAM]` settings default to enabled and round-trip cleanly through `openkor.ini`
- **WHEN** `OpenKorSettings` parses an `openkor.ini` omitting `[STEAM]` vs one specifying `enabled=0` and `auto_discover=0`
- **THEN** missing keys default to `steam_enabled = true` and `steam_auto_discover = true`, explicit values parse case-insensitively (`0`/`1`/`true`/`false`), and `encode_ini()` round-trips deterministically.

### Requirement: Outbound Sync Delta Queue and Silent External Snapshot Merge on `AchievementTracker`
`AchievementTracker` SHALL record pure-Rust `AchievementSyncEvent` deltas (`Unlock`, `AddStat`, `RaiseStat`) drained via `drain_sync_events()`, and provide `merge_external_snapshot(unlocked, stats) -> bool` that silently merges externally unlocked achievements and `max(local, external)` non-negative statistics without pushing HUD toasts or echoing outbound sync events.

#### Scenario: Gameplay mutations emit exact sync deltas while external merges stay silent
- **WHEN** `AchievementTracker` records a delivery unlocking `ACH_DELIVER_FIRST`, drains `AchievementSyncEvent`s, and later merges an external snapshot containing `ACH_SPEED_88MPH` and `stat_deliveries = 47`
- **THEN** the gameplay delivery emits `AddStat(Deliveries, 1)`, `Unlock(DeliverFirst)`, and `AddStat(TotalEarned, profit)`, whereas `merge_external_snapshot` updates local `AchievementStore`, `speed_awarded`, and `diamond_run.awarded`, marks dirty only when changed, enqueues zero HUD toasts, and emits zero outbound sync events.
