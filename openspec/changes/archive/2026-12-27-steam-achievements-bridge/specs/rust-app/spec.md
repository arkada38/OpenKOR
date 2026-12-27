# rust-app Delta Specification

## ADDED Requirements

### Requirement: Safe Out-of-Process Steam Bridge Client and Bidirectional Session Sync
`crates/openkor-app` SHALL provide a `#![forbid(unsafe_code)]` `SteamBridgeClient` spawning `openkor-steam-bridge` on desktop interactive `openkor` runs only (disabled in `openkor-headless`, Android, unit-test defaults, and when `[STEAM] enabled=0`), performing non-blocking bidirectional startup sync and live delta forwarding, shutting down cleanly on exit, and recording `DEV-056`.

#### Scenario: Startup snapshot merges Steam progress silently and pushes offline local progress
- **WHEN** `SteamBridgeClient` connects to a bridge reporting `ACH_DELIVER_FIRST` and `stat_deliveries = 47` while local `achievements.ini` has `ACH_TANKER_BOOM` and `stat_pickups = 70` (vs Steam `63`)
- **THEN** `LiveGameSession` merges `ACH_DELIVER_FIRST` and `stat_deliveries = 47` into `AchievementTracker` without showing a HUD toast, flushes `achievements.ini`, and sends `UNLOCK ACH_TANKER_BOOM` and `RAISE stat_pickups 70` to the bridge.

#### Scenario: Missing helper, disabled config, Android, or broken pipe never disturbs gameplay
- **WHEN** `openkor-steam-bridge` is absent, exits with `UNAVAILABLE`, closes its pipe mid-session, or `[STEAM] enabled=0` / `enable_steam_bridge=false` / `openkor-headless` is active
- **THEN** `LiveGameSession` disables the bridge cleanly without panicking, blocking frames, or disrupting local achievements, simulation determinism, or Oracle v2.
