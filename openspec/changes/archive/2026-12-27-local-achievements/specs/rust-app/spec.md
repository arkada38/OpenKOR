# rust-app Delta Specification

## ADDED Requirements

### Requirement: Live Session Achievement Wiring, Cheat/Replay Gating, and HUD Toast Integration
`crates/openkor-app` SHALL wire `AchievementTracker` into interactive `LiveGameSession` (omitted in `openkor-headless`), draining world signals after fixed ticks and UI actions, hooking speedometer/tanker/STO/purchase/career events, suppressing unlocks during `.tr` replays, cutscenes, or cheats, flushing dirty `achievements.ini` via `Vfs`, ticking toasts cleanly across Pause/`EndGame` (paused during movies/Photo Mode), and recording `DEV-054`.

#### Scenario: Live session hooks fire on interactive gameplay and persist only on dirty state
- **WHEN** `LiveGameSession` runs interactive gameplay triggering world signals (including modal actions like `CbSendBribe`), high speed (`>= 142 km/h`), STO used-car checkout (`used_car_warn == true`), parked `Peterbilt`/`Gazelle1C` purchase, or `Zil` career victory
- **THEN** matching achievements unlock, queue localized HUD toasts forwarded via `HudSnapshot::active_achievement_toast` (pausing toast timers during `active_movie` `trw.bne`/`trw1.bne` and animating smoothly over gameplay, Pause, and `BackWin`), write `achievements.ini` via `Vfs` only when state changed, and leave `openkor-headless` and Oracle v2 simulation bit-exact unchanged.

#### Scenario: Cheats, `.scn` dev scripts, replays, cutscenes, and Photo Mode are strictly respected
- **WHEN** a player activates a `dev_menu` gameplay cheat, `dev_scenario_runner` `.scn` script, or retail typed cheat, plays back a `.tr` replay or showcase cutscene, or enters Photo Mode (`F7`)
- **THEN** queued world signals are still drained and discarded while suppressed so stale events never leak afterward, cheat taint resets only on a clean New Game / Load Save / Restart with continuous cheats off, and Photo Mode pauses and hides any active achievement toast cleanly.
