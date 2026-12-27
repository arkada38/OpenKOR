# Proposal: Local Achievements System & HUD Toasts (`local-achievements`)

## Why

Retail *Hard Truck 2: King of the Road* (`v8.0`) has no achievement system, while *King of the Road: Enhanced* tracks 31 gameplay achievements and 4 cumulative statistics (matching Steamworks App ID `4487840`), gated behind Steam's native `steam_api` library. Implementing the core achievement engine, local persistence, and animated HUD toast notifications in **100% pure Rust (`#![forbid(unsafe_code)]`)** gives OpenKOR players on all 4 supported platforms (**Windows, Linux, macOS, and Android** — regardless of whether they own a retail disc, GOG, or Steam copy) immediate achievement progression and visual feedback, while establishing a clean event/unlock surface that an optional Steamworks bridge (Layer 2) can subscribe to later without touching gameplay code.

## What Changes

- **Zero-side-effect AI achievement signals (`crates/openkor-ai`):**
  - Add a read-only `AiAchievementSignal` enum and a default no-op `AiHost::on_achievement_signal(&mut self, _signal: AiAchievementSignal) {}` callback.
  - Emit signals from the exact retail-parity gameplay sites in `AiWorld`: cargo loading (`load_present`, `load_order`), cargo damage & sole-cargo loss (`hit_player`, capturing `sole_cargo` before removal and checking case-insensitive `PENTIUM_III`), competitor arrival (`load_order`, `finish_racing_player`, `competitor_arrived`), cargo delivery (`load_order`, tracking minimum integer `integrity_percent` across all delivered orders), traffic violation event banners (`flush_event_banner`), trip aborts (`task_orders_expired`, `drop_orders_forfeit`, `cancel_illegal_orders`), load-state/cash updates (`account_for_change_in_load_state`), road-node traversal (`on_node_pass` with `safe_sqrt` distance to Almazny node `0`), career ring-race wins (`finish_player` when `scenario == 0`), and Mafia protection bribes (`offer_bribe` role `6`, flag `0x8`).
- **World-layer signal queue & tanker ignition detection (`crates/openkor-world`):**
  - Forward `AiAchievementSignal` through all three `AiHost` bridges (`TruckAiHost` -> default no-op `TruckHost::on_achievement_signal` -> `NativeHostEnv`, plus `DeferredAiAction::OnAchievementSignal` on both `BorrowedNativeAiHost` and `SplitNativeAiHost` flushed in `NativeHostEnv::flush_deferred_ai`), and forward initial tanker ignitions (`CarEffectState::start` returning `true` on `state_10176: 0 -> 1` for `CarTypeRecord::fuel_flag == 3` = `kTrailerTypeTank` at all 3 `physics_step.rs` ignition sites) via default no-op `VehicleHost::on_tanker_ignited` into a bounded presentation-only `VecDeque<WorldAchievementSignal>` (max 256) on `NativeHostEnv`, completely bypassed by headless/oracle simulation and cleared on session reset.
- **Pure-Rust achievement tracker, `achievements.ini` persistence, locale detection & HUD toast renderer (`crates/openkor-ui`):**
  - Add `crates/openkor-ui/src/achievements.rs` implementing:
    - All **31 `AchievementId`s** and **4 `AchievementStatId`s** (`stat_pickups`, `stat_deliveries`, `stat_total_earned`, `stat_peak_cash`) with deterministic `BTreeSet` storage and localized Russian + English titles and short descriptions.
    - `AchievementStore` loading/saving `achievements.ini` (`[STATS]` and `[UNLOCKED]` sections) via `openkor_formats::ini::IniDocument` and `Vfs::read` / `Vfs::write_atomic` (never writing to `TRUCK.INI` or `.pl1`).
    - `AchievementTracker` implementing exact per-trip tracking (`TripState`), Almazny empty-truck highway run tracking (`DiamondRunState`), `142 km/h` speed check (with `<= 100 m/s` plausibility guard), replay/cheat suppression, and a FIFO `VecDeque<AchievementToast>` animation queue driven by real `render_dt`.
    - `draw_achievement_toast` rendering an animated, HiDPI-scaled notification card via `UiDrawList` (`SolidRect` panel + gold accent frame + vector trophy emblem + `UiFontId::Mono8x16` UTF-8/Cyrillic text) on `LogicalCanvas::FullViewport`.
  - Add `MessTable::is_russian(&self) -> bool` in `crates/openkor-ui/src/mess.rs` to auto-select Russian or English toast copy from loaded retail `mess.txt`.
  - Add `[HUD] achievement_toasts=1|0` user preference (default `true`) to `OpenKorSettings` (`openkor.ini`).
- **Live session wiring, cheat/replay gating & HUD integration (`crates/openkor-app`):**
  - Own `AchievementTracker` inside `LiveGameSession` (loaded from `Vfs` on startup, never active in `openkor-headless`).
  - Drain world signals both at the end of each fixed simulation tick and after `execute_ui_actions()` (always draining and discarding while suppressed), plus feed speedometer samples, tanker explosions (checking player truck or hitched trailer, excluding `Ctrl+I`), STO used-car checkout (`UiServiceOutcome::Paid { used_car_warn: true, .. }`), parked vehicle purchase (`UiAction::BuyParkedVehicle`, checking `Peterbilt*` / `Gazelle1C*`), and career victory (`UiEndGameKind::PlayerWin`, checking `Zil*`).
  - Suppress achievement unlocks & stat mutations during `.tr` replay playback, active showcase cutscenes (`active_cutscene.is_some()`), and once cheats or `dev_scenario_runner` `.scn` scripts are activated in the current session (`dev_menu` cheats or retail pause cheats); reset per-run state (`TripState`, `DiamondRunState`, `speed_awarded`, cheat taint) cleanly on new game / load save / restart.
  - Tick toasts with `clamped_dt` inside `LiveGameSession::step_sim` after the `active_movie` early return and before the `paused || freezes_world_with_backdrop()` early return (pausing toast timers during fullscreen movies like `trw.bne`/`trw1.bne` and Photo Mode, while animating smoothly over gameplay, Pause, and `BackWin`), pass the active toast view through `HudSnapshot::active_achievement_toast`, persist `achievements.ini` via `Vfs` only when dirty, and render active toasts on `FullViewport` above gameplay, pause menus, and EndGame (`BackWin`/`BackLoose`) screens while keeping the `800×600` front-end canvas untouched and hiding them cleanly in Photo Mode (`F7`).
  - Document the intentional addition as `DEV-054` in `docs/DEVIATIONS.md`.

## Out of Scope

- **Layer 2 Steamworks FFI bridge** (`libsteam_api.dylib` / `steam_api64.dll` / `libsteam_api.so`, Steam Overlay detection, Steam Workshop sync) — intentionally deferred to a separate change so Layer 1 stays 100% `#![forbid(unsafe_code)]`.
- **Dedicated in-game Achievements browser screen** inside retail 4:3 `EscMenu` bitmaps (can be added later without changing the core store or event hooks).
- **Custom audio assets** or modifications to retail `.pl1`, `.tr`, `.b3d`, `.res`, `.txr`, or `TRUCK.INI` formats.
- **Adding third-party crates** (`serde`, `toml`, etc.) or modifying `openkor-oracle` deterministic outputs.

## Capabilities

### New Capabilities
*(None — extends the existing crate-scoped OpenKOR specifications.)*

### Modified Capabilities
- `rust-ai`: Emit zero-side-effect `AiAchievementSignal` notifications through a default no-op `AiHost::on_achievement_signal` callback at all retail-parity AI/economy/law/road event sites without altering deterministic simulation or `.pl1` state.
- `rust-world`: Buffer presentation-only `WorldAchievementSignal` events in a bounded queue on `NativeHostEnv` (bridging all three `AiHost` adapters and `fuel_flag == 3` tanker ignitions via `VehicleHost`) with zero impact on physics, RNG, headless scenarios, or Oracle v2.
- `rust-ui`: Provide pure-Rust 31-achievement / 4-stat tracking (`AchievementTracker`), `achievements.ini` VFS persistence (`AchievementStore`), `MessTable::is_russian`, `[HUD] achievement_toasts` setting, and animated `UiDrawList` HUD toast notifications.
- `rust-app`: Wire `AchievementTracker` into `LiveGameSession` across all 13 gameplay hooks with replay/cheat suppression, dirty-only `achievements.ini` persistence, `render_dt` toast animation, and Photo Mode suppression, plus record `DEV-054` in `docs/DEVIATIONS.md`.

## Impact

- **Crates:** `crates/openkor-ai`, `crates/openkor-world`, `crates/openkor-ui`, `crates/openkor-app`.
- **Persistence & Docs:** New `achievements.ini` (VFS-backed, separate from `TRUCK.INI` and `.pl1`), `[HUD] achievement_toasts` in `openkor.ini`, `docs/DEVIATIONS.md` (`DEV-054`).
- **Portability & Safety:** 100% pure Rust (`#![forbid(unsafe_code)]`), zero `extern "C"`, zero new crate dependencies, `BTreeSet`/`VecDeque` determinism, works identically on Windows, Linux, macOS, and Android.
