# Design: Local Achievements System & HUD Toasts (`local-achievements`)

## Context

See `proposal.md` for motivation and scope. OpenKOR enforces a strict acyclic 18-crate DAG (`AGENTS.md`):
- `openkor-ai` depends on `openkor-math`, `openkor-vfs`, `openkor-formats`, `openkor-road`, `openkor-script` (never `openkor-world`/`openkor-ui`).
- `openkor-world` depends on `openkor-ai`, `openkor-physics`, `openkor-formats`, `openkor-vfs`, etc. (never `openkor-ui`).
- `openkor-ui` depends strictly on leaf headless crates (`openkor-math`, `openkor-vfs`, `openkor-formats`).
- `openkor-app` composes `openkor-world`, `openkor-ui`, `openkor-render`, `openkor-audio`, and `Vfs`.

All 17 library/app crates enforce `#![forbid(unsafe_code)]`, deterministic collection ordering (`BTreeMap`/`BTreeSet`), UTF-8 internal strings, `Vfs`-only I/O, and zero `serde`/`toml` dependencies. Retail formats (`.pl1`, `.tr`, `TRUCK.INI`) and `openkor-oracle` simulation determinism MUST remain bit-exact unchanged.

## Goals / Non-Goals

**Goals:**
- Track all 31 achievements and 4 cumulative statistics matching Steamworks App ID `4487840` (`king_enhanced/src/game/achievements/Achievements.cpp`) with exact edge-case parity.
- Keep simulation, RNG, `.pl1`, `.tr`, and `openkor-oracle` 100% invariant (zero mutation from achievement tracking).
- Persist progress atomically to `achievements.ini` via `openkor_formats::ini` and `Vfs` across Windows, Linux, macOS, and Android.
- Render smooth, HiDPI-safe, localized (RU/EN) HUD toast notifications via `UiDrawList` on `LogicalCanvas::FullViewport` with FIFO queueing and clean Photo Mode & movie suppression.
- Structure `AchievementTracker` so a future optional Layer 2 Steamworks bridge can subscribe to newly unlocked `AchievementId`s and stat deltas without re-touching gameplay code.

**Non-Goals:**
- Steamworks FFI / `libsteam_api` loading (deferred to Layer 2).
- Adding a new retail-bitmap button to `EscMenu` or a full-screen achievement gallery.
- Adding custom sound assets or new third-party dependencies.

## Decisions

### 1. Zero-Side-Effect Signal Seam (`openkor-ai` -> `openkor-world` -> `openkor-app`)
- **Decision:** Add `pub enum AiAchievementSignal` in `crates/openkor-ai/src/host.rs` and a default no-op method `fn on_achievement_signal(&mut self, _signal: AiAchievementSignal) {}` on `AiHost`. In `crates/openkor-world`, `NativeHostEnv` (`crates/openkor-world/src/native_host/env.rs`) owns a bounded presentation-only `VecDeque<WorldAchievementSignal>` (`MAX_PENDING_ACHIEVEMENT_SIGNALS = 256`, evicting `pop_front()` on overflow just like `UiWorldEvents`, cleared on session reset, never read by physics/AI/oracle). Because `openkor-world` calls `AiWorld` through **three** `AiHost` adapters, all three forward `on_achievement_signal`:
  1. `TruckAiHost<'_, H>` (`truck_world.rs`) -> default no-op `TruckHost::on_achievement_signal` (`host.rs`) -> implemented on `NativeHostEnv` (`native_host/host_impls.rs`).
  2. `BorrowedNativeAiHost<'_>` (`native_host/ai_bridge.rs`) -> buffers `DeferredAiAction::OnAchievementSignal(signal)`.
  3. `SplitNativeAiHost` (`native_host/ai_bridge.rs`) -> buffers `DeferredAiAction::OnAchievementSignal(signal)`.
  `NativeHostEnv::flush_deferred_ai` (`native_host/env.rs`) drains `DeferredAiAction::OnAchievementSignal` into `NativeHostEnv::push_ai_achievement_signal` (which gates `RaceWon` on singleplayer `self.input.net_game_mode == 0`).
- **Rationale:** Wiring all three adapters guarantees zero dropped signals regardless of which call path invokes `AiWorld` (`hit_player`/`on_node_pass` via `SplitNativeAiHost`, `load_order`/`offer_bribe` via `TruckAiHost`), while default no-op methods keep existing tests/scenario runner untouched and bounded `VecDeque` keeps headless memory O(1).
- **Alternative considered:** Polling `AiWorld` diff state from `openkor-app` each tick — rejected because transient events (competitor arrival during an order, sole `PENTIUM_III` cargo loss before removal, per-order minimum delivery integrity, traffic violation banner IDs, Mafia bribe flags) are lost once the tick completes.

### 2. Exact Retail-Parity Mapping of All 16 Hook Call Sites
All 31 achievements (12 stat-threshold + 19 event) and 4 stats (`stat_pickups`, `stat_deliveries`, `stat_total_earned`, `stat_peak_cash`) map 1:1 to verified OpenKOR code paths:
1. `CargoLoaded` (`AiWorld::load_present` in `law_events.rs` & `AiWorld::load_order` in `actors.rs`): captures `is_local_human`, `at_start_money = (money - globals.start_money).abs() < 0.01`, and `active_orders = player_orders_checked(...).len()`.
2. `CargoDamaged` (`AiWorld::hit_player` in `economy/law_orders.rs`): emitted once per damaged human order.
3. `OrderLost` (`AiWorld::hit_player` in `economy/law_orders.rs`): captures `sole_cargo` **before** `orders_remove_empty(...)`; checks `merchandise.get(idx).is_some_and(|m| m.id.eq_ignore_ascii_case("PENTIUM_III"))`.
4. `CompetitorArrived` (`AiWorld::load_order`, `finish_racing_player`, and `competitor_arrived` covering both `act_on_arrival` sites in `actors.rs`).
5. `Delivery` (`AiWorld::load_order` in `actors.rs`): accumulates `let mut integrity_percent = 100_i32; integrity_percent = integrity_percent.min((ord.remaining_fraction * 100.0) as i32);` across all delivered human orders (avoiding `info.integrity` overwrite bug) and passes total `earnings = sum`. Matching `king_enhanced/src/game/achievements/Achievements.cpp:49-50, 227-238`, profit accounting ignores `!(earnings >= 1.0)`, truncates `profit = earnings as i32`, adds `profit` to `stat_total_earned`, and unlocks **`ACH_BIG_PROFIT_5K` at `profit >= 10_000`** and **`ACH_BIG_PROFIT_10K` at `profit >= 25_000`**.
6. `EventBanner` (`AiWorld::flush_event_banner` in `world/mod.rs`): emits `banner_id`; tracker counts violation IDs `10 | 11 | 12 | 14 | 15 | 16`.
7. `TripAborted` (`task_orders_expired` in `tick.rs`, `drop_orders_forfeit` and `cancel_illegal_orders` in `economy/law_orders.rs`).
8. `LoadStateChanged` (`account_for_change_in_load_state` in `economy/law_orders.rs`): emits `money` for `stat_peak_cash` and `ACH_MAX_CASH` (`>= 100_000`, ignoring `!(money >= 1.0)`).
9. `NodePassed` (`AiWorld::on_node_pass` in `law_events.rs`): computes `dist_to_almazny` from `self.road_net.nodes[0].pos` using `openkor_math::safe_sqrt` when `node >= 0 && (node as usize) < nodes.len()`, plus `active_orders`. Tracker implements exact `DiamondRunState` (`HIGHWAY_NODES = [1141, 1144, 1168, 1169, 1170, 1171, 696]`, `ALMAZNY_NODES = [0, 1, 2, 3, 4]`, `MIN_APPROACH_DIST = 100.0`).
10. `RaceWon` (`AiWorld::finish_player` in `actors.rs` when `self.globals.scenario == 0 && (info.flags & 1) != 0 && is_human`): `NativeHostEnv` forwards `RaceWon` only when `self.input.net_game_mode == 0` (singleplayer), keeping it distinct from cargo competition deliveries.
11. `MafiaProtectionPaid` (`AiWorld::offer_bribe` in `law_events.rs` when `taker_kind == 6 && (flags & 8) != 0 && giver.is_local_human()`).
12. `TankerIgnited { car_id }` (`crates/openkor-world/src/vehicle/types.rs` + `physics_step.rs` + `player_view.rs`): change `CarEffectState::start` to return `bool` (`true` on `state_10176: 0 -> 1`, `false` if already burning), add a default no-op `fn on_tanker_ignited(&mut self, _car_id: TruckCarId) {}` on `VehicleHost`, and invoke it at all 3 ignition sites in `physics_step.rs` (`CarFleet::car_scene_event` `FireZone`, `CarFleet::car_hit`, `CarFleet::car_step_pre`) whenever `start()` returns `true` and `car_type_record(catalog, car_type).is_some_and(|r| r.fuel_flag == 3)` (`kTrailerTypeTank`, NOT `category == 3` which includes all semitrailers). `NativeHostEnv` implements `on_tanker_ignited` to push `WorldAchievementSignal::TankerIgnited { car_id }`. `LiveGameSession` validates that `car_id` is the player's truck or its `hitch_partner` and that debug `Ctrl+I` is not held.
13. `Speedometer` (`LiveGameSession::step_one_fixed_frame`): reads player vehicle velocity magnitude `speed_mps` (`speed_mps * 3.6 >= 142.0 && speed_mps <= 100.0` -> `ACH_SPEED_88MPH`).
14. `UsedCarServiced` (`LiveGameSession` handling `UiAction::ServiceApplyTransaction` -> `UiServiceOutcome::Paid { used_car_warn: true, .. }`, matching STO-only checkout in `MenuInGameService.cpp:498`).
15. `VehiclePurchased` (`LiveGameSession` handling `UiAction::BuyParkedVehicle` only — NOT `SwapVehicleWithDriver` hired exchanges — matching ASCII case-insensitive prefix `Peterbilt` / `Gazelle1C` on `CarTypeRecord::type_name`).
16. `CareerWon` (`LiveGameSession` handling `UiEndGameKind::PlayerWin`, matching ASCII case-insensitive prefix `Zil` on the attached player vehicle's `CarTypeRecord::type_name`).

### 3. Placement of `AchievementTracker`, Persistence & Toast Renderer in `crates/openkor-ui`
- **Decision:** Put the pure-Rust catalog, tracker, `achievements.ini` store, `AchievementToastView`, and `draw_achievement_toast` in `crates/openkor-ui/src/achievements.rs`, and `MessTable::is_russian(&self) -> bool` in `crates/openkor-ui/src/mess.rs`.
- **Rationale:** `openkor-ui` already owns `OpenKorSettings` (`openkor.ini`), `MessTable`, `UiDrawList`, `UiColor`, and `UiFontId::Mono8x16`, and depends only on leaf headless crates (`openkor-math`, `openkor-vfs`, `openkor-formats`). Keeping all achievement logic and toast layout inside `openkor-ui` guarantees 100% headless unit-testability without GPU/winit and zero DAG layering issues.
- **Alternative considered:** Putting tracker in `openkor-world` and toast rendering in `openkor-ui` — rejected because it splits one cohesive presentation-only feature across two crates and forces duplicate ID enums or cross-crate mapping.

### 4. Persistence Format (`achievements.ini` via `Vfs`)
- **Decision:** Store local progress in `achievements.ini` at the VFS root using `openkor_formats::ini::IniDocument` and `Vfs::write_atomic`:
  ```ini
  [STATS]
  stat_pickups=0
  stat_deliveries=0
  stat_total_earned=0
  stat_peak_cash=0

  [UNLOCKED]
  ACH_NEW_GAME=1
  ```
- **Rationale:** Follows `AGENTS.md` §2.8 (no `serde`/`toml`, never touch `TRUCK.INI` or `.pl1`, works identically on Windows/Linux/macOS/Android scoped storage). Deterministic key order from enum array iteration; write occurs only when `dirty == true` (a stat changed or a new achievement unlocked). Missing or malformed `achievements.ini` logs a warning and starts cleanly with empty state.
- **User toggle:** `[HUD] achievement_toasts=1|0` (default `true`) in `openkor.ini` (`OpenKorSettings::achievement_toasts`).

### 5. Replay, Cutscene, and Cheat Suppression + Signal Draining
- **Decision:** `LiveGameSession` gates all achievement updates with `achievements_suppressed()`:
  - Active `.tr` replay playback (`self.is_replay_playing()`),
  - Active showcase cutscene (`self.active_cutscene.is_some()`),
  - Cheat taint (`session_tainted_by_cheats` set whenever any gameplay cheat or scripted scenario runs — continuous `dev_menu` toggles `god_mode`, `inf_fuel`, `ignore_police`, `freeze_time`, `freeze_weather`, `reveal_map`, `free_cam`, one-shot gameplay `dev_menu` actions like free repair/refuel, teleport, spawn vehicle, upgrades, licenses, money cheats, clear police/traffic, non-cutscene `dev_scenario_runner` `.scn` runs via `UiAction::DevRunScenarioFile`, or retail pause cheats `SLALLCHEATS`..`SLRECOVER`).
- **Drain discipline:** Drain `self.host.drain_achievement_signals()` both at the end of `step_one_fixed_frame()` **and** right after `execute_ui_actions()` (so modal actions like `UiAction::CbSendBribe` unlock immediately while `freezes_world_with_backdrop()` pauses sim ticks). Always drain even when `achievements_suppressed()` is true (discarding drained signals) so stale replay/cutscene events never leak once playback ends.
- **Reset lifecycle:** On New Game, Load Save, or Restart, `AchievementTracker::reset_run_state()` clears `TripState`, `DiamondRunState`, `speed_awarded`, and `session_tainted_by_cheats` (then immediately re-evaluates whether any continuous `dev_menu` cheat toggles remain enabled so an active `god_mode` cannot carry into a fresh run).

### 6. HUD Toast Data Flow, Timing & Rendering (`UiDrawList` on `FullViewport`)
- **Data flow:** Add `pub active_achievement_toast: Option<AchievementToastView>` to `HudSnapshot` (`crates/openkor-ui/src/hud/mod.rs`), populated in `LiveGameSession::build_hud_snapshot()` from `self.achievements.active_toast_view(self.ui.mess.is_russian())`.
- **Timing in `LiveGameSession::step_sim`:** Call `self.achievements.tick_toasts(clamped_dt.min(0.1) as f32)` inside `LiveGameSession::step_sim` **after** the `self.active_movie.is_some()` early return and **before** the `self.paused || self.ui.freezes_world_with_backdrop()` early return, gated on `!self.photo_mode.active && self.world_loaded && !self.ui.is_front_end()`. This ensures:
  - Fullscreen movies (`trw.bne` for `ACH_RACE_WON`, `trw1.bne` for `ACH_MONOPOLY_ON_ZIL`) do **not** burn through the 4.8 s toast unseen — the toast starts animating as soon as gameplay or `BackWin` becomes visible!
  - `Pause` menus, economy modals, and `EndGame` (`BackWin`/`BackLoose`) keep the toast animating smoothly!
  - Photo Mode (`F7`) pauses and hides the toast cleanly.
- **Rendering in `UiController::build_draw_list`:** Emit `draw_achievement_toast` from `snap.active_achievement_toast` gated by `!snap.photo_mode_active && self.options.openkor.achievement_toasts` on both the `EndGame` early-return branch (`LogicalCanvas::FullViewport`) and the main non-front-end return (`LogicalCanvas::FullViewport`), keeping the `800×600` front-end (`is_front_end()`) branch completely untouched.
- **Visual design:**
  - Card anchored bottom-right (`margin = 16 * scale`, above bottom status prompt band `y = vh - card_h - 44 * scale`), width scaled cleanly by HiDPI factor `scale = (vh / 720.0).clamp(1.0, 2.0)` clamped to `<= vw - 32.0`.
  - `SolidRect` dark backdrop (`PANEL_BG` alpha-multiplied by animation opacity), 1px `PANEL_BORDER` frame, 4px left `ACCENT` gold bar, crisp geometric trophy badge drawn with `SolidRect` primitives, and 3 lines of UTF-8 text via `UiFontId::Mono8x16` (`ДОСТИЖЕНИЕ ОТКРЫТО` / `ACHIEVEMENT UNLOCKED` in `ACCENT`, localized title in `WHITE`, short description in `TEXT_MUTED`).
  - Animation phases: `0.35 s` ease-out horizontal slide-in & fade-in → `4.0 s` hold → `0.45 s` fade-out. Multiple simultaneous unlocks play sequentially from the FIFO queue.

### 7. Crate Layering, Safety, Determinism & 4-OS Audit
- `#![forbid(unsafe_code)]`: Preserved on all 17 crates (zero `unsafe`, zero `extern "C"`).
- Crate DAG: `openkor-ai` (no new deps), `openkor-world` (no new deps), `openkor-ui` (no new deps), `openkor-app` (no new deps).
- Determinism: `BTreeSet<AchievementId>`, `VecDeque<AchievementToast>`, array-ordered INI encoding; zero `HashMap`/`HashSet` iteration.
- 4-OS portability: Pure Rust + `Vfs` + `UiDrawList` works identically on Windows, Linux, macOS, and Android.

## Risks / Trade-offs

- **[Risk] `ACH_DIAMOND_RUN` uses hardcoded retail road node IDs (`1141, 1144, 1168..1171, 696` and `0..4`)** → Mitigation: Always bounds-check `node` against `road_net.nodes.len()` before indexing so custom map mods never panic; matches `king_enhanced`'s documented behavior.
- **[Risk] `EndGame` (`BackWin`) and `MainMenu` (`800×600`) return early in `UiController::build_draw_list`** → Mitigation: Emit `draw_achievement_toast` on both `EndGame` (`FullViewport`) and main `InGame` (`FullViewport`) returns while explicitly skipping the `800×600` front-end branch.
- **[Risk] `openkor-app` disk writes on every money/pickup change could stutter on slow storage** → Mitigation: Flush `achievements.ini` via `Vfs::write_atomic` only when `dirty` is set (rare discrete events, never per frame).
- **[Risk] Future Layer 2 Steam bridge needs to sync newly unlocked achievements and stat deltas** → Mitigation: `AchievementTracker` returns newly unlocked `AchievementId`s and exposes `store()` stats cleanly, giving Layer 2 a single subscription point without touching gameplay hooks.
