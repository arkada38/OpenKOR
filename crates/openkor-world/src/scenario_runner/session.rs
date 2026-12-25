use std::fmt::Write as _;
use std::sync::Arc;

use openkor_formats::cp1251::{decode_cp1251, encode_cp1251};
use openkor_oracle::dump::OracleFrameSnapshot;
use openkor_oracle::rec::{RecEvent, ReplaySession};
use openkor_oracle::scenario::ScnScript;
use openkor_vfs::Vfs;

use crate::CollisionSolverMode;
use crate::native_host::NativeWorldHost;

use super::menu_shell::{HeadlessMenuShell, MenuAction, MenuScreen};
use super::{ScenarioRunner, VIRTUAL_FRAME_STEP_MS};

#[derive(Debug, Clone, Default)]
pub struct HeadlessSessionConfig {
    pub max_frames: Option<u64>,
    pub save_roundtrip: Option<String>,
    pub save_roundtrip_exit: bool,
    pub load_roundtrip: Option<String>,
    pub emit_dump: bool,
    /// Collision physics solver backend (`Classic` by default for 100% Oracle v2 parity).
    // Deviation DEV-049: opt-in Modern collision solver mode for headless scenario testing.
    pub collision_solver: CollisionSolverMode,
}

pub struct HeadlessSession {
    pub host: NativeWorldHost,
    pub menu: HeadlessMenuShell,
    pub replay: Option<ReplaySession>,
    pub scenario: Option<ScenarioRunner>,
    pub config: HeadlessSessionConfig,
    pub frame_index: u64,
    pub should_quit: bool,
    pub dump_text: String,
    pub stderr_lines: Vec<String>,
    world_live_frames: u32,
    save_roundtrip_done: bool,
    load_roundtrip_done: bool,
    fatal_exit_code: i32,
}

impl HeadlessSession {
    #[must_use]
    pub fn new(
        vfs: Arc<dyn Vfs>,
        replay: Option<ReplaySession>,
        scenario: Option<ScenarioRunner>,
        config: HeadlessSessionConfig,
    ) -> Self {
        let mut host = NativeWorldHost::new(vfs);
        host.world
            .core
            .fleet
            .set_collision_solver(config.collision_solver);
        Self {
            host,
            menu: HeadlessMenuShell::default(),
            replay,
            scenario,
            config,
            frame_index: 0,
            should_quit: false,
            dump_text: String::new(),
            stderr_lines: Vec::new(),
            world_live_frames: 0,
            save_roundtrip_done: false,
            load_roundtrip_done: false,
            fatal_exit_code: 0,
        }
    }

    #[must_use]
    pub fn exit_code(&self) -> i32 {
        if self.fatal_exit_code != 0 {
            return self.fatal_exit_code;
        }
        self.scenario.as_ref().map_or(0, |s| s.exit_code)
    }

    /// Executes one complete retail frame; returns `false` when the session should stop.
    pub fn run_frame(&mut self) -> bool {
        if self.should_quit {
            return false;
        }

        // 1. `Oracle_BeginFrame`: advance replay cursor or virtual scenario clock.
        let (now_ms, frame_events): (f64, Vec<RecEvent>) = if let Some(ref mut rep) = self.replay {
            let Some(evs) = rep.begin_frame().map(<[RecEvent]>::to_vec) else {
                self.should_quit = true;
                return false;
            };
            (rep.current_time_ms(), evs)
        } else if let Some(ref scn) = self.scenario {
            (scn.virtual_time_ms(), Vec::new())
        } else {
            (
                1000.0 + (self.frame_index as f64) * VIRTUAL_FRAME_STEP_MS,
                Vec::new(),
            )
        };

        // Anchor current frame timestamp before PreExecute/ProcessInput so `World_Reset`
        // inside `load_save` / `start_new_game` records the exact retail `Tsc_Now()` timestamp.
        self.host.env.clock.frame_now_ms = now_ms;

        // 2. `PreExecute`: `Scenario_Tick()` (if active).
        if let Some(ref mut scn) = self.scenario {
            scn.tick(&mut self.host, &mut self.menu);
            self.stderr_lines.append(&mut scn.stderr_lines);
            if scn.should_quit {
                self.should_quit = true;
                return false;
            }
        }

        // 3. `v_Execute`: scrollbar auto-scroll in menus, OR `NativeWorldHost::step_frame` in game.
        self.menu.tick_execute();
        if self.host.env.world_loaded && self.menu.is_world_ticking() {
            let _ = self.host.step_frame(now_ms);
            if self.host.env.play_trirr_movie {
                self.menu.hud.wrecked = true;
            }
        }

        // 4. `ProcessInput`: process queued frame events AFTER `v_Execute`, BEFORE `Oracle_EndFrame`.
        for ev in frame_events {
            if let Some(act) = self.menu.process_event(ev, &mut self.host) {
                match act {
                    MenuAction::StartNewGame => {
                        if let Some(ref probe) = self.config.load_roundtrip.clone() {
                            if let Err(e) = self.host.load_save(&self.menu.profile_path, probe) {
                                self.stderr_lines
                                    .push(format!("[HT2-LOAD-ROUNDTRIP] FAIL: {probe}: {e}"));
                                self.fatal_exit_code = 1;
                                self.should_quit = true;
                                return false;
                            }
                            if !self.load_roundtrip_done {
                                self.load_roundtrip_done = true;
                                self.stderr_lines
                                    .push(format!("[HT2-LOAD-ROUNDTRIP] OK: {probe}"));
                            }
                        } else if let Err(e) = self.host.start_new_game(&self.menu.driver_name) {
                            self.stderr_lines
                                .push(format!("[OPENKOR-HEADLESS] start_new_game error: {e}"));
                            self.fatal_exit_code = 1;
                            self.should_quit = true;
                            return false;
                        }
                        self.menu.screen = MenuScreen::InGame;
                    }
                    MenuAction::LoadSaveCp1251(cp_name) => {
                        let res = if let Some(ref probe) = self.config.load_roundtrip.clone() {
                            let r = self.host.load_save(&self.menu.profile_path, probe);
                            if r.is_ok() && !self.load_roundtrip_done {
                                self.load_roundtrip_done = true;
                                self.stderr_lines
                                    .push(format!("[HT2-LOAD-ROUNDTRIP] OK: {probe}"));
                            }
                            r
                        } else {
                            self.host
                                .load_save_cp1251(&self.menu.profile_path, &cp_name)
                        };
                        if let Err(e) = res {
                            let name_str = decode_cp1251(&cp_name);
                            self.stderr_lines.push(format!(
                                "[OPENKOR-HEADLESS] load_save({name_str:?}) error: {e}"
                            ));
                            self.fatal_exit_code = 1;
                            self.should_quit = true;
                            return false;
                        }
                        self.menu.screen = MenuScreen::InGame;
                    }
                    MenuAction::QuitApp => {
                        self.should_quit = true;
                    }
                }
            }
        }

        // 5. `Oracle_EndFrame`: emit canonical frame snapshot.
        if self.config.emit_dump {
            let snap: OracleFrameSnapshot = self
                .host
                .oracle_frame_snapshot(self.frame_index, self.menu.hud.paused);
            let _ = write!(self.dump_text, "{}", snap.format_dump_text());
        }
        self.frame_index += 1;

        if let Some(max_f) = self.config.max_frames
            && max_f > 0
            && self.frame_index >= max_f
        {
            self.should_quit = true;
        }

        // 6. `OPENKOR_SAVE_ROUNDTRIP`: after 5 consecutive `world_loaded` frames, write save entry.
        if let Some(ref probe) = self.config.save_roundtrip.clone()
            && !self.save_roundtrip_done
            && self.host.env.world_loaded
        {
            self.world_live_frames += 1;
            if self.world_live_frames >= 5 {
                self.save_roundtrip_done = true;
                let cp = encode_cp1251(probe);
                match self.host.save_game_cp1251(&self.menu.profile_path, &cp) {
                    Ok(()) => {
                        self.stderr_lines
                            .push(format!("[HT2-SAVE-ROUNDTRIP] OK: {probe}"));
                    }
                    Err(e) => {
                        self.stderr_lines
                            .push(format!("[HT2-SAVE-ROUNDTRIP] FAIL: {probe}: {e}"));
                        self.fatal_exit_code = 1;
                    }
                }
                if self.config.save_roundtrip_exit {
                    self.should_quit = true;
                }
            }
        }

        !self.should_quit
    }

    /// Formats all captured [`openkor_oracle::scenario_snapshot::ScenarioSnapshot`] blocks in canonical `.snap` format.
    #[must_use]
    pub fn format_scenario_snapshots(&self) -> String {
        let mut out = String::new();
        if let Some(ref scn) = self.scenario {
            for snap in &scn.snapshots {
                if let Ok(text) = snap.format_text() {
                    out.push_str(&text);
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Shared Pure-Rust UI / Gameplay World Actions (reused by `openkor-app` & `openkor-ui`)
// ---------------------------------------------------------------------------

impl NativeWorldHost {
    pub(crate) fn empty_ui_runner() -> ScenarioRunner {
        ScenarioRunner::new(
            ScnScript {
                name: String::new(),
                steps: Vec::new(),
            },
            false,
            false,
            1,
        )
    }

    /// Retail 911 emergency recovery / tow-to-road (`command 166`; NOT police helicopter).
    /// Retail `Shell_PayRepair(Player_LoadFactor(1000.0), 9)` emergency 911 road recovery
    /// (`src/truck/game_shell.cpp:1313-1332, 6146-6178`, ESC command `166`).
    ///
    /// Returns `(outcome_code, fee_dollars, used_car_warning)` where `outcome_code`:
    /// - `0`: free recovery (no fee charged)
    /// - `1`: paid recovery + repair/fuel (`mess[9]: "ПЛАТА ЗА ВЫЗОВ $%d"`)
    /// - `2`: insufficient funds (`mess[12]: "НЕДОСТАТОЧНО ДЕНЕГ"`, towed to road only, no repair/charge)
    pub fn ui_call_911_recovery(&mut self, pay_fee: bool) -> (u8, i32, bool) {
        let mut runner = Self::empty_ui_runner();
        self.env.play_trirr_movie = false;

        let Some(car) = ScenarioRunner::player_car(self) else {
            return (0, 0, false);
        };
        let is_truckball = self.env.mp_sync.as_ref().is_some_and(|mp| {
            mp.config.race_type == crate::mp_sync::MultiplayerRaceType::Truckball
        });
        if is_truckball {
            // Retail Truckball 911 (`MenuInGamePause.cpp:242-265`): free instant recovery,
            // full repair (1.0), full fuel (1.0), upright pose without `AiWorld` road lookup.
            runner.full_repair(self);
            if let Some(cab_id) = self.world.core.vehicles.get(car).and_then(|v| v.cab)
                && let Some(cab) = self.world.core.cabs.get_mut(cab_id)
            {
                cab.snap.tipped_13124 = 0;
                cab.wear.ramps[1].set_position(1.0);
            }
            self.recover_truckball_player_upright(car, None);
            self.snap_player_chase_camera();
            return (0, 0, false);
        }
        let pid_opt = ScenarioRunner::player_id(self);
        let used_car_flag = pid_opt.is_some_and(|pid| {
            self.world.with_ai(&mut self.env, |ai, _| {
                (ai.player_flags(pid) & 0x0200_0000) != 0
            })
        });

        // Retail `Player_LoadFactor(1000.0)` (`game_shell.cpp:1313-1332`):
        let cost = self.ui_compute_load_factor(1000.0);
        let cost_i32 = cost.round().max(0.0) as i32;

        if pay_fee && let Some(pid) = pid_opt {
            let cur = ScenarioRunner::player_money(self);
            if !cur.is_finite() || cur <= cost {
                // Insufficient funds: tow to road ONLY (no repair, no fuel, no deduction).
                runner.place_player_on_road(self);
                self.snap_player_chase_camera();
                return (2, 0, false);
            }
            self.world.with_ai(&mut self.env, |ai, ah| {
                ai.player_set_money(pid, (cur - cost).max(0.0), ah);
            });
            self.world.ai.player_clear_flags(pid);
        }

        runner.full_repair(self);
        if let Some(cab_id) = self.world.core.vehicles.get(car).and_then(|v| v.cab)
            && let Some(cab) = self.world.core.cabs.get_mut(cab_id)
        {
            cab.snap.tipped_13124 = 0;
            if cab.wear.ramps[1].position() < 0.3 {
                cab.wear.ramps[1].set_position(0.3);
            }
        }
        runner.place_player_on_road(self);
        self.snap_player_chase_camera();

        if pay_fee {
            (1, cost_i32, used_car_flag)
        } else {
            (0, 0, used_car_flag)
        }
    }

    /// Fully repairs the player truck (optionally deducting a service fee).
    pub fn ui_full_repair(&mut self, free: bool, fee: f64) {
        if !free
            && fee > 0.0
            && let Some(pid) = ScenarioRunner::player_id(self)
        {
            let cur = ScenarioRunner::player_money(self);
            if cur < fee {
                return;
            }
            self.world.with_ai(&mut self.env, |ai, ah| {
                ai.player_set_money(pid, (cur - fee).max(0.0), ah);
            });
        }
        let runner = Self::empty_ui_runner();
        runner.full_repair(self);
    }

    /// Refuels the player truck to full tank (optionally deducting a service fee).
    pub fn ui_refuel_player(&mut self, free: bool, fee: f64) {
        if !free
            && fee > 0.0
            && let Some(pid) = ScenarioRunner::player_id(self)
        {
            let cur = ScenarioRunner::player_money(self);
            if cur < fee {
                return;
            }
            self.world.with_ai(&mut self.env, |ai, ah| {
                ai.player_set_money(pid, (cur - fee).max(0.0), ah);
            });
        }
        if let Some(car) = ScenarioRunner::player_car(self) {
            self.world
                .core
                .vehicles
                .refuel_full(car, &mut self.world.core.cabs);
        }
    }

    /// Clears active police pursuit / law flags on the player.
    pub fn ui_clear_police_and_mafia(&mut self) {
        let runner = Self::empty_ui_runner();
        runner.clear_police_and_mafia(self);
    }

    /// Hires the first available unattached AI driver for the player.
    pub fn ui_hire_first_free_driver(&mut self) -> bool {
        let runner = Self::empty_ui_runner();
        runner.hire_first_free_driver(self)
    }

    /// Teleports the player truck to the approach road of `town_index`.
    pub fn ui_teleport_to_town(&mut self, town_index: usize) -> bool {
        let mut runner = Self::empty_ui_runner();
        runner.teleport_to_town_approach(town_index, -1, 45.0, self)
    }

    /// Adjusts the player's cash balance by `delta` (clamped to `>= 0`).
    pub fn ui_grant_money(&mut self, delta: f64) {
        if let Some(pid) = ScenarioRunner::player_id(self) {
            let cur = ScenarioRunner::player_money(self);
            self.world.with_ai(&mut self.env, |ai, ah| {
                ai.player_set_money(pid, (cur + delta).max(0.0), ah);
            });
        }
    }
}
