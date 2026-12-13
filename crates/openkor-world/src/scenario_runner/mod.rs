//! Pure-Rust headless menu shell, `.rec` replay session, and declarative `.scn`
//! scenario runner directly over [`NativeWorldHost`] (`#![forbid(unsafe_code)]`, Stage `4d-1c`).
//!
//! Covers:
//! - [`HeadlessMenuShell`]: exact `800x600` retail Main Menu, Single Player / Save `ListBox`
//!   (`DRIVER.pl1` `listofgames` CFBF in-order list, scrollbar auto-scroll, `13px` row hitboxes),
//!   In-Game `EscMenu`, `ExitConfirm`, and transient HUD flags (`ui_f1..ui_f4`, `ui_map`,
//!   `ui_radio`, `ui_paused`, `ui_wrecked`).
//! - [`ScenarioRunner`]: all 70 [`ScnOp`] opcodes, all 27 [`ScnCond`] conditions,
//!   `ScnEntityTracker` (`tracked=0` cleanup invariant), finite/altitude/jump watchdog,
//!   4 `sweep_*` state machines, virtual clock (`1000.0 + 16.6666666667 ms`),
//!   `OPENKOR_SCENARIO_REPEAT`, and [`ScenarioSnapshot`] capture.
//! - [`HeadlessSession`]: retail `Oracle_BeginFrame -> PreExecute -> v_Execute -> ProcessInput
//!   -> Oracle_EndFrame -> OPENKOR_SAVE_ROUNDTRIP` frame pipeline honoring `tools/run_oracle.py`.

use openkor_ai::ids::PlayerId;
use openkor_math::Mat3x4;
use openkor_oracle::rec::RecEvent;
use openkor_oracle::scenario::{ScnCommand, ScnCond, ScnOp, ScnScript};
use openkor_oracle::scenario_snapshot::ScenarioSnapshot;
use openkor_scene::NodeId;

use crate::ids::TruckCarId;
use crate::native_host::NativeWorldHost;

const DEG_TO_RAD: f32 = std::f32::consts::PI / 180.0;
const VIRTUAL_FRAME_STEP_MS: f64 = 16.666_666_666_7;

mod menu_shell;
mod session;
#[cfg(test)]
mod tests;
mod world_ops;

pub use menu_shell::{HeadlessMenuShell, HudPanelFlags, MenuAction, MenuScreen};
pub use session::{HeadlessSession, HeadlessSessionConfig};

use menu_shell::WM_KEYDOWN;

#[derive(Debug, Clone)]
pub struct DmVehicleEntry {
    pub category: i32,
    pub grp: i32,
    pub is_tanker: bool,
    pub tech_name: String,
    pub display_name: String,
    pub skin_subs: Vec<i32>,
    pub skin_ai_idx: Vec<i32>,
}

#[derive(Debug, Clone, Default)]
pub struct DmCatalog {
    pub vehicles: Vec<DmVehicleEntry>,
    pub trailers: Vec<DmVehicleEntry>,
}

impl DmCatalog {
    #[must_use]
    pub fn build(host: &NativeWorldHost) -> Self {
        let mut out = Self::default();
        let types = &host.world.core.catalog.types;
        let groups = types.type_groups;
        let count = types.active_count();

        let classify = |grp: i32| -> i32 {
            if grp >= groups[3] && grp < groups[4] {
                2 // tractor
            } else if grp >= groups[4] && grp < groups[5] {
                3 // semitrailer
            } else if grp >= groups[2] && grp < groups[3] {
                1 // lorry/truck
            } else {
                0 // car/jeep/police
            }
        };

        for grp in 0..count {
            let Some(rec) = types.get(grp) else {
                continue;
            };
            let cat = classify(grp as i32);
            let mut skin_subs = Vec::new();
            let mut skin_ai_idx = Vec::new();
            for ai_idx in 0..host.world.ai.vehicle_descr_count() {
                if let Some(vd) = host.world.ai.vehicle_descr_info(ai_idx)
                    && vd.tech_type_idx == grp as i32
                {
                    skin_subs.push(vd.owner_kind.max(0));
                    skin_ai_idx.push(ai_idx as i32);
                }
            }
            if skin_subs.is_empty() {
                skin_subs.push(0);
                skin_ai_idx.push(-1);
            }
            let entry = DmVehicleEntry {
                category: cat,
                grp: grp as i32,
                is_tanker: rec.fuel_flag == 3,
                tech_name: rec.type_name.clone(),
                display_name: rec.tech_name.clone(),
                skin_subs,
                skin_ai_idx,
            };
            if cat == 3 {
                out.trailers.push(entry);
            } else {
                out.vehicles.push(entry);
            }
        }
        out
    }

    fn find_vehicle(&self, spec: &str) -> Option<usize> {
        let s = spec.trim();
        if s.is_empty() {
            return (!self.vehicles.is_empty()).then_some(0);
        }
        let low = s.to_ascii_lowercase();
        let cat_filter = match low.as_str() {
            "car" | "jeep" | "sedan" => Some(0),
            "lorry" | "truck" => Some(1),
            "tractor" => Some(2),
            _ => None,
        };
        if let Some(cat) = cat_filter {
            return self.vehicles.iter().position(|v| v.category == cat);
        }
        if let Ok(idx) = s.parse::<usize>()
            && idx < self.vehicles.len()
        {
            return Some(idx);
        }
        self.vehicles
            .iter()
            .position(|v| {
                v.tech_name.eq_ignore_ascii_case(s) || v.display_name.eq_ignore_ascii_case(s)
            })
            .or_else(|| {
                self.vehicles.iter().position(|v| {
                    v.tech_name.to_ascii_lowercase().contains(&low)
                        || v.display_name.to_ascii_lowercase().contains(&low)
                })
            })
    }

    fn find_trailer(&self, spec: &str) -> Option<usize> {
        let s = spec.trim();
        if self.trailers.is_empty() {
            return None;
        }
        if s.is_empty() || s.eq_ignore_ascii_case("any") || s.eq_ignore_ascii_case("first") {
            return Some(0);
        }
        if s.eq_ignore_ascii_case("tanker")
            || s.eq_ignore_ascii_case("cistern")
            || s.eq_ignore_ascii_case("fuel")
        {
            return self.trailers.iter().position(|v| v.is_tanker).or(Some(0));
        }
        if s.eq_ignore_ascii_case("cargo") || s.eq_ignore_ascii_case("dry") {
            return self.trailers.iter().position(|v| !v.is_tanker).or(Some(0));
        }
        if let Ok(idx) = s.parse::<usize>()
            && idx < self.trailers.len()
        {
            return Some(idx);
        }
        let low = s.to_ascii_lowercase();
        self.trailers
            .iter()
            .position(|v| {
                v.tech_name.eq_ignore_ascii_case(s) || v.display_name.eq_ignore_ascii_case(s)
            })
            .or_else(|| {
                self.trailers.iter().position(|v| {
                    v.tech_name.to_ascii_lowercase().contains(&low)
                        || v.display_name.to_ascii_lowercase().contains(&low)
                })
            })
    }
}

// ---------------------------------------------------------------------------
// Scenario Entity Tracker, Watchdog, Sweep & Runner (`src/engine/scenario.cpp`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TrackedAiTrucker {
    player: PlayerId,
    tractor_rid: i32,
    trailer_rid: i32,
}

#[derive(Debug, Clone, Default)]
struct ScnEntityTracker {
    copter_rids: Vec<i32>,
    trailer_rids: Vec<i32>,
    hazard_rids: Vec<i32>,
    spike_trigger_nodes: Vec<NodeId>,
    ai_truckers: Vec<TrackedAiTrucker>,
    mine_exploded: bool,
    saved_cheats_valid: bool,
    saved_god: bool,
    saved_inf_fuel: bool,
    saved_ignore_police: bool,
    saved_reveal_map: bool,
}

impl ScnEntityTracker {
    fn total_tracked_count(&self) -> usize {
        self.copter_rids.len()
            + self.trailer_rids.len()
            + self.hazard_rids.len()
            + self.ai_truckers.len()
    }

    fn reset_ids_only(&mut self) {
        self.copter_rids.clear();
        self.trailer_rids.clear();
        self.hazard_rids.clear();
        self.spike_trigger_nodes.clear();
        self.ai_truckers.clear();
        self.mine_exploded = false;
    }

    fn track_unique(vec: &mut Vec<i32>, rid: i32) {
        if rid > 0 && !vec.contains(&rid) {
            vec.push(rid);
        }
    }
}

#[derive(Debug, Clone)]
struct HeldKey {
    vk: u8,
    /// `None` = held indefinitely (`key_down`), `Some(f)` = release at `total_frames >= f`.
    release_at_frame: Option<u64>,
}

#[derive(Debug, Clone, Default)]
enum SweepState {
    #[default]
    None,
    Vehicles {
        indices: Vec<usize>,
        cursor: usize,
        cam_phase: i32,
        frames_per_step: i32,
        wait: i32,
        saved_cam: i32,
    },
    Bases {
        town_ids: Vec<usize>,
        cursor: usize,
        approach_m: f32,
        frames_per_step: i32,
        wait: i32,
    },
    Warehouses {
        targets: Vec<(usize, i32)>,
        cursor: usize,
        approach_m: f32,
        frames_per_step: i32,
        wait: i32,
    },
    WeatherTime {
        step: usize,
        frames_per_step: i32,
        wait: i32,
    },
}

impl SweepState {
    fn wait_mut(&mut self) -> Option<&mut i32> {
        match self {
            Self::None => None,
            Self::Vehicles { wait, .. }
            | Self::Bases { wait, .. }
            | Self::Warehouses { wait, .. }
            | Self::WeatherTime { wait, .. } => Some(wait),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CheatFlags {
    pub god_mode: bool,
    pub inf_fuel: bool,
    pub ignore_police: bool,
    pub reveal_map: bool,
}

#[derive(Debug)]
pub struct ScenarioRunner {
    pub script: ScnScript,
    pub automated: bool,
    pub fixed_dt: bool,
    pub repeat_remaining: i32,
    pub exit_code: i32,
    pub should_quit: bool,
    pub finished: bool,

    pub ip: usize,
    total_frames: u64,
    run_frames: u64,
    virtual_ms: f64,
    waiting_world: bool,
    waiting_cond: bool,
    wait_remain: i32,
    allow_jump_frames: i32,
    prev_player_pos: Option<[f32; 3]>,

    pub(crate) catalog: Option<DmCatalog>,
    tracker: ScnEntityTracker,
    sweep: SweepState,
    held_keys: Vec<HeldKey>,
    target_trailer: Option<TruckCarId>,
    marked_money: f64,
    marked_wear: f32,
    pub cheats: CheatFlags,
    pub snapshots: Vec<ScenarioSnapshot>,
    pub stderr_lines: Vec<String>,
}

impl ScenarioRunner {
    #[must_use]
    pub fn new(script: ScnScript, automated: bool, fixed_dt: bool, repeat: i32) -> Self {
        let mut r = Self {
            automated,
            fixed_dt,
            repeat_remaining: repeat.max(1),
            exit_code: 0,
            should_quit: false,
            finished: false,
            ip: 0,
            total_frames: 0,
            run_frames: 0,
            virtual_ms: 1000.0,
            waiting_world: false,
            waiting_cond: false,
            wait_remain: 0,
            allow_jump_frames: 12,
            prev_player_pos: None,
            catalog: None,
            tracker: ScnEntityTracker::default(),
            sweep: SweepState::None,
            held_keys: Vec::new(),
            target_trailer: None,
            marked_money: 0.0,
            marked_wear: 0.0,
            cheats: CheatFlags::default(),
            snapshots: Vec::new(),
            stderr_lines: Vec::new(),
            script,
        };
        r.stderr_lines.push(format!(
            "[OPENKOR-SCENARIO] START ({}, {} steps, automated={})",
            r.script.name,
            r.script.steps.len(),
            i32::from(r.automated)
        ));
        r
    }

    #[must_use]
    pub fn virtual_time_ms(&self) -> f64 {
        self.virtual_ms
    }

    fn ensure_catalog(&mut self, host: &NativeWorldHost) {
        if self.catalog.is_none() && host.env.world_loaded {
            self.catalog = Some(DmCatalog::build(host));
        }
    }

    pub(crate) fn player_id(host: &NativeWorldHost) -> Option<PlayerId> {
        host.world
            .ai
            .players
            .values()
            .find(|p| p.kind == 1)
            .map(|p| p.id)
    }

    pub(crate) fn player_car(host: &NativeWorldHost) -> Option<TruckCarId> {
        host.world
            .core
            .player_view
            .validated_player_car(&host.world.core.vehicles)
    }

    fn player_car_mat(host: &NativeWorldHost) -> Option<Mat3x4> {
        let car = Self::player_car(host)?;
        let body = host.world.core.vehicles.get(car)?.body;
        Some(host.world.core.fleet.get(body)?.active_matrix())
    }

    fn player_car_vel(host: &NativeWorldHost) -> [f32; 3] {
        Self::player_car(host)
            .and_then(|c| host.world.core.vehicles.get(c))
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map_or([0.0; 3], |b| b.item.vel)
    }

    fn player_speed_kmh(host: &NativeWorldHost) -> f32 {
        let v = Self::player_car_vel(host);
        let mps = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        mps * 3.6
    }

    fn player_wear(host: &NativeWorldHost) -> f32 {
        let Some(car) = Self::player_car(host) else {
            return 0.0;
        };
        host.world.core.vehicles.car_health_555500(
            car,
            &host.world.core.fleet,
            &host.world.core.cabs,
        ) as f32
    }

    pub(crate) fn player_money(host: &NativeWorldHost) -> f64 {
        Self::player_id(host)
            .and_then(|pid| host.world.ai.players.get(&pid))
            .map_or(0.0, |p| p.money)
    }

    fn attached_trailer(host: &NativeWorldHost) -> Option<TruckCarId> {
        let car = Self::player_car(host)?;
        let tr = host.world.core.vehicles.get(car)?.hitch_partner?;
        host.world.core.vehicles.contains(tr).then_some(tr)
    }

    fn apply_cheats_tick(&mut self, host: &mut NativeWorldHost) {
        if !host.env.world_loaded {
            return;
        }
        if Self::player_car(host).is_none() {
            return;
        }
        if self.cheats.god_mode {
            self.full_repair(host);
        }
        if self.cheats.inf_fuel {
            self.full_refuel(host);
        }
    }

    fn poll_mine_explosions(&mut self, host: &NativeWorldHost) {
        if host.env.mine_explosion_count > 0 {
            self.tracker.mine_exploded = true;
        }
        if let Some(car) = Self::player_car(host)
            && let Some(cab_id) = host.world.core.vehicles.get(car).and_then(|v| v.cab)
            && let Some(cab) = host.world.core.cabs.get(cab_id)
            && cab.snap.gravel_hit_15448 != 0
        {
            self.tracker.mine_exploded = true;
        }
        for &rid in &self.tracker.hazard_rids {
            if let Some(item) = host.env.world_items.get(&rid)
                && item.kind == 1
                && item.state >= 2
            {
                self.tracker.mine_exploded = true;
            }
        }
    }

    fn check_watchdog(&mut self, host: &NativeWorldHost) -> Option<String> {
        let car = Self::player_car(host)?;
        let v = host.world.core.vehicles.get(car)?;
        let b = host.world.core.fleet.get(v.body)?;
        let m = b.active_matrix();
        for f in
            m.m.iter()
                .chain(b.item.vel.iter())
                .chain(b.item.world_spin.iter())
        {
            if !f.is_finite() {
                return Some("non-finite player vehicle kinematics".to_owned());
            }
        }
        let pos = [m.m[9], m.m[10], m.m[11]];
        if !(pos[2] >= -100.0 && pos[2] <= 5000.0) {
            return Some(format!("player altitude out of bounds z={:.2}", pos[2]));
        }
        let snap = host.world.oracle_player_car_snapshot();
        if !snap.fuel.is_finite() || !snap.wear.is_finite() {
            return Some("non-finite player fuel/wear".to_owned());
        }
        if self.allow_jump_frames > 0 {
            self.allow_jump_frames -= 1;
        } else if let Some(prev) = self.prev_player_pos {
            let dx = pos[0] - prev[0];
            let dy = pos[1] - prev[1];
            let dz = pos[2] - prev[2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d > 250.0 {
                return Some(format!("player teleport spike {d:.1}m in 1 frame"));
            }
        }
        self.prev_player_pos = Some(pos);

        if let Some(tr) = Self::attached_trailer(host)
            && let Some(tv) = host.world.core.vehicles.get(tr)
            && let Some(tb) = host.world.core.fleet.get(tv.body)
        {
            let tm = tb.active_matrix();
            for f in
                tm.m.iter()
                    .chain(tb.item.vel.iter())
                    .chain(tb.item.world_spin.iter())
            {
                if !f.is_finite() {
                    return Some("non-finite attached trailer kinematics".to_owned());
                }
            }
            if !(tm.m[11] >= -100.0 && tm.m[11] <= 5000.0) {
                return Some(format!("trailer altitude out of bounds z={:.2}", tm.m[11]));
            }
        }
        for f in &host.env.scene.camera_matrix.m {
            if !f.is_finite() {
                return Some("non-finite camera matrix".to_owned());
            }
        }
        None
    }

    fn release_due_keys(&mut self, force_all: bool, host: &mut NativeWorldHost) {
        let now = self.total_frames;
        let mut keep = Vec::with_capacity(self.held_keys.len());
        for hk in self.held_keys.drain(..) {
            let due = force_all || hk.release_at_frame.is_some_and(|f| now >= f);
            if due {
                host.env.input.set_key(hk.vk as usize, false);
            } else {
                keep.push(hk);
            }
        }
        self.held_keys = keep;
    }

    fn resolve_key_spec(key_spec: i32, host: &NativeWorldHost) -> Option<u8> {
        if key_spec < 0 {
            let act_idx = (-key_spec - 1) as usize;
            host.env.input.resolve_vk_for_action(act_idx)
        } else if (1..256).contains(&key_spec) {
            Some(key_spec as u8)
        } else {
            None
        }
    }

    fn press_key(
        &mut self,
        key_spec: i32,
        hold_frames: i32,
        host: &mut NativeWorldHost,
        menu: &mut HeadlessMenuShell,
    ) {
        let Some(vk) = Self::resolve_key_spec(key_spec, host) else {
            return;
        };
        let ev = RecEvent {
            msg: WM_KEYDOWN,
            x: 0,
            y: 0,
            key: i16::from(vk),
        };
        let _ = menu.process_event(ev, host);
        host.env.input.set_key(vk as usize, true);
        let release_at = if hold_frames < 0 {
            None
        } else {
            Some(self.total_frames + u64::try_from(hold_frames.max(1)).unwrap_or(1))
        };
        self.held_keys.retain(|h| h.vk != vk);
        self.held_keys.push(HeldKey {
            vk,
            release_at_frame: release_at,
        });
    }

    fn release_key(&mut self, key_spec: i32, host: &mut NativeWorldHost) {
        let Some(vk) = Self::resolve_key_spec(key_spec, host) else {
            return;
        };
        self.held_keys.retain(|h| h.vk != vk);
        host.env.input.set_key(vk as usize, false);
    }

    fn fail_scenario(
        &mut self,
        line: i32,
        reason: &str,
        host: &mut NativeWorldHost,
        menu: &mut HeadlessMenuShell,
    ) {
        self.release_due_keys(true, host);
        let kmh = Self::player_speed_kmh(host);
        let wear = Self::player_wear(host);
        let money = Self::player_money(host);
        let wanted = Self::player_car(host)
            .and_then(|c| host.world.core.vehicles.get(c))
            .map_or(0, |v| v.sync.warn_cnt_20944);
        let drivers = Self::player_id(host).map_or(0, |pid| host.world.ai.player_hired_count(pid));
        let wrecked = i32::from(menu.hud.wrecked);
        self.stderr_lines.push(format!(
            "[OPENKOR-SCENARIO] FAIL ({}, line {}, frame {}): {} [kmh={:.1} wear={:.3} money={:.0} wanted={} drivers={} wrecked={}]",
            self.script.name, line, self.run_frames, reason, kmh, wear, money, wanted, drivers, wrecked
        ));
        self.run_cleanup(true, host, menu);
        self.exit_code = 1;
        self.should_quit = true;
        self.finished = true;
    }

    fn finish_pass(&mut self, host: &mut NativeWorldHost, menu: &mut HeadlessMenuShell) {
        self.release_due_keys(true, host);
        self.run_cleanup(true, host, menu);
        let tracked = self.tracker.total_tracked_count();
        self.stderr_lines.push(format!(
            "[OPENKOR-SCENARIO] PASS ({}, {} steps, {} frames, tracked={})",
            self.script.name,
            self.script.steps.len(),
            self.run_frames,
            tracked
        ));
        if self.repeat_remaining > 1 {
            self.repeat_remaining -= 1;
            self.snapshots.clear();
            self.ip = 0;
            self.run_frames = 0;
            self.waiting_world = false;
            self.waiting_cond = false;
            self.wait_remain = 0;
            self.sweep = SweepState::None;
            self.allow_jump_frames = 12;
            self.prev_player_pos = None;
            self.target_trailer = None;
        } else {
            self.exit_code = 0;
            self.should_quit = true;
            self.finished = true;
        }
    }

    /// Steps one frame of the `.scn` runner during `PreExecute`.
    pub fn tick(&mut self, host: &mut NativeWorldHost, menu: &mut HeadlessMenuShell) {
        if self.finished {
            return;
        }
        self.total_frames += 1;
        self.run_frames += 1;
        if self.fixed_dt {
            self.virtual_ms += VIRTUAL_FRAME_STEP_MS;
        }
        self.release_due_keys(false, host);
        self.apply_cheats_tick(host);

        if host.env.world_loaded && !self.waiting_world {
            self.ensure_catalog(host);
            if !self.tracker.saved_cheats_valid {
                self.tracker.saved_god = self.cheats.god_mode;
                self.tracker.saved_inf_fuel = self.cheats.inf_fuel;
                self.tracker.saved_ignore_police = self.cheats.ignore_police;
                self.tracker.saved_reveal_map = self.cheats.reveal_map;
                self.tracker.saved_cheats_valid = true;
            }
            // Update `ui_wrecked` strictly from `g_bPlayTrirrMovie` (`IsWreckScreenActive`,
            // `src/engine/scenario.cpp:308-317`). Do NOT trigger on `ws.dead_flag` (`tipped_13124`),
            // which does not open `trirr.bne` or freeze `CMainView` in retail.
            if host.env.play_trirr_movie {
                menu.hud.wrecked = true;
            }
            self.poll_mine_explosions(host);
            if let Some(err) = self.check_watchdog(host) {
                let line = self
                    .script
                    .steps
                    .get(self.ip.saturating_sub(1))
                    .map_or(0, |c| c.line);
                self.fail_scenario(line, &err, host, menu);
                return;
            }
        }

        if self.waiting_world {
            if host.env.world_loaded && Self::player_car(host).is_some() {
                self.waiting_world = false;
                self.wait_remain = 0;
                self.allow_jump_frames = 6;
                self.prev_player_pos = None;
                self.ensure_catalog(host);
            } else {
                self.wait_remain -= 1;
                if self.wait_remain <= 0 {
                    let line = self
                        .script
                        .steps
                        .get(self.ip.saturating_sub(1))
                        .map_or(0, |c| c.line);
                    self.fail_scenario(line, "wait_world timeout", host, menu);
                }
                return;
            }
        }

        if self.waiting_cond {
            let cmd = self.script.steps[self.ip.saturating_sub(1)].clone();
            let met = self.eval_cond(&cmd, host, menu);
            if met {
                self.waiting_cond = false;
                self.wait_remain = 0;
            } else {
                self.wait_remain -= 1;
                if self.wait_remain <= 0 {
                    self.fail_scenario(cmd.line, "wait_until timeout", host, menu);
                }
                return;
            }
        }

        if self.wait_remain > 0 {
            self.wait_remain -= 1;
            return;
        }

        if !matches!(self.sweep, SweepState::None) {
            self.tick_sweep(host, menu);
            return;
        }

        let mut budget = 32;
        while budget > 0 && self.ip < self.script.steps.len() && !self.finished {
            let cmd = self.script.steps[self.ip].clone();
            self.ip += 1;
            let cont = self.exec_command(&cmd, host, menu);
            if !cont {
                break;
            }
            budget -= 1;
        }

        if !self.finished
            && self.ip >= self.script.steps.len()
            && !self.waiting_world
            && !self.waiting_cond
            && self.wait_remain <= 0
            && matches!(self.sweep, SweepState::None)
        {
            self.finish_pass(host, menu);
        }
    }

    // -----------------------------------------------------------------------
    // Condition Evaluator (`ScnCond 1..=27`)
    // -----------------------------------------------------------------------

    fn eval_cond(
        &self,
        cmd: &ScnCommand,
        host: &NativeWorldHost,
        menu: &HeadlessMenuShell,
    ) -> bool {
        let raw = match cmd.cond {
            ScnCond::None => true,
            ScnCond::WorldActive => host.env.world_loaded && Self::player_car(host).is_some(),
            ScnCond::HasTrailer => Self::attached_trailer(host).is_some(),
            ScnCond::TargetExploded => self.target_trailer.is_some_and(|tr| {
                host.world
                    .core
                    .vehicles
                    .get(tr)
                    .is_none_or(|v| v.effect_21568.active_0 != 0 || v.sync.warn_cnt_20944 < 0)
            }),
            ScnCond::PlayerDamaged => Self::player_wear(host) > self.marked_wear + 0.0005,
            ScnCond::PlayerInWater => Self::player_car(host).is_some_and(|c| {
                let ws = host.world.vehicle_water_snapshot(c);
                ws.wheel_water_surf != 0 || ws.in_water_flag != 0
            }),
            ScnCond::SpeedGt => f64::from(Self::player_speed_kmh(host)) > cmd.d0,
            ScnCond::SpeedLt => f64::from(Self::player_speed_kmh(host)) < cmd.d0,
            ScnCond::Wanted => Self::player_car(host)
                .and_then(|c| host.world.core.vehicles.get(c))
                .is_some_and(|v| v.sync.warn_cnt_20944 > 0),
            ScnCond::CopterPresent => !host.world.core.copters.is_empty(),
            ScnCond::CopterChasing => {
                let pcar = Self::player_car(host);
                host.world.core.vehicles.iter_active().any(|cid| {
                    host.world
                        .core
                        .vehicles
                        .get(cid)
                        .and_then(|v| v.copter)
                        .and_then(|cp_id| host.world.core.copters.get(cp_id))
                        .is_some_and(|cp| {
                            (pcar.is_some() && cp.target == pcar)
                                || matches!(cp.mode, 5 | 6 | 7 | 10)
                        })
                })
            }
            ScnCond::PoliceNear | ScnCond::MafiaNear => {
                let want_kind = if cmd.cond == ScnCond::PoliceNear {
                    5
                } else {
                    6
                };
                Self::player_car_mat(host).is_some_and(|pm| {
                    host.world.ai.players.values().any(|p| {
                        if p.kind != want_kind {
                            return false;
                        }
                        let pos = p.live_pos();
                        let dx = pos.x - f64::from(pm.m[9]);
                        let dy = pos.y - f64::from(pm.m[10]);
                        dx * dx + dy * dy <= 250.0 * 250.0
                    })
                })
            }
            ScnCond::HasCargo => Self::player_id(host).is_some_and(|pid| {
                host.world.ai.player_first_cargo_dest_town(pid).is_some()
                    || host.world.ai.player_has_body_cargo(pid)
            }),
            ScnCond::MoneyGt => Self::player_money(host) > cmd.d0,
            ScnCond::MoneyIncreased => Self::player_money(host) > self.marked_money + 0.5,
            ScnCond::DriversGt => {
                let cnt =
                    Self::player_id(host).map_or(0, |pid| host.world.ai.player_hired_count(pid));
                (cnt as f64) > cmd.d0
            }
            ScnCond::UiF1 => menu.hud.f1,
            ScnCond::UiF2 => menu.hud.f2,
            ScnCond::UiF3 => menu.hud.f3,
            ScnCond::UiF4 => menu.hud.f4,
            ScnCond::UiRadio => menu.hud.radio,
            ScnCond::UiMap => menu.hud.map,
            ScnCond::UiPaused => menu.hud.paused,
            ScnCond::UiWrecked => menu.hud.wrecked,
            ScnCond::TirePunctured => Self::player_car(host).is_some_and(|c| {
                host.world
                    .core
                    .vehicles
                    .cab_puncture_mask(c, &host.world.core.cabs)
                    != 0
            }),
            ScnCond::MineExploded => self.tracker.mine_exploded,
            ScnCond::NearXyz => Self::player_car_mat(host).is_some_and(|pm| {
                let dx = pm.m[9] - cmd.f0;
                let dy = pm.m[10] - cmd.f1;
                let r = cmd.f2.max(1.0);
                dx * dx + dy * dy <= r * r
            }),
        };
        if cmd.b0 { !raw } else { raw }
    }

    // -----------------------------------------------------------------------
    // Command Executor (`ScnOp 1..=70`)
    // -----------------------------------------------------------------------

    fn exec_command(
        &mut self,
        cmd: &ScnCommand,
        host: &mut NativeWorldHost,
        menu: &mut HeadlessMenuShell,
    ) -> bool {
        match cmd.op {
            ScnOp::None => true,
            ScnOp::StartNewGame => {
                if !host.env.world_loaded {
                    if let Err(e) = host.start_new_game(&menu.driver_name) {
                        self.fail_scenario(cmd.line, &format!("start_new_game: {e}"), host, menu);
                        return false;
                    }
                    menu.screen = MenuScreen::InGame;
                    menu.hud.reset_transient();
                    menu.hud.wrecked = false;
                } else {
                    if menu.hud.wrecked {
                        self.recover_wrecked(false, true, host, menu);
                    }
                    menu.hud.reset_transient();
                }
                self.allow_jump_frames = 12;
                self.prev_player_pos = None;
                false
            }
            ScnOp::WaitWorld => {
                if host.env.world_loaded && Self::player_car(host).is_some() {
                    return true;
                }
                self.waiting_world = true;
                self.wait_remain = if cmd.i0 > 0 { cmd.i0 } else { 1800 };
                false
            }
            ScnOp::WaitFrames => {
                let n = if self.automated { cmd.i0 } else { cmd.i1 };
                self.wait_remain = n.max(0);
                self.wait_remain == 0
            }
            ScnOp::WaitUntil => {
                self.waiting_cond = true;
                self.wait_remain = if cmd.i0 > 0 { cmd.i0 } else { 300 };
                false
            }
            ScnOp::Assert => {
                if !self.eval_cond(cmd, host, menu) {
                    self.fail_scenario(
                        cmd.line,
                        &format!("assert failed: {:?}", cmd.cond),
                        host,
                        menu,
                    );
                    return false;
                }
                true
            }
            ScnOp::AssertNot => {
                if self.eval_cond(cmd, host, menu) {
                    self.fail_scenario(
                        cmd.line,
                        &format!("assert_not failed: {:?}", cmd.cond),
                        host,
                        menu,
                    );
                    return false;
                }
                true
            }
            ScnOp::Log => {
                self.stderr_lines
                    .push(format!("[OPENKOR-SCENARIO] [L{}] {}", cmd.line, cmd.text));
                true
            }
            ScnOp::Section => {
                self.stderr_lines
                    .push(format!("[OPENKOR-SCENARIO] === {} ===", cmd.text));
                true
            }
            ScnOp::Quit => {
                self.finish_pass(host, menu);
                false
            }
            ScnOp::SetVehicle => {
                self.ensure_catalog(host);
                let idx = self
                    .catalog
                    .as_ref()
                    .and_then(|c| c.find_vehicle(&cmd.text));
                let Some(veh_idx) = idx else {
                    self.fail_scenario(
                        cmd.line,
                        &format!("set_vehicle not found: {}", cmd.text),
                        host,
                        menu,
                    );
                    return false;
                };
                self.allow_jump_frames = 6;
                if !self.spawn_player_vehicle(veh_idx, cmd.i0, host) {
                    self.fail_scenario(cmd.line, "set_vehicle spawn failed", host, menu);
                    return false;
                }
                false
            }
            ScnOp::AttachTrailer => {
                self.ensure_catalog(host);
                let idx = self
                    .catalog
                    .as_ref()
                    .and_then(|c| c.find_trailer(&cmd.text));
                let Some(tr_idx) = idx else {
                    self.fail_scenario(cmd.line, "attach_trailer not found", host, menu);
                    return false;
                };
                if !self.attach_semi_trailer(tr_idx, cmd.i0, host) {
                    self.fail_scenario(cmd.line, "attach_trailer failed", host, menu);
                    return false;
                }
                false
            }
            ScnOp::DetachTrailer => {
                let rid = self.detach_semi_trailer(host);
                if rid > 0 {
                    ScnEntityTracker::track_unique(&mut self.tracker.trailer_rids, rid);
                }
                false
            }
            ScnOp::SpawnTrailerAhead => {
                self.ensure_catalog(host);
                let idx = self
                    .catalog
                    .as_ref()
                    .and_then(|c| c.find_trailer(&cmd.text));
                let Some(tr_idx) = idx else {
                    self.fail_scenario(cmd.line, "spawn_trailer_ahead not found", host, menu);
                    return false;
                };
                let Some((tr_car, tr_rid)) =
                    self.spawn_loose_trailer_ahead(tr_idx, cmd.i0, cmd.f0, cmd.f1, cmd.f2, host)
                else {
                    self.fail_scenario(cmd.line, "spawn_trailer_ahead failed", host, menu);
                    return false;
                };
                self.target_trailer = Some(tr_car);
                ScnEntityTracker::track_unique(&mut self.tracker.trailer_rids, tr_rid);
                false
            }
            ScnOp::SetSpeedKmh => {
                if let Some(car) = Self::player_car(host) {
                    self.set_forward_speed_kmh(car, cmd.f0, false, host);
                }
                false
            }
            ScnOp::BoostKmh => {
                if let Some(car) = Self::player_car(host) {
                    self.set_forward_speed_kmh(car, cmd.f0, true, host);
                }
                false
            }
            ScnOp::StopCar => {
                if let Some(car) = Self::player_car(host) {
                    Self::zero_car_velocity(car, host);
                    if let Some(tr) = Self::attached_trailer(host) {
                        Self::zero_car_velocity(tr, host);
                    }
                }
                true
            }
            ScnOp::PlaceOnRoad => {
                self.allow_jump_frames = 6;
                self.place_player_on_road(host);
                false
            }
            ScnOp::RepairAll => {
                self.full_repair(host);
                true
            }
            ScnOp::RefuelFull => {
                self.full_refuel(host);
                true
            }
            ScnOp::InstallUpgrades => {
                self.install_all_upgrades(host);
                true
            }
            ScnOp::SetGodMode => {
                self.cheats.god_mode = cmd.b0;
                true
            }
            ScnOp::SetInfFuel => {
                self.cheats.inf_fuel = cmd.b0;
                true
            }
            ScnOp::SetIgnorePolice => {
                self.cheats.ignore_police = cmd.b0;
                host.world.core.copters.ignore_police = cmd.b0;
                if cmd.b0 {
                    self.clear_police_and_mafia(host);
                }
                true
            }
            ScnOp::SetRevealMap => {
                self.cheats.reveal_map = cmd.b0;
                true
            }
            ScnOp::TpXyz => {
                self.allow_jump_frames = 6;
                let room_opt = (!cmd.text.is_empty()).then_some(cmd.text.as_str());
                self.teleport_to_xyz(
                    cmd.f0,
                    cmd.f1,
                    cmd.f2,
                    cmd.f3 * DEG_TO_RAD,
                    cmd.b0,
                    room_opt,
                    None,
                    host,
                );
                false
            }
            ScnOp::TpTown => {
                let Some(tid) = self.find_town_by_spec(&cmd.text, host) else {
                    self.fail_scenario(cmd.line, "tp_town not found", host, menu);
                    return false;
                };
                self.allow_jump_frames = 6;
                if !self.teleport_to_town_approach(tid, -1, cmd.f0, host) {
                    let pt = host
                        .world
                        .with_ai(&mut host.env, |ai, ah| ai.town_coordinates(tid, ah));
                    self.teleport_to_xyz(pt[0], pt[1], pt[2], 0.0, true, None, None, host);
                }
                false
            }
            ScnOp::TpOrderDest => {
                let Some(dest_idx) = Self::player_id(host)
                    .and_then(|pid| host.world.ai.player_first_cargo_dest_town(pid))
                    .and_then(|t| usize::try_from(t).ok())
                else {
                    self.fail_scenario(
                        cmd.line,
                        "tp_order_dest: no active cargo order",
                        host,
                        menu,
                    );
                    return false;
                };
                self.allow_jump_frames = 6;
                if !self.teleport_to_town_approach(dest_idx, -1, cmd.f0, host) {
                    let pt = host
                        .world
                        .with_ai(&mut host.env, |ai, ah| ai.town_coordinates(dest_idx, ah));
                    self.teleport_to_xyz(pt[0], pt[1], pt[2], 0.0, true, None, None, host);
                }
                false
            }
            ScnOp::DumpWorldInfo => true,
            ScnOp::ClearTraffic => {
                self.clear_nearby_traffic(host);
                self.target_trailer = None;
                false
            }
            ScnOp::ClearPolice => {
                self.clear_police_and_mafia(host);
                true
            }
            ScnOp::TriggerWanted => {
                self.trigger_wanted(cmd.i0, host);
                true
            }
            ScnOp::SummonCopter => {
                if !self.summon_or_spawn_copter(cmd.f0, cmd.f1, host) {
                    self.fail_scenario(cmd.line, "summon_copter failed", host, menu);
                    return false;
                }
                false
            }
            ScnOp::CopterChase => {
                self.command_copter_chase(cmd.i0, host);
                true
            }
            ScnOp::SummonAi => {
                self.summon_ai_role(cmd.i0, cmd.i1.max(1), cmd.f0, host);
                false
            }
            ScnOp::CallMafia => {
                if let Some(pid) = Self::player_id(host) {
                    host.world
                        .with_ai(&mut host.env, |ai, ah| ai.call_mafia(pid, ah));
                }
                true
            }
            ScnOp::IgniteTarget => {
                if let Some(tr) = self.target_trailer {
                    let now = host.env.clock.main_view_time;
                    if let Some(v) = host.world.core.vehicles.get_mut(tr) {
                        v.effect_21568.start(12.0, now as f32);
                    }
                }
                false
            }
            ScnOp::Call911 => {
                if host.env.world_loaded {
                    self.allow_jump_frames = 6;
                    if menu.hud.wrecked {
                        self.recover_wrecked(true, true, host, menu);
                    } else {
                        if let Some(pid) = Self::player_id(host) {
                            let cur = Self::player_money(host);
                            host.world.with_ai(&mut host.env, |ai, ah| {
                                ai.player_set_money(pid, (cur - 1000.0).max(0.0), ah);
                            });
                        }
                        self.place_player_on_road(host);
                    }
                }
                false
            }
            ScnOp::RecoverWrecked => {
                self.allow_jump_frames = 6;
                self.recover_wrecked(false, cmd.b0, host, menu);
                false
            }
            ScnOp::RestartWrecked => {
                self.allow_jump_frames = 10;
                self.run_cleanup(false, host, menu);
                self.recover_wrecked(false, true, host, menu);
                false
            }
            ScnOp::SetMoney => {
                if let Some(pid) = Self::player_id(host) {
                    let val = cmd.d0;
                    host.world
                        .with_ai(&mut host.env, |ai, ah| ai.player_set_money(pid, val, ah));
                }
                true
            }
            ScnOp::AddMoney => {
                if let Some(pid) = Self::player_id(host) {
                    let val = Self::player_money(host) + cmd.d0;
                    host.world
                        .with_ai(&mut host.env, |ai, ah| ai.player_set_money(pid, val, ah));
                }
                true
            }
            ScnOp::MarkMoney => {
                self.marked_money = Self::player_money(host);
                true
            }
            ScnOp::MarkWear => {
                self.marked_wear = Self::player_wear(host);
                true
            }
            ScnOp::GrantLicenses => {
                if let Some(pid) = Self::player_id(host) {
                    let n = if cmd.i0 > 0 { cmd.i0 } else { 5 };
                    host.world.ai.add_arrivals(pid, 720.0, n);
                }
                true
            }
            ScnOp::TakeCargo => {
                if !self.take_compatible_cargo(cmd.i0, host) {
                    self.fail_scenario(
                        cmd.line,
                        "take_cargo: no compatible loading order found",
                        host,
                        menu,
                    );
                    return false;
                }
                false
            }
            ScnOp::DeliverCargo => {
                if !self.deliver_active_cargo(host) {
                    self.fail_scenario(cmd.line, "deliver_cargo failed", host, menu);
                    return false;
                }
                false
            }
            ScnOp::DropCargo => {
                if let Some(pid) = Self::player_id(host) {
                    host.world.with_ai(&mut host.env, |ai, ah| {
                        let _ = ai.drop_orders_forfeit(pid, ah);
                    });
                    host.env
                        .handle_apply_cargo(&mut host.world.core, &mut host.world.ai);
                }
                false
            }
            ScnOp::HireDriver => {
                if !self.hire_first_free_driver(host) {
                    self.fail_scenario(
                        cmd.line,
                        "hire_driver failed (need licenses, money, and free AI driver)",
                        host,
                        menu,
                    );
                    return false;
                }
                false
            }
            ScnOp::SaveGame => {
                if host.env.world_loaded {
                    let name = if cmd.text.is_empty() {
                        "scn_test"
                    } else {
                        cmd.text.as_str()
                    };
                    if let Err(e) = host.save_game(&menu.profile_path, name) {
                        self.fail_scenario(cmd.line, &format!("save_game failed: {e}"), host, menu);
                        return false;
                    }
                }
                false
            }
            ScnOp::KeyTap => {
                self.press_key(cmd.i0, cmd.i1.max(1), host, menu);
                false
            }
            ScnOp::KeyDown => {
                self.press_key(cmd.i0, -1, host, menu);
                false
            }
            ScnOp::KeyUp => {
                self.release_key(cmd.i0, host);
                false
            }
            ScnOp::RadioCmd => false,
            ScnOp::RadioMsg => {
                host.env.log.hud_messages.push(cmd.text.clone());
                true
            }
            ScnOp::SetTime => {
                host.world.core.weather.state.hour = f64::from(cmd.f0);
                true
            }
            ScnOp::SetWeather => {
                Self::set_weather_level(host, cmd.f0 * 0.01, cmd.i0);
                true
            }
            ScnOp::SetCamera => {
                host.world.core.player_view.camera_mode_1400 = i32::from(cmd.i0 != 0);
                true
            }
            ScnOp::TpToward => {
                self.allow_jump_frames = 6;
                let dx = cmd.f3 - cmd.f0;
                let dy = (cmd.d0 as f32) - cmd.f1;
                let yaw = if dx * dx + dy * dy > 1e-6 {
                    -dx.atan2(dy)
                } else {
                    0.0
                };
                let room_opt = (!cmd.text.is_empty()).then_some(cmd.text.as_str());
                self.teleport_to_xyz(cmd.f0, cmd.f1, cmd.f2, yaw, cmd.b0, room_opt, None, host);
                if cmd.b0 {
                    self.face_player_toward(cmd.f3, cmd.d0 as f32, host);
                }
                false
            }
            ScnOp::FaceXyz => {
                self.face_player_toward(cmd.f0, cmd.f1, host);
                true
            }
            ScnOp::TpWarehouse => {
                let Some(tid) = self.find_town_by_spec(&cmd.text, host) else {
                    self.fail_scenario(cmd.line, "tp_warehouse target not found", host, menu);
                    return false;
                };
                self.allow_jump_frames = 6;
                if !self.teleport_to_town_approach(tid, cmd.i0, cmd.f0, host) {
                    self.fail_scenario(cmd.line, "tp_warehouse approach pose failed", host, menu);
                    return false;
                }
                false
            }
            ScnOp::Cleanup => {
                self.run_cleanup(false, host, menu);
                false
            }
            ScnOp::SpawnMineAhead => {
                if !self.spawn_road_hazard_ahead(1, cmd.f0, cmd.f1, host) {
                    self.fail_scenario(cmd.line, "spawn_mine_ahead failed", host, menu);
                    return false;
                }
                false
            }
            ScnOp::SpawnSpikesAhead => {
                if !self.spawn_road_hazard_ahead(2, cmd.f0, cmd.f1, host) {
                    self.fail_scenario(cmd.line, "spawn_spikes_ahead failed", host, menu);
                    return false;
                }
                false
            }
            ScnOp::SpawnAiTrucker => {
                if !self.spawn_ai_trucker_ahead(&cmd.text, cmd.f0, cmd.f1, cmd.i0, host) {
                    self.fail_scenario(cmd.line, "spawn_ai_trucker failed", host, menu);
                    return false;
                }
                false
            }
            ScnOp::SweepVehicles => {
                self.ensure_catalog(host);
                let low = cmd.text.trim().to_ascii_lowercase();
                let indices: Vec<usize> = self
                    .catalog
                    .as_ref()
                    .map(|cat| {
                        cat.vehicles
                            .iter()
                            .enumerate()
                            .filter(|(_, v)| {
                                low.is_empty()
                                    || low == "all"
                                    || (low == "car" && v.category == 0)
                                    || (low == "lorry" && v.category == 1)
                                    || (low == "tractor" && v.category == 2)
                                    || v.tech_name.to_ascii_lowercase().contains(&low)
                                    || v.display_name.to_ascii_lowercase().contains(&low)
                            })
                            .map(|(i, _)| i)
                            .collect()
                    })
                    .unwrap_or_default();
                if !indices.is_empty() {
                    self.sweep = SweepState::Vehicles {
                        indices,
                        cursor: 0,
                        cam_phase: 0,
                        frames_per_step: cmd.i0.max(1),
                        wait: 0,
                        saved_cam: host.world.core.player_view.camera_mode_1400,
                    };
                }
                false
            }
            ScnOp::SweepBases => {
                let mut town_ids = Vec::new();
                for tid in 0..host.world.ai.town_count() {
                    if (host.world.ai.town_flags(tid) & 3) == 0 {
                        town_ids.push(tid);
                    }
                }
                if !town_ids.is_empty() {
                    self.sweep = SweepState::Bases {
                        town_ids,
                        cursor: 0,
                        approach_m: if cmd.f0 > 0.0 { cmd.f0 } else { 5.0 },
                        frames_per_step: cmd.i0.max(1),
                        wait: 0,
                    };
                }
                false
            }
            ScnOp::SweepWarehouses => {
                let mut targets = Vec::new();
                for tid in 0..host.world.ai.town_count() {
                    if (host.world.ai.town_flags(tid) & 3) != 0 {
                        targets.push((tid, -1));
                    } else {
                        for ei in 0..host.world.ai.town_entry_count(tid) {
                            if !host.world.ai.town_entry_is_delivery(tid, ei) {
                                targets.push((tid, ei as i32));
                                break;
                            }
                        }
                    }
                }
                if !targets.is_empty() {
                    self.sweep = SweepState::Warehouses {
                        targets,
                        cursor: 0,
                        approach_m: if cmd.f0 > 0.0 { cmd.f0 } else { 5.0 },
                        frames_per_step: cmd.i0.max(1),
                        wait: 0,
                    };
                }
                false
            }
            ScnOp::SweepWeatherTime => {
                self.sweep = SweepState::WeatherTime {
                    step: 0,
                    frames_per_step: cmd.i0.max(1),
                    wait: 0,
                };
                false
            }
            ScnOp::Snapshot => {
                self.emit_snapshot(&cmd.text, host);
                true
            }
            ScnOp::ReloadSave => {
                let name = if cmd.text.is_empty() {
                    "scn_test"
                } else {
                    cmd.text.as_str()
                };
                self.release_due_keys(true, host);
                self.tracker.reset_ids_only();
                self.sweep = SweepState::None;
                self.target_trailer = None;
                self.allow_jump_frames = 12;
                self.prev_player_pos = None;
                if let Err(e) = host.load_save(&menu.profile_path, name) {
                    self.fail_scenario(cmd.line, &format!("reload_save({name}): {e}"), host, menu);
                    return false;
                }
                menu.screen = MenuScreen::InGame;
                menu.hud.reset_transient();
                menu.hud.wrecked = false;
                self.waiting_world = true;
                self.wait_remain = 1800;
                false
            }
        }
    }

    pub(crate) fn set_weather_level(host: &mut NativeWorldHost, lvl_0_to_1: f32, zone: i32) {
        // Retail `SetWeatherWaveLevel` (`dev_menu.cpp:2052-2069`).
        let lvl = lvl_0_to_1.clamp(0.0, 1.0);
        let s = (f64::from(lvl) * 2.0 - 1.0).clamp(-1.0, 1.0);
        let a104 = s.asin() + std::f64::consts::FRAC_PI_2;
        host.world.core.weather.state.wave_scale = 0.5;
        host.world.core.weather.state.moon_angle = 0.0;
        host.world.core.weather.state.sun_angle = a104;
        if (0..8).contains(&zone) {
            host.world.core.weather.mix.set_zone_mix(zone, 0.0);
            host.world.core.weather.set_uniform_zone(zone);
        }
    }

    fn tick_sweep(&mut self, host: &mut NativeWorldHost, menu: &mut HeadlessMenuShell) {
        if let Some(wait) = self.sweep.wait_mut()
            && *wait > 0
        {
            *wait -= 1;
            return;
        }
        let state = std::mem::take(&mut self.sweep);
        match state {
            SweepState::None => {}
            SweepState::Vehicles {
                indices,
                mut cursor,
                mut cam_phase,
                frames_per_step,
                saved_cam,
                ..
            } => {
                if cursor >= indices.len() {
                    host.world.core.player_view.camera_mode_1400 = saved_cam;
                    return;
                }
                if cam_phase == 0 {
                    self.allow_jump_frames = 6;
                    let _ = self.spawn_player_vehicle(indices[cursor], 0, host);
                    host.world.core.player_view.camera_mode_1400 = 0;
                    cam_phase = 1;
                } else {
                    host.world.core.player_view.camera_mode_1400 = 1;
                    cam_phase = 0;
                    cursor += 1;
                }
                self.sweep = SweepState::Vehicles {
                    indices,
                    cursor,
                    cam_phase,
                    frames_per_step,
                    wait: frames_per_step,
                    saved_cam,
                };
            }
            SweepState::Bases {
                town_ids,
                mut cursor,
                approach_m,
                frames_per_step,
                ..
            } => {
                if cursor >= town_ids.len() {
                    return;
                }
                self.allow_jump_frames = 6;
                let _ = self.teleport_to_town_approach(town_ids[cursor], -1, approach_m, host);
                cursor += 1;
                self.sweep = SweepState::Bases {
                    town_ids,
                    cursor,
                    approach_m,
                    frames_per_step,
                    wait: frames_per_step,
                };
            }
            SweepState::Warehouses {
                targets,
                mut cursor,
                approach_m,
                frames_per_step,
                ..
            } => {
                if cursor >= targets.len() {
                    return;
                }
                let (tid, ei) = targets[cursor];
                self.allow_jump_frames = 6;
                let _ = self.teleport_to_town_approach(tid, ei, approach_m, host);
                cursor += 1;
                self.sweep = SweepState::Warehouses {
                    targets,
                    cursor,
                    approach_m,
                    frames_per_step,
                    wait: frames_per_step,
                };
            }
            SweepState::WeatherTime {
                mut step,
                frames_per_step,
                ..
            } => {
                const LEVELS: [f32; 4] = [0.0, 0.72, 0.85, 1.0];
                const HOURS: [f64; 4] = [6.0, 12.0, 19.5, 0.0];
                if step >= 128 {
                    Self::set_weather_level(host, 0.0, 0);
                    host.world.core.weather.state.stillness = 0.0;
                    host.world.core.weather.state.hour = 12.0;
                    return;
                }
                let zone = (step / 16) as i32;
                let lvl = LEVELS[(step / 4) % 4];
                let hr = HOURS[step % 4];
                Self::set_weather_level(host, lvl, zone);
                host.world.core.weather.state.stillness = lvl;
                host.world.core.weather.state.hour = hr;
                if lvl >= 0.80 {
                    self.press_key(-(38 + 1), 1, host, menu);
                }
                step += 1;
                self.sweep = SweepState::WeatherTime {
                    step,
                    frames_per_step,
                    wait: frames_per_step,
                };
            }
        }
    }

    // -----------------------------------------------------------------------
    // Runtime Helper Implementations over `NativeWorldHost`
    // -----------------------------------------------------------------------

    fn emit_snapshot(&mut self, raw_tag: &str, host: &NativeWorldHost) {
        let tag = if raw_tag.is_empty() {
            "unnamed"
        } else {
            raw_tag
        };
        let pcar_snap = host.world.oracle_player_car_snapshot();
        let pos = if pcar_snap.has_car {
            pcar_snap.pos
        } else {
            [0.0; 3]
        };
        let vel = if pcar_snap.has_car {
            pcar_snap.vel
        } else {
            [0.0; 3]
        };
        let speed_kmh = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt() * 3.6;
        let tr = Self::attached_trailer(host);
        let trailer_dist = tr
            .and_then(|t| host.world.core.vehicles.get(t))
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map_or(0.0, |b| {
                let tm = b.active_matrix();
                let dx = tm.m[9] - pos[0];
                let dy = tm.m[10] - pos[1];
                let dz = tm.m[11] - pos[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            });
        let pcar = Self::player_car(host);
        let puncture_mask = pcar.map_or(0, |c| {
            host.world
                .core
                .vehicles
                .cab_puncture_mask(c, &host.world.core.cabs)
        });
        let ws = pcar.map_or_else(Default::default, |c| host.world.vehicle_water_snapshot(c));
        let in_water = ws.in_water_flag != 0 || ws.wheel_water_surf != 0;
        let pid = Self::player_id(host);
        let has_cargo = pid.is_some_and(|p| {
            host.world.ai.player_first_cargo_dest_town(p).is_some()
                || host.world.ai.player_has_body_cargo(p)
        });
        let hired_drivers = pid.map_or(0, |p| host.world.ai.player_hired_count(p));
        let wanted = pcar
            .and_then(|c| host.world.core.vehicles.get(c))
            .is_some_and(|v| v.sync.warn_cnt_20944 > 0);
        let hour = host.world.core.weather.active_hour() as f32;
        let weather_level = (host.world.core.weather.state.wave_value(0.0) as f32) * 100.0;
        let weather_zone = host.world.core.weather.mix.zones[0] as i32;
        let veh_count = host.world.core.vehicles.iter_active().count() as i32;
        let tracked_count = self.tracker.total_tracked_count() as i32;

        // Retail `CabFleet` control ramp 1 is fuel (`cab.rs:1609`, `scenario.cpp:1055`).
        let fuel = pcar
            .and_then(|c| host.world.core.vehicles.get(c))
            .and_then(|v| v.cab)
            .and_then(|cid| host.world.core.cabs.get(cid))
            .map_or(pcar_snap.fuel, |c| c.wear.ramps[1].position());

        let snap = ScenarioSnapshot {
            tag: tag.to_owned(),
            pos,
            vel,
            speed_kmh,
            has_trailer: tr.is_some(),
            trailer_dist,
            fuel,
            wear: pcar_snap.wear,
            puncture_mask,
            in_water,
            water_depth: ws.water_depth,
            money: Self::player_money(host),
            has_cargo,
            hired_drivers,
            wanted,
            hour,
            weather_level,
            weather_zone,
            camera_mode: host.world.core.player_view.camera_mode_1400,
            veh_count,
            tracked_count,
        };
        self.stderr_lines.push(format!(
            "[OPENKOR-SCENARIO] SNAPSHOT {} pos=({:.1},{:.1},{:.1}) kmh={:.1} tr={} cargo={} water={} punc=0x{:x} tracked={}",
            snap.tag,
            snap.pos[0],
            snap.pos[1],
            snap.pos[2],
            snap.speed_kmh,
            i32::from(snap.has_trailer),
            i32::from(snap.has_cargo),
            i32::from(snap.in_water),
            snap.puncture_mask,
            snap.tracked_count
        ));
        self.snapshots.push(snap);
    }

    fn unload_resource_rid(rid: i32, host: &mut NativeWorldHost) {
        if rid <= 0 {
            return;
        }
        if host.env.resources.get(rid).is_some_and(|e| e.is_locked()) {
            host.env
                .unload_resource_entry(&mut host.world.core, &mut host.world.ai, rid);
        }
        let _ = host.env.resources.delete_entry(rid);
    }

    fn run_cleanup(
        &mut self,
        final_teardown: bool,
        host: &mut NativeWorldHost,
        menu: &mut HeadlessMenuShell,
    ) {
        for nid in self.tracker.spike_trigger_nodes.drain(..) {
            host.env.scene.graph.destroy_dynamic_node(nid);
        }
        for rid in self.tracker.hazard_rids.drain(..) {
            Self::unload_resource_rid(rid, host);
        }
        if self.automated {
            let truckers: Vec<TrackedAiTrucker> = std::mem::take(&mut self.tracker.ai_truckers);
            for trk in truckers {
                if trk.trailer_rid > 0 {
                    Self::unload_resource_rid(trk.trailer_rid, host);
                }
                if trk.tractor_rid > 0 {
                    Self::unload_resource_rid(trk.tractor_rid, host);
                }
                host.world.with_ai(&mut host.env, |ai, ah| {
                    let _ = ai.remove_scenario_player(trk.player, ah);
                });
            }
        } else {
            self.tracker.ai_truckers.clear();
        }
        let attached_rid = Self::attached_trailer(host)
            .and_then(|c| host.world.core.vehicles.get(c))
            .map_or(-1, |v| v.resource_id);
        let prev_trailers: Vec<i32> = std::mem::take(&mut self.tracker.trailer_rids);
        for rid in prev_trailers {
            if rid == attached_rid && !final_teardown {
                self.tracker.trailer_rids.push(rid);
                continue;
            }
            if rid == attached_rid && final_teardown {
                let _ = self.detach_semi_trailer(host);
            }
            Self::unload_resource_rid(rid, host);
        }
        for rid in self.tracker.copter_rids.drain(..) {
            Self::unload_resource_rid(rid, host);
        }
        self.clear_police_and_mafia(host);
        if self.automated {
            self.clear_nearby_traffic(host);
        }
        self.target_trailer = None;
        self.tracker.mine_exploded = false;

        if final_teardown && self.tracker.saved_cheats_valid {
            self.cheats.god_mode = self.tracker.saved_god;
            self.cheats.inf_fuel = self.tracker.saved_inf_fuel;
            self.cheats.ignore_police = self.tracker.saved_ignore_police;
            host.world.core.copters.ignore_police = self.tracker.saved_ignore_police;
            self.cheats.reveal_map = self.tracker.saved_reveal_map;
            menu.hud.reset_transient();
        }
    }
}
