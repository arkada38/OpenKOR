//! Live police helicopter ownership (`PoliceCopter` + `CopterManager`) inside
//! [`crate::truck_world::TruckWorld`].
//!
//! Composes `openkor_physics::copter` and `openkor_physics::copter_controller` directly
//! in pure Rust (`#![forbid(unsafe_code)]`), eliminating all internal
//! copter-to-copter FFI re-entrancy while preserving 1:1 original parity.

use std::collections::BTreeMap;

use openkor_ai::host::{AiDiagnostic, AiHost};
use openkor_ai::ids::{PlayerId, VehicleId};
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::copter::{CopterHost, CopterParams, CopterState, step_copter};
use openkor_physics::copter_controller::{
    CopterAxesState, CopterChaseAction, CopterFlightStepInput, CopterFlightStepState,
    CopterFrameHost, CopterFrameInput, CopterFrameState, CopterLandingAction, CopterSideDriftDiag,
    CopterSideDriftInput, CopterStateTransition, CopterVisibleCandidate, CopterWarningsHost,
    CopterWarningsInput, CopterWarningsState, RouteStack, TargetLosSample, TargetPoseVel,
    TurretFireInput, copter_find_landing_decide, copter_flight_step, copter_frame,
    copter_nearest_visible_select, copter_plane_circle, copter_set_state, copter_side_drift,
    copter_update_lights, copter_update_warning, copter_warnings, turret_fire,
};
use openkor_road::PositionId;

use crate::cab::CabFleet;
use crate::fleet::MoverFleet;
use crate::host::{HostNodeHandle, SceneQueryKind, TruckHost};
use crate::ids::{MoverId, TruckCarId};
use crate::v3;
use crate::vehicle::{VehicleFleet, VehicleKind};
use crate::world_math::angle_f2pi;

/// Lightweight diagnostic-only `AiHost` adapter for read-only `AiWorld` road
/// queries (`get_position_id_*`, `road_get_parameters`, `road_coordinates_f32`).
struct CopterAiDiagHost<'a, H: TruckHost> {
    host: &'a mut H,
}

impl<H: TruckHost> AiHost for CopterAiDiagHost<'_, H> {
    fn game_time(&self) -> f64 {
        self.host.ai_game_time()
    }
    fn time_of_day_hours(&self) -> f64 {
        0.0
    }
    fn weather_wave(&self, _phase: f64) -> f64 {
        0.0
    }
    fn road_level(&self) -> i32 {
        self.host.road_level()
    }
    fn update_switch(&mut self, _module: &str, _switch: &str, _state: i32) {}
    fn show_screen_message(&mut self, _message: &str) {}
    fn show_event_banner(&mut self, _event_id: i32, _value: f64, _message: &str) {}
    fn vehicle_exists(&self, _vehicle: VehicleId) -> bool {
        false
    }
    fn vehicle_load_resource(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) {}
    fn vehicle_release(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) {}
    fn vehicle_value(&self, _vehicle: VehicleId) -> f64 {
        0.0
    }
    fn vehicle_target_speed(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) -> f64 {
        -1.0
    }
    fn on_present_changed(&mut self, _world: &mut AiWorld, _present_id: u32, _added: bool) {}
    fn on_ai_event(
        &mut self,
        _world: &mut AiWorld,
        _player: PlayerId,
        _kind: i32,
        _arg: i64,
    ) -> i32 {
        0
    }
    fn on_diagnostic(&mut self, diag: AiDiagnostic) {
        self.host.on_diagnostic(diag);
    }
}

/// Evaluates road parameters and world coordinates directly against `AiWorld`,
/// preserving retail `RoomInfo` `"UNDEFINED_ROOM"` fallback semantics.
fn ai_road_params_direct<H: TruckHost>(
    ai: &AiWorld,
    pid: PositionId,
    host: &mut H,
) -> (String, Vec3) {
    let mut diag_host = CopterAiDiagHost { host };
    let rp = ai.road_get_parameters(pid, &mut diag_host);
    let room_name = if rp.kind == 1 || rp.kind == 2 {
        rp.room_name.unwrap_or_default().to_owned()
    } else {
        "UNDEFINED_ROOM".to_owned()
    };
    let coords = ai.road_coordinates_f32(pid, &mut diag_host);
    (room_name, Vec3::new(coords[0], coords[1], coords[2]))
}

/// Queries `Name68d0d8(room_id)` directly from `AiWorld::module_name`.
fn ai_room_name_direct(ai: &AiWorld, room_id: i32) -> Option<&str> {
    usize::try_from(room_id)
        .ok()
        .and_then(|idx| ai.module_name(idx))
        .filter(|s| !s.is_empty())
}

/// Generational identifier for a live [`PoliceCopter`] owned by `TruckWorld`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct CopterId(pub u32);

/// Retail police helicopter flight/turn tuning constants (`67b284..67b2a8`, `6f2c38..6f2c3c`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterTuning {
    pub tilt_step: f32,        // g_hf6f2c3c (init from 67b284)
    pub pitch_bias: f32,       // g_hf67b288
    pub turn_accel: f32,       // g_hel67b290
    pub max_turn_rate: f32,    // g_hel67b294
    pub lift_scale: f32,       // g_hf67b298
    pub max_pitch: f32,        // g_hf67b2a0
    pub max_roll: f32,         // g_hf67b2a4
    pub wobble_amp: f32,       // g_hel67b2a8
    pub turn_sim_horizon: f32, // g_hel6f2c38 (67b294 / 67b290)
}

impl Default for CopterTuning {
    fn default() -> Self {
        Self {
            tilt_step: 1.0,
            pitch_bias: 0.0,
            turn_accel: 1.0,
            max_turn_rate: 2.0,
            lift_scale: 1.0,
            max_pitch: 0.5,
            max_roll: 0.5,
            wobble_amp: 0.5,
            turn_sim_horizon: 2.0,
        }
    }
}

/// Synchronization frame copied back into `TruckCar::sync20636` & `body` (`CopterSyncFrame`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterSyncFrame {
    pub room: HostNodeHandle,
    pub mat: Mat3x4,
    pub vel: Vec3,
    pub ang_vel: Vec3,
}

/// Scenario snapshot for police helicopter (`CopterScenarioSnapshot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CopterScenarioSnapshot {
    pub mode: i32,
    pub target: Option<TruckCarId>,
    pub chase_timer: i32,
}

/// Complete live police helicopter entity (replaces C++ `TruckCopter` 3552B).
#[derive(Debug, Clone)]
pub struct PoliceCopter {
    pub m0: Mat3x4,
    pub m48: Mat3x4,
    pub room: HostNodeHandle,
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub f128: f32,
    pub route: RouteStack,
    pub i3148: i32,
    pub blink_time: f32,
    pub blink_on: i32,
    pub light_search: HostNodeHandle,
    pub light_blink: HostNodeHandle,
    pub light_static: HostNodeHandle,
    pub gun_left: HostNodeHandle,
    pub gun_right: HostNodeHandle,
    pub ground_hit: Vec3,
    pub obs_hit: Vec3,
    pub obs_normal: Vec3,
    pub sticky_obs_dir: i32,
    pub damping: [f32; 5],
    pub pitch_3232: f32,
    pub mode: i32,
    pub pending_state: i32,
    pub sub_state: i32,
    pub target: Option<TruckCarId>,
    pub target_trailer: Option<TruckCarId>,
    pub pad_pos: Vec3,
    /// Union `f3268`/`i3268`: chase radius float (and bit-preserved speed tag).
    pub chase_radius_bits: u32,
    pub pad_room_id: i32,
    pub target_state: i32,
    pub stamp: f32,
    pub turret_firing: i32,
    pub reload_left: f32,
    pub reload_right: f32,
    pub flash_state: i32,
    pub yaw_wobble_phase: f32,
    pub yaw_wobble_vel: f32,
    pub alt_wobble_phase: f32,
    pub alt_wobble_vel: f32,
    pub warn_stage: i32,
    pub warn_time: f32,
    pub stop_time: f32,
    pub axes: CopterAxesState,
    pub target_alt_dm: i32,
    pub has_aim: i32,
    pub aim: Vec3,
    pub car_body: Option<MoverId>,
    pub corner_trap_dir: i32,
    pub flag_3488: i32,
    pub saved_hit: Vec3,
    pub flag_3540: i32,
    pub failed: bool,
}

impl Default for PoliceCopter {
    fn default() -> Self {
        let axes = CopterAxesState {
            enable_yaw_3384: 1,
            enable_pitch_3388: 1,
            enable_alt_3392: 1,
            ..Default::default()
        };
        let mut route = RouteStack::default();
        route.reset();
        Self {
            m0: Mat3x4::IDENTITY,
            m48: Mat3x4::IDENTITY,
            room: HostNodeHandle::NULL,
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            f128: 0.0,
            route,
            i3148: 0,
            blink_time: 0.0,
            blink_on: 0,
            light_search: HostNodeHandle::NULL,
            light_blink: HostNodeHandle::NULL,
            light_static: HostNodeHandle::NULL,
            gun_left: HostNodeHandle::NULL,
            gun_right: HostNodeHandle::NULL,
            ground_hit: Vec3::ZERO,
            obs_hit: Vec3::ZERO,
            obs_normal: Vec3::ZERO,
            sticky_obs_dir: 0,
            damping: [0.99; 5],
            pitch_3232: 0.0,
            mode: 3,
            pending_state: 0,
            sub_state: 0,
            target: None,
            target_trailer: None,
            pad_pos: Vec3::ZERO,
            chase_radius_bits: 300.0_f32.to_bits(),
            pad_room_id: -1,
            target_state: 0,
            stamp: 0.0,
            turret_firing: 0,
            reload_left: 0.0,
            reload_right: 0.0,
            flash_state: 0,
            yaw_wobble_phase: 0.0,
            yaw_wobble_vel: 0.0,
            alt_wobble_phase: 0.0,
            alt_wobble_vel: 0.0,
            warn_stage: 0,
            warn_time: 0.0,
            stop_time: 0.0,
            axes,
            target_alt_dm: 120,
            has_aim: 0,
            aim: Vec3::ZERO,
            car_body: None,
            corner_trap_dir: 0,
            flag_3488: 0,
            saved_hit: Vec3::ZERO,
            flag_3540: 0,
            failed: false,
        }
    }
}

/// Internal pure-Rust snapshot of a tracked/candidate vehicle from `VehicleFleet` + `MoverFleet`.
#[derive(Debug, Clone, Copy)]
struct CopterCarSnapshot {
    car: TruckCarId,
    trailer: Option<TruckCarId>,
    world_mat: Mat3x4,
    inv_mat: Mat3x4,
    vel: Vec3,
    wanted_state: i32,
}

#[inline]
fn query_car_snapshot(
    car: TruckCarId,
    vehicles: &VehicleFleet,
    fleet: &MoverFleet,
) -> Option<CopterCarSnapshot> {
    let v = vehicles.get(car)?;
    let body = fleet.get(v.body)?;
    let trailer = if v.kind == VehicleKind::Tractor {
        v.hitch_partner
    } else {
        None
    };
    Some(CopterCarSnapshot {
        car,
        trailer,
        world_mat: body.active_matrix(),
        inv_mat: body.active_inv_matrix(),
        vel: v3(body.item.vel),
        wanted_state: v.sync.warn_cnt_20944,
    })
}

/// Evaluates `Query_4e7476` + `Car_InListFrom16` via `SceneQueryKind::LosRay`.
/// Returns `Some(Some(hit_car))` on a live car hit, `Some(None)` on a non-car hit,
/// and `None` on ray miss.
#[inline]
fn query_los_car<H: TruckHost>(
    room: HostNodeHandle,
    skip_body: Option<MoverId>,
    start: Vec3,
    end: Vec3,
    vehicles: &VehicleFleet,
    host: &mut H,
) -> Option<Option<TruckCarId>> {
    let hit = host.query_scene(SceneQueryKind::LosRay, skip_body, room, start, end, 0.0)?;
    if (hit.raw_flags & 1) == 0 {
        return None;
    }
    let hit_car = hit.hit_mover.and_then(|m| vehicles.find_by_body(m));
    Some(hit_car)
}

/// Returns `true` when a line-of-sight ray hit (`Some(car)` or `None` for non-car geometry)
/// matches `target` or its hitched `target_trailer` (`DEV-015`).
#[inline]
fn los_hit_matches_target(
    hit_car: Option<TruckCarId>,
    target: Option<TruckCarId>,
    target_trailer: Option<TruckCarId>,
) -> bool {
    hit_car.is_some() && (hit_car == target || hit_car == target_trailer)
}

impl PoliceCopter {
    #[inline]
    #[must_use]
    pub fn pos(&self) -> Vec3 {
        Vec3::new(self.m0.m[9], self.m0.m[10], self.m0.m[11])
    }

    #[inline]
    #[must_use]
    pub fn chase_radius(&self) -> f32 {
        f32::from_bits(self.chase_radius_bits)
    }

    #[inline]
    #[must_use]
    pub fn speed_tag(&self) -> i32 {
        self.chase_radius_bits as i32
    }

    /// Resets transient kinematics & timers (`Copter5615f0_Reset`).
    pub fn reset_kinematics(&mut self) {
        self.vel = Vec3::ZERO;
        self.ang_vel = Vec3::ZERO;
        self.f128 = 0.0;
        self.pitch_3232 = 0.0;
        self.sticky_obs_dir = 0;
        self.blink_time = 0.0;
        self.blink_on = 0;
        self.turret_firing = 0;
        self.reload_left = 0.0;
        self.reload_right = 0.0;
        self.flash_state = 0;
        self.yaw_wobble_vel = 0.0;
        self.yaw_wobble_phase = 0.0;
        self.alt_wobble_vel = 0.0;
        self.alt_wobble_phase = 0.0;
        self.damping = [0.99; 5];
    }

    /// Clears `Copter561310` axes/turret steering state (`Copter561390_Clear`).
    pub fn clear_axes(&mut self) {
        self.axes.clear_steer();
        self.axes.cmd_yaw_dir_3432 = 0;
        self.axes.cmd_pitch_dir_3436 = 0;
        self.axes.cmd_alt_dir_3440 = 0;
        self.axes.cmd_yaw_3444 = 0.0;
        self.axes.cmd_pitch_3448 = 0.0;
        self.axes.cmd_alt_3452 = 0.0;
        self.axes.prev_dir = [0; 3];
        self.axes.stamp = [0.0; 3];
        self.corner_trap_dir = 0;
    }

    /// Updates world matrix, inverse matrix, and room handle (`Copter_SetMatrix`).
    pub fn set_matrix(&mut self, room: HostNodeHandle, mat: Mat3x4) {
        self.m0 = mat;
        self.m48 = mat.inverse();
        self.room = room;
    }

    /// Transitions helicopter state (`Copter_SetState`).
    pub fn set_state(&mut self, new_state: i32, game_time: f64) {
        let mut st = CopterStateTransition {
            state_3236: self.mode,
            pending_state_3240: self.pending_state,
            sub_state_3244: self.sub_state,
            stamp_3280: self.stamp,
            has_aim_3464: self.has_aim,
        };
        copter_set_state(&mut st, new_state, game_time);
        self.mode = st.state_3236;
        self.pending_state = st.pending_state_3240;
        self.sub_state = st.sub_state_3244;
        self.stamp = st.stamp_3280;
        self.has_aim = st.has_aim_3464;
    }

    /// Initiates chase mode 6 (`Copter_Chase6`).
    pub fn chase_6(&mut self, target: Option<TruckCarId>, game_time: f64) {
        let Some(t) = target else {
            return;
        };
        self.target = Some(t);
        self.target_trailer = None;
        self.set_state(6, game_time);
        self.stamp = game_time as f32;
    }

    /// Initiates chase mode 7 (`Copter_Chase7`).
    pub fn chase_7(&mut self, target: Option<TruckCarId>, game_time: f64) {
        let Some(t) = target else {
            return;
        };
        self.target = Some(t);
        self.target_trailer = None;
        self.set_state(7, game_time);
    }

    /// Initiates chase mode 10 (`Copter_Chase10`).
    pub fn chase_10(&mut self, target: Option<TruckCarId>, game_time: f64) {
        let Some(t) = target else {
            return;
        };
        self.target = Some(t);
        self.target_trailer = None;
        self.set_state(10, game_time);
    }

    /// Sync frame snapshot (`Copter_FillSyncFrame`).
    #[must_use]
    pub fn sync_frame(&self) -> CopterSyncFrame {
        CopterSyncFrame {
            room: self.room,
            mat: self.m0,
            vel: self.vel,
            ang_vel: self.ang_vel,
        }
    }

    /// Scenario snapshot (`Copter_FillScenarioSnapshot`).
    #[must_use]
    pub fn scenario_snapshot(&self) -> CopterScenarioSnapshot {
        CopterScenarioSnapshot {
            mode: self.mode,
            target: self.target,
            chase_timer: self.warn_stage,
        }
    }

    fn emit_side_drift_diag<H: TruckHost>(&self, diag: &CopterSideDriftDiag, host: &mut H) {
        if diag.did_not_stop {
            let msg = format!(
                "SideDrift did not stop: pitch={} tilt={} f128={} sg={} d1={} d2={} dist={} dt={} t={}",
                diag.init_pitch_3232,
                diag.final_tilt,
                diag.temp_f128,
                diag.sg,
                diag.damp_fwd_3216,
                diag.damp_tilt_3228,
                diag.dist,
                diag.dt,
                diag.t,
            );
            host.fatal(&msg);
        }
    }

    /// Selects nearest visible vehicle (`Copter_NearestVisible`).
    pub fn nearest_visible<H: TruckHost>(
        &self,
        wanted_only: i32,
        ignore_wanted: i32,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        host: &mut H,
    ) -> Option<TruckCarId> {
        let mut entries: Vec<(TruckCarId, Option<TruckCarId>, Vec3, CopterVisibleCandidate)> =
            Vec::new();
        for car_id in vehicles.iter_active() {
            let Some(v) = vehicles.get(car_id) else {
                continue;
            };
            let Some(body) = fleet.get(v.body) else {
                continue;
            };
            let m = body.active_matrix();
            let pos = Vec3::new(m.m[9], m.m[10], m.m[11]);
            let trailer = if v.kind == VehicleKind::Tractor {
                v.hitch_partner
            } else {
                None
            };
            entries.push((
                car_id,
                trailer,
                pos,
                CopterVisibleCandidate {
                    pos,
                    body_flag_1204: body.item.flag_1204,
                    car_i9544: v.i9544,
                    money_20944: v.sync.warn_cnt_20944,
                },
            ));
        }
        let res = copter_nearest_visible_select(
            self.pos(),
            wanted_only,
            ignore_wanted,
            entries.iter().map(|e| e.3),
        );
        if res.best_idx < 0 || (res.best_idx as usize) >= entries.len() {
            return None;
        }
        let (best_car, best_trailer, best_pos, _) = entries[res.best_idx as usize];
        if res.skip_los {
            return Some(best_car);
        }
        let hit_car = query_los_car(
            self.room,
            self.car_body,
            self.pos(),
            best_pos,
            vehicles,
            host,
        )?;
        // Deviation DEV-015: only match `best_trailer` when a trailer is actually hitched so
        // non-car geometry hits (`None`) do not count as line-of-sight to a solo truck.
        if los_hit_matches_target(hit_car, Some(best_car), best_trailer) {
            Some(best_car)
        } else {
            None
        }
    }

    /// Acquires a wanted target when idle (`Copter_566550`).
    pub fn acquire_target_566550<H: TruckHost>(
        &mut self,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        host: &mut H,
    ) -> bool {
        if self.target.is_some() {
            return true;
        }
        if self.mode == 6 || self.mode == 5 || self.mode == 10 {
            return false;
        }
        let Some(car) = self.nearest_visible(1, 0, vehicles, fleet, host) else {
            return false;
        };
        let Some(info) = query_car_snapshot(car, vehicles, fleet) else {
            return false;
        };
        if info.wanted_state == 0 {
            return false;
        }
        if self.warn_stage != 0 && self.target.is_some() {
            return true;
        }
        self.warn_stage = 1;
        self.target = Some(car);
        self.target_trailer = None;
        true
    }

    /// Pushes road edge for `(room_name, pos)` onto `self.route` (`Route_PushRoad`).
    pub fn route_push_road<H: TruckHost>(
        &mut self,
        room_name: &str,
        pos: Vec3,
        ai: &AiWorld,
        host: &mut H,
    ) -> i32 {
        let room = ai.room_id_by_name(room_name);
        if room == -1 {
            return -1;
        }
        let pid = {
            let mut diag_host = CopterAiDiagHost { host };
            ai.get_position_id_rv(room, pos.x, pos.y, pos.z, &mut diag_host)
        };
        if pid.road == -1 {
            return -2;
        }
        let (a_id, b_id) = ai.road_edge_node_ids(pid.road);
        let (rc, drop_fatal) = self.route.push_road_edge(a_id as i16, b_id as i16);
        if drop_fatal {
            host.fatal("RouteStack::drop_to used flag set");
        }
        if rc == -4 {
            host.fatal("RouteStack::push_road_edge fatal");
        }
        rc
    }

    fn query_target_los<H: TruckHost>(
        &self,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        host: &mut H,
    ) -> TargetLosSample {
        let Some(target) = self.target else {
            return TargetLosSample {
                target_visible: false,
                target_vel_432: Vec3::ZERO,
            };
        };
        let Some(info) = query_car_snapshot(target, vehicles, fleet) else {
            return TargetLosSample {
                target_visible: false,
                target_vel_432: Vec3::ZERO,
            };
        };
        let target_pos = Vec3::new(
            info.world_mat.m[9],
            info.world_mat.m[10],
            info.world_mat.m[11],
        );
        let hit_car = query_los_car(
            self.room,
            self.car_body,
            self.pos(),
            target_pos,
            vehicles,
            host,
        );
        // Deviation DEV-015: non-car hits (`Some(None)`) must not match `target_trailer == None`.
        let visible = matches!(
            hit_car,
            Some(h) if los_hit_matches_target(h, self.target, self.target_trailer)
        );
        TargetLosSample {
            target_visible: visible,
            target_vel_432: info.vel,
        }
    }

    /// Phase 1 of `Copter_Warnings`: runs `copter_warnings` and returns pending
    /// radio commands + post-radio mutations so `TruckWorld` can invoke re-entrant
    /// `host.on_radio_command(self, cmd)` before applying chase transitions.
    pub fn prepare_warnings<H: TruckHost>(
        &mut self,
        player_car: Option<TruckCarId>,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        host: &mut H,
    ) -> (CopterWarningsState, Option<TruckCarId>) {
        let game_time = host.game_time();
        let main_view_time = host.main_view_time();
        let car = self.target;
        let target_info = car.and_then(|c| query_car_snapshot(c, vehicles, fleet));
        let mut inp = CopterWarningsInput {
            game_time,
            main_view_time,
            copter_pos: self.pos(),
            copter_vel: self.vel,
            state_3236: self.mode,
            has_target: false,
            target_is_player: false,
            target_pos: Vec3::ZERO,
            target_vel_416: Vec3::ZERO,
            target_money_20944: 0,
        };
        if let Some(info) = target_info {
            inp.has_target = true;
            inp.target_is_player = car == player_car;
            inp.target_pos = Vec3::new(
                info.world_mat.m[9],
                info.world_mat.m[10],
                info.world_mat.m[11],
            );
            inp.target_vel_416 = info.vel;
            inp.target_money_20944 = info.wanted_state;
        }
        let mut st = CopterWarningsState {
            warn_stage_3344: self.warn_stage,
            warn_time_3348: self.warn_time,
            stop_time_3352: self.stop_time,
            target_state_3276: self.target_state,
            stamp_3280: self.stamp,
            target_money_20944: inp.target_money_20944,
            clear_target: false,
            radio_cmds: [0; 4],
            radio_cmd_count: 0,
            chase_action: CopterChaseAction::None,
        };

        struct WarnBridge<'a, H: TruckHost> {
            copter: &'a PoliceCopter,
            player_car: Option<TruckCarId>,
            vehicles: &'a VehicleFleet,
            fleet: &'a MoverFleet,
            cabs: &'a CabFleet,
            host: &'a mut H,
        }
        impl<H: TruckHost> CopterWarningsHost for WarnBridge<'_, H> {
            fn query_target_los(&mut self) -> TargetLosSample {
                self.copter
                    .query_target_los(self.vehicles, self.fleet, self.host)
            }
            fn get_player_car_inv_mat(&mut self) -> Option<Mat3x4> {
                let pc = self.player_car?;
                query_car_snapshot(pc, self.vehicles, self.fleet).map(|i| i.inv_mat)
            }
            fn query_car_555500(&mut self) -> f64 {
                let Some(t) = self.copter.target else {
                    return 0.0;
                };
                self.vehicles.car_health_555500(t, self.fleet, self.cabs)
            }
        }

        {
            let mut bridge = WarnBridge {
                copter: self,
                player_car,
                vehicles,
                fleet,
                cabs,
                host,
            };
            copter_warnings(&inp, &mut st, &mut bridge);
        }

        self.warn_stage = st.warn_stage_3344;
        self.warn_time = st.warn_time_3348;
        self.stop_time = st.stop_time_3352;
        self.target_state = st.target_state_3276;
        self.stamp = st.stamp_3280;
        (st, car)
    }

    /// Phase 2 of `Copter_Warnings`: applies wanted state, target clear, and chase action.
    pub fn finish_warnings<H: TruckHost>(
        &mut self,
        st: &CopterWarningsState,
        car: Option<TruckCarId>,
        vehicles: &mut VehicleFleet,
        host: &mut H,
    ) {
        if let Some(car_id) = car
            && let Some(v) = vehicles.get_mut(car_id)
        {
            v.sync.warn_cnt_20944 = st.target_money_20944;
        }
        if st.clear_target {
            self.target = None;
            self.target_trailer = None;
        }
        match st.chase_action {
            CopterChaseAction::None => {}
            CopterChaseAction::Chase6 => {
                let t = self.target;
                let now = host.game_time();
                self.chase_6(t, now);
            }
            CopterChaseAction::Chase7 => {
                let t = self.target;
                let now = host.game_time();
                self.chase_7(t, now);
            }
            CopterChaseAction::Chase10 => {
                let t = self.target;
                let now = host.game_time();
                self.chase_10(t, now);
            }
            CopterChaseAction::GiveUp => {
                if self.mode == 6 || self.mode == 10 || self.mode == 7 {
                    let now = host.game_time();
                    self.set_state(11, now);
                }
            }
        }
    }

    /// Executes `Copter_Frame`.
    pub fn step_frame<H: TruckHost>(
        &mut self,
        tuning: &CopterTuning,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        ai: &AiWorld,
        host: &mut H,
    ) {
        self.i3148 = 0;
        if let Some(target) = self.target {
            if let Some(info) = query_car_snapshot(target, vehicles, fleet) {
                self.target = Some(info.car);
                self.target_trailer = info.trailer;
            } else {
                self.target = None;
                self.target_trailer = None;
            }
        }

        let inp = CopterFrameInput {
            frame_time: host.frame_time(),
            game_time: host.game_time(),
            tilt_step_6f2c3c: tuning.tilt_step,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
            m0: self.m0,
            m48: self.m48,
            vel: self.vel,
            pitch_3232: self.pitch_3232,
            damp_fwd_3216: self.damping[1],
            damp_tilt_3228: self.damping[4],
            pad_pos_3256: self.pad_pos,
            chase_radius_3268: self.chase_radius(),
        };

        let mut st = CopterFrameState {
            has_target: self.target.is_some(),
            clear_target: false,
            i3148: self.i3148,
            state_3236: self.mode,
            pending_state_3240: self.pending_state,
            sub_state_3244: self.sub_state,
            target_state_3276: self.target_state,
            stamp_3280: self.stamp,
            turret_firing_3284: self.turret_firing,
            axes: self.axes,
            target_alt_dm_3460: self.target_alt_dm,
            has_aim_3464: self.has_aim,
            aim_3468: self.aim,
        };

        // Temporarily move route out so FrameBridge can borrow `&mut self` without aliasing.
        let mut route = self.route;

        struct FrameBridge<'a, H: TruckHost> {
            copter: &'a mut PoliceCopter,
            vehicles: &'a VehicleFleet,
            fleet: &'a MoverFleet,
            ai: &'a AiWorld,
            host: &'a mut H,
        }
        impl<H: TruckHost> CopterFrameHost for FrameBridge<'_, H> {
            fn query_target_los(&mut self) -> TargetLosSample {
                self.copter
                    .query_target_los(self.vehicles, self.fleet, self.host)
            }
            fn get_node_pos(&mut self, idx: i16) -> Vec3 {
                let p = self.ai.node_position_f32(i32::from(idx));
                Vec3::new(p[0], p[1], p[2])
            }
            fn acquire_target_566550(&mut self, cur_state: i32) -> bool {
                self.copter.mode = cur_state;
                self.copter
                    .acquire_target_566550(self.vehicles, self.fleet, self.host)
            }
            fn find_nearest_aim(&mut self) -> Option<Vec3> {
                let car =
                    self.copter
                        .nearest_visible(0, 0, self.vehicles, self.fleet, self.host)?;
                query_car_snapshot(car, self.vehicles, self.fleet)
                    .map(|i| Vec3::new(i.world_mat.m[9], i.world_mat.m[10], i.world_mat.m[11]))
            }
            fn get_target_pose_vel(&mut self) -> Option<TargetPoseVel> {
                let target = self.copter.target?;
                query_car_snapshot(target, self.vehicles, self.fleet).map(|i| TargetPoseVel {
                    mat1: i.world_mat,
                    vel_416: i.vel,
                })
            }
        }

        let diag = {
            let mut bridge = FrameBridge {
                copter: self,
                vehicles,
                fleet,
                ai,
                host,
            };
            copter_frame(&inp, &mut st, &mut route, &mut bridge)
        };
        self.route = route;
        self.emit_side_drift_diag(&diag, host);

        self.axes = st.axes;
        self.aim = st.aim_3468;
        if st.clear_target {
            self.target = None;
            self.target_trailer = None;
        }
        self.i3148 = st.i3148;
        self.mode = st.state_3236;
        self.pending_state = st.pending_state_3240;
        self.sub_state = st.sub_state_3244;
        self.target_state = st.target_state_3276;
        self.stamp = st.stamp_3280;
        self.turret_firing = st.turret_firing_3284;
        self.target_alt_dm = st.target_alt_dm_3460;
        self.has_aim = st.has_aim_3464;
    }

    /// Executes `Copter_FindLanding`.
    pub fn step_find_landing<H: TruckHost>(&mut self, ai: &AiWorld, host: &mut H) {
        let room_name = host.node_room_name(self.room).unwrap_or_default();
        if self.i3148 == 0 {
            let pos = self.pos();
            self.route_push_road(&room_name, pos, ai, host);
        }
        let room = ai.room_id_by_name(&room_name);
        if room == -1 {
            if self.mode != 4 {
                let now = host.game_time();
                self.set_state(4, now);
            }
            return;
        }
        let pos = self.pos();
        let pid = {
            let mut diag_host = CopterAiDiagHost { host };
            ai.get_position_id_rv(room, pos.x, pos.y, pos.z, &mut diag_host)
        };
        if pid.road == -1 {
            let now = host.game_time();
            self.set_state(4, now);
            return;
        }
        let (_road_room, road_coords) = ai_road_params_direct(ai, pid, host);
        let dec = copter_find_landing_decide(self.pos(), road_coords, self.pad_pos, Vec3::AXIS_Z);
        match dec.action {
            CopterLandingAction::Stay => {}
            CopterLandingAction::PlaceOverRoad => {
                let room_h = self.room;
                self.set_matrix(room_h, dec.place_mat);
                self.vel = Vec3::ZERO;
                self.ang_vel = Vec3::ZERO;
            }
            CopterLandingAction::PlaceOnPad => {
                if let Some(pad_room_name) = ai_room_name_direct(ai, self.pad_room_id) {
                    let obj = host.scene_find_node(HostNodeHandle::NULL, pad_room_name, false);
                    if !obj.is_null() {
                        self.set_matrix(obj, dec.place_mat);
                        self.vel = Vec3::ZERO;
                        self.ang_vel = Vec3::ZERO;
                    }
                }
            }
        }
    }

    /// Executes `Copter_Step` directly via `openkor_physics::copter::step_copter`.
    pub fn step_autopilot<H: TruckHost>(&mut self, tuning: &CopterTuning, host: &mut H) {
        let params = CopterParams {
            dt: host.frame_time(),
            turn_accel: tuning.turn_accel,
            max_turn_rate: tuning.max_turn_rate,
            wobble_amp: tuning.wobble_amp,
            turn_sim_horizon: tuning.turn_sim_horizon,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
        };
        let mut st = CopterState {
            world_mat: self.m0,
            inv_mat: self.m48,
            vel: self.vel,
            ang_vel_z: self.ang_vel.z,
            mode: self.mode,
            target_alt_dm: self.target_alt_dm,
            has_aim: self.has_aim != 0,
            aim: self.aim,
            ground_hit: self.ground_hit,
            obs_hit: self.obs_hit,
            obs_normal: self.obs_normal,
            sticky_obs_dir: self.sticky_obs_dir,
            damping: self.damping,
            yaw_wobble_phase: self.yaw_wobble_phase,
            yaw_wobble_vel: self.yaw_wobble_vel,
            alt_wobble_phase: self.alt_wobble_phase,
            alt_wobble_vel: self.alt_wobble_vel,
            cmd_yaw_dir: self.axes.cmd_yaw_dir_3432,
            cmd_brake_dir: self.axes.cmd_pitch_dir_3436,
            cmd_climb_flag: self.axes.cmd_alt_dir_3440,
            cmd_yaw: self.axes.cmd_yaw_3444,
            cmd_brake: self.axes.cmd_pitch_3448,
            cmd_alt: self.axes.cmd_alt_3452,
            corner_trap_dir: self.corner_trap_dir,
            saved_hit: self.saved_hit,
        };

        struct StepBridge<'a, H: TruckHost> {
            room: HostNodeHandle,
            car_body: Option<MoverId>,
            m0: Mat3x4,
            m48: Mat3x4,
            vel: Vec3,
            pitch_3232: f32,
            damping: [f32; 5],
            tuning: &'a CopterTuning,
            host: &'a mut H,
        }
        impl<H: TruckHost> CopterHost for StepBridge<'_, H> {
            fn on_damping_updated(&mut self, damping: [f32; 5]) {
                self.damping = damping;
            }
            fn query_ground(
                &mut self,
                radius_bits: i32,
                start: Vec3,
                end: Vec3,
            ) -> Option<(Vec3, Vec3)> {
                let hit = self.host.query_scene(
                    SceneQueryKind::GroundRay,
                    self.car_body,
                    self.room,
                    start,
                    end,
                    f32::from_bits(radius_bits as u32),
                )?;
                ((hit.raw_flags & 1) != 0).then_some((hit.point, hit.normal))
            }
            fn query_obstacle(
                &mut self,
                radius_bits: i32,
                start: Vec3,
                end: Vec3,
            ) -> Option<(Vec3, Vec3)> {
                let hit = self.host.query_scene(
                    SceneQueryKind::ObstacleRay,
                    self.car_body,
                    self.room,
                    start,
                    end,
                    f32::from_bits(radius_bits as u32),
                )?;
                ((hit.raw_flags & 1) != 0).then_some((hit.point, hit.normal))
            }
            fn side_drift(&mut self, fwd_horiz: Vec3) -> f32 {
                let inp = CopterSideDriftInput {
                    frame_time: self.host.frame_time(),
                    tilt_step_6f2c3c: self.tuning.tilt_step,
                    inv_col1: Vec3::new(self.m48.m[1], self.m48.m[4], self.m48.m[7]),
                    vel: self.vel,
                    pos: Vec3::new(self.m0.m[9], self.m0.m[10], self.m0.m[11]),
                    pitch_3232: self.pitch_3232,
                    damp_fwd_3216: self.damping[1],
                    damp_tilt_3228: self.damping[4],
                    dir: fwd_horiz,
                };
                let out = copter_side_drift(&inp);
                if out.diag.did_not_stop {
                    self.host.fatal("SideDrift did not stop");
                }
                out.dist
            }
            fn plane_circle(
                &mut self,
                plane_pt: Vec3,
                normal: Vec3,
                center: Vec3,
                dir: Vec3,
                speed: f32,
                up_axis: Vec3,
                ang_vel: f32,
            ) -> Option<(Vec3, f32)> {
                let out =
                    copter_plane_circle(plane_pt, normal, center, dir, speed, up_axis, ang_vel);
                if out.bad_axis_diag {
                    self.host.fatal("Copter_PlaneCircle bad axis");
                }
                if let Some((lm, lk, r)) = out.bad_radius_diag {
                    let msg = format!("Copter_CircleTouch bad radius: lm={lm} lk={lk} r={r}");
                    self.host.fatal(&msg);
                }
                if out.count != 0 {
                    Some((out.at, out.angle))
                } else {
                    None
                }
            }
            fn angle_f2pi(&mut self, angle: f32) -> f32 {
                match angle_f2pi(angle) {
                    Some(w) => w,
                    None => {
                        let msg = format!("Angle_F2Pi overflow: {angle}");
                        self.host.fatal(&msg);
                        angle
                    }
                }
            }
            fn rand_i32(&mut self) -> i32 {
                self.host.rng_i32()
            }
            fn fatal_turn_overflow(&mut self, is_left: bool) {
                if is_left {
                    self.host.fatal("Copter_Step left turn simulation overflow");
                } else {
                    self.host
                        .fatal("Copter_Step right turn simulation overflow");
                }
            }
        }

        {
            let mut bridge = StepBridge {
                room: self.room,
                car_body: self.car_body,
                m0: self.m0,
                m48: self.m48,
                vel: self.vel,
                pitch_3232: self.pitch_3232,
                damping: self.damping,
                tuning,
                host,
            };
            step_copter(&params, &mut st, &mut bridge);
        }

        self.ground_hit = st.ground_hit;
        self.obs_hit = st.obs_hit;
        self.obs_normal = st.obs_normal;
        self.sticky_obs_dir = st.sticky_obs_dir;
        self.damping = st.damping;
        self.yaw_wobble_phase = st.yaw_wobble_phase;
        self.yaw_wobble_vel = st.yaw_wobble_vel;
        self.alt_wobble_phase = st.alt_wobble_phase;
        self.alt_wobble_vel = st.alt_wobble_vel;
        self.axes.cmd_yaw_dir_3432 = st.cmd_yaw_dir;
        self.axes.cmd_pitch_dir_3436 = st.cmd_brake_dir;
        self.axes.cmd_alt_dir_3440 = st.cmd_climb_flag;
        self.axes.cmd_yaw_3444 = st.cmd_yaw;
        self.axes.cmd_pitch_3448 = st.cmd_brake;
        self.axes.cmd_alt_3452 = st.cmd_alt;
        self.corner_trap_dir = st.corner_trap_dir;
        self.saved_hit = st.saved_hit;
    }

    /// Executes `Copter_FlightStep`.
    pub fn step_flight<H: TruckHost>(&mut self, tuning: &CopterTuning, host: &mut H) {
        let ft = host.frame_time();
        let _ = host.game_time();
        let inp = CopterFlightStepInput {
            frame_time: ft,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
            tilt_step_6f2c3c: tuning.tilt_step,
            pitch_bias_67b288: tuning.pitch_bias,
            turn_accel_67b290: tuning.turn_accel,
            max_turn_rate_67b294: tuning.max_turn_rate,
            lift_scale_67b298: tuning.lift_scale,
            max_pitch_67b2a0: tuning.max_pitch,
            max_roll_67b2a4: tuning.max_roll,
            damp_side_3212: self.damping[0],
            damp_fwd_3216: self.damping[1],
            damp_vert_3220: self.damping[2],
            damp_spin_3224: self.damping[3],
            damp_tilt_3228: self.damping[4],
            cmd_yaw_dir_3432: self.axes.cmd_yaw_dir_3432,
            cmd_yaw_3444: self.axes.cmd_yaw_3444,
            cmd_pitch_3448: self.axes.cmd_pitch_3448,
            cmd_alt_3452: self.axes.cmd_alt_3452,
        };
        let mut st = CopterFlightStepState {
            m0: self.m0,
            m48: self.m48,
            vel: self.vel,
            spin: self.ang_vel,
            f128: self.f128,
            pitch_3232: self.pitch_3232,
            braking_3488: self.flag_3488,
            flag_3540: self.flag_3540,
        };
        let out = copter_flight_step(&inp, &mut st);
        self.vel = st.vel;
        self.ang_vel = st.spin;
        self.f128 = st.f128;
        self.pitch_3232 = st.pitch_3232;
        self.flag_3488 = st.braking_3488;
        if let Some(new_room) = host.query_room_transition(self.room, out.old_pos, out.new_pos)
            && !new_room.is_null()
        {
            self.room = new_room;
        }
        self.m0 = st.m0;
        self.m48 = st.m48;
        self.flag_3540 = st.flag_3540;
    }

    /// Phase 1 of `Copter_UpdateWarning`: evaluates `Turret_Fire` if firing.
    /// Returns optional `(room, muzzle, aim_end, skip_body)` to fire via `host.bullet_fly`.
    pub fn prepare_turret_fire<H: TruckHost>(
        &mut self,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        host: &mut H,
    ) -> Option<(HostNodeHandle, Vec3, Vec3, Option<MoverId>)> {
        if self.turret_firing == 0 {
            return None;
        }
        self.turret_firing = 1;
        let (has_target, target_pos) = self
            .target
            .and_then(|t| query_car_snapshot(t, vehicles, fleet))
            .map_or((false, Vec3::ZERO), |i| {
                (
                    true,
                    Vec3::new(i.world_mat.m[9], i.world_mat.m[10], i.world_mat.m[11]),
                )
            });
        let inp = TurretFireInput {
            now: host.game_time(),
            m0: self.m0,
            m48: self.m48,
            has_target,
            target_pos,
            reload_left_3288: self.reload_left,
            reload_right_3292: self.reload_right,
        };
        let out = turret_fire(&inp, || host.rng_i32());
        self.reload_left = out.next_reload_left_3288;
        self.reload_right = out.next_reload_right_3292;
        self.turret_firing = out.next_firing_3284;
        if out.should_fire {
            Some((self.room, out.muzzle, out.aim_end, self.car_body))
        } else {
            None
        }
    }

    /// Phase 2 of `Copter_UpdateWarning`: updates gun flash switch states.
    pub fn finish_warning_switches<H: TruckHost>(&mut self, host: &mut H) {
        let warn = copter_update_warning(
            host.game_time(),
            self.reload_left,
            self.reload_right,
            self.flash_state,
        );
        self.flash_state = warn.next_flash_state_3296;
        host.switch_select(self.gun_right, warn.gun_right_sel, false);
        host.switch_select(self.gun_left, warn.gun_left_sel, false);
    }

    /// Updates night and blink switches (`Copter_UpdateLights`).
    pub fn update_lights<H: TruckHost>(&mut self, weather_hour: i32, host: &mut H) {
        let out = copter_update_lights(
            weather_hour,
            host.game_time(),
            self.blink_time,
            self.blink_on,
        );
        host.switch_select(self.light_static, out.night_switch, true);
        host.switch_select(self.light_blink, out.blink_switch, true);
        self.blink_time = out.next_blink_time_3152;
        self.blink_on = out.next_blink_on_3156;
        host.switch_select(self.light_search, out.night_switch, true);
    }

    /// Read-only per-instance switch states (`GunLeftKey`, `GunRightKey`, `SearchLightKey`,
    /// `BlinkLightKey`, `StaticLightKey`) for rendering multiple helicopters sharing the `"k50"`
    /// scene subtree without clobbering each other's muzzle flashes or strobe lights.
    ///
    /// Reads the already-stepped `flash_state` and `blink_on` fields directly (never re-runs the
    /// mutating `copter_update_warning` / `copter_update_lights` transitions during render).
    #[must_use]
    pub fn render_switch_overrides(&self, weather_hour: i32) -> [(HostNodeHandle, i32); 5] {
        let use_right = self
            .reload_left
            .partial_cmp(&self.reload_right)
            .is_none_or(std::cmp::Ordering::is_lt);
        let (gun_left_sel, gun_right_sel) = if use_right {
            (0, self.flash_state)
        } else {
            (self.flash_state, 0)
        };
        let night_switch = i32::from(!(6..=21).contains(&weather_hour));
        let blink_switch = i32::from(self.blink_on != 0);
        [
            (self.gun_left, gun_left_sel),
            (self.gun_right, gun_right_sel),
            (self.light_search, night_switch),
            (self.light_blink, blink_switch),
            (self.light_static, night_switch),
        ]
    }

    /// Resolves the 5 light/gun switch handles on the helicopter model (`Copter_FindLights`).
    pub fn find_lights<H: TruckHost>(&mut self, model: HostNodeHandle, host: &mut H) {
        self.light_search = host.scene_find_node(model, "SearchLightKey", true);
        self.light_blink = host.scene_find_node(model, "BlinkLightKey", true);
        self.light_static = host.scene_find_node(model, "StaticLightKey", true);
        self.gun_left = host.scene_find_node(model, "GunLeftKey", true);
        self.gun_right = host.scene_find_node(model, "GunRightKey", true);
    }
}

/// Deterministic registry of live [`PoliceCopter`] instances owned by `TruckWorld`.
#[derive(Debug, Default)]
pub struct CopterManager {
    next_id: u32,
    copters: BTreeMap<CopterId, PoliceCopter>,
    pub tuning: CopterTuning,
    pub ignore_police: bool,
}

impl CopterManager {
    /// Creates and initializes a new police helicopter (`Copter_Construct` + `Copter_Init0`).
    pub fn create<H: TruckHost>(
        &mut self,
        room: HostNodeHandle,
        mat: Mat3x4,
        param92: i32,
        ai: &AiWorld,
        host: &mut H,
    ) -> CopterId {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let id = CopterId(self.next_id);

        let pad_pos = Vec3::new(mat.m[9], mat.m[10], mat.m[11]);
        let room_name = host.node_room_name(room).unwrap_or_default();
        let pad_room_id = ai.room_id_by_name(&room_name);
        let mut c = PoliceCopter {
            failed: false,
            room,
            pad_pos,
            pad_room_id,
            m0: mat,
            m48: mat.inverse(),
            mode: 1,
            i3148: 0,
            ..Default::default()
        };

        let room_id = pad_room_id;
        if room_id == -1 {
            host.fatal("Copter_Init0: unknown room");
        }
        let pos = c.pos();
        let mut pid = {
            let mut diag_host = CopterAiDiagHost { host };
            ai.get_position_id_rv(room_id, pos.x, pos.y, pos.z, &mut diag_host)
        };
        if pid.road == -1 {
            let p = c.pos();
            let msg = format!(
                "Copter_Init0: no road in room {} at ({}, {}, {})",
                room_name, p.x, p.y, p.z
            );
            pid = {
                let mut diag_host = CopterAiDiagHost { host };
                ai.get_position_id_v(p.x, p.y, p.z, &mut diag_host)
            };
            if pid.road == -1 {
                host.fatal(&msg);
            }
            host.sys_log(&msg, 0);
            let (road_room, _coords) = ai_road_params_direct(ai, pid, host);
            if host
                .scene_find_node(HostNodeHandle::NULL, &road_room, false)
                .is_null()
            {
                c.failed = true;
                c.chase_radius_bits = param92 as u32;
                self.copters.insert(id, c);
                return id;
            }
        }
        let (from_id, to_id) = ai.road_edge_node_ids(pid.road);
        c.route.init(from_id as i16, to_id as i16);
        c.chase_radius_bits = param92 as u32;
        self.copters.insert(id, c);
        id
    }

    pub fn destroy(&mut self, id: CopterId) -> bool {
        self.copters.remove(&id).is_some()
    }

    #[must_use]
    pub fn get(&self, id: CopterId) -> Option<&PoliceCopter> {
        self.copters.get(&id)
    }

    pub fn get_mut(&mut self, id: CopterId) -> Option<&mut PoliceCopter> {
        self.copters.get_mut(&id)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.copters.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.copters.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn insert_for_test(&mut self, c: PoliceCopter) -> CopterId {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let id = CopterId(self.next_id);
        self.copters.insert(id, c);
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_switch_overrides_reads_post_step_flash_without_retriggering() {
        let mut c = PoliceCopter {
            gun_left: HostNodeHandle(10),
            gun_right: HostNodeHandle(11),
            light_search: HostNodeHandle(12),
            light_blink: HostNodeHandle(13),
            light_static: HostNodeHandle(14),
            ..Default::default()
        };

        // Idle helicopter at game_time < 1.0 (reload_left == reload_right == 0.0, flash_state == 0)
        // must keep both gun switches OFF (0).
        let idle = c.render_switch_overrides(12);
        assert_eq!(idle[0], (HostNodeHandle(10), 0));
        assert_eq!(idle[1], (HostNodeHandle(11), 0));
        assert_eq!(idle[2], (HostNodeHandle(12), 0));
        assert_eq!(idle[3], (HostNodeHandle(13), 0));

        // Active right-gun muzzle flash (`reload_left < reload_right`, `flash_state == 2`) at night.
        c.reload_left = 10.0;
        c.reload_right = 10.5;
        c.flash_state = 2;
        c.blink_on = 1;
        let firing = c.render_switch_overrides(23);
        assert_eq!(firing[0], (HostNodeHandle(10), 0));
        assert_eq!(firing[1], (HostNodeHandle(11), 2));
        assert_eq!(firing[2], (HostNodeHandle(12), 1));
        assert_eq!(firing[3], (HostNodeHandle(13), 1));
        assert_eq!(firing[4], (HostNodeHandle(14), 1));

        // Right after flash ends (`flash_state` reset to 0 by `finish_warning_switches` at 0.3 <= d < 1.0),
        // render_switch_overrides must report OFF (0), NOT re-advance to 1.
        c.flash_state = 0;
        let after = c.render_switch_overrides(12);
        assert_eq!(after[0], (HostNodeHandle(10), 0));
        assert_eq!(after[1], (HostNodeHandle(11), 0));
    }

    #[test]
    fn los_hit_without_trailer_does_not_match_non_car_geometry() {
        let target = TruckCarId::new(1, 1).unwrap();
        let trailer = TruckCarId::new(2, 1).unwrap();
        let other = TruckCarId::new(3, 1).unwrap();
        // Solo truck (`trailer = None`): hitting non-car obstacle (`None`) must NOT be visible.
        assert!(!los_hit_matches_target(None, Some(target), None));
        assert!(los_hit_matches_target(Some(target), Some(target), None));
        assert!(!los_hit_matches_target(Some(other), Some(target), None));
        // Tractor with trailer: hitting either tractor or trailer counts as visible, obstacle does not.
        assert!(!los_hit_matches_target(None, Some(target), Some(trailer)));
        assert!(los_hit_matches_target(
            Some(trailer),
            Some(target),
            Some(trailer)
        ));
    }
}
