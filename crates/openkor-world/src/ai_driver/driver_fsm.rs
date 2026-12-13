use openkor_ai::host::AiHost;
use openkor_ai::ids::PlayerId;
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::ai_driver::{AiDriverStepInput, ai_driver_step_compute};
use openkor_road::PositionId;

use crate::cab::{AXIS_X, AXIS_Y, AXIS_Z};
use crate::host::HostNodeHandle;
use crate::ids::{CabId, TruckCarId};
use crate::truck_world::TruckCore;
use crate::{arr3, le_or_unordered, lt_or_unordered, v3};

use super::steering::{
    ai_look_ahead, ai_target_speed, ai_throttle_brake, cab_level_for_height,
    cab_level_for_height_ro, effect_direction, fx_swing_step, fx_turn_rate, gear_choose,
    road_lateral_offset,
};
use super::{
    AiDriverHost, AiVehicleId, LR_HALF, LR_NEG_ONE, LR_TEN, body_active_matrix, car_type_record,
    player_vehicle_player,
};

const ZERO_VEC: Vec3 = Vec3::ZERO;
const AS_NIGHT_START: f64 = f64::from_bits(0x4036_0000_0000_0000); // 22.0 (`g_as64caa8`)
const AS_NIGHT_END: f64 = f64::from_bits(0x4018_0000_0000_0000); // 6.0 (`g_as64caa0`)
pub(super) const AS_SMOOTH_BASE: f64 = f64::from_bits(0x3fc9_9999_a000_0000); // `g_as64ca98` (0.2_f32 as f64)
const AS_RAIL_VEL_SCALE: f32 = f32::from_bits(0x4190_0000); // 18.0f (`g_as64ca90`)
const LC_MAX_LAUNCH_SPEED: f64 = f64::from_bits(0x4032_0000_0000_0000); // 18.0 (`g_lc64ca88`)
const AD_MAX_TARGET_SPEED: f64 = f64::from_bits(0x403e_0000_0000_0000); // 30.0 (`g_ad64d0c0`)
const AD_NEG_HALF: f64 = f64::from_bits(0xbfe0_0000_0000_0000); // -0.5 (`g_ad64b6b8`)

/// Deviation DEV-027: switch traffic from AI rails to full physics at 150 m (matching the
/// streamer horizon instead of retail 80 m) and park back onto rails at 170 m (preserving the
/// 20 m hysteresis band and 300 m forced-park ceiling).
const TRAFFIC_PHYSICS_ENTER_DIST: f64 = 150.0;
const TRAFFIC_PHYSICS_LEAVE_DIST: f64 = 170.0;

/// Returns `true` when the player truck is closer than `150.0` m to `vehicle` (`DEV-027`;
/// retail `Fx_NearTruck`, `src/truck/effects.cpp:476`, used `80.0` m).
#[must_use]
pub fn fx_near_truck<H: AiDriverHost>(
    core: &TruckCore,
    vehicle: AiVehicleId,
    driver_host: &H,
) -> bool {
    let (Some(pv), Some(vi)) = (
        driver_host
            .player_vehicle_id(core)
            .and_then(|id| driver_host.vehicle_info(core, id)),
        driver_host.vehicle_info(core, vehicle),
    ) else {
        return false;
    };
    let a = body_active_matrix(core, pv.body);
    let b = body_active_matrix(core, vi.body);
    let d = Vec3::new(
        (f64::from(a.m[9]) - f64::from(b.m[9])) as f32,
        (f64::from(a.m[10]) - f64::from(b.m[10])) as f32,
        (f64::from(a.m[11]) - f64::from(b.m[11])) as f32,
    );
    lt_or_unordered(d.length(), TRAFFIC_PHYSICS_ENTER_DIST)
}

/// Returns `true` when `vehicle` should be parked onto rails (`Effect_TooFar4cee70`,
/// `src/truck/effects.cpp:2400`), using `170.0` m leave distance (`DEV-027`; retail `100.0` m)
/// and preserving the 300m hitched scenario convoy tractor rule.
#[must_use]
pub fn effect_too_far<H: AiDriverHost>(
    core: &TruckCore,
    ai: &AiWorld,
    vehicle: AiVehicleId,
    driver_host: &H,
) -> bool {
    let (Some(pv), Some(vi)) = (
        driver_host
            .player_vehicle_id(core)
            .and_then(|id| driver_host.vehicle_info(core, id)),
        driver_host.vehicle_info(core, vehicle),
    ) else {
        return false;
    };
    let a = body_active_matrix(core, pv.body);
    let b = body_active_matrix(core, vi.body);
    let d = Vec3::new(
        (f64::from(a.m[9]) - f64::from(b.m[9])) as f32,
        (f64::from(a.m[10]) - f64::from(b.m[10])) as f32,
        (f64::from(a.m[11]) - f64::from(b.m[11])) as f32,
    );
    let len = d.length();
    if len > 300.0 {
        return true;
    }
    // Keep hitched scenario AI convoy tractors (is_tractor && has_trailer && kind == 8)
    // in live physics out to 300m so parking never strands their trailer.
    if vi.is_tractor
        && vi.has_trailer
        && let Some(pl) = vi.player
        && ai.player_kind(pl) == 8
    {
        return false;
    }
    if lt_or_unordered(len, TRAFFIC_PHYSICS_LEAVE_DIST) {
        return false;
    }
    let Some(cab) = vi.cab.and_then(|c| core.cabs.get(c)) else {
        return true;
    };
    let sp = cab.ai_driver.lat_offset_16568.abs();
    if sp > 0.5 {
        return false;
    }
    if ((cab.ai_driver.flags_16496 as u8) & 2) != 0 {
        return false;
    }
    true
}

/// Returns `true` when any police cruiser (`kind == 5`) or copter-attached vehicle
/// is within `200.0` of `pos` (`Fx_VehicleNear`, `src/truck/effects.cpp:3165`).
#[must_use]
pub fn fx_vehicle_near<H: AiDriverHost>(
    core: &TruckCore,
    ai: &AiWorld,
    pos: Vec3,
    driver_host: &H,
) -> bool {
    for vid in driver_host.iter_active_vehicles(core) {
        let Some(vi) = driver_host.vehicle_info(core, vid) else {
            continue;
        };
        let m = body_active_matrix(core, vi.body);
        let d = Vec3::new(
            (f64::from(pos.x) - f64::from(m.m[9])) as f32,
            (f64::from(pos.y) - f64::from(m.m[10])) as f32,
            (f64::from(pos.z) - f64::from(m.m[11])) as f32,
        );
        if le_or_unordered(d.length(), 200.0) {
            if vi.copter.is_some() {
                return true;
            }
            if let Some(pl) = vi.player
                && ai.player_kind(pl) == 5
            {
                return true;
            }
        }
    }
    false
}

/// Parks a vehicle onto AI rails (`Fx_ParkVehicle`, `src/truck/effects.cpp:3106`).
pub fn fx_park_vehicle<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    player: Option<PlayerId>,
    flags: &mut u32,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) {
    driver_host.set_vehicle_in_mode(core, vehicle, 2);
    let Some(mut vi) = driver_host.vehicle_info(core, vehicle) else {
        return;
    };
    if let Some(body) = core.fleet.get_mut(vi.body) {
        body.item.flags_1196 &= !1u32;
        body.move_mode = 0;
    }
    let mat = body_active_matrix(core, vi.body);
    vi.sync.mat_20640 = mat;
    let m = &mat.m;
    let a = f64::from(vi.anchor_offset_21040.x);
    let b = f64::from(vi.anchor_offset_21040.y);
    let c = f64::from(vi.anchor_offset_21040.z);
    vi.sync.mat_20640.m[9] = ((f64::from(m[3]) * b + f64::from(m[6]) * c)
        + a * f64::from(m[0])
        + f64::from(m[9])) as f32;
    vi.sync.mat_20640.m[10] = ((f64::from(m[4]) * b + f64::from(m[1]) * a)
        + f64::from(m[7]) * c
        + f64::from(m[10])) as f32;
    vi.sync.mat_20640.m[11] = ((f64::from(m[5]) * b + f64::from(m[2]) * a)
        + f64::from(m[8]) * c
        + f64::from(m[11])) as f32;
    driver_host.update_vehicle_sync(core, vehicle, vi.sync);

    *flags &= !1u32;
    if let Some(pl) = player {
        ai.player_set_flags(pl, *flags, ai_host);
    }
}

/// Launches a vehicle into live physics along its road tangent (`Car_Launch`,
/// `src/truck/effects.cpp:6863`), syncing velocity and zero spin into `MoverFleet`,
/// `CopterManager`, and `CabFleet` (matching vcalls 36/37 and `Mode3976_Set(b, 3)`).
#[allow(clippy::too_many_arguments)]
pub fn car_launch<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    player: Option<PlayerId>,
    flags: &mut u32,
    mark: bool,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) {
    let Some(vi) = driver_host.vehicle_info(core, vehicle) else {
        return;
    };
    let mut dir = AXIS_Y;
    let mut speed = f64::from(vi.launch_speed_20964);
    if let Some(pl) = player {
        speed = ai.player_rail_speed(pl);
        let pos = ai.player_position(pl, ai_host);
        dir = v3(ai.road_tangent_f32(pos, ai_host));
        if mark {
            *flags |= 1;
            ai.player_set_flags(pl, *flags, ai_host);
        }
    }
    if speed > LC_MAX_LAUNCH_SPEED {
        speed = LC_MAX_LAUNCH_SPEED;
    }
    let u = dir.normalized();
    let v = Vec3::new(
        (speed * f64::from(u.x)) as f32,
        (speed * f64::from(u.y)) as f32,
        (speed * f64::from(u.z)) as f32,
    );

    // Vcall 36 (`Car_NamePart`): fleet velocity + optional copter velocity + cab velocity (`Body_SetPosition`).
    core.fleet
        .set_velocity(vi.body, arr3(v), "Car_Launch", driver_host);
    if let Some(cid) = vi.copter
        && let Some(copter) = core.copters.get_mut(cid)
    {
        copter.vel = v;
    }
    if let Some(cab_id) = vi.cab {
        core.cabs.set_position(cab_id, v, driver_host);
    }

    // Vcall 37 (`Car_Set54c9d0`): fleet zero spin + optional copter ang_vel + cab world spin (`Body_SetVelocity`).
    core.fleet
        .set_spin(vi.body, arr3(ZERO_VEC), "Car_Launch", driver_host);
    let (local_spin, world_spin) = core.fleet.get(vi.body).map_or((ZERO_VEC, ZERO_VEC), |b| {
        (v3(b.item.local_spin), v3(b.item.world_spin))
    });
    if let Some(cid) = vi.copter
        && let Some(copter) = core.copters.get_mut(cid)
    {
        copter.ang_vel = local_spin;
    }
    if let Some(cab_id) = vi.cab {
        core.cabs.set_velocity(cab_id, world_spin);
    }

    driver_host.set_vehicle_in_mode(core, vehicle, 1);
    // Exact `Mode3976_Set(b, 3)` semantics (`moving_bodies.cpp:320-326`): clears `pending_move_mode = 0`.
    if let Some(body) = core.fleet.get_mut(vi.body) {
        body.pending_move_mode = 0;
    }
}

/// Attaches a cab/AI controller to a vehicle (`Fx_AttachVehicle`, `src/truck/effects.cpp:3126`).
pub fn fx_attach_vehicle<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    cab_id: CabId,
    player: Option<PlayerId>,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) {
    let mut active = true;
    let mut f = 0u32;
    if let Some(pl) = player {
        f = ai.player_flags(pl);
        let kind = ai.player_kind(pl);
        if let Ok(vid) = TruckCarId::try_from(vehicle)
            && let Some(v) = core.vehicles.get_mut(vid)
        {
            v.cop_kind_21880 = kind;
        }
        if kind == 1 {
            ai.player_set_flags(pl, f | 1, ai_host);
        } else {
            active = false;
            if let Some(cab) = core.cabs.get_mut(cab_id) {
                cab.ai_driver.aggressive_16504 = i32::from(kind == 7 || kind == 8);
            }
        }
    }
    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.engine.starter_req_10108 = 1;
    }
    if active {
        if let Some(mut vi) = driver_host.vehicle_info(core, vehicle) {
            vi.sync.warn_cnt_20944 = 0;
            driver_host.update_vehicle_sync(core, vehicle, vi.sync);
        }
        let fuel_drain = i32::from(!core.ai_drivers.net_game_1316);
        if let Some(cab) = core.cabs.get_mut(cab_id) {
            cab.engine.is_player_10048 = 1;
            cab.engine.fuel_drain_on_10080 = fuel_drain;
        }
        core.ai_drivers.last_attach_car_696340 = Some(vehicle);
        car_launch(
            core,
            ai,
            vehicle,
            player,
            &mut f,
            false,
            ai_host,
            driver_host,
        );
    } else {
        if let Some(cab) = core.cabs.get_mut(cab_id) {
            cab.engine.is_player_10048 = 0;
            cab.engine.fuel_drain_on_10080 = 0;
        }
        if core.ai_drivers.follow_flag_696328 {
            car_launch(
                core,
                ai,
                vehicle,
                player,
                &mut f,
                false,
                ai_host,
                driver_host,
            );
            if player.is_some() && player == core.ai_drivers.follow_player_6962cc {
                core.ai_drivers.last_attach_car_696340 = Some(vehicle);
            }
        } else {
            fx_park_vehicle(core, ai, vehicle, player, &mut f, ai_host, driver_host);
        }
    }
    let now = driver_host.timer_now();
    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.ai_driver.last_hit_16544 = now;
    }
}

// ---------------------------------------------------------------------------
// AI Car Frame, AI Driver Step, and AI Car Target Speed (Task Group 3.3)
// ---------------------------------------------------------------------------

/// Per-frame AI vehicle orchestration: day/night lamps, park/launch thresholds,
/// smoothed rail matrix, light update, and event-29 speed-cap consumption
/// (`Ai_CarFrame`, `src/truck/effects.cpp:9793`).
pub fn ai_car_frame<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    flags: &mut u32,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) -> bool {
    let Some(vi) = driver_host.vehicle_info(core, vehicle) else {
        return false;
    };
    if let Some(pl) = vi.player {
        *flags = ai.player_flags(pl);
    }
    if driver_host.player_vehicle_id(core) == Some(vehicle) {
        return true;
    }
    if let Some(pl) = vi.player
        && (*flags & 4) == 0
        && !ai.player_has_waypoints(pl)
    {
        driver_host.on_log_frame("ai_no_waypoints");
    }

    let tod = core.weather.active_hour();
    let pl_stopped = vi.player.is_some_and(|pl| (ai.player_flags(pl) & 4) != 0);
    let mut sync = vi.sync;
    sync.flags_20920 = i32::from((tod > AS_NIGHT_START || tod < AS_NIGHT_END) && !pl_stopped);
    driver_host.update_vehicle_sync(core, vehicle, sync);

    if (*flags & 1) != 0 {
        if effect_too_far(core, ai, vehicle, driver_host) {
            fx_park_vehicle(core, ai, vehicle, vi.player, flags, ai_host, driver_host);
        }
    } else if fx_near_truck(core, vehicle, driver_host) {
        car_launch(
            core,
            ai,
            vehicle,
            vi.player,
            flags,
            true,
            ai_host,
            driver_host,
        );
    }

    if let Some(cab) = vi.cab.and_then(|c| core.cabs.get_mut(c)) {
        cab.ai_driver.aggressive_16504 = if (*flags & 0x80) != 0 { 0 } else { 1 };
    }

    if (*flags & 1) == 0
        && let Some(pl) = vi.player
    {
        let pid = ai.player_position(pl, ai_host);
        let width = ai.road_get_parameters(pid, ai_host).width;
        let lvl = vi.cab.map_or(0, |c| {
            cab_level_for_height(core, ai, c, pl, width * LR_HALF)
        });
        let orient = Mat3x4 {
            m: ai.player_orientation_smoothed_f32(Some(pl), false, pid, ai_host),
        };
        let inv = orient.inverse();
        let cur_sync = driver_host
            .vehicle_info(core, vehicle)
            .map_or(sync, |info| info.sync);
        let r = &inv.m;
        let hx = f64::from(r[6]) * f64::from(cur_sync.mat_20640.m[11])
            + f64::from(r[3]) * f64::from(cur_sync.mat_20640.m[10])
            + f64::from(r[0]) * f64::from(cur_sync.mat_20640.m[9])
            + f64::from(r[9]);
        let frame_dt = driver_host.main_view_dt();
        let f = (AS_SMOOTH_BASE.ln() * frame_dt * LR_TEN).exp();
        let lane_step = vi
            .cab
            .and_then(|c| core.cabs.get(c))
            .map_or(3.5, |c| c.ai_driver.lane_step_16552);
        let val = (f64::from(lvl) + LR_HALF) * lane_step * (1.0 - f) + hx * f;
        let lat_v = Vec3::new(
            (val * f64::from(AXIS_X.x)) as f32,
            (val * f64::from(AXIS_X.y)) as f32,
            (val * f64::from(AXIS_X.z)) as f32,
        );
        let mut next_sync = cur_sync;
        next_sync.mat_20640 = Mat3x4::translation(lat_v).mul_mat(&orient);
        let tn = v3(ai.road_tangent_f32(pid, ai_host)).normalized();
        next_sync.rail_vel_20688 = Vec3::new(
            (f64::from(tn.x) * f64::from(AS_RAIL_VEL_SCALE)) as f32,
            (f64::from(tn.y) * f64::from(AS_RAIL_VEL_SCALE)) as f32,
            (f64::from(tn.z) * f64::from(AS_RAIL_VEL_SCALE)) as f32,
        );
        next_sync.cam_eye_20712 = ZERO_VEC;
        driver_host.update_vehicle_sync(core, vehicle, next_sync);
        ai.player_set_road_slot(pl, lvl, ai_host);
    }

    let pos_mat = body_active_matrix(core, vi.body);
    let pos = Vec3::new(pos_mat.m[9], pos_mat.m[10], pos_mat.m[11]);
    let host_node = core
        .fleet
        .get(vi.body)
        .map_or(HostNodeHandle::NULL, |b| b.item.host_node);
    let light_root = if host_node.is_null() {
        HostNodeHandle::NULL
    } else {
        driver_host.node_root(host_node)
    };
    let (traffic_light_state_36, world_events) = driver_host.query_world_events(light_root, pos);
    for ev in world_events {
        match ev.a {
            3264 => {
                if let Some(pl) = vi.player {
                    ai.player_set_flag_20000(pl, ai_host);
                }
            }
            16 => {
                if ev.has_data {
                    let mut lim = ev.data[0];
                    if let Some(human_pl) = player_vehicle_player(core, driver_host)
                        && let Some(slots) = ai.player_get_state(human_pl)
                        && (slots[18].d8.to_bits() as u32) != 0
                    {
                        lim -= 1.0_f32;
                    }
                    let z = body_active_matrix(core, vi.body).m[11];
                    if z < lim
                        && let Some(pl) = vi.player
                    {
                        ai.player_set_flag_20000(pl, ai_host);
                    }
                }
            }
            29 => {
                let Some(tl_state) = traffic_light_state_36 else {
                    continue;
                };
                if let Some(pl) = vi.player
                    && ai.player_kind(pl) == 5
                    && vi.sync.cop_shot_21924 != 0
                {
                    continue;
                }
                let k = ev.b;
                let mut flag = if (k % 10) != 0 {
                    tl_state ^ 1
                } else {
                    tl_state
                };
                match k / 10 {
                    1 | 3 => flag ^= 1,
                    4 => flag = 1,
                    _ => {}
                }
                let mut side = 100.0_f32;
                if ev.has_data {
                    let pl = ev.data;
                    let m = body_active_matrix(core, vi.body).m;
                    let x = m[9];
                    let y = m[10];
                    let z = m[11];
                    side = (f64::from(z) * f64::from(pl[2])
                        + f64::from(y) * f64::from(pl[1])
                        + f64::from(x) * f64::from(pl[0])
                        + f64::from(pl[3])) as f32;
                    let ahead = if side < 0.0_f32 {
                        let a = f64::from(AXIS_Y.z) * f64::from(m[6])
                            + f64::from(AXIS_Y.y) * f64::from(m[3])
                            + f64::from(AXIS_Y.x) * f64::from(m[0]);
                        let b = f64::from(AXIS_Y.z) * f64::from(m[7])
                            + f64::from(AXIS_Y.y) * f64::from(m[4])
                            + f64::from(AXIS_Y.x) * f64::from(m[1]);
                        let cc = f64::from(AXIS_Y.z) * f64::from(m[8])
                            + f64::from(AXIS_Y.y) * f64::from(m[5])
                            + f64::from(AXIS_Y.x) * f64::from(m[2]);
                        a * f64::from(pl[0]) + b * f64::from(pl[1]) + cc * f64::from(pl[2]) > 0.0
                    } else {
                        false
                    };
                    side = if ahead { side.abs() } else { -side.abs() };
                }
                driver_host.vehicle_push_event29(core, vehicle, flag, side);
            }
            _ => {}
        }
    }

    if let Some(cab) = vi.cab.and_then(|c| core.cabs.get_mut(c)) {
        cab.ai_driver.room_left_16560 = -1.0;
    }
    if let Some(cap_v) = driver_host.vehicle_consume_event29(core, vehicle)
        && let Some(cab) = vi.cab.and_then(|c| core.cabs.get_mut(c))
    {
        cab.ai_driver.room_left_16560 = f64::from(cap_v);
    }
    if (*flags & 1) == 0
        && let Some(pl) = vi.player
    {
        let t = vi
            .cab
            .and_then(|c| core.cabs.get(c))
            .map_or(-1.0, |c| c.ai_driver.room_left_16560);
        ai.player_set_976(pl, le_or_unordered(t, 0.0), t, ai_host);
    }
    true
}

/// Steps the AI driver controller for `vehicle` (`Ai_DriverStep`, `src/truck/effects.cpp:9952`).
pub fn ai_driver_step<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) {
    driver_host.on_trace("ai_driver_enter");
    let Some(vi) = driver_host.vehicle_info(core, vehicle) else {
        return;
    };
    let Some(cab_id) = vi.cab else {
        return;
    };
    let demo_race_bypass =
        core.ai_drivers.net_game_1316 && core.ai_drivers.display_race_mode_384 == 2;
    let mut pid = PositionId::nowhere();
    if !demo_race_bypass && let Some(pl) = vi.player {
        pid = ai.player_position(pl, ai_host);
    }

    // Human player's own vehicle (when not under AI takeover): measure lateral road margin only.
    if driver_host.player_vehicle_id(core) == Some(vehicle) && !core.ai_drivers.follow_flag_696328 {
        let now_i = driver_host.tsc_now_ms() as i32;
        core.ai_drivers.clock_start_6962c0 = now_i;
        core.ai_drivers.clock_end_6962c4 = driver_host.tsc_now_ms() as i32;
        if demo_race_bypass {
            core.ai_drivers.player_lat_margin_696348 = 10.0;
        } else if let Some(cab) = core.cabs.get(cab_id) {
            let lat_info = road_lateral_offset(
                ai,
                pid,
                &cab.pose.mat16,
                cab.ai_driver.reverse_lane_16500 != 0,
                ai_host,
            );
            core.ai_drivers.player_lat_margin_696348 =
                lat_info.lat.abs() - (lat_info.half_width + lat_info.v24);
        }
        driver_host.on_trace("ai_driver_player");
        core.cabs.take_mode(
            cab_id,
            &core.catalog,
            &mut core.histories,
            &core.startup,
            driver_host,
        );
        driver_host.on_trace("ai_driver_exit");
        return;
    }

    core.ai_drivers.clock_start_6962c0 = driver_host.tsc_now_ms() as i32;
    let Some(pl) = vi.player else {
        core.ai_drivers.clock_end_6962c4 = driver_host.tsc_now_ms() as i32;
        core.cabs.take_mode(
            cab_id,
            &core.catalog,
            &mut core.histories,
            &core.startup,
            driver_host,
        );
        return;
    };
    if (ai.player_flags(pl) & 4) != 0 {
        if let Some(cab) = core.cabs.get_mut(cab_id) {
            cab.engine.pedal_brake_10000 = 1.0;
            cab.engine.manual_throttle_9996 = 0.0;
            cab.engine.cruise_target_10012 = 0.0;
        }
        core.ai_drivers.clock_end_6962c4 = driver_host.tsc_now_ms() as i32;
        driver_host.on_trace("ai_driver_stopped");
        core.cabs.take_mode(
            cab_id,
            &core.catalog,
            &mut core.histories,
            &core.startup,
            driver_host,
        );
        driver_host.on_trace("ai_driver_exit");
        return;
    }

    let pl_vid = ai.player_vehicle_id(pl);
    if vi.resource_id != pl_vid {
        driver_host.on_fatal(&format!(
            "Ai_DriverStep vehicle ID mismatch: body_id={} player_vehicle_id={pl_vid}",
            vi.resource_id
        ));
    }

    let mut target = AD_MAX_TARGET_SPEED;
    let grip = f64::from(core.cabs.wheels_min_grip(cab_id));
    let throttle_cap = core.cabs.calc_throttle_cap(cab_id, &core.catalog);
    let Some((rev_lane, mat16)) = core
        .cabs
        .get(cab_id)
        .map(|c| (c.ai_driver.reverse_lane_16500 != 0, c.pose.mat16))
    else {
        return;
    };

    let bbox_y =
        car_type_record(&core.catalog, vi.car_type).map_or(0.0, |r| f64::from(r.bbox_size[1]));
    let k = bbox_y * if rev_lane { AD_NEG_HALF } else { LR_HALF };
    let mut kd = k;
    let ax = (k * f64::from(AXIS_Y.x)) as f32;
    let ay = (k * f64::from(AXIS_Y.y)) as f32;
    let off = vi.anchor_offset_21040;
    let tr = Vec3::new(
        (f64::from(off.x) + f64::from(ax)) as f32,
        (f64::from(ay) + f64::from(off.y)) as f32,
        (k * f64::from(AXIS_Y.z) + f64::from(off.z)) as f32,
    );
    let look = Mat3x4::translation(tr).mul_mat(&mat16);
    pid = ai.advance_player_position(pl, pid, &mut kd, false, ai_host);

    let lat_info = road_lateral_offset(ai, pid, &look, rev_lane, ai_host);
    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.ai_driver.lat_offset_16568 = lat_info.lat;
    }
    let (dir, slope_v332) = effect_direction(ai, pid, rev_lane, ai_host);
    let lvl = cab_level_for_height(core, ai, cab_id, pl, lat_info.half_width);
    let sw = fx_swing_step(
        core,
        ai,
        vehicle,
        cab_id,
        lvl * 2,
        lat_info.half_width,
        lat_info.v24,
        lat_info.flags,
        lat_info.lat as f32,
        ai_host,
        driver_host,
    );
    let aggressive = core
        .cabs
        .get(cab_id)
        .is_some_and(|c| c.ai_driver.aggressive_16504 != 0);
    if sw > 0.0 && AD_MAX_TARGET_SPEED > sw && aggressive {
        target = sw;
    }
    let lane_slot = core
        .cabs
        .get(cab_id)
        .map_or(0, |c| c.ai_driver.lane_slot_16476);
    ai.player_set_road_slot(pl, (f64::from(lane_slot) * LR_HALF) as i32, ai_host);
    let turn_rate = fx_turn_rate(ai, pid, 15.0, pl, rev_lane, ai_host);

    let Some(cab) = core.cabs.get_mut(cab_id) else {
        return;
    };
    let old_lat = cab.ai_driver.lat_offset_16568;
    cab.ai_driver.lat_offset_16568 +=
        f64::from(cab.ai_driver.lane_slot_16476 + 1) * cab.ai_driver.lane_step_16552 * LR_HALF;
    let new_lat = cab.ai_driver.lat_offset_16568;
    let flag_10060 = cab.engine.flag_10060;
    let speed_13100 = cab.snap.saved_proj_speed_13100;
    let best_gear = if flag_10060 == 0 && speed_13100 >= 10.0 {
        f64::from(core.cabs.best_gear_now(cab_id, &core.catalog))
    } else {
        0.0
    };

    let frame_dt = driver_host.main_view_dt();
    let Some(cab) = core.cabs.get(cab_id) else {
        return;
    };
    let dinp = AiDriverStepInput {
        mat16: cab.pose.mat16,
        ahead_axis: arr3(AXIS_Y),
        up_axis: arr3(AXIS_Z),
        dir: arr3(dir),
        player_flags: ai.player_flags(pl),
        frame_dt,
        hw: lat_info.half_width,
        v24: lat_info.v24,
        old_lat,
        lat_16568: new_lat,
        lane_step_16552: cab.ai_driver.lane_step_16552,
        room_left_16560: cab.ai_driver.room_left_16560,
        turn_rate,
        grip,
        throttle_cap,
        speed_13100,
        speed_signed_13104: cab.snap.saved_fwd_speed_13104,
        flag_10060,
        best_gear_speed: best_gear,
        wheel_arm_0: arr3(cab.snap.saved_mass_hubs_13252[0]),
        wheel_arm_2: arr3(cab.snap.saved_mass_hubs_13252[2]),
        flags_16496: cab.ai_driver.flags_16496,
        i15320: cab.snap.saved_gear_15320,
        prev_state_16492: cab.ai_driver.state_16492,
        prev_s10054: cab.engine.gear_req_10054,
        prev_d16456: cab.ai_driver.heading_lat_16456,
        prev_stuck_flag_16428: cab.ai_driver.stuck_flag_16428,
        prev_stuck_timer_16440: cab.ai_driver.stuck_timer_16440,
        prev_brake_mask_16488: cab.ai_driver.brake_mask_16488 as i32,
        prev_throttle_9996: cab.engine.manual_throttle_9996,
        prev_brake_10000: cab.engine.pedal_brake_10000,
        prev_steer_10012: cab.engine.cruise_target_10012,
    };

    let dout = ai_driver_step_compute(&dinp, |side| {
        ai_look_ahead(core, cab_id, vi.body, side, driver_host)
    });

    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.ai_driver.fw_16464 = dout.fw_16464;
        cab.ai_driver.state_16492 = dout.state_16492;
        cab.engine.gear_req_10054 = dout.s10054;
        cab.ai_driver.heading_lat_16456 = dout.d16456;
        cab.ai_driver.stuck_flag_16428 = dout.stuck_flag_16428;
        cab.ai_driver.stuck_timer_16440 = dout.stuck_timer_16440;
        cab.ai_driver.brake_mask_16488 = dout.brake_mask_16488 as u32;
        cab.ai_driver.room_left_16560 = dout.room_left_16560;
        cab.engine.manual_throttle_9996 = dout.throttle_9996;
        cab.engine.pedal_brake_10000 = dout.brake_10000;
        cab.engine.cruise_target_10012 = dout.steer_10012;
    }

    if dout.call_throttle_brake {
        let human_pl = player_vehicle_player(core, driver_host);
        ai_throttle_brake(
            core, ai, cab_id, pl, human_pl, target, dout.sa, slope_v332, ai_host,
        );
    }

    core.ai_drivers.clock_end_6962c4 = driver_host.tsc_now_ms() as i32;
    driver_host.on_trace("ai_driver_done");
    core.cabs.take_mode(
        cab_id,
        &core.catalog,
        &mut core.histories,
        &core.startup,
        driver_host,
    );
    driver_host.on_trace("ai_driver_exit");
}

/// Computes the target speed for an AI vehicle identified by world resource ID
/// (`Ai_CarTargetSpeed`, `src/truck/effects.cpp:10100`), returning `(speed, updated_lane_step)`
/// so callers holding `&TruckCore` can apply `lane_step_16552` immediately after return.
pub fn ai_car_target_speed_with_step<H: AiDriverHost>(
    core: &TruckCore,
    ai: &mut AiWorld,
    resource_id: i32,
    ai_host: &mut dyn AiHost,
    driver_host: &H,
) -> (f64, Option<(CabId, f64)>) {
    let Some(vehicle) = driver_host.vehicle_by_resource_id(core, resource_id) else {
        return (LR_NEG_ONE, None);
    };
    let Some(vi) = driver_host.vehicle_info(core, vehicle) else {
        return (LR_NEG_ONE, None);
    };
    let Some(pl) = vi.player else {
        return (LR_NEG_ONE, None);
    };
    let Some(cab_id) = vi.cab else {
        return (LR_NEG_ONE, None);
    };
    let Some((mut pedal, rev_lane, aggressive)) = core.cabs.get(cab_id).map(|c| {
        (
            c.ai_driver.room_left_16560,
            c.ai_driver.reverse_lane_16500 != 0,
            c.ai_driver.aggressive_16504,
        )
    }) else {
        return (LR_NEG_ONE, None);
    };
    let len = vi.sync.vel_20700.length();
    let mat = body_active_matrix(core, vi.body);
    let pid = ai.player_position(pl, ai_host);
    let lat_info = road_lateral_offset(ai, pid, &mat, false, ai_host);
    let mut target = AD_MAX_TARGET_SPEED;
    if (ai.player_flags(pl) & 0x800_0000) != 0 {
        return (0.0, None);
    }
    let (lvl, k) =
        cab_level_for_height_ro(core, ai, cab_id, pl, lat_info.half_width).unwrap_or((0, 3.5));
    let lvl2 = lvl << 1;
    let chosen = gear_choose(
        core,
        ai,
        vehicle,
        lvl2,
        lat_info.half_width,
        lat_info.v24,
        k,
        lat_info.flags,
        pedal,
        len,
        rev_lane,
        aggressive != 0,
        0,
        lvl2,
        lat_info.lat as f32,
        ai_host,
        driver_host,
    );
    if (ai.player_flags(pl) & 0x4000) == 0 {
        if chosen.follow_speed > 0.0 && chosen.follow_speed < AD_MAX_TARGET_SPEED && aggressive != 0
        {
            target = chosen.follow_speed;
        }
        if (chosen.flags & 8) != 0 {
            pedal = 9.0;
        }
    }
    let v40 = f64::from(chosen.chosen_slot + 1) * k * LR_HALF + lat_info.lat;
    let human_pl = player_vehicle_player(core, driver_host);
    let speed = ai_target_speed(
        ai,
        pl,
        human_pl,
        aggressive,
        target,
        0.0,
        1.0,
        v40,
        false,
        AD_MAX_TARGET_SPEED,
        pedal,
        ai_host,
    );
    (speed, Some((cab_id, k)))
}

/// Computes the target speed for an AI vehicle identified by world resource ID
/// (`Ai_CarTargetSpeed`, `src/truck/effects.cpp:10100`).
pub fn ai_car_target_speed<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    resource_id: i32,
    ai_host: &mut dyn AiHost,
    driver_host: &H,
) -> f64 {
    let (speed, updated_step) =
        ai_car_target_speed_with_step(core, ai, resource_id, ai_host, driver_host);
    if let Some((cab_id, step)) = updated_step
        && let Some(cab) = core.cabs.get_mut(cab_id)
    {
        cab.ai_driver.lane_step_16552 = step;
    }
    speed
}
