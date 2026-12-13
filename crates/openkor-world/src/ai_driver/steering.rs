use openkor_ai::host::AiHost;
use openkor_ai::ids::PlayerId;
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3, safe_sqrt};
use openkor_physics::ai_driver::{
    AiTargetSpeedPostInput, AiThrottleBrakeApplyInput, SteerFromSwingInput,
    ai_target_speed_post_road, ai_target_speed_pre_road, ai_throttle_brake_apply,
    ai_throttle_brake_up, car_set_steer_shown, fx_level_for_height, fx_steer_from_swing,
};
use openkor_road::PositionId;

use crate::cab::{AXIS_X, AXIS_Y, AXIS_Z};
use crate::host::SceneQueryKind;
use crate::ids::{CabId, MoverId};
use crate::truck_world::TruckCore;
use crate::{arr3, ge_or_unordered, le_or_unordered, lt_or_unordered, v3};

use super::{
    AiDriverHost, AiVehicleId, AiVehicleSync, GearBlockResult, GearChooseResult, LR_HALF,
    LR_NEG_ONE, LR_ONE, LR_TEN, RoadLateralInfo, RoadTurnAheadInfo, body_active_matrix, body_room,
    car_type_record, fx_even_step,
};

const LR_QUARTER: f64 = f64::from_bits(0x3fd0_0000_0000_0000); // 0.25 (`g_lr64b738`)
const LR_FOUR: f64 = f64::from_bits(0x4010_0000_0000_0000); // 4.0 (`g_lr64b7c0`)
const LR_SHARP_TURN: f64 = f64::from_bits(0x3f90_15bf_8d7c_b363); // `g_lr64ca50`

const OB_REACH_K: f32 = f32::from_bits(0x3dcc_cccd); // 0.1f (`g_ob64c970`)
const OB_REACH_BASE: f32 = f32::from_bits(0x4040_0000); // 3.0f (`g_ob64d2f8`)
const OB_CORNER_SCALE: f32 = f32::from_bits(0x3f99_999a); // 1.2f (`g_ob64c354`)
const OB_HALF_F32: f32 = f32::from_bits(0x3f00_0000); // 0.5f (`g_bm64c258`)
const OB_STATIC_NZ_MAX: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5 (`g_ob64b6e0`)
const OB_CLOSE_DIST: f64 = f64::from_bits(0x4000_0000_0000_0000); // 2.0 (`g_ob64b660`)
const OB_CLOSE_F32: f32 = f32::from_bits(0x4000_0000); // 2.0f (`g_ob64c40c`)
const OB_REL_VEL_MAX: f32 = f32::from_bits(0x3f80_0000); // 1.0f (`g_ob64c250`)

const GM_SLOPE_MAX: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2 (`g_gm64b840`)
const GM_RANGE_MAX: f64 = f64::from_bits(0x4062_c000_0000_0000); // 150.0 (`g_gm64b728`)
const GM_WAYPOINT_STEP: f64 = f64::from_bits(0x403e_0000_0000_0000); // 30.0 (`g_gm64d0c0`)
const GM_THR_VR_K: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1 (`g_gm64b5b8`)
const GM_THR_BASE: f64 = f64::from_bits(0x4024_0000_0000_0000); // 10.0 (`g_gm64b780`)
const GM_FOLLOW_WIN: f64 = f64::from_bits(0x4034_0000_0000_0000); // 20.0 (`g_gm64b6f0`)
const GM_OWN_SPEED_MIN: f64 = f64::from_bits(0x4008_0000_0000_0000); // 3.0 (`g_gm64b788`)
const GM_EXTRA_THR: f64 = f64::from_bits(0x4049_0000_0000_0000); // 50.0 (`g_gm64b938`)
const GM_FIVE: f64 = f64::from_bits(0x4014_0000_0000_0000); // 5.0 (`g_gm64b6d0`)
const GM_OTHER_SPEED_MIN: f32 = f32::from_bits(0x4040_0000); // 3.0f (`g_gm64d2f8`)
const GM_ONE_F32: f32 = f32::from_bits(0x3f80_0000); // 1.0f (`g_gm64c250`)

#[inline]
fn unpack_room_d24(kind: i32, param_a: u32, param_b: u32) -> f64 {
    if kind == 2 {
        f64::from_bits((u64::from(param_b) << 32) | u64::from(param_a))
    } else {
        0.0
    }
}

#[inline]
fn flat_road_dir(
    ai: &AiWorld,
    pos: PositionId,
    back: bool,
    ai_host: &mut dyn AiHost,
) -> (Vec3, Vec3) {
    let mut t = v3(ai.road_tangent_f32(pos, ai_host));
    if back {
        t = Vec3::new(-t.x, -t.y, -t.z);
    }
    let raw = t;
    t.z = 0.0;
    (t.normalized(), raw)
}

#[inline]
fn gm_place(sync: &AiVehicleSync, anchor: Vec3, own: bool) -> [f32; 3] {
    let m = &sync.mat_20640.m;
    let l = anchor;
    let x = f64::from(m[6]) * f64::from(l.z)
        + f64::from(m[3]) * f64::from(l.y)
        + f64::from(m[0]) * f64::from(l.x);
    let (y, z) = if own {
        (
            (f64::from(m[1]) * f64::from(l.x)
                + f64::from(m[7]) * f64::from(l.z)
                + f64::from(m[4]) * f64::from(l.y)) as f32,
            (f64::from(m[2]) * f64::from(l.x)
                + f64::from(m[8]) * f64::from(l.z)
                + f64::from(m[5]) * f64::from(l.y)) as f32,
        )
    } else {
        (
            (f64::from(m[7]) * f64::from(l.z)
                + f64::from(m[4]) * f64::from(l.y)
                + f64::from(m[1]) * f64::from(l.x)) as f32,
            (f64::from(m[8]) * f64::from(l.z)
                + f64::from(m[5]) * f64::from(l.y)
                + f64::from(m[2]) * f64::from(l.x)) as f32,
        )
    };
    [
        (x + f64::from(m[9])) as f32,
        (f64::from(y) + f64::from(m[10])) as f32,
        (f64::from(z) + f64::from(m[11])) as f32,
    ]
}

#[inline]
fn gs_free(mask: u32, slot: i32) -> bool {
    (mask & (3u32 << ((slot as u32) & 31))) == 0
}

#[inline]
fn ob_hit(flags: &mut i32, k: usize, dist: f64, reach: f64) {
    if dist < OB_CLOSE_DIST {
        *flags |= 8;
    }
    if ge_or_unordered(dist, reach) {
        return;
    }
    *flags |= 4;
    match k {
        0 => *flags |= 1,
        1 => *flags |= 16,
        _ => *flags |= 2,
    }
}

/// Flattened normalized road direction and slope angle (`Effect_Direction4cda20`,
/// `src/truck/effects.cpp:2382`).
pub fn effect_direction(
    ai: &AiWorld,
    pos: PositionId,
    negate: bool,
    ai_host: &mut dyn AiHost,
) -> (Vec3, f64) {
    let mut v = v3(ai.road_tangent_f32(pos, ai_host));
    if negate {
        v = Vec3::new(-v.x, -v.y, -v.z);
    }
    let slope_angle = f64::from(v.normalized().z).asin();
    v.z = 0.0;
    (v.normalized(), slope_angle)
}

/// Turn rate along a player's route over distance `d` (`Fx_TurnRate`,
/// `src/truck/effects.cpp:3193`).
pub fn fx_turn_rate(
    ai: &mut AiWorld,
    pos: PositionId,
    mut d: f64,
    player: PlayerId,
    back: bool,
    ai_host: &mut dyn AiHost,
) -> f64 {
    let orig = d;
    if back {
        d = -d;
    }
    let res = ai.advance_player_position(player, pos, &mut d, false, ai_host);
    let d2 = if back { -d } else { d };
    let mut diff = orig - d2;
    let (a, _) = effect_direction(ai, pos, back, ai_host);
    let (b, _) = effect_direction(ai, res, back, ai_host);
    let mut dot = (f64::from(b.z) * f64::from(a.z) + f64::from(b.y) * f64::from(a.y))
        + f64::from(b.x) * f64::from(a.x);
    if dot > 1.0 {
        dot = 1.0;
    } else if lt_or_unordered(dot, -1.0) {
        dot = -1.0;
    }
    let mut ang = dot.acos();
    let cx = f64::from(b.z) * f64::from(a.y) - f64::from(a.z) * f64::from(b.y);
    let cy = f64::from(a.z) * f64::from(b.x) - f64::from(b.z) * f64::from(a.x);
    let cz = f64::from(b.y) * f64::from(a.x) - f64::from(a.y) * f64::from(b.x);
    let t = (cz * f64::from(AXIS_Z.z) + cy * f64::from(AXIS_Z.y)) + cx * f64::from(AXIS_Z.x);
    if lt_or_unordered(t, 0.0) {
        ang = -ang;
    }
    if lt_or_unordered(diff, 0.1) {
        diff = 0.1;
    }
    ang / diff
}

/// Lateral offset of frame `mat` across the road at `pos`, plus road half-width,
/// scaled `d24 * 10.0`, and road flags (`Road_LateralOffset`, `src/truck/effects.cpp:9501`).
pub fn road_lateral_offset(
    ai: &AiWorld,
    pos: PositionId,
    mat: &Mat3x4,
    back: bool,
    ai_host: &mut dyn AiHost,
) -> RoadLateralInfo {
    let c = ai.road_coordinates_f32(pos, ai_host);
    let d = Vec3::new(
        (f64::from(mat.m[9]) - f64::from(c[0])) as f32,
        (f64::from(mat.m[10]) - f64::from(c[1])) as f32,
        0.0,
    );
    let (tg, _) = flat_road_dir(ai, pos, back, ai_host);
    let proj = f64::from(tg.y) * f64::from(d.y)
        + f64::from(tg.x) * f64::from(d.x)
        + f64::from(tg.z) * f64::from(d.z);
    let px = (f64::from(tg.x) * proj) as f32;
    let py = (f64::from(tg.y) * proj) as f32;
    let perp = Vec3::new(
        (f64::from(d.x) - f64::from(px)) as f32,
        (f64::from(d.y) - f64::from(py)) as f32,
        (f64::from(d.z) - f64::from(tg.z) * proj) as f32,
    );
    let mut lat = perp.length();
    let a = f64::from(tg.y) * f64::from(d.z) - f64::from(d.y) * f64::from(tg.z);
    let b = f64::from(d.x) * f64::from(tg.z) - f64::from(tg.x) * f64::from(d.z);
    let cc = f64::from(d.y) * f64::from(tg.x) - f64::from(tg.y) * f64::from(d.x);
    if cc * f64::from(AXIS_Z.z) + b * f64::from(AXIS_Z.y) + a * f64::from(AXIS_Z.x) < 0.0 {
        lat = -lat;
    }
    let rp = ai.road_get_parameters(pos, ai_host);
    let d24 = unpack_room_d24(rp.kind, rp.param_a, rp.param_b);
    RoadLateralInfo {
        lat,
        half_width: rp.width * LR_HALF,
        v24: d24 * LR_TEN,
        flags: rp.flags as i32,
    }
}

/// Curvature, climb slope, remaining distance, and flags (`1` sharp turn, `4` past half)
/// along `player`'s road ahead (`Road_TurnAhead`, `src/truck/effects.cpp:9579`).
pub fn road_turn_ahead(
    ai: &mut AiWorld,
    pos: PositionId,
    player: PlayerId,
    mut dist: f64,
    back: bool,
    ai_host: &mut dyn AiHost,
) -> RoadTurnAheadInfo {
    let mut quarter = dist * LR_QUARTER;
    let whole = dist;
    if back {
        dist = -dist;
        quarter = -quarter;
    }
    let (a, t0) = flat_road_dir(ai, pos, back, ai_host);
    let p1 = ai.advance_player_position(player, pos, &mut quarter, false, ai_host);
    let (b, t1) = flat_road_dir(ai, p1, back, ai_host);
    let mut c_ab = f64::from(b.y) * f64::from(a.y)
        + f64::from(b.x) * f64::from(a.x)
        + f64::from(b.z) * f64::from(a.z);
    let p2 = ai.advance_player_position(player, pos, &mut dist, false, ai_host);
    dist = dist.abs();
    let (c, _t2) = flat_road_dir(ai, p2, back, ai_host);
    let c_bc = f64::from(c.y) * f64::from(b.y)
        + f64::from(c.x) * f64::from(b.x)
        + f64::from(c.z) * f64::from(b.z);
    if c_ab.abs() * LR_FOUR < c_bc.abs() {
        c_ab = c_bc * LR_QUARTER;
    }
    if c_ab > LR_ONE {
        c_ab = 1.0;
    } else if c_ab < LR_NEG_ONE {
        c_ab = -1.0;
    }
    let mut ang = c_ab.acos();
    let x = f64::from(t1.z) * f64::from(t0.y) - f64::from(t1.y) * f64::from(t0.z);
    let y = f64::from(t1.x) * f64::from(t0.z) - f64::from(t1.z) * f64::from(t0.x);
    let z = f64::from(t1.y) * f64::from(t0.x) - f64::from(t0.y) * f64::from(t1.x);
    if z * f64::from(AXIS_Z.z) + y * f64::from(AXIS_Z.y) + x * f64::from(AXIS_Z.x) < 0.0 {
        ang = -ang;
    }
    let k = LR_FOUR / whole;
    let turn = k * ang;
    let n1 = t1.normalized();
    let n0 = t0.normalized();
    let slope = (f64::from(n1.z) - f64::from(n0.z)).asin() * k;
    let left = whole - dist;
    let mut flags = 0;
    if turn.abs() > LR_SHARP_TURN {
        flags = 1;
    }
    if dist > whole * LR_HALF {
        flags |= 4;
    }
    RoadTurnAheadInfo {
        turn,
        slope,
        left,
        flags,
    }
}

/// Shared lateral-offset road matrix (`Fx_LiftedMatrix`, `src/truck/effects.cpp:2606`).
/// Offsets by `(level + 0.5) * 3.5` along `AXIS_X` (`0x702640`).
pub fn fx_lifted_matrix(
    ai: &AiWorld,
    pos: PositionId,
    level: i32,
    ai_host: &mut dyn AiHost,
) -> Mat3x4 {
    let h = (f64::from(level) + 0.5) * 3.5;
    let v = Vec3::new(
        (f64::from(AXIS_X.x) * h) as f32,
        (f64::from(AXIS_X.y) * h) as f32,
        (f64::from(AXIS_X.z) * h) as f32,
    );
    let orient = Mat3x4 {
        m: ai.road_orientation_f32(pos, ai_host),
    };
    Mat3x4::translation(v).mul_mat(&orient)
}

/// Lifted road matrix for `player` (`Fx_VehicleMatrix`, `src/truck/effects.cpp:2621`).
pub fn fx_vehicle_matrix(
    core: &TruckCore,
    ai: &mut AiWorld,
    player: PlayerId,
    ai_host: &mut dyn AiHost,
) -> Mat3x4 {
    let pos = ai.player_position(player, ai_host);
    let level = if (ai.player_flags(player) & 0x4000) != 0 || core.ai_drivers.net_game_1316 {
        fx_even_step(ai.player_lane_index(player))
    } else {
        0
    };
    fx_lifted_matrix(ai, pos, level, ai_host)
}

/// Lifted road matrix for `player` computing lane level from road width when unfixed
/// (`Fx_VehicleMatrixAt`, `src/truck/effects.cpp:2632`).
pub fn fx_vehicle_matrix_at(
    core: &TruckCore,
    ai: &mut AiWorld,
    player: PlayerId,
    ai_host: &mut dyn AiHost,
) -> Mat3x4 {
    let pos = ai.player_position(player, ai_host);
    let width = ai.road_get_parameters(pos, ai_host).width;
    let level = if (ai.player_flags(player) & 0x4000) == 0 && !core.ai_drivers.net_game_1316 {
        let n = ((width * 0.5 + 1.75) * 0.2857142857142857) as i32;
        if n != 0 { n - 1 } else { 0 }
    } else {
        fx_even_step(ai.player_lane_index(player))
    };
    fx_lifted_matrix(ai, pos, level, ai_host)
}

/// Applies speed-damped shown steering deflection `cruise_target_10012`
/// (`Car_SetSteerShown`, `src/truck/effects.cpp:2560`).
pub fn cab_set_steer_shown(core: &mut TruckCore, cab_id: CabId, x: f64) {
    let Some(cab) = core.cabs.get(cab_id) else {
        return;
    };
    let flag_10060 = cab.engine.flag_10060;
    let speed_13100 = cab.snap.saved_proj_speed_13100;
    let speed_signed_13104 = cab.snap.saved_fwd_speed_13104;
    let best_gear = if flag_10060 == 0 && speed_13100 >= 10.0 {
        f64::from(core.cabs.best_gear_now(cab_id, &core.catalog))
    } else {
        0.0
    };
    let steer = car_set_steer_shown(x, flag_10060, speed_13100, speed_signed_13104, best_gear);
    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.engine.cruise_target_10012 = steer;
    }
}

/// Pure read-only computation for `cab_level_for_height`, returning `(level, new_lane_step)`.
pub(super) fn cab_level_for_height_ro(
    core: &TruckCore,
    ai: &mut AiWorld,
    cab_id: CabId,
    player: PlayerId,
    x: f64,
) -> Option<(i32, f64)> {
    let flags = ai.player_flags(player);
    let lane_idx = if (flags & 0x4000) != 0 {
        ai.player_lane_index(player)
    } else {
        0
    };
    let cab = core.cabs.get(cab_id)?;
    Some(fx_level_for_height(
        flags,
        lane_idx,
        x,
        cab.ai_driver.lane_step_16552,
        cab.ai_driver.max_lane_16508,
    ))
}

/// Computes lane level for road half-width `x` and updates `cab.ai_driver.lane_step_16552`
/// (`Fx_LevelForHeight`, `src/truck/effects.cpp:2648`).
pub fn cab_level_for_height(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    cab_id: CabId,
    player: PlayerId,
    x: f64,
) -> i32 {
    let Some((level, step)) = cab_level_for_height_ro(core, ai, cab_id, player, x) else {
        return 0;
    };
    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.ai_driver.lane_step_16552 = step;
    }
    level
}

/// Applies swing-derived shown steering (`Fx_SteerFromSwing`, `src/truck/effects.cpp:2684`).
pub fn cab_steer_from_swing(core: &mut TruckCore, cab_id: CabId, a: f64, b: f64, c: f64) {
    let Some(cab) = core.cabs.get(cab_id) else {
        return;
    };
    let flag_10060 = cab.engine.flag_10060;
    let speed_13100 = cab.snap.saved_proj_speed_13100;
    let best_gear = if flag_10060 == 0 && speed_13100 >= 10.0 {
        f64::from(core.cabs.best_gear_now(cab_id, &core.catalog))
    } else {
        0.0
    };
    let inp = SteerFromSwingInput {
        wheel_arm_0: arr3(cab.snap.saved_mass_hubs_13252[0]),
        wheel_arm_2: arr3(cab.snap.saved_mass_hubs_13252[2]),
        lane_step_16552: cab.ai_driver.lane_step_16552,
        flags_16496: cab.ai_driver.flags_16496 as u8,
        speed_13100,
        speed_signed_13104: cab.snap.saved_fwd_speed_13104,
        flag_10060,
        best_gear_speed: best_gear,
        turn_rate_a: a,
        lat_offset_b: b,
        heading_angle_c: c,
    };
    let steer = fx_steer_from_swing(&inp);
    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.engine.cruise_target_10012 = steer;
    }
}

/// Computes an AI player's target speed (`Ai_TargetSpeed`, `src/truck/effects.cpp:9634`).
#[allow(clippy::too_many_arguments)]
pub fn ai_target_speed(
    ai: &mut AiWorld,
    player: PlayerId,
    human_player: Option<PlayerId>,
    aggressive_16504: i32,
    speed: f64,
    v24: f64,
    v32: f64,
    v40: f64,
    back: bool,
    fallback: f64,
    v60: f64,
    ai_host: &mut dyn AiHost,
) -> f64 {
    let flags = ai.player_flags(player);
    let adv_delta = if (flags & 0x80) != 0 {
        let human_adv = human_player.map_or(0.0, |hp| ai.player_advance(hp));
        human_adv - ai.player_advance(player)
    } else {
        0.0
    };
    let (speed, fallback, lookahead) =
        ai_target_speed_pre_road(flags, aggressive_16504, speed, fallback, adv_delta);
    let pid = ai.player_position(player, ai_host);
    let turn_info = road_turn_ahead(ai, pid, player, lookahead, back, ai_host);
    let post = AiTargetSpeedPostInput {
        player_flags: ai.player_flags(player),
        f12: aggressive_16504,
        speed,
        fallback,
        v24,
        v32,
        v40,
        v60,
        road_r: turn_info.flags,
        road_turn: turn_info.turn,
        road_slope: turn_info.slope,
        road_left: turn_info.left,
    };
    ai_target_speed_post_road(&post)
}

/// Computes and writes throttle (`manual_throttle_9996`) and brake (`pedal_brake_10000`)
/// toward target speed (`Ai_ThrottleBrake`, `src/truck/effects.cpp:9686`).
#[allow(clippy::too_many_arguments)]
pub fn ai_throttle_brake(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    cab_id: CabId,
    player: PlayerId,
    human_player: Option<PlayerId>,
    v40: f64,
    v48: f64,
    v56: f64,
    ai_host: &mut dyn AiHost,
) {
    let grip = f64::from(core.cabs.wheels_min_grip(cab_id));
    let throttle_cap = core.cabs.calc_throttle_cap(cab_id, &core.catalog);
    let gear = f64::from(core.cabs.best_gear_now(cab_id, &core.catalog));
    let Some(cab) = core.cabs.get_mut(cab_id) else {
        return;
    };
    cab.engine.pedal_brake_10000 = 0.0;
    cab.engine.manual_throttle_9996 = 0.0;
    let up = ai_throttle_brake_up(&cab.pose.mat16, arr3(AXIS_Z));
    let aggressive = cab.ai_driver.aggressive_16504;
    let lat = cab.ai_driver.lat_offset_16568;
    let back = cab.ai_driver.reverse_lane_16500 != 0;
    let room_left = cab.ai_driver.room_left_16560;
    let speed_13100 = cab.snap.saved_proj_speed_13100;
    let steer_10012 = cab.engine.cruise_target_10012;
    let wheel_contact_any = cab.snap.saved_wheel_slip_13420[..4].iter().any(|&v| v != 0);

    let tgt = ai_target_speed(
        ai,
        player,
        human_player,
        aggressive,
        v40,
        v48,
        up,
        lat,
        back,
        gear,
        room_left,
        ai_host,
    );
    let (thr, brk) = ai_throttle_brake_apply(&AiThrottleBrakeApplyInput {
        target_speed: tgt,
        speed_13100,
        grip,
        throttle_cap,
        v56,
        steer_10012,
        wheel_contact_any,
    });
    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.engine.manual_throttle_9996 = thr;
        cab.engine.pedal_brake_10000 = brk;
    }
}

// ---------------------------------------------------------------------------
// Lane Blocking, Gear Choice, Swing Step, and Lookahead Obstacles (Task Group 3.1)
// ---------------------------------------------------------------------------

/// Computes the 9-slot lane-block bitmask for `vehicle` caused by neighbouring vehicles
/// ahead along its road (`Car_GearBlockMask`, `src/truck/effects.cpp:11427`).
#[allow(clippy::too_many_arguments)]
pub fn car_gear_block_mask<H: AiDriverHost>(
    core: &TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    own_speed: f64,
    rev: bool,
    fol: bool,
    half_width: f64,
    lane_step: f64,
    lat_f32: f32,
    ai_host: &mut dyn AiHost,
    driver_host: &H,
) -> GearBlockResult {
    let mut follow_speed = -1.0;
    let mut nearest_dist = 1000.0;
    let Some(me_info) = driver_host.vehicle_info(core, vehicle) else {
        return GearBlockResult {
            mask: 0,
            follow_speed,
            nearest_dist,
        };
    };
    let Some(me_pl) = me_info.player else {
        return GearBlockResult {
            mask: 0,
            follow_speed,
            nearest_dist,
        };
    };

    let mut mask = 0u32;
    let wc =
        car_type_record(&core.catalog, me_info.car_type).map_or(0.0, |r| f64::from(r.bbox_size[1]));
    let p0 = gm_place(&me_info.sync, me_info.anchor_offset_21040, true);
    let pc = ai.player_position(me_pl, ai_host);
    let mut d_dir = v3(ai.road_tangent_f32(pc, ai_host)).normalized();
    let vc = arr3(me_info.sync.vel_20700);
    if rev {
        d_dir = Vec3::new(-d_dir.x, -d_dir.y, -d_dir.z);
    }
    let d_arr = arr3(d_dir);
    let mut best = 1000.0;

    for other_id in driver_host.iter_active_vehicles(core) {
        if other_id == vehicle {
            continue;
        }
        let Some(o_info) = driver_host.vehicle_info(core, other_id) else {
            continue;
        };
        let (lo, wo) = car_type_record(&core.catalog, o_info.car_type).map_or((0.0, 0.0), |r| {
            (f64::from(r.bbox_size[0]), f64::from(r.bbox_size[1]))
        });
        let mut wsum = (wo + wc) * LR_HALF;
        let p_other = gm_place(&o_info.sync, o_info.anchor_offset_21040, false);
        let r_vec = [
            (f64::from(p_other[0]) - f64::from(p0[0])) as f32,
            (f64::from(p_other[1]) - f64::from(p0[1])) as f32,
            (f64::from(p_other[2]) - f64::from(p0[2])) as f32,
        ];
        let dist = v3(r_vec).length();
        if f64::from(r_vec[2]).abs() / dist > GM_SLOPE_MAX || dist > GM_RANGE_MAX {
            continue;
        }
        let vo = arr3(o_info.sync.vel_20700);
        let vr_vec = [
            (f64::from(vo[0]) - f64::from(vc[0])) as f32,
            (f64::from(vo[1]) - f64::from(vc[1])) as f32,
            (f64::from(vo[2]) - f64::from(vc[2])) as f32,
        ];
        let mut vr = v3(vr_vec).length();
        let mut dot = (f64::from(vo[1]) - f64::from(vc[1])) * f64::from(d_arr[1])
            + (f64::from(vo[0]) - f64::from(vc[0])) * f64::from(d_arr[0]);
        dot += (f64::from(vo[2]) - f64::from(vc[2])) * f64::from(d_arr[2]);
        if dot < 0.0 {
            vr = -vr;
        }
        let po = if !ai.player_has_waypoints(me_pl) {
            ai.find_position_on_trajectory(me_pl, p_other, ai_host)
        } else {
            let mut off = 30.0;
            let mut found;
            loop {
                let mut o1 = -off;
                let pm = ai.player_position(me_pl, ai_host);
                let pa = ai.advance_player_position(me_pl, pm, &mut o1, false, ai_host);
                let mut o2 = off;
                let pm2 = ai.player_position(me_pl, ai_host);
                let pb = ai.advance_player_position(me_pl, pm2, &mut o2, false, ai_host);
                found = ai.find_position_on_trajectory2(me_pl, p_other, pa, pb, ai_host);
                // Preserve exact retail side-effect calls (including diagnostics) without early break.
                let co = ai.road_coordinates_f32(found, ai_host);
                let cb = ai.road_coordinates_f32(pb, ai_host);
                let dl = [
                    (f64::from(cb[0]) - f64::from(co[0])) as f32,
                    (f64::from(cb[1]) - f64::from(co[1])) as f32,
                    (f64::from(cb[2]) - f64::from(co[2])) as f32,
                ];
                if ge_or_unordered(v3(dl).length(), f64::from(GM_ONE_F32)) {
                    let _ = ai.road_coordinates_f32(found, ai_host);
                    let _ = ai.road_coordinates_f32(pa, ai_host);
                }
                off += GM_WAYPOINT_STEP;
                if ge_or_unordered(off, GM_RANGE_MAX) {
                    break;
                }
            }
            found
        };

        let mut t_dir = v3(ai.road_tangent_f32(po, ai_host)).normalized();
        if f64::from(t_dir.x) * f64::from(d_arr[0])
            + f64::from(t_dir.y) * f64::from(d_arr[1])
            + f64::from(t_dir.z) * f64::from(d_arr[2])
            < 0.0
        {
            t_dir = Vec3::new(-t_dir.x, -t_dir.y, -t_dir.z);
        }
        let t_arr = arr3(t_dir);
        let q0 = ai.road_coordinates_f32(po, ai_host);
        let q = [
            (f64::from(p_other[0]) - f64::from(q0[0])) as f32,
            (f64::from(p_other[1]) - f64::from(q0[1])) as f32,
            (f64::from(p_other[2]) - f64::from(q0[2])) as f32,
        ];
        let proj = f64::from(q[1]) * f64::from(t_arr[1]) + f64::from(q[0]) * f64::from(t_arr[0]);
        let tx = (f64::from(t_arr[0]) * proj) as f32;
        let ty = (f64::from(t_arr[1]) * proj) as f32;
        let n_vec = [
            (f64::from(q[0]) - f64::from(tx)) as f32,
            (f64::from(q[1]) - f64::from(ty)) as f32,
            -(proj * f64::from(t_arr[2])) as f32,
        ];
        let mut lat = v3(n_vec).length();
        let cz = f64::from(q[1]) * f64::from(t_arr[0]) - f64::from(t_arr[1]) * f64::from(q[0]);
        let mut side =
            cz * f64::from(AXIS_Z.z) + f64::from(t_arr[2]) * f64::from(q[0]) * f64::from(AXIS_Z.y);
        side += -(f64::from(q[1]) * f64::from(t_arr[2])) * f64::from(AXIS_Z.x);
        if side > 0.0 {
            lat = -lat;
        }
        let mut thr = vr * vr * GM_THR_VR_K + wsum + GM_THR_BASE;
        if lat > 0.0 && lat < half_width && fol {
            let sp = v3(vo).length();
            let rd = f64::from(r_vec[0]) * f64::from(d_arr[0])
                + f64::from(d_arr[2]) * f64::from(r_vec[2])
                + f64::from(r_vec[1]) * f64::from(d_arr[1]);
            if sp > GM_FIVE && dist < best && dist > wsum && rd > 0.0 {
                best = dist;
                if dist < thr {
                    follow_speed = sp - GM_THR_BASE;
                } else if thr + GM_FOLLOW_WIN > dist {
                    follow_speed = sp;
                }
                if follow_speed < 0.0 {
                    follow_speed = 5.0;
                }
            }
        }
        let mut m_lim = if vr < 0.0 { vr + vr } else { 0.0 };
        wsum = -wsum;
        if m_lim < wsum {
            m_lim = wsum;
        }
        let rd = f64::from(r_vec[0]) * f64::from(d_arr[0])
            + f64::from(d_arr[2]) * f64::from(r_vec[2])
            + f64::from(r_vec[1]) * f64::from(d_arr[1]);
        if rd < m_lim {
            continue;
        }
        if vr > LR_ONE && own_speed > GM_OWN_SPEED_MIN {
            continue;
        }
        if lat_f32 > 0.0
            || (own_speed < GM_OWN_SPEED_MIN && v3(vo).length() > f64::from(GM_OTHER_SPEED_MIN))
        {
            thr += GM_EXTRA_THR;
        }
        if dist > thr {
            continue;
        }
        let mo = &o_info.sync.mat_20640.m;
        let a0 = f64::from(AXIS_Y.z) * f64::from(mo[6])
            + f64::from(AXIS_Y.y) * f64::from(mo[3])
            + f64::from(AXIS_Y.x) * f64::from(mo[0]);
        let a1 = f64::from(AXIS_Y.z) * f64::from(mo[7])
            + f64::from(AXIS_Y.y) * f64::from(mo[4])
            + f64::from(AXIS_Y.x) * f64::from(mo[1]);
        let a2 = f64::from(AXIS_Y.z) * f64::from(mo[8])
            + f64::from(AXIS_Y.y) * f64::from(mo[5])
            + f64::from(AXIS_Y.x) * f64::from(mo[2]);
        let cc =
            (a2 * f64::from(t_arr[2]) + a1 * f64::from(t_arr[1]) + a0 * f64::from(t_arr[0])).abs();
        let hk = lane_step * LR_HALF;
        let ext = (safe_sqrt(LR_ONE - cc * cc) * wo + cc * lo) / hk;
        let latg = lat / hk + LR_FOUR;
        let he = ext * LR_HALF;
        let mut lo_g = (latg - he) as i32;
        let mut hi_g = (he + latg) as i32;
        if hi_g < 0 || lo_g > 8 {
            continue;
        }
        if nearest_dist > dist {
            nearest_dist = dist;
        }
        if hi_g > 8 {
            hi_g = 8;
        }
        if lo_g < 0 {
            lo_g = 0;
        }
        for g in lo_g..=hi_g {
            mask |= 1u32 << (g as u32);
        }
    }

    GearBlockResult {
        mask,
        follow_speed,
        nearest_dist,
    }
}

/// Chooses the next lane/gear slot for an AI vehicle (`Gear_Choose`, `src/truck/effects.cpp:7335`).
#[allow(clippy::too_many_arguments)]
pub fn gear_choose<H: AiDriverHost>(
    core: &TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    g: i32,
    v: f64,
    win: f64,
    k: f64,
    shift: i32,
    pedal: f64,
    own_speed: f64,
    rev: bool,
    fol: bool,
    mut flags: u32,
    prev_slot: i32,
    lat_f32: f32,
    ai_host: &mut dyn AiHost,
    driver_host: &H,
) -> GearChooseResult {
    flags &= !8u32;
    let block = car_gear_block_mask(
        core,
        ai,
        vehicle,
        own_speed,
        rev,
        fol,
        v,
        k,
        lat_f32,
        ai_host,
        driver_host,
    );
    let mask = block.mask;
    let res = block.nearest_dist;
    let d = block.follow_speed;

    if (flags & 2) == 0 && !gs_free(mask, g + 4) {
        flags |= 2;
    }
    if (flags & 2) == 0 {
        return GearChooseResult {
            nearest_dist: res,
            follow_speed: d,
            mask,
            flags,
            chosen_slot: g,
        };
    }
    if gs_free(mask, g + 4) {
        flags &= !2u32;
        return GearChooseResult {
            nearest_dist: res,
            follow_speed: d,
            mask,
            flags,
            chosen_slot: g,
        };
    }
    if (fol && d > GM_FIVE) || (flags & 16) != 0 {
        flags |= 8;
        return GearChooseResult {
            nearest_dist: res,
            follow_speed: d,
            mask,
            flags,
            chosen_slot: prev_slot,
        };
    }
    for i in 1..=4 {
        if g > i - 1 && gs_free(mask, g + 4 - i) {
            return GearChooseResult {
                nearest_dist: res,
                follow_speed: d,
                mask,
                flags,
                chosen_slot: g - i,
            };
        }
    }
    let mut step = [0.0; 4];
    for (i, s) in step.iter_mut().enumerate() {
        *s = f64::from(g + 3 + i as i32) * k * LR_HALF;
    }
    if le_or_unordered(step[0], v) && gs_free(mask, g + 5) {
        return GearChooseResult {
            nearest_dist: res,
            follow_speed: d,
            mask,
            flags,
            chosen_slot: g + 1,
        };
    }
    for (i, &st) in step.iter().enumerate().skip(1) {
        if st < v && gs_free(mask, g + 5 + i as i32) {
            return GearChooseResult {
                nearest_dist: res,
                follow_speed: d,
                mask,
                flags,
                chosen_slot: g + 1 + i as i32,
            };
        }
    }
    if (shift & 12) == 0 {
        for i in 1..=4 {
            if gs_free(mask, g + 4 - i) && pedal < 0.0 {
                return GearChooseResult {
                    nearest_dist: res,
                    follow_speed: d,
                    mask,
                    flags,
                    chosen_slot: g - i,
                };
            }
        }
    }
    let lim = v + win;
    for (i, &st) in step.iter().enumerate() {
        if st < lim && gs_free(mask, g + 5 + i as i32) && pedal < 0.0 {
            return GearChooseResult {
                nearest_dist: res,
                follow_speed: d,
                mask,
                flags,
                chosen_slot: g + 1 + i as i32,
            };
        }
    }
    flags |= 8;
    GearChooseResult {
        nearest_dist: res,
        follow_speed: d,
        mask,
        flags,
        chosen_slot: prev_slot,
    }
}

/// One swing step of an AI vehicle, emitting a player-relative bump sound when blocked
/// (`Fx_SwingStep`, `src/truck/effects.cpp:2791`).
#[allow(clippy::too_many_arguments)]
pub fn fx_swing_step<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    cab_id: CabId,
    g_slot: i32,
    half_width: f64,
    v24: f64,
    road_flags: i32,
    lat_f32: f32,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) -> f64 {
    let Some(cab) = core.cabs.get_mut(cab_id) else {
        return -1.0;
    };
    let lane_step = cab.ai_driver.lane_step_16552;
    cab.ai_driver.swing_steps_16480 = ((half_width + v24) / (lane_step * 0.5)) as i32;
    let room_left = cab.ai_driver.room_left_16560;
    let own_speed = f64::from(cab.snap.saved_proj_speed_13100);
    let rev = cab.ai_driver.reverse_lane_16500 != 0;
    let fol = cab.ai_driver.aggressive_16504 != 0;
    let flags = cab.ai_driver.flags_16496;
    let prev_slot = cab.ai_driver.lane_slot_16476;
    let mat16 = cab.pose.mat16;

    let chosen = gear_choose(
        core,
        ai,
        vehicle,
        g_slot,
        half_width,
        v24,
        lane_step,
        road_flags,
        room_left,
        own_speed,
        rev,
        fol,
        flags,
        prev_slot,
        lat_f32,
        ai_host,
        driver_host,
    );
    if let Some(cab) = core.cabs.get_mut(cab_id) {
        cab.ai_driver.flags_16496 = chosen.flags;
        cab.ai_driver.gear_block_mask_16484 = chosen.mask;
        cab.ai_driver.lane_slot_16476 = chosen.chosen_slot;
    }

    if ((chosen.flags as u8) & 8) != 0
        && lt_or_unordered(room_left, 0.0)
        && let Some(player_veh) = driver_host.player_vehicle_id(core)
        && let Some(p_info) = driver_host.vehicle_info(core, player_veh)
    {
        let p_inv = body_active_matrix(core, p_info.body).inverse();
        let m = &mat16.m;
        let im = &p_inv.m;
        let rel = Vec3::new(
            ((f64::from(m[10]) * f64::from(im[3]) + f64::from(m[11]) * f64::from(im[6]))
                + f64::from(m[9]) * f64::from(im[0])
                + f64::from(im[9])) as f32,
            ((f64::from(m[9]) * f64::from(im[1]) + f64::from(m[10]) * f64::from(im[4]))
                + f64::from(m[11]) * f64::from(im[7])
                + f64::from(im[10])) as f32,
            ((f64::from(m[9]) * f64::from(im[2]) + f64::from(m[10]) * f64::from(im[5]))
                + f64::from(m[11]) * f64::from(im[8])
                + f64::from(im[11])) as f32,
        );
        let horn_kind = crate::ids::TruckCarId::try_from(vehicle)
            .ok()
            .and_then(|cid| core.vehicles.get(cid))
            .map_or(0, |v| {
                if v.ramps_21152[3].range != 0 {
                    2
                } else if usize::try_from(v.car_type)
                    .ok()
                    .and_then(|idx| core.catalog.types.records.get(idx))
                    .is_some_and(|r| r.mass_96 >= 4000.0)
                {
                    1
                } else {
                    0
                }
            });
        driver_host.play_vehicle_bump_sound(vehicle, horn_kind, rel);
    }
    chosen.follow_speed
}

/// Scans ahead of (or behind, when `side != 0`) an AI vehicle with 3 bumper rays
/// plus a sharp-sphere obstacle scan (`Ai_LookAhead`, `src/truck/effects.cpp:7896`).
pub fn ai_look_ahead<H: AiDriverHost>(
    core: &TruckCore,
    cab_id: CabId,
    body_id: MoverId,
    side: i32,
    driver_host: &mut H,
) -> i32 {
    let (Some(cab), Some(body)) = (core.cabs.get(cab_id), core.fleet.get(body_id)) else {
        return 0;
    };
    let mut flags = 0i32;
    let h = f64::from(cab.snap.saved_proj_speed_13100);
    let reach = h * h * f64::from(OB_REACH_K) + f64::from(OB_REACH_BASE);
    let m = body.active_matrix();
    let inv = m.inverse();
    let room = body_room(core, body_id);

    // CarPodPtr(car, (side ? 24 : 0) + 3848 / +3860) maps to MovingBodyState::active_pts[0..2 / 2..4].
    let base_idx = if side != 0 { 2 } else { 0 };
    let a = body.active_pts.get(base_idx).copied().unwrap_or([0.0; 3]);
    let b = body
        .active_pts
        .get(base_idx + 1)
        .copied()
        .unwrap_or([0.0; 3]);
    let k354 = f64::from(OB_CORNER_SCALE);
    let p0 = Vec3::new(
        (f64::from(a[0]) * k354) as f32,
        (f64::from(a[1]) * k354) as f32,
        (f64::from(a[2]) * k354) as f32,
    );
    let p2 = Vec3::new(
        (f64::from(b[0]) * k354) as f32,
        (f64::from(b[1]) * k354) as f32,
        (f64::from(b[2]) * k354) as f32,
    );
    let sx = f64::from(p2.x) + f64::from(p0.x);
    let sy = (f64::from(p0.y) + f64::from(p2.y)) as f32;
    let sz = (f64::from(p0.z) + f64::from(p2.z)) as f32;
    let p1 = Vec3::new(
        (sx * f64::from(OB_HALF_F32)) as f32,
        (f64::from(sy) * f64::from(OB_HALF_F32)) as f32,
        (f64::from(sz) * f64::from(OB_HALF_F32)) as f32,
    );
    let pts = [p0, p1, p2];
    let r = reach as f32;
    let sgn = if side != 0 { -1.0_f32 } else { 1.0_f32 };
    let mm = &m.m;

    for (k, p) in pts.iter().enumerate() {
        let x = (f64::from(mm[6]) * f64::from(p.z)
            + f64::from(mm[3]) * f64::from(p.y)
            + f64::from(mm[0]) * f64::from(p.x)
            + f64::from(mm[9])) as f32;
        let y = (f64::from(mm[7]) * f64::from(p.z)
            + f64::from(mm[4]) * f64::from(p.y)
            + f64::from(mm[1]) * f64::from(p.x)
            + f64::from(mm[10])) as f32;
        let z = (f64::from(mm[8]) * f64::from(p.z)
            + f64::from(mm[5]) * f64::from(p.y)
            + f64::from(mm[2]) * f64::from(p.x)
            + f64::from(mm[11])) as f32;
        let start = Vec3::new(x, y, z);

        let t = (k as i32 - 1) as f64;
        let tx = (t * f64::from(AXIS_X.x)) as f32;
        let ty = (t * f64::from(AXIS_X.y)) as f32;
        let mut tz = t * f64::from(AXIS_X.z);
        let hx = (f64::from(tx) * f64::from(OB_HALF_F32)) as f32;
        let hy = (f64::from(ty) * f64::from(OB_HALF_F32)) as f32;
        tz *= f64::from(OB_HALF_F32);
        let ux = (f64::from(hx) + f64::from(AXIS_Y.x)) as f32;
        let uy = (f64::from(hy) + f64::from(AXIS_Y.y)) as f32;
        tz += f64::from(AXIS_Y.z);
        let dx = (f64::from(ux) * f64::from(r)) as f32;
        let dy = (f64::from(uy) * f64::from(r)) as f32;
        tz *= f64::from(r);
        let xr = (f64::from(dx) * f64::from(mm[0])
            + tz * f64::from(mm[6])
            + f64::from(dy) * f64::from(mm[3])) as f32;
        let yr = (f64::from(mm[1]) * f64::from(dx)
            + tz * f64::from(mm[7])
            + f64::from(dy) * f64::from(mm[4])) as f32;
        let ex = (f64::from(xr) * f64::from(sgn)) as f32;
        let ey = (f64::from(yr) * f64::from(sgn)) as f32;
        let ez = (f64::from(mm[2]) * f64::from(dx)
            + tz * f64::from(mm[8])
            + f64::from(dy) * f64::from(mm[5]))
            * f64::from(sgn);
        let end = Vec3::new(
            (f64::from(ex) + f64::from(x)) as f32,
            (f64::from(ey) + f64::from(y)) as f32,
            (ez + f64::from(z)) as f32,
        );

        let Some(hit) = driver_host.query_scene(
            SceneQueryKind::WheelGroundDefault,
            Some(body_id),
            room,
            start,
            end,
            0.0,
        ) else {
            continue;
        };
        if (hit.raw_flags & 1) == 0 {
            continue;
        }
        let Some(other_id) = hit.hit_mover else {
            if f64::from(hit.normal.z) < OB_STATIC_NZ_MAX {
                let dv = Vec3::new(
                    (f64::from(hit.point.x) - f64::from(hit.start_pos.x)) as f32,
                    (f64::from(hit.point.y) - f64::from(hit.start_pos.y)) as f32,
                    (f64::from(hit.point.z) - f64::from(hit.start_pos.z)) as f32,
                );
                ob_hit(&mut flags, k, dv.length(), reach);
            }
            continue;
        };
        let Some(other_body) = core.fleet.get(other_id) else {
            continue;
        };
        let v = other_body.item.vel;
        let om = other_body.active_matrix();
        let wm = &om.m;
        let w = Vec3::new(
            (f64::from(v[2]) * f64::from(wm[6])
                + f64::from(v[1]) * f64::from(wm[3])
                + f64::from(v[0]) * f64::from(wm[0])) as f32,
            (f64::from(v[0]) * f64::from(wm[1])
                + f64::from(v[2]) * f64::from(wm[7])
                + f64::from(v[1]) * f64::from(wm[4])) as f32,
            (f64::from(v[0]) * f64::from(wm[2])
                + f64::from(v[2]) * f64::from(wm[8])
                + f64::from(v[1]) * f64::from(wm[5])) as f32,
        );
        let im = &inv.m;
        let u0 = Vec3::new(
            (f64::from(im[6]) * f64::from(w.z)
                + f64::from(im[3]) * f64::from(w.y)
                + f64::from(im[0]) * f64::from(w.x)) as f32,
            (f64::from(im[7]) * f64::from(w.z)
                + f64::from(im[4]) * f64::from(w.y)
                + f64::from(im[1]) * f64::from(w.x)) as f32,
            (f64::from(im[8]) * f64::from(w.z)
                + f64::from(im[5]) * f64::from(w.y)
                + f64::from(im[2]) * f64::from(w.x)) as f32,
        );
        let hh = f64::from(cab.snap.saved_proj_speed_13100);
        let u = Vec3::new(
            (f64::from(u0.x) - hh * f64::from(AXIS_Y.x)) as f32,
            (f64::from(u0.y) - hh * f64::from(AXIS_Y.y)) as f32,
            (f64::from(u0.z) - hh * f64::from(AXIS_Y.z)) as f32,
        );
        if ge_or_unordered(u.y, OB_REL_VEL_MAX) {
            continue;
        }
        let r2 = f64::from(u.y) * f64::from(u.y) * f64::from(OB_REACH_K) + f64::from(OB_REACH_BASE);
        let hp = hit.point.transform_point(&om);
        let dv = Vec3::new(
            (f64::from(hit.start_pos.x) - f64::from(hp.x)) as f32,
            (f64::from(hit.start_pos.y) - f64::from(hp.y)) as f32,
            (f64::from(hit.start_pos.z) - f64::from(hp.z)) as f32,
        );
        ob_hit(&mut flags, k, dv.length(), r2);
    }

    // Sharp-sphere center ALWAYS averages active_pts[0] and active_pts[1] (even when side != 0).
    let a0 = body.active_pts.first().copied().unwrap_or([0.0; 3]);
    let b0 = body.active_pts.get(1).copied().unwrap_or([0.0; 3]);
    let s = Vec3::new(
        (f64::from(a0[0]) + f64::from(b0[0])) as f32,
        (f64::from(a0[1]) + f64::from(b0[1])) as f32,
        (f64::from(a0[2]) + f64::from(b0[2])) as f32,
    );
    let center = Vec3::new(
        (f64::from(s.x) * f64::from(OB_HALF_F32)) as f32,
        (f64::from(s.y) * f64::from(OB_HALF_F32)) as f32,
        (f64::from(s.z) * f64::from(OB_HALF_F32)) as f32,
    )
    .transform_point(&m);

    for world_pt in driver_host.query_sharp_spheres(room, center, r) {
        let pt = world_pt.transform_point(&inv);
        if f64::from(pt.x).abs() > OB_CLOSE_DIST || pt.y < 0.0 || f64::from(pt.y) > reach {
            continue;
        }
        if pt.y < OB_CLOSE_F32 {
            flags |= 8;
        }
        if ge_or_unordered(f64::from(pt.y), reach) {
            continue;
        }
        flags |= 4;
        flags |= if pt.x > 0.0 { 2 } else { 1 };
    }

    if (flags & 16) != 0 && (flags & 3) == 0 {
        flags = (flags & !16) | 2;
    }
    flags
}
