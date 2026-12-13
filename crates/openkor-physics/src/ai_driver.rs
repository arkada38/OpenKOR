//! Pure-Rust AI vehicle driver steering, target speed, throttle/brake, stuck-recovery FSM,
//! and police car chasing/stopping controllers.
//!
//! 1:1 original parity for `Car_SetSteerShown`, `Fx_SteerFromSwing`,
//! `Fx_LevelForHeight`, `Ai_TargetSpeed`, `Ai_ThrottleBrake`, `Ai_DriverStep`, and `Cop_Step`
//! from `src/truck/effects.cpp`.

use openkor_math::{Mat3x4, Vec3, safe_sqrt};

use crate::{ge_or_unordered, le_or_unordered, lt_or_unordered};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const STEER_SCALE: f64 = 1.2732395664542882;
const LANE_INV_3_5: f64 = 0.2857142857142857;

// Ai_TargetSpeed constants (effects.cpp:9659-9675)
const TS_64B6F0: f64 = f64::from_bits(0x4034_0000_0000_0000); // 20.0
const TS_64B770: f64 = f64::from_bits(0x3f60_624d_d2f1_a9fc); // 0.002
const TS_64B6B8: f64 = f64::from_bits(0xbfe0_0000_0000_0000); // -0.5
const TS_64B6E0: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5
const TS_64B670: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0
const TS_64B5B8: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
const TS_64D330: f64 = f64::from_bits(0x4000_cccc_cccc_cccd); // 2.1
const TS_64B6D0: f64 = f64::from_bits(0x4014_0000_0000_0000); // 5.0
const TS_64B898: f64 = f64::from_bits(0x3fe9_9999_9999_999a); // 0.8
const TS_64B698: f64 = f64::from_bits(0x4020_0000_0000_0000); // 8.0
const TS_64D328: f64 = f64::from_bits(0xbf90_15bf_8d7c_b363);
const TS_64D320: f64 = f64::from_bits(0x404f_d4bb_b4a7_5c12);
const TS_64B938: f64 = f64::from_bits(0x4049_0000_0000_0000); // 50.0
const TS_64B958: f64 = f64::from_bits(0x3f94_7ae1_47ae_147b); // 0.02
const TS_64B780: f64 = f64::from_bits(0x4024_0000_0000_0000); // 10.0
const TS_64D318: f64 = f64::from_bits(0x3fe3_3333_3333_3333); // 0.6

// Ai_ThrottleBrake constants (effects.cpp:9772-9777)
const TB_64B5B8: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
const TB_64B840: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
const TB_64B670: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0
const TB_64C958: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd); // 0.9
const TB_64C450: f32 = f32::from_bits(0x4120_0000); // 10.0
const TB_64D348: f64 = f64::from_bits(0x3fc4_1b2f_70db_e03b);

// Ai_DriverStep constants (effects.cpp:10030-10041)
const AD_64B6E0: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5
const AD_64C40C: f32 = f32::from_bits(0x4000_0000); // 2.0
const AD_64B6D0: f64 = f64::from_bits(0x4014_0000_0000_0000); // 5.0
const AD_64B670: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0
const AD_64CA48: f64 = f64::from_bits(0xbff0_0000_0000_0000); // -1.0
const AD_SA_CLAMP_POS: f64 = f64::from_bits(0x3fef_ff2e_48e8_a71e);
const AD_SA_CLAMP_NEG: f64 = f64::from_bits(0xbfef_ff2e_48e8_a71e);
const AD_64C320: f32 = f32::from_bits(0x40a0_0000); // 5.0
const AD_64D350: f32 = f32::from_bits(0x40e0_0000); // 7.0
const AD_64B698: f64 = f64::from_bits(0x4020_0000_0000_0000); // 8.0
const AD_64B7C0: f64 = f64::from_bits(0x4010_0000_0000_0000); // 4.0

// Cop_Step constants (effects.cpp:12057-12077)
const CP_64D0F0: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
const CP_64B6A0: f64 = f64::from_bits(0x4059_0000_0000_0000); // 100.0
const CP_64B5A0: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
const CP_64B938: f64 = f64::from_bits(0x4049_0000_0000_0000); // 50.0
const CP_64D0E8: f64 = f64::from_bits(0x3fd1_c71c_71c7_1c72); // 1/3.6
const CP_64B6D0: f64 = f64::from_bits(0x4014_0000_0000_0000); // 5.0
const CP_64BB90: f64 = f64::from_bits(0x4044_0000_0000_0000); // 40.0
const CP_64B6F0: f64 = f64::from_bits(0x4034_0000_0000_0000); // 20.0
const CP_64D0E0: f64 = f64::from_bits(0x400c_cccc_cccc_cccd); // 3.6
const CP_64B868: f64 = f64::from_bits(0x406f_4000_0000_0000); // 250.0
const CP_64D0D8: f64 = f64::from_bits(0x40dd_4c00_0000_0000); // 30000.0
const CP_64D0D0: f64 = f64::from_bits(0x40d3_8800_0000_0000); // 20000.0
const CP_64B728: f64 = f64::from_bits(0x4062_c000_0000_0000); // 150.0
const CP_64B658: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
const CP_64D0C0: f64 = f64::from_bits(0x403e_0000_0000_0000); // 30.0
const CP_64D0B8: f64 = f64::from_bits(0x3f69_bc65_af2d_ebd1);
const CP_64C250: f32 = f32::from_bits(0x3f80_0000); // 1.0
const CP_64D0C8: f32 = f32::from_bits(0x4396_0000); // 300.0
const CP_64C664: f32 = f32::from_bits(0x41f0_0000); // 30.0

// ---------------------------------------------------------------------------
// Steering & Lane Level
// ---------------------------------------------------------------------------

/// Computes speed-damped shown steering deflection `f10012` (`Car_SetSteerShown`).
#[must_use]
pub fn car_set_steer_shown(
    x: f64,
    flag_10060: i32,
    speed_13100: f32,
    speed_signed_13104: f32,
    best_gear_speed: f64,
) -> f32 {
    let mut a = x * STEER_SCALE;
    if a > 1.0 {
        a = 1.0;
    } else if lt_or_unordered(a, -1.0) {
        a = -1.0;
    }
    let mut v = a;
    if flag_10060 == 0 && speed_13100 >= 10.0 {
        let sp = f64::from(speed_13100);
        if best_gear_speed * 0.7 > sp {
            let y = (f64::from(speed_13100) - 10.0) * 0.5;
            v = (1.0 - y / (best_gear_speed * 0.7 - 10.0)) * a;
        } else {
            v = a * 0.5;
        }
        if lt_or_unordered(v, -0.4) {
            v = -0.4;
        } else if v > 0.4 {
            v = 0.4;
        }
    }
    if lt_or_unordered(speed_signed_13104, 0.0) {
        v = -v;
    }
    v as f32
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SteerFromSwingInput {
    pub wheel_arm_0: [f32; 3],
    pub wheel_arm_2: [f32; 3],
    pub lane_step_16552: f64,
    pub flags_16496: u8,
    pub speed_13100: f32,
    pub speed_signed_13104: f32,
    pub flag_10060: i32,
    pub best_gear_speed: f64,
    pub turn_rate_a: f64,
    pub lat_offset_b: f64,
    pub heading_angle_c: f64,
}

/// Computes shown steering from road swing, lateral offset, and heading (`Fx_SteerFromSwing`).
#[must_use]
pub fn fx_steer_from_swing(inp: &SteerFromSwingInput) -> f32 {
    let d = Vec3::new(
        (f64::from(inp.wheel_arm_0[0]) - f64::from(inp.wheel_arm_2[0])) as f32,
        (f64::from(inp.wheel_arm_0[1]) - f64::from(inp.wheel_arm_2[1])) as f32,
        (f64::from(inp.wheel_arm_0[2]) - f64::from(inp.wheel_arm_2[2])) as f32,
    );
    let p = d.length() * inp.turn_rate_a;
    let mut r = (if inp.lat_offset_b > 0.0 {
        inp.lat_offset_b * 1.3
    } else {
        inp.lat_offset_b * 0.9
    }) / inp.lane_step_16552;
    if lt_or_unordered(r, -0.5) {
        r = -0.5;
    } else if r > 0.5 {
        r = 0.5;
    } else if lt_or_unordered(r.abs(), 0.05) {
        r = 0.0;
    }
    if (inp.flags_16496 & 2) == 0 {
        let mut t = 1.0 - inp.heading_angle_c * inp.heading_angle_c;
        if lt_or_unordered(t, 0.0) {
            t = 0.0;
        }
        r = r * t * 0.5;
    }
    let mut v = f64::from(inp.speed_13100) * f64::from(0.1_f32);
    if lt_or_unordered(v, 0.5) {
        v = 0.5;
    }
    let w = r / (v + v);
    let cc = if lt_or_unordered(inp.heading_angle_c.abs(), 0.1) {
        0.0
    } else {
        inp.heading_angle_c
    };
    car_set_steer_shown(
        (p - w) - cc,
        inp.flag_10060,
        inp.speed_13100,
        inp.speed_signed_13104,
        inp.best_gear_speed,
    )
}

/// Computes lane level and updated lane width step `d16552` (`Fx_LevelForHeight`).
#[must_use]
pub fn fx_level_for_height(
    player_flags: u32,
    lane_index: i32,
    x: f64,
    prev_step_16552: f64,
    max_level_16508: i32,
) -> (i32, f64) {
    if (player_flags & 0x4000) != 0 {
        let adj = if lane_index < 4 {
            lane_index + 1
        } else {
            lane_index
        };
        let even = if adj % 2 != 0 { 0 } else { -1 };
        return (even, prev_step_16552);
    }
    let n = ((x + 1.75) * LANE_INV_3_5) as i32;
    let (level, step) = if n != 0 {
        (n - 1, x / f64::from(n))
    } else {
        (0, x)
    };
    if (player_flags & 0x80000) != 0 || (player_flags & 0x800_0000) != 0 {
        return (level + 1, step);
    }
    let clamped = if max_level_16508 <= level {
        max_level_16508
    } else {
        level
    };
    (clamped, step)
}

// ---------------------------------------------------------------------------
// Ai_TargetSpeed & Ai_ThrottleBrake
// ---------------------------------------------------------------------------

/// Pre-`Road_TurnAhead` scaling of `(speed, fallback)` and lookahead distance (`Ai_TargetSpeed` part 1).
#[must_use]
pub fn ai_target_speed_pre_road(
    player_flags: u32,
    f12: i32,
    mut speed: f64,
    mut fallback: f64,
    advance_delta: f64,
) -> (f64, f64, f64) {
    if (player_flags & 0x4000) == 0 && f12 != 0 && speed > TS_64B6F0 {
        speed = 20.0;
    }
    if (player_flags & 0x80) != 0 {
        let mut x = advance_delta * TS_64B770;
        x *= x.abs();
        if x < TS_64B6B8 {
            x = TS_64B6B8 * TS_64B6E0;
        } else if x > TS_64B6E0 {
            x = TS_64B6E0;
        } else if x < 0.0 {
            x *= TS_64B6E0;
        }
        x += TS_64B670;
        speed *= x;
        fallback *= x;
    }
    let lookahead = speed * TS_64B6D0;
    (speed, fallback, lookahead)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AiTargetSpeedPostInput {
    pub player_flags: u32,
    pub f12: i32,
    pub speed: f64,
    pub fallback: f64,
    pub v24: f64,
    pub v32: f64,
    pub v40: f64,
    pub v60: f64,
    pub road_r: i32,
    pub road_turn: f64,
    pub road_slope: f64,
    pub road_left: f64,
}

/// Post-`Road_TurnAhead` target speed computation (`Ai_TargetSpeed` part 2).
#[must_use]
pub fn ai_target_speed_post_road(inp: &AiTargetSpeedPostInput) -> f64 {
    let mut speed = inp.speed;
    let mut lat = 0;
    if inp.v24.abs() > TS_64B5B8 {
        lat = 2;
    }
    if inp.v40.abs() > TS_64D330 {
        lat |= 4;
    }
    if inp.road_r == 0 && ge_or_unordered(inp.v32, TS_64B898) && lat == 0 {
        if inp.f12 == 0 {
            speed = inp.fallback;
        }
    } else {
        let mut st = speed;
        if st > TS_64B6D0 {
            if (inp.road_r & 1) != 0 {
                let mut lim = safe_sqrt((TS_64B6D0 / inp.road_turn).abs());
                if lim < TS_64B698 {
                    lim = 8.0;
                }
                if st > lim {
                    st = lim;
                }
            }
            if (inp.road_r & 2) != 0 && inp.road_slope < TS_64D328 {
                st /= inp.road_slope.abs() * TS_64D320;
            }
            if (inp.road_r & 4) != 0 && inp.road_left < TS_64B938 {
                st = st * inp.road_left * TS_64B958 + TS_64B670;
            }
            if ge_or_unordered(inp.v32, TS_64B898) {
                let t = (inp.v32 - TS_64B898) * TS_64B6D0;
                st = (st - TS_64B6D0) * t * t + TS_64B6D0;
                speed = st;
                if st < TS_64B6D0 {
                    st = TS_64B6D0;
                    speed = st;
                }
            } else {
                st = TS_64B6D0;
                speed = st;
            }
        }
        if lat != 0 && st > TS_64B780 {
            speed = st * TS_64D318;
        }
    }
    if (inp.player_flags & 0x100_0000) != 0 && speed > TS_64B6F0 {
        speed = 20.0;
    }
    if le_or_unordered(inp.v60, 0.0) {
        return speed;
    }
    if inp.v60 < TS_64B780 {
        return 0.0;
    }
    let mut lim = safe_sqrt((inp.v60 - TS_64B780) * TS_64B780);
    if lim < TS_64B6D0 {
        lim = TS_64B6D0;
    }
    if speed > lim { lim } else { speed }
}

/// Computes uprightness dot product `up` for `Ai_ThrottleBrake`.
#[must_use]
pub fn ai_throttle_brake_up(mat16: &Mat3x4, up_axis: [f32; 3]) -> f64 {
    let m = &mat16.m;
    let u = up_axis;
    let a = f64::from(u[2]) * f64::from(m[6])
        + f64::from(u[1]) * f64::from(m[3])
        + f64::from(u[0]) * f64::from(m[0]);
    let b = f64::from(u[2]) * f64::from(m[7])
        + f64::from(u[1]) * f64::from(m[4])
        + f64::from(u[0]) * f64::from(m[1]);
    let d = f64::from(m[8]) * f64::from(u[2])
        + f64::from(m[5]) * f64::from(u[1])
        + f64::from(m[2]) * f64::from(u[0]);
    d * f64::from(u[2]) + b * f64::from(u[1]) + a * f64::from(u[0])
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AiThrottleBrakeApplyInput {
    pub target_speed: f64,
    pub speed_13100: f32,
    pub grip: f64,
    pub throttle_cap: f64,
    pub v56: f64,
    pub steer_10012: f32,
    pub wheel_contact_any: bool,
}

/// Computes `(throttle_9996, brake_10000)` from target speed (`Ai_ThrottleBrake` tail).
#[must_use]
pub fn ai_throttle_brake_apply(inp: &AiThrottleBrakeApplyInput) -> (f32, f32) {
    if inp.target_speed < TB_64B5B8 {
        return (0.0, 1.0);
    }
    let sp = inp.speed_13100;
    if f64::from(sp) > inp.target_speed {
        let mut x = (f64::from(sp) - inp.target_speed) * TB_64B840;
        if x > TB_64B670 {
            x = TB_64B670;
        }
        return (0.0, (x * inp.grip) as f32);
    }
    if le_or_unordered(inp.target_speed * TB_64C958, f64::from(sp)) {
        return (0.0, 0.0);
    }
    let thr = ((inp.target_speed - f64::from(sp)) * TB_64B840 * inp.throttle_cap) as f32;
    if sp < TB_64C450 && inp.v56 > TB_64D348 {
        return (1.0, 0.0);
    }
    if inp.wheel_contact_any
        && f64::from(inp.steer_10012).abs() > TB_64B5B8
        && f64::from(thr) > TB_64B5B8
    {
        return (0.1, 0.0);
    }
    (thr, 0.0)
}

// ---------------------------------------------------------------------------
// Ai_DriverStep
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct AiDriverStepInput {
    pub mat16: Mat3x4,
    pub ahead_axis: [f32; 3],
    pub up_axis: [f32; 3],
    pub dir: [f32; 3],
    pub player_flags: u32,
    pub frame_dt: f64,
    pub hw: f64,
    pub v24: f64,
    pub old_lat: f64,
    pub lat_16568: f64,
    pub lane_step_16552: f64,
    pub room_left_16560: f64,
    pub turn_rate: f64,
    pub grip: f64,
    pub throttle_cap: f64,
    pub speed_13100: f32,
    pub speed_signed_13104: f32,
    pub flag_10060: i32,
    pub best_gear_speed: f64,
    pub wheel_arm_0: [f32; 3],
    pub wheel_arm_2: [f32; 3],
    pub flags_16496: u32,
    pub i15320: i32,
    pub prev_state_16492: i32,
    pub prev_s10054: i16,
    pub prev_d16456: f64,
    pub prev_stuck_flag_16428: i32,
    pub prev_stuck_timer_16440: f64,
    pub prev_brake_mask_16488: i32,
    pub prev_throttle_9996: f32,
    pub prev_brake_10000: f32,
    pub prev_steer_10012: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct AiDriverStepOutput {
    pub fw_16464: [f32; 3],
    pub state_16492: i32,
    pub s10054: i16,
    pub d16456: f64,
    pub stuck_flag_16428: i32,
    pub stuck_timer_16440: f64,
    pub brake_mask_16488: i32,
    pub room_left_16560: f64,
    pub throttle_9996: f32,
    pub brake_10000: f32,
    pub steer_10012: f32,
    pub sa: f64,
    pub call_throttle_brake: bool,
}

/// Executes the AI driver's heading projection, stuck-recovery timer, and 4-state mode FSM
/// (`Ai_DriverStep` / core).
///
/// `look_ahead(side)` is invoked with exact short-circuit parity to `src/truck/effects.cpp`.
pub fn ai_driver_step_compute(
    inp: &AiDriverStepInput,
    mut look_ahead: impl FnMut(i32) -> i32,
) -> AiDriverStepOutput {
    let m2 = &inp.mat16.m;
    let a = inp.ahead_axis;
    let fw_raw = Vec3::new(
        (f64::from(m2[3]) * f64::from(a[1])
            + f64::from(m2[6]) * f64::from(a[2])
            + f64::from(m2[0]) * f64::from(a[0])) as f32,
        (f64::from(m2[4]) * f64::from(a[1])
            + f64::from(m2[7]) * f64::from(a[2])
            + f64::from(m2[1]) * f64::from(a[0])) as f32,
        0.0,
    );
    let fw = fw_raw.normalized();
    let dir = Vec3::new(inp.dir[0], inp.dir[1], inp.dir[2]);
    let dot = f64::from(fw.z) * f64::from(dir.z)
        + f64::from(fw.y) * f64::from(dir.y)
        + f64::from(dir.x) * f64::from(fw.x);
    let c = dir.cross(fw);
    let mut n = c.normalized();
    let up = inp.up_axis;
    if f64::from(n.z) * f64::from(up[2])
        + f64::from(n.y) * f64::from(up[1])
        + f64::from(n.x) * f64::from(up[0])
        < 0.0
    {
        n = Vec3::new(-n.x, -n.y, -n.z);
    }

    let mut state = inp.prev_state_16492;
    let mut s10054 = inp.prev_s10054;
    let mut d16456 = inp.prev_d16456;
    if dot > 0.0 {
        if state == 3 {
            s10054 = 100;
            state = 1;
        }
    } else if state == 1 {
        d16456 = inp.lat_16568;
        state = 3;
    }

    let x2 = f64::from(dir.y) * f64::from(fw.z) - f64::from(dir.z) * f64::from(fw.y);
    let y2 = f64::from(dir.z) * f64::from(fw.x) - f64::from(dir.x) * f64::from(fw.z);
    let z2 = f64::from(dir.x) * f64::from(fw.y) - f64::from(dir.y) * f64::from(fw.x);
    let mut sa = z2 * f64::from(n.z) + y2 * f64::from(n.y) + x2 * f64::from(n.x);
    if ge_or_unordered(sa, AD_64B670) {
        sa = AD_SA_CLAMP_POS;
    } else if le_or_unordered(sa, AD_64CA48) {
        sa = AD_SA_CLAMP_NEG;
    }
    sa = sa.asin();

    let mut stuck_flag = inp.prev_stuck_flag_16428;
    let mut stuck_timer = inp.prev_stuck_timer_16440;
    if inp.speed_13100 < AD_64C40C
        && state != 2
        && ((inp.flags_16496 as u8) & 8) == 0
        && inp.room_left_16560 < 0.0
        && (look_ahead(1) & 8) == 0
    {
        if stuck_flag == 0 {
            stuck_timer = 0.0;
            stuck_flag = 1;
        } else if stuck_timer > AD_64B6D0 {
            stuck_timer = 3.0;
            stuck_flag = 0;
            s10054 = 20;
            state = 2;
        } else {
            stuck_timer += inp.frame_dt;
        }
    } else {
        stuck_flag = 0;
    }

    let mut brake_mask = inp.prev_brake_mask_16488;
    if (inp.player_flags & 0x800_0000) != 0 {
        if inp.lat_16568.abs() < AD_64B6E0 {
            brake_mask |= 4;
        }
    } else {
        brake_mask &= !4;
    }
    if brake_mask != 0 {
        state = 0;
    } else if state == 0 {
        state = 1;
    }

    let sp = inp.speed_13100;
    let mut throttle = inp.prev_throttle_9996;
    let mut brake = inp.prev_brake_10000;
    let mut steer = inp.prev_steer_10012;
    let mut room_left = inp.room_left_16560;
    let mut call_throttle_brake = false;

    let set_steer = |val: f64| -> f32 {
        car_set_steer_shown(
            val,
            inp.flag_10060,
            inp.speed_13100,
            inp.speed_signed_13104,
            inp.best_gear_speed,
        )
    };

    match state {
        0 => {
            steer = set_steer(0.0);
            throttle = 0.0;
            brake = inp.grip as f32;
        }
        3 => {
            let edge = inp.v24 * AD_64B6E0 + inp.hw;
            let v = if inp.i15320 > 0 {
                if d16456 > 0.0 { 1.0 } else { -1.0 }
            } else if d16456 > 0.0 {
                -1.0
            } else {
                1.0
            };
            steer = set_steer(v);
            let lt = inp.lat_16568;
            if -edge > lt {
                s10054 = if sa > 0.0 { 100 } else { 20 };
            } else if lt > edge {
                s10054 = if sa < 0.0 { 100 } else { 20 };
            }
            if sp < AD_64C320 {
                brake = 0.0;
                throttle = inp.throttle_cap as f32;
            } else if sp > AD_64D350 {
                throttle = 0.0;
                brake = inp.grip as f32;
            } else {
                brake = 0.0;
                throttle = 0.0;
            }
        }
        2 => {
            steer = set_steer(0.0);
            let a_sc = if stuck_timer < AD_64B670 {
                stuck_timer
            } else {
                1.0
            };
            if a_sc * AD_64B698 < f64::from(sp) {
                throttle = 0.0;
                brake = inp.grip as f32;
            }
            if a_sc * AD_64B7C0 > f64::from(sp) {
                brake = 0.0;
                throttle = inp.throttle_cap as f32;
            }
            let left = stuck_timer - inp.frame_dt;
            stuck_timer = left;
            if left < 0.0 || (look_ahead(1) & 8) != 0 {
                s10054 = 100;
                state = 1;
            }
        }
        1 => {
            let f = inp.flags_16496;
            if (f & 2) != 0 && (f & 8) != 0 && (inp.player_flags & 0x4000) == 0 {
                room_left = 9.0;
            }
            let mut handled_obstacle = false;
            if inp.lane_step_16552 * AD_64B6E0 + inp.hw < inp.old_lat.abs() {
                let r = look_ahead(0);
                if r != 0 {
                    handled_obstacle = true;
                    if (r & 8) != 0 {
                        steer = set_steer(0.0);
                        brake = 1.0;
                        throttle = 0.0;
                    } else {
                        brake = 0.0;
                        steer = set_steer(if (r & 1) != 0 { -0.3 } else { 0.3 });
                        throttle = if sp > AD_64C320 { 0.3 } else { 0.0 };
                    }
                }
            }
            if !handled_obstacle {
                let (sa_a, sa_b, sa_c) = if ((inp.flags_16496 as u8) & 8) != 0 {
                    (0.0, 0.0, 0.0)
                } else {
                    (inp.turn_rate, inp.lat_16568, sa)
                };
                steer = fx_steer_from_swing(&SteerFromSwingInput {
                    wheel_arm_0: inp.wheel_arm_0,
                    wheel_arm_2: inp.wheel_arm_2,
                    lane_step_16552: inp.lane_step_16552,
                    flags_16496: inp.flags_16496 as u8,
                    speed_13100: inp.speed_13100,
                    speed_signed_13104: inp.speed_signed_13104,
                    flag_10060: inp.flag_10060,
                    best_gear_speed: inp.best_gear_speed,
                    turn_rate_a: sa_a,
                    lat_offset_b: sa_b,
                    heading_angle_c: sa_c,
                });
                call_throttle_brake = true;
            }
        }
        _ => {}
    }

    AiDriverStepOutput {
        fw_16464: [fw.x, fw.y, fw.z],
        state_16492: state,
        s10054,
        d16456,
        stuck_flag_16428: stuck_flag,
        stuck_timer_16440: stuck_timer,
        brake_mask_16488: brake_mask,
        room_left_16560: room_left,
        throttle_9996: throttle,
        brake_10000: brake,
        steer_10012: steer,
        sa,
        call_throttle_brake,
    }
}

// ---------------------------------------------------------------------------
// Cop_Step + Cp_Lane + Cp_Ambush + Cp_Shoot
// ---------------------------------------------------------------------------

/// Computes police car lane flag `i16500` (`Cp_Lane`).
#[must_use]
pub fn cop_lane_select(player_mat: &Mat3x4, tangent: [f32; 3], rel: [f32; 3], dist: f64) -> i32 {
    let inv = player_mat.inverse();
    let m = &inv.m;
    let g = tangent;
    let a = f64::from(m[6]) * f64::from(g[2])
        + f64::from(m[3]) * f64::from(g[1])
        + f64::from(g[0]) * f64::from(m[0]);
    let b = f64::from(m[7]) * f64::from(g[2])
        + f64::from(m[1]) * f64::from(g[0])
        + f64::from(m[4]) * f64::from(g[1]);
    let cz = f64::from(m[8]) * f64::from(g[2])
        + f64::from(m[2]) * f64::from(g[0])
        + f64::from(m[5]) * f64::from(g[1]);
    let dot = b * f64::from(rel[1]) + (cz * f64::from(rel[2]) + a * f64::from(rel[0]));
    let ahead = dot > 0.0;
    if rel[1] > 0.0 && le_or_unordered(dist, CP_64D0C0) {
        i32::from(!ahead)
    } else {
        i32::from(ahead)
    }
}

/// Checks whether the player is ahead and within ambush attack range (`Cp_Ambush`).
#[must_use]
pub fn cop_ambush_check(cop_mat: &Mat3x4, player_pos: [f32; 3], sum_order_b: bool) -> bool {
    let inv = cop_mat.inverse();
    let m = &inv.m;
    let pp = player_pos;
    let l = if !sum_order_b {
        Vec3::new(
            (f64::from(pp[1]) * f64::from(m[3])
                + f64::from(pp[2]) * f64::from(m[6])
                + f64::from(pp[0]) * f64::from(m[0])
                + f64::from(m[9])) as f32,
            (f64::from(pp[1]) * f64::from(m[4])
                + f64::from(pp[0]) * f64::from(m[1])
                + f64::from(pp[2]) * f64::from(m[7])
                + f64::from(m[10])) as f32,
            (f64::from(pp[1]) * f64::from(m[5])
                + f64::from(pp[0]) * f64::from(m[2])
                + f64::from(pp[2]) * f64::from(m[8])
                + f64::from(m[11])) as f32,
        )
    } else {
        Vec3::new(
            (f64::from(pp[2]) * f64::from(m[6])
                + f64::from(pp[1]) * f64::from(m[3])
                + f64::from(pp[0]) * f64::from(m[0])
                + f64::from(m[9])) as f32,
            (f64::from(pp[2]) * f64::from(m[7])
                + f64::from(pp[1]) * f64::from(m[4])
                + f64::from(pp[0]) * f64::from(m[1])
                + f64::from(m[10])) as f32,
            (f64::from(pp[2]) * f64::from(m[8])
                + f64::from(pp[1]) * f64::from(m[5])
                + f64::from(pp[0]) * f64::from(m[2])
                + f64::from(m[11])) as f32,
        )
    };
    l.y > 0.0 && l.length() < f64::from(CP_64C664)
}

/// Computes police car shot endpoints `(from, to)` (`Cp_Shoot` math).
#[must_use]
pub fn cop_shoot_ray(
    cop_pos: [f32; 3],
    player_pos: [f32; 3],
    spread_k: f64,
    rand_val: i32,
) -> ([f32; 3], [f32; 3]) {
    let d = Vec3::new(
        (f64::from(player_pos[0]) - f64::from(cop_pos[0])) as f32,
        (f64::from(player_pos[1]) - f64::from(cop_pos[1])) as f32,
        (f64::from(player_pos[2]) - f64::from(cop_pos[2])) as f32,
    );
    let dir0 = d.normalized();
    let r = (rand_val % 100) - 50;
    let rot = Mat3x4::rotation_z((f64::from(r) * spread_k) as f32);
    let dir = dir0.transform_dir(&rot);
    let vx = f64::from(dir.x) * f64::from(CP_64D0C8);
    let vy = (f64::from(dir.y) * f64::from(CP_64D0C8)) as f32;
    let vz = (f64::from(dir.z) * f64::from(CP_64D0C8)) as f32;
    let to = [
        (f64::from(cop_pos[0]) + vx) as f32,
        (f64::from(vy) + f64::from(cop_pos[1])) as f32,
        (f64::from(vz) + f64::from(cop_pos[2])) as f32,
    ];
    (cop_pos, to)
}

#[derive(Debug, Clone, Copy)]
pub struct CopStepInput {
    pub kind_21880: i32,
    pub player_mat: Mat3x4,
    pub cop_pos: [f32; 3],
    pub cop_working_order: f64,
    pub cop_player_flags: u32,
    pub speed_limit: f64,
    pub police_item16_i0: i32,
    pub player_speed_13100: f32,
    pub cop_speed_13100: f32,
    pub warn_cnt_20944: i32,
    pub warn_stamp_16536: f64,
    pub frame_dt: f64,
    pub prev_d21912: f64,
    pub prev_i21924: i32,
    pub prev_lane_16500: i32,
    pub prev_brake_flags_16488: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CopKind6Probe {
    pub vehicle_near_cop: bool,
    pub law_cglt1_d0: f64,
    pub law_b1: i32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CopStepOutput {
    pub rel: [f32; 3],
    pub dist: f64,
    pub set_player_dist_20952: bool,
    pub player_dist_20952: f32,
    pub set_speed_fine: bool,
    pub fine_limit_6f3488: i32,
    pub fine_speed_6f348c: i32,
    pub fine_amount: f64,
    pub warn_cnt_20944: i32,
    pub warn_stamp_16536: f64,
    pub d21912: f64,
    pub i21924: i32,
    pub lane_16500: i32,
    pub brake_flags_16488: u32,
    pub radio_cmd_count: usize,
    pub radio_cmds: [i32; 4],
    pub do_shoot: bool,
    pub shoot_spread_k: f64,
    pub do_ambush: bool,
    pub ambush_order_b: bool,
    pub do_lane: bool,
}

/// Evaluates the police car chasing/stopping state machine (`Cop_Step` /).
///
/// Calls `now_fn` only when the retail clock branch is reached, and `kind6_probe` ONLY when
/// `kind == 6 && dist < 100.0 && 20 <= warn_cnt < 30` (preserving retail short-circuit semantics).
pub fn cop_step_compute(
    inp: &CopStepInput,
    mut now_fn: impl FnMut() -> f64,
    mut kind6_probe: impl FnMut() -> CopKind6Probe,
) -> CopStepOutput {
    let inv = inp.player_mat.inverse();
    let m = &inv.m;
    let p = inp.cop_pos;
    let rel_v = Vec3::new(
        (f64::from(m[6]) * f64::from(p[2])
            + f64::from(m[3]) * f64::from(p[1])
            + f64::from(p[0]) * f64::from(m[0])
            + f64::from(m[9])) as f32,
        (f64::from(m[7]) * f64::from(p[2])
            + f64::from(m[4]) * f64::from(p[1])
            + f64::from(m[1]) * f64::from(p[0])
            + f64::from(m[10])) as f32,
        (f64::from(m[8]) * f64::from(p[2])
            + f64::from(m[5]) * f64::from(p[1])
            + f64::from(m[2]) * f64::from(p[0])
            + f64::from(m[11])) as f32,
    );
    let dist = rel_v.length();

    let mut out = CopStepOutput {
        rel: [rel_v.x, rel_v.y, rel_v.z],
        dist,
        warn_cnt_20944: inp.warn_cnt_20944,
        warn_stamp_16536: inp.warn_stamp_16536,
        d21912: inp.prev_d21912,
        i21924: inp.prev_i21924,
        lane_16500: inp.prev_lane_16500,
        brake_flags_16488: inp.prev_brake_flags_16488 & !2u32,
        ..CopStepOutput::default()
    };

    if le_or_unordered(inp.cop_working_order, CP_64D0F0) {
        out.i21924 = 0;
        out.lane_16500 = 0;
        out.brake_flags_16488 |= 1;
        return out;
    }

    if inp.kind_21880 == 5 && (inp.cop_player_flags & 0x80000) != 0 {
        if dist < CP_64B6A0 {
            out.set_player_dist_20952 = true;
            // Deviation DEV-001: invert retail v8.0 (`dist * 0.01`) so signal rises as player approaches ambush.
            out.player_dist_20952 = (1.0 - dist * CP_64B5A0) as f32;
        }
        if inp.police_item16_i0 == 0
            && dist < CP_64B938
            && inp.speed_limit * CP_64D0E8 < f64::from(inp.player_speed_13100)
            && out.warn_cnt_20944 < 30
        {
            let t = inp.speed_limit - CP_64B6D0;
            let v = inp.player_speed_13100;
            let lvl = if (t + CP_64BB90) * CP_64D0E8 < f64::from(v) {
                3
            } else if (t + CP_64B6F0) * CP_64D0E8 < f64::from(v) {
                2
            } else {
                1
            };
            out.set_speed_fine = true;
            out.fine_limit_6f3488 = t as i32;
            out.fine_speed_6f348c = (f64::from(v) * CP_64D0E0) as i32;
            let n = out.warn_cnt_20944;
            if n == 0 || n >= 20 {
                out.warn_cnt_20944 = 1;
            } else if n > 10 {
                out.warn_cnt_20944 = n - 10;
            }
            out.fine_amount = f64::from(lvl) * CP_64B868;
        }
    }

    #[inline]
    fn push_radio(out: &mut CopStepOutput, cmd: i32) {
        let idx = out.radio_cmd_count;
        if idx < out.radio_cmds.len() {
            out.radio_cmds[idx] = cmd;
            out.radio_cmd_count += 1;
        }
    }

    let mut released = false;
    if inp.kind_21880 == 5 && out.warn_cnt_20944 > 0 && out.warn_cnt_20944 < 20 && dist < CP_64B6A0
    {
        out.d21912 += inp.frame_dt;
        out.i21924 = 1;
        if out.warn_cnt_20944 % 10 == 1 {
            push_radio(&mut out, 0);
            out.warn_stamp_16536 = now_fn();
            out.warn_cnt_20944 += 1;
        }
        if out.warn_cnt_20944 % 10 == 2 {
            let t = out.warn_stamp_16536 + CP_64D0D8;
            if now_fn() > t && inp.player_speed_13100 > CP_64C250 {
                out.warn_stamp_16536 = now_fn();
                if out.warn_cnt_20944 < 10 {
                    push_radio(&mut out, 1);
                    out.warn_cnt_20944 += 1;
                } else {
                    push_radio(&mut out, 0);
                }
            }
        }
        if out.warn_cnt_20944 % 10 == 3 {
            let t = out.warn_stamp_16536 + CP_64D0D0;
            if now_fn() > t && inp.player_speed_13100 > CP_64C250 {
                out.warn_cnt_20944 += 1;
                out.warn_stamp_16536 = now_fn();
            }
        }
        if out.warn_cnt_20944 % 10 == 4 && inp.player_speed_13100 > CP_64C250 {
            let t = out.warn_stamp_16536 + CP_64B728;
            if now_fn() > t {
                out.do_shoot = true;
                out.shoot_spread_k = CP_64B658;
                out.warn_stamp_16536 = now_fn();
            }
        }
        if dist < CP_64BB90 && inp.cop_speed_13100 < CP_64C250 && inp.player_speed_13100 < CP_64C250
        {
            push_radio(&mut out, 2);
            out.warn_cnt_20944 = 0;
        }
        out.do_ambush = true;
        out.ambush_order_b = false;
        out.do_lane = true;
    } else if inp.kind_21880 == 6
        && dist < CP_64B6A0
        && out.warn_cnt_20944 >= 20
        && out.warn_cnt_20944 < 30
    {
        let probe = kind6_probe();
        if probe.vehicle_near_cop {
            out.lane_16500 = 0;
            out.i21924 = 0;
            released = true;
        } else {
            let mut mode = 0;
            if probe.law_cglt1_d0 > CP_64B6A0 {
                mode = 1;
            }
            if probe.law_cglt1_d0 > 0.0 || probe.law_b1 != 0 {
                mode = 2;
            }
            if mode == 1 {
                let t = out.warn_stamp_16536 + CP_64B728;
                if now_fn() > t {
                    out.do_shoot = true;
                    out.shoot_spread_k = CP_64D0B8;
                    out.warn_stamp_16536 = now_fn();
                }
            } else if mode == 2 {
                if out.warn_cnt_20944 % 10 == 1 {
                    push_radio(&mut out, 4);
                    out.warn_stamp_16536 = now_fn();
                    out.warn_cnt_20944 += 1;
                }
                if out.warn_cnt_20944 % 10 == 2 {
                    let t = out.warn_stamp_16536 + CP_64D0D0;
                    if now_fn() > t && inp.player_speed_13100 > CP_64C250 {
                        out.warn_stamp_16536 = now_fn();
                        out.warn_cnt_20944 += 1;
                    }
                }
                if out.warn_cnt_20944 % 10 == 3 && inp.player_speed_13100 > CP_64C250 {
                    let t = out.warn_stamp_16536 + CP_64B728;
                    if now_fn() > t {
                        out.do_shoot = true;
                        out.shoot_spread_k = CP_64D0B8;
                        out.warn_stamp_16536 = now_fn();
                    }
                }
                if dist < CP_64BB90
                    && inp.cop_speed_13100 < CP_64C250
                    && inp.player_speed_13100 < CP_64C250
                {
                    push_radio(&mut out, 3);
                    out.warn_cnt_20944 = 0;
                }
            }
            out.do_ambush = true;
            out.ambush_order_b = true;
            if mode == 0 {
                released = true;
            } else {
                out.do_lane = true;
            }
        }
    } else {
        out.lane_16500 = 0;
        out.i21924 = 0;
        released = true;
    }

    if !released
        && dist < CP_64BB90
        && (inp.player_speed_13100 < CP_64C250 || (rel_v.y > 0.0 && dist > CP_64B6F0))
    {
        out.brake_flags_16488 = (out.brake_flags_16488 | 2) & !1u32;
    } else {
        out.brake_flags_16488 &= !1u32;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steer_shown_damping_and_reverse_flip() {
        let low = car_set_steer_shown(0.5, 0, 5.0, 5.0, 30.0);
        assert!((f64::from(low) - 0.5 * STEER_SCALE).abs() < 1e-5);

        let fast = car_set_steer_shown(1.0, 0, 25.0, 25.0, 30.0);
        assert!((fast - 0.4).abs() < 1e-6);

        let rev = car_set_steer_shown(0.5, 0, 5.0, -5.0, 30.0);
        assert!((rev + low).abs() < 1e-6);
    }

    #[test]
    fn steer_from_swing_and_level_for_height() {
        let s = fx_steer_from_swing(&SteerFromSwingInput {
            wheel_arm_0: [0.0, 2.0, 0.0],
            wheel_arm_2: [0.0, -2.0, 0.0],
            lane_step_16552: 3.5,
            flags_16496: 0,
            speed_13100: 8.0,
            speed_signed_13104: 8.0,
            flag_10060: 0,
            best_gear_speed: 30.0,
            turn_rate_a: 0.05,
            lat_offset_b: 1.0,
            heading_angle_c: 0.2,
        });
        assert!(s.is_finite());

        assert_eq!(fx_level_for_height(0x4000, 1, 7.0, 3.5, 2), (-1, 3.5));
        assert_eq!(fx_level_for_height(0x4000, 2, 7.0, 3.5, 2), (0, 3.5));
        assert_eq!(fx_level_for_height(0, 0, 7.0, 1.0, 0), (0, 3.5));
        assert_eq!(fx_level_for_height(0x80000, 0, 7.0, 1.0, 0), (2, 3.5));
    }

    #[test]
    fn target_speed_and_throttle_brake() {
        let (sp, fb, la) = ai_target_speed_pre_road(0x80, 1, 25.0, 30.0, 100.0);
        assert!(sp > 20.0 && fb > 30.0 && (la - sp * 5.0).abs() < 1e-9);

        let final_sp = ai_target_speed_post_road(&AiTargetSpeedPostInput {
            player_flags: 0,
            f12: 1,
            speed: sp,
            fallback: fb,
            v24: 0.0,
            v32: 1.0,
            v40: 0.0,
            v60: 25.0,
            road_r: 1,
            road_turn: 0.05,
            road_slope: 0.0,
            road_left: 50.0,
        });
        assert!(final_sp > 0.0 && final_sp <= 12.3);

        assert_eq!(
            ai_throttle_brake_apply(&AiThrottleBrakeApplyInput {
                target_speed: 0.05,
                speed_13100: 10.0,
                grip: 0.8,
                throttle_cap: 1.0,
                v56: 0.0,
                steer_10012: 0.0,
                wheel_contact_any: false,
            }),
            (0.0, 1.0)
        );
        let (thr, brk) = ai_throttle_brake_apply(&AiThrottleBrakeApplyInput {
            target_speed: 20.0,
            speed_13100: 5.0,
            grip: 0.8,
            throttle_cap: 1.0,
            v56: 0.5,
            steer_10012: 0.0,
            wheel_contact_any: false,
        });
        assert_eq!((thr, brk), (1.0, 0.0));
    }

    #[test]
    fn driver_step_stuck_and_modes_short_circuit_look_ahead() {
        let mut calls = 0;
        let base = AiDriverStepInput {
            mat16: Mat3x4::IDENTITY,
            ahead_axis: [0.0, 1.0, 0.0],
            up_axis: [0.0, 0.0, 1.0],
            dir: [0.0, 1.0, 0.0],
            player_flags: 0,
            frame_dt: 0.1,
            hw: 4.0,
            v24: 1.0,
            old_lat: 0.5,
            lat_16568: 0.5,
            lane_step_16552: 3.5,
            room_left_16560: -1.0,
            turn_rate: 0.0,
            grip: 0.8,
            throttle_cap: 1.0,
            speed_13100: 10.0, // >= 2.0 -> no stuck look_ahead
            speed_signed_13104: 10.0,
            flag_10060: 0,
            best_gear_speed: 30.0,
            wheel_arm_0: [0.0, 2.0, 0.0],
            wheel_arm_2: [0.0, -2.0, 0.0],
            flags_16496: 0,
            i15320: 1,
            prev_state_16492: 1,
            prev_s10054: 100,
            prev_d16456: 0.0,
            prev_stuck_flag_16428: 0,
            prev_stuck_timer_16440: 0.0,
            prev_brake_mask_16488: 0,
            prev_throttle_9996: 0.0,
            prev_brake_10000: 0.0,
            prev_steer_10012: 0.0,
        };
        let out = ai_driver_step_compute(&base, |_| {
            calls += 1;
            0
        });
        assert_eq!(calls, 0);
        assert!(out.call_throttle_brake);
        assert_eq!(out.state_16492, 1);

        // Stuck > 5s transitions to state 2 (backing out)
        let mut stuck = base;
        stuck.speed_13100 = 0.5;
        stuck.prev_stuck_flag_16428 = 1;
        stuck.prev_stuck_timer_16440 = 6.0;
        let out2 = ai_driver_step_compute(&stuck, |_| {
            calls += 1;
            0
        });
        assert_eq!(out2.state_16492, 2);
        assert_eq!(out2.s10054, 20);
        assert_eq!(calls, 2); // stuck check + state 2 termination check

        // State 0 via 0x800_0000 brake mask when |lat| < 0.5
        let mut park = base;
        park.player_flags = 0x800_0000;
        park.lat_16568 = 0.2;
        let out_park = ai_driver_step_compute(&park, |_| 0);
        assert_eq!(out_park.state_16492, 0);
        assert_ne!(out_park.brake_mask_16488 & 4, 0);
        assert_eq!(out_park.throttle_9996, 0.0);
        assert!((out_park.brake_10000 - 0.8).abs() < 1e-6);

        // State 3 turnaround when facing opposite direction (dot <= 0)
        let mut turn = base;
        turn.dir = [0.0, -1.0, 0.0];
        turn.speed_13100 = 3.0;
        let out_turn = ai_driver_step_compute(&turn, |_| 0);
        assert_eq!(out_turn.state_16492, 3);
        assert!(!out_turn.call_throttle_brake);
        assert_eq!(out_turn.throttle_9996, 1.0);

        // State 1 off-lane obstacle avoidance: r & 8 (full brake) vs r & 1 (steer left)
        let mut obs = base;
        obs.old_lat = 10.0;
        let out_stop = ai_driver_step_compute(&obs, |_| 8);
        assert!(!out_stop.call_throttle_brake);
        assert_eq!(out_stop.brake_10000, 1.0);
        assert_eq!(out_stop.throttle_9996, 0.0);

        let out_dodge = ai_driver_step_compute(&obs, |_| 1);
        assert!(!out_dodge.call_throttle_brake);
        assert_eq!(out_dodge.brake_10000, 0.0);
        assert_eq!(out_dodge.throttle_9996, 0.3);
        assert!(out_dodge.steer_10012 < 0.0);
    }

    #[test]
    fn cop_step_speeding_warnings_shoot_and_helpers() {
        let mut clock = 1000.0;
        let mut probe_calls = 0;
        let inp = CopStepInput {
            kind_21880: 5,
            player_mat: Mat3x4::IDENTITY,
            cop_pos: [0.0, 25.0, 0.0],
            cop_working_order: 0.9,
            cop_player_flags: 0x80000,
            speed_limit: 60.0,
            police_item16_i0: 0,
            player_speed_13100: 30.0, // 108 km/h > 60/3.6 -> level 3 fine
            cop_speed_13100: 25.0,
            warn_cnt_20944: 0,
            warn_stamp_16536: 0.0,
            frame_dt: 0.05,
            prev_d21912: 0.0,
            prev_i21924: 0,
            prev_lane_16500: 0,
            prev_brake_flags_16488: 0,
        };
        let out = cop_step_compute(
            &inp,
            || {
                clock += 1.0;
                clock
            },
            || {
                probe_calls += 1;
                CopKind6Probe::default()
            },
        );
        assert_eq!(probe_calls, 0);
        assert!(out.set_speed_fine);
        assert_eq!(out.fine_amount, 750.0);
        assert_eq!(out.warn_cnt_20944, 2); // 0 -> 1 (speeding) -> radio(0) -> 2
        assert_eq!(out.radio_cmd_count, 1);
        assert_eq!(out.radio_cmds[0], 0);
        assert!(out.do_ambush && out.do_lane);
        assert_eq!(out.brake_flags_16488 & 2, 2);

        // Broken-down cop stops (working_order <= 0.3)
        let mut broken = inp;
        broken.cop_working_order = 0.2;
        broken.prev_brake_flags_16488 = 2;
        let out_b = cop_step_compute(&broken, || 0.0, CopKind6Probe::default);
        assert_eq!(out_b.brake_flags_16488, 1);
        assert_eq!(out_b.i21924, 0);
        assert_eq!(out_b.lane_16500, 0);

        // Kind 5 shooting path (warn_cnt % 10 == 4)
        let mut shoot5 = inp;
        shoot5.cop_player_flags = 0;
        shoot5.warn_cnt_20944 = 4;
        shoot5.warn_stamp_16536 = 0.0;
        let out_s5 = cop_step_compute(&shoot5, || 500.0, CopKind6Probe::default);
        assert!(out_s5.do_shoot);
        assert!((out_s5.shoot_spread_k - CP_64B658).abs() < 1e-12);

        // Kind 6 far away (>= 100.0) MUST NOT invoke kind6_probe
        let mut k6_far = inp;
        k6_far.kind_21880 = 6;
        k6_far.cop_pos = [0.0, 200.0, 0.0];
        k6_far.warn_cnt_20944 = 21;
        let _ = cop_step_compute(
            &k6_far,
            || 500.0,
            || {
                probe_calls += 1;
                CopKind6Probe::default()
            },
        );
        assert_eq!(
            probe_calls, 0,
            "kind == 6 with dist >= 100 must short-circuit probe"
        );

        // Kind 6 close: mode 2 radio(4) -> 22, then mode 2 stopped radio(3) -> 0, and shoot at 23
        let mut k6 = k6_far;
        k6.cop_pos = [0.0, 25.0, 0.0];
        let out_k6_r4 = cop_step_compute(
            &k6,
            || 1000.0,
            || {
                probe_calls += 1;
                CopKind6Probe {
                    vehicle_near_cop: false,
                    law_cglt1_d0: 50.0,
                    law_b1: 0,
                }
            },
        );
        assert_eq!(probe_calls, 1);
        assert_eq!(out_k6_r4.warn_cnt_20944, 22);
        assert_eq!(out_k6_r4.radio_cmd_count, 1);
        assert_eq!(out_k6_r4.radio_cmds[0], 4);
        assert!(out_k6_r4.do_ambush && out_k6_r4.ambush_order_b && out_k6_r4.do_lane);

        // Kind 6 shooting at warn_cnt == 23
        k6.warn_cnt_20944 = 23;
        k6.warn_stamp_16536 = 0.0;
        let out_k6_s = cop_step_compute(
            &k6,
            || 500.0,
            || CopKind6Probe {
                vehicle_near_cop: false,
                law_cglt1_d0: 0.0,
                law_b1: 1,
            },
        );
        assert!(out_k6_s.do_shoot);
        assert!((out_k6_s.shoot_spread_k - CP_64D0B8).abs() < 1e-12);

        // Kind 6 stopped player + stopped cop -> radio(3) and warn_cnt = 0
        k6.player_speed_13100 = 0.2;
        k6.cop_speed_13100 = 0.2;
        let out_k6_stop = cop_step_compute(
            &k6,
            || 500.0,
            || CopKind6Probe {
                vehicle_near_cop: false,
                law_cglt1_d0: 10.0,
                law_b1: 0,
            },
        );
        assert_eq!(out_k6_stop.warn_cnt_20944, 0);
        assert_eq!(out_k6_stop.radio_cmd_count, 1);
        assert_eq!(out_k6_stop.radio_cmds[0], 3);

        assert_eq!(
            cop_lane_select(&Mat3x4::IDENTITY, [0.0, 1.0, 0.0], [0.0, 10.0, 0.0], 10.0),
            0
        );
        assert!(cop_ambush_check(&Mat3x4::IDENTITY, [0.0, 10.0, 0.0], false));
        let (from, to) = cop_shoot_ray([0.0, 0.0, 0.0], [0.0, 10.0, 0.0], 0.001, 50);
        assert_eq!(from, [0.0, 0.0, 0.0]);
        assert!((to[1] - 300.0).abs() < 1e-4);
    }

    #[test]
    fn cop_step_ambush_radar_signal_rises_on_approach() {
        let base = CopStepInput {
            kind_21880: 5,
            player_mat: Mat3x4::IDENTITY,
            cop_pos: [0.0, 90.0, 0.0],
            cop_working_order: 0.9,
            cop_player_flags: 0x80000,
            speed_limit: 60.0,
            police_item16_i0: 0,
            player_speed_13100: 10.0,
            cop_speed_13100: 0.0,
            warn_cnt_20944: 0,
            warn_stamp_16536: 0.0,
            frame_dt: 0.05,
            prev_d21912: 0.0,
            prev_i21924: 0,
            prev_lane_16500: 0,
            prev_brake_flags_16488: 0,
        };
        let eval = |y: f32| {
            let mut inp = base;
            inp.cop_pos = [0.0, y, 0.0];
            cop_step_compute(&inp, || 0.0, CopKind6Probe::default)
        };

        let out_far_out = eval(100.0);
        assert!(!out_far_out.set_player_dist_20952);

        let out_90 = eval(90.0);
        let out_50 = eval(50.0);
        let out_10 = eval(10.0);
        assert!(
            out_90.set_player_dist_20952
                && out_50.set_player_dist_20952
                && out_10.set_player_dist_20952
        );
        assert!((out_90.player_dist_20952 - 0.1).abs() < 1e-5);
        assert!((out_50.player_dist_20952 - 0.5).abs() < 1e-5);
        assert!((out_10.player_dist_20952 - 0.9).abs() < 1e-5);
    }
}
