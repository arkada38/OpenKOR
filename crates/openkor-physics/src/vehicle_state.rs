//! Pure-Rust vehicle sleep, working order, control/wheel sums, cargo tank limiters,
//! hit damage/event solvers, leader-follow decisions, and 58-byte network state packing.
//!
//! 1:1 original parity for `src/truck/vehicle.cpp`.

use openkor_math::{Mat3x4, Vec3, safe_sqrt};

use crate::vehicle_physics::angle_f2pi;
use crate::{le_or_unordered, lt_or_unordered};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const SL_64B5A0: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
const CS_64B658: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
const CS_64F7B8: f64 = f64::from_bits(0x3f70_624d_d2f1_a9fc); // 0.004

const WO_64B6E0: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5
const WO_64B5B8: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
const WO_64D318: f64 = f64::from_bits(0x3fe3_3333_3333_3333); // 0.6
const WO_64D0F0: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
const WO_64B670: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0

const EF_64B840: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
const EF_64D318: f64 = f64::from_bits(0x3fe3_3333_3333_3333); // 0.6
const EF_64B898: f64 = f64::from_bits(0x3fe9_9999_9999_999a); // 0.8
const EF_64CA78: f64 = f64::from_bits(0x3fd9_9999_9999_999a); // 0.4
const EF_64C320: f32 = f32::from_bits(0x40a0_0000); // 5.0
const EF_64C32C: f32 = f32::from_bits(0x41a0_0000); // 20.0
const EF_64C938: f32 = f32::from_bits(0xbf80_0000); // -1.0
const EF_64F744: f32 = f32::from_bits(0xbeaa_aaab); // -1/3

const DH_64C320: f32 = f32::from_bits(0x40a0_0000); // 5.0
const DH_64C970: f32 = f32::from_bits(0x3dcc_cccd); // 0.1
const DH_64C450: f32 = f32::from_bits(0x4120_0000); // 10.0
const DH_64B5A0: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
const DH_64D338: f64 = f64::from_bits(0x3fa9_9999_9999_999a); // 0.05
const DH_64B670: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0
const DH_64B840: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2

const VH_64D4E8: f32 = f32::from_bits(0x4170_0000); // 15.0
const VH_64B5B8: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
const VH_64B840: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
const VH_64C40C: f32 = f32::from_bits(0x4000_0000); // 2.0
const VH_64F7B0: f32 = f32::from_bits(0x420c_0000); // 35.0
const VH_64C32C: f32 = f32::from_bits(0x41a0_0000); // 20.0
const VH_64D0F0: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
const VH_64C450: f32 = f32::from_bits(0x4120_0000); // 10.0
const VH_64ED88: f32 = f32::from_bits(0x3d23_d70a); // 0.04
const VH_64ED80: f64 = f64::from_bits(0x3fee_b851_eb85_1eb8); // 0.96
const VH_64B670: f64 = f64::from_bits(0x3ff0_0000_0000_0000); // 1.0
const VH_64C320: f32 = f32::from_bits(0x40a0_0000); // 5.0
const VH_64ED78: f64 = f64::from_bits(0x3fe6_9fbe_8000_0000); // ~0.707
const VH_64B6E0: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5
const VH_64F7A8: f64 = f64::from_bits(0x3feb_b645_a000_0000); // ~0.866
const VH_64F7A0: f64 = f64::from_bits(0xbfeb_b645_a000_0000); // ~-0.866
const VH_DEBRIS_FLAG_SIZE: f32 = f32::from_bits(0x3e66_6667);

const FL_64F730: f32 = f32::from_bits(0x4461_0000); // 900.0
const FL_64F738: f64 = f64::from_bits(0x40b9_0000_0000_0000); // 6400.0
const FL_64B668: f64 = f64::from_bits(0x3ff8_0000_0000_0000); // 1.5

const PK_64D680: f32 = f32::from_bits(0xbe80_0000); // -0.25
const PK_64F508: f32 = f32::from_bits(0x44ff_e000); // 2047.0
const PK_64F500: f64 = f64::from_bits(0x3fd4_5f30_6dc9_c883); // 1/pi
const PK_64B780: f64 = f64::from_bits(0x4024_0000_0000_0000); // 10.0
const PK_64F4F8: f64 = f64::from_bits(0x4054_4ad2_5cec_601a); // 255 / (2*pi) * 2
const PK_64F4F0: f64 = f64::from_bits(0x405f_c000_0000_0000); // 127.0
const PK_64F4E8: f64 = f64::from_bits(0x4004_6666_6666_6666); // 2.55
const PK_64C268: f32 = f32::from_bits(0x3c23_d70a); // 0.01
const PK_64EBA0: f64 = f64::from_bits(0x406f_e000_0000_0000); // 255.0
const PK_WHEEL_ANG_LIM: f32 = f32::from_bits(1078530011); // ~pi
const PK_WHEEL_LOAD_LIM: f32 = f32::from_bits(1060320051); // 0.7
const PK_BODY_ANG_LIM: f32 = f32::from_bits(1078530000);

// ---------------------------------------------------------------------------
// Basic clamping and weighted sums
// ---------------------------------------------------------------------------

/// Clamps `x` to `[-lim, lim]` (`Clamp542250`).
#[must_use]
#[inline]
pub fn clamp_542250(x: f32, lim: f32) -> f64 {
    if x < -lim {
        return f64::from(-lim);
    }
    if x <= lim {
        return f64::from(x);
    }
    f64::from(lim)
}

/// Weighted sum of 4 damage controls (`Car_ControlSum4`).
#[must_use]
pub fn car_control_sum4(parts: [f32; 4], weights: [f32; 4]) -> f64 {
    let v = f64::from(parts[1]).abs() * f64::from(weights[1])
        + f64::from(parts[0]).abs() * f64::from(weights[0]);
    let v = v + f64::from(parts[3]).abs() * f64::from(weights[3]);
    v + f64::from(parts[2]).abs() * f64::from(weights[2])
}

/// Weighted sum of 9 damage controls (`Car_ControlSum9`).
#[must_use]
pub fn car_control_sum9(parts: [f32; 9], weights: [f32; 9]) -> f64 {
    let mut v = 0.0_f64;
    for k in 0..9 {
        v += f64::from(parts[k]) * f64::from(weights[k]);
    }
    v
}

/// Weighted sum of wheel loads (`Car_WheelLoads`).
#[must_use]
pub fn car_wheel_loads(
    wheel_count: usize,
    load_a_15752: &[f32],
    load_b_15912: &[f32],
    weights_a_10512: &[f32],
    weights_b_10544: &[f32],
) -> f64 {
    let n = wheel_count
        .min(load_a_15752.len())
        .min(load_b_15912.len())
        .min(weights_a_10512.len())
        .min(weights_b_10544.len());
    let mut v = 0.0_f64;
    for i in 0..n {
        v += f64::from(load_a_15752[i]).abs() * f64::from(weights_a_10512[i]);
        v += f64::from(load_b_15912[i]).abs() * f64::from(weights_b_10544[i]);
    }
    v
}

/// Weighted sum of wheel values at +15592 (`Car_WheelSum`).
#[must_use]
pub fn car_wheel_sum(wheel_count: usize, vals_15592: &[f32], weights_10480: &[f32]) -> f64 {
    let n = wheel_count.min(vals_15592.len()).min(weights_10480.len());
    let mut v = 0.0_f64;
    for i in 0..n {
        v += f64::from(vals_15592[i]).abs() * f64::from(weights_10480[i]);
    }
    v
}

// ---------------------------------------------------------------------------
// CarEffect_Curve
// ---------------------------------------------------------------------------

/// Intensity curve of a car effect (`CarEffect_Curve`), returning `(a, b, value)`.
#[must_use]
pub fn car_effect_curve(t: f32, kind: i32) -> (f32, f32, f64) {
    match kind {
        1 | 2 => {
            let k = if kind == 1 { EF_64D318 } else { EF_64B898 };
            let a = (f64::from(t) * k / f64::from(t + EF_64C320) + EF_64B840) as f32;
            let b = (f64::from(t) * EF_64CA78 / f64::from(t + EF_64C32C) + EF_64D318) as f32;
            (a, b, f64::from(a))
        }
        4 => {
            let val = f64::from(t * t * EF_64C938).exp();
            (1.0, 0.0, val)
        }
        3 => {
            let val = f64::from(t * EF_64F744).exp();
            (1.0, 1.0, val)
        }
        _ => (0.0, 0.0, 0.0),
    }
}

// ---------------------------------------------------------------------------
// Car_WorkingOrder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct WorkingOrderInput {
    pub has_fuel_flag_20608: i32,
    pub fuel_548: f32,
    pub repair_state: i32,
    pub damage_steps: [i32; 9],
    pub damage_max_steps: [i32; 9],
}

/// Computes vehicle working order in `[0.0, 1.0]` (`Car_WorkingOrder`).
#[must_use]
pub fn car_working_order(inp: &WorkingOrderInput) -> f64 {
    let mut x = inp.has_fuel_flag_20608 as f32;
    if f64::from(inp.fuel_548) < WO_64B6E0 {
        x = if inp.fuel_548 < 0.0 {
            0.0
        } else {
            (f64::from(inp.fuel_548) + f64::from(inp.fuel_548)) as f32
        };
    }
    let y = if inp.repair_state != 0 {
        0.0_f32
    } else {
        1.0_f32
    };
    let mut m = if y < x { y } else { x };
    const K: [f64; 9] = [
        WO_64B5B8, WO_64B6E0, WO_64B6E0, WO_64B6E0, WO_64D318, WO_64D318, WO_64D0F0, WO_64D0F0,
        WO_64D0F0,
    ];
    let mut p = 0.0_f32;
    for j in 0..9 {
        let mut r = f64::from(inp.damage_steps[j]) / f64::from(inp.damage_max_steps[j]);
        if r < 0.0 {
            r = -r;
        }
        let q = (WO_64B670 - r * K[j]) as f32;
        if q < m {
            m = q;
        }
        p = if j != 0 {
            ((f64::from(q) + 1.0) * f64::from(p) * WO_64B6E0) as f32
        } else {
            ((f64::from(q) + 1.0) * WO_64B6E0) as f32
        };
    }
    if p < m {
        m = p;
    }
    if m < 0.0 {
        m = 0.0;
    }
    f64::from(m)
}

// ---------------------------------------------------------------------------
// Car_CanSleep
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct SleepNeighbor {
    pub active_1204: bool,
    pub pos_3336: [f32; 3],
    pub vel_3300: [f32; 3],
    pub radius_3272: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CarCanSleepInput {
    pub held_1220: i32,
    pub has_cab: bool,
    pub cab_throttle_9996: f32,
    pub cab_active_13416: i32,
    pub cab_steer_10012: f32,
    pub cab_brake_10000: f32,
    pub cab_gear_10004: i16,
    pub cab_flag_10006: i16,
    pub stored_throttle_20528: f32,
    pub stored_steer_20532: f32,
    pub stored_brake_20536: f32,
    pub stored_gear_20540: i32,
    pub stored_flag_20544: i32,
    pub stored_sync_20548: [f32; 3],
    pub cur_sync_20676: [f32; 3],
    pub stored_pos_20560: [f32; 3],
    pub cur_pos_552: [f32; 3],
    pub stored_vel_20572: [f32; 3],
    pub cur_vel_432: [f32; 3],
    pub stored_spin_20584: [f32; 3],
    pub cur_spin_444: [f32; 3],
    pub radius_3288: f32,
    pub frame_dt: f32,
    pub neighbors: [SleepNeighbor; 6],
}

#[inline]
fn diff_sq(a: [f32; 3], b: [f32; 3]) -> f64 {
    let d = Vec3::new(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    d.length_sq()
}

/// Checks whether a car may enter the sleep state (`Car_CanSleep`).
#[must_use]
pub fn car_can_sleep(inp: &CarCanSleepInput) -> bool {
    if inp.held_1220 != 0 {
        return false;
    }
    if inp.has_cab {
        if f64::from(inp.cab_throttle_9996) > SL_64B5A0 || inp.cab_active_13416 != 0 {
            return false;
        }
        if inp.stored_throttle_20528 != inp.cab_throttle_9996
            || inp.stored_steer_20532 != inp.cab_steer_10012
            || inp.stored_brake_20536 != inp.cab_brake_10000
            || inp.stored_gear_20540 != i32::from(inp.cab_gear_10004)
            || inp.stored_flag_20544 != i32::from(inp.cab_flag_10006)
        {
            return false;
        }
    }
    let vel = Vec3::new(inp.cur_vel_432[0], inp.cur_vel_432[1], inp.cur_vel_432[2]);
    if diff_sq(inp.stored_sync_20548, inp.cur_sync_20676) > CS_64B658
        || diff_sq(inp.stored_pos_20560, inp.cur_pos_552) > CS_64B658
        || diff_sq(inp.stored_vel_20572, inp.cur_vel_432) > SL_64B5A0
        || diff_sq(inp.stored_spin_20584, inp.cur_spin_444) > CS_64F7B8
        || vel.length_sq() > SL_64B5A0
    {
        return false;
    }
    let dt = inp.frame_dt;
    for nb in &inp.neighbors {
        if !nb.active_1204 {
            continue;
        }
        let rp = Vec3::new(
            nb.pos_3336[0] - inp.cur_pos_552[0],
            nb.pos_3336[1] - inp.cur_pos_552[1],
            nb.pos_3336[2] - inp.cur_pos_552[2],
        );
        let vx = f64::from(nb.vel_3300[0]) - f64::from(inp.cur_vel_432[0]);
        let vy = nb.vel_3300[1] - inp.cur_vel_432[1];
        let vz = nb.vel_3300[2] - inp.cur_vel_432[2];
        let rv = Vec3::new((vx * f64::from(dt)) as f32, vy * dt, vz * dt);
        let a = rp.length() as f32;
        if rv.length() + f64::from(nb.radius_3272) + f64::from(inp.radius_3288) > f64::from(a) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Cargo tank limiters: Tanks_Fill, Limit_Share, Obj5569c0_Take
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CargoHoldState {
    pub cap2_16: f32,
    pub cap1_20: f32,
    pub level2_24: f32,
    pub floor2_28: f32,
    pub buf2_32: f32,
    pub level1_36: f32,
    pub flag_40: i32,
}

/// Pours `*a` into tank 1 and `*b` into tank 2 (`Tanks_Fill`), returning `0`/`1`/`2`.
pub fn tanks_fill(st: &mut CargoHoldState, a: &mut f32, b: &mut f32) -> i32 {
    if le_or_unordered(*a, 0.0) || le_or_unordered(*b, 0.0) {
        return 0;
    }
    if *b > st.floor2_28 {
        st.level2_24 += st.buf2_32;
        *b -= st.buf2_32;
        st.buf2_32 = 0.0;
    } else {
        st.buf2_32 -= *b;
        st.level2_24 += *b;
        *b = 0.0;
    }
    let r1 = (st.cap1_20 - st.level1_36) / *a;
    let r2 = (st.cap2_16 - st.level2_24) / *b;
    let mut t = 1.0_f64;
    let mut full = 0;
    if r1 < 1.0 || r2 < 1.0 {
        if r1 < r2 {
            t = f64::from(r1);
            full = 1;
        } else {
            t = f64::from(r2);
            full = 2;
        }
    }
    st.level1_36 = (t * f64::from(*a) + f64::from(st.level1_36)) as f32;
    st.level2_24 = (t * f64::from(*b) + f64::from(st.level2_24)) as f32;
    if st.level1_36 > st.cap1_20 {
        st.level1_36 = st.cap1_20;
    }
    if st.level2_24 > st.cap2_16 {
        st.level2_24 = st.cap2_16;
    }
    st.flag_40 = 0;
    *a = (f64::from(*a) - t * f64::from(*a)) as f32;
    *b = (f64::from(*b) - t * f64::from(*b)) as f32;
    full
}

/// Takes what it can of demands `*a` and `*b` in one ratio (`Limit_Share`), returning `0`/`1`/`2`.
pub fn limit_share(st: &mut CargoHoldState, a: &mut f32, b: &mut f32) -> i32 {
    if le_or_unordered(*a, 0.0) || le_or_unordered(*b, 0.0) {
        st.level1_36 = 0.0;
        st.level2_24 = 0.0;
        st.buf2_32 = st.floor2_28;
        return 0;
    }
    let bv = f64::from(*b);
    st.buf2_32 = 0.0;
    if bv < f64::from(st.floor2_28) {
        st.buf2_32 = (f64::from(st.floor2_28) - bv) as f32;
    }
    let big_b = bv + f64::from(st.buf2_32);
    let r1 = (f64::from(st.cap1_20) / f64::from(*a)) as f32;
    let r2 = (f64::from(st.cap2_16) / big_b) as f32;
    let mut k = 1.0_f64;
    let mut which = 0;
    if r1 < 1.0 || r2 < 1.0 {
        if r1 < r2 {
            k = f64::from(r1);
            which = 1;
        } else {
            k = f64::from(r2);
            which = 2;
        }
    }
    st.level1_36 = (k * f64::from(*a)) as f32;
    let t = k * big_b - f64::from(st.buf2_32);
    st.level2_24 = t as f32;
    if st.level1_36 > st.cap1_20 {
        st.level1_36 = st.cap1_20;
    }
    if t > f64::from(st.cap2_16) {
        st.level2_24 = st.cap2_16;
    }
    *a = (f64::from(*a) - f64::from(st.level1_36)) as f32;
    *b = (f64::from(*b) - f64::from(st.level2_24)) as f32;
    st.flag_40 = 0;
    which
}

/// Takes fraction `t` (clamped to `<= 1.0`) of tank levels into `(*a, *b)` (`Obj5569c0_Take`).
pub fn cargo_take(st: &mut CargoHoldState, mut t: f32, a: &mut f32, b: &mut f32) {
    if le_or_unordered(t, 0.0) {
        return;
    }
    if t > 1.0 {
        t = 1.0;
    }
    *a = t * st.level1_36;
    *b = t * st.level2_24;
    st.level1_36 -= *a;
    let left = f64::from(st.level2_24) - f64::from(*b);
    st.level2_24 = left as f32;
    if lt_or_unordered(left, f64::from(st.floor2_28)) {
        st.buf2_32 = (f64::from(st.floor2_28) - left) as f32;
    }
}

// ---------------------------------------------------------------------------
// Car_HitEvents
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct CarHitEventsInput {
    pub has_live_body_13484_eq_1: bool,
    pub has_hit_908: bool,
    pub hit_is_moving_body: bool,
    pub mat_612: [f32; 12],
    pub mat_660_rot: [f32; 9],
    pub mat_516_rot: [f32; 9],
    pub inertia_404: [f32; 3],
    pub vel_432: [f32; 3],
    pub prev_vel_468: [f32; 3],
    pub spin_444: [f32; 3],
    pub torque_480: [f32; 3],
    pub contact_point_980: [f32; 3],
    pub contact_normal_992: [f32; 3],
    pub scrape_thresh_904: f32,
    pub cab_active_13124: i32,
    pub driven_wheels_10428: i32,
    pub mass_412: f32,
    pub part_damages_15336: [i32; 8],
    pub pos_536: [f32; 3],
    pub hit_mode_1428: i32,
    pub hit_strength_1432: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CarHitEventsOutput {
    pub slot_mask: u32,
    pub slot_strength: [f32; 10],
    pub slot_pos: [[f32; 3]; 10],
    pub send_lamps: bool,
}

/// Evaluates hit event slots (`0..=3`, `7`, `8`/`9`) and whether to send lamps (`Car_HitEvents`).
#[must_use]
pub fn car_hit_events_compute(inp: &CarHitEventsInput) -> CarHitEventsOutput {
    let mut out = CarHitEventsOutput::default();
    if !inp.has_live_body_13484_eq_1 {
        return out;
    }

    let mut any = false;
    if inp.has_hit_908 {
        let m660 = &inp.mat_660_rot;
        let tq = inp.torque_480;
        let q = Vec3::new(
            (f64::from(m660[3]) * f64::from(tq[1])
                + f64::from(m660[6]) * f64::from(tq[2])
                + f64::from(m660[0]) * f64::from(tq[0])) as f32,
            (f64::from(m660[4]) * f64::from(tq[1])
                + f64::from(m660[7]) * f64::from(tq[2])
                + f64::from(m660[1]) * f64::from(tq[0])) as f32,
            (f64::from(m660[5]) * f64::from(tq[1])
                + f64::from(m660[8]) * f64::from(tq[2])
                + f64::from(m660[2]) * f64::from(tq[0])) as f32,
        );
        any = true;
        let w = q.div_components(Vec3::new(
            inp.inertia_404[0],
            inp.inertia_404[1],
            inp.inertia_404[2],
        ));
        let r1 = Vec3::new(
            inp.vel_432[0] - inp.prev_vel_468[0],
            inp.vel_432[1] - inp.prev_vel_468[1],
            inp.vel_432[2] - inp.prev_vel_468[2],
        );
        let r2 = Vec3::new(
            inp.spin_444[0] - w.x,
            inp.spin_444[1] - w.y,
            inp.spin_444[2] - w.z,
        );
        let l1 = r1.length() as f32;
        let m =
            ((r2.length() * f64::from(DH_64C320) + f64::from(l1)) * f64::from(DH_64C970)) as f32;
        let mut mm = if inp.hit_is_moving_body {
            if m < 1.0 {
                safe_sqrt(safe_sqrt(f64::from(m) + f64::from(m)))
            } else {
                f64::from(m)
            }
        } else {
            f64::from(m) - DH_64B5A0
        };
        if mm < DH_64D338 {
            return out;
        }

        let c = inp.contact_point_980;
        let m612 = &inp.mat_612;
        let px = (f64::from(m612[6]) * f64::from(c[2])
            + f64::from(m612[3]) * f64::from(c[1])
            + f64::from(c[0]) * f64::from(m612[0])
            + f64::from(m612[9])) as f32;
        let py = (f64::from(m612[1]) * f64::from(c[0])
            + f64::from(m612[7]) * f64::from(c[2])
            + f64::from(m612[4]) * f64::from(c[1])
            + f64::from(m612[10])) as f32;
        let pz = f64::from(m612[2]) * f64::from(c[0])
            + f64::from(m612[8]) * f64::from(c[2])
            + f64::from(m612[5]) * f64::from(c[1])
            + f64::from(m612[11]);

        let sp = inp.spin_444;
        let cx = (pz * f64::from(sp[1]) - f64::from(py) * f64::from(sp[2])) as f32;
        let cy = f64::from(px) * f64::from(sp[2]) - pz * f64::from(sp[0]);
        let cz = (f64::from(py) * f64::from(sp[0]) - f64::from(px) * f64::from(sp[1])) as f32;

        let vx = cx + inp.vel_432[0];
        let vy = cy + f64::from(inp.vel_432[1]);
        let vz = f64::from(cz) + f64::from(inp.vel_432[2]);

        let m516 = &inp.mat_516_rot;
        let v = [
            (vz * f64::from(m516[6]) + vy * f64::from(m516[3]) + f64::from(vx) * f64::from(m516[0]))
                as f32,
            (vz * f64::from(m516[7]) + vy * f64::from(m516[4]) + f64::from(vx) * f64::from(m516[1]))
                as f32,
            (vz * f64::from(m516[8]) + vy * f64::from(m516[5]) + f64::from(vx) * f64::from(m516[2]))
                as f32,
        ];
        if mm > DH_64B670 {
            mm = 1.0;
        }
        let hn = inp.contact_normal_992;
        let dn = f64::from(hn[2]) * f64::from(v[2])
            + f64::from(hn[1]) * f64::from(v[1])
            + f64::from(hn[0]) * f64::from(v[0]);
        if f64::from(inp.scrape_thresh_904) * DH_64B840 > dn.abs() {
            out.slot_mask |= 1 << 3;
            out.slot_strength[3] = 1.0;
            out.slot_pos[3] = c;
        }
        let ax = f64::from(px).abs();
        let slot = if f64::from(py) > ax && l1 < DH_64C320 {
            0
        } else if -ax > f64::from(py) {
            2
        } else {
            1
        };
        out.slot_mask |= 1 << slot;
        out.slot_strength[slot] = mm as f32;
        out.slot_pos[slot] = c;
    }

    if inp.cab_active_13124 == 0 {
        any = true;
        let n = inp.driven_wheels_10428.clamp(0, 8) as usize;
        if n > 0 {
            let k = f64::from(inp.mass_412) * f64::from(DH_64C450);
            let mut hit = false;
            let mut acc = 0.0_f64;
            for &d in inp.part_damages_15336.iter().take(n) {
                if d > 0 {
                    hit = true;
                }
                acc += f64::from(d) / k;
            }
            if hit {
                if acc > 1.0 {
                    acc = 1.0;
                }
                out.slot_mask |= 1 << 7;
                out.slot_strength[7] = acc as f32;
                out.slot_pos[7] = inp.pos_536;
            }
        }
    }

    let mode = inp.hit_mode_1428;
    if mode == 1 || mode == 4 || mode == 5 || mode == 6 {
        let k = if mode == 5 || mode == 6 { 9 } else { 8 };
        out.slot_mask |= 1 << k;
        out.slot_strength[k] = if inp.hit_strength_1432 > 1.0 {
            1.0
        } else {
            inp.hit_strength_1432
        };
        out.slot_pos[k] = inp.contact_point_980;
        out.send_lamps = true;
    } else if any {
        out.send_lamps = true;
    }
    out
}

// ---------------------------------------------------------------------------
// Car_Hit — planning + debris velocity/size/kind
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct CarHitPlanInput {
    pub ramp_value: f64,
    pub point: [f32; 3],
    pub dir: [f32; 3],
    pub mass_412: f32,
    pub has_cab: bool,
    pub hit_has_other_body: bool,
    pub hit_normal_z: f32,
    pub spark_flag_10808: i32,
    pub model_kind_2280: i32,
    pub flags_20900: u32,
    pub has_hit_908: i32,
    pub fuel_548: f32,
    pub mat_612: [f32; 12],
    pub half_damage_21556: i32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CarHitDamageEntry {
    pub part_idx: i32,
    pub amount: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CarHitPlanOutput {
    pub impulse: [f32; 3],
    pub l_val: f32,
    pub kill_engine: bool,
    pub set_spark_point: bool,
    pub proceed_after_vcall: bool,
    pub start_fire_effect: bool,
    pub local_v: [f32; 3],
    pub strength: f32,
    pub skip_body_damage: bool,
    pub front_entry_count: usize,
    pub total_entry_count: usize,
    pub entries: [CarHitDamageEntry; 10],
}

/// Computes hit impulse scaling, fire trigger, local hit vector, strength curve, and directional
/// damage schedule (`Car_Hit` / parts 1-2).
#[must_use]
pub fn car_hit_plan(inp: &CarHitPlanInput) -> CarHitPlanOutput {
    let mut out = CarHitPlanOutput::default();
    let imp = Vec3::new(
        (inp.ramp_value * f64::from(inp.dir[0])) as f32,
        (inp.ramp_value * f64::from(inp.dir[1])) as f32,
        (inp.ramp_value * f64::from(inp.dir[2])) as f32,
    );
    out.impulse = [imp.x, imp.y, imp.z];
    let l = imp.length() / f64::from(inp.mass_412);
    let lf = l as f32;
    out.l_val = lf;
    out.kill_engine = l > f64::from(VH_64D4E8);
    out.set_spark_point = inp.has_cab
        && l > VH_64B5B8
        && !inp.hit_has_other_body
        && f64::from(inp.hit_normal_z).abs() < VH_64B840
        && inp.spark_flag_10808 == 0;
    if l < f64::from(VH_64C40C) {
        return out;
    }
    out.proceed_after_vcall = true;

    let mut k = 1.0_f32;
    if inp.model_kind_2280 == 3 {
        k = if inp.hit_has_other_body { 0.1 } else { 0.2 };
    }
    if (inp.flags_20900 & 0x100) != 0
        && inp.has_hit_908 != 0
        && !inp.hit_has_other_body
        && (f64::from(k) * f64::from(VH_64F7B0) < f64::from(lf)
            || (f64::from(k) * f64::from(VH_64C32C) < f64::from(lf)
                && f64::from(inp.fuel_548) < VH_64D0F0))
    {
        out.start_fire_effect = true;
    }

    let x = f64::from(lf) - f64::from(VH_64C40C);
    let y_exp = (x - f64::from(VH_64C450)) * f64::from(VH_64ED88);
    let w = VH_64B670 - (-(y_exp * y_exp)).exp() * VH_64ED80;
    let strength = (((x * f64::from(VH_64D4E8)) / (x + f64::from(VH_64C320)) + 1.0) * w * x) as f32;
    out.strength = strength;

    let m = &inp.mat_612;
    let p = inp.point;
    let v = Vec3::new(
        (f64::from(m[3]) * f64::from(p[1])
            + f64::from(m[6]) * f64::from(p[2])
            + f64::from(m[0]) * f64::from(p[0])
            + f64::from(m[9])) as f32,
        (f64::from(m[1]) * f64::from(p[0])
            + f64::from(m[4]) * f64::from(p[1])
            + f64::from(m[7]) * f64::from(p[2])
            + f64::from(m[10])) as f32,
        (f64::from(m[2]) * f64::from(p[0])
            + f64::from(m[5]) * f64::from(p[1])
            + f64::from(m[8]) * f64::from(p[2])
            + f64::from(m[11])) as f32,
    );
    out.local_v = [v.x, v.y, v.z];
    let n = v.normalized();

    if f64::from(v.y).abs() < f64::from(v.z) && f64::from(v.x).abs() < f64::from(v.z) {
        out.skip_body_damage = true;
        return out;
    }

    #[inline]
    fn push_entry(out: &mut CarHitPlanOutput, part_idx: i32, amount: f32) {
        let idx = out.total_entry_count;
        out.entries[idx] = CarHitDamageEntry { part_idx, amount };
        out.total_entry_count += 1;
    }

    let half_flag = inp.half_damage_21556 != 0;
    if n.y > 0.0 {
        let mut e = (f64::from(n.y) * f64::from(n.y) * f64::from(strength)) as f32;
        if half_flag {
            e = (f64::from(e) * VH_64B840) as f32;
        }
        push_entry(&mut out, 1, e);
        push_entry(&mut out, 2, e);
        push_entry(&mut out, 3, e);
    }
    let q2 = (f64::from(n.x) + f64::from(n.y)) * VH_64ED78;
    if q2 > 0.0 {
        let mut e = (q2 * q2 * f64::from(strength)) as f32;
        if half_flag {
            e = (f64::from(e) * VH_64B840) as f32;
        }
        push_entry(&mut out, 2, e);
    }
    let q3 = f64::from(n.y) * VH_64ED78 - f64::from(n.x) * VH_64ED78;
    if q3 > 0.0 {
        let mut e = (q3 * q3 * f64::from(strength)) as f32;
        if half_flag {
            e = (f64::from(e) * VH_64B840) as f32;
        }
        push_entry(&mut out, 3, e);
    }
    out.front_entry_count = out.total_entry_count;

    let q8 = -f64::from(n.y);
    if q8 > 0.0 {
        push_entry(&mut out, 8, (q8 * q8 * f64::from(strength)) as f32);
    }
    let q6 = f64::from(n.x) * VH_64B6E0 - f64::from(n.y) * VH_64F7A8;
    if q6 > 0.0 {
        push_entry(&mut out, 6, (q6 * q6 * f64::from(strength)) as f32);
    }
    let q7 = f64::from(n.y) * VH_64F7A0 - f64::from(n.x) * VH_64B6E0;
    if q7 > 0.0 {
        push_entry(&mut out, 7, (q7 * q7 * f64::from(strength)) as f32);
    }
    if n.x > 0.0 {
        push_entry(&mut out, 4, (f64::from(n.x) * f64::from(strength)) as f32);
    }
    if -f64::from(n.x) > 0.0 {
        push_entry(&mut out, 5, (-f64::from(n.x) * f64::from(strength)) as f32);
    }
    out
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CarHitDebrisInput {
    pub local_v: [f32; 3],
    pub spin_428: [f32; 3],
    pub mat_500_rot: [f32; 9],
    pub vel_432: [f32; 3],
    pub cnt: i32,
    pub flag: i32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CarHitDebrisOutput {
    pub vel: [f32; 3],
    pub spd: f32,
    pub kind: i32,
    pub size: f32,
}

/// Computes debris burst velocity, speed, particle kind, and size (`Car_Hit` tail).
#[must_use]
pub fn car_hit_debris(inp: &CarHitDebrisInput) -> CarHitDebrisOutput {
    let w4 = inp.spin_428;
    let v = inp.local_v;
    let cx = f64::from(w4[1]) * f64::from(v[2]) - f64::from(w4[2]) * f64::from(v[1]);
    let cy = f64::from(w4[2]) * f64::from(v[0]) - f64::from(w4[0]) * f64::from(v[2]);
    let cz = f64::from(w4[0]) * f64::from(v[1]) - f64::from(w4[1]) * f64::from(v[0]);
    let r = &inp.mat_500_rot;
    let wx = (cz * f64::from(r[6]) + cy * f64::from(r[3]) + cx * f64::from(r[0])) as f32;
    let wy = (cx * f64::from(r[1]) + cz * f64::from(r[7]) + cy * f64::from(r[4])) as f32;
    let wz = cx * f64::from(r[2]) + cz * f64::from(r[8]) + cy * f64::from(r[5]);
    let mut vel = Vec3::new(
        (f64::from(wx) + f64::from(inp.vel_432[0])) as f32,
        (f64::from(wy) + f64::from(inp.vel_432[1])) as f32,
        (wz + f64::from(inp.vel_432[2])) as f32,
    );
    let mut kind = if inp.cnt < 2 {
        4
    } else if inp.cnt >= 3 {
        10
    } else {
        7
    };
    if inp.flag != 0 {
        kind += kind;
    }
    let mut size = 0.15_f32;
    let mut spd = vel.length() as f32;
    if inp.flag != 0 {
        size = VH_DEBRIS_FLAG_SIZE;
        spd = ((safe_sqrt(f64::from(inp.flag)) + VH_64B670) * f64::from(spd)) as f32;
    }
    vel = vel.scale(0.5);
    let lim = f64::from(spd) * VH_64B5B8;
    if f64::from(vel.z) < lim {
        vel.z = lim as f32;
    }
    CarHitDebrisOutput {
        vel: [vel.x, vel.y, vel.z],
        spd,
        kind,
        size,
    }
}

// ---------------------------------------------------------------------------
// Car_FollowLeader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct FollowLeaderInput {
    pub leader_inv_mat: Mat3x4,
    pub leader_pos_3336: [f32; 3],
    pub leader_vel_3300: [f32; 3],
    pub leader_radius_3272: f32,
    pub leader_driven_1204: i32,
    pub car_pos_552: [f32; 3],
    pub car_vel_432: [f32; 3],
    pub car_radius_3288: f32,
    pub cab_mode_9784: i32,
    pub cab_wheel_count_13120: i32,
    pub cab_contact_13380: [i32; 8],
    pub cab_contact_13420: [i32; 8],
    pub cab_contact_13452: [i32; 8],
    pub cab_race_flag_15448: i32,
    pub frame_dt: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FollowLeaderOutput {
    pub control_mode: i32,
    pub should_stop: bool,
}

/// Decides `Body_SetControlMode` mode (`1` or `3`) and whether to stop (`Car_FollowLeader`).
#[must_use]
pub fn car_follow_leader_decide(inp: &FollowLeaderInput) -> FollowLeaderOutput {
    let m = &inp.leader_inv_mat.m;
    let p = inp.car_pos_552;
    let qx = (f64::from(m[3]) * f64::from(p[1])
        + f64::from(m[6]) * f64::from(p[2])
        + f64::from(m[0]) * f64::from(p[0])
        + f64::from(m[9])) as f32;
    let qy = (f64::from(m[4]) * f64::from(p[1])
        + f64::from(m[7]) * f64::from(p[2])
        + f64::from(m[1]) * f64::from(p[0])
        + f64::from(m[10])) as f32;
    let qz = f64::from(m[5]) * f64::from(p[1])
        + f64::from(m[8]) * f64::from(p[2])
        + f64::from(m[2]) * f64::from(p[0])
        + f64::from(m[11]);
    let d2 = (f64::from(qx) * f64::from(qx)
        + f64::from(qx) * f64::from(qx)
        + f64::from(qy) * f64::from(qy)) as f32;

    let mut hit = false;
    if inp.cab_mode_9784 == 3
        && f64::from(qy) * f64::from(qy) + f64::from(qx) * f64::from(qx) + qz * qz < FL_64F738
    {
        let n = inp.cab_wheel_count_13120.clamp(0, 8) as usize;
        for i in 0..n {
            if hit
                || (inp.cab_contact_13420[i] != 0 && inp.cab_contact_13452[i] == 0)
                || inp.cab_contact_13380[i] != 0
            {
                hit = true;
            }
        }
    }

    let mut mode = 1;
    if inp.leader_driven_1204 != 0 && d2 < FL_64F730 {
        mode = 3;
    }
    if hit || inp.cab_race_flag_15448 != 0 {
        mode = 3;
    }

    let should_stop = if inp.leader_driven_1204 != 0 {
        d2 < FL_64F730
    } else {
        let t = (f64::from(inp.leader_radius_3272) + f64::from(inp.car_radius_3288)) as f32;
        let q = inp.car_vel_432;
        let d = Vec3::new(
            (f64::from(q[0]) - f64::from(inp.leader_vel_3300[0])) as f32,
            (f64::from(q[1]) - f64::from(inp.leader_vel_3300[1])) as f32,
            (f64::from(q[2]) - f64::from(inp.leader_vel_3300[2])) as f32,
        );
        let e = Vec3::new(
            (f64::from(p[0]) - f64::from(inp.leader_pos_3336[0])) as f32,
            (f64::from(p[1]) - f64::from(inp.leader_pos_3336[1])) as f32,
            (f64::from(p[2]) - f64::from(inp.leader_pos_3336[2])) as f32,
        );
        let mut r = f64::from(t);
        if f64::from(d.z) * f64::from(e.z)
            + f64::from(d.y) * f64::from(e.y)
            + f64::from(e.x) * f64::from(d.x)
            < 0.0
        {
            r = d.length() * inp.frame_dt + f64::from(t);
        }
        r * r * FL_64B668
            > f64::from(e.x) * f64::from(e.x)
                + f64::from(e.y) * f64::from(e.y)
                + f64::from(e.z) * f64::from(e.z)
    };

    FollowLeaderOutput {
        control_mode: mode,
        should_stop,
    }
}

// ---------------------------------------------------------------------------
// Vehicle_PackState
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackStateError {
    BadWheelAngle,
    BadBodyAngle,
    NonPlayerSizeMismatch,
    BadGear,
    PlayerSizeMismatch,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VehiclePackStateInput {
    pub id_0: u16,
    pub non_player_size_4: i32,
    pub player_size_8: i32,
    pub wheel_count_16: i32,
    pub flags_80: u32,
    pub gear_84: u8,
    pub steer_88: f32,
    pub kind_92: u32,
    pub byte_96: u8,
    pub wheel_ids_97: [u8; 8],
    pub wheel_angles_108: [f32; 8],
    pub wheel_loads_140: [f32; 8],
    pub player_rpm_172: f32,
    pub player_speed_176: f32,
    pub player_v180: f32,
    pub player_v184: f32,
    pub light_hi_188: u8,
    pub light_lo_189: u8,
    pub contacts_190: [u8; 4],
    pub body_base_ang_196: f32,
    pub body_angles_208: [f32; 4],
    pub susp_a_248: [f32; 4],
    pub susp_b_252: [f32; 4],
    pub player_v296: f32,
    pub player_flag_300: i32,
    pub player_flag_304: i32,
    pub player_gear_308: i32,
    pub player_flag_312: i32,
    pub player_bits_316: u8,
    pub player_flag_320: i32,
    pub player_v324: f32,
    pub player_v328: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct VehiclePackStateOutput {
    pub packed_20: [u8; 60],
    pub out_flags_80: u32,
    pub out_gear_84: u8,
    pub written_len: i32,
    pub bad_angle: f32,
    pub error: Option<PackStateError>,
}

#[inline]
fn pk_byte(v: f32, lim: f32, scale: f64) -> u8 {
    ((clamp_542250(v, lim) * scale) as i32) as u8
}

/// Packs `VehNetState` into its 60-byte wire buffer (`Vehicle_PackState`).
#[must_use]
pub fn vehicle_pack_state(inp: &VehiclePackStateInput) -> VehiclePackStateOutput {
    let mut packed = [0u8; 60];
    let out_gear = inp.gear_84.min(7);
    let out_flags = inp.flags_80 | (u32::from(out_gear) << 7);

    packed[0..2].copy_from_slice(&(inp.player_size_8 as u16).to_le_bytes());
    packed[2..4].copy_from_slice(&inp.id_0.to_le_bytes());
    packed[4..8].copy_from_slice(&out_flags.to_le_bytes());

    let k: u8 = if inp.kind_92 <= 4 {
        inp.kind_92 as u8
    } else {
        0
    };
    let steer_q = ((f64::from(inp.steer_88) * f64::from(PK_64D680)) as i32) as u8;
    packed[8] = k.wrapping_sub(steer_q.wrapping_shl(3));
    packed[9] = inp.byte_96;

    let mut at: usize = 10;
    let wheel_n = inp.wheel_count_16.clamp(0, 8) as usize;
    for i in 0..wheel_n {
        packed[at] = inp.wheel_ids_97[i];
        at += 1;
        let Some(wrapped) = angle_f2pi(inp.wheel_angles_108[i]) else {
            return VehiclePackStateOutput {
                packed_20: packed,
                out_flags_80: out_flags,
                out_gear_84: out_gear,
                written_len: at as i32,
                bad_angle: inp.wheel_angles_108[i],
                error: Some(PackStateError::BadWheelAngle),
            };
        };
        let a = clamp_542250(wrapped, PK_WHEEL_ANG_LIM);
        let v = ((a * f64::from(PK_64F508) * PK_64F500) as i32) & 1023;
        packed[at] = v as u8;
        at += 1;
        packed[at] = (v >> 8) as u8;
        let w = (clamp_542250(inp.wheel_loads_140[i], PK_WHEEL_LOAD_LIM) * PK_64B780) as i32;
        packed[at] |= (w as u8) << 2;
        at += 1;
    }

    let c = inp.contacts_190;
    packed[at] = (((c[3] << 1) | c[2]) << 1 | c[1]) << 1 | c[0];
    at += 1;

    for i in 0..4 {
        let d = inp.body_base_ang_196 - inp.body_angles_208[i];
        let Some(wrapped) = angle_f2pi(d) else {
            return VehiclePackStateOutput {
                packed_20: packed,
                out_flags_80: out_flags,
                out_gear_84: out_gear,
                written_len: at as i32,
                bad_angle: d,
                error: Some(PackStateError::BadBodyAngle),
            };
        };
        packed[at] = ((clamp_542250(wrapped, PK_BODY_ANG_LIM) * PK_64F4F8) as i32) as u8;
        at += 1;
    }

    for i in 0..4 {
        packed[at] = pk_byte(inp.susp_a_248[i], 1.0, PK_64F4F0);
        at += 1;
        packed[at] = pk_byte(inp.susp_b_252[i], 1.0, PK_64F4F0);
        at += 1;
    }

    packed[at] = (inp.light_hi_188 << 4).wrapping_add(inp.light_lo_189);
    at += 1;

    if (out_flags & 1) == 0 {
        packed[0..2].copy_from_slice(&(at as u16).to_le_bytes());
        let err = if at as i32 != inp.non_player_size_4 {
            Some(PackStateError::NonPlayerSizeMismatch)
        } else {
            None
        };
        return VehiclePackStateOutput {
            packed_20: packed,
            out_flags_80: out_flags,
            out_gear_84: out_gear,
            written_len: at as i32,
            bad_angle: 0.0,
            error: err,
        };
    }

    packed[at] = pk_byte(inp.player_speed_176, 100.0, PK_64F4E8);
    at += 1;
    let rpm_w = ((f64::from(inp.player_rpm_172) * f64::from(PK_64C268)) as i32) as u16;
    packed[at..at + 2].copy_from_slice(&rpm_w.to_le_bytes());
    at += 2;
    packed[at] = pk_byte(inp.player_v180, 100.0, PK_64F4E8);
    at += 1;
    packed[at] = pk_byte(inp.player_v184, 1.0, PK_64EBA0);
    at += 1;
    packed[at] = ((f64::from(inp.player_v296) * PK_64EBA0) as i32) as u8;
    at += 1;

    if !(0..=7).contains(&inp.player_gear_308) {
        return VehiclePackStateOutput {
            packed_20: packed,
            out_flags_80: out_flags,
            out_gear_84: out_gear,
            written_len: at as i32,
            bad_angle: 0.0,
            error: Some(PackStateError::BadGear),
        };
    }

    let mut f = ((inp.player_bits_316 << 4) | (inp.player_gear_308 as u8)) << 2;
    if inp.player_flag_312 != 0 {
        f |= 32;
    }
    if inp.player_flag_304 != 0 {
        f |= 2;
    }
    if inp.player_flag_300 != 0 {
        f |= 1;
    }
    packed[at] = f;
    at += 1;
    packed[at] = u8::from(inp.player_flag_320 != 0);
    at += 1;
    packed[at] = pk_byte(inp.player_v324, 1.0, PK_64EBA0);
    at += 1;
    packed[at] = pk_byte(inp.player_v328, 1.0, PK_64EBA0);
    at += 1;

    let err = if at > 58 || at as i32 != inp.player_size_8 {
        Some(PackStateError::PlayerSizeMismatch)
    } else {
        None
    };
    VehiclePackStateOutput {
        packed_20: packed,
        out_flags_80: out_flags,
        out_gear_84: out_gear,
        written_len: at as i32,
        bad_angle: 0.0,
        error: err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_and_sums_match() {
        assert_eq!(clamp_542250(-5.0, 2.0), -2.0);
        assert_eq!(clamp_542250(1.5, 2.0), 1.5);
        assert_eq!(clamp_542250(5.0, 2.0), 2.0);
        assert_eq!(
            car_control_sum4([-1.0, 2.0, -3.0, 4.0], [1.0, 2.0, 3.0, 4.0]),
            30.0
        );
        assert_eq!(
            car_control_sum9([1.0; 9], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
            45.0
        );
        assert_eq!(
            car_wheel_loads(2, &[-1.0, 2.0], &[3.0, -4.0], &[1.0, 1.0], &[2.0, 2.0]),
            17.0
        );
        assert_eq!(car_wheel_sum(2, &[-3.0, 5.0], &[2.0, 3.0]), 21.0);
    }

    #[test]
    fn effect_curve_all_kinds() {
        let (a1, b1, v1) = car_effect_curve(5.0, 1);
        assert!((a1 - 0.5).abs() < 1e-5);
        assert!((b1 - 0.68).abs() < 1e-5);
        assert!((v1 - f64::from(a1)).abs() < 1e-9);

        let (a4, b4, v4) = car_effect_curve(1.0, 4);
        assert_eq!((a4, b4), (1.0, 0.0));
        assert!((v4 - (-1.0_f64).exp()).abs() < 1e-6);

        let (a3, b3, v3) = car_effect_curve(3.0, 3);
        assert_eq!((a3, b3), (1.0, 1.0));
        assert!((v3 - (-1.0_f64).exp()).abs() < 1e-5);

        assert_eq!(car_effect_curve(2.0, 0), (0.0, 0.0, 0.0));
    }

    #[test]
    fn working_order_fuel_repair_and_damage() {
        let healthy = WorkingOrderInput {
            has_fuel_flag_20608: 1,
            fuel_548: 0.8,
            repair_state: 0,
            damage_steps: [0; 9],
            damage_max_steps: [10; 9],
        };
        assert_eq!(car_working_order(&healthy), 1.0);

        let mut repairing = healthy;
        repairing.repair_state = 1;
        assert_eq!(car_working_order(&repairing), 0.0);

        let mut low_fuel = healthy;
        low_fuel.fuel_548 = 0.2;
        assert!((car_working_order(&low_fuel) - 0.4).abs() < 1e-6);
    }

    #[test]
    fn can_sleep_thresholds_and_neighbor() {
        let mut inp = CarCanSleepInput {
            has_cab: true,
            radius_3288: 2.0,
            frame_dt: 0.1,
            ..CarCanSleepInput::default()
        };
        assert!(car_can_sleep(&inp));

        inp.held_1220 = 1;
        assert!(!car_can_sleep(&inp));
        inp.held_1220 = 0;

        inp.neighbors[0] = SleepNeighbor {
            active_1204: true,
            pos_3336: [3.0, 0.0, 0.0],
            vel_3300: [-10.0, 0.0, 0.0],
            radius_3272: 2.0,
        };
        assert!(!car_can_sleep(&inp));
    }

    #[test]
    fn cargo_hold_fill_share_and_take() {
        let mut st = CargoHoldState {
            cap1_20: 100.0,
            cap2_16: 50.0,
            floor2_28: 10.0,
            buf2_32: 10.0,
            ..CargoHoldState::default()
        };
        let (mut a, mut b) = (40.0, 60.0);
        let full = tanks_fill(&mut st, &mut a, &mut b);
        assert_eq!(full, 2);
        assert_eq!(st.level2_24, 50.0);
        assert!(st.level1_36 > 0.0 && st.level1_36 < 40.0);

        let (mut ta, mut tb) = (0.0, 0.0);
        cargo_take(&mut st, 0.9, &mut ta, &mut tb);
        assert!(st.buf2_32 > 0.0);

        let mut st2 = CargoHoldState {
            cap1_20: 100.0,
            cap2_16: 50.0,
            floor2_28: 10.0,
            ..CargoHoldState::default()
        };
        let (mut da, mut db) = (200.0, 20.0);
        assert_eq!(limit_share(&mut st2, &mut da, &mut db), 1);
        assert_eq!(st2.level1_36, 100.0);
    }

    #[test]
    fn car_hit_events_and_car_hit_and_debris() {
        let mut ev = CarHitEventsInput {
            has_live_body_13484_eq_1: true,
            has_hit_908: true,
            mat_612: Mat3x4::IDENTITY.m,
            mat_660_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            mat_516_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            inertia_404: [1.0, 1.0, 1.0],
            vel_432: [0.0, 4.0, 0.0],
            prev_vel_468: [0.0, 0.0, 0.0],
            contact_point_980: [0.0, 2.0, 0.0],
            contact_normal_992: [1.0, 0.0, 0.0],
            scrape_thresh_904: 1.0,
            cab_active_13124: 1,
            hit_mode_1428: 5,
            hit_strength_1432: 0.75,
            ..CarHitEventsInput::default()
        };
        let out = car_hit_events_compute(&ev);
        assert!(out.send_lamps);
        assert_ne!(out.slot_mask & (1 << 0), 0);
        assert_ne!(out.slot_mask & (1 << 3), 0);
        assert_ne!(out.slot_mask & (1 << 9), 0);

        // Early return on weak impulse skips slot 9 and send_lamps
        ev.vel_432 = [0.0, 0.01, 0.0];
        let weak = car_hit_events_compute(&ev);
        assert!(!weak.send_lamps);
        assert_eq!(weak.slot_mask, 0);

        let hit = car_hit_plan(&CarHitPlanInput {
            ramp_value: 1.0,
            point: [0.5, 2.0, 0.0],
            dir: [0.0, 40.0, 0.0],
            mass_412: 1.0,
            has_cab: true,
            flags_20900: 0x100,
            has_hit_908: 1,
            fuel_548: 0.2,
            mat_612: Mat3x4::IDENTITY.m,
            ..CarHitPlanInput::default()
        });
        assert!(hit.proceed_after_vcall);
        assert!(hit.kill_engine);
        assert!(hit.start_fire_effect);
        assert!(hit.front_entry_count >= 3);
        assert!(hit.total_entry_count > hit.front_entry_count);

        let deb = car_hit_debris(&CarHitDebrisInput {
            local_v: [0.5, 2.0, 0.0],
            spin_428: [0.0, 0.0, 1.0],
            mat_500_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            vel_432: [0.0, 10.0, -5.0],
            cnt: 3,
            flag: 4,
        });
        assert_eq!(deb.kind, 20);
        assert_eq!(deb.size, VH_DEBRIS_FLAG_SIZE);
        assert!(deb.vel[2] >= deb.spd * 0.1 - 1e-5);
    }

    #[test]
    fn follow_leader_and_pack_state() {
        let fl = car_follow_leader_decide(&FollowLeaderInput {
            leader_inv_mat: Mat3x4::IDENTITY,
            leader_driven_1204: 1,
            car_pos_552: [5.0, 5.0, 0.0],
            ..FollowLeaderInput::default()
        });
        assert_eq!(fl.control_mode, 3);
        assert!(fl.should_stop);

        // Non-player 4-wheel packet: 10 + 4*3 + 1 + 4 + 8 + 1 = 36 bytes
        let mut pk = VehiclePackStateInput {
            id_0: 7,
            non_player_size_4: 36,
            player_size_8: 46,
            wheel_count_16: 4,
            flags_80: 0,
            gear_84: 9, // clamped to 7
            kind_92: 2,
            ..VehiclePackStateInput::default()
        };
        let np = vehicle_pack_state(&pk);
        assert_eq!(np.error, None);
        assert_eq!(np.written_len, 36);
        assert_eq!(np.out_gear_84, 7);
        assert_eq!(np.out_flags_80 & (7 << 7), 7 << 7);

        // Player packet: 36 + 10 = 46 bytes
        pk.flags_80 = 1;
        pk.player_gear_308 = 3;
        pk.player_flag_300 = 1;
        pk.player_flag_304 = 1;
        pk.player_flag_312 = 1;
        let pl = vehicle_pack_state(&pk);
        assert_eq!(pl.error, None);
        assert_eq!(pl.written_len, 46);

        // Bad gear error
        pk.player_gear_308 = 8;
        assert_eq!(vehicle_pack_state(&pk).error, Some(PackStateError::BadGear));

        // Bad wheel angle error
        pk.player_gear_308 = 1;
        pk.wheel_angles_108[0] = f32::NAN;
        assert_eq!(
            vehicle_pack_state(&pk).error,
            Some(PackStateError::BadWheelAngle)
        );

        // Bad body angle error
        pk.wheel_angles_108[0] = 0.0;
        pk.body_angles_208[2] = f32::NAN;
        assert_eq!(
            vehicle_pack_state(&pk).error,
            Some(PackStateError::BadBodyAngle)
        );

        // Size mismatches & wheel_count clamping (< 0 and > 8)
        pk.body_angles_208[2] = 0.0;
        pk.flags_80 = 0;
        pk.non_player_size_4 = 99;
        assert_eq!(
            vehicle_pack_state(&pk).error,
            Some(PackStateError::NonPlayerSizeMismatch)
        );
        pk.flags_80 = 1;
        pk.player_size_8 = 99;
        assert_eq!(
            vehicle_pack_state(&pk).error,
            Some(PackStateError::PlayerSizeMismatch)
        );

        pk.flags_80 = 0;
        pk.wheel_count_16 = -5;
        pk.non_player_size_4 = 24;
        assert_eq!(vehicle_pack_state(&pk).error, None);
        assert_eq!(vehicle_pack_state(&pk).written_len, 24);

        pk.wheel_count_16 = 99;
        pk.non_player_size_4 = 48;
        assert_eq!(vehicle_pack_state(&pk).error, None);
        assert_eq!(vehicle_pack_state(&pk).written_len, 48);
    }
}
