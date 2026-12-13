//! Pure-Rust vehicle setup, wear ramps, wheel/axle kinematics, water buoyancy,
//! rolling/water drag, and tuning default tables (migrated from `src/truck/vehicle_setup.cpp`).

use openkor_math::{Mat3x4, Vec3, safe_sqrt};

use crate::drivetrain::{self, DrivetrainSpec};
pub use crate::ground_placement::*;
use crate::vehicle_physics::ControlRamp;
use crate::{eq_or_unordered, ge_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered};

/// Number of adjustable wear/setting ramps on a vehicle (`wearRamps[27]`).
pub const WEAR_RAMP_COUNT: usize = 27;

/// Maximum wheel slots supported on a vehicle (`0..8`).
pub const MAX_WHEELS: usize = 8;

/// Exact 20-byte POD matching `CabWearRamp` in `src/truck/truck_entities.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WearRamp {
    pub level: i32,
    pub max_level: i32,
    pub kind: i32,
    pub frac: f32,
    pub rate: f32,
}

// ---------------------------------------------------------------------------
// Wear ramps & adjustable vehicle settings

/// Sets wear ramp `ramp` to normalized `value` in `[0.0, 1.0]` when `enabled` is true.
///
/// Mirrors `Car::SetSetting` .
#[inline]
pub fn wear_ramp_set(ramp: &mut WearRamp, enabled: bool, value: f32) {
    if !enabled || lt_or_unordered(value, 0.0) || value > 1.0 {
        return;
    }
    ramp.level = (f64::from(ramp.max_level) * f64::from(value)) as i32;
    ramp.frac = value;
}

/// Sets wear ramp `ramp` to raw integer level `x` within `[kind, max_level]` when `enabled`.
///
/// Mirrors `Car::SetSettingRaw` .
#[inline]
pub fn wear_ramp_set_raw(ramp: &mut WearRamp, enabled: bool, x: i32) {
    if !enabled || ramp.max_level < x || ramp.kind > x {
        return;
    }
    ramp.level = x;
    ramp.frac = (f64::from(x) / f64::from(ramp.max_level)) as f32;
}

/// Steps wear ramp `ramp` by one notch toward `max_level` (if `>= 0`) or toward `kind` (if `< 0`).
///
/// Mirrors `Car::StepSetting` .
#[inline]
pub fn wear_ramp_step(ramp: &mut WearRamp, enabled: bool) {
    if !enabled {
        return;
    }
    let mut v = ramp.level;
    if v >= 0 {
        v = v.saturating_add(1);
        if v > ramp.max_level {
            v = ramp.max_level;
        }
        ramp.level = v;
        ramp.frac = (f64::from(v) / f64::from(ramp.max_level)) as f32;
        return;
    }
    v = v.saturating_sub(1);
    if v < ramp.kind {
        v = ramp.kind;
    }
    ramp.level = v;
    let min = ramp.kind;
    if min == 0 {
        ramp.frac = 0.0;
        return;
    }
    ramp.frac = (f64::from(v) / f64::from(min)) as f32;
}

/// Advances wheel `wheel_idx`'s three wear ramps (`[3+i]`, `[11+i]`, `[19+i]`) by `dt`.
///
/// Mirrors `Wheel_AdvanceRamps` . Out-of-range `wheel_idx >= 8` is a safe no-op.
pub fn wheel_advance_ramps(ramps: &mut [WearRamp; WEAR_RAMP_COUNT], wheel_idx: usize, dt: f32) {
    if wheel_idx >= MAX_WHEELS {
        return;
    }
    let dt64 = f64::from(dt);

    // Ramp 3 + i: [0..1]
    {
        let r = &mut ramps[3 + wheel_idx];
        let v = dt64 * f64::from(r.rate) + f64::from(r.frac);
        r.frac = if v > 1.0 { 1.0 } else { v as f32 };
        r.level = (f64::from(r.max_level) * f64::from(r.frac)) as i32;
    }

    // Ramp 11 + i: [-1..1] driven by current level sign (<= 0 uses -1.0)
    {
        let r = &mut ramps[11 + wheel_idx];
        let sign = if r.level > 0 { 1.0 } else { -1.0 };
        let v = sign * f64::from(r.rate) * dt64 + f64::from(r.frac);
        r.frac = if v > 1.0 {
            1.0
        } else if lt_or_unordered(v, -1.0) {
            -1.0
        } else {
            v as f32
        };
        r.level = (f64::from(r.max_level) * f64::from(r.frac)) as i32;
    }

    // Ramp 19 + i: [0..1]
    {
        let r = &mut ramps[19 + wheel_idx];
        let v = dt64 * f64::from(r.rate) + f64::from(r.frac);
        r.frac = if v > 1.0 { 1.0 } else { v as f32 };
        r.level = (f64::from(r.max_level) * f64::from(r.frac)) as i32;
    }
}

/// Moves a wear ramp toward its lower notch by `*amount` at `rate`; returns `1` when the notch
/// was reached (or `rate == 0`), `0` otherwise.
///
/// Mirrors `Wheel_StepLevel` .
pub fn wheel_step_level(ramp: &mut WearRamp, amount: &mut f32, rate: f32) -> i32 {
    if eq_or_unordered(*amount, 0.0) {
        return 0;
    }
    if eq_or_unordered(rate, 0.0) {
        ramp.frac = 0.0;
        ramp.level = 0;
        return 1;
    }
    if lt_or_unordered(ramp.frac, 0.0) {
        return 0;
    }
    let mut cnt = ramp.level;
    let max = ramp.max_level;
    if cnt == max {
        cnt = cnt.wrapping_sub(1);
    }
    let x = f64::from(ramp.frac) - f64::from(cnt) / f64::from(max);
    let y = (if x < 0.0 { -x } else { x }) * f64::from(rate);
    if y > f64::from(*amount) {
        let t = f64::from(*amount) / f64::from(rate);
        if x > 0.0 {
            let v = f64::from(ramp.frac) - t;
            ramp.frac = if lt_or_unordered(v, 0.0) {
                0.0
            } else {
                v as f32
            };
        } else {
            let v = t + f64::from(ramp.frac);
            ramp.frac = if v > 0.0 { 0.0 } else { v as f32 };
        }
        ramp.level = (f64::from(ramp.max_level) * f64::from(ramp.frac)) as i32;
        *amount = 0.0;
        return 0;
    }
    *amount = (f64::from(*amount) - y) as f32;
    let v = f64::from(ramp.frac) - x;
    ramp.frac = if lt_or_unordered(v, 0.0) {
        0.0
    } else {
        v as f32
    };
    ramp.level = (f64::from(ramp.max_level) * f64::from(ramp.frac)) as i32;
    1
}

/// Moves wear/control slot `k` (`0..27`) along `[-1, 1]` by `*amount` at `speed`.
///
/// Mirrors `Control_Move` including the retail quirk that when `k in 3..11`
/// hits `p >= max_level - 2` in the `aa < room` branch, `*amount` is left unzeroed and `1`
/// is returned.
pub fn control_move(ramp: &mut WearRamp, k: usize, amount: &mut f32, speed: f32) -> i32 {
    if *amount == 0.0 || k >= WEAR_RAMP_COUNT {
        return 0;
    }
    if speed == 0.0 {
        ramp.frac = 0.0;
        ramp.level = 0;
        return 1;
    }
    let lim = f64::from(speed) * f64::from(ramp.frac);
    let limf = lim as f32;
    if *amount > 0.0 {
        let al = if lim < 0.0 { -lim } else { lim };
        if le_or_unordered(al, f64::from(*amount)) {
            *amount = (f64::from(*amount) - al) as f32;
            ramp.frac = 0.0;
            ramp.level = 0;
            return 0;
        }
        let q = f64::from(*amount) / f64::from(speed);
        if limf > 0.0 {
            ramp.frac = (f64::from(ramp.frac) - q) as f32;
            if ramp.frac < 0.0 {
                ramp.frac = 0.0;
            }
        } else {
            ramp.frac = (q + f64::from(ramp.frac)) as f32;
            if ramp.frac > 0.0 {
                ramp.frac = 0.0;
            }
        }
        ramp.level = (f64::from(ramp.max_level) * f64::from(ramp.frac)) as i32;
        *amount = 0.0;
        return 1;
    }
    let v = f64::from(ramp.frac);
    let room = (1.0 - if v < 0.0 { -v } else { v }) * f64::from(speed);
    let aa = if *amount < 0.0 {
        -f64::from(*amount)
    } else {
        f64::from(*amount)
    };
    if aa < room {
        let q = f64::from(*amount) / f64::from(speed);
        if ge_or_unordered(lim, 0.0) {
            ramp.frac = (f64::from(ramp.frac) - q) as f32;
            if ramp.frac > 1.0 {
                ramp.frac = 1.0;
            }
        } else {
            ramp.frac = (q + f64::from(ramp.frac)) as f32;
            if ramp.frac < -1.0 {
                ramp.frac = -1.0;
            }
        }
        let p = (f64::from(ramp.max_level) * f64::from(ramp.frac)) as i32;
        ramp.level = p;
        if (3..11).contains(&k) && p >= ramp.max_level.wrapping_sub(2) {
            let last = ramp.max_level.wrapping_sub(2);
            ramp.level = last;
            ramp.frac = (f64::from(last) / f64::from(ramp.max_level)) as f32;
            return 1;
        }
        *amount = 0.0;
        return 1;
    }
    *amount = ((if room < 0.0 { -room } else { room }) + f64::from(*amount)) as f32;
    ramp.level = ramp.max_level;
    ramp.frac = if lim > 0.0 { 1.0 } else { -1.0 };
    if (3..11).contains(&k) && ramp.level == ramp.max_level.wrapping_sub(2) {
        let last = ramp.max_level.wrapping_sub(2);
        ramp.level = last;
        ramp.frac = (f64::from(last) / f64::from(ramp.max_level)) as f32;
    }
    0
}

/// Computes the minimum wear factor across wheels and the two axles.
///
/// Mirrors `Car_MinWearFactor` , preserving `f32` rounding of `m` across
/// the wheel loop and `wear_ramps[1]`, and the unrounded `f64` return for `wear_ramps[0]`.
#[must_use]
pub fn car_min_wear_factor(
    wheel_count: i32,
    wear_ramps: &[WearRamp; WEAR_RAMP_COUNT],
    axle_flags: &[i32; MAX_WHEELS],
) -> f64 {
    let mut m: f32 = 1.0;
    let n = wheel_count.clamp(0, MAX_WHEELS as i32) as usize;
    for (k, &flag) in axle_flags.iter().enumerate().take(n) {
        let a = wear_ramps[3 + k].level;
        let b = wear_ramps[3 + k].max_level;
        let r = if flag == 0 && wheel_count >= 4 {
            1.0 - f64::from(a) * (if wheel_count == 4 { 0.6 } else { 0.3 }) / f64::from(b)
        } else {
            1.0 - f64::from(a) * 0.9 / f64::from(b)
        };
        if f64::from(m) > r {
            m = r as f32;
        }
    }
    let r1 = 1.0 - f64::from(wear_ramps[1].level) * 0.3 / f64::from(wear_ramps[1].max_level);
    if f64::from(m) > r1 {
        m = r1 as f32;
    }
    let r0 = 1.0 - f64::from(wear_ramps[0].level) * 0.7 / f64::from(wear_ramps[0].max_level);
    if f64::from(m) > r0 {
        return r0;
    }
    f64::from(m)
}

// ---------------------------------------------------------------------------
// Wheel speed, drive force, engine brake torque, throttle cap & tach target

/// Computes engine RPM from vehicle speed, gear ratio rate, and driven wheel count.
///
/// Mirrors `Car::WheelSpeed` : neutral (`gear == 1`) or zero driven wheels
/// returns `0.0`; otherwise clamps to at least `torque_rpm * 0.05`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn car_wheel_speed(
    gear: i32,
    gear_rate: f32,
    wheel_count: i32,
    driving: &[i32; MAX_WHEELS],
    lifted: &[i16; MAX_WHEELS],
    wheel_radius: f32,
    speed: f32,
    torque_rpm: f32,
) -> f32 {
    if gear == 1 {
        return 0.0;
    }
    let n = wheel_count.clamp(0, MAX_WHEELS as i32) as usize;
    let mut sum = 0.0_f64;
    let mut count = 0_i32;
    for k in 0..n {
        if driving[k] != 0 && lifted[k] == 0 {
            sum += f64::from(wheel_radius);
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let v = (f64::from(speed) / (sum / f64::from(count))
        * f64::from(gear_rate)
        * 0.159_154_943_091_884_85) as f32;
    let min = f64::from(torque_rpm) * 0.05;
    if lt_or_unordered(f64::from(v), min) {
        return min as f32;
    }
    v
}

/// Sums traction capacity `normal_force[k] * grip[k]` across grounded driven wheels.
///
/// Mirrors `Car::DriveForce` .
#[must_use]
pub fn car_drive_force(
    wheel_count: i32,
    driving: &[i32; MAX_WHEELS],
    lifted: &[i16; MAX_WHEELS],
    normal_force: &[f32; MAX_WHEELS],
    grip: &[f32; MAX_WHEELS],
) -> f64 {
    let mut sum = 0.0_f64;
    let n = wheel_count.clamp(0, MAX_WHEELS as i32) as usize;
    for k in 0..n {
        if driving[k] != 0 && lifted[k] == 0 {
            sum += f64::from(normal_force[k]) * f64::from(grip[k]);
        }
    }
    sum
}

/// Computes engine brake torque at `speed` for `gear`.
///
/// Mirrors `Car_EngineBrakeTorque` , preserving neutral (`gear == 1 -> 0.0`)
/// and exact integer division `(gear - 2) / 1000` for `gear > 1`.
#[must_use]
pub fn car_engine_brake_torque(
    gear: i32,
    speed: f32,
    engine_brake_k: f32,
    ramp6_val: f32,
    clutch: f32,
) -> f64 {
    if gear == 1 {
        return 0.0;
    }
    let mut r = drivetrain::engine_brake(speed, engine_brake_k, ramp6_val, clutch);
    if gear > 1 {
        r *= 1.0 - f64::from((gear - 2) / 1000);
    }
    r
}

/// Calculates throttle cap from current gear, RPM, engine/brake wheel forces, and drive force.
///
/// Mirrors `Car_CalcThrottleCap` (..).
#[must_use]
pub fn car_calc_throttle_cap(
    gear: i32,
    rpm: f32,
    f_engine: f64,
    f_brake: f64,
    f_drive: f64,
) -> f64 {
    const CAP_SCALE: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd); // 0.9
    if gear == 1 || rpm < 1.0 {
        return 1.0;
    }
    if f_drive > f_engine.abs() || f_drive == 0.0 {
        return 1.0;
    }
    let mut ratio = if gear == 0 {
        (f_brake.abs() + f_drive) / (f_engine - f_brake).abs()
    } else {
        (f_drive - f_brake) / (f_engine - f_brake)
    };
    ratio *= CAP_SCALE;
    if ratio > CAP_SCALE {
        return f64::from(0.9_f32);
    }
    if ratio < 0.0 {
        return 0.0;
    }
    ratio
}

/// Result of [`car_tach_target`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarTachTarget {
    /// Target RPM sample to feed into `hist6992`.
    pub target_rpm: f32,
    /// Updated slip scale stored to `f7352`.
    pub slip_scale: f32,
}

/// Computes the tachometer RPM target and `f7352` slip scale from wheel slip/grip state.
///
/// Mirrors `Car_UpdateTach` prior to `History_Record` / `Filter_Value`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn car_tach_target(
    wheel_count: i32,
    gear: i32,
    rpm: f32,
    throttle: f32,
    torque_rpm: f32,
    driving: &[i32; MAX_WHEELS],
    lifted: &[u16; MAX_WHEELS],
    locked: &[i32; MAX_WHEELS],
    grip: &[f32; MAX_WHEELS],
) -> CarTachTarget {
    let mut acc = 0.0_f64;
    let mut slipping = 0_i32;
    let mut gripping = 0_i32;
    let mut driven = 0_i32;
    let n = wheel_count.clamp(0, MAX_WHEELS as i32) as usize;
    for k in 0..n {
        if driving[k] != 0 {
            driven += 1;
            if lifted[k] != 0 {
                slipping += 1;
            }
            if locked[k] != 0 {
                acc += f64::from(grip[k]);
                gripping += 1;
            }
        }
    }
    let mut out = rpm;
    let mut slip_scale = 1.0_f32;
    if gear == 1 || slipping == driven {
        out = (f64::from(throttle) * f64::from(torque_rpm) * 3.0) as f32;
    } else if gripping == driven && gripping != 0 {
        let mut a = acc / f64::from(gripping);
        if a > 1.0 {
            a = 1.0;
        } else if lt_or_unordered(a, 0.0) {
            a = 0.0;
        }
        out = (((1.0 - a) + a) * 3.0 * f64::from(throttle) * f64::from(torque_rpm)) as f32;
    } else if lt_or_unordered(rpm, 0.0) {
        let t = f64::from(throttle) * f64::from(torque_rpm);
        slip_scale = 0.3;
        out = (t * 3.0) as f32;
    } else if f64::from(torque_rpm) * 0.5 > f64::from(rpm) {
        let mut r = f64::from(rpm) / f64::from(torque_rpm);
        r += r;
        let q = 1.0 - r;
        let w = f64::from(throttle) * f64::from(torque_rpm) * q;
        out = ((w + w) + r * f64::from(rpm)) as f32;
        slip_scale = (q * 0.3 + r) as f32;
    }
    let lim = f64::from(torque_rpm) * 0.05;
    if lt_or_unordered(f64::from(out), lim) {
        out = lim as f32;
    }
    CarTachTarget {
        target_rpm: out,
        slip_scale,
    }
}

// ---------------------------------------------------------------------------
// Axle flatness, ground normal, water buoyancy & rolling/water drag

/// Tests whether axle pair `k` (`0`: 0-2, `1`: 0-1, `2`: 1-3, `3`: 2-3) stands flat.
///
/// Mirrors `Car_AxleFlat` .
#[must_use]
pub fn car_axle_flat(
    wheel_count: i32,
    k: u32,
    touching: &[u16; 4],
    points: &[Vec3; 4],
    normals: &[Vec3; 4],
    axle_tol: f32,
    global_tol_scale: f32,
) -> i32 {
    const MIN_DOT: f64 = f64::from_bits(0x3fef_f7ce_d916_872b);
    if wheel_count < 4 {
        return 1;
    }
    if k > 3 {
        return 0;
    }
    const PA: [usize; 4] = [0, 0, 1, 2];
    const PB: [usize; 4] = [2, 1, 3, 3];
    let ia = PA[k as usize];
    let ib = PB[k as usize];
    if touching[ia] == 0 || touching[ib] == 0 {
        return 0;
    }
    let na = normals[ia];
    let nb = normals[ib];
    let dot = f64::from(na.z) * f64::from(nb.z)
        + f64::from(na.y) * f64::from(nb.y)
        + f64::from(na.x) * f64::from(nb.x);
    if le_or_unordered(dot, MIN_DOT) {
        return 0;
    }
    let pa3 = points[ia];
    let pb3 = points[ib];
    let n = if k == 0 { nb } else { na };
    let dx = f64::from(pa3.x) - f64::from(pb3.x);
    let dy = f64::from(pa3.y) - f64::from(pb3.y);
    let dz = f64::from(pa3.z) - f64::from(pb3.z);
    let mut e = dz * f64::from(n.z) + dy * f64::from(n.y) + dx * f64::from(n.x);
    if e < 0.0 {
        e = -e;
    }
    i32::from(f64::from(global_tol_scale) * f64::from(axle_tol) > e)
}

#[inline]
fn gn_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ux = f64::from(b.x) - f64::from(a.x);
    let uy = f64::from(b.y) - f64::from(a.y);
    let uz = f64::from(b.z) - f64::from(a.z);
    let vx = (f64::from(c.x) - f64::from(a.x)) as f32;
    let vy = (f64::from(c.y) - f64::from(a.y)) as f32;
    let vz = f64::from(c.z) - f64::from(a.z);
    Vec3::new(
        (uz * f64::from(vy) - uy * vz) as f32,
        (vz * ux - uz * f64::from(vx)) as f32,
        (uy * f64::from(vx) - f64::from(vy) * ux) as f32,
    )
}

/// Computes the body ground normal from the four wheel contact triangles.
///
/// Mirrors `Body_GroundNormal` .
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn body_ground_normal(
    wheel_count: i32,
    flag_b6580_5: u8,
    f3640: f32,
    i2232: i32,
    need: i32,
    fallback_normal: Vec3,
    touching: &[u16; 4],
    points: &[Vec3; 4],
) -> Vec3 {
    if wheel_count != 4 {
        return fallback_normal;
    }
    if (flag_b6580_5 != 0 && (need == 0 || ge_or_unordered(f3640, 1.0))) || i2232 != 0 {
        return fallback_normal;
    }
    let t = [
        touching[0] != 0,
        touching[1] != 0,
        touching[2] != 0,
        touching[3] != 0,
    ];
    let mut n = [Vec3::ZERO; 4];
    let mut valid = [false; 4];

    valid[0] = t[0] && t[1] && t[2];
    if valid[0] {
        n[0] = gn_normal(points[0], points[1], points[2]);
    }
    valid[1] = t[0] && t[1] && t[3];
    if valid[1] {
        n[1] = gn_normal(points[1], points[3], points[0]);
    }
    valid[2] = t[0] && t[2] && t[3];
    if valid[2] {
        let ax = (f64::from(points[0].x) - f64::from(points[2].x)) as f32;
        let ay = (f64::from(points[0].y) - f64::from(points[2].y)) as f32;
        let az = (f64::from(points[0].z) - f64::from(points[2].z)) as f32;
        let bx = (f64::from(points[3].x) - f64::from(points[2].x)) as f32;
        let by = (f64::from(points[3].y) - f64::from(points[2].y)) as f32;
        let bz = (f64::from(points[3].z) - f64::from(points[2].z)) as f32;
        n[2] = Vec3::new(
            (f64::from(by) * f64::from(az) - f64::from(bz) * f64::from(ay)) as f32,
            (f64::from(bz) * f64::from(ax) - f64::from(bx) * f64::from(az)) as f32,
            (f64::from(bx) * f64::from(ay) - f64::from(by) * f64::from(ax)) as f32,
        );
    }
    valid[3] = t[1] && t[2] && t[3];
    if valid[3] {
        let c = Vec3::new(
            (f64::from(points[2].x) - f64::from(points[3].x)) as f32,
            (f64::from(points[2].y) - f64::from(points[3].y)) as f32,
            (f64::from(points[2].z) - f64::from(points[3].z)) as f32,
        );
        let d = Vec3::new(
            (f64::from(points[1].x) - f64::from(points[3].x)) as f32,
            (f64::from(points[1].y) - f64::from(points[3].y)) as f32,
            (f64::from(points[1].z) - f64::from(points[3].z)) as f32,
        );
        n[3] = d.cross(c);
    }

    let mut sum = Vec3::ZERO;
    let mut count = 0_i32;
    for i in 0..4 {
        if !valid[i] {
            continue;
        }
        let u = n[i].normalized();
        sum = Vec3::new(sum.x + u.x, sum.y + u.y, sum.z + u.z);
        count += 1;
    }
    if need != 0 && count == 0 {
        fallback_normal
    } else {
        sum.normalized()
    }
}

/// Inputs for [`body_in_water`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyInWaterInput {
    pub has_water_contact: bool,
    pub is_player_cab: bool,
    pub body_mat: Mat3x4,
    pub hub0: Vec3,
    pub hub2: Vec3,
    pub spring_len0: f32,
    pub wheel_radius: f32,
    pub gravity_dir: Vec3,
    pub gravity_scale: f32,
    pub vel: Vec3,
    pub spin: Vec3,
    pub speed_sq: f32,
    pub damp_vel: f32,
    pub damp_spin: f32,
}

/// Outputs of [`body_in_water`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyInWaterOutput {
    pub buoyancy: Vec3,
    pub vel_damp: Vec3,
    pub spin_damp: Vec3,
    pub depth_abs: f32,
    pub in_water: bool,
    /// Write-only flag: when `true`, caller sets `i13124 = 1` (never clears it).
    pub set_deep_cab: bool,
}

/// Computes buoyancy and water damping forces for a vehicle body.
///
/// Mirrors `Body_InWater` .
#[must_use]
pub fn body_in_water(input: &BodyInWaterInput) -> BodyInWaterOutput {
    const GRAVITY_ACCEL: f32 = f32::from_bits(0x411c_cccd); // 9.8f
    const BUOY_FACTOR: f64 = f64::from_bits(0x3fe9_9999_9999_999a); // 0.8
    const DEEP_CAB_LIMIT: f64 = 3.0;

    let h = f64::from(input.gravity_scale) * f64::from(input.spring_len0)
        + f64::from(input.wheel_radius);
    let gx = (f64::from(input.gravity_dir.x) * h) as f32;
    let gy = (f64::from(input.gravity_dir.y) * h) as f32;
    let gz = h * f64::from(input.gravity_dir.z);

    let cx = f64::from(input.hub2.x) + f64::from(input.hub0.x);
    let cy = input.hub0.y + input.hub2.y;
    let cz = input.hub0.z + input.hub2.z;
    let hy = cy * 0.5_f32;
    let hz = cz * 0.5_f32;
    let dx = (cx * 0.5 - f64::from(gx)) as f32;
    let dy = hy - gy;
    let dz = f64::from(hz) - gz;

    let m = &input.body_mat.m;
    // m[2] = f24, m[5] = f36, m[8] = f48, m[11] = f60
    let depth = (dz * f64::from(m[8])
        + f64::from(dy) * f64::from(m[5])
        + f64::from(dx) * f64::from(m[2])
        + f64::from(m[11])) as f32;

    let u = Vec3::new(
        -input.gravity_dir.x,
        -input.gravity_dir.y,
        -input.gravity_dir.z,
    );
    let v = Vec3::new(
        u.x * GRAVITY_ACCEL,
        u.y * GRAVITY_ACCEL,
        u.z * GRAVITY_ACCEL,
    );

    if input.has_water_contact && depth < 0.0 {
        let a = f64::from(depth).abs() as f32;
        let b = (a * 0.5_f32).clamp(0.0, 1.0);
        let f = 1.0 - f64::from(b) * BUOY_FACTOR;
        let w = Vec3::new(
            (f64::from(v.x) * f) as f32,
            (f64::from(v.y) * f) as f32,
            (f64::from(v.z) * f) as f32,
        );
        let set_deep_cab = input.is_player_cab && f64::from(a) > DEEP_CAB_LIMIT;
        let vel_scale =
            -(f64::from(input.speed_sq) * f64::from(input.damp_vel) * f64::from(b)) as f32;
        let spin_scale = -(f64::from(b) * f64::from(input.damp_spin)) as f32;
        return BodyInWaterOutput {
            buoyancy: w,
            vel_damp: input.vel.scale(vel_scale),
            spin_damp: input.spin.scale(spin_scale),
            depth_abs: a,
            in_water: true,
            set_deep_cab,
        };
    }

    BodyInWaterOutput {
        buoyancy: v,
        vel_damp: Vec3::new(0.0 * input.vel.x, 0.0 * input.vel.y, 0.0 * input.vel.z),
        spin_damp: Vec3::new(0.0 * input.spin.x, 0.0 * input.spin.y, 0.0 * input.spin.z),
        depth_abs: 0.0,
        in_water: false,
        set_deep_cab: false,
    }
}

/// Computes water drag force for a single wheel.
///
/// Mirrors `openkor::vset::Wheel_WaterDragForce` (`src/truck/vehicle_setup.h`).
#[must_use]
pub fn wheel_water_drag_force(
    has_water_height: bool,
    water_surface_z: f32,
    hit_z: f32,
    spin_t: f32,
    drag_coeff: f32,
    rr: f64,
) -> f32 {
    let h = if has_water_height {
        (f64::from(water_surface_z) - f64::from(hit_z)) * 0.5
    } else {
        0.5
    };
    let v =
        f64::from(spin_t) * f64::from(spin_t) / (f64::from(spin_t) + 20.0) * f64::from(drag_coeff);
    -(h * v * 15000.0 + rr) as f32
}

/// Inputs for [`wheel_roll_drag`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelRollDragInput {
    pub has_material: bool,
    pub surface_kind: i32,
    pub mat_kind: i32,
    pub has_water_height: bool,
    pub water_surface_z: f32,
    pub hit_z: f32,
    pub airborne: bool,
    pub speed_limit: f32,
    pub spin_t: f32,
    pub load: f32,
    pub grip: f32,
    pub surface_grip: f32,
    pub mass: f32,
    pub water_drag_coeff: f32,
    pub frame_dt: f64,
    pub game_time: f64,
    pub puncture_scale: f32,
    pub wheel_punctured: bool,
    pub wear_level: i32,
    pub wear_max_level: i32,
    pub wear_frac: f32,
    pub spring_len: f32,
    pub wheel_dir: Vec3,
}

/// Outputs of [`wheel_roll_drag`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelRollDragOutput {
    pub drag_scalar: f32,
    pub drag_vec: Vec3,
    /// Write-only trigger: when `true`, caller sets `i15492 = 1`, `i9920[i] = 1`, `f9952[i] = puncture_time`.
    pub punctured: bool,
    pub puncture_time: f32,
}

#[inline]
fn wr_limit(frame_dt: f64, mass: f32, d: f32, k: f32, bias: bool) -> f64 {
    const BIAS: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
    let mut x = frame_dt * f64::from(d) * 32.0 / f64::from(mass);
    if bias {
        x += BIAS;
    }
    if f64::from(k) > x {
        return f64::from(d);
    }
    let q = f64::from(k) / x;
    q * q * f64::from(d)
}

/// Computes a wheel's rolling/water/flat-tyre drag scalar, drag force vector, and spike puncture trigger.
///
/// Mirrors `Wheel_RollDrag` .
#[must_use]
pub fn wheel_roll_drag(input: &WheelRollDragInput) -> WheelRollDragOutput {
    const SNOW_COEFF: f32 = f32::from_bits(0x3e4c_cccd); // 0.2f

    if !input.has_material {
        return WheelRollDragOutput {
            drag_scalar: 0.0,
            drag_vec: Vec3::ZERO,
            punctured: false,
            puncture_time: 0.0,
        };
    }

    let k = if le_or_unordered(input.speed_limit, 10.0) {
        input.speed_limit
    } else {
        10.0
    };
    let kind = if input.surface_kind != 0 {
        input.surface_kind
    } else {
        input.mat_kind
    };
    let rut = input.airborne;
    let t = input.spin_t;
    let load = input.load;
    let grip = input.grip;

    let mut drag_scalar: f32 = 0.0;
    let mut r = 0.0_f64;
    let mut set = true;
    let mut punctured = false;
    let mut puncture_time = 0.0_f32;

    match kind {
        1 | 8 => {
            if rut {
                set = false;
            } else {
                r = drivetrain::rolling_factor(t, load) * f64::from(grip);
            }
        }
        2 | 6 | 10 | 11 => {
            if rut {
                set = false;
            } else {
                let c = if kind == 2 { 10.0_f64 } else { 20.0_f64 };
                let d =
                    (f64::from(t) / (f64::from(t) + c) * f64::from(load) * f64::from(grip)) as f32;
                r = wr_limit(input.frame_dt, input.mass, d, k, true);
            }
        }
        3 => {
            if rut {
                set = false;
            } else {
                let d = (f64::from(load)
                    * f64::from(grip)
                    * (f64::from(k) + 5.0)
                    * f64::from(SNOW_COEFF)) as f32;
                r = wr_limit(input.frame_dt, input.mass, d, k, false);
            }
        }
        4 | 7 | 9 => {
            let mut rr = 0.0_f64;
            if !rut {
                let q = f64::from(t) / (f64::from(t) + 20.0) * f64::from(load);
                let d = if q <= f64::from(input.surface_grip) {
                    (q * f64::from(grip)) as f32
                } else {
                    (f64::from(grip) * f64::from(input.surface_grip)) as f32
                };
                rr = wr_limit(input.frame_dt, input.mass, d, k, true);
            }
            drag_scalar = wheel_water_drag_force(
                input.has_water_height,
                input.water_surface_z,
                input.hit_z,
                t,
                input.water_drag_coeff,
                rr,
            );
            set = false;
        }
        13 => {
            if rut {
                set = false;
            } else {
                if !input.wheel_punctured && input.wear_level != input.wear_max_level {
                    punctured = true;
                    puncture_time = (input.game_time
                        - f64::from(input.puncture_scale) * f64::from(input.wear_frac))
                        as f32;
                }
                r = safe_sqrt(f64::from(k)) * (f64::from(load) * f64::from(grip));
            }
        }
        12 => {
            if rut {
                set = false;
            } else {
                r = safe_sqrt(f64::from(k)) * (f64::from(load) * f64::from(grip));
            }
        }
        _ => {
            set = false;
        }
    }

    if set {
        drag_scalar = (-r) as f32;
    }

    let f = f64::from(drag_scalar);
    let mut acc = Vec3::new(
        (f * f64::from(input.wheel_dir.x)) as f32,
        (f * f64::from(input.wheel_dir.y)) as f32,
        (f * f64::from(input.wheel_dir.z)) as f32,
    );

    if input.wear_level != 0 && input.spring_len > 0.0 {
        let g = f64::from(grip) * f64::from(t) * 5.0 / (f64::from(t) + 5.0)
            * (f64::from(input.wear_level) / f64::from(input.wear_max_level));
        let dx = (g * f64::from(input.wheel_dir.x)) as f32;
        let dy = (g * f64::from(input.wheel_dir.y)) as f32;
        let dz = (g * f64::from(input.wheel_dir.z)) as f32;
        acc = Vec3::new(acc.x - dx, acc.y - dy, acc.z - dz);
    }

    WheelRollDragOutput {
        drag_scalar,
        drag_vec: acc,
        punctured,
        puncture_time,
    }
}

// ---------------------------------------------------------------------------
// Default surface tuning tables (`Tuning_SetDefaults` & `Tuning501fb0_SetDefaults`)

/// 26 `(u32_slot_index, f32_bits)` entries for `Tuning_SetDefaults` (`697688`).
/// Slots `0` (+0) and `14` (+56) are intentionally omitted and left untouched.
pub const TUNING_DEFAULTS_26: [(usize, u32); 26] = [
    (1, 1036831949),
    (5, 1036831949),
    (10, 1036831949),
    (2, 1045220557),
    (6, 1045220557),
    (7, 1045220557),
    (11, 1045220557),
    (3, 1050253722),
    (4, 1050253722),
    (8, 1050253722),
    (15, 1028443341),
    (19, 1028443341),
    (24, 1028443341),
    (9, 1053609165),
    (12, 1084227584),
    (13, 1084227584),
    (16, 1069547520),
    (17, 1077936128),
    (18, 1058642330),
    (20, 1065353216),
    (21, 1058642330),
    (22, 1058642330),
    (23, 1065353216),
    (25, 1069547520),
    (26, 1084227584),
    (27, 1084227584),
];

/// 78 `(u32_slot_index, f32_bits)` entries for `Tuning501fb0_SetDefaults` (`6976f8`).
/// Slots `0, 14, 28, 42, 56, 70` (+0, +56, +112, +168, +224, +280) are intentionally left untouched.
pub const TUNING_DEFAULTS_78: [(usize, u32); 78] = [
    (1, 1058642330),
    (2, 1057803469),
    (3, 1050253722),
    (4, 1050253722),
    (5, 1055286886),
    (6, 1055286886),
    (7, 1050253722),
    (8, 1055286886),
    (10, 1058642330),
    (11, 1055286886),
    (12, 0),
    (13, 0),
    (9, 1045220557),
    (15, 1056964608),
    (16, 1051931443),
    (17, 1050253722),
    (18, 1050253722),
    (19, 1053609165),
    (20, 1051931443),
    (21, 1050253722),
    (22, 1051931443),
    (24, 1056964608),
    (25, 1051931443),
    (26, 0),
    (27, 0),
    (23, 1045220557),
    (29, 1061997773),
    (30, 1058642330),
    (31, 1045220557),
    (32, 1050253722),
    (33, 1061997773),
    (34, 1055286886),
    (35, 1050253722),
    (36, 1055286886),
    (38, 1060320051),
    (39, 1060320051),
    (40, 0),
    (41, 0),
    (37, 1045220557),
    (43, 1060320051),
    (44, 1051931443),
    (45, 1045220557),
    (46, 1050253722),
    (47, 1060320051),
    (48, 1051931443),
    (49, 1050253722),
    (50, 1051931443),
    (52, 1056964608),
    (53, 1048576000),
    (54, 0),
    (55, 0),
    (51, 1045220557),
    (57, 1058642330),
    (58, 1061997773),
    (59, 1053609165),
    (60, 1050253722),
    (61, 1056964608),
    (62, 1056964608),
    (63, 1050253722),
    (64, 1055286886),
    (66, 1056964608),
    (67, 1061997773),
    (68, 0),
    (69, 0),
    (65, 1045220557),
    (71, 1056964608),
    (72, 1061997773),
    (73, 1053609165),
    (79, 1045220557),
    (76, 1056964608),
    (78, 1056964608),
    (80, 1056964608),
    (81, 1061997773),
    (75, 1055286886),
    (74, 1053609165),
    (77, 1050253722),
    (82, 0),
    (83, 0),
];

/// Writes the 26 default surface tuning values into `dst` (leaving slots `0` and `14` untouched).
pub fn apply_tuning_defaults_26(dst: &mut [u32; 28]) {
    for (idx, val) in TUNING_DEFAULTS_26 {
        dst[idx] = val;
    }
}

/// Writes the 78 default surface grip tuning values into `dst` (leaving slots `0, 14, 28, 42, 56, 70` untouched).
pub fn apply_tuning_defaults_78(dst: &mut [u32; 84]) {
    for (idx, val) in TUNING_DEFAULTS_78 {
        dst[idx] = val;
    }
}

// ---------------------------------------------------------------------------
// Cab_Hit

const CH_0_36: f64 = f64::from_bits(0x3fd7_0a3d_70a3_d70a);
const CH_1_0001: f64 = f64::from_bits(0x3ff0_0068_db8b_ac71);
const CH_RAMP_STEP_3: f32 = f32::from_bits(0x3f4c_cccd); // 0.8f

/// Inputs for [`cab_hit`].
#[derive(Debug, Clone, Copy)]
pub struct CabHitInput {
    pub enabled_10058: bool,
    pub is_player_10048: bool,
    /// Wheel count from car type (`g_carTypeNames[type] + 44`), NOT `cab->i3540`.
    pub type_wheel_count: i32,
    pub point: Vec3,
    pub normal: Vec3,
    pub force: f32,
    pub mat16: Mat3x4,
    pub gravity_dir: Vec3,
    pub hubs_7356: [Vec3; MAX_WHEELS],
}

/// Applies a cab impact at `point` (normal `normal`, magnitude `force`) to wheel wear ramps,
/// random setting wear, cab shake (`wear_ramps[0]`, `ramp0`), and cab sway (`wear_ramps[1]`).
///
/// Mirrors `Cab_Hit` , using a cross-OS 15-bit `rand_i32` (`0..=32767`) closure.
pub fn cab_hit(
    inp: &CabHitInput,
    wear_ramps: &mut [WearRamp; WEAR_RAMP_COUNT],
    ramp0: &mut ControlRamp,
    rand_i32: &mut impl FnMut() -> i32,
) {
    if !inp.enabled_10058 || inp.force < 2.0 {
        return;
    }
    let p = inp.point;
    if f64::from(p.y).abs() < f64::from(p.z) && f64::from(p.x).abs() < f64::from(p.z) {
        return;
    }
    let f = inp.force - 1.0;
    let ax = f64::from(p.x).abs() as f32;
    let m = &inp.mat16.m;
    let g = inp.gravity_dir;
    let u = Vec3::new(
        (f64::from(g.z) * f64::from(m[6])
            + f64::from(g.y) * f64::from(m[3])
            + f64::from(g.x) * f64::from(m[0])) as f32,
        (f64::from(g.z) * f64::from(m[7])
            + f64::from(g.y) * f64::from(m[4])
            + f64::from(g.x) * f64::from(m[1])) as f32,
        (f64::from(g.z) * f64::from(m[8])
            + f64::from(g.y) * f64::from(m[5])
            + f64::from(g.x) * f64::from(m[2])) as f32,
    );
    let nn = inp.normal.normalized();
    let mut c = (f64::from(nn.z) * f64::from(u.z)
        + f64::from(nn.y) * f64::from(u.y)
        + f64::from(nn.x) * f64::from(u.x)) as f32;
    if c < 0.0 {
        c = 0.0;
    }
    let wheel_n = if inp.type_wheel_count <= 0 {
        0
    } else {
        (inp.type_wheel_count as usize).min(MAX_WHEELS)
    };
    for i in 0..wheel_n {
        let w = inp.hubs_7356[i];
        let dx = f64::from(w.x) - f64::from(p.x);
        let fdx = dx as f32;
        let dy = w.y - p.y;
        let dz = w.z - p.z;
        let d2 = (f64::from(dz) * f64::from(dz)
            + f64::from(dy) * f64::from(dy)
            + dx * f64::from(fdx)) as f32;
        if ge_or_unordered(f64::from(d2), 5.0) {
            continue;
        }
        let a = (f64::from(f) * 0.5 / (f64::from(d2) + 0.5) * f64::from(c)) as f32;
        wheel_advance_ramps(wear_ramps, i, a);
        if !inp.is_player_10048
            || ge_or_unordered(d2, 4.0)
            || ge_or_unordered(p.z, 0.0)
            || le_or_unordered(f, 5.0)
        {
            continue;
        }
        let r = rand_i32();
        if ge_or_unordered(32_000.0_f64 - f64::from(f) * 10_000.0_f64, f64::from(r)) {
            continue;
        }
        if wear_ramps[2].level == 0 {
            let x = if rand_i32() <= 16_000 { -1 } else { 1 };
            wear_ramp_set_raw(&mut wear_ramps[2], inp.enabled_10058, x);
        } else {
            wear_ramp_step(&mut wear_ramps[2], inp.enabled_10058);
        }
    }

    if f64::from(ax) < f64::from(p.y) * CH_0_36 {
        let t2 =
            (f64::from(f) * f64::from(wear_ramps[0].rate) + f64::from(wear_ramps[0].frac)) as f32;
        let cur = wear_ramps[0].level;
        let max = wear_ramps[0].max_level;
        let top = if cur < max { cur + 1 } else { max };
        let frac = f64::from(top) / f64::from(max);
        let mut v = if f64::from(t2) > frac {
            frac * CH_1_0001
        } else {
            f64::from(t2)
        };
        if v > 1.0 {
            v = 1.0;
        }
        wear_ramps[0].frac = v as f32;
        let g_lvl = (f64::from(max) * v) as i32;
        if cur != g_lvl {
            if g_lvl == 2 {
                ramp0.down(0.5);
            } else if g_lvl == 3 {
                ramp0.down(CH_RAMP_STEP_3);
            }
        }
        wear_ramps[0].level = g_lvl;
        wear_ramps[1].frac =
            (f64::from(f) * f64::from(wear_ramps[1].rate) + f64::from(wear_ramps[1].frac)) as f32;
        if wear_ramps[1].frac > 1.0 {
            wear_ramps[1].frac = 1.0;
        }
    } else if f64::from(ax) < f64::from(p.y) * 1.75 {
        let h = f64::from(f) * 0.5;
        wear_ramps[0].frac =
            (h * f64::from(wear_ramps[0].rate) + f64::from(wear_ramps[0].frac)) as f32;
        if wear_ramps[0].frac > 1.0 {
            wear_ramps[0].frac = 1.0;
        }
        wear_ramps[0].level =
            (f64::from(wear_ramps[0].max_level) * f64::from(wear_ramps[0].frac)) as i32;
        wear_ramps[1].frac =
            (h * (h * f64::from(wear_ramps[1].rate)) + f64::from(wear_ramps[1].frac)) as f32;
        if wear_ramps[1].frac > 1.0 {
            wear_ramps[1].frac = 1.0;
        }
    } else {
        return;
    }
    wear_ramps[1].level =
        (f64::from(wear_ramps[1].max_level) * f64::from(wear_ramps[1].frac)) as i32;
}

// ---------------------------------------------------------------------------
// Wheel_Surface

const WS_RAND_SCALE: f32 = f32::from_bits(0x3800_0100);
const WS_0_01F: f32 = f32::from_bits(0x3c23_d70a);
const WS_0_1F: f32 = f32::from_bits(0x3dcc_cccd);
const WS_NEG_0_1F: f32 = f32::from_bits(0xbdcc_cccd);
const WS_0_2F: f32 = f32::from_bits(0x3e4c_cccd);
const WS_0_3F: f32 = f32::from_bits(0x3e99_999a);
const WS_NEG_0_3F: f32 = f32::from_bits(0xbe99_999a);
const WS_4000F: f32 = f32::from_bits(0x457a_0000);
const WS_0_0004F: f32 = f32::from_bits(0x39d1_b717);
const WS_0_02F: f32 = f32::from_bits(0x3ca3_d70a);
const WS_NEG_0_02F: f32 = f32::from_bits(0xbca3_d70a);
const WS_2_5F: f32 = f32::from_bits(0x4020_0000);

const WS_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
const WS_15_0: f64 = f64::from_bits(0x402e_0000_0000_0000);
const WS_0_6: f64 = f64::from_bits(0x3fe3_3333_3333_3333);
const WS_0_1745: f64 = f64::from_bits(0x3fc6_5718_eb89_5076);
const WS_0_003: f64 = f64::from_bits(0x3f68_9374_bc6a_7efa);
const WS_0_05: f64 = f64::from_bits(0x3fa9_9999_9999_999a);
const WS_0_03: f64 = f64::from_bits(0x3f9e_b851_eb85_1eb8);
const WS_0_2: f64 = f64::from_bits(0x3fc9_9999_9999_999a);
const WS_0_9: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd);
const WS_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);
const WS_0_6666: f64 = f64::from_bits(0x3fe5_5555_5555_5555);
const WS_0_5: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
const WS_5_0_EXACT: f64 = f64::from_bits(0x4013_ffff_fb00_0001);
const WS_1_5: f64 = f64::from_bits(0x3ff8_0000_0000_0000);
const WS_0_3: f64 = f64::from_bits(0x3fd3_3333_3333_3333);
const WS_1_1: f64 = f64::from_bits(0x3ff1_9999_9999_999a);

/// Inputs for [`wheel_surface`] .
#[derive(Debug, Clone, Copy)]
pub struct WheelSurfaceInput {
    pub mat_kind0: i32,
    /// Original material kind `mat[1]`.
    pub mat_kind: i32,
    /// Effective kind (`mat[1]`, overridden to `13` when `Patch_SegmentHits` matches).
    pub effective_kind: i32,
    pub mat_param_count: i32,
    pub mat_params_bits: [u32; 4],
    pub weather_wet_69784c: i32,
    pub global_grip_696bdc: f32,
    pub tbl_rough_b: f32,
    pub tbl_rough_a: f32,
    pub tbl_grip: f32,
    pub frame_dt: f32,
    pub speed_6500: f32,
    pub slip_cos_6780: f32,
    pub slip_sin_6748: f32,
    pub slip_angle_6704: f32,
    pub wheel_slip_6596: i8,
    pub locked_6612: i32,
    pub airborne_6564: bool,
    pub is_player_10048: bool,
    pub game_mode_10092: i32,
    pub spring_len_8092: f32,
    pub shake_3644: f32,
    pub shake_vel_3676: f32,
    pub ramp2: ControlRamp,
    pub cab_pos_52: Vec3,
    pub camera_pos: Vec3,
    pub hit_point: Vec3,
    pub hit_normal: Vec3,
    pub mass_9792: f32,
    pub inv_frame_2304: Mat3x4,
}

/// Outputs for [`wheel_surface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelSurfaceOutput {
    pub kind_ret: i32,
    pub grip_9840: f32,
    pub rough_9872: f32,
    pub slip_mark_13520: i32,
    pub shake_3644: f32,
    pub shake_vel_3676: f32,
    pub gravel_hit: bool,
    pub gravel_flag_15448: i32,
    pub gravel_impulse_15452: Vec3,
    pub gravel_point_15464: Vec3,
    pub contact_body_pt: Vec3,
    pub contact_force_div_dt: Vec3,
}

#[inline]
fn ws_slips(wheel_slip: i8, slip_val: f32, lim: f64, locked: i32, airborne: bool) -> bool {
    let spin = (wheel_slip != 0 && f64::from(slip_val).abs() > lim) || locked != 0;
    spin && !airborne
}

#[inline]
fn ws_params(mat_param_count: i32, mat_params_bits: &[u32; 4], grip: &mut f32, rough: &mut f32) {
    if mat_param_count * 4 == 8 {
        *grip = f32::from_bits(mat_params_bits[0]);
        *rough = f32::from_bits(mat_params_bits[1]);
    }
}

#[allow(clippy::too_many_arguments)]
fn ws_shake(
    shake: &mut f32,
    shake_vel: &mut f32,
    v: f32,
    m: f32,
    lim: f32,
    a: f64,
    root: bool,
    dt: f32,
    hi: f32,
    lo: f32,
    rand_i32: &mut impl FnMut() -> i32,
) {
    let q = (f64::from(v).abs() / f64::from(m)) as f32;
    *shake_vel *= 1.0_f32 - q;
    let r = f64::from(rand_i32()) * f64::from(WS_RAND_SCALE);
    let mut t = r - (f64::from(v) + f64::from(m)) / (f64::from(m) + f64::from(m));
    let scale = if root {
        safe_sqrt(f64::from(q))
    } else {
        f64::from(q)
    };
    t = t * a * (scale * WS_0_9 + WS_0_1);
    *shake_vel = (t + f64::from(*shake_vel)) as f32;
    if *shake_vel > lim {
        *shake_vel = lim;
    }
    if -lim > *shake_vel {
        *shake_vel = -lim;
    }
    *shake += dt * *shake_vel;
    if *shake > hi {
        *shake = hi;
    }
    if *shake < lo {
        *shake = lo;
    }
}

/// Computes surface grip, roughness, slip-mark flags, wheel shake, and gravel impact payload
/// for a single wheel (`Wheel_Surface`).
///
/// Caller MUST zero `v3848[w]`, `i3816[w]`, `f3944[w]`, and `i13520[w]` before checking
/// `pb100 == nullptr` and before invoking this function.
pub fn wheel_surface(
    inp: &WheelSurfaceInput,
    rand_i32: &mut impl FnMut() -> i32,
) -> WheelSurfaceOutput {
    let v = inp.shake_3644;
    let mut shake = inp.shake_3644;
    let mut shake_vel = inp.shake_vel_3676;
    let mut lim = 10.0_f32;
    let mut k = inp.speed_6500;
    if k > 10.0 {
        k = 10.0;
    }
    let dt = inp.frame_dt;
    let a = f64::from(inp.slip_cos_6780).abs() as f32;
    let mut rough = WS_0_01F;
    let mut grip = if inp.weather_wet_69784c == 1 {
        WS_0_3F
    } else {
        0.5_f32
    };
    let b = f64::from(inp.slip_sin_6748).abs() as f32;
    let mut slip_mark = 0_i32;

    let mut gravel_hit = false;
    let mut gravel_flag = 0_i32;
    let mut gravel_impulse = Vec3::ZERO;
    let mut gravel_point = Vec3::ZERO;
    let mut contact_body_pt = Vec3::ZERO;
    let mut contact_force_div_dt = Vec3::ZERO;

    if inp.mat_kind0 == 1 {
        if inp.effective_kind > 0 && inp.effective_kind <= 13 {
            rough = b * inp.tbl_rough_b + a * inp.tbl_rough_a;
            grip = inp.tbl_grip;
        }
        let mut shared = false;
        match inp.mat_kind {
            8 => {
                shared = true;
                if !inp.airborne_6564 {
                    let mut trigger = true;
                    if !inp.is_player_10048 {
                        let d = Vec3::new(
                            inp.camera_pos.x - inp.cab_pos_52.x,
                            inp.camera_pos.y - inp.cab_pos_52.y,
                            inp.camera_pos.z - inp.cab_pos_52.z,
                        );
                        let p = WS_15_0 / (d.length() + WS_0_1);
                        let rr = f64::from(rand_i32()) * f64::from(WS_RAND_SCALE);
                        if le_or_unordered(rr, p) {
                            trigger = false;
                        }
                    }
                    if trigger {
                        gravel_hit = true;
                        gravel_flag = 1;
                        let mut e = Vec3::new(
                            inp.hit_normal.x * WS_4000F,
                            inp.hit_normal.y * WS_4000F,
                            inp.hit_normal.z * WS_4000F,
                        );
                        let at = inp.hit_point;
                        if inp.mat_param_count * 4 >= 4 {
                            gravel_flag = inp.mat_params_bits[0] as i32;
                        }
                        if inp.mat_param_count * 4 >= 8 {
                            let gg = f32::from_bits(inp.mat_params_bits[1]);
                            e = Vec3::new(
                                gg * inp.hit_normal.x,
                                gg * inp.hit_normal.y,
                                gg * inp.hit_normal.z,
                            );
                        }
                        let fac = inp.mass_9792 * WS_0_0004F;
                        e = e.scale(fac);
                        gravel_impulse = e;
                        gravel_point = at;
                        contact_force_div_dt = Vec3::new(e.x / dt, e.y / dt, e.z / dt);
                        let m = &inp.inv_frame_2304.m;
                        contact_body_pt = Vec3::new(
                            (f64::from(m[3]) * f64::from(at.y)
                                + f64::from(m[6]) * f64::from(at.z)
                                + f64::from(at.x) * f64::from(m[0])
                                + f64::from(m[9])) as f32,
                            (f64::from(m[4]) * f64::from(at.y)
                                + f64::from(m[1]) * f64::from(at.x)
                                + f64::from(m[7]) * f64::from(at.z)
                                + f64::from(m[10])) as f32,
                            (f64::from(m[5]) * f64::from(at.y)
                                + f64::from(m[2]) * f64::from(at.x)
                                + f64::from(m[8]) * f64::from(at.z)
                                + f64::from(m[11])) as f32,
                        );
                    }
                }
            }
            1 | 5 => {
                shared = true;
            }
            2 => {
                if (inp.ramp2.value() as f32) == 2.0 {
                    rough = (f64::from(rough) * WS_0_6666) as f32;
                }
                ws_params(
                    inp.mat_param_count,
                    &inp.mat_params_bits,
                    &mut grip,
                    &mut rough,
                );
                if !inp.airborne_6564 {
                    if inp.is_player_10048
                        && ws_slips(
                            inp.wheel_slip_6596,
                            inp.slip_angle_6704,
                            WS_0_1745,
                            inp.locked_6612,
                            inp.airborne_6564,
                        )
                    {
                        slip_mark = 2;
                    }
                    let m = if inp.game_mode_10092 == 2 {
                        lim = (f64::from(k) * WS_0_05) as f32;
                        (f64::from(inp.spring_len_8092) * WS_0_05) as f32
                    } else if inp.game_mode_10092 == 1 {
                        lim = (f64::from(k) * WS_0_1) as f32;
                        (f64::from(inp.spring_len_8092) * WS_0_2) as f32
                    } else {
                        lim = (f64::from(k) * WS_0_5) as f32;
                        (f64::from(inp.spring_len_8092) * WS_0_5) as f32
                    };
                    let kick = WS_0_1 / (f64::from(dt) + WS_0_01) * f64::from(k) * 2.0
                        / f64::from(k + 10.0_f32);
                    ws_shake(
                        &mut shake,
                        &mut shake_vel,
                        v,
                        m,
                        lim,
                        kick,
                        true,
                        dt,
                        WS_0_1F,
                        WS_NEG_0_1F,
                        rand_i32,
                    );
                }
            }
            6 | 10 | 11 => {
                ws_params(
                    inp.mat_param_count,
                    &inp.mat_params_bits,
                    &mut grip,
                    &mut rough,
                );
                if !inp.airborne_6564 {
                    let q = (f64::from(v).abs() * WS_5_0_EXACT) as f32;
                    shake_vel *= 1.0_f32 - q;
                    let r = f64::from(rand_i32()) * f64::from(WS_RAND_SCALE);
                    let mut t = (r - (f64::from(v) + f64::from(WS_0_2F)) * f64::from(WS_2_5F))
                        * (f64::from(k) / (f64::from(k) + 10.0));
                    t *= safe_sqrt(f64::from(q)) * WS_0_9 + WS_0_1;
                    shake_vel = ((t + f64::from(shake_vel)) as f32).clamp(-10.0, 10.0);
                    shake = (shake + dt * shake_vel).clamp(WS_NEG_0_3F, WS_0_3F);
                }
            }
            3 => {
                ws_params(
                    inp.mat_param_count,
                    &inp.mat_params_bits,
                    &mut grip,
                    &mut rough,
                );
                if !inp.airborne_6564
                    && inp.is_player_10048
                    && ws_slips(
                        inp.wheel_slip_6596,
                        inp.slip_sin_6748,
                        WS_0_2,
                        inp.locked_6612,
                        inp.airborne_6564,
                    )
                {
                    slip_mark = 2;
                }
            }
            4 | 7 | 9 if !inp.airborne_6564 => {
                ws_params(
                    inp.mat_param_count,
                    &inp.mat_params_bits,
                    &mut grip,
                    &mut rough,
                );
                let m = if inp.mat_kind == 9 {
                    lim = 2.0;
                    0.05_f32
                } else {
                    WS_0_3F
                };
                let kick = f64::from(k) * 5.0 / (f64::from(k) + 10.0);
                let q = (f64::from(v).abs() / f64::from(m)) as f32;
                shake_vel *= 1.0_f32 - q;
                let r = f64::from(rand_i32()) * f64::from(WS_RAND_SCALE);
                let t = (r - (f64::from(v) + f64::from(m)) / (f64::from(m) + f64::from(m)))
                    * kick
                    * (f64::from(q) * WS_0_9 + WS_0_1);
                shake_vel = (t + f64::from(shake_vel)) as f32;
                if shake_vel > lim {
                    shake_vel = lim;
                }
                if -lim > shake_vel {
                    shake_vel = -lim;
                }
                shake += dt * shake_vel;
                if shake > m {
                    shake = m;
                }
                if -m > shake {
                    shake = -m;
                }
            }
            _ => {}
        }

        if shared {
            let nbytes = inp.mat_param_count * 4;
            if nbytes >= 8 {
                let pair = if inp.mat_kind == 8 {
                    if nbytes == 16 {
                        Some((inp.mat_params_bits[2], inp.mat_params_bits[3]))
                    } else {
                        None
                    }
                } else {
                    Some((inp.mat_params_bits[0], inp.mat_params_bits[1]))
                };
                if let Some((b0, b1)) = pair {
                    grip = f32::from_bits(b0);
                    rough = f32::from_bits(b1);
                    if inp.weather_wet_69784c == 1 {
                        grip = (f64::from(grip) * WS_0_6) as f32;
                    }
                }
            }
            if inp.is_player_10048
                && ws_slips(
                    inp.wheel_slip_6596,
                    inp.slip_angle_6704,
                    WS_0_1745,
                    inp.locked_6612,
                    inp.airborne_6564,
                )
            {
                slip_mark = 2;
            }
            let m = if inp.game_mode_10092 == 2 {
                lim = (f64::from(k) * WS_0_003) as f32;
                (f64::from(inp.spring_len_8092) * WS_0_05) as f32
            } else if inp.game_mode_10092 == 1 {
                lim = (f64::from(k) * WS_0_03) as f32;
                (f64::from(inp.spring_len_8092) * WS_0_1) as f32
            } else {
                lim = k;
                (f64::from(inp.spring_len_8092) * WS_0_2) as f32
            };
            let kick = WS_0_1 / (f64::from(dt) + WS_0_01) * f64::from(k) / f64::from(k + 10.0_f32);
            ws_shake(
                &mut shake,
                &mut shake_vel,
                v,
                m,
                lim,
                kick,
                true,
                dt,
                WS_0_02F,
                WS_NEG_0_02F,
                rand_i32,
            );
        }
    }

    let g =
        f64::from(inp.ramp2.value() as f32) * f64::from(grip) * f64::from(inp.global_grip_696bdc);
    grip = g as f32;
    if inp.game_mode_10092 == 2 && (inp.mat_kind == 1 || inp.mat_kind == 5) {
        grip = (g * WS_1_5 + WS_0_3) as f32;
    } else if inp.game_mode_10092 != 0 {
        grip = (g * WS_1_1 + WS_0_1) as f32;
    }

    WheelSurfaceOutput {
        kind_ret: inp.effective_kind,
        grip_9840: grip,
        rough_9872: rough,
        slip_mark_13520: slip_mark,
        shake_3644: shake,
        shake_vel_3676: shake_vel,
        gravel_hit,
        gravel_flag_15448: gravel_flag,
        gravel_impulse_15452: gravel_impulse,
        gravel_point_15464: gravel_point,
        contact_body_pt,
        contact_force_div_dt,
    }
}

// ---------------------------------------------------------------------------
// Car_DriveStep

/// Number of cab-local gear ratio slots (`CabPodRef<float>(s, 7236 + 4 * g)`).
pub const CAB_GEAR_SLOTS: usize = 16;

const GB_0_05F: f32 = f32::from_bits(0x3d4c_cccd);
const GB_0_001: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc);
const GB_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
const GB_0_5: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
const GB_0_2: f64 = f64::from_bits(0x3fc9_9999_9999_999a);
const GB_0_85: f64 = f64::from_bits(0x3feb_3333_3333_3333);
const GB_0_6: f64 = f64::from_bits(0x3fe3_3333_3333_3333);
const GB_0_05: f64 = f64::from_bits(0x3fa9_9999_9999_999a);
const GB_0_9: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd);
const GB_1_388: f64 = f64::from_bits(0x3ff6_38e3_8000_0000);
const GB_0_72: f64 = f64::from_bits(0x3fe7_0a3d_7f62_b6b8);
const GB_1_2: f64 = f64::from_bits(0x3ff3_3333_3333_3333);
const GB_1_1: f64 = f64::from_bits(0x3ff1_9999_9999_999a);

/// Diagnostic tag passed to [`DriveStepHost::record_rpm`].
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriveHistoryTag {
    EngineTach = 0,
    Idle = 1,
    Shift = 2,
    Shifting = 3,
}

/// Minimal 2-callback host interface for [`car_drive_step`] (RPM and force history filters).
pub trait DriveStepHost {
    fn record_rpm(&mut self, tag: DriveHistoryTag, value_bits: u32) -> f32;
    fn record_force(&mut self, value_bits: u32) -> f32;
}

/// Inputs for [`car_drive_step`] .
#[derive(Debug, Clone, Copy)]
pub struct CarDriveStepInput {
    pub spec: DrivetrainSpec,
    pub game_time: f64,
    pub frame_dt: f64,
    pub g_gb674410: f32,
    pub g_gb67440c: f32,
    pub g_gb696c4c: i32,
    pub axis_z: Vec3,
    pub mat16: Mat3x4,
    pub wheel_count: i32,
    pub wheel_radius_7024: f32,
    pub fwd_speed_3528: f32,
    pub proj_speed_3524: f32,
    pub torque_rpm_7304: f32,
    pub engine_brake_7308: f32,
    pub gear_max_7192: i32,
    pub auto_gearbox_7188: i32,
    pub shift_time_manual_7216: f32,
    pub shift_time_auto_7220: f32,
    pub shift_time_neutral_7224: f32,
    pub stall_delay_7232: f32,
    pub fuel_15316: f32,
    pub engine_on_10100: i32,
    pub fuel_drain_on_10080: i32,
    pub auto_throttle_cap_10068: i32,
    pub is_player_10048: i16,
    pub mode_byte_9984: u8,
    pub key_hold_9985: u8,
    pub auto_pedal_9988: i16,
    pub manual_throttle_9996: f32,
    pub pedal_brake_10000: f32,
    pub manual_gas_10004: i16,
    pub brake_key_10006: i16,
    pub rev_state_10008: i16,
    pub cab_gear_ratios_7236: [f32; CAB_GEAR_SLOTS],
    pub driving_7092: [i32; MAX_WHEELS],
    pub airborne_6564: [i16; MAX_WHEELS],
    pub locked_6612: [i32; MAX_WHEELS],
    pub normal_load_3360: [f32; MAX_WHEELS],
    pub surface_grip_9840: [f32; MAX_WHEELS],
    pub body_contacts_6212_01: [Vec3; 2],
    pub wheel_radii_7028_01: [f32; 2],
    pub ramp0: ControlRamp,
    pub ramp4: ControlRamp,
    pub ramp5: ControlRamp,
    pub ramp6: ControlRamp,
}

/// In-out state mutated by [`car_drive_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarDriveStepState {
    pub brake_10716: f32,
    pub throttle_10712: f32,
    pub gear_7196: i32,
    pub target_gear_7200: i32,
    pub shifting_7204: i32,
    pub brake_flag_7208: i32,
    pub shift_start_7212: f32,
    pub start_time_7228: f32,
    pub rpm_7300: f32,
    pub shift_rpm_7312: f32,
    pub drive_force_7316: f32,
    pub slip_scale_7352: f32,
    pub brake_time_6108: f32,
    pub throttle_time_6104: f32,
    pub clutch_state_6948: i32,
    pub starter_time_6952: f32,
    pub slip_time_6956: f32,
    pub gear_req_10054: i16,
    pub starter_req_10108: i32,
    pub launch_flag_13516: i32,
    pub shift_out_15412: i32,
    pub no_fuel_15484: i32,
    pub fuel_val_15476: f32,
    pub saved_target_15332: i32,
    pub saved_shift_start_15376: f32,
    pub saved_start_time_15380: f32,
    pub skid_flag_15384: i32,
    pub skid_pts_15388: [Vec3; 2],
    pub ramp1: ControlRamp,
}

fn gb_wheel_pt(mat16: &Mat3x4, axis_z: Vec3, q: Vec3, r: f32) -> Vec3 {
    let t = f64::from(r);
    let ax = (t * f64::from(axis_z.x)) as f32;
    let ay = (t * f64::from(axis_z.y)) as f32;
    let px = (f64::from(ax) + f64::from(q.x)) as f32;
    let py = (f64::from(ay) + f64::from(q.y)) as f32;
    let pz = t * f64::from(axis_z.z) + f64::from(q.z);
    let m = &mat16.m;
    Vec3::new(
        (pz * f64::from(m[6])
            + f64::from(py) * f64::from(m[3])
            + f64::from(px) * f64::from(m[0])
            + f64::from(m[9])) as f32,
        (pz * f64::from(m[7])
            + f64::from(py) * f64::from(m[4])
            + f64::from(px) * f64::from(m[1])
            + f64::from(m[10])) as f32,
        (pz * f64::from(m[8])
            + f64::from(py) * f64::from(m[5])
            + f64::from(px) * f64::from(m[2])
            + f64::from(m[11])) as f32,
    )
}

#[inline]
fn drive_cab_gear_ratio(inp: &CarDriveStepInput, gear: i32) -> f32 {
    usize::try_from(gear)
        .ok()
        .and_then(|idx| inp.cab_gear_ratios_7236.get(idx).copied())
        .unwrap_or(0.0)
}

#[inline]
fn drive_wheel_speed(inp: &CarDriveStepInput, gear: i32) -> f32 {
    car_wheel_speed(
        gear,
        drive_cab_gear_ratio(inp, gear),
        inp.wheel_count,
        &inp.driving_7092,
        &inp.airborne_6564,
        inp.wheel_radius_7024,
        inp.fwd_speed_3528,
        inp.torque_rpm_7304,
    )
}

#[inline]
fn drive_torque_at(inp: &CarDriveStepInput, rpm: f32) -> f64 {
    let scale = inp.ramp5.value() as f32;
    let max_torque = inp.ramp0.value() as f32;
    drivetrain::engine_torque(rpm, inp.torque_rpm_7304, max_torque, scale)
}

#[inline]
fn drive_engine_brake_torque(inp: &CarDriveStepInput, st: &CarDriveStepState, rpm: f32) -> f64 {
    if st.brake_flag_7208 == 1 {
        return 0.0;
    }
    let ramp6 = inp.ramp6.value() as f32;
    car_engine_brake_torque(
        st.brake_flag_7208,
        rpm,
        inp.engine_brake_7308,
        ramp6,
        st.brake_10716,
    )
}

#[inline]
fn drive_gear_force(inp: &CarDriveStepInput, gear: i32) -> f64 {
    let ws = drive_wheel_speed(inp, gear);
    let tq = drive_torque_at(inp, ws) as f32;
    drivetrain::wheel_force(&inp.spec, tq, gear)
}

/// Returns `true` when the vehicle has at least one driven wheel and every driven wheel is airborne.
fn driven_wheels_airborne(inp: &CarDriveStepInput) -> bool {
    let n = inp.wheel_count.clamp(0, MAX_WHEELS as i32) as usize;
    let mut driven = 0usize;
    for i in 0..n {
        if inp.driving_7092[i] != 0 {
            if inp.airborne_6564[i] == 0 {
                return false;
            }
            driven += 1;
        }
    }
    driven > 0
}

fn drive_gb_best(
    inp: &CarDriveStepInput,
    req: &mut i16,
    from: i32,
    d: i32,
    lim: f64,
    skip1: bool,
    down: bool,
) {
    let mut best = 0.0_f32;
    let mut g = from;
    while if down {
        g > if skip1 { 0 } else { 1 }
    } else {
        g <= inp.gear_max_7192
    } {
        if !(skip1 && g == 1) {
            let f = drive_gear_force(inp, g);
            if f > lim && f64::from(best) < f {
                best = f as f32;
                *req = (g + 20) as i16;
            }
        }
        g += d;
    }
}

/// Runs one frame of clutch, throttle, automatic/manual gearbox selection, shift timer,
/// fuel consumption, and starter state (`Car_DriveStep`).
pub fn car_drive_step(
    inp: &CarDriveStepInput,
    st: &mut CarDriveStepState,
    host: &mut impl DriveStepHost,
) {
    st.brake_10716 = 0.0;
    if inp.fuel_15316 < inp.g_gb674410 {
        st.throttle_10712 = GB_0_05F;
        st.gear_7196 = 1;
    }
    let gt = inp.game_time;
    let now = gt as f32;
    let el = (gt - f64::from(st.brake_time_6108)) as f32;

    let manual =
        if inp.brake_key_10006 == 0 && inp.manual_gas_10004 == 0 && inp.auto_pedal_9988 != 0 {
            if inp.rev_state_10008 >= 2 {
                st.brake_10716 = 1.0;
            } else if ge_or_unordered(inp.pedal_brake_10000, 0.0)
                && le_or_unordered(f64::from(inp.pedal_brake_10000), 1.0)
            {
                st.brake_10716 = inp.pedal_brake_10000;
            }
            false
        } else {
            st.brake_10716 = 0.0;
            if inp.brake_key_10006 == 1 {
                st.brake_10716 = ((f64::from(el) + GB_0_001) / (f64::from(el) + 1.0)) as f32;
            } else if inp.brake_key_10006 == 2 {
                st.brake_10716 = ((f64::from(el) + GB_0_001) / (f64::from(el) + GB_0_1)) as f32;
            }
            true
        };

    if le_or_unordered(f64::from(st.brake_10716), GB_0_001) {
        st.brake_time_6108 = now;
    } else if f64::from(inp.fwd_speed_3528) > GB_0_5
        && f64::from(st.brake_10716) > GB_0_5
        && inp.airborne_6564[0] == 0
        && inp.airborne_6564[1] == 0
    {
        st.skid_flag_15384 = if inp.ramp4.value() > 0.0 { 1 } else { 2 };
        st.skid_pts_15388[0] = gb_wheel_pt(
            &inp.mat16,
            inp.axis_z,
            inp.body_contacts_6212_01[0],
            inp.wheel_radii_7028_01[0],
        );
        st.skid_pts_15388[1] = gb_wheel_pt(
            &inp.mat16,
            inp.axis_z,
            inp.body_contacts_6212_01[1],
            inp.wheel_radii_7028_01[1],
        );
    }

    if inp.engine_on_10100 == 0 {
        st.clutch_state_6948 = 0;
    } else if st.clutch_state_6948 != 2 {
        st.drive_force_7316 = 0.0;
        st.rpm_7300 = host.record_rpm(DriveHistoryTag::Idle, 0);
        st.launch_flag_13516 = 0;
        st.gear_7196 = 1;
    } else {
        let run = (f64::from(now) - f64::from(st.throttle_time_6104)) as f32;
        let ws = drive_wheel_speed(inp, st.gear_7196);
        st.brake_flag_7208 = 0;

        // Car_UpdateTach
        let mut lifted_u16 = [0_u16; MAX_WHEELS];
        for i in 0..MAX_WHEELS {
            lifted_u16[i] = inp.airborne_6564[i] as u16;
        }
        let tach = car_tach_target(
            inp.wheel_count,
            st.gear_7196,
            ws,
            st.throttle_10712,
            inp.torque_rpm_7304,
            &inp.driving_7092,
            &lifted_u16,
            &inp.locked_6612,
            &inp.surface_grip_9840,
        );
        st.slip_scale_7352 = tach.slip_scale;
        st.rpm_7300 = host.record_rpm(DriveHistoryTag::EngineTach, tach.target_rpm.to_bits());

        // Car_CalcThrottleCap
        let cap = if st.gear_7196 == 1 || st.rpm_7300 < 1.0 {
            1.0_f32
        } else {
            let t_eng = drive_torque_at(inp, st.rpm_7300);
            let t_brk = drive_engine_brake_torque(inp, st, st.rpm_7300);
            let f_eng = drivetrain::wheel_force(&inp.spec, t_eng as f32, st.gear_7196);
            let f_brk = drivetrain::wheel_force(&inp.spec, t_brk as f32, st.gear_7196);
            let f_drv = car_drive_force(
                inp.wheel_count,
                &inp.driving_7092,
                &inp.airborne_6564,
                &inp.normal_load_3360,
                &inp.surface_grip_9840,
            );
            car_calc_throttle_cap(st.gear_7196, st.rpm_7300, f_eng, f_brk, f_drv) as f32
        };

        if !manual {
            let x = inp.manual_throttle_9996;
            if ge_or_unordered(x, 0.0) && le_or_unordered(f64::from(x), 1.0) {
                st.throttle_10712 = x;
            } else if f64::from(x) > 1.0 {
                st.throttle_10712 = 1.0;
            } else if x < 0.0 {
                st.throttle_10712 = 0.0;
            }
            if f64::from(st.throttle_10712) < GB_0_1 {
                st.throttle_time_6104 = now;
            }
            if (inp.auto_throttle_cap_10068 != 0
                || (inp.g_gb696c4c != 0 && inp.is_player_10048 != 0))
                && inp.key_hold_9985 == 0
            {
                let lim = f64::from(cap) * GB_0_9;
                if f64::from(st.throttle_10712) > lim {
                    st.throttle_10712 = lim as f32;
                }
            }
        } else {
            st.throttle_10712 = if inp.manual_gas_10004 > 0 { 1.0 } else { 0.0 };
            if st.brake_flag_7208 != 0 {
                st.throttle_10712 = 1.0;
            }
            let g = inp.manual_gas_10004;
            if g > 1 {
                if st.brake_flag_7208 == 0 {
                    st.throttle_10712 = (f64::from(run) / (f64::from(run) + GB_0_2)
                        * f64::from(st.throttle_10712))
                        as f32;
                }
            } else if g == 1 {
                let v = (f64::from(run) * GB_0_85 / (f64::from(run) + GB_0_6)
                    * f64::from(st.throttle_10712)) as f32;
                st.throttle_10712 = v;
                let lim = f64::from(cap) * GB_0_9;
                if f64::from(v) > lim {
                    st.throttle_10712 = lim as f32;
                }
            } else {
                st.throttle_time_6104 = now;
            }
        }

        let gear_cur = st.gear_7196;
        if gear_cur != 0 && gear_cur != 2 {
            if f64::from(st.throttle_10712) < GB_0_05 {
                st.throttle_10712 = GB_0_05F;
            }
        } else {
            let a = f64::from(inp.proj_speed_3524).abs();
            let d = if a < GB_1_388 {
                (GB_1_388 - a) * GB_0_72
            } else {
                0.0
            };
            let t_at = drive_torque_at(inp, st.rpm_7300) as f32;
            let u_brk = drive_engine_brake_torque(inp, st, st.rpm_7300);
            let r = -(u_brk / (f64::from(t_at) - u_brk));
            let v = r + d * GB_0_2;
            if st.gear_7196 == 2
                && gt_or_unordered(v, f64::from(st.throttle_10712))
                && f64::from(inp.proj_speed_3524).abs() < 2.0
            {
                st.throttle_10712 = v as f32;
            }
            if st.gear_7196 == 0 {
                let v2 = v * GB_0_2;
                if f64::from(st.throttle_10712) < v2 && f64::from(inp.proj_speed_3524).abs() < 2.0 {
                    st.throttle_10712 = v2 as f32;
                }
            }
        }

        let push = if manual {
            inp.manual_gas_10004 > 0
        } else {
            f64::from(inp.manual_throttle_9996) > GB_0_1
        };

        if inp.auto_gearbox_7188 != 0
            && st.gear_7196 > 0
            && !(st.shifting_7204 != 0 && st.gear_req_10054 == 0)
        {
            let cur = st.gear_7196;
            let sh = st.shifting_7204;
            if st.gear_req_10054 == -1 {
                st.gear_req_10054 = 20;
            }
            if !push && st.gear_req_10054 != 20 && cur != 2 {
                st.gear_req_10054 = 0;
            }
            let q = st.gear_req_10054;
            let mut clear = false;
            let mut go_pick = false;
            if (q == 1 || q == 100)
                && (cur > 1 || (q == 100 && cur == 1 && sh != 0 && st.target_gear_7200 > cur))
            {
                clear = true;
            }
            if !clear && q == 20 {
                if cur != 1 {
                    go_pick = true;
                } else if sh != 0 && st.target_gear_7200 == 0 {
                    clear = true;
                }
            }
            if !go_pick {
                if clear {
                    st.gear_req_10054 = 0;
                }
                if cur == 1 {
                    if sh == 0
                        && inp.mode_byte_9984 == 2
                        && push
                        && st.gear_req_10054 != 20
                        && st.gear_req_10054 != 21
                    {
                        st.gear_req_10054 = 1;
                    }
                } else {
                    go_pick = true;
                }
            }
            // Deviation DEV-012: hold current gear while all driven wheels are airborne so
            // jumping with throttle released does not drop the automatic gearbox into neutral.
            if go_pick && st.gear_req_10054 == 0 && !driven_wheels_airborne(inp) {
                let tq = drive_torque_at(inp, ws) as f32;
                let f = drivetrain::wheel_force(&inp.spec, tq, st.gear_7196) as f32;
                if f64::from(inp.torque_rpm_7304) * GB_0_2 > f64::from(ws).abs()
                    && (f64::from(st.throttle_10712) < GB_0_1 || f64::from(st.brake_10716) > GB_0_1)
                    && !(manual && inp.manual_gas_10004 != 0)
                {
                    st.gear_req_10054 = 21;
                } else {
                    let lim = f64::from(f) * GB_1_2;
                    let c = st.gear_7196;
                    if c > 2 {
                        drive_gb_best(inp, &mut st.gear_req_10054, c - 1, -1, lim, false, true);
                    }
                    let c = st.gear_7196;
                    if c < inp.gear_max_7192 {
                        drive_gb_best(inp, &mut st.gear_req_10054, c + 1, 1, lim, false, false);
                    }
                }
            }
        }

        if inp.auto_gearbox_7188 == 0 {
            let q = st.gear_req_10054;
            if (q == 1 && st.gear_7196 < inp.gear_max_7192) || (q == -1 && st.gear_7196 > 0) {
                let tq = drive_torque_at(inp, st.rpm_7300) as f32;
                let f = drivetrain::wheel_force(&inp.spec, tq, st.gear_7196) as f32;
                let lim = f64::from(f) * GB_1_1;
                if st.gear_req_10054 > 0 {
                    drive_gb_best(
                        inp,
                        &mut st.gear_req_10054,
                        st.gear_7196 + 1,
                        1,
                        lim,
                        true,
                        false,
                    );
                } else {
                    drive_gb_best(
                        inp,
                        &mut st.gear_req_10054,
                        st.gear_7196 - 1,
                        -1,
                        lim,
                        true,
                        true,
                    );
                }
            }
        }

        let dx = st.gear_req_10054;
        if dx != 0 {
            let mut set = false;
            let cur = st.gear_7196;
            let mut to2 = false;
            if dx == 21 {
                if st.target_gear_7200 != 1 && cur != 1 {
                    st.target_gear_7200 = 1;
                    set = true;
                }
            } else if dx == 22 {
                if cur != 2 {
                    to2 = true;
                }
            } else if dx > 22 && i32::from(dx) < inp.gear_max_7192 + 22 {
                let g = i32::from(dx) - 20;
                if cur != g && st.target_gear_7200 != g {
                    st.target_gear_7200 = g;
                    set = true;
                }
            } else if dx == 100 {
                if cur < 2 {
                    to2 = true;
                }
            } else if dx == 20 {
                if cur != 0 && st.target_gear_7200 != 0 {
                    st.target_gear_7200 = 0;
                    set = true;
                }
            } else {
                if st.shifting_7204 == 0 {
                    set = true;
                    st.target_gear_7200 = cur;
                }
                st.target_gear_7200 += i32::from(dx);
            }
            if to2 && st.target_gear_7200 != 2 {
                st.target_gear_7200 = 2;
                set = true;
            }
            if st.target_gear_7200 > -1 && st.target_gear_7200 < inp.gear_max_7192 + 1 {
                if set {
                    st.shifting_7204 = i32::from(dx);
                    st.shift_start_7212 = now;
                    st.shift_rpm_7312 = st.rpm_7300;
                }
            } else {
                st.target_gear_7200 = st.gear_7196;
            }
        }

        st.shift_out_15412 = 0;
        if st.shifting_7204 != 0 {
            let tg = st.target_gear_7200;
            let lim = if tg == 1 {
                inp.shift_time_neutral_7224
            } else if inp.auto_gearbox_7188 != 0 {
                inp.shift_time_auto_7220
            } else {
                inp.shift_time_manual_7216
            };
            let e = f64::from(now) - f64::from(st.shift_start_7212);
            if gt_or_unordered(e, f64::from(lim)) {
                st.gear_7196 = tg.min(inp.gear_max_7192).max(0);
                let mut v = f64::from(inp.torque_rpm_7304) * f64::from(st.throttle_10712);
                v += v;
                st.shifting_7204 = 0;
                st.shift_start_7212 = 0.0;
                st.start_time_7228 = now;
                st.rpm_7300 = host.record_rpm(DriveHistoryTag::Shift, (v as f32).to_bits());
                st.target_gear_7200 = -1;
            } else {
                let fr = e / f64::from(lim);
                let v =
                    (1.0 - fr) * f64::from(st.shift_rpm_7312) + fr * f64::from(inp.torque_rpm_7304);
                let sh = st.shifting_7204;
                st.gear_7196 = 1;
                st.rpm_7300 = host.record_rpm(DriveHistoryTag::Shifting, (v as f32).to_bits());
                st.shift_out_15412 = sh;
            }
        }

        let t_at = drive_torque_at(inp, st.rpm_7300) as f32;
        let u_brk = drive_engine_brake_torque(inp, st, st.rpm_7300) as f32;
        let t_thr = drivetrain::throttle_torque(t_at, u_brk, st.throttle_10712) as f32;
        st.drive_force_7316 = drivetrain::wheel_force(&inp.spec, t_thr, st.gear_7196) as f32;

        if ge_or_unordered(
            f64::from(now) - f64::from(st.start_time_7228),
            f64::from(inp.stall_delay_7232),
        ) {
            if inp.auto_gearbox_7188 == 0
                && st.gear_7196 != 1
                && gt_or_unordered(
                    f64::from(inp.torque_rpm_7304) * GB_0_1,
                    f64::from(st.rpm_7300),
                )
            {
                st.starter_req_10108 = -1;
            }
            st.start_time_7228 = 0.0;
        }
        st.launch_flag_13516 = i32::from(
            f64::from(now) - f64::from(st.throttle_time_6104) < 2.0
                && inp.fwd_speed_3528 < 10.0
                && f64::from(st.throttle_10712) > GB_0_5,
        );
        let ft = inp.frame_dt as f32;
        if inp.fuel_drain_on_10080 != 0 {
            let rv = inp.ramp5.value();
            let drain = (rv
                * (f64::from(st.rpm_7300).abs() * f64::from(st.throttle_10712)
                    / f64::from(inp.torque_rpm_7304))
                * f64::from(ft)) as f32;
            st.ramp1.down(drain);
        }
        if st.ramp1.value() > 0.0 {
            st.no_fuel_15484 = 0;
            st.clutch_state_6948 = 2;
        } else {
            st.drive_force_7316 = 0.0;
            st.launch_flag_13516 = 0;
            st.no_fuel_15484 = 1;
            st.clutch_state_6948 = 3;
        }
        st.fuel_val_15476 = st.ramp1.value() as f32;
    }

    // shared:
    st.saved_target_15332 = st.target_gear_7200;
    st.saved_shift_start_15376 = st.shift_start_7212;
    st.saved_start_time_15380 = st.start_time_7228;
    st.drive_force_7316 = host.record_force(st.drive_force_7316.to_bits());

    if st.clutch_state_6948 == 2
        && st.starter_req_10108 == -1
        && f64::from(inp.g_gb674410) * 4.0 < f64::from(now) - f64::from(st.starter_time_6952)
    {
        st.clutch_state_6948 = 3;
    }
    let cl = st.clutch_state_6948;
    if cl == 3 {
        let d = (f64::from(now) - f64::from(st.slip_time_6956)) as f32;
        // Full f64 frame_dt preserved for g_gb67440c - Game_FrameTime() < d
        if f64::from(inp.g_gb67440c) - inp.frame_dt < f64::from(d) {
            st.clutch_state_6948 = 0;
        }
        st.starter_req_10108 = 0;
        return;
    }
    st.slip_time_6956 = now;
    let rq = st.starter_req_10108;
    if rq == 1 {
        st.clutch_state_6948 = 1;
    } else if cl == 0 {
        st.starter_time_6952 = now;
    }
    if st.clutch_state_6948 == 1 {
        let e = f64::from(now) - f64::from(st.starter_time_6952);
        if !(f64::from(inp.g_gb674410) < e && inp.is_player_10048 == 1 && rq == 0)
            && inp.is_player_10048 != 0
        {
            st.starter_req_10108 = 0;
            return;
        }
        if le_or_unordered(st.ramp1.value(), 0.0) {
            st.clutch_state_6948 = 0;
        } else {
            st.clutch_state_6948 = 2;
        }
    }
    st.starter_req_10108 = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wear_ramp_set_raw_and_step_edge_cases() {
        let mut r = WearRamp {
            level: 0,
            max_level: 10,
            kind: -4,
            frac: 0.0,
            rate: 0.1,
        };
        wear_ramp_set(&mut r, false, 0.5);
        assert_eq!(r.level, 0);
        wear_ramp_set(&mut r, true, f32::NAN);
        assert_eq!(r.level, 0);
        wear_ramp_set(&mut r, true, -0.1);
        assert_eq!(r.level, 0);
        wear_ramp_set(&mut r, true, 1.1);
        assert_eq!(r.level, 0);
        wear_ramp_set(&mut r, true, 0.55);
        assert_eq!(r.level, 5);
        assert_eq!(r.frac, 0.55);

        wear_ramp_set_raw(&mut r, true, 11);
        assert_eq!(r.level, 5);
        wear_ramp_set_raw(&mut r, true, -5);
        assert_eq!(r.level, 5);
        wear_ramp_set_raw(&mut r, true, -2);
        assert_eq!(r.level, -2);
        assert_eq!(r.frac, -0.2);

        // Step negative toward kind = -4
        wear_ramp_step(&mut r, true);
        assert_eq!(r.level, -3);
        assert_eq!(r.frac, 0.75);
        wear_ramp_step(&mut r, true);
        wear_ramp_step(&mut r, true);
        assert_eq!(r.level, -4);
        assert_eq!(r.frac, 1.0);

        // Negative with kind == 0 clamps level to 0 and zeroes frac safely without div-by-zero
        r.kind = 0;
        r.level = -1;
        r.frac = 0.5;
        wear_ramp_step(&mut r, true);
        assert_eq!(r.level, 0);
        assert_eq!(r.frac, 0.0);

        // Step positive clamped at max_level
        r.level = 9;
        wear_ramp_step(&mut r, true);
        assert_eq!(r.level, 10);
        assert_eq!(r.frac, 1.0);
        wear_ramp_step(&mut r, true);
        assert_eq!(r.level, 10);
    }

    #[test]
    fn wheel_advance_ramps_signs_and_clamps() {
        let mut ramps = [WearRamp::default(); WEAR_RAMP_COUNT];
        ramps[3 + 2] = WearRamp {
            level: 0,
            max_level: 10,
            kind: 0,
            frac: 0.8,
            rate: 0.5,
        };
        ramps[11 + 2] = WearRamp {
            level: 0,
            max_level: 10,
            kind: -10,
            frac: -0.9,
            rate: 0.5,
        };
        ramps[19 + 2] = WearRamp {
            level: 0,
            max_level: 4,
            kind: 0,
            frac: 0.25,
            rate: 0.5,
        };
        wheel_advance_ramps(&mut ramps, 2, 1.0);
        assert_eq!(ramps[3 + 2].frac, 1.0);
        assert_eq!(ramps[3 + 2].level, 10);
        // level == 0 uses sign = -1.0 -> -0.9 - 0.5 clamped to -1.0
        assert_eq!(ramps[11 + 2].frac, -1.0);
        assert_eq!(ramps[11 + 2].level, -10);
        assert_eq!(ramps[19 + 2].frac, 0.75);
        assert_eq!(ramps[19 + 2].level, 3);

        // NaN dt clamps ramp[11+i] to -1.0 via !(v >= -1.0)
        ramps[11 + 2].level = 2;
        ramps[11 + 2].frac = 0.2;
        wheel_advance_ramps(&mut ramps, 2, f32::NAN);
        assert_eq!(ramps[11 + 2].frac, -1.0);

        // Out-of-bounds wheel index is a safe no-op
        wheel_advance_ramps(&mut ramps, 8, 1.0);
    }

    #[test]
    fn wheel_step_level_and_control_move_quirks() {
        let mut r = WearRamp {
            level: 3,
            max_level: 4,
            kind: 0,
            frac: 0.9,
            rate: 1.0,
        };
        let mut amt = 0.0_f32;
        assert_eq!(wheel_step_level(&mut r, &mut amt, 1.0), 0);
        amt = f32::NAN;
        assert_eq!(wheel_step_level(&mut r, &mut amt, 1.0), 0);
        amt = 0.5;
        // rate == 0 clears ramp and returns 1
        assert_eq!(wheel_step_level(&mut r, &mut amt, 0.0), 1);
        assert_eq!(r.level, 0);
        assert_eq!(r.frac, 0.0);

        // Partial step down toward notch 3/4 = 0.75
        r.level = 3;
        r.frac = 0.9;
        amt = 0.05;
        assert_eq!(wheel_step_level(&mut r, &mut amt, 1.0), 0);
        assert_eq!(amt, 0.0);
        assert!((r.frac - 0.85).abs() < 1e-6);

        // Reaching notch decrements amount and returns 1
        amt = 0.5;
        assert_eq!(wheel_step_level(&mut r, &mut amt, 1.0), 1);
        assert!((r.frac - 0.75).abs() < 1e-6);
        assert!((amt - 0.4).abs() < 1e-6);

        // Control_Move gear 3..11 cap leaves *amount unzeroed and returns 1
        let mut g = WearRamp {
            level: 3,
            max_level: 6,
            kind: 0,
            frac: 0.6,
            rate: 0.0,
        };
        let mut neg_amt = -0.2_f32;
        let res = control_move(&mut g, 5, &mut neg_amt, 1.0);
        assert_eq!(res, 1);
        assert_eq!(g.level, 4); // max_level - 2
        assert_eq!(neg_amt, -0.2_f32); // unzeroed per retail!

        // Control_Move positive amount bringing toward 0
        let mut pos_amt = 0.1_f32;
        g.frac = 0.5;
        g.level = 3;
        assert_eq!(control_move(&mut g, 0, &mut pos_amt, 1.0), 1);
        assert_eq!(pos_amt, 0.0);
        assert!((g.frac - 0.4).abs() < 1e-6);

        // Control_Move secondary branches: speed == 0, al <= *amount, aa >= room, negative lim
        let mut s0_amt = 0.2_f32;
        assert_eq!(control_move(&mut g, 0, &mut s0_amt, 0.0), 1);
        assert_eq!(g.level, 0);
        assert_eq!(g.frac, 0.0);

        g.frac = -0.2;
        g.level = -1;
        let mut big_pos = 0.5_f32;
        assert_eq!(control_move(&mut g, 0, &mut big_pos, 1.0), 0);
        assert!((big_pos - 0.3).abs() < 1e-6);
        assert_eq!(g.frac, 0.0);

        g.frac = -0.5;
        g.level = -3;
        let mut neg_partial = -0.2_f32;
        assert_eq!(control_move(&mut g, 0, &mut neg_partial, 1.0), 1);
        assert_eq!(neg_partial, 0.0);
        assert!((g.frac + 0.7).abs() < 1e-6);

        let mut neg_sat = -1.0_f32;
        assert_eq!(control_move(&mut g, 0, &mut neg_sat, 1.0), 0);
        assert_eq!(g.frac, -1.0);
        assert_eq!(g.level, g.max_level);
        assert!((neg_sat + 0.7).abs() < 1e-5);
    }

    #[test]
    fn min_wear_wheel_speed_brake_throttle_and_tach() {
        let mut ramps = [WearRamp {
            level: 0,
            max_level: 10,
            kind: 0,
            frac: 0.0,
            rate: 0.0,
        }; WEAR_RAMP_COUNT];
        ramps[0].level = 5; // 1 - 5*0.7/10 = 0.65 (f64)
        ramps[1].level = 5; // 1 - 5*0.3/10 = 0.85
        ramps[3].level = 4; // flag==0, n==4 -> 1 - 4*0.6/10 = 0.76
        let flags = [0_i32; MAX_WHEELS];
        let mw = car_min_wear_factor(4, &ramps, &flags);
        assert!((mw - 0.65).abs() < 1e-12);

        // WheelSpeed neutral gear == 1 -> 0
        let driving = [1, 1, 1, 1, 0, 0, 0, 0];
        let lifted = [0_i16; MAX_WHEELS];
        assert_eq!(
            car_wheel_speed(1, 3.0, 4, &driving, &lifted, 0.5, 20.0, 100.0),
            0.0
        );
        // Min 5% clamp
        assert_eq!(
            car_wheel_speed(2, 1.0, 4, &driving, &lifted, 0.5, 0.1, 100.0),
            5.0
        );
        // Normal wheel speed
        let ws = car_wheel_speed(2, 4.0, 4, &driving, &lifted, 0.5, 20.0, 100.0);
        assert!((ws - (20.0 / 0.5 * 4.0 * 0.159_154_943_091_884_85) as f32).abs() < 1e-5);

        // EngineBrakeTorque neutral == 0, gear 1002 hits integer (1002-2)/1000 == 1 -> 0
        assert_eq!(car_engine_brake_torque(1, 50.0, 0.2, 0.1, 0.25), 0.0);
        assert_eq!(car_engine_brake_torque(1002, 50.0, 0.2, 0.1, 0.25), 0.0);
        let eb2 = car_engine_brake_torque(2, 50.0, 0.2, 0.1, 0.25);
        let expected_eb2 = drivetrain::engine_brake(50.0, 0.2, 0.1, 0.25);
        assert_eq!(eb2, expected_eb2);

        // CalcThrottleCap
        assert_eq!(car_calc_throttle_cap(1, 50.0, 100.0, -20.0, 50.0), 1.0);
        assert_eq!(car_calc_throttle_cap(2, 0.5, 100.0, -20.0, 50.0), 1.0);
        assert_eq!(car_calc_throttle_cap(2, 50.0, 100.0, -20.0, 0.0), 1.0);
        let cap_fwd = car_calc_throttle_cap(2, 50.0, 100.0, -20.0, 40.0);
        assert!((cap_fwd - 0.45).abs() < 1e-12);
        let cap_rev = car_calc_throttle_cap(0, 50.0, -100.0, 20.0, 40.0);
        assert!((cap_rev - 0.45).abs() < 1e-12);

        // Tach target: all 5 RPM/slip branches
        let tach_neg = car_tach_target(
            4,
            2,
            -5.0,
            0.5,
            100.0,
            &driving,
            &[0; MAX_WHEELS],
            &[0; MAX_WHEELS],
            &[0.8; MAX_WHEELS],
        );
        assert_eq!(tach_neg.slip_scale, 0.3);
        assert_eq!(tach_neg.target_rpm, 150.0);

        // Neutral / all slipping -> throttle * torque_rpm * 3.0
        let tach_neutral = car_tach_target(
            4,
            1,
            40.0,
            0.4,
            100.0,
            &driving,
            &[0; MAX_WHEELS],
            &[0; MAX_WHEELS],
            &[0.8; MAX_WHEELS],
        );
        assert_eq!(tach_neutral.slip_scale, 1.0);
        assert!((tach_neutral.target_rpm - 120.0).abs() < 1e-5);

        // All gripping -> (((1 - a) + a) * 3 * throttle * torque_rpm)
        let tach_grip = car_tach_target(
            4,
            2,
            40.0,
            0.4,
            100.0,
            &driving,
            &[0; MAX_WHEELS],
            &[1, 1, 1, 1, 0, 0, 0, 0],
            &[0.8; MAX_WHEELS],
        );
        assert_eq!(tach_grip.slip_scale, 1.0);
        assert!((tach_grip.target_rpm - 120.0).abs() < 1e-5);

        // Low-RPM blend (rpm < torque_rpm * 0.5): r = 2*(25/100) = 0.5, q = 0.5
        let tach_blend = car_tach_target(
            4,
            2,
            25.0,
            0.6,
            100.0,
            &driving,
            &[0; MAX_WHEELS],
            &[0; MAX_WHEELS],
            &[0.8; MAX_WHEELS],
        );
        assert!((tach_blend.slip_scale - (0.5 * 0.3 + 0.5) as f32).abs() < 1e-6);
        assert!((tach_blend.target_rpm - (60.0 + 12.5)).abs() < 1e-5);

        // Normal passthrough (rpm >= torque_rpm * 0.5) and 5% floor clamp
        let tach_norm = car_tach_target(
            4,
            2,
            70.0,
            0.6,
            100.0,
            &driving,
            &[0; MAX_WHEELS],
            &[0; MAX_WHEELS],
            &[0.8; MAX_WHEELS],
        );
        assert_eq!(tach_norm.slip_scale, 1.0);
        assert_eq!(tach_norm.target_rpm, 70.0);

        let tach_floor = car_tach_target(
            4,
            1,
            10.0,
            0.0,
            100.0,
            &driving,
            &[0; MAX_WHEELS],
            &[0; MAX_WHEELS],
            &[0.8; MAX_WHEELS],
        );
        assert_eq!(tach_floor.target_rpm, 5.0);
    }

    #[test]
    fn axle_flat_ground_normal_and_water_buoyancy() {
        let pts = [
            Vec3::new(-1.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
        ];
        let nrms = [Vec3::new(0.0, 0.0, 1.0); 4];
        let touch = [1_u16; 4];
        assert_eq!(car_axle_flat(3, 0, &touch, &pts, &nrms, 1.0, 0.1), 1);
        assert_eq!(car_axle_flat(4, 4, &touch, &pts, &nrms, 1.0, 0.1), 0);
        for k in 0..4 {
            assert_eq!(car_axle_flat(4, k, &touch, &pts, &nrms, 1.0, 0.1), 1);
        }

        let gn = body_ground_normal(4, 0, 0.0, 0, 1, Vec3::new(0.0, 0.0, 1.0), &touch, &pts);
        assert!(gn.z.abs() > 0.99);
        // Non-4-wheel and i2232 fallbacks return fallback_normal
        let fb = Vec3::new(0.1, 0.2, 0.9);
        assert_eq!(body_ground_normal(6, 0, 0.0, 0, 1, fb, &touch, &pts), fb);
        assert_eq!(body_ground_normal(4, 0, 0.0, 1, 1, fb, &touch, &pts), fb);
        assert_eq!(
            body_ground_normal(4, 0, 0.0, 0, 1, fb, &[1, 1, 0, 0], &pts),
            fb
        );

        let deep_in = BodyInWaterInput {
            has_water_contact: true,
            is_player_cab: true,
            body_mat: Mat3x4 {
                m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -4.0],
            },
            hub0: Vec3::ZERO,
            hub2: Vec3::ZERO,
            spring_len0: 0.5,
            wheel_radius: 0.5,
            gravity_dir: Vec3::new(0.0, 0.0, 1.0),
            gravity_scale: 0.5,
            vel: Vec3::new(2.0, 0.0, 0.0),
            spin: Vec3::new(0.0, 0.0, 1.0),
            speed_sq: 4.0,
            damp_vel: 0.5,
            damp_spin: 0.25,
        };
        let w = body_in_water(&deep_in);
        assert!(w.in_water);
        assert!(w.set_deep_cab);
        assert!(w.depth_abs > 3.0);

        // Shallow water (0 < depth_abs <= 3.0) sets in_water without deep cab
        let mut shallow_in = deep_in;
        shallow_in.body_mat.m[11] = -0.5;
        let ws = body_in_water(&shallow_in);
        assert!(ws.in_water && !ws.set_deep_cab && ws.depth_abs > 0.0 && ws.depth_abs <= 3.0);

        // Dry path (no water contact)
        let mut dry_in = deep_in;
        dry_in.has_water_contact = false;
        let wd = body_in_water(&dry_in);
        assert!(!wd.in_water && !wd.set_deep_cab && wd.depth_abs == 0.0);
        assert_eq!(wd.vel_damp, Vec3::ZERO);
    }

    #[test]
    fn wheel_roll_drag_kinds_and_tuning_tables() {
        let base = WheelRollDragInput {
            has_material: true,
            surface_kind: 0,
            mat_kind: 1,
            has_water_height: true,
            water_surface_z: 2.0,
            hit_z: 1.0,
            airborne: false,
            speed_limit: 8.0,
            spin_t: 15.0,
            load: 0.02,
            grip: 1000.0,
            surface_grip: 0.5,
            mass: 5000.0,
            water_drag_coeff: 1.0,
            frame_dt: 0.02,
            game_time: 120.0,
            puncture_scale: 10.0,
            wheel_punctured: false,
            wear_level: 1,
            wear_max_level: 4,
            wear_frac: 0.25,
            spring_len: 0.5,
            wheel_dir: Vec3::new(0.0, 1.0, 0.0),
        };
        for kind in [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13] {
            let mut inp = base;
            inp.mat_kind = kind;
            let out = wheel_roll_drag(&inp);
            assert!(out.drag_scalar < 0.0, "kind {kind} should oppose motion");
            assert_eq!(out.punctured, kind == 13);
            if kind == 13 {
                assert!((out.puncture_time - 117.5).abs() < 1e-5);
            }
        }

        // Missing material returns zero drag and no puncture
        let mut no_mat = base;
        no_mat.has_material = false;
        let nm = wheel_roll_drag(&no_mat);
        assert_eq!(nm.drag_scalar, 0.0);
        assert_eq!(nm.drag_vec, Vec3::ZERO);
        assert!(!nm.punctured);

        // wr_limit quadratic clamping triggered at tiny speed_limit
        let mut clamped = base;
        clamped.mat_kind = 2;
        clamped.speed_limit = 0.005;
        clamped.mass = 100.0;
        let unclamped_d = (15.0_f64 / 25.0 * f64::from(0.02_f32) * 1000.0) as f32;
        let clamped_out = wheel_roll_drag(&clamped);
        assert!(clamped_out.drag_scalar < 0.0 && (-clamped_out.drag_scalar) < unclamped_d);

        // Airborne water (kind 4) still applies water drag; airborne spike (kind 13) does NOT puncture
        let mut air_water = base;
        air_water.mat_kind = 4;
        air_water.airborne = true;
        air_water.has_water_height = false;
        assert!(wheel_roll_drag(&air_water).drag_scalar < 0.0);

        let mut air_spike = base;
        air_spike.mat_kind = 13;
        air_spike.airborne = true;
        let as_out = wheel_roll_drag(&air_spike);
        assert_eq!(as_out.drag_scalar, 0.0);
        assert!(!as_out.punctured);

        let mut d26 = [0xDEAD_BEEF_u32; 28];
        apply_tuning_defaults_26(&mut d26);
        assert_eq!(d26[0], 0xDEAD_BEEF);
        assert_eq!(d26[14], 0xDEAD_BEEF);
        assert_eq!(d26[1], 1036831949);
        assert_eq!(d26[27], 1084227584);

        let mut d78 = [0xDEAD_BEEF_u32; 84];
        apply_tuning_defaults_78(&mut d78);
        for untouched in [0, 14, 28, 42, 56, 70] {
            assert_eq!(d78[untouched], 0xDEAD_BEEF);
        }
        assert_eq!(d78[1], 1058642330);
        assert_eq!(d78[81], 1061997773);
        assert_eq!(d78[83], 0);
    }

    #[test]
    fn cab_hit_wheel_damage_random_setting_and_front_ramp() {
        let mut wear = [WearRamp::default(); WEAR_RAMP_COUNT];
        wear[0] = WearRamp {
            level: 1,
            max_level: 4,
            kind: 0,
            frac: 0.25,
            rate: 0.1,
        };
        wear[1] = WearRamp {
            level: 0,
            max_level: 4,
            kind: 0,
            frac: 0.0,
            rate: 0.1,
        };
        wear[2] = WearRamp {
            level: 0,
            max_level: 4,
            kind: -4,
            frac: 0.0,
            rate: 0.1,
        };
        wear[3] = WearRamp {
            level: 0,
            max_level: 4,
            kind: 0,
            frac: 0.0,
            rate: 0.2,
        };
        let mut ramp0 = ControlRamp::new();
        let mut hubs = [Vec3::ZERO; MAX_WHEELS];
        hubs[0] = Vec3::new(0.0, 2.0, -0.5);
        let inp = CabHitInput {
            enabled_10058: true,
            is_player_10048: true,
            type_wheel_count: 1,
            point: Vec3::new(0.1, 2.0, -0.5),
            normal: Vec3::new(0.0, 0.0, 1.0),
            force: 8.0, // f = 7.0 > 5.0
            mat16: Mat3x4::IDENTITY,
            gravity_dir: Vec3::AXIS_Z,
            hubs_7356: hubs,
        };
        let mut seq = [30_000_i32, 10_000_i32].into_iter();
        let mut rng = || seq.next().unwrap_or(0);
        cab_hit(&inp, &mut wear, &mut ramp0, &mut rng);
        // Wheel 0 ramp advanced, setting 2 set to -1 (10_000 <= 16_000), wear[0] hit level 2 -> ramp0.down(0.5)
        assert!(wear[3].frac > 0.0);
        assert_eq!(wear[2].level, -1);
        assert_eq!(wear[0].level, 2);
        assert!((ramp0.position() - 0.5).abs() < 1e-6);

        // Side-front branch (0.36*y <= |x| < 1.75*y) uses h * (h * rate) for wear[1]
        let mut wear2 = [WearRamp::default(); WEAR_RAMP_COUNT];
        wear2[0] = WearRamp {
            level: 0,
            max_level: 4,
            kind: 0,
            frac: 0.0,
            rate: 0.05,
        };
        wear2[1] = WearRamp {
            level: 0,
            max_level: 4,
            kind: 0,
            frac: 0.0,
            rate: 0.05,
        };
        let mut inp2 = inp;
        inp2.point = Vec3::new(2.0, 2.0, 0.0); // |x|=2 >= 0.72 and < 3.5
        inp2.force = 5.0; // f = 4, h = 2 -> wear[1].frac = 2 * (2 * 0.05) = 0.2
        let mut rng2 = || 0;
        cab_hit(&inp2, &mut wear2, &mut ramp0, &mut rng2);
        assert!((wear2[1].frac - 0.2).abs() < 1e-6);
    }

    #[test]
    fn wheel_surface_kinds_patch_and_gravel_contact() {
        let base = WheelSurfaceInput {
            mat_kind0: 1,
            mat_kind: 8,
            effective_kind: 13, // patch override: ret=13 while switch uses mat_kind=8
            mat_param_count: 4,
            mat_params_bits: [
                2_u32,
                5000.0_f32.to_bits(),
                0.7_f32.to_bits(),
                0.05_f32.to_bits(),
            ],
            weather_wet_69784c: 1,
            global_grip_696bdc: 1.0,
            tbl_rough_b: 0.02,
            tbl_rough_a: 0.03,
            tbl_grip: 0.8,
            frame_dt: 0.02,
            speed_6500: 8.0,
            slip_cos_6780: 0.9,
            slip_sin_6748: 0.4,
            slip_angle_6704: 0.3,
            wheel_slip_6596: 1,
            locked_6612: 0,
            airborne_6564: false,
            is_player_10048: true,
            game_mode_10092: 2,
            spring_len_8092: 0.4,
            shake_3644: 0.0,
            shake_vel_3676: 0.0,
            ramp2: ControlRamp::new(),
            cab_pos_52: Vec3::ZERO,
            camera_pos: Vec3::new(0.0, 100.0, 0.0),
            hit_point: Vec3::new(1.0, 2.0, 0.0),
            hit_normal: Vec3::AXIS_Z,
            mass_9792: 5000.0,
            inv_frame_2304: Mat3x4::IDENTITY,
        };
        let mut draws = 0;
        let out = wheel_surface(&base, &mut || {
            draws += 1;
            20_000
        });
        assert_eq!(out.kind_ret, 13);
        assert!(out.gravel_hit);
        assert_eq!(out.gravel_flag_15448, 2);
        assert!((out.gravel_impulse_15452.z - 10_000.0).abs() < 1e-3);
        assert_eq!(out.slip_mark_13520, 2);
        assert_eq!(draws, 1); // player skips camera rand(), draws once in shared Ws_Shake

        // Airborne mat_kind=8 still executes shared Ws_Shake (draws=1) and skips gravel_hit
        let mut air8 = base;
        air8.airborne_6564 = true;
        let mut air_draws = 0;
        let out_air = wheel_surface(&air8, &mut || {
            air_draws += 1;
            20_000
        });
        assert!(!out_air.gravel_hit);
        assert_eq!(air_draws, 1);

        // Exercise remaining kinds: 1, 2, 3, 4, 6, 9
        for mk in [1, 2, 3, 4, 6, 9] {
            let mut k_in = base;
            k_in.mat_kind = mk;
            k_in.effective_kind = mk;
            k_in.mat_param_count = 2;
            k_in.mat_params_bits = [0.6_f32.to_bits(), 0.02_f32.to_bits(), 0, 0];
            let res = wheel_surface(&k_in, &mut || 16_000);
            assert_eq!(res.kind_ret, mk);
            assert!(!res.gravel_hit);
        }
    }

    struct MockDriveHost {
        rpm_calls: Vec<(DriveHistoryTag, f32)>,
        force_calls: Vec<u32>,
    }

    impl DriveStepHost for MockDriveHost {
        fn record_rpm(&mut self, tag: DriveHistoryTag, value_bits: u32) -> f32 {
            let v = f32::from_bits(value_bits);
            self.rpm_calls.push((tag, v));
            v
        }
        fn record_force(&mut self, value_bits: u32) -> f32 {
            self.force_calls.push(value_bits);
            f32::from_bits(value_bits)
        }
    }

    #[test]
    fn car_drive_step_gb_wheel_shifting_and_clutch_cl3() {
        let mut gear_ratio = [0.0_f32; drivetrain::GEAR_SLOT_COUNT];
        gear_ratio[0] = -4.0;
        gear_ratio[2] = 4.0;
        gear_ratio[3] = 2.5;
        gear_ratio[4] = 1.5;
        let spec = DrivetrainSpec {
            wheel_radius: 0.5,
            fuel_coeff_12: 1.0,
            fuel_coeff_16: 1.0,
            gear_count: 4,
            roll_speed_factor: 0.1,
            air_drag: 0.5,
            max_torque: 1000.0,
            engine_brake: 0.05,
            final_drive: 3.5,
            gear_ratio,
            torque_rpm: 1500.0,
        };
        let mut cab_ratios = [0.0_f32; CAB_GEAR_SLOTS];
        cab_ratios[0] = -4.0;
        cab_ratios[2] = 4.0;
        cab_ratios[3] = 2.5;
        cab_ratios[4] = 1.5;

        let mut ramp0 = ControlRamp::new();
        ramp0.set_range(0, 0.0, 1000.0, 1.0);
        let mut ramp1 = ControlRamp::new();
        ramp1.set_range(0, 0.0, 100.0, 100.0);
        let ramp4 = ControlRamp::new();
        let ramp5 = ControlRamp::new();
        let ramp6 = ControlRamp::new();

        let inp = CarDriveStepInput {
            spec,
            game_time: 10.0,
            frame_dt: 0.02,
            g_gb674410: 0.5,
            g_gb67440c: 1.0,
            g_gb696c4c: 0,
            axis_z: Vec3::AXIS_Z,
            mat16: Mat3x4::IDENTITY,
            wheel_count: 4,
            wheel_radius_7024: 0.5,
            fwd_speed_3528: 5.0,
            proj_speed_3524: 5.0,
            torque_rpm_7304: 1500.0,
            engine_brake_7308: 0.05,
            gear_max_7192: 4,
            auto_gearbox_7188: 1,
            shift_time_manual_7216: 0.3,
            shift_time_auto_7220: 0.2,
            shift_time_neutral_7224: 0.1,
            stall_delay_7232: 1.0,
            fuel_15316: 50.0,
            engine_on_10100: 1,
            fuel_drain_on_10080: 1,
            auto_throttle_cap_10068: 0,
            is_player_10048: 1,
            mode_byte_9984: 2,
            key_hold_9985: 0,
            auto_pedal_9988: 1,
            manual_throttle_9996: 0.8,
            pedal_brake_10000: 0.8, // > 0.5 -> triggers Gb_Wheel!
            manual_gas_10004: 0,
            brake_key_10006: 0,
            rev_state_10008: 0,
            cab_gear_ratios_7236: cab_ratios,
            driving_7092: [0, 0, 1, 1, 0, 0, 0, 0],
            airborne_6564: [0; MAX_WHEELS],
            locked_6612: [0; MAX_WHEELS],
            normal_load_3360: [9800.0; MAX_WHEELS],
            surface_grip_9840: [0.8; MAX_WHEELS],
            body_contacts_6212_01: [Vec3::new(-1.0, 2.0, -0.5), Vec3::new(1.0, 2.0, -0.5)],
            wheel_radii_7028_01: [0.5, 0.5],
            ramp0,
            ramp4,
            ramp5,
            ramp6,
        };
        let mut st = CarDriveStepState {
            brake_10716: 0.0,
            throttle_10712: 0.5,
            gear_7196: 2,
            target_gear_7200: -1,
            shifting_7204: 0,
            brake_flag_7208: 0,
            shift_start_7212: 0.0,
            start_time_7228: 0.0,
            rpm_7300: 1200.0,
            shift_rpm_7312: 0.0,
            drive_force_7316: 0.0,
            slip_scale_7352: 0.0,
            brake_time_6108: 9.0,
            throttle_time_6104: 9.0,
            clutch_state_6948: 2,
            starter_time_6952: 0.0,
            slip_time_6956: 9.0,
            gear_req_10054: 0,
            starter_req_10108: 0,
            launch_flag_13516: 0,
            shift_out_15412: 0,
            no_fuel_15484: 0,
            fuel_val_15476: 0.0,
            saved_target_15332: 0,
            saved_shift_start_15376: 0.0,
            saved_start_time_15380: 0.0,
            skid_flag_15384: 0,
            skid_pts_15388: [Vec3::ZERO; 2],
            ramp1,
        };
        let mut host = MockDriveHost {
            rpm_calls: Vec::new(),
            force_calls: Vec::new(),
        };
        car_drive_step(&inp, &mut st, &mut host);
        assert_eq!(st.skid_flag_15384, 1);
        assert!((st.skid_pts_15388[0].z - 0.0).abs() < 1e-5);
        assert!((st.skid_pts_15388[1].x - 1.0).abs() < 1e-5);
        assert_eq!(host.rpm_calls[0].0, DriveHistoryTag::EngineTach);
        assert_eq!(host.force_calls.len(), 1);
        assert!(st.ramp1.position() < 1.0);

        // Engine off preserves raw f7316 bits into record_force and sets clutch=0
        let mut inp_off = inp;
        inp_off.engine_on_10100 = 0;
        let sentinel_bits = 123.5_f32.to_bits();
        st.drive_force_7316 = f32::from_bits(sentinel_bits);
        host.force_calls.clear();
        car_drive_step(&inp_off, &mut st, &mut host);
        assert_eq!(st.clutch_state_6948, 0);
        assert_eq!(host.force_calls[0], sentinel_bits);

        // Clutch state 3 uses full f64 frame_dt against g_gb67440c
        st.clutch_state_6948 = 3;
        st.slip_time_6956 = 9.01;
        let mut inp_cl3 = inp;
        inp_cl3.engine_on_10100 = 1;
        inp_cl3.game_time = 10.0; // d = 0.99; g_gb67440c - frame_dt = 0.98 < 0.99 -> clutch = 0
        car_drive_step(&inp_cl3, &mut st, &mut host);
        assert_eq!(st.clutch_state_6948, 0);
    }

    #[test]
    fn stage_4b_3b_review_regressions_and_branches() {
        // 1. car_drive_step: gear_max_7192 < 0 does not panic on shift completion & NaN shift finishes
        let mut spec = DrivetrainSpec {
            wheel_radius: 0.5,
            fuel_coeff_12: 340.0,
            fuel_coeff_16: 0.44,
            gear_count: 5,
            roll_speed_factor: 1.0,
            air_drag: 1.5,
            max_torque: 1200.0,
            engine_brake: 2.0,
            final_drive: 4.0,
            gear_ratio: [0.0; 15],
            torque_rpm: 30.0,
        };
        spec.gear_ratio[0] = -4.0;
        spec.gear_ratio[2] = 4.5;
        spec.gear_ratio[3] = 2.5;
        spec.gear_ratio[4] = 1.5;
        let mut cab_ratios = [0.0_f32; CAB_GEAR_SLOTS];
        cab_ratios[..15].copy_from_slice(&spec.gear_ratio);
        let mut ramp0 = ControlRamp::new();
        ramp0.set_range(0, 0.0, 1200.0, 1.0);
        let mut ramp1 = ControlRamp::new();
        ramp1.set_range(0, 0.0, 100.0, 100.0);
        let mut ramp5 = ControlRamp::new();
        ramp5.set_range(0, 0.0, 1.0, 1.0);
        let mut ramp6 = ControlRamp::new();
        ramp6.set_range(0, 0.0, 0.5, 1.0);

        let base_inp = CarDriveStepInput {
            spec,
            game_time: 10.0,
            frame_dt: 0.02,
            g_gb674410: 0.5,
            g_gb67440c: 1.0,
            g_gb696c4c: 0,
            axis_z: Vec3::AXIS_Z,
            mat16: Mat3x4::IDENTITY,
            wheel_count: 4,
            wheel_radius_7024: 0.5,
            fwd_speed_3528: 5.0,
            proj_speed_3524: 0.5,
            torque_rpm_7304: 30.0,
            engine_brake_7308: 2.0,
            gear_max_7192: 4,
            auto_gearbox_7188: 0,
            shift_time_manual_7216: 0.2,
            shift_time_auto_7220: 0.2,
            shift_time_neutral_7224: 0.1,
            stall_delay_7232: 0.5,
            fuel_15316: 50.0,
            engine_on_10100: 1,
            fuel_drain_on_10080: 1,
            auto_throttle_cap_10068: 0,
            is_player_10048: 1,
            mode_byte_9984: 2,
            key_hold_9985: 0,
            auto_pedal_9988: 1,
            manual_throttle_9996: 0.0,
            pedal_brake_10000: 0.0,
            manual_gas_10004: 0,
            brake_key_10006: 0,
            rev_state_10008: 0,
            cab_gear_ratios_7236: cab_ratios,
            driving_7092: [0, 0, 1, 1, 0, 0, 0, 0],
            airborne_6564: [0; MAX_WHEELS],
            locked_6612: [0; MAX_WHEELS],
            normal_load_3360: [9800.0; MAX_WHEELS],
            surface_grip_9840: [0.8; MAX_WHEELS],
            body_contacts_6212_01: [Vec3::ZERO; 2],
            wheel_radii_7028_01: [0.5; 2],
            ramp0,
            ramp4: ramp5,
            ramp5,
            ramp6,
        };
        let base_st = CarDriveStepState {
            brake_10716: 0.0,
            throttle_10712: 0.0,
            gear_7196: 2,
            target_gear_7200: 3,
            shifting_7204: 1,
            brake_flag_7208: 0,
            shift_start_7212: 9.0,
            start_time_7228: 9.0,
            rpm_7300: 1.0,
            shift_rpm_7312: 20.0,
            drive_force_7316: 0.0,
            slip_scale_7352: 0.0,
            brake_time_6108: 9.0,
            throttle_time_6104: 9.0,
            clutch_state_6948: 2,
            starter_time_6952: 0.0,
            slip_time_6956: 9.0,
            gear_req_10054: 0,
            starter_req_10108: 0,
            launch_flag_13516: 0,
            shift_out_15412: 0,
            no_fuel_15484: 0,
            fuel_val_15476: 100.0,
            saved_target_15332: 0,
            saved_shift_start_15376: 0.0,
            saved_start_time_15380: 0.0,
            skid_flag_15384: 0,
            skid_pts_15388: [Vec3::ZERO; 2],
            ramp1,
        };
        let mut host = MockDriveHost {
            rpm_calls: Vec::new(),
            force_calls: Vec::new(),
        };

        // Regression #2: gear_max_7192 < 0 clamps safely to 0 without panicking
        let mut inp_neg_max = base_inp;
        inp_neg_max.gear_max_7192 = -1;
        let mut st_neg = base_st;
        car_drive_step(&inp_neg_max, &mut st_neg, &mut host);
        assert_eq!(st_neg.gear_7196, 0);
        assert!(
            host.rpm_calls
                .iter()
                .any(|(t, _)| *t == DriveHistoryTag::Shift)
        );

        // Regression #1 + shifting mid-progress + manual stall + fuel exhaustion + starter AI vs player
        host.rpm_calls.clear();
        let mut st_mid = base_st;
        st_mid.shift_start_7212 = 9.95; // e = 0.05 <= 0.2 -> Shifting
        car_drive_step(&base_inp, &mut st_mid, &mut host);
        assert_eq!(st_mid.gear_7196, 1);
        assert_eq!(st_mid.shift_out_15412, 1);
        assert!(
            host.rpm_calls
                .iter()
                .any(|(t, _)| *t == DriveHistoryTag::Shifting)
        );

        // Manual stall: elapsed >= stall_delay, auto_gearbox == 0, rpm < 0.1 * torque_rpm -> clutch = 3
        let mut st_stall = base_st;
        st_stall.shifting_7204 = 0;
        st_stall.start_time_7228 = 8.0;
        st_stall.starter_time_6952 = 0.0;
        st_stall.slip_time_6956 = 9.9;
        let mut inp_stall = base_inp;
        inp_stall.fwd_speed_3528 = 0.01;
        car_drive_step(&inp_stall, &mut st_stall, &mut host);
        assert_eq!(st_stall.clutch_state_6948, 3);

        // Fuel exhaustion sets no_fuel_15484 = 1 and clutch = 3
        let mut st_dry = base_st;
        st_dry.shifting_7204 = 0;
        st_dry.slip_time_6956 = 9.9;
        st_dry.ramp1.set_position(0.0);
        car_drive_step(&base_inp, &mut st_dry, &mut host);
        assert_eq!(st_dry.no_fuel_15484, 1);
        assert_eq!(st_dry.clutch_state_6948, 3);

        // Starter engagement: AI (is_player == 0) engages clutch = 2 immediately if fuel > 0
        let mut inp_ai = base_inp;
        inp_ai.is_player_10048 = 0;
        let mut st_ai = base_st;
        st_ai.clutch_state_6948 = 0;
        st_ai.starter_req_10108 = 1;
        car_drive_step(&inp_ai, &mut st_ai, &mut host);
        assert_eq!(st_ai.clutch_state_6948, 2);

        // 2. wheel_surface: AI camera-distance roll & game_mode 0/1/2 grip scaling & k+10f denominator
        let mut ws = WheelSurfaceInput {
            mat_kind0: 1,
            mat_kind: 8,
            effective_kind: 8,
            mat_param_count: 0,
            mat_params_bits: [0; 4],
            weather_wet_69784c: 0,
            global_grip_696bdc: 1.0,
            tbl_rough_b: 0.1,
            tbl_rough_a: 0.1,
            tbl_grip: 0.5,
            frame_dt: 0.02,
            speed_6500: 7.3,
            slip_cos_6780: 1.0,
            slip_sin_6748: 0.0,
            slip_angle_6704: 0.0,
            wheel_slip_6596: 0,
            locked_6612: 0,
            airborne_6564: false,
            is_player_10048: false,
            game_mode_10092: 0,
            spring_len_8092: 0.5,
            shake_3644: 0.01,
            shake_vel_3676: 0.2,
            ramp2: ramp5,
            cab_pos_52: Vec3::ZERO,
            camera_pos: Vec3::new(0.0, 0.0, 5.0), // p = 15/(5+0.1) > 1 -> roll <= p skips gravel
            hit_point: Vec3::ZERO,
            hit_normal: Vec3::AXIS_Z,
            mass_9792: 5000.0,
            inv_frame_2304: Mat3x4::IDENTITY,
        };
        let out_ai_near = wheel_surface(&ws, &mut || 1000);
        assert!(!out_ai_near.gravel_hit);
        ws.mat_kind = 1;
        ws.game_mode_10092 = 2;
        let out_gm2 = wheel_surface(&ws, &mut || 1000);
        ws.game_mode_10092 = 1;
        let out_gm1 = wheel_surface(&ws, &mut || 1000);
        assert!(out_gm2.grip_9840 > out_gm1.grip_9840);

        // 3. cab_hit: g_lvl == 3 steps ramp0 by 0.8f and wear_ramps[2].level != 0 branch
        let mut wear = [WearRamp {
            level: 0,
            max_level: 4,
            kind: 0,
            frac: 0.0,
            rate: 0.2,
        }; WEAR_RAMP_COUNT];
        wear[0].frac = 0.5;
        wear[0].level = 2;
        wear[2].level = 1;
        let mut r0 = ControlRamp::new();
        r0.set_range(0, 0.0, 1.0, 1.0);
        cab_hit(
            &CabHitInput {
                enabled_10058: true,
                is_player_10048: true,
                type_wheel_count: 4,
                force: 2.5,
                point: Vec3::new(0.1, 2.0, 0.0),
                normal: Vec3::new(0.0, -1.0, 0.0),
                gravity_dir: Vec3::AXIS_Z,
                mat16: Mat3x4::IDENTITY,
                hubs_7356: [Vec3::new(-1.0, 2.0, 0.0); MAX_WHEELS],
            },
            &mut wear,
            &mut r0,
            &mut || 16384,
        );
        assert_eq!(wear[0].level, 3);
        assert!((r0.position() - 0.2).abs() < 1e-5);
    }

    #[test]
    fn auto_gearbox_holds_gear_while_driven_wheels_airborne() {
        let mut gear_ratio = [0.0_f32; drivetrain::GEAR_SLOT_COUNT];
        gear_ratio[0] = -4.0;
        gear_ratio[2] = 4.0;
        gear_ratio[3] = 2.5;
        gear_ratio[4] = 1.5;
        let spec = DrivetrainSpec {
            wheel_radius: 0.5,
            fuel_coeff_12: 1.0,
            fuel_coeff_16: 1.0,
            gear_count: 4,
            roll_speed_factor: 0.1,
            air_drag: 0.5,
            max_torque: 1000.0,
            engine_brake: 0.05,
            final_drive: 3.5,
            gear_ratio,
            torque_rpm: 1500.0,
        };
        let mut cab_ratios = [0.0_f32; CAB_GEAR_SLOTS];
        cab_ratios[0] = -4.0;
        cab_ratios[2] = 4.0;
        cab_ratios[3] = 2.5;
        cab_ratios[4] = 1.5;
        let mut ramp0 = ControlRamp::new();
        ramp0.set_range(0, 0.0, 1000.0, 1.0);
        let mut ramp1 = ControlRamp::new();
        ramp1.set_range(0, 0.0, 100.0, 100.0);
        let mut inp = CarDriveStepInput {
            spec,
            game_time: 10.0,
            frame_dt: 1.0 / 60.0,
            g_gb674410: 1.0,
            g_gb67440c: 1.0,
            g_gb696c4c: 0,
            axis_z: Vec3::AXIS_Z,
            mat16: Mat3x4::IDENTITY,
            wheel_count: 4,
            wheel_radius_7024: 0.5,
            fwd_speed_3528: 15.0,
            proj_speed_3524: 15.0,
            torque_rpm_7304: 1500.0,
            engine_brake_7308: 0.05,
            gear_max_7192: 4,
            auto_gearbox_7188: 1,
            shift_time_manual_7216: 0.1,
            shift_time_auto_7220: 0.1,
            shift_time_neutral_7224: 0.1,
            stall_delay_7232: 1.0,
            fuel_15316: 50.0,
            engine_on_10100: 1,
            fuel_drain_on_10080: 0,
            auto_throttle_cap_10068: 0,
            is_player_10048: 1,
            mode_byte_9984: 2,
            key_hold_9985: 0,
            auto_pedal_9988: 0,
            manual_throttle_9996: 0.0,
            pedal_brake_10000: 0.0,
            manual_gas_10004: 0,
            brake_key_10006: 0,
            rev_state_10008: 0,
            cab_gear_ratios_7236: cab_ratios,
            driving_7092: [0, 0, 1, 1, 0, 0, 0, 0],
            airborne_6564: [0, 0, 1, 1, 0, 0, 0, 0],
            locked_6612: [0; MAX_WHEELS],
            normal_load_3360: [0.0; MAX_WHEELS],
            surface_grip_9840: [0.8; MAX_WHEELS],
            body_contacts_6212_01: [Vec3::ZERO; 2],
            wheel_radii_7028_01: [0.5; 2],
            ramp0,
            ramp4: ControlRamp::new(),
            ramp5: ControlRamp::new(),
            ramp6: ControlRamp::new(),
        };
        let mk_st = || CarDriveStepState {
            brake_10716: 0.0,
            throttle_10712: 0.0,
            gear_7196: 4,
            target_gear_7200: -1,
            shifting_7204: 0,
            brake_flag_7208: 0,
            shift_start_7212: 0.0,
            start_time_7228: 0.0,
            rpm_7300: 800.0,
            shift_rpm_7312: 800.0,
            drive_force_7316: 0.0,
            slip_scale_7352: 1.0,
            brake_time_6108: 0.0,
            throttle_time_6104: 0.0,
            clutch_state_6948: 2,
            starter_time_6952: 0.0,
            slip_time_6956: 0.0,
            gear_req_10054: 0,
            starter_req_10108: 0,
            launch_flag_13516: 0,
            shift_out_15412: 0,
            no_fuel_15484: 0,
            fuel_val_15476: 1.0,
            saved_target_15332: -1,
            saved_shift_start_15376: 0.0,
            saved_start_time_15380: 0.0,
            skid_flag_15384: 0,
            skid_pts_15388: [Vec3::ZERO; 2],
            ramp1,
        };

        // Airborne driven wheels with throttle released: hold gear 4 instead of shifting to neutral.
        let mut st_air = mk_st();
        let mut host = MockDriveHost {
            rpm_calls: Vec::new(),
            force_calls: Vec::new(),
        };
        car_drive_step(&inp, &mut st_air, &mut host);
        assert_eq!(st_air.gear_7196, 4);
        assert_eq!(st_air.gear_req_10054, 0);

        // Grounded driven wheels at near-zero speed with throttle released: normal shift to neutral.
        inp.airborne_6564 = [0; MAX_WHEELS];
        inp.fwd_speed_3528 = 0.0;
        inp.proj_speed_3524 = 0.0;
        let mut st_ground = mk_st();
        car_drive_step(&inp, &mut st_ground, &mut host);
        assert_eq!(st_ground.gear_req_10054, 21);
    }
}
