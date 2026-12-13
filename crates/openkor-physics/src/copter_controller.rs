//! Pure-Rust police helicopter flight kinematics, circle-avoidance geometry,
//! road-node route stack, turret/bullet impact physics, and chase/warning/landing
//! state machines.
//!
//! Port of the police helicopter simulation domain in `src/truck/helicopter.cpp`
//! ( original routines), strictly `#![forbid(unsafe_code)]`,
//! depending only on `openkor-math` and reusing `chassis_step::{matrix_to_angles, matrix_from_pose}`.
//! Note: this is strictly the police/law-enforcement helicopter subsystem,
//! unrelated to the 911 emergency vehicle-recovery service.

use openkor_math::{Mat3x4, Vec3, safe_sqrt};

use crate::chassis_step::{matrix_from_pose, matrix_to_angles};
use crate::{ge_or_unordered, le_or_unordered, lt_or_unordered};

// ---------------------------------------------------------------------------
// Internal self-contained quadratic solver

#[inline]
fn solve_quadratic(a: f32, b: f32, c: f32) -> (i32, f32, f32) {
    let discr = b * b - 4.0 * a * c;
    if discr < 0.0 {
        return (0, 0.0, 0.0);
    }
    if discr == 0.0 {
        let root = -b / (2.0 * a);
        return (1, root, root);
    }
    let s = safe_sqrt(f64::from(discr)) as f32;
    let r1 = (-b + s) / (2.0 * a);
    let r2 = (-b - s) / (2.0 * a);
    (2, r1, r2)
}

#[inline]
fn v3_from_f64(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x as f32, y as f32, z as f32)
}

// ---------------------------------------------------------------------------
// Copter_CircleTouch (..) & Copter_PlaneCircle (..)

/// Output of [`copter_circle_touch`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterCircleTouchOutput {
    /// Root count (`0` on miss, `1` or `2` on hit).
    pub count: i32,
    pub at: Vec3,
    pub angle: f32,
    pub dir: Vec3,
    /// Present when the computed intersection drifts off the circle radius by `> 1%`,
    /// carrying `(lm, lk, r)` for C++ `World_Fatal` formatting.
    pub bad_radius_diag: Option<(f64, f32, f32)>,
}

/// Intersects the horizontal circle about `c` through `p` with the line through `a`
/// perpendicular to plane normal `n`, picking the crossing on the side of `u`
/// (`Copter_CircleTouch`..).
#[must_use]
pub fn copter_circle_touch(a: Vec3, n: Vec3, p: Vec3, u: Vec3, c: Vec3) -> CopterCircleTouchOutput {
    const CT_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);

    let w = v3_from_f64(
        f64::from(c.x) - f64::from(p.x),
        f64::from(c.y) - f64::from(p.y),
        f64::from(c.z) - f64::from(p.z),
    );
    let rl = w.length();
    let r = rl as f32;
    let inv = (1.0 / rl) as f32;
    let e0 = f64::from(a.x) - f64::from(c.x);
    let e1 = f64::from(a.y) - f64::from(c.y);
    let e2 = (f64::from(a.z) - f64::from(c.z)) as f32;
    let f = v3_from_f64(
        f64::from(p.x) - f64::from(c.x),
        f64::from(p.y) - f64::from(c.y),
        f64::from(p.z) - f64::from(c.z),
    );
    let g0 = f64::from(f.x) - e0;
    let g1 = f64::from(f.y) - e1;
    let g2 = f64::from(f.z) - f64::from(e2);
    if (f64::from(n.x) * g0 + (g2 * f64::from(n.z) + g1 * f64::from(n.y))).abs() > f64::from(r) {
        return CopterCircleTouchOutput::default();
    }

    let de = f64::from(n.x) * e0 + (e1 * f64::from(n.y) + f64::from(n.z) * f64::from(e2));
    let (cnt, x1, y1, x2, y2) = if f64::from(n.y).abs() < f64::from(n.x).abs() {
        let h = (de / f64::from(n.x) - f64::from(f.x)) as f32;
        let qa =
            ((f64::from(n.y) * f64::from(n.y)) / (f64::from(n.x) * f64::from(n.x)) + 1.0) as f32;
        let qb = ((f64::from(h) * f64::from(n.y) / f64::from(n.x) + f64::from(f.y)) * -2.0) as f32;
        let qc = ((f64::from(f.y) * f64::from(f.y) + f64::from(h) * f64::from(h))
            - f64::from(r) * f64::from(r)) as f32;
        let (cnt, ry1, ry2) = solve_quadratic(qa, qb, qc);
        if cnt == 0 {
            return CopterCircleTouchOutput::default();
        }
        let t = f64::from(f.x) + f64::from(h);
        let rx1 = (t - f64::from(ry1) * f64::from(n.y) / f64::from(n.x)) as f32;
        let rx2 = (t - f64::from(ry2) * f64::from(n.y) / f64::from(n.x)) as f32;
        (cnt, rx1, ry1, rx2, ry2)
    } else {
        let h = (de / f64::from(n.y) - f64::from(f.y)) as f32;
        let qa =
            ((f64::from(n.x) * f64::from(n.x)) / (f64::from(n.y) * f64::from(n.y)) + 1.0) as f32;
        let qb = ((f64::from(h) * f64::from(n.x) / f64::from(n.y) + f64::from(f.x)) * -2.0) as f32;
        let qc = ((f64::from(f.x) * f64::from(f.x) + f64::from(h) * f64::from(h))
            - f64::from(r) * f64::from(r)) as f32;
        let (cnt, rx1, rx2) = solve_quadratic(qa, qb, qc);
        if cnt == 0 {
            return CopterCircleTouchOutput::default();
        }
        let t = f64::from(f.y) + f64::from(h);
        let ry1 = (t - f64::from(rx1) * f64::from(n.x) / f64::from(n.y)) as f32;
        let ry2 = (t - f64::from(rx2) * f64::from(n.x) / f64::from(n.y)) as f32;
        (cnt, rx1, ry1, rx2, ry2)
    };

    let kx = (f64::from(x1) - f64::from(f.x)) as f32;
    let ky = (f64::from(y1) - f64::from(f.y)) as f32;
    let z1 = -f64::from(f.z);
    let cx = (z1 * f64::from(u.y) - f64::from(ky) * f64::from(u.z)) as f32;
    let cy = f64::from(kx) * f64::from(u.z) - z1 * f64::from(u.x);
    let cz = f64::from(ky) * f64::from(u.x) - f64::from(kx) * f64::from(u.y);
    let side_dot = f64::from(n.x) * f64::from(cx) + (cz * f64::from(n.z) + cy * f64::from(n.y));
    let at_rel = if lt_or_unordered(side_dot, 0.0) {
        Vec3::new(x1, y1, 0.0)
    } else {
        Vec3::new(x2, y2, 0.0)
    };

    let mf = Vec3::new(-f.x, -f.y, -f.z);
    let kk = v3_from_f64(
        f64::from(at_rel.x) - f64::from(f.x),
        f64::from(at_rel.y) - f64::from(f.y),
        f64::from(at_rel.z) - f64::from(f.z),
    );
    let mut m_vec = v3_from_f64(
        f64::from(mf.y) * f64::from(kk.z) - f64::from(mf.z) * f64::from(kk.y),
        f64::from(mf.z) * f64::from(kk.x) - f64::from(kk.z) * f64::from(mf.x),
        f64::from(kk.y) * f64::from(mf.x) - f64::from(mf.y) * f64::from(kk.x),
    );
    let lk = kk.length() as f32;
    let lm = mf.length();
    let bad_radius_diag = if (f64::from(lk) - f64::from(r)).abs() * f64::from(inv) > CT_0_01
        || (lm - f64::from(r)).abs() * f64::from(inv) > CT_0_01
    {
        Some((lm, lk, r))
    } else {
        None
    };

    m_vec = m_vec.scale((f64::from(inv) * f64::from(inv)) as f32);
    let dm = f64::from(u.x) * f64::from(m_vec.x)
        + (f64::from(m_vec.z) * f64::from(u.z) + f64::from(m_vec.y) * f64::from(u.y));
    let angle = (dm.asin().abs() * f64::from(r)) as f32;
    let kn = v3_from_f64(
        f64::from(kk.x) * f64::from(inv),
        f64::from(kk.y) * f64::from(inv),
        f64::from(kk.z) * f64::from(inv),
    );
    let dir = u.cross(kn);
    let at = v3_from_f64(
        f64::from(c.x) + f64::from(at_rel.x),
        f64::from(c.y) + f64::from(at_rel.y),
        f64::from(c.z) + f64::from(at_rel.z),
    );

    CopterCircleTouchOutput {
        count: cnt,
        at,
        angle,
        dir,
        bad_radius_diag,
    }
}

/// Output of [`copter_plane_circle`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterPlaneCircleOutput {
    pub count: i32,
    pub at: Vec3,
    pub angle: f32,
    pub dir: Vec3,
    /// `true` when `|v.x| > 1e-4 || |v.y| > 1e-4` (C++ emits `World_Fatal(&s_q32_67b49c)`).
    pub bad_axis_diag: bool,
    pub bad_radius_diag: Option<(f64, f32, f32)>,
}

/// Intersects the turning circle defined by `(c, axis, d, v, r)` with plane `(a, n)`
/// (`Copter_PlaneCircle`..).
#[must_use]
pub fn copter_plane_circle(
    a: Vec3,
    n: Vec3,
    c: Vec3,
    axis: Vec3,
    d: f32,
    v: Vec3,
    r: f32,
) -> CopterPlaneCircleOutput {
    const TINY: f64 = f64::from_bits(0x3f1a_36e2_eb1c_432d);

    let bad_axis_diag = f64::from(v.x).abs() > TINY || f64::from(v.y).abs() > TINY;
    if lt_or_unordered(f64::from(r).abs(), TINY) {
        return CopterPlaneCircleOutput {
            bad_axis_diag,
            ..Default::default()
        };
    }

    let t = (f64::from(d) / f64::from(r)).abs();
    let k = if f64::from(r) > 0.0 { 1.0 } else { -1.0 };
    let u = v3_from_f64(k * f64::from(v.x), k * f64::from(v.y), k * f64::from(v.z));
    let cx = f64::from(u.y) * f64::from(axis.z) - f64::from(u.z) * f64::from(axis.y);
    let cy = (f64::from(u.z) * f64::from(axis.x) - f64::from(u.x) * f64::from(axis.z)) as f32;
    let cz = (f64::from(u.x) * f64::from(axis.y) - f64::from(u.y) * f64::from(axis.x)) as f32;
    let ty = (f64::from(cy) * t) as f32;
    let tz = (f64::from(cz) * t) as f32;
    let p = v3_from_f64(
        cx * t + f64::from(c.x),
        f64::from(ty) + f64::from(c.y),
        f64::from(tz) + f64::from(c.z),
    );

    let touch = copter_circle_touch(a, n, p, u, c);
    CopterPlaneCircleOutput {
        count: touch.count,
        at: touch.at,
        angle: touch.angle,
        dir: touch.dir,
        bad_axis_diag,
        bad_radius_diag: touch.bad_radius_diag,
    }
}

// ---------------------------------------------------------------------------
// Copter_Tilt & Copter_SideDrift (..)

/// Computes helicopter bank acceleration and speed-clamped pitch/tilt
/// (`Copter_Tilt`). Returns `(new_tilt, bank)`.
#[must_use]
pub fn copter_tilt(
    vel: Vec3,
    f128: f32,
    damp_tilt_3228: f32,
    input: f32,
    turn: f32,
    dir: Vec3,
) -> (f64, f32) {
    const K: f32 = f32::from_bits(0x3ec9_0fdb); // 0.39269909262657166f = pi / 8
    const HALF_K: f32 = f32::from_bits(0x3e49_0fdb); // 0.19634954631328583f = pi / 16

    let mut a = f64::from(turn);
    if a > f64::from(K) {
        a = f64::from(K);
    }
    let lo = -K;
    if lt_or_unordered(a, f64::from(lo)) {
        a = f64::from(lo);
    }
    let bank = (a.sin() * 30.0) as f32;
    let base = f64::from(input) * f64::from(f128) + f64::from(turn);
    let vd = ((f64::from(vel.z) * f64::from(dir.z) + f64::from(vel.y) * f64::from(dir.y))
        + f64::from(vel.x) * f64::from(dir.x)) as f32;
    let back = lt_or_unordered(vd, 0.0);
    let fwd = f128 > 0.0;
    let f = if back == fwd {
        1.0_f64
    } else {
        let av = if vd < 0.0 {
            -f64::from(vd)
        } else {
            f64::from(vd)
        };
        if lt_or_unordered(av, 5.0) {
            1.0_f64
        } else if lt_or_unordered(av, 30.0) {
            1.0 - (av - 5.0) * 0.04
        } else {
            0.0_f64
        }
    };
    let lim = ((f64::from(K) - f64::from(HALF_K)) * f + f64::from(HALF_K)) as f32;
    let rr = (f * f64::from(f128) * f64::from(input) * 3.0 + base) * f64::from(damp_tilt_3228);
    let r = rr as f32;
    let out_tilt = if rr > f64::from(lim) {
        f64::from(lim)
    } else if lt_or_unordered(r, -lim) {
        f64::from(-lim)
    } else {
        f64::from(r)
    };
    (out_tilt, bank)
}

/// Inputs for [`copter_side_drift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterSideDriftInput {
    pub frame_time: f64,
    pub tilt_step_6f2c3c: f32,
    pub inv_col1: Vec3, // (f52, f64, f76)
    pub vel: Vec3,
    pub pos: Vec3,
    pub pitch_3232: f32,
    pub damp_fwd_3216: f32,
    pub damp_tilt_3228: f32,
    pub dir: Vec3,
}

/// Diagnostic snapshot when [`copter_side_drift`] fails to stop within 1000 steps.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterSideDriftDiag {
    pub did_not_stop: bool,
    pub init_pitch_3232: f32,
    pub final_tilt: f32,
    pub temp_f128: f32,
    pub sg: f32,
    pub damp_fwd_3216: f32,
    pub damp_tilt_3228: f32,
    pub vel: Vec3,
    pub dir: Vec3,
    pub pos: Vec3,
    pub dd: f64,
    pub v: f32,
    pub acc: f32,
    pub dist: f32,
    pub dt: f32,
    pub t: f32,
}

/// Output of [`copter_side_drift`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterSideDriftOutput {
    pub dist: f32,
    pub diag: CopterSideDriftDiag,
}

/// Estimates horizontal stopping distance under maximum opposite bank
/// (`Copter_SideDrift`..).
#[must_use]
pub fn copter_side_drift(inp: &CopterSideDriftInput) -> CopterSideDriftOutput {
    const STOP_VEL: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1

    let d = f64::from(inp.inv_col1.z) * f64::from(inp.vel.z)
        + f64::from(inp.vel.y) * f64::from(inp.inv_col1.y)
        + f64::from(inp.inv_col1.x) * f64::from(inp.vel.x);
    let sg = (if lt_or_unordered(d, 0.0) { -1.0 } else { 1.0 }) as f32;
    let mut v = d.abs() as f32;
    let mut tilt = inp.pitch_3232;
    let mut t = 0.0_f32;
    let mut dist = 1.0_f32;
    let mut acc = 123_456.0_f32;
    let dt = (inp.frame_time * 3.0) as f32;
    let temp_f128 = -(inp.tilt_step_6f2c3c * sg);

    let mut i = 0i32;
    while f64::from(v) > STOP_VEL {
        let (next_tilt, bank) =
            copter_tilt(inp.vel, temp_f128, inp.damp_tilt_3228, dt, tilt, inp.dir);
        tilt = next_tilt as f32;
        acc = bank;
        dist = (f64::from(dt) * f64::from(dt) * f64::from(acc) * 0.5
            + (f64::from(dt) * f64::from(v) + f64::from(dist))) as f32;
        v = ((f64::from(dt) * f64::from(acc) * f64::from(sg) + f64::from(v))
            * f64::from(inp.damp_fwd_3216)) as f32;
        t = (f64::from(dt) + f64::from(t)) as f32;
        i += 1;
        if i >= 1000 {
            break;
        }
    }

    let did_not_stop = f64::from(v) > STOP_VEL;
    let diag = if did_not_stop {
        CopterSideDriftDiag {
            did_not_stop: true,
            init_pitch_3232: inp.pitch_3232,
            final_tilt: tilt,
            temp_f128,
            sg,
            damp_fwd_3216: inp.damp_fwd_3216,
            damp_tilt_3228: inp.damp_tilt_3228,
            vel: inp.vel,
            dir: inp.dir,
            pos: inp.pos,
            dd: d,
            v,
            acc,
            dist,
            dt,
            t,
        }
    } else {
        CopterSideDriftDiag::default()
    };

    CopterSideDriftOutput { dist, diag }
}

// ---------------------------------------------------------------------------
// CopterAxesState (84 bytes: TruckCopter::gap3372..=f3452) & Copter_UpdateAxes

/// Exact 84-byte POD covering `TruckCopter` bytes `+3372..+3455` (`s[0..21]` in
/// `Copter_UpdateAxes`). Does NOT extend into `+3456..+3503` where
/// 64-bit `TruckCopter::carBody3480` lives.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterAxesState {
    pub prev_dir: [i32; 3],      // s[0..3]  (+3372..+3383)
    pub enable_yaw_3384: i32,    // s[3]     (+3384)
    pub enable_pitch_3388: i32,  // s[4]   (+3388)
    pub enable_alt_3392: i32,    // s[5]     (+3392)
    pub key_pitch_pos: i32,      // s[6]     (+3396)
    pub key_pitch_neg: i32,      // s[7]     (+3400)
    pub key_yaw_pos: i32,        // s[8]     (+3404)
    pub key_yaw_neg: i32,        // s[9]     (+3408)
    pub key_alt_pos: i32,        // s[10]    (+3412)
    pub key_alt_neg: i32,        // s[11]    (+3416)
    pub stamp: [f32; 3],         // f[12..15](+3420..+3431)
    pub cmd_yaw_dir_3432: i32,   // s[15]   (+3432)
    pub cmd_pitch_dir_3436: i32, // s[16] (+3436)
    pub cmd_alt_dir_3440: i32,   // s[17]   (+3440)
    pub cmd_yaw_3444: f32,       // f[18]    (+3444)
    pub cmd_pitch_3448: f32,     // f[19]    (+3448)
    pub cmd_alt_3452: f32,       // f[20]    (+3452)
}

impl CopterAxesState {
    /// Clears steering commands (`Cs_ClearSteer`).
    #[inline]
    pub fn clear_steer(&mut self) {
        self.cmd_pitch_dir_3436 = 0;
        self.cmd_alt_dir_3440 = 0;
        self.cmd_yaw_dir_3432 = 0;
        self.cmd_alt_3452 = 0.0;
        self.cmd_pitch_3448 = 0.0;
        self.cmd_yaw_3444 = 0.0;
    }
}

/// Ramps the helicopter's three control axes over 0.6 s (`Copter_UpdateAxes`).
pub fn copter_update_axes(st: &mut CopterAxesState, frame_time: f64, game_time: f64) {
    const RAMP_RATE: f32 = 1.666_666_6; // 1.6666666269302368f
    let dt = frame_time as f32;
    let now = game_time;

    if st.enable_alt_3392 != 0 {
        if st.key_alt_pos == st.key_alt_neg {
            st.key_alt_pos = 0;
            st.key_alt_neg = 0;
        }
        let on = if st.key_alt_neg != 0 {
            1
        } else if st.key_alt_pos != 0 {
            -1
        } else {
            0
        };
        st.cmd_alt_dir_3440 = on;
        if on != st.prev_dir[2] {
            st.stamp[2] = now as f32;
        }
        let mut v = ((now - f64::from(st.stamp[2])) + f64::from(dt) * 3.0) * f64::from(RAMP_RATE);
        st.prev_dir[2] = on;
        if v > 1.0 {
            v = 1.0;
        }
        st.cmd_alt_3452 = (v * f64::from(on)) as f32;
    }

    if st.enable_pitch_3388 != 0 {
        if st.key_pitch_pos == st.key_pitch_neg {
            st.key_pitch_pos = 0;
            st.key_pitch_neg = 0;
        }
        let on = if st.key_pitch_pos != 0 {
            1
        } else if st.key_pitch_neg != 0 {
            -1
        } else {
            0
        };
        st.cmd_pitch_dir_3436 = on;
        if on != st.prev_dir[1] {
            st.stamp[1] = now as f32;
        }
        let mut v = ((now - f64::from(st.stamp[1])) + f64::from(dt) * 3.0) * f64::from(RAMP_RATE);
        st.prev_dir[1] = on;
        if v > 1.0 {
            v = 1.0;
        }
        st.cmd_pitch_3448 = (v * f64::from(on)) as f32;
    }

    if st.enable_yaw_3384 != 0 {
        if st.key_yaw_pos == st.key_yaw_neg {
            st.key_yaw_pos = 0;
            st.key_yaw_neg = 0;
        }
        let on = if st.key_yaw_pos != 0 {
            1
        } else if st.key_yaw_neg != 0 {
            -1
        } else {
            0
        };
        st.cmd_yaw_dir_3432 = on;
        if on != st.prev_dir[0] {
            st.stamp[0] = now as f32;
        }
        st.cmd_yaw_3444 = on as f32;
        st.prev_dir[0] = on;
    }
}

// ---------------------------------------------------------------------------
// Copter_FlightStep

/// Inputs for [`copter_flight_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterFlightStepInput {
    pub frame_time: f64,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
    pub tilt_step_6f2c3c: f32,
    pub pitch_bias_67b288: f32,
    pub turn_accel_67b290: f32,
    pub max_turn_rate_67b294: f32,
    pub lift_scale_67b298: f32,
    pub max_pitch_67b2a0: f32,
    pub max_roll_67b2a4: f32,
    pub damp_side_3212: f32,
    pub damp_fwd_3216: f32,
    pub damp_vert_3220: f32,
    pub damp_spin_3224: f32,
    pub damp_tilt_3228: f32,
    pub cmd_yaw_dir_3432: i32,
    pub cmd_yaw_3444: f32,
    pub cmd_pitch_3448: f32,
    pub cmd_alt_3452: f32,
}

/// Read-modify-write state for [`copter_flight_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterFlightStepState {
    pub m0: Mat3x4,
    pub m48: Mat3x4,
    pub vel: Vec3,
    pub spin: Vec3,
    pub f128: f32,
    pub pitch_3232: f32,
    pub braking_3488: i32,
    pub flag_3540: i32,
}

/// Output positions from [`copter_flight_step`] for `Query_HitObject`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterFlightStepOutput {
    pub old_pos: Vec3,
    pub new_pos: Vec3,
}

/// Integrates police helicopter lift, thrust, damping, roll/pitch, and world pose
/// (`Copter_FlightStep`).
pub fn copter_flight_step(
    inp: &CopterFlightStepInput,
    st: &mut CopterFlightStepState,
) -> CopterFlightStepOutput {
    const HF_0_2: f64 = f64::from_bits(0x3fc9_9999_9999_999a);
    const HF_0_05: f64 = f64::from_bits(0x3fa9_9999_9999_999a);
    const HF_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
    const HF_30: f64 = f64::from_bits(0x403e_0000_0000_0000);
    const HF_INV_30: f64 = f64::from_bits(0x3fa1_1105_e1c1_5098);
    const HF_ROLL_RATE: f64 = f64::from_bits(0x3fae_b851_eb85_1eb8); // 0.06

    let dt = inp.frame_time as f32;
    let m = &st.m0.m;
    let y = inp.axis_y;
    let z = inp.axis_z;

    let mut fwd = Vec3::new(
        (f64::from(y.x) * f64::from(m[0])
            + f64::from(y.z) * f64::from(m[6])
            + f64::from(y.y) * f64::from(m[3])) as f32,
        (f64::from(y.x) * f64::from(m[1])
            + f64::from(y.z) * f64::from(m[7])
            + f64::from(y.y) * f64::from(m[4])) as f32,
        0.0,
    );
    let up = Vec3::new(
        (f64::from(z.x) * f64::from(m[0])
            + f64::from(z.z) * f64::from(m[6])
            + f64::from(z.y) * f64::from(m[3])) as f32,
        (f64::from(z.x) * f64::from(m[1])
            + f64::from(z.z) * f64::from(m[7])
            + f64::from(z.y) * f64::from(m[4])) as f32,
        (f64::from(z.z) * f64::from(m[8])
            + f64::from(z.y) * f64::from(m[5])
            + f64::from(z.x) * f64::from(m[2])) as f32,
    );
    fwd.normalize_in_place();
    let side = v3_from_f64(
        f64::from(fwd.y) * f64::from(z.z) - f64::from(z.y) * f64::from(fwd.z),
        f64::from(z.x) * f64::from(fwd.z) - f64::from(fwd.x) * f64::from(z.z),
        f64::from(fwd.x) * f64::from(z.y) - f64::from(fwd.y) * f64::from(z.x),
    );

    st.f128 = (f64::from(inp.tilt_step_6f2c3c) * f64::from(inp.cmd_pitch_3448)) as f32;
    let ang6 = matrix_to_angles(&st.m0);
    let old_pos = Vec3::new(ang6[0] as f32, ang6[1] as f32, ang6[2] as f32);
    let head = ang6[3];
    let mut pitch = f64::from(inp.pitch_bias_67b288) + ang6[4];
    let mut roll = ang6[5];

    let k = (f64::from(inp.lift_scale_67b298) * f64::from(inp.cmd_alt_3452)) as f32;
    let (next_pitch, mut bank) =
        copter_tilt(st.vel, st.f128, inp.damp_tilt_3228, dt, pitch as f32, fwd);
    pitch = next_pitch;

    let turn = f64::from(inp.turn_accel_67b290) * f64::from(inp.cmd_yaw_3444) * f64::from(dt)
        + f64::from(st.spin.z);
    let tf = turn as f32;
    st.spin.z = tf;
    if turn > f64::from(inp.max_turn_rate_67b294) {
        st.spin.z = inp.max_turn_rate_67b294;
    } else if f64::from(tf) < -f64::from(inp.max_turn_rate_67b294) {
        st.spin.z = (-f64::from(inp.max_turn_rate_67b294)) as f32;
    }

    if st.braking_3488 != 0 {
        if f64::from(inp.max_pitch_67b2a0) * HF_0_2 > pitch.abs() {
            st.braking_3488 = 0;
        } else {
            let d = f64::from(st.vel.z) * f64::from(fwd.z)
                + f64::from(st.vel.y) * f64::from(fwd.y)
                + f64::from(st.vel.x) * f64::from(fwd.x);
            let a_sign = st.f128 > 0.0;
            let b_sign = d > 0.0;
            if a_sign != b_sign {
                if d.abs() > 2.0 {
                    bank = 0.0;
                } else {
                    bank = (f64::from(bank) * HF_0_05) as f32;
                }
            }
        }
    }

    let fx = f64::from(fwd.x) * f64::from(bank);
    let fy = (f64::from(fwd.y) * f64::from(bank)) as f32;
    let fz = (f64::from(bank) * f64::from(fwd.z)) as f32;
    let ux = f64::from(up.x) * f64::from(k);
    let uy = (f64::from(up.y) * f64::from(k)) as f32;
    let uz = (f64::from(up.z) * f64::from(k)) as f32;
    let mut fv = v3_from_f64(
        ux + fx,
        f64::from(fy) + f64::from(uy),
        f64::from(fz) + f64::from(uz),
    );
    let l1 = fv.length();
    if l1 > 10.0 {
        let nx = f64::from(fv.x) / l1;
        let ny = (f64::from(fv.y) / l1) as f32;
        let nz = (f64::from(fv.z) / l1) as f32;
        fv = v3_from_f64(nx * 10.0, f64::from(ny) * 10.0, f64::from(nz) * 10.0);
    }

    let mut vel = v3_from_f64(
        f64::from(fv.x) * f64::from(dt) + f64::from(st.vel.x),
        f64::from(fv.y) * f64::from(dt) + f64::from(st.vel.y),
        f64::from(fv.z) * f64::from(dt) + f64::from(st.vel.z),
    );
    let l2 = vel.length();
    if l2 > 100.0 {
        let u = v3_from_f64(
            f64::from(vel.x) / l2,
            f64::from(vel.y) / l2,
            f64::from(vel.z) / l2,
        );
        vel = v3_from_f64(
            f64::from(u.x) * 100.0,
            f64::from(u.y) * 100.0,
            f64::from(u.z) * 100.0,
        );
    }

    let u = v3_from_f64(
        f64::from(fv.x) * f64::from(dt),
        f64::from(fv.y) * f64::from(dt),
        f64::from(fv.z) * f64::from(dt),
    );
    let w = v3_from_f64(
        f64::from(u.x) * f64::from(dt),
        f64::from(u.y) * f64::from(dt),
        f64::from(u.z) * f64::from(dt),
    );
    let h = v3_from_f64(
        f64::from(w.x) * 0.5,
        f64::from(w.y) * 0.5,
        f64::from(w.z) * 0.5,
    );
    let p = v3_from_f64(
        f64::from(dt) * f64::from(st.vel.x),
        f64::from(dt) * f64::from(st.vel.y),
        f64::from(dt) * f64::from(st.vel.z),
    );
    let q = v3_from_f64(
        f64::from(p.x) + f64::from(h.x),
        f64::from(p.y) + f64::from(h.y),
        f64::from(p.z) + f64::from(h.z),
    );
    let new_pos = v3_from_f64(
        f64::from(q.x) + f64::from(old_pos.x),
        f64::from(q.y) + f64::from(old_pos.y),
        f64::from(q.z) + f64::from(old_pos.z),
    );

    let c1 = v3_from_f64(
        f64::from(vel.z) * f64::from(z.y) - f64::from(vel.y) * f64::from(z.z),
        f64::from(vel.x) * f64::from(z.z) - f64::from(vel.z) * f64::from(z.x),
        f64::from(vel.y) * f64::from(z.x) - f64::from(vel.x) * f64::from(z.y),
    );
    let c2 = v3_from_f64(
        f64::from(c1.y) * f64::from(z.z) - f64::from(c1.z) * f64::from(z.y),
        f64::from(c1.z) * f64::from(z.x) - f64::from(c1.x) * f64::from(z.z),
        f64::from(c1.x) * f64::from(z.y) - f64::from(c1.y) * f64::from(z.x),
    );
    let n = c2.normalized();
    let cr = v3_from_f64(
        f64::from(n.y) * f64::from(fwd.z) - f64::from(n.z) * f64::from(fwd.y),
        f64::from(n.z) * f64::from(fwd.x) - f64::from(n.x) * f64::from(fwd.z),
        f64::from(n.x) * f64::from(fwd.y) - f64::from(n.y) * f64::from(fwd.x),
    );
    let dd = f64::from(vel.x) * f64::from(fwd.x)
        + f64::from(vel.y) * f64::from(fwd.y)
        + f64::from(vel.z) * f64::from(fwd.z);
    let along = v3_from_f64(
        dd * f64::from(fwd.x),
        f64::from(fwd.y) * dd,
        dd * f64::from(fwd.z),
    );
    let asn = f64::from(cr.z).asin();
    let ang = (if f64::from(n.x) * f64::from(fwd.x)
        + f64::from(n.z) * f64::from(fwd.z)
        + f64::from(n.y) * f64::from(fwd.y)
        > 0.0
    {
        asn
    } else {
        -asn
    }) as f32;
    let l3 = along.length() as f32;
    let r = if f64::from(l3) > 10.0 {
        1.0
    } else {
        f64::from(l3) * HF_0_1
    };
    let rz = Mat3x4::rotation_z((r * f64::from(ang)) as f32);
    vel = vel.transform_dir(&rz);

    let fwd_dot = (f64::from(vel.x) * f64::from(fwd.x)
        + f64::from(vel.y) * f64::from(fwd.y)
        + f64::from(vel.z) * f64::from(fwd.z)) as f32;
    let mut fw2 = fwd.scale(fwd_dot);
    let e = (if f64::from(l3) > HF_30 {
        1.0
    } else {
        f64::from(l3) * HF_INV_30
    }) as f32;
    let mut sd = side.scale(vel.dot(side) as f32);
    let mut zv = Vec3::new(0.0, 0.0, vel.z);
    sd = sd.scale(inp.damp_side_3212);
    fw2 = fw2.scale(inp.damp_fwd_3216);
    // Retail (vertical damping on vel.z)
    // stores damped vertical velocity back into `zv.z` (after two `push`es shift ESP by -8).
    zv.z = (f64::from(zv.z) * f64::from(inp.damp_vert_3220)) as f32;
    st.vel = (sd + fw2) + zv;

    let s112 = (f64::from(inp.damp_spin_3224) * f64::from(st.spin.x)) as f32;
    let s116 = (f64::from(inp.damp_spin_3224) * f64::from(st.spin.y)) as f32;
    st.spin.x = s112;
    st.spin.y = s116;
    if inp.cmd_yaw_dir_3432 == 0 {
        st.spin.z = (f64::from(inp.damp_spin_3224) * f64::from(st.spin.z)) as f32;
    }

    let lo = (-f64::from(inp.max_roll_67b2a4)) as f32;
    if f64::from(lo) > roll {
        roll = f64::from(lo);
    }
    if lt_or_unordered(f64::from(inp.max_roll_67b2a4), roll) {
        roll = f64::from(inp.max_roll_67b2a4);
    }
    let yy = roll - f64::from(e) * f64::from(inp.cmd_yaw_3444) * HF_ROLL_RATE;
    if (yy < f64::from(inp.max_roll_67b2a4) && yy > f64::from(lo))
        || (yy > f64::from(inp.max_roll_67b2a4) && yy < roll)
        || (yy < f64::from(lo) && yy > roll)
    {
        roll = yy;
    }
    let s3224 = f64::from(inp.damp_spin_3224);
    roll *= s3224 * s3224;

    st.pitch_3232 = pitch as f32;
    pitch -= f64::from(inp.pitch_bias_67b288);

    let spin_xy = Vec3::new(s112, s116, 0.0);
    let roll_ang = spin_xy.scale(dt).length() as f32;
    let look = Mat3x4::look_at(Vec3::ZERO, spin_xy, roll_ang);
    let pose = matrix_from_pose(0.0, 0.0, 0.0, head, pitch, roll);
    let rz2 = Mat3x4::rotation_z((f64::from(dt) * f64::from(st.spin.z)) as f32);
    let mut m196 = look.mul_mat(&pose).mul_mat(&rz2);
    m196.m[9] = new_pos.x;
    m196.m[10] = new_pos.y;
    m196.m[11] = new_pos.z;
    st.m0 = m196;
    st.m48 = m196.inverse();
    st.flag_3540 = 0;

    CopterFlightStepOutput { old_pos, new_pos }
}

// ---------------------------------------------------------------------------
// Copter_SetState, Copter_UpdateLights, Copter_UpdateWarning

/// Core police helicopter state machine fields mutated by [`copter_set_state`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterStateTransition {
    pub state_3236: i32,
    pub pending_state_3240: i32,
    pub sub_state_3244: i32,
    pub stamp_3280: f32,
    pub has_aim_3464: i32,
}

/// Transitions police helicopter state (`Copter_SetState`).
pub fn copter_set_state(st: &mut CopterStateTransition, new_state: i32, game_time: f64) {
    let old = st.state_3236;
    if (3..=6).contains(&old) || old == 10 || old == 11 {
        st.has_aim_3464 = 0;
    }
    let was_land = old == 10 || old == 6;
    let is_land = new_state == 10 || new_state == 6;
    if !was_land || is_land {
        st.pending_state_3240 = 0;
    }
    st.state_3236 = new_state;
    if is_land {
        st.stamp_3280 = game_time as f32;
        st.sub_state_3244 = 0;
    }
}

/// Output of [`copter_update_lights`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterUpdateLightsOutput {
    /// Selected index for `StaticLightKey` (`pv3168`) and `SearchLightKey` (`pv3160`).
    pub night_switch: i32,
    /// Selected index for `BlinkLightKey` (`pv3164`) — evaluated using PRE-update `blink_on_3156`.
    pub blink_switch: i32,
    pub next_blink_time_3152: f32,
    pub next_blink_on_3156: i32,
}

/// Computes helicopter night-light and blink switches (`Copter_UpdateLights`).
#[must_use]
pub fn copter_update_lights(
    hour: i32,
    game_time: f64,
    blink_time_3152: f32,
    blink_on_3156: i32,
) -> CopterUpdateLightsOutput {
    const BLINK_OFF: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
    const BLINK_PERIOD: f64 = 1.5;

    let night = i32::from(!(6..=21).contains(&hour));
    let blink_switch = i32::from(blink_on_3156 != 0);
    let mut next_time = blink_time_3152;
    let mut next_on = blink_on_3156;
    let d = game_time - f64::from(blink_time_3152);
    if d > BLINK_OFF {
        next_on = 0;
    }
    if d > BLINK_PERIOD {
        if next_on == 0 {
            next_time = game_time as f32;
        }
        next_on = 1;
    }
    CopterUpdateLightsOutput {
        night_switch: night,
        blink_switch,
        next_blink_time_3152: next_time,
        next_blink_on_3156: next_on,
    }
}

/// Output of [`copter_update_warning`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CopterUpdateWarningOutput {
    pub next_flash_state_3296: i32,
    /// Switch index for `GunLeftKey` (`pv3300`).
    pub gun_left_sel: i32,
    /// Switch index for `GunRightKey` (`pv3304`).
    pub gun_right_sel: i32,
}

/// Computes helicopter turret muzzle-flash switch state (`Copter_UpdateWarning`,
/// called AFTER C++ runs `if (c->i3284) Turret_Fire(s)`).
#[must_use]
pub fn copter_update_warning(
    game_time: f64,
    reload_left_3288: f32,
    reload_right_3292: f32,
    flash_state_3296: i32,
) -> CopterUpdateWarningOutput {
    let use_right = lt_or_unordered(reload_left_3288, reload_right_3292);
    let d = if use_right {
        (game_time - f64::from(reload_right_3292)) as f32
    } else {
        (game_time - f64::from(reload_left_3288)) as f32
    };
    let st = if d >= 1.0 {
        0
    } else if lt_or_unordered(f64::from(d), 0.1) || flash_state_3296 == 0 {
        1
    } else if lt_or_unordered(f64::from(d), 0.2) || flash_state_3296 == 1 {
        2
    } else if lt_or_unordered(f64::from(d), 0.3) || flash_state_3296 == 2 {
        3
    } else {
        0
    };
    let (gun_left_sel, gun_right_sel) = if use_right { (0, st) } else { (st, 0) };
    CopterUpdateWarningOutput {
        next_flash_state_3296: st,
        gun_left_sel,
        gun_right_sel,
    }
}

// ---------------------------------------------------------------------------
// Turret_Fire & Two-Phase Bullet_Fly Car-Hit Physics

/// Inputs for [`turret_fire`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurretFireInput {
    pub now: f64,
    pub m0: Mat3x4,
    pub m48: Mat3x4,
    pub has_target: bool,
    pub target_pos: Vec3,
    pub reload_left_3288: f32,
    pub reload_right_3292: f32,
}

/// Output of [`turret_fire`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TurretFireOutput {
    pub should_fire: bool,
    pub muzzle: Vec3,
    pub aim_end: Vec3,
    pub next_firing_3284: i32,
    pub next_reload_left_3288: f32,
    pub next_reload_right_3292: f32,
}

/// Computes police helicopter turret reload gating and scattered shot ray (`Turret_Fire`).
/// `rand_i32` is invoked ONLY on the firing path (15-bit `0..=32767` contract).
pub fn turret_fire<F: FnMut() -> i32>(inp: &TurretFireInput, mut rand_i32: F) -> TurretFireOutput {
    const RELOAD_INTERVAL: f64 = f64::from_bits(0x3fc1_eb85_1eb8_51ec); // 0.14
    const RAND_SCALE: f64 = f64::from_bits(0x3ef0_0020_0040_0080);
    const SCATTER_0_2: f64 = f64::from_bits(0x3fc9_9999_9999_999a);

    if lt_or_unordered(inp.now - f64::from(inp.reload_left_3288), RELOAD_INTERVAL)
        || lt_or_unordered(inp.now - f64::from(inp.reload_right_3292), RELOAD_INTERVAL)
    {
        return TurretFireOutput {
            should_fire: false,
            muzzle: Vec3::ZERO,
            aim_end: Vec3::ZERO,
            next_firing_3284: 1,
            next_reload_left_3288: inp.reload_left_3288,
            next_reload_right_3292: inp.reload_right_3292,
        };
    }
    if !inp.has_target {
        let now_f = inp.now as f32;
        return TurretFireOutput {
            should_fire: false,
            muzzle: Vec3::ZERO,
            aim_end: Vec3::ZERO,
            next_firing_3284: 0,
            next_reload_left_3288: now_f,
            next_reload_right_3292: now_f,
        };
    }

    let inv = &inp.m48.m;
    let p = inp.target_pos;
    let lx = f64::from(inv[1]) * f64::from(p.x)
        + f64::from(inv[7]) * f64::from(p.z)
        + f64::from(inv[4]) * f64::from(p.y)
        + f64::from(inv[10]);
    let lz = (f64::from(inv[2]) * f64::from(p.x)
        + f64::from(inv[8]) * f64::from(p.z)
        + f64::from(inv[5]) * f64::from(p.y)
        + f64::from(inv[11])) as f32;
    let lx0 = (f64::from(inv[6]) * f64::from(p.z)
        + f64::from(inv[3]) * f64::from(p.y)
        + f64::from(p.x) * f64::from(inv[0])
        + f64::from(inv[9])) as f32;
    let ly = lx as f32;
    let scattered_x =
        ((f64::from(rand_i32()) * RAND_SCALE + 1.0) * f64::from(lx0) * SCATTER_0_2) as f32;
    let local = Vec3::new(scattered_x, ly, lz);
    let n = local.normalized();
    let ay = f64::from(local.y).abs();
    let ax = (f64::from(n.x) * ay) as f32;
    let am = (f64::from(n.y) * ay) as f32;
    let az = f64::from(n.z) * ay;
    let m = &inp.m0.m;
    let muzzle = Vec3::new(m[9], m[10], m[11]);
    let bx = ax + ax;
    let by = am + am;
    let bz = az + az;
    let aim_end = Vec3::new(
        (bz * f64::from(m[6])
            + f64::from(by) * f64::from(m[3])
            + f64::from(bx) * f64::from(m[0])
            + f64::from(m[9])) as f32,
        (bz * f64::from(m[7])
            + f64::from(by) * f64::from(m[4])
            + f64::from(bx) * f64::from(m[1])
            + f64::from(m[10])) as f32,
        (bz * f64::from(m[8])
            + f64::from(by) * f64::from(m[5])
            + f64::from(bx) * f64::from(m[2])
            + f64::from(m[11])) as f32,
    );

    let (next_left, next_right) = if inp.reload_left_3288 > inp.reload_right_3292 {
        (inp.reload_left_3288, inp.now as f32)
    } else {
        (inp.now as f32, inp.reload_right_3292)
    };

    TurretFireOutput {
        should_fire: true,
        muzzle,
        aim_end,
        next_firing_3284: 0,
        next_reload_left_3288: next_left,
        next_reload_right_3292: next_right,
    }
}

/// Phase-1 inputs for `Bullet_Fly`'s car-hit physics (before `vcall 36` / `vcall 38`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BulletHitImpulseInput {
    pub from: Vec3,
    pub to: Vec3,
    pub hit_pt: Vec3,
    pub up_axis: Vec3,
    pub spread_scale_67b2b0: f32,
    pub forward_scale_67b2ac: f32,
    pub torque_scale_67b2b4: f32,
    pub car_mass: f32,
    pub power: f32,
    pub car_vel: Vec3,
    pub car_ang_vel_440: Vec3,
    pub car_pos_m1: Vec3,
    /// 15-bit `rand()` value sampled right before Phase 1.
    pub rand_dir: i32,
}

/// Phase-1 outputs for `Bullet_Fly` (fed into `vcall 36`, `vcall 38`, and Phase 2).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BulletHitImpulseOutput {
    pub impulse_j: Vec3,
    pub new_vel: Vec3,
    pub new_ang_vel: Vec3,
}

/// Computes bullet-to-car impulse, updated linear velocity, and updated angular velocity
/// (`Bullet_Fly` Phase 1, before `vcall 36` and `vcall 38`).
#[must_use]
pub fn bullet_hit_car_impulse(inp: &BulletHitImpulseInput) -> BulletHitImpulseOutput {
    const SH_RAND_SCALE: f64 = f64::from_bits(0x3f00_624d_d2f1_a9fc);
    const SH_MASS_SCALE: f32 = f32::from_bits(0x392b_e5d0);

    let d = v3_from_f64(
        f64::from(inp.to.x) - f64::from(inp.from.x),
        f64::from(inp.to.y) - f64::from(inp.from.y),
        f64::from(inp.to.z) - f64::from(inp.from.z),
    );
    let n = d.normalized();
    let k = f64::from(16_000 - inp.rand_dir) * f64::from(inp.spread_scale_67b2b0) * SH_RAND_SCALE;
    let uz = (k * f64::from(inp.up_axis.z)) as f32;
    let uy = (k * f64::from(inp.up_axis.y)) as f32;
    let s = f64::from(inp.forward_scale_67b2ac);
    let zf = (f64::from((f64::from(n.z) * s) as f32) + f64::from(uz)) as f32;
    let yf = (f64::from((f64::from(n.y) * s) as f32) + f64::from(uy)) as f32;
    let x_comp = f64::from(n.x) * s + k * f64::from(inp.up_axis.x);
    let g = safe_sqrt(f64::from(inp.car_mass) * f64::from(SH_MASS_SCALE)) * f64::from(inp.power);
    let jz = (f64::from(zf) * g) as f32;
    let jy = (f64::from(yf) * g) as f32;
    let xg = x_comp * g;
    let jx = xg as f32;
    let impulse_j = Vec3::new(jx, jy, jz);

    let mass_d = f64::from(inp.car_mass);
    let new_vel = Vec3::new(
        (f64::from(inp.car_vel.x) + f64::from((xg / mass_d) as f32)) as f32,
        (f64::from(inp.car_vel.y) + f64::from((f64::from(jy) / mass_d) as f32)) as f32,
        (f64::from(inp.car_vel.z) + f64::from((f64::from(jz) / mass_d) as f32)) as f32,
    );

    let rz = f64::from(inp.hit_pt.z) - f64::from(inp.car_pos_m1.z);
    let ry = f64::from(inp.hit_pt.y) - f64::from(inp.car_pos_m1.y);
    let rx = f64::from(inp.hit_pt.x) - f64::from(inp.car_pos_m1.x);
    let tz = (f64::from(jy) * rx - ry * f64::from(jx)) as f32;
    let ty = (rz * f64::from(jx) - f64::from(jz) * rx) as f32;
    let tx = (f64::from(jz) * ry - f64::from(jy) * rz) as f32;
    let ts = f64::from(inp.torque_scale_67b2b4);
    let t_vec = v3_from_f64(f64::from(tx) * ts, f64::from(ty) * ts, f64::from(tz) * ts);
    let new_ang_vel = t_vec + inp.car_ang_vel_440;

    BulletHitImpulseOutput {
        impulse_j,
        new_vel,
        new_ang_vel,
    }
}

/// Phase-2 inputs for `Bullet_Fly` (after `vcall 36` & `vcall 38`, before `Veh_54efb0` & `vcall 41`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BulletHitPostVcallInput {
    pub hit_pt: Vec3,
    pub impulse_j: Vec3,
    pub car_vel_post: Vec3,     // freshly re-read body.v416
    pub car_ang_vel_post: Vec3, // freshly re-read body.v428
    pub car_mat1: Mat3x4,
    pub car_mat2: Mat3x4,
    pub ramp_val_before_hit: f64,
}

/// Phase-2 outputs for `Bullet_Fly`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BulletHitPostVcallOutput {
    pub scrape_vel: Vec3,
    pub damage_impulse: Vec3,
}

/// Computes contact scrape velocity and damage-scaled impulse (`Bullet_Fly` Phase 2).
#[must_use]
pub fn bullet_hit_car_post_vcall(inp: &BulletHitPostVcallInput) -> BulletHitPostVcallOutput {
    const SH_40: f32 = 40.0;

    let m2 = &inp.car_mat2.m;
    let p = inp.hit_pt;
    let l = v3_from_f64(
        f64::from(p.y) * f64::from(m2[3])
            + f64::from(p.z) * f64::from(m2[6])
            + f64::from(p.x) * f64::from(m2[0])
            + f64::from(m2[9]),
        f64::from(p.y) * f64::from(m2[4])
            + f64::from(p.z) * f64::from(m2[7])
            + f64::from(p.x) * f64::from(m2[1])
            + f64::from(m2[10]),
        f64::from(p.y) * f64::from(m2[5])
            + f64::from(p.z) * f64::from(m2[8])
            + f64::from(p.x) * f64::from(m2[2])
            + f64::from(m2[11]),
    );
    let w = inp.car_ang_vel_post;
    let wl = v3_from_f64(
        f64::from(l.z) * f64::from(w.y) - f64::from(w.z) * f64::from(l.y),
        f64::from(w.z) * f64::from(l.x) - f64::from(l.z) * f64::from(w.x),
        f64::from(w.x) * f64::from(l.y) - f64::from(w.y) * f64::from(l.x),
    );
    let scrape_vel = inp.car_vel_post + wl.transform_dir(&inp.car_mat1);
    let kr = (inp.ramp_val_before_hit * f64::from(SH_40)) as f32;
    let damage_impulse = inp.impulse_j.scale(kr);

    BulletHitPostVcallOutput {
        scrape_vel,
        damage_impulse,
    }
}

/// Evaluates whether a bullet hit triggers the car's flasher (`Bullet_Fly` Phase 3,
/// after `vcall 41` and `Car_555500` mutate the damage ramp).
#[must_use]
pub fn bullet_hit_car_flasher_check(
    ramp_val_after_hit: f64,
    power: f32,
    rand_flasher: i32,
) -> bool {
    const SH_RAND_INV: f32 = f32::from_bits(0x3800_0100);
    const SH_0_03: f64 = f64::from_bits(0x3f9e_b851_eb85_1eb8);
    const SH_0_3: f64 = f64::from_bits(0x3fd3_3333_3333_3333);

    let rr = (f64::from(rand_flasher) * f64::from(SH_RAND_INV)) as f32;
    let lim = 1.0 - ramp_val_after_hit * f64::from(power) * SH_0_03 / (f64::from(power) + SH_0_3);
    lt_or_unordered(lim, f64::from(rr))
}

// ---------------------------------------------------------------------------
// RouteStack (3,004-byte POD matching C++ RouteStack at TruckCopter +144)

pub const ROUTE_STACK_CAP: usize = 1000;

/// Exact 3,004-byte road-node stack matching C++ `RouteStack` (`TruckCopter::route144`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteStack {
    pub items: [i16; ROUTE_STACK_CAP], // +0..+1999
    pub flags: [u8; ROUTE_STACK_CAP],  // +2000..+2999
    pub top: i32,                      // +3000..+3003
}

impl Default for RouteStack {
    fn default() -> Self {
        Self {
            items: [0; ROUTE_STACK_CAP],
            flags: [0; ROUTE_STACK_CAP],
            top: -1,
        }
    }
}

impl RouteStack {
    /// Resets stack to empty (`Stack_Reset`).
    #[inline]
    pub fn reset(&mut self) {
        self.top = -1;
    }

    /// Initializes the bottom pair `(a, b)` (`Stack_Init`).
    #[inline]
    pub fn init(&mut self, a: i16, b: i16) {
        self.items[0] = a;
        self.items[1] = b;
        self.flags[0] = 1;
        self.flags[1] = 0;
        self.top = 1;
    }

    /// Returns the item `i` entries below `top`, or `0` if out of range (`Stack_Peek`).
    #[must_use]
    #[inline]
    pub fn peek(&self, i: i32) -> i16 {
        let top = self.top;
        if i < 0 || top < 0 || top >= ROUTE_STACK_CAP as i32 || i > top {
            return 0;
        }
        self.items[(top - i) as usize]
    }

    /// Returns the item immediately below `top` when `top > 1`, else `-1` (`Stack_Below`).
    #[must_use]
    #[inline]
    pub fn below(&self) -> i16 {
        let top = self.top;
        if top > 1 && top < ROUTE_STACK_CAP as i32 {
            self.items[(top - 1) as usize]
        } else {
            -1
        }
    }

    /// Drops the top item (or pair if landing on a pair-start flag) unless protected at the
    /// bottom, returning the new top item (`Stack_Pop`).
    pub fn pop(&mut self) -> i16 {
        let mut top = self.top;
        if top < 0 || top >= ROUTE_STACK_CAP as i32 {
            return 0;
        }
        if top > 1 && !(self.flags[(top - 1) as usize] != 0 && top == 2) {
            top -= 1;
            self.top = top;
            if self.flags[top as usize] != 0 && top > 0 {
                top -= 1;
                self.top = top;
            }
            top = self.top;
        }
        self.items[top as usize]
    }

    /// Pushes one node ID, returning the new `top` or `0` if full (`Stack_Push`).
    /// Guards `top >= 999 || top < -1` to prevent OOB writes to `items[1000]`/`flags[1000]`.
    pub fn push(&mut self, v: i16) -> i32 {
        if self.top >= (ROUTE_STACK_CAP as i32 - 1) || self.top < -1 {
            return 0;
        }
        let top = self.top + 1;
        self.top = top;
        let idx = top as usize;
        self.items[idx] = v;
        self.flags[idx] = 0;
        top
    }

    /// Pushes a marked pair `(a, b)`, returning the new `top` or `0` if full (`Stack_PushPair`).
    /// Guards `top >= 998 || top < -1` so both writes stay within `0..1000`.
    pub fn push_pair(&mut self, a: i16, b: i16) -> i32 {
        if self.top >= (ROUTE_STACK_CAP as i32 - 2) || self.top < -1 {
            return 0;
        }
        let top = self.top + 1;
        self.top = top;
        let idx = top as usize;
        self.items[idx] = a;
        self.flags[idx] = 1;
        let _ = self.push(b);
        self.top
    }

    /// Swaps the top two items (`Stack_SwapTop`), no-op if `top < 1` or `>= 1000`.
    #[inline]
    pub fn swap_top(&mut self) {
        let top = self.top;
        if top < 1 || top >= ROUTE_STACK_CAP as i32 {
            return;
        }
        let hi = top as usize;
        self.items.swap(hi, hi - 1);
    }

    /// Drops `n` entries and returns `(top_item_u16, fatal_used_flag)` (`Stack_DropTo`).
    /// When `fatal_used_flag` is `true`, C++ emits `World_Fatal(s_67b2bc)`.
    pub fn drop_to(&mut self, n: i32) -> (u16, bool) {
        if self.top < 0 || self.top >= ROUTE_STACK_CAP as i32 {
            return (0, false);
        }
        if n >= 0 && self.top > n {
            self.top -= n;
        }
        let mut i = self.top;
        let mut fatal = false;
        if self.flags[i as usize] != 0 {
            fatal = true;
            if i + 1 < ROUTE_STACK_CAP as i32 {
                self.top = i + 1;
                i = self.top;
            }
        }
        (self.items[i as usize] as u16, fatal)
    }

    /// Pushes road edge `(a, b)` onto the route stack (`Route_PushRoad` core).
    /// Returns `(code, drop_fatal_flag)`:
    /// - `0`: edge already at top
    /// - `1`: dropped back to existing edge
    /// - `2`: pushed as pair
    /// - `3`: pushed `a`
    /// - `4`: pushed `b`
    /// - `-3`: stack full on `push_pair`
    /// - `-4`: fatal fall-through (C++ emits `World_Fatal(s_hc67b2cc)`)
    pub fn push_road_edge(&mut self, a: i16, b: i16) -> (i32, bool) {
        let mut i = 0i32;
        loop {
            let x = self.peek(i);
            let y = self.peek(i + 1);
            if (a == x && b == y) || (a == y && b == x) {
                let idx = self.top - i;
                if idx >= 0 && idx < ROUTE_STACK_CAP as i32 {
                    self.flags[idx as usize] = 0;
                }
                let (_, fatal) = self.drop_to(i);
                return (i32::from(i != 0), fatal);
            }
            i += 1;
            if y == 0 || i >= self.top {
                break;
            }
        }

        let mut x = self.peek(0);
        let mut y = self.peek(1);
        if self.top >= 1
            && self.top < ROUTE_STACK_CAP as i32
            && self.flags[(self.top - 1) as usize] != 0
            && a != x
            && b != x
            && (a == y || b == y)
        {
            self.swap_top();
            x = self.peek(0);
            y = self.peek(1);
        }
        let mut drop_fatal = false;
        if a == y || b == y {
            let (_, fatal) = self.drop_to(1);
            drop_fatal = fatal;
            x = self.peek(0);
        }
        if a != x {
            if b != x {
                let r = self.push_pair(a, b);
                return (if r != 0 { 2 } else { -3 }, drop_fatal);
            }
            if self.push(a) != 0 {
                return (3, drop_fatal);
            }
        }
        if b != x && self.push(b) != 0 {
            return (4, drop_fatal);
        }
        (-4, drop_fatal)
    }
}

// ---------------------------------------------------------------------------
// Copter_HeadForTarget , Copter_ClimbState ,
// Copter_TargetState , Copter_NearestVisible

/// Inputs for [`copter_head_for_target`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterHeadForTargetInput {
    pub frame_time: f64,
    pub tilt_step_6f2c3c: f32,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
    pub m0: Mat3x4,
    pub inv_col1: Vec3, // (f52, f64, f76)
    pub vel: Vec3,
    pub pitch_3232: f32,
    pub damp_fwd_3216: f32,
    pub damp_tilt_3228: f32,
    pub pad_pos_3256: Vec3,
}

/// Output of [`copter_head_for_target`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterHeadForTargetOutput {
    /// `1` when stopping distance + 5m exceeds horizontal distance to pad (caller sets state 3 or climbs),
    /// `0` when approach continues.
    pub arrived: i32,
    pub i3148: i32,
    pub write_approach: bool,
    pub enable_yaw_3384: i32,
    pub enable_pitch_3388: i32,
    pub enable_alt_3392: i32,
    pub cmd_pitch_dir_3436: i32,
    pub cmd_alt_dir_3440: i32,
    pub cmd_pitch_3448: f32,
    pub has_aim_3464: i32,
    pub aim_3468: Vec3,
    pub drift_diag: CopterSideDriftDiag,
}

/// Evaluates police helicopter return-to-pad / route-stack approach (`Copter_HeadForTarget`).
pub fn copter_head_for_target<F: FnMut(i16) -> Vec3>(
    inp: &CopterHeadForTargetInput,
    route: &mut RouteStack,
    mut get_node_pos: F,
) -> CopterHeadForTargetOutput {
    let pos = Vec3::new(inp.m0.m[9], inp.m0.m[10], inp.m0.m[11]);
    let mut d = Vec3::new(
        (f64::from(inp.pad_pos_3256.x) - f64::from(pos.x)) as f32,
        (f64::from(inp.pad_pos_3256.y) - f64::from(pos.y)) as f32,
        0.0,
    );
    let dist_horiz = d.length() as f32;
    if f64::from(dist_horiz) > 0.0 {
        d = d.scale((1.0 / f64::from(dist_horiz)) as f32);
    }
    let _ = d;

    let m = &inp.m0.m;
    let y = inp.axis_y;
    let z = inp.axis_z;
    let fx = f64::from(y.z) * f64::from(m[6])
        + f64::from(y.y) * f64::from(m[3])
        + f64::from(y.x) * f64::from(m[0]);
    let fy = f64::from(y.z) * f64::from(m[7])
        + f64::from(y.y) * f64::from(m[4])
        + f64::from(y.x) * f64::from(m[1]);
    let fz = f64::from(y.z) * f64::from(m[8])
        + f64::from(y.y) * f64::from(m[5])
        + f64::from(y.x) * f64::from(m[2]);
    let cx = (fz * f64::from(z.y) - fy * f64::from(z.z)) as f32;
    let cy = (fx * f64::from(z.z) - fz * f64::from(z.x)) as f32;
    let cz = fy * f64::from(z.x) - fx * f64::from(z.y);
    let e = v3_from_f64(
        f64::from(cy) * f64::from(z.z) - cz * f64::from(z.y),
        cz * f64::from(z.x) - f64::from(cx) * f64::from(z.z),
        f64::from(cx) * f64::from(z.y) - f64::from(cy) * f64::from(z.x),
    );
    let n = e.normalized();

    let drift = copter_side_drift(&CopterSideDriftInput {
        frame_time: inp.frame_time,
        tilt_step_6f2c3c: inp.tilt_step_6f2c3c,
        inv_col1: inp.inv_col1,
        vel: inp.vel,
        pos,
        pitch_3232: inp.pitch_3232,
        damp_fwd_3216: inp.damp_fwd_3216,
        damp_tilt_3228: inp.damp_tilt_3228,
        dir: n,
    });
    if f64::from(drift.dist) + 5.0 > f64::from(dist_horiz) {
        return CopterHeadForTargetOutput {
            arrived: 1,
            i3148: 1,
            write_approach: false,
            drift_diag: drift.diag,
            ..Default::default()
        };
    }

    let t = (f64::from(inp.vel.z) * f64::from(inp.inv_col1.z)
        + f64::from(inp.vel.y) * f64::from(inp.inv_col1.y)
        + f64::from(inp.inv_col1.x) * f64::from(inp.vel.x))
    .abs()
        + 3.0;
    let cmd_pitch_3448 =
        (2.0 / t * (f64::from(dist_horiz) + 10.0) / (f64::from(dist_horiz) + 100.0)) as f32;
    let idx = route.below();
    let aim = if idx != -1 {
        get_node_pos(idx)
    } else {
        inp.pad_pos_3256
    };
    let d2 = v3_from_f64(
        f64::from(aim.x) - f64::from(pos.x),
        f64::from(aim.y) - f64::from(pos.y),
        f64::from(aim.z) - f64::from(pos.z),
    );
    if lt_or_unordered(d2.length(), 20.0) {
        let _ = route.pop();
    }

    CopterHeadForTargetOutput {
        arrived: 0,
        i3148: 1,
        write_approach: true,
        enable_yaw_3384: 1,
        enable_pitch_3388: 0,
        enable_alt_3392: 1,
        cmd_pitch_dir_3436: 1,
        cmd_alt_dir_3440: 0,
        cmd_pitch_3448,
        has_aim_3464: 1,
        aim_3468: aim,
        drift_diag: drift.diag,
    }
}

/// Output of [`copter_climb_state`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterClimbStateOutput {
    pub enable_pitch_3388: i32,
    pub cmd_pitch_3448: f32,
    pub cmd_pitch_dir_3436: i32,
    pub has_aim: bool,
    pub aim_3468: Vec3,
}

/// Computes hover/climb braking thrust from forward speed along `inv_col1`
/// (`Copter_ClimbState`).
#[must_use]
pub fn copter_climb_state(
    inv_col1: Vec3,
    vel: Vec3,
    nearest_aim: Option<Vec3>,
) -> CopterClimbStateOutput {
    let mut d = f64::from(inv_col1.z) * f64::from(vel.z) + f64::from(vel.y) * f64::from(inv_col1.y);
    d += f64::from(inv_col1.x) * f64::from(vel.x);
    let r = -d / (d.abs() + 10.0);
    let dir = if lt_or_unordered(r, 0.0) { -1 } else { 1 };
    let (has_aim, aim_3468) = match nearest_aim {
        Some(p) => (true, p),
        None => (false, Vec3::ZERO),
    };
    CopterClimbStateOutput {
        enable_pitch_3388: 0,
        cmd_pitch_3448: r as f32,
        cmd_pitch_dir_3436: dir,
        has_aim,
        aim_3468,
    }
}

/// Sample returned by host LOS raycast (`Query_4e7476` + `Car_InListFrom16` check)
/// when [`copter_target_state`] checks visibility after `td > 1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TargetLosSample {
    /// `true` when `(r & 1) != 0 && hit != null && (car == target || car == trailer)`.
    pub target_visible: bool,
    /// Target car velocity (`CarPodRef<Vec3>(car, 432)`), used only when `!target_visible`.
    pub target_vel_432: Vec3,
}

/// Evaluates police helicopter target-visibility timeout state (`Copter_TargetState`).
pub fn copter_target_state<F: FnMut() -> TargetLosSample>(
    has_target: bool,
    game_time: f64,
    copter_vel: Vec3,
    target_state_3276: &mut i32,
    stamp_3280: &mut f32,
    mut query_los: F,
) -> i32 {
    if !has_target {
        *target_state_3276 = -1;
        return -1;
    }
    let td = game_time - f64::from(*stamp_3280);
    let t = td as f32;
    if le_or_unordered(td, 1.0) {
        return *target_state_3276;
    }
    let los = query_los();
    if !los.target_visible {
        let a = los.target_vel_432.length() as f32;
        let b = copter_vel.length();
        if t > 60.0 {
            *target_state_3276 = 1;
            return 1;
        }
        if lt_or_unordered((b + f64::from(a)) * 0.2 + 25.0, f64::from(t)) {
            *target_state_3276 = 2;
            return 2;
        }
    }
    *stamp_3280 = game_time as f32;
    *target_state_3276 = 0;
    0
}

/// Single candidate vehicle entry for [`copter_nearest_visible_select`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterVisibleCandidate {
    pub pos: Vec3,
    pub body_flag_1204: i32,
    pub car_i9544: i32,
    /// Raw `sync20636.money20944` (NOT `Car_State20944`; `21..=29` still counts as non-zero).
    pub money_20944: i32,
}

/// Result of [`copter_nearest_visible_select`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CopterNearestVisibleResult {
    /// Selected candidate index, or `-1` if none matched.
    pub best_idx: i32,
    /// `true` when `(a != 0 || b != 0) && best_d >= 250000.0` (retail skips LOS raycast!).
    pub skip_los: bool,
}

/// Runs the exact sequential fold of `Copter_NearestVisible` over a pre-collected list of
/// vehicles in iteration order (`ListItem_FromNode` .. `ListItem_PrevObj`).
#[must_use]
pub fn copter_nearest_visible_select<I>(
    copter_pos: Vec3,
    a: i32,
    b: i32,
    candidates: I,
) -> CopterNearestVisibleResult
where
    I: IntoIterator<Item = CopterVisibleCandidate>,
{
    let mut best_idx: i32 = -1;
    let mut best_d: f32 = 100_000.0;
    let mut best_wanted = false;

    for (idx, c) in candidates.into_iter().enumerate() {
        let dx = (f64::from(c.pos.x) - f64::from(copter_pos.x)) as f32;
        let dy = (f64::from(c.pos.y) - f64::from(copter_pos.y)) as f32;
        let dz = f64::from(c.pos.z) - f64::from(copter_pos.z);
        let d = ((f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy)) + dz * dz) as f32;
        let first = if a != 0 {
            c.body_flag_1204 != 0
        } else {
            c.car_i9544 == b || b == 0
        };
        let take = if first && lt_or_unordered(d, best_d) && d > 1.0 {
            true
        } else if c.money_20944 != 0 {
            best_idx < 0 || !best_wanted || (lt_or_unordered(d, best_d) && d > 1.0)
        } else {
            false
        };
        if take {
            best_d = d;
            best_idx = idx as i32;
            best_wanted = c.money_20944 != 0;
        }
    }

    if best_idx < 0 {
        return CopterNearestVisibleResult {
            best_idx: -1,
            skip_los: false,
        };
    }
    let skip_los = (a != 0 || b != 0) && best_d >= 250_000.0;
    CopterNearestVisibleResult { best_idx, skip_los }
}

// ---------------------------------------------------------------------------
// Copter_Frame

/// Target car matrix & velocity (`SceneObj_Matrix1` + `body.v416`) queried by `Copter_Frame`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TargetPoseVel {
    pub mat1: Mat3x4,
    pub vel_416: Vec3,
}

/// Compact 5-callback host trait for [`copter_frame`].
pub trait CopterFrameHost {
    fn query_target_los(&mut self) -> TargetLosSample;
    fn get_node_pos(&mut self, idx: i16) -> Vec3;
    /// Runs `Copter_566550` with the up-to-date `cur_state` (`i3236`) synced before the call
    /// (may set `pb3248`, `i3252 = 0`, `i3344 = 1`); returns whether a target is now attached.
    fn acquire_target_566550(&mut self, cur_state: i32) -> bool;
    /// Runs `Copter_566240` + `SceneObj_Matrix1` translation for `copter_climb_state`.
    fn find_nearest_aim(&mut self) -> Option<Vec3>;
    /// Queries current target's `SceneObj_Matrix1` + `body.v416`.
    fn get_target_pose_vel(&mut self) -> Option<TargetPoseVel>;
}

/// Read-only inputs for [`copter_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterFrameInput {
    pub frame_time: f64,
    pub game_time: f64,
    pub tilt_step_6f2c3c: f32,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
    pub m0: Mat3x4,
    pub m48: Mat3x4,
    pub vel: Vec3,
    pub pitch_3232: f32,
    pub damp_fwd_3216: f32,
    pub damp_tilt_3228: f32,
    pub pad_pos_3256: Vec3,
    pub chase_radius_3268: f32,
}

/// Read-modify-write state for [`copter_frame`].
/// Deliberately omits `i3344` so `Copter_566550` mutations to `i3344` are never clobbered.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterFrameState {
    pub has_target: bool,
    pub clear_target: bool,
    pub i3148: i32,
    pub state_3236: i32,
    pub pending_state_3240: i32,
    pub sub_state_3244: i32,
    pub target_state_3276: i32,
    pub stamp_3280: f32,
    pub turret_firing_3284: i32,
    pub axes: CopterAxesState,
    pub target_alt_dm_3460: i32,
    pub has_aim_3464: i32,
    pub aim_3468: Vec3,
}

#[inline]
fn cs_through(m: &Mat3x4, v: Vec3) -> Vec3 {
    let a = &m.m;
    v3_from_f64(
        f64::from(v.z) * f64::from(a[6])
            + f64::from(v.y) * f64::from(a[3])
            + f64::from(v.x) * f64::from(a[0])
            + f64::from(a[9]),
        f64::from(v.z) * f64::from(a[7])
            + f64::from(v.y) * f64::from(a[4])
            + f64::from(v.x) * f64::from(a[1])
            + f64::from(a[10]),
        f64::from(v.z) * f64::from(a[8])
            + f64::from(v.y) * f64::from(a[5])
            + f64::from(v.x) * f64::from(a[2])
            + f64::from(a[11]),
    )
}

#[inline]
fn cs_lean(axes: &mut CopterAxesState, q: f64, k: f64) {
    let v = (q * k / (q.abs() + 10.0)) as f32;
    axes.enable_pitch_3388 = 0;
    axes.cmd_pitch_3448 = v;
    axes.cmd_pitch_dir_3436 = if lt_or_unordered(f64::from(v), 0.0) {
        -1
    } else {
        1
    };
}

#[inline]
fn frame_set_state(st: &mut CopterFrameState, new_state: i32, game_time: f64) {
    let mut tr = CopterStateTransition {
        state_3236: st.state_3236,
        pending_state_3240: st.pending_state_3240,
        sub_state_3244: st.sub_state_3244,
        stamp_3280: st.stamp_3280,
        has_aim_3464: st.has_aim_3464,
    };
    copter_set_state(&mut tr, new_state, game_time);
    st.state_3236 = tr.state_3236;
    st.pending_state_3240 = tr.pending_state_3240;
    st.sub_state_3244 = tr.sub_state_3244;
    st.stamp_3280 = tr.stamp_3280;
    st.has_aim_3464 = tr.has_aim_3464;
}

/// Runs the police helicopter per-frame state machine (`Copter_Frame`, states `1..=11`).
/// Returns `CopterSideDriftDiag` if `HeadForTarget` hit the 1000-step drift overflow.
pub fn copter_frame<H: CopterFrameHost>(
    inp: &CopterFrameInput,
    st: &mut CopterFrameState,
    route: &mut RouteStack,
    host: &mut H,
) -> CopterSideDriftDiag {
    const CS_0_6: f64 = f64::from_bits(0x3fe3_3333_3333_3333);
    const CS_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
    const CS_0_707: f64 = f64::from_bits(0x3fe6_9fbe_76c8_b439);
    const CS_0_3: f64 = f64::from_bits(0x3fd3_3333_3333_3333);
    const CS_0_15: f64 = f64::from_bits(0x3fc3_3333_3333_3333);
    const CS_NEG_0_1: f64 = f64::from_bits(0xbfb9_9999_9999_999a);

    let mut drift_diag = CopterSideDriftDiag::default();
    st.i3148 = 0;
    st.clear_target = false;

    if !st.has_target && matches!(st.state_3236, 5..=7) {
        frame_set_state(st, 3, inp.game_time);
    }

    st.axes.enable_alt_3392 = 1;
    st.axes.enable_pitch_3388 = 1;
    st.axes.enable_yaw_3384 = 1;
    st.axes.clear_steer();

    let inv_col1 = Vec3::new(inp.m48.m[1], inp.m48.m[4], inp.m48.m[7]);
    let hft_in = CopterHeadForTargetInput {
        frame_time: inp.frame_time,
        tilt_step_6f2c3c: inp.tilt_step_6f2c3c,
        axis_y: inp.axis_y,
        axis_z: inp.axis_z,
        m0: inp.m0,
        inv_col1,
        vel: inp.vel,
        pitch_3232: inp.pitch_3232,
        damp_fwd_3216: inp.damp_fwd_3216,
        damp_tilt_3228: inp.damp_tilt_3228,
        pad_pos_3256: inp.pad_pos_3256,
    };

    match st.state_3236 {
        4 => {
            let hft = copter_head_for_target(&hft_in, route, |idx| host.get_node_pos(idx));
            drift_diag = hft.drift_diag;
            st.i3148 = hft.i3148;
            if hft.write_approach {
                st.axes.enable_alt_3392 = hft.enable_alt_3392;
                st.axes.cmd_alt_dir_3440 = hft.cmd_alt_dir_3440;
                st.axes.enable_yaw_3384 = hft.enable_yaw_3384;
                st.axes.enable_pitch_3388 = hft.enable_pitch_3388;
                st.axes.cmd_pitch_dir_3436 = hft.cmd_pitch_dir_3436;
                st.has_aim_3464 = hft.has_aim_3464;
                st.axes.cmd_pitch_3448 = hft.cmd_pitch_3448;
                st.aim_3468 = hft.aim_3468;
            }
            if hft.arrived != 0 {
                frame_set_state(st, 3, inp.game_time);
            }
            if host.acquire_target_566550(st.state_3236) {
                st.has_target = true;
            }
        }
        11 => {
            let hft = copter_head_for_target(&hft_in, route, |idx| host.get_node_pos(idx));
            drift_diag = hft.drift_diag;
            st.i3148 = hft.i3148;
            if hft.write_approach {
                st.axes.enable_alt_3392 = hft.enable_alt_3392;
                st.axes.cmd_alt_dir_3440 = hft.cmd_alt_dir_3440;
                st.axes.enable_yaw_3384 = hft.enable_yaw_3384;
                st.axes.enable_pitch_3388 = hft.enable_pitch_3388;
                st.axes.cmd_pitch_dir_3436 = hft.cmd_pitch_dir_3436;
                st.has_aim_3464 = hft.has_aim_3464;
                st.axes.cmd_pitch_3448 = hft.cmd_pitch_3448;
                st.aim_3468 = hft.aim_3468;
            }
            if hft.arrived != 0 {
                let cs = copter_climb_state(inv_col1, inp.vel, host.find_nearest_aim());
                st.axes.enable_pitch_3388 = cs.enable_pitch_3388;
                st.axes.cmd_pitch_3448 = cs.cmd_pitch_3448;
                st.axes.cmd_pitch_dir_3436 = cs.cmd_pitch_dir_3436;
                if cs.has_aim {
                    st.has_aim_3464 = 1;
                    st.aim_3468 = cs.aim_3468;
                }
            }
            if host.acquire_target_566550(st.state_3236) {
                st.has_target = true;
            }
        }
        3 => {
            let cs = copter_climb_state(inv_col1, inp.vel, host.find_nearest_aim());
            st.axes.enable_pitch_3388 = cs.enable_pitch_3388;
            st.axes.cmd_pitch_3448 = cs.cmd_pitch_3448;
            st.axes.cmd_pitch_dir_3436 = cs.cmd_pitch_dir_3436;
            if cs.has_aim {
                st.has_aim_3464 = 1;
                st.aim_3468 = cs.aim_3468;
            }
            if host.acquire_target_566550(st.state_3236) {
                st.has_target = true;
            }
        }
        5 => {
            st.axes.clear_steer();
            if st.has_target
                && let Some(tpv) = host.get_target_pose_vel()
            {
                st.has_aim_3464 = 1;
                st.aim_3468 = Vec3::new(tpv.mat1.m[9], tpv.mat1.m[10], tpv.mat1.m[11]);
            }
        }
        6 | 7 | 10 => {
            let pos = Vec3::new(inp.m0.m[9], inp.m0.m[10], inp.m0.m[11]);
            let dx = (f64::from(inp.pad_pos_3256.x) - f64::from(pos.x)) as f32;
            let dy = (f64::from(inp.pad_pos_3256.y) - f64::from(pos.y)) as f32;
            let r = inp.chase_radius_3268;
            if f64::from(r) * f64::from(r)
                < f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy)
            {
                st.has_target = false;
                st.clear_target = true;
                frame_set_state(st, 11, inp.game_time);
            } else {
                let q = (f64::from(inp.vel.z) * f64::from(inv_col1.z)
                    + f64::from(inp.vel.y) * f64::from(inv_col1.y)
                    + f64::from(inv_col1.x) * f64::from(inp.vel.x)) as f32;
                let tpv_opt = if st.has_target {
                    host.get_target_pose_vel()
                } else {
                    None
                };
                st.axes.clear_steer();
                if let Some(tpv) = tpv_opt {
                    let spd = tpv.vel_416.length() as f32;
                    st.has_aim_3464 = 1;
                    let spd2 = tpv.vel_416.length();
                    let k = if st.state_3236 == 10 {
                        ((spd2 + 0.5) * 15.0 / (spd2 + 3.0)) as f32
                    } else {
                        30.0_f32
                    };
                    let off = v3_from_f64(
                        f64::from(inp.axis_y.x) * f64::from(k),
                        f64::from(inp.axis_y.y) * f64::from(k),
                        f64::from(inp.axis_y.z) * f64::from(k),
                    );
                    let lead = v3_from_f64(
                        f64::from(tpv.vel_416.x) * 0.5,
                        f64::from(tpv.vel_416.y) * 0.5,
                        f64::from(tpv.vel_416.z) * 0.5,
                    );
                    let p1 = cs_through(&tpv.mat1, off);
                    let off2 = v3_from_f64(
                        f64::from(off.x) * 1.5,
                        f64::from(off.y) * 1.5,
                        f64::from(off.z) * 1.5,
                    );
                    let n_m = &tpv.mat1.m;
                    // Retail asymmetry: aim.x adds lead.x in f64 before rounding to f32,
                    // while aim.y/aim.z round the transform to f32 before adding lead.y/lead.z.
                    let aim_x = (f64::from(off2.z) * f64::from(n_m[6])
                        + f64::from(off2.y) * f64::from(n_m[3])
                        + f64::from(off2.x) * f64::from(n_m[0])
                        + f64::from(n_m[9])
                        + f64::from(lead.x)) as f32;
                    let ty = (f64::from(off2.z) * f64::from(n_m[7])
                        + f64::from(off2.y) * f64::from(n_m[4])
                        + f64::from(off2.x) * f64::from(n_m[1])
                        + f64::from(n_m[10])) as f32;
                    let tz = (f64::from(off2.z) * f64::from(n_m[8])
                        + f64::from(off2.y) * f64::from(n_m[5])
                        + f64::from(off2.x) * f64::from(n_m[2])
                        + f64::from(n_m[11])) as f32;
                    st.aim_3468 = Vec3::new(
                        aim_x,
                        (f64::from(lead.y) + f64::from(ty)) as f32,
                        (f64::from(lead.z) + f64::from(tz)) as f32,
                    );
                    let e = Vec3::new(
                        (f64::from(p1.x) - f64::from(pos.x)) as f32,
                        (f64::from(p1.y) - f64::from(pos.y)) as f32,
                        0.0,
                    );
                    let dist = e.length() as f32;
                    let ts = copter_target_state(
                        st.has_target,
                        inp.game_time,
                        inp.vel,
                        &mut st.target_state_3276,
                        &mut st.stamp_3280,
                        || host.query_target_los(),
                    );
                    if ts != 0 {
                        st.pending_state_3240 = st.state_3236;
                        if ts == -1 {
                            st.pending_state_3240 = 0;
                            frame_set_state(st, 4, inp.game_time);
                        } else if ts == 1 {
                            frame_set_state(st, 4, inp.game_time);
                        } else if ts == 2 {
                            frame_set_state(st, 3, inp.game_time);
                        }
                    } else {
                        st.axes.enable_pitch_3388 = 0;
                        match st.state_3236 {
                            10 => {
                                let sp = if lt_or_unordered(f64::from(spd), 1.0) {
                                    1.0
                                } else {
                                    f64::from(spd)
                                };
                                let turn = (f64::from(q).abs() / sp * CS_0_6) as f32;
                                let sk =
                                    ((f64::from(spd) + CS_0_1) / (f64::from(spd) + 5.0)) as f32;
                                let dd = if lt_or_unordered(f64::from(dist), 1.0) {
                                    1.0
                                } else {
                                    f64::from(dist)
                                };
                                let near_k = (25.0 / dd) as f32;
                                let inv = &inp.m48.m;
                                let t_pos = [tpv.mat1.m[9], tpv.mat1.m[10], tpv.mat1.m[11]];
                                let x1 = (f64::from(inv[3]) * f64::from(t_pos[1])
                                    + f64::from(inv[6]) * f64::from(t_pos[2])
                                    + f64::from(inv[0]) * f64::from(t_pos[0])
                                    + f64::from(inv[9]))
                                .abs();
                                let x2 = (f64::from(inv[4]) * f64::from(t_pos[1])
                                    + f64::from(inv[7]) * f64::from(t_pos[2])
                                    + f64::from(inv[1]) * f64::from(t_pos[0])
                                    + f64::from(inv[10]))
                                    as f32;
                                if lt_or_unordered(x1, f64::from(x2) * 0.5) {
                                    st.turret_firing_3284 = 1;
                                }
                                if x1 > f64::from(x2) * CS_0_707 {
                                    st.turret_firing_3284 = 0;
                                }
                                let mut sub = st.sub_state_3244;
                                if sub == 0 {
                                    st.axes.cmd_pitch_dir_3436 = 1;
                                    st.axes.cmd_pitch_3448 = (1.0
                                        / (f64::from(near_k) + f64::from(turn) + CS_0_3)
                                        * f64::from(sk)
                                        * f64::from(sk))
                                        as f32;
                                    if le_or_unordered(dist, 10.0) {
                                        st.sub_state_3244 = 1;
                                        sub = 1;
                                    }
                                }
                                if sub == 1 {
                                    st.aim_3468 = Vec3::new(
                                        (f64::from(tpv.vel_416.x) + f64::from(tpv.mat1.m[9]))
                                            as f32,
                                        (f64::from(tpv.vel_416.y) + f64::from(tpv.mat1.m[10]))
                                            as f32,
                                        (f64::from(tpv.vel_416.z) + f64::from(tpv.mat1.m[11]))
                                            as f32,
                                    );
                                    st.axes.cmd_pitch_dir_3436 = 1;
                                    st.axes.cmd_pitch_3448 =
                                        (f64::from(sk) * f64::from(sk) * f64::from(sk) * CS_0_15)
                                            as f32;
                                    if dist > k {
                                        st.sub_state_3244 = 0;
                                    }
                                }
                            }
                            6 => {
                                if lt_or_unordered(f64::from(dist), 15.0) {
                                    cs_lean(&mut st.axes, f64::from(q), CS_NEG_0_1);
                                } else {
                                    let sp = if lt_or_unordered(f64::from(spd), CS_0_1) {
                                        CS_0_1
                                    } else {
                                        f64::from(spd)
                                    };
                                    let a = f64::from(q).abs() / sp * CS_0_6;
                                    let dd = if lt_or_unordered(f64::from(dist), 1.0) {
                                        1.0
                                    } else {
                                        f64::from(dist)
                                    };
                                    st.axes.cmd_pitch_dir_3436 = 1;
                                    st.axes.cmd_pitch_3448 =
                                        (CS_0_6 / (25.0 / dd + a + CS_0_3)) as f32;
                                }
                            }
                            _ => {
                                // state == 7
                                if lt_or_unordered(f64::from(dist), 15.0) {
                                    cs_lean(&mut st.axes, f64::from(q), -2.0);
                                } else {
                                    let dd = if lt_or_unordered(f64::from(dist), 1.0) {
                                        1.0
                                    } else {
                                        f64::from(dist)
                                    };
                                    st.axes.cmd_pitch_dir_3436 = 1;
                                    st.axes.cmd_pitch_3448 = (CS_0_1 / (15.0 / dd + CS_0_3)) as f32;
                                }
                            }
                        }
                    }
                }
            }
        }
        1 | 2 => {
            copter_update_axes(&mut st.axes, inp.frame_time, inp.game_time);
            if st.axes.cmd_alt_dir_3440 > 0 || st.target_alt_dm_3460 > 20 {
                let x = inp.frame_time * f64::from(st.axes.cmd_alt_dir_3440);
                st.target_alt_dm_3460 =
                    ((x / (inp.frame_time + 1.0) + 1.0) * f64::from(st.target_alt_dm_3460)) as i32;
            }
            st.axes.cmd_alt_dir_3440 = 0;
            st.axes.cmd_alt_3452 = 0.0;
        }
        _ => {}
    }

    let p = st.pending_state_3240;
    if p == 10 || p == 6 {
        if st.state_3236 == 4 || st.state_3236 == 3 {
            if copter_target_state(
                st.has_target,
                inp.game_time,
                inp.vel,
                &mut st.target_state_3276,
                &mut st.stamp_3280,
                || host.query_target_los(),
            ) == 0
            {
                frame_set_state(st, st.pending_state_3240, inp.game_time);
            }
        } else {
            st.pending_state_3240 = 0;
        }
    }

    drift_diag
}

// ---------------------------------------------------------------------------
// Copter_Warnings

/// Compact 3-callback host trait for [`copter_warnings`].
pub trait CopterWarningsHost {
    fn query_target_los(&mut self) -> TargetLosSample;
    /// Lazily fetches `SceneObj_Matrix2(player_car + 16)` ONLY in the stopped-target branch.
    fn get_player_car_inv_mat(&mut self) -> Option<Mat3x4>;
    /// Queries `Car_555500(target)` ONLY when `money20944` is in `31..=39`.
    fn query_car_555500(&mut self) -> f64;
}

/// Returns effective car law state (`Car_State20944`: `21..=29` map to `0`).
#[must_use]
#[inline]
pub fn car_state_20944(has_car: bool, raw_20944: i32) -> i32 {
    if !has_car || (21..=29).contains(&raw_20944) {
        0
    } else {
        raw_20944
    }
}

/// Inputs for [`copter_warnings`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopterWarningsInput {
    pub game_time: f64,
    pub main_view_time: f64,
    pub copter_pos: Vec3,
    pub copter_vel: Vec3,
    pub state_3236: i32,
    pub has_target: bool,
    pub target_is_player: bool,
    pub target_pos: Vec3,
    pub target_vel_416: Vec3,
    pub target_money_20944: i32,
}

/// Chase transition requested by [`copter_warnings`].
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CopterChaseAction {
    #[default]
    None = 0,
    Chase6 = 1,
    Chase7 = 2,
    Chase10 = 3,
    GiveUp = 4,
}

/// Read-modify-write & output state for [`copter_warnings`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterWarningsState {
    pub warn_stage_3344: i32,
    pub warn_time_3348: f32,
    pub stop_time_3352: f32,
    pub target_state_3276: i32,
    pub stamp_3280: f32,
    pub target_money_20944: i32,
    pub clear_target: bool,
    pub radio_cmds: [i32; 4],
    pub radio_cmd_count: i32,
    pub chase_action: CopterChaseAction,
}

#[inline]
fn cw_give_up(state_3236: i32) -> CopterChaseAction {
    if matches!(state_3236, 6 | 10 | 7) {
        CopterChaseAction::GiveUp
    } else {
        CopterChaseAction::None
    }
}

#[inline]
fn cw_push_radio(st: &mut CopterWarningsState, cmd: i32) {
    if (st.radio_cmd_count as usize) < st.radio_cmds.len() {
        st.radio_cmds[st.radio_cmd_count as usize] = cmd;
        st.radio_cmd_count += 1;
    }
}

/// Runs the police helicopter chase warning & radio escalation state machine (`Copter_Warnings`).
pub fn copter_warnings<H: CopterWarningsHost>(
    inp: &CopterWarningsInput,
    st: &mut CopterWarningsState,
    host: &mut H,
) {
    const CW_0_3: f64 = f64::from_bits(0x3fd3_3333_3333_3333);
    const CW_0_99: f64 = f64::from_bits(0x3fef_ae14_7ae1_47ae);

    st.target_money_20944 = inp.target_money_20944;
    st.clear_target = false;
    st.radio_cmds = [0; 4];
    st.radio_cmd_count = 0;
    st.chase_action = CopterChaseAction::None;

    if !inp.has_target || car_state_20944(true, inp.target_money_20944) == 0 {
        st.warn_stage_3344 = 0;
        st.chase_action = cw_give_up(inp.state_3236);
        return;
    }

    let mut mode = 0i32;
    let mut has_target_now = true;

    let ts0 = copter_target_state(
        true,
        inp.game_time,
        inp.copter_vel,
        &mut st.target_state_3276,
        &mut st.stamp_3280,
        || host.query_target_los(),
    );
    if ts0 != 0 {
        st.warn_stage_3344 = 0;
    } else {
        if st.warn_stage_3344 == 0 {
            st.warn_stage_3344 = 1;
        }
        if st.warn_stage_3344 == 1 {
            st.warn_time_3348 = inp.game_time as f32;
        }
        let r = st.target_money_20944 % 10;
        let e = st.warn_stage_3344;
        match r {
            0 => {
                st.warn_stage_3344 = 0;
            }
            1 => {
                if e > 2 && e != 6 {
                    st.warn_stage_3344 = 1;
                }
            }
            2 => {
                if e > 3 && e != 6 {
                    st.warn_stage_3344 = 1;
                }
                if st.warn_stage_3344 == 2 {
                    if st.target_money_20944 < 10 {
                        st.warn_time_3348 = inp.game_time as f32;
                    }
                    st.warn_stage_3344 = 3;
                }
            }
            3 => {
                if e > 4 && e != 6 {
                    st.warn_stage_3344 = 3;
                }
                let e2 = st.warn_stage_3344;
                if e2 > 1 && e2 < 4 {
                    st.warn_time_3348 = inp.game_time as f32;
                    st.warn_stage_3344 = 4;
                }
            }
            4 if e > 1 && e < 5 => {
                st.warn_stage_3344 = 5;
            }
            _ => {}
        }

        match st.warn_stage_3344 {
            1 => {
                mode = 0;
                if copter_target_state(
                    true,
                    inp.game_time,
                    inp.copter_vel,
                    &mut st.target_state_3276,
                    &mut st.stamp_3280,
                    || host.query_target_los(),
                ) == 0
                {
                    st.warn_stage_3344 = 2;
                }
            }
            2 => {
                mode = 1;
                let d = v3_from_f64(
                    f64::from(inp.target_pos.x) - f64::from(inp.copter_pos.x),
                    f64::from(inp.target_pos.y) - f64::from(inp.copter_pos.y),
                    f64::from(inp.target_pos.z) - f64::from(inp.copter_pos.z),
                );
                if d.length() < 50.0 && r < 2 {
                    if inp.target_is_player {
                        cw_push_radio(st, 0);
                    }
                    st.target_money_20944 += 1;
                }
            }
            3 => {
                mode = 1;
                if inp.game_time - f64::from(st.warn_time_3348) > 10.0 && st.target_money_20944 < 10
                {
                    if inp.target_is_player {
                        cw_push_radio(st, 1);
                    }
                    st.target_money_20944 += 1;
                }
            }
            4 => {
                if inp.game_time - f64::from(st.warn_time_3348) > 20.0 {
                    st.target_money_20944 += 1;
                }
            }
            5 => {
                mode = 2;
            }
            6 => {
                mode = 3;
            }
            _ => {}
        }
    }

    if st.target_money_20944 < 30 && st.warn_stage_3344 > 2 {
        let target_stopped = inp.target_vel_416.length() < CW_0_3
            && copter_target_state(
                true,
                inp.game_time,
                inp.copter_vel,
                &mut st.target_state_3276,
                &mut st.stamp_3280,
                || host.query_target_los(),
            ) == 0;
        if target_stopped {
            let mut lost = false;
            if let Some(pc_inv) = host.get_player_car_inv_mat() {
                let m = &pc_inv.m;
                let px = f64::from(inp.copter_pos.x);
                let py = f64::from(inp.copter_pos.y);
                let pz = f64::from(inp.copter_pos.z);
                let p = Vec3::new(
                    (f64::from(m[3]) * py
                        + f64::from(m[6]) * pz
                        + f64::from(m[0]) * px
                        + f64::from(m[9])) as f32,
                    (f64::from(m[4]) * py
                        + f64::from(m[7]) * pz
                        + f64::from(m[1]) * px
                        + f64::from(m[10])) as f32,
                    (f64::from(m[5]) * py
                        + f64::from(m[8]) * pz
                        + f64::from(m[2]) * px
                        + f64::from(m[11])) as f32,
                );
                let len = inp.copter_vel.length();
                if (f64::from(p.y) > f64::from(p.x).abs() && p.y > 20.0 && len < 3.0)
                    || p.length() < 15.0
                    || inp.main_view_time - f64::from(st.stop_time_3352) > 1.0
                {
                    lost = true;
                }
            }
            if !lost {
                st.warn_stage_3344 = 6;
                mode = 3;
            } else {
                st.warn_stage_3344 = 0;
                if inp.target_is_player {
                    cw_push_radio(st, 2);
                }
                st.target_money_20944 = 0;
                st.clear_target = true;
                has_target_now = false;
                st.stop_time_3352 = 0.0;
                mode = -1;
            }
        } else {
            let r = st.target_money_20944 % 10;
            if r == 2 {
                st.warn_stage_3344 = 3;
            } else if r == 3 {
                st.warn_stage_3344 = 4;
            } else if r == 4 {
                st.warn_stage_3344 = 5;
            }
            st.stop_time_3352 = inp.main_view_time as f32;
        }
    }

    if has_target_now
        && st.target_money_20944 > 30
        && st.target_money_20944 < 40
        && host.query_car_555500() > CW_0_99
    {
        st.target_money_20944 = 0;
        st.clear_target = true;
        st.chase_action = cw_give_up(inp.state_3236);
        return;
    }

    match mode {
        3 if inp.state_3236 != 7 => st.chase_action = CopterChaseAction::Chase7,
        2 if inp.state_3236 != 10 => st.chase_action = CopterChaseAction::Chase10,
        1 if inp.state_3236 != 6 => st.chase_action = CopterChaseAction::Chase6,
        -1 => st.chase_action = cw_give_up(inp.state_3236),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Copter_FindLanding placement decision

/// Landing placement decision returned by [`copter_find_landing_decide`].
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CopterLandingAction {
    #[default]
    Stay = 0,
    PlaceOverRoad = 1,
    PlaceOnPad = 2,
}

/// Output of [`copter_find_landing_decide`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopterLandingDecision {
    pub action: CopterLandingAction,
    pub place_mat: Mat3x4,
}

#[inline]
fn cp_dist2(a: Vec3, b: Vec3) -> f64 {
    let dx = (f64::from(a.x) - f64::from(b.x)) as f32;
    let dy = (f64::from(a.y) - f64::from(b.y)) as f32;
    let dz = f64::from(a.z) - f64::from(b.z);
    f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy) + dz * dz
}

/// Evaluates whether the police helicopter is too far from its road or pad and computes
/// its placement translation matrix (`Copter_FindLanding` tail).
#[must_use]
pub fn copter_find_landing_decide(
    copter_pos: Vec3,
    road_pos: Vec3,
    pad_pos: Vec3,
    up_axis: Vec3,
) -> CopterLandingDecision {
    const ROAD_DIST2_MAX: f64 = 40_000.0; // 0x471c4000
    const PAD_DIST2_MAX: f64 = 300_000.0; // 0x48927c00

    if cp_dist2(road_pos, copter_pos) > ROAD_DIST2_MAX {
        let tx = (f64::from(up_axis.x) * 10.0 + f64::from(road_pos.x)) as f32;
        let uy = (f64::from(up_axis.y) * 10.0) as f32;
        let uz = (f64::from(up_axis.z) * 10.0) as f32;
        let t = Vec3::new(
            tx,
            (f64::from(uy) + f64::from(road_pos.y)) as f32,
            (f64::from(uz) + f64::from(road_pos.z)) as f32,
        );
        return CopterLandingDecision {
            action: CopterLandingAction::PlaceOverRoad,
            place_mat: Mat3x4::translation(t),
        };
    }

    if ge_or_unordered(cp_dist2(pad_pos, copter_pos), PAD_DIST2_MAX) {
        return CopterLandingDecision {
            action: CopterLandingAction::PlaceOnPad,
            place_mat: Mat3x4::translation(pad_pos),
        };
    }

    CopterLandingDecision {
        action: CopterLandingAction::Stay,
        place_mat: Mat3x4::IDENTITY,
    }
}

// ---------------------------------------------------------------------------
// Unit tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_touch_and_plane_circle_cover_both_branches_miss_and_diags() {
        // Circle centered at p=(0,0,0) through c=(10,0,0) (radius 10);
        // plane normal +X at x=6 -> hits (6, +-8, 0)
        let out_x = copter_circle_touch(
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::AXIS_X,
            Vec3::ZERO,
            Vec3::AXIS_Z,
            Vec3::new(10.0, 0.0, 0.0),
        );
        assert_eq!(out_x.count, 2);
        assert!(out_x.bad_radius_diag.is_none());
        assert!((out_x.at.x - 6.0).abs() < 1e-4);
        assert!((out_x.at.y.abs() - 8.0).abs() < 1e-4);
        assert!(out_x.angle > 0.0);

        // |n.y| >= |n.x| branch: plane normal +Y at y=6
        let out_y = copter_circle_touch(
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::AXIS_Y,
            Vec3::ZERO,
            Vec3::AXIS_Z,
            Vec3::new(10.0, 0.0, 0.0),
        );
        assert_eq!(out_y.count, 2);
        assert!(out_y.bad_radius_diag.is_none());
        assert!((out_y.at.y - 6.0).abs() < 1e-4);
        assert!((out_y.at.x.abs() - 8.0).abs() < 1e-4);

        // Miss: plane farther than radius
        let miss = copter_circle_touch(
            Vec3::new(20.0, 0.0, 0.0),
            Vec3::AXIS_X,
            Vec3::ZERO,
            Vec3::AXIS_Z,
            Vec3::new(10.0, 0.0, 0.0),
        );
        assert_eq!(miss.count, 0);

        // Copter_PlaneCircle: tiny radius returns 0; tilted v triggers bad_axis_diag
        let tiny_r = copter_plane_circle(
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::AXIS_X,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::AXIS_Y,
            10.0,
            Vec3::new(0.1, 0.0, 1.0),
            1e-6,
        );
        assert_eq!(tiny_r.count, 0);
        assert!(tiny_r.bad_axis_diag);

        // Helicopter at c=(10,0,0) heading +Y with d=10, r=1 -> center at p=(0,0,0), radius 10
        let pc_ok = copter_plane_circle(
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::AXIS_X,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::AXIS_Y,
            10.0,
            Vec3::AXIS_Z,
            1.0,
        );
        assert!(!pc_ok.bad_axis_diag);
        assert_eq!(pc_ok.count, 2);
        assert!((pc_ok.at.x - 6.0).abs() < 1e-4);
        assert!((pc_ok.at.y.abs() - 8.0).abs() < 1e-4);
    }

    #[test]
    fn copter_tilt_and_side_drift_cover_clamps_nan_and_overflow_diag() {
        // Normal tilt + speed-shrinking clamp
        let (t1, bank1) = copter_tilt(
            Vec3::new(0.0, 20.0, 0.0),
            -0.5,
            0.99,
            0.05,
            0.2,
            Vec3::AXIS_Y,
        );
        assert!(bank1 > 0.0);
        assert!(t1.is_finite());

        // NaN turn triggers lt_or_unordered lower clamp to -K
        let (t_nan, bank_nan) = copter_tilt(Vec3::ZERO, 0.0, 1.0, 0.0, f32::NAN, Vec3::AXIS_Y);
        assert!(bank_nan < 0.0);
        assert!(t_nan < 0.0);

        // Side drift normal convergence
        let sd = copter_side_drift(&CopterSideDriftInput {
            frame_time: 0.02,
            tilt_step_6f2c3c: 0.4,
            inv_col1: Vec3::AXIS_Y,
            vel: Vec3::new(0.0, 10.0, 0.0),
            pos: Vec3::ZERO,
            pitch_3232: 0.0,
            damp_fwd_3216: 0.95,
            damp_tilt_3228: 0.99,
            dir: Vec3::AXIS_Y,
        });
        assert!(!sd.diag.did_not_stop);
        assert!(sd.dist > 1.0);

        // Side drift 1000-step overflow diagnostic (damp_fwd = 1.0, tilt_step = 0.0)
        let sd_ov = copter_side_drift(&CopterSideDriftInput {
            frame_time: 0.02,
            tilt_step_6f2c3c: 0.0,
            inv_col1: Vec3::AXIS_Y,
            vel: Vec3::new(0.0, 10.0, 0.0),
            pos: Vec3::new(1.0, 2.0, 3.0),
            pitch_3232: 0.0,
            damp_fwd_3216: 1.0,
            damp_tilt_3228: 1.0,
            dir: Vec3::AXIS_Y,
        });
        assert!(sd_ov.diag.did_not_stop);
        assert_eq!(sd_ov.diag.pos, Vec3::new(1.0, 2.0, 3.0));
        assert!((sd_ov.diag.dt - 0.06).abs() < 1e-6);
    }

    #[test]
    fn axes_flight_step_state_lights_warning_turret_and_bullet_parity() {
        assert_eq!(core::mem::size_of::<CopterAxesState>(), 84);
        let mut axes = CopterAxesState {
            enable_yaw_3384: 1,
            enable_pitch_3388: 1,
            enable_alt_3392: 1,
            key_pitch_pos: 1,
            key_yaw_neg: 1,
            key_alt_pos: 1,
            key_alt_neg: 1, // cancels to 0
            ..Default::default()
        };
        copter_update_axes(&mut axes, 0.05, 10.0);
        assert_eq!(axes.cmd_alt_dir_3440, 0);
        assert_eq!(axes.cmd_pitch_dir_3436, 1);
        assert!(axes.cmd_pitch_3448 > 0.0 && axes.cmd_pitch_3448 <= 1.0);
        assert_eq!(axes.cmd_yaw_dir_3432, -1);
        assert_eq!(axes.cmd_yaw_3444, -1.0);

        // Flight step with braking reversal
        let mut fst = CopterFlightStepState {
            m0: Mat3x4::translation(Vec3::new(10.0, 20.0, 50.0)),
            m48: Mat3x4::translation(Vec3::new(-10.0, -20.0, -50.0)),
            vel: Vec3::new(0.0, 10.0, 0.0),
            spin: Vec3::new(0.0, 0.0, 0.1),
            f128: 0.0,
            pitch_3232: 0.0,
            braking_3488: 1,
            flag_3540: 7,
        };
        let fout = copter_flight_step(
            &CopterFlightStepInput {
                frame_time: 0.02,
                axis_y: Vec3::AXIS_Y,
                axis_z: Vec3::AXIS_Z,
                tilt_step_6f2c3c: 0.4,
                pitch_bias_67b288: 0.0,
                turn_accel_67b290: 1.0,
                max_turn_rate_67b294: 1.5,
                lift_scale_67b298: 5.0,
                max_pitch_67b2a0: f32::from_bits(0x3ec9_0fdb),
                max_roll_67b2a4: 0.5,
                damp_side_3212: 0.98,
                damp_fwd_3216: 0.99,
                damp_vert_3220: 0.99,
                damp_spin_3224: 0.95,
                damp_tilt_3228: 0.99,
                cmd_yaw_dir_3432: 1,
                cmd_yaw_3444: 0.5,
                cmd_pitch_3448: -0.5,
                cmd_alt_3452: 0.2,
            },
            &mut fst,
        );
        assert_eq!(fst.flag_3540, 0);
        assert_eq!(fout.old_pos, Vec3::new(10.0, 20.0, 50.0));
        assert!(fout.new_pos.y > fout.old_pos.y);

        // Regression test : `damp_vert_3220` must damp `vel.z`.
        let mut vst = CopterFlightStepState {
            m0: Mat3x4::translation(Vec3::new(0.0, 0.0, 30.0)),
            m48: Mat3x4::translation(Vec3::new(0.0, 0.0, 30.0)),
            vel: Vec3::new(0.0, 0.0, -10.0),
            spin: Vec3::ZERO,
            f128: 0.0,
            pitch_3232: 0.0,
            braking_3488: 0,
            flag_3540: 0,
        };
        let _ = copter_flight_step(
            &CopterFlightStepInput {
                frame_time: 0.05,
                axis_y: Vec3::AXIS_Y,
                axis_z: Vec3::AXIS_Z,
                tilt_step_6f2c3c: 0.4,
                pitch_bias_67b288: 0.0,
                turn_accel_67b290: 1.0,
                max_turn_rate_67b294: 1.5,
                lift_scale_67b298: 10.0,
                max_pitch_67b2a0: f32::from_bits(0x3ec9_0fdb),
                max_roll_67b2a4: 0.5,
                damp_side_3212: 0.9,
                damp_fwd_3216: 0.9,
                damp_vert_3220: 0.5,
                damp_spin_3224: 0.9,
                damp_tilt_3228: 0.9,
                cmd_yaw_dir_3432: 0,
                cmd_yaw_3444: 0.0,
                cmd_pitch_3448: 0.0,
                cmd_alt_3452: 0.0,
            },
            &mut vst,
        );
        assert!(
            (vst.vel.z - (-5.0)).abs() < 1e-4,
            "damp_vert_3220 must scale vel.z (-10 * 0.5 = -5), got {}",
            vst.vel.z
        );

        // SetState: leaving 10 -> 4 keeps pending_state_3240; entering 6 clears it & stamps f3280
        let mut tr = CopterStateTransition {
            state_3236: 10,
            pending_state_3240: 10,
            sub_state_3244: 1,
            stamp_3280: 0.0,
            has_aim_3464: 1,
        };
        copter_set_state(&mut tr, 4, 42.5);
        assert_eq!(tr.state_3236, 4);
        assert_eq!(tr.has_aim_3464, 0);
        assert_eq!(tr.pending_state_3240, 10);
        copter_set_state(&mut tr, 6, 55.0);
        assert_eq!(tr.pending_state_3240, 0);
        assert_eq!(tr.stamp_3280, 55.0);
        assert_eq!(tr.sub_state_3244, 0);

        // Lights: night at hour 22, uses PRE-update blink_on_3156
        let lt = copter_update_lights(22, 10.0, 8.0, 0);
        assert_eq!(lt.night_switch, 1);
        assert_eq!(lt.blink_switch, 0);
        assert_eq!(lt.next_blink_on_3156, 1);
        assert_eq!(lt.next_blink_time_3152, 10.0);

        // Warning lights + turret_fire rand consumption only on fire path
        let mut rand_calls = 0;
        let tf_wait = turret_fire(
            &TurretFireInput {
                now: 1.05,
                m0: Mat3x4::IDENTITY,
                m48: Mat3x4::IDENTITY,
                has_target: true,
                target_pos: Vec3::new(0.0, 20.0, -10.0),
                reload_left_3288: 1.0,
                reload_right_3292: 0.5,
            },
            || {
                rand_calls += 1;
                16384
            },
        );
        assert!(!tf_wait.should_fire);
        assert_eq!(tf_wait.next_firing_3284, 1);
        assert_eq!(rand_calls, 0);

        let tf_go = turret_fire(
            &TurretFireInput {
                now: 2.0,
                m0: Mat3x4::translation(Vec3::new(0.0, 0.0, 20.0)),
                m48: Mat3x4::translation(Vec3::new(0.0, 0.0, -20.0)),
                has_target: true,
                target_pos: Vec3::new(2.0, 20.0, 0.0),
                reload_left_3288: 1.5,
                reload_right_3292: 1.0,
            },
            || {
                rand_calls += 1;
                16384
            },
        );
        assert!(tf_go.should_fire);
        assert_eq!(rand_calls, 1);
        assert_eq!(tf_go.next_reload_right_3292, 2.0);
        assert_eq!(tf_go.next_reload_left_3288, 1.5);

        let uw = copter_update_warning(
            2.05,
            tf_go.next_reload_left_3288,
            tf_go.next_reload_right_3292,
            0,
        );
        assert_eq!(uw.next_flash_state_3296, 1);
        assert_eq!(uw.gun_right_sel, 1);
        assert_eq!(uw.gun_left_sel, 0);

        // Two-phase Bullet_Fly
        let b1 = bullet_hit_car_impulse(&BulletHitImpulseInput {
            from: Vec3::new(0.0, 0.0, 20.0),
            to: Vec3::new(0.0, 20.0, 0.0),
            hit_pt: Vec3::new(0.0, 10.0, 1.0),
            up_axis: Vec3::AXIS_Z,
            spread_scale_67b2b0: 1.0,
            forward_scale_67b2ac: 10.0,
            torque_scale_67b2b4: 0.1,
            car_mass: 2000.0,
            power: 2.0,
            car_vel: Vec3::new(0.0, 5.0, 0.0),
            car_ang_vel_440: Vec3::ZERO,
            car_pos_m1: Vec3::new(0.0, 10.0, 0.0),
            rand_dir: 16_000,
        });
        assert!(b1.new_vel.y > 5.0);
        let b2 = bullet_hit_car_post_vcall(&BulletHitPostVcallInput {
            hit_pt: Vec3::new(0.0, 10.0, 1.0),
            impulse_j: b1.impulse_j,
            car_vel_post: b1.new_vel,
            car_ang_vel_post: Vec3::new(0.1, 0.0, 0.0),
            car_mat1: Mat3x4::IDENTITY,
            car_mat2: Mat3x4::IDENTITY,
            ramp_val_before_hit: 0.5,
        });
        assert!(b2.damage_impulse.length() > 0.0);
        assert!(bullet_hit_car_flasher_check(10.0, 2.0, 32_767));
        assert!(!bullet_hit_car_flasher_check(0.0, 2.0, 0));
    }

    #[test]
    fn route_stack_operations_bounds_and_push_road_edge() {
        assert_eq!(core::mem::size_of::<RouteStack>(), 3004);
        let mut rs = RouteStack::default();
        assert_eq!(rs.top, -1);
        assert_eq!(rs.peek(0), 0);
        assert_eq!(rs.pop(), 0);
        // Push onto empty stack (top == -1) writes slot 0
        assert_eq!(rs.push(7), 0);
        assert_eq!(rs.peek(0), 7);

        rs.init(10, 20);
        assert_eq!(rs.top, 1);
        assert_eq!(rs.below(), -1);
        // Push edge already at top -> 0
        assert_eq!(rs.push_road_edge(10, 20), (0, false));
        // Push connected edge (20, 30) -> pushes 30 (code 4)
        assert_eq!(rs.push_road_edge(20, 30), (4, false));
        assert_eq!(rs.peek(0), 30);
        assert_eq!(rs.below(), 20);
        // Push disconnected edge (40, 50) -> pair (code 2)
        assert_eq!(rs.push_road_edge(40, 50), (2, false));
        assert_eq!(rs.flags[3], 1);
        // Drop back to (20, 30) -> code 1
        assert_eq!(rs.push_road_edge(20, 30), (1, false));
        assert_eq!(rs.top, 2);

        // Capacity guards at 998 / 999 never panic or write OOB
        rs.top = 998;
        assert_eq!(rs.push_pair(1, 2), 0);
        assert_eq!(rs.push(99), 999);
        assert_eq!(rs.push(100), 0);
        // Corrupt top and negative drop_to do not panic
        rs.top = 2000;
        assert_eq!(rs.peek(0), 0);
        assert_eq!(rs.pop(), 0);
        rs.swap_top();
        assert_eq!(rs.drop_to(-5), (0, false));
    }

    #[test]
    fn nearest_visible_warnings_frame_and_landing_parity() {
        // NearestVisible sequential fold:
        // Case 1: wanted vehicle first (dist=50), then closer non-wanted first-match (dist=10) -> non-wanted wins!
        let c1 = [
            CopterVisibleCandidate {
                pos: Vec3::new(50.0, 0.0, 0.0),
                body_flag_1204: 0,
                car_i9544: 0,
                money_20944: 25, // raw != 0 counts as wanted even in 21..=29
            },
            CopterVisibleCandidate {
                pos: Vec3::new(10.0, 0.0, 0.0),
                body_flag_1204: 1,
                car_i9544: 0,
                money_20944: 0,
            },
        ];
        let r1 = copter_nearest_visible_select(Vec3::ZERO, 1, 0, c1);
        assert_eq!(r1.best_idx, 1);
        assert!(!r1.skip_los);

        // Case 2: non-wanted first (dist=10), then far wanted (dist=600 -> d=360000 >= 250000) -> wanted wins & skips LOS!
        let c2 = [
            c1[1],
            CopterVisibleCandidate {
                pos: Vec3::new(600.0, 0.0, 0.0),
                body_flag_1204: 0,
                car_i9544: 0,
                money_20944: 1,
            },
        ];
        let r2 = copter_nearest_visible_select(Vec3::ZERO, 1, 0, c2);
        assert_eq!(r2.best_idx, 1);
        assert!(r2.skip_los);

        // Warnings: stage 1 -> 2 -> radio(0) & Chase6; stopped player front-cone -> radio(2) & GiveUp
        struct MockWarnHost {
            visible: bool,
            pc_inv: Option<Mat3x4>,
            c555: f64,
        }
        impl CopterWarningsHost for MockWarnHost {
            fn query_target_los(&mut self) -> TargetLosSample {
                TargetLosSample {
                    target_visible: self.visible,
                    target_vel_432: Vec3::ZERO,
                }
            }
            fn get_player_car_inv_mat(&mut self) -> Option<Mat3x4> {
                self.pc_inv
            }
            fn query_car_555500(&mut self) -> f64 {
                self.c555
            }
        }
        let mut wh = MockWarnHost {
            visible: true,
            pc_inv: Some(Mat3x4::IDENTITY),
            c555: 0.0,
        };
        let mut wst = CopterWarningsState {
            warn_stage_3344: 2,
            warn_time_3348: 0.0,
            stop_time_3352: 0.0,
            target_state_3276: 0,
            stamp_3280: 0.0,
            ..Default::default()
        };
        copter_warnings(
            &CopterWarningsInput {
                game_time: 10.0,
                main_view_time: 10.0,
                copter_pos: Vec3::new(0.0, 30.0, 10.0),
                copter_vel: Vec3::new(0.0, 1.0, 0.0),
                state_3236: 3,
                has_target: true,
                target_is_player: true,
                target_pos: Vec3::ZERO,
                target_vel_416: Vec3::new(0.0, 10.0, 0.0),
                target_money_20944: 1,
            },
            &mut wst,
            &mut wh,
        );
        assert_eq!(wst.radio_cmd_count, 1);
        assert_eq!(wst.radio_cmds[0], 0);
        assert_eq!(wst.target_money_20944, 2);
        assert_eq!(wst.chase_action, CopterChaseAction::Chase6);

        // Stopped target in front cone (p.y=30 > |p.x|=0, p.y>20, len=1<3) -> lost, radio(2), GiveUp
        wst.warn_stage_3344 = 3;
        copter_warnings(
            &CopterWarningsInput {
                game_time: 10.0,
                main_view_time: 10.0,
                copter_pos: Vec3::new(0.0, 30.0, 0.0),
                copter_vel: Vec3::new(0.0, 1.0, 0.0),
                state_3236: 6,
                has_target: true,
                target_is_player: true,
                target_pos: Vec3::ZERO,
                target_vel_416: Vec3::ZERO,
                target_money_20944: 2,
            },
            &mut wst,
            &mut wh,
        );
        assert!(wst.clear_target);
        assert_eq!(wst.target_money_20944, 0);
        assert_eq!(wst.radio_cmds[0], 2);
        assert_eq!(wst.chase_action, CopterChaseAction::GiveUp);

        // Copter_Frame: state 10 chase -> sub_state 0 -> 1 & turret_firing_3284
        struct MockFrameHost;
        impl CopterFrameHost for MockFrameHost {
            fn query_target_los(&mut self) -> TargetLosSample {
                TargetLosSample {
                    target_visible: true,
                    target_vel_432: Vec3::new(0.0, 5.0, 0.0),
                }
            }
            fn get_node_pos(&mut self, _idx: i16) -> Vec3 {
                Vec3::new(50.0, 50.0, 0.0)
            }
            fn acquire_target_566550(&mut self, _cur_state: i32) -> bool {
                false
            }
            fn find_nearest_aim(&mut self) -> Option<Vec3> {
                None
            }
            fn get_target_pose_vel(&mut self) -> Option<TargetPoseVel> {
                Some(TargetPoseVel {
                    mat1: Mat3x4::translation(Vec3::new(0.0, 10.0, 0.0)),
                    vel_416: Vec3::new(0.0, 5.0, 0.0),
                })
            }
        }
        let mut route = RouteStack::default();
        route.init(1, 2);
        let mut fhost = MockFrameHost;
        let mut fst = CopterFrameState {
            has_target: true,
            state_3236: 10,
            ..Default::default()
        };
        let ddiag = copter_frame(
            &CopterFrameInput {
                frame_time: 0.02,
                game_time: 5.0,
                tilt_step_6f2c3c: 0.4,
                axis_y: Vec3::AXIS_Y,
                axis_z: Vec3::AXIS_Z,
                m0: Mat3x4::IDENTITY,
                m48: Mat3x4::IDENTITY,
                vel: Vec3::new(0.0, 5.0, 0.0),
                pitch_3232: 0.0,
                damp_fwd_3216: 0.99,
                damp_tilt_3228: 0.99,
                pad_pos_3256: Vec3::ZERO,
                chase_radius_3268: 500.0,
            },
            &mut fst,
            &mut route,
            &mut fhost,
        );
        assert!(!ddiag.did_not_stop);
        assert_eq!(fst.turret_firing_3284, 1);
        assert_eq!(fst.has_aim_3464, 1);

        // Landing decision thresholds
        let ld_road = copter_find_landing_decide(
            Vec3::new(300.0, 0.0, 0.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::AXIS_Z,
        );
        assert_eq!(ld_road.action, CopterLandingAction::PlaceOverRoad);
        assert_eq!(ld_road.place_mat.m[11], 10.0);

        let ld_pad = copter_find_landing_decide(
            Vec3::new(600.0, 0.0, 0.0),
            Vec3::new(600.0, 0.0, 0.0),
            Vec3::ZERO,
            Vec3::AXIS_Z,
        );
        assert_eq!(ld_pad.action, CopterLandingAction::PlaceOnPad);

        let ld_stay = copter_find_landing_decide(
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::ZERO,
            Vec3::AXIS_Z,
        );
        assert_eq!(ld_stay.action, CopterLandingAction::Stay);
    }

    #[test]
    fn review_fixes_plane_circle_nan_neg_r_and_bad_radius_diag() {
        // NaN radius returns 0 immediately (retail x87 unordered branch).
        let pc_nan = copter_plane_circle(
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::AXIS_X,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::AXIS_Y,
            10.0,
            Vec3::AXIS_Z,
            f32::NAN,
        );
        assert_eq!(pc_nan.count, 0);
        assert!(!pc_nan.bad_axis_diag);
        assert!(pc_nan.bad_radius_diag.is_none());

        // Negative radius flips u sign and shifts circle center to opposite side.
        let pc_neg = copter_plane_circle(
            Vec3::new(14.0, 0.0, 0.0),
            Vec3::AXIS_X,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::AXIS_Y,
            10.0,
            Vec3::AXIS_Z,
            -1.0,
        );
        assert_eq!(pc_neg.count, 2);
        assert!(pc_neg.angle > 0.0);

        // Off-plane circle center triggers bad_radius_diag in copter_circle_touch
        // because at.z is forced to 0 while p.z != c.z.
        let bad = copter_circle_touch(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::AXIS_X,
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::AXIS_Z,
            Vec3::new(10.0, 0.0, 0.0),
        );
        assert_eq!(bad.count, 2);
        assert!(bad.bad_radius_diag.is_some());
    }

    #[test]
    fn review_fixes_route_stack_drop_to_pop_and_push_edge_cases() {
        // drop_to hitting a flags[i] != 0 slot sets drop_fatal and increments top.
        let mut rs = RouteStack::default();
        rs.init(10, 20);
        assert_eq!(rs.push_pair(30, 40), 3); // items=[10,20,30,40], flags=[1,0,1,0], top=3
        let (val, fatal) = rs.drop_to(1); // lands on index 2 where flags[2] == 1
        assert!(fatal);
        assert_eq!(rs.top, 3);
        assert_eq!(val, 40);

        // drop_to at top == 999 with flags[999] != 0 does not overflow capacity.
        rs.top = 999;
        rs.flags[999] = 1;
        rs.items[999] = 777;
        let (v999, f999) = rs.drop_to(0);
        assert!(f999);
        assert_eq!(rs.top, 999);
        assert_eq!(v999, 777);

        // pop bottom-pair protection (top == 2 && flags[1] != 0) vs mid-stack pair pop.
        let mut rs2 = RouteStack::default();
        rs2.items[0] = 1;
        rs2.items[1] = 2;
        rs2.items[2] = 3;
        rs2.flags[1] = 1;
        rs2.top = 2;
        assert_eq!(rs2.pop(), 3); // protected: top stays 2
        assert_eq!(rs2.top, 2);

        let mut rs3 = RouteStack::default();
        rs3.init(10, 20);
        assert_eq!(rs3.push_pair(30, 40), 3); // flags[2] = 1
        assert_eq!(rs3.pop(), 20); // pops both 40 and 30 -> top == 1
        assert_eq!(rs3.top, 1);

        // push_road_edge: swap_top path when flags[top - 1] != 0 and edge touches y but not x.
        let mut rs4 = RouteStack::default();
        rs4.init(10, 20);
        assert_eq!(rs4.push_pair(30, 40), 3); // top=3, x=40, y=30, flags[2]=1
        let (rc, df) = rs4.push_road_edge(30, 50);
        assert_eq!(rc, 4);
        assert!(!df);
        assert_eq!(rs4.peek(0), 50);
        assert_eq!(rs4.peek(1), 30);

        // push_road_edge: -3 full when pushing disjoint pair at capacity 998.
        let mut rs5 = RouteStack {
            top: 998,
            ..Default::default()
        };
        rs5.items[997] = 1;
        rs5.items[998] = 2;
        let (rc_full, _) = rs5.push_road_edge(10, 20);
        assert_eq!(rc_full, -3);

        // push_road_edge: -4 fatal when pushing single node at capacity 999.
        let mut rs6 = RouteStack {
            top: 999,
            ..Default::default()
        };
        rs6.items[998] = 1;
        rs6.items[999] = 2;
        let (rc_fatal, _) = rs6.push_road_edge(2, 3);
        assert_eq!(rc_fatal, -4);
    }

    #[test]
    fn review_fixes_copter_frame_all_states_target_sync_and_nan() {
        struct RecordingHost {
            visible: bool,
            vel_432: Vec3,
            acquired_states: Vec<i32>,
            acquire_returns: bool,
            nearest_aim: Option<Vec3>,
            target_pose: Option<TargetPoseVel>,
        }
        impl CopterFrameHost for RecordingHost {
            fn query_target_los(&mut self) -> TargetLosSample {
                TargetLosSample {
                    target_visible: self.visible,
                    target_vel_432: self.vel_432,
                }
            }
            fn get_node_pos(&mut self, idx: i16) -> Vec3 {
                Vec3::new(f32::from(idx) * 10.0, 0.0, 0.0)
            }
            fn acquire_target_566550(&mut self, cur_state: i32) -> bool {
                self.acquired_states.push(cur_state);
                self.acquire_returns
            }
            fn find_nearest_aim(&mut self) -> Option<Vec3> {
                self.nearest_aim
            }
            fn get_target_pose_vel(&mut self) -> Option<TargetPoseVel> {
                self.target_pose
            }
        }

        let base_in = CopterFrameInput {
            frame_time: 0.025,
            game_time: 100.0,
            tilt_step_6f2c3c: 0.25,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
            m0: Mat3x4::IDENTITY,
            m48: Mat3x4::IDENTITY,
            vel: Vec3::new(0.0, 4.0, 0.0),
            pitch_3232: 0.0,
            damp_fwd_3216: 0.92,
            damp_tilt_3228: 0.95,
            pad_pos_3256: Vec3::ZERO,
            chase_radius_3268: 500.0,
        };

        // Finding 1 regression: state 5/6/7 with !has_target drops to 3 and passes cur_state == 3
        // to acquire_target_566550 (so C++ Copter_566550 does not early-return on stale state 5/6).
        for lost_state in [5, 6, 7] {
            let mut route = RouteStack::default();
            route.init(1, 2);
            let mut host = RecordingHost {
                visible: true,
                vel_432: Vec3::ZERO,
                acquired_states: Vec::new(),
                acquire_returns: true,
                nearest_aim: Some(Vec3::new(3.0, 4.0, 5.0)),
                target_pose: None,
            };
            let mut st = CopterFrameState {
                has_target: false,
                state_3236: lost_state,
                pending_state_3240: 6,
                ..Default::default()
            };
            let _ = copter_frame(&base_in, &mut st, &mut route, &mut host);
            assert_eq!(host.acquired_states, vec![3]);
            assert!(st.has_target);
            // Leaving state 6 preserves pending_state_3240 (wasLand && !isLand), so trailing
            // resume restores state 6; leaving 5 or 7 clears pending_state_3240 and stays in 3.
            if lost_state == 6 {
                assert_eq!(st.state_3236, 6);
            } else {
                assert_eq!(st.state_3236, 3);
            }
            assert_eq!(st.pending_state_3240, 0);
        }

        // State 1/2 hover updates axes and target_alt_dm_3460.
        let mut route = RouteStack::default();
        route.init(1, 2);
        let mut host = RecordingHost {
            visible: true,
            vel_432: Vec3::ZERO,
            acquired_states: Vec::new(),
            acquire_returns: false,
            nearest_aim: None,
            target_pose: None,
        };
        let mut st1 = CopterFrameState {
            state_3236: 1,
            target_alt_dm_3460: 100,
            axes: CopterAxesState {
                key_alt_neg: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let _ = copter_frame(&base_in, &mut st1, &mut route, &mut host);
        assert!(st1.target_alt_dm_3460 > 100);
        assert_eq!(st1.axes.cmd_alt_dir_3440, 0);
        assert_eq!(st1.axes.cmd_alt_3452, 0.0);

        // State 4 arrival transitions to state 3 and passes cur_state == 3 to acquire_target_566550.
        let mut st4 = CopterFrameState {
            state_3236: 4,
            ..Default::default()
        };
        host.acquired_states.clear();
        let _ = copter_frame(&base_in, &mut st4, &mut route, &mut host);
        assert_eq!(st4.state_3236, 3);
        assert_eq!(host.acquired_states, vec![3]);

        // State 11 arrival invokes climb state (sets aim) and passes cur_state == 11.
        let mut st11 = CopterFrameState {
            state_3236: 11,
            ..Default::default()
        };
        host.acquired_states.clear();
        host.nearest_aim = Some(Vec3::new(9.0, 8.0, 7.0));
        let _ = copter_frame(&base_in, &mut st11, &mut route, &mut host);
        assert_eq!(st11.state_3236, 11);
        assert_eq!(st11.has_aim_3464, 1);
        assert_eq!(st11.aim_3468, Vec3::new(9.0, 8.0, 7.0));
        assert_eq!(host.acquired_states, vec![11]);

        // Chase radius give-up in state 6 clears target and switches to state 11.
        let mut far_in = base_in;
        far_in.m0 = Mat3x4::translation(Vec3::new(1000.0, 0.0, 0.0));
        let mut st_giveup = CopterFrameState {
            has_target: true,
            state_3236: 6,
            ..Default::default()
        };
        let _ = copter_frame(&far_in, &mut st_giveup, &mut route, &mut host);
        assert!(st_giveup.clear_target);
        assert_eq!(st_giveup.state_3236, 11);

        // State 6 & 7: near (dist < 15 -> cs_lean) vs far (dist >= 15 -> approach pitch).
        host.target_pose = Some(TargetPoseVel {
            mat1: Mat3x4::translation(Vec3::new(0.0, -25.0, 0.0)), // P1 = -25 + 30 = +5 -> dist = 5 < 15
            vel_416: Vec3::new(0.0, 5.0, 0.0),
        });
        let mut st6_near = CopterFrameState {
            has_target: true,
            state_3236: 6,
            ..Default::default()
        };
        let _ = copter_frame(&base_in, &mut st6_near, &mut route, &mut host);
        assert_eq!(st6_near.axes.cmd_pitch_dir_3436, -1); // negative lean against positive q

        host.target_pose = Some(TargetPoseVel {
            mat1: Mat3x4::translation(Vec3::new(0.0, 40.0, 0.0)), // P1 = 70 -> dist = 70 >= 15
            vel_416: Vec3::new(0.0, 5.0, 0.0),
        });
        let mut st7_far = CopterFrameState {
            has_target: true,
            state_3236: 7,
            ..Default::default()
        };
        let _ = copter_frame(&base_in, &mut st7_far, &mut route, &mut host);
        assert_eq!(st7_far.axes.cmd_pitch_dir_3436, 1);
        assert!(st7_far.axes.cmd_pitch_3448 > 0.0);

        // State 10: sub_state 1 resets to 0 when dist > k, and turret_firing clears when x1 > x2 * 0.707.
        host.target_pose = Some(TargetPoseVel {
            mat1: Mat3x4::translation(Vec3::new(50.0, 10.0, 0.0)),
            vel_416: Vec3::new(0.0, 5.0, 0.0),
        });
        let mut st10_reset = CopterFrameState {
            has_target: true,
            state_3236: 10,
            sub_state_3244: 1,
            turret_firing_3284: 1,
            ..Default::default()
        };
        let _ = copter_frame(&base_in, &mut st10_reset, &mut route, &mut host);
        assert_eq!(st10_reset.sub_state_3244, 0);
        assert_eq!(st10_reset.turret_firing_3284, 0);

        // Finding 2 regression: state 10 NaN dist falls through sub == 0 into sub == 1.
        host.target_pose = Some(TargetPoseVel {
            mat1: Mat3x4::translation(Vec3::new(f32::NAN, 10.0, 0.0)),
            vel_416: Vec3::new(0.0, 5.0, 0.0),
        });
        let mut st10_nan = CopterFrameState {
            has_target: true,
            state_3236: 10,
            sub_state_3244: 0,
            ..Default::default()
        };
        let _ = copter_frame(&base_in, &mut st10_nan, &mut route, &mut host);
        assert_eq!(st10_nan.sub_state_3244, 1);

        // TargetState timeouts: <= 1s cached, > 60s -> 1, > (b+a)*0.2+25 -> 2.
        let mut ts = 7;
        let mut stamp = 99.5f32;
        assert_eq!(
            copter_target_state(true, 100.0, Vec3::ZERO, &mut ts, &mut stamp, || {
                panic!("LOS must not be called when td <= 1.0")
            }),
            7
        );
        stamp = 30.0;
        assert_eq!(
            copter_target_state(true, 100.0, Vec3::ZERO, &mut ts, &mut stamp, || {
                TargetLosSample {
                    target_visible: false,
                    target_vel_432: Vec3::ZERO,
                }
            }),
            1
        );
        stamp = 70.0; // td = 30 > (0+0)*0.2 + 25 = 25 -> 2
        assert_eq!(
            copter_target_state(true, 100.0, Vec3::ZERO, &mut ts, &mut stamp, || {
                TargetLosSample {
                    target_visible: false,
                    target_vel_432: Vec3::ZERO,
                }
            }),
            2
        );
    }

    #[test]
    fn review_fixes_copter_warnings_all_stages_and_car_state_bands() {
        struct MockWarn {
            visible: bool,
            pc_inv: Option<Mat3x4>,
            c555: f64,
        }
        impl CopterWarningsHost for MockWarn {
            fn query_target_los(&mut self) -> TargetLosSample {
                TargetLosSample {
                    target_visible: self.visible,
                    target_vel_432: Vec3::ZERO,
                }
            }
            fn get_player_car_inv_mat(&mut self) -> Option<Mat3x4> {
                self.pc_inv
            }
            fn query_car_555500(&mut self) -> f64 {
                self.c555
            }
        }
        let mut host = MockWarn {
            visible: true,
            pc_inv: Some(Mat3x4::IDENTITY),
            c555: 0.995,
        };

        // money20944 in 21..=29 -> car_state_20944 == 0 -> give up, raw money preserved.
        let mut st = CopterWarningsState {
            warn_stage_3344: 3,
            ..Default::default()
        };
        copter_warnings(
            &CopterWarningsInput {
                game_time: 10.0,
                main_view_time: 10.0,
                copter_pos: Vec3::ZERO,
                copter_vel: Vec3::ZERO,
                state_3236: 6,
                has_target: true,
                target_is_player: true,
                target_pos: Vec3::ZERO,
                target_vel_416: Vec3::new(0.0, 10.0, 0.0),
                target_money_20944: 25,
            },
            &mut st,
            &mut host,
        );
        assert_eq!(st.warn_stage_3344, 0);
        assert_eq!(st.target_money_20944, 25);
        assert_eq!(st.chase_action, CopterChaseAction::GiveUp);

        // money20944 in 31..=39 with Car_555500 > 0.99 -> clears money & target, gives up.
        st = CopterWarningsState {
            warn_stage_3344: 2,
            ..Default::default()
        };
        copter_warnings(
            &CopterWarningsInput {
                game_time: 10.0,
                main_view_time: 10.0,
                copter_pos: Vec3::ZERO,
                copter_vel: Vec3::ZERO,
                state_3236: 10,
                has_target: true,
                target_is_player: false,
                target_pos: Vec3::new(100.0, 0.0, 0.0),
                target_vel_416: Vec3::new(0.0, 10.0, 0.0),
                target_money_20944: 35,
            },
            &mut st,
            &mut host,
        );
        assert!(st.clear_target);
        assert_eq!(st.target_money_20944, 0);
        assert_eq!(st.chase_action, CopterChaseAction::GiveUp);

        // Stage 3 -> radio(1) after 10s, stage 4 -> silent warn after 20s, stage 5 -> Chase10.
        host.c555 = 0.0;
        st = CopterWarningsState {
            warn_stage_3344: 3,
            warn_time_3348: 10.0,
            stop_time_3352: 5.0,
            ..Default::default()
        };
        copter_warnings(
            &CopterWarningsInput {
                game_time: 25.0,
                main_view_time: 50.0,
                copter_pos: Vec3::ZERO,
                copter_vel: Vec3::ZERO,
                state_3236: 3,
                has_target: true,
                target_is_player: true,
                target_pos: Vec3::new(100.0, 0.0, 0.0),
                target_vel_416: Vec3::new(0.0, 10.0, 0.0),
                target_money_20944: 2,
            },
            &mut st,
            &mut host,
        );
        assert_eq!(st.target_money_20944, 3);
        assert_eq!(st.radio_cmd_count, 1);
        assert_eq!(st.radio_cmds[0], 1);
        assert_eq!(st.stop_time_3352, 50.0); // moving target stamps main_view_time

        // Stopped target NOT lost (behind player, far enough > 15m, recent stop_time) -> stage 6 & Chase7.
        st.warn_stage_3344 = 4;
        st.stop_time_3352 = 49.5;
        copter_warnings(
            &CopterWarningsInput {
                game_time: 25.0,
                main_view_time: 50.0,
                copter_pos: Vec3::new(0.0, -30.0, 0.0), // behind player (p.y < 0), len=30 >= 15
                copter_vel: Vec3::new(0.0, 10.0, 0.0),
                state_3236: 6,
                has_target: true,
                target_is_player: true,
                target_pos: Vec3::ZERO,
                target_vel_416: Vec3::ZERO,
                target_money_20944: 3,
            },
            &mut st,
            &mut host,
        );
        assert!(!st.clear_target);
        assert_eq!(st.warn_stage_3344, 6);
        assert_eq!(st.chase_action, CopterChaseAction::Chase7);

        // Stage 5 (r == 4) -> Chase10.
        st = CopterWarningsState {
            warn_stage_3344: 4,
            ..Default::default()
        };
        copter_warnings(
            &CopterWarningsInput {
                game_time: 60.0,
                main_view_time: 60.0,
                copter_pos: Vec3::ZERO,
                copter_vel: Vec3::ZERO,
                state_3236: 6,
                has_target: true,
                target_is_player: false,
                target_pos: Vec3::new(100.0, 0.0, 0.0),
                target_vel_416: Vec3::new(0.0, 10.0, 0.0),
                target_money_20944: 4,
            },
            &mut st,
            &mut host,
        );
        assert_eq!(st.warn_stage_3344, 5);
        assert_eq!(st.chase_action, CopterChaseAction::Chase10);
    }
}
