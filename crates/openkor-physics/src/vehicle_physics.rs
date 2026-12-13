//! Pure-Rust vehicle physics core: control ramps, tyre curves, suspension load
//! distribution, chassis/wheel kinematics, drive/tyre/contact forces, velocity
//! change limiting, wheel frame spin, and pedal/steering control.
//!
//! 1:1 original parity for `src/truck/vehicle_physics.cpp`
//! using strictly `openkor-math` (`#![forbid(unsafe_code)]`, no `openkor-world` dep).

use openkor_math::{Mat3x4, Vec3};

pub use crate::chassis_step::*;
use crate::{eq_or_unordered, ge_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered};

/// Maximum wheel slots supported on a vehicle (`0..8`).
pub const MAX_WHEELS: usize = 8;

/// Number of range slots in [`ControlRamp`].
pub const CONTROL_RAMP_SLOTS: usize = 3;

const LINE_EPS: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
const NEG_PI_RETAIL: f64 = f64::from_bits(0xc009_21fb_4d12_d84a);
const PI_RETAIL: f64 = f64::from_bits(0x4009_21fb_4d12_d84a);
const TWO_PI_RETAIL: f64 = f64::from_bits(0x4019_21fb_4d12_d84a);

const GRAVITY_9_8: f32 = f32::from_bits(0x411c_cccd); // 9.8f
const HUB_DROP_0_4: f32 = f32::from_bits(0x3ecc_cccd); // 0.4f
const HITCH_Z_OFFSET: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd); // 0.9

const TG_5_0: f64 = f64::from_bits(0x4014_0000_0000_0000);
const TG_0_2: f64 = f64::from_bits(0x3fc9_9999_9999_999a);
const TG_7_0: f32 = f32::from_bits(0x40e0_0000);
const TG_6_0: f32 = f32::from_bits(0x40c0_0000);
const TG_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
const TG_3_333: f64 = f64::from_bits(0x400a_aaaa_aaaa_aaab);
const TG_0_1_HI: f64 = f64::from_bits(0x3fb9_9999_a000_0000);
const TG_2_0: f32 = f32::from_bits(0x4000_0000);
const TG_3_0: f32 = f32::from_bits(0x4040_0000);

const TF_SLIP_THRESH: f64 = f64::from_bits(0x3fd0_a3d7_0a3d_70a4); // 0.26
const TF_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01

const WG_EPS: f64 = f64::from_bits(0x3f50_624d_e000_0000); // ~0.001

const VL_NEG_9_0: f32 = f32::from_bits(0xc110_0000); // -9.0f
const VL_NEG_1_4: f64 = f64::from_bits(0xbff6_6666_6666_6666); // -1.4
const VL_NEG_1_0: f64 = f64::from_bits(0xbff0_0000_0000_0000); // -1.0

const WV_8PI: f64 = f64::from_bits(0x4039_21fb_5444_2eea); // 8*pi
const WV_8PI_F32: f32 = f32::from_bits(1_103_695_835); // 0x41c9_0fdb
const WV_0_9: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd);
const WV_10_0: f64 = f64::from_bits(0x4024_0000_0000_0000);
const WV_5_0: f64 = f64::from_bits(0x4014_0000_0000_0000);
const WV_NEG_5_0: f32 = f32::from_bits(0xc0a0_0000);

const PD_0_05: f64 = f64::from_bits(0x3fa9_9999_9999_999a);
const PD_0_95: f64 = f64::from_bits(0x3fee_6666_6666_6666);
const PD_0_99: f64 = f64::from_bits(0x3fef_ae14_7ae1_47ae);
const PD_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);
const PD_10_0: f64 = f64::from_bits(0x4024_0000_0000_0000);
const PD_0_2: f64 = f64::from_bits(0x3fc9_9999_9999_999a);
const PD_0_5: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
const PD_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
const PD_0_25: f64 = f64::from_bits(0x3fd0_0000_0000_0000);
const PD_1_5: f64 = f64::from_bits(0x3ff8_0000_0000_0000);
const PD_1_0: f64 = f64::from_bits(0x3ff0_0000_0000_0000);
const PD_20_0: f64 = f64::from_bits(0x4034_0000_0000_0000);
const PD_20_0_F32: f32 = f32::from_bits(0x41a0_0000);
const PD_DEFAULT_SCALE: f32 = f32::from_bits(1_059_648_963); // 0.66f

#[inline]
pub(crate) fn clamp_wheels(n: i32) -> usize {
    if n <= 0 {
        0
    } else {
        (n as usize).min(MAX_WHEELS)
    }
}

/// Self-contained `Vec3_RejectFrom` (`c - b * dot(b, c - a)`), matching `world.cpp`.
#[inline]
pub(crate) fn vec3_reject_from(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let d = b.dot(c - a);
    c - b.scale(d as f32)
}

/// Self-contained `Line_Project` matching `src/truck/world.cpp` bit-for-bit.
#[inline]
pub(crate) fn line_project(p2: Vec3, n: Vec3, p4: Vec3, p5: Vec3) -> Vec3 {
    let d = p5 - p4;
    let len = d.length() as f32;
    if lt_or_unordered(f64::from(len), LINE_EPS) {
        return vec3_reject_from(p2, n, p4);
    }
    let dir = d / len;
    let x = n.dot(p2 - p4);
    let r = x / n.dot(dir);
    p4 + dir.scale(r as f32)
}

/// Self-contained `Angle_F2Pi` matching `src/truck/world.cpp` bit-for-bit.
/// Returns `None` if `x` is `NaN` or outside `[-1000.0, 1000.0]`.
#[inline]
pub(crate) fn angle_f2pi(mut x: f32) -> Option<f32> {
    const LIM: f32 = 1000.0;
    const NLIM: f32 = -1000.0;
    let nx = -x;
    if !((NLIM..=LIM).contains(&x) && (NLIM..=LIM).contains(&nx)) {
        return None;
    }
    if x < 0.0 {
        while f64::from(x) < NEG_PI_RETAIL {
            x = (f64::from(x) + TWO_PI_RETAIL) as f32;
        }
    } else {
        while f64::from(x) > PI_RETAIL {
            x = (f64::from(x) - TWO_PI_RETAIL) as f32;
        }
    }
    Some(x)
}

// ---------------------------------------------------------------------------
// ControlRamp (52-byte POD matching CabRamp52)

/// Exact 52-byte POD matching `CabRamp52` in `src/truck/truck_entities.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlRamp {
    pub lo: [f32; CONTROL_RAMP_SLOTS],
    pub hi: [f32; CONTROL_RAMP_SLOTS],
    pub rate: [f32; CONTROL_RAMP_SLOTS],
    pub pos: f32,
    pub range: i32,
    pub count: i32,
    pub flags_48: i32,
}

impl Default for ControlRamp {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ControlRamp {
    /// Constructs a default `ControlRamp` (`Ramp_Construct`).
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            lo: [0.0; CONTROL_RAMP_SLOTS],
            hi: [1.0; CONTROL_RAMP_SLOTS],
            rate: [1.0; CONTROL_RAMP_SLOTS],
            pos: 1.0,
            range: 0,
            count: 0,
            flags_48: 0,
        }
    }

    #[inline]
    fn active_idx(&self) -> usize {
        if (0..CONTROL_RAMP_SLOTS as i32).contains(&self.range) {
            self.range as usize
        } else {
            0
        }
    }

    /// Configures range slot `i` (`0..3`) when `i <= count` (`Ramp_SetRange`).
    #[inline]
    pub fn set_range(&mut self, i: i32, lo: f32, hi: f32, time: f32) {
        if !(0..CONTROL_RAMP_SLOTS as i32).contains(&i) {
            return;
        }
        if i > self.count {
            return;
        }
        if i == self.count {
            self.count = i + 1;
        }
        let idx = i as usize;
        self.lo[idx] = lo;
        self.hi[idx] = hi;
        if eq_or_unordered(time, 0.0) {
            self.rate[idx] = 0.0;
        } else {
            self.rate[idx] = (1.0_f64 / f64::from(time)) as f32;
        }
    }

    /// Evaluates the interpolated ramp value (`Ramp_Value`).
    #[must_use]
    #[inline]
    pub fn value(&self) -> f64 {
        let i = self.active_idx();
        (f64::from(self.hi[i]) - f64::from(self.lo[i])) * f64::from(self.pos)
            + f64::from(self.lo[i])
    }

    /// Clamps `v` into the active `[lo, hi]` (rising or falling) range and updates `pos`
    /// (`Ramp_SetValue`).
    #[inline]
    pub fn set_value(&mut self, v: f32) {
        let i = self.active_idx();
        let lo = self.lo[i];
        let hi = self.hi[i];
        let mut x = f64::from(v);
        if lt_or_unordered(lo, hi) {
            if lt_or_unordered(x, f64::from(lo)) {
                x = f64::from(lo);
            }
            if x > f64::from(hi) {
                x = f64::from(hi);
            }
        } else {
            if x > f64::from(lo) {
                x = f64::from(lo);
            }
            if lt_or_unordered(x, f64::from(hi)) {
                x = f64::from(hi);
            }
        }
        let d = f64::from(hi) - f64::from(lo);
        if eq_or_unordered(d, 0.0) {
            self.pos = 1.0;
        } else {
            self.pos = ((x - f64::from(lo)) / d) as f32;
        }
    }

    /// Returns the upper bound `hi[range]` (`Ramp_High`).
    #[must_use]
    #[inline]
    pub fn high(&self) -> f32 {
        self.hi[self.active_idx()]
    }

    /// Returns normalized position `pos` (`Ramp_Position`).
    #[must_use]
    #[inline]
    pub const fn position(&self) -> f32 {
        self.pos
    }

    /// Sets normalized position clamped to `[0, 1]` (`Ramp_SetPosition`).
    #[inline]
    pub fn set_position(&mut self, p: f32) {
        if lt_or_unordered(p, 0.0) {
            self.pos = 0.0;
        } else if p > 1.0 {
            self.pos = 1.0;
        } else {
            self.pos = p;
        }
    }

    #[inline]
    fn clamp_position(&mut self, x: f64) {
        self.pos = x as f32;
        if x > 1.0 {
            self.pos = 1.0;
        }
        if lt_or_unordered(self.pos, 0.0) {
            self.pos = 0.0;
        }
    }

    /// Steps `pos` down by `dt * rate[range]` clamped to `[0, 1]` (`Ramp_Down`).
    #[inline]
    pub fn down(&mut self, dt: f32) {
        let i = self.active_idx();
        let x = f64::from(self.pos) - f64::from(dt) * f64::from(self.rate[i]);
        self.clamp_position(x);
    }

    /// Sets `pos` to `1.0 - dt * rate[range]` clamped to `[0, 1]` (`Ramp_FromTop`).
    #[inline]
    pub fn from_top(&mut self, dt: f32) {
        let i = self.active_idx();
        let x = 1.0_f64 - f64::from(dt) * f64::from(self.rate[i]);
        self.clamp_position(x);
    }
}

// ---------------------------------------------------------------------------
// Internal tyre grip curve (Tyre_Grip)

/// Parameters for `tyre_grip` curves `0..=4` (globals `67442c..674440`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TyreGripParams {
    pub c0: f32, // 67442c
    pub c1: f32, // 674430
    pub c2: f32, // 674434
    pub c3: f32, // 674438
    pub c4: f32, // 67443c
    pub c5: f32, // 674440
}

impl Default for TyreGripParams {
    fn default() -> Self {
        Self {
            c0: 0.0,
            c1: 0.0,
            c2: 0.0,
            c3: 1.0,
            c4: 0.0,
            c5: 0.0,
        }
    }
}

/// Evaluates tyre grip curve `kind` (`0..=7`) (`Tyre_Grip`).
#[must_use]
pub fn tyre_grip(kind: i32, a: f32, b: f32, params: &TyreGripParams) -> f64 {
    if kind == 7 {
        let x = f64::from(a).abs();
        let q = TG_5_0 / (f64::from(b).abs() + TG_5_0);
        let d = q * q * TG_0_2 + x;
        return x * x / (d * d) * f64::from(TG_7_0) / (x + f64::from(TG_6_0));
    }
    if kind == 5 {
        let x = f64::from(a).abs();
        let u = (x - TG_0_1) * TG_3_333;
        let v = x + TG_0_1;
        let g = (-(u * u)).exp() * x * TG_0_1_HI / v;
        return (g + x * x / ((x + f64::from(TG_2_0)) * v * v)) * f64::from(TG_3_0);
    }
    let s = f64::from(a).sin().abs();
    match kind {
        0 => (1.0 - s) * f64::from(params.c0) * s + s,
        1 => (f64::from(params.c2) + s) * (1.0 - s) * f64::from(params.c1) + s,
        2 => (1.0 - f64::from(params.c2)) * s + f64::from(params.c2),
        3 => {
            if s > f64::from(params.c3) {
                1.0
            } else {
                s / f64::from(params.c3) * (1.0 - f64::from(params.c4)) + f64::from(params.c4)
            }
        }
        4 => {
            let v = if s > f64::from(params.c3) {
                1.0
            } else {
                s / f64::from(params.c3) * (1.0 - f64::from(params.c4)) + f64::from(params.c4)
            };
            s * f64::from(params.c5) + v
        }
        6 => {
            if s > TG_0_1 {
                1.0
            } else {
                0.0
            }
        }
        _ => 1.0,
    }
}

// ---------------------------------------------------------------------------
// Suspension load ratios & mass/load setup

fn wheels_ratios_3(hubs: &[Vec3; MAX_WHEELS], out: &mut [f32; MAX_WHEELS]) {
    let a = f64::from(hubs[0].y);
    let b = f64::from(hubs[2].y);
    let x = b / (b - a) * 0.5;
    out[0] = x as f32;
    out[1] = x as f32;
    out[2] = (a / (a - b)) as f32;
}

fn wheels_ratios_4(hubs: &[Vec3; MAX_WHEELS], out: &mut [f32; MAX_WHEELS]) {
    let a = f64::from(hubs[0].y);
    let b = f64::from(hubs[2].y);
    let x = b / (b - a) * 0.5;
    out[0] = x as f32;
    out[1] = x as f32;
    let y = a / (a - b) * 0.5;
    out[3] = y as f32;
    out[2] = y as f32;
}

fn wheels_ratios_5(hubs: &[Vec3; MAX_WHEELS], out: &mut [f32; MAX_WHEELS]) {
    let c = f64::from(hubs[4].y);
    let s = (f64::from(hubs[2].y) + f64::from(hubs[0].y)) as f32;
    let k = 1.0 / (f64::from(s) - (c + c));
    let kf = k as f32;
    let v = -(k * c) * 0.5;
    out[0] = v as f32;
    out[1] = v as f32;
    out[2] = v as f32;
    out[3] = v as f32;
    out[4] = (f64::from(s) * f64::from(kf)) as f32;
}

fn wheels_ratios_6(hubs: &[Vec3; MAX_WHEELS], out: &mut [f32; MAX_WHEELS]) {
    let a = f64::from(hubs[0].y);
    let s = (f64::from(hubs[4].y) + f64::from(hubs[2].y)) as f32;
    let k = 1.0 / (f64::from(s) - (a + a));
    let kf = k as f32;
    let m = -(k * a);
    let h = f64::from(s) * f64::from(kf) * 0.5;
    out[0] = h as f32;
    out[1] = h as f32;
    let v = m * 0.5;
    out[2] = v as f32;
    out[3] = v as f32;
    out[4] = v as f32;
    out[5] = v as f32;
}

fn weights_by_moments(
    p: Vec3,
    contacts: &[Vec3; MAX_WHEELS],
    n: usize,
    out: &mut [f32; MAX_WHEELS],
) {
    let mut len = [0.0_f32; MAX_WHEELS];
    let mut w = [0.0_f32; MAX_WHEELS];
    for i in 0..n {
        let q = contacts[i];
        let c = Vec3::new(
            (f64::from(p.y) * f64::from(q.z) - f64::from(p.z) * f64::from(q.y)) as f32,
            (f64::from(p.z) * f64::from(q.x) - f64::from(p.x) * f64::from(q.z)) as f32,
            (f64::from(p.x) * f64::from(q.y) - f64::from(p.y) * f64::from(q.x)) as f32,
        );
        len[i] = c.length() as f32;
    }
    let mut s = 0.0_f64;
    for (i, wi) in w.iter_mut().enumerate().take(n) {
        *wi = 1.0;
        for (j, &lj) in len.iter().enumerate().take(n) {
            let fac = if j == i { 1.0 } else { f64::from(lj) };
            *wi = (fac * f64::from(*wi)) as f32;
        }
        s += f64::from(*wi);
    }
    let inv = (1.0 / s) as f32;
    for i in 0..n {
        out[i] = (f64::from(inv) * f64::from(w[i])) as f32;
    }
}

/// Computes wheel load shares (`Wheels_LoadShares`). Returns `Err(wheel_count)` when
/// `wheel_count` is `0`, `1`, or `2` so the host can format the retail fatal message.
pub fn wheels_load_shares(
    wheel_count: i32,
    axis_z: Vec3,
    inv_frame: &Mat3x4,
    hubs: &[Vec3; MAX_WHEELS],
    contacts: &[Vec3; MAX_WHEELS],
) -> Result<[f32; MAX_WHEELS], i32> {
    if (0..=2).contains(&wheel_count) {
        return Err(wheel_count);
    }
    let gx = -f64::from(axis_z.x);
    let gy = -f64::from(axis_z.y);
    let gz = -f64::from(axis_z.z);
    let m = &inv_frame.m;
    let v = Vec3::new(
        (gz * f64::from(m[6]) + gy * f64::from(m[3]) + gx * f64::from(m[0])) as f32,
        (gz * f64::from(m[7]) + gy * f64::from(m[4]) + gx * f64::from(m[1])) as f32,
        (gz * f64::from(m[8]) + gy * f64::from(m[5]) + gx * f64::from(m[2])) as f32,
    );
    let mut out = [0.0_f32; MAX_WHEELS];
    match wheel_count {
        3 => wheels_ratios_3(hubs, &mut out),
        4 => wheels_ratios_4(hubs, &mut out),
        5 => wheels_ratios_5(hubs, &mut out),
        6 => wheels_ratios_6(hubs, &mut out),
        _ => {
            let n = clamp_wheels(wheel_count);
            weights_by_moments(v, contacts, n, &mut out);
        }
    }
    Ok(out)
}

/// Inputs for [`body_set_load`].
#[derive(Debug, Clone, Copy)]
pub struct BodySetLoadInput {
    pub wheel_count: i32,
    pub load: f32,
    pub mass: f32,
    pub axis_z: Vec3,
    pub spring_scale_674414: f32,
    pub inv_frame: Mat3x4,
    pub hubs: [Vec3; MAX_WHEELS],
    pub contacts: [Vec3; MAX_WHEELS],
    pub spring_rest_8060: [f32; MAX_WHEELS],
    pub spring_len_8092: [f32; MAX_WHEELS],
}

/// Outputs for [`body_set_load`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySetLoadOutput {
    pub shares_9808: [f32; MAX_WHEELS],
    pub load_10120: f32,
    pub weight_3156: Vec3,
    pub stiffness_8124: [f32; MAX_WHEELS],
    pub rest_load_7484: [f32; MAX_WHEELS],
    pub drive_load_7320: [f32; MAX_WHEELS],
}

/// Computes static wheel loads and spring stiffness under trailer `load` (`Body_SetLoad`).
pub fn body_set_load(inp: &BodySetLoadInput) -> Result<BodySetLoadOutput, i32> {
    let shares = wheels_load_shares(
        inp.wheel_count,
        inp.axis_z,
        &inp.inv_frame,
        &inp.hubs,
        &inp.contacts,
    )?;
    let m = inp.mass;
    let gy = -inp.axis_z.y;
    let gz = -inp.axis_z.z;
    let wx = -f64::from(inp.axis_z.x) * f64::from(m);
    let wy = gy * m;
    let wz = gz * m;
    let weight = Vec3::new(
        (wx * f64::from(GRAVITY_9_8)) as f32,
        (f64::from(wy) * f64::from(GRAVITY_9_8)) as f32,
        (f64::from(wz) * f64::from(GRAVITY_9_8)) as f32,
    );
    let n = clamp_wheels(inp.wheel_count);
    let mut stiffness = [0.0_f32; MAX_WHEELS];
    let mut rest_load = [0.0_f32; MAX_WHEELS];
    let mut drive_load = [0.0_f32; MAX_WHEELS];
    for i in 0..n {
        let mut t = f64::from(shares[i]) * f64::from(weight.z);
        if t < 0.0 {
            t = -t;
        }
        let mut wi = t as f32;
        if i > 1 {
            wi = (f64::from(inp.load) / f64::from(inp.wheel_count - 2) + t) as f32;
        }
        let d = f64::from(inp.spring_rest_8060[i])
            - f64::from(inp.spring_scale_674414) * f64::from(inp.spring_len_8092[i]);
        stiffness[i] =
            (f64::from(wi) / ((d / f64::from(inp.spring_rest_8060[i]) + 1.0) * d)) as f32;
        rest_load[i] = wi;
        drive_load[i] = (f64::from(wi) * 1.5) as f32;
    }
    Ok(BodySetLoadOutput {
        shares_9808: shares,
        load_10120: inp.load,
        weight_3156: weight,
        stiffness_8124: stiffness,
        rest_load_7484: rest_load,
        drive_load_7320: drive_load,
    })
}

/// Inputs for [`body_set_mass`].
#[derive(Debug, Clone, Copy)]
pub struct BodySetMassInput {
    pub wheel_count: i32,
    pub mass: f32,
    pub frame: Mat3x4,
    pub inertia: Vec3,
    pub inertia_unit: Vec3,
    pub axis_z: Vec3,
    pub spring_scale_674414: f32,
    pub wheel_radius_7024: f32,
    pub hitch_mode_10104: i32,
    pub fixed_load_10120: f32,
    pub inv_frame_2304: Mat3x4,
    pub type_hubs: [Vec3; MAX_WHEELS],
    pub hitch_point: Vec3,
    pub spring_rest_8060: [f32; MAX_WHEELS],
    pub spring_len_8092: [f32; MAX_WHEELS],
}

/// Outputs for [`body_set_mass`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySetMassOutput {
    pub mass_9792: f32,
    pub inertia_8008: Vec3,
    pub inv_inertia_8020: Vec3,
    pub inv_frame_10128: Mat3x4,
    pub hubs_7356: [Vec3; MAX_WHEELS],
    pub hub_lens_7452: [f32; MAX_WHEELS],
    pub contacts_6212: [Vec3; MAX_WHEELS],
    pub has_hitch_hub: bool,
    pub hitch_hub_7848_last: Vec3,
    pub track_front_8052: f32,
    pub track_rear_8056: f32,
    pub spring_rest_8736: f32,
    pub shares_9808: [f32; MAX_WHEELS],
    pub weight_3156: Vec3,
    pub stiffness_8124: [f32; MAX_WHEELS],
    pub rest_load_7484: [f32; MAX_WHEELS],
    pub drive_load_7320: [f32; MAX_WHEELS],
}

/// Sets a body's mass, inverse frame, wheel hubs, track widths, and static loads
/// (`Body_SetMass`), including `i10104 == 2` trailer hitch hub override and
/// `i10104 == 1` `Body_SetLoad` tail.
pub fn body_set_mass(inp: &BodySetMassInput) -> Result<BodySetMassOutput, i32> {
    let inv_inertia = inp.inertia_unit.div_components(inp.inertia);
    let inv = inp.frame.inverse();
    let im = &inv.m;
    let n = clamp_wheels(inp.wheel_count);

    let mut hubs = [Vec3::ZERO; MAX_WHEELS];
    let mut hub_lens = [0.0_f32; MAX_WHEELS];
    let mut contacts = [Vec3::ZERO; MAX_WHEELS];
    let mut has_hitch_hub = false;
    let mut hitch_hub = Vec3::ZERO;

    for i in 0..n {
        let h = inp.type_hubs[i];
        hubs[i] = Vec3::new(
            (f64::from(im[6]) * f64::from(h.z)
                + f64::from(im[3]) * f64::from(h.y)
                + f64::from(im[0]) * f64::from(h.x)
                + f64::from(im[9])) as f32,
            (f64::from(im[1]) * f64::from(h.x)
                + f64::from(im[7]) * f64::from(h.z)
                + f64::from(im[4]) * f64::from(h.y)
                + f64::from(im[10])) as f32,
            (f64::from(im[2]) * f64::from(h.x)
                + f64::from(im[8]) * f64::from(h.z)
                + f64::from(im[5]) * f64::from(h.y)
                + f64::from(im[11])) as f32,
        );
        if i + 1 == n && inp.hitch_mode_10104 == 2 {
            let p = inp.hitch_point;
            let p0 = f64::from(p.x);
            let p1 = f64::from(p.y);
            let p2 = f64::from(p.z);
            let hx = (f64::from(im[6]) * p2
                + f64::from(im[3]) * p1
                + p0 * f64::from(im[0])
                + f64::from(im[9])) as f32;
            let hy = (f64::from(im[7]) * p2
                + f64::from(im[1]) * p0
                + f64::from(im[4]) * p1
                + f64::from(im[10])) as f32;
            let hz = (f64::from(hubs[0].z) + HITCH_Z_OFFSET) as f32;
            let hh = Vec3::new(hx, hy, hz);
            hubs[i] = hh;
            hitch_hub = hh;
            has_hitch_hub = true;
        }
        hub_lens[i] = hubs[i].length() as f32;
        let zx = f64::from(inp.axis_z.x) * f64::from(HUB_DROP_0_4);
        let zy = (f64::from(inp.axis_z.y) * f64::from(HUB_DROP_0_4)) as f32;
        let zz = (f64::from(inp.axis_z.z) * f64::from(HUB_DROP_0_4)) as f32;
        contacts[i] = Vec3::new(
            (f64::from(hubs[i].x) - zx) as f32,
            (f64::from(hubs[i].y) - f64::from(zy)) as f32,
            (f64::from(hubs[i].z) - f64::from(zz)) as f32,
        );
    }

    let track_front = hubs[0].y.abs();
    let track_rear = if inp.wheel_count == 6 {
        hubs[4].y.abs()
    } else {
        hubs[2].y.abs()
    };
    let spring_rest_8736 = (f64::from(inp.wheel_radius_7024) - f64::from(hubs[0].z)
        + f64::from(inp.spring_scale_674414) * f64::from(inp.spring_len_8092[0]))
        as f32;

    let mut shares = wheels_load_shares(
        inp.wheel_count,
        inp.axis_z,
        &inp.inv_frame_2304,
        &hubs,
        &contacts,
    )?;

    let gy = (-f64::from(inp.axis_z.y)) as f32;
    let gz = (-f64::from(inp.axis_z.z)) as f32;
    let mm = inp.mass;
    let wx = -f64::from(inp.axis_z.x) * f64::from(mm);
    let wy = (f64::from(gy) * f64::from(mm)) as f32;
    let wz = (f64::from(gz) * f64::from(mm)) as f32;
    let mut weight = Vec3::new(
        (wx * f64::from(GRAVITY_9_8)) as f32,
        (f64::from(wy) * f64::from(GRAVITY_9_8)) as f32,
        (f64::from(wz) * f64::from(GRAVITY_9_8)) as f32,
    );

    let mut stiffness = [0.0_f32; MAX_WHEELS];
    let mut rest_load = [0.0_f32; MAX_WHEELS];
    let mut drive_load = [0.0_f32; MAX_WHEELS];
    for i in 0..n {
        let load = (f64::from(shares[i]) * f64::from(weight.z)).abs() as f32;
        let l = f64::from(inp.spring_rest_8060[i]);
        let d = l - f64::from(inp.spring_scale_674414) * f64::from(inp.spring_len_8092[i]);
        stiffness[i] = (f64::from(load) / ((d / l + 1.0) * d)) as f32;
        rest_load[i] = load;
        drive_load[i] = (f64::from(load) * 1.5) as f32;
    }

    if inp.hitch_mode_10104 == 1 {
        let set_load = body_set_load(&BodySetLoadInput {
            wheel_count: inp.wheel_count,
            load: inp.fixed_load_10120,
            mass: inp.mass,
            axis_z: inp.axis_z,
            spring_scale_674414: inp.spring_scale_674414,
            inv_frame: inp.inv_frame_2304,
            hubs,
            contacts,
            spring_rest_8060: inp.spring_rest_8060,
            spring_len_8092: inp.spring_len_8092,
        })?;
        shares = set_load.shares_9808;
        weight = set_load.weight_3156;
        stiffness = set_load.stiffness_8124;
        rest_load = set_load.rest_load_7484;
        drive_load = set_load.drive_load_7320;
    }

    Ok(BodySetMassOutput {
        mass_9792: inp.mass,
        inertia_8008: inp.inertia,
        inv_inertia_8020: inv_inertia,
        inv_frame_10128: inv,
        hubs_7356: hubs,
        hub_lens_7452: hub_lens,
        contacts_6212: contacts,
        has_hitch_hub,
        hitch_hub_7848_last: hitch_hub,
        track_front_8052: track_front,
        track_rear_8056: track_rear,
        spring_rest_8736,
        shares_9808: shares,
        weight_3156: weight,
        stiffness_8124: stiffness,
        rest_load_7484: rest_load,
        drive_load_7320: drive_load,
    })
}

// ---------------------------------------------------------------------------
// Chassis orientation, steering, grip flags & kinematics

/// Returns `1` when the body is tipped over, `0` otherwise (`Body_IsTipped`).
#[must_use]
pub fn body_is_tipped(axis_z: Vec3, mat16: &Mat3x4) -> i32 {
    let m = &mat16.m;
    let up = (f64::from(axis_z.z) * f64::from(m[8]) + f64::from(axis_z.y) * f64::from(m[5]))
        + f64::from(axis_z.x) * f64::from(m[2]);
    if lt_or_unordered(up, 0.17) {
        return 1;
    }
    if le_or_unordered(f64::from(m[5]).abs(), 0.94) {
        return 0;
    }
    1
}

/// Steering geometry outputs from [`steering_update`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteeringUpdateOutput {
    pub inner_angle_6692: f32,
    pub sin_outer_6736: f32,
    pub sin_inner_6740: f32,
    pub sin_diff_6744: f32,
}

/// Updates Ackermann steering angles (`Steering_Update`).
#[must_use]
pub fn steering_update(
    steer_angle_6688: f32,
    rear_track_8056: f32,
    wheelbase_8032: f32,
) -> SteeringUpdateOutput {
    let angle = f64::from(steer_angle_6688);
    let inner = (angle.tan() * (f64::from(rear_track_8056) / f64::from(wheelbase_8032))).atan2(1.0);
    SteeringUpdateOutput {
        inner_angle_6692: inner as f32,
        sin_outer_6736: angle.sin() as f32,
        sin_inner_6740: inner.sin() as f32,
        sin_diff_6744: (angle - inner).sin() as f32,
    }
}

/// Computes steering wheel angle from wear level and pedal position (`Body_SteerAngle`).
#[must_use]
pub fn body_steer_angle(
    wear_level_15560: i32,
    wear_max_15564: i32,
    pedal_10720: f32,
    quarter_pi: f32,
) -> f64 {
    let s = wear_level_15560;
    if s == 0 {
        return f64::from(quarter_pi) * f64::from(pedal_10720);
    }
    let a = i64::from(s).abs();
    if a >= i64::from(wear_max_15564) - 1 {
        return if s > 0 {
            f64::from(quarter_pi) * 0.5
        } else {
            -f64::from(quarter_pi) * 0.5
        };
    }
    let add = if a >= 1 {
        (if s > 0 {
            f64::from(quarter_pi)
        } else {
            -f64::from(quarter_pi)
        }) * 0.2
    } else {
        0.0
    };
    let mut v = add + f64::from(quarter_pi) * f64::from(pedal_10720);
    if v > f64::from(quarter_pi) {
        v = f64::from(quarter_pi);
    }
    let lo = -quarter_pi;
    if lt_or_unordered(v, f64::from(lo)) {
        return f64::from(lo);
    }
    v
}

/// Computes the minimum grounded wheel load ratio (`Wheels_MinGrip`).
#[must_use]
pub fn wheels_min_grip(
    mode_9784: i32,
    wheel_count: i32,
    airborne_6564: &[i16; MAX_WHEELS],
    normal_load_3360: &[f32; MAX_WHEELS],
    surface_grip_9840: &[f32; MAX_WHEELS],
    cos_slip_6780: &[f32; MAX_WHEELS],
    drive_load_7320: &[f32; MAX_WHEELS],
) -> f32 {
    if mode_9784 == 1 {
        return 1.0;
    }
    let n = clamp_wheels(wheel_count);
    let mut best = 1.0_f32;
    for i in 0..n {
        if airborne_6564[i] != 0 {
            continue;
        }
        let load = (f64::from(normal_load_3360[i])
            * f64::from(surface_grip_9840[i])
            * f64::from(cos_slip_6780[i]))
        .abs() as f32;
        let r = if drive_load_7320[i] > load {
            f64::from(load) / f64::from(drive_load_7320[i])
        } else {
            1.0
        };
        if f64::from(best) > r {
            best = r as f32;
        }
    }
    best
}

/// In-out axle/side grip flags updated by [`body_update_grip`] (`b6587..=b6595`, `i6644`, `i6648`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GripFlagsState {
    pub any_slip_6587: i8,
    pub all_slip_6588: i8,
    pub all_slip_copy_6589: i8,
    pub front_both_6590: i8,
    pub rear_both_6591: i8,
    pub left_both_6592: i8,
    pub right_both_6593: i8,
    pub front_lost_6594: i8,
    pub rear_lost_6595: i8,
    pub front_ok_6644: i32,
    pub rear_ok_6648: i32,
}

/// Updates axle and side slip flags from per-wheel slip (`b6596`) and airborne (`s6564`)
/// flags (`Body_UpdateGrip`), preserving untouched fields when `wheel_count < 4`.
pub fn body_update_grip(
    wheel_count: i32,
    wheel_slip_6596: &[i8; MAX_WHEELS],
    airborne_6564: &[i16; MAX_WHEELS],
    state: &mut GripFlagsState,
) {
    let n = clamp_wheels(wheel_count);
    state.any_slip_6587 = 0;
    state.all_slip_6588 = 1;
    for &slip in wheel_slip_6596.iter().take(n) {
        state.all_slip_6588 = i8::from(state.all_slip_6588 != 0 && slip != 0);
        state.any_slip_6587 = i8::from(state.any_slip_6587 != 0 || slip != 0);
    }
    if wheel_count >= 4 {
        state.left_both_6592 = i8::from(wheel_slip_6596[0] != 0 && wheel_slip_6596[2] != 0);
        state.right_both_6593 = i8::from(wheel_slip_6596[1] != 0 && wheel_slip_6596[3] != 0);
    }
    state.front_both_6590 = i8::from(wheel_slip_6596[0] != 0 && wheel_slip_6596[1] != 0);
    if wheel_count >= 4 {
        state.rear_both_6591 = i8::from(wheel_slip_6596[2] != 0 && wheel_slip_6596[3] != 0);
    }
    state.all_slip_copy_6589 = state.all_slip_6588;
    let front = i8::from(
        (wheel_slip_6596[0] != 0 || airborne_6564[0] != 0)
            && (wheel_slip_6596[1] != 0 || airborne_6564[1] != 0),
    );
    state.front_lost_6594 = front;
    if wheel_count >= 4 {
        state.rear_lost_6595 = i8::from(
            (wheel_slip_6596[2] != 0 || airborne_6564[2] != 0)
                && (wheel_slip_6596[3] != 0 || airborne_6564[3] != 0),
        );
    }
    if front != 0 {
        state.front_ok_6644 = 0;
    }
    if state.rear_lost_6595 != 0 {
        state.rear_ok_6648 = 0;
    }
}

/// Outputs for [`body_frame_terms`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyFrameTermsOutput {
    pub inv_frame_2304: Mat3x4,
    pub body_spin_88: Vec3,
    pub forward_2604: Vec3,
    pub ground_forward_2616: Vec3,
}

/// Computes inverse frame, body-space spin, forward axis, and ground-projected unit forward
/// axis (`Body_FrameTerms`).
#[must_use]
pub fn body_frame_terms(
    mat16: &Mat3x4,
    world_mom_76: Vec3,
    inertia_8008: Vec3,
    axis_y: Vec3,
    ground_normal_208: Vec3,
) -> BodyFrameTermsOutput {
    let inv = mat16.inverse();
    let iv = &inv.m;
    let l = Vec3::new(
        (f64::from(iv[3]) * f64::from(world_mom_76.y)
            + f64::from(iv[6]) * f64::from(world_mom_76.z)
            + f64::from(world_mom_76.x) * f64::from(iv[0])) as f32,
        (f64::from(iv[4]) * f64::from(world_mom_76.y)
            + f64::from(iv[1]) * f64::from(world_mom_76.x)
            + f64::from(iv[7]) * f64::from(world_mom_76.z)) as f32,
        (f64::from(iv[5]) * f64::from(world_mom_76.y)
            + f64::from(iv[2]) * f64::from(world_mom_76.x)
            + f64::from(iv[8]) * f64::from(world_mom_76.z)) as f32,
    );
    let body_spin = l.div_components(inertia_8008);
    let r = &mat16.m;
    let f = Vec3::new(
        (f64::from(axis_y.z) * f64::from(r[6])
            + f64::from(axis_y.y) * f64::from(r[3])
            + f64::from(axis_y.x) * f64::from(r[0])) as f32,
        (f64::from(axis_y.z) * f64::from(r[7])
            + f64::from(axis_y.y) * f64::from(r[4])
            + f64::from(axis_y.x) * f64::from(r[1])) as f32,
        (f64::from(axis_y.z) * f64::from(r[8])
            + f64::from(axis_y.y) * f64::from(r[5])
            + f64::from(axis_y.x) * f64::from(r[2])) as f32,
    );
    let a = ground_normal_208;
    let c1 = f64::from(a.y) * f64::from(f.z) - f64::from(a.z) * f64::from(f.y);
    let c2 = f64::from(f.x) * f64::from(a.z) - f64::from(f.z) * f64::from(a.x);
    let c3 = f64::from(f.y) * f64::from(a.x) - f64::from(f.x) * f64::from(a.y);
    let mut o = Vec3::new(
        (c2 * f64::from(a.z) - c3 * f64::from(a.y)) as f32,
        (c3 * f64::from(a.x) - c1 * f64::from(a.z)) as f32,
        (c1 * f64::from(a.y) - c2 * f64::from(a.x)) as f32,
    );
    o.normalize_in_place();
    BodyFrameTermsOutput {
        inv_frame_2304: inv,
        body_spin_88: body_spin,
        forward_2604: f,
        ground_forward_2616: o,
    }
}

/// Inputs for [`body_slope_lean`].
#[derive(Debug, Clone, Copy)]
pub struct BodySlopeLeanInput {
    pub inner_angle_6692: f32,
    pub steer_angle_6688: f32,
    pub wheel0_vel_6308: Vec3,
    pub wheel0_dir_2724: Vec3,
    pub wheel2_vel_6332: Vec3,
    pub wheel2_dir_2748: Vec3,
    pub ground_forward_2616: Vec3,
    pub wheelbase_8032: f32,
    pub ground_normal_208: Vec3,
    pub inv_frame_2304: Mat3x4,
}

/// Outputs for [`body_slope_lean`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySlopeLeanOutput {
    pub speed_front_3532: f32,
    pub speed_rear_3536: f32,
    pub lean_vel_220: Vec3,
    pub lean_spin_232: Vec3,
}

/// Computes slope/turning lean terms (`Body_SlopeLean`).
#[must_use]
pub fn body_slope_lean(inp: &BodySlopeLeanInput) -> BodySlopeLeanOutput {
    let ang = inp.inner_angle_6692;
    let mut c1 = f64::from(ang).cos() as f32;
    let c2 = f64::from(inp.steer_angle_6688).cos();
    let a = f64::from(inp.wheel0_vel_6308.z) * f64::from(inp.wheel0_dir_2724.z)
        + f64::from(inp.wheel0_vel_6308.y) * f64::from(inp.wheel0_dir_2724.y)
        + f64::from(inp.wheel0_vel_6308.x) * f64::from(inp.wheel0_dir_2724.x);
    let mut p = a * c2;
    let b = (f64::from(inp.wheel2_vel_6332.z) * f64::from(inp.wheel2_dir_2748.z)
        + f64::from(inp.wheel2_vel_6332.y) * f64::from(inp.wheel2_dir_2748.y)
        + f64::from(inp.wheel2_vel_6332.x) * f64::from(inp.wheel2_dir_2748.x)) as f32;
    let q = if f64::from(c1) > LINE_EPS {
        // C++: double inv = g_bt64c250 / c1; -> f32 / f32 widened to f64
        let inv = f64::from(1.0_f32 / c1);
        c1 = inv as f32;
        p *= inv;
        (f64::from(c1) * f64::from(b)) as f32
    } else {
        p *= 1000.0;
        (f64::from(b) * 1000.0) as f32
    };
    let k = if f64::from(q).abs() > p.abs() {
        p as f32
    } else {
        q
    };
    let rot = Mat3x4::rotation_z(ang);
    let r = &rot.m;
    let v = inp.ground_forward_2616;
    let wx = f64::from(r[6]) * f64::from(v.z)
        + f64::from(r[3]) * f64::from(v.y)
        + f64::from(v.x) * f64::from(r[0])
        + f64::from(r[9]);
    let wy = (f64::from(r[1]) * f64::from(v.x)
        + f64::from(r[7]) * f64::from(v.z)
        + f64::from(r[4]) * f64::from(v.y)
        + f64::from(r[10])) as f32;
    let wz = (f64::from(r[2]) * f64::from(v.x)
        + f64::from(r[8]) * f64::from(v.z)
        + f64::from(r[5]) * f64::from(v.y)
        + f64::from(r[11])) as f32;
    let lean_vel = Vec3::new((wx * f64::from(k)) as f32, wy * k, wz * k);
    // C++: x87_sin(f6688) * (k / f8032) -> f32 / f32 widened to f64
    let f = f64::from(inp.steer_angle_6688).sin() * f64::from(k / inp.wheelbase_8032);
    let ux = (f * f64::from(inp.ground_normal_208.x)) as f32;
    let uy = (f * f64::from(inp.ground_normal_208.y)) as f32;
    let uz = f * f64::from(inp.ground_normal_208.z);
    let m = &inp.inv_frame_2304.m;
    let lean_spin = Vec3::new(
        (uz * f64::from(m[6]) + f64::from(uy) * f64::from(m[3]) + f64::from(ux) * f64::from(m[0]))
            as f32,
        (uz * f64::from(m[7]) + f64::from(uy) * f64::from(m[4]) + f64::from(ux) * f64::from(m[1]))
            as f32,
        (uz * f64::from(m[8]) + f64::from(uy) * f64::from(m[5]) + f64::from(ux) * f64::from(m[2]))
            as f32,
    );
    BodySlopeLeanOutput {
        speed_front_3532: p as f32,
        speed_rear_3536: q,
        lean_vel_220: lean_vel,
        lean_spin_232: lean_spin,
    }
}

/// Outputs for [`body_spin_axis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySpinAxisOutput {
    pub clear_damping: bool,
    pub speed_3520: f32,
    pub proj_vel_2544: Vec3,
    pub proj_speed_3524: f32,
    pub fwd_speed_3528: f32,
    pub fwd_vel_2592: Vec3,
    pub move_dir_2556: Vec3,
}

/// Computes velocity projections on the ground plane (`Body_SpinAxis`), flagging when
/// damping vectors `v3216`/`v3288` should be cleared.
#[must_use]
pub fn body_spin_axis(
    vel_64: Vec3,
    prev_speed_3520: f32,
    ground_normal_208: Vec3,
    ground_forward_2616: Vec3,
) -> BodySpinAxisOutput {
    let l = vel_64.length();
    let clear_damping = (f64::from(prev_speed_3520) - l).abs() > 5.0 || l < 1.0;
    let a = ground_normal_208;
    let w = vel_64;
    let c1 = f64::from(w.y) * f64::from(a.z) - f64::from(w.z) * f64::from(a.y);
    let c2 = f64::from(a.x) * f64::from(w.z) - f64::from(a.z) * f64::from(w.x);
    let c3 = f64::from(a.y) * f64::from(w.x) - f64::from(a.x) * f64::from(w.y);
    let d = Vec3::new(
        (c3 * f64::from(a.y) - c2 * f64::from(a.z)) as f32,
        (c1 * f64::from(a.z) - c3 * f64::from(a.x)) as f32,
        (c2 * f64::from(a.x) - c1 * f64::from(a.y)) as f32,
    );
    let l2 = d.length();
    let r = ground_forward_2616;
    let p = f64::from(d.z) * f64::from(r.z)
        + f64::from(d.y) * f64::from(r.y)
        + f64::from(d.x) * f64::from(r.x);
    let fwd_vel = Vec3::new(
        (p * f64::from(r.x)) as f32,
        (p * f64::from(r.y)) as f32,
        (p * f64::from(r.z)) as f32,
    );
    let move_dir = if l2 > LINE_EPS {
        Vec3::new(
            (f64::from(d.x) / l2) as f32,
            (f64::from(d.y) / l2) as f32,
            (f64::from(d.z) / l2) as f32,
        )
    } else {
        r
    };
    BodySpinAxisOutput {
        clear_damping,
        speed_3520: l as f32,
        proj_vel_2544: d,
        proj_speed_3524: l2 as f32,
        fwd_speed_3528: p as f32,
        fwd_vel_2592: fwd_vel,
        move_dir_2556: move_dir,
    }
}

/// Outputs for [`body_step_vectors`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyStepVectorsOutput {
    pub body_spin_88: Vec3,
    pub world_mom_76: Vec3,
    pub forward_2604: Vec3,
    pub ground_forward_2616: Vec3,
    pub speed_3520: f32,
    pub proj_vel_2544: Vec3,
    pub proj_speed_3524: f32,
    pub move_dir_2556: Vec3,
    pub fwd_speed_3528: f32,
    pub fwd_vel_2592: Vec3,
}

/// Computes per-step world momentum, forward axes, and projected velocity vectors
/// (`Body_StepVectors`).
#[must_use]
pub fn body_step_vectors(
    mode_9784: i32,
    mat16: &Mat3x4,
    mut body_spin_88: Vec3,
    inertia_8008: Vec3,
    axis_y: Vec3,
    ground_normal_208: Vec3,
    vel_64: Vec3,
) -> BodyStepVectorsOutput {
    let m = &mat16.m;
    let world_mom = if mode_9784 == 0 {
        body_spin_88 = Vec3::ZERO;
        Vec3::ZERO
    } else {
        body_spin_88.z = 0.0;
        let p = body_spin_88.mul_components(inertia_8008);
        Vec3::new(
            (f64::from(m[3]) * f64::from(p.y)
                + f64::from(m[6]) * f64::from(p.z)
                + f64::from(p.x) * f64::from(m[0])) as f32,
            (f64::from(m[4]) * f64::from(p.y)
                + f64::from(m[7]) * f64::from(p.z)
                + f64::from(m[1]) * f64::from(p.x)) as f32,
            (f64::from(m[5]) * f64::from(p.y)
                + f64::from(m[8]) * f64::from(p.z)
                + f64::from(m[2]) * f64::from(p.x)) as f32,
        )
    };
    let a = Vec3::new(
        (f64::from(axis_y.z) * f64::from(m[6])
            + f64::from(axis_y.y) * f64::from(m[3])
            + f64::from(axis_y.x) * f64::from(m[0])) as f32,
        (f64::from(axis_y.z) * f64::from(m[7])
            + f64::from(axis_y.y) * f64::from(m[4])
            + f64::from(axis_y.x) * f64::from(m[1])) as f32,
        (f64::from(axis_y.z) * f64::from(m[8])
            + f64::from(axis_y.y) * f64::from(m[5])
            + f64::from(axis_y.x) * f64::from(m[2])) as f32,
    );
    let n = ground_normal_208;
    let cx = f64::from(a.z) * f64::from(n.y) - f64::from(n.z) * f64::from(a.y);
    let cy = (f64::from(n.z) * f64::from(a.x) - f64::from(a.z) * f64::from(n.x)) as f32;
    let cz = (f64::from(a.y) * f64::from(n.x) - f64::from(a.x) * f64::from(n.y)) as f32;
    let dz = (cx * f64::from(n.y) - f64::from(cy) * f64::from(n.x)) as f32;
    let dy = (f64::from(cz) * f64::from(n.x) - cx * f64::from(n.z)) as f32;
    let dx = (f64::from(cy) * f64::from(n.z) - f64::from(cz) * f64::from(n.y)) as f32;
    let mut g_fwd = Vec3::new(dx, dy, dz);
    g_fwd.normalize_in_place();

    let speed = vel_64.length() as f32;
    let ez = (f64::from(n.y) * f64::from(vel_64.x) - f64::from(n.x) * f64::from(vel_64.y)) as f32;
    let ey = (f64::from(n.x) * f64::from(vel_64.z) - f64::from(n.z) * f64::from(vel_64.x)) as f32;
    let ex = (f64::from(vel_64.y) * f64::from(n.z) - f64::from(n.y) * f64::from(vel_64.z)) as f32;
    let fz = (f64::from(ey) * f64::from(n.x) - f64::from(ex) * f64::from(n.y)) as f32;
    let fy = (f64::from(ex) * f64::from(n.z) - f64::from(ez) * f64::from(n.x)) as f32;
    let fx = (f64::from(ez) * f64::from(n.y) - f64::from(ey) * f64::from(n.z)) as f32;
    let proj_vel = Vec3::new(fx, fy, fz);
    let l = proj_vel.length() as f32;
    let move_dir = if f64::from(l) > TF_0_01 {
        proj_vel / l
    } else {
        g_fwd
    };
    let d = proj_vel.dot(g_fwd) as f32;
    let fwd_vel = g_fwd.scale(d);

    BodyStepVectorsOutput {
        body_spin_88,
        world_mom_76: world_mom,
        forward_2604: a,
        ground_forward_2616: g_fwd,
        speed_3520: speed,
        proj_vel_2544: proj_vel,
        proj_speed_3524: l,
        move_dir_2556: move_dir,
        fwd_speed_3528: d,
        fwd_vel_2592: fwd_vel,
    }
}

/// Inputs for [`body_integrate`].
#[derive(Debug, Clone, Copy)]
pub struct BodyIntegrateInput {
    pub lin_dt_9512: f32,
    pub rot_dt_9508: f32,
    pub frame_dt_9500: f32,
    pub braking_6844: i32,
    pub slide_flag_6586: i8,
    pub force: Vec3,
    pub torque: Vec3,
    pub vel_9012: Vec3,
    pub ground_normal_208: Vec3,
    pub inertia_8008: Vec3,
    pub ang_mom_9036: Vec3,
    pub ang_vel_9048: Vec3,
    pub body_rot_8868: Mat3x4,
}

/// Outputs for [`body_integrate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyIntegrateOutput {
    pub vel_9012: Vec3,
    pub proj_speed_3524: f32,
    pub ang_mom_9036: Vec3,
    pub ang_vel_9048: Vec3,
    pub ang_vel_delta_9060: Vec3,
    pub world_ang_mom_9024: Vec3,
}

/// Integrates linear velocity and angular momentum/velocity for one sub-step (`Body_Integrate`).
#[must_use]
pub fn body_integrate(inp: &BodyIntegrateInput) -> BodyIntegrateOutput {
    let dt = f64::from(inp.lin_dt_9512);
    let a = Vec3::new(
        (dt * f64::from(inp.force.x)) as f32,
        (dt * f64::from(inp.force.y)) as f32,
        (dt * f64::from(inp.force.z)) as f32,
    );
    let mut v = inp.vel_9012 + a;
    let n = inp.ground_normal_208;
    let c0 = f64::from(n.y) * f64::from(v.z) - f64::from(n.z) * f64::from(v.y);
    let c1 = f64::from(n.z) * f64::from(v.x) - f64::from(v.z) * f64::from(n.x);
    let c2 = f64::from(v.y) * f64::from(n.x) - f64::from(n.y) * f64::from(v.x);
    let w = Vec3::new(
        (c1 * f64::from(n.z) - c2 * f64::from(n.y)) as f32,
        (c2 * f64::from(n.x) - c0 * f64::from(n.z)) as f32,
        (c0 * f64::from(n.y) - c1 * f64::from(n.x)) as f32,
    );
    let l = w.length();
    if f64::from(inp.frame_dt_9500) * 5.0 > l && inp.braking_6844 != 0 && inp.slide_flag_6586 == 0 {
        let d = f64::from(v.z) * f64::from(n.z)
            + f64::from(v.y) * f64::from(n.y)
            + f64::from(n.x) * f64::from(v.x);
        v = Vec3::new(
            (d * f64::from(n.x)) as f32,
            (d * f64::from(n.y)) as f32,
            (d * f64::from(n.z)) as f32,
        );
    }
    let dr = f64::from(inp.rot_dt_9508);
    let b = Vec3::new(
        (dr * f64::from(inp.torque.x)) as f32,
        (dr * f64::from(inp.torque.y)) as f32,
        (dr * f64::from(inp.torque.z)) as f32,
    );
    let m = b.mul_components(inp.inertia_8008);
    let lm = inp.ang_mom_9036 + m;
    let om = lm.div_components(inp.inertia_8008);
    let delta = Vec3::new(
        (f64::from(om.x) - f64::from(inp.ang_vel_9048.x)) as f32,
        (f64::from(om.y) - f64::from(inp.ang_vel_9048.y)) as f32,
        (f64::from(om.z) - f64::from(inp.ang_vel_9048.z)) as f32,
    );
    let world_lm = lm.transform_dir(&inp.body_rot_8868);
    BodyIntegrateOutput {
        vel_9012: v,
        proj_speed_3524: l as f32,
        ang_mom_9036: lm,
        ang_vel_9048: om,
        ang_vel_delta_9060: delta,
        world_ang_mom_9024: world_lm,
    }
}

/// Per-wheel output of [`wheels_on_plane`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WheelOnPlaneResult {
    pub degenerate: bool,
    pub touching: u16,
    pub airborne_6564: u16,
    pub point: Vec3,
    pub normal: Vec3,
    pub body_contact_6212: Vec3,
    pub spring_3544: f32,
}

/// Projects all wheels onto plane `(plane_pt, plane_nrm)` (`Wheels_OnPlane`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn wheels_on_plane(
    wheel_count: i32,
    plane_pt: Vec3,
    plane_nrm: Vec3,
    axis_z: Vec3,
    mat16: &Mat3x4,
    inv_frame_2304: &Mat3x4,
    hubs_7356: &[Vec3; MAX_WHEELS],
    wheel_radii_7028: &[f32; MAX_WHEELS],
    spring_limits_8092: &[f32; MAX_WHEELS],
) -> [WheelOnPlaneResult; MAX_WHEELS] {
    let n = clamp_wheels(wheel_count);
    let m = &mat16.m;
    let g = &inv_frame_2304.m;
    let mut out = [WheelOnPlaneResult::default(); MAX_WHEELS];
    let z0 = f64::from(axis_z.x) * 100.0;
    let z1 = (f64::from(axis_z.y) * 100.0) as f32;
    let z2 = (f64::from(axis_z.z) * 100.0) as f32;

    for i in 0..n {
        let p = hubs_7356[i];
        let x1 = z0 + f64::from(p.x);
        let y1 = f64::from(z1) + f64::from(p.y);
        let zz1 = f64::from(z2) + f64::from(p.z);
        let t1 = Vec3::new(
            (zz1 * f64::from(m[6]) + y1 * f64::from(m[3]) + x1 * f64::from(m[0]) + f64::from(m[9]))
                as f32,
            (zz1 * f64::from(m[7]) + y1 * f64::from(m[4]) + x1 * f64::from(m[1]) + f64::from(m[10]))
                as f32,
            (zz1 * f64::from(m[8]) + y1 * f64::from(m[5]) + x1 * f64::from(m[2]) + f64::from(m[11]))
                as f32,
        );
        let x2 = f64::from(p.x) - z0;
        let y2 = f64::from(p.y) - f64::from(z1);
        let zz2 = f64::from(p.z) - f64::from(z2);
        let t2 = Vec3::new(
            (zz2 * f64::from(m[6]) + y2 * f64::from(m[3]) + x2 * f64::from(m[0]) + f64::from(m[9]))
                as f32,
            (zz2 * f64::from(m[7]) + y2 * f64::from(m[4]) + x2 * f64::from(m[1]) + f64::from(m[10]))
                as f32,
            (x2 * f64::from(m[2]) + zz2 * f64::from(m[8]) + y2 * f64::from(m[5]) + f64::from(m[11]))
                as f32,
        );
        let dir = Vec3::new(
            (f64::from(t2.x) - f64::from(t1.x)) as f32,
            (f64::from(t2.y) - f64::from(t1.y)) as f32,
            (f64::from(t2.z) - f64::from(t1.z)) as f32,
        );
        let u = dir.normalized();
        let c = (f64::from(u.y) * f64::from(plane_nrm.y)
            + f64::from(plane_nrm.x) * f64::from(u.x)
            + f64::from(plane_nrm.z) * f64::from(u.z))
        .abs();
        let limit = spring_limits_8092[i];
        if c < WG_EPS {
            out[i] = WheelOnPlaneResult {
                degenerate: true,
                touching: 0,
                airborne_6564: 1,
                point: Vec3::ZERO,
                normal: Vec3::ZERO,
                body_contact_6212: Vec3::ZERO,
                spring_3544: limit,
            };
            continue;
        }
        let h = line_project(plane_pt, plane_nrm, t1, t2);
        let bc = Vec3::new(
            (f64::from(g[6]) * f64::from(h.z)
                + f64::from(g[3]) * f64::from(h.y)
                + f64::from(g[0]) * f64::from(h.x)
                + f64::from(g[9])) as f32,
            (f64::from(g[7]) * f64::from(h.z)
                + f64::from(g[4]) * f64::from(h.y)
                + f64::from(g[1]) * f64::from(h.x)
                + f64::from(g[10])) as f32,
            (f64::from(g[8]) * f64::from(h.z)
                + f64::from(g[5]) * f64::from(h.y)
                + f64::from(g[2]) * f64::from(h.x)
                + f64::from(g[11])) as f32,
        );
        let mut sp = (f64::from(p.z) - f64::from(wheel_radii_7028[i]) - f64::from(bc.z)) as f32;
        let mut airborne = 0_u16;
        if sp < 0.0 {
            sp = 0.0;
        }
        if sp > limit {
            sp = limit;
            airborne = 1;
        }
        out[i] = WheelOnPlaneResult {
            degenerate: false,
            touching: 1,
            airborne_6564: airborne,
            point: h,
            normal: plane_nrm,
            body_contact_6212: bc,
            spring_3544: sp,
        };
    }
    out
}

/// Inputs for [`wheels_step_frames`].
#[derive(Debug, Clone, Copy)]
pub struct WheelsStepFramesInput {
    pub wheel_count: i32,
    pub mode_9784: i32,
    pub ground_normal_208: Vec3,
    pub steer_rot_a1: Mat3x4,
    pub body_rot_a2: Mat3x4,
    pub inv_rot_a3: Mat3x4,
    pub base_vel_a4: Vec3,
    pub world_mom_v: Vec3,
    pub turn: f32,
    pub fwd_dir_d: Vec3,
    pub inv_inertia_8020: Vec3,
    pub steer_angle_6688: f32,
    pub wheel_normals: [Vec3; MAX_WHEELS],
    pub body_contacts_6212: [Vec3; MAX_WHEELS],
    pub steered_7124: [i32; MAX_WHEELS],
    pub hub_y_7360: [f32; MAX_WHEELS],
    pub normal_load_3360: [f32; MAX_WHEELS],
    pub surface_grip_9840: [f32; MAX_WHEELS],
}

/// Outputs for [`wheels_step_frames`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelsStepFramesOutput {
    pub contact_vel_6308: [Vec3; MAX_WHEELS],
    pub speed_6500: [f32; MAX_WHEELS],
    pub slope_speed_6532: [f32; MAX_WHEELS],
    pub contact_dir_6404: [Vec3; MAX_WHEELS],
    pub roll_dir_2628: [Vec3; MAX_WHEELS],
    pub wheel_fwd_2724: [Vec3; MAX_WHEELS],
    pub wheel_side_2916: [Vec3; MAX_WHEELS],
    pub slip_side_2820: [Vec3; MAX_WHEELS],
    pub slip_sin_6748: [f32; MAX_WHEELS],
    pub slip_cos_6780: [f32; MAX_WHEELS],
    pub slip_angle_6704: [f32; MAX_WHEELS],
    pub grip_limit_3328: [f32; MAX_WHEELS],
}

#[inline]
fn wk_ncross(n: Vec3, v: Vec3) -> Vec3 {
    Vec3::new(
        (f64::from(n.y) * f64::from(v.z) - f64::from(n.z) * f64::from(v.y)) as f32,
        (f64::from(n.z) * f64::from(v.x) - f64::from(v.z) * f64::from(n.x)) as f32,
        (f64::from(v.y) * f64::from(n.x) - f64::from(n.y) * f64::from(v.x)) as f32,
    )
}

/// Computes per-wheel contact frames, velocities, rolling directions, and slip angles
/// (`Wheels_StepFrames`).
#[must_use]
pub fn wheels_step_frames(inp: &WheelsStepFramesInput) -> WheelsStepFramesOutput {
    let n = clamp_wheels(inp.wheel_count);
    let gn = inp.ground_normal_208;
    let d = inp.fwd_dir_d;
    let mut out = WheelsStepFramesOutput {
        contact_vel_6308: [Vec3::ZERO; MAX_WHEELS],
        speed_6500: [0.0; MAX_WHEELS],
        slope_speed_6532: [0.0; MAX_WHEELS],
        contact_dir_6404: [Vec3::ZERO; MAX_WHEELS],
        roll_dir_2628: [Vec3::ZERO; MAX_WHEELS],
        wheel_fwd_2724: [Vec3::ZERO; MAX_WHEELS],
        wheel_side_2916: [Vec3::ZERO; MAX_WHEELS],
        slip_side_2820: [Vec3::ZERO; MAX_WHEELS],
        slip_sin_6748: [0.0; MAX_WHEELS],
        slip_cos_6780: [0.0; MAX_WHEELS],
        slip_angle_6704: [0.0; MAX_WHEELS],
        grip_limit_3328: [0.0; MAX_WHEELS],
    };

    if inp.mode_9784 <= 1 {
        let g = if inp.turn > 0.0 { 1.0_f64 } else { -1.0_f64 };
        let gt = g * f64::from(inp.turn);
        for i in 0..n {
            out.contact_vel_6308[i] = inp.base_vel_a4;
            out.speed_6500[i] = gt as f32;
            out.slope_speed_6532[i] = (gt * f64::from(inp.wheel_normals[i].z)) as f32;
            let gd = Vec3::new(
                (g * f64::from(d.x)) as f32,
                (g * f64::from(d.y)) as f32,
                (g * f64::from(d.z)) as f32,
            );
            out.contact_dir_6404[i] = gd;
            out.roll_dir_2628[i] = gd;
            out.wheel_fwd_2724[i] = d;
            out.wheel_side_2916[i] = wk_ncross(gn, d);
            out.slip_side_2820[i] = wk_ncross(gn, gd);
            out.slip_sin_6748[i] = 0.0;
            out.slip_cos_6780[i] = 1.0;
            out.slip_angle_6704[i] = 0.0;
            out.grip_limit_3328[i] =
                (f64::from(inp.surface_grip_9840[i]) * f64::from(inp.normal_load_3360[i])) as f32;
        }
        return out;
    }

    let a1 = &inp.steer_rot_a1.m;
    let a2 = &inp.body_rot_a2.m;
    let a3 = &inp.inv_rot_a3.m;
    let v = inp.world_mom_v;
    let q = Vec3::new(
        (f64::from(a3[0]) * f64::from(v.x)
            + f64::from(a3[3]) * f64::from(v.y)
            + f64::from(a3[6]) * f64::from(v.z)) as f32,
        (f64::from(v.z) * f64::from(a3[7])
            + f64::from(a3[4]) * f64::from(v.y)
            + f64::from(v.x) * f64::from(a3[1])) as f32,
        (f64::from(a3[5]) * f64::from(v.y)
            + f64::from(v.x) * f64::from(a3[2])
            + f64::from(a3[8]) * f64::from(v.z)) as f32,
    );
    let k = q.mul_components(inp.inv_inertia_8020);

    for i in 0..n {
        let p = inp.wheel_normals[i];
        let lx = f64::from(a3[3]) * f64::from(p.y)
            + f64::from(a3[0]) * f64::from(p.x)
            + f64::from(a3[6]) * f64::from(p.z);
        let ly = (f64::from(a3[1]) * f64::from(p.x)
            + f64::from(p.z) * f64::from(a3[7])
            + f64::from(p.y) * f64::from(a3[4])) as f32;
        let lz = (f64::from(a3[5]) * f64::from(p.y)
            + f64::from(a3[8]) * f64::from(p.z)
            + f64::from(p.x) * f64::from(a3[2])) as f32;
        let dd = (lx * f64::from(k.x)
            + f64::from(lz) * f64::from(k.z)
            + f64::from(ly) * f64::from(k.y)) as f32;
        let aa = lx * f64::from(dd);
        let bb = f64::from(ly) * f64::from(dd);
        let cc = f64::from(lz) * f64::from(dd);
        let bc = inp.body_contacts_6212[i];
        let ex = (bb * f64::from(bc.z) - cc * f64::from(bc.y)) as f32;
        let ey = (cc * f64::from(bc.x) - aa * f64::from(bc.z)) as f32;
        let ez = aa * f64::from(bc.y) - bb * f64::from(bc.x);
        let w = Vec3::new(
            (ez * f64::from(a2[6])
                + f64::from(ey) * f64::from(a2[3])
                + f64::from(ex) * f64::from(a2[0])) as f32,
            (ez * f64::from(a2[7])
                + f64::from(ey) * f64::from(a2[4])
                + f64::from(ex) * f64::from(a2[1])) as f32,
            (f64::from(ex) * f64::from(a2[2])
                + ez * f64::from(a2[8])
                + f64::from(ey) * f64::from(a2[5])) as f32,
        );
        let f = Vec3::new(
            (f64::from(w.z) * f64::from(p.y) - f64::from(w.y) * f64::from(p.z)) as f32,
            (f64::from(w.x) * f64::from(p.z) - f64::from(w.z) * f64::from(p.x)) as f32,
            (f64::from(w.y) * f64::from(p.x) - f64::from(w.x) * f64::from(p.y)) as f32,
        );
        let gg = Vec3::new(
            (f64::from(f.y) * f64::from(p.z) - f64::from(f.z) * f64::from(p.y)) as f32,
            (f64::from(f.z) * f64::from(p.x) - f64::from(f.x) * f64::from(p.z)) as f32,
            (f64::from(f.x) * f64::from(p.y) - f64::from(f.y) * f64::from(p.x)) as f32,
        );
        let h = Vec3::new(
            (f64::from(gg.x) + f64::from(inp.base_vel_a4.x)) as f32,
            (f64::from(gg.y) + f64::from(inp.base_vel_a4.y)) as f32,
            (f64::from(gg.z) + f64::from(inp.base_vel_a4.z)) as f32,
        );
        out.contact_vel_6308[i] = h;
        let l = h.length();
        let lf = l as f32;
        out.speed_6500[i] = lf;
        out.slope_speed_6532[i] = (l * f64::from(p.z)) as f32;
        let c6404 = if f64::from(lf) > LINE_EPS {
            Vec3::new(
                (f64::from(h.x) / f64::from(lf)) as f32,
                (f64::from(h.y) / f64::from(lf)) as f32,
                (f64::from(h.z) / f64::from(lf)) as f32,
            )
        } else {
            d
        };
        out.contact_dir_6404[i] = c6404;

        let mut t = if inp.steered_7124[i] != 0 {
            if inp.hub_y_7360[i] > 0.0 {
                Vec3::new(
                    (f64::from(a1[6]) * f64::from(d.z)
                        + f64::from(d.y) * f64::from(a1[3])
                        + f64::from(d.x) * f64::from(a1[0])) as f32,
                    (f64::from(a1[7]) * f64::from(d.z)
                        + f64::from(a1[1]) * f64::from(d.x)
                        + f64::from(a1[4]) * f64::from(d.y)) as f32,
                    (f64::from(a1[8]) * f64::from(d.z)
                        + f64::from(a1[2]) * f64::from(d.x)
                        + f64::from(a1[5]) * f64::from(d.y)) as f32,
                )
            } else {
                let look =
                    Mat3x4::look_at(Vec3::ZERO, gn, (-f64::from(inp.steer_angle_6688)) as f32);
                d.transform_dir(&look)
            }
        } else {
            d
        };
        out.wheel_fwd_2724[i] = t;
        out.wheel_side_2916[i] = Vec3::new(
            (f64::from(gn.y) * f64::from(t.z) - f64::from(t.y) * f64::from(gn.z)) as f32,
            (f64::from(gn.z) * f64::from(t.x) - f64::from(t.z) * f64::from(gn.x)) as f32,
            (f64::from(t.y) * f64::from(gn.x) - f64::from(gn.y) * f64::from(t.x)) as f32,
        );
        if t.dot(c6404) < 0.0 {
            t = -t;
        }
        out.roll_dir_2628[i] = t;
        let mut s2820 = gn.cross(t);
        let mvec = c6404.cross(t);
        let mut sn = mvec.dot(gn) as f32;
        out.slip_cos_6780[i] = c6404.dot(t) as f32;
        if f64::from(sn) > 1.0 {
            sn = 1.0;
        }
        if f64::from(sn) < -1.0 {
            sn = -1.0;
        }
        if sn < 0.0 {
            s2820 = -s2820;
        }
        out.slip_sin_6748[i] = sn;
        out.slip_side_2820[i] = s2820;
        out.slip_angle_6704[i] = f64::from(sn).asin() as f32;
        out.grip_limit_3328[i] =
            (f64::from(inp.normal_load_3360[i]) * f64::from(inp.surface_grip_9840[i])) as f32;
    }

    out
}

/// Inputs for [`wheel_segment_contact`].
#[derive(Debug, Clone, Copy)]
pub struct WheelSegmentContactInput {
    pub hub: Vec3,
    pub frame: Mat3x4,
    pub axis_z: Vec3,
    pub p0: Vec3,
    pub p1: Vec3,
    pub prev_point: Vec3,
    pub prev_normal: Vec3,
    pub cur_point: Vec3,
    pub cur_normal: Vec3,
}

/// Outputs for [`wheel_segment_contact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelSegmentContactOutput {
    pub hit: i32,
    pub at: Vec3,
    pub normal: Vec3,
}

/// Intersects a wheel travel ray against ground segment `p0..p1`
/// (`Wheel_SegmentContact`).
#[must_use]
pub fn wheel_segment_contact(inp: &WheelSegmentContactInput) -> WheelSegmentContactOutput {
    let m = &inp.frame.m;
    let hub = inp.hub;
    let h = Vec3::new(
        (f64::from(m[0]) * f64::from(hub.x)
            + f64::from(hub.z) * f64::from(m[6])
            + f64::from(hub.y) * f64::from(m[3])
            + f64::from(m[9])) as f32,
        (f64::from(hub.z) * f64::from(m[7])
            + f64::from(hub.y) * f64::from(m[4])
            + f64::from(m[1]) * f64::from(hub.x)
            + f64::from(m[10])) as f32,
        (f64::from(hub.z) * f64::from(m[8])
            + f64::from(m[2]) * f64::from(hub.x)
            + f64::from(hub.y) * f64::from(m[5])
            + f64::from(m[11])) as f32,
    );
    let down = Vec3::new(
        inp.axis_z.x * 1000.0_f32,
        inp.axis_z.y * 1000.0_f32,
        inp.axis_z.z * 1000.0_f32,
    );
    let q = Vec3::new(hub.x - down.x, hub.y - down.y, hub.z - down.z);
    let g = Vec3::new(
        (f64::from(q.y) * f64::from(m[3])
            + f64::from(q.z) * f64::from(m[6])
            + f64::from(q.x) * f64::from(m[0])
            + f64::from(m[9])) as f32,
        (f64::from(q.x) * f64::from(m[1])
            + f64::from(q.y) * f64::from(m[4])
            + f64::from(q.z) * f64::from(m[7])
            + f64::from(m[10])) as f32,
        (f64::from(q.y) * f64::from(m[5])
            + f64::from(q.x) * f64::from(m[2])
            + f64::from(q.z) * f64::from(m[8])
            + f64::from(m[11])) as f32,
    );
    let dir_a = Vec3::new(g.x - h.x, g.y - h.y, g.z - h.z).normalized();
    let n_a = inp.prev_normal;
    let n_b = inp.cur_normal;
    let mut d = Vec3::new(
        inp.p1.x - inp.p0.x,
        inp.p1.y - inp.p0.y,
        inp.p1.z - inp.p0.z,
    );
    let len = d.length();
    let c = if len < LINE_EPS {
        d = Vec3::new(
            inp.cur_point.x - inp.prev_point.x,
            inp.cur_point.y - inp.prev_point.y,
            inp.cur_point.z - inp.prev_point.z,
        )
        .normalized();
        let sum = Vec3::new(n_b.x + n_a.x, n_b.y + n_a.y, n_b.z + n_a.z);
        Vec3::new(sum.x * 0.5_f32, sum.y * 0.5_f32, sum.z * 0.5_f32)
    } else {
        d /= len as f32;
        let cr = Vec3::new(
            d.y * n_a.z - d.z * n_a.y,
            d.z * n_a.x - n_a.z * d.x,
            n_a.y * d.x - d.y * n_a.x,
        );
        Vec3::new(
            cr.y * d.z - cr.z * d.y,
            cr.z * d.x - cr.x * d.z,
            cr.x * d.y - cr.y * d.x,
        )
        .normalized()
    };

    let dot_ac = (f64::from(dir_a.x) * f64::from(c.x)
        + f64::from(dir_a.z) * f64::from(c.z)
        + f64::from(dir_a.y) * f64::from(c.y))
    .abs();
    if ge_or_unordered(dot_ac, LINE_EPS) {
        let mut nrm = c;
        let tn = nrm.dot(inp.p1 - h);
        let tt = (tn / nrm.dot(dir_a)) as f32;
        let at = h + dir_a.scale(tt);
        let r = inp.p1 - at;
        let dd = d.dot(r);
        if ge_or_unordered(dd, 0.0) && le_or_unordered(dd, len) {
            return WheelSegmentContactOutput {
                hit: i32::from(dir_a.dot(nrm) < 0.0),
                at,
                normal: nrm,
            };
        }
        let from = if dd < 0.0 && le_or_unordered(dd, len) {
            nrm = n_a;
            inp.p1
        } else {
            nrm = n_b;
            inp.p0
        };
        if nrm.dot(dir_a).abs() < LINE_EPS {
            return WheelSegmentContactOutput {
                hit: 1,
                at: h,
                normal: nrm,
            };
        }
        let tn2 = nrm.dot(from - h);
        let tt2 = (tn2 / nrm.dot(dir_a)) as f32;
        let at2 = h + dir_a.scale(tt2);
        return WheelSegmentContactOutput {
            hit: i32::from(dir_a.dot(nrm) < 0.0),
            at: at2,
            normal: nrm,
        };
    }

    let c2 = f64::from(c.x) * f64::from(c.x)
        + f64::from(c.y) * f64::from(c.y)
        + f64::from(c.z) * f64::from(c.z);
    if ge_or_unordered(c2, LINE_EPS) {
        return WheelSegmentContactOutput {
            hit: 1,
            at: inp.p0,
            normal: c,
        };
    }
    let at = if len < LINE_EPS {
        inp.p0
    } else {
        let v0 = Vec3::new(h.x - inp.p0.x, h.y - inp.p0.y, h.z - inp.p0.z);
        let behind0 = (f64::from(v0.z) * f64::from(d.z)
            + f64::from(v0.y) * f64::from(d.y)
            + f64::from(v0.x) * f64::from(d.x))
            < 0.0;
        let v1 = Vec3::new(h.x - inp.p1.x, h.y - inp.p1.y, h.z - inp.p1.z);
        let past1 = (f64::from(v1.z) * f64::from(d.z)
            + f64::from(v1.y) * f64::from(d.y)
            + f64::from(v1.x) * f64::from(d.x))
            > 0.0;
        let ahead = d.dot(h - inp.p1) > 0.0;
        if !past1 && !behind0 {
            h
        } else if behind0 && ahead {
            inp.p0
        } else {
            inp.p1
        }
    };
    let nrm = (n_a + n_b) / 2.0_f32;
    WheelSegmentContactOutput {
        hit: 1,
        at,
        normal: nrm,
    }
}

// ---------------------------------------------------------------------------
// Drive forces, tyre forces, force/torque summation, velocity limiting

/// Inputs for [`wheels_drive_forces`].
#[derive(Debug, Clone, Copy)]
pub struct WheelsDriveForcesInput {
    pub wheel_count: i32,
    pub brake_pedal_10716: f32,
    pub drive_force_7316: f32,
    pub fwd_speed_3528: f32,
    pub mat16_row1: Vec3, // offsets 28, 32, 36
    pub ground_forward_2616: Vec3,
    pub airborne_6564: [i16; MAX_WHEELS],
    pub driving_7092: [i32; MAX_WHEELS],
    pub surface_grip_9840: [f32; MAX_WHEELS],
    pub normal_load_3360: [f32; MAX_WHEELS],
    pub slip_cos_6780: [f32; MAX_WHEELS],
    pub drive_load_7320: [f32; MAX_WHEELS],
    pub speed_6500: [f32; MAX_WHEELS],
    pub contact_dir_6404: [Vec3; MAX_WHEELS],
    pub wheel_fwd_2724: [Vec3; MAX_WHEELS],
    pub roll_dir_2628: [Vec3; MAX_WHEELS],
    /// STO ABS upgrade (`v.ramps_21152[5].range != 0`, `DEV-011`): prevents brake wheel lockup
    /// above `1.0 m/s` (`3.6 km/h`).
    pub abs_fitted: bool,
}

/// In-out state mutated by [`wheels_drive_forces`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelsDriveForcesState {
    pub braking_6844: i32,
    pub locked_6612: [i32; MAX_WHEELS],
    pub wheel_slip_6596: [i8; MAX_WHEELS],
    pub wheel_spin_3772: [f32; MAX_WHEELS],
    pub brake_force_8628: [Vec3; MAX_WHEELS],
    pub drive_force_8340: [Vec3; MAX_WHEELS],
    pub side_force_8436: [Vec3; MAX_WHEELS],
    pub fwd_force_8532: [Vec3; MAX_WHEELS],
    pub grip_flags: GripFlagsState,
}

/// Computes per-wheel drive/brake forces and slip/lock states (`Wheels_DriveForces`).
pub fn wheels_drive_forces(inp: &WheelsDriveForcesInput, st: &mut WheelsDriveForcesState) -> f32 {
    st.braking_6844 = i32::from(f64::from(inp.brake_pedal_10716) > TG_0_1);
    let n = clamp_wheels(inp.wheel_count);
    let mut total = 0.0_f32;
    let mut load = [0.0_f32; MAX_WHEELS];
    let mut drive = [0.0_f32; MAX_WHEELS];
    let mut brake = [0.0_f32; MAX_WHEELS];
    let mut grip = [0.0_f32; MAX_WHEELS];

    for i in 0..n {
        st.locked_6612[i] = 0;
        st.brake_force_8628[i] = Vec3::ZERO;
        st.drive_force_8340[i] = Vec3::ZERO;
    }

    let mut sum = 0.01_f32;
    for i in 0..n {
        if inp.airborne_6564[i] != 0 {
            continue;
        }
        load[i] = inp.surface_grip_9840[i] * inp.normal_load_3360[i];
        if inp.driving_7092[i] != 0 {
            sum += load[i];
        }
    }

    let row1 = inp.mat16_row1;
    let gf = inp.ground_forward_2616;
    let slip_scale = f32::from_bits(0x3dcc_cccd); // 0.1f

    for i in 0..n {
        if inp.airborne_6564[i] != 0 {
            continue;
        }
        let dir = inp.contact_dir_6404[i];
        if inp.driving_7092[i] != 0 {
            drive[i] = load[i] * inp.drive_force_7316 / sum;
        }
        let g = inp.slip_cos_6780[i] * load[i];
        grip[i] = g;
        if st.braking_6844 != 0 {
            let sgn = if inp.slip_cos_6780[i] < 0.0 {
                -1.0_f32
            } else {
                1.0_f32
            };
            brake[i] = sgn * inp.drive_load_7320[i] * inp.brake_pedal_10716;
        }
        let mut sg = 1.0_f32;
        if f64::from(row1.z) * f64::from(dir.z)
            + f64::from(row1.y) * f64::from(dir.y)
            + f64::from(row1.x) * f64::from(dir.x)
            < 0.0
        {
            brake[i] = -brake[i];
            sg = -1.0;
        }
        let mut d = drive[i] - brake[i];
        // Deviation DEV-011: working ABS caps braking demand above 1.0 m/s (3.6 km/h) to 90%
        // of wheel grip so wheels keep rolling and preserve cornering force.
        if inp.abs_fitted
            && f64::from(d).abs() > f64::from(g).abs()
            && f64::from(brake[i]).abs() > f64::from(drive[i]).abs()
            && f64::from(inp.fwd_speed_3528).abs() > 1.0
        {
            d = (0.9 * f64::from(g).abs()).copysign(f64::from(d)) as f32;
        }
        if f64::from(g).abs() < f64::from(d).abs() {
            if f64::from(drive[i]).abs() < f64::from(brake[i]).abs() {
                if f64::from(inp.fwd_speed_3528).abs() > 1.0 {
                    st.wheel_slip_6596[i] = 1;
                    st.locked_6612[i] = -1;
                }
                let k = if inp.speed_6500[i] < 1.0 {
                    -(inp.speed_6500[i] * load[i])
                } else {
                    -load[i]
                };
                st.brake_force_8628[i] = dir.scale(k);
                st.side_force_8436[i] = Vec3::ZERO;
                st.fwd_force_8532[i] = Vec3::ZERO;
                st.wheel_spin_3772[i] = 0.0;
                total = (f64::from(grip[i]).abs() + f64::from(total)) as f32;
            } else {
                st.wheel_slip_6596[i] = 1;
                st.side_force_8436[i] = st.side_force_8436[i].scale(slip_scale);
                st.fwd_force_8532[i] = st.fwd_force_8532[i].scale(slip_scale);
                let fw = inp.wheel_fwd_2724[i];
                if drive[i] > 0.0 {
                    st.drive_force_8340[i] = fw.scale(load[i]);
                    st.locked_6612[i] = 1;
                } else {
                    st.drive_force_8340[i] = fw.scale(-load[i]);
                    st.locked_6612[i] = -1;
                }
                total += brake[i];
            }
        } else {
            if f64::from(drive[i]).abs() < f64::from(brake[i]).abs() {
                brake[i] = -(sg * d);
                drive[i] = 0.0;
            } else {
                drive[i] = d;
                brake[i] = 0.0;
            }
            let fw = inp.roll_dir_2628[i];
            let m = Vec3::new(-fw.x, -fw.y, -fw.z);
            st.brake_force_8628[i] = m.scale(brake[i]);
            if f64::from(gf.z) * f64::from(fw.z)
                + f64::from(gf.y) * f64::from(fw.y)
                + f64::from(gf.x) * f64::from(fw.x)
                > 0.0
            {
                st.drive_force_8340[i] = fw.scale(drive[i]);
            } else {
                st.drive_force_8340[i] = fw.scale(-drive[i]);
            }
            total = (f64::from(brake[i]).abs() + f64::from(total)) as f32;
        }
    }

    body_update_grip(
        inp.wheel_count,
        &st.wheel_slip_6596,
        &inp.airborne_6564,
        &mut st.grip_flags,
    );
    total
}

/// Inputs for [`tyre_forces`].
#[derive(Debug, Clone, Copy)]
pub struct TyreForcesInput {
    pub wheel_count: i32,
    pub loads: [f32; MAX_WHEELS],
    pub full_sim_10088: i32,
    pub lateral_scale_674404: f32,
    pub speed_front_3532: f32,
    pub speed_rear_3536: f32,
    pub sin_outer_6736: f32,
    pub sin_inner_6740: f32,
    pub sin_diff_6744: f32,
    pub mass_9792: f32,
    pub rear_track_8056: f32,
    pub wheelbase_8032: f32,
    pub inv_frame_2304: Mat3x4,
    pub airborne_6564: [i16; MAX_WHEELS],
    pub locked_6612: [i32; MAX_WHEELS],
    pub steered_7124: [i32; MAX_WHEELS],
    pub surface_grip_9840: [f32; MAX_WHEELS],
    pub slip_angle_6704: [f32; MAX_WHEELS],
    pub slip_sin_6748: [f32; MAX_WHEELS],
    pub speed_6500: [f32; MAX_WHEELS],
    pub slip_side_2820: [Vec3; MAX_WHEELS],
    pub wheel_side_2916: [Vec3; MAX_WHEELS],
    pub body_contacts_6212: [Vec3; MAX_WHEELS],
}

/// Outputs for [`tyre_forces`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TyreForcesOutput {
    pub grip_limit_3328: [f32; MAX_WHEELS],
    pub side_force_8436: [Vec3; MAX_WHEELS],
    pub fwd_force_8532: [Vec3; MAX_WHEELS],
    pub wheel_slip_6596: [i8; MAX_WHEELS],
    pub grip_flags: GripFlagsState,
    pub force_sum_3192: Vec3,
    pub zero_3108: Vec3,
    pub torque_sum_3276: Vec3,
}

#[inline]
fn tf_dot(a: Vec3, b: Vec3) -> f64 {
    f64::from(a.z) * f64::from(b.z)
        + f64::from(a.y) * f64::from(b.y)
        + f64::from(a.x) * f64::from(b.x)
}

#[inline]
fn tf_rotate(inv: &Mat3x4, v: Vec3) -> Vec3 {
    let m = &inv.m;
    Vec3::new(
        (f64::from(m[6]) * f64::from(v.z)
            + f64::from(m[3]) * f64::from(v.y)
            + f64::from(m[0]) * f64::from(v.x)) as f32,
        (f64::from(m[1]) * f64::from(v.x)
            + f64::from(m[7]) * f64::from(v.z)
            + f64::from(m[4]) * f64::from(v.y)) as f32,
        (f64::from(m[2]) * f64::from(v.x)
            + f64::from(m[8]) * f64::from(v.z)
            + f64::from(m[5]) * f64::from(v.y)) as f32,
    )
}

/// Computes lateral and centripetal tyre forces and torque sum (`Tyre_Forces`).
#[must_use]
pub fn tyre_forces(inp: &TyreForcesInput, mut grip_flags: GripFlagsState) -> TyreForcesOutput {
    let n = clamp_wheels(inp.wheel_count);
    grip_flags.front_ok_6644 = 1;
    grip_flags.rear_ok_6648 = 1;
    let params = TyreGripParams::default();

    let mut grip_limit = [0.0_f32; MAX_WHEELS];
    let mut side_force = [Vec3::ZERO; MAX_WHEELS];
    let mut fwd_force = [Vec3::ZERO; MAX_WHEELS];
    let mut wheel_slip = [0_i8; MAX_WHEELS];
    let mut f = [0.0_f32; MAX_WHEELS];

    for i in 0..n {
        grip_limit[i] =
            (f64::from(inp.surface_grip_9840[i]) * f64::from(inp.loads[i]).abs()) as f32;
    }
    for i in 0..n {
        if inp.airborne_6564[i] == 0 {
            let g = tyre_grip(
                7,
                f64::from(inp.slip_angle_6704[i]).abs() as f32,
                f64::from(inp.speed_front_3532).abs() as f32,
                &params,
            ) as f32;
            f[i] = g * grip_limit[i];
            if inp.full_sim_10088 == 0 {
                f[i] *= inp.lateral_scale_674404;
            }
            if inp.speed_6500[i] < 1.0 {
                f[i] *= inp.speed_6500[i];
            }
        } else {
            f[i] = 0.0;
        }
        side_force[i] = inp.slip_side_2820[i].scale(f[i]);
        wheel_slip[i] = i8::from(
            f64::from(inp.slip_sin_6748[i]).abs() > TF_SLIP_THRESH
                && f64::from(inp.speed_6500[i]) > 0.5,
        );
    }

    body_update_grip(
        inp.wheel_count,
        &wheel_slip,
        &inp.airborne_6564,
        &mut grip_flags,
    );
    if grip_flags.front_lost_6594 != 0 {
        grip_flags.front_ok_6644 = 0;
    }

    let a = (f64::from(inp.speed_front_3532)
        * f64::from(inp.speed_front_3532)
        * f64::from(inp.sin_inner_6740)
        * f64::from(inp.mass_9792)
        / f64::from(inp.rear_track_8056)) as f32;
    let b = (f64::from(inp.sin_diff_6744)
        * f64::from(inp.speed_rear_3536)
        * f64::from(inp.speed_rear_3536)
        * f64::from(inp.mass_9792)
        / f64::from(inp.rear_track_8056)) as f32;
    let r = if f64::from(inp.sin_outer_6736).abs() > TF_0_01 {
        inp.sin_inner_6740 / inp.sin_outer_6736
    } else {
        inp.rear_track_8056 / inp.wheelbase_8032
    };
    let mut drv = f64::from(a) * f64::from(r);
    let mut brk = f64::from(r) * f64::from(b);
    if inp.wheel_count == 6 {
        brk *= 0.5;
    }
    if inp.wheel_count == 8 {
        drv *= 0.5;
    }
    for i in 0..n {
        if inp.airborne_6564[i] != 0 {
            continue;
        }
        f[i] = if inp.steered_7124[i] != 0 {
            drv as f32
        } else {
            brk as f32
        };
        let lim = grip_limit[i];
        if f64::from(lim) < f64::from(f[i]).abs() {
            f[i] = if f[i] > 0.0 { lim } else { -lim };
        }
    }

    let mut force_sum = Vec3::ZERO;
    let mut torque_sum = Vec3::ZERO;
    for i in 0..n {
        let dir = inp.wheel_side_2916[i];
        let sd = side_force[i];
        let mut fw = Vec3::ZERO;
        if inp.airborne_6564[i] == 0 && inp.locked_6612[i] == 0 {
            fw = dir.scale(f[i]);
            if tf_dot(fw, sd) > 0.0 {
                let d1 = tf_dot(dir, sd) as f32;
                let g = tyre_grip(
                    7,
                    f64::from(inp.slip_angle_6704[i]).abs() as f32,
                    f64::from(inp.speed_front_3532).abs() as f32,
                    &params,
                );
                let d2 = (tf_dot(dir, fw) * g) as f32;
                let x = if wheel_slip[i] != 0 || f64::from(d2).abs() < f64::from(d1).abs() {
                    0.0_f64
                } else {
                    f64::from(d2) - f64::from(d1)
                };
                fw = dir.scale(x as f32);
            } else {
                fw = Vec3::ZERO;
            }
        }
        fwd_force[i] = fw;
        force_sum += fw;
        let rv = tf_rotate(&inp.inv_frame_2304, fw);
        let arm = inp.body_contacts_6212[i];
        let q = Vec3::new(
            (f64::from(rv.z) * f64::from(arm.y) - f64::from(rv.y) * f64::from(arm.z)) as f32,
            (f64::from(rv.x) * f64::from(arm.z) - f64::from(rv.z) * f64::from(arm.x)) as f32,
            (f64::from(rv.y) * f64::from(arm.x) - f64::from(rv.x) * f64::from(arm.y)) as f32,
        );
        torque_sum += q;
    }

    body_update_grip(
        inp.wheel_count,
        &wheel_slip,
        &inp.airborne_6564,
        &mut grip_flags,
    );
    TyreForcesOutput {
        grip_limit_3328: grip_limit,
        side_force_8436: side_force,
        fwd_force_8532: fwd_force,
        wheel_slip_6596: wheel_slip,
        grip_flags,
        force_sum_3192: force_sum,
        zero_3108: Vec3::ZERO,
        torque_sum_3276: torque_sum,
    }
}

/// Inputs for [`wheels_force_torque`].
#[derive(Debug, Clone, Copy)]
pub struct WheelsForceTorqueInput {
    pub wheel_count: i32,
    pub full_sim_10088: i32,
    pub lateral_scale_674404: f32,
    pub axis_z: Vec3,
    pub inv_frame_2304: Mat3x4,
    pub airborne_6564: [i16; MAX_WHEELS],
    pub drag_force_3848: [Vec3; MAX_WHEELS],
    pub side_force_8436: [Vec3; MAX_WHEELS],
    pub brake_force_8628: [Vec3; MAX_WHEELS],
    pub body_contacts_6212: [Vec3; MAX_WHEELS],
    pub arm_drop_3944: [f32; MAX_WHEELS],
}

/// Sums total wheel force and torque (`Wheels_ForceTorque`).
#[must_use]
pub fn wheels_force_torque(inp: &WheelsForceTorqueInput) -> (Vec3, Vec3) {
    let n = clamp_wheels(inp.wheel_count);
    let r = &inp.inv_frame_2304.m;
    let mut f = Vec3::ZERO;
    let mut t = Vec3::ZERO;

    if inp.full_sim_10088 != 0 {
        for i in 0..n {
            let (a, b, c) = if inp.airborne_6564[i] == 0 {
                (
                    inp.drag_force_3848[i],
                    inp.side_force_8436[i],
                    inp.brake_force_8628[i],
                )
            } else {
                (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
            };
            let sx = f64::from(a.x) + f64::from(c.x);
            let sy = (f64::from(a.y) + f64::from(c.y)) as f32;
            let sz = (f64::from(a.z) + f64::from(c.z)) as f32;
            let sum = Vec3::new(
                (f64::from(b.x) + sx) as f32,
                (f64::from(sy) + f64::from(b.y)) as f32,
                (f64::from(sz) + f64::from(b.z)) as f32,
            );
            f += sum;
            let cr = c.transform_dir(&inp.inv_frame_2304);
            let br = b.transform_dir(&inp.inv_frame_2304);
            let ar = Vec3::new(
                (f64::from(a.x) * f64::from(r[0])
                    + f64::from(a.y) * f64::from(r[3])
                    + f64::from(a.z) * f64::from(r[6])) as f32,
                (f64::from(a.y) * f64::from(r[4])
                    + f64::from(a.z) * f64::from(r[7])
                    + f64::from(a.x) * f64::from(r[1])) as f32,
                (f64::from(a.y) * f64::from(r[5])
                    + f64::from(a.z) * f64::from(r[8])
                    + f64::from(a.x) * f64::from(r[2])) as f32,
            );
            let d = f64::from(inp.arm_drop_3944[i]);
            let dz = Vec3::new(
                (d * f64::from(inp.axis_z.x)) as f32,
                (d * f64::from(inp.axis_z.y)) as f32,
                (d * f64::from(inp.axis_z.z)) as f32,
            );
            let q = inp.body_contacts_6212[i];
            let p = Vec3::new(
                (f64::from(dz.x) + f64::from(q.x)) as f32,
                (f64::from(dz.y) + f64::from(q.y)) as f32,
                (f64::from(dz.z) + f64::from(q.z)) as f32,
            );
            let v84 = Vec3::new(
                (f64::from(p.y) * f64::from(cr.z) - f64::from(p.z) * f64::from(cr.y)) as f32,
                (f64::from(p.z) * f64::from(cr.x) - f64::from(p.x) * f64::from(cr.z)) as f32,
                (f64::from(p.x) * f64::from(cr.y) - f64::from(p.y) * f64::from(cr.x)) as f32,
            );
            let v120 = Vec3::new(
                (f64::from(p.y) * f64::from(br.z) - f64::from(p.z) * f64::from(br.y)) as f32,
                (f64::from(p.z) * f64::from(br.x) - f64::from(p.x) * f64::from(br.z)) as f32,
                (f64::from(p.x) * f64::from(br.y) - f64::from(p.y) * f64::from(br.x)) as f32,
            );
            let v96 = Vec3::new(
                (f64::from(ar.z) * f64::from(p.y) - f64::from(ar.y) * f64::from(p.z)) as f32,
                (f64::from(ar.x) * f64::from(p.z) - f64::from(ar.z) * f64::from(p.x)) as f32,
                (f64::from(ar.y) * f64::from(p.x) - f64::from(ar.x) * f64::from(p.y)) as f32,
            );
            let v108 = Vec3::new(
                (f64::from(v84.x) + f64::from(v120.x)) as f32,
                (f64::from(v84.y) + f64::from(v120.y)) as f32,
                (f64::from(v84.z) + f64::from(v120.z)) as f32,
            );
            let v72 = Vec3::new(
                (f64::from(v108.x) + f64::from(v96.x)) as f32,
                (f64::from(v108.y) + f64::from(v96.y)) as f32,
                (f64::from(v108.z) + f64::from(v96.z)) as f32,
            );
            t += v72;
        }
        return (f, t);
    }

    for i in 0..n {
        let (a, b, c) = if inp.airborne_6564[i] == 0 {
            (
                inp.brake_force_8628[i],
                inp.side_force_8436[i],
                inp.drag_force_3848[i],
            )
        } else {
            (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
        };
        f += (a + c) + b;
        let ra = a.transform_dir(&inp.inv_frame_2304);
        t += inp.body_contacts_6212[i].cross(ra);
    }
    let mut acc = Vec3::ZERO;
    for i in 0..n {
        let v = if inp.airborne_6564[i] == 0 {
            inp.side_force_8436[i]
        } else {
            Vec3::ZERO
        };
        let rv = v.transform_dir(&inp.inv_frame_2304);
        acc += inp.body_contacts_6212[i].cross(rv);
    }
    let denom = (f64::from(inp.lateral_scale_674404) * f64::from(inp.lateral_scale_674404)) as f32;
    let q = acc / denom;
    t += q;
    (f, t)
}

/// Inputs for [`body_limit_change`].
#[derive(Debug, Clone, Copy)]
pub struct BodyLimitChangeInput {
    pub all_airborne_6580: u8,
    pub mass_9792: f32,
    pub prev_contact_force_3228: Vec3,
    pub lean_vel_220: Vec3,
    pub ground_normal_208: Vec3,
    pub vel_64: Vec3,
    pub inv_frame_2304: Mat3x4,
    pub lean_spin_232: Vec3,
    pub inertia_8008: Vec3,
    pub sin_outer_6736: f32,
    pub proj_speed_3524: f32,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
    pub q: Vec3,
    pub k: f32,
}

/// Outputs for [`body_limit_change`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyLimitChangeOutput {
    pub dv: Vec3,
    pub dw: Vec3,
    pub e: Vec3,
    pub reset_motion: bool,
}

#[inline]
fn vl_mul(a: Vec3, k: f64) -> Vec3 {
    Vec3::new(
        (f64::from(a.x) * k) as f32,
        (f64::from(a.y) * k) as f32,
        (f64::from(a.z) * k) as f32,
    )
}

#[inline]
fn vl_sum(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        (f64::from(a.x) + f64::from(b.x)) as f32,
        (f64::from(a.y) + f64::from(b.y)) as f32,
        (f64::from(a.z) + f64::from(b.z)) as f32,
    )
}

#[inline]
fn vl_cut(v: &mut Vec3, a: f64, b: f64) {
    *v = v.scale((a / (a - b)) as f32);
}

/// Limits velocity and spin changes so contact forces do not reverse motion
/// (`Body_LimitChange`). When `reset_motion` triggers, the angular limiter
/// uses `f3524 = 0.0` (matching C++ `Body_ResetMotion(s)` before the angular section).
#[must_use]
pub fn body_limit_change(
    inp: &BodyLimitChangeInput,
    mut dv: Vec3,
    mut dw: Vec3,
    mut e: Vec3,
) -> BodyLimitChangeOutput {
    if inp.all_airborne_6580 != 0 {
        return BodyLimitChangeOutput {
            dv,
            dw,
            e,
            reset_motion: false,
        };
    }

    let mut reset_motion = false;
    let mut done = false;
    if f64::from(e.x) * f64::from(e.x)
        + f64::from(e.y) * f64::from(e.y)
        + f64::from(e.z) * f64::from(e.z)
        == 0.0
    {
        let m = f64::from(inp.mass_9792);
        let cf = inp.prev_contact_force_3228;
        let v2 = f64::from(cf.z) * f64::from(cf.z)
            + f64::from(cf.y) * f64::from(cf.y)
            + f64::from(cf.x) * f64::from(cf.x);
        if m * m * TG_0_1 > v2 {
            dv = Vec3::ZERO;
            e = Vec3::ZERO;
            reset_motion = true;
            done = true;
        }
    }

    if !done {
        let inv = 1.0_f32 / inp.mass_9792;
        let n = inp.lean_vel_220.normalized();
        let c = inp.ground_normal_208.cross(n);
        let u = c.normalized();
        let t = u.cross(n);
        let v = inp.vel_64;

        let d = f64::from(v.y) * f64::from(n.y)
            + f64::from(v.z) * f64::from(n.z)
            + f64::from(v.x) * f64::from(n.x);
        let v72 = vl_mul(n, d);
        let d = f64::from(v.z) * f64::from(u.z)
            + f64::from(v.y) * f64::from(u.y)
            + f64::from(u.x) * f64::from(v.x);
        let v108 = vl_mul(u, d);
        let d = f64::from(v.y) * f64::from(t.y)
            + f64::from(v.z) * f64::from(t.z)
            + f64::from(v.x) * f64::from(t.x);
        let v96 = vl_mul(t, d);

        let d = f64::from(n.z) * f64::from(dv.z)
            + f64::from(n.y) * f64::from(dv.y)
            + f64::from(dv.x) * f64::from(n.x);
        let mut v144 = vl_mul(n, d);
        let d = f64::from(u.z) * f64::from(dv.z)
            + f64::from(u.y) * f64::from(dv.y)
            + f64::from(dv.x) * f64::from(u.x);
        let mut v84 = vl_mul(u, d);
        let d = f64::from(dv.x) * f64::from(t.x)
            + f64::from(t.y) * f64::from(dv.y)
            + f64::from(t.z) * f64::from(dv.z);
        let mut v132 = vl_mul(t, d);

        let kk = f64::from(inv) * f64::from(inp.k);
        let kf = kk as f32;
        let v60 = vl_sum(v72, vl_mul(v144, kk));
        let v120 = vl_sum(v108, vl_mul(v84, f64::from(kf)));
        let v208 = vl_sum(v96, vl_mul(v132, f64::from(kf)));

        if f64::from(v60.y) * f64::from(v72.y)
            + f64::from(v60.z) * f64::from(v72.z)
            + f64::from(v60.x) * f64::from(v72.x)
            < 0.0
        {
            let a1 = f64::from(v72.y) * f64::from(n.y)
                + f64::from(v72.z) * f64::from(n.z)
                + f64::from(v72.x) * f64::from(n.x);
            let b1 = f64::from(v60.y) * f64::from(n.y)
                + f64::from(v60.z) * f64::from(n.z)
                + f64::from(v60.x) * f64::from(n.x);
            vl_cut(&mut v144, a1, b1);
        }
        if f64::from(v120.x) * f64::from(v108.x)
            + f64::from(v120.y) * f64::from(v108.y)
            + f64::from(v120.z) * f64::from(v108.z)
            < 0.0
        {
            let a1 = f64::from(v108.z) * f64::from(u.z)
                + f64::from(v108.y) * f64::from(u.y)
                + f64::from(v108.x) * f64::from(u.x);
            let b1 = f64::from(v120.z) * f64::from(u.z)
                + f64::from(v120.y) * f64::from(u.y)
                + f64::from(v120.x) * f64::from(u.x);
            vl_cut(&mut v84, a1, b1);
        }
        if f64::from(v208.x) * f64::from(v96.x)
            + f64::from(v208.y) * f64::from(v96.y)
            + f64::from(v208.z) * f64::from(v96.z)
            < 0.0
        {
            let a1 = f64::from(v96.x) * f64::from(t.x)
                + f64::from(v96.y) * f64::from(t.y)
                + f64::from(v96.z) * f64::from(t.z);
            let b1 = f64::from(v208.x) * f64::from(t.x)
                + f64::from(v208.y) * f64::from(t.y)
                + f64::from(v208.z) * f64::from(t.z);
            vl_cut(&mut v132, a1, b1);
        }
        dv = vl_sum(vl_sum(v84, v144), v132);
    }

    let m = &inp.inv_frame_2304.m;
    let q = inp.q;
    let v84 = Vec3::new(
        (f64::from(m[3]) * f64::from(q.y)
            + f64::from(m[6]) * f64::from(q.z)
            + f64::from(m[0]) * f64::from(q.x)) as f32,
        (f64::from(m[4]) * f64::from(q.y)
            + f64::from(m[7]) * f64::from(q.z)
            + f64::from(m[1]) * f64::from(q.x)) as f32,
        (f64::from(m[5]) * f64::from(q.y)
            + f64::from(m[8]) * f64::from(q.z)
            + f64::from(m[2]) * f64::from(q.x)) as f32,
    );
    let a = if inp.lean_spin_232.length() < LINE_EPS {
        inp.axis_z
    } else {
        inp.lean_spin_232
    };
    let w = a.mul_components(inp.inertia_8008);
    let n = w.normalized();
    let u = inp.axis_y.cross(n).normalized();
    let t = n.cross(u);

    let v120 = n.scale(n.dot(v84) as f32);
    let v96 = u.scale(u.dot(v84) as f32);
    let v108 = t.scale(t.dot(v84) as f32);
    let mut v144 = n.scale(dw.dot(n) as f32);
    let mut v168 = u.scale(dw.dot(u) as f32);
    let mut v72 = t.scale(dw.dot(t) as f32);

    let v48 = v120 + v144.scale(inp.k);
    let v24 = v108 + v72.scale(inp.k);
    let v36 = v96 + v168.scale(inp.k);

    let d1 = v120.dot(v120) as f32;
    let d2 = v120.dot(v48);
    if -f64::from(d1) * 0.25 > d2 && d2 > f64::from(d1) * f64::from(VL_NEG_9_0) {
        let proj_speed = if reset_motion {
            0.0_f32
        } else {
            inp.proj_speed_3524
        };
        let r = if f64::from(inp.sin_outer_6736).abs() * f64::from(proj_speed) > TG_0_1 {
            VL_NEG_1_4 / f64::from(inp.k)
        } else {
            VL_NEG_1_0 / f64::from(inp.k)
        };
        v144 = v120.scale(r as f32);
    }
    if e.dot(e) < 1.0 {
        if v36.dot(v96) < 0.0 {
            let a1 = u.dot(v96) as f32;
            vl_cut(&mut v168, f64::from(a1), u.dot(v36));
        }
        if v24.dot(v108) < 0.0 {
            let a1 = t.dot(v108) as f32;
            vl_cut(&mut v72, f64::from(a1), t.dot(v24));
        }
    }
    dw = (v144 + v168) + v72;

    BodyLimitChangeOutput {
        dv,
        dw,
        e,
        reset_motion,
    }
}

// ---------------------------------------------------------------------------
// Wheels_FrameSpin

/// Out-of-range angle error reported by [`wheels_frame_spin`] so C++ invokes
/// `Angle_F2Pi` with the exact retail diagnostic string (`g_wvRun1..7`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSpinAngleError {
    /// Site `1..=7` matching `g_wvRun1..7`.
    pub site: i32,
    pub wheel_idx: usize,
    pub bad_angle: f32,
}

/// Inputs for [`wheels_frame_spin`].
#[derive(Debug, Clone, Copy)]
pub struct WheelsFrameSpinInput {
    pub dt: f32,
    pub gear_7196: i32,
    pub gear_ratio_cur: f32,
    pub rpm_7300: f32,
    pub torque_rpm_7304: f32,
    pub mass_9792: f32,
    pub drive_input: WheelsDriveForcesInput,
    pub contact_vel_6308: [Vec3; MAX_WHEELS],
    pub wheel_radii_7028: [f32; MAX_WHEELS],
}

/// In-out state mutated by [`wheels_frame_spin`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelsFrameSpinState {
    pub drive_state: WheelsDriveForcesState,
    pub wheel_angle_3740: [f32; MAX_WHEELS],
    pub ramp3: ControlRamp,
    pub ramp4: ControlRamp,
}

/// Advances wheel spins, drive forces, wheel angles, and engine/brake ramps
/// (`Wheels_FrameSpin`).
pub fn wheels_frame_spin(
    inp: &WheelsFrameSpinInput,
    st: &mut WheelsFrameSpinState,
) -> Result<(), FrameSpinAngleError> {
    let n = clamp_wheels(inp.drive_input.wheel_count);
    let dt = inp.dt;
    let e = WV_0_9.powf(f64::from(dt) * WV_10_0) as f32;

    for i in 0..n {
        let fw = inp.drive_input.wheel_fwd_2724[i];
        let cv = inp.contact_vel_6308[i];
        let v = -(((f64::from(fw.y) * f64::from(cv.y) + f64::from(cv.z) * f64::from(fw.z))
            + f64::from(cv.x) * f64::from(fw.x))
            / f64::from(inp.wheel_radii_7028[i])
            * f64::from(dt));
        if inp.drive_input.airborne_6564[i] != 0 {
            if inp.drive_input.driving_7092[i] != 0 && inp.gear_7196 != 1 {
                let raw = (f64::from(dt) * f64::from(inp.rpm_7300) / f64::from(inp.gear_ratio_cur))
                    as f32;
                st.drive_state.wheel_spin_3772[i] = angle_f2pi(raw).ok_or(FrameSpinAngleError {
                    site: 1,
                    wheel_idx: i,
                    bad_angle: raw,
                })?;
            } else {
                let raw = e * st.drive_state.wheel_spin_3772[i];
                st.drive_state.wheel_spin_3772[i] = angle_f2pi(raw).ok_or(FrameSpinAngleError {
                    site: 2,
                    wheel_idx: i,
                    bad_angle: raw,
                })?;
            }
        } else {
            let raw = v as f32;
            if gt_or_unordered(f64::from(raw).abs(), WV_8PI) {
                st.drive_state.wheel_spin_3772[i] = WV_8PI_F32;
            } else {
                st.drive_state.wheel_spin_3772[i] = angle_f2pi(raw).ok_or(FrameSpinAngleError {
                    site: 3,
                    wheel_idx: i,
                    bad_angle: raw,
                })?;
            }
        }
    }

    let drive = wheels_drive_forces(&inp.drive_input, &mut st.drive_state);

    for i in 0..n {
        let mut w = st.drive_state.wheel_spin_3772[i];
        if st.drive_state.locked_6612[i] != 0 {
            let sign = if inp.gear_7196 != 0 {
                1.0_f64
            } else {
                -1.0_f64
            };
            let x = f64::from(inp.rpm_7300) * f64::from(TG_6_0)
                / f64::from(inp.torque_rpm_7304)
                / f64::from(inp.wheel_radii_7028[i])
                * f64::from(dt);
            let raw = ((-f64::from(w).abs() - x) * sign) as f32;
            w = angle_f2pi(raw).ok_or(FrameSpinAngleError {
                site: 4,
                wheel_idx: i,
                bad_angle: raw,
            })?;
        }
        w = angle_f2pi(w).ok_or(FrameSpinAngleError {
            site: 5,
            wheel_idx: i,
            bad_angle: w,
        })?;
        st.drive_state.wheel_spin_3772[i] = w;

        let a_in = st.wheel_angle_3740[i];
        let r = f64::from(angle_f2pi(a_in).ok_or(FrameSpinAngleError {
            site: 6,
            wheel_idx: i,
            bad_angle: a_in,
        })?);
        let next_a = (r + f64::from(w)) as f32;
        st.wheel_angle_3740[i] = angle_f2pi(next_a).ok_or(FrameSpinAngleError {
            site: 7,
            wheel_idx: i,
            bad_angle: next_a,
        })?;
    }

    if st.drive_state.braking_6844 != 0 {
        let a = f64::from(inp.drive_input.fwd_speed_3528).abs();
        // C++: drive / (mass * 10.0f) is f32 before widening to f64
        let v = f64::from(drive / (inp.mass_9792 * 10.0_f32)) * a / (a + WV_5_0) * f64::from(dt);
        let k = v as f32;
        st.ramp3.down(k);
        st.ramp4.down(k);
        if le_or_unordered(st.ramp4.value(), 0.0) {
            st.ramp3.set_position(0.0);
        }
    } else {
        st.ramp4
            .down((f64::from(dt) * f64::from(WV_NEG_5_0)) as f32);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Car_PedalStep

/// Inputs for [`car_pedal_step`].
#[derive(Debug, Clone, Copy)]
pub struct CarPedalStepInput {
    pub frame_dt: f32,
    pub game_time: f64,
    pub key_up_9986: u8,
    pub key_down_9987: u8,
    pub key_hold_9985: u8,
    pub prev_hold_6944: i32,
    pub is_player_10048: u16,
    pub flag_10060: i32,
    pub cruise_9990: u16,
    pub cruise_target_10012: f32,
    pub pedal_sens_10020: f32,
    pub grip_ease_10024: f32,
    pub pedal_10720: f32,
    pub cruise_easing_10728: i32,
    pub fwd_speed_3528: f32,
    pub speed_3520: f32,
    pub mean_grip_9904: f32,
    pub steer_k_9788: f32,
    pub wheelbase_8032: f32,
    pub time_up_10032: f64,
    pub time_down_10040: f64,
    pub saved_up_6936: f32,
    pub saved_down_6940: f32,
    pub rev_state_10008: i16,
    pub rev_key_10010: u16,
    pub brake_key_10006: u16,
    pub pd_scale_67484c: f32,
}

/// Outputs for [`car_pedal_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarPedalStepOutput {
    pub cruise_target_10012: f32,
    pub pedal_10720: f32,
    pub cruise_easing_10728: i32,
    pub time_up_10032: f64,
    pub time_down_10040: f64,
    pub saved_up_6936: f32,
    pub saved_down_6940: f32,
    pub prev_hold_6944: i32,
    pub rev_state_10008: i16,
    pub brake_key_10006: u16,
    pub brake_active_15440: i32,
    pub write_pd_scale_67484c: bool,
    pub pd_scale_67484c: f32,
}

#[inline]
fn pd_push(game_time: f64, t0: f64, dt: f32, fwd_speed: f32, sens: f32, pd_scale: f32) -> f64 {
    let t = game_time - t0 + PD_0_2;
    let q = PD_1_0 / (f64::from(fwd_speed).abs() * PD_0_25 + PD_1_0);
    t * q * f64::from(sens) * f64::from(dt) * f64::from(PD_20_0_F32) * f64::from(pd_scale)
}

/// Eases steering/pedal input, cruise target, hold timestamps, and reverse state
/// (`Car_PedalStep`, preceding the `Car_DriveStep` call).
#[must_use]
pub fn car_pedal_step(inp: &CarPedalStepInput) -> CarPedalStepOutput {
    let dt = inp.frame_dt;
    let up = inp.key_up_9986;
    let down = inp.key_down_9987;
    let cruise = up == 0 && down == 0 && inp.cruise_9990 != 0;
    let dir = i32::from(up) - i32::from(down);

    let mut time_up = inp.time_up_10032;
    let mut time_down = inp.time_down_10040;
    if i32::from(inp.key_hold_9985) != inp.prev_hold_6944
        && (inp.is_player_10048 != 0 || inp.flag_10060 != 0)
    {
        time_down = inp.game_time - f64::from(dt);
        time_up = inp.game_time - f64::from(dt);
    }

    let k = if f64::from(inp.grip_ease_10024) < PD_0_05 {
        1.0_f32
    } else if gt_or_unordered(f64::from(inp.grip_ease_10024), PD_0_95) {
        0.1_f32
    } else {
        (f64::from(1.0_f32 - inp.grip_ease_10024) * PD_0_99 + PD_0_01).powf(f64::from(dt) * PD_10_0)
            as f32
    };

    let mut cruise_target = inp.cruise_target_10012;
    let mut pedal = inp.pedal_10720;
    let mut cruise_easing = inp.cruise_easing_10728;
    let mut write_pd_scale = false;
    let mut pd_scale = inp.pd_scale_67484c;

    if cruise {
        cruise_target = ((f64::from(inp.pedal_sens_10020 + inp.pedal_sens_10020) + PD_0_2)
            * f64::from(cruise_target)) as f32;
        for _ in 0..2 {
            if gt_or_unordered(cruise_target, 1.0) {
                cruise_target = 1.0;
            }
            if cruise_target < -1.0 {
                cruise_target = -1.0;
            }
        }
        if cruise_easing != 0 {
            pedal = (f64::from(cruise_target - pedal) * f64::from(1.0_f32 - k) + f64::from(pedal))
                as f32;
            if gt_or_unordered(
                f64::from(dt) * PD_0_5,
                f64::from(pedal - cruise_target).abs(),
            ) {
                cruise_easing = 0;
            }
        } else {
            pedal = cruise_target;
        }
    } else {
        let a = f64::from(inp.fwd_speed_3528).abs();
        let mut c = (PD_20_0 / (a + PD_20_0)) as f32;
        cruise_easing = 1;
        if inp.is_player_10048 != 0 && inp.key_hold_9985 == 0 {
            let v = if a < PD_0_1 {
                1.0_f64
            } else {
                let x = f64::from(inp.speed_3520);
                // C++: PF(9904) * PF(9788) * PF(8032) is f32 product widened to f64
                let y = f64::from(inp.mean_grip_9904 * inp.steer_k_9788 * inp.wheelbase_8032);
                (y / (x * x)).atan2(1.0) * PD_1_5
            };
            c = v as f32;
            if gt_or_unordered(v, PD_1_0) {
                c = 1.0;
            }
        }
        write_pd_scale = true;
        if inp.key_hold_9985 != 0 {
            c = 1.0;
            pd_scale = 2.0;
        } else {
            pd_scale = PD_DEFAULT_SCALE;
        }

        if !(up == 1 && down == 1) {
            if up == 0 && down == 0 {
                pedal *= k;
            } else if up != 0 {
                let r = pd_push(
                    inp.game_time,
                    time_up,
                    dt,
                    inp.fwd_speed_3528,
                    inp.pedal_sens_10020,
                    pd_scale,
                );
                if pedal < 0.0 {
                    // C++: double w = k * PF(10720); -> f32 multiply widened to f64
                    let w = f64::from(k * pedal);
                    pedal = (w.abs() * f64::from(dt) + w) as f32;
                    if gt_or_unordered(pedal, 0.0) {
                        pedal = 0.0;
                    }
                    pedal = (r + f64::from(pedal)) as f32;
                    if gt_or_unordered(pedal, c) {
                        pedal = c;
                    }
                } else if inp.key_hold_9985 == 0 && dt + c < pedal {
                    if gt_or_unordered(pedal, 1.0) {
                        pedal = 1.0;
                    }
                    pedal -= dt;
                    let v = pedal;
                    if gt_or_unordered(v, c - dt) && v < c {
                        pedal = c;
                    }
                } else {
                    pedal = (r + f64::from(pedal)) as f32;
                    if gt_or_unordered(pedal, c) {
                        pedal = c;
                    }
                }
            } else {
                let r = pd_push(
                    inp.game_time,
                    time_down,
                    dt,
                    inp.fwd_speed_3528,
                    inp.pedal_sens_10020,
                    pd_scale,
                );
                let nc = -c;
                if gt_or_unordered(pedal, 0.0) {
                    let w = f64::from(k * pedal);
                    pedal = (w - w.abs() * f64::from(dt)) as f32;
                    if pedal < 0.0 {
                        pedal = 0.0;
                    }
                    pedal = (f64::from(pedal) - r) as f32;
                    if pedal < nc {
                        pedal = nc;
                    }
                } else if inp.key_hold_9985 == 0 && gt_or_unordered(nc - dt, pedal) {
                    if pedal < -1.0 {
                        pedal = -1.0;
                    }
                    pedal += dt;
                    let v = pedal;
                    if v < dt - c && gt_or_unordered(v, nc) {
                        pedal = nc;
                    }
                } else {
                    pedal = (f64::from(pedal) - r) as f32;
                    if pedal < nc {
                        pedal = nc;
                    }
                }
            }
        }
    }

    let mut saved_up = inp.saved_up_6936;
    let mut saved_down = inp.saved_down_6940;
    if dir <= 0 {
        time_up = inp.game_time;
        saved_up = pedal;
    }
    if dir >= 0 {
        time_down = inp.game_time;
        saved_down = pedal;
    }

    let mut rev_state = inp.rev_state_10008;
    if inp.rev_key_10010 != 0 {
        if rev_state == 0 {
            rev_state = 3;
        } else if rev_state == 2 {
            rev_state = 1;
        }
    } else if rev_state == 1 {
        rev_state = 0;
    } else if rev_state == 3 {
        rev_state = 2;
    }

    let mut brake_key = inp.brake_key_10006;
    let brake_active = if rev_state >= 2 {
        brake_key = 1;
        1
    } else {
        0
    };

    CarPedalStepOutput {
        cruise_target_10012: cruise_target,
        pedal_10720: pedal,
        cruise_easing_10728: cruise_easing,
        time_up_10032: time_up,
        time_down_10040: time_down,
        saved_up_6936: saved_up,
        saved_down_6940: saved_down,
        prev_hold_6944: i32::from(inp.key_hold_9985),
        rev_state_10008: rev_state,
        brake_key_10006: brake_key,
        brake_active_15440: brake_active,
        write_pd_scale_67484c: write_pd_scale,
        pd_scale_67484c: pd_scale,
    }
}

// ---------------------------------------------------------------------------
// Unit tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_ramp_layout_and_ranges() {
        assert_eq!(core::mem::size_of::<ControlRamp>(), 52);
        let mut r = ControlRamp::new();
        assert_eq!(r.position(), 1.0);
        assert_eq!(r.high(), 1.0);
        assert_eq!(r.value(), 1.0);

        // Rising range
        r.set_range(0, 10.0, 20.0, 2.0);
        assert_eq!(r.count, 1);
        assert_eq!(r.rate[0], 0.5);
        r.set_value(15.0);
        assert!((r.position() - 0.5).abs() < 1e-6);
        assert!((r.value() - 15.0).abs() < 1e-6);
        r.set_value(100.0);
        assert_eq!(r.position(), 1.0);
        r.set_value(-5.0);
        assert_eq!(r.position(), 0.0);

        // Falling range (lo > hi)
        r.set_range(1, 30.0, 10.0, 0.0);
        assert_eq!(r.count, 2);
        assert_eq!(r.rate[1], 0.0);
        r.range = 1;
        r.set_value(20.0);
        assert!((r.position() - 0.5).abs() < 1e-6);
        r.set_value(50.0);
        assert_eq!(r.position(), 0.0);
        r.set_value(0.0);
        assert_eq!(r.position(), 1.0);

        // Degenerate lo == hi -> pos = 1.0
        r.set_range(2, 5.0, 5.0, 4.0);
        r.range = 2;
        r.set_value(5.0);
        assert_eq!(r.position(), 1.0);

        // Out-of-bounds range slot does not panic
        r.set_range(5, 0.0, 1.0, 1.0);
        r.range = -1;
        assert_eq!(r.high(), 20.0);
        r.range = 0;
        r.set_position(f32::NAN);
        assert_eq!(r.position(), 0.0);
        r.from_top(1.0);
        assert!((r.position() - 0.5).abs() < 1e-6);
        r.down(2.0);
        assert_eq!(r.position(), 0.0);
    }

    #[test]
    fn tyre_grip_all_curves() {
        let p = TyreGripParams {
            c0: 0.3,
            c1: 0.4,
            c2: 0.25,
            c3: 0.5,
            c4: 0.2,
            c5: 0.15,
        };
        assert!((tyre_grip(7, 0.0, 10.0, &p) - 0.0).abs() < 1e-12);
        let g7 = tyre_grip(7, 0.4, 10.0, &p);
        assert!(g7 > 0.0 && g7 < 1.5);
        let g5 = tyre_grip(5, 0.3, 0.0, &p);
        assert!(g5 > 0.0);
        let s = 0.2_f64.sin().abs();
        assert!((tyre_grip(0, 0.2, 0.0, &p) - ((1.0 - s) * 0.3 * s + s)).abs() < 1e-6);
        assert!((tyre_grip(1, 0.2, 0.0, &p) - ((0.25 + s) * (1.0 - s) * 0.4 + s)).abs() < 1e-6);
        assert!((tyre_grip(2, 0.2, 0.0, &p) - ((1.0 - 0.25) * s + 0.25)).abs() < 1e-6);
        assert!((tyre_grip(3, 1.0, 0.0, &p) - 1.0).abs() < 1e-12);
        assert!(tyre_grip(3, 0.2, 0.0, &p) < 1.0);
        assert!(tyre_grip(4, 1.0, 0.0, &p) > 1.0);
        assert_eq!(tyre_grip(6, 0.05, 0.0, &p), 0.0);
        assert_eq!(tyre_grip(6, 0.5, 0.0, &p), 1.0);
        assert_eq!(tyre_grip(99, 0.5, 0.0, &p), 1.0);
    }

    #[test]
    fn wheels_load_shares_all_wheel_counts() {
        let mut hubs = [Vec3::ZERO; MAX_WHEELS];
        hubs[0] = Vec3::new(-1.0, 2.0, -0.5);
        hubs[1] = Vec3::new(1.0, 2.0, -0.5);
        hubs[2] = Vec3::new(-1.0, -2.0, -0.5);
        hubs[3] = Vec3::new(1.0, -2.0, -0.5);
        hubs[4] = Vec3::new(-1.0, -3.5, -0.5);
        hubs[5] = Vec3::new(1.0, -3.5, -0.5);
        hubs[6] = Vec3::new(-1.0, 0.5, -0.5);
        hubs[7] = Vec3::new(1.0, 0.5, -0.5);

        assert_eq!(
            wheels_load_shares(2, Vec3::AXIS_Z, &Mat3x4::IDENTITY, &hubs, &hubs),
            Err(2)
        );
        for n in [3, 4, 5, 6, 8] {
            let s = wheels_load_shares(n, Vec3::AXIS_Z, &Mat3x4::IDENTITY, &hubs, &hubs).unwrap();
            let sum: f32 = s[..n as usize].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "n={n} sum={sum}");
        }
    }

    #[test]
    fn body_set_mass_trailer_hitch_and_fixed_load() {
        let mut type_hubs = [Vec3::ZERO; MAX_WHEELS];
        type_hubs[0] = Vec3::new(-1.0, 2.0, -0.4);
        type_hubs[1] = Vec3::new(1.0, 2.0, -0.4);
        type_hubs[2] = Vec3::new(-1.0, -2.0, -0.4);
        type_hubs[3] = Vec3::new(1.0, -2.0, -0.4);
        let inp = BodySetMassInput {
            wheel_count: 4,
            mass: 5000.0,
            frame: Mat3x4::IDENTITY,
            inertia: Vec3::new(1000.0, 2000.0, 3000.0),
            inertia_unit: Vec3::new(1.0, 1.0, 1.0),
            axis_z: Vec3::AXIS_Z,
            spring_scale_674414: 0.75,
            wheel_radius_7024: 0.5,
            hitch_mode_10104: 2,
            fixed_load_10120: 0.0,
            inv_frame_2304: Mat3x4::IDENTITY,
            type_hubs,
            hitch_point: Vec3::new(0.0, -3.0, 1.0),
            spring_rest_8060: [0.6; MAX_WHEELS],
            spring_len_8092: [0.4; MAX_WHEELS],
        };
        let out = body_set_mass(&inp).unwrap();
        assert!(out.has_hitch_hub);
        assert!((out.hitch_hub_7848_last.y - (-3.0)).abs() < 1e-5);
        assert!((out.hitch_hub_7848_last.z - (-0.4 + 0.9)).abs() < 1e-5);
        assert_eq!(out.hubs_7356[3], out.hitch_hub_7848_last);

        // Mode 1 triggers body_set_load tail with fixed_load_10120
        let mut inp1 = inp;
        inp1.hitch_mode_10104 = 1;
        inp1.fixed_load_10120 = 4000.0;
        let out1 = body_set_mass(&inp1).unwrap();
        assert!(!out1.has_hitch_hub);
        assert!(out1.rest_load_7484[2] > out1.rest_load_7484[0]);
    }

    #[test]
    fn steering_tipped_steer_angle_and_update_grip() {
        assert_eq!(body_is_tipped(Vec3::AXIS_Z, &Mat3x4::IDENTITY), 0);
        let flipped =
            Mat3x4::from_array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0]);
        assert_eq!(body_is_tipped(Vec3::AXIS_Z, &flipped), 1);

        let st = steering_update(0.3, 1.5, 4.0);
        assert!(st.sin_outer_6736 > st.sin_inner_6740);
        assert!(st.sin_diff_6744 > 0.0);

        // Overflow-safe i32::MIN in body_steer_angle
        let a_min = body_steer_angle(i32::MIN, 5, 0.5, 0.785);
        assert!((a_min - (-0.785 * 0.5)).abs() < 1e-5);
        let a_mid = body_steer_angle(1, 5, 0.5, 0.785);
        assert!(a_mid > 0.0 && a_mid <= 0.785);

        // body_update_grip preserves b6591/b6592/b6593/b6595 when n < 4
        let mut gf = GripFlagsState {
            rear_both_6591: 1,
            left_both_6592: 1,
            right_both_6593: 1,
            rear_lost_6595: 1,
            front_ok_6644: 1,
            rear_ok_6648: 1,
            ..Default::default()
        };
        body_update_grip(3, &[0; MAX_WHEELS], &[0; MAX_WHEELS], &mut gf);
        assert_eq!(gf.rear_both_6591, 1);
        assert_eq!(gf.rear_lost_6595, 1);
        assert_eq!(gf.front_ok_6644, 1);
        assert_eq!(gf.rear_ok_6648, 0); // cleared by preserved rear_lost_6595
    }

    #[test]
    fn body_limit_change_reset_motion_zeroes_f3524_before_angular() {
        let inp = BodyLimitChangeInput {
            all_airborne_6580: 0,
            mass_9792: 1000.0,
            prev_contact_force_3228: Vec3::ZERO,
            lean_vel_220: Vec3::AXIS_Y,
            ground_normal_208: Vec3::AXIS_Z,
            vel_64: Vec3::new(0.0, 5.0, 0.0),
            inv_frame_2304: Mat3x4::IDENTITY,
            lean_spin_232: Vec3::AXIS_Z,
            inertia_8008: Vec3::new(1.0, 1.0, 1.0),
            sin_outer_6736: 1.0,
            proj_speed_3524: 10.0, // > 0.1 before reset; must be 0.0 after reset!
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
            q: Vec3::new(0.0, 0.0, 1.0),
            k: 0.1,
        };
        // dw opposes q along z strongly enough to enter -0.25*d1 > d2 > -9*d1
        let out = body_limit_change(
            &inp,
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(0.0, 0.0, -20.0),
            Vec3::ZERO,
        );
        assert!(out.reset_motion);
        assert_eq!(out.dv, Vec3::ZERO);
        assert_eq!(out.e, Vec3::ZERO);
        // Because f3524 was zeroed by reset_motion, ratio is -1.0 / k = -10.0 (not -1.4 / k = -14.0)
        assert!((out.dw.z - (-10.0)).abs() < 1e-5, "dw.z={}", out.dw.z);
    }

    #[test]
    fn wheels_frame_spin_error_reporting_and_normal_step() {
        let mut inp = WheelsFrameSpinInput {
            dt: 0.02,
            gear_7196: 2,
            gear_ratio_cur: 3.0,
            rpm_7300: 1500.0,
            torque_rpm_7304: 1200.0,
            mass_9792: 4000.0,
            drive_input: WheelsDriveForcesInput {
                wheel_count: 4,
                brake_pedal_10716: 0.5,
                drive_force_7316: 2000.0,
                fwd_speed_3528: 12.0,
                mat16_row1: Vec3::AXIS_Y,
                ground_forward_2616: Vec3::AXIS_Y,
                airborne_6564: [0; MAX_WHEELS],
                driving_7092: [0, 0, 1, 1, 0, 0, 0, 0],
                surface_grip_9840: [0.8; MAX_WHEELS],
                normal_load_3360: [9800.0; MAX_WHEELS],
                slip_cos_6780: [1.0; MAX_WHEELS],
                drive_load_7320: [14700.0; MAX_WHEELS],
                speed_6500: [12.0; MAX_WHEELS],
                contact_dir_6404: [Vec3::AXIS_Y; MAX_WHEELS],
                wheel_fwd_2724: [Vec3::AXIS_Y; MAX_WHEELS],
                roll_dir_2628: [Vec3::AXIS_Y; MAX_WHEELS],
                abs_fitted: false,
            },
            contact_vel_6308: [Vec3::new(0.0, 12.0, 0.0); MAX_WHEELS],
            wheel_radii_7028: [0.5; MAX_WHEELS],
        };
        let mut st = WheelsFrameSpinState {
            drive_state: WheelsDriveForcesState {
                braking_6844: 0,
                locked_6612: [0; MAX_WHEELS],
                wheel_slip_6596: [0; MAX_WHEELS],
                wheel_spin_3772: [0.0; MAX_WHEELS],
                brake_force_8628: [Vec3::ZERO; MAX_WHEELS],
                drive_force_8340: [Vec3::ZERO; MAX_WHEELS],
                side_force_8436: [Vec3::ZERO; MAX_WHEELS],
                fwd_force_8532: [Vec3::ZERO; MAX_WHEELS],
                grip_flags: GripFlagsState::default(),
            },
            wheel_angle_3740: [0.0; MAX_WHEELS],
            ramp3: ControlRamp::new(),
            ramp4: ControlRamp::new(),
        };
        wheels_frame_spin(&inp, &mut st).unwrap();
        assert_eq!(st.drive_state.braking_6844, 1);
        assert!(st.ramp3.position() < 1.0);
        assert!(st.ramp4.position() < 1.0);

        // Site 1 error when airborne driven wheel overflows Angle_F2Pi (> 1000)
        inp.drive_input.airborne_6564[2] = 1;
        inp.rpm_7300 = 1e9;
        let err = wheels_frame_spin(&inp, &mut st).unwrap_err();
        assert_eq!(err.site, 1);
        assert_eq!(err.wheel_idx, 2);
    }

    #[test]
    fn car_pedal_step_cruise_preserves_pd_scale_and_brake_key() {
        let inp = CarPedalStepInput {
            frame_dt: 0.02,
            game_time: 10.0,
            key_up_9986: 0,
            key_down_9987: 0,
            key_hold_9985: 0,
            prev_hold_6944: 0,
            is_player_10048: 1,
            flag_10060: 0,
            cruise_9990: 1,
            cruise_target_10012: 0.4,
            pedal_sens_10020: 0.5,
            grip_ease_10024: 0.5,
            pedal_10720: 0.1,
            cruise_easing_10728: 1,
            fwd_speed_3528: 15.0,
            speed_3520: 15.0,
            mean_grip_9904: 0.8,
            steer_k_9788: 1.0,
            wheelbase_8032: 4.0,
            time_up_10032: 9.0,
            time_down_10040: 9.0,
            saved_up_6936: 0.0,
            saved_down_6940: 0.0,
            rev_state_10008: 0,
            rev_key_10010: 0,
            brake_key_10006: 2,
            pd_scale_67484c: 1.23,
        };
        let out = car_pedal_step(&inp);
        assert!(!out.write_pd_scale_67484c);
        assert_eq!(out.pd_scale_67484c, 1.23);
        assert_eq!(out.brake_key_10006, 2); // preserved when rev_state < 2
        assert_eq!(out.brake_active_15440, 0);
        assert!(out.pedal_10720 > 0.1);
    }

    #[test]
    fn wheels_on_plane_and_segment_contact() {
        let mut hubs = [Vec3::ZERO; MAX_WHEELS];
        hubs[0] = Vec3::new(-1.0, 2.0, 0.5);
        hubs[1] = Vec3::new(1.0, 2.0, 0.5);
        let res = wheels_on_plane(
            2,
            Vec3::ZERO,
            Vec3::AXIS_Z,
            Vec3::AXIS_Z,
            &Mat3x4::translation(Vec3::new(0.0, 0.0, 0.5)),
            &Mat3x4::translation(Vec3::new(0.0, 0.0, -0.5)),
            &hubs,
            &[0.5; MAX_WHEELS],
            &[0.6; MAX_WHEELS],
        );
        assert!(!res[0].degenerate);
        assert_eq!(res[0].touching, 1);
        assert_eq!(res[0].airborne_6564, 0);

        let seg = wheel_segment_contact(&WheelSegmentContactInput {
            hub: Vec3::new(0.0, 0.0, 1.0),
            frame: Mat3x4::IDENTITY,
            axis_z: Vec3::AXIS_Z,
            p0: Vec3::new(0.0, -2.0, 0.0),
            p1: Vec3::new(0.0, 2.0, 0.0),
            prev_point: Vec3::new(0.0, -2.0, 0.0),
            prev_normal: Vec3::AXIS_Z,
            cur_point: Vec3::new(0.0, 2.0, 0.0),
            cur_normal: Vec3::AXIS_Z,
        });
        assert_eq!(seg.hit, 1);
        assert!(seg.at.z.abs() < 1e-5);

        // Degenerate parallel plane (c < WG_EPS) sets airborne=1, touching=0, spring=limit
        let deg = wheels_on_plane(
            2,
            Vec3::ZERO,
            Vec3::AXIS_X,
            Vec3::AXIS_Z,
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            &hubs,
            &[0.5; MAX_WHEELS],
            &[0.6; MAX_WHEELS],
        );
        assert!(deg[0].degenerate);
        assert_eq!(deg[0].touching, 0);
        assert_eq!(deg[0].airborne_6564, 1);
        assert_eq!(deg[0].spring_3544, 0.6);
    }

    #[test]
    fn nan_parity_and_review_branch_regressions() {
        // 1. body_is_tipped: m[5] = NaN propagates through axis_z.y * m[5] -> up = NaN -> 1;
        //    m[5] = 0.94 boundary -> 0; m[5] = 0.95 -> 1
        let mut mat_nan = Mat3x4::IDENTITY;
        mat_nan.m[5] = f32::NAN;
        assert_eq!(body_is_tipped(Vec3::AXIS_Z, &mat_nan), 1);
        let mut mat_edge = Mat3x4::IDENTITY;
        mat_edge.m[5] = 0.94;
        assert_eq!(body_is_tipped(Vec3::AXIS_Z, &mat_edge), 0);
        mat_edge.m[5] = 0.95;
        assert_eq!(body_is_tipped(Vec3::AXIS_Z, &mat_edge), 1);

        // 2. wheels_frame_spin: grounded NaN raw spin clamps to 8*pi instead of Err(site: 3);
        //    plus locked wheels fwd/rev, 8*pi cap, and error sites 2..=7
        let mut wdf = WheelsDriveForcesInput {
            wheel_count: 4,
            brake_pedal_10716: 0.0,
            drive_force_7316: 0.0,
            fwd_speed_3528: 10.0,
            mat16_row1: Vec3::AXIS_Y,
            ground_forward_2616: Vec3::AXIS_Y,
            airborne_6564: [0; MAX_WHEELS],
            driving_7092: [0, 0, 1, 1, 0, 0, 0, 0],
            surface_grip_9840: [0.8; MAX_WHEELS],
            normal_load_3360: [3000.0; MAX_WHEELS],
            slip_cos_6780: [1.0; MAX_WHEELS],
            drive_load_7320: [1000.0; MAX_WHEELS],
            speed_6500: [10.0; MAX_WHEELS],
            contact_dir_6404: [Vec3::AXIS_Y; MAX_WHEELS],
            wheel_fwd_2724: [Vec3::AXIS_Y; MAX_WHEELS],
            roll_dir_2628: [Vec3::AXIS_Y; MAX_WHEELS],
            abs_fitted: false,
        };
        let mut ramp3 = ControlRamp::new();
        ramp3.set_range(0, 0.0, 1.0, 1.0);
        let mut ramp4 = ControlRamp::new();
        ramp4.set_range(0, 0.0, 1.0, 1.0);
        let base_st = WheelsFrameSpinState {
            drive_state: WheelsDriveForcesState {
                braking_6844: 0,
                locked_6612: [0; MAX_WHEELS],
                wheel_slip_6596: [0; MAX_WHEELS],
                wheel_spin_3772: [0.0; MAX_WHEELS],
                brake_force_8628: [Vec3::ZERO; MAX_WHEELS],
                drive_force_8340: [Vec3::ZERO; MAX_WHEELS],
                side_force_8436: [Vec3::ZERO; MAX_WHEELS],
                fwd_force_8532: [Vec3::ZERO; MAX_WHEELS],
                grip_flags: GripFlagsState::default(),
            },
            wheel_angle_3740: [0.0; MAX_WHEELS],
            ramp3,
            ramp4,
        };
        let mut fs_inp = WheelsFrameSpinInput {
            dt: 0.02,
            gear_7196: 2,
            gear_ratio_cur: 3.0,
            rpm_7300: 30.0,
            torque_rpm_7304: 25.0,
            mass_9792: 5000.0,
            drive_input: wdf,
            contact_vel_6308: [Vec3::new(0.0, 10.0, 0.0); MAX_WHEELS],
            wheel_radii_7028: [0.5; MAX_WHEELS],
        };
        // Grounded NaN spin recovers via 8*pi clamp
        fs_inp.contact_vel_6308[0] = Vec3::new(0.0, f32::NAN, 0.0);
        let mut st = base_st;
        assert!(wheels_frame_spin(&fs_inp, &mut st).is_ok());
        assert!(st.drive_state.wheel_spin_3772[0].is_finite());

        // Site 2 error (airborne undriven NaN spin)
        let mut fs2 = fs_inp;
        fs2.contact_vel_6308[0] = Vec3::new(0.0, 10.0, 0.0);
        fs2.drive_input.airborne_6564[0] = 1;
        let mut st2 = base_st;
        st2.drive_state.wheel_spin_3772[0] = 2000.0;
        assert_eq!(wheels_frame_spin(&fs2, &mut st2).unwrap_err().site, 2);

        // Site 6 error (bad wheel_angle_3740)
        let mut st6 = base_st;
        st6.wheel_angle_3740[0] = 2000.0;
        let mut fs6 = fs_inp;
        fs6.contact_vel_6308[0] = Vec3::new(0.0, 10.0, 0.0);
        assert_eq!(wheels_frame_spin(&fs6, &mut st6).unwrap_err().site, 6);

        // Locked wheels forward vs reverse (gear 2 vs gear 0) & site 4 overflow
        wdf.drive_force_7316 = 500_000.0;
        let mut fs_lock = fs6;
        fs_lock.drive_input = wdf;
        let mut st_fwd = base_st;
        assert!(wheels_frame_spin(&fs_lock, &mut st_fwd).is_ok());
        assert!(st_fwd.drive_state.locked_6612[2] != 0);
        assert!(st_fwd.drive_state.wheel_spin_3772[2] < 0.0);

        fs_lock.gear_7196 = 0;
        let mut st_rev = base_st;
        assert!(wheels_frame_spin(&fs_lock, &mut st_rev).is_ok());
        assert!(st_rev.drive_state.wheel_spin_3772[2] > 0.0);

        fs_lock.rpm_7300 = 1e9;
        let mut st4 = base_st;
        assert_eq!(wheels_frame_spin(&fs_lock, &mut st4).unwrap_err().site, 4);

        // 3. car_pedal_step: NaN self-healing, PD_0_99/PD_20_0/PD_20_0_F32 exact constants,
        //    key_hold transitions, up==1 && down==1 no-op, reverse FSM 0->3->2->1->0
        let mut ps = CarPedalStepInput {
            frame_dt: 0.02,
            game_time: 10.0,
            key_up_9986: 1,
            key_down_9987: 0,
            key_hold_9985: 0,
            prev_hold_6944: 0,
            is_player_10048: 0,
            flag_10060: 0,
            cruise_9990: 0,
            cruise_target_10012: 0.0,
            pedal_sens_10020: 0.5,
            grip_ease_10024: 0.5,
            pedal_10720: 0.0,
            cruise_easing_10728: 0,
            fwd_speed_3528: 20.0, // c = 20 / (20 + 20) = 0.5
            speed_3520: 20.0,
            mean_grip_9904: 0.8,
            steer_k_9788: 1.0,
            wheelbase_8032: 4.0,
            time_up_10032: 9.0,
            time_down_10040: 9.0,
            saved_up_6936: 0.0,
            saved_down_6940: 0.0,
            rev_state_10008: 0,
            rev_key_10010: 0,
            brake_key_10006: 0,
            pd_scale_67484c: 0.66,
        };
        let out_exact = car_pedal_step(&ps);
        // Expected push: (10-9+0.2) * (1/(20*0.25+1)) * 0.5 * 0.02 * 20.0 * 0.66 = 0.0264
        assert!((out_exact.pedal_10720 - 0.0264).abs() < 1e-4);

        // NaN grip_ease clamps k to 0.1; NaN pedal clamps to c (0.5)
        let mut ps_nan = ps;
        ps_nan.grip_ease_10024 = f32::NAN;
        ps_nan.pedal_10720 = f32::NAN;
        let out_nan = car_pedal_step(&ps_nan);
        assert_eq!(out_nan.pedal_10720, 0.5);

        // key_hold transition resets timestamps & sets pd_scale = 2.0
        let mut ps_hold = ps;
        ps_hold.is_player_10048 = 1;
        ps_hold.key_hold_9985 = 1;
        ps_hold.prev_hold_6944 = 0;
        let out_hold = car_pedal_step(&ps_hold);
        assert_eq!(out_hold.pd_scale_67484c, 2.0);
        assert!((out_hold.time_down_10040 - 10.0).abs() < 1e-9);

        // up == 1 && down == 1 leaves pedal unchanged
        let mut ps_both = ps;
        ps_both.key_down_9987 = 1;
        ps_both.pedal_10720 = 0.33;
        assert_eq!(car_pedal_step(&ps_both).pedal_10720, 0.33);

        // Reverse FSM: 0 --(rev=1)--> 3 --(rev=0)--> 2 --(rev=1)--> 1 --(rev=0)--> 0
        ps.rev_state_10008 = 0;
        ps.rev_key_10010 = 1;
        let r1 = car_pedal_step(&ps);
        assert_eq!((r1.rev_state_10008, r1.brake_active_15440), (3, 1));
        ps.rev_state_10008 = 3;
        ps.rev_key_10010 = 0;
        let r2 = car_pedal_step(&ps);
        assert_eq!((r2.rev_state_10008, r2.brake_active_15440), (2, 1));
        ps.rev_state_10008 = 2;
        ps.rev_key_10010 = 1;
        let r3 = car_pedal_step(&ps);
        assert_eq!((r3.rev_state_10008, r3.brake_active_15440), (1, 0));
        ps.rev_state_10008 = 1;
        ps.rev_key_10010 = 0;
        let r4 = car_pedal_step(&ps);
        assert_eq!((r4.rev_state_10008, r4.brake_active_15440), (0, 0));

        // 4. tyre_forces & wheels_force_torque: full_sim==0 + 6/8-wheel halving
        let mut tf_in = TyreForcesInput {
            wheel_count: 6,
            loads: [3000.0; MAX_WHEELS],
            full_sim_10088: 0,
            lateral_scale_674404: 2.0,
            speed_front_3532: 10.0,
            speed_rear_3536: 10.0,
            sin_outer_6736: 0.2,
            sin_inner_6740: 0.1,
            sin_diff_6744: 0.1,
            mass_9792: 6000.0,
            rear_track_8056: 2.0,
            wheelbase_8032: 4.0,
            inv_frame_2304: Mat3x4::IDENTITY,
            airborne_6564: [0; MAX_WHEELS],
            locked_6612: [0; MAX_WHEELS],
            steered_7124: [1, 1, 0, 0, 0, 0, 0, 0],
            surface_grip_9840: [0.8; MAX_WHEELS],
            slip_angle_6704: [0.05; MAX_WHEELS],
            slip_sin_6748: [0.05; MAX_WHEELS],
            speed_6500: [10.0; MAX_WHEELS],
            slip_side_2820: [Vec3::AXIS_X; MAX_WHEELS],
            wheel_side_2916: [Vec3::AXIS_X; MAX_WHEELS],
            body_contacts_6212: [Vec3::new(0.0, 2.0, -0.5); MAX_WHEELS],
        };
        let tf_low = tyre_forces(&tf_in, GripFlagsState::default());
        tf_in.full_sim_10088 = 1;
        let tf_hi = tyre_forces(&tf_in, GripFlagsState::default());
        assert!((tf_low.side_force_8436[0].x - tf_hi.side_force_8436[0].x * 2.0).abs() < 1e-3);

        let wft_in = WheelsForceTorqueInput {
            wheel_count: 4,
            full_sim_10088: 0,
            lateral_scale_674404: 2.0,
            axis_z: Vec3::AXIS_Z,
            inv_frame_2304: Mat3x4::IDENTITY,
            airborne_6564: [0; MAX_WHEELS],
            drag_force_3848: [Vec3::ZERO; MAX_WHEELS],
            side_force_8436: [Vec3::new(400.0, 0.0, 0.0); MAX_WHEELS],
            brake_force_8628: [Vec3::ZERO; MAX_WHEELS],
            body_contacts_6212: [Vec3::new(0.0, 0.0, -1.0); MAX_WHEELS],
            arm_drop_3944: [0.0; MAX_WHEELS],
        };
        let (wf, wt) = wheels_force_torque(&wft_in);
        assert!((wf.x - 1600.0).abs() < 1e-3);
        // Divided by lateral_scale^2 (4.0): 4 * (-1 * -400) / 4 = -400
        assert!((wt.y + 400.0).abs() < 1e-3);

        // 5. body_limit_change non-reset linear & angular cuts
        let blc_out = body_limit_change(
            &BodyLimitChangeInput {
                all_airborne_6580: 0,
                mass_9792: 1000.0,
                prev_contact_force_3228: Vec3::new(0.0, 5000.0, 0.0),
                lean_vel_220: Vec3::AXIS_Y,
                ground_normal_208: Vec3::AXIS_Z,
                vel_64: Vec3::new(0.0, 2.0, 0.0),
                inv_frame_2304: Mat3x4::IDENTITY,
                lean_spin_232: Vec3::AXIS_Z,
                inertia_8008: Vec3::new(1000.0, 1000.0, 1000.0),
                sin_outer_6736: 0.5,
                proj_speed_3524: 5.0,
                axis_y: Vec3::AXIS_Y,
                axis_z: Vec3::AXIS_Z,
                q: Vec3::new(10.0, 10.0, 10.0),
                k: 1.0,
            },
            Vec3::new(0.0, -5000.0, 0.0),
            Vec3::new(-20.0, -20.0, -20.0),
            Vec3::new(0.5, 0.0, 0.0),
        );
        assert!(!blc_out.reset_motion);
        // Linear reversal clamped to stop (-2000 N instead of -5000 N)
        assert!((blc_out.dv.y + 2000.0).abs() < 1e-2);
        // Angular reversal clamped
        assert!(blc_out.dw.z > -20.0);
    }

    #[test]
    fn abs_prevents_brake_lockup_above_min_speed_and_locks_below() {
        let base_inp = WheelsDriveForcesInput {
            wheel_count: 4,
            brake_pedal_10716: 1.0,
            drive_force_7316: 0.0,
            fwd_speed_3528: 15.0,
            mat16_row1: Vec3::AXIS_Y,
            ground_forward_2616: Vec3::AXIS_Y,
            airborne_6564: [0; MAX_WHEELS],
            driving_7092: [0, 0, 1, 1, 0, 0, 0, 0],
            surface_grip_9840: [0.8; MAX_WHEELS],
            normal_load_3360: [2000.0; MAX_WHEELS], // grip = 1600
            slip_cos_6780: [1.0; MAX_WHEELS],
            drive_load_7320: [5000.0; MAX_WHEELS], // brake = 5000 > grip 1600
            speed_6500: [15.0; MAX_WHEELS],
            contact_dir_6404: [Vec3::AXIS_Y; MAX_WHEELS],
            wheel_fwd_2724: [Vec3::AXIS_Y; MAX_WHEELS],
            roll_dir_2628: [Vec3::AXIS_Y; MAX_WHEELS],
            abs_fitted: false,
        };
        let mk_state = || WheelsDriveForcesState {
            braking_6844: 0,
            locked_6612: [0; MAX_WHEELS],
            wheel_slip_6596: [0; MAX_WHEELS],
            wheel_spin_3772: [20.0; MAX_WHEELS],
            brake_force_8628: [Vec3::ZERO; MAX_WHEELS],
            drive_force_8340: [Vec3::ZERO; MAX_WHEELS],
            side_force_8436: [Vec3::new(500.0, 0.0, 0.0); MAX_WHEELS],
            fwd_force_8532: [Vec3::ZERO; MAX_WHEELS],
            grip_flags: GripFlagsState::default(),
        };

        // Without ABS: hard braking locks wheels and zeroes cornering force.
        let mut st_no_abs = mk_state();
        wheels_drive_forces(&base_inp, &mut st_no_abs);
        assert_eq!(st_no_abs.locked_6612[0], -1);
        assert_eq!(st_no_abs.side_force_8436[0], Vec3::ZERO);

        // With ABS above 1.0 m/s: wheel keeps rolling (`locked == 0`) and preserves side force.
        let mut inp_abs = base_inp;
        inp_abs.abs_fitted = true;
        let mut st_abs = mk_state();
        wheels_drive_forces(&inp_abs, &mut st_abs);
        assert_eq!(st_abs.locked_6612[0], 0);
        assert!((st_abs.side_force_8436[0].x - 500.0).abs() < 1e-4);
        assert!((st_abs.brake_force_8628[0].length() - 0.9 * 1600.0).abs() < 1e-2);

        // With ABS below 1.0 m/s: wheel locks normally so the truck can hold still on a brake.
        let mut inp_slow = inp_abs;
        inp_slow.fwd_speed_3528 = 0.5;
        inp_slow.speed_6500 = [0.5; MAX_WHEELS];
        let mut st_slow = mk_state();
        wheels_drive_forces(&inp_slow, &mut st_slow);
        assert_eq!(st_slow.side_force_8436[0], Vec3::ZERO);
    }
}
