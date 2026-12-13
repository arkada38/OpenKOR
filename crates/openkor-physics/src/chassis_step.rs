//! Pure-Rust vehicle rigid-body impulse solvers, frame preparation/integration/finalization,
//! next-frame support/free-flight pose stepping, and suspension/contact sub-stepping.
//!
//! 1:1 original parity for `src/truck/vehicle_physics.cpp`
//! using strictly `openkor-math` (`#![forbid(unsafe_code)]`, no `openkor-world` dep).

use openkor_math::{Mat3x4, Vec3, safe_acos, safe_sqrt};

use crate::vehicle_physics::{
    BodyIntegrateInput, BodyLimitChangeInput, BodySlopeLeanInput, GripFlagsState, MAX_WHEELS,
    TyreForcesInput, WheelSegmentContactInput, WheelsDriveForcesInput, WheelsDriveForcesState,
    WheelsForceTorqueInput, WheelsStepFramesInput, angle_f2pi, body_integrate, body_limit_change,
    body_slope_lean, body_update_grip, clamp_wheels, tyre_forces, vec3_reject_from,
    wheel_segment_contact, wheels_drive_forces, wheels_force_torque, wheels_step_frames,
};
use crate::vehicle_setup::{WheelRollDragInput, wheel_roll_drag};
use crate::{eq_or_unordered, ge_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered};

/// Maximum body contact slots (`Engine_AddContact`, `TruckCarCab::i10176`).
pub const MAX_BODY_CONTACTS: usize = 5;

/// Maximum body push/torque slots (`Engine_AddPush`, `TruckCarCab::i10180`).
pub const MAX_BODY_PUSHES: usize = 5;

const HALF_PI_RETAIL: f64 = f64::from_bits(0x3ff9_21fb_4d12_d84a);
const PI_RETAIL: f64 = f64::from_bits(0x4009_21fb_4d12_d84a);

// ---------------------------------------------------------------------------
// Self-contained math helpers (exact parity with src/truck/world.cpp & game_shell.cpp)

#[inline]
fn clamp_contacts(n: i32) -> usize {
    if n <= 0 {
        0
    } else {
        (n as usize).min(MAX_BODY_CONTACTS)
    }
}

#[inline]
fn clamp_pushes(n: i32) -> usize {
    if n <= 0 {
        0
    } else {
        (n as usize).min(MAX_BODY_PUSHES)
    }
}

/// Checks whether any component of `v` exceeds `[-lim, lim]` (`Vec3_OutOfBox`).
/// Matches original `openkor-world`: `NaN` returns `false`.
#[inline]
#[must_use]
pub(crate) fn vec3_out_of_box(v: Vec3, lim: f32) -> bool {
    let lim_d = f64::from(lim);
    let nl = -lim_d;
    if v.x > lim || v.y > lim || v.z > lim {
        return true;
    }
    if -f64::from(v.x) > lim_d || -f64::from(v.y) > lim_d || -f64::from(v.z) > lim_d {
        return true;
    }
    if nl > f64::from(v.x) || nl > f64::from(v.y) || nl > f64::from(v.z) {
        return true;
    }
    false
}

/// Checks `World_CheckPoint` condition (`z` component ignored).
#[inline]
#[must_use]
pub(crate) fn check_point_xy_out_of_box(v: Vec3, lim: f32) -> bool {
    vec3_out_of_box(Vec3::new(v.x, v.y, 0.0), lim)
}

/// Smoothly shortens vectors longer than `5.0`: `[5..35]` maps to `(L - 5)/2 + 5`,
/// and `> 35` clamps length to `20.0` (`Vec3_Soften`).
#[inline]
#[must_use]
pub(crate) fn vec3_soften(v: Vec3) -> Vec3 {
    const HI: f32 = 35.0;
    const LO: f32 = 5.0;
    const HALF: f32 = 0.5;
    let len = v.length() as f32;
    let mid = ((f64::from(HI) - f64::from(LO)) * f64::from(HALF) + f64::from(LO)) as f32;
    if len > HI {
        v.scale((f64::from(mid) / f64::from(len)) as f32)
    } else if len > LO {
        let k = ((f64::from(len) - f64::from(LO)) * f64::from(HALF) + f64::from(LO)) as f32;
        v.scale(k) / len
    } else {
        v
    }
}

/// Ray-plane intersection `c + e * (dot(b, a - c) / dot(b, e))` (`Vec3_PlaneHit`).
#[inline]
#[must_use]
pub(crate) fn vec3_plane_hit(a: Vec3, b: Vec3, c: Vec3, e: Vec3) -> Vec3 {
    let n = b.dot(a - c);
    let t = n / b.dot(e);
    c + e.scale(t as f32)
}

/// Decomposes a 3x4 affine frame into `[x, y, z, head, pitch, roll]` (`Matrix_ToAngles`).
#[must_use]
pub(crate) fn matrix_to_angles(mat: &Mat3x4) -> [f64; 6] {
    let m = &mat.m;
    let x = f64::from(m[9]);
    let y = f64::from(m[10]);
    let z = f64::from(m[11]);

    let ahead = Vec3::new(0.0, 1.0, 0.0).transform_dir(mat);
    let (az, po) = ahead.to_angles();
    let pitch = f64::from(po) - HALF_PI_RETAIL;
    let head = f64::from(az) - HALF_PI_RETAIL;

    let up = Vec3::new(0.0, 0.0, 1.0).transform_dir(mat);
    let rz = Mat3x4::rotation_z((-head) as f32);
    let w = up.transform_point(&rz);
    let rx = Mat3x4::rotation_x(pitch as f32);
    let v = w.transform_point(&rx);

    let roll = if f64::from(v.z) < 0.5 {
        let r = safe_acos(f64::from(v.z));
        if v.x < 0.0 { -r } else { r }
    } else {
        let r = f64::from(v.x).asin();
        if v.z < 0.0 { PI_RETAIL - r } else { r }
    };

    [x, y, z, head, pitch, roll]
}

/// Rebuilds a 3x4 affine frame from `(x, y, z, head, pitch, roll)` (`Matrix_FromPose` / `World_4e3021`).
#[must_use]
pub(crate) fn matrix_from_pose(x: f64, y: f64, z: f64, head: f64, pitch: f64, roll: f64) -> Mat3x4 {
    let t = Mat3x4::translation(Vec3::new(x as f32, y as f32, z as f32));
    let rz = Mat3x4::rotation_z(head as f32);
    let rx = Mat3x4::rotation_x((-pitch) as f32);
    let ry = Mat3x4::rotation_y(roll as f32);
    ry.mul_mat(&rx).mul_mat(&rz).mul_mat(&t)
}

/// 4x4 `f64` matrix determinant matching `DMat_Determinant` (`src/truck/game_shell.cpp:10421`):
/// row 0 expanded along 3x3 minors cast to `f32`, evaluated in `m[2]*c2 + m[1]*c1 + m[0]*c0` order.
#[must_use]
pub(crate) fn dmat4_determinant(m: &[[f64; 4]; 4]) -> f64 {
    let mut sum = 0.0_f64;
    for k in 0..4 {
        let mut minor = Mat3x4::IDENTITY;
        for (r, row) in m.iter().skip(1).enumerate() {
            let mut c = 0;
            for (j, &val) in row.iter().enumerate() {
                if j != k {
                    minor.m[3 * r + c] = val as f32;
                    c += 1;
                }
            }
        }
        let c0 = minor.cofactor(0, 0);
        let c1 = minor.cofactor(0, 1);
        let c2 = minor.cofactor(0, 2);
        let det =
            f64::from(minor.m[2]) * c2 + f64::from(minor.m[1]) * c1 + f64::from(minor.m[0]) * c0;
        let sign = if (k & 1) == 0 { 1.0 } else { -1.0 };
        sum += sign * m[0][k] * det;
    }
    sum
}

/// Signed cofactor of a 4x4 `f64` matrix matching `DMat4Methods::Cofactor` (`game_shell.cpp:273`).
#[must_use]
fn dmat4_cofactor(m: &[[f64; 4]; 4], row: usize, col: usize) -> f64 {
    let mut minor = Mat3x4::IDENTITY;
    let mut dst = 0;
    for (i, r) in m.iter().enumerate() {
        if i == row {
            continue;
        }
        let mut k = 0;
        for (j, &val) in r.iter().enumerate() {
            if j != col {
                minor.m[dst + k] = val as f32;
                k += 1;
            }
        }
        dst += 3;
    }
    let sign = if ((row + col) & 1) == 0 { 1.0 } else { -1.0 };
    minor.determinant() * sign
}

/// 4x4 `f64` matrix inverse matching `DMat_Inverse` (`game_shell.cpp:754`), including
/// `x87_eq(det, 0.0)` (`eq_or_unordered`) zero/NaN guard.
#[must_use]
pub(crate) fn dmat4_inverse(m: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut t = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            t[j][i] = m[i][j];
        }
    }
    let det = dmat4_determinant(m);
    if eq_or_unordered(det, 0.0) {
        return [[0.0_f64; 4]; 4];
    }
    let inv = 1.0 / det;
    let mut r = [[0.0_f64; 4]; 4];
    for (i, row) in r.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = dmat4_cofactor(&t, i, j) * inv;
        }
    }
    r
}

/// Multiplies a 4x4 `f64` matrix by a 4-element row vector (`DMat_MulRow`, `game_shell.cpp:257`).
#[must_use]
pub(crate) fn dmat4_mul_row(m: &[[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    let mut r = [0.0_f64; 4];
    for j in 0..4 {
        let mut s = 0.0_f64;
        for i in 0..4 {
            s += m[j][i] * v[i];
        }
        r[j] = s;
    }
    r
}

// ---------------------------------------------------------------------------
// Body_MovingPointImpulse (..)

/// Diagnostic bit: `L(136) <= 0.0` (triggers `Frame_Report` and early return with `(pc, vc)`).
pub const MPI_DIAG_NON_POSITIVE_INERTIA: u32 = 1 << 0;
/// Diagnostic bit: `L(296) > 1.01 || L(296) < 0.0` (triggers two `World_Fatal` calls, continues).
pub const MPI_DIAG_RATIO_OUT_OF_RANGE: u32 = 1 << 1;
/// Diagnostic bit: post-impulse `L(128) > 1.01` when `L(232) > 0.0` (triggers `World_Fatal`, continues).
pub const MPI_DIAG_ENERGY_RATIO_OVERFLOW: u32 = 1 << 2;

/// Inputs for [`body_moving_point_impulse`].
#[derive(Debug, Clone, Copy)]
pub struct MovingPointImpulseInput {
    pub pa: Vec3,
    pub nb: Vec3,
    pub ma: Mat3x4,
    pub mb: Mat3x4,
    pub k24: f32,
    pub k28: f32,
    pub k32: f32,
    pub pc: Vec3,
    pub vc: Vec3,
    pub ic: Vec3,
}

/// Outputs of [`body_moving_point_impulse`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingPointImpulseOutput {
    pub out_p: Vec3,
    pub out_v: Vec3,
    /// Bitmask of `MPI_DIAG_*` flags triggered during the solve.
    pub diag_flags: u32,
    /// Diagnostic scalars `(r296, r168, r132, r232, r56, r80, r108, r136, r368, r112, r312, r76)`.
    pub diag_vals: [f32; 12],
}

/// Solves a body's contact impulse against a moving point (`Body_MovingPointImpulse`).
///
/// Preserves retail rim-slide, `LI(292) = 0`, friction clamping, `Vec3_Soften`, and
/// diagnostic triggers while remaining aliasing-safe (`outP == pc` / `outV == vc`).
#[must_use]
pub fn body_moving_point_impulse(inp: &MovingPointImpulseInput) -> MovingPointImpulseOutput {
    const CT4_0_02: f64 = f64::from_bits(0x3f94_7ae1_47ae_147b);
    const CT4_0_5: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
    const CT4_1_01: f64 = f64::from_bits(0x3ff0_28f5_c28f_5c29);
    const CT4_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);

    let ma_pos = Vec3::new(inp.ma.m[9], inp.ma.m[10], inp.ma.m[11]);
    let p288 = inp.pa - ma_pos;
    let d = p288.dot(p288);
    let l300 = safe_sqrt(d) as f32;
    let p212 = p288 / l300;
    let p392 = p212.transform_dir(&inp.mb);
    let p348 = inp.nb.transform_dir(&inp.mb);
    let p276 = inp.nb.cross(p212);
    let p28 = inp.pc.transform_dir(&inp.mb);
    let p260 = p348.cross(p28).cross(p348);
    let p156 = inp.nb.cross(p212).normalized();
    let p380 = p156.transform_dir(&inp.mb);
    let p16 = inp.vc.mul_components(inp.ic);
    let r19 = p16.dot(p380) as f32;
    let p124 = p380.scale(r19);
    let mut p92 = p16 - p124;

    let mut out_p = inp.pc;
    let mut out_v = inp.vc;
    let mut diag_flags = 0u32;
    let mut diag_vals = [0.0_f32; 12];

    let p404 = inp.pc + inp.vc.cross(p392).scale(l300).transform_dir(&inp.ma);
    let l408 = p404.dot(inp.nb) as f32;
    if l408 > 0.0 {
        return MovingPointImpulseOutput {
            out_p,
            out_v,
            diag_flags,
            diag_vals,
        };
    }

    let l236 = p276.length() as f32;
    if f64::from(l300) * CT4_0_02 > f64::from(l236) {
        // Rim hit: slide along surface.
        let l468 = inp.pc.dot(inp.nb) as f32;
        let l424 = (-inp.k28) * l468;
        let p420 = inp.nb.cross(inp.pc).cross(inp.nb);
        let p464 = inp.nb.scale(l424);
        out_p = p464 + p420;
        let l428 = (l424 - l468) * inp.k24;
        if l428 > 0.0 {
            let mut l484 = p92.length() as f32;
            let l488 = l428 * inp.k32;
            if l488 > l484 {
                l484 = 0.0;
            } else {
                l484 = (l484 - l488) / l484;
            }
            p92 = p92.scale(l484);
            let p480 = p124 + p92;
            out_v = p480.div_components(inp.ic);
        }
        return MovingPointImpulseOutput {
            out_p,
            out_v,
            diag_flags,
            diag_vals,
        };
    }

    let l368 = p28.dot(p348) as f32;
    let l112 = p124.dot(p380) as f32;
    let l308 = p392.cross(p348).length() as f32;
    let l56 = (inp.k24 * l300) * l308;
    let l108 = (f64::from(inp.k24) * CT4_0_5) as f32;
    let l80 = (l368 * l56) + l112;
    let l136 = (p380.dot(p380.div_components(inp.ic)) * CT4_0_5) as f32;
    if le_or_unordered(l136, 0.0) {
        diag_flags |= MPI_DIAG_NON_POSITIVE_INERTIA;
        return MovingPointImpulseOutput {
            out_p: inp.pc,
            out_v: inp.vc,
            diag_flags,
            diag_vals,
        };
    }

    let l312 = (l368 * l368) * l108;
    let l76 = (l112 * l112) * l136;
    let l232 = l312 + l76;
    let mut l296 = inp.k28;
    let l104 = (l56 * l80) * l136;
    let l132 = ((l136 * l56) * l56) + l108;
    let l168 = ((l108 * l136) * l80) * l80;
    if l132 * l232 != 0.0 {
        l296 = l168 / (l132 * l232);
    }
    if f64::from(l296) > CT4_1_01 || l296 < 0.0 {
        diag_flags |= MPI_DIAG_RATIO_OUT_OF_RANGE;
        diag_vals = [
            l296, l168, l132, l232, l56, l80, l108, l136, l368, l112, l312, l76,
        ];
    }

    // Retail quirk: LI(292) = 0 -> L(144) = sqrt(0) = 0, L(72) = (L(104) + 0) / L(132).
    let l144 = 0.0_f32;
    let l72 = (l104 + l144) / l132;
    let l4 = l72;
    let l172 = l80 - l4 * l56;
    let l160 = (l4 - l368) * inp.k24;
    if l160 > 0.0 {
        let mut l4392 = p92.length() as f32;
        let l4396 = l160 * inp.k32;
        if ge_or_unordered(l4396, l4392) {
            l4392 = 0.0;
        } else if l4392 != 0.0 {
            l4392 = (l4392 - l4396) / l4392;
        }
        p92 = p92.scale(l4392);
    }

    let p200 = p348.scale(l4);
    let p188 = p380.scale(l172);
    let p52 = p200 + p260;
    let p40 = p188 + p92;
    let mut p364 = p52.transform_dir(&inp.ma);
    let mut p224 = p40.div_components(inp.ic);

    let l352 = (p200.dot(p200) * f64::from(l108)) as f32;
    let l96 = (p188.dot(p188) * f64::from(l136)) as f32;
    let l240 = l352 + l96;
    if l232 > 0.0 {
        let l128 = l240 / l232;
        if f64::from(l128) > CT4_1_01 {
            diag_flags |= MPI_DIAG_ENERGY_RATIO_OVERFLOW;
        }
    }

    let p4432 = p224.cross(p392).scale(l300).transform_dir(&inp.ma);
    let p4420 = p364 + p4432;
    let l4436 = p4420.dot(inp.nb) as f32;
    if l4436 < 0.0 {
        let k = (f64::from(l4436) - CT4_0_01) as f32;
        p364 -= inp.nb.scale(k);
    }
    p224 = vec3_soften(p224);

    MovingPointImpulseOutput {
        out_p: p364,
        out_v: p224,
        diag_flags,
        diag_vals,
    }
}

// ---------------------------------------------------------------------------
// Body_FixedPointImpulse (..)

/// Inputs for [`body_fixed_point_impulse`].
#[derive(Debug, Clone, Copy)]
pub struct FixedPointImpulseInput {
    pub ma: Mat3x4,
    pub vel: Vec3,
    pub spin: Vec3,
    pub ic: Vec3,
    pub pt: Vec3,
    pub nrm: Vec3,
    pub k36: f32,
    pub k40: f32,
    pub k44: f32,
    pub axis_x: Vec3,
    pub axis_y: Vec3,
}

/// Outputs of [`body_fixed_point_impulse`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedPointImpulseOutput {
    pub out_v: Vec3,
    pub out_w: Vec3,
    /// Pre-`Vec3_Soften` angular velocity (`P(820)`) for exact diagnostic logging.
    pub raw_w: Vec3,
    /// True when `|pt - ma.pos| == 0.0` (retail falls through; C++ `Vec3_OutOfBox` checks `vel`).
    pub arm_zero: bool,
    /// True when `vec3_out_of_box(raw_w, 200.0)` is set.
    pub w_out_of_box: bool,
}

/// Solves a body's contact impulse against a fixed point via a 4x4 linear system
/// (`Body_FixedPointImpulse`).
///
/// Preserves the retail `L(804) == 0` fall-through quirk, `f32`-before-widening 4x4 system
/// construction, `DMat_Inverse` `f32`-minor cofactors, and unsoftened `raw_w` diagnostic reporting.
#[must_use]
pub fn body_fixed_point_impulse(inp: &FixedPointImpulseInput) -> FixedPointImpulseOutput {
    let ma_pos = Vec3::new(inp.ma.m[9], inp.ma.m[10], inp.ma.m[11]);
    let p536 = inp.pt - ma_pos;
    let p268 = p536.normalized();
    let mut p680 = inp.nrm.cross(p268).normalized();
    let mut p76 = p268.cross(p680);
    let l804 = p536.length() as f32;
    let arm_zero = l804 == 0.0;

    if p680.dot(p680) == 0.0 {
        p680 = p268.cross(inp.axis_x).cross(p268).normalized();
        if p680.dot(p680) == 0.0 {
            p680 = p268.cross(inp.axis_y).cross(p268).normalized();
        }
        p76 = p268.cross(p680);
    }

    let l916 = inp.vel.dot(p268) as f32;
    let mut l1204 = (-inp.k40) * l916;
    if l916 < 0.0 {
        l1204 = l916;
    }

    let mut m424 = inp.ma;
    m424.m[9] = 0.0;
    m424.m[10] = 0.0;
    m424.m[11] = 0.0;
    let m1200 = Mat3x4::from_array([
        p680.x, p680.y, p680.z, p76.x, p76.y, p76.z, p268.x, p268.y, p268.z, 0.0, 0.0, 0.0,
    ]);
    let m472 = m1200.inverse();
    let m1152 = m424.mul_mat(&m472);
    let m376 = m1152.inverse();

    let m4884 = Mat3x4::IDENTITY.scale_columns(inp.ic);
    let m64 = m376.mul_mat(&m4884).mul_mat(&m1152);
    let m328 = m64.inverse();

    let p16 = inp.ic.mul_components(inp.spin);
    let p864 = p16.transform_dir(&m1152);
    let p724 = inp.vel.transform_dir(&m472);
    let mut p800 = Vec3::new(0.0, 0.0, l1204);
    let mut l256 = p864.z - (inp.k44 * inp.k36) * (p724.z - p800.z);
    if l256 * p864.z <= 0.0 {
        l256 = 0.0;
    }
    let mut p912 = Vec3::new(0.0, 0.0, l256);

    // Retail f32 expressions widened to f64 for 4x4 system rows (matching vehicle_physics.cpp:4467-4480).
    let r0 = f64::from(l804 * inp.k36);
    let r1 = f64::from((-l804) * inp.k36);
    let r2a = f64::from(l804 * m328.m[4]); // L(312) = m328.m[4]
    let r2b = f64::from(l804 * m328.m[1]); // L(324) = m328.m[1]
    let r3a = f64::from((-l804) * m328.m[3]); // L(316) = m328.m[3]
    let r3b = f64::from((-l804) * m328.m[0]); // L(328) = m328.m[0]
    let e = f64::from((l804 * m328.m[6]) * l256); // L(304) = m328.m[6]
    let f = f64::from(((-l804) * m328.m[7]) * l256); // L(300) = m328.m[7]
    let g = f64::from(p864.y - (l804 * inp.k36) * p724.x);
    let h = f64::from((l804 * inp.k36) * p724.y + p864.x);

    let sys = [
        [1.0, 0.0, 0.0, r0],
        [0.0, 1.0, r1, 0.0],
        [r2b, r2a, 1.0, 0.0],
        [r3b, r3a, 0.0, 1.0],
    ];
    let inv_sys = dmat4_inverse(&sys);
    let sol = dmat4_mul_row(&inv_sys, [h, g, f, e]);

    p912.x = sol[0] as f32;
    p912.y = sol[1] as f32;
    p800.x = sol[2] as f32;
    p800.y = sol[3] as f32;

    let p92 = p912.transform_dir(&m376);
    let raw_w = p92.div_components(inp.ic);
    let p280 = p800.transform_dir(&m1200);
    let w_out_of_box = vec3_out_of_box(raw_w, 200.0);
    let out_w = vec3_soften(raw_w);

    FixedPointImpulseOutput {
        out_v: p280,
        out_w,
        raw_w,
        arm_zero,
        w_out_of_box,
    }
}

// ---------------------------------------------------------------------------
// Body_ResetMotion & Body_AxisRestart

/// Outputs of [`body_reset_motion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyResetMotionOutput {
    pub vel_64: Vec3,
    pub saved_vel_2568: Vec3,
    pub lean_vel_220: Vec3,
    pub proj_vel_2544: Vec3,
    pub speed_3520: f32,
    pub proj_speed_3524: f32,
    pub water_damp_3216: Vec3,
    pub total_force_3180: Vec3,
    pub contact_force_3228: Vec3,
    pub vel_dir_2556: Vec3,
    pub fwd_speed_3528: f32,
    pub fwd_vel_2592: Vec3,
    pub accel_mag_3452: f32,
    pub eff_grav_3416: Vec3,
}

/// Resets linear velocity and contact/motion accumulators (`Body_ResetMotion`).
#[must_use]
pub fn body_reset_motion(ground_forward_2616: Vec3, gravity_3392: Vec3) -> BodyResetMotionOutput {
    // Retail computes dot(0, ground_forward_2616) * ground_forward_2616; preserves exact -0.0/NaN
    // propagation if ground_forward_2616 ever contains non-finite values.
    let d = 0.0_f64 * f64::from(ground_forward_2616.z)
        + 0.0_f64 * f64::from(ground_forward_2616.y)
        + 0.0_f64 * f64::from(ground_forward_2616.x);
    let fwd_vel_2592 = Vec3::new(
        (d * f64::from(ground_forward_2616.x)) as f32,
        (d * f64::from(ground_forward_2616.y)) as f32,
        (d * f64::from(ground_forward_2616.z)) as f32,
    );
    BodyResetMotionOutput {
        vel_64: Vec3::ZERO,
        saved_vel_2568: Vec3::ZERO,
        lean_vel_220: Vec3::ZERO,
        proj_vel_2544: Vec3::ZERO,
        speed_3520: 0.0,
        proj_speed_3524: 0.0,
        water_damp_3216: Vec3::ZERO,
        total_force_3180: Vec3::ZERO,
        contact_force_3228: Vec3::ZERO,
        vel_dir_2556: ground_forward_2616,
        fwd_speed_3528: 0.0,
        fwd_vel_2592,
        accel_mag_3452: 10.0,
        eff_grav_3416: gravity_3392,
    }
}

/// Inputs for [`body_axis_restart`].
#[derive(Debug, Clone, Copy)]
pub struct BodyAxisRestartInput {
    pub wheel_count: i32,
    pub ground_normal_208: Vec3,
    pub vel_64: Vec3,
    pub spin_76: Vec3,
    pub mat16: Mat3x4,
    pub axis_y: Vec3,
    pub gravity_3392: Vec3,
    pub airborne_6564: [i16; MAX_WHEELS],
    pub wheel_slip_6596: [i8; MAX_WHEELS],
    pub locked_6612: [i32; MAX_WHEELS],
    pub grip_flags: GripFlagsState,
}

/// Outputs of [`body_axis_restart`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyAxisRestartOutput {
    pub vel_64: Vec3,
    pub spin_76: Vec3,
    pub zero_3108: Vec3,
    pub speed_3520: f32,
    pub proj_speed_3524: f32,
    pub wheel_slip_6596: [i8; MAX_WHEELS],
    pub locked_6612: [i32; MAX_WHEELS],
    pub grip_flags: GripFlagsState,
    pub mat2400: Mat3x4,
    pub accel_mag_3452: f32,
    pub forward_2604: Vec3,
    pub ground_forward_2616: Vec3,
    pub proj_vel_2544: Vec3,
    pub vel_dir_2556: Vec3,
    pub fwd_speed_3528: f32,
    pub fwd_vel_2592: Vec3,
    pub eff_grav_3416: Vec3,
}

/// Projects velocity onto ground normal and spin onto tangent plane, resetting wheel slip/locks
/// (`Body_AxisRestart`).
#[must_use]
pub fn body_axis_restart(inp: &BodyAxisRestartInput) -> BodyAxisRestartOutput {
    const BA_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);

    let a = inp.ground_normal_208;
    let w = inp.vel_64;
    let p = f64::from(w.z) * f64::from(a.z)
        + f64::from(w.y) * f64::from(a.y)
        + f64::from(w.x) * f64::from(a.x);
    let new_w = Vec3::new(
        (p * f64::from(a.x)) as f32,
        (p * f64::from(a.y)) as f32,
        (p * f64::from(a.z)) as f32,
    );

    let v = inp.spin_76;
    let c1 = f64::from(v.z) * f64::from(a.y) - f64::from(a.z) * f64::from(v.y);
    let c2 = f64::from(a.z) * f64::from(v.x) - f64::from(v.z) * f64::from(a.x);
    let c3 = f64::from(v.y) * f64::from(a.x) - f64::from(v.x) * f64::from(a.y);
    let new_v = Vec3::new(
        (c2 * f64::from(a.z) - c3 * f64::from(a.y)) as f32,
        (c3 * f64::from(a.x) - c1 * f64::from(a.z)) as f32,
        (c1 * f64::from(a.y) - c2 * f64::from(a.x)) as f32,
    );

    let n = clamp_wheels(inp.wheel_count);
    let mut wheel_slip = inp.wheel_slip_6596;
    let mut locked = inp.locked_6612;
    for i in 0..n {
        wheel_slip[i] = 0;
        locked[i] = 0;
    }
    let mut grip_flags = inp.grip_flags;
    body_update_grip(
        inp.wheel_count,
        &wheel_slip,
        &inp.airborne_6564,
        &mut grip_flags,
    );

    let m = &inp.mat16.m;
    let ay = inp.axis_y;
    let f = Vec3::new(
        (f64::from(ay.z) * f64::from(m[6])
            + f64::from(ay.y) * f64::from(m[3])
            + f64::from(ay.x) * f64::from(m[0])) as f32,
        (f64::from(ay.z) * f64::from(m[7])
            + f64::from(ay.y) * f64::from(m[4])
            + f64::from(ay.x) * f64::from(m[1])) as f32,
        (f64::from(ay.z) * f64::from(m[8])
            + f64::from(ay.y) * f64::from(m[5])
            + f64::from(ay.x) * f64::from(m[2])) as f32,
    );
    let e = Vec3::new(
        (f64::from(a.y) * f64::from(f.z) - f64::from(f.y) * f64::from(a.z)) as f32,
        (f64::from(f.x) * f64::from(a.z) - f64::from(a.x) * f64::from(f.z)) as f32,
        (f64::from(f.y) * f64::from(a.x) - f64::from(a.y) * f64::from(f.x)) as f32,
    );
    let mut g = Vec3::new(
        (f64::from(e.y) * f64::from(a.z) - f64::from(e.z) * f64::from(a.y)) as f32,
        (f64::from(e.z) * f64::from(a.x) - f64::from(e.x) * f64::from(a.z)) as f32,
        (f64::from(e.x) * f64::from(a.y) - f64::from(e.y) * f64::from(a.x)) as f32,
    );
    g.normalize_in_place();

    let speed_3520 = new_w.length() as f32;
    let h = Vec3::new(
        (f64::from(new_w.y) * f64::from(a.z) - f64::from(new_w.z) * f64::from(a.y)) as f32,
        (f64::from(new_w.z) * f64::from(a.x) - f64::from(a.z) * f64::from(new_w.x)) as f32,
        (f64::from(new_w.x) * f64::from(a.y) - f64::from(new_w.y) * f64::from(a.x)) as f32,
    );
    let proj_vel_2544 = a.cross(h);
    let l = proj_vel_2544.length() as f32;
    let vel_dir_2556 = if f64::from(l) > BA_0_01 {
        proj_vel_2544 / l
    } else {
        g
    };
    let d = proj_vel_2544.dot(g) as f32;
    let fwd_vel_2592 = g.scale(d);

    BodyAxisRestartOutput {
        vel_64: new_w,
        spin_76: new_v,
        zero_3108: Vec3::ZERO,
        speed_3520,
        proj_speed_3524: l,
        wheel_slip_6596: wheel_slip,
        locked_6612: locked,
        grip_flags,
        mat2400: Mat3x4::IDENTITY,
        accel_mag_3452: 10.0,
        forward_2604: f,
        ground_forward_2616: g,
        proj_vel_2544,
        vel_dir_2556,
        fwd_speed_3528: d,
        fwd_vel_2592,
        eff_grav_3416: inp.gravity_3392,
    }
}

// ---------------------------------------------------------------------------
// Body_PrepareSteps

/// Inputs for [`body_prepare_steps`].
#[derive(Debug, Clone, Copy)]
pub struct BodyPrepareStepsInput {
    pub full: i32,
    pub frame_time: f64,
    pub wheel_count: i32,
    pub is_player_10048: u16,
    pub game_mode_10092: i32,
    pub braking_6844: i32,
    pub mass_9792: f32,
    pub downforce_9796: f32,
    pub drag_front_9800: f32,
    pub drag_side_9804: f32,
    pub proj_speed_3524: f32,
    pub saved_speed_9240: f32,
    pub mat2256: Mat3x4,
    pub saved_vel_2568: Vec3,
    pub saved_spin_3132: Vec3,
    pub inertia_8008: Vec3,
    pub total_force_3180: Vec3,
    pub total_torque_3264: Vec3,
    pub weight_3156: Vec3,
    pub mean_normal_196: Vec3,
    pub ground_normal_208: Vec3,
    pub ground_forward_2616: Vec3,
    pub vel_64: Vec3,
    pub wind_10484: Vec3,
    pub aero_arm_9908: Vec3,
    pub axis_z: Vec3,
    pub airborne_6564: [u16; MAX_WHEELS],
    pub prev_travel_3576: [f32; MAX_WHEELS],
    pub cur_hubs_100: [Vec3; MAX_WHEELS],
    pub prev_hubs_6116: [Vec3; MAX_WHEELS],
}

/// Outputs of [`body_prepare_steps`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyPrepareStepsOutput {
    pub mat8772: Mat3x4,
    pub mat8820: Mat3x4,
    pub mat8868: Mat3x4,
    pub mat8916: Mat3x4,
    pub mat8964: Mat3x4,
    pub mat9700: Mat3x4,
    pub vel_9012: Vec3,
    pub spin_world_9024: Vec3,
    pub spin_body_9036: Vec3,
    pub omega_body_9048: Vec3,
    pub force_9108: Vec3,
    pub torque_9168: Vec3,
    pub travel_9244: [f32; MAX_WHEELS],
    pub prev_pts_9308: [Vec3; MAX_WHEELS],
    pub cur_pts_9404: [Vec3; MAX_WHEELS],
    pub frame_dt_9500: f32,
    pub elapsed_9504: f32,
    pub rot_dt_9508: f32,
    pub lin_dt_9512: f32,
    pub step_count_f_9516: f32,
    pub step_count_9520: i32,
    pub step_idx_9524: i32,
    pub proj_speed_3524: f32,
    pub saved_speed_9240: f32,
    pub normal_body_9624: Vec3,
    pub slope_tan_9636: Vec3,
    pub slope_dir_9648: Vec3,
    pub weight_9684: Vec3,
    pub slope_len_9696: f32,
    pub drag_force_9748: Vec3,
    pub drag_torque_9760: Vec3,
}

#[inline]
fn vp_double_cross(a: Vec3, b: Vec3) -> Vec3 {
    let c1 = f64::from(a.y) * f64::from(b.z) - f64::from(b.y) * f64::from(a.z);
    let c2 = f64::from(b.x) * f64::from(a.z) - f64::from(a.x) * f64::from(b.z);
    let c3 = f64::from(b.y) * f64::from(a.x) - f64::from(a.y) * f64::from(b.x);
    Vec3::new(
        (c2 * f64::from(a.z) - c3 * f64::from(a.y)) as f32,
        (c3 * f64::from(a.x) - c1 * f64::from(a.z)) as f32,
        (c1 * f64::from(a.y) - c2 * f64::from(a.x)) as f32,
    )
}

#[inline]
fn vp_steps(t: f64, rate: f64) -> i32 {
    ((t * rate).floor() + 1.0) as i32
}

/// Prepares a body for the current frame's sub-steps (`Body_PrepareSteps`).
#[must_use]
pub fn body_prepare_steps(inp: &BodyPrepareStepsInput) -> BodyPrepareStepsOutput {
    const VP_RATE_NORMAL: f64 = f64::from_bits(0x4040_aaaa_aaaa_aaab);
    const VP_MASS_2500: f32 = f32::from_bits(0x451c_4000);
    const VP_RATE_HIGH: f64 = 100.0;
    const VP_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
    const VP_1E_4: f64 = f64::from_bits(0x3f1a_36e2_eb1c_432d);
    const VP_0_033: f64 = f64::from_bits(0x3fa0_e560_4189_374c);

    let mat8772 = Mat3x4::translation(inp.prev_hubs_6116[0]);
    let mat8820 = mat8772.inverse();
    let e = &mat8820.m;
    let mat8868 = inp.mat2256.mul_mat(&mat8820);
    let mat8916 = mat8868;
    let mat8964 = mat8868.inverse();

    let vel_9012 = inp.saved_vel_2568;
    let spin_world_9024 = inp.saved_spin_3132;
    let spin_body_9036 = inp.saved_spin_3132.transform_dir(&mat8964);
    let omega_body_9048 = spin_body_9036.div_components(inp.inertia_8008);

    let n = clamp_wheels(inp.wheel_count);
    let mut travel_9244 = [0.0_f32; MAX_WHEELS];
    let mut prev_pts_9308 = [Vec3::ZERO; MAX_WHEELS];
    let mut cur_pts_9404 = [Vec3::ZERO; MAX_WHEELS];
    for i in 0..n {
        travel_9244[i] = inp.prev_travel_3576[i];
        let p = inp.cur_hubs_100[i];
        cur_pts_9404[i] = Vec3::new(
            (f64::from(e[6]) * f64::from(p.z)
                + f64::from(e[3]) * f64::from(p.y)
                + f64::from(e[0]) * f64::from(p.x)
                + f64::from(e[9])) as f32,
            (f64::from(e[7]) * f64::from(p.z)
                + f64::from(e[4]) * f64::from(p.y)
                + f64::from(e[1]) * f64::from(p.x)
                + f64::from(e[10])) as f32,
            (f64::from(e[8]) * f64::from(p.z)
                + f64::from(e[5]) * f64::from(p.y)
                + f64::from(e[2]) * f64::from(p.x)
                + f64::from(e[11])) as f32,
        );
        let q = inp.prev_hubs_6116[i];
        prev_pts_9308[i] = Vec3::new(
            (f64::from(e[0]) * f64::from(q.x)
                + f64::from(q.z) * f64::from(e[6])
                + f64::from(q.y) * f64::from(e[3])
                + f64::from(e[9])) as f32,
            (f64::from(q.z) * f64::from(e[7])
                + f64::from(q.y) * f64::from(e[4])
                + f64::from(e[1]) * f64::from(q.x)
                + f64::from(e[10])) as f32,
            (f64::from(e[2]) * f64::from(q.x)
                + f64::from(q.z) * f64::from(e[8])
                + f64::from(q.y) * f64::from(e[5])
                + f64::from(e[11])) as f32,
        );
    }

    let frame_dt_9500 = inp.frame_time as f32;
    let mut step_count_9520 = vp_steps(inp.frame_time, VP_RATE_NORMAL);
    if (inp.is_player_10048 != 0 && inp.mass_9792 < VP_MASS_2500) || inp.game_mode_10092 != 0 {
        step_count_9520 = vp_steps(f64::from(frame_dt_9500), VP_RATE_HIGH);
    }
    let nf = f64::from(step_count_9520);
    let step_count_f_9516 = nf as f32;
    let mut lin_dt_9512 = (f64::from(frame_dt_9500) / nf) as f32;
    let mut rot_dt_9508 = lin_dt_9512;
    if inp.full == 0 {
        step_count_9520 = 1;
        lin_dt_9512 = frame_dt_9500;
        let air = &inp.airborne_6564;
        if inp.wheel_count == 4 && ((air[0] != 0 && air[2] != 0) || (air[1] != 0 && air[3] != 0)) {
            rot_dt_9508 = frame_dt_9500;
        }
        if inp.wheel_count == 2 && (air[0] != 0 || air[1] != 0) {
            rot_dt_9508 = frame_dt_9500;
        }
    }

    let mut proj_speed_3524 = inp.proj_speed_3524;
    let mut saved_speed_9240 = inp.saved_speed_9240;
    if f64::from(proj_speed_3524) < VP_0_1 && inp.braking_6844 != 0 {
        let c = vp_double_cross(inp.ground_normal_208, vel_9012);
        proj_speed_3524 = c.length() as f32;
        saved_speed_9240 = vel_9012.length() as f32;
    }

    let normal_body_9624 = inp.ground_normal_208.transform_dir(&mat8964);
    let a = inp.mean_normal_196;
    let z = inp.axis_z;
    let c1 = f64::from(z.z) * f64::from(a.y) - f64::from(z.y) * f64::from(a.z);
    let c2 = f64::from(z.x) * f64::from(a.z) - f64::from(z.z) * f64::from(a.x);
    let c3 = f64::from(z.y) * f64::from(a.x) - f64::from(z.x) * f64::from(a.y);
    let slope_tan_9636 = Vec3::new(
        (c2 * f64::from(a.z) - c3 * f64::from(a.y)) as f32,
        (c3 * f64::from(a.x) - c1 * f64::from(a.z)) as f32,
        (c1 * f64::from(a.y) - c2 * f64::from(a.x)) as f32,
    );
    let slope_len = slope_tan_9636.length();
    let slope_len_9696 = slope_len as f32;
    let slope_dir_9648 = if slope_len > VP_1E_4 {
        Vec3::new(
            (f64::from(slope_tan_9636.x) / slope_len) as f32,
            (f64::from(slope_tan_9636.y) / slope_len) as f32,
            (f64::from(slope_tan_9636.z) / slope_len) as f32,
        )
    } else {
        Vec3::ZERO
    };

    let off = inp.airborne_6564.iter().take(n).any(|&air| air == 0);
    let f0 = if off {
        f64::from(inp.downforce_9796) * f64::from(proj_speed_3524) * VP_0_033
    } else {
        0.0
    };
    let f = if f0 > 1.0 { 1.0_f32 } else { f0 as f32 };
    let d = Vec3::new(
        (f64::from(inp.wind_10484.x) - f64::from(inp.vel_64.x)) as f32,
        (f64::from(inp.wind_10484.y) - f64::from(inp.vel_64.y)) as f32,
        (f64::from(inp.wind_10484.z) - f64::from(inp.vel_64.z)) as f32,
    );
    let len = d.length() as f32;
    let dn = if len != 0.0 { d / len } else { d };
    let gf = inp.ground_forward_2616;
    let side = (f64::from(gf.z) * f64::from(dn.z)
        + f64::from(gf.y) * f64::from(dn.y)
        + f64::from(gf.x) * f64::from(dn.x))
    .abs() as f32;

    let m = &mat8868.m;
    let gx = -f64::from(inp.axis_z.x);
    let gy = -f64::from(inp.axis_z.y);
    let gz = -f64::from(inp.axis_z.z);
    let wx = (gz * f64::from(m[6]) + gy * f64::from(m[3]) + gx * f64::from(m[0])) as f32;
    let wy = (gz * f64::from(m[7]) + gy * f64::from(m[4]) + gx * f64::from(m[1])) as f32;
    let wz = gz * f64::from(m[8]) + gy * f64::from(m[5]) + gx * f64::from(m[2]);
    let k = f64::from(f) * f64::from(inp.mass_9792) * 10.0;
    let grav = Vec3::new(
        (f64::from(wx) * k) as f32,
        (f64::from(wy) * k) as f32,
        (wz * k) as f32,
    );
    let v100 = Vec3::new(
        (f64::from(d.x) * f64::from(len)) as f32,
        (f64::from(d.y) * f64::from(len)) as f32,
        (f64::from(d.z) * f64::from(len)) as f32,
    );
    let g = (1.0 - f64::from(side)) * f64::from(inp.drag_side_9804)
        + f64::from(side) * f64::from(inp.drag_front_9800);
    let drag = Vec3::new(
        (f64::from(v100.x) * g) as f32,
        (f64::from(v100.y) * g) as f32,
        (f64::from(v100.z) * g) as f32,
    );
    let drag_force_9748 = Vec3::new(
        (f64::from(drag.x) + f64::from(grav.x)) as f32,
        (f64::from(drag.y) + f64::from(grav.y)) as f32,
        (f64::from(drag.z) + f64::from(grav.z)) as f32,
    );
    let drag_torque_9760 = inp.aero_arm_9908.cross(drag.transform_dir(&mat8964));

    BodyPrepareStepsOutput {
        mat8772,
        mat8820,
        mat8868,
        mat8916,
        mat8964,
        mat9700: Mat3x4::IDENTITY,
        vel_9012,
        spin_world_9024,
        spin_body_9036,
        omega_body_9048,
        force_9108: inp.total_force_3180,
        torque_9168: inp.total_torque_3264,
        travel_9244,
        prev_pts_9308,
        cur_pts_9404,
        frame_dt_9500,
        elapsed_9504: 0.0,
        rot_dt_9508,
        lin_dt_9512,
        step_count_f_9516,
        step_count_9520,
        step_idx_9524: 1,
        proj_speed_3524,
        saved_speed_9240,
        normal_body_9624,
        slope_tan_9636,
        slope_dir_9648,
        weight_9684: inp.weight_3156,
        slope_len_9696,
        drag_force_9748,
        drag_torque_9760,
    }
}

// ---------------------------------------------------------------------------
// Body_FrameIntegrate ( core)

/// Inputs for [`body_frame_integrate`].
#[derive(Debug, Clone, Copy)]
pub struct BodyFrameIntegrateInput {
    pub dt: f32,
    pub mass_9792: f32,
    pub contact_count_10176: i32,
    pub push_count_10180: i32,
    pub saved_vel_2568: Vec3,
    pub weight_3156: Vec3,
    pub spin_76: Vec3,
    pub inertia_8008: Vec3,
    pub delta_omega_9060: Vec3,
    pub ground_normal_208: Vec3,
    pub mat2256: Mat3x4,
    pub mat2352: Mat3x4,
    pub contact_pts_10184: [Vec3; MAX_BODY_CONTACTS],
    pub contact_forces_a_10244: [Vec3; MAX_BODY_CONTACTS],
    pub contact_forces_b_10304: [Vec3; MAX_BODY_CONTACTS],
    pub push_a_10364: [Vec3; MAX_BODY_PUSHES],
    pub push_b_10424: [Vec3; MAX_BODY_PUSHES],
}

/// Outputs of [`body_frame_integrate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyFrameIntegrateOutput {
    pub mat8772: Mat3x4,
    pub mat8820: Mat3x4,
    pub mat8868: Mat3x4,
    pub mat8916: Mat3x4,
    pub mat8964: Mat3x4,
    pub mat9700: Mat3x4,
    pub vel_9012: Vec3,
    pub spin_world_9024: Vec3,
    pub spin_body_9036: Vec3,
    pub omega_body_9048: Vec3,
    pub delta_omega_9060: Vec3,
    pub normal_body_9624: Vec3,
}

/// Integrates a body's contact forces, pushes, momentum, spin, and pose over `dt`
/// (`Body_FrameIntegrate` core).
#[must_use]
pub fn body_frame_integrate(inp: &BodyFrameIntegrateInput) -> BodyFrameIntegrateOutput {
    let mut vel_9012 = inp.saved_vel_2568;
    let m_inv_old = inp.mat2352;
    let m = &m_inv_old.m;
    let mut acc = inp.weight_3156;
    let mut sum = Vec3::ZERO;

    let nc = clamp_contacts(inp.contact_count_10176);
    for i in 0..nc {
        let f = inp.contact_forces_a_10244[i];
        let g = inp.contact_forces_b_10304[i];
        let t = Vec3::new(
            (f64::from(g.x) + f64::from(f.x)) as f32,
            (f64::from(g.y) + f64::from(f.y)) as f32,
            (f64::from(f.z) + f64::from(g.z)) as f32,
        );
        acc += t;
        let a = f64::from(m[6]) * f64::from(f.z)
            + f64::from(f.x) * f64::from(m[0])
            + f64::from(f.y) * f64::from(m[3]);
        let b = f64::from(m[1]) * f64::from(f.x)
            + f64::from(f.z) * f64::from(m[7])
            + f64::from(f.y) * f64::from(m[4]);
        let c = f64::from(m[2]) * f64::from(f.x)
            + f64::from(f.z) * f64::from(m[8])
            + f64::from(f.y) * f64::from(m[5]);
        let p = inp.contact_pts_10184[i];
        let tx = (c * f64::from(p.y) - b * f64::from(p.z)) as f32;
        let ty = (a * f64::from(p.z) - c * f64::from(p.x)) as f32;
        let tz = b * f64::from(p.x) - a * f64::from(p.y);
        sum.x = (f64::from(sum.x) + f64::from(tx)) as f32;
        sum.y = (f64::from(ty) + f64::from(sum.y)) as f32;
        sum.z = (tz + f64::from(sum.z)) as f32;
    }

    let np = clamp_pushes(inp.push_count_10180);
    for i in 0..np {
        let h = inp.push_a_10364[i];
        let k = inp.push_b_10424[i];
        let t = Vec3::new(
            (f64::from(h.x) + f64::from(k.x)) as f32,
            (f64::from(h.y) + f64::from(k.y)) as f32,
            (f64::from(h.z) + f64::from(k.z)) as f32,
        );
        sum += t;
    }

    let k = f64::from(inp.dt) / f64::from(inp.mass_9792);
    let dv = Vec3::new(
        (f64::from(acc.x) * k) as f32,
        (f64::from(acc.y) * k) as f32,
        (f64::from(acc.z) * k) as f32,
    );
    vel_9012 += dv;

    let v = inp.spin_76;
    let mut spin_body_9036 = Vec3::new(
        (f64::from(m[6]) * f64::from(v.z)
            + f64::from(m[3]) * f64::from(v.y)
            + f64::from(v.x) * f64::from(m[0])) as f32,
        (f64::from(m[7]) * f64::from(v.z)
            + f64::from(m[1]) * f64::from(v.x)
            + f64::from(m[4]) * f64::from(v.y)) as f32,
        (f64::from(m[8]) * f64::from(v.z)
            + f64::from(m[2]) * f64::from(v.x)
            + f64::from(m[5]) * f64::from(v.y)) as f32,
    );
    let ds = Vec3::new(
        (f64::from(sum.x) * f64::from(inp.dt)) as f32,
        (f64::from(sum.y) * f64::from(inp.dt)) as f32,
        (f64::from(sum.z) * f64::from(inp.dt)) as f32,
    );
    spin_body_9036 += ds;
    let omega_pre = spin_body_9036.div_components(inp.inertia_8008);

    let n_mat = &inp.mat2256.m;
    let spin_world_9024 = Vec3::new(
        (f64::from(n_mat[6]) * f64::from(spin_body_9036.z)
            + f64::from(n_mat[3]) * f64::from(spin_body_9036.y)
            + f64::from(spin_body_9036.x) * f64::from(n_mat[0])) as f32,
        (f64::from(n_mat[7]) * f64::from(spin_body_9036.z)
            + f64::from(n_mat[1]) * f64::from(spin_body_9036.x)
            + f64::from(n_mat[4]) * f64::from(spin_body_9036.y)) as f32,
        (f64::from(n_mat[8]) * f64::from(spin_body_9036.z)
            + f64::from(n_mat[2]) * f64::from(spin_body_9036.x)
            + f64::from(n_mat[5]) * f64::from(spin_body_9036.y)) as f32,
    );

    let dd = Vec3::new(
        (f64::from(inp.delta_omega_9060.x) * 0.5) as f32,
        (f64::from(inp.delta_omega_9060.y) * 0.5) as f32,
        (f64::from(inp.delta_omega_9060.z) * 0.5) as f32,
    );
    let spin = Vec3::new(
        (f64::from(omega_pre.x) - f64::from(dd.x)) as f32,
        (f64::from(omega_pre.y) - f64::from(dd.y)) as f32,
        (f64::from(omega_pre.z) - f64::from(dd.z)) as f32,
    );
    let roll = spin.scale(inp.dt).length() as f32;
    let mat9700 = Mat3x4::look_at(Vec3::ZERO, spin, roll);
    let tr = Mat3x4::translation(vel_9012.scale(inp.dt));
    let mat8916 = inp.mat2256;
    let mat8868 = mat9700.mul_mat(&mat8916).mul_mat(&tr);
    let mat8964 = mat8868.inverse();
    let normal_body_9624 = inp.ground_normal_208.transform_dir(&mat8964);
    let spin_body_9036 = spin_world_9024.transform_dir(&mat8964);
    let omega_body_9048 = spin_body_9036.div_components(inp.inertia_8008);

    BodyFrameIntegrateOutput {
        mat8772: Mat3x4::IDENTITY,
        mat8820: Mat3x4::IDENTITY,
        mat8868,
        mat8916,
        mat8964,
        mat9700,
        vel_9012,
        spin_world_9024,
        spin_body_9036,
        omega_body_9048,
        delta_omega_9060: Vec3::ZERO,
        normal_body_9624,
    }
}

// ---------------------------------------------------------------------------
// Body_EndSteps (Body_EndSteps..)

/// Inputs for [`body_end_steps`].
#[derive(Debug, Clone, Copy)]
pub struct BodyEndStepsInput {
    pub keep: i32,
    pub game_frame_time: f32,
    pub wheel_count: i32,
    pub last_hit_step_15372: i32,
    pub step_count_9520: i32,
    pub lin_dt_9512: f32,
    pub frame_dt_9500: f32,
    pub normal_accel_9788: f32,
    pub mass_9792: f32,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
    pub ground_normal_208: Vec3,
    pub inertia_8008: Vec3,
    pub old_omega_88: Vec3,
    pub extra_vel_2580: Vec3,
    pub vel_9012: Vec3,
    pub spin_world_9024: Vec3,
    pub spin_body_9036: Vec3,
    pub omega_body_9048: Vec3,
    pub delta_omega_9060: Vec3,
    pub normal_body_9624: Vec3,
    pub mat8772: Mat3x4,
    pub mat8868: Mat3x4,
    pub mat8916: Mat3x4,
    pub mat8964: Mat3x4,
    pub mat9700: Mat3x4,
    pub airborne_6564: [u16; MAX_WHEELS],
    pub travel_9244: [f32; MAX_WHEELS],
    pub wheel_pts_9528: [Vec3; MAX_WHEELS],
    pub spring_force_8740: [f32; MAX_WHEELS],
}

/// Outputs of [`body_end_steps`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyEndStepsOutput {
    pub mat9700: Mat3x4,
    pub mat8868: Mat3x4,
    pub mat8964: Mat3x4,
    pub normal_body_9624: Vec3,
    pub spin_body_9036: Vec3,
    pub omega_body_9048: Vec3,
    pub vel_9012: Vec3,
    pub vel_64: Vec3,
    pub mat16: Mat3x4,
    pub mat2304: Mat3x4,
    pub ang_accel_13240: Vec3,
    pub omega_88: Vec3,
    pub spin_76: Vec3,
    pub spring_3544: [f32; MAX_WHEELS],
    pub wheel_hubs_100: [Vec3; MAX_WHEELS],
    pub normal_load_3360: [f32; MAX_WHEELS],
    pub load_share_9808: [f32; MAX_WHEELS],
    /// Present when `angle_f2pi(ang6[3])` returns `None` (C++ reports fatal via `Angle_F2Pi`).
    pub bad_angle: Option<f32>,
}

#[inline]
fn fe_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        (f64::from(a.y) * f64::from(b.z) - f64::from(a.z) * f64::from(b.y)) as f32,
        (f64::from(a.z) * f64::from(b.x) - f64::from(a.x) * f64::from(b.z)) as f32,
        (f64::from(a.x) * f64::from(b.y) - f64::from(a.y) * f64::from(b.x)) as f32,
    )
}

/// Finalizes a body's frame, velocities, acceleration, and wheel loads after its sub-steps
/// (`Body_EndSteps`..).
#[must_use]
pub fn body_end_steps(inp: &BodyEndStepsInput) -> BodyEndStepsOutput {
    const FE_0_1_F32: f32 = f32::from_bits(0x3dcc_cccd);
    const FE_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
    const FE_0_6: f64 = f64::from_bits(0x3fe3_3333_3333_3333);

    let mut mat9700 = inp.mat9700;
    let mut mat8868 = inp.mat8868;
    let mut mat8964 = inp.mat8964;
    let mut normal_body_9624 = inp.normal_body_9624;
    let mut spin_body_9036 = inp.spin_body_9036;
    let mut omega_body_9048 = inp.omega_body_9048;
    let mut vel_9012 = inp.vel_9012;
    let mut bad_angle = None;

    if inp.last_hit_step_15372 < inp.step_count_9520 {
        let hx = f64::from(inp.delta_omega_9060.x) * 0.5;
        let hy = (f64::from(inp.delta_omega_9060.y) * 0.5) as f32;
        let hz = (f64::from(inp.delta_omega_9060.z) * 0.5) as f32;
        let e = Vec3::new(
            (f64::from(omega_body_9048.x) - hx) as f32,
            (f64::from(omega_body_9048.y) - f64::from(hy)) as f32,
            (f64::from(omega_body_9048.z) - f64::from(hz)) as f32,
        );
        let k = inp.lin_dt_9512;
        let v = Vec3::new(
            (f64::from(e.x) * f64::from(k)) as f32,
            (f64::from(e.y) * f64::from(k)) as f32,
            (f64::from(e.z) * f64::from(k)) as f32,
        );
        let roll = v.length() as f32;
        mat9700 = Mat3x4::look_at(Vec3::ZERO, e, roll);
        let t0 = f64::from(vel_9012.x) + f64::from(inp.extra_vel_2580.x);
        let t1 = (f64::from(vel_9012.y) + f64::from(inp.extra_vel_2580.y)) as f32;
        let t2 = (f64::from(vel_9012.z) + f64::from(inp.extra_vel_2580.z)) as f32;
        let tv = Vec3::new(
            (t0 * f64::from(k)) as f32,
            (f64::from(t1) * f64::from(k)) as f32,
            (f64::from(t2) * f64::from(k)) as f32,
        );
        let t_mat = Mat3x4::translation(tv);
        mat8868 = mat9700.mul_mat(&inp.mat8916).mul_mat(&t_mat);
        mat8964 = mat8868.inverse();
        let inv = &mat8964.m;
        let n = inp.ground_normal_208;
        normal_body_9624 = Vec3::new(
            (f64::from(inv[3]) * f64::from(n.y)
                + f64::from(inv[6]) * f64::from(n.z)
                + f64::from(n.x) * f64::from(inv[0])) as f32,
            (f64::from(inv[4]) * f64::from(n.y)
                + f64::from(inv[1]) * f64::from(n.x)
                + f64::from(inv[7]) * f64::from(n.z)) as f32,
            (f64::from(inv[5]) * f64::from(n.y)
                + f64::from(inv[2]) * f64::from(n.x)
                + f64::from(inv[8]) * f64::from(n.z)) as f32,
        );
        let w = inp.spin_world_9024;
        spin_body_9036 = Vec3::new(
            (f64::from(inv[3]) * f64::from(w.y)
                + f64::from(inv[6]) * f64::from(w.z)
                + f64::from(w.x) * f64::from(inv[0])) as f32,
            (f64::from(inv[4]) * f64::from(w.y)
                + f64::from(inv[1]) * f64::from(w.x)
                + f64::from(inv[7]) * f64::from(w.z)) as f32,
            (f64::from(inv[5]) * f64::from(w.y)
                + f64::from(inv[2]) * f64::from(w.x)
                + f64::from(inv[8]) * f64::from(w.z)) as f32,
        );
        omega_body_9048 = spin_body_9036.div_components(inp.inertia_8008);
    }

    let nw = clamp_wheels(inp.wheel_count);
    if inp.keep == 0 && nw > 0 {
        let mut nfree = 0i32;
        for &air in inp.airborne_6564.iter().take(nw) {
            if air == 0 {
                nfree += 1;
            }
        }
        if nfree > 1 {
            let n = inp.ground_normal_208;
            let dot = f64::from(vel_9012.z) * f64::from(n.z)
                + f64::from(vel_9012.y) * f64::from(n.y)
                + f64::from(n.x) * f64::from(vel_9012.x);
            if dot.abs() > FE_0_1 {
                let sg = if dot > 0.0 { 1.0_f32 } else { -1.0_f32 };
                let c0 =
                    f64::from(vel_9012.z) * f64::from(n.y) - f64::from(n.z) * f64::from(vel_9012.y);
                let c1 =
                    f64::from(n.z) * f64::from(vel_9012.x) - f64::from(vel_9012.z) * f64::from(n.x);
                let c2 =
                    f64::from(vel_9012.y) * f64::from(n.x) - f64::from(vel_9012.x) * f64::from(n.y);
                let d0 = (c1 * f64::from(n.z) - c2 * f64::from(n.y)) as f32;
                let d1 = (c2 * f64::from(n.x) - c0 * f64::from(n.z)) as f32;
                let d2 = c0 * f64::from(n.y) - c1 * f64::from(n.x);
                let m0 = f64::from(n.x) * f64::from(FE_0_1_F32);
                let m1 = (f64::from(n.y) * f64::from(FE_0_1_F32)) as f32;
                let m2 = (f64::from(n.z) * f64::from(FE_0_1_F32)) as f32;
                let m1s = (f64::from(m1) * f64::from(sg)) as f32;
                let m2s = (f64::from(m2) * f64::from(sg)) as f32;
                vel_9012 = Vec3::new(
                    (m0 * f64::from(sg) + f64::from(d0)) as f32,
                    (f64::from(d1) + f64::from(m1s)) as f32,
                    (d2 + f64::from(m2s)) as f32,
                );
            }
            let m = &mat8868.m;
            let y = inp.axis_y;
            let u = Vec3::new(
                (f64::from(y.z) * f64::from(m[6])
                    + f64::from(y.y) * f64::from(m[3])
                    + f64::from(y.x) * f64::from(m[0])) as f32,
                (f64::from(y.z) * f64::from(m[7])
                    + f64::from(y.y) * f64::from(m[4])
                    + f64::from(y.x) * f64::from(m[1])) as f32,
                (f64::from(y.z) * f64::from(m[8])
                    + f64::from(y.y) * f64::from(m[5])
                    + f64::from(y.x) * f64::from(m[2])) as f32,
            );
            let a1 = fe_cross(n, u);
            let b = fe_cross(a1, n);
            let zz = inp.axis_z.transform_dir(&mat8868);
            if f64::from(zz.z) > FE_0_6 {
                let mut ang6 = matrix_to_angles(&mat8868);
                let a3_f = ang6[3] as f32;
                match angle_f2pi(a3_f) {
                    Some(wrapped) => ang6[3] = f64::from(wrapped),
                    None => {
                        bad_angle = Some(a3_f);
                        ang6[3] = f64::from(a3_f);
                    }
                }
                let yaw = (-f64::from(b.x)).atan2(f64::from(b.y)) as f32;
                let bz_dot = f64::from(b.z) * f64::from(inp.axis_z.z)
                    + f64::from(b.y) * f64::from(inp.axis_z.y)
                    + f64::from(b.x) * f64::from(inp.axis_z.x);
                let sgn = if le_or_unordered(bz_dot, 0.0) {
                    1.0
                } else {
                    -1.0
                };
                let p = 0.5_f64.powf(f64::from(inp.frame_dt_9500) * 10.0) as f32;
                let qq = 1.0 - f64::from(p);
                let qf = qq as f32;
                ang6[3] = qq * f64::from(yaw) + f64::from(p) * ang6[3];
                ang6[4] = safe_acos(f64::from(n.z)) * sgn * f64::from(qf) + f64::from(p) * ang6[4];
                ang6[5] *= f64::from(p);
                mat8868 = matrix_from_pose(ang6[0], ang6[1], ang6[2], ang6[3], ang6[4], ang6[5]);
            }
        }
    }

    let vel_64 = vel_9012;
    let mat16 = mat8868.mul_mat(&inp.mat8772);
    let mat2304 = mat16.inverse();
    let dv = Vec3::new(
        (f64::from(inp.old_omega_88.x) - f64::from(omega_body_9048.x)) as f32,
        (f64::from(inp.old_omega_88.y) - f64::from(omega_body_9048.y)) as f32,
        (f64::from(inp.old_omega_88.z) - f64::from(omega_body_9048.z)) as f32,
    );
    let ang_accel_13240 = dv / inp.game_frame_time;
    let omega_88 = omega_body_9048;
    let spin_76 = inp.spin_world_9024;

    let mut spring_3544 = [0.0_f32; MAX_WHEELS];
    let mut wheel_hubs_100 = [Vec3::ZERO; MAX_WHEELS];
    let mut normal_load_3360 = [0.0_f32; MAX_WHEELS];
    let mut load_share_9808 = [0.0_f32; MAX_WHEELS];
    let denom = f64::from(inp.normal_accel_9788) * f64::from(inp.mass_9792);
    for i in 0..nw {
        spring_3544[i] = inp.travel_9244[i];
        wheel_hubs_100[i] = inp.wheel_pts_9528[i].transform_point(&inp.mat8772);
        let sf_abs = f64::from(inp.spring_force_8740[i]).abs();
        normal_load_3360[i] = if inp.airborne_6564[i] != 0 {
            0.0
        } else {
            sf_abs as f32
        };
        load_share_9808[i] = (sf_abs / denom) as f32;
    }

    BodyEndStepsOutput {
        mat9700,
        mat8868,
        mat8964,
        normal_body_9624,
        spin_body_9036,
        omega_body_9048,
        vel_9012,
        vel_64,
        mat16,
        mat2304,
        ang_accel_13240,
        omega_88,
        spin_76,
        spring_3544,
        wheel_hubs_100,
        normal_load_3360,
        load_share_9808,
        bad_angle,
    }
}

// ---------------------------------------------------------------------------
// Body_NextFrame (..)

/// Inputs for [`body_next_frame`].
#[derive(Debug, Clone, Copy)]
pub struct BodyNextFrameInput {
    pub dt: f32,
    pub wheel_count: i32,
    pub all_airborne_6580: u8,
    pub front_air_6581: u8,
    pub left_air_6582: u8,
    pub rear_air_6583: u8,
    pub right_air_6584: u8,
    pub any_air_6586: u8,
    pub max_spring_3640: f32,
    pub speed_3520: f32,
    pub mass_9792: f32,
    pub ground_height_8736: f32,
    pub lift_scale_674458: f32,
    pub ease_base_67445c: f32,
    pub axis_x: Vec3,
    pub axis_z: Vec3,
    pub mat16: Mat3x4,
    pub mat2304: Mat3x4,
    pub ground_normal_208: Vec3,
    pub ground_point_8724: Vec3,
    pub ground_forward_2616: Vec3,
    pub forward_2604: Vec3,
    pub saved_vel_2568: Vec3,
    pub total_force_3180: Vec3,
    pub tyre_force_3192: Vec3,
    pub gravity_3392: Vec3,
    pub airborne_6564: [u16; MAX_WHEELS],
    pub spring_len_7028: [f32; MAX_WHEELS],
    pub spring_rest_8060: [f32; MAX_WHEELS],
    pub wheel_comp_3608: [f32; MAX_WHEELS],
    pub hubs_7356: [Vec3; MAX_WHEELS],
    pub wheel_normals: [Vec3; MAX_WHEELS],
}

/// Outputs of [`body_next_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyNextFrameOutput {
    pub out_frame: Mat3x4,
    pub write_vel_64: bool,
    pub vel_64: Vec3,
}

#[inline]
fn bf_pair(a: f32, b: f32) -> (f32, f32) {
    let lo = if b < a { b } else { a };
    let hi = if a < b { b } else { a };
    (lo, hi)
}

#[inline]
fn bf_mid(p: Vec3, q: Vec3) -> Vec3 {
    let x = f64::from(p.x) + f64::from(q.x);
    let y = (f64::from(p.y) + f64::from(q.y)) as f32;
    let z = (f64::from(p.z) + f64::from(q.z)) as f32;
    Vec3::new(
        (x * 0.5) as f32,
        (f64::from(y) * 0.5) as f32,
        (f64::from(z) * 0.5) as f32,
    )
}

#[inline]
fn bf_centroid(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    const BF_0_33: f32 = f32::from_bits(0x3ea8_f5c3);
    let ab = Vec3::new(
        (f64::from(a.x) + f64::from(b.x)) as f32,
        (f64::from(a.y) + f64::from(b.y)) as f32,
        (f64::from(a.z) + f64::from(b.z)) as f32,
    );
    let sum = Vec3::new(
        (f64::from(ab.x) + f64::from(c.x)) as f32,
        (f64::from(ab.y) + f64::from(c.y)) as f32,
        (f64::from(ab.z) + f64::from(c.z)) as f32,
    );
    Vec3::new(
        (f64::from(sum.x) * f64::from(BF_0_33)) as f32,
        (f64::from(sum.y) * f64::from(BF_0_33)) as f32,
        (f64::from(sum.z) * f64::from(BF_0_33)) as f32,
    )
}

#[inline]
fn bf_x_axis(axis_x: Vec3, m: &Mat3x4) -> Vec3 {
    let r = &m.m;
    Vec3::new(
        (f64::from(axis_x.z) * f64::from(r[6])
            + f64::from(axis_x.y) * f64::from(r[3])
            + f64::from(axis_x.x) * f64::from(r[0])) as f32,
        (f64::from(axis_x.z) * f64::from(r[7])
            + f64::from(axis_x.y) * f64::from(r[4])
            + f64::from(axis_x.x) * f64::from(r[1])) as f32,
        (f64::from(axis_x.z) * f64::from(r[8])
            + f64::from(axis_x.y) * f64::from(r[5])
            + f64::from(axis_x.x) * f64::from(r[2])) as f32,
    )
}

/// Computes a body's next frame from its wheel supports or free motion
/// (`Body_NextFrame`..).
#[must_use]
pub fn body_next_frame(inp: &BodyNextFrameInput) -> BodyNextFrameOutput {
    const BF_0_33: f32 = f32::from_bits(0x3ea8_f5c3);
    const BF_0_6: f64 = f64::from_bits(0x3fe3_3333_3333_3333);
    const BF_TILT_SCALE: f64 = f64::from_bits(0x3f86_52bd_3c36_1134);
    const BF_TILT_MAX: f64 = f64::from_bits(0x3fa6_45a1_cac0_8312);
    const BF_TILT_CAP: f32 = f32::from_bits(1_026_698_510);
    const BF_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);
    const BF_0_2: f64 = f64::from_bits(0x3fc9_9999_9999_999a);

    if inp.all_airborne_6580 != 0 {
        return BodyNextFrameOutput {
            out_frame: inp.mat16,
            write_vel_64: false,
            vel_64: Vec3::ZERO,
        };
    }

    let n = inp.ground_normal_208;
    let mut write_vel_64 = false;
    let mut vel_64 = Vec3::ZERO;

    let res = if inp.any_air_6586 != 0 && ge_or_unordered(inp.max_spring_3640, 1.0) {
        let mut m = n;
        let mut v = Vec3::ZERO;
        let mut c = Vec3::ZERO;
        let mut k1 = 0.0_f32;
        let mut k2 = 0.0_f32;
        let mut sum = 0.0_f32;
        let nw = clamp_wheels(inp.wheel_count);
        for i in 0..nw {
            let t = f64::from(inp.spring_len_7028[i]);
            let ax = (t * f64::from(inp.axis_z.x)) as f32;
            let ay = (t * f64::from(inp.axis_z.y)) as f32;
            let w = inp.hubs_7356[i];
            let p = Vec3::new(
                (f64::from(w.x) - f64::from(ax)) as f32,
                (f64::from(w.y) - f64::from(ay)) as f32,
                (f64::from(w.z) - t * f64::from(inp.axis_z.z)) as f32,
            );
            c += p;
            sum = (f64::from(sum) + f64::from(inp.spring_rest_8060[i])) as f32;
        }
        sum = (f64::from(sum) * 0.25) as f32;
        c = c.scale(0.25);

        let g = inp.ground_forward_2616;
        let wn = &inp.wheel_normals;
        if inp.front_air_6581 != 0 {
            (k1, k2) = bf_pair(inp.wheel_comp_3608[0], inp.wheel_comp_3608[1]);
            m = bf_mid(wn[2], wn[3]);
            v = g;
        } else if inp.left_air_6582 != 0 {
            (k1, k2) = bf_pair(inp.wheel_comp_3608[0], inp.wheel_comp_3608[2]);
            m = bf_mid(wn[1], wn[3]);
            v = Vec3::new(
                (f64::from(m.y) * f64::from(g.z) - f64::from(m.z) * f64::from(g.y)) as f32,
                (f64::from(m.z) * f64::from(g.x) - f64::from(m.x) * f64::from(g.z)) as f32,
                (f64::from(m.x) * f64::from(g.y) - f64::from(m.y) * f64::from(g.x)) as f32,
            );
        } else if inp.right_air_6584 != 0 {
            (k1, k2) = bf_pair(inp.wheel_comp_3608[1], inp.wheel_comp_3608[3]);
            m = bf_mid(wn[0], wn[2]);
            v = Vec3::new(
                (f64::from(m.z) * f64::from(g.y) - f64::from(m.y) * f64::from(g.z)) as f32,
                (f64::from(m.x) * f64::from(g.z) - f64::from(m.z) * f64::from(g.x)) as f32,
                (f64::from(m.y) * f64::from(g.x) - f64::from(m.x) * f64::from(g.y)) as f32,
            );
        } else if inp.rear_air_6583 != 0 {
            (k1, k2) = bf_pair(inp.wheel_comp_3608[2], inp.wheel_comp_3608[3]);
            v = Vec3::new(-g.x, -g.y, -g.z);
            let x = f64::from(wn[0].x) + f64::from(wn[1].x);
            let y = f64::from(wn[0].y) + f64::from(wn[1].y);
            let z = f64::from(wn[0].z) + f64::from(wn[1].z);
            m = Vec3::new((x * 0.5) as f32, (y * 0.5) as f32, (z * 0.5) as f32);
        } else if inp.airborne_6564[0] != 0 {
            k1 = inp.wheel_comp_3608[0];
            k2 = k1;
            m = bf_centroid(wn[1], wn[2], wn[3]);
            let x_ax = bf_x_axis(inp.axis_x, &inp.mat16);
            v = Vec3::new(
                (f64::from(g.x) - f64::from(x_ax.x)) as f32,
                (f64::from(g.y) - f64::from(x_ax.y)) as f32,
                (f64::from(g.z) - f64::from(x_ax.z)) as f32,
            );
        } else if inp.airborne_6564[1] != 0 {
            k1 = inp.wheel_comp_3608[1];
            k2 = k1;
            let x_ax = bf_x_axis(inp.axis_x, &inp.mat16);
            v = Vec3::new(
                (f64::from(x_ax.x) + f64::from(g.x)) as f32,
                (f64::from(x_ax.y) + f64::from(g.y)) as f32,
                (f64::from(x_ax.z) + f64::from(g.z)) as f32,
            );
            m = bf_centroid(wn[0], wn[2], wn[3]);
        } else if inp.airborne_6564[2] != 0 || inp.airborne_6564[3] != 0 {
            let h = inp.airborne_6564[2] == 0;
            k1 = if h {
                inp.wheel_comp_3608[3]
            } else {
                inp.wheel_comp_3608[2]
            };
            k2 = k1;
            let x_ax = bf_x_axis(inp.axis_x, &inp.mat16);
            let neg_g = Vec3::new(-g.x, -g.y, -g.z);
            v = Vec3::new(
                (f64::from(neg_g.x) - f64::from(x_ax.x)) as f32,
                (f64::from(neg_g.y) - f64::from(x_ax.y)) as f32,
                (f64::from(neg_g.z) - f64::from(x_ax.z)) as f32,
            );
            let b_sum = if !h {
                let a_sum = Vec3::new(
                    (f64::from(wn[1].x) + f64::from(wn[0].x)) as f32,
                    (f64::from(wn[1].y) + f64::from(wn[0].y)) as f32,
                    (f64::from(wn[1].z) + f64::from(wn[0].z)) as f32,
                );
                Vec3::new(
                    (f64::from(a_sum.x) + f64::from(wn[3].x)) as f32,
                    (f64::from(a_sum.y) + f64::from(wn[3].y)) as f32,
                    (f64::from(a_sum.z) + f64::from(wn[3].z)) as f32,
                )
            } else {
                let a_sum = Vec3::new(
                    (f64::from(wn[2].x) + f64::from(wn[1].x)) as f32,
                    (f64::from(wn[1].y) + f64::from(wn[2].y)) as f32,
                    (f64::from(wn[1].z) + f64::from(wn[2].z)) as f32,
                );
                Vec3::new(
                    (f64::from(a_sum.x) + f64::from(wn[0].x)) as f32,
                    (f64::from(a_sum.y) + f64::from(wn[0].y)) as f32,
                    (f64::from(a_sum.z) + f64::from(wn[0].z)) as f32,
                )
            };
            m = Vec3::new(
                (f64::from(b_sum.x) * f64::from(BF_0_33)) as f32,
                (f64::from(b_sum.y) * f64::from(BF_0_33)) as f32,
                (f64::from(b_sum.z) * f64::from(BF_0_33)) as f32,
            );
        }

        k1 = (f64::from(k1) - f64::from(sum)) as f32;
        k1 = k1.clamp(0.0, 1.0);
        k2 = k2.clamp(0.0, 1.0);

        let r_axis = m.cross(v).transform_dir(&inp.mat2304);
        v = v.scale((f64::from(k1) * f64::from(inp.dt) * 10.0) as f32);
        let k3 = (f64::from(inp.dt) * BF_0_6) as f32;
        v -= m.scale(k3);
        if gt_or_unordered(v.z, 0.0) {
            v.z = 0.0;
        }
        if inp.speed_3520 < 10.0 {
            write_vel_64 = true;
            vel_64 = inp.saved_vel_2568 + v;
        }
        v -= m.scale(k3);
        let lift = if inp.max_spring_3640 < 3.0 {
            (f64::from(inp.lift_scale_674458) * 3.0) as f32
        } else {
            inp.lift_scale_674458
        };
        let t_mat = Mat3x4::translation(v.scale(inp.dt));
        let roll = (f64::from(lift) * f64::from(k2) * f64::from(inp.dt) * PI_RETAIL) as f32;
        let l_mat = Mat3x4::look_at(c, r_axis, roll);
        l_mat.mul_mat(&inp.mat16).mul_mat(&t_mat)
    } else {
        let a_sum = inp.total_force_3180 + inp.tyre_force_3192;
        let u = a_sum / inp.mass_9792;
        let a_gz = n.scale(inp.gravity_3392.z);
        let q = (inp.gravity_3392 - a_gz) - u;
        let f = n.cross(q).cross(n);
        let g = inp.ground_forward_2616;
        let lf = f.length();
        let lff = lf as f32;
        let kd = lf * BF_TILT_SCALE;
        let k = if kd > BF_TILT_MAX {
            BF_TILT_CAP
        } else {
            kd as f32
        };
        let w = if lf > BF_0_01 { f / lff } else { g };
        let tilt = (g.dot(w) * f64::from(k) * BF_0_2) as f32;
        let x_rot = inp.axis_x.transform_dir(&inp.mat16);
        let q_axis = n.cross(x_rot).cross(n);
        let roll = (q_axis.dot(w) * f64::from(k)) as f32;
        let pitch0 = -(f64::from(g.z).asin()) as f32;
        let roll0 = -(f64::from(g.cross(n).z).asin()) as f32;
        let yaw = -(f64::from(inp.forward_2604.x).atan2(f64::from(inp.forward_2604.y))) as f32;
        let mut an = matrix_to_angles(&inp.mat16);
        let p = f64::from(inp.ease_base_67445c).powf(f64::from(inp.dt) * 10.0);
        let qq = 1.0 - p;
        an[4] = (f64::from(pitch0) + f64::from(tilt)) * qq + p * an[4];
        an[5] = (f64::from(roll0) + f64::from(roll)) * qq + p * an[5];
        let pos52 = Vec3::new(inp.mat16.m[9], inp.mat16.m[10], inp.mat16.m[11]);
        let c_proj =
            vec3_reject_from(inp.ground_point_8724, n, pos52) + n.scale(inp.ground_height_8736);
        matrix_from_pose(
            f64::from(c_proj.x),
            f64::from(c_proj.y),
            f64::from(c_proj.z),
            f64::from(yaw),
            an[4],
            an[5],
        )
    };

    BodyNextFrameOutput {
        out_frame: res,
        write_vel_64,
        vel_64,
    }
}

// ---------------------------------------------------------------------------
// Body_SubStep (Body_SubStep..)

/// Per-wheel material & wear descriptors needed by `wheel_roll_drag` inside [`body_sub_step`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SubStepWheelMaterial {
    pub has_material: bool,
    pub mat_kind: i32,
    pub has_water_height: bool,
    pub water_surface_z: f32,
    pub hit_z: f32,
    pub wear_level: i32,
    pub wear_max_level: i32,
    pub wear_frac: f32,
}

/// Diagnostic payload emitted by [`body_sub_step`] for rare `World_CheckPoint` /
/// `Body_MovingPointImpulse` error reporting on the C++ side.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BodySubStepDiag {
    /// Bitmask of wheels `0..8` whose pre-drive `side_force_8436[i]` triggered `World_CheckPoint`.
    pub tyre_check_mask: u8,
    /// Pre-drive `side_force_8436` snapshot per flagged wheel (before `wheels_drive_forces` mutates it).
    pub tyre_check_forces: [Vec3; MAX_WHEELS],
    /// Bitmask of `MPI_DIAG_*` flags triggered during bump-stop `body_moving_point_impulse`.
    pub impulse_diag_flags: u32,
    /// Bump-stop impulse diagnostic scalars `(r296..r76)` from the ratio-out-of-range hit.
    pub impulse_diag_vals: [f32; 12],
    /// Bump-stop impulse inputs needed for `Frame_Report` / `World_Fatal` formatting.
    pub impulse_pa: Vec3,
    pub impulse_nb: Vec3,
    pub impulse_ma: Mat3x4,
    pub impulse_mb: Mat3x4,
    pub impulse_pc: Vec3,
    pub impulse_vc: Vec3,
}

/// Read-only inputs for [`body_sub_step`].
#[derive(Debug, Clone, Copy)]
pub struct BodySubStepInput {
    pub wheel_count: i32,
    pub mode_9784: i32,
    pub full_sim_10088: i32,
    pub game_mode_10092: i32,
    pub frozen_10104: i32,
    pub droop_mode_16204: i32,
    pub contact_count_10176: i32,
    pub push_count_10180: i32,
    pub step_count_9520: i32,
    pub frame_dt: f64,
    pub game_time: f64,
    pub puncture_scale_674444: f32,
    pub lateral_scale_674404: f32,
    pub damp_rebound_674454: f32,
    pub damp_bump_674450: f32,
    pub mass_9792: f32,
    pub water_drag_coeff_13492: f32,
    pub rear_track_8056: f32,
    pub wheelbase_8032: f32,
    pub steer_angle_6688: f32,
    pub inner_angle_6692: f32,
    pub sin_outer_6736: f32,
    pub sin_inner_6740: f32,
    pub sin_diff_6744: f32,
    pub brake_pedal_10716: f32,
    pub drive_force_7316: f32,
    /// STO ABS upgrade (`DEV-011`).
    pub abs_fitted: bool,
    pub rot_dt_9508: f32,
    pub lin_dt_9512: f32,
    pub frame_dt_9500: f32,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
    pub mat16_row1: Vec3,
    pub inv_frame_2304: Mat3x4,
    pub steer_mat_8196: Mat3x4,
    pub ground_normal_208: Vec3,
    pub ground_forward_2616: Vec3,
    pub extra_vel_2580: Vec3,
    pub gravity_3392: Vec3,
    pub weight_9684: Vec3,
    pub drag_force_9748: Vec3,
    pub drag_torque_9760: Vec3,
    pub inertia_8008: Vec3,
    pub inv_inertia_8020: Vec3,
    pub water_spin_damp_3288: Vec3,
    pub contact_pts_10184: [Vec3; MAX_BODY_CONTACTS],
    pub contact_forces_a_10244: [Vec3; MAX_BODY_CONTACTS],
    pub contact_forces_b_10304: [Vec3; MAX_BODY_CONTACTS],
    pub push_a_10364: [Vec3; MAX_BODY_PUSHES],
    pub push_b_10424: [Vec3; MAX_BODY_PUSHES],
    pub driving_7092: [i32; MAX_WHEELS],
    pub steered_7124: [i32; MAX_WHEELS],
    pub spring_len_7028: [f32; MAX_WHEELS],
    pub drive_load_7320: [f32; MAX_WHEELS],
    pub rest_load_7484: [f32; MAX_WHEELS],
    pub spring_rest_8060: [f32; MAX_WHEELS],
    pub spring_max_8092: [f32; MAX_WHEELS],
    pub stiffness_8124: [f32; MAX_WHEELS],
    pub surface_grip_9840: [f32; MAX_WHEELS],
    pub rough_load_9872: [f32; MAX_WHEELS],
    pub normal_load_3360: [f32; MAX_WHEELS],
    pub arm_drop_3944: [f32; MAX_WHEELS],
    pub hubs_7356: [Vec3; MAX_WHEELS],
    pub body_contacts_6212: [Vec3; MAX_WHEELS],
    pub prev_pts_9308: [Vec3; MAX_WHEELS],
    pub cur_pts_9404: [Vec3; MAX_WHEELS],
    pub cur_wheel_touching: [u16; MAX_WHEELS],
    pub prev_wheel_touching: [u16; MAX_WHEELS],
    pub cur_wheel_point: [Vec3; MAX_WHEELS],
    pub cur_wheel_normal: [Vec3; MAX_WHEELS],
    pub prev_wheel_point: [Vec3; MAX_WHEELS],
    pub prev_wheel_normal: [Vec3; MAX_WHEELS],
    pub wheel_mat: [SubStepWheelMaterial; MAX_WHEELS],
}

/// Mutable in-out state updated by [`body_sub_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySubStepState {
    pub step_idx_9524: i32,
    pub elapsed_9504: f32,
    pub braking_6844: i32,
    pub hit_steer_15368: i32,
    pub last_hit_step_15372: i32,
    pub puncture_flag_15492: i32,
    pub speed_3520: f32,
    pub proj_speed_3524: f32,
    pub fwd_speed_3528: f32,
    pub speed_front_3532: f32,
    pub speed_rear_3536: f32,
    pub accel_mag_3452: f32,
    pub all_airborne_6580: u8,
    pub any_airborne_6586: u8,
    pub grip_flags: GripFlagsState,
    pub vel_64: Vec3,
    pub saved_vel_2568: Vec3,
    pub lean_vel_220: Vec3,
    pub lean_spin_232: Vec3,
    pub proj_vel_2544: Vec3,
    pub vel_dir_2556: Vec3,
    pub fwd_vel_2592: Vec3,
    pub eff_grav_3416: Vec3,
    pub total_force_3180: Vec3,
    pub tyre_force_3192: Vec3,
    pub zero_3108: Vec3,
    pub water_damp_3216: Vec3,
    pub contact_force_3228: Vec3,
    pub total_torque_3264: Vec3,
    pub tyre_torque_3276: Vec3,
    pub contact_torque_3300: Vec3,
    pub mat8868: Mat3x4,
    pub mat8916: Mat3x4,
    pub mat8964: Mat3x4,
    pub mat9700: Mat3x4,
    pub vel_9012: Vec3,
    pub spin_world_9024: Vec3,
    pub spin_body_9036: Vec3,
    pub omega_body_9048: Vec3,
    pub delta_omega_9060: Vec3,
    pub net_force_9072: Vec3,
    pub net_force_copy_9084: Vec3,
    pub force_9096: Vec3,
    pub force_9108: Vec3,
    pub force_9120: Vec3,
    pub force_9132: Vec3,
    pub net_torque_9144: Vec3,
    pub contact_torque_9156: Vec3,
    pub torque_9168: Vec3,
    pub torque_9180: Vec3,
    pub torque_9192: Vec3,
    pub torque_9204: Vec3,
    pub torque_9216: Vec3,
    pub torque_9228: Vec3,
    pub normal_body_9624: Vec3,
    pub airborne_6564: [u16; MAX_WHEELS],
    pub wheel_slip_6596: [i8; MAX_WHEELS],
    pub locked_6612: [i32; MAX_WHEELS],
    pub punctured_9920: [i32; MAX_WHEELS],
    pub puncture_time_9952: [f32; MAX_WHEELS],
    pub hit_impulse_15336: [i32; MAX_WHEELS],
    pub spring_force_8740: [f32; MAX_WHEELS],
    pub travel_9244: [f32; MAX_WHEELS],
    pub prev_travel_9276: [f32; MAX_WHEELS],
    pub grip_limit_3328: [f32; MAX_WHEELS],
    pub wheel_spin_3772: [f32; MAX_WHEELS],
    pub drag_scalar_3816: [f32; MAX_WHEELS],
    pub speed_6500: [f32; MAX_WHEELS],
    pub slope_speed_6532: [f32; MAX_WHEELS],
    pub slip_angle_6704: [f32; MAX_WHEELS],
    pub slip_sin_6748: [f32; MAX_WHEELS],
    pub slip_cos_6780: [f32; MAX_WHEELS],
    pub roll_dir_2628: [Vec3; MAX_WHEELS],
    pub wheel_fwd_2724: [Vec3; MAX_WHEELS],
    pub slip_side_2820: [Vec3; MAX_WHEELS],
    pub wheel_side_2916: [Vec3; MAX_WHEELS],
    pub drag_vec_3848: [Vec3; MAX_WHEELS],
    pub contact_vel_6308: [Vec3; MAX_WHEELS],
    pub contact_dir_6404: [Vec3; MAX_WHEELS],
    pub drive_force_8340: [Vec3; MAX_WHEELS],
    pub side_force_8436: [Vec3; MAX_WHEELS],
    pub fwd_force_8532: [Vec3; MAX_WHEELS],
    pub brake_force_8628: [Vec3; MAX_WHEELS],
    pub wheel_pts_9528: [Vec3; MAX_WHEELS],
}

/// Executes one vehicle suspension & contact sub-step (`Body_SubStep`..).
///
/// Returns `(has_more_steps, diagnostics)` with zero host callbacks.
#[allow(clippy::too_many_lines)]
pub fn body_sub_step(inp: &BodySubStepInput, st: &mut BodySubStepState) -> (bool, BodySubStepDiag) {
    const SV_0_1: f64 = f64::from_bits(0x3fb9_9999_9999_999a);
    const SV_0_95: f64 = f64::from_bits(0x3fee_6666_6666_6666);
    const SV_0_3: f64 = f64::from_bits(0x3fd3_3333_3333_3333);
    const SV_1E_6: f64 = f64::from_bits(0x3eb0_c6f7_a0b5_ed8d);

    let nw = clamp_wheels(inp.wheel_count);
    let mut diag = BodySubStepDiag::default();
    let gn = inp.ground_normal_208;

    if st.step_idx_9524 > 1 {
        // Tangent velocity in f32 (matching vehicle_physics.cpp:4741-4746).
        let v90 = st.vel_9012;
        let fr_60 = Vec3::new(
            ((v90.x * gn.y - v90.y * gn.x) * gn.y) - ((gn.x * v90.z - v90.x * gn.z) * gn.z),
            ((v90.y * gn.z - v90.z * gn.y) * gn.z) - ((v90.x * gn.y - v90.y * gn.x) * gn.x),
            ((gn.x * v90.z - v90.x * gn.z) * gn.x) - ((v90.y * gn.z - v90.z * gn.y) * gn.y),
        );

        let m = &st.mat8868.m;
        let ay = inp.axis_y;
        let ux = f64::from((ay.z * m[6] + ay.y * m[3]) + ay.x * m[0]);
        let uy = f64::from((ay.z * m[7] + ay.y * m[4]) + ay.x * m[1]);
        let uz = f64::from((ay.z * m[8] + ay.y * m[5]) + ay.x * m[2]);
        let c0 = (uy * f64::from(gn.z) - uz * f64::from(gn.y)) as f32;
        let c1 = (uz * f64::from(gn.x) - ux * f64::from(gn.z)) as f32;
        let cz = ux * f64::from(gn.y) - uy * f64::from(gn.x);
        let mut fr_20 = Vec3::new(
            (cz * f64::from(gn.y) - f64::from(c1 * gn.z)) as f32,
            (f64::from(c0 * gn.z) - cz * f64::from(gn.x)) as f32,
            c1 * gn.x - c0 * gn.y,
        );
        fr_20.normalize_in_place();

        let mut hub_y = [0.0_f32; MAX_WHEELS];
        for i in 0..MAX_WHEELS {
            hub_y[i] = inp.hubs_7356[i].y;
        }
        let turn_dot = (fr_20.z * fr_60.z + fr_20.y * fr_60.y) + fr_20.x * fr_60.x;
        let wsf_out = wheels_step_frames(&WheelsStepFramesInput {
            wheel_count: inp.wheel_count,
            mode_9784: inp.mode_9784,
            ground_normal_208: gn,
            steer_rot_a1: inp.steer_mat_8196,
            body_rot_a2: st.mat8868,
            inv_rot_a3: st.mat8964,
            base_vel_a4: fr_60,
            world_mom_v: st.spin_world_9024,
            turn: turn_dot,
            fwd_dir_d: fr_20,
            inv_inertia_8020: inp.inv_inertia_8020,
            steer_angle_6688: inp.steer_angle_6688,
            wheel_normals: inp.cur_wheel_normal,
            body_contacts_6212: inp.body_contacts_6212,
            steered_7124: inp.steered_7124,
            hub_y_7360: hub_y,
            normal_load_3360: inp.normal_load_3360,
            surface_grip_9840: inp.surface_grip_9840,
        });
        for i in 0..nw {
            st.contact_vel_6308[i] = wsf_out.contact_vel_6308[i];
            st.speed_6500[i] = wsf_out.speed_6500[i];
            st.slope_speed_6532[i] = wsf_out.slope_speed_6532[i];
            st.contact_dir_6404[i] = wsf_out.contact_dir_6404[i];
            st.roll_dir_2628[i] = wsf_out.roll_dir_2628[i];
            st.wheel_fwd_2724[i] = wsf_out.wheel_fwd_2724[i];
            st.wheel_side_2916[i] = wsf_out.wheel_side_2916[i];
            st.slip_side_2820[i] = wsf_out.slip_side_2820[i];
            st.slip_sin_6748[i] = wsf_out.slip_sin_6748[i];
            st.slip_cos_6780[i] = wsf_out.slip_cos_6780[i];
            st.slip_angle_6704[i] = wsf_out.slip_angle_6704[i];
            st.grip_limit_3328[i] = wsf_out.grip_limit_3328[i];
        }

        let bsl_out = body_slope_lean(&BodySlopeLeanInput {
            inner_angle_6692: inp.inner_angle_6692,
            steer_angle_6688: inp.steer_angle_6688,
            wheel0_vel_6308: st.contact_vel_6308[0],
            wheel0_dir_2724: st.wheel_fwd_2724[0],
            wheel2_vel_6332: st.contact_vel_6308[2],
            wheel2_dir_2748: st.wheel_fwd_2724[2],
            ground_forward_2616: inp.ground_forward_2616,
            wheelbase_8032: inp.wheelbase_8032,
            ground_normal_208: gn,
            inv_frame_2304: inp.inv_frame_2304,
        });
        st.speed_front_3532 = bsl_out.speed_front_3532;
        st.speed_rear_3536 = bsl_out.speed_rear_3536;
        st.lean_vel_220 = bsl_out.lean_vel_220;
        st.lean_spin_232 = bsl_out.lean_spin_232;

        let mut grip_loads = st.spring_force_8740;
        if inp.game_mode_10092 != 0 || inp.droop_mode_16204 == 1 {
            for item in grip_loads.iter_mut().take(nw) {
                *item = f64::from(*item).abs() as f32;
            }
        }
        let mut air_i16 = [0i16; MAX_WHEELS];
        for i in 0..MAX_WHEELS {
            air_i16[i] = st.airborne_6564[i] as i16;
        }
        let tf_out = tyre_forces(
            &TyreForcesInput {
                wheel_count: inp.wheel_count,
                full_sim_10088: inp.full_sim_10088,
                lateral_scale_674404: inp.lateral_scale_674404,
                loads: grip_loads,
                speed_front_3532: st.speed_front_3532,
                speed_rear_3536: st.speed_rear_3536,
                sin_outer_6736: inp.sin_outer_6736,
                sin_inner_6740: inp.sin_inner_6740,
                sin_diff_6744: inp.sin_diff_6744,
                mass_9792: inp.mass_9792,
                rear_track_8056: inp.rear_track_8056,
                wheelbase_8032: inp.wheelbase_8032,
                inv_frame_2304: inp.inv_frame_2304,
                airborne_6564: air_i16,
                locked_6612: st.locked_6612,
                steered_7124: inp.steered_7124,
                surface_grip_9840: inp.surface_grip_9840,
                slip_angle_6704: st.slip_angle_6704,
                slip_sin_6748: st.slip_sin_6748,
                speed_6500: st.speed_6500,
                slip_side_2820: st.slip_side_2820,
                wheel_side_2916: st.wheel_side_2916,
                body_contacts_6212: inp.body_contacts_6212,
            },
            st.grip_flags,
        );
        let check_lim = inp.mass_9792 * 1000.0;
        for i in 0..nw {
            st.grip_limit_3328[i] = tf_out.grip_limit_3328[i];
            st.side_force_8436[i] = tf_out.side_force_8436[i];
            st.fwd_force_8532[i] = tf_out.fwd_force_8532[i];
            st.wheel_slip_6596[i] = tf_out.wheel_slip_6596[i];
            if check_point_xy_out_of_box(st.side_force_8436[i], check_lim) {
                diag.tyre_check_mask |= 1u8 << i;
                diag.tyre_check_forces[i] = st.side_force_8436[i];
            }
        }
        st.tyre_force_3192 = tf_out.force_sum_3192;
        st.zero_3108 = tf_out.zero_3108;
        st.tyre_torque_3276 = tf_out.torque_sum_3276;
        st.grip_flags = tf_out.grip_flags;

        let mut df_st = WheelsDriveForcesState {
            braking_6844: st.braking_6844,
            locked_6612: st.locked_6612,
            wheel_slip_6596: st.wheel_slip_6596,
            wheel_spin_3772: st.wheel_spin_3772,
            brake_force_8628: st.brake_force_8628,
            drive_force_8340: st.drive_force_8340,
            side_force_8436: st.side_force_8436,
            fwd_force_8532: st.fwd_force_8532,
            grip_flags: st.grip_flags,
        };
        let _ = wheels_drive_forces(
            &WheelsDriveForcesInput {
                wheel_count: inp.wheel_count,
                brake_pedal_10716: inp.brake_pedal_10716,
                drive_force_7316: inp.drive_force_7316,
                fwd_speed_3528: st.fwd_speed_3528,
                mat16_row1: inp.mat16_row1,
                ground_forward_2616: inp.ground_forward_2616,
                airborne_6564: air_i16,
                driving_7092: inp.driving_7092,
                surface_grip_9840: inp.surface_grip_9840,
                normal_load_3360: inp.normal_load_3360,
                slip_cos_6780: st.slip_cos_6780,
                drive_load_7320: inp.drive_load_7320,
                speed_6500: st.speed_6500,
                contact_dir_6404: st.contact_dir_6404,
                wheel_fwd_2724: st.wheel_fwd_2724,
                roll_dir_2628: st.roll_dir_2628,
                abs_fitted: inp.abs_fitted,
            },
            &mut df_st,
        );
        st.braking_6844 = df_st.braking_6844;
        for i in 0..nw {
            st.locked_6612[i] = df_st.locked_6612[i];
            st.wheel_slip_6596[i] = df_st.wheel_slip_6596[i];
            st.wheel_spin_3772[i] = df_st.wheel_spin_3772[i];
            st.brake_force_8628[i] = df_st.brake_force_8628[i];
            st.drive_force_8340[i] = df_st.drive_force_8340[i];
            st.side_force_8436[i] = df_st.side_force_8436[i];
            st.fwd_force_8532[i] = df_st.fwd_force_8532[i];
        }
        st.grip_flags = df_st.grip_flags;

        for i in 0..nw {
            st.drag_vec_3848[i] = Vec3::ZERO;
            st.drag_scalar_3816[i] = 0.0;
            if inp.cur_wheel_touching[i] != 0 && st.airborne_6564[i] == 0 {
                let wm = inp.wheel_mat[i];
                let rd = wheel_roll_drag(&WheelRollDragInput {
                    has_material: wm.has_material,
                    surface_kind: 0,
                    mat_kind: wm.mat_kind,
                    has_water_height: wm.has_water_height,
                    water_surface_z: wm.water_surface_z,
                    hit_z: wm.hit_z,
                    airborne: false,
                    speed_limit: st.speed_6500[i],
                    spin_t: st.slope_speed_6532[i],
                    load: inp.rough_load_9872[i],
                    grip: inp.normal_load_3360[i],
                    surface_grip: inp.surface_grip_9840[i],
                    mass: inp.mass_9792,
                    water_drag_coeff: inp.water_drag_coeff_13492,
                    frame_dt: inp.frame_dt,
                    game_time: inp.game_time,
                    puncture_scale: inp.puncture_scale_674444,
                    wheel_punctured: st.punctured_9920[i] != 0,
                    wear_level: wm.wear_level,
                    wear_max_level: wm.wear_max_level,
                    wear_frac: wm.wear_frac,
                    spring_len: inp.spring_len_7028[i],
                    wheel_dir: st.contact_dir_6404[i],
                });
                st.drag_scalar_3816[i] = rd.drag_scalar;
                st.drag_vec_3848[i] = rd.drag_vec;
                if rd.punctured {
                    st.puncture_flag_15492 = 1;
                    st.punctured_9920[i] = 1;
                    st.puncture_time_9952[i] = rd.puncture_time;
                }
            }
        }

        let (wf, wt) = wheels_force_torque(&WheelsForceTorqueInput {
            wheel_count: inp.wheel_count,
            full_sim_10088: inp.full_sim_10088,
            lateral_scale_674404: inp.lateral_scale_674404,
            axis_z: inp.axis_z,
            inv_frame_2304: inp.inv_frame_2304,
            airborne_6564: air_i16,
            drag_force_3848: st.drag_vec_3848,
            side_force_8436: st.side_force_8436,
            brake_force_8628: st.brake_force_8628,
            body_contacts_6212: inp.body_contacts_6212,
            arm_drop_3944: inp.arm_drop_3944,
        });

        let blc_out = body_limit_change(
            &BodyLimitChangeInput {
                all_airborne_6580: st.all_airborne_6580,
                mass_9792: inp.mass_9792,
                prev_contact_force_3228: st.contact_force_3228,
                lean_vel_220: st.lean_vel_220,
                ground_normal_208: gn,
                vel_64: st.vel_64,
                inv_frame_2304: inp.inv_frame_2304,
                lean_spin_232: st.lean_spin_232,
                inertia_8008: inp.inertia_8008,
                sin_outer_6736: inp.sin_outer_6736,
                proj_speed_3524: st.proj_speed_3524,
                axis_y: inp.axis_y,
                axis_z: inp.axis_z,
                q: st.spin_world_9024,
                k: inp.rot_dt_9508,
            },
            wf,
            wt,
            fr_60,
        );
        let fr_128 = blc_out.dv;
        let fr_48 = blc_out.dw;
        if blc_out.reset_motion {
            let rm = body_reset_motion(inp.ground_forward_2616, inp.gravity_3392);
            st.vel_64 = rm.vel_64;
            st.saved_vel_2568 = rm.saved_vel_2568;
            st.lean_vel_220 = rm.lean_vel_220;
            st.proj_vel_2544 = rm.proj_vel_2544;
            st.speed_3520 = rm.speed_3520;
            st.proj_speed_3524 = rm.proj_speed_3524;
            st.water_damp_3216 = rm.water_damp_3216;
            st.total_force_3180 = rm.total_force_3180;
            st.contact_force_3228 = rm.contact_force_3228;
            st.vel_dir_2556 = rm.vel_dir_2556;
            st.fwd_speed_3528 = rm.fwd_speed_3528;
            st.fwd_vel_2592 = rm.fwd_vel_2592;
            st.accel_mag_3452 = rm.accel_mag_3452;
            st.eff_grav_3416 = rm.eff_grav_3416;
        }

        st.contact_force_3228 = Vec3::ZERO;
        st.contact_torque_3300 = Vec3::ZERO;
        let inv23 = &inp.inv_frame_2304.m;
        for i in 0..nw {
            let rn = inp.cur_wheel_normal[i];
            let av = st.drive_force_8340[i];
            let bv = inp.body_contacts_6212[i];
            // Exact f32 order from vehicle_physics.cpp:4803-4819
            let qf = Vec3::new(
                ((rn.z * av.x - av.z * rn.x) * rn.z) - ((rn.x * av.y - av.x * rn.y) * rn.y),
                ((rn.x * av.y - av.x * rn.y) * rn.x) - ((av.z * rn.y - rn.z * av.y) * rn.z),
                ((av.z * rn.y - rn.z * av.y) * rn.y) - ((rn.z * av.x - av.z * rn.x) * rn.x),
            );
            st.contact_force_3228 += qf;
            let rz = (qf.z * inv23[8] + qf.x * inv23[2]) + qf.y * inv23[5];
            let ry = (qf.x * inv23[1] + qf.z * inv23[7]) + inv23[4] * qf.y;
            let rx = (qf.z * inv23[6] + inv23[0] * qf.x) + inv23[3] * qf.y;
            let tq = Vec3::new(
                rz * bv.y - ry * bv.z,
                rx * bv.z - rz * bv.x,
                ry * bv.x - rx * bv.y,
            );
            st.contact_torque_3300 += tq;
        }

        st.total_force_3180 = Vec3::new(
            ((fr_128.x + st.contact_force_3228.x) + st.water_damp_3216.x) + st.tyre_force_3192.x,
            ((fr_128.y + st.contact_force_3228.y) + st.water_damp_3216.y) + st.tyre_force_3192.y,
            ((fr_128.z + st.contact_force_3228.z) + st.water_damp_3216.z) + st.tyre_force_3192.z,
        );
        st.total_torque_3264 = Vec3::new(
            ((fr_48.x + st.contact_torque_3300.x) + inp.water_spin_damp_3288.x)
                + st.tyre_torque_3276.x,
            ((fr_48.y + st.contact_torque_3300.y) + inp.water_spin_damp_3288.y)
                + st.tyre_torque_3276.y,
            ((fr_48.z + st.contact_torque_3300.z) + inp.water_spin_damp_3288.z)
                + st.tyre_torque_3276.z,
        );
        st.force_9108 = st.total_force_3180;
        st.torque_9168 = st.total_torque_3264;
    }

    // : step frame pose
    st.elapsed_9504 = (f64::from(inp.lin_dt_9512) + f64::from(st.elapsed_9504)) as f32;
    {
        let vx = f64::from(st.delta_omega_9060.x * 0.5);
        let vy = st.delta_omega_9060.y * 0.5;
        let vz = st.delta_omega_9060.z * 0.5;
        let spin_dir = Vec3::new(
            (f64::from(st.omega_body_9048.x) - vx) as f32,
            st.omega_body_9048.y - vy,
            st.omega_body_9048.z - vz,
        );
        let dt = f64::from(inp.lin_dt_9512);
        let step_rot = Vec3::new(
            (f64::from(spin_dir.x) * dt) as f32,
            (dt * f64::from(spin_dir.y)) as f32,
            (dt * f64::from(spin_dir.z)) as f32,
        );
        let ang = step_rot.length() as f32;
        st.mat9700 = Mat3x4::look_at(Vec3::ZERO, spin_dir, ang);
        let px = f64::from(st.vel_9012.x + inp.extra_vel_2580.x);
        let py = st.vel_9012.y + inp.extra_vel_2580.y;
        let pz = st.vel_9012.z + inp.extra_vel_2580.z;
        let dt_f = inp.lin_dt_9512;
        let t_vec = Vec3::new((px * f64::from(dt_f)) as f32, dt_f * py, dt_f * pz);
        let t_mat = Mat3x4::translation(t_vec);
        st.mat8916 = st.mat8868;
        st.mat8868 = st.mat9700.mul_mat(&st.mat8916).mul_mat(&t_mat);
        st.mat8964 = st.mat8868.inverse();
    }

    let up_world;
    {
        let m_inv = &st.mat8964.m;
        st.normal_body_9624 = Vec3::new(
            (m_inv[3] * gn.y + m_inv[6] * gn.z) + gn.x * m_inv[0],
            (m_inv[1] * gn.x + m_inv[4] * gn.y) + m_inv[7] * gn.z,
            (m_inv[2] * gn.x + m_inv[5] * gn.y) + m_inv[8] * gn.z,
        );
        let sw = st.spin_world_9024;
        st.spin_body_9036 = Vec3::new(
            (m_inv[6] * sw.z + m_inv[3] * sw.y) + sw.x * m_inv[0],
            (m_inv[7] * sw.z + m_inv[4] * sw.y) + m_inv[1] * sw.x,
            (m_inv[8] * sw.z + m_inv[5] * sw.y) + m_inv[2] * sw.x,
        );
        st.omega_body_9048 = st.spin_body_9036.div_components(inp.inertia_8008);
        let m_fwd = &st.mat8868.m;
        let az = inp.axis_z;
        up_world = Vec3::new(
            (az.z * m_fwd[6] + az.y * m_fwd[3]) + az.x * m_fwd[0],
            (az.z * m_fwd[7] + az.y * m_fwd[4]) + az.x * m_fwd[1],
            (az.z * m_fwd[8] + az.y * m_fwd[5]) + az.x * m_fwd[2],
        );
    }

    // : per-wheel contact, spring/damper, bump-stop impulse
    let mut wheel_nrm = [Vec3::ZERO; MAX_WHEELS]; // fr[324 + 12*i]
    let mut wheel_nrm_body = [Vec3::ZERO; MAX_WHEELS]; // fr[800 + 12*i]
    let mut wheel_tan = [Vec3::ZERO; MAX_WHEELS]; // fr[992 + 12*i]
    let mut wheel_tan_body = [Vec3::ZERO; MAX_WHEELS]; // fr[1232 + 12*i]
    let mut damp_f = [0.0_f32; MAX_WHEELS]; // V(292 + 4*i)
    let mut spring_proj = [0.0_f32; MAX_WHEELS]; // V(452 + 4*i)
    let mut damp_proj = [0.0_f32; MAX_WHEELS]; // V(484 + 4*i)
    let mut side_proj = [0.0_f32; MAX_WHEELS]; // V(516 + 4*i) (always 0.0f)

    for i in 0..nw {
        st.prev_travel_9276[i] = st.travel_9244[i];
        st.spring_force_8740[i] = 0.0;
        damp_f[i] = 0.0;
        spring_proj[i] = 0.0;
        damp_proj[i] = 0.0;

        let f_len = -f64::from(inp.spring_len_7028[i]);
        let p = inp.hubs_7356[i];
        let az = inp.axis_z;
        let v100 = (f_len * f64::from(az.x)) as f32;
        let v104 = (f_len * f64::from(az.y)) as f32;
        let z_loc = f_len * f64::from(az.z) + f64::from(p.z);
        let v60 = v100 + p.x;
        let v64 = v104 + p.y;
        let m = &st.mat8868.m;
        let hub_world = Vec3::new(
            (((z_loc * f64::from(m[6]) + f64::from(v64 * m[3])) + f64::from(v60 * m[0]))
                + f64::from(m[9])) as f32,
            (((f64::from(v60 * m[1]) + z_loc * f64::from(m[7])) + f64::from(v64 * m[4]))
                + f64::from(m[10])) as f32,
            (((f64::from(v60 * m[2]) + z_loc * f64::from(m[8])) + f64::from(v64 * m[5]))
                + f64::from(m[11])) as f32,
        );

        let mut hit = false;
        if inp.cur_wheel_touching[i] != 0 && inp.prev_wheel_touching[i] != 0 {
            let wsc = wheel_segment_contact(&WheelSegmentContactInput {
                hub: p,
                axis_z: az,
                p0: inp.prev_pts_9308[i],
                p1: inp.cur_pts_9404[i],
                prev_point: inp.prev_wheel_point[i],
                prev_normal: inp.prev_wheel_normal[i],
                cur_point: inp.cur_wheel_point[i],
                cur_normal: inp.cur_wheel_normal[i],
                frame: st.mat8868,
            });
            // Retail quirk: Wheel_SegmentContact writes both c and n even when hit == false,
            // and the else branch overwrites c without zeroing n!
            st.wheel_pts_9528[i] = wsc.at;
            wheel_nrm[i] = wsc.normal;
            hit = wsc.hit != 0;
        }

        let mut travel: f32;
        if hit {
            let c = st.wheel_pts_9528[i];
            let diff = Vec3::new(hub_world.x - c.x, hub_world.y - c.y, hub_world.z - c.z);
            travel = diff.length() as f32;
            if f64::from((diff.z * up_world.z + diff.y * up_world.y) + up_world.x * diff.x) < 0.0 {
                travel = -travel;
            }
        } else {
            // : no contact, wheel hangs at full travel * 10
            let t = f64::from(inp.spring_max_8092[i] * 10.0);
            travel = t as f32;
            let a = t * f64::from(az.x);
            let b = f64::from(travel) * f64::from(az.y);
            let cz = f64::from(travel) * f64::from(az.z);
            let v76 = ((cz * f64::from(m[6]) + b * f64::from(m[3]))
                + a * f64::from(m[0])
                + f64::from(m[9])) as f32;
            let v80 = ((cz * f64::from(m[7]) + b * f64::from(m[4]))
                + a * f64::from(m[1])
                + f64::from(m[10])) as f32;
            let w_z = (cz * f64::from(m[8]) + b * f64::from(m[5]))
                + a * f64::from(m[2])
                + f64::from(m[11]);
            st.wheel_pts_9528[i] = Vec3::new(
                hub_world.x - v76,
                hub_world.y - v80,
                (f64::from(hub_world.z) - w_z) as f32,
            );
        }

        //
        let n_i = wheel_nrm[i];
        let m_inv = &st.mat8964.m;
        wheel_nrm_body[i] = Vec3::new(
            (m_inv[3] * n_i.y + m_inv[6] * n_i.z) + m_inv[0] * n_i.x,
            (m_inv[4] * n_i.y + m_inv[1] * n_i.x) + m_inv[7] * n_i.z,
            (m_inv[5] * n_i.y + m_inv[2] * n_i.x) + m_inv[8] * n_i.z,
        );
        let cos_n = (n_i.z * up_world.z + n_i.y * up_world.y) + n_i.x * up_world.x;
        let ac = safe_acos(f64::from(cos_n));
        let sin_n = ac.sin() as f32;

        let lim8092 = inp.spring_max_8092[i];
        let hang = if travel > lim8092
            || inp.cur_wheel_touching[i] == 0
            || inp.prev_wheel_touching[i] == 0
        {
            true
        } else {
            let spring = if travel < 0.0 && inp.game_mode_10092 == 0 {
                true
            } else if inp.game_mode_10092 == 0 {
                false
            } else {
                lt_or_unordered(travel, -lim8092)
            };
            if spring {
                // : wheel pressed past bump stop, impulse push-out
                if i == 0 {
                    st.hit_steer_15368 =
                        (f64::from(travel) * 100.0 + f64::from(st.hit_steer_15368)) as i32;
                } else if i == 1 {
                    st.hit_steer_15368 =
                        (f64::from(st.hit_steer_15368) - f64::from(travel) * 100.0) as i32;
                }
                let g = -f64::from(travel);
                st.travel_9244[i] = 0.0;
                let x = f64::from(inp.spring_rest_8060[i]);
                let k = (x.abs() / f64::from(inp.spring_rest_8060[i]) + 1.0)
                    * f64::from(inp.stiffness_8124[i])
                    * x;
                st.spring_force_8740[i] = k as f32;
                let d_shift = Vec3::new(
                    (g * f64::from(az.x)) as f32,
                    (g * f64::from(az.y)) as f32,
                    (g * f64::from(az.z)) as f32,
                );
                let t_mat = Mat3x4::translation(d_shift);
                st.mat8868 = t_mat.mul_mat(&st.mat8868);
                st.mat8964 = st.mat8868.inverse();
                st.last_hit_step_15372 = st.step_idx_9524;
                let old_vel_9012 = st.vel_9012;
                let mpi_in = MovingPointImpulseInput {
                    pa: st.wheel_pts_9528[i],
                    nb: n_i,
                    ma: st.mat8868,
                    mb: st.mat8964,
                    k24: inp.mass_9792,
                    k28: 0.5,
                    k32: 0.0,
                    pc: st.vel_9012,
                    vc: st.omega_body_9048,
                    ic: inp.inertia_8008,
                };
                let mpi_out = body_moving_point_impulse(&mpi_in);
                if mpi_out.diag_flags != 0 {
                    let has_ratio = (mpi_out.diag_flags & MPI_DIAG_RATIO_OUT_OF_RANGE) != 0;
                    if diag.impulse_diag_flags == 0 || has_ratio {
                        diag.impulse_pa = mpi_in.pa;
                        diag.impulse_nb = mpi_in.nb;
                        diag.impulse_ma = mpi_in.ma;
                        diag.impulse_mb = mpi_in.mb;
                        diag.impulse_pc = mpi_in.pc;
                        diag.impulse_vc = mpi_in.vc;
                    }
                    if has_ratio {
                        diag.impulse_diag_vals = mpi_out.diag_vals;
                    }
                    diag.impulse_diag_flags |= mpi_out.diag_flags;
                }
                st.vel_9012 = mpi_out.out_p;
                st.omega_body_9048 = mpi_out.out_v;
                //
                st.spin_body_9036 = st.omega_body_9048.mul_components(inp.inertia_8008);
                let m_cur = &st.mat8868.m;
                let q = st.spin_body_9036;
                st.spin_world_9024 = Vec3::new(
                    (m_cur[3] * q.y + m_cur[6] * q.z) + m_cur[0] * q.x,
                    (m_cur[4] * q.y + m_cur[1] * q.x) + m_cur[7] * q.z,
                    (m_cur[5] * q.y + m_cur[2] * q.x) + m_cur[8] * q.z,
                );
                let da = f64::from(st.vel_9012.x - old_vel_9012.x);
                let db = f64::from(st.vel_9012.y - old_vel_9012.y);
                let dc = f64::from(st.vel_9012.z - old_vel_9012.z);
                let dd = (dc * f64::from(n_i.z) + db * f64::from(n_i.y)) + da * f64::from(n_i.x);
                st.hit_impulse_15336[i] =
                    (dd * f64::from(inp.mass_9792) + f64::from(st.hit_impulse_15336[i])) as i32;
                st.airborne_6564[i] = 0;
            } else {
                // : spring and damper at this travel
                st.airborne_6564[i] = 0;
                st.travel_9244[i] = travel;
                let a = f64::from(inp.spring_rest_8060[i] - travel);
                let b = f64::from(travel - lim8092) / (f64::from(lim8092) * SV_0_1);
                let h = 1.0 - (-(b * b)).exp();
                let q = (a.abs() / f64::from(inp.spring_rest_8060[i]) + 1.0)
                    * f64::from(inp.stiffness_8124[i]);
                let v = h * (a * q);
                let v_f32 = v as f32;
                st.spring_force_8740[i] = v_f32;
                let dd = f64::from(st.travel_9244[i]) - f64::from(st.prev_travel_9276[i]);
                let vel_tr = (dd / f64::from(inp.lin_dt_9512)) as f32;
                let norm_v = vel_tr / inp.damp_rebound_674454;
                if gt_or_unordered(dd, 0.0) {
                    let pp = if gt_or_unordered(f64::from(norm_v), 0.5) {
                        -f64::from(norm_v * inp.rest_load_7484[i] * norm_v)
                    } else {
                        f64::from(inp.rest_load_7484[i] * norm_v) * -0.5
                    };
                    let mut df = pp as f32;
                    if lt_or_unordered(f64::from(df), -v) {
                        df = (-v) as f32;
                    }
                    damp_f[i] = df;
                } else {
                    let pp = -f64::from(vel_tr / inp.damp_bump_674450 * inp.rest_load_7484[i]);
                    let v152 = pp as f32;
                    let lim = f64::from(v_f32) * SV_0_95;
                    damp_f[i] = if gt_or_unordered(f64::from(v152), lim) {
                        lim as f32
                    } else {
                        v152
                    };
                }
            }
            false
        };

        if hang {
            // : wheel off the ground or beyond travel
            st.airborne_6564[i] = 1;
            let two = f64::from(lim8092 + lim8092);
            if (inp.game_mode_10092 != 0 || inp.droop_mode_16204 == 1)
                && f64::from(travel) < two
                && inp.cur_wheel_touching[i] != 0
                && inp.prev_wheel_touching[i] != 0
            {
                st.travel_9244[i] = travel;
                let b = f64::from(travel - lim8092) / (f64::from(lim8092) * SV_0_1);
                let h = 1.0 - (-(b * b)).exp();
                let t = if inp.game_mode_10092 != 0 {
                    let w = -f64::from(travel);
                    w.abs() * (w + w) / f64::from(lim8092) * f64::from(inp.stiffness_8124[i])
                } else {
                    (f64::from(lim8092 - travel) - f64::from(lim8092) * SV_0_3)
                        * f64::from(inp.stiffness_8124[i])
                        * 2.0
                };
                let t_f32 = t as f32;
                let v2 = h * f64::from(t_f32);
                let v2_f32 = v2 as f32;
                st.spring_force_8740[i] = v2_f32;
                let u = f64::from(
                    (p.y * st.omega_body_9048.x - st.omega_body_9048.y * p.x) + st.vel_9012.z,
                );
                let v176 = u as f32;
                let norm_v = (u / f64::from(inp.damp_rebound_674454)) as f32;
                if gt_or_unordered(u, 0.0) {
                    let pp = if gt_or_unordered(f64::from(norm_v), 0.5) {
                        -f64::from(norm_v * inp.rest_load_7484[i] * norm_v)
                    } else {
                        f64::from(inp.rest_load_7484[i] * norm_v) * -0.5
                    };
                    let mut df = pp as f32;
                    let nv = -v2.abs();
                    if f64::from(df) < nv {
                        df = nv as f32;
                    }
                    damp_f[i] = df;
                } else {
                    let pp = -f64::from(v176 / inp.damp_bump_674450 * inp.rest_load_7484[i]);
                    let v192 = pp as f32;
                    let lim = f64::from(v2_f32).abs() * SV_0_95;
                    damp_f[i] = if gt_or_unordered(f64::from(v192), lim) {
                        lim as f32
                    } else {
                        v192
                    };
                }
                st.airborne_6564[i] = 0;
            }
            // : unconditionally reset travel_9244[i] to spring_max_8092[i]
            st.travel_9244[i] = inp.spring_max_8092[i];
        }

        // : normal and sideways forces
        let x_sum = f64::from(st.spring_force_8740[i]) + f64::from(damp_f[i]);
        let mut v596 = x_sum as f32;
        if inp.game_mode_10092 == 0 && inp.droop_mode_16204 == 0 && x_sum < 0.0 {
            v596 = 0.0;
        }
        let g_proj = f64::from(st.spring_force_8740[i]) * f64::from(cos_n);
        side_proj[i] = 0.0;
        spring_proj[i] = g_proj as f32;
        let h_proj = f64::from(cos_n) * f64::from(damp_f[i]);
        damp_proj[i] = h_proj as f32;
        if gt_or_unordered(f64::from(sin_n).abs(), SV_1E_6)
            && (h_proj + g_proj) * f64::from(inp.surface_grip_9840[i])
                < f64::from(sin_n) * f64::from(v596)
        {
            st.wheel_slip_6596[i] = 1;
        }

        //
        let a_c = f64::from(up_world.z * n_i.y - up_world.y * n_i.z);
        let b_c = f64::from(up_world.x * n_i.z - up_world.z * n_i.x);
        let c_c = f64::from(up_world.y * n_i.x - up_world.x * n_i.y);
        let tt = Vec3::new(
            (b_c * f64::from(n_i.z) - c_c * f64::from(n_i.y)) as f32,
            (c_c * f64::from(n_i.x) - a_c * f64::from(n_i.z)) as f32,
            (a_c * f64::from(n_i.y) - b_c * f64::from(n_i.x)) as f32,
        );
        wheel_tan[i] = tt;
        let m_inv2 = &st.mat8964.m;
        wheel_tan_body[i] = Vec3::new(
            (m_inv2[3] * tt.y + m_inv2[6] * tt.z) + tt.x * m_inv2[0],
            (m_inv2[1] * tt.x + m_inv2[4] * tt.y) + m_inv2[7] * tt.z,
            (m_inv2[2] * tt.x + m_inv2[5] * tt.y) + m_inv2[8] * tt.z,
        );
    }

    // : sum wheel forces
    st.force_9096 = Vec3::ZERO;
    st.force_9120 = Vec3::ZERO;
    st.force_9132 = Vec3::ZERO;
    st.any_airborne_6586 = 0;
    st.all_airborne_6580 = 1;
    for i in 0..nw {
        let up = st.airborne_6564[i] != 0;
        st.any_airborne_6586 = u8::from(st.any_airborne_6586 != 0 || up);
        st.all_airborne_6580 = u8::from(st.all_airborne_6580 != 0 && up);
        let g = f64::from(damp_proj[i]) + f64::from(spring_proj[i]);
        let f_n = Vec3::new(
            (g * f64::from(wheel_nrm[i].x)) as f32,
            (g * f64::from(wheel_nrm[i].y)) as f32,
            (g * f64::from(wheel_nrm[i].z)) as f32,
        );
        st.force_9120 += f_n;
        let k = f64::from(side_proj[i]);
        let f_t = Vec3::new(
            (k * f64::from(wheel_tan[i].x)) as f32,
            (k * f64::from(wheel_tan[i].y)) as f32,
            (k * f64::from(wheel_tan[i].z)) as f32,
        );
        st.force_9132 += f_t;
    }

    //
    {
        let m_rot = &st.mat9700.m;
        let u = st.force_9108;
        st.force_9108 = Vec3::new(
            (m_rot[6] * u.z + m_rot[3] * u.y) + m_rot[0] * u.x,
            (m_rot[7] * u.z + m_rot[1] * u.x) + m_rot[4] * u.y,
            (m_rot[8] * u.z + m_rot[2] * u.x) + m_rot[5] * u.y,
        );
        let v76 = Vec3::new(
            (st.force_9132.x + st.force_9120.x) + inp.weight_9684.x,
            (st.force_9120.y + st.force_9132.y) + inp.weight_9684.y,
            (st.force_9120.z + st.force_9132.z) + inp.weight_9684.z,
        );
        let v100 = Vec3::new(
            v76.x + st.force_9108.x,
            v76.y + st.force_9108.y,
            v76.z + st.force_9108.z,
        );
        st.net_force_9072 = Vec3::new(
            v100.x + inp.drag_force_9748.x,
            v100.y + inp.drag_force_9748.y,
            v100.z + inp.drag_force_9748.z,
        );
    }

    // Body contacts & pushes
    let mut c_force_a = Vec3::ZERO; // fr[140]
    let mut c_force_b = Vec3::ZERO; // fr[220]
    let mut c_torque_a = Vec3::ZERO; // fr[88]
    let mut c_torque_b = Vec3::ZERO; // fr[128]
    let m_inv = &st.mat8964.m;
    let nc = clamp_contacts(inp.contact_count_10176);
    for j in 0..nc {
        let q = inp.contact_pts_10184[j];
        let d = inp.contact_forces_a_10244[j];
        let w = inp.contact_forces_b_10304[j];
        c_force_a += d;
        c_force_b += w;
        let d_loc = Vec3::new(
            (m_inv[6] * d.z + m_inv[3] * d.y) + m_inv[0] * d.x,
            (m_inv[7] * d.z + m_inv[4] * d.y) + m_inv[1] * d.x,
            (m_inv[8] * d.z + m_inv[5] * d.y) + m_inv[2] * d.x,
        );
        let ta = Vec3::new(
            d_loc.z * q.y - d_loc.y * q.z,
            d_loc.x * q.z - d_loc.z * q.x,
            d_loc.y * q.x - d_loc.x * q.y,
        );
        c_torque_a += ta;
        let w_loc = Vec3::new(
            (w.x * m_inv[0] + w.z * m_inv[6]) + w.y * m_inv[3],
            (m_inv[1] * w.x + w.z * m_inv[7]) + w.y * m_inv[4],
            (w.z * m_inv[8] + m_inv[2] * w.x) + w.y * m_inv[5],
        );
        let tb = Vec3::new(
            w_loc.z * q.y - w_loc.y * q.z,
            w_loc.x * q.z - w_loc.z * q.x,
            w_loc.y * q.x - w_loc.x * q.y,
        );
        c_torque_b += tb;
    }
    let np = clamp_pushes(inp.push_count_10180);
    for j in 0..np {
        c_torque_a += inp.push_a_10364[j];
        c_torque_b += inp.push_b_10424[j];
    }
    if inp.contact_count_10176 != 0 || inp.push_count_10180 != 0 {
        // : anti-pullback clamp on c_torque_b
        let v20 = c_torque_b;
        let v60 = v20.normalized();
        let d_dot = f64::from(
            (st.spin_body_9036.z * v60.z + st.spin_body_9036.y * v60.y)
                + v60.x * st.spin_body_9036.x,
        );
        let v48 = Vec3::new(
            (f64::from(v60.x) * d_dot) as f32,
            (f64::from(v60.y) * d_dot) as f32,
            (f64::from(v60.z) * d_dot) as f32,
        );
        c_torque_b = if gt_or_unordered(
            f64::from((v60.x * v48.x + v60.y * v48.y) + v60.z * v48.z),
            0.0,
        ) {
            Vec3::ZERO
        } else {
            let dt = f64::from(inp.rot_dt_9508);
            let v76 = Vec3::new(
                (f64::from(v20.x) * dt) as f32,
                (dt * f64::from(v20.y)) as f32,
                (dt * f64::from(v20.z)) as f32,
            );
            let v100 = Vec3::new(v76.x + v48.x, v76.y + v48.y, v76.z + v48.z);
            if f64::from((v100.z * v48.z + v100.x * v48.x) + v100.y * v48.y) < 0.0 {
                let k = f64::from(-1.0_f32 / inp.rot_dt_9508);
                Vec3::new(
                    (k * f64::from(v48.x)) as f32,
                    (k * f64::from(v48.y)) as f32,
                    (k * f64::from(v48.z)) as f32,
                )
            } else {
                v20
            }
        };
    }

    //
    let c_force_sum = Vec3::new(
        c_force_b.x + c_force_a.x,
        c_force_b.y + c_force_a.y,
        c_force_b.z + c_force_a.z,
    );
    st.net_force_9072 += c_force_sum;
    st.net_force_copy_9084 = st.net_force_9072;
    st.torque_9180 = Vec3::ZERO;
    st.torque_9192 = Vec3::ZERO;
    st.torque_9204 = Vec3::ZERO;
    st.torque_9216 = Vec3::ZERO;
    st.torque_9228 = Vec3::ZERO;

    for i in 0..nw {
        // : wheel push & torque about center
        let c = st.wheel_pts_9528[i];
        let c_body = Vec3::new(
            ((c.x * m_inv[0] + c.z * m_inv[6]) + c.y * m_inv[3]) + m_inv[9],
            ((c.y * m_inv[4] + c.x * m_inv[1]) + c.z * m_inv[7]) + m_inv[10],
            ((c.z * m_inv[8] + c.y * m_inv[5]) + c.x * m_inv[2]) + m_inv[11],
        );
        let g = f64::from(spring_proj[i]);
        let n_b = wheel_nrm_body[i];
        let v32 = Vec3::new(
            (g * f64::from(n_b.x)) as f32,
            (g * f64::from(n_b.y)) as f32,
            (g * f64::from(n_b.z)) as f32,
        );
        let t_spring = c_body.cross(v32);
        let t_damp = inp.hubs_7356[i].cross(inp.axis_z.scale(damp_proj[i]));
        let t_side = c_body.cross(wheel_tan_body[i].scale(side_proj[i]));
        st.torque_9204 += t_spring;
        st.torque_9216 += t_damp;
        st.torque_9228 += t_side;
    }

    // : anti-pullback clamp on combined damping/drag/contact torque
    let damp_torq = (inp.drag_torque_9760 + st.torque_9216) + c_torque_b;
    let damp_dir = damp_torq.normalized();
    let pred_spin =
        st.spin_body_9036 + ((st.torque_9204 + st.torque_9228) + c_torque_a).scale(inp.rot_dt_9508);
    let dw = pred_spin.dot(damp_dir) as f32;
    let v32 = damp_dir.scale(dw);
    st.contact_torque_9156 = if gt_or_unordered(damp_torq.dot(v32), 0.0) {
        Vec3::ZERO
    } else {
        let next_spin = v32 + damp_torq.scale(inp.rot_dt_9508);
        if next_spin.dot(v32) < 0.0 {
            v32.scale(-1.0_f32 / inp.rot_dt_9508)
        } else {
            damp_torq
        }
    };
    st.contact_torque_9156 += st.torque_9168;
    st.net_torque_9144 = ((st.torque_9204 + st.torque_9228) + c_torque_a) + st.contact_torque_9156;

    if inp.frozen_10104 == 0 {
        let lin_acc = st.net_force_9072 / inp.mass_9792;
        let ang_acc = st.net_torque_9144.div_components(inp.inertia_8008);
        let bi_out = body_integrate(&BodyIntegrateInput {
            lin_dt_9512: inp.lin_dt_9512,
            rot_dt_9508: inp.rot_dt_9508,
            frame_dt_9500: inp.frame_dt_9500,
            braking_6844: st.braking_6844,
            slide_flag_6586: st.any_airborne_6586 as i8,
            force: lin_acc,
            torque: ang_acc,
            vel_9012: st.vel_9012,
            ground_normal_208: gn,
            inertia_8008: inp.inertia_8008,
            ang_mom_9036: st.spin_body_9036,
            ang_vel_9048: st.omega_body_9048,
            body_rot_8868: st.mat8868,
        });
        st.vel_9012 = bi_out.vel_9012;
        st.proj_speed_3524 = bi_out.proj_speed_3524;
        st.spin_body_9036 = bi_out.ang_mom_9036;
        st.omega_body_9048 = bi_out.ang_vel_9048;
        st.delta_omega_9060 = bi_out.ang_vel_delta_9060;
        st.spin_world_9024 = bi_out.world_ang_mom_9024;
    }

    st.step_idx_9524 += 1;
    (st.step_idx_9524 <= inp.step_count_9520, diag)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_contained_math_helpers_parity_and_nan_guards() {
        // vec3_out_of_box: NaN returns false (original parity)
        assert!(!vec3_out_of_box(Vec3::new(10.0, -10.0, 0.0), 10.0));
        assert!(vec3_out_of_box(Vec3::new(10.01, 0.0, 0.0), 10.0));
        assert!(vec3_out_of_box(Vec3::new(0.0, -10.01, 0.0), 10.0));
        assert!(!vec3_out_of_box(Vec3::new(f32::NAN, 0.0, 0.0), 10.0));
        assert!(!check_point_xy_out_of_box(
            Vec3::new(5.0, 5.0, 9999.0),
            10.0
        ));
        assert!(check_point_xy_out_of_box(Vec3::new(11.0, 0.0, 0.0), 10.0));

        // vec3_soften
        assert_eq!(
            vec3_soften(Vec3::new(3.0, 4.0, 0.0)),
            Vec3::new(3.0, 4.0, 0.0)
        );
        assert!((vec3_soften(Vec3::new(15.0, 0.0, 0.0)).x - 10.0).abs() < 1e-5);
        assert!((vec3_soften(Vec3::new(100.0, 0.0, 0.0)).x - 20.0).abs() < 1e-5);

        // matrix_from_pose <-> matrix_to_angles round-trip
        let m = matrix_from_pose(12.5, -4.25, 3.0, 0.6, 0.2, -0.3);
        let a = matrix_to_angles(&m);
        assert!((a[0] - 12.5).abs() < 1e-4);
        assert!((a[1] + 4.25).abs() < 1e-4);
        assert!((a[2] - 3.0).abs() < 1e-4);
        assert!((a[3] - 0.6).abs() < 1e-4);
        assert!((a[4] - 0.2).abs() < 1e-4);
        assert!((a[5] + 0.3).abs() < 1e-4);

        // dmat4_inverse identity, non-trivial, singular, NaN
        let sys = [
            [2.0, 0.0, 0.0, 1.0],
            [0.0, 3.0, -1.0, 0.0],
            [0.5, 0.25, 1.0, 0.0],
            [-0.5, 0.25, 0.0, 1.0],
        ];
        let inv = dmat4_inverse(&sys);
        let rhs = [1.0, 2.0, 3.0, 4.0];
        let sol = dmat4_mul_row(&inv, rhs);
        let check = dmat4_mul_row(&sys, sol);
        for i in 0..4 {
            assert!((check[i] - rhs[i]).abs() < 1e-5);
        }
        assert_eq!(dmat4_inverse(&[[0.0; 4]; 4]), [[0.0; 4]; 4]);
        assert_eq!(dmat4_inverse(&[[f64::NAN; 4]; 4]), [[0.0; 4]; 4]);
    }

    #[test]
    fn moving_point_impulse_separating_rim_quadratic_and_diag() {
        let base = MovingPointImpulseInput {
            pa: Vec3::new(1.0, 2.0, -1.0),
            nb: Vec3::AXIS_Z,
            ma: Mat3x4::IDENTITY,
            mb: Mat3x4::IDENTITY,
            k24: 1000.0,
            k28: 0.5,
            k32: 0.2,
            pc: Vec3::new(0.0, 0.0, 5.0),
            vc: Vec3::ZERO,
            ic: Vec3::new(1000.0, 1000.0, 1000.0),
        };
        // Separating: unchanged
        let sep = body_moving_point_impulse(&base);
        assert_eq!(sep.out_p, base.pc);
        assert_eq!(sep.out_v, base.vc);
        assert_eq!(sep.diag_flags, 0);

        // Rim hit (pa - ma.pos collinear with nb): slides and reflects Z by -k28
        let mut rim_in = base;
        rim_in.pa = Vec3::new(0.0, 0.0, -2.0);
        rim_in.pc = Vec3::new(3.0, 0.0, -4.0);
        let rim = body_moving_point_impulse(&rim_in);
        assert_eq!(rim.diag_flags, 0);
        assert!((rim.out_p.x - 3.0).abs() < 1e-4);
        assert!((rim.out_p.z - 2.0).abs() < 1e-4);

        // General oblique impact with spin + aliasing safety
        let mut gen_in = base;
        gen_in.pc = Vec3::new(1.0, 0.0, -6.0);
        gen_in.vc = Vec3::new(0.5, -0.3, 0.2);
        let general = body_moving_point_impulse(&gen_in);
        assert!(general.out_p.z > gen_in.pc.z);
        assert_eq!(general.diag_flags & MPI_DIAG_NON_POSITIVE_INERTIA, 0);

        // Non-positive inertia triggers MPI_DIAG_NON_POSITIVE_INERTIA and returns (pc, vc)
        let mut bad_ic = gen_in;
        bad_ic.ic = Vec3::new(-100.0, -100.0, -100.0);
        let bad = body_moving_point_impulse(&bad_ic);
        assert_eq!(bad.diag_flags, MPI_DIAG_NON_POSITIVE_INERTIA);
        assert_eq!(bad.out_p, bad_ic.pc);
        assert_eq!(bad.out_v, bad_ic.vc);
    }

    #[test]
    fn fixed_point_impulse_general_collinear_and_zero_arm_fallthrough() {
        let base = FixedPointImpulseInput {
            ma: Mat3x4::IDENTITY,
            vel: Vec3::new(2.0, -1.0, -5.0),
            spin: Vec3::new(0.4, -0.2, 0.1),
            ic: Vec3::new(1000.0, 1200.0, 1500.0),
            pt: Vec3::new(1.0, 0.5, -1.0),
            nrm: Vec3::AXIS_Z,
            k36: 1000.0,
            k40: 0.4,
            k44: 0.3,
            axis_x: Vec3::AXIS_X,
            axis_y: Vec3::AXIS_Y,
        };
        let out = body_fixed_point_impulse(&base);
        assert!(!out.arm_zero);
        assert!(!out.w_out_of_box);
        assert!(out.out_v.x.is_finite() && out.out_w.z.is_finite());

        // Collinear normal and arm triggers axis_x / axis_y fallback
        let mut col = base;
        col.pt = Vec3::new(0.0, 0.0, -2.0);
        let out_col = body_fixed_point_impulse(&col);
        assert!(!out_col.arm_zero);
        assert!(out_col.out_v.z.is_finite());

        // Zero arm: arm_zero is true and falls through without early return (singular m1200 -> NaN)
        let mut zero_arm = base;
        zero_arm.pt = Vec3::ZERO;
        let out_za = body_fixed_point_impulse(&zero_arm);
        assert!(out_za.arm_zero);
        assert!(out_za.out_v.x.is_nan());
    }

    #[test]
    fn frame_helpers_reset_axis_prepare_integrate_end_next() {
        let rm = body_reset_motion(Vec3::AXIS_Y, Vec3::new(0.0, 0.0, -9.8));
        assert_eq!(rm.vel_64, Vec3::ZERO);
        assert_eq!(rm.vel_dir_2556, Vec3::AXIS_Y);
        assert_eq!(rm.accel_mag_3452, 10.0);

        let ar = body_axis_restart(&BodyAxisRestartInput {
            wheel_count: 4,
            ground_normal_208: Vec3::AXIS_Z,
            vel_64: Vec3::new(3.0, 4.0, 5.0),
            spin_76: Vec3::new(1.0, 2.0, 3.0),
            mat16: Mat3x4::IDENTITY,
            axis_y: Vec3::AXIS_Y,
            gravity_3392: Vec3::new(0.0, 0.0, -9.8),
            airborne_6564: [0; MAX_WHEELS],
            wheel_slip_6596: [1; MAX_WHEELS],
            locked_6612: [1; MAX_WHEELS],
            grip_flags: GripFlagsState::default(),
        });
        assert_eq!(ar.vel_64, Vec3::new(0.0, 0.0, 5.0));
        assert_eq!(ar.spin_76, Vec3::new(1.0, 2.0, 0.0));
        assert_eq!(ar.wheel_slip_6596[0], 0);
        assert_eq!(ar.locked_6612[0], 0);

        let ps = body_prepare_steps(&BodyPrepareStepsInput {
            full: 1,
            frame_time: 0.03,
            wheel_count: 4,
            is_player_10048: 1,
            game_mode_10092: 0,
            braking_6844: 1,
            mass_9792: 2000.0,
            downforce_9796: 0.5,
            drag_front_9800: 1.0,
            drag_side_9804: 2.0,
            proj_speed_3524: 0.05,
            saved_speed_9240: 99.0,
            mat2256: Mat3x4::IDENTITY,
            saved_vel_2568: Vec3::new(0.0, 10.0, 0.0),
            saved_spin_3132: Vec3::ZERO,
            inertia_8008: Vec3::new(1000.0, 1000.0, 1000.0),
            total_force_3180: Vec3::ZERO,
            total_torque_3264: Vec3::ZERO,
            weight_3156: Vec3::new(0.0, 0.0, -19600.0),
            mean_normal_196: Vec3::new(0.1, 0.0, 0.995).normalized(),
            ground_normal_208: Vec3::AXIS_Z,
            ground_forward_2616: Vec3::AXIS_Y,
            vel_64: Vec3::new(0.0, 10.0, 0.0),
            wind_10484: Vec3::ZERO,
            aero_arm_9908: Vec3::new(0.0, 0.0, 1.0),
            axis_z: Vec3::AXIS_Z,
            airborne_6564: [0; MAX_WHEELS],
            prev_travel_3576: [0.2; MAX_WHEELS],
            cur_hubs_100: [Vec3::ZERO; MAX_WHEELS],
            prev_hubs_6116: [Vec3::ZERO; MAX_WHEELS],
        });
        // Retail f32 rounding: 0.03f32 * 100.0 = 2.99999993 -> floor + 1 = 3
        assert_eq!(ps.step_count_9520, 3);
        assert_eq!(ps.step_idx_9524, 1);
        assert!((ps.proj_speed_3524 - 10.0).abs() < 1e-4);

        let fi = body_frame_integrate(&BodyFrameIntegrateInput {
            dt: 0.02,
            mass_9792: 1000.0,
            contact_count_10176: 1,
            push_count_10180: 1,
            saved_vel_2568: Vec3::new(0.0, 5.0, 0.0),
            weight_3156: Vec3::new(0.0, 0.0, -9800.0),
            spin_76: Vec3::ZERO,
            inertia_8008: Vec3::new(1000.0, 1000.0, 1000.0),
            delta_omega_9060: Vec3::ZERO,
            ground_normal_208: Vec3::AXIS_Z,
            mat2256: Mat3x4::IDENTITY,
            mat2352: Mat3x4::IDENTITY,
            contact_pts_10184: [Vec3::new(0.0, 1.0, 0.0); MAX_BODY_CONTACTS],
            contact_forces_a_10244: [Vec3::new(0.0, 0.0, 9800.0); MAX_BODY_CONTACTS],
            contact_forces_b_10304: [Vec3::ZERO; MAX_BODY_CONTACTS],
            push_a_10364: [Vec3::new(0.0, 0.0, 500.0); MAX_BODY_PUSHES],
            push_b_10424: [Vec3::ZERO; MAX_BODY_PUSHES],
        });
        assert!((fi.vel_9012.y - 5.0).abs() < 1e-4);
        assert!(fi.vel_9012.z.abs() < 1e-4);
        assert_eq!(fi.delta_omega_9060, Vec3::ZERO);

        let es = body_end_steps(&BodyEndStepsInput {
            keep: 0,
            game_frame_time: 0.02,
            wheel_count: 4,
            last_hit_step_15372: 0,
            step_count_9520: 2,
            lin_dt_9512: 0.01,
            frame_dt_9500: 0.02,
            normal_accel_9788: 9.8,
            mass_9792: 1000.0,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
            ground_normal_208: Vec3::AXIS_Z,
            inertia_8008: Vec3::new(1000.0, 1000.0, 1000.0),
            old_omega_88: Vec3::ZERO,
            extra_vel_2580: Vec3::ZERO,
            vel_9012: Vec3::new(0.0, 5.0, 0.5),
            spin_world_9024: Vec3::ZERO,
            spin_body_9036: Vec3::ZERO,
            omega_body_9048: Vec3::ZERO,
            delta_omega_9060: Vec3::ZERO,
            normal_body_9624: Vec3::AXIS_Z,
            mat8772: Mat3x4::IDENTITY,
            mat8868: Mat3x4::IDENTITY,
            mat8916: Mat3x4::IDENTITY,
            mat8964: Mat3x4::IDENTITY,
            mat9700: Mat3x4::IDENTITY,
            airborne_6564: [0; MAX_WHEELS],
            travel_9244: [0.2; MAX_WHEELS],
            wheel_pts_9528: [Vec3::ZERO; MAX_WHEELS],
            spring_force_8740: [2450.0; MAX_WHEELS],
        });
        assert!(es.bad_angle.is_none());
        // Vertical speed clamped toward 0.1 along ground normal
        assert!((es.vel_64.z - 0.1).abs() < 1e-4);
        assert!((es.load_share_9808[0] - 0.25).abs() < 1e-4);

        // body_next_frame: airborne hold, front-air support case (writes vel_64), and free-flight
        let mut nf_in = BodyNextFrameInput {
            dt: 0.02,
            wheel_count: 4,
            all_airborne_6580: 1,
            front_air_6581: 0,
            left_air_6582: 0,
            rear_air_6583: 0,
            right_air_6584: 0,
            any_air_6586: 1,
            max_spring_3640: 1.5,
            speed_3520: 2.0,
            mass_9792: 1000.0,
            ground_height_8736: 0.5,
            lift_scale_674458: 0.5,
            ease_base_67445c: 0.5,
            axis_x: Vec3::AXIS_X,
            axis_z: Vec3::AXIS_Z,
            mat16: Mat3x4::IDENTITY,
            mat2304: Mat3x4::IDENTITY,
            ground_normal_208: Vec3::AXIS_Z,
            ground_point_8724: Vec3::ZERO,
            ground_forward_2616: Vec3::AXIS_Y,
            forward_2604: Vec3::AXIS_Y,
            saved_vel_2568: Vec3::new(0.0, 2.0, 0.0),
            total_force_3180: Vec3::ZERO,
            tyre_force_3192: Vec3::ZERO,
            gravity_3392: Vec3::new(0.0, 0.0, -9.8),
            airborne_6564: [0; MAX_WHEELS],
            spring_len_7028: [0.4; MAX_WHEELS],
            spring_rest_8060: [0.2; MAX_WHEELS],
            wheel_comp_3608: [0.8, 0.9, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0],
            hubs_7356: [Vec3::new(0.0, 1.0, 0.0); MAX_WHEELS],
            wheel_normals: [Vec3::AXIS_Z; MAX_WHEELS],
        };
        let hold = body_next_frame(&nf_in);
        assert_eq!(hold.out_frame, Mat3x4::IDENTITY);
        assert!(!hold.write_vel_64);

        nf_in.all_airborne_6580 = 0;
        nf_in.front_air_6581 = 1;
        let sup = body_next_frame(&nf_in);
        assert!(sup.write_vel_64);
        assert!(sup.out_frame.m[10].is_finite());

        nf_in.any_air_6586 = 0;
        let free = body_next_frame(&nf_in);
        assert!(!free.write_vel_64);
        assert!((free.out_frame.m[11] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn body_sub_step_first_and_second_step_plus_bump_stop() {
        let inp = BodySubStepInput {
            wheel_count: 4,
            mode_9784: 2,
            full_sim_10088: 1,
            game_mode_10092: 0,
            frozen_10104: 0,
            droop_mode_16204: 0,
            contact_count_10176: 1,
            push_count_10180: 0,
            step_count_9520: 3,
            frame_dt: 0.02,
            game_time: 10.0,
            puncture_scale_674444: 1.0,
            lateral_scale_674404: 1.0,
            damp_rebound_674454: 2.0,
            damp_bump_674450: 2.0,
            mass_9792: 4000.0,
            water_drag_coeff_13492: 1.0,
            rear_track_8056: 2.0,
            wheelbase_8032: 4.0,
            steer_angle_6688: 0.0,
            inner_angle_6692: 0.0,
            sin_outer_6736: 0.0,
            sin_inner_6740: 0.0,
            sin_diff_6744: 0.0,
            brake_pedal_10716: 0.0,
            drive_force_7316: 1000.0,
            abs_fitted: false,
            rot_dt_9508: 0.01,
            lin_dt_9512: 0.01,
            frame_dt_9500: 0.02,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
            mat16_row1: Vec3::AXIS_Y,
            inv_frame_2304: Mat3x4::IDENTITY,
            steer_mat_8196: Mat3x4::IDENTITY,
            ground_normal_208: Vec3::AXIS_Z,
            ground_forward_2616: Vec3::AXIS_Y,
            extra_vel_2580: Vec3::ZERO,
            gravity_3392: Vec3::new(0.0, 0.0, -9.8),
            weight_9684: Vec3::new(0.0, 0.0, -39200.0),
            drag_force_9748: Vec3::ZERO,
            drag_torque_9760: Vec3::ZERO,
            inertia_8008: Vec3::new(2000.0, 2000.0, 2000.0),
            inv_inertia_8020: Vec3::new(0.0005, 0.0005, 0.0005),
            water_spin_damp_3288: Vec3::ZERO,
            contact_pts_10184: [Vec3::new(0.0, 1.0, 0.0); MAX_BODY_CONTACTS],
            contact_forces_a_10244: [Vec3::new(0.0, 100.0, 0.0); MAX_BODY_CONTACTS],
            contact_forces_b_10304: [Vec3::ZERO; MAX_BODY_CONTACTS],
            push_a_10364: [Vec3::ZERO; MAX_BODY_PUSHES],
            push_b_10424: [Vec3::ZERO; MAX_BODY_PUSHES],
            driving_7092: [0, 0, 1, 1, 0, 0, 0, 0],
            steered_7124: [1, 1, 0, 0, 0, 0, 0, 0],
            spring_len_7028: [0.4; MAX_WHEELS],
            drive_load_7320: [1000.0; MAX_WHEELS],
            rest_load_7484: [5000.0; MAX_WHEELS],
            spring_rest_8060: [0.3; MAX_WHEELS],
            spring_max_8092: [0.5; MAX_WHEELS],
            stiffness_8124: [40000.0; MAX_WHEELS],
            surface_grip_9840: [0.9; MAX_WHEELS],
            rough_load_9872: [0.01; MAX_WHEELS],
            normal_load_3360: [9800.0; MAX_WHEELS],
            arm_drop_3944: [0.0; MAX_WHEELS],
            hubs_7356: [
                Vec3::new(-1.0, 2.0, 0.6),
                Vec3::new(1.0, 2.0, 0.6),
                Vec3::new(-1.0, -2.0, 0.6),
                Vec3::new(1.0, -2.0, 0.6),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
            body_contacts_6212: [
                Vec3::new(-1.0, 2.0, 0.0),
                Vec3::new(1.0, 2.0, 0.0),
                Vec3::new(-1.0, -2.0, 0.0),
                Vec3::new(1.0, -2.0, 0.0),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
            prev_pts_9308: [
                Vec3::new(-1.0, 2.0, 0.0),
                Vec3::new(1.0, 2.0, 0.0),
                Vec3::new(-1.0, -2.0, 0.0),
                Vec3::new(1.0, -2.0, 0.0),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
            cur_pts_9404: [
                Vec3::new(-1.0, 2.0, 0.0),
                Vec3::new(1.0, 2.0, 0.0),
                Vec3::new(-1.0, -2.0, 0.0),
                Vec3::new(1.0, -2.0, 0.0),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
            cur_wheel_touching: [1, 1, 1, 1, 0, 0, 0, 0],
            prev_wheel_touching: [1, 1, 1, 1, 0, 0, 0, 0],
            cur_wheel_point: [
                Vec3::new(-1.0, 2.0, 0.0),
                Vec3::new(1.0, 2.0, 0.0),
                Vec3::new(-1.0, -2.0, 0.0),
                Vec3::new(1.0, -2.0, 0.0),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
            cur_wheel_normal: [Vec3::AXIS_Z; MAX_WHEELS],
            prev_wheel_point: [
                Vec3::new(-1.0, 2.0, 0.0),
                Vec3::new(1.0, 2.0, 0.0),
                Vec3::new(-1.0, -2.0, 0.0),
                Vec3::new(1.0, -2.0, 0.0),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
            prev_wheel_normal: [Vec3::AXIS_Z; MAX_WHEELS],
            wheel_mat: [SubStepWheelMaterial::default(); MAX_WHEELS],
        };
        let mut st = BodySubStepState {
            step_idx_9524: 1,
            elapsed_9504: 0.0,
            braking_6844: 0,
            hit_steer_15368: 0,
            last_hit_step_15372: 0,
            puncture_flag_15492: 0,
            speed_3520: 5.0,
            proj_speed_3524: 5.0,
            fwd_speed_3528: 5.0,
            speed_front_3532: 5.0,
            speed_rear_3536: 5.0,
            accel_mag_3452: 10.0,
            all_airborne_6580: 0,
            any_airborne_6586: 0,
            grip_flags: GripFlagsState::default(),
            vel_64: Vec3::new(0.0, 5.0, 0.0),
            saved_vel_2568: Vec3::new(0.0, 5.0, 0.0),
            lean_vel_220: Vec3::ZERO,
            lean_spin_232: Vec3::ZERO,
            proj_vel_2544: Vec3::new(0.0, 5.0, 0.0),
            vel_dir_2556: Vec3::AXIS_Y,
            fwd_vel_2592: Vec3::new(0.0, 5.0, 0.0),
            eff_grav_3416: Vec3::new(0.0, 0.0, -9.8),
            total_force_3180: Vec3::ZERO,
            tyre_force_3192: Vec3::ZERO,
            zero_3108: Vec3::ZERO,
            water_damp_3216: Vec3::ZERO,
            contact_force_3228: Vec3::ZERO,
            total_torque_3264: Vec3::ZERO,
            tyre_torque_3276: Vec3::ZERO,
            contact_torque_3300: Vec3::ZERO,
            mat8868: Mat3x4::IDENTITY,
            mat8916: Mat3x4::IDENTITY,
            mat8964: Mat3x4::IDENTITY,
            mat9700: Mat3x4::IDENTITY,
            vel_9012: Vec3::new(0.0, 5.0, 0.0),
            spin_world_9024: Vec3::ZERO,
            spin_body_9036: Vec3::ZERO,
            omega_body_9048: Vec3::ZERO,
            delta_omega_9060: Vec3::ZERO,
            net_force_9072: Vec3::ZERO,
            net_force_copy_9084: Vec3::ZERO,
            force_9096: Vec3::ZERO,
            force_9108: Vec3::ZERO,
            force_9120: Vec3::ZERO,
            force_9132: Vec3::ZERO,
            net_torque_9144: Vec3::ZERO,
            contact_torque_9156: Vec3::ZERO,
            torque_9168: Vec3::ZERO,
            torque_9180: Vec3::ZERO,
            torque_9192: Vec3::ZERO,
            torque_9204: Vec3::ZERO,
            torque_9216: Vec3::ZERO,
            torque_9228: Vec3::ZERO,
            normal_body_9624: Vec3::AXIS_Z,
            airborne_6564: [0; MAX_WHEELS],
            wheel_slip_6596: [0; MAX_WHEELS],
            locked_6612: [0; MAX_WHEELS],
            punctured_9920: [0; MAX_WHEELS],
            puncture_time_9952: [0.0; MAX_WHEELS],
            hit_impulse_15336: [0; MAX_WHEELS],
            spring_force_8740: [9800.0; MAX_WHEELS],
            travel_9244: [0.2; MAX_WHEELS],
            prev_travel_9276: [0.2; MAX_WHEELS],
            grip_limit_3328: [0.0; MAX_WHEELS],
            wheel_spin_3772: [0.0; MAX_WHEELS],
            drag_scalar_3816: [0.0; MAX_WHEELS],
            speed_6500: [5.0; MAX_WHEELS],
            slope_speed_6532: [5.0; MAX_WHEELS],
            slip_angle_6704: [0.0; MAX_WHEELS],
            slip_sin_6748: [0.0; MAX_WHEELS],
            slip_cos_6780: [1.0; MAX_WHEELS],
            roll_dir_2628: [Vec3::AXIS_Y; MAX_WHEELS],
            wheel_fwd_2724: [Vec3::AXIS_Y; MAX_WHEELS],
            slip_side_2820: [Vec3::AXIS_X; MAX_WHEELS],
            wheel_side_2916: [Vec3::AXIS_X; MAX_WHEELS],
            drag_vec_3848: [Vec3::ZERO; MAX_WHEELS],
            contact_vel_6308: [Vec3::new(0.0, 5.0, 0.0); MAX_WHEELS],
            contact_dir_6404: [Vec3::AXIS_Y; MAX_WHEELS],
            drive_force_8340: [Vec3::ZERO; MAX_WHEELS],
            side_force_8436: [Vec3::ZERO; MAX_WHEELS],
            fwd_force_8532: [Vec3::ZERO; MAX_WHEELS],
            brake_force_8628: [Vec3::ZERO; MAX_WHEELS],
            wheel_pts_9528: [Vec3::ZERO; MAX_WHEELS],
        };

        // Step 1 (skips step_idx > 1 tyre/drive block)
        let (more1, diag1) = body_sub_step(&inp, &mut st);
        assert!(more1);
        assert_eq!(st.step_idx_9524, 2);
        assert_eq!(diag1.tyre_check_mask, 0);
        assert_eq!(st.all_airborne_6580, 0);

        // Step 2 (runs step_idx > 1 tyre/drive/roll_drag/limit block)
        let (more2, diag2) = body_sub_step(&inp, &mut st);
        assert!(more2);
        assert_eq!(st.step_idx_9524, 3);
        assert_eq!(diag2.tyre_check_mask, 0);

        // Step 3 (final step returns false)
        let (more3, _) = body_sub_step(&inp, &mut st);
        assert!(!more3);
        assert_eq!(st.step_idx_9524, 4);

        // Bump-stop path: push chassis down so wheel travel < 0
        st.step_idx_9524 = 1;
        st.mat8868 = Mat3x4::translation(Vec3::new(0.0, 0.0, -0.5));
        st.mat8964 = st.mat8868.inverse();
        st.vel_9012 = Vec3::new(0.0, 5.0, -4.0);
        let (_, _) = body_sub_step(&inp, &mut st);
        assert_eq!(st.last_hit_step_15372, 1);
        assert_eq!(st.travel_9244[0], 0.0);
    }

    #[test]
    fn review_regressions_normalize_tyre_check_droop_puncture_frozen_and_next_frame() {
        // 1. Finding 1: body_axis_restart uses Vec3_NormalizeThis (normalize_in_place),
        //    preserving near-zero vectors (< 1e-5) instead of zeroing them.
        let tiny_gn = Vec3::new(0.0, 1.0, 1.0e-7);
        let ar = body_axis_restart(&BodyAxisRestartInput {
            wheel_count: 4,
            ground_normal_208: tiny_gn,
            vel_64: Vec3::ZERO,
            spin_76: Vec3::ZERO,
            mat16: Mat3x4::IDENTITY,
            axis_y: Vec3::AXIS_Y,
            gravity_3392: Vec3::new(0.0, 0.0, -9.8),
            airborne_6564: [0; MAX_WHEELS],
            wheel_slip_6596: [0; MAX_WHEELS],
            locked_6612: [0; MAX_WHEELS],
            grip_flags: GripFlagsState::default(),
        });
        assert_ne!(ar.ground_forward_2616, Vec3::ZERO);

        // 2. Findings 2 & 4: body_sub_step preserves pre-drive tyre_check_forces even when
        //    wheels_drive_forces locks/zeroes side_force_8436, plus puncture, droop/,
        //    frozen_10104, and hit==0 normal retention.
        let mut inp = BodySubStepInput {
            wheel_count: 4,
            mode_9784: 2,
            full_sim_10088: 0,
            game_mode_10092: 0,
            frozen_10104: 1,
            droop_mode_16204: 1,
            contact_count_10176: 0,
            push_count_10180: 0,
            step_count_9520: 4,
            frame_dt: 0.02,
            game_time: 120.0,
            puncture_scale_674444: 10.0,
            lateral_scale_674404: 100_000.0,
            damp_rebound_674454: 1.0,
            damp_bump_674450: 1.0,
            mass_9792: 2000.0,
            water_drag_coeff_13492: 1.0,
            rear_track_8056: 1.8,
            wheelbase_8032: 3.2,
            steer_angle_6688: 0.25,
            inner_angle_6692: 0.27,
            sin_outer_6736: 0.247,
            sin_inner_6740: 0.266,
            sin_diff_6744: 0.02,
            brake_pedal_10716: 1.0,
            drive_force_7316: 0.0,
            abs_fitted: false,
            rot_dt_9508: 0.01,
            lin_dt_9512: 0.01,
            frame_dt_9500: 0.02,
            inv_frame_2304: Mat3x4::IDENTITY,
            steer_mat_8196: Mat3x4::IDENTITY,
            axis_y: Vec3::AXIS_Y,
            axis_z: Vec3::AXIS_Z,
            mat16_row1: Vec3::AXIS_Y,
            ground_normal_208: Vec3::new(0.1, 0.2, 0.974_679_4),
            ground_forward_2616: Vec3::AXIS_Y,
            extra_vel_2580: Vec3::ZERO,
            gravity_3392: Vec3::new(0.0, 0.0, -9.8),
            weight_9684: Vec3::new(0.0, 0.0, -19600.0),
            drag_force_9748: Vec3::ZERO,
            drag_torque_9760: Vec3::ZERO,
            inertia_8008: Vec3::new(1500.0, 2000.0, 2500.0),
            inv_inertia_8020: Vec3::new(1.0 / 1500.0, 1.0 / 2000.0, 1.0 / 2500.0),
            water_spin_damp_3288: Vec3::ZERO,
            contact_pts_10184: [Vec3::ZERO; MAX_BODY_CONTACTS],
            contact_forces_a_10244: [Vec3::ZERO; MAX_BODY_CONTACTS],
            contact_forces_b_10304: [Vec3::ZERO; MAX_BODY_CONTACTS],
            push_a_10364: [Vec3::ZERO; MAX_BODY_CONTACTS],
            push_b_10424: [Vec3::ZERO; MAX_BODY_CONTACTS],
            driving_7092: [1, 1, 1, 1, 0, 0, 0, 0],
            steered_7124: [1, 1, 0, 0, 0, 0, 0, 0],
            spring_len_7028: [0.4; MAX_WHEELS],
            drive_load_7320: [5000.0; MAX_WHEELS],
            rest_load_7484: [4000.0; MAX_WHEELS],
            spring_rest_8060: [0.35; MAX_WHEELS],
            spring_max_8092: [0.5; MAX_WHEELS],
            stiffness_8124: [20000.0; MAX_WHEELS],
            surface_grip_9840: [0.8; MAX_WHEELS],
            rough_load_9872: [0.02; MAX_WHEELS],
            normal_load_3360: [4900.0; MAX_WHEELS],
            arm_drop_3944: [0.0; MAX_WHEELS],
            hubs_7356: [
                Vec3::new(-0.9, 1.6, 0.6),
                Vec3::new(0.9, 1.6, 0.6),
                Vec3::new(-0.9, -1.6, 0.6),
                Vec3::new(0.9, -1.6, 0.6),
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
            ],
            body_contacts_6212: [Vec3::ZERO; MAX_WHEELS],
            prev_pts_9308: [Vec3::new(0.0, 0.0, -0.4); MAX_WHEELS],
            cur_pts_9404: [Vec3::new(0.0, 0.0, -0.4); MAX_WHEELS],
            cur_wheel_point: [Vec3::new(0.0, 0.0, -0.4); MAX_WHEELS],
            cur_wheel_normal: [Vec3::AXIS_Z; MAX_WHEELS],
            prev_wheel_point: [Vec3::new(0.0, 0.0, -0.4); MAX_WHEELS],
            prev_wheel_normal: [Vec3::AXIS_Z; MAX_WHEELS],
            cur_wheel_touching: [1, 1, 1, 1, 0, 0, 0, 0],
            prev_wheel_touching: [1, 1, 1, 1, 0, 0, 0, 0],
            wheel_mat: [SubStepWheelMaterial {
                has_material: true,
                mat_kind: 13,
                has_water_height: false,
                water_surface_z: 0.0,
                hit_z: 0.0,
                wear_level: 1,
                wear_max_level: 4,
                wear_frac: 0.25,
            }; MAX_WHEELS],
        };
        let mut st = BodySubStepState {
            step_idx_9524: 2,
            elapsed_9504: 0.01,
            braking_6844: 1,
            hit_steer_15368: 0,
            last_hit_step_15372: 0,
            puncture_flag_15492: 0,
            speed_3520: 15.0,
            proj_speed_3524: 15.0,
            fwd_speed_3528: 15.0,
            speed_front_3532: 15.0,
            speed_rear_3536: 15.0,
            accel_mag_3452: 10.0,
            all_airborne_6580: 0,
            any_airborne_6586: 0,
            grip_flags: GripFlagsState::default(),
            vel_64: Vec3::new(5.0, 15.0, 0.0),
            saved_vel_2568: Vec3::new(5.0, 15.0, 0.0),
            lean_vel_220: Vec3::ZERO,
            lean_spin_232: Vec3::ZERO,
            proj_vel_2544: Vec3::new(5.0, 15.0, 0.0),
            vel_dir_2556: Vec3::AXIS_Y,
            fwd_vel_2592: Vec3::new(0.0, 15.0, 0.0),
            eff_grav_3416: Vec3::new(0.0, 0.0, -9.8),
            total_force_3180: Vec3::ZERO,
            tyre_force_3192: Vec3::ZERO,
            zero_3108: Vec3::ZERO,
            water_damp_3216: Vec3::new(10.0, 20.0, 30.0),
            contact_force_3228: Vec3::ZERO,
            total_torque_3264: Vec3::ZERO,
            tyre_torque_3276: Vec3::ZERO,
            contact_torque_3300: Vec3::ZERO,
            mat8868: Mat3x4::IDENTITY,
            mat8916: Mat3x4::IDENTITY,
            mat8964: Mat3x4::IDENTITY,
            mat9700: Mat3x4::IDENTITY,
            vel_9012: Vec3::new(5.0, 15.0, 0.0),
            spin_world_9024: Vec3::ZERO,
            spin_body_9036: Vec3::ZERO,
            omega_body_9048: Vec3::ZERO,
            delta_omega_9060: Vec3::ZERO,
            net_force_9072: Vec3::ZERO,
            net_force_copy_9084: Vec3::ZERO,
            force_9096: Vec3::ZERO,
            force_9108: Vec3::ZERO,
            force_9120: Vec3::ZERO,
            force_9132: Vec3::ZERO,
            net_torque_9144: Vec3::ZERO,
            contact_torque_9156: Vec3::ZERO,
            torque_9168: Vec3::ZERO,
            torque_9180: Vec3::ZERO,
            torque_9192: Vec3::ZERO,
            torque_9204: Vec3::ZERO,
            torque_9216: Vec3::ZERO,
            torque_9228: Vec3::ZERO,
            normal_body_9624: Vec3::AXIS_Z,
            airborne_6564: [0; MAX_WHEELS],
            wheel_slip_6596: [0; MAX_WHEELS],
            locked_6612: [0; MAX_WHEELS],
            punctured_9920: [0; MAX_WHEELS],
            puncture_time_9952: [0.0; MAX_WHEELS],
            hit_impulse_15336: [0; MAX_WHEELS],
            spring_force_8740: [5_000_000.0; MAX_WHEELS],
            travel_9244: [0.2; MAX_WHEELS],
            prev_travel_9276: [0.2; MAX_WHEELS],
            grip_limit_3328: [0.0; MAX_WHEELS],
            wheel_spin_3772: [0.0; MAX_WHEELS],
            drag_scalar_3816: [0.0; MAX_WHEELS],
            speed_6500: [8.0; MAX_WHEELS],
            slope_speed_6532: [15.0; MAX_WHEELS],
            slip_angle_6704: [0.0; MAX_WHEELS],
            slip_sin_6748: [0.0; MAX_WHEELS],
            slip_cos_6780: [1.0; MAX_WHEELS],
            roll_dir_2628: [Vec3::AXIS_Y; MAX_WHEELS],
            wheel_fwd_2724: [Vec3::AXIS_Y; MAX_WHEELS],
            slip_side_2820: [Vec3::AXIS_X; MAX_WHEELS],
            wheel_side_2916: [Vec3::AXIS_X; MAX_WHEELS],
            drag_vec_3848: [Vec3::ZERO; MAX_WHEELS],
            contact_vel_6308: [Vec3::new(5.0, 15.0, 0.0); MAX_WHEELS],
            contact_dir_6404: [Vec3::AXIS_Y; MAX_WHEELS],
            drive_force_8340: [Vec3::ZERO; MAX_WHEELS],
            side_force_8436: [Vec3::ZERO; MAX_WHEELS],
            fwd_force_8532: [Vec3::ZERO; MAX_WHEELS],
            brake_force_8628: [Vec3::ZERO; MAX_WHEELS],
            wheel_pts_9528: [Vec3::ZERO; MAX_WHEELS],
        };
        let vel_before = st.vel_9012;
        let (_, diag) = body_sub_step(&inp, &mut st);
        // Pre-drive tyre force triggered World_CheckPoint and was captured before wheels_drive_forces.
        assert_ne!(diag.tyre_check_mask, 0);
        let flagged_idx = diag.tyre_check_mask.trailing_zeros() as usize;
        assert!(check_point_xy_out_of_box(
            diag.tyre_check_forces[flagged_idx],
            inp.mass_9792 * 1000.0
        ));
        // Wheel_RollDrag puncture writeback on mat_kind == 13.
        assert_eq!(st.puncture_flag_15492, 1);
        assert_eq!(st.punctured_9920[0], 1);
        assert!(st.puncture_time_9952[0] > 0.0);
        // Droop mode (cur_wheel_point.z == -0.4 -> travel 0.6 in (0.5, 1.0)): still resets
        // travel_9244 to spring_max_8092 (0.5) while clearing airborne_6564 to 0.
        assert_eq!(st.airborne_6564[0], 0);
        assert_eq!(st.travel_9244[0], 0.5);
        // frozen_10104 != 0 skips body_integrate so vel_9012 is untouched.
        assert_eq!(st.vel_9012, vel_before);

        // 3. Body_LimitChange -> Body_ResetMotion mid-step zeroes water_damp_3216.
        inp.ground_normal_208 = Vec3::AXIS_Z;
        inp.lateral_scale_674404 = 1.0;
        inp.brake_pedal_10716 = 1.0;
        inp.frozen_10104 = 0;
        inp.drive_force_7316 = 0.0;
        st.step_idx_9524 = 2;
        st.vel_9012 = Vec3::ZERO;
        st.contact_force_3228 = Vec3::ZERO;
        st.water_damp_3216 = Vec3::new(99.0, 88.0, 77.0);
        st.spring_force_8740 = [4900.0; MAX_WHEELS];
        st.braking_6844 = 1;
        let (_, _) = body_sub_step(&inp, &mut st);
        assert_eq!(st.water_damp_3216, Vec3::ZERO);

        // 4. body_next_frame rear single-wheel support cases (airborne_6564[2] vs [3]).
        let mut nf_in = BodyNextFrameInput {
            dt: 0.02,
            wheel_count: 4,
            all_airborne_6580: 0,
            front_air_6581: 1,
            left_air_6582: 0,
            rear_air_6583: 0,
            right_air_6584: 1,
            any_air_6586: 1,
            max_spring_3640: 0.4,
            speed_3520: 10.0,
            mass_9792: 2000.0,
            ground_height_8736: 0.0,
            lift_scale_674458: 1.0,
            ease_base_67445c: 0.5,
            mat16: Mat3x4::IDENTITY,
            mat2304: Mat3x4::IDENTITY,
            axis_x: Vec3::AXIS_X,
            axis_z: Vec3::AXIS_Z,
            ground_normal_208: Vec3::AXIS_Z,
            ground_point_8724: Vec3::ZERO,
            ground_forward_2616: Vec3::AXIS_Y,
            forward_2604: Vec3::AXIS_Y,
            saved_vel_2568: Vec3::new(0.0, 10.0, 0.0),
            total_force_3180: Vec3::ZERO,
            tyre_force_3192: Vec3::ZERO,
            gravity_3392: Vec3::new(0.0, 0.0, -9.8),
            airborne_6564: [1, 1, 0, 1, 0, 0, 0, 0],
            spring_len_7028: [0.4; MAX_WHEELS],
            spring_rest_8060: [0.35; MAX_WHEELS],
            wheel_comp_3608: [0.3; MAX_WHEELS],
            hubs_7356: inp.hubs_7356,
            wheel_normals: [Vec3::AXIS_Z; MAX_WHEELS],
        };
        let nf_rl = body_next_frame(&nf_in);
        assert!(nf_rl.out_frame.m[9].is_finite() && nf_rl.out_frame.m[11].is_finite());

        nf_in.left_air_6582 = 1;
        nf_in.right_air_6584 = 0;
        nf_in.airborne_6564 = [1, 1, 1, 0, 0, 0, 0, 0];
        let nf_rr = body_next_frame(&nf_in);
        assert!(nf_rr.out_frame.m[9].is_finite() && nf_rr.out_frame.m[11].is_finite());

        // 5. f32/f64 rounding parity for fr_20 (heading projection) and hub_world in body_sub_step:
        // verify bit-exact roll_dir_2628[2].z (non-steered rear wheel) matches retail f32 narrowing.
        inp.ground_normal_208 = Vec3::new(0.031_415_9, -0.027_182_8, 0.999_136_6);
        inp.cur_wheel_normal = [inp.ground_normal_208; MAX_WHEELS];
        inp.prev_wheel_normal = [inp.ground_normal_208; MAX_WHEELS];
        st.mat8868 = Mat3x4 {
            m: [
                0.866_025_4,
                0.499_999_9,
                0.012_345_6,
                -0.499_912_3,
                0.865_987_6,
                -0.018_765_4,
                -0.020_123_4,
                0.010_234_5,
                0.999_745_1,
                123.456_7,
                -456.789_1,
                12.345_6,
            ],
        };
        st.mat8964 = st.mat8868.inverse();
        st.step_idx_9524 = 2;
        st.vel_9012 = Vec3::new(-8.54, 0.57, 0.06);
        st.omega_body_9048 = Vec3::new(0.01, 0.057, 0.54);
        st.spin_body_9036 = st.omega_body_9048.mul_components(inp.inertia_8008);
        st.spin_world_9024 = st.spin_body_9036.transform_dir(&st.mat8868);
        let gn = inp.ground_normal_208;
        let m = &st.mat8868.m;
        let ux = f64::from((inp.axis_y.z * m[6] + inp.axis_y.y * m[3]) + inp.axis_y.x * m[0]);
        let uy = f64::from((inp.axis_y.z * m[7] + inp.axis_y.y * m[4]) + inp.axis_y.x * m[1]);
        let uz = f64::from((inp.axis_y.z * m[8] + inp.axis_y.y * m[5]) + inp.axis_y.x * m[2]);
        let c0 = (uy * f64::from(gn.z) - uz * f64::from(gn.y)) as f32;
        let c1 = (uz * f64::from(gn.x) - ux * f64::from(gn.z)) as f32;
        let cz = ux * f64::from(gn.y) - uy * f64::from(gn.x);
        let mut expected_fr20 = Vec3::new(
            (cz * f64::from(gn.y) - f64::from(c1 * gn.z)) as f32,
            (f64::from(c0 * gn.z) - cz * f64::from(gn.x)) as f32,
            c1 * gn.x - c0 * gn.y,
        );
        expected_fr20.normalize_in_place();
        let _ = body_sub_step(&inp, &mut st);
        assert_eq!(st.roll_dir_2628[2].z.to_bits(), expected_fr20.z.to_bits());
        assert!(st.wheel_pts_9528[0].x.is_finite() && st.omega_body_9048.y.is_finite());
    }
}
