//! Pure-Rust autonomous moving-item flight, step, contact-fraction, knock-over,
//! carried-frame, and settle kinematics.
//!
//! 1:1 original parity for `src/truck/moving_items.cpp`
//! with zero OS, scene-graph, vtable, or FFI dependencies.

use openkor_math::{Mat3x4, Vec3, safe_acos, safe_sqrt};

use crate::moving_bodies::MAX_BODY_FIRST_POINTS;
use crate::object_ids::{matrix_from_pose, matrix_to_angles, vec3_out_of_box};
use crate::{arr3, ge_or_unordered, le_or_unordered, v3};

const EPS_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
const EPS_0_001: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
const EPS_1E_6: f64 = f64::from_bits(0x3eb0_c6f7_a0b5_ed8d); // 1e-6
const EPS_1E_5: f64 = f64::from_bits(0x3ee4_f8b5_88e3_68f1); // 1e-5
const PI_IEEE: f64 = f64::from_bits(0x4009_21fb_5444_2d18);
const TWO_PI_IEEE: f64 = f64::from_bits(0x4019_21fb_5444_2d18);
const NEG_PI_IEEE: f64 = f64::from_bits(0xc009_21fb_5444_2d18);

// ---------------------------------------------------------------------------
// SceneObj_Relative & Points_BelowPlane

/// Computes `offset = a.pos - b.pos` and relative Euler angles of `a * m`
/// (`SceneObj_Relative`).
#[must_use]
pub fn scene_obj_relative(a: &Mat3x4, b: &Mat3x4, m: &Mat3x4) -> ([f32; 3], [f32; 3]) {
    let offset = [
        (f64::from(a.m[9]) - f64::from(b.m[9])) as f32,
        (f64::from(a.m[10]) - f64::from(b.m[10])) as f32,
        (f64::from(a.m[11]) - f64::from(b.m[11])) as f32,
    ];
    let mut r = a.mul_mat(m);
    r.m[9] = 0.0;
    r.m[10] = 0.0;
    r.m[11] = 0.0;
    let dec = matrix_to_angles(&r);
    // Matrix_Decompose6F(..., angles + 2, angles, angles + 1); angles[0] = -angles[0]
    let a0 = (-(f64::from(dec[4] as f32))) as f32;
    let a1 = dec[5] as f32;
    let a2 = dec[3] as f32;
    (offset, [a0, a1, a2])
}

/// Output of [`points_below_plane`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointsBelowPlaneOutput {
    pub hits: i32,
    pub lowest: f32,
    pub flags: [i32; MAX_BODY_FIRST_POINTS],
    pub dists: [f32; MAX_BODY_FIRST_POINTS],
}

/// Counts how many points (up to 20, transformed by `mat`) lie below plane `(p, n)`
/// by threshold `0.001` (`Points_BelowPlane`). Unused slots `[len..20]` are filled
/// with `flags = 0` and `dists = 1.0`.
#[must_use]
pub fn points_below_plane(
    pts: &[[f32; 3]],
    mat: &Mat3x4,
    p: [f32; 3],
    n: [f32; 3],
) -> PointsBelowPlaneOutput {
    let m = &mat.m;
    let count = pts.len().min(MAX_BODY_FIRST_POINTS);
    let mut flags = [0_i32; MAX_BODY_FIRST_POINTS];
    let mut dists = [1.0_f32; MAX_BODY_FIRST_POINTS];
    let mut lowest = 1.0_f32;
    let mut hits = 0_i32;

    for i in 0..count {
        let q = pts[i];
        let ox = (f64::from(q[1]) * f64::from(m[3])
            + f64::from(q[0]) * f64::from(m[0])
            + f64::from(q[2]) * f64::from(m[6])
            + f64::from(m[9])) as f32;
        let oy = (f64::from(q[2]) * f64::from(m[7])
            + f64::from(q[1]) * f64::from(m[4])
            + f64::from(q[0]) * f64::from(m[1])
            + f64::from(m[10])) as f32;
        let oz = (f64::from(m[8]) * f64::from(q[2])
            + f64::from(q[0]) * f64::from(m[2])
            + f64::from(m[5]) * f64::from(q[1])
            + f64::from(m[11])) as f32;

        flags[i] = 0;
        let d = (f64::from(ox) - f64::from(p[0])) * f64::from(n[0])
            + (f64::from(oz) - f64::from(p[2])) * f64::from(n[2])
            + (f64::from(oy) - f64::from(p[1])) * f64::from(n[1]);
        dists[i] = d as f32;
        if d < f64::from(lowest) {
            lowest = d as f32;
        }
        if d < EPS_0_001 {
            if d < f64::from(lowest) {
                lowest = d as f32;
            }
            hits += 1;
            flags[i] = 1;
            dists[i] = d as f32;
        }
    }

    PointsBelowPlaneOutput {
        hits,
        lowest,
        flags,
        dists,
    }
}

// ---------------------------------------------------------------------------
// Item_FlightSpeeds & Item_EndLeg

/// Output of [`item_flight_speeds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItemFlightSpeedsOutput {
    pub frame_move: [f32; 3], // v3148
    pub frame_spin: [f32; 3], // v3160
    pub spin_len: f32,        // f1444
}

/// Computes flight step spin (`v3160`, `f1444`) and linear move (`v3148`), projecting
/// thrown items onto surface normal `q912_normal` when moving into it
/// (`Item_FlightSpeeds` /).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn item_flight_speeds(
    on_rail: bool,
    step_dt: f32,
    rem_dt: f32,
    vel: [f32; 3],
    local_spin: [f32; 3],
    cur_frame_move: [f32; 3],
    flags_1436: i32,
    flags_892: i32,
    q912_normal: [f32; 3],
) -> ItemFlightSpeedsOutput {
    const THRESH_0_05: f64 = f64::from_bits(0x3fa9_9999_9999_999a); // 0.05
    const PUSH_0_05F: f32 = f32::from_bits(0x3d4c_cccd); // 0.05f

    let t = if on_rail { rem_dt } else { step_dt };
    let w = [
        (f64::from(t) * f64::from(local_spin[0])) as f32,
        (f64::from(t) * f64::from(local_spin[1])) as f32,
        (f64::from(t) * f64::from(local_spin[2])) as f32,
    ];
    let spin_len = v3(w).length() as f32;

    let frame_move = if (flags_1436 & 128) != 0 && flags_892 != 0 {
        let v = v3(cur_frame_move);
        let l = v.length();
        let n = q912_normal;
        let dn = f64::from(v.z) * f64::from(n[2])
            + f64::from(v.y) * f64::from(n[1])
            + f64::from(v.x) * f64::from(n[0]);
        if le_or_unordered(l * THRESH_0_05, dn) {
            cur_frame_move
        } else {
            let a = l * f64::from(n[0]);
            let b = (l * f64::from(n[1])) as f32;
            let c = (l * f64::from(n[2])) as f32;
            let q = [
                (a * f64::from(PUSH_0_05F)) as f32,
                (f64::from(b) * f64::from(PUSH_0_05F)) as f32,
                (f64::from(c) * f64::from(PUSH_0_05F)) as f32,
            ];
            let w1 = Vec3::new(
                (f64::from(v.z) * f64::from(n[1]) - f64::from(n[2]) * f64::from(v.y)) as f32,
                (f64::from(n[2]) * f64::from(v.x) - f64::from(v.z) * f64::from(n[0])) as f32,
                (f64::from(n[0]) * f64::from(v.y) - f64::from(v.x) * f64::from(n[1])) as f32,
            );
            let w2 = Vec3::new(
                (f64::from(w1.y) * f64::from(n[2]) - f64::from(w1.z) * f64::from(n[1])) as f32,
                (f64::from(w1.z) * f64::from(n[0]) - f64::from(w1.x) * f64::from(n[2])) as f32,
                (f64::from(w1.x) * f64::from(n[1]) - f64::from(w1.y) * f64::from(n[0])) as f32,
            );
            [
                (f64::from(w2.x) + f64::from(q[0])) as f32,
                (f64::from(w2.y) + f64::from(q[1])) as f32,
                (f64::from(w2.z) + f64::from(q[2])) as f32,
            ]
        }
    } else {
        [
            (f64::from(t) * f64::from(vel[0])) as f32,
            (f64::from(t) * f64::from(vel[1])) as f32,
            (f64::from(t) * f64::from(vel[2])) as f32,
        ]
    };

    ItemFlightSpeedsOutput {
        frame_move,
        frame_spin: w,
        spin_len,
    }
}

/// Output of [`item_end_leg`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItemEndLegOutput {
    pub mat596: Mat3x4,
    pub local_spin: [f32; 3], // v428
    pub world_spin: [f32; 3], // v440
}

/// Inverts `mat500` -> `mat596`, converts `world_spin` to `local_spin`, applies
/// retail `f64` length softening (`> 35.0` -> `20.0`, `> 5.0` -> `(L - 5) * 0.5 + 5`),
/// and rotates softened spin back to `world_spin` (`Item_EndLeg` /).
#[must_use]
pub fn item_end_leg(mat500: &Mat3x4, world_spin: [f32; 3], inertia: [f32; 3]) -> ItemEndLegOutput {
    const HI_35: f32 = f32::from_bits(0x420c_0000); // 35.0
    const CAP_20: f32 = f32::from_bits(0x41a0_0000); // 20.0
    const LO_5: f32 = f32::from_bits(0x40a0_0000); // 5.0
    const HALF: f32 = 0.5;

    let mat596 = mat500.inverse();
    let i = &mat596.m;
    let w = world_spin;
    let v = Vec3::new(
        (f64::from(i[6]) * f64::from(w[2])
            + f64::from(i[3]) * f64::from(w[1])
            + f64::from(i[0]) * f64::from(w[0])) as f32,
        (f64::from(i[1]) * f64::from(w[0])
            + f64::from(i[7]) * f64::from(w[2])
            + f64::from(i[4]) * f64::from(w[1])) as f32,
        (f64::from(i[2]) * f64::from(w[0])
            + f64::from(i[8]) * f64::from(w[2])
            + f64::from(i[5]) * f64::from(w[1])) as f32,
    );
    let mut q = v.div_components(v3(inertia));
    let len = q.length();
    let mut softened = true;
    if len > f64::from(HI_35) {
        let k = f64::from(CAP_20) / len;
        q = Vec3::new(
            (k * f64::from(q.x)) as f32,
            (k * f64::from(q.y)) as f32,
            (k * f64::from(q.z)) as f32,
        );
    } else if len > f64::from(LO_5) {
        let m = (len - f64::from(LO_5)) * f64::from(HALF) + f64::from(LO_5);
        let mx = (m * f64::from(q.x)) as f32;
        let my = (m * f64::from(q.y)) as f32;
        let mz = m * f64::from(q.z);
        q = Vec3::new(
            (f64::from(mx) / len) as f32,
            (f64::from(my) / len) as f32,
            (mz / len) as f32,
        );
    } else {
        softened = false;
    }

    let out_world_spin = if softened {
        arr3(q.mul_components(v3(inertia)).transform_dir(mat500))
    } else {
        world_spin
    };

    ItemEndLegOutput {
        mat596,
        local_spin: arr3(q),
        world_spin: out_world_spin,
    }
}

// ---------------------------------------------------------------------------
// Item_MoveFraction & Sh2_Record / Sh2_RecordSphere

/// Output of [`item_move_fraction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveFractionOutput {
    /// `1` normal hit, `2` tiny-length hit (`scale = 0`).
    pub status: i32,
    pub new_scale: f32,
    pub dist: f32,
}

/// Computes post-query distance over hit plane and shrunk move scale
/// (`Item_MoveFraction`). Preserves `f32` division `(l2 / l1) as f64`.
#[must_use]
pub fn item_move_fraction(
    p: [f32; 3],
    q: [f32; 3],
    hit_point: [f32; 3],
    hit_normal: [f32; 3],
    scale: f32,
) -> MoveFractionOutput {
    let dx = q[0] - p[0];
    let dy = q[1] - p[1];
    let dz = f64::from(q[2]) - f64::from(p[2]);
    let ax = hit_point[0] - p[0];
    let ay = hit_point[1] - p[1];
    let az = hit_point[2] - p[2];

    let dist = ((f64::from(hit_point[2]) - f64::from(q[2])) * f64::from(hit_normal[2])
        + (f64::from(hit_point[1]) - f64::from(q[1])) * f64::from(hit_normal[1])
        + (f64::from(hit_point[0]) - f64::from(q[0])) * f64::from(hit_normal[0]))
        as f32;
    let l1 = (f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy) + dz * dz) as f32;
    let l2 = (f64::from(ax) * f64::from(ax)
        + f64::from(ay) * f64::from(ay)
        + f64::from(az) * f64::from(az)) as f32;

    if f64::from(l2) < EPS_1E_6 || f64::from(l1) < EPS_1E_6 {
        return MoveFractionOutput {
            status: 2,
            new_scale: 0.0,
            dist,
        };
    }

    let mut r = f64::from(l2 / l1);
    if r > 1.0 {
        r = 1.0;
    }
    let new_scale = (safe_sqrt(r) * f64::from(scale)) as f32;
    MoveFractionOutput {
        status: 1,
        new_scale,
        dist,
    }
}

/// Output of unified [`record_contact`] (`Sh2_Record` / `Sh2_RecordSphere`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecordContactOutput {
    pub recorded: bool,
    pub flag: i32,
    pub share: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub depth: f32,
}

/// Unified contact-slot recorder for `Sh2_Record` (`is_sphere = false, sign = 1, rad = 0`)
/// and `Sh2_RecordSphere` (`is_sphere = true`).
///
/// Even on a miss (`recorded == false`), returns `flag = 0`, `share = 1.0` so the
/// caller writes `cs->flags[n] = 0; cs->shares[n].f = 1.0f` without incrementing `count`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn record_contact(
    hit: i32,
    is_sphere: bool,
    sign: i32,
    rad: f32,
    from: [f32; 3],
    to: [f32; 3],
    hit_point: [f32; 3],
    hit_normal: [f32; 3],
    query_end: [f32; 3],
) -> RecordContactOutput {
    let flag = if is_sphere { (hit & 1) * sign } else { hit & 1 };
    if flag == 0 {
        return RecordContactOutput {
            recorded: false,
            flag: 0,
            share: 1.0,
            point: [0.0; 3],
            normal: [0.0; 3],
            depth: 0.0,
        };
    }

    let h = hit_point;
    let nr = hit_normal;
    let e = query_end;

    let q = if is_sphere {
        let sx = f64::from(nr[0]) * f64::from(rad);
        let sy = (f64::from(nr[1]) * f64::from(rad)) as f32;
        let sz = (f64::from(nr[2]) * f64::from(rad)) as f32;
        [
            (f64::from(h[0]) + sx) as f32,
            (f64::from(sy) + f64::from(h[1])) as f32,
            (f64::from(sz) + f64::from(h[2])) as f32,
        ]
    } else {
        h
    };

    let ex = (f64::from(e[0]) - f64::from(from[0])) as f32;
    let ey = (f64::from(e[1]) - f64::from(from[1])) as f32;
    let ez = f64::from(e[2]) - f64::from(from[2]);
    let hx = (f64::from(q[0]) - f64::from(from[0])) as f32;
    let hy = (f64::from(q[1]) - f64::from(from[1])) as f32;
    let hz = (f64::from(q[2]) - f64::from(from[2])) as f32;
    let dx = f64::from(q[0]) - f64::from(to[0]);
    let dy = f64::from(q[1]) - f64::from(to[1]);
    let dz = f64::from(q[2]) - f64::from(to[2]);
    let depth = (dy * f64::from(nr[1]) + dz * f64::from(nr[2]) + dx * f64::from(nr[0])) as f32;

    let l1 = (f64::from(ex) * f64::from(ex) + f64::from(ey) * f64::from(ey) + ez * ez) as f32;
    let l2 = (f64::from(hx) * f64::from(hx)
        + f64::from(hy) * f64::from(hy)
        + f64::from(hz) * f64::from(hz)) as f32;

    let mut share = 0.0_f32;
    if le_or_unordered(l2, l1) && ge_or_unordered(f64::from(l1), EPS_1E_5) {
        let mut r = f64::from(l2) / f64::from(l1);
        if r > 1.0 {
            r = 1.0;
        }
        share = safe_sqrt(r) as f32;
        if is_sphere && depth < 0.0 {
            share = -share;
        }
    }

    RecordContactOutput {
        recorded: true,
        flag,
        share,
        point: h,
        normal: [-nr[0], -nr[1], -nr[2]],
        depth,
    }
}

// ---------------------------------------------------------------------------
// MovingItem_Settle

/// Branch selected by [`moving_item_settle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemSettleBranch {
    /// `!(b1196 & 8)` -> `vcall 35(i800, mat500)`.
    PlaceCurrent,
    /// Grounded and nearly still -> `vcall 35(savedRoom, mat548)` + optional sleep check.
    RestPose,
    /// Active motion -> optional velocity/spin decay via `vcall 36`/`37`, then `vcall 35(i800, mat500)`.
    ActiveStep,
}

/// Output of [`moving_item_settle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingItemSettleOutput {
    pub branch: ItemSettleBranch,
    pub damp_vel: bool,
    pub new_vel: [f32; 3],
    pub damp_spin: bool,
    pub new_spin: [f32; 3],
}

/// Computes item settle branch and slow-velocity/spin `0.97^(2*dt)` decay
/// (`MovingItem_Settle` /).
#[must_use]
pub fn moving_item_settle(
    vel: [f32; 3],
    spin: [f32; 3],
    flags_1196: u32,
    flags_892: i32,
    q912_normal_z: f32,
    frame_dt: f64,
) -> MovingItemSettleOutput {
    const STILL_SQ: f64 = f64::from_bits(0x3f9e_b851_eb85_1eb8); // 0.03
    const FLAT_NZ: f64 = f64::from_bits(0x3fef_5c28_f5c2_8f5c); // 0.98
    const SPIN_SQ: f64 = f64::from_bits(0x3fd0_0000_0000_0000); // 0.25

    let v2 = ((f64::from(vel[2]) * f64::from(vel[2]) + f64::from(vel[1]) * f64::from(vel[1]))
        + f64::from(vel[0]) * f64::from(vel[0])) as f32;
    let w2 = ((f64::from(spin[2]) * f64::from(spin[2]) + f64::from(spin[1]) * f64::from(spin[1]))
        + f64::from(spin[0]) * f64::from(spin[0])) as f32;

    if (flags_1196 & 8) == 0 {
        return MovingItemSettleOutput {
            branch: ItemSettleBranch::PlaceCurrent,
            damp_vel: false,
            new_vel: vel,
            damp_spin: false,
            new_spin: spin,
        };
    }

    if flags_892 != 0
        && le_or_unordered(f64::from(v2), STILL_SQ)
        && le_or_unordered(f64::from(w2), STILL_SQ)
    {
        return MovingItemSettleOutput {
            branch: ItemSettleBranch::RestPose,
            damp_vel: false,
            new_vel: vel,
            damp_spin: false,
            new_spin: spin,
        };
    }

    let mut damp_vel = false;
    let mut new_vel = vel;
    let mut damp_spin = false;
    let mut new_spin = spin;
    if flags_892 != 0 && f64::from(q912_normal_z) > FLAT_NZ {
        let p = 0.97_f64.powf(frame_dt * 2.0) as f32;
        if v2 < 1.0 {
            damp_vel = true;
            new_vel = arr3(v3(vel).scale(p));
        }
        if f64::from(w2) < SPIN_SQ {
            damp_spin = true;
            new_spin = arr3(v3(spin).scale(p));
        }
    }

    MovingItemSettleOutput {
        branch: ItemSettleBranch::ActiveStep,
        damp_vel,
        new_vel,
        damp_spin,
        new_spin,
    }
}

// ---------------------------------------------------------------------------
// MovingItem_Step pure stages (..)

/// Output of [`moving_item_step_pose`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepPoseOutput {
    pub mat1792: Mat3x4,
    pub damp: f32,
    pub new_f1452: f32,
    pub new_v3148: [f32; 3],
    pub new_v3160: [f32; 3],
}

/// Stage 1 of `MovingItem_Step`: computes damping factor `1 - k`, scales `f1452`,
/// integrates `mat1792` via either the rail (`i1676 != 0`) or relative-pose path,
/// and returns the writebacks for `v3148`/`v3160` (`i1444` is restored
/// to its pre-step value in both paths).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn moving_item_step_pose(
    on_rail: bool,
    k: f32,
    f1452: f32,
    v3148: [f32; 3],
    v3160: [f32; 3],
    mat1888: &Mat3x4,
    mat1696: &Mat3x4,
    mat548: &Mat3x4,
    mat644: &Mat3x4,
) -> StepPoseOutput {
    let damp = 1.0_f32 - k;
    let new_f1452 = (f64::from(damp) * f64::from(f1452)) as f32;

    if on_rail {
        let spin_len = v3(v3160).length() as f32;
        let t_mat = Mat3x4::translation(Vec3::new(k * v3148[0], k * v3148[1], k * v3148[2]));
        let ang = k * spin_len;
        let r_mat = Mat3x4::look_at(Vec3::ZERO, v3(v3160), ang);
        let mat1792 = r_mat.mul_mat(mat1888).mul_mat(&t_mat);
        StepPoseOutput {
            mat1792,
            damp,
            new_f1452,
            new_v3148: v3148,
            new_v3160: v3160,
        }
    } else {
        let (rel_off, rel_ang) = scene_obj_relative(mat1696, mat548, mat644);
        let ang_len = v3(rel_ang).length() as f32;
        let t_mat = Mat3x4::translation(Vec3::new(rel_off[0] * k, rel_off[1] * k, rel_off[2] * k));
        let ang = ang_len * k;
        let r_mat = Mat3x4::look_at(Vec3::ZERO, v3(rel_ang), ang);
        let mat1792 = r_mat.mul_mat(mat548).mul_mat(&t_mat);
        StepPoseOutput {
            mat1792,
            damp,
            new_f1452,
            new_v3148: rel_off,
            new_v3160: rel_ang,
        }
    }
}

/// Output of [`moving_item_step_ground_pushout`] including retail diagnostic fields
/// when the pushed position exceeds `[-10000, 10000]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepGroundPushoutOutput {
    pub new_pos: [f32; 3],
    pub out_of_box: bool,
    pub push: f32,
    pub dot_d: f64,
    pub q_val: f32,
    pub dir: [f32; 3],
    pub proj_v: [f32; 3],
    pub inv_proj_len: f64,
}

/// Stage 2 of `MovingItem_Step`: projects push-out vector along the ground slope
/// (`moving_items.cpp:2577-2635`), preserving exact `f32` `d`/`c1..c3` arithmetic
/// and `World_Fatal` diagnostic fields when out of box (`10000.0`).
#[must_use]
pub fn moving_item_step_ground_pushout(
    lowest: f32,
    on_rail: bool,
    contact_nrm: [f32; 3],
    ground_nrm: [f32; 3],
    pos: [f32; 3],
) -> StepGroundPushoutOutput {
    const NEG_0_7: f64 = f64::from_bits(0xbfe6_6666_6666_6666); // -0.7

    let mut push = if on_rail {
        (EPS_0_001 - f64::from(lowest)) as f32
    } else {
        (EPS_0_01 - f64::from(lowest)) as f32
    };
    let mut dir = contact_nrm;
    let gn = ground_nrm;

    // Retail computes `d` and `c1..c3` in f32 before widening to f64.
    let d = f64::from((dir[0] * gn[0] + dir[1] * gn[1]) + dir[2] * gn[2]);
    let c1 = f64::from(dir[2] * gn[1] - dir[1] * gn[2]);
    let c2 = f64::from(dir[0] * gn[2] - dir[2] * gn[0]);
    let c3 = f64::from(dir[1] * gn[0] - dir[0] * gn[1]);
    let proj_v = [
        (c2 * f64::from(gn[2]) - c3 * f64::from(gn[1])) as f32,
        (c3 * f64::from(gn[0]) - c1 * f64::from(gn[2])) as f32,
        (c1 * f64::from(gn[1]) - c2 * f64::from(gn[0])) as f32,
    ];

    let mut q_val = push;
    if d < NEG_0_7 {
        push = 0.0;
    } else if d < 0.0 {
        let r = 1.0_f64 / v3(proj_v).length();
        dir = [
            (f64::from(proj_v[0]) * r) as f32,
            (f64::from(proj_v[1]) * r) as f32,
            (f64::from(proj_v[2]) * r) as f32,
        ];
        let q = r * f64::from(push);
        q_val = q as f32;
        push = q as f32;
        if q > 0.5 {
            push = 0.5;
        }
    }

    let delta = Vec3::new(dir[0] * push, dir[1] * push, dir[2] * push);
    let new_pos = arr3(v3(pos) + delta);
    let out_of_box = vec3_out_of_box(new_pos, 10000.0);
    let inv_proj_len = if out_of_box {
        1.0_f64 / v3(proj_v).length()
    } else {
        0.0
    };

    StepGroundPushoutOutput {
        new_pos,
        out_of_box,
        push,
        dot_d: d,
        q_val,
        dir,
        proj_v,
        inv_proj_len,
    }
}

/// Stage 4 of `MovingItem_Step`: computes contact-point approach velocity `V(104)`
/// (preserving unnormalized `r = point52 - mat3172.pos`) and evaluates the 6-way
/// gate deciding `MovingItem_Contact` vs `MovingItem_PointBounce`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn moving_item_step_contact_gate(
    mat3172: &Mat3x4,
    vel: [f32; 3],
    local_spin: [f32; 3],
    contact_pt: [f32; 3],
    contact_nrm_z: f32,
    fl: i32,
    dw1672: u32,
    game_time: f64,
    last_contact_time: f32,
    thrown_1420: i32,
) -> bool {
    const FLAT_NZ: f64 = f64::from_bits(0x3fe3_3333_3333_3333); // 0.6

    let m = &mat3172.m;
    let rx = contact_pt[0] - m[9];
    let ry = contact_pt[1] - m[10];
    let rz = contact_pt[2] - m[11];

    let a = f64::from((m[3] * local_spin[1] + m[6] * local_spin[2]) + local_spin[0] * m[0]);
    let b = f64::from((m[4] * local_spin[1] + m[7] * local_spin[2]) + m[1] * local_spin[0]);
    let c = f64::from((m[5] * local_spin[1] + m[8] * local_spin[2]) + m[2] * local_spin[0]);

    let cx = (f64::from(rz) * b - f64::from(ry) * c) as f32;
    let cy = (c * f64::from(rx) - f64::from(rz) * a) as f32;
    let cz = a * f64::from(ry) - b * f64::from(rx);

    let vx = cx + vel[0];
    let vy = cy + vel[1];
    let vz = cz + f64::from(vel[2]);
    let approach = ((f64::from(vx * rx) + vz * f64::from(rz)) + f64::from(vy * ry)) as f32;

    (fl & 8) == 0
        && (dw1672 & 0x0400_0000) == 0
        && ge_or_unordered(game_time - f64::from(last_contact_time), 1.0)
        && ge_or_unordered(f64::from(contact_nrm_z), FLAT_NZ)
        && thrown_1420 == 0
        && approach <= 0.0
}

/// Output of [`moving_item_step_history_unwind`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepHistoryUnwindOutput {
    pub apply: bool,
    pub new_spin: [f32; 3],
    pub new_vel: [f32; 3],
}

/// Stage 5 of `MovingItem_Step`: unwinds small spin reversals between history point
/// `pa` (`q2104[i].point52`) and `pb` (`q2104[n].point52`) (`moving_items.cpp:2766-2816`).
#[must_use]
pub fn moving_item_step_history_unwind(
    pa: [f32; 3],
    pb: [f32; 3],
    vv: [f32; 3],
    pp: [f32; 3],
    vel: [f32; 3],
    local_spin: [f32; 3],
) -> StepHistoryUnwindOutput {
    const EPS_SPIN: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
    const PUSH_0_1F: f32 = f32::from_bits(0x3dcc_cccd); // 0.1f

    let diff = Vec3::new(pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]);
    let n52 = diff.normalized();
    let v24 = (f64::from(n52.y * vv[2] - n52.z * vv[1])) as f32;
    let v28 = (f64::from(n52.z * vv[0] - n52.x * vv[2])) as f32;
    let v32 = (f64::from(n52.x * vv[1] - n52.y * vv[0])) as f32;

    let e1 = f64::from((local_spin[2] * v32 + local_spin[1] * v28) + local_spin[0] * v24);
    let e2 = f64::from((pp[2] * v32 + pp[1] * v28) + v24 * pp[0]);

    if ge_or_unordered(e2 * e1, 0.0) || ge_or_unordered(e1.abs(), EPS_SPIN) {
        return StepHistoryUnwindOutput {
            apply: false,
            new_spin: local_spin,
            new_vel: vel,
        };
    }

    let q1 = f64::from(v28 * local_spin[2] - v32 * local_spin[1]);
    let q2 = f64::from(v32 * local_spin[0] - v24 * local_spin[2]);
    let q3 = f64::from(v24 * local_spin[1] - v28 * local_spin[0]);
    let new_spin = [
        (f64::from(v32) * q2 - f64::from(v28) * q3) as f32,
        (q3 * f64::from(v24) - f64::from(v32) * q1) as f32,
        (f64::from(v28) * q1 - q2 * f64::from(v24)) as f32,
    ];

    let a0 = f64::from(vv[0] * PUSH_0_1F);
    let v84 = vv[1] * PUSH_0_1F;
    let v88 = vv[2] * PUSH_0_1F;
    let r1 = f64::from(vel[2] * vv[1] - vv[2] * vel[1]);
    let r2 = f64::from(vv[2] * vel[0] - vv[0] * vel[2]);
    let r3 = f64::from(vv[0] * vel[1] - vel[0] * vv[1]);
    let t12 = (r2 * f64::from(vv[2]) - r3 * f64::from(vv[1])) as f32;
    let t16 = (r3 * f64::from(vv[0]) - r1 * f64::from(vv[2])) as f32;
    let t20 = (r1 * f64::from(vv[1]) - r2 * f64::from(vv[0])) as f32;
    let new_vel = [(f64::from(t12) + a0) as f32, v84 + t16, v88 + t20];

    StepHistoryUnwindOutput {
        apply: true,
        new_spin,
        new_vel,
    }
}

// ---------------------------------------------------------------------------
// MovingItem_PointBounce friction split & MovingItem_BodyContact motion frame

/// Post-`Body_MovingPointImpulse` normal/tangent friction velocity split with configurable
/// Coulomb friction coefficient `mu` (Deviation DEV-052: `mu = 0.35` for vertical walls).
#[must_use]
pub fn point_bounce_friction_mu(
    old_vel: [f32; 3],
    post_vel: [f32; 3],
    nb: [f32; 3],
    mass: f32,
    mu: f64,
) -> [f32; 3] {
    let d0 = f64::from(post_vel[0] - old_vel[0]);
    let d1 = f64::from(post_vel[1] - old_vel[1]);
    let d2 = f64::from(post_vel[2] - old_vel[2]);
    let e = ((d2 * f64::from(nb[2]) + f64::from(nb[0]) * d0) + d1 * f64::from(nb[1])).abs()
        * f64::from(mass);
    let loss = ((e * mu) / f64::from(mass)) as f32;
    let v40 = (nb[2] * post_vel[2] + nb[0] * post_vel[0]) + nb[1] * post_vel[1];

    let c1 = f64::from(post_vel[2] * nb[1] - post_vel[1] * nb[2]);
    let c2 = f64::from(post_vel[0] * nb[2] - post_vel[2] * nb[0]);
    let c3 = f64::from(post_vel[1] * nb[0] - post_vel[0] * nb[1]);
    let tan = Vec3::new(
        (c2 * f64::from(nb[2]) - c3 * f64::from(nb[1])) as f32,
        (c3 * f64::from(nb[0]) - c1 * f64::from(nb[2])) as f32,
        (c1 * f64::from(nb[1]) - c2 * f64::from(nb[0])) as f32,
    );

    let mut tang_spd = (tan.length() - f64::from(loss)) as f32;
    if tang_spd < 0.0 {
        tang_spd = 0.0;
    }
    let tan_dir = tan.normalized();
    let x = f64::from(tan_dir.x * tang_spd);
    let v96 = tan_dir.y * tang_spd;
    let v100 = tan_dir.z * tang_spd;
    let nx = f64::from(v40 * nb[0]);
    let v108 = v40 * nb[1];
    let v112 = v40 * nb[2];
    [(nx + x) as f32, v96 + v108, v100 + v112]
}

/// Post-`Body_MovingPointImpulse` normal/tangent friction velocity split
/// (`MovingItem_PointBounce`, `moving_items.cpp:2855-2885`).
///
/// IEEE-754 `e * 2.0` is bit-identical to `e + e` for every `f64` value.
#[must_use]
pub fn point_bounce_friction(
    old_vel: [f32; 3],
    post_vel: [f32; 3],
    nb: [f32; 3],
    mass: f32,
) -> [f32; 3] {
    point_bounce_friction_mu(old_vel, post_vel, nb, mass, 2.0)
}

/// Computes `b->mat3172` for `MovingItem_BodyContact` when `fl & 0x8000000` is set
/// (`moving_items.cpp:2918-2936`).
#[must_use]
pub fn body_contact_motion_frame(contact_mat: &Mat3x4, body_mat1: &Mat3x4, k: f32) -> Mat3x4 {
    let dec = matrix_to_angles(contact_mat);
    let pos = Vec3::new(dec[0] as f32, dec[1] as f32, dec[2] as f32).scale(k);
    let spin = Vec3::new(-(dec[4] as f32), dec[5] as f32, dec[3] as f32).scale(k);
    let t_mat = Mat3x4::translation(pos);
    let len = spin.length() as f32;
    let r_mat = Mat3x4::look_at(Vec3::ZERO, spin, len);
    r_mat.mul_mat(body_mat1).mul_mat(&t_mat)
}

// ---------------------------------------------------------------------------
// MovingItem_Frame carried easing + timeout drag

/// One carrier neighbour slot for [`moving_item_frame_carried`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CarrierSlot {
    pub active: bool,
    pub speed_3460: f32,
    pub radius_3272: f32,
    pub dist_sq: f32,
}

/// Inputs to [`moving_item_frame_carried`].
#[derive(Debug, Clone, Copy)]
pub struct MovingItemFrameCarriedInput {
    pub dt_f64: f64,
    pub dt_f32: f32,
    pub ease_gain: f32, // g_mf67d114
    pub flags_1196: u32,
    pub vel: [f32; 3],
    pub self_speed_3460: f32,
    pub self_radius_3272: f32,
    pub mat_a: Mat3x4,
    pub mat_b: Mat3x4,
    pub mat548: Mat3x4,
    pub mat644: Mat3x4,
    pub mat816: Mat3x4,
    pub carriers: [CarrierSlot; 6],
}

/// Output of [`moving_item_frame_carried`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingItemFrameCarriedOutput {
    pub mat_a: Mat3x4,
    pub take_frame: bool,
    pub frame_move: [f32; 3], // v3148 (when !take_frame)
    pub frame_spin: [f32; 3], // v3160 (when !take_frame)
}

fn mf_wrap(a: &mut f32, b: f32) {
    let d = f64::from(*a) - f64::from(b);
    if le_or_unordered(d.abs(), PI_IEEE) {
        return;
    }
    if d > PI_IEEE {
        *a = (f64::from(*a) - TWO_PI_IEEE) as f32;
    }
    if f64::from(*a) - f64::from(b) < NEG_PI_IEEE {
        *a = (f64::from(*a) + TWO_PI_IEEE) as f32;
    }
}

/// Evaluates carried-item pose easing (loop 1, which mutates `mat_a` even when
/// loop 2 misses) and close-carrier proximity + relative delta (loop 2)
/// (`MovingItem_Frame`, `moving_items.cpp:2292-2388`).
#[must_use]
pub fn moving_item_frame_carried(
    inp: &MovingItemFrameCarriedInput,
) -> MovingItemFrameCarriedOutput {
    const CARRIER_D2_MAX: f32 = f32::from_bits(0x461c_4000); // 10000.0
    const POW_SCALE: f64 = 10.0;
    const LIM_MULT: f64 = 1.5;
    const STEP_D2_MAX: f64 = 100.0;

    let dt = inp.dt_f32;
    let mut mat_a = inp.mat_a;
    let mut p = [mat_a.m[9], mat_a.m[10], mat_a.m[11]];

    if (inp.flags_1196 & 4) != 0 {
        let has_close_carrier = inp
            .carriers
            .iter()
            .any(|c| c.active && c.dist_sq < CARRIER_D2_MAX);
        if has_close_carrier {
            let dv = [
                (f64::from(dt) * f64::from(inp.vel[0])) as f32,
                (f64::from(dt) * f64::from(inp.vel[1])) as f32,
                (f64::from(dt) * f64::from(inp.vel[2])) as f32,
            ];
            let bp = [inp.mat_b.m[9], inp.mat_b.m[10], inp.mat_b.m[11]];
            let d = [
                (f64::from(inp.mat816.m[9]) - f64::from(bp[0])) as f32,
                (f64::from(inp.mat816.m[10]) - f64::from(bp[1])) as f32,
                (f64::from(inp.mat816.m[11]) - f64::from(bp[2])) as f32,
            ];
            let len = v3(d).length() as f32;
            let base_p = [inp.mat548.m[9], inp.mat548.m[10], inp.mat548.m[11]];
            if f64::from(len) > EPS_0_01 {
                let mut r = v3(dv).length() / f64::from(len) * f64::from(inp.ease_gain);
                r /= r + 1.0;
                let q = 1.0 - r;
                let q0 = (f64::from(d[0]) * q) as f32;
                let q1 = (f64::from(d[1]) * q) as f32;
                let q2 = q * f64::from(d[2]);
                let t0 = (f64::from(q0) * f64::from(dt)) as f32;
                let t1 = (f64::from(q1) * f64::from(dt)) as f32;
                let t2 = q2 * f64::from(dt);
                let k0 = (f64::from(t0) * 10.0) as f32;
                let k1 = (f64::from(t1) * 10.0) as f32;
                let k2 = (t2 * 10.0) as f32;
                let r0 = (f64::from(dv[0]) * r) as f32;
                let r1 = (f64::from(dv[1]) * r) as f32;
                let r2 = r * f64::from(dv[2]);
                let u0 = (f64::from(r0) + f64::from(base_p[0])) as f32;
                let u1 = (f64::from(r1) + f64::from(base_p[1])) as f32;
                let u2 = r2 + f64::from(base_p[2]);
                p = [
                    (f64::from(u0) + f64::from(k0)) as f32,
                    (f64::from(k1) + f64::from(u1)) as f32,
                    (f64::from(k2) + u2) as f32,
                ];
            } else {
                p = [
                    (f64::from(dv[0]) + f64::from(base_p[0])) as f32,
                    (f64::from(dv[1]) + f64::from(base_p[1])) as f32,
                    (f64::from(dv[2]) + f64::from(base_p[2])) as f32,
                ];
            }

            let dec_b = matrix_to_angles(&inp.mat_b);
            let dec_816 = matrix_to_angles(&inp.mat816);
            let a3 = dec_b[3] as f32;
            let a4 = dec_b[4] as f32;
            let a5 = dec_b[5] as f32;
            let mut b0 = dec_816[3] as f32;
            let mut b1 = dec_816[4] as f32;
            let mut b2 = dec_816[5] as f32;

            let pw = 0.6_f64.powf(inp.dt_f64 * POW_SCALE) as f32;
            mf_wrap(&mut b0, a3);
            mf_wrap(&mut b1, a4);
            mf_wrap(&mut b2, a5);

            let qq = 1.0_f64 - f64::from(pw);
            let wb0 = (qq * f64::from(b0)) as f32;
            let wb1 = (qq * f64::from(b1)) as f32;
            let wb2 = qq * f64::from(b2);
            let c1 = (f64::from(a4) * f64::from(pw)) as f32;
            let c2 = (f64::from(a5) * f64::from(pw)) as f32;
            let y0 = (f64::from(a3) * f64::from(pw) + f64::from(wb0)) as f32;
            let y1 = (f64::from(wb1) + f64::from(c1)) as f32;
            let y2 = wb2 + f64::from(c2);
            mat_a = matrix_from_pose(
                f64::from(p[0]),
                f64::from(p[1]),
                f64::from(p[2]),
                f64::from(y0),
                f64::from(y1),
                y2,
            );
        }

        let mut step_carried = false;
        for c in &inp.carriers {
            if !c.active {
                continue;
            }
            let sq = safe_sqrt(f64::from(c.dist_sq));
            let lim = ((f64::from(c.speed_3460) + f64::from(inp.self_speed_3460)) * f64::from(dt)
                + f64::from(c.radius_3272)
                + f64::from(inp.self_radius_3272))
                * LIM_MULT;
            if lim <= sq {
                continue;
            }
            let dx = f64::from(p[0]) - f64::from(inp.mat548.m[9]);
            let dy = f64::from(p[1]) - f64::from(inp.mat548.m[10]);
            let dz = f64::from(p[2]) - f64::from(inp.mat548.m[11]);
            if dx * dx + dy * dy + dz * dz <= STEP_D2_MAX {
                step_carried = true;
                break;
            }
        }

        if step_carried {
            let frame_move = [
                (f64::from(p[0]) - f64::from(inp.mat548.m[9])) as f32,
                (f64::from(p[1]) - f64::from(inp.mat548.m[10])) as f32,
                (f64::from(p[2]) - f64::from(inp.mat548.m[11])) as f32,
            ];
            let c_mat = mat_a.mul_mat(&inp.mat644);
            let dec_c = matrix_to_angles(&c_mat);
            let frame_spin = [-(dec_c[4] as f32), dec_c[5] as f32, dec_c[3] as f32];
            return MovingItemFrameCarriedOutput {
                mat_a,
                take_frame: false,
                frame_move,
                frame_spin,
            };
        }
    }

    MovingItemFrameCarriedOutput {
        mat_a,
        take_frame: true,
        frame_move: [0.0; 3],
        frame_spin: [0.0; 3],
    }
}

/// Post-timeout linear and angular drag decay (`MovingItem_Frame`, `moving_items.cpp:2408-2432`).
#[must_use]
pub fn moving_item_frame_timeout_drag(
    dt: f32,
    vel: [f32; 3],
    local_spin: [f32; 3],
    inertia: [f32; 3],
    mat500: &Mat3x4,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let mut v = v3(vel);
    let mut w = v3(local_spin);
    let lv = v.length() as f32;
    let lw = w.length() as f32;
    let mut nv = f64::from(lv) - f64::from(dt * 3.0_f32);
    let mut nw = (f64::from(lw) - f64::from(dt)) as f32;
    if nv < 0.0 {
        nv = 0.0;
    }
    if nw < 0.0 {
        nw = 0.0;
    }
    if lv > 0.0 {
        v = v.scale((nv / f64::from(lv)) as f32);
    }
    if lw > 0.0 {
        w = w.scale((f64::from(nw) / f64::from(lw)) as f32);
    }
    let e = w.mul_components(v3(inertia));
    let m = &mat500.m;
    let world_spin = [
        (f64::from(m[6]) * f64::from(e.z)
            + f64::from(m[3]) * f64::from(e.y)
            + f64::from(e.x) * f64::from(m[0])) as f32,
        (f64::from(m[7]) * f64::from(e.z)
            + f64::from(m[1]) * f64::from(e.x)
            + f64::from(m[4]) * f64::from(e.y)) as f32,
        (f64::from(m[8]) * f64::from(e.z)
            + f64::from(m[2]) * f64::from(e.x)
            + f64::from(m[5]) * f64::from(e.y)) as f32,
    ];
    (arr3(v), arr3(w), world_spin)
}

// ---------------------------------------------------------------------------
// Item_KnockOver pure stages

fn mk_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        (f64::from(a.y) * f64::from(b.z) - f64::from(a.z) * f64::from(b.y)) as f32,
        (f64::from(a.z) * f64::from(b.x) - f64::from(a.x) * f64::from(b.z)) as f32,
        (f64::from(a.x) * f64::from(b.y) - f64::from(a.y) * f64::from(b.x)) as f32,
    )
}

/// Output of [`item_knock_over_impact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnockOverImpactOutput {
    pub proceeds: bool,
    pub mv: [f32; 3],
    pub spd: f32,
    pub lim: f32,
    pub new_i1412: i32,
    pub new_f1416: f32,
}

/// Stage 1 of `Item_KnockOver`: hit-point momentum `mv`, speed limit share
/// (`i1412`/`f1416`), and `5000.0` knock-over threshold (`moving_items.cpp:1812-1847`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn item_knock_over_impact(
    kind: i32,
    hit_pt: [f32; 3],
    mat3220: &Mat3x4,
    mat500: &Mat3x4,
    world_spin: [f32; 3],
    inertia: [f32; 3],
    vel: [f32; 3],
    mass: f32,
    cur_i1412: i32,
    cur_f1416: f32,
) -> KnockOverImpactOutput {
    const MIN_SPD: f32 = f32::from_bits(0x459c_4000); // 5000.0

    let t = &mat3220.m;
    let w = Vec3::new(
        (f64::from(hit_pt[2]) * f64::from(t[6])
            + f64::from(hit_pt[1]) * f64::from(t[3])
            + f64::from(hit_pt[0]) * f64::from(t[0])
            + f64::from(t[9])) as f32,
        (f64::from(hit_pt[0]) * f64::from(t[1])
            + f64::from(hit_pt[2]) * f64::from(t[7])
            + f64::from(hit_pt[1]) * f64::from(t[4])
            + f64::from(t[10])) as f32,
        (f64::from(hit_pt[0]) * f64::from(t[2])
            + f64::from(hit_pt[2]) * f64::from(t[8])
            + f64::from(hit_pt[1]) * f64::from(t[5])
            + f64::from(t[11])) as f32,
    );
    let sp = world_spin;
    let om = Vec3::new(
        (f64::from(t[3]) * f64::from(sp[1])
            + f64::from(t[6]) * f64::from(sp[2])
            + f64::from(sp[0]) * f64::from(t[0])) as f32,
        (f64::from(t[4]) * f64::from(sp[1])
            + f64::from(t[1]) * f64::from(sp[0])
            + f64::from(t[7]) * f64::from(sp[2])) as f32,
        (f64::from(t[5]) * f64::from(sp[1])
            + f64::from(t[2]) * f64::from(sp[0])
            + f64::from(t[8]) * f64::from(sp[2])) as f32,
    );
    let q = om.div_components(v3(inertia));
    // Retail computes c = q x w (not w x q).
    let c0 = f64::from(w.z) * f64::from(q.y) - f64::from(w.y) * f64::from(q.z);
    let c1 = f64::from(w.x) * f64::from(q.z) - f64::from(w.z) * f64::from(q.x);
    let c2 = f64::from(w.y) * f64::from(q.x) - f64::from(w.x) * f64::from(q.y);

    let r = &mat500.m;
    let vx = (c2 * f64::from(r[6]) + c1 * f64::from(r[3]) + c0 * f64::from(r[0])) as f32;
    let vy = (c2 * f64::from(r[7]) + c1 * f64::from(r[4]) + c0 * f64::from(r[1])) as f32;
    let vz = c2 * f64::from(r[8]) + c1 * f64::from(r[5]) + c0 * f64::from(r[2]);
    let mv = Vec3::new(
        (f64::from((f64::from(vx) + f64::from(vel[0])) as f32) * f64::from(mass)) as f32,
        (f64::from((f64::from(vy) + f64::from(vel[1])) as f32) * f64::from(mass)) as f32,
        ((vz + f64::from(vel[2])) * f64::from(mass)) as f32,
    );

    let spd0 = mv.length();
    let spd = spd0 as f32;
    let lim = if kind == 5 || kind == 6 {
        40000.0_f32
    } else {
        20000.0_f32
    };
    let cl = if spd0 > f64::from(lim) {
        f64::from(lim)
    } else {
        spd0
    };
    let new_i1412 = if cur_i1412 == 0 { kind } else { cur_i1412 };
    let new_f1416 = if f64::from(lim) * f64::from(cur_f1416) < cl {
        (cl / f64::from(lim)) as f32
    } else {
        cur_f1416
    };

    KnockOverImpactOutput {
        proceeds: ge_or_unordered(spd0, f64::from(MIN_SPD)),
        mv: arr3(mv),
        spd,
        lim,
        new_i1412,
        new_f1416,
    }
}

/// Output of [`item_knock_over_probe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnockOverProbeOutput {
    pub mat_c: Mat3x4,
    pub push_dir: [f32; 3],
    pub fall_dir: [f32; 3],
    pub probe_from: [f32; 3],
    pub probe_to: [f32; 3],
}

/// Stage 2 of `Item_KnockOver`: computes `C = A * B` (zero pos), push direction `n`,
/// horizontal fall direction `d`, and ground slope probe segment `from..to`
/// (`moving_items.cpp:1889-1921`).
#[must_use]
pub fn item_knock_over_probe(
    mat_a: &Mat3x4,
    mat_b: &Mat3x4,
    mv: [f32; 3],
    spd: f32,
    up_axis: [f32; 3],
) -> KnockOverProbeOutput {
    let mut c = mat_a.mul_mat(mat_b);
    c.m[9] = 0.0;
    c.m[10] = 0.0;
    c.m[11] = 0.0;

    let n = Vec3::new(
        (f64::from(mv[0]) / f64::from(spd)) as f32,
        (f64::from(mv[1]) / f64::from(spd)) as f32,
        (f64::from(mv[2]) / f64::from(spd)) as f32,
    );
    let u = v3(up_axis);
    let a = f64::from(n.z) * f64::from(u.y) - f64::from(n.y) * f64::from(u.z);
    let b = f64::from(u.z) * f64::from(n.x) - f64::from(n.z) * f64::from(u.x);
    let cc = f64::from(n.y) * f64::from(u.x) - f64::from(u.y) * f64::from(n.x);
    let e = Vec3::new(
        (b * f64::from(u.z) - cc * f64::from(u.y)) as f32,
        (cc * f64::from(u.x) - f64::from(u.z) * a) as f32,
        (f64::from(u.y) * a - b * f64::from(u.x)) as f32,
    );
    let d = e.normalized();

    let tx = (f64::from(d.x) - f64::from(u.x)) * 10.0;
    let ty = (f64::from((f64::from(d.y) - f64::from(u.y)) as f32) * 10.0) as f32;
    let tz = (f64::from((f64::from(d.z) - f64::from(u.z)) as f32) * 10.0) as f32;
    let a0 = f64::from(mat_b.m[9]) + f64::from((f64::from(u.x) * 4.0) as f32);
    let a1 = (f64::from(mat_b.m[10]) + f64::from((f64::from(u.y) * 4.0) as f32)) as f32;
    let a2 = (f64::from((f64::from(u.z) * 4.0) as f32) + f64::from(mat_b.m[11])) as f32;

    KnockOverProbeOutput {
        mat_c: c,
        push_dir: arr3(n),
        fall_dir: arr3(d),
        probe_from: [a0 as f32, a1, a2],
        probe_to: [
            (a0 + tx) as f32,
            (f64::from(ty) + f64::from(a1)) as f32,
            (f64::from(tz) + f64::from(a2)) as f32,
        ],
    }
}

/// Output of [`item_knock_over_tilt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnockOverTiltOutput {
    /// `false` when `C.m[8] < 0.5` (already fallen; caller returns 0).
    pub applied: bool,
    pub over: bool,
    pub fell: bool,
    pub mat_m1: Mat3x4,
    pub new_vel: [f32; 3],
    pub new_spin: [f32; 3],
}

/// Stage 3 of `Item_KnockOver`: ground-adjusted up vector `U`, hinge tilt `M1`,
/// 4-way tip-over check, car velocity/spin damping, and fallen pose
/// (`moving_items.cpp:1928-1994`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn item_knock_over_tilt(
    mat_a: &Mat3x4,
    mat_b: &Mat3x4,
    mat_c: &Mat3x4,
    mv: [f32; 3],
    spd: f32,
    lim: f32,
    push_dir: [f32; 3],
    up_axis: [f32; 3],
    probe_hit: bool,
    hit_pt: [f32; 3],
    vel: [f32; 3],
    local_spin: [f32; 3],
) -> KnockOverTiltOutput {
    const MIN_SPD: f32 = f32::from_bits(0x459c_4000); // 5000.0
    const ANG_SCALE: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd); // 0.9
    const ROLL_K: f32 = f32::from_bits(0x3fc5_0a6b);
    const PUSH_K: f32 = f32::from_bits(0x3f26_4cf9);
    const ROLL_OVER: f64 = f64::from_bits(0x4000_c152_382d_7365);
    const ANG2_SCALE: f64 = f64::from_bits(0x3fef_5c28_f5c2_8f5c); // 0.98

    let up = v3(up_axis);
    let u = if probe_hit {
        let r = Vec3::new(
            (f64::from(hit_pt[0]) - f64::from(mat_b.m[9])) as f32,
            (f64::from(hit_pt[1]) - f64::from(mat_b.m[10])) as f32,
            (f64::from(hit_pt[2]) - f64::from(mat_b.m[11])) as f32,
        );
        mk_cross(mk_cross(r, up), r).normalized()
    } else {
        up
    };

    let n = v3(push_dir);
    let d = mk_cross(mk_cross(u, n), u).normalized();

    if mat_c.m[8] < 0.5 {
        return KnockOverTiltOutput {
            applied: false,
            over: false,
            fell: false,
            mat_m1: *mat_a,
            new_vel: vel,
            new_spin: local_spin,
        };
    }

    let inv_c = mat_c.inverse();
    let r3 = Vec3::new(mat_c.m[6], mat_c.m[7], mat_c.m[8]);
    let gn = mk_cross(r3, d).normalized();
    let h = Vec3::new(
        (f64::from(inv_c.m[0]) * f64::from(gn.x)
            + f64::from(inv_c.m[6]) * f64::from(gn.z)
            + f64::from(inv_c.m[3]) * f64::from(gn.y)) as f32,
        (f64::from(inv_c.m[1]) * f64::from(gn.x)
            + f64::from(inv_c.m[7]) * f64::from(gn.z)
            + f64::from(inv_c.m[4]) * f64::from(gn.y)) as f32,
        (f64::from(inv_c.m[2]) * f64::from(gn.x)
            + f64::from(inv_c.m[8]) * f64::from(gn.z)
            + f64::from(inv_c.m[5]) * f64::from(gn.y)) as f32,
    );

    let ang = safe_acos(
        f64::from(d.x) * f64::from(r3.x)
            + f64::from(d.y) * f64::from(r3.y)
            + f64::from(d.z) * f64::from(r3.z),
    ) * ANG_SCALE;
    let lk = f64::from(lim) - f64::from(MIN_SPD);
    let mut roll = ((f64::from(spd) - f64::from(MIN_SPD)) * f64::from(ROLL_K) / lk) as f32;
    let push = (lk * ang * f64::from(PUSH_K)) as f32;
    if f64::from(roll) > ang {
        roll = ang as f32;
    }

    let l_mat = Mat3x4::look_at(Vec3::ZERO, h, roll);
    let mut m1 = l_mat.mul_mat(mat_a);
    let m2 = m1.mul_mat(mat_b);

    let u_dot_m2z = f64::from(u.x) * f64::from(m2.m[6])
        + f64::from(u.y) * f64::from(m2.m[7])
        + f64::from(u.z) * f64::from(m2.m[8]);
    let d_dot_m2z = f64::from(d.x) * f64::from(m2.m[6])
        + f64::from(d.y) * f64::from(m2.m[7])
        + f64::from(d.z) * f64::from(m2.m[8]);
    let d_dot_cz = f64::from(d.x) * f64::from(mat_c.m[6])
        + f64::from(d.y) * f64::from(mat_c.m[7])
        + f64::from(d.z) * f64::from(mat_c.m[8]);

    let over = u_dot_m2z < 0.5
        || f64::from(roll) > ROLL_OVER
        || (d_dot_m2z < 0.0 && d_dot_cz > 0.0)
        || m2.m[8] < 0.5;

    let mut fell = false;
    let mut new_vel = vel;
    let mut new_spin = local_spin;
    if over {
        if spd > push {
            let f = 1.0_f64 - f64::from(push) / f64::from(spd);
            let fr2 = f as f32;
            new_vel = [
                (f * f64::from(vel[0])) as f32,
                (f * f64::from(vel[1])) as f32,
                (f * f64::from(vel[2])) as f32,
            ];
            new_spin = arr3(v3(local_spin).scale(fr2));
            fell = true;
        }
        // Retail: -atan2(mv.x, mv.y) (x first!)
        let yaw = (-(f64::from(mv[0]).atan2(f64::from(mv[1])))) as f32;
        let dec = matrix_to_angles(mat_b);
        let dec3 = dec[3] as f32;
        let bz = Vec3::new(mat_b.m[6], mat_b.m[7], mat_b.m[8]);
        let ang2 = (safe_acos(d.dot(bz)) * ANG2_SCALE) as f32;
        let l2 = Mat3x4::look_at(Vec3::ZERO, h, ang2);
        let rz = Mat3x4::rotation_z((f64::from(yaw) - f64::from(dec3)) as f32);
        m1 = rz.mul_mat(&l2);
    }

    KnockOverTiltOutput {
        applied: true,
        over,
        fell,
        mat_m1: m1,
        new_vel,
        new_spin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} ≈ {b} (diff {}, eps {eps})",
            (a - b).abs()
        );
    }

    #[test]
    fn scene_obj_relative_and_points_below_plane() {
        let a = Mat3x4::translation(Vec3::new(5.0, 2.0, 1.0));
        let b = Mat3x4::translation(Vec3::new(2.0, -1.0, 1.0));
        let (off, ang) = scene_obj_relative(&a, &b, &Mat3x4::IDENTITY);
        assert_eq!(off, [3.0, 3.0, 0.0]);
        for x in ang {
            approx(x, 0.0, 1e-5);
        }

        let pts = [[0.0, 0.0, -0.5], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0005]];
        let out = points_below_plane(&pts, &Mat3x4::IDENTITY, [0.0; 3], [0.0, 0.0, 1.0]);
        assert_eq!(out.hits, 2);
        approx(out.lowest, -0.5, 1e-6);
        assert_eq!(out.flags[0], 1);
        assert_eq!(out.flags[1], 0);
        assert_eq!(out.flags[2], 1);
        // Unused entries default to 0 / 1.0
        for i in 3..MAX_BODY_FIRST_POINTS {
            assert_eq!(out.flags[i], 0);
            assert_eq!(out.dists[i], 1.0);
        }
    }

    #[test]
    fn flight_speeds_end_leg_move_fraction_and_record_contact() {
        // Thrown against surface: moves into normal -> projected along surface + 0.05*len*n
        let fs = item_flight_speeds(
            false,
            0.05,
            0.02,
            [1.0, 0.0, -10.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, -2.0],
            128,
            1,
            [0.0, 0.0, 1.0],
        );
        approx(fs.spin_len, 0.1, 1e-6);
        assert!(fs.frame_move[2] > 0.0);

        // Item_EndLeg: L > 35 clamps local spin to length 20
        let el = item_end_leg(&Mat3x4::IDENTITY, [40.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        approx(el.local_spin[0], 20.0, 1e-5);
        approx(el.world_spin[0], 20.0, 1e-5);

        // Item_MoveFraction: tiny segment -> status 2, scale 0
        let mf_tiny = item_move_fraction([0.0; 3], [0.0; 3], [0.0; 3], [0.0, 0.0, 1.0], 1.0);
        assert_eq!(mf_tiny.status, 2);
        assert_eq!(mf_tiny.new_scale, 0.0);

        let mf = item_move_fraction(
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            1.0,
        );
        assert_eq!(mf.status, 1);
        approx(mf.new_scale, 0.5, 1e-6);
        approx(mf.dist, 1.0, 1e-6);

        // record_contact miss still outputs flag=0, share=1.0
        let rc_miss = record_contact(
            0,
            false,
            1,
            0.0,
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        );
        assert!(!rc_miss.recorded);
        assert_eq!(rc_miss.flag, 0);
        assert_eq!(rc_miss.share, 1.0);

        // Sphere hit with negative depth negates share
        let rc_sph = record_contact(
            1,
            true,
            -1,
            0.5,
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        );
        assert!(rc_sph.recorded);
        assert_eq!(rc_sph.flag, -1);
        assert!(rc_sph.depth < 0.0);
        approx(rc_sph.share, -0.5, 1e-6);

        // NaN length guard enters branch (matching !(l2 > l1) && !(l1 < 1e-5))
        let rc_nan = record_contact(
            1,
            false,
            1,
            0.0,
            [f32::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        );
        assert!(rc_nan.recorded);
        assert!(rc_nan.share.is_nan());
    }

    #[test]
    fn moving_item_step_stages_friction_and_carried_frame() {
        // Step ground pushout: acute angle triggers slope projection + clamp to 0.5
        let gp = moving_item_step_ground_pushout(
            -1.0,
            false,
            [1.0, 0.0, -0.5],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        );
        assert!(!gp.out_of_box);
        approx(gp.push, 0.5, 1e-6);

        // Out-of-box pushout reports diagnostic fields
        let gp_oob = moving_item_step_ground_pushout(
            -0.5,
            false,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [20000.0, 0.0, 0.0],
        );
        assert!(gp_oob.out_of_box);

        // Step contact gate: approaching flat surface after cooldown returns true
        assert!(moving_item_step_contact_gate(
            &Mat3x4::IDENTITY,
            [0.0, 0.0, 1.0],
            [0.0; 3],
            [0.0, 0.0, -1.0],
            0.9,
            0,
            0,
            5.0,
            1.0,
            0,
        ));

        // History unwind reverses small opposite-sign spin
        let hu = moving_item_step_history_unwind(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -0.5, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.05, 0.0],
        );
        assert!(hu.apply);
        approx(hu.new_spin[1], 0.0, 1e-6);

        // Point bounce friction reduces tangential speed by 2*normal_impulse/mass
        let pb = point_bounce_friction(
            [10.0, 0.0, -2.0],
            [10.0, 0.0, 2.0], // normal delta = 4 => loss = 8 => tangential 10 -> 2
            [0.0, 0.0, 1.0],
            1000.0,
        );
        approx(pb[0], 2.0, 1e-5);
        approx(pb[2], 2.0, 1e-5);

        // Carried frame: loop-1 mutates mat_a even when loop-2 proximity misses
        let mut carriers = [CarrierSlot::default(); 6];
        carriers[0] = CarrierSlot {
            active: true,
            speed_3460: 0.0,
            radius_3272: 1.0,
            dist_sq: 2500.0, // < 10000 (loop 1 triggers), sqrt=50 > lim (loop 2 misses!)
        };
        let cf = moving_item_frame_carried(&MovingItemFrameCarriedInput {
            dt_f64: 0.05,
            dt_f32: 0.05,
            ease_gain: 1.0,
            flags_1196: 4,
            vel: [10.0, 0.0, 0.0],
            self_speed_3460: 0.0,
            self_radius_3272: 1.0,
            mat_a: Mat3x4::translation(Vec3::new(0.0, 0.0, 0.0)),
            mat_b: Mat3x4::IDENTITY,
            mat548: Mat3x4::translation(Vec3::new(1.0, 0.0, 0.0)),
            mat644: Mat3x4::IDENTITY,
            mat816: Mat3x4::translation(Vec3::new(5.0, 0.0, 0.0)),
            carriers,
        });
        assert!(cf.take_frame);
        assert!(cf.mat_a.m[9] > 1.0);

        // Carried frame step_carried == true (take_frame == false) + mf_wrap across ±pi
        carriers[0].dist_sq = 0.25; // sqrt = 0.5 < (1+1)*1.5 = 3.0 -> triggers step_carried
        let cf_step = moving_item_frame_carried(&MovingItemFrameCarriedInput {
            dt_f64: 0.05,
            dt_f32: 0.05,
            ease_gain: 1.0,
            flags_1196: 4,
            vel: [2.0, 0.0, 0.0],
            self_speed_3460: 0.0,
            self_radius_3272: 1.0,
            mat_a: Mat3x4::IDENTITY,
            mat_b: Mat3x4::rotation_z(3.0),
            mat548: Mat3x4::IDENTITY,
            mat644: Mat3x4::IDENTITY,
            mat816: Mat3x4::rotation_z(-3.0), // delta > pi triggers mf_wrap
            carriers,
        });
        assert!(!cf_step.take_frame);
        assert!(cf_step.frame_move[0].is_finite());
        assert!(cf_step.frame_spin[2].is_finite());

        // moving_item_step_pose: on_rail == true + f32 (1.0f - k) rounding regression (review #2)
        let sp_rail = moving_item_step_pose(
            true,
            f32::from_bits(0x3300_0000), // 2^-25: 1.0f - k == 1.0f in f32
            3.0,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
        );
        assert_eq!(sp_rail.damp, 1.0);
        assert_eq!(sp_rail.new_f1452, 3.0);
        assert_eq!(sp_rail.new_v3148, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn item_knock_over_impact_probe_and_tilt() {
        let imp = item_knock_over_impact(
            1,
            [0.0, 1.0, 0.0],
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            [0.0; 3],
            [1.0; 3],
            [0.0, 25.0, 0.0],
            1000.0,
            0,
            0.0,
        );
        assert!(imp.proceeds);
        approx(imp.spd, 25000.0, 1e-2);
        assert_eq!(imp.new_i1412, 1);
        approx(imp.new_f1416, 1.0, 1e-6);

        let pr = item_knock_over_probe(
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            imp.mv,
            imp.spd,
            [0.0, 0.0, 1.0],
        );
        approx(pr.fall_dir[1], 1.0, 1e-5);

        let tilt = item_knock_over_tilt(
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            &pr.mat_c,
            imp.mv,
            imp.spd,
            imp.lim,
            pr.push_dir,
            [0.0, 0.0, 1.0],
            false,
            [0.0; 3],
            [0.0, 25.0, 0.0],
            [0.0; 3],
        );
        assert!(tilt.applied);
        assert!(tilt.over);
        assert!(tilt.fell);
        assert!(tilt.new_vel[1] < 25.0);

        // Sloped ground hit path (probe_hit == true) recomputes U from ground slope
        let tilt_slope = item_knock_over_tilt(
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            &pr.mat_c,
            imp.mv,
            imp.spd,
            imp.lim,
            pr.push_dir,
            [0.0, 0.0, 1.0],
            true,
            [0.0, 4.0, 0.5],
            [0.0, 25.0, 0.0],
            [0.0; 3],
        );
        assert!(tilt_slope.applied);
        assert!(tilt_slope.over);
    }
}
