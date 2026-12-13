//! Deterministic moving-object ID allocator and pure rigid-body/frame kinematics.
//!
//! Matches `src/truck/object_ids.cpp` (original 1:1 parity):
//! - 300-slot ID pool (`[100..400)`): `Id_New`, `Id_Free6f6380`, `Ids_Reset`.
//! - Pure kinematics: `Obj_HoldOnRail`, `Body_SurfaceResponse`, `Bodies_Impulse`,
//!   `Item_SetSpin`, `Item_SetFrame`, `MovingItem_CheckFrame`.

use openkor_math::{Mat3x4, Vec3, safe_acos, safe_sqrt};

use crate::ids::{OBJECT_ID_BASE, OBJECT_ID_SLOTS, ObjectId};
use crate::{arr3, ge_or_unordered, le_or_unordered, v3};

const HALF_PI_RETAIL: f64 = f64::from_bits(0x3ff9_21fb_4d12_d84a);
const PI_RETAIL: f64 = f64::from_bits(0x4009_21fb_4d12_d84a);

// ---------------------------------------------------------------------------
// 300-slot moving-object ID pool (`[100..400)`)

/// Deterministic 300-slot moving-object ID allocator matching `Id_New`,
/// `Id_Free6f6380`, and `Ids_Reset`.
#[derive(Debug, Clone)]
pub struct ObjectIdPool {
    used: [bool; OBJECT_ID_SLOTS],
    next_id: i32,
}

impl Default for ObjectIdPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectIdPool {
    /// Creates a fresh pool with all 300 slots free and `next_id = 100`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            used: [false; OBJECT_ID_SLOTS],
            next_id: OBJECT_ID_BASE,
        }
    }

    /// Allocates the lowest free slot in `[100..400)`, updating `next_id`.
    /// When all 300 slots are occupied, returns the incremented `next_id`.
    pub fn alloc(&mut self) -> i32 {
        self.next_id = self.next_id.wrapping_add(1);
        for (i, slot) in self.used.iter_mut().enumerate() {
            if !*slot {
                *slot = true;
                let id = OBJECT_ID_BASE + i as i32;
                self.next_id = id;
                return id;
            }
        }
        self.next_id
    }

    /// Frees `id` if it falls within `[100..400)`; out-of-range IDs are ignored.
    pub fn free(&mut self, id: i32) {
        if let Some(slot) = ObjectId::from_raw(id).pool_slot() {
            self.used[slot] = false;
        }
    }

    /// Clears all 300 slots and resets `next_id` back to `100`.
    pub fn reset(&mut self) {
        self.used.fill(false);
        self.next_id = OBJECT_ID_BASE;
    }

    /// Returns the current `next_id` watermark (mirrors legacy `g_nextId`).
    #[must_use]
    pub const fn next_id(&self) -> i32 {
        self.next_id
    }
}

// ---------------------------------------------------------------------------
// Shared vector/pose helpers (1:1 original parity)

/// Returns `true` when any component of `v` lies strictly outside `[-lim, lim]`.
///
/// Preserves 1:1 original (`src/truck/world.cpp`) semantics where `NaN`
/// returns `false` (retail returns `1` on `NaN`,
/// deferred to a dedicated post-port bugfix commit).
#[must_use]
pub fn vec3_out_of_box(v: [f32; 3], lim: f32) -> bool {
    let [a, b, c] = v;
    let lim_d = f64::from(lim);
    let nl = -lim_d;
    if a > lim || b > lim || c > lim {
        return true;
    }
    if -f64::from(a) > lim_d || -f64::from(b) > lim_d || -f64::from(c) > lim_d {
        return true;
    }
    if nl > f64::from(a) || nl > f64::from(b) || nl > f64::from(c) {
        return true;
    }
    false
}

/// Checks `World_CheckPoint` condition (`z` component ignored).
#[inline]
#[must_use]
pub fn check_point_xy_out_of_box(v: [f32; 3], lim: f32) -> bool {
    vec3_out_of_box([v[0], v[1], 0.0], lim)
}

/// Smoothly shortens vectors longer than `5.0`: `[5..35]` maps to `(L - 5)/2 + 5`,
/// and `> 35` clamps length to `20.0` (`Vec3_Soften`).
#[must_use]
pub fn vec3_soften(v: [f32; 3]) -> [f32; 3] {
    let vec = v3(v);
    let len = vec.length() as f32;
    const HI: f32 = 35.0;
    const LO: f32 = 5.0;
    const HALF: f32 = 0.5;
    let mid = ((f64::from(HI) - f64::from(LO)) * f64::from(HALF) + f64::from(LO)) as f32;
    if len > HI {
        arr3(vec.scale((f64::from(mid) / f64::from(len)) as f32))
    } else if len > LO {
        let k = ((f64::from(len) - f64::from(LO)) * f64::from(HALF) + f64::from(LO)) as f32;
        arr3(vec.scale(k) / len)
    } else {
        v
    }
}

/// Decomposes a 3x4 affine frame into `[x, y, z, head, pitch, roll]` (`Matrix_ToAngles`).
#[must_use]
pub fn matrix_to_angles(mat: &Mat3x4) -> [f64; 6] {
    let m = &mat.m;
    let x = f64::from(m[9]);
    let y = f64::from(m[10]);
    let z = f64::from(m[11]);

    // Forward axis is +Y (0, 1, 0); Up axis is +Z (0, 0, 1).
    let ahead = Vec3::new(0.0, 1.0, 0.0).transform_dir(mat);
    let (az, po) = ahead.to_angles();
    let pitch = f64::from(po) - HALF_PI_RETAIL;
    let head = f64::from(az) - HALF_PI_RETAIL;

    let up = Vec3::new(0.0, 0.0, 1.0).transform_dir(mat);
    let rz = Mat3x4::rotation_z((-head) as f32);
    let w = up.transform_point(&rz);
    let rx = Mat3x4::rotation_x(pitch as f32);
    let v = arr3(w.transform_point(&rx));

    let roll = if f64::from(v[2]) < 0.5 {
        let r = safe_acos(f64::from(v[2]));
        if v[0] < 0.0 { -r } else { r }
    } else {
        let r = f64::from(v[0]).asin();
        if v[2] < 0.0 { PI_RETAIL - r } else { r }
    };

    [x, y, z, head, pitch, roll]
}

/// Rebuilds a 3x4 affine frame from `(x, y, z, head, pitch, roll)` (`Matrix_FromPose`).
#[must_use]
pub fn matrix_from_pose(x: f64, y: f64, z: f64, head: f64, pitch: f64, roll: f64) -> Mat3x4 {
    let t = Mat3x4::translation(Vec3::new(x as f32, y as f32, z as f32));
    let rz = Mat3x4::rotation_z(head as f32);
    let rx = Mat3x4::rotation_x((-pitch) as f32);
    let ry = Mat3x4::rotation_y(roll as f32);
    ry.mul_mat(&rx).mul_mat(&rz).mul_mat(&t)
}

// ---------------------------------------------------------------------------
// Obj_HoldOnRail

/// Inputs to [`hold_on_rail`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RailInput {
    pub mat3172: Mat3x4,
    pub saved_vel: [f32; 3],
    pub bounce: f32,
    pub rail_time: f32,
    pub rail_start: [f32; 3],
    pub rail_dir: [f32; 3],
}

/// Outputs of [`hold_on_rail`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RailOutput {
    pub out_mat: Mat3x4,
    pub out_vel: [f32; 3],
}

/// Pulls an object's frame onto a rail line and projects its velocity (`Obj_HoldOnRail`).
#[must_use]
pub fn hold_on_rail(input: &RailInput) -> RailOutput {
    const EPS_TIME: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
    let t = f64::from(input.rail_time) + EPS_TIME;
    let n = input.rail_dir;
    let mut f = input.mat3172.m;

    let cx = (f64::from((t * f64::from(n[0])) as f32) + f64::from(input.rail_start[0])) as f32;
    let cy = (f64::from((t * f64::from(n[1])) as f32) + f64::from(input.rail_start[1])) as f32;
    let cz = t * f64::from(n[2]) + f64::from(input.rail_start[2]);

    let dx = f64::from(f[9]) - f64::from(cx);
    let dy = f64::from(f[10]) - f64::from(cy);
    let dz = f64::from(f[11]) - cz;

    let ex = (dz * f64::from(n[1]) - dy * f64::from(n[2])) as f32;
    let ey = (dx * f64::from(n[2]) - dz * f64::from(n[0])) as f32;
    let ez = dy * f64::from(n[0]) - dx * f64::from(n[1]);

    let fx = (f64::from(ey) * f64::from(n[2]) - ez * f64::from(n[1])) as f32;
    let fy = (ez * f64::from(n[0]) - f64::from(ex) * f64::from(n[2])) as f32;
    let fz = f64::from(ex) * f64::from(n[1]) - f64::from(ey) * f64::from(n[0]);

    f[9] = (f64::from(fx) + f64::from(cx)) as f32;
    f[10] = (f64::from(cy) + f64::from(fy)) as f32;
    f[11] = (cz + fz) as f32;

    let v = input.saved_vel;
    let d = (f64::from(v[2]) * f64::from(n[2])
        + f64::from(v[1]) * f64::from(n[1])
        + f64::from(v[0]) * f64::from(n[0]))
    .abs();
    let a = Vec3::new(
        (d * f64::from(n[0])) as f32,
        (d * f64::from(n[1])) as f32,
        (d * f64::from(n[2])) as f32,
    );
    let w = Vec3::new(
        (f64::from(n[1]) * f64::from(v[2]) - f64::from(v[1]) * f64::from(n[2])) as f32,
        (f64::from(v[0]) * f64::from(n[2]) - f64::from(n[0]) * f64::from(v[2])) as f32,
        (f64::from(v[1]) * f64::from(n[0]) - f64::from(n[1]) * f64::from(v[0])) as f32,
    );
    let c1 = w.cross(v3(n));
    let s2 = a.scale(input.bounce);
    let out_vel = arr3(c1 + s2);

    RailOutput {
        out_mat: Mat3x4::from_array(f),
        out_vel,
    }
}

// ---------------------------------------------------------------------------
// Body_SurfaceResponse

/// Inputs to [`body_surface_response`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceResponseInput {
    pub normal: [f32; 3],
    pub vel: [f32; 3],
    pub spin: [f32; 3],
    pub bounce: f32,
    pub radius: f32,
    pub dt: f32,
    pub frame: Mat3x4,
}

/// Outputs of [`body_surface_response`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceResponseOutput {
    pub new_vel: [f32; 3],
    pub new_spin: [f32; 3],
}

#[inline]
fn sf_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        (f64::from(a[1]) * f64::from(b[2]) - f64::from(a[2]) * f64::from(b[1])) as f32,
        (f64::from(a[2]) * f64::from(b[0]) - f64::from(a[0]) * f64::from(b[2])) as f32,
        (f64::from(a[0]) * f64::from(b[1]) - f64::from(a[1]) * f64::from(b[0])) as f32,
    ]
}

/// Computes velocity bounce/friction and spin damping/rolling after surface contact
/// (`Body_SurfaceResponse`).
#[must_use]
pub fn body_surface_response(input: &SurfaceResponseInput) -> SurfaceResponseOutput {
    const FRICTION_K: f64 = f64::from_bits(0x3fb9_9999_a000_0000); // f64::from(0.1_f32)
    const STICK_DAMP: f64 = f64::from_bits(0x3fe9_9999_9999_999a); // 0.8
    const SLIDE_DAMP: f64 = f64::from_bits(0x3fe6_6666_6666_6666); // 0.7
    const RATE_SCALE: f32 = 10.0;

    let n = input.normal;
    let v = input.vel;
    let w = input.spin;

    let a = sf_cross(n, v);
    let b = sf_cross(a, n);
    let t = v3(b).normalized();

    let vn = (f64::from(n[2]) * f64::from(v[2])
        + f64::from(v[1]) * f64::from(n[1])
        + f64::from(n[0]) * f64::from(v[0])) as f32;
    let bl = v3(b).length();
    let qn = -(f64::from(vn) * f64::from(input.bounce));
    let q = qn as f32;
    let mut mu = (bl - (qn - f64::from(vn)).abs() * FRICTION_K) as f32;

    let new_spin = if le_or_unordered(mu, 0.0_f32) {
        mu = 0.0;
        let p = STICK_DAMP.powf(f64::from(input.dt) * f64::from(RATE_SCALE));
        [
            (f64::from(w[0]) * p) as f32,
            (f64::from(w[1]) * p) as f32,
            (f64::from(w[2]) * p) as f32,
        ]
    } else {
        let inv = input.frame.inverse();
        let c = sf_cross(n, arr3(t));
        let d = arr3(v3(c).transform_dir(&inv));
        let dw = f64::from(d[2]) * f64::from(w[2])
            + f64::from(d[1]) * f64::from(w[1])
            + f64::from(d[0]) * f64::from(w[0]);
        let e = Vec3::new(
            (f64::from(d[0]) * dw) as f32,
            (f64::from(d[1]) * dw) as f32,
            (f64::from(d[2]) * dw) as f32,
        );
        let wp = v3(w) - e;
        let g = (f64::from(mu) / f64::from(input.radius)) as f32;
        let p2 = SLIDE_DAMP.powf(f64::from(input.dt) * f64::from(RATE_SCALE)) as f32;
        let a_vec = wp.scale(p2);
        let d_vec = v3(d).scale(g);
        arr3(d_vec + a_vec)
    };

    let nq = v3(n).scale(q);
    let tm = t.scale(mu);
    let new_vel = arr3(tm + nq);

    SurfaceResponseOutput { new_vel, new_spin }
}

// ---------------------------------------------------------------------------
// Bodies_Impulse

/// Per-body inputs to [`bodies_impulse`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpulseBodyInput {
    pub mat3172: Mat3x4,
    pub vel: [f32; 3],
    pub spin: [f32; 3],
    pub saved_vel: [f32; 3],
    pub saved_spin: [f32; 3],
    pub mass: f32,
    pub inertia: [f32; 3],
}

/// Inputs to [`bodies_impulse`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodiesImpulseInput {
    pub body_a: ImpulseBodyInput,
    pub body_b: ImpulseBodyInput,
    pub contact_point: [f32; 3],
    pub contact_normal: [f32; 3],
    pub restitution: f32,
}

/// Diagnostic snapshot returned by [`bodies_impulse`] when `out_of_box` is set,
/// enabling C++ `Lw_Dump` to print exact retail diagnostics without callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BodiesImpulseDiag {
    pub vel_a_rel: [f32; 3],
    pub spin_a_clamped: [f32; 3],
    pub vel_b_rel: [f32; 3],
    pub spin_b_clamped: [f32; 3],
    pub mass_a_d: f64,
    pub mass_b_d: f64,
}

/// Outputs of [`bodies_impulse`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodiesImpulseOutput {
    /// `0` = all 4 pre-impulse `World_CheckPoint` checks passed;
    /// `1` = `vel_a` (>150), `2` = `vel_b` (>150), `3` = `spin_a` (>30), `4` = `spin_b` (>30).
    pub pre_check_fail: i32,
    /// The offending clamped vector when `pre_check_fail != 0`.
    pub pre_check_vec: [f32; 3],
    /// `true` when any post-impulse velocity (>150) or spin (>30) is out of box (`Lw_Dump`).
    pub out_of_box: bool,
    pub new_vel_a: [f32; 3],
    pub new_spin_a: [f32; 3],
    pub new_vel_b: [f32; 3],
    pub new_spin_b: [f32; 3],
    pub diag: BodiesImpulseDiag,
}

#[inline]
fn f32_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Solves two-body contact impulse with energy-growth clamping and spin softening
/// (`Bodies_Impulse`).
#[must_use]
pub fn bodies_impulse(input: &BodiesImpulseInput) -> BodiesImpulseOutput {
    const K_ENERGY_PAD: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
    const K_EPS: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
    const K_ONE: f64 = 1.0;
    const K_ZERO: f64 = 0.0;
    const K_HALF: f64 = 0.5;
    const K_THIRD: f64 = f64::from_bits(0x3fd5_1eb8_51eb_851f); // 0.33
    const K_IMPULSE_SCALE: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
    const K_ENERGY_MAX: f64 = f64::from_bits(0x3ff0_28f5_c28f_5c29); // 1.01
    const K_ONE_F: f32 = 1.0;
    const K_CAP_VEL: f32 = 50.0;
    const K_CAP_SPIN: f32 = 10.0;
    const K_VEL_SQ_MAX: f32 = 10000.0;
    const K_SPIN_SQ_MAX: f32 = 900.0;

    let m_a = input.body_a.mat3172;
    let m_b = input.body_b.mat3172;
    let p1 = m_a.inverse();
    let p2 = m_b.inverse();

    let r_a = [
        input.contact_point[0] - m_a.m[9],
        input.contact_point[1] - m_a.m[10],
        input.contact_point[2] - m_a.m[11],
    ];
    let r_b = [
        input.contact_point[0] - m_b.m[9],
        input.contact_point[1] - m_b.m[10],
        input.contact_point[2] - m_b.m[11],
    ];
    let mut n = input.contact_normal;
    let rest = input.restitution;
    let mass_a = input.body_a.mass;
    let mass_b = input.body_b.mass;
    let r_a_len = v3(r_a).length() as f32;
    let r_b_len = v3(r_b).length() as f32;

    let mut va = input.body_a.vel;
    let mut sa = input.body_a.spin;
    let ia = input.body_a.inertia;
    let mut vb = input.body_b.vel;
    let mut sb = input.body_b.spin;
    let ib = input.body_b.inertia;

    let w_a_world = [
        sa[0] * m_a.m[0] + sa[1] * m_a.m[3] + sa[2] * m_a.m[6],
        sa[0] * m_a.m[1] + sa[1] * m_a.m[4] + sa[2] * m_a.m[7],
        sa[0] * m_a.m[2] + sa[1] * m_a.m[5] + sa[2] * m_a.m[8],
    ];
    let w_b_world = [
        sb[0] * m_b.m[0] + sb[1] * m_b.m[3] + sb[2] * m_b.m[6],
        sb[0] * m_b.m[1] + sb[1] * m_b.m[4] + sb[2] * m_b.m[7],
        sb[0] * m_b.m[2] + sb[1] * m_b.m[5] + sb[2] * m_b.m[8],
    ];

    let vb_sq = vb[2] * vb[2] + vb[1] * vb[1] + vb[0] * vb[0];
    let sa_sq = sa[2] * sa[2] + sa[1] * sa[1] + sa[0] * sa[0];
    let sb_sq = sb[2] * sb[2] + sb[1] * sb[1] + sb[0] * sb[0];
    let qb = f64::from(va[1] * va[1] + va[0] * va[0] + va[2] * va[2]);

    if qb > f64::from(K_VEL_SQ_MAX) {
        let len = safe_sqrt(qb);
        let nx = (f64::from(va[0]) / len) as f32;
        let ny = (f64::from(va[1]) / len) as f32;
        let nz = f64::from(va[2]) / len;
        va = [
            nx * K_CAP_VEL,
            ny * K_CAP_VEL,
            (nz * f64::from(K_CAP_VEL)) as f32,
        ];
    }
    if vb_sq > K_VEL_SQ_MAX {
        let len = safe_sqrt(f64::from(vb_sq));
        let nx = (f64::from(vb[0]) / len) as f32;
        let ny = (f64::from(vb[1]) / len) as f32;
        vb = [
            nx * K_CAP_VEL,
            ny * K_CAP_VEL,
            ((f64::from(vb[2]) / len) * f64::from(K_CAP_VEL)) as f32,
        ];
    }
    if sa_sq > K_SPIN_SQ_MAX {
        let len = safe_sqrt(f64::from(sa_sq));
        let nx = (f64::from(sa[0]) / len) as f32;
        let ny = (f64::from(sa[1]) / len) as f32;
        sa = [
            nx * K_CAP_SPIN,
            ny * K_CAP_SPIN,
            ((f64::from(sa[2]) / len) * f64::from(K_CAP_SPIN)) as f32,
        ];
    }
    if sb_sq > K_SPIN_SQ_MAX {
        let len = safe_sqrt(f64::from(sb_sq));
        let nx = (f64::from(sb[0]) / len) as f32;
        let ny = (f64::from(sb[1]) / len) as f32;
        sb = [
            nx * K_CAP_SPIN,
            ny * K_CAP_SPIN,
            ((f64::from(sb[2]) / len) * f64::from(K_CAP_SPIN)) as f32,
        ];
    }

    // Exact 4 pre-impulse `World_CheckPoint` calls (z ignored).
    let pre_checks = [
        (1, va, 150.0_f32),
        (2, vb, 150.0),
        (3, sa, 30.0),
        (4, sb, 30.0),
    ];
    for (idx, vec, lim) in pre_checks {
        if check_point_xy_out_of_box(vec, lim) {
            return BodiesImpulseOutput {
                pre_check_fail: idx,
                pre_check_vec: vec,
                out_of_box: false,
                new_vel_a: [0.0; 3],
                new_spin_a: [0.0; 3],
                new_vel_b: [0.0; 3],
                new_spin_b: [0.0; 3],
                diag: BodiesImpulseDiag::default(),
            };
        }
    }

    // Center-of-mass velocity frame
    let total_mass = mass_b + mass_a;
    let v_com = [
        (vb[0] * mass_b + va[0] * mass_a) / total_mass,
        (vb[1] * mass_b + va[1] * mass_a) / total_mass,
        (vb[2] * mass_b + va[2] * mass_a) / total_mass,
    ];
    va = [va[0] - v_com[0], va[1] - v_com[1], va[2] - v_com[2]];
    vb = [vb[0] - v_com[0], vb[1] - v_com[1], vb[2] - v_com[2]];

    if f64::from(r_a[0] * n[0] + r_a[2] * n[2] + r_a[1] * n[1]) > K_ZERO {
        n = arr3(v3(n).scale(-1.0));
    }

    let r_a_unit = [r_a[0] / r_a_len, r_a[1] / r_a_len, r_a[2] / r_a_len];
    let r_b_unit = [r_b[0] / r_b_len, r_b[1] / r_b_len, r_b[2] / r_b_len];

    // Tangential components of va and w_a_world
    let v_a_tang = {
        let t = [
            va[2] * n[1] - va[1] * n[2],
            va[0] * n[2] - n[0] * va[2],
            n[0] * va[1] - va[0] * n[1],
        ];
        [
            t[1] * n[2] - t[2] * n[1],
            n[0] * t[2] - t[0] * n[2],
            t[0] * n[1] - n[0] * t[1],
        ]
    };
    let w_a_dot_r =
        w_a_world[0] * r_a_unit[0] + r_a_unit[2] * w_a_world[2] + r_a_unit[1] * w_a_world[1];
    let w_a_along_r = [
        w_a_dot_r * r_a_unit[0],
        w_a_dot_r * r_a_unit[1],
        w_a_dot_r * r_a_unit[2],
    ];
    let w_a_perp = {
        let t1 = [
            n[1] * w_a_world[2] - n[2] * w_a_world[1],
            w_a_world[0] * n[2] - n[0] * w_a_world[2],
            n[0] * w_a_world[1] - w_a_world[0] * n[1],
        ];
        let t2 = [
            t1[1] * n[2] - t1[2] * n[1],
            n[0] * t1[2] - t1[0] * n[2],
            t1[0] * n[1] - n[0] * t1[1],
        ];
        let t3 = [
            t2[2] * r_a_unit[1] - t2[1] * r_a_unit[2],
            t2[0] * r_a_unit[2] - t2[2] * r_a_unit[0],
            t2[1] * r_a_unit[0] - t2[0] * r_a_unit[1],
        ];
        f32_cross(t3, r_a_unit)
    };
    let w_a_rem = [
        (w_a_world[0] - w_a_along_r[0]) - w_a_perp[0],
        (w_a_world[1] - w_a_along_r[1]) - w_a_perp[1],
        (w_a_world[2] - w_a_along_r[2]) - w_a_perp[2],
    ];

    // Tangential components of vb and w_b_world
    let v_b_tang = {
        let t = [
            vb[2] * n[1] - vb[1] * n[2],
            vb[0] * n[2] - n[0] * vb[2],
            n[0] * vb[1] - vb[0] * n[1],
        ];
        [
            t[1] * n[2] - t[2] * n[1],
            n[0] * t[2] - t[0] * n[2],
            t[0] * n[1] - n[0] * t[1],
        ]
    };
    let w_b_dot_r =
        r_b_unit[0] * w_b_world[0] + r_b_unit[2] * w_b_world[2] + r_b_unit[1] * w_b_world[1];
    let w_b_along_r = [
        r_b_unit[0] * w_b_dot_r,
        r_b_unit[1] * w_b_dot_r,
        r_b_unit[2] * w_b_dot_r,
    ];
    let w_b_perp = {
        let t1 = [
            n[1] * w_b_world[2] - n[2] * w_b_world[1],
            w_b_world[0] * n[2] - n[0] * w_b_world[2],
            n[0] * w_b_world[1] - w_b_world[0] * n[1],
        ];
        let t2 = [
            t1[1] * n[2] - t1[2] * n[1],
            n[0] * t1[2] - t1[0] * n[2],
            t1[0] * n[1] - n[0] * t1[1],
        ];
        let t3 = [
            t2[2] * r_b_unit[1] - t2[1] * r_b_unit[2],
            t2[0] * r_b_unit[2] - t2[2] * r_b_unit[0],
            t2[1] * r_b_unit[0] - t2[0] * r_b_unit[1],
        ];
        f32_cross(t3, r_b_unit)
    };
    let w_b_rem = [
        (w_b_world[0] - w_b_along_r[0]) - w_b_perp[0],
        (w_b_world[1] - w_b_along_r[1]) - w_b_perp[1],
        (w_b_world[2] - w_b_along_r[2]) - w_b_perp[2],
    ];

    let mut axis_a = [
        r_a_unit[2] * n[1] - r_a_unit[1] * n[2],
        r_a_unit[0] * n[2] - n[0] * r_a_unit[2],
        n[0] * r_a_unit[1] - r_a_unit[0] * n[1],
    ];
    let mut axis_b = [
        r_b_unit[2] * n[1] - r_b_unit[1] * n[2],
        r_b_unit[0] * n[2] - n[0] * r_b_unit[2],
        n[0] * r_b_unit[1] - r_b_unit[0] * n[1],
    ];
    let axis_a_len = v3(axis_a).length() as f32;
    let axis_b_len = v3(axis_b).length() as f32;

    let vn_a_neg = (-va[1]) * n[1] + (-va[2]) * n[2] + n[0] * (-va[0]);
    let sgn_a: f64 =
        if f64::from(axis_a[0] * w_a_perp[0] + axis_a[2] * w_a_perp[2] + axis_a[1] * w_a_perp[1])
            > K_ZERO
        {
            1.0
        } else {
            -1.0
        };
    let w_a_mag = (v3(w_a_perp).length() * sgn_a) as f32;
    let mut eff_ia = (f64::from(ia[2] + ia[1] + ia[0]) * K_THIRD) as f32;

    let vn_b_neg = (-vb[2]) * n[2] + (-vb[1]) * n[1] + (-vb[0]) * n[0];
    let sgn_b: f64 =
        if f64::from(axis_b[0] * w_b_perp[0] + axis_b[2] * w_b_perp[2] + axis_b[1] * w_b_perp[1])
            > K_ZERO
        {
            1.0
        } else {
            -1.0
        };
    let w_b_mag = (v3(w_b_perp).length() * sgn_b) as f32;
    let eff_ib_default = (f64::from(ib[2] + ib[1] + ib[0]) * K_THIRD) as f32;

    // World-space inertia tensors (translation zeroed)
    let mut i_world_a = p1.scale_columns(v3(ia)).mul_mat(&m_a);
    i_world_a.m[9] = 0.0;
    i_world_a.m[10] = 0.0;
    i_world_a.m[11] = 0.0;
    let mut i_world_b = p2.scale_columns(v3(ib)).mul_mat(&m_b);
    i_world_b.m[9] = 0.0;
    i_world_b.m[10] = 0.0;
    i_world_b.m[11] = 0.0;

    if f64::from(axis_a_len) > K_EPS {
        axis_a = arr3(v3(axis_a) / axis_a_len);
        let rot = v3(axis_a).transform_dir(&i_world_a);
        eff_ia = f64::from(rot.z * axis_a[2] + rot.y * axis_a[1] + axis_a[0] * rot.x).abs() as f32;
    }
    let eff_ib_d = if f64::from(axis_b_len) > K_EPS {
        axis_b = arr3(v3(axis_b) / axis_b_len);
        let rot = v3(axis_b).transform_dir(&i_world_b);
        rot.dot(v3(axis_b)).abs()
    } else {
        f64::from(eff_ib_default)
    };

    let k_a = (axis_a_len * r_a_len * mass_a) / eff_ia;
    let k_b = (f64::from(axis_b_len * r_b_len * mass_b) / eff_ib_d) as f32;

    let denom_inner = ((k_b * axis_b_len + K_ONE_F) * mass_a) / mass_b + k_a * axis_a_len;
    let t5 = f64::from(
        ((w_b_mag * axis_b_len * r_b_len + vn_b_neg) * (rest + K_ONE_F)
            + (-rest - K_ONE_F) * w_a_mag * axis_a_len * r_a_len
            + (denom_inner - rest) * vn_a_neg)
            / (denom_inner + K_ONE_F),
    ) * K_IMPULSE_SCALE;
    let delta_vn_a = (t5 - f64::from(vn_a_neg)) as f32;
    let vn_b_new = vn_b_neg - (mass_a / mass_b) * delta_vn_a;

    let n_vec = v3(n);
    let mut new_vel_a = n_vec.scale(t5.abs() as f32) + v3(v_a_tang);
    let mut new_vel_b = (-n_vec).scale(f64::from(vn_b_new).abs() as f32) + v3(v_b_tang);

    let spin_a_world =
        v3(w_a_along_r) + v3(w_a_rem) + v3(axis_a).scale((k_a / r_a_len) * delta_vn_a + w_a_mag);
    let mut new_spin_a = spin_a_world.transform_dir(&p1);

    let spin_b_world = v3(w_b_along_r)
        + v3(w_b_rem)
        + v3(axis_b).scale((vn_b_new - vn_b_neg) * (k_b / r_b_len) + w_b_mag);
    let mut new_spin_b = spin_b_world.transform_dir(&p2);

    let v_com_vec = v3(v_com);
    new_vel_a += v_com_vec;
    new_vel_b += v_com_vec;

    // Energy-conservation check against pre-impulse `saved_vel`/`saved_spin` (`v3300`/`v3312`)
    let sa_saved = v3(input.body_a.saved_spin);
    let va_saved = v3(input.body_a.saved_vel);
    let e_a_rot = v3(ia).mul_components(sa_saved).dot(sa_saved);
    let e_a_lin = va_saved.dot(va_saved);
    let e_a_before = ((e_a_lin * f64::from(mass_a) + e_a_rot) * K_HALF) as f32;

    let sb_saved = v3(input.body_b.saved_spin);
    let vb_saved = v3(input.body_b.saved_vel);
    let e_b_rot = v3(ib).mul_components(sb_saved).dot(sb_saved);
    let e_b_lin = vb_saved.dot(vb_saved);
    let e_b_before = ((e_b_lin * f64::from(mass_b) + e_b_rot) * K_HALF) as f32;

    let mass_a_d = f64::from(mass_a);
    let e_a_after_rot = v3(ia).mul_components(new_spin_a).dot(new_spin_a);
    let e_a_after_lin = new_vel_a.dot(new_vel_a);
    let e_a_after = ((e_a_after_lin * mass_a_d + e_a_after_rot) * K_HALF) as f32;

    let e_total_before = e_b_before + e_a_before;
    let mass_b_d = f64::from(mass_b);
    let e_b_after_rot = v3(ib).mul_components(new_spin_b).dot(new_spin_b);
    let e_b_after_lin = new_vel_b.dot(new_vel_b);
    let e_ratio = ((((e_b_after_lin * mass_b_d + e_b_after_rot) * K_HALF) + f64::from(e_a_after))
        / f64::from(e_total_before)) as f32;

    if f64::from(e_total_before) > K_ZERO && f64::from(e_ratio) > K_ENERGY_MAX {
        let scale = (K_ONE / (f64::from(e_ratio) + K_ENERGY_PAD)) as f32;
        new_vel_a = new_vel_a.scale(scale);
        new_vel_b = new_vel_b.scale(scale);
        new_spin_a = new_spin_a.scale(scale);
        new_spin_b = new_spin_b.scale(scale);
    }

    let out_va = arr3(new_vel_a);
    let out_vb = arr3(new_vel_b);
    let out_sa = vec3_soften(arr3(new_spin_a));
    let out_sb = vec3_soften(arr3(new_spin_b));

    let out_of_box = vec3_out_of_box(out_va, 150.0)
        || vec3_out_of_box(out_vb, 150.0)
        || vec3_out_of_box(out_sa, 30.0)
        || vec3_out_of_box(out_sb, 30.0);

    BodiesImpulseOutput {
        pre_check_fail: 0,
        pre_check_vec: [0.0; 3],
        out_of_box,
        new_vel_a: out_va,
        new_spin_a: out_sa,
        new_vel_b: out_vb,
        new_spin_b: out_sb,
        diag: BodiesImpulseDiag {
            vel_a_rel: va,
            spin_a_clamped: sa,
            vel_b_rel: vb,
            spin_b_clamped: sb,
            mass_a_d,
            mass_b_d,
        },
    }
}

// ---------------------------------------------------------------------------
// Item_SetSpin

/// Classification of input spin vector in [`compute_spin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinStatus {
    /// Input spin lies within `[-10, 10]`.
    Normal = 0,
    /// Input spin exceeded `10.0` (and `<= 10000.0`) and was normalized to length `10.0`.
    Clamped10 = 1,
    /// Input spin exceeded `10000.0`; caller must invoke `World_CheckPoint(w, buf, 10000.0)`
    /// and if that returns (e.g. z-only overflow), `local_spin` keeps `prev_spin`.
    Exceeds10000 = 2,
}

/// Output of [`compute_spin`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinOutput {
    pub status: SpinStatus,
    pub local_spin: [f32; 3],
    pub world_spin: [f32; 3],
}

/// Clamps/validates local spin and transforms it to world spin (`Item_SetSpin`).
#[must_use]
pub fn compute_spin(
    w: [f32; 3],
    prev_spin: [f32; 3],
    inertia_v404: [f32; 3],
    mat500: &Mat3x4,
) -> SpinOutput {
    const CAP_10: f32 = 10.0;
    let (status, local_spin) = if !vec3_out_of_box(w, 10.0) {
        (SpinStatus::Normal, w)
    } else if vec3_out_of_box(w, 10000.0) {
        // C++ leaves `o` (`v428`) unchanged when `World_CheckPoint` does not abort
        // (for instance `[0, 0, 20000]` where z is ignored by `World_CheckPoint`).
        (SpinStatus::Exceeds10000, prev_spin)
    } else {
        let n = v3(w).normalized();
        (
            SpinStatus::Clamped10,
            [
                (f64::from(n.x) * f64::from(CAP_10)) as f32,
                (f64::from(n.y) * f64::from(CAP_10)) as f32,
                (f64::from(n.z) * f64::from(CAP_10)) as f32,
            ],
        )
    };

    let t = v3(local_spin).mul_components(v3(inertia_v404));
    let world_spin = arr3(t.transform_dir(mat500));

    SpinOutput {
        status,
        local_spin,
        world_spin,
    }
}

// ---------------------------------------------------------------------------
// Item_SetFrame

/// Output of [`compute_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameOutput {
    pub mat500: Mat3x4,
    pub mat596: Mat3x4,
    pub local_spin: [f32; 3],
}

/// Rebuilds an orthonormal pose frame, its inverse, and local spin (`Item_SetFrame`).
#[must_use]
pub fn compute_frame(mat: &Mat3x4, world_spin: [f32; 3], inertia_v404: [f32; 3]) -> FrameOutput {
    let d = matrix_to_angles(mat);
    let mat500 = matrix_from_pose(d[0], d[1], d[2], d[3], d[4], d[5]);
    let mat596 = mat500.inverse();
    let t = v3(world_spin).transform_dir(&mat596);
    let local_spin = arr3(t.div_components(v3(inertia_v404)));
    FrameOutput {
        mat500,
        mat596,
        local_spin,
    }
}

// ---------------------------------------------------------------------------
// MovingItem_CheckFrame

/// Result of [`check_frame_validity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameValidity {
    Valid = 0,
    /// An axis length across `(test_m, frame_p, frame_q, local_l)` left `[0.99, 1.01]`.
    BadAxisLength = 1,
    /// `test_m` translation lies outside `[-15000, 15000]`.
    OutOfWorldBox = 2,
}

#[inline]
fn ck_unit(l: f64) -> bool {
    const CK_HI: f64 = f64::from_bits(0x3ff0_28f5_c28f_5c29); // 1.01
    const CK_LO: f64 = f64::from_bits(0x3fef_ae14_7ae1_47ae); // 0.99
    // Matches C++ `!(l > g_ckHi) && !(l < g_ckLo)`: NaN returns true.
    le_or_unordered(l, CK_HI) && ge_or_unordered(l, CK_LO)
}

/// Validates unit axis lengths of `test_m`, `frame_p`, `frame_q`, `local_l` and
/// checks `test_m` position within `15000.0` (`MovingItem_CheckFrame`).
#[must_use]
pub fn check_frame_validity(
    test_m: &Mat3x4,
    frame_p: &Mat3x4,
    frame_q: &Mat3x4,
    local_l: &Mat3x4,
) -> FrameValidity {
    const AXES: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let m = &test_m.m;

    for a in AXES {
        let ax = f64::from(a[0]) * f64::from(m[0])
            + f64::from(a[2]) * f64::from(m[6])
            + f64::from(a[1]) * f64::from(m[3]);
        let ay = f64::from(a[0]) * f64::from(m[1])
            + f64::from(a[2]) * f64::from(m[7])
            + f64::from(a[1]) * f64::from(m[4]);
        let az = f64::from(a[0]) * f64::from(m[2])
            + f64::from(a[2]) * f64::from(m[8])
            + f64::from(a[1]) * f64::from(m[5]);
        let v1 = arr3(v3(a).transform_dir(frame_q));
        let v2 = arr3(v3(a).transform_dir(frame_p));
        let v3_axis = arr3(v3(a).transform_dir(local_l));
        let lm = ax * ax + ay * ay + az * az;
        let l1 = (f64::from(v1[0]) * f64::from(v1[0])
            + f64::from(v1[1]) * f64::from(v1[1])
            + f64::from(v1[2]) * f64::from(v1[2])) as f32;
        let l2 = (f64::from(v2[2]) * f64::from(v2[2])
            + f64::from(v2[0]) * f64::from(v2[0])
            + f64::from(v2[1]) * f64::from(v2[1])) as f32;
        let l3 = (f64::from(v3_axis[1]) * f64::from(v3_axis[1])
            + f64::from(v3_axis[2]) * f64::from(v3_axis[2])
            + f64::from(v3_axis[0]) * f64::from(v3_axis[0])) as f32;
        if !(ck_unit(lm)
            && ck_unit(f64::from(l1))
            && ck_unit(f64::from(l2))
            && ck_unit(f64::from(l3)))
        {
            return FrameValidity::BadAxisLength;
        }
    }

    if vec3_out_of_box([m[9], m[10], m[11]], 15000.0) {
        return FrameValidity::OutOfWorldBox;
    }

    FrameValidity::Valid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_pool_alloc_reuse_exhaustion_and_reset() {
        let mut pool = ObjectIdPool::new();
        assert_eq!(pool.next_id(), 100);

        for expected in 100..400 {
            assert_eq!(pool.alloc(), expected);
            assert_eq!(pool.next_id(), expected);
        }

        // Out-of-range frees are no-ops.
        pool.free(99);
        pool.free(400);
        pool.free(-1);

        // Exhausted pool increments next_id past 399.
        assert_eq!(pool.alloc(), 400);
        assert_eq!(pool.next_id(), 400);
        assert_eq!(pool.alloc(), 401);
        assert_eq!(pool.next_id(), 401);

        // Freeing a middle slot reuses the lowest free slot and sets next_id to it.
        pool.free(105);
        pool.free(250);
        assert_eq!(pool.alloc(), 105);
        assert_eq!(pool.next_id(), 105);
        assert_eq!(pool.alloc(), 250);
        assert_eq!(pool.next_id(), 250);

        // Reset restores all 300 slots and next_id = 100.
        pool.reset();
        assert_eq!(pool.next_id(), 100);
        assert_eq!(pool.alloc(), 100);
    }

    #[test]
    fn vec3_out_of_box_and_soften_edge_cases() {
        assert!(!vec3_out_of_box([10.0, -10.0, 0.0], 10.0));
        assert!(vec3_out_of_box([10.01, 0.0, 0.0], 10.0));
        assert!(vec3_out_of_box([0.0, -10.01, 0.0], 10.0));
        // original parity: NaN returns false.
        assert!(!vec3_out_of_box([f32::NAN, 0.0, 0.0], 10.0));

        assert_eq!(vec3_soften([3.0, 4.0, 0.0]), [3.0, 4.0, 0.0]);
        let mid = vec3_soften([15.0, 0.0, 0.0]);
        assert!((mid[0] - 10.0).abs() < 1e-5);
        let hi = vec3_soften([100.0, 0.0, 0.0]);
        assert!((hi[0] - 20.0).abs() < 1e-5);
    }

    #[test]
    fn hold_on_rail_projects_position_and_velocity() {
        let mut mat = Mat3x4::IDENTITY;
        mat.m[9] = 10.0;
        mat.m[10] = 5.0;
        mat.m[11] = 2.0;
        let out = hold_on_rail(&RailInput {
            mat3172: mat,
            saved_vel: [4.0, 3.0, 0.0],
            bounce: 0.5,
            rail_time: 1.0,
            rail_start: [0.0, 0.0, 0.0],
            rail_dir: [1.0, 0.0, 0.0],
        });
        // Point projected onto plane perpendicular to n=[1,0,0] at x = 0 + (1.0 + 0.001) = 1.001
        assert!((out.out_mat.m[9] - 1.001).abs() < 1e-5);
        assert!((out.out_mat.m[10] - 5.0).abs() < 1e-5);
        assert!((out.out_mat.m[11] - 2.0).abs() < 1e-5);
        assert!((out.out_vel[0] - 2.0).abs() < 1e-5);
        assert!((out.out_vel[1] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn body_surface_response_sticking_and_sliding() {
        // Sticking case: low tangential velocity -> mu clamped to 0, spin damped by 0.8^(10*dt)
        let stick = body_surface_response(&SurfaceResponseInput {
            normal: [0.0, 0.0, 1.0],
            vel: [0.05, 0.0, -10.0],
            spin: [1.0, 2.0, 3.0],
            bounce: 0.5,
            radius: 2.0,
            dt: 0.05,
            frame: Mat3x4::IDENTITY,
        });
        assert!((stick.new_vel[2] - 5.0).abs() < 1e-5);
        let expected_damp = 0.8_f64.powf(0.5);
        assert!((f64::from(stick.new_spin[0]) - expected_damp).abs() < 1e-5);

        // Sliding case: large tangential velocity -> mu > 0, roll added
        let slide = body_surface_response(&SurfaceResponseInput {
            normal: [0.0, 0.0, 1.0],
            vel: [20.0, 0.0, -2.0],
            spin: [0.0, 0.0, 0.0],
            bounce: 0.5,
            radius: 2.0,
            dt: 0.05,
            frame: Mat3x4::IDENTITY,
        });
        assert!(slide.new_vel[0] > 19.0 && slide.new_vel[0] < 20.0);
        assert!((slide.new_vel[2] - 1.0).abs() < 1e-5);
        assert!(slide.new_spin[1].abs() > 1.0);
    }

    #[test]
    fn bodies_impulse_normal_clamped_and_precheck() {
        let mut ma = Mat3x4::IDENTITY;
        ma.m[9] = -2.0;
        let mut mb = Mat3x4::IDENTITY;
        mb.m[9] = 2.0;

        let inp = BodiesImpulseInput {
            body_a: ImpulseBodyInput {
                mat3172: ma,
                vel: [10.0, 0.0, 0.0],
                spin: [0.0, 0.0, 0.0],
                saved_vel: [10.0, 0.0, 0.0],
                saved_spin: [0.0, 0.0, 0.0],
                mass: 5000.0,
                inertia: [2000.0, 2000.0, 2000.0],
            },
            body_b: ImpulseBodyInput {
                mat3172: mb,
                vel: [-10.0, 0.0, 0.0],
                spin: [0.0, 0.0, 0.0],
                saved_vel: [-10.0, 0.0, 0.0],
                saved_spin: [0.0, 0.0, 0.0],
                mass: 5000.0,
                inertia: [2000.0, 2000.0, 2000.0],
            },
            contact_point: [0.0, 0.0, 0.2],
            contact_normal: [1.0, 0.0, 0.0],
            restitution: 0.5,
        };
        let out = bodies_impulse(&inp);
        assert_eq!(out.pre_check_fail, 0);
        assert!(!out.out_of_box);
        assert!(out.new_vel_a[0] < 0.0);
        assert!(out.new_vel_b[0] > 0.0);

        // High-speed clamp triggers pre_check_fail when spin > 30 (non-clamped when spin_sq <= 900? No, 35^2 > 900 clamps to 10; test >150 fails? Note 50 < 150, so test normal vel_a = [200,0,0] clamps to 50 and passes!)
        let clamped = bodies_impulse(&BodiesImpulseInput {
            body_a: ImpulseBodyInput {
                mat3172: ma,
                vel: [200.0, 0.0, 0.0],
                spin: [0.0, 0.0, 0.0],
                saved_vel: [50.0, 0.0, 0.0],
                saved_spin: [0.0, 0.0, 0.0],
                mass: 5000.0,
                inertia: [2000.0, 2000.0, 2000.0],
            },
            body_b: ImpulseBodyInput {
                mat3172: mb,
                vel: [0.0, 0.0, 0.0],
                spin: [0.0, 0.0, 0.0],
                saved_vel: [0.0, 0.0, 0.0],
                saved_spin: [0.0, 0.0, 0.0],
                mass: 5000.0,
                inertia: [2000.0, 2000.0, 2000.0],
            },
            contact_point: [0.0, 0.0, 0.0],
            contact_normal: [1.0, 0.0, 0.0],
            restitution: 0.3,
        });
        assert_eq!(clamped.pre_check_fail, 0);
        assert!(!clamped.out_of_box);

        // Energy clamp branch (`e_total_before > 0.0 && e_ratio > 1.01`):
        // small non-zero saved_vel makes e_total_before > 0 while impulse vel is large.
        let mut energy_inp = inp;
        energy_inp.body_a.saved_vel = [1.0, 0.0, 0.0];
        energy_inp.body_b.saved_vel = [0.0, 0.0, 0.0];
        let clamped_e = bodies_impulse(&energy_inp);
        assert_eq!(clamped_e.pre_check_fail, 0);
        assert!(clamped_e.new_vel_a[0].abs() < out.new_vel_a[0].abs() * 0.5);

        // Pre-impulse checkpoint failure (`vel = [200.0, NaN, 0.0]` skips length clamp
        // because qb is NaN, then `check_point_xy_out_of_box` catches x = 200 > 150).
        let mut pre_fail = inp;
        pre_fail.body_a.vel = [200.0, f32::NAN, 0.0];
        let pf_out = bodies_impulse(&pre_fail);
        assert_eq!(pf_out.pre_check_fail, 1);
        assert_eq!(pf_out.pre_check_vec[0], 200.0);

        // Post-impulse out_of_box (`|new_vel| > 150` when heavy body_b rebounds light body_a)
        let mut oob_inp = inp;
        oob_inp.body_a.mass = 1.0;
        oob_inp.body_a.vel = [95.0, 0.0, 0.0];
        oob_inp.body_a.saved_vel = [95.0, 0.0, 0.0];
        oob_inp.body_b.mass = 10000.0;
        oob_inp.body_b.vel = [-95.0, 0.0, 0.0];
        oob_inp.body_b.saved_vel = [-95.0, 0.0, 0.0];
        oob_inp.restitution = 2.0;
        let oob_out = bodies_impulse(&oob_inp);
        assert_eq!(oob_out.pre_check_fail, 0);
        assert!(oob_out.out_of_box);
        assert!((oob_out.diag.mass_b_d - 10000.0).abs() < 1e-6);
    }

    #[test]
    fn compute_spin_preserves_prev_on_z_overflow_and_clamps_above_10() {
        let prev = [1.5, -2.5, 0.5];
        let inertia = [2.0, 3.0, 4.0];

        // Normal
        let n = compute_spin([1.0, 2.0, 3.0], prev, inertia, &Mat3x4::IDENTITY);
        assert_eq!(n.status, SpinStatus::Normal);
        assert_eq!(n.local_spin, [1.0, 2.0, 3.0]);
        assert_eq!(n.world_spin, [2.0, 6.0, 12.0]);

        // Clamped to length 10
        let c = compute_spin([20.0, 0.0, 0.0], prev, inertia, &Mat3x4::IDENTITY);
        assert_eq!(c.status, SpinStatus::Clamped10);
        assert!((c.local_spin[0] - 10.0).abs() < 1e-5);
        assert!((c.world_spin[0] - 20.0).abs() < 1e-5);

        // Exceeds 10000 (z-only overflow where World_CheckPoint does not abort): keeps prev_spin
        let e = compute_spin([0.0, 0.0, 20000.0], prev, inertia, &Mat3x4::IDENTITY);
        assert_eq!(e.status, SpinStatus::Exceeds10000);
        assert_eq!(e.local_spin, prev);
        assert_eq!(e.world_spin, [3.0, -7.5, 2.0]);
    }

    #[test]
    fn compute_frame_and_check_frame_validity() {
        let pose = matrix_from_pose(10.0, -20.0, 5.0, 0.4, -0.2, 0.1);
        let out = compute_frame(&pose, [2.0, 3.0, 4.0], [2.0, 2.0, 2.0]);
        assert_eq!(
            check_frame_validity(&out.mat500, &pose, &Mat3x4::IDENTITY, &Mat3x4::IDENTITY),
            FrameValidity::Valid
        );

        let mut scaled = Mat3x4::IDENTITY;
        scaled.m[0] = 2.0;
        assert_eq!(
            check_frame_validity(
                &scaled,
                &Mat3x4::IDENTITY,
                &Mat3x4::IDENTITY,
                &Mat3x4::IDENTITY
            ),
            FrameValidity::BadAxisLength
        );

        let mut far = Mat3x4::IDENTITY;
        far.m[9] = 16000.0;
        assert_eq!(
            check_frame_validity(
                &far,
                &Mat3x4::IDENTITY,
                &Mat3x4::IDENTITY,
                &Mat3x4::IDENTITY
            ),
            FrameValidity::OutOfWorldBox
        );

        // Ck_Unit NaN parity: NaN passes Ck_Unit and vec3_out_of_box.
        let mut nan_mat = Mat3x4::IDENTITY;
        nan_mat.m[0] = f32::NAN;
        assert_eq!(
            check_frame_validity(
                &nan_mat,
                &Mat3x4::IDENTITY,
                &Mat3x4::IDENTITY,
                &Mat3x4::IDENTITY
            ),
            FrameValidity::Valid
        );
    }
}
