//! Pure-Rust surface height queries and ground/object decal mesh builders.
//!
//! 1:1 original parity for `src/truck/force_feedback.cpp`:
//! - `point_in_triangle_xy` (`Point_InTriangleXY`)
//! - `plane_height`, `plane_height_after`, `plane_height_x`
//! - `tris_height` (`Tris_Height`), `records_height` (`Records_Height`)
//! - `build_ground_decal` (`Decal_Build`)
//! - `build_object_decal` (`Decal_BuildOnObjects`, with intentional OOB
//!   guard `e + 2 < rows` fixing the retail off-by-one when `e == rows - 2`).

use openkor_math::{Mat3x4, Plane, Vec3, safe_acos, safe_sqrt};

use crate::{ge_or_unordered, le_or_unordered, lt_or_unordered, v3};

const EPSILON: f64 = f64::from_bits(0x3e80_0000_0000_0000); // 2^-23 (g_epsilon)
/// Retail `-9999.9f` vertical-plane / missing-height sentinel (`g_noHeight` / `g_dm6503d0`).
pub const NO_HEIGHT_F32: f32 = f32::from_bits(0xc61c_3f9a);
const TRI_EPS: f32 = f32::from_bits(0x3400_0000); // 2^-23 (g_ff64c3f0)
const FLIP_EPS: f32 = f32::from_bits(0x3727_c5ac); // 1e-5 (g_dg6503e0)
const SHARP_ANGLE: f64 = f64::from_bits(0x3fd6_5604_1893_74bc); // ~0.34906585 rad (g_dg6503d8)
const ACROSS_STEP: f32 = f32::from_bits(0x3e4c_cccd); // 0.2f (g_dg64c908)
const Z_OFFSET: f32 = f32::from_bits(0x3dcc_cccd); // 0.1f (g_dg64c304)
const MEAN_H_TOL: f64 = f64::from_bits(0x4008_0000_0000_0000); // 3.0 (g_dm64b788)
const QUARTER_F32: f32 = f32::from_bits(0x3e80_0000); // 0.25f (g_dm64c334)
const SHARP_E1: f32 = f32::from_bits(0x3df5_c28f); // 0.12f (g_dm6503d4)
const SHARP_E2: f32 = f32::from_bits(0x3d75_c28f); // 0.06f (g_dm64d6a8)

/// Maximum vertices that fit in a retail `FfDecalMesh` (`6912 / 32 = 216`, i.e. 36 rows × 6 cols).
pub const MAX_DECAL_VERTS: usize = 216;
/// Maximum projected mesh triangles collected by `Decal_BuildOnObjects`.
pub const MAX_DECAL_TRIS: usize = 40;

/// Contact/surface point+normal record (`WorldQuery::point52` & `normal64`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SurfaceRecord {
    pub point: [f32; 3],
    pub normal: [f32; 3],
}

/// Projected 2D triangle plus its source plane and inverse object frame (`Tris_Height`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalTri {
    pub xs: [f32; 3],
    pub ys: [f32; 3],
    pub plane: [f32; 4],
    pub inv_mat: Mat3x4,
}

/// 32-byte decal mesh vertex (`pos`, `normal`, `u` = across `j * 0.2`, `v` = along `i / (rows - 1)`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DecalVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub u: f32,
    pub v: f32,
}

/// 2D point-in-triangle test matching `Point_InTriangleXY` with exact mixed
/// `f64`/`f32` diff rounding (`z1` direct `f64`, `z2`/`z3` `f32`-rounded edges before `f64` cross).
#[must_use]
pub fn point_in_triangle_xy(x: f32, y: f32, xs: [f32; 3], ys: [f32; 3]) -> bool {
    let (ax, ay, bx, by, cx, cy) = (xs[0], ys[0], xs[1], ys[1], xs[2], ys[2]);
    let z1 = ((f64::from(by) - f64::from(ay)) * (f64::from(x) - f64::from(ax))
        - (f64::from(y) - f64::from(ay)) * (f64::from(bx) - f64::from(ax))) as f32;
    let ex = (f64::from(cx) - f64::from(bx)) as f32;
    let ey = (f64::from(cy) - f64::from(by)) as f32;
    let dx = (f64::from(x) - f64::from(bx)) as f32;
    let dy = (f64::from(y) - f64::from(by)) as f32;
    let z2 = (f64::from(dx) * f64::from(ey) - f64::from(dy) * f64::from(ex)) as f32;
    let acx = (f64::from(ax) - f64::from(cx)) as f32;
    let acy = (f64::from(ay) - f64::from(cy)) as f32;
    let pcx = (f64::from(x) - f64::from(cx)) as f32;
    let pcy = (f64::from(y) - f64::from(cy)) as f32;
    let z3 = (f64::from(pcx) * f64::from(acy) - f64::from(pcy) * f64::from(acx)) as f32;
    z1 <= TRI_EPS && z2 <= TRI_EPS && z3 <= TRI_EPS
}

/// Height `z` on plane `a*x + b*y + c*z + d = 0` at `(x, y)`, or `f64::from(NO_HEIGHT_F32)`
/// when `!(|c| > EPSILON)` (`Plane_Height`).
#[must_use]
pub fn plane_height(x: f32, y: f32, a: f32, b: f32, c: f32, d: f32) -> f64 {
    if le_or_unordered(f64::from(c).abs(), EPSILON) {
        return f64::from(NO_HEIGHT_F32);
    }
    -((f64::from(a) * f64::from(x) + f64::from(b) * f64::from(y) + f64::from(d)) / f64::from(c))
}

/// Transforms `plane` by `mat` and evaluates its height at `(x, y)` (`Plane_HeightAfter`).
#[must_use]
pub fn plane_height_after(x: f32, y: f32, plane: [f32; 4], mat: &Mat3x4) -> f64 {
    let p = Plane::new(Vec3::new(plane[0], plane[1], plane[2]), plane[3]).transform(mat);
    plane_height(x, y, p.normal.x, p.normal.y, p.normal.z, p.d)
}

/// Retail `Plane_HeightX` : evaluates `-(((x * p[0] + p[3]) + p[1]) / p[2])`
/// (faithfully preserving the original 2003 quirk where `y` is unused and `p[1]` is added raw).
#[must_use]
pub fn plane_height_x(x: f32, p: [f32; 4]) -> f64 {
    if le_or_unordered(f64::from(p[2]).abs(), EPSILON) {
        return f64::from(NO_HEIGHT_F32);
    }
    -((f64::from(x) * f64::from(p[0]) + f64::from(p[3]) + f64::from(p[1])) / f64::from(p[2]))
}

/// Returns height of `(x, y)` on the first triangle containing it (`Tris_Height`).
#[must_use]
pub fn tris_height(x: f32, y: f32, tris: &[DecalTri]) -> Option<f32> {
    for tri in tris {
        if point_in_triangle_xy(x, y, tri.xs, tri.ys) {
            return Some(plane_height_after(x, y, tri.plane, &tri.inv_mat) as f32);
        }
    }
    None
}

/// Evaluates height at `(x, y)` on the plane of the nearest XY surface record
/// (`Records_Height`). Guards empty `records` by returning `NO_HEIGHT_F32`.
#[must_use]
pub fn records_height(x: f32, y: f32, records: &[SurfaceRecord]) -> f64 {
    if records.is_empty() {
        return f64::from(NO_HEIGHT_F32);
    }
    let mut best = 0usize;
    let mut best_dist = f32::from_bits(0x7f7f_ffff);
    for (i, rec) in records.iter().enumerate() {
        let dx = f64::from(x) - f64::from(rec.point[0]);
        let dy = f64::from(y) - f64::from(rec.point[1]);
        let dist = safe_sqrt(dx * dx + dy * dy);
        if lt_or_unordered(dist, f64::from(best_dist)) {
            best_dist = dist as f32;
            best = i;
        }
    }
    let r = &records[best];
    let d = -((f64::from(r.normal[2]) * f64::from(r.point[2])
        + f64::from(r.normal[1]) * f64::from(r.point[1]))
        + f64::from(r.normal[0]) * f64::from(r.point[0])) as f32;
    plane_height(x, y, r.normal[0], r.normal[1], r.normal[2], d)
}

// ---------------------------------------------------------------------------
// Decal_Build (ground decal, exact f32/f64 rounding matching)

#[inline]
fn dg_lean(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dz = a[2] - b[2];
    let d = Vec3::new(a[0] - b[0], a[1] - b[1], dz);
    (f64::from(dz).abs() / d.length()) as f32
}

#[inline]
fn dg_unit(e: &mut Vec3, len: f32, o: Vec3, flip: bool) {
    if len < 1.0 {
        let v = Vec3::new(o.y - 0.0, 0.0 - o.x, 0.0);
        let l = v.length() as f32;
        let u = v / l;
        *e = if flip { Vec3::new(-u.x, -u.y, -u.z) } else { u };
    } else {
        e.x /= len;
        e.y /= len;
        e.z /= len;
    }
}

/// Builds the `6 * rows` vertex grid for a ground decal (`Decal_Build`).
///
/// `terrain_height` returns `f64` (matching `Terrain_HeightAt`); this builder explicitly
/// truncates terrain height to `f32` before adding `0.1f`, preserving `force_feedback.cpp:2203`.
pub fn build_ground_decal<F>(
    corners: [[f32; 3]; 4],
    rows: u32,
    k: f32,
    records: &[SurfaceRecord],
    use_terrain: bool,
    mut terrain_height: F,
    out_verts: &mut [DecalVertex],
) -> bool
where
    F: FnMut(f32, f32) -> f64,
{
    let n = records.len();
    if n == 0 || n > 15 {
        return false;
    }
    let Some(vert_count) = (rows as usize).checked_mul(6) else {
        return false;
    };
    if vert_count > out_verts.len() {
        return false;
    }

    let c0 = corners[0];
    let c1 = corners[1];
    let c2 = corners[2];
    let c3 = corners[3];

    let mut p0 = Vec3::new(c0[0], c0[1], 0.0);
    let mut p1 = Vec3::new(c1[0], c1[1], 0.0);
    let mut p2 = Vec3::new(c2[0], c2[1], 0.0);

    let a_vec = Vec3::new(p2.x - p0.x, p2.y - p0.y, 0.0);
    let la = a_vec.length() as f32;
    let da = a_vec / la;
    let b_vec = Vec3::new(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    let lb = b_vec.length() as f32;
    let db = b_vec / lb;
    let nz = db.x * da.y - da.x * db.y;
    let n_z = -nz;
    let ang = safe_acos(f64::from(n_z)) as f32;
    let flip = n_z > FLIP_EPS;

    let mut e1_flag = c0[2] > c2[2];
    let mut e2_flag = c0[2] < c2[2];
    if flip {
        e1_flag = !e1_flag;
        e2_flag = !e2_flag;
    }
    let r1 = dg_lean(c0, c2);
    let k172 = if e1_flag { r1 * k } else { 0.0 };
    let k176 = if e2_flag { r1 * k } else { 0.0 };

    let mut f1_flag = c2[2] <= c3[2];
    let mut f2_flag = ge_or_unordered(c2[2], c3[2]);
    if flip {
        f1_flag = !f1_flag;
        f2_flag = !f2_flag;
    }
    let r2 = dg_lean(c2, c3);
    let k180 = if f2_flag { r2 * k } else { 0.0 };
    let k184 = if f1_flag { r2 * k } else { 0.0 };

    let mut e1 = Vec3::new(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    let mut e2 = Vec3::new(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
    let l1_init = e1.length() as f32;
    let l2_init = e2.length() as f32;
    dg_unit(&mut e1, l1_init, e2, flip);
    dg_unit(&mut e2, l2_init, e1, flip);

    p0 = Vec3::new(
        (p0.x - e2.x * k172) - e1.x * k180,
        (p0.y - e2.y * k172) - e1.y * k180,
        (p0.z - e2.z * k172) - e1.z * k180,
    );
    p1 = Vec3::new(
        e1.x * k184 + (p1.x - e2.x * k172),
        e1.y * k184 + (p1.y - e2.y * k172),
        e1.z * k184 + (p1.z - e2.z * k172),
    );
    p2 = Vec3::new(
        (e2.x * k176 + p2.x) - e1.x * k180,
        (e2.y * k176 + p2.y) - e1.y * k180,
        (e2.z * k176 + p2.z) - e1.z * k180,
    );

    e1 = Vec3::new(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    e2 = Vec3::new(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);

    if f64::from(ang) < SHARP_ANGLE {
        let t1 = e2.scale(0.06);
        let t2 = e1.scale(0.12);
        p0 = (p0 - t2) - t1;
        p1 = (p1 + t2) - t1;
        p2 = (p2 - t2) + t1;
        e1 = p1 - p0;
        e2 = p2 - p0;
    }

    let l1 = e1.length() as f32;
    let l2 = e2.length() as f32;
    e1 /= l1;
    e2 /= l2;

    let across = l1 * ACROSS_STEP;
    let last = i64::from(rows.wrapping_sub(1)) as f32;
    let step = l2 / last;

    if rows == 0 {
        return true;
    }

    for i in 0..rows {
        let fi = i64::from(i) as f32;
        let u_along = fi / last;
        for j in 0..6u32 {
            let fj = i64::from(j) as f32;
            let vv = fj * ACROSS_STEP;
            let m1 = e2.scale(step);
            let m2 = m1.scale(fi);
            let m3 = e1.scale(across);
            let m4 = m3.scale(fj);
            let pos = (p0 + m4) + m2;
            let z = if use_terrain {
                f64::from(terrain_height(pos.x, pos.y) as f32)
            } else {
                records_height(pos.x, pos.y, records)
            };
            let idx = (i as usize) * 6 + (j as usize);
            out_verts[idx] = DecalVertex {
                pos: [pos.x, pos.y, (z + f64::from(Z_OFFSET)) as f32],
                normal: [0.0, 0.0, 1.0],
                u: vv,
                v: u_along,
            };
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Decal_BuildOnObjects (exact f64/f32 rounding matching + OOB guard)

#[inline]
fn dm_lean(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    let dz = f64::from(a[2]) - f64::from(b[2]);
    let dzf = dz as f32;
    let l = safe_sqrt(dx * dx + f64::from(dzf) * f64::from(dzf) + dy * dy);
    dz.abs() / l
}

#[inline]
fn dm_unit(x: f64, y: f64) -> [f32; 3] {
    let v = Vec3::new(x as f32, y as f32, 0.0);
    let l = v.length();
    [
        (f64::from(v.x) / l) as f32,
        (f64::from(v.y) / l) as f32,
        (f64::from(v.z) / l) as f32,
    ]
}

#[inline]
fn dm_obj_height(x: f32, y: f32, records: &[SurfaceRecord]) -> f32 {
    (records_height(x, y, records) + f64::from(Z_OFFSET)) as f32
}

/// Builds the `6 * rows` vertex grid for a decal resting on mesh objects, terrain, and/or
/// planes (`Decal_BuildOnObjects`).
///
/// Preserves every float/double precision distinction from `Decal_Build` (including `f64`
/// terrain height addition and post-offset `NO_HEIGHT_F32` plane check), while safely
/// guarding the start-gap 3-row lookahead with `e + 2 < rows` so `e == rows - 2` never panics.
#[allow(clippy::too_many_arguments)]
pub fn build_object_decal<F>(
    corners: [[f32; 3]; 4],
    rows: u32,
    k: f32,
    records: &[SurfaceRecord],
    hit_zs: &[f32],
    tris: &[DecalTri],
    plane_x: Option<[f32; 4]>,
    has_terrain: bool,
    mut terrain_height: F,
    out_verts: &mut [DecalVertex],
) -> bool
where
    F: FnMut(f32, f32) -> f64,
{
    let n = records.len();
    if n == 0 || n >= 40 || hit_zs.len() < n {
        return false;
    }
    let Some(vert_count) = (rows as usize).checked_mul(6) else {
        return false;
    };
    if vert_count > out_verts.len() {
        return false;
    }

    let c0 = corners[0];
    let c1 = corners[1];
    let c2 = corners[2];
    let c3 = corners[3];

    let avg = ((f64::from(c1[2]) + f64::from(c2[2]) + f64::from(c3[2]) + f64::from(c0[2]))
        * f64::from(QUARTER_F32)) as f32;
    for &hz in &hit_zs[..n] {
        if (f64::from(hz) - f64::from(avg)).abs() > MEAN_H_TOL {
            return false;
        }
    }

    let p0 = [c0[0], c0[1], 0.0_f32];
    let p1 = [c1[0], c1[1], 0.0_f32];
    let p2 = [c2[0], c2[1], 0.0_f32];
    let ax = (f64::from(p2[0]) - f64::from(p0[0])) as f32;
    let ay = (f64::from(p2[1]) - f64::from(p0[1])) as f32;
    let bx = (f64::from(p1[0]) - f64::from(p0[0])) as f32;
    let by = (f64::from(p1[1]) - f64::from(p0[1])) as f32;

    let da = dm_unit(f64::from(ax), f64::from(ay));
    let db = dm_unit(f64::from(bx), f64::from(by));
    let nz = (f64::from(db[0]) * f64::from(da[1]) - f64::from(da[0]) * f64::from(db[1])) as f32;
    let n_z = (-f64::from(nz)) as f32;
    let ang = safe_acos(f64::from(n_z)) as f32;
    let flip = n_z > FLIP_EPS;

    let mut e1_flag = c0[2] > c2[2];
    let mut e2_flag = c0[2] < c2[2];
    if flip {
        e1_flag = !e1_flag;
        e2_flag = !e2_flag;
    }
    let r1 = dm_lean(c0, c2);
    let k172 = if e1_flag {
        (r1 * f64::from(k)) as f32
    } else {
        0.0
    };
    let k176 = if e2_flag {
        (r1 * f64::from(k)) as f32
    } else {
        0.0
    };

    let mut f1_flag = c2[2] <= c3[2];
    let mut f2_flag = ge_or_unordered(c2[2], c3[2]);
    if flip {
        f1_flag = !f1_flag;
        f2_flag = !f2_flag;
    }
    let r2 = dm_lean(c2, c3);
    let k180 = if f2_flag {
        (r2 * f64::from(k)) as f32
    } else {
        0.0
    };
    let k184 = if f1_flag {
        (r2 * f64::from(k)) as f32
    } else {
        0.0
    };

    let mut e1 = [bx, by, 0.0_f32];
    let mut e2 = [ax, ay, 0.0_f32];
    let l1_d = safe_sqrt(f64::from(bx) * f64::from(bx) + f64::from(by) * f64::from(by));
    let l2_f = safe_sqrt(f64::from(ax) * f64::from(ax) + f64::from(ay) * f64::from(ay)) as f32;

    if l1_d < 1.0 {
        e1 = dm_unit(f64::from(ay), -f64::from(ax));
        if flip {
            for c in &mut e1 {
                *c = (-f64::from(*c)) as f32;
            }
        }
    } else {
        for c in &mut e1 {
            *c = (f64::from(*c) / l1_d) as f32;
        }
    }

    if l2_f < 1.0 {
        e2 = dm_unit(f64::from(e1[1]) - 0.0, 0.0 - f64::from(e1[0]));
        if flip {
            for c in &mut e2 {
                *c = (-f64::from(*c)) as f32;
            }
        }
    } else {
        for c in &mut e2 {
            *c = (f64::from(*c) / f64::from(l2_f)) as f32;
        }
    }

    let t1x = (f64::from(e1[0]) * f64::from(k180)) as f32;
    let t1y = (f64::from(k180) * f64::from(e1[1])) as f32;
    let t1z = (f64::from(k180) * f64::from(e1[2])) as f32;
    let ux = f64::from(e2[0]) * f64::from(k172);
    let uy = (f64::from(k172) * f64::from(e2[1])) as f32;
    let uz = (f64::from(k172) * f64::from(e2[2])) as f32;
    let mut q0 = [
        ((f64::from(p0[0]) - ux) - f64::from(t1x)) as f32,
        (f64::from((f64::from(p0[1]) - f64::from(uy)) as f32) - f64::from(t1y)) as f32,
        (f64::from((-f64::from(uz)) as f32) - f64::from(t1z)) as f32,
    ];

    let t2x = (f64::from(e1[0]) * f64::from(k184)) as f32;
    let t2y = (f64::from(k184) * f64::from(e1[1])) as f32;
    let t2z = (f64::from(k184) * f64::from(e1[2])) as f32;
    let mut q1 = [
        ((f64::from(p1[0]) - ux) + f64::from(t2x)) as f32,
        (f64::from((f64::from(p1[1]) - f64::from(uy)) as f32) + f64::from(t2y)) as f32,
        (f64::from((-f64::from(uz)) as f32) + f64::from(t2z)) as f32,
    ];

    let vx = f64::from(e2[0]) * f64::from(k176);
    let vy = (f64::from(k176) * f64::from(e2[1])) as f32;
    let vz = (f64::from(k176) * f64::from(e2[2])) as f32;
    let mut q2 = [
        (f64::from(p2[0]) + vx - f64::from(t1x)) as f32,
        (f64::from((f64::from(vy) + f64::from(p2[1])) as f32) - f64::from(t1y)) as f32,
        (f64::from(vz) - f64::from(t1z)) as f32,
    ];

    for t in 0..3 {
        e1[t] = (f64::from(q1[t]) - f64::from(q0[t])) as f32;
        e2[t] = (f64::from(q2[t]) - f64::from(q0[t])) as f32;
    }

    if f64::from(ang) < SHARP_ANGLE {
        let ax2 = f64::from(e2[0]) * f64::from(SHARP_E2);
        let ay2 = (f64::from(e2[1]) * f64::from(SHARP_E2)) as f32;
        let az2 = (f64::from(e2[2]) * f64::from(SHARP_E2)) as f32;
        let bx2 = f64::from(e1[0]) * f64::from(SHARP_E1);
        let by2 = (f64::from(e1[1]) * f64::from(SHARP_E1)) as f32;
        let bz2 = (f64::from(e1[2]) * f64::from(SHARP_E1)) as f32;
        let bxf = bx2 as f32;

        q0[0] = ((f64::from(q0[0]) - bx2) - ax2) as f32;
        q0[1] = (f64::from((f64::from(q0[1]) - f64::from(by2)) as f32) - f64::from(ay2)) as f32;
        q0[2] = (f64::from((f64::from(q0[2]) - f64::from(bz2)) as f32) - f64::from(az2)) as f32;

        let s1x = (f64::from(bxf) + f64::from(q1[0])) as f32;
        let s1y = (f64::from(by2) + f64::from(q1[1])) as f32;
        let s1z = f64::from(bz2) + f64::from(q1[2]);
        q1[0] = (f64::from(s1x) - ax2) as f32;
        q1[1] = (f64::from(s1y) - f64::from(ay2)) as f32;
        q1[2] = (s1z - f64::from(az2)) as f32;

        let a2 = [
            (f64::from(e2[0]) * f64::from(SHARP_E2)) as f32,
            (f64::from(e2[1]) * f64::from(SHARP_E2)) as f32,
            (f64::from(e2[2]) * f64::from(SHARP_E2)) as f32,
        ];
        let b2 = [
            (f64::from(e1[0]) * f64::from(SHARP_E1)) as f32,
            (f64::from(e1[1]) * f64::from(SHARP_E1)) as f32,
            (f64::from(e1[2]) * f64::from(SHARP_E1)) as f32,
        ];
        let tt = [
            (f64::from(q2[0]) - f64::from(b2[0])) as f32,
            (f64::from(q2[1]) - f64::from(b2[1])) as f32,
            (f64::from(q2[2]) - f64::from(b2[2])) as f32,
        ];
        q2[0] = (f64::from(a2[0]) + f64::from(tt[0])) as f32;
        q2[1] = (f64::from(a2[1]) + f64::from(tt[1])) as f32;
        q2[2] = (f64::from(a2[2]) + f64::from(tt[2])) as f32;

        for t in 0..3 {
            e1[t] = (f64::from(q1[t]) - f64::from(q0[t])) as f32;
            e2[t] = (f64::from(q2[t]) - f64::from(q0[t])) as f32;
        }
    }

    let l1 = v3(e1).length() as f32;
    let l2 = v3(e2).length();
    for c in &mut e1 {
        *c = (f64::from(*c) / f64::from(l1)) as f32;
    }
    for c in &mut e2 {
        *c = (f64::from(*c) / l2) as f32;
    }

    let across = (f64::from(l1) * f64::from(ACROSS_STEP)) as f32;
    let last = i64::from(rows.wrapping_sub(1)) as f32;
    let step = (l2 / f64::from(last)) as f32;

    if rows == 0 {
        return true;
    }

    for i in 0..rows {
        let fi = i64::from(i) as f32;
        let u_along = (f64::from(fi) / f64::from(last)) as f32;
        for j in 0..6u32 {
            let m1 = [
                (f64::from(e2[0]) * f64::from(step)) as f32,
                (f64::from(step) * f64::from(e2[1])) as f32,
                (f64::from(step) * f64::from(e2[2])) as f32,
            ];
            let m2 = [
                (f64::from(m1[0]) * f64::from(fi)) as f32,
                (f64::from(fi) * f64::from(m1[1])) as f32,
                (f64::from(fi) * f64::from(m1[2])) as f32,
            ];
            let m3 = [
                (f64::from(e1[0]) * f64::from(across)) as f32,
                (f64::from(across) * f64::from(e1[1])) as f32,
                (f64::from(across) * f64::from(e1[2])) as f32,
            ];
            let fj = i64::from(j) as f32;
            let m4 = [
                (f64::from(m3[0]) * f64::from(fj)) as f32,
                (f64::from(fj) * f64::from(m3[1])) as f32,
                (f64::from(fj) * f64::from(m3[2])) as f32,
            ];
            let s1 = [
                (f64::from(m4[0]) + f64::from(q0[0])) as f32,
                (f64::from(m4[1]) + f64::from(q0[1])) as f32,
                (f64::from(q0[2]) + f64::from(m4[2])) as f32,
            ];
            let idx = (i as usize) * 6 + (j as usize);
            out_verts[idx] = DecalVertex {
                pos: [
                    (f64::from(m2[0]) + f64::from(s1[0])) as f32,
                    (f64::from(m2[1]) + f64::from(s1[1])) as f32,
                    (f64::from(m2[2]) + f64::from(s1[2])) as f32,
                ],
                normal: [0.0, 0.0, 1.0],
                u: (f64::from(fj) * f64::from(ACROSS_STEP)) as f32,
                v: u_along,
            };
        }
    }

    let mut missing = false;
    for vert in &mut out_verts[..vert_count] {
        let vx = vert.pos[0];
        let vy = vert.pos[1];
        if let Some(h) = tris_height(vx, vy, tris) {
            vert.pos[2] = (f64::from(h) + f64::from(Z_OFFSET)) as f32;
        } else if has_terrain {
            // Preserves f64 terrain height addition without intermediate f32 truncation.
            vert.pos[2] = (terrain_height(vx, vy) + f64::from(Z_OFFSET)) as f32;
        } else if let Some(pl) = plane_x {
            // Preserves exact retail post-offset comparison against NO_HEIGHT_F32.
            vert.pos[2] = (plane_height_x(vx, pl) + f64::from(Z_OFFSET)) as f32;
            if vert.pos[2] == NO_HEIGHT_F32 {
                missing = true;
            }
        } else {
            vert.pos[2] = NO_HEIGHT_F32;
            missing = true;
        }
    }

    if !missing {
        return true;
    }

    let rows_us = rows as usize;
    for col in 0..6usize {
        let mut i = 0usize;
        while i < rows_us {
            if out_verts[i * 6 + col].pos[2] != NO_HEIGHT_F32 {
                i += 1;
                continue;
            }
            let mut e = i;
            while e < rows_us && out_verts[e * 6 + col].pos[2] == NO_HEIGHT_F32 {
                e += 1;
            }
            if (e == rows_us && i <= 1) || (i == 0 && e == rows_us - 1) {
                for r in 0..rows_us {
                    let v = &mut out_verts[r * 6 + col];
                    v.pos[2] = dm_obj_height(v.pos[0], v.pos[1], records);
                }
                break;
            }

            let (from, to, zf, zt) = if e == rows_us {
                // Gap reaching the end: extrapolate from last 2 (or 3) rows before `i`.
                let from = i - 1;
                let to = rows_us - 1;
                let cell_b = out_verts[(i - 2) * 6 + col];
                let mut zb = cell_b.pos[2];
                let mut za = out_verts[(i - 1) * 6 + col].pos[2];
                if zb == NO_HEIGHT_F32 {
                    zb = dm_obj_height(cell_b.pos[0], cell_b.pos[1], records);
                }
                if from > 1 {
                    let cell_c = out_verts[(i - 3) * 6 + col];
                    let zc = if cell_c.pos[2] == NO_HEIGHT_F32 {
                        records_height(cell_c.pos[0], cell_c.pos[1], records) + f64::from(Z_OFFSET)
                    } else {
                        f64::from(cell_c.pos[2])
                    };
                    if (f64::from(za) - f64::from(zb)).abs() > (zc - f64::from(zb)).abs() {
                        za = zb;
                        zb = zc as f32;
                    }
                }
                let zf = za;
                let zt = ((f64::from(za) - f64::from(zb)) * f64::from((to - from) as i32)
                    + f64::from(za)) as f32;
                (from, to, zf, zt)
            } else if i == 0 {
                // Gap from the start: extrapolate back from first 2 (or 3) rows after `e`.
                let from = 0usize;
                let to = e;
                let mut za = out_verts[e * 6 + col].pos[2];
                let cell_b = out_verts[(e + 1) * 6 + col];
                let mut zb = cell_b.pos[2];
                if zb == NO_HEIGHT_F32 {
                    zb = dm_obj_height(cell_b.pos[0], cell_b.pos[1], records);
                }
                // Intentional safety fix for retail off-by-one (`e < rows - 1`),
                // which read row `e + 2` out of bounds whenever `e == rows - 2`.
                if e + 2 < rows_us {
                    let cell_c = out_verts[(e + 2) * 6 + col];
                    let zc = if cell_c.pos[2] == NO_HEIGHT_F32 {
                        records_height(cell_c.pos[0], cell_c.pos[1], records) + f64::from(Z_OFFSET)
                    } else {
                        f64::from(cell_c.pos[2])
                    };
                    if (f64::from(za) - f64::from(zb)).abs() > (zc - f64::from(zb)).abs() {
                        za = zb;
                        zb = zc as f32;
                    }
                }
                let zt = za;
                let zf =
                    ((f64::from(za) - f64::from(zb)) * f64::from(e as i32) + f64::from(za)) as f32;
                (from, to, zf, zt)
            } else {
                let from = i - 1;
                let to = e;
                (
                    from,
                    to,
                    out_verts[from * 6 + col].pos[2],
                    out_verts[to * 6 + col].pos[2],
                )
            };

            if from >= to {
                return false;
            }
            let span = ((to - from) as i64) as f64;
            let d = f64::from(zt) - f64::from(zf);
            for r in from..=to {
                out_verts[r * 6 + col].pos[2] =
                    (((r - from) as i64) as f64 / span * d + f64::from(zf)) as f32;
            }
            i = to + 1;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_quad() -> [[f32; 3]; 4] {
        [
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
            [0.0, 4.0, 2.0],
            [2.0, 4.0, 2.0],
        ]
    }

    #[test]
    fn point_in_triangle_and_plane_heights_match_retail() {
        // CCW triangle in XY: (0,0)-(4,0)-(0,4) has z1,z2,z3 <= 0 for interior points
        assert!(point_in_triangle_xy(
            1.0,
            1.0,
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 4.0]
        ));
        assert!(!point_in_triangle_xy(
            3.0,
            3.0,
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 4.0]
        ));
        assert!(!point_in_triangle_xy(
            f32::NAN,
            1.0,
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 4.0]
        ));

        // Vertical plane -> NO_HEIGHT_F32 promoted to f64
        assert_eq!(
            plane_height(1.0, 2.0, 1.0, 0.0, 0.0, 5.0),
            f64::from(NO_HEIGHT_F32)
        );
        // Horizontal plane z = 3.5 (0x + 0y + 1z - 3.5 = 0)
        assert!((plane_height(1.0, 2.0, 0.0, 0.0, 1.0, -3.5) - 3.5).abs() < 1e-9);
        assert!(
            (plane_height_after(1.0, 2.0, [0.0, 0.0, 1.0, -3.5], &Mat3x4::IDENTITY) - 3.5).abs()
                < 1e-6
        );

        // Plane_HeightX preserves retail formula: -((x*p0 + p3 + p1) / p2)
        let hx = plane_height_x(2.0, [0.5, 1.0, 1.0, -5.0]);
        assert!((hx - 3.0).abs() < 1e-9);
        assert_eq!(
            plane_height_x(2.0, [1.0, 0.0, 0.0, 0.0]),
            f64::from(NO_HEIGHT_F32)
        );
    }

    #[test]
    fn tris_height_and_records_height_handle_empty_and_nan() {
        assert_eq!(records_height(0.0, 0.0, &[]), f64::from(NO_HEIGHT_F32));

        let recs = [
            SurfaceRecord {
                point: [0.0, 0.0, 5.0],
                normal: [0.0, 0.0, 1.0],
            },
            SurfaceRecord {
                point: [10.0, 10.0, 9.0],
                normal: [0.0, 0.0, 1.0],
            },
        ];
        assert!((records_height(0.5, 0.5, &recs) - 5.0).abs() < 1e-6);
        assert!((records_height(9.5, 9.5, &recs) - 9.0).abs() < 1e-6);

        // NaN point record updates best via lt_or_unordered (matching !(dist >= bestDist))
        let nan_recs = [
            SurfaceRecord {
                point: [0.0, 0.0, 5.0],
                normal: [0.0, 0.0, 1.0],
            },
            SurfaceRecord {
                point: [f32::NAN, 0.0, 7.0],
                normal: [0.0, 0.0, 1.0],
            },
        ];
        assert!((records_height(0.5, 0.5, &nan_recs)).is_nan());

        let tris = [DecalTri {
            xs: [0.0, 4.0, 0.0],
            ys: [0.0, 0.0, 4.0],
            plane: [0.0, 0.0, 1.0, -6.0],
            inv_mat: Mat3x4::IDENTITY,
        }];
        assert!((tris_height(1.0, 1.0, &tris).unwrap() - 6.0).abs() < 1e-5);
        assert_eq!(tris_height(5.0, 5.0, &tris), None);
    }

    #[test]
    fn build_ground_decal_handles_rows_0_1_16_and_f32_terrain_truncation() {
        let recs = [SurfaceRecord {
            point: [1.0, 2.0, 2.0],
            normal: [0.0, 0.0, 1.0],
        }];
        let mut verts = [DecalVertex::default(); MAX_DECAL_VERTS];

        assert!(build_ground_decal(
            flat_quad(),
            0,
            0.2,
            &recs,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!(build_ground_decal(
            flat_quad(),
            1,
            0.2,
            &recs,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!(build_ground_decal(
            flat_quad(),
            16,
            0.2,
            &recs,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!((verts[0].pos[2] - 2.1).abs() < 1e-5);

        // Verify terrain_height f32 truncation before +0.1f vs f64 addition
        let terrain_val = 100000.0001_f64;
        assert!(build_ground_decal(
            flat_quad(),
            2,
            0.2,
            &recs,
            true,
            |_, _| terrain_val,
            &mut verts
        ));
        let expected_ground = (f64::from(terrain_val as f32) + f64::from(Z_OFFSET)) as f32;
        assert_eq!(verts[0].pos[2].to_bits(), expected_ground.to_bits());

        // Rejects capacity overflow cleanly
        assert!(!build_ground_decal(
            flat_quad(),
            40,
            0.2,
            &recs,
            false,
            |_, _| 0.0,
            &mut verts
        ));
    }

    #[test]
    fn build_object_decal_handles_start_gap_oob_guard_vertical_plane_and_gaps() {
        let recs = [SurfaceRecord {
            point: [1.0, 2.0, 2.0],
            normal: [0.0, 0.0, 1.0],
        }];
        let hit_zs = [2.0_f32];
        let mut verts = [DecalVertex::default(); MAX_DECAL_VERTS];

        // Mean-height gate rejection (> 3.0m)
        assert!(!build_object_decal(
            flat_quad(),
            4,
            0.2,
            &recs,
            &[10.0],
            &[],
            None,
            false,
            |_, _| 0.0,
            &mut verts
        ));

        // Start-gap OOB boundary: rows = 3, CCW triangle only covers rows 1..2 (y >= 1.5),
        // so row 0 is missing => i = 0, e = 1 == rows - 2! Must not panic OOB.
        let top_tri = [DecalTri {
            xs: [-5.0, 10.0, -5.0],
            ys: [1.5, 1.5, 10.0],
            plane: [0.0, 0.0, 1.0, -3.0],
            inv_mat: Mat3x4::IDENTITY,
        }];
        assert!(build_object_decal(
            flat_quad(),
            3,
            0.0,
            &recs,
            &hit_zs,
            &top_tri,
            None,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!(verts[..18].iter().all(|v| v.pos[2].is_finite()));
        // Row 1 & 2 hit the z = 3.0 triangle (+0.1f offset = 3.1), row 0 extrapolated to 3.1
        assert!((verts[6].pos[2] - 3.1).abs() < 1e-4);
        assert!((verts[0].pos[2] - 3.1).abs() < 1e-4);

        // Same boundary with rows = 4, e = 2 == rows - 2 (CCW triangle covers y >= 2.5)
        let top_tri4 = [DecalTri {
            xs: [-5.0, 10.0, -5.0],
            ys: [2.5, 2.5, 10.0],
            plane: [0.0, 0.0, 1.0, -3.0],
            inv_mat: Mat3x4::IDENTITY,
        }];
        assert!(build_object_decal(
            flat_quad(),
            4,
            0.0,
            &recs,
            &hit_zs,
            &top_tri4,
            None,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!(verts[..24].iter().all(|v| v.pos[2].is_finite()));

        // Vertical Plane_HeightX produces (-9999.9 + 0.1) = -9999.8f, which preserves retail
        // post-offset comparison (does NOT trigger missing-gap fill).
        assert!(build_object_decal(
            flat_quad(),
            2,
            0.0,
            &recs,
            &hit_zs,
            &[],
            Some([1.0, 0.0, 0.0, 0.0]),
            false,
            |_, _| 0.0,
            &mut verts
        ));
        let expected_vert_plane = (f64::from(NO_HEIGHT_F32) + f64::from(Z_OFFSET)) as f32;
        assert_eq!(verts[0].pos[2].to_bits(), expected_vert_plane.to_bits());

        // rows == 36 (full 216-vert capacity) succeeds, rows == 37 fails cleanly
        assert!(build_object_decal(
            flat_quad(),
            36,
            0.2,
            &recs,
            &hit_zs,
            &[],
            None,
            true,
            |_, _| 2.0,
            &mut verts
        ));
        assert!(!build_object_decal(
            flat_quad(),
            37,
            0.2,
            &recs,
            &hit_zs,
            &[],
            None,
            true,
            |_, _| 2.0,
            &mut verts
        ));
    }

    #[test]
    fn sharp_angle_short_edges_gap_modes_and_object_f64_terrain_precision() {
        let recs = [SurfaceRecord {
            point: [0.0, 0.0, 2.0],
            normal: [0.0, 0.0, 1.0],
        }];
        let hit_zs = [2.0];
        let mut verts = [DecalVertex::default(); 216];

        // 1. Sharp-angle quad (da=(1,0), db=(0,1) => nz = -1 => n_z = +1 => ang = 0 < SHARP_ANGLE)
        // plus short edges (len < 1.0) exercising both `dg_unit`/`dm_unit` fallbacks and `SHARP_ANGLE` inset.
        let sharp_short = [
            [0.0, 0.0, 2.0],
            [0.0, 0.4, 2.1],
            [0.5, 0.0, 2.2],
            [0.5, 0.4, 2.3],
        ];
        assert!(build_ground_decal(
            sharp_short,
            4,
            0.3,
            &recs,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!(
            verts[..24]
                .iter()
                .all(|v| v.pos.iter().all(|c| c.is_finite()))
        );
        // Inset expands x/y footprint beyond [0, 0.4] x [0, 0.5]
        assert!(verts[0].pos[0] < 0.0 || verts[0].pos[1] < 0.0);

        assert!(build_object_decal(
            sharp_short,
            4,
            0.3,
            &recs,
            &hit_zs,
            &[],
            None,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!(
            verts[..24]
                .iter()
                .all(|v| v.pos.iter().all(|c| c.is_finite()))
        );
        assert!(verts[0].pos[0] < 0.0 || verts[0].pos[1] < 0.0);

        // 2. Start-gap with 3-row slope lookahead (e + 2 < rows): rows = 5, triangle covers y >= 1.5
        // (rows 2, 3, 4 hit sloped plane z = 2.0 + 0.5*y; row 0..1 extrapolate slope backward).
        let sloped_top = [DecalTri {
            xs: [-5.0, 10.0, -5.0],
            ys: [1.5, 1.5, 10.0],
            plane: [0.0, -0.5, 1.0, -2.0], // z = 2.0 + 0.5*y
            inv_mat: Mat3x4::IDENTITY,
        }];
        assert!(build_object_decal(
            flat_quad(),
            5,
            0.0,
            &recs,
            &hit_zs,
            &sloped_top,
            None,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        // Row 2 (y=2.0) -> 3.1, Row 3 (y=3.0) -> 3.6, extrapolated Row 0 (y=0.0) -> 2.1
        assert!((verts[12].pos[2] - 3.1).abs() < 1e-4);
        assert!((verts[18].pos[2] - 3.6).abs() < 1e-4);
        assert!((verts[0].pos[2] - 2.1).abs() < 1e-3);

        // 3. End-gap with from > 1 slope lookahead: rows = 5, bottom strip covers y <= 2.5 (rows 0, 1, 2 hit;
        // rows 3, 4 extrapolate forward). Because 1-ULP rounding makes |za - zb| > |zc - zb|, this also
        // exercises the retail `za = zb; zb = zc` 3-row lookahead swap (`2.1, 2.6, 2.6, 3.1, 3.6`).
        let bot_tris = [
            DecalTri {
                xs: [-5.0, 10.0, 10.0],
                ys: [-5.0, -5.0, 2.5],
                plane: [0.0, -0.5, 1.0, -2.0],
                inv_mat: Mat3x4::IDENTITY,
            },
            DecalTri {
                xs: [-5.0, 10.0, -5.0],
                ys: [-5.0, 2.5, 2.5],
                plane: [0.0, -0.5, 1.0, -2.0],
                inv_mat: Mat3x4::IDENTITY,
            },
        ];
        assert!(build_object_decal(
            flat_quad(),
            5,
            0.0,
            &recs,
            &hit_zs,
            &bot_tris,
            None,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!((verts[0].pos[2] - 2.1).abs() < 1e-4);
        assert!((verts[6].pos[2] - 2.6).abs() < 1e-4);
        assert!((verts[12].pos[2] - 2.6).abs() < 1e-4);
        assert!((verts[18].pos[2] - 3.1).abs() < 1e-3);
        assert!((verts[24].pos[2] - 3.6).abs() < 1e-3);

        // 4. Middle-gap (0 < i < e < rows): rows = 5, bottom strip covers y <= 0.5 (row 0, z=2.0)
        // and top strip covers y >= 3.5 (row 4, z=6.0); middle rows 1..3 interpolate linearly.
        let mid_gap_tris = [
            DecalTri {
                xs: [-5.0, 10.0, 10.0],
                ys: [-5.0, -5.0, 0.5],
                plane: [0.0, 0.0, 1.0, -2.0],
                inv_mat: Mat3x4::IDENTITY,
            },
            DecalTri {
                xs: [-5.0, 10.0, -5.0],
                ys: [-5.0, 0.5, 0.5],
                plane: [0.0, 0.0, 1.0, -2.0],
                inv_mat: Mat3x4::IDENTITY,
            },
            DecalTri {
                xs: [-5.0, 10.0, 10.0],
                ys: [3.5, 3.5, 10.0],
                plane: [0.0, 0.0, 1.0, -6.0],
                inv_mat: Mat3x4::IDENTITY,
            },
            DecalTri {
                xs: [-5.0, 10.0, -5.0],
                ys: [3.5, 10.0, 10.0],
                plane: [0.0, 0.0, 1.0, -6.0],
                inv_mat: Mat3x4::IDENTITY,
            },
        ];
        assert!(build_object_decal(
            flat_quad(),
            5,
            0.0,
            &recs,
            &hit_zs,
            &mid_gap_tris,
            None,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        assert!((verts[0].pos[2] - 2.1).abs() < 1e-4);
        assert!((verts[12].pos[2] - 4.1).abs() < 1e-4); // midpoint row 2
        assert!((verts[24].pos[2] - 6.1).abs() < 1e-4);

        // 5. Full-column fallback (no tri hits any row -> falls back to dm_obj_height = 2.1)
        let miss_tri = [DecalTri {
            xs: [100.0, 110.0, 100.0],
            ys: [100.0, 100.0, 110.0],
            plane: [0.0, 0.0, 1.0, -9.0],
            inv_mat: Mat3x4::IDENTITY,
        }];
        assert!(build_object_decal(
            flat_quad(),
            4,
            0.0,
            &recs,
            &hit_zs,
            &miss_tri,
            None,
            false,
            |_, _| 0.0,
            &mut verts
        ));
        for v in &verts[..24] {
            assert!((v.pos[2] - 2.1).abs() < 1e-4);
        }

        // 6. Distinct f64 terrain precision in build_object_decal (NOT f32-truncated before +Z_OFFSET)
        let terrain_val = 100_000.000_1_f64;
        assert!(build_object_decal(
            flat_quad(),
            2,
            0.0,
            &recs,
            &hit_zs,
            &[],
            None,
            true,
            |_, _| terrain_val,
            &mut verts
        ));
        let expected_f64 = (terrain_val + f64::from(Z_OFFSET)) as f32;
        assert_eq!(verts[0].pos[2].to_bits(), expected_f64.to_bits());
    }
}
