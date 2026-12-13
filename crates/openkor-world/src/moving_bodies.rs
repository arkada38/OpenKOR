//! Pure-Rust autonomous moving-body kinematics, plane geometry, overlap, bounce,
//! ground-step, plane-settling, lying state machine, and body-level stepping.
//!
//! 1:1 original parity for `src/truck/moving_bodies.cpp`
//! with zero OS, scene-graph, vtable, or FFI dependencies.

use openkor_math::{Mat3x4, Vec3, safe_sqrt};

use crate::object_ids::{matrix_from_pose, matrix_to_angles};
use crate::world_math::{solve_quadratic, vec3_reject_from};
use crate::{arr3, ge_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered, v3};

/// Maximum primary contact points stored on a `MovingBody` (`firstPts[20]`).
pub const MAX_BODY_FIRST_POINTS: usize = 20;

/// Maximum secondary/active contact points stored on a `MovingBody` (`activePts[4]`).
pub const MAX_BODY_ACTIVE_POINTS: usize = 4;

/// Maximum collision planes stored on a `MovingBody` (`planes[20]` / `localPlanes[20]`).
pub const MAX_BODY_PLANES: usize = 20;

/// Maximum contacts stored in a `ContactSet` (`[64]`).
pub const MAX_CONTACT_SET: usize = 64;

const EPS_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
const EPS_0_001: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001

// ---------------------------------------------------------------------------
// DamageProgress & BodyLevel_Step

/// Pure damage/animation progress counter (`DamageProgress` without scene pointer).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DamageProgress {
    pub step: i32,
    pub max_step: i32,
    pub part: f32,
    pub rate: f32,
}

impl DamageProgress {
    /// Sets discrete `step` in `0..=max_step` and updates `part = step / max_step`
    /// (`Progress_SetStep`).
    pub fn set_step(&mut self, step: i32) {
        if step < 0 || step > self.max_step {
            return;
        }
        self.step = step;
        self.part = (f64::from(step) / f64::from(self.max_step)) as f32;
    }

    /// Sets normalized `part` in `[0.0, 1.0]` and updates `step = floor(max_step * part)`
    /// (`Progress_SetPart`).
    pub fn set_part(&mut self, part: f32) {
        if lt_or_unordered(part, 0.0) || part > 1.0 {
            return;
        }
        self.part = part;
        self.step = (f64::from(self.max_step) * f64::from(part)) as i32;
    }

    /// Advances `part` by `dt * rate` clamped to `1.0` and recomputes `step`
    /// (`Progress_Advance`).
    pub fn advance(&mut self, dt: f32) {
        let part = f64::from(dt) * f64::from(self.rate) + f64::from(self.part);
        self.part = part as f32;
        if part > 1.0 {
            self.part = 1.0;
        }
        self.step = (f64::from(self.max_step) * f64::from(self.part)) as i32;
    }

    /// Advances element `index` in `items` and increments `changed`/`finished`
    /// counters when the discrete step advances or reaches `max_step`
    /// (`Progresses_Advance`).
    pub fn advance_indexed(
        items: &mut [Self],
        index: isize,
        dt: f32,
        changed: &mut i32,
        finished: &mut i32,
    ) -> bool {
        if items.is_empty() || index < 0 || (index as usize) >= items.len() {
            return false;
        }
        let item = &mut items[index as usize];
        let prev = item.step;
        item.advance(dt);
        if item.step == prev {
            return false;
        }
        *changed += 1;
        if item.step == item.max_step {
            *finished += 1;
        }
        true
    }
}

/// Steps a signed body level (`part` in `[-1.0, 1.0]`, discrete `step`, `max_step`)
/// by `*amount` at `rate` (`BodyLevel_Step`).
///
/// Returns `true` when `*amount` was fully consumed (zeroed), `false` otherwise.
/// Preserves exact `f32` `qf > 0` (`amount > 0`) vs `f64` `q > 0` (`amount < 0`),
/// `f64` clamping comparisons, and positive `step = max_step` on `-1.0` saturation.
pub fn body_level_step(progress: &mut DamageProgress, amount: &mut f32, rate: f32) -> bool {
    if amount.is_nan() || *amount == 0.0 {
        return false;
    }
    if rate.is_nan() || rate == 0.0 {
        progress.part = 0.0;
        progress.step = 0;
        return true;
    }
    let q = f64::from(rate) * f64::from(progress.part);
    let qf = q as f32;
    if *amount > 0.0 {
        let aq = if q < 0.0 { -q } else { q };
        if aq > f64::from(*amount) {
            let t = f64::from(*amount) / f64::from(rate);
            if qf > 0.0 {
                let v = f64::from(progress.part) - t;
                progress.part = v as f32;
                if lt_or_unordered(v, 0.0) {
                    progress.part = 0.0;
                }
            } else {
                let v = t + f64::from(progress.part);
                progress.part = v as f32;
                if v > 0.0 {
                    progress.part = 0.0;
                }
            }
            progress.step = (f64::from(progress.max_step) * f64::from(progress.part)) as i32;
            *amount = 0.0;
            return true;
        }
        *amount = (f64::from(*amount) - aq) as f32;
        progress.part = 0.0;
        progress.step = 0;
        return false;
    }

    let l = f64::from(progress.part);
    let u = (1.0 - if l < 0.0 { -l } else { l }) * f64::from(rate);
    let am = if *amount < 0.0 {
        -f64::from(*amount)
    } else {
        f64::from(*amount)
    };
    if lt_or_unordered(am, u) {
        let t = f64::from(*amount) / f64::from(rate);
        if q > 0.0 {
            let v = f64::from(progress.part) - t;
            progress.part = v as f32;
            if v > 1.0 {
                progress.part = 1.0;
            }
        } else {
            let v = t + f64::from(progress.part);
            progress.part = v as f32;
            if lt_or_unordered(v, -1.0) {
                progress.part = -1.0;
            }
        }
        progress.step = (f64::from(progress.max_step) * f64::from(progress.part)) as i32;
        *amount = 0.0;
        return true;
    }

    *amount = ((if u < 0.0 { -u } else { u }) + f64::from(*amount)) as f32;
    progress.step = progress.max_step;
    progress.part = if q > 0.0 { 1.0 } else { -1.0 };
    false
}

// ---------------------------------------------------------------------------
// Planes & Bounding Geometry

/// 28-byte plane record `(normal, d, foot_point = -d * normal)` (`MovingRecord28`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlaneRecord {
    pub normal: [f32; 3],
    pub d: f32,
    pub point: [f32; 3],
}

/// Builds a [`PlaneRecord`] from `(a, b, c, d)` with foot point `-d * (a, b, c)`
/// (`Plane_SetWithPoint`).
#[must_use]
pub fn plane_set_with_point(abcd: [f32; 4]) -> PlaneRecord {
    let minus_d = -f64::from(abcd[3]);
    PlaneRecord {
        normal: [abcd[0], abcd[1], abcd[2]],
        d: abcd[3],
        point: [
            (minus_d * f64::from(abcd[0])) as f32,
            (minus_d * f64::from(abcd[1])) as f32,
            (minus_d * f64::from(abcd[2])) as f32,
        ],
    }
}

/// Result of [`body_update_planes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyUpdatePlanesOutput {
    pub planes: [PlaneRecord; MAX_BODY_PLANES],
    pub plane_count: usize,
    pub min_plane_dist: f32,
    /// Asymmetric retail AABB order: `[minX, maxX, maxY, minY, maxZ, minZ]`.
    pub box_bounds: [f32; 6],
}

/// Transforms `local_planes` by `mat692` into world planes, computes lowest
/// plane distance (`f5140`), and computes the 6-float AABB across `first_pts`
/// and `active_pts` (`Body_UpdatePlanes`).
#[must_use]
pub fn body_update_planes(
    mat692: &Mat3x4,
    local_planes: &[PlaneRecord],
    first_pts: &[[f32; 3]],
    active_pts: &[[f32; 3]],
) -> BodyUpdatePlanesOutput {
    let n = local_planes.len().min(MAX_BODY_PLANES);
    let mut planes = [PlaneRecord::default(); MAX_BODY_PLANES];
    let mut min_plane_dist = if n != 0 { 10000.0_f32 } else { 0.0_f32 };
    let r = &mat692.m;

    for (dst, lp) in planes.iter_mut().zip(local_planes.iter()).take(n) {
        let nd = -f64::from(lp.d);
        let px = (nd * f64::from(lp.normal[0])) as f32;
        let py = (nd * f64::from(lp.normal[1])) as f32;
        let pz = nd * f64::from(lp.normal[2]);

        let wx = (pz * f64::from(r[6])
            + f64::from(py) * f64::from(r[3])
            + f64::from(px) * f64::from(r[0])
            + f64::from(r[9])) as f32;
        let wy = (pz * f64::from(r[7])
            + f64::from(py) * f64::from(r[4])
            + f64::from(px) * f64::from(r[1])
            + f64::from(r[10])) as f32;
        let wz = pz * f64::from(r[8])
            + f64::from(py) * f64::from(r[5])
            + f64::from(px) * f64::from(r[2])
            + f64::from(r[11]);

        let a0 = (f64::from(r[6]) * f64::from(lp.normal[2])
            + f64::from(lp.normal[1]) * f64::from(r[3])
            + f64::from(r[0]) * f64::from(lp.normal[0])) as f32;
        let a1 = (f64::from(r[1]) * f64::from(lp.normal[0])
            + f64::from(r[7]) * f64::from(lp.normal[2])
            + f64::from(lp.normal[1]) * f64::from(r[4])) as f32;
        let a2 = (f64::from(lp.normal[1]) * f64::from(r[5])
            + f64::from(r[2]) * f64::from(lp.normal[0])
            + f64::from(lp.normal[2]) * f64::from(r[8])) as f32;

        let mx = (-f64::from(wx)) as f32;
        let my = (-f64::from(wy)) as f32;
        let d =
            f64::from(a0) * f64::from(mx) + f64::from(a2) * (-wz) + f64::from(my) * f64::from(a1);
        let a3 = d as f32;
        let t = -d;
        if t < f64::from(min_plane_dist) {
            min_plane_dist = t as f32;
        }
        let k = -f64::from(a3);
        *dst = PlaneRecord {
            normal: [a0, a1, a2],
            d: a3,
            point: [
                (k * f64::from(a0)) as f32,
                (k * f64::from(a1)) as f32,
                (k * f64::from(a2)) as f32,
            ],
        };
    }

    let mut min_x = 1_000_000.0_f32;
    let mut max_x = -1_000_000.0_f32;
    let mut max_y = -1_000_000.0_f32;
    let mut min_y = 1_000_000.0_f32;
    let mut max_z = -1_000_000.0_f32;
    let mut min_z = f64::from(f32::from_bits(0x4974_2400)); // 1000000.0f

    for slice in [first_pts, active_pts] {
        for p in slice {
            if max_x < p[0] {
                max_x = p[0];
            }
            if min_x > p[0] {
                min_x = p[0];
            }
            if max_y < p[1] {
                max_y = p[1];
            }
            if min_y > p[1] {
                min_y = p[1];
            }
            if max_z < p[2] {
                max_z = p[2];
            }
            if min_z > f64::from(p[2]) {
                min_z = f64::from(p[2]);
            }
        }
    }

    BodyUpdatePlanesOutput {
        planes,
        plane_count: n,
        min_plane_dist,
        box_bounds: [min_x, max_x, max_y, min_y, max_z, min_z as f32],
    }
}

/// Returns `true` when world point `p` (transformed into body space by `mat596`)
/// lies inside all `planes` (`Body_ContainsPoint`).
#[must_use]
pub fn body_contains_point(mat596: &Mat3x4, planes: &[PlaneRecord], p: [f32; 3]) -> bool {
    let m = &mat596.m;
    let qx = ((f64::from(m[3]) * f64::from(p[1]) + f64::from(m[6]) * f64::from(p[2]))
        + f64::from(m[0]) * f64::from(p[0])
        + f64::from(m[9])) as f32;
    let qy = ((f64::from(m[4]) * f64::from(p[1]) + f64::from(m[1]) * f64::from(p[0]))
        + f64::from(m[7]) * f64::from(p[2])
        + f64::from(m[10])) as f32;
    let qz = ((f64::from(m[5]) * f64::from(p[1]) + f64::from(m[2]) * f64::from(p[0]))
        + f64::from(m[8]) * f64::from(p[2])
        + f64::from(m[11])) as f32;

    for pl in planes {
        let dot = (f64::from(pl.normal[0]) * f64::from(qx)
            + f64::from(pl.normal[2]) * f64::from(qz))
            + f64::from(pl.normal[1]) * f64::from(qy);
        if lt_or_unordered(-f64::from(pl.d), dot) {
            return false;
        }
    }
    true
}

/// Returns `true` when segment `a..b` transformed by `mat2` overlaps the body's
/// x/y `box_bounds` (`[minX, maxX, maxY, minY, ...]`) with a `0.01` margin
/// (`Body_SegmentNearBox`).
#[must_use]
pub fn body_segment_near_box(
    mat2: &Mat3x4,
    box_bounds: [f32; 6],
    a: [f32; 3],
    b: [f32; 3],
) -> bool {
    let m = &mat2.m;
    let ax = ((f64::from(m[0]) * f64::from(a[0]) + f64::from(m[6]) * f64::from(a[2]))
        + f64::from(m[3]) * f64::from(a[1])
        + f64::from(m[9])) as f32;
    let ay = (f64::from(m[1]) * f64::from(a[0]) + f64::from(m[7]) * f64::from(a[2]))
        + f64::from(m[4]) * f64::from(a[1])
        + f64::from(m[10]);
    let bx = ((f64::from(m[6]) * f64::from(b[2]) + f64::from(m[3]) * f64::from(b[1]))
        + f64::from(m[0]) * f64::from(b[0])
        + f64::from(m[9])) as f32;
    let by = ((f64::from(m[7]) * f64::from(b[2]) + f64::from(m[4]) * f64::from(b[1]))
        + f64::from(m[1]) * f64::from(b[0])
        + f64::from(m[10])) as f32;

    let c1 = f64::from(box_bounds[2]) + 0.01;
    let c2 = (f64::from(box_bounds[3]) - 0.01) as f32;
    let c3 = (f64::from(box_bounds[0]) - 0.01) as f32;
    let c4 = (f64::from(box_bounds[1]) + 0.01) as f32;

    if ay > c1 && f64::from(by) > c1 {
        return false;
    }
    if lt_or_unordered(ay, f64::from(c2)) && lt_or_unordered(by, c2) {
        return false;
    }
    if lt_or_unordered(ax, c3) && lt_or_unordered(bx, c3) {
        return false;
    }
    if ax > c4 && bx > c4 {
        return false;
    }
    true
}

/// Sphere-only overlap test between two bodies (`Bodies_Touch`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn bodies_touch(
    center_d: [f32; 3],
    mat_n: &Mat3x4,
    outer_d: f32,
    inner_d: f32,
    center_c: [f32; 3],
    mat_m: &Mat3x4,
    outer_c: f32,
    inner_c: f32,
) -> bool {
    let m = &mat_m.m;
    let n = &mat_n.m;
    let px = (f64::from(m[6]) * f64::from(center_c[2]) + f64::from(m[3]) * f64::from(center_c[1]))
        + f64::from(center_c[0]) * f64::from(m[0])
        + f64::from(m[9]);
    let py = ((f64::from(m[1]) * f64::from(center_c[0]) + f64::from(m[7]) * f64::from(center_c[2]))
        + f64::from(m[4]) * f64::from(center_c[1])
        + f64::from(m[10])) as f32;
    let pz = ((f64::from(m[2]) * f64::from(center_c[0]) + f64::from(m[8]) * f64::from(center_c[2]))
        + f64::from(m[5]) * f64::from(center_c[1])
        + f64::from(m[11])) as f32;

    let qx = (f64::from(n[3]) * f64::from(center_d[1]) + f64::from(n[6]) * f64::from(center_d[2]))
        + f64::from(n[0]) * f64::from(center_d[0])
        + f64::from(n[9]);
    let qy = ((f64::from(n[4]) * f64::from(center_d[1]) + f64::from(n[7]) * f64::from(center_d[2]))
        + f64::from(n[1]) * f64::from(center_d[0])
        + f64::from(n[10])) as f32;
    let qz = ((f64::from(n[5]) * f64::from(center_d[1]) + f64::from(n[8]) * f64::from(center_d[2]))
        + f64::from(n[2]) * f64::from(center_d[0])
        + f64::from(n[11])) as f32;

    let dx = (qx - px) as f32;
    let dy = (f64::from(qy) - f64::from(py)) as f32;
    let dz = f64::from(qz) - f64::from(pz);
    let sum = (f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy)) + dz * dz;
    let r1 = f64::from(outer_d) + f64::from(outer_c);
    if sum > r1 * r1 {
        return false;
    }
    let r2 = f64::from(inner_d) + f64::from(inner_c);
    lt_or_unordered(sum, r2 * r2)
}

/// Output of [`bodies_touch_test`] including conditional cursor reset flags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodiesTouchTestOutput {
    pub hit: bool,
    pub depth: f32,
    pub reset_a_pts_cursor: bool,
    pub reset_a_planes_cursor: bool,
}

/// Box-vs-sphere touch test (`Bodies_TouchTest`) with conditional cursor tracking.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn bodies_touch_test(
    center_a: [f32; 3],
    ma: &Mat3x4,
    pa: &Mat3x4,
    outer_a: f32,
    inner_a: f32,
    a_first_pts: &[[f32; 3]],
    a_pts_cursor: usize,
    a_planes: &[PlaneRecord],
    a_planes_cursor: usize,
    center_b: [f32; 3],
    mb: &Mat3x4,
    outer_b: f32,
    inner_b: f32,
) -> BodiesTouchTestOutput {
    let mut out = BodiesTouchTestOutput {
        hit: false,
        depth: 0.0,
        reset_a_pts_cursor: false,
        reset_a_planes_cursor: false,
    };

    let bx = (f64::from(mb.m[0]) * f64::from(center_b[0])
        + f64::from(center_b[1]) * f64::from(mb.m[3])
        + f64::from(center_b[2]) * f64::from(mb.m[6])
        + f64::from(mb.m[9])) as f32;
    let by = (f64::from(center_b[2]) * f64::from(mb.m[7])
        + f64::from(mb.m[1]) * f64::from(center_b[0])
        + f64::from(center_b[1]) * f64::from(mb.m[4])
        + f64::from(mb.m[10])) as f32;
    let bz = (f64::from(mb.m[8]) * f64::from(center_b[2])
        + f64::from(mb.m[5]) * f64::from(center_b[1])
        + f64::from(center_b[0]) * f64::from(mb.m[2])
        + f64::from(mb.m[11])) as f32;

    let c1x = (f64::from(ma.m[6]) * f64::from(center_a[2])
        + f64::from(ma.m[3]) * f64::from(center_a[1])
        + f64::from(ma.m[0]) * f64::from(center_a[0])
        + f64::from(ma.m[9])) as f32;
    let c1y = (f64::from(ma.m[7]) * f64::from(center_a[2])
        + f64::from(ma.m[1]) * f64::from(center_a[0])
        + f64::from(ma.m[4]) * f64::from(center_a[1])
        + f64::from(ma.m[10])) as f32;
    let c1z = (f64::from(ma.m[8]) * f64::from(center_a[2])
        + f64::from(ma.m[2]) * f64::from(center_a[0])
        + f64::from(ma.m[5]) * f64::from(center_a[1])
        + f64::from(ma.m[11])) as f32;

    let dx = c1x - bx;
    let dy = c1y - by;
    let dz = c1z - bz;
    let dsq = f64::from(dx) * f64::from(dx)
        + f64::from(dy) * f64::from(dy)
        + f64::from(dz) * f64::from(dz);
    let r = f64::from(outer_a) + f64::from(outer_b);
    if dsq > r * r {
        return out;
    }
    let ri = f64::from(inner_b) + f64::from(inner_a);
    if dsq < ri * ri {
        out.depth = -inner_a;
        out.hit = true;
        return out;
    }

    let q = Vec3::new(
        (f64::from(mb.m[3]) * f64::from(center_b[1])
            + f64::from(center_b[0]) * f64::from(mb.m[0])
            + f64::from(mb.m[6]) * f64::from(center_b[2])
            + f64::from(mb.m[9])) as f32,
        (f64::from(mb.m[7]) * f64::from(center_b[2])
            + f64::from(mb.m[4]) * f64::from(center_b[1])
            + f64::from(center_b[0]) * f64::from(mb.m[1])
            + f64::from(mb.m[10])) as f32,
        (f64::from(mb.m[8]) * f64::from(center_b[2])
            + f64::from(mb.m[5]) * f64::from(center_b[1])
            + f64::from(mb.m[2]) * f64::from(center_b[0])
            + f64::from(mb.m[11])) as f32,
    );

    let rr = inner_b;
    let rr2 = rr * rr;
    let mut hit = false;
    out.reset_a_pts_cursor = true;
    if a_pts_cursor < a_first_pts.len() {
        for &pt in &a_first_pts[a_pts_cursor..] {
            let w = v3(pt).transform_point(ma);
            let e = Vec3::new(w.x - q.x, w.y - q.y, w.z - q.z);
            if e.dot(e) < f64::from(rr2) {
                hit = true;
            }
        }
        if hit {
            out.hit = true;
            return out;
        }
    }

    let w2 = q.transform_point(pa);
    let mut all = true;
    out.reset_a_planes_cursor = true;
    if a_planes_cursor < a_planes.len() {
        for pl in &a_planes[a_planes_cursor..] {
            let df = w2 - v3(pl.point);
            if f64::from(rr) < df.dot(v3(pl.normal)) {
                all = false;
            }
        }
    }
    if all {
        hit = true;
    }
    out.hit = hit;
    out
}

/// Output of [`bodies_overlap`] including conditional cursor reset flags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodiesOverlapOutput {
    pub overlap: bool,
    pub depth: f32,
    pub reset_a_pts_cursor: bool,
    pub reset_a_planes_cursor: bool,
    pub reset_b_pts_cursor: bool,
    pub reset_b_planes_cursor: bool,
}

#[allow(clippy::too_many_arguments)]
fn bd_planes_pass(
    planes: &[PlaneRecord],
    start_cursor: usize,
    q: Vec3,
    is_points: bool,
    r: f32,
    out: &mut f32,
    best: &mut f32,
    inside: &mut bool,
) {
    if start_cursor >= planes.len() {
        return;
    }
    for pl in &planes[start_cursor..] {
        let df = q - v3(pl.point);
        let d = df.dot(v3(pl.normal)) as f32;
        if !is_points {
            if d > 0.0 {
                *inside = false;
            } else if *out < d {
                *out = d - r;
            }
        } else if d > 0.0 {
            *inside = false;
            if *best < d {
                *best = d;
            }
        } else if *out < d {
            *out = d;
        }
    }
}

/// Two-body convex-polyhedron + inner/outer sphere overlap and separation solver
/// (`Bodies_Overlap`).
///
/// Preserves the exact retail trailing-point re-test (`step == 0 && more == 1`),
/// cross-loop `pt` carry-over (observable when body `b` has 0 points), loop-1 `f64`
/// intermediates vs loop-2 `Vec3::transform_point` (`f32`) rounding, and conditional
/// cursor drains.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn bodies_overlap(
    center_a: [f32; 3],
    ma: &Mat3x4,
    pa: &Mat3x4,
    outer_a: f32,
    inner_a: f32,
    a_first_pts: &[[f32; 3]],
    a_pts_cursor: usize,
    a_planes: &[PlaneRecord],
    a_planes_cursor: usize,
    center_b: [f32; 3],
    mb: &Mat3x4,
    pb: &Mat3x4,
    outer_b: f32,
    inner_b: f32,
    b_first_pts: &[[f32; 3]],
    b_pts_cursor: usize,
    b_planes: &[PlaneRecord],
    b_planes_cursor: usize,
) -> BodiesOverlapOutput {
    let mut res = BodiesOverlapOutput {
        overlap: false,
        depth: 0.0,
        reset_a_pts_cursor: false,
        reset_a_planes_cursor: false,
        reset_b_pts_cursor: false,
        reset_b_planes_cursor: false,
    };

    let ca = center_a;
    let cb = center_b;
    let a_w = [
        (f64::from(ma.m[0]) * f64::from(ca[0])
            + f64::from(ca[1]) * f64::from(ma.m[3])
            + f64::from(ca[2]) * f64::from(ma.m[6])
            + f64::from(ma.m[9])) as f32,
        (f64::from(ca[2]) * f64::from(ma.m[7])
            + f64::from(ca[1]) * f64::from(ma.m[4])
            + f64::from(ma.m[1]) * f64::from(ca[0])
            + f64::from(ma.m[10])) as f32,
        (f64::from(ma.m[8]) * f64::from(ca[2])
            + f64::from(ma.m[5]) * f64::from(ca[1])
            + f64::from(ca[0]) * f64::from(ma.m[2])
            + f64::from(ma.m[11])) as f32,
    ];
    let b_w = [
        (f64::from(mb.m[6]) * f64::from(cb[2])
            + f64::from(mb.m[3]) * f64::from(cb[1])
            + f64::from(mb.m[0]) * f64::from(cb[0])
            + f64::from(mb.m[9])) as f32,
        (f64::from(mb.m[7]) * f64::from(cb[2])
            + f64::from(mb.m[1]) * f64::from(cb[0])
            + f64::from(mb.m[4]) * f64::from(cb[1])
            + f64::from(mb.m[10])) as f32,
        (f64::from(mb.m[8]) * f64::from(cb[2])
            + f64::from(mb.m[2]) * f64::from(cb[0])
            + f64::from(mb.m[5]) * f64::from(cb[1])
            + f64::from(mb.m[11])) as f32,
    ];

    let dx = a_w[0] - b_w[0];
    let dy = a_w[1] - b_w[1];
    let dz = f64::from(a_w[2]) - f64::from(b_w[2]);
    let dsq = dz * dz + f64::from(dx) * f64::from(dx) + f64::from(dy) * f64::from(dy);
    let mut big_r = outer_a + outer_b;
    if dsq > f64::from(big_r) * f64::from(big_r) {
        return res;
    }
    let ri = f64::from(inner_a) + f64::from(inner_b);
    let mut out_val = -inner_a;
    if dsq < ri * ri {
        res.overlap = true;
        res.depth = out_val;
        return res;
    }

    let mut pt = Vec3::ZERO;
    let mut found = false;
    let mut more = true;
    let mut step = true;
    let mut a_cur = a_pts_cursor;
    let mut b_pl_cur = b_planes_cursor;
    res.reset_a_pts_cursor = true;
    res.reset_b_planes_cursor = true;

    loop {
        let q = if step {
            if a_cur < a_first_pts.len() {
                pt = v3(a_first_pts[a_cur]);
                a_cur += 1;
                step = true;
            } else {
                a_cur = 0;
                step = false;
            }
            let wx = f64::from(pt.x) * f64::from(ma.m[0])
                + f64::from(pt.z) * f64::from(ma.m[6])
                + f64::from(pt.y) * f64::from(ma.m[3])
                + f64::from(ma.m[9]);
            let wy = f64::from(pt.x) * f64::from(ma.m[1])
                + f64::from(pt.z) * f64::from(ma.m[7])
                + f64::from(pt.y) * f64::from(ma.m[4])
                + f64::from(ma.m[10]);
            let wz = f64::from(pt.z) * f64::from(ma.m[8])
                + f64::from(pt.y) * f64::from(ma.m[5])
                + f64::from(pt.x) * f64::from(ma.m[2])
                + f64::from(ma.m[11]);
            Vec3::new(
                (wz * f64::from(pb.m[6])
                    + wy * f64::from(pb.m[3])
                    + wx * f64::from(pb.m[0])
                    + f64::from(pb.m[9])) as f32,
                (wz * f64::from(pb.m[7])
                    + wy * f64::from(pb.m[4])
                    + wx * f64::from(pb.m[1])
                    + f64::from(pb.m[10])) as f32,
                (wz * f64::from(pb.m[8])
                    + wy * f64::from(pb.m[5])
                    + wx * f64::from(pb.m[2])
                    + f64::from(pb.m[11])) as f32,
            )
        } else {
            more = false;
            Vec3::new(
                (f64::from(a_w[2]) * f64::from(pb.m[6])
                    + f64::from(a_w[1]) * f64::from(pb.m[3])
                    + f64::from(a_w[0]) * f64::from(pb.m[0])
                    + f64::from(pb.m[9])) as f32,
                (f64::from(a_w[2]) * f64::from(pb.m[7])
                    + f64::from(a_w[1]) * f64::from(pb.m[4])
                    + f64::from(a_w[0]) * f64::from(pb.m[1])
                    + f64::from(pb.m[10])) as f32,
                (f64::from(a_w[2]) * f64::from(pb.m[8])
                    + f64::from(a_w[1]) * f64::from(pb.m[5])
                    + f64::from(a_w[0]) * f64::from(pb.m[2])
                    + f64::from(pb.m[11])) as f32,
            )
        };
        let mut inside = true;
        let mut best = 0.0_f32;
        bd_planes_pass(
            b_planes,
            b_pl_cur,
            q,
            more,
            inner_a,
            &mut out_val,
            &mut best,
            &mut inside,
        );
        b_pl_cur = 0;
        if more && best < big_r {
            big_r = best;
        }
        if inside {
            found = true;
        }
        if !more {
            break;
        }
    }

    if found {
        res.overlap = true;
        res.depth = out_val;
        return res;
    }

    out_val = -inner_b;
    more = true;
    step = true;
    let mut b_cur = b_pts_cursor;
    let mut a_pl_cur = a_planes_cursor;
    res.reset_b_pts_cursor = true;
    res.reset_a_planes_cursor = true;

    loop {
        let q = if step {
            if b_cur < b_first_pts.len() {
                pt = v3(b_first_pts[b_cur]);
                b_cur += 1;
                step = true;
            } else {
                b_cur = 0;
                step = false;
            }
            let m = pt.transform_point(mb);
            m.transform_point(pa)
        } else {
            more = false;
            v3(b_w).transform_point(pa)
        };
        let mut inside = true;
        let mut best = 0.0_f32;
        bd_planes_pass(
            a_planes,
            a_pl_cur,
            q,
            more,
            inner_b,
            &mut out_val,
            &mut best,
            &mut inside,
        );
        a_pl_cur = 0;
        if more && best < big_r {
            big_r = best;
        }
        if inside {
            found = true;
        }
        if !more {
            break;
        }
    }

    if !found {
        out_val = big_r;
    }
    res.overlap = found;
    res.depth = out_val;
    res
}

/// Error returned by [`body_point_contact`] when `planes` has no entry at the selected index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingPlaneError;

/// Hit geometry returned by [`body_point_contact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyPointContactHit {
    pub point: [f32; 3],
    pub normal: [f32; 3],
}

/// Tests world point `p` against a body's planes within depth `r`
/// (`Body_PointContact`).
///
/// Preserves exact `best_pt = [0.0; 3]` when no plane beats `-r_inner`,
/// absolute cursor indexing into `planes`, and `Err(MissingPlaneError)` when
/// `planes.get(idx)` is absent.
pub fn body_point_contact(
    p: [f32; 3],
    mat2: &Mat3x4,
    mat1: &Mat3x4,
    planes: &[PlaneRecord],
    start_plane_cursor: usize,
    r_inner: f32,
    r: f32,
) -> Result<Option<BodyPointContactHit>, MissingPlaneError> {
    let m = &mat2.m;
    let q = [
        (f64::from(m[0]) * f64::from(p[0])
            + f64::from(m[6]) * f64::from(p[2])
            + f64::from(m[3]) * f64::from(p[1])
            + f64::from(m[9])) as f32,
        (f64::from(m[1]) * f64::from(p[0])
            + f64::from(m[7]) * f64::from(p[2])
            + f64::from(m[4]) * f64::from(p[1])
            + f64::from(m[10])) as f32,
        (f64::from(m[2]) * f64::from(p[0])
            + f64::from(m[8]) * f64::from(p[2])
            + f64::from(m[5]) * f64::from(p[1])
            + f64::from(m[11])) as f32,
    ];

    let mut best_pt = [0.0_f32; 3];
    let mut inside = true;
    let mut best = -r_inner;
    let mut idx = 0_usize;

    if start_plane_cursor < planes.len() {
        for (abs_idx, pl) in planes.iter().enumerate().skip(start_plane_cursor) {
            let d = (f64::from(q[2]) - f64::from(pl.point[2])) * f64::from(pl.normal[2])
                + (f64::from(q[1]) - f64::from(pl.point[1])) * f64::from(pl.normal[1])
                + (f64::from(q[0]) - f64::from(pl.point[0])) * f64::from(pl.normal[0]);
            if d > f64::from(r) {
                inside = false;
            } else if f64::from(best) < d {
                idx = abs_idx;
                best = d as f32;
                best_pt = q;
            }
        }
        if !inside {
            return Ok(None);
        }
    }

    let rec = planes.get(idx).ok_or(MissingPlaneError)?;
    let ty = (f64::from(rec.normal[1]) * f64::from(r)) as f32;
    let tz = (f64::from(rec.normal[2]) * f64::from(r)) as f32;
    let s_pt = [
        (f64::from(rec.normal[0]) * f64::from(r) + f64::from(rec.point[0])) as f32,
        (f64::from(ty) + f64::from(rec.point[1])) as f32,
        (f64::from(tz) + f64::from(rec.point[2])) as f32,
    ];
    let nn = rec.normal;
    let c52 = vec3_reject_from(s_pt, nn, best_pt);

    let w = &mat1.m;
    let world_pt = [
        (f64::from(w[0]) * f64::from(c52[0])
            + f64::from(w[6]) * f64::from(c52[2])
            + f64::from(w[3]) * f64::from(c52[1])
            + f64::from(w[9])) as f32,
        (f64::from(w[1]) * f64::from(c52[0])
            + f64::from(w[7]) * f64::from(c52[2])
            + f64::from(w[4]) * f64::from(c52[1])
            + f64::from(w[10])) as f32,
        (f64::from(w[2]) * f64::from(c52[0])
            + f64::from(w[8]) * f64::from(c52[2])
            + f64::from(w[5]) * f64::from(c52[1])
            + f64::from(w[11])) as f32,
    ];
    let world_nrm = arr3(v3(nn).transform_dir(mat1));

    Ok(Some(BodyPointContactHit {
        point: world_pt,
        normal: world_nrm,
    }))
}

// ---------------------------------------------------------------------------
// Body_Bounce

/// 3×3 inertia-tensor ground bounce solver (`Body_Bounce`).
///
/// Returns `Some((dv, dw))` when the contact point approaches the ground,
/// or `None` (caller writes zeros) otherwise.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn body_bounce(
    rot: &Mat3x4,
    vel: [f32; 3],
    spin: [f32; 3],
    inertia: [f32; 3],
    ground_pt: [f32; 3],
    normal: [f32; 3],
    mass: f32,
    dt: f32,
    gravity: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    let rm = &rot.m;
    let r = Vec3::new(
        (f64::from(ground_pt[0]) - f64::from(rm[9])) as f32,
        (f64::from(ground_pt[1]) - f64::from(rm[10])) as f32,
        (f64::from(ground_pt[2]) - f64::from(rm[11])) as f32,
    );
    let n = v3(normal);
    let u = r.normalized();
    let t = n.cross(u).normalized();
    let s = u.cross(t);
    let wr = v3(spin).transform_dir(rot);
    let cr = wr.cross(r);
    let vc = cr + v3(vel);
    let gv = Vec3::new(
        (f64::from(gravity[0]) * f64::from(dt)) as f32,
        (f64::from(gravity[1]) * f64::from(dt)) as f32,
        (f64::from(gravity[2]) * f64::from(dt)) as f32,
    );
    let vt = Vec3::new(
        (f64::from(vc.x) + f64::from(gv.x)) as f32,
        (f64::from(vc.y) + f64::from(gv.y)) as f32,
        (f64::from(vc.z) + f64::from(gv.z)) as f32,
    );

    let t_len2 = f64::from(t.x) * f64::from(t.x)
        + f64::from(t.z) * f64::from(t.z)
        + f64::from(t.y) * f64::from(t.y);
    let vt_dot_r = f64::from(vt.y) * f64::from(r.y)
        + f64::from(vt.z) * f64::from(r.z)
        + f64::from(vt.x) * f64::from(r.x);
    let n_dot_vt = f64::from(n.z) * f64::from(vt.z)
        + f64::from(n.y) * f64::from(vt.y)
        + f64::from(n.x) * f64::from(vt.x);

    let ok = t_len2 != 0.0 && ge_or_unordered(vt_dot_r, 0.0) && le_or_unordered(n_dot_vt, 0.0);
    if !ok {
        return None;
    }

    let mut m516 = *rot;
    m516.m[9] = 0.0;
    m516.m[10] = 0.0;
    m516.m[11] = 0.0;

    let m672 = Mat3x4::from_array([t.x, t.y, t.z, s.x, s.y, s.z, u.x, u.y, u.z, 0.0, 0.0, 0.0]);
    let m624 = m672.inverse();
    let m324 = m516.mul_mat(&m624);
    let m240 = m324.inverse();
    let m144 = Mat3x4::IDENTITY.scale_columns(v3(inertia));
    let m192 = m240.mul_mat(&m144);
    let m420 = m192.mul_mat(&m324);

    let rr = (f64::from(r.x) * f64::from(r.x)
        + f64::from(r.z) * f64::from(r.z)
        + f64::from(r.y) * f64::from(r.y))
        * f64::from(mass);
    let mut m372 = m420;
    m372.m[0] = (rr + f64::from(m420.m[0])) as f32;
    m372.m[4] = (rr + f64::from(m372.m[4])) as f32;
    let m96 = m372.inverse();

    let v540 = r.cross(v3(gravity)).transform_dir(&m624);
    let v552 = Vec3::new(-(f64::from(v540.x) * f64::from(mass)) as f32, 0.0, 0.0);
    let v696 = v552.transform_dir(&m96);
    let v576 = v696.transform_dir(&m672);
    let dv = r.cross(v576);
    let dw = v696.transform_dir(&m240);
    Some((arr3(dv), arr3(dw)))
}

// ---------------------------------------------------------------------------
// Point-iterator helper (mirrors `Points_Next` across modes 0, 1, other)

/// Snapshot of a body's point lists and cursor state for faithful `Points_Next`
/// iteration without callbacks.
#[derive(Debug, Clone, Copy)]
pub struct BodyPointsView<'a> {
    pub mode: i32,
    pub first_pts: &'a [[f32; 3]],
    pub first_cursor: usize,
    pub active_pts: &'a [[f32; 3]],
    pub active_flags: &'a [i32],
    pub active_cursor: usize,
}

impl BodyPointsView<'_> {
    /// Collects `(1_based_idx, pt)` yielded by draining `Points_Next` starting from
    /// `start_from_cursor` (when `true`) or from 0 (when `false`).
    fn collect_pass(&self, start_from_cursor: bool) -> ([(usize, [f32; 3]); 20], usize, bool) {
        let mut out = [(0usize, [0.0f32; 3]); 20];
        let mut count = 0usize;
        match self.mode {
            0 => {
                let start = if start_from_cursor {
                    self.first_cursor
                } else {
                    0
                };
                if start < self.first_pts.len() {
                    for (i, &pt) in self
                        .first_pts
                        .iter()
                        .enumerate()
                        .skip(start)
                        .take(MAX_BODY_FIRST_POINTS)
                    {
                        out[count] = (i + 1, pt);
                        count += 1;
                    }
                }
                (out, count, true)
            }
            1 => {
                let start = if start_from_cursor {
                    self.active_cursor
                } else {
                    0
                };
                let n = self
                    .active_pts
                    .len()
                    .min(self.active_flags.len())
                    .min(MAX_BODY_ACTIVE_POINTS);
                if start < n {
                    for i in start..n {
                        if self.active_flags[i] != 0 {
                            out[count] = (i + 1, self.active_pts[i]);
                            count += 1;
                        }
                    }
                }
                (out, count, true)
            }
            _ => (out, 0, false),
        }
    }
}

// ---------------------------------------------------------------------------
// Body_SettleOnPlane

/// Result of [`body_settle_on_plane`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySettleOnPlaneOutput {
    pub out_mat: Mat3x4,
    pub reset_pts_cursor: bool,
}

/// Settles frame `f` onto plane `(plane_pt, plane_nrm)` (tilt axis rotated by
/// `rot_inv`), lifting flat bodies or tilting up to 4 iterations
/// (`Body_SettleOnPlane` /).
#[must_use]
pub fn body_settle_on_plane(
    frame: &Mat3x4,
    rot_inv: &Mat3x4,
    plane_nrm: [f32; 3],
    plane_pt: [f32; 3],
    planes: &[PlaneRecord],
    min_plane_dist: f32,
    points: BodyPointsView<'_>,
) -> BodySettleOnPlaneOutput {
    const FLAT_MIN_DOT: f64 = f64::from_bits(0xbfeeb851_eb851eb8); // -0.96

    let mut mats = [Mat3x4::IDENTITY; 6];
    mats[0] = *frame;
    let f = &frame.m;
    let n = plane_nrm;
    let p = plane_pt;

    let dx = f64::from(mats[0].m[9]) - f64::from(p[0]);
    let dy = f64::from(mats[0].m[10]) - f64::from(p[1]);
    let dz = f64::from(mats[0].m[11]) - f64::from(p[2]);
    let mut d0 = (dx * f64::from(n[0]) + dy * f64::from(n[1]) + dz * f64::from(n[2])) as f32;

    let mut min_dot = 1.0_f32;
    let mut low = min_plane_dist;
    for pl in planes {
        let a = pl.normal;
        let x = f64::from(f[6]) * f64::from(a[2])
            + f64::from(a[1]) * f64::from(f[3])
            + f64::from(f[0]) * f64::from(a[0]);
        let y = f64::from(a[1]) * f64::from(f[4])
            + f64::from(f[1]) * f64::from(a[0])
            + f64::from(a[2]) * f64::from(f[7]);
        let z = f64::from(f[2]) * f64::from(a[0])
            + f64::from(a[1]) * f64::from(f[5])
            + f64::from(a[2]) * f64::from(f[8]);
        let dot = x * f64::from(n[0]) + y * f64::from(n[1]) + z * f64::from(n[2]);
        if dot < f64::from(min_dot) {
            min_dot = dot as f32;
            low = (-f64::from(pl.d)) as f32;
        }
    }

    if f64::from(low) + EPS_0_01 > f64::from(d0) {
        let k = (f64::from(d0) - f64::from(low)) - EPS_0_01;
        let kx = (k * f64::from(n[0])) as f32;
        let ky = (k * f64::from(n[1])) as f32;
        let kz = k * f64::from(n[2]);
        let npx = (f64::from(mats[0].m[9]) - f64::from(kx)) as f32;
        let npy = (f64::from(mats[0].m[10]) - f64::from(ky)) as f32;
        let npz = (f64::from(mats[0].m[11]) - kz) as f32;
        mats[0].m[9] = npx;
        mats[0].m[10] = npy;
        mats[0].m[11] = npz;
        let qx = (f64::from(npx) - f64::from(p[0])) as f32;
        let qy = (f64::from(npy) - f64::from(p[1])) as f32;
        let qz = (f64::from(npz) - f64::from(p[2])) as f32;
        d0 = (f64::from(qy) * f64::from(n[1])
            + f64::from(n[2]) * f64::from(qz)
            + f64::from(qx) * f64::from(n[0])) as f32;
    }

    let (pass0, pass0_len, reset_pts_cursor) = points.collect_pass(true);
    let (pass_full, pass_full_len, _) = points.collect_pass(false);

    if gt_or_unordered(f64::from(min_dot), FLAT_MIN_DOT) {
        let mut best = 100.0_f32;
        let m = &mats[0].m;
        for &(_, pt) in &pass0[..pass0_len] {
            let wx = (f64::from(m[0]) * f64::from(pt[0])
                + f64::from(m[6]) * f64::from(pt[2])
                + f64::from(m[3]) * f64::from(pt[1])
                + f64::from(m[9])) as f32;
            let wy = (f64::from(m[1]) * f64::from(pt[0])
                + f64::from(m[7]) * f64::from(pt[2])
                + f64::from(m[4]) * f64::from(pt[1])
                + f64::from(m[10])) as f32;
            let wz = (f64::from(m[2]) * f64::from(pt[0])
                + f64::from(m[8]) * f64::from(pt[2])
                + f64::from(m[5]) * f64::from(pt[1])
                + f64::from(m[11])) as f32;
            let vx = (f64::from(wx) - f64::from(p[0])) as f32;
            let vy = (f64::from(wy) - f64::from(p[1])) as f32;
            let vz = (f64::from(wz) - f64::from(p[2])) as f32;
            let d = f64::from(vy) * f64::from(n[1])
                + f64::from(n[2]) * f64::from(vz)
                + f64::from(vx) * f64::from(n[0]);
            if d < f64::from(best) {
                best = d as f32;
            }
        }
        if f64::from(best) <= EPS_0_01 {
            let k = EPS_0_01 - f64::from(best);
            let up = Vec3::new(
                (k * f64::from(n[0])) as f32,
                (k * f64::from(n[1])) as f32,
                (k * f64::from(n[2])) as f32,
            );
            let cur = Vec3::new(mats[0].m[9], mats[0].m[10], mats[0].m[11]) + up;
            mats[0].m[9] = cur.x;
            mats[0].m[10] = cur.y;
            mats[0].m[11] = cur.z;
        }
        return BodySettleOnPlaneOutput {
            out_mat: mats[0],
            reset_pts_cursor,
        };
    }

    let nn = v3(n);
    let mut k = 0usize;
    let mut best;
    loop {
        let m = &mats[k].m;
        let mut best_w = Vec3::ZERO;
        let mut best_pt = Vec3::ZERO;
        best = 100.0_f32;
        let slice = if k == 0 {
            &pass0[..pass0_len]
        } else {
            &pass_full[..pass_full_len]
        };
        for &(_, pt) in slice {
            let w = Vec3::new(
                (f64::from(pt[2]) * f64::from(m[6])
                    + f64::from(pt[1]) * f64::from(m[3])
                    + f64::from(pt[0]) * f64::from(m[0])
                    + f64::from(m[9])) as f32,
                (f64::from(pt[0]) * f64::from(m[1])
                    + f64::from(pt[2]) * f64::from(m[7])
                    + f64::from(pt[1]) * f64::from(m[4])
                    + f64::from(m[10])) as f32,
                (f64::from(pt[2]) * f64::from(m[8])
                    + f64::from(pt[0]) * f64::from(m[2])
                    + f64::from(pt[1]) * f64::from(m[5])
                    + f64::from(m[11])) as f32,
            );
            let vx = (f64::from(w.x) - f64::from(p[0])) as f32;
            let vy = (f64::from(w.y) - f64::from(p[1])) as f32;
            let vz = (f64::from(w.z) - f64::from(p[2])) as f32;
            let d = f64::from(vy) * f64::from(n[1])
                + f64::from(n[2]) * f64::from(vz)
                + f64::from(vx) * f64::from(n[0]);
            if d < f64::from(best) {
                best_w = w;
                best_pt = v3(pt);
                best = d as f32;
            }
        }
        if f64::from(best) > EPS_0_001 || k == 3 {
            break;
        }
        let r2 = f64::from(d0) * f64::from(d0);
        let bp2 = (f64::from(best_pt.y) * f64::from(best_pt.y)
            + f64::from(best_pt.z) * f64::from(best_pt.z)
            + f64::from(best_pt.x) * f64::from(best_pt.x)) as f32;
        let side = if r2 > f64::from(bp2) {
            1.0_f32
        } else {
            safe_sqrt(f64::from(bp2) - r2) as f32
        };
        let mpos = Vec3::new(m[9], m[10], m[11]);
        let e = Vec3::new(
            (f64::from(best_w.x) - f64::from(mpos.x)) as f32,
            (f64::from(best_w.y) - f64::from(mpos.y)) as f32,
            (f64::from(best_w.z) - f64::from(mpos.z)) as f32,
        );
        let axis = e.cross(nn).normalized();
        let b = nn.cross(axis);
        let c1 = b.scale(side);
        let c2 = nn.scale(d0);
        let c3 = mpos - c2;
        let sum = c3 + c1;
        let c4 = sum - mpos;
        let c5 = e.cross(c4);
        let dot = axis.dot(c5);
        let ang = (dot / f64::from(bp2)).asin() as f32;
        let ra = axis.transform_dir(rot_inv);
        let look = Mat3x4::look_at(Vec3::ZERO, ra, ang);
        mats[k + 1] = look.mul_mat(&mats[k]);
        k += 1;
        if k >= 4 {
            break;
        }
    }

    let out_mat = if f64::from(best) < EPS_0_001 {
        let mut m3 = mats[3];
        let up = nn.scale((EPS_0_01 - f64::from(best)) as f32);
        let cur = Vec3::new(m3.m[9], m3.m[10], m3.m[11]) + up;
        m3.m[9] = cur.x;
        m3.m[10] = cur.y;
        m3.m[11] = cur.z;
        m3
    } else {
        mats[k]
    };
    BodySettleOnPlaneOutput {
        out_mat,
        reset_pts_cursor,
    }
}

// ---------------------------------------------------------------------------
// Body_GroundStep

/// Per-point ground contact entry needed by [`body_ground_step`] and [`moving_body_settle`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BodyPointContactInfo {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub has_obj: bool,
}

/// Inputs to [`body_ground_step`].
#[derive(Debug, Clone, Copy)]
pub struct BodyGroundStepInput<'a> {
    pub dt: f32,
    pub bounce_dt: f32,
    pub k: f32,
    pub vel: [f32; 3],
    pub accel: [f32; 3],
    pub local_spin: [f32; 3],
    pub inertia: [f32; 3],
    pub mass: f32,
    pub gravity: [f32; 3],
    pub mat500: Mat3x4,
    pub mat596: Mat3x4,
    pub q912_point: [f32; 3],
    pub q912_normal: [f32; 3],
    pub points: BodyPointsView<'a>,
    pub point_contacts: &'a [BodyPointContactInfo],
    pub planes: &'a [PlaneRecord],
}

/// Branch taken by [`body_ground_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroundStepKind {
    /// Ground bounce solved; caller writes `vel`, `local_spin`, `world_spin`, `v476`, `v488`, `v3148`, `v3160` and returns.
    Bounced,
    /// Projected velocity onto `q912_normal`; caller runs `World_CheckPoint(vel, tag_proj, 150.0)` and sets `v3148 = vel * dt`.
    Projected,
    /// Moved velocity (quadratic or fallback); caller runs optional mid check-point (`check_tag`),
    /// then if `high_speed_halve` invokes vcall 36 & 38 twice, then `World_CheckPoint(vel, tag_end, 150.0)`
    /// and `v3148 = vel * dt` using the post-vcall velocity.
    Moved,
}

/// Diagnostic tag selector for quadratic root check inside [`GroundStepKind::Moved`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroundStepCheckTag {
    None,
    /// `t1 < t2` (`r = t2`, `s_mg67dcbc`).
    RootT2,
    /// `!(t1 < t2)` (`r = t1`, `s_mg67dcd8`).
    RootT1,
}

/// Outputs of [`body_ground_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyGroundStepOutput {
    pub kind: GroundStepKind,
    pub check_tag: GroundStepCheckTag,
    pub high_speed_halve: bool,
    pub reset_pts_cursor: bool,
    pub vel: [f32; 3],
    pub local_spin: [f32; 3],
    pub world_spin: [f32; 3],
    pub delta_vel: [f32; 3],  // v476
    pub delta_spin: [f32; 3], // v488
    pub frame_move: [f32; 3], // v3148 (populated on Bounced)
    pub frame_spin: [f32; 3], // v3160 (populated on Bounced)
}

fn mg_insert(d: &mut [f32; 4], h: f64) -> isize {
    if ge_or_unordered(h, f64::from(d[3])) {
        return -1;
    }
    let mut k = 0usize;
    while ge_or_unordered(h, f64::from(d[k])) {
        k += 1;
    }
    for j in (k + 1..=3).rev() {
        d[j] = d[j - 1];
    }
    d[k] = h as f32;
    k as isize
}

/// Steps a body's velocity against the ground (`Body_GroundStep`).
#[must_use]
pub fn body_ground_step(inp: &BodyGroundStepInput<'_>) -> BodyGroundStepOutput {
    const D2_LIMIT: f64 = f64::from_bits(0x4014_0000_0000_0000); // 5.0
    const BOUNCE_H: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
    const HALF: f32 = 0.5;
    const FOUR: f64 = 4.0;
    const QUARTER: f32 = 0.25;
    const THIRD: f32 = f32::from_bits(0x3eaa_aaab);
    const EIGHTH: f32 = 0.125;
    const NEG_HALF: f32 = -0.5;
    const ONE: f32 = 1.0;
    const SPEED_DELTA_RATE: f32 = 15.0;
    const MAX_SPEED: f32 = 100.0;

    let dt = inp.dt;
    let prev = v3(inp.vel);
    let mut p = prev;
    let v476;
    let mut check_tag = GroundStepCheckTag::None;
    let mut reset_pts_cursor = false;
    let r = &inp.mat500.m;

    let mg_move = |p_cur: Vec3| -> ([f32; 3], Vec3) {
        let dv = [
            (f64::from(dt) * f64::from(inp.accel[0])) as f32,
            (f64::from(dt) * f64::from(inp.accel[1])) as f32,
            (f64::from(dt) * f64::from(inp.accel[2])) as f32,
        ];
        let np = Vec3::new(
            (f64::from(p_cur.x) + f64::from(dv[0])) as f32,
            (f64::from(p_cur.y) + f64::from(dv[1])) as f32,
            (f64::from(p_cur.z) + f64::from(dv[2])) as f32,
        );
        (dv, np)
    };

    if f64::from(dt) * f64::from(inp.accel[2]) + f64::from(p.z) < 0.0 {
        let mut d = [100.0_f32; 4];
        let mut best = [0.0_f32; 3];
        let mut best_n = [0.0_f32; 3];
        let (pass, pass_len, reset_cur) = inp.points.collect_pass(true);
        reset_pts_cursor = reset_cur;

        for &(idx1, pt) in &pass[..pass_len] {
            let x = f64::from(pt[2]) * f64::from(r[6])
                + f64::from(pt[1]) * f64::from(r[3])
                + f64::from(pt[0]) * f64::from(r[0])
                + f64::from(r[9]);
            let y = (f64::from(pt[0]) * f64::from(r[1])
                + f64::from(pt[1]) * f64::from(r[4])
                + f64::from(pt[2]) * f64::from(r[7])
                + f64::from(r[10])) as f32;
            let z = (f64::from(pt[2]) * f64::from(r[8])
                + f64::from(pt[0]) * f64::from(r[2])
                + f64::from(pt[1]) * f64::from(r[5])
                + f64::from(r[11])) as f32;
            let Some(cq) = inp.point_contacts.get(idx1 - 1) else {
                continue;
            };
            let g = cq.point;
            let d0 = f64::from(g[0]) - x;
            let d1 = (f64::from(g[1]) - f64::from(y)) as f32;
            let d2 = f64::from(g[2]) - f64::from(z);
            if ge_or_unordered(f64::from(d1) * f64::from(d1) + d2 * d2 + d0 * d0, D2_LIMIT) {
                continue;
            }
            let nrm = cq.normal;
            let h = (x - f64::from(g[0])) * f64::from(nrm[0])
                + ((f64::from(y) - f64::from(g[1])) * f64::from(nrm[1])
                    + (f64::from(z) - f64::from(g[2])) * f64::from(nrm[2]));
            if mg_insert(&mut d, h) == 0 {
                best = g;
                best_n = nrm;
            }
        }

        let d0 = d[0];
        if f64::from(d0) < BOUNCE_H
            && let Some((a, b)) = body_bounce(
                &inp.mat500,
                arr3(p),
                inp.local_spin,
                inp.inertia,
                best,
                best_n,
                inp.mass,
                inp.bounce_dt,
                inp.gravity,
            )
        {
            let v488 = Vec3::new(
                (f64::from(b[0]) * f64::from(dt)) as f32,
                (f64::from(b[1]) * f64::from(dt)) as f32,
                (f64::from(b[2]) * f64::from(dt)) as f32,
            );
            let v476_v = Vec3::new(
                (f64::from(a[0]) * f64::from(dt)) as f32,
                (f64::from(a[1]) * f64::from(dt)) as f32,
                (f64::from(a[2]) * f64::from(dt)) as f32,
            );
            let new_p = p + v476_v;
            let new_w = v3(inp.local_spin) + v488;
            let m = new_w.mul_components(v3(inp.inertia));
            let world_spin = [
                (f64::from(r[3]) * f64::from(m.y)
                    + f64::from(r[6]) * f64::from(m.z)
                    + f64::from(m.x) * f64::from(r[0])) as f32,
                (f64::from(r[4]) * f64::from(m.y)
                    + f64::from(r[1]) * f64::from(m.x)
                    + f64::from(r[7]) * f64::from(m.z)) as f32,
                (f64::from(r[5]) * f64::from(m.y)
                    + f64::from(r[2]) * f64::from(m.x)
                    + f64::from(r[8]) * f64::from(m.z)) as f32,
            ];
            let frame_move = [
                (f64::from(dt) * f64::from(new_p.x)) as f32,
                (f64::from(dt) * f64::from(new_p.y)) as f32,
                (f64::from(dt) * f64::from(new_p.z)) as f32,
            ];
            let frame_spin = [
                (f64::from(dt) * f64::from(new_w.x)) as f32,
                (f64::from(dt) * f64::from(new_w.y)) as f32,
                (f64::from(dt) * f64::from(new_w.z)) as f32,
            ];
            return BodyGroundStepOutput {
                kind: GroundStepKind::Bounced,
                check_tag: GroundStepCheckTag::None,
                high_speed_halve: false,
                reset_pts_cursor,
                vel: arr3(new_p),
                local_spin: arr3(new_w),
                world_spin,
                delta_vel: arr3(v476_v),
                delta_spin: arr3(v488),
                frame_move,
                frame_spin,
            };
        }

        d = [100.0_f32; 4];
        for pl in inp.planes {
            let q = pl.point;
            let x = f64::from(r[0]) * f64::from(q[0])
                + f64::from(r[6]) * f64::from(q[2])
                + f64::from(r[3]) * f64::from(q[1])
                + f64::from(r[9]);
            let y = (f64::from(r[1]) * f64::from(q[0])
                + f64::from(q[2]) * f64::from(r[7])
                + f64::from(r[4]) * f64::from(q[1])
                + f64::from(r[10])) as f32;
            let z = (f64::from(q[1]) * f64::from(r[5])
                + f64::from(r[2]) * f64::from(q[0])
                + f64::from(q[2]) * f64::from(r[8])
                + f64::from(r[11])) as f32;
            let h = (x - f64::from(inp.q912_point[0])) * f64::from(inp.q912_normal[0])
                + (f64::from(y) - f64::from(inp.q912_point[1])) * f64::from(inp.q912_normal[1])
                + (f64::from(z) - f64::from(inp.q912_point[2])) * f64::from(inp.q912_normal[2]);
            let _ = mg_insert(&mut d, h);
        }

        let t = (f64::from(dt) * f64::from(inp.accel[2]) * f64::from(dt) * f64::from(HALF)).abs()
            * FOUR;
        let hh = if t < f64::from(d[0]) {
            (f64::from(d[0]) * f64::from(HALF) - f64::from(d0)) * f64::from(QUARTER)
        } else {
            (f64::from(d[0]) * f64::from(THIRD) - f64::from(d0)) * f64::from(EIGHTH)
        } + f64::from(d0);

        let nrm = inp.q912_normal;
        if hh < 0.0
            && f64::from(p.z) * f64::from(nrm[2])
                + f64::from(p.y) * f64::from(nrm[1])
                + f64::from(p.x) * f64::from(nrm[0])
                < 0.0
        {
            let c1 = f64::from(p.z) * f64::from(nrm[1]) - f64::from(nrm[2]) * f64::from(p.y);
            let c2 =
                (f64::from(nrm[2]) * f64::from(p.x) - f64::from(nrm[0]) * f64::from(p.z)) as f32;
            let c3 =
                (f64::from(nrm[0]) * f64::from(p.y) - f64::from(p.x) * f64::from(nrm[1])) as f32;
            let np = [
                (f64::from(c2) * f64::from(nrm[2]) - f64::from(c3) * f64::from(nrm[1])) as f32,
                (f64::from(c3) * f64::from(nrm[0]) - c1 * f64::from(nrm[2])) as f32,
                (c1 * f64::from(nrm[1]) - f64::from(c2) * f64::from(nrm[0])) as f32,
            ];
            return BodyGroundStepOutput {
                kind: GroundStepKind::Projected,
                check_tag: GroundStepCheckTag::None,
                high_speed_halve: false,
                reset_pts_cursor,
                vel: np,
                local_spin: inp.local_spin,
                world_spin: [0.0; 3],
                delta_vel: [0.0; 3],
                delta_spin: [0.0; 3],
                frame_move: [
                    (f64::from(dt) * f64::from(np[0])) as f32,
                    (f64::from(dt) * f64::from(np[1])) as f32,
                    (f64::from(dt) * f64::from(np[2])) as f32,
                ],
                frame_spin: [0.0; 3],
            };
        }

        let qa = (f64::from(inp.accel[2]) * f64::from(NEG_HALF)) as f32;
        let qb = (-f64::from(p.z)) as f32;
        let qc = (-hh) as f32;
        let (roots, t1, t2) = solve_quadratic(qa, qb, qc);
        if roots != 0 {
            let mut root = if t1 < t2 {
                check_tag = GroundStepCheckTag::RootT2;
                t2
            } else {
                check_tag = GroundStepCheckTag::RootT1;
                t1
            };
            if f64::from(dt) < f64::from(root).abs() {
                root = (if root > 0.0 { 1.0 } else { -1.0 } * f64::from(dt)) as f32;
            }
            let f = (f64::from(ONE) - f64::from(inp.k)) * f64::from(root)
                + f64::from(dt) * f64::from(inp.k);
            v476 = [
                (f * f64::from(inp.accel[0])) as f32,
                (f * f64::from(inp.accel[1])) as f32,
                (f * f64::from(inp.accel[2])) as f32,
            ];
            p = Vec3::new(
                (f64::from(v476[0]) + f64::from(p.x)) as f32,
                (f64::from(p.y) + f64::from(v476[1])) as f32,
                (f64::from(p.z) + f64::from(v476[2])) as f32,
            );
        } else {
            let (dv, np) = mg_move(p);
            v476 = dv;
            p = np;
        }
    } else {
        let (dv, np) = mg_move(p);
        v476 = dv;
        p = np;
    }

    let delta = Vec3::new(
        (f64::from(p.x) - f64::from(prev.x)) as f32,
        (f64::from(p.y) - f64::from(prev.y)) as f32,
        (f64::from(p.z) - f64::from(prev.z)) as f32,
    );
    let l1 = p.length() as f32;
    let high_speed_halve =
        f64::from(dt) * f64::from(SPEED_DELTA_RATE) < delta.length() || l1 > MAX_SPEED;

    BodyGroundStepOutput {
        kind: GroundStepKind::Moved,
        check_tag,
        high_speed_halve,
        reset_pts_cursor,
        vel: arr3(p),
        local_spin: inp.local_spin,
        world_spin: [0.0; 3],
        delta_vel: v476,
        delta_spin: [0.0; 3],
        frame_move: arr3(p.scale(dt)),
        frame_spin: [0.0; 3],
    }
}

// ---------------------------------------------------------------------------
// Body_OntoPlane pose math

/// Result of [`body_onto_plane_pose`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyOntoPlaneOutput {
    pub mat: Mat3x4,
    pub inv_mat: Mat3x4,
    pub lifted_pt: [f32; 3],
}

/// Computes the projected (and optionally heading-aligned) pose `M`, `M.inverse()`,
/// and lifted plane point `q` for `Body_OntoPlane` .
#[must_use]
pub fn body_onto_plane_pose(
    mat500: &Mat3x4,
    state_3568: i32,
    plane_pt: [f32; 3],
    plane_nrm: [f32; 3],
    ahead_axis: [f32; 3],
    align: bool,
) -> BodyOntoPlaneOutput {
    const FLAT_UP_Z: f64 = f64::from_bits(0x3fe6_6666_6666_6666); // 0.7
    const MODE2_LIFT: f32 = f32::from_bits(0x3ecc_cccd); // 0.4f

    let mut q = plane_pt;
    if state_3568 == 2 && f64::from(mat500.m[8]) > FLAT_UP_Z {
        let ny = (f64::from(plane_nrm[1]) * f64::from(MODE2_LIFT)) as f32;
        let nz = (f64::from(plane_nrm[2]) * f64::from(MODE2_LIFT)) as f32;
        q = [
            (f64::from(plane_nrm[0]) * f64::from(MODE2_LIFT) + f64::from(plane_pt[0])) as f32,
            (f64::from(ny) + f64::from(plane_pt[1])) as f32,
            (f64::from(nz) + f64::from(plane_pt[2])) as f32,
        ];
    }

    let c = [mat500.m[9], mat500.m[10], mat500.m[11]];
    let dist = ((f64::from(c[0]) - f64::from(q[0])) * f64::from(plane_nrm[0])
        + (f64::from(c[2]) - f64::from(q[2])) * f64::from(plane_nrm[2])
        + (f64::from(c[1]) - f64::from(q[1])) * f64::from(plane_nrm[1])) as f32;
    let ang_d = matrix_to_angles(mat500);
    let ang3 = ang_d[3] as f32;

    let dy = (f64::from(dist) * f64::from(plane_nrm[1])) as f32;
    let dz = (f64::from(dist) * f64::from(plane_nrm[2])) as f32;
    let r = [
        (f64::from(c[0]) - f64::from(dist) * f64::from(plane_nrm[0])) as f32,
        (f64::from(c[1]) - f64::from(dy)) as f32,
        (f64::from(c[2]) - f64::from(dz)) as f32,
    ];

    let mut m = *mat500;
    if align {
        let rm = &mat500.m;
        let a = ahead_axis;
        let f = Vec3::new(
            (f64::from(a[2]) * f64::from(rm[6])
                + f64::from(a[1]) * f64::from(rm[3])
                + f64::from(a[0]) * f64::from(rm[0])) as f32,
            (f64::from(a[2]) * f64::from(rm[7])
                + f64::from(a[1]) * f64::from(rm[4])
                + f64::from(a[0]) * f64::from(rm[1])) as f32,
            (f64::from(a[2]) * f64::from(rm[8])
                + f64::from(a[1]) * f64::from(rm[5])
                + f64::from(a[0]) * f64::from(rm[2])) as f32,
        );
        let g = Vec3::new(
            (f64::from(f.z) * f64::from(plane_nrm[1]) - f64::from(f.y) * f64::from(plane_nrm[2]))
                as f32,
            (f64::from(f.x) * f64::from(plane_nrm[2]) - f64::from(f.z) * f64::from(plane_nrm[0]))
                as f32,
            (f64::from(f.y) * f64::from(plane_nrm[0]) - f64::from(f.x) * f64::from(plane_nrm[1]))
                as f32,
        );
        let n = v3(plane_nrm);
        let h = g.cross(n).normalized();
        let e = h.cross(n);
        let a1 = (-f64::from(h.z).asin()) as f32;
        let a2 = -f64::from(e.z).asin();
        m = matrix_from_pose(
            f64::from(r[0]),
            f64::from(r[1]),
            f64::from(r[2]),
            f64::from(ang3),
            f64::from(a1),
            a2,
        );
    }
    m.m[9] = r[0];
    m.m[10] = r[1];
    m.m[11] = r[2];
    let inv_mat = m.inverse();

    BodyOntoPlaneOutput {
        mat: m,
        inv_mat,
        lifted_pt: q,
    }
}

// ---------------------------------------------------------------------------
// Body_ResetPoints lift math — shared with MovingItem_Place

/// Result of [`body_reset_points_lift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyResetLiftOutput {
    pub updated: bool,
    pub lifted_pos: [f32; 3],
}

fn bp_lift(base_pos: [f32; 3], dir: [f32; 3], k: f64) -> [f32; 3] {
    [
        (f64::from((k * f64::from(dir[0])) as f32) + f64::from(base_pos[0])) as f32,
        (f64::from((k * f64::from(dir[1])) as f32) + f64::from(base_pos[1])) as f32,
        (k * f64::from(dir[2]) + f64::from(base_pos[2])) as f32,
    ]
}

fn bp_lift_below(base_pos: [f32; 3], normal: [f32; 3], d: f64, h: f32) -> Option<[f32; 3]> {
    if le_or_unordered(f64::from(h) + EPS_0_01, d) {
        return None;
    }
    Some(bp_lift(base_pos, normal, f64::from(h) - d + EPS_0_01))
}

/// Computes the lifted step position (`v1732`) for `Body_ResetPoints` (
/// kinds `1..=4`) and `MovingItem_Place` (call with `kind = 2`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn body_reset_points_lift(
    kind: i32,
    probe_pos: [f32; 3],
    base_pos: [f32; 3],
    plane_pt: [f32; 3],
    plane_nrm: [f32; 3],
    r_box: f32,   // f3276
    r_wheel: f32, // f3280
    r_rim: f32,   // f3284
) -> BodyResetLiftOutput {
    const WHEEL_FLAT_NZ: f64 = f64::from_bits(0x3fe9_9999_9999_999a); // 0.8
    const WHEEL_SLOPE_K: f64 = f64::from_bits(0x3fef_ff2e_48e8_a71e); // ~0.9999

    let dx = f64::from(probe_pos[0]) - f64::from(plane_pt[0]);
    let dy = f64::from(probe_pos[1]) - f64::from(plane_pt[1]);
    let dz = f64::from(probe_pos[2]) - f64::from(plane_pt[2]);
    let d =
        dz * f64::from(plane_nrm[2]) + dy * f64::from(plane_nrm[1]) + dx * f64::from(plane_nrm[0]);

    let lifted = match kind {
        1 => bp_lift_below(base_pos, plane_nrm, d, r_box),
        3 => {
            let nz = plane_nrm[2];
            if f64::from(nz).abs() > WHEEL_FLAT_NZ {
                bp_lift_below(base_pos, plane_nrm, f64::from(d as f32), r_wheel)
            } else {
                let h = (f64::from(r_wheel)
                    / safe_sqrt(1.0 - f64::from(nz) * f64::from(nz) * WHEEL_SLOPE_K))
                    as f32;
                let v = arr3(Vec3::new(plane_nrm[0], plane_nrm[1], 0.0).normalized());
                Some(bp_lift(
                    base_pos,
                    v,
                    f64::from(h) - f64::from(d as f32) + EPS_0_01,
                ))
            }
        }
        2 | 4 => bp_lift_below(base_pos, plane_nrm, d, r_rim),
        _ => None,
    };

    match lifted {
        Some(lifted_pos) => BodyResetLiftOutput {
            updated: true,
            lifted_pos,
        },
        None => BodyResetLiftOutput {
            updated: false,
            lifted_pos: base_pos,
        },
    }
}

// ---------------------------------------------------------------------------
// Body_UpdateLying

/// Error returned by [`body_update_lying`] when `pending_mode` (`i3980`) is outside `0..=3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidLyingModeError;

/// Host check required to complete a pending lying/attached transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LyingCheckKind {
    None,
    /// Caller sets `i3588 = 1`, calls `Body_SetContactMode(s, 0)`, and commits if `i3588 == 0`.
    ContactModeZero,
    /// Caller calls `Body_AttachedInReach(s)` and commits if null.
    AttachedInReach,
}

/// Output of [`body_update_lying`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyUpdateLyingOutput {
    pub mode: i32,
    pub pending_mode: i32,
    pub check: LyingCheckKind,
}

/// Evaluates frustum proximity against `cam_mat` (`g_ls6969a0`) and pending
/// mode transitions (`Body_UpdateLying`).
pub fn body_update_lying(
    flags1196: u32,
    mut mode: i32,
    mut pending_mode: i32,
    pos: [f32; 3],
    cam_mat: &Mat3x4,
) -> Result<BodyUpdateLyingOutput, InvalidLyingModeError> {
    const R2_ST2_NEAR: f32 = f32::from_bits(0x4244_0000); // 49.0
    const R2_ST2_FAR: f32 = f32::from_bits(0x4461_0000); // 900.0
    const R2_ST01_NEAR: f32 = f32::from_bits(0x4361_0000); // 225.0
    const R2_ST01_FAR: f32 = f32::from_bits(0x461c_4000); // 10000.0

    let ls_place = || -> ([f32; 3], f64) {
        let m = &cam_mat.m;
        let a0 = f64::from(pos[0]);
        let a1 = f64::from(pos[1]);
        let a2 = f64::from(pos[2]);
        let vx =
            (f64::from(m[0]) * a0 + f64::from(m[6]) * a2 + f64::from(m[3]) * a1 + f64::from(m[9]))
                as f32;
        let vy =
            (f64::from(m[1]) * a0 + f64::from(m[7]) * a2 + f64::from(m[4]) * a1 + f64::from(m[10]))
                as f32;
        let z =
            f64::from(m[2]) * a0 + f64::from(m[8]) * a2 + f64::from(m[5]) * a1 + f64::from(m[11]);
        let vz = z as f32;
        let r2 = f64::from(vx) * f64::from(vx) + f64::from(vy) * f64::from(vy) + z * z;
        ([vx, vy, vz], r2)
    };

    if (flags1196 & 1) != 0 {
        if mode == 0 || mode == 1 {
            let (v, r2) = ls_place();
            if r2 < f64::from(R2_ST01_NEAR)
                || (r2 < f64::from(R2_ST01_FAR)
                    && (f64::from(v[0]).abs() < f64::from(v[1])
                        || f64::from(v[2]).abs() < f64::from(v[1])))
            {
                pending_mode = 3;
            }
        } else if mode == 2 {
            let (v, r2) = ls_place();
            if r2 < f64::from(R2_ST2_NEAR)
                || (r2 < f64::from(R2_ST2_FAR)
                    && (f64::from(v[0]).abs() < f64::from(v[1])
                        || f64::from(v[2]).abs() < f64::from(v[1])))
            {
                mode = 3;
            }
        }
    }

    if pending_mode != 3 && pending_mode != 2 {
        if pending_mode != 0 && pending_mode != 1 {
            return Err(InvalidLyingModeError);
        }
        return Ok(BodyUpdateLyingOutput {
            mode,
            pending_mode,
            check: LyingCheckKind::None,
        });
    }

    if pending_mode == mode {
        return Ok(BodyUpdateLyingOutput {
            mode,
            pending_mode,
            check: LyingCheckKind::None,
        });
    }

    let check = if pending_mode == 3 {
        LyingCheckKind::ContactModeZero
    } else {
        LyingCheckKind::AttachedInReach
    };
    Ok(BodyUpdateLyingOutput {
        mode,
        pending_mode,
        check,
    })
}

// ---------------------------------------------------------------------------
// Body_NearestContact selection & weighted-mean aggregation

/// One compact contact sample from `ContactSet` for [`body_nearest_contact_select`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ContactSample {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub share: f32,
    pub depth: f32,
    pub flag: i32,
    pub point_idx: i32,
}

/// Output of [`body_nearest_contact_select`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestContactOutput {
    pub best_idx: usize,
    pub new_scale: f32,
    pub value: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub flags: i32,
}

/// Selects the nearest contact, computes the reverse-order weighted-mean point
/// and normalized normal when `!has_nb`, and builds return bitflags
/// (`Body_NearestContact`).
#[must_use]
pub fn body_nearest_contact_select(
    contacts: &[ContactSample],
    scale: f32,
    iter_mode: i32,
    first_vals: &[i32],
    has_ground: bool,
    has_nb: bool,
    has_other: bool,
) -> Option<NearestContactOutput> {
    const INIT_NEAREST: f32 = f32::from_bits(0x42c8_0000); // 100.0
    const COS_THRESH: f64 = f64::from_bits(0x3fef_ff2e_48e8_a71e);
    const WEIGHT_BIAS: f64 = f64::from_bits(0x3ff0_28f5_c28f_5c29); // 1.01

    if contacts.is_empty() {
        return None;
    }

    let mut best = 0usize;
    let mut best_value = 0.0_f32;
    let mut nearest = INIT_NEAREST;
    for (i, c) in contacts.iter().enumerate() {
        if c.flag != 0 && nearest > c.share {
            best = i;
            nearest = c.share;
            best_value = c.depth;
        }
    }

    let best_c = contacts[best];
    let new_scale = best_c.share * scale;
    let (point, normal) = if !has_nb {
        let p = best_c.point;
        let nb0 = best_c.normal;
        let mut acc = Vec3::ZERO;
        let mut wsum = 0.0_f32;
        for c in contacts.iter().rev() {
            if c.flag == 0 {
                continue;
            }
            let dot = f64::from(c.normal[2]) * f64::from(nb0[2])
                + f64::from(c.normal[0]) * f64::from(nb0[0])
                + f64::from(c.normal[1]) * f64::from(nb0[1]);
            if le_or_unordered(dot, COS_THRESH) {
                continue;
            }
            let w = (WEIGHT_BIAS - f64::from(c.share)) as f32;
            let v = Vec3::new(
                (c.point[0] - p[0]) * w,
                (c.point[1] - p[1]) * w,
                (c.point[2] - p[2]) * w,
            );
            acc += v;
            wsum = (WEIGHT_BIAS - f64::from(c.share) + f64::from(wsum)) as f32;
        }
        acc /= wsum;
        acc += v3(p);
        (arr3(acc), arr3(v3(nb0).normalized()))
    } else {
        (best_c.point, best_c.normal)
    };

    let mut flags = 0_i32;
    if iter_mode == 0
        && let Ok(pidx) = usize::try_from(best_c.point_idx)
        && let Some(&fv) = first_vals.get(pidx)
    {
        let s = fv as u32;
        if (s & 1) != 0 {
            flags = 0x0400_0000;
        }
        if (s & 2) != 0 {
            flags |= 0x0200_0000;
        }
    }
    if best_c.flag == -1 {
        flags |= 0x0800_0000;
    }
    if has_ground {
        flags |= 3;
    }
    if has_nb {
        flags |= 8;
    }
    if has_other {
        flags |= 4;
    }

    Some(NearestContactOutput {
        best_idx: best,
        new_scale,
        value: best_value,
        point,
        normal,
        flags,
    })
}

// ---------------------------------------------------------------------------
// MovingBody_Settle

/// Inputs to [`moving_body_settle`].
#[derive(Debug, Clone, Copy)]
pub struct MovingBodySettleInput<'a> {
    pub vel: [f32; 3],
    pub spin: [f32; 3],
    pub ground: i32,
    pub flags1196: u32,
    pub move_mode: i32,
    pub size_f400: f32,
    pub frame_dt: f64,
    pub mat500: Mat3x4,
    /// Saved rest translation (`mat548.m[9..12]`), applied by `vcall 35` before the rest ray-cast.
    pub rest_pos: [f32; 3],
    pub q912_normal: [f32; 3],
    pub q912_has_obj: bool,
    pub up_axis: [f32; 3],
    pub planes: &'a [PlaneRecord],
    pub points: BodyPointsView<'a>,
    pub point_contacts: &'a [BodyPointContactInfo],
}

/// Branch decision produced by [`moving_body_settle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodySettleBranch {
    /// Mode-2 upright pose (`upright_mat`), then `Body_ProbeGround(s, 0)`.
    UprightProbe,
    /// `!(fl & 8)` -> `vcall 35(pb800, mat500)`.
    PlaceCurrent,
    /// Slow and flat on ground: `vcall 35(savedRoom, mat548)`, then optional probe/ray and sleep check.
    RestPose,
    /// Active motion: optionally damp `vel` via `vcall 36`, then `vcall 35(pb800, mat500)`.
    NormalStep,
}

/// Sub-action inside [`BodySettleBranch::RestPose`] when `(flags1196 & 2) != 0 && !planes.is_empty()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyRestProbeKind {
    None,
    ProbeGround,
    RayCast,
}

/// Output of [`moving_body_settle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingBodySettleOutput {
    pub branch: BodySettleBranch,
    pub rest_probe: BodyRestProbeKind,
    pub upright_mat: Mat3x4,
    pub ray_from: [f32; 3],
    pub ray_to: [f32; 3],
    pub damp_vel: bool,
    pub damped_vel: [f32; 3],
    pub reset_pts_cursor: bool,
}

/// Evaluates body settling state machine, min plane dot, rest ray probe endpoints,
/// and 3-nearest ground contact velocity decay (`MovingBody_Settle` /).
///
/// Preserves exact `f32` intermediate arithmetic from `src/truck/moving_bodies.cpp:3624-3757`.
#[must_use]
pub fn moving_body_settle(inp: &MovingBodySettleInput<'_>) -> MovingBodySettleOutput {
    const FLAT_NORMAL_Z: f64 = f64::from_bits(0x3fe3_3333_3333_3333); // 0.6
    const VEL2_STILL: f64 = f64::from_bits(0x3f94_7ae1_47ae_147b); // 0.02
    const MIN_DOT_STILL: f64 = f64::from_bits(0xbfef_ae14_7ae1_47ae); // -0.99
    const HALF: f64 = 0.5;
    const THIRD_THRESH_K: f64 = f64::from_bits(0x3fa9_9999_9999_999a); // 0.05
    const RAY_DOWN_MULT: f32 = 3.0;
    const DECAY_BASE: f64 = f64::from_bits(0x3fef_0a3d_70a3_d70a); // 0.97

    let mut out = MovingBodySettleOutput {
        branch: BodySettleBranch::NormalStep,
        rest_probe: BodyRestProbeKind::None,
        upright_mat: inp.mat500,
        ray_from: [0.0; 3],
        ray_to: [0.0; 3],
        damp_vel: false,
        damped_vel: inp.vel,
        reset_pts_cursor: false,
    };

    let v = inp.vel;
    let w = inp.spin;
    // Retail computes v2/w2 in f32 before storing to V(96)/V(40).
    let v2 = (v[2] * v[2] + v[1] * v[1]) + v[0] * v[0];
    let w2 = (w[2] * w[2] + w[1] * w[1]) + w[0] * w[0];
    let ground = inp.ground != 0;
    let m = &inp.mat500.m;

    let mut min_dot = 1.0_f32;
    if ground
        && gt_or_unordered(f64::from(inp.q912_normal[2]), FLAT_NORMAL_Z)
        && !inp.planes.is_empty()
    {
        for pl in inp.planes {
            let p = pl.normal;
            let a = f64::from((m[0] * p[0] + m[6] * p[2]) + m[3] * p[1]);
            let b = f64::from((m[1] * p[0] + m[7] * p[2]) + m[4] * p[1]);
            let c = f64::from((p[1] * m[5] + m[2] * p[0]) + m[8] * p[2]);
            let val = (c * f64::from(inp.q912_normal[2]) + a * f64::from(inp.q912_normal[0]))
                + b * f64::from(inp.q912_normal[1]);
            if val < f64::from(min_dot) {
                min_dot = val as f32;
            }
        }
    } else {
        min_dot = -1.0_f32;
    }

    if (inp.flags1196 & 0x100) == 0 && inp.move_mode == 2 && ground {
        let dec = matrix_to_angles(&inp.mat500);
        out.branch = BodySettleBranch::UprightProbe;
        out.upright_mat = matrix_from_pose(
            f64::from(dec[0] as f32),
            f64::from(dec[1] as f32),
            f64::from(dec[2] as f32),
            f64::from(dec[3] as f32),
            0.0,
            0.0,
        );
        return out;
    }

    if (inp.flags1196 & 8) == 0 {
        out.branch = BodySettleBranch::PlaceCurrent;
        return out;
    }

    if ground
        && f64::from(v2) <= VEL2_STILL
        && f64::from(w2) <= EPS_0_01
        && f64::from(min_dot) <= MIN_DOT_STILL
    {
        out.branch = BodySettleBranch::RestPose;
        if (inp.flags1196 & 2) != 0 && !inp.planes.is_empty() {
            if gt_or_unordered(f64::from(inp.q912_normal[2]), FLAT_NORMAL_Z) && !inp.q912_has_obj {
                out.rest_probe = BodyRestProbeKind::ProbeGround;
            } else {
                let mut max_r2 = 0.0_f32;
                for pl in inp.planes.iter().take(2) {
                    let pt = pl.point;
                    let q = f64::from((pt[1] * pt[1] + pt[2] * pt[2]) + pt[0] * pt[0]);
                    if gt_or_unordered(q, f64::from(max_r2)) {
                        max_r2 = q as f32;
                    }
                }
                let r = safe_sqrt(f64::from(max_r2));
                let d = r + r;
                let up = inp.up_axis;
                let u0 = (d * f64::from(up[0])) as f32;
                let u1 = (d * f64::from(up[1])) as f32;
                let uz = d * f64::from(up[2]);
                // `vcall 35` (`SceneObj_SetPosition`) copies `mat548` into `mat500` and clamps
                // `z < -2000.0` (or NaN) to `-1000.0` before the ray-cast executes.
                let mut rp = inp.rest_pos;
                if lt_or_unordered(f64::from(rp[2]), -2000.0) {
                    rp[2] = -1000.0;
                }
                let from = [u0 + rp[0], u1 + rp[1], (uz + f64::from(rp[2])) as f32];
                let rk = r * f64::from(RAY_DOWN_MULT);
                let r0 = (rk * f64::from(up[0])) as f32;
                let r1 = (rk * f64::from(up[1])) as f32;
                let rz = rk * f64::from(up[2]);
                let to = [from[0] - r0, from[1] - r1, (f64::from(from[2]) - rz) as f32];
                out.rest_probe = BodyRestProbeKind::RayCast;
                out.ray_from = from;
                out.ray_to = to;
            }
        }
        return out;
    }

    // NormalStep: 3 nearest ground contacts below body.
    let mut min0 = inp.size_f400; // V(40)
    let mut min1 = inp.size_f400; // V(36)
    let mut min2 = inp.size_f400; // V(16)
    let (pass, pass_len, reset_cur) = inp.points.collect_pass(true);
    out.reset_pts_cursor = reset_cur;

    for &(idx1, pt) in &pass[..pass_len] {
        let Some(cq) = inp.point_contacts.get(idx1 - 1) else {
            continue;
        };
        let wx = f64::from(((pt[2] * m[6] + pt[1] * m[3]) + pt[0] * m[0]) + m[9]);
        let wy = ((pt[0] * m[1] + pt[2] * m[7]) + pt[1] * m[4]) + m[10];
        let wz = ((pt[2] * m[8] + pt[1] * m[5]) + pt[0] * m[2]) + m[11];
        let dx = wx - f64::from(cq.point[0]);
        let dy = wy - cq.point[1];
        let dz = wz - cq.point[2];
        let dist = (f64::from(cq.normal[2] * dz + cq.normal[1] * dy) + f64::from(cq.normal[0]) * dx)
            .abs() as f32;
        if cq.has_obj {
            continue;
        }
        let q = (dx * dx + f64::from(dy * dy)) + f64::from(dz * dz);
        if ge_or_unordered(q, f64::from(inp.size_f400)) {
            continue;
        }
        if f64::from(inp.size_f400) * HALF <= f64::from(dist) {
            continue;
        }
        if dist < min0 {
            min2 = min1;
            min1 = min0;
            min0 = dist;
        } else if dist < min1 {
            min2 = min1;
            min1 = dist;
        } else if dist < min2 {
            min2 = dist;
        }
    }

    if gt_or_unordered(f64::from(inp.size_f400) * THIRD_THRESH_K, f64::from(min2)) {
        let p = DECAY_BASE.powf(inp.frame_dt + inp.frame_dt) as f32;
        if v2 < 1.0 {
            out.damp_vel = true;
            out.damped_vel = arr3(v3(inp.vel).scale(p));
        }
    }

    out.branch = BodySettleBranch::NormalStep;
    out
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
    fn damage_progress_and_body_level_step_cover_all_regimes() {
        let mut dp = DamageProgress {
            step: 0,
            max_step: 10,
            part: 0.0,
            rate: 0.5,
        };
        dp.set_step(-1);
        assert_eq!(dp.step, 0);
        dp.set_step(11);
        assert_eq!(dp.step, 0);
        dp.set_step(4);
        assert_eq!(dp.step, 4);
        approx(dp.part, 0.4, 1e-6);

        dp.set_part(-0.1);
        assert_eq!(dp.step, 4);
        dp.set_part(f32::NAN);
        assert_eq!(dp.step, 4);
        dp.set_part(1.5);
        assert_eq!(dp.step, 4);
        dp.set_part(0.75);
        assert_eq!(dp.step, 7);

        let mut arr = [dp];
        let mut changed = 0;
        let mut finished = 0;
        assert!(!DamageProgress::advance_indexed(
            &mut arr,
            -1,
            0.1,
            &mut changed,
            &mut finished
        ));
        assert!(DamageProgress::advance_indexed(
            &mut arr,
            0,
            0.2,
            &mut changed,
            &mut finished
        ));
        assert_eq!((arr[0].step, changed, finished), (8, 1, 0));
        assert!(DamageProgress::advance_indexed(
            &mut arr,
            0,
            1.0,
            &mut changed,
            &mut finished
        ));
        assert_eq!(
            (arr[0].step, arr[0].part, changed, finished),
            (10, 1.0, 2, 1)
        );

        // BodyLevel_Step: zero & NaN amount
        let mut lvl = DamageProgress {
            step: 5,
            max_step: 10,
            part: 0.5,
            rate: 0.0,
        };
        let mut amt = 0.0;
        assert!(!body_level_step(&mut lvl, &mut amt, 2.0));
        amt = f32::NAN;
        assert!(!body_level_step(&mut lvl, &mut amt, 2.0));

        // Zero rate clears part/step and returns true
        amt = 0.2;
        assert!(body_level_step(&mut lvl, &mut amt, 0.0));
        assert_eq!((lvl.step, lvl.part), (0, 0.0));

        // Positive amount partially consumes positive part
        lvl.part = 0.5;
        lvl.step = 5;
        amt = 0.4; // rate = 2.0 => q = 1.0 > 0.4 => consumes all amount
        assert!(body_level_step(&mut lvl, &mut amt, 2.0));
        approx(lvl.part, 0.3, 1e-6);
        assert_eq!((lvl.step, amt), (3, 0.0));

        // Positive amount fully clears negative part with leftover
        lvl.part = -0.25;
        amt = 1.0; // rate = 2.0 => |q| = 0.5 <= 1.0
        assert!(!body_level_step(&mut lvl, &mut amt, 2.0));
        approx(amt, 0.5, 1e-6);
        assert_eq!((lvl.part, lvl.step), (0.0, 0));

        // Negative amount saturating negative part sets part = -1.0 AND positive step = max_step
        lvl.part = -0.5;
        amt = -2.0; // rate = 2.0 => u = 1.0, |amt| = 2.0 >= 1.0
        assert!(!body_level_step(&mut lvl, &mut amt, 2.0));
        assert_eq!((lvl.part, lvl.step), (-1.0, 10));
        approx(amt, -1.0, 1e-6);
    }

    #[test]
    fn update_planes_box_bounds_and_containment() {
        let lp = [
            plane_set_with_point([1.0, 0.0, 0.0, -2.0]),
            plane_set_with_point([-1.0, 0.0, 0.0, -2.0]),
        ];
        let pts = [[-1.0, -3.0, -4.0], [2.0, 5.0, 6.0]];
        let upd = body_update_planes(&Mat3x4::IDENTITY, &lp, &pts, &[]);
        assert_eq!(upd.plane_count, 2);
        approx(upd.min_plane_dist, 2.0, 1e-6);
        // Retail order: [minX, maxX, maxY, minY, maxZ, minZ]
        assert_eq!(upd.box_bounds, [-1.0, 2.0, 5.0, -3.0, 6.0, -4.0]);

        // Empty points sentinel
        let empty = body_update_planes(&Mat3x4::IDENTITY, &[], &[], &[]);
        assert_eq!(empty.min_plane_dist, 0.0);
        assert_eq!(
            empty.box_bounds,
            [
                1_000_000.0,
                -1_000_000.0,
                -1_000_000.0,
                1_000_000.0,
                -1_000_000.0,
                1_000_000.0
            ]
        );

        assert!(body_contains_point(
            &Mat3x4::IDENTITY,
            &upd.planes[..2],
            [1.5, 0.0, 0.0]
        ));
        assert!(!body_contains_point(
            &Mat3x4::IDENTITY,
            &upd.planes[..2],
            [2.5, 0.0, 0.0]
        ));
        assert!(body_segment_near_box(
            &Mat3x4::IDENTITY,
            upd.box_bounds,
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0]
        ));
        assert!(!body_segment_near_box(
            &Mat3x4::IDENTITY,
            upd.box_bounds,
            [10.0, 0.0, 0.0],
            [12.0, 0.0, 0.0]
        ));
    }

    #[test]
    fn bodies_overlap_carryover_and_cursor_preservation() {
        let box_planes = [
            plane_set_with_point([1.0, 0.0, 0.0, -1.0]),
            plane_set_with_point([-1.0, 0.0, 0.0, -1.0]),
            plane_set_with_point([0.0, 1.0, 0.0, -1.0]),
            plane_set_with_point([0.0, -1.0, 0.0, -1.0]),
            plane_set_with_point([0.0, 0.0, 1.0, -1.0]),
            plane_set_with_point([0.0, 0.0, -1.0, -1.0]),
        ];
        // Outer sphere miss preserves all cursors
        let far_b = Mat3x4::translation(Vec3::new(100.0, 0.0, 0.0));
        let miss = bodies_overlap(
            [0.0; 3],
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            2.0,
            0.5,
            &[[0.5, 0.0, 0.0]],
            0,
            &box_planes,
            0,
            [0.0; 3],
            &far_b,
            &far_b.inverse(),
            2.0,
            0.5,
            &[],
            0,
            &box_planes,
            0,
        );
        assert!(!miss.overlap);
        assert!(!miss.reset_a_pts_cursor);
        assert!(!miss.reset_b_pts_cursor);

        // 0-point body B inherits A's last point `pt` in loop 2 (retail carry-over quirk)
        let mb = Mat3x4::translation(Vec3::new(1.5, 0.0, 0.0));
        let pb = mb.inverse();
        let carry = bodies_overlap(
            [0.0; 3],
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            3.0,
            0.2,
            &[[-1.2, 0.0, 0.0]], // A's last point is (-1.2, 0, 0) -> in B space (-2.7, 0, 0) outside B; in loop 2: (-1.2 + 1.5 = +0.3, 0, 0) INSIDE A!
            0,
            &box_planes,
            0,
            [0.0; 3],
            &mb,
            &pb,
            3.0,
            0.2,
            &[], // B has 0 points -> reuses A's carried `pt = (-1.2, 0, 0)`!
            0,
            &box_planes,
            0,
        );
        assert!(carry.overlap);
        assert!(carry.reset_a_pts_cursor);
        assert!(carry.reset_b_pts_cursor);
    }

    #[test]
    fn body_point_contact_zero_best_pt_and_missing_plane() {
        // Empty planes -> MissingPlaneError
        let err = body_point_contact(
            [0.0; 3],
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            &[],
            0,
            1.0,
            0.1,
        );
        assert_eq!(err, Err(MissingPlaneError));

        // All planes deeper than -r_inner -> best_pt remains [0, 0, 0], idx stays 0
        let pl = [plane_set_with_point([0.0, 0.0, 1.0, -5.0])]; // plane at z = +5, point at z = 0 => d = -5 <= -1.0
        let hit = body_point_contact(
            [2.0, 3.0, 0.0],
            &Mat3x4::IDENTITY,
            &Mat3x4::IDENTITY,
            &pl,
            0,
            1.0,
            0.0,
        )
        .expect("plane 0 exists")
        .expect("inside plane");
        // Rejected from best_pt = [0, 0, 0] onto z = 5 plane => [0, 0, 5]
        approx(hit.point[0], 0.0, 1e-6);
        approx(hit.point[1], 0.0, 1e-6);
        approx(hit.point[2], 5.0, 1e-6);
    }

    #[test]
    fn body_bounce_and_ground_step_and_settle_on_plane() {
        // Approaching contact produces non-zero bounce
        let b = body_bounce(
            &Mat3x4::IDENTITY,
            [1.0, 0.0, -5.0],
            [0.0; 3],
            [100.0, 100.0, 100.0],
            [0.5, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            1000.0,
            0.02,
            [0.0, 0.0, -9.8],
        );
        assert!(b.is_some());

        // Receding contact returns None
        let b_none = body_bounce(
            &Mat3x4::IDENTITY,
            [0.0, 0.0, 5.0],
            [0.0; 3],
            [100.0, 100.0, 100.0],
            [0.5, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            1000.0,
            0.02,
            [0.0, 0.0, -9.8],
        );
        assert!(b_none.is_none());

        // Body_SettleOnPlane flat lift + multi-iteration tilt loop with non-zero cursor
        let pts = [[-1.0, 0.0, -0.5], [1.0, 0.0, -0.5]];
        let view = BodyPointsView {
            mode: 0,
            first_pts: &pts,
            first_cursor: 0,
            active_pts: &[],
            active_flags: &[],
            active_cursor: 0,
        };
        let settled = body_settle_on_plane(
            &Mat3x4::translation(Vec3::new(0.0, 0.0, 0.2)),
            &Mat3x4::IDENTITY,
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            &[],
            0.0,
            view,
        );
        assert!(settled.reset_pts_cursor);
        approx(settled.out_mat.m[11], 0.51, 1e-4);

        let tilted = Mat3x4::rotation_y(0.45);
        let box_planes = [
            plane_set_with_point([0.0, 0.0, -1.0, -0.5]),
            plane_set_with_point([1.0, 0.0, 0.0, -1.0]),
        ];
        let view_cur = BodyPointsView {
            mode: 0,
            first_pts: &pts,
            first_cursor: 1,
            active_pts: &[],
            active_flags: &[],
            active_cursor: 0,
        };
        let settled_tilt = body_settle_on_plane(
            &tilted,
            &tilted.inverse(),
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            &box_planes,
            0.5,
            view_cur,
        );
        assert!(settled_tilt.reset_pts_cursor);
        assert!(settled_tilt.out_mat.m[11] > 0.45);

        // Body_GroundStep: high-speed halve + Projected + Quadratic RootT1/RootT2 with dt clamp
        let gs = body_ground_step(&BodyGroundStepInput {
            dt: 0.05,
            bounce_dt: 0.05,
            k: 0.5,
            vel: [120.0, 0.0, 1.0], // moving up -> Mg_Move, |P| > 100 => high_speed_halve
            accel: [0.0, 0.0, -9.8],
            local_spin: [0.0; 3],
            inertia: [100.0; 3],
            mass: 1000.0,
            gravity: [0.0, 0.0, -9.8],
            mat500: Mat3x4::IDENTITY,
            mat596: Mat3x4::IDENTITY,
            q912_point: [0.0; 3],
            q912_normal: [0.0, 0.0, 1.0],
            points: view,
            point_contacts: &[],
            planes: &[],
        });
        assert_eq!(gs.kind, GroundStepKind::Moved);
        assert!(gs.high_speed_halve);
        assert!(!gs.reset_pts_cursor);

        // Projected branch: body penetrating q912 plane (hh < 0) moving into normal
        let low_plane = [plane_set_with_point([0.0, 0.0, -1.0, -1.0])]; // foot at (0, 0, -1)
        let gs_proj = body_ground_step(&BodyGroundStepInput {
            dt: 0.05,
            bounce_dt: 0.05,
            k: 0.5,
            vel: [2.0, 0.0, -3.0],
            accel: [0.0, 0.0, -9.8],
            local_spin: [0.0; 3],
            inertia: [100.0; 3],
            mass: 1000.0,
            gravity: [0.0, 0.0, -9.8],
            mat500: Mat3x4::IDENTITY,
            mat596: Mat3x4::IDENTITY,
            q912_point: [0.0, 0.0, 0.5],
            q912_normal: [0.0, 0.0, 1.0],
            points: BodyPointsView {
                mode: 0,
                first_pts: &[[0.0, 0.0, 0.0]],
                first_cursor: 0,
                active_pts: &[],
                active_flags: &[],
                active_cursor: 0,
            },
            point_contacts: &[BodyPointContactInfo {
                point: [0.0, 0.0, 0.5],
                normal: [0.0, 0.0, 1.0],
                has_obj: false,
            }],
            planes: &low_plane,
        });
        assert_eq!(gs_proj.kind, GroundStepKind::Projected);
        approx(gs_proj.vel[0], 2.0, 1e-5);
        approx(gs_proj.vel[2], 0.0, 1e-5);

        // Quadratic root branch (hh > 0, bounce fails because point is >0.3 above ground)
        let gs_quad = body_ground_step(&BodyGroundStepInput {
            dt: 0.05,
            bounce_dt: 0.05,
            k: 0.5,
            vel: [0.0, 0.0, -2.0],
            accel: [0.0, 0.0, -9.8],
            local_spin: [0.0; 3],
            inertia: [100.0; 3],
            mass: 1000.0,
            gravity: [0.0, 0.0, -9.8],
            mat500: Mat3x4::translation(Vec3::new(0.0, 0.0, 2.0)),
            mat596: Mat3x4::translation(Vec3::new(0.0, 0.0, -2.0)),
            q912_point: [0.0, 0.0, 0.0],
            q912_normal: [0.0, 0.0, 1.0],
            points: BodyPointsView {
                mode: 0,
                first_pts: &[[0.0, 0.0, -1.0]],
                first_cursor: 0,
                active_pts: &[],
                active_flags: &[],
                active_cursor: 0,
            },
            point_contacts: &[BodyPointContactInfo {
                point: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                has_obj: false,
            }],
            planes: &low_plane,
        });
        assert_eq!(gs_quad.kind, GroundStepKind::Moved);
        assert_ne!(gs_quad.check_tag, GroundStepCheckTag::None);

        // Steep wheel reset lift (kind == 3, |nz| <= 0.8) & mode-2 onto-plane lift
        let steep = body_reset_points_lift(
            3,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.8, 0.0, 0.6], // |nz| = 0.6 <= 0.8
            0.0,
            1.0,
            0.0,
        );
        assert!(steep.updated);
        assert!(steep.lifted_pos[0] > 1.0);
        let onto_m2 = body_onto_plane_pose(
            &Mat3x4::IDENTITY,
            2, // state_3568 == 2 with m[8] = 1.0 > 0.7 lifts q by +0.4 along normal
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            true,
        );
        approx(onto_m2.lifted_pt[2], 0.4, 1e-6);
    }

    #[test]
    fn body_update_lying_nearest_contact_and_body_settle() {
        assert_eq!(
            body_update_lying(0, 0, 5, [0.0; 3], &Mat3x4::IDENTITY),
            Err(InvalidLyingModeError)
        );
        let ly =
            body_update_lying(1, 0, 0, [1.0, 2.0, 0.0], &Mat3x4::IDENTITY).expect("valid state");
        assert_eq!(ly.pending_mode, 3);
        assert_eq!(ly.check, LyingCheckKind::ContactModeZero);

        // Nearest contact empty guard + reverse-order mean
        assert!(body_nearest_contact_select(&[], 1.0, 0, &[], true, false, false).is_none());
        let samples = [
            ContactSample {
                point: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                share: 0.5,
                depth: 0.1,
                flag: 1,
                point_idx: 0,
            },
            ContactSample {
                point: [2.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                share: 0.2,
                depth: 0.2,
                flag: -1,
                point_idx: 1,
            },
        ];
        let nc = body_nearest_contact_select(&samples, 1.0, 0, &[0, 3], true, false, true)
            .expect("non-empty");
        assert_eq!(nc.best_idx, 1);
        approx(nc.new_scale, 0.2, 1e-6);
        assert_eq!(nc.flags, 0x0400_0000 | 0x0200_0000 | 0x0800_0000 | 3 | 4);

        // MovingBody_Settle: 3 nearby ground contacts trigger velocity decay
        let pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let cqs = [
            BodyPointContactInfo {
                point: [0.0, 0.0, -0.01],
                normal: [0.0, 0.0, 1.0],
                has_obj: false,
            },
            BodyPointContactInfo {
                point: [1.0, 0.0, -0.01],
                normal: [0.0, 0.0, 1.0],
                has_obj: false,
            },
            BodyPointContactInfo {
                point: [0.0, 1.0, -0.01],
                normal: [0.0, 0.0, 1.0],
                has_obj: false,
            },
        ];
        let settle = moving_body_settle(&MovingBodySettleInput {
            vel: [0.5, 0.0, 0.0],
            spin: [0.0; 3],
            ground: 0,
            flags1196: 8,
            move_mode: 3,
            size_f400: 2.0,
            frame_dt: 0.05,
            mat500: Mat3x4::IDENTITY,
            rest_pos: [0.0; 3],
            q912_normal: [0.0, 0.0, 1.0],
            q912_has_obj: false,
            up_axis: [0.0, 0.0, 1.0],
            planes: &[],
            points: BodyPointsView {
                mode: 0,
                first_pts: &pts,
                first_cursor: 0,
                active_pts: &[],
                active_flags: &[],
                active_cursor: 0,
            },
            point_contacts: &cqs,
        });
        assert_eq!(settle.branch, BodySettleBranch::NormalStep);
        assert!(settle.damp_vel);
        assert!(settle.damped_vel[0] < 0.5);
        assert!(settle.reset_pts_cursor);

        // Regression test (review #1): RestPose RayCast uses post-vcall-35 rest_pos (mat548),
        // not stale mat500, and applies SceneObj_SetPosition's z < -2000 -> -1000 clamp.
        let rest_planes = [plane_set_with_point([0.0, 0.0, -1.0, -2.0])]; // r = 2.0
        let settle_ray = moving_body_settle(&MovingBodySettleInput {
            vel: [0.0; 3],
            spin: [0.0; 3],
            ground: 1,
            flags1196: 8 | 2,
            move_mode: 3,
            size_f400: 2.0,
            frame_dt: 0.05,
            mat500: Mat3x4::translation(Vec3::new(99.0, 99.0, 99.0)),
            rest_pos: [10.0, 20.0, 5.0],
            q912_normal: [0.0, 0.0, 1.0],
            q912_has_obj: true, // forces RayCast branch even on flat normal
            up_axis: [0.0, 0.0, 1.0],
            planes: &rest_planes,
            points: BodyPointsView {
                mode: 0,
                first_pts: &[],
                first_cursor: 0,
                active_pts: &[],
                active_flags: &[],
                active_cursor: 0,
            },
            point_contacts: &[],
        });
        assert_eq!(settle_ray.branch, BodySettleBranch::RestPose);
        assert_eq!(settle_ray.rest_probe, BodyRestProbeKind::RayCast);
        approx(settle_ray.ray_from[0], 10.0, 1e-6);
        approx(settle_ray.ray_from[1], 20.0, 1e-6);
        approx(settle_ray.ray_from[2], 9.0, 1e-6); // 5.0 + 2*2.0
        approx(settle_ray.ray_to[2], 3.0, 1e-6); // 9.0 - 3*2.0

        // UprightProbe branch (move_mode == 2, !(flags & 0x100), ground != 0)
        let settle_up = moving_body_settle(&MovingBodySettleInput {
            vel: [0.0; 3],
            spin: [0.0; 3],
            ground: 1,
            flags1196: 8,
            move_mode: 2,
            size_f400: 2.0,
            frame_dt: 0.05,
            mat500: Mat3x4::rotation_x(0.5),
            rest_pos: [0.0; 3],
            q912_normal: [0.0, 0.0, 1.0],
            q912_has_obj: false,
            up_axis: [0.0, 0.0, 1.0],
            planes: &[],
            points: BodyPointsView {
                mode: 0,
                first_pts: &[],
                first_cursor: 0,
                active_pts: &[],
                active_flags: &[],
                active_cursor: 0,
            },
            point_contacts: &[],
        });
        assert_eq!(settle_up.branch, BodySettleBranch::UprightProbe);
        approx(settle_up.upright_mat.m[8], 1.0, 1e-5);
    }
}
