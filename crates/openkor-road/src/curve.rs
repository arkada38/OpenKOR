//! Road curves, polyline geometric queries, and `bounded_step` matching
//! `src/script/runtime.cpp` and.

use openkor_math::{DVec3, safe_sqrt};

use crate::poly::{Poly, VecPoly};
use crate::{ge_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered};

/// Exact retail double constant `k_dbl_64b5a0` (`0.01`, used to sample 100 points along curves).
pub const CURVE_SAMPLE_STEP: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);

#[inline]
fn lerp_dvec3(a: DVec3, b: DVec3, t: f64) -> DVec3 {
    let d = DVec3::new(b.x - a.x, b.y - a.y, b.z - a.z);
    let e = DVec3::new(d.x * t, d.y * t, d.z * t);
    DVec3::new(a.x + e.x, a.y + e.y, a.z + e.z)
}

#[inline]
fn len2_yzx(v: DVec3) -> f64 {
    (v.y * v.y + v.z * v.z) + v.x * v.x
}

#[inline]
fn seg_len(pts: &[DVec3], i: usize) -> f64 {
    let a = pts[i];
    let b = pts[i + 1];
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let dz = b.z - a.z;
    safe_sqrt((dy * dy + dz * dz) + dx * dx)
}

/// Polynomial road curve with cached derivative, arc-length approximation, and
/// bounding sphere (`ScriptRoadCurve`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoadCurve {
    /// Position polynomial `p(t)` over `t in [0, 1]`.
    pub vpoly: VecPoly,
    /// Bounding sphere center computed from 100 samples.
    pub center: DVec3,
    /// Bounding sphere radius computed from 100 samples.
    pub radius: f64,
    /// First derivative `p'(t)`.
    pub deriv: VecPoly,
    /// Squared speed `|p'(t)|^2`.
    pub deriv_sq: Poly,
    /// Integrated degree-8 Chebyshev fit of `|p'(t)|` over `[0, 1]`.
    pub arc_len: Poly,
}

impl Default for RoadCurve {
    fn default() -> Self {
        Self {
            vpoly: VecPoly::new(),
            center: DVec3::ZERO,
            radius: 0.0,
            deriv: VecPoly::new(),
            deriv_sq: Poly::new(),
            arc_len: Poly::new(),
        }
    }
}

impl RoadCurve {
    /// Builds a [`RoadCurve`] from a vector polynomial (`Curve_Construct`).
    #[must_use]
    pub fn construct(vpoly: VecPoly) -> Self {
        let deriv = vpoly.derivative();
        let deriv_sq = vpoly.squared_derivative();
        let fit = Poly::chebyshev_fit(0.0, 1.0, 8, &deriv_sq);
        let arc_len = fit.integral();

        let mut samples = [DVec3::ZERO; 100];
        for (i, slot) in samples.iter_mut().enumerate() {
            let t = (i as f64) * CURVE_SAMPLE_STEP;
            *slot = vpoly.eval(t);
        }
        let (center, radius) = points_bounding_sphere(&samples);

        Self {
            vpoly,
            center,
            radius,
            deriv,
            deriv_sq,
            arc_len,
        }
    }

    /// Reverses the curve by composing `vpoly` with `1 - t` and rebuilding (`Curve_Reverse`).
    pub fn reverse(&mut self) {
        let rev_param = VecPoly::line(DVec3::new(-1.0, -1.0, -1.0), DVec3::new(1.0, 1.0, 1.0));
        let composed = self.vpoly.evaluate(&rev_param);
        *self = Self::construct(composed);
    }

    /// Signed arc length from parameter `x` to `y` (`Poly1392_Diff`).
    #[must_use]
    pub fn arc_diff(&self, x: f64, y: f64) -> f64 {
        self.arc_len.eval(y) - self.arc_len.eval(x)
    }

    /// Unsigned arc length between `x` and `y` (`Poly1392_AbsDiff`).
    #[must_use]
    pub fn arc_abs_diff(&self, x: f64, y: f64) -> f64 {
        self.arc_diff(x, y).abs()
    }

    /// Total curve arc length over `[0, 1]` (`Poly1392_AbsDiff01`).
    #[must_use]
    pub fn arc_abs_diff_01(&self) -> f64 {
        self.arc_abs_diff(0.0, 1.0)
    }

    /// Advances parameter `*t` along the curve by signed distance `*d`, refining
    /// step `*x` via 6 secant iterations (`Curve_Advance`, matching `runtime.cpp` original).
    ///
    /// Returns `true` when the end of `[0, 1]` was reached with remaining distance in `*d`.
    pub fn advance(&self, t: &mut f64, d: &mut f64, x: &mut f64) -> bool {
        let t0 = *t;
        if *d > 0.0 {
            let v = self.arc_diff(t0, 1.0);
            if le_or_unordered(v, *d) {
                *t = 1.0;
                *d -= v;
                if *d < 0.0 {
                    *d = 0.0;
                }
                return true;
            }
        } else if *d < 0.0 {
            let v = self.arc_diff(t0, 0.0);
            if ge_or_unordered(v, *d) {
                *t = 0.0;
                *d -= v;
                if gt_or_unordered(*d, 0.0) {
                    *d = 0.0;
                }
                return true;
            }
        }
        for _ in 0..6 {
            *x = *d / self.arc_diff(t0, t0 + *x) * *x;
        }
        let nt = *x + t0;
        *t = if gt_or_unordered(nt, 1.0) {
            1.0
        } else if nt < 0.0 {
            0.0
        } else {
            nt
        };
        *d = 0.0;
        false
    }

    /// Finds the nearest point on `[lo, hi]` (swapped when `lo > hi`) if closer
    /// than `*best` (`Curve_NearestTo` / `Polyline_Near`).
    pub fn nearest_to(
        &self,
        p: DVec3,
        best: &mut f64,
        at: &mut f64,
        mut lo: f64,
        mut hi: f64,
    ) -> bool {
        let dx = self.center.x - p.x;
        let dy = self.center.y - p.y;
        let dz = self.center.z - p.z;
        let dist = safe_sqrt((dy * dy + dz * dz) + dx * dx);
        if dist > self.radius + *best {
            return false;
        }
        if lo > hi {
            core::mem::swap(&mut lo, &mut hi);
        }
        let sq = Poly::distance_sq(&self.vpoly, p);
        sq.find_min(best, at, lo, hi, 3)
    }
}

/// Computes the bounding sphere `(center, radius)` of `pts` (`Points_BoundingSphere`,
/// ), replicating retail `DBox` asymmetric NaN semantics.
#[must_use]
pub fn points_bounding_sphere(pts: &[DVec3]) -> (DVec3, f64) {
    if pts.is_empty() {
        return (DVec3::ZERO, 0.0);
    }
    if pts.len() == 1 {
        return (pts[0], 0.0);
    }

    let a = pts[0];
    let b = pts[1];
    let mut min = a;
    let mut max = b;
    if lt_or_unordered(b.x, a.x) {
        min.x = b.x;
        max.x = a.x;
    }
    if lt_or_unordered(b.y, a.y) {
        min.y = b.y;
        max.y = a.y;
    }
    if lt_or_unordered(b.z, a.z) {
        min.z = b.z;
        max.z = a.z;
    }

    for &p in &pts[2..] {
        if lt_or_unordered(p.x, min.x) {
            min.x = p.x;
        }
        if lt_or_unordered(p.y, min.y) {
            min.y = p.y;
        }
        if lt_or_unordered(p.z, min.z) {
            min.z = p.z;
        }
        if p.x > max.x {
            max.x = p.x;
        }
        if p.y > max.y {
            max.y = p.y;
        }
        if p.z > max.z {
            max.z = p.z;
        }
    }

    let center = DVec3::new(
        (max.x + min.x) * 0.5,
        (max.y + min.y) * 0.5,
        (max.z + min.z) * 0.5,
    );
    let mut radius = 0.0;
    for &p in pts {
        let dx = center.x - p.x;
        let dy = center.y - p.y;
        let dz = center.z - p.z;
        let d = safe_sqrt(dx * dx + dy * dy + dz * dz);
        if radius < d {
            radius = d;
        }
    }
    (center, radius)
}

/// Reverses polyline vertices in place (`Points_Reverse`).
pub fn points_reverse(pts: &mut [DVec3]) {
    pts.reverse();
}

/// Total Euclidean length of polyline `pts` (`Points_Length`).
#[must_use]
pub fn points_length(pts: &[DVec3]) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let mut len = 0.0;
    for i in 0..(pts.len() - 1) {
        len += seg_len(pts, i);
    }
    len
}

/// Distance along polyline `pts` from `(i1, t1)` to `(i2, t2)` (`Points_Distance`,
/// ). Preserves retail non-swapping behavior when `i1 > i2`.
#[must_use]
pub fn points_distance(pts: &[DVec3], mut t1: f64, mut i1: i32, mut t2: f64, mut i2: i32) -> f64 {
    let n = i32::try_from(pts.len()).unwrap_or(i32::MAX);
    if n < 2 {
        return 0.0;
    }
    if i1 == n - 1 {
        t1 += 1.0;
        i1 -= 1;
    }
    if i2 == n - 1 {
        t2 += 1.0;
        i2 -= 1;
    }
    if i1 < 0 || i2 < 0 || i1 >= n - 1 || i2 >= n - 1 {
        return 0.0;
    }
    if i1 == i2 {
        return seg_len(pts, i1 as usize) * (t2 - t1);
    }
    let mut len = seg_len(pts, i1 as usize) * (1.0 - t1);
    for j in (i1 + 1)..i2 {
        len += seg_len(pts, j as usize);
    }
    len + seg_len(pts, i2 as usize) * t2
}

/// Steps segment index `*idx` forward (`t > 0.0`) or backward (`!(t > 0.0)`) along
/// a polyline of `pts_len` vertices (`Path_StepIndex`).
///
/// Returns `true` when the index cannot step further.
pub fn path_step_index(pts_len: usize, f: &mut f64, t: f64, idx: &mut u32) -> bool {
    if t > 0.0 {
        if pts_len < 2 {
            return true;
        }
        let i = *idx as usize;
        if i >= pts_len - 1 {
            return true;
        }
        if i >= pts_len - 2 {
            if f.to_bits() == 0x3ff0_0000_0000_0000 {
                return true;
            }
            *f = 1.0;
            return false;
        }
        *idx += 1;
    } else {
        if (*idx as i32) <= 0 {
            return true;
        }
        *idx -= 1;
    }
    *f = 0.0;
    false
}

/// Bounding-sphere early rejection shared by [`road_nearest_on`] and the FFI bridge
/// (matches `!(radius + *best >= sqrt((cy*cy + cz*cz) + cx*cx))` in).
#[must_use]
#[inline]
pub fn road_nearest_sphere_culled(center: DVec3, radius: f64, p: DVec3, best: f64) -> bool {
    let c = DVec3::new(center.x - p.x, center.y - p.y, center.z - p.z);
    lt_or_unordered(
        radius + best,
        safe_sqrt((c.y * c.y + c.z * c.z) + c.x * c.x),
    )
}

/// Finds the closest point on polyline stretch `(i0, t0)..(i1, t1)` to `p` closer
/// than `*best` (squared distance) (`Road_NearestOn`).
///
/// Preserves the retail contract that `t_out` and `idx_out` are in-out parameters
/// and the post-loop `idx == i0` / `idx == i1` rescale executes unconditionally
/// whenever the bounding-sphere check passes (even when `found == false`).
#[allow(clippy::too_many_arguments)]
pub fn road_nearest_on(
    center: DVec3,
    radius: f64,
    pts: &[DVec3],
    p: DVec3,
    best: &mut f64,
    t_out: &mut f64,
    idx_out: &mut i32,
    mut t0: f64,
    mut i0: i32,
    mut t1: f64,
    mut i1: i32,
) -> bool {
    if road_nearest_sphere_culled(center, radius, p, *best) {
        return false;
    }
    if i1 < i0 || (i1 == i0 && t1 < t0) {
        core::mem::swap(&mut t0, &mut t1);
        core::mem::swap(&mut i0, &mut i1);
    }
    if pts.len() < 2 || i0 < 0 || (i1 as usize) + 1 >= pts.len() {
        return false;
    }

    let start = lerp_dvec3(pts[i0 as usize], pts[i0 as usize + 1], t0);
    let mut v = DVec3::new(p.x - start.x, p.y - start.y, p.z - start.z);
    let mut a = len2_yzx(v);
    let mut found = false;

    for k in i0..=i1 {
        let ku = k as usize;
        let next = if k != i1 {
            pts[ku + 1]
        } else {
            lerp_dvec3(pts[i1 as usize], pts[i1 as usize + 1], t1)
        };
        let w = DVec3::new(p.x - next.x, p.y - next.y, p.z - next.z);
        let b = (w.x * w.x + w.y * w.y) + w.z * w.z;
        let cur = if k == i0 {
            lerp_dvec3(pts[i0 as usize], pts[i0 as usize + 1], t0)
        } else {
            pts[ku]
        };
        let seg = DVec3::new(next.x - cur.x, next.y - cur.y, next.z - cur.z);
        let l2 = len2_yzx(seg);
        if le_or_unordered(l2 + a, b) {
            if *best > a {
                *best = a;
                *idx_out = k;
                found = true;
                *t_out = 0.0;
            }
        } else if le_or_unordered(l2 + b, a) {
            if *best > b {
                found = true;
                *best = b;
                *idx_out = k;
                *t_out = 1.0;
            }
        } else {
            let dot = (seg.z * v.z + seg.y * v.y) + seg.x * v.x;
            let q = dot * dot / l2;
            let d2 = a - q;
            if d2 < *best {
                *best = d2;
                *idx_out = k;
                found = true;
                *t_out = safe_sqrt(q / l2);
            }
        }
        v = w;
        a = b;
    }

    // Retail rescales `*t_out` based on `*idx_out` even when `found == false`.
    let idx = *idx_out;
    if idx == i0 {
        if idx == i1 {
            *t_out = (t1 - t0) * *t_out + t0;
        } else {
            *t_out = (1.0 - t0) * *t_out + t0;
        }
        return found;
    }
    if idx == i1 {
        *t_out *= t1;
    }
    found
}

/// Steps `*v` by `d`, clamping at `1.0` going up and `0.0` going down (`Bounded_Step`,
/// ).
///
/// Returns `true` when `*v` was already at (or past) that boundary.
pub fn bounded_step(v: &mut f64, d: f64) -> bool {
    if d > 0.0 {
        if *v >= 1.0 {
            return true;
        }
        let r = d + *v;
        *v = r;
        if lt_or_unordered(r, 1.0) {
            return false;
        }
        *v = 1.0;
        return false;
    }
    if le_or_unordered(*v, 0.0) {
        return true;
    }
    let r = d + *v;
    *v = r;
    if r > 0.0 {
        return false;
    }
    *v = 0.0;
    false
}

/// Evaluates the point at `t` along polyline segment `idx` using retail `a * (1 - t) + b * t`
/// (`Path_Lerp_Impl` / `Pl_At`).
///
/// Returns [`DVec3::ZERO`] when `pts.len() < 2` or `idx` is out of bounds.
#[must_use]
#[inline]
pub fn polyline_lerp(pts: &[DVec3], t: f64, idx: i32) -> DVec3 {
    if pts.len() < 2 || idx < 0 {
        return DVec3::ZERO;
    }
    let i = idx as usize;
    if i + 1 >= pts.len() {
        return DVec3::ZERO;
    }
    let a = pts[i];
    let b = pts[i + 1];
    let n = DVec3::new(b.x * t, b.y * t, b.z * t);
    let u = 1.0 - t;
    let c = DVec3::new(a.x * u, a.y * u, a.z * u);
    DVec3::new(c.x + n.x, c.y + n.y, c.z + n.z)
}

/// Evaluates the segment direction `pts[idx + 1] - pts[idx]` (`Path_Segment_Impl`,
/// ).
///
/// Returns [`DVec3::ZERO`] when `pts.len() < 2` or `idx` is out of bounds.
#[must_use]
#[inline]
pub fn polyline_segment(pts: &[DVec3], idx: i32) -> DVec3 {
    if pts.len() < 2 || idx < 0 {
        return DVec3::ZERO;
    }
    let i = idx as usize;
    if i + 1 >= pts.len() {
        return DVec3::ZERO;
    }
    let a = pts[i];
    let b = pts[i + 1];
    DVec3::new(b.x - a.x, b.y - a.y, b.z - a.z)
}

/// Finds the closest point on a whole polyline to `p` closer than `*best` (squared distance)
/// (`Polyline_Nearest`).
pub fn polyline_nearest(
    center: DVec3,
    radius: f64,
    pts: &[DVec3],
    p: DVec3,
    best: &mut f64,
    t_out: &mut f64,
    idx_out: &mut i32,
) -> bool {
    if road_nearest_sphere_culled(center, radius, p, *best) || pts.len() < 2 {
        return false;
    }
    let mut v = DVec3::new(p.x - pts[0].x, p.y - pts[0].y, p.z - pts[0].z);
    let mut a = len2_yzx(v);
    let mut found = false;

    for i in 0..(pts.len() - 1) {
        let r = pts[i];
        let q = pts[i + 1];
        let w = DVec3::new(p.x - q.x, p.y - q.y, p.z - q.z);
        let b = len2_yzx(w);
        let d = DVec3::new(q.x - r.x, q.y - r.y, q.z - r.z);
        let l2 = len2_yzx(d);

        if !lt_or_unordered(b, l2 + a) {
            if *best > a {
                *best = a;
                *idx_out = i as i32;
                found = true;
                *t_out = 0.0;
            }
        } else if le_or_unordered(l2 + b, a) {
            if lt_or_unordered(b, *best) {
                found = true;
                *best = b;
                *idx_out = i as i32;
                *t_out = 1.0;
            }
        } else {
            let dot = (d.z * v.z + d.y * v.y) + d.x * v.x;
            let sq = dot * dot / l2;
            let d2 = a - sq;
            if lt_or_unordered(d2, *best) {
                *best = d2;
                found = true;
                *idx_out = i as i32;
                *t_out = safe_sqrt(sq / l2);
            }
        }
        v = w;
        a = b;
    }
    found
}

/// Advances parameter `*t` and segment index `*idx` along polyline `pts` by signed distance `*dist`
/// (`Polyline_Advance`, matching `ai_world.cpp` `NaN` bail).
///
/// Returns `true` when the end of the polyline was reached (or `dist == 0.0` / `NaN` / OOB),
/// leaving any unconsumed distance in `*dist`; returns `false` when `*dist` was fully consumed.
pub fn polyline_advance(pts: &[DVec3], t: &mut f64, dist: &mut f64, idx: &mut i32) -> bool {
    let n = pts.len();
    if n < 2 {
        return true;
    }
    if *dist > 0.0 {
        while *idx >= 0 && (*idx as usize) < n - 1 {
            let i = *idx as usize;
            let cur = polyline_lerp(pts, *t, *idx);
            let a = pts[i + 1];
            let dx = a.x - cur.x;
            let dy = a.y - cur.y;
            let dz = a.z - cur.z;
            let len = safe_sqrt((dy * dy + dz * dz) + dx * dx);
            if !lt_or_unordered(len, *dist) {
                let b = pts[i];
                let sx = a.x - b.x;
                let sy = a.y - b.y;
                let sz = a.z - b.z;
                *t += *dist / safe_sqrt((sy * sy + sz * sz) + sx * sx);
                *dist = 0.0;
                if *t > 1.0 {
                    *t = 1.0;
                }
                return false;
            }
            *dist -= len;
            if i >= n - 2 {
                *t = 1.0;
                return true;
            }
            *idx += 1;
            *t = 0.0;
        }
        return true;
    }
    if ge_or_unordered(*dist, 0.0) {
        return true;
    }
    if *idx < 0 || (*idx as usize) + 1 >= n {
        return true;
    }
    while *idx >= 0 {
        let i = *idx as usize;
        let cur = polyline_lerp(pts, *t, *idx);
        let b = pts[i];
        let dx = b.x - cur.x;
        let dy = b.y - cur.y;
        let dz = b.z - cur.z;
        let len = safe_sqrt((dx * dx + dy * dy) + dz * dz);
        if !lt_or_unordered(len, -*dist) {
            let a = pts[i + 1];
            let sx = a.x - b.x;
            let sy = a.y - b.y;
            let sz = a.z - b.z;
            *t += *dist / safe_sqrt((sx * sx + sy * sy) + sz * sz);
            *dist = 0.0;
            if lt_or_unordered(*t, 0.0) {
                *t = 0.0;
            }
            return false;
        }
        *dist += len;
        if *idx == 0 {
            *t = 0.0;
            return true;
        }
        *idx -= 1;
        *t = 1.0;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::{bline_from_points, spline_pieces};

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn road_curve_construct_reverse_advance_and_nearest() {
        // Straight line from (0,0,0) to (10,0,0): exact arc length 10.
        let vp = VecPoly::line(DVec3::new(10.0, 0.0, 0.0), DVec3::ZERO);
        let mut c = RoadCurve::construct(vp);
        assert!(approx(c.arc_abs_diff_01(), 10.0, 1e-10));
        assert!(approx(c.center.x, 4.95, 1e-12)); // 99 * 0.01 * 10 / 2
        assert!(approx(c.radius, 4.95, 1e-12));

        // Advance forward by 4.0 from t=0.2 -> t=0.6, d=0.0.
        let mut t = 0.2;
        let mut d = 4.0;
        let mut x = 0.1;
        assert!(!c.advance(&mut t, &mut d, &mut x));
        assert!(approx(t, 0.6, 1e-10));
        assert_eq!(d, 0.0);

        // Advance past end: t=0.6, d=10.0 -> t=1.0, d=6.0, returns true.
        let mut d2 = 10.0;
        let mut x2 = 0.1;
        assert!(c.advance(&mut t, &mut d2, &mut x2));
        assert_eq!(t, 1.0);
        assert!(approx(d2, 6.0, 1e-10));

        // Advance backward past start: t=0.3, d=-5.0 -> t=0.0, d=-2.0, returns true.
        t = 0.3;
        let mut d3 = -5.0;
        let mut x3 = -0.1;
        assert!(c.advance(&mut t, &mut d3, &mut x3));
        assert_eq!(t, 0.0);
        assert!(approx(d3, -2.0, 1e-10));

        // Nearest point to (3, 4, 0) is t=0.3 with squared distance 16.0.
        let mut best = 100.0;
        let mut at = -1.0;
        assert!(c.nearest_to(DVec3::new(3.0, 4.0, 0.0), &mut best, &mut at, 1.0, 0.0));
        assert!(approx(best, 16.0, 1e-10));
        assert!(approx(at, 0.3, 1e-10));

        // Out-of-sphere rejection.
        let mut tight = 1.0;
        let mut at2 = 0.5;
        assert!(!c.nearest_to(DVec3::new(100.0, 0.0, 0.0), &mut tight, &mut at2, 0.0, 1.0));
        assert_eq!((tight, at2), (1.0, 0.5));

        // Reverse curve: p(0) becomes (10,0,0) and p(1) becomes (0,0,0).
        c.reverse();
        assert!(approx(c.vpoly.eval(0.0).x, 10.0, 1e-12));
        assert!(approx(c.vpoly.eval(1.0).x, 0.0, 1e-12));
        assert!(approx(c.arc_abs_diff_01(), 10.0, 1e-10));
    }

    #[test]
    fn cubic_bline_curve_arc_length_and_reverse() {
        let bl = bline_from_points([
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(10.0, 10.0, 0.0),
            DVec3::new(20.0, 10.0, 0.0),
            DVec3::new(30.0, 0.0, 0.0),
        ]);
        let piece = spline_pieces(&bl.knots, &bl.points, bl.degree)[0];
        let mut curve = RoadCurve::construct(piece);
        let len_fwd = curve.arc_abs_diff_01();
        assert!(len_fwd > 30.0 && len_fwd < 40.0);
        curve.reverse();
        assert!(approx(curve.arc_abs_diff_01(), len_fwd, 1e-9));
    }

    #[test]
    fn polyline_helpers_and_edge_cases() {
        assert_eq!(points_bounding_sphere(&[]), (DVec3::ZERO, 0.0));
        assert_eq!(
            points_bounding_sphere(&[DVec3::new(1.0, 2.0, 3.0)]),
            (DVec3::new(1.0, 2.0, 3.0), 0.0)
        );
        assert_eq!(points_length(&[]), 0.0);
        assert_eq!(points_length(&[DVec3::ZERO]), 0.0);
        assert_eq!(points_distance(&[DVec3::ZERO], 0.0, 0, 1.0, 0), 0.0);

        let mut pts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(3.0, 4.0, 0.0),
            DVec3::new(3.0, 4.0, 12.0),
        ];
        assert!(approx(points_length(&pts), 17.0, 1e-12));
        assert!(approx(points_distance(&pts, 0.5, 0, 0.25, 1), 5.5, 1e-12));
        // Index at last point shifts to previous segment + 1.0.
        assert!(approx(points_distance(&pts, 0.0, 0, 0.0, 2), 17.0, 1e-12));
        // Non-swapping retail behavior when i1 > i2: seg[1]*(1-0.5) + seg[0]*0.25 = 6 + 1.25 = 7.25.
        assert!(approx(points_distance(&pts, 0.5, 1, 0.25, 0), 7.25, 1e-12));

        // Out-of-range i32::MAX must return 0.0 without debug integer overflow.
        assert_eq!(points_distance(&pts, 0.0, i32::MAX, 0.0, 0), 0.0);
        assert_eq!(points_distance(&pts, 0.0, 0, 0.0, i32::MAX), 0.0);

        points_reverse(&mut pts);
        assert_eq!(pts[0], DVec3::new(3.0, 4.0, 12.0));
        assert_eq!(pts[2], DVec3::ZERO);

        // path_step_index
        let mut f = 0.5;
        let mut idx = 0u32;
        assert!(path_step_index(1, &mut f, 1.0, &mut idx));
        assert!(!path_step_index(3, &mut f, 1.0, &mut idx));
        assert_eq!((idx, f), (1, 0.0));
        assert!(!path_step_index(3, &mut f, 1.0, &mut idx));
        assert_eq!((idx, f), (1, 1.0));
        assert!(path_step_index(3, &mut f, 1.0, &mut idx));
        assert!(!path_step_index(3, &mut f, -1.0, &mut idx));
        assert_eq!((idx, f), (0, 0.0));
        assert!(path_step_index(3, &mut f, -1.0, &mut idx));
        #[cfg(target_pointer_width = "64")]
        {
            let mut f_big = 0.5;
            let mut idx_big = 0u32;
            assert!(!path_step_index(
                1usize << 32,
                &mut f_big,
                1.0,
                &mut idx_big
            ));
            assert_eq!((idx_big, f_big), (1, 0.0));
        }
    }

    #[test]
    fn road_nearest_on_and_unconditional_rescale_when_not_found() {
        let pts = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(20.0, 0.0, 0.0),
        ];
        let (center, radius) = points_bounding_sphere(&pts);

        // Interior hit on sub-span [0.2, 0.8] of segment 0.
        let mut best = 100.0;
        let mut t_out = 0.0;
        let mut idx_out = -1;
        assert!(road_nearest_on(
            center,
            radius,
            &pts,
            DVec3::new(5.0, 3.0, 0.0),
            &mut best,
            &mut t_out,
            &mut idx_out,
            0.2,
            0,
            0.8,
            0
        ));
        assert!(approx(best, 9.0, 1e-12));
        assert_eq!(idx_out, 0);
        assert!(approx(t_out, 0.5, 1e-12));

        // Retail contract: when sphere check passes (`radius + best >= dist`) but no
        // closer point is found, `*t_out` MUST still be rescaled if `*idx_out == i0` or `i1`.
        // Use non-fixed-point `0.25` on `[0.2, 0.8]` -> `(0.8 - 0.2) * 0.25 + 0.2 = 0.35`.
        let mut best_miss = 2.0; // closer than actual d^2 = 9.0, yet radius(10)+2 = 12 >= dist(sqrt(25+9)~5.83)
        let mut t_miss = 0.25;
        let mut idx_miss = 0;
        assert!(!road_nearest_on(
            center,
            radius,
            &pts,
            DVec3::new(5.0, 3.0, 0.0),
            &mut best_miss,
            &mut t_miss,
            &mut idx_miss,
            0.2,
            0,
            0.8,
            0
        ));
        assert!(approx(t_miss, 0.35, 1e-12));

        let mut t_miss2 = 0.5;
        let mut idx_miss2 = 0;
        assert!(!road_nearest_on(
            center,
            radius,
            &pts,
            DVec3::new(5.0, 3.0, 0.0),
            &mut best_miss,
            &mut t_miss2,
            &mut idx_miss2,
            0.25,
            0,
            0.75,
            1
        ));
        assert!(approx(t_miss2, 0.625, 1e-12)); // (1.0 - 0.25) * 0.5 + 0.25 = 0.625

        // NaN best fails `!(radius + best >= dist)` and returns false without mutating t_out.
        let mut best_nan = f64::NAN;
        let mut t_nan = 0.5;
        let mut idx_nan = 0;
        assert!(!road_nearest_on(
            center,
            radius,
            &pts,
            DVec3::new(5.0, 3.0, 0.0),
            &mut best_nan,
            &mut t_nan,
            &mut idx_nan,
            0.2,
            0,
            0.8,
            0
        ));
        assert_eq!(t_nan, 0.5);
    }

    #[test]
    fn bounded_step_normal_and_four_nan_cases() {
        let mut v = 0.5;
        assert!(!bounded_step(&mut v, 0.3));
        assert!(approx(v, 0.8, 1e-12));
        assert!(!bounded_step(&mut v, 0.5));
        assert_eq!(v, 1.0);
        assert!(bounded_step(&mut v, 0.1));
        assert_eq!(v, 1.0);
        assert!(!bounded_step(&mut v, -1.5));
        assert_eq!(v, 0.0);
        assert!(bounded_step(&mut v, -0.1));

        // 4-case NaN semantics matching:
        let mut v_nan = f64::NAN;
        assert!(!bounded_step(&mut v_nan, 0.5));
        assert!(v_nan.is_nan());

        let mut v_pos = 0.5;
        assert!(!bounded_step(&mut v_pos, f64::NAN));
        assert_eq!(v_pos.to_bits(), 0); // clamped to +0.0

        let mut v_zero = 0.0;
        assert!(bounded_step(&mut v_zero, f64::NAN));
        assert_eq!(v_zero, 0.0);

        let mut v_nan2 = f64::NAN;
        assert!(bounded_step(&mut v_nan2, -0.5));
        assert!(v_nan2.is_nan());
    }

    #[test]
    fn polyline_lerp_segment_nearest_and_advance_cover_edge_cases() {
        // Exact retail `a * (1 - t) + b * t` rounding differs from `a + (b - a) * t`.
        let p0 = DVec3::new(1.0, 2.0, 3.0);
        let p1 = DVec3::new(1e16, 2.0, 3.0);
        let t_val = 0.3;
        let expected_x = p0.x * (1.0 - t_val) + p1.x * t_val;
        let lerped = polyline_lerp(&[p0, p1], t_val, 0);
        assert_eq!(lerped.x.to_bits(), expected_x.to_bits());
        assert_eq!(polyline_lerp(&[p0], 0.5, 0), DVec3::ZERO);
        assert_eq!(polyline_lerp(&[p0, p1], 0.5, -1), DVec3::ZERO);
        assert_eq!(polyline_lerp(&[p0, p1], 0.5, 1), DVec3::ZERO);

        let pts = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(10.0, 10.0, 0.0),
        ];
        assert_eq!(polyline_segment(&pts, 0), DVec3::new(10.0, 0.0, 0.0));
        assert_eq!(polyline_segment(&pts, 1), DVec3::new(0.0, 10.0, 0.0));
        assert_eq!(polyline_segment(&pts, 2), DVec3::ZERO);
        assert_eq!(polyline_segment(&[pts[0]], 0), DVec3::ZERO);

        // Polyline nearest: start, end, interior, sphere-cull, short slice, NaN.
        let (center, radius) = points_bounding_sphere(&pts);
        let mut best = f64::MAX;
        let mut t_out = -1.0;
        let mut idx_out = -1;
        // Start vertex closest to (-3, 4, 0) => d^2 = 25, idx = 0, t = 0.
        assert!(polyline_nearest(
            center,
            radius,
            &pts,
            DVec3::new(-3.0, 4.0, 0.0),
            &mut best,
            &mut t_out,
            &mut idx_out
        ));
        assert!(approx(best, 25.0, 1e-12));
        assert_eq!((idx_out, t_out), (0, 0.0));

        // End vertex closest to (10, 15, 0) => d^2 = 25, idx = 1, t = 1.
        best = 100.0;
        assert!(polyline_nearest(
            center,
            radius,
            &pts,
            DVec3::new(10.0, 15.0, 0.0),
            &mut best,
            &mut t_out,
            &mut idx_out
        ));
        assert!(approx(best, 25.0, 1e-12));
        assert_eq!((idx_out, t_out), (1, 1.0));

        // Interior projection on segment 1: (13, 6, 0) => d^2 = 9, idx = 1, t = 0.6.
        best = 100.0;
        assert!(polyline_nearest(
            center,
            radius,
            &pts,
            DVec3::new(13.0, 6.0, 0.0),
            &mut best,
            &mut t_out,
            &mut idx_out
        ));
        assert!(approx(best, 9.0, 1e-12));
        assert_eq!(idx_out, 1);
        assert!(approx(t_out, 0.6, 1e-12));

        // Culled by bounding sphere and NaN query point.
        let mut tight = 1.0;
        assert!(!polyline_nearest(
            center,
            radius,
            &pts,
            DVec3::new(100.0, 0.0, 0.0),
            &mut tight,
            &mut t_out,
            &mut idx_out
        ));
        assert!(!polyline_nearest(
            center,
            radius,
            &pts,
            DVec3::new(f64::NAN, 0.0, 0.0),
            &mut best,
            &mut t_out,
            &mut idx_out
        ));
        assert!(!polyline_nearest(
            center,
            radius,
            &[pts[0]],
            DVec3::ZERO,
            &mut best,
            &mut t_out,
            &mut idx_out
        ));

        // Degenerate zero-length segment: start vertex branch handles L2 == 0 cleanly without NaN.
        let degen = [DVec3::new(5.0, 0.0, 0.0), DVec3::new(5.0, 0.0, 0.0)];
        let (dc, dr) = points_bounding_sphere(&degen);
        best = 100.0;
        assert!(polyline_nearest(
            dc,
            dr,
            &degen,
            DVec3::new(5.0, 2.0, 0.0),
            &mut best,
            &mut t_out,
            &mut idx_out
        ));
        assert!(approx(best, 4.0, 1e-12));
        assert_eq!((idx_out, t_out), (0, 0.0));

        // Polyline advance: forward multi-segment, overshoot, backward multi-segment, undershoot,
        // dist == 0.0 -> true without mutation, NaN dist -> true without mutation, backward OOB idx.
        let mut t = 0.25;
        let mut dist = 12.5;
        let mut idx = 0;
        assert!(!polyline_advance(&pts, &mut t, &mut dist, &mut idx));
        assert_eq!(idx, 1);
        assert!(approx(t, 0.5, 1e-12));
        assert_eq!(dist, 0.0);

        // Overshoot forward.
        let mut over = 8.0;
        assert!(polyline_advance(&pts, &mut t, &mut over, &mut idx));
        assert_eq!((idx, t), (1, 1.0));
        assert!(approx(over, 3.0, 1e-12));

        // Backward across segment boundary.
        let mut back = -14.0;
        assert!(!polyline_advance(&pts, &mut t, &mut back, &mut idx));
        assert_eq!(idx, 0);
        assert!(approx(t, 0.6, 1e-12));
        assert_eq!(back, 0.0);

        // Undershoot backward past start.
        let mut under = -10.0;
        assert!(polyline_advance(&pts, &mut t, &mut under, &mut idx));
        assert_eq!((idx, t), (0, 0.0));
        assert!(approx(under, -4.0, 1e-12));

        // dist == 0.0 and NaN return true without mutating t/idx.
        t = 0.4;
        idx = 1;
        let mut zero = 0.0;
        assert!(polyline_advance(&pts, &mut t, &mut zero, &mut idx));
        assert_eq!((idx, t), (1, 0.4));
        let mut nan = f64::NAN;
        assert!(polyline_advance(&pts, &mut t, &mut nan, &mut idx));
        assert_eq!((idx, t), (1, 0.4));

        // Backward OOB idx and short slice guard.
        let mut oob_idx = 5;
        let mut neg = -1.0;
        assert!(polyline_advance(&pts, &mut t, &mut neg, &mut oob_idx));
        assert_eq!(oob_idx, 5);
        let mut d_short = 1.0;
        assert!(polyline_advance(&[pts[0]], &mut t, &mut d_short, &mut idx));

        // Degenerate zero-length segment forward with dist > 0 consumes 0 and reaches end cleanly.
        let mut td = 0.0;
        let mut id = 0;
        let mut dd = 1.0;
        assert!(polyline_advance(&degen, &mut td, &mut dd, &mut id));
        assert_eq!((id, td, dd), (0, 1.0, 1.0));
    }
}
