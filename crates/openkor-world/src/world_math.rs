//! Pure-Rust world geometry, angle wrapping, quadratic solver, and 2D/range sound panning.
//!
//! 1:1 original parity for `src/truck/world.cpp`.

use openkor_math::{Mat3x4, safe_sqrt};

use crate::{arr3, lt_or_unordered, v3};

const LINE_EPS: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
const NEG_PI_RETAIL: f64 = f64::from_bits(0xc009_21fb_4d12_d84a);
const PI_RETAIL: f64 = f64::from_bits(0x4009_21fb_4d12_d84a);
const TWO_PI_RETAIL: f64 = f64::from_bits(0x4019_21fb_4d12_d84a);
const OFFSET_120_DEG: f64 = f64::from_bits(0x4000_c152_382d_649c); // 2*pi/3

/// `c - b * dot(b, c - a)` (`Vec3_RejectFrom`).
#[must_use]
pub fn vec3_reject_from(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let va = v3(a);
    let vb = v3(b);
    let vc = v3(c);
    let d = vb.dot(vc - va);
    let s = vb.scale(d as f32);
    arr3(vc - s)
}

/// Ray-plane hit `c + e * t` on plane `(a, normal b)` with `t = dot(b, a - c) / dot(b, e)`
/// (`Vec3_PlaneHit` / `Vec3_PlaneHitT`).
#[must_use]
pub fn vec3_plane_hit_t(a: [f32; 3], b: [f32; 3], c: [f32; 3], e: [f32; 3]) -> ([f32; 3], f64) {
    let va = v3(a);
    let vb = v3(b);
    let vc = v3(c);
    let ve = v3(e);
    let n = vb.dot(va - vc);
    let t = n / vb.dot(ve);
    let hit = vc + ve.scale(t as f32);
    (arr3(hit), t)
}

/// Projects `p2` onto the line through `p4..p5` along direction `n`, falling back to
/// [`vec3_reject_from`] when `!(|p5 - p4| >= 0.001)` (`Line_Project`).
#[must_use]
pub fn line_project(p2: [f32; 3], n: [f32; 3], p4: [f32; 3], p5: [f32; 3]) -> [f32; 3] {
    let vp2 = v3(p2);
    let vn = v3(n);
    let vp4 = v3(p4);
    let vp5 = v3(p5);
    let d = vp5 - vp4;
    let len = d.length() as f32;
    if lt_or_unordered(f64::from(len), LINE_EPS) {
        return vec3_reject_from(p2, n, p4);
    }
    let dir = d / len;
    let x = vn.dot(vp2 - vp4);
    let r = x / vn.dot(dir);
    arr3(vp4 + dir.scale(r as f32))
}

/// Transforms a `WorldQuery`'s `point52` and `normal64` by `mat4.inverse()`
/// (`Obj_TransformVecs`).
#[must_use]
pub fn obj_transform_query_vecs(
    mat4: &Mat3x4,
    point52: [f32; 3],
    normal64: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let inv = mat4.inverse();
    let pt = v3(point52).transform_point(&inv);
    let nrm = v3(normal64).transform_dir(&inv);
    (arr3(pt), arr3(nrm))
}

/// Composes `((R_y(rz) * R_x(ry)) * R_z(rx)) * T(pos)` (`Matrix_FromPosAngles`).
#[must_use]
pub fn matrix_from_pos_angles(pos: [f32; 3], rx: f32, ry: f32, rz: f32) -> Mat3x4 {
    let t = Mat3x4::translation(v3(pos));
    let r1 = Mat3x4::rotation_z(rx);
    let r2 = Mat3x4::rotation_x(ry);
    let r3 = Mat3x4::rotation_y(rz);
    let m1 = r3 * r2;
    let m2 = m1 * r1;
    m2 * t
}

/// Wraps angle `x` into `[-PI_RETAIL, PI_RETAIL]` using the retail per-turn `f32` loop
/// (`Angle_F2Pi`). Returns `None` if `x` is `NaN` or outside `[-1000, 1000]`.
#[must_use]
pub fn angle_f2pi(mut x: f32) -> Option<f32> {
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

/// Solves `a * t^2 + b * t + c = 0` returning `(root_count, r1, r2)` with exact
/// original semantics (`Math_SolveQuadratic`):
/// `f32` discriminant, unguarded `a == 0`, unsorted `(-b ± s)/(2a)`, `NaN` falls through to `2`.
#[must_use]
pub fn solve_quadratic(a: f32, b: f32, c: f32) -> (i32, f32, f32) {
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

/// Computes `(left, right)` stereo volume shares from range `a`, base volume `b`, and
/// relative offset `c` (`Sound_PanShares`).
#[must_use]
pub fn sound_pan_shares(a: f32, b: f32, c: [f32; 3]) -> [f32; 2] {
    let vc = v3(c);
    let d2 = vc.dot(vc) as f32;
    let mut r = (f64::from(a) * f64::from(a) / f64::from(d2)) as f32;
    if r > 1.0 {
        r = 1.0;
    }
    let s = safe_sqrt(f64::from(r));
    let sf = s as f32;
    let f = if s > 1.0 { 1.0 } else { f64::from(sf) };
    let mut vol = (f64::from(b) * f) as f32;
    if vol > 1.0 {
        vol = 1.0;
    }
    let ax = f64::from(c[0]).abs();
    let ay = f64::from(c[1]).abs();
    let pan = if ay < ax {
        if f64::from(c[0]) > 0.0 {
            0.0_f32
        } else {
            1.0_f32
        }
    } else {
        let px = f64::from(c[0]) * 0.5;
        (0.5 - px / ay) as f32
    };
    let div = if f64::from(pan) > 0.5 {
        pan
    } else {
        (1.0_f64 - f64::from(pan)) as f32
    };
    let lo = (f64::from(vol) * f64::from(pan) / f64::from(div)) as f32;
    let hi = ((1.0_f64 - f64::from(pan)) * f64::from(vol) / f64::from(div)) as f32;
    [lo, hi]
}

/// Failure modes for [`sound_play_2d_gains`] matching the exact `World_Fatal` calls in
/// `Sound_Play2D` .
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sound2DError {
    /// Manhattan norm `|dv[0]| + |dv[1]|` fell outside `[min_norm, max_norm]`.
    NormOutOfRange(f64),
    /// First `Angle_F2Pi(angle - 2*pi/3)` call failed (e.g. `NaN` input).
    Wrap1OutOfRange(f32),
    /// Second `Angle_F2Pi(angle + 2*pi/3)` call failed.
    Wrap2OutOfRange(f32),
}

/// Computes clamped `[left, right]` gains for directional 2D sound playback
/// (`Sound_Play2D`).
pub fn sound_play_2d_gains(
    vol: f32,
    dv: [f32; 2],
    min_norm: f64,
    max_norm: f64,
) -> Result<[f32; 2], Sound2DError> {
    let norma = f64::from(dv[0]).abs() + f64::from(dv[1]).abs();
    if norma < min_norm || norma > max_norm {
        return Err(Sound2DError::NormOutOfRange(norma));
    }
    let angle = -f64::from(dv[0]).atan2(f64::from(dv[1]));
    let a1 = (angle - OFFSET_120_DEG) as f32;
    let wrap1 = f64::from(angle_f2pi(a1).ok_or(Sound2DError::Wrap1OutOfRange(a1))?);
    let a2 = (angle + OFFSET_120_DEG) as f32;
    let wrap2 = f64::from(angle_f2pi(a2).ok_or(Sound2DError::Wrap2OutOfRange(a2))?);
    let c1 = (wrap1 / 2.0).cos();
    let c2 = (wrap2 / 2.0).cos();
    let mut l = (f64::from(vol) * c1 * c1) as f32;
    let mut r = (f64::from(vol) * c2 * c2) as f32;
    if l < 0.0 {
        l = 0.0;
    }
    if r < 0.0 {
        r = 0.0;
    }
    if l > 1.0 {
        l = 1.0;
    }
    if r > 1.0 {
        r = 1.0;
    }
    Ok([l, r])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_plane_hit_and_line_project_cover_normal_short_and_nan() {
        let rej = vec3_reject_from([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [3.0, 4.0, 7.0]);
        assert!((rej[0] - 3.0).abs() < 1e-6);
        assert!((rej[1] - 4.0).abs() < 1e-6);
        assert!(rej[2].abs() < 1e-6);

        let (hit, t) = vec3_plane_hit_t(
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 1.0],
            [1.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        );
        assert!((t - 5.0).abs() < 1e-9);
        assert!((hit[2] - 10.0).abs() < 1e-5);

        // Normal segment projection along Z onto diagonal line from (0,0,0) to (10,0,10)
        let proj = line_project(
            [0.0, 0.0, 4.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 10.0],
        );
        assert!((proj[0] - 4.0).abs() < 1e-4);
        assert!((proj[2] - 4.0).abs() < 1e-4);

        // Short segment (< 0.001) falls back to vec3_reject_from(p2, n, p4)
        let short = line_project(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 3.0, 5.0],
            [2.0, 3.0, 5.0001],
        );
        assert_eq!(
            short,
            vec3_reject_from([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [2.0, 3.0, 5.0])
        );

        // NaN segment length also falls back via lt_or_unordered
        let nan_seg = line_project(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 3.0, 5.0],
            [f32::NAN, 3.0, 5.0],
        );
        assert_eq!(
            nan_seg,
            vec3_reject_from([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [2.0, 3.0, 5.0])
        );
    }

    #[test]
    fn query_transform_and_matrix_from_pos_angles() {
        let m = matrix_from_pos_angles([10.0, -5.0, 2.0], 0.3, -0.2, 0.4);
        assert!((m.m[9] - 10.0).abs() < 1e-5);
        assert!((m.m[10] + 5.0).abs() < 1e-5);
        assert!((m.m[11] - 2.0).abs() < 1e-5);

        let (pt, nrm) = obj_transform_query_vecs(&m, [10.0, -5.0, 2.0], [m.m[0], m.m[1], m.m[2]]);
        assert!(pt[0].abs() < 1e-4 && pt[1].abs() < 1e-4 && pt[2].abs() < 1e-4);
        assert!((nrm[0] - 1.0).abs() < 1e-4 && nrm[1].abs() < 1e-4 && nrm[2].abs() < 1e-4);
    }

    #[test]
    fn angle_f2pi_wraps_turns_preserves_neg_zero_and_rejects_out_of_range() {
        assert_eq!(angle_f2pi(-0.0).unwrap().to_bits(), (-0.0_f32).to_bits());
        assert!((angle_f2pi(10.0).unwrap() - (10.0 - 2.0 * TWO_PI_RETAIL as f32)).abs() < 1e-5);
        assert!((angle_f2pi(-10.0).unwrap() - (-10.0 + 2.0 * TWO_PI_RETAIL as f32)).abs() < 1e-5);
        assert!(angle_f2pi(1000.0).is_some());
        assert!(angle_f2pi(-1000.0).is_some());
        assert_eq!(angle_f2pi(1000.1), None);
        assert_eq!(angle_f2pi(-1000.1), None);
        assert_eq!(angle_f2pi(f32::NAN), None);
        assert_eq!(angle_f2pi(f32::INFINITY), None);
    }

    #[test]
    fn solve_quadratic_handles_all_discriminants_zero_a_and_nan() {
        assert_eq!(solve_quadratic(1.0, 0.0, 1.0), (0, 0.0, 0.0));
        assert_eq!(solve_quadratic(1.0, -4.0, 4.0), (1, 2.0, 2.0));
        let (cnt, r1, r2) = solve_quadratic(1.0, -3.0, 2.0);
        assert_eq!(cnt, 2);
        assert!((r1 - 2.0).abs() < 1e-6);
        assert!((r2 - 1.0).abs() < 1e-6);

        // a == 0 is unguarded (retail parity)
        let (c0, z1, z2) = solve_quadratic(0.0, 0.0, 0.0);
        assert_eq!(c0, 1);
        assert!(z1.is_nan() && z2.is_nan());
        let (c2, x1, x2) = solve_quadratic(0.0, 2.0, 1.0);
        assert_eq!(c2, 2);
        assert!(x1.is_nan() && x2.is_infinite());

        // NaN discriminant falls through to 2 roots with NaN (original parity)
        let (cn, n1, n2) = solve_quadratic(1.0, f32::NAN, 1.0);
        assert_eq!(cn, 2);
        assert!(n1.is_nan() && n2.is_nan());
    }

    #[test]
    fn sound_pan_shares_and_play_2d_cover_quadrants_zero_and_nan() {
        // Ahead center -> equal left & right
        let center = sound_pan_shares(10.0, 0.8, [0.0, 5.0, 0.0]);
        assert!((center[0] - 0.8).abs() < 1e-5);
        assert!((center[1] - 0.8).abs() < 1e-5);

        // Far right (x > 0, |y| < |x|) -> pan = 0 -> lo = 0, hi = vol
        let right = sound_pan_shares(10.0, 0.6, [5.0, 1.0, 0.0]);
        assert_eq!(right[0], 0.0);
        assert!((right[1] - 0.6).abs() < 1e-5);

        // (0, 0, z) divides 0/0 -> NaN (retail parity)
        let zero_xy = sound_pan_shares(10.0, 1.0, [0.0, 0.0, 5.0]);
        assert!(zero_xy[0].is_nan() && zero_xy[1].is_nan());

        // Sound_Play2D normal, out-of-norm, and NaN
        let gains = sound_play_2d_gains(0.8, [0.0, 1.0], 0.0, 100.0).unwrap();
        assert!((gains[0] - gains[1]).abs() < 1e-5);
        assert!(gains[0] > 0.0 && gains[0] <= 0.8);

        assert!(matches!(
            sound_play_2d_gains(1.0, [200.0, 0.0], 0.0, 100.0),
            Err(Sound2DError::NormOutOfRange(_))
        ));
        assert!(matches!(
            sound_play_2d_gains(1.0, [f32::NAN, 1.0], 0.0, 100.0),
            Err(Sound2DError::Wrap1OutOfRange(v)) if v.is_nan()
        ));
    }
}
