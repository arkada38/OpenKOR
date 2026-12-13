//! Marine grid coordinate mapping, refinement priority weights, reflection UVs,
//! ripple height, and material frame animation (`src/marine/refinement_math.cpp`).

use openkor_math::{Vec3, safe_sqrt};

use crate::trig::MarineTrigTable;
use crate::{lt_or_unordered, vec3_div_by_length};

const THIRD: f32 = 0.333_333_34_f32;
const BACK_WEIGHT: f32 = 0.001_f32;
const NORMAL_Z_SCALE: f32 = 100.0_f32;
const EPSILON: f64 = 1e-5;
const SMALL_Z: f32 = 1e-5_f32;
const UV_SCALE: f32 = 0.03_f32;
const HALF: f32 = 0.5_f32;
const RIPPLE_TIME_A: f32 = 0.001_335_712_7_f32;
const RIPPLE_SPACE_A: f32 = 0.242_412_42_f32;
const RIPPLE_TIME_B: f32 = 0.000_667_856_37_f32;
const RIPPLE_SPACE_B: f32 = 0.727_237_3_f32;
const RIPPLE_SCALE: f32 = 0.05_f32;
const OUTSIDE_X_LIMIT: f32 = -1700.0_f32;
const OUTSIDE_Y_LIMIT: f32 = 3750.0_f32;

/// Grid world-bounds and texture-coordinate mapping parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarineGridCoords {
    pub min_x: f32,
    pub min_y: f32,
    pub step_x: f32,
    pub step_y: f32,
    pub origin_u: f32,
    pub origin_v: f32,
    pub uv_scale_x: f32,
    pub uv_scale_y: f32,
}

impl MarineGridCoords {
    /// Maps an integer grid X sample to world X (`MarineGrid_MapX`).
    #[inline]
    #[must_use]
    pub fn map_x(&self, gx: u32) -> f64 {
        f64::from(gx) * f64::from(self.step_x) + f64::from(self.min_x)
    }

    /// Maps an integer grid Y sample to world Y (`MarineGrid_MapY`).
    #[inline]
    #[must_use]
    pub fn map_y(&self, gy: u32) -> f64 {
        f64::from(gy) * f64::from(self.step_y) + f64::from(self.min_y)
    }

    /// Maps an integer grid coordinate `(gx, gy)` to texture `(u, v)` (`MarineGrid_Unmap`).
    #[inline]
    #[must_use]
    pub fn unmap(&self, point: [u32; 2]) -> (f32, f32) {
        let u =
            ((f64::from(point[0]) - f64::from(self.origin_u)) / f64::from(self.uv_scale_x)) as f32;
        let v =
            ((f64::from(point[1]) - f64::from(self.origin_v)) / f64::from(self.uv_scale_y)) as f32;
        (u, v)
    }

    /// Returns `true` when grid sample `point` maps outside the retail water
    /// exclusion box (`map_x > -1700.0 || map_y > 3750.0`, `false` on `NaN`).
    #[inline]
    #[must_use]
    pub fn is_outside(&self, point: [u32; 2]) -> bool {
        self.map_x(point[0]) > f64::from(OUTSIDE_X_LIMIT)
            || self.map_y(point[1]) > f64::from(OUTSIDE_Y_LIMIT)
    }

    /// Classifies a triangle against [`Self::is_outside`] (`MarineGrid_ClassifyTriangle`):
    /// `4` if all vertices are outside (keep), `1` if all inside (remove), `2` if straddling.
    #[inline]
    #[must_use]
    pub fn classify_triangle(&self, a: [u32; 2], b: [u32; 2], c: [u32; 2]) -> u32 {
        match (self.is_outside(a), self.is_outside(b), self.is_outside(c)) {
            (true, true, true) => 4,
            (false, false, false) => 1,
            _ => 2,
        }
    }
}

/// Wave orientation and frequency parameters used by [`ripple_height`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RippleParams {
    pub ticks: u32,
    pub wave_len_x: f32,
    pub wave_len_y: f32,
    pub period_x: f32,
    pub period_y: f32,
    pub amplitude: f32,
    pub sin_angle: f32,
    pub cos_angle: f32,
}

/// Priority weight for splitting a single triangle (`MarineGrid_TriangleWeight`).
///
/// Preserves the retail asymmetric centroid summation order, `f64`/`f32`
/// rounding of `dx`, and `threshold >= dot` (unordered `NaN` returns `inv_dist`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn triangle_weight(
    camera: Vec3,
    normal: Vec3,
    coords: &MarineGridCoords,
    a: [u32; 2],
    b: [u32; 2],
    c: [u32; 2],
    depth: u32,
    max_depth: u32,
    threshold: f32,
) -> f64 {
    if depth >= max_depth {
        return 0.0;
    }
    let center_x = (((coords.map_x(c[0]) + coords.map_x(a[0])) + coords.map_x(b[0]))
        * f64::from(THIRD)) as f32;
    let center_y = (((coords.map_y(a[1]) + coords.map_y(b[1])) + coords.map_y(c[1]))
        * f64::from(THIRD)) as f32;
    let nx = f64::from(normal.x);
    let ny = f64::from(normal.y);
    let nz = f64::from(normal.z);
    let length = safe_sqrt((nx * nx + ny * ny) + nz * nz);
    let unit_n = Vec3::new(
        (nx / length) as f32,
        (ny / length) as f32,
        (nz / length) as f32,
    );
    let dx = f64::from(center_x) - f64::from(camera.x);
    let dy = (f64::from(center_y) - f64::from(camera.y)) as f32;
    let dz = (-f64::from(camera.z)) as f32;
    let distance =
        safe_sqrt((f64::from(dz) * f64::from(dz) + f64::from(dy) * f64::from(dy)) + dx * dx) as f32;
    let dist_f64 = f64::from(distance);
    let dot = (f64::from(dz) / dist_f64 * f64::from(unit_n.z)
        + f64::from(dy) / dist_f64 * f64::from(unit_n.y))
        + dx / dist_f64 * f64::from(unit_n.x);
    if f64::from(threshold) >= dot {
        return 0.0;
    }
    let rounded_x = dx as f32;
    1.0_f64
        / (safe_sqrt(f64::from(rounded_x) * f64::from(rounded_x) + f64::from(dy) * f64::from(dy))
            + 1.0_f64)
}

fn single_surface_weight(
    camera: Vec3,
    normal: Vec3,
    coords: &MarineGridCoords,
    tri: ([u32; 2], [u32; 2], [u32; 2]),
    threshold: f32,
    second: bool,
) -> f64 {
    let (a, b, c) = tri;
    let center_x = if second {
        (((coords.map_x(c[0]) + coords.map_x(a[0])) + coords.map_x(b[0])) * f64::from(THIRD)) as f32
    } else {
        (((coords.map_x(a[0]) + coords.map_x(b[0])) + coords.map_x(c[0])) * f64::from(THIRD)) as f32
    };
    let y = if second {
        let first = coords.map_y(a[1]) as f32;
        let sum = (coords.map_y(b[1]) + f64::from(first)) as f32;
        (coords.map_y(c[1]) + f64::from(sum)) * f64::from(THIRD)
    } else {
        ((coords.map_y(a[1]) + coords.map_y(b[1])) + coords.map_y(c[1])) * f64::from(THIRD)
    };
    let center = Vec3::new(center_x, y as f32, 0.0);
    let dx = f64::from(center.x) - f64::from(camera.x);
    let dy = y - f64::from(camera.y);
    let distance = safe_sqrt(dx * dx + dy * dy) as f32;
    let direction = vec3_div_by_length(normal);
    let delta = center - camera;
    let relative = vec3_div_by_length(delta);
    let dot = relative.dot(direction);
    let numerator = if lt_or_unordered(f64::from(threshold), dot) {
        1.0_f64
    } else {
        f64::from(BACK_WEIGHT)
    };
    let result = numerator / (f64::from(distance) + 1.0_f64);
    if second {
        result
    } else {
        f64::from(result as f32)
    }
}

/// Priority weight for an edge's primary and optional secondary triangles
/// (`MarineGrid_SurfaceWeight`).
#[must_use]
pub fn surface_weight(
    camera: Vec3,
    normal: Vec3,
    coords: &MarineGridCoords,
    primary: ([u32; 2], [u32; 2], [u32; 2]),
    secondary: Option<([u32; 2], [u32; 2], [u32; 2])>,
    threshold: f32,
) -> f64 {
    let first = single_surface_weight(camera, normal, coords, primary, threshold, false) as f32;
    let second = match secondary {
        Some(tri) => single_surface_weight(camera, normal, coords, tri, threshold, true),
        None => 0.0_f64,
    };
    if f64::from(first) > second {
        f64::from(first)
    } else {
        second
    }
}

/// Shared reflection clamping and UV projection matching retail `MarineGrid_ReflectionUV`
/// and `MarineVertex_Reflection`.
#[inline]
pub(crate) fn project_reflection_uv(mut rx: f32, ry: f32, rz: f32) -> (f32, f32) {
    let denominator = if lt_or_unordered(f64::from(rz).abs(), EPSILON) {
        f64::from(SMALL_Z)
    } else if rz > 1.0_f32 {
        1.0_f64
    } else if lt_or_unordered(rz, -1.0_f32) {
        -1.0_f64
    } else {
        f64::from(rz)
    };
    if lt_or_unordered(rx, -1.0_f32) {
        rx = -1.0_f32;
    } else if rx > 1.0_f32 {
        rx = 1.0_f32;
    }
    let denominator = denominator.abs();
    let u = (f64::from(rx) * f64::from(UV_SCALE) / denominator + f64::from(HALF)) as f32;
    let v = (f64::from(ry) * f64::from(UV_SCALE) / denominator + f64::from(HALF)) as f32;
    (u, v)
}

/// Computes environment-map reflection UVs (`MarineGrid_ReflectionUV`).
///
/// Preserves the `f64` `twice_x` / `(y*y + z*z) + x*x` dot accumulation order
/// distinct from `MarineVertex_Reflection`.
#[must_use]
pub fn reflection_uv(camera: Vec3, pos: Vec3, surface: Vec3) -> (f32, f32) {
    let input = Vec3::new(
        surface.x,
        surface.y,
        (f64::from(surface.z) * f64::from(NORMAL_Z_SCALE)) as f32,
    );
    let normal = input.normalized();
    let difference = Vec3::new(
        (f64::from(camera.x) - f64::from(pos.x)) as f32,
        (f64::from(camera.y) - f64::from(pos.y)) as f32,
        (f64::from(camera.z) - f64::from(pos.z)) as f32,
    );
    let direction = difference.normalized();
    let twice_x = f64::from(normal.x) + f64::from(normal.x);
    let twice_y = (f64::from(normal.y) + f64::from(normal.y)) as f32;
    let twice_z = (f64::from(normal.z) + f64::from(normal.z)) as f32;
    let dot = ((f64::from(normal.y) * f64::from(direction.y)
        + f64::from(normal.z) * f64::from(direction.z))
        + f64::from(normal.x) * f64::from(direction.x)) as f32;
    let rx = (twice_x * f64::from(dot) - f64::from(direction.x)) as f32;
    let ry =
        (f64::from((f64::from(twice_y) * f64::from(dot)) as f32) - f64::from(direction.y)) as f32;
    let rz =
        (f64::from((f64::from(twice_z) * f64::from(dot)) as f32) - f64::from(direction.z)) as f32;
    project_reflection_uv(rx, ry, rz)
}

/// Evaluates water surface ripple height at world `(x, y)` (`MarineGrid_RippleHeight`).
#[must_use]
pub fn ripple_height(wave: &RippleParams, trig: &MarineTrigTable<'_>, point: [f32; 2]) -> f64 {
    let extra = lt_or_unordered(wave.amplitude, 1.0_f32);
    let x = f64::from(point[0]);
    let y = f64::from(point[1]);
    let rotated_x = (x * f64::from(wave.cos_angle) + y * f64::from(wave.sin_angle)) as f32;
    let rotated_y = y * f64::from(wave.cos_angle) - x * f64::from(wave.sin_angle);
    let ticks = f64::from(wave.ticks);
    let phase = (ticks / f64::from(wave.period_y) + rotated_y / f64::from(wave.wave_len_y)) as f32;
    let sine = trig.angle_sine(phase) as f32;
    let phase = (ticks / f64::from(wave.period_x)
        + f64::from(rotated_x) / f64::from(wave.wave_len_x)) as f32;
    let base = trig.angle_cosine(phase) * f64::from(sine) * f64::from(wave.amplitude);
    if !extra {
        return base;
    }
    let rounded_base = base as f32;
    let phase = (ticks * f64::from(RIPPLE_TIME_A) + x * f64::from(RIPPLE_SPACE_A)) as f32;
    let first = trig.angle_sine(phase) as f32;
    let phase = (ticks * f64::from(RIPPLE_TIME_B) + x * f64::from(RIPPLE_SPACE_B)) as f32;
    trig.angle_sine(phase) * f64::from(first) * f64::from(RIPPLE_SCALE) + f64::from(rounded_base)
}

/// Computes the active material animation frame index (`MarineMaterial_UpdateFrame`).
///
/// Guards `frame_count == 0 || frame_duration == 0` cleanly without panicking.
#[must_use]
pub fn material_update_frame(
    frame_count: u32,
    start_tick: u32,
    frame_duration: i32,
    now: u32,
) -> u32 {
    if frame_count == 0 || frame_duration == 0 {
        return 0;
    }
    let elapsed = now.wrapping_sub(start_tick);
    let frame = (f64::from(elapsed) / f64::from(frame_duration)) as i64 as u32;
    frame % frame_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trig::OwnedMarineTrigTable;

    fn sample_coords() -> MarineGridCoords {
        MarineGridCoords {
            min_x: -2250.0,
            min_y: -1000.0,
            step_x: 3.90625,
            step_y: 3.90625,
            origin_u: 512.0,
            origin_v: 256.0,
            uv_scale_x: 10.0,
            uv_scale_y: 10.0,
        }
    }

    #[test]
    fn coord_mapping_and_unmap() {
        let c = sample_coords();
        assert_eq!(c.map_x(0), -2250.0);
        assert_eq!(c.map_y(256), 0.0);
        let (u, v) = c.unmap([612, 356]);
        assert!((u - 10.0).abs() < 1e-6);
        assert!((v - 10.0).abs() < 1e-6);

        // Outside bounds: map_x > -1700 or map_y > 3750
        let inside = [0, 0]; // (-2250, -1000) -> inside
        let out_x = [200, 0]; // (-1468.75, -1000) -> outside via X
        let out_y = [0, 2000]; // (-2250, +6812.5) -> outside via Y
        assert!(!c.is_outside(inside));
        assert!(c.is_outside(out_x));
        assert!(c.is_outside(out_y));
        assert_eq!(c.classify_triangle(inside, inside, inside), 1);
        assert_eq!(c.classify_triangle(out_x, out_y, out_x), 4);
        assert_eq!(c.classify_triangle(inside, out_x, inside), 2);
        // NaN coordinates must return false for is_outside (matching)
        let nan_coords = MarineGridCoords {
            min_x: f32::NAN,
            min_y: f32::NAN,
            ..c
        };
        assert!(!nan_coords.is_outside([0, 0]));
    }

    #[test]
    fn triangle_weight_depth_cap_behind_and_front() {
        let c = sample_coords();
        let cam = Vec3::new(0.0, 0.0, 20.0);
        let norm = Vec3::new(1.0, 0.0, 0.0);
        let a = [600, 256];
        let b = [620, 256];
        let p_c = [610, 276];
        // Depth capped
        assert_eq!(triangle_weight(cam, norm, &c, a, b, p_c, 10, 10, 0.7), 0.0);
        // Facing camera -> positive inverse distance
        let w = triangle_weight(cam, norm, &c, a, b, p_c, 2, 10, 0.7);
        assert!(w > 0.0 && w < 1.0);
        // Behind camera -> 0.0
        let w_back = triangle_weight(cam, Vec3::new(-1.0, 0.0, 0.0), &c, a, b, p_c, 2, 10, 0.7);
        assert_eq!(w_back, 0.0);
    }

    #[test]
    fn surface_weight_single_and_double_triangle() {
        let c = sample_coords();
        let cam = Vec3::new(0.0, 0.0, 20.0);
        let norm = Vec3::new(1.0, 0.0, 0.0);
        let tri_a = ([600, 256], [620, 256], [610, 276]);
        let tri_near = ([580, 256], [584, 256], [582, 260]);
        let w_single = surface_weight(cam, norm, &c, tri_a, None, 0.7);
        let w_both = surface_weight(cam, norm, &c, tri_a, Some(tri_near), 0.7);
        assert!(w_single > 0.0);
        assert!(w_both > w_single);
        // Back-facing triangle uses BACK_WEIGHT (still > 0)
        let w_back = surface_weight(cam, Vec3::new(-1.0, 0.0, 0.0), &c, tri_a, None, 0.7);
        assert!(w_back > 0.0 && w_back < w_single);
    }

    #[test]
    fn reflection_uv_handles_negative_and_near_zero_rz() {
        // Camera below surface -> negative rz must NOT trigger SMALL_Z clamp!
        let (u_neg, v_neg) = reflection_uv(
            Vec3::new(10.0, 5.0, -50.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        assert!((u_neg - 0.5).abs() < 0.05, "u_neg={u_neg}");
        assert!((v_neg - 0.5).abs() < 0.05, "v_neg={v_neg}");

        // Grazing view -> rz ~ 0 -> triggers SMALL_Z clamp
        let (u_zero, _) = reflection_uv(
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        assert!(
            u_zero.abs() > 1000.0,
            "expected SMALL_Z amplification, got {u_zero}"
        );
    }

    #[test]
    fn ripple_height_low_vs_high_amplitude() {
        let owned = OwnedMarineTrigTable::build_default();
        let trig = owned.as_ref();
        let base_wave = RippleParams {
            ticks: 12345,
            wave_len_x: 32.0,
            wave_len_y: 48.0,
            period_x: 1000.0,
            period_y: 1200.0,
            amplitude: 0.5,
            sin_angle: 0.25,
            cos_angle: 0.9682458,
        };
        let h_low = ripple_height(&base_wave, &trig, [100.0, 200.0]);
        let mut high_wave = base_wave;
        high_wave.amplitude = 1.5;
        let h_high = ripple_height(&high_wave, &trig, [100.0, 200.0]);
        assert!(h_low.is_finite());
        assert!(h_high.is_finite());
        // With extra secondary ripple term, h_low != h_high / 3.0
        assert!((h_low - h_high / 3.0).abs() > 1e-6);
    }

    #[test]
    fn material_update_frame_edges() {
        assert_eq!(material_update_frame(0, 100, 50, 200), 0);
        assert_eq!(material_update_frame(4, 100, 0, 200), 0);
        assert_eq!(material_update_frame(4, 100, 50, 275), 3);
        // Tick wrap-around (u32::MAX -> 10)
        assert_eq!(material_update_frame(5, u32::MAX - 9, 10, 10), 2);
        // Signed negative frame_duration matches C++ (DWORD)(__int64)(elapsed / duration) % count
        let neg = material_update_frame(6, 100, -10, 130);
        assert_eq!(neg, ((-3_i64) as u32) % 6);
    }
}
