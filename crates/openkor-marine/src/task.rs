//! Camera FOV angles, pending-state horizon quad geometry, and marine task
//! activation / axis-transform math (`src/marine/marine_core.cpp`).

use openkor_math::{Mat3x4, Vec3, safe_sqrt};

use crate::transition::quiet_snan_f32_bits;
use crate::{le_or_unordered, lt_or_unordered};

const HALF: f32 = 0.5_f32;
const PENDING_DELAY: f32 = 5.0_f32;
const PENDING_START_DELAY_BITS: u32 = 0x40a0_0000; // 5.0f
const PENDING_OFFSET_SCALE: f32 = 0.985_f32;
const PENDING_HEIGHT: f32 = 250.0_f32;
const PENDING_LOWER_HEIGHT: f32 = 10.0_f32;

/// Horizontal camera FOV angle (`MarineCamera_HorizontalAngle`: `2 * atan2(fov_h * 0.5, 1.0)`).
#[inline]
#[must_use]
pub fn camera_horizontal_angle(fov_h: f32) -> f64 {
    let angle = (f64::from(fov_h) * f64::from(HALF)).atan2(1.0_f64);
    angle + angle
}

/// Vertical camera FOV angle (`MarineCamera_VerticalAngle`: `2 * atan2(fov_w * 0.5, 1.0)`).
#[inline]
#[must_use]
pub fn camera_vertical_angle(fov_w: f32) -> f64 {
    let angle = (f64::from(fov_w) * f64::from(HALF)).atan2(1.0_f64);
    angle + angle
}

/// Inputs to [`compute_pending_quad`] (`MarineTask_DrawPending`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingQuadInput {
    pub active: bool,
    pub elapsed: f64,
    pub far_clip: f64,
    pub fov_h: f32,
    pub fov_w: f32,
    pub position: Vec3,
    pub direction: Vec3,
}

/// Computed fade timer and 4 quad corners for `MarineTask_DrawPending`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingQuadResult {
    pub next_fade_timer: f32,
    pub visible: bool,
    pub corners: [Vec3; 4],
    pub normal: Vec3,
}

/// Updates the fade timer and computes the 4 horizon-quad vertices
/// (`MarineTask_DrawPending`).
///
/// Always returns the updated `next_fade_timer` (callers must write it back
/// even when `visible == false`).
#[must_use]
pub fn compute_pending_quad(fade_timer: f32, input: &PendingQuadInput) -> PendingQuadResult {
    let next_fade_timer = if input.active {
        (input.elapsed + f64::from(fade_timer)) as f32
    } else {
        (f64::from(fade_timer) - input.elapsed) as f32
    };
    if le_or_unordered(next_fade_timer, 0.0_f32) {
        return PendingQuadResult {
            next_fade_timer,
            visible: false,
            corners: [Vec3::ZERO; 4],
            normal: Vec3::AXIS_Z,
        };
    }

    let ratio = f64::from(next_fade_timer) / f64::from(PENDING_DELAY);
    let mut fade = ratio as f32;
    if ratio > 1.0_f64 {
        fade = 1.0_f32;
    } else if lt_or_unordered(fade, 0.0_f32) {
        fade = 0.0_f32;
    }

    let dist = input.far_clip;
    let projected = Vec3::new(
        (dist * f64::from(input.direction.x)) as f32,
        (dist * f64::from(input.direction.y)) as f32,
        (dist * f64::from(input.direction.z)) as f32,
    );
    let scale = f64::from(PENDING_OFFSET_SCALE);
    let offset = Vec3::new(
        (f64::from(projected.x) * scale) as f32,
        (f64::from(projected.y) * scale) as f32,
        (f64::from(projected.z) * scale) as f32,
    );
    // Retail intentionally keeps center.z = offset.z (without adding position.z).
    let center = Vec3::new(
        (f64::from(offset.x) + f64::from(input.position.x)) as f32,
        (f64::from(offset.y) + f64::from(input.position.y)) as f32,
        offset.z,
    );
    let perp_x = (f64::from(input.direction.y) - 0.0_f64) as f32;
    let perpendicular = Vec3::new(
        -perp_x,
        (-(0.0_f64 - f64::from(input.direction.x))) as f32,
        -0.0_f32,
    );
    let normal = Vec3::AXIS_Z;

    let horizontal = (camera_horizontal_angle(input.fov_h) * f64::from(HALF)) as f32;
    let vertical = camera_vertical_angle(input.fov_w) * f64::from(HALF);
    let horizontal_span = (f64::from(horizontal).tan() * dist) as f32;
    let vertical_span = vertical.tan() * dist;
    let radius = safe_sqrt(
        vertical_span * vertical_span + f64::from(horizontal_span) * f64::from(horizontal_span),
    ) as f32;

    let scaled_normal = normal.scale(PENDING_HEIGHT);
    let lift = scaled_normal.scale(fade);
    let side = perpendicular.scale(radius);
    let left = center - side;
    let p0 = lift + left;
    let right = side + center;
    let p1 = right + lift;
    let lower = normal.scale(PENDING_LOWER_HEIGHT);
    let p2 = (center + side) - lower;
    let p3 = (center - side) - lower;

    PendingQuadResult {
        next_fade_timer,
        visible: true,
        corners: [p0, p1, p2, p3],
        normal,
    }
}

/// Output of [`task_activate`] (`MarineTask_Activate_Impl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskActivateResult {
    pub ready_flag: u32,
    pub active: u32,
    pub deferred_counter: u32,
    pub fade_timer_bits: u32,
    pub return_code: u32,
}

/// Computes `MarineTask_Activate_Impl` state transitions.
///
/// `world_object_count` is signed `i32` (`> 5` vs `<= 5`) and `active` is raw `u32`
/// (preserving `active != 1` check when `world_object_count <= 5`).
#[must_use]
pub const fn task_activate(
    world_object_count: i32,
    immediate: u32,
    active: u32,
    current_fade_bits: u32,
) -> TaskActivateResult {
    if world_object_count > 5 {
        let fade_bits = if immediate == 0 && active == 0 {
            0
        } else {
            PENDING_START_DELAY_BITS
        };
        TaskActivateResult {
            ready_flag: 0,
            active: 1,
            deferred_counter: 0,
            fade_timer_bits: fade_bits,
            return_code: 0,
        }
    } else {
        let fade_bits = if active != 1 {
            PENDING_START_DELAY_BITS
        } else {
            current_fade_bits
        };
        TaskActivateResult {
            ready_flag: 1,
            active: 1,
            deferred_counter: 0,
            fade_timer_bits: fade_bits,
            return_code: 1,
        }
    }
}

/// Computes `MarineTask_Deactivate_Impl` next `(active, fade_timer_bits)`.
#[inline]
#[must_use]
pub const fn task_deactivate(immediate: u32, active: u32) -> (u32, u32) {
    let fade_bits = if active == 1 && immediate == 0 {
        PENDING_START_DELAY_BITS
    } else {
        0
    };
    (0, fade_bits)
}

/// Transforms `axis_y` through the upper 3×3 block of `matrix12` and extracts
/// the translation vector `[9..12]` (`MarineTask_TransformAxis` + position read).
#[must_use]
pub fn transform_axis_y(matrix12: &[f32; 12], axis_y: Vec3) -> (Vec3, Vec3) {
    let dir = axis_y.transform_dir(&Mat3x4::from_array(*matrix12));
    let pos = Vec3::new(
        f32::from_bits(quiet_snan_f32_bits(matrix12[9].to_bits())),
        f32::from_bits(quiet_snan_f32_bits(matrix12[10].to_bits())),
        f32::from_bits(quiet_snan_f32_bits(matrix12[11].to_bits())),
    );
    (pos, dir)
}

/// Projects `direction` onto the XY plane and divides by its `f64` length
/// without a zero-length guard (`MarineTask_DispatchUpdate_Impl`).
#[must_use]
pub fn normalize_planar_direction(direction: Vec3) -> Vec3 {
    let px = f64::from(direction.x);
    let py = f64::from(direction.y);
    let length = safe_sqrt((px * px + py * py) + 0.0_f64);
    Vec3::new(
        (px / length) as f32,
        (py / length) as f32,
        (0.0_f64 / length) as f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_angles_and_pending_quad() {
        // fov = 2.0 -> atan2(1.0, 1.0) * 2 == pi/2
        assert!((camera_horizontal_angle(2.0) - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!((camera_vertical_angle(2.0) - core::f64::consts::FRAC_PI_2).abs() < 1e-12);

        let inp = PendingQuadInput {
            active: false,
            elapsed: 1.0,
            far_clip: 1000.0,
            fov_h: 1.5,
            fov_w: 1.0,
            position: Vec3::new(10.0, 20.0, 50.0),
            direction: Vec3::new(0.0, 1.0, 0.0),
        };
        // Timer hits 0 -> invisible, but next_fade_timer is still written back
        let hidden = compute_pending_quad(0.5, &inp);
        assert!(!hidden.visible);
        assert_eq!(hidden.next_fade_timer, -0.5);

        // Active with timer 3.0 + elapsed 1.0 = 4.0 -> fade = 0.8
        let mut active_inp = inp;
        active_inp.active = true;
        let vis = compute_pending_quad(3.0, &active_inp);
        assert!(vis.visible);
        assert_eq!(vis.next_fade_timer, 4.0);
        assert_eq!(vis.normal, Vec3::AXIS_Z);
        // Top corners lifted by 250 * 0.8 = 200; bottom corners at -10
        assert!((vis.corners[0].z - 200.0).abs() < 1e-4);
        assert!((vis.corners[1].z - 200.0).abs() < 1e-4);
        assert!((vis.corners[2].z + 10.0).abs() < 1e-4);
        assert!((vis.corners[3].z + 10.0).abs() < 1e-4);
        // Symmetric X around position.x (10.0) with exact non-zero FOV span radius:
        // tan(atan2(0.75, 1)) * 1000 = 750, tan(atan2(0.5, 1)) * 1000 = 500 -> radius = sqrt(750^2 + 500^2)
        let expected_radius = (750.0_f64 * 750.0 + 500.0 * 500.0).sqrt() as f32;
        assert!((vis.corners[0].x + vis.corners[1].x - 20.0).abs() < 1e-3);
        assert!(((vis.corners[0].x - vis.corners[1].x).abs() - 2.0 * expected_radius).abs() < 1e-2);
        // center.y = 20 + 0.985 * 1000 = 1005; center.z ignores position.z (50) -> 0
        assert!((vis.corners[0].y - 1005.0).abs() < 1e-3);

        // Upper fade clamping (next_fade_timer = 7.0 > 5.0 -> ratio > 1.0 -> fade clamped to 1.0 -> lift = 250)
        let clamped = compute_pending_quad(6.0, &active_inp);
        assert!(clamped.visible);
        assert_eq!(clamped.next_fade_timer, 7.0);
        assert!((clamped.corners[0].z - 250.0).abs() < 1e-4);

        // NaN fade timer -> invisible, NaN written back
        let nan_res = compute_pending_quad(f32::NAN, &active_inp);
        assert!(!nan_res.visible);
        assert!(nan_res.next_fade_timer.is_nan());
    }

    #[test]
    fn activate_deactivate_and_axis_transform() {
        let a1 = task_activate(6, 0, 0, 123);
        assert_eq!(
            (a1.ready_flag, a1.active, a1.fade_timer_bits, a1.return_code),
            (0, 1, 0, 0)
        );
        let a2 = task_activate(6, 1, 0, 123);
        assert_eq!(a2.fade_timer_bits, PENDING_START_DELAY_BITS);
        let a3 = task_activate(5, 0, 1, 0x3f80_0000);
        assert_eq!(
            (a3.ready_flag, a3.active, a3.fade_timer_bits, a3.return_code),
            (1, 1, 0x3f80_0000, 1)
        );
        let a4 = task_activate(-2, 0, 2, 0x3f80_0000);
        assert_eq!(a4.fade_timer_bits, PENDING_START_DELAY_BITS);

        assert_eq!(task_deactivate(0, 1), (0, PENDING_START_DELAY_BITS));
        assert_eq!(task_deactivate(1, 1), (0, 0));
        assert_eq!(task_deactivate(0, 2), (0, 0));

        let mat = [
            1.0, 0.0, 0.0, //
            0.0, 3.0, 4.0, //
            0.0, 0.0, 1.0, //
            7.0, 8.0, 9.0,
        ];
        let (pos, dir) = transform_axis_y(&mat, Vec3::AXIS_Y);
        assert_eq!(pos, Vec3::new(7.0, 8.0, 9.0));
        assert_eq!(dir, Vec3::new(0.0, 3.0, 4.0));

        let planar = normalize_planar_direction(Vec3::new(3.0, 4.0, 99.0));
        assert!((planar.x - 0.6).abs() < 1e-6);
        assert!((planar.y - 0.8).abs() < 1e-6);
        assert_eq!(planar.z, 0.0);

        let zero = normalize_planar_direction(Vec3::new(0.0, 0.0, 5.0));
        assert!(zero.x.is_nan() && zero.y.is_nan() && zero.z.is_nan());
    }
}
