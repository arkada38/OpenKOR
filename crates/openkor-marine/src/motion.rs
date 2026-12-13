//! Marine wave motion response and exponential amplitude smoothing
//! (`MarineMesh_CreateMotionResponse`, `MarineTask_UpdateMotion`, `MarineTask_Frame`).

use openkor_math::{Vec3, safe_sqrt};

use crate::trig::MarineTrigTable;

const GRAVITY: f32 = 9.81_f32;
const FOAM_RANGE_MIN: f32 = 1.2_f32;
const FOAM_RANGE_MAX: f32 = 1.45_f32;
const MAX_WIND_SPEED: f32 = 12.0_f32;
const SMOOTH_ALPHA: f32 = 0.999_5_f32;
const RADIUS_FACTOR: f32 = 0.13_f32;
const ENERGY_TO_AMPLITUDE: f32 = 0.024_691_358_f32;
const MIN_AMPLITUDE: f32 = 0.3_f32;
const MAX_AMPLITUDE: f32 = 1.5_f32;
const DEFAULT_FAR_DIST: f32 = 3000.0_f32;
const MS_PER_SEC: f32 = 1000.0_f32;
const PERIOD_X_NUM: f32 = 1_000_000.0_f32;
const WAVE_LEN_X_SCALE: f32 = 5.0_f32;
const VEL_SCALE: f32 = -1000.0_f32;

/// Persistent wave motion-response state matching `MarineMotionResponse`
/// (excluding its unused/uninitialized `dw24` slot).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MotionResponseState {
    pub period_ms: f32,        // f4
    pub wave_energy: f32,      // f8
    pub angle: f32,            // f12 (overwritten to 0.0 by retail ResponseValues)
    pub speed: f32,            // f16
    pub far_dist: f32,         // f20
    pub amplitude: f32,        // f28 (current smoothed amplitude)
    pub target_amplitude: f32, // f32 (target amplitude)
}

/// Initial wave-grid parameters populated by `MarineMesh_CreateMotionResponse`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveGridMotionInit {
    pub cos_angle: f32,
    pub sin_angle: f32,
    pub amplitude: f32,
    pub period_x: f32,
    pub period_y: f32,
    pub wave_len_x: f32,
    pub wave_len_y: f32,
    pub vel_x: f32,
    pub vel_y: f32,
    pub far_dist: f32,
    pub pool_active: bool,
}

/// Returns `true` when untruncated `f64` wave amplitude lies within the retail
/// foam emission band `[1.2f, 1.45f]` (`false` for `NaN`).
#[inline]
#[must_use]
pub fn is_foam_range_active(value: f64) -> bool {
    value >= f64::from(FOAM_RANGE_MIN) && value <= f64::from(FOAM_RANGE_MAX)
}

fn apply_response_values(state: &mut MotionResponseState, length: f64, two_pi_scale: f32) {
    state.speed = if length > f64::from(MAX_WIND_SPEED) {
        MAX_WIND_SPEED
    } else {
        length as f32
    };
    let radius = f64::from(state.speed) / (f64::from(GRAVITY) * f64::from(RADIUS_FACTOR));
    let radius_f32 = radius as f32;
    let energy = (radius * radius) * f64::from(GRAVITY) / f64::from(two_pi_scale);
    state.wave_energy = energy as f32;
    let target = energy * f64::from(ENERGY_TO_AMPLITUDE) + f64::from(MIN_AMPLITUDE);
    state.amplitude = if target > f64::from(MAX_AMPLITUDE) {
        MAX_AMPLITUDE
    } else {
        target as f32
    };
    state.far_dist = DEFAULT_FAR_DIST;
    // Retail computes atan2(x, y) then unconditionally overwrites f12/dw12 with 0.
    state.angle = 0.0_f32;
    state.period_ms = (f64::from(radius_f32) * f64::from(MS_PER_SEC)) as f32;
}

/// Computes initial `MotionResponseState` and `MarineGrid` wave fields
/// (`MarineMesh_CreateMotionResponse`).
#[must_use]
pub fn create_motion_response(
    default_offset: Vec3,
    initial_wind: Vec3,
    two_pi_scale: f32,
    trig: &MarineTrigTable<'_>,
) -> (MotionResponseState, WaveGridMotionInit) {
    let mut state = MotionResponseState::default();
    let len0 = safe_sqrt(
        (f64::from(default_offset.x) * f64::from(default_offset.x)
            + f64::from(default_offset.y) * f64::from(default_offset.y))
            + f64::from(default_offset.z) * f64::from(default_offset.z),
    );
    apply_response_values(&mut state, len0, two_pi_scale);

    // Retail intentionally reads swapped trig tables: cosAngle = angle_sine(0.0), sinAngle = angle_cosine(0.0).
    let cos_angle = trig.angle_sine(0.0_f32) as f32;
    let sin_angle = trig.angle_cosine(0.0_f32) as f32;
    let previous = f64::from(state.amplitude);
    let two_pi = f64::from(two_pi_scale);
    let period_x = (f64::from(PERIOD_X_NUM) / two_pi) as f32;
    let period_y = (f64::from(state.period_ms) / two_pi) as f32;
    let wave_len_x = ((f64::from(state.wave_energy) * f64::from(WAVE_LEN_X_SCALE)) / two_pi) as f32;
    let wave_len_y = (f64::from(state.wave_energy) / two_pi) as f32;
    let vel_x = ((f64::from(wave_len_x) * f64::from(VEL_SCALE)) / f64::from(period_x)) as f32;
    let vel_y = ((f64::from(wave_len_y) * f64::from(VEL_SCALE)) / f64::from(period_y)) as f32;
    let far_dist = state.far_dist;

    // Pass 2 computes target_amplitude from initial_wind while keeping amplitude = previous.
    let len1 = safe_sqrt(
        (f64::from(initial_wind.z) * f64::from(initial_wind.z)
            + f64::from(initial_wind.y) * f64::from(initial_wind.y))
            + f64::from(initial_wind.x) * f64::from(initial_wind.x),
    );
    apply_response_values(&mut state, len1, two_pi_scale);
    state.target_amplitude = state.amplitude;
    state.amplitude = previous as f32;

    let init = WaveGridMotionInit {
        cos_angle,
        sin_angle,
        amplitude: previous as f32,
        period_x,
        period_y,
        wave_len_x,
        wave_len_y,
        vel_x,
        vel_y,
        far_dist,
        pool_active: is_foam_range_active(previous),
    };
    (state, init)
}

/// Updates target wave response from current wind/motion vector
/// (`MarineTask_UpdateMotion`).
///
/// Returns `(grid_amplitude, pool_active)`. Preserves the retail `(z*z + x*x) + y*y`
/// summation order and leaves `state.amplitude` at its previous value.
#[must_use]
pub fn update_motion_response(
    state: &mut MotionResponseState,
    wind: Vec3,
    two_pi_scale: f32,
) -> (f32, bool) {
    let previous = f64::from(state.amplitude);
    let length = safe_sqrt(
        (f64::from(wind.z) * f64::from(wind.z) + f64::from(wind.x) * f64::from(wind.x))
            + f64::from(wind.y) * f64::from(wind.y),
    );
    apply_response_values(state, length, two_pi_scale);
    state.target_amplitude = state.amplitude;
    state.amplitude = previous as f32;
    (previous as f32, is_foam_range_active(previous))
}

/// Advances exponential amplitude smoothing by one frame (`MarineTask_Frame`).
///
/// Evaluates `is_foam_range_active` on the untruncated `f64` value matching.
/// Returns `(new_amplitude, pool_active)`.
#[must_use]
pub fn step_motion_frame(state: &mut MotionResponseState) -> (f32, bool) {
    let alpha = f64::from(SMOOTH_ALPHA);
    let value =
        (1.0_f64 - alpha) * f64::from(state.target_amplitude) + alpha * f64::from(state.amplitude);
    state.amplitude = value as f32;
    (state.amplitude, is_foam_range_active(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MARINE_TWO_PI;
    use crate::trig::OwnedMarineTrigTable;

    #[test]
    fn foam_range_edges_and_nan() {
        assert!(!is_foam_range_active(1.1999));
        assert!(is_foam_range_active(f64::from(FOAM_RANGE_MIN)));
        assert!(is_foam_range_active(1.3));
        assert!(is_foam_range_active(f64::from(FOAM_RANGE_MAX)));
        assert!(!is_foam_range_active(1.4501));
        assert!(!is_foam_range_active(f64::NAN));
    }

    #[test]
    fn create_update_and_smooth_motion_response() {
        let owned = OwnedMarineTrigTable::build_default();
        let trig = owned.as_ref();
        let (mut state, init) = create_motion_response(
            Vec3::new(0.0, 6.5, 0.0),
            Vec3::new(6.5, 0.0, 0.0),
            MARINE_TWO_PI,
            &trig,
        );
        // Swapped trig tables at 0.0 -> cos_angle == 1.0, sin_angle == 0.0
        assert_eq!(init.cos_angle, 1.0);
        assert_eq!(init.sin_angle, 0.0);
        assert_eq!(init.far_dist, 3000.0);
        assert_eq!(state.angle, 0.0);
        assert_eq!(state.speed, 6.5);
        assert!(init.amplitude > 1.2 && init.amplitude < 1.45);
        assert!(init.pool_active);
        assert_eq!(state.amplitude, init.amplitude);
        assert_eq!(state.target_amplitude, init.amplitude);
        assert!(init.vel_x < 0.0 && init.vel_y < 0.0);

        // High wind speed (> 12.0) clamps speed to 12.0 and target_amplitude to 1.5
        let prev_amp = state.amplitude;
        let (amp_after, _) =
            update_motion_response(&mut state, Vec3::new(50.0, 0.0, 0.0), MARINE_TWO_PI);
        assert_eq!(state.speed, 12.0);
        assert_eq!(state.target_amplitude, 1.5);
        assert_eq!(state.amplitude, prev_amp);
        assert_eq!(amp_after, prev_amp);

        // Exponential smoothing nudges amplitude toward 1.5
        let (stepped, _) = step_motion_frame(&mut state);
        assert!(stepped > prev_amp && stepped < 1.5);
    }

    #[test]
    fn step_motion_frame_checks_untruncated_f64_foam_band() {
        // Untruncated f64 falls strictly below 1.2_f32 (foam OFF), even though
        // rounding to f32 lands back on 1.2_f32 (which would be foam ON).
        let mut state = MotionResponseState {
            amplitude: FOAM_RANGE_MIN,
            target_amplitude: 1.1999_f32,
            ..MotionResponseState::default()
        };
        let (rounded, active) = step_motion_frame(&mut state);
        assert_eq!(rounded, FOAM_RANGE_MIN);
        assert!(!active);
    }
}
