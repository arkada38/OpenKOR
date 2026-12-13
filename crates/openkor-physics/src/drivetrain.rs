//! Engine torque curve, gearbox ratios, driving resistance, and gear selection.

use openkor_math::safe_sqrt;

use crate::{eq_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered};

/// Number of gear-ratio slots stored per vehicle type record.
pub const GEAR_SLOT_COUNT: usize = 15;

// Retail constants as encoded in the original drivetrain tables.
#[allow(clippy::approx_constant)]
const TWO_PI: f64 = 6.283_185_2;
#[allow(clippy::approx_constant)]
const HALF_PI: f64 = 1.570_796_3;

/// Engine, gearbox, and resistance parameters extracted from a vehicle type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrivetrainSpec {
    pub wheel_radius: f32,
    pub fuel_coeff_12: f32,
    pub fuel_coeff_16: f32,
    pub gear_count: i32,
    pub roll_speed_factor: f32,
    pub air_drag: f32,
    pub max_torque: f32,
    pub engine_brake: f32,
    pub final_drive: f32,
    pub gear_ratio: [f32; GEAR_SLOT_COUNT],
    pub torque_rpm: f32,
}

/// Result of [`top_speed_in_gear`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopSpeedResult {
    pub speed: f32,
    pub rpm: f32,
}

/// Result of [`best_gear`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BestGearResult {
    pub speed: f32,
    pub gear: i32,
    pub rpm: f32,
}

/// Result of [`cruise_gear`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CruiseGearResult {
    pub speed: f32,
    pub gear: i32,
    pub rpm: f32,
    pub throttle: f32,
    /// `false` when the entry gear validation failed (caller leaves `*gear` untouched).
    pub entry_valid: bool,
}

/// Result of [`top_speed_ratio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeedRatioResult {
    pub ratio: f64,
    pub speed: f32,
    pub gear: i32,
    pub rpm: f32,
    /// `None` when `speed <= 0.0` (caller leaves `*inverse` untouched and skips gear decrement).
    pub inverse: Option<f32>,
}

/// Result of [`cruise_ratio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CruiseRatioResult {
    pub ratio: f64,
    pub speed: f32,
    pub gear: i32,
    pub rpm: f32,
    pub throttle: f32,
    /// `false` when [`cruise_gear`] failed entry validation (caller leaves `*gear` untouched).
    pub entry_valid: bool,
    /// `None` when `speed <= 0.0` (caller leaves `*inverse` untouched and skips gear decrement).
    pub inverse: Option<f32>,
}

/// Speed-dependent rolling resistance factor: `s / (s + 20) * (s + 6) / (2*(s + 3)) * k`.
#[must_use]
pub fn rolling_factor(speed: f32, k: f32) -> f64 {
    let s = f64::from(speed);
    s / (20.0 + s) * (s + 6.0) / ((s + 3.0) + (s + 3.0)) * f64::from(k)
}

/// Engine braking torque at `rpm` (`-(rpm * k) - safe_sqrt(d) * (rpm * c)`).
#[must_use]
pub fn engine_brake(rpm: f32, k: f32, c: f32, d: f32) -> f64 {
    let r = f64::from(rpm);
    -(r * f64::from(k)) - safe_sqrt(f64::from(d)) * (r * f64::from(c))
}

/// Bell-shaped engine torque curve peaking around `torque_rpm`.
#[must_use]
pub fn engine_torque(mut rpm: f32, torque_rpm: f32, max_torque: f32, scale: f32) -> f64 {
    let peak = f64::from(torque_rpm);
    let min_rpm = peak * 0.1;
    if lt_or_unordered(f64::from(rpm), min_rpm) {
        rpm = min_rpm as f32;
    }
    let d = (f64::from(rpm) - peak).abs();
    let mut torque =
        ((-(d / peak).powf(4.0)).exp() * (f64::from(max_torque) / f64::from(scale))) as f32;
    if lt_or_unordered(f64::from(rpm), peak) {
        torque = (safe_sqrt((f64::from(rpm) / peak * HALF_PI).sin()) * f64::from(torque)) as f32;
    }
    let mut f = 1.0_f64;
    if lt_or_unordered(f64::from(rpm), peak) {
        f = (f64::from(rpm) / peak).powf(0.2);
    }
    f * f64::from(torque)
}

/// Linearly interpolates between `idle` (throttle 0) and `full` (throttle 1),
/// clamping `throttle` to `[0, 1]` with `NaN` clamping to `0`.
#[must_use]
pub fn throttle_torque(full: f32, idle: f32, throttle: f32) -> f64 {
    let t = if lt_or_unordered(throttle, 0.0_f32) {
        0.0_f64
    } else if throttle > 1.0_f32 {
        1.0_f64
    } else {
        f64::from(throttle)
    };
    (1.0 - t) * f64::from(idle) + t * f64::from(full)
}

/// Converts engine `torque` in `gear` into tractive force at the wheels.
/// Returns `0.0` if `gear` is outside `0..15`.
#[must_use]
pub fn wheel_force(spec: &DrivetrainSpec, torque: f32, gear: i32) -> f64 {
    let Some(&ratio) = usize::try_from(gear)
        .ok()
        .and_then(|idx| spec.gear_ratio.get(idx))
    else {
        return 0.0;
    };
    f64::from(ratio) * f64::from(spec.final_drive) * f64::from(torque)
        / f64::from(spec.wheel_radius)
}

/// Combined load-dependent rolling resistance and aerodynamic drag at `speed`.
#[must_use]
pub fn resistance(spec: &DrivetrainSpec, speed: f32, load: f32) -> f64 {
    let rolling = rolling_factor(speed, 0.1_f32) * f64::from(load) * 10.0;
    let mut v = f64::from(speed) * f64::from(spec.roll_speed_factor) * 0.033;
    // Match C++ `if (!(v <= 1.0)) v = 1.0f;` (clamps NaN to 1.0).
    if gt_or_unordered(v, 1.0) {
        v = 1.0;
    }
    f64::from(speed) * f64::from(spec.air_drag) * f64::from(speed) + (v + 1.0) * rolling
}

/// Sweeps engine speed from `0.5 * torque_rpm` to `3.0 * torque_rpm` in steps
/// of `0.1 * torque_rpm` while wheel force beats resistance.
#[must_use]
pub fn top_speed_in_gear(spec: &DrivetrainSpec, gear: i32, load: f32) -> TopSpeedResult {
    let Some(&ratio) = usize::try_from(gear)
        .ok()
        .and_then(|idx| spec.gear_ratio.get(idx))
    else {
        return TopSpeedResult {
            speed: 0.0,
            rpm: 0.0,
        };
    };
    if eq_or_unordered(ratio, 0.0_f32) || eq_or_unordered(spec.final_drive, 0.0_f32) {
        return TopSpeedResult {
            speed: 0.0,
            rpm: 0.0,
        };
    }
    let peak = spec.torque_rpm;
    // Guard against non-finite or non-positive `torque_rpm` (prevents hangs and negative RPM).
    if !peak.is_finite() || peak <= 0.0 {
        return TopSpeedResult {
            speed: 0.0,
            rpm: 0.0,
        };
    }
    let peak_d = f64::from(peak);
    let mut best = 0.0_f32;
    let speed_per_rpm = (f64::from(spec.wheel_radius) * TWO_PI
        / (f64::from(spec.final_drive) * f64::from(ratio)).abs()) as f32;
    let mut w = (peak_d * 0.5) as f32;
    let w_max = (peak_d * 3.0) as f32;
    if lt_or_unordered(w, w_max) {
        loop {
            let speed = (f64::from(w) * f64::from(speed_per_rpm)) as f32;
            let res = resistance(spec, speed, load) as f32;
            let torque = engine_torque(w, peak, spec.max_torque, 1.0_f32) as f32;
            if f64::from(res) > wheel_force(spec, torque, gear).abs() {
                break;
            }
            if speed > best {
                best = speed;
            }
            let next = peak_d * 0.1 + f64::from(w);
            let next_f32 = next as f32;
            // Guard against subnormal `peak` where `f32` rounding stops advancing.
            if next_f32 == w {
                break;
            }
            w = next_f32;
            if !lt_or_unordered(next, f64::from(w_max)) {
                break;
            }
        }
    }
    if peak_d * 0.6 > f64::from(w) {
        return TopSpeedResult {
            speed: 0.0,
            rpm: 0.0,
        };
    }
    TopSpeedResult {
        speed: best,
        rpm: w,
    }
}

/// Finds the forward gear (`2..=gear_count`) achieving the highest top speed.
#[must_use]
pub fn best_gear(spec: &DrivetrainSpec, load: f32) -> BestGearResult {
    let mut best = 0.0_f32;
    let mut best_rpm = 0.0_f32;
    let mut best_gear = 0_i32;
    let max_gear = spec.gear_count.min((GEAR_SLOT_COUNT - 1) as i32);
    let mut g = 2_i32;
    while g <= max_gear {
        let res = top_speed_in_gear(spec, g, load);
        if res.speed > best {
            best_gear = g;
            best = res.speed;
            best_rpm = res.rpm;
        }
        g += 1;
    }
    BestGearResult {
        speed: best,
        gear: best_gear,
        rpm: best_rpm,
    }
}

/// Scans downward from `gear_count` to gear `3` for the first gear and lowest
/// throttle (steps of `0.05`) whose wheel force beats resistance at `torque_rpm`.
#[must_use]
pub fn cruise_gear(spec: &DrivetrainSpec, load: f32, initial_gear: i32) -> CruiseGearResult {
    let valid_entry = usize::try_from(initial_gear)
        .ok()
        .and_then(|idx| spec.gear_ratio.get(idx))
        .is_some_and(|&r| {
            !eq_or_unordered(r, 0.0_f32) && !eq_or_unordered(spec.final_drive, 0.0_f32)
        });
    if !valid_entry {
        return CruiseGearResult {
            speed: 0.0,
            gear: initial_gear,
            rpm: 0.0,
            throttle: 0.0,
            entry_valid: false,
        };
    }
    let peak = spec.torque_rpm;
    let mut n = spec.gear_count.min((GEAR_SLOT_COUNT - 1) as i32);
    while n > 2 {
        let ratio = spec.gear_ratio[n as usize];
        let speed = (f64::from(spec.wheel_radius) * TWO_PI
            / (f64::from(ratio) * f64::from(spec.final_drive)).abs()
            * f64::from(peak)) as f32;
        let res = resistance(spec, speed, load) as f32;
        let idle = engine_brake(peak, spec.engine_brake, 0.0, 0.0) as f32;
        let mut t = 0.0_f32;
        loop {
            let torque = throttle_torque(spec.max_torque, idle, t) as f32;
            if lt_or_unordered(f64::from(res), wheel_force(spec, torque, n).abs()) {
                return CruiseGearResult {
                    speed,
                    gear: n,
                    rpm: peak,
                    throttle: t,
                    entry_valid: true,
                };
            }
            let next = f64::from(t) + 0.05;
            t = next as f32;
            if next >= 1.0 {
                break;
            }
        }
        n -= 1;
    }
    CruiseGearResult {
        speed: 0.0,
        gear: 0,
        rpm: 0.0,
        throttle: 0.0,
        entry_valid: true,
    }
}

/// Computes top-speed fuel/efficiency ratio via [`best_gear`] and `fuel_coeff_12`/`fuel_coeff_16`.
#[must_use]
pub fn top_speed_ratio(spec: &DrivetrainSpec, load: f32) -> SpeedRatioResult {
    let bg = best_gear(spec, load);
    let v = f64::from(bg.speed);
    if le_or_unordered(v, 0.0) {
        return SpeedRatioResult {
            ratio: 0.0,
            speed: bg.speed,
            gear: bg.gear,
            rpm: bg.rpm,
            inverse: None,
        };
    }
    let m12 = f64::from(spec.fuel_coeff_12);
    let m16 = f64::from(spec.fuel_coeff_16);
    let q =
        m12 / (v * m16 * f64::from(0.001_f32) / (f64::from(bg.rpm) / f64::from(spec.torque_rpm)));
    SpeedRatioResult {
        ratio: q,
        speed: bg.speed,
        gear: bg.gear - 1,
        rpm: bg.rpm,
        inverse: Some((m12 / q) as f32),
    }
}

/// Computes cruising fuel/efficiency ratio via [`cruise_gear`] scaled by throttle.
#[must_use]
pub fn cruise_ratio(spec: &DrivetrainSpec, load: f32, initial_gear: i32) -> CruiseRatioResult {
    let cg = cruise_gear(spec, load, initial_gear);
    let v = f64::from(cg.speed);
    if le_or_unordered(v, 0.0) {
        return CruiseRatioResult {
            ratio: 0.0,
            speed: cg.speed,
            gear: cg.gear,
            rpm: cg.rpm,
            throttle: cg.throttle,
            entry_valid: cg.entry_valid,
            inverse: None,
        };
    }
    let m12 = f64::from(spec.fuel_coeff_12);
    let m16 = f64::from(spec.fuel_coeff_16);
    let scaled = f64::from(cg.throttle) * m12;
    let q = scaled
        / (v * m16 * f64::from(0.001_f32) / (f64::from(cg.rpm) / f64::from(spec.torque_rpm)));
    CruiseRatioResult {
        ratio: q,
        speed: cg.speed,
        gear: cg.gear - 1,
        rpm: cg.rpm,
        throttle: cg.throttle,
        entry_valid: cg.entry_valid,
        inverse: Some((m12 / q) as f32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_truck_spec() -> DrivetrainSpec {
        let mut gear_ratio = [0.0_f32; GEAR_SLOT_COUNT];
        gear_ratio[0] = -4.2;
        gear_ratio[1] = 0.0;
        gear_ratio[2] = 5.4;
        gear_ratio[3] = 3.6;
        gear_ratio[4] = 2.4;
        gear_ratio[5] = 1.6;
        gear_ratio[6] = 1.1;
        gear_ratio[7] = 0.82;
        DrivetrainSpec {
            wheel_radius: 0.52,
            fuel_coeff_12: 320.0,
            fuel_coeff_16: 0.42,
            gear_count: 7,
            roll_speed_factor: 1.25,
            air_drag: 2.8,
            max_torque: 1650.0,
            engine_brake: 2.4,
            final_drive: 4.1,
            gear_ratio,
            torque_rpm: 28.0,
        }
    }

    #[test]
    fn scalar_curves_and_safe_sqrt_domains() {
        let rf = rolling_factor(20.0, 0.1);
        assert!((rf - (20.0 / 40.0 * 26.0 / 46.0 * f64::from(0.1_f32))).abs() < 1e-12);

        // Negative `d` clamps via safe_sqrt to 0.0 instead of returning NaN.
        let eb_neg = engine_brake(25.0, 1.5, 0.8, -4.0);
        assert!((eb_neg - (-37.5)).abs() < 1e-12);
        let eb_pos = engine_brake(25.0, 1.5, 0.8, 9.0);
        let expected_eb_pos = -(25.0 * 1.5) - 3.0 * (25.0 * f64::from(0.8_f32));
        assert!((eb_pos - expected_eb_pos).abs() < 1e-12);

        // Peak torque equals max_torque / scale; below 0.1*peak clamps to 0.1*peak.
        let at_peak = engine_torque(28.0, 28.0, 1650.0, 1.0);
        assert!((at_peak - 1650.0).abs() < 1e-6);
        let below_min = engine_torque(0.1, 28.0, 1650.0, 1.0);
        let at_min = engine_torque(2.8, 28.0, 1650.0, 1.0);
        assert_eq!(below_min.to_bits(), at_min.to_bits());
        let nan_rpm = engine_torque(f32::NAN, 28.0, 1650.0, 1.0);
        assert_eq!(nan_rpm.to_bits(), at_min.to_bits());

        // Throttle clamp including NaN -> 0.0.
        assert_eq!(throttle_torque(1000.0, -50.0, -0.5), -50.0);
        assert_eq!(throttle_torque(1000.0, -50.0, f32::NAN), -50.0);
        assert_eq!(throttle_torque(1000.0, -50.0, 1.5), 1000.0);
        assert!((throttle_torque(1000.0, -50.0, 0.5) - 475.0).abs() < 1e-9);
    }

    #[test]
    fn top_speed_best_cruise_and_ratios() {
        let spec = sample_truck_spec();
        let g7 = top_speed_in_gear(&spec, 7, 12000.0);
        assert!(g7.speed > 20.0 && g7.rpm >= spec.torque_rpm * 0.6);

        let bg = best_gear(&spec, 12000.0);
        assert!((2..=spec.gear_count).contains(&bg.gear));
        assert!(bg.speed >= g7.speed);

        let cg = cruise_gear(&spec, 12000.0, 2);
        assert!(cg.entry_valid);
        assert!((3..=spec.gear_count).contains(&cg.gear));
        assert_eq!(cg.rpm, spec.torque_rpm);
        assert!((0.0..1.0).contains(&cg.throttle));
        assert!(cg.speed > 0.0);

        let tsr = top_speed_ratio(&spec, 12000.0);
        assert_eq!(tsr.gear, bg.gear - 1);
        assert_eq!(tsr.speed, bg.speed);
        let inv = tsr.inverse.expect("positive speed produces inverse");
        assert!((f64::from(inv) - f64::from(spec.fuel_coeff_12) / tsr.ratio).abs() < 1e-4);

        let cr = cruise_ratio(&spec, 12000.0, 2);
        assert!(cr.entry_valid);
        assert_eq!(cr.gear, cg.gear - 1);
        assert!(cr.inverse.is_some());
    }

    #[test]
    fn edge_cases_oob_nan_and_untouched_outputs() {
        let mut spec = sample_truck_spec();
        assert_eq!(wheel_force(&spec, 500.0, -1), 0.0);
        assert_eq!(wheel_force(&spec, 500.0, 15), 0.0);

        // Out-of-range gearCount is safely clamped without panic.
        spec.gear_count = 30;
        let _ = best_gear(&spec, 10000.0);

        // Failed entry validation leaves `gear` untouched and sets `entry_valid = false`.
        let bad_entry = cruise_gear(&spec, 10000.0, 1); // gearRatio[1] == 0.0
        assert!(!bad_entry.entry_valid);
        assert_eq!(bad_entry.gear, 1);
        assert_eq!(bad_entry.speed, 0.0);
        assert_eq!(bad_entry.rpm, 0.0);
        assert_eq!(bad_entry.throttle, 0.0);

        // Failed entry validation in cruise_ratio also leaves inverse = None and gear untouched.
        let bad_cr = cruise_ratio(&spec, 10000.0, 1);
        assert!(!bad_cr.entry_valid);
        assert_eq!(bad_cr.gear, 1);
        assert_eq!(bad_cr.ratio, 0.0);
        assert!(bad_cr.inverse.is_none());

        // Valid entry but impossible load -> search fails, gear resets to 0, inverse stays None.
        let impossible = cruise_ratio(&sample_truck_spec(), 1e12, 2);
        assert!(impossible.entry_valid);
        assert_eq!(impossible.gear, 0);
        assert_eq!(impossible.speed, 0.0);
        assert!(impossible.inverse.is_none());

        // Non-finite, non-positive, and subnormal torque_rpm terminate cleanly without hanging.
        for bad_rpm in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -10.0] {
            let mut bad_spec = sample_truck_spec();
            bad_spec.torque_rpm = bad_rpm;
            let res = top_speed_in_gear(&bad_spec, 4, 10000.0);
            assert_eq!(res.speed, 0.0);
            assert_eq!(res.rpm, 0.0);
        }
        let mut subnormal_spec = sample_truck_spec();
        subnormal_spec.torque_rpm = f32::from_bits(3);
        let sub_res = top_speed_in_gear(&subnormal_spec, 4, 0.0);
        assert!(sub_res.speed.is_finite());

        // Zero final_drive produces speed 0, inverse None, and un-decremented gear 0.
        let mut zero_fd = sample_truck_spec();
        zero_fd.final_drive = 0.0;
        let zero_tsr = top_speed_ratio(&zero_fd, 10000.0);
        assert_eq!(zero_tsr.ratio, 0.0);
        assert_eq!(zero_tsr.gear, 0);
        assert!(zero_tsr.inverse.is_none());

        // NaN roll_speed_factor clamps `v` to 1.0 matching C++ `!(v <= 1.0)`.
        let mut nan_roll = sample_truck_spec();
        nan_roll.roll_speed_factor = f32::NAN;
        let r_nan = resistance(&nan_roll, 15.0, 5000.0);
        let expected_rolling = rolling_factor(15.0, 0.1_f32) * 5000.0 * 10.0;
        let expected = 15.0 * f64::from(nan_roll.air_drag) * 15.0 + 2.0 * expected_rolling;
        assert!((r_nan - expected).abs() < 1e-9);
    }
}
