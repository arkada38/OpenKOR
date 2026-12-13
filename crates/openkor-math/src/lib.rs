#![forbid(unsafe_code)]

//! Pure-Rust, zero-dependency 3D linear algebra and scalar math for `OpenKOR`.
//!
//! Replaces legacy VC6/x87 FPU wrappers and C++ `vecmath.cpp` with standard
//! IEEE-754 `f32`/`f64` math while preserving retail `World_MathErr` domain
//! clamping (`safe_sqrt`, `safe_acos`) and row-vector 3×4 matrix conventions.

mod dvec3;
mod mat3x4;
mod plane;
mod vec3;

pub use dvec3::DVec3;
pub use mat3x4::Mat3x4;
pub use plane::{Plane, PlaneIntersection};
pub use vec3::Vec3;

/// Returns `true` when `a < b` or either operand is unordered (`NaN`), matching
/// legacy `!(a >= b)` float guards without triggering partial-order lints.
#[inline]
#[must_use]
pub fn lt_or_unordered<T: PartialOrd>(a: T, b: T) -> bool {
    a.partial_cmp(&b).is_none_or(|o| o.is_lt())
}

/// Returns `true` when `a <= b` or either operand is unordered (`NaN`), matching
/// legacy `!(a > b)` float guards without triggering partial-order lints.
#[inline]
#[must_use]
pub fn le_or_unordered<T: PartialOrd>(a: T, b: T) -> bool {
    a.partial_cmp(&b).is_none_or(|o| o.is_le())
}

/// Returns `true` when `a > b` or either operand is unordered (`NaN`), matching
/// legacy `!(a <= b)` float guards without triggering partial-order lints.
#[inline]
#[must_use]
pub fn gt_or_unordered<T: PartialOrd>(a: T, b: T) -> bool {
    a.partial_cmp(&b).is_none_or(|o| o.is_gt())
}

/// Returns `true` when `a >= b` or either operand is unordered (`NaN`), matching
/// legacy `!(a < b)` float guards without triggering partial-order lints.
#[inline]
#[must_use]
pub fn ge_or_unordered<T: PartialOrd>(a: T, b: T) -> bool {
    a.partial_cmp(&b).is_none_or(|o| o.is_ge())
}

/// Returns `true` when `a == b` or either operand is unordered (`NaN`), matching
/// legacy `x87_eq`.
#[inline]
#[must_use]
pub fn eq_or_unordered<T: PartialOrd>(a: T, b: T) -> bool {
    a.partial_cmp(&b).is_none_or(|o| o.is_eq())
}

/// Exact constant returned by retail `World_MathErr` for
/// `acos(x)` when `x` lies in `(-1.01, -1.0)`.
pub const WORLD_MATHERR_PI: f64 = f64::from_bits(0x4009_21fb_4d12_d84a);

/// Square root matching retail `World_MathErr` domain clamping.
///
/// Negative finite inputs and `-inf` clamp to `+0.0`, whereas `-0.0` preserves
/// its negative sign bit (`0x8000_0000_0000_0000`) and `NaN` propagates.
#[must_use]
pub fn safe_sqrt(x: f64) -> f64 {
    let bits = x.to_bits();
    if bits > 0x8000_0000_0000_0000 && bits <= 0xfff0_0000_0000_0000 {
        return 0.0;
    }
    x.sqrt()
}

/// Arccosine matching retail `World_MathErr` domain clamping.
///
/// Slight floating-point overshoots in `(-1.01, -1.0)` return
/// [`WORLD_MATHERR_PI`] and overshoots in `(1.0, 1.01)` return `0.0`.
/// Values at or outside `[-1.01, 1.01]` and `NaN` propagate `NaN`.
#[must_use]
pub fn safe_acos(x: f64) -> f64 {
    let bits = x.to_bits();
    if bits > 0xbff0_0000_0000_0000 && bits < 0xbff0_28f5_c28f_5c29 {
        return WORLD_MATHERR_PI;
    }
    if bits > 0x3ff0_0000_0000_0000 && bits < 0x3ff0_28f5_c28f_5c29 {
        return 0.0;
    }
    x.acos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12
    }

    #[test]
    fn safe_sqrt_standard_and_clamped_cases() {
        assert!(approx_eq(safe_sqrt(9.0), 3.0));
        assert!(approx_eq(safe_sqrt(2.0), core::f64::consts::SQRT_2));
        assert_eq!(safe_sqrt(0.0).to_bits(), 0x0000_0000_0000_0000);
        assert_eq!(safe_sqrt(-0.0).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(safe_sqrt(-1e-7).to_bits(), 0x0000_0000_0000_0000);
        assert_eq!(safe_sqrt(-1.0).to_bits(), 0x0000_0000_0000_0000);
        assert_eq!(
            safe_sqrt(f64::NEG_INFINITY).to_bits(),
            0x0000_0000_0000_0000
        );
        assert!(safe_sqrt(f64::NAN).is_nan());
        assert!(safe_sqrt(-f64::NAN).is_nan());
    }

    #[test]
    fn safe_acos_standard_and_clamped_cases() {
        assert!(approx_eq(safe_acos(1.0), 0.0));
        assert!(approx_eq(safe_acos(-1.0), core::f64::consts::PI));
        assert!(approx_eq(safe_acos(0.0), core::f64::consts::FRAC_PI_2));
        assert_eq!(safe_acos(1.000_000_1), 0.0);
        assert_eq!(safe_acos(1.009_999_9), 0.0);
        assert_eq!(safe_acos(-1.000_000_1).to_bits(), 0x4009_21fb_4d12_d84a);
        assert_eq!(safe_acos(-1.009_999_9).to_bits(), 0x4009_21fb_4d12_d84a);
        assert!(safe_acos(1.01).is_nan());
        assert!(safe_acos(-1.01).is_nan());
        assert!(safe_acos(1.02).is_nan());
        assert!(safe_acos(f64::NAN).is_nan());
        assert!(safe_acos(-f64::NAN).is_nan());
    }
}
