use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{Mat3x4, lt_or_unordered, safe_acos, safe_sqrt};

// Exact retail `Vec3_ToAngles` pole and hemisphere-wrap constants.
#[allow(clippy::approx_constant)]
const TO_ANGLES_PI: f64 = 3.141_592_6;
#[allow(clippy::approx_constant)]
const TO_ANGLES_TAU: f64 = 6.283_185_2;

/// Single-precision 3D vector using `f64` accumulation for dot, cross, length,
/// and matrix transforms to match engine numerical behavior.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const AXIS_X: Self = Self::new(1.0, 0.0, 0.0);
    pub const AXIS_Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const AXIS_Z: Self = Self::new(0.0, 0.0, 1.0);

    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Squared Euclidean length accumulated in `f64`.
    #[must_use]
    pub fn length_sq(self) -> f64 {
        let x = f64::from(self.x);
        let y = f64::from(self.y);
        let z = f64::from(self.z);
        x * x + y * y + z * z
    }

    /// Euclidean length accumulated in `f64` with `World_MathErr` clamping.
    #[must_use]
    pub fn length(self) -> f64 {
        safe_sqrt(self.length_sq())
    }

    /// Returns a unit vector, or [`Vec3::ZERO`] if the `f32` length is `< 1e-5`
    /// or `NaN`.
    #[must_use]
    pub fn normalized(self) -> Self {
        let len = self.length() as f32;
        if lt_or_unordered(f64::from(len), 1e-5) {
            return Self::ZERO;
        }
        let len = f64::from(len);
        Self {
            x: (f64::from(self.x) / len) as f32,
            y: (f64::from(self.y) / len) as f32,
            z: (f64::from(self.z) / len) as f32,
        }
    }

    /// Normalizes `self` in place using `f64` length; leaves `self` unchanged
    /// if the length is `< 1e-5` or `NaN`.
    pub fn normalize_in_place(&mut self) {
        let len = self.length();
        if lt_or_unordered(len, 1e-5) {
            return;
        }
        self.x = (f64::from(self.x) / len) as f32;
        self.y = (f64::from(self.y) / len) as f32;
        self.z = (f64::from(self.z) / len) as f32;
    }

    /// Returns `true` when `|self - other| < 1e-5` (or unordered/NaN, matching
    /// legacy `!(fabs(len) >= 1e-5)`).
    #[must_use]
    pub fn nearly_equal(self, other: Self) -> bool {
        let d = self - other;
        lt_or_unordered(d.length().abs(), 1e-5)
    }

    /// Dot product accumulated in `f64`.
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        (f64::from(self.z) * f64::from(other.z) + f64::from(self.y) * f64::from(other.y))
            + f64::from(self.x) * f64::from(other.x)
    }

    /// Cross product accumulated in `f64`.
    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: (f64::from(other.z) * f64::from(self.y) - f64::from(self.z) * f64::from(other.y))
                as f32,
            y: (f64::from(self.z) * f64::from(other.x) - f64::from(other.z) * f64::from(self.x))
                as f32,
            z: (f64::from(other.y) * f64::from(self.x) - f64::from(other.x) * f64::from(self.y))
                as f32,
        }
    }

    /// Scales each component by `s` in `f64`.
    #[must_use]
    pub fn scale(self, s: f32) -> Self {
        let s = f64::from(s);
        Self {
            x: (s * f64::from(self.x)) as f32,
            y: (s * f64::from(self.y)) as f32,
            z: (s * f64::from(self.z)) as f32,
        }
    }

    /// Component-wise multiplication accumulated in `f64`.
    #[must_use]
    pub fn mul_components(self, other: Self) -> Self {
        Self {
            x: (f64::from(self.x) * f64::from(other.x)) as f32,
            y: (f64::from(self.y) * f64::from(other.y)) as f32,
            z: (f64::from(self.z) * f64::from(other.z)) as f32,
        }
    }

    /// Component-wise division accumulated in `f64`.
    #[must_use]
    pub fn div_components(self, other: Self) -> Self {
        Self {
            x: (f64::from(self.x) / f64::from(other.x)) as f32,
            y: (f64::from(self.y) / f64::from(other.y)) as f32,
            z: (f64::from(self.z) / f64::from(other.z)) as f32,
        }
    }

    /// Converts direction to spherical `(azimuth, polar)` angles in radians:
    /// `polar` from `+Z` in `[0, π]`, `azimuth` around `+Z` from `+X` in `[0, 2π]`.
    #[must_use]
    pub fn to_angles(self) -> (f32, f32) {
        let mut v = self.normalized();
        if f64::from(v.z) > 1.0 {
            v.z = 1.0;
        }
        if lt_or_unordered(f64::from(v.z), -1.0) {
            v.z = -1.0;
        }
        let polar = safe_acos(f64::from(v.z)) as f32;
        let mut azimuth = if lt_or_unordered(f64::from(polar), 0.001)
            || lt_or_unordered(TO_ANGLES_PI - f64::from(polar), 0.001)
        {
            0.0_f32
        } else {
            let c = f64::from(v.x) / f64::from(polar).sin();
            let mut q = c as f32;
            if c > 1.0 {
                q = 1.0;
            }
            if lt_or_unordered(f64::from(q), -1.0) {
                q = -1.0;
            }
            safe_acos(f64::from(q)) as f32
        };
        if lt_or_unordered(f64::from(v.y), 0.0) {
            azimuth = (TO_ANGLES_TAU - f64::from(azimuth)) as f32;
        }
        (azimuth, polar)
    }

    /// Transforms a 3D point by row-vector multiplication `v * m` including
    /// row 3 translation.
    #[must_use]
    pub fn transform_point(self, m: &Mat3x4) -> Self {
        let a = &m.m;
        let x = f64::from(self.x);
        let y = f64::from(self.y);
        let z = f64::from(self.z);
        let nx =
            ((f64::from(a[6]) * z + f64::from(a[3]) * y) + f64::from(a[0]) * x) + f64::from(a[9]);
        let ny =
            ((f64::from(a[7]) * z + f64::from(a[4]) * y) + f64::from(a[1]) * x) + f64::from(a[10]);
        let nz =
            ((f64::from(a[8]) * z + f64::from(a[5]) * y) + f64::from(a[2]) * x) + f64::from(a[11]);
        Self::new(nx as f32, ny as f32, nz as f32)
    }

    /// Transforms a 3D direction vector by the upper 3×3 block of `m` (ignoring
    /// translation).
    #[must_use]
    pub fn transform_dir(self, m: &Mat3x4) -> Self {
        let a = &m.m;
        let x = f64::from(self.x);
        let y = f64::from(self.y);
        let z = f64::from(self.z);
        let nx = (f64::from(a[6]) * z + f64::from(a[3]) * y) + f64::from(a[0]) * x;
        let ny = (f64::from(a[7]) * z + f64::from(a[4]) * y) + f64::from(a[1]) * x;
        let nz = (f64::from(a[8]) * z + f64::from(a[5]) * y) + f64::from(a[2]) * x;
        Self::new(nx as f32, ny as f32, nz as f32)
    }

    /// Decodes a `Vec3` from 12 little-endian bytes (`x`, `y`, `z`).
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 12]) -> Self {
        let x = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let y = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let z = f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        Self { x, y, z }
    }

    /// Encodes `self` into 12 little-endian bytes (`x`, `y`, `z`).
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 12] {
        let mut out = [0u8; 12];
        out[0..4].copy_from_slice(&self.x.to_le_bytes());
        out[4..8].copy_from_slice(&self.y.to_le_bytes());
        out[8..12].copy_from_slice(&self.z.to_le_bytes());
        out
    }
}

impl Add for Vec3 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            x: (f64::from(self.x) + f64::from(rhs.x)) as f32,
            y: (f64::from(self.y) + f64::from(rhs.y)) as f32,
            z: (f64::from(self.z) + f64::from(rhs.z)) as f32,
        }
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Vec3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            x: (f64::from(self.x) - f64::from(rhs.x)) as f32,
            y: (f64::from(self.y) - f64::from(rhs.y)) as f32,
            z: (f64::from(self.z) - f64::from(rhs.z)) as f32,
        }
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;

    fn mul(self, rhs: f32) -> Self {
        self.scale(rhs)
    }
}

impl MulAssign<f32> for Vec3 {
    fn mul_assign(&mut self, rhs: f32) {
        *self = self.scale(rhs);
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;

    fn div(self, rhs: f32) -> Self {
        let s = f64::from(rhs);
        Self {
            x: (f64::from(self.x) / s) as f32,
            y: (f64::from(self.y) / s) as f32,
            z: (f64::from(self.z) / s) as f32,
        }
    }
}

impl DivAssign<f32> for Vec3 {
    fn div_assign(&mut self, rhs: f32) {
        *self = *self / rhs;
    }
}

impl Neg for Vec3 {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_f32(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn normalized_vs_normalize_in_place_thresholds() {
        let tiny = Vec3::new(3e-6, 4e-6, 0.0); // length = 5e-6 < 1e-5
        assert_eq!(tiny.normalized(), Vec3::ZERO);

        let mut in_place = tiny;
        in_place.normalize_in_place();
        assert_eq!(in_place, tiny);

        let nan_vec = Vec3::new(f32::NAN, 1.0, 0.0);
        assert_eq!(nan_vec.normalized(), Vec3::ZERO);
        let mut nan_in_place = nan_vec;
        nan_in_place.normalize_in_place();
        assert!(nan_in_place.x.is_nan());
        assert_eq!(nan_in_place.y, 1.0);

        let normal = Vec3::new(3.0, 4.0, 0.0);
        let u = normal.normalized();
        assert!(approx_f32(u.x, 0.6, 1e-6));
        assert!(approx_f32(u.y, 0.8, 1e-6));
        assert_eq!(u.z, 0.0);

        let mut u2 = normal;
        u2.normalize_in_place();
        assert!(approx_f32(u2.x, 0.6, 1e-6));
        assert!(approx_f32(u2.y, 0.8, 1e-6));
    }

    #[test]
    fn nearly_equal_and_basic_algebra() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(1.0 + 4e-6, 2.0, 3.0);
        let c = Vec3::new(1.0 + 2e-5, 2.0, 3.0);
        assert!(a.nearly_equal(b));
        assert!(!a.nearly_equal(c));

        assert_eq!(Vec3::AXIS_X.cross(Vec3::AXIS_Y), Vec3::AXIS_Z);
        assert_eq!(Vec3::AXIS_Y.cross(Vec3::AXIS_X), -Vec3::AXIS_Z);
        assert_eq!(a.dot(Vec3::new(4.0, -5.0, 6.0)), 12.0);
        assert_eq!(
            a.mul_components(Vec3::new(2.0, 3.0, 4.0)),
            Vec3::new(2.0, 6.0, 12.0)
        );
        assert_eq!(
            Vec3::new(6.0, 12.0, 20.0).div_components(Vec3::new(2.0, 3.0, 4.0)),
            Vec3::new(3.0, 4.0, 5.0)
        );
    }

    #[test]
    fn to_angles_poles_and_hemispheres() {
        let (az_pz, pol_pz) = Vec3::AXIS_Z.to_angles();
        assert_eq!(az_pz, 0.0);
        assert!(approx_f32(pol_pz, 0.0, 1e-6));

        let (az_nz, pol_nz) = (-Vec3::AXIS_Z).to_angles();
        assert_eq!(az_nz, 0.0);
        assert!(approx_f32(pol_nz, core::f32::consts::PI, 1e-5));

        let (az_px, pol_px) = Vec3::AXIS_X.to_angles();
        assert!(approx_f32(az_px, 0.0, 1e-6));
        assert!(approx_f32(pol_px, core::f32::consts::FRAC_PI_2, 1e-5));

        let (az_py, pol_py) = Vec3::AXIS_Y.to_angles();
        assert!(approx_f32(az_py, core::f32::consts::FRAC_PI_2, 1e-5));
        assert!(approx_f32(pol_py, core::f32::consts::FRAC_PI_2, 1e-5));

        let (az_ny, pol_ny) = (-Vec3::AXIS_Y).to_angles();
        assert!(approx_f32(
            az_ny,
            (6.283_185_2 - core::f64::consts::FRAC_PI_2) as f32,
            1e-5
        ));
        assert!(approx_f32(pol_ny, core::f32::consts::FRAC_PI_2, 1e-5));

        let (az_nx, pol_nx) = (-Vec3::AXIS_X).to_angles();
        assert!(approx_f32(az_nx, core::f32::consts::PI, 1e-5));
        assert!(approx_f32(pol_nx, core::f32::consts::FRAC_PI_2, 1e-5));

        let (az_zero, pol_zero) = Vec3::ZERO.to_angles();
        assert!(approx_f32(az_zero, core::f32::consts::FRAC_PI_2, 1e-5));
        assert!(approx_f32(pol_zero, core::f32::consts::FRAC_PI_2, 1e-5));

        let (az_diag, pol_diag) = Vec3::new(-1.0, -1.0, 0.0).to_angles();
        assert!(approx_f32(
            az_diag,
            (6.283_185_2 - 3.0 * core::f64::consts::FRAC_PI_4) as f32,
            1e-5
        ));
        assert!(approx_f32(pol_diag, core::f32::consts::FRAC_PI_2, 1e-5));
    }

    #[test]
    fn le_bytes_round_trip_bit_identical() {
        let v = Vec3::new(-0.0, 1234.5625, -98765.125);
        let decoded = Vec3::from_le_bytes(v.to_le_bytes());
        assert_eq!(decoded.x.to_bits(), v.x.to_bits());
        assert_eq!(decoded.y.to_bits(), v.y.to_bits());
        assert_eq!(decoded.z.to_bits(), v.z.to_bits());
    }
}
