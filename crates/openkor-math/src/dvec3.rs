use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{Vec3, safe_sqrt};

/// Double-precision 3D vector for high-precision road, terrain, and AI geometry.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DVec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl DVec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const AXIS_X: Self = Self::new(1.0, 0.0, 0.0);
    pub const AXIS_Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const AXIS_Z: Self = Self::new(0.0, 0.0, 1.0);

    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub fn from_vec3(v: Vec3) -> Self {
        Self {
            x: f64::from(v.x),
            y: f64::from(v.y),
            z: f64::from(v.z),
        }
    }

    #[must_use]
    pub fn to_vec3(self) -> Vec3 {
        Vec3::new(self.x as f32, self.y as f32, self.z as f32)
    }

    #[must_use]
    pub fn length_sq(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[must_use]
    pub fn length(self) -> f64 {
        safe_sqrt(self.length_sq())
    }

    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        (self.z * other.z + self.y * other.y) + self.x * other.x
    }

    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: other.z * self.y - self.z * other.y,
            y: self.z * other.x - other.z * self.x,
            z: other.y * self.x - other.x * self.y,
        }
    }

    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 24]) -> Self {
        let read = |off: usize| f64::from_le_bytes(core::array::from_fn(|i| bytes[off + i]));
        Self {
            x: read(0),
            y: read(8),
            z: read(16),
        }
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&self.x.to_le_bytes());
        out[8..16].copy_from_slice(&self.y.to_le_bytes());
        out[16..24].copy_from_slice(&self.z.to_le_bytes());
        out
    }
}

impl From<Vec3> for DVec3 {
    fn from(value: Vec3) -> Self {
        Self::from_vec3(value)
    }
}

impl Add for DVec3 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for DVec3 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for DVec3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for DVec3 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f64> for DVec3 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        self.scale(rhs)
    }
}

impl MulAssign<f64> for DVec3 {
    fn mul_assign(&mut self, rhs: f64) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}

impl Div<f64> for DVec3 {
    type Output = Self;

    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl DivAssign<f64> for DVec3 {
    fn div_assign(&mut self, rhs: f64) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
    }
}

impl Neg for DVec3 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dvec3_operations_and_round_trip() {
        let a = DVec3::new(3.0, 4.0, 0.0);
        assert_eq!(a.length_sq(), 25.0);
        assert_eq!(a.length(), 5.0);
        assert_eq!(DVec3::AXIS_X.cross(DVec3::AXIS_Y), DVec3::AXIS_Z);
        assert_eq!(a.dot(DVec3::new(2.0, -1.0, 7.0)), 2.0);
        assert_eq!(
            (a + DVec3::new(1.0, -2.0, 5.0)) * 2.0,
            DVec3::new(8.0, 4.0, 10.0)
        );

        let v = DVec3::new(-0.0, 1e12 + 0.125, -42.5);
        let decoded = DVec3::from_le_bytes(v.to_le_bytes());
        assert_eq!(decoded.x.to_bits(), v.x.to_bits());
        assert_eq!(decoded.y.to_bits(), v.y.to_bits());
        assert_eq!(decoded.z.to_bits(), v.z.to_bits());
    }
}
