use core::ops::Mul;

use crate::Vec3;

/// Row-major 3×4 affine transform matrix: three rows of 3×3 rotation/scale
/// (`m[0..9]`) followed by a translation row (`m[9..12]`).
///
/// Vectors are treated as rows (`v' = v * M`), so:
/// `x' = x*m[0] + y*m[3] + z*m[6] + m[9]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat3x4 {
    pub m: [f32; 12],
}

impl Default for Mat3x4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat3x4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, // row 0
            0.0, 1.0, 0.0, // row 1
            0.0, 0.0, 1.0, // row 2
            0.0, 0.0, 0.0, // translation row
        ],
    };

    #[must_use]
    pub const fn from_array(m: [f32; 12]) -> Self {
        Self { m }
    }

    #[must_use]
    pub const fn translation(t: Vec3) -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, t.x, t.y, t.z],
        }
    }

    #[must_use]
    pub const fn scale(s: Vec3) -> Self {
        Self {
            m: [s.x, 0.0, 0.0, 0.0, s.y, 0.0, 0.0, 0.0, s.z, 0.0, 0.0, 0.0],
        }
    }

    #[must_use]
    pub fn rotation_x(angle: f32) -> Self {
        let a = f64::from(angle);
        let s = a.sin();
        let c = a.cos();
        Self {
            m: [
                1.0,
                0.0,
                0.0, //
                0.0,
                c as f32,
                s as f32, //
                0.0,
                (-s) as f32,
                c as f32, //
                0.0,
                0.0,
                0.0,
            ],
        }
    }

    #[must_use]
    pub fn rotation_y(angle: f32) -> Self {
        let a = f64::from(angle);
        let s = a.sin();
        let c = a.cos();
        Self {
            m: [
                c as f32,
                0.0,
                (-s) as f32, //
                0.0,
                1.0,
                0.0, //
                s as f32,
                0.0,
                c as f32, //
                0.0,
                0.0,
                0.0,
            ],
        }
    }

    #[must_use]
    pub fn rotation_z(angle: f32) -> Self {
        let a = f64::from(angle);
        let s = a.sin();
        let c = a.cos();
        Self {
            m: [
                c as f32,
                s as f32,
                0.0, //
                (-s) as f32,
                c as f32,
                0.0, //
                0.0,
                0.0,
                1.0, //
                0.0,
                0.0,
                0.0,
            ],
        }
    }

    /// Returns row-major product `self * rhs` accumulated in `f64`.
    #[must_use]
    pub fn mul_mat(&self, rhs: &Self) -> Self {
        let a = &self.m;
        let b = &rhs.m;
        let t = Vec3::new(a[9], a[10], a[11]).transform_point(rhs);
        Self {
            m: [
                ((f64::from(b[3]) * f64::from(a[1]) + f64::from(a[0]) * f64::from(b[0]))
                    + f64::from(a[2]) * f64::from(b[6])) as f32,
                ((f64::from(b[4]) * f64::from(a[1]) + f64::from(b[7]) * f64::from(a[2]))
                    + f64::from(a[0]) * f64::from(b[1])) as f32,
                ((f64::from(b[5]) * f64::from(a[1]) + f64::from(b[2]) * f64::from(a[0]))
                    + f64::from(b[8]) * f64::from(a[2])) as f32,
                ((f64::from(a[5]) * f64::from(b[6]) + f64::from(a[4]) * f64::from(b[3]))
                    + f64::from(a[3]) * f64::from(b[0])) as f32,
                ((f64::from(a[3]) * f64::from(b[1]) + f64::from(a[5]) * f64::from(b[7]))
                    + f64::from(a[4]) * f64::from(b[4])) as f32,
                ((f64::from(a[5]) * f64::from(b[8]) + f64::from(a[4]) * f64::from(b[5]))
                    + f64::from(a[3]) * f64::from(b[2])) as f32,
                ((f64::from(a[8]) * f64::from(b[6]) + f64::from(a[6]) * f64::from(b[0]))
                    + f64::from(a[7]) * f64::from(b[3])) as f32,
                ((f64::from(a[8]) * f64::from(b[7]) + f64::from(a[7]) * f64::from(b[4]))
                    + f64::from(a[6]) * f64::from(b[1])) as f32,
                ((f64::from(a[8]) * f64::from(b[8]) + f64::from(a[7]) * f64::from(b[5]))
                    + f64::from(b[2]) * f64::from(a[6])) as f32,
                t.x,
                t.y,
                t.z,
            ],
        }
    }

    /// Post-multiplies `self` in place: `self = self * by`.
    pub fn transform_in_place(&mut self, by: &Self) {
        *self = self.mul_mat(by);
    }

    /// Pre-multiplies `self` in place: `self = by * self`.
    pub fn pre_multiply(&mut self, by: &Self) {
        *self = by.mul_mat(self);
    }

    /// Builds a transformation rolling by `roll` radians around the axis
    /// passing through `pos` along `dir` (`IDENTITY` for near-zero `dir`).
    #[must_use]
    pub fn look_at(pos: Vec3, dir: Vec3, roll: f32) -> Self {
        let dir = dir.normalized();
        if dir.nearly_equal(Vec3::ZERO) {
            return Self::IDENTITY;
        }
        let (azimuth, polar) = dir.to_angles();
        let roll_rot = Self::rotation_z(roll);
        let move_m = Self::translation(pos);
        let rz = Self::rotation_z(azimuth);
        let ry = Self::rotation_y(polar);
        let frame = ry.mul_mat(&rz).mul_mat(&move_m);
        let mut result = frame.inverse();
        result.transform_in_place(&roll_rot);
        result.transform_in_place(&frame);
        result
    }

    /// Signed cofactor of the upper 3×3 block at `(row, col)` in `0..3`.
    #[must_use]
    pub fn cofactor(&self, row: usize, col: usize) -> f64 {
        if row >= 3 || col >= 3 {
            return 0.0;
        }
        let m = &self.m;
        match row * 3 + col {
            0 => f64::from(m[8]) * f64::from(m[4]) - f64::from(m[7]) * f64::from(m[5]),
            1 => f64::from(m[6]) * f64::from(m[5]) - f64::from(m[8]) * f64::from(m[3]),
            2 => f64::from(m[7]) * f64::from(m[3]) - f64::from(m[6]) * f64::from(m[4]),
            3 => -(f64::from(m[8]) * f64::from(m[1]) - f64::from(m[7]) * f64::from(m[2])),
            4 => -(f64::from(m[6]) * f64::from(m[2]) - f64::from(m[8]) * f64::from(m[0])),
            5 => -(f64::from(m[7]) * f64::from(m[0]) - f64::from(m[6]) * f64::from(m[1])),
            6 => f64::from(m[5]) * f64::from(m[1]) - f64::from(m[4]) * f64::from(m[2]),
            7 => f64::from(m[3]) * f64::from(m[2]) - f64::from(m[5]) * f64::from(m[0]),
            8 => f64::from(m[4]) * f64::from(m[0]) - f64::from(m[3]) * f64::from(m[1]),
            _ => 0.0,
        }
    }

    /// Determinant of the upper 3×3 block.
    #[must_use]
    pub fn determinant(&self) -> f64 {
        let sum = (self.cofactor(0, 2) * f64::from(self.m[2])) as f32;
        let sum = (self.cofactor(0, 1) * f64::from(self.m[1]) + f64::from(sum)) as f32;
        self.cofactor(0, 0) * f64::from(self.m[0]) + f64::from(sum)
    }

    /// Affine inverse of `self` computed in `f64` (matching `Matrix_Inverse`).
    #[must_use]
    pub fn inverse(&self) -> Self {
        let m = &self.m;
        let c0 = f64::from(m[1]) * f64::from(m[5]) - f64::from(m[2]) * f64::from(m[4]);
        let c1 = (f64::from(m[3]) * f64::from(m[2]) - f64::from(m[5]) * f64::from(m[0])) as f32;
        let c2 = (f64::from(m[0]) * f64::from(m[4]) - f64::from(m[1]) * f64::from(m[3])) as f32;
        let det = f64::from(
            ((c0 * f64::from(m[6]) + f64::from(c2) * f64::from(m[8]))
                + f64::from(c1) * f64::from(m[7])) as f32,
        );
        let r0 =
            ((f64::from(m[8]) * f64::from(m[4]) - f64::from(m[7]) * f64::from(m[5])) / det) as f32;
        let r1 =
            ((f64::from(m[7]) * f64::from(m[2]) - f64::from(m[8]) * f64::from(m[1])) / det) as f32;
        let r2 = (c0 / det) as f32;
        let r3 =
            ((f64::from(m[6]) * f64::from(m[5]) - f64::from(m[8]) * f64::from(m[3])) / det) as f32;
        let r4 =
            ((f64::from(m[8]) * f64::from(m[0]) - f64::from(m[6]) * f64::from(m[2])) / det) as f32;
        let r5 = (f64::from(c1) / det) as f32;
        let r6 =
            ((f64::from(m[7]) * f64::from(m[3]) - f64::from(m[6]) * f64::from(m[4])) / det) as f32;
        let r7 =
            ((f64::from(m[6]) * f64::from(m[1]) - f64::from(m[7]) * f64::from(m[0])) / det) as f32;
        let r8 = (f64::from(c2) / det) as f32;
        let tx = -f64::from(m[9]);
        let ty = -f64::from(m[10]);
        let tz = -f64::from(m[11]);
        let r9 = ((tz * f64::from(r6) + ty * f64::from(r3)) + tx * f64::from(r0)) as f32;
        let r10 = ((tz * f64::from(r7) + ty * f64::from(r4)) + tx * f64::from(r1)) as f32;
        let r11 = ((tz * f64::from(r8) + ty * f64::from(r5)) + tx * f64::from(r2)) as f32;
        Self {
            m: [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11],
        }
    }

    /// Transposes the upper 3×3 block while preserving row 3 translation.
    #[must_use]
    pub const fn transpose_rotation(&self) -> Self {
        let m = &self.m;
        Self {
            m: [
                m[0], m[3], m[6], //
                m[1], m[4], m[7], //
                m[2], m[5], m[8], //
                m[9], m[10], m[11],
            ],
        }
    }

    /// Multiplies each 3-element rotation row component-wise by `s`, zeroing
    /// translation (`M * diag(s)`).
    #[must_use]
    pub fn scale_columns(&self, s: Vec3) -> Self {
        let r0 = Vec3::new(self.m[0], self.m[1], self.m[2]).mul_components(s);
        let r1 = Vec3::new(self.m[3], self.m[4], self.m[5]).mul_components(s);
        let r2 = Vec3::new(self.m[6], self.m[7], self.m[8]).mul_components(s);
        Self {
            m: [
                r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, 0.0, 0.0, 0.0,
            ],
        }
    }

    /// Adds the upper 3×3 elements of `self` and `other`, zeroing translation.
    #[must_use]
    pub fn add_rows(&self, other: &Self) -> Self {
        let r0 = Vec3::new(self.m[0], self.m[1], self.m[2])
            + Vec3::new(other.m[0], other.m[1], other.m[2]);
        let r1 = Vec3::new(self.m[3], self.m[4], self.m[5])
            + Vec3::new(other.m[3], other.m[4], other.m[5]);
        let r2 = Vec3::new(self.m[6], self.m[7], self.m[8])
            + Vec3::new(other.m[6], other.m[7], other.m[8]);
        Self {
            m: [
                r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, 0.0, 0.0, 0.0,
            ],
        }
    }

    /// Subtracts the upper 3×3 elements of `other` from `self`, zeroing
    /// translation.
    #[must_use]
    pub fn sub_rows(&self, other: &Self) -> Self {
        let r0 = Vec3::new(self.m[0], self.m[1], self.m[2])
            - Vec3::new(other.m[0], other.m[1], other.m[2]);
        let r1 = Vec3::new(self.m[3], self.m[4], self.m[5])
            - Vec3::new(other.m[3], other.m[4], other.m[5]);
        let r2 = Vec3::new(self.m[6], self.m[7], self.m[8])
            - Vec3::new(other.m[6], other.m[7], other.m[8]);
        Self {
            m: [
                r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, 0.0, 0.0, 0.0,
            ],
        }
    }

    /// Scales the upper 3×3 elements by `s`, zeroing translation.
    #[must_use]
    pub fn scale_rows(&self, s: f32) -> Self {
        let r0 = Vec3::new(self.m[0], self.m[1], self.m[2]).scale(s);
        let r1 = Vec3::new(self.m[3], self.m[4], self.m[5]).scale(s);
        let r2 = Vec3::new(self.m[6], self.m[7], self.m[8]).scale(s);
        Self {
            m: [
                r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, 0.0, 0.0, 0.0,
            ],
        }
    }

    /// Decodes a `Mat3x4` from 48 little-endian bytes (`12` consecutive `f32`s).
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 48]) -> Self {
        let mut m = [0.0_f32; 12];
        for (i, slot) in m.iter_mut().enumerate() {
            let off = i * 4;
            *slot =
                f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        }
        Self { m }
    }

    /// Encodes `self` into 48 little-endian bytes (`12` consecutive `f32`s).
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 48] {
        let mut out = [0u8; 48];
        for (i, &val) in self.m.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        out
    }
}

impl Mul for Mat3x4 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        self.mul_mat(&rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_approx_eq(a: &Mat3x4, b: &Mat3x4, eps: f32) -> bool {
        a.m.iter()
            .zip(b.m.iter())
            .all(|(x, y)| (x - y).abs() <= eps)
    }

    #[test]
    fn rotation_handedness_and_inverse_round_trip() {
        let half_pi = core::f32::consts::FRAC_PI_2;
        let rx = Mat3x4::rotation_x(half_pi);
        let ry = Mat3x4::rotation_y(half_pi);
        let rz = Mat3x4::rotation_z(half_pi);

        // Row-vector convention v' = v * R
        assert!(Vec3::AXIS_Y.transform_dir(&rx).nearly_equal(Vec3::AXIS_Z));
        assert!(Vec3::AXIS_Z.transform_dir(&ry).nearly_equal(Vec3::AXIS_X));
        assert!(Vec3::AXIS_X.transform_dir(&rz).nearly_equal(Vec3::AXIS_Y));

        let combined = Mat3x4::scale(Vec3::new(2.0, 0.5, 3.0))
            .mul_mat(&Mat3x4::rotation_x(0.4))
            .mul_mat(&Mat3x4::rotation_y(-0.7))
            .mul_mat(&Mat3x4::rotation_z(1.1))
            .mul_mat(&Mat3x4::translation(Vec3::new(10.0, -20.0, 35.5)));

        assert!((combined.determinant() - 3.0).abs() < 1e-5);
        let inv = combined.inverse();
        assert!(mat_approx_eq(
            &combined.mul_mat(&inv),
            &Mat3x4::IDENTITY,
            1e-5
        ));
        assert!(mat_approx_eq(
            &inv.mul_mat(&combined),
            &Mat3x4::IDENTITY,
            1e-5
        ));

        let p = Vec3::new(3.5, -7.25, 11.0);
        let round_trip = p.transform_point(&combined).transform_point(&inv);
        assert!(round_trip.nearly_equal(p));
    }

    #[test]
    fn transpose_preserves_translation_and_3x3_ops_zero_it() {
        let m = Mat3x4::from_array([
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0, //
            7.0, 8.0, 9.0, //
            10.0, 20.0, 30.0,
        ]);
        let t = m.transpose_rotation();
        assert_eq!(
            t.m,
            [
                1.0, 4.0, 7.0, //
                2.0, 5.0, 8.0, //
                3.0, 6.0, 9.0, //
                10.0, 20.0, 30.0,
            ]
        );

        let sc = m.scale_columns(Vec3::new(2.0, 3.0, 4.0));
        assert_eq!(&sc.m[9..12], &[0.0, 0.0, 0.0]);
        assert_eq!(&sc.m[0..3], &[2.0, 6.0, 12.0]);

        let added = m.add_rows(&Mat3x4::IDENTITY);
        assert_eq!(&added.m[9..12], &[0.0, 0.0, 0.0]);
        assert_eq!(added.m[0], 2.0);
        assert_eq!(added.m[4], 6.0);
        assert_eq!(added.m[8], 10.0);

        let subbed = m.sub_rows(&m);
        assert_eq!(subbed.m, [0.0; 12]);

        let scaled = m.scale_rows(0.5);
        assert_eq!(&scaled.m[9..12], &[0.0, 0.0, 0.0]);
        assert_eq!(scaled.m[1], 1.0);
        assert_eq!(scaled.m[8], 4.5);
    }

    #[test]
    fn look_at_near_zero_and_roll_invariants() {
        assert_eq!(
            Mat3x4::look_at(Vec3::new(1.0, 2.0, 3.0), Vec3::new(1e-7, 0.0, 0.0), 1.0),
            Mat3x4::IDENTITY
        );

        let pos = Vec3::new(5.0, -3.0, 2.0);
        let axis = Vec3::new(0.0, 0.0, 1.0);
        let m = Mat3x4::look_at(pos, axis, core::f32::consts::FRAC_PI_2);
        // Point on the axis stays fixed under roll around that axis.
        let on_axis = pos + axis * 4.0;
        assert!(on_axis.transform_point(&m).nearly_equal(on_axis));
        // Point offset +X from pos rolls to +Y around +Z axis.
        let off_axis = pos + Vec3::AXIS_X;
        assert!(
            off_axis
                .transform_point(&m)
                .nearly_equal(pos + Vec3::AXIS_Y)
        );

        // General off-axis directions in both y > 0 and y < 0 hemispheres.
        for dir in [Vec3::new(1.0, 2.0, -3.0), Vec3::new(-2.0, -3.0, 1.5)] {
            let roll = 0.85_f32;
            let fwd = Mat3x4::look_at(pos, dir, roll);
            let rev = Mat3x4::look_at(pos, dir, -roll);
            assert!(mat_approx_eq(&fwd.mul_mat(&rev), &Mat3x4::IDENTITY, 1e-4));

            let axis_u = dir.normalized();
            let on_line = pos + axis_u * 7.5;
            assert!(on_line.transform_point(&fwd).nearly_equal(on_line));

            let perp = axis_u.cross(Vec3::AXIS_X).normalized();
            let rotated = (pos + perp).transform_point(&fwd) - pos;
            assert!((rotated.length() - 1.0).abs() < 1e-4);
            assert!(rotated.dot(axis_u).abs() < 1e-4);
            assert!((rotated.dot(perp) - f64::from(roll).cos()).abs() < 1e-4);
        }
    }

    #[test]
    fn all_nine_cofactors_and_in_place_multiply() {
        let m = Mat3x4::from_array([
            2.0, 1.0, 3.0, //
            -1.0, 4.0, 2.0, //
            3.0, -2.0, 5.0, //
            7.0, -8.0, 9.0,
        ]);
        let expected_cofactors = [
            24.0, 11.0, -10.0, // row 0
            -11.0, 1.0, 7.0, // row 1
            -10.0, -7.0, 9.0, // row 2
        ];
        for r in 0..3 {
            for c in 0..3 {
                assert_eq!(m.cofactor(r, c), expected_cofactors[r * 3 + c]);
            }
        }
        assert_eq!(m.cofactor(3, 0), 0.0);
        assert_eq!(m.cofactor(0, 3), 0.0);

        // Adjugate / det must equal upper 3x3 of inverse().
        let det = m.determinant();
        assert_eq!(det, 29.0);
        let inv = m.inverse();
        for r in 0..3 {
            for c in 0..3 {
                let expected = (m.cofactor(c, r) / det) as f32;
                assert!((inv.m[r * 3 + c] - expected).abs() < 1e-6);
            }
        }

        let b = Mat3x4::rotation_z(0.5);
        let mut ip = m;
        ip.transform_in_place(&b);
        assert_eq!(ip, m.mul_mat(&b));

        let mut pm = m;
        pm.pre_multiply(&b);
        assert_eq!(pm, b.mul_mat(&m));
    }

    #[test]
    fn le_bytes_round_trip_bit_identical() {
        let m = Mat3x4::from_array([
            1.0, -0.0, 2.5, -3.25, 4.125, -5.5, 6.75, -7.0, 8.25, -9.5, 10.0, -11.75,
        ]);
        let decoded = Mat3x4::from_le_bytes(m.to_le_bytes());
        for (a, b) in m.m.iter().zip(decoded.m.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
