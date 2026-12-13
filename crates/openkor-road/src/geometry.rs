//! Double-precision 3D geometry helpers used by the AI road graph and route search.

pub use openkor_math::DVec3;

use crate::lt_or_unordered;

/// Double-precision 4x3 affine matrix (rows 0..3 rotation/scale, row 3 translation).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DMatrix {
    pub m: [[f64; 3]; 4],
}

impl DMatrix {
    /// Multiplies `self * other`, adding `other`'s translation row to row 3.
    ///
    /// Preserves the exact retail evaluation order:
    /// `(a[i][2] * b[2][j] + a[i][0] * b[0][j]) + a[i][1] * b[1][j]`.
    pub fn multiply(&self, other: &Self) -> Self {
        let mut r = [[0.0_f64; 3]; 4];
        for (row_out, row_a) in r.iter_mut().zip(self.m.iter()) {
            for (j, cell) in row_out.iter_mut().enumerate() {
                *cell = (row_a[2] * other.m[2][j] + row_a[0] * other.m[0][j])
                    + row_a[1] * other.m[1][j];
            }
        }
        r[3][0] += other.m[3][0];
        r[3][1] += other.m[3][1];
        r[3][2] += other.m[3][2];
        Self { m: r }
    }
}

/// Double-precision axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DBox {
    pub min: DVec3,
    pub max: DVec3,
}

impl DBox {
    /// Empty bounding box initialized with `min = +f64::MAX`, `max = -f64::MAX`
    /// matching `Ai_BuildEdgesFrom` (`RoadEdge::boundsLo`/`boundsHi`).
    pub const EMPTY: Self = Self {
        min: DVec3::new(f64::MAX, f64::MAX, f64::MAX),
        max: DVec3::new(-f64::MAX, -f64::MAX, -f64::MAX),
    };

    /// Builds the box enclosing `a` and `b` in either order.
    ///
    /// Preserves retail NaN semantics: swaps `(min, max)` on `!(b >= a)`.
    #[inline]
    pub fn from_corners(a: DVec3, b: DVec3) -> Self {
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
        Self { min, max }
    }

    /// Extends the box to include `p`.
    ///
    /// Preserves retail asymmetric NaN semantics: updates `min` on `!(p >= min)`
    /// (true for NaN), but updates `max` only on `p > max` (false for NaN).
    #[inline]
    pub fn extend(&mut self, p: DVec3) {
        if lt_or_unordered(p.x, self.min.x) {
            self.min.x = p.x;
        }
        if lt_or_unordered(p.y, self.min.y) {
            self.min.y = p.y;
        }
        if lt_or_unordered(p.z, self.min.z) {
            self.min.z = p.z;
        }
        if p.x > self.max.x {
            self.max.x = p.x;
        }
        if p.y > self.max.y {
            self.max.y = p.y;
        }
        if p.z > self.max.z {
            self.max.z = p.z;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_product_basis_and_general() {
        let i = DVec3::new(1.0, 0.0, 0.0);
        let j = DVec3::new(0.0, 1.0, 0.0);
        assert_eq!(i.cross(j), DVec3::new(0.0, 0.0, 1.0));
        assert_eq!(j.cross(i), DVec3::new(0.0, 0.0, -1.0));

        let a = DVec3::new(2.5, -3.0, 4.25);
        let b = DVec3::new(-1.25, 5.5, 0.75);
        let c = a.cross(b);
        assert_eq!(c.x, a.y * b.z - a.z * b.y);
        assert_eq!(c.y, a.z * b.x - a.x * b.z);
        assert_eq!(c.z, a.x * b.y - a.y * b.x);
    }

    #[test]
    fn matrix_multiply_preserves_order_and_translation() {
        let a = DMatrix {
            m: [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
                [10.0, 20.0, 30.0],
            ],
        };
        let b = DMatrix {
            m: [
                [0.5, -1.0, 2.0],
                [3.0, 0.25, -4.0],
                [-2.0, 1.5, 0.5],
                [100.0, 200.0, 300.0],
            ],
        };
        let r = a.multiply(&b);
        for i in 0..4 {
            for j in 0..3 {
                let mut expected =
                    (a.m[i][2] * b.m[2][j] + a.m[i][0] * b.m[0][j]) + a.m[i][1] * b.m[1][j];
                if i == 3 {
                    expected += b.m[3][j];
                }
                assert_eq!(r.m[i][j].to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn dbox_from_corners_and_asymmetric_nan_extend() {
        let b = DBox::from_corners(DVec3::new(5.0, -2.0, 10.0), DVec3::new(1.0, 3.0, 10.0));
        assert_eq!(b.min, DVec3::new(1.0, -2.0, 10.0));
        assert_eq!(b.max, DVec3::new(5.0, 3.0, 10.0));

        // NaN in `b` causes swap in `from_corners` because `!(NaN >= a)` is true.
        let b_nan = DBox::from_corners(DVec3::new(2.0, 3.0, 4.0), DVec3::new(f64::NAN, 1.0, 5.0));
        assert!(b_nan.min.x.is_nan());
        assert_eq!(b_nan.max.x, 2.0);
        assert_eq!(b_nan.min.y, 1.0);
        assert_eq!(b_nan.max.y, 3.0);

        // `extend` with NaN updates `min` (`!(NaN >= min)` is true) but NOT `max` (`NaN > max` is false).
        let mut ext = DBox::from_corners(DVec3::new(0.0, 0.0, 0.0), DVec3::new(4.0, 5.0, 6.0));
        ext.extend(DVec3::new(f64::NAN, -3.0, 9.0));
        assert!(ext.min.x.is_nan());
        assert_eq!(ext.max.x, 4.0);
        assert_eq!(ext.min.y, -3.0);
        assert_eq!(ext.max.y, 5.0);
        assert_eq!(ext.min.z, 0.0);
        assert_eq!(ext.max.z, 9.0);
    }
}
