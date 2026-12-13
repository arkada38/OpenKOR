use crate::{Mat3x4, Vec3, eq_or_unordered, lt_or_unordered};

/// 3D plane defined by `normal · p + d = 0`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Plane {
    pub normal: Vec3,
    pub d: f32,
}

/// Classification of a line segment intersecting a [`Plane`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlaneIntersection {
    /// Segment is parallel to the plane (`|normal · dir| < 1e-5`).
    Parallel,
    /// Intersection lies strictly between `p0` and `p1`.
    Inside(Vec3),
    /// Intersection lies outside the segment or coincides with an endpoint (`p0` or `p1`).
    Outside(Vec3),
}

impl Plane {
    #[must_use]
    pub const fn new(normal: Vec3, d: f32) -> Self {
        Self { normal, d }
    }

    /// Constructs a plane through `a`, `b`, `c` with normal `(b - a) × (c - a)`
    /// (matching retail `Plane::FromPoints`). Falls back to `(0.0, -1.0, 0.0)`
    /// when the cross-product length is `< 1e-4`.
    #[must_use]
    pub fn from_points(a: Vec3, b: Vec3, c: Vec3) -> Self {
        let ux = f64::from(c.x) - f64::from(a.x);
        let uy = f64::from(c.y) - f64::from(a.y);
        let uz = f64::from(c.z) - f64::from(a.z);
        let vx = (f64::from(b.x) - f64::from(a.x)) as f32;
        let vy = (f64::from(b.y) - f64::from(a.y)) as f32;
        let vz = f64::from(b.z) - f64::from(a.z);

        let mut n = Vec3::new(
            (uz * f64::from(vy) - uy * vz) as f32,
            (vz * ux - uz * f64::from(vx)) as f32,
            (uy * f64::from(vx) - f64::from(vy) * ux) as f32,
        );
        if lt_or_unordered(n.length(), 1e-4) {
            n = Vec3::new(0.0, -1.0, 0.0);
        } else {
            n = n.normalized();
        }
        let d = ((f64::from(-n.y) * f64::from(a.y) + f64::from(-n.z) * f64::from(a.z))
            + f64::from(-n.x) * f64::from(a.x)) as f32;
        Self { normal: n, d }
    }

    /// Normalizes the plane, rotates its normal by `m`, and translates the
    /// reference point `-d * normal` by `m`.
    #[must_use]
    pub fn transform(self, m: &Mat3x4) -> Self {
        let mut normal = self.normal;
        let d_norm = (f64::from(self.d) / normal.length()) as f32;
        normal.normalize_in_place();

        let px = (-f64::from(normal.x) * f64::from(d_norm)) as f32;
        let py = (f64::from(-normal.y) * f64::from(d_norm)) as f32;
        let pz = (f64::from(-normal.z) * f64::from(d_norm)) as f32;

        normal = normal.transform_dir(m);
        let a = &m.m;
        let tx = ((f64::from(pz) * f64::from(a[6]) + f64::from(py) * f64::from(a[3]))
            + f64::from(px) * f64::from(a[0]))
            + f64::from(a[9]);
        let ty = ((f64::from(pz) * f64::from(a[7]) + f64::from(py) * f64::from(a[4]))
            + f64::from(px) * f64::from(a[1]))
            + f64::from(a[10]);
        let tz = ((f64::from(pz) * f64::from(a[8]) + f64::from(py) * f64::from(a[5]))
            + f64::from(px) * f64::from(a[2]))
            + f64::from(a[11]);
        let dot = (ty * f64::from(normal.y) + tz * f64::from(normal.z)) + tx * f64::from(normal.x);
        Self {
            normal,
            d: (-dot) as f32,
        }
    }

    /// Intersects the line segment `p0..p1` with `self`.
    #[must_use]
    pub fn intersect_segment(&self, p0: Vec3, p1: Vec3) -> PlaneIntersection {
        let dv = p1 - p0;
        let dir = dv.normalized();
        let denom = (f64::from(self.normal.z) * f64::from(dir.z)
            + f64::from(self.normal.x) * f64::from(dir.x))
            + f64::from(dir.y) * f64::from(self.normal.y);
        if lt_or_unordered(denom.abs(), 1e-5) {
            return PlaneIntersection::Parallel;
        }
        let num = ((f64::from(self.normal.z) * f64::from(p0.z)
            + f64::from(self.normal.x) * f64::from(p0.x))
            + f64::from(p0.y) * f64::from(self.normal.y))
            + f64::from(self.d);
        let t = -(num / denom);
        let sx = (f64::from(dir.x) * t) as f32;
        let sy = (f64::from(dir.y) * t) as f32;
        let sz = t * f64::from(dir.z);
        let hit = Vec3::new(
            (f64::from(sx) + f64::from(p0.x)) as f32,
            (f64::from(sy) + f64::from(p0.y)) as f32,
            (sz + f64::from(p0.z)) as f32,
        );

        let outside = (hit.x > p0.x && hit.x > p1.x)
            || (lt_or_unordered(hit.x, p0.x) && lt_or_unordered(hit.x, p1.x))
            || (hit.y > p0.y && hit.y > p1.y)
            || (lt_or_unordered(hit.y, p0.y) && lt_or_unordered(hit.y, p1.y))
            || (hit.z > p0.z && hit.z > p1.z)
            || (lt_or_unordered(hit.z, p0.z) && lt_or_unordered(hit.z, p1.z))
            || (eq_or_unordered(hit.x, p0.x)
                && eq_or_unordered(hit.y, p0.y)
                && eq_or_unordered(hit.z, p0.z))
            || (eq_or_unordered(hit.x, p1.x)
                && eq_or_unordered(hit.y, p1.y)
                && eq_or_unordered(hit.z, p1.z));

        if outside {
            PlaneIntersection::Outside(hit)
        } else {
            PlaneIntersection::Inside(hit)
        }
    }

    /// Decodes a `Plane` from 16 little-endian bytes (`normal.x/y/z`, `d`).
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 16]) -> Self {
        let mut n_bytes = [0u8; 12];
        n_bytes.copy_from_slice(&bytes[0..12]);
        let normal = Vec3::from_le_bytes(n_bytes);
        let d = f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        Self { normal, d }
    }

    /// Encodes `self` into 16 little-endian bytes (`normal.x/y/z`, `d`).
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..12].copy_from_slice(&self.normal.to_le_bytes());
        out[12..16].copy_from_slice(&self.d.to_le_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_points_normal_and_degenerate_fallback() {
        let a = Vec3::new(0.0, 0.0, 5.0);
        let b = Vec3::new(0.0, 1.0, 5.0);
        let c = Vec3::new(1.0, 0.0, 5.0);
        // u = c - a = (1, 0, 0), v = b - a = (0, 1, 0) => v x u = (0, 0, -1), d = +5
        let p = Plane::from_points(a, b, c);
        assert!(p.normal.nearly_equal(-Vec3::AXIS_Z));
        assert!((p.d - 5.0).abs() < 1e-6);

        // Collinear points => degenerate fallback (0, -1, 0)
        let deg = Plane::from_points(
            Vec3::new(1.0, 3.0, 2.0),
            Vec3::new(2.0, 3.0, 2.0),
            Vec3::new(4.0, 3.0, 2.0),
        );
        assert_eq!(deg.normal, Vec3::new(0.0, -1.0, 0.0));
        assert_eq!(deg.d, 3.0);
    }

    #[test]
    fn transform_moves_plane_consistently() {
        let p = Plane::new(Vec3::AXIS_Z, -2.0); // z = 2
        let m = Mat3x4::rotation_x(core::f32::consts::FRAC_PI_2)
            .mul_mat(&Mat3x4::translation(Vec3::new(0.0, 10.0, 0.0)));
        let moved = p.transform(&m);
        // Point (0, 0, 2) on original plane transforms to (0, 8, 0) and satisfies moved plane eq.
        let pt = Vec3::new(0.0, 0.0, 2.0).transform_point(&m);
        assert!((moved.normal.dot(pt) + f64::from(moved.d)).abs() < 1e-5);

        // Non-unit normal (|n| = 4) must normalize d / |n| before transforming.
        let scaled_plane = Plane::new(Vec3::new(0.0, 0.0, 4.0), -8.0);
        let moved_scaled = scaled_plane.transform(&m);
        assert!(moved_scaled.normal.nearly_equal(moved.normal));
        assert!((moved_scaled.d - moved.d).abs() < 1e-5);
    }

    #[test]
    fn intersect_segment_all_classifications() {
        let plane = Plane::new(Vec3::AXIS_Z, -5.0); // z = 5

        // Parallel and zero-length segments
        assert_eq!(
            plane.intersect_segment(Vec3::new(0.0, 0.0, 1.0), Vec3::new(10.0, 0.0, 1.0)),
            PlaneIntersection::Parallel
        );
        assert_eq!(
            plane.intersect_segment(Vec3::new(1.0, 2.0, 5.0), Vec3::new(1.0, 2.0, 5.0)),
            PlaneIntersection::Parallel
        );

        // Strictly interior (forward, reversed, and 3D diagonal)
        match plane.intersect_segment(Vec3::new(1.0, 2.0, 0.0), Vec3::new(1.0, 2.0, 10.0)) {
            PlaneIntersection::Inside(hit) => {
                assert!(hit.nearly_equal(Vec3::new(1.0, 2.0, 5.0)));
            }
            other => panic!("expected Inside, got {other:?}"),
        }
        match plane.intersect_segment(Vec3::new(1.0, 2.0, 10.0), Vec3::new(1.0, 2.0, 0.0)) {
            PlaneIntersection::Inside(hit) => {
                assert!(hit.nearly_equal(Vec3::new(1.0, 2.0, 5.0)));
            }
            other => panic!("expected Inside for reversed segment, got {other:?}"),
        }
        match plane.intersect_segment(Vec3::new(-4.0, 10.0, 0.0), Vec3::new(6.0, 0.0, 10.0)) {
            PlaneIntersection::Inside(hit) => {
                assert!(hit.nearly_equal(Vec3::new(1.0, 5.0, 5.0)));
            }
            other => panic!("expected Inside for diagonal segment, got {other:?}"),
        }

        // Endpoint hit => Outside with hit populated
        match plane.intersect_segment(Vec3::new(1.0, 2.0, 5.0), Vec3::new(1.0, 2.0, 10.0)) {
            PlaneIntersection::Outside(hit) => {
                assert!(hit.nearly_equal(Vec3::new(1.0, 2.0, 5.0)));
            }
            other => panic!("expected Outside at p0, got {other:?}"),
        }

        // Exterior hit => Outside with hit populated
        match plane.intersect_segment(Vec3::new(1.0, 2.0, 0.0), Vec3::new(1.0, 2.0, 3.0)) {
            PlaneIntersection::Outside(hit) => {
                assert!(hit.nearly_equal(Vec3::new(1.0, 2.0, 5.0)));
            }
            other => panic!("expected Outside beyond p1, got {other:?}"),
        }
    }

    #[test]
    fn le_bytes_round_trip_bit_identical() {
        let p = Plane::new(Vec3::new(0.25, -0.5, 0.75), -12.125);
        let decoded = Plane::from_le_bytes(p.to_le_bytes());
        assert_eq!(decoded.normal.x.to_bits(), p.normal.x.to_bits());
        assert_eq!(decoded.normal.y.to_bits(), p.normal.y.to_bits());
        assert_eq!(decoded.normal.z.to_bits(), p.normal.z.to_bits());
        assert_eq!(decoded.d.to_bits(), p.d.to_bits());
    }
}
