//! Deterministic typed identifiers and bounding-sphere utilities for `openkor-scene`.

use openkor_math::Vec3;

/// Index of a loaded cluster inside a [`crate::SceneGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClusterId(pub u32);

/// Index of a [`crate::SceneNode`] inside a [`crate::SceneGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// Index of a material within a [`crate::SceneCluster`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialId(pub u32);

/// Index of a room node inside a [`crate::SceneGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RoomId(pub u32);

/// Index of a portal node inside a [`crate::SceneGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PortalId(pub u32);

/// Bounding sphere `(center, radius)` matching retail `float sphere[4]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BoundingSphere {
    pub center: Vec3,
    pub radius: f32,
}

impl BoundingSphere {
    #[must_use]
    pub const fn new(center: Vec3, radius: f32) -> Self {
        Self { center, radius }
    }

    #[must_use]
    pub const fn from_array(a: [f32; 4]) -> Self {
        Self {
            center: Vec3::new(a[0], a[1], a[2]),
            radius: a[3],
        }
    }

    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        [self.center.x, self.center.y, self.center.z, self.radius]
    }
}

/// Retail `Sphere_Merge` (`src/engine/framework.cpp:3801-3822`): grows `s` to span
/// from `s`'s far side to `b`'s far side along the line between their centers.
///
/// Preserves the exact retail formula (including zero-radius collapse when
/// centers coincide because `Vec3::normalized` returns `ZERO`).
#[must_use]
pub fn sphere_merge(s: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    let d = Vec3::new(
        s.center.x - b.center.x,
        s.center.y - b.center.y,
        s.center.z - b.center.z,
    );
    let n = d.normalized();
    let ra = f64::from(s.radius);
    let p1x = ((f64::from(n.x) * ra) as f32) + s.center.x;
    let p1y = ((f64::from(n.y) * ra) as f32) + s.center.y;
    let p1z = ra * f64::from(n.z) + f64::from(s.center.z);
    let rb = f64::from(b.radius);
    let p2x = b.center.x - ((f64::from(n.x) * rb) as f32);
    let p2y = b.center.y - ((f64::from(n.y) * rb) as f32);
    let p2z = f64::from(b.center.z) - rb * f64::from(n.z);

    let sx = f64::from(p2x) + f64::from(p1x);
    let sy = p1y + p2y;
    let sz = (p1z + p2z) as f32;
    let h = 0.5_f32;
    let center = Vec3::new(
        (sx * f64::from(h)) as f32,
        (f64::from(sy) * f64::from(h)) as f32,
        (f64::from(sz) * f64::from(h)) as f32,
    );
    let e = Vec3::new(p1x - p2x, p1y - p2y, (p1z - p2z) as f32);
    let radius = (e.length() * f64::from(h)) as f32;
    BoundingSphere { center, radius }
}

/// Exact enclosing sphere union (never shrinks when one sphere lies inside another or centers coincide).
#[must_use]
pub fn exact_sphere_union(a: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    if a.radius <= 0.0 {
        return b;
    }
    if b.radius <= 0.0 {
        return a;
    }
    let diff = b.center - a.center;
    let d = diff.length() as f32;
    if d + b.radius <= a.radius {
        a
    } else if d + a.radius <= b.radius {
        b
    } else {
        let r = 0.5 * (d + a.radius + b.radius);
        let t = if d > 1e-6 { (r - a.radius) / d } else { 0.0 };
        BoundingSphere::new(a.center + diff.scale(t), r)
    }
}

/// Returns `true` when `a <= b` or either operand is `NaN`, matching legacy `!(a > b)`.
#[inline]
pub(crate) fn le_or_nan<T: PartialOrd>(a: T, b: T) -> bool {
    a.partial_cmp(&b).is_none_or(|o| o.is_le())
}

/// Returns `true` when `a >= b` or either operand is `NaN`, matching legacy `!(a < b)`.
#[inline]
pub(crate) fn ge_or_nan<T: PartialOrd>(a: T, b: T) -> bool {
    a.partial_cmp(&b).is_none_or(|o| o.is_ge())
}

/// Returns `true` when `a > b` or either operand is `NaN`, matching legacy `!(a <= b)`.
#[inline]
pub(crate) fn gt_or_nan<T: PartialOrd>(a: T, b: T) -> bool {
    a.partial_cmp(&b).is_none_or(|o| o.is_gt())
}
