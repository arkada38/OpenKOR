//! Retail-parity spatial collision, volume, ray, sphere-sweep, portal-crossing,
//! BSP plane-order, transform/instance hit dispatch, and terrain hook queries.
//!
//! Mirrors `Volume_Contains`, `Shape_SweepHit`, `Poly_SweepHit`,
//! `Poly_SweepEdges`, `Wall_SweepHit`, `Obj_RayHit`, `Face_RayHit`,
//! `SceneNode5fc2c0_Test`, `Slot_SegmentCast`, `Slot_CastRay`, `Sce_PlaneOrder`,
//! `Sce141_HitXform`, `SceneNode5f9b00_Hit`, and `Terrain_RayCallback`.

use openkor_formats::b3d::B3dInts3;
use openkor_math::{Mat3x4, Plane, PlaneIntersection, Vec3, safe_sqrt};
use openkor_terrain::{GridBounds, TILE_CELLS, TerrainCell};

use crate::graph::{PortalGeometry, SceneGraph, SceneNodeKind, ScenePolygon, SceneShape};
use crate::ids::{NodeId, ge_or_nan, gt_or_nan, le_or_nan};
use crate::transform::{MatrixMode, node_world_matrix};

// Exact retail IEEE-754 double constants from `src/engine/scene.cpp`.
const EPS_1E5: f64 = f64::from_bits(0x3ee4_f8b5_88e3_68f1); // 1e-5 (`g_ps64b748`)
const NEG_EPS_1E5: f64 = f64::from_bits(0xbee4_f8b5_88e3_68f1); // -1e-5 (`g_ps651710`)
const EPS_1E4: f64 = f64::from_bits(0x3f1a_36e2_eb1c_432d); // 1e-4 (`g_ps64b930`)
const ONE_PLUS_1E5: f64 = f64::from_bits(0x3ff0_000a_7c5a_c472); // 1.00001 (`g_ps652d00`)
const EPS_001: f64 = 0.001;
const EPS_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01 (`g_sh64b5a0`)

/// Retail query flag bits passed to `Slot_CastRay` / `CluNode_VHit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QueryFlags(pub u32);

impl QueryFlags {
    /// Bit 0 (`0x1`): inside proxy/trigger hit test (`Obj_RayHit` requires bits 0 and 2).
    pub const PROXY_INSIDE: u32 = 1;
    /// Bit 1 (`0x2`): sphere sweep of `radius` (enables edge/corner/cap sweeps and portal sphere margin).
    pub const SPHERE_SWEEP: u32 = 2;
    /// Bit 2 (`0x4`): test solid/dynamic shapes, instances, and callbacks.
    pub const HIT_DYNAMIC: u32 = 4;
    /// Bit 3 (`0x8`): keep nearest hit in `Slot_CastRay` instead of returning first hit.
    pub const NEAREST_HIT: u32 = 8;
    /// Bit 4 (`0x10`): clamp already-overlapping front-side sphere sweeps (`0 <= d + df < radius`,
    /// `vn < 0`) at `t = 0` so pushing into a `0.5 m` solid tree trunk cannot bypass collision.
    pub const CLAMP_OVERLAP: u32 = 16;

    #[must_use]
    pub const fn has(self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }

    #[must_use]
    pub const fn with(self, bit: u32) -> Self {
        Self(self.0 | bit)
    }
}

/// Terrain collision result returned by [`TerrainCollisionHook`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainHit {
    pub point: Vec3,
    pub normal: Vec3,
    pub info_a: i32,
    pub info_b: i32,
}

/// Callback hook invoked by kind-40 `Callback` nodes whose `event_fn` is
/// `"$$CollisionOfTerrain"` (`Terrain_RayCallback` in `src/truck/helicopter.cpp:4479`).
pub trait TerrainCollisionHook {
    fn segment_hit(&self, start: Vec3, end: Vec3, radius: f32) -> Option<TerrainHit>;
}

/// [`TerrainCollisionHook`] backed directly by `openkor_terrain::collision::segment_hits`.
pub struct Ht2TerrainHook<'a> {
    pub tiles: &'a [&'a [TerrainCell; TILE_CELLS]; 3],
    pub bounds: &'a GridBounds,
    pub probe_x: [f32; 3],
    pub probe_y: [f32; 3],
}

impl TerrainCollisionHook for Ht2TerrainHook<'_> {
    fn segment_hit(&self, start: Vec3, end: Vec3, radius: f32) -> Option<TerrainHit> {
        let hit = openkor_terrain::segment_hits(
            self.tiles,
            self.bounds,
            [start.x, start.y, start.z],
            [end.x, end.y, end.z],
            radius,
            self.probe_x,
            self.probe_y,
        )?;
        Some(TerrainHit {
            point: Vec3::new(hit.at[0], hit.at[1], hit.at[2]),
            normal: Vec3::new(hit.normal[0], hit.normal[1], hit.normal[2]),
            // Retail `Terrain_RayCallback` (`helicopter.cpp:4502-4503`): a=1, b=10.
            info_a: 1,
            info_b: 10,
        })
    }
}

/// Mutable spatial query state replacing `SceQuery208`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialQuery {
    pub radius: f32,
    /// Current world-to-node transform matrix (`SceQuery208::mat`, `+4`).
    pub mat: Mat3x4,
    pub start_pos: Vec3,
    pub end_pos: Vec3,
    /// Optional owner tag excluded from instance self-hits (`SceQuery208::pb120`).
    pub ignore_owner_tag: Option<u32>,
    /// Active per-instance switch slot override (`Car_546ad0`, `hit_%s/CollisionKey`).
    pub switch_override: Option<(NodeId, i32)>,
    /// Active enclosing instance node carrying multi-switch overrides (`Benzo*Key`, `RadarKey`).
    pub switch_override_inst: Option<NodeId>,
    /// Populated on hit (`SceQuery208` result fields).
    pub hit: SpatialHit,
}

/// Result fields populated on a [`SpatialQuery`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpatialHit {
    pub point: Vec3,
    pub normal: Vec3,
    pub hit_node: Option<NodeId>,
    pub hit_room: Option<NodeId>,
    pub hit_tag: Option<u32>,
    pub shape_kind: u32,
    pub sub_index: i32,
    pub info: Option<B3dInts3>,
    /// Populated by `SceneNode5fc2c0_Test` (`"<targetRoom>::<targetObj>"`) on cross-cluster portal crossing.
    pub hit_name: String,
    pub poly_tests: u32,
}

impl SpatialQuery {
    #[must_use]
    pub fn new(start_pos: Vec3, end_pos: Vec3, radius: f32) -> Self {
        Self {
            radius,
            mat: Mat3x4::IDENTITY,
            start_pos,
            end_pos,
            ignore_owner_tag: None,
            switch_override: None,
            switch_override_inst: None,
            hit: SpatialHit::default(),
        }
    }
}

/// Retail `Near3` (`src/engine/scene.cpp:326`): `true` when `a` lies within
/// `|c - b| + 0.001` of both `b` and `c`.
#[must_use]
pub fn near3(a: f32, b: f32, c: f32) -> bool {
    let t = (f64::from(c) - f64::from(b)).abs() + EPS_001;
    (f64::from(a) - f64::from(c)).abs() <= t && (f64::from(a) - f64::from(b)).abs() <= t
}

/// Retail `Volume_Contains` (`src/engine/scene.cpp:3229-3264`).
///
/// Kinds `0..=5`: `0` everywhere, `1`/`2` inside/outside sphere, `3`/`4`
/// inside/outside cylinder, `5` front of plane; `6`/`7` always `false`.
#[must_use]
pub fn volume_contains(shape: &SceneShape, p: Vec3) -> bool {
    match shape {
        SceneShape::Point => true,
        SceneShape::SphereInside { center, radius } => {
            let v = Vec3::new(p.x - center.x, p.y - center.y, p.z - center.z);
            le_or_nan(v.length(), f64::from(*radius))
        }
        SceneShape::SphereOutside { center, radius } => {
            let v = Vec3::new(p.x - center.x, p.y - center.y, p.z - center.z);
            v.length() > f64::from(*radius)
        }
        SceneShape::CylinderInside {
            origin,
            axis,
            radius,
            half_length,
        } => {
            let v = Vec3::new(p.x - origin.x, p.y - origin.y, p.z - origin.z);
            let t = f64::from(axis.z) * f64::from(v.z)
                + f64::from(axis.y) * f64::from(v.y)
                + f64::from(axis.x) * f64::from(v.x);
            if f64::from(*half_length) < t.abs() {
                return false;
            }
            let py = (t * f64::from(axis.y)) as f32;
            let pz = (t * f64::from(axis.z)) as f32;
            let w = Vec3::new(
                (f64::from(v.x) - t * f64::from(axis.x)) as f32,
                (f64::from(v.y) - f64::from(py)) as f32,
                (f64::from(v.z) - f64::from(pz)) as f32,
            );
            le_or_nan(w.length(), f64::from(*radius))
        }
        SceneShape::CylinderOutside {
            origin,
            axis,
            radius,
            half_length,
        } => {
            let v = Vec3::new(p.x - origin.x, p.y - origin.y, p.z - origin.z);
            let t = f64::from(axis.z) * f64::from(v.z)
                + f64::from(axis.y) * f64::from(v.y)
                + f64::from(axis.x) * f64::from(v.x);
            if f64::from(*half_length) < t.abs() {
                return true;
            }
            let q = Vec3::new(
                (t * f64::from(axis.x)) as f32,
                (t * f64::from(axis.y)) as f32,
                (t * f64::from(axis.z)) as f32,
            );
            let w = Vec3::new(v.x - q.x, v.y - q.y, v.z - q.z);
            w.length() > f64::from(*radius)
        }
        SceneShape::Plane(pl) => {
            f64::from(pl.normal.z) * f64::from(p.z)
                + f64::from(pl.normal.y) * f64::from(p.y)
                + f64::from(p.x) * f64::from(pl.normal.x)
                + f64::from(pl.d)
                > 0.0
        }
        SceneShape::Polygons(_) | SceneShape::WallChain(_) => false,
    }
}

/// Retail `Poly_SweepHit` (`src/engine/scene.cpp:3850-3925`).
///
/// On hit, writes the contact point into `*from` and the polygon normal into
/// `*to` and returns `true`.
pub fn poly_sweep_hit(
    flags: QueryFlags,
    poly: &ScenePolygon,
    from: &mut Vec3,
    to: &mut Vec3,
    radius: f32,
) -> bool {
    let vt = &poly.points;
    // Strip trailing vertices equal to `vt[0]` (retail `.b3d` closed-loop degenerate faces like
    // `[A, B, C, A]` in `room_al_012` or `[A, B, A]`): otherwise `(vt[cnt - 1] - p) x (vt[0] - p)`
    // is `(0, 0, 0)` and turns a degenerate face into an infinite invisible plane.
    let mut eff_cnt = vt.len();
    while eff_cnt > 0 && vt[eff_cnt - 1] == vt[0] {
        eff_cnt -= 1;
    }
    if eff_cnt < 3 {
        return false;
    }
    let vx = to.x - from.x;
    let vy = to.y - from.y;
    let vz = to.z - from.z;
    let n = poly.plane.normal;
    let d = poly.plane.d;
    let vn0 = f64::from(vz) * f64::from(n.z)
        + f64::from(vy) * f64::from(n.y)
        + f64::from(vx) * f64::from(n.x);
    if vn0 > EPS_1E5 {
        return false;
    }
    let df = f64::from(from.z) * f64::from(n.z)
        + f64::from(from.y) * f64::from(n.y)
        + f64::from(from.x) * f64::from(n.x);
    let p: Vec3;

    if flags.has(QueryFlags::SPHERE_SWEEP) {
        if f64::from(d) + df < NEG_EPS_1E5 {
            return false;
        }
        let dt = f64::from(to.x) * f64::from(n.x)
            + f64::from(n.z) * f64::from(to.z)
            + f64::from(n.y) * f64::from(to.y)
            + f64::from(d)
            - f64::from(radius);
        if dt > EPS_1E5 {
            return false;
        }
        let mut vn = vn0;
        if vn.abs() < EPS_1E5 {
            vn = if vn > 0.0 { EPS_1E5 } else { NEG_EPS_1E5 };
        }
        let t = -((f64::from(d) - f64::from(radius) + df) / vn) as f32;
        let (p_test, p_out) = if t < 0.0 && vn0 < 0.0 && flags.has(QueryFlags::CLAMP_OVERLAP) {
            // Sphere already overlaps the front side of the polygon (`0 <= d + df < radius`) and
            // is moving deeper (`vn < 0`): project onto the polygon plane for the containment test,
            // and return `*from - n * radius` (`t = 0`) so `record_contact` yields `share = 0.0`
            // and `depth = -vn > 0` instead of creeping forward into the trunk.
            let dist_to_plane = (f64::from(d) + df) as f32;
            (
                Vec3::new(
                    from.x - n.x * dist_to_plane,
                    from.y - n.y * dist_to_plane,
                    from.z - n.z * dist_to_plane,
                ),
                Vec3::new(
                    from.x - n.x * radius,
                    from.y - n.y * radius,
                    from.z - n.z * radius,
                ),
            )
        } else if !(0.0..=1.0).contains(&t) {
            return false;
        } else {
            let mut hit = Vec3::new(vx * t + from.x, vy * t + from.y, vz * t + from.z);
            hit -= Vec3::new(n.x * radius, n.y * radius, n.z * radius);
            (hit, hit)
        };
        p = p_out;

        let l = vt[eff_cnt - 1];
        let lx = l.x - p_test.x;
        let ly = l.y - p_test.y;
        let lz = l.z - p_test.z;
        let mut ax = vt[0].x - p_test.x;
        let mut ay = vt[0].y - p_test.y;
        let mut az = vt[0].z - p_test.z;
        let cx = ly * az - lz * ay;
        let cy = lz * ax - az * lx;
        let cz = ay * lx - ly * ax;
        for &b in &vt[1..eff_cnt] {
            let bx = b.x - p_test.x;
            let by = b.y - p_test.y;
            let bz = b.z - p_test.z;
            let x = f64::from(bz) * f64::from(ay) - f64::from(by) * f64::from(az);
            let y = f64::from(az) * f64::from(bx) - f64::from(bz) * f64::from(ax);
            let z = f64::from(by) * f64::from(ax) - f64::from(ay) * f64::from(bx);
            if z * f64::from(cz) + y * f64::from(cy) + x * f64::from(cx) < 0.0 {
                return false;
            }
            ax = bx;
            ay = by;
            az = bz;
        }
    } else {
        if df + f64::from(d) < NEG_EPS_1E5 {
            return false;
        }
        let dt = f64::from(n.x) * f64::from(to.x)
            + f64::from(n.z) * f64::from(to.z)
            + f64::from(n.y) * f64::from(to.y)
            + f64::from(d);
        if dt > EPS_1E5 {
            return false;
        }
        let t = if vn0.abs() < EPS_1E4 {
            0.5_f64
        } else {
            -(df + f64::from(d)) / vn0
        };
        if t > ONE_PLUS_1E5 || t < NEG_EPS_1E5 {
            return false;
        }
        p = Vec3::new(
            (f64::from(vx) * t + f64::from(from.x)) as f32,
            (f64::from(vy) * t + f64::from(from.y)) as f32,
            (f64::from(vz) * t + f64::from(from.z)) as f32,
        );
        let ex = f64::from(p.x) - f64::from(poly.center.x);
        let ey = f64::from(p.y) - f64::from(poly.center.y);
        let ez = f64::from(p.z) - f64::from(poly.center.z);
        if poly.radius < safe_sqrt(ex * ex + ey * ey + ez * ez) {
            return false;
        }
        let fx = vt[0].x - p.x;
        let fy = vt[0].y - p.y;
        let fz = vt[0].z - p.z;
        let l = vt[eff_cnt - 1];
        let lx = l.x - p.x;
        let ly = l.y - p.y;
        let lz = l.z - p.z;
        let cx = fz * ly - fy * lz;
        let cy = lz * fx - fz * lx;
        let cz = fy * lx - ly * fx;
        for i in 1..eff_cnt {
            let e0 = Vec3::new(vt[i - 1].x - p.x, vt[i - 1].y - p.y, vt[i - 1].z - p.z);
            let e1 = Vec3::new(vt[i].x - p.x, vt[i].y - p.y, vt[i].z - p.z);
            let c = e0.cross(e1);
            if f64::from(cx) * f64::from(c.x)
                + f64::from(cz) * f64::from(c.z)
                + f64::from(cy) * f64::from(c.y)
                < NEG_EPS_1E5
            {
                return false;
            }
        }
    }

    *from = p;
    *to = n;
    true
}

/// Retail `Poly_SweepEdges` (`src/engine/scene.cpp:3941-4020`).
pub fn poly_sweep_edges(poly: &ScenePolygon, from: &mut Vec3, to: &mut Vec3, radius: f32) -> bool {
    poly_sweep_edges_inner(poly, from, to, radius, false)
}

fn poly_sweep_edges_inner(
    poly: &ScenePolygon,
    from: &mut Vec3,
    to: &mut Vec3,
    radius: f32,
    clamp_overlap: bool,
) -> bool {
    let cnt = poly.points.len();
    if cnt == 0 {
        return false;
    }
    let v = Vec3::new(to.x - from.x, to.y - from.y, to.z - from.z);
    let n = poly.plane.normal;
    let d = poly.plane.d;
    if f64::from(v.z) * f64::from(n.z)
        + f64::from(v.y) * f64::from(n.y)
        + f64::from(v.x) * f64::from(n.x)
        > EPS_1E5
    {
        return false;
    }
    if f64::from(n.z) * f64::from(from.z)
        + f64::from(n.y) * f64::from(from.y)
        + f64::from(from.x) * f64::from(n.x)
        + f64::from(d)
        < NEG_EPS_1E5
    {
        return false;
    }
    if f64::from(to.x) * f64::from(n.x)
        + f64::from(to.z) * f64::from(n.z)
        + f64::from(to.y) * f64::from(n.y)
        + f64::from(d)
        - f64::from(radius)
        > EPS_1E5
    {
        return false;
    }

    let r_f64 = f64::from(radius);
    let r2 = r_f64 * r_f64;
    let len = v.length();
    let dir = v.normalized();
    let vt = &poly.points;

    for i in 0..cnt {
        let j = if i + 1 < cnt { i + 1 } else { 0 };
        let e = Vec3::new(vt[j].x - vt[i].x, vt[j].y - vt[i].y, vt[j].z - vt[i].z);
        let ed = e.normalized();
        let dd = f64::from(ed.x) * f64::from(dir.x)
            + f64::from(ed.z) * f64::from(dir.z)
            + f64::from(ed.y) * f64::from(dir.y);
        let a = f64::from(dir.x) * f64::from(dir.x)
            + f64::from(dir.y) * f64::from(dir.y)
            + f64::from(dir.z) * f64::from(dir.z)
            - dd * dd;
        let wx = from.x - vt[i].x;
        let wy = from.y - vt[i].y;
        let wz = from.z - vt[i].z;
        let we = f64::from(wx) * f64::from(ed.x)
            + f64::from(wz) * f64::from(ed.z)
            + f64::from(wy) * f64::from(ed.y);
        let b = (f64::from(wx) * f64::from(dir.x)
            + f64::from(wz) * f64::from(dir.z)
            + f64::from(wy) * f64::from(dir.y))
            * 2.0
            - we * dd * 2.0;
        let c = f64::from(wy) * f64::from(wy)
            + f64::from(wz) * f64::from(wz)
            + f64::from(wx) * f64::from(wx)
            - we * we
            - r2;
        let b2 = b * b;
        let ac = c * a * 4.0;
        if le_or_nan(b2, ac) {
            continue;
        }
        let sq = safe_sqrt(b2 - ac);
        let a2 = a + a;
        let mut t = (-b - sq) / a2;
        let mut tb = (sq - b) / a2;
        if tb < t {
            core::mem::swap(&mut t, &mut tb);
        }
        let clamped_edge = clamp_overlap && a > 0.0 && c < 0.0 && t < 0.0 && tb > 0.0;
        if clamped_edge {
            t = 0.0;
        } else if t < 0.0 || t > len {
            continue;
        }
        let ft = t as f32;
        let hp = Vec3::new(
            dir.x * ft + from.x,
            dir.y * ft + from.y,
            dir.z * ft + from.z,
        );
        let rel = Vec3::new(hp.x - vt[i].x, hp.y - vt[i].y, hp.z - vt[i].z);
        let proj = (f64::from(rel.x) * f64::from(ed.x)
            + f64::from(rel.z) * f64::from(ed.z)
            + f64::from(rel.y) * f64::from(ed.y)) as f32;
        if proj < 0.0 || e.length() < f64::from(proj) {
            continue;
        }
        if clamped_edge {
            let perp = Vec3::new(
                rel.x - ed.x * proj,
                rel.y - ed.y * proj,
                rel.z - ed.z * proj,
            );
            if perp.dot(dir) >= 0.0 {
                continue;
            }
            let raw_nn = perp.normalized();
            let nn = if raw_nn == Vec3::ZERO { -dir } else { raw_nn };
            *to = nn;
            *from = hp - Vec3::new(radius * nn.x, radius * nn.y, radius * nn.z);
            return true;
        }
        // Preserves retail 2003 quirk (`scene.cpp:3990-3992`): omits `vt[i]` in `off`.
        let ft2 = Vec3::new(ed.x * proj, ed.y * proj, ed.z * proj);
        let off = Vec3::new(hp.x - ft2.x, hp.y - ft2.y, hp.z - ft2.z);
        let nn = off.normalized();
        *to = nn;
        *from = hp - Vec3::new(radius * nn.x, radius * nn.y, radius * nn.z);
        return true;
    }

    for &c0 in vt {
        let w = Vec3::new(from.x - c0.x, from.y - c0.y, from.z - c0.z);
        let b = (f64::from(w.z) * f64::from(dir.z)
            + f64::from(w.y) * f64::from(dir.y)
            + f64::from(w.x) * f64::from(dir.x))
            * 2.0;
        let c = (*from - c0).dot(w) - r2;
        let b2 = b * b;
        let c4 = c * 4.0;
        if b2 < c4 {
            continue;
        }
        let sq = safe_sqrt(b2 - c4);
        let mut t = ((-b - sq) * 0.5) as f32;
        let tb = ((-b + sq) * 0.5) as f32;
        let clamped_vert = clamp_overlap && c < 0.0 && t < 0.0 && tb > 0.0;
        if clamped_vert {
            if (*from - c0).dot(dir) >= 0.0 {
                continue;
            }
            t = 0.0;
        } else if t < 0.0 || gt_or_nan(f64::from(t), len) {
            continue;
        }
        let hp = *from + dir.scale(t);
        let raw_nn = (hp - c0).normalized();
        let nn = if clamped_vert && raw_nn == Vec3::ZERO {
            -dir
        } else {
            raw_nn
        };
        *to = nn;
        *from = hp - nn.scale(radius);
        return true;
    }

    false
}

/// Retail `Wall_SweepHit` (`src/engine/scene.cpp:4065-4179`).
pub fn wall_sweep_hit(
    flags: QueryFlags,
    a_in: Vec3,
    b_in: Vec3,
    from: &mut Vec3,
    to: &mut Vec3,
    radius: f32,
) -> bool {
    let e = Vec3::new(a_in.x - b_in.x, a_in.y - b_in.y, a_in.z - b_in.z);
    // Up vector in retail HT2 is `(0, 0, 1)`.
    let n = Vec3::new(e.y, -e.x, 0.0).normalized();
    let mut d0 = (f64::from(-n.x) * f64::from(a_in.x)
        + f64::from(-n.z) * f64::from(a_in.z)
        + f64::from(-n.y) * f64::from(a_in.y)) as f32;

    let f2 = Vec3::new(from.x, from.y, 0.0);
    let t2 = Vec3::new(to.x, to.y, 0.0);
    let a2 = Vec3::new(a_in.x, a_in.y, 0.0);
    let b2 = Vec3::new(b_in.x, b_in.y, 0.0);

    let v = Vec3::new(t2.x - f2.x, t2.y - f2.y, 0.0);
    if f64::from(v.x) * f64::from(n.x) + f64::from(v.y) * f64::from(n.y) > EPS_1E5 {
        return false;
    }
    if f64::from(n.x) * f64::from(f2.x) + f64::from(f2.y) * f64::from(n.y) + f64::from(d0)
        < NEG_EPS_1E5
    {
        return false;
    }

    if flags.has(QueryFlags::SPHERE_SWEEP) {
        d0 -= radius;
        if f64::from(n.x) * f64::from(t2.x) + f64::from(t2.y) * f64::from(n.y) + f64::from(d0)
            > EPS_1E5
        {
            return false;
        }
        let vn = f64::from(v.x) * f64::from(n.x) + f64::from(v.y) * f64::from(n.y);
        let (c_pt, t) = if vn.abs() < EPS_1E4 {
            let x = f64::from(n.x) * f64::from(t2.x)
                + f64::from(t2.y) * f64::from(n.y)
                + f64::from(d0)
                + f64::from(radius);
            let q = Vec3::new(
                (f64::from(n.x) * x) as f32,
                (f64::from(n.y) * x) as f32,
                (f64::from(n.z) * x) as f32,
            );
            (Vec3::new(t2.x - q.x, t2.y - q.y, t2.z - q.z), 1.0_f32)
        } else {
            let num =
                f64::from(n.x) * f64::from(f2.x) + f64::from(f2.y) * f64::from(n.y) + f64::from(d0);
            let t = -(num / vn) as f32;
            if ge_or_nan(t, 1.0) {
                return false;
            }
            let p = Vec3::new(v.x * t + f2.x, v.y * t + f2.y, v.z * t + f2.z);
            let nr = Vec3::new(n.x * radius, n.y * radius, n.z * radius);
            (Vec3::new(p.x - nr.x, p.y - nr.y, p.z - nr.z), t)
        };
        let seg_len = ((b2 - a2).length() + f64::from(radius)) as f32;
        if (c_pt - a2).length() < f64::from(seg_len) && (c_pt - b2).length() < f64::from(seg_len) {
            let z = (to.z - from.z) * t + from.z;
            *from = Vec3::new(c_pt.x, c_pt.y, z);
            *to = n;
            return true;
        }

        // Endpoint caps (`scene.cpp:4117-4156`): C++ `Wl2_Cross` accepts both Inside (1) and Outside (2),
        // relying on explicit distance checks below; retail returns `a2`/`b2` with `z = 0.0`.
        let dir = (f2 - t2).normalized();
        let pl_a = Plane::new(dir, -dir.dot(a2) as f32);
        let ft_dist = (f2 - t2).length();
        if let PlaneIntersection::Inside(hit_c) | PlaneIntersection::Outside(hit_c) =
            pl_a.intersect_segment(f2, t2)
            && (hit_c - a2).length() < f64::from(radius)
            && ft_dist > f64::from((hit_c - f2).length() as f32)
            && ft_dist > f64::from((hit_c - t2).length() as f32)
            && n.dot(t2) + f64::from(d0) + f64::from(radius) > 0.0
        {
            *from = a2;
            *to = n;
            return true;
        }
        let pl_b = Plane::new(dir, -dir.dot(b2) as f32);
        if let PlaneIntersection::Inside(hit_c) | PlaneIntersection::Outside(hit_c) =
            pl_b.intersect_segment(f2, t2)
            && (hit_c - b2).length() < f64::from(radius)
            && ft_dist > f64::from((hit_c - f2).length() as f32)
            && ft_dist > f64::from((hit_c - t2).length() as f32)
            && n.dot(t2) + f64::from(d0) + f64::from(radius) > 0.0
        {
            *from = b2;
            *to = n;
            return true;
        }
        return false;
    }

    if t2.dot(n) + f64::from(d0) > EPS_1E5 {
        return false;
    }
    let vn = (t2 - f2).dot(n);
    let t = if vn.abs() < EPS_1E4 {
        0.5_f32
    } else {
        -((f2.dot(n) + f64::from(d0)) / vn) as f32
    };
    if f64::from(t) < NEG_EPS_1E5 || f64::from(t) > ONE_PLUS_1E5 {
        return false;
    }
    let c_pt = f2 + (t2 - f2).scale(t);
    let lim = (b2 - a2).length() + EPS_1E5;
    if (c_pt - a2).length() > lim || (c_pt - b2).length() > lim {
        return false;
    }
    let z = (to.z - from.z) * t + from.z;
    *from = Vec3::new(c_pt.x, c_pt.y, z);
    *to = n;
    true
}

/// Retail `Shape_SweepHit` (`src/engine/scene.cpp:4618-4878`), covering all 8
/// shape kinds (`0..=7`). Returns `0` on miss, `1` on primitive hit, or
/// `index + 1` on polygon/wall-chain hit.
pub fn shape_sweep_hit(
    shape: &SceneShape,
    flags: QueryFlags,
    p: &mut Vec3,
    n: &mut Vec3,
    radius: f32,
) -> i32 {
    let m = if flags.has(QueryFlags::SPHERE_SWEEP) {
        radius
    } else {
        0.0
    };
    match shape {
        SceneShape::Point => {
            *n = (*p - *n).normalized();
            1
        }
        SceneShape::SphereInside { center, radius: sr } => {
            let big_r = (f64::from(m) + f64::from(*sr)) as f32;
            if n.nearly_equal(*p) {
                if ge_or_nan((*n - *center).length(), f64::from(big_r) + EPS_1E5) {
                    return 0;
                }
                *p = *n;
                *n = (*p - *center).normalized();
                return 1;
            }
            let dir = (*n - *p).normalized();
            let vx = f64::from(p.x) - f64::from(center.x);
            let vy = f64::from(p.y) - f64::from(center.y);
            let vz = f64::from(p.z) - f64::from(center.z);
            let b = ((vx * f64::from(dir.x) + vz * f64::from(dir.z) + vy * f64::from(dir.y)) * 2.0)
                as f32;
            let c = (vx * vx + vy * vy + vz * vz - f64::from(big_r) * f64::from(big_r)) as f32;
            let bb = f64::from(b) * f64::from(b);
            let ac = f64::from(c) * 4.0;
            if bb < ac {
                return 0;
            }
            let t = ((-f64::from(b) - safe_sqrt(bb - ac)) * 0.5) as f32;
            if t < 0.0 || (*n - *p).length() < f64::from(t) {
                return 0;
            }
            *p = dir.scale(t) + *p;
            *n = (*p - *center).normalized();
            *p -= n.scale(m);
            1
        }
        SceneShape::SphereOutside { center, radius: sr } => {
            let big_r = (f64::from(*sr) - f64::from(m)) as f32;
            let lim = f64::from(big_r) - EPS_1E5;
            if (*n - *center).length() < lim {
                return 0;
            }
            if n.nearly_equal(*p) {
                if le_or_nan((*n - *center).length(), lim) {
                    return 0;
                }
                *p = *n;
                *n = (*p - *center).normalized();
                return 1;
            }
            let dir = (*n - *p).normalized();
            let v = *p - *center;
            let b = ((f64::from(v.z) * f64::from(dir.z)
                + f64::from(v.y) * f64::from(dir.y)
                + f64::from(dir.x) * f64::from(v.x))
                * 2.0) as f32;
            let c = v.dot(v) - f64::from(big_r) * f64::from(big_r);
            let bb = (f64::from(b) * f64::from(b)) as f32;
            let ac = c * 4.0;
            if f64::from(bb) < ac {
                return 0;
            }
            let t = ((safe_sqrt(f64::from(bb) - ac) - f64::from(b)) * 0.5) as f32;
            if t < 0.0 || (*n - *p).length() < f64::from(t) {
                return 0;
            }
            *p += dir.scale(t);
            let u = (*p - *center).normalized();
            *n = -u;
            *p -= n.scale(m);
            1
        }
        SceneShape::CylinderInside {
            origin,
            axis,
            radius: cr,
            half_length,
        } => {
            let big_r = (f64::from(m) + f64::from(*cr)) as f32;
            let big_h = (f64::from(m) + f64::from(*half_length)) as f32;
            let dir = (*n - *p).normalized();
            let ad = axis.dot(dir);
            let a = (dir.dot(dir) - ad * ad) as f32;
            let v = *p - *origin;
            let av = axis.dot(v);
            let b = (v.dot(dir) * 2.0 - av * ad * 2.0) as f32;
            let c = (v.dot(v) - av * av - f64::from(big_r) * f64::from(big_r)) as f32;
            let bb = f64::from(b) * f64::from(b);
            let ac = f64::from(a) * f64::from(c) * 4.0;
            if le_or_nan(bb, ac) {
                return 0;
            }
            let t = ((-f64::from(b) - safe_sqrt(bb - ac)) / (f64::from(a) + f64::from(a))) as f32;
            let q = dir.scale(t) + *p;
            let h = axis.dot(q - *origin) as f32;
            if f64::from(big_h) > f64::from(h).abs() && t > 0.0 && (*n - *p).length() > f64::from(t)
            {
                let proj_pt = axis.scale(h) + *origin;
                *n = (q - proj_pt).normalized();
                *p = q - n.scale(m);
                return 1;
            }
            // Cylinder caps
            let d_vec = *n - *p;
            if d_vec.dot(*axis).abs() < EPS_1E4 {
                return 0;
            }
            let dir_a = dir.dot(*axis);
            let neg_ac = (-*axis).dot(*origin) as f32;
            let pa = p.dot(*axis);
            let t1 = -((pa + (f64::from(neg_ac) - f64::from(big_h))) / dir_a) as f32;
            let t2 = ((axis.dot(*origin) - f64::from(big_h)) - pa) / dir_a;
            let (tt, cap_n) = if t1 < 0.0 {
                if t2 < 0.0 {
                    return 0;
                }
                (t2 as f32, -*axis)
            } else if t2 > 0.0 && t2 < f64::from(t1) {
                (t2 as f32, -*axis)
            } else {
                (t1, *axis)
            };
            if (*n - *p).length() < f64::from(tt) {
                return 0;
            }
            let q2 = *p + dir.scale(tt);
            let hh = (q2 - *origin).dot(*axis) as f32;
            let radial = (q2 - axis.scale(hh)) - *origin;
            if radial.length() > f64::from(big_r) {
                return 0;
            }
            *n = cap_n;
            *p = q2 - n.scale(m);
            1
        }
        SceneShape::CylinderOutside {
            origin,
            axis,
            radius: cr,
            half_length,
        } => {
            let big_r = (f64::from(*cr) - f64::from(m)) as f32;
            let big_h = (f64::from(*half_length) - f64::from(m)) as f32;
            let h0 = axis.dot(*p - *origin) as f32;
            if h0 > big_h {
                return 0;
            }
            let h1 = axis.dot(*n - *origin) as f32;
            let dh = (f64::from(h1) - f64::from(h0)) as f32;
            if f64::from(dh).abs() > EPS_1E5 {
                for k in 0..2 {
                    let lim = if k == 0 { big_h } else { -big_h };
                    let crossed = if k == 0 { h1 > big_h } else { h1 < lim };
                    if !crossed {
                        continue;
                    }
                    let e = (*n - *p).scale((f64::from(lim) - f64::from(h0)) as f32);
                    let f = Vec3::new(
                        (f64::from(e.x) / f64::from(dh)) as f32,
                        (f64::from(e.y) / f64::from(dh)) as f32,
                        (f64::from(e.z) / f64::from(dh)) as f32,
                    );
                    let q = f + *p;
                    let ah = axis.scale(h0);
                    if ge_or_nan(((q - *origin) - ah).length(), f64::from(big_r)) {
                        continue;
                    }
                    *n = if k == 0 { -*axis } else { *axis };
                    *p = q - n.scale(m);
                    return 1;
                }
            }
            if le_or_nan(((*n - *origin) - axis.scale(h1)).length(), f64::from(big_r)) {
                return 0;
            }
            let dir = (*n - *p).normalized();
            let ad = axis.dot(dir);
            let a = (dir.dot(dir) - ad * ad) as f32;
            if f64::from(a).abs() < EPS_1E5 {
                return 0;
            }
            let v = *p - *origin;
            let av = axis.dot(v);
            let b = (v.dot(dir) * 2.0 - av * ad * 2.0) as f32;
            let c = (v.dot(v) - av * av - f64::from(big_r) * f64::from(big_r)) as f32;
            let bb = f64::from(b) * f64::from(b);
            let ac = f64::from(a) * f64::from(c) * 4.0;
            if bb < ac {
                return 0;
            }
            let t = ((safe_sqrt(bb - ac) - f64::from(b)) / (f64::from(a) + f64::from(a))) as f32;
            if t < 0.0 || (*n - *p).length() < f64::from(t) {
                return 0;
            }
            *p = dir.scale(t) + *p;
            let v2 = *p - *origin;
            let u = v2 - axis.scale(axis.dot(v2) as f32);
            *n = -u.normalized();
            *p -= n.scale(m);
            1
        }
        SceneShape::Plane(pl) => {
            let d_vec = *n - *p;
            let dn = d_vec.dot(pl.normal);
            if dn > 0.0 {
                return 0;
            }
            let t = if dn.abs() < EPS_1E4 {
                if (n.dot(pl.normal) + f64::from(pl.d)).abs() > EPS_01 {
                    return 0;
                }
                0.5_f32
            } else {
                let k = p.dot(pl.normal) + (f64::from(pl.d) - f64::from(m));
                let t = -(k / dn) as f32;
                if t <= 0.0 || ge_or_nan(t, 1.0) {
                    return 0;
                }
                t
            };
            let q = *p + d_vec.scale(t);
            *n = pl.normal;
            *p = q - n.scale(m);
            1
        }
        SceneShape::Polygons(polys) => {
            for (i, poly) in polys.iter().enumerate() {
                if poly_sweep_hit(flags, poly, p, n, radius) {
                    return (i + 1) as i32;
                }
            }
            if flags.has(QueryFlags::SPHERE_SWEEP) {
                let clamp_overlap = flags.has(QueryFlags::CLAMP_OVERLAP);
                for (i, poly) in polys.iter().enumerate() {
                    if poly_sweep_edges_inner(poly, p, n, radius, clamp_overlap) {
                        return (i + 1) as i32;
                    }
                }
            }
            0
        }
        SceneShape::WallChain(pts) => {
            for i in 0..pts.len().saturating_sub(1) {
                if wall_sweep_hit(flags, pts[i], pts[i + 1], p, n, radius) {
                    return (i + 1) as i32;
                }
            }
            0
        }
    }
}

/// Retail `Face_RayHit` + `SceneNode5fc2c0_Test` (`src/engine/scene.cpp:2093-2103, 4237-4301`).
///
/// Cross-cluster portals (`resolved_target == None`) write `"targetRoom::targetObj"`
/// into `query.hit.hit_name` and return **`0`** so `cast_ray_slot` continues
/// testing solid geometry in the current room.
#[allow(clippy::too_many_arguments)]
pub fn face_ray_hit(
    graph: &SceneGraph,
    portal_id: NodeId,
    portal: &PortalGeometry,
    node_flags: u32,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
    depth: usize,
) -> u32 {
    if portal.mirror || (node_flags & 1) != 0 {
        return 0;
    }
    if query.start_pos.nearly_equal(query.end_pos) {
        return 0;
    }
    let a = query.start_pos.transform_point(&query.mat);
    let b = query.end_pos.transform_point(&query.mat);
    let dx = f64::from(b.x) - f64::from(a.x);
    let dy = f64::from(b.y) - f64::from(a.y);
    let dz = f64::from(b.z) - f64::from(a.z);
    let n = portal.normal;
    let den = dz * f64::from(n.z) + dy * f64::from(n.y) + dx * f64::from(n.x);
    if den < 0.0 || le_or_nan(den, EPS_1E5) {
        return 0;
    }
    let pt = portal.corners[0];
    let reach = portal.corners[2];
    let base = f64::from(pt.z) * f64::from(n.z)
        + f64::from(pt.y) * f64::from(n.y)
        + f64::from(pt.x) * f64::from(n.x);
    let t = -((f64::from(n.z) * f64::from(a.z)
        + f64::from(n.y) * f64::from(a.y)
        + f64::from(n.x) * f64::from(a.x)
        - base)
        / den);
    if t > NEG_EPS_1E5 && t < ONE_PLUS_1E5 {
        let h = Vec3::new(
            ((f64::from(dx as f32) * t) as f32) + a.x,
            ((f64::from(dy as f32) * t) as f32) + a.y,
            ((f64::from(dz as f32) * t) as f32) + a.z,
        );
        if near3(h.x, pt.x, reach.x) && near3(h.y, pt.y, reach.y) && near3(h.z, pt.z, reach.z) {
            let Some(target) = portal.resolved_target else {
                // `SceneNode5fc2c0_Test` (`scene.cpp:2093-2103`): writes `room::obj` and returns 0.
                if let Some(ref tr) = portal.target_room {
                    query.hit.hit_name = format!("{tr}::{}", portal.target_obj);
                } else {
                    query.hit.hit_name.clear();
                }
                return 0;
            };
            if target == portal_id {
                return 0;
            }
            let res = cast_ray_node_inner(graph, target, flags, query, terrain, depth + 1);
            if (res & 2) == 0 {
                query.hit.hit_room = Some(target);
            }
            return res | 2;
        }
    }

    let Some(target) = portal.resolved_target else {
        return 0;
    };
    if !flags.has(QueryFlags::SPHERE_SWEEP) || target == portal_id {
        return 0;
    }
    let num = f64::from(n.y) * f64::from(a.y)
        + f64::from(n.z) * f64::from(a.z)
        + f64::from(n.x) * f64::from(a.x)
        - base
        + f64::from(query.radius);
    let mut t2 = -(num / den);
    if t2 < 0.0 {
        t2 = 0.0;
    } else if t2 > 1.0 {
        return 0;
    }
    let g = Vec3::new(
        a.x + (f64::from(b.x - a.x) * t2) as f32,
        a.y + (f64::from(b.y - a.y) * t2) as f32,
        a.z + (f64::from(b.z - a.z) * t2) as f32,
    );
    let h = Vec3::new(
        g.x + (f64::from(n.x) * f64::from(query.radius)) as f32,
        g.y + (f64::from(n.y) * f64::from(query.radius)) as f32,
        g.z + (f64::from(n.z) * f64::from(query.radius)) as f32,
    );
    if near3(h.x, pt.x, reach.x) && near3(h.y, pt.y, reach.y) && near3(h.z, pt.z, reach.z) {
        // Sphere-margin hit returns `res` directly without `| 2` (`scene.cpp:4299`).
        return cast_ray_node_inner(graph, target, flags, query, terrain, depth + 1);
    }
    0
}

/// Retail `Slot_CastRay` (`src/engine/scene.cpp:4467-4537`).
///
/// Without `NEAREST_HIT` (bit 3), returns the first non-zero child hit.
/// With `NEAREST_HIT`, compares inverse-transformed hit distances against
/// `start_pos` (`best_dist = 1_000_000.0`) for `res & 1` hits, while `res & 2`
/// unconditionally overwrites `best` and `best_res` matching `scene.cpp:4527-4531`.
pub fn cast_ray_slot(
    graph: &SceneGraph,
    node_id: NodeId,
    slot_idx: usize,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
) -> u32 {
    cast_ray_slot_inner(graph, node_id, slot_idx, flags, query, terrain, 0)
}

fn cast_ray_slot_inner(
    graph: &SceneGraph,
    node_id: NodeId,
    slot_idx: usize,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
    depth: usize,
) -> u32 {
    if depth >= 64 {
        return 0;
    }
    let Some(children) = graph.node(node_id).and_then(|n| n.slots.get(slot_idx)) else {
        return 0;
    };

    if !flags.has(QueryFlags::NEAREST_HIT) {
        for &child in children {
            let res = cast_ray_node_inner(graph, child, flags, query, terrain, depth + 1);
            if res != 0 {
                return res;
            }
        }
        return 0;
    }

    let save = query.clone();
    let mut best = query.clone();
    let mut best_res = 0u32;
    let mut best_dist = 1_000_000.0_f64;

    for &child in children {
        let res = cast_ray_node_inner(graph, child, flags, query, terrain, depth + 1);
        if (res & 1) != 0 {
            let inv = query.mat.inverse();
            let world_hit = query.hit.point.transform_point(&inv);
            let dist = (query.start_pos - world_hit).length();
            if (best_res & 1) == 0 || dist < best_dist {
                best_dist = dist;
                best = query.clone();
                best_res = res;
            }
        }
        if (res & 2) != 0 {
            best = query.clone();
            best_res = res;
        }
        *query = save.clone();
    }

    *query = best;
    best_res
}

/// Retail `Slot_SegmentCast` (`src/engine/scene.cpp:5889-5936`).
pub fn slot_segment_cast(
    graph: &SceneGraph,
    node_id: NodeId,
    shape: &SceneShape,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
) -> u32 {
    slot_segment_cast_inner(graph, node_id, shape, flags, query, terrain, 0)
}

fn slot_segment_cast_inner(
    graph: &SceneGraph,
    node_id: NodeId,
    shape: &SceneShape,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
    depth: usize,
) -> u32 {
    let a = query.start_pos.transform_point(&query.mat);
    let b = query.end_pos.transform_point(&query.mat);
    let mut a1 = a;
    let mut b1 = b;
    let mut b2 = b;
    let mut a2 = a;
    let crosses = shape_sweep_hit(shape, flags, &mut a1, &mut b1, query.radius) != 0
        || shape_sweep_hit(shape, flags, &mut b2, &mut a2, query.radius) != 0;
    let a_inside = volume_contains(shape, a);
    let case_id = if crosses {
        if a_inside { 1 } else { 2 }
    } else if a_inside {
        3
    } else {
        0
    };

    match case_id {
        0 => cast_ray_slot_inner(graph, node_id, 1, flags, query, terrain, depth + 1),
        3 => cast_ray_slot_inner(graph, node_id, 0, flags, query, terrain, depth + 1),
        1 => {
            let h = cast_ray_slot_inner(graph, node_id, 0, flags, query, terrain, depth + 1);
            if h != 0 && volume_contains(shape, query.hit.point) {
                return h;
            }
            let h = cast_ray_slot_inner(graph, node_id, 1, flags, query, terrain, depth + 1);
            if h != 0 && !volume_contains(shape, query.hit.point) {
                return h;
            }
            0
        }
        _ => {
            let h = cast_ray_slot_inner(graph, node_id, 1, flags, query, terrain, depth + 1);
            if h != 0 && !volume_contains(shape, query.hit.point) {
                return h;
            }
            let h = cast_ray_slot_inner(graph, node_id, 0, flags, query, terrain, depth + 1);
            if h != 0 && volume_contains(shape, query.hit.point) {
                return h;
            }
            0
        }
    }
}

/// Retail `Sce_PlaneOrder` (`src/engine/scene.cpp:1703-1728`).
pub fn plane_order_hit(
    graph: &SceneGraph,
    node_id: NodeId,
    plane: Plane,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
) -> u32 {
    plane_order_hit_inner(graph, node_id, plane, flags, query, terrain, 0)
}

fn plane_order_hit_inner(
    graph: &SceneGraph,
    node_id: NodeId,
    plane: Plane,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
    depth: usize,
) -> u32 {
    let r = cast_ray_slot_inner(graph, node_id, 1, flags, query, terrain, depth + 1);
    if r != 0 {
        return r;
    }
    let p = query.start_pos.transform_point(&query.mat);
    let d = f64::from(p.y) * f64::from(plane.normal.y)
        + f64::from(p.z) * f64::from(plane.normal.z)
        + f64::from(p.x) * f64::from(plane.normal.x)
        + f64::from(plane.d);
    let first = if d > 0.0 { 0 } else { 2 };
    let r = cast_ray_slot_inner(graph, node_id, first, flags, query, terrain, depth + 1);
    if r != 0 {
        return r;
    }
    cast_ray_slot_inner(graph, node_id, 2 - first, flags, query, terrain, depth + 1)
}

/// Dispatches a spatial query (`CluNode_VHit`) against any node in `graph`.
pub fn cast_ray_node(
    graph: &SceneGraph,
    node_id: NodeId,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
) -> u32 {
    cast_ray_node_inner(graph, node_id, flags, query, terrain, 0)
}

fn cast_ray_node_inner(
    graph: &SceneGraph,
    node_id: NodeId,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
    depth: usize,
) -> u32 {
    if depth >= 64 {
        return 0;
    }
    let Some(node) = graph.node(node_id) else {
        return 0;
    };
    if node.is_hidden() {
        return 0;
    }

    match &node.kind {
        SceneNodeKind::Room { .. }
        | SceneNodeKind::SortedGroup
        | SceneNodeKind::MidGroup { .. }
        | SceneNodeKind::Matrix { .. }
        | SceneNodeKind::Light { .. }
        | SceneNodeKind::EnvFog { .. }
        | SceneNodeKind::Lod { .. } => {
            cast_ray_slot_inner(graph, node_id, 0, flags, query, terrain, depth + 1)
        }
        SceneNodeKind::NamedGroup { target_node, .. }
        | SceneNodeKind::VertexGroup1 {
            hit_node: target_node,
            ..
        } => {
            // `Sce_EventToTarget` (`scene.cpp:1323-1346`): when `!(flags & 1) && (flags & 4)`
            // and a proxy target is bound, delegates with `flags | 1` and does NOT fall back.
            if !flags.has(QueryFlags::PROXY_INSIDE)
                && flags.has(QueryFlags::HIT_DYNAMIC)
                && let Some(target) = *target_node
            {
                return cast_ray_node_inner(
                    graph,
                    target,
                    flags.with(QueryFlags::PROXY_INSIDE),
                    query,
                    terrain,
                    depth + 1,
                );
            }
            cast_ray_slot_inner(graph, node_id, 0, flags, query, terrain, depth + 1)
        }
        SceneNodeKind::TransformGroup {
            world_node,
            hit_node,
            hit_tag,
            ..
        }
        | SceneNodeKind::VertexGroup2 {
            world_node,
            hit_node,
            hit_tag,
            ..
        } => hit_xform_inner(
            graph,
            node_id,
            *world_node,
            *hit_node,
            *hit_tag,
            flags,
            query,
            terrain,
            depth,
        ),
        SceneNodeKind::Instance {
            transform_node,
            target_node,
            owner_tag,
            hit_switch,
            switch_overrides,
            split_piece,
            ..
        } => {
            if *split_piece
                || !flags.has(QueryFlags::HIT_DYNAMIC)
                || (owner_tag.is_some() && *owner_tag == query.ignore_owner_tag)
            {
                return 0;
            }
            let Some(target) = *target_node else {
                return 0;
            };
            let saved_mat = query.mat;
            let saved_sw = query.switch_override;
            let saved_inst = query.switch_override_inst;
            if let Some(ov) = *hit_switch {
                query.switch_override = Some(ov);
            }
            if !switch_overrides.is_empty() {
                query.switch_override_inst = Some(node_id);
            }
            if let Some(xid) = *transform_node {
                let (w, mode) = node_world_matrix(graph, xid);
                let inv = w.inverse();
                match mode {
                    MatrixMode::WorldOnly => query.mat = inv,
                    MatrixMode::Local => query.mat = query.mat.mul_mat(&inv),
                    MatrixMode::ParentComposed => {}
                }
            }
            let r = cast_ray_node_inner(graph, target, flags, query, terrain, depth + 1);
            query.switch_override = saved_sw;
            query.switch_override_inst = saved_inst;
            if r == 0 {
                query.mat = saved_mat;
                return 0;
            }
            query.hit.hit_tag = *owner_tag;
            r
        }
        SceneNodeKind::Switch {
            active_slot,
            refer_node,
            ..
        } => {
            let mut idx = *active_slot;
            if let Some(ref_id) = *refer_node
                && let Some(SceneNodeKind::Switch { active_slot: s, .. }) =
                    graph.node(ref_id).map(|n| &n.kind)
            {
                idx = *s;
            }
            if let Some(ov_slot) = graph.resolve_instance_switch_override(
                query.switch_override_inst,
                node_id,
                *refer_node,
            ) {
                idx = ov_slot;
            }
            if let Some((ov_id, ov_slot)) = query.switch_override
                && (ov_id == node_id || *refer_node == Some(ov_id))
            {
                idx = ov_slot;
            }
            if idx < 0 {
                return 0;
            }
            let slot_idx = (idx as usize).min(node.slots.len());
            cast_ray_slot_inner(graph, node_id, slot_idx, flags, query, terrain, depth + 1)
        }
        SceneNodeKind::PlaneOrder { plane } => {
            plane_order_hit_inner(graph, node_id, *plane, flags, query, terrain, depth)
        }
        SceneNodeKind::VolumeSplit { shape } => {
            slot_segment_cast_inner(graph, node_id, shape, flags, query, terrain, depth)
        }
        SceneNodeKind::Trigger { shape, info } => {
            if !flags.has(QueryFlags::PROXY_INSIDE) || !flags.has(QueryFlags::HIT_DYNAMIC) {
                return 0;
            }
            let mut p1 = query.start_pos.transform_point(&query.mat);
            let mut p2 = query.end_pos.transform_point(&query.mat);
            if let SceneShape::Polygons(polys) = shape {
                query.hit.poly_tests = query.hit.poly_tests.saturating_add(polys.len() as u32);
            }
            let h = shape_sweep_hit(shape, flags, &mut p1, &mut p2, query.radius);
            if h == 0 {
                return 0;
            }
            query.hit.hit_node = Some(node_id);
            query.hit.shape_kind = shape.kind_code();
            query.hit.sub_index = h;
            query.hit.info = Some(info.clone());
            query.hit.point = p1;
            query.hit.normal = p2;
            1
        }
        SceneNodeKind::Portal(portal) => face_ray_hit(
            graph, node_id, portal, node.flags, flags, query, terrain, depth,
        ),
        SceneNodeKind::Callback {
            event_fn,
            target_node,
            ..
        } => {
            // `Sce_5f35c0` (`scene.cpp:1304-1319`): requires `HIT_DYNAMIC` (bit 2).
            // `event_fn` dispatches even when `PROXY_INSIDE` is set; `target` skips when `PROXY_INSIDE`.
            if !flags.has(QueryFlags::HIT_DYNAMIC) {
                return 0;
            }
            if let Some(ev) = event_fn {
                if ev == "$$CollisionOfTerrain"
                    && let Some(hook) = terrain
                    && let Some(th) = hook.segment_hit(query.start_pos, query.end_pos, query.radius)
                {
                    query.hit.hit_node = Some(node_id);
                    query.hit.point = th.point;
                    query.hit.normal = th.normal;
                    query.hit.shape_kind = 8;
                    query.hit.sub_index = 1;
                    query.hit.info = Some(B3dInts3 {
                        a: th.info_a,
                        b: th.info_b,
                        values: Vec::new(),
                    });
                    return 1;
                }
                return 0;
            }
            if flags.has(QueryFlags::PROXY_INSIDE) {
                return 0;
            }
            if let Some(target) = *target_node {
                return cast_ray_node_inner(
                    graph,
                    target,
                    flags.with(QueryFlags::PROXY_INSIDE),
                    query,
                    terrain,
                    depth + 1,
                );
            }
            0
        }
        SceneNodeKind::Mesh { .. }
        | SceneNodeKind::SoundSource { .. }
        | SceneNodeKind::Billboard { .. }
        | SceneNodeKind::FlatFaceChain { .. }
        | SceneNodeKind::SpriteLod { .. }
        | SceneNodeKind::PointCloud { .. } => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn hit_xform_inner(
    graph: &SceneGraph,
    node_id: NodeId,
    world_node: Option<NodeId>,
    hit_node: Option<NodeId>,
    hit_tag: u32,
    flags: QueryFlags,
    query: &mut SpatialQuery,
    terrain: Option<&dyn TerrainCollisionHook>,
    depth: usize,
) -> u32 {
    let saved_mat = query.mat;
    if let Some(xid) = world_node {
        let (w, mode) = node_world_matrix(graph, xid);
        let inv = w.inverse();
        match mode {
            MatrixMode::WorldOnly => query.mat = inv,
            MatrixMode::Local => query.mat = query.mat.mul_mat(&inv),
            MatrixMode::ParentComposed => {}
        }
    }
    let r = if flags.has(QueryFlags::PROXY_INSIDE) {
        cast_ray_slot_inner(graph, node_id, 0, flags, query, terrain, depth + 1)
    } else if let Some(target) = hit_node
        && flags.has(QueryFlags::HIT_DYNAMIC)
    {
        let res = cast_ray_node_inner(
            graph,
            target,
            flags.with(QueryFlags::PROXY_INSIDE),
            query,
            terrain,
            depth + 1,
        );
        if (res & 1) != 0 {
            query.hit.hit_tag = Some(hit_tag);
            return res;
        }
        res
    } else {
        cast_ray_slot_inner(graph, node_id, 0, flags, query, terrain, depth + 1)
    };
    if (r & 1) == 0 {
        query.mat = saved_mat;
    }
    r
}

/// Retail maximum number of sharp-point obstacle groups collected per query (`Enum_56f3f0`).
pub const MAX_SHARP_POINTS: usize = 30;

/// Single sharp-point or sharp-sphere obstacle group returned by [`SceneGraph::query_sharp_points`]
/// (`Enum_56f3f0` + `Enum_56f650` + `Enum_SharpCallback`, `src/truck/helicopter.cpp:351-377, 4329-4381`).
#[derive(Debug, Clone, PartialEq)]
pub struct SharpPointHit {
    pub node: NodeId,
    pub frame_node: Option<NodeId>,
    pub frame_world_mat: Mat3x4,
    pub points: Vec<Vec3>,
    /// Retail `tn->info.a` (`flag` output of `Enum_56f650`).
    pub is_sphere_flag: i32,
    /// Retail `tn->info.b * 0.01` (`rad` output of `Enum_56f650`).
    pub radius: f64,
    /// Retail `tn->info.values[1..]` (`faces` / `f2` payload words of `Enum_56f650`).
    pub extra_words: Vec<i32>,
}

impl SceneGraph {
    /// Enumerates up to [`MAX_SHARP_POINTS`] (`30`) `"sharp*"` wall-chain triggers within
    /// `radius + trigger_radius` of `center`, matching `Enum_56f3f0` + `Enum_56f650` +
    /// `Enum_SharpCallback` + `Sce_Visit` (`helicopter.cpp:351-377, 4329-4381`, `scene.cpp:1745-1753`).
    #[must_use]
    pub fn query_sharp_points(
        &self,
        root: NodeId,
        center: Vec3,
        radius: f32,
    ) -> Vec<SharpPointHit> {
        let mut results = Vec::new();
        let mut current_instance_frame: Option<NodeId> = None;
        self.visit_sharp_points(
            root,
            center,
            radius,
            &mut current_instance_frame,
            None,
            &mut results,
            0,
        );
        results
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_sharp_points(
        &self,
        node_id: NodeId,
        center: Vec3,
        radius: f32,
        current_instance_frame: &mut Option<NodeId>,
        switch_inst: Option<NodeId>,
        results: &mut Vec<SharpPointHit>,
        depth: usize,
    ) {
        if depth > 64 {
            return;
        }
        let Some(node) = self.node(node_id) else {
            return;
        };

        // Retail `Sce_Visit` (`scene.cpp:1745-1753`): callback returns slot index `>= 0`
        // to visit only that slot, or `< 0` (`-1`) to visit ALL child slots.
        let slot_choice: i32 = if (node.flags & 1) != 0 || results.len() >= MAX_SHARP_POINTS {
            -1
        } else {
            match &node.kind {
                SceneNodeKind::Trigger {
                    shape: SceneShape::WallChain(pts),
                    info,
                } if node.name.starts_with("sharp")
                    && !pts.is_empty()
                    && !info.values.is_empty() =>
                {
                    // Resolve frame node: TransformGroup parent uses its `world_node` (or identity if None);
                    // otherwise use current enclosing Instance frame.
                    let parent_node = node.parent.and_then(|p| self.node(p));
                    let frame_node = match parent_node {
                        Some(p) => match &p.kind {
                            SceneNodeKind::TransformGroup { world_node, .. } => *world_node,
                            _ => *current_instance_frame,
                        },
                        None => *current_instance_frame,
                    };
                    let frame_world_mat = frame_node
                        .map(|fr| node_world_matrix(self, fr).0)
                        .unwrap_or(Mat3x4::IDENTITY);
                    let m = &frame_world_mat.m;
                    let c = pts[0];
                    let wx = f64::from(m[0]) * f64::from(c.x)
                        + f64::from(m[6]) * f64::from(c.z)
                        + f64::from(m[3]) * f64::from(c.y)
                        + f64::from(m[9]);
                    let wy = (f64::from(m[1]) * f64::from(c.x)
                        + f64::from(m[7]) * f64::from(c.z)
                        + f64::from(m[4]) * f64::from(c.y)
                        + f64::from(m[10])) as f32;
                    let wz = (f64::from(m[2]) * f64::from(c.x)
                        + f64::from(m[8]) * f64::from(c.z)
                        + f64::from(m[5]) * f64::from(c.y)
                        + f64::from(m[11])) as f32;
                    let d = Vec3::new(
                        (wx - f64::from(center.x)) as f32,
                        (f64::from(wy) - f64::from(center.y)) as f32,
                        (f64::from(wz) - f64::from(center.z)) as f32,
                    );
                    let trig_r = f32::from_bits(info.values[0] as u32);
                    let l = d.length();
                    if le_or_nan(l, f64::from(radius) + f64::from(trig_r)) {
                        results.push(SharpPointHit {
                            node: node_id,
                            frame_node,
                            frame_world_mat,
                            points: pts.clone(),
                            is_sphere_flag: info.a,
                            radius: f64::from(info.b) * 0.01,
                            extra_words: info.values[1..].to_vec(),
                        });
                    }
                    -1
                }
                SceneNodeKind::Instance {
                    transform_node,
                    target_node,
                    switch_overrides,
                    ..
                } => {
                    if (node.flags & 8) == 0
                        && let Some(target) = *target_node
                    {
                        *current_instance_frame = *transform_node;
                        let next_inst = if switch_overrides.is_empty() {
                            switch_inst
                        } else {
                            Some(node_id)
                        };
                        self.visit_sharp_points(
                            target,
                            center,
                            radius,
                            current_instance_frame,
                            next_inst,
                            results,
                            depth + 1,
                        );
                        // Retail `helicopter.cpp:4370`: unconditionally clears `g_ec6f34c4 = 0`.
                        *current_instance_frame = None;
                    }
                    -1
                }
                SceneNodeKind::Switch {
                    active_slot,
                    refer_node,
                    ..
                } => {
                    if node.slots.is_empty() {
                        -1
                    } else {
                        // Retail `Enum_SharpCallback` (`helicopter.cpp:4375`):
                        // `sw->ptr60 ? sw->ptr60->i56 : sw->i56`, overridden per instance (`Hel_573630`).
                        let raw_idx = self
                            .resolve_instance_switch_override(switch_inst, node_id, *refer_node)
                            .unwrap_or_else(|| {
                                refer_node
                                    .and_then(|r| match self.node(r).map(|rn| &rn.kind) {
                                        Some(SceneNodeKind::Switch {
                                            active_slot: rs, ..
                                        }) => Some(*rs),
                                        _ => None,
                                    })
                                    .unwrap_or(*active_slot)
                            });
                        if raw_idx >= node.slots.len() as i32 {
                            (node.slots.len() - 1) as i32
                        } else {
                            raw_idx
                        }
                    }
                }
                _ => -1,
            }
        };

        if slot_choice >= 0 {
            if let Some(children) = node.slots.get(slot_choice as usize) {
                for &child in children {
                    self.visit_sharp_points(
                        child,
                        center,
                        radius,
                        current_instance_frame,
                        switch_inst,
                        results,
                        depth + 1,
                    );
                }
            }
        } else {
            for children in &node.slots {
                for &child in children {
                    self.visit_sharp_points(
                        child,
                        center,
                        radius,
                        current_instance_frame,
                        switch_inst,
                        results,
                        depth + 1,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod sharp_retail_tests {
    use std::path::PathBuf;

    use openkor_vfs::HostFs;

    use super::*;

    #[test]
    fn retail_b3d_sharp_points_subtree_and_overlay_sizes_work() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("game");
        if !game_dir.join("ENV").join("ap.b3d").is_file() {
            return;
        }
        let fs = HostFs::with_root(&game_dir);
        let mut graph = SceneGraph::new();
        graph
            .mount_cluster_from_vfs(&fs, "ap", "ENV/ap.b3d", Some("ENV/ap.res"), None)
            .unwrap();
        let _trucks = graph
            .mount_cluster_from_vfs(
                &fs,
                "trucks",
                "COMMON/TRUCKS.B3D",
                Some("COMMON/TRUCKS.RES"),
                Some("COMMON/TRUCKS.OVL"),
            )
            .unwrap();

        // Verify `query_sharp_points` hits actual retail B3D WallChain triggers (`raw_kind == 20`)
        // across rooms of `ENV/ap.b3d` with a wide probe radius.
        let mut total_hits = 0usize;
        for &room in graph.rooms() {
            let hits = graph.query_sharp_points(room, Vec3::ZERO, 100_000.0);
            total_hits += hits.len();
            if let Some(rn) = graph.node(room)
                && rn.name.len() >= 4
            {
                let road_name = format!("road{}", &rn.name[4..]);
                if let Some(found) = graph.find_in_subtree(room, &road_name) {
                    assert_eq!(graph.node(found).unwrap().name, road_name);
                }
            }
        }
        assert!(
            total_hits > 0,
            "expected retail sharp-point triggers in ENV/ap.b3d (regression check for raw_kind bug)"
        );

        // Verify `COMMON/TRUCKS.OVL` produced non-zero overlay sizes.
        let cl = graph
            .clusters()
            .iter()
            .find(|c| c.name == "trucks")
            .unwrap();
        assert!(
            !cl.overlay_sizes.is_empty(),
            "expected non-empty overlay_sizes from COMMON/TRUCKS.OVL"
        );
    }

    #[test]
    fn poly_sweep_clamp_overlap_blocks_already_touching_sphere_trunks() {
        // Front hull face on plane `y = 3.46` with outward normal `(0, 1, 0)`.
        let mut poly = ScenePolygon::from_points(vec![
            Vec3::new(-1.2, 3.46, 0.5),
            Vec3::new(1.2, 3.46, 0.5),
            Vec3::new(1.2, 3.46, 3.0),
            Vec3::new(-1.2, 3.46, 3.0),
        ]);
        poly.plane = Plane {
            normal: Vec3::new(0.0, 1.0, 0.0),
            d: -3.46,
        };
        let radius = 0.5_f32;
        // Trunk sphere center 0.4999 m in front of the hull (`0.0001 m` inside `radius = 0.5 m`),
        // moving deeper into the hull (`-Y`).
        let mut from_legacy = Vec3::new(0.0, 3.9599, 1.5);
        let mut to_legacy = Vec3::new(0.0, 3.6599, 1.5);
        assert!(
            !poly_sweep_hit(
                QueryFlags(QueryFlags::SPHERE_SWEEP),
                &poly,
                &mut from_legacy,
                &mut to_legacy,
                radius,
            ),
            "legacy flag preserves retail behavior"
        );

        let mut from_clamped = Vec3::new(0.0, 3.9599, 1.5);
        let mut to_clamped = Vec3::new(0.0, 3.6599, 1.5);
        assert!(
            poly_sweep_hit(
                QueryFlags(QueryFlags::SPHERE_SWEEP | QueryFlags::CLAMP_OVERLAP),
                &poly,
                &mut from_clamped,
                &mut to_clamped,
                radius,
            ),
            "CLAMP_OVERLAP must catch front-side sphere overlap instead of phasing through"
        );
        // Output point satisfies `from_clamped + normal * radius == original_from` (`share == 0.0`).
        assert!((from_clamped.y + to_clamped.y * radius - 3.9599).abs() < 1e-4);

        // Edge overlap (trunk at top edge `z = 3.15`, `y = 3.80`, within `0.5 m` of edge `z = 3.0`).
        let mut ef = Vec3::new(0.0, 3.80, 3.15);
        let mut et = Vec3::new(0.0, 3.50, 3.15);
        assert!(poly_sweep_edges_inner(
            &poly, &mut ef, &mut et, radius, true
        ));
        assert!((ef.y + et.y * radius - 3.80).abs() < 1e-4);

        // Parallel slide (`vn0 == 0`) & tiny separating motion (`0 < vn0 <= 1e-5`) must NOT clamp.
        let mut pf = Vec3::new(0.0, 3.80, 1.5);
        let mut pt = Vec3::new(0.2, 3.80, 1.5);
        assert!(!poly_sweep_hit(
            QueryFlags(QueryFlags::SPHERE_SWEEP | QueryFlags::CLAMP_OVERLAP),
            &poly,
            &mut pf,
            &mut pt,
            radius,
        ));
        let mut sf = Vec3::new(0.0, 3.960_002, 1.5);
        let mut st = Vec3::new(0.0, 3.960_004, 1.5);
        assert!(!poly_sweep_hit(
            QueryFlags(QueryFlags::SPHERE_SWEEP | QueryFlags::CLAMP_OVERLAP),
            &poly,
            &mut sf,
            &mut st,
            radius,
        ));

        // Vertex overlap (near corner `(1.2, 3.46, 3.0)` moving deeper into corner, and separating).
        let mut vf = Vec3::new(1.45, 3.70, 3.20);
        let mut vt_in = Vec3::new(1.25, 3.45, 2.95);
        assert!(poly_sweep_edges_inner(
            &poly, &mut vf, &mut vt_in, radius, true
        ));
        assert!(vt_in.length() > 0.99);
        let mut vf_out = Vec3::new(1.45, 3.70, 3.20);
        let mut vt_out = Vec3::new(1.75, 3.95, 3.45);
        assert!(!poly_sweep_edges_inner(
            &poly,
            &mut vf_out,
            &mut vt_out,
            radius,
            true
        ));

        // Degenerate `< 1e-5` edge overlap must fall back to `-dir` (unit length, never zero/NaN).
        let mut df = Vec3::new(0.0, 3.46 + 1e-6, 3.0);
        let mut dt = Vec3::new(0.0, 3.16, 3.0);
        assert!(poly_sweep_edges_inner(
            &poly, &mut df, &mut dt, radius, true
        ));
        assert!((dt.length() - 1.0).abs() < 1e-4);

        // Sweeping nearly parallel to an angled edge 5 m away (`a < 0`, `c > 0`) must NEVER hit.
        let mut angled = ScenePolygon::from_points(vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 3.0, 0.0),
            Vec3::new(2.0, 3.0, 2.0),
            Vec3::new(0.0, 0.0, 2.0),
        ]);
        angled.plane = Plane {
            normal: Vec3::new(3.0, -2.0, 0.0).normalized(),
            d: 0.0,
        };
        let mut far_f = Vec3::new(5.0, -1.0, 0.0);
        let mut far_t = Vec3::new(7.0, 2.0, 0.0);
        assert!(!poly_sweep_edges_inner(
            &angled, &mut far_f, &mut far_t, radius, true
        ));
    }

    #[test]
    fn closed_loop_degenerate_quad_never_becomes_infinite_plane() {
        // Retail `ENV/al.b3d` (`room_al_012`) encodes some off-road triangles as 4-vertex closed
        // loops `[A, B, C, A]` where `vt[3] == vt[0]`. Both `SPHERE_SWEEP` and thin-segment modes
        // must strip the trailing duplicate vertex so points outside the triangle never hit.
        let poly = ScenePolygon::from_points(vec![
            Vec3::new(-1957.0, -3150.0, 45.0),
            Vec3::new(-1958.8021, -3138.7031, 45.128_906),
            Vec3::new(-1961.4115, -3139.556, 44.872_906),
            Vec3::new(-1957.0, -3150.0, 45.0),
        ]);
        // 14 m east of the triangle on its extended plane (`z ~ 46.0`): must MISS in both modes.
        let mut sf = Vec3::new(-1944.5, -3144.3, 47.5);
        let mut st = Vec3::new(-1944.5, -3144.3, 44.5);
        assert!(!poly_sweep_hit(
            QueryFlags(QueryFlags::SPHERE_SWEEP),
            &poly,
            &mut sf,
            &mut st,
            0.0,
        ));
        let mut rf = Vec3::new(-1944.5, -3144.3, 47.5);
        let mut rt = Vec3::new(-1944.5, -3144.3, 44.5);
        assert!(!poly_sweep_hit(QueryFlags(0), &poly, &mut rf, &mut rt, 0.0));

        // Inside the triangle centroid: must still HIT cleanly in both modes.
        let cx = (-1957.0 - 1958.8021 - 1961.4115) / 3.0;
        let cy = (-3150.0 - 3138.7031 - 3139.556) / 3.0;
        let mut hf = Vec3::new(cx, cy, 47.0);
        let mut ht = Vec3::new(cx, cy, 43.0);
        assert!(poly_sweep_hit(
            QueryFlags(QueryFlags::SPHERE_SWEEP),
            &poly,
            &mut hf,
            &mut ht,
            0.0,
        ));
        let mut hrf = Vec3::new(cx, cy, 47.0);
        let mut hrt = Vec3::new(cx, cy, 43.0);
        assert!(poly_sweep_hit(
            QueryFlags(0),
            &poly,
            &mut hrf,
            &mut hrt,
            0.0
        ));

        // 2-vertex degenerate loops `[A, B, A]` and `[A, B, A, A]` have zero area and must never
        // register hits even when manually given a non-zero plane normal.
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(4.0, 0.0, 0.0);
        for pts in [vec![a, b, a], vec![a, b, a, a]] {
            let mut degen = ScenePolygon::from_points(pts);
            degen.plane = Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            };
            degen.radius = 100.0;
            let mut df = Vec3::new(1.0, 1.0, 2.0);
            let mut dt = Vec3::new(1.0, 1.0, -2.0);
            assert!(!poly_sweep_hit(
                QueryFlags(QueryFlags::SPHERE_SWEEP),
                &degen,
                &mut df,
                &mut dt,
                0.0,
            ));
            let mut drf = Vec3::new(1.0, 1.0, 2.0);
            let mut drt = Vec3::new(1.0, 1.0, -2.0);
            assert!(!poly_sweep_hit(
                QueryFlags(0),
                &degen,
                &mut drf,
                &mut drt,
                0.0,
            ));
        }
    }
}
