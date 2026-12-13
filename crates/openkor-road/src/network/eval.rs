//! Road position validation, ordering, keys, point/tangent evaluation, road parameters,
//! distances, node queries, and orientation matrices (`RoadNetwork`).

use openkor_math::{DVec3, safe_sqrt};

use crate::geometry::DMatrix;
use crate::graph::{PositionId, edge_end, edge_start, is_valid_node, is_valid_road};
use crate::poly::PI_RETAIL;
use crate::route::Hop;
use crate::{eq_or_unordered, lt_or_unordered};

use super::{
    AdvanceLines, RoadEdgeGeom, RoadNetwork, RoadObjectGeom, RoadParameters, RoadParametersKind,
    SpatialDiag,
};

/// Retail `Road_NearestNode` initial best distance (`0x476812f9cf7920e3`, ~1e36).
pub const NEAREST_NODE_INIT_BEST: f64 = f64::from_bits(0x4768_12f9_cf79_20e3);

/// Exact retail 2*pi constant (`6.283185307179586`).
const TAU_RETAIL: f64 = 2.0 * PI_RETAIL;

/// Retail distance helper with `(dy*dy + dz*dz) + dx*dx` summation order (`Distance`).
#[inline]
pub(super) fn dist_yzx(a: DVec3, b: DVec3) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    safe_sqrt((dy * dy + dz * dz) + dx * dx)
}

/// Constructs an orientation 4x3 matrix at `point` facing `dir` (`Ai_OrientationFrom`,
/// ).
///
/// Preserves exact retail normalization summation orders (`f`: `y,z,x`; `up`: `y,z,x`;
/// `side`: `x,y,z`) and row layout `[side, forward, up, point]`.
#[must_use]
pub fn orientation_from(point: DVec3, dir: DVec3) -> DMatrix {
    let inv = 1.0 / safe_sqrt((dir.y * dir.y + dir.z * dir.z) + dir.x * dir.x);
    let f = DVec3::new(inv * dir.x, dir.y * inv, dir.z * inv);
    let side_raw = f.cross(DVec3::AXIS_Z);
    let up_raw = side_raw.cross(f);
    let inv2 = 1.0 / safe_sqrt((up_raw.y * up_raw.y + up_raw.z * up_raw.z) + up_raw.x * up_raw.x);
    let up = DVec3::new(inv2 * up_raw.x, up_raw.y * inv2, up_raw.z * inv2);
    let inv3 = 1.0
        / safe_sqrt((side_raw.x * side_raw.x + side_raw.y * side_raw.y) + side_raw.z * side_raw.z);
    let side = DVec3::new(inv3 * side_raw.x, side_raw.y * inv3, side_raw.z * inv3);
    DMatrix {
        m: [
            [side.x, side.y, side.z],
            [f.x, f.y, f.z],
            [up.x, up.y, up.z],
            [point.x, point.y, point.z],
        ],
    }
}

/// Converts a double-precision 4x3 orientation matrix to 12 `f32` values (`Orientation_ToFloats`
/// / `Rec48_Construct`).
#[must_use]
pub fn orientation_to_f32(m: &DMatrix) -> [f32; 12] {
    [
        m.m[0][0] as f32,
        m.m[0][1] as f32,
        m.m[0][2] as f32,
        m.m[1][0] as f32,
        m.m[1][1] as f32,
        m.m[1][2] as f32,
        m.m[2][0] as f32,
        m.m[2][1] as f32,
        m.m[2][2] as f32,
        m.m[3][0] as f32,
        m.m[3][1] as f32,
        m.m[3][2] as f32,
    ]
}

impl RoadNetwork {
    #[inline]
    pub(super) fn get_edge(&self, road: i32) -> Option<&RoadEdgeGeom> {
        if road < 0 {
            return None;
        }
        self.edges.get(road as usize)
    }

    #[inline]
    pub(super) fn get_object(&self, road: i32, object: i32) -> Option<&RoadObjectGeom> {
        if object < 0 {
            return None;
        }
        self.get_edge(road)?.objects.get(object as usize)
    }

    /// Returns `true` iff `pos` passes retail `PositionValid` .
    #[must_use]
    pub fn position_valid(&self, pos: PositionId) -> bool {
        if !is_valid_road(pos.road, self.edge_count())
            && !is_valid_node(pos.node, self.node_count())
        {
            return false;
        }
        if lt_or_unordered(pos.t, -0.0002) || pos.t > 1.0002 {
            return false;
        }
        pos.segment >= 0 && pos.object >= 0
    }

    /// Emits retail `CheckPositionArg` / `AdvanceRoad_Check` diagnostics at `line` without OOB indexing.
    ///
    /// Preserves retail signed `segment < seg_count` check when `object` is in bounds (so a
    /// negative `segment` triggers only `InvalidPositionId`, not `InvalidPositionBounds`),
    /// while guarding `object < 0` safely against OOB reads.
    pub fn check_position_arg(
        &self,
        pos: PositionId,
        line: i32,
        mut on_diag: impl FnMut(SpatialDiag),
    ) {
        if !self.position_valid(pos) {
            on_diag(SpatialDiag::InvalidPositionId { line, pos });
        }
        if is_valid_road(pos.road, self.edge_count()) {
            let e = &self.edges[pos.road as usize];
            let obj_count = i32::try_from(e.objects.len()).unwrap_or(i32::MAX);
            let bounds_ok = if pos.object < 0 || pos.object >= obj_count {
                false
            } else {
                pos.segment < e.objects[pos.object as usize].shape.segment_count()
            };
            if !bounds_ok {
                on_diag(SpatialDiag::InvalidPositionBounds { line });
            }
        }
    }

    /// Returns `true` iff `lhs` precedes `rhs` along the same road edge (`Pos_Before`,
    /// ).
    pub fn pos_before(
        &self,
        lhs: PositionId,
        mut rhs: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> bool {
        if lhs.road == rhs.road
            && lhs.node == rhs.node
            && eq_or_unordered(lhs.t, rhs.t)
            && lhs.segment == rhs.segment
            && lhs.object == rhs.object
            && lhs.flags == rhs.flags
        {
            return false;
        }
        let mut r = lhs.road;
        if r == -1 {
            r = rhs.road;
        }
        if rhs.road == -1 {
            rhs.road = r;
        }
        if r == -1 || r != rhs.road {
            on_diag(SpatialDiag::InternalError {
                code: 100,
                line: 403,
                message: "Internal error 05491",
            });
            return false;
        }
        let Some(e) = self.get_edge(r) else {
            return false;
        };
        if rhs.node >= 0 && rhs.node == e.to_node {
            return true;
        }
        if rhs.node >= 0 && rhs.node == e.from_node {
            return false;
        }
        if lhs.node >= 0 && lhs.node == e.from_node {
            return true;
        }
        if lhs.node >= 0 && lhs.node == e.to_node {
            return false;
        }
        if lhs.object < rhs.object {
            return true;
        }
        if lhs.object > rhs.object {
            return false;
        }
        if lhs.segment < rhs.segment {
            return true;
        }
        if lhs.segment > rhs.segment {
            return false;
        }
        lt_or_unordered(lhs.t, rhs.t)
    }

    /// Returns `(room_id, module_id)` for `pos` (`Position_Keys`).
    ///
    /// When `pos.road == -1`, bypasses `position_valid` and returns `None` if `pos.node == -1`
    /// or the node's `(room_id, module_id)` otherwise. When `pos.road != -1`, emits line `11534`
    /// on invalid `PositionId` and reads the object's `(room_id, module_id)` safely.
    pub fn position_keys(
        &self,
        pos: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> Option<(i32, i32)> {
        if pos.road == -1 {
            if pos.node == -1 || pos.node < 0 {
                return None;
            }
            return self
                .nodes
                .get(pos.node as usize)
                .map(|n| (n.room_id, n.module_id));
        }
        if !self.position_valid(pos) {
            on_diag(SpatialDiag::InvalidPositionId { line: 11534, pos });
        }
        self.get_object(pos.road, pos.object)
            .map(|o| (o.room_id, o.module_id))
    }

    /// Returns the first node closer than `0.1` to `p` whose `flags & 8 == 0` (`Road_NodeAt`).
    #[must_use]
    pub fn node_at(&self, p: DVec3) -> Option<i32> {
        for (i, n) in self.nodes.iter().enumerate() {
            if lt_or_unordered(dist_yzx(p, n.pos), 0.1) && (n.flags & 8) == 0 {
                return Some(i as i32);
            }
        }
        None
    }

    /// Returns the index of the node nearest to `p` (`Road_NearestNode`), starting at
    /// `best = NEAREST_NODE_INIT_BEST` (`0x4768_12f9_cf79_20e3`) and `index = 0`.
    #[must_use]
    pub fn nearest_node(&self, p: DVec3) -> i32 {
        let mut best = NEAREST_NODE_INIT_BEST;
        let mut index = 0_i32;
        for (i, n) in self.nodes.iter().enumerate() {
            let d = dist_yzx(p, n.pos);
            if lt_or_unordered(d, best) {
                best = d;
                index = i as i32;
            }
        }
        index
    }

    /// Evaluates the 3D world point of `pos` (`Road_PointOf`).
    ///
    /// Branches on `pos.node != -1` (node position takes priority even if `pos.road != -1`).
    pub fn point_of(&self, pos: PositionId, mut on_diag: impl FnMut(SpatialDiag)) -> DVec3 {
        self.check_position_arg(pos, 14389, &mut on_diag);
        if pos.node != -1 {
            if pos.node < 0 {
                return DVec3::ZERO;
            }
            return self
                .nodes
                .get(pos.node as usize)
                .map_or(DVec3::ZERO, |n| n.pos);
        }
        self.get_object(pos.road, pos.object)
            .map_or(DVec3::ZERO, |o| o.shape.point_at(pos.t, pos.segment))
    }

    /// Evaluates `pos` as `[f32; 3]` (`Ai_GetCoordinatesPos`).
    ///
    /// Emits `check_position_arg` at `15378` before delegating to [`Self::point_of`] (`14389`).
    pub fn coordinates_f32(
        &self,
        pos: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> [f32; 3] {
        self.check_position_arg(pos, 15378, &mut on_diag);
        let pt = self.point_of(pos, &mut on_diag);
        [pt.x as f32, pt.y as f32, pt.z as f32]
    }

    /// Evaluates the road direction vector at `pos` (`Ai__GetTangent`).
    ///
    /// Branches on `pos.road != -1` (falling back to `(0, 1, 0)` when `pos.road == -1`),
    /// then negates all components when `pos.flags & 1 != 0`.
    pub fn tangent(&self, pos: PositionId, mut on_diag: impl FnMut(SpatialDiag)) -> DVec3 {
        self.check_position_arg(pos, 15353, &mut on_diag);
        let mut r = if pos.road != -1 {
            self.get_object(pos.road, pos.object)
                .map_or(DVec3::ZERO, |o| o.shape.tangent_at(pos.t, pos.segment))
        } else {
            DVec3::new(0.0, 1.0, 0.0)
        };
        if (pos.flags & 1) != 0 {
            r = DVec3::new(-r.x, -r.y, -r.z);
        }
        r
    }

    /// Evaluates the road tangent as `[f32; 3]` (`Ai_GetTangent`).
    ///
    /// Emits `check_position_arg` at `15371` before delegating to [`Self::tangent`] (`15353`).
    pub fn tangent_f32(&self, pos: PositionId, mut on_diag: impl FnMut(SpatialDiag)) -> [f32; 3] {
        self.check_position_arg(pos, 15371, &mut on_diag);
        let t = self.tangent(pos, &mut on_diag);
        [t.x as f32, t.y as f32, t.z as f32]
    }

    /// Evaluates local road parameters (`Road_GetRoadParameters`).
    pub fn road_parameters(
        &self,
        pos: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> RoadParameters<'_> {
        if pos.road == -1 {
            if pos.node == -1 || pos.node < 0 {
                return RoadParameters::default();
            }
            let Some(n) = self.nodes.get(pos.node as usize) else {
                return RoadParameters::default();
            };
            return RoadParameters {
                kind: RoadParametersKind::NodeOnly,
                room_id: n.room_id,
                module_id: n.module_id,
                room_name: n.room_name.as_deref(),
                module_name: n.module_name.as_deref(),
                ..RoadParameters::default()
            };
        }
        if !self.position_valid(pos) {
            on_diag(SpatialDiag::InvalidPositionId { line: 15320, pos });
        }
        let Some(edge) = self.get_edge(pos.road) else {
            return RoadParameters::default();
        };
        if pos.object < 0 {
            return RoadParameters::default();
        }
        let Some(obj) = edge.objects.get(pos.object as usize) else {
            return RoadParameters::default();
        };
        let mut flags = obj.flags;
        let [lo, hi] = obj.width_range;
        let len = obj.shape.segment_len(0.0, 0, pos.t, pos.segment);
        let part = len * (hi - lo);
        let width = part / obj.shape.total_len() + lo;
        let (room_name, module_name) = if obj.room_id >= 0 {
            self.rooms
                .get(obj.room_id as usize)
                .map_or((None, None), |r| {
                    (r.name.as_deref(), r.module_name.as_deref())
                })
        } else {
            (None, None)
        };
        if (edge.flags & 0x200) != 0 {
            flags &= !0x20;
        }
        RoadParameters {
            kind: RoadParametersKind::OnRoad,
            flags,
            width,
            param_a: obj.param_a,
            param_b: obj.param_b,
            surface_kind: obj.surface_kind,
            room_id: obj.room_id,
            module_id: obj.module_id,
            room_name,
            module_name,
        }
    }

    /// Sets or clears `pos.flags` bit 0 from the road's one-way flags `8`/`4`
    /// (`Ai_GetRightDirectionOf`).
    pub fn right_direction_of(
        &self,
        mut pos: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        self.check_position_arg(pos, 18145, &mut on_diag);
        let info = self.road_parameters(pos, &mut on_diag);
        if (info.flags & 8) != 0 {
            pos.flags |= 1;
        } else if (info.flags & 4) != 0 {
            pos.flags &= !1;
        }
        pos
    }

    /// Resolves a node-only position (`road == -1`) onto `edge`'s start or end position
    /// (`Road_PositionAtEnd` / `Edge_NodeToPosition`).
    fn resolve_node_on_edge(
        &self,
        edge: &RoadEdgeGeom,
        p: &mut PositionId,
        line: i32,
        msg: &'static str,
        on_diag: &mut impl FnMut(SpatialDiag),
    ) -> bool {
        if p.road != -1 {
            return true;
        }
        let nc = self.node_count();
        let ec = self.edge_count();
        if p.node >= 0 && p.node == edge.from_node {
            *p = edge_start(edge.id, edge.from_node, nc, ec, |d| {
                on_diag(SpatialDiag::Graph(d))
            });
            return true;
        }
        if p.node >= 0 && p.node == edge.to_node {
            let obj_count = i32::try_from(edge.objects.len()).unwrap_or(i32::MAX);
            let last_segs = edge.objects.last().map_or(0, |o| o.shape.segment_count());
            *p = edge_end(edge.id, edge.to_node, obj_count, last_segs, nc, ec, |d| {
                on_diag(SpatialDiag::Graph(d))
            });
            return true;
        }
        on_diag(SpatialDiag::InternalError {
            code: 100,
            line,
            message: msg,
        });
        false
    }

    /// Unweighted distance along `edge_id` between `a` and `b` in either order
    /// (`Road_DistanceBetween` + `Road_SpanLength`).
    pub fn distance_between(
        &self,
        edge_id: i32,
        mut a: PositionId,
        mut b: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> f64 {
        let Some(edge) = self.get_edge(edge_id) else {
            return 0.0;
        };
        let ok_a =
            self.resolve_node_on_edge(edge, &mut a, 2075, "Internal error 7644", &mut on_diag);
        let ok_b =
            self.resolve_node_on_edge(edge, &mut b, 2086, "Internal error 7645", &mut on_diag);
        if !ok_a || !ok_b {
            return 0.0;
        }
        if self.pos_before(a, b, &mut on_diag) {
            span_length(edge, a.t, a.segment, a.object, b.t, b.segment, b.object)
        } else {
            span_length(edge, b.t, b.segment, b.object, a.t, a.segment, a.object)
        }
    }

    /// Weighted (priced) distance along `edge_id` for `side` between `a` and `b` in either order
    /// (`Ai_EdgePricedLength` + `Edge_PricedRun`).
    pub fn edge_priced_length(
        &self,
        side: i32,
        edge_id: i32,
        mut a: PositionId,
        mut b: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> f64 {
        let Some(edge) = self.get_edge(edge_id) else {
            return 0.0;
        };
        let ok_a =
            self.resolve_node_on_edge(edge, &mut a, 2127, "Internal error 7644", &mut on_diag);
        let ok_b =
            self.resolve_node_on_edge(edge, &mut b, 2138, "Internal error 7645", &mut on_diag);
        if !ok_a || !ok_b {
            return 0.0;
        }
        if self.pos_before(a, b, &mut on_diag) {
            priced_run(
                edge, side, false, a.object, a.t, a.segment, b.object, b.t, b.segment,
            )
        } else {
            priced_run(
                edge, side, true, b.object, b.t, b.segment, a.object, a.t, a.segment,
            )
        }
    }

    /// Evaluates the double-precision orientation matrix at `pos` (`Ai_GetOrientation`,
    /// ).
    ///
    /// Preserves retail evaluation order: `15408` check -> `tangent` (`15353`) -> `point_of` (`14389`).
    pub fn orientation(&self, pos: PositionId, mut on_diag: impl FnMut(SpatialDiag)) -> DMatrix {
        self.check_position_arg(pos, 15408, &mut on_diag);
        let dir = self.tangent(pos, &mut on_diag);
        let pt = self.point_of(pos, &mut on_diag);
        orientation_from(pt, dir)
    }

    /// Evaluates the float orientation matrix at `pos` (`Ai_GetOrientationF`,
    /// ). Emits `15566` check before delegating to [`Self::orientation`].
    pub fn orientation_f32(
        &self,
        pos: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> [f32; 12] {
        self.check_position_arg(pos, 15566, &mut on_diag);
        let m = self.orientation(pos, &mut on_diag);
        orientation_to_f32(&m)
    }

    /// Core smoothed orientation body after caller validation (`15422`/`15425`), parameterized
    /// by a caller context and position stepper so `openkor-ai` can step via `advance_player_position`
    /// while sharing its diagnostic sink .
    pub fn orientation_smoothed_with_stepper<C>(
        &self,
        pos: PositionId,
        fallback_to_unsmoothed: bool,
        ctx: &mut C,
        mut step_fn: impl FnMut(&Self, &mut C, PositionId, &mut f64) -> PositionId,
        mut on_diag: impl FnMut(&mut C, SpatialDiag),
    ) -> DMatrix {
        if fallback_to_unsmoothed {
            return self.orientation(pos, |d| on_diag(ctx, d));
        }
        let mut steps = 15_i32;
        let mut step = 15.1_f64;
        let _ = step_fn(self, ctx, pos, &mut step);
        if !eq_or_unordered(step, 0.0) {
            let x = 15.0 - step;
            if 15.0 > x {
                steps = x as i32;
            }
        }
        step = -15.1_f64;
        let _ = step_fn(self, ctx, pos, &mut step);
        if !eq_or_unordered(step, 0.0) {
            let x = step + 15.0;
            if f64::from(steps) > x {
                steps = x as i32;
            }
        }
        if steps <= 0 {
            return self.orientation(pos, |d| on_diag(ctx, d));
        }

        let at = self.point_of(pos, |d| on_diag(ctx, d));
        let t = self.tangent(pos, |d| on_diag(ctx, d));
        let mut sum = t;
        let mut ring = [0.0_f64; 72];
        let mut head = 36_usize;
        let mut tail = 37_usize;
        ring[36] = t.y.atan2(t.x);

        for back in 0..2 {
            let mut cur = pos;
            if steps <= 1 {
                continue;
            }
            let dir = if back != 0 { -1.0 } else { 1.0 };
            for _ in 1..steps {
                let mut s = dir;
                cur = step_fn(self, ctx, cur, &mut s);
                if !eq_or_unordered(s, 0.0) {
                    break;
                }
                let u = self.tangent(cur, |d| on_diag(ctx, d));
                sum.x += u.x;
                sum.y += u.y;
                sum.z += u.z;
                let a = u.y.atan2(u.x);
                if back == 0 {
                    ring[tail] = a;
                    tail += 1;
                } else {
                    head -= 1;
                    ring[head] = a;
                }
            }
        }

        let mut avg = ring[head];
        let mut k = 1.0_f64;
        for &ang in &ring[(head + 1)..tail] {
            let mut a = ang;
            k += 1.0;
            let lim = avg + 0.01;
            while a.is_finite() && lim.is_finite() && a + PI_RETAIL < lim {
                a += TAU_RETAIL;
            }
            while a.is_finite() && lim.is_finite() && a - PI_RETAIL > lim {
                a -= TAU_RETAIL;
            }
            avg = (avg * (k - 1.0) + a) / k;
        }

        if head + 1 == tail || !eq_or_unordered(k, 0.0) {
            let inv = 1.0 / safe_sqrt((sum.x * sum.x + sum.y * sum.y) + sum.z * sum.z);
            sum.z *= inv;
        }
        let (s, c) = avg.sin_cos();
        let inv = 1.0 / safe_sqrt((c * c + s * s) + sum.z * sum.z);
        // Retail intentionally keeps `d.z = sum.z` unscaled by `inv` before `orientation_from`.
        let d = DVec3::new(inv * c, s * inv, sum.z);
        orientation_from(at, d)
    }

    /// Evaluates smoothed orientation along `hops` (`Ai_GetOrientationSmoothed`).
    pub fn orientation_smoothed(
        &self,
        hops: &[Hop],
        pos: PositionId,
        fallback_to_unsmoothed: bool,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> DMatrix {
        self.check_position_arg(pos, 15422, &mut on_diag);
        self.orientation_smoothed_with_stepper(
            pos,
            fallback_to_unsmoothed,
            &mut on_diag,
            |net, sink, cur, step| {
                net.advance_position_hops(hops, cur, step, AdvanceLines::HOPS, None, &mut *sink)
            },
            |sink, d| sink(d),
        )
    }

    /// Evaluates smoothed orientation as `[f32; 12]` (`Ai_GetOrientationSmoothedF`).
    /// Emits no extra pre-check before `orientation_smoothed`.
    pub fn orientation_smoothed_f32(
        &self,
        hops: &[Hop],
        pos: PositionId,
        fallback_to_unsmoothed: bool,
        on_diag: impl FnMut(SpatialDiag),
    ) -> [f32; 12] {
        let m = self.orientation_smoothed(hops, pos, fallback_to_unsmoothed, on_diag);
        orientation_to_f32(&m)
    }
}

/// Retail `Road_SpanLength` (`ai_world.cpp:16941`).
fn span_length(
    edge: &RoadEdgeGeom,
    t1: f64,
    s1: i32,
    o1: i32,
    mut t2: f64,
    mut s2: i32,
    mut o2: i32,
) -> f64 {
    let n = i32::try_from(edge.objects.len()).unwrap_or(i32::MAX);
    if n <= 0 {
        return 0.0;
    }
    if o2 == n {
        o2 = n - 1;
        s2 = edge.objects[o2 as usize].shape.segment_count() - 1;
        t2 = 0.0;
    }
    if o1 < 0 || o2 < 0 || o1 >= n || o2 >= n {
        return 0.0;
    }
    if o1 == o2 {
        return edge.objects[o1 as usize].shape.segment_len(t1, s1, t2, s2);
    }
    let first = &edge.objects[o1 as usize].shape;
    let last = first.segment_count() - 1;
    let mut sum = first.segment_len(t1, s1, 1.0, last);
    for i in (o1 + 1)..o2 {
        sum += edge.objects[i as usize].shape.total_len();
    }
    edge.objects[o2 as usize].shape.segment_len(0.0, 0, t2, s2) + sum
}

/// Retail `Edge_PricedRun` (`ai_world.cpp:13266`).
#[allow(clippy::too_many_arguments)]
fn priced_run(
    edge: &RoadEdgeGeom,
    side: i32,
    rev: bool,
    o0: i32,
    t0: f64,
    seg0: i32,
    mut o1: i32,
    mut t1: f64,
    mut seg1: i32,
) -> f64 {
    let n = i32::try_from(edge.objects.len()).unwrap_or(i32::MAX);
    if n <= 0 {
        return 0.0;
    }
    if o1 == n {
        o1 = n - 1;
        seg1 = edge.objects[o1 as usize].shape.segment_count() - 1;
        t1 = 0.0;
    }
    if o0 < 0 || o1 < 0 || o0 >= n || o1 >= n {
        return 0.0;
    }
    if o0 == o1 {
        let obj = &edge.objects[o0 as usize];
        let r = obj.shape.segment_len(t0, seg0, t1, seg1);
        return obj.price_factor(side, rev) * r;
    }
    let first = &edge.objects[o0 as usize];
    let last = first.shape.segment_count() - 1;
    let mut sum = first.shape.segment_len(t0, seg0, 1.0, last);
    sum *= first.price_factor(side, rev);
    for i in (o0 + 1)..o1 {
        let obj = &edge.objects[i as usize];
        let f = obj.price_factor(side, rev);
        sum += obj.shape.total_len() * f;
    }
    let end_obj = &edge.objects[o1 as usize];
    let r = end_obj.shape.segment_len(0.0, 0, t1, seg1);
    end_obj.price_factor(side, rev) * r + sum
}

#[cfg(test)]
mod tests {
    use super::super::RoadObjectShape;
    use super::super::test_fixtures::build_sample_network;
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn validation_pos_before_keys_node_queries_point_and_tangent() {
        let mut net = build_sample_network();
        let mut diags = Vec::new();

        // node_at respects flags & 8, nearest_node uses NEAREST_NODE_INIT_BEST.
        assert_eq!(net.node_at(DVec3::new(0.05, 0.0, 0.0)), Some(0));
        net.nodes[0].flags |= 8;
        assert_eq!(net.node_at(DVec3::new(0.05, 0.0, 0.0)), None);
        assert_eq!(net.nearest_node(DVec3::new(19.0, 1.0, 0.0)), 1);
        assert_eq!(net.nearest_node(DVec3::new(20.0, 18.0, 0.0)), 2);

        // Position validation: negative segment with valid object fires ONLY InvalidPositionId.
        let neg_seg = PositionId {
            road: 0,
            node: -1,
            t: 0.5,
            segment: -1,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        net.check_position_arg(neg_seg, 14389, |d| diags.push(d));
        assert_eq!(
            diags,
            vec![SpatialDiag::InvalidPositionId {
                line: 14389,
                pos: neg_seg
            }]
        );
        // OOB segment fires InvalidPositionBounds without InvalidPositionId.
        diags.clear();
        let oob_seg = PositionId {
            road: 0,
            node: -1,
            t: 0.5,
            segment: 5,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        net.check_position_arg(oob_seg, 14389, |d| diags.push(d));
        assert_eq!(
            diags,
            vec![SpatialDiag::InvalidPositionBounds { line: 14389 }]
        );

        // point_of prioritizes node != -1, while tangent prioritizes road != -1.
        let both = PositionId {
            road: 0,
            node: 2,
            t: 0.5,
            segment: 0,
            object: 0,
            flags: 1,
            m_28: -1,
        };
        diags.clear();
        assert_eq!(
            net.point_of(both, |d| diags.push(d)),
            DVec3::new(20.0, 20.0, 0.0)
        );
        assert_eq!(
            net.tangent(both, |d| diags.push(d)),
            DVec3::new(-5.0, -0.0, -0.0)
        );
        assert!(diags.is_empty());

        // Node-only tangent returns (0, 1, 0), negated when flags & 1.
        let mut at_n = PositionId::at_node(0);
        assert_eq!(
            net.tangent(at_n, |d| diags.push(d)),
            DVec3::new(0.0, 1.0, 0.0)
        );
        at_n.flags = 1;
        assert_eq!(
            net.tangent(at_n, |d| diags.push(d)),
            DVec3::new(-0.0, -1.0, -0.0)
        );

        // f32 wrappers emit outer line BEFORE inner line.
        let bad = PositionId::nowhere();
        diags.clear();
        assert_eq!(net.coordinates_f32(bad, |d| diags.push(d)), [0.0; 3]);
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InvalidPositionId {
                    line: 15378,
                    pos: bad
                },
                SpatialDiag::InvalidPositionId {
                    line: 14389,
                    pos: bad
                },
            ]
        );
        diags.clear();
        assert_eq!(net.tangent_f32(bad, |d| diags.push(d)), [0.0, 1.0, 0.0]);
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InvalidPositionId {
                    line: 15371,
                    pos: bad
                },
                SpatialDiag::InvalidPositionId {
                    line: 15353,
                    pos: bad
                },
            ]
        );

        // position_keys bypasses validation when road == -1, checks 11534 when road != -1.
        diags.clear();
        assert_eq!(
            net.position_keys(PositionId::nowhere(), |d| diags.push(d)),
            None
        );
        assert!(diags.is_empty());
        assert_eq!(
            net.position_keys(PositionId::at_node(2), |d| diags.push(d)),
            Some((1, 11))
        );
        let bad_road = PositionId::init(99, -1, 0.0);
        assert_eq!(net.position_keys(bad_road, |d| diags.push(d)), None);
        assert_eq!(
            diags,
            vec![SpatialDiag::InvalidPositionId {
                line: 11534,
                pos: bad_road
            }]
        );

        // pos_before: endpoint precedence, NaN equality -> false, NaN t -> true, mismatched road -> 403.
        let p_a = PositionId {
            road: 0,
            node: -1,
            t: 0.2,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        let p_b = PositionId {
            road: 0,
            node: -1,
            t: 0.8,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        diags.clear();
        assert!(net.pos_before(p_a, p_b, |d| diags.push(d)));
        assert!(!net.pos_before(p_b, p_a, |d| diags.push(d)));
        assert!(net.pos_before(PositionId::at_node(0), p_a, |d| diags.push(d)));
        assert!(net.pos_before(p_a, PositionId::at_node(1), |d| diags.push(d)));
        let p_nan = PositionId { t: f64::NAN, ..p_a };
        // Matching integer fields with NaN `t` hits `eq_or_unordered` early return -> false.
        assert!(!net.pos_before(p_nan, p_nan, |d| diags.push(d)));
        assert!(!net.pos_before(p_nan, p_a, |d| diags.push(d)));
        // Differing `flags` bypasses early equality and reaches `lt_or_unordered(NaN, 0.2)` -> true.
        let p_nan_flag = PositionId { flags: 1, ..p_nan };
        assert!(net.pos_before(p_nan_flag, p_a, |d| diags.push(d)));
        assert!(!net.pos_before(
            PositionId::init(0, -1, 0.5),
            PositionId::init(1, -1, 0.5),
            |d| diags.push(d)
        ));
        assert_eq!(
            diags,
            vec![SpatialDiag::InternalError {
                code: 100,
                line: 403,
                message: "Internal error 05491"
            }]
        );
    }

    #[test]
    fn road_parameters_right_direction_and_distances() {
        let mut net = build_sample_network();
        net.edges[0].objects[0].flags = 0x20 | 8;
        let mut diags = Vec::new();

        // Node-only road_parameters updates only room/module.
        let np = net.road_parameters(PositionId::at_node(2), |d| diags.push(d));
        assert_eq!(np.kind, RoadParametersKind::NodeOnly);
        assert_eq!((np.room_id, np.module_id), (1, 11));
        assert_eq!(np.room_name, Some("room_1"));
        assert!(diags.is_empty());

        // On-road parameters interpolate width (at x=5 of 10 -> width=9.0) and preserve 0x20.
        let pos = PositionId {
            road: 0,
            node: -1,
            t: 1.0,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        let rp = net.road_parameters(pos, |d| diags.push(d));
        assert_eq!(rp.kind, RoadParametersKind::OnRoad);
        assert!(approx(rp.width, 9.0, 1e-12));
        assert_eq!(rp.flags, 0x20 | 8);

        // Edge flag 0x200 clears 0x20 from returned flags.
        net.or_edge_flags(0, 0x200);
        let rp2 = net.road_parameters(pos, |d| diags.push(d));
        assert_eq!(rp2.flags, 8);

        // right_direction_of sets bit 0 on flag 8 and clears bit 0 on flag 4.
        let rd = net.right_direction_of(pos, |d| diags.push(d));
        assert_eq!(rd.flags & 1, 1);
        net.edges[0].objects[0].flags = 4;
        let rd2 = net.right_direction_of(rd, |d| diags.push(d));
        assert_eq!(rd2.flags & 1, 0);

        // distance_between & edge_priced_length (including o_end == objects.len() sentinel and bad nodes).
        let n0 = PositionId::at_node(0);
        let n1 = PositionId::at_node(1);
        assert!(approx(
            net.distance_between(0, n0, n1, |d| diags.push(d)),
            20.0,
            1e-12
        ));
        assert!(approx(
            net.distance_between(0, n1, n0, |d| diags.push(d)),
            20.0,
            1e-12
        ));
        // Forward priced length (n0 -> n1): obj0 (10 * 1.0) + obj1 (10 * 1.5) = 25.0.
        assert!(approx(
            net.edge_priced_length(0, 0, n0, n1, |d| diags.push(d)),
            25.0,
            1e-12
        ));
        // Backward priced length (n1 -> n0) with flag 4 on obj0 -> obj0 penalized 10000x!
        assert!(approx(
            net.edge_priced_length(0, 0, n1, n0, |d| diags.push(d)),
            100015.0,
            1e-9
        ));
        // o_end == objects.len() sentinel maps to (last_obj, last_seg, t = 0.0) => len 10.0 on edge 0.
        let end_sentinel = PositionId {
            road: 0,
            node: -1,
            t: 0.9,
            segment: 0,
            object: 2,
            flags: 0,
            m_28: -1,
        };
        assert!(approx(
            net.distance_between(0, n0, end_sentinel, |d| diags.push(d)),
            10.0,
            1e-12
        ));
        assert!(approx(
            net.edge_priced_length(0, 0, n0, end_sentinel, |d| diags.push(d)),
            10.0,
            1e-12
        ));

        // Bad endpoint node emits 2075/2086 (distance) and 2127/2138 (priced).
        diags.clear();
        assert_eq!(
            net.distance_between(0, PositionId::at_node(2), PositionId::at_node(2), |d| {
                diags.push(d)
            }),
            0.0
        );
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InternalError {
                    code: 100,
                    line: 2075,
                    message: "Internal error 7644"
                },
                SpatialDiag::InternalError {
                    code: 100,
                    line: 2086,
                    message: "Internal error 7645"
                },
            ]
        );
        diags.clear();
        assert_eq!(
            net.edge_priced_length(0, 0, PositionId::at_node(2), PositionId::at_node(2), |d| {
                diags.push(d)
            }),
            0.0
        );
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InternalError {
                    code: 100,
                    line: 2127,
                    message: "Internal error 7644"
                },
                SpatialDiag::InternalError {
                    code: 100,
                    line: 2138,
                    message: "Internal error 7645"
                },
            ]
        );

        // Regression (Finding #5c): 3-object edge exercises the middle-object loop in span_length & priced_run.
        let mut net3 = build_sample_network();
        let mut obj_mid = super::super::RoadObjectGeom::new(
            0,
            10,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(10.0, 0.0, 0.0),
                DVec3::new(15.0, 0.0, 0.0),
            ]),
        );
        obj_mid.surface_kind = 3; // w = 2.0
        net3.edges[0].objects[1].shape = RoadObjectShape::from_polyline(vec![
            DVec3::new(15.0, 0.0, 0.0),
            DVec3::new(20.0, 0.0, 0.0),
        ]);
        net3.edges[0].objects.insert(1, obj_mid);
        net3.finish_network();
        let p_obj0 = PositionId {
            road: 0,
            node: -1,
            t: 0.5,
            segment: 1,
            object: 0,
            flags: 0,
            m_28: -1,
        }; // x = 7.5 (2.5 remaining on obj0)
        let p_obj2 = PositionId {
            road: 0,
            node: -1,
            t: 0.6,
            segment: 0,
            object: 2,
            flags: 0,
            m_28: -1,
        }; // x = 18.0 (3.0 on obj2)
        // Total distance: 2.5 (obj0) + 5.0 (obj1) + 3.0 (obj2) = 10.5.
        assert!(approx(
            net3.distance_between(0, p_obj0, p_obj2, |_| {}),
            10.5,
            1e-12
        ));
        // Priced length: 2.5*1.0 + 5.0*2.0 + 3.0*1.5 = 17.0.
        assert!(approx(
            net3.edge_priced_length(0, 0, p_obj0, p_obj2, |_| {}),
            17.0,
            1e-12
        ));
    }

    #[test]
    fn orientation_and_smoothed_orientation_cover_steps_wrap_unscaled_z_and_nan() {
        let net = build_sample_network();
        let mut diags = Vec::new();

        // orientation_from along +X: side = (1,0,0)x(0,0,1) = (0,-1,0), f = (1,0,0), up = (0,0,1).
        let m = orientation_from(DVec3::new(3.0, 4.0, 5.0), DVec3::new(2.0, 0.0, 0.0));
        assert!(approx(m.m[0][1], -1.0, 1e-12));
        assert!(approx(m.m[1][0], 1.0, 1e-12));
        assert!(approx(m.m[2][2], 1.0, 1e-12));
        assert_eq!(m.m[3], [3.0, 4.0, 5.0]);
        let mf = orientation_to_f32(&m);
        assert_eq!(&mf[9..12], &[3.0_f32, 4.0, 5.0]);

        // Diagnostic order on orientation_f32: 15566 -> 15408 -> 15353 -> 14389.
        let bad = PositionId::nowhere();
        let _ = net.orientation_f32(bad, |d| diags.push(d));
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InvalidPositionId {
                    line: 15566,
                    pos: bad
                },
                SpatialDiag::InvalidPositionId {
                    line: 15408,
                    pos: bad
                },
                SpatialDiag::InvalidPositionId {
                    line: 15353,
                    pos: bad
                },
                SpatialDiag::InvalidPositionId {
                    line: 14389,
                    pos: bad
                },
            ]
        );

        // Smoothed orientation around 90-degree corner (edge 0 +X -> edge 1 +Y) averages heading ~45 deg.
        let hops = [Hop::new(0, 0, 0, 0), Hop::new(1, 1, 0, 0), Hop::terminal(2)];
        let corner_pos = PositionId {
            road: 0,
            node: -1,
            t: 0.9,
            segment: 0,
            object: 1,
            flags: 0,
            m_28: 0,
        };
        diags.clear();
        let sm = net.orientation_smoothed(&hops, corner_pos, false, |d| diags.push(d));
        assert!(diags.is_empty());
        assert!(sm.m[1][0] > 0.5 && sm.m[1][1] > 0.5);

        // Fallback to unsmoothed when fallback_to_unsmoothed = true or steps <= 0.
        let unsm = net.orientation(corner_pos, |_| {});
        assert_eq!(
            net.orientation_smoothed(&hops, corner_pos, true, |_| {}),
            unsm
        );
        // steps == 1 (e.g. remaining distance 14.0 -> steps = 15 - 14 = 1) enters ring path without crashing.
        let mut dummy = ();
        let sm1 = net.orientation_smoothed_with_stepper(
            corner_pos,
            false,
            &mut dummy,
            |_, _, cur, step| {
                if *step > 0.0 {
                    *step = 14.0;
                } else {
                    *step = 0.0;
                }
                cur
            },
            |_, _| {},
        );
        assert!(approx(sm1.m[1][0], 1.0, 1e-12));

        // Verify unscaled `d.z = sum.z` before `orientation_from` on a sloped 3D polyline.
        let mut sloped = build_sample_network();
        sloped.edges[0].objects[0].shape = RoadObjectShape::from_polyline(vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(20.0, 0.0, 20.0),
        ]);
        let sloped_pos = PositionId::init(0, -1, 0.5);
        let sm_sloped = sloped.orientation_smoothed_with_stepper(
            sloped_pos,
            false,
            &mut dummy,
            |_, _, cur, step| {
                *step = 0.0;
                cur
            },
            |_, _| {},
        );
        // Tangent is (1, 0, 1) -> sum.z = 1/sqrt(2), inv = 1/sqrt(1 + 0.5) = sqrt(2/3),
        // d = (sqrt(2/3), 0, sqrt(1/2)) => normalized f.z != f.x (specifically z/x = sqrt(3)/2).
        let ratio = sm_sloped.m[1][2] / sm_sloped.m[1][0];
        assert!(approx(ratio, (3.0_f64).sqrt() * 0.5, 1e-12));

        // Regression (Finding #4): heading unwrap across +-pi (-X axis) in BOTH directions
        // (+170 deg -> -170 deg exercises `a += TAU_RETAIL`; -170 deg -> +170 deg exercises `a -= TAU_RETAIL`).
        let a170 = 170.0_f64.to_radians();
        let dir_pos170 = DVec3::new(a170.cos(), a170.sin(), 0.0); // (-0.9848, +0.1736, 0)
        let dir_neg170 = DVec3::new(a170.cos(), -a170.sin(), 0.0); // (-0.9848, -0.1736, 0)
        for (d_first, d_second) in [(dir_pos170, dir_neg170), (dir_neg170, dir_pos170)] {
            let mut wrap_net = RoadNetwork::new();
            wrap_net.rooms = vec![super::super::test_fixtures::make_room(0)];
            let p0 = DVec3::ZERO;
            let p1 = DVec3::new(d_first.x * 20.0, d_first.y * 20.0, 0.0);
            let p2 = DVec3::new(p1.x + d_second.x * 20.0, p1.y + d_second.y * 20.0, 0.0);
            let mut n0 = super::super::test_fixtures::make_node(p0, 0, 0);
            n0.edges_out = vec![0];
            let mut n1 = super::super::test_fixtures::make_node(p1, 0, 0);
            n1.edges_in = vec![0];
            n1.edges_out = vec![1];
            let mut n2 = super::super::test_fixtures::make_node(p2, 0, 0);
            n2.edges_in = vec![1];
            wrap_net.nodes = vec![n0, n1, n2];
            wrap_net.edges = vec![
                super::super::RoadEdgeGeom {
                    id: 0,
                    from_node: 0,
                    to_node: 1,
                    objects: vec![super::super::RoadObjectGeom::new(
                        0,
                        0,
                        RoadObjectShape::from_polyline(vec![p0, p1]),
                    )],
                    ..Default::default()
                },
                super::super::RoadEdgeGeom {
                    id: 1,
                    from_node: 1,
                    to_node: 2,
                    objects: vec![super::super::RoadObjectGeom::new(
                        0,
                        0,
                        RoadObjectShape::from_polyline(vec![p1, p2]),
                    )],
                    ..Default::default()
                },
            ];
            wrap_net.finish_network();
            let wrap_hops = [Hop::new(0, 0, 0, 0), Hop::new(1, 1, 0, 0), Hop::terminal(2)];
            let bend = PositionId {
                road: 0,
                node: -1,
                t: 0.99,
                segment: 0,
                object: 0,
                flags: 0,
                m_28: 0,
            };
            let sm_wrap = wrap_net.orientation_smoothed(&wrap_hops, bend, false, |_| {});
            // Averaged direction across +170/-170 deg MUST point along -X (NOT +X from broken unwrap!).
            assert!(
                sm_wrap.m[1][0] < -0.99,
                "expected -X, got {:?}",
                sm_wrap.m[1]
            );
            assert!(
                sm_wrap.m[1][1].abs() < 0.05,
                "expected ~0 Y, got {:?}",
                sm_wrap.m[1]
            );
        }

        // NaN tangent MUST terminate without hanging the heading unwrap loop.
        let mut nan_net = build_sample_network();
        nan_net.edges[0].objects[0].shape = RoadObjectShape::from_polyline(vec![
            DVec3::new(f64::NAN, 0.0, 0.0),
            DVec3::new(10.0, 0.0, 0.0),
        ]);
        let _ = nan_net.orientation_smoothed_with_stepper(
            PositionId::init(0, -1, 0.5),
            false,
            &mut dummy,
            |_, _, cur, step| {
                *step = 0.0;
                cur
            },
            |_, _| {},
        );
    }
}
