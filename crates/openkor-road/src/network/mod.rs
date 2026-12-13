//! Owned, deterministic road network spatial geometry, evaluation, advancement,
//! orientation, and 3D projection queries (`RoadNetwork`).
//!
//! Replaces the C++ `RoadObject` vtables (`AiRoadObj104` polylines and `AiRoadObj72`
//! B-spline curves) and spatial query procedures in `src/ai/ai_world.cpp` with a
//! pure-Rust, VC6-layout-free, `#![forbid(unsafe_code)]` domain model.

mod advance;
mod eval;
mod spatial;

use core::cell::Cell;

use openkor_math::DVec3;

use crate::curve::{
    RoadCurve, bounded_step, path_step_index, points_bounding_sphere, points_distance,
    points_length, points_reverse, polyline_advance, polyline_lerp, polyline_nearest,
    polyline_segment, road_nearest_on,
};
use crate::geometry::DBox;
use crate::graph::{PositionId, RoadDiag};
use crate::lt_or_unordered;

pub use advance::AdvanceSendEvent;
pub use eval::{NEAREST_NODE_INIT_BEST, orientation_from, orientation_to_f32};

/// Structured retail diagnostic emitted by [`RoadNetwork`] queries and advancement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpatialDiag {
    /// Retail `AiError(33, 100, ..., line, "Invalid id", "PositionId", "(%d %g %d %d %x)")`.
    InvalidPositionId { line: i32, pos: PositionId },
    /// Retail `AiError(33, 100, ..., line, "Invalid Position Id", "", "")`.
    InvalidPositionBounds { line: i32 },
    /// Retail `AiError(33, 100, ..., line, "Invalid id", "RoomId", "(%d)")`.
    InvalidRoomId { line: i32, room: i32 },
    /// Retail `AiError(0, code, ..., line, message, "", "")`.
    InternalError {
        code: i32,
        line: i32,
        message: &'static str,
    },
    /// Graph lookup diagnostic emitted by `edge_start` / `edge_end` / `start_of` / `end_of`.
    Graph(RoadDiag),
    /// Retail `Road_DumpHops(hops, "ilhops.txt")` notification emitted on same-edge or bad hops.
    DumpHopsRequested,
}

/// Retail diagnostic line-number preset for [`RoadNetwork::advance_position_hops`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdvanceLines {
    pub entry: i32,
    pub bad_fwd: i32,
    pub bad_bwd: i32,
    pub sent: i32,
    pub exit: i32,
}

impl AdvanceLines {
    /// Line table used by `Ai_AdvancePositionHops` .
    pub const HOPS: Self = Self {
        entry: 15594,
        bad_fwd: 15658,
        bad_bwd: 15701,
        sent: 0,
        exit: 15708,
    };

    /// Line table used by `Ai_AdvancePosition` .
    pub const PLAYER: Self = Self {
        entry: 15722,
        bad_fwd: 15786,
        bad_bwd: 15829,
        sent: 15840,
        exit: 15853,
    };
}

/// Classification of [`RoadNetwork::road_parameters`] output matching `Road_GetRoadParameters`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoadParametersKind {
    /// `pos.road == -1 && pos.node == -1` (or invalid/OOB lookup): caller output left untouched.
    None,
    /// `pos.road == -1 && pos.node != -1`: only node room/module names and IDs populated.
    NodeOnly,
    /// `pos.road != -1`: full road object parameters populated.
    OnRoad,
}

/// Local road parameters returned by [`RoadNetwork::road_parameters`] (`RoomInfo` / `LocalRoadParameters`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoadParameters<'a> {
    pub kind: RoadParametersKind,
    pub flags: u32,
    pub width: f64,
    pub param_a: u32,
    pub param_b: u32,
    pub surface_kind: u32,
    pub room_id: i32,
    pub module_id: i32,
    pub room_name: Option<&'a str>,
    pub module_name: Option<&'a str>,
}

impl Default for RoadParameters<'_> {
    fn default() -> Self {
        Self {
            kind: RoadParametersKind::None,
            flags: 0,
            width: 0.0,
            param_a: 0,
            param_b: 0,
            surface_kind: 0,
            room_id: -1,
            module_id: -1,
            room_name: None,
            module_name: None,
        }
    }
}

/// Road node geometry and topology (`RoadNode`).
#[derive(Debug, Clone, PartialEq)]
pub struct RoadNodeGeom {
    pub pos: DVec3,
    /// Node flags (`flags & 8`: excluded from route tables and `node_at`).
    pub flags: u32,
    pub room_id: i32,
    pub module_id: i32,
    pub room_name: Option<String>,
    pub module_name: Option<String>,
    /// Edge indices leaving this node from their `from_node` (`RoadNode::edges[0]`).
    pub edges_out: Vec<i32>,
    /// Edge indices arriving at this node at their `to_node` (`RoadNode::edges[1]`).
    pub edges_in: Vec<i32>,
}

impl Default for RoadNodeGeom {
    fn default() -> Self {
        Self {
            pos: DVec3::ZERO,
            flags: 0,
            room_id: -1,
            module_id: -1,
            room_name: None,
            module_name: None,
            edges_out: Vec::new(),
            edges_in: Vec::new(),
        }
    }
}

/// Concrete geometry representation of a road object, replacing the two retail
/// `RoadObject` vtables (`AiRoadObj104` polyline and `AiRoadObj72` B-spline curves).
#[derive(Debug, Clone, PartialEq)]
pub enum RoadObjectShape {
    Polyline {
        center: DVec3,
        radius: f64,
        points: Vec<DVec3>,
    },
    Curves {
        curves: Vec<RoadCurve>,
    },
}

impl RoadObjectShape {
    /// Builds a [`Self::Polyline`] with its retail bounding sphere (`Points_BoundingSphere`).
    #[must_use]
    pub fn from_polyline(points: Vec<DVec3>) -> Self {
        let (center, radius) = points_bounding_sphere(&points);
        Self::Polyline {
            center,
            radius,
            points,
        }
    }

    /// Builds a [`Self::Curves`] shape from pre-constructed [`RoadCurve`] pieces.
    #[must_use]
    pub const fn from_curves(curves: Vec<RoadCurve>) -> Self {
        Self::Curves { curves }
    }

    /// Number of segments (`Path_SegmentCount` / `Ai4551b0_Count`, vtable slot 6).
    #[must_use]
    pub fn segment_count(&self) -> i32 {
        match self {
            Self::Polyline { points, .. } => i32::try_from(points.len()).unwrap_or(i32::MAX) - 1,
            Self::Curves { curves } => i32::try_from(curves.len()).unwrap_or(i32::MAX),
        }
    }

    /// Evaluates the 3D point at `(t, seg)` (`Path_Lerp` / `Route_CurvePoint`, vtable slot 0).
    #[must_use]
    pub fn point_at(&self, t: f64, seg: i32) -> DVec3 {
        match self {
            Self::Polyline { points, .. } => polyline_lerp(points, t, seg),
            Self::Curves { curves } => {
                if seg < 0 {
                    return DVec3::ZERO;
                }
                curves
                    .get(seg as usize)
                    .map_or(DVec3::ZERO, |c| c.vpoly.eval(t))
            }
        }
    }

    /// Evaluates the tangent at `(t, seg)` (`Path_Segment` / `Route_CurvePoint2`, vtable slot 1).
    #[must_use]
    pub fn tangent_at(&self, t: f64, seg: i32) -> DVec3 {
        match self {
            Self::Polyline { points, .. } => polyline_segment(points, seg),
            Self::Curves { curves } => {
                if seg < 0 {
                    return DVec3::ZERO;
                }
                curves
                    .get(seg as usize)
                    .map_or(DVec3::ZERO, |c| c.deriv.eval(t))
            }
        }
    }

    /// Finds the closest point on sub-span `(seg0, t0)..(seg1, t1)` closer than `*best`
    /// (`Road_NearestOn` / `Road_NearestCurve`, vtable slot 2).
    ///
    /// For [`Self::Curves`], uses a single conditional swap instead of retail's recursive
    /// vcall to prevent stack overflow when `seg0 == seg1` and `t0`/`t1` is `NaN`.
    #[allow(clippy::too_many_arguments)]
    pub fn nearest_in_range(
        &self,
        p: DVec3,
        best: &mut f64,
        t_out: &mut f64,
        seg_out: &mut i32,
        mut t0: f64,
        mut seg0: i32,
        mut t1: f64,
        mut seg1: i32,
    ) -> bool {
        match self {
            Self::Polyline {
                center,
                radius,
                points,
            } => road_nearest_on(
                *center, *radius, points, p, best, t_out, seg_out, t0, seg0, t1, seg1,
            ),
            Self::Curves { curves } => {
                if seg1 < seg0 || (seg1 == seg0 && lt_or_unordered(t1, t0)) {
                    core::mem::swap(&mut t0, &mut t1);
                    core::mem::swap(&mut seg0, &mut seg1);
                }
                if seg0 < 0 || seg1 < 0 || (seg1 as usize) >= curves.len() {
                    return false;
                }
                if seg0 == seg1 {
                    if curves[seg0 as usize].nearest_to(p, best, t_out, t0, t1) {
                        *seg_out = seg0;
                        return true;
                    }
                    return false;
                }
                let mut found = false;
                if curves[seg0 as usize].nearest_to(p, best, t_out, t0, 1.0) {
                    found = true;
                    *seg_out = seg0;
                }
                for i in (seg0 + 1)..seg1 {
                    if curves[i as usize].nearest_to(p, best, t_out, 0.0, 1.0) {
                        found = true;
                        *seg_out = i;
                    }
                }
                if curves[seg1 as usize].nearest_to(p, best, t_out, 0.0, t1) {
                    found = true;
                    *seg_out = seg1;
                }
                found
            }
        }
    }

    /// Finds the closest point anywhere on the object closer than `*best`
    /// (`Polyline_Nearest` / `Ai454e80_Find`, vtable slot 3).
    pub fn nearest_all(
        &self,
        p: DVec3,
        best: &mut f64,
        t_out: &mut f64,
        seg_out: &mut i32,
    ) -> bool {
        match self {
            Self::Polyline {
                center,
                radius,
                points,
            } => polyline_nearest(*center, *radius, points, p, best, t_out, seg_out),
            Self::Curves { curves } => {
                let mut found = false;
                for (i, curve) in curves.iter().enumerate() {
                    if curve.nearest_to(p, best, t_out, 0.0, 1.0) {
                        found = true;
                        *seg_out = i as i32;
                    }
                }
                found
            }
        }
    }

    /// Advances `(t, seg)` along the object by signed distance `*dist`
    /// (`Polyline_Advance` / `Path_Advance2`, vtable slot 4).
    pub fn advance(&self, t: &mut f64, dist: &mut f64, eps: &mut f64, seg: &mut i32) -> bool {
        match self {
            Self::Polyline { points, .. } => polyline_advance(points, t, dist, seg),
            Self::Curves { curves } => {
                let count = curves.len();
                let mut r = false;
                if *dist > 0.0 {
                    if *seg < 0 || (*seg as usize) >= count {
                        return false;
                    }
                    while (*seg as usize) < count {
                        r = curves[*seg as usize].advance(t, dist, eps);
                        if !r || (*seg as usize) + 1 >= count {
                            return r;
                        }
                        *seg += 1;
                        *t = 0.0;
                    }
                    return r;
                }
                if !lt_or_unordered(*dist, 0.0) {
                    return false;
                }
                if *seg < 0 || (*seg as usize) >= count {
                    return false;
                }
                while *seg >= 0 {
                    r = curves[*seg as usize].advance(t, dist, eps);
                    if !r || *seg == 0 {
                        return r;
                    }
                    *seg -= 1;
                    *t = 1.0;
                }
                r
            }
        }
    }

    /// Steps `(t, seg)` by parametric increment `delta` (`Path_StepIndex` / `Path_Advance`,
    /// vtable slot 5, used for `Road_FinishNetwork` `0.05001` bounding-box sampling).
    pub fn step_param(&self, t: &mut f64, delta: f64, seg: &mut i32) -> bool {
        match self {
            Self::Polyline { points, .. } => {
                if *seg < 0 {
                    return true;
                }
                let mut idx = *seg as u32;
                let done = path_step_index(points.len(), t, delta, &mut idx);
                *seg = idx as i32;
                done
            }
            Self::Curves { curves } => {
                let count = curves.len();
                let mut r = false;
                if delta > 0.0 {
                    if *seg < 0 || (*seg as usize) >= count {
                        return false;
                    }
                    while (*seg as usize) < count {
                        r = bounded_step(t, delta);
                        if !r || (*seg as usize) + 1 >= count {
                            return r;
                        }
                        *seg += 1;
                        *t = 0.0;
                    }
                    return r;
                }
                if !lt_or_unordered(delta, 0.0) {
                    return false;
                }
                if *seg < 0 || (*seg as usize) >= count {
                    return false;
                }
                while *seg >= 0 {
                    r = bounded_step(t, delta);
                    if !r || *seg == 0 {
                        return r;
                    }
                    *seg -= 1;
                    *t = 1.0;
                }
                r
            }
        }
    }

    /// Reverses the underlying geometry in place (`Points_Reverse` / `Path_Reverse`).
    pub fn reverse(&mut self) {
        match self {
            Self::Polyline { points, .. } => points_reverse(points),
            Self::Curves { curves } => {
                curves.reverse();
                for curve in curves.iter_mut() {
                    curve.reverse();
                }
            }
        }
    }

    /// Arc length from `(seg1, t1)` to `(seg2, t2)` (`Points_Distance` / `Path_Length`,
    /// vtable slot 8). Preserves retail non-swapping behavior when `seg1 > seg2`.
    #[must_use]
    pub fn segment_len(&self, mut t1: f64, mut seg1: i32, mut t2: f64, mut seg2: i32) -> f64 {
        match self {
            Self::Polyline { points, .. } => points_distance(points, t1, seg1, t2, seg2),
            Self::Curves { curves } => {
                let count = i32::try_from(curves.len()).unwrap_or(i32::MAX);
                if count <= 0 {
                    return 0.0;
                }
                if seg1 == count {
                    t1 += 1.0;
                    seg1 -= 1;
                }
                if seg2 == count {
                    t2 += 1.0;
                    seg2 -= 1;
                }
                if seg1 < 0 || seg2 < 0 || seg1 >= count || seg2 >= count {
                    return 0.0;
                }
                if seg1 == seg2 {
                    return curves[seg1 as usize].arc_abs_diff(t1, t2);
                }
                let mut d = curves[seg1 as usize].arc_abs_diff(t1, 1.0);
                for k in (seg1 + 1)..seg2 {
                    d += curves[k as usize].arc_abs_diff_01();
                }
                curves[seg2 as usize].arc_abs_diff(0.0, t2) + d
            }
        }
    }

    /// Total length of the road object (`Points_Length` / `Ai4553c0_Sum`, vtable slot 9).
    #[must_use]
    pub fn total_len(&self) -> f64 {
        match self {
            Self::Polyline { points, .. } => points_length(points),
            Self::Curves { curves } => curves.iter().fold(0.0, |acc, c| c.arc_abs_diff_01() + acc),
        }
    }
}

/// One road object owned by a [`RoadEdgeGeom`] (`AiRoadObjBase` + polyline/curves payload).
#[derive(Debug, Clone, PartialEq)]
pub struct RoadObjectGeom {
    /// Object flags (`dw8`: bits `4`/`8` one-way, `16`, `32` hidden/off-road, `64` obstacle, `128` permanent).
    pub flags: u32,
    pub edge_id: i32,
    pub object_index: i32,
    pub room_id: i32,
    pub module_id: i32,
    /// Surface/road type (`dw28`, reported in `RoomInfo::m_32`; `2` => 1.5x, `3` => 2.0x cost).
    pub surface_kind: u32,
    /// Raw low word `dw32` (`RoomInfo::m_24`).
    pub param_a: u32,
    /// Raw high word `dw36` (`RoomInfo::m_28`, defaults to `0x3ff00000` so `(param_a, param_b)` = `1.0`).
    pub param_b: u32,
    /// Width endpoints `[lo, hi]` interpolated along the object (`cpd40[0..2]`).
    pub width_range: [f64; 2],
    pub shape: RoadObjectShape,
}

impl RoadObjectGeom {
    /// Constructs a road object with retail default metadata (`param_b = 0x3ff00000`).
    #[must_use]
    pub fn new(room_id: i32, module_id: i32, shape: RoadObjectShape) -> Self {
        Self {
            flags: 0,
            edge_id: -1,
            object_index: -1,
            room_id,
            module_id,
            surface_kind: 0,
            param_a: 0,
            param_b: 0x3ff0_0000,
            width_range: [0.0, 0.0],
            shape,
        }
    }

    /// Reverses the object's geometry and swaps one-way bits `4 <-> 8`
    /// (`Ai4555e0_SwapSides` / `Path_Reverse`, vtable slot 7).
    pub fn reverse(&mut self) {
        let f = self.flags;
        let mut next = f & !0x0c;
        if (f & 4) != 0 {
            next |= 8;
        }
        if (f & 8) != 0 {
            next |= 4;
        }
        self.flags = next;
        self.shape.reverse();
    }

    /// Retail edge-object cost multiplier (`AiRecord::PriceFactor` / `Road_EdgeCost`).
    #[must_use]
    pub fn price_factor(&self, side: i32, rev: bool) -> f64 {
        let mut v = 1.0;
        if self.surface_kind == 2 {
            v = 1.5;
        }
        if self.surface_kind == 3 {
            v = 2.0;
        }
        if side == 1 {
            return v;
        }
        let f = self.flags;
        if (f & 64) != 0 {
            return v * 10000.0;
        }
        let blocked = if rev { (f & 4) != 0 } else { (f & 8) != 0 };
        if blocked { v * 10000.0 } else { v }
    }
}

/// One road edge owned by a [`RoadNetwork`] (`RoadEdge`).
///
/// `cached_cost` uses [`Cell`] interior mutability so [`RoadNetwork::edge_cost`] takes
/// `&self` and can be called re-entrantly from read callbacks without aliasing UB.
/// Because [`Cell`] is `!Sync`, [`RoadNetwork`] is single-threaded (`Send + !Sync`),
/// matching the step-driven desktop and Android simulation loop.
#[derive(Debug, Clone, PartialEq)]
pub struct RoadEdgeGeom {
    pub id: i32,
    /// Edge flags (`0x200`: discovered road, masks off `0x20` in `road_parameters`; `0x400`: route check).
    pub flags: u32,
    pub from_node: i32,
    pub to_node: i32,
    pub length: f64,
    pub cumulative_length: f64,
    pub bounds: DBox,
    /// Per-`[side][dir]` cached edge cost matching `RoadEdge::cost[side][dir]`.
    pub cached_cost: Cell<[[Option<f64>; 2]; 2]>,
    pub objects: Vec<RoadObjectGeom>,
}

impl Default for RoadEdgeGeom {
    fn default() -> Self {
        Self {
            id: -1,
            flags: 0,
            from_node: -1,
            to_node: -1,
            length: 0.0,
            cumulative_length: 0.0,
            bounds: DBox::EMPTY,
            cached_cost: Cell::new([[None; 2]; 2]),
            objects: Vec::new(),
        }
    }
}

/// Room spatial index entry (`AiReg52`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RoomGeom {
    pub name: Option<String>,
    pub module_name: Option<String>,
    /// `(edge_id, object_index)` pairs belonging directly to this room (`AiReg52::objs`).
    pub objects: Vec<(i32, i32)>,
    /// Sorted, deduplicated incident `edge_id`s (`AiReg52::edges`).
    pub edges: Vec<i32>,
}

/// Complete owned spatial model of the Hard Truck 2 road network.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RoadNetwork {
    pub nodes: Vec<RoadNodeGeom>,
    pub edges: Vec<RoadEdgeGeom>,
    pub rooms: Vec<RoomGeom>,
}

impl RoadNetwork {
    /// Creates an empty [`RoadNetwork`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            rooms: Vec::new(),
        }
    }

    /// Number of nodes as `u32`.
    #[must_use]
    #[inline]
    pub fn node_count(&self) -> u32 {
        u32::try_from(self.nodes.len()).unwrap_or(u32::MAX)
    }

    /// Number of edges as `u32`.
    #[must_use]
    #[inline]
    pub fn edge_count(&self) -> u32 {
        u32::try_from(self.edges.len()).unwrap_or(u32::MAX)
    }

    /// Number of rooms as `u32`.
    #[must_use]
    #[inline]
    pub fn room_count(&self) -> u32 {
        u32::try_from(self.rooms.len()).unwrap_or(u32::MAX)
    }

    /// Returns `true` iff `0 <= room < self.rooms.len()`.
    #[must_use]
    #[inline]
    pub fn is_valid_room(&self, room: i32) -> bool {
        room >= 0 && (room as usize) < self.rooms.len()
    }

    /// Finalizes the road network (`Road_FinishNetwork`).
    ///
    /// Idempotently clears room object lists and resets edge bounds to [`DBox::EMPTY`],
    /// numbers each edge's objects, appends `(edge_id, obj_idx)` to their owning room,
    /// computes `length` and `cumulative_length`, and extends each edge's `bounds` by
    /// stepping `0.05001` along every object (`step_param` before `point_at`).
    pub fn finish_network(&mut self) {
        for room in &mut self.rooms {
            room.objects.clear();
        }
        let mut total = 0.0_f64;
        for edge_idx in 0..self.edges.len() {
            let edge_id = edge_idx as i32;
            self.edges[edge_idx].id = edge_id;
            self.edges[edge_idx].bounds = DBox::EMPTY;
            let obj_count = self.edges[edge_idx].objects.len();

            for obj_idx in 0..obj_count {
                let obj = &mut self.edges[edge_idx].objects[obj_idx];
                obj.edge_id = edge_id;
                obj.object_index = obj_idx as i32;
                let room_id = obj.room_id;
                if room_id >= 0
                    && let Some(room) = self.rooms.get_mut(room_id as usize)
                {
                    room.objects.push((edge_id, obj_idx as i32));
                }
            }

            let mut len = 0.0_f64;
            for obj in &self.edges[edge_idx].objects {
                len += obj.shape.total_len();
            }
            self.edges[edge_idx].length = len;
            total += len;
            self.edges[edge_idx].cumulative_length = total;

            let mut bounds = DBox::EMPTY;
            for obj in &self.edges[edge_idx].objects {
                if obj.shape.segment_count() <= 0 {
                    continue;
                }
                let mut t = 0.0_f64;
                let mut seg = 0_i32;
                while !obj.shape.step_param(&mut t, 0.05001, &mut seg) {
                    let pt = obj.shape.point_at(t, seg);
                    bounds.extend(pt);
                }
            }
            self.edges[edge_idx].bounds = bounds;
        }
    }

    /// Populates each room's edge list with direct object edges plus all edges incident
    /// to both endpoint nodes of those edges, sorted and deduplicated deterministically
    /// by `edge_id` (`Ai_CollectRoomEdges`).
    pub fn collect_room_edges(&mut self) {
        for room in &mut self.rooms {
            room.edges.clear();
        }
        for (edge_idx, edge) in self.edges.iter().enumerate() {
            let edge_id = edge_idx as i32;
            for obj in &edge.objects {
                if obj.room_id >= 0
                    && let Some(room) = self.rooms.get_mut(obj.room_id as usize)
                {
                    room.edges.push(edge_id);
                }
            }
        }
        for room in &mut self.rooms {
            let mut extra = Vec::new();
            for &edge_id in &room.edges {
                if edge_id < 0 {
                    continue;
                }
                let Some(edge) = self.edges.get(edge_id as usize) else {
                    continue;
                };
                for node_id in [edge.from_node, edge.to_node] {
                    if node_id < 0 {
                        continue;
                    }
                    if let Some(node) = self.nodes.get(node_id as usize) {
                        extra.extend_from_slice(&node.edges_out);
                        extra.extend_from_slice(&node.edges_in);
                    }
                }
            }
            room.edges.extend(extra);
            room.edges.sort_unstable();
            room.edges.dedup();
        }
    }

    /// Computes edge cost for `(side, edge_id, dir)` without mutating the cache.
    #[must_use]
    pub fn compute_edge_cost(&self, side: i32, edge_id: i32, dir: i32) -> f64 {
        if edge_id < 0 {
            return 0.0;
        }
        let Some(edge) = self.edges.get(edge_id as usize) else {
            return 0.0;
        };
        let rev = dir == 1;
        let mut sum = 0.0_f64;
        for obj in &edge.objects {
            let w = obj.price_factor(side, rev);
            sum += obj.shape.total_len() * w;
        }
        sum
    }

    /// Returns the cached edge cost for `(side, edge_id, dir)`, computing and storing it
    /// on first access (`Road_EdgeCost`).
    ///
    /// Takes `&self` via [`Cell`] memoization so re-entrant queries during spatial callbacks
    /// never require `&mut self`. Fails closed to `0.0` when `edge_id`, `side`, or `dir`
    /// is out of bounds (`side`/`dir` not in `0..=1`).
    #[must_use]
    pub fn edge_cost(&self, side: i32, edge_id: i32, dir: i32) -> f64 {
        if !(0..=1).contains(&side) || !(0..=1).contains(&dir) || edge_id < 0 {
            return 0.0;
        }
        let s = side as usize;
        let d = dir as usize;
        let Some(edge) = self.edges.get(edge_id as usize) else {
            return 0.0;
        };
        let mut table = edge.cached_cost.get();
        if let Some(cached) = table[s][d] {
            return cached;
        }
        let sum = self.compute_edge_cost(side, edge_id, dir);
        table[s][d] = Some(sum);
        edge.cached_cost.set(table);
        sum
    }

    /// Invalidates all cached edge costs across both sides and directions (`Road_ResetCosts`).
    pub fn reset_edge_costs(&mut self) {
        for edge in &mut self.edges {
            edge.cached_cost.set([[None; 2]; 2]);
        }
    }

    /// Invalidates cached edge costs for `side` (`0` or `1`) (`Road_ResetSide`).
    pub fn reset_edge_costs_for_side(&mut self, side: i32) {
        if !(0..=1).contains(&side) {
            return;
        }
        let s = side as usize;
        for edge in &mut self.edges {
            let mut table = edge.cached_cost.get();
            table[s] = [None; 2];
            edge.cached_cost.set(table);
        }
    }

    /// Replaces `edge.flags` for `edge_id` (`Load_Road`).
    pub fn set_edge_flags(&mut self, edge_id: i32, flags: u32) {
        if edge_id >= 0
            && let Some(edge) = self.edges.get_mut(edge_id as usize)
        {
            edge.flags = flags;
        }
    }

    /// Bitwise-ORs `flags` into `edge.flags` for `edge_id` (e.g. `0x200` road discovery).
    pub fn or_edge_flags(&mut self, edge_id: i32, flags: u32) {
        if edge_id >= 0
            && let Some(edge) = self.edges.get_mut(edge_id as usize)
        {
            edge.flags |= flags;
        }
    }

    /// Bitwise-ORs `flags` into every object's `flags` on `edge_id` (`Road_SetObjectFlags`).
    pub fn or_edge_object_flags(&mut self, edge_id: i32, flags: u32) {
        if edge_id >= 0
            && let Some(edge) = self.edges.get_mut(edge_id as usize)
        {
            for obj in &mut edge.objects {
                obj.flags |= flags;
            }
        }
    }

    /// Clears obstacle bit `64` on every object of `edge_id` lacking permanent-block bit `128`
    /// (`Rec_SetActive` deactivate branch).
    pub fn clear_edge_object_obstacle_flag(&mut self, edge_id: i32) {
        if edge_id >= 0
            && let Some(edge) = self.edges.get_mut(edge_id as usize)
        {
            for obj in &mut edge.objects {
                if (obj.flags & 128) == 0 {
                    obj.flags &= !64;
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod test_fixtures {
    use super::*;
    use crate::poly::VecPoly;

    pub fn make_node(pos: DVec3, room_id: i32, module_id: i32) -> RoadNodeGeom {
        RoadNodeGeom {
            pos,
            flags: 0,
            room_id,
            module_id,
            room_name: Some(format!("room_{room_id}")),
            module_name: Some(format!("mod_{module_id}")),
            edges_out: Vec::new(),
            edges_in: Vec::new(),
        }
    }

    pub fn make_room(id: i32) -> RoomGeom {
        RoomGeom {
            name: Some(format!("room_{id}")),
            module_name: Some(format!("mod_{id}")),
            objects: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Builds a 3-node, 2-edge network:
    /// - Edge 0 (room 0): node 0 `(0,0,0)` -> node 1 `(20,0,0)`, 2 polyline objects:
    ///   obj 0: `(0,0,0)->(5,0,0)->(10,0,0)` (width 8..10), obj 1: `(10,0,0)->(20,0,0)` (width 10..12).
    /// - Edge 1 (room 1): node 1 `(20,0,0)` -> node 2 `(20,20,0)`, 1 curve object:
    ///   2 linear `RoadCurve` segments `(20,0,0)->(20,10,0)` and `(20,10,0)->(20,20,0)` (width 12..14).
    /// - Room 2: empty room.
    pub fn build_sample_network() -> RoadNetwork {
        let mut net = RoadNetwork::new();
        net.rooms = vec![make_room(0), make_room(1), make_room(2)];

        let mut n0 = make_node(DVec3::new(0.0, 0.0, 0.0), 0, 10);
        n0.edges_out = vec![0];
        let mut n1 = make_node(DVec3::new(20.0, 0.0, 0.0), 0, 10);
        n1.edges_in = vec![0];
        n1.edges_out = vec![1];
        let mut n2 = make_node(DVec3::new(20.0, 20.0, 0.0), 1, 11);
        n2.edges_in = vec![1];
        net.nodes = vec![n0, n1, n2];

        let mut obj0 = RoadObjectGeom::new(
            0,
            10,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(5.0, 0.0, 0.0),
                DVec3::new(10.0, 0.0, 0.0),
            ]),
        );
        obj0.width_range = [8.0, 10.0];
        obj0.surface_kind = 1;

        let mut obj1 = RoadObjectGeom::new(
            0,
            10,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(10.0, 0.0, 0.0),
                DVec3::new(20.0, 0.0, 0.0),
            ]),
        );
        obj1.width_range = [10.0, 12.0];
        obj1.surface_kind = 2;

        let c0 = RoadCurve::construct(VecPoly::line(
            DVec3::new(0.0, 10.0, 0.0),
            DVec3::new(20.0, 0.0, 0.0),
        ));
        let c1 = RoadCurve::construct(VecPoly::line(
            DVec3::new(0.0, 10.0, 0.0),
            DVec3::new(20.0, 10.0, 0.0),
        ));
        let mut obj2 = RoadObjectGeom::new(1, 11, RoadObjectShape::from_curves(vec![c0, c1]));
        obj2.width_range = [12.0, 14.0];
        obj2.surface_kind = 3;

        net.edges = vec![
            RoadEdgeGeom {
                id: 0,
                from_node: 0,
                to_node: 1,
                objects: vec![obj0, obj1],
                ..Default::default()
            },
            RoadEdgeGeom {
                id: 1,
                from_node: 1,
                to_node: 2,
                objects: vec![obj2],
                ..Default::default()
            },
        ];
        net.finish_network();
        net.collect_room_edges();
        net
    }
}

#[cfg(test)]
mod tests {
    use super::test_fixtures::build_sample_network;
    use super::*;
    use crate::poly::VecPoly;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn finish_network_collect_room_edges_and_idempotency() {
        let mut net = build_sample_network();
        assert!(approx(net.edges[0].length, 20.0, 1e-12));
        assert!(approx(net.edges[0].cumulative_length, 20.0, 1e-12));
        assert!(approx(net.edges[1].length, 20.0, 1e-9));
        assert!(approx(net.edges[1].cumulative_length, 40.0, 1e-9));

        // Bounds initialized from DBox::EMPTY (not 0), and step_param runs BEFORE extend:
        // For edge 1 (x = 20, y in [0, 20]), bounds.min.x MUST be 20.0 (not 0.0!).
        assert!(approx(net.edges[1].bounds.min.x, 20.0, 1e-12));
        assert!(approx(net.edges[1].bounds.max.x, 20.0, 1e-12));
        assert!(net.edges[1].bounds.min.y > 0.4 && net.edges[1].bounds.min.y < 0.6);
        assert!(approx(net.edges[1].bounds.max.y, 20.0, 1e-12));

        // Room object & edge indices: room 0 owns edge 0, node 1 connects to edge 1 -> edges [0, 1].
        assert_eq!(net.rooms[0].objects, vec![(0, 0), (0, 1)]);
        assert_eq!(net.rooms[1].objects, vec![(1, 0)]);
        assert!(net.rooms[2].objects.is_empty());
        assert_eq!(net.rooms[0].edges, vec![0, 1]);
        assert_eq!(net.rooms[1].edges, vec![0, 1]);
        assert!(net.rooms[2].edges.is_empty());

        // Calling finish_network + collect_room_edges twice stays identical (idempotent).
        let snap = net.clone();
        net.finish_network();
        net.collect_room_edges();
        assert_eq!(net, snap);
    }

    #[test]
    fn object_reverse_flag_swap_and_cost_cache_invalidation() {
        let mut net = build_sample_network();
        // Edge 0: obj0 (len 10, surface 1 => w=1.0), obj1 (len 10, surface 2 => w=1.5) => cost 25.0.
        assert!(approx(net.edge_cost(0, 0, 0), 25.0, 1e-12));
        assert!(approx(net.edge_cost(1, 0, 0), 25.0, 1e-12));

        // Mutating flags does NOT auto-clear cache until reset_edge_costs* is called (matches retail).
        net.or_edge_object_flags(0, 64);
        assert!(approx(net.edge_cost(0, 0, 0), 25.0, 1e-12));
        net.reset_edge_costs_for_side(0);
        assert!(approx(net.edge_cost(0, 0, 0), 250000.0, 1e-9));
        // Side 1 ignores obstacle/one-way 10000x multiplier.
        net.reset_edge_costs_for_side(1);
        assert!(approx(net.edge_cost(1, 0, 0), 25.0, 1e-12));

        // Bit 128 protects bit 64 from clear_edge_object_obstacle_flag.
        net.edges[0].objects[0].flags |= 128;
        net.clear_edge_object_obstacle_flag(0);
        assert_ne!(net.edges[0].objects[0].flags & 64, 0);
        assert_eq!(net.edges[0].objects[1].flags & 64, 0);

        net.reset_edge_costs();
        // obj0 blocked (10 * 1.0 * 10000 = 100000), obj1 unblocked (10 * 1.5 = 15).
        assert!(approx(net.edge_cost(0, 0, 0), 100015.0, 1e-9));

        // Reverse swaps 4 <-> 8 on both polyline and curve objects.
        let mut poly_obj = net.edges[0].objects[0].clone();
        poly_obj.flags = 4 | 16;
        poly_obj.reverse();
        assert_eq!(poly_obj.flags, 8 | 16);
        assert_eq!(poly_obj.shape.point_at(0.0, 0), DVec3::new(10.0, 0.0, 0.0));
        assert_eq!(poly_obj.shape.point_at(1.0, 1), DVec3::new(0.0, 0.0, 0.0));

        let mut curve_obj = net.edges[1].objects[0].clone();
        curve_obj.flags = 8 | 32;
        curve_obj.reverse();
        assert_eq!(curve_obj.flags, 4 | 32);
        assert!(approx(curve_obj.shape.point_at(0.0, 0).y, 20.0, 1e-12));
        assert!(approx(curve_obj.shape.point_at(1.0, 1).y, 0.0, 1e-12));

        // OOB side/dir/edge fail closed to 0.0.
        assert_eq!(net.edge_cost(2, 0, 0), 0.0);
        assert_eq!(net.edge_cost(0, 0, -1), 0.0);
        assert_eq!(net.edge_cost(0, 99, 0), 0.0);
    }

    #[test]
    fn curve_shape_nan_single_swap_advance_oob_and_segment_len() {
        let c0 = RoadCurve::construct(VecPoly::line(
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, 0.0),
        ));
        let c1 = RoadCurve::construct(VecPoly::line(
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(10.0, 0.0, 0.0),
        ));
        let shape = RoadObjectShape::from_curves(vec![c0, c1]);

        // Single-swap NaN guard on nearest_in_range : MUST NOT stack-overflow.
        let mut best = 100.0;
        let mut t_out = 0.0;
        let mut seg_out = -1;
        let _ = shape.nearest_in_range(
            DVec3::new(5.0, 1.0, 0.0),
            &mut best,
            &mut t_out,
            &mut seg_out,
            f64::NAN,
            0,
            0.5,
            0,
        );
        // Reversed range swaps once and finds nearest on curve 0.
        best = 100.0;
        assert!(shape.nearest_in_range(
            DVec3::new(4.0, 2.0, 0.0),
            &mut best,
            &mut t_out,
            &mut seg_out,
            0.8,
            1,
            0.2,
            0,
        ));
        assert_eq!(seg_out, 0);
        assert!(approx(t_out, 0.4, 1e-9));

        // Backward advance/step_param guard upper OOB seg without panic.
        let mut t = 0.5;
        let mut d = -2.0;
        let mut eps = 0.1;
        let mut seg = 9;
        assert!(!shape.advance(&mut t, &mut d, &mut eps, &mut seg));
        assert!(!shape.step_param(&mut t, -0.1, &mut seg));
        // Zero delta returns false.
        seg = 0;
        let mut zero = 0.0;
        assert!(!shape.advance(&mut t, &mut zero, &mut eps, &mut seg));
        assert!(!shape.step_param(&mut t, 0.0, &mut seg));

        // segment_len : count sentinel shifts to last curve + 1.0, non-swapping when seg1 > seg2.
        assert!(approx(shape.segment_len(0.0, 0, 0.0, 2), 20.0, 1e-9));
        // seg1 = 1 (t1=0.5) > seg2 = 0 (t2=0.25): curve[1](0.5..1.0)=5 + curve[0](0.0..0.25)=2.5 = 7.5.
        assert!(approx(shape.segment_len(0.5, 1, 0.25, 0), 7.5, 1e-9));
        // Empty and OOB return 0.0.
        assert_eq!(shape.segment_len(0.0, -1, 1.0, 0), 0.0);
        assert_eq!(shape.segment_len(0.0, 0, 1.0, 5), 0.0);
        let empty = RoadObjectShape::from_curves(Vec::new());
        assert_eq!(empty.segment_len(0.0, 0, 1.0, 0), 0.0);

        // Regression (Finding #1): empty Curves / 0-point Polyline in finish_network MUST NOT hang.
        let mut empty_net = RoadNetwork::new();
        empty_net.rooms.push(RoomGeom::default());
        empty_net.edges.push(RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 0,
            objects: vec![
                RoadObjectGeom::new(0, 0, RoadObjectShape::from_curves(Vec::new())),
                RoadObjectGeom::new(0, 0, RoadObjectShape::from_polyline(Vec::new())),
            ],
            ..Default::default()
        });
        empty_net.finish_network();
        assert_eq!(empty_net.edges[0].bounds, DBox::EMPTY);
        assert_eq!(empty_net.edges[0].length, 0.0);

        // Regression (Finding #5a/b): 3-curve nearest_in_range middle-curve loop + backward advance/step_param across seg 1 -> 0.
        let c_a = RoadCurve::construct(VecPoly::line(
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, 0.0),
        ));
        let c_b = RoadCurve::construct(VecPoly::line(
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(10.0, 0.0, 0.0),
        ));
        let c_c = RoadCurve::construct(VecPoly::line(
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(20.0, 0.0, 0.0),
        ));
        let three = RoadObjectShape::from_curves(vec![c_a, c_b, c_c]);
        best = 100.0;
        assert!(three.nearest_in_range(
            DVec3::new(14.0, 1.0, 0.0),
            &mut best,
            &mut t_out,
            &mut seg_out,
            0.2,
            0,
            0.8,
            2,
        ));
        assert_eq!(seg_out, 1);
        assert!(approx(t_out, 0.4, 1e-9));

        // Backward advance across curve boundary (seg 1, t=0.3, d=-6.0 -> seg 0, t=0.7, d=0.0).
        let mut bt = 0.3;
        let mut bd = -6.0;
        let mut beps = 0.1;
        let mut bseg = 1;
        assert!(!three.advance(&mut bt, &mut bd, &mut beps, &mut bseg));
        assert_eq!(bseg, 0);
        assert!(approx(bt, 0.7, 1e-6));
        assert!(approx(bd, 0.0, 1e-9));

        // Backward step_param follows retail `bounded_step` semantics:
        // first call clamps `st = 0.2` to `0.0` on seg 1 (returns false);
        // second call sees `st == 0.0`, crosses `seg 1 -> 0` with `st = 1.0`, and steps to `0.5` (returns false).
        let mut st = 0.2;
        let mut sseg = 1;
        assert!(!three.step_param(&mut st, -0.5, &mut sseg));
        assert_eq!(sseg, 1);
        assert_eq!(st, 0.0);
        assert!(!three.step_param(&mut st, -0.5, &mut sseg));
        assert_eq!(sseg, 0);
        assert!(approx(st, 0.5, 1e-12));
        // Stepping to 0.0 on seg 0 clamps to 0.0 (returns false), then next call at 0.0 returns true.
        assert!(!three.step_param(&mut st, -1.5, &mut sseg));
        assert_eq!(sseg, 0);
        assert_eq!(st, 0.0);
        assert!(three.step_param(&mut st, -1.5, &mut sseg));
        assert_eq!(sseg, 0);
        assert_eq!(st, 0.0);
    }
}
