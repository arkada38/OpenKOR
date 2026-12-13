//! 3D spatial projections and trajectory search on [`RoadNetwork`]
//! (`RoadObjs_FindBetween`, `Ai_FindClosestHops`, `Ai_FindPositionOnATrajectory2`,
//! `Ai_FindPlayerPosition`, `Ai_GetPositionId{All,Room,VRoom,Ex,V,RV}`).

use openkor_math::{DVec3, safe_sqrt};

use crate::graph::{PositionId, edge_end, edge_start};
use crate::route::Hop;
use crate::{eq_or_unordered, lt_or_unordered};

use super::{RoadEdgeGeom, RoadNetwork, SpatialDiag};

/// Helper constructing the retail `FC_Result` position.
#[inline]
fn fc_result(edge_id: i32, t: f64, seg: i32, obj: i32, hop: i32) -> PositionId {
    PositionId {
        road: edge_id,
        node: -1,
        t,
        segment: seg,
        object: obj,
        flags: 0,
        m_28: hop,
    }
}

/// Walks objects `[obj0..=obj1]` (`obj0 <= obj1`) finding the closest point (`FC_Walk`).
#[allow(clippy::too_many_arguments)]
fn fc_walk(
    edge: &RoadEdgeGeom,
    v: DVec3,
    md: &mut f64,
    t_out: &mut f64,
    seg_out: &mut i32,
    best_obj: &mut i32,
    t0: f64,
    seg0: i32,
    obj0: i32,
    t1: f64,
    seg1: i32,
    obj1: i32,
) -> bool {
    let n = i32::try_from(edge.objects.len()).unwrap_or(i32::MAX);
    if obj0 < 0 || obj1 < 0 || obj0 >= n || obj1 >= n || obj0 > obj1 {
        return false;
    }
    let mut hit = false;
    if obj0 == obj1 {
        if edge.objects[obj0 as usize]
            .shape
            .nearest_in_range(v, md, t_out, seg_out, t0, seg0, t1, seg1)
        {
            hit = true;
            *best_obj = obj0;
        }
        return hit;
    }
    let last_seg = edge.objects[obj0 as usize].shape.segment_count() - 1;
    if edge.objects[obj0 as usize]
        .shape
        .nearest_in_range(v, md, t_out, seg_out, t0, seg0, 1.0, last_seg)
    {
        hit = true;
        *best_obj = obj0;
    }
    for k in (obj0 + 1)..obj1 {
        if edge.objects[k as usize]
            .shape
            .nearest_all(v, md, t_out, seg_out)
        {
            hit = true;
            *best_obj = k;
        }
    }
    if edge.objects[obj1 as usize]
        .shape
        .nearest_in_range(v, md, t_out, seg_out, 0.0, 0, t1, seg1)
    {
        hit = true;
        *best_obj = obj1;
    }
    hit
}

impl RoadNetwork {
    /// Closest point on `edge_id` between `(t1, seg1, obj1)` and `(t2, seg2, obj2)` in either
    /// order (`RoadObjs_FindBetween`).
    ///
    /// Uses a single conditional swap instead of retail's `for (;;)` loop so `NaN` parameters
    /// cannot hang.
    #[allow(clippy::too_many_arguments)]
    pub fn find_between_objects(
        &self,
        edge_id: i32,
        v: DVec3,
        md: &mut f64,
        t_out: &mut f64,
        seg_out: &mut i32,
        obj_out: &mut i32,
        mut t1: f64,
        mut seg1: i32,
        mut obj1: i32,
        mut t2: f64,
        mut seg2: i32,
        mut obj2: i32,
    ) -> bool {
        let Some(edge) = self.get_edge(edge_id) else {
            return false;
        };
        let swap = if obj2 < obj1 {
            true
        } else if obj2 != obj1 {
            false
        } else if seg2 < seg1 {
            true
        } else if seg2 != seg1 {
            false
        } else {
            lt_or_unordered(t2, t1)
        };
        if swap {
            core::mem::swap(&mut t1, &mut t2);
            core::mem::swap(&mut seg1, &mut seg2);
            core::mem::swap(&mut obj1, &mut obj2);
        }
        fc_walk(
            edge, v, md, t_out, seg_out, obj_out, t1, seg1, obj1, t2, seg2, obj2,
        )
    }

    /// Helper producing `edge_start` or `edge_end` for `edge` inside `find_closest_hops`.
    fn edge_endpoint_pos(
        &self,
        edge: &RoadEdgeGeom,
        at_start: bool,
        on_diag: &mut impl FnMut(SpatialDiag),
    ) -> PositionId {
        if at_start {
            edge_start(
                edge.id,
                edge.from_node,
                self.node_count(),
                self.edge_count(),
                |d| on_diag(SpatialDiag::Graph(d)),
            )
        } else {
            let obj_count = i32::try_from(edge.objects.len()).unwrap_or(i32::MAX);
            let last_segs = edge.objects.last().map_or(0, |o| o.shape.segment_count());
            edge_end(
                edge.id,
                edge.to_node,
                obj_count,
                last_segs,
                self.node_count(),
                self.edge_count(),
                |d| on_diag(SpatialDiag::Graph(d)),
            )
        }
    }

    /// Finds the closest point to `v` along `hops` between `from` and `to`
    /// (`Ai_FindClosestHops`).
    ///
    /// Preserves retail's in-out `out: &mut PositionId` contract: when `from.m_28 < to.m_28`
    /// and nothing improves `*md`, `*out` keeps its caller-supplied value, whereas when
    /// `from.m_28 == to.m_28` on a valid edge `*out` is unconditionally overwritten with
    /// `(edge, d, seg, best, from.m_28)`.
    #[allow(clippy::too_many_arguments)]
    pub fn find_closest_hops(
        &self,
        v: DVec3,
        md: &mut f64,
        hops: &[Hop],
        out: &mut PositionId,
        mut from: PositionId,
        mut to: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) {
        if from.road == to.road
            && from.node == to.node
            && eq_or_unordered(from.t, to.t)
            && from.segment == to.segment
            && from.object == to.object
            && from.flags == to.flags
        {
            *out = from;
            return;
        }
        if from.m_28 > to.m_28 {
            core::mem::swap(&mut from, &mut to);
        }
        let hop_count = i32::try_from(hops.len()).unwrap_or(i32::MAX);
        if from.m_28 < 0 || from.m_28 >= hop_count || to.m_28 < 0 || to.m_28 >= hop_count {
            return;
        }

        let mut d = 0.0_f64;
        let mut seg = 0_i32;
        let mut best = 0_i32;

        if from.m_28 == to.m_28 {
            let edge_id = hops[from.m_28 as usize].edge;
            if self.get_edge(edge_id).is_none() {
                *out = from;
                return;
            }
            self.find_between_objects(
                edge_id,
                v,
                md,
                &mut d,
                &mut seg,
                &mut best,
                from.t,
                from.segment,
                from.object,
                to.t,
                to.segment,
                to.object,
            );
            *out = fc_result(edge_id, d, seg, best, from.m_28);
        } else {
            let start_hop = hops[from.m_28 as usize];
            if let Some(edge) = self.get_edge(start_hop.edge) {
                let l = self.edge_endpoint_pos(edge, (start_hop.dir & 1) != 0, &mut on_diag);
                if self.find_between_objects(
                    start_hop.edge,
                    v,
                    md,
                    &mut d,
                    &mut seg,
                    &mut best,
                    from.t,
                    from.segment,
                    from.object,
                    l.t,
                    l.segment,
                    l.object,
                ) {
                    *out = fc_result(start_hop.edge, d, seg, best, from.m_28);
                }
            }

            for h in (from.m_28 + 1)..to.m_28 {
                let hop_edge = hops[h as usize].edge;
                let Some(he) = self.get_edge(hop_edge) else {
                    continue;
                };
                let mut hit = false;
                for (k, obj) in he.objects.iter().enumerate() {
                    if obj.shape.nearest_all(v, md, &mut d, &mut seg) {
                        hit = true;
                        best = k as i32;
                    }
                }
                if hit {
                    *out = fc_result(hop_edge, d, seg, best, h);
                }
            }

            let end_hop = hops[to.m_28 as usize];
            if let Some(edge) = self.get_edge(end_hop.edge) {
                let l = self.edge_endpoint_pos(edge, (end_hop.dir & 1) == 0, &mut on_diag);
                if self.find_between_objects(
                    end_hop.edge,
                    v,
                    md,
                    &mut d,
                    &mut seg,
                    &mut best,
                    to.t,
                    to.segment,
                    to.object,
                    l.t,
                    l.segment,
                    l.object,
                ) {
                    *out = fc_result(end_hop.edge, d, seg, best, to.m_28);
                }
            }
        }

        if out.m_28 >= 0
            && let Some(h) = hops.get(out.m_28 as usize)
        {
            if (h.dir & 1) != 0 {
                out.flags |= 1;
            } else {
                out.flags &= !1;
            }
        }
    }

    /// Re-resolves `pos.m_28` when the named hop does not match `pos`'s valid road or node
    /// (`Trajectory_Index`, `ai_world.cpp:14184`), avoiding `-1 == -1` false matches on
    /// node-only positions against terminal hops or mid-road positions against malformed hops.
    fn verify_trajectory_index(&self, hops: &[Hop], pos: &mut PositionId) {
        let on_hop = if pos.m_28 >= 0 {
            hops.get(pos.m_28 as usize).is_some_and(|h| {
                let same_edge = pos.road >= 0 && h.edge == pos.road;
                let same_node = pos.node >= 0 && pos.node == h.node;
                same_edge || same_node
            })
        } else {
            false
        };
        if !on_hop {
            pos.m_28 = self.find_position_hops(hops, *pos);
        }
    }

    /// Finds the closest position to `v` on `hops` between `from` and `to`
    /// (`Ai_FindPositionOnATrajectory2`).
    pub fn find_position_on_trajectory2(
        &self,
        hops: &[Hop],
        fallback_pos: PositionId,
        v: [f32; 3],
        mut from: PositionId,
        mut to: PositionId,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        if to.m_28 == -1 {
            to.m_28 = self.find_position_hops(hops, to);
        }
        if from.m_28 == -1 {
            from.m_28 = self.find_position_hops(hops, from);
        }
        if to.m_28 == -1 {
            on_diag(SpatialDiag::InternalError {
                code: 1,
                line: 16173,
                message: "Error 09623",
            });
        }
        if from.m_28 == -1 {
            on_diag(SpatialDiag::InternalError {
                code: 1,
                line: 16175,
                message: "Error 09624",
            });
        }
        self.verify_trajectory_index(hops, &mut to);
        self.verify_trajectory_index(hops, &mut from);
        if to.m_28 == -1 {
            on_diag(SpatialDiag::InternalError {
                code: 1,
                line: 16189,
                message: "Error 09625",
            });
        }
        if from.m_28 == -1 {
            on_diag(SpatialDiag::InternalError {
                code: 1,
                line: 16191,
                message: "Error 09626",
            });
        }
        let mut r = fallback_pos;
        let w = DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
        let mut md = f64::MAX;
        self.find_closest_hops(w, &mut md, hops, &mut r, from, to, &mut on_diag);
        r
    }

    /// Finds the position on `hops` closest to `v`, biased toward `approx.road` (`md * 1.5 + 10.0`),
    /// falling back to [`Self::get_position_id_all`] and snapping to the destination node within `0.1`
    /// (`PlayerPosition_Find` / `Ai_FindPlayerPosition`).
    ///
    /// Runs at most 2 passes (tightened `approx` bound then `f64::MAX`) to guarantee termination
    /// on empty-edge hops or `NaN` query coordinates.
    pub fn find_player_position(
        &self,
        hops: &[Hop],
        approx: PositionId,
        v: DVec3,
        target_node_override: Option<i32>,
        diag_line: i32,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        if hops.len() == 1 {
            return PositionId::at_node(hops[0].node);
        }

        let mut md = f64::MAX;
        let mut d = 0.0_f64;
        let mut seg = 0_i32;
        let mut best = 0_i32;
        let mut r = PositionId::nowhere();

        if approx.road != -1 && self.get_edge(approx.road).is_some() {
            let n = i32::try_from(hops.len()).unwrap_or(i32::MAX);
            let hop_idx = if approx.m_28 >= 0 && approx.m_28 < n {
                hops[(approx.m_28 as usize)..]
                    .iter()
                    .position(|h| h.edge == approx.road)
                    .map(|off| approx.m_28 as usize + off)
                    .or_else(|| hops.iter().position(|h| h.edge == approx.road))
            } else {
                hops.iter().position(|h| h.edge == approx.road)
            };
            if let Some(hi) = hop_idx {
                let re = &self.edges[approx.road as usize];
                for (k, obj) in re.objects.iter().enumerate() {
                    if obj.shape.nearest_all(v, &mut md, &mut d, &mut seg) {
                        best = k as i32;
                    }
                }
                r = PositionId {
                    road: approx.road,
                    node: -1,
                    t: d,
                    segment: seg,
                    object: best,
                    flags: 0,
                    m_28: hi as i32,
                };
                md = md * 1.5 + 10.0;
            }
        }

        for pass in 0..2 {
            let mut found = false;
            for (hi, hop) in hops.iter().enumerate() {
                let Some(edge) = self.get_edge(hop.edge) else {
                    continue;
                };
                let mut hit = false;
                for (k, obj) in edge.objects.iter().enumerate() {
                    if obj.shape.nearest_all(v, &mut md, &mut d, &mut seg) {
                        hit = true;
                        best = k as i32;
                    }
                }
                if hit {
                    r = PositionId {
                        road: edge.id,
                        node: -1,
                        t: d,
                        segment: seg,
                        object: best,
                        flags: if hop.node >= 0 && hop.node == edge.to_node {
                            1
                        } else {
                            0
                        },
                        m_28: hi as i32,
                    };
                    found = true;
                }
            }
            if found || hops.is_empty() || pass == 1 {
                break;
            }
            md = f64::MAX;
            d = 0.0;
            seg = 0;
            best = 0;
        }

        if r.road == -1 {
            r = self.get_position_id_all(v, &mut on_diag);
        }

        if (r.road != -1 || r.node != -1)
            && let Some(last_hop) = hops.last()
        {
            let last_node = target_node_override.unwrap_or(last_hop.node);
            if last_node >= 0
                && let Some(node_geom) = self.nodes.get(last_node as usize)
            {
                let q = self.point_of(r, &mut on_diag);
                let dx = q.x - node_geom.pos.x;
                let dy = q.y - node_geom.pos.y;
                let dz = q.z - node_geom.pos.z;
                if 0.1 > safe_sqrt((dx * dx + dy * dy) + dz * dz) {
                    r.node = last_node;
                }
            }
        }

        if !self.position_valid(r) {
            on_diag(SpatialDiag::InvalidPositionId {
                line: diag_line,
                pos: r,
            });
        }
        r
    }

    /// Closest position to `v` across all roads in the world (`Ai_GetPositionIdAll`,
    /// ).
    ///
    /// Emits `14766` when `edges` is empty and `14780` when no object matches, returning
    /// [`PositionId::nowhere`] immediately without dereferencing a null edge.
    pub fn get_position_id_all(
        &self,
        v: DVec3,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        if self.edges.is_empty() {
            on_diag(SpatialDiag::InternalError {
                code: 100,
                line: 14766,
                message: "No roads defined",
            });
        }
        let mut best = f64::MAX;
        let mut t = 0.0_f64;
        let mut seg = 0_i32;
        let mut obj = 0_i32;
        let mut best_edge: Option<i32> = None;

        for (edge_idx, edge) in self.edges.iter().enumerate() {
            let mut found = false;
            for (k, ro) in edge.objects.iter().enumerate() {
                if ro.shape.nearest_all(v, &mut best, &mut t, &mut seg) {
                    found = true;
                    obj = k as i32;
                }
            }
            if found {
                best_edge = Some(edge_idx as i32);
            }
        }

        let Some(road) = best_edge else {
            on_diag(SpatialDiag::InternalError {
                code: 100,
                line: 14780,
                message: "Internal error 59812",
            });
            return PositionId::nowhere();
        };

        let pos = PositionId {
            road,
            node: -1,
            t,
            segment: seg,
            object: obj,
            flags: 0,
            m_28: -1,
        };
        if !self.position_valid(pos) {
            on_diag(SpatialDiag::InvalidPositionId { line: 14783, pos });
        }
        pos
    }

    /// Shared implementation of `Ai_GetPositionIdRoom` (`skip_flag_0x20 = false`, lines `14790`/`14803`)
    /// and `Ai_GetPositionIdVRoom` (`skip_flag_0x20 = true`, lines `14831`/`14844`) (`RoomPosition_Find`).
    ///
    /// Preserves retail `best == 0` behavior: only empty or out-of-bounds rooms return
    /// [`PositionId::nowhere`]; a non-empty room with zero hits still uses `room.objects[0]`
    /// with `t = 0.0, segment = 0` and runs `line2` validation.
    fn get_position_id_room_impl(
        &self,
        room: i32,
        v: DVec3,
        skip_flag_0x20: bool,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        let (line1, line2) = if skip_flag_0x20 {
            (14831, 14844)
        } else {
            (14790, 14803)
        };
        if !self.is_valid_room(room) {
            on_diag(SpatialDiag::InvalidRoomId { line: line1, room });
            return PositionId::nowhere();
        }
        let room_geom = &self.rooms[room as usize];
        if room_geom.objects.is_empty() {
            return PositionId::nowhere();
        }

        let mut md = f64::MAX;
        let mut d = 0.0_f64;
        let mut seg = 0_i32;
        let mut best = 0_usize;

        for (i, &(edge_id, obj_idx)) in room_geom.objects.iter().enumerate() {
            let Some(ro) = self.get_object(edge_id, obj_idx) else {
                continue;
            };
            if skip_flag_0x20 && ((ro.flags >> 5) & 1) != 0 {
                continue;
            }
            if ro.shape.nearest_all(v, &mut md, &mut d, &mut seg) {
                best = i;
            }
        }

        let (best_edge, best_obj_idx) = room_geom.objects[best];
        let (road, object) = match self.get_object(best_edge, best_obj_idx) {
            Some(ro) => (ro.edge_id, ro.object_index),
            None => (best_edge, best_obj_idx),
        };
        let pos = PositionId {
            road,
            node: -1,
            t: d,
            segment: seg,
            object,
            flags: 0,
            m_28: -1,
        };
        if !self.position_valid(pos) {
            on_diag(SpatialDiag::InvalidPositionId { line: line2, pos });
        }
        pos
    }

    /// Closest position among `room`'s road objects (`Ai_GetPositionIdRoom`).
    pub fn get_position_id_room(
        &self,
        room: i32,
        v: DVec3,
        on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        self.get_position_id_room_impl(room, v, false, on_diag)
    }

    /// Closest position among `room`'s road objects not flagged `0x20` (`Ai_GetPositionIdVRoom`,
    /// ).
    pub fn get_position_id_vroom(
        &self,
        room: i32,
        v: DVec3,
        on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        self.get_position_id_room_impl(room, v, true, on_diag)
    }

    /// Closest position on `room`'s collected edges (or anywhere when `room == -1`)
    /// (`Ai_GetPositionIdEx`).
    ///
    /// Matches retail: emits `14730` when `edges` is empty, does NOT emit `InvalidRoomId` on OOB
    /// `room`, and emits `14744` (`"Internal error 59812"`) when nothing matches (returning
    /// [`PositionId::nowhere`] safely).
    pub fn get_position_id_ex(
        &self,
        room: i32,
        v: DVec3,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        if room == -1 {
            return self.get_position_id_all(v, &mut on_diag);
        }
        if self.edges.is_empty() {
            on_diag(SpatialDiag::InternalError {
                code: 100,
                line: 14730,
                message: "No roads defined",
            });
        }
        let mut md = f64::MAX;
        let mut d = 0.0_f64;
        let mut seg = 0_i32;
        let mut best = 0_i32;
        let mut found_edge: Option<i32> = None;

        if self.is_valid_room(room) {
            for &edge_id in &self.rooms[room as usize].edges {
                let Some(edge) = self.get_edge(edge_id) else {
                    continue;
                };
                let mut hit = false;
                for (i, ro) in edge.objects.iter().enumerate() {
                    if ro.shape.nearest_all(v, &mut md, &mut d, &mut seg) {
                        hit = true;
                        best = i as i32;
                    }
                }
                if hit {
                    found_edge = Some(edge.id);
                }
            }
        }

        let Some(road) = found_edge else {
            on_diag(SpatialDiag::InternalError {
                code: 100,
                line: 14744,
                message: "Internal error 59812",
            });
            return PositionId::nowhere();
        };

        let pos = PositionId {
            road,
            node: -1,
            t: d,
            segment: seg,
            object: best,
            flags: 0,
            m_28: -1,
        };
        if !self.position_valid(pos) {
            on_diag(SpatialDiag::InvalidPositionId { line: 14747, pos });
        }
        pos
    }

    /// Float-vector wrapper for [`Self::get_position_id_all`] (`Ai_GetPositionIdV`).
    pub fn get_position_id_v(&self, v: [f32; 3], on_diag: impl FnMut(SpatialDiag)) -> PositionId {
        self.get_position_id_all(
            DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])),
            on_diag,
        )
    }

    /// Float-vector room wrapper (`Ai_GetPositionIdRV`).
    ///
    /// Preserves retail double room check: emits `InvalidRoomId { line: 14878 }` on OOB `room`
    /// and still calls [`Self::get_position_id_room`] (which emits `14790`).
    pub fn get_position_id_rv(
        &self,
        room: i32,
        v: [f32; 3],
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        if !self.is_valid_room(room) {
            on_diag(SpatialDiag::InvalidRoomId { line: 14878, room });
        }
        self.get_position_id_room(
            room,
            DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])),
            &mut on_diag,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_fixtures::build_sample_network;
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn find_between_and_find_closest_hops_cover_swap_nan_inout_and_reversed_hops() {
        let net = build_sample_network();
        let mut diags = Vec::new();

        // find_between_objects with reversed bounds swaps once and finds (15, 0, 0) on obj 1.
        let mut md = f64::MAX;
        let mut t = 0.0;
        let mut seg = 0;
        let mut obj = 0;
        assert!(net.find_between_objects(
            0,
            DVec3::new(15.0, 2.0, 0.0),
            &mut md,
            &mut t,
            &mut seg,
            &mut obj,
            1.0,
            0,
            1,
            0.0,
            0,
            0,
        ));
        assert_eq!((obj, seg), (1, 0));
        assert!(approx(t, 0.5, 1e-12));

        // Single-swap NaN guard on find_between_objects terminates cleanly without hanging.
        let _ = net.find_between_objects(
            0,
            DVec3::new(5.0, 1.0, 0.0),
            &mut md,
            &mut t,
            &mut seg,
            &mut obj,
            f64::NAN,
            0,
            0,
            0.5,
            0,
            0,
        );

        // find_closest_hops across 2 reversed hops (dir == 1 sets out.flags |= 1).
        let hops = [Hop::new(2, 1, 1, 0), Hop::new(1, 0, 1, 0), Hop::terminal(0)];
        let from = PositionId {
            road: 1,
            node: -1,
            t: 0.8,
            segment: 1,
            object: 0,
            flags: 1,
            m_28: 0,
        };
        let to = PositionId {
            road: 0,
            node: -1,
            t: 0.2,
            segment: 0,
            object: 0,
            flags: 1,
            m_28: 1,
        };
        let mut out = PositionId::nowhere();
        let mut md2 = f64::MAX;
        net.find_closest_hops(
            DVec3::new(12.0, 1.0, 0.0),
            &mut md2,
            &hops,
            &mut out,
            from,
            to,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!(
            (out.road, out.object, out.m_28, out.flags & 1),
            (0, 1, 1, 1)
        );
        assert!(approx(out.t, 0.2, 1e-12));

        // Multi-hop zero-hit preserves caller's in-out `out`.
        let sentinel_out = PositionId {
            road: 0,
            node: -1,
            t: 0.33,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: 1,
        };
        let mut preserved = sentinel_out;
        let mut tiny_md = 0.0001;
        net.find_closest_hops(
            DVec3::new(1000.0, 1000.0, 0.0),
            &mut tiny_md,
            &hops,
            &mut preserved,
            from,
            to,
            |_| {},
        );
        // `out` kept t=0.33, only final dir & 1 toggled on out.m_28 = 1.
        assert_eq!(preserved.t, 0.33);
        assert_eq!(preserved.flags & 1, 1);

        // Same-hop valid edge writes FC_Result unconditionally even on zero hits.
        let mut same_out = sentinel_out;
        let mut zero_md = 0.0001;
        let same_to = PositionId { t: 0.1, ..from };
        net.find_closest_hops(
            DVec3::new(1000.0, 1000.0, 0.0),
            &mut zero_md,
            &hops,
            &mut same_out,
            from,
            same_to,
            |_| {},
        );
        assert_eq!(
            (same_out.road, same_out.t, same_out.m_28, same_out.flags & 1),
            (1, 0.0, 0, 1)
        );

        // Regression (Finding #5e): `from.m_28 > to.m_28` swap AND middle-hop loop (including `edge < 0` skip).
        let hops4 = [
            Hop::new(2, 1, 1, 0),
            Hop::new(1, -1, 0, 0), // middle hop with invalid edge < 0 (skipped safely)
            Hop::new(1, 0, 1, 0),  // middle hop with valid edge 0
            Hop::new(0, 1, 0, 0),
        ];
        let mut mid_out = PositionId::nowhere();
        let mut mid_md = f64::MAX;
        let p_hi = PositionId {
            road: 1,
            node: -1,
            t: 0.9,
            segment: 1,
            object: 0,
            flags: 0,
            m_28: 3,
        };
        let p_lo = PositionId {
            road: 1,
            node: -1,
            t: 0.9,
            segment: 1,
            object: 0,
            flags: 1,
            m_28: 0,
        };
        // Passing (p_hi, p_lo) triggers `from.m_28 > to.m_28` swap and finds (12, 1, 0) on middle hop 2 (edge 0).
        net.find_closest_hops(
            DVec3::new(12.0, 1.0, 0.0),
            &mut mid_md,
            &hops4,
            &mut mid_out,
            p_hi,
            p_lo,
            |_| {},
        );
        assert_eq!(
            (
                mid_out.road,
                mid_out.object,
                mid_out.m_28,
                mid_out.flags & 1
            ),
            (0, 1, 2, 1)
        );
    }

    #[test]
    fn trajectory2_and_find_player_position_cover_terminal_trap_snaps_and_nan() {
        let net = build_sample_network();
        let hops = [Hop::new(0, 0, 0, 0), Hop::new(1, 1, 0, 0), Hop::terminal(2)];
        let mut diags = Vec::new();

        // Trajectory_Index `-1 == -1` trap: node-only `at_node(0)` with stale `m_28 = 2`
        // (pointing at terminal hop `{node: 2, edge: -1}`) MUST NOT false-match `-1 == -1`;
        // it must re-resolve to hop 0!
        let mut stale_from = PositionId::at_node(0);
        stale_from.m_28 = 2;
        let to = PositionId {
            road: 1,
            node: -1,
            t: 1.0,
            segment: 1,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        let p = net.find_position_on_trajectory2(
            &hops,
            PositionId::nowhere(),
            [15.0, 1.0, 0.0],
            stale_from,
            to,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!((p.road, p.object, p.m_28), (0, 1, 0));

        // Missing from/to emit level=1 errors 09623..09626 in to-then-from order.
        diags.clear();
        let _ = net.find_position_on_trajectory2(
            &hops,
            PositionId::nowhere(),
            [0.0, 0.0, 0.0],
            PositionId::nowhere(),
            PositionId::nowhere(),
            |d| diags.push(d),
        );
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InternalError {
                    code: 1,
                    line: 16173,
                    message: "Error 09623"
                },
                SpatialDiag::InternalError {
                    code: 1,
                    line: 16175,
                    message: "Error 09624"
                },
                SpatialDiag::InternalError {
                    code: 1,
                    line: 16189,
                    message: "Error 09625"
                },
                SpatialDiag::InternalError {
                    code: 1,
                    line: 16191,
                    message: "Error 09626"
                },
            ]
        );

        // find_player_position snaps to destination node 2 when within 0.1 and sets dir bit from hop.node == edge.to_node.
        diags.clear();
        let near_end = net.find_player_position(
            &hops,
            PositionId::init(0, -1, 0.0),
            DVec3::new(20.0, 19.95, 0.0),
            None,
            16145,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!(
            (near_end.road, near_end.node, near_end.flags & 1),
            (1, 2, 0)
        );

        // Reversed hop sets flags |= 1 via hop.node == edge.to_node.
        let rev_hops = [Hop::new(1, 0, 0, 0), Hop::terminal(0)];
        let on_rev = net.find_player_position(
            &rev_hops,
            PositionId::nowhere(),
            DVec3::new(5.0, 0.0, 0.0),
            None,
            16145,
            |d| diags.push(d),
        );
        assert_eq!((on_rev.road, on_rev.flags & 1), (0, 1));

        // 2-pass NaN guard + Regression (Finding #2): NaN query on a route ending at node 0 (0,0,0)
        // MUST NOT snap `nowhere()` to node 0 or emit a spurious `14389` diagnostic!
        let origin_end_hops = [Hop::new(1, 0, 1, 0), Hop::terminal(0)];
        diags.clear();
        let p_nan = net.find_player_position(
            &origin_end_hops,
            PositionId::nowhere(),
            DVec3::new(f64::NAN, 0.0, 0.0),
            None,
            16145,
            |d| diags.push(d),
        );
        assert_eq!(p_nan, PositionId::nowhere());
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InternalError {
                    code: 100,
                    line: 14780,
                    message: "Internal error 59812",
                },
                SpatialDiag::InvalidPositionId {
                    line: 16145,
                    pos: PositionId::nowhere(),
                },
            ]
        );

        // Regression (Finding #3): mid-road position (`pos.node == -1`) pointing at a malformed hop
        // with `h.node == -1` MUST NOT false-match `-1 == -1` in `verify_trajectory_index`.
        let malformed_hops = [
            Hop::new(-1, 1, 0, 0),
            Hop::new(0, 0, 0, 0),
            Hop::terminal(1),
        ];
        let mid_road_stale = PositionId {
            road: 0,
            node: -1,
            t: 0.5,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: 0, // points at malformed hop {node: -1, edge: 1}, NOT edge 0!
        };
        let to_end = PositionId {
            road: 0,
            node: -1,
            t: 1.0,
            segment: 0,
            object: 1,
            flags: 0,
            m_28: 1,
        };
        diags.clear();
        let p_re = net.find_position_on_trajectory2(
            &malformed_hops,
            PositionId::nowhere(),
            [15.0, 0.0, 0.0],
            mid_road_stale,
            to_end,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!((p_re.road, p_re.object, p_re.m_28), (0, 1, 1));
    }

    #[test]
    fn world_and_room_position_lookups_cover_empty_0x20_double_rv_and_ex() {
        let mut net = build_sample_network();
        let mut diags = Vec::new();

        // get_position_id_all / get_position_id_v finds closest point on curve edge 1.
        let p_all = net.get_position_id_v([20.0, 15.0, 0.0], |d| diags.push(d));
        assert!(diags.is_empty());
        assert_eq!((p_all.road, p_all.object, p_all.segment), (1, 0, 1));
        assert!(approx(p_all.t, 0.5, 1e-9));

        // Empty room 2 returns PositionId::nowhere() without diagnostics.
        assert_eq!(
            net.get_position_id_room(2, DVec3::new(0.0, 0.0, 0.0), |d| diags.push(d)),
            PositionId::nowhere()
        );
        assert!(diags.is_empty());

        // VRoom skips 0x20-flagged objects; when ALL objects in a non-empty room are flagged 0x20,
        // retail still falls back to objs[0] with t = 0.0, seg = 0!
        net.edges[0].objects[0].flags |= 0x20;
        let p_vr = net.get_position_id_vroom(0, DVec3::new(2.0, 0.0, 0.0), |d| diags.push(d));
        assert_eq!((p_vr.road, p_vr.object), (0, 1)); // skipped obj 0, picked obj 1

        net.edges[0].objects[1].flags |= 0x20;
        let p_vr_all_skipped =
            net.get_position_id_vroom(0, DVec3::new(2.0, 0.0, 0.0), |d| diags.push(d));
        assert_eq!(
            (
                p_vr_all_skipped.road,
                p_vr_all_skipped.object,
                p_vr_all_skipped.segment,
                p_vr_all_skipped.t
            ),
            (0, 0, 0, 0.0)
        );
        assert!(diags.is_empty());

        // get_position_id_rv emits BOTH 14878 and 14790 on OOB room!
        diags.clear();
        let p_oob = net.get_position_id_rv(99, [0.0, 0.0, 0.0], |d| diags.push(d));
        assert_eq!(p_oob, PositionId::nowhere());
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InvalidRoomId {
                    line: 14878,
                    room: 99
                },
                SpatialDiag::InvalidRoomId {
                    line: 14790,
                    room: 99
                },
            ]
        );

        // get_position_id_ex: room == -1 delegates to all; room 0 finds edge 1 via collected edges;
        // OOB room emits ONLY 14744 (no InvalidRoomId, no synthetic 14747).
        diags.clear();
        let p_ex = net.get_position_id_ex(0, DVec3::new(20.0, 15.0, 0.0), |d| diags.push(d));
        assert!(diags.is_empty());
        assert_eq!(p_ex.road, 1);

        let p_ex_oob = net.get_position_id_ex(99, DVec3::new(0.0, 0.0, 0.0), |d| diags.push(d));
        assert_eq!(p_ex_oob, PositionId::nowhere());
        assert_eq!(
            diags,
            vec![SpatialDiag::InternalError {
                code: 100,
                line: 14744,
                message: "Internal error 59812",
            }]
        );

        // Empty network emits 14766 ("No roads defined") then 14780 ("Internal error 59812").
        let empty = RoadNetwork::new();
        diags.clear();
        assert_eq!(
            empty.get_position_id_all(DVec3::ZERO, |d| diags.push(d)),
            PositionId::nowhere()
        );
        assert_eq!(
            diags,
            vec![
                SpatialDiag::InternalError {
                    code: 100,
                    line: 14766,
                    message: "No roads defined"
                },
                SpatialDiag::InternalError {
                    code: 100,
                    line: 14780,
                    message: "Internal error 59812"
                },
            ]
        );
    }
}
