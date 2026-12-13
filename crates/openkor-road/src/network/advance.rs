//! Road-edge and multi-hop position advancement (`Ai_AdvancePositionRoad`,
//! `Ai_FindPositionHops`, `Ai_AdvancePositionHops`, `Ai_AdvancePosition`).

use crate::eq_or_unordered;
use crate::graph::{PositionId, end_of, start_of};
use crate::route::Hop;

use super::{AdvanceLines, RoadNetwork, SpatialDiag};

/// Events fired in retail order when `sendmessage` is enabled in [`RoadNetwork::advance_position_hops`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AdvanceSendEvent {
    /// Fired first: `Ai_OnNodePass(player, node, DVec3::ZERO)` (before `lines.sent` check).
    NodePass(i32),
    /// Fired second: `Player_SetPosition(player, pos)` (after `lines.sent` check).
    SetPosition(PositionId),
}

impl RoadNetwork {
    /// Advances `pos` along its current road edge by `*offset` (`Ai_AdvancePositionRoad`,
    /// , matching `ai_world.cpp` `NaN` bail).
    ///
    /// Fails closed safely without indexing edges, negating `*offset`, or clearing `pos.node`
    /// when `pos.road == -1` or out of bounds.
    pub fn advance_position_road(
        &self,
        mut pos: PositionId,
        offset: &mut f64,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        self.check_position_arg(pos, 14404, &mut on_diag);
        let _ = self.point_of(pos, &mut on_diag);
        let Some(edge) = self.get_edge(pos.road) else {
            self.check_position_arg(pos, 14432, &mut on_diag);
            return pos;
        };
        if (pos.flags & 1) != 0 {
            *offset = -*offset;
        }
        let mut eps = 0.1_f64;
        let obj_count = edge.objects.len();
        if *offset > 0.0 {
            while pos.object >= 0 && (pos.object as usize) < obj_count {
                if !edge.objects[pos.object as usize].shape.advance(
                    &mut pos.t,
                    offset,
                    &mut eps,
                    &mut pos.segment,
                ) {
                    break;
                }
                if (pos.object as usize) + 1 >= obj_count {
                    break;
                }
                pos.object += 1;
                pos.segment = 0;
                pos.t = 0.0;
            }
        } else if *offset < 0.0 {
            while pos.object >= 0 && (pos.object as usize) < obj_count {
                if !edge.objects[pos.object as usize].shape.advance(
                    &mut pos.t,
                    offset,
                    &mut eps,
                    &mut pos.segment,
                ) {
                    break;
                }
                if pos.object == 0 {
                    break;
                }
                pos.object -= 1;
                pos.segment = edge.objects[pos.object as usize].shape.segment_count() - 1;
                pos.t = 1.0;
            }
        }
        if !eq_or_unordered(*offset, 0.0) {
            pos.node = if *offset > 0.0 {
                edge.to_node
            } else {
                edge.from_node
            };
            if (pos.flags & 1) != 0 {
                *offset = -*offset;
            }
        } else {
            pos.node = -1;
        }
        self.check_position_arg(pos, 14432, &mut on_diag);
        pos
    }

    /// Finds the index of the hop matching `pos.road` (if `!= -1`), else `pos.node` (if `!= -1`),
    /// or `-1` if none (`Ai_FindPositionHops`).
    ///
    /// Scans `0..hops.len()` directly (matching retail on all valid `hint <= hops.len()` while
    /// preventing retail's OOB read past `end` when `hint > hops.len()`).
    #[must_use]
    pub fn find_position_hops(&self, hops: &[Hop], pos: PositionId) -> i32 {
        if pos.road != -1
            && let Some(idx) = hops.iter().position(|h| h.edge == pos.road)
        {
            return idx as i32;
        }
        if pos.node != -1
            && let Some(idx) = hops.iter().position(|h| h.node == pos.node)
        {
            return idx as i32;
        }
        -1
    }

    /// Advances `pos` by `*offset` along `hops`, transitioning across junction nodes
    /// (`Adv_Run` / `Ai_AdvancePositionHops` / `Ai_AdvancePosition`,
    /// ).
    pub fn advance_position_hops(
        &self,
        hops: &[Hop],
        mut pos: PositionId,
        offset: &mut f64,
        lines: AdvanceLines,
        mut on_send: Option<&mut dyn FnMut(AdvanceSendEvent)>,
        mut on_diag: impl FnMut(SpatialDiag),
    ) -> PositionId {
        if !self.position_valid(pos) {
            on_diag(SpatialDiag::InvalidPositionId {
                line: lines.entry,
                pos,
            });
        }
        if eq_or_unordered(*offset, 0.0) {
            return pos;
        }
        if hops.len() == 1 {
            return PositionId::at_node(hops[0].node);
        }
        let _ = self.point_of(pos, &mut on_diag);
        let dir = *offset;
        pos = self.advance_position_road(pos, offset, &mut on_diag);
        let mut node = pos.node;

        let max_iters = hops.len().saturating_mul(2).saturating_add(4);
        let mut iters = 0_usize;

        while node != -1 && iters < max_iters {
            iters += 1;
            let Some(mut idx) = hops.iter().position(|h| h.node == node) else {
                pos.m_28 = hops.len() as i32;
                break;
            };
            if idx == 0
                && let Some(second) = hops[1..].iter().position(|h| h.node == node)
            {
                idx = second + 1;
            }
            pos.m_28 = idx as i32;

            if dir > 0.0 {
                let edge_id = hops[idx].edge;
                if edge_id < 0 {
                    break;
                }
                if pos.road >= 0 && edge_id == pos.road {
                    on_diag(SpatialDiag::DumpHopsRequested);
                    *offset = 0.0;
                    return pos;
                }
                let Some(edge) = self.get_edge(edge_id) else {
                    break;
                };
                if node == edge.from_node {
                    pos = start_of(
                        edge_id,
                        self.node_count(),
                        self.edge_count(),
                        |_| edge.from_node,
                        |d| on_diag(SpatialDiag::Graph(d)),
                    );
                } else if node == edge.to_node {
                    let obj_count = i32::try_from(edge.objects.len()).unwrap_or(i32::MAX);
                    let last_segs = edge.objects.last().map_or(0, |o| o.shape.segment_count());
                    pos = end_of(
                        edge_id,
                        self.node_count(),
                        self.edge_count(),
                        |_| (edge.to_node, obj_count, last_segs),
                        |d| on_diag(SpatialDiag::Graph(d)),
                    );
                    pos.flags |= 1;
                } else {
                    on_diag(SpatialDiag::DumpHopsRequested);
                    on_diag(SpatialDiag::InternalError {
                        code: 100,
                        line: lines.bad_fwd,
                        message: "Incorrect hops sequence 1",
                    });
                    break;
                }
            } else {
                if idx == 0 {
                    break;
                }
                idx -= 1;
                pos.m_28 = idx as i32;
                let edge_id = hops[idx].edge;
                if edge_id < 0 {
                    break;
                }
                if pos.road >= 0 && edge_id == pos.road {
                    on_diag(SpatialDiag::DumpHopsRequested);
                    *offset = 0.0;
                    return pos;
                }
                let Some(edge) = self.get_edge(edge_id) else {
                    break;
                };
                if node == edge.from_node {
                    pos = start_of(
                        edge_id,
                        self.node_count(),
                        self.edge_count(),
                        |_| edge.from_node,
                        |d| on_diag(SpatialDiag::Graph(d)),
                    );
                    pos.flags |= 1;
                } else if node == edge.to_node {
                    let obj_count = i32::try_from(edge.objects.len()).unwrap_or(i32::MAX);
                    let last_segs = edge.objects.last().map_or(0, |o| o.shape.segment_count());
                    pos = end_of(
                        edge_id,
                        self.node_count(),
                        self.edge_count(),
                        |_| (edge.to_node, obj_count, last_segs),
                        |d| on_diag(SpatialDiag::Graph(d)),
                    );
                } else {
                    on_diag(SpatialDiag::DumpHopsRequested);
                    on_diag(SpatialDiag::InternalError {
                        code: 100,
                        line: lines.bad_bwd,
                        message: "Incorrect hops sequence 4",
                    });
                    break;
                }
            }

            if let Some(cb) = on_send.as_deref_mut() {
                cb(AdvanceSendEvent::NodePass(pos.node));
                self.check_position_arg(pos, lines.sent, &mut on_diag);
                cb(AdvanceSendEvent::SetPosition(pos));
            }
            pos = self.advance_position_road(pos, offset, &mut on_diag);
            node = pos.node;
        }

        self.check_position_arg(pos, lines.exit, &mut on_diag);
        if pos.m_28 == -1 {
            pos.m_28 = self.find_position_hops(hops, pos);
        }
        pos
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
    fn advance_position_road_forward_backward_reversed_node_only_and_nan() {
        let net = build_sample_network();
        let mut diags = Vec::new();

        // Advance across object 0 -> object 1 on edge 0 (total len 20).
        let start = PositionId::init(0, 0, 0.0);
        let mut off = 15.0;
        let p = net.advance_position_road(start, &mut off, |d| diags.push(d));
        assert!(diags.is_empty());
        assert_eq!((p.road, p.node, p.object, p.segment), (0, -1, 1, 0));
        assert!(approx(p.t, 0.5, 1e-12));
        assert_eq!(off, 0.0);

        // Overshoot forward hits to_node = 1 with remaining offset 5.0.
        let mut over = 10.0;
        let p_end = net.advance_position_road(p, &mut over, |d| diags.push(d));
        assert_eq!(
            (p_end.road, p_end.node, p_end.object, p_end.segment),
            (0, 1, 1, 0)
        );
        assert_eq!(p_end.t, 1.0);
        assert!(approx(over, 5.0, 1e-12));

        // Reversed position (`flags & 1`): positive offset moves backward toward node 0,
        // remaining offset is unflipped back to positive on end snap.
        let mut rev = p;
        rev.flags = 1;
        let mut rev_off = 20.0;
        let p_rev = net.advance_position_road(rev, &mut rev_off, |d| diags.push(d));
        assert_eq!(
            (p_rev.road, p_rev.node, p_rev.object, p_rev.segment),
            (0, 0, 0, 0)
        );
        assert_eq!(p_rev.t, 0.0);
        assert!(approx(rev_off, 5.0, 1e-12));

        // Node-only position (road == -1) passes through safely without clearing node or negating offset.
        let node_only = PositionId::at_node(1);
        let mut keep = 7.5;
        let p_node = net.advance_position_road(node_only, &mut keep, |d| diags.push(d));
        assert_eq!(p_node, node_only);
        assert_eq!(keep, 7.5);
        assert!(diags.is_empty());

        // NaN offset skips loops and clears pos.node = -1 (matching ai_world.cpp).
        let mut nan_off = f64::NAN;
        let p_nan = net.advance_position_road(start, &mut nan_off, |d| diags.push(d));
        assert_eq!(p_nan.node, -1);
    }

    #[test]
    fn advance_position_hops_multi_hop_reversed_send_events_singleton_and_bad_hops() {
        let net = build_sample_network();
        let hops = [Hop::new(0, 0, 0, 0), Hop::new(1, 1, 0, 0), Hop::terminal(2)];
        let mut diags = Vec::new();
        let mut events = Vec::new();

        // Advance from node 0 by 25.0 across edge 0 (len 20) into edge 1 (curve, len 20 -> y=5).
        let start = PositionId::at_node(0);
        let mut off = 25.0;
        let mut cb = |ev: AdvanceSendEvent| events.push(ev);
        let res = net.advance_position_hops(
            &hops,
            start,
            &mut off,
            AdvanceLines::PLAYER,
            Some(&mut cb),
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!(
            (res.road, res.node, res.object, res.segment, res.m_28),
            (1, -1, 0, 0, 1)
        );
        assert!(approx(res.t, 0.5, 1e-9));
        assert_eq!(off, 0.0);
        // Passed node 0 (entering edge 0) and node 1 (entering edge 1), each NodePass then SetPosition.
        assert_eq!(events.len(), 4);
        assert_eq!(events[0], AdvanceSendEvent::NodePass(0));
        assert!(
            matches!(events[1], AdvanceSendEvent::SetPosition(p) if p.road == 0 && p.node == 0)
        );
        assert_eq!(events[2], AdvanceSendEvent::NodePass(1));
        assert!(
            matches!(events[3], AdvanceSendEvent::SetPosition(p) if p.road == 1 && p.node == 1)
        );

        // Backward across junction from edge 1 back onto edge 0.
        let mut back = -10.0;
        let res_back =
            net.advance_position_hops(&hops, res, &mut back, AdvanceLines::HOPS, None, |d| {
                diags.push(d)
            });
        assert!(diags.is_empty());
        assert_eq!((res_back.road, res_back.object, res_back.m_28), (0, 1, 0));
        assert!(approx(res_back.t, 0.5, 1e-9));
        assert_eq!(back, 0.0);

        // Reversed hop sequence: node 2 -> edge 1 (reversed, flags |= 1) -> node 1 -> edge 0 (reversed).
        let rev_hops = [Hop::new(2, 1, 1, 0), Hop::new(1, 0, 1, 0), Hop::terminal(0)];
        let mut rev_off = 25.0;
        let res_rev = net.advance_position_hops(
            &rev_hops,
            PositionId::at_node(2),
            &mut rev_off,
            AdvanceLines::HOPS,
            None,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!((res_rev.road, res_rev.flags & 1, res_rev.m_28), (0, 1, 1));
        assert!(approx(res_rev.t, 0.5, 1e-9));

        // Singleton hops returns at_node(hops[0].node) preserving *offset without exit check.
        let single = [Hop::terminal(2)];
        let mut keep = 42.0;
        let p_single = net.advance_position_hops(
            &single,
            PositionId::at_node(0),
            &mut keep,
            AdvanceLines::HOPS,
            None,
            |d| diags.push(d),
        );
        assert_eq!(p_single, PositionId::at_node(2));
        assert_eq!(keep, 42.0);
        assert!(diags.is_empty());

        // Zero and NaN offset return immediately without moving.
        let mut zero = 0.0;
        assert_eq!(
            net.advance_position_hops(&hops, res, &mut zero, AdvanceLines::HOPS, None, |_| {}),
            res
        );
        let mut nan = f64::NAN;
        assert_eq!(
            net.advance_position_hops(&hops, res, &mut nan, AdvanceLines::HOPS, None, |_| {}),
            res
        );

        // Same-edge hop emits DumpHopsRequested and zeroes *offset.
        let same_edge_hops = [Hop::new(1, 0, 0, 0), Hop::terminal(0)];
        let mut off_same = 5.0;
        diags.clear();
        let at_edge0_end = PositionId {
            road: 0,
            node: 1,
            t: 1.0,
            segment: 0,
            object: 1,
            flags: 0,
            m_28: -1,
        };
        let _ = net.advance_position_hops(
            &same_edge_hops,
            at_edge0_end,
            &mut off_same,
            AdvanceLines::HOPS,
            None,
            |d| diags.push(d),
        );
        assert_eq!(off_same, 0.0);
        assert_eq!(diags, vec![SpatialDiag::DumpHopsRequested]);

        // Disconnected hop emits DumpHopsRequested + 15658 and terminates safely (no infinite loop!).
        let bad_hops = [Hop::new(0, 1, 0, 0), Hop::terminal(2)];
        let mut off_bad = 5.0;
        diags.clear();
        let _ = net.advance_position_hops(
            &bad_hops,
            PositionId::at_node(0),
            &mut off_bad,
            AdvanceLines::HOPS,
            None,
            |d| diags.push(d),
        );
        assert_eq!(
            diags,
            vec![
                SpatialDiag::DumpHopsRequested,
                SpatialDiag::InternalError {
                    code: 100,
                    line: 15658,
                    message: "Incorrect hops sequence 1",
                },
            ]
        );

        // Repeated start node (`r == 0` looks for second occurrence in hops).
        let loop_hops = [Hop::new(0, 0, 0, 0), Hop::new(1, 1, 0, 0), Hop::terminal(0)];
        let mut off_loop = 25.0;
        diags.clear();
        let p_loop = net.advance_position_hops(
            &loop_hops,
            PositionId::at_node(0),
            &mut off_loop,
            AdvanceLines::HOPS,
            None,
            |d| diags.push(d),
        );
        // idx 0 finds second occurrence at idx 2 (terminal edge -1), so breaks at node 0 with m_28 = 2.
        assert_eq!(p_loop.m_28, 2);

        // find_position_hops handles OOB m_28 hint safely without OOB panic.
        let mut hint_oob = res;
        hint_oob.m_28 = 999;
        assert_eq!(net.find_position_hops(&hops, hint_oob), 1);

        // Regression (Finding #5d): backward advance onto `node == edge.from_node` sets `flags |= 1`
        // and moves along edge 0 in the reversed route direction.
        let rev_hops = [Hop::new(1, 0, 1, 0), Hop::terminal(0)];
        let mut off_bwd_rev = -5.0;
        diags.clear();
        let p_bwd_rev = net.advance_position_hops(
            &rev_hops,
            PositionId::at_node(0),
            &mut off_bwd_rev,
            AdvanceLines::HOPS,
            None,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!(
            (p_bwd_rev.road, p_bwd_rev.flags & 1, p_bwd_rev.m_28),
            (0, 1, 0)
        );
        assert!(approx(off_bwd_rev, 0.0, 1e-12));
        assert!(approx(net.point_of(p_bwd_rev, |_| {}).x, 5.0, 1e-12));

        // Disconnected backward hop emits DumpHopsRequested + 15701 ("Incorrect hops sequence 4") and terminates.
        let bad_bwd_hops = [Hop::new(2, 1, 0, 0), Hop::terminal(0)];
        let mut off_bad_bwd = -5.0;
        diags.clear();
        let _ = net.advance_position_hops(
            &bad_bwd_hops,
            PositionId::at_node(0),
            &mut off_bad_bwd,
            AdvanceLines::HOPS,
            None,
            |d| diags.push(d),
        );
        assert_eq!(
            diags,
            vec![
                SpatialDiag::DumpHopsRequested,
                SpatialDiag::InternalError {
                    code: 100,
                    line: 15701,
                    message: "Incorrect hops sequence 4",
                },
            ]
        );
    }
}
