//! Typed player-level spatial helpers integrating [`openkor_road::RoadNetwork`] with
//! [`RoomId`] and 3-state player lookup (`Sentinel` / `Invalid` / `Valid`).

use openkor_math::DVec3;
use openkor_road::{
    AdvanceLines, AdvanceSendEvent, DMatrix, Hop, PositionId, RoadNetwork, SpatialDiag,
    orientation_to_f32,
};

use crate::ids::RoomId;

/// Diagnostics emitted by player-level spatial queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlayerSpatialDiag {
    /// Retail `AiError(33, 100, ..., line, "Invalid id", "PlayerId", "()")`.
    InvalidPlayerId { line: i32 },
    /// Underlying road-network diagnostic.
    Road(SpatialDiag),
}

/// Borrowed spatial route snapshot for a valid AI or human player.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerRouteRef<'a> {
    pub hops: &'a [Hop],
    pub current_pos: PositionId,
    /// Mirrors `Player_AtTargetOf(player) != 0` (`Ai_GetOrientationSmoothed` fallback).
    pub at_target: bool,
    /// Mirrors `Player_FirstGoods(player) != nullptr` (`Ai_GetRightDirection` fallback).
    pub has_goods: bool,
}

/// Retail 3-state player handle resolution distinguishing the `g_players` list-head
/// sentinel (silent fallback in `getOrientationSmoothed` / `getRightDirection`) from an
/// invalid handle (emits `InvalidPlayerId`) and a valid player record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlayerSpatialTarget<'a> {
    /// Retail `player == g_players` list-head sentinel.
    Sentinel,
    /// Retail `Player_NotValid(player) != 0`.
    Invalid,
    /// Valid player with route snapshot.
    Valid(PlayerRouteRef<'a>),
}

/// Room lookup mode for [`room_position_id`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomPositionMode {
    /// All road objects owned directly by the room (`Ai_GetPositionIdRoom`).
    AllObjects,
    /// Room road objects without hidden flag `0x20` (`Ai_GetPositionIdVRoom`).
    SkipHidden0x20,
    /// Collected room edges, or world-wide when `room` is `None` (`Ai_GetPositionIdEx`).
    ExtendedEdges,
}

/// Advances a player's position along its hops (`Ai_AdvancePlayerPosition_Impl`,
/// `src/ai/ai_world.cpp:17357`), preserving exact `15894` -> `15895` -> `14389` ->
/// `PLAYER_LINES` -> `15899` diagnostic order.
pub fn advance_player_position(
    net: &RoadNetwork,
    target: PlayerSpatialTarget<'_>,
    pos: PositionId,
    offset: &mut f64,
    on_send: Option<&mut dyn FnMut(AdvanceSendEvent)>,
    mut on_diag: impl FnMut(PlayerSpatialDiag),
) -> PositionId {
    if !matches!(target, PlayerSpatialTarget::Valid(_)) {
        on_diag(PlayerSpatialDiag::InvalidPlayerId { line: 15894 });
    }
    net.check_position_arg(pos, 15895, |d| on_diag(PlayerSpatialDiag::Road(d)));
    let _ = net.point_of(pos, |d| on_diag(PlayerSpatialDiag::Road(d)));
    let next = match target {
        PlayerSpatialTarget::Valid(pr) => {
            net.advance_position_hops(pr.hops, pos, offset, AdvanceLines::PLAYER, on_send, |d| {
                on_diag(PlayerSpatialDiag::Road(d))
            })
        }
        PlayerSpatialTarget::Sentinel | PlayerSpatialTarget::Invalid => pos,
    };
    net.check_position_arg(next, 15899, |d| on_diag(PlayerSpatialDiag::Road(d)));
    next
}

/// Projects `v` (`[f32; 3]`) onto a player's hop trajectory (`Ai_FindPositionOnTrajectory`,
/// ).
pub fn find_player_position_on_trajectory(
    net: &RoadNetwork,
    player: PlayerRouteRef<'_>,
    v: [f32; 3],
    on_diag: impl FnMut(SpatialDiag),
) -> PositionId {
    net.find_player_position(
        player.hops,
        player.current_pos,
        DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])),
        None,
        16145,
        on_diag,
    )
}

/// Projects `v` (`[f32; 3]`) onto a player's hops bounded between `from` and `to`
/// (`Ai_FindPositionOnATrajectory2`).
pub fn find_player_position_on_trajectory2(
    net: &RoadNetwork,
    player: PlayerRouteRef<'_>,
    v: [f32; 3],
    from: PositionId,
    to: PositionId,
    on_diag: impl FnMut(SpatialDiag),
) -> PositionId {
    net.find_position_on_trajectory2(player.hops, player.current_pos, v, from, to, on_diag)
}

/// Evaluates smoothed orientation for `target` (`Ai_GetOrientationSmoothed`,
/// ), preserving `15422` -> `15425` check order and stepping
/// through [`advance_player_position`] (`sendmessage = false`).
pub fn orientation_smoothed_for_player(
    net: &RoadNetwork,
    target: PlayerSpatialTarget<'_>,
    pos: PositionId,
    mut on_diag: impl FnMut(PlayerSpatialDiag),
) -> DMatrix {
    net.check_position_arg(pos, 15422, |d| on_diag(PlayerSpatialDiag::Road(d)));
    let fallback = match target {
        PlayerSpatialTarget::Sentinel => true,
        PlayerSpatialTarget::Invalid => {
            on_diag(PlayerSpatialDiag::InvalidPlayerId { line: 15425 });
            true
        }
        PlayerSpatialTarget::Valid(pr) => pr.at_target,
    };
    net.orientation_smoothed_with_stepper(
        pos,
        fallback,
        &mut on_diag,
        |n, sink, cur, step| advance_player_position(n, target, cur, step, None, &mut *sink),
        |sink, d| sink(PlayerSpatialDiag::Road(d)),
    )
}

/// Float-matrix wrapper for [`orientation_smoothed_for_player`] (`Ai_GetOrientationSmoothedF`,
/// ). Emits no extra pre-check before `15422`.
pub fn orientation_smoothed_for_player_f32(
    net: &RoadNetwork,
    target: PlayerSpatialTarget<'_>,
    pos: PositionId,
    on_diag: impl FnMut(PlayerSpatialDiag),
) -> [f32; 12] {
    let m = orientation_smoothed_for_player(net, target, pos, on_diag);
    orientation_to_f32(&m)
}

/// Room-scoped 3D position lookup with overflow-safe [`RoomId`] conversion.
///
/// A `Some(room)` whose raw value exceeds `i32::MAX as u32` maps to `i32::MIN` (never
/// wrapping to `-1`), so [`RoomPositionMode::ExtendedEdges`] fails closed instead of
/// silently widening into a world-wide scan.
pub fn room_position_id(
    net: &RoadNetwork,
    room: Option<RoomId>,
    v: DVec3,
    mode: RoomPositionMode,
    on_diag: impl FnMut(SpatialDiag),
) -> PositionId {
    let raw_room = RoomId::try_to_raw(room).unwrap_or(i32::MIN);
    match mode {
        RoomPositionMode::AllObjects => net.get_position_id_room(raw_room, v, on_diag),
        RoomPositionMode::SkipHidden0x20 => net.get_position_id_vroom(raw_room, v, on_diag),
        RoomPositionMode::ExtendedEdges => net.get_position_id_ex(raw_room, v, on_diag),
    }
}

/// Computes `pos` with its direction bit set for `target`'s route to its goods' destination
/// (`Ai_GetRightDirection`).
///
/// `compute_first_hop_dir` receives `pos` after room-flag normalization (`8`/`4`) and
/// returns `Some(first_hop.dir)` when a route exists or `None` when empty (triggering
/// retail's fallback to [`RoadNetwork::right_direction_of`]).
pub fn right_direction_for_player(
    net: &RoadNetwork,
    target: PlayerSpatialTarget<'_>,
    pos: PositionId,
    mut compute_first_hop_dir: impl FnMut(PositionId) -> Option<i16>,
    mut on_diag: impl FnMut(PlayerSpatialDiag),
) -> PositionId {
    net.check_position_arg(pos, 18163, |d| on_diag(PlayerSpatialDiag::Road(d)));
    match target {
        PlayerSpatialTarget::Sentinel => {
            return net.right_direction_of(pos, |d| on_diag(PlayerSpatialDiag::Road(d)));
        }
        PlayerSpatialTarget::Invalid => {
            on_diag(PlayerSpatialDiag::InvalidPlayerId { line: 18168 });
            return net.right_direction_of(pos, |d| on_diag(PlayerSpatialDiag::Road(d)));
        }
        PlayerSpatialTarget::Valid(pr) if !pr.has_goods => {
            return net.right_direction_of(pos, |d| on_diag(PlayerSpatialDiag::Road(d)));
        }
        PlayerSpatialTarget::Valid(_) => {}
    }

    let info = net.road_parameters(pos, |d| on_diag(PlayerSpatialDiag::Road(d)));
    let mut adjusted = pos;
    if (info.flags & 8) != 0 {
        adjusted.flags |= 1;
    } else if (info.flags & 4) != 0 {
        adjusted.flags &= !1;
    }

    match compute_first_hop_dir(adjusted) {
        None => net.right_direction_of(adjusted, |d| on_diag(PlayerSpatialDiag::Road(d))),
        Some(dir) => {
            if (dir & 1) != 0 {
                adjusted.flags |= 1;
            } else {
                adjusted.flags &= !1;
            }
            adjusted
        }
    }
}

#[cfg(test)]
mod tests {
    use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom};

    use super::*;

    fn sample_net() -> RoadNetwork {
        let mut net = RoadNetwork::new();
        net.rooms = vec![
            RoomGeom {
                name: Some("r0".into()),
                module_name: Some("m0".into()),
                ..Default::default()
            },
            RoomGeom {
                name: Some("r1".into()),
                module_name: Some("m1".into()),
                ..Default::default()
            },
        ];
        net.nodes = vec![
            RoadNodeGeom {
                pos: DVec3::new(0.0, 0.0, 0.0),
                room_id: 0,
                module_id: 0,
                edges_out: vec![0],
                ..Default::default()
            },
            RoadNodeGeom {
                pos: DVec3::new(20.0, 0.0, 0.0),
                room_id: 0,
                module_id: 0,
                edges_in: vec![0],
                edges_out: vec![1],
                ..Default::default()
            },
            RoadNodeGeom {
                pos: DVec3::new(20.0, 20.0, 0.0),
                room_id: 1,
                module_id: 1,
                edges_in: vec![1],
                ..Default::default()
            },
        ];
        let mut obj0 = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(20.0, 0.0, 0.0),
            ]),
        );
        obj0.flags = 8; // one-way reverse
        obj0.width_range = [10.0, 10.0];
        let mut obj1 = RoadObjectGeom::new(
            1,
            1,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(20.0, 0.0, 0.0),
                DVec3::new(20.0, 20.0, 0.0),
            ]),
        );
        obj1.flags = 4; // one-way forward
        obj1.width_range = [10.0, 10.0];
        net.edges = vec![
            RoadEdgeGeom {
                id: 0,
                from_node: 0,
                to_node: 1,
                objects: vec![obj0],
                ..Default::default()
            },
            RoadEdgeGeom {
                id: 1,
                from_node: 1,
                to_node: 2,
                objects: vec![obj1],
                ..Default::default()
            },
        ];
        net.finish_network();
        net.collect_room_edges();
        net
    }

    #[test]
    fn advance_player_position_and_orientation_smoothed_preserve_3_state_and_diag_order() {
        let net = sample_net();
        let hops = [Hop::new(0, 0, 0, 0), Hop::new(1, 1, 0, 0), Hop::terminal(2)];
        let start = PositionId::at_node(0);
        let pr = PlayerRouteRef {
            hops: &hops,
            current_pos: start,
            at_target: false,
            has_goods: true,
        };

        // Invalid player + invalid position emits 15894 -> 15895 -> 14389 -> 15899.
        let mut diags = Vec::new();
        let mut off = 5.0;
        let bad = PositionId::nowhere();
        let _ = advance_player_position(
            &net,
            PlayerSpatialTarget::Invalid,
            bad,
            &mut off,
            None,
            |d| diags.push(d),
        );
        assert_eq!(
            diags,
            vec![
                PlayerSpatialDiag::InvalidPlayerId { line: 15894 },
                PlayerSpatialDiag::Road(SpatialDiag::InvalidPositionId {
                    line: 15895,
                    pos: bad
                }),
                PlayerSpatialDiag::Road(SpatialDiag::InvalidPositionId {
                    line: 14389,
                    pos: bad
                }),
                PlayerSpatialDiag::Road(SpatialDiag::InvalidPositionId {
                    line: 15899,
                    pos: bad
                }),
            ]
        );

        // Valid player advances smoothly across edge 0 -> edge 1.
        diags.clear();
        let mut off2 = 25.0;
        let p = advance_player_position(
            &net,
            PlayerSpatialTarget::Valid(pr),
            start,
            &mut off2,
            None,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!((p.road, p.m_28), (1, 1));
        assert_eq!(off2, 0.0);

        // Smoothed orientation 3-state handling:
        // Sentinel -> no InvalidPlayerId, falls back to unsmoothed.
        let corner = PositionId {
            road: 0,
            node: -1,
            t: 0.9,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: 0,
        };
        diags.clear();
        let m_sent =
            orientation_smoothed_for_player(&net, PlayerSpatialTarget::Sentinel, corner, |d| {
                diags.push(d)
            });
        assert!(diags.is_empty());
        assert_eq!(m_sent, net.orientation(corner, |_| {}));

        // Invalid -> emits 15425 and falls back cleanly.
        diags.clear();
        let _ = orientation_smoothed_for_player(&net, PlayerSpatialTarget::Invalid, corner, |d| {
            diags.push(d)
        });
        assert_eq!(
            diags,
            vec![PlayerSpatialDiag::InvalidPlayerId { line: 15425 }]
        );

        // Valid (not at target) -> averages around the 90-deg bend via advance_player_position.
        diags.clear();
        let mf = orientation_smoothed_for_player_f32(
            &net,
            PlayerSpatialTarget::Valid(pr),
            corner,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert!(mf[3] > 0.5 && mf[4] > 0.5);

        // Regression (Finding #5f): Sentinel in advance_player_position emits 15894 and returns pos;
        // Valid with at_target == true falls back to unsmoothed orientation without diagnostics.
        diags.clear();
        let mut off_s = 5.0;
        let p_sent = advance_player_position(
            &net,
            PlayerSpatialTarget::Sentinel,
            start,
            &mut off_s,
            None,
            |d| diags.push(d),
        );
        assert_eq!(p_sent, start);
        assert_eq!(
            diags,
            vec![PlayerSpatialDiag::InvalidPlayerId { line: 15894 }]
        );

        diags.clear();
        let pr_at_target = PlayerRouteRef {
            at_target: true,
            ..pr
        };
        let m_at_target = orientation_smoothed_for_player(
            &net,
            PlayerSpatialTarget::Valid(pr_at_target),
            corner,
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!(m_at_target, net.orientation(corner, |_| {}));
    }

    #[test]
    fn right_direction_trajectory_and_room_id_overflow_safety() {
        let net = sample_net();
        let hops = [Hop::new(0, 0, 0, 0), Hop::new(1, 1, 0, 0), Hop::terminal(2)];
        let pos0 = PositionId {
            road: 0,
            node: -1,
            t: 0.5,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: 0,
        };
        let pr = PlayerRouteRef {
            hops: &hops,
            current_pos: pos0,
            at_target: false,
            has_goods: true,
        };

        // Sentinel -> falls back to right_direction_of without InvalidPlayerId (edge 0 flag 8 => bit 0 = 1).
        let mut diags = Vec::new();
        let r_sent = right_direction_for_player(
            &net,
            PlayerSpatialTarget::Sentinel,
            pos0,
            |_| panic!("must not compute route for sentinel"),
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!(r_sent.flags & 1, 1);

        // Invalid -> emits 18168 and falls back.
        let _ = right_direction_for_player(
            &net,
            PlayerSpatialTarget::Invalid,
            pos0,
            |_| panic!("must not compute route for invalid player"),
            |d| diags.push(d),
        );
        assert_eq!(
            diags,
            vec![PlayerSpatialDiag::InvalidPlayerId { line: 18168 }]
        );

        // Valid with goods: room flag 8 sets bit 0 = 1 before route query, then first_hop.dir = 0 clears bit 0.
        diags.clear();
        let mut seen_adjusted_flag = None;
        let r_route = right_direction_for_player(
            &net,
            PlayerSpatialTarget::Valid(pr),
            pos0,
            |adj| {
                seen_adjusted_flag = Some(adj.flags & 1);
                Some(0)
            },
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!(seen_adjusted_flag, Some(1));
        assert_eq!(r_route.flags & 1, 0);

        // Empty route (None) falls back to right_direction_of (edge 0 flag 8 => bit 0 = 1).
        let r_empty = right_direction_for_player(
            &net,
            PlayerSpatialTarget::Valid(pr),
            pos0,
            |_| None,
            |d| diags.push(d),
        );
        assert_eq!(r_empty.flags & 1, 1);

        // Regression (Finding #5f): Valid with has_goods == false falls back to right_direction_of
        // without calling compute_first_hop_dir.
        diags.clear();
        let pr_no_goods = PlayerRouteRef {
            has_goods: false,
            ..pr
        };
        let r_no_goods = right_direction_for_player(
            &net,
            PlayerSpatialTarget::Valid(pr_no_goods),
            pos0,
            |_| panic!("must not compute route when has_goods is false"),
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        assert_eq!(r_no_goods.flags & 1, 1);

        // Trajectory helpers delegate cleanly.
        let mut rdiags = Vec::new();
        let pt1 =
            find_player_position_on_trajectory(&net, pr, [10.0, 1.0, 0.0], |d| rdiags.push(d));
        assert_eq!(pt1.road, 0);
        let pt2 = find_player_position_on_trajectory2(
            &net,
            pr,
            [20.0, 10.0, 0.0],
            PositionId::at_node(0),
            PositionId::at_node(2),
            |d| rdiags.push(d),
        );
        assert_eq!(pt2.road, 1);
        assert!(rdiags.is_empty());

        // Oversized RoomId (> i32::MAX) MUST NOT wrap to -1 (which would widen ExtendedEdges to world scan!).
        let over = RoomId::new(u32::MAX);
        rdiags.clear();
        let p_over = room_position_id(
            &net,
            Some(over),
            DVec3::new(10.0, 0.0, 0.0),
            RoomPositionMode::ExtendedEdges,
            |d| rdiags.push(d),
        );
        assert_eq!(p_over, PositionId::nowhere());
        assert_eq!(
            rdiags,
            vec![SpatialDiag::InternalError {
                code: 100,
                line: 14744,
                message: "Internal error 59812",
            }]
        );
        // None room in ExtendedEdges legitimately triggers world scan (`room == -1`).
        rdiags.clear();
        let p_world = room_position_id(
            &net,
            None,
            DVec3::new(10.0, 0.0, 0.0),
            RoomPositionMode::ExtendedEdges,
            |d| rdiags.push(d),
        );
        assert_eq!(p_world.road, 0);
        assert!(rdiags.is_empty());
    }
}
