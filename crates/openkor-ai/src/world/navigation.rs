//! Pure-Rust player positioning, matrix/room updates, junction navigation,
//! road discovery (`0x200` bounding boxes), `Filter2` speeds/fares, and `world_rng`
//! anti-overlap position relaxation on [`AiWorld`].
//!
//! Mirrors `src/ai/ai_world.cpp` and `src/ai/road_graph.cpp` strictly
//! without `unsafe`, `std::fs`, or C++ memory layouts.

use openkor_math::{DVec3, Mat3x4, Vec3, safe_acos, safe_sqrt};
use openkor_road::{
    AdvanceLines, AdvanceSendEvent, DBox, EdgeLengthEntry, Hop, PositionId, SpatialDiag,
    common_node, edge_start, end_of, min_turn_cos, pick_random_edge, start_of,
};

use crate::host::{AiDiagnostic, AiHost};
use crate::ids::PlayerId;
use crate::spatial::{
    PlayerRouteRef, PlayerSpatialDiag, PlayerSpatialTarget, advance_player_position,
};
use crate::world::AiWorld;
use crate::world::economy::{
    SYNTHETIC_GRAPH_MAX_RETRIES, format_position_id, rng_next_raw, vec3_dist,
};
use crate::world::loaders::emit_spatial_diag;
use crate::world::types::DriverRole;
use crate::{eq_or_unordered, ge_or_unordered, le_or_unordered, lt_or_unordered};

/// Retail `Ai_UpdateNavigator` hysteresis band (`g_navigatorBand66c750`).
const NAVIGATOR_HYSTERESIS_BAND: f64 = 0.024_543_692_606_170_26;

/// Retail `Ai_UpdatePlayerBoxes` discovery span ratio (`g_64b7b8`).
const ROAD_DISCOVERY_RATIO: f64 = 1.2;

/// Retail `Ai_NavigatorTurn` lookahead distance (`g_64b728`).
const NAVIGATOR_JUNCTION_RANGE: f64 = 150.0;

/// Retail `Ai_ProvideNoncontradictoryPositions` repulsion range (`g_pushRange66c760`).
/// Deviation DEV-026: 1 mm buffer above `PUSH_RELAX_RANGE` so floating-point rounding or curve
/// secant error cannot nudge a queued rail follower below 20.0 m into `-1 m` push-apart oscillation.
const LEADER_STOP_MARGIN: f64 = 1e-3;
const PUSH_RELAX_RANGE: f64 = 20.0;

/// Retail `Ai_SeeIfMustBeRetraced` thresholds (`g_64b788`/`g_64b7c0`/`g_64b938`).
const RETRACE_NEAR_DIST: f64 = 3.0;
const RETRACE_VERTICAL_MARGIN: f64 = 4.0;
const RETRACE_FAR_DIST: f64 = 50.0;

/// Retail `Ai_GoToTownSmooth` minimum turn cosine threshold (`g_64b6a8`).
const SMOOTH_TURN_MIN_COS: f64 = -0.8;

fn emit_player_spatial_diag(host: &mut dyn AiHost, diag: PlayerSpatialDiag) {
    match diag {
        PlayerSpatialDiag::InvalidPlayerId { line } => {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid id",
                "PlayerId",
                "()",
            ));
        }
        PlayerSpatialDiag::Road(d) => emit_spatial_diag(host, d),
    }
}

#[inline]
fn dvec3_cross(a: DVec3, b: DVec3) -> DVec3 {
    DVec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

#[inline]
pub(crate) fn position_is_nowhere(pos: PositionId) -> bool {
    pos.road == -1
        && pos.node == -1
        && eq_or_unordered(pos.t, 0.0)
        && pos.segment == 0
        && pos.object == 0
        && pos.flags == 0
}

/// Upper bound on filter substeps inside [`AiWorld::calculate_player_speeds_and_fares`].
// shortcut: cap filter substeps at 100_000 (~1000s dt) to bound loop cost on bogus timestamps; upgrade if game ever ticks >1000s in one step
const MAX_FILTER_SUBSTEPS: i32 = 100_000;

/// Wraps `ang` into `[center - PI, center + PI]` matching retail `while` loops for normal
/// deltas while avoiding unbounded spins on extreme or non-finite values.
#[inline]
fn wrap_angle_near(mut ang: f64, center: f64) -> f64 {
    if !ang.is_finite() || !center.is_finite() {
        return ang;
    }
    let diff = ang - center;
    if diff.abs() > 1e6 {
        let shifted = (diff + core::f64::consts::PI).rem_euclid(core::f64::consts::TAU)
            - core::f64::consts::PI;
        return center + shifted;
    }
    while ang - core::f64::consts::PI > center {
        ang -= core::f64::consts::TAU;
    }
    while ang + core::f64::consts::PI < center {
        ang += core::f64::consts::TAU;
    }
    ang
}

impl AiWorld {
    // -----------------------------------------------------------------------
    // Task 3.1: Player Positioning, Matrix, Image, Dealer Placement & Smooth Routing

    /// Returns a player's target/current road node (`Player_Node` / `Player_NodeOf`).
    pub fn player_node(&self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        let Some(pl) = self.players.get(&player_id) else {
            return -1;
        };
        if let Some(last) = pl.hops.last() {
            return last.node;
        }
        if pl.pos.node != -1 {
            return pl.pos.node;
        }
        let pt = self
            .road_net
            .point_of(pl.pos, |d| emit_spatial_diag(host, d));
        self.road_net.nearest_node(pt)
    }

    /// Projects `v` onto `player_id`'s hops (or global road network if unrouted) and sets position
    /// (`Ai_SetPlayerPosition`, line `16290`).
    pub fn set_player_position_all(
        &mut self,
        player_id: PlayerId,
        v: DVec3,
        host: &mut dyn AiHost,
    ) {
        let Some((hops, approx)) = self
            .players
            .get(&player_id)
            .map(|p| (Self::wire_to_hops(&p.hops), p.pos))
        else {
            return;
        };
        let target_node = if hops.len() > 1 {
            let n = self.player_node(player_id, host);
            (n != -1).then_some(n)
        } else {
            None
        };
        let res = self
            .road_net
            .find_player_position(&hops, approx, v, target_node, 16290, |d| {
                emit_spatial_diag(host, d)
            });
        self.set_player_position(player_id, res, host);
    }

    /// Projects `v` onto `room`'s road objects when `player_id` has no hops and `room` is non-empty,
    /// falling back to [`Self::set_player_position_all`] (`Ai_SetPlayerPositionRoom`, line `16313`).
    pub fn set_player_position_room(
        &mut self,
        room: i32,
        player_id: PlayerId,
        v: DVec3,
        host: &mut dyn AiHost,
    ) {
        let has_hops = self
            .players
            .get(&player_id)
            .is_some_and(|p| !p.hops.is_empty());
        let room_non_empty = room >= 0
            && self
                .road_net
                .rooms
                .get(room as usize)
                .is_some_and(|r| !r.objects.is_empty());
        if !has_hops && room_non_empty {
            let pos = self
                .road_net
                .get_position_id_room(room, v, |d| emit_spatial_diag(host, d));
            if !self.road_net.position_valid(pos) {
                host.on_diagnostic(AiDiagnostic::new(
                    33,
                    100,
                    16313,
                    "Invalid id",
                    "PositionId",
                    format_position_id(pos),
                ));
            }
            self.set_player_position(player_id, pos, host);
        } else {
            self.set_player_position_all(player_id, v, host);
        }
    }

    /// Updates `player_id.last_valid_pos` (`pos808`) from `room`'s road objects when unrouted,
    /// otherwise copies `pos` (`Ai_SetPlayerPositionV`).
    pub fn set_player_position_v(
        &mut self,
        room: i32,
        player_id: PlayerId,
        v: DVec3,
        host: &mut dyn AiHost,
    ) {
        let Some((has_hops, cur_pos)) = self
            .players
            .get(&player_id)
            .map(|p| (!p.hops.is_empty(), p.pos))
        else {
            return;
        };
        let room_non_empty = room >= 0
            && self
                .road_net
                .rooms
                .get(room as usize)
                .is_some_and(|r| !r.objects.is_empty());
        let next = if !has_hops && room_non_empty {
            self.road_net
                .get_position_id_vroom(room, v, |d| emit_spatial_diag(host, d))
        } else {
            cur_pos
        };
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.last_valid_pos = next;
        }
    }

    /// Advances `pos` along `player_id`'s hops by `*offset`, dispatching `AdvanceSendEvent`
    /// notifications (`NodePass` -> `on_node_pass`, `SetPosition` -> `set_player_position`) when
    /// `send_message` is true (`Ai_AdvancePlayerPosition_Impl`).
    pub fn advance_player_position_with(
        &mut self,
        player_id: PlayerId,
        pos: PositionId,
        offset: &mut f64,
        send_message: bool,
        host: &mut dyn AiHost,
        mut on_node_pass: impl FnMut(&mut Self, PlayerId, i32, DVec3, &mut dyn AiHost),
    ) -> PositionId {
        let Some((hops, cur_pos, at_target, has_goods)) = self.players.get(&player_id).map(|p| {
            (
                Self::wire_to_hops(&p.hops),
                p.pos,
                self.player_at_target(player_id),
                self.player_first_goods(player_id).is_some(),
            )
        }) else {
            return advance_player_position(
                &self.road_net,
                PlayerSpatialTarget::Invalid,
                pos,
                offset,
                None,
                |d| emit_player_spatial_diag(host, d),
            );
        };

        let mut events = Vec::new();
        let res = {
            let target = PlayerSpatialTarget::Valid(PlayerRouteRef {
                hops: &hops,
                current_pos: cur_pos,
                at_target,
                has_goods,
            });
            if send_message {
                let mut collector = |ev: AdvanceSendEvent| events.push(ev);
                advance_player_position(
                    &self.road_net,
                    target,
                    pos,
                    offset,
                    Some(&mut collector),
                    |d| emit_player_spatial_diag(host, d),
                )
            } else {
                advance_player_position(&self.road_net, target, pos, offset, None, |d| {
                    emit_player_spatial_diag(host, d)
                })
            }
        };

        for ev in events {
            match ev {
                AdvanceSendEvent::NodePass(node) => {
                    on_node_pass(self, player_id, node, DVec3::ZERO, host);
                }
                AdvanceSendEvent::SetPosition(p) => {
                    self.set_player_position(player_id, p, host);
                }
            }
        }
        res
    }

    /// Advances `player_id` along its hops by `*distance` with `send_message = true` and updates
    /// its road position (`Ai_AdvancePlayer`).
    pub fn advance_player_step_with(
        &mut self,
        player_id: PlayerId,
        distance: &mut f64,
        host: &mut dyn AiHost,
        on_node_pass: impl FnMut(&mut Self, PlayerId, i32, DVec3, &mut dyn AiHost),
    ) {
        let Some(pos) = self.players.get(&player_id).map(|p| p.pos) else {
            return;
        };
        let next =
            self.advance_player_position_with(player_id, pos, distance, true, host, on_node_pass);
        self.set_player_position(player_id, next, host);
    }

    /// Projects `v` within `[-10m, +10m]` along `player_id`'s route, accepting it when within `3m`
    /// (or within `50m` and not mostly vertical), otherwise falling back to
    /// [`Self::set_player_position_all`] (`Ai_SetPlayerPositionLimited`, line `16029`).
    pub fn set_player_position_limited(
        &mut self,
        player_id: PlayerId,
        v: DVec3,
        host: &mut dyn AiHost,
    ) {
        let Some((hops, start_pos)) = self
            .players
            .get(&player_id)
            .map(|p| (Self::wire_to_hops(&p.hops), p.pos))
        else {
            return;
        };
        if hops.is_empty() {
            self.set_player_position_all(player_id, v, host);
            return;
        }
        let mut step = 10.0;
        let ahead = self.advance_player_position_with(
            player_id,
            start_pos,
            &mut step,
            false,
            host,
            |_, _, _, _, _| {},
        );
        step = -10.0;
        let back = self.advance_player_position_with(
            player_id,
            start_pos,
            &mut step,
            false,
            host,
            |_, _, _, _, _| {},
        );
        let on_hop = |pos: PositionId| -> bool {
            if pos.m_28 < 0 {
                return false;
            }
            hops.get(pos.m_28 as usize).is_some_and(|h| {
                (pos.road >= 0 && pos.road == h.edge) || (pos.node != -1 && pos.node == h.node)
            })
        };
        if !on_hop(ahead) || !on_hop(back) {
            let bad = if !on_hop(ahead) { ahead } else { back };
            let _ = self.road_net.find_position_hops(&hops, bad);
            self.set_player_position_all(player_id, v, host);
            return;
        }
        let mut r = start_pos;
        let mut md = f64::MAX;
        self.road_net
            .find_closest_hops(v, &mut md, &hops, &mut r, back, ahead, |d| {
                emit_spatial_diag(host, d)
            });
        let pnode = self.player_node(player_id, host);
        if let Some(rn) = self.road_net.nodes.get(pnode as usize) {
            let q = self.road_net.point_of(r, |d| emit_spatial_diag(host, d));
            if 0.1 > vec3_dist(q, rn.pos) {
                r.node = pnode;
            }
        }
        if !self.road_net.position_valid(r) {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16029,
                "Invalid id",
                "PositionId",
                format_position_id(r),
            ));
        }
        let w = self.road_net.point_of(r, |d| emit_spatial_diag(host, d));
        let dx = w.x - v.x;
        let dy = w.y - v.y;
        let dz = w.z - v.z;
        let dist = safe_sqrt((dy * dy + dz * dz) + dx * dx);
        let horiz = safe_sqrt(dy * dy + dx * dx);
        if !le_or_unordered(dist, 3.0) && (!le_or_unordered(dist, 50.0) || horiz < dz) {
            self.set_player_position_all(player_id, v, host);
        } else {
            self.set_player_position(player_id, r, host);
        }
    }

    fn dispatch_road_changed(
        &mut self,
        player_id: PlayerId,
        p0: PositionId,
        host: &mut dyn AiHost,
        mut on_node_pass: impl FnMut(&mut Self, PlayerId, i32, DVec3, &mut dyn AiHost),
    ) {
        let Some(p1) = self.players.get(&player_id).map(|p| p.pos) else {
            return;
        };
        let _ = self
            .road_net
            .road_parameters(p1, |d| emit_spatial_diag(host, d));
        if p0.road == p1.road {
            return;
        }
        let pt0 = self.road_net.point_of(p0, |d| emit_spatial_diag(host, d));
        let pt1 = self.road_net.point_of(p1, |d| emit_spatial_diag(host, d));
        let delta = DVec3::new(pt1.x - pt0.x, pt1.y - pt0.y, pt1.z - pt0.z);
        let node = if p0.road >= 0 && p1.road >= 0 {
            common_node(self.edge_endpoints(p0.road), self.edge_endpoints(p1.road))
        } else {
            -1
        };
        on_node_pass(self, player_id, node, delta, host);
    }

    /// Updates a player's position (limited or full) and fires `on_node_pass` on road change
    /// (`Ai_SetPlayerPositionTo`).
    pub fn set_player_position_to_with(
        &mut self,
        player_id: PlayerId,
        v: DVec3,
        limited: bool,
        host: &mut dyn AiHost,
        on_node_pass: impl FnMut(&mut Self, PlayerId, i32, DVec3, &mut dyn AiHost),
    ) {
        let Some(p0) = self.players.get(&player_id).map(|p| p.pos) else {
            return;
        };
        let _ = self
            .road_net
            .road_parameters(p0, |d| emit_spatial_diag(host, d));
        if limited {
            self.set_player_position_limited(player_id, v, host);
        } else {
            self.set_player_position_all(player_id, v, host);
        }
        self.dispatch_road_changed(player_id, p0, host, on_node_pass);
    }

    /// Updates a player's position within `room` (limited if routed) and fires `on_node_pass` on
    /// road change (`Ai_SetPlayerPositionInRoom`).
    pub fn set_player_position_in_room_with(
        &mut self,
        room: i32,
        player_id: PlayerId,
        v: DVec3,
        limited: bool,
        host: &mut dyn AiHost,
        on_node_pass: impl FnMut(&mut Self, PlayerId, i32, DVec3, &mut dyn AiHost),
    ) {
        let Some((p0, has_hops)) = self
            .players
            .get(&player_id)
            .map(|p| (p.pos, !p.hops.is_empty()))
        else {
            return;
        };
        let _ = self
            .road_net
            .road_parameters(p0, |d| emit_spatial_diag(host, d));
        if limited && has_hops {
            self.set_player_position_limited(player_id, v, host);
        } else {
            self.set_player_position_room(room, player_id, v, host);
        }
        self.dispatch_road_changed(player_id, p0, host, on_node_pass);
    }

    /// Re-plans a moving AI player if its live position strayed far (or steeply) from its road
    /// position (`Ai_SeeIfMustBeRetraced`).
    pub fn see_if_must_be_retraced(
        &mut self,
        room: i32,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) {
        let Some((kind, has_hops, live_flag, v, pos, last_node)) =
            self.players.get(&player_id).map(|p| {
                (
                    p.kind,
                    !p.hops.is_empty(),
                    (p.flags & 1) != 0,
                    DVec3::new(p.transform[9], p.transform[10], p.transform[11]),
                    p.pos,
                    p.hops.last().map_or(-1, |h| h.node),
                )
            })
        else {
            return;
        };
        if kind == 1 || !has_hops || !live_flag {
            return;
        }
        let q = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
        let d = DVec3::new(q.x - v.x, q.y - v.y, q.z - v.z);
        let xx = d.x * d.x;
        let len = safe_sqrt((d.y * d.y + d.z * d.z) + xx);
        let mut flag = len > RETRACE_FAR_DIST;
        if len > RETRACE_NEAR_DIST && !ge_or_unordered(safe_sqrt(d.y * d.y + xx), d.z) {
            flag = true;
        }
        if !flag {
            return;
        }
        let r = self
            .road_net
            .get_position_id_room(room, v, |d| emit_spatial_diag(host, d));
        if position_is_nowhere(r) {
            return;
        }
        let q2 = self.road_net.point_of(r, |d| emit_spatial_diag(host, d));
        let e = DVec3::new(q2.x - v.x, q2.y - v.y, q2.z - v.z);
        let len2 = safe_sqrt((e.y * e.y + e.z * e.z) + e.x * e.x);
        if len2 >= RETRACE_NEAR_DIST
            && !(!ge_or_unordered(len2, RETRACE_FAR_DIST)
                && !ge_or_unordered(e.z, RETRACE_VERTICAL_MARGIN))
        {
            self.player_replan_to_node(player_id, last_node, host);
        }
    }

    /// Updates a physics-controlled player's 4x3 matrix and road position (`Ai_SetPlayerMatrix`).
    pub fn set_player_matrix_with(
        &mut self,
        player_id: PlayerId,
        m: [f32; 12],
        host: &mut dyn AiHost,
        on_node_pass: impl FnMut(&mut Self, PlayerId, i32, DVec3, &mut dyn AiHost),
    ) {
        self.check_player_id(player_id, 16496, host);
        let Some((live_flag, kind)) = self
            .players
            .get(&player_id)
            .map(|p| ((p.flags & 1) != 0, p.kind))
        else {
            return;
        };
        if !live_flag {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                16524,
                "An attempt was made to set position for a player that is X-controlled",
                "",
                "",
            ));
            return;
        }
        if self.player_done_waiting(player_id) {
            if let Some(pl) = self.players.get_mut(&player_id) {
                for (dst, &src) in pl.transform.iter_mut().zip(m.iter()) {
                    *dst = f64::from(src);
                }
            }
            return;
        }
        let v = DVec3::new(f64::from(m[9]), f64::from(m[10]), f64::from(m[11]));
        self.set_player_position_to_with(player_id, v, true, host, on_node_pass);
        if let Some(pl) = self.players.get_mut(&player_id) {
            for (dst, &src) in pl.transform.iter_mut().zip(m.iter()) {
                *dst = f64::from(src);
            }
        }
        if kind == 1 {
            self.update_navigator(player_id, host);
        } else if kind == 9 {
            self.player_place_at_dealer(player_id, host);
        }
    }

    /// Updates a physics-controlled player's 4x3 matrix within `room`, runs retrace check,
    /// and updates human navigator or dealer stall placement (`Ai_SetPlayerMatrixInRoom`).
    pub fn set_player_matrix_in_room_with(
        &mut self,
        room: i32,
        player_id: PlayerId,
        m: [f32; 12],
        host: &mut dyn AiHost,
        on_node_pass: impl FnMut(&mut Self, PlayerId, i32, DVec3, &mut dyn AiHost),
    ) {
        self.check_player_id(player_id, 16531, host);
        let Some((live_flag, kind)) = self
            .players
            .get(&player_id)
            .map(|p| ((p.flags & 1) != 0, p.kind))
        else {
            return;
        };
        if !live_flag {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                16558,
                "An attempt was made to set position for a player that is X-controlled",
                "",
                "",
            ));
            return;
        }
        if self.player_done_waiting(player_id) {
            if let Some(pl) = self.players.get_mut(&player_id) {
                for (dst, &src) in pl.transform.iter_mut().zip(m.iter()) {
                    *dst = f64::from(src);
                }
            }
            return;
        }
        let v = DVec3::new(f64::from(m[9]), f64::from(m[10]), f64::from(m[11]));
        self.set_player_position_in_room_with(room, player_id, v, true, host, on_node_pass);
        if let Some(pl) = self.players.get_mut(&player_id) {
            for (dst, &src) in pl.transform.iter_mut().zip(m.iter()) {
                *dst = f64::from(src);
            }
        }
        self.see_if_must_be_retraced(room, player_id, host);
        if kind == 1 {
            let origin = Vec3::ZERO.transform_point(&Mat3x4::from_array(m));
            let w = DVec3::new(
                f64::from(origin.x),
                f64::from(origin.y),
                f64::from(origin.z),
            );
            self.set_player_position_v(room, player_id, w, host);
            self.update_navigator(player_id, host);
        } else if kind == 9 {
            self.player_place_at_dealer(player_id, host);
        }
    }

    /// Assigns `player_id`'s portrait/identity entry matching role and `image` (`Ai_SetPlayerImage`).
    pub fn set_player_image(
        &mut self,
        player_id: PlayerId,
        image: i32,
        host: &mut dyn AiHost,
    ) -> i32 {
        self.check_player_id(player_id, 16645, host);
        let Some((kind, cur_place)) = self.players.get(&player_id).map(|p| (p.kind, p.place_id))
        else {
            return 0;
        };
        let role = match kind {
            5 => DriverRole::Police,
            6 => DriverRole::Mafia,
            _ => DriverRole::Trucker,
        };
        let found = self
            .names
            .iter()
            .enumerate()
            .find(|(_, r)| r.role == role && (image == -1 || r.portrait_id == image));
        let Some((idx, entry)) = found else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                256,
                16658,
                "Can not find the requested identity",
                "",
                "",
            ));
            return 0;
        };
        if cur_place != idx as i32 {
            if entry.active_primary_count > 0 {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    256,
                    16665,
                    "Identity is occupied",
                    "",
                    "",
                ));
            }
            self.set_player_place(player_id, idx as i32);
        }
        0
    }

    /// Trims a dealer stall position: resolves its road edge if `road == -1 && node != -1` and
    /// sets direction bit 0 if its road room carries flag `8` (`Ai_TrimDealerPosition`).
    pub fn trim_dealer_position(&self, pos: &mut PositionId, host: &mut dyn AiHost) {
        if pos.road == -1
            && pos.node != -1
            && let Some(rn) = self.road_net.nodes.get(pos.node as usize)
        {
            pos.road = rn
                .edges_out
                .first()
                .or_else(|| rn.edges_in.first())
                .copied()
                .unwrap_or(-1);
        }
        let rp = self
            .road_net
            .road_parameters(*pos, |d| emit_spatial_diag(host, d));
        if (rp.flags & 8) != 0 {
            pos.flags |= 1;
        }
    }

    /// Snaps a parked dealer player to its assigned parking stall node (`Player_PlaceAtDealer`).
    pub fn player_place_at_dealer(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some((p_id, s_id)) = self
            .players
            .get(&player_id)
            .map(|p| (p.parking_id, p.parking_slot))
        else {
            return;
        };
        let Some(node_id) = self
            .parkings
            .get(p_id as usize)
            .and_then(|pk| pk.slots.get(s_id as usize))
            .map(|s| s.node_id)
        else {
            return;
        };
        let mut pos = PositionId::at_node(node_id);
        self.trim_dealer_position(&mut pos, host);
        self.set_player_position(player_id, pos, host);
    }

    /// Routes `player_id` to a random eligible road node avoiding sharp U-turns (`min_turn_cos < -0.8`)
    /// for up to 3 attempts (`Ai_GoToTownSmooth`).
    pub fn go_to_town_smooth(
        &mut self,
        player_id: PlayerId,
        pos: PositionId,
        host: &mut dyn AiHost,
    ) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hops.clear();
            pl.dirty_sync = true;
        }
        let mask = self
            .road_net
            .nodes
            .get(pos.node as usize)
            .map_or(0, |n| n.flags);
        let kind = self.players.get(&player_id).map_or(-1, |p| p.kind);
        let mut tries = 0;
        for _ in 0..SYNTHETIC_GRAPH_MAX_RETRIES {
            if !self
                .players
                .get(&player_id)
                .is_none_or(|p| p.hops.is_empty())
            {
                break;
            }
            let n = self.pick_random_road_node(mask, kind);
            if n == -1 {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    4461,
                    "Can not find node to trace to",
                    "",
                    "",
                ));
                break;
            }
            self.player_go_to(player_id, PositionId::at_node(n), 1, host);
            tries += 1;
            let hops = Self::wire_to_hops(&self.players[&player_id].hops);
            let min_cos = self.route_min_turn_cos(&hops, host);
            if !ge_or_unordered(min_cos, SMOOTH_TURN_MIN_COS)
                && tries < 3
                && let Some(pl) = self.players.get_mut(&player_id)
            {
                pl.hops.clear();
                pl.dirty_sync = true;
            }
        }
        if let Some(cur) = self.players.get(&player_id).map(|p| p.pos) {
            self.road_net
                .check_position_arg(cur, 4468, |d| emit_spatial_diag(host, d));
        }
    }

    pub(crate) fn route_min_turn_cos(&self, hops: &[Hop], host: &mut dyn AiHost) -> f64 {
        let node_count = self.road_net.node_count();
        let edge_count = self.road_net.edge_count();
        min_turn_cos(hops, |edge_id, at_end| {
            let pos = if at_end {
                end_of(
                    edge_id,
                    node_count,
                    edge_count,
                    |idx| {
                        let e = &self.road_net.edges[idx as usize];
                        let last_segs = e.objects.last().map_or(0, |o| o.shape.segment_count());
                        (e.to_node, e.objects.len() as i32, last_segs)
                    },
                    |d| emit_spatial_diag(host, SpatialDiag::Graph(d)),
                )
            } else {
                start_of(
                    edge_id,
                    node_count,
                    edge_count,
                    |idx| self.road_net.edges[idx as usize].from_node,
                    |d| emit_spatial_diag(host, SpatialDiag::Graph(d)),
                )
            };
            self.road_net.tangent(pos, |d| emit_spatial_diag(host, d))
        })
    }

    /// Samples a random position uniformly along total road network length (`Road_RandomPosition`).
    pub fn road_random_position(&mut self, host: &mut dyn AiHost) -> PositionId {
        let edge_count = self.road_net.edge_count();
        let Some((edge_idx, mut along)) =
            pick_random_edge(&mut self.world_rng, edge_count, |idx| {
                let e = &self.road_net.edges[idx as usize];
                EdgeLengthEntry {
                    length: e.length,
                    cumulative: e.cumulative_length,
                }
            })
        else {
            return PositionId::nowhere();
        };
        let Some(edge) = self.road_net.edges.get(edge_idx as usize) else {
            return PositionId::nowhere();
        };
        let mut pos = edge_start(
            edge.id,
            edge.from_node,
            self.road_net.node_count(),
            edge_count,
            |d| emit_spatial_diag(host, SpatialDiag::Graph(d)),
        );
        if along >= 0.0 {
            pos = self
                .road_net
                .advance_position_road(pos, &mut along, |d| emit_spatial_diag(host, d));
            let rp = self
                .road_net
                .road_parameters(pos, |d| emit_spatial_diag(host, d));
            if (rp.flags & 8) != 0 {
                pos.flags |= 1;
            }
        }
        pos
    }

    /// Samples a random road position not inside a room flagged `0x60` (`Road_RandomFreePosition`),
    /// bounded for empty/all-blocked synthetic test graphs.
    pub fn road_random_free_position(&mut self, host: &mut dyn AiHost) -> PositionId {
        let mut pos = PositionId::nowhere();
        for _ in 0..SYNTHETIC_GRAPH_MAX_RETRIES {
            pos = self.road_random_position(host);
            if position_is_nowhere(pos) {
                return pos;
            }
            let rp = self
                .road_net
                .road_parameters(pos, |d| emit_spatial_diag(host, d));
            if (rp.flags & 0x60) == 0 {
                return pos;
            }
        }
        pos
    }

    // -----------------------------------------------------------------------
    // Task 3.2: Navigator, Road Discovery, Speeds/Fares & Anti-Overlap Relaxation

    /// Updates `player_id`'s filtered navigator heading arrow (`0` none, `1` ahead, `2` back,
    /// `3` left, `4` right) (`Ai_UpdateNavigator`).
    pub fn update_navigator(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        let Some((has_hops, flags, state, at_init, live_pos, mat_fwd)) =
            self.players.get(&player_id).map(|p| {
                (
                    !p.hops.is_empty(),
                    p.flags,
                    p.state,
                    p.last_valid_pos,
                    DVec3::new(p.transform[9], p.transform[10], p.transform[11]),
                    DVec3::new(p.transform[3], p.transform[4], 0.0),
                )
            })
        else {
            return 0;
        };
        let first_goods_dest = self.player_first_goods(player_id).map(|g| g.dest_town);
        let mut none =
            (first_goods_dest.is_none() && !has_hops) || (flags & 0x2000) == 0 || state == 5;
        let mut at = at_init;
        if !none {
            let r = self.road_net.point_of(at, |d| emit_spatial_diag(host, d));
            none = !le_or_unordered(vec3_dist(r, live_pos), 100.0);
        }
        let mut alt_hops: Vec<Hop> = Vec::new();
        if !none {
            if !has_hops {
                let dest_node = first_goods_dest
                    .and_then(|t| self.towns.get(t as usize))
                    .map_or(-1, |t| t.unload_node);
                let (mut route, _) =
                    self.route_between_positions(0, at, PositionId::at_node(dest_node), host);
                self.orient_road_hops(&mut route, host);
                alt_hops = route;
            } else {
                alt_hops = Self::wire_to_hops(&self.players[&player_id].hops);
            }
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.alt_hops = Self::hops_to_wire(&alt_hops);
            }
            none = alt_hops.is_empty();
        }
        if none {
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.dw652 = 0;
            }
            return 0;
        }

        if (alt_hops[0].dir & 1) != 0 {
            at.flags |= 1;
        } else {
            at.flags &= !1;
        }
        let inv = 1.0 / safe_sqrt(mat_fwd.y * mat_fwd.y + mat_fwd.x * mat_fwd.x);
        let dir = DVec3::new(inv * mat_fwd.x, mat_fwd.y * inv, 0.0);

        let mut ang = 0.0;
        for k in 0..14 {
            let mut step = if k != 0 { 10.0 } else { 20.0 };
            at = self.road_net.advance_position_hops(
                &alt_hops,
                at,
                &mut step,
                AdvanceLines::HOPS,
                None,
                |d| emit_spatial_diag(host, d),
            );
            let r = self.road_net.point_of(at, |d| emit_spatial_diag(host, d));
            let dx = r.x - live_pos.x;
            let dy = r.y - live_pos.y;
            let dinv = 1.0 / safe_sqrt(dx * dx + dy * dy);
            let d = DVec3::new(dinv * dx, dy * dinv, 0.0);
            let c = dvec3_cross(d, dir);
            ang = safe_acos((d.z * dir.z + d.y * dir.y) + d.x * dir.x);
            if c.z < 0.0 {
                ang = -ang;
            }
            if ang.abs() > core::f64::consts::FRAC_PI_8 {
                break;
            }
        }

        let Some(pl) = self.players.get_mut(&player_id) else {
            return 0;
        };
        let last = pl.nav_angle;
        ang = wrap_angle_near(ang, last);
        pl.nav_angle = ang;
        let f = pl.filter664.update(ang);
        if f - NAVIGATOR_HYSTERESIS_BAND > pl.nav_hysteresis {
            pl.nav_hysteresis = f - NAVIGATOR_HYSTERESIS_BAND;
        }
        if f + NAVIGATOR_HYSTERESIS_BAND < pl.nav_hysteresis {
            pl.nav_hysteresis = f + NAVIGATOR_HYSTERESIS_BAND;
        }
        let h = wrap_angle_near(pl.nav_hysteresis, 0.0);
        let sign = if h.abs() > 3.0 * core::f64::consts::FRAC_PI_4 {
            2
        } else if le_or_unordered(h.abs(), core::f64::consts::FRAC_PI_8) {
            1
        } else if h < 0.0 {
            3
        } else {
            4
        };
        pl.dw652 = sign;
        sign as i32
    }

    /// Computes the next junction turn sign (`14` left, `15` right, `16` straight, `17` none)
    /// when within 150m of a junction of degree > 2 (`Ai_NavigatorTurn`).
    pub fn navigator_turn(&self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        let Some(pl) = self.players.get(&player_id) else {
            return 17;
        };
        let hops = Self::wire_to_hops(&pl.hops);
        let found = self.road_net.find_position_hops(&hops, pl.pos);
        let mut idx = (found + 1) as usize;
        if idx >= hops.len() || hops[idx].edge < 0 {
            return 17;
        }
        let node = loop {
            let n_id = hops[idx].node;
            let deg = self
                .road_net
                .nodes
                .get(n_id as usize)
                .map_or(0, |n| n.edges_in.len() + n.edges_out.len());
            if deg > 2 {
                break n_id;
            }
            if idx + 1 >= hops.len() || hops[idx + 1].edge < 0 {
                return 17;
            }
            idx += 1;
        };
        let Some(rn) = self.road_net.nodes.get(node as usize) else {
            return 17;
        };
        let mut plain = 0;
        for edge_list in [&rn.edges_out, &rn.edges_in] {
            for &eid in edge_list {
                let is_special = self
                    .road_net
                    .edges
                    .get(eid as usize)
                    .and_then(|e| e.objects.first())
                    .is_some_and(|o| (o.flags & 16) != 0);
                if !is_special {
                    plain += 1;
                }
            }
        }
        let edge_id = hops[idx].edge;
        let Some(edge) = self.road_net.edges.get(edge_id as usize) else {
            return 17;
        };
        let node_count = self.road_net.node_count();
        let edge_count = self.road_net.edge_count();
        let mut q = PositionId::nowhere();
        if node == edge.from_node {
            q = start_of(
                edge_id,
                node_count,
                edge_count,
                |i| self.road_net.edges[i as usize].from_node,
                |d| emit_spatial_diag(host, SpatialDiag::Graph(d)),
            );
        } else if node == edge.to_node {
            q = end_of(
                edge_id,
                node_count,
                edge_count,
                |i| {
                    let e = &self.road_net.edges[i as usize];
                    let last_segs = e.objects.last().map_or(0, |o| o.shape.segment_count());
                    (e.to_node, e.objects.len() as i32, last_segs)
                },
                |d| emit_spatial_diag(host, SpatialDiag::Graph(d)),
            );
            q.flags |= 1;
        }
        let pt = pl.live_pos();
        let rp = self.road_net.point_of(q, |d| emit_spatial_diag(host, d));
        if vec3_dist(pt, rp) > NAVIGATOR_JUNCTION_RANGE {
            return 17;
        }
        let mut off = 8.0;
        let a1 = self.road_net.advance_position_hops(
            &hops,
            q,
            &mut off,
            AdvanceLines::PLAYER,
            None,
            |d| emit_spatial_diag(host, d),
        );
        off = -8.0;
        let a2 = self.road_net.advance_position_hops(
            &hops,
            q,
            &mut off,
            AdvanceLines::PLAYER,
            None,
            |d| emit_spatial_diag(host, d),
        );
        let rp2 = self
            .road_net
            .road_parameters(a2, |d| emit_spatial_diag(host, d));
        if (rp2.flags & 16) == 0 {
            let rp1 = self
                .road_net
                .road_parameters(a1, |d| emit_spatial_diag(host, d));
            if (rp1.flags & 16) == 0 && plain == 2 {
                return 17;
            }
        }
        let mut d1 = self.road_net.tangent(a1, |d| emit_spatial_diag(host, d));
        let mut d2 = self.road_net.tangent(a2, |d| emit_spatial_diag(host, d));
        d1.z = 0.0;
        d2.z = 0.0;
        let inv1 = 1.0 / safe_sqrt(d1.x * d1.x + d1.y * d1.y);
        d1.x *= inv1;
        d1.y *= inv1;
        let inv2 = 1.0 / safe_sqrt(d2.x * d2.x + d2.y * d2.y);
        d2.x *= inv2;
        d2.y *= inv2;
        let c = dvec3_cross(d1, d2);
        if c.z > 0.1 {
            14
        } else if !ge_or_unordered(c.z, -0.1) {
            15
        } else {
            16
        }
    }

    /// Tracks each human player's visited bounding box along its current road edge and marks
    /// discovered roads with edge flag `0x200` + `host.on_road_discovered(0, road)`
    /// (`Ai_UpdatePlayerBoxes`).
    pub fn update_player_boxes(&mut self, host: &mut dyn AiHost) {
        let mut discovered = Vec::new();
        for pl in self.players.values_mut() {
            if pl.kind != 1 {
                continue;
            }
            let pos = pl.pos;
            let road = pos.road;
            if road < 0 {
                continue;
            }
            let pt = pl.live_pos();
            if pl.bounds_road_id != road {
                pl.bounds_road_id = road;
                pl.bounds_box = [pt.x, pt.y, pt.z, pt.x, pt.y, pt.z];
                continue;
            }
            let mut b = DBox {
                min: DVec3::new(pl.bounds_box[0], pl.bounds_box[1], pl.bounds_box[2]),
                max: DVec3::new(pl.bounds_box[3], pl.bounds_box[4], pl.bounds_box[5]),
            };
            b.extend(pt);
            pl.bounds_box = [b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z];
            let Some(edge) = self.road_net.edges.get(road as usize) else {
                continue;
            };
            if (edge.flags & 512) != 0 {
                continue;
            }
            let span = vec3_dist(b.min, b.max);
            let size = vec3_dist(edge.bounds.min, edge.bounds.max);
            let obj_flag16 = edge
                .objects
                .get(pos.object as usize)
                .is_some_and(|o| (o.flags & 16) != 0);
            if obj_flag16 {
                continue;
            }
            if span * ROAD_DISCOVERY_RATIO > size {
                discovered.push(road);
            }
        }
        for road in discovered {
            if self
                .road_net
                .edges
                .get(road as usize)
                .is_some_and(|e| (e.flags & 512) == 0)
            {
                self.road_net.or_edge_flags(road, 512);
                host.on_road_discovered(0, road);
            }
        }
    }

    fn fares_out_of_money(&mut self, owner: PlayerId, driver: PlayerId, host: &mut dyn AiHost) {
        self.player_give_back_cargo(owner, driver, 0, host);
        if self.players.get(&owner).is_some_and(|p| p.is_local_human()) {
            let msg = self.message_text("NO_MONEY_FOR_ADVANCE", host).to_owned();
            host.on_hud_message(&msg);
        }
    }

    /// Updates player velocities, `filter368`/`filter408` speeds, `globals.d6a0`, hired-driver
    /// fares, and kind-2 fuel expenses (`Ai_CalculatePlayerSpeedsAndFares`).
    ///
    /// Does not modify `globals.last_speed_time` (the caller tick advances it at tick end).
    pub fn calculate_player_speeds_and_fares(&mut self, host: &mut dyn AiHost) {
        let dt = self.globals.last_event_time - self.globals.last_speed_time;
        if !dt.is_finite() || dt < 1e-6 {
            return;
        }
        let steps = ((dt * 100.0) as i32).clamp(0, MAX_FILTER_SUBSTEPS);
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let Some((pos, prev_pt, flags, kind, boss_opt, tech_type_idx)) =
                self.players.get(&pid).map(|p| {
                    let tech = p
                        .primary_vehicle
                        .as_ref()
                        .and_then(|drv| self.vehicles.get(drv.vehicle_descr_idx as usize))
                        .map_or(-1, |v| v.tech_type_idx);
                    (
                        p.pos,
                        DVec3::new(p.d280, p.d288, p.d296),
                        p.flags,
                        p.kind,
                        p.boss.id,
                        tech,
                    )
                })
            else {
                continue;
            };
            let pt = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
            let d = DVec3::new(pt.x - prev_pt.x, pt.y - prev_pt.y, pt.z - prev_pt.z);
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.d280 = pt.x;
                pl.d288 = pt.y;
                pl.d296 = pt.z;
            }
            let len = safe_sqrt((d.x * d.x + d.y * d.y) + d.z * d.z);

            if self.globals.scenario == 0 && (flags & 0x800) != 0 {
                let load = self.driver_load_for(pid);
                let fare = {
                    let Some(pl) = self.players.get_mut(&pid) else {
                        continue;
                    };
                    pl.hired_rate -= load * len * 0.001;
                    pl.hired_rate
                };
                if fare < 0.0
                    && let Some(owner) = boss_opt
                {
                    let load2 = self.driver_load_for(pid);
                    let owner_money = self.players.get(&owner).map_or(0.0, |p| p.money);
                    if !le_or_unordered(load2 * 10.0, owner_money) {
                        self.fares_out_of_money(owner, pid, host);
                    } else {
                        let v = self.driver_load_for(pid);
                        let w = v * 10.0;
                        if let Some(po) = self.players.get_mut(&owner) {
                            po.money -= w;
                        }
                        if let Some(pl) = self.players.get_mut(&pid) {
                            pl.d856 = v;
                            pl.hired_rate += w;
                            pl.money += w;
                            pl.d536 -= w;
                        }
                    }
                }
            }

            if kind == 2 && tech_type_idx >= 0 {
                let a = f64::from(host.car_type_fuel_factor(tech_type_idx as usize));
                let cur_owner = self.players.get(&pid).and_then(|p| p.boss.id);
                if let Some(owner) = cur_owner {
                    let c = a * len * 2e-5;
                    let owner_neg = if let Some(po) = self.players.get_mut(&owner) {
                        po.money -= c;
                        po.money < 0.0
                    } else {
                        false
                    };
                    if let Some(pl) = self.players.get_mut(&pid) {
                        pl.d536 -= c;
                    }
                    if owner_neg {
                        self.fares_out_of_money(owner, pid, host);
                    }
                } else if let Some(pl) = self.players.get_mut(&pid) {
                    pl.money -= len * a * 0.002;
                }
            }

            let speed = len / dt;
            if let Some(pl) = self.players.get_mut(&pid) {
                if speed < 100.0 {
                    for _ in 0..(steps - 1).max(0) {
                        pl.filter368.update(speed);
                        pl.filter408.update(speed);
                    }
                    pl.target_speed = pl.filter368.update(speed);
                    pl.smoothed_speed = pl.filter408.update(speed);
                    let inv = 1.0 / dt;
                    pl.vel = DVec3::new(inv * d.x, d.y * inv, d.z * inv);
                }
                if pl.kind == 1 {
                    self.globals.d6a0 = pl.target_speed;
                }
            }
        }
    }

    /// Deviation DEV-026: two players share a lane only when they occupy the same lane slot on the
    /// same valid road edge travelling in the same direction (lane slot & direction are road-local).
    #[inline]
    pub(crate) fn shares_lane(a: &super::types::Player, b: &super::types::Player) -> bool {
        a.current_road_slot == b.current_road_slot
            && a.pos.road >= 0
            && a.pos.road == b.pos.road
            && ((a.pos.flags ^ b.pos.flags) & 1) == 0
    }

    /// Clamps a rail-mode player's forward tick step (`DEV-026`) so it stops cleanly
    /// `PUSH_RELAX_RANGE` (20 m) behind any unfinished same-lane leader ahead along the road
    /// tangent instead of stepping into the push-apart zone and oscillating backward.
    pub(crate) fn limit_advance_by_leader(
        &self,
        player_id: PlayerId,
        mut advance: f64,
        host: &mut dyn AiHost,
    ) -> f64 {
        if le_or_unordered(advance, 0.0) {
            return advance;
        }
        let Some(pl) = self.players.get(&player_id) else {
            return advance;
        };
        if pl.current_road_slot == 4096 || pl.pos.road < 0 {
            return advance;
        }
        let t_raw = self
            .road_net
            .tangent(pl.pos, |d| emit_spatial_diag(host, d));
        let t_len = safe_sqrt((t_raw.x * t_raw.x + t_raw.y * t_raw.y) + t_raw.z * t_raw.z);
        if le_or_unordered(t_len, 1e-6) {
            return advance;
        }
        let inv = 1.0 / t_len;
        let t = DVec3::new(t_raw.x * inv, t_raw.y * inv, t_raw.z * inv);
        let from = pl.world_pos;

        for (&oid, other) in &self.players {
            if oid == player_id || !Self::shares_lane(pl, other) || self.player_at_target(oid) {
                continue;
            }
            let to = other.live_pos();
            let d = DVec3::new(to.x - from.x, to.y - from.y, to.z - from.z);
            if le_or_unordered(d.x * t.x + d.y * t.y + d.z * t.z, 0.0) {
                continue;
            }
            let dist = safe_sqrt((d.x * d.x + d.y * d.y) + d.z * d.z);
            let room = dist - (PUSH_RELAX_RANGE + LEADER_STOP_MARGIN);
            if room < advance {
                advance = room.max(0.0);
            }
        }
        advance
    }

    /// Pushes overlapping players on the same road, lane slot, and direction apart by `±1.0` m
    /// along their route (`Ai_ProvideNoncontradictoryPositions`, `DEV-026`).
    pub fn provide_noncontradictory_positions_with(
        &mut self,
        host: &mut dyn AiHost,
        mut on_node_pass: impl FnMut(&mut Self, PlayerId, i32, DVec3, &mut dyn AiHost),
    ) {
        let mut list: Vec<PlayerId> = Vec::new();
        for (&pid, pl) in &self.players {
            if pl.current_road_slot == 4096 && pl.kind != 1 {
                continue;
            }
            if self.player_at_target(pid) {
                continue;
            }
            list.push(pid);
        }
        let n = list.len();
        let mut at: Vec<DVec3> = list.iter().map(|id| self.players[id].live_pos()).collect();
        let mut push: Vec<DVec3> = vec![DVec3::ZERO; n];

        for i in 0..n {
            for j in 0..i {
                let pa = &self.players[&list[j]];
                let pb = &self.players[&list[i]];
                if !Self::shares_lane(pa, pb) {
                    continue;
                }
                let mut d = DVec3::new(at[i].x - at[j].x, at[i].y - at[j].y, at[i].z - at[j].z);
                let len = safe_sqrt((d.x * d.x + d.y * d.y) + d.z * d.z);
                if !lt_or_unordered(len, PUSH_RELAX_RANGE) {
                    continue;
                }
                if len > 1e-6 {
                    let inv = 1.0 / len;
                    d = DVec3::new(inv * d.x, d.y * inv, d.z * inv);
                }
                let _ = rng_next_raw(&mut self.world_rng);
                let _ = rng_next_raw(&mut self.world_rng);
                let r = f64::from(rng_next_raw(&mut self.world_rng) % 100);
                d.x += r * 1e-5;
                d.y += r * 1e-5;
                d.z += r * 1e-5;
                push[i] = DVec3::new(push[i].x + d.x, push[i].y + d.y, push[i].z + d.z);
                push[j] = DVec3::new(push[j].x - d.x, push[j].y - d.y, push[j].z - d.z);
            }
        }

        for i in 0..n {
            let pid = list[i];
            if (self.players[&pid].flags & 1) != 0 || self.player_at_target(pid) {
                continue;
            }
            let pos = self.players[&pid].pos;
            let mut t = self.road_net.tangent(pos, |d| emit_spatial_diag(host, d));
            let inv = 1.0 / safe_sqrt((t.x * t.x + t.y * t.y) + t.z * t.z);
            t = DVec3::new(inv * t.x, t.y * inv, t.z * inv);
            let s = (push[i].z * t.z + push[i].x * t.x) + push[i].y * t.y;
            let mut step = if s < 0.0 {
                -1.0
            } else if s > 0.0 {
                1.0
            } else {
                continue;
            };
            self.advance_player_step_with(pid, &mut step, host, &mut on_node_pass);
            let new_pos = self.players[&pid].pos;
            at[i] = self
                .road_net
                .point_of(new_pos, |d| emit_spatial_diag(host, d));
        }
    }

    fn relax_positions(
        &mut self,
        pids: &[PlayerId],
        points: &mut [DVec3],
        posids: &mut [PositionId],
        host: &mut dyn AiHost,
    ) {
        let n = pids.len();
        for _round in 0..256 {
            let mut force = vec![DVec3::ZERO; n];
            let mut moved = false;
            for i in 0..n {
                for j in 0..i {
                    let mut d = DVec3::new(
                        points[i].x - points[j].x,
                        points[i].y - points[j].y,
                        points[i].z - points[j].z,
                    );
                    let len = safe_sqrt((d.x * d.x + d.y * d.y) + d.z * d.z);
                    if !lt_or_unordered(len, PUSH_RELAX_RANGE) {
                        continue;
                    }
                    if len > 1e-6 {
                        let inv = 1.0 / len;
                        d = DVec3::new(inv * d.x, d.y * inv, d.z * inv);
                    }
                    let _ = self.world_rng.next_mod(1);
                    let _ = self.world_rng.next_mod(1);
                    let r = f64::from(self.world_rng.next_mod(100).unwrap_or(0));
                    let jit = r * 0.0001;
                    d.x += jit;
                    d.y += jit;
                    d.z += jit;
                    moved = true;
                    force[i] = DVec3::new(d.x + force[i].x, d.y + force[i].y, d.z + force[i].z);
                    force[j] = DVec3::new(force[j].x - d.x, force[j].y - d.y, force[j].z - d.z);
                }
            }
            if !moved {
                break;
            }
            for k in 0..n {
                let pl = &self.players[&pids[k]];
                if (pl.flags & 1) != 0 || (pl.flags & 4) != 0 {
                    continue;
                }
                let tan = self
                    .road_net
                    .tangent(posids[k], |d| emit_spatial_diag(host, d));
                let dot = (tan.z * force[k].z + tan.y * force[k].y) + tan.x * force[k].x;
                let mut step = if !ge_or_unordered(dot, 0.0) {
                    -2.0
                } else if dot > 0.0 {
                    2.0
                } else {
                    continue;
                };
                let hops = Self::wire_to_hops(&pl.hops);
                posids[k] = self.road_net.advance_position_hops(
                    &hops,
                    posids[k],
                    &mut step,
                    AdvanceLines::PLAYER,
                    None,
                    |d| emit_spatial_diag(host, d),
                );
                points[k] = self
                    .road_net
                    .point_of(posids[k], |d| emit_spatial_diag(host, d));
            }
        }
    }

    /// Computes a non-overlapping road position for `player_id` among all players within 160m
    /// without mutating players (`Ai_GetNoncontradictoryPosition`).
    pub fn get_noncontradictory_position(
        &mut self,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> PositionId {
        self.check_player_id(player_id, 15056, host);
        let Some((pos, kind, flags)) = self
            .players
            .get(&player_id)
            .map(|p| (p.pos, p.kind, p.flags))
        else {
            return PositionId::nowhere();
        };
        if kind == 1 || (flags & 1) != 0 {
            return pos;
        }
        let c = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
        let mut pids = Vec::new();
        let mut points = Vec::new();
        let mut posids = Vec::new();
        let mut self_idx = None;
        for (&id, pl) in &self.players {
            if id == player_id {
                self_idx = Some(pids.len());
                pids.push(id);
                points.push(c);
                posids.push(pos);
            } else {
                let q = self
                    .road_net
                    .point_of(pl.pos, |d| emit_spatial_diag(host, d));
                if vec3_dist(q, c) < 160.0 {
                    pids.push(id);
                    points.push(q);
                    posids.push(pl.pos);
                }
            }
        }
        if pids.len() >= 2 {
            let Some(si) = self_idx else {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    1,
                    15109,
                    "Noncontradictory position error",
                    "",
                    "",
                ));
                return pos;
            };
            self.relax_positions(&pids, &mut points, &mut posids, host);
            self.road_net
                .check_position_arg(posids[si], 15154, |d| emit_spatial_diag(host, d));
            posids[si]
        } else {
            pos
        }
    }

    /// Spreads all players within 160m of the local human player apart along their roads and
    /// applies the relaxed positions (`Ai_ReUncontradict`).
    pub fn re_uncontradict(&mut self, host: &mut dyn AiHost) {
        let Some(cur_pos) = self.local_human_player().map(|h| h.pos) else {
            return;
        };
        let c = self
            .road_net
            .point_of(cur_pos, |d| emit_spatial_diag(host, d));
        let mut pids = Vec::new();
        let mut points = Vec::new();
        let mut posids = Vec::new();
        for (&id, pl) in &self.players {
            let q = self
                .road_net
                .point_of(pl.pos, |d| emit_spatial_diag(host, d));
            if vec3_dist(q, c) < 160.0 {
                pids.push(id);
                points.push(q);
                posids.push(pl.pos);
            }
        }
        if pids.len() < 2 {
            return;
        }
        self.relax_positions(&pids, &mut points, &mut posids, host);
        for k in 0..pids.len() {
            self.road_net
                .check_position_arg(posids[k], 15237, |d| emit_spatial_diag(host, d));
            let fl = self.players[&pids[k]].flags;
            if (fl & 1) == 0 && (fl & 4) == 0 {
                self.set_player_position(pids[k], posids[k], host);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use openkor_road::{
        RoadEdgeGeom, RoadNetwork, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom,
    };

    use super::*;
    use crate::host::NullAiHost;
    use crate::world::types::{DriverVehicle, NodeMeta, VehicleClass, VehicleDescr};

    fn make_node(pos: DVec3, room_id: i32, module_id: i32) -> RoadNodeGeom {
        RoadNodeGeom {
            pos,
            flags: 0,
            room_id,
            module_id,
            room_name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            edges_out: Vec::new(),
            edges_in: Vec::new(),
        }
    }

    fn make_junction_world() -> (AiWorld, NullAiHost) {
        // Build a 4-node T-junction:
        // node 0: (0, 0, 0) --edge 0--> node 1: (100, 0, 0)
        // node 1 --edge 1 (straight)--> node 2: (200, 0, 0)
        // node 1 --edge 2 (left +Y)-->  node 3: (100, 100, 0)
        let mut net = RoadNetwork::new();
        net.rooms.push(RoomGeom {
            name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            objects: Vec::new(),
            edges: Vec::new(),
        });
        net.nodes.push(make_node(DVec3::new(0.0, 0.0, 0.0), 0, 0));
        net.nodes.push(make_node(DVec3::new(100.0, 0.0, 0.0), 0, 0));
        net.nodes.push(make_node(DVec3::new(200.0, 0.0, 0.0), 0, 0));
        net.nodes
            .push(make_node(DVec3::new(100.0, 100.0, 0.0), 0, 0));

        let mk_edge = |id: i32, from: i32, to: i32, a: DVec3, b: DVec3| {
            let mut obj = RoadObjectGeom::new(0, 0, RoadObjectShape::from_polyline(vec![a, b]));
            obj.flags = 0;
            RoadEdgeGeom {
                id,
                from_node: from,
                to_node: to,
                objects: vec![obj],
                ..RoadEdgeGeom::default()
            }
        };
        net.edges.push(mk_edge(
            0,
            0,
            1,
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(100.0, 0.0, 0.0),
        ));
        net.edges.push(mk_edge(
            1,
            1,
            2,
            DVec3::new(100.0, 0.0, 0.0),
            DVec3::new(200.0, 0.0, 0.0),
        ));
        net.edges.push(mk_edge(
            2,
            1,
            3,
            DVec3::new(100.0, 0.0, 0.0),
            DVec3::new(100.0, 100.0, 0.0),
        ));
        net.nodes[0].edges_out.push(0);
        net.nodes[1].edges_in.push(0);
        net.nodes[1].edges_out.push(1);
        net.nodes[2].edges_in.push(1);
        net.nodes[1].edges_out.push(2);
        net.nodes[3].edges_in.push(2);
        net.finish_network();
        net.collect_room_edges();

        let mut world = AiWorld::new();
        world.road_net = net;
        world.node_meta = (0..4).map(|_| NodeMeta::default()).collect();
        world.messages = vec![("NO_MONEY_FOR_ADVANCE".to_owned(), "No advance".to_owned())];
        world.vehicles = vec![VehicleDescr {
            index: 0,
            id: "TRUCK".to_owned(),
            tech_name: "TRUCK".to_owned(),
            class: VehicleClass::Lorry,
            weight_param: 20_000.0,
            tech_type_idx: 0,
            ..VehicleDescr::default()
        }];
        let mut host = NullAiHost::new();
        host.car_type_fuel_factors.insert(0, 10.0);
        (world, host)
    }

    #[test]
    fn limited_projection_and_matrix_node_pass_callback() {
        let (mut world, mut host) = make_junction_world();
        let pid = world.add_player("p1");
        world.players.get_mut(&pid).unwrap().kind = 2;
        world.players.get_mut(&pid).unwrap().flags = 1; // physics controlled
        world.set_player_position(pid, PositionId::at_node(0), &mut host);
        world.player_replan_to_node(pid, 2, &mut host);
        assert_eq!(world.players[&pid].hops.len(), 3);

        // Move slightly along edge 0 (within 3m) -> stays on edge 0.
        world.set_player_position_limited(pid, DVec3::new(5.0, 1.0, 0.0), &mut host);
        assert_eq!(world.players[&pid].pos.road, 0);

        // Move far (> 50m) along route onto edge 1 -> falls back to full projection on hops (edge 1).
        world.set_player_position_limited(pid, DVec3::new(180.0, 0.0, 0.0), &mut host);
        assert_eq!(world.players[&pid].pos.road, 1);

        // When unrouted, set_player_position_room / all projects onto edge 2 cleanly.
        let unrouted = world.add_player("unrouted");
        world.set_player_position_room(0, unrouted, DVec3::new(100.0, 80.0, 0.0), &mut host);
        assert_eq!(world.players[&unrouted].pos.road, 2);

        // Cross back from edge 0 to edge 1 via set_player_matrix_with -> invokes on_node_pass(node = 1).
        world.set_player_position(
            pid,
            PositionId {
                road: 0,
                node: -1,
                t: 0.95,
                segment: 0,
                object: 0,
                flags: 0,
                m_28: -1,
            },
            &mut host,
        );
        let mut mat = [0.0f32; 12];
        mat[0] = 1.0;
        mat[4] = 1.0;
        mat[8] = 1.0;
        mat[9] = 104.0;
        mat[10] = 0.0;
        mat[11] = 0.0;
        let mut passed = Vec::new();
        world.set_player_matrix_with(pid, mat, &mut host, |_, p, node, delta, _| {
            passed.push((p, node, delta));
        });
        assert_eq!(passed.len(), 1);
        assert_eq!(passed[0].0, pid);
        assert_eq!(passed[0].1, 1);
        assert!(passed[0].2.x > 0.0);
    }

    #[test]
    fn navigator_turn_road_discovery_and_speeds_fares() {
        let (mut world, mut host) = make_junction_world();
        let human = world.add_player("human");
        let drv = world.add_player("drv");
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.money = 1.0; // too low for advance fare
            h.flags = 1 | 0x2000;
            h.pos = PositionId {
                road: 0,
                node: -1,
                t: 0.5,
                segment: 0,
                object: 0,
                flags: 0,
                m_28: -1,
            };
            h.transform = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 50.0, 0.0, 0.0];
            h.last_valid_pos = h.pos;
        }
        // Route human to node 3 (turns left at node 1 -> c.z < -0.1 => 15 or > 0.1 => 14 depending on d1 x d2).
        world.player_replan_to_node(human, 3, &mut host);
        let turn_left = world.navigator_turn(human, &mut host);
        assert!(matches!(turn_left, 14 | 15));

        // Route human straight to node 2 -> straight (16) and update_navigator -> ahead (1).
        world.player_replan_to_node(human, 2, &mut host);
        assert_eq!(world.navigator_turn(human, &mut host), 16);
        assert_eq!(world.update_navigator(human, &mut host), 1);

        // set_player_image resolves trucker portrait and emits line 16665 on duplicate occupancy.
        world.names.push(crate::world::types::NameEntry {
            name: "T1".to_owned(),
            role: DriverRole::Trucker,
            portrait_id: 7,
            ..crate::world::types::NameEntry::default()
        });
        world.set_player_image(human, 7, &mut host);
        assert_eq!(world.players[&human].place_id, 0);
        world.set_player_image(drv, 7, &mut host);
        assert!(host.diagnostics.iter().any(|d| d.line == 16665));

        // Road discovery: move human from x=0 to x=95 on edge 0 (length 100; 95 * 1.2 > 100).
        world.players.get_mut(&human).unwrap().transform[9] = 0.0;
        world.update_player_boxes(&mut host);
        assert_eq!(world.road_net.edges[0].flags & 512, 0);
        world.players.get_mut(&human).unwrap().transform[9] = 95.0;
        world.update_player_boxes(&mut host);
        assert_ne!(world.road_net.edges[0].flags & 512, 0);
        assert_eq!(host.discovered_roads, vec![(0, 0)]);

        // Speeds/fares: hired driver moves 50m -> fare triggers dismissal + NO_MONEY_FOR_ADVANCE,
        // and human speed updates filter368/filter408/globals.d6a0.
        {
            let d = world.players.get_mut(&drv).unwrap();
            d.kind = 2;
            d.flags = 0x800;
            d.boss.id = Some(human);
            d.hired_rate = 0.0;
            d.d280 = 0.0;
            d.primary_vehicle = Some(DriverVehicle {
                vehicle_descr_idx: 0,
                ..DriverVehicle::default()
            });
            d.pos = PositionId {
                road: 0,
                node: -1,
                t: 0.5,
                segment: 0,
                object: 0,
                flags: 0,
                m_28: -1,
            };
        }
        world
            .players
            .get_mut(&human)
            .unwrap()
            .hired_drivers
            .push(crate::world::types::PlayerRef {
                id: Some(drv),
                name: None,
            });
        world.globals.last_speed_time = 0.0;
        world.globals.last_event_time = 1.0;
        world.calculate_player_speeds_and_fares(&mut host);
        assert!(world.players[&drv].boss.id.is_none());
        assert!(host.hud_messages.iter().any(|m| m == "No advance"));
        assert!(world.globals.d6a0 > 0.0);
    }

    #[test]
    fn anti_overlap_relaxation_and_random_free_position() {
        let (mut world, mut host) = make_junction_world();
        let human = world.add_player("human");
        let ai1 = world.add_player("ai1");
        let p_mid = PositionId {
            road: 0,
            node: -1,
            t: 0.5,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        world.players.get_mut(&human).unwrap().kind = 1;
        world.players.get_mut(&human).unwrap().flags = 1;
        world.set_player_position(human, p_mid, &mut host);

        world.players.get_mut(&ai1).unwrap().kind = 2;
        world.players.get_mut(&ai1).unwrap().flags = 0;
        world.set_player_position(ai1, p_mid, &mut host);
        world.player_replan_to_node(ai1, 2, &mut host);

        let rng_before = world.world_rng;
        let relaxed = world.get_noncontradictory_position(ai1, &mut host);
        assert_ne!(world.world_rng, rng_before);
        let p_old = world.road_net.point_of(p_mid, |_| {});
        let p_new = world.road_net.point_of(relaxed, |_| {});
        assert!(vec3_dist(p_old, p_new) >= 1.5);

        // reschedule_load_task invokes re_uncontradict and moves ai1 away from human.
        world
            .scheduler
            .register_default_tasks(10.0, 1.0, 610.0, &mut world.world_rng);
        assert!(world.reschedule_load_task(10.0, &mut host));
        let moved_pt = world.road_net.point_of(world.players[&ai1].pos, |_| {});
        assert!(vec3_dist(p_old, moved_pt) >= 1.5);

        // road_random_free_position succeeds on valid network and respects flag 0x60.
        let rpos = world.road_random_free_position(&mut host);
        assert!(!position_is_nowhere(rpos));
    }

    #[test]
    fn navigation_edge_cases_and_exact_turn_signs() {
        let (mut world, mut host) = make_junction_world();
        // Extend junction at node 1 with a 5th node (100, -100, 0) via edge 3 so node 1 has:
        // edge 0 (in, +X), edge 1 (out, +X straight), edge 2 (out, +Y left), edge 3 (out, -Y right).
        world
            .road_net
            .nodes
            .push(make_node(DVec3::new(100.0, -100.0, 0.0), 0, 0));
        world.node_meta.push(NodeMeta::default());
        let obj3 = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(100.0, 0.0, 0.0),
                DVec3::new(100.0, -100.0, 0.0),
            ]),
        );
        world.road_net.edges.push(RoadEdgeGeom {
            id: 3,
            from_node: 1,
            to_node: 4,
            objects: vec![obj3],
            ..RoadEdgeGeom::default()
        });
        world.road_net.nodes[1].edges_out.push(3);
        world.road_net.nodes[4].edges_in.push(3);
        world.road_net.finish_network();
        world.road_net.collect_room_edges();

        let human = world.add_player("human");
        let p_mid = PositionId {
            road: 0,
            node: -1,
            t: 0.5,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.flags = 1 | 0x2000;
            h.last_valid_pos = p_mid;
            h.transform[3] = 1.0; // forward +X
            h.transform[9] = 50.0;
        }
        world.set_player_position(human, p_mid, &mut host);

        // Exact distinct left (+Y -> d1=(0,1), d2=(1,0), cross=-1 -> 15) vs right (-Y -> cross=+1 -> 14) vs straight (16).
        world.player_replan_to_node(human, 3, &mut host);
        let turn_pos_y = world.navigator_turn(human, &mut host);
        world.player_replan_to_node(human, 4, &mut host);
        let turn_neg_y = world.navigator_turn(human, &mut host);
        world.player_replan_to_node(human, 2, &mut host);
        let turn_straight = world.navigator_turn(human, &mut host);
        assert_eq!(turn_pos_y, 15);
        assert_eq!(turn_neg_y, 14);
        assert_eq!(turn_straight, 16);

        // Marking side edges (2 and 3) with object flag 16 leaves plain == 2 -> suppresses sign (17).
        world.road_net.edges[2].objects[0].flags |= 16;
        world.road_net.edges[3].objects[0].flags |= 16;
        assert_eq!(world.navigator_turn(human, &mut host), 17);
        world.road_net.edges[2].objects[0].flags &= !16;
        world.road_net.edges[3].objects[0].flags &= !16;

        // #5: Huge nav_angle & huge dt must terminate cleanly without hanging or panicking.
        world.players.get_mut(&human).unwrap().nav_angle = 1e12;
        world.players.get_mut(&human).unwrap().nav_hysteresis = -1e12;
        let nav_sign = world.update_navigator(human, &mut host);
        assert!((1..=4).contains(&nav_sign));
        assert!(world.players[&human].nav_angle.is_finite());

        world.globals.last_speed_time = 0.0;
        world.globals.last_event_time = 1e12;
        world.calculate_player_speeds_and_fares(&mut host);
        world.globals.last_event_time = f64::NAN;
        world.calculate_player_speeds_and_fares(&mut host);

        // #6: set_player_position_limited with terminal hop (-1) must NOT match PositionId::nowhere()
        // against edge_id == -1; it falls back cleanly to set_player_position_all and projects onto edge 2.
        world.set_player_position(human, PositionId::at_node(0), &mut host);
        world.players.get_mut(&human).unwrap().hops = vec![
            crate::saveload::WaypointWire {
                node: 1,
                edge_id: 2,
                dir: 0,
            },
            crate::saveload::WaypointWire {
                node: 3,
                edge_id: -1,
                dir: 0,
            },
        ];
        world.set_player_position_limited(human, DVec3::new(100.0, 50.0, 0.0), &mut host);
        assert_eq!(world.players[&human].pos.road, 2);

        // #7: set_player_position_v, set_player_matrix_in_room_with, see_if_must_be_retraced,
        // go_to_town_smooth, and provide_noncontradictory_positions_with.
        world.road_net.rooms[0].objects.push((0, 0));
        world.players.get_mut(&human).unwrap().hops.clear();
        world.set_player_position_v(0, human, DVec3::new(50.0, 0.0, 0.0), &mut host);
        assert_eq!(world.players[&human].last_valid_pos.road, 0);

        world.set_player_position(human, p_mid, &mut host);
        let mut passed = Vec::new();
        let mut mat = [0.0f32; 12];
        mat[0] = 1.0;
        mat[4] = 1.0;
        mat[8] = 1.0;
        mat[9] = 150.0; // on edge 1 -> triggers road change from 0 to 1
        world.set_player_matrix_in_room_with(0, human, mat, &mut host, |_, pid, node, _, _| {
            passed.push((pid, node));
        });
        assert_eq!(passed, vec![(human, 1)]);

        // see_if_must_be_retraced replans a physics-controlled AI driver (kind != 1, flags & 1)
        // when its live transform strayed far (>50m) from its road pos and room projection.
        let ai = world.add_player("ai_smooth");
        world.players.get_mut(&ai).unwrap().kind = 2;
        world.players.get_mut(&ai).unwrap().flags = 1;
        world.set_player_position(ai, PositionId::at_node(0), &mut host);
        world.player_replan_to_node(ai, 2, &mut host);
        // Live transform at (200, 100, 0) is >50m from pos at node 4 (100, -100, 0) AND >50m from all room edges.
        world.players.get_mut(&ai).unwrap().transform[9] = 200.0;
        world.players.get_mut(&ai).unwrap().transform[10] = 100.0;
        world.players.get_mut(&ai).unwrap().pos = PositionId::at_node(4);
        world.see_if_must_be_retraced(0, ai, &mut host);
        // Replanned from node 4 -> node 2 (first hop starts at node 4 via edge 3).
        assert_eq!(world.players[&ai].hops.first().map(|h| h.node), Some(4));

        // go_to_town_smooth routes player away from start node to an eligible trucker node (flags & 1).
        world.road_net.nodes[2].flags = 1;
        world.players.get_mut(&ai).unwrap().flags = 0;
        world.set_player_position(ai, PositionId::at_node(0), &mut host);
        world.go_to_town_smooth(ai, PositionId::at_node(0), &mut host);
        assert!(!world.players[&ai].hops.is_empty());

        // provide_noncontradictory_positions_with pushes two overlapping AI players in the same road slot apart.
        let ai2 = world.add_player("ai_overlap");
        world.players.get_mut(&ai).unwrap().current_road_slot = 0;
        world.players.get_mut(&ai2).unwrap().kind = 2;
        world.players.get_mut(&ai2).unwrap().current_road_slot = 0;
        world.set_player_position(ai, p_mid, &mut host);
        world.set_player_position(ai2, p_mid, &mut host);
        world.player_replan_to_node(ai, 2, &mut host);
        world.player_replan_to_node(ai2, 2, &mut host);
        world.provide_noncontradictory_positions_with(&mut host, |_, _, _, _, _| {});
        let d_after = vec3_dist(
            world.road_net.point_of(world.players[&ai].pos, |_| {}),
            world.road_net.point_of(world.players[&ai2].pos, |_| {}),
        );
        assert!(d_after > 0.5);
    }

    #[test]
    fn junction_distinct_roads_do_not_push_apart_and_leader_limits_rail_advance() {
        let (mut world, mut host) = make_junction_world();

        // 1. Two rail-mode AI players near node 1 on DIFFERENT 100 m road edges (edge 0 vs edge 1)
        // sharing `current_road_slot == 0` and direction `0` within 20 m must NOT push apart.
        let p_road0 = world.add_player("junc_r0");
        let p_road1 = world.add_player("junc_r1");
        let pos_r0 = PositionId {
            road: 0,
            node: -1,
            t: 0.95,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        let pos_r1 = PositionId {
            road: 1,
            node: -1,
            t: 0.05,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        for (pid, pos) in [(p_road0, pos_r0), (p_road1, pos_r1)] {
            let pl = world.players.get_mut(&pid).unwrap();
            pl.kind = 2;
            pl.current_road_slot = 0;
            world.set_player_position(pid, pos, &mut host);
            world.player_replan_to_node(pid, 2, &mut host);
        }
        assert!(
            vec3_dist(
                world.players[&p_road0].live_pos(),
                world.players[&p_road1].live_pos()
            ) < 20.0
        );
        world.provide_noncontradictory_positions_with(&mut host, |_, _, _, _, _| {});
        assert!(
            (world.players[&p_road0].pos.t - 0.95).abs() < 1e-9,
            "junction car on road 0 must not be pushed backward by car on road 1"
        );
        assert!(
            (world.players[&p_road1].pos.t - 0.05).abs() < 1e-9,
            "junction car on road 1 must not be pushed by car on road 0"
        );

        // 2. Same-road leader ahead clamps follower advance to `dist - 20.0`, while a vehicle
        // behind or on an opposite direction does not clamp it.
        let follower = world.add_player("follower");
        let leader = world.add_player("leader");
        let oncoming = world.add_player("oncoming");
        let pos_f = PositionId {
            road: 0,
            node: -1,
            t: 0.30, // x = 30 m
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        let pos_l = PositionId {
            road: 0,
            node: -1,
            t: 0.53, // x = 53 m -> 23 m ahead, only 3 m room before 20 m spacing
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        let pos_opp = PositionId {
            road: 0,
            node: -1,
            t: 0.40, // x = 40 m -> 10 m ahead, opposite direction (`flags = 1`) -> ignored
            segment: 0,
            object: 0,
            flags: 1,
            m_28: -1,
        };
        for (pid, pos, dest) in [
            (follower, pos_f, 2),
            (leader, pos_l, 2),
            (oncoming, pos_opp, 0),
        ] {
            let pl = world.players.get_mut(&pid).unwrap();
            pl.kind = 2;
            pl.current_road_slot = 0;
            world.set_player_position(pid, pos, &mut host);
            world.player_replan_to_node(pid, dest, &mut host);
        }

        // Follower wanting 10 m is clamped to `23 - (20 + LEADER_STOP_MARGIN)`.
        let clamped = world.limit_advance_by_leader(follower, 10.0, &mut host);
        assert!(
            (clamped - (3.0 - LEADER_STOP_MARGIN)).abs() < 1e-6,
            "got {clamped}"
        );

        // Leader ahead of follower is NOT clamped by follower behind it (nor by oncoming).
        let free = world.limit_advance_by_leader(leader, 10.0, &mut host);
        assert!((free - 10.0).abs() < 1e-6, "got {free}");

        // Physics-driven leader (`flags & 1 != 0`) uses its live `transform` (`cab_pos`):
        // place leader's cab 18 m ahead -> follower clamps to 0.0 (never reverses).
        {
            let lpl = world.players.get_mut(&leader).unwrap();
            lpl.flags |= 1;
            lpl.transform[9] = 48.0;
            lpl.transform[10] = 0.0;
            lpl.transform[11] = 0.0;
        }
        let stopped = world.limit_advance_by_leader(follower, 10.0, &mut host);
        assert_eq!(stopped, 0.0);

        // 3. Reversed-direction (`flags = 1`) lane: road_net.tangent flips sign so a leader at
        // smaller `t` (`t = 0.25`) ahead of a reversed follower (`t = 0.48`) clamps advance cleanly.
        let rev_follower = world.add_player("rev_follower");
        let rev_leader = world.add_player("rev_leader");
        let pos_rf = PositionId {
            road: 0,
            node: -1,
            t: 0.48,
            segment: 0,
            object: 0,
            flags: 1,
            m_28: -1,
        };
        let pos_rl = PositionId {
            road: 0,
            node: -1,
            t: 0.25, // 23 m ahead in reversed (-X) travel direction
            segment: 0,
            object: 0,
            flags: 1,
            m_28: -1,
        };
        for (pid, pos) in [(rev_follower, pos_rf), (rev_leader, pos_rl)] {
            let pl = world.players.get_mut(&pid).unwrap();
            pl.kind = 2;
            pl.current_road_slot = 1;
            world.set_player_position(pid, pos, &mut host);
            world.player_replan_to_node(pid, 0, &mut host);
        }
        let rev_clamped = world.limit_advance_by_leader(rev_follower, 10.0, &mut host);
        assert!(
            (rev_clamped - (3.0 - LEADER_STOP_MARGIN)).abs() < 1e-6,
            "reversed lane must clamp to ~2.999 m, got {rev_clamped}"
        );
        let rev_free = world.limit_advance_by_leader(rev_leader, 10.0, &mut host);
        assert!(
            (rev_free - 10.0).abs() < 1e-6,
            "reversed leader must not be clamped by follower behind it, got {rev_free}"
        );

        // 4. Multi-tick `process_move` + `provide_noncontradictory_positions_with` on a diagonal
        // world-coordinate road: follower stops smoothly behind a stopped leader and NEVER
        // oscillates backward (`pos.t` is monotonically non-decreasing, gap >= 20.0 m).
        let mut diag_world = AiWorld::new();
        let mut diag_host = NullAiHost::new();
        diag_world.road_net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(1017.0, 2031.0, 0.0),
            edges_out: vec![0],
            ..RoadNodeGeom::default()
        });
        diag_world.road_net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(1120.0, 2106.0, 0.0),
            edges_in: vec![0],
            ..RoadNodeGeom::default()
        });
        let diag_obj = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(1017.0, 2031.0, 0.0),
                DVec3::new(1120.0, 2106.0, 0.0),
            ]),
        );
        diag_world.road_net.edges.push(RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 1,
            objects: vec![diag_obj],
            ..RoadEdgeGeom::default()
        });
        diag_world.road_net.finish_network();
        diag_world.road_net.collect_room_edges();

        let d_leader = diag_world.add_player("diag_leader");
        let d_follower = diag_world.add_player("diag_follower");
        let d_pos_l = PositionId {
            road: 0,
            node: -1,
            t: 0.70,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        let d_pos_f = PositionId {
            road: 0,
            node: -1,
            t: 0.40,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        for (pid, pos) in [(d_leader, d_pos_l), (d_follower, d_pos_f)] {
            let pl = diag_world.players.get_mut(&pid).unwrap();
            pl.kind = 2;
            pl.current_road_slot = 0;
            pl.target_speed = 20.0;
            diag_world.set_player_position(pid, pos, &mut diag_host);
            diag_world.player_replan_to_node(pid, 1, &mut diag_host);
        }
        // Leader is stopped in lane (`flags = 0`, stationary on the road ahead of follower).
        let mut prev_t = diag_world.players[&d_follower].pos.t;
        for tick in 1..=20 {
            let t_prev = f64::from(tick - 1) * 0.5;
            let t_now = f64::from(tick) * 0.5;
            diag_world.globals.last_speed_time = t_prev;
            diag_world.globals.last_event_time = t_now;
            diag_host.game_time = t_now;
            diag_world.process_move(d_follower, &mut diag_host);
            diag_world.provide_noncontradictory_positions_with(&mut diag_host, |_, _, _, _, _| {});
            let cur_t = diag_world.players[&d_follower].pos.t;
            let gap = vec3_dist(
                diag_world.players[&d_follower].live_pos(),
                diag_world.players[&d_leader].live_pos(),
            );
            assert!(
                cur_t >= prev_t - 1e-12,
                "tick {tick}: follower reversed from t={prev_t} to t={cur_t} (gap={gap})"
            );
            assert!(
                gap >= PUSH_RELAX_RANGE,
                "tick {tick}: follower penetrated 20m zone (gap={gap})"
            );
            prev_t = cur_t;
        }
        assert!(
            prev_t > 0.40,
            "follower must actually advance up to the 20m queue point behind leader"
        );
    }
}
