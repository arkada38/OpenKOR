//! Pure-Rust node-pass triggers, law/bribe/mafia/chase handling, ambushes, obstacles,
//! presents & stray semitrailers, races, cheat codes, and multiplayer wire sync (`991`/`992`/`994`)
//! on [`AiWorld`].
//!
//! Mirrors `src/ai/ai_world.cpp`, `src/ai/ai_drivers.cpp`, and `src/ai/ai_traffic.cpp`
//! strictly without `unsafe`, `std::fs`, `HashMap`/`HashSet` iteration-order
//! dependence, or C++ memory layouts.

use openkor_formats::cp1251::decode_cp1251;
use openkor_math::{DVec3, safe_sqrt};
use openkor_road::{DEFAULT_NODE_SNAP_EPSILON, PositionId, ROUTE_UNKNOWN, position_cost};

use crate::host::{AiDiagnostic, AiHost};
use crate::ids::PlayerId;
use crate::net::{
    NET_PROTOCOL_VERSION, NetDiagnostic, NetMessageKind, apply_foreign_flag, classify_net_message,
    is_compatible_net_version, should_finish_racing_on_sync, should_retire_on_join,
};
use crate::orders::{
    ORDER_KIND_STANDARD, OrderPricingConfig, OrderRecord, order_margin, order_pay, order_value,
};
use crate::saveload::{
    NblkChunk, PlayerBody, PlayerChunk, PlayerXWire, PlydSubchunk, read_player_name,
};
use crate::world::AiWorld;
use crate::world::actors::new_driver_vehicle;
use crate::world::economy::{
    SYNTHETIC_GRAPH_MAX_RETRIES, format_c_f64, pick_random, player_order_to_record,
    record_to_player_order, rng_next_raw, vec3_dist,
};
use crate::world::loaders::{NetworkRouteAdapter, emit_spatial_diag, weighted_pick};
use crate::world::tasks::{ScheduledTask, TaskKind};
use crate::world::types::{
    AmbushKind, DriverSex, NodeEventKind, OrderInfo, OrderTemplateNode, PlayerLawState, PlayerRef,
    Present, PresentDataInfo, TrashboxKind,
};
use crate::{eq_or_unordered, ge_or_unordered, le_or_unordered, lt_or_unordered};

/// Retail `Ai_OnNodePass` node-event message cooldown (`g_64b698 = 8.0`).
const NODE_EVENT_COOLDOWN: f64 = 8.0;

/// Retail `Ai_OfferBribe` fine increments for refused police bribes (`g_bribeFine66c770/778/780`).
const BRIBE_FINE_LAW: f64 = 200.0;
const BRIBE_FINE_MAFIA: f64 = 500.0;
const BRIBE_FINE_COMPETITOR: f64 = 300.0;

/// Retail `Ai_OfferBribe` mafia bribe acceptance probability (`g_bribeChance66c788 = 0.7`).
const MAFIA_BRIBE_CHANCE: f64 = 0.7;

/// Retail `Ai_UpdateChasedCars` catch radius (`g_uc66c798 = 30.0`).
const CHASE_CATCH_DISTANCE: f64 = 30.0;

/// Retail `Ambush_AheadOfHuman` / `Ambush_FarFromHuman` distance window (`250..=600` m).
const AMBUSH_MIN_AHEAD_DIST: f64 = 250.0;
const AMBUSH_MAX_DIST: f64 = 600.0;

/// Retail `AI_SwitchToRandom` / `AI_FarFrom500` obstacle clearance (`500.0` m).
const OBSTACLE_MIN_DIST: f64 = 500.0;

/// Retail `Ai_HumanRaceTick` day limit (`g_dayLength66c698 = 1800.0`).
const RACE_DAY_LIMIT: f64 = 1800.0;

/// Retail `Ai_FillStartGrid` race start constants.
const START_GRID_CAMERA_MIN_DIST: f64 = 700.0;
const START_GRID_RESET_DELAY: f64 = 300.0;
const START_GRID_MAX_WAIT: f64 = 3660.0;

/// Retail `Ai_CheatCode(3)` cash grant (`g_64b950 = 50000.0`).
const CHEAT_CASH_GRANT: f64 = 50_000.0;

/// Retail `Spot_WeightOf` decay base (`g_64b700 = 0.75`).
const SPOT_WEIGHT_DECAY: f64 = 0.75;

/// Retail `Ai_LoadPresent` / `Ai_GetPresentData` trailer duration multiplier (`1.3`).
const TRAILER_DURATION_FACTOR: f64 = 1.3;

/// Computes retail 4x3 orientation matrix from `(point, dir)` (`Ai_OrientationFrom`).
fn orientation_from_point_dir(point: DVec3, dir: DVec3) -> [f64; 12] {
    let mut f = dir;
    let f_len = safe_sqrt((f.y * f.y + f.z * f.z) + f.x * f.x);
    if f_len > 0.0 {
        let inv = 1.0 / f_len;
        f = DVec3::new(inv * f.x, f.y * inv, f.z * inv);
    }
    let up0 = DVec3::new(0.0, 0.0, 1.0);
    // side = f x up0
    let mut side = DVec3::new(
        f.y * up0.z - f.z * up0.y,
        f.z * up0.x - f.x * up0.z,
        f.x * up0.y - f.y * up0.x,
    );
    // up = side x f
    let mut up = DVec3::new(
        side.y * f.z - side.z * f.y,
        side.z * f.x - side.x * f.z,
        side.x * f.y - side.y * f.x,
    );
    let up_len = safe_sqrt((up.y * up.y + up.z * up.z) + up.x * up.x);
    if up_len > 0.0 {
        let inv2 = 1.0 / up_len;
        up = DVec3::new(inv2 * up.x, up.y * inv2, up.z * inv2);
    }
    let side_len = safe_sqrt((side.x * side.x + side.y * side.y) + side.z * side.z);
    if side_len > 0.0 {
        let inv3 = 1.0 / side_len;
        side = DVec3::new(inv3 * side.x, side.y * inv3, side.z * inv3);
    }
    [
        side.x, side.y, side.z, f.x, f.y, f.z, up.x, up.y, up.z, point.x, point.y, point.z,
    ]
}

fn mat_f64_to_f32(m: &[f64; 12]) -> [f32; 12] {
    core::array::from_fn(|i| m[i] as f32)
}

fn reset_law_police(law: &mut PlayerLawState) {
    law.tail.b0 = 0;
    law.cglt0.i8 = 0;
    law.cglt0.d0 = 0.0;
    law.tail.d40 = 0.0;
    law.tail.d48 = 0.0;
    law.tail.d56 = 0.0;
    law.tail.b64 = 0;
}

fn reset_law_mafia(law: &mut PlayerLawState) {
    law.tail.b1 = 0;
    law.cglt1.i8 = 0;
    law.cglt1.d0 = 0.0;
}

fn law_count_set(law: &PlayerLawState) -> i32 {
    let mut n = i32::from(law.tail.b0 != 0);
    if law.cglt0.d0 > 0.0 {
        n += 1;
    }
    if law.tail.d40 > 0.0 {
        n += 1;
    }
    if law.tail.d48 > 0.0 {
        n += 1;
    }
    if law.tail.d56 > 0.0 {
        n += 1;
    }
    if law.tail.b64 != 0 {
        n += 1;
    }
    n
}

fn law_has_any_police_offense(law: &PlayerLawState) -> bool {
    law.cglt0.d0 > 0.0
        || law.tail.b0 != 0
        || law.tail.d40 > 0.0
        || law.tail.d48 > 0.0
        || law.tail.d56 > 0.0
        || law.tail.b64 != 0
}

fn law_has_any_mafia_offense(law: &PlayerLawState) -> bool {
    law.cglt1.d0 > 0.0 || law.tail.b1 != 0
}

impl AiWorld {
    // -----------------------------------------------------------------------
    // Node-pass trigger & direct navigation wrappers

    /// Handles a player passing road node `node` traveling in direction `dir`
    /// (`Ai_OnNodePass`).
    pub fn on_node_pass(
        &mut self,
        player_id: PlayerId,
        node: i32,
        dir: DVec3,
        host: &mut dyn AiHost,
    ) {
        if node < 0 || (node as usize) >= self.node_meta.len() {
            return;
        }
        let event_is_border = self.node_meta[node as usize]
            .event
            .as_ref()
            .is_some_and(|e| e.kind == NodeEventKind::StateBorder);
        if event_is_border {
            self.end_help_calls(player_id, host);
        }

        let is_kind1 = self.players.get(&player_id).is_some_and(|p| p.kind == 1);
        if is_kind1 {
            if self.globals.scenario == 0 {
                let (police_wanted, mafia_wanted) =
                    self.players.get(&player_id).map_or((false, false), |p| {
                        (
                            law_has_any_police_offense(&p.law),
                            law_has_any_mafia_offense(&p.law),
                        )
                    });
                if police_wanted {
                    self.call_helpers(player_id, host);
                }
                if mafia_wanted {
                    self.call_mafia(player_id, host);
                }
            }
            let now = self.globals.last_event_time;
            let sign_msg = if let Some(ev) = self.node_meta[node as usize].event.as_mut() {
                if ev.kind != NodeEventKind::StateBorder {
                    let dot = ev.dir_vec.z * dir.z + ev.dir_vec.y * dir.y + ev.dir_vec.x * dir.x;
                    if dot > 0.0 {
                        let dt = (ev.last_trigger_time - now).abs();
                        if dt > NODE_EVENT_COOLDOWN {
                            ev.last_trigger_time = now;
                            Some(ev.name.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(msg) = sign_msg {
                host.on_hud_message(&msg);
            }
            if self.globals.scenario == 0 {
                let pids: Vec<PlayerId> = self.players.keys().copied().collect();
                for pid in pids {
                    self.retrace_competitor_regular(pid, host);
                }
            }
        }

        let node_name = self.node_meta[node as usize].name.clone();
        let Some((state, kind, cp_count)) = self
            .players
            .get(&player_id)
            .map(|p| (p.state, p.kind, p.dw716 as i32))
        else {
            return;
        };
        if (self.globals.scenario == 0 || self.globals.scenario == 1)
            && state == 5
            && kind != 1
            && cp_count >= 9
        {
            let finish_name = format!("finish{}_all", self.globals.start_key);
            if node_name == finish_name {
                self.finish_racing_player(player_id, host);
            }
        }
        if self.globals.scenario == 2 && state == 5 {
            if node_name.starts_with("fline1") {
                if kind != 1 {
                    self.finish_racing_player(player_id, host);
                }
            } else if node_name.starts_with("check1")
                && kind != 1
                && let Some(pl) = self.players.get_mut(&player_id)
            {
                pl.dw716 = 1;
            }
        }
        if let Some(pl) = self.players.get(&player_id)
            && pl.is_local_human()
            && (node as usize) < self.road_net.nodes.len()
            && !self.road_net.nodes.is_empty()
        {
            // Deviation DEV-054: presentation-only Almazny route signal (`safe_sqrt`).
            let a = self.road_net.nodes[0].pos;
            let b = self.road_net.nodes[node as usize].pos;
            let d = b - a;
            let dist_to_almazny = openkor_math::safe_sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
            let active_orders = pl.active_orders().map_or(0, |o| o.len());
            host.on_achievement_signal(crate::host::AiAchievementSignal::NodePassed {
                node,
                dist_to_almazny,
                active_orders,
            });
        }
    }

    /// Advances `pos` along `player_id`'s route, invoking [`Self::on_node_pass`] when `send_message`
    /// is true (`Ai_AdvancePlayerPosition_Impl`).
    pub fn advance_player_position(
        &mut self,
        player_id: PlayerId,
        pos: PositionId,
        offset: &mut f64,
        send_message: bool,
        host: &mut dyn AiHost,
    ) -> PositionId {
        self.advance_player_position_with(
            player_id,
            pos,
            offset,
            send_message,
            host,
            Self::on_node_pass,
        )
    }

    /// Projects `v` onto `player_id`'s route (limited or full), firing [`Self::on_node_pass`]
    /// on road transitions (`Ai_SetPlayerPositionTo`).
    pub fn set_player_position_to(
        &mut self,
        player_id: PlayerId,
        v: DVec3,
        limited: bool,
        host: &mut dyn AiHost,
    ) {
        self.set_player_position_to_with(player_id, v, limited, host, Self::on_node_pass);
    }

    /// Projects `v` inside `room_id` onto `player_id`'s route, firing [`Self::on_node_pass`]
    /// (`Ai_SetPlayerPositionRoomLimited`).
    pub fn set_player_position_in_room(
        &mut self,
        room_id: i32,
        player_id: PlayerId,
        v: DVec3,
        limited: bool,
        host: &mut dyn AiHost,
    ) {
        self.set_player_position_in_room_with(
            room_id,
            player_id,
            v,
            limited,
            host,
            Self::on_node_pass,
        );
    }

    /// Applies a 4x3 world transform to `player_id`, firing [`Self::on_node_pass`]
    /// (`Ai_SetPlayerMatrix`).
    pub fn set_player_matrix(
        &mut self,
        player_id: PlayerId,
        mat: &[f32; 12],
        host: &mut dyn AiHost,
    ) {
        self.set_player_matrix_with(player_id, *mat, host, Self::on_node_pass);
    }

    /// Applies a 4x3 world transform in `room_id` to `player_id`, firing [`Self::on_node_pass`]
    /// (`Ai_SetPlayerMatrixRoom`).
    pub fn set_player_matrix_in_room(
        &mut self,
        room_id: i32,
        player_id: PlayerId,
        mat: &[f32; 12],
        host: &mut dyn AiHost,
    ) {
        self.set_player_matrix_in_room_with(room_id, player_id, *mat, host, Self::on_node_pass);
    }

    /// Repels overlapping players along their road tangents, firing [`Self::on_node_pass`]
    /// (`Ai_ProvideNoncontradictoryPositions`).
    pub fn provide_noncontradictory_positions(&mut self, host: &mut dyn AiHost) {
        self.provide_noncontradictory_positions_with(host, Self::on_node_pass);
    }

    // -----------------------------------------------------------------------
    // Law, bribes, helpers, mafia, and chase handling

    /// Formats traffic-violation text for `law.cglt0.i8` (`Fine_ViolationText`).
    ///
    /// Deviation DEV-019: retail overwrote the buffer via
    /// `strcpy` on each bit and omitted `"\n"` on `VIOLATION_NEGLIGENCE`. Accumulate all active
    /// flags in ascending bit order, each terminated with `"\n"`.
    pub fn fine_violation_text(&self, law_flags: i32, host: &mut dyn AiHost) -> String {
        let mut out = String::new();
        for &(bit, key) in &[
            (1, "VIOLATION_WRONG_SIDE"),
            (2, "VIOLATION_REVERSE_GEAR"),
            (4, "VIOLATION_ILLEGAL_PARKING"),
            (8, "VIOLATION_CROSSING_FULL_LINE"),
            (16, "VIOLATION_CHANGING_LANE"),
            (32, "VIOLATION_NEGLIGENCE"),
        ] {
            if (law_flags & bit) != 0 {
                out.push_str(self.message_text(key, host));
                out.push('\n');
            }
        }
        out
    }

    /// Settles all outstanding traffic/cargo/bribery/stolen-vehicle fines for `player_id`, emits
    /// banners (`9..=15`), seizes illegal cargo, and clears police pursuit (`Ai_CleanBeforeLaw`).
    pub fn clean_before_law(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        if !self.check_player_id(player_id, 12684, host) {
            return 0;
        }
        let law = self.players[&player_id].law;
        let count = law_count_set(&law);
        if count == 0 {
            return 0;
        }
        let mut fine_text = String::new();
        let mut total = 0.0;

        let mut append_line = |world: &Self, id: &str, amount: f64, h: &mut dyn AiHost| {
            let fmt = world.message_text(id, h);
            fine_text.push_str(&format_c_f64(fmt, amount));
            fine_text.push('\n');
        };

        if law.tail.b0 != 0 {
            let x = self.player_orders_value(player_id, host);
            total = x;
            if count == 1 {
                self.add_to_banner(total);
                self.flush_event_banner(9, "", host);
            } else {
                append_line(self, "FINE_IM", x, host);
            }
        }
        if law.cglt0.d0 > 0.0 {
            let x = law.cglt0.d0;
            total += x;
            if count == 1 {
                self.add_to_banner(total);
                let vtext = self.fine_violation_text(law.cglt0.i8, host);
                self.flush_event_banner(14, &vtext, host);
            } else {
                append_line(self, "FINE_ACCIDENT", x, host);
            }
        }
        if law.tail.d40 > 0.0 {
            let x = law.tail.d40;
            total += x;
            if count == 1 {
                self.add_to_banner(total);
                self.flush_event_banner(10, "", host);
            } else {
                append_line(self, "FINE_SPEEDING", x, host);
            }
        }
        if law.tail.d48 > 0.0 {
            let x = law.tail.d48;
            total += x;
            if count == 1 {
                self.add_to_banner(total);
                self.flush_event_banner(12, "", host);
            } else {
                append_line(self, "FINE_RED_LIGHT", x, host);
            }
        }
        if law.tail.d56 > 0.0 {
            let x = law.tail.d56;
            total += x;
            if count == 1 {
                self.add_to_banner(total);
                self.flush_event_banner(11, "", host);
            } else {
                append_line(self, "FINE_BRIBERY", x, host);
            }
        }
        if law.tail.b64 != 0 {
            let mut x = 0.0;
            if let Some(pl) = self.players.get_mut(&player_id)
                && let Some(veh) = pl.primary_vehicle.as_mut()
                && veh.vehicle_descr_idx >= 0
                && let Some(vd) = self.vehicles.get(veh.vehicle_descr_idx as usize)
            {
                x = vd.weight_param * 0.8;
                veh.flags40 &= !2u32;
                total += x;
            }
            if count == 1 {
                self.add_to_banner(total);
                self.flush_event_banner(13, "", host);
            } else {
                append_line(self, "FINE_STOLEN", x, host);
            }
        }
        if count > 1 {
            self.add_to_banner(total);
            self.flush_event_banner(15, &fine_text, host);
        }
        if !eq_or_unordered(total, 0.0)
            && let Some(pl) = self.players.get_mut(&player_id)
        {
            pl.money -= total;
        }
        self.cancel_illegal_orders(player_id, host);
        if let Some(pl) = self.players.get_mut(&player_id) {
            reset_law_police(&mut pl.law);
        }
        self.ambush_lights_off_of_kind(AmbushKind::Police, host);
        self.player_check_goods(player_id);
        self.players_forget(player_id);
        self.player_check_town_aa(player_id, host);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.refresh_flags();
        }
        self.player_check_bankrupt(player_id);
        0
    }

    /// Offers a bribe from `giver` to `taker` (`Ai_OfferBribe`).
    ///
    /// Returns `0` (accepted), `1` (sum refused / not possible per `query_bribe_sum`), `2` (refused
    /// by honest police with 2 s delayed `TaskKind::Bribe`, or refused by female/listed civilian),
    /// or `4` (mafia took money and failed the 70% roll).
    pub fn offer_bribe(
        &mut self,
        giver: PlayerId,
        taker: PlayerId,
        flags: u32,
        host: &mut dyn AiHost,
    ) -> i32 {
        let g_ok = self.check_player_id(giver, 13092, host);
        let t_ok = self.check_player_id(taker, 13093, host);
        if !g_ok || !t_ok {
            return 2;
        }
        let (code, sum) = self.query_bribe_sum(giver, taker, flags, host);
        if code == 1 {
            return 1;
        }
        let taker_listed = self.player_update_flags_get(taker);
        let taker_kind = self.players[&taker].kind;
        match taker_kind {
            5 => {
                if self.player_has_place_flag1(taker) {
                    if let Some(pl) = self.players.get_mut(&giver) {
                        pl.money -= sum;
                    }
                    self.player_check_bankrupt(giver);
                    if (flags & 1) != 0 {
                        if let Some(pl) = self.players.get_mut(&giver) {
                            reset_law_police(&mut pl.law);
                            pl.refresh_flags();
                            pl.flags |= 0x800000;
                        }
                        self.ambush_lights_off_of_kind(AmbushKind::Police, host);
                    }
                    if (flags & 2) != 0
                        && let Some(pl) = self.players.get_mut(&giver)
                    {
                        reset_law_mafia(&mut pl.law);
                        pl.refresh_flags();
                        pl.flags |= 0x100000;
                    }
                    if (flags & 4) != 0
                        && let Some(target) = self.last_of_sorted()
                    {
                        self.call_helpers(target, host);
                    }
                    0
                } else {
                    let mut x = 0.0;
                    if (flags & 1) != 0 {
                        x = BRIBE_FINE_LAW;
                    }
                    if (flags & 2) != 0 {
                        x += BRIBE_FINE_MAFIA;
                    }
                    if (flags & 4) != 0 {
                        x += BRIBE_FINE_COMPETITOR;
                    }
                    if let Some(pl) = self.players.get_mut(&giver) {
                        pl.law.tail.d56 += x;
                    }
                    let due = self.globals.last_event_time + 2.0;
                    self.scheduler.push(ScheduledTask::one_shot(
                        TaskKind::Bribe { player: giver },
                        due,
                    ));
                    2
                }
            }
            6 => {
                if let Some(pl) = self.players.get_mut(&giver) {
                    pl.money -= sum;
                }
                self.player_check_bankrupt(giver);
                let r = self.world_rng.next_mod(1_000_000).unwrap_or(0);
                if le_or_unordered(MAFIA_BRIBE_CHANCE * 1_000_000.0, f64::from(r)) {
                    return 4;
                }
                if (flags & 8) != 0
                    && let Some(pl) = self.players.get_mut(&giver)
                {
                    pl.flags |= 0x100000;
                }
                if (flags & 4) != 0
                    && let Some(target) = self.last_of_sorted()
                {
                    self.call_mafia(target, host);
                }
                if (flags & 8) != 0 && self.players.get(&giver).is_some_and(|p| p.is_local_human())
                {
                    // Deviation DEV-054: Mafia protection bribe achievement signal.
                    host.on_achievement_signal(
                        crate::host::AiAchievementSignal::MafiaProtectionPaid,
                    );
                }
                0
            }
            2 => {
                if let Some(pl) = self.players.get_mut(&giver) {
                    pl.money -= sum;
                }
                self.player_check_bankrupt(giver);
                if (flags & 32) != 0
                    && let Some(pl) = self.players.get_mut(&taker)
                {
                    pl.flags |= 0x100_0000;
                }
                if (flags & 16) != 0 {
                    self.drop_orders_forfeit(taker, host);
                    if taker_listed {
                        self.globals.i15c -= 1;
                        self.player_leave(taker, 0);
                    }
                }
                0
            }
            7..=9 => {
                if (flags & 64) == 0 {
                    return 0;
                }
                let is_female = self
                    .players
                    .get(&taker)
                    .and_then(|p| usize::try_from(p.place_id).ok())
                    .and_then(|idx| self.names.get(idx))
                    .is_some_and(|n| n.sex == DriverSex::Female);
                if is_female || self.player_update_flags_get(taker) {
                    2
                } else {
                    0
                }
            }
            _ => 2,
        }
    }

    fn route_open(&self, player_id: PlayerId) -> bool {
        let Some(pl) = self.players.get(&player_id) else {
            return true;
        };
        for h in &pl.hops {
            if h.node >= 0
                && let Some(meta) = self.node_meta.get(h.node as usize)
                && meta
                    .event
                    .as_ref()
                    .is_some_and(|e| e.kind == NodeEventKind::StateBorder)
            {
                return false;
            }
        }
        true
    }

    fn sort_by_road_distance(&self, list: &mut [PlayerId], target: DVec3, host: &mut dyn AiHost) {
        let mut keys: Vec<(PlayerId, f64)> = list
            .iter()
            .map(|&pid| {
                let pos = self.players[&pid].pos;
                let pt = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
                (pid, vec3_dist(target, pt))
            })
            .collect();
        keys.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (dst, (pid, _)) in list.iter_mut().zip(keys) {
            *dst = pid;
        }
    }

    /// Dispatches up to two closest free police players (kind 5) toward `player_id`
    /// (`Ai_CallHelpers`).
    pub fn call_helpers(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some((state, target_pos)) = self.players.get(&player_id).map(|p| (p.state, p.pos))
        else {
            return;
        };
        if state == 5 {
            return;
        }
        let mut candidates: Vec<PlayerId> = self
            .players
            .iter()
            .filter(|(_, p)| p.kind == 5 && (p.flags & 4) == 0 && (p.flags & 0x80000) == 0)
            .map(|(&pid, _)| pid)
            .collect();
        let at = self
            .road_net
            .point_of(target_pos, |d| emit_spatial_diag(host, d));
        self.sort_by_road_distance(&mut candidates, at, host);
        let mut sent = 0;
        for (i, h_id) in candidates.into_iter().enumerate() {
            if i >= 2 {
                break;
            }
            if sent < 2 {
                self.player_go_to(h_id, target_pos, 2, host);
                if self.route_open(h_id) {
                    sent += 1;
                    if let Some(pl) = self.players.get_mut(&h_id) {
                        pl.chased_player = Some(player_id);
                    }
                } else {
                    let node = self.player_node(h_id, host);
                    self.go_to_node(h_id, node, host);
                }
            } else if let Some(pl) = self.players.get_mut(&h_id)
                && pl.chased_player == Some(player_id)
            {
                pl.chased_player = None;
            }
        }
    }

    /// Dispatches up to two closest free mafia players (kind 6) toward `player_id`
    /// (`Ai_CallMafia`).
    pub fn call_mafia(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some((state, target_pos)) = self.players.get(&player_id).map(|p| (p.state, p.pos))
        else {
            return;
        };
        if state == 5 {
            return;
        }
        let mut candidates: Vec<PlayerId> = self
            .players
            .iter()
            .filter(|(_, p)| p.kind == 6 && (p.flags & 4) == 0 && (p.flags & 0x80000) == 0)
            .map(|(&pid, _)| pid)
            .collect();
        let at = self
            .road_net
            .point_of(target_pos, |d| emit_spatial_diag(host, d));
        self.sort_by_road_distance(&mut candidates, at, host);
        for h_id in candidates.into_iter().take(2) {
            self.player_go_to(h_id, target_pos, 2, host);
            if let Some(pl) = self.players.get_mut(&h_id) {
                pl.chased_player = Some(player_id);
            }
        }
    }

    /// Clears traffic violations at a state border, releases pursuing police (setting a 120 s
    /// driver deadline for nearby police), and fires event `18` (`Ai_EndHelpCalls`).
    pub fn end_help_calls(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if self.globals.scenario != 0 {
            return;
        }
        let clear_pursuit = if let Some(pl) = self.players.get_mut(&player_id) {
            pl.law.tail.d48 = 0.0;
            pl.law.cglt0.i8 = 0;
            pl.law.cglt0.d0 = 0.0;
            pl.law.tail.d56 = 0.0;
            pl.law.tail.d40 = 0.0;
            pl.refresh_flags();
            !law_has_any_police_offense(&pl.law)
        } else {
            return;
        };
        if clear_pursuit {
            let pids: Vec<PlayerId> = self.players.keys().copied().collect();
            for pid in pids {
                let near = if let Some(pl) = self.players.get_mut(&pid)
                    && pl.kind == 5
                    && pl.chased_player == Some(player_id)
                {
                    pl.chased_player = None;
                    vec3_dist(pl.live_pos(), self.camera_pos) < 300.0
                } else {
                    false
                };
                if near {
                    self.driver_set_deadline(pid, 120.0, host);
                }
            }
        }
        let _ = self.ai_player_event(player_id, 18, 0, host);
    }

    /// Clears `chased_player` on all police players (kind 5) chasing `player_id` (`Players_Forget`).
    pub fn players_forget(&mut self, player_id: PlayerId) {
        for pl in self.players.values_mut() {
            if pl.kind == 5 && pl.chased_player == Some(player_id) {
                pl.chased_player = None;
            }
        }
    }

    /// Clears `chased_player` on all mafia players (kind 6) chasing `player_id`
    /// (`Ai_ClearPlayerFromMafia`).
    pub fn clear_player_from_mafia(&mut self, player_id: PlayerId) {
        for pl in self.players.values_mut() {
            if pl.kind == 6 && pl.chased_player == Some(player_id) {
                pl.chased_player = None;
            }
        }
    }

    /// Clears both mafia and police pursuit of `player_id` (`Ai_ClearPlayerFromTail`).
    pub fn clear_player_from_tail(&mut self, player_id: PlayerId) {
        self.clear_player_from_mafia(player_id);
        self.players_forget(player_id);
    }

    /// Resolves a mafia attack on `player_id`: seizes cargo + queues `TaskKind::Forfeit` at tail
    /// (8 s) if cargo value exceeds debt, else deducts debt with event banner `20`; clears debt
    /// (`Ai_MafiaAttack`).
    pub fn mafia_attack(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        if !self.check_player_id(player_id, 18054, host) {
            return 0;
        }
        self.ambush_lights_off_of_kind(AmbushKind::Mafia, host);
        let fine = self.players[&player_id].law.cglt1.d0;
        let mut sum = 0.0;
        for o in self.player_orders_checked(player_id, host) {
            if let Some(m) = self.merchandise.get(o.cargo_id as usize) {
                sum += order_value(m.max_price, o.quantity, o.remaining_fraction);
            }
        }
        if sum > fine {
            self.drop_orders(player_id, host);
            self.flush_event_banner(21, "", host);
            let due = self.globals.last_event_time + 8.0;
            self.scheduler
                .push(ScheduledTask::one_shot(TaskKind::forfeit(sum), due));
        } else {
            self.add_to_banner(fine);
            self.flush_event_banner(20, "", host);
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.money -= fine;
            }
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.law.cglt1.i8 = 0;
            pl.law.cglt1.d0 = 0.0;
            pl.refresh_flags();
        }
        self.player_check_bankrupt(player_id);
        self.clear_player_from_mafia(player_id);
        0
    }

    /// Periodic task `updateChasedCars`: updates police/mafia pursuit of non-human targets,
    /// catching targets closer than `30` m (`Ai_UpdateChasedCars`).
    pub fn update_chased_cars(&mut self, host: &mut dyn AiHost) {
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let Some((kind, tgt_id, chaser_pos)) = self
                .players
                .get(&pid)
                .map(|p| (p.kind, p.chased_player, p.live_pos()))
            else {
                continue;
            };
            if kind != 5 && kind != 6 {
                continue;
            }
            let Some(tgt_id) = tgt_id else {
                continue;
            };
            let Some((tgt_kind, tgt_live_pos, tgt_road_pos)) = self
                .players
                .get(&tgt_id)
                .map(|t| (t.kind, t.live_pos(), t.pos))
            else {
                continue;
            };
            if tgt_kind == 1 {
                continue;
            }
            let dist = vec3_dist(chaser_pos, tgt_live_pos);
            if ge_or_unordered(dist, CHASE_CATCH_DISTANCE) {
                self.player_go_to(pid, tgt_road_pos, 2, host);
                continue;
            }
            self.player_set_deadline(pid, 5.0, host);
            self.player_set_deadline(tgt_id, 5.0, host);
            self.drop_orders(tgt_id, host);
            if kind == 6 {
                self.clear_player_from_mafia(tgt_id);
            } else {
                self.players_forget(tgt_id);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Ambushes & lights

    fn switch_ambush_lights(&self, amb_idx: usize, state: i32, host: &mut dyn AiHost) {
        let Some(amb) = self.ambushes.get(amb_idx) else {
            return;
        };
        let is_police = match amb.kind {
            AmbushKind::Police => true,
            AmbushKind::Mafia => false,
            AmbushKind::Unknown => return,
        };
        for &lv in &amb.allowed_levels {
            host.on_ambush_light(is_police, (lv as u32) % 1000, state);
        }
    }

    /// Turns an active ambush's lights on (`AI_LightsOn`).
    pub fn ambush_lights_on(&self, amb_idx: usize, host: &mut dyn AiHost) {
        if self.ambushes.get(amb_idx).is_some_and(|a| a.switch.value) {
            self.switch_ambush_lights(amb_idx, 1, host);
        }
    }

    /// Turns an ambush's lights off (`AI_LightsOff`).
    pub fn ambush_lights_off(&self, amb_idx: usize, host: &mut dyn AiHost) {
        self.switch_ambush_lights(amb_idx, 0, host);
    }

    /// Turns off lights for all ambushes of `kind` (`AI_LightsOff1` / `AI_LightsOff2`).
    pub fn ambush_lights_off_of_kind(&self, kind: AmbushKind, host: &mut dyn AiHost) {
        for idx in 0..self.ambushes.len() {
            if self.ambushes[idx].kind == kind {
                self.ambush_lights_off(idx, host);
            }
        }
    }

    /// Releases the player attached to ambush `amb_idx` (`Ai_ReleaseAttachedPlayer`).
    pub fn release_attached_player(&mut self, amb_idx: usize, host: &mut dyn AiHost) {
        let Some(pid) = self
            .ambushes
            .get(amb_idx)
            .and_then(|a| a.assigned_player.id)
        else {
            return;
        };
        self.player_end_deal(pid, host);
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.flags &= !0x80000;
        }
        self.ambushes[amb_idx].assigned_player = PlayerRef::default();
    }

    fn ambush_attach(&mut self, amb_idx: usize, kind: i32, host: &mut dyn AiHost) {
        if self.ambushes[amb_idx].assigned_player.id.is_some() {
            return;
        }
        let mut free = self.select_free_nodes(kind, host);
        if free.is_empty() {
            return;
        }
        let cam = self.camera_pos;
        self.sort_by_road_distance(&mut free, cam, host);
        let pid = *free.last().expect("non-empty");
        let name = self.players[&pid].name.clone();
        self.ambushes[amb_idx].assigned_player = PlayerRef {
            id: Some(pid),
            name: Some(name),
        };
        let pos = self.ambushes[amb_idx].oriented_pos;
        self.player_place(pid, pos, host);
        self.player_clear_deadline(pid);
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.flags |= 0x80000;
        }
    }

    /// Activates or deactivates ambush `amb_idx` (`Ai_SetAmbushActive`).
    ///
    /// Preserves the verified retail quirk: emits `on_ambush_light(..., 0)` on both activation
    /// and deactivation (`state = 1` is emitted only in [`Self::ambush_attack`]).
    pub fn set_ambush_active(&mut self, amb_idx: usize, on: bool, host: &mut dyn AiHost) -> i32 {
        let Some((was_on, kind)) = self.ambushes.get(amb_idx).map(|a| (a.switch.value, a.kind))
        else {
            return 0;
        };
        if on {
            if !was_on {
                if kind == AmbushKind::Police {
                    self.ambush_attach(amb_idx, 5, host);
                    self.switch_ambush_lights(amb_idx, 0, host);
                } else if kind == AmbushKind::Mafia {
                    self.ambush_attach(amb_idx, 6, host);
                    self.switch_ambush_lights(amb_idx, 0, host);
                }
            }
        } else if was_on {
            self.release_attached_player(amb_idx, host);
            if matches!(kind, AmbushKind::Police | AmbushKind::Mafia) {
                self.switch_ambush_lights(amb_idx, 0, host);
            }
        }
        self.ambushes[amb_idx].switch.value = on;
        Self::apply_switch(&self.modules, &self.ambushes[amb_idx].switch, host);
        0
    }

    /// Releases ambush player `player_id` to chase the human, turns lights on (`state = 1`), and
    /// calls mafia (kind 1) or police helpers (kind 2) (`Ai_AmbushAttack`).
    pub fn ambush_attack(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if !self.check_player_id(player_id, 11469, host) {
            return;
        }
        for idx in 0..self.ambushes.len() {
            if self.ambushes[idx].assigned_player.id != Some(player_id) {
                continue;
            }
            self.release_attached_player(idx, host);
            self.ambush_lights_on(idx, host);
            let kind = self.ambushes[idx].kind;
            if let Some((h_id, h_pos)) = self.local_human_player().map(|h| (h.id, h.pos)) {
                self.player_go_to(player_id, h_pos, 2, host);
                if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.chased_player = Some(h_id);
                }
                if kind == AmbushKind::Mafia {
                    self.call_mafia(h_id, host);
                } else if kind == AmbushKind::Police {
                    self.call_helpers(h_id, host);
                }
            }
        }
    }

    /// Returns whether ambush `amb_idx` is farther than `600` m from the human (or no human exists)
    /// (`Ambush_FarFromHuman`).
    #[must_use]
    pub fn ambush_far_from_human(&self, amb_idx: usize) -> bool {
        let Some(amb) = self.ambushes.get(amb_idx) else {
            return true;
        };
        let Some(h) = self.local_human_player() else {
            return true;
        };
        let h_pos = DVec3::new(h.transform[9], h.transform[10], h.transform[11]);
        vec3_dist(amb.pos, h_pos) > AMBUSH_MAX_DIST
    }

    /// Returns whether ambush `amb_idx` lies `250..=600` m ahead of the human along a 2+-hop route
    /// facing the ambush direction (`Ambush_AheadOfHuman`).
    pub fn ambush_ahead_of_human(&mut self, amb_idx: usize, host: &mut dyn AiHost) -> bool {
        let Some((amb_pos, amb_road_pos, amb_dir)) = self
            .ambushes
            .get(amb_idx)
            .map(|a| (a.pos, a.road_pos, a.dir_vec))
        else {
            return false;
        };
        let Some((h_world_pos, h_road_pos)) = self.local_human_player().map(|h| {
            (
                DVec3::new(h.transform[9], h.transform[10], h.transform[11]),
                h.pos,
            )
        }) else {
            return false;
        };
        let dist = vec3_dist(amb_pos, h_world_pos);
        if lt_or_unordered(dist, AMBUSH_MIN_AHEAD_DIST) || dist > AMBUSH_MAX_DIST {
            return false;
        }
        let (mut hops, _) = self.route_between_positions(1, h_road_pos, amb_road_pos, host);
        if hops.len() < 2 {
            return false;
        }
        self.orient_road_hops(&mut hops, host);
        let mut d = self
            .road_net
            .tangent(amb_road_pos, |diag| emit_spatial_diag(host, diag));
        if (hops[hops.len() - 2].dir & 1) != 0 {
            d = DVec3::new(-d.x, -d.y, -d.z);
        }
        (d.z * amb_dir.z + d.y * amb_dir.y) + d.x * amb_dir.x > 0.0
    }

    /// Finds a random road position outside rooms flagged `0x60` (`Road_RandomFarPosition` /
    /// ), preserving retail's outer `flags = 0` check (draws `< 400` m skip
    /// `road_parameters`, exiting on the first draw when `flags == 0`).
    pub fn road_random_far_position(&mut self, host: &mut dyn AiHost) -> PositionId {
        let mut pos = PositionId::nowhere();
        let mut flags = 0u32;
        for _ in 0..SYNTHETIC_GRAPH_MAX_RETRIES {
            pos = self.road_random_position(host);
            let pt = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
            if le_or_unordered(400.0, vec3_dist(pt, self.camera_pos)) {
                flags = self
                    .road_net
                    .road_parameters(pos, |d| emit_spatial_diag(host, d))
                    .flags;
            }
            if (flags & 0x60) == 0 {
                break;
            }
        }
        pos
    }

    /// Places `player_id` at a random far position and starts arrival routing
    /// (`Ai_PlacePlayerRandomly`).
    pub fn place_player_randomly(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let pos = self.road_random_far_position(host);
        self.player_place(player_id, pos, host);
        self.arrive_at(player_id, pos, host);
    }

    /// Periodic task `updateAmbushes`: deactivates far active ambushes (relocating their player)
    /// and activates marked ambushes ahead of the human (`Ai_UpdateAmbushes`).
    pub fn update_ambushes(&mut self, host: &mut dyn AiHost) {
        for idx in 0..self.ambushes.len() {
            if self.ambushes[idx].switch.value {
                if self.ambush_far_from_human(idx) {
                    let prev_player = self.ambushes[idx].assigned_player.id;
                    self.set_ambush_active(idx, false, host);
                    if let Some(pid) = prev_player {
                        self.place_player_randomly(pid, host);
                    }
                }
            } else if self.ambushes[idx].active_flag != 0 && self.ambush_ahead_of_human(idx, host) {
                self.set_ambush_active(idx, true, host);
                let linked = self.ambushes[idx].linked_ambush_ids.clone();
                for other_idx in linked {
                    if !self.ambushes.get(other_idx).is_some_and(|a| a.switch.value)
                        || self.ambush_ahead_of_human(other_idx, host)
                    {
                        continue;
                    }
                    let prev_player = self.ambushes[other_idx].assigned_player.id;
                    self.set_ambush_active(other_idx, false, host);
                    if let Some(pid) = prev_player {
                        self.place_player_randomly(pid, host);
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Obstacles

    /// Clears cached Dijkstra next-hop tables and edge costs on both sides (`Road_ResetSides`).
    pub fn clear_route_tables(&mut self) {
        self.road_net.reset_edge_costs();
        for side in &mut self.route_tables {
            for row in side {
                row.fill(ROUTE_UNKNOWN);
            }
        }
    }

    /// Returns the index of the first active obstacle, if any (`AI_FirstActive`).
    #[must_use]
    pub fn first_active_obstacle(&self) -> Option<usize> {
        self.obstacles.iter().position(|o| o.switch.value)
    }

    /// Returns whether obstacle `obs_idx` (or `None`) is farther than `500` m from the local human
    /// (returning `true` when no local human exists) (`AI_FarFrom500`).
    #[must_use]
    pub fn obstacle_far_from_500(&self, obs_idx: Option<usize>) -> bool {
        let Some(idx) = obs_idx else {
            return true;
        };
        let Some(ob) = self.obstacles.get(idx) else {
            return true;
        };
        let Some(h) = self.local_human_player() else {
            return true;
        };
        let hp = DVec3::new(h.transform[9], h.transform[10], h.transform[11]);
        vec3_dist(hp, ob.pos) > OBSTACLE_MIN_DIST
    }

    /// Switches obstacle `obs_idx` on or off: emits HUD notice, places/destroys `extra_nodes`
    /// presents, updates scene switch, and sets/clears bit `64` on edge objects preserving bit
    /// `128` (`Rec_SetActive`).
    pub fn set_obstacle_active(&mut self, obs_idx: usize, on: bool, host: &mut dyn AiHost) -> i32 {
        let Some((was_on, text_a, text_b, extra_nodes, road_id)) =
            self.obstacles.get(obs_idx).map(|o| {
                (
                    o.switch.value,
                    o.text_a.clone(),
                    o.text_b.clone(),
                    o.extra_nodes.clone(),
                    o.road_id,
                )
            })
        else {
            return 0;
        };
        if on {
            if !was_on {
                if !text_a.is_empty() {
                    host.on_hud_message(&text_a);
                }
                for node in extra_nodes {
                    self.present_at_node(node, host);
                }
            }
        } else if was_on {
            if !text_b.is_empty() {
                host.on_hud_message(&text_b);
            }
            for node in extra_nodes {
                self.destroy_present_found(node, host);
            }
        }
        self.obstacles[obs_idx].switch.value = on;
        Self::apply_switch(&self.modules, &self.obstacles[obs_idx].switch, host);
        if road_id >= 0 {
            if on {
                self.road_net.or_edge_object_flags(road_id, 64);
            } else {
                self.road_net.clear_edge_object_obstacle_flag(road_id);
            }
        }
        0
    }

    /// Deactivates every active obstacle (`AI_RunActive`).
    pub fn run_active_obstacles(&mut self, host: &mut dyn AiHost) {
        for idx in 0..self.obstacles.len() {
            if self.obstacles[idx].switch.value {
                self.set_obstacle_active(idx, false, host);
            }
        }
    }

    /// Activates obstacle `obs_idx` exclusively, clears route tables, and checks route starts for
    /// players whose hops use the blocked road edge (`Rec_ActivateOnly`).
    pub fn activate_only_obstacle(&mut self, obs_idx: usize, host: &mut dyn AiHost) -> i32 {
        if obs_idx >= self.obstacles.len() {
            return 0;
        }
        for i in 0..self.obstacles.len() {
            if i != obs_idx {
                self.set_obstacle_active(i, false, host);
            }
        }
        self.set_obstacle_active(obs_idx, true, host);
        let road_id = self.obstacles[obs_idx].road_id;
        if road_id == -1 {
            return 0;
        }
        self.clear_route_tables();
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let uses_edge = self
                .players
                .get(&pid)
                .is_some_and(|p| p.hops.iter().any(|h| h.edge_id == road_id));
            if uses_edge {
                self.player_check_route_start(pid, host);
            }
        }
        0
    }

    /// Periodic `ObstaclesTask` callback: when the active obstacle is > `500` m away, tries up to
    /// 5 random obstacles > `500` m from both camera and current obstacle (`AI_SwitchToRandom`).
    pub fn switch_obstacle_to_random(&mut self, host: &mut dyn AiHost) {
        if self.obstacles.is_empty() {
            return;
        }
        let cur = self.first_active_obstacle();
        if !self.obstacle_far_from_500(cur) {
            return;
        }
        for _ in 0..5 {
            let r = rng_next_raw(&mut self.world_rng) as usize % self.obstacles.len();
            if !self.obstacle_far_from_500(Some(r)) {
                continue;
            }
            if let Some(cur_idx) = cur
                && le_or_unordered(
                    vec3_dist(self.obstacles[r].pos, self.obstacles[cur_idx].pos),
                    OBSTACLE_MIN_DIST,
                )
            {
                continue;
            }
            self.activate_only_obstacle(r, host);
            return;
        }
    }

    // -----------------------------------------------------------------------
    // Presents & stray semitrailers

    fn spot_weight(&self, idx: usize, kind: TrashboxKind) -> f64 {
        let Some(tb) = self.trashboxes.get(idx) else {
            return 0.0;
        };
        if tb.kind != kind {
            0.0
        } else {
            SPOT_WEIGHT_DECAY.powi(tb.active_count)
        }
    }

    fn take_present_spot(
        &mut self,
        present: &mut Present,
        kind: TrashboxKind,
        line: i32,
        host: &mut dyn AiHost,
    ) -> bool {
        let mut candidates = Vec::new();
        let mut weights = Vec::new();
        for i in 0..self.trashboxes.len() {
            let w = self.spot_weight(i, kind);
            if w > 0.0 {
                candidates.push(i);
                weights.push(w);
            }
        }
        let wsum: f64 = weights.iter().sum();
        let Some(spot_idx) = weighted_pick(&candidates, &weights, wsum, &mut self.world_rng) else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                line,
                "Internal error 9874",
                "",
                "",
            ));
            return false;
        };
        present.trashbox_idx = spot_idx as i32;
        self.trashboxes[spot_idx].active_count += 1;
        true
    }

    fn present_find_node(&mut self, prefix: &str, origin: DVec3, min_dist: f64) -> Option<usize> {
        let mut candidates = Vec::new();
        for (i, rn) in self.road_net.nodes.iter().enumerate() {
            if (rn.flags & 16) != 0 {
                continue;
            }
            let name = self.node_meta.get(i).map_or("", |m| m.name.as_str());
            if !name.starts_with(prefix) {
                continue;
            }
            if lt_or_unordered(vec3_dist(origin, rn.pos), min_dist) {
                continue;
            }
            candidates.push(i);
        }
        pick_random(&candidates, &mut self.world_rng)
    }

    fn present_add(&mut self, present: Present, min_dist: f64, host: &mut dyn AiHost) -> u32 {
        let pid = self.insert_present(present);
        host.on_present_changed(self, pid, true);
        if eq_or_unordered(min_dist, 0.0) {
            host.on_loading_step();
        }
        pid
    }

    /// Places a roadwork/obstacle present at road `node` (`Ai_PresentAtNode`).
    pub fn present_at_node(&mut self, node: i32, host: &mut dyn AiHost) -> Option<u32> {
        if node < 0 || (node as usize) >= self.road_net.nodes.len() {
            return None;
        }
        let idx = node as usize;
        if (self.road_net.nodes[idx].flags & 16) != 0 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                6512,
                "Internal error 08321",
                "",
                "",
            ));
            return None;
        }
        let pt = self.road_net.nodes[idx].pos;
        let road_pos = self
            .road_net
            .get_position_id_all(pt, |d| emit_spatial_diag(host, d));
        self.road_net.nodes[idx].flags |= 16;
        self.globals.present_counts[4] += 1;

        let mut candidates = Vec::new();
        let mut weights = Vec::new();
        for i in 0..self.trashboxes.len() {
            let w = self.spot_weight(i, TrashboxKind::Roadwork);
            if w > 0.0 {
                candidates.push(i);
                weights.push(w);
            }
        }
        let wsum: f64 = weights.iter().sum();
        let Some(spot_idx) = weighted_pick(&candidates, &weights, wsum, &mut self.world_rng) else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                6529,
                "Internal error 08322",
                "",
                "",
            ));
            return None;
        };
        self.trashboxes[spot_idx].active_count += 1;
        let present = Present {
            node_id: node,
            state_flags: 1152,
            pos: pt,
            road_pos,
            trashbox_idx: spot_idx as i32,
            created_time: self.globals.last_event_time,
            ..Present::default()
        };
        let pid = self.insert_present(present);
        host.on_present_changed(self, pid, true);
        Some(pid)
    }

    /// Places missing presents across all 5 categories (`pos_hidden` fuel, `pos_base` trailers,
    /// `pos_road` loaded trailers, `pos_hidden` cargo, `pos_parking` parked cars) up to limits
    /// (`Ai_PlacePresents`).
    pub fn place_presents(&mut self, min_dist: f64, host: &mut dyn AiHost) {
        if self.road_net.nodes.is_empty() {
            return;
        }
        let origin = self
            .local_human_player()
            .map_or(DVec3::ZERO, crate::world::types::Player::live_pos);

        // 0: hidden fuel (`flags = 16`, TrashboxKind::Fuel = 2).
        for _ in 0..1000 {
            if self.globals.present_counts[0] >= self.globals.present_limits[0] {
                break;
            }
            let Some(node) = self.present_find_node("pos_hidden", origin, min_dist) else {
                break;
            };
            let pt = self.road_net.nodes[node].pos;
            let road_pos = self
                .road_net
                .get_position_id_all(pt, |d| emit_spatial_diag(host, d));
            self.road_net.nodes[node].flags |= 16;
            self.globals.present_counts[0] += 1;
            let mut pr = Present {
                node_id: node as i32,
                state_flags: 16,
                pos: pt,
                road_pos,
                ..Present::default()
            };
            self.take_present_spot(&mut pr, TrashboxKind::Fuel, 6573, host);
            self.present_add(pr, min_dist, host);
        }

        // 1: empty semitrailers at base (`flags = 32`).
        for _ in 0..1000 {
            if self.globals.present_counts[1] >= self.globals.present_limits[1] {
                break;
            }
            let Some(node) = self.present_find_node("pos_base", origin, min_dist) else {
                break;
            };
            let mut cand = Vec::new();
            let mut weights = Vec::new();
            for vi in 0..self.vehicles.len() {
                let w = self.order_value_at(node as i32, vi, host);
                if w > 0.0 {
                    cand.push(vi);
                    weights.push(w);
                }
            }
            let wsum: f64 = weights.iter().sum();
            let Some(vi) = weighted_pick(&cand, &weights, wsum, &mut self.world_rng) else {
                host.on_diagnostic(AiDiagnostic::new(0, 1, 6596, "Internal error 1945", "", ""));
                break;
            };
            self.vehicles[vi].cost_ratio *= SPOT_WEIGHT_DECAY;
            let pt = self.road_net.nodes[node].pos;
            let road_pos = self
                .road_net
                .get_position_id_all(pt, |d| emit_spatial_diag(host, d));
            self.road_net.nodes[node].flags |= 16;
            self.globals.present_counts[1] += 1;
            let pr = Present {
                node_id: node as i32,
                state_flags: 32,
                pos: pt,
                road_pos,
                vehicle: Some(new_driver_vehicle(vi as i32)),
                ..Present::default()
            };
            self.present_add(pr, min_dist, host);
        }

        // 2: loaded semitrailers on roads (`flags = 96`, `missions` slot 3).
        for _ in 0..1000 {
            if self.globals.present_counts[3] >= self.globals.present_limits[3] {
                break;
            }
            let Some(node) = self.present_find_node("pos_road", origin, min_dist) else {
                break;
            };
            let mut cand = Vec::new();
            let mut weights = Vec::new();
            for vi in 0..self.vehicles.len() {
                let w = self.order_value_at(-1, vi, host);
                if w > 0.0 {
                    cand.push(vi);
                    weights.push(w);
                }
            }
            let wsum: f64 = weights.iter().sum();
            let Some(vi) = weighted_pick(&cand, &weights, wsum, &mut self.world_rng) else {
                host.on_diagnostic(AiDiagnostic::new(0, 1, 6627, "Internal error 1945", "", ""));
                break;
            };
            self.vehicles[vi].cost_ratio *= SPOT_WEIGHT_DECAY;
            let pt = self.road_net.nodes[node].pos;
            let road_pos = self
                .road_net
                .get_position_id_all(pt, |d| emit_spatial_diag(host, d));
            self.road_net.nodes[node].flags |= 16;
            self.globals.present_counts[3] += 1;

            let mut veh_rec = new_driver_vehicle(vi as i32);
            let Some(mut town) = self.town_nearest(pt, host) else {
                break;
            };
            let is_tank = (self.vehicles[vi].extra_i4 & 1) != 0;
            let cargo_id = if is_tank {
                self.merch_random(4, 4, host)
            } else {
                self.town_merch_weighted(town, 0, 4).or_else(|| {
                    if let Some(other) = self.town_nearest_other(town, host) {
                        town = other;
                        self.town_merch_weighted(town, 0, 4)
                            .or_else(|| self.merch_random(0, 4, host))
                    } else {
                        self.merch_random(0, 4, host)
                    }
                })
            };
            let Some(cargo_id) = cargo_id else {
                break;
            };
            let mut rng = self.world_rng;
            let dest_town = self.town_find_2(town, cargo_id, &mut rng);
            self.world_rng = rng;
            let Some(dest_town) = dest_town else {
                break;
            };
            let mut ord =
                record_to_player_order(&OrderRecord::construct(self.globals.last_event_time));
            ord.cargo_id = cargo_id as i32;
            ord.dest_town = dest_town as i32;
            ord.pos = road_pos;
            ord.order_kind = 2;
            self.calc_order_route_price(&mut ord, road_pos, host);
            ord.route_duration *= TRAILER_DURATION_FACTOR;
            let (_, _, q) = self.vehicle_deal_costs(vi as i32, cargo_id, host);
            ord.quantity = q;
            if q < 0.0 {
                host.on_diagnostic(AiDiagnostic::new(0, 512, 6688, "Q<0", "", ""));
            }
            self.order_set_price(None, &mut ord, true, true, host);
            veh_rec.orders.push(ord);

            let pr = Present {
                node_id: node as i32,
                state_flags: 96,
                pos: pt,
                road_pos,
                vehicle: Some(veh_rec),
                ..Present::default()
            };
            self.present_add(pr, min_dist, host);
        }

        // 3: hidden cargo containers (`flags = 64`, `containers` slot 2, TrashboxKind::Container = 3).
        for _ in 0..1000 {
            if self.globals.present_counts[2] >= self.globals.present_limits[2] {
                break;
            }
            let Some(node) = self.present_find_node("pos_hidden", origin, min_dist) else {
                break;
            };
            let pt = self.road_net.nodes[node].pos;
            let road_pos = self
                .road_net
                .get_position_id_all(pt, |d| emit_spatial_diag(host, d));
            self.road_net.nodes[node].flags |= 16;
            self.globals.present_counts[2] += 1;

            let cargo_id = self.merch_random(0, 4, host);
            let mut order_node = cargo_id.map(|cid| {
                let dest = self.town_find_1(cid).map_or(u32::MAX, |t| t as u32);
                OrderTemplateNode {
                    cargo_id: cid as u32,
                    illegal_cargo_id: u32::MAX,
                    disguised_cargo_id: u32::MAX,
                    dest_town: dest,
                    timestamp: 0.0,
                    duration: 0.0,
                    reserved0: 0,
                    reserved1: 0,
                }
            });
            if let Some(ref mut onode) = order_node {
                let npt = self
                    .road_net
                    .point_of(PositionId::at_node(node as i32), |d| {
                        emit_spatial_diag(host, d)
                    });
                let proj = self
                    .road_net
                    .get_position_id_all(npt, |d| emit_spatial_diag(host, d));
                self.goods_set_distance(onode, proj, host);
            }
            let mut pr = Present {
                node_id: node as i32,
                state_flags: 64,
                pos: pt,
                road_pos,
                order_node,
                ..Present::default()
            };
            self.take_present_spot(&mut pr, TrashboxKind::Container, 6734, host);
            self.present_add(pr, min_dist, host);
        }

        // 4: parked cars (`flags = 128`, TrashboxKind::Parked = 1).
        for _ in 0..1000 {
            if self.globals.present_counts[4] >= self.globals.present_limits[4] {
                break;
            }
            let Some(node) = self.present_find_node("pos_parking", origin, min_dist) else {
                break;
            };
            let pt = self.road_net.nodes[node].pos;
            let road_pos = self
                .road_net
                .get_position_id_all(pt, |d| emit_spatial_diag(host, d));
            self.road_net.nodes[node].flags |= 16;
            self.globals.present_counts[4] += 1;
            let mut pr = Present {
                node_id: node as i32,
                state_flags: 128,
                pos: pt,
                road_pos,
                created_time: self.globals.last_event_time,
                ..Present::default()
            };
            self.take_present_spot(&mut pr, TrashboxKind::Parked, 6766, host);
            self.present_add(pr, min_dist, host);
        }
    }

    /// Queries structured present/pickup metadata for `present_id` as seen by optional `player_id`
    /// (`Ai_GetPresentData`).
    pub fn get_present_data(
        &mut self,
        player_id: Option<PlayerId>,
        present_id: u32,
        host: &mut dyn AiHost,
    ) -> Option<PresentDataInfo> {
        if let Some(pid) = player_id
            && !self.check_player_id(pid, 6221, host)
        {
            return None;
        }
        let Some(pr) = self.presents.get(&present_id).cloned() else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                6224,
                "Invalid id",
                "PresentId",
                "()",
            ));
            return None;
        };
        let mut out = PresentDataInfo {
            state_flags: pr.state_flags,
            pos: [pr.pos.x as f32, pr.pos.y as f32, pr.pos.z as f32],
            ..PresentDataInfo::default()
        };
        let mut has_mat = false;
        if pr.node_id >= 0 && (pr.node_id as usize) < self.road_net.nodes.len() {
            let nidx = pr.node_id as usize;
            let rn = &self.road_net.nodes[nidx];
            out.room_id = rn.room_id;
            out.module_id = rn.module_id;
            if rn.module_id >= 0
                && let Some(m) = self.modules.get(rn.module_id as usize)
            {
                out.module_name = m.name.clone();
            }
            if rn.room_id >= 0
                && let Some(r) = self.road_net.rooms.get(rn.room_id as usize)
            {
                out.room_name = r.name.clone().unwrap_or_default();
            }
            if (rn.flags & 128) != 0
                && let Some(meta) = self.node_meta.get(nidx)
            {
                out.matrix = mat_f64_to_f32(&meta.mat);
                has_mat = true;
            }
        } else {
            let rp = self
                .road_net
                .road_parameters(pr.road_pos, |d| emit_spatial_diag(host, d));
            out.room_id = rp.room_id;
            out.module_id = rp.module_id;
            out.module_name = if rp.module_id >= 0 {
                self.modules
                    .get(rp.module_id as usize)
                    .map_or_else(|| "UNDEFINED_MODULE".to_owned(), |m| m.name.clone())
            } else {
                "UNDEFINED_MODULE".to_owned()
            };
            out.room_name = if rp.room_id >= 0 {
                self.road_net
                    .rooms
                    .get(rp.room_id as usize)
                    .and_then(|r| r.name.clone())
                    .unwrap_or_else(|| "UNDEFINED_ROOM".to_owned())
            } else {
                "UNDEFINED_ROOM".to_owned()
            };
        }
        if !has_mat {
            let pt = self
                .road_net
                .point_of(pr.road_pos, |d| emit_spatial_diag(host, d));
            let dir = DVec3::new(pt.x - pr.pos.x, pt.y - pr.pos.y, pt.z - pr.pos.z);
            out.matrix = mat_f64_to_f32(&orientation_from_point_dir(pr.pos, dir));
        }

        if let Some(c) = pr.order_node
            && pr.vehicle.is_none()
        {
            out.order_info.cargo_id = c.cargo_id as i32;
            out.order_info.dest_town = c.dest_town as i32;
            out.order_info.valid = true;
            if let Some(t) = self.towns.get(c.dest_town as usize) {
                out.order_info.dest_town_title = t.title.clone();
            }
            if let Some(m) = self.merchandise.get(c.cargo_id as usize) {
                out.order_info.cargo_name = m.display_name.clone();
                out.order_info.fragility = m.fragility;
            }
            out.order_info.route_duration = c.duration;
            if let Some(pid) = player_id {
                let (a, b, q) = self.cargo_costs(pid, c.cargo_id as usize, -1, host);
                out.order_info.quantity = q;
                out.order_info.load_weight = a;
                out.order_info.load_volume = b;
                let mut ord = self.init_order_from_template(&c, -1, pr.road_pos, q, host);
                ord.order_kind = 3;
                let has_trailer = self.players[&pid].trailer_vehicle.is_some();
                self.order_set_price(Some(pid), &mut ord, true, has_trailer, host);
                if has_trailer {
                    out.order_info.route_duration *= TRAILER_DURATION_FACTOR;
                }
                let pay = order_pay(
                    ord.price,
                    ord.order_kind,
                    0.0,
                    false,
                    OrderPricingConfig::RETAIL_DEFAULTS.bonus_factor,
                );
                out.order_info.pay_base = pay;
                out.order_info.pay_margin = pay;
            }
        }

        if let Some(veh) = pr.vehicle {
            if let Some(vd) = self.vehicles.get(veh.vehicle_descr_idx as usize) {
                out.tech_type_idx = vd.tech_type_idx;
                out.owner_kind_or_variant = vd.owner_kind;
            }
            if let Some(mut ord) = veh.orders.first().cloned() {
                if let Some(pid) = player_id {
                    self.order_set_quantity(pid, &mut ord, veh.vehicle_descr_idx, host);
                    if let Some(p_mut) = self.presents.get_mut(&present_id)
                        && let Some(v_mut) = p_mut.vehicle.as_mut()
                        && let Some(o_mut) = v_mut.orders.first_mut()
                    {
                        *o_mut = ord.clone();
                    }
                }
                let mut oi = OrderInfo {
                    cargo_id: ord.cargo_id,
                    pos: ord.pos,
                    quantity: ord.quantity,
                    dest_town: ord.dest_town,
                    valid: true,
                    ..OrderInfo::default()
                };
                if let Some(t) = self.towns.get(ord.dest_town as usize) {
                    oi.dest_town_title = t.title.clone();
                }
                if let Some(m) = self.merchandise.get(ord.cargo_id as usize) {
                    oi.cargo_name = m.display_name.clone();
                    oi.load_weight = m.weight_per_unit * ord.quantity;
                    oi.load_volume = m.volume_per_unit * ord.quantity;
                    oi.fragility = m.fragility;
                }
                if pr.active_flag != 0 {
                    let left = ord.deadline - self.globals.last_event_time;
                    oi.route_duration = left;
                    oi.time_left = left;
                } else {
                    oi.route_duration = ord.route_duration;
                    oi.time_left = ord.route_duration;
                }
                let rec = player_order_to_record(&ord);
                let cargo_val = self
                    .merchandise
                    .get(ord.cargo_id as usize)
                    .map_or(0.0, |m| m.max_price);
                let with_bonus = ord.order_kind == ORDER_KIND_STANDARD;
                oi.pay_base = order_pay(
                    ord.price,
                    ord.order_kind,
                    0.0,
                    with_bonus,
                    OrderPricingConfig::RETAIL_DEFAULTS.bonus_factor,
                );
                oi.pay_margin = order_margin(
                    &rec,
                    cargo_val,
                    0.0,
                    with_bonus,
                    OrderPricingConfig::RETAIL_DEFAULTS.bonus_factor,
                    |d| host.on_diagnostic(d.to_ai_diagnostic("")),
                )
                .margin;
                out.order_info = oi;
            }
        } else if pr.trashbox_idx >= 0
            && let Some(tb) = self.trashboxes.get(pr.trashbox_idx as usize)
        {
            out.tech_type_idx = tb.model_idx;
            out.owner_kind_or_variant = tb.variant;
        }
        Some(out)
    }

    /// Loads cargo from a hidden-cargo present onto `player_id` (`Ai_LoadPresent`).
    pub fn load_present(
        &mut self,
        player_id: PlayerId,
        present_id: u32,
        player_order_id: &mut i32,
        host: &mut dyn AiHost,
    ) -> i32 {
        let p_ok = self.check_player_id(player_id, 17519, host);
        let pr = self.presents.get(&present_id).cloned();
        if pr.is_none() {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                17520,
                "Invalid id",
                "PresentId",
                "()",
            ));
        }
        if !p_ok {
            return 0;
        }
        let Some(pr) = pr else {
            return 0;
        };
        let kind = pr.state_flags & 0xF0;
        if kind == 0x80 || kind == 0x20 || kind == 0x10 {
            return 0;
        }
        if let Some(tmpl) = pr.order_node {
            let is_human = self.players[&player_id].is_local_human();
            if is_human {
                let oil = self
                    .merchandise
                    .get(tmpl.cargo_id as usize)
                    .is_some_and(|m| (m.flags & 4) != 0);
                let has_tank = (self.player_vehicle_data(player_id) & 1) != 0;
                if oil && !has_tank {
                    let msg = self
                        .message_text("NEED_A_PETROL_SEMITRAILER", host)
                        .to_owned();
                    host.show_screen_message(&msg);
                    return -10;
                }
                if !oil && has_tank {
                    let msg = self.message_text("LOAD_AT_AN_OIL_TANK", host).to_owned();
                    host.show_screen_message(&msg);
                    return -11;
                }
            }
            let (_, _, q) = self.costs_balance(player_id, tmpl.cargo_id as usize, host);
            let has_trailer = self.players[&player_id].trailer_vehicle.is_some();
            let factor = if has_trailer {
                TRAILER_DURATION_FACTOR
            } else {
                1.0
            };
            let mut new_ord =
                record_to_player_order(&OrderRecord::construct(self.globals.last_event_time));
            new_ord.cargo_id = tmpl.cargo_id as i32;
            new_ord.dest_town = tmpl.dest_town as i32;
            new_ord.slot_a = tmpl.illegal_cargo_id as i32;
            new_ord.pos = pr.road_pos;
            new_ord.order_kind = 3;
            new_ord.deadline = self.globals.last_event_time + factor * tmpl.duration;
            let (cur_w, cur_v) = self.player_cargo_sums(player_id, host);
            let (max_w, max_v) = self.player_all_costs(player_id, host);
            let rem_w = cur_w - max_w;
            let rem_v = cur_v - max_v;
            if ge_or_unordered(rem_w, 0.0) {
                return -3;
            }
            if ge_or_unordered(rem_v, 0.0) {
                return -4;
            }
            let merged_idx = {
                let Some(orders) = self.player_orders_mut_checked(player_id, host) else {
                    return 0;
                };
                if let Some(pos) = orders.iter().position(|o| {
                    o.cargo_id == new_ord.cargo_id && o.dest_town == new_ord.dest_town
                }) {
                    pos
                } else {
                    orders.push(new_ord);
                    orders.len() - 1
                }
            };
            *player_order_id = merged_idx as i32;
            let mut ord = self.player_orders_checked(player_id, host)[merged_idx].clone();
            let old_q = ord.quantity;
            ord.quantity = (q + old_q).max(0.0);
            if let Some(m) = self.merchandise.get(ord.cargo_id as usize) {
                let dw = (ord.quantity - old_q) * m.weight_per_unit + rem_w;
                if dw > 0.0 && m.weight_per_unit != 0.0 {
                    ord.quantity -= dw / m.weight_per_unit;
                }
                let dv = (ord.quantity - old_q) * m.volume_per_unit + rem_v;
                if dv > 0.0 && m.volume_per_unit != 0.0 {
                    ord.quantity -= dv / m.volume_per_unit;
                }
            }
            if eq_or_unordered(ord.quantity, 0.0) {
                *player_order_id = -1;
                if let Some(orders) = self.player_orders_mut_checked(player_id, host) {
                    orders.remove(merged_idx);
                }
            } else {
                self.order_set_price(Some(player_id), &mut ord, true, has_trailer, host);
                if let Some(orders) = self.player_orders_mut_checked(player_id, host) {
                    orders[merged_idx] = ord;
                }
                if let Some(pl) = self.players.get(&player_id)
                    && pl.is_local_human()
                {
                    // Deviation DEV-054: cargo loaded from present achievement signal.
                    let at_start_money = (pl.money - self.globals.start_money).abs() < 0.01;
                    let active_orders = pl.active_orders().map_or(0, |o| o.len());
                    host.on_achievement_signal(crate::host::AiAchievementSignal::CargoLoaded {
                        at_start_money,
                        active_orders,
                    });
                }
            }
        }
        self.account_for_change_in_load_state(player_id, host);
        0
    }

    /// Destroys a present silently without firing `on_present_changed` (`Ai_DestroyPresentSilently`).
    ///
    /// Note: preserves retail behavior — does NOT decrement `trashboxes[i].active_count`.
    pub fn destroy_present_silently(&mut self, present_id: u32, host: &mut dyn AiHost) {
        let Some(pr) = self.presents.remove(&present_id) else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                6794,
                "Invalid id",
                "PresentId",
                "()",
            ));
            return;
        };
        if pr.node_id >= 0
            && let Some(rn) = self.road_net.nodes.get_mut(pr.node_id as usize)
        {
            rn.flags &= !0x10u32;
        }
        match pr.state_flags & 0xF0 {
            16 => self.globals.present_counts[0] -= 1,
            32 => self.globals.present_counts[1] -= 1,
            64 => self.globals.present_counts[2] -= 1,
            96 => self.globals.present_counts[3] -= 1,
            128 => self.globals.present_counts[4] -= 1,
            _ => {}
        }
    }

    /// Destroys a present, notifying `host.on_present_changed(present_id, false)` first
    /// (`Present_Destroy`).
    pub fn destroy_present(&mut self, present_id: u32, host: &mut dyn AiHost) {
        if !self.presents.contains_key(&present_id) {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                6830,
                "Invalid id",
                "PresentId",
                "()",
            ));
            return;
        }
        host.on_present_changed(self, present_id, false);
        self.destroy_present_silently(present_id, host);
    }

    /// Finds the present located at `node_id` and destroys it (`Present_DestroyFound`), emitting
    /// diagnostic `6980` `"Internal error 07391"` when absent.
    pub fn destroy_present_found(&mut self, node_id: i32, host: &mut dyn AiHost) {
        let found = self
            .presents
            .iter()
            .find(|(_, pr)| pr.node_id == node_id)
            .map(|(&id, _)| id);
        let Some(pid) = found else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                512,
                6980,
                "Internal error 07391",
                "",
                "",
            ));
            return;
        };
        self.destroy_present(pid, host);
    }

    /// Immediately picks up `present_id` for `player_id` (`Ai_PickPresent` caller).
    pub fn pick_present(&mut self, player_id: PlayerId, present_id: u32, host: &mut dyn AiHost) {
        let p_ok = self.check_player_id(player_id, 6853, host);
        let pr_opt = self.presents.get(&present_id).cloned();
        if pr_opt.is_none() {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                6854,
                "Invalid id",
                "PresentId",
                "()",
            ));
        }
        if !p_ok {
            return;
        }
        let Some(pr) = pr_opt else {
            return;
        };
        if (pr.state_flags & 0xF0) != 16 {
            self.human_finished(host);
        }
        if (pr.state_flags & 128) != 0 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                6870,
                "pickPresent called for a parked car",
                "",
                "",
            ));
            return;
        }
        if (pr.state_flags & 32) != 0
            && let Some(mut veh) = self
                .presents
                .get_mut(&present_id)
                .and_then(|p| p.vehicle.take())
        {
            veh.id0 = pr.category_flags;
            if pr.active_flag == 0
                && let Some(first) = veh.orders.first_mut()
            {
                first.deadline = self.globals.last_event_time + first.route_duration;
            }
            let is_human = if let Some(pl) = self.players.get_mut(&player_id) {
                pl.trailer_vehicle = Some(veh);
                pl.is_local_human()
            } else {
                false
            };
            if is_human {
                self.drivers_list_carrying(player_id);
            }
        }
        if pr.trashbox_idx >= 0
            && let Some(tb) = self.trashboxes.get_mut(pr.trashbox_idx as usize)
        {
            tb.active_count -= 1;
        }
        self.destroy_present(present_id, host);
        self.player_check_goods(player_id);
        self.player_check_town_aa(player_id, host);
        host.on_apply_cargo(self);
    }

    /// Queues a `TaskKind::PickPresent` at the **front** of `TaskScheduler` (`Ai_PickPresentLater`).
    pub fn pick_present_later(
        &mut self,
        player_id: PlayerId,
        present_id: u32,
        host: &mut dyn AiHost,
    ) {
        let p_ok = self.check_player_id(player_id, 6935, host);
        let pr_opt = self.presents.get(&present_id).cloned();
        if pr_opt.is_none() {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                6936,
                "Invalid id",
                "PresentId",
                "()",
            ));
        }
        if !p_ok {
            return;
        }
        let Some(pr) = pr_opt else {
            return;
        };
        if (pr.state_flags & 0xF0) != 16 {
            self.human_finished(host);
        }
        if (pr.state_flags & 128) != 0 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                6952,
                "pickPresent called for a parked car",
                "",
                "",
            ));
        } else {
            let due = self.globals.last_event_time;
            self.scheduler.push_front(ScheduledTask::one_shot(
                TaskKind::PickPresent {
                    player: player_id,
                    present_id,
                },
                due,
            ));
        }
    }

    /// Detaches `player_id`'s semitrailer into a roadside present (`Ai_LooseSemitrailer`).
    pub fn loose_semitrailer(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> Option<u32> {
        if !self.check_player_id(player_id, 6989, host) {
            return None;
        }
        let has_valid_trailer = self.players[&player_id]
            .trailer_vehicle
            .as_ref()
            .is_some_and(|t| t.vehicle_descr_idx != -1);
        if !has_valid_trailer {
            return None;
        }
        if self.players[&player_id].is_local_human() {
            self.keyed_list_refill(player_id);
        }
        let (trailer, pos_vec) = {
            let pl = self.players.get_mut(&player_id)?;
            let tr = pl.trailer_vehicle.take()?;
            let p = DVec3::new(pl.transform[9], pl.transform[10], pl.transform[11]);
            (tr, p)
        };
        let road_pos = self
            .road_net
            .get_position_id_all(pos_vec, |d| emit_spatial_diag(host, d));
        let mut state_flags = 32u32;
        let created_time = if trailer.orders.is_empty() {
            self.globals.present_counts[1] += 1;
            self.globals.last_event_time
        } else {
            self.globals.present_counts[3] += 1;
            state_flags |= 64;
            f64::MAX
        };
        let vr_handle = trailer.id0;
        let pr = Present {
            category_flags: vr_handle,
            state_flags,
            node_id: -1,
            pos: pos_vec,
            road_pos,
            created_time,
            active_flag: 1,
            vehicle: Some(trailer),
            ..Present::default()
        };
        let pid = self.insert_present(pr);
        host.on_present_changed(self, pid, true);
        self.player_check_goods(player_id);
        self.player_check_town_aa(player_id, host);
        Some(pid)
    }

    // -----------------------------------------------------------------------
    // Races & start grid

    /// True when fewer than `race_max_wait` (4) racers are waiting (`AI_FewWaiting`).
    #[must_use]
    pub fn few_waiting(&self) -> bool {
        self.waiting_players.len() < self.race_max_wait
    }

    /// Releases waiting racers to begin a race countdown (`AI_EndWaiting`).
    pub fn end_waiting(&mut self, host: &mut dyn AiHost) -> i32 {
        if self.globals.scenario != 0 {
            return 0;
        }
        if self.globals.b168 == 0 {
            return -1;
        }
        self.globals.b168 = 0;
        self.globals.i6e0 = 1;
        let waiting = self.waiting_players.clone();
        let now = self.globals.last_event_time;
        for pid in waiting {
            self.player_end_deal(pid, host);
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.d784 = now;
            }
        }
        0
    }

    /// Marks the human racer at checkpoint 1 during scenario 2 (`AI_MarkHuman`).
    pub fn mark_human(&mut self, id: i32) {
        if self.globals.scenario != 2 || id != 1 {
            return;
        }
        if let Some(h_id) = self.local_human_player().map(|h| h.id)
            && let Some(h) = self.players.get_mut(&h_id)
            && h.state == 5
        {
            h.dw716 = 1;
        }
    }

    /// Restarts the race wait timer when the human is not racing and `waiting_players` is empty
    /// (`Ai_RestartWaitTimer`).
    pub fn restart_wait_timer(&mut self, _host: &mut dyn AiHost) {
        let human_not_racing = self.local_human_player().is_some_and(|h| h.state != 5);
        if human_not_racing && self.waiting_players.is_empty() {
            self.globals.i6e0 = 3;
            self.globals.next_race_time = self.globals.last_event_time;
        }
    }

    /// Precomputes suffix leg costs across `check_point1..=check_point3` into `race_leg_costs`
    /// (`Ai_CalculateWeightsPerSubstate`).
    pub fn calculate_weights_per_substate(&mut self, host: &mut dyn AiHost) {
        let cp = [
            self.node_by_name("check_point1", host),
            self.node_by_name("check_point2", host),
            self.node_by_name("check_point3", host),
        ];
        if (self.globals.start_key == 1 || self.globals.start_key == 2)
            && let (Some(c0), Some(c1), Some(c2)) = (cp[0], cp[1], cp[2])
        {
            let nodes = [c0 as i32, c1 as i32, c2 as i32];
            for i in 0..9usize {
                let (a, b) = if self.globals.start_key == 1 {
                    (i % 3, (i + 1) % 3)
                } else {
                    ((3 - i % 3) % 3, (5 - i % 3) % 3)
                };
                let mut adapter = NetworkRouteAdapter {
                    road_net: &self.road_net,
                    route_tables: &mut self.route_tables,
                    host,
                };
                let cost = openkor_road::node_cost(&mut adapter, 0, nodes[a], nodes[b]).0;
                self.race_leg_costs[i] = cost;
            }
        }
        self.race_leg_costs[9] = 0.0;
        self.race_leg_costs[10] = 0.0;
        self.race_leg_costs[11] = 0.0;
        for i in (0..=10).rev() {
            self.race_leg_costs[i] += self.race_leg_costs[i + 1];
        }
    }

    /// Starts races once `globals.b168 != 0` (`Ai_StartRaces`).
    pub fn start_races(&mut self, host: &mut dyn AiHost) -> i32 {
        if self.globals.b168 == 0 {
            return -1;
        }
        let Some(h_id) = self.local_human_player().map(|h| h.id) else {
            return -1;
        };
        self.globals.b168 = 0;
        self.globals.i6e0 = 1;
        self.drop_orders_forfeit(h_id, host);
        self.player_check_goods(h_id);
        let now = self.globals.last_event_time;
        let waiting = self.waiting_players.clone();
        for pid in waiting {
            self.mark_player_listed(pid);
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.d784 = now;
                pl.refresh_flags();
            }
        }
        if let Some(h) = self.players.get_mut(&h_id) {
            h.state = 5;
            h.flags |= 0x4000;
            h.dw716 = 0;
            h.d784 = now;
        }
        self.clear_player_from_tail(h_id);
        if self.globals.scenario == 0 || self.globals.scenario == 1 {
            self.calculate_weights_per_substate(host);
            if let Some(cp_node) = self.node_by_name("check_point1", host) {
                self.player_go_to(h_id, PositionId::at_node(cp_node as i32), 1, host);
                let here = self.players[&h_id].pos;
                let len = {
                    let mut adapter = NetworkRouteAdapter {
                        road_net: &self.road_net,
                        route_tables: &mut self.route_tables,
                        host,
                    };
                    position_cost(
                        &mut adapter,
                        0,
                        here,
                        PositionId::at_node(cp_node as i32),
                        DEFAULT_NODE_SNAP_EPSILON,
                    )
                    .0
                };
                let leg = self
                    .race_leg_costs
                    .get(self.players[&h_id].dw716 as usize)
                    .copied()
                    .unwrap_or(0.0);
                if let Some(h) = self.players.get_mut(&h_id) {
                    h.d496 = -len - leg;
                }
            }
        }
        if let Some(h) = self.players.get_mut(&h_id) {
            h.refresh_flags();
        }
        self.globals.i164 = 0;
        for pl in self.players.values_mut() {
            pl.dirty_sync = true;
        }
        0
    }

    /// Periodic task `provideRacesRegular`: manages start-grid states `0`/`2`/`3` and places
    /// waiting racers at `start<start_key>_<n>` (`Ai_FillStartGrid`).
    pub fn fill_start_grid(&mut self, host: &mut dyn AiHost) {
        let now = self.globals.last_event_time;
        if self.globals.i6e0 == 2 && now - self.globals.d6d8 > self.globals.d6f8 {
            self.end_waiting(host);
            return;
        }
        if self.globals.i6e0 == 3 && now - self.globals.next_race_time > START_GRID_RESET_DELAY {
            self.globals.i6e0 = 0;
            self.set_start_key(1, host);
        }
        if self.globals.i6e0 != 0 {
            return;
        }
        let Some(first_human) = self.local_human_player().map(|h| h.id) else {
            return;
        };
        let start3_name = format!("start{}_3", self.globals.start_key);
        let Some(node3) = self.node_by_name(&start3_name, host) else {
            return;
        };
        if vec3_dist(self.camera_pos, self.road_net.nodes[node3].pos) < START_GRID_CAMERA_MIN_DIST {
            return;
        }
        if !self.few_waiting() {
            return;
        }
        while self.few_waiting() {
            let found = self
                .find_trade_partner(first_human, true, false, host)
                .or_else(|| self.find_trade_partner(first_human, true, true, host));
            let Some(pid) = found else {
                return;
            };
            self.player_clear_order_lists(pid);
            self.retire_player(pid);
            let n = self.waiting_players.len() as i32;
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.dw720 = (n - 1) as u32;
            }
            let slot_name = format!("start{}_{}", self.globals.start_key, n);
            let cp = self
                .node_by_name("check_point1", host)
                .map_or(-1, |i| i as i32);
            let sn = self.node_by_name(&slot_name, host).map_or(-1, |i| i as i32);
            self.player_place(pid, PositionId::at_node(sn), host);
            self.player_go_to(pid, PositionId::at_node(cp), 1, host);
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.state = 5;
                pl.flags |= 0x4000;
            }
            self.player_clear_deadline(pid);
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.refresh_flags();
            }
            if !self.few_waiting() {
                self.globals.i6e0 = 2;
                self.globals.b168 = 1;
                self.globals.d6d8 = self.globals.last_event_time;
                if let Some(h_pos) = self.local_human_player().map(|h| h.pos) {
                    let xn = self.node_by_name(&slot_name, host).map_or(-1, |i| i as i32);
                    let (_, cost) =
                        self.route_between_positions(0, h_pos, PositionId::at_node(xn), host);
                    let mut t = cost * 0.1;
                    if t > START_GRID_MAX_WAIT {
                        t = START_GRID_MAX_WAIT;
                    }
                    let mins = (t * (1.0 / 60.0)) as i32;
                    self.globals.d6f8 = f64::from(mins) * 60.0;
                    let fmt = self.message_text("RACES_TO_TAKE_PLACE_IN", host).to_owned();
                    let msg = format_c_f64(&fmt, self.globals.d6f8 * (1.0 / 60.0));
                    host.on_hud_message(&msg);
                }
            }
        }
    }

    fn race_cost_to_node(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> f64 {
        let node = self.player_node(player_id, host);
        let pos = self.players[&player_id].pos;
        let mut adapter = NetworkRouteAdapter {
            road_net: &self.road_net,
            route_tables: &mut self.route_tables,
            host,
        };
        position_cost(
            &mut adapter,
            0,
            pos,
            PositionId::at_node(node),
            DEFAULT_NODE_SNAP_EPSILON,
        )
        .0
    }

    /// Advances a racer to the next checkpoint across `check_point1..=3` / `finish<key>_<slot>`
    /// and updates `pl.d496` (`Ai_RaceNextCheckpoint`).
    pub fn race_next_checkpoint(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some((cp_count, kind, pos)) = self
            .players
            .get(&player_id)
            .map(|p| (p.dw716 as i32, p.kind, p.pos))
        else {
            return;
        };
        let cost = if cp_count > 9 {
            self.race_cost_to_node(player_id, host)
        } else {
            let c1 = self.node_by_name("check_point1", host);
            let c2 = self.node_by_name("check_point2", host);
            let c3 = self.node_by_name("check_point3", host);
            if let (Some(c1), Some(c2), Some(c3)) = (c1, c2, c3) {
                let v = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
                let forward = match self.globals.start_key {
                    1 => kind != 7,
                    2 => kind == 7,
                    _ => true,
                };
                let d1 = vec3_dist(v, self.road_net.nodes[c1].pos);
                let d2 = vec3_dist(v, self.road_net.nodes[c2].pos);
                let d3 = vec3_dist(v, self.road_net.nodes[c3].pos);
                let next_opt = if forward {
                    if d1 < 100.0 {
                        Some(c2 as i32)
                    } else if d2 < 100.0 {
                        Some(c3 as i32)
                    } else if d3 < 100.0 {
                        Some(c1 as i32)
                    } else {
                        None
                    }
                } else if d1 < 100.0 {
                    Some(c3 as i32)
                } else if d2 < 100.0 {
                    Some(c1 as i32)
                } else if d3 < 100.0 {
                    Some(c2 as i32)
                } else {
                    None
                };
                if let Some(mut next_node) = next_opt {
                    if cp_count == 9 {
                        let slot = self.players[&player_id].dw720 as i32 + 1;
                        let fname = format!("finish{}_{}", self.globals.start_key, slot);
                        if let Some(fn_idx) = self.node_by_name(&fname, host) {
                            next_node = fn_idx as i32;
                        }
                    }
                    let already_heading = self.players[&player_id]
                        .hops
                        .last()
                        .is_some_and(|h| h.node == next_node);
                    if already_heading {
                        self.race_cost_to_node(player_id, host)
                    } else {
                        if let Some(pl) = self.players.get_mut(&player_id) {
                            pl.hops.clear();
                            pl.dirty_sync = true;
                        }
                        self.player_go_to(player_id, PositionId::at_node(next_node), 1, host);
                        let c = self.race_cost_to_node(player_id, host);
                        if let Some(pl) = self.players.get_mut(&player_id) {
                            pl.dw716 = pl.dw716.wrapping_add(1);
                        }
                        c
                    }
                } else {
                    self.race_cost_to_node(player_id, host)
                }
            } else {
                self.race_cost_to_node(player_id, host)
            }
        };
        let cp_idx = self.players[&player_id].dw716 as usize;
        let leg = self.race_leg_costs.get(cp_idx).copied().unwrap_or(0.0);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.d496 = -cost - leg;
        }
    }

    /// Updates a scenario-2 racer's progress key `d496` toward `"finish1_1"` (via `"check1_1"`
    /// before checkpoint 1, `Race_UpdateProgress`).
    pub fn race_update_progress(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some(finish) = self.node_by_name("finish1_1", host) else {
            return;
        };
        let Some((cp, r)) = self
            .players
            .get(&player_id)
            .map(|p| (p.dw716, p.live_pos()))
        else {
            return;
        };
        let f_pos = self.road_net.nodes[finish].pos;
        if cp == 1 {
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.d496 = -vec3_dist(f_pos, r);
            }
            return;
        }
        let Some(check) = self.node_by_name("check1_1", host) else {
            return;
        };
        let c_pos = self.road_net.nodes[check].pos;
        let le = vec3_dist(c_pos, r);
        let lf = vec3_dist(c_pos, f_pos);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.d496 = -(le + lf);
        }
    }

    /// Updates a racing human's elapsed race time, disqualifying after 1800 s (`Ai_HumanRaceTick`).
    pub fn human_race_tick(&mut self, host: &mut dyn AiHost) {
        let Some((h_id, state, flags, start_t)) = self
            .local_human_player()
            .map(|h| (h.id, h.state, h.flags, h.d784))
        else {
            return;
        };
        if state != 5 {
            return;
        }
        let now = self.globals.last_event_time;
        let elapsed = if (flags & 0x4000) != 0 {
            let e = now - start_t;
            if let Some(h) = self.players.get_mut(&h_id) {
                h.d800 = e;
            }
            e
        } else {
            self.players[&h_id].d800
        };
        if elapsed > RACE_DAY_LIMIT {
            let _ = self.ai_player_event(h_id, 13, 0, host);
            self.human_finished(host);
        }
    }

    /// Disqualifies a racing human, clears marks, restarts wait timer, and checks bankruptcy
    /// (`Ai_HumanFinished`).
    pub fn human_finished(&mut self, host: &mut dyn AiHost) -> i32 {
        let Some((h_id, state)) = self.local_human_player().map(|h| (h.id, h.state)) else {
            return 0;
        };
        if state == 5 {
            self.player_stop_waiting(h_id);
            let msg = self.message_text("DISQUALIFIED", host).to_owned();
            host.on_hud_message(&msg);
            if self.players[&h_id].is_local_human() {
                self.players_reset_marks();
                if let Some(h) = self.players.get_mut(&h_id) {
                    h.dw516 = 0;
                    h.dw520 = 0;
                    h.last_reported_place = -1;
                }
            }
            if let Some(h) = self.players.get_mut(&h_id) {
                h.refresh_flags();
            }
        }
        self.restart_wait_timer(host);
        let now = self.globals.last_event_time;
        if let Some(h) = self.players.get_mut(&h_id) {
            h.d800 = now - h.d784;
            if self.globals.scenario == 0 {
                h.dw528 = 0;
            }
        }
        self.player_check_bankrupt(h_id);
        0
    }

    // -----------------------------------------------------------------------
    // Cheat codes

    /// Executes retail AI cheat codes: `2` clears active obstacles (`AI_RunActive`); `3` grants
    /// `50000` cash and a 720 s arrival license to the local human (`Ai_CheatCode`).
    pub fn cheat_code(&mut self, code: i32, host: &mut dyn AiHost) {
        if code == 2 {
            self.run_active_obstacles(host);
        } else if code == 3
            && let Some(h_id) = self.local_human_player().map(|h| h.id)
        {
            if let Some(h) = self.players.get_mut(&h_id) {
                h.money += CHEAT_CASH_GRANT;
            }
            self.add_arrivals(h_id, 720.0, 1);
        }
    }

    // -----------------------------------------------------------------------
    // Multiplayer wire codecs and handlers (`991` / `992` / `994`)

    /// Encodes a full `PLYD` player snapshot (`Player_Save`) for message `991`.
    #[must_use]
    pub fn encode_player_net_save(&self, player_id: PlayerId) -> Option<Vec<u8>> {
        let pl = self.players.get(&player_id)?;
        Some(self.build_player_chunk(pl).encode_payload())
    }

    /// Peeks the player name from a raw `MSG_PLAYER_STATE (992)` payload without mutating world state.
    pub fn peek_player_net_savex_name(data: &[u8]) -> Option<String> {
        let mut seq = 0u32;
        read_player_name(data, &mut seq).ok().map(|(name, _)| name)
    }

    /// Encodes a per-tick `Player_SaveX` payload for message `992`: full `PLYD(DSST, NBLK)` when
    /// dirty or `flags`/`state` changed (updating sync cache), else compact `PLYX`.
    pub fn encode_player_net_savex(&mut self, player_id: PlayerId) -> Option<Vec<u8>> {
        let pl = self.players.get_mut(&player_id)?;
        let need_nblk =
            pl.dirty_sync || pl.last_synced_flags != pl.flags || pl.last_synced_state != pl.state;
        let chunk = if need_nblk {
            let nblk = NblkChunk {
                dw84: pl.kind as u32,
                dw88: pl.flags,
                dw92: pl.state as u32,
                pos32: pl.pos,
                d328: pl.target_speed as f32,
                d496: pl.d496 as f32,
                b504: pl.flag_504,
                dw712: pl.dw712,
                dw720: pl.dw720,
                waypoints16: pl.hops.clone(),
                dw716: pl.dw716,
                d784: pl.d784 as f32,
                d800: pl.d800 as f32,
            };
            pl.dirty_sync = false;
            pl.last_synced_flags = pl.flags;
            pl.last_synced_state = pl.state;
            PlayerChunk {
                name: pl.name.clone(),
                recovered_legacy_name: pl.recovered_legacy_name,
                body: PlayerBody::Plyd(vec![
                    PlydSubchunk::Dsst(pl.route_targets.clone()),
                    PlydSubchunk::Nblk(nblk),
                ]),
            }
        } else {
            let wire = PlayerXWire {
                i88: pl.flags as i32,
                m_24: pl.pos.flags as i16,
                node: pl.pos.node as i16,
                road: pl.pos.road as i16,
                t: pl.pos.t as f32,
                segment: pl.pos.segment as i16,
                object: pl.pos.object as i16,
                m_28: pl.pos.m_28 as i16,
                d328: pl.target_speed as f32,
                d496: pl.d496 as f32,
                b504: pl.flag_504,
                b720: pl.dw720 as u8,
                b716: pl.dw716 as u8,
            };
            PlayerChunk {
                name: pl.name.clone(),
                recovered_legacy_name: pl.recovered_legacy_name,
                body: PlayerBody::Plyx(wire),
            }
        };
        Some(chunk.encode_payload())
    }

    /// Applies a decoded network [`PlayerChunk`] onto existing `player_id` **in place without
    /// `saved_now` timestamp rebasing** (`Player_Load` inside `Ai_NetMessage`).
    pub fn apply_player_net_chunk(
        &mut self,
        player_id: PlayerId,
        chunk: PlayerChunk,
        host: &mut dyn AiHost,
    ) {
        if !self.players.contains_key(&player_id) {
            return;
        }
        self.apply_player_body(player_id, chunk.body, host);
    }

    fn incoming_chunk_flags(chunk: &PlayerChunk) -> Option<u32> {
        match &chunk.body {
            PlayerBody::Plyx(w) => Some(w.i88 as u32),
            PlayerBody::Plyd(subs) => {
                let mut f = None;
                for sub in subs {
                    match sub {
                        PlydSubchunk::Nblk(n) => f = Some(n.dw88),
                        PlydSubchunk::Sblk(s) => f = Some(s.dw88),
                        _ => {}
                    }
                }
                f
            }
        }
    }

    fn apply_foreign_flag_for(&mut self, player_id: PlayerId) {
        let Some(local_id) = self.net_machines.local_station_id() else {
            return;
        };
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.flags = apply_foreign_flag(pl.flags, pl.dw712, local_id);
        }
    }

    /// Assigns station ownership and broadcasts a new player via message `991` (`Net_SendPlayer`).
    pub fn net_send_player(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if !self.globals.network_mode {
            return;
        }
        let Some((kind, flags)) = self.players.get(&player_id).map(|p| (p.kind, p.flags)) else {
            return;
        };
        let Some(assigned) = self.net_machines.assign_player_station(kind, flags) else {
            return;
        };
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.dw712 = assigned.station_id;
            pl.flags = assigned.flags;
        }
        if let Some(body) = self.encode_player_net_save(player_id) {
            let mut payload = Vec::with_capacity(4 + body.len());
            payload.extend_from_slice(&NET_PROTOCOL_VERSION.to_le_bytes());
            payload.extend_from_slice(&body);
            host.on_net_send(991, &payload);
        }
    }

    /// Broadcasts every non-foreign player's state via message `992` (`Net_AddPlayerStates`).
    pub fn net_add_player_states(&mut self, host: &mut dyn AiHost) {
        if !self.globals.network_mode || !self.net_tick_enabled {
            return;
        }
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            if self
                .players
                .get(&pid)
                .is_none_or(|p| (p.flags & 0x100) != 0)
            {
                continue;
            }
            if let Some(payload) = self.encode_player_net_savex(pid) {
                host.on_net_send(992, &payload);
            }
        }
    }

    /// Handles incoming multiplayer AI messages `991..=999` (`Ai_NetMessage`).
    ///
    /// Returns `true` when `msg_id` is in the AI message range (`991..=999`). Malformed or
    /// truncated payloads fail closed without panicking.
    pub fn net_handle_message(&mut self, msg_id: i32, data: &[u8], host: &mut dyn AiHost) -> bool {
        let Some(kind) = classify_net_message(msg_id) else {
            return false;
        };
        if !self.globals.world_loaded {
            host.on_diagnostic(NetDiagnostic::SubsystemNotInitialized.to_ai_diagnostic(""));
        }
        match kind {
            NetMessageKind::SetHost => {
                if data.len() < 4 {
                    return true;
                }
                let key = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
                let _ = self
                    .net_machines
                    .select_host_by_id(key, self.globals.is_host, |diag| {
                        host.on_diagnostic(diag.to_ai_diagnostic(""));
                    });
            }
            NetMessageKind::NewPlayer => {
                if data.len() < 4 {
                    return true;
                }
                let ver = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
                if !is_compatible_net_version(ver) {
                    host.on_diagnostic(NetDiagnostic::IncompatibleVersion.to_ai_diagnostic(""));
                }
                let rest = &data[4..];
                if let Some(nul) = rest.iter().position(|&b| b == 0) {
                    let peek_name = decode_cp1251(&rest[..nul]);
                    if self.find_player_by_name(&peek_name).is_some() {
                        host.on_diagnostic(
                            NetDiagnostic::PlayerAlreadyExists.to_ai_diagnostic(&peek_name),
                        );
                    }
                }
                let mut seq = 0u32;
                let Ok(chunk) = PlayerChunk::decode_payload(rest, &mut seq) else {
                    return true;
                };
                let pid = self.add_player(chunk.name.clone());
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.recovered_legacy_name = chunk.recovered_legacy_name;
                }
                self.apply_player_net_chunk(pid, chunk, host);
                self.apply_foreign_flag_for(pid);
                self.register_player(pid);
                self.emit_player_created_events(pid, host);
                if should_retire_on_join(self.globals.scenario) {
                    self.retire_player(pid);
                }
            }
            NetMessageKind::PlayerState => {
                let mut seq = 0u32;
                let Ok(chunk) = PlayerChunk::decode_payload(data, &mut seq) else {
                    if let Ok((name, _)) = read_player_name(data, &mut seq)
                        && self.find_player_by_name(&name).is_none()
                    {
                        host.on_diagnostic(NetDiagnostic::PlayerNotFound.to_ai_diagnostic(&name));
                    }
                    return true;
                };
                let Some(existing_id) = self.find_player_by_name(&chunk.name) else {
                    host.on_diagnostic(NetDiagnostic::PlayerNotFound.to_ai_diagnostic(&chunk.name));
                    return true;
                };
                let existing_flags = self.players[&existing_id].flags;
                if let Some(incoming_flags) = Self::incoming_chunk_flags(&chunk)
                    && should_finish_racing_on_sync(existing_flags, incoming_flags)
                {
                    self.finish_racing_player(existing_id, host);
                }
                self.apply_player_net_chunk(existing_id, chunk, host);
                self.apply_foreign_flag_for(existing_id);
            }
            NetMessageKind::Reserved(_) => {}
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use openkor_road::{
        RoadEdgeGeom, RoadNetwork, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom,
    };

    use super::*;
    use crate::drivers::CARGO_ITEM_SLOTS;
    use crate::host::NullAiHost;
    use crate::world::types::PlayerOrder;
    use crate::world::types::{
        Ambush, CardinalDir, DriverRole, Merchandise, ModuleRecord, NameEntry, NodeEvent, NodeMeta,
        Obstacle, ResourceEntry, ResourceOption, SwitchBinding, Town, TownEntry, TrashboxDescr,
        VehicleClass, VehicleDescr,
    };

    fn make_law_world() -> (AiWorld, NullAiHost) {
        let mut net = RoadNetwork::new();
        net.rooms.push(RoomGeom {
            name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            objects: Vec::new(),
            edges: Vec::new(),
        });
        let coords = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(300.0, 0.0, 0.0),
            DVec3::new(1000.0, 0.0, 0.0),
            DVec3::new(1800.0, 0.0, 0.0),
            DVec3::new(2600.0, 0.0, 0.0),
            DVec3::new(3400.0, 0.0, 0.0),
            DVec3::new(4200.0, 0.0, 0.0),
        ];
        for pos in coords {
            net.nodes.push(RoadNodeGeom {
                pos,
                flags: 64 | 1 | 2,
                room_id: 0,
                module_id: 0,
                room_name: Some("r0".to_owned()),
                module_name: Some("m0".to_owned()),
                edges_out: Vec::new(),
                edges_in: Vec::new(),
            });
        }
        let mut eid = 0i32;
        for i in 0..(coords.len() - 1) {
            for &(a, b) in &[(i, i + 1), (i + 1, i)] {
                let mut obj = RoadObjectGeom::new(
                    0,
                    0,
                    RoadObjectShape::from_polyline(vec![coords[a], coords[b]]),
                );
                obj.flags = 128;
                net.edges.push(RoadEdgeGeom {
                    id: eid,
                    from_node: a as i32,
                    to_node: b as i32,
                    objects: vec![obj],
                    ..RoadEdgeGeom::default()
                });
                net.nodes[a].edges_out.push(eid);
                net.nodes[b].edges_in.push(eid);
                eid += 1;
            }
        }
        net.finish_network();
        net.collect_room_edges();

        let mut world = AiWorld::new();
        world.road_net = net;
        world.modules.push(ModuleRecord {
            name: "m0".to_owned(),
            index: 0,
            total_len: 4200.0,
        });
        let names = [
            "check_point1",
            "check_point2",
            "check_point3",
            "start1_1",
            "start1_2",
            "start1_3",
            "start1_4",
        ];
        world.node_meta = names
            .iter()
            .map(|&n| NodeMeta {
                name: n.to_owned(),
                ..NodeMeta::default()
            })
            .collect();
        for (i, m) in world.node_meta.iter().enumerate() {
            world.node_name_map.insert(m.name.clone(), i);
        }
        world.messages = vec![
            ("VIOLATION_WRONG_SIDE".to_owned(), "Wrong side".to_owned()),
            ("VIOLATION_REVERSE_GEAR".to_owned(), "Reverse".to_owned()),
            (
                "VIOLATION_ILLEGAL_PARKING".to_owned(),
                "Illegal parking".to_owned(),
            ),
            (
                "VIOLATION_CROSSING_FULL_LINE".to_owned(),
                "Full line".to_owned(),
            ),
            (
                "VIOLATION_CHANGING_LANE".to_owned(),
                "Changing lane".to_owned(),
            ),
            ("VIOLATION_NEGLIGENCE".to_owned(), "Negligence".to_owned()),
            ("FINE_IM".to_owned(), "Illegal %.0f".to_owned()),
            ("FINE_ACCIDENT".to_owned(), "Accident %.0f".to_owned()),
            ("FINE_SPEEDING".to_owned(), "Speeding %.0f".to_owned()),
            ("FINE_RED_LIGHT".to_owned(), "RedLight %.0f".to_owned()),
            ("FINE_BRIBERY".to_owned(), "Bribery %.0f".to_owned()),
            ("FINE_STOLEN".to_owned(), "Stolen %.0f".to_owned()),
            (
                "RACES_TO_TAKE_PLACE_IN".to_owned(),
                "Races in %.0f min".to_owned(),
            ),
            ("RACE_WIN".to_owned(), "Race win".to_owned()),
            ("STATE_BORDER".to_owned(), "Border crossed".to_owned()),
        ];
        world.resources = (0..CARGO_ITEM_SLOTS)
            .map(|i| ResourceEntry {
                id: format!("res{i}"),
                options: vec![ResourceOption {
                    label: "base".to_owned(),
                    factor: 0.0,
                }],
            })
            .collect();
        world.merchandise = vec![Merchandise {
            id: "CARGO_0".to_owned(),
            weight_per_unit: 10.0,
            volume_per_unit: 5.0,
            base_price: 0.2,
            max_price: 400.0,
            flags: 16,
            fragility: 0.5,
            category: 1,
            price_scale: 1.0,
            display_name: "Cargo 0".to_owned(),
        }];
        world.vehicles = vec![
            VehicleDescr {
                index: 0,
                id: "TRUCK_0".to_owned(),
                class: VehicleClass::Lorry,
                owner_kind: 2,
                tech_type_idx: 0,
                weight_param: 20_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![1, 2],
                ..VehicleDescr::default()
            },
            VehicleDescr {
                index: 1,
                id: "SEMI_0".to_owned(),
                class: VehicleClass::Semitrailer,
                owner_kind: 2,
                tech_type_idx: 1,
                weight_param: 12_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![1, 2],
                ..VehicleDescr::default()
            },
        ];
        world.names = vec![NameEntry {
            name: "Driver0".to_owned(),
            sex: DriverSex::Male,
            role: DriverRole::Trucker,
            skill_a: 0.5,
            skill_b: 0.5,
            ..NameEntry::default()
        }];
        world.towns = vec![
            Town {
                name: "t0".to_owned(),
                title: "Town 0".to_owned(),
                sort_key: 0,
                entries: vec![TownEntry {
                    node_id: 0,
                    flags: 1,
                    slot0: None,
                    slot1: None,
                }],
                merchandise_ids: vec![0],
                town_costs: vec![0.0, 300.0],
                unload_node: 0,
                primary_node: 0,
                ..Town::default()
            },
            Town {
                name: "t1".to_owned(),
                title: "Town 1".to_owned(),
                sort_key: 1,
                entries: vec![TownEntry {
                    node_id: 1,
                    flags: 1,
                    slot0: None,
                    slot1: None,
                }],
                merchandise_ids: vec![0],
                town_costs: vec![300.0, 0.0],
                unload_node: 1,
                primary_node: 1,
                ..Town::default()
            },
        ];
        world.trashboxes = vec![
            TrashboxDescr {
                id: "tb_park".to_owned(),
                model_name: "m_park".to_owned(),
                kind: TrashboxKind::Parked,
                model_idx: 10,
                variant: 1,
                active_count: 0,
            },
            TrashboxDescr {
                id: "tb_fuel".to_owned(),
                model_name: "m_fuel".to_owned(),
                kind: TrashboxKind::Fuel,
                model_idx: 11,
                variant: 2,
                active_count: 0,
            },
            TrashboxDescr {
                id: "tb_cont".to_owned(),
                model_name: "m_cont".to_owned(),
                kind: TrashboxKind::Container,
                model_idx: 12,
                variant: 3,
                active_count: 0,
            },
            TrashboxDescr {
                id: "tb_rw".to_owned(),
                model_name: "m_rw".to_owned(),
                kind: TrashboxKind::Roadwork,
                model_idx: 13,
                variant: 4,
                active_count: 0,
            },
        ];
        world.globals.last_event_time = 200.0;
        world.globals.world_loaded = true;
        let mut host = NullAiHost {
            game_time: 200.0,
            ai_event_return: 1,
            ..NullAiHost::new()
        };
        host.car_type_costs.insert(0, (500.0, 500.0));
        host.car_type_costs.insert(1, (800.0, 800.0));
        (world, host)
    }

    #[test]
    fn node_pass_law_bribe_clean_violation_overwrite_mafia_and_chase() {
        let (mut world, mut host) = make_law_world();
        let human = world.add_player("human");
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.money = 50_000.0;
            h.pos = PositionId::at_node(0);
            h.primary_vehicle = Some(new_driver_vehicle(0));
        }

        // on_node_pass: StateBorder clears traffic fines; sign event gates on direction & 8 s cooldown.
        world.node_meta[1].event = Some(NodeEvent {
            kind: NodeEventKind::StateBorder,
            dir: CardinalDir::East,
            dir_vec: DVec3::new(1.0, 0.0, 0.0),
            name: "STATE_BORDER".to_owned(),
            last_trigger_time: 0.0,
        });
        world.players.get_mut(&human).unwrap().law.tail.d40 = 250.0;
        world.on_node_pass(human, 1, DVec3::new(1.0, 0.0, 0.0), &mut host);
        assert_eq!(world.players[&human].law.tail.d40, 0.0);

        world.node_meta[2].event = Some(NodeEvent {
            kind: NodeEventKind::Unconditional,
            dir: CardinalDir::East, // +X
            dir_vec: DVec3::new(1.0, 0.0, 0.0),
            name: "Welcome East".to_owned(),
            last_trigger_time: 0.0,
        });
        host.hud_messages.clear();
        // Opposite direction (-X) does NOT emit sign text.
        world.on_node_pass(human, 2, DVec3::new(-1.0, 0.0, 0.0), &mut host);
        assert!(host.hud_messages.is_empty());
        // Matching direction (+X) emits sign text and sets cooldown.
        world.on_node_pass(human, 2, DVec3::new(1.0, 0.0, 0.0), &mut host);
        assert_eq!(host.hud_messages, vec!["Welcome East".to_owned()]);
        // Within 8 s cooldown, message does not repeat.
        world.globals.last_event_time = 205.0;
        world.on_node_pass(human, 2, DVec3::new(1.0, 0.0, 0.0), &mut host);
        assert_eq!(host.hud_messages.len(), 1);

        // DEV-019: fine_violation_text accumulates every active bit in ascending order with '\n'.
        assert_eq!(world.fine_violation_text(0, &mut host), "");
        assert_eq!(
            world.fine_violation_text(1 | 8, &mut host),
            "Wrong side\nFull line\n"
        );
        assert_eq!(
            world.fine_violation_text(1 | 16 | 32, &mut host),
            "Wrong side\nChanging lane\nNegligence\n"
        );
        assert_eq!(
            world.fine_violation_text(1 | 2 | 4 | 8 | 16 | 32, &mut host),
            "Wrong side\nReverse\nIllegal parking\nFull line\nChanging lane\nNegligence\n"
        );

        // clean_before_law: single accident offense -> banner 14 with all active violation lines.
        {
            let h = world.players.get_mut(&human).unwrap();
            h.law.cglt0.d0 = 300.0;
            h.law.cglt0.i8 = 2 | 4;
        }
        host.event_banners.clear();
        world.clean_before_law(human, &mut host);
        assert_eq!(
            host.event_banners,
            vec![(14, 300.0, "Reverse\nIllegal parking\n".to_owned())]
        );
        assert_eq!(world.players[&human].law.cglt0.d0, 0.0);

        // clean_before_law: multiple offenses -> banner 15 with combined lines.
        {
            let h = world.players.get_mut(&human).unwrap();
            h.law.tail.d40 = 150.0;
            h.law.tail.d48 = 200.0;
        }
        host.event_banners.clear();
        world.clean_before_law(human, &mut host);
        assert_eq!(host.event_banners.len(), 1);
        assert_eq!(host.event_banners[0].0, 15);
        assert_eq!(host.event_banners[0].1, 350.0);
        assert!(host.event_banners[0].2.contains("Speeding 150"));
        assert!(host.event_banners[0].2.contains("RedLight 200"));

        // offer_bribe to police: corrupt cop (`rank_id & 1 != 0`) accepts (rc=0) and clears police
        // fines; honest cop (`rank_id & 1 == 0`) refuses (rc=2), adds bribery fine, and queues 2 s Bribe task.
        let cop = world.add_player("cop");
        {
            let c = world.players.get_mut(&cop).unwrap();
            c.kind = 5;
            c.place_id = 0;
            c.pos = PositionId::at_node(0);
            c.world_pos = DVec3::new(10.0, 0.0, 0.0);
        }
        world.names[0].rank_id = 1; // corrupt cop accepts (fine 500 > 200 base threshold)
        world.players.get_mut(&human).unwrap().law.tail.d40 = 500.0;
        world.players.get_mut(&human).unwrap().money = 50_000.0;
        assert_eq!(world.offer_bribe(human, cop, 1, &mut host), 0);
        assert_eq!(world.players[&human].law.tail.d40, 0.0);

        world.names[0].rank_id = 0; // honest cop refuses and schedules Bribe (+2 s)
        world.players.get_mut(&human).unwrap().law.tail.d40 = 500.0;
        assert_eq!(world.offer_bribe(human, cop, 1, &mut host), 2);
        assert!(world.players[&human].law.tail.d56 >= BRIBE_FINE_LAW);
        assert!(world.scheduler.tasks.iter().any(
            |t| matches!(t.kind, TaskKind::Bribe { player } if player == human)
                && (t.due - (world.globals.last_event_time + 2.0)).abs() < 1e-9
        ));

        // mafia_attack: (a) cargo value > debt -> seize cargo + banner 21 + tail Forfeit (+8 s);
        // (b) cargo value <= debt -> deduct fine + banner 20.
        {
            let h = world.players.get_mut(&human).unwrap();
            h.law.cglt1.d0 = 100.0;
            h.primary_vehicle
                .as_mut()
                .unwrap()
                .orders
                .push(PlayerOrder {
                    cargo_id: 0,
                    dest_town: 1,
                    src_town: 0,
                    pos: PositionId::at_node(0),
                    quantity: 25.0, // value = sqrt(400*25)*10 = 1000 > 100
                    price: 500.0,
                    remaining_fraction: 0.0,
                    deadline: 900.0,
                    created: 100.0,
                    route_duration: 100.0,
                    order_kind: 1,
                    route_cost: 300.0,
                    player_refs: Vec::new(),
                    ref_count: 0,
                    slot_a: -1,
                    slot_b: -1,
                    seen_flag: -1,
                });
        }
        host.event_banners.clear();
        world.mafia_attack(human, &mut host);
        assert!(host.event_banners.iter().any(|&(id, _, _)| id == 21));
        assert!(world.scheduler.tasks.back().is_some_and(|t| matches!(
            t.kind,
            TaskKind::Forfeit { .. }
        )
            && (t.due - (world.globals.last_event_time + 8.0)).abs() < 1e-9));
        assert_eq!(world.players[&human].law.cglt1.d0, 0.0);

        // Case (b): empty cargo, debt 400 -> banner 20 + money deducted.
        let m_before = world.players[&human].money;
        world.players.get_mut(&human).unwrap().law.cglt1.d0 = 400.0;
        host.event_banners.clear();
        world.mafia_attack(human, &mut host);
        assert!(
            host.event_banners
                .iter()
                .any(|&(id, v, _)| id == 20 && v == 400.0)
        );
        assert_eq!(world.players[&human].money, m_before - 400.0);

        // update_chased_cars catches non-human target within 30 m.
        let victim = world.add_player("trucker_v");
        {
            let v = world.players.get_mut(&victim).unwrap();
            v.kind = 2;
            v.pos = PositionId::at_node(0);
            v.world_pos = DVec3::new(15.0, 0.0, 0.0);
        }
        world.players.get_mut(&cop).unwrap().chased_player = Some(victim);
        world.update_chased_cars(&mut host);
        assert_eq!(world.players[&cop].chased_player, None);
    }

    #[test]
    fn ambushes_obstacles_presents_races_and_cheats_match_retail() {
        let (mut world, mut host) = make_law_world();
        let human = world.add_player("human");
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.money = 10_000.0;
            h.pos = PositionId::at_node(0);
            h.primary_vehicle = Some(new_driver_vehicle(0));
            h.trailer_vehicle = Some(new_driver_vehicle(1));
        }
        world.camera_pos = DVec3::ZERO;

        // Ambush lights: set_ambush_active emits state = 0 on BOTH activate and deactivate,
        // while ambush_attack emits state = 1.
        let amb_cop = world.add_player("amb_cop");
        {
            let c = world.players.get_mut(&amb_cop).unwrap();
            c.kind = 5;
            c.pos = PositionId::at_node(1);
            c.world_pos = DVec3::new(300.0, 0.0, 0.0);
            c.primary_vehicle = Some(new_driver_vehicle(0));
        }
        world.ambushes.push(Ambush {
            name: "amb_p".to_owned(),
            kind: AmbushKind::Police,
            switch: SwitchBinding {
                module_idx: Some(0),
                switch_name: "sw_amb".to_owned(),
                value: false,
            },
            node_id: 1,
            pos: DVec3::new(300.0, 0.0, 0.0),
            allowed_levels: vec![1042],
            assigned_player: PlayerRef {
                id: Some(amb_cop),
                name: Some("amb_cop".to_owned()),
            },
            ..Ambush::default()
        });
        host.ambush_lights.clear();
        world.set_ambush_active(0, true, &mut host);
        assert_eq!(host.ambush_lights, vec![(true, 42, 0)]);
        host.ambush_lights.clear();
        world.set_ambush_active(0, false, &mut host);
        assert_eq!(host.ambush_lights, vec![(true, 42, 0)]);
        // Re-activate & re-assign cop, then trigger ambush_attack -> emits state = 1.
        world.set_ambush_active(0, true, &mut host);
        world.ambushes[0].assigned_player = PlayerRef {
            id: Some(amb_cop),
            name: Some("amb_cop".to_owned()),
        };
        world.players.get_mut(&amb_cop).unwrap().flags |= 0x80000;
        host.ambush_lights.clear();
        world.ambush_attack(amb_cop, &mut host);
        assert_eq!(host.ambush_lights, vec![(true, 42, 1)]);

        // Obstacles: activate_only_obstacle sets bit 64 on target road, clears bit 64 while
        // preserving bit 128 on others, and clears route tables.
        world.obstacles = vec![
            Obstacle {
                name: "obs0".to_owned(),
                switch: SwitchBinding {
                    module_idx: Some(0),
                    switch_name: "sw_obs0".to_owned(),
                    value: false,
                },
                node_a: 2,
                node_b: 3,
                road_id: 4,
                pos: DVec3::new(1000.0, 0.0, 0.0),
                text_a: "Blocked 0".to_owned(),
                text_b: "Clear 0".to_owned(),
                extra_nodes: Vec::new(),
            },
            Obstacle {
                name: "obs1".to_owned(),
                switch: SwitchBinding {
                    module_idx: Some(0),
                    switch_name: "sw_obs1".to_owned(),
                    value: false,
                },
                node_a: 4,
                node_b: 5,
                road_id: 8,
                pos: DVec3::new(2600.0, 0.0, 0.0),
                text_a: "Blocked 1".to_owned(),
                text_b: "Clear 1".to_owned(),
                extra_nodes: Vec::new(),
            },
        ];
        world.route_tables[0].push(vec![42u8]);
        world.activate_only_obstacle(0, &mut host);
        assert_eq!(world.road_net.edges[4].objects[0].flags, 128 | 64);
        assert_eq!(world.road_net.edges[8].objects[0].flags, 128);
        assert_eq!(world.route_tables[0][0][0], ROUTE_UNKNOWN);
        assert!(world.obstacles[0].switch.value);

        world.switch_obstacle_to_random(&mut host);
        assert!(world.first_active_obstacle().is_some());

        // Presents: place_presents across categories, pick_present_later pushes front,
        // loose_semitrailer detaches trailer and increments present_counts[1],
        // destroy_present_silently preserves trashbox.active_count.
        world.node_meta[2].name = "pos_hidden_1".to_owned();
        world.node_meta[3].name = "pos_base_1".to_owned();
        world.node_meta[4].name = "pos_road_1".to_owned();
        world.node_meta[5].name = "pos_parking_1".to_owned();
        world.globals.present_limits = [1, 1, 0, 1, 1];
        world.place_presents(0.0, &mut host);
        assert_eq!(world.globals.present_counts[0], 1); // fuel (16)
        assert_eq!(world.globals.present_counts[1], 1); // semitrailers (32)
        assert_eq!(world.globals.present_counts[3], 1); // missions (96)
        assert_eq!(world.globals.present_counts[4], 1); // parkings (128)
        assert!(host.loading_steps >= 4);

        let fuel_pr = *world
            .presents
            .iter()
            .find(|(_, pr)| (pr.state_flags & 0xF0) == 16)
            .unwrap()
            .0;
        let fuel_tb_before = world.trashboxes[1].active_count;
        assert_eq!(fuel_tb_before, 1);

        // pick_present_later inserts at front of task queue.
        world
            .scheduler
            .push(ScheduledTask::periodic(TaskKind::FormOrders, 500.0, 10.0));
        world.pick_present_later(human, fuel_pr, &mut host);
        assert!(matches!(
            world.scheduler.tasks.front().map(|t| t.kind),
            Some(TaskKind::PickPresent { player, present_id })
                if player == human && present_id == fuel_pr
        ));

        // destroy_present_silently does NOT decrement trashbox.active_count.
        world.destroy_present_silently(fuel_pr, &mut host);
        assert_eq!(world.trashboxes[1].active_count, fuel_tb_before);

        // loose_semitrailer creates stray trailer present and clears human.trailer_vehicle.
        let semi_pr = world
            .loose_semitrailer(human, &mut host)
            .expect("stray semi");
        assert!(world.players[&human].trailer_vehicle.is_none());
        assert!(world.presents.contains_key(&semi_pr));
        world.destroy_present(semi_pr, &mut host);
        assert!(
            host.present_changes
                .iter()
                .any(|&(id, added)| id == semi_pr && !added)
        );

        // Races: start_races + fill_start_grid + race_next_checkpoint + human_race_tick.
        world.globals.b168 = 1;
        assert_eq!(world.start_races(&mut host), 0);
        assert_eq!(world.players[&human].state, 5);
        assert_ne!(world.players[&human].flags & 0x4000, 0);
        world.race_next_checkpoint(human, &mut host);
        world.human_race_tick(&mut host);

        // Cheats: cheat_code(3) adds +50_000, cheat_code(2) clears active obstacles (`AI_RunActive`).
        let m0 = world.players[&human].money;
        world.cheat_code(3, &mut host);
        assert_eq!(world.players[&human].money, m0 + CHEAT_CASH_GRANT);
        world.set_obstacle_active(0, true, &mut host);
        assert!(world.obstacles[0].switch.value);
        let rng_before_cheat2 = world.world_rng;
        world.cheat_code(2, &mut host);
        assert!(!world.obstacles[0].switch.value);
        assert_eq!(world.world_rng, rng_before_cheat2);
    }

    #[test]
    fn review_fixes_road_far_obstacle_500_and_present_order_timestamps() {
        let (mut world, mut host) = make_law_world();
        world.globals.last_event_time = 450.0;
        world.camera_pos = DVec3::ZERO;

        // #7: `road_random_far_position` exits on 1 draw when point is < 400 m (retail
        // leaves outer `flags == 0` when `< 400.0`).
        let mut expected_rng = world.world_rng;
        let _ = rng_next_raw(&mut expected_rng); // road_random_position draws exactly 1 value
        let pos = world.road_random_far_position(&mut host);
        assert!(pos.road >= 0);
        assert_eq!(world.world_rng, expected_rng);

        // #9: `obstacle_far_from_500` checks `local_human_player().transform[9..12]`, returning
        // `true` when no human exists even if `camera_pos` is right on the obstacle.
        world.obstacles.push(crate::world::types::Obstacle {
            name: "obs_500".to_owned(),
            pos: DVec3::new(100.0, 0.0, 0.0),
            ..Default::default()
        });
        world.camera_pos = world.obstacles[0].pos;
        assert!(world.obstacle_far_from_500(Some(0)));
        let human = world.add_player("human_obs");
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.transform[9] = world.obstacles[0].pos.x + 10.0;
            h.transform[10] = world.obstacles[0].pos.y;
            h.transform[11] = world.obstacles[0].pos.z;
            h.primary_vehicle = Some(new_driver_vehicle(0));
            h.money = 50_000.0;
        }
        assert!(!world.obstacle_far_from_500(Some(0)));
        world.players.get_mut(&human).unwrap().transform[9] = world.obstacles[0].pos.x + 600.0;
        assert!(world.obstacle_far_from_500(Some(0)));

        // #8: `place_presents` loaded road trailers & `load_present` hidden cargo initialize
        // `PlayerOrder` via `OrderRecord::construct(now)` (`created == now`, `route_duration == 900`).
        world.node_meta[4].name = "pos_road_1".to_owned();
        world.globals.present_limits[3] = 1;
        world.place_presents(0.0, &mut host);
        let mission_pr = world
            .presents
            .values()
            .find(|p| (p.state_flags & 0xF0) == 96)
            .expect("mission present created");
        let mission_ord = &mission_pr.vehicle.as_ref().expect("mission vehicle").orders[0];
        assert_eq!(mission_ord.created, 450.0);
        assert_eq!(mission_ord.deadline, 450.0 + 900.0);

        let hidden_pr = world.insert_present(Present {
            state_flags: 64,
            road_pos: PositionId::at_node(0),
            pos: DVec3::ZERO,
            order_node: Some(OrderTemplateNode {
                cargo_id: 0,
                illegal_cargo_id: u32::MAX,
                disguised_cargo_id: u32::MAX,
                dest_town: 1,
                reserved0: 0,
                reserved1: 0,
                duration: 300.0,
                timestamp: 450.0,
            }),
            ..Present::default()
        });
        let mut order_out = -1;
        assert_eq!(
            world.load_present(human, hidden_pr, &mut order_out, &mut host),
            0
        );
        let loaded_ord = &world.players[&human]
            .primary_vehicle
            .as_ref()
            .unwrap()
            .orders[0];
        assert_eq!(loaded_ord.created, 450.0);
        assert_eq!(loaded_ord.route_duration, 900.0);
        assert_eq!(loaded_ord.deadline, 450.0 + 300.0);
    }

    #[test]
    fn multiplayer_991_992_994_in_place_no_rebase_and_fail_closed() {
        let (mut host_world, mut host_h) = make_law_world();
        host_world.globals.network_mode = true;
        host_world.globals.is_host = true;
        host_world.net_tick_enabled = true;
        host_h.net_peers = (100, vec![200]);
        host_world.net_list_machines(&mut host_h);

        let (mut peer_world, mut peer_h) = make_law_world();
        peer_world.globals.network_mode = true;
        peer_world.globals.is_host = false;
        peer_world.globals.saved_now = 999.0; // must NOT rebase incoming 991/992 timestamps!
        peer_world.globals.last_event_time = 5000.0;
        peer_h.game_time = 5000.0;
        peer_h.net_peers = (200, vec![100]);
        peer_world.net_list_machines(&mut peer_h);

        // Message 994 announces host station 100 to peer.
        assert!(peer_world.net_handle_message(994, &100u32.to_le_bytes(), &mut peer_h));
        assert_eq!(peer_world.net_machines.host_index(), Some(0));
        // Unknown host emits diagnostic 116; host receiving 994 emits 110.
        assert!(peer_world.net_handle_message(994, &999u32.to_le_bytes(), &mut peer_h));
        assert!(peer_h.diagnostics.iter().any(|d| d.line == 116));
        assert!(host_world.net_handle_message(994, &200u32.to_le_bytes(), &mut host_h));
        assert!(host_h.diagnostics.iter().any(|d| d.line == 110));

        // Message 991: host creates and broadcasts a racing AI player with specific deal_time.
        let p_host = host_world.add_player("net_racer");
        {
            let p = host_world.players.get_mut(&p_host).unwrap();
            p.kind = 2;
            p.state = 5;
            p.flags = 0x4000;
            p.deal_time = 1234.5;
            p.d784 = 250.0;
            p.pos = PositionId::at_node(1);
            p.dirty_sync = true;
            p.primary_vehicle = Some(new_driver_vehicle(0));
        }
        host_h.net_sends.clear();
        host_world.net_send_player(p_host, &mut host_h);
        let (_, payload_991) = host_h
            .net_sends
            .iter()
            .find(|(id, _)| *id == 991)
            .expect("991 sent")
            .clone();

        // Peer receives 991 -> creates player in place with NO saved_now timestamp rebasing,
        // assigns foreign bit 0x100 appropriately, emits events 1 & 9.
        assert!(peer_world.net_handle_message(991, &payload_991, &mut peer_h));
        let p_peer = peer_world
            .find_player_by_name("net_racer")
            .expect("peer received player");
        assert_eq!(peer_world.players[&p_peer].deal_time, 1234.5);
        assert_eq!(peer_world.players[&p_peer].d784, 250.0);
        assert!(
            peer_h
                .ai_events
                .iter()
                .any(|&(id, k, _)| id == p_peer && k == 1)
        );
        assert!(
            peer_h
                .ai_events
                .iter()
                .any(|&(id, k, _)| id == p_peer && k == 9)
        );

        // Message 992 (dirty -> DSST + NBLK): clearing racing bit 0x4000 triggers finish_racing_player
        // and updates position without timestamp rebasing.
        host_world.players.get_mut(&p_host).unwrap().flags &= !0x4000;
        host_world.players.get_mut(&p_host).unwrap().target_speed = 27.5;
        host_world.players.get_mut(&p_host).unwrap().d784 = 260.0;
        let payload_992_nblk = host_world
            .encode_player_net_savex(p_host)
            .expect("992 nblk");
        assert!(peer_world.net_handle_message(992, &payload_992_nblk, &mut peer_h));
        assert_eq!(peer_world.players[&p_peer].target_speed, 27.5);
        assert_eq!(peer_world.players[&p_peer].d784, 260.0);

        // Message 992 (clean -> compact PLYX): preserves untouched money/deal_time while updating speed.
        host_world.players.get_mut(&p_host).unwrap().target_speed = 31.25;
        let payload_992_plyx = host_world
            .encode_player_net_savex(p_host)
            .expect("992 plyx");
        assert!(payload_992_plyx.len() < payload_992_nblk.len());
        assert!(peer_world.net_handle_message(992, &payload_992_plyx, &mut peer_h));
        assert_eq!(peer_world.players[&p_peer].target_speed, 31.25);
        assert_eq!(peer_world.players[&p_peer].deal_time, 1234.5);

        // Fail-closed malformed/truncated payloads & bad version / unknown player.
        assert!(!peer_world.net_handle_message(990, &[], &mut peer_h));
        assert!(peer_world.net_handle_message(991, &[1, 2], &mut peer_h));
        assert!(peer_world.net_handle_message(991, &[0, 0, 0, 0, b'X', 0], &mut peer_h));
        assert!(peer_h.diagnostics.iter().any(|d| d.line == 130));
        assert!(peer_world.net_handle_message(992, b"ghost\0bad", &mut peer_h));
        assert!(peer_h.diagnostics.iter().any(|d| d.line == 162));
        assert!(peer_world.net_handle_message(994, &[1], &mut peer_h));
    }

    #[test]
    fn clear_route_tables_invalidates_cached_road_edge_costs_for_obstacles() {
        use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom};

        let mut world = AiWorld::new();
        let mut host = NullAiHost::new();
        let mut net = openkor_road::RoadNetwork::new();
        net.rooms.push(RoomGeom {
            name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            ..RoomGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 0.0, 0.0),
            room_id: 0,
            module_id: 0,
            edges_out: vec![0],
            ..RoadNodeGeom::default()
        });
        net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(100.0, 0.0, 0.0),
            room_id: 0,
            module_id: 0,
            edges_in: vec![0],
            ..RoadNodeGeom::default()
        });
        let obj = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(100.0, 0.0, 0.0),
            ]),
        );
        net.edges.push(RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 1,
            objects: vec![obj],
            ..RoadEdgeGeom::default()
        });
        net.finish_network();
        world.road_net = net;
        world.obstacles.push(crate::world::types::Obstacle {
            name: "OBST_0".to_owned(),
            road_id: 0,
            ..crate::world::types::Obstacle::default()
        });

        let base_cost = world.road_net.edge_cost(0, 0, 0);
        assert!(base_cost.is_finite() && base_cost < 1e9);

        // Activating obstacle sets bit 64 on edge objects and clears cached edge costs so
        // Dijkstra recomputes the blocked cost instead of returning the stale cached cost.
        world.activate_only_obstacle(0, &mut host);
        let blocked_cost = world.road_net.edge_cost(0, 0, 0);
        assert!(blocked_cost > base_cost * 10.0);
    }

    #[test]
    fn get_present_data_populates_valid_order_info_for_supercargo_container() {
        use crate::world::types::{Merchandise, OrderTemplateNode, Present, Town};

        let mut world = AiWorld::new();
        let mut host = NullAiHost::default();
        world.towns.push(Town {
            title: "Borovoe".to_owned(),
            ..Town::default()
        });
        world.merchandise.push(Merchandise {
            display_name: "Tools".to_owned(),
            fragility: 0.35,
            ..Merchandise::default()
        });
        world.presents.insert(
            7,
            Present {
                id: 7,
                state_flags: 64,
                order_node: Some(OrderTemplateNode {
                    cargo_id: 0,
                    dest_town: 0,
                    duration: 180.0,
                    ..OrderTemplateNode::default()
                }),
                vehicle: None,
                ..Present::default()
            },
        );
        let pd = world
            .get_present_data(None, 7, &mut host)
            .expect("container present data");
        assert!(pd.order_info.valid, "container present must set valid=true");
        assert_eq!(pd.order_info.cargo_id, 0);
        assert_eq!(pd.order_info.dest_town, 0);
        assert_eq!(pd.order_info.cargo_name, "Tools");
        assert_eq!(pd.order_info.dest_town_title, "Borovoe");
        assert!((pd.order_info.fragility - 0.35).abs() < 1e-6);
    }

    #[test]
    fn foreign_remove_player_preserves_rng_and_peek_savex_extracts_name() {
        let (mut world, mut host) = make_law_world();
        let pid = world.add_player("RemotePeer".to_owned());
        world.players.get_mut(&pid).unwrap().flags |= 0x100;
        world.players.get_mut(&pid).unwrap().dirty_sync = true;

        let encoded = world.encode_player_net_savex(pid).expect("encode savex");
        assert_eq!(
            AiWorld::peek_player_net_savex_name(&encoded).as_deref(),
            Some("RemotePeer")
        );
        assert_eq!(AiWorld::peek_player_net_savex_name(&[]), None);

        let rng_before = world.world_rng;
        world.remove_player(pid, &mut host);
        assert!(!world.players.contains_key(&pid));
        assert_eq!(
            world.world_rng, rng_before,
            "removing foreign player must not mutate world RNG via go_idle"
        );
    }

    fn make_test_order(
        cargo_id: i32,
        dest_town: i32,
        quantity: f64,
        remaining_fraction: f64,
        slot_a: i32,
    ) -> crate::world::types::PlayerOrder {
        crate::world::types::PlayerOrder {
            cargo_id,
            dest_town,
            src_town: 0,
            pos: PositionId::default(),
            quantity,
            price: 500.0,
            remaining_fraction,
            deadline: 1000.0,
            created: 0.0,
            route_duration: 900.0,
            order_kind: 1,
            route_cost: 100.0,
            player_refs: Vec::new(),
            ref_count: 0,
            slot_a,
            slot_b: -1,
            seen_flag: -1,
        }
    }

    #[test]
    fn achievement_signals_cover_cargo_damage_pentium_loss_node_pass_and_bribe() {
        use crate::host::AiAchievementSignal;
        use crate::world::types::{DriverVehicle, Merchandise};

        let (mut world, mut host) = make_law_world();
        let pid = world.add_player("Human".to_owned());
        world.players.get_mut(&pid).unwrap().kind = 1;
        world.players.get_mut(&pid).unwrap().money = world.globals.start_money;
        let pentium_idx = world.merchandise.len() as i32;
        world.merchandise.push(Merchandise {
            id: "pentium_iii".to_owned(),
            max_price: 100.0,
            fragility: 0.0,
            ..Merchandise::default()
        });
        world.players.get_mut(&pid).unwrap().primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            orders: vec![make_test_order(pentium_idx, 0, 10.0, 1.0, -1)],
            ..DriverVehicle::default()
        });

        // 1. Node pass emits distance to Almazny (node 0 -> node 1 = 300.0 m) and active order count.
        world.on_node_pass(pid, 1, DVec3::new(1.0, 0.0, 0.0), &mut host);
        assert!(host.achievement_signals.iter().any(|s| matches!(
            s,
            AiAchievementSignal::NodePassed {
                node: 1,
                dist_to_almazny,
                active_orders: 1,
            } if (*dist_to_almazny - 300.0).abs() < 1e-6
        )));
        host.achievement_signals.clear();

        // 2. Massive impact destroys sole PENTIUM_III order -> emits CargoDamaged, OrderLost(true), LoadStateChanged, EventBanner(7).
        world.hit_player(pid, 1000.0, &mut host);
        assert!(
            host.achievement_signals
                .contains(&AiAchievementSignal::CargoDamaged)
        );
        assert!(
            host.achievement_signals
                .contains(&AiAchievementSignal::OrderLost {
                    is_pentium_iii: true
                })
        );
        assert!(
            host.achievement_signals
                .contains(&AiAchievementSignal::EventBanner { banner_id: 7 })
        );
        assert!(
            host.achievement_signals
                .iter()
                .any(|s| matches!(s, AiAchievementSignal::LoadStateChanged { .. }))
        );
        host.achievement_signals.clear();

        // 3. Mafia protection bribe (taker kind 6, flags & 8) emits MafiaProtectionPaid when accepted.
        let mafia = world.add_player("Mafia".to_owned());
        world.players.get_mut(&mafia).unwrap().kind = 6;
        let mut accepted = false;
        for _ in 0..32 {
            host.achievement_signals.clear();
            if world.offer_bribe(pid, mafia, 8, &mut host) == 0 {
                accepted = true;
                break;
            }
        }
        assert!(accepted, "mafia bribe should succeed within 32 attempts");
        assert_eq!(
            host.achievement_signals,
            vec![AiAchievementSignal::MafiaProtectionPaid]
        );
    }

    #[test]
    fn achievement_signals_delivery_uses_minimum_order_integrity_and_race_win() {
        use crate::host::AiAchievementSignal;
        use crate::world::types::{DriverVehicle, Merchandise, Town, TownEntry};

        let (mut world, mut host) = make_law_world();
        let town_idx = world.towns.len() as i32;
        world.towns.push(Town {
            sort_key: 999,
            entries: vec![TownEntry {
                flags: 1, // unload
                ..TownEntry::default()
            }],
            ..Town::default()
        });
        let tools_idx = world.merchandise.len() as i32;
        world.merchandise.push(Merchandise {
            id: "TOOLS".to_owned(),
            max_price: 200.0,
            ..Merchandise::default()
        });
        let pid = world.add_player("Human".to_owned());
        world.players.get_mut(&pid).unwrap().kind = 1;
        world.players.get_mut(&pid).unwrap().primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            orders: vec![
                make_test_order(tools_idx, town_idx, 5.0, 0.72, -1),
                make_test_order(tools_idx, town_idx, 5.0, 1.0, -1),
            ],
            ..DriverVehicle::default()
        });
        let mut qty = -1.0;
        let mut ord_id = -1;
        assert_eq!(
            world.load_order(pid, 999, 0, &mut qty, &mut ord_id, &mut host),
            0
        );
        assert!(host.achievement_signals.iter().any(|s| matches!(
            s,
            AiAchievementSignal::Delivery {
                integrity_percent: 72,
                ..
            }
        )));

        // Career ring-race win (`scenario == 0`, flags & 1) emits RaceWon.
        host.achievement_signals.clear();
        let rival = world.add_player("Rival".to_owned());
        world.listed_players.push(rival);
        world.globals.scenario = 0;
        world.globals.i164 = 0;
        world.players.get_mut(&pid).unwrap().state = 5;
        assert_eq!(world.finish_player(pid, &mut host), 0);
        assert!(
            host.achievement_signals
                .contains(&AiAchievementSignal::RaceWon)
        );

        // Trip aborts: cancel_illegal_orders emits TripAborted.
        host.achievement_signals.clear();
        world.players.get_mut(&pid).unwrap().primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            orders: vec![make_test_order(0, 0, 5.0, 1.0, 1)],
            ..DriverVehicle::default()
        });
        world.cancel_illegal_orders(pid, &mut host);
        assert!(
            host.achievement_signals
                .contains(&AiAchievementSignal::TripAborted)
        );
    }
}
