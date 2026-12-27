//! Pure-Rust actor spawning, vehicle/image selection, markets/dealers/hire places,
//! cargo order generation/loading/delivery, movement prescription, delayed removal,
//! and competition standings on [`AiWorld`].
//!
//! Mirrors `src/ai/ai_world.cpp` strictly without `unsafe`, `std::fs`,
//! `HashMap`/`HashSet` iteration-order dependence, or C++ memory layouts.

use openkor_math::{DVec3, safe_sqrt};
use openkor_road::{DEFAULT_NODE_SNAP_EPSILON, PositionId, position_cost};

use crate::drivers::waypoints_remove_node_in_place;
use crate::host::{AiDiagnostic, AiHost, FinishEventInfo};
use crate::ids::{CargoId, PlayerId, TownId, VehicleId};
use crate::orders::{
    ORDER_KIND_STANDARD, OrderPricingConfig, OrderRecord, OrderTemplate, order_calc_route_price,
    order_init_from_template, order_margin,
};
use crate::saveload::ServiceSlotWire;
use crate::world::AiWorld;
use crate::world::economy::{
    SYNTHETIC_GRAPH_MAX_RETRIES, format_c_f64, pick_random, player_order_to_record,
    record_to_player_order, rng_next_raw, vec3_dist,
};
use crate::world::loaders::{NetworkRouteAdapter, emit_spatial_diag};
use crate::world::navigation::position_is_nowhere;
use crate::world::types::{
    DriverRole, DriverVehicle, OrderTemplateNode, PlayerOrder, PlayerRef, SERVICE_SLOT_COUNT,
    VehicleClass,
};
use crate::{eq_or_unordered, ge_or_unordered, le_or_unordered, lt_or_unordered};

/// Retail `Ai_LoadOrder` trailer duration multiplier (`1.3`).
const TRAILER_DURATION_FACTOR: f64 = 1.3;

/// Retail `Ai_NewPlayerAt` sharp-turn threshold (`g_64b6a8 = -0.8`).
const NEW_PLAYER_MIN_TURN_COS: f64 = -0.8;

/// Retail `Competitor_Take` advance search range (`g_competitorRange66c6b0 = 400.0`).
const COMPETITOR_ADVANCE_RANGE: f64 = 400.0;

/// Retail `Ai_RecalculateCompetitionPlace` threshold (`g_64b710 = 12.0`).
const COMPETITION_OFFSET_THRESHOLD: f64 = 12.0;

/// Retail `AiworInit_428120` 4 longitudinal/lateral offsets (`±12.0`).
const COMPETITION_OFFSETS: [DVec3; 4] = [
    DVec3::new(-12.0, 0.0, 0.0),
    DVec3::new(12.0, 0.0, 0.0),
    DVec3::new(0.0, -12.0, 0.0),
    DVec3::new(0.0, 12.0, 0.0),
];

/// Retail `Ai_PrescribeAdvance` constants.
const BASE_CRUISE_SPEED: f64 = 13.888_888_888_888_89;
const DAMAGE_SPEED_SCALE: f64 = 0.5;
const RUBBERBAND_LEAD_SCALE: f64 = 300.0;
const RUBBERBAND_BEHIND_GAIN: f64 = 0.4;
const RUBBERBAND_AHEAD_GAIN: f64 = 0.4;
const RUBBERBAND_MIN_SPEED: f64 = 9.722_222_222_222_221;
const POLICE_SPEED_MULTIPLIER: f64 = 1.3;
const PRESCRIBE_MIN_DT: f64 = 1e-6;
const CURVE_DIST_OFFSET: f64 = 5.0;
const CURVE_DIST_MAX: f64 = 35.0;
const CURVE_DIST_SCALE: f64 = 0.028_571_428_571_428_57;
const BRAKE_ACCEL_FACTOR: f64 = -0.5;
const BRAKE_DIST_EPS: f64 = 0.1;

/// Retail `Position_Equals` : compares the 6 wire fields, ignoring `m_28`.
fn position_equals_retail(a: PositionId, b: PositionId) -> bool {
    a.road == b.road
        && a.node == b.node
        && eq_or_unordered(a.t, b.t)
        && a.segment == b.segment
        && a.object == b.object
        && a.flags == b.flags
}

/// Retail `Ai_OrderVehicle` mafia scam probability (`g_66c788 = 0.7`).
const MAFIA_SCAM_CHANCE: f64 = 0.7;

/// Retail `Goods_SetDistance` scale (`g_66f8a0 = 0.1`).
const GOODS_DISTANCE_SCALE: f64 = 0.1;

/// Retail `Ai_FinishPlayer` race-win cash prize.
const RACE_WIN_PRIZE: f64 = 5000.0;

/// Retail `Ai_CreatePlayersRegular` fallback anchor node (`s_cprNode66d904`).
const REGULAR_START_ANCHOR_NODE: &str = "node_store_0000";

/// Creates a fresh owned [`DriverVehicle`] (`PresentVehicle_New_At`).
pub(crate) fn new_driver_vehicle(vehicle_descr_idx: i32) -> DriverVehicle {
    DriverVehicle {
        vehicle_descr_idx,
        id0: u32::MAX,
        slots: vec![ServiceSlotWire { dw0: 0, d8: 1.0 }; SERVICE_SLOT_COUNT],
        orders: Vec::new(),
        flags40: 0,
    }
}

impl AiWorld {
    // -----------------------------------------------------------------------
    // Unique naming, node lookup, and scalar counters

    /// Allocates a unique internal entity name `$$$_<base>_<counter>` (`AI_UniqueName`).
    pub(crate) fn unique_name(&mut self, base: &str) -> String {
        let id = self.globals.i158;
        self.globals.i158 += 1;
        format!("$$$_{base}_{id}")
    }

    /// Allocates a unique indexed entity name `$$$_<base>_<counter>_<order>` (`AI_UniqueName2`).
    pub(crate) fn unique_name2(&mut self, base: &str, order: i32) -> String {
        let id = self.globals.i158;
        self.globals.i158 += 1;
        format!("$$$_{base}_{id}_{order}")
    }

    /// Resolves a road node by exact name, emitting line `14678` `"Node not found: "` if absent
    /// (`Node_ByName`).
    pub fn node_by_name(&self, name: &str, host: &mut dyn AiHost) -> Option<usize> {
        if let Some(&idx) = self.node_name_map.get(name) {
            Some(idx)
        } else {
            host.on_diagnostic(AiDiagnostic::new(0, 1, 14678, "Node not found: ", name, ""));
            None
        }
    }

    /// Returns whether a computer player is idle and ready for `act_on_arrival` (`Player_Idle`):
    /// `kind != 1 && (flags & 4) == 0 && route_targets.is_empty()`.
    #[must_use]
    pub fn player_idle(&self, player_id: PlayerId) -> bool {
        let Some(pl) = self.players.get(&player_id) else {
            return false;
        };
        pl.kind != 1 && (pl.flags & 4) == 0 && pl.route_targets.is_empty()
    }

    /// Returns a driving player's (`kind == 1 || kind == 2`) max cargo weight (`Player_CostA`).
    #[must_use]
    pub fn player_cost_a(&self, player_id: PlayerId, host: &dyn AiHost) -> f64 {
        let Some(pl) = self.players.get(&player_id) else {
            return 0.0;
        };
        if pl.kind == 1 || pl.kind == 2 {
            self.player_all_costs(player_id, host).0
        } else {
            0.0
        }
    }

    /// Scaled count of AI truckers eligible to join hiring companies (`AI_FreeCars`).
    #[must_use]
    pub fn free_cars(&self) -> i32 {
        let n = self.settings.counts[2] - self.globals.dealers_target;
        let mut v = f64::from(n);
        if lt_or_unordered(self.globals.d190, 42_000.0) {
            v *= self.globals.d190 / 42_000.0;
        }
        v as i32
    }

    /// Counts kind-2 truckers currently in a hiring relationship (`Players_CountBusyTraders`).
    #[must_use]
    pub fn count_busy_traders(&self) -> i32 {
        self.players
            .values()
            .filter(|pl| pl.kind == 2 && (!pl.hired_drivers.is_empty() || pl.boss.id.is_some()))
            .count() as i32
    }

    /// Returns active hired-bosses rank adjusted for whether the local human has hired drivers
    /// (`PlayerId_Rank`).
    #[must_use]
    pub fn player_id_rank(&self) -> i32 {
        let Some(h) = self.local_human_player() else {
            return self.globals.active_hired_bosses;
        };
        if !h.hired_drivers.is_empty() {
            self.globals.active_hired_bosses - 1
        } else {
            self.globals.active_hired_bosses
        }
    }

    /// Collects players with live vehicles, `(flags & 4) == 0`, and `smoothed_speed < 5.0`
    /// (`Players_SlowList`).
    #[must_use]
    pub fn players_slow_list(&self, host: &dyn AiHost) -> Vec<PlayerId> {
        let mut out = Vec::new();
        for (&pid, pl) in &self.players {
            if pl.vr_id != -1
                && host.vehicle_exists(VehicleId::new(pl.vr_id as u32))
                && (pl.flags & 4) == 0
                && lt_or_unordered(pl.smoothed_speed, 5.0)
            {
                out.push(pid);
            }
        }
        out
    }

    /// Returns whether there is room to add another competitor at point `p` (`AI_RoomForPlayer`).
    #[must_use]
    pub fn room_for_player(&self, p: DVec3) -> bool {
        let n = self.listed_players.len() as i32 + self.globals.i164;
        if n < self.globals.i160 {
            return true;
        }
        if n >= self.globals.i15c {
            return false;
        }
        vec3_dist(self.camera_pos, p) > 400.0
    }

    /// Total competitors currently tracked (listed + already arrived, `Competitors_Count`).
    #[must_use]
    pub(crate) fn competitors_count(&self) -> i32 {
        self.listed_players.len() as i32 + self.globals.i164
    }

    /// Fires `ai_player_event(pid, 1, 0)` followed by `ai_player_event(pid, 9, 0)`
    /// (`Rec_4015a0Both`).
    pub(crate) fn emit_player_created_events(&mut self, pid: PlayerId, host: &mut dyn AiHost) {
        let _ = self.ai_player_event(pid, 1, 0, host);
        let _ = self.ai_player_event(pid, 9, 0, host);
    }

    /// Adds a numbered HUD message (`YOU_CAME_%d`, `Messages_AddNumbered`).
    pub(crate) fn add_numbered_message(&mut self, n: i32, host: &mut dyn AiHost) {
        let key = format!("YOU_CAME_{n}");
        let msg = self.message_text(&key, host).to_owned();
        host.on_hud_message(&msg);
    }

    /// Stamps `last_numbered_message_time` and displays `YOU_ARE_%d` on screen
    /// (`Messages_ShowNumbered`).
    pub(crate) fn show_numbered_message(&mut self, n: i32, host: &mut dyn AiHost) {
        self.last_numbered_message_time = self.globals.last_event_time;
        let key = format!("YOU_ARE_{n}");
        let msg = self.message_text(&key, host).to_owned();
        host.show_screen_message(&msg);
    }

    // -----------------------------------------------------------------------
    // Vehicle, image, and partner selection

    /// Returns whether vehicle descriptor `vi` allows player `kind` (`Vehicle_HasFree`).
    #[must_use]
    pub fn vehicle_has_free(&self, vi: usize, kind: i32) -> bool {
        self.vehicles
            .get(vi)
            .is_some_and(|v| v.allowed_kinds.contains(&kind))
    }

    /// Picks a vehicle index from the prebuilt queue for `kind` using counter `kind_ids_a[kind]`
    /// (`Vehicle_Pick` / `AI_PickFrom`).
    #[must_use]
    pub fn vehicle_pick(&self, kind: i32) -> Option<usize> {
        let queue = match kind {
            2 => &self.vehicle_queues.ai_truckers,
            7 => &self.vehicle_queues.interleaved,
            8 => &self.vehicle_queues.traffic_pool,
            9 => &self.vehicle_queues.shuffled_pool,
            _ => return None,
        };
        if queue.is_empty() {
            return None;
        }
        let counter = self
            .globals
            .kind_ids_a
            .get(kind as usize)
            .copied()
            .unwrap_or(0) as u32 as usize;
        Some(queue[counter % queue.len()])
    }

    /// Returns whether vehicle `vi` is an unused tractor allowed for kind-2 network players
    /// (`Rec415740_Check`).
    #[must_use]
    pub fn rec415740_check(&self, vi: usize) -> bool {
        let Some(v) = self.vehicles.get(vi) else {
            return false;
        };
        if !v.allow_ai_traffic || v.class != VehicleClass::Tractor || !v.allowed_kinds.contains(&2)
        {
            return false;
        }
        let slot = usize::try_from(v.index).ok();
        slot.and_then(|idx| self.vehicle_free_mask.get(idx).copied())
            .unwrap_or(false)
    }

    /// Selects free players of `kind` eligible for ambush attachment (`Select_FreeNodes`).
    #[must_use]
    pub fn select_free_nodes(&self, kind: i32, host: &dyn AiHost) -> Vec<PlayerId> {
        let mut out = Vec::new();
        for (&pid, pl) in &self.players {
            if pl.kind != kind || (pl.flags & 4) != 0 || (pl.flags & 0x80000) != 0 {
                continue;
            }
            if pl.vr_id != -1 && host.vehicle_exists(VehicleId::new(pl.vr_id as u32)) {
                continue;
            }
            if (pl.flags & 1) != 0 {
                continue;
            }
            out.push(pid);
        }
        out
    }

    /// Picks the least-used driver identity index in `self.names` for `kind` (`Ai_PickImage`).
    pub fn pick_image(&self, kind: i32, host: &mut dyn AiHost) -> i32 {
        let role = match kind {
            1 | 2 | 7 | 8 | 9 => DriverRole::Trucker,
            5 => DriverRole::Police,
            6 => DriverRole::Mafia,
            _ => {
                host.on_diagnostic(AiDiagnostic::new(0, 1, 3742, "Internal error 0374", "", ""));
                DriverRole::Unknown
            }
        };
        let mut candidates: Vec<usize> = self
            .names
            .iter()
            .enumerate()
            .filter(|(_, e)| e.role == role)
            .map(|(i, _)| i)
            .collect();
        if candidates.is_empty() {
            host.on_diagnostic(AiDiagnostic::new(0, 256, 3749, "No identity found", "", ""));
            return -1;
        }
        match kind {
            1 | 2 | 5 | 6 => {
                candidates.sort_by_key(|&i| self.names[i].active_primary_count);
            }
            7..=9 => {
                candidates.sort_by_key(|&i| self.names[i].active_secondary_count);
            }
            _ => {
                host.on_diagnostic(AiDiagnostic::new(0, 1, 3770, "Internal error 0374", "", ""));
            }
        }
        candidates[0] as i32
    }

    fn player_is_trader(&self, pid: PlayerId) -> bool {
        let Some(pl) = self.players.get(&pid) else {
            return false;
        };
        let Some(veh) = pl.primary_vehicle.as_ref() else {
            return false;
        };
        if veh.vehicle_descr_idx < 0 {
            return false;
        }
        self.vehicles
            .get(veh.vehicle_descr_idx as usize)
            .is_some_and(|v| matches!(v.class, VehicleClass::Lorry | VehicleClass::Tractor))
    }

    fn trader_ready(&self, pid: PlayerId, not_class: VehicleClass) -> bool {
        let Some(pl) = self.players.get(&pid) else {
            return false;
        };
        let Some(veh) = pl.primary_vehicle.as_ref() else {
            return false;
        };
        if pl.listed_flag != 0 || pl.kind != 2 || matches!(pl.state, 256 | 257 | 5) {
            return false;
        }
        self.vehicles
            .get(veh.vehicle_descr_idx as usize)
            .is_some_and(|v| v.class != not_class)
    }

    fn any_non_trader(&self, list: &[PlayerId]) -> bool {
        for &pid in list {
            let Some(pl) = self.players.get(&pid) else {
                continue;
            };
            let Some(veh) = pl.primary_vehicle.as_ref() else {
                return true;
            };
            let is_trader = self
                .vehicles
                .get(veh.vehicle_descr_idx as usize)
                .is_some_and(|v| matches!(v.class, VehicleClass::Lorry | VehicleClass::Tractor));
            if !is_trader {
                return true;
            }
        }
        false
    }

    fn pair_ok(&self, a: PlayerId, b: PlayerId, waiting: bool) -> bool {
        if self.player_is_trader(a) {
            return self.player_is_trader(b);
        }
        let any = if waiting {
            self.any_non_trader(&self.waiting_players)
        } else {
            self.any_non_trader(&self.listed_players)
        };
        let Some(pb) = self.players.get(&b) else {
            return any;
        };
        if pb.primary_vehicle.is_none() {
            return true;
        }
        if self.player_is_trader(b) {
            return any;
        }
        true
    }

    /// Picks a random trade partner for `me` (`Players_Find4571a0/457210/4572f0/457360`).
    pub(crate) fn find_trade_partner(
        &mut self,
        me: PlayerId,
        waiting: bool,
        allow_hired: bool,
        host: &dyn AiHost,
    ) -> Option<PlayerId> {
        let mut candidates = Vec::new();
        for (&pid, pl) in &self.players {
            if pid == me {
                continue;
            }
            if !self.pair_ok(me, pid, waiting) {
                continue;
            }
            let can_trade = if waiting {
                self.trader_ready(pid, VehicleClass::Lorry) && (pl.flags & 4) == 0
            } else {
                self.trader_ready(pid, VehicleClass::Tractor)
            };
            if !can_trade {
                continue;
            }
            if !allow_hired && pl.boss.id == Some(me) {
                continue;
            }
            if pl.vr_id != -1 && host.vehicle_exists(VehicleId::new(pl.vr_id as u32)) {
                continue;
            }
            if (pl.flags & 1) != 0 {
                continue;
            }
            candidates.push(pid);
        }
        pick_random(&candidates, &mut self.world_rng)
    }

    /// Picks a random kind-2 trucker in state `4` carrying the same order within `400` m of `me`
    /// (`Player_RandomPartner` / `Players_Find457280`).
    pub(crate) fn find_partner_near_goods(
        &mut self,
        me: PlayerId,
        goods_pos: PositionId,
        goods_dest_town: i32,
    ) -> Option<PlayerId> {
        let me_pos = self
            .players
            .get(&me)
            .map(|p| DVec3::new(p.transform[9], p.transform[10], p.transform[11]))?;
        let mut candidates = Vec::new();
        for (&pid, pl) in &self.players {
            if pid == me
                || !self.pair_ok(me, pid, false)
                || !self.trader_ready(pid, VehicleClass::Tractor)
                || pl.state != 4
            {
                continue;
            }
            let Some(g) = self.player_first_goods(pid) else {
                continue;
            };
            if !position_equals_retail(g.pos, goods_pos) || g.dest_town != goods_dest_town {
                continue;
            }
            if lt_or_unordered(vec3_dist(me_pos, pl.live_pos()), 400.0) {
                candidates.push(pid);
            }
        }
        pick_random(&candidates, &mut self.world_rng)
    }

    /// Picks a random free waiting trucker with no live vehicle for hire-place placement
    /// (`Player_RandomWaiting`).
    fn pick_random_waiting_trucker(&mut self, host: &dyn AiHost) -> Option<PlayerId> {
        let mut candidates = Vec::new();
        for (&pid, pl) in &self.players {
            if pl.vr_id != -1 && host.vehicle_exists(VehicleId::new(pl.vr_id as u32)) {
                continue;
            }
            if (pl.flags & 1) != 0
                || pl.kind != 2
                || matches!(pl.state, 256 | 257)
                || pl.listed_flag != 0
                || !self.player_waits_in_town(pid)
            {
                continue;
            }
            candidates.push(pid);
        }
        pick_random(&candidates, &mut self.world_rng)
    }

    /// Picks a random player not in state `256`/`257` that `player_waits_in_town`
    /// (`Pick_RandomNodeB`).
    pub(crate) fn pick_random_free_hire_candidate(&mut self) -> Option<PlayerId> {
        let mut candidates = Vec::new();
        for (&pid, pl) in &self.players {
            if !matches!(pl.state, 256 | 257) && self.player_waits_in_town(pid) {
                candidates.push(pid);
            }
        }
        pick_random(&candidates, &mut self.world_rng)
    }

    /// Picks a random parked state-257 player whose deadline has passed (`Pick_RandomDueNode`).
    fn pick_random_due_hire_player(&mut self) -> Option<PlayerId> {
        let now = self.globals.last_event_time;
        let mut candidates = Vec::new();
        for (&pid, pl) in &self.players {
            if pl.state == 257 && (pl.flags & 4) != 0 && now >= pl.deal_time {
                candidates.push(pid);
            }
        }
        pick_random(&candidates, &mut self.world_rng)
    }

    // -----------------------------------------------------------------------
    // Player creation & world spawning

    fn bump_kind_counter(&mut self, kind: i32) {
        let idx = kind as usize;
        if idx >= self.globals.kind_ids_a.len() {
            self.globals.kind_ids_a.resize(idx + 1, 0);
        }
        self.globals.kind_ids_a[idx] = self.globals.kind_ids_a[idx].wrapping_add(1);
    }

    pub(super) fn assign_player_identity(
        &mut self,
        pid: PlayerId,
        kind: i32,
        host: &mut dyn AiHost,
    ) {
        if kind == 1 {
            let dn = self.driver_name.clone();
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.display_name = Some(dn);
            }
        } else {
            let place = self.pick_image(kind, host);
            self.set_player_place(pid, place);
            let dn = if place >= 0 {
                self.names.get(place as usize).map(|e| e.name.clone())
            } else {
                None
            };
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.display_name = dn;
            }
        }
    }

    /// Creates a new unregistered player of `kind` with a queue-picked or explicit vehicle,
    /// optional random semitrailer for kind 2, and assigned name/identity (`Ai_CreateNewPlayer`).
    pub fn create_new_player(
        &mut self,
        kind: i32,
        order: i32,
        mut veh: i32,
        host: &mut dyn AiHost,
    ) -> Option<PlayerId> {
        let base = self
            .kind_names
            .get(kind as usize)
            .and_then(|s| s.as_deref())
            .unwrap_or("ai")
            .to_owned();
        let pid = match kind {
            1 => {
                let name = self.unique_name2(&base, order);
                let pid = self.add_player(name);
                let vidx = if let Some(key) = self.human_vehicle_key.clone() {
                    self.vehicle_index_by_key(&key, host)
                } else if self.globals.jeep_mode {
                    self.vehicle_index_by_key("JEEP_TOYOTA_GREEN", host)
                } else {
                    let truck = self.settings.human_truck_name.clone();
                    self.vehicle_index_by_name(&truck, self.settings.human_owner, host)
                };
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.money = self.globals.start_money;
                    pl.primary_vehicle = Some(new_driver_vehicle(vidx.map_or(-1, |i| i as i32)));
                }
                pid
            }
            2 => {
                let name = self.unique_name(&base);
                let pid = self.add_player(name);
                let mut picked = None;
                let max_tries = self.vehicle_queues.ai_truckers.len().max(1);
                for _ in 0..max_tries {
                    let Some(vi) = self.vehicle_pick(2) else {
                        break;
                    };
                    let ok_scenario = self.globals.scenario == 0
                        || self
                            .vehicles
                            .get(vi)
                            .is_some_and(|v| v.class == VehicleClass::Tractor);
                    if ok_scenario && self.vehicle_has_free(vi, 2) {
                        picked = Some(vi);
                        break;
                    }
                    self.bump_kind_counter(2);
                }
                let trailer = picked.and_then(|vi| {
                    let list = &self.vehicles[vi].trailer_indices;
                    if list.is_empty() {
                        None
                    } else {
                        let k = self.world_rng.next_mod(list.len() as u32).unwrap_or(0) as usize;
                        Some(list[k])
                    }
                });
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.money = self.globals.start_money;
                    pl.primary_vehicle = Some(new_driver_vehicle(picked.map_or(-1, |i| i as i32)));
                    if let Some(tv) = trailer {
                        pl.trailer_vehicle = Some(new_driver_vehicle(tv));
                    }
                }
                self.bump_kind_counter(2);
                pid
            }
            7 => {
                let name = self.unique_name(&base);
                let pid = self.add_player(name);
                if veh == -1 {
                    let max_tries = self.vehicle_queues.interleaved.len().max(1);
                    for _ in 0..max_tries {
                        let Some(vi) = self.vehicle_pick(7) else {
                            break;
                        };
                        if self.vehicle_has_free(vi, 7) || self.vehicle_has_free(vi, 2) {
                            veh = vi as i32;
                            break;
                        }
                        self.bump_kind_counter(7);
                    }
                    self.bump_kind_counter(7);
                }
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.primary_vehicle = Some(new_driver_vehicle(veh));
                }
                pid
            }
            8 => {
                let name = self.unique_name(&base);
                let pid = self.add_player(name);
                let mut picked = -1;
                let max_tries = self.vehicle_queues.traffic_pool.len().max(1);
                for _ in 0..max_tries {
                    let Some(vi) = self.vehicle_pick(8) else {
                        break;
                    };
                    if self.vehicle_has_free(vi, 7)
                        || self.vehicle_has_free(vi, 8)
                        || self.vehicle_has_free(vi, 2)
                    {
                        picked = vi as i32;
                        break;
                    }
                    self.bump_kind_counter(8);
                }
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.primary_vehicle = Some(new_driver_vehicle(picked));
                }
                self.bump_kind_counter(8);
                pid
            }
            9 => {
                let name = self.unique_name(&base);
                let pid = self.add_player(name);
                if veh == -1 {
                    let max_tries = self.vehicle_queues.shuffled_pool.len().max(1);
                    for _ in 0..max_tries {
                        let Some(vi) = self.vehicle_pick(9) else {
                            break;
                        };
                        if self.vehicle_has_free(vi, 9)
                            || self.vehicle_has_free(vi, 2)
                            || (self.vehicle_has_free(vi, 7) && self.globals.allow_kind7)
                        {
                            veh = vi as i32;
                            break;
                        }
                        self.bump_kind_counter(9);
                    }
                    self.bump_kind_counter(9);
                }
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.primary_vehicle = Some(new_driver_vehicle(veh));
                }
                pid
            }
            5 | 6 => {
                let name = self.unique_name(&base);
                let pid = self.add_player(name);
                let count = self.vehicles.len();
                let mut picked = -1;
                if count > 0 {
                    let idx = kind as usize;
                    if idx >= self.globals.kind_ids_a.len() {
                        self.globals.kind_ids_a.resize(idx + 1, 0);
                    }
                    let mut i = (self.globals.kind_ids_a[idx] as u32 as usize) % count;
                    for _ in 0..count {
                        if self.vehicle_has_free(i, kind) {
                            picked = i as i32;
                            break;
                        }
                        i = (i + 1) % count;
                    }
                    self.globals.kind_ids_a[idx] = ((i + 1) % count) as i32;
                }
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.primary_vehicle = Some(new_driver_vehicle(picked));
                }
                pid
            }
            _ => return None,
        };
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.kind = kind;
        }
        self.assign_player_identity(pid, kind, host);
        Some(pid)
    }

    /// Creates a new player of `kind` from a `game.cnf` descriptor tuple
    /// (`Ai_CreatePlayerDescr`).
    pub fn create_player_descr(
        &mut self,
        kind: i32,
        spec: &crate::world::types::PlayerDescrSpec,
        host: &mut dyn AiHost,
    ) -> PlayerId {
        let base = self
            .kind_names
            .get(kind as usize)
            .and_then(|s| s.as_deref())
            .unwrap_or("ai")
            .to_owned();
        let name = self.unique_name(&base);
        let pid = self.add_player(name);
        let vidx = self.vehicle_index_by_name(&spec.vehicle_name, spec.owner, host);
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.money = self.globals.start_money;
            pl.primary_vehicle = Some(new_driver_vehicle(vidx.map_or(-1, |i| i as i32)));
            pl.kind = kind;
        }
        let pos = self
            .road_net
            .get_position_id_all(spec.pos, |d| emit_spatial_diag(host, d));
        self.set_player_position(pid, pos, host);
        self.assign_player_identity(pid, kind, host);
        pid
    }

    /// Creates a new player of `kind` with a random free tractor drawn from `pick_rng`
    /// (`start_rng` in network mode) and a random semitrailer drawn from `world_rng`
    /// (`Ai_CreatePlayerRandom`).
    pub fn create_player_random(
        &mut self,
        kind: i32,
        use_start_rng: bool,
        host: &mut dyn AiHost,
    ) -> PlayerId {
        if self.globals.scenario == 0 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                3877,
                "Internal error 92034",
                "",
                "",
            ));
        }
        let base = self
            .kind_names
            .get(kind as usize)
            .and_then(|s| s.as_deref())
            .unwrap_or("ai")
            .to_owned();
        let name = self.unique_name(&base);
        let pid = self.add_player(name);
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.money = self.globals.start_money;
        }
        let free: Vec<usize> = (0..self.vehicles.len())
            .filter(|&i| self.rec415740_check(i))
            .collect();
        let picked = if free.is_empty() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                3885,
                "Internal error 54234",
                "",
                "",
            ));
            None
        } else {
            let idx = if use_start_rng {
                self.start_rng.next_mod(free.len() as u32).unwrap_or(0) as usize
            } else {
                self.world_rng.next_mod(free.len() as u32).unwrap_or(0) as usize
            };
            Some(free[idx])
        };
        let mut trailer = None;
        if let Some(vi) = picked {
            if let Ok(slot) = usize::try_from(self.vehicles[vi].index)
                && let Some(flag) = self.vehicle_free_mask.get_mut(slot)
            {
                *flag = false;
            }
            let list = &self.vehicles[vi].trailer_indices;
            if !list.is_empty() {
                let r = rng_next_raw(&mut self.world_rng) as usize % list.len();
                trailer = Some(list[r]);
            }
        }
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.primary_vehicle = Some(new_driver_vehicle(picked.map_or(-1, |i| i as i32)));
            if let Some(tv) = trailer {
                pl.trailer_vehicle = Some(new_driver_vehicle(tv));
            }
            pl.kind = kind;
        }
        self.assign_player_identity(pid, kind, host);
        pid
    }

    fn cpn_place_at(&mut self, pid: PlayerId, n: i32, host: &mut dyn AiHost) {
        let name = format!("start{}_{}", self.globals.start_key, n);
        let node = self.node_by_name(&name, host).map_or(-1, |i| i as i32);
        let pos = PositionId {
            road: -1,
            node,
            t: 0.0,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        };
        self.set_player_position(pid, pos, host);
    }

    fn cpn_send_off(&mut self, pid: PlayerId, n: i32, host: &mut dyn AiHost) {
        if self.globals.scenario == 1 {
            let node = self
                .node_by_name("check_point1", host)
                .map_or(-1, |i| i as i32);
            self.player_go_to(pid, PositionId::at_node(node), 1, host);
        }
        if self.globals.scenario == 2 {
            let name = format!("finish{}_{}", self.globals.start_key, n);
            let node = self.node_by_name(&name, host).map_or(-1, |i| i as i32);
            self.player_go_to(pid, PositionId::at_node(node), 1, host);
        }
    }

    /// Populates players for regular (scenario 0) gameplay (`Ai_CreatePlayersRegular`).
    pub fn create_players_regular(&mut self, host: &mut dyn AiHost) {
        let anchor_node = self
            .node_by_name(REGULAR_START_ANCHOR_NODE, host)
            .map_or(-1, |i| i as i32);

        if self.globals.kind_counts[1] < self.settings.counts[1]
            && let Some(pid) = self.create_new_player(1, 0, -1, host)
        {
            self.register_player(pid);
            let mut pos = self
                .road_net
                .get_position_id_all(self.globals.start_pos, |d| emit_spatial_diag(host, d));
            let rp = self
                .road_net
                .road_parameters(pos, |d| emit_spatial_diag(host, d));
            if (rp.flags & 8) != 0 {
                pos.flags |= 1;
            }
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.transform[9] = self.globals.start_pos.x;
                pl.transform[10] = self.globals.start_pos.y;
                pl.transform[11] = self.globals.start_pos.z;
            }
            self.set_player_position(pid, pos, host);
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.flags |= 1;
            }
            if self.globals.network_mode {
                self.net_send_player(pid, host);
            }
            self.emit_player_created_events(pid, host);
        }

        if !self.globals.is_host {
            return;
        }

        for kind in 0..10usize {
            if kind == 8 || kind == 9 {
                continue;
            }
            let specs = self.settings.kind_params[kind].clone();
            let mut spec_cursor = 0usize;
            let mut safety = 0usize;
            while self.globals.kind_counts[kind] < self.settings.counts[kind] {
                safety += 1;
                if safety > SYNTHETIC_GRAPH_MAX_RETRIES {
                    break;
                }
                host.on_loading_step();
                let pid = if let Some(spec) = specs.get(spec_cursor) {
                    spec_cursor += 1;
                    let pid = self.create_player_descr(kind as i32, spec, host);
                    self.register_player(pid);
                    if kind == 2 {
                        self.trucker_next_order(pid, host);
                    } else {
                        let ppos = self.players[&pid].pos;
                        self.arrive_at(pid, ppos, host);
                    }
                    let at = self.players[&pid].pos;
                    self.road_net
                        .check_position_arg(at, 8176, |d| emit_spatial_diag(host, d));
                    if self.players[&pid].hops.is_empty() {
                        host.on_diagnostic(AiDiagnostic::new(
                            0,
                            100,
                            8178,
                            "Cannot trace player",
                            "",
                            "",
                        ));
                    }
                    pid
                } else {
                    let Some(pid) = self.create_new_player(kind as i32, 0, -1, host) else {
                        break;
                    };
                    self.register_player(pid);
                    if kind == 1 || self.road_net.nodes.is_empty() {
                        let pos = self
                            .road_net
                            .get_position_id_all(self.globals.start_pos, |d| {
                                emit_spatial_diag(host, d)
                            });
                        self.set_player_position(pid, pos, host);
                        if let Some(pl) = self.players.get_mut(&pid) {
                            pl.flags |= 1;
                        }
                    } else {
                        let mut pos = self.road_random_free_position(host);
                        if self.globals.scenario != 0 {
                            self.set_player_position(pid, pos, host);
                        } else {
                            let mut tries = 0usize;
                            while self.players[&pid].hops.is_empty()
                                && tries < SYNTHETIC_GRAPH_MAX_RETRIES
                            {
                                tries += 1;
                                pos = self.road_random_free_position(host);
                                self.set_player_position(pid, pos, host);
                                if anchor_node >= 0 {
                                    self.player_go_to(
                                        pid,
                                        PositionId::at_node(anchor_node),
                                        1,
                                        host,
                                    );
                                } else {
                                    break;
                                }
                            }
                        }
                        if kind == 2 {
                            self.trucker_next_order(pid, host);
                        } else {
                            self.arrive_at(pid, pos, host);
                        }
                        let at = self.players[&pid].pos;
                        self.road_net
                            .check_position_arg(at, 8207, |d| emit_spatial_diag(host, d));
                    }
                    pid
                };

                if self.globals.network_mode {
                    self.net_send_player(pid, host);
                }
                if kind != 1
                    && kind != 2
                    && let Some(pl) = self.players.get_mut(&pid)
                {
                    pl.filter728.set(0.0);
                }
                self.emit_player_created_events(pid, host);
            }
        }
    }

    /// Populates players for network / race scenarios (`scenario == 1 || scenario == 2`,
    /// `Ai_CreatePlayersNetwork`).
    pub fn create_players_network(&mut self, host: &mut dyn AiHost) {
        self.vehicle_free_mask = vec![true; self.vehicles.len()];

        if self.globals.kind_counts[1] < self.settings.counts[1] {
            let k = self
                .net_machines
                .mult_local_index(self.globals.network_mode) as i32;
            if let Some(pid) = self.create_new_player(1, k, -1, host) {
                self.register_player(pid);
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.dw720 = k as u32;
                }
                self.cpn_place_at(pid, k + 1, host);
                self.cpn_send_off(pid, k + 1, host);
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.flags |= 1;
                }
                if self.globals.network_mode {
                    self.net_send_player(pid, host);
                }
                self.emit_player_created_events(pid, host);
            }
        }

        if !self.globals.is_host {
            return;
        }

        let players = self
            .net_machines
            .mult_player_count(self.globals.network_mode) as i32;
        let have = f64::from(players);
        let limit_scaled = f64::from(self.settings.counts[2]) * self.globals.traffic_scale;
        let most = (limit_scaled - have) as i32;
        let specs = self.settings.kind_params[2].clone();
        let mut spec_cursor = 0usize;

        if limit_scaled > have {
            let mut k = players;
            let mut n = players + 1;
            loop {
                if self.globals.kind_counts[2] >= most {
                    break;
                }
                let pid = if let Some(spec) = specs.get(spec_cursor) {
                    spec_cursor += 1;
                    self.create_player_descr(2, spec, host)
                } else {
                    self.create_player_random(2, true, host)
                };
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.dw720 = k as u32;
                }
                self.player_clear_deadline(pid);
                self.register_player(pid);
                self.cpn_place_at(pid, n, host);
                self.cpn_send_off(pid, n, host);
                k += 1;
                n += 1;
                let at = self.players[&pid].pos;
                self.road_net
                    .check_position_arg(at, 8072, |d| emit_spatial_diag(host, d));
                if self.players[&pid].hops.is_empty() {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        100,
                        8074,
                        "Cannot trace player",
                        "",
                        "",
                    ));
                }
                if self.globals.scenario == 1 || self.globals.scenario == 2 {
                    self.retire_player(pid);
                }
                if self.globals.network_mode {
                    self.net_send_player(pid, host);
                }
                self.emit_player_created_events(pid, host);
                if le_or_unordered(limit_scaled, f64::from(k)) {
                    break;
                }
            }
        }
    }

    /// Dispatches `create_players_network` (scenarios 1/2) or `create_players_regular` (scenario 0)
    /// (`Ai_CreatePlayers`).
    pub fn create_players(&mut self, host: &mut dyn AiHost) {
        if self.globals.scenario == 1 || self.globals.scenario == 2 {
            self.create_players_network(host);
        } else {
            self.create_players_regular(host);
        }
    }

    /// Populates the initial world: spawns players, grows markets, fills hire places, and validates
    /// every player's road position and hop/route consistency (`Ai_StartWorld`).
    pub fn start_world(&mut self, host: &mut dyn AiHost) {
        self.create_players(host);
        self.net_tick_enabled = false;
        self.globals.first_start_flag = false;
        self.markets_grow_once(host);
        self.fill_hire_places(host);
        self.net_tick_enabled = true;
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let (pos, empty_hops, non_empty_routes) = {
                let pl = &self.players[&pid];
                (pl.pos, pl.hops.is_empty(), !pl.route_targets.is_empty())
            };
            self.road_net
                .check_position_arg(pos, 8386, |d| emit_spatial_diag(host, d));
            if empty_hops && non_empty_routes {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    1,
                    8392,
                    "Internal error 325700",
                    "",
                    "",
                ));
            }
        }
    }

    /// Spawns a kind-8 ghost traffic player at `pos`, smoothly routed toward a town; marks it
    /// `0x20000` for delayed removal if its route has a turn sharper than `-0.8` (`Ai_NewPlayerAt`).
    pub fn new_player_at(&mut self, pos: PositionId, host: &mut dyn AiHost) -> Option<PlayerId> {
        let pid = self.create_new_player(8, 0, -1, host)?;
        self.register_player(pid);
        self.set_player_position(pid, pos, host);
        self.go_to_town_smooth(pid, pos, host);
        let check_pos = self.players[&pid].pos;
        self.road_net
            .check_position_arg(check_pos, 7494, |d| emit_spatial_diag(host, d));
        if self.globals.network_mode {
            self.net_send_player(pid, host);
        }
        self.emit_player_created_events(pid, host);
        let hops = Self::wire_to_hops(&self.players[&pid].hops);
        if lt_or_unordered(
            self.route_min_turn_cos(&hops, host),
            NEW_PLAYER_MIN_TURN_COS,
        ) {
            self.player_set_flag_20000(pid, host);
        }
        Some(pid)
    }

    // -----------------------------------------------------------------------
    // Dealers, markets, hiring places, and vehicle ordering

    /// Spawns a kind-9 dealer at `pos`, trimmed to a dealer stance, registered, announced, and
    /// notified (`Ai_CreateDealerAt`).
    pub fn create_dealer_at(
        &mut self,
        mut pos: PositionId,
        veh: i32,
        host: &mut dyn AiHost,
    ) -> Option<PlayerId> {
        let pid = self.create_new_player(9, 0, veh, host)?;
        self.register_player(pid);
        self.trim_dealer_position(&mut pos, host);
        self.set_player_position(pid, pos, host);
        self.player_clear_deadline(pid);
        let check_pos = self.players[&pid].pos;
        self.road_net
            .check_position_arg(check_pos, 7769, |d| emit_spatial_diag(host, d));
        if self.globals.network_mode {
            self.net_send_player(pid, host);
        }
        self.emit_player_created_events(pid, host);
        Some(pid)
    }

    /// Creates a dealer for sale on a free parking stall of market class `class_idx`
    /// (`Ai_CreateDealerForSale`).
    pub fn create_dealer_for_sale(
        &mut self,
        class_idx: usize,
        min_distance: f64,
        host: &mut dyn AiHost,
    ) -> Option<PlayerId> {
        let mode = self.globals.market_classes.get(class_idx)?.class_id;
        let (parking_idx, slot_idx) =
            self.find_appropriate_parking_place(mode, min_distance, host)?;
        let node_id = self.parkings[parking_idx].slots[slot_idx].node_id;
        let pid = self.create_dealer_at(PositionId::at_node(node_id), -1, host)?;
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.state = 256;
        }
        self.globals.market_classes[class_idx].parked_count += 1;
        let check_pos = self.players[&pid].pos;
        self.road_net
            .check_position_arg(check_pos, 7816, |d| emit_spatial_diag(host, d));
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.parking_id = parking_idx as i32;
            pl.parking_slot = slot_idx as i32;
            pl.market_class = Some(class_idx);
        }
        let slot = &mut self.parkings[parking_idx].slots[slot_idx];
        if slot.occupant.is_some() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                7822,
                "Internal error 97725",
                "",
                "",
            ));
        }
        slot.occupant = Some(pid);
        slot.flags |= 1;
        self.parkings[parking_idx].occupied_count += 1;

        let mut bad_class = false;
        if let Some(pl) = self.players.get_mut(&pid) {
            if let Some(veh) = pl.primary_vehicle.as_mut() {
                let base_fl = veh.flags40 & !3u32;
                veh.flags40 = match mode {
                    0 => base_fl,
                    1 => base_fl | 1,
                    2 => base_fl | 2,
                    _ => {
                        bad_class = true;
                        base_fl
                    }
                };
            }
            pl.flags |= 64;
        }
        if bad_class {
            host.on_diagnostic(AiDiagnostic::new(0, 1, 7844, "Internal error 3020", "", ""));
        }
        self.globals.market_classes[class_idx].busy_count += 1;
        Some(pid)
    }

    /// Grows all three market classes up to their `target_count`, at most 100 attempts each
    /// (`Markets_Grow`).
    pub fn markets_grow(&mut self, min_distance: f64, host: &mut dyn AiHost) {
        for class_idx in 0..3 {
            for _ in 0..100 {
                if self.globals.market_classes[class_idx].parked_count
                    >= self.globals.market_classes[class_idx].target_count
                {
                    break;
                }
                let _ = self.create_dealer_for_sale(class_idx, min_distance, host);
            }
        }
    }

    /// Grows markets once at distance `0.0` in scenario `0` (`Markets_GrowOnce`).
    pub fn markets_grow_once(&mut self, host: &mut dyn AiHost) {
        if self.globals.scenario == 0 {
            self.markets_grow(0.0, host);
        }
    }

    /// Sends an empty-cargo trucker to a free parking stall to offer itself for hire (`Ai_GoHireIt`).
    pub fn go_hire_it(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if !self.player_orders_checked(player_id, host).is_empty() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                4914,
                "Internal error 742",
                "",
                "",
            ));
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hops.clear();
            pl.dirty_sync = true;
        }
        self.player_end_deal(player_id, host);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.state = 257;
        }
        self.globals.dealers_parked += 1;
        let mode = self.globals.market_classes[0].class_id;
        let mut chosen: Option<(usize, usize)> = None;
        let mut tries = 0usize;
        while self
            .players
            .get(&player_id)
            .is_some_and(|p| p.hops.is_empty())
            && tries < SYNTHETIC_GRAPH_MAX_RETRIES
        {
            tries += 1;
            let Some((m, slot_idx)) = self.find_appropriate_parking_place(mode, 0.0, host) else {
                break;
            };
            let node_id = self.parkings[m].slots[slot_idx].node_id;
            chosen = Some((m, slot_idx));
            self.player_go_to(player_id, PositionId::at_node(node_id), 1, host);
        }
        if let Some(pos) = self.players.get(&player_id).map(|p| p.pos) {
            self.road_net
                .check_position_arg(pos, 4934, |d| emit_spatial_diag(host, d));
        }
        if let Some((m, slot_idx)) = chosen {
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.parking_id = m as i32;
                pl.parking_slot = slot_idx as i32;
            }
            let slot = &mut self.parkings[m].slots[slot_idx];
            if slot.occupant.is_some() {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    4940,
                    "Internal error 97726",
                    "",
                    "",
                ));
            }
            slot.occupant = Some(player_id);
            slot.flags |= 2;
            self.parkings[m].occupied_count += 1;
        }
    }

    /// Fills hiring places up to `globals.dealers_target` (at most 100 tries, `Ai_FillHirePlaces`).
    pub fn fill_hire_places(&mut self, host: &mut dyn AiHost) {
        if self.globals.scenario != 0 {
            return;
        }
        let mut tries = 0;
        while self.globals.dealers_parked < self.globals.dealers_target {
            tries += 1;
            let Some(pid) = self.pick_random_waiting_trucker(host) else {
                return;
            };
            let pos = self.players[&pid].pos;
            self.player_place(pid, pos, host);
            self.go_hire_it(pid, host);
            let node = self.player_node(pid, host);
            if node >= 0
                && let Some(rn) = self.road_net.nodes.get(node as usize)
            {
                let np = rn.pos;
                self.set_player_position_to(pid, np, false, host);
            }
            host.on_loading_step();
            if tries >= 100 {
                return;
            }
        }
    }

    /// Orders a vehicle `model` for `player_id` through `dealer_id` (`Ai_OrderVehicle`).
    ///
    /// Returns `0` on purchase, `2` if a mafia dealer scams the fee, or `prepare_vehicle_order`'s
    /// refusal code (`1` / `3`).
    pub fn order_vehicle(
        &mut self,
        player_id: PlayerId,
        dealer_id: PlayerId,
        model: Option<&str>,
        host: &mut dyn AiHost,
    ) -> i32 {
        let veh = model
            .and_then(|m| self.vehicle_index_by_key(m, host))
            .map_or(-1, |i| i as i32);
        let (res, info_opt) = self.prepare_vehicle_order(dealer_id, model, host);
        if res != 0 {
            return res;
        }
        let Some(info) = info_opt else {
            return 0;
        };
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.money -= info.order_fee;
        }
        self.player_check_bankrupt(player_id);
        let dealer_is_mafia = self.players.get(&dealer_id).is_some_and(|d| d.kind == 6);
        if dealer_is_mafia {
            let roll = self.world_rng.next_mod(1_000_000).unwrap_or(0);
            if MAFIA_SCAM_CHANCE * 1_000_000.0 > f64::from(roll) {
                return 2;
            }
        }
        if let Some(prev) = self
            .parkings
            .get(info.parking_idx)
            .and_then(|m| m.slots.get(info.slot_idx))
            .and_then(|s| s.occupant)
        {
            self.remove_player(prev, host);
        }
        let Some(d_id) = self.create_dealer_at(PositionId::at_node(info.node_id), veh, host) else {
            return 0;
        };
        if let Some(pl) = self.players.get_mut(&d_id) {
            pl.state = 256;
            pl.parking_id = info.parking_idx as i32;
            pl.parking_slot = info.slot_idx as i32;
            pl.market_class = Some(0);
            pl.flags |= 64;
            if let Some(v) = pl.primary_vehicle.as_mut() {
                if dealer_is_mafia {
                    v.flags40 |= 2;
                }
                if info.used_flag {
                    v.flags40 |= 1;
                }
            }
        }
        self.globals.market_classes[0].parked_count += 1;
        if let Some(market) = self.parkings.get_mut(info.parking_idx) {
            if let Some(slot) = market.slots.get_mut(info.slot_idx) {
                slot.occupant = Some(d_id);
                slot.flags |= 1;
            }
            market.occupied_count += 1;
        }
        self.globals.market_classes[0].busy_count += 1;
        0
    }

    /// Dispatches an idle kind-2 trucker to hire or its next cargo/destination
    /// (`Ai_SendForSomething`).
    pub fn send_for_something(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if self.globals.scenario != 0 {
            return;
        }
        let mut done = false;
        let eligible_hire = self.globals.dealers_parked < self.globals.dealers_target
            && self
                .players
                .get(&player_id)
                .is_some_and(|p| p.kind == 2 && p.state == 0)
            && self.player_waits_in_town(player_id);
        if eligible_hire {
            let orders_empty = self.player_orders_checked(player_id, host).is_empty();
            if orders_empty {
                self.go_hire_it(player_id, host);
                done = true;
            }
        }
        if !done {
            let skill_a = self
                .players
                .get(&player_id)
                .and_then(|p| usize::try_from(p.place_id).ok())
                .and_then(|idx| self.names.get(idx))
                .map_or(1.0, |n| n.skill_a);
            let roll = rng_next_raw(&mut self.world_rng) % 1_000_000;
            if skill_a * 1_000_000.0 > f64::from(roll) {
                self.trucker_next_order(player_id, host);
            } else if let Some(pos) = self.players.get(&player_id).map(|p| p.pos) {
                self.arrive_at(player_id, pos, host);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Removal, delayed kill, far drops, and race finish

    /// Unregisters a player's kind/vehicle counters (`Player_Unregister`).
    ///
    /// Preserves the verified quirk: increments `vehicles[descr].active_count += 1`
    /// while decrementing `globals.kind_counts[kind] -= 1`.
    pub fn unregister_player(&mut self, player_id: PlayerId) {
        let Some(pl) = self.players.get(&player_id) else {
            return;
        };
        if let Some(veh) = pl.primary_vehicle.as_ref()
            && veh.vehicle_descr_idx >= 0
            && let Some(vd) = self.vehicles.get_mut(veh.vehicle_descr_idx as usize)
        {
            vd.active_count += 1;
        }
        if pl.kind >= 0
            && let Some(cnt) = self.globals.kind_counts.get_mut(pl.kind as usize)
        {
            *cnt -= 1;
        }
    }

    /// Removes `player_id` immediately from the world (`Ai_RemovePlayer`):
    /// guards against re-entry via bit `0x40000`, emits event `7`, detaches parking/dealer/listed/
    /// waiting/order-ref/present-ref/ambush/boss/hired/identity references, unregisters counters,
    /// and erases `player_id` from `self.players`.
    pub fn remove_player(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if !self.check_player_id(player_id, 18237, host) {
            return;
        }
        if (self.players[&player_id].flags & 0x40000) != 0 {
            return;
        }
        let is_foreign = (self.players[&player_id].flags & 0x100) != 0;
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.flags |= 0x40000;
        }
        let _ = self.ai_player_event(player_id, 7, 0, host);
        if !is_foreign {
            self.go_idle(player_id, host);
        }
        self.dealer_cancel_selling(player_id);
        if self.player_update_flags_get(player_id) {
            self.globals.i15c -= 1;
        }
        self.player_leave(player_id, 0);
        self.player_stop_waiting(player_id);

        let all_pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for other in all_pids {
            if let Some(pl) = self.players.get_mut(&other) {
                if let Some(v) = pl.primary_vehicle.as_mut() {
                    Self::clear_player_id_from_vehicle(v, player_id);
                }
                if let Some(v) = pl.trailer_vehicle.as_mut() {
                    Self::clear_player_id_from_vehicle(v, player_id);
                }
            }
        }
        for pr in self.presents.values_mut() {
            if let Some(v) = pr.vehicle.as_mut() {
                Self::clear_player_id_from_vehicle(v, player_id);
            }
        }
        for amb in &mut self.ambushes {
            if amb.assigned_player.id == Some(player_id) {
                amb.assigned_player = PlayerRef::default();
            }
        }

        let boss = self.players[&player_id].boss.id;
        if let Some(boss_id) = boss {
            self.player_give_back_cargo(boss_id, player_id, 1, host);
        } else {
            loop {
                let next_hired = self
                    .players
                    .get(&player_id)
                    .and_then(|p| p.hired_drivers.last())
                    .and_then(|r| r.id);
                let Some(hired_id) = next_hired else {
                    break;
                };
                if self.player_give_back_cargo(player_id, hired_id, 0, host) != 0 {
                    // Break if reference is stale so loop cannot spin.
                    if let Some(pl) = self.players.get_mut(&player_id) {
                        pl.hired_drivers.pop();
                    }
                }
            }
        }

        self.set_player_place(player_id, -1);
        self.unregister_player(player_id);
        self.players.remove(&player_id);
    }

    /// Removes every player flagged with `0x20000` (`Ai_KillDelayedPlayers`).
    pub fn kill_delayed_players(&mut self, host: &mut dyn AiHost) {
        loop {
            let next_dead = self
                .players
                .iter()
                .find(|(_, pl)| (pl.flags & 0x20000) != 0 && (pl.flags & 0x40000) == 0)
                .map(|(&pid, _)| pid);
            let Some(pid) = next_dead else {
                break;
            };
            self.remove_player(pid, host);
        }
    }

    /// Flags kind-9 parked dealers idle for `900..1020` s and farther than `2000` m from
    /// `camera_pos` with `0x20000`, then removes them (`Players_DropIdleFar`).
    pub fn players_drop_idle_far(&mut self, host: &mut dyn AiHost) {
        let now = self.globals.last_event_time;
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let Some((kind, created_time, pos)) = self
                .players
                .get(&pid)
                .map(|pl| (pl.kind, pl.created_time, pl.live_pos()))
            else {
                continue;
            };
            if kind != 9 {
                continue;
            }
            let r = rng_next_raw(&mut self.world_rng) % 120;
            let idle = now - created_time;
            if ge_or_unordered(f64::from(r + 900), idle) {
                continue;
            }
            if le_or_unordered(vec3_dist(self.camera_pos, pos), 2000.0) {
                continue;
            }
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.flags |= 0x20000;
            }
        }
        self.kill_delayed_players(host);
    }

    /// Re-seats far kind-9 parked dealers without a live vehicle (or > `700` m away) at their
    /// dealer position (`Players_DropFar`).
    pub fn players_drop_far(&mut self, host: &mut dyn AiHost) {
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let should_drop = {
                let Some(pl) = self.players.get(&pid) else {
                    continue;
                };
                if pl.kind != 9 {
                    false
                } else {
                    let far = vec3_dist(self.camera_pos, pl.live_pos()) > 700.0;
                    let has_live =
                        pl.vr_id != -1 && host.vehicle_exists(VehicleId::new(pl.vr_id as u32));
                    far || !has_live
                }
            };
            if should_drop {
                self.player_place_at_dealer(pid, host);
            }
        }
    }

    /// Finalizes a racing player's finish (`Ai_FinishPlayer`).
    pub fn finish_player(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        let is_human = self
            .players
            .get(&player_id)
            .is_some_and(crate::world::types::Player::is_local_human);
        if is_human {
            self.add_numbered_message(self.globals.i164, host);
        }
        let mut info = FinishEventInfo {
            delay: f64::from(rng_next_raw(&mut self.world_rng) % 360 + 360),
            ..FinishEventInfo::default()
        };
        let now = self.globals.last_event_time;
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.d800 = now - pl.d784;
            info.elapsed_time = pl.d800;
        }
        if self.globals.scenario == 0 {
            if self.globals.i164 == 0 && !self.listed_players.is_empty() {
                let k = if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.dw528 = pl.dw528.wrapping_add(1);
                    pl.dw528 as i32
                } else {
                    1
                };
                info.count = k;
                info.flags |= if k <= 1 { 1 } else { 3 };
                let level = (safe_sqrt(f64::from(k + 1)) as i32).min(3);
                info.level = level;
                self.add_arrivals(player_id, info.delay, level);
                info.sum = RACE_WIN_PRIZE;
                info.price = RACE_WIN_PRIZE;
            } else {
                if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.dw528 = 0;
                }
                info.sum = 0.0;
            }
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.money += info.sum;
            }
            if is_human && !eq_or_unordered(info.sum, 0.0) {
                let cents = (info.sum * 100.0) as i32;
                let fmt = self.message_text("YOU_MADE", host).to_owned();
                let msg = format_c_f64(&fmt, f64::from(cents) * 0.01);
                host.on_hud_message(&msg);
            }
            self.ai_player_finish_event(player_id, Some(&info), host);
            if is_human && (info.flags & 1) != 0 {
                // Deviation DEV-054: career ring-race win achievement signal (`scenario == 0`).
                host.on_achievement_signal(crate::host::AiAchievementSignal::RaceWon);
            }
        }
        if self.globals.scenario == 1 || self.globals.scenario == 2 {
            self.ai_player_finish_event(player_id, Some(&info), host);
        }
        if self.players.get(&player_id).is_some_and(|p| p.state == 5) {
            self.player_stop_waiting(player_id);
        }
        if is_human {
            self.players_reset_marks();
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.dw516 = 0;
                pl.dw520 = 0;
                pl.last_reported_place = -1;
            }
        }
        self.restart_wait_timer(host);
        0
    }

    /// Marks a racing player as finished (clearing bit `0x4000`, `Ai_FinishRacingPlayer`).
    pub fn finish_racing_player(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let now = self.globals.last_event_time;
        let was_racing = if let Some(pl) = self.players.get_mut(&player_id) {
            if (pl.flags & 0x4000) != 0 {
                pl.flags &= !0x4000;
                if (pl.flags & 0x100) == 0 {
                    pl.d800 = now - pl.d784;
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        if was_racing {
            if self.player_update_flags_get(player_id) {
                self.globals.i164 += 1;
                self.player_leave(player_id, 0);
                let msg = self.message_text("COMPETITOR_ARRIVED", host).to_owned();
                host.show_screen_message(&msg);
                // Deviation DEV-054: competitor arrival achievement signal.
                host.on_achievement_signal(crate::host::AiAchievementSignal::CompetitorArrived);
            }
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.dirty_sync = true;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Cargo goods generation, loading, delivery, and arrivals

    /// Generates a new [`OrderTemplateNode`] for town `town_idx` and entry `entry_idx`
    /// (`Ai_NewGoods`).
    pub fn new_goods(
        &mut self,
        town_idx: usize,
        entry_idx: usize,
        kind: i32,
        host: &mut dyn AiHost,
    ) -> Option<OrderTemplateNode> {
        let entry_flags = self.towns.get(town_idx)?.entries.get(entry_idx)?.flags;
        let cargo_id = if (entry_flags & 4) != 0 {
            self.merch_random(4, 4, host)?
        } else {
            self.town_merch_weighted(town_idx, if kind != 1 { 16 } else { 8 }, 28)?
        };
        let dest_town = self
            .town_find_5(town_idx, cargo_id)
            .map_or(u32::MAX, |t| t as u32);
        let due = rng_next_raw(&mut self.world_rng) % 300 + 200;
        let mut node = OrderTemplateNode {
            cargo_id: cargo_id as u32,
            illegal_cargo_id: u32::MAX,
            disguised_cargo_id: u32::MAX,
            dest_town,
            timestamp: self.globals.last_event_time + f64::from(due),
            duration: 0.0,
            reserved0: 0,
            reserved1: 0,
        };
        self.price_set(&mut node, town_idx);
        let is_oil = self
            .merchandise
            .get(cargo_id)
            .is_some_and(|m| (m.flags & 4) != 0);
        if !is_oil
            && self.local_human_rating_over(0.25)
            && rng_next_raw(&mut self.world_rng) % 5 == 2
        {
            let mask_val = (if kind != 1 { 16 } else { 8 }) | 1;
            if let Some(d) = self.merch_random_masked(mask_val, 25, host) {
                node.illegal_cargo_id = d as u32;
                node.disguised_cargo_id = node.cargo_id;
                node.cargo_id = d as u32;
            } else {
                node.illegal_cargo_id = u32::MAX;
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    200,
                    5936,
                    "Internal error 066321",
                    "",
                    "",
                ));
                host.on_sys_log("additional: ", kind);
            }
        }
        Some(node)
    }

    /// Sets `node.duration` from the best road route length between `from` and `node.dest_town`
    /// (`Goods_SetDistance`).
    pub fn goods_set_distance(
        &mut self,
        node: &mut OrderTemplateNode,
        from: PositionId,
        host: &mut dyn AiHost,
    ) {
        let dest_idx = node.dest_town as usize;
        if dest_idx >= self.towns.len() {
            return;
        }
        let to_node = self.town_id_or_first(dest_idx);
        let len = self.position_route_cost_best(0, from, PositionId::at_node(to_node), host);
        node.duration = GOODS_DISTANCE_SCALE * len;
    }

    /// Sets `order.route_duration` from the best road route length between `pos` and
    /// `order.dest_town` (`Order_CalcRoutePrice`).
    pub fn calc_order_route_price(
        &mut self,
        order: &mut PlayerOrder,
        pos: PositionId,
        host: &mut dyn AiHost,
    ) {
        let dest_idx = order.dest_town as usize;
        if dest_idx >= self.towns.len() {
            return;
        }
        let to_node = self.town_id_or_first(dest_idx);
        let len = self.position_route_cost_best(0, pos, PositionId::at_node(to_node), host);
        order.route_duration =
            order_calc_route_price(len, OrderPricingConfig::RETAIL_DEFAULTS.route_price_rate);
    }

    /// Initializes a runtime [`PlayerOrder`] from an [`OrderTemplateNode`] (`Order_Init4715f0`).
    pub(crate) fn init_order_from_template(
        &mut self,
        tmpl: &OrderTemplateNode,
        src_town: i32,
        pos: PositionId,
        quantity: f64,
        host: &mut dyn AiHost,
    ) -> PlayerOrder {
        let dest_idx = tmpl.dest_town as usize;
        let to_node = self
            .towns
            .get(dest_idx)
            .and_then(|t| (t.unload_node >= 0).then_some(t.unload_node));
        let town_title = self
            .towns
            .get(dest_idx)
            .map(|t| t.title.clone())
            .unwrap_or_default();
        let ot = OrderTemplate {
            cargo_id: CargoId::from_raw(tmpl.cargo_id as i32),
            slot_a: tmpl.illegal_cargo_id as i32,
            slot_b: tmpl.disguised_cargo_id as i32,
            dest_town: TownId::from_raw(tmpl.dest_town as i32),
            timestamp: tmpl.timestamp,
            duration: tmpl.duration,
        };
        let now = self.globals.last_event_time;
        let mut rec = OrderRecord::construct(now);
        let mut pending_diags = Vec::new();
        order_init_from_template(
            &mut rec,
            &ot,
            TownId::from_raw(src_town),
            pos,
            quantity,
            now,
            || to_node,
            |p, node| {
                node.map_or(0.0, |n| {
                    self.position_route_cost_best(0, p, PositionId::at_node(n), host)
                })
            },
            |d| pending_diags.push(d),
        );
        for d in pending_diags {
            host.on_diagnostic(d.to_ai_diagnostic(&town_title));
        }
        record_to_player_order(&rec)
    }

    /// Loads (`*quantity > 0.0`) or delivers (`*quantity < 0.0`) an order at `town_sort_key` /
    /// `order_id` (`Ai_LoadOrder`).
    ///
    /// Returns `0` on success, `-1` on invalid call/missing template, `-3`/`-4` over weight/volume,
    /// `-8` insufficient space, or `-10`/`-11` wrong trailer type for a local human.
    pub fn load_order(
        &mut self,
        player_id: PlayerId,
        town_sort_key: i32,
        order_id: usize,
        quantity: &mut f64,
        player_order_id: &mut i32,
        host: &mut dyn AiHost,
    ) -> i32 {
        if !self.check_player_id(player_id, 17678, host) {
            *player_order_id = -1;
            return -1;
        }
        let is_human = self.players[&player_id].is_local_human();
        if is_human {
            self.globals.last_human_load_time = self.globals.last_event_time;
        }
        *player_order_id = -1;
        let Some(town_idx) = self.town_by_id(town_sort_key, host) else {
            return -1;
        };
        let Some(entry) = self.towns[town_idx].entries.get(order_id).cloned() else {
            return -1;
        };
        let mut tmpl = None;
        if let Some(pl) = self.players.get(&player_id) {
            if let Some(drv) = pl.primary_vehicle.as_ref()
                && let Some(vd) = self.vehicles.get(drv.vehicle_descr_idx as usize)
                && matches!(vd.class, VehicleClass::Lorry | VehicleClass::Tractor)
            {
                tmpl = entry.slot0;
            }
            if !self.player_has_trader(player_id) {
                tmpl = entry.slot1;
            }
        }

        if (entry.flags & 1) != 0 {
            // Unloading / delivering.
            if ge_or_unordered(*quantity, 0.0) {
                return -1;
            }
            let mut delivered = false;
            let mut bonus = false;
            let mut sum = 0.0;
            let mut price = 0.0;
            let mut value = 0.0;
            let mut integrity_percent = 100_i32;
            let mut info = FinishEventInfo::default();
            loop {
                let found_idx = self
                    .player_orders_checked(player_id, host)
                    .iter()
                    .position(|o| o.dest_town == town_idx as i32);
                let Some(idx) = found_idx else {
                    break;
                };
                let ord = self.player_orders_checked(player_id, host)[idx].clone();
                if is_human {
                    let pct = (ord.remaining_fraction * 100.0) as i32;
                    integrity_percent = integrity_percent.min(pct);
                    let fmt = self.message_text("X_INTEGRITY", host).to_owned();
                    let msg = format_c_f64(&fmt, f64::from(pct));
                    host.on_hud_message(&msg);
                }
                if !bonus {
                    bonus = ord.order_kind == ORDER_KIND_STANDARD;
                }
                info.integrity = ord.remaining_fraction;
                let with_bonus =
                    (self.player_update_flags_get(player_id) || is_human) && ord.order_kind == 1;
                let rec = player_order_to_record(&ord);
                let cargo_val = self
                    .merchandise
                    .get(ord.cargo_id as usize)
                    .map_or(0.0, |m| m.max_price);
                let margin = order_margin(
                    &rec,
                    cargo_val,
                    f64::from(self.globals.i164),
                    with_bonus,
                    OrderPricingConfig::RETAIL_DEFAULTS.bonus_factor,
                    |d| host.on_diagnostic(d.to_ai_diagnostic("")),
                );
                sum += margin.margin;
                price = margin.price;
                value = margin.value;
                delivered = true;
                if let Some(orders) = self.player_orders_mut_checked(player_id, host) {
                    orders.remove(idx);
                }
            }
            let boss_id = self.players[&player_id].boss.id;
            if let Some(boss) = boss_id {
                if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.d536 += sum;
                }
                if let Some(bpl) = self.players.get_mut(&boss) {
                    bpl.money += sum;
                }
            } else if let Some(pl) = self.players.get_mut(&player_id) {
                pl.money += sum;
            }
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.d752 += sum;
            }
            info.delay = f64::from(self.world_rng.next_mod(360).unwrap_or(0) + 360);
            info.sum = sum;
            info.value = value;
            info.price = price;
            if self.player_update_flags_get(player_id) {
                if self.globals.i164 == 0 && delivered && !self.listed_players.is_empty() {
                    self.add_arrivals(player_id, info.delay, 1);
                }
                self.globals.i164 += 1;
                let msg = self.message_text("COMPETITOR_ARRIVED", host).to_owned();
                host.show_screen_message(&msg);
                // Deviation DEV-054: competitor arrival achievement signal.
                host.on_achievement_signal(crate::host::AiAchievementSignal::CompetitorArrived);
            } else if self.players[&player_id].kind == 1 {
                if self.globals.i164 == 0 && delivered && bonus && !self.listed_players.is_empty() {
                    let n = if let Some(pl) = self.players.get_mut(&player_id) {
                        pl.dw528 = pl.dw528.wrapping_add(1);
                        pl.dw528 as i32
                    } else {
                        1
                    };
                    info.count = n;
                    info.flags |= if n <= 1 { 1 } else { 3 };
                    let level = (safe_sqrt(f64::from(n + 1)) as i32).min(3);
                    info.level = level;
                    self.add_arrivals(player_id, info.delay, level);
                } else if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.dw528 = 0;
                }
            } else {
                self.maybe_arrival();
            }
            if is_human && !eq_or_unordered(sum, 0.0) {
                let fmt = self.message_text("YOU_MADE", host).to_owned();
                let msg = format_c_f64(&fmt, f64::from((sum * 100.0) as i32) * 0.01);
                host.on_hud_message(&msg);
            }
            if delivered {
                self.ai_player_finish_event(player_id, Some(&info), host);
                if is_human {
                    // Deviation DEV-054: cargo delivery achievement signal.
                    host.on_achievement_signal(crate::host::AiAchievementSignal::Delivery {
                        earnings: sum,
                        integrity_percent,
                    });
                }
            }
            *player_order_id = -1;
        } else {
            // Loading cargo.
            if le_or_unordered(*quantity, 0.0) {
                return -1;
            }
            let Some(tmpl) = tmpl else {
                *player_order_id = -1;
                return -1;
            };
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
            let (mut weight, mut volume) = (0.0, 0.0);
            for o in self.player_orders_checked(player_id, host) {
                if let Some(m) = self.merchandise.get(o.cargo_id as usize) {
                    weight += m.weight_per_unit * o.quantity;
                    volume += m.volume_per_unit * o.quantity;
                }
            }
            let (max_weight, max_volume) = self.player_all_costs(player_id, host);
            let (add_weight, add_volume, q) =
                self.costs_balance(player_id, tmpl.cargo_id as usize, host);
            if add_weight + weight > max_weight || add_volume + volume > max_volume {
                if is_human {
                    let msg = self.message_text("NOT_ENOUGH_SPACE", host).to_owned();
                    host.on_hud_message(&msg);
                }
                return -8;
            }
            if ge_or_unordered(weight - max_weight, 0.0) {
                return -3;
            }
            if ge_or_unordered(volume - max_volume, 0.0) {
                return -4;
            }
            *quantity = q;
            let new_ord = self.init_order_from_template(
                &tmpl,
                town_idx as i32,
                PositionId::at_node(entry.node_id),
                q,
                host,
            );
            let has_trailer = self.players[&player_id].trailer_vehicle.is_some();
            let merged_idx = {
                let Some(orders) = self.player_orders_mut_checked(player_id, host) else {
                    return -1;
                };
                if let Some(pos) = orders.iter().position(|o| {
                    o.cargo_id == new_ord.cargo_id && o.dest_town == new_ord.dest_town
                }) {
                    orders[pos].quantity += q;
                    pos
                } else {
                    orders.push(new_ord);
                    orders.len() - 1
                }
            };
            *player_order_id = merged_idx as i32;
            let is_zero = self
                .player_orders_checked(player_id, host)
                .get(merged_idx)
                .is_some_and(|o| eq_or_unordered(o.quantity, 0.0));
            if is_zero {
                *player_order_id = -1;
                if let Some(orders) = self.player_orders_mut_checked(player_id, host) {
                    orders.remove(merged_idx);
                }
            } else if let Some(mut ord) = self
                .player_orders_checked(player_id, host)
                .get(merged_idx)
                .cloned()
            {
                self.order_set_price(Some(player_id), &mut ord, false, has_trailer, host);
                if has_trailer {
                    ord.route_duration *= TRAILER_DURATION_FACTOR;
                    ord.deadline += (TRAILER_DURATION_FACTOR - 1.0) * tmpl.duration;
                }
                if let Some(orders) = self.player_orders_mut_checked(player_id, host)
                    && let Some(slot) = orders.get_mut(merged_idx)
                {
                    *slot = ord;
                }
                if is_human && let Some(pl) = self.players.get(&player_id) {
                    // Deviation DEV-054: cargo loaded at warehouse achievement signal.
                    let at_start_money = (pl.money - self.globals.start_money).abs() < 0.01;
                    let active_orders = pl.active_orders().map_or(0, <[PlayerOrder]>::len);
                    host.on_achievement_signal(crate::host::AiAchievementSignal::CargoLoaded {
                        at_start_money,
                        active_orders,
                    });
                }
            }
        }

        if is_human {
            let mut n = self.listed_players.len() as i32;
            while n + self.globals.i164 < self.globals.i160 {
                let before = n;
                self.add_competitor(host);
                n = self.listed_players.len() as i32;
                if before == n {
                    break;
                }
            }
        }
        self.account_for_change_in_load_state(player_id, host);
        0
    }

    /// Consumes a reached intermediate route waypoint and triggers order replanning / competitor
    /// retracing (`Ai_ActOnSemiArrival`).
    pub fn act_on_semi_arrival(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        let (hops_empty, route_len, pos_node, last_hop_node) = {
            let Some(pl) = self.players.get(&player_id) else {
                return 0;
            };
            (
                pl.hops.is_empty(),
                pl.route_targets.len(),
                pl.pos.node,
                pl.hops.last().map(|h| h.node),
            )
        };
        if hops_empty && route_len > 0 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                4260,
                "Internal error 325696",
                "",
                "",
            ));
        }
        if route_len > 2 {
            host.on_diagnostic(AiDiagnostic::new(0, 1, 4271, "Internal error 2562", "", ""));
        }
        if !hops_empty && route_len > 0 && last_hop_node == Some(pos_node) {
            let removed = if let Some(pl) = self.players.get_mut(&player_id) {
                let mut wps: Vec<crate::drivers::Waypoint> = pl
                    .route_targets
                    .iter()
                    .map(|r| crate::drivers::Waypoint {
                        id: r.i32_field,
                        pos: r.pos,
                        aux: 0,
                    })
                    .collect();
                let (new_len, ok) = waypoints_remove_node_in_place(&mut wps, pos_node);
                if ok {
                    wps.truncate(new_len);
                    pl.route_targets = wps
                        .into_iter()
                        .map(|w| crate::saveload::RouteEntryWire {
                            i32_field: w.id,
                            pos: w.pos,
                        })
                        .collect();
                }
                ok
            } else {
                false
            };
            if !removed {
                let empty_after = self
                    .players
                    .get(&player_id)
                    .is_some_and(|p| p.route_targets.is_empty());
                if empty_after {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        1,
                        4279,
                        "Internal error 23464",
                        "",
                        "",
                    ));
                } else if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.route_targets.pop();
                }
            }
            self.player_update_orders(player_id, host);
            if self.globals.scenario == 0 {
                self.retrace_competitor_regular(player_id, host);
            }
        }
        0
    }

    fn competitor_arrived(&mut self, pid: PlayerId, host: &mut dyn AiHost) {
        self.globals.i164 += 1;
        self.player_leave(pid, 0);
        let msg = self.message_text("COMPETITOR_ARRIVED", host).to_owned();
        host.show_screen_message(&msg);
        // Deviation DEV-054: competitor arrival achievement signal.
        host.on_achievement_signal(crate::host::AiAchievementSignal::CompetitorArrived);
    }

    fn arrival_send_to(&mut self, pid: PlayerId, host: &mut dyn AiHost) {
        let node = self.player_node(pid, host);
        self.go_to_node(pid, node, host);
    }

    /// Handles a computer player arriving at its target node (`Ai_ActOnArrival`).
    pub fn act_on_arrival(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        if !self.check_player_id(player_id, 5135, host) {
            return 0;
        }
        let kind = self.players[&player_id].kind;
        if kind == 1 {
            return 0;
        }
        if kind == 8 {
            let pos = self.players[&player_id].pos;
            self.arrive_at(player_id, pos, host);
            return 0;
        }

        let mut mode = self.globals.scenario;
        let state = self.players[&player_id].state;
        if mode == 1 || (mode == 0 && state == 5) {
            let count = self.players[&player_id].dw716 as i32;
            if count == 10 {
                let mut info = FinishEventInfo {
                    delay: f64::from(self.world_rng.next_mod(360).unwrap_or(0) + 360),
                    ..FinishEventInfo::default()
                };
                let now = self.globals.last_event_time;
                if let Some(pl) = self.players.get_mut(&player_id) {
                    if (pl.flags & 0x4000) != 0 {
                        pl.d800 = now - pl.d784;
                    }
                    info.elapsed_time = pl.d800;
                }
                if self.globals.i164 == 0 && !self.listed_players.is_empty() {
                    let n = if let Some(pl) = self.players.get_mut(&player_id) {
                        pl.dw528 = pl.dw528.wrapping_add(1);
                        pl.dw528 as i32
                    } else {
                        1
                    };
                    info.count = n;
                    info.flags |= if n <= 1 { 1 } else { 3 };
                    let level = (safe_sqrt(f64::from(n + 1)) as i32).min(3);
                    info.level = level;
                    self.add_arrivals(player_id, info.delay, level);
                } else if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.dw528 = 0;
                }
                if self.players[&player_id].kind != 1 {
                    self.ai_player_finish_event(player_id, Some(&info), host);
                }
                if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.dw716 = pl.dw716.wrapping_add(1);
                }
                if self.player_update_flags_get(player_id) {
                    self.competitor_arrived(player_id, host);
                }
                let is_human = self.players[&player_id].is_local_human();
                if !is_human {
                    self.player_stop_waiting(player_id);
                }
                let racing = if self.globals.scenario != 0 {
                    if !is_human {
                        self.player_clear_deadline(player_id);
                    }
                    self.globals.scenario != 0
                } else {
                    false
                };
                if !racing && !is_human {
                    self.player_stop_waiting(player_id);
                    if let Some(pl) = self.players.get_mut(&player_id) {
                        pl.state = 0;
                    }
                    self.player_set_deadline(player_id, 20.0, host);
                    let pos = self.players[&player_id].pos;
                    self.arrive_at(player_id, pos, host);
                    if let Some(pl) = self.players.get_mut(&player_id) {
                        pl.dw716 = 0;
                        pl.refresh_flags();
                    }
                    self.restart_wait_timer(host);
                    return 0;
                }
            } else if count > 10 {
                return 0;
            }
        } else if mode == 2 && (self.players[&player_id].dw716 as i32) < 11 {
            if self.players[&player_id].kind != 1 {
                self.ai_player_finish_event(player_id, None, host);
            }
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.dw716 = 11;
            }
            if !self.players[&player_id].is_local_human() {
                if self.player_update_flags_get(player_id) {
                    self.competitor_arrived(player_id, host);
                }
                self.player_stop_waiting(player_id);
                self.player_clear_deadline(player_id);
            }
        }

        let _ = self.ai_player_event(player_id, 8, 0, host);
        if self.ai_player_event(player_id, 10, 0, host) == 0 {
            return 0;
        }
        mode = self.globals.scenario;
        let state_now = self.players.get(&player_id).map_or(0, |p| p.state);
        if mode == 1 || (mode == 0 && state_now == 5) {
            self.race_next_checkpoint(player_id, host);
            return 0;
        }
        if mode == 2 {
            return 0;
        }

        match state_now {
            256 => {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    1,
                    5270,
                    "Internal error 073415",
                    "",
                    "",
                ));
            }
            257 => {
                if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.flags |= 0x400;
                }
                let t = f64::from(self.world_rng.next_mod(1500).unwrap_or(0) + 1200);
                self.player_set_deadline(player_id, t, host);
                let (m_idx, s_idx) = {
                    let pl = &self.players[&player_id];
                    (pl.parking_id, pl.parking_slot)
                };
                if m_idx >= 0
                    && s_idx >= 0
                    && let Some(slot) = self
                        .parkings
                        .get_mut(m_idx as usize)
                        .and_then(|m| m.slots.get_mut(s_idx as usize))
                {
                    slot.flags |= 2;
                }
                self.globals.dealers_busy += 1;
                if self.globals.dealers_busy > self.globals.dealers_target - 2
                    && let Some(due_pid) = self.pick_random_due_hire_player()
                {
                    self.go_idle(due_pid, host);
                }
            }
            _ if self.players.get(&player_id).is_some_and(|p| p.kind == 2) => {
                if state_now == 4 {
                    if let Some(first_goods) = self.player_first_goods(player_id).cloned() {
                        let mut pid_out = -1;
                        let mut q = -1_000_000.0;
                        if let Some(sort_key) = self
                            .towns
                            .get(first_goods.dest_town as usize)
                            .map(|t| t.sort_key)
                        {
                            self.load_order(player_id, sort_key, 0, &mut q, &mut pid_out, host);
                        }
                        if let Some(pl) = self.players.get_mut(&player_id) {
                            pl.state = 0;
                        }
                        self.player_set_deadline(player_id, 1.0, host);
                        self.send_for_something(player_id, host);
                        if let Some(pl) = self.players.get_mut(&player_id) {
                            pl.refresh_flags();
                        }
                    } else {
                        if let Some(pl) = self.players.get_mut(&player_id) {
                            pl.state = 0;
                        }
                        self.send_for_something(player_id, host);
                    }
                } else if state_now == 3 {
                    let (town_key, order_slot) = {
                        let pl = &self.players[&player_id];
                        (pl.aux_dw120 as i32, pl.aux_dw124 as usize)
                    };
                    let mut pid_out = -1;
                    let mut q = 1_000_000.0;
                    self.load_order(player_id, town_key, order_slot, &mut q, &mut pid_out, host);
                    if self.player_first_goods(player_id).is_none() {
                        self.trucker_next_order(player_id, host);
                    } else {
                        self.go_to_goods_town(player_id, host);
                        if let Some(pl) = self.players.get_mut(&player_id) {
                            pl.state = 4;
                        }
                    }
                    self.player_set_deadline(player_id, 1.0, host);
                } else {
                    let mut rng = self.world_rng;
                    let picked_town = self.town_find_4(&mut rng);
                    self.world_rng = rng;
                    if let Some(t_idx) = picked_town {
                        let sort_key = self.towns[t_idx].sort_key;
                        if let Some(pl) = self.players.get_mut(&player_id) {
                            pl.aux_dw120 = sort_key as u32;
                        }
                        let o = self.ai_random_order(Some(player_id), sort_key, host);
                        if let Some(pl) = self.players.get_mut(&player_id) {
                            pl.aux_dw124 = o as u32;
                        }
                        if o == -1 {
                            self.arrival_send_to(player_id, host);
                        } else {
                            self.go_to_order(player_id, sort_key, o as usize, host);
                            if let Some(pl) = self.players.get_mut(&player_id) {
                                pl.state = 3;
                            }
                        }
                    } else {
                        self.arrival_send_to(player_id, host);
                    }
                    self.player_set_deadline(player_id, 1.0, host);
                }
            }
            _ => {
                self.arrival_send_to(player_id, host);
            }
        }
        0
    }

    // -----------------------------------------------------------------------
    // Movement prescription & step advance

    /// Computes how far `player_id` advances this tick (`Ai_PrescribeAdvance`).
    pub fn prescribe_advance(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> f64 {
        let Some((vr_id, flags, kind, b504, b968, d976, vel)) = self
            .players
            .get(&player_id)
            .map(|p| (p.vr_id, p.flags, p.kind, p.flag_504, p.b968, p.d976, p.vel))
        else {
            return 0.0;
        };
        let dt = self.globals.last_event_time - self.globals.last_speed_time;
        if vr_id != -1 {
            let v = host.vehicle_target_speed(self, VehicleId::new(vr_id as u32));
            if v >= 0.0 {
                return dt * v;
            }
        }
        let human_speed = self.globals.d6a0;
        let mut s = if BASE_CRUISE_SPEED < human_speed {
            human_speed
        } else {
            BASE_CRUISE_SPEED
        };
        let damage = if vr_id == -1 {
            0.0
        } else {
            host.vehicle_value(VehicleId::new(vr_id as u32))
        };
        s *= 1.0 - damage * DAMAGE_SPEED_SCALE;

        if self.player_update_flags_get(player_id) && (flags & 0x100_0000) == 0 {
            let (ahead, lead) = self.human_lead(player_id);
            let mut r = lead.abs() / RUBBERBAND_LEAD_SCALE;
            if lt_or_unordered(r, 0.0) {
                r = 0.0;
            } else if r > 1.0 {
                r = 1.0;
            }
            if ahead {
                s = (RUBBERBAND_BEHIND_GAIN * r + 1.0) * human_speed;
                if self.globals.scenario == 0 && b504 == 0 {
                    self.retrace_competitor_regular(player_id, host);
                }
            } else {
                s = (1.0 - RUBBERBAND_AHEAD_GAIN * r) * human_speed;
                if self.globals.scenario == 0 && b504 != 0 {
                    self.retrace_competitor_regular(player_id, host);
                }
            }
            if lt_or_unordered(s, RUBBERBAND_MIN_SPEED) {
                s = RUBBERBAND_MIN_SPEED;
            }
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.flag_504 = u8::from(ahead);
            }
        }

        if kind == 5 {
            s *= POLICE_SPEED_MULTIPLIER;
        }

        if vr_id != -1 && host.vehicle_exists(VehicleId::new(vr_id as u32)) {
            let t = self.globals.last_event_time - self.globals.last_speed_time;
            if t > PRESCRIBE_MIN_DT {
                let mut m = 1.0;
                if !b968 {
                    let y = d976 + CURVE_DIST_OFFSET;
                    if y > 0.0 && y < CURVE_DIST_MAX {
                        m = d976 * CURVE_DIST_SCALE;
                    }
                }
                // shortcut: cap filter substeps at 100_000 on huge synthetic dt jumps
                let substeps = if t.is_finite() {
                    ((t * 100.0) as i32 - 1).clamp(0, 100_000)
                } else {
                    0
                };
                if let Some(pl) = self.players.get_mut(&player_id) {
                    for _ in 0..substeps {
                        pl.filter448.update(m);
                    }
                    s *= pl.filter448.update(m);
                }
                if d976 > 0.0 {
                    let len = safe_sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z);
                    let lim = len + len * len * BRAKE_ACCEL_FACTOR / (d976 + BRAKE_DIST_EPS) * t;
                    if s > lim {
                        s = lim;
                    }
                }
            }
        }
        (self.globals.last_event_time - self.globals.last_speed_time) * s
    }

    /// Advances `player_id` along its hops by `offset` (firing `on_node_pass`) and updates its
    /// position (`Ai_AdvancePlayer`).
    pub fn advance_player_step(
        &mut self,
        player_id: PlayerId,
        offset: &mut f64,
        host: &mut dyn AiHost,
    ) {
        let Some(pos) = self.players.get(&player_id).map(|p| p.pos) else {
            return;
        };
        let next = self.advance_player_position(player_id, pos, offset, true, host);
        self.set_player_position(player_id, next, host);
    }

    // -----------------------------------------------------------------------
    // Competition tracking, advancement, and standings

    /// Returns `(ahead, human.d496 - pl.d496)` (`Ai_HumanLead`).
    #[must_use]
    pub fn human_lead(&self, player_id: PlayerId) -> (bool, f64) {
        let h_adv = self.local_human_player().map_or(0.0, |h| h.d496);
        let p_adv = self.players.get(&player_id).map_or(0.0, |p| p.d496);
        let d = h_adv - p_adv;
        (d > 0.0, d)
    }

    /// Recomputes `pl.d496` as `-distance_to_goods_town` (using road route cost beyond `100` m,
    /// `Ai_UpdateAdvancementRegular`).
    pub fn update_advancement_regular(
        &mut self,
        player_id: PlayerId,
        position: PositionId,
        host: &mut dyn AiHost,
    ) {
        let r = if let Some(first_goods) = self.player_first_goods(player_id) {
            let dest_idx = first_goods.dest_town as usize;
            if dest_idx < self.towns.len() {
                let town_node = self.town_id_or_first(dest_idx);
                let live_pos = self.players[&player_id].live_pos();
                let mut dist = if town_node >= 0
                    && let Some(rn) = self.road_net.nodes.get(town_node as usize)
                {
                    vec3_dist(rn.pos, live_pos)
                } else {
                    0.0
                };
                if dist > 100.0 && town_node >= 0 {
                    let mut adapter = NetworkRouteAdapter {
                        road_net: &self.road_net,
                        route_tables: &mut self.route_tables,
                        host,
                    };
                    dist = position_cost(
                        &mut adapter,
                        0,
                        position,
                        PositionId::at_node(town_node),
                        DEFAULT_NODE_SNAP_EPSILON,
                    )
                    .0;
                }
                dist
            } else {
                0.0
            }
        } else {
            0.0
        };
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.d496 = -r;
        }
    }

    /// Updates advancement for the human and every listed competitor, flipping `flag_505` whenever
    /// a competitor's advancement changes by more than `1.0` (`Ai_UpdateAdvancementsRegular`).
    pub fn update_advancements_regular(&mut self, host: &mut dyn AiHost) {
        if self.listed_players.is_empty() {
            return;
        }
        let Some((h_id, h_state, h_pos)) =
            self.local_human_player().map(|h| (h.id, h.state, h.pos))
        else {
            return;
        };
        if h_state == 5 {
            return;
        }
        self.update_advancement_regular(h_id, h_pos, host);
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            if !self.player_update_flags_get(pid) {
                continue;
            }
            let (before, pos) = {
                let pl = &self.players[&pid];
                (pl.d496, pl.pos)
            };
            self.update_advancement_regular(pid, pos, host);
            if let Some(pl) = self.players.get_mut(&pid) {
                let ch = (pl.d496 - before).abs();
                if ch > 1.0 {
                    pl.flag_505 = u8::from(pl.flag_505 == 0);
                }
            }
        }
    }

    /// Counts how many listed competitors are ahead of the human and the minimum `|lead|`
    /// (`Ai_CalculateNewPlace`).
    pub fn calculate_new_place(&mut self) -> (i32, f64) {
        let mut place = 0i32;
        let mut min_delta = f64::MAX;
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            if !self.player_update_flags_get(pid) {
                continue;
            }
            let (ahead, lead) = self.human_lead(pid);
            if !ahead {
                place += 1;
            }
            let d = lead.abs();
            if lt_or_unordered(d, min_delta) {
                min_delta = d;
            }
        }
        (place, min_delta)
    }

    /// Recomputes the human's competition rank (`dw520`) and competitor count (`dw516`), probing
    /// the 4 `±12.0` transform offsets when `min_delta > 12.0` (`Ai_RecalculateCompetitionPlace`).
    pub fn recalculate_competition_place(&mut self, host: &mut dyn AiHost) {
        let (mut n, mut best) = self.calculate_new_place();
        if le_or_unordered(best, COMPETITION_OFFSET_THRESHOLD) {
            return;
        }
        let Some((h_id, h_state, h_room, h_pos, h_mat)) = self
            .local_human_player()
            .map(|h| (h.id, h.state, h.room_id, h.pos, h.transform))
        else {
            return;
        };
        let comp_cnt = self.competitors_count() as u32;
        if let Some(h) = self.players.get_mut(&h_id) {
            h.dw516 = comp_cnt;
        }
        let place = self.globals.i164 + n;
        if self.globals.scenario == 0 && h_state != 5 {
            for offset in COMPETITION_OFFSETS {
                // DMatrix_Multiply(translation(offset), h_mat) => world translation = h_mat * offset
                let wx = h_mat[0] * offset.x + h_mat[3] * offset.y + h_mat[6] * offset.z + h_mat[9];
                let wy =
                    h_mat[1] * offset.x + h_mat[4] * offset.y + h_mat[7] * offset.z + h_mat[10];
                let wz =
                    h_mat[2] * offset.x + h_mat[5] * offset.y + h_mat[8] * offset.z + h_mat[11];
                let pos = self
                    .road_net
                    .get_position_id_ex(h_room, DVec3::new(wx, wy, wz), |d| {
                        emit_spatial_diag(host, d)
                    });
                if position_is_nowhere(pos) {
                    continue;
                }
                self.update_advancement_regular(h_id, pos, host);
                (n, best) = self.calculate_new_place();
                let _ = best;
                if place > self.globals.i164 + n {
                    if let Some(h) = self.players.get_mut(&h_id) {
                        h.dw520 = (self.globals.i164 + n) as u32;
                    }
                    return;
                }
            }
            self.update_advancement_regular(h_id, h_pos, host);
        }
        if let Some(h) = self.players.get_mut(&h_id) {
            h.dw520 = place as u32;
        }
    }

    /// Retraces a listed competitor either toward the human (when behind and `b840` is set) or
    /// directly toward its delivery town (`Ai_RetraceCompetitorRegular`).
    pub fn retrace_competitor_regular(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if !self.player_update_flags_get(player_id)
            || self.players.get(&player_id).is_none_or(|p| p.state == 5)
        {
            return;
        }
        let (ahead, _) = self.human_lead(player_id);
        let chase_human = ahead && self.players.get(&player_id).is_some_and(|p| p.b840);
        if chase_human {
            if let Some(h_pos) = self.local_human_player().map(|h| h.pos) {
                self.player_go_to(player_id, h_pos, 2, host);
            }
        } else {
            self.player_remove_waypoint(player_id, 2, host);
        }
    }

    /// Recomputes competition place and shows `YOU_ARE_%d` (clamped `0..=9`) whenever the human's
    /// place changes (`Ai_ReportCompetitionState`).
    pub fn report_competition_state(&mut self, host: &mut dyn AiHost) {
        if self.listed_players.is_empty() {
            return;
        }
        self.recalculate_competition_place(host);
        let _ = self.calculate_new_place();
        let changed_place = self.local_human_player().and_then(|h| {
            let cur = h.dw520 as i32;
            if cur != h.last_reported_place {
                Some((h.id, cur))
            } else {
                None
            }
        });
        if let Some((h_id, cur)) = changed_place {
            if let Some(h) = self.players.get_mut(&h_id) {
                h.last_reported_place = cur;
            }
            let clamped = cur.min(9);
            if clamped >= 0 {
                self.show_numbered_message(clamped, host);
            }
        }
    }

    fn competitor_take(&mut self, human_id: PlayerId, host: &mut dyn AiHost) {
        let Some(goods) = self.player_first_goods(human_id).cloned() else {
            return;
        };
        let at = self
            .road_net
            .point_of(goods.pos, |d| emit_spatial_diag(host, d));
        if !self.room_for_player(at) {
            return;
        }
        let found = self
            .find_trade_partner(human_id, false, false, host)
            .or_else(|| self.find_trade_partner(human_id, false, true, host));
        let Some(f_id) = found else {
            return;
        };
        self.player_clear_order_lists(f_id);
        self.take_order(f_id, &goods, host);
        self.suppress_events = true;
        self.player_place(f_id, goods.pos, host);
        if (goods.dest_town as usize) < self.towns.len() {
            let town_node = self.town_id_or_first(goods.dest_town as usize);
            self.player_go_to(f_id, PositionId::at_node(town_node), 1, host);
        }
        let f_pos = self.players[&f_id].pos;
        let q = self
            .road_net
            .point_of(f_pos, |d| emit_spatial_diag(host, d));
        if vec3_dist(self.camera_pos, q) < COMPETITOR_ADVANCE_RANGE {
            let x = f64::from(self.globals.i160 * 400 - 400);
            let y = goods.route_cost * 0.33;
            let mut r = if x <= y { x } else { y };
            if r < 400.0 {
                r = 400.0;
            } else if !le_or_unordered(r, 3000.0) {
                r = 3000.0;
            }
            let gap = if self.globals.i160 > 1 {
                r / f64::from(self.globals.i160 - 1)
            } else {
                400.0
            };
            for k in 0..(COMPETITOR_ADVANCE_RANGE as i32) {
                let wp = self
                    .road_net
                    .point_of(self.players[&f_id].pos, |d| emit_spatial_diag(host, d));
                if !le_or_unordered(vec3_dist(self.camera_pos, wp), COMPETITOR_ADVANCE_RANGE) {
                    break;
                }
                let mut step = 4.0;
                self.advance_player_step(f_id, &mut step, host);
                if ge_or_unordered(f64::from(k + 1), COMPETITOR_ADVANCE_RANGE) {
                    break;
                }
            }
            let c = (gap * (1.0 / 3.0)) as i32 as u32;
            let rnd = if c > 0 {
                rng_next_raw(&mut self.world_rng) % c
            } else {
                0
            };
            let mut step = f64::from(rnd) + (self.listed_players.len() as f64) * gap;
            self.advance_player_step(f_id, &mut step, host);
        }
        self.mark_player_listed(f_id);
        if let Some(pl) = self.players.get_mut(&f_id) {
            pl.state = 4;
        }
        self.player_end_deal(f_id, host);
        if let Some(pl) = self.players.get_mut(&f_id) {
            pl.refresh_flags();
        }
        let pos_now = self.players[&f_id].pos;
        self.update_advancement_regular(f_id, pos_now, host);
        self.suppress_events = false;
    }

    /// Populates competitors near the human's active regular cargo order (`Ai_AddCompetitor`).
    pub fn add_competitor(&mut self, host: &mut dyn AiHost) {
        let Some((human_id, h_state, h_pos)) =
            self.local_human_player().map(|h| (h.id, h.state, h.pos))
        else {
            return;
        };
        if h_state == 5 {
            return;
        }
        let goods = self.player_first_goods(human_id).cloned();
        let valid_regular = goods.as_ref().is_some_and(|g| {
            g.order_kind == ORDER_KIND_STANDARD
                && self
                    .merchandise
                    .get(g.cargo_id as usize)
                    .is_none_or(|m| (m.flags & 4) == 0)
        });
        if !valid_regular {
            self.player_check_goods(human_id);
            self.player_check_town_aa(human_id, host);
            return;
        }
        let goods = goods.expect("checked");
        if self.globals.i15c == 0 {
            self.ai_random_traffic();
        }
        if self.competitors_count() == 0 {
            let cost = self.position_route_cost_best(0, goods.pos, h_pos, host);
            if cost > 1000.0 {
                self.provide_competition_special(host);
                return;
            }
        }
        while self.competitors_count() < self.globals.i15c {
            let Some(f_id) = self.find_partner_near_goods(human_id, goods.pos, goods.dest_town)
            else {
                break;
            };
            self.mark_player_listed(f_id);
            let f_pos = self.players[&f_id].pos;
            self.update_advancement_regular(f_id, f_pos, host);
        }
        self.competitor_take(human_id, host);
        for (i, &pid) in self.listed_players.iter().enumerate() {
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.b840 = i % 3 == 0;
            }
        }
    }

    /// Populates competitors around the human's current road position when the human is already
    /// > `1000` m past the pickup node (`Ai_ProvideCompetitionSpecial`).
    pub fn provide_competition_special(&mut self, host: &mut dyn AiHost) {
        let Some((human_id, h_pos)) = self.local_human_player().map(|h| (h.id, h.pos)) else {
            return;
        };
        let Some(goods) = self.player_first_goods(human_id).cloned() else {
            return;
        };
        while self.competitors_count() < self.globals.i15c {
            let found = self
                .find_trade_partner(human_id, false, false, host)
                .or_else(|| self.find_trade_partner(human_id, false, true, host));
            let Some(f_id) = found else {
                break;
            };
            self.player_clear_order_lists(f_id);
            self.take_order(f_id, &goods, host);
            self.suppress_events = true;
            self.player_place(f_id, goods.pos, host);
            if (goods.dest_town as usize) < self.towns.len() {
                let town_node = self.town_id_or_first(goods.dest_town as usize);
                self.player_go_to(f_id, PositionId::at_node(town_node), 1, host);
            }
            let at = self
                .road_net
                .point_of(h_pos, |d| emit_spatial_diag(host, d));
            self.set_player_position_all(f_id, at, host);
            let mut k = self.globals.i160 - self.listed_players.len() as i32 - self.globals.i164;
            if k <= 0 {
                k -= 1;
            }
            let r = rng_next_raw(&mut self.world_rng) % 20;
            let mut v = f64::from(r) + f64::from(k) * 150.0 - 10.0;
            if v > -150.0 && v < 0.0 {
                v = -150.0;
            } else if lt_or_unordered(v, 150.0) && v > 0.0 {
                v = 150.0;
            }
            self.advance_player_step(f_id, &mut v, host);
            self.mark_player_listed(f_id);
            if let Some(pl) = self.players.get_mut(&f_id) {
                pl.state = 4;
            }
            self.player_end_deal(f_id, host);
            if let Some(pl) = self.players.get_mut(&f_id) {
                pl.refresh_flags();
            }
            let f_pos = self.players[&f_id].pos;
            self.update_advancement_regular(f_id, f_pos, host);
            self.suppress_events = false;
        }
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
    use crate::world::tasks::{ScheduledTask, TaskKind};
    use crate::world::types::{
        Ambush, AmbushKind, DEFAULT_AMBUSH_DISTANCE, DriverSex, Merchandise, NameEntry, NodeMeta,
        Parking, ParkingSlot, Present, ResourceEntry, ResourceOption, Town, TownEntry,
        VehicleDescr,
    };

    fn make_actor_world() -> (AiWorld, NullAiHost) {
        let mut net = RoadNetwork::new();
        net.rooms.push(RoomGeom {
            name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            objects: Vec::new(),
            edges: Vec::new(),
        });
        let coords = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(100.0, 0.0, 0.0),
            DVec3::new(300.0, 0.0, 0.0),
            DVec3::new(600.0, 0.0, 0.0),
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
        // Bidirectional cycle 0 <-> 1 <-> 2 <-> 3 <-> 0
        let pairs = [
            (0usize, 1usize),
            (1, 2),
            (2, 3),
            (3, 0),
            (1, 0),
            (2, 1),
            (3, 2),
            (0, 3),
        ];
        for (eid, (a, b)) in pairs.into_iter().enumerate() {
            net.edges.push(RoadEdgeGeom {
                id: eid as i32,
                from_node: a as i32,
                to_node: b as i32,
                objects: vec![RoadObjectGeom::new(
                    0,
                    0,
                    RoadObjectShape::from_polyline(vec![coords[a], coords[b]]),
                )],
                ..RoadEdgeGeom::default()
            });
            net.nodes[a].edges_out.push(eid as i32);
            net.nodes[b].edges_in.push(eid as i32);
        }
        net.finish_network();
        net.collect_room_edges();

        let mut world = AiWorld::new();
        world.road_net = net;
        world.node_meta = vec![
            NodeMeta {
                name: "node_store_0000".to_owned(),
                ..NodeMeta::default()
            },
            NodeMeta {
                name: "pos_town_1".to_owned(),
                ..NodeMeta::default()
            },
            NodeMeta {
                name: "pos_town_2".to_owned(),
                ..NodeMeta::default()
            },
            NodeMeta {
                name: "pos_park_0".to_owned(),
                ..NodeMeta::default()
            },
        ];
        for (i, m) in world.node_meta.iter().enumerate() {
            world.node_name_map.insert(m.name.clone(), i);
        }
        world.messages = vec![
            ("YOU_ARE_0".to_owned(), "You are 1st".to_owned()),
            ("YOU_ARE_1".to_owned(), "You are 2nd".to_owned()),
            ("YOU_CAME_0".to_owned(), "Came 1st".to_owned()),
            ("YOU_CAME_1".to_owned(), "Came 2nd".to_owned()),
            ("X_INTEGRITY".to_owned(), "Integrity %.0f".to_owned()),
            (
                "LOAD_AT_A_NORMAL_SEMITRAILER".to_owned(),
                "Need normal".to_owned(),
            ),
            ("LOAD_AT_AN_OIL_TANK".to_owned(), "Need tank".to_owned()),
            ("NOT_ENOUGH_SPACE".to_owned(), "No space".to_owned()),
        ];
        world.resources = (0..CARGO_ITEM_SLOTS)
            .map(|i| ResourceEntry {
                id: format!("res{i}"),
                options: vec![
                    ResourceOption {
                        label: "base".to_owned(),
                        factor: 0.0,
                    },
                    ResourceOption {
                        label: "upg".to_owned(),
                        factor: 50.0,
                    },
                ],
            })
            .collect();
        world.merchandise = vec![
            Merchandise {
                id: "NORMAL_A".to_owned(),
                weight_per_unit: 10.0,
                volume_per_unit: 5.0,
                base_price: 0.2,
                max_price: 200.0,
                flags: 16,
                fragility: 0.5,
                category: 1,
                price_scale: 1.0,
                display_name: "Cargo A".to_owned(),
            },
            Merchandise {
                id: "OIL_B".to_owned(),
                weight_per_unit: 8.0,
                volume_per_unit: 8.0,
                base_price: 0.15,
                max_price: 300.0,
                flags: 4,
                fragility: 0.3,
                category: 4,
                price_scale: 1.0,
                display_name: "Oil B".to_owned(),
            },
            Merchandise {
                id: "CONTRA_C".to_owned(),
                weight_per_unit: 5.0,
                volume_per_unit: 5.0,
                base_price: 0.1,
                max_price: 500.0,
                flags: 1 | 16,
                fragility: 0.2,
                category: 2,
                price_scale: 2.0,
                display_name: "Contra C".to_owned(),
            },
        ];
        world.vehicles = vec![
            VehicleDescr {
                index: 0,
                id: "TRUCK_A".to_owned(),
                class: VehicleClass::Lorry,
                owner_kind: 2,
                tech_type_idx: 0,
                weight_param: 20_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![1, 2, 7, 9],
                ..VehicleDescr::default()
            },
            VehicleDescr {
                index: 1,
                id: "TRACTOR_A".to_owned(),
                class: VehicleClass::Tractor,
                owner_kind: 2,
                tech_type_idx: 1,
                weight_param: 35_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![1, 2, 7, 9],
                trailer_indices: vec![2],
                ..VehicleDescr::default()
            },
            VehicleDescr {
                index: 2,
                id: "SEMI_A".to_owned(),
                class: VehicleClass::Semitrailer,
                owner_kind: 2,
                tech_type_idx: 2,
                weight_param: 12_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![1, 2],
                ..VehicleDescr::default()
            },
            VehicleDescr {
                index: 3,
                id: "POLICE_A".to_owned(),
                class: VehicleClass::Car,
                owner_kind: 5,
                tech_type_idx: 3,
                weight_param: 15_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![5],
                ..VehicleDescr::default()
            },
            VehicleDescr {
                index: 4,
                id: "CAR_A".to_owned(),
                class: VehicleClass::Car,
                owner_kind: 8,
                tech_type_idx: 4,
                weight_param: 8_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![8],
                ..VehicleDescr::default()
            },
        ];
        world.names = vec![
            NameEntry {
                name: "Driver0".to_owned(),
                sex: DriverSex::Male,
                role: DriverRole::Trucker,
                portrait_id: 7,
                rank_id: 0,
                skill_a: 0.9,
                skill_b: 0.9,
                ..NameEntry::default()
            },
            NameEntry {
                name: "Driver1".to_owned(),
                sex: DriverSex::Female,
                role: DriverRole::Trucker,
                portrait_id: 2,
                rank_id: 2,
                skill_a: 0.8,
                skill_b: 0.8,
                ..NameEntry::default()
            },
            NameEntry {
                name: "Cop0".to_owned(),
                sex: DriverSex::Male,
                role: DriverRole::Police,
                portrait_id: 3,
                rank_id: 1,
                skill_a: 1.0,
                skill_b: 1.0,
                ..NameEntry::default()
            },
        ];
        world.towns = vec![
            Town {
                name: "t0".to_owned(),
                title: "Town Zero".to_owned(),
                sort_key: 0,
                entries: vec![
                    TownEntry {
                        node_id: 0,
                        flags: 1, // unload bay
                        slot0: None,
                        slot1: None,
                    },
                    TownEntry {
                        node_id: 1,
                        flags: 0, // load bay
                        slot0: None,
                        slot1: None,
                    },
                ],
                merchandise_ids: vec![0, 1, 2],
                town_costs: vec![0.0, 200.0],
                unload_node: 0,
                primary_node: 1,
                ..Town::default()
            },
            Town {
                name: "t1".to_owned(),
                title: "Town One".to_owned(),
                sort_key: 1,
                entries: vec![
                    TownEntry {
                        node_id: 2,
                        flags: 1, // unload bay
                        slot0: None,
                        slot1: None,
                    },
                    TownEntry {
                        node_id: 2,
                        flags: 0, // load bay
                        slot0: None,
                        slot1: None,
                    },
                ],
                merchandise_ids: vec![0],
                town_costs: vec![200.0, 0.0],
                unload_node: 2,
                primary_node: 2,
                ..Town::default()
            },
        ];
        world.parkings = vec![Parking {
            name: "p0".to_owned(),
            title: "Park Zero".to_owned(),
            sort_key: 0,
            slots: vec![
                ParkingSlot {
                    node_id: 3,
                    flags: 2 | 4,
                    occupant: None,
                    location: "loc3".to_owned(),
                    assortment: vec![0, 1],
                },
                ParkingSlot {
                    node_id: 1,
                    flags: 4,
                    occupant: None,
                    location: "loc1".to_owned(),
                    assortment: vec![0],
                },
            ],
            occupied_count: 0,
            assortment_cap: 4.0,
            anchor_pos: coords[3],
        }];
        world.globals.last_event_time = 100.0;
        let mut host = NullAiHost {
            game_time: 100.0,
            ai_event_return: 1,
            ..NullAiHost::new()
        };
        host.car_type_costs.insert(0, (500.0, 500.0));
        host.car_type_costs.insert(1, (200.0, 200.0));
        host.car_type_costs.insert(2, (800.0, 800.0));
        host.car_type_costs.insert(3, (100.0, 100.0));
        host.car_type_costs.insert(4, (100.0, 100.0));
        (world, host)
    }

    #[test]
    fn stage_4a6_external_accessors_mirror_handles_and_validate_ids() {
        let (mut world, mut host) = make_actor_world();
        let pid = world.add_player("driver");
        world.players.get_mut(&pid).unwrap().kind = 5;
        world.players.get_mut(&pid).unwrap().primary_vehicle = Some(new_driver_vehicle(3));
        world.players.get_mut(&pid).unwrap().place_id = 2;
        world.players.get_mut(&pid).unwrap().logo_idx = 4;

        // player_set_vehicle_id mirrors into primary_vehicle.id0 and detects duplicate vr_id.
        world.player_set_vehicle_id(pid, 77, &mut host);
        assert_eq!(world.players[&pid].vr_id, 77);
        assert_eq!(
            world.players[&pid].primary_vehicle.as_ref().unwrap().id0,
            77
        );
        let pid2 = world.add_player("driver2");
        world.player_set_vehicle_id(pid2, 77, &mut host);
        assert!(host.diagnostics.iter().any(|d| d.line == 398));

        // query_speed_limit returns ambush limit for kind 5, else DEFAULT_AMBUSH_DISTANCE.
        world.ambushes.push(Ambush {
            name: "amb0".to_owned(),
            kind: AmbushKind::Police,
            assigned_player: PlayerRef {
                id: Some(pid),
                name: Some("driver".to_owned()),
            },
            distance_limit: 22.5,
            ..Ambush::default()
        });
        assert_eq!(world.query_speed_limit(pid, &mut host), 22.5);
        assert_eq!(
            world.query_speed_limit(pid2, &mut host),
            DEFAULT_AMBUSH_DISTANCE
        );
        assert_eq!(
            world.query_speed_limit(PlayerId::new(999), &mut host),
            DEFAULT_AMBUSH_DISTANCE
        );
        assert!(host.diagnostics.iter().any(|d| d.line == 11493));

        // set_present_vehicle_id mirrors into Present::vehicle.id0; invalid ID emits 16685/16594.
        let pr_id = world.insert_present(Present {
            state_flags: 0x60,
            vehicle: Some(new_driver_vehicle(2)),
            ..Present::default()
        });
        world.set_present_vehicle_id(pr_id, 88, &mut host);
        assert_eq!(world.presents[&pr_id].category_flags, 88);
        assert_eq!(world.presents[&pr_id].vehicle.as_ref().unwrap().id0, 88);
        assert_eq!(world.present_state_flags(pr_id, &mut host), 0x60);
        world.set_present_vehicle_id(9999, 1, &mut host);
        assert_eq!(world.present_state_flags(9999, &mut host), 0);
        assert!(host.diagnostics.iter().any(|d| d.line == 16685));
        assert!(host.diagnostics.iter().any(|d| d.line == 16594));

        // player_set_money updates balance and schedules Bankrupt when < 0.
        world.player_set_money(pid, -500.0, &mut host);
        assert_eq!(world.player_money(pid, &mut host), -500.0);
        assert!(
            world
                .scheduler
                .tasks
                .iter()
                .any(|t| matches!(t.kind, TaskKind::Bankrupt { player } if player == pid))
        );

        // flags, flag_20000, road slot, set_976, rank, logo, vehicle slots, route trace.
        world.player_set_flags(pid, 0x400, &mut host);
        assert_eq!(world.player_flags(pid) & 0x400, 0x400);
        world.player_set_flag_20000(pid, &mut host);
        assert_ne!(world.players[&pid].flags & 0x20000, 0);
        world.player_set_road_slot(pid, 7, &mut host);
        assert_eq!(world.players[&pid].current_road_slot, 7);
        world.player_reset_road_slot(pid, &mut host);
        assert_eq!(world.players[&pid].current_road_slot, 4096);
        world.player_set_976(pid, true, 42.5, &mut host);
        assert!(world.players[&pid].b968);
        assert_eq!(world.players[&pid].d976, 42.5);
        assert_eq!(world.player_place_rank(pid, &mut host), 3);
        assert_eq!(world.player_company_logo(pid, &mut host), -1); // solo driver -> -1
        world
            .players
            .get_mut(&pid)
            .unwrap()
            .hired_drivers
            .push(PlayerRef {
                id: Some(pid2),
                name: Some("driver2".to_owned()),
            });
        assert_eq!(world.player_company_logo(pid, &mut host), 4);

        let slots = [ServiceSlotWire { dw0: 3, d8: 0.75 }; SERVICE_SLOT_COUNT];
        assert_eq!(world.player_set_vehicle_slots(pid, &slots), 0);
        assert_eq!(
            world.players[&pid].primary_vehicle.as_ref().unwrap().slots[0].dw0,
            3
        );

        world.route_trace_between_nodes(pid, 0, 2, &mut host);
        assert_eq!(world.players[&pid].pos.node, 0);
        assert!(!world.players[&pid].hops.is_empty());

        // clear_world_and_tasks clears both world state and task scheduler.
        world
            .scheduler
            .push(ScheduledTask::periodic(TaskKind::FormOrders, 0.0, 10.0));
        world.clear_world_and_tasks();
        assert!(world.players.is_empty());
        assert!(world.scheduler.tasks.is_empty());
    }

    #[test]
    fn spawning_dual_rng_unregister_quirk_and_immediate_vs_delayed_removal() {
        let (mut world, mut host) = make_actor_world();
        world.globals.scenario = 1;
        world.vehicle_free_mask = vec![true; world.vehicles.len()];

        // Dual-RNG create_player_random: truck from start_rng, trailer from world_rng.
        let before_start = world.start_rng;
        let before_world = world.world_rng;
        let pid = world.create_player_random(2, true, &mut host);
        assert_ne!(world.start_rng, before_start);
        assert_ne!(world.world_rng, before_world);
        let veh_idx = world.players[&pid]
            .primary_vehicle
            .as_ref()
            .unwrap()
            .vehicle_descr_idx as usize;
        assert!(!world.vehicle_free_mask[veh_idx]);
        world.register_player(pid);
        assert_eq!(world.vehicles[veh_idx].active_count, 1);
        assert_eq!(world.globals.kind_counts[2], 1);

        // unregister_player preserves retail active_count += 1, kind_counts -= 1.
        world.unregister_player(pid);
        assert_eq!(world.vehicles[veh_idx].active_count, 2);
        assert_eq!(world.globals.kind_counts[2], 0);
        // Re-register so remove_player exercises full teardown cleanly.
        world.register_player(pid);

        // Immediate remove_player emits event 7, detaches links, and removes player right away.
        world.emit_player_created_events(pid, &mut host);
        world.mark_player_listed(pid);
        world.remove_player(pid, &mut host);
        assert!(!world.players.contains_key(&pid));
        assert!(!world.listed_players.contains(&pid));
        assert!(host.ai_events.iter().any(|&(p, k, _)| p == pid && k == 7));

        // kill_delayed_players removes only players marked with 0x20000.
        let keep = world.add_player("keep");
        let doomed = world.add_player("doomed");
        world.players.get_mut(&doomed).unwrap().flags |= 0x20000;
        world.kill_delayed_players(&mut host);
        assert!(world.players.contains_key(&keep));
        assert!(!world.players.contains_key(&doomed));

        // create_players_regular sets filter728 = 0.0 on non-1/2 kinds (scenario 0).
        world.globals.scenario = 0;
        world.settings.counts = [0; crate::world::types::PLAYER_KIND_SLOTS];
        world.settings.counts[1] = 1;
        world.settings.counts[5] = 1;
        crate::world::loaders::build_vehicle_queues(
            &world.vehicles,
            0,
            1.0,
            &mut world.world_rng,
            &mut world.vehicle_queues,
        );
        world.start_world(&mut host);
        let police = world
            .players
            .values()
            .find(|p| p.kind == 5)
            .expect("police spawned");
        assert_eq!(police.filter728.value, 0.0);
        assert!(world.local_human_player().is_some());
    }

    #[test]
    fn orders_new_goods_load_deliver_arrival_semi_arrival_and_competition() {
        let (mut world, mut host) = make_actor_world();
        let h_id = world.add_player("human");
        {
            let h = world.players.get_mut(&h_id).unwrap();
            h.kind = 1;
            h.state = 0;
            h.money = 40_000.0;
            h.rating = 0.4; // > 0.25 enables illegal/disguised roll in new_goods
            h.pos = PositionId::at_node(0);
            h.primary_vehicle = Some(new_driver_vehicle(0));
            h.transform[0] = 1.0;
            h.transform[4] = 1.0;
            h.transform[8] = 1.0;
        }
        // new_goods generates valid templates and eventually triggers disguised cargo when rating > 0.25.
        let mut saw_disguised = false;
        let mut first_tmpl = None;
        for _ in 0..40 {
            if let Some(t) = world.new_goods(0, 1, 0, &mut host) {
                if t.illegal_cargo_id != u32::MAX && t.disguised_cargo_id != u32::MAX {
                    saw_disguised = true;
                }
                if first_tmpl.is_none() && t.cargo_id == 0 {
                    first_tmpl = Some(t);
                }
            }
        }
        assert!(
            saw_disguised,
            "expected 1-in-5 disguised roll when human rating > 0.25"
        );

        // load_order: load normal cargo at town 0 entry 1 with trailer (1.3 duration factor),
        // then deliver at town 1 entry 0.
        let mut tmpl = first_tmpl.unwrap_or(OrderTemplateNode {
            cargo_id: 0,
            illegal_cargo_id: u32::MAX,
            disguised_cargo_id: u32::MAX,
            dest_town: 1,
            timestamp: 500.0,
            duration: 100.0,
            reserved0: 0,
            reserved1: 0,
        });
        tmpl.dest_town = 1;
        tmpl.duration = 100.0;
        world.towns[0].entries[1].slot0 = Some(tmpl);
        world.players.get_mut(&h_id).unwrap().trailer_vehicle = Some(new_driver_vehicle(2));

        let mut qty = 10.0;
        let mut ord_idx = -1;
        let rc = world.load_order(h_id, 0, 1, &mut qty, &mut ord_idx, &mut host);
        assert_eq!(rc, 0);
        assert_eq!(ord_idx, 0);
        let loaded = &world.players[&h_id].active_orders().unwrap()[0];
        assert!((loaded.route_duration - 130.0).abs() < 1e-9);
        assert!((loaded.deadline - (100.0 + 130.0)).abs() < 1e-9);

        // Deliver at town 1 unload entry 0.
        let money_before = world.players[&h_id].money;
        let mut neg_qty = -1.0;
        let mut del_idx = -1;
        let drc = world.load_order(h_id, 1, 0, &mut neg_qty, &mut del_idx, &mut host);
        assert_eq!(drc, 0);
        assert!(world.players[&h_id].money > money_before);
        assert!(world.players[&h_id].active_orders().unwrap().is_empty());

        // act_on_arrival respects ai_event_return == 0 gate and scenario 2 None finish payload.
        let c_id = world.add_player("comp");
        {
            let c = world.players.get_mut(&c_id).unwrap();
            c.kind = 2;
            c.state = 0;
            c.pos = PositionId::at_node(1);
            c.primary_vehicle = Some(new_driver_vehicle(0));
            c.d496 = -250.0;
            c.b840 = true;
            c.route_targets.push(crate::saveload::RouteEntryWire {
                pos: PositionId::at_node(1),
                i32_field: 0,
            });
            c.hops.push(crate::saveload::WaypointWire {
                dir: 1,
                node: 1,
                edge_id: 0,
            });
        }
        // act_on_semi_arrival removes reached waypoint at node 1.
        let _ = world.act_on_semi_arrival(c_id, &mut host);
        assert!(world.players[&c_id].route_targets.is_empty());

        // Scenario 2 arrival emits finish event with None payload for non-human (requires b792).
        world.emit_player_created_events(c_id, &mut host);
        world.globals.scenario = 2;
        host.finish_events.clear();
        let _ = world.act_on_arrival(c_id, &mut host);
        assert!(
            host.finish_events
                .iter()
                .any(|&(p, ref info)| p == c_id && info.is_none())
        );

        // Competition: recalculate_competition_place (±12.0 offsets via get_position_id_ex),
        // report_competition_state, prescribe_advance, finish_player.
        // Put human in state 5 (skips ±12.0 road-reprojection) or give c_id a better advancement
        // than the probed road value (0.0 -> c_id at +50.0) so human is strictly 2nd place (`dw520 == 1`).
        world.globals.scenario = 0;
        world.players.get_mut(&h_id).unwrap().d496 = -50.0;
        world.players.get_mut(&c_id).unwrap().d496 = 50.0;
        world.mark_player_listed(c_id);
        world.recalculate_competition_place(&mut host);
        assert_eq!(world.players[&h_id].dw520, 1);
        world.report_competition_state(&mut host);
        assert!(host.screen_messages.iter().any(|m| m == "You are 2nd"));
        assert_eq!(
            world.last_numbered_message_time,
            world.globals.last_event_time
        );

        let adv = world.prescribe_advance(c_id, &mut host);
        assert!(adv >= 0.0);

        world.finish_player(h_id, &mut host);
        assert!(host.hud_messages.iter().any(|m| m.starts_with("Came ")));
    }

    #[test]
    fn order_vehicle_mafia_scam_vs_purchase_and_markets_grow_fill_hire() {
        let (mut world, mut host) = make_actor_world();
        let buyer = world.add_player("buyer");
        world.players.get_mut(&buyer).unwrap().kind = 1;
        world.players.get_mut(&buyer).unwrap().money = 500.0;

        let mafia = world.add_player("mafia_dealer");
        {
            let m = world.players.get_mut(&mafia).unwrap();
            m.kind = 6;
            m.pos = PositionId::at_node(0);
            m.world_pos = DVec3::ZERO;
        }
        // Try multiple rolls until mafia scams (70% chance) and also verify fee deduction + bankrupt check.
        let mut scammed = false;
        for _ in 0..20 {
            world.players.get_mut(&buyer).unwrap().money = 10.0; // low money -> goes negative after order_fee
            let res = world.order_vehicle(buyer, mafia, Some("TRUCK_A"), &mut host);
            if res == 2 {
                scammed = true;
                assert!(world.players[&buyer].money < 0.0);
                assert!(
                    world.scheduler.tasks.iter().any(
                        |t| matches!(t.kind, TaskKind::Bankrupt { player } if player == buyer)
                    )
                );
                break;
            }
        }
        assert!(scammed, "mafia dealer should scam with 70% probability");

        // Regular dealer purchase returns 0 and places a kind-9 dealer vehicle on the distant slot.
        let legit = world.add_player("legit_dealer");
        {
            let d = world.players.get_mut(&legit).unwrap();
            d.kind = 7;
            d.pos = PositionId::at_node(0);
            d.world_pos = world.road_net.nodes[0].pos;
            d.parking_id = 0;
            d.parking_slot = 0;
        }
        world.players.get_mut(&buyer).unwrap().money = 100_000.0;
        let ok = world.order_vehicle(buyer, legit, Some("TRUCK_A"), &mut host);
        assert_eq!(ok, 0);
        assert!(
            world
                .players
                .values()
                .any(|p| p.kind == 9 && p.state == 256)
        );

        // markets_grow_once & fill_hire_places execute cleanly on sparse world.
        world.globals.market_classes[0].target_count = 1;
        world.globals.dealers_target = 1;
        world.markets_grow_once(&mut host);
        let trucker = world.add_player("trucker_hire");
        {
            let t = world.players.get_mut(&trucker).unwrap();
            t.kind = 2;
            t.state = 0;
            t.primary_vehicle = Some(new_driver_vehicle(0));
            t.pos = PositionId::at_node(0);
        }
        world.fill_hire_places(&mut host);
        assert!(world.globals.dealers_parked >= 0);
    }

    #[test]
    fn review_fixes_dealer_drops_competitor_guards_room_ex_and_position_equals() {
        let (mut world, mut host) = make_actor_world();
        world.globals.last_event_time = 2000.0;
        world.camera_pos = DVec3::ZERO;

        // #1: `players_drop_idle_far` targets kind-9 dealers (> 900..1020 s, > 2000 m), draws 1
        // RNG per kind-9 player, removes immediately, and never deletes kind-8 traffic.
        let ghost8 = world.add_player("ghost8_far");
        {
            let p = world.players.get_mut(&ghost8).unwrap();
            p.kind = 8;
            p.created_time = 0.0;
            p.world_pos = DVec3::new(3000.0, 0.0, 0.0);
        }
        let dealer_old = world.add_player("dealer_old_far");
        {
            let p = world.players.get_mut(&dealer_old).unwrap();
            p.kind = 9;
            p.created_time = 0.0; // idle = 2000 > 900+119
            p.world_pos = DVec3::new(2500.0, 0.0, 0.0);
            world.globals.kind_counts[9] += 1;
        }
        let dealer_fresh = world.add_player("dealer_fresh_far");
        {
            let p = world.players.get_mut(&dealer_fresh).unwrap();
            p.kind = 9;
            p.created_time = 1900.0; // idle = 100 < 900
            p.flags = 1; // live!
            p.transform[9] = 1000.0; // > 700 m (for #2 `players_drop_far`)
            p.vr_id = 42;
            p.parking_id = 0;
            p.parking_slot = 0;
            world.globals.kind_counts[9] += 1;
        }
        host.vehicle_exists_map.insert(VehicleId::new(42), true);
        let rng_before = world.world_rng;
        world.players_drop_idle_far(&mut host);
        assert!(world.players.contains_key(&ghost8));
        assert!(!world.players.contains_key(&dealer_old));
        assert!(world.players.contains_key(&dealer_fresh));
        assert_ne!(world.world_rng, rng_before);

        // #2: `players_drop_far` must NOT skip live (`flags & 1 != 0`) kind-9 dealers > 700 m.
        let slot_node = world.parkings[0].slots[0].node_id;
        world.players_drop_far(&mut host);
        assert_eq!(world.players[&dealer_fresh].pos.node, slot_node);
        assert_eq!(
            world.players[&dealer_fresh].world_pos,
            world.road_net.nodes[slot_node as usize].pos
        );

        // #4 & #5: `retrace_competitor_regular` skips racing (`state == 5`) players, and
        // `recalculate_competition_place` with `room_id == -1` uses `get_position_id_ex` cleanly.
        let human = world.add_player("human_comp");
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.pos = PositionId::at_node(0);
            h.room_id = -1;
            h.transform[0] = 1.0;
            h.transform[4] = 1.0;
            h.transform[8] = 1.0;
        }
        let racer = world.add_player("racer_state5");
        {
            let r = world.players.get_mut(&racer).unwrap();
            r.kind = 2;
            r.state = 5;
            r.b840 = true;
            r.pos = PositionId::at_node(1);
            r.d496 = -50.0;
            r.route_targets.push(crate::saveload::RouteEntryWire {
                pos: PositionId::at_node(2),
                i32_field: 2,
            });
        }
        world.mark_player_listed(racer);
        world.retrace_competitor_regular(racer, &mut host);
        assert_eq!(
            world.players[&racer].route_targets[0].pos,
            PositionId::at_node(2)
        );

        host.diagnostics.clear();
        world.recalculate_competition_place(&mut host);
        assert!(
            !host.diagnostics.iter().any(|d| d.line == 14790),
            "get_position_id_ex must not emit InvalidRoomId(14790) for room_id == -1"
        );

        // #10: `position_equals_retail` ignores `m_28`, matching retail `Position_Equals`.
        let mut p1 = PositionId::at_node(1);
        let mut p2 = PositionId::at_node(1);
        p1.m_28 = -1;
        p2.m_28 = 77;
        assert!(position_equals_retail(p1, p2));
        p2.flags = 1;
        assert!(!position_equals_retail(p1, p2));
    }
}
