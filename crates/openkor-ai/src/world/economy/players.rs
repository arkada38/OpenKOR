use openkor_road::{Hop, PositionId};

use crate::drivers::{
    CARGO_ITEM_SLOTS, Waypoint, cargo_items_value, driver_cargo_factor, driver_load,
    driver_set_deadline, player_cargo_value, player_clear_deadline, player_expire_licences,
    player_licence_time_left_in_place, player_pop_licence, player_profit, player_set_deadline,
    waypoints_remove_id_in_place, waypoints_sort_and_compact_retail,
};
use crate::host::{AiDiagnostic, AiHost};
use crate::ids::{PlayerId, VehicleId};
use crate::lt_or_unordered;
use crate::saveload::{RouteEntryWire, ServiceSlotWire};
use crate::world::AiWorld;
use crate::world::loaders::emit_spatial_diag;
use crate::world::navigation::position_is_nowhere;
use crate::world::types::{PlayerOrder, PlayerRef, VehicleClass};

use super::{
    HIRE_FEE_MULTIPLIER, SYNTHETIC_GRAPH_MAX_RETRIES, format_c_i32, format_position_id,
    pick_random, rng_next_raw,
};

fn route_entries_to_waypoints(entries: &[RouteEntryWire]) -> Vec<Waypoint> {
    entries
        .iter()
        .map(|r| Waypoint::new(r.pos, r.i32_field, 0))
        .collect()
}

fn waypoints_to_route_entries(wps: &[Waypoint]) -> Vec<RouteEntryWire> {
    wps.iter()
        .map(|w| RouteEntryWire {
            pos: w.pos,
            i32_field: w.id,
        })
        .collect()
}

impl AiWorld {
    // -----------------------------------------------------------------------
    // Internal validation & order-book helpers

    pub(crate) fn check_player_id(
        &self,
        player_id: PlayerId,
        line: i32,
        host: &mut dyn AiHost,
    ) -> bool {
        if self.players.contains_key(&player_id) {
            true
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line,
                "Invalid id",
                "PlayerId",
                "()",
            ));
            false
        }
    }

    pub(crate) fn player_orders_checked<'a>(
        &'a self,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> &'a [PlayerOrder] {
        let Some(pl) = self.players.get(&player_id) else {
            return &[];
        };
        if let Some(orders) = pl.active_orders() {
            orders
        } else {
            host.on_diagnostic(AiDiagnostic::new(0, 1, 740, "Internal error 9012", "", ""));
            &[]
        }
    }

    pub(crate) fn player_orders_mut_checked<'a>(
        &'a mut self,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> Option<&'a mut Vec<PlayerOrder>> {
        let pl = self.players.get_mut(&player_id)?;
        if let Some(orders) = pl.active_orders_mut() {
            Some(orders)
        } else {
            host.on_diagnostic(AiDiagnostic::new(0, 1, 740, "Internal error 9012", "", ""));
            None
        }
    }

    /// Returns the first active cargo order of `player_id`, if any (`Player_FirstGoods`).
    #[must_use]
    pub fn player_first_goods(&self, player_id: PlayerId) -> Option<&PlayerOrder> {
        self.players
            .get(&player_id)
            .and_then(|p| p.active_orders())
            .and_then(|orders| orders.first())
    }

    /// True if `player_id` has a valid primary vehicle of class `Lorry` (2) or `Tractor` (3)
    /// (`IsTrader` / `Player_HasTrader`).
    #[must_use]
    pub fn player_has_trader(&self, player_id: PlayerId) -> bool {
        let Some(pl) = self.players.get(&player_id) else {
            return false;
        };
        let Some(drv) = &pl.primary_vehicle else {
            return false;
        };
        self.vehicles
            .get(drv.vehicle_descr_idx as usize)
            .is_some_and(|v| matches!(v.class, VehicleClass::Lorry | VehicleClass::Tractor))
    }

    /// True if `player_id` is an unattached trucker waiting in a town (`Player_WaitsInTown`).
    #[must_use]
    pub fn player_waits_in_town(&self, player_id: PlayerId) -> bool {
        let Some(pl) = self.players.get(&player_id) else {
            return false;
        };
        pl.primary_vehicle.is_some()
            && pl.boss.id.is_none()
            && pl.hired_drivers.is_empty()
            && pl.kind == 2
            && pl.state != 257
    }

    /// True if `player_id` is a free trader not in state 256/257 (`Player_FreeTrader`).
    #[must_use]
    pub fn player_free_trader(&self, player_id: PlayerId) -> bool {
        let Some(pl) = self.players.get(&player_id) else {
            return false;
        };
        if pl.state == 256 || pl.state == 257 {
            return false;
        }
        self.player_waits_in_town(player_id)
    }

    /// True if `player_id` has a deadline flag (bit 2), has no hops, or stands at its last hop node
    /// (`Player_AtTarget`).
    #[must_use]
    pub fn player_at_target(&self, player_id: PlayerId) -> bool {
        let Some(pl) = self.players.get(&player_id) else {
            return true;
        };
        if (pl.flags & 4) != 0 || pl.hops.is_empty() {
            return true;
        }
        let target = pl.hops.last().map_or(-1, |h| h.node);
        pl.pos.node == target
    }

    /// True if `player_id` has flag bit 2 set and no remaining hops (`Player_DoneWaiting`).
    #[must_use]
    pub fn player_done_waiting(&self, player_id: PlayerId) -> bool {
        let Some(pl) = self.players.get(&player_id) else {
            return false;
        };
        (pl.flags & 4) != 0 && pl.hops.is_empty()
    }

    /// Recomputes derived flags and returns `listed_flag != 0` (`Player_UpdateFlagsGet`).
    pub fn player_update_flags_get(&mut self, player_id: PlayerId) -> bool {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return false;
        };
        pl.refresh_flags();
        pl.listed_flag != 0
    }

    /// True if `player_id`'s assigned `NameEntry` has bit 0 set on `rank_id` (`i16`,
    /// `Player_HasPlaceFlag1`).
    #[must_use]
    pub fn player_has_place_flag1(&self, player_id: PlayerId) -> bool {
        self.players
            .get(&player_id)
            .and_then(|pl| self.names.get(pl.place_id as usize))
            .is_some_and(|n| (n.rank_id & 1) != 0)
    }

    /// True if the local human player's rating exceeds `limit` (`PlayerIdOver`).
    #[must_use]
    pub(crate) fn local_human_rating_over(&self, limit: f64) -> bool {
        self.local_human_player().is_some_and(|h| h.rating > limit)
    }

    // -----------------------------------------------------------------------
    // Task 2.1: Messages, Logos, Waypoints, Replan, Hire, Swap, Net, GoIdle

    /// Looks up a message string from `ms.sch` by exact key (`Message_Text`).
    /// Emits `(35, 1, 2859, "Cannot find message", id, "")` and returns `""` when missing.
    pub fn message_text(&self, id: &str, host: &mut dyn AiHost) -> &str {
        if let Some((_, text)) = self.messages.iter().find(|(k, _)| k == id) {
            text.as_str()
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                35,
                1,
                2859,
                "Cannot find message",
                id,
                "",
            ));
            ""
        }
    }

    /// Allocates one of 8 free company logos for `player_id` via `world_rng` (`Player_AllocLogo`).
    ///
    /// Preserves the exact retail 100-draw loop (and the retail quirk where the fallback loop
    /// is unreachable after 100 failed tries, emitting line `1318` `"Can not allocate a logo"`).
    pub fn player_alloc_logo(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        self.globals.active_hired_bosses += 1;
        let Some(cur_logo) = self.players.get(&player_id).map(|p| p.logo_idx) else {
            return;
        };
        if cur_logo != -1 {
            return;
        }
        let mut allocated = -1i32;
        for _ in 0..100 {
            let r = (rng_next_raw(&mut self.world_rng) & 7) as usize;
            if let Some(slot) = self.globals.logo_flags.get_mut(r)
                && (*slot & 1) == 0
            {
                *slot |= 1;
                allocated = r as i32;
                break;
            }
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.logo_idx = allocated;
        }
        if allocated == -1 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                256,
                1318,
                "Can not allocate a logo",
                "",
                "",
            ));
        }
    }

    /// Releases a non-human player's company logo (`Player_ReleaseLogo`).
    pub fn player_release_logo(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        self.globals.active_hired_bosses -= 1;
        let Some(pl) = self.players.get_mut(&player_id) else {
            return;
        };
        if pl.kind == 1 {
            return;
        }
        let logo = pl.logo_idx;
        if logo != -1 {
            if let Some(slot) = self.globals.logo_flags.get_mut(logo as usize) {
                *slot &= !1i32;
            }
            pl.logo_idx = -1;
            return;
        }
        host.on_diagnostic(AiDiagnostic::new(
            0,
            256,
            1333,
            "Internal error 569",
            "",
            "",
        ));
    }

    /// Sets a player's hop list, orients all hops, and marks `dirty_sync = true` (`Player_SetHops`).
    pub fn player_set_hops(
        &mut self,
        player_id: PlayerId,
        mut hops: Vec<Hop>,
        host: &mut dyn AiHost,
    ) {
        self.orient_road_hops(&mut hops, host);
        let wires = Self::hops_to_wire(&hops);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hops = wires;
            pl.dirty_sync = true;
        }
    }

    /// Places a player at `pos`: releases any existing host vehicle, clears hops and route targets,
    /// and sets road position (`Player_Place`).
    pub fn player_place(&mut self, player_id: PlayerId, pos: PositionId, host: &mut dyn AiHost) {
        self.check_player_id(player_id, 2022, host);
        self.road_net
            .check_position_arg(pos, 2023, |d| emit_spatial_diag(host, d));
        let vr_id = self.players.get(&player_id).map_or(-1, |p| p.vr_id);
        if let Some(vid) = VehicleId::from_raw(vr_id)
            && host.vehicle_exists(vid)
        {
            host.vehicle_release(self, vid);
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hops.clear();
            pl.dirty_sync = true;
            pl.route_targets.clear();
        }
        self.set_player_position(player_id, pos, host);
    }

    /// Re-plans `player_id`'s route from its current position to `target` and snaps its position
    /// (`Player_Replan`).
    pub fn player_replan(
        &mut self,
        player_id: PlayerId,
        target: PositionId,
        host: &mut dyn AiHost,
    ) {
        self.road_net
            .check_position_arg(target, 876, |d| emit_spatial_diag(host, d));
        let Some(from) = self.players.get(&player_id).map(|p| p.pos) else {
            return;
        };
        let (hops, _cost) = self.route_between_positions(0, from, target, host);
        self.player_set_hops(player_id, hops, host);
        let cur = self.players[&player_id].pos;
        let pt = self.road_net.point_of(cur, |d| emit_spatial_diag(host, d));
        self.set_player_position_all(player_id, pt, host);
    }

    /// Re-plans `player_id`'s route to `node`, returning route cost (`Player_ReplanToNode`).
    pub fn player_replan_to_node(
        &mut self,
        player_id: PlayerId,
        node: i32,
        host: &mut dyn AiHost,
    ) -> f64 {
        let target = PositionId::at_node(node);
        let Some(from) = self.players.get(&player_id).map(|p| p.pos) else {
            return 0.0;
        };
        let (hops, cost) = self.route_between_positions(0, from, target, host);
        self.player_set_hops(player_id, hops, host);
        let cur = self.players[&player_id].pos;
        let pt = self.road_net.point_of(cur, |d| emit_spatial_diag(host, d));
        self.set_player_position_all(player_id, pt, host);
        cost
    }

    /// Re-plans `player_id`'s route to its last waypoint unless already heading there
    /// (`Player_UpdateOrders`).
    pub fn player_update_orders(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some(last_target) = self
            .players
            .get(&player_id)
            .and_then(|p| p.route_targets.last().copied())
        else {
            return;
        };
        {
            let pl = &self.players[&player_id];
            if let Some(last_hop) = pl.hops.last()
                && last_target.pos.node != -1
                && last_target.pos.node == last_hop.node
            {
                return;
            }
        }
        self.player_replan(player_id, last_target.pos, host);
        if self.players[&player_id].hops.is_empty() {
            self.player_replan(player_id, last_target.pos, host);
        }
        if !self.players[&player_id].hops.is_empty() {
            return;
        }
        let pl = &self.players[&player_id];
        host.on_sys_log(&pl.name, 0);
        host.on_sys_log(&format_position_id(last_target.pos), 0);
        host.on_sys_log(&format_position_id(pl.pos), 0);
    }

    /// Sends `player_id` toward `target` as waypoint `waypoint_id` (`Player_GoTo`).
    pub fn player_go_to(
        &mut self,
        player_id: PlayerId,
        target: PositionId,
        waypoint_id: i32,
        host: &mut dyn AiHost,
    ) {
        self.road_net
            .check_position_arg(target, 1971, |d| emit_spatial_diag(host, d));
        let Some(cur) = self.players.get(&player_id).map(|p| p.pos) else {
            return;
        };
        if position_is_nowhere(cur) {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                1973,
                "Internal error 92667",
                "",
                "",
            ));
        }
        self.road_net
            .check_position_arg(cur, 1974, |d| emit_spatial_diag(host, d));
        if let Some(pl) = self.players.get_mut(&player_id) {
            let mut wps = route_entries_to_waypoints(&pl.route_targets);
            let (new_len, _) = waypoints_remove_id_in_place(&mut wps, waypoint_id);
            wps.truncate(new_len);
            wps.push(Waypoint::new(target, waypoint_id, 0));
            waypoints_sort_and_compact_retail(&mut wps);
            pl.route_targets = waypoints_to_route_entries(&wps);
        }
        self.player_update_orders(player_id, host);
        if self.players[&player_id].hops.is_empty() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                1998,
                "Internal error 5676",
                format_position_id(target),
                "",
            ));
        }
    }

    /// Removes waypoint `waypoint_id` and re-plans if found (`Player_RemoveWaypoint`).
    pub fn player_remove_waypoint(
        &mut self,
        player_id: PlayerId,
        waypoint_id: i32,
        host: &mut dyn AiHost,
    ) -> bool {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return false;
        };
        let mut wps = route_entries_to_waypoints(&pl.route_targets);
        let (new_len, removed) = waypoints_remove_id_in_place(&mut wps, waypoint_id);
        wps.truncate(new_len);
        pl.route_targets = waypoints_to_route_entries(&wps);
        if removed {
            self.player_update_orders(player_id, host);
        }
        if let Some(pl) = self.players.get(&player_id)
            && pl.hops.is_empty()
            && !pl.route_targets.is_empty()
        {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                2012,
                "Internal error 325697",
                "",
                "",
            ));
        }
        removed
    }

    /// Ends `player_id`'s deal/deadline unless dealer kind 9 (`Player_EndDeal`).
    pub fn player_end_deal(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some(pl) = self.players.get_mut(&player_id) else {
            return;
        };
        if pl.kind == 9 {
            host.on_diagnostic(AiDiagnostic::new(0, 200, 1797, "Dealer released", "", ""));
            return;
        }
        if (pl.flags & 4) != 0
            && pl.state == 256
            && let Some(mc_idx) = pl.market_class
            && let Some(mc) = self.globals.market_classes.get_mut(mc_idx)
        {
            mc.busy_count -= 1;
        }
        if (pl.flags & 4) != 0 && pl.state == 257 {
            self.globals.dealers_busy -= 1;
        }
        pl.flags &= 0xF7FF_FFFB;
        pl.deal_time = 0.0;
    }

    /// Clears bit 0 of primary vehicle flags and bit `0x0200_0000` of player flags
    /// (`Player_ClearFlags`).
    pub fn player_clear_flags(&mut self, player_id: PlayerId) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            if let Some(drv) = &mut pl.primary_vehicle {
                drv.flags40 &= !1u32;
            }
            pl.flags &= 0xFDFF_FFFF;
        }
    }

    /// Clears orders on both primary and trailer vehicles (`Player_ClearOrderLists`).
    pub fn player_clear_order_lists(&mut self, player_id: PlayerId) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            if let Some(drv) = &mut pl.primary_vehicle {
                drv.orders.clear();
            }
            if let Some(trl) = &mut pl.trailer_vehicle {
                trl.orders.clear();
            }
        }
    }

    /// Drops expired licences for `player_id` and sends a HUD message for human players
    /// (`Player_ExpireLicences`).
    pub fn player_expire_licences_hud(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let now = host.game_time();
        let (dropped, is_human) = {
            let Some(pl) = self.players.get_mut(&player_id) else {
                return;
            };
            if pl.licences.is_empty() {
                return;
            }
            let d = player_expire_licences(&mut pl.licences, now);
            (d, pl.kind == 1)
        };
        if dropped > 0 && is_human {
            let tmpl = self.message_text("LICENCES_EXPIRED", host).to_owned();
            let text = format_c_i32(&tmpl, dropped as i32);
            host.on_hud_message(&text);
        }
    }

    /// Returns the remaining time on `player_id`'s longest licence, or `None` if none
    /// (`Player_LicenceTimeLeft`).
    pub fn player_licence_time_left(
        &mut self,
        player_id: PlayerId,
        host: &dyn AiHost,
    ) -> Option<f64> {
        let pl = self.players.get_mut(&player_id)?;
        player_licence_time_left_in_place(&mut pl.licences, host.game_time())
    }

    /// Sets a player deal deadline `t` seconds from `host.game_time()` (`Player_SetDeadline`).
    pub fn player_set_deadline(&mut self, player_id: PlayerId, t: f64, host: &dyn AiHost) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            let (dl, fl) = player_set_deadline(pl.flags, t, || host.game_time());
            pl.deal_time = dl;
            pl.flags = fl;
        }
    }

    /// Clears a player's deadline (`Player_ClearDeadline`).
    pub fn player_clear_deadline(&mut self, player_id: PlayerId) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            let (dl, fl) = player_clear_deadline(pl.flags);
            pl.deal_time = dl;
            pl.flags = fl;
        }
    }

    /// Sets a driver deadline (`Driver_SetDeadline`).
    pub fn driver_set_deadline(&mut self, player_id: PlayerId, t: f64, host: &dyn AiHost) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            let (dl, fl) = driver_set_deadline(pl.flags, t, || host.game_time());
            pl.deal_time = dl;
            pl.flags = fl;
        }
    }

    /// Copies the 19-slot equipment/service state table into `player_id`'s primary vehicle
    /// (`Vehicle_SetTable516`). Returns `0` on success or `-1` without a primary vehicle.
    pub fn player_set_table_flag(
        &mut self,
        player_id: PlayerId,
        slots: &[ServiceSlotWire; CARGO_ITEM_SLOTS],
    ) -> i32 {
        let Some(drv) = self
            .players
            .get_mut(&player_id)
            .and_then(|p| p.primary_vehicle.as_mut())
        else {
            return -1;
        };
        drv.slots = slots.to_vec();
        0
    }

    /// Evaluates the 19-slot resource equipment value of a `DriverVehicle` (`Cargo_ItemsValue`).
    #[must_use]
    pub fn cargo_items_value_for(&self, drv: &crate::world::types::DriverVehicle) -> f64 {
        let mut pairs = [(0.0, 0.0); CARGO_ITEM_SLOTS];
        for (i, pair) in pairs.iter_mut().enumerate() {
            let slot = drv
                .slots
                .get(i)
                .copied()
                .unwrap_or(ServiceSlotWire { dw0: 0, d8: 0.0 });
            let unit_price = self
                .resources
                .get(i)
                .and_then(|r| r.options.get(slot.dw0 as usize))
                .map_or(0.0, |opt| opt.factor);
            *pair = (unit_price, slot.d8);
        }
        cargo_items_value(&pairs)
    }

    /// Evaluates a player's vehicle + equipment value (`Player_CargoValue` / `Player_CargoValueOf`).
    #[must_use]
    pub fn player_cargo_value(&self, player_id: PlayerId) -> f64 {
        let Some(drv) = self
            .players
            .get(&player_id)
            .and_then(|p| p.primary_vehicle.as_ref())
        else {
            return player_cargo_value(None, 0, 0.0);
        };
        if drv.vehicle_descr_idx < 0 {
            return player_cargo_value(None, 0, 0.0);
        }
        let base = self
            .vehicles
            .get(drv.vehicle_descr_idx as usize)
            .map(|v| v.weight_param);
        let items = self.cargo_items_value_for(drv);
        player_cargo_value(base, drv.flags40, items)
    }

    /// Evaluates a player's cargo value less vehicle damage penalty (`Player_Profit`).
    #[must_use]
    pub fn player_profit(&self, player_id: PlayerId, host: &dyn AiHost) -> f64 {
        let vr_id = self.players.get(&player_id).map_or(-1, |p| p.vr_id);
        let veh_val = VehicleId::from_raw(vr_id).map_or(0.0, |vid| host.vehicle_value(vid));
        player_profit(self.player_cargo_value(player_id), veh_val)
    }

    /// Evaluates `Driver_CargoFactor` for `player_id`.
    #[must_use]
    pub fn driver_cargo_factor_for(&self, player_id: PlayerId) -> f64 {
        let Some(drv) = self
            .players
            .get(&player_id)
            .and_then(|p| p.primary_vehicle.as_ref())
        else {
            return driver_cargo_factor(None, 0);
        };
        if (drv.flags40 & 1) == 0 {
            return driver_cargo_factor(None, 0);
        }
        let base = self
            .vehicles
            .get(drv.vehicle_descr_idx as usize)
            .map(|v| v.weight_param);
        driver_cargo_factor(base, drv.flags40)
    }

    /// Evaluates `Driver_Load` for `player_id` scaled by local human rating.
    #[must_use]
    pub fn driver_load_for(&self, player_id: PlayerId) -> f64 {
        let human_rating = self.local_human_player().map(|h| h.rating);
        let base = self
            .players
            .get(&player_id)
            .and_then(|p| p.primary_vehicle.as_ref())
            .filter(|drv| drv.vehicle_descr_idx >= 0)
            .and_then(|drv| self.vehicles.get(drv.vehicle_descr_idx as usize))
            .map(|v| v.weight_param);
        driver_load(base, human_rating)
    }

    /// Refills an order's competitor reference list from `self.listed_players` and stamps
    /// `ref_count = globals.i164` (`KeyedList_Refill`).
    pub fn keyed_list_refill(&mut self, player_id: PlayerId) {
        let stamp = self.globals.i164 as u32;
        let refs: Vec<PlayerRef> = self
            .listed_players
            .iter()
            .copied()
            .map(|id| PlayerRef {
                id: Some(id),
                name: None,
            })
            .collect();
        if let Some(pl) = self.players.get_mut(&player_id)
            && let Some(orders) = pl.active_orders_mut()
            && let Some(first) = orders.first_mut()
        {
            first.ref_count = stamp;
            first.player_refs = refs;
        }
    }

    /// Drops every player from `listed_players`, filters `player_id`'s first order competitor list
    /// to drivers still carrying the same `(cargo_id, dest_town)`, increments `ref_count` for
    /// dropped live drivers, re-marks remaining drivers as listed, and updates `globals.i164`
    /// (`Drivers_ListCarrying`).
    pub fn drivers_list_carrying(&mut self, player_id: PlayerId) {
        let all_ids: Vec<PlayerId> = self.players.keys().copied().collect();
        for id in all_ids {
            self.player_leave(id, 0);
        }
        let Some((target_cargo, target_dest, mut refs, mut count)) = self
            .players
            .get(&player_id)
            .and_then(|p| p.active_orders())
            .and_then(|orders| orders.first())
            .map(|ord| {
                (
                    ord.cargo_id,
                    ord.dest_town,
                    ord.player_refs.clone(),
                    ord.ref_count,
                )
            })
        else {
            return;
        };

        let mut i = 0;
        while i < refs.len() {
            if let Some(cand_id) = refs[i].id
                && self.players.contains_key(&cand_id)
            {
                let matches = self
                    .player_first_goods(cand_id)
                    .is_some_and(|g| g.cargo_id == target_cargo && g.dest_town == target_dest);
                if matches {
                    i += 1;
                    continue;
                }
                count = count.wrapping_add(1);
                refs.remove(i);
            } else {
                refs.remove(i);
            }
            i = 0;
        }

        for r in &refs {
            if let Some(id) = r.id {
                self.mark_player_listed(id);
            }
        }
        self.globals.i164 = count as i32;
        if let Some(pl) = self.players.get_mut(&player_id)
            && let Some(orders) = pl.active_orders_mut()
            && let Some(first) = orders.first_mut()
        {
            first.player_refs = refs;
            first.ref_count = count;
        }
    }

    /// Exchanges vehicles, routes, positions, speed filters, and law state between players `a`
    /// and `b` (`Player_SwapVehicles`).
    ///
    /// Returns `0` on success, `-2` if human `b` cannot pay the difference, or `-1` if human `a`
    /// cannot pay.
    pub fn player_swap_vehicles(
        &mut self,
        a: PlayerId,
        b: PlayerId,
        flags: i32,
        host: &mut dyn AiHost,
    ) -> i32 {
        if (flags & 1) == 0 {
            let pa = self.player_profit(a, host);
            let d = pa - self.player_profit(b, host);
            if d > 0.0 {
                if let Some(pb) = self.players.get(&b)
                    && pb.kind == 1
                    && d > pb.money
                {
                    let msg = self.message_text("NOT_ENOUGH_MONEY", host).to_owned();
                    host.on_hud_message(&msg);
                    return -2;
                }
            } else if let Some(pa_pl) = self.players.get(&a)
                && pa_pl.kind == 1
                && -d > pa_pl.money
            {
                let msg = self.message_text("NOT_ENOUGH_MONEY", host).to_owned();
                host.on_hud_message(&msg);
                return -1;
            }
            if let Some(pb) = self.players.get_mut(&b) {
                pb.money -= d;
            }
            if let Some(pa_pl) = self.players.get_mut(&a) {
                pa_pl.money += d;
            }
            self.drop_orders_forfeit(a, host);
            self.drop_orders_forfeit(b, host);
        }

        if self.players.get(&a).is_some_and(|p| p.kind == 1) {
            self.keyed_list_refill(a);
        }
        if self.players.get(&b).is_some_and(|p| p.kind == 1) {
            self.keyed_list_refill(b);
        }

        if a != b
            && let (Some(mut pa), Some(mut pb)) = (self.players.remove(&a), self.players.remove(&b))
        {
            core::mem::swap(&mut pa.hops, &mut pb.hops);
            core::mem::swap(&mut pa.route_targets, &mut pb.route_targets);
            let pos_a = pa.pos;
            let pos_b = pb.pos;
            core::mem::swap(&mut pa.transform, &mut pb.transform);
            core::mem::swap(&mut pa.vr_id, &mut pb.vr_id);
            core::mem::swap(&mut pa.primary_vehicle, &mut pb.primary_vehicle);
            core::mem::swap(&mut pa.trailer_vehicle, &mut pb.trailer_vehicle);
            core::mem::swap(&mut pa.d280, &mut pb.d280);
            core::mem::swap(&mut pa.d288, &mut pb.d288);
            core::mem::swap(&mut pa.d296, &mut pb.d296);
            core::mem::swap(&mut pa.target_speed, &mut pb.target_speed);
            core::mem::swap(&mut pa.smoothed_speed, &mut pb.smoothed_speed);
            core::mem::swap(&mut pa.filter368, &mut pb.filter368);
            core::mem::swap(&mut pa.filter408, &mut pb.filter408);
            core::mem::swap(&mut pa.law, &mut pb.law);
            self.players.insert(a, pa);
            self.players.insert(b, pb);
            self.set_player_position(a, pos_b, host);
            self.set_player_position(b, pos_a, host);
        }

        if self.players.get(&a).is_some_and(|p| p.kind != 9) {
            self.player_end_deal(a, host);
            if let Some(pl) = self.players.get_mut(&a) {
                pl.state = 0;
            }
        }
        if self.players.get(&b).is_some_and(|p| p.kind != 9) {
            self.player_end_deal(b, host);
            if let Some(pl) = self.players.get_mut(&b) {
                pl.state = 0;
            }
        }

        self.player_check_goods(a);
        self.player_check_goods(b);
        self.go_idle(a, host);
        self.go_idle(b, host);

        let (fa, fb) = (
            self.players.get(&a).map_or(0, |p| p.flags),
            self.players.get(&b).map_or(0, |p| p.flags),
        );
        if let Some(pl) = self.players.get_mut(&a) {
            pl.flags = (fa & !1u32) | (fb & 1);
            if pl.kind == 1 {
                pl.flags |= 1;
            }
        }
        if let Some(pl) = self.players.get_mut(&b) {
            pl.flags = (fb & !1u32) | (fa & 1);
            if pl.kind == 1 {
                pl.flags |= 1;
            }
        }

        if self.players.get(&a).is_some_and(|p| p.kind == 1) && self.player_first_goods(a).is_some()
        {
            self.drivers_list_carrying(a);
        }
        if self.players.get(&b).is_some_and(|p| p.kind == 1) && self.player_first_goods(b).is_some()
        {
            self.drivers_list_carrying(b);
        }
        if self.players.get(&a).is_some_and(|p| p.is_local_human())
            || self.players.get(&b).is_some_and(|p| p.is_local_human())
        {
            host.on_apply_cargo(self);
        }

        self.account_for_change_in_load_state(a, host);
        self.account_for_change_in_load_state(b, host);
        if let Some(pl) = self.players.get_mut(&a) {
            pl.refresh_flags();
        }
        if let Some(pl) = self.players.get_mut(&b) {
            pl.refresh_flags();
        }
        let now = self.globals.last_event_time;
        self.reschedule_load_task(now, host);
        0
    }

    /// Boss `a` hires driver `b` (`Player_Hire`).
    ///
    /// Returns `0` on success or `-5`, `-4`, `-12`, `-1`, `-2`, `-3`, `-6` on failure.
    pub fn player_hire(&mut self, a: PlayerId, b: PlayerId, host: &mut dyn AiHost) -> i32 {
        if a == b {
            return -5;
        }
        let (Some(pa), Some(pb)) = (self.players.get(&a), self.players.get(&b)) else {
            return -5;
        };
        if pb.boss.id.is_some() {
            return -4;
        }
        if pa.boss.id.is_some() {
            return -12;
        }
        if pa.hired_drivers.iter().any(|r| r.id == Some(b)) {
            return -1;
        }
        if pb.hired_drivers.iter().any(|r| r.id == Some(a)) {
            return -2;
        }
        if pa.licences.is_empty() {
            if pa.kind == 1 {
                let msg = self.message_text("NO_LICENCES", host).to_owned();
                host.on_hud_message(&msg);
            }
            return -3;
        }
        let load = self.driver_load_for(b);
        if let Some(pl_b) = self.players.get_mut(&b) {
            pl_b.d856 = load;
        }
        let v = self.player_cargo_value(b);
        let x = load * HIRE_FEE_MULTIPLIER + v;
        let (a_money, a_local_human, a_kind) = {
            let pl_a = &self.players[&a];
            (pl_a.money, pl_a.is_local_human(), pl_a.kind)
        };
        if !lt_or_unordered(x, a_money) {
            if a_local_human && a_kind == 1 {
                let msg = self.message_text("NO_MONEY_TO_HIRE", host).to_owned();
                host.on_hud_message(&msg);
            }
            return -6;
        }
        if let Some(pl_a) = self.players.get_mut(&a) {
            pl_a.money -= x;
            pl_a.hired_drivers.push(PlayerRef {
                id: Some(b),
                name: None,
            });
            let _ = player_pop_licence(&mut pl_a.licences);
        }
        let b_was_257 = if let Some(pl_b) = self.players.get_mut(&b) {
            let fee = pl_b.d856 * HIRE_FEE_MULTIPLIER;
            pl_b.money = fee + pl_b.money + v;
            pl_b.hired_rate += fee;
            pl_b.boss = PlayerRef {
                id: Some(a),
                name: None,
            };
            pl_b.state == 257
        } else {
            false
        };
        if b_was_257 {
            self.go_idle(b, host);
        }
        if let Some(pl_b) = self.players.get_mut(&b) {
            pl_b.d536 = 0.0;
            pl_b.refresh_flags();
        }
        let need_logo = if let Some(pl_a) = self.players.get_mut(&a) {
            pl_a.refresh_flags();
            pl_a.hired_drivers.len() == 1
        } else {
            false
        };
        if need_logo {
            self.player_alloc_logo(a, host);
        }
        0
    }

    /// Boss `a` dismisses hired driver `b` (`Player_GiveBackCargo`).
    ///
    /// Returns `0` on success or `-5`, `-8`, `-4`, `-1` on failure.
    pub fn player_give_back_cargo(
        &mut self,
        a: PlayerId,
        b: PlayerId,
        flags: i32,
        host: &mut dyn AiHost,
    ) -> i32 {
        if a == b {
            return -5;
        }
        let (Some(pa), Some(pb)) = (self.players.get(&a), self.players.get(&b)) else {
            return -5;
        };
        if pa.hired_drivers.is_empty() {
            return -8;
        }
        if pb.boss.id.is_none() {
            return -4;
        }
        let Some(pos) = pa.hired_drivers.iter().position(|r| r.id == Some(b)) else {
            return -1;
        };
        if let Some(pl_a) = self.players.get_mut(&a) {
            pl_a.hired_drivers.remove(pos);
        }
        if let Some(pl_b) = self.players.get_mut(&b) {
            pl_b.boss = PlayerRef::default();
            pl_b.d536 = 0.0;
        }
        if (flags & 1) == 0 {
            let cargo_val = self.player_cargo_value(b);
            let mut b_money = self.players.get(&b).map_or(0.0, |p| p.money) - cargo_val;
            let mut a_money = self.players.get(&a).map_or(0.0, |p| p.money) + cargo_val;
            if b_money < 0.0 {
                a_money += b_money;
                b_money = 0.0;
            }
            if let Some(pl_b) = self.players.get_mut(&b) {
                pl_b.money = b_money;
            }
            if let Some(pl_a) = self.players.get_mut(&a) {
                pl_a.money = a_money;
            }
        }
        if let Some(pl_b) = self.players.get_mut(&b) {
            pl_b.refresh_flags();
        }
        let empty_hired = if let Some(pl_a) = self.players.get_mut(&a) {
            pl_a.refresh_flags();
            pl_a.hired_drivers.is_empty()
        } else {
            false
        };
        if empty_hired {
            self.player_release_logo(a, host);
        }
        0
    }

    /// Rebuilds the multiplayer machine table from `host.net_poll_peers()` and announces local host
    /// ID via `msg_id = 994` (`Net_ListMachines`).
    pub fn net_list_machines(&mut self, host: &mut dyn AiHost) {
        let (local_id, remote_peers) = host.net_poll_peers();
        if let Some(announce_id) =
            self.net_machines
                .rebuild(&remote_peers, local_id, self.globals.is_host)
        {
            host.on_net_send(994, &announce_id.to_le_bytes());
        }
    }

    /// Sends a player to the unload node of its first active cargo order (`Ai_GoToGoodsTown`).
    pub fn go_to_goods_town(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hops.clear();
            pl.dirty_sync = true;
        }
        let Some(dest_town) = self.player_first_goods(player_id).map(|g| g.dest_town) else {
            host.on_diagnostic(AiDiagnostic::new(
                356,
                1,
                4480,
                "Internal error 356",
                "",
                "",
            ));
            return;
        };
        let node = self
            .towns
            .get(dest_town as usize)
            .map_or(-1, |t| t.unload_node);
        self.player_go_to(player_id, PositionId::at_node(node), 1, host);
        if let Some(pos) = self.players.get(&player_id).map(|p| p.pos) {
            self.road_net
                .check_position_arg(pos, 4485, |d| emit_spatial_diag(host, d));
        }
    }

    /// Sends `player_id` to a random eligible road node other than `from_node` (`Ai_GoToNode`).
    pub fn go_to_node(&mut self, player_id: PlayerId, from_node: i32, host: &mut dyn AiHost) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hops.clear();
            pl.dirty_sync = true;
        }
        let kind = self.players.get(&player_id).map_or(-1, |p| p.kind);
        for _ in 0..SYNTHETIC_GRAPH_MAX_RETRIES {
            if !self
                .players
                .get(&player_id)
                .is_none_or(|p| p.hops.is_empty())
            {
                break;
            }
            let n = self.pick_random_other_node(from_node, kind);
            if n == -1 {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    2283,
                    "Can not find node to trace to",
                    "",
                    "",
                ));
                break;
            }
            self.player_go_to(player_id, PositionId::at_node(n), 1, host);
        }
        if let Some(pos) = self.players.get(&player_id).map(|p| p.pos) {
            self.road_net
                .check_position_arg(pos, 2286, |d| emit_spatial_diag(host, d));
        }
    }

    /// Sends `player_id` to an arbitrary road destination based on `pos`'s node flags
    /// (`Ai_ArriveAt`).
    pub fn arrive_at(&mut self, player_id: PlayerId, pos: PositionId, host: &mut dyn AiHost) {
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
                    4442,
                    "Can not find node to trace to",
                    "",
                    "",
                ));
                break;
            }
            self.player_go_to(player_id, PositionId::at_node(n), 1, host);
        }
        if let Some(cur) = self.players.get(&player_id).map(|p| p.pos) {
            self.road_net
                .check_position_arg(cur, 4445, |d| emit_spatial_diag(host, d));
        }
    }

    /// Sends `player_id` to bay `order_idx` of town with `sort_key == town_sort_key`
    /// (`Ai_GoToOrder`).
    pub fn go_to_order(
        &mut self,
        player_id: PlayerId,
        town_sort_key: i32,
        order_idx: usize,
        host: &mut dyn AiHost,
    ) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hops.clear();
            pl.dirty_sync = true;
        }
        let Some(town_idx) = self.town_by_id(town_sort_key, host) else {
            return;
        };
        let Some(entry_node) = self
            .towns
            .get(town_idx)
            .and_then(|t| t.entries.get(order_idx))
            .map(|e| e.node_id)
        else {
            return;
        };
        self.player_go_to(player_id, PositionId::at_node(entry_node), 1, host);
        if let Some(cur) = self.players.get(&player_id).map(|p| p.pos) {
            self.road_net
                .check_position_arg(cur, 4503, |d| emit_spatial_diag(host, d));
        }
    }

    /// Sends a trucker (`kind == 2`) to its active cargo destination or a random order in the
    /// nearest free town (`Ai_TruckerNextOrder`).
    pub fn trucker_next_order(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some((kind, pos, live)) = self
            .players
            .get(&player_id)
            .map(|p| (p.kind, p.pos, p.live_pos()))
        else {
            return;
        };
        if kind != 2 {
            self.arrive_at(player_id, pos, host);
            return;
        }
        if self.player_first_goods(player_id).is_none() {
            let Some(town_idx) = self.town_nearest_free(live, host) else {
                self.arrive_at(player_id, pos, host);
                return;
            };
            let sort_key = self.towns[town_idx].sort_key;
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.aux_dw120 = sort_key as u32;
            }
            let r = self.ai_random_order(Some(player_id), sort_key, host);
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.aux_dw124 = r as u32;
            }
            if r == -1 {
                self.arrive_at(player_id, pos, host);
                return;
            }
            self.go_to_order(player_id, sort_key, r as usize, host);
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.state = 3;
            }
        } else {
            self.go_to_goods_town(player_id, host);
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.state = 4;
            }
        }
    }

    /// Decrements market/dealer counters, clears `state`/`0x440`/`parking_id`/`market_class`,
    /// and releases the player's parking slot occupancy.
    pub(super) fn release_market_stall(&mut self, player_id: PlayerId) {
        let Some(pl) = self.players.get(&player_id) else {
            return;
        };
        if pl.state == 256
            && let Some(mc_idx) = pl.market_class
            && let Some(mc) = self.globals.market_classes.get_mut(mc_idx)
        {
            mc.parked_count -= 1;
            if (pl.flags & 4) != 0 {
                mc.busy_count -= 1;
            }
        }
        if pl.state == 257 {
            self.globals.dealers_parked -= 1;
            if (pl.flags & 4) != 0 {
                self.globals.dealers_busy -= 1;
            }
        }
        let (parking_id, parking_slot) = (pl.parking_id, pl.parking_slot);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.state = 0;
            pl.flags &= !0x440;
            pl.parking_id = -1;
            pl.market_class = None;
        }
        if parking_id != -1
            && let Some(park) = self.parkings.get_mut(parking_id as usize)
        {
            if let Some(slot) = park.slots.get_mut(parking_slot as usize) {
                slot.occupant = None;
                slot.flags &= !3u32;
            }
            park.occupied_count -= 1;
        }
    }

    /// Leaves any selling/hiring stall and sends a non-human player to its next task (`Ai_GoIdle`).
    pub fn go_idle(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        let Some(kind) = self.players.get(&player_id).map(|p| p.kind) else {
            return 0;
        };
        if kind == 9 {
            return 0;
        }
        self.release_market_stall(player_id);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.hops.clear();
            pl.dirty_sync = true;
        }
        self.player_end_deal(player_id, host);
        if let Some(pl) = self.players.get_mut(&player_id)
            && pl.kind == 1
        {
            pl.hops.clear();
            pl.dirty_sync = true;
            pl.route_targets.clear();
            return 0;
        }
        let pos = self.players[&player_id].pos;
        let pt = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
        if self.player_first_goods(player_id).is_none() {
            if kind == 2 {
                self.trucker_next_order(player_id, host);
            } else {
                let nearest = self.road_net.nearest_node(pt);
                self.go_to_node(player_id, nearest, host);
            }
        } else {
            self.go_to_goods_town(player_id, host);
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.state = 4;
            }
        }
        self.player_set_deadline(player_id, 20.0, host);
        0
    }

    pub(crate) fn pick_random_other_node(&mut self, from_node: i32, player_kind: i32) -> i32 {
        let Some(me) = self.road_net.nodes.get(from_node as usize) else {
            return -1;
        };
        let me_flag0 = (me.flags & 1) != 0;
        let me_town = self
            .node_meta
            .get(from_node as usize)
            .and_then(|m| m.town_id);
        let mut cands = Vec::new();
        for (idx, o) in self.road_net.nodes.iter().enumerate() {
            if idx as i32 == from_node || (o.flags & 8) != 0 {
                continue;
            }
            let o_town = self.node_meta.get(idx).and_then(|m| m.town_id);
            let add = if player_kind == 2 {
                if me_flag0 {
                    (o.flags & 2) != 0 && me_town != o_town
                } else {
                    (o.flags & 1) != 0 && me_town != o_town
                }
            } else {
                (o.flags & 64) != 0
            };
            if add {
                cands.push(idx as i32);
            }
        }
        pick_random(&cands, &mut self.world_rng).unwrap_or(-1)
    }

    pub(crate) fn pick_random_road_node(&mut self, mask: u32, player_kind: i32) -> i32 {
        let mut cands = Vec::new();
        for (idx, o) in self.road_net.nodes.iter().enumerate() {
            if (o.flags & 8) != 0 {
                continue;
            }
            let ok = if player_kind == 2 {
                if (mask & 1) != 0 {
                    (o.flags & 2) != 0
                } else {
                    (o.flags & 1) != 0
                }
            } else {
                (o.flags & 64) != 0
            };
            if ok {
                cands.push(idx as i32);
            }
        }
        pick_random(&cands, &mut self.world_rng).unwrap_or(-1)
    }
}
