use openkor_math::DVec3;
use openkor_road::{PositionId, SubtractiveRng, edge_end, edge_start};

use crate::ge_or_unordered;
use crate::host::{AiDiagnostic, AiHost};
use crate::ids::{CargoId, PlayerId, TownId};
use crate::orders::{
    CargoSpec, ORDER_KIND_STANDARD, OrderPricingConfig, OrderRecord, OrderTemplate,
    order_init_from_template, order_margin, order_pay, order_set_price, vehicle_pricing_rate,
};
use crate::world::AiWorld;
use crate::world::loaders::{emit_spatial_diag, weighted_pick};
use crate::world::types::{
    Merchandise, MerchandiseProperties, OrderInfo, OrderListInfo, OrderTemplateNode, ParkingInfo,
    PlayerDataInfo, PlayerOrder, ServiceInfo, TownInfo, VehicleClass, VehicleOrderInfo,
};

use super::{
    HIRE_FEE_MULTIPLIER, ORDER_BONUS_FACTOR, ai_base_distance, pick_random, player_order_to_record,
    record_to_player_order, rng_from_seed, rng_next_raw, vec3_dist,
};

/// Retail `Ai_GetOrderInfoIdx` trailer route-duration multiplier ( = `1.3`).
const TRAILER_DURATION_FACTOR: f64 = 1.3;
/// Retail `Cargo_Limit` / `Costs_Balance` / `Vehicle_DealCosts` 85% safety factor (`g_64b6f8`).
const CARGO_CAPACITY_SCALE: f64 = 0.85;
/// Retail `Ai_GetPlayerData` race time budget (`g_dayLength66c698`).
const RACE_DAY_LENGTH: f64 = 1800.0;
/// Retail `Ai_GetAssortment` parking cap multiplier (`g_64b690`).
const ASSORTMENT_FEE_SCALE: f64 = 300.0;
/// Retail `Ai_PrepareVehicleOrder` mafia distance fee coefficients (`g_64b8f8` / `g_64b8f0`).
const MAFIA_ORDER_DIST_SCALE: f64 = 0.66;
const MAFIA_ORDER_BASE_FEE: f64 = 6600.0;
/// Retail `Nodes_FarFrom` minimum parking distance (`g_64b860`).
const PARKING_MIN_ORDER_DIST: f64 = 500.0;
/// Retail `Towns_PickWeighted` repeat-destination decay (`g_round64b658`).
const TOWN_REPEAT_WEIGHT_DECAY: f64 = 0.001;
/// Retail `Goods_PickWeighted` repeat-cargo decay (`g_64b738`).
const GOODS_REPEAT_WEIGHT_DECAY: f64 = 0.25;

/// Shared retail `Cargo_Limit` (`ai_world.cpp:15601`): cross-clamps `(weight, volume)` by
/// merchandise ratio, scales by 0.85, and returns `(weight, volume, quantity)`.
fn cargo_limit(mut a: f64, mut b: f64, merch: &Merchandise) -> (f64, f64, f64) {
    let x = b * merch.weight_per_unit / merch.volume_per_unit;
    if !ge_or_unordered(x, a) {
        a = x;
    }
    let y = merch.volume_per_unit * a / merch.weight_per_unit;
    if !ge_or_unordered(y, b) {
        b = y;
    }
    a *= CARGO_CAPACITY_SCALE;
    b *= CARGO_CAPACITY_SCALE;
    let q = a / merch.weight_per_unit;
    (a, b, q)
}

impl AiWorld {
    /// Returns a town's unload node ID (`Town_Id`).
    #[must_use]
    pub fn town_id(&self, town_idx: usize) -> i32 {
        self.towns.get(town_idx).map_or(-1, |t| t.unload_node)
    }

    /// Returns a town's unload node ID, or the first entry's valid node ID (`Town_IdOrFirst`).
    #[must_use]
    pub fn town_id_or_first(&self, town_idx: usize) -> i32 {
        let Some(town) = self.towns.get(town_idx) else {
            return -1;
        };
        if town.unload_node != -1 {
            return town.unload_node;
        }
        for e in &town.entries {
            if e.node_id != -1 {
                return e.node_id;
            }
        }
        -1
    }

    /// Evaluates a town's 3D world point via its node (`Town_Point`, line 932 diagnostic).
    pub fn town_point(&self, town_idx: usize, host: &mut dyn AiHost) -> DVec3 {
        let id = self.town_id_or_first(town_idx);
        if id == -1 {
            let name = self.towns.get(town_idx).map_or("", |t| t.name.as_str());
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                932,
                "No coordinates defined for town",
                name,
                "",
            ));
            return DVec3::ZERO;
        }
        self.road_net
            .point_of(PositionId::at_node(id), |d| emit_spatial_diag(host, d))
    }

    /// Evaluates a town's `[f32; 3]` node coordinates (`Ai_GetCoordinates`, line 16869 diagnostic).
    pub fn town_coordinates(&self, town_idx: usize, host: &mut dyn AiHost) -> [f32; 3] {
        let id = self.town_id_or_first(town_idx);
        if id == -1 {
            let name = self.towns.get(town_idx).map_or("", |t| t.name.as_str());
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                16869,
                "No coordinates defined for town",
                name,
                "",
            ));
            return [0.0; 3];
        }
        self.node_position_f32(id)
    }

    /// Evaluates a town's default map-name `[f32; 3]` coordinates (`Ai_GetTownNameCoordinates`).
    pub fn town_name_coordinates(&self, town_idx: usize, host: &mut dyn AiHost) -> [f32; 3] {
        let mut id = self.towns.get(town_idx).map_or(-1, |t| t.primary_node);
        if id == -1 {
            id = self.town_id_or_first(town_idx);
            if id == -1 {
                let name = self.towns.get(town_idx).map_or("", |t| t.name.as_str());
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    1,
                    16880,
                    "No coordinates defined for town",
                    name,
                    "",
                ));
                return [0.0; 3];
            }
        }
        self.node_position_f32(id)
    }

    /// Evaluates map-resolution/screen-resolution name coordinates for a town
    /// (`Ai_GetNameCoordinates`).
    pub fn get_name_coordinates(
        &self,
        town_idx: usize,
        map_res: usize,
        screen_res: usize,
        host: &mut dyn AiHost,
    ) -> [f32; 3] {
        let mut c = self.town_name_coordinates(town_idx, host);
        if let Some(node_id) = self
            .towns
            .get(town_idx)
            .and_then(|t| t.special_nodes.get(map_res))
            .and_then(|v| v.get(screen_res))
            .copied()
        {
            c = self.node_position_f32(node_id);
        }
        c
    }

    pub fn node_position_f32(&self, node_id: i32) -> [f32; 3] {
        self.road_net
            .nodes
            .get(node_id as usize)
            .map_or([0.0; 3], |n| {
                [n.pos.x as f32, n.pos.y as f32, n.pos.z as f32]
            })
    }

    fn nearest_town_filtered(
        &self,
        p: DVec3,
        skip_flags: i32,
        host: &mut dyn AiHost,
    ) -> Option<usize> {
        let mut best = f64::MAX;
        let mut index = None;
        for (i, t) in self.towns.iter().enumerate() {
            if skip_flags != 0 && (t.extra_i96 & skip_flags) != 0 {
                continue;
            }
            let at = self.town_coordinates(i, host);
            let d = vec3_dist(
                p,
                DVec3::new(f64::from(at[0]), f64::from(at[1]), f64::from(at[2])),
            );
            if best > d {
                best = d;
                index = Some(i);
            }
        }
        index
    }

    /// Nearest town to `p` (`Town_Nearest`).
    pub fn town_nearest(&self, p: DVec3, host: &mut dyn AiHost) -> Option<usize> {
        self.nearest_town_filtered(p, 0, host)
    }

    /// Nearest town without flag bit 1 (`Town_NearestOpen`).
    pub fn town_nearest_open(&self, p: DVec3, host: &mut dyn AiHost) -> Option<usize> {
        self.nearest_town_filtered(p, 2, host)
    }

    /// Nearest town without flags bits 0 or 1 (`Town_NearestFree`).
    pub fn town_nearest_free(&self, p: DVec3, host: &mut dyn AiHost) -> Option<usize> {
        self.nearest_town_filtered(p, 3, host)
    }

    /// Nearest other town to `town_idx` (`Town_NearestOther`).
    pub fn town_nearest_other(&self, town_idx: usize, host: &mut dyn AiHost) -> Option<usize> {
        let a = self.town_point(town_idx, host);
        let mut best = None;
        let mut best_dist = f64::MAX;
        for i in 0..self.towns.len() {
            if i == town_idx {
                continue;
            }
            let b = self.town_point(i, host);
            let d = vec3_dist(a, b);
            if best_dist > d {
                best = Some(i);
                best_dist = d;
            }
        }
        best
    }

    /// Finds a town index by its `sort_key` (`Town_ById`), emitting diagnostic line `759` if absent.
    pub fn town_by_id(&self, sort_key: i32, host: &mut dyn AiHost) -> Option<usize> {
        if let Some(idx) = self.towns.iter().position(|t| t.sort_key == sort_key) {
            Some(idx)
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                78,
                1,
                759,
                "Can not find town with id",
                sort_key.to_string(),
                "",
            ));
            None
        }
    }

    /// True if `town_idx` trades merchandise `merch_idx` based on its first trading bay (`Town_Trades`).
    #[must_use]
    pub fn town_trades(&self, town_idx: usize, merch_idx: usize) -> bool {
        let Some(town) = self.towns.get(town_idx) else {
            return false;
        };
        let Some(entry) = town.entries.iter().find(|e| (e.flags & 1) != 0) else {
            return false;
        };
        let Some(merch) = self.merchandise.get(merch_idx) else {
            return false;
        };
        if (entry.flags & 4) != 0 {
            ((merch.flags >> 2) & 1) != 0
        } else {
            ((!merch.flags >> 2) & 1) != 0
        }
    }

    /// Random town trading `merch_idx` via `world_rng` (`Town_Find1`).
    pub fn town_find_1(&mut self, merch_idx: usize) -> Option<usize> {
        let cands: Vec<usize> = (0..self.towns.len())
            .filter(|&i| self.town_trades(i, merch_idx))
            .collect();
        pick_random(&cands, &mut self.world_rng)
    }

    /// Random town trading `merch_idx`, skipping `except_town`, using `rng` (`Town_Find2`).
    pub fn town_find_2(
        &self,
        except_town: usize,
        merch_idx: usize,
        rng: &mut SubtractiveRng,
    ) -> Option<usize> {
        let cands: Vec<usize> = (0..self.towns.len())
            .filter(|&i| i != except_town && self.town_trades(i, merch_idx))
            .collect();
        pick_random(&cands, rng)
    }

    /// Random town other than `except_town` using `rng` (`Town_Find3` / `Pick_RandomOther`).
    pub fn town_find_3(&self, except_town: usize, rng: &mut SubtractiveRng) -> Option<usize> {
        let cands: Vec<usize> = (0..self.towns.len())
            .filter(|&i| i != except_town)
            .collect();
        pick_random(&cands, rng)
    }

    /// Random town with `(extra_i96 & 3) == 0` using `rng` (`Town_Find4` / `Pick_RandomIdle`).
    pub fn town_find_4(&self, rng: &mut SubtractiveRng) -> Option<usize> {
        let cands: Vec<usize> = self
            .towns
            .iter()
            .enumerate()
            .filter(|(_, t)| (t.extra_i96 & 3) == 0)
            .map(|(i, _)| i)
            .collect();
        pick_random(&cands, rng)
    }

    /// Weighted random destination town trading `merch_idx`, penalizing repeated destinations in
    /// `src_town`'s bays (`Town_Find5` / `Towns_PickWeighted`).
    pub fn town_find_5(&mut self, src_town: usize, merch_idx: usize) -> Option<usize> {
        let town = self.towns.get(src_town)?;
        let mut cands = Vec::new();
        let mut weights = Vec::new();
        let mut sum = 0.0;
        for t_idx in 0..self.towns.len() {
            if t_idx == src_town || !self.town_trades(t_idx, merch_idx) {
                continue;
            }
            let mut w = 1.0;
            for entry in &town.entries {
                for slot in [&entry.slot0, &entry.slot1].into_iter().flatten() {
                    if slot.dest_town as usize == t_idx {
                        w *= TOWN_REPEAT_WEIGHT_DECAY;
                    }
                }
            }
            if w > 0.0 {
                sum += w;
                cands.push(t_idx);
                weights.push(w);
            }
        }
        weighted_pick(&cands, &weights, sum, &mut self.world_rng)
    }

    /// Random non-illegal merchandise matching `(flags & mask) == value` (`Recs104_Random`).
    pub fn merch_random(&mut self, value: u32, mask: u32, host: &mut dyn AiHost) -> Option<usize> {
        let cands: Vec<usize> = self
            .merchandise
            .iter()
            .enumerate()
            .filter(|(_, m)| (m.flags & 1) == 0 && (m.flags & mask) == value)
            .map(|(i, _)| i)
            .collect();
        let picked = pick_random(&cands, &mut self.world_rng);
        if picked.is_none() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                200,
                5689,
                format!("Can not find merchandise: {value:x} {mask:x}"),
                "",
                "",
            ));
        }
        picked
    }

    /// Random merchandise matching `(flags & mask) == value` including illegal (`Recs104_RandomMasked`).
    pub fn merch_random_masked(
        &mut self,
        value: u32,
        mask: u32,
        host: &mut dyn AiHost,
    ) -> Option<usize> {
        let cands: Vec<usize> = self
            .merchandise
            .iter()
            .enumerate()
            .filter(|(_, m)| (m.flags & mask) == value)
            .map(|(i, _)| i)
            .collect();
        let picked = pick_random(&cands, &mut self.world_rng);
        if picked.is_none() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                200,
                5726,
                format!("Can not find merchandise: {value:x} {mask:x}"),
                "",
                "",
            ));
        }
        picked
    }

    /// Weighted random merchandise from `town_idx`'s `merchandise_ids` (`Items_Find41b2a0` /
    /// `Goods_PickWeighted`).
    pub fn town_merch_weighted(&mut self, town_idx: usize, value: u32, mask: u32) -> Option<usize> {
        let town = self.towns.get(town_idx)?;
        let mut cands = Vec::new();
        let mut weights = Vec::new();
        let mut sum = 0.0;
        for &id in &town.merchandise_ids {
            let Some(m) = self.merchandise.get(id as usize) else {
                continue;
            };
            if (m.flags & 1) != 0 || (m.flags & mask) != value {
                continue;
            }
            let mut w = 1.0;
            for entry in &town.entries {
                for slot in [&entry.slot0, &entry.slot1].into_iter().flatten() {
                    if slot.cargo_id as i32 == id {
                        w *= GOODS_REPEAT_WEIGHT_DECAY;
                    }
                }
            }
            if w > 0.0 {
                sum += w;
                cands.push(id as usize);
                weights.push(w);
            }
        }
        weighted_pick(&cands, &weights, sum, &mut self.world_rng)
    }

    /// Sets a template order's route duration from `town.town_costs[dest_town] * 0.1` (`Price_Set`).
    pub fn price_set(&self, node: &mut OrderTemplateNode, src_town: usize) {
        if let Some(cost) = self
            .towns
            .get(src_town)
            .and_then(|t| t.town_costs.get(node.dest_town as usize))
        {
            node.duration = *cost * 0.1;
        }
    }

    /// Computes and writes `price` and `route_cost` on `order` using `crate::orders::order_set_price`
    /// (`Order_SetPrice`).
    pub fn order_set_price(
        &mut self,
        player_id: Option<PlayerId>,
        order: &mut PlayerOrder,
        direct: bool,
        urgent: bool,
        host: &mut dyn AiHost,
    ) {
        let Some(merch) = self.merchandise.get(order.cargo_id as usize).cloned() else {
            return;
        };
        let cargo = CargoSpec {
            discount_factor: merch.base_price,
            value_factor: merch.max_price,
        };
        let (has_player, vehicle_type) = match player_id.and_then(|id| self.players.get(&id)) {
            Some(pl) => {
                let vt = pl
                    .primary_vehicle
                    .as_ref()
                    .and_then(|d| self.vehicles.get(d.vehicle_descr_idx as usize))
                    .map(|v| v.class as i32);
                (true, vt)
            }
            None => (false, None),
        };
        let rate = vehicle_pricing_rate(has_player, vehicle_type);
        let dest_town = order.dest_town as usize;
        let src_town = order.src_town as usize;
        let unload_node = {
            let n = self.town_id(dest_town);
            (n != -1).then_some(n)
        };
        let town_dist = self
            .towns
            .get(src_town)
            .and_then(|t| t.town_costs.get(dest_town))
            .copied()
            .unwrap_or(0.0);
        let dest_title = self
            .towns
            .get(dest_town)
            .map(|t| t.title.clone())
            .unwrap_or_default();

        let mut rec = player_order_to_record(order);
        let mut pending_diags = Vec::new();
        order_set_price(
            &mut rec,
            cargo,
            OrderPricingConfig::RETAIL_DEFAULTS,
            rate,
            direct,
            urgent,
            || unload_node,
            || town_dist,
            |pos, node| {
                self.position_route_cost_best(0, pos, PositionId::at_node(node.unwrap_or(-1)), host)
            },
            |diag| pending_diags.push(diag),
        );
        for d in pending_diags {
            host.on_diagnostic(d.to_ai_diagnostic(&dest_title));
        }
        order.route_cost = rec.route_cost;
        order.price = rec.price;
    }

    /// Looks up a vehicle descriptor index by exact `id` symbol (`Vehicle_IndexByKey`).
    pub fn vehicle_index_by_key(&self, key: &str, host: &mut dyn AiHost) -> Option<usize> {
        if let Some(idx) = self.vehicles.iter().position(|v| v.id == key) {
            Some(idx)
        } else {
            host.on_diagnostic(AiDiagnostic::new(5, 1, 3675, "Vehicle not found", key, ""));
            None
        }
    }

    /// Looks up a vehicle descriptor index by exact `(tech_name, owner_kind)` (`Vehicle_IndexByName`).
    pub fn vehicle_index_by_name(
        &self,
        name: &str,
        owner: i32,
        host: &mut dyn AiHost,
    ) -> Option<usize> {
        if let Some(idx) = self
            .vehicles
            .iter()
            .position(|v| v.tech_name == name && v.owner_kind == owner)
        {
            Some(idx)
        } else {
            host.on_diagnostic(AiDiagnostic::new(5, 1, 3686, "Vehicle not found", name, ""));
            None
        }
    }

    /// Adds a vehicle's weight capacity (`price`) and volume capacity (`load`) (`Vehicle_AddCosts`).
    pub fn vehicle_add_costs(
        &self,
        veh_idx: i32,
        weight: &mut f64,
        volume: &mut f64,
        host: &dyn AiHost,
    ) {
        if veh_idx < 0 {
            return;
        }
        let Some(veh) = self.vehicles.get(veh_idx as usize) else {
            return;
        };
        if veh.tech_type_idx < 0 {
            return;
        }
        let Some((f100, vol_cap)) = host.car_type_costs(veh.tech_type_idx as usize) else {
            return;
        };
        if veh.class != VehicleClass::Semitrailer {
            *weight += f100;
        }
        if veh.class != VehicleClass::Tractor {
            *volume += vol_cap;
        }
    }

    /// Returns `(weight_cap, volume_cap)` for `veh_idx` (`Vehicle_Costs`).
    #[must_use]
    pub fn vehicle_costs(&self, veh_idx: i32, host: &dyn AiHost) -> (f64, f64) {
        let (mut w, mut v) = (0.0, 0.0);
        self.vehicle_add_costs(veh_idx, &mut w, &mut v, host);
        (w, v)
    }

    /// Returns primary vehicle `(weight_cap, volume_cap)` for `player_id` (`Player_VehicleCosts`).
    #[must_use]
    pub fn player_vehicle_costs(&self, player_id: PlayerId, host: &dyn AiHost) -> (f64, f64) {
        match self
            .players
            .get(&player_id)
            .and_then(|p| p.primary_vehicle.as_ref())
        {
            Some(drv) => self.vehicle_costs(drv.vehicle_descr_idx, host),
            None => (0.0, 0.0),
        }
    }

    /// Returns combined `(weight_cap, volume_cap)` across primary + trailer (`Player_AllCosts`).
    #[must_use]
    pub fn player_all_costs(&self, player_id: PlayerId, host: &dyn AiHost) -> (f64, f64) {
        let (mut weight, mut volume) = (0.0, 0.0);
        let Some(pl) = self.players.get(&player_id) else {
            return (0.0, 0.0);
        };
        if let Some(drv) = &pl.primary_vehicle
            && drv.vehicle_descr_idx != -1
        {
            self.vehicle_add_costs(drv.vehicle_descr_idx, &mut weight, &mut volume, host);
        }
        if let Some(trl) = &pl.trailer_vehicle
            && trl.vehicle_descr_idx != -1
        {
            let mut ignored = 0.0;
            self.vehicle_add_costs(trl.vehicle_descr_idx, &mut ignored, &mut volume, host);
        }
        (weight, volume)
    }

    /// Returns `extra_i4` of the player's trailer (else primary) vehicle (`Player_VehicleData`).
    #[must_use]
    pub fn player_vehicle_data(&self, player_id: PlayerId) -> i32 {
        let mut r = 0;
        let Some(pl) = self.players.get(&player_id) else {
            return 0;
        };
        if let Some(drv) = &pl.primary_vehicle
            && drv.vehicle_descr_idx >= 0
            && let Some(v) = self.vehicles.get(drv.vehicle_descr_idx as usize)
        {
            r = v.extra_i4;
        }
        if let Some(trl) = &pl.trailer_vehicle
            && trl.vehicle_descr_idx >= 0
            && let Some(v) = self.vehicles.get(trl.vehicle_descr_idx as usize)
        {
            r = v.extra_i4;
        }
        r
    }

    /// Returns `(weight, volume, quantity)` for vehicle `veh_idx` carrying `merch_idx`
    /// (`Vehicle_DealCosts`).
    #[must_use]
    pub fn vehicle_deal_costs(
        &self,
        veh_idx: i32,
        merch_idx: usize,
        host: &dyn AiHost,
    ) -> (f64, f64, f64) {
        let (w, v) = self.vehicle_costs(veh_idx, host);
        let Some(merch) = self.merchandise.get(merch_idx) else {
            return (0.0, 0.0, 0.0);
        };
        cargo_limit(w, v, merch)
    }

    /// Returns `(weight, volume, quantity)` for `player_id` carrying `merch_idx` (`Costs_Balance`).
    #[must_use]
    pub fn costs_balance(
        &self,
        player_id: PlayerId,
        merch_idx: usize,
        host: &dyn AiHost,
    ) -> (f64, f64, f64) {
        let (w, v) = self.player_all_costs(player_id, host);
        let Some(merch) = self.merchandise.get(merch_idx) else {
            return (0.0, 0.0, 0.0);
        };
        cargo_limit(w, v, merch)
    }

    /// Returns total `(weight, volume)` of orders currently carried by `player_id`
    /// (`Player_CargoSums`).
    pub fn player_cargo_sums(&self, player_id: PlayerId, host: &mut dyn AiHost) -> (f64, f64) {
        let (mut a, mut b) = (0.0, 0.0);
        for ord in self.player_orders_checked(player_id, host) {
            if let Some(m) = self.merchandise.get(ord.cargo_id as usize) {
                a += m.weight_per_unit * ord.quantity;
                b += m.volume_per_unit * ord.quantity;
            }
        }
        (a, b)
    }

    /// Returns `(weight, volume, quantity)` for `player_id` plus optional extra vehicle `extra_veh`
    /// (`Ai_CargoAmounts`).
    #[must_use]
    pub fn cargo_amounts(
        &self,
        player_id: PlayerId,
        merch_idx: usize,
        extra_veh: i32,
        host: &dyn AiHost,
    ) -> (f64, f64, f64) {
        let (mut a, mut b) = self.player_all_costs(player_id, host);
        if extra_veh != -1 {
            self.vehicle_add_costs(extra_veh, &mut a, &mut b, host);
        }
        let Some(merch) = self.merchandise.get(merch_idx) else {
            return (0.0, 0.0, 0.0);
        };
        cargo_limit(a, b, merch)
    }

    /// Like [`Self::cargo_amounts`], subtracting cargo already carried (`Ai_CargoCosts`).
    pub fn cargo_costs(
        &self,
        player_id: PlayerId,
        merch_idx: usize,
        extra_veh: i32,
        host: &mut dyn AiHost,
    ) -> (f64, f64, f64) {
        let (mut a, mut b) = self.player_all_costs(player_id, host);
        if extra_veh != -1 {
            self.vehicle_add_costs(extra_veh, &mut a, &mut b, host);
        }
        let (da, db) = self.player_cargo_sums(player_id, host);
        a -= da;
        b -= db;
        let Some(merch) = self.merchandise.get(merch_idx) else {
            return (0.0, 0.0, 0.0);
        };
        cargo_limit(a, b, merch)
    }

    /// Computes quantity and price for `order` (`Order_SetQuantity`).
    pub fn order_set_quantity(
        &mut self,
        player_id: PlayerId,
        order: &mut PlayerOrder,
        extra_veh: i32,
        host: &mut dyn AiHost,
    ) {
        let (_, _, q) = self.cargo_amounts(player_id, order.cargo_id as usize, extra_veh, host);
        order.quantity = q;
        if !ge_or_unordered(q, 0.0) {
            host.on_diagnostic(AiDiagnostic::new(0, 512, 6208, "Q<0", "", ""));
        }
        self.order_set_price(Some(player_id), order, true, true, host);
    }

    /// Evaluates semitrailer spawn weight for `veh_idx` at `node_id` (`Order_ValueAt`).
    pub fn order_value_at(&self, node_id: i32, veh_idx: usize, host: &mut dyn AiHost) -> f64 {
        let Some(vd) = self.vehicles.get(veh_idx) else {
            return 0.0;
        };
        if vd.class != VehicleClass::Semitrailer {
            return 0.0;
        }
        let mut w = (if vd.tech_name == "STrailerStorm" {
            12.0
        } else {
            1.0
        }) * vd.cost_ratio;
        if let Some(human) = self.local_human_player()
            && let Some(drv) = &human.primary_vehicle
            && let Some(hveh) = self.vehicles.get(drv.vehicle_descr_idx as usize)
            && hveh.trailer_indices.contains(&vd.index)
        {
            w += w;
        }
        if node_id == -1 {
            return w;
        }
        let Some(node) = self.road_net.nodes.get(node_id as usize) else {
            return 0.0;
        };
        let Some(t_idx) = self.town_nearest_open(node.pos, host) else {
            return 0.0;
        };
        let town_special = (self.towns[t_idx].extra_i96 & 1) != 0;
        let veh_special = (vd.extra_i4 & 1) != 0;
        if town_special == veh_special {
            w * 32.0
        } else {
            0.0
        }
    }

    /// Evaluates the illegal-goods fine sum of `player_id`'s orders (`Player_OrdersValue`).
    pub fn player_orders_value(&self, player_id: PlayerId, host: &mut dyn AiHost) -> f64 {
        let mut sum = 0.0;
        for ord in self.player_orders_checked(player_id, host) {
            if ord.slot_a != -1
                && let Some(m) = self.merchandise.get(ord.slot_a as usize)
            {
                sum += m.price_scale * 15000.0;
            }
        }
        sum
    }

    /// True if any active order of `player_id` carries an illegal cargo (`slot_a != -1`)
    /// (`Player_HasCargoOrder`).
    pub fn player_has_illegal_order(&self, player_id: PlayerId, host: &mut dyn AiHost) -> bool {
        self.player_orders_checked(player_id, host)
            .iter()
            .any(|o| o.slot_a != -1)
    }

    /// Total law offence value of `player_id` (`Player_TotalValue`).
    pub fn player_total_value(&self, player_id: PlayerId, host: &mut dyn AiHost) -> f64 {
        let r = self.player_orders_value(player_id, host);
        let Some(pl) = self.players.get(&player_id) else {
            return r;
        };
        let s = ((pl.law.tail.d56 + pl.law.tail.d48) + pl.law.tail.d40) + pl.law.cglt0.d0;
        let total = r + s;
        if pl.law.tail.b64 != 0 {
            self.player_cargo_value(player_id) + total
        } else {
            total
        }
    }

    /// Picks a random takeable bay index (`0..9`) in `town_sort_key` using `start_rng`,
    /// trying up to 100 times (`Ai_RandomOrder`).
    pub fn ai_random_order(
        &mut self,
        player_id: Option<PlayerId>,
        town_sort_key: i32,
        host: &mut dyn AiHost,
    ) -> i32 {
        for _ in 0..100 {
            let r = (rng_next_raw(&mut self.start_rng) % 9) as usize;
            let (_, oi) = self.get_order_info(player_id, town_sort_key, r, host);
            if oi.valid {
                return r as i32;
            }
        }
        -1
    }

    /// Looks up order details for bay `order_idx` of `town_idx` (`Ai_GetOrderInfoIdx`).
    ///
    /// Returns `(0, OrderInfo)` on success, or `(-1 | -2 | -27, OrderInfo { valid: false, .. })`.
    pub fn get_order_info_idx(
        &mut self,
        player_id: Option<PlayerId>,
        town_idx: usize,
        order_idx: usize,
        host: &mut dyn AiHost,
    ) -> (i32, OrderInfo) {
        let mut oi = OrderInfo::default();
        let Some(entry) = self
            .towns
            .get(town_idx)
            .and_then(|t| t.entries.get(order_idx))
            .cloned()
        else {
            return (-1, oi);
        };
        let rec: Option<OrderTemplateNode> = if let Some(pid) = player_id
            && let Some(pl) = self.players.get(&pid)
        {
            let mut chosen = None;
            if let Some(drv) = &pl.primary_vehicle
                && let Some(v) = self.vehicles.get(drv.vehicle_descr_idx as usize)
                && matches!(v.class, VehicleClass::Lorry | VehicleClass::Tractor)
            {
                chosen = entry.slot0;
            }
            if !self.player_has_trader(pid) {
                chosen = entry.slot1;
            }
            chosen
        } else {
            None
        };
        let Some(rec) = rec else {
            return (-2, oi);
        };
        let cargo_id = rec.cargo_id as i32;
        if cargo_id == -1 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                200,
                17078,
                "Internal error 05712",
                "",
                "",
            ));
            return (-27, oi);
        }
        let dest = rec.dest_town as i32;
        let Some(tmpl_merch) = self.merchandise.get(cargo_id as usize).cloned() else {
            return (-27, oi);
        };
        oi.cargo_id = cargo_id;
        oi.cargo_name = tmpl_merch.display_name.clone();
        let disguised_id = rec.disguised_cargo_id as i32;
        if disguised_id != -1
            && let Some(dm) = self.merchandise.get(disguised_id as usize)
        {
            oi.cargo_name = dm.display_name.clone();
        }
        oi.illegal_name = None;
        oi.src_town_title = self
            .towns
            .get(town_idx)
            .map(|t| t.title.clone())
            .unwrap_or_default();
        oi.dest_town_title = self
            .towns
            .get(dest as usize)
            .map(|t| t.title.clone())
            .unwrap_or_default();
        oi.dest_town = dest;
        oi.route_duration = rec.duration;
        oi.fragility = tmpl_merch.fragility;
        oi.time_left = (rec.timestamp - self.globals.last_event_time).max(0.0);

        if let Some(pid) = player_id
            && self.players.contains_key(&pid)
        {
            let (a, b, q) = self.costs_balance(pid, cargo_id as usize, host);
            oi.load_weight = a;
            oi.load_volume = b;

            let mut ord_rec = OrderRecord::construct(self.globals.last_event_time);
            let tmpl = OrderTemplate {
                cargo_id: CargoId::from_raw(cargo_id),
                slot_a: rec.illegal_cargo_id as i32,
                slot_b: disguised_id,
                dest_town: TownId::from_raw(dest),
                timestamp: rec.timestamp,
                duration: rec.duration,
            };
            let unload_node = {
                let n = self.town_id(dest as usize);
                (n != -1).then_some(n)
            };
            let dest_title = oi.dest_town_title.clone();
            let mut diags = Vec::new();
            order_init_from_template(
                &mut ord_rec,
                &tmpl,
                TownId::from_raw(town_idx as i32),
                PositionId::at_node(entry.node_id),
                q,
                host.game_time(),
                || unload_node,
                |pos, node| {
                    self.position_route_cost_best(
                        0,
                        pos,
                        PositionId::at_node(node.unwrap_or(-1)),
                        host,
                    )
                },
                |d| diags.push(d),
            );
            for d in diags {
                host.on_diagnostic(d.to_ai_diagnostic(&dest_title));
            }
            let mut order = record_to_player_order(&ord_rec);
            let has_trailer = self.players[&pid].trailer_vehicle.is_some();
            self.order_set_price(Some(pid), &mut order, false, has_trailer, host);
            if has_trailer {
                oi.route_duration *= TRAILER_DURATION_FACTOR;
            }
            let pay = order_pay(order.price, order.order_kind, 0.0, true, ORDER_BONUS_FACTOR);
            oi.pay_base = pay;
            oi.pay_margin = pay;
            let illegal_id = rec.illegal_cargo_id as i32;
            if illegal_id != -1
                && let Some(drv) = &self.players[&pid].primary_vehicle
                && drv.slots.get(10).is_some_and(|s| s.dw0 != 0)
                && let Some(im) = self.merchandise.get(illegal_id as usize)
            {
                oi.illegal_name = Some(im.display_name.clone());
            }
        }
        oi.valid = true;
        (0, oi)
    }

    /// Looks up order details for bay `order_idx` of town with `sort_key == town_sort_key`
    /// (`Ai_GetOrderInfo`).
    pub fn get_order_info(
        &mut self,
        player_id: Option<PlayerId>,
        town_sort_key: i32,
        order_idx: usize,
        host: &mut dyn AiHost,
    ) -> (i32, OrderInfo) {
        let Some(town_idx) = self.town_by_id(town_sort_key, host) else {
            return (-1, OrderInfo::default());
        };
        self.get_order_info_idx(player_id, town_idx, order_idx, host)
    }

    /// Lists `town_idx`'s own valid orders plus up to 4 random orders from other towns using a
    /// local `SubtractiveRng` seeded by `(host.game_time() * 0.0002) as i32` (`Ai_GetOrderList`).
    pub fn get_order_list(
        &mut self,
        player_id: Option<PlayerId>,
        town_idx: usize,
        host: &mut dyn AiHost,
    ) -> OrderListInfo {
        let Some(town) = self.towns.get(town_idx) else {
            return OrderListInfo::default();
        };
        let mut out = OrderListInfo {
            title: town.title.clone(),
            sort_key: town.sort_key,
            pos: self.town_coordinates(town_idx, host),
            extra_i96: town.extra_i96,
            orders: Vec::new(),
        };
        let sort_key = town.sort_key;
        let mut i = 0usize;
        loop {
            let (r, oi) = self.get_order_info(player_id, sort_key, i, host);
            if r == -1 {
                break;
            }
            if r == 0 {
                out.orders.push(oi);
            }
            i += 1;
        }
        let seed = ((host.game_time() * 0.0002) as i32) as u32;
        let mut local_rng = rng_from_seed(seed);
        let mut seen: Vec<u32> = Vec::with_capacity(40);
        let mut found = 0usize;
        for _ in 0..40 {
            let Some(to) = self.town_find_3(town_idx, &mut local_rng) else {
                continue;
            };
            let r = local_rng.next_mod(9).unwrap_or(0) as usize;
            if to == town_idx {
                continue;
            }
            let key = (r + to * 1000) as u32;
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            let (_, oi) = self.get_order_info_idx(player_id, to, r, host);
            if oi.valid {
                out.orders.push(oi);
                found += 1;
                if found >= 4 {
                    break;
                }
            }
        }
        out
    }

    /// Returns town info & orders for `town_sort_key` (`Ai_GetTownInfo`).
    pub fn get_town_info(
        &mut self,
        player_id: Option<PlayerId>,
        town_sort_key: i32,
        host: &mut dyn AiHost,
    ) -> Option<TownInfo> {
        let idx = self.town_by_id(town_sort_key, host)?;
        Some(self.get_order_list(player_id, idx, host))
    }

    /// Returns details for one of `player_id`'s currently carried orders (`Ai_GetPlayerOrderInfo`).
    pub fn get_player_order_info(
        &mut self,
        player_id: PlayerId,
        order_idx: usize,
        host: &mut dyn AiHost,
    ) -> Option<OrderInfo> {
        self.check_player_id(player_id, 17333, host);
        let ord = self
            .player_orders_checked(player_id, host)
            .get(order_idx)?
            .clone();
        let merch = self.merchandise.get(ord.cargo_id as usize)?;
        let merch_max_price = merch.max_price;
        let mut cargo_name = merch.display_name.clone();
        if ord.slot_b != -1
            && let Some(dm) = self.merchandise.get(ord.slot_b as usize)
        {
            cargo_name = dm.display_name.clone();
        }
        let illegal_name = if ord.slot_a != -1 {
            self.merchandise
                .get(ord.slot_a as usize)
                .map(|m| m.display_name.clone())
        } else {
            None
        };
        let dest_town_title = self
            .towns
            .get(ord.dest_town as usize)
            .map(|t| t.title.clone())
            .unwrap_or_default();
        let pay_base = order_pay(
            ord.price,
            ord.order_kind,
            0.0,
            ord.order_kind == ORDER_KIND_STANDARD,
            ORDER_BONUS_FACTOR,
        );
        let listed = self.player_update_flags_get(player_id);
        let is_human = self
            .players
            .get(&player_id)
            .is_some_and(|p| p.is_local_human());
        let bonus = (listed || is_human) && ord.order_kind == ORDER_KIND_STANDARD;
        let place_b = self.players.get(&player_id).map_or(0, |p| p.dw520 as i32);
        let ord_rec = player_order_to_record(&ord);
        let mut margin_diags = Vec::new();
        let margin_res = order_margin(
            &ord_rec,
            merch_max_price,
            f64::from(place_b),
            bonus,
            ORDER_BONUS_FACTOR,
            |d| margin_diags.push(d),
        );
        for d in margin_diags {
            host.on_diagnostic(d.to_ai_diagnostic(&dest_town_title));
        }
        let time_left = (ord.deadline - self.globals.last_event_time).max(0.0);
        Some(OrderInfo {
            cargo_id: ord.cargo_id,
            quantity: ord.quantity,
            pos: ord.pos,
            dest_town: ord.dest_town,
            cargo_name,
            illegal_name,
            src_town_title: String::new(),
            dest_town_title,
            pay_base,
            pay_margin: margin_res.margin,
            route_duration: 0.0,
            load_weight: 0.0,
            load_volume: 0.0,
            fragility: 0.0,
            time_left,
            integrity: ord.remaining_fraction,
            valid: true,
        })
    }

    /// Returns merchandise properties by catalog index (`Ai_GetMerchandiseProperties`).
    pub fn get_merchandise_properties(
        &self,
        id: i32,
        host: &mut dyn AiHost,
    ) -> Option<MerchandiseProperties> {
        if id < 0 || (id as usize) >= self.merchandise.len() {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                16837,
                "Invalid id",
                "MerchandiseId",
                format!("({id})"),
            ));
            return None;
        }
        let m = &self.merchandise[id as usize];
        Some(MerchandiseProperties {
            name: m.display_name.clone(),
            category: m.category,
            flags: m.flags,
            weight_per_unit: m.weight_per_unit,
            volume_per_unit: m.volume_per_unit,
            fragility: m.fragility,
        })
    }

    /// Returns parking/market stall details for `(parking_idx, point_idx)` (`Ai_GetParkingPointInfo`).
    pub fn get_parking_point_info(
        &self,
        parking_idx: usize,
        point_idx: usize,
        host: &mut dyn AiHost,
    ) -> Option<ParkingInfo> {
        let park = self.parkings.get(parking_idx)?;
        if point_idx >= park.slots.len() {
            host.on_diagnostic(AiDiagnostic::new(
                544,
                100,
                17176,
                "There's no such parking place: ",
                format!(" {point_idx}"),
                "",
            ));
            return None;
        }
        let slot = &park.slots[point_idx];
        let mut info = ParkingInfo {
            parking_sort_key: park.sort_key,
            point_idx: point_idx as i32,
            node_id: slot.node_id,
            occupant: slot.occupant,
            ..ParkingInfo::default()
        };
        if let Some(pid) = slot.occupant
            && let Some(pl) = self.players.get(&pid)
            && let Some(drv) = &pl.primary_vehicle
            && let Some(veh) = self.vehicles.get(drv.vehicle_descr_idx as usize)
        {
            info.vehicle_profit = self.player_profit(pid, host);
            info.vehicle_display_name = Some(veh.display_name.clone());
            let (weight_cap, _) = self.player_vehicle_costs(pid, host);
            info.vehicle_price = weight_cap;
            info.vehicle_value_param = veh.value_param;
            if (slot.flags & 1) != 0 {
                info.hire_cost = 0.0;
                info.flags |= 1;
            } else if (slot.flags & 2) != 0 {
                info.hire_cost = self.driver_load_for(pid);
                info.flags |= 2;
            }
            if (drv.flags40 & 2) != 0 {
                info.flags |= 4;
            }
            if (drv.flags40 & 1) != 0 {
                info.flags |= 8;
            }
        }
        Some(info)
    }

    /// Returns parking stall details for `player_id` when parked in a selling/hiring stall
    /// (`Ai_GetParkingInfo`).
    pub fn get_parking_info(
        &self,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> Option<ParkingInfo> {
        let pl = self.players.get(&player_id)?;
        if pl.parking_id < 0 || pl.parking_slot < 0 {
            return None;
        }
        let park = self.parkings.get(pl.parking_id as usize)?;
        let slot = park.slots.get(pl.parking_slot as usize)?;
        if (slot.flags & 3) == 0 {
            return None;
        }
        self.get_parking_point_info(pl.parking_id as usize, pl.parking_slot as usize, host)
    }

    /// Returns service station details (`Service_Info`).
    #[must_use]
    pub fn service_info(&self, service_idx: usize) -> Option<ServiceInfo> {
        let svc = self.services.get(service_idx)?;
        Some(ServiceInfo {
            sort_key: svc.sort_key,
            node_id: svc.node_id,
            pos: [svc.pos.x as f32, svc.pos.y as f32, svc.pos.z as f32],
            slots: svc.slots,
        })
    }

    /// Returns road obstacle coordinates and effective blocked status (`Ai_GetObstacleInfo`).
    pub fn get_obstacle_info(
        &self,
        obstacle_idx: usize,
        host: &mut dyn AiHost,
    ) -> Option<crate::world::types::ObstacleInfo> {
        let ob = self.obstacles.get(obstacle_idx)?;
        let mut active = ob.switch.value;
        if active {
            active = false;
            let node_count = self.road_net.node_count();
            let edge_count = self.road_net.edge_count();
            'outer: for node in [ob.node_a, ob.node_b] {
                if node == -1 {
                    active = true;
                    break;
                }
                let Some(rn) = self.road_net.nodes.get(node as usize) else {
                    continue;
                };
                for (j, edge_list) in [&rn.edges_out, &rn.edges_in].into_iter().enumerate() {
                    for &edge_id in edge_list {
                        let Some(edge) = self.road_net.edges.get(edge_id as usize) else {
                            continue;
                        };
                        let pos = if j == 1 {
                            edge_start(edge.id, edge.from_node, node_count, edge_count, |d| {
                                emit_spatial_diag(host, openkor_road::SpatialDiag::Graph(d))
                            })
                        } else {
                            let last_segs =
                                edge.objects.last().map_or(0, |o| o.shape.segment_count());
                            edge_end(
                                edge.id,
                                edge.to_node,
                                edge.objects.len() as i32,
                                last_segs,
                                node_count,
                                edge_count,
                                |d| emit_spatial_diag(host, openkor_road::SpatialDiag::Graph(d)),
                            )
                        };
                        let rp = self
                            .road_net
                            .road_parameters(pos, |d| emit_spatial_diag(host, d));
                        if (rp.flags & 0x20) == 0 {
                            active = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        Some(crate::world::types::ObstacleInfo {
            pos: [ob.pos.x as f32, ob.pos.y as f32, ob.pos.z as f32],
            active,
        })
    }

    fn player_capital_with(
        &self,
        player_id: PlayerId,
        val_fn: impl Fn(&Self, PlayerId) -> f64,
    ) -> f64 {
        let Some(pl) = self.players.get(&player_id) else {
            return 0.0;
        };
        let mut sum = pl.money;
        if pl.boss.id.is_none() {
            sum += val_fn(self, player_id);
            for hired in &pl.hired_drivers {
                if let Some(hid) = hired.id {
                    sum += val_fn(self, hid);
                }
            }
        }
        sum
    }

    /// Money plus cargo values of own + hired vehicles (`Ai_GetPlayerVirtualCapital`).
    #[must_use]
    pub fn get_player_virtual_capital(&self, player_id: PlayerId) -> f64 {
        self.player_capital_with(player_id, Self::player_cargo_value)
    }

    /// Money plus vehicle profits of own + hired vehicles (`Ai_GetPlayerCapital`).
    #[must_use]
    pub fn get_player_capital(&self, player_id: PlayerId, host: &dyn AiHost) -> f64 {
        self.player_capital_with(player_id, |w, pid| w.player_profit(pid, host))
    }

    /// Returns the non-human player with hired drivers having the smallest capital (`Players_MinKey`).
    #[must_use]
    pub fn players_min_key(&self, host: &dyn AiHost) -> Option<PlayerId> {
        let mut best = None;
        let mut best_key = f64::MAX;
        for (&pid, pl) in &self.players {
            if pl.kind == 1 || pl.hired_drivers.is_empty() {
                continue;
            }
            let k = self.get_player_capital(pid, host);
            if best_key > k {
                best_key = k;
                best = Some(pid);
            }
        }
        best
    }

    /// Returns the player in `listed_players` with the highest `d496` advancement (`Ai_LastOfSorted`).
    #[must_use]
    pub fn last_of_sorted(&self) -> Option<PlayerId> {
        if self.listed_players.is_empty() {
            return None;
        }
        let mut buf = self.listed_players.clone();
        buf.sort_by(|a, b| {
            let da = self.players.get(a).map_or(0.0, |p| p.d496);
            let db = self.players.get(b).map_or(0.0, |p| p.d496);
            da.total_cmp(&db)
        });
        buf.last().copied()
    }

    /// True if `player_id` carries an order destined for town `town_sort_key` (`Ai_HasOrderForTown`).
    pub fn has_order_for_town(
        &self,
        player_id: PlayerId,
        town_sort_key: i32,
        host: &mut dyn AiHost,
    ) -> bool {
        let Some(town_idx) = self.town_by_id(town_sort_key, host) else {
            return false;
        };
        self.player_orders_checked(player_id, host)
            .iter()
            .any(|o| o.dest_town as usize == town_idx)
    }

    /// Populates a full UI/HUD snapshot of `player_id` (`Ai_GetPlayerData`).
    pub fn get_player_data(
        &mut self,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> PlayerDataInfo {
        self.check_player_id(player_id, 16719, host);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.refresh_flags();
        }
        let licence_time_left = self
            .player_licence_time_left(player_id, host)
            .unwrap_or(0.0);
        let now = self.globals.last_event_time;
        let first_goods_times = self
            .player_first_goods(player_id)
            .map(|g| (g.deadline, g.created));

        let mut time_left = 0.0;
        if let Some((deadline, created)) = first_goods_times {
            time_left = (deadline - now).max(0.0);
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.d800 = now - created;
            }
        } else if let Some(pl) = self.players.get_mut(&player_id)
            && (pl.state == 5 || self.globals.scenario == 1 || self.globals.scenario == 2)
        {
            if (pl.flags & 0x4000) != 0 && (pl.flags & 0x100) == 0 {
                pl.d800 = now - pl.d784;
            }
            time_left = RACE_DAY_LENGTH - pl.d800;
        }

        let listed_flag = self.player_update_flags_get(player_id);
        let has_orders = !self.player_orders_checked(player_id, host).is_empty();
        let capital = self.get_player_capital(player_id, host);
        let virtual_capital = self.get_player_virtual_capital(player_id);
        let (max_weight, max_volume) = self.player_all_costs(player_id, host);

        let Some(pl) = self.players.get(&player_id) else {
            return PlayerDataInfo::default();
        };
        let fill_cargo = |drv: &Option<crate::world::types::DriverVehicle>| {
            if let Some(d) = drv
                && d.vehicle_descr_idx >= 0
                && let Some(v) = self.vehicles.get(d.vehicle_descr_idx as usize)
            {
                (v.tech_type_idx, v.owner_kind, Some(v.display_name.clone()))
            } else {
                (-1, 0, None)
            }
        };
        let (primary_tech_type, primary_owner_kind, primary_display_name) =
            fill_cargo(&pl.primary_vehicle);
        let (trailer_tech_type, trailer_owner_kind, trailer_display_name) =
            fill_cargo(&pl.trailer_vehicle);
        let hired_progress = if pl.hired_rate > 0.0 && pl.d856 > 0.0 {
            (pl.hired_rate / (pl.d856 * HIRE_FEE_MULTIPLIER)).min(1.0)
        } else {
            0.0
        };
        let has_active_job =
            !self.listed_players.is_empty() || pl.state == 5 || has_orders || listed_flag;
        let speed = if (pl.flags & 4) != 0 {
            0.0
        } else {
            pl.smoothed_speed
        };
        let place_rank = self
            .names
            .get(pl.place_id as usize)
            .map_or(1, |n| n.sex as i32);

        PlayerDataInfo {
            flags: pl.flags,
            kind: pl.kind,
            primary_tech_type,
            primary_owner_kind,
            primary_display_name,
            trailer_tech_type,
            trailer_owner_kind,
            trailer_display_name,
            vr_id: pl.vr_id,
            money: pl.money,
            display_name: pl
                .display_name
                .clone()
                .unwrap_or_else(|| "UNKNOWN".to_owned()),
            licence_count: pl.licences.len(),
            licence_time_left,
            logo_idx: pl.logo_idx,
            place_a: pl.dw516 as i32,
            place_b: pl.dw520 as i32,
            hired_count: pl.hired_drivers.len(),
            dw652: pl.dw652 as i32,
            hired_progress,
            d536: pl.d536,
            rating: pl.rating,
            team_cost: pl.team_cost,
            time_left,
            elapsed_time: pl.d800,
            has_active_job,
            capital,
            virtual_capital,
            speed,
            max_load_volume: max_volume,
            max_load_weight: max_weight,
            place_rank,
        }
    }

    /// Returns `(code, assortment, order_fee)` for `dealer_id` (`Ai_GetAssortment`).
    ///
    /// Returns `code = 0` on success or `code = 1` when the dealer's parking node lacks its slot.
    pub fn get_assortment(
        &self,
        dealer_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> (i32, Vec<usize>, f64) {
        let Some(pl) = self.players.get(&dealer_id) else {
            return (1, Vec::new(), 0.0);
        };
        let node = pl.pos.node;
        if node != -1
            && let Some(meta) = self.node_meta.get(node as usize)
            && let Some(park_idx) = meta.parking_id
            && let Some(park) = self.parkings.get(park_idx)
        {
            let factor = park.assortment_cap * ASSORTMENT_FEE_SCALE;
            let Some(slot) = park.slots.iter().find(|s| s.node_id == node) else {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    1,
                    13363,
                    "Internal error 0873",
                    "",
                    "",
                ));
                return (1, Vec::new(), factor);
            };
            if slot.assortment.is_empty() {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    13368,
                    "Internal error 0875",
                    "",
                    "",
                ));
            }
            return (0, slot.assortment.clone(), factor);
        }
        let pt = pl.live_pos();
        let mut best = f64::MAX;
        let mut best_asst = Vec::new();
        let mut best_factor = 0.0;
        for park in &self.parkings {
            for slot in &park.slots {
                if slot.assortment.is_empty() {
                    continue;
                }
                let Some(rn) = self.road_net.nodes.get(slot.node_id as usize) else {
                    continue;
                };
                let d = vec3_dist(pt, rn.pos);
                if best > d {
                    best = d;
                    best_asst = slot.assortment.clone();
                    best_factor = park.assortment_cap * ASSORTMENT_FEE_SCALE;
                }
            }
        }
        (0, best_asst, best_factor)
    }

    /// Convenience alias for dealer vehicle assortment query (`dealerAssortment`).
    pub fn dealer_assortment(
        &self,
        dealer_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> (i32, Vec<usize>, f64) {
        self.get_assortment(dealer_id, host)
    }

    /// Returns the union of assortments across a parking/market index (`marketAssortment`).
    #[must_use]
    pub fn market_assortment(&self, parking_idx: usize) -> Option<(Vec<usize>, f64)> {
        let park = self.parkings.get(parking_idx)?;
        let mut items = Vec::new();
        for slot in &park.slots {
            for &vid in &slot.assortment {
                if !items.contains(&vid) {
                    items.push(vid);
                }
            }
        }
        Some((items, park.assortment_cap * ASSORTMENT_FEE_SCALE))
    }

    fn nearest_occupied_in_parking(&self, parking_idx: usize, node_id: i32) -> f64 {
        let mut best = 1_000_000.0;
        let Some(target_pos) = self.road_net.nodes.get(node_id as usize).map(|n| n.pos) else {
            return best;
        };
        if let Some(park) = self.parkings.get(parking_idx) {
            for slot in &park.slots {
                if slot.occupant.is_none() {
                    continue;
                }
                if let Some(occ_pos) = self
                    .road_net
                    .nodes
                    .get(slot.node_id as usize)
                    .map(|n| n.pos)
                {
                    let d = vec3_dist(target_pos, occ_pos);
                    if best > d {
                        best = d;
                    }
                }
            }
        }
        best
    }

    fn parking_free_slots_matching(
        &self,
        parking_idx: usize,
        mode: i32,
        min_dist: f64,
        host: &mut dyn AiHost,
    ) -> Vec<usize> {
        let Some(park) = self.parkings.get(parking_idx) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (slot_idx, slot) in park.slots.iter().enumerate() {
            let Some(rn) = self.road_net.nodes.get(slot.node_id as usize) else {
                continue;
            };
            let len = vec3_dist(rn.pos, self.camera_pos);
            if !ge_or_unordered(len, min_dist) {
                continue;
            }
            let take = match mode {
                0 => (slot.flags & 44) == 0 && slot.occupant.is_none(),
                1 => (slot.flags & 32) != 0 && slot.occupant.is_none(),
                2 => (slot.flags & 8) != 0 && slot.occupant.is_none(),
                _ => {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        1,
                        4661,
                        "Internal error 3019",
                        "",
                        "",
                    ));
                    false
                }
            };
            if take {
                out.push(slot_idx);
            }
        }
        out
    }

    /// Picks a free parking slot from a random market (up to 1000 tries), choosing the slot
    /// farthest from already-occupied slots (`Parking_RandomFree`).
    pub fn parking_random_free(&mut self, host: &mut dyn AiHost) -> Option<(usize, usize)> {
        let count = self.parkings.len();
        if count == 0 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                4618,
                "AI_Parking place limit exhausted",
                "",
                "",
            ));
            return None;
        }
        for _ in 0..1000 {
            let m = (rng_next_raw(&mut self.world_rng) as usize) % count;
            let mut free: Vec<usize> = self.parkings[m]
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.occupant.is_none())
                .map(|(idx, _)| idx)
                .collect();
            if !free.is_empty() {
                free.sort_by(|&a, &b| {
                    let da = self.nearest_occupied_in_parking(m, self.parkings[m].slots[a].node_id);
                    let db = self.nearest_occupied_in_parking(m, self.parkings[m].slots[b].node_id);
                    da.total_cmp(&db)
                });
                if let Some(picked) = free.pop() {
                    return Some((m, picked));
                }
            }
        }
        host.on_diagnostic(AiDiagnostic::new(
            0,
            100,
            4618,
            "AI_Parking place limit exhausted",
            "",
            "",
        ));
        None
    }

    /// Finds the least-occupied parking/market with a free stall matching `(mode, min_dist)`,
    /// returning `(parking_idx, slot_idx)` (`Ai_FindParkingPlace` / `findAppropriateParkingPlace`).
    pub fn find_appropriate_parking_place(
        &mut self,
        mode: i32,
        min_dist: f64,
        host: &mut dyn AiHost,
    ) -> Option<(usize, usize)> {
        let mut best: Option<usize> = None;
        let mut fewest = 1000i32;
        for m in 0..self.parkings.len() {
            let matches = self.parking_free_slots_matching(m, mode, min_dist, host);
            if !matches.is_empty() {
                let used = self.parkings[m].occupied_count;
                if fewest > used && used >= 0 && (used as usize) < self.parkings[m].slots.len() {
                    fewest = used;
                    best = Some(m);
                }
            }
        }
        let Some(best_m) = best else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                1,
                4724,
                "Internal error 07467",
                format!("({mode} 0 0 0)"),
                "",
            ));
            return None;
        };
        let mut matches = self.parking_free_slots_matching(best_m, mode, min_dist, host);
        if !matches.is_empty() {
            matches.sort_by(|&a, &b| {
                let da = self
                    .nearest_occupied_in_parking(best_m, self.parkings[best_m].slots[a].node_id);
                let db = self
                    .nearest_occupied_in_parking(best_m, self.parkings[best_m].slots[b].node_id);
                da.total_cmp(&db)
            });
            if let Some(picked) = matches.pop() {
                Some((best_m, picked))
            } else {
                self.parking_random_free(host)
            }
        } else {
            self.parking_random_free(host)
        }
    }

    /// Prepares a vehicle order from `dealer_id` for `model` (`Ai_PrepareVehicleOrder`).
    ///
    /// Returns `(0, Some(info))` on success, `(0, None)` if `model` is `None`, `(3, None)` when
    /// the dealer cannot sell, or `(1, Some(info))` when the dealer's assortment lacks `model`.
    pub fn prepare_vehicle_order(
        &self,
        dealer_id: PlayerId,
        model: Option<&str>,
        host: &mut dyn AiHost,
    ) -> (i32, Option<VehicleOrderInfo>) {
        let Some(d) = self.players.get(&dealer_id) else {
            return (3, None);
        };
        match d.kind {
            6 => {
                if d.law.cglt1.d0 > 0.0 || d.law.tail.b1 != 0 {
                    return (3, None);
                }
            }
            7 | 9 => {}
            _ => return (3, None),
        }
        let Some(model_key) = model else {
            return (0, None);
        };
        let Some(veh_idx) = self.vehicle_index_by_key(model_key, host) else {
            return (1, None);
        };
        let v = &self.vehicles[veh_idx];
        let (weight_cap, _) = self.vehicle_costs(veh_idx as i32, host);
        let pt = d.live_pos();

        // Retail Nodes_FarFrom + sort by Point_Farther (ascending distance from dealer to parking anchor).
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for (p_idx, park) in self.parkings.iter().enumerate() {
            let Some((s_idx, slot)) = park
                .slots
                .iter()
                .enumerate()
                .find(|(_, s)| (s.flags & 4) != 0)
            else {
                continue;
            };
            let Some(rn) = self.road_net.nodes.get(slot.node_id as usize) else {
                continue;
            };
            if vec3_dist(rn.pos, pt) > PARKING_MIN_ORDER_DIST {
                candidates.push((p_idx, s_idx));
            }
        }
        candidates.sort_by(|&(a, _), &(b, _)| {
            let da = vec3_dist(self.parkings[a].anchor_pos, pt);
            let db = vec3_dist(self.parkings[b].anchor_pos, pt);
            da.total_cmp(&db)
        });
        let Some(&(park_idx, slot_idx)) = candidates.first() else {
            return (1, None);
        };
        let slot = &self.parkings[park_idx].slots[slot_idx];
        let mut info = VehicleOrderInfo {
            vehicle_display_name: v.display_name.clone(),
            base_price: weight_cap,
            weight_param: v.weight_param,
            value_param: v.value_param,
            order_fee: 0.0,
            location: slot.location.clone(),
            node_id: slot.node_id,
            parking_idx: park_idx,
            slot_idx,
            used_flag: ((slot.flags >> 5) & 1) != 0,
        };
        let res = if d.kind == 6 {
            info.order_fee = ai_base_distance(pt) * MAFIA_ORDER_DIST_SCALE + MAFIA_ORDER_BASE_FEE;
            0
        } else {
            let (asst_rc, asst, fee) = self.get_assortment(dealer_id, host);
            info.order_fee = fee;
            if asst_rc != 0 {
                asst_rc
            } else {
                if asst.is_empty() {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        100,
                        13487,
                        "Internal error 0875",
                        "",
                        "",
                    ));
                }
                if asst.contains(&veh_idx) || v.is_mod_buyable {
                    0
                } else {
                    1
                }
            }
        };
        (res, Some(info))
    }
}
