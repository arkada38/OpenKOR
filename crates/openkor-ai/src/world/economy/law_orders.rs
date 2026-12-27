use openkor_road::EdgeEndpoints;

use crate::host::{AiDiagnostic, AiHost};
use crate::ids::{PlayerId, VehicleId};
use crate::orders::{
    ORDER_KIND_STANDARD, order_full_value, order_pay, order_pay_total, order_value,
};
use crate::world::AiWorld;
use crate::world::tasks::{ScheduledTask, TaskKind};
use crate::world::types::{AmbushKind, DriverSex, PlayerOrder};
use crate::{eq_or_unordered, ge_or_unordered, le_or_unordered, lt_or_unordered};

use super::{ORDER_BONUS_FACTOR, bribe_round, format_c_f64, rng_next_raw};

/// Retail `Ai_HitPlayer` impact threshold, damage scale, and minimum drop (`g_64b660`/`g_64b958`/`g_64b5a0`).
const HIT_MIN_IMPACT: f64 = 2.0;
const HIT_DAMAGE_SCALE: f64 = 0.02;
const HIT_MIN_DROP: f64 = 0.01;
/// Retail `Ai_MarkAmbushes` roll threshold per million (`g_64b878`).
const AMBUSH_MARK_CHANCE_PER_MILLION: f64 = 300_000.0;

/// Retail `Bribe_Half` (`ai_world.cpp:8961`): `(a - (base + a) * 0.5) / 0.5`.
#[inline]
fn bribe_half(a: f64, base: f64) -> f64 {
    (a - (base + a) * (1.0 - 0.5)) / 0.5
}

impl AiWorld {
    fn bribe_cargo_value(&self, giver_id: PlayerId) -> f64 {
        let Some(pl) = self.players.get(&giver_id) else {
            return 0.0;
        };
        let a = if let Some(ord) = self.player_first_goods(giver_id) {
            let vf = self
                .merchandise
                .get(ord.cargo_id as usize)
                .map_or(0.0, |m| m.max_price);
            order_pay_total(
                vf,
                ord.quantity,
                ord.remaining_fraction,
                ord.price,
                ord.order_kind,
                f64::from(pl.dw520 as i32),
                true,
                ORDER_BONUS_FACTOR,
            )
        } else {
            pl.cargo_value_ema
        };
        a + pl.law.cglt1.d0
    }

    fn bribe_margin_value(&self, giver_id: PlayerId, def: f64) -> f64 {
        let Some(ord) = self.player_first_goods(giver_id) else {
            return def;
        };
        let p = order_pay(ord.price, ord.order_kind, 0.0, true, ORDER_BONUS_FACTOR);
        p - order_pay(ord.price, ord.order_kind, 1.0, false, ORDER_BONUS_FACTOR)
    }

    /// Computes bribe sum and decision code (`0` accepted, `1` not possible, `2` refused)
    /// (`Ai_QueryBribeSum`).
    pub fn query_bribe_sum(
        &mut self,
        giver_id: PlayerId,
        taker_id: PlayerId,
        flags: u32,
        host: &mut dyn AiHost,
    ) -> (i32, f64) {
        self.check_player_id(giver_id, 12906, host);
        self.check_player_id(taker_id, 12907, host);
        let mut sum = 0.0;
        let Some(taker_kind) = self.players.get(&taker_id).map(|p| p.kind) else {
            return (1, 0.0);
        };
        match taker_kind {
            5 => {
                if (flags & 1) != 0 {
                    let mut a = self.player_total_value(giver_id, host);
                    if self.player_has_illegal_order(giver_id, host)
                        && let Some(ord) = self.player_first_goods(giver_id)
                        && let Some(pl) = self.players.get(&giver_id)
                    {
                        let vf = self
                            .merchandise
                            .get(ord.cargo_id as usize)
                            .map_or(0.0, |m| m.max_price);
                        a += order_pay_total(
                            vf,
                            ord.quantity,
                            ord.remaining_fraction,
                            ord.price,
                            ord.order_kind,
                            f64::from(pl.dw520 as i32),
                            true,
                            ORDER_BONUS_FACTOR,
                        );
                    }
                    sum = bribe_round(bribe_half(a, 200.0) + sum);
                    if le_or_unordered(sum, 0.0) {
                        return (1, sum);
                    }
                }
                if (flags & 2) != 0 {
                    sum = bribe_round(bribe_half(self.bribe_cargo_value(giver_id), 500.0) + sum);
                    if le_or_unordered(sum, 0.0) {
                        return (1, sum);
                    }
                }
                if (flags & 4) != 0 {
                    if self.player_orders_checked(giver_id, host).is_empty()
                        || self.listed_players.is_empty()
                    {
                        return (1, sum);
                    }
                    sum = bribe_round(
                        bribe_half(self.bribe_margin_value(giver_id, 200.0), 500.0) + sum,
                    );
                    if le_or_unordered(sum, 0.0) {
                        return (1, sum);
                    }
                }
                let rc = if self.player_has_place_flag1(taker_id) {
                    0
                } else {
                    2
                };
                (rc, sum)
            }
            6 => {
                if (flags & 8) != 0 {
                    sum = bribe_round(self.bribe_cargo_value(giver_id) * 0.7 + sum);
                    if le_or_unordered(sum, 0.0) {
                        return (1, sum);
                    }
                }
                if (flags & 4) != 0 {
                    if self.player_orders_checked(giver_id, host).is_empty()
                        || self.listed_players.is_empty()
                    {
                        return (1, sum);
                    }
                    sum = bribe_round(self.bribe_margin_value(giver_id, 200.0) * 0.7 + sum);
                    if le_or_unordered(sum, 0.0) {
                        return (1, sum);
                    }
                }
                (0, sum)
            }
            2 | 7 | 8 | 9 => {
                if taker_kind == 2 {
                    if (flags & 16) != 0 {
                        let taker_listed = self.player_update_flags_get(taker_id);
                        if !taker_listed
                            || self.player_orders_checked(taker_id, host).is_empty()
                            || self.player_orders_checked(giver_id, host).is_empty()
                        {
                            return (1, sum);
                        }
                        sum = bribe_round(self.bribe_margin_value(giver_id, 200.0) * 0.5 + sum);
                        if le_or_unordered(sum, 0.0) {
                            return (1, sum);
                        }
                    }
                    if (flags & 32) != 0 {
                        let taker_listed = self.player_update_flags_get(taker_id);
                        if !taker_listed || self.player_orders_checked(giver_id, host).is_empty() {
                            return (1, sum);
                        }
                        let mut a = self.bribe_margin_value(giver_id, 1200.0);
                        if eq_or_unordered(a, 0.0) {
                            a = 1200.0;
                        }
                        let r = bribe_round(sum);
                        sum = a * 0.5 + r;
                        if le_or_unordered(sum, 0.0) {
                            return (1, sum);
                        }
                    }
                    let roll = f64::from(self.world_rng.next_mod(1_000_000).unwrap_or(0));
                    if !lt_or_unordered(roll, 500_000.0) {
                        return (2, sum);
                    }
                }
                if (flags & 64) == 0 {
                    return (0, sum);
                }
                let taker_vr = self.players.get(&taker_id).map_or(-1, |p| p.vr_id);
                let a = VehicleId::from_raw(taker_vr).map_or(0.0, |vid| host.vehicle_value(vid));
                sum = bribe_round(a * 5000.0 + sum + 500.0);
                if le_or_unordered(sum, 0.0) {
                    return (1, sum);
                }
                let taker_female = self
                    .players
                    .get(&taker_id)
                    .and_then(|p| self.names.get(p.place_id as usize))
                    .is_some_and(|n| n.sex == DriverSex::Female);
                if taker_female || self.player_update_flags_get(taker_id) {
                    return (2, sum);
                }
                let giver_female = self
                    .players
                    .get(&giver_id)
                    .and_then(|p| self.names.get(p.place_id as usize))
                    .is_some_and(|n| n.sex == DriverSex::Female);
                let limit = if giver_female { 200_000.0 } else { 500_000.0 };
                let roll = f64::from(self.world_rng.next_mod(1_000_000).unwrap_or(0));
                if roll < limit { (2, sum) } else { (0, sum) }
            }
            _ => (1, sum),
        }
    }

    // -----------------------------------------------------------------------
    // Task 2.3: Self-Contained Cargo / Law Mutations

    /// Sets or clears flag `0x8000` depending on whether any order goes to `"TOWN_AA"`
    /// (`Player_CheckTownAA`).
    pub fn player_check_town_aa(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.flags &= !0x8000u32;
        }
        let has_aa = self.player_orders_checked(player_id, host).iter().any(|o| {
            self.towns
                .get(o.dest_town as usize)
                .is_some_and(|t| t.name == "TOWN_AA")
        });
        if has_aa && let Some(pl) = self.players.get_mut(&player_id) {
            pl.flags |= 0x8000;
        }
    }

    /// Queues a `Bankrupt` check task (due `last_event_time + 8.0`) at the **back** of the
    /// scheduler queue if `player_id`'s money dropped below `0.0` (`Player_CheckBankrupt`).
    pub fn player_check_bankrupt(&mut self, player_id: PlayerId) {
        let negative = self.players.get(&player_id).is_some_and(|p| p.money < 0.0);
        if !negative {
            return;
        }
        let due = self.globals.last_event_time + 8.0;
        self.scheduler.push(ScheduledTask::one_shot(
            TaskKind::Bankrupt { player: player_id },
            due,
        ));
    }

    /// Removes `player_id` from `waiting_players`, clears racing bit `0x4000`, and drops hops
    /// when leaving state `5` (`Player_StopWaiting`).
    pub fn player_stop_waiting(&mut self, player_id: PlayerId) {
        if let Some(pos) = self.waiting_players.iter().position(|&id| id == player_id) {
            self.waiting_players.remove(pos);
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.flags &= !0x4000u32;
            if pl.state == 5 {
                pl.state = 0;
                pl.hops.clear();
                pl.route_targets.clear();
            }
            pl.refresh_flags();
            pl.dirty_sync = true;
        }
    }

    /// Removes `player_id` from `listed_players` and resets trading/competition place counters
    /// (`Player_Leave`).
    pub fn player_leave(&mut self, player_id: PlayerId, _arg: i32) {
        if let Some(pos) = self.listed_players.iter().position(|&id| id == player_id) {
            self.listed_players.remove(pos);
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.listed_flag = 0;
            pl.dw516 = 0;
            pl.dw520 = 0;
            pl.last_reported_place = -1;
            pl.refresh_flags();
            pl.dirty_sync = true;
        }
    }

    /// Randomizes competitor target count (`globals.i15c`) and gap count (`globals.i160`)
    /// (`AI_RandomTraffic`).
    pub fn ai_random_traffic(&mut self) {
        let n = (self.globals.traffic_scale * 3.1 + 4.0) as i32;
        let span = (n - 2).max(1) as u32;
        self.globals.i15c = (rng_next_raw(&mut self.world_rng) % span) as i32 + 3;
        self.globals.i160 = (rng_next_raw(&mut self.world_rng) & 3) as i32;
    }

    /// Clears `listed_players`, resets every player's `listed_flag`, and rolls `ai_random_traffic`
    /// (`Players_ResetMarks`).
    pub fn players_reset_marks(&mut self) {
        self.globals.i164 = 0;
        self.listed_players.clear();
        for pl in self.players.values_mut() {
            pl.listed_flag = 0;
            pl.refresh_flags();
        }
        self.ai_random_traffic();
    }

    /// Synchronizes competition marks after cargo changes (`Player_CheckGoods`).
    pub fn player_check_goods(&mut self, player_id: PlayerId) {
        if self.globals.scenario != 0 {
            return;
        }
        let Some((state, kind)) = self.players.get(&player_id).map(|p| (p.state, p.kind)) else {
            return;
        };
        if state == 5 {
            return;
        }
        if kind == 1 {
            let keep = self
                .player_first_goods(player_id)
                .is_some_and(|g| g.order_kind == ORDER_KIND_STANDARD);
            if !keep {
                self.players_reset_marks();
                if let Some(pl) = self.players.get_mut(&player_id) {
                    pl.dw516 = 0;
                    pl.dw520 = 0;
                    pl.last_reported_place = -1;
                }
            }
        } else if self.player_update_flags_get(player_id)
            && self.player_first_goods(player_id).is_none()
        {
            self.player_leave(player_id, 0);
        }
    }

    /// Evaluates illegal-cargo, mafia-attention, and stolen-vehicle guilt flags via `world_rng`
    /// (`Ai_AccountForGuilt`).
    pub fn account_for_guilt(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let mut illegal = false;
        let mut noticed = false;
        let mut seen = -1i32;
        let over015 = self.local_human_rating_over(0.15);

        let order_count = self.player_orders_checked(player_id, host).len();
        for idx in 0..order_count {
            let (cargo_id, slot_a, price, cur_seen) = {
                let ord = &self.player_orders_checked(player_id, host)[idx];
                (ord.cargo_id, ord.slot_a, ord.price, ord.seen_flag)
            };
            if slot_a != -1 {
                illegal = true;
                if self
                    .merchandise
                    .get(slot_a as usize)
                    .is_some_and(|m| (m.flags & 2) != 0)
                    && over015
                {
                    noticed = true;
                }
            }
            if self
                .merchandise
                .get(cargo_id as usize)
                .is_some_and(|m| (m.flags & 2) != 0)
                && over015
            {
                noticed = true;
            }
            if !illegal {
                if !noticed {
                    continue;
                }
                let limit = if price < 10_000.0 {
                    500_000.0
                } else {
                    200_000.0
                };
                let r = f64::from(self.world_rng.next_mod(1_000_000).unwrap_or(0));
                if r < limit {
                    noticed = false;
                }
            } else {
                let r = f64::from(self.world_rng.next_mod(1_000_000).unwrap_or(0));
                if r < 200_000.0 {
                    noticed = false;
                    illegal = false;
                    continue;
                }
                if !noticed {
                    continue;
                }
                if cur_seen == -1 {
                    let _ = rng_next_raw(&mut self.world_rng);
                    if let Some(orders) = self.player_orders_mut_checked(player_id, host)
                        && let Some(ord) = orders.get_mut(idx)
                    {
                        ord.seen_flag = 0;
                    }
                    seen = 0;
                } else {
                    seen = cur_seen;
                }
            }
        }

        let stolen_flag = self
            .players
            .get(&player_id)
            .and_then(|p| p.primary_vehicle.as_ref())
            .is_some_and(|drv| (drv.flags40 & 2) != 0);
        let stolen_guilt = if stolen_flag {
            u8::from(f64::from(rng_next_raw(&mut self.world_rng) % 1_000_000) < 500_000.0)
        } else {
            0
        };
        if let Some(pl) = self.players.get_mut(&player_id) {
            if illegal {
                if noticed && seen != 1 {
                    noticed = false;
                }
                pl.law.tail.b0 = u8::from(!(noticed && seen == 1));
            } else {
                pl.law.tail.b0 = 0;
            }
            pl.law.tail.b1 = u8::from(noticed);
            pl.law.tail.b64 = stolen_guilt;
        }
    }

    /// Re-rolls ambush active markers (`Ai_MarkAmbushes`).
    pub fn mark_ambushes(&mut self) {
        let human_mafia_trigger = self
            .local_human_player()
            .is_some_and(|h| h.law.cglt1.d0 > 0.0 || h.law.tail.b1 != 0);
        let over020 = self.local_human_rating_over(0.2);

        for amb in &mut self.ambushes {
            amb.active_flag = 0;
            match amb.kind {
                AmbushKind::Police => {
                    let r = f64::from(rng_next_raw(&mut self.world_rng) % 1_000_000);
                    amb.active_flag = u8::from(r < AMBUSH_MARK_CHANCE_PER_MILLION);
                }
                AmbushKind::Mafia => {
                    if !human_mafia_trigger {
                        continue;
                    }
                    let mark = if over020 {
                        let r = f64::from(rng_next_raw(&mut self.world_rng) % 1_000_000);
                        r < AMBUSH_MARK_CHANCE_PER_MILLION
                    } else {
                        false
                    };
                    amb.active_flag = u8::from(mark);
                }
                AmbushKind::Unknown => {}
            }
        }
    }

    /// Recomputes guilt, competition marks, `TOWN_AA`, derived flags, cargo EMA, and ambush marks
    /// after any load-state change (`Ai_AccountForChangeInLoadState`).
    pub fn account_for_change_in_load_state(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        self.account_for_guilt(player_id, host);
        self.player_check_goods(player_id);
        self.player_check_town_aa(player_id, host);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.refresh_flags();
        }
        if self
            .players
            .get(&player_id)
            .is_some_and(|p| p.is_local_human())
        {
            host.on_apply_cargo(self);
            if let Some(money) = self.players.get(&player_id).map(|p| p.money) {
                // Deviation DEV-054: load-state / cash achievement signal.
                host.on_achievement_signal(crate::host::AiAchievementSignal::LoadStateChanged {
                    money,
                });
            }
        }
        if let Some(ord) = self.player_first_goods(player_id).cloned() {
            let vf = self
                .merchandise
                .get(ord.cargo_id as usize)
                .map_or(0.0, |m| m.max_price);
            let pay = order_pay_total(
                vf,
                ord.quantity,
                ord.remaining_fraction,
                ord.price,
                ord.order_kind,
                0.0,
                true,
                ORDER_BONUS_FACTOR,
            ) * 0.2;
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.cargo_value_ema = pay + pl.cargo_value_ema * 0.8;
            }
        } else if let Some(pl) = self.players.get_mut(&player_id) {
            pl.flags &= 0xFEEF_FFFF;
        }
        self.mark_ambushes();
    }

    /// Copies `order` into a computer player's order book scaled by its cargo capacity
    /// (`Ai_TakeOrder`).
    pub fn take_order(&mut self, player_id: PlayerId, order: &PlayerOrder, host: &mut dyn AiHost) {
        if self
            .players
            .get(&player_id)
            .is_some_and(|p| p.is_local_human())
        {
            host.on_diagnostic(AiDiagnostic::new(0, 1, 8929, "Internal error 9012", "", ""));
        }
        let Some(merch) = self.merchandise.get(order.cargo_id as usize) else {
            return;
        };
        let (a, b) = self.player_all_costs(player_id, host);
        let x = a / merch.weight_per_unit;
        let y = b / merch.volume_per_unit;
        let m = if !ge_or_unordered(x, y) { x } else { y };
        let mut copy = order.clone();
        copy.quantity = m;
        copy.price = order.price * m / order.quantity;
        if let Some(orders) = self.player_orders_mut_checked(player_id, host) {
            orders.push(copy);
        }
        self.account_for_change_in_load_state(player_id, host);
    }

    /// Clears `player_id`'s orders without forfeit penalty (`Ai_DropOrders`).
    pub fn drop_orders(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        self.check_player_id(player_id, 18042, host);
        self.player_clear_order_lists(player_id);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.law.tail.b0 = 0;
            pl.law.tail.b1 = 0;
        }
        self.account_for_change_in_load_state(player_id, host);
        0
    }

    /// Drops `player_id`'s orders, charging their full cargo value as forfeit (`Ai_DropOrdersForfeit`).
    pub fn drop_orders_forfeit(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        self.check_player_id(player_id, 17977, host);
        let mut sum = 0.0;
        for ord in self.player_orders_checked(player_id, host) {
            let vf = self
                .merchandise
                .get(ord.cargo_id as usize)
                .map_or(0.0, |m| m.max_price);
            sum += order_full_value(vf, ord.quantity);
        }
        let is_human = self
            .players
            .get(&player_id)
            .is_some_and(|p| p.is_local_human());
        if is_human && !eq_or_unordered(sum, 0.0) {
            let tmpl = self.message_text("FORFEIT", host).to_owned();
            let text = format_c_f64(&tmpl, sum);
            host.on_hud_message(&text);
            self.add_to_banner(sum);
            self.flush_event_banner(6, "", host);
            // Deviation DEV-054: trip aborted (forfeit) achievement signal.
            host.on_achievement_signal(crate::host::AiAchievementSignal::TripAborted);
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.money -= sum;
        }
        self.player_clear_order_lists(player_id);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.law.tail.b0 = 0;
            pl.law.tail.b1 = 0;
        }
        self.account_for_change_in_load_state(player_id, host);
        self.player_check_bankrupt(player_id);
        0
    }

    fn orders_remove_if(
        &mut self,
        player_id: PlayerId,
        expired: bool,
        host: &mut dyn AiHost,
    ) -> (bool, f64) {
        let now = self.globals.last_event_time;
        let merch_vf: Vec<f64> = self.merchandise.iter().map(|m| m.max_price).collect();
        let Some(orders) = self.player_orders_mut_checked(player_id, host) else {
            return (false, 0.0);
        };
        let mut removed = false;
        let mut sum = 0.0;
        let mut i = 0;
        while i < orders.len() {
            let cond = if expired {
                now > orders[i].deadline
            } else {
                !ge_or_unordered(orders[i].remaining_fraction, 0.01)
            };
            if cond {
                let ord = orders.remove(i);
                let vf = merch_vf.get(ord.cargo_id as usize).copied().unwrap_or(0.0);
                sum += if expired {
                    order_full_value(vf, ord.quantity)
                } else {
                    order_value(vf, ord.quantity, ord.remaining_fraction)
                };
                removed = true;
            } else {
                i += 1;
            }
        }
        (removed, sum)
    }

    /// Removes expired orders (`now > deadline`) and returns `(any_removed, total_full_value)`
    /// (`Orders_RemoveExpired`).
    pub fn orders_remove_expired(
        &mut self,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> (bool, f64) {
        self.orders_remove_if(player_id, true, host)
    }

    /// Removes destroyed/empty orders (`!(remaining_fraction >= 0.01)`) and returns
    /// `(any_removed, total_lost_value)` (`Orders_RemoveEmpty`).
    pub fn orders_remove_empty(
        &mut self,
        player_id: PlayerId,
        host: &mut dyn AiHost,
    ) -> (bool, f64) {
        self.orders_remove_if(player_id, false, host)
    }

    /// Applies collision cargo damage to `player_id`'s carried orders (`Ai_HitPlayer`).
    pub fn hit_player(&mut self, player_id: PlayerId, impact: f64, host: &mut dyn AiHost) {
        self.check_player_id(player_id, 18386, host);
        if le_or_unordered(impact, HIT_MIN_IMPACT) {
            return;
        }
        let is_human = self
            .players
            .get(&player_id)
            .is_some_and(|p| p.is_local_human());
        let fragilities: Vec<f64> = self.merchandise.iter().map(|m| m.fragility).collect();
        let mut damaged_pcts = Vec::new();
        if let Some(orders) = self.player_orders_mut_checked(player_id, host) {
            for ord in orders.iter_mut() {
                let frag = fragilities
                    .get(ord.cargo_id as usize)
                    .copied()
                    .unwrap_or(0.0);
                let mut x = (1.0 - frag) * impact * HIT_DAMAGE_SCALE;
                if x > 1.0 {
                    x = 1.0;
                } else if x < HIT_MIN_DROP {
                    x = 0.0;
                }
                ord.remaining_fraction *= 1.0 - x;
                if is_human && ord.remaining_fraction != 1.0 {
                    damaged_pcts.push(((1.0 - ord.remaining_fraction) * 100.0) as i32);
                }
            }
        }
        if !damaged_pcts.is_empty() {
            let tmpl = self.message_text("X_DAMAGED", host).to_owned();
            for pct in damaged_pcts {
                host.show_screen_message(&format_c_f64(&tmpl, f64::from(pct)));
                // Deviation DEV-054: cargo damaged achievement signal.
                host.on_achievement_signal(crate::host::AiAchievementSignal::CargoDamaged);
            }
        }
        let sole_cargo = if is_human {
            self.players
                .get(&player_id)
                .and_then(|p| p.active_orders())
                .filter(|orders| orders.len() == 1)
                .map_or(-1, |orders| orders[0].cargo_id)
        } else {
            -1
        };
        let (any_lost, lost) = self.orders_remove_empty(player_id, host);
        if any_lost {
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.money -= lost;
                pl.refresh_flags();
            }
            if is_human {
                let order_lost = self.message_text("ORDER_LOST", host).to_owned();
                host.on_hud_message(&order_lost);
                let is_pentium_iii = usize::try_from(sole_cargo)
                    .ok()
                    .and_then(|idx| self.merchandise.get(idx))
                    .is_some_and(|m| m.id.eq_ignore_ascii_case("PENTIUM_III"));
                // Deviation DEV-054: order lost achievement signal (captured pre-removal).
                host.on_achievement_signal(crate::host::AiAchievementSignal::OrderLost {
                    is_pentium_iii,
                });
                self.account_for_change_in_load_state(player_id, host);
                let forfeit_tmpl = self.message_text("FORFEIT", host).to_owned();
                host.on_hud_message(&format_c_f64(&forfeit_tmpl, lost));
                host.on_apply_cargo(self);
                self.add_to_banner(lost);
                self.flush_event_banner(7, "", host);
            }
            self.player_check_bankrupt(player_id);
            if self.player_update_flags_get(player_id)
                && self.player_first_goods(player_id).is_none()
            {
                self.globals.i15c -= 1;
                self.player_leave(player_id, 0);
            }
        }
    }

    /// Appends `count` hiring licences expiring at `last_event_time + delay` and sorts ascending
    /// (`Ai_AddArrivals`).
    pub fn add_arrivals(&mut self, player_id: PlayerId, delay: f64, count: i32) {
        let expiry = self.globals.last_event_time + delay;
        if let Some(pl) = self.players.get_mut(&player_id) {
            for _ in 0..count {
                pl.licences.push(expiry);
            }
            pl.licences.sort_by(f64::total_cmp);
        }
    }

    /// Randomly grants a 300s hiring licence to the local human player, more frequently at higher
    /// ratings (`Ai_MaybeArrival`).
    pub fn maybe_arrival(&mut self) {
        let mut div = 1u32;
        let human_id = self.local_human_player().map(|h| (h.id, h.rating));
        if let Some((_, rating)) = human_id {
            if rating > 0.1 {
                div = 2;
            }
            if rating > 0.2 {
                div = 4;
            }
        }
        let r = rng_next_raw(&mut self.world_rng);
        if r.is_multiple_of(24 / div)
            && let Some((hid, _)) = human_id
        {
            self.add_arrivals(hid, 300.0, 1);
        }
    }

    /// Cancels a kind-9 dealer's market/hire stall assignment (`Dealer_CancelSelling`).
    pub fn dealer_cancel_selling(&mut self, player_id: PlayerId) -> i32 {
        if !self.players.get(&player_id).is_some_and(|p| p.kind == 9) {
            return 0;
        }
        self.release_market_stall(player_id);
        0
    }

    /// Fines `player_id` for speeding, announces banner 16, and checks bankruptcy
    /// (`Ai_FineForSpeeding`).
    pub fn fine_for_speeding(
        &mut self,
        player_id: PlayerId,
        fine: f64,
        host: &mut dyn AiHost,
    ) -> i32 {
        self.check_player_id(player_id, 12836, host);
        if !eq_or_unordered(fine, 0.0) {
            self.add_to_banner(fine);
            self.flush_event_banner(16, "", host);
            if let Some(pl) = self.players.get_mut(&player_id) {
                pl.money -= fine;
            }
        }
        self.player_check_goods(player_id);
        self.player_check_town_aa(player_id, host);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.refresh_flags();
        }
        self.player_check_bankrupt(player_id);
        0
    }

    /// Seizes all illegal orders (`slot_a != -1`) of `player_id`, notifying a human player
    /// (`LOAD_SEIZED`) per seized order (`Ai_CancelIllegalOrders`).
    pub fn cancel_illegal_orders(&mut self, player_id: PlayerId, host: &mut dyn AiHost) -> i32 {
        self.check_player_id(player_id, 17948, host);
        let is_human = self
            .players
            .get(&player_id)
            .is_some_and(|p| p.is_local_human());
        let mut seized = 0usize;
        if let Some(orders) = self.player_orders_mut_checked(player_id, host) {
            let mut i = 0;
            while i < orders.len() {
                if orders[i].slot_a != -1 {
                    orders.remove(i);
                    seized += 1;
                } else {
                    i += 1;
                }
            }
        }
        if is_human && seized > 0 {
            for _ in 0..seized {
                let msg = self.message_text("LOAD_SEIZED", host).to_owned();
                host.on_hud_message(&msg);
            }
            // Deviation DEV-054: trip aborted (illegal cargo seized) achievement signal.
            host.on_achievement_signal(crate::host::AiAchievementSignal::TripAborted);
        }
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.law.tail.b0 = 0;
        }
        self.player_check_goods(player_id);
        self.player_check_town_aa(player_id, host);
        if let Some(pl) = self.players.get_mut(&player_id) {
            pl.refresh_flags();
        }
        host.on_apply_cargo(self);
        0
    }

    /// Removes references to `target_player` from every order on `vehicle` (`Ai_ClearPlayerId`).
    pub fn clear_player_id_from_vehicle(
        vehicle: &mut crate::world::types::DriverVehicle,
        target_player: PlayerId,
    ) {
        for ord in &mut vehicle.orders {
            if let Some(pos) = ord
                .player_refs
                .iter()
                .position(|r| r.id == Some(target_player))
            {
                ord.player_refs.remove(pos);
            }
        }
    }

    /// Checks whether a player's route starts at its last waypoint node (`Player_CheckRouteStart`).
    pub fn player_check_route_start(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let Some((last_hop_node, last_wp_node, cur_node)) =
            self.players.get(&player_id).and_then(|pl| {
                let lh = pl.hops.last()?;
                let lw = pl.route_targets.last()?;
                Some((lh.node, lw.pos.node, pl.pos.node))
            })
        else {
            return;
        };
        if last_wp_node != -1 && last_wp_node != last_hop_node {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                2199,
                "Internal error 0753",
                "",
                "",
            ));
        }
        if cur_node != last_hop_node {
            self.player_replan_to_node(player_id, last_hop_node, host);
        }
        if self
            .players
            .get(&player_id)
            .is_some_and(|p| p.hops.is_empty())
        {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                100,
                2205,
                "Internal error 45712",
                "",
                "",
            ));
        }
    }

    /// Helper: returns `(node_a, node_b)` endpoints of `edge_id` for diagnostics/tests.
    pub(crate) fn edge_endpoints(&self, edge_id: i32) -> EdgeEndpoints {
        self.road_net.edges.get(edge_id as usize).map_or(
            EdgeEndpoints {
                from_node: -1,
                to_node: -1,
            },
            |e| EdgeEndpoints {
                from_node: e.from_node,
                to_node: e.to_node,
            },
        )
    }
}
