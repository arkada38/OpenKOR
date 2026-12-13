//! Pure-Rust driver economy, player summary flags, licence scheduling, deadlines,
//! and retail-parity waypoint list operations matching `src/ai/ai_drivers.cpp`.

use openkor_road::{PositionId, stable_sort_f64_desc};

use crate::{eq_or_unordered, lt_or_unordered};

/// Retail number of service/cargo item slots in `AiDriverRec48::v16` (`Cargo_ItemsValue`).
pub const CARGO_ITEM_SLOTS: usize = 19;

/// Retail depreciation multiplier applied when vehicle flag bit 0 (`0x1`) is set (`0.65`).
pub const VEHICLE_DEPRECIATION_FLAG1: f64 = 0.65;
/// Retail depreciation multiplier applied when vehicle flag bit 1 (`0x2`) is set (`0.45`).
pub const VEHICLE_DEPRECIATION_FLAG2: f64 = 0.45;
/// Retail vehicle resale value multiplier subtracted inside `Player_Profit` (`5000.0`).
pub const VEHICLE_PROFIT_VALUE_SCALE: f64 = 5000.0;
/// Retail cargo weight factor scale inside `Driver_CargoFactor` (`0.64`).
pub const DRIVER_CARGO_FACTOR_SCALE: f64 = 0.64;
/// Retail human player rating multiplier inside `Driver_Load` (`4.0`).
pub const DRIVER_LOAD_RATING_SCALE: f64 = 4.0;
/// Retail base price divisor inside `Driver_Load` (`1.0 / 1024.0 = 0.0009765625`).
pub const DRIVER_LOAD_BASE_SCALE: f64 = 0.000_976_562_5;

/// `AiDriverRec48::dw40` flag bit 0 (used/rented depreciation and cargo factor trigger).
pub const VEHICLE_FLAG_FLAG1: u32 = 1;
/// `AiDriverRec48::dw40` flag bit 1 (secondary depreciation multiplier).
pub const VEHICLE_FLAG_FLAG2: u32 = 2;

/// Human player kind (`AiPlayer::i84 == 1`).
pub const PLAYER_KIND_HUMAN: i32 = 1;

/// `AiPlayer::dw88` bit 2: player deadline active (`Player_SetDeadline` / `Player_ClearDeadline`).
pub const PLAYER_FLAG_DEADLINE: u32 = 0x0000_0004;
/// `AiPlayer::dw88` bit 7: listed/visible flag (`b488 != 0`).
pub const PLAYER_FLAG_LISTED: u32 = 0x0000_0080;
/// `AiPlayer::dw88` bit 8: foreign multiplayer station flag (`Pm_SetForeign` / `Net_SendPlayer`).
pub const PLAYER_FLAG_FOREIGN: u32 = 0x0000_0100;
/// `AiPlayer::dw88` bit 11: player currently has a boss (`pb168 != g_players`).
pub const PLAYER_FLAG_HAS_BOSS: u32 = 0x0000_0800;
/// `AiPlayer::dw88` bit 12: player has hired drivers (`!vec152.is_empty()`).
pub const PLAYER_FLAG_HAS_HIRED: u32 = 0x0000_1000;
/// `AiPlayer::dw88` bit 13: active goods or route hops with nonzero slot-8 kind.
pub const PLAYER_FLAG_HAS_CARGO_OR_ROUTE: u32 = 0x0000_2000;
/// `AiPlayer::dw88` bit 14: player currently racing (`Ai_NetMessage` 992 transition).
pub const PLAYER_FLAG_RACING: u32 = 0x0000_4000;
/// `AiPlayer::dw88` bit 25: human player whose cargo record has flag bit 0 set.
pub const PLAYER_FLAG_HUMAN_VEHICLE_FLAG1: u32 = 0x0200_0000;
/// `AiPlayer::dw88` bit 27: driver deadline active (`Driver_SetDeadline`).
pub const PLAYER_FLAG_DRIVER_DEADLINE: u32 = 0x0800_0000;

// ---------------------------------------------------------------------------
// Driver & cargo economy

/// Sums `(unit_price * amount)` left-to-right from `+0.0` (`Cargo_ItemsValue`).
#[must_use]
pub fn cargo_items_value(items: &[(f64, f64)]) -> f64 {
    let mut sum = 0.0;
    for &(unit_price, amount) in items {
        sum += unit_price * amount;
    }
    sum
}

/// Computes a player's depreciated vehicle + cargo items value (`Player_CargoValue`).
///
/// Returns `0.0` immediately when `vehicle_base_price` is `None` (no vehicle or `i4 == -1`),
/// without propagating `items_value`.
#[must_use]
#[inline]
pub fn player_cargo_value(
    vehicle_base_price: Option<f64>,
    vehicle_flags: u32,
    items_value: f64,
) -> f64 {
    let Some(mut base) = vehicle_base_price else {
        return 0.0;
    };
    if (vehicle_flags & VEHICLE_FLAG_FLAG1) != 0 {
        base *= VEHICLE_DEPRECIATION_FLAG1;
    }
    let v = if (vehicle_flags & VEHICLE_FLAG_FLAG2) != 0 {
        VEHICLE_DEPRECIATION_FLAG2 * base
    } else {
        base
    };
    items_value + v
}

/// Computes `cargo_value - vehicle_value * 5000.0` (`Player_Profit`).
#[must_use]
#[inline]
pub fn player_profit(cargo_value: f64, vehicle_value: f64) -> f64 {
    cargo_value - vehicle_value * VEHICLE_PROFIT_VALUE_SCALE
}

/// Computes a driver's cargo weight factor (`Driver_CargoFactor`).
///
/// Returns `0.0` unless `vehicle_flags` has bit 0 set and `vehicle_base_price` is `Some`.
#[must_use]
#[inline]
pub fn driver_cargo_factor(vehicle_base_price: Option<f64>, vehicle_flags: u32) -> f64 {
    if (vehicle_flags & VEHICLE_FLAG_FLAG1) == 0 {
        return 0.0;
    }
    let Some(base) = vehicle_base_price else {
        return 0.0;
    };
    ((1.0 - VEHICLE_DEPRECIATION_FLAG1) * base) * DRIVER_CARGO_FACTOR_SCALE
}

/// Computes a driver's carried load scaled by the active human player's rating (`Driver_Load`).
///
/// Uses factor `1.0` when `human_rating` is `None`, or `rating * 4.0 + 1.0` when `Some`.
#[must_use]
#[inline]
pub fn driver_load(vehicle_base_price: Option<f64>, human_rating: Option<f64>) -> f64 {
    let factor = match human_rating {
        Some(rating) => rating * DRIVER_LOAD_RATING_SCALE + 1.0,
        None => 1.0,
    };
    let Some(base) = vehicle_base_price else {
        return 0.0;
    };
    (factor * base) * DRIVER_LOAD_BASE_SCALE
}

// ---------------------------------------------------------------------------
// Player summary flags, licences, and deadlines

/// Subset of `AiDriverRec48` state inspected by [`player_update_flags`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlayerCargoFlagState {
    /// Service slot 8 kind (`FIELD(int, state->v16.begin, 128)`).
    pub slot8_kind: i32,
    /// `AiDriverRec48::dw40` flags.
    pub flags: u32,
}

/// Inputs required to recompute the 5 summary flag bits in `AiPlayer::dw88` (`Player_UpdateFlags`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlayerFlagInputs {
    pub listed: bool,
    pub has_boss: bool,
    pub has_hired: bool,
    pub has_first_goods: bool,
    pub has_hops: bool,
    pub player_kind: i32,
    pub cargo_state: Option<PlayerCargoFlagState>,
}

#[inline]
fn set_flag_bit(flags: &mut u32, bit: u32, on: bool) {
    if on {
        *flags |= bit;
    } else {
        *flags &= !bit;
    }
}

/// Recomputes the 5 managed summary bits of `AiPlayer::dw88` (`Player_UpdateFlags`),
/// preserving all other bits and failing closed when `cargo_state` is `None`.
#[must_use]
pub fn player_update_flags(current_flags: u32, inputs: PlayerFlagInputs) -> u32 {
    let mut flags = current_flags;
    set_flag_bit(&mut flags, PLAYER_FLAG_LISTED, inputs.listed);
    set_flag_bit(&mut flags, PLAYER_FLAG_HAS_BOSS, inputs.has_boss);
    set_flag_bit(&mut flags, PLAYER_FLAG_HAS_HIRED, inputs.has_hired);
    let has_task = (inputs.has_first_goods || inputs.has_hops)
        && inputs.cargo_state.is_some_and(|s| s.slot8_kind != 0);
    set_flag_bit(&mut flags, PLAYER_FLAG_HAS_CARGO_OR_ROUTE, has_task);
    let human_flag1 = inputs.player_kind == PLAYER_KIND_HUMAN
        && inputs
            .cargo_state
            .is_some_and(|s| (s.flags & VEHICLE_FLAG_FLAG1) != 0);
    set_flag_bit(&mut flags, PLAYER_FLAG_HUMAN_VEHICLE_FLAG1, human_flag1);
    flags
}

/// Sorts `licences` descending in place and counts expired tail entries (`Player_ExpireLicences`).
///
/// Returns `(new_len, expired_count)` where `new_len = licences.len() - expired_count`.
/// Matches retail `now > last` strictly: equality and `NaN` halt expiration immediately.
#[must_use]
pub fn player_expire_licences_in_place(licences: &mut [f64], now: f64) -> (usize, usize) {
    if licences.is_empty() {
        return (0, 0);
    }
    stable_sort_f64_desc(licences);
    let mut len = licences.len();
    let mut expired = 0usize;
    while len > 0 && now > licences[len - 1] {
        len -= 1;
        expired += 1;
    }
    (len, expired)
}

/// Sorts `licences` descending, removes expired entries (`now > expiry`), and returns the count.
pub fn player_expire_licences(licences: &mut Vec<f64>, now: f64) -> usize {
    let (new_len, expired) = player_expire_licences_in_place(licences.as_mut_slice(), now);
    licences.truncate(new_len);
    expired
}

/// Sorts `licences` descending in place and returns remaining time on the earliest-expiring
/// tail entry (`Player_LicenceTimeLeft`), clamping `< 0.0` and `NaN` to `0.0` while preserving `-0.0`.
#[must_use]
pub fn player_licence_time_left_in_place(licences: &mut [f64], now: f64) -> Option<f64> {
    if licences.is_empty() {
        return None;
    }
    stable_sort_f64_desc(licences);
    let remaining = licences[licences.len() - 1] - now;
    Some(if lt_or_unordered(remaining, 0.0) {
        0.0
    } else {
        remaining
    })
}

/// Sorts `licences` descending in place and returns the shortened length after popping the tail
/// entry (`Player_PopTime`), or `0` if empty.
#[must_use]
pub fn player_pop_licence_in_place(licences: &mut [f64]) -> usize {
    if licences.is_empty() {
        return 0;
    }
    stable_sort_f64_desc(licences);
    licences.len() - 1
}

/// Sorts `licences` descending and pops the earliest-expiring tail entry (`Player_PopTime`).
pub fn player_pop_licence(licences: &mut Vec<f64>) -> Option<f64> {
    if licences.is_empty() {
        return None;
    }
    stable_sort_f64_desc(licences.as_mut_slice());
    licences.pop()
}

#[inline]
fn apply_deadline(
    current_flags: u32,
    flag_bit: u32,
    t: f64,
    now_fn: impl FnOnce() -> f64,
) -> (f64, u32) {
    let deadline = if eq_or_unordered(t, f64::MAX) {
        t
    } else {
        now_fn() + t
    };
    (deadline, current_flags | flag_bit)
}

/// Computes `(deadline, updated_flags)` matching `Player_SetDeadline` (flag bit `0x4`).
///
/// Invokes `now_fn` lazily for all values except `f64::MAX` and `NaN` (including `±f64::INFINITY`).
#[must_use]
pub fn player_set_deadline(current_flags: u32, t: f64, now_fn: impl FnOnce() -> f64) -> (f64, u32) {
    apply_deadline(current_flags, PLAYER_FLAG_DEADLINE, t, now_fn)
}

/// Computes `(f64::MAX, current_flags | 0x4)` matching `Player_ClearDeadline`.
#[must_use]
#[inline]
pub const fn player_clear_deadline(current_flags: u32) -> (f64, u32) {
    (f64::MAX, current_flags | PLAYER_FLAG_DEADLINE)
}

/// Computes `(deadline, updated_flags)` matching `Driver_SetDeadline` (flag bit `0x0800_0000`).
///
/// Invokes `now_fn` lazily for all values except `f64::MAX` and `NaN` (including `±f64::INFINITY`).
#[must_use]
pub fn driver_set_deadline(current_flags: u32, t: f64, now_fn: impl FnOnce() -> f64) -> (f64, u32) {
    apply_deadline(current_flags, PLAYER_FLAG_DRIVER_DEADLINE, t, now_fn)
}

// ---------------------------------------------------------------------------
// Waypoint list (`AiRouteEntry40` / `WaypointVec`, distinct from 10-byte `saveload::WaypointWire`)

/// 40-byte route-destination waypoint entry (`AiRouteEntry40` / `WaypointVec` in `ai_drivers.cpp`).
///
/// Serialized in `.pl1` `DSST` blocks as [`crate::saveload::RouteEntryWire`] (36 bytes);
/// distinct from [`crate::saveload::WaypointWire`] (10-byte `Hop` wire record).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Waypoint {
    pub pos: PositionId,
    pub id: i32,
    pub aux: i32,
}

impl Waypoint {
    #[must_use]
    #[inline]
    pub const fn new(pos: PositionId, id: i32, aux: i32) -> Self {
        Self { pos, id, aux }
    }
}

/// Retail place equality (`SamePlace` in `ai_drivers.cpp`).
///
/// Equal when both share the same valid node (`node != -1`), or when `(road, node, segment, object)`
/// match and `eq_or_unordered(a.pos.t, b.pos.t)` holds (ignoring `flags`, `m_28`, `id`, and `aux`).
#[must_use]
#[inline]
pub fn waypoint_same_place(a: &Waypoint, b: &Waypoint) -> bool {
    if a.pos.node == b.pos.node && a.pos.node != -1 {
        return true;
    }
    a.pos.road == b.pos.road
        && a.pos.node == b.pos.node
        && eq_or_unordered(a.pos.t, b.pos.t)
        && a.pos.segment == b.pos.segment
        && a.pos.object == b.pos.object
}

/// Stably sorts `items` by ascending signed `id` and runs retail `std::unique`-without-erase
/// compaction in place (`WaypointVec::Add`), leaving `items.len()` unchanged.
pub fn waypoints_sort_and_compact_retail(items: &mut [Waypoint]) {
    items.sort_by_key(|w| w.id);
    let len = items.len();
    if len <= 1 {
        return;
    }
    let mut d = 0usize;
    let mut s = 1usize;
    while !waypoint_same_place(&items[d], &items[s]) {
        d = s;
        s += 1;
        if s == len {
            return;
        }
    }
    // Retail omits vector::erase after std::unique, leaving trailing slots untouched.
    for scan in (d + 1)..len {
        if !waypoint_same_place(&items[d], &items[scan]) {
            d += 1;
            items[d] = items[scan];
        }
    }
}

fn waypoints_remove_where_in_place(
    items: &mut [Waypoint],
    mut pred: impl FnMut(&Waypoint) -> bool,
) -> (usize, bool) {
    let mut write = 0usize;
    let mut removed = false;
    for read in 0..items.len() {
        if pred(&items[read]) {
            removed = true;
        } else {
            if write != read {
                items[write] = items[read];
            }
            write += 1;
        }
    }
    (write, removed)
}

/// Removes all waypoints with `w.id == id` in place (`WaypointVec::RemoveId`), returning `(new_len, removed)`.
#[must_use]
pub fn waypoints_remove_id_in_place(items: &mut [Waypoint], id: i32) -> (usize, bool) {
    waypoints_remove_where_in_place(items, |w| w.id == id)
}

/// Removes all waypoints with `w.pos.node == node` in place (`WaypointVec::RemoveNode`),
/// including `node == -1`, returning `(new_len, removed)`.
#[must_use]
pub fn waypoints_remove_node_in_place(items: &mut [Waypoint], node: i32) -> (usize, bool) {
    waypoints_remove_where_in_place(items, |w| w.pos.node == node)
}

/// Pure-Rust owned waypoint list matching `WaypointVec` in `src/ai/ai_drivers.cpp`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct WaypointList {
    items: Vec<Waypoint>,
}

impl WaypointList {
    #[must_use]
    pub const fn new() -> Self {
        Self { items: Vec::new() }
    }

    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[Waypoint] {
        &self.items
    }

    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Appends `w`, stably sorts by `id`, and runs retail compaction without shrinking length (`Waypoints_Add`).
    pub fn add(&mut self, w: Waypoint) {
        self.items.push(w);
        waypoints_sort_and_compact_retail(&mut self.items);
    }

    /// Removes all entries with `w.id` then adds `w` (`Waypoints_Replace`).
    pub fn replace(&mut self, w: Waypoint) {
        let _ = self.remove_id(w.id);
        self.add(w);
    }

    /// Removes all entries with matching `id` (`Waypoints_RemoveId`), returning whether any matched.
    pub fn remove_id(&mut self, id: i32) -> bool {
        let (new_len, removed) = waypoints_remove_id_in_place(&mut self.items, id);
        self.items.truncate(new_len);
        removed
    }

    /// Removes all entries with matching `pos.node` (`Waypoints_RemoveNode`), returning whether any matched.
    pub fn remove_node(&mut self, node: i32) -> bool {
        let (new_len, removed) = waypoints_remove_node_in_place(&mut self.items, node);
        self.items.truncate(new_len);
        removed
    }

    /// Clears all entries (`Waypoints_Clear`).
    pub fn clear(&mut self) {
        self.items.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn economy_cargo_profit_factor_and_load_match_retail() {
        // Cargo_ItemsValue: 19 slots, left-to-right sum from +0.0; all -0.0 products yield +0.0.
        let neg_zeros = [(-0.0, 1.0); CARGO_ITEM_SLOTS];
        let z_sum = cargo_items_value(&neg_zeros);
        assert_eq!(z_sum.to_bits(), 0.0_f64.to_bits());

        let mut items = [(0.0, 0.0); CARGO_ITEM_SLOTS];
        items[0] = (12.5, 4.0);
        items[18] = (3.0, 7.0);
        assert_eq!(cargo_items_value(&items), 71.0);
        items[5] = (f64::NAN, 1.0);
        assert!(cargo_items_value(&items).is_nan());

        // Player_CargoValue: None short-circuits to 0.0 even when items_value is NaN.
        assert_eq!(
            player_cargo_value(None, 3, f64::NAN).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(player_cargo_value(Some(1000.0), 0, 50.0), 1050.0);
        assert_eq!(
            player_cargo_value(Some(1000.0), 1, 50.0),
            50.0 + 1000.0 * 0.65
        );
        assert_eq!(
            player_cargo_value(Some(1000.0), 2, 50.0),
            50.0 + 0.45 * 1000.0
        );
        // Combined flags 1 | 2: bit 1 updates base before bit 2 multiplies 0.45 * base.
        let expected_both: f64 = 50.0 + 0.45 * (1000.0 * 0.65);
        assert_eq!(
            player_cargo_value(Some(1000.0), 3, 50.0).to_bits(),
            expected_both.to_bits()
        );
        assert!(player_cargo_value(Some(f64::NAN), 0, 50.0).is_nan());

        // Player_Profit
        assert_eq!(player_profit(12_500.0, 2.0), 2_500.0);
        assert_eq!(player_profit(-0.0, 0.0).to_bits(), (-0.0_f64).to_bits());
        assert!(player_profit(100.0, f64::NAN).is_nan());

        // Driver_CargoFactor: flags & 1 == 0 short-circuits before touching NaN base.
        assert_eq!(
            driver_cargo_factor(Some(f64::NAN), 0).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            driver_cargo_factor(Some(f64::NAN), 2).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(driver_cargo_factor(None, 1).to_bits(), 0.0_f64.to_bits());
        // Exact retail associativity: ((1.0 - 0.65) * 1000.0) * 0.64 == 224.0 (0x406c_0000_0000_0000).
        assert_eq!(
            driver_cargo_factor(Some(1000.0), 1).to_bits(),
            224.0_f64.to_bits()
        );
        assert!(driver_cargo_factor(Some(f64::NAN), 1).is_nan());

        // Driver_Load: missing human rating uses f = 1.0; missing vehicle returns 0.0.
        assert_eq!(
            driver_load(None, Some(f64::NAN)).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(driver_load(Some(2048.0), None), 2.0);
        assert_eq!(driver_load(Some(1024.0), Some(0.5)), 3.0);
        assert!(driver_load(Some(1024.0), Some(f64::NAN)).is_nan());
    }

    #[test]
    fn flags_licences_deadlines_match_retail_nan_and_bit_rules() {
        // Player_UpdateFlags: all 5 predicates + preserved unrelated bits + None cargo_state fail-closed.
        let preserved = 0x1040_0015u32; // arbitrary unrelated bits (incl. 0x1, 0x4, 0x10, 0x400000, 0x10000000)
        let f_all = player_update_flags(
            preserved,
            PlayerFlagInputs {
                listed: true,
                has_boss: true,
                has_hired: true,
                has_first_goods: true,
                has_hops: false,
                player_kind: PLAYER_KIND_HUMAN,
                cargo_state: Some(PlayerCargoFlagState {
                    slot8_kind: 1,
                    flags: VEHICLE_FLAG_FLAG1,
                }),
            },
        );
        assert_eq!(
            f_all,
            preserved
                | PLAYER_FLAG_LISTED
                | PLAYER_FLAG_HAS_BOSS
                | PLAYER_FLAG_HAS_HIRED
                | PLAYER_FLAG_HAS_CARGO_OR_ROUTE
                | PLAYER_FLAG_HUMAN_VEHICLE_FLAG1
        );

        // Missing cargo_state clears both 0x2000 and 0x0200_0000 even for human with hops.
        let f_none = player_update_flags(
            f_all,
            PlayerFlagInputs {
                listed: false,
                has_boss: false,
                has_hired: false,
                has_first_goods: false,
                has_hops: true,
                player_kind: PLAYER_KIND_HUMAN,
                cargo_state: None,
            },
        );
        assert_eq!(f_none, preserved);

        // Hops alone with slot8_kind != 0 sets 0x2000; non-human with flag1 clears 0x0200_0000.
        let f_hops = player_update_flags(
            0,
            PlayerFlagInputs {
                has_hops: true,
                player_kind: 2,
                cargo_state: Some(PlayerCargoFlagState {
                    slot8_kind: 3,
                    flags: VEHICLE_FLAG_FLAG1,
                }),
                ..PlayerFlagInputs::default()
            },
        );
        assert_eq!(f_hops, PLAYER_FLAG_HAS_CARGO_OR_ROUTE);

        // Independent predicate checks: no task + non-flag1 clears both 0x2000 and 0x0200_0000;
        // slot8_kind == 0 clears 0x2000 while human + flag1 still sets 0x0200_0000.
        let f_no_task = player_update_flags(
            PLAYER_FLAG_HAS_CARGO_OR_ROUTE | PLAYER_FLAG_HUMAN_VEHICLE_FLAG1,
            PlayerFlagInputs {
                has_first_goods: false,
                has_hops: false,
                player_kind: PLAYER_KIND_HUMAN,
                cargo_state: Some(PlayerCargoFlagState {
                    slot8_kind: 1,
                    flags: VEHICLE_FLAG_FLAG2,
                }),
                ..PlayerFlagInputs::default()
            },
        );
        assert_eq!(f_no_task, 0);

        let f_zero_slot = player_update_flags(
            PLAYER_FLAG_HAS_CARGO_OR_ROUTE,
            PlayerFlagInputs {
                has_first_goods: true,
                player_kind: PLAYER_KIND_HUMAN,
                cargo_state: Some(PlayerCargoFlagState {
                    slot8_kind: 0,
                    flags: VEHICLE_FLAG_FLAG1,
                }),
                ..PlayerFlagInputs::default()
            },
        );
        assert_eq!(f_zero_slot, PLAYER_FLAG_HUMAN_VEHICLE_FLAG1);

        // Licences: empty, unsorted, equal boundary, -0.0, +NaN, -NaN, and now = NaN.
        let mut empty: Vec<f64> = Vec::new();
        assert_eq!(player_expire_licences(&mut empty, 100.0), 0);
        assert_eq!(player_licence_time_left_in_place(&mut empty, 100.0), None);
        assert_eq!(player_pop_licence(&mut empty), None);
        assert_eq!(player_pop_licence_in_place(&mut []), 0);

        // Unsorted inputs directly into time_left, pop_in_place, and pop verify descending sort.
        let mut unsorted_tl = [50.0, 200.0];
        assert_eq!(
            player_licence_time_left_in_place(&mut unsorted_tl, 40.0),
            Some(10.0)
        );
        assert_eq!(unsorted_tl, [200.0, 50.0]);
        let mut unsorted_pop_slice = [50.0, 200.0, 100.0];
        assert_eq!(player_pop_licence_in_place(&mut unsorted_pop_slice), 2);
        assert_eq!(unsorted_pop_slice, [200.0, 100.0, 50.0]);
        let mut unsorted_pop_vec = vec![50.0, 200.0];
        assert_eq!(player_pop_licence(&mut unsorted_pop_vec), Some(50.0));
        assert_eq!(unsorted_pop_vec, vec![200.0]);

        // now = NaN on finite licences: 0 expired, Some(0.0) time left.
        let mut finite_nan_now = vec![50.0, 200.0];
        assert_eq!(player_expire_licences(&mut finite_nan_now, f64::NAN), 0);
        assert_eq!(finite_nan_now, vec![200.0, 50.0]);
        assert_eq!(
            player_licence_time_left_in_place(&mut finite_nan_now, f64::NAN).map(f64::to_bits),
            Some(0.0_f64.to_bits())
        );

        let mut lics = vec![50.0, 200.0, 100.0, 75.0];
        // now == 100.0 expires 50.0 and 75.0, stops at 100.0 (strict >).
        assert_eq!(player_expire_licences(&mut lics, 100.0), 2);
        assert_eq!(lics, vec![200.0, 100.0]);
        assert_eq!(
            player_licence_time_left_in_place(&mut lics, 90.0),
            Some(10.0)
        );
        // Negative remaining clamps to +0.0.
        assert_eq!(
            player_licence_time_left_in_place(&mut lics, 150.0).map(f64::to_bits),
            Some(0.0_f64.to_bits())
        );
        // -0.0 remaining stays -0.0 (0.0 - 0.0 is +0.0; -0.0 - 0.0 is -0.0).
        let mut neg_zero_lic = [-0.0_f64];
        assert_eq!(
            player_licence_time_left_in_place(&mut neg_zero_lic, 0.0).map(f64::to_bits),
            Some((-0.0_f64).to_bits())
        );

        // +NaN sorts to front under stable_sort_f64_desc: earlier finite tail expires, then +NaN stops at tail.
        let mut pos_nan = vec![10.0, f64::NAN, 20.0];
        assert_eq!(player_expire_licences(&mut pos_nan, 100.0), 2);
        assert_eq!(pos_nan.len(), 1);
        assert!(pos_nan[0].is_nan());
        assert_eq!(
            player_licence_time_left_in_place(&mut pos_nan, 100.0).map(f64::to_bits),
            Some(0.0_f64.to_bits())
        );

        // -NaN sorts to tail under stable_sort_f64_desc: stops immediately without popping finite entries.
        let mut neg_nan = vec![10.0, -f64::NAN, 20.0];
        assert_eq!(player_expire_licences(&mut neg_nan, 100.0), 0);
        assert_eq!(neg_nan.len(), 3);
        assert_eq!(player_pop_licence_in_place(&mut neg_nan), 2);
        assert!(player_pop_licence(&mut neg_nan).unwrap().is_nan());
        assert_eq!(neg_nan, vec![20.0, 10.0]);

        // Deadlines: f64::MAX and NaN skip now_fn; finite and ±INFINITY invoke now_fn.
        let (d_max, fl_max) = player_set_deadline(0x10, f64::MAX, || {
            panic!("now_fn must not run for f64::MAX")
        });
        assert_eq!(d_max.to_bits(), f64::MAX.to_bits());
        assert_eq!(fl_max, 0x10 | PLAYER_FLAG_DEADLINE);

        let custom_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let (d_nan, fl_nan) =
            driver_set_deadline(0x20, custom_nan, || panic!("now_fn must not run for NaN"));
        assert_eq!(d_nan.to_bits(), custom_nan.to_bits());
        assert_eq!(fl_nan, 0x20 | PLAYER_FLAG_DRIVER_DEADLINE);

        let mut now_calls = 0usize;
        let (d_fin, fl_fin) = player_set_deadline(0, 30.0, || {
            now_calls += 1;
            100.0
        });
        assert_eq!(now_calls, 1);
        assert_eq!(d_fin, 130.0);
        assert_eq!(fl_fin, PLAYER_FLAG_DEADLINE);

        let (d_pos_inf, fl_inf) = player_set_deadline(0, f64::INFINITY, || {
            now_calls += 1;
            100.0
        });
        assert_eq!(now_calls, 2);
        assert_eq!(d_pos_inf, f64::INFINITY);
        assert_eq!(fl_inf, PLAYER_FLAG_DEADLINE);

        let (d_neg_inf, fl_ninf) = driver_set_deadline(0, f64::NEG_INFINITY, || {
            now_calls += 1;
            100.0
        });
        assert_eq!(now_calls, 3);
        assert_eq!(d_neg_inf, f64::NEG_INFINITY);
        assert_eq!(fl_ninf, PLAYER_FLAG_DRIVER_DEADLINE);

        let (d_clr, fl_clr) = player_clear_deadline(0x80);
        assert_eq!(d_clr.to_bits(), f64::MAX.to_bits());
        assert_eq!(fl_clr, 0x80 | PLAYER_FLAG_DEADLINE);
    }

    #[test]
    fn waypoints_same_place_compaction_replace_and_removals_match_retail() {
        let wp_node = |node, road, id, aux| {
            let mut pos = PositionId::init(road, node, 0.25);
            pos.flags = id;
            pos.m_28 = aux;
            Waypoint::new(pos, id, aux)
        };
        let wp_road = |road, t, seg, obj, id| {
            Waypoint::new(
                PositionId {
                    road,
                    node: -1,
                    t,
                    segment: seg,
                    object: obj,
                    flags: id * 10,
                    m_28: -1,
                },
                id,
                id + 1,
            )
        };

        // SamePlace: valid node matches regardless of road/t/flags/id/aux.
        assert!(waypoint_same_place(
            &wp_node(5, 1, 10, 1),
            &wp_node(5, 9, 20, 2)
        ));
        assert!(!waypoint_same_place(
            &wp_node(5, 1, 10, 1),
            &wp_node(6, 1, 10, 1)
        ));
        // node == -1 requires road, segment, object, and eq_or_unordered(t).
        assert!(waypoint_same_place(
            &wp_road(3, 0.5, 1, 2, 1),
            &wp_road(3, 0.5, 1, 2, 99)
        ));
        assert!(waypoint_same_place(
            &wp_road(3, -0.0, 1, 2, 1),
            &wp_road(3, 0.0, 1, 2, 2)
        ));
        assert!(waypoint_same_place(
            &wp_road(3, f64::NAN, 1, 2, 1),
            &wp_road(3, 0.9, 1, 2, 2)
        ));
        assert!(!waypoint_same_place(
            &wp_road(3, 0.5, 1, 2, 1),
            &wp_road(4, 0.5, 1, 2, 1)
        ));
        assert!(!waypoint_same_place(
            &wp_road(3, 0.5, 1, 2, 1),
            &wp_road(3, 0.5, 2, 2, 1)
        ));
        assert!(!waypoint_same_place(
            &wp_road(3, 0.5, 1, 2, 1),
            &wp_road(3, 0.5, 1, 3, 1)
        ));

        // Non-transitive NaN compaction triple: [P(1.0), P(NaN), P(2.0)] -> [P(1.0), P(2.0), P(2.0)] (len preserved!).
        let mut triple = [
            wp_road(4, 2.0, 0, 0, 30),
            wp_road(4, f64::NAN, 0, 0, 20),
            wp_road(4, 1.0, 0, 0, 10),
        ];
        waypoints_sort_and_compact_retail(&mut triple);
        assert_eq!(triple.len(), 3);
        assert_eq!(triple[0].id, 10);
        assert_eq!(triple[0].pos.t, 1.0);
        assert_eq!(triple[1].id, 30);
        assert_eq!(triple[1].pos.t, 2.0);
        // Trailing slot past compacted prefix stays untouched (was id=30 after sort).
        assert_eq!(triple[2].id, 30);
        assert_eq!(triple[2].pos.t, 2.0);

        // WaypointList: signed id sort (negative before positive), retail length preservation, replace, remove_id/remove_node(-1)/clear.
        let mut list = WaypointList::new();
        assert!(list.is_empty());
        assert!(!list.remove_id(1));
        assert!(!list.remove_node(1));

        list.add(wp_node(10, 0, 5, 0));
        assert_eq!(list.len(), 1);
        list.add(wp_node(20, 0, -3, 0));
        assert_eq!(
            list.as_slice().iter().map(|w| w.id).collect::<Vec<_>>(),
            vec![-3, 5]
        );
        // Duplicate node 10 with id 6 sorts after id 5, compacts without shrinking (len becomes 3, slot 2 untouched!).
        list.add(wp_node(10, 1, 6, 77));
        assert_eq!(list.len(), 3);
        assert_eq!(
            list.as_slice().iter().map(|w| w.id).collect::<Vec<_>>(),
            vec![-3, 5, 6]
        );

        // Replace id 5 removes id 5 and adds new waypoint (len stays 3, sorted by id).
        list.replace(wp_node(30, 2, 5, 88));
        assert_eq!(
            list.as_slice()
                .iter()
                .map(|w| (w.id, w.pos.node))
                .collect::<Vec<_>>(),
            vec![(-3, 20), (5, 30), (6, 10)]
        );

        // Remove node -1 removes all road-only waypoints (no -1 sentinel skip).
        list.add(wp_road(7, 0.2, 0, 0, 100));
        list.add(wp_road(8, 0.4, 0, 0, 101));
        assert!(list.remove_node(-1));
        assert!(!list.remove_node(-1));
        assert_eq!(list.len(), 3);

        assert!(list.remove_id(5));
        assert!(!list.remove_id(5));
        assert_eq!(
            list.as_slice().iter().map(|w| w.id).collect::<Vec<_>>(),
            vec![-3, 6]
        );

        // Colliding IDs: stable sort preserves insertion order across equal keys, and replace/remove_id removes ALL matches.
        let mut collided = WaypointList::new();
        for (idx, node) in [(0, 11), (1, 12), (2, 13), (3, 14)] {
            collided.add(wp_node(node, idx, 7, idx));
        }
        assert_eq!(
            collided
                .as_slice()
                .iter()
                .map(|w| w.pos.node)
                .collect::<Vec<_>>(),
            vec![11, 12, 13, 14]
        );
        collided.replace(wp_node(99, 0, 7, 0));
        assert_eq!(
            collided
                .as_slice()
                .iter()
                .map(|w| (w.id, w.pos.node))
                .collect::<Vec<_>>(),
            vec![(7, 99)]
        );
        collided.add(wp_node(50, 0, 7, 1));
        assert!(collided.remove_id(7));
        assert!(collided.is_empty());

        list.clear();
        assert!(list.is_empty());
    }
}
