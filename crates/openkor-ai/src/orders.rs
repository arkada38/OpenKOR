//! Pure-Rust cargo order economy and pricing calculations matching
//! `src/ai/cargo_orders.cpp` and (`Order_Construct`, `Order_Value`,
//! `Order_FullValue`, `Order_Pay`, `Order_PayTotal`, `Order_SetPrice`,
//! `Order_Margin`, `Order_Init4715f0`, `Order_CalcRoutePrice`).

use openkor_math::safe_sqrt;
use openkor_road::PositionId;

use crate::host::AiDiagnostic;
use crate::ids::{CargoId, TownId};
use crate::{eq_or_unordered, lt_or_unordered};

/// Default order kind before initialization (`Order_Construct`).
pub const ORDER_KIND_NONE: i32 = 0;
/// Standard bonus-eligible cargo order kind (`Order_Init4715f0`, `Order_Pay`).
pub const ORDER_KIND_STANDARD: i32 = 1;
/// Special order kind receiving the `price_special` multiplier (`Order_SetPrice`).
pub const ORDER_KIND_SPECIAL: i32 = 3;

/// Default order duration in seconds (`Order_Construct`: `deadline = now + 900.0`, `d88 = 900.0`).
pub const DEFAULT_ORDER_DURATION: f64 = 900.0;
/// Distance-pricing rate for default/sentinel players and heavy truck classes (`2` / `3`).
pub const HEAVY_VEHICLE_RATE: f64 = 115.0;
/// Distance-pricing rate for players without a vehicle or with non-heavy vehicle classes.
pub const LIGHT_VEHICLE_RATE: f64 = 40.0;
/// Upper sanity bound on `order_value` inside `order_margin`.
pub const MAX_ORDER_VALUE: f64 = 100_000_000.0;
/// Lower tolerance on `price - value` inside `order_margin`.
pub const MIN_ORDER_MARGIN: f64 = -1e-8;

/// Global order pricing multipliers matching `g_gameData.b309[860..908]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderPricingConfig {
    /// On-time bonus multiplier (`BonusFactor`, retail default `1.5`).
    pub bonus_factor: f64,
    /// Direct-delivery multiplier (`PriceDirect`, retail default `1.2`).
    pub price_direct: f64,
    /// Urgent-delivery multiplier (`PriceUrgent`, retail default `1.5`).
    pub price_urgent: f64,
    /// Special/non-urgent-direct multiplier (`PriceSpecial`, retail default `4.0`).
    pub price_special: f64,
    /// Route length to duration rate (`RoutePriceRate`, retail default `0.1`).
    pub route_price_rate: f64,
}

impl OrderPricingConfig {
    /// Exact retail constants from `g_gameData.b309`.
    pub const RETAIL_DEFAULTS: Self = Self {
        bonus_factor: 1.5,
        price_direct: 1.2,
        price_urgent: 1.5,
        price_special: 4.0,
        route_price_rate: 0.1,
    };
}

impl Default for OrderPricingConfig {
    fn default() -> Self {
        Self::RETAIL_DEFAULTS
    }
}

/// Commodity/merchandise parameters read from `AiRec104` (`d32`, `d40`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CargoSpec {
    /// Commodity discount/base factor (`AiRec104::d32`).
    pub discount_factor: f64,
    /// Commodity value factor (`AiRec104::d40`).
    pub value_factor: f64,
}

/// Pure domain representation of the economy and scheduling fields of `AiOrderEntry`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderRecord {
    /// Commodity identifier (`AiOrderEntry::i0`, `-1` → `None`).
    pub cargo_id: Option<CargoId>,
    /// Auxiliary identifier A (`AiOrderEntry::i4`).
    pub slot_a: i32,
    /// Auxiliary identifier B (`AiOrderEntry::i8`).
    pub slot_b: i32,
    /// Destination town (`AiOrderEntry::i12`, `-1` → `None`).
    pub dest_town: Option<TownId>,
    /// Source town (`AiOrderEntry::i16`, `-1` → `None`).
    pub src_town: Option<TownId>,
    /// Origin position on the road graph (`AiOrderEntry::pos24`).
    pub pos: PositionId,
    /// Cargo quantity (`AiOrderEntry::d56`).
    pub quantity: f64,
    /// Computed payout price (`AiOrderEntry::d64`).
    pub price: f64,
    /// Expiration timestamp (`AiOrderEntry::d72`).
    pub deadline: f64,
    /// Creation timestamp (`AiOrderEntry::d80`).
    pub created: f64,
    /// Route duration / priced time (`AiOrderEntry::d88`).
    pub route_duration: f64,
    /// Remaining undelivered fraction (`AiOrderEntry::d96`, `1.0` when fresh).
    pub remaining_fraction: f64,
    /// Order kind / bonus eligibility (`AiOrderEntry::i104`).
    pub order_kind: i32,
    /// Cached route cost to unload node (`AiOrderEntry::d112`).
    pub route_cost: f64,
    /// Secondary state slot (`AiOrderEntry::i136`, initialized to `-1`).
    pub i136: i32,
}

impl OrderRecord {
    /// Retail `Order_Construct` (`ai_ordr.cpp`) initialized at game clock `now`.
    #[must_use]
    pub fn construct(now: f64) -> Self {
        Self {
            cargo_id: None,
            slot_a: -1,
            slot_b: -1,
            dest_town: None,
            src_town: None,
            pos: PositionId::nowhere(),
            quantity: 0.0,
            price: 0.0,
            deadline: now + DEFAULT_ORDER_DURATION,
            created: now,
            route_duration: DEFAULT_ORDER_DURATION,
            remaining_fraction: 1.0,
            order_kind: ORDER_KIND_NONE,
            route_cost: 0.0,
            i136: -1,
        }
    }
}

/// Template fields read from `AiOrderNode32` by `Order_Init4715f0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderTemplate {
    pub cargo_id: Option<CargoId>,
    pub slot_a: i32,
    pub slot_b: i32,
    pub dest_town: Option<TownId>,
    pub timestamp: f64,
    pub duration: f64,
}

/// Retail diagnostics emitted by order pricing, margin, and template initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderDiagnostic {
    /// Destination town has no unload node (`kind=45, code=100, line=135|248`).
    UnloadNodeMissing { line: i32 },
    /// Order value exceeded `1e8` or was negative/NaN (`kind=0, code=200, line=187`).
    ValueOutOfRange,
    /// Order margin was `< -1e-8` or NaN (`kind=0, code=200, line=201`).
    NegativeMargin,
    /// Template quantity was `< 0.0` or NaN (`kind=0, code=512, line=244`).
    NegativeQuantity,
}

impl OrderDiagnostic {
    /// Converts this diagnostic into the retail [`AiDiagnostic`] tuple `(kind, code, line, msg)`.
    #[must_use]
    pub fn to_ai_diagnostic(self, town_title: &str) -> AiDiagnostic {
        match self {
            Self::UnloadNodeMissing { line } => AiDiagnostic::new(
                45,
                100,
                line,
                "Unload node not present for town",
                town_title,
                "",
            ),
            Self::ValueOutOfRange => AiDiagnostic::new(0, 200, 187, "Internal error 09458", "", ""),
            Self::NegativeMargin => AiDiagnostic::new(0, 200, 201, "Internal error 09459", "", ""),
            Self::NegativeQuantity => AiDiagnostic::new(0, 512, 244, "Q<0", "", ""),
        }
    }
}

/// Result of [`order_margin`] matching `Order_Margin` (`price`, `value`, `margin`, diagnostics).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderMarginResult {
    pub margin: f64,
    pub price: f64,
    pub value: f64,
    pub value_out_of_range: bool,
    pub negative_margin: bool,
}

/// Returns the delivered cargo value: `safe_sqrt(value_factor * quantity) * (1.0 - remaining_fraction) * 10.0`.
#[must_use]
#[inline]
pub fn order_value(cargo_value_factor: f64, quantity: f64, remaining_fraction: f64) -> f64 {
    let v = safe_sqrt(cargo_value_factor * quantity);
    (v * (1.0 - remaining_fraction)) * 10.0
}

/// Returns the full cargo value: `safe_sqrt(value_factor * quantity) * 10.0`.
#[must_use]
#[inline]
pub fn order_full_value(cargo_value_factor: f64, quantity: f64) -> f64 {
    safe_sqrt(cargo_value_factor * quantity) * 10.0
}

/// Returns the order payout with optional on-time bonus (`Order_Pay`).
///
/// Preserves exact retail x87 NaN semantics: `late` uses `eq_or_unordered(late, 0.0)`
/// (`true` for `±0.0` and `NaN`), while `price > 0.0` is strict (`false` for `NaN`).
#[must_use]
#[inline]
pub fn order_pay(price: f64, order_kind: i32, late: f64, bonus: bool, bonus_factor: f64) -> f64 {
    let mut v = price;
    if bonus && eq_or_unordered(late, 0.0) && v > 0.0 && order_kind == ORDER_KIND_STANDARD {
        v *= bonus_factor;
    }
    v
}

/// Returns `order_pay(...) + (order_full_value(...) - order_value(...))` (`Order_PayTotal`).
#[allow(clippy::too_many_arguments)]
#[must_use]
#[inline]
pub fn order_pay_total(
    cargo_value_factor: f64,
    quantity: f64,
    remaining_fraction: f64,
    price: f64,
    order_kind: i32,
    late: f64,
    bonus: bool,
    bonus_factor: f64,
) -> f64 {
    let full = order_full_value(cargo_value_factor, quantity);
    let lost = full - order_value(cargo_value_factor, quantity, remaining_fraction);
    order_pay(price, order_kind, late, bonus, bonus_factor) + lost
}

/// Resolves the vehicle distance multiplier `k` used by [`order_set_price`].
///
/// - No player (sentinel/null): `115.0`
/// - Valid player with vehicle class `2` or `3`: `115.0`
/// - Valid player without a primary vehicle or with any other class: `40.0`
#[must_use]
#[inline]
pub const fn vehicle_pricing_rate(has_player: bool, vehicle_type: Option<i32>) -> f64 {
    if !has_player || matches!(vehicle_type, Some(2 | 3)) {
        HEAVY_VEHICLE_RATE
    } else {
        LIGHT_VEHICLE_RATE
    }
}

/// Computes and stores `order.price` (and lazily populates `order.route_cost`) matching `Order_SetPrice`.
///
/// Resolvers are called lazily ONLY when `eq_or_unordered(order.route_cost, 0.0)`:
/// 1. `resolve_unload_node()` is always invoked first; `None` emits `UnloadNodeMissing { line: 135 }`.
/// 2. If `order.src_town.is_some()`, `resolve_town_distance()` provides `order.route_cost`.
/// 3. Otherwise `resolve_unload_cost(order.pos, unload_node)` is invoked (even when `unload_node` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn order_set_price(
    order: &mut OrderRecord,
    cargo: CargoSpec,
    pricing: OrderPricingConfig,
    vehicle_rate: f64,
    direct: bool,
    urgent: bool,
    mut resolve_unload_node: impl FnMut() -> Option<i32>,
    mut resolve_town_distance: impl FnMut() -> f64,
    mut resolve_unload_cost: impl FnMut(PositionId, Option<i32>) -> f64,
    mut on_diag: impl FnMut(OrderDiagnostic),
) {
    let base =
        ((1.0 - cargo.discount_factor) + 0.2) * safe_sqrt(cargo.value_factor * order.quantity);
    if eq_or_unordered(order.route_cost, 0.0) {
        let node = resolve_unload_node();
        if node.is_none() {
            on_diag(OrderDiagnostic::UnloadNodeMissing { line: 135 });
        }
        if order.src_town.is_some() {
            order.route_cost = resolve_town_distance();
        } else {
            order.route_cost = resolve_unload_cost(order.pos, node);
        }
    }
    let mut r = ((order.route_cost * vehicle_rate) * 0.001 + base) * 3.0;
    if eq_or_unordered(order.quantity, 0.0) {
        r = 0.0;
    }
    if direct && order.order_kind != ORDER_KIND_STANDARD {
        r *= pricing.price_direct;
    }
    if urgent {
        r *= pricing.price_urgent;
    }
    if order.order_kind == ORDER_KIND_SPECIAL || (direct && !urgent) {
        r *= pricing.price_special;
    }
    order.price = r;
}

/// Computes `(margin, price, value)` and emits 0..=2 retail validation diagnostics (`Order_Margin`).
pub fn order_margin(
    order: &OrderRecord,
    cargo_value_factor: f64,
    done: f64,
    bonus: bool,
    bonus_factor: f64,
    mut on_diag: impl FnMut(OrderDiagnostic),
) -> OrderMarginResult {
    let value = order_value(cargo_value_factor, order.quantity, order.remaining_fraction);
    let value_out_of_range = value > MAX_ORDER_VALUE || lt_or_unordered(value, 0.0);
    if value_out_of_range {
        on_diag(OrderDiagnostic::ValueOutOfRange);
    }
    let price = order_pay(order.price, order.order_kind, done, bonus, bonus_factor);
    let margin = price - value;
    let negative_margin = lt_or_unordered(margin, MIN_ORDER_MARGIN);
    if negative_margin {
        on_diag(OrderDiagnostic::NegativeMargin);
    }
    OrderMarginResult {
        margin,
        price,
        value,
        value_out_of_range,
        negative_margin,
    }
}

/// Initializes an existing [`OrderRecord`] in place from `template`, `src_town`, `pos`, and `quantity`
/// (`Order_Init4715f0`), leaving `price` and `i136` untouched and emitting 0..=2 ordered diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn order_init_from_template(
    order: &mut OrderRecord,
    template: &OrderTemplate,
    src_town: Option<TownId>,
    pos: PositionId,
    quantity: f64,
    now: f64,
    mut resolve_unload_node: impl FnMut() -> Option<i32>,
    mut resolve_unload_cost: impl FnMut(PositionId, Option<i32>) -> f64,
    mut on_diag: impl FnMut(OrderDiagnostic),
) {
    order.cargo_id = template.cargo_id;
    order.slot_a = template.slot_a;
    order.slot_b = template.slot_b;
    order.dest_town = template.dest_town;
    order.order_kind = ORDER_KIND_STANDARD;
    order.deadline = now + template.duration;
    order.src_town = src_town;
    order.pos = pos;
    order.created = now;
    order.quantity = quantity;
    order.remaining_fraction = 1.0;
    if lt_or_unordered(quantity, 0.0) {
        on_diag(OrderDiagnostic::NegativeQuantity);
    }
    let node = resolve_unload_node();
    if node.is_none() {
        on_diag(OrderDiagnostic::UnloadNodeMissing { line: 248 });
    }
    order.route_cost = resolve_unload_cost(pos, node);
    order.route_duration = template.duration;
}

/// Computes `route_price_rate * route_len` for `order.route_duration` (`Order_CalcRoutePrice`).
///
/// Matches retail: computes the duration without emitting an unload-node diagnostic.
#[must_use]
#[inline]
pub fn order_calc_route_price(route_len: f64, route_price_rate: f64) -> f64 {
    route_price_rate * route_len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn construct_sets_exact_retail_defaults() {
        let o = OrderRecord::construct(123.5);
        assert_eq!(o.cargo_id, None);
        assert_eq!(o.slot_a, -1);
        assert_eq!(o.slot_b, -1);
        assert_eq!(o.dest_town, None);
        assert_eq!(o.src_town, None);
        assert_eq!(o.pos, PositionId::nowhere());
        assert_eq!(o.quantity, 0.0);
        assert_eq!(o.price, 0.0);
        assert_eq!(o.deadline, 1023.5);
        assert_eq!(o.created, 123.5);
        assert_eq!(o.route_duration, 900.0);
        assert_eq!(o.remaining_fraction, 1.0);
        assert_eq!(o.order_kind, 0);
        assert_eq!(o.route_cost, 0.0);
        assert_eq!(o.i136, -1);
    }

    #[test]
    fn value_full_value_pay_and_pay_total_match_retail() {
        // Normal & partial delivery
        assert_eq!(order_full_value(4.0, 9.0), 60.0);
        assert_eq!(order_value(4.0, 9.0, 0.25), 45.0);
        assert_eq!(order_value(4.0, 9.0, 1.0), 0.0);
        // Negative product clamped by safe_sqrt -> 0.0
        assert_eq!(order_full_value(4.0, -9.0), 0.0);
        assert_eq!(order_value(4.0, -9.0, 0.5), 0.0);

        // Order_Pay bonus gating (including -0.0, NaN late, non-positive/NaN price, kind != 1)
        assert_eq!(order_pay(200.0, 1, 0.0, true, 1.5), 300.0);
        assert_eq!(order_pay(200.0, 1, -0.0, true, 1.5), 300.0);
        assert_eq!(order_pay(200.0, 1, f64::NAN, true, 1.5), 300.0);
        assert_eq!(order_pay(200.0, 1, 0.5, true, 1.5), 200.0);
        assert_eq!(order_pay(200.0, 1, 0.0, false, 1.5), 200.0);
        assert_eq!(order_pay(200.0, 2, 0.0, true, 1.5), 200.0);
        assert_eq!(order_pay(0.0, 1, 0.0, true, 1.5), 0.0);
        assert_eq!(order_pay(-10.0, 1, 0.0, true, 1.5), -10.0);
        assert!(order_pay(f64::NAN, 1, 0.0, true, 1.5).is_nan());

        // Order_PayTotal = pay + (full - value)
        assert_eq!(
            order_pay_total(4.0, 9.0, 0.25, 200.0, 1, 0.0, true, 1.5),
            300.0 + (60.0 - 45.0)
        );
        assert_eq!(order_calc_route_price(250.0, 0.1), 25.0);
    }

    #[test]
    fn vehicle_pricing_rate_matches_retail_classes() {
        assert_eq!(vehicle_pricing_rate(false, None), 115.0);
        assert_eq!(vehicle_pricing_rate(false, Some(0)), 115.0);
        assert_eq!(vehicle_pricing_rate(true, None), 40.0);
        assert_eq!(vehicle_pricing_rate(true, Some(0)), 40.0);
        assert_eq!(vehicle_pricing_rate(true, Some(1)), 40.0);
        assert_eq!(vehicle_pricing_rate(true, Some(2)), 115.0);
        assert_eq!(vehicle_pricing_rate(true, Some(3)), 115.0);
        assert_eq!(vehicle_pricing_rate(true, Some(4)), 40.0);
    }

    #[test]
    fn set_price_lazy_resolution_multipliers_and_missing_node() {
        let cargo = CargoSpec {
            discount_factor: 0.3,
            value_factor: 4.0,
        };
        let cfg = OrderPricingConfig::RETAIL_DEFAULTS;

        // 1. Nonzero route_cost MUST skip all resolvers.
        let mut o = OrderRecord::construct(0.0);
        o.quantity = 9.0;
        o.route_cost = 200.0;
        o.order_kind = 2;
        let mut diags = Vec::new();
        order_set_price(
            &mut o,
            cargo,
            cfg,
            HEAVY_VEHICLE_RATE,
            true,
            true,
            || panic!("unload_node resolver must not run when route_cost != 0"),
            || panic!("town_distance resolver must not run when route_cost != 0"),
            |_, _| panic!("unload_cost resolver must not run when route_cost != 0"),
            |d| diags.push(d),
        );
        assert!(diags.is_empty());
        let expected_base: f64 = ((1.0 - 0.3) + 0.2) * 6.0;
        let expected: f64 = ((((200.0 * 115.0) * 0.001 + expected_base) * 3.0) * 1.2) * 1.5;
        assert_eq!(o.price.to_bits(), expected.to_bits());

        // 2. route_cost == 0.0 with src_town present still validates unload_node (line 135) then uses town matrix.
        let mut o2 = OrderRecord::construct(0.0);
        o2.quantity = 9.0;
        o2.src_town = Some(TownId::new(1));
        o2.order_kind = 1;
        let mut used_unload = false;
        let mut diags2 = Vec::new();
        order_set_price(
            &mut o2,
            cargo,
            cfg,
            LIGHT_VEHICLE_RATE,
            true,
            false,
            || None,
            || 500.0,
            |_, _| {
                used_unload = true;
                0.0
            },
            |d| diags2.push(d),
        );
        assert!(!used_unload);
        assert_eq!(o2.route_cost, 500.0);
        assert_eq!(
            diags2,
            vec![OrderDiagnostic::UnloadNodeMissing { line: 135 }]
        );
        // direct && order_kind == 1 skips price_direct, !urgent skips price_urgent, (direct && !urgent) applies price_special
        let expected2: f64 = (((500.0 * 40.0) * 0.001 + expected_base) * 3.0) * 4.0;
        assert_eq!(o2.price.to_bits(), expected2.to_bits());

        // 3. route_cost == NaN with src_town absent emits line 135 AND still calls resolve_unload_cost(pos, None).
        let mut o3 = OrderRecord::construct(0.0);
        o3.quantity = 9.0;
        o3.route_cost = f64::NAN;
        o3.order_kind = ORDER_KIND_SPECIAL;
        let mut seen_node = Some(99);
        let mut diags3 = Vec::new();
        order_set_price(
            &mut o3,
            cargo,
            cfg,
            LIGHT_VEHICLE_RATE,
            false,
            false,
            || None,
            || panic!("town distance must not be called when src_town is None"),
            |_, node| {
                seen_node = node;
                100.0
            },
            |d| diags3.push(d),
        );
        assert_eq!(seen_node, None);
        assert_eq!(o3.route_cost, 100.0);
        assert_eq!(
            diags3,
            vec![OrderDiagnostic::UnloadNodeMissing { line: 135 }]
        );
        let expected3: f64 = (((100.0 * 40.0) * 0.001 + expected_base) * 3.0) * 4.0;
        assert_eq!(o3.price.to_bits(), expected3.to_bits());

        // 4. quantity == 0.0 / -0.0 / NaN zeroes base price before multipliers (0 * NaN stays NaN).
        let mut o4 = OrderRecord::construct(0.0);
        o4.route_cost = 100.0;
        o4.quantity = -0.0;
        order_set_price(
            &mut o4,
            cargo,
            cfg,
            HEAVY_VEHICLE_RATE,
            true,
            true,
            || Some(0),
            || 0.0,
            |_, _| 0.0,
            |_| {},
        );
        assert_eq!(o4.price, 0.0);

        // quantity == NaN triggers eq_or_unordered(quantity, 0.0) reset to 0.0 before multipliers
        let mut o5 = OrderRecord::construct(0.0);
        o5.route_cost = 100.0;
        o5.quantity = f64::NAN;
        order_set_price(
            &mut o5,
            cargo,
            cfg,
            HEAVY_VEHICLE_RATE,
            true,
            true,
            || Some(0),
            || 0.0,
            |_, _| 0.0,
            |_| {},
        );
        assert_eq!(o5.price, 0.0);

        // 0.0 * NaN multiplier still yields NaN
        let mut o6 = OrderRecord::construct(0.0);
        o6.route_cost = 100.0;
        o6.quantity = f64::NAN;
        let mut nan_cfg = cfg;
        nan_cfg.price_urgent = f64::NAN;
        order_set_price(
            &mut o6,
            cargo,
            nan_cfg,
            HEAVY_VEHICLE_RATE,
            false,
            true,
            || Some(0),
            || 0.0,
            |_, _| 0.0,
            |_| {},
        );
        assert!(o6.price.is_nan());
    }

    #[test]
    fn margin_thresholds_and_dual_diagnostics_match_retail() {
        let mut o = OrderRecord::construct(0.0);
        o.quantity = 4.0;
        o.remaining_fraction = 0.0;
        o.order_kind = ORDER_KIND_STANDARD;

        // Exact boundary v == 1e8 (allowed) with margin == 0.0
        // sqrt(1e14 * 1.0) * 10 = 1e8
        o.quantity = 1.0;
        o.price = 1e8;
        let mut diags = Vec::new();
        let res = order_margin(&o, 1e14, 1.0, false, 1.5, |d| diags.push(d));
        assert_eq!(res.value, 1e8);
        assert!(!res.value_out_of_range);
        assert!(!res.negative_margin);
        assert!(diags.is_empty());

        // Exact boundary d == -1e-8 (allowed) and d < -1e-8 (rejected)
        o.quantity = 0.0;
        o.price = -1e-8;
        let mut diags_edge = Vec::new();
        let res_edge = order_margin(&o, 1.0, 1.0, false, 1.5, |d| diags_edge.push(d));
        assert!(!res_edge.value_out_of_range);
        assert!(!res_edge.negative_margin);
        assert!(diags_edge.is_empty());

        o.price = -2e-8;
        let mut diags_neg = Vec::new();
        let res_neg = order_margin(&o, 1.0, 1.0, false, 1.5, |d| diags_neg.push(d));
        assert!(!res_neg.value_out_of_range);
        assert!(res_neg.negative_margin);
        assert_eq!(diags_neg, vec![OrderDiagnostic::NegativeMargin]);

        // v == -0.0 is >= 0.0 -> allowed
        o.quantity = -0.0;
        o.price = 0.0;
        let mut diags_zero = Vec::new();
        let res_zero = order_margin(&o, 1.0, 0.0, true, 1.5, |d| diags_zero.push(d));
        assert!(!res_zero.value_out_of_range);
        assert!(!res_zero.negative_margin);
        assert!(diags_zero.is_empty());

        // v = NaN triggers BOTH line 187 and line 201 in exact order!
        o.quantity = f64::NAN;
        o.price = 100.0;
        let mut dual = Vec::new();
        let res_nan = order_margin(&o, 1.0, 0.0, true, 1.5, |d| dual.push(d));
        assert!(res_nan.value_out_of_range);
        assert!(res_nan.negative_margin);
        assert_eq!(
            dual,
            vec![
                OrderDiagnostic::ValueOutOfRange,
                OrderDiagnostic::NegativeMargin
            ]
        );
        assert_eq!(dual[0].to_ai_diagnostic("").line, 187);
        assert_eq!(dual[1].to_ai_diagnostic("").line, 201);

        // v > 1e8 and margin < -1e-8 also triggers both
        o.quantity = 2.0;
        o.price = 10.0;
        let mut dual2 = Vec::new();
        let res_big = order_margin(&o, 1e14, 1.0, false, 1.5, |d| dual2.push(d));
        assert!(res_big.value_out_of_range);
        assert!(res_big.negative_margin);
        assert_eq!(
            dual2,
            vec![
                OrderDiagnostic::ValueOutOfRange,
                OrderDiagnostic::NegativeMargin
            ]
        );
    }

    #[test]
    fn init_from_template_mutates_in_place_and_emits_dual_diagnostics() {
        let mut o = OrderRecord::construct(10.0);
        o.price = 777.5;
        o.i136 = 42;

        let tmpl = OrderTemplate {
            cargo_id: Some(CargoId::new(3)),
            slot_a: 11,
            slot_b: 22,
            dest_town: Some(TownId::new(5)),
            timestamp: 100.0,
            duration: 450.0,
        };
        let pos = PositionId::init(4, 8, 0.5);

        // Negative quantity + missing unload node -> emits 244 then 248, still calls resolve_unload_cost(pos, None)
        let mut diags = Vec::new();
        let mut called_with = Some(123);
        order_init_from_template(
            &mut o,
            &tmpl,
            Some(TownId::new(2)),
            pos,
            -0.5,
            50.0,
            || None,
            |p, node| {
                assert_eq!(p, pos);
                called_with = node;
                88.25
            },
            |d| diags.push(d),
        );
        assert_eq!(called_with, None);
        assert_eq!(
            diags,
            vec![
                OrderDiagnostic::NegativeQuantity,
                OrderDiagnostic::UnloadNodeMissing { line: 248 }
            ]
        );
        assert_eq!(diags[0].to_ai_diagnostic("").code, 512);
        assert_eq!(diags[1].to_ai_diagnostic("TownA").arg_a, "TownA");
        assert_eq!(o.cargo_id, Some(CargoId::new(3)));
        assert_eq!(o.slot_a, 11);
        assert_eq!(o.slot_b, 22);
        assert_eq!(o.dest_town, Some(TownId::new(5)));
        assert_eq!(o.src_town, Some(TownId::new(2)));
        assert_eq!(o.order_kind, ORDER_KIND_STANDARD);
        assert_eq!(o.deadline, 500.0);
        assert_eq!(o.created, 50.0);
        assert_eq!(o.quantity, -0.5);
        assert_eq!(o.remaining_fraction, 1.0);
        assert_eq!(o.route_cost, 88.25);
        assert_eq!(o.route_duration, 450.0);
        // Untouched fields preserved!
        assert_eq!(o.price, 777.5);
        assert_eq!(o.i136, 42);

        // q == -0.0 is >= 0.0 -> no NegativeQuantity diagnostic; q == NaN -> triggers NegativeQuantity
        let mut diags_neg0 = Vec::new();
        order_init_from_template(
            &mut o,
            &tmpl,
            None,
            pos,
            -0.0,
            60.0,
            || Some(7),
            |_, node| {
                assert_eq!(node, Some(7));
                10.0
            },
            |d| diags_neg0.push(d),
        );
        assert!(diags_neg0.is_empty());

        let mut diags_nan = Vec::new();
        order_init_from_template(
            &mut o,
            &tmpl,
            None,
            pos,
            f64::NAN,
            60.0,
            || Some(7),
            |_, _| 10.0,
            |d| diags_nan.push(d),
        );
        assert_eq!(diags_nan, vec![OrderDiagnostic::NegativeQuantity]);
    }
}
