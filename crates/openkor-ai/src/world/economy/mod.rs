//! Pure-Rust driver lifecycle helpers, town/merchandise/vehicle calculators and selectors,
//! typed world/order/player/bribe/vehicle-order queries, and self-contained cargo/law
//! mutations on [`crate::world::AiWorld`].
//!
//! Mirrors `src/ai/ai_drivers.cpp`, `src/ai/ai_traffic.cpp`, and `src/ai/ai_world.cpp`
//! strictly without `unsafe`, `std::fs`, `HashMap`/`HashSet` iteration
//! order dependence, or C++ memory layouts.

use openkor_math::{DVec3, safe_sqrt};
use openkor_road::{PositionId, SubtractiveRng};

use crate::ge_or_unordered;
use crate::ids::{CargoId, TownId};
use crate::orders::{OrderPricingConfig, OrderRecord};
use crate::world::types::PlayerOrder;

mod law_orders;
mod players;
mod queries;
#[cfg(test)]
mod tests;

/// Retail on-time delivery bonus multiplier ( = `1.5`, `BonusFactor`).
const ORDER_BONUS_FACTOR: f64 = OrderPricingConfig::RETAIL_DEFAULTS.bonus_factor;

/// Retail `Player_Hire` advance fee multiplier (`g_hd64b780`).
const HIRE_FEE_MULTIPLIER: f64 = 10.0;

/// Upper bound on retry loops that would loop forever on synthetic empty/disconnected test graphs.
pub(crate) const SYNTHETIC_GRAPH_MAX_RETRIES: usize = 4096;

/// Formats a single integer placeholder (`%d`/`%i`/`%u`) in a retail `ms.sch` template.
pub(crate) fn format_c_i32(fmt: &str, value: i32) -> String {
    let bytes = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len() + 16);
    let mut i = 0;
    let mut used = false;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'%' {
                out.push('%');
                i += 2;
                continue;
            }
            if !used {
                let mut j = i + 1;
                while j < bytes.len()
                    && matches!(
                        bytes[j],
                        b'-' | b'+' | b' ' | b'#' | b'0'..=b'9' | b'.' | b'l'
                    )
                {
                    j += 1;
                }
                if j < bytes.len() && matches!(bytes[j], b'd' | b'i' | b'u') {
                    if bytes[j] == b'u' {
                        out.push_str(&(value as u32).to_string());
                    } else {
                        out.push_str(&value.to_string());
                    }
                    used = true;
                    i = j + 1;
                    continue;
                }
            }
        }
        let Some(ch) = fmt[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Formats a single floating-point placeholder (`%f`/`%.Nf`/`%g`/`%G`) in a retail `ms.sch` template.
pub(crate) fn format_c_f64(fmt: &str, value: f64) -> String {
    let bytes = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len() + 24);
    let mut i = 0;
    let mut used = false;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'%' {
                out.push('%');
                i += 2;
                continue;
            }
            if !used {
                let mut j = i + 1;
                while j < bytes.len() && matches!(bytes[j], b'-' | b'+' | b' ' | b'#' | b'0') {
                    j += 1;
                }
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let mut prec: Option<usize> = None;
                if j < bytes.len() && bytes[j] == b'.' {
                    j += 1;
                    let start = j;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    prec = fmt[start..j].parse::<usize>().ok().or(Some(0));
                }
                while j < bytes.len() && bytes[j] == b'l' {
                    j += 1;
                }
                if j < bytes.len() && matches!(bytes[j], b'f' | b'F' | b'g' | b'G') {
                    let spec = bytes[j];
                    match spec {
                        b'f' | b'F' => {
                            let p = prec.unwrap_or(6);
                            out.push_str(&format!("{value:.p$}"));
                        }
                        _ => {
                            out.push_str(&format_c_general(value, prec.unwrap_or(6)));
                        }
                    }
                    used = true;
                    i = j + 1;
                    continue;
                }
            }
        }
        let Some(ch) = fmt[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn format_c_general(value: f64, prec: usize) -> String {
    if !value.is_finite() {
        return format!("{value}");
    }
    let sig = prec.max(1);
    let abs = value.abs();
    if abs == 0.0 {
        return if value.is_sign_negative() {
            "-0".to_owned()
        } else {
            "0".to_owned()
        };
    }
    let exp = abs.log10().floor() as i32;
    if exp < -4 || exp >= sig as i32 {
        let frac = sig.saturating_sub(1);
        let raw = format!("{value:.frac$e}");
        if let Some((mant, exp_part)) = raw.split_once('e') {
            let trimmed = trim_decimal_zeros(mant);
            let exp_val: i32 = exp_part.parse().unwrap_or(0);
            format!("{trimmed}e{exp_val:+03}")
        } else {
            raw
        }
    } else {
        let frac = ((sig as i32) - 1 - exp).max(0) as usize;
        let raw = format!("{value:.frac$}");
        trim_decimal_zeros(&raw).to_owned()
    }
}

fn trim_decimal_zeros(s: &str) -> &str {
    if !s.contains('.') {
        return s;
    }
    let trimmed = s.trim_end_matches('0');
    trimmed.strip_suffix('.').unwrap_or(trimmed)
}

#[inline]
pub(crate) fn vec3_dist(a: DVec3, b: DVec3) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    safe_sqrt((dy * dy + dz * dz) + dx * dx)
}

#[inline]
pub(crate) fn format_position_id(pos: PositionId) -> String {
    format!(
        "({} {} {} {} {:x})",
        pos.road,
        format_c_general(pos.t, 6),
        pos.segment,
        pos.object,
        pos.flags
    )
}

/// Retail `AI_BaseDistance` : distance to the nearer of the two map bases.
#[must_use]
pub fn ai_base_distance(p: DVec3) -> f64 {
    let d1 = vec3_dist(p, DVec3::new(-1720.0, 3950.0, 3.0));
    let d2 = vec3_dist(p, DVec3::new(-3000.0, -4715.0, 20.0));
    if !ge_or_unordered(d1, d2) { d1 } else { d2 }
}

/// Retail `AI_BaseFactor` (`ai_world.cpp:2229`).
#[must_use]
pub fn ai_base_factor(x: f32, y: f32, z: f32) -> f64 {
    let p = DVec3::new(f64::from(x), f64::from(y), f64::from(z));
    let v = ((ai_base_distance(p) * 0.00025 + 1.0) * 20.0 + 1.0) - 1.0;
    f64::from(v as i32) * 0.1
}

/// Retail `Bribe_Round` (`ai_world.cpp:8903`): rounds up to 1–2 leading digits.
#[must_use]
pub(crate) fn bribe_round(s: f64) -> f64 {
    if !s.is_finite() {
        return 0.0;
    }
    let mut d = if s > 0.0 {
        (s.log10() - 0.302).clamp(0.0, 2.0) as i32
    } else {
        0
    };
    let mut m = 1i32;
    while d > 0 {
        m *= 10;
        d -= 1;
    }
    let md = f64::from(m);
    ((md + s - 1.0) / md).trunc() * md
}

/// Advances a 55-word Knuth subtractive RNG and returns the raw `u32` (`AiRandom`).
#[inline]
pub(crate) fn rng_next_raw(rng: &mut SubtractiveRng) -> u32 {
    rng.index1 = rng.index1.wrapping_add(1) % 55;
    rng.index2 = rng.index2.wrapping_add(1) % 55;
    let i1 = rng.index1 as usize;
    let i2 = rng.index2 as usize;
    rng.table[i1] = rng.table[i1].wrapping_sub(rng.table[i2]);
    rng.table[i1]
}

/// Seeds a local `openkor_road::SubtractiveRng` from `seed` (`Rng_Seed_Impl`).
#[inline]
pub(crate) fn rng_from_seed(seed: u32) -> SubtractiveRng {
    let (table, index1, index2) = openkor_script::SubtractiveRng::new(seed).into_raw_parts();
    SubtractiveRng {
        table,
        index1,
        index2,
    }
}

/// Retail `PickRandom` over a candidate slice using a `SubtractiveRng`.
///
/// Always advances `rng` via `next_mod(len)` whenever `len >= 1` (even when `len == 1`).
pub(crate) fn pick_random<T: Copy>(candidates: &[T], rng: &mut SubtractiveRng) -> Option<T> {
    if candidates.is_empty() {
        return None;
    }
    let idx = rng.next_mod(candidates.len() as u32)? as usize;
    Some(candidates[idx])
}

pub(crate) fn player_order_to_record(ord: &PlayerOrder) -> OrderRecord {
    OrderRecord {
        cargo_id: CargoId::from_raw(ord.cargo_id),
        slot_a: ord.slot_a,
        slot_b: ord.slot_b,
        dest_town: TownId::from_raw(ord.dest_town),
        src_town: TownId::from_raw(ord.src_town),
        pos: ord.pos,
        quantity: ord.quantity,
        price: ord.price,
        deadline: ord.deadline,
        created: ord.created,
        route_duration: ord.route_duration,
        remaining_fraction: ord.remaining_fraction,
        order_kind: ord.order_kind,
        route_cost: ord.route_cost,
        i136: ord.seen_flag,
    }
}

pub(crate) fn record_to_player_order(rec: &OrderRecord) -> PlayerOrder {
    PlayerOrder {
        cargo_id: CargoId::to_raw(rec.cargo_id),
        dest_town: TownId::to_raw(rec.dest_town),
        src_town: TownId::to_raw(rec.src_town),
        pos: rec.pos,
        quantity: rec.quantity,
        price: rec.price,
        remaining_fraction: rec.remaining_fraction,
        deadline: rec.deadline,
        created: rec.created,
        route_duration: rec.route_duration,
        order_kind: rec.order_kind,
        route_cost: rec.route_cost,
        player_refs: Vec::new(),
        ref_count: 0,
        slot_a: rec.slot_a,
        slot_b: rec.slot_b,
        seen_flag: rec.i136,
    }
}
