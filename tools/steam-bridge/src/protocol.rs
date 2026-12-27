//! Line-based UTF-8 ASCII protocol between `openkor-app` and `openkor-steam-bridge`.

use std::io::{self, Write};

/// Steamworks App ID for *Hard Truck 2: King of the Road*.
pub const DEFAULT_APP_ID: u32 = 4_487_840;

/// All 31 canonical achievement identifiers in deterministic sorted order (App ID `4487840`).
pub const KNOWN_ACHIEVEMENTS: &[&str] = &[
    "ACH_BIG_PROFIT_10K",
    "ACH_BIG_PROFIT_5K",
    "ACH_BUY_GAZELLE_1C",
    "ACH_BUY_PETERBILT",
    "ACH_CASH_1M",
    "ACH_CASH_250K",
    "ACH_CASH_500K",
    "ACH_CASH_50K",
    "ACH_DELIVER_10",
    "ACH_DELIVER_100",
    "ACH_DELIVER_50",
    "ACH_DELIVER_AS_LEADER",
    "ACH_DELIVER_FIRST",
    "ACH_DIAMOND_RUN",
    "ACH_LAW_ABIDING",
    "ACH_MAFIA_PAID_OFF",
    "ACH_MAX_CASH",
    "ACH_MONOPOLY_ON_ZIL",
    "ACH_NEW_GAME",
    "ACH_PENTIUM_DESTROYED",
    "ACH_PERFECT_TRIP",
    "ACH_PICKUP_10",
    "ACH_PICKUP_100",
    "ACH_PICKUP_50",
    "ACH_PICKUP_FIRST",
    "ACH_RACE_WON",
    "ACH_SPEED_88MPH",
    "ACH_TANKER_BOOM",
    "ACH_THREE_ORDERS",
    "ACH_TWO_ORDERS",
    "ACH_USED_CAR_SERVICED",
];

/// All 4 cumulative statistic keys (App ID `4487840`).
pub const KNOWN_STATS: &[&str] = &[
    "stat_pickups",
    "stat_deliveries",
    "stat_total_earned",
    "stat_peak_cash",
];

/// Thresholds mirrored from `king_enhanced/src/game/achievements/Achievements.cpp`.
pub const PICKUP_THRESHOLDS: &[(i32, &str)] = &[
    (1, "ACH_PICKUP_FIRST"),
    (10, "ACH_PICKUP_10"),
    (50, "ACH_PICKUP_50"),
    (100, "ACH_PICKUP_100"),
];
pub const DELIVERY_THRESHOLDS: &[(i32, &str)] = &[
    (1, "ACH_DELIVER_FIRST"),
    (10, "ACH_DELIVER_10"),
    (50, "ACH_DELIVER_50"),
    (100, "ACH_DELIVER_100"),
];
pub const EARNED_THRESHOLDS: &[(i32, &str)] = &[
    (50_000, "ACH_CASH_50K"),
    (250_000, "ACH_CASH_250K"),
    (500_000, "ACH_CASH_500K"),
    (1_000_000, "ACH_CASH_1M"),
];

/// Returns threshold achievements associated with a cumulative statistic key.
#[must_use]
pub fn stat_thresholds(stat: &str) -> &'static [(i32, &'static str)] {
    if stat.eq_ignore_ascii_case("stat_pickups") {
        PICKUP_THRESHOLDS
    } else if stat.eq_ignore_ascii_case("stat_deliveries") {
        DELIVERY_THRESHOLDS
    } else if stat.eq_ignore_ascii_case("stat_total_earned") {
        EARNED_THRESHOLDS
    } else {
        &[]
    }
}

/// Command received from `openkor-app` over `stdin`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BridgeCommand {
    Unlock(String),
    Add { stat: String, delta: i32 },
    Raise { stat: String, value: i32 },
    Quit,
}

fn is_valid_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Parses one newline-delimited protocol command from `stdin`.
#[must_use]
pub fn parse_command(line: &str) -> Option<BridgeCommand> {
    let mut parts = line.split_ascii_whitespace();
    let verb = parts.next()?;
    if verb.eq_ignore_ascii_case("QUIT") {
        return parts.next().is_none().then_some(BridgeCommand::Quit);
    }
    if verb.eq_ignore_ascii_case("UNLOCK") {
        let code = parts.next()?;
        if parts.next().is_some() || !is_valid_token(code) {
            return None;
        }
        return Some(BridgeCommand::Unlock(code.to_owned()));
    }
    if verb.eq_ignore_ascii_case("ADD") {
        let stat = parts.next()?;
        let delta_str = parts.next()?;
        if parts.next().is_some() || !is_valid_token(stat) {
            return None;
        }
        let delta = delta_str.parse::<i32>().ok()?;
        if delta <= 0 {
            return None;
        }
        return Some(BridgeCommand::Add {
            stat: stat.to_owned(),
            delta,
        });
    }
    if verb.eq_ignore_ascii_case("RAISE") {
        let stat = parts.next()?;
        let val_str = parts.next()?;
        if parts.next().is_some() || !is_valid_token(stat) {
            return None;
        }
        let value = val_str.parse::<i32>().ok()?;
        if value <= 0 {
            return None;
        }
        return Some(BridgeCommand::Raise {
            stat: stat.to_owned(),
            value,
        });
    }
    None
}

/// Strips CR/LF and control characters from single-line diagnostic payloads.
#[must_use]
pub fn sanitize_single_line(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c == '\r' || c == '\n' || c.is_control() {
                ' '
            } else {
                c
            }
        })
        .collect::<String>()
        .trim()
        .to_owned()
}

#[must_use]
pub fn format_snap_ach(code: &str) -> String {
    format!("SNAP_ACH {}", sanitize_single_line(code))
}

#[must_use]
pub fn format_snap_stat(stat: &str, value: i32) -> String {
    format!("SNAP_STAT {} {value}", sanitize_single_line(stat))
}

#[must_use]
pub fn format_ready(detail: &str) -> String {
    let clean = sanitize_single_line(detail);
    if clean.is_empty() {
        "READY".to_owned()
    } else {
        format!("READY {clean}")
    }
}

#[must_use]
pub fn format_unavailable(reason: &str) -> String {
    let clean = sanitize_single_line(reason);
    if clean.is_empty() {
        "UNAVAILABLE".to_owned()
    } else {
        format!("UNAVAILABLE {clean}")
    }
}

/// Writes one line and flushes, returning `Ok(false)` on broken pipe so the helper can exit cleanly.
pub fn write_protocol_line(out: &mut impl Write, line: &str) -> io::Result<bool> {
    let res = writeln!(out, "{line}").and_then(|()| out.flush());
    match res {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(false),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_command_handles_valid_and_invalid_lines() {
        assert_eq!(
            parse_command("UNLOCK ACH_DELIVER_FIRST\n"),
            Some(BridgeCommand::Unlock("ACH_DELIVER_FIRST".to_owned()))
        );
        assert_eq!(
            parse_command("ADD stat_deliveries 1\r\n"),
            Some(BridgeCommand::Add {
                stat: "stat_deliveries".to_owned(),
                delta: 1,
            })
        );
        assert_eq!(
            parse_command("RAISE stat_peak_cash 132229"),
            Some(BridgeCommand::Raise {
                stat: "stat_peak_cash".to_owned(),
                value: 132_229,
            })
        );
        assert_eq!(parse_command("QUIT"), Some(BridgeCommand::Quit));
        assert_eq!(parse_command("quit  "), Some(BridgeCommand::Quit));

        // Reject malformed, non-positive, or trailing tokens
        assert_eq!(parse_command(""), None);
        assert_eq!(parse_command("UNLOCK"), None);
        assert_eq!(parse_command("UNLOCK ACH_A EXTRA"), None);
        assert_eq!(parse_command("UNLOCK bad/token"), None);
        assert_eq!(parse_command("ADD stat_deliveries 0"), None);
        assert_eq!(parse_command("ADD stat_deliveries -5"), None);
        assert_eq!(parse_command("RAISE stat_peak_cash 0"), None);
        assert_eq!(parse_command("RAISE stat_peak_cash notanint"), None);
        assert_eq!(parse_command("QUIT extra"), None);
        assert_eq!(parse_command("UNKNOWN foo"), None);
    }

    #[test]
    fn formatters_sanitize_newlines_and_control_chars() {
        assert_eq!(format_snap_ach("ACH_NEW_GAME"), "SNAP_ACH ACH_NEW_GAME");
        assert_eq!(
            format_snap_stat("stat_deliveries", 47),
            "SNAP_STAT stat_deliveries 47"
        );
        assert_eq!(format_ready("/path/to/lib\nfoo"), "READY /path/to/lib foo");
        assert_eq!(
            format_unavailable("steam\r\nnot running"),
            "UNAVAILABLE steam  not running"
        );
    }

    #[test]
    fn known_achievements_are_31_unique_and_sorted() {
        assert_eq!(KNOWN_ACHIEVEMENTS.len(), 31);
        for w in KNOWN_ACHIEVEMENTS.windows(2) {
            assert!(w[0] < w[1], "not strictly sorted: {} >= {}", w[0], w[1]);
        }
    }
}
