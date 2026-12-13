//! Pure-Rust declarative `.scn` scenario parser and pager CP1251 encoder
//! matching `src/engine/scenario_core.h`.

use std::borrow::Cow;
use std::fmt;

use openkor_formats::cp1251;
use openkor_vfs::Vfs;

use crate::{OracleError, read_vfs_bounded};

/// Maximum number of steps allowed in one declarative scenario (matches `SCN_MAX_STEPS`).
pub const SCN_MAX_STEPS: usize = 2048;
/// Default approach backoff distance (meters) before base/warehouse unload trigger.
pub const SCN_DEFAULT_APPROACH_M: f32 = 16.0;
/// Maximum byte capacity of `ScnCommand::text` including NUL terminator in C (`SCN_TEXT_CAP`).
pub const SCN_TEXT_CAP: usize = 128;
/// Maximum tokens extracted per scenario line (matches `toks[10]` in `scenario_core.h`).
pub const SCN_MAX_TOKENS: usize = 10;
/// Maximum `.scn` file size loaded from VFS (`256 KiB`, matching `scenario.cpp`).
pub const MAX_SCN_BYTES: usize = 256 * 1024;

/// Scenario opcode enum matching `enum ScnOp` in `src/engine/scenario_core.h` (`0..=57`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScnOp {
    #[default]
    None = 0,
    StartNewGame = 1,
    WaitWorld = 2,
    WaitFrames = 3,
    WaitUntil = 4,
    Assert = 5,
    AssertNot = 6,
    Log = 7,
    Section = 8,
    Quit = 9,

    // Vehicle, trailer & physics
    SetVehicle = 10,
    AttachTrailer = 11,
    DetachTrailer = 12,
    SpawnTrailerAhead = 13,
    SetSpeedKmh = 14,
    BoostKmh = 15,
    StopCar = 16,
    PlaceOnRoad = 17,
    RepairAll = 18,
    RefuelFull = 19,
    InstallUpgrades = 20,
    SetGodMode = 21,
    SetInfFuel = 22,
    SetIgnorePolice = 23,
    SetRevealMap = 24,

    // Teleport & navigation
    TpXyz = 25,
    TpTown = 26,
    TpOrderDest = 27,
    DumpWorldInfo = 28,

    // AI, law enforcement, helicopter, mafia, explosions & 911
    ClearTraffic = 29,
    ClearPolice = 30,
    TriggerWanted = 31,
    SummonCopter = 32,
    CopterChase = 33,
    SummonAi = 34,
    CallMafia = 35,
    IgniteTarget = 36,
    Call911 = 37,
    RecoverWrecked = 38,
    RestartWrecked = 39,

    // Economy, cargo, drivers & saves
    SetMoney = 40,
    AddMoney = 41,
    MarkMoney = 42,
    MarkWear = 43,
    GrantLicenses = 44,
    TakeCargo = 45,
    DeliverCargo = 46,
    DropCargo = 47,
    HireDriver = 48,
    SaveGame = 49,

    // Input, UI, radio & environment
    KeyTap = 50,
    KeyDown = 51,
    KeyUp = 52,
    RadioCmd = 53,
    RadioMsg = 54,
    SetTime = 55,
    SetWeather = 56,
    SetCamera = 57,

    // Scenario Suite v2 extensions (navigation, cleanup, hazards, AI truckers, sweeps, snapshots, hot reload)
    TpToward = 58,
    FaceXyz = 59,
    TpWarehouse = 60,
    Cleanup = 61,
    SpawnMineAhead = 62,
    SpawnSpikesAhead = 63,
    SpawnAiTrucker = 64,
    SweepVehicles = 65,
    SweepBases = 66,
    SweepWarehouses = 67,
    SweepWeatherTime = 68,
    Snapshot = 69,
    ReloadSave = 70,
}

/// Scenario condition enum matching `enum ScnCond` in `src/engine/scenario_core.h` (`0..=27`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScnCond {
    #[default]
    None = 0,
    WorldActive = 1,
    HasTrailer = 2,
    TargetExploded = 3,
    PlayerDamaged = 4,
    PlayerInWater = 5,
    SpeedGt = 6,
    SpeedLt = 7,
    Wanted = 8,
    CopterPresent = 9,
    CopterChasing = 10,
    PoliceNear = 11,
    MafiaNear = 12,
    HasCargo = 13,
    MoneyGt = 14,
    MoneyIncreased = 15,
    DriversGt = 16,
    UiF1 = 17,
    UiF2 = 18,
    UiF3 = 19,
    UiF4 = 20,
    UiRadio = 21,
    UiMap = 22,
    UiPaused = 23,
    UiWrecked = 24,
    TirePunctured = 25,
    MineExploded = 26,
    NearXyz = 27,
}

/// AI spawn role matching `enum ScnAiRole` in `src/engine/scenario_core.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScnAiRole {
    Traffic = 2,
    Police = 5,
    Mafia = 6,
}

/// Parsed single command matching `struct ScnCommand`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScnCommand {
    pub op: ScnOp,
    pub cond: ScnCond,
    pub line: i32,
    pub i0: i32,
    pub i1: i32,
    pub f0: f32,
    pub f1: f32,
    pub f2: f32,
    pub f3: f32,
    pub d0: f64,
    pub b0: bool,
    pub text: String,
}

/// Parsed declarative scenario script.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScnScript {
    pub name: String,
    pub steps: Vec<ScnCommand>,
}

/// Syntax error returned by [`parse_line`] / [`load_from_text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScnParseError {
    pub line: i32,
    pub message: String,
}

impl fmt::Display for ScnParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ScnParseError {}

/// Truncates `s` to at most `max_bytes` bytes without splitting a UTF-8 codepoint (MSRV 1.85).
#[must_use]
pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Decodes raw `.scn` bytes at IO/FFI boundaries: UTF-8 fast-path with CP1251 fallback.
#[must_use]
pub fn decode_scn_bytes(bytes: &[u8]) -> Cow<'_, str> {
    match std::str::from_utf8(bytes) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(cp1251::decode_cp1251(bytes)),
    }
}

/// Converts UTF-8 (or raw CP1251) bytes to CP1251 for retail HT2 pager/UI fonts.
///
/// Validates the entire slice as UTF-8 up front: valid UTF-8 delegates to
/// [`openkor_formats::cp1251::encode_cp1251_pager`] (`Ё/ё -> Е/е`, `«/» -> "`,
/// `–/— -> -`, `№ -> #`), while non-UTF-8 (already CP1251) byte slices are
/// preserved verbatim so CP1251 pairs like `Лёд` (`0xCB 0xB8 0xE4`) or `ТЕСТ»`
/// (`0xD2 0xBB`) are never misdecoded as 2-byte UTF-8 sequences.
#[must_use]
pub fn utf8_or_cp1251_to_pager_cp1251(bytes: &[u8]) -> Vec<u8> {
    match std::str::from_utf8(bytes) {
        Ok(s) => cp1251::encode_cp1251_pager(s),
        Err(_) => bytes.to_vec(),
    }
}

/// Tokenizes one `.scn` line matching `Scn_TokenizeLine`:
/// - up to `max_toks` tokens, each truncated to `SCN_TEXT_CAP - 1` bytes on a UTF-8 boundary;
/// - `"..."` quoted tokens unescape ONLY `\"` (not `\\`), unclosed quote runs to EOL;
/// - outside quotes, `#` or `//` starts a comment even mid-token; `"` mid-token is literal.
#[must_use]
pub fn tokenize_line(line: &str, max_toks: usize) -> Vec<String> {
    let mut toks = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() && toks.len() < max_toks {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        if i >= bytes.len()
            || bytes[i] == b'#'
            || (bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/'))
        {
            break;
        }
        let mut raw = Vec::new();
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() && !matches!(bytes[i], b'"' | b'\r' | b'\n') {
                if bytes[i] == b'\\' && bytes.get(i + 1) == Some(&b'"') {
                    i += 1;
                }
                raw.push(bytes[i]);
                i += 1;
            }
            if bytes.get(i) == Some(&b'"') {
                i += 1;
            }
        } else {
            while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                if bytes[i] == b'#' || (bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/')) {
                    break;
                }
                raw.push(bytes[i]);
                i += 1;
            }
        }
        // `line` is valid UTF-8 and we only split on ASCII delimiters, so `raw` is always valid UTF-8.
        let tok_full = String::from_utf8(raw).unwrap_or_default();
        let tok = truncate_utf8_bytes(&tok_full, SCN_TEXT_CAP - 1).to_string();
        toks.push(tok);
    }
    toks
}

/// C `atoi`-compatible prefix integer parser for scenario numeric arguments.
fn parse_c_i32(tok: &str) -> i32 {
    let s = tok.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let digit_end = rest
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(rest.len());
    if digit_end == 0 {
        return 0;
    }
    let digits = &rest[..digit_end];
    let mut acc: i64 = 0;
    for b in digits.bytes() {
        acc = acc.saturating_mul(10).saturating_add(i64::from(b - b'0'));
        if acc > i64::from(i32::MAX) + 1 {
            break;
        }
    }
    if neg {
        (-acc).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    } else {
        acc.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }
}

/// C `atof`-compatible prefix float parser for scenario numeric arguments.
fn parse_c_f64(tok: &str) -> f64 {
    let s = tok.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    if matches!(bytes.get(i), Some(b'+' | b'-')) {
        i += 1;
    }
    let mut has_digits = false;
    while matches!(bytes.get(i), Some(b'0'..=b'9')) {
        has_digits = true;
        i += 1;
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        while matches!(bytes.get(i), Some(b'0'..=b'9')) {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return 0.0;
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        let exp_start = i;
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let digits_start = i;
        while matches!(bytes.get(i), Some(b'0'..=b'9')) {
            i += 1;
        }
        if i == digits_start {
            i = exp_start;
        }
    }
    s[..i].parse::<f64>().unwrap_or(0.0)
}

/// C `strtol(s, NULL, 0)`-compatible 64-bit prefix parser for `vk_<num>`.
fn parse_c_strtol_base0(tok: &str) -> i64 {
    let s = tok.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let (radix, body) =
        if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            if hex.bytes().next().is_some_and(|b| b.is_ascii_hexdigit()) {
                (16u32, hex)
            } else {
                return 0;
            }
        } else if rest.starts_with('0') {
            (8u32, rest)
        } else {
            (10u32, rest)
        };
    let mut acc: i64 = 0;
    for b in body.bytes() {
        let Some(d) = (b as char).to_digit(radix) else {
            break;
        };
        acc = acc
            .saturating_mul(i64::from(radix))
            .saturating_add(i64::from(d));
    }
    if neg { acc.saturating_neg() } else { acc }
}

/// Parses a key or live-action spec into a positive Win32 VK code, a negative
/// `-(action_idx + 1)` KeyProfile action code, or `0` on unrecognized input.
#[must_use]
pub fn parse_key_spec(tok: &str) -> i32 {
    if tok.is_empty() {
        return 0;
    }

    const ACTIONS: &[(&str, i32)] = &[
        ("act_gas", 0),
        ("act_left", 1),
        ("act_right", 2),
        ("act_brake", 3),
        ("act_gear", 23),
        ("act_quicksave", 29),
        ("act_quickload", 30),
        ("act_radio", 31),
        ("act_board", 33),
        ("act_drop_cargo", 34),
        ("act_map", 35),
        ("act_f2", 36),
        ("act_f3", 37),
        ("act_wipers", 38),
        ("act_f1", 39),
        ("act_hitch", 40),
        ("act_f4", 44),
        ("act_horn", 21),
    ];
    for &(name, idx) in ACTIONS {
        if tok.eq_ignore_ascii_case(name) {
            return -(idx + 1);
        }
    }
    if tok.len() >= 5
        && tok.as_bytes()[..4].eq_ignore_ascii_case(b"act_")
        && tok.as_bytes()[4].is_ascii_digit()
    {
        let aidx = parse_c_i32(&tok[4..]);
        if (0..47).contains(&aidx) {
            return -(aidx + 1);
        }
    }

    // 26 named VK entries (24 distinct VKs, intentionally omitting `f11` which opens Dev Menu).
    const VKS: &[(&str, i32)] = &[
        ("esc", 0x1B),
        ("escape", 0x1B),
        ("enter", 0x0D),
        ("return", 0x0D),
        ("space", 0x20),
        ("tab", 0x09),
        ("backspace", 0x08),
        ("pause", 0x13),
        ("left", 0x25),
        ("up", 0x26),
        ("right", 0x27),
        ("down", 0x28),
        ("f1", 0x70),
        ("f2", 0x71),
        ("f3", 0x72),
        ("f4", 0x73),
        ("f5", 0x74),
        ("f6", 0x75),
        ("f7", 0x76),
        ("f8", 0x77),
        ("f9", 0x78),
        ("f10", 0x79),
        ("f12", 0x7B),
        ("shift", 0x10),
        ("ctrl", 0x11),
        ("alt", 0x12),
    ];
    for &(name, vk) in VKS {
        if tok.eq_ignore_ascii_case(name) {
            return vk;
        }
    }

    // Single ASCII letter or digit
    if tok.len() == 1 {
        let c = tok.as_bytes()[0];
        if c.is_ascii_lowercase() {
            return i32::from(c.to_ascii_uppercase());
        }
        if c.is_ascii_uppercase() || c.is_ascii_digit() {
            return i32::from(c);
        }
    }

    // Explicit hex, octal, or decimal VK: vk_0x70 / vk_0160 / vk_112
    if tok.len() >= 3 && tok.as_bytes()[..3].eq_ignore_ascii_case(b"vk_") {
        let v = parse_c_strtol_base0(&tok[3..]);
        if (1..256).contains(&v) {
            return v as i32;
        }
    }

    0
}

/// Parses a condition name into `(ScnCond, needs_numeric_arg)` (`(ScnCond::None, false)` if unknown).
#[must_use]
pub fn parse_cond_name(tok: &str) -> (ScnCond, bool) {
    const CONDS: &[(&str, ScnCond, bool)] = &[
        ("world_active", ScnCond::WorldActive, false),
        ("has_trailer", ScnCond::HasTrailer, false),
        ("target_exploded", ScnCond::TargetExploded, false),
        ("exploded", ScnCond::TargetExploded, false),
        ("player_damaged", ScnCond::PlayerDamaged, false),
        ("player_in_water", ScnCond::PlayerInWater, false),
        ("in_water", ScnCond::PlayerInWater, false),
        ("speed_gt", ScnCond::SpeedGt, true),
        ("speed_lt", ScnCond::SpeedLt, true),
        ("wanted", ScnCond::Wanted, false),
        ("copter_present", ScnCond::CopterPresent, false),
        ("copter_chasing", ScnCond::CopterChasing, false),
        ("police_near", ScnCond::PoliceNear, false),
        ("mafia_near", ScnCond::MafiaNear, false),
        ("has_cargo", ScnCond::HasCargo, false),
        ("money_gt", ScnCond::MoneyGt, true),
        ("money_increased", ScnCond::MoneyIncreased, false),
        ("drivers_gt", ScnCond::DriversGt, true),
        ("ui_f1", ScnCond::UiF1, false),
        ("ui_f2", ScnCond::UiF2, false),
        ("ui_f3", ScnCond::UiF3, false),
        ("ui_f4", ScnCond::UiF4, false),
        ("ui_radio", ScnCond::UiRadio, false),
        ("ui_map", ScnCond::UiMap, false),
        ("ui_paused", ScnCond::UiPaused, false),
        ("ui_wrecked", ScnCond::UiWrecked, false),
        ("tire_punctured", ScnCond::TirePunctured, false),
        ("mine_exploded", ScnCond::MineExploded, false),
        ("near_xyz", ScnCond::NearXyz, true),
    ];
    for &(name, cond, needs_arg) in CONDS {
        if tok.eq_ignore_ascii_case(name) {
            return (cond, needs_arg);
        }
    }
    (ScnCond::None, false)
}

fn join_tokens(toks: &[String], start_idx: usize) -> String {
    let mut joined = String::new();
    for (offset, tok) in toks.iter().skip(start_idx).enumerate() {
        if offset > 0 {
            joined.push(' ');
        }
        joined.push_str(tok);
    }
    truncate_utf8_bytes(&joined, SCN_TEXT_CAP - 1).to_string()
}

fn is_numeric_token(tok: &str) -> bool {
    let s = tok.trim();
    !s.is_empty() && s.parse::<f64>().is_ok_and(f64::is_finite)
}

fn parse_ai_role_spec(tok: &str) -> Option<i32> {
    if tok.eq_ignore_ascii_case("police") {
        Some(ScnAiRole::Police as i32)
    } else if tok.eq_ignore_ascii_case("mafia") {
        Some(ScnAiRole::Mafia as i32)
    } else if tok.eq_ignore_ascii_case("traffic") {
        Some(ScnAiRole::Traffic as i32)
    } else {
        None
    }
}

fn err_line(line: i32, msg: impl Into<String>) -> ScnParseError {
    ScnParseError {
        line,
        message: msg.into(),
    }
}

/// Parses a single `.scn` line.
///
/// Returns `Ok(None)` for empty/comment lines, `Ok(Some(cmd))` for valid commands,
/// or `Err(ScnParseError)` on syntax errors.
pub fn parse_line(line: &str, line_num: i32) -> Result<Option<ScnCommand>, ScnParseError> {
    let toks = tokenize_line(line, SCN_MAX_TOKENS);
    if toks.is_empty() {
        return Ok(None);
    }

    let n = toks.len();
    let op = toks[0].as_str();
    let mut cmd = ScnCommand {
        line: line_num,
        ..ScnCommand::default()
    };

    if op.eq_ignore_ascii_case("start_new_game") {
        cmd.op = ScnOp::StartNewGame;
    } else if op.eq_ignore_ascii_case("wait_world") {
        cmd.op = ScnOp::WaitWorld;
        cmd.i0 = if n >= 2 { parse_c_i32(&toks[1]) } else { 1800 };
    } else if op.eq_ignore_ascii_case("wait_frames") {
        if n < 2 {
            return Err(err_line(line_num, "wait_frames requires <N>"));
        }
        cmd.op = ScnOp::WaitFrames;
        cmd.i0 = parse_c_i32(&toks[1]).max(0);
        cmd.i1 = if n >= 3 {
            parse_c_i32(&toks[2]).max(0)
        } else {
            0
        };
    } else if op.eq_ignore_ascii_case("wait_until") {
        if n < 2 {
            return Err(err_line(
                line_num,
                "wait_until requires <cond> [arg] [max_frames]",
            ));
        }
        let (cond, needs_arg) = parse_cond_name(&toks[1]);
        if cond == ScnCond::None {
            return Err(err_line(line_num, "unknown wait_until condition"));
        }
        cmd.op = ScnOp::WaitUntil;
        cmd.cond = cond;
        if cond == ScnCond::NearXyz {
            if n < 5 {
                return Err(err_line(
                    line_num,
                    "wait_until near_xyz requires <x> <y> <radius_m> [max_frames]",
                ));
            }
            cmd.f0 = parse_c_f64(&toks[2]) as f32;
            cmd.f1 = parse_c_f64(&toks[3]) as f32;
            cmd.f2 = (parse_c_f64(&toks[4]) as f32).max(0.0);
            cmd.d0 = f64::from(cmd.f2);
            cmd.i0 = if n >= 6 { parse_c_i32(&toks[5]) } else { 300 };
        } else if needs_arg {
            if n < 3 {
                return Err(err_line(
                    line_num,
                    "wait_until condition requires numeric threshold",
                ));
            }
            cmd.d0 = parse_c_f64(&toks[2]);
            cmd.i0 = if n >= 4 { parse_c_i32(&toks[3]) } else { 300 };
        } else {
            cmd.i0 = if n >= 3 { parse_c_i32(&toks[2]) } else { 300 };
        }
        if cmd.i0 <= 0 {
            cmd.i0 = 1;
        }
    } else if op.eq_ignore_ascii_case("assert") || op.eq_ignore_ascii_case("assert_not") {
        if n < 2 {
            return Err(err_line(line_num, "assert requires <cond>"));
        }
        let (cond, needs_arg) = parse_cond_name(&toks[1]);
        if cond == ScnCond::None {
            return Err(err_line(line_num, "unknown assert condition"));
        }
        if cond == ScnCond::NearXyz {
            if n < 5 {
                return Err(err_line(
                    line_num,
                    "assert near_xyz requires <x> <y> <radius_m>",
                ));
            }
            cmd.f0 = parse_c_f64(&toks[2]) as f32;
            cmd.f1 = parse_c_f64(&toks[3]) as f32;
            cmd.f2 = (parse_c_f64(&toks[4]) as f32).max(0.0);
            cmd.d0 = f64::from(cmd.f2);
        } else if needs_arg {
            if n < 3 {
                return Err(err_line(
                    line_num,
                    "assert condition requires numeric threshold",
                ));
            }
            cmd.d0 = parse_c_f64(&toks[2]);
        }
        cmd.cond = cond;
        cmd.op = if op.eq_ignore_ascii_case("assert") {
            ScnOp::Assert
        } else {
            ScnOp::AssertNot
        };
    } else if op.eq_ignore_ascii_case("log") {
        cmd.op = ScnOp::Log;
        cmd.text = join_tokens(&toks, 1);
    } else if op.eq_ignore_ascii_case("section") {
        cmd.op = ScnOp::Section;
        cmd.text = join_tokens(&toks, 1);
    } else if op.eq_ignore_ascii_case("quit") {
        cmd.op = ScnOp::Quit;
    } else if op.eq_ignore_ascii_case("set_vehicle") {
        if n < 2 {
            return Err(err_line(
                line_num,
                "set_vehicle requires <filter_or_name> [skin]",
            ));
        }
        cmd.op = ScnOp::SetVehicle;
        cmd.text = toks[1].clone();
        cmd.i0 = if n >= 3 { parse_c_i32(&toks[2]) } else { 0 };
    } else if op.eq_ignore_ascii_case("attach_trailer") {
        cmd.op = ScnOp::AttachTrailer;
        cmd.text = if n >= 2 {
            toks[1].clone()
        } else {
            "any".to_string()
        };
        cmd.i0 = if n >= 3 { parse_c_i32(&toks[2]) } else { 0 };
    } else if op.eq_ignore_ascii_case("detach_trailer") {
        cmd.op = ScnOp::DetachTrailer;
    } else if op.eq_ignore_ascii_case("spawn_trailer_ahead") {
        if n < 3 {
            return Err(err_line(
                line_num,
                "spawn_trailer_ahead requires <filter_or_name> <dist_m> [lat_m] [yaw_deg]",
            ));
        }
        cmd.op = ScnOp::SpawnTrailerAhead;
        cmd.text = toks[1].clone();
        cmd.f0 = parse_c_f64(&toks[2]) as f32;
        cmd.f1 = if n >= 4 {
            parse_c_f64(&toks[3]) as f32
        } else {
            0.0
        };
        cmd.f2 = if n >= 5 {
            parse_c_f64(&toks[4]) as f32
        } else {
            0.0
        };
    } else if op.eq_ignore_ascii_case("set_speed_kmh") {
        if n < 2 {
            return Err(err_line(line_num, "set_speed_kmh requires <kmh>"));
        }
        cmd.op = ScnOp::SetSpeedKmh;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
    } else if op.eq_ignore_ascii_case("boost_kmh") {
        if n < 2 {
            return Err(err_line(line_num, "boost_kmh requires <delta_kmh>"));
        }
        cmd.op = ScnOp::BoostKmh;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
    } else if op.eq_ignore_ascii_case("stop_car") {
        cmd.op = ScnOp::StopCar;
    } else if op.eq_ignore_ascii_case("place_on_road") {
        cmd.op = ScnOp::PlaceOnRoad;
    } else if op.eq_ignore_ascii_case("repair_all") {
        cmd.op = ScnOp::RepairAll;
    } else if op.eq_ignore_ascii_case("refuel_full") {
        cmd.op = ScnOp::RefuelFull;
    } else if op.eq_ignore_ascii_case("install_upgrades") {
        cmd.op = ScnOp::InstallUpgrades;
    } else if op.eq_ignore_ascii_case("set_god_mode") {
        cmd.op = ScnOp::SetGodMode;
        cmd.b0 = if n >= 2 {
            parse_c_i32(&toks[1]) != 0
        } else {
            true
        };
    } else if op.eq_ignore_ascii_case("set_inf_fuel") {
        cmd.op = ScnOp::SetInfFuel;
        cmd.b0 = if n >= 2 {
            parse_c_i32(&toks[1]) != 0
        } else {
            true
        };
    } else if op.eq_ignore_ascii_case("set_ignore_police") {
        cmd.op = ScnOp::SetIgnorePolice;
        cmd.b0 = if n >= 2 {
            parse_c_i32(&toks[1]) != 0
        } else {
            true
        };
    } else if op.eq_ignore_ascii_case("set_reveal_map") {
        cmd.op = ScnOp::SetRevealMap;
        cmd.b0 = if n >= 2 {
            parse_c_i32(&toks[1]) != 0
        } else {
            true
        };
    } else if op.eq_ignore_ascii_case("tp_xyz") {
        if n < 4 {
            return Err(err_line(
                line_num,
                "tp_xyz requires <x> <y> <z> [snap|free] [yaw_deg]",
            ));
        }
        cmd.op = ScnOp::TpXyz;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
        cmd.f1 = parse_c_f64(&toks[2]) as f32;
        cmd.f2 = parse_c_f64(&toks[3]) as f32;
        cmd.b0 = true;
        cmd.f3 = 0.0;
        if n >= 5 {
            if toks[4].eq_ignore_ascii_case("free") || toks[4].eq_ignore_ascii_case("0") {
                cmd.b0 = false;
            } else if toks[4].eq_ignore_ascii_case("snap") || toks[4].eq_ignore_ascii_case("1") {
                cmd.b0 = true;
            } else {
                cmd.f3 = parse_c_f64(&toks[4]) as f32;
            }
        }
        if n >= 6 {
            cmd.f3 = parse_c_f64(&toks[5]) as f32;
        }
        if n >= 7 {
            cmd.text = toks[6].clone();
        }
    } else if op.eq_ignore_ascii_case("tp_town") {
        if n < 2 {
            return Err(err_line(
                line_num,
                "tp_town requires <name_or_index> [approach_m]",
            ));
        }
        cmd.op = ScnOp::TpTown;
        let has_trailing_approach = n >= 3
            && is_numeric_token(&toks[n - 1])
            && !(n == 3 && toks[1].to_lowercase() == "азс");
        if has_trailing_approach {
            cmd.text = join_tokens(&toks[..n - 1], 1);
            cmd.f0 = (parse_c_f64(&toks[n - 1]) as f32).max(0.0);
        } else {
            cmd.text = join_tokens(&toks, 1);
            cmd.f0 = SCN_DEFAULT_APPROACH_M;
        }
    } else if op.eq_ignore_ascii_case("tp_order_dest") {
        cmd.op = ScnOp::TpOrderDest;
        cmd.f0 = if n >= 2 {
            (parse_c_f64(&toks[1]) as f32).max(0.0)
        } else {
            SCN_DEFAULT_APPROACH_M
        };
    } else if op.eq_ignore_ascii_case("dump_world_info") {
        cmd.op = ScnOp::DumpWorldInfo;
    } else if op.eq_ignore_ascii_case("clear_traffic") {
        cmd.op = ScnOp::ClearTraffic;
    } else if op.eq_ignore_ascii_case("clear_police") {
        cmd.op = ScnOp::ClearPolice;
    } else if op.eq_ignore_ascii_case("trigger_wanted") {
        cmd.op = ScnOp::TriggerWanted;
        cmd.i0 = if n >= 2 { parse_c_i32(&toks[1]) } else { 11 };
    } else if op.eq_ignore_ascii_case("summon_copter") {
        cmd.op = ScnOp::SummonCopter;
        cmd.f0 = if n >= 2 {
            parse_c_f64(&toks[1]) as f32
        } else {
            65.0
        };
        cmd.f1 = if n >= 3 {
            parse_c_f64(&toks[2]) as f32
        } else {
            28.0
        };
    } else if op.eq_ignore_ascii_case("copter_chase") {
        cmd.op = ScnOp::CopterChase;
        cmd.i0 = if n >= 2 { parse_c_i32(&toks[1]) } else { 6 };
    } else if op.eq_ignore_ascii_case("summon_ai") {
        if n < 2 {
            return Err(err_line(
                line_num,
                "summon_ai requires <police|mafia|traffic> [count] [dist_m]",
            ));
        }
        cmd.op = ScnOp::SummonAi;
        cmd.i0 = if toks[1].eq_ignore_ascii_case("police") {
            ScnAiRole::Police as i32
        } else if toks[1].eq_ignore_ascii_case("mafia") {
            ScnAiRole::Mafia as i32
        } else if toks[1].eq_ignore_ascii_case("traffic") {
            ScnAiRole::Traffic as i32
        } else {
            return Err(err_line(
                line_num,
                "summon_ai role must be police|mafia|traffic",
            ));
        };
        cmd.i1 = if n >= 3 { parse_c_i32(&toks[2]) } else { 1 };
        cmd.f0 = if n >= 4 {
            parse_c_f64(&toks[3]) as f32
        } else {
            40.0
        };
    } else if op.eq_ignore_ascii_case("call_mafia") {
        cmd.op = ScnOp::CallMafia;
    } else if op.eq_ignore_ascii_case("ignite_target") {
        cmd.op = ScnOp::IgniteTarget;
    } else if op.eq_ignore_ascii_case("call_911") {
        cmd.op = ScnOp::Call911;
    } else if op.eq_ignore_ascii_case("recover_wrecked") {
        cmd.op = ScnOp::RecoverWrecked;
        cmd.b0 = !(n >= 2 && toks[1].eq_ignore_ascii_case("inplace"));
    } else if op.eq_ignore_ascii_case("restart_wrecked") {
        cmd.op = ScnOp::RestartWrecked;
    } else if op.eq_ignore_ascii_case("set_money") {
        if n < 2 {
            return Err(err_line(line_num, "set_money requires <amount>"));
        }
        cmd.op = ScnOp::SetMoney;
        cmd.d0 = parse_c_f64(&toks[1]);
    } else if op.eq_ignore_ascii_case("add_money") {
        if n < 2 {
            return Err(err_line(line_num, "add_money requires <amount>"));
        }
        cmd.op = ScnOp::AddMoney;
        cmd.d0 = parse_c_f64(&toks[1]);
    } else if op.eq_ignore_ascii_case("mark_money") {
        cmd.op = ScnOp::MarkMoney;
    } else if op.eq_ignore_ascii_case("mark_wear") {
        cmd.op = ScnOp::MarkWear;
    } else if op.eq_ignore_ascii_case("grant_licenses") {
        cmd.op = ScnOp::GrantLicenses;
        cmd.i0 = if n >= 2 { parse_c_i32(&toks[1]) } else { 5 };
    } else if op.eq_ignore_ascii_case("take_cargo") {
        cmd.op = ScnOp::TakeCargo;
        cmd.i0 = if n >= 2 { parse_c_i32(&toks[1]) } else { -1 };
    } else if op.eq_ignore_ascii_case("deliver_cargo") {
        cmd.op = ScnOp::DeliverCargo;
    } else if op.eq_ignore_ascii_case("drop_cargo") {
        cmd.op = ScnOp::DropCargo;
    } else if op.eq_ignore_ascii_case("hire_driver") {
        cmd.op = ScnOp::HireDriver;
    } else if op.eq_ignore_ascii_case("save_game") {
        cmd.op = ScnOp::SaveGame;
        cmd.text = if n >= 2 {
            toks[1].clone()
        } else {
            "scn_test".to_string()
        };
    } else if op.eq_ignore_ascii_case("key_tap")
        || op.eq_ignore_ascii_case("key_down")
        || op.eq_ignore_ascii_case("key_up")
    {
        if n < 2 {
            return Err(err_line(line_num, "key_* requires <key_or_action>"));
        }
        let k = parse_key_spec(&toks[1]);
        if k == 0 {
            return Err(err_line(line_num, "unknown key or action name"));
        }
        cmd.i0 = k;
        if op.eq_ignore_ascii_case("key_tap") {
            cmd.op = ScnOp::KeyTap;
            cmd.i1 = if n >= 3 { parse_c_i32(&toks[2]) } else { 2 };
            if cmd.i1 < 1 {
                cmd.i1 = 1;
            }
        } else if op.eq_ignore_ascii_case("key_down") {
            cmd.op = ScnOp::KeyDown;
        } else {
            cmd.op = ScnOp::KeyUp;
        }
    } else if op.eq_ignore_ascii_case("radio_cmd") {
        if n < 2 {
            return Err(err_line(line_num, "radio_cmd requires <0..4>"));
        }
        cmd.op = ScnOp::RadioCmd;
        cmd.i0 = parse_c_i32(&toks[1]);
    } else if op.eq_ignore_ascii_case("radio_msg") {
        cmd.op = ScnOp::RadioMsg;
        cmd.text = join_tokens(&toks, 1);
    } else if op.eq_ignore_ascii_case("set_time") {
        if n < 2 {
            return Err(err_line(line_num, "set_time requires <hour_0..24>"));
        }
        cmd.op = ScnOp::SetTime;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
    } else if op.eq_ignore_ascii_case("set_weather") {
        if n < 2 {
            return Err(err_line(
                line_num,
                "set_weather requires <pct_0..100> [zone_0..7]",
            ));
        }
        cmd.op = ScnOp::SetWeather;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
        cmd.i0 = if n >= 3 { parse_c_i32(&toks[2]) } else { -1 };
    } else if op.eq_ignore_ascii_case("set_camera") {
        if n < 2 {
            return Err(err_line(line_num, "set_camera requires <0|1>"));
        }
        cmd.op = ScnOp::SetCamera;
        cmd.i0 = parse_c_i32(&toks[1]);
    } else if op.eq_ignore_ascii_case("tp_toward") {
        if n < 6 {
            return Err(err_line(
                line_num,
                "tp_toward requires <x> <y> <z> <tx> <ty> [snap|free] [room]",
            ));
        }
        cmd.op = ScnOp::TpToward;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
        cmd.f1 = parse_c_f64(&toks[2]) as f32;
        cmd.f2 = parse_c_f64(&toks[3]) as f32;
        cmd.f3 = parse_c_f64(&toks[4]) as f32;
        cmd.d0 = parse_c_f64(&toks[5]);
        cmd.b0 = true;
        if n >= 7 {
            if toks[6].eq_ignore_ascii_case("free") || toks[6].eq_ignore_ascii_case("0") {
                cmd.b0 = false;
            } else if toks[6].eq_ignore_ascii_case("snap") || toks[6].eq_ignore_ascii_case("1") {
                cmd.b0 = true;
            } else {
                cmd.text = toks[6].clone();
            }
        }
        if n >= 8 {
            cmd.text = toks[7].clone();
        }
    } else if op.eq_ignore_ascii_case("face_xyz") {
        if n < 3 {
            return Err(err_line(line_num, "face_xyz requires <tx> <ty>"));
        }
        cmd.op = ScnOp::FaceXyz;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
        cmd.f1 = parse_c_f64(&toks[2]) as f32;
    } else if op.eq_ignore_ascii_case("tp_warehouse") {
        if n < 2 {
            return Err(err_line(
                line_num,
                "tp_warehouse requires <town_spec> [entry_idx] [approach_m]",
            ));
        }
        cmd.op = ScnOp::TpWarehouse;
        cmd.text = toks[1].clone();
        cmd.i0 = if n >= 3 { parse_c_i32(&toks[2]) } else { -1 };
        cmd.f0 = if n >= 4 {
            (parse_c_f64(&toks[3]) as f32).max(0.0)
        } else {
            SCN_DEFAULT_APPROACH_M
        };
    } else if op.eq_ignore_ascii_case("cleanup") {
        cmd.op = ScnOp::Cleanup;
    } else if op.eq_ignore_ascii_case("spawn_mine_ahead") {
        if n < 2 {
            return Err(err_line(
                line_num,
                "spawn_mine_ahead requires <dist_m> [lat_m]",
            ));
        }
        cmd.op = ScnOp::SpawnMineAhead;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
        cmd.f1 = if n >= 3 {
            parse_c_f64(&toks[2]) as f32
        } else {
            0.0
        };
    } else if op.eq_ignore_ascii_case("spawn_spikes_ahead") {
        if n < 2 {
            return Err(err_line(
                line_num,
                "spawn_spikes_ahead requires <dist_m> [lat_m]",
            ));
        }
        cmd.op = ScnOp::SpawnSpikesAhead;
        cmd.f0 = parse_c_f64(&toks[1]) as f32;
        cmd.f1 = if n >= 3 {
            parse_c_f64(&toks[2]) as f32
        } else {
            0.0
        };
    } else if op.eq_ignore_ascii_case("spawn_ai_trucker") {
        if n < 4 {
            return Err(err_line(
                line_num,
                "spawn_ai_trucker requires <tractor_spec> <trailer_spec> <dist_m> [lat_m] [role]",
            ));
        }
        cmd.op = ScnOp::SpawnAiTrucker;
        let combined = format!("{}|{}", toks[1], toks[2]);
        cmd.text = truncate_utf8_bytes(&combined, SCN_TEXT_CAP - 1).to_string();
        cmd.f0 = parse_c_f64(&toks[3]) as f32;
        cmd.f1 = if n >= 5 {
            parse_c_f64(&toks[4]) as f32
        } else {
            0.0
        };
        cmd.i0 = if n >= 6 {
            let Some(role) = parse_ai_role_spec(&toks[5]) else {
                return Err(err_line(
                    line_num,
                    "spawn_ai_trucker role must be police|mafia|traffic",
                ));
            };
            role
        } else {
            ScnAiRole::Traffic as i32
        };
    } else if op.eq_ignore_ascii_case("sweep_vehicles") {
        cmd.op = ScnOp::SweepVehicles;
        cmd.i0 = if n >= 2 {
            parse_c_i32(&toks[1]).max(1)
        } else {
            4
        };
        cmd.text = if n >= 3 {
            toks[2].clone()
        } else {
            "all".to_string()
        };
    } else if op.eq_ignore_ascii_case("sweep_bases") {
        cmd.op = ScnOp::SweepBases;
        cmd.i0 = if n >= 2 {
            parse_c_i32(&toks[1]).max(1)
        } else {
            6
        };
        cmd.f0 = if n >= 3 {
            (parse_c_f64(&toks[2]) as f32).max(0.0)
        } else {
            SCN_DEFAULT_APPROACH_M
        };
    } else if op.eq_ignore_ascii_case("sweep_warehouses") {
        cmd.op = ScnOp::SweepWarehouses;
        cmd.i0 = if n >= 2 {
            parse_c_i32(&toks[1]).max(1)
        } else {
            6
        };
        cmd.f0 = if n >= 3 {
            (parse_c_f64(&toks[2]) as f32).max(0.0)
        } else {
            SCN_DEFAULT_APPROACH_M
        };
    } else if op.eq_ignore_ascii_case("sweep_weather_time") {
        cmd.op = ScnOp::SweepWeatherTime;
        cmd.i0 = if n >= 2 {
            parse_c_i32(&toks[1]).max(1)
        } else {
            2
        };
    } else if op.eq_ignore_ascii_case("snapshot") {
        if n < 2 || toks[1].is_empty() {
            return Err(err_line(line_num, "snapshot requires <tag>"));
        }
        cmd.op = ScnOp::Snapshot;
        cmd.text = toks[1].clone();
    } else if op.eq_ignore_ascii_case("reload_save") {
        cmd.op = ScnOp::ReloadSave;
        cmd.text = if n >= 2 {
            toks[1].clone()
        } else {
            "scn_test".to_string()
        };
    } else {
        return Err(err_line(
            line_num,
            format!("unknown scenario command '{op}'"),
        ));
    }

    Ok(Some(cmd))
}

/// Parses a complete `.scn` script from UTF-8 text (enforcing `max_steps`).
pub fn load_from_text_with_limit(
    text: &str,
    script_name: &str,
    max_steps: usize,
) -> Result<ScnScript, ScnParseError> {
    let mut steps = Vec::new();
    for (idx, line) in text.split('\n').enumerate() {
        let line_num = i32::try_from(idx + 1).unwrap_or(i32::MAX);
        // Preserve C++ 511-byte per-line truncation boundary parity cleanly on UTF-8 boundary.
        let clipped = truncate_utf8_bytes(line, 511);
        if let Some(cmd) = parse_line(clipped, line_num)? {
            if steps.len() >= max_steps {
                return Err(err_line(line_num, "scenario exceeds SCN_MAX_STEPS"));
            }
            steps.push(cmd);
        }
    }
    Ok(ScnScript {
        name: truncate_utf8_bytes(script_name, 63).to_string(),
        steps,
    })
}

/// Parses a complete `.scn` script from UTF-8 text with default [`SCN_MAX_STEPS`].
pub fn load_from_text(text: &str, script_name: &str) -> Result<ScnScript, ScnParseError> {
    load_from_text_with_limit(text, script_name, SCN_MAX_STEPS)
}

/// Loads and parses a `.scn` file from [`Vfs`] (`256 KiB` cap, UTF-8 with CP1251 fallback).
pub fn load_from_vfs(vfs: &dyn Vfs, path: &str) -> Result<ScnScript, OracleError> {
    let bytes = read_vfs_bounded(vfs, path, MAX_SCN_BYTES)?;
    let decoded = decode_scn_bytes(&bytes);
    let short_name = path
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("unnamed");
    load_from_text(&decoded, short_name).map_err(|e| OracleError::Parse {
        line: u32::try_from(e.line).unwrap_or(0),
        message: e.message,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::{HostFs, MemoryVfs};
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
    }

    #[test]
    fn all_repo_scn_scripts_parse_cleanly_via_vfs() {
        let vfs = HostFs::with_root(repo_root());
        for rel in [
            "tests/scenarios/01_explosion_chase.scn",
            "tests/scenarios/02_water_ford_911.scn",
            "tests/scenarios/03_cargo_company.scn",
            "tests/scenarios/04_hud_radio_env.scn",
            "tests/scenarios/05_fleet_upgrades_save.scn",
            "tests/scenarios/06_ring_ford.scn",
            "tests/scenarios/07_hazards_mines_spikes.scn",
            "tests/scenarios/08_ai_truckers_convoy.scn",
            "tests/scenarios/09_deep_matrix_sweeps.scn",
            "tests/scenarios/10_hot_saveload_roundtrip.scn",
            "tests/scenarios/full_gauntlet.scn",
        ] {
            let script = load_from_vfs(&vfs, rel).expect("repo .scn script must parse");
            assert!(script.steps.len() >= 10, "{rel} too short");
            assert!(
                script.steps.iter().any(|s| s.op == ScnOp::StartNewGame),
                "{rel} missing start_new_game"
            );
        }
    }

    #[test]
    fn key_specs_conditions_tokenizer_and_all_edge_cases() {
        // Key specs: actions, numeric act_0..46, named VKs (omitting f11), single chars, vk_ base-0
        assert_eq!(parse_key_spec("f1"), 0x70);
        assert_eq!(parse_key_spec("F10"), 0x79);
        assert_eq!(parse_key_spec("f11"), 0); // intentionally omitted (Dev Menu)
        assert_eq!(parse_key_spec("f12"), 0x7B);
        assert_eq!(parse_key_spec("esc"), 0x1B);
        assert_eq!(parse_key_spec("r"), i32::from(b'R'));
        assert_eq!(parse_key_spec("5"), i32::from(b'5'));
        assert_eq!(parse_key_spec("vk_0x71"), 0x71);
        assert_eq!(parse_key_spec("vk_0160"), 0x70); // octal 0160 == 112 == 0x70
        assert_eq!(parse_key_spec("vk_112"), 0x70);
        assert_eq!(parse_key_spec("vk_0"), 0);
        assert_eq!(parse_key_spec("vk_256"), 0);
        assert_eq!(parse_key_spec("act_f1"), -40);
        assert_eq!(parse_key_spec("act_radio"), -32);
        assert_eq!(parse_key_spec("act_0"), -1);
        assert_eq!(parse_key_spec("act_46"), -47);
        assert_eq!(parse_key_spec("act_47"), 0);
        assert_eq!(parse_key_spec("act_-1"), 0);
        assert_eq!(parse_key_spec("act_99999999999999"), 0);
        assert_eq!(parse_key_spec(""), 0);

        // Conditions & aliases
        assert_eq!(
            parse_cond_name("exploded"),
            (ScnCond::TargetExploded, false)
        );
        assert_eq!(parse_cond_name("in_water"), (ScnCond::PlayerInWater, false));
        assert_eq!(parse_cond_name("speed_gt"), (ScnCond::SpeedGt, true));
        assert_eq!(parse_cond_name("money_gt"), (ScnCond::MoneyGt, true));
        assert_eq!(parse_cond_name("drivers_gt"), (ScnCond::DriversGt, true));
        assert_eq!(parse_cond_name("bogus"), (ScnCond::None, false));

        // Tokenizer quirks: \" unescaped, \\ kept, # mid-token, max 10 tokens, empty ""
        let toks = tokenize_line(r#"section "a \"b\" \\c" "" tail#comment"#, SCN_MAX_TOKENS);
        assert_eq!(toks, vec!["section", r#"a "b" \\c"#, "", "tail"]);
        let many = tokenize_line("1 2 3 4 5 6 7 8 9 10 11 12", SCN_MAX_TOKENS);
        assert_eq!(many.len(), 10);

        // 7-token tp_xyz and 5-token yaw shorthand
        let tp7 = parse_line("tp_xyz 1 2 3 free 45.5 room_af_016", 7)
            .unwrap()
            .unwrap();
        assert_eq!(tp7.op, ScnOp::TpXyz);
        assert!(!tp7.b0);
        assert!((tp7.f3 - 45.5).abs() < 1e-4);
        assert_eq!(tp7.text, "room_af_016");
        let tp5_yaw = parse_line("tp_xyz 1 2 3 90.0", 8).unwrap().unwrap();
        assert!(tp5_yaw.b0);
        assert!((tp5_yaw.f3 - 90.0).abs() < 1e-4);

        // SCN_MAX_STEPS boundary
        let exact_512 = "quit\n".repeat(SCN_MAX_STEPS);
        assert_eq!(
            load_from_text(&exact_512, "ok512").unwrap().steps.len(),
            SCN_MAX_STEPS
        );
        let over_512 = "quit\n".repeat(SCN_MAX_STEPS + 1);
        let err = load_from_text(&over_512, "over512").unwrap_err();
        assert_eq!(err.line, (SCN_MAX_STEPS + 1) as i32);
    }

    #[test]
    fn pager_cp1251_preserves_raw_cp1251_high_bytes_and_vfs_loads_cp1251_scn() {
        // Valid UTF-8 -> pager CP1251
        assert_eq!(
            utf8_or_cp1251_to_pager_cp1251("Тест «ёж» — Ё№°".as_bytes()),
            b"\xD2\xE5\xF1\xF2 \"\xE5\xE6\" - \xC5#\xB0"
        );
        // Valid non-Cyrillic UTF-8 (e.g. é, emoji) maps cleanly to '?'
        assert_eq!(
            utf8_or_cp1251_to_pager_cp1251("café 😀".as_bytes()),
            b"caf? ?"
        );
        // Raw CP1251 including 0x80..=0xBF bytes («, », —, №, Ё, ё, °) AND words whose
        // 2-byte pairs look like valid UTF-8 (Лёд, ТЕСТ», Рёв) preserved verbatim!
        let raw_cp1251 = [0xC0u8, 0xAB, 0xBB, 0x97, 0xB9, 0xA8, 0xB8, 0xB0];
        assert_eq!(utf8_or_cp1251_to_pager_cp1251(&raw_cp1251), raw_cp1251);
        for word in [
            &[0xCBu8, 0xB8, 0xE4][..],             // "Лёд"
            &[0xD2u8, 0xC5, 0xD1, 0xD2, 0xBB][..], // "ТЕСТ»"
            &[0xD0u8, 0xB8, 0xE2][..],             // "Рёв"
        ] {
            assert_eq!(utf8_or_cp1251_to_pager_cp1251(word), word);
        }

        // VFS loads raw CP1251 .scn file without corrupting Russian text
        let vfs = MemoryVfs::new();
        let mut cp_scn = b"section \"".to_vec();
        cp_scn.extend_from_slice(&[0xCF, 0xF0, 0xE8, 0xF6, 0xE5, 0xEF]); // "Прицеп" in CP1251
        cp_scn.extend_from_slice(b"\"\nquit\n");
        vfs.write("ru_cp1251.scn", &cp_scn).unwrap();
        let parsed = load_from_vfs(&vfs, "ru_cp1251.scn").unwrap();
        assert_eq!(parsed.steps[0].text, "Прицеп");

        // VFS > 256 KiB cap rejected
        vfs.write("huge.scn", &vec![b' '; MAX_SCN_BYTES + 1])
            .unwrap();
        assert!(matches!(
            load_from_vfs(&vfs, "huge.scn"),
            Err(OracleError::TooLarge { .. })
        ));
    }

    #[test]
    fn v2_opcodes_conditions_defaults_and_error_lines() {
        let src = r#"
tp_town 3
tp_town 10 0
tp_town "АЗС 21" 7.5
tp_town АЗС 21
tp_order_dest
tp_order_dest 12.5
tp_toward -2922.1 -3051.7 -1.5 -2884.5 -3052.1 free room_af_016
tp_toward 1 2 3 4 5
face_xyz 100.5 -200.25
tp_warehouse 3
tp_warehouse "АЗС 21" 0 8.5
cleanup
spawn_mine_ahead 35
spawn_spikes_ahead 40 -2.5
spawn_ai_trucker tractor cargo 45 3.5 traffic
spawn_ai_trucker tractor tanker 60
sweep_vehicles
sweep_vehicles 6 tractor
sweep_bases
sweep_bases 8 10
sweep_warehouses
sweep_warehouses 5 0
sweep_weather_time
sweep_weather_time 4
snapshot ford_exit
reload_save
reload_save scn_hot
wait_until tire_punctured 120
assert mine_exploded
assert_not near_xyz -2884.5 -3052.1 12
wait_until near_xyz -2884.5 -3052.1 12 450
"#;
        let script = load_from_text(src, "v2_all").expect("v2 script must parse");
        assert_eq!(script.steps.len(), 31);

        assert_eq!(script.steps[0].op, ScnOp::TpTown);
        assert_eq!(script.steps[0].text, "3");
        assert!((script.steps[0].f0 - SCN_DEFAULT_APPROACH_M).abs() < 1e-4);

        assert_eq!(script.steps[1].text, "10");
        assert!((script.steps[1].f0 - 0.0).abs() < 1e-4);

        assert_eq!(script.steps[2].text, "АЗС 21");
        assert!((script.steps[2].f0 - 7.5).abs() < 1e-4);

        assert_eq!(script.steps[3].text, "АЗС 21");
        assert!((script.steps[3].f0 - SCN_DEFAULT_APPROACH_M).abs() < 1e-4);

        assert_eq!(script.steps[4].op, ScnOp::TpOrderDest);
        assert!((script.steps[4].f0 - SCN_DEFAULT_APPROACH_M).abs() < 1e-4);
        assert!((script.steps[5].f0 - 12.5).abs() < 1e-4);

        assert_eq!(script.steps[6].op, ScnOp::TpToward);
        assert!(!script.steps[6].b0);
        assert!((script.steps[6].f0 - (-2922.1)).abs() < 1e-2);
        assert!((script.steps[6].f3 - (-2884.5)).abs() < 1e-2);
        assert!((script.steps[6].d0 - (-3052.1)).abs() < 1e-2);
        assert_eq!(script.steps[6].text, "room_af_016");
        assert!(script.steps[7].b0); // default snap=true

        assert_eq!(script.steps[8].op, ScnOp::FaceXyz);
        assert!((script.steps[8].f0 - 100.5).abs() < 1e-3);
        assert!((script.steps[8].f1 - (-200.25)).abs() < 1e-3);

        assert_eq!(script.steps[9].op, ScnOp::TpWarehouse);
        assert_eq!(script.steps[9].i0, -1);
        assert!((script.steps[9].f0 - SCN_DEFAULT_APPROACH_M).abs() < 1e-4);
        assert_eq!(script.steps[10].text, "АЗС 21");
        assert_eq!(script.steps[10].i0, 0);
        assert!((script.steps[10].f0 - 8.5).abs() < 1e-4);

        assert_eq!(script.steps[11].op, ScnOp::Cleanup);
        assert_eq!(script.steps[12].op, ScnOp::SpawnMineAhead);
        assert!((script.steps[12].f0 - 35.0).abs() < 1e-4);
        assert_eq!(script.steps[13].op, ScnOp::SpawnSpikesAhead);
        assert!((script.steps[13].f1 - (-2.5)).abs() < 1e-4);

        assert_eq!(script.steps[14].op, ScnOp::SpawnAiTrucker);
        assert_eq!(script.steps[14].text, "tractor|cargo");
        assert!((script.steps[14].f0 - 45.0).abs() < 1e-4);
        assert!((script.steps[14].f1 - 3.5).abs() < 1e-4);
        assert_eq!(script.steps[14].i0, ScnAiRole::Traffic as i32);
        assert_eq!(script.steps[15].text, "tractor|tanker");
        assert_eq!(script.steps[15].i0, ScnAiRole::Traffic as i32);

        assert_eq!(script.steps[16].op, ScnOp::SweepVehicles);
        assert_eq!(script.steps[16].i0, 4);
        assert_eq!(script.steps[16].text, "all");
        assert_eq!(script.steps[17].i0, 6);
        assert_eq!(script.steps[17].text, "tractor");

        assert_eq!(script.steps[18].op, ScnOp::SweepBases);
        assert_eq!(script.steps[18].i0, 6);
        assert!((script.steps[18].f0 - SCN_DEFAULT_APPROACH_M).abs() < 1e-4);
        assert_eq!(script.steps[19].i0, 8);
        assert!((script.steps[19].f0 - 10.0).abs() < 1e-4);

        assert_eq!(script.steps[20].op, ScnOp::SweepWarehouses);
        assert_eq!(script.steps[21].i0, 5);
        assert!((script.steps[21].f0 - 0.0).abs() < 1e-4);

        assert_eq!(script.steps[22].op, ScnOp::SweepWeatherTime);
        assert_eq!(script.steps[22].i0, 2);
        assert_eq!(script.steps[23].i0, 4);

        assert_eq!(script.steps[24].op, ScnOp::Snapshot);
        assert_eq!(script.steps[24].text, "ford_exit");
        assert_eq!(script.steps[25].op, ScnOp::ReloadSave);
        assert_eq!(script.steps[25].text, "scn_test");
        assert_eq!(script.steps[26].text, "scn_hot");

        assert_eq!(script.steps[27].op, ScnOp::WaitUntil);
        assert_eq!(script.steps[27].cond, ScnCond::TirePunctured);
        assert_eq!(script.steps[27].i0, 120);
        assert_eq!(script.steps[28].cond, ScnCond::MineExploded);
        assert_eq!(script.steps[29].op, ScnOp::AssertNot);
        assert_eq!(script.steps[29].cond, ScnCond::NearXyz);
        assert!((script.steps[29].f2 - 12.0).abs() < 1e-4);
        assert_eq!(script.steps[30].op, ScnOp::WaitUntil);
        assert_eq!(script.steps[30].cond, ScnCond::NearXyz);
        assert_eq!(script.steps[30].i0, 450);

        // > 512 steps supported up to SCN_MAX_STEPS (2048)
        let steps_600 = "cleanup\n".repeat(600);
        assert_eq!(load_from_text(&steps_600, "s600").unwrap().steps.len(), 600);

        // Lowercase Cyrillic "азс" preserves station number in name (not approach_m)
        let lower_azs = load_from_text("tp_town азс 21\ntp_town азс 21 8\n", "azs").unwrap();
        assert_eq!(lower_azs.steps[0].text, "азс 21");
        assert!((lower_azs.steps[0].f0 - SCN_DEFAULT_APPROACH_M).abs() < 1e-4);
        assert_eq!(lower_azs.steps[1].text, "азс 21");
        assert!((lower_azs.steps[1].f0 - 8.0).abs() < 1e-4);

        // Optional GUI showcase frame count on wait_frames
        let wf = load_from_text("wait_frames 15\nwait_frames 15 120\n", "wf").unwrap();
        assert_eq!((wf.steps[0].i0, wf.steps[0].i1), (15, 0));
        assert_eq!((wf.steps[1].i0, wf.steps[1].i1), (15, 120));

        // Error line numbers for invalid v2 commands
        assert_eq!(
            load_from_text("cleanup\ntp_toward 1 2 3\n", "e1")
                .unwrap_err()
                .line,
            2
        );
        assert_eq!(load_from_text("face_xyz 1\n", "e2").unwrap_err().line, 1);
        assert_eq!(load_from_text("snapshot\n", "e3").unwrap_err().line, 1);
        assert_eq!(
            load_from_text("assert near_xyz 1 2\n", "e4")
                .unwrap_err()
                .line,
            1
        );
        assert_eq!(
            load_from_text("spawn_ai_trucker tractor cargo 40 0 aliens\n", "e5")
                .unwrap_err()
                .line,
            1
        );
    }
}
