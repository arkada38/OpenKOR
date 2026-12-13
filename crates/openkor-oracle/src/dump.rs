//! Deterministic `.dump` format parser, snapshot formatter, `tolerances.json`
//! loader, and reference-vs-candidate dump comparator matching `tools/oracle_compare.py`.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

use openkor_vfs::Vfs;

use crate::{OracleError, format_compact_f32, format_compact_f64, read_vfs_bounded};

/// Default absolute float comparison tolerance (matches `tools/oracle_compare.py`).
pub const DEFAULT_FLOAT_TOL: f64 = 1e-4;
/// Maximum `.dump` input size accepted by parser / VFS loader (`64 MiB`).
pub const MAX_DUMP_BYTES: usize = 64 * 1024 * 1024;
/// Maximum `tolerances.json` file size (`256 KiB`).
pub const MAX_TOLERANCES_BYTES: usize = 256 * 1024;
/// Maximum number of player slots logged individually per dump frame (`p0_*..p7_*`).
pub const MAX_LOGGED_PLAYERS: usize = 8;

/// Typed value of a single `.dump` field (`i` or `f`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DumpValue {
    Int(i64),
    Float(f64),
}

impl DumpValue {
    #[must_use]
    pub const fn tag(&self) -> char {
        match self {
            Self::Int(_) => 'i',
            Self::Float(_) => 'f',
        }
    }
}

/// Single parsed or constructed oracle frame (`FRAME <idx>` plus ordered fields).
///
/// Uses a `BTreeMap` for O(log N) lookup plus an explicit insertion-order `Vec`
/// (zero `HashMap`/`HashSet`), matching Python `dict` order in `oracle_compare.py`.
#[derive(Debug, Clone, PartialEq)]
pub struct DumpFrame {
    pub frame_index: i64,
    fields: BTreeMap<String, DumpValue>,
    order: Vec<String>,
}

impl DumpFrame {
    #[must_use]
    pub fn new(frame_index: i64) -> Self {
        Self {
            frame_index,
            fields: BTreeMap::new(),
            order: Vec::new(),
        }
    }

    pub fn insert(&mut self, name: impl Into<String>, value: DumpValue) {
        let key = name.into();
        if !self.fields.contains_key(&key) {
            self.order.push(key.clone());
        }
        self.fields.insert(key, value);
    }

    pub fn insert_int(&mut self, name: impl Into<String>, value: i64) {
        self.insert(name, DumpValue::Int(value));
    }

    pub fn insert_float(&mut self, name: impl Into<String>, value: f64) {
        self.insert(name, DumpValue::Float(value));
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<DumpValue> {
        self.fields.get(name).copied()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.order.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn iter_ordered(&self) -> impl Iterator<Item = (&str, DumpValue)> {
        self.order.iter().map(|k| (k.as_str(), self.fields[k]))
    }

    /// Formats this frame into canonical `.dump` lines (`FRAME <idx>\n...`).
    #[must_use]
    pub fn format_text(&self) -> String {
        let mut out = String::with_capacity(self.order.len() * 24 + 16);
        let _ = writeln!(out, "FRAME {}", self.frame_index);
        for (name, val) in self.iter_ordered() {
            match val {
                DumpValue::Int(v) => {
                    let _ = writeln!(out, "i {name} {v}");
                }
                DumpValue::Float(v) => {
                    let _ = writeln!(out, "f {name} {}", format_compact_f64(v));
                }
            }
        }
        out
    }
}

/// Optional weather/truck telemetry emitted when a truck object exists.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruckSnapshot {
    pub hour: f64,
    pub stillness: f32,
}

/// Optional player vehicle kinematics, orientation basis, fuel, and aggregate wear.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlayerCarSnapshot {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub angvel: [f32; 3],
    pub fwd: [f32; 3],
    pub up: [f32; 3],
    pub fuel: f32,
    pub wear: f32,
}

/// Single logged AI/player slot (`p{i}_vrid`, `p{i}_kind`, `p{i}_place`, `p{i}_x/y/z`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlayerSlotSnapshot {
    pub vrid: i32,
    pub kind: i32,
    pub place: i32,
    pub pos: [f64; 3],
}

/// Player list telemetry emitted when `has_players == 1`.
///
/// Note: `logged` holds at most 8 individual slots (`p0_*..p7_*`), while
/// `total_count` may be `0..=64` (including `0` when the list sentinel points to
/// itself, or `> 8` when more than 8 AI players exist).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PlayersSnapshot {
    pub logged: Vec<PlayerSlotSnapshot>,
    pub total_count: i32,
}

/// Structured snapshot of one engine frame matching `src/engine/oracle.cpp`.
#[derive(Debug, Clone, PartialEq)]
pub struct OracleFrameSnapshot {
    pub frame_index: i64,
    pub paused: bool,
    pub no_frame: bool,
    pub render_flags: u32,
    pub world_loaded: i32,
    pub money: f64,
    pub hd_time: f64,
    pub ai_time: f64,
    pub state_dump_pos: i32,
    pub truck: Option<TruckSnapshot>,
    pub player_car: Option<PlayerCarSnapshot>,
    pub players: Option<PlayersSnapshot>,
}

impl OracleFrameSnapshot {
    /// Formats this snapshot into `.dump` text with exact `oracle.cpp` field order.
    #[must_use]
    pub fn format_dump_text(&self) -> String {
        let mut out = String::with_capacity(2048);
        let _ = writeln!(out, "FRAME {}", self.frame_index);
        let _ = writeln!(out, "i paused {}", i32::from(self.paused));
        let _ = writeln!(out, "i no_frame {}", i32::from(self.no_frame));
        let _ = writeln!(out, "i render_flags {}", self.render_flags);
        let _ = writeln!(out, "i world_loaded {}", self.world_loaded);
        let _ = writeln!(out, "f money {}", format_compact_f64(self.money));
        let _ = writeln!(out, "f hd_time {}", format_compact_f64(self.hd_time));
        let _ = writeln!(out, "f ai_time {}", format_compact_f64(self.ai_time));
        let _ = writeln!(out, "i state_dump_pos {}", self.state_dump_pos);
        if let Some(truck) = self.truck {
            let _ = writeln!(out, "i has_truck 1");
            let _ = writeln!(out, "f truck_hour {}", format_compact_f64(truck.hour));
            let _ = writeln!(out, "f truck_still {}", format_compact_f32(truck.stillness));
        } else {
            let _ = writeln!(out, "i has_truck 0");
        }
        if let Some(car) = self.player_car {
            let _ = writeln!(out, "i has_player_car 1");
            let _ = writeln!(out, "f pcar_pos_x {}", format_compact_f32(car.pos[0]));
            let _ = writeln!(out, "f pcar_pos_y {}", format_compact_f32(car.pos[1]));
            let _ = writeln!(out, "f pcar_pos_z {}", format_compact_f32(car.pos[2]));
            let _ = writeln!(out, "f pcar_vel_x {}", format_compact_f32(car.vel[0]));
            let _ = writeln!(out, "f pcar_vel_y {}", format_compact_f32(car.vel[1]));
            let _ = writeln!(out, "f pcar_vel_z {}", format_compact_f32(car.vel[2]));
            let _ = writeln!(out, "f pcar_angvel_x {}", format_compact_f32(car.angvel[0]));
            let _ = writeln!(out, "f pcar_angvel_y {}", format_compact_f32(car.angvel[1]));
            let _ = writeln!(out, "f pcar_angvel_z {}", format_compact_f32(car.angvel[2]));
            let _ = writeln!(out, "f pcar_fwd_x {}", format_compact_f32(car.fwd[0]));
            let _ = writeln!(out, "f pcar_fwd_y {}", format_compact_f32(car.fwd[1]));
            let _ = writeln!(out, "f pcar_fwd_z {}", format_compact_f32(car.fwd[2]));
            let _ = writeln!(out, "f pcar_up_x {}", format_compact_f32(car.up[0]));
            let _ = writeln!(out, "f pcar_up_y {}", format_compact_f32(car.up[1]));
            let _ = writeln!(out, "f pcar_up_z {}", format_compact_f32(car.up[2]));
            let _ = writeln!(out, "f pcar_fuel {}", format_compact_f32(car.fuel));
            let _ = writeln!(out, "f pcar_wear {}", format_compact_f32(car.wear));
        } else {
            let _ = writeln!(out, "i has_player_car 0");
        }
        if let Some(players) = &self.players {
            let _ = writeln!(out, "i has_players 1");
            for (idx, p) in players.logged.iter().take(MAX_LOGGED_PLAYERS).enumerate() {
                let _ = writeln!(out, "i p{idx}_vrid {}", p.vrid);
                let _ = writeln!(out, "i p{idx}_kind {}", p.kind);
                let _ = writeln!(out, "i p{idx}_place {}", p.place);
                let _ = writeln!(out, "f p{idx}_x {}", format_compact_f64(p.pos[0]));
                let _ = writeln!(out, "f p{idx}_y {}", format_compact_f64(p.pos[1]));
                let _ = writeln!(out, "f p{idx}_z {}", format_compact_f64(p.pos[2]));
            }
            let _ = writeln!(out, "i player_count {}", players.total_count);
        } else {
            let _ = writeln!(out, "i has_players 0");
        }
        out
    }
}

/// Parses an integer string using Python-3 `int(s, 0)` base-0 semantics
/// (`0x`/`0X`, `0o`/`0O`, `0b`/`0B`, or decimal without non-zero leading zeros).
pub fn parse_base0_i64(raw: &str) -> Result<i64, &'static str> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty integer literal");
    }
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    };
    if body.is_empty() {
        return Err("missing integer digits");
    }

    let (radix, digits) =
        if let Some(d) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            (16, d)
        } else if let Some(d) = body.strip_prefix("0o").or_else(|| body.strip_prefix("0O")) {
            (8, d)
        } else if let Some(d) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
            (2, d)
        } else {
            if body.len() > 1 && body.starts_with('0') && body.bytes().any(|b| b != b'0') {
                return Err("leading zeros in decimal integer literal are not permitted");
            }
            (10, body)
        };

    if digits.is_empty() || digits.starts_with('+') || digits.starts_with('-') {
        return Err("invalid integer digits");
    }
    let mag = u64::from_str_radix(digits, radix).map_err(|_| "invalid integer value")?;
    if neg {
        let min_mag = 1u64 << 63;
        if mag > min_mag {
            return Err("integer underflows i64");
        }
        if mag == min_mag {
            Ok(i64::MIN)
        } else {
            Ok(-(mag as i64))
        }
    } else {
        i64::try_from(mag).map_err(|_| "integer overflows i64")
    }
}

/// Parses a `.dump` text document into deterministic [`DumpFrame`] records.
pub fn parse_dump(text: &str) -> Result<Vec<DumpFrame>, OracleError> {
    if text.len() > MAX_DUMP_BYTES {
        return Err(OracleError::TooLarge {
            actual: text.len(),
            limit: MAX_DUMP_BYTES,
        });
    }

    let mut frames: Vec<DumpFrame> = Vec::new();
    let mut current: Option<DumpFrame> = None;

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = u32::try_from(idx + 1).unwrap_or(u32::MAX);
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };

        match tag {
            "FRAME" => {
                let Some(frame_str) = parts.next() else {
                    return Err(OracleError::Parse {
                        line: line_no,
                        message: "malformed FRAME line: missing index".into(),
                    });
                };
                if parts.next().is_some() {
                    return Err(OracleError::Parse {
                        line: line_no,
                        message: "malformed FRAME line: unexpected trailing tokens".into(),
                    });
                }
                let frame_index = frame_str.parse::<i64>().map_err(|_| OracleError::Parse {
                    line: line_no,
                    message: format!("invalid FRAME index '{frame_str}'"),
                })?;
                if let Some(prev) = current.take() {
                    frames.push(prev);
                }
                current = Some(DumpFrame::new(frame_index));
            }
            "i" | "f" => {
                let Some(frame) = current.as_mut() else {
                    return Err(OracleError::Parse {
                        line: line_no,
                        message: "field outside FRAME".into(),
                    });
                };
                let (Some(name), Some(val_str), None) = (parts.next(), parts.next(), parts.next())
                else {
                    return Err(OracleError::Parse {
                        line: line_no,
                        message: "malformed field line: expected '<tag> <name> <value>'".into(),
                    });
                };
                if tag == "i" {
                    let v = parse_base0_i64(val_str).map_err(|msg| OracleError::Parse {
                        line: line_no,
                        message: format!("invalid int value '{val_str}': {msg}"),
                    })?;
                    frame.insert_int(name, v);
                } else {
                    let v = val_str.parse::<f64>().map_err(|_| OracleError::Parse {
                        line: line_no,
                        message: format!("invalid float value '{val_str}'"),
                    })?;
                    frame.insert_float(name, v);
                }
            }
            other => {
                return Err(OracleError::Parse {
                    line: line_no,
                    message: format!("unknown tag '{other}'"),
                });
            }
        }
    }

    if let Some(last) = current {
        frames.push(last);
    }
    Ok(frames)
}

/// Loads and parses a `.dump` file from [`Vfs`] enforcing [`MAX_DUMP_BYTES`].
pub fn load_dump_from_vfs(vfs: &dyn Vfs, path: &str) -> Result<Vec<DumpFrame>, OracleError> {
    let bytes = read_vfs_bounded(vfs, path, MAX_DUMP_BYTES)?;
    let text = String::from_utf8(bytes).map_err(|_| OracleError::Parse {
        line: 1,
        message: "dump file is not valid UTF-8".into(),
    })?;
    parse_dump(&text)
}

/// Float comparison tolerances (default plus per-field overrides).
#[derive(Debug, Clone, PartialEq)]
pub struct Tolerances {
    pub default_tol: f64,
    pub fields: BTreeMap<String, f64>,
}

impl Default for Tolerances {
    fn default() -> Self {
        Self {
            default_tol: DEFAULT_FLOAT_TOL,
            fields: BTreeMap::new(),
        }
    }
}

impl Tolerances {
    #[must_use]
    pub fn with_default(default_tol: f64) -> Self {
        Self {
            default_tol,
            fields: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn for_field(&self, name: &str) -> f64 {
        self.fields.get(name).copied().unwrap_or(self.default_tol)
    }
}

/// Parses a flat JSON object (`{ "field": 0.001, ... }`) into a `BTreeMap<String, f64>`.
///
/// Rejects non-objects, unescaped control chars, lone UTF-16 surrogates,
/// trailing tokens, non-finite numbers, and negative tolerances.
pub fn parse_tolerances_json(text: &str) -> Result<BTreeMap<String, f64>, OracleError> {
    if text.len() > MAX_TOLERANCES_BYTES {
        return Err(OracleError::TooLarge {
            actual: text.len(),
            limit: MAX_TOLERANCES_BYTES,
        });
    }
    let mut parser = JsonTolParser::new(text);
    parser.parse_object()
}

/// Loads and parses `tolerances.json` through [`Vfs`] enforcing [`MAX_TOLERANCES_BYTES`].
pub fn load_tolerances_from_vfs(
    vfs: &dyn Vfs,
    path: &str,
) -> Result<BTreeMap<String, f64>, OracleError> {
    let bytes = read_vfs_bounded(vfs, path, MAX_TOLERANCES_BYTES)?;
    let text = String::from_utf8(bytes).map_err(|_| OracleError::Parse {
        line: 1,
        message: "tolerances JSON is not valid UTF-8".into(),
    })?;
    parse_tolerances_json(&text)
}

struct JsonTolParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
}

impl<'a> JsonTolParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            src: text,
            bytes: text.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn err(&self, msg: impl Into<String>) -> OracleError {
        OracleError::Parse {
            line: self.line,
            message: msg.into(),
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b' ' | b'\t' | b'\r' => self.pos += 1,
                b'\n' => {
                    self.pos += 1;
                    self.line = self.line.saturating_add(1);
                }
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_object(&mut self) -> Result<BTreeMap<String, f64>, OracleError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self.err("expected JSON object '{'"));
        }
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err(self.err("unexpected trailing content after JSON object"));
            }
            return Ok(map);
        }

        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after JSON object key"));
            }
            self.pos += 1;
            self.skip_ws();
            let val = self.parse_nonneg_number()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.err("expected ',' or '}' in JSON object")),
            }
        }
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(self.err("unexpected trailing content after JSON object"));
        }
        Ok(map)
    }

    fn parse_hex4(&mut self) -> Result<u16, OracleError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("truncated \\uXXXX escape"));
        }
        let hex_bytes = &self.bytes[self.pos..self.pos + 4];
        if !hex_bytes.iter().all(u8::is_ascii_hexdigit) {
            return Err(self.err("invalid hex digit in \\uXXXX escape"));
        }
        let hex_str = &self.src[self.pos..self.pos + 4];
        let val = u16::from_str_radix(hex_str, 16)
            .map_err(|_| self.err("invalid hex digit in \\uXXXX escape"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, OracleError> {
        if self.peek() != Some(b'"') {
            return Err(self.err("expected JSON string '\"'"));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character in JSON string"));
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err(self.err("unterminated JSON escape"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate must be followed by \uDC00..=\uDFFF
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(self.err("lone high surrogate in JSON string"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid low surrogate in JSON string"));
                            }
                            let combined = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| self.err("invalid surrogate codepoint"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("lone low surrogate in JSON string"));
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| self.err("invalid Unicode escape"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("invalid JSON escape sequence")),
                }
            } else {
                // O(1) decode of one UTF-8 scalar from the pre-validated `&str` slice.
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("unexpected EOF"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_nonneg_number(&mut self) -> Result<f64, OracleError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("expected JSON number")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in JSON exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let num_str = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid JSON number"))?;
        let val = num_str
            .parse::<f64>()
            .map_err(|_| self.err("failed to parse JSON number"))?;
        if !val.is_finite() || val < 0.0 {
            return Err(self.err(format!("tolerance must be finite and >= 0, got {val}")));
        }
        Ok(if val == 0.0 { 0.0 } else { val })
    }
}

/// Structured mismatch classification returned by [`compare_dumps`].
#[derive(Debug, Clone, PartialEq)]
pub enum CompareFailure {
    InvalidTolerance {
        field: Option<String>,
        value: f64,
    },
    FrameIndexMismatch {
        position: usize,
        ref_id: i64,
        cand_id: i64,
    },
    UnexpectedField {
        frame_id: i64,
        field: String,
    },
    MissingField {
        frame_id: i64,
        field: String,
    },
    TypeMismatch {
        frame_id: i64,
        field: String,
        ref_tag: char,
        cand_tag: char,
    },
    IntMismatch {
        frame_id: i64,
        field: String,
        ref_val: i64,
        cand_val: i64,
    },
    FloatMismatch {
        frame_id: i64,
        field: String,
        tol: f64,
        ref_val: f64,
        cand_val: f64,
    },
    FrameCountMismatch {
        matched: usize,
        ref_count: usize,
        cand_count: usize,
    },
}

impl fmt::Display for CompareFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTolerance { field: None, value } => {
                write!(f, "invalid default tolerance: {value}")
            }
            Self::InvalidTolerance {
                field: Some(name),
                value,
            } => write!(f, "invalid tolerance for field '{name}': {value}"),
            Self::FrameIndexMismatch {
                position,
                ref_id,
                cand_id,
            } => write!(
                f,
                "frame index mismatch at position {position}: ref={ref_id}, cand={cand_id}"
            ),
            Self::UnexpectedField { frame_id, field } => {
                write!(
                    f,
                    "frame {frame_id}: unexpected field '{field}' in candidate"
                )
            }
            Self::MissingField { frame_id, field } => {
                write!(f, "frame {frame_id}: missing field '{field}' in candidate")
            }
            Self::TypeMismatch {
                frame_id,
                field,
                ref_tag,
                cand_tag,
            } => write!(
                f,
                "frame {frame_id} field {field}: type mismatch ref={ref_tag}, cand={cand_tag}"
            ),
            Self::IntMismatch {
                frame_id,
                field,
                ref_val,
                cand_val,
            } => write!(
                f,
                "frame {frame_id} field {field} (int): ref={ref_val}, cand={cand_val}"
            ),
            Self::FloatMismatch {
                frame_id,
                field,
                tol,
                ref_val,
                cand_val,
            } => write!(
                f,
                "frame {frame_id} field {field} (float, tol={tol}): ref={ref_val}, cand={cand_val}, diff={}",
                (ref_val - cand_val).abs()
            ),
            Self::FrameCountMismatch {
                matched,
                ref_count,
                cand_count,
            } => write!(
                f,
                "frame count mismatch after {matched} matching frames: ref={ref_count}, cand={cand_count}"
            ),
        }
    }
}

/// Deterministically compares two oracle dumps (returns matched frame count on success).
///
/// Mirrors `tools/oracle_compare.py` check order: frame ID, unexpected candidate
/// fields, missing reference fields, type tag, exact int, finite tolerant float
/// (`!(r.is_finite() && c.is_finite() && (r - c).abs() <= tol)`), and frame count.
pub fn compare_dumps(
    reference: &[DumpFrame],
    candidate: &[DumpFrame],
    tolerances: &Tolerances,
) -> Result<usize, CompareFailure> {
    if !tolerances.default_tol.is_finite() || tolerances.default_tol < 0.0 {
        return Err(CompareFailure::InvalidTolerance {
            field: None,
            value: tolerances.default_tol,
        });
    }
    for (k, &v) in &tolerances.fields {
        if !v.is_finite() || v < 0.0 {
            return Err(CompareFailure::InvalidTolerance {
                field: Some(k.clone()),
                value: v,
            });
        }
    }

    let n_ref = reference.len();
    let n_cand = candidate.len();
    let n_min = n_ref.min(n_cand);

    for idx in 0..n_min {
        let rf = &reference[idx];
        let cf = &candidate[idx];
        if rf.frame_index != cf.frame_index {
            return Err(CompareFailure::FrameIndexMismatch {
                position: idx,
                ref_id: rf.frame_index,
                cand_id: cf.frame_index,
            });
        }
        let frame_id = rf.frame_index;

        for (k, _) in cf.iter_ordered() {
            if rf.get(k).is_none() {
                return Err(CompareFailure::UnexpectedField {
                    frame_id,
                    field: k.to_string(),
                });
            }
        }

        for (name, r_val) in rf.iter_ordered() {
            let Some(c_val) = cf.get(name) else {
                return Err(CompareFailure::MissingField {
                    frame_id,
                    field: name.to_string(),
                });
            };
            match (r_val, c_val) {
                (DumpValue::Int(ri), DumpValue::Int(ci)) => {
                    if ri != ci {
                        return Err(CompareFailure::IntMismatch {
                            frame_id,
                            field: name.to_string(),
                            ref_val: ri,
                            cand_val: ci,
                        });
                    }
                }
                (DumpValue::Float(rv), DumpValue::Float(cv)) => {
                    let tol = tolerances.for_field(name);
                    if !(rv.is_finite() && cv.is_finite() && (rv - cv).abs() <= tol) {
                        return Err(CompareFailure::FloatMismatch {
                            frame_id,
                            field: name.to_string(),
                            tol,
                            ref_val: rv,
                            cand_val: cv,
                        });
                    }
                }
                _ => {
                    return Err(CompareFailure::TypeMismatch {
                        frame_id,
                        field: name.to_string(),
                        ref_tag: r_val.tag(),
                        cand_tag: c_val.tag(),
                    });
                }
            }
        }
    }

    if n_ref != n_cand {
        return Err(CompareFailure::FrameCountMismatch {
            matched: n_min,
            ref_count: n_ref,
            cand_count: n_cand,
        });
    }
    Ok(n_min)
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn synthetic_oracle_ref_dumps_and_tolerances_load_and_self_compare() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("oracle").unwrap();
        vfs.write(
            "oracle/tolerances.json",
            br#"{"truck_hour": 0.001, "truck_still": 0.001}"#,
        )
        .unwrap();
        let fields = load_tolerances_from_vfs(&vfs, "oracle/tolerances.json").unwrap();
        assert_eq!(fields.get("truck_hour"), Some(&0.001));
        assert_eq!(fields.get("truck_still"), Some(&0.001));
        let tols = Tolerances {
            default_tol: DEFAULT_FLOAT_TOL,
            fields,
        };

        let mut menu_dump = String::new();
        for f in 0..3i64 {
            let snap = OracleFrameSnapshot {
                frame_index: f,
                paused: false,
                no_frame: false,
                render_flags: 0,
                world_loaded: 0,
                money: 0.0,
                hd_time: 0.0,
                ai_time: 0.0,
                state_dump_pos: 0,
                truck: None,
                player_car: None,
                players: None,
            };
            menu_dump.push_str(&snap.format_dump_text());
        }
        vfs.write("oracle/menu_idle.ref.dump", menu_dump.as_bytes())
            .unwrap();

        let mut drive_dump = String::new();
        for f in 0..4i64 {
            let snap = OracleFrameSnapshot {
                frame_index: f,
                paused: false,
                no_frame: false,
                render_flags: 1,
                world_loaded: 1,
                money: 1000.0,
                hd_time: f as f64 * 0.016,
                ai_time: f as f64 * 0.016,
                state_dump_pos: 0,
                truck: Some(TruckSnapshot {
                    hour: 12.0,
                    stillness: 0.0,
                }),
                player_car: Some(PlayerCarSnapshot {
                    pos: [10.0 + f as f32, 20.0, 1.5],
                    vel: [5.0, 0.25, 0.0],
                    angvel: [0.0, 0.0, 0.1],
                    fwd: [0.0, 1.0, 0.0],
                    up: [0.0, 0.0, 1.0],
                    fuel: 0.9,
                    wear: 0.05,
                }),
                players: Some(PlayersSnapshot {
                    logged: vec![
                        PlayerSlotSnapshot {
                            vrid: 0,
                            kind: 1,
                            place: 1,
                            pos: [10.0 + f as f64, 20.0, 1.5],
                        },
                        PlayerSlotSnapshot {
                            vrid: 1,
                            kind: 2,
                            place: 2,
                            pos: [50.0, 12.0, 1.0],
                        },
                    ],
                    total_count: 2,
                }),
            };
            drive_dump.push_str(&snap.format_dump_text());
        }
        vfs.write("oracle/short_drive.ref.dump", drive_dump.as_bytes())
            .unwrap();

        for (rel, expected_frames, expect_live_car) in [
            ("oracle/menu_idle.ref.dump", 3usize, false),
            ("oracle/short_drive.ref.dump", 4usize, true),
        ] {
            let frames = load_dump_from_vfs(&vfs, rel).unwrap();
            assert_eq!(frames.len(), expected_frames);
            assert_eq!(compare_dumps(&frames, &frames, &tols), Ok(expected_frames));
            assert!(
                frames.iter().all(|f| f.get("has_player_car").is_some()),
                "{rel}: every v2 frame must include has_player_car"
            );
            let live_car_frames: Vec<_> = frames
                .iter()
                .filter(|f| f.get("has_player_car") == Some(DumpValue::Int(1)))
                .collect();
            if expect_live_car {
                assert!(
                    !live_car_frames.is_empty(),
                    "{rel}: expected live player_car frames in v2 ref dump"
                );
                let first = live_car_frames[0];
                for key in [
                    "pcar_pos_x",
                    "pcar_pos_y",
                    "pcar_pos_z",
                    "pcar_vel_x",
                    "pcar_vel_y",
                    "pcar_vel_z",
                    "pcar_angvel_x",
                    "pcar_angvel_y",
                    "pcar_angvel_z",
                    "pcar_fwd_x",
                    "pcar_fwd_y",
                    "pcar_fwd_z",
                    "pcar_up_x",
                    "pcar_up_y",
                    "pcar_up_z",
                    "pcar_fuel",
                    "pcar_wear",
                    "p0_x",
                    "p0_y",
                    "p0_z",
                ] {
                    assert!(
                        matches!(first.get(key), Some(DumpValue::Float(v)) if v.is_finite()),
                        "{rel}: missing or non-finite v2 field {key}"
                    );
                }
                let has_nonzero_pos = live_car_frames.iter().any(
                    |f| matches!(f.get("pcar_pos_x"), Some(DumpValue::Float(v)) if v.abs() > 1.0),
                );
                let has_nonzero_vel = live_car_frames.iter().any(
                    |f| matches!(f.get("pcar_vel_x"), Some(DumpValue::Float(v)) if v.abs() > 0.5),
                );
                let has_nonzero_ai = live_car_frames
                    .iter()
                    .any(|f| matches!(f.get("p1_x"), Some(DumpValue::Float(v)) if v.abs() > 1.0));
                assert!(has_nonzero_pos, "{rel}: expected non-zero pcar_pos_x");
                assert!(has_nonzero_vel, "{rel}: expected non-zero pcar_vel_x");
                assert!(
                    has_nonzero_ai,
                    "{rel}: expected non-zero p1_x (non-player AI)"
                );
            } else {
                assert!(
                    live_car_frames.is_empty(),
                    "{rel}: menu_idle must not emit live player_car frames"
                );
            }
        }
    }

    #[test]
    fn snapshot_formatting_preserves_gt8_players_empty_list_and_compact_floats() {
        let snap = OracleFrameSnapshot {
            frame_index: 42,
            paused: true,
            no_frame: false,
            render_flags: 0xFFFF_FFFE,
            world_loaded: 2,
            money: -0.0,
            hd_time: 1e-12,
            ai_time: 1.5e20,
            state_dump_pos: 123,
            truck: Some(TruckSnapshot {
                hour: 14.5,
                stillness: 0.25,
            }),
            player_car: Some(PlayerCarSnapshot {
                pos: [-123.5, 456.25, 12.75],
                vel: [-0.0, 22.5, -0.125],
                angvel: [0.01, -0.02, 0.03],
                fwd: [0.0, 1.0, 0.0],
                up: [0.0, 0.0, 1.0],
                fuel: 0.875,
                wear: 0.125,
            }),
            players: Some(PlayersSnapshot {
                logged: (0..10)
                    .map(|i| PlayerSlotSnapshot {
                        vrid: i,
                        kind: i + 10,
                        place: i + 100,
                        pos: [f64::from(i) * 10.5, -0.0, f64::from(i) - 5.25],
                    })
                    .collect(),
                total_count: 19,
            }),
        };
        let text = snap.format_dump_text();
        let parsed = parse_dump(&text).unwrap();
        assert_eq!(parsed.len(), 1);
        let f = &parsed[0];
        assert_eq!(f.frame_index, 42);
        assert_eq!(f.get("render_flags"), Some(DumpValue::Int(0xFFFF_FFFE)));
        assert_eq!(f.get("world_loaded"), Some(DumpValue::Int(2)));
        assert_eq!(f.get("has_player_car"), Some(DumpValue::Int(1)));
        assert_eq!(f.get("pcar_pos_x"), Some(DumpValue::Float(-123.5)));
        assert_eq!(f.get("pcar_vel_x"), Some(DumpValue::Float(0.0)));
        assert_eq!(f.get("pcar_angvel_z"), Some(DumpValue::Float(0.03)));
        assert_eq!(f.get("pcar_fwd_y"), Some(DumpValue::Float(1.0)));
        assert_eq!(f.get("pcar_up_z"), Some(DumpValue::Float(1.0)));
        assert_eq!(f.get("pcar_fuel"), Some(DumpValue::Float(0.875)));
        assert_eq!(f.get("pcar_wear"), Some(DumpValue::Float(0.125)));
        assert_eq!(f.get("p7_vrid"), Some(DumpValue::Int(7)));
        assert_eq!(f.get("p7_x"), Some(DumpValue::Float(73.5)));
        assert_eq!(f.get("p7_y"), Some(DumpValue::Float(0.0)));
        assert_eq!(f.get("p7_z"), Some(DumpValue::Float(1.75)));
        assert_eq!(f.get("p8_vrid"), None); // capped at 8 logged slots
        assert_eq!(f.get("p8_x"), None);
        assert_eq!(f.get("player_count"), Some(DumpValue::Int(19))); // total preserved!
        assert!(text.contains("f money 0\n"));
        assert!(text.contains("f pcar_vel_x 0\n"));
        assert!(text.contains("f p0_y 0\n"));
        assert!(text.contains("f hd_time 1e-12\n"));
        assert_eq!(
            compare_dumps(&parsed, &parsed, &Tolerances::default()),
            Ok(1)
        );

        // Non-finite v2 player_car / AI position values must fail compare_dumps
        let mut nan_snap = snap.clone();
        nan_snap.player_car.as_mut().unwrap().fuel = f32::NAN;
        let nan_parsed = parse_dump(&nan_snap.format_dump_text()).unwrap();
        assert!(matches!(
            compare_dumps(&nan_parsed, &nan_parsed, &Tolerances::default()),
            Err(CompareFailure::FloatMismatch { ref field, .. }) if field == "pcar_fuel"
        ));
        let mut inf_snap = snap;
        inf_snap.players.as_mut().unwrap().logged[0].pos[2] = f64::INFINITY;
        let inf_parsed = parse_dump(&inf_snap.format_dump_text()).unwrap();
        assert!(matches!(
            compare_dumps(&inf_parsed, &inf_parsed, &Tolerances::default()),
            Err(CompareFailure::FloatMismatch { ref field, .. }) if field == "p0_z"
        ));

        // has_players = true with 0 logged entries (sentinel pointing to itself) and player_car = None
        let empty_list = OracleFrameSnapshot {
            frame_index: 0,
            paused: false,
            no_frame: false,
            render_flags: 0,
            world_loaded: 0,
            money: 0.0,
            hd_time: 0.0,
            ai_time: 0.0,
            state_dump_pos: 0,
            truck: None,
            player_car: None,
            players: Some(PlayersSnapshot {
                logged: Vec::new(),
                total_count: 0,
            }),
        };
        let parsed2 = parse_dump(&empty_list.format_dump_text()).unwrap();
        assert_eq!(parsed2[0].get("has_player_car"), Some(DumpValue::Int(0)));
        assert_eq!(parsed2[0].get("pcar_pos_x"), None);
        assert_eq!(parsed2[0].get("has_players"), Some(DumpValue::Int(1)));
        assert_eq!(parsed2[0].get("player_count"), Some(DumpValue::Int(0)));
    }

    #[test]
    fn compare_dumps_all_mismatch_classifications_and_base0_ints() {
        let base = parse_dump(
            "# comment\n\nFRAME 0\ni hex 0x10\ni oct -0o10\ni bin 0b101\ni min -9223372036854775808\nf x 10.0\n",
        )
        .unwrap();
        assert_eq!(base[0].get("hex"), Some(DumpValue::Int(16)));
        assert_eq!(base[0].get("oct"), Some(DumpValue::Int(-8)));
        assert_eq!(base[0].get("bin"), Some(DumpValue::Int(5)));
        assert_eq!(base[0].get("min"), Some(DumpValue::Int(i64::MIN)));
        assert!(parse_base0_i64("010").is_err()); // Python 3 rejects leading zero decimal
        assert_eq!(parse_base0_i64("000"), Ok(0));

        let tols = Tolerances::default();
        // Float within tol passes; beyond tol fails
        let ok_cand = parse_dump(
            "FRAME 0\ni hex 16\ni oct -8\ni bin 5\ni min -9223372036854775808\nf x 10.00005\n",
        )
        .unwrap();
        assert_eq!(compare_dumps(&base, &ok_cand, &tols), Ok(1));

        let bad_float = parse_dump(
            "FRAME 0\ni hex 16\ni oct -8\ni bin 5\ni min -9223372036854775808\nf x 10.5\n",
        )
        .unwrap();
        assert!(matches!(
            compare_dumps(&base, &bad_float, &tols),
            Err(CompareFailure::FloatMismatch { frame_id: 0, .. })
        ));

        // NaN and Inf both rejected
        let nan_dump = parse_dump("FRAME 0\nf v NaN\n").unwrap();
        assert!(matches!(
            compare_dumps(&nan_dump, &nan_dump, &tols),
            Err(CompareFailure::FloatMismatch { .. })
        ));
        let inf_dump = parse_dump("FRAME 0\nf v inf\n").unwrap();
        assert!(matches!(
            compare_dumps(&inf_dump, &inf_dump, &tols),
            Err(CompareFailure::FloatMismatch { .. })
        ));

        // Int mismatch, type mismatch, unexpected/missing field, frame idx/count, bad tol
        let r0 = parse_dump("FRAME 0\ni a 1\n").unwrap();
        let c_int = parse_dump("FRAME 0\ni a 2\n").unwrap();
        assert!(matches!(
            compare_dumps(&r0, &c_int, &tols),
            Err(CompareFailure::IntMismatch { .. })
        ));
        let c_type = parse_dump("FRAME 0\nf a 1.0\n").unwrap();
        assert!(matches!(
            compare_dumps(&r0, &c_type, &tols),
            Err(CompareFailure::TypeMismatch { .. })
        ));
        let c_extra = parse_dump("FRAME 0\ni a 1\ni b 2\n").unwrap();
        assert!(matches!(
            compare_dumps(&r0, &c_extra, &tols),
            Err(CompareFailure::UnexpectedField { .. })
        ));
        let c_miss = parse_dump("FRAME 0\n").unwrap();
        assert!(matches!(
            compare_dumps(&r0, &c_miss, &tols),
            Err(CompareFailure::MissingField { .. })
        ));
        let c_fidx = parse_dump("FRAME 1\ni a 1\n").unwrap();
        assert!(matches!(
            compare_dumps(&r0, &c_fidx, &tols),
            Err(CompareFailure::FrameIndexMismatch { .. })
        ));
        let c_fcnt = parse_dump("FRAME 0\ni a 1\nFRAME 1\ni a 1\n").unwrap();
        assert!(matches!(
            compare_dumps(&r0, &c_fcnt, &tols),
            Err(CompareFailure::FrameCountMismatch { .. })
        ));
        assert!(matches!(
            compare_dumps(&r0, &r0, &Tolerances::with_default(-0.1)),
            Err(CompareFailure::InvalidTolerance { field: None, .. })
        ));
        assert!(matches!(
            compare_dumps(&r0, &r0, &Tolerances::with_default(f64::NAN)),
            Err(CompareFailure::InvalidTolerance { field: None, .. })
        ));

        // Malformed dumps rejected with line numbers
        assert!(parse_dump("i stray 1\n").is_err());
        assert!(parse_dump("FRAME\n").is_err());
        assert!(parse_dump("FRAME 0\nx bad 1\n").is_err());
    }

    #[test]
    fn tolerances_json_escapes_surrogates_and_rejects_malformed() {
        let parsed = parse_tolerances_json(
            r#" { "a\nb": 1e-3, "dup": 0.5, "dup": -0.0, "pair_\uD83D\uDE00": 2.25 } "#,
        )
        .unwrap();
        assert_eq!(parsed.get("a\nb"), Some(&1e-3));
        assert_eq!(parsed.get("dup"), Some(&0.0));
        assert_eq!(parsed.get("pair_\u{1F600}"), Some(&2.25));
        assert_eq!(parse_tolerances_json("{}").unwrap().len(), 0);

        // Reject negative, trailing junk, non-object, lone surrogate, control char, \u+XXX sign
        assert!(parse_tolerances_json(r#"{"a": -0.1}"#).is_err());
        assert!(parse_tolerances_json(r#"{"a": 1} trailing"#).is_err());
        assert!(parse_tolerances_json("[1, 2]").is_err());
        assert!(parse_tolerances_json(r#"{"\uD800": 1}"#).is_err());
        assert!(parse_tolerances_json(r#"{"\u+041": 1}"#).is_err());
        assert!(parse_tolerances_json("{\"a\x01\": 1}").is_err());

        // Large valid JSON near the 256 KiB cap parses in linear O(n) time
        let mut large_json = String::from("{");
        for i in 0..8_000 {
            if i > 0 {
                large_json.push(',');
            }
            let _ = write!(large_json, "\"field_{i:05}\":0.001");
        }
        large_json.push('}');
        assert!(large_json.len() < MAX_TOLERANCES_BYTES);
        assert_eq!(parse_tolerances_json(&large_json).unwrap().len(), 8_000);

        // Vfs size cap check
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("oracle").unwrap();
        vfs.write("big.json", &vec![b' '; MAX_TOLERANCES_BYTES + 1])
            .unwrap();
        assert!(matches!(
            load_tolerances_from_vfs(&vfs, "big.json"),
            Err(OracleError::TooLarge { .. })
        ));
    }
}
