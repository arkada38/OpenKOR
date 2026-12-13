//! Explicit little-endian `.pl1` `XAI` save/load wire records and chunk codecs
//! matching `src/ai/ai_saveload_format.h`, `src/ai/ai_saveload.cpp`,
//! `src/ai/ai_stl_legacy.cpp` (`Ai_SaveGlobals`/`Ai_LoadGlobals`),
//! `src/ai/cargo_orders.cpp` (`Order_Save`), and `src/ai/ai_drivers.cpp`
//! (`Player_Save`/`Player_Load`/`Player_SaveX`/`Player_SaveRecord`/`DriverRec_Load`).
//!
//! All trust-boundary decoders check remaining byte counts before allocating and
//! return typed [`SaveLoadError`] values without panicking on corrupt or truncated
//! `.pl1` data. Internal strings are UTF-8; CP1251 conversion happens strictly at
//! the binary boundary via [`openkor_formats::cp1251`].

use core::fmt;

use openkor_formats::cp1251::{decode_cp1251, encode_cp1251};
use openkor_formats::wire::{LeReader, LeWriter, WireCodec, WireError};
use openkor_road::PositionId;
use openkor_script::way::{ChunkReader, ChunkWriter, WayError};

/// Retail `GLBL` version magic (`k_ag66fd64` in `ai_stl_legacy.cpp`).
pub const RETAIL_GLBL_VERSION: u32 = 0x8234_5637;

const TAG_TOTL: [u8; 4] = *b"TOTL";
const TAG_GLBL: [u8; 4] = *b"GLBL";
const TAG_PLRS: [u8; 4] = *b"PLRS";
const TAG_PLYR: [u8; 4] = *b"PLYR";
const TAG_PLYD: [u8; 4] = *b"PLYD";
const TAG_PLYX: [u8; 4] = *b"PLYX";
const TAG_PVEH: [u8; 4] = *b"PVEH";
const TAG_SVEH: [u8; 4] = *b"SVEH";
const TAG_DSST: [u8; 4] = *b"DSST";
const TAG_NBLK: [u8; 4] = *b"NBLK";
const TAG_SBLK: [u8; 4] = *b"SBLK";
const TAG_RBOX: [u8; 4] = *b"RBOX";
const TAG_GILT: [u8; 4] = *b"GILT";
const TAG_CGLT: [u8; 4] = *b"CGLT";
const TAG_TWNS: [u8; 4] = *b"TWNS";
const TAG_TOWN: [u8; 4] = *b"TOWN";
const TAG_TNDE: [u8; 4] = *b"TNDE";
const TAG_PRSS: [u8; 4] = *b"PRSS";
const TAG_PRNT: [u8; 4] = *b"PRNT";
const TAG_ORDR: [u8; 4] = *b"ORDR";
const TAG_VHCL: [u8; 4] = *b"VHCL";
const TAG_RDDD: [u8; 4] = *b"RDDD";
const TAG_ROAD: [u8; 4] = *b"ROAD";
const TAG_AMBS: [u8; 4] = *b"AMBS";
const TAG_AMBU: [u8; 4] = *b"AMBU";
const TAG_OBSS: [u8; 4] = *b"OBSS";
const TAG_OBST: [u8; 4] = *b"OBST";

/// Minimum serialized byte sizes used to cap pre-allocation on untrusted counts.
const MIN_I32_BYTES: usize = 4;
const MIN_COUNTED_NAME_BYTES: usize = 4;
const MIN_F64_BYTES: usize = 8;
const MIN_ORDER_WIRE_BYTES: usize = 120;

/// Typed error returned while decoding binary `.pl1` AI save data.
#[derive(Debug)]
pub enum SaveLoadError {
    /// Input ended before the expected field or element count could be read.
    UnexpectedEof,
    /// Trailing unread bytes remained after decoding a fixed or bounded chunk.
    TrailingBytes { expected: usize, actual: usize },
    /// A signed 32-bit length or count field was negative.
    NegativeCount(i32),
    /// A chunk header tag did not match the expected four-byte identifier.
    UnexpectedTag { expected: [u8; 4], actual: [u8; 4] },
    /// A NUL-terminated string had no `0x00` byte within the remaining slice.
    UnterminatedString,
    /// Underlying little-endian wire error from [`openkor_formats::wire`].
    Wire(WireError),
    /// Underlying 4-byte-aligned chunk framing error from [`openkor_script::way`].
    Chunk(WayError),
}

impl fmt::Display for SaveLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("unexpected EOF in AI save stream"),
            Self::TrailingBytes { expected, actual } => {
                write!(
                    f,
                    "AI save chunk trailing bytes: expected {expected}, got {actual}"
                )
            }
            Self::NegativeCount(n) => write!(f, "negative count/length in AI save stream: {n}"),
            Self::UnexpectedTag { expected, actual } => {
                write!(
                    f,
                    "unexpected chunk tag: expected {expected:?}, got {actual:?}"
                )
            }
            Self::UnterminatedString => f.write_str("unterminated NUL string in AI save stream"),
            Self::Wire(err) => write!(f, "wire decode error: {err}"),
            Self::Chunk(err) => write!(f, "chunk framing error: {err}"),
        }
    }
}

impl std::error::Error for SaveLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Wire(err) => Some(err),
            Self::Chunk(err) => Some(err),
            _ => None,
        }
    }
}

impl From<WireError> for SaveLoadError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl From<WayError> for SaveLoadError {
    fn from(err: WayError) -> Self {
        Self::Chunk(err)
    }
}

// ---------------------------------------------------------------------------
// Retail time rebasing, player name recovery, and shared wire helpers

/// Rebases a saved timestamp to `current_now` (`Save_RebaseTime`).
///
/// Bitwise `f64::MAX` (`0x7FEFFFFFFFFFFFFF`) is preserved unchanged; all other
/// values return `(current_now - saved_now) + saved_time`.
#[must_use]
#[inline]
pub fn rebase_time(saved_time: f64, current_now: f64, saved_now: f64) -> f64 {
    if saved_time.to_bits() == f64::MAX.to_bits() {
        return saved_time;
    }
    (current_now - saved_now) + saved_time
}

/// Decodes a NUL-terminated CP1251 player name from a `PLYR` payload (`AiSave_ReadPlayerName`).
///
/// If `buf` begins with `"PLYD"` (legacy 0-byte name from pre-fix builds), returns a
/// synthetic `$$$_REC_<seq>` name (incrementing `legacy_seq` via wrapping addition) and
/// consumes `0` bytes so the `"PLYD"` chunk header stays intact. Safely supports slices
/// shorter than 4 bytes (e.g. `b"A\0"`, `b"\0"`).
pub fn read_player_name(
    buf: &[u8],
    legacy_seq: &mut u32,
) -> Result<(String, usize), SaveLoadError> {
    if buf.starts_with(&TAG_PLYD) {
        *legacy_seq = legacy_seq.wrapping_add(1);
        return Ok((format!("$$$_REC_{}", *legacy_seq), 0));
    }
    let nul = buf
        .iter()
        .position(|&b| b == 0)
        .ok_or(SaveLoadError::UnterminatedString)?;
    Ok((decode_cp1251(&buf[..nul]), nul + 1))
}

/// Retail runtime filter (`len > 1`) matching `NamedRecs_Load` (`ai_stl_legacy.cpp:749`)
/// and `Player_Load` `vec152` (`ai_drivers.cpp:1808`), dropping both `None` (`len == 0`)
/// and `Some("")` (`len == 1, [0]`) driver references while wire codecs stay lossless.
#[must_use]
#[inline]
pub fn is_non_empty_player_ref(name: Option<&str>) -> bool {
    matches!(name, Some(s) if !s.is_empty())
}

fn checked_count_u32(
    count: u32,
    min_elem_bytes: usize,
    remaining: usize,
) -> Result<usize, SaveLoadError> {
    let n = count as usize;
    if n > remaining / min_elem_bytes {
        return Err(SaveLoadError::UnexpectedEof);
    }
    Ok(n)
}

fn checked_count_i32(
    count: i32,
    min_elem_bytes: usize,
    remaining: usize,
) -> Result<usize, SaveLoadError> {
    if count < 0 {
        return Err(SaveLoadError::NegativeCount(count));
    }
    checked_count_u32(count as u32, min_elem_bytes, remaining)
}

/// Reads a retail counted CP1251 name (`i32 len` + `len` bytes):
/// `len == 0` → `None`, `len == 1, [0]` → `Some("")`, `len > 1` → decoded UTF-8.
fn read_counted_name(r: &mut LeReader<'_>) -> Result<Option<String>, SaveLoadError> {
    let raw_len = r.read_i32()?;
    if raw_len < 0 {
        return Err(SaveLoadError::NegativeCount(raw_len));
    }
    if raw_len == 0 {
        return Ok(None);
    }
    let bytes = r.read_bytes(raw_len as usize)?;
    let trimmed = bytes.strip_suffix(&[0]).unwrap_or(bytes);
    Ok(Some(decode_cp1251(trimmed)))
}

/// Writes a retail counted CP1251 name: `None` → `0i32`, `Some(s)` → `(len+1)i32 + cp1251 + 0`.
fn write_counted_name(w: &mut LeWriter, name: Option<&str>) {
    match name {
        None => w.write_i32(0),
        Some(s) => {
            let enc = encode_cp1251(s);
            let len = i32::try_from(enc.len() + 1).expect("counted name exceeds i32::MAX");
            w.write_i32(len);
            w.write_bytes(&enc);
            w.write_u8(0);
        }
    }
}

/// Reads a `PositionId` in retail save wire order `(flags/m_24, node, road, t, segment, object, m_28)`.
pub fn read_position_wire(r: &mut LeReader<'_>) -> Result<PositionId, WireError> {
    let flags = r.read_i32()?;
    let node = r.read_i32()?;
    let road = r.read_i32()?;
    let t = r.read_f64()?;
    let segment = r.read_i32()?;
    let object = r.read_i32()?;
    let m_28 = r.read_i32()?;
    Ok(PositionId {
        road,
        node,
        t,
        segment,
        object,
        flags,
        m_28,
    })
}

/// Writes a `PositionId` in retail save wire order `(flags/m_24, node, road, t, segment, object, m_28)`.
pub fn write_position_wire(w: &mut LeWriter, pos: PositionId) {
    w.write_i32(pos.flags);
    w.write_i32(pos.node);
    w.write_i32(pos.road);
    w.write_f64(pos.t);
    w.write_i32(pos.segment);
    w.write_i32(pos.object);
    w.write_i32(pos.m_28);
}

fn ensure_consumed(r: &LeReader<'_>, total: usize) -> Result<(), SaveLoadError> {
    if !r.is_empty() {
        return Err(SaveLoadError::TrailingBytes {
            expected: r.position(),
            actual: total,
        });
    }
    Ok(())
}

fn expect_tag(actual: [u8; 4], expected: [u8; 4]) -> Result<(), SaveLoadError> {
    if actual != expected {
        return Err(SaveLoadError::UnexpectedTag { expected, actual });
    }
    Ok(())
}

fn write_chunk(cw: &mut ChunkWriter, tag: [u8; 4], payload: &[u8]) {
    let at = cw.begin_block(tag);
    cw.write_bytes(payload);
    cw.end_block(at);
}

fn decode_chunk_list<T>(
    payload: &[u8],
    item_tag: [u8; 4],
    mut decode_item: impl FnMut(&[u8]) -> Result<T, SaveLoadError>,
) -> Result<Vec<T>, SaveLoadError> {
    let mut list = ChunkReader::new(payload, 0, payload.len());
    let mut items = Vec::new();
    while list.has_more() {
        let (ch, cp) = list.next_chunk()?;
        expect_tag(ch.tag, item_tag)?;
        items.push(decode_item(cp)?);
    }
    Ok(items)
}

fn write_chunk_list<T>(
    cw: &mut ChunkWriter,
    list_tag: [u8; 4],
    item_tag: [u8; 4],
    items: &[T],
    encode_item: impl Fn(&T) -> Vec<u8>,
) {
    let at = cw.begin_block(list_tag);
    for item in items {
        write_chunk(cw, item_tag, &encode_item(item));
    }
    cw.end_block(at);
}

// ---------------------------------------------------------------------------
// Fixed-width wire records (`src/ai/ai_saveload_format.h` + `WaypointWire`)

/// 8-byte chunk header (`AiSaveChunkHeaderWire`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChunkHeaderWire {
    pub tag: [u8; 4],
    pub size: i32,
}

impl WireCodec for ChunkHeaderWire {
    const WIRE_SIZE: usize = 8;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            tag: r.read_array::<4>()?,
            size: r.read_i32()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_bytes(&self.tag);
        w.write_i32(self.size);
    }
}

/// 40-byte wire layout shared by `ORDR` and `TNDE` node payloads (`AiSaveOrderNodeWire`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OrderNodeWire {
    pub f0: u32,
    pub f4: u32,
    pub f12: u32,
    pub f16: f64,
    pub f24: f64,
    pub reserved0: u32,
    pub reserved1: u32,
    pub f8: u32,
}

impl WireCodec for OrderNodeWire {
    const WIRE_SIZE: usize = 40;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            f0: r.read_u32()?,
            f4: r.read_u32()?,
            f12: r.read_u32()?,
            f16: r.read_f64()?,
            f24: r.read_f64()?,
            reserved0: r.read_u32()?,
            reserved1: r.read_u32()?,
            f8: r.read_u32()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_u32(self.f0);
        w.write_u32(self.f4);
        w.write_u32(self.f12);
        w.write_f64(self.f16);
        w.write_f64(self.f24);
        w.write_u32(self.reserved0);
        w.write_u32(self.reserved1);
        w.write_u32(self.f8);
    }
}

/// 44-byte `TNDE` chunk payload inside `TOWN` (`AiSaveTownNodeWire`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TownNodeWire {
    pub entry_index: i32,
    pub node: OrderNodeWire,
}

impl WireCodec for TownNodeWire {
    const WIRE_SIZE: usize = 44;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            entry_index: r.read_i32()?,
            node: OrderNodeWire::decode_from(r)?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_i32(self.entry_index);
        self.node.encode_to(w);
    }
}

/// 89-byte fixed prefix of a `PRNT` chunk before optional `ORDR`/`VHCL` subchunks
/// (`AiSavePresentHeaderWire`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PresentHeaderWire {
    pub f8: u32,
    pub f12: u32,
    pub f16: u32,
    pub f24: u32,
    pub f0: u32,
    pub pos: [f64; 3],
    pub road_pos: PositionId,
    pub time96: f64,
    pub flag104: u8,
    pub f108: u32,
}

impl Default for PresentHeaderWire {
    fn default() -> Self {
        Self {
            f8: 0,
            f12: 0,
            f16: 0,
            f24: 0,
            f0: 0,
            pos: [0.0; 3],
            road_pos: PositionId::nowhere(),
            time96: f64::MAX,
            flag104: 0,
            f108: u32::MAX,
        }
    }
}

impl WireCodec for PresentHeaderWire {
    const WIRE_SIZE: usize = 89;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        let f8 = r.read_u32()?;
        let f12 = r.read_u32()?;
        let f16 = r.read_u32()?;
        let f24 = r.read_u32()?;
        let f0 = r.read_u32()?;
        let pos = [r.read_f64()?, r.read_f64()?, r.read_f64()?];
        let road_pos = read_position_wire(r)?;
        let time96 = r.read_f64()?;
        let flag104 = r.read_u8()?;
        let f108 = r.read_u32()?;
        Ok(Self {
            f8,
            f12,
            f16,
            f24,
            f0,
            pos,
            road_pos,
            time96,
            flag104,
            f108,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_u32(self.f8);
        w.write_u32(self.f12);
        w.write_u32(self.f16);
        w.write_u32(self.f24);
        w.write_u32(self.f0);
        for &c in &self.pos {
            w.write_f64(c);
        }
        write_position_wire(w, self.road_pos);
        w.write_f64(self.time96);
        w.write_u8(self.flag104);
        w.write_u32(self.f108);
    }
}

/// 2-byte ambush flags (`AiSaveAmbushFlagsWire`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AmbushFlagsWire {
    pub f240: u8,
    pub f28: u8,
}

impl WireCodec for AmbushFlagsWire {
    const WIRE_SIZE: usize = 2;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            f240: r.read_u8()?,
            f28: r.read_u8()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_u8(self.f240);
        w.write_u8(self.f28);
    }
}

/// 12-byte vehicle service slot (`AiSaveServiceSlotWire`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ServiceSlotWire {
    pub dw0: u32,
    pub d8: f64,
}

impl WireCodec for ServiceSlotWire {
    const WIRE_SIZE: usize = 12;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            dw0: r.read_u32()?,
            d8: r.read_f64()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_u32(self.dw0);
        w.write_f64(self.d8);
    }
}

/// 36-byte route entry inside `DSST` (`AiSaveRouteEntryWire`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RouteEntryWire {
    pub pos: PositionId,
    pub i32_field: i32,
}

impl WireCodec for RouteEntryWire {
    const WIRE_SIZE: usize = 36;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            pos: read_position_wire(r)?,
            i32_field: r.read_i32()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        write_position_wire(w, self.pos);
        w.write_i32(self.i32_field);
    }
}

/// 10-byte waypoint wire entry (`Waypoint_Save` / `Waypoint_Load` in `ai_drivers.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WaypointWire {
    pub dir: i16,
    pub node: i32,
    pub edge_id: i32,
}

impl WireCodec for WaypointWire {
    const WIRE_SIZE: usize = 10;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        let dir = r.read_u16()? as i16;
        let node = r.read_i32()?;
        let edge_id = r.read_i32()?;
        Ok(Self { dir, node, edge_id })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_u16(self.dir as u16);
        w.write_i32(self.node);
        w.write_i32(self.edge_id);
    }
}

/// 12-byte `CGLT` chunk payload (`AiSaveCgltWire`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CgltWire {
    pub i8: i32,
    pub d0: f64,
}

impl WireCodec for CgltWire {
    const WIRE_SIZE: usize = 12;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            i8: r.read_i32()?,
            d0: r.read_f64()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_i32(self.i8);
        w.write_f64(self.d0);
    }
}

/// 27-byte tail inside `GILT` following two `CGLT` subchunks (`AiSaveGiltTailWire`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GiltTailWire {
    pub b0: u8,
    pub d40: f64,
    pub d48: f64,
    pub d56: f64,
    pub b64: u8,
    pub b1: u8,
}

impl WireCodec for GiltTailWire {
    const WIRE_SIZE: usize = 27;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            b0: r.read_u8()?,
            d40: r.read_f64()?,
            d48: r.read_f64()?,
            d56: r.read_f64()?,
            b64: r.read_u8()?,
            b1: r.read_u8()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_u8(self.b0);
        w.write_f64(self.d40);
        w.write_f64(self.d48);
        w.write_f64(self.d56);
        w.write_u8(self.b64);
        w.write_u8(self.b1);
    }
}

/// 31-byte compact `PLYX` payload (`AiSavePlayerXWire`).
///
/// Uses signed `i16` for road-position fields to match `Pl_16` sign extension in
/// `Player_Load` (`ai_drivers.cpp:1851-1857`), preserving `-1` sentinels.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlayerXWire {
    pub i88: i32,
    pub m_24: i16,
    pub node: i16,
    pub road: i16,
    pub t: f32,
    pub segment: i16,
    pub object: i16,
    pub m_28: i16,
    pub d328: f32,
    pub d496: f32,
    pub b504: u8,
    pub b720: u8,
    pub b716: u8,
}

impl PlayerXWire {
    /// Expands the compact `i16`/`f32` position fields into a full [`PositionId`] with sign extension.
    #[must_use]
    pub fn position(&self) -> PositionId {
        PositionId {
            road: i32::from(self.road),
            node: i32::from(self.node),
            t: f64::from(self.t),
            segment: i32::from(self.segment),
            object: i32::from(self.object),
            flags: i32::from(self.m_24),
            m_28: i32::from(self.m_28),
        }
    }
}

impl WireCodec for PlayerXWire {
    const WIRE_SIZE: usize = 31;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            i88: r.read_i32()?,
            m_24: r.read_u16()? as i16,
            node: r.read_u16()? as i16,
            road: r.read_u16()? as i16,
            t: r.read_f32()?,
            segment: r.read_u16()? as i16,
            object: r.read_u16()? as i16,
            m_28: r.read_u16()? as i16,
            d328: r.read_f32()?,
            d496: r.read_f32()?,
            b504: r.read_u8()?,
            b720: r.read_u8()?,
            b716: r.read_u8()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        w.write_i32(self.i88);
        w.write_u16(self.m_24 as u16);
        w.write_u16(self.node as u16);
        w.write_u16(self.road as u16);
        w.write_f32(self.t);
        w.write_u16(self.segment as u16);
        w.write_u16(self.object as u16);
        w.write_u16(self.m_28 as u16);
        w.write_f32(self.d328);
        w.write_f32(self.d496);
        w.write_u8(self.b504);
        w.write_u8(self.b720);
        w.write_u8(self.b716);
    }
}

// ---------------------------------------------------------------------------
// Non-player structured chunks (`GLBL`, `OrderWire`, `DriverRecWire`, `ROAD`,
// `OBST`, `AMBU`, `TOWN`, `PRNT`)

/// Optional prefix tail of a `GLBL` chunk (`Lg_More` in `Ai_LoadGlobals`),
/// making invalid non-prefix field combinations unrepresentable.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum GlobalsTail {
    #[default]
    None,
    I15c(i32),
    I15cI160(i32, i32),
    Full {
        i15c: i32,
        i160: i32,
        d108: f64,
    },
}

/// `GLBL` chunk payload (`Ai_SaveGlobals` / `Ai_LoadGlobals`).
///
/// [`Self::decode_payload`] preserves raw un-rebased timestamps for lossless
/// round-tripping; call [`Self::rebase_times`] explicitly on load.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalsChunk {
    pub version: u32,
    pub way_crc: u32,
    pub saved_now: f64,
    pub d0f0: f64,
    pub d0f8: f64,
    pub d100: f64,
    pub d6d8: f64,
    pub d190: f64,
    pub d198: f64,
    pub d170: f64,
    pub rng_table: [u32; 55],
    pub reserved_rng_pad: u32,
    pub ids_a: Vec<i32>,
    pub i158: i32,
    pub d6a0: f64,
    pub i164: i32,
    pub b168: u8,
    pub i6e0: i32,
    pub ids_b: Vec<i32>,
    pub d6f8: f64,
    pub d710: f64,
    pub tail: GlobalsTail,
}

impl GlobalsChunk {
    /// Decodes a `GLBL` payload (excluding the 8-byte chunk header).
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let version = r.read_u32()?;
        let way_crc = r.read_u32()?;
        let saved_now = r.read_f64()?;
        let d0f0 = r.read_f64()?;
        let d0f8 = r.read_f64()?;
        let d100 = r.read_f64()?;
        let d6d8 = r.read_f64()?;
        let d190 = r.read_f64()?;
        let d198 = r.read_f64()?;
        let d170 = r.read_f64()?;
        let mut rng_table = [0u32; 55];
        for slot in &mut rng_table {
            *slot = r.read_u32()?;
        }
        let reserved_rng_pad = r.read_u32()?;
        let n_a = checked_count_i32(r.read_i32()?, MIN_I32_BYTES, r.remaining())?;
        let mut ids_a = Vec::with_capacity(n_a);
        for _ in 0..n_a {
            ids_a.push(r.read_i32()?);
        }
        let i158 = r.read_i32()?;
        let d6a0 = r.read_f64()?;
        let i164 = r.read_i32()?;
        let b168 = r.read_u8()?;
        let i6e0 = r.read_i32()?;
        let n_b = checked_count_i32(r.read_i32()?, MIN_I32_BYTES, r.remaining())?;
        let mut ids_b = Vec::with_capacity(n_b);
        for _ in 0..n_b {
            ids_b.push(r.read_i32()?);
        }
        let d6f8 = r.read_f64()?;
        let d710 = r.read_f64()?;

        let tail = if r.is_empty() {
            GlobalsTail::None
        } else {
            let i15c = r.read_i32()?;
            if r.is_empty() {
                GlobalsTail::I15c(i15c)
            } else {
                let i160 = r.read_i32()?;
                if r.is_empty() {
                    GlobalsTail::I15cI160(i15c, i160)
                } else {
                    let d108 = r.read_f64()?;
                    GlobalsTail::Full { i15c, i160, d108 }
                }
            }
        };
        ensure_consumed(&r, payload.len())?;

        Ok(Self {
            version,
            way_crc,
            saved_now,
            d0f0,
            d0f8,
            d100,
            d6d8,
            d190,
            d198,
            d170,
            rng_table,
            reserved_rng_pad,
            ids_a,
            i158,
            d6a0,
            i164,
            b168,
            i6e0,
            ids_b,
            d6f8,
            d710,
            tail,
        })
    }

    /// Encodes the `GLBL` payload (excluding the 8-byte chunk header).
    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(448);
        w.write_u32(self.version);
        w.write_u32(self.way_crc);
        w.write_f64(self.saved_now);
        w.write_f64(self.d0f0);
        w.write_f64(self.d0f8);
        w.write_f64(self.d100);
        w.write_f64(self.d6d8);
        w.write_f64(self.d190);
        w.write_f64(self.d198);
        w.write_f64(self.d170);
        for &v in &self.rng_table {
            w.write_u32(v);
        }
        w.write_u32(self.reserved_rng_pad);
        w.write_i32(i32::try_from(self.ids_a.len()).expect("GLBL ids_a exceeds i32::MAX"));
        w.write_i32_array(&self.ids_a);
        w.write_i32(self.i158);
        w.write_f64(self.d6a0);
        w.write_i32(self.i164);
        w.write_u8(self.b168);
        w.write_i32(self.i6e0);
        w.write_i32(i32::try_from(self.ids_b.len()).expect("GLBL ids_b exceeds i32::MAX"));
        w.write_i32_array(&self.ids_b);
        w.write_f64(self.d6f8);
        w.write_f64(self.d710);
        match self.tail {
            GlobalsTail::None => {}
            GlobalsTail::I15c(i15c) => w.write_i32(i15c),
            GlobalsTail::I15cI160(i15c, i160) => {
                w.write_i32(i15c);
                w.write_i32(i160);
            }
            GlobalsTail::Full { i15c, i160, d108 } => {
                w.write_i32(i15c);
                w.write_i32(i160);
                w.write_f64(d108);
            }
        }
        w.into_vec()
    }

    /// Rebases the exact retail 6+1 timestamps (`Ai_LoadGlobals`: NOT `saved_now` and NOT `d190`).
    pub fn rebase_times(&mut self, current_now: f64) {
        let saved = self.saved_now;
        self.d0f0 = rebase_time(self.d0f0, current_now, saved);
        self.d0f8 = rebase_time(self.d0f8, current_now, saved);
        self.d100 = rebase_time(self.d100, current_now, saved);
        self.d6d8 = rebase_time(self.d6d8, current_now, saved);
        self.d198 = rebase_time(self.d198, current_now, saved);
        self.d170 = rebase_time(self.d170, current_now, saved);
        if let GlobalsTail::Full { d108, .. } = &mut self.tail {
            *d108 = rebase_time(*d108, current_now, saved);
        }
    }
}

/// Fixed byte length of the serialized `OrderWire` prefix before `player_refs` (`Order_Save`).
pub const ORDER_HEAD_WIRE_SIZE: usize = 104;

/// Serialized `AiOrderEntry` record (`Order_Save` / `Rec4710a0_Load`).
#[derive(Debug, Clone, PartialEq)]
pub struct OrderWire {
    pub cargo_id: i32,
    pub dest_town: i32,
    pub src_town: i32,
    pub pos: PositionId,
    pub quantity: f64,
    pub price: f64,
    pub remaining_fraction: f64,
    pub deadline: f64,
    pub created: f64,
    pub route_duration: f64,
    pub order_kind: i32,
    pub route_cost: f64,
    /// Lossless counted player names (`None` = `len == 0` sentinel, `Some("")` = `len == 1, [0]`).
    pub player_refs: Vec<Option<String>>,
    /// Trailing `AiKeyedList::count` stored after `player_refs`.
    pub ref_count: u32,
    pub slot_a: i32,
    pub slot_b: i32,
}

impl OrderWire {
    /// Decodes the fixed 104-byte order prefix (prior to `player_refs`) from `r`,
    /// preserving raw negative `i32` IDs verbatim.
    pub fn decode_head_from(r: &mut LeReader<'_>) -> Result<Self, SaveLoadError> {
        let cargo_id = r.read_i32()?;
        let dest_town = r.read_i32()?;
        let src_town = r.read_i32()?;
        let pos = read_position_wire(r)?;
        let quantity = r.read_f64()?;
        let price = r.read_f64()?;
        let remaining_fraction = r.read_f64()?;
        let deadline = r.read_f64()?;
        let created = r.read_f64()?;
        let route_duration = r.read_f64()?;
        let order_kind = r.read_i32()?;
        let route_cost = r.read_f64()?;
        Ok(Self {
            cargo_id,
            dest_town,
            src_town,
            pos,
            quantity,
            price,
            remaining_fraction,
            deadline,
            created,
            route_duration,
            order_kind,
            route_cost,
            player_refs: Vec::new(),
            ref_count: 0,
            slot_a: 0,
            slot_b: 0,
        })
    }

    /// Decodes an exact 104-byte order prefix (`Rec4710a0_Load`).
    pub fn decode_head_exact(bytes: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(bytes);
        let head = Self::decode_head_from(&mut r)?;
        ensure_consumed(&r, bytes.len())?;
        Ok(head)
    }

    /// Decodes one order from a streaming little-endian reader.
    pub fn decode_from(r: &mut LeReader<'_>) -> Result<Self, SaveLoadError> {
        let mut ord = Self::decode_head_from(r)?;
        let ref_len = checked_count_u32(r.read_u32()?, MIN_COUNTED_NAME_BYTES, r.remaining())?;
        let mut player_refs = Vec::with_capacity(ref_len);
        for _ in 0..ref_len {
            player_refs.push(read_counted_name(r)?);
        }
        ord.player_refs = player_refs;
        ord.ref_count = r.read_u32()?;
        ord.slot_a = r.read_i32()?;
        ord.slot_b = r.read_i32()?;
        Ok(ord)
    }

    /// Appends the fixed 104-byte order prefix (prior to `player_refs`) to `w`.
    pub fn encode_head_to(&self, w: &mut LeWriter) {
        w.write_i32(self.cargo_id);
        w.write_i32(self.dest_town);
        w.write_i32(self.src_town);
        write_position_wire(w, self.pos);
        w.write_f64(self.quantity);
        w.write_f64(self.price);
        w.write_f64(self.remaining_fraction);
        w.write_f64(self.deadline);
        w.write_f64(self.created);
        w.write_f64(self.route_duration);
        w.write_i32(self.order_kind);
        w.write_f64(self.route_cost);
    }

    /// Appends one order to a streaming little-endian writer.
    pub fn encode_to(&self, w: &mut LeWriter) {
        self.encode_head_to(w);
        w.write_u32(u32::try_from(self.player_refs.len()).expect("player_refs exceeds u32::MAX"));
        for name in &self.player_refs {
            write_counted_name(w, name.as_deref());
        }
        w.write_u32(self.ref_count);
        w.write_i32(self.slot_a);
        w.write_i32(self.slot_b);
    }

    /// Rebases `deadline` (`d72`) and `created` (`d80`).
    pub fn rebase_times(&mut self, current_now: f64, saved_now: f64) {
        self.deadline = rebase_time(self.deadline, current_now, saved_now);
        self.created = rebase_time(self.created, current_now, saved_now);
    }
}

/// Serialized `AiDriverRec48` payload (`PVEH` / `SVEH` / `VHCL`, `Rec4722c0_Save` / `DriverRec_Load`).
#[derive(Debug, Clone, PartialEq)]
pub struct DriverRecWire {
    pub vehicle_a: u32,
    pub vehicle_b: u32,
    pub id0: u32,
    pub slots: Vec<ServiceSlotWire>,
    pub orders: Vec<OrderWire>,
    pub flags40: u32,
}

impl DriverRecWire {
    /// Decodes a `PVEH`/`SVEH`/`VHCL` payload.
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let vehicle_a = r.read_u32()?;
        let vehicle_b = r.read_u32()?;
        let id0 = r.read_u32()?;
        let slot_count =
            checked_count_u32(r.read_u32()?, ServiceSlotWire::WIRE_SIZE, r.remaining())?;
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            slots.push(ServiceSlotWire::decode_from(&mut r)?);
        }
        let order_count = checked_count_u32(r.read_u32()?, MIN_ORDER_WIRE_BYTES, r.remaining())?;
        let mut orders = Vec::with_capacity(order_count);
        for _ in 0..order_count {
            orders.push(OrderWire::decode_from(&mut r)?);
        }
        let flags40 = r.read_u32()?;
        ensure_consumed(&r, payload.len())?;
        Ok(Self {
            vehicle_a,
            vehicle_b,
            id0,
            slots,
            orders,
            flags40,
        })
    }

    /// Encodes a `PVEH`/`SVEH`/`VHCL` payload.
    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(24 + self.slots.len() * ServiceSlotWire::WIRE_SIZE);
        w.write_u32(self.vehicle_a);
        w.write_u32(self.vehicle_b);
        w.write_u32(self.id0);
        w.write_u32(u32::try_from(self.slots.len()).expect("slots exceeds u32::MAX"));
        for slot in &self.slots {
            slot.encode_to(&mut w);
        }
        w.write_u32(u32::try_from(self.orders.len()).expect("orders exceeds u32::MAX"));
        for order in &self.orders {
            order.encode_to(&mut w);
        }
        w.write_u32(self.flags40);
        w.into_vec()
    }

    /// Rebases all order `deadline`/`created` timestamps inside this driver record.
    pub fn rebase_times(&mut self, current_now: f64, saved_now: f64) {
        for order in &mut self.orders {
            order.rebase_times(current_now, saved_now);
        }
    }
}

/// `ROAD` chunk payload (`Save_Road` / `Load_Road`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoadChunk {
    pub name: Option<String>,
    pub flags: u32,
}

impl RoadChunk {
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let name = read_counted_name(&mut r)?;
        let flags = r.read_u32()?;
        ensure_consumed(&r, payload.len())?;
        Ok(Self { name, flags })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(32);
        write_counted_name(&mut w, self.name.as_deref());
        w.write_u32(self.flags);
        w.into_vec()
    }
}

/// `OBST` chunk payload (`Save_Obstacle` / `Load_Obstacle`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObstacleChunk {
    pub name: Option<String>,
    pub active: u8,
}

impl ObstacleChunk {
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let name = read_counted_name(&mut r)?;
        let active = r.read_u8()?;
        ensure_consumed(&r, payload.len())?;
        Ok(Self { name, active })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(32);
        write_counted_name(&mut w, self.name.as_deref());
        w.write_u8(self.active);
        w.into_vec()
    }
}

/// `AMBU` chunk payload (`Save_Ambush` / `Load_Ambush`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmbushChunk {
    pub name: Option<String>,
    pub flags: AmbushFlagsWire,
    pub player_name: Option<String>,
}

impl AmbushChunk {
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let name = read_counted_name(&mut r)?;
        let flags = AmbushFlagsWire::decode_from(&mut r)?;
        let player_name = read_counted_name(&mut r)?;
        ensure_consumed(&r, payload.len())?;
        Ok(Self {
            name,
            flags,
            player_name,
        })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(48);
        write_counted_name(&mut w, self.name.as_deref());
        self.flags.encode_to(&mut w);
        write_counted_name(&mut w, self.player_name.as_deref());
        w.into_vec()
    }
}

/// `TOWN` chunk payload containing its name and zero or more `TNDE` subchunks (`Save_Town` / `Load_Town`).
#[derive(Debug, Clone, PartialEq)]
pub struct TownChunk {
    pub name: Option<String>,
    pub nodes: Vec<TownNodeWire>,
}

impl TownChunk {
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let name = read_counted_name(&mut r)?;
        let mut chunks = ChunkReader::new(payload, r.position(), payload.len());
        let mut nodes = Vec::new();
        while chunks.has_more() {
            let (hdr, sub) = chunks.next_chunk()?;
            expect_tag(hdr.tag, TAG_TNDE)?;
            nodes.push(TownNodeWire::decode_exact(sub)?);
        }
        Ok(Self { name, nodes })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut name_buf = LeWriter::with_capacity(32);
        write_counted_name(&mut name_buf, self.name.as_deref());
        let mut cw = ChunkWriter::new();
        cw.write_bytes(name_buf.as_slice());
        for node in &self.nodes {
            write_chunk(&mut cw, TAG_TNDE, &node.to_bytes());
        }
        cw.into_bytes()
    }

    /// Rebases each `TNDE` node's `f16` timestamp (`Load_Town` `ai_saveload.cpp:811`).
    pub fn rebase_times(&mut self, current_now: f64, saved_now: f64) {
        for n in &mut self.nodes {
            n.node.f16 = rebase_time(n.node.f16, current_now, saved_now);
        }
    }
}

/// Optional subchunks appearing after the 89-byte `PRNT` header.
#[derive(Debug, Clone, PartialEq)]
pub enum PresentSubchunk {
    Ordr(OrderNodeWire),
    Vhcl(DriverRecWire),
}

/// `PRNT` chunk payload (`Save_Present` / `Load_Present`).
#[derive(Debug, Clone, PartialEq)]
pub struct PresentChunk {
    pub header: PresentHeaderWire,
    pub subchunks: Vec<PresentSubchunk>,
}

impl PresentChunk {
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let header = PresentHeaderWire::decode_from(&mut r)?;
        let mut chunks = ChunkReader::new(payload, r.position(), payload.len());
        let mut subchunks = Vec::new();
        while chunks.has_more() {
            let (hdr, sub) = chunks.next_chunk()?;
            match hdr.tag {
                TAG_ORDR => {
                    subchunks.push(PresentSubchunk::Ordr(OrderNodeWire::decode_exact(sub)?))
                }
                TAG_VHCL => {
                    subchunks.push(PresentSubchunk::Vhcl(DriverRecWire::decode_payload(sub)?))
                }
                other => {
                    return Err(SaveLoadError::UnexpectedTag {
                        expected: TAG_ORDR,
                        actual: other,
                    });
                }
            }
        }
        Ok(Self { header, subchunks })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut cw = ChunkWriter::new();
        cw.write_bytes(&self.header.to_bytes());
        for sub in &self.subchunks {
            match sub {
                PresentSubchunk::Ordr(ord) => write_chunk(&mut cw, TAG_ORDR, &ord.to_bytes()),
                PresentSubchunk::Vhcl(drv) => {
                    write_chunk(&mut cw, TAG_VHCL, &drv.encode_payload());
                }
            }
        }
        cw.into_bytes()
    }

    /// Rebases `header.time96` and `VHCL` order `deadline`/`created` timestamps (`Load_Present`:
    /// retail does NOT rebase `ORDR.f16`).
    pub fn rebase_times(&mut self, current_now: f64, saved_now: f64) {
        self.header.time96 = rebase_time(self.header.time96, current_now, saved_now);
        for sub in &mut self.subchunks {
            if let PresentSubchunk::Vhcl(drv) = sub {
                drv.rebase_times(current_now, saved_now);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Player chunks (`GILT`, `SBLK`, `NBLK`, `RBOX`, `PLYD`/`PLYX`, `PLYR`) & `TOTL`

/// `GILT` chunk payload containing two `CGLT` subchunks and a 27-byte tail (`Gilt_Save` / `Gilt_Load`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GiltChunk {
    pub cglt0: CgltWire,
    pub cglt1: CgltWire,
    pub tail: GiltTailWire,
}

impl GiltChunk {
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut chunks = ChunkReader::new(payload, 0, payload.len());
        let (h0, s0) = chunks.next_chunk()?;
        expect_tag(h0.tag, TAG_CGLT)?;
        let cglt0 = CgltWire::decode_exact(s0)?;

        let (h1, s1) = chunks.next_chunk()?;
        expect_tag(h1.tag, TAG_CGLT)?;
        let cglt1 = CgltWire::decode_exact(s1)?;

        let tail = GiltTailWire::decode_exact(&payload[chunks.position()..])?;
        Ok(Self { cglt0, cglt1, tail })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut cw = ChunkWriter::new();
        write_chunk(&mut cw, TAG_CGLT, &self.cglt0.to_bytes());
        write_chunk(&mut cw, TAG_CGLT, &self.cglt1.to_bytes());
        cw.write_bytes(&self.tail.to_bytes());
        cw.into_bytes()
    }
}

/// Full `SBLK` player state chunk (`Player_Save` / `Player_Load` in `ai_drivers.cpp`).
#[derive(Debug, Clone, PartialEq)]
pub struct SblkChunk {
    pub dw84: u32,
    pub dw88: u32,
    pub dw92: u32,
    pub d104: f64,
    pub pos32: PositionId,
    pub vr_id: i32,
    pub dw112: u32,
    pub dw116: u32,
    pub dw120: u32,
    pub dw124: u32,
    pub d128: f64,
    pub gilt: GiltChunk,
    pub display_name: Option<String>,
    pub reserved24: [u8; 24],
    pub d280: f64,
    pub d288: f64,
    pub d296: f64,
    pub data304: [f64; 3],
    pub d328: f64,
    pub b488_first: u8,
    pub d496: f64,
    pub b504_first: u8,
    pub dw712: u32,
    pub dw720: u32,
    pub waypoints16: Vec<WaypointWire>,
    pub dw716: u32,
    pub d784_first: f64,
    pub d800_first: f64,
    pub vec136: Vec<f64>,
    pub dw148: u32,
    pub vec152: Vec<Option<String>>,
    pub boss_name: Option<String>,
    pub d184: f64,
    pub filter368: [f64; 5],
    pub b488_second: u8,
    pub b504_second: u8,
    pub b505: u8,
    pub dw516: u32,
    pub dw520: u32,
    pub dw528: u32,
    pub d536: f64,
    pub mat544: [f64; 12],
    pub vec640: Vec<WaypointWire>,
    pub dw652: u32,
    pub filter728: [f64; 3],
    pub d752: f64,
    pub d760: f64,
    pub b776: u8,
    pub b777: u8,
    pub d784_second: f64,
    pub d800_second: f64,
    pub pos808: PositionId,
    pub d856: f64,
    pub place_id: i32,
}

impl SblkChunk {
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let dw84 = r.read_u32()?;
        let dw88 = r.read_u32()?;
        let dw92 = r.read_u32()?;
        let d104 = r.read_f64()?;
        let pos32 = read_position_wire(&mut r)?;
        let vr_id = r.read_i32()?;
        let dw112 = r.read_u32()?;
        let dw116 = r.read_u32()?;
        let dw120 = r.read_u32()?;
        let dw124 = r.read_u32()?;
        let d128 = r.read_f64()?;

        // Embedded 4-byte-aligned GILT chunk mid-payload (67-byte payload -> 1 zero pad byte).
        let mut gilt_reader = ChunkReader::new(payload, r.position(), payload.len());
        let (ghdr, gpay) = gilt_reader.next_chunk()?;
        expect_tag(ghdr.tag, TAG_GILT)?;
        let gilt = GiltChunk::decode_payload(gpay)?;
        let consumed = gilt_reader.position() - r.position();
        let _ = r.read_bytes(consumed)?;

        let display_name = read_counted_name(&mut r)?;
        let reserved24 = r.read_array::<24>()?;
        let d280 = r.read_f64()?;
        let d288 = r.read_f64()?;
        let d296 = r.read_f64()?;
        let data304 = [r.read_f64()?, r.read_f64()?, r.read_f64()?];
        let d328 = r.read_f64()?;
        let b488_first = r.read_u8()?;
        let d496 = r.read_f64()?;
        let b504_first = r.read_u8()?;
        let dw712 = r.read_u32()?;
        let dw720 = r.read_u32()?;

        let wp1_len = checked_count_u32(r.read_u32()?, WaypointWire::WIRE_SIZE, r.remaining())?;
        let mut waypoints16 = Vec::with_capacity(wp1_len);
        for _ in 0..wp1_len {
            waypoints16.push(WaypointWire::decode_from(&mut r)?);
        }

        let dw716 = r.read_u32()?;
        let d784_first = r.read_f64()?;
        let d800_first = r.read_f64()?;

        let v136_len = checked_count_u32(r.read_u32()?, MIN_F64_BYTES, r.remaining())?;
        let mut vec136 = Vec::with_capacity(v136_len);
        for _ in 0..v136_len {
            vec136.push(r.read_f64()?);
        }

        let dw148 = r.read_u32()?;
        let v152_len = checked_count_u32(r.read_u32()?, MIN_COUNTED_NAME_BYTES, r.remaining())?;
        let mut vec152 = Vec::with_capacity(v152_len);
        for _ in 0..v152_len {
            vec152.push(read_counted_name(&mut r)?);
        }

        let boss_name = read_counted_name(&mut r)?;
        let d184 = r.read_f64()?;
        let filter368 = [
            r.read_f64()?,
            r.read_f64()?,
            r.read_f64()?,
            r.read_f64()?,
            r.read_f64()?,
        ];
        let b488_second = r.read_u8()?;
        let b504_second = r.read_u8()?;
        let b505 = r.read_u8()?;
        let dw516 = r.read_u32()?;
        let dw520 = r.read_u32()?;
        let dw528 = r.read_u32()?;
        let d536 = r.read_f64()?;
        let mut mat544 = [0.0f64; 12];
        for slot in &mut mat544 {
            *slot = r.read_f64()?;
        }

        let wp2_len = checked_count_u32(r.read_u32()?, WaypointWire::WIRE_SIZE, r.remaining())?;
        let mut vec640 = Vec::with_capacity(wp2_len);
        for _ in 0..wp2_len {
            vec640.push(WaypointWire::decode_from(&mut r)?);
        }

        let dw652 = r.read_u32()?;
        let filter728 = [r.read_f64()?, r.read_f64()?, r.read_f64()?];
        let d752 = r.read_f64()?;
        let d760 = r.read_f64()?;
        let b776 = r.read_u8()?;
        let b777 = r.read_u8()?;
        let d784_second = r.read_f64()?;
        let d800_second = r.read_f64()?;
        let pos808 = read_position_wire(&mut r)?;
        let d856 = r.read_f64()?;
        let place_id = r.read_i32()?;
        ensure_consumed(&r, payload.len())?;

        Ok(Self {
            dw84,
            dw88,
            dw92,
            d104,
            pos32,
            vr_id,
            dw112,
            dw116,
            dw120,
            dw124,
            d128,
            gilt,
            display_name,
            reserved24,
            d280,
            d288,
            d296,
            data304,
            d328,
            b488_first,
            d496,
            b504_first,
            dw712,
            dw720,
            waypoints16,
            dw716,
            d784_first,
            d800_first,
            vec136,
            dw148,
            vec152,
            boss_name,
            d184,
            filter368,
            b488_second,
            b504_second,
            b505,
            dw516,
            dw520,
            dw528,
            d536,
            mat544,
            vec640,
            dw652,
            filter728,
            d752,
            d760,
            b776,
            b777,
            d784_second,
            d800_second,
            pos808,
            d856,
            place_id,
        })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(640);
        w.write_u32(self.dw84);
        w.write_u32(self.dw88);
        w.write_u32(self.dw92);
        w.write_f64(self.d104);
        write_position_wire(&mut w, self.pos32);
        w.write_i32(self.vr_id);
        w.write_u32(self.dw112);
        w.write_u32(self.dw116);
        w.write_u32(self.dw120);
        w.write_u32(self.dw124);
        w.write_f64(self.d128);

        let mut gilt_cw = ChunkWriter::new();
        write_chunk(&mut gilt_cw, TAG_GILT, &self.gilt.encode_payload());
        w.write_bytes(&gilt_cw.into_bytes());

        write_counted_name(&mut w, self.display_name.as_deref());
        w.write_bytes(&self.reserved24);
        w.write_f64(self.d280);
        w.write_f64(self.d288);
        w.write_f64(self.d296);
        for &c in &self.data304 {
            w.write_f64(c);
        }
        w.write_f64(self.d328);
        w.write_u8(self.b488_first);
        w.write_f64(self.d496);
        w.write_u8(self.b504_first);
        w.write_u32(self.dw712);
        w.write_u32(self.dw720);
        w.write_u32(u32::try_from(self.waypoints16.len()).expect("waypoints16 exceeds u32::MAX"));
        for wp in &self.waypoints16 {
            wp.encode_to(&mut w);
        }
        w.write_u32(self.dw716);
        w.write_f64(self.d784_first);
        w.write_f64(self.d800_first);
        w.write_u32(u32::try_from(self.vec136.len()).expect("vec136 exceeds u32::MAX"));
        for &t in &self.vec136 {
            w.write_f64(t);
        }
        w.write_u32(self.dw148);
        w.write_u32(u32::try_from(self.vec152.len()).expect("vec152 exceeds u32::MAX"));
        for name in &self.vec152 {
            write_counted_name(&mut w, name.as_deref());
        }
        write_counted_name(&mut w, self.boss_name.as_deref());
        w.write_f64(self.d184);
        for &c in &self.filter368 {
            w.write_f64(c);
        }
        w.write_u8(self.b488_second);
        w.write_u8(self.b504_second);
        w.write_u8(self.b505);
        w.write_u32(self.dw516);
        w.write_u32(self.dw520);
        w.write_u32(self.dw528);
        w.write_f64(self.d536);
        for &c in &self.mat544 {
            w.write_f64(c);
        }
        w.write_u32(u32::try_from(self.vec640.len()).expect("vec640 exceeds u32::MAX"));
        for wp in &self.vec640 {
            wp.encode_to(&mut w);
        }
        w.write_u32(self.dw652);
        for &c in &self.filter728 {
            w.write_f64(c);
        }
        w.write_f64(self.d752);
        w.write_f64(self.d760);
        w.write_u8(self.b776);
        w.write_u8(self.b777);
        w.write_f64(self.d784_second);
        w.write_f64(self.d800_second);
        write_position_wire(&mut w, self.pos808);
        w.write_f64(self.d856);
        w.write_i32(self.place_id);
        w.into_vec()
    }

    /// Rebases `d784` (both serialized copies), `d104`, and all `vec136` timestamps (`Load_Player`).
    pub fn rebase_times(&mut self, current_now: f64, saved_now: f64) {
        self.d784_first = rebase_time(self.d784_first, current_now, saved_now);
        self.d784_second = rebase_time(self.d784_second, current_now, saved_now);
        self.d104 = rebase_time(self.d104, current_now, saved_now);
        for t in &mut self.vec136 {
            *t = rebase_time(*t, current_now, saved_now);
        }
    }
}

/// Legacy/network `NBLK` player block (`Player_SaveRecord` / `Player_Load` in `ai_drivers.cpp`).
#[derive(Debug, Clone, PartialEq)]
pub struct NblkChunk {
    pub dw84: u32,
    pub dw88: u32,
    pub dw92: u32,
    pub pos32: PositionId,
    pub d328: f32,
    pub d496: f32,
    pub b504: u8,
    pub dw712: u32,
    pub dw720: u32,
    pub waypoints16: Vec<WaypointWire>,
    pub dw716: u32,
    pub d784: f32,
    pub d800: f32,
}

impl NblkChunk {
    pub fn decode_payload(payload: &[u8]) -> Result<Self, SaveLoadError> {
        let mut r = LeReader::new(payload);
        let dw84 = r.read_u32()?;
        let dw88 = r.read_u32()?;
        let dw92 = r.read_u32()?;
        let pos32 = read_position_wire(&mut r)?;
        let d328 = r.read_f32()?;
        let d496 = r.read_f32()?;
        let b504 = r.read_u8()?;
        let dw712 = r.read_u32()?;
        let dw720 = r.read_u32()?;
        let wp_len = checked_count_u32(r.read_u32()?, WaypointWire::WIRE_SIZE, r.remaining())?;
        let mut waypoints16 = Vec::with_capacity(wp_len);
        for _ in 0..wp_len {
            waypoints16.push(WaypointWire::decode_from(&mut r)?);
        }
        let dw716 = r.read_u32()?;
        let d784 = r.read_f32()?;
        let d800 = r.read_f32()?;
        ensure_consumed(&r, payload.len())?;
        Ok(Self {
            dw84,
            dw88,
            dw92,
            pos32,
            d328,
            d496,
            b504,
            dw712,
            dw720,
            waypoints16,
            dw716,
            d784,
            d800,
        })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(80 + self.waypoints16.len() * WaypointWire::WIRE_SIZE);
        w.write_u32(self.dw84);
        w.write_u32(self.dw88);
        w.write_u32(self.dw92);
        write_position_wire(&mut w, self.pos32);
        w.write_f32(self.d328);
        w.write_f32(self.d496);
        w.write_u8(self.b504);
        w.write_u32(self.dw712);
        w.write_u32(self.dw720);
        w.write_u32(u32::try_from(self.waypoints16.len()).expect("waypoints16 exceeds u32::MAX"));
        for wp in &self.waypoints16 {
            wp.encode_to(&mut w);
        }
        w.write_u32(self.dw716);
        w.write_f32(self.d784);
        w.write_f32(self.d800);
        w.into_vec()
    }
}

/// 52-byte `RBOX` chunk payload (`box888[6]` + `dw936`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RboxChunk {
    pub box888: [f64; 6],
    pub dw936: u32,
}

impl WireCodec for RboxChunk {
    const WIRE_SIZE: usize = 52;

    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
        Ok(Self {
            box888: [
                r.read_f64()?,
                r.read_f64()?,
                r.read_f64()?,
                r.read_f64()?,
                r.read_f64()?,
                r.read_f64()?,
            ],
            dw936: r.read_u32()?,
        })
    }

    fn encode_to(&self, w: &mut LeWriter) {
        for &c in &self.box888 {
            w.write_f64(c);
        }
        w.write_u32(self.dw936);
    }
}

/// Subchunks inside a `PLYD` player container (order preserved).
#[derive(Debug, Clone, PartialEq)]
pub enum PlydSubchunk {
    Pveh(DriverRecWire),
    Sveh(DriverRecWire),
    Dsst(Vec<RouteEntryWire>),
    Nblk(NblkChunk),
    Sblk(Box<SblkChunk>),
    Rbox(RboxChunk),
}

/// Body of a `PLYR` chunk (`PLYD` full/record container or `PLYX` compact delta).
#[derive(Debug, Clone, PartialEq)]
pub enum PlayerBody {
    Plyd(Vec<PlydSubchunk>),
    Plyx(PlayerXWire),
}

/// `PLYR` chunk payload (`Save_Player` / `Load_Player` / `Player_Save` / `Player_Load`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerChunk {
    /// Decoded UTF-8 player name (or synthetic `$$$_REC_<seq>` when `recovered_legacy_name` is true).
    pub name: String,
    /// True if the input had a 0-byte legacy name directly followed by `"PLYD"`.
    pub recovered_legacy_name: bool,
    pub body: PlayerBody,
}

impl PlayerChunk {
    pub fn decode_payload(payload: &[u8], legacy_seq: &mut u32) -> Result<Self, SaveLoadError> {
        let (name, consumed) = read_player_name(payload, legacy_seq)?;
        let recovered_legacy_name = consumed == 0;
        let mut outer = ChunkReader::new(payload, consumed, payload.len());
        let (hdr, body_bytes) = outer.next_chunk()?;
        if outer.has_more() {
            return Err(SaveLoadError::TrailingBytes {
                expected: outer.position(),
                actual: payload.len(),
            });
        }
        let body = match hdr.tag {
            TAG_PLYD => {
                let mut inner = ChunkReader::new(body_bytes, 0, body_bytes.len());
                let mut subs = Vec::new();
                while inner.has_more() {
                    let (sh, sp) = inner.next_chunk()?;
                    match sh.tag {
                        TAG_PVEH => {
                            subs.push(PlydSubchunk::Pveh(DriverRecWire::decode_payload(sp)?))
                        }
                        TAG_SVEH => {
                            subs.push(PlydSubchunk::Sveh(DriverRecWire::decode_payload(sp)?))
                        }
                        TAG_DSST => {
                            let mut r = LeReader::new(sp);
                            let n = checked_count_u32(
                                r.read_u32()?,
                                RouteEntryWire::WIRE_SIZE,
                                r.remaining(),
                            )?;
                            let mut entries = Vec::with_capacity(n);
                            for _ in 0..n {
                                entries.push(RouteEntryWire::decode_from(&mut r)?);
                            }
                            ensure_consumed(&r, sp.len())?;
                            subs.push(PlydSubchunk::Dsst(entries));
                        }
                        TAG_NBLK => subs.push(PlydSubchunk::Nblk(NblkChunk::decode_payload(sp)?)),
                        TAG_SBLK => {
                            subs.push(PlydSubchunk::Sblk(Box::new(SblkChunk::decode_payload(sp)?)))
                        }
                        TAG_RBOX => subs.push(PlydSubchunk::Rbox(RboxChunk::decode_exact(sp)?)),
                        other => {
                            return Err(SaveLoadError::UnexpectedTag {
                                expected: TAG_SBLK,
                                actual: other,
                            });
                        }
                    }
                }
                PlayerBody::Plyd(subs)
            }
            TAG_PLYX => PlayerBody::Plyx(PlayerXWire::decode_exact(body_bytes)?),
            other => {
                return Err(SaveLoadError::UnexpectedTag {
                    expected: TAG_PLYD,
                    actual: other,
                });
            }
        };
        Ok(Self {
            name,
            recovered_legacy_name,
            body,
        })
    }

    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        let mut cw = ChunkWriter::new();
        if !self.recovered_legacy_name {
            let name_bytes = encode_cp1251(&self.name);
            cw.write_bytes(&name_bytes);
            cw.write_bytes(&[0u8]);
        }
        match &self.body {
            PlayerBody::Plyd(subs) => {
                let outer = cw.begin_block(TAG_PLYD);
                for sub in subs {
                    match sub {
                        PlydSubchunk::Pveh(drv) => {
                            write_chunk(&mut cw, TAG_PVEH, &drv.encode_payload());
                        }
                        PlydSubchunk::Sveh(drv) => {
                            write_chunk(&mut cw, TAG_SVEH, &drv.encode_payload());
                        }
                        PlydSubchunk::Dsst(entries) => {
                            let mut w = LeWriter::with_capacity(
                                4 + entries.len() * RouteEntryWire::WIRE_SIZE,
                            );
                            w.write_u32(
                                u32::try_from(entries.len()).expect("DSST exceeds u32::MAX"),
                            );
                            for entry in entries {
                                entry.encode_to(&mut w);
                            }
                            write_chunk(&mut cw, TAG_DSST, w.as_slice());
                        }
                        PlydSubchunk::Nblk(nblk) => {
                            write_chunk(&mut cw, TAG_NBLK, &nblk.encode_payload());
                        }
                        PlydSubchunk::Sblk(sblk) => {
                            write_chunk(&mut cw, TAG_SBLK, &sblk.encode_payload());
                        }
                        PlydSubchunk::Rbox(rbox) => {
                            write_chunk(&mut cw, TAG_RBOX, &rbox.to_bytes());
                        }
                    }
                }
                cw.end_block(outer);
            }
            PlayerBody::Plyx(px) => write_chunk(&mut cw, TAG_PLYX, &px.to_bytes()),
        }
        cw.into_bytes()
    }

    /// Rebases `SBLK` (`d784`, `d104`, `vec136`) and `PVEH`/`SVEH` order `deadline`/`created`
    /// timestamps (`Load_Player` in `ai_saveload.cpp:298-312`).
    pub fn rebase_times(&mut self, current_now: f64, saved_now: f64) {
        if let PlayerBody::Plyd(subs) = &mut self.body {
            for sub in subs {
                match sub {
                    PlydSubchunk::Pveh(drv) | PlydSubchunk::Sveh(drv) => {
                        drv.rebase_times(current_now, saved_now);
                    }
                    PlydSubchunk::Sblk(sblk) => sblk.rebase_times(current_now, saved_now),
                    PlydSubchunk::Dsst(_) | PlydSubchunk::Nblk(_) | PlydSubchunk::Rbox(_) => {}
                }
            }
        }
    }
}

/// Top-level sections inside a `TOTL` `XAI` stream (order preserved).
#[derive(Debug, Clone, PartialEq)]
pub enum TotlSection {
    Glbl(Box<GlobalsChunk>),
    Plrs(Vec<PlayerChunk>),
    Twns(Vec<TownChunk>),
    Prss(Vec<PresentChunk>),
    Rddd(Vec<RoadChunk>),
    Ambs(Vec<AmbushChunk>),
    Obss(Vec<ObstacleChunk>),
}

/// Full decoded `TOTL` stream stored under `"XAI"` inside a `.pl1` CFBF save.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TotlStream {
    pub sections: Vec<TotlSection>,
}

impl TotlStream {
    /// Decodes a complete `TOTL` binary stream (`Ai_LoadState`), keeping timestamps raw.
    pub fn decode(bytes: &[u8]) -> Result<Self, SaveLoadError> {
        let mut root = ChunkReader::new(bytes, 0, bytes.len());
        let (rhdr, rpay) = root.next_chunk()?;
        expect_tag(rhdr.tag, TAG_TOTL)?;
        if root.has_more() {
            return Err(SaveLoadError::TrailingBytes {
                expected: root.position(),
                actual: bytes.len(),
            });
        }

        let mut legacy_seq = 0u32;
        let mut top = ChunkReader::new(rpay, 0, rpay.len());
        let mut sections = Vec::new();
        while top.has_more() {
            let (hdr, pay) = top.next_chunk()?;
            match hdr.tag {
                TAG_GLBL => sections.push(TotlSection::Glbl(Box::new(
                    GlobalsChunk::decode_payload(pay)?,
                ))),
                TAG_PLRS => {
                    sections.push(TotlSection::Plrs(decode_chunk_list(pay, TAG_PLYR, |cp| {
                        PlayerChunk::decode_payload(cp, &mut legacy_seq)
                    })?))
                }
                TAG_TWNS => sections.push(TotlSection::Twns(decode_chunk_list(
                    pay,
                    TAG_TOWN,
                    TownChunk::decode_payload,
                )?)),
                TAG_PRSS => sections.push(TotlSection::Prss(decode_chunk_list(
                    pay,
                    TAG_PRNT,
                    PresentChunk::decode_payload,
                )?)),
                TAG_RDDD => sections.push(TotlSection::Rddd(decode_chunk_list(
                    pay,
                    TAG_ROAD,
                    RoadChunk::decode_payload,
                )?)),
                TAG_AMBS => sections.push(TotlSection::Ambs(decode_chunk_list(
                    pay,
                    TAG_AMBU,
                    AmbushChunk::decode_payload,
                )?)),
                TAG_OBSS => sections.push(TotlSection::Obss(decode_chunk_list(
                    pay,
                    TAG_OBST,
                    ObstacleChunk::decode_payload,
                )?)),
                other => {
                    return Err(SaveLoadError::UnexpectedTag {
                        expected: TAG_GLBL,
                        actual: other,
                    });
                }
            }
        }
        Ok(Self { sections })
    }

    /// Encodes the complete `TOTL` binary stream (`AI_SaveToStorage`).
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut cw = ChunkWriter::new();
        let outer = cw.begin_block(TAG_TOTL);
        for sec in &self.sections {
            match sec {
                TotlSection::Glbl(g) => write_chunk(&mut cw, TAG_GLBL, &g.encode_payload()),
                TotlSection::Plrs(items) => {
                    write_chunk_list(
                        &mut cw,
                        TAG_PLRS,
                        TAG_PLYR,
                        items,
                        PlayerChunk::encode_payload,
                    );
                }
                TotlSection::Twns(items) => {
                    write_chunk_list(
                        &mut cw,
                        TAG_TWNS,
                        TAG_TOWN,
                        items,
                        TownChunk::encode_payload,
                    );
                }
                TotlSection::Prss(items) => {
                    write_chunk_list(
                        &mut cw,
                        TAG_PRSS,
                        TAG_PRNT,
                        items,
                        PresentChunk::encode_payload,
                    );
                }
                TotlSection::Rddd(items) => {
                    write_chunk_list(
                        &mut cw,
                        TAG_RDDD,
                        TAG_ROAD,
                        items,
                        RoadChunk::encode_payload,
                    );
                }
                TotlSection::Ambs(items) => {
                    write_chunk_list(
                        &mut cw,
                        TAG_AMBS,
                        TAG_AMBU,
                        items,
                        AmbushChunk::encode_payload,
                    );
                }
                TotlSection::Obss(items) => {
                    write_chunk_list(
                        &mut cw,
                        TAG_OBSS,
                        TAG_OBST,
                        items,
                        ObstacleChunk::encode_payload,
                    );
                }
            }
        }
        cw.end_block(outer);
        cw.into_bytes()
    }

    /// Rebases all retail-rebased timestamps across `GLBL`, `PLRS`, `TWNS`, and `PRSS`
    /// using the `saved_now` stored in the first `GLBL` section (if present).
    pub fn rebase_all_times(&mut self, current_now: f64) {
        let Some(saved_now) = self.sections.iter().find_map(|s| match s {
            TotlSection::Glbl(g) => Some(g.saved_now),
            _ => None,
        }) else {
            return;
        };
        for sec in &mut self.sections {
            match sec {
                TotlSection::Glbl(g) => g.rebase_times(current_now),
                TotlSection::Plrs(items) => {
                    for p in items {
                        p.rebase_times(current_now, saved_now);
                    }
                }
                TotlSection::Twns(items) => {
                    for t in items {
                        t.rebase_times(current_now, saved_now);
                    }
                }
                TotlSection::Prss(items) => {
                    for pr in items {
                        pr.rebase_times(current_now, saved_now);
                    }
                }
                TotlSection::Rddd(_) | TotlSection::Ambs(_) | TotlSection::Obss(_) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use openkor_formats::cfbf::{CfbfStorage, OpenMode};

    use super::*;

    #[test]
    fn rebase_time_preserves_f64_max_and_rebases_finite() {
        assert_eq!(
            rebase_time(f64::MAX, 500.0, 100.0).to_bits(),
            f64::MAX.to_bits()
        );
        // -f64::MAX is NOT the positive DBL_MAX sentinel
        assert_ne!(
            rebase_time(-f64::MAX, 500.0, 100.0).to_bits(),
            f64::MAX.to_bits()
        );
        assert_eq!(rebase_time(250.5, 500.0, 100.0), (500.0 - 100.0) + 250.5);
        assert!(rebase_time(f64::NAN, 500.0, 100.0).is_nan());
    }

    #[test]
    fn read_player_name_handles_normal_short_cp1251_legacy_and_unterminated() {
        let mut seq = 0u32;

        // Standard name followed by PLYD header
        let mut buf = b"$$$_LIVE_0_0\0".to_vec();
        buf.extend_from_slice(b"PLYD\x40\x00\x00\x00");
        let (name, consumed) = read_player_name(&buf, &mut seq).expect("valid name");
        assert_eq!(name, "$$$_LIVE_0_0");
        assert_eq!(consumed, 13);
        assert_eq!(seq, 0);
        assert_eq!(&buf[consumed..consumed + 4], b"PLYD");

        // Short <4-byte names: "A\0" and empty "\0"
        let (short_name, c1) = read_player_name(b"A\0", &mut seq).expect("short name");
        assert_eq!((short_name.as_str(), c1, seq), ("A", 2, 0));
        let (empty_name, c0) = read_player_name(b"\0", &mut seq).expect("empty name");
        assert_eq!((empty_name.as_str(), c0, seq), ("", 1, 0));

        // CP1251 Cyrillic name
        let mut cyr = encode_cp1251("Водитель");
        cyr.push(0);
        let (dec_cyr, c_cyr) = read_player_name(&cyr, &mut seq).expect("cp1251 name");
        assert_eq!(dec_cyr, "Водитель");
        assert_eq!(c_cyr, cyr.len());

        // Legacy 0-byte name directly starting with "PLYD" -> 0 bytes consumed, seq increments
        let legacy = b"PLYD\x10\x00\x00\x00";
        let (rec1, c_leg1) = read_player_name(legacy, &mut seq).expect("legacy 1");
        let (rec2, c_leg2) = read_player_name(legacy, &mut seq).expect("legacy 2");
        assert_eq!((rec1.as_str(), c_leg1), ("$$$_REC_1", 0));
        assert_eq!((rec2.as_str(), c_leg2), ("$$$_REC_2", 0));
        assert_eq!(seq, 2);

        // Unterminated buffers fail cleanly without panicking
        assert!(matches!(
            read_player_name(b"", &mut seq),
            Err(SaveLoadError::UnterminatedString)
        ));
        assert!(matches!(
            read_player_name(b"NO_NUL", &mut seq),
            Err(SaveLoadError::UnterminatedString)
        ));
    }

    #[test]
    fn fixed_wire_codecs_roundtrip_and_reject_bad_lengths() {
        assert_eq!(ChunkHeaderWire::WIRE_SIZE, 8);
        assert_eq!(OrderNodeWire::WIRE_SIZE, 40);
        assert_eq!(TownNodeWire::WIRE_SIZE, 44);
        assert_eq!(PresentHeaderWire::WIRE_SIZE, 89);
        assert_eq!(AmbushFlagsWire::WIRE_SIZE, 2);
        assert_eq!(ServiceSlotWire::WIRE_SIZE, 12);
        assert_eq!(RouteEntryWire::WIRE_SIZE, 36);
        assert_eq!(WaypointWire::WIRE_SIZE, 10);
        assert_eq!(CgltWire::WIRE_SIZE, 12);
        assert_eq!(GiltTailWire::WIRE_SIZE, 27);
        assert_eq!(PlayerXWire::WIRE_SIZE, 31);
        assert_eq!(RboxChunk::WIRE_SIZE, 52);

        let hdr = ChunkHeaderWire {
            tag: *b"TOTL",
            size: 1234,
        };
        assert_eq!(ChunkHeaderWire::decode_exact(&hdr.to_bytes()).unwrap(), hdr);

        let node = OrderNodeWire {
            f0: 1,
            f4: 2,
            f12: 3,
            f16: 45.5,
            f24: 90.25,
            reserved0: 0x1122_3344,
            reserved1: 0x5566_7788,
            f8: 9,
        };
        let tnode = TownNodeWire {
            entry_index: 7,
            node,
        };
        assert_eq!(
            TownNodeWire::decode_exact(&tnode.to_bytes()).unwrap(),
            tnode
        );

        let pr = PresentHeaderWire {
            f8: 10,
            f12: 20,
            f16: 30,
            f24: 40,
            f0: 0x20,
            pos: [1.25, -2.5, 3.75],
            road_pos: PositionId {
                road: 17,
                node: 42,
                t: 0.625,
                segment: 3,
                object: 2,
                flags: 0x55,
                m_28: -1,
            },
            time96: f64::MAX,
            flag104: 1,
            f108: 99,
        };
        assert_eq!(PresentHeaderWire::decode_exact(&pr.to_bytes()).unwrap(), pr);

        let re = RouteEntryWire {
            pos: pr.road_pos,
            i32_field: 777,
        };
        assert_eq!(RouteEntryWire::decode_exact(&re.to_bytes()).unwrap(), re);

        let wp = WaypointWire {
            dir: -1,
            node: 12,
            edge_id: -1,
        };
        assert_eq!(WaypointWire::decode_exact(&wp.to_bytes()).unwrap(), wp);

        // PlayerXWire signed i16 sentinel -1 round-trips and sign-extends cleanly
        let px = PlayerXWire {
            i88: 0x0102_0304,
            m_24: 7,
            node: -1,
            road: -1,
            t: 0.5,
            segment: 5,
            object: 6,
            m_28: -1,
            d328: 18.25,
            d496: -450.5,
            b504: 1,
            b720: 250,
            b716: 255,
        };
        let px_bytes = px.to_bytes();
        let px_dec = PlayerXWire::decode_exact(&px_bytes).unwrap();
        assert_eq!(px_dec, px);
        let pos = px_dec.position();
        assert_eq!(pos.road, -1);
        assert_eq!(pos.node, -1);
        assert_eq!(pos.m_28, -1);
        assert_eq!(pos.flags, 7);

        // Truncated and trailing-byte rejections
        assert!(matches!(
            PresentHeaderWire::decode_exact(&pr.to_bytes()[..88]),
            Err(WireError::UnexpectedEof { .. })
        ));
        let mut extra = px_bytes;
        extra.push(0);
        assert!(matches!(
            PlayerXWire::decode_exact(&extra),
            Err(WireError::TrailingBytes { .. })
        ));
    }

    #[test]
    fn glbl_optional_tails_and_exact_rebase_set() {
        let base = GlobalsChunk {
            version: RETAIL_GLBL_VERSION,
            way_crc: 0x26AF_4004,
            saved_now: 100.0,
            d0f0: 10.0,
            d0f8: 20.0,
            d100: 30.0,
            d6d8: 40.0,
            d190: 50.0,
            d198: 60.0,
            d170: f64::MAX,
            rng_table: [7u32; 55],
            reserved_rng_pad: 0,
            ids_a: vec![1, 2, 3],
            i158: 4,
            d6a0: 5.5,
            i164: 6,
            b168: 1,
            i6e0: 7,
            ids_b: vec![8, 9],
            d6f8: 10.5,
            d710: 11.5,
            tail: GlobalsTail::None,
        };

        // 0, 1, 2, and 3 optional tail fields all round-trip cleanly
        for tail in [
            GlobalsTail::None,
            GlobalsTail::I15c(6),
            GlobalsTail::I15cI160(6, 2),
            GlobalsTail::Full {
                i15c: 6,
                i160: 2,
                d108: 165.5,
            },
        ] {
            let mut g = base.clone();
            g.tail = tail;
            let enc = g.encode_payload();
            let dec = GlobalsChunk::decode_payload(&enc).expect("valid GLBL");
            assert_eq!(dec, g);
        }

        // Partial optional tail (2 extra bytes) and trailing bytes after d108 fail cleanly
        let mut bad_partial = base.encode_payload();
        bad_partial.extend_from_slice(&[1, 2]);
        assert!(GlobalsChunk::decode_payload(&bad_partial).is_err());

        let mut full = base.clone();
        full.tail = GlobalsTail::Full {
            i15c: 1,
            i160: 2,
            d108: 300.0,
        };
        let mut bad_trailing = full.encode_payload();
        bad_trailing.push(0);
        assert!(matches!(
            GlobalsChunk::decode_payload(&bad_trailing),
            Err(SaveLoadError::TrailingBytes { .. })
        ));

        // Exact retail 6+1 rebase set: saved_now, d190, and f64::MAX stay untouched
        full.rebase_times(150.0);
        assert_eq!(full.saved_now, 100.0);
        assert_eq!(full.d0f0, 60.0);
        assert_eq!(full.d0f8, 70.0);
        assert_eq!(full.d100, 80.0);
        assert_eq!(full.d6d8, 90.0);
        assert_eq!(full.d190, 50.0); // NOT rebased in retail Ai_LoadGlobals!
        assert_eq!(full.d198, 110.0);
        assert_eq!(full.d170.to_bits(), f64::MAX.to_bits());
        assert_eq!(
            full.tail,
            GlobalsTail::Full {
                i15c: 1,
                i160: 2,
                d108: 350.0
            }
        );
    }

    #[test]
    fn counted_names_order_wire_and_player_filter_semantics() {
        // Distinguish None (len == 0) vs Some("") (len == 1, [0]) vs Some("Водитель")
        let order = OrderWire {
            cargo_id: 2,
            dest_town: 5,
            src_town: 1,
            pos: PositionId::init(3, -1, 0.25),
            quantity: 12.5,
            price: 4500.0,
            remaining_fraction: 0.75,
            deadline: 1000.0,
            created: 100.0,
            route_duration: 900.0,
            order_kind: 1,
            route_cost: 320.0,
            player_refs: vec![None, Some(String::new()), Some("Водитель".to_owned())],
            ref_count: 1,
            slot_a: 11,
            slot_b: 22,
        };
        let mut w = LeWriter::new();
        order.encode_to(&mut w);
        let mut r = LeReader::new(w.as_slice());
        let dec = OrderWire::decode_from(&mut r).expect("order wire");
        assert!(r.is_empty());
        assert_eq!(dec, order);

        let kept: Vec<&str> = dec
            .player_refs
            .iter()
            .filter(|n| is_non_empty_player_ref(n.as_deref()))
            .filter_map(|n| n.as_deref())
            .collect();
        assert_eq!(kept, vec!["Водитель"]);

        // Ambush None vs Some("") distinction
        let ambu_none = AmbushChunk {
            name: Some("AMB_1".to_owned()),
            flags: AmbushFlagsWire { f240: 1, f28: 0 },
            player_name: None,
        };
        let ambu_empty = AmbushChunk {
            name: Some("AMB_1".to_owned()),
            flags: AmbushFlagsWire { f240: 1, f28: 0 },
            player_name: Some(String::new()),
        };
        assert_ne!(ambu_none.encode_payload(), ambu_empty.encode_payload());
        assert_eq!(
            AmbushChunk::decode_payload(&ambu_none.encode_payload()).unwrap(),
            ambu_none
        );
        assert_eq!(
            AmbushChunk::decode_payload(&ambu_empty.encode_payload()).unwrap(),
            ambu_empty
        );
    }

    #[test]
    fn synthetic_nblk_plyx_legacy_player_and_rebase_roundtrip() {
        // 1. NBLK + DSST player (Player_SaveRecord format)
        let nblk_player = PlayerChunk {
            name: "Гонщик".to_owned(),
            recovered_legacy_name: false,
            body: PlayerBody::Plyd(vec![
                PlydSubchunk::Dsst(vec![RouteEntryWire {
                    pos: PositionId::init(2, 4, 0.5),
                    i32_field: 9,
                }]),
                PlydSubchunk::Nblk(NblkChunk {
                    dw84: 1,
                    dw88: 0x4000,
                    dw92: 256,
                    pos32: PositionId::init(2, 4, 0.5),
                    d328: 12.5,
                    d496: 300.0,
                    b504: 1,
                    dw712: 7,
                    dw720: 2,
                    waypoints16: vec![WaypointWire {
                        dir: 1,
                        node: 4,
                        edge_id: 2,
                    }],
                    dw716: 3,
                    d784: 55.0,
                    d800: 66.0,
                }),
            ]),
        };
        let mut seq = 0u32;
        let enc = nblk_player.encode_payload();
        assert_eq!(
            PlayerChunk::decode_payload(&enc, &mut seq).unwrap(),
            nblk_player
        );

        // 2. PLYX compact delta player
        let plyx_player = PlayerChunk {
            name: "$$$_AI_9".to_owned(),
            recovered_legacy_name: false,
            body: PlayerBody::Plyx(PlayerXWire {
                i88: 0x100,
                m_24: 0,
                node: -1,
                road: 12,
                t: 0.75,
                segment: 1,
                object: 0,
                m_28: -1,
                d328: 20.0,
                d496: 100.0,
                b504: 0,
                b720: 1,
                b716: 2,
            }),
        };
        let enc_x = plyx_player.encode_payload();
        assert_eq!(
            PlayerChunk::decode_payload(&enc_x, &mut seq).unwrap(),
            plyx_player
        );

        // 3. Legacy 0-byte name player ("PLYD" at byte 0) recovers as $$$_REC_1
        let mut raw_legacy = ChunkWriter::new();
        let at = raw_legacy.begin_block(TAG_PLYD);
        let rb = raw_legacy.begin_block(TAG_RBOX);
        raw_legacy.write_bytes(&RboxChunk::default().to_bytes());
        raw_legacy.end_block(rb);
        raw_legacy.end_block(at);
        let legacy_bytes = raw_legacy.into_bytes();
        let dec_legacy = PlayerChunk::decode_payload(&legacy_bytes, &mut seq).unwrap();
        assert!(dec_legacy.recovered_legacy_name);
        assert_eq!(dec_legacy.name, "$$$_REC_1");
        assert_eq!(dec_legacy.encode_payload(), legacy_bytes);

        // 4. PresentChunk rebases time96 and VHCL orders, NOT ORDR.f16
        let mut pr = PresentChunk {
            header: PresentHeaderWire {
                time96: 200.0,
                ..PresentHeaderWire::default()
            },
            subchunks: vec![
                PresentSubchunk::Ordr(OrderNodeWire {
                    f16: 300.0,
                    ..OrderNodeWire::default()
                }),
                PresentSubchunk::Vhcl(DriverRecWire {
                    vehicle_a: 1,
                    vehicle_b: 1,
                    id0: 2,
                    slots: vec![],
                    orders: vec![OrderWire {
                        cargo_id: 0,
                        dest_town: 1,
                        src_town: -1,
                        pos: PositionId::nowhere(),
                        quantity: 1.0,
                        price: 10.0,
                        remaining_fraction: 1.0,
                        deadline: 400.0,
                        created: 50.0,
                        route_duration: 350.0,
                        order_kind: 1,
                        route_cost: 0.0,
                        player_refs: vec![],
                        ref_count: 0,
                        slot_a: 0,
                        slot_b: 0,
                    }],
                    flags40: 0,
                }),
            ],
        };
        pr.rebase_times(150.0, 100.0);
        assert_eq!(pr.header.time96, 250.0);
        if let PresentSubchunk::Ordr(ord) = &pr.subchunks[0] {
            assert_eq!(ord.f16, 300.0); // untouched in retail Load_Present
        } else {
            panic!("expected ORDR");
        }
        if let PresentSubchunk::Vhcl(drv) = &pr.subchunks[1] {
            assert_eq!(drv.orders[0].deadline, 450.0);
            assert_eq!(drv.orders[0].created, 100.0);
        } else {
            panic!("expected VHCL");
        }
    }

    #[test]
    fn retail_driver_pl1_all_xai_streams_roundtrip_byte_for_byte() {
        let Some(game_dir) = std::env::var_os("OPENKOR_GAME_DIR") else {
            return;
        };
        let fixture = Path::new(&game_dir).join("DRIVER.pl1");
        let Ok(raw_pl1) = std::fs::read(&fixture) else {
            return;
        };
        let root = CfbfStorage::from_bytes(&raw_pl1, OpenMode::Read).expect("open DRIVER.pl1 CFBF");

        let games = root
            .open_sub("listofgames", OpenMode::Read)
            .expect("open listofgames storage");

        let mut tested = 0usize;
        for entry in games.list_entries().expect("list listofgames") {
            if !entry.is_storage {
                continue;
            }
            let sub = games
                .open_sub_cp1251(&entry.name_cp1251, OpenMode::Read)
                .expect("open save storage");
            if let Ok(xai_bytes) = sub.read_stream_all("XAI") {
                let mut stream = TotlStream::decode(&xai_bytes).expect("decode retail XAI stream");
                let reencoded = stream.encode();
                assert_eq!(
                    reencoded, xai_bytes,
                    "byte-for-byte mismatch on save {:?}",
                    entry.name_utf8
                );
                // Verify rebase_all_times shifts exact retail subsets on real save data
                let before = stream.clone();
                let saved_now = before
                    .sections
                    .iter()
                    .find_map(|s| match s {
                        TotlSection::Glbl(g) => Some(g.saved_now),
                        _ => None,
                    })
                    .expect("GLBL section present");
                let target_now = saved_now + 500.0;
                stream.rebase_all_times(target_now);
                for (b, a) in before.sections.iter().zip(stream.sections.iter()) {
                    match (b, a) {
                        (TotlSection::Glbl(bg), TotlSection::Glbl(ag)) => {
                            assert_eq!(ag.saved_now.to_bits(), bg.saved_now.to_bits());
                            assert_eq!(ag.d190.to_bits(), bg.d190.to_bits());
                            assert_eq!(
                                ag.d0f0.to_bits(),
                                rebase_time(bg.d0f0, target_now, saved_now).to_bits()
                            );
                        }
                        (TotlSection::Twns(bt), TotlSection::Twns(at)) => {
                            for (tb, ta) in bt.iter().zip(at.iter()) {
                                for (nb, na) in tb.nodes.iter().zip(ta.nodes.iter()) {
                                    assert_eq!(
                                        na.node.f16.to_bits(),
                                        rebase_time(nb.node.f16, target_now, saved_now).to_bits()
                                    );
                                    assert_eq!(na.node.f24.to_bits(), nb.node.f24.to_bits());
                                }
                            }
                        }
                        (TotlSection::Plrs(bp), TotlSection::Plrs(ap)) => {
                            for (pb, pa) in bp.iter().zip(ap.iter()) {
                                if let (PlayerBody::Plyd(sb), PlayerBody::Plyd(sa)) =
                                    (&pb.body, &pa.body)
                                {
                                    for (cb, ca) in sb.iter().zip(sa.iter()) {
                                        match (cb, ca) {
                                            (PlydSubchunk::Sblk(xb), PlydSubchunk::Sblk(xa)) => {
                                                assert_eq!(
                                                    xa.d784_first.to_bits(),
                                                    rebase_time(
                                                        xb.d784_first,
                                                        target_now,
                                                        saved_now
                                                    )
                                                    .to_bits()
                                                );
                                                assert_eq!(
                                                    xa.d784_second.to_bits(),
                                                    rebase_time(
                                                        xb.d784_second,
                                                        target_now,
                                                        saved_now
                                                    )
                                                    .to_bits()
                                                );
                                                assert_eq!(
                                                    xa.d104.to_bits(),
                                                    rebase_time(xb.d104, target_now, saved_now)
                                                        .to_bits()
                                                );
                                                for (&tb, &ta) in
                                                    xb.vec136.iter().zip(xa.vec136.iter())
                                                {
                                                    assert_eq!(
                                                        ta.to_bits(),
                                                        rebase_time(tb, target_now, saved_now)
                                                            .to_bits()
                                                    );
                                                }
                                                // Untouched SBLK fields must stay bitwise identical
                                                assert_eq!(xa.d128.to_bits(), xb.d128.to_bits());
                                                assert_eq!(xa.d184.to_bits(), xb.d184.to_bits());
                                                assert_eq!(
                                                    xa.d800_first.to_bits(),
                                                    xb.d800_first.to_bits()
                                                );
                                                assert_eq!(
                                                    xa.d800_second.to_bits(),
                                                    xb.d800_second.to_bits()
                                                );
                                                assert_eq!(xa.d856.to_bits(), xb.d856.to_bits());
                                            }
                                            (
                                                PlydSubchunk::Pveh(db) | PlydSubchunk::Sveh(db),
                                                PlydSubchunk::Pveh(da) | PlydSubchunk::Sveh(da),
                                            ) => {
                                                for (ob, oa) in
                                                    db.orders.iter().zip(da.orders.iter())
                                                {
                                                    assert_eq!(
                                                        oa.deadline.to_bits(),
                                                        rebase_time(
                                                            ob.deadline,
                                                            target_now,
                                                            saved_now
                                                        )
                                                        .to_bits()
                                                    );
                                                    assert_eq!(
                                                        oa.created.to_bits(),
                                                        rebase_time(
                                                            ob.created, target_now, saved_now
                                                        )
                                                        .to_bits()
                                                    );
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                tested += 1;
            }
        }
        assert!(tested > 0, "expected at least one XAI save in DRIVER.pl1");
    }

    #[test]
    fn corrupt_and_hostile_inputs_fail_safely_without_panics_or_oom() {
        // Empty / truncated / negative chunk size / overflow / wrong root tag
        assert!(TotlStream::decode(b"").is_err());
        assert!(TotlStream::decode(b"TOTL\x04\x00\x00").is_err());
        assert!(TotlStream::decode(b"TOTL\xFF\xFF\xFF\xFF").is_err());
        assert!(TotlStream::decode(b"TOTL\x00\x00\x00\x7F").is_err());
        assert!(matches!(
            TotlStream::decode(b"XXXX\x00\x00\x00\x00"),
            Err(SaveLoadError::UnexpectedTag { .. })
        ));
        // Trailing bytes after TOTL
        assert!(matches!(
            TotlStream::decode(b"TOTL\x00\x00\x00\x00\x00\x00\x00\x00"),
            Err(SaveLoadError::TrailingBytes { .. })
        ));

        // Negative counted-name length in ROAD/OBST/AMBU/TOWN
        let neg_len = (-5i32).to_le_bytes();
        assert!(matches!(
            RoadChunk::decode_payload(&neg_len),
            Err(SaveLoadError::NegativeCount(-5))
        ));
        assert!(matches!(
            ObstacleChunk::decode_payload(&neg_len),
            Err(SaveLoadError::NegativeCount(-5))
        ));
        assert!(matches!(
            AmbushChunk::decode_payload(&neg_len),
            Err(SaveLoadError::NegativeCount(-5))
        ));
        assert!(matches!(
            TownChunk::decode_payload(&neg_len),
            Err(SaveLoadError::NegativeCount(-5))
        ));

        // Bogus u32::MAX vector counts must be rejected BEFORE allocation (no OOM)
        let mut bogus_drv = LeWriter::new();
        bogus_drv.write_u32(0);
        bogus_drv.write_u32(0);
        bogus_drv.write_u32(0);
        bogus_drv.write_u32(u32::MAX);
        assert!(matches!(
            DriverRecWire::decode_payload(bogus_drv.as_slice()),
            Err(SaveLoadError::UnexpectedEof)
        ));

        let mut bogus_order = LeWriter::new();
        bogus_order.write_bytes(&[0u8; 104]);
        bogus_order.write_u32(u32::MAX);
        let mut r = LeReader::new(bogus_order.as_slice());
        assert!(matches!(
            OrderWire::decode_from(&mut r),
            Err(SaveLoadError::UnexpectedEof)
        ));

        // Bogus GLBL ids_a count
        let mut bogus_glbl = LeWriter::new();
        bogus_glbl.write_bytes(&[0u8; 8 + 64 + 220 + 4]);
        bogus_glbl.write_i32(i32::MAX);
        assert!(matches!(
            GlobalsChunk::decode_payload(bogus_glbl.as_slice()),
            Err(SaveLoadError::UnexpectedEof)
        ));

        // Wrong tag inside TOWN, PRNT, GILT, PLYR
        let mut bad_town = LeWriter::new();
        bad_town.write_i32(0);
        bad_town.write_bytes(b"XXXX\x00\x00\x00\x00");
        assert!(matches!(
            TownChunk::decode_payload(bad_town.as_slice()),
            Err(SaveLoadError::UnexpectedTag { .. })
        ));

        let mut bad_prnt = PresentHeaderWire::default().to_bytes();
        bad_prnt.extend_from_slice(b"XXXX\x00\x00\x00\x00");
        assert!(matches!(
            PresentChunk::decode_payload(&bad_prnt),
            Err(SaveLoadError::UnexpectedTag { .. })
        ));

        assert!(GiltChunk::decode_payload(b"XXXX\x00\x00\x00\x00").is_err());
        let mut seq = 0u32;
        assert!(PlayerChunk::decode_payload(b"P\0XXXX\x00\x00\x00\x00", &mut seq).is_err());

        // Huge positive counted-string length (i32::MAX) must fail without allocating
        let huge_len = i32::MAX.to_le_bytes();
        assert!(RoadChunk::decode_payload(&huge_len).is_err());
        assert!(ObstacleChunk::decode_payload(&huge_len).is_err());
        assert!(AmbushChunk::decode_payload(&huge_len).is_err());
        assert!(TownChunk::decode_payload(&huge_len).is_err());

        // Unknown top-level section tag inside TOTL
        let mut unknown_totl = ChunkWriter::new();
        let t_at = unknown_totl.begin_block(TAG_TOTL);
        write_chunk(&mut unknown_totl, *b"NOPE", &[]);
        unknown_totl.end_block(t_at);
        assert!(matches!(
            TotlStream::decode(&unknown_totl.into_bytes()),
            Err(SaveLoadError::UnexpectedTag { .. })
        ));

        // Bogus u32::MAX count inside DSST
        let mut bogus_dsst = ChunkWriter::new();
        bogus_dsst.write_bytes(b"P\0");
        let p_at = bogus_dsst.begin_block(TAG_PLYD);
        write_chunk(&mut bogus_dsst, TAG_DSST, &u32::MAX.to_le_bytes());
        bogus_dsst.end_block(p_at);
        assert!(matches!(
            PlayerChunk::decode_payload(&bogus_dsst.into_bytes(), &mut seq),
            Err(SaveLoadError::UnexpectedEof)
        ));

        // Bogus u32::MAX waypoint count inside NBLK
        let mut bogus_nblk = LeWriter::new();
        bogus_nblk.write_bytes(&[0u8; 12 + 32 + 4 + 4 + 1 + 4 + 4]);
        bogus_nblk.write_u32(u32::MAX);
        assert!(matches!(
            NblkChunk::decode_payload(bogus_nblk.as_slice()),
            Err(SaveLoadError::UnexpectedEof)
        ));

        // Wrong-tag and truncated mid-payload GILT inside SBLK
        let mut bad_sblk_gilt = LeWriter::new();
        bad_sblk_gilt.write_bytes(&[0u8; 80]);
        bad_sblk_gilt.write_bytes(b"XXXX\x00\x00\x00\x00");
        assert!(matches!(
            SblkChunk::decode_payload(bad_sblk_gilt.as_slice()),
            Err(SaveLoadError::UnexpectedTag { .. })
        ));

        let mut trunc_sblk_gilt = LeWriter::new();
        trunc_sblk_gilt.write_bytes(&[0u8; 80]);
        trunc_sblk_gilt.write_bytes(b"GILT\x43\x00\x00\x00"); // claims 67 bytes, provides 0
        assert!(SblkChunk::decode_payload(trunc_sblk_gilt.as_slice()).is_err());

        // Bogus u32::MAX waypoint count inside SBLK (after valid GILT + header fields)
        let mut bogus_sblk_wp = LeWriter::new();
        bogus_sblk_wp.write_bytes(&[0u8; 80]);
        let mut gc = ChunkWriter::new();
        write_chunk(&mut gc, TAG_GILT, &GiltChunk::default().encode_payload());
        bogus_sblk_wp.write_bytes(&gc.into_bytes());
        bogus_sblk_wp.write_i32(0); // display_name None
        bogus_sblk_wp.write_bytes(&[0u8; 24 + 48 + 8 + 1 + 8 + 1 + 4 + 4]);
        bogus_sblk_wp.write_u32(u32::MAX); // waypoints16 count
        assert!(matches!(
            SblkChunk::decode_payload(bogus_sblk_wp.as_slice()),
            Err(SaveLoadError::UnexpectedEof)
        ));
    }

    #[test]
    fn order_wire_encode_head_matches_encode_to_prefix() {
        let ord = OrderWire {
            cargo_id: -3,
            dest_town: 7,
            src_town: -1,
            pos: PositionId {
                road: 12,
                node: -1,
                t: 0.375,
                segment: 2,
                object: 5,
                flags: 0x11,
                m_28: -1,
            },
            quantity: 12.5,
            price: 3450.25,
            remaining_fraction: 0.75,
            deadline: 1900.0,
            created: 1000.0,
            route_duration: 900.0,
            order_kind: 1,
            route_cost: 412.5,
            player_refs: vec![Some("Driver1".to_string()), None],
            ref_count: 2,
            slot_a: 11,
            slot_b: 22,
        };
        let mut head = LeWriter::with_capacity(ORDER_HEAD_WIRE_SIZE);
        ord.encode_head_to(&mut head);
        assert_eq!(head.as_slice().len(), ORDER_HEAD_WIRE_SIZE);

        let mut full = LeWriter::new();
        ord.encode_to(&mut full);
        assert_eq!(head.as_slice(), &full.as_slice()[..ORDER_HEAD_WIRE_SIZE]);

        let decoded_head = OrderWire::decode_head_exact(head.as_slice()).unwrap();
        assert_eq!(decoded_head.cargo_id, -3);
        assert_eq!(decoded_head.dest_town, 7);
        assert_eq!(decoded_head.src_town, -1);
        assert_eq!(decoded_head.pos, ord.pos);
        assert_eq!(decoded_head.quantity, 12.5);
        assert_eq!(decoded_head.price, 3450.25);
        assert_eq!(decoded_head.remaining_fraction, 0.75);
        assert_eq!(decoded_head.deadline, 1900.0);
        assert_eq!(decoded_head.created, 1000.0);
        assert_eq!(decoded_head.route_duration, 900.0);
        assert_eq!(decoded_head.order_kind, 1);
        assert_eq!(decoded_head.route_cost, 412.5);
        assert!(decoded_head.player_refs.is_empty());
        assert_eq!(
            (
                decoded_head.ref_count,
                decoded_head.slot_a,
                decoded_head.slot_b
            ),
            (0, 0, 0)
        );

        assert!(matches!(
            OrderWire::decode_head_exact(&head.as_slice()[..ORDER_HEAD_WIRE_SIZE - 1]),
            Err(SaveLoadError::Wire(WireError::UnexpectedEof { .. }))
        ));
        let mut oversized = head.into_vec();
        oversized.push(0);
        assert!(matches!(
            OrderWire::decode_head_exact(&oversized),
            Err(SaveLoadError::TrailingBytes {
                expected: ORDER_HEAD_WIRE_SIZE,
                actual: 105
            })
        ));
    }
}
