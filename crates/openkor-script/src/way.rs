//! 4-byte-aligned save chunk framing and `.way` binary road-index parser
//! matching `src/script/runtime.cpp` (`Save_*`, `Rt_ReadRoads`, `SaveBlock_Read`)
//! and .

use core::fmt;

use openkor_formats::cp1251::decode_cp1251;
use openkor_math::DVec3;
use openkor_vfs::{Vfs, VfsError};

/// Default 3×3 identity matrix (rows 0..2) with zero translation (row 3) matching `Rec_Init488900`.
pub const DEFAULT_NODE_MAT: [f64; 12] = [
    1.0, 0.0, 0.0, 0.0, //
    1.0, 0.0, 0.0, 0.0, //
    1.0, 0.0, 0.0, 0.0,
];

/// Rounds `size` up to the next 4-byte boundary using wrapping arithmetic (`Save_BlockEnd`).
#[must_use]
#[inline]
pub const fn aligned_size(size: i32) -> i32 {
    size.wrapping_add(3) & !3
}

/// Number of padding bytes (`0..=3`) needed to align a chunk of length `len` to 4 bytes (`Save_EndBlock`).
#[must_use]
#[inline]
pub const fn pad_len(len: i32) -> i32 {
    (4 - (len & 3)) & 3
}

/// Decoded 8-byte chunk header `(tag, payload_offset, payload_size)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkHeader {
    /// Four-byte chunk identifier (e.g. `*b"WTWR"`).
    pub tag: [u8; 4],
    /// Byte offset where the chunk payload starts.
    pub data_offset: usize,
    /// Unpadded payload length in bytes.
    pub size: usize,
    /// Byte offset immediately after the 4-byte-aligned chunk payload.
    pub end_offset: usize,
}

/// Typed error returned while decoding chunks or `.way` road-index files.
#[derive(Debug)]
pub enum WayError {
    /// Truncated chunk header or payload.
    UnexpectedEof,
    /// Negative chunk payload size in header.
    NegativeChunkSize(i32),
    /// Chunk payload (or aligned end) overflows its enclosing container or input slice.
    ChunkOverflow,
    /// Malformed fixed-size payload (e.g. short `ATTR`/`POSN`/`ORTN`/`FLAG`/`VDAT` or misaligned `WDTH`).
    InvalidPayload(&'static str),
    /// Sub-chunk (`RTEN`/`VDAT`/`WDTH`) appeared in `RSEG` before any `ATTR` started a segment.
    UnexpectedSubchunk([u8; 4]),
    /// Underlying VFS error while reading a `.way` asset.
    Vfs(VfsError),
}

impl fmt::Display for WayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("unexpected EOF in .way chunk stream"),
            Self::NegativeChunkSize(n) => write!(f, "negative chunk size {n}"),
            Self::ChunkOverflow => f.write_str("chunk size overflows enclosing block"),
            Self::InvalidPayload(msg) => write!(f, "invalid .way chunk payload: {msg}"),
            Self::UnexpectedSubchunk(tag) => {
                write!(f, "unexpected .way subchunk {:?}", tag)
            }
            Self::Vfs(err) => write!(f, "VFS error reading .way file: {err}"),
        }
    }
}

impl std::error::Error for WayError {}

impl From<VfsError> for WayError {
    fn from(value: VfsError) -> Self {
        Self::Vfs(value)
    }
}

/// Cursor over 4-byte-aligned binary chunks in a byte slice.
#[derive(Debug, Clone)]
pub struct ChunkReader<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> ChunkReader<'a> {
    /// Creates a reader covering `data[start..end]`.
    #[must_use]
    pub fn new(data: &'a [u8], start: usize, end: usize) -> Self {
        let clamped_end = end.min(data.len());
        let clamped_start = start.min(clamped_end);
        Self {
            data,
            pos: clamped_start,
            end: clamped_end,
        }
    }

    /// Current byte offset within the underlying slice.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Returns `true` while unread bytes remain in this chunk scope.
    #[must_use]
    pub const fn has_more(&self) -> bool {
        self.pos < self.end
    }

    /// Reads the next chunk header and advances the cursor to the aligned end of that chunk.
    pub fn next_chunk(&mut self) -> Result<(ChunkHeader, &'a [u8]), WayError> {
        let header_end = self.pos.checked_add(8).ok_or(WayError::ChunkOverflow)?;
        if header_end > self.end {
            return Err(WayError::UnexpectedEof);
        }
        let tag: [u8; 4] = self.data[self.pos..self.pos + 4]
            .try_into()
            .map_err(|_| WayError::UnexpectedEof)?;
        let raw_size = i32::from_le_bytes(
            self.data[self.pos + 4..self.pos + 8]
                .try_into()
                .map_err(|_| WayError::UnexpectedEof)?,
        );
        if raw_size < 0 {
            return Err(WayError::NegativeChunkSize(raw_size));
        }
        let size = raw_size as usize;
        let data_offset = header_end;
        let aligned = size.checked_add(3).ok_or(WayError::ChunkOverflow)? & !3;
        let payload_end = data_offset
            .checked_add(size)
            .ok_or(WayError::ChunkOverflow)?;
        let aligned_end = data_offset
            .checked_add(aligned)
            .ok_or(WayError::ChunkOverflow)?;
        // `self.end <= self.data.len()` and `aligned_end >= payload_end`, so one check covers both.
        if aligned_end > self.end {
            return Err(WayError::ChunkOverflow);
        }
        self.pos = aligned_end;
        let hdr = ChunkHeader {
            tag,
            data_offset,
            size,
            end_offset: aligned_end,
        };
        Ok((hdr, &self.data[data_offset..payload_end]))
    }
}

/// Builder for 4-byte-aligned binary save / `.way` chunks (`Save_BeginBlock` / `Save_EndBlock`).
#[derive(Debug, Default, Clone)]
pub struct ChunkWriter {
    buf: Vec<u8>,
}

impl ChunkWriter {
    /// Creates an empty chunk writer.
    #[must_use]
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Starts a new chunk with `tag`, returning the byte offset of its 4-byte length field.
    pub fn begin_block(&mut self, tag: [u8; 4]) -> usize {
        self.buf.extend_from_slice(&tag);
        let at = self.buf.len();
        self.buf.extend_from_slice(&0u32.to_le_bytes());
        at
    }

    /// Appends raw payload bytes to the current chunk.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Patches the length field at `at` and appends `0..=3` zero padding bytes.
    pub fn end_block(&mut self, at: usize) {
        let len = self.buf.len().saturating_sub(at + 4);
        let len_u32 = u32::try_from(len).expect("chunk payload exceeds u32");
        self.buf[at..at + 4].copy_from_slice(&len_u32.to_le_bytes());
        let pad = pad_len(len_u32 as i32) as usize;
        self.buf.resize(self.buf.len() + pad, 0u8);
    }

    /// Consumes the writer and returns the encoded bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

/// Road graph node parsed from an `RNOD` chunk (`ScriptRoadObject`).
#[derive(Debug, Clone, PartialEq)]
pub struct WayNode {
    /// UTF-8 node name decoded from CP1251 `NNAM` (empty if absent).
    pub name: String,
    /// World position (`POSN`, or overwritten by `ORTN` row 3).
    pub pos: DVec3,
    /// 3×4 transform matrix (`ORTN`; defaults to 3×3 identity + zero translation).
    pub mat: [f64; 12],
    /// Node flag bitmask (`FLAG`).
    pub val: i32,
    /// Whether an `ORTN` transform chunk was present.
    pub has_mat: bool,
}

impl Default for WayNode {
    fn default() -> Self {
        Self {
            name: String::new(),
            pos: DVec3::ZERO,
            mat: DEFAULT_NODE_MAT,
            val: 0,
            has_mat: false,
        }
    }
}

/// Road segment parsed from an `ATTR` (+ optional `RTEN`/`VDAT`/`WDTH`) sequence inside `RSEG`
/// (`ScriptRoadListItem`).
#[derive(Debug, Clone, PartialEq)]
pub struct WaySegment {
    /// Road segment scalar parameter from `ATTR` (`d0`).
    pub d0: f64,
    /// Road segment integer attribute from `ATTR` (`i8`).
    pub i8: i32,
    /// Segment flags with retail bit-1/bit-2 normalization (`flags | 1` if `flags & 1 != 0` else `flags | 2`).
    pub flags: u32,
    /// Optional `RTEN` UTF-8 text (distinguishes absent `RTEN` from empty `RTEN`).
    pub rten: Option<String>,
    /// Polyline / B-line control points from `VDAT`.
    pub points: Vec<DVec3>,
    /// Width/attribute `u32` pairs from `WDTH`.
    pub widths: Vec<[u32; 2]>,
}

/// Named room parsed from a `GROM` chunk (`ScriptRoadSet`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WayRoom {
    /// UTF-8 room name decoded from CP1251 `RNAM`.
    pub name: String,
    /// Road nodes (`RNOD`, materialized into `ScriptRoadSet::lists` in C++).
    pub nodes: Vec<WayNode>,
    /// Road segments (`RSEG`, materialized into `ScriptRoadSet::items` in C++).
    pub segments: Vec<WaySegment>,
}

/// Top-level decoded `.way` binary road index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WayFile {
    /// Map/module names from `MNAM` chunks under `WTWR`.
    pub map_names: Vec<String>,
    /// Rooms parsed from `GROM` chunks under `GDAT`.
    pub rooms: Vec<WayRoom>,
}

/// Successful `.way` parse output together with the exact aligned byte count consumed.
#[derive(Debug, Clone, PartialEq)]
pub struct WayParseResult {
    /// Decoded road-index data.
    pub way: WayFile,
    /// Exact number of bytes consumed by the root chunk (`8 + aligned_size(root_size)`).
    pub bytes_consumed: usize,
}

fn decode_cstr_cp1251(payload: &[u8]) -> String {
    let nul = payload
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(payload.len());
    decode_cp1251(&payload[..nul])
}

fn read_f64_le(bytes: &[u8], off: usize) -> Result<f64, WayError> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or(WayError::InvalidPayload("truncated f64"))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| WayError::InvalidPayload("truncated f64"))?;
    Ok(f64::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, WayError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or(WayError::InvalidPayload("truncated u32"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| WayError::InvalidPayload("truncated u32"))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_i32_le(bytes: &[u8], off: usize) -> Result<i32, WayError> {
    Ok(read_u32_le(bytes, off)? as i32)
}

fn read_dvec3_le(bytes: &[u8], off: usize) -> Result<DVec3, WayError> {
    Ok(DVec3::new(
        read_f64_le(bytes, off)?,
        read_f64_le(bytes, off + 8)?,
        read_f64_le(bytes, off + 16)?,
    ))
}

fn parse_rnod(data: &[u8], start: usize, end: usize) -> Result<WayNode, WayError> {
    let mut reader = ChunkReader::new(data, start, end);
    let mut node = WayNode::default();

    // Retail reads the first subchunk expecting `NNAM`; if `RNOD` is empty, return default node.
    if reader.has_more() {
        let (hdr, payload) = reader.next_chunk()?;
        if hdr.tag == *b"NNAM" {
            node.name = decode_cstr_cp1251(payload);
        }
    }

    while reader.has_more() {
        let (hdr, payload) = reader.next_chunk()?;
        match &hdr.tag {
            b"POSN" => {
                if payload.len() < 24 {
                    return Err(WayError::InvalidPayload("POSN shorter than 24 bytes"));
                }
                node.pos = read_dvec3_le(payload, 0)?;
            }
            b"ORTN" => {
                if payload.len() < 96 {
                    return Err(WayError::InvalidPayload("ORTN shorter than 96 bytes"));
                }
                for (i, slot) in node.mat.iter_mut().enumerate() {
                    *slot = read_f64_le(payload, i * 8)?;
                }
                node.pos = DVec3::new(node.mat[9], node.mat[10], node.mat[11]);
                node.has_mat = true;
            }
            b"FLAG" => {
                if payload.len() < 4 {
                    return Err(WayError::InvalidPayload("FLAG shorter than 4 bytes"));
                }
                node.val = read_i32_le(payload, 0)?;
            }
            _ => {}
        }
    }
    Ok(node)
}

fn parse_rseg(
    data: &[u8],
    start: usize,
    end: usize,
    out_segments: &mut Vec<WaySegment>,
) -> Result<(), WayError> {
    let mut reader = ChunkReader::new(data, start, end);
    while reader.has_more() {
        let (hdr, payload) = reader.next_chunk()?;
        match &hdr.tag {
            b"ATTR" => {
                if payload.len() < 16 {
                    return Err(WayError::InvalidPayload("ATTR shorter than 16 bytes"));
                }
                let raw_flags = read_u32_le(payload, 0)?;
                let flags = if (raw_flags & 1) != 0 {
                    raw_flags | 1
                } else {
                    raw_flags | 2
                };
                let d0 = read_f64_le(payload, 4)?;
                let i8_val = read_i32_le(payload, 12)?;
                out_segments.push(WaySegment {
                    d0,
                    i8: i8_val,
                    flags,
                    rten: None,
                    points: Vec::new(),
                    widths: Vec::new(),
                });
            }
            b"RTEN" => {
                let last = out_segments
                    .last_mut()
                    .ok_or(WayError::UnexpectedSubchunk(*b"RTEN"))?;
                let text = decode_cstr_cp1251(payload);
                match &mut last.rten {
                    Some(existing) => existing.push_str(&text),
                    None => last.rten = Some(text),
                }
            }
            b"VDAT" => {
                let last = out_segments
                    .last_mut()
                    .ok_or(WayError::UnexpectedSubchunk(*b"VDAT"))?;
                if payload.len() < 4 {
                    return Err(WayError::InvalidPayload("VDAT shorter than 4 bytes"));
                }
                let count = read_i32_le(payload, 0)?;
                if count < 0 {
                    return Err(WayError::InvalidPayload("negative VDAT point count"));
                }
                let count_usize = count as usize;
                let need = count_usize
                    .checked_mul(24)
                    .and_then(|n| n.checked_add(4))
                    .ok_or(WayError::InvalidPayload("VDAT point count overflow"))?;
                if need > payload.len() {
                    return Err(WayError::InvalidPayload("VDAT truncated point array"));
                }
                last.points.reserve(count_usize);
                for i in 0..count_usize {
                    last.points.push(read_dvec3_le(payload, 4 + i * 24)?);
                }
            }
            b"WDTH" => {
                let last = out_segments
                    .last_mut()
                    .ok_or(WayError::UnexpectedSubchunk(*b"WDTH"))?;
                if payload.len() % 8 != 0 {
                    return Err(WayError::InvalidPayload("WDTH length not a multiple of 8"));
                }
                let pairs = payload.len() / 8;
                last.widths.reserve(pairs);
                for i in 0..pairs {
                    let a = read_u32_le(payload, i * 8)?;
                    let b = read_u32_le(payload, i * 8 + 4)?;
                    last.widths.push([a, b]);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_grom(data: &[u8], start: usize, end: usize) -> Result<WayRoom, WayError> {
    let mut reader = ChunkReader::new(data, start, end);
    let mut room = WayRoom::default();

    // Retail reads the first subchunk expecting `RNAM`; if `GROM` is empty, keep empty room.
    if reader.has_more() {
        let (hdr, payload) = reader.next_chunk()?;
        if hdr.tag == *b"RNAM" {
            room.name = decode_cstr_cp1251(payload);
        }
    }

    while reader.has_more() {
        let (hdr, _) = reader.next_chunk()?;
        match &hdr.tag {
            b"RNOD" => {
                room.nodes.push(parse_rnod(
                    data,
                    hdr.data_offset,
                    hdr.data_offset + hdr.size,
                )?);
            }
            b"RSEG" => {
                parse_rseg(
                    data,
                    hdr.data_offset,
                    hdr.data_offset + hdr.size,
                    &mut room.segments,
                )?;
            }
            _ => {}
        }
    }
    Ok(room)
}

fn parse_gdat(
    data: &[u8],
    start: usize,
    end: usize,
    out_rooms: &mut Vec<WayRoom>,
) -> Result<(), WayError> {
    let mut reader = ChunkReader::new(data, start, end);
    while reader.has_more() {
        let (hdr, _) = reader.next_chunk()?;
        if hdr.tag == *b"GROM" {
            out_rooms.push(parse_grom(
                data,
                hdr.data_offset,
                hdr.data_offset + hdr.size,
            )?);
        }
    }
    Ok(())
}

/// Parses one root `.way` chunk (`WTWR`, standalone `GDAT`, or unknown root tag)
/// from `data`, returning the decoded [`WayFile`] and exact aligned bytes consumed.
pub fn parse_way_bytes(data: &[u8]) -> Result<WayParseResult, WayError> {
    let mut root_reader = ChunkReader::new(data, 0, data.len());
    let (root_hdr, _) = root_reader.next_chunk()?;
    let mut way = WayFile::default();
    let payload_start = root_hdr.data_offset;
    let payload_end = root_hdr.data_offset + root_hdr.size;

    if root_hdr.tag == *b"WTWR" {
        let mut reader = ChunkReader::new(data, payload_start, payload_end);
        while reader.has_more() {
            let (hdr, payload) = reader.next_chunk()?;
            match &hdr.tag {
                b"MNAM" => way.map_names.push(decode_cstr_cp1251(payload)),
                b"GDAT" => parse_gdat(
                    data,
                    hdr.data_offset,
                    hdr.data_offset + hdr.size,
                    &mut way.rooms,
                )?,
                _ => {}
            }
        }
    } else if root_hdr.tag == *b"GDAT" {
        parse_gdat(data, payload_start, payload_end, &mut way.rooms)?;
    }

    Ok(WayParseResult {
        way,
        bytes_consumed: root_hdr.end_offset,
    })
}

/// Reads and parses a `.way` asset through [`openkor_vfs::Vfs`] (case-insensitive / Android SAF safe).
pub fn parse_way_vfs(vfs: &dyn Vfs, path: &str) -> Result<WayFile, WayError> {
    let bytes = vfs.read(path)?;
    Ok(parse_way_bytes(&bytes)?.way)
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_formats::cp1251::encode_cp1251;
    use openkor_vfs::MemoryVfs;

    fn write_cstr_chunk(w: &mut ChunkWriter, tag: [u8; 4], text: &str) {
        let at = w.begin_block(tag);
        w.write_bytes(&encode_cp1251(text));
        w.write_bytes(&[0u8]);
        w.end_block(at);
    }

    fn build_sample_way(wrap_wtwr: bool) -> Vec<u8> {
        let mut w = ChunkWriter::new();
        let outer = if wrap_wtwr {
            let at = w.begin_block(*b"WTWR");
            write_cstr_chunk(&mut w, *b"MNAM", "карта_aa");
            Some(at)
        } else {
            None
        };

        let gdat = w.begin_block(*b"GDAT");
        let grom = w.begin_block(*b"GROM");
        write_cstr_chunk(&mut w, *b"RNAM", "комната_01");

        // RNOD 1: POSN + FLAG (default identity matrix, has_mat = false)
        let n1 = w.begin_block(*b"RNOD");
        write_cstr_chunk(&mut w, *b"NNAM", "узел_1");
        let posn = w.begin_block(*b"POSN");
        for v in [10.0f64, 20.0, 30.0] {
            w.write_bytes(&v.to_le_bytes());
        }
        w.end_block(posn);
        let flag = w.begin_block(*b"FLAG");
        w.write_bytes(&3i32.to_le_bytes());
        w.end_block(flag);
        w.end_block(n1);

        // RNOD 2: ORTN overrides pos and sets has_mat = true
        let n2 = w.begin_block(*b"RNOD");
        write_cstr_chunk(&mut w, *b"NNAM", "node_2");
        let ortn = w.begin_block(*b"ORTN");
        let mat: [f64; 12] = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0, 200.0, 300.0,
        ];
        for v in mat {
            w.write_bytes(&v.to_le_bytes());
        }
        w.end_block(ortn);
        w.end_block(n2);

        // RSEG with 2 ATTR blocks: first omits RTEN (flags=0 -> flags|2=2),
        // second has empty RTEN "" and flags=1 -> flags|1=1.
        let rseg = w.begin_block(*b"RSEG");
        let attr1 = w.begin_block(*b"ATTR");
        w.write_bytes(&0u32.to_le_bytes());
        w.write_bytes(&2.5f64.to_le_bytes());
        w.write_bytes(&7i32.to_le_bytes());
        w.end_block(attr1);
        let vdat = w.begin_block(*b"VDAT");
        w.write_bytes(&2i32.to_le_bytes());
        for v in [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0] {
            w.write_bytes(&v.to_le_bytes());
        }
        w.end_block(vdat);
        let wdth = w.begin_block(*b"WDTH");
        w.write_bytes(&11u32.to_le_bytes());
        w.write_bytes(&22u32.to_le_bytes());
        w.end_block(wdth);

        let attr2 = w.begin_block(*b"ATTR");
        w.write_bytes(&5u32.to_le_bytes()); // bit 0 set -> stays 5
        w.write_bytes(&1.0f64.to_le_bytes());
        w.write_bytes(&(-1i32).to_le_bytes());
        w.end_block(attr2);
        write_cstr_chunk(&mut w, *b"RTEN", "");
        w.end_block(rseg);

        w.end_block(grom);
        w.end_block(gdat);
        if let Some(at) = outer {
            w.end_block(at);
        }
        w.into_bytes()
    }

    #[test]
    fn alignment_and_padding_helpers() {
        assert_eq!(aligned_size(0), 0);
        assert_eq!(aligned_size(1), 4);
        assert_eq!(aligned_size(3), 4);
        assert_eq!(aligned_size(4), 4);
        assert_eq!(aligned_size(5), 8);
        assert_eq!(aligned_size(i32::MAX), i32::MIN); // wrapping, never panics
        assert_eq!(pad_len(0), 0);
        assert_eq!(pad_len(1), 3);
        assert_eq!(pad_len(2), 2);
        assert_eq!(pad_len(3), 1);
        assert_eq!(pad_len(4), 0);
    }

    #[test]
    fn parse_wtwr_standalone_gdat_and_vfs_cp1251() {
        let mut bytes = build_sample_way(true);
        let exact_len = bytes.len();
        bytes.extend_from_slice(b"TRAILING_BYTES");
        let res = parse_way_bytes(&bytes).expect("valid WTWR");
        assert_eq!(res.bytes_consumed, exact_len);
        assert_eq!(res.way.map_names, vec!["карта_aa"]);
        assert_eq!(res.way.rooms.len(), 1);
        let room = &res.way.rooms[0];
        assert_eq!(room.name, "комната_01");
        assert_eq!(room.nodes.len(), 2);
        assert_eq!(room.nodes[0].name, "узел_1");
        assert_eq!(room.nodes[0].pos, DVec3::new(10.0, 20.0, 30.0));
        assert_eq!(room.nodes[0].mat, DEFAULT_NODE_MAT);
        assert_eq!(room.nodes[0].val, 3);
        assert!(!room.nodes[0].has_mat);
        assert_eq!(room.nodes[1].pos, DVec3::new(100.0, 200.0, 300.0));
        assert!(room.nodes[1].has_mat);

        assert_eq!(room.segments.len(), 2);
        assert_eq!(room.segments[0].flags, 2);
        assert_eq!(room.segments[0].d0, 2.5);
        assert_eq!(room.segments[0].i8, 7);
        assert_eq!(room.segments[0].rten, None);
        assert_eq!(room.segments[0].points.len(), 2);
        assert_eq!(room.segments[0].widths, vec![[11, 22]]);
        assert_eq!(room.segments[1].flags, 5);
        assert_eq!(room.segments[1].rten, Some(String::new()));

        // Standalone GDAT + MemoryVfs case-insensitive loading.
        let gdat_bytes = build_sample_way(false);
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").unwrap();
        vfs.write("ENV/Test.WAY", &gdat_bytes).unwrap();
        let via_vfs = parse_way_vfs(&vfs, "env/test.way").expect("VFS way parse");
        assert!(via_vfs.map_names.is_empty());
        assert_eq!(via_vfs.rooms.len(), 1);
        assert_eq!(via_vfs.rooms[0].name, "комната_01");
    }

    #[test]
    fn unknown_root_empty_containers_and_malformed_rejection() {
        // Unknown root tag with valid size returns empty WayFile + exact bytes_consumed.
        let mut w = ChunkWriter::new();
        let u = w.begin_block(*b"XXXX");
        w.write_bytes(b"abc");
        w.end_block(u);
        let unknown = parse_way_bytes(&w.into_bytes()).expect("unknown root ok");
        assert!(unknown.way.rooms.is_empty());
        assert_eq!(unknown.bytes_consumed, 12);

        // Empty GROM and empty RNOD do not fail or read out of bounds.
        let mut w2 = ChunkWriter::new();
        let gd = w2.begin_block(*b"GDAT");
        let gr = w2.begin_block(*b"GROM");
        w2.end_block(gr);
        let gr2 = w2.begin_block(*b"GROM");
        let skip = w2.begin_block(*b"JUNK");
        w2.end_block(skip);
        let nd = w2.begin_block(*b"RNOD");
        w2.end_block(nd);
        w2.end_block(gr2);
        w2.end_block(gd);
        let empty_res = parse_way_bytes(&w2.into_bytes()).expect("empty containers ok");
        assert_eq!(empty_res.way.rooms.len(), 2);
        assert_eq!(empty_res.way.rooms[1].nodes.len(), 1);

        // Truncated header / negative size / overflowing size.
        assert!(matches!(
            parse_way_bytes(b"WTW"),
            Err(WayError::UnexpectedEof)
        ));
        let neg = [b'W', b'T', b'W', b'R', 0xff, 0xff, 0xff, 0xff];
        assert!(matches!(
            parse_way_bytes(&neg),
            Err(WayError::NegativeChunkSize(-1))
        ));
        let over = [b'W', b'T', b'W', b'R', 0x64, 0, 0, 0];
        assert!(matches!(
            parse_way_bytes(&over),
            Err(WayError::ChunkOverflow)
        ));

        // RSEG with RTEN before ATTR.
        let mut bad_rseg = ChunkWriter::new();
        let g = bad_rseg.begin_block(*b"GDAT");
        let r = bad_rseg.begin_block(*b"GROM");
        write_cstr_chunk(&mut bad_rseg, *b"RNAM", "r");
        let s = bad_rseg.begin_block(*b"RSEG");
        write_cstr_chunk(&mut bad_rseg, *b"RTEN", "orphan");
        bad_rseg.end_block(s);
        bad_rseg.end_block(r);
        bad_rseg.end_block(g);
        assert!(matches!(
            parse_way_bytes(&bad_rseg.into_bytes()),
            Err(WayError::UnexpectedSubchunk(t)) if t == *b"RTEN"
        ));

        // Misaligned WDTH (length 4 != multiple of 8).
        let mut bad_wdth = ChunkWriter::new();
        let g = bad_wdth.begin_block(*b"GDAT");
        let r = bad_wdth.begin_block(*b"GROM");
        write_cstr_chunk(&mut bad_wdth, *b"RNAM", "r");
        let s = bad_wdth.begin_block(*b"RSEG");
        let a = bad_wdth.begin_block(*b"ATTR");
        bad_wdth.write_bytes(&[0u8; 16]);
        bad_wdth.end_block(a);
        let wd = bad_wdth.begin_block(*b"WDTH");
        bad_wdth.write_bytes(&[0u8; 4]);
        bad_wdth.end_block(wd);
        bad_wdth.end_block(s);
        bad_wdth.end_block(r);
        bad_wdth.end_block(g);
        assert!(matches!(
            parse_way_bytes(&bad_wdth.into_bytes()),
            Err(WayError::InvalidPayload(_))
        ));

        // Negative VDAT point count.
        let mut bad_vdat = ChunkWriter::new();
        let g = bad_vdat.begin_block(*b"GDAT");
        let r = bad_vdat.begin_block(*b"GROM");
        write_cstr_chunk(&mut bad_vdat, *b"RNAM", "r");
        let s = bad_vdat.begin_block(*b"RSEG");
        let a = bad_vdat.begin_block(*b"ATTR");
        bad_vdat.write_bytes(&[0u8; 16]);
        bad_vdat.end_block(a);
        let vd = bad_vdat.begin_block(*b"VDAT");
        bad_vdat.write_bytes(&(-5i32).to_le_bytes());
        bad_vdat.end_block(vd);
        bad_vdat.end_block(s);
        bad_vdat.end_block(r);
        bad_vdat.end_block(g);
        assert!(matches!(
            parse_way_bytes(&bad_vdat.into_bytes()),
            Err(WayError::InvalidPayload(_))
        ));

        // Exhaustive malformed payload table: short POSN/ORTN/FLAG/ATTR/VDAT, VDAT i32::MAX OOM guard,
        // VDAT/WDTH before ATTR, and child chunk escaping parent bounds.
        let wrap_rnod = |tag: [u8; 4], payload: &[u8]| -> Vec<u8> {
            let mut w = ChunkWriter::new();
            let g = w.begin_block(*b"GDAT");
            let r = w.begin_block(*b"GROM");
            write_cstr_chunk(&mut w, *b"RNAM", "r");
            let nd = w.begin_block(*b"RNOD");
            write_cstr_chunk(&mut w, *b"NNAM", "n");
            let c = w.begin_block(tag);
            w.write_bytes(payload);
            w.end_block(c);
            w.end_block(nd);
            w.end_block(r);
            w.end_block(g);
            w.into_bytes()
        };
        let wrap_rseg = |with_attr: bool, tag: [u8; 4], payload: &[u8]| -> Vec<u8> {
            let mut w = ChunkWriter::new();
            let g = w.begin_block(*b"GDAT");
            let r = w.begin_block(*b"GROM");
            write_cstr_chunk(&mut w, *b"RNAM", "r");
            let s = w.begin_block(*b"RSEG");
            if with_attr {
                let a = w.begin_block(*b"ATTR");
                w.write_bytes(&[0u8; 16]);
                w.end_block(a);
            }
            let c = w.begin_block(tag);
            w.write_bytes(payload);
            w.end_block(c);
            w.end_block(s);
            w.end_block(r);
            w.end_block(g);
            w.into_bytes()
        };

        for bad in [
            wrap_rnod(*b"POSN", &[0u8; 16]),
            wrap_rnod(*b"ORTN", &[0u8; 80]),
            wrap_rnod(*b"FLAG", &[0u8; 2]),
            wrap_rseg(false, *b"ATTR", &[0u8; 12]),
            wrap_rseg(true, *b"VDAT", &[0u8; 2]),
            wrap_rseg(true, *b"VDAT", &1i32.to_le_bytes()), // count=1 without 24B point
            wrap_rseg(true, *b"VDAT", &i32::MAX.to_le_bytes()), // count=i32::MAX OOM guard
        ] {
            assert!(matches!(
                parse_way_bytes(&bad),
                Err(WayError::InvalidPayload(_))
            ));
        }

        for orphan_tag in [*b"VDAT", *b"WDTH"] {
            let orphan = wrap_rseg(false, orphan_tag, &[0u8; 8]);
            assert!(matches!(
                parse_way_bytes(&orphan),
                Err(WayError::UnexpectedSubchunk(t)) if t == orphan_tag
            ));
        }

        // Child chunk escaping parent bounds (GDAT size=12, inner GROM claims size=100).
        let mut escape = Vec::new();
        escape.extend_from_slice(b"GDAT");
        escape.extend_from_slice(&12u32.to_le_bytes());
        escape.extend_from_slice(b"GROM");
        escape.extend_from_slice(&100u32.to_le_bytes());
        escape.extend_from_slice(&[0u8; 4]);
        escape.extend_from_slice(&[0u8; 128]);
        assert!(matches!(
            parse_way_bytes(&escape),
            Err(WayError::ChunkOverflow)
        ));

        // ORTN followed by POSN preserves `has_mat == true` while updating `pos`, and
        // non-NUL-terminated CP1251 strings decode cleanly without panicking.
        let mut edge = ChunkWriter::new();
        let g = edge.begin_block(*b"GDAT");
        let r = edge.begin_block(*b"GROM");
        let rn = edge.begin_block(*b"RNAM");
        edge.write_bytes(b"\xcf\xf0"); // no trailing NUL
        edge.end_block(rn);
        let nd = edge.begin_block(*b"RNOD");
        let nn = edge.begin_block(*b"NNAM");
        edge.write_bytes(b"raw_no_nul");
        edge.end_block(nn);
        let ortn = edge.begin_block(*b"ORTN");
        let mut mat = [0.0f64; 12];
        mat[0] = 2.0;
        mat[9] = 10.0;
        mat[10] = 20.0;
        mat[11] = 30.0;
        for v in mat {
            edge.write_bytes(&v.to_le_bytes());
        }
        edge.end_block(ortn);
        let posn = edge.begin_block(*b"POSN");
        for v in [7.0f64, 8.0, 9.0] {
            edge.write_bytes(&v.to_le_bytes());
        }
        edge.end_block(posn);
        edge.end_block(nd);
        edge.end_block(r);
        edge.end_block(g);
        let parsed_edge = parse_way_bytes(&edge.into_bytes()).expect("edge way ok");
        assert_eq!(parsed_edge.way.rooms[0].name, "Пр");
        let node = &parsed_edge.way.rooms[0].nodes[0];
        assert_eq!(node.name, "raw_no_nul");
        assert!(node.has_mat);
        assert_eq!(node.mat[0], 2.0);
        assert_eq!(node.pos, DVec3::new(7.0, 8.0, 9.0));
    }
}
