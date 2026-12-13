//! Explicit little-endian binary wire codecs for `OpenKOR` (`.pl1` saves,
//! `.tr` replay streams, `.b3d`, `.fon`, `.msk`, `.tga`, `.plm`, `.wav`, and
//! `veh.tech` binary headers).
//!
//! Mirrors every on-disk/wire struct from `src/engine/engine_wire_formats.h`
//! and `src/truck/truck_wire_formats.h` without unsafe casts or alignment
//! assumptions, preserving exact IEEE-754 float bit patterns and union padding.

use std::fmt;

/// Typed errors returned by little-endian wire decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    UnexpectedEof { expected: usize, remaining: usize },
    TrailingBytes { expected: usize, actual: usize },
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof {
                expected,
                remaining,
            } => write!(
                f,
                "unexpected EOF: needed {expected} bytes, only {remaining} remaining"
            ),
            Self::TrailingBytes { expected, actual } => {
                write!(
                    f,
                    "exact wire size mismatch: expected {expected} bytes, got {actual}"
                )
            }
        }
    }
}

impl std::error::Error for WireError {}

/// Checked little-endian byte slice reader.
#[derive(Debug, Clone)]
pub struct LeReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> LeReader<'a> {
    #[must_use]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], WireError> {
        let rem = self.remaining();
        if len > rem {
            return Err(WireError::UnexpectedEof {
                expected: len,
                remaining: rem,
            });
        }
        let start = self.pos;
        self.pos += len;
        Ok(&self.buf[start..self.pos])
    }

    pub fn read_array<const N: usize>(&mut self) -> Result<[u8; N], WireError> {
        let slice = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    pub fn read_u8(&mut self) -> Result<u8, WireError> {
        Ok(self.read_array::<1>()?[0])
    }

    pub fn read_u16(&mut self) -> Result<u16, WireError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    pub fn read_u32(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    pub fn read_i32(&mut self) -> Result<i32, WireError> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    pub fn read_u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    pub fn read_f32(&mut self) -> Result<f32, WireError> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    pub fn read_f64(&mut self) -> Result<f64, WireError> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    pub fn read_i32_array<const N: usize>(&mut self) -> Result<[i32; N], WireError> {
        let mut out = [0i32; N];
        for slot in &mut out {
            *slot = self.read_i32()?;
        }
        Ok(out)
    }

    pub fn read_f32_array<const N: usize>(&mut self) -> Result<[f32; N], WireError> {
        let mut out = [0.0f32; N];
        for slot in &mut out {
            *slot = self.read_f32()?;
        }
        Ok(out)
    }
}

/// Little-endian byte buffer writer.
#[derive(Debug, Default, Clone)]
pub struct LeWriter {
    buf: Vec<u8>,
}

impl LeWriter {
    #[must_use]
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_i32_array(&mut self, values: &[i32]) {
        for &v in values {
            self.write_i32(v);
        }
    }

    pub fn write_f32_array(&mut self, values: &[f32]) {
        for &v in values {
            self.write_f32(v);
        }
    }
}

/// Shared contract for all fixed-width little-endian binary wire structures.
pub trait WireCodec: Sized {
    const WIRE_SIZE: usize;

    /// Decodes one record from a streaming [`LeReader`].
    fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError>;

    /// Appends one record to a streaming [`LeWriter`].
    fn encode_to(&self, w: &mut LeWriter);

    /// Decodes a buffer whose length MUST equal [`Self::WIRE_SIZE`] exactly.
    fn decode_exact(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < Self::WIRE_SIZE {
            return Err(WireError::UnexpectedEof {
                expected: Self::WIRE_SIZE,
                remaining: bytes.len(),
            });
        }
        if bytes.len() > Self::WIRE_SIZE {
            return Err(WireError::TrailingBytes {
                expected: Self::WIRE_SIZE,
                actual: bytes.len(),
            });
        }
        let mut r = LeReader::new(bytes);
        Self::decode_from(&mut r)
    }

    /// Encodes this record into a newly allocated [`Vec<u8>`] of length [`Self::WIRE_SIZE`].
    #[must_use]
    fn to_bytes(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(Self::WIRE_SIZE);
        self.encode_to(&mut w);
        debug_assert_eq!(w.as_slice().len(), Self::WIRE_SIZE);
        w.into_vec()
    }
}

/// Wire formats mirroring `src/engine/engine_wire_formats.h` (17 structs).
pub mod engine {
    use super::{LeReader, LeWriter, WireCodec, WireError};

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct Ints3Hdr {
        pub a: i32,
        pub b: i32,
        pub count: i32,
    }

    impl WireCodec for Ints3Hdr {
        const WIRE_SIZE: usize = 12;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                a: r.read_i32()?,
                b: r.read_i32()?,
                count: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.a);
            w.write_i32(self.b);
            w.write_i32(self.count);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct Name32 {
        pub s: [u8; 32],
    }

    impl WireCodec for Name32 {
        const WIRE_SIZE: usize = 32;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                s: r.read_array::<32>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_bytes(&self.s);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct B3dTriFace {
        pub flags: u32,
        pub tex_scale: f32,
        pub mat_idx: i32,
        pub aux_idx: i32,
        pub vert_count: i32,
        pub vert_idx: [i32; 3],
    }

    impl WireCodec for B3dTriFace {
        const WIRE_SIZE: usize = 32;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                flags: r.read_u32()?,
                tex_scale: r.read_f32()?,
                mat_idx: r.read_i32()?,
                aux_idx: r.read_i32()?,
                vert_count: r.read_i32()?,
                vert_idx: r.read_i32_array::<3>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u32(self.flags);
            w.write_f32(self.tex_scale);
            w.write_i32(self.mat_idx);
            w.write_i32(self.aux_idx);
            w.write_i32(self.vert_count);
            w.write_i32_array(&self.vert_idx);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct B3dNodeHdr {
        pub name: [u8; 32],
        pub kind: u32,
    }

    impl WireCodec for B3dNodeHdr {
        const WIRE_SIZE: usize = 36;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                name: r.read_array::<32>()?,
                kind: r.read_u32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_bytes(&self.name);
            w.write_u32(self.kind);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct BitmapInfoHeader {
        pub bi_size: u32,
        pub bi_width: i32,
        pub bi_height: i32,
        pub bi_planes: u16,
        pub bi_bit_count: u16,
        pub bi_compression: u32,
        pub bi_size_image: u32,
        pub bi_x_pels_per_meter: i32,
        pub bi_y_pels_per_meter: i32,
        pub bi_clr_used: u32,
        pub bi_clr_important: u32,
    }

    impl WireCodec for BitmapInfoHeader {
        const WIRE_SIZE: usize = 40;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                bi_size: r.read_u32()?,
                bi_width: r.read_i32()?,
                bi_height: r.read_i32()?,
                bi_planes: r.read_u16()?,
                bi_bit_count: r.read_u16()?,
                bi_compression: r.read_u32()?,
                bi_size_image: r.read_u32()?,
                bi_x_pels_per_meter: r.read_i32()?,
                bi_y_pels_per_meter: r.read_i32()?,
                bi_clr_used: r.read_u32()?,
                bi_clr_important: r.read_u32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u32(self.bi_size);
            w.write_i32(self.bi_width);
            w.write_i32(self.bi_height);
            w.write_u16(self.bi_planes);
            w.write_u16(self.bi_bit_count);
            w.write_u32(self.bi_compression);
            w.write_u32(self.bi_size_image);
            w.write_i32(self.bi_x_pels_per_meter);
            w.write_i32(self.bi_y_pels_per_meter);
            w.write_u32(self.bi_clr_used);
            w.write_u32(self.bi_clr_important);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct WaveFormatEx {
        pub w_format_tag: u16,
        pub n_channels: u16,
        pub n_samples_per_sec: u32,
        pub n_avg_bytes_per_sec: u32,
        pub n_block_align: u16,
        pub w_bits_per_sample: u16,
        pub cb_size: u16,
    }

    impl WireCodec for WaveFormatEx {
        const WIRE_SIZE: usize = 18;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                w_format_tag: r.read_u16()?,
                n_channels: r.read_u16()?,
                n_samples_per_sec: r.read_u32()?,
                n_avg_bytes_per_sec: r.read_u32()?,
                n_block_align: r.read_u16()?,
                w_bits_per_sample: r.read_u16()?,
                cb_size: r.read_u16()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u16(self.w_format_tag);
            w.write_u16(self.n_channels);
            w.write_u32(self.n_samples_per_sec);
            w.write_u32(self.n_avg_bytes_per_sec);
            w.write_u16(self.n_block_align);
            w.write_u16(self.w_bits_per_sample);
            w.write_u16(self.cb_size);
        }
    }

    /// 10-byte packed flag chunk matching C++ `WireFlagChunk5d21e0` (`#pragma pack(2)`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct RecFlagChunk {
        pub tag: u16,
        pub flag8: i32,
        pub flag4: i32,
    }

    impl WireCodec for RecFlagChunk {
        const WIRE_SIZE: usize = 10;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                tag: r.read_u16()?,
                flag8: r.read_i32()?,
                flag4: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u16(self.tag);
            w.write_i32(self.flag8);
            w.write_i32(self.flag4);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct RecBlockHdr {
        pub tag: i32,
        pub size: i32,
    }

    impl WireCodec for RecBlockHdr {
        const WIRE_SIZE: usize = 8;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                tag: r.read_i32()?,
                size: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.tag);
            w.write_i32(self.size);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct RecTimeFrame {
        pub tag: i32,
        pub kind: i32,
        pub frame: i32,
        pub time_ms: i32,
        pub tail_size: i32,
    }

    impl WireCodec for RecTimeFrame {
        const WIRE_SIZE: usize = 20;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                tag: r.read_i32()?,
                kind: r.read_i32()?,
                frame: r.read_i32()?,
                time_ms: r.read_i32()?,
                tail_size: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.tag);
            w.write_i32(self.kind);
            w.write_i32(self.frame);
            w.write_i32(self.time_ms);
            w.write_i32(self.tail_size);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct FontInfoAt16 {
        pub char_count: u8,
        pub first_minus32: u8,
        pub pad: u8,
        pub cell_w: u8,
        pub cell_h: u8,
    }

    impl WireCodec for FontInfoAt16 {
        const WIRE_SIZE: usize = 5;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                char_count: r.read_u8()?,
                first_minus32: r.read_u8()?,
                pad: r.read_u8()?,
                cell_w: r.read_u8()?,
                cell_h: r.read_u8()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u8(self.char_count);
            w.write_u8(self.first_minus32);
            w.write_u8(self.pad);
            w.write_u8(self.cell_w);
            w.write_u8(self.cell_h);
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct MaskHeader {
        pub tag: [u8; 4],
        pub width: u16,
        pub height: u16,
        pub palette_or_pad: [u8; 768],
    }

    impl Default for MaskHeader {
        fn default() -> Self {
            Self {
                tag: [0; 4],
                width: 0,
                height: 0,
                palette_or_pad: [0; 768],
            }
        }
    }

    impl WireCodec for MaskHeader {
        const WIRE_SIZE: usize = 776;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                tag: r.read_array::<4>()?,
                width: r.read_u16()?,
                height: r.read_u16()?,
                palette_or_pad: r.read_array::<768>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_bytes(&self.tag);
            w.write_u16(self.width);
            w.write_u16(self.height);
            w.write_bytes(&self.palette_or_pad);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct TgaHeader {
        pub id_len: u8,
        pub cmap_type: u8,
        pub image_type: u8,
        pub cmap_first: u16,
        pub cmap_len: u16,
        pub cmap_bits: u8,
        pub x_origin: u16,
        pub y_origin: u16,
        pub width: u16,
        pub height: u16,
        pub bpp: u8,
        pub descriptor: u8,
    }

    impl WireCodec for TgaHeader {
        const WIRE_SIZE: usize = 18;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                id_len: r.read_u8()?,
                cmap_type: r.read_u8()?,
                image_type: r.read_u8()?,
                cmap_first: r.read_u16()?,
                cmap_len: r.read_u16()?,
                cmap_bits: r.read_u8()?,
                x_origin: r.read_u16()?,
                y_origin: r.read_u16()?,
                width: r.read_u16()?,
                height: r.read_u16()?,
                bpp: r.read_u8()?,
                descriptor: r.read_u8()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u8(self.id_len);
            w.write_u8(self.cmap_type);
            w.write_u8(self.image_type);
            w.write_u16(self.cmap_first);
            w.write_u16(self.cmap_len);
            w.write_u8(self.cmap_bits);
            w.write_u16(self.x_origin);
            w.write_u16(self.y_origin);
            w.write_u16(self.width);
            w.write_u16(self.height);
            w.write_u8(self.bpp);
            w.write_u8(self.descriptor);
        }
    }

    /// Typed view of `NetObjMsg::body` for message 904 (`obj_id`, `hide_flag`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct NetObjHideView {
        pub obj_id: u32,
        pub hide_flag: u8,
    }

    /// Typed view of `NetObjMsg::body` for object spawn messages (`name0`, `name24`, `name48`, `mat72`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct NetObjSpawnView {
        pub name0: [u8; 24],
        pub name24: [u8; 24],
        pub name48: [u8; 24],
        pub mat72: [f32; 12],
    }

    /// 164-byte network object message matching C++ `WireNetObjMsg` (`#pragma pack(1)`).
    ///
    /// Preserves the 130-byte union body and all three 6-byte trailing pads verbatim.
    #[derive(Debug, Clone, PartialEq)]
    pub struct NetObjMsg {
        pub body: [u8; 130],
        pub f130: f32,
        pub pad134: [u8; 6],
        pub u140: u32,
        pub pad144: [u8; 6],
        pub i150: i32,
        pub pad154: [u8; 6],
        pub u160: u32,
    }

    impl Default for NetObjMsg {
        fn default() -> Self {
            Self {
                body: [0; 130],
                f130: 0.0,
                pad134: [0; 6],
                u140: 0,
                pad144: [0; 6],
                i150: 0,
                pad154: [0; 6],
                u160: 0,
            }
        }
    }

    impl NetObjMsg {
        #[must_use]
        pub fn hide_view(&self) -> NetObjHideView {
            NetObjHideView {
                obj_id: u32::from_le_bytes([
                    self.body[0],
                    self.body[1],
                    self.body[2],
                    self.body[3],
                ]),
                hide_flag: self.body[4],
            }
        }

        pub fn set_hide_view(&mut self, view: NetObjHideView) {
            self.body[0..4].copy_from_slice(&view.obj_id.to_le_bytes());
            self.body[4] = view.hide_flag;
        }

        #[must_use]
        pub fn spawn_view(&self) -> NetObjSpawnView {
            let mut name0 = [0u8; 24];
            let mut name24 = [0u8; 24];
            let mut name48 = [0u8; 24];
            let mut mat72 = [0.0f32; 12];
            name0.copy_from_slice(&self.body[0..24]);
            name24.copy_from_slice(&self.body[24..48]);
            name48.copy_from_slice(&self.body[48..72]);
            for (i, slot) in mat72.iter_mut().enumerate() {
                let off = 72 + i * 4;
                *slot = f32::from_le_bytes([
                    self.body[off],
                    self.body[off + 1],
                    self.body[off + 2],
                    self.body[off + 3],
                ]);
            }
            NetObjSpawnView {
                name0,
                name24,
                name48,
                mat72,
            }
        }

        pub fn set_spawn_view(&mut self, view: &NetObjSpawnView) {
            self.body[0..24].copy_from_slice(&view.name0);
            self.body[24..48].copy_from_slice(&view.name24);
            self.body[48..72].copy_from_slice(&view.name48);
            for (i, &val) in view.mat72.iter().enumerate() {
                let off = 72 + i * 4;
                self.body[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    impl WireCodec for NetObjMsg {
        const WIRE_SIZE: usize = 164;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                body: r.read_array::<130>()?,
                f130: r.read_f32()?,
                pad134: r.read_array::<6>()?,
                u140: r.read_u32()?,
                pad144: r.read_array::<6>()?,
                i150: r.read_i32()?,
                pad154: r.read_array::<6>()?,
                u160: r.read_u32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_bytes(&self.body);
            w.write_f32(self.f130);
            w.write_bytes(&self.pad134);
            w.write_u32(self.u140);
            w.write_bytes(&self.pad144);
            w.write_i32(self.i150);
            w.write_bytes(&self.pad154);
            w.write_u32(self.u160);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct ChunkHdr {
        pub tag: [u8; 4],
        pub size: u32,
    }

    impl WireCodec for ChunkHdr {
        const WIRE_SIZE: usize = 8;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                tag: r.read_array::<4>()?,
                size: r.read_u32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_bytes(&self.tag);
            w.write_u32(self.size);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct DimsChunk {
        pub level: i32,
        pub height: i32,
        pub width: i32,
    }

    impl WireCodec for DimsChunk {
        const WIRE_SIZE: usize = 12;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                level: r.read_i32()?,
                height: r.read_i32()?,
                width: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.level);
            w.write_i32(self.height);
            w.write_i32(self.width);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct PlmLutHdr {
        pub a: i32,
        pub b: i32,
        pub reserved: i32,
    }

    impl WireCodec for PlmLutHdr {
        const WIRE_SIZE: usize = 12;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                a: r.read_i32()?,
                b: r.read_i32()?,
                reserved: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.a);
            w.write_i32(self.b);
            w.write_i32(self.reserved);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct FaceHeader {
        pub flags: u32,
        pub tex_scale_or_skip: f32,
        pub mat_or34: i32,
        pub aux_or32: i32,
        pub vert_count: i32,
    }

    impl WireCodec for FaceHeader {
        const WIRE_SIZE: usize = 20;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                flags: r.read_u32()?,
                tex_scale_or_skip: r.read_f32()?,
                mat_or34: r.read_i32()?,
                aux_or32: r.read_i32()?,
                vert_count: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u32(self.flags);
            w.write_f32(self.tex_scale_or_skip);
            w.write_i32(self.mat_or34);
            w.write_i32(self.aux_or32);
            w.write_i32(self.vert_count);
        }
    }
}

/// Wire formats mirroring `src/truck/truck_wire_formats.h` (14 wire structs;
/// in-memory pointer-bearing `VehicleResDescMem` is intentionally omitted).
pub mod truck {
    use super::{LeReader, LeWriter, WireCodec, WireError};

    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct SceneryCarRes156 {
        pub car_type_num: i32,
        pub sub_id: i32,
        pub flags8: i32,
        pub state12: i32,
        pub extra16: i32,
        pub vel: [f32; 3],
        pub ang_vel: [f32; 3],
        pub mat: [f32; 12],
        pub room_name: [u8; 32],
        pub model_name: [u8; 32],
    }

    impl WireCodec for SceneryCarRes156 {
        const WIRE_SIZE: usize = 156;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                car_type_num: r.read_i32()?,
                sub_id: r.read_i32()?,
                flags8: r.read_i32()?,
                state12: r.read_i32()?,
                extra16: r.read_i32()?,
                vel: r.read_f32_array::<3>()?,
                ang_vel: r.read_f32_array::<3>()?,
                mat: r.read_f32_array::<12>()?,
                room_name: r.read_array::<32>()?,
                model_name: r.read_array::<32>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.car_type_num);
            w.write_i32(self.sub_id);
            w.write_i32(self.flags8);
            w.write_i32(self.state12);
            w.write_i32(self.extra16);
            w.write_f32_array(&self.vel);
            w.write_f32_array(&self.ang_vel);
            w.write_f32_array(&self.mat);
            w.write_bytes(&self.room_name);
            w.write_bytes(&self.model_name);
        }
    }

    /// 160-byte placed object descriptor matching C++ `WirePlacedObjRes160`.
    ///
    /// Offset `+92` is stored as raw `param92: i32` so integer bit patterns
    /// matching signaling NaNs survive round-trips unmodified.
    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct PlacedObjRes160 {
        pub type_idx: i32,
        pub kind: i32,
        pub other_id: i32,
        pub field12: i32,
        pub field16: i32,
        pub vel: [f32; 3],
        pub ang_vel: [f32; 3],
        pub mat: [f32; 12],
        pub param92: i32,
        pub room_name: [u8; 32],
        pub obj_name: [u8; 32],
    }

    impl PlacedObjRes160 {
        #[must_use]
        #[inline]
        pub fn radius_or_speed(&self) -> f32 {
            f32::from_bits(self.param92 as u32)
        }

        #[inline]
        pub fn set_radius_or_speed(&mut self, value: f32) {
            self.param92 = value.to_bits() as i32;
        }
    }

    impl WireCodec for PlacedObjRes160 {
        const WIRE_SIZE: usize = 160;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                type_idx: r.read_i32()?,
                kind: r.read_i32()?,
                other_id: r.read_i32()?,
                field12: r.read_i32()?,
                field16: r.read_i32()?,
                vel: r.read_f32_array::<3>()?,
                ang_vel: r.read_f32_array::<3>()?,
                mat: r.read_f32_array::<12>()?,
                param92: r.read_i32()?,
                room_name: r.read_array::<32>()?,
                obj_name: r.read_array::<32>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.type_idx);
            w.write_i32(self.kind);
            w.write_i32(self.other_id);
            w.write_i32(self.field12);
            w.write_i32(self.field16);
            w.write_f32_array(&self.vel);
            w.write_f32_array(&self.ang_vel);
            w.write_f32_array(&self.mat);
            w.write_i32(self.param92);
            w.write_bytes(&self.room_name);
            w.write_bytes(&self.obj_name);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Pl1TimeStream {
        pub hour: f64,
        pub day_scaled: f64,
        pub weather_speed: f64,
    }

    impl WireCodec for Pl1TimeStream {
        const WIRE_SIZE: usize = 24;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                hour: r.read_f64()?,
                day_scaled: r.read_f64()?,
                weather_speed: r.read_f64()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_f64(self.hour);
            w.write_f64(self.day_scaled);
            w.write_f64(self.weather_speed);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct Pl1StateStreamV6 {
        pub count: i32,
        pub cab_flag: i32,
        pub cam_mode: i32,
        pub wipers_flag: i32,
        pub val3: i32,
        pub val4: i32,
        pub shell_mode: i32,
    }

    impl WireCodec for Pl1StateStreamV6 {
        const WIRE_SIZE: usize = 28;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                count: r.read_i32()?,
                cab_flag: r.read_i32()?,
                cam_mode: r.read_i32()?,
                wipers_flag: r.read_i32()?,
                val3: r.read_i32()?,
                val4: r.read_i32()?,
                shell_mode: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.count);
            w.write_i32(self.cab_flag);
            w.write_i32(self.cam_mode);
            w.write_i32(self.wipers_flag);
            w.write_i32(self.val3);
            w.write_i32(self.val4);
            w.write_i32(self.shell_mode);
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct CopterItemRes72 {
        pub id: i32,
        pub is_local_or_net: i32,
        pub pad8: [u8; 4],
        pub mod_name: [u8; 28],
        pub item_name: [u8; 32],
    }

    impl WireCodec for CopterItemRes72 {
        const WIRE_SIZE: usize = 72;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                id: r.read_i32()?,
                is_local_or_net: r.read_i32()?,
                pad8: r.read_array::<4>()?,
                mod_name: r.read_array::<28>()?,
                item_name: r.read_array::<32>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.id);
            w.write_i32(self.is_local_or_net);
            w.write_bytes(&self.pad8);
            w.write_bytes(&self.mod_name);
            w.write_bytes(&self.item_name);
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    pub struct CopterItemRes76 {
        pub id: i32,
        pub extra: i32,
        pub is_local_or_net: i32,
        pub mod_name: [u8; 32],
        pub item_name: [u8; 32],
    }

    impl WireCodec for CopterItemRes76 {
        const WIRE_SIZE: usize = 76;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                id: r.read_i32()?,
                extra: r.read_i32()?,
                is_local_or_net: r.read_i32()?,
                mod_name: r.read_array::<32>()?,
                item_name: r.read_array::<32>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.id);
            w.write_i32(self.extra);
            w.write_i32(self.is_local_or_net);
            w.write_bytes(&self.mod_name);
            w.write_bytes(&self.item_name);
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct CarSetup196 {
        pub progress_parts: [f32; 9],
        pub ramps: [f32; 4],
        pub extra_val13: f32,
        pub cab_settings: [f32; 35],
    }

    impl Default for CarSetup196 {
        fn default() -> Self {
            Self {
                progress_parts: [0.0; 9],
                ramps: [0.0; 4],
                extra_val13: 0.0,
                cab_settings: [0.0; 35],
            }
        }
    }

    impl WireCodec for CarSetup196 {
        const WIRE_SIZE: usize = 196;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                progress_parts: r.read_f32_array::<9>()?,
                ramps: r.read_f32_array::<4>()?,
                extra_val13: r.read_f32()?,
                cab_settings: r.read_f32_array::<35>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_f32_array(&self.progress_parts);
            w.write_f32_array(&self.ramps);
            w.write_f32(self.extra_val13);
            w.write_f32_array(&self.cab_settings);
        }
    }

    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct VehicleResDesc300 {
        pub type_and_variant: i32,
        pub slot_id: i32,
        pub field8: i32,
        pub net_mode: i32,
        pub room_name: [u8; 32],
        pub setup: CarSetup196,
        pub speed_or_param244: f32,
        pub mat: [f32; 12],
        pub reserved_player_tag: u32,
    }

    impl WireCodec for VehicleResDesc300 {
        const WIRE_SIZE: usize = 300;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                type_and_variant: r.read_i32()?,
                slot_id: r.read_i32()?,
                field8: r.read_i32()?,
                net_mode: r.read_i32()?,
                room_name: r.read_array::<32>()?,
                setup: CarSetup196::decode_from(r)?,
                speed_or_param244: r.read_f32()?,
                mat: r.read_f32_array::<12>()?,
                reserved_player_tag: r.read_u32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.type_and_variant);
            w.write_i32(self.slot_id);
            w.write_i32(self.field8);
            w.write_i32(self.net_mode);
            w.write_bytes(&self.room_name);
            self.setup.encode_to(w);
            w.write_f32(self.speed_or_param244);
            w.write_f32_array(&self.mat);
            w.write_u32(self.reserved_player_tag);
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct NamedStreamHdr256 {
        pub name: [u8; 256],
    }

    impl Default for NamedStreamHdr256 {
        fn default() -> Self {
            Self { name: [0; 256] }
        }
    }

    impl WireCodec for NamedStreamHdr256 {
        const WIRE_SIZE: usize = 256;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                name: r.read_array::<256>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_bytes(&self.name);
        }
    }

    /// Compact-keyboard alternate Win32 VK bindings for retail actions whose primary keys are
    /// missing or awkward on laptop, macOS, TKL/60%, and Android tablet keyboards:
    /// `(action_slot, expected_retail_primary_vk, compact_secondary_vk)`.
    // Deviation DEV-016: retail `ControlPreset_Default` leaves all `secondary_keys` unbound (`-1`).
    pub const COMPACT_ALT_BINDINGS: [(usize, u8, u8); 7] = [
        (4, 0x11, 0x10),  // Ctrl -> Shift (Pedal boost / clutch; avoids macOS Ctrl+Arrows)
        (24, 0x24, 0xDB), // Home -> `[` (Zoom in / FOV-)
        (25, 0x23, 0xDD), // End  -> `]` (Zoom out / FOV+)
        (26, 0x2E, b'Q'), // Del  -> `Q` (Camera look left)
        (27, 0x22, b'E'), // PgDn -> `E` (Camera look right)
        (33, 0x6B, 0xBB), // Num+ -> `=` (Buy / Load / Enter station)
        (34, 0x6D, 0xBD), // Num- -> `-` (Drop order / Unload)
    ];

    /// Default 47-slot secondary VK array populated with [`COMPACT_ALT_BINDINGS`].
    pub const DEFAULT_COMPACT_ALT_KEYS: [u8; 47] = {
        let mut alt = [0u8; 47];
        let mut i = 0;
        while i < COMPACT_ALT_BINDINGS.len() {
            let (slot, _, vk) = COMPACT_ALT_BINDINGS[i];
            alt[slot] = vk;
            i += 1;
        }
        alt
    };

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct KeyBindings376 {
        pub primary_keys: [i32; 47],
        pub secondary_keys: [i32; 47],
    }

    impl KeyBindings376 {
        /// Populates compact-keyboard secondary bindings in memory, preserving custom primary keys,
        /// joystick/shifter entries (`>= 259`), and avoiding any duplicate VK conflict across all
        /// 47 slots.
        ///
        /// Slot `4` (`Ctrl` -> `Shift`, not exposed in the retail `Controls` grid) is applied even
        /// when other slots already hold secondary keyboard VKs (upgrading existing 6-key `DEV-016`
        /// profiles); the remaining 6 `Controls`-editable slots are only populated when no
        /// keyboard secondary VK (`1..=255`) is already configured so user clears stick.
        // Deviation DEV-016: provides out-of-the-box compact keyboard alternates for legacy `.pl1`.
        pub fn apply_compact_alt_fallbacks(&mut self) {
            let apply_slot =
                |this: &mut Self, slot: usize, expected_primary: u8, compact_alt: u8| {
                    let alt_i32 = i32::from(compact_alt);
                    if this.primary_keys[slot] != i32::from(expected_primary)
                        || this.secondary_keys[slot] > 0
                    {
                        return;
                    }
                    let already_used = this
                        .primary_keys
                        .iter()
                        .chain(&this.secondary_keys)
                        .any(|&k| k == alt_i32);
                    if !already_used {
                        this.secondary_keys[slot] = alt_i32;
                    }
                };
            // Always upgrade slot 4 (pedal boost / clutch, not editable in `Controls`) unless
            // `Shift` is already bound elsewhere.
            let (boost_slot, boost_primary, boost_alt) = COMPACT_ALT_BINDINGS[0];
            debug_assert_eq!(boost_slot, 4);
            let had_custom_secondary = self.secondary_keys.iter().any(|&k| (1..=255).contains(&k));
            apply_slot(self, boost_slot, boost_primary, boost_alt);
            if had_custom_secondary {
                return;
            }
            for &(slot, expected_primary, compact_alt) in &COMPACT_ALT_BINDINGS[1..] {
                apply_slot(self, slot, expected_primary, compact_alt);
            }
        }
    }

    impl Default for KeyBindings376 {
        fn default() -> Self {
            Self {
                primary_keys: [0; 47],
                secondary_keys: [0; 47],
            }
        }
    }

    impl WireCodec for KeyBindings376 {
        const WIRE_SIZE: usize = 376;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                primary_keys: r.read_i32_array::<47>()?,
                secondary_keys: r.read_i32_array::<47>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32_array(&self.primary_keys);
            w.write_i32_array(&self.secondary_keys);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct Pl1Avatar8 {
        pub logo_idx: i32,
        pub photo_idx: i32,
    }

    impl WireCodec for Pl1Avatar8 {
        const WIRE_SIZE: usize = 8;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                logo_idx: r.read_i32()?,
                photo_idx: r.read_i32()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.logo_idx);
            w.write_i32(self.photo_idx);
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SaveThumbHdr100 {
        pub width: u8,
        pub height: u8,
        pub day: u8,
        pub month: u8,
        pub year_mod100: u8,
        pub hour: u8,
        pub minute: u8,
        pub second: u8,
        pub reserved: [u8; 92],
    }

    impl Default for SaveThumbHdr100 {
        fn default() -> Self {
            Self {
                width: 0,
                height: 0,
                day: 0,
                month: 0,
                year_mod100: 0,
                hour: 0,
                minute: 0,
                second: 0,
                reserved: [0; 92],
            }
        }
    }

    impl WireCodec for SaveThumbHdr100 {
        const WIRE_SIZE: usize = 100;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                width: r.read_u8()?,
                height: r.read_u8()?,
                day: r.read_u8()?,
                month: r.read_u8()?,
                year_mod100: r.read_u8()?,
                hour: r.read_u8()?,
                minute: r.read_u8()?,
                second: r.read_u8()?,
                reserved: r.read_array::<92>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u8(self.width);
            w.write_u8(self.height);
            w.write_u8(self.day);
            w.write_u8(self.month);
            w.write_u8(self.year_mod100);
            w.write_u8(self.hour);
            w.write_u8(self.minute);
            w.write_u8(self.second);
            w.write_bytes(&self.reserved);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VehCacheSectionHdr {
        pub ini_mtime: u32,
        pub car_record_size: i32,
        pub group_counts: [i32; 8],
    }

    impl WireCodec for VehCacheSectionHdr {
        const WIRE_SIZE: usize = 40;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                ini_mtime: r.read_u32()?,
                car_record_size: r.read_i32()?,
                group_counts: r.read_i32_array::<8>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_u32(self.ini_mtime);
            w.write_i32(self.car_record_size);
            w.write_i32_array(&self.group_counts);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct ObjTechSectionHdr {
        pub obj_record_size: i32,
        pub obj_groups: [i32; 8],
    }

    impl WireCodec for ObjTechSectionHdr {
        const WIRE_SIZE: usize = 36;
        fn decode_from(r: &mut LeReader<'_>) -> Result<Self, WireError> {
            Ok(Self {
                obj_record_size: r.read_i32()?,
                obj_groups: r.read_i32_array::<8>()?,
            })
        }
        fn encode_to(&self, w: &mut LeWriter) {
            w.write_i32(self.obj_record_size);
            w.write_i32_array(&self.obj_groups);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::engine::*;
    use super::truck::*;
    use super::*;
    use crate::cfbf::{CfbfStorage, OpenMode};
    use std::path::PathBuf;

    fn sentinel_bytes(len: usize, seed: u8) -> Vec<u8> {
        // Produces distinct non-symmetric bytes avoiding NaN signaling issues while testing bit patterns.
        (0..len)
            .map(|i| ((i.wrapping_mul(37)).wrapping_add((seed as usize) * 13) & 0x7F) as u8)
            .collect()
    }

    fn assert_roundtrip_and_bounds<T: WireCodec>(seed: u8) {
        let raw = sentinel_bytes(T::WIRE_SIZE, seed);
        let decoded = T::decode_exact(&raw).expect("exact decode must succeed");
        assert_eq!(decoded.to_bytes(), raw);
        // Truncated input must fail cleanly.
        assert!(matches!(
            T::decode_exact(&raw[..T::WIRE_SIZE - 1]),
            Err(WireError::UnexpectedEof { .. })
        ));
        // Trailing bytes must fail on decode_exact.
        let mut extra = raw.clone();
        extra.push(0xAA);
        assert!(matches!(
            T::decode_exact(&extra),
            Err(WireError::TrailingBytes { .. })
        ));
    }

    #[test]
    fn all_31_wire_codecs_roundtrip_and_check_bounds() {
        // Engine (17)
        assert_roundtrip_and_bounds::<Ints3Hdr>(1);
        assert_roundtrip_and_bounds::<Name32>(2);
        assert_roundtrip_and_bounds::<B3dTriFace>(3);
        assert_roundtrip_and_bounds::<B3dNodeHdr>(4);
        assert_roundtrip_and_bounds::<BitmapInfoHeader>(5);
        assert_roundtrip_and_bounds::<WaveFormatEx>(6);
        assert_roundtrip_and_bounds::<RecFlagChunk>(7);
        assert_roundtrip_and_bounds::<RecBlockHdr>(8);
        assert_roundtrip_and_bounds::<RecTimeFrame>(9);
        assert_roundtrip_and_bounds::<FontInfoAt16>(10);
        assert_roundtrip_and_bounds::<MaskHeader>(11);
        assert_roundtrip_and_bounds::<TgaHeader>(12);
        assert_roundtrip_and_bounds::<NetObjMsg>(13);
        assert_roundtrip_and_bounds::<ChunkHdr>(14);
        assert_roundtrip_and_bounds::<DimsChunk>(15);
        assert_roundtrip_and_bounds::<PlmLutHdr>(16);
        assert_roundtrip_and_bounds::<FaceHeader>(17);
        // Truck (14)
        assert_roundtrip_and_bounds::<SceneryCarRes156>(18);
        assert_roundtrip_and_bounds::<PlacedObjRes160>(19);
        assert_roundtrip_and_bounds::<Pl1TimeStream>(20);
        assert_roundtrip_and_bounds::<Pl1StateStreamV6>(21);
        assert_roundtrip_and_bounds::<CopterItemRes72>(22);
        assert_roundtrip_and_bounds::<CopterItemRes76>(23);
        assert_roundtrip_and_bounds::<CarSetup196>(24);
        assert_roundtrip_and_bounds::<VehicleResDesc300>(25);
        assert_roundtrip_and_bounds::<NamedStreamHdr256>(26);
        assert_roundtrip_and_bounds::<KeyBindings376>(27);
        assert_roundtrip_and_bounds::<Pl1Avatar8>(28);
        assert_roundtrip_and_bounds::<SaveThumbHdr100>(29);
        assert_roundtrip_and_bounds::<VehCacheSectionHdr>(30);
        assert_roundtrip_and_bounds::<ObjTechSectionHdr>(31);
    }

    #[test]
    fn field_byte_offsets_and_union_bit_exactness_verified() {
        // Verify specific non-trivial packed offsets to catch any swapped same-width fields.
        let bmp = BitmapInfoHeader {
            bi_size: 40,
            bi_width: 640,
            bi_height: -480,
            bi_planes: 1,
            bi_bit_count: 24,
            bi_compression: 0,
            bi_size_image: 921_600,
            bi_x_pels_per_meter: 2835,
            bi_y_pels_per_meter: 2836,
            bi_clr_used: 16,
            bi_clr_important: 8,
        };
        let b = bmp.to_bytes();
        assert_eq!(&b[0..4], &40u32.to_le_bytes());
        assert_eq!(&b[4..8], &640i32.to_le_bytes());
        assert_eq!(&b[8..12], &(-480i32).to_le_bytes());
        assert_eq!(&b[12..14], &1u16.to_le_bytes());
        assert_eq!(&b[14..16], &24u16.to_le_bytes());
        assert_eq!(&b[32..36], &16u32.to_le_bytes());
        assert_eq!(&b[36..40], &8u32.to_le_bytes());

        // WireFlagChunk5d21e0: #pragma pack(2) -> 2 + 4 + 4 = 10 bytes
        let fc = RecFlagChunk {
            tag: 0xFFFE,
            flag8: 0x1122_3344,
            flag4: -0x5566_7788,
        };
        let fcb = fc.to_bytes();
        assert_eq!(fcb.len(), 10);
        assert_eq!(&fcb[0..2], &0xFFFEu16.to_le_bytes());
        assert_eq!(&fcb[2..6], &0x1122_3344i32.to_le_bytes());
        assert_eq!(&fcb[6..10], &(-0x5566_7788i32).to_le_bytes());

        // WireTgaHeader: odd-offset u16s at +3 and +5
        let tga = TgaHeader {
            id_len: 1,
            cmap_type: 2,
            image_type: 3,
            cmap_first: 0x1234,
            cmap_len: 0x5678,
            cmap_bits: 24,
            x_origin: 10,
            y_origin: 20,
            width: 320,
            height: 240,
            bpp: 32,
            descriptor: 0x20,
        };
        let tb = tga.to_bytes();
        assert_eq!(&tb[3..5], &0x1234u16.to_le_bytes());
        assert_eq!(&tb[5..7], &0x5678u16.to_le_bytes());
        assert_eq!(&tb[12..14], &320u16.to_le_bytes());
        assert_eq!(&tb[14..16], &240u16.to_le_bytes());

        // WireNetObjMsg: exact offsets 130, 140, 150, 160 + lossless union views & pads
        let mut msg = NetObjMsg {
            f130: 12.5,
            pad134: [1, 2, 3, 4, 5, 6],
            u140: 0xDEAD_BEEF,
            pad144: [7, 8, 9, 10, 11, 12],
            i150: -42,
            pad154: [13, 14, 15, 16, 17, 18],
            u160: 0xCAFE_BABE,
            ..NetObjMsg::default()
        };
        msg.set_hide_view(NetObjHideView {
            obj_id: 904,
            hide_flag: 1,
        });
        let mb = msg.to_bytes();
        assert_eq!(mb.len(), 164);
        assert_eq!(&mb[0..4], &904u32.to_le_bytes());
        assert_eq!(mb[4], 1);
        assert_eq!(&mb[130..134], &12.5f32.to_le_bytes());
        assert_eq!(&mb[140..144], &0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(&mb[150..154], &(-42i32).to_le_bytes());
        assert_eq!(&mb[160..164], &0xCAFE_BABEu32.to_le_bytes());
        assert_eq!(NetObjMsg::decode_exact(&mb).unwrap(), msg);

        let mut sp_msg = NetObjMsg::default();
        let sp = NetObjSpawnView {
            name0: [b'A'; 24],
            name24: [b'B'; 24],
            name48: [b'C'; 24],
            mat72: [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        };
        sp_msg.set_spawn_view(&sp);
        assert_eq!(sp_msg.spawn_view(), sp);

        // PlacedObjRes160: signaling-NaN bit pattern at +92 survives bit-identically
        let mut obj = PlacedObjRes160::default();
        let snan_bits = 0x7F80_0001u32 as i32;
        obj.param92 = snan_bits;
        let ob = obj.to_bytes();
        assert_eq!(&ob[92..96], &snan_bits.to_le_bytes());
        let obj2 = PlacedObjRes160::decode_exact(&ob).unwrap();
        assert_eq!(obj2.param92, snan_bits);
        obj.set_radius_or_speed(42.25);
        assert_eq!(obj.radius_or_speed(), 42.25);

        // VehicleResDesc300: reservedPlayerTag at +296
        let veh = VehicleResDesc300 {
            type_and_variant: 7,
            slot_id: 2,
            reserved_player_tag: 0x1234_5678,
            ..VehicleResDesc300::default()
        };
        let vb = veh.to_bytes();
        assert_eq!(vb.len(), 300);
        assert_eq!(&vb[296..300], &0x1234_5678u32.to_le_bytes());

        // SaveThumbHdr100: exact byte positions for width, height, date/time
        let thumb = SaveThumbHdr100 {
            width: 72,
            height: 54,
            day: 26,
            month: 11,
            year_mod100: 26,
            hour: 18,
            minute: 45,
            second: 9,
            reserved: [0xEE; 92],
        };
        let thb = thumb.to_bytes();
        assert_eq!(&thb[0..8], &[72, 54, 26, 11, 26, 18, 45, 9]);
        assert_eq!(&thb[8..100], &[0xEE; 92]);
        assert_eq!(SaveThumbHdr100::decode_exact(&thb).unwrap(), thumb);
    }

    #[test]
    fn all_remaining_24_wire_structs_verify_exact_per_field_offsets() {
        // Engine remaining 13 structs + unchecked fields of BitmapInfoHeader/TgaHeader
        let bmp = BitmapInfoHeader {
            bi_size: 40,
            bi_width: 11,
            bi_height: -22,
            bi_planes: 1,
            bi_bit_count: 24,
            bi_compression: 33,
            bi_size_image: 44,
            bi_x_pels_per_meter: 55,
            bi_y_pels_per_meter: -66,
            bi_clr_used: 77,
            bi_clr_important: 88,
        }
        .to_bytes();
        assert_eq!(&bmp[16..20], &33u32.to_le_bytes());
        assert_eq!(&bmp[20..24], &44u32.to_le_bytes());
        assert_eq!(&bmp[24..28], &55i32.to_le_bytes());
        assert_eq!(&bmp[28..32], &(-66i32).to_le_bytes());

        let tga = TgaHeader {
            id_len: 1,
            cmap_type: 2,
            image_type: 3,
            cmap_first: 0x0405,
            cmap_len: 0x0607,
            cmap_bits: 8,
            x_origin: 0x090A,
            y_origin: 0x0B0C,
            width: 0x0D0E,
            height: 0x0F10,
            bpp: 17,
            descriptor: 18,
        }
        .to_bytes();
        assert_eq!(&tga[0..3], &[1, 2, 3]);
        assert_eq!(tga[7], 8);
        assert_eq!(&tga[8..10], &0x090Au16.to_le_bytes());
        assert_eq!(&tga[10..12], &0x0B0Cu16.to_le_bytes());
        assert_eq!(&tga[16..18], &[17, 18]);

        let i3 = Ints3Hdr {
            a: 1,
            b: -2,
            count: 3,
        }
        .to_bytes();
        assert_eq!(&i3[0..4], &1i32.to_le_bytes());
        assert_eq!(&i3[4..8], &(-2i32).to_le_bytes());
        assert_eq!(&i3[8..12], &3i32.to_le_bytes());

        let mut n32 = Name32::default();
        n32.s[0] = b'A';
        n32.s[31] = b'Z';
        let n32b = n32.to_bytes();
        assert_eq!((n32b[0], n32b[31]), (b'A', b'Z'));

        let tri = B3dTriFace {
            flags: 0x11,
            tex_scale: 2.5,
            mat_idx: 3,
            aux_idx: -4,
            vert_count: 5,
            vert_idx: [6, 7, 8],
        }
        .to_bytes();
        assert_eq!(&tri[0..4], &0x11u32.to_le_bytes());
        assert_eq!(&tri[4..8], &2.5f32.to_le_bytes());
        assert_eq!(&tri[8..12], &3i32.to_le_bytes());
        assert_eq!(&tri[12..16], &(-4i32).to_le_bytes());
        assert_eq!(&tri[16..20], &5i32.to_le_bytes());
        assert_eq!(&tri[20..24], &6i32.to_le_bytes());
        assert_eq!(&tri[24..28], &7i32.to_le_bytes());
        assert_eq!(&tri[28..32], &8i32.to_le_bytes());

        let mut bnh = B3dNodeHdr {
            name: [0; 32],
            kind: 444,
        };
        bnh.name[0] = b'N';
        let bnhb = bnh.to_bytes();
        assert_eq!(bnhb[0], b'N');
        assert_eq!(&bnhb[32..36], &444u32.to_le_bytes());

        let wav = WaveFormatEx {
            w_format_tag: 1,
            n_channels: 2,
            n_samples_per_sec: 44_100,
            n_avg_bytes_per_sec: 176_400,
            n_block_align: 4,
            w_bits_per_sample: 16,
            cb_size: 18,
        }
        .to_bytes();
        assert_eq!(&wav[0..2], &1u16.to_le_bytes());
        assert_eq!(&wav[2..4], &2u16.to_le_bytes());
        assert_eq!(&wav[4..8], &44_100u32.to_le_bytes());
        assert_eq!(&wav[8..12], &176_400u32.to_le_bytes());
        assert_eq!(&wav[12..14], &4u16.to_le_bytes());
        assert_eq!(&wav[14..16], &16u16.to_le_bytes());
        assert_eq!(&wav[16..18], &18u16.to_le_bytes());

        let rbh = RecBlockHdr { tag: 10, size: 200 }.to_bytes();
        assert_eq!(&rbh[0..4], &10i32.to_le_bytes());
        assert_eq!(&rbh[4..8], &200i32.to_le_bytes());

        let rtf = RecTimeFrame {
            tag: 1,
            kind: 2,
            frame: 3,
            time_ms: 4,
            tail_size: 5,
        }
        .to_bytes();
        assert_eq!(&rtf[0..4], &1i32.to_le_bytes());
        assert_eq!(&rtf[4..8], &2i32.to_le_bytes());
        assert_eq!(&rtf[8..12], &3i32.to_le_bytes());
        assert_eq!(&rtf[12..16], &4i32.to_le_bytes());
        assert_eq!(&rtf[16..20], &5i32.to_le_bytes());

        let fi = FontInfoAt16 {
            char_count: 96,
            first_minus32: 1,
            pad: 2,
            cell_w: 8,
            cell_h: 14,
        }
        .to_bytes();
        assert_eq!(fi, vec![96, 1, 2, 8, 14]);

        let mut mh = MaskHeader {
            tag: *b"MSK1",
            width: 128,
            height: 64,
            palette_or_pad: [0; 768],
        };
        mh.palette_or_pad[0] = 0x11;
        mh.palette_or_pad[767] = 0x22;
        let mhb = mh.to_bytes();
        assert_eq!(&mhb[0..4], b"MSK1");
        assert_eq!(&mhb[4..6], &128u16.to_le_bytes());
        assert_eq!(&mhb[6..8], &64u16.to_le_bytes());
        assert_eq!((mhb[8], mhb[775]), (0x11, 0x22));

        let ch = ChunkHdr {
            tag: *b"B3D\0",
            size: 0x1234_5678,
        }
        .to_bytes();
        assert_eq!(&ch[0..4], b"B3D\0");
        assert_eq!(&ch[4..8], &0x1234_5678u32.to_le_bytes());

        // DimsChunk: level (+0), height (+4) BEFORE width (+8)!
        let dc = DimsChunk {
            level: 1,
            height: 480,
            width: 640,
        }
        .to_bytes();
        assert_eq!(&dc[0..4], &1i32.to_le_bytes());
        assert_eq!(&dc[4..8], &480i32.to_le_bytes());
        assert_eq!(&dc[8..12], &640i32.to_le_bytes());

        let plm = PlmLutHdr {
            a: 11,
            b: 22,
            reserved: 33,
        }
        .to_bytes();
        assert_eq!(&plm[0..4], &11i32.to_le_bytes());
        assert_eq!(&plm[4..8], &22i32.to_le_bytes());
        assert_eq!(&plm[8..12], &33i32.to_le_bytes());

        let fh = FaceHeader {
            flags: 1,
            tex_scale_or_skip: 3.5,
            mat_or34: 34,
            aux_or32: 32,
            vert_count: 4,
        }
        .to_bytes();
        assert_eq!(&fh[0..4], &1u32.to_le_bytes());
        assert_eq!(&fh[4..8], &3.5f32.to_le_bytes());
        assert_eq!(&fh[8..12], &34i32.to_le_bytes());
        assert_eq!(&fh[12..16], &32i32.to_le_bytes());
        assert_eq!(&fh[16..20], &4i32.to_le_bytes());

        // Truck remaining 11 structs + unchecked fields of PlacedObjRes160 / VehicleResDesc300
        let sc = SceneryCarRes156 {
            car_type_num: 1,
            sub_id: 2,
            flags8: 3,
            state12: 4,
            extra16: 5,
            vel: [1.0, 2.0, 3.0],
            ang_vel: [4.0, 5.0, 6.0],
            mat: [
                10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0,
            ],
            room_name: [b'R'; 32],
            model_name: [b'M'; 32],
        }
        .to_bytes();
        assert_eq!(&sc[0..4], &1i32.to_le_bytes());
        assert_eq!(&sc[4..8], &2i32.to_le_bytes());
        assert_eq!(&sc[8..12], &3i32.to_le_bytes());
        assert_eq!(&sc[12..16], &4i32.to_le_bytes());
        assert_eq!(&sc[16..20], &5i32.to_le_bytes());
        assert_eq!(&sc[20..24], &1.0f32.to_le_bytes());
        assert_eq!(&sc[32..36], &4.0f32.to_le_bytes());
        assert_eq!(&sc[44..48], &10.0f32.to_le_bytes());
        assert_eq!(&sc[88..92], &21.0f32.to_le_bytes());
        assert_eq!((sc[92], sc[124]), (b'R', b'M'));

        let po = PlacedObjRes160 {
            type_idx: 11,
            kind: 12,
            other_id: 13,
            field12: 14,
            field16: 15,
            vel: [1.5, 2.5, 3.5],
            ang_vel: [4.5, 5.5, 6.5],
            mat: [1.0; 12],
            param92: 999,
            room_name: [b'A'; 32],
            obj_name: [b'B'; 32],
        }
        .to_bytes();
        assert_eq!(&po[0..4], &11i32.to_le_bytes());
        assert_eq!(&po[16..20], &15i32.to_le_bytes());
        assert_eq!(&po[20..24], &1.5f32.to_le_bytes());
        assert_eq!(&po[32..36], &4.5f32.to_le_bytes());
        assert_eq!(&po[92..96], &999i32.to_le_bytes());
        assert_eq!((po[96], po[128]), (b'A', b'B'));

        let ts = Pl1TimeStream {
            hour: 12.25,
            day_scaled: 34.5,
            weather_speed: 0.75,
        }
        .to_bytes();
        assert_eq!(&ts[0..8], &12.25f64.to_le_bytes());
        assert_eq!(&ts[8..16], &34.5f64.to_le_bytes());
        assert_eq!(&ts[16..24], &0.75f64.to_le_bytes());

        let sv6 = Pl1StateStreamV6 {
            count: 6,
            cab_flag: 1,
            cam_mode: 2,
            wipers_flag: 3,
            val3: 4,
            val4: 5,
            shell_mode: 7,
        }
        .to_bytes();
        for (idx, exp) in [6i32, 1, 2, 3, 4, 5, 7].iter().enumerate() {
            assert_eq!(&sv6[idx * 4..(idx + 1) * 4], &exp.to_le_bytes());
        }

        let c72 = CopterItemRes72 {
            id: 1,
            is_local_or_net: 2,
            pad8: [3, 4, 5, 6],
            mod_name: [b'D'; 28],
            item_name: [b'I'; 32],
        }
        .to_bytes();
        assert_eq!(&c72[0..4], &1i32.to_le_bytes());
        assert_eq!(&c72[4..8], &2i32.to_le_bytes());
        assert_eq!(&c72[8..12], &[3, 4, 5, 6]);
        assert_eq!((c72[12], c72[40]), (b'D', b'I'));

        let c76 = CopterItemRes76 {
            id: 10,
            extra: 20,
            is_local_or_net: 30,
            mod_name: [b'X'; 32],
            item_name: [b'Y'; 32],
        }
        .to_bytes();
        assert_eq!(&c76[0..4], &10i32.to_le_bytes());
        assert_eq!(&c76[4..8], &20i32.to_le_bytes());
        assert_eq!(&c76[8..12], &30i32.to_le_bytes());
        assert_eq!((c76[12], c76[44]), (b'X', b'Y'));

        let mut cs = CarSetup196::default();
        cs.progress_parts[0] = 1.0;
        cs.progress_parts[8] = 9.0;
        cs.ramps[0] = 10.0;
        cs.ramps[3] = 13.0;
        cs.extra_val13 = 14.0;
        cs.cab_settings[0] = 15.0;
        cs.cab_settings[34] = 49.0;
        let csb = cs.to_bytes();
        assert_eq!(&csb[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&csb[32..36], &9.0f32.to_le_bytes());
        assert_eq!(&csb[36..40], &10.0f32.to_le_bytes());
        assert_eq!(&csb[48..52], &13.0f32.to_le_bytes());
        assert_eq!(&csb[52..56], &14.0f32.to_le_bytes());
        assert_eq!(&csb[56..60], &15.0f32.to_le_bytes());
        assert_eq!(&csb[192..196], &49.0f32.to_le_bytes());

        let veh = VehicleResDesc300 {
            type_and_variant: 1,
            slot_id: 2,
            field8: 3,
            net_mode: 4,
            room_name: [b'V'; 32],
            setup: cs,
            speed_or_param244: 88.5,
            mat: [2.0; 12],
            reserved_player_tag: 0xAABB_CCDD,
        }
        .to_bytes();
        assert_eq!(&veh[0..4], &1i32.to_le_bytes());
        assert_eq!(&veh[4..8], &2i32.to_le_bytes());
        assert_eq!(&veh[8..12], &3i32.to_le_bytes());
        assert_eq!(&veh[12..16], &4i32.to_le_bytes());
        assert_eq!(veh[16], b'V');
        assert_eq!(&veh[48 + 52..48 + 56], &14.0f32.to_le_bytes());
        assert_eq!(&veh[244..248], &88.5f32.to_le_bytes());
        assert_eq!(&veh[248..252], &2.0f32.to_le_bytes());
        assert_eq!(&veh[296..300], &0xAABB_CCDDu32.to_le_bytes());

        let mut nsh = NamedStreamHdr256::default();
        nsh.name[0] = b'K';
        nsh.name[255] = b'Q';
        let nshb = nsh.to_bytes();
        assert_eq!((nshb[0], nshb[255]), (b'K', b'Q'));

        let mut kb = KeyBindings376::default();
        kb.primary_keys[0] = 0x26;
        kb.primary_keys[46] = 0x70;
        kb.secondary_keys[0] = 0x57;
        kb.secondary_keys[46] = 0x73;
        let kbb = kb.to_bytes();
        assert_eq!(&kbb[0..4], &0x26i32.to_le_bytes());
        assert_eq!(&kbb[184..188], &0x70i32.to_le_bytes());
        assert_eq!(&kbb[188..192], &0x57i32.to_le_bytes());
        assert_eq!(&kbb[372..376], &0x73i32.to_le_bytes());
    }

    #[test]
    fn key_bindings_compact_alt_fallbacks_preserve_retail_and_custom_state() {
        let mut legacy = KeyBindings376 {
            primary_keys: [-1; 47],
            secondary_keys: [-1; 47],
        };
        for (slot, expected_primary, _) in COMPACT_ALT_BINDINGS {
            legacy.primary_keys[slot] = i32::from(expected_primary);
        }
        // Retail joystick/shifter entry (`>= 259`) on an unrelated gear slot must survive.
        legacy.secondary_keys[8] = 264;
        legacy.apply_compact_alt_fallbacks();

        for (slot, expected_primary, compact_alt) in COMPACT_ALT_BINDINGS {
            assert_eq!(legacy.primary_keys[slot], i32::from(expected_primary));
            assert_eq!(legacy.secondary_keys[slot], i32::from(compact_alt));
            assert_eq!(DEFAULT_COMPACT_ALT_KEYS[slot], compact_alt);
        }
        assert_eq!(legacy.secondary_keys[8], 264);
        assert_eq!(legacy.to_bytes().len(), KeyBindings376::WIRE_SIZE);
        let decoded = KeyBindings376::decode_exact(&legacy.to_bytes()).unwrap();
        assert_eq!(decoded, legacy);

        // Existing keyboard secondary binding suppresses the 6 Controls-editable fallbacks,
        // while still upgrading non-Controls slot 4 (`Ctrl` -> `Shift`) unless `Shift` is used.
        let mut custom_sec = KeyBindings376 {
            primary_keys: [-1; 47],
            secondary_keys: [-1; 47],
        };
        for (slot, expected_primary, _) in COMPACT_ALT_BINDINGS {
            custom_sec.primary_keys[slot] = i32::from(expected_primary);
        }
        custom_sec.secondary_keys[0] = i32::from(b'W');
        custom_sec.apply_compact_alt_fallbacks();
        assert_eq!(custom_sec.secondary_keys[33], -1);
        assert_eq!(custom_sec.secondary_keys[0], i32::from(b'W'));
        assert_eq!(custom_sec.secondary_keys[4], 0x10);

        // Prior 6-key `DEV-016` profile upgrades slot 4 -> `Shift`, unless `Shift` is already used.
        let mut shift_taken = KeyBindings376 {
            primary_keys: [-1; 47],
            secondary_keys: [-1; 47],
        };
        for (slot, expected_primary, compact_alt) in COMPACT_ALT_BINDINGS {
            shift_taken.primary_keys[slot] = i32::from(expected_primary);
            if slot != 4 {
                shift_taken.secondary_keys[slot] = i32::from(compact_alt);
            }
        }
        shift_taken.secondary_keys[1] = 0x10;
        shift_taken.apply_compact_alt_fallbacks();
        assert_eq!(shift_taken.secondary_keys[4], -1);

        // Rebound primary (slot 33) and conflicting compact VK (`Q` bound on slot 1) are skipped.
        let mut partial = KeyBindings376 {
            primary_keys: [-1; 47],
            secondary_keys: [-1; 47],
        };
        for (slot, expected_primary, _) in COMPACT_ALT_BINDINGS {
            partial.primary_keys[slot] = i32::from(expected_primary);
        }
        partial.primary_keys[33] = i32::from(b'F');
        partial.primary_keys[1] = i32::from(b'Q');
        partial.secondary_keys[25] = 270; // joystick code on slot 25 must not be overwritten
        partial.apply_compact_alt_fallbacks();
        assert_eq!(partial.secondary_keys[33], -1);
        assert_eq!(partial.secondary_keys[26], -1);
        assert_eq!(partial.secondary_keys[25], 270);
        assert_eq!(partial.secondary_keys[24], 0xDB);
        assert_eq!(partial.secondary_keys[27], i32::from(b'E'));
        assert_eq!(partial.secondary_keys[34], 0xBD);
    }

    #[test]
    fn truck_avatar_and_cache_header_wire_layout() {
        let av = Pl1Avatar8 {
            logo_idx: 3,
            photo_idx: 9,
        }
        .to_bytes();
        assert_eq!(&av[0..4], &3i32.to_le_bytes());
        assert_eq!(&av[4..8], &9i32.to_le_bytes());

        let vc = VehCacheSectionHdr {
            ini_mtime: 0x3E38_ABCD,
            car_record_size: 1624,
            group_counts: [1, 2, 3, 4, 5, 6, 7, 8],
        }
        .to_bytes();
        assert_eq!(&vc[0..4], &0x3E38_ABCDu32.to_le_bytes());
        assert_eq!(&vc[4..8], &1624i32.to_le_bytes());
        assert_eq!(&vc[8..12], &1i32.to_le_bytes());
        assert_eq!(&vc[36..40], &8i32.to_le_bytes());

        let ot = ObjTechSectionHdr {
            obj_record_size: 456,
            obj_groups: [11, 12, 13, 14, 15, 16, 17, 18],
        }
        .to_bytes();
        assert_eq!(&ot[0..4], &456i32.to_le_bytes());
        assert_eq!(&ot[4..8], &11i32.to_le_bytes());
        assert_eq!(&ot[32..36], &18i32.to_le_bytes());
    }

    #[test]
    fn retail_driver_pl1_streams_decode_and_roundtrip_via_wire_codecs() {
        // Build a synthetic CFBF profile matching the exact binary stream layout so this test
        // always runs in CI, and optionally also verify a local retail profile via OPENKOR_GAME_DIR.
        let synthetic = {
            let root = CfbfStorage::new_in_memory();
            let avatar = Pl1Avatar8 {
                logo_idx: 2,
                photo_idx: 5,
            };
            root.create_stream("settings")
                .unwrap()
                .write(&avatar.to_bytes())
                .unwrap();

            let mut dev_writer =
                LeWriter::with_capacity(NamedStreamHdr256::WIRE_SIZE + KeyBindings376::WIRE_SIZE);
            let mut hdr = NamedStreamHdr256::default();
            hdr.name[..8].copy_from_slice(b"Keyboard");
            hdr.encode_to(&mut dev_writer);
            KeyBindings376::default().encode_to(&mut dev_writer);
            root.create_stream("$dev_000")
                .unwrap()
                .write(dev_writer.as_slice())
                .unwrap();

            let games = root.create_sub("listofgames").unwrap();
            let sv = games.create_sub("QSAVE").unwrap();
            let env = Pl1TimeStream {
                hour: 12.5,
                day_scaled: 2.0,
                weather_speed: 1.0,
            };
            sv.create_stream("env")
                .unwrap()
                .write(&env.to_bytes())
                .unwrap();
            let stat = Pl1StateStreamV6 {
                count: 6,
                ..Pl1StateStreamV6::default()
            };
            sv.create_stream("stat")
                .unwrap()
                .write(&stat.to_bytes())
                .unwrap();
            let mut cont = SaveThumbHdr100 {
                width: 72,
                height: 54,
                ..SaveThumbHdr100::default()
            }
            .to_bytes();
            cont.resize(100 + 72 * 54, 0x33);
            sv.create_stream("cont").unwrap().write(&cont).unwrap();
            root.to_bytes().unwrap()
        };

        let mut samples = vec![synthetic];
        if let Some(game_dir) = std::env::var_os("OPENKOR_GAME_DIR") {
            let candidate = PathBuf::from(game_dir).join("DRIVER.pl1");
            if let Ok(retail_bytes) = std::fs::read(&candidate) {
                samples.push(retail_bytes);
            }
        }

        for bytes in samples {
            let root = CfbfStorage::from_bytes(&bytes, OpenMode::Read).unwrap();

            // Root `settings` starts with Pl1Avatar8 (8 bytes)
            let settings = root.read_stream_all("settings").unwrap();
            let mut sr = LeReader::new(&settings);
            let avatar = Pl1Avatar8::decode_from(&mut sr).unwrap();
            assert_eq!(avatar.to_bytes(), &settings[..8]);

            // Root `$dev_000` (if present) is 632B = NamedStreamHdr256 + KeyBindings376
            if let Ok(dev0) = root.read_stream_all("$dev_000") {
                assert_eq!(
                    dev0.len(),
                    NamedStreamHdr256::WIRE_SIZE + KeyBindings376::WIRE_SIZE
                );
                let mut dr = LeReader::new(&dev0);
                let hdr = NamedStreamHdr256::decode_from(&mut dr).unwrap();
                let keys = KeyBindings376::decode_from(&mut dr).unwrap();
                assert!(dr.is_empty());
                let mut dw = LeWriter::with_capacity(dev0.len());
                hdr.encode_to(&mut dw);
                keys.encode_to(&mut dw);
                assert_eq!(dw.into_vec(), dev0);
            }

            let games = root.open_sub("listofgames", OpenMode::Read).unwrap();
            let entries = games.list_entries().unwrap();
            assert!(!entries.is_empty());
            for entry in entries.iter().filter(|e| e.is_storage) {
                let sv = games
                    .open_sub_cp1251(&entry.name_cp1251, OpenMode::Read)
                    .unwrap();

                let env = sv.read_stream_all("env").unwrap();
                let ts = Pl1TimeStream::decode_exact(&env).unwrap();
                assert!(ts.hour.is_finite() && (0.0..=24.0).contains(&ts.hour));
                assert_eq!(ts.to_bytes(), env);

                let stat = sv.read_stream_all("stat").unwrap();
                if stat.len() == Pl1StateStreamV6::WIRE_SIZE {
                    let st6 = Pl1StateStreamV6::decode_exact(&stat).unwrap();
                    assert_eq!(st6.count, 6);
                    assert_eq!(st6.to_bytes(), stat);
                }

                if let Ok(cont) = sv.read_stream_all("cont") {
                    let mut cr = LeReader::new(&cont);
                    let thumb = SaveThumbHdr100::decode_from(&mut cr).unwrap();
                    assert_eq!(thumb.width, 72);
                    assert_eq!(thumb.height, 54);
                    assert_eq!(cr.remaining(), 72 * 54);
                    assert_eq!(thumb.to_bytes(), &cont[..100]);
                }
            }
        }
    }
}
