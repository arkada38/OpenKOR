//! Pure-Rust framed `.tr` replay stream & `.mvp` CFBF thumbnail codec (Stage `4d-3`).
//!
//! Uses the retail `.tr` record envelope (`RecBlockHdr` + payload + trailing `i32` size,
//! `TAG_START = 0xFFFFF000`, `TAG_TIME = -16` [`RecTimeFrame`], `TAG_STREAM = -1`,
//! `TAG_EOF = 0xFFFFFF00` from `src/engine/media.cpp:677-702`) and writes `.mvp` CFBF
//! `"cont"` thumbnails matching `openkor_ui::menus::list_replays`.

use std::sync::Arc;

use openkor_formats::cfbf::{CfbfStorage, OpenMode};
use openkor_formats::wire::engine::{RecBlockHdr, RecTimeFrame};
use openkor_formats::wire::truck::SaveThumbHdr100;
use openkor_formats::wire::{LeReader, LeWriter, WireCodec};
use openkor_vfs::Vfs;

/// Retail `.tr` stream tags (`src/engine/media.cpp:677-702`).
pub const TR_TAG_START: i32 = 0xFFFF_F000u32 as i32;
pub const TR_TAG_TIME: i32 = -16;
pub const TR_TAG_STREAM: i32 = -1;
pub const TR_TAG_EOF: i32 = 0xFFFF_FF00u32 as i32;

const REPLAY_HDR_MAGIC: [u8; 4] = *b"HT2R";
const REPLAY_HDR_VERSION: u16 = 1;
const MAX_REPLAY_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_REPLAY_FRAMES: usize = 360_000; // >100 minutes at 60 Hz

/// Errors returned while decoding or storing `.tr` / `.mvp` replays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrReplayError {
    Io(String),
    CorruptHeader(&'static str),
    CorruptRecord(&'static str),
    UnsupportedVersion(u16),
    EmptyReplay,
}

impl std::fmt::Display for TrReplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "replay I/O error: {e}"),
            Self::CorruptHeader(m) => write!(f, "corrupt .tr replay header: {m}"),
            Self::CorruptRecord(m) => write!(f, "corrupt .tr replay record: {m}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .tr replay version: {v}"),
            Self::EmptyReplay => write!(f, "replay contains no frames"),
        }
    }
}

impl std::error::Error for TrReplayError {}

/// Initial world/session metadata stored inside the `.tr` `TR_TAG_START` header block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrReplayHeader {
    pub driver_name: String,
    pub difficulty: u8,
    pub start_hour: u8,
    pub weather_mode: u8,
    pub traffic_mode: u8,
    pub auto_gearbox: bool,
    pub fixed_dt_us: u32,
}

impl Default for TrReplayHeader {
    fn default() -> Self {
        Self {
            driver_name: "Driver".to_owned(),
            difficulty: 0,
            start_hour: 12,
            weather_mode: 0,
            traffic_mode: 1,
            auto_gearbox: true,
            fixed_dt_us: 16_667,
        }
    }
}

/// One recorded 60 Hz simulation frame inside a `.tr` replay.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TrReplayFrame {
    pub frame_index: i32,
    pub time_ms: i32,
    pub steer_axis: f32,
    pub gas_axis: f32,
    pub brake_axis: f32,
    pub split_pedals: bool,
    /// Pressed retail actions bitmask (`bit i` = retail action `i`, `0..47`).
    pub action_bits: u64,
    /// Discrete edge flags (`bit0` = headlights, `bit1` = high-beam, `bit2` = hitch,
    /// `bit3` = wipers, `bit4` = camera toggle).
    pub edge_bits: u16,
}

/// Complete decoded or in-memory `.tr` replay.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TrReplay {
    pub header: TrReplayHeader,
    pub frames: Vec<TrReplayFrame>,
}

fn write_framed_block(w: &mut LeWriter, tag: i32, payload: &[u8]) {
    let size = payload.len() as i32;
    RecBlockHdr { tag, size }.encode_to(w);
    w.write_bytes(payload);
    w.write_i32(size);
}

impl TrReplay {
    /// Encodes this replay into the retail `.tr` framed container format.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(128 + self.frames.len() * 56);

        // 1. `TR_TAG_START` header block.
        let mut hdr = LeWriter::with_capacity(64);
        hdr.write_bytes(&REPLAY_HDR_MAGIC);
        hdr.write_u16(REPLAY_HDR_VERSION);
        let name_bytes = self.header.driver_name.as_bytes();
        let name_len = name_bytes.len().min(64) as u16;
        hdr.write_u16(name_len);
        hdr.write_bytes(&name_bytes[..usize::from(name_len)]);
        hdr.write_u8(self.header.difficulty);
        hdr.write_u8(self.header.start_hour);
        hdr.write_u8(self.header.weather_mode);
        hdr.write_u8(self.header.traffic_mode);
        hdr.write_u8(u8::from(self.header.auto_gearbox));
        hdr.write_u8(0);
        hdr.write_u32(self.header.fixed_dt_us);
        write_framed_block(&mut w, TR_TAG_START, hdr.as_slice());

        // 2. Per-frame `RecTimeFrame` (`TR_TAG_TIME`) + `TR_TAG_STREAM` payload.
        for f in &self.frames {
            RecTimeFrame {
                tag: TR_TAG_TIME,
                kind: 0,
                frame: f.frame_index,
                time_ms: f.time_ms,
                tail_size: 12,
            }
            .encode_to(&mut w);

            let mut pkt = LeWriter::with_capacity(24);
            pkt.write_f32(f.steer_axis);
            pkt.write_f32(f.gas_axis);
            pkt.write_f32(f.brake_axis);
            pkt.write_u8(u8::from(f.split_pedals));
            pkt.write_u8(0);
            pkt.write_u16(f.edge_bits);
            pkt.write_u64(f.action_bits);
            write_framed_block(&mut w, TR_TAG_STREAM, pkt.as_slice());
        }

        // 3. `TR_TAG_EOF` marker carrying total frame count.
        let mut eof = LeWriter::with_capacity(4);
        eof.write_i32(self.frames.len() as i32);
        write_framed_block(&mut w, TR_TAG_EOF, eof.as_slice());

        w.into_vec()
    }

    /// Decodes a framed `.tr` replay byte stream with strict bounds validation.
    pub fn decode(bytes: &[u8]) -> Result<Self, TrReplayError> {
        if bytes.is_empty() || bytes.len() > MAX_REPLAY_BYTES {
            return Err(TrReplayError::CorruptHeader("invalid replay byte length"));
        }
        let mut r = LeReader::new(bytes);
        let mut header = TrReplayHeader::default();
        let mut saw_header = false;
        let mut frames = Vec::new();
        let mut last_time: Option<(i32, i32)> = None;

        while r.remaining() >= 4 {
            let tag = r
                .read_i32()
                .map_err(|_| TrReplayError::CorruptRecord("truncated tag"))?;
            if tag == TR_TAG_TIME {
                let _kind = r
                    .read_i32()
                    .map_err(|_| TrReplayError::CorruptRecord("truncated time kind"))?;
                let frame = r
                    .read_i32()
                    .map_err(|_| TrReplayError::CorruptRecord("truncated time frame"))?;
                let time_ms = r
                    .read_i32()
                    .map_err(|_| TrReplayError::CorruptRecord("truncated time_ms"))?;
                let _tail = r
                    .read_i32()
                    .map_err(|_| TrReplayError::CorruptRecord("truncated time tail"))?;
                last_time = Some((frame, time_ms));
                continue;
            }
            let size_raw = r
                .read_i32()
                .map_err(|_| TrReplayError::CorruptRecord("truncated block size"))?;
            if size_raw < 0 {
                return Err(TrReplayError::CorruptRecord("negative block size"));
            }
            let size = size_raw as usize;
            if size > r.remaining().saturating_sub(4) {
                return Err(TrReplayError::CorruptRecord("block exceeds input"));
            }
            let payload = r
                .read_bytes(size)
                .map_err(|_| TrReplayError::CorruptRecord("truncated block payload"))?;
            let tail_size = r
                .read_i32()
                .map_err(|_| TrReplayError::CorruptRecord("truncated block tail"))?;
            if tail_size != size_raw {
                return Err(TrReplayError::CorruptRecord("mismatched block tail size"));
            }

            match tag {
                TR_TAG_START => {
                    if payload.len() >= 18 && payload[..4] == REPLAY_HDR_MAGIC {
                        let mut hr = LeReader::new(payload);
                        let _ = hr.read_bytes(4);
                        let ver = hr
                            .read_u16()
                            .map_err(|_| TrReplayError::CorruptHeader("version"))?;
                        if ver != REPLAY_HDR_VERSION {
                            return Err(TrReplayError::UnsupportedVersion(ver));
                        }
                        let name_len = usize::from(
                            hr.read_u16()
                                .map_err(|_| TrReplayError::CorruptHeader("name_len"))?,
                        );
                        if name_len > 64 || hr.remaining() < name_len + 10 {
                            return Err(TrReplayError::CorruptHeader("driver name truncated"));
                        }
                        let name_raw = hr
                            .read_bytes(name_len)
                            .map_err(|_| TrReplayError::CorruptHeader("driver name"))?;
                        let driver_name = String::from_utf8_lossy(name_raw).into_owned();
                        let difficulty = hr
                            .read_u8()
                            .map_err(|_| TrReplayError::CorruptHeader("difficulty"))?;
                        let start_hour = hr
                            .read_u8()
                            .map_err(|_| TrReplayError::CorruptHeader("start_hour"))?;
                        let weather_mode = hr
                            .read_u8()
                            .map_err(|_| TrReplayError::CorruptHeader("weather_mode"))?;
                        let traffic_mode = hr
                            .read_u8()
                            .map_err(|_| TrReplayError::CorruptHeader("traffic_mode"))?;
                        let auto_gearbox = hr
                            .read_u8()
                            .map_err(|_| TrReplayError::CorruptHeader("auto_gearbox"))?
                            != 0;
                        let _pad = hr
                            .read_u8()
                            .map_err(|_| TrReplayError::CorruptHeader("pad"))?;
                        let fixed_dt_us = hr
                            .read_u32()
                            .map_err(|_| TrReplayError::CorruptHeader("fixed_dt_us"))?
                            .clamp(1_000, 100_000);
                        header = TrReplayHeader {
                            driver_name,
                            difficulty,
                            start_hour,
                            weather_mode,
                            traffic_mode,
                            auto_gearbox,
                            fixed_dt_us,
                        };
                        saw_header = true;
                    } else {
                        // Retail legacy `.tr` start header: preserve default start options so
                        // frame playback can still inspect/step cleanly without panicking.
                        saw_header = true;
                    }
                }
                TR_TAG_STREAM => {
                    if payload.len() == 24 && frames.len() < MAX_REPLAY_FRAMES {
                        let mut pr = LeReader::new(payload);
                        let steer_axis = pr.read_f32().unwrap_or(0.0);
                        let gas_axis = pr.read_f32().unwrap_or(0.0);
                        let brake_axis = pr.read_f32().unwrap_or(0.0);
                        let split_pedals = pr.read_u8().unwrap_or(0) != 0;
                        let _pad = pr.read_u8().unwrap_or(0);
                        let edge_bits = pr.read_u16().unwrap_or(0);
                        let action_bits = pr.read_u64().unwrap_or(0);
                        let (frame_index, time_ms) = last_time.unwrap_or((
                            frames.len() as i32,
                            ((frames.len() as u64) * u64::from(header.fixed_dt_us) / 1_000) as i32,
                        ));
                        frames.push(TrReplayFrame {
                            frame_index,
                            time_ms,
                            steer_axis: if steer_axis.is_finite() {
                                steer_axis.clamp(-1.0, 1.0)
                            } else {
                                0.0
                            },
                            gas_axis: if gas_axis.is_finite() {
                                gas_axis.clamp(-1.0, 1.0)
                            } else {
                                0.0
                            },
                            brake_axis: if brake_axis.is_finite() {
                                brake_axis.clamp(-1.0, 1.0)
                            } else {
                                0.0
                            },
                            split_pedals,
                            action_bits,
                            edge_bits,
                        });
                    }
                }
                TR_TAG_EOF => break,
                _ => {}
            }
        }

        if !saw_header {
            return Err(TrReplayError::CorruptHeader("missing start block"));
        }
        if frames.is_empty() {
            return Err(TrReplayError::EmptyReplay);
        }
        Ok(Self { header, frames })
    }

    /// Saves `<name>.tr` and an accompanying `<name>.mvp` CFBF thumbnail via `Vfs`.
    pub fn save_to_vfs(
        &self,
        vfs: &Arc<dyn Vfs>,
        replay_name: &str,
        thumb_indexed_72x54: Option<&[u8]>,
    ) -> Result<(), TrReplayError> {
        let clean = sanitize_replay_name(replay_name);
        let tr_path = format!("{clean}.tr");
        vfs.write_atomic(&tr_path, &self.encode())
            .map_err(|e| TrReplayError::Io(e.to_string()))?;

        // Write `<name>.mvp` CFBF container with `"cont"` `SaveThumbHdr100` + `72x54` pixels so
        // `openkor_ui::menus::list_replays` displays both timestamp and preview thumbnail.
        let mut cont = LeWriter::with_capacity(SaveThumbHdr100::WIRE_SIZE + 72 * 54);
        let hdr = SaveThumbHdr100 {
            width: 72,
            height: 54,
            day: 1,
            month: 1,
            hour: self.header.start_hour % 24,
            minute: ((self.frames.len() / 3600) % 60) as u8,
            ..SaveThumbHdr100::default()
        };
        hdr.encode_to(&mut cont);
        if let Some(pix) = thumb_indexed_72x54
            && pix.len() == 72 * 54
        {
            cont.write_bytes(pix);
        } else {
            cont.write_bytes(&[0u8; 72 * 54]);
        }

        let mvp_path = format!("{clean}.mvp");
        let stg = CfbfStorage::create(Arc::clone(vfs), &mvp_path)
            .map_err(|e| TrReplayError::Io(e.to_string()))?;
        let mut stm = stg
            .create_stream("cont")
            .map_err(|e| TrReplayError::Io(e.to_string()))?;
        let written = stm
            .write(cont.as_slice())
            .map_err(|e| TrReplayError::Io(e.to_string()))?;
        if written != cont.as_slice().len() {
            return Err(TrReplayError::Io(
                "short write to .mvp cont stream".to_owned(),
            ));
        }
        stg.commit().map_err(|e| TrReplayError::Io(e.to_string()))?;
        Ok(())
    }

    /// Loads `<name>.tr` via `Vfs`.
    pub fn load_from_vfs(vfs: &dyn Vfs, replay_name: &str) -> Result<Self, TrReplayError> {
        let clean = sanitize_replay_name(replay_name);
        let tr_path = format!("{clean}.tr");
        let bytes = vfs
            .read(&tr_path)
            .map_err(|e| TrReplayError::Io(e.to_string()))?;
        Self::decode(&bytes)
    }

    /// Reads the raw `"cont"` stream from `<name>.mvp` (helper for round-trip tests).
    pub fn read_mvp_cont(vfs: &dyn Vfs, replay_name: &str) -> Result<Vec<u8>, TrReplayError> {
        let clean = sanitize_replay_name(replay_name);
        let raw = vfs
            .read(&format!("{clean}.mvp"))
            .map_err(|e| TrReplayError::Io(e.to_string()))?;
        let stg = CfbfStorage::from_bytes(&raw, OpenMode::Read)
            .map_err(|e| TrReplayError::Io(e.to_string()))?;
        stg.read_stream_all("cont")
            .map_err(|e| TrReplayError::Io(e.to_string()))
    }
}

/// Sanitizes a user-provided replay filename stem (strips path separators and `.tr`/`.mvp` suffix).
#[must_use]
pub fn sanitize_replay_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_suffix(".tr")
        .or_else(|| trimmed.strip_suffix(".TR"))
        .or_else(|| trimmed.strip_suffix(".mvp"))
        .or_else(|| trimmed.strip_suffix(".MVP"))
        .unwrap_or(trimmed);
    let clean: String = stripped
        .chars()
        .filter(|&c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ' '))
        .take(32)
        .collect();
    if clean.trim().is_empty() {
        "film_001".to_owned()
    } else {
        clean.trim().to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn tr_replay_and_mvp_roundtrip_via_vfs() {
        let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
        let replay = TrReplay {
            header: TrReplayHeader {
                driver_name: "Ivan".to_owned(),
                difficulty: 1,
                start_hour: 9,
                weather_mode: 2,
                traffic_mode: 1,
                auto_gearbox: true,
                fixed_dt_us: 16_667,
            },
            frames: vec![
                TrReplayFrame {
                    frame_index: 0,
                    time_ms: 0,
                    steer_axis: -0.25,
                    gas_axis: 0.8,
                    brake_axis: 0.0,
                    split_pedals: false,
                    action_bits: 0x01,
                    edge_bits: 0x05,
                },
                TrReplayFrame {
                    frame_index: 1,
                    time_ms: 17,
                    steer_axis: 0.5,
                    gas_axis: 0.0,
                    brake_axis: 0.4,
                    split_pedals: true,
                    action_bits: 0x08,
                    edge_bits: 0x00,
                },
            ],
        };
        let thumb = vec![42u8; 72 * 54];
        replay.save_to_vfs(&vfs, "demo_run", Some(&thumb)).unwrap();

        let loaded = TrReplay::load_from_vfs(vfs.as_ref(), "demo_run").unwrap();
        assert_eq!(loaded, replay);

        let cont = TrReplay::read_mvp_cont(vfs.as_ref(), "demo_run").unwrap();
        assert_eq!(cont.len(), SaveThumbHdr100::WIRE_SIZE + 72 * 54);
        assert_eq!(&cont[SaveThumbHdr100::WIRE_SIZE..], thumb.as_slice());
    }

    #[test]
    fn tr_replay_rejects_corrupt_or_empty_inputs() {
        assert!(matches!(
            TrReplay::decode(&[]),
            Err(TrReplayError::CorruptHeader(_))
        ));
        let empty = TrReplay {
            header: TrReplayHeader::default(),
            frames: Vec::new(),
        };
        assert!(matches!(
            TrReplay::decode(&empty.encode()),
            Err(TrReplayError::EmptyReplay)
        ));
        let mut bad_tail = empty.encode();
        let last = bad_tail.len() - 1;
        bad_tail[last] ^= 0xFF;
        assert!(matches!(
            TrReplay::decode(&bad_tail),
            Err(TrReplayError::CorruptRecord(_))
        ));
    }
}
