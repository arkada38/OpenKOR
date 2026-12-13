//! Pure-Rust streaming RIFF AVI 1.0 demuxer (`hdrl`, `movi`, `idx1` + `LIST rec` fallback).

use std::io::{BufReader, Read, Seek, SeekFrom};

use openkor_vfs::{Vfs, VfsReadSeek};

use super::{VideoCodec, VideoError};

const MAX_DIMENSION: u32 = 4096;
const MAX_STREAMS: usize = 16;
const MAX_INDEX_ENTRIES: usize = 1_000_000;
const MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const MAX_STRF_BYTES: usize = 65_536;
const MAX_MOVI_LIST_DEPTH: usize = 8;
const BUF_READER_CAPACITY: usize = 64 * 1024;

/// A single indexed data chunk inside an AVI stream (`offset` points past the 8-byte chunk header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AviChunk {
    pub offset: u64,
    pub size: u32,
    pub flags: u32,
}

/// Video stream metadata parsed from `avih`, `strh`, and `BITMAPINFOHEADER`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AviVideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub fourcc: [u8; 4],
    pub codec: Option<VideoCodec>,
    pub frame_count: usize,
}

/// Audio stream metadata parsed from `WAVEFORMATEX` (`strf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AviAudioInfo {
    pub format_tag: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub avg_bytes_per_sec: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    pub total_bytes: u64,
    pub chunk_count: usize,
}

impl AviAudioInfo {
    /// Returns `true` when the stream is valid uncompressed PCM (`WAVE_FORMAT_PCM = 1`).
    #[must_use]
    pub const fn is_valid_pcm(&self) -> bool {
        self.format_tag == 1
            && self.channels > 0
            && self.sample_rate > 0
            && self.block_align > 0
            && self.avg_bytes_per_sec >= self.block_align as u32
            && (self.bits_per_sample == 8 || self.bits_per_sample == 16)
    }
}

#[derive(Debug, Clone, Default)]
struct RawStream {
    stream_type: [u8; 4],
    handler: [u8; 4],
    scale: u32,
    rate: u32,
    format: Vec<u8>,
    chunks: Vec<AviChunk>,
}

/// Streaming RIFF AVI 1.0 demuxer operating over any `Read + Seek` backend.
pub struct AviDemuxer<R: Read + Seek> {
    reader: BufReader<R>,
    file_size: u64,
    video_info: AviVideoInfo,
    video_chunks: Vec<AviChunk>,
    audio_info: Option<AviAudioInfo>,
    audio_chunks: Vec<AviChunk>,
}

impl AviDemuxer<Box<dyn VfsReadSeek>> {
    /// Opens a retail `.avi` or `.bne` file via [`Vfs::open_read`].
    pub fn open_vfs(vfs: &dyn Vfs, path: &str) -> Result<Self, VideoError> {
        let reader = vfs.open_read(path)?;
        Self::open(reader)
    }
}

impl<R: Read + Seek> AviDemuxer<R> {
    /// Parses RIFF AVI 1.0 headers and builds video/audio chunk index tables.
    pub fn open(reader: R) -> Result<Self, VideoError> {
        let mut buf = BufReader::with_capacity(BUF_READER_CAPACITY, reader);
        let file_size = buf.seek(SeekFrom::End(0))?;
        if file_size < 12 {
            return Err(VideoError::TruncatedStream("RIFF header"));
        }

        let mut riff = [0u8; 12];
        read_exact_at(&mut buf, 0, &mut riff)?;
        if &riff[0..4] != b"RIFF" || &riff[8..12] != b"AVI " {
            return Err(VideoError::InvalidFormat(
                "missing RIFF/AVI signature".to_owned(),
            ));
        }

        let riff_size = u32::from_le_bytes([riff[4], riff[5], riff[6], riff[7]]) as u64;
        let riff_end = (8u64.saturating_add(riff_size)).min(file_size);

        let mut streams: Vec<RawStream> = Vec::new();
        let mut avih_us_per_frame = 0u32;
        let mut avih_width = 0u32;
        let mut avih_height = 0u32;
        let mut have_headers = false;
        let mut movi_start = 0u64;
        let mut movi_end = 0u64;
        let mut idx1_pos = 0u64;
        let mut idx1_size = 0u32;

        let mut pos = 12u64;
        while pos.saturating_add(8) <= riff_end {
            let mut hdr = [0u8; 8];
            if read_exact_at(&mut buf, pos, &mut hdr).is_err() {
                break;
            }
            let id = [hdr[0], hdr[1], hdr[2], hdr[3]];
            let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
            let data = pos + 8;
            let chunk_end = data.saturating_add(size as u64).min(riff_end);

            if &id == b"LIST" && size >= 4 && data + 4 <= riff_end {
                let mut list_type = [0u8; 4];
                read_exact_at(&mut buf, data, &mut list_type)?;
                if &list_type == b"hdrl" {
                    let (main_ok, us_per_frame, w, h) =
                        parse_hdrl(&mut buf, data + 4, chunk_end, &mut streams)?;
                    have_headers = main_ok;
                    avih_us_per_frame = us_per_frame;
                    avih_width = w;
                    avih_height = h;
                } else if &list_type == b"movi" && movi_start == 0 {
                    movi_start = data;
                    movi_end = chunk_end;
                }
            } else if &id == b"idx1" && idx1_size == 0 {
                idx1_pos = data;
                idx1_size = size;
            }

            let next = data.saturating_add(padded_size(size));
            if next <= pos {
                break;
            }
            pos = next;
        }

        if !have_headers || movi_start == 0 {
            return Err(VideoError::InvalidFormat(
                "AVI missing hdrl or movi list".to_owned(),
            ));
        }

        let indexed = if idx1_size >= 16 {
            parse_idx1(
                &mut buf,
                idx1_pos,
                idx1_size,
                movi_start,
                file_size,
                &mut streams,
            )?
        } else {
            false
        };
        if !indexed {
            scan_movi(&mut buf, movi_start + 4, movi_end, &mut streams, 0)?;
        }

        let video_idx = streams
            .iter()
            .position(|s| &s.stream_type == b"vids")
            .ok_or_else(|| VideoError::InvalidFormat("AVI contains no video stream".to_owned()))?;
        let audio_idx = streams.iter().position(|s| &s.stream_type == b"auds");

        let vstream = &streams[video_idx];
        let (width, height, comp_fourcc) = if vstream.format.len() >= 40 {
            let f = &vstream.format;
            let w = i32::from_le_bytes([f[4], f[5], f[6], f[7]]);
            let h = i32::from_le_bytes([f[8], f[9], f[10], f[11]]);
            let comp = [f[16], f[17], f[18], f[19]];
            if w <= 0 || h == 0 {
                return Err(VideoError::InvalidFormat(format!(
                    "invalid BITMAPINFOHEADER dimensions {w}x{h}"
                )));
            }
            (w as u32, h.unsigned_abs(), comp)
        } else if avih_width > 0 && avih_height > 0 {
            (avih_width, avih_height, vstream.handler)
        } else {
            return Err(VideoError::InvalidFormat(
                "missing video dimensions".to_owned(),
            ));
        };

        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(VideoError::InvalidFormat(format!(
                "video dimensions out of bounds: {width}x{height}"
            )));
        }

        let fourcc = if comp_fourcc != [0; 4] {
            comp_fourcc
        } else {
            vstream.handler
        };
        let codec =
            VideoCodec::from_fourcc(fourcc).or_else(|| VideoCodec::from_fourcc(vstream.handler));

        let fps = if vstream.scale > 0 && vstream.rate > 0 {
            vstream.rate as f64 / vstream.scale as f64
        } else if avih_us_per_frame > 0 {
            1_000_000.0 / avih_us_per_frame as f64
        } else {
            12.0
        };
        if !fps.is_finite() || fps <= 0.0 || fps > 240.0 {
            return Err(VideoError::InvalidFormat(format!("invalid AVI fps: {fps}")));
        }

        let video_chunks = std::mem::take(&mut streams[video_idx].chunks);
        let video_info = AviVideoInfo {
            width,
            height,
            fps,
            fourcc,
            codec,
            frame_count: video_chunks.len(),
        };

        let (audio_info, audio_chunks) = if let Some(aidx) = audio_idx {
            if streams[aidx].format.len() >= 16 {
                let f = &streams[aidx].format;
                let total_bytes: u64 = streams[aidx].chunks.iter().map(|c| c.size as u64).sum();
                let info = AviAudioInfo {
                    format_tag: u16::from_le_bytes([f[0], f[1]]),
                    channels: u16::from_le_bytes([f[2], f[3]]),
                    sample_rate: u32::from_le_bytes([f[4], f[5], f[6], f[7]]),
                    avg_bytes_per_sec: u32::from_le_bytes([f[8], f[9], f[10], f[11]]),
                    block_align: u16::from_le_bytes([f[12], f[13]]),
                    bits_per_sample: u16::from_le_bytes([f[14], f[15]]),
                    total_bytes,
                    chunk_count: streams[aidx].chunks.len(),
                };
                let chunks = std::mem::take(&mut streams[aidx].chunks);
                (Some(info), chunks)
            } else {
                (None, Vec::new())
            }
        } else {
            (None, Vec::new())
        };

        Ok(Self {
            reader: buf,
            file_size,
            video_info,
            video_chunks,
            audio_info,
            audio_chunks,
        })
    }

    #[must_use]
    pub const fn video_info(&self) -> AviVideoInfo {
        self.video_info
    }

    #[must_use]
    pub const fn audio_info(&self) -> Option<AviAudioInfo> {
        self.audio_info
    }

    #[must_use]
    pub fn video_chunks(&self) -> &[AviChunk] {
        &self.video_chunks
    }

    #[must_use]
    pub fn audio_chunks(&self) -> &[AviChunk] {
        &self.audio_chunks
    }

    /// Reads the raw encoded bytes of video frame `index` into `dst`.
    pub fn read_video_frame(&mut self, index: usize, dst: &mut Vec<u8>) -> Result<(), VideoError> {
        let chunk = *self.video_chunks.get(index).ok_or_else(|| {
            VideoError::InvalidFormat(format!("video frame {index} out of range"))
        })?;
        self.read_chunk(chunk, dst)
    }

    /// Reads the raw bytes of audio chunk `index` into `dst`.
    pub fn read_audio_chunk(&mut self, index: usize, dst: &mut Vec<u8>) -> Result<(), VideoError> {
        let chunk = *self.audio_chunks.get(index).ok_or_else(|| {
            VideoError::InvalidFormat(format!("audio chunk {index} out of range"))
        })?;
        self.read_chunk(chunk, dst)
    }

    fn read_chunk(&mut self, chunk: AviChunk, dst: &mut Vec<u8>) -> Result<(), VideoError> {
        let size = chunk.size as usize;
        if size > MAX_CHUNK_BYTES {
            return Err(VideoError::InvalidFormat(format!(
                "AVI chunk size {size} exceeds cap"
            )));
        }
        let end = chunk.offset.saturating_add(chunk.size as u64);
        if end > self.file_size {
            return Err(VideoError::TruncatedStream("AVI data chunk"));
        }
        dst.resize(size, 0);
        if size > 0 {
            read_exact_at(&mut self.reader, chunk.offset, dst)?;
        }
        Ok(())
    }
}

fn padded_size(size: u32) -> u64 {
    (size as u64) + ((size & 1) as u64)
}

fn read_exact_at<R: Read + Seek>(
    reader: &mut BufReader<R>,
    offset: u64,
    dst: &mut [u8],
) -> Result<(), VideoError> {
    reader.seek(SeekFrom::Start(offset))?;
    reader.read_exact(dst)?;
    Ok(())
}

fn hex_nibble(b: u8) -> Option<usize> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as usize),
        b'a'..=b'f' => Some((b - b'a' + 10) as usize),
        b'A'..=b'F' => Some((b - b'A' + 10) as usize),
        _ => None,
    }
}

fn stream_from_chunk_id(id: [u8; 4]) -> Option<usize> {
    let hi = hex_nibble(id[0])?;
    let lo = hex_nibble(id[1])?;
    Some(hi * 16 + lo)
}

fn add_chunk_entry(
    streams: &mut [RawStream],
    id: [u8; 4],
    data_offset: u64,
    size: u32,
    flags: u32,
    file_size: u64,
) -> bool {
    let Some(stream_num) = stream_from_chunk_id(id) else {
        return false;
    };
    let Some(stream) = streams.get_mut(stream_num) else {
        return false;
    };
    // Skip palette-change chunks ("##pc").
    if &id[2..4] == b"pc" || &id[2..4] == b"PC" {
        return true;
    }
    if stream.chunks.len() >= MAX_INDEX_ENTRIES {
        return false;
    }
    if data_offset.saturating_add(size as u64) > file_size {
        return false;
    }
    stream.chunks.push(AviChunk {
        offset: data_offset,
        size,
        flags,
    });
    true
}

fn parse_hdrl<R: Read + Seek>(
    reader: &mut BufReader<R>,
    begin: u64,
    end: u64,
    streams: &mut Vec<RawStream>,
) -> Result<(bool, u32, u32, u32), VideoError> {
    let mut have_main = false;
    let mut us_per_frame = 0u32;
    let mut width = 0u32;
    let mut height = 0u32;

    let mut pos = begin;
    while pos.saturating_add(8) <= end {
        let mut hdr = [0u8; 8];
        if read_exact_at(reader, pos, &mut hdr).is_err() {
            break;
        }
        let id = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let data = pos + 8;
        let chunk_end = data.saturating_add(size as u64).min(end);

        if &id == b"avih" && size >= 40 && data + 40 <= end {
            let mut raw = [0u8; 40];
            read_exact_at(reader, data, &mut raw)?;
            us_per_frame = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            width = u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]);
            height = u32::from_le_bytes([raw[36], raw[37], raw[38], raw[39]]);
            have_main = true;
        } else if &id == b"LIST" && size >= 4 && data + 4 <= end {
            let mut list_type = [0u8; 4];
            read_exact_at(reader, data, &mut list_type)?;
            if &list_type == b"strl" && streams.len() < MAX_STREAMS {
                let stream = parse_strl(reader, data + 4, chunk_end)?;
                streams.push(stream);
            }
        }

        let next = data.saturating_add(padded_size(size));
        if next <= pos {
            break;
        }
        pos = next;
    }

    Ok((have_main, us_per_frame, width, height))
}

fn parse_strl<R: Read + Seek>(
    reader: &mut BufReader<R>,
    begin: u64,
    end: u64,
) -> Result<RawStream, VideoError> {
    let mut stream = RawStream::default();
    let mut pos = begin;
    while pos.saturating_add(8) <= end {
        let mut hdr = [0u8; 8];
        if read_exact_at(reader, pos, &mut hdr).is_err() {
            break;
        }
        let id = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let data = pos + 8;

        if &id == b"strh" && size >= 32 && data + 32 <= end {
            let read_len = (size as usize).min(56);
            let mut raw = [0u8; 56];
            if data + (read_len as u64) <= end {
                read_exact_at(reader, data, &mut raw[..read_len])?;
                stream.stream_type = [raw[0], raw[1], raw[2], raw[3]];
                stream.handler = [raw[4], raw[5], raw[6], raw[7]];
                stream.scale = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
                stream.rate = u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]);
            }
        } else if &id == b"strf" {
            let sz = (size as usize).min(MAX_STRF_BYTES);
            if sz > 0 && data.saturating_add(sz as u64) <= end {
                stream.format.resize(sz, 0);
                read_exact_at(reader, data, &mut stream.format)?;
            }
        }

        let next = data.saturating_add(padded_size(size));
        if next <= pos {
            break;
        }
        pos = next;
    }
    Ok(stream)
}

fn parse_idx1<R: Read + Seek>(
    reader: &mut BufReader<R>,
    begin: u64,
    size: u32,
    movi_start: u64,
    file_size: u64,
    streams: &mut [RawStream],
) -> Result<bool, VideoError> {
    let count = ((size / 16) as usize).min(MAX_INDEX_ENTRIES);
    if count == 0 {
        return Ok(false);
    }
    let byte_len = count * 16;
    if begin.saturating_add(byte_len as u64) > file_size {
        return Ok(false);
    }
    let mut raw = vec![0u8; byte_len];
    read_exact_at(reader, begin, &mut raw)?;

    // Determine whether idx1 offsets are relative to the 'movi' FourCC or absolute file offsets.
    let mut base = movi_start;
    for chunk in raw.as_chunks::<16>().0 {
        let id = [chunk[0], chunk[1], chunk[2], chunk[3]];
        if stream_from_chunk_id(id).is_none() {
            continue;
        }
        let off = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]) as u64;
        let mut probe = [0u8; 4];
        if read_exact_at(reader, movi_start.saturating_add(off), &mut probe).is_ok() && probe == id
        {
            base = movi_start;
        } else if read_exact_at(reader, off, &mut probe).is_ok() && probe == id {
            base = 0;
        }
        break;
    }

    let mut any = false;
    for chunk in raw.as_chunks::<16>().0 {
        let id = [chunk[0], chunk[1], chunk[2], chunk[3]];
        let flags = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let off = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]) as u64;
        let sz = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let data_offset = base.saturating_add(off).saturating_add(8);
        if add_chunk_entry(streams, id, data_offset, sz, flags, file_size) {
            any = true;
        }
    }
    if !any {
        for s in streams.iter_mut() {
            s.chunks.clear();
        }
    }
    Ok(any)
}

fn scan_movi<R: Read + Seek>(
    reader: &mut BufReader<R>,
    begin: u64,
    end: u64,
    streams: &mut [RawStream],
    depth: usize,
) -> Result<(), VideoError> {
    if depth > MAX_MOVI_LIST_DEPTH {
        return Err(VideoError::InvalidFormat(
            "AVI movi LIST nesting exceeds maximum depth".to_owned(),
        ));
    }
    let mut pos = begin;
    while pos.saturating_add(8) <= end {
        let mut hdr = [0u8; 8];
        if read_exact_at(reader, pos, &mut hdr).is_err() {
            break;
        }
        let id = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let data = pos + 8;
        let chunk_end = data.saturating_add(size as u64).min(end);

        if &id == b"LIST" && size >= 4 && data + 4 <= end {
            // Descend into `LIST rec` interleaved records with bounded depth.
            scan_movi(reader, data + 4, chunk_end, streams, depth + 1)?;
        } else {
            add_chunk_entry(streams, id, data, size, 0, end);
        }

        let next = data.saturating_add(padded_size(size));
        if next <= pos {
            break;
        }
        pos = next;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::PathBuf;

    use openkor_vfs::HostFs;

    use super::*;

    fn push_chunk(out: &mut Vec<u8>, id: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if (payload.len() & 1) != 0 {
            out.push(0);
        }
    }

    fn push_list(out: &mut Vec<u8>, list_type: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(list_type);
        out.extend_from_slice(body);
        if (body.len() & 1) != 0 {
            out.push(0);
        }
    }

    fn build_synthetic_avi(include_idx1: bool, use_rec_list: bool) -> Vec<u8> {
        let mut avih = vec![0u8; 56];
        avih[0..4].copy_from_slice(&83_333u32.to_le_bytes());
        avih[16..20].copy_from_slice(&2u32.to_le_bytes());
        avih[24..28].copy_from_slice(&2u32.to_le_bytes());
        avih[32..36].copy_from_slice(&16u32.to_le_bytes());
        avih[36..40].copy_from_slice(&16u32.to_le_bytes());

        let mut v_strh = vec![0u8; 56];
        v_strh[0..4].copy_from_slice(b"vids");
        v_strh[4..8].copy_from_slice(b"cvid");
        v_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
        v_strh[24..28].copy_from_slice(&12u32.to_le_bytes());

        let mut v_strf = vec![0u8; 40];
        v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
        v_strf[4..8].copy_from_slice(&16i32.to_le_bytes());
        v_strf[8..12].copy_from_slice(&16i32.to_le_bytes());
        v_strf[14..16].copy_from_slice(&24u16.to_le_bytes());
        v_strf[16..20].copy_from_slice(b"cvid");

        let mut v_strl = Vec::new();
        push_chunk(&mut v_strl, b"strh", &v_strh);
        push_chunk(&mut v_strl, b"strf", &v_strf);

        let mut a_strh = vec![0u8; 56];
        a_strh[0..4].copy_from_slice(b"auds");
        a_strh[20..24].copy_from_slice(&2u32.to_le_bytes());
        a_strh[24..28].copy_from_slice(&44_100u32.to_le_bytes());

        let mut a_strf = vec![0u8; 16];
        a_strf[0..2].copy_from_slice(&1u16.to_le_bytes());
        a_strf[2..4].copy_from_slice(&1u16.to_le_bytes());
        a_strf[4..8].copy_from_slice(&22_050u32.to_le_bytes());
        a_strf[8..12].copy_from_slice(&44_100u32.to_le_bytes());
        a_strf[12..14].copy_from_slice(&2u16.to_le_bytes());
        a_strf[14..16].copy_from_slice(&16u16.to_le_bytes());

        let mut a_strl = Vec::new();
        push_chunk(&mut a_strl, b"strh", &a_strh);
        push_chunk(&mut a_strl, b"strf", &a_strf);

        let mut hdrl = Vec::new();
        push_chunk(&mut hdrl, b"avih", &avih);
        push_list(&mut hdrl, b"strl", &v_strl);
        push_list(&mut hdrl, b"strl", &a_strl);

        let mut movi_body = Vec::new();
        let mut idx1 = Vec::new();
        if use_rec_list {
            let mut rec = Vec::new();
            push_chunk(&mut rec, b"00dc", b"frame0");
            push_chunk(&mut rec, b"00pc", b"pal");
            push_chunk(&mut rec, b"01wb", &[1, 2, 3, 4]);
            push_list(&mut movi_body, b"rec ", &rec);
            push_chunk(&mut movi_body, b"00dc", b"frame1");
        } else {
            let off0 = 4u32;
            push_chunk(&mut movi_body, b"00dc", b"frame0");
            let off_pc = 4u32 + movi_body.len() as u32;
            push_chunk(&mut movi_body, b"00pc", b"pal");
            let off_a = 4u32 + movi_body.len() as u32;
            push_chunk(&mut movi_body, b"01wb", &[1, 2, 3, 4]);
            let off1 = 4u32 + movi_body.len() as u32;
            push_chunk(&mut movi_body, b"00dc", b"frame1");

            for (id, off, sz) in [
                (b"00dc", off0, 6u32),
                (b"00pc", off_pc, 3u32),
                (b"01wb", off_a, 4u32),
                (b"00dc", off1, 6u32),
            ] {
                idx1.extend_from_slice(id);
                idx1.extend_from_slice(&0x10u32.to_le_bytes());
                idx1.extend_from_slice(&off.to_le_bytes());
                idx1.extend_from_slice(&sz.to_le_bytes());
            }
        }

        let mut body = Vec::new();
        body.extend_from_slice(b"AVI ");
        push_list(&mut body, b"hdrl", &hdrl);
        push_list(&mut body, b"movi", &movi_body);
        if include_idx1 && !idx1.is_empty() {
            push_chunk(&mut body, b"idx1", &idx1);
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn parses_indexed_and_indexless_rec_avi_and_skips_palette_chunks() {
        for (idx1, rec) in [(true, false), (false, false), (false, true)] {
            let raw = build_synthetic_avi(idx1, rec);
            let mut avi = AviDemuxer::open(Cursor::new(raw)).unwrap();
            let v = avi.video_info();
            assert_eq!((v.width, v.height), (16, 16));
            assert_eq!(v.codec, Some(VideoCodec::Cinepak));
            assert!((v.fps - 12.0).abs() < 1e-6);
            assert_eq!(v.frame_count, 2);

            let a = avi.audio_info().unwrap();
            assert!(a.is_valid_pcm());
            assert_eq!(a.sample_rate, 22_050);
            assert_eq!(a.total_bytes, 4);

            let mut buf = Vec::new();
            avi.read_video_frame(0, &mut buf).unwrap();
            assert_eq!(buf, b"frame0");
            avi.read_video_frame(1, &mut buf).unwrap();
            assert_eq!(buf, b"frame1");
            avi.read_audio_chunk(0, &mut buf).unwrap();
            assert_eq!(buf, &[1, 2, 3, 4]);
        }
    }

    #[test]
    fn rejects_truncated_or_non_avi_streams() {
        assert!(AviDemuxer::open(Cursor::new(b"RIFF\x04\x00".to_vec())).is_err());
        assert!(AviDemuxer::open(Cursor::new(b"RIFF\x04\x00\x00\x00WAVE".to_vec())).is_err());
    }

    #[test]
    fn rejects_deeply_nested_movi_list_chunks_without_stack_overflow() {
        let mut nested = Vec::new();
        push_chunk(&mut nested, b"00dc", b"x");
        for _ in 0..32 {
            let mut outer = Vec::new();
            push_list(&mut outer, b"rec ", &nested);
            nested = outer;
        }

        let mut avih = vec![0u8; 56];
        avih[0..4].copy_from_slice(&83_333u32.to_le_bytes());
        avih[24..28].copy_from_slice(&1u32.to_le_bytes());
        avih[32..36].copy_from_slice(&16u32.to_le_bytes());
        avih[36..40].copy_from_slice(&16u32.to_le_bytes());
        let mut v_strh = vec![0u8; 56];
        v_strh[0..4].copy_from_slice(b"vids");
        v_strh[4..8].copy_from_slice(b"cvid");
        v_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
        v_strh[24..28].copy_from_slice(&12u32.to_le_bytes());
        let mut v_strf = vec![0u8; 40];
        v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
        v_strf[4..8].copy_from_slice(&16i32.to_le_bytes());
        v_strf[8..12].copy_from_slice(&16i32.to_le_bytes());
        v_strf[14..16].copy_from_slice(&24u16.to_le_bytes());
        v_strf[16..20].copy_from_slice(b"cvid");
        let mut v_strl = Vec::new();
        push_chunk(&mut v_strl, b"strh", &v_strh);
        push_chunk(&mut v_strl, b"strf", &v_strf);
        let mut hdrl = Vec::new();
        push_chunk(&mut hdrl, b"avih", &avih);
        push_list(&mut hdrl, b"strl", &v_strl);
        let mut body = Vec::new();
        body.extend_from_slice(b"AVI ");
        push_list(&mut body, b"hdrl", &hdrl);
        push_list(&mut body, b"movi", &nested);
        let mut riff = Vec::new();
        riff.extend_from_slice(b"RIFF");
        riff.extend_from_slice(&(body.len() as u32).to_le_bytes());
        riff.extend_from_slice(&body);

        assert!(matches!(
            AviDemuxer::open(Cursor::new(riff)),
            Err(VideoError::InvalidFormat(_))
        ));
    }

    #[test]
    fn opens_all_retail_avi_and_bne_headers_when_game_dir_exists() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("kotr.avi").is_file() {
            return;
        }
        let vfs = HostFs::with_root(&game_dir);
        let expected = [
            ("kotr.avi", 640, 480, VideoCodec::Cinepak, 1308),
            ("kotrDemo.avi", 640, 440, VideoCodec::Cinepak, 1848),
            ("TRirr.bne", 640, 480, VideoCodec::Indeo5, 120),
            ("TRw.bne", 640, 480, VideoCodec::Indeo5, 103),
            ("TRw1.bne", 640, 480, VideoCodec::Indeo5, 80),
            ("trbn.bne", 640, 480, VideoCodec::Indeo5, 112),
            ("trml.bne", 640, 480, VideoCodec::Indeo5, 200),
            ("trmm.bne", 640, 480, VideoCodec::Indeo5, 149),
            ("trp.bne", 640, 480, VideoCodec::Indeo5, 145),
        ];
        for (name, w, h, codec, frames) in expected {
            let avi = AviDemuxer::open_vfs(&vfs, name).unwrap();
            let v = avi.video_info();
            assert_eq!((v.width, v.height), (w, h), "{name}");
            assert_eq!(v.codec, Some(codec), "{name}");
            assert_eq!(v.frame_count, frames, "{name}");
            assert!((v.fps - 12.0).abs() < 0.01, "{name}");
            let a = avi.audio_info().expect(name);
            assert!(a.is_valid_pcm(), "{name}");
            assert_eq!(
                (a.sample_rate, a.channels, a.bits_per_sample),
                (22_050, 1, 16),
                "{name}"
            );
        }
    }
}
