//! Pure-Rust Cinepak (`cvid`) intra and inter video decoder.

use super::{VideoDecoder, VideoError};

const MAX_DIMENSION: u32 = 4096;
const MAX_STRIPS: usize = 32;

/// One 2x2 codebook entry pre-converted to `RGBA8` (`[tl, tr, bl, br]`).
#[derive(Clone, Copy, Default)]
struct CodebookEntry {
    pixels: [[u8; 4]; 4],
}

#[derive(Clone)]
struct CinepakStrip {
    v4_codebook: [CodebookEntry; 256],
    v1_codebook: [CodebookEntry; 256],
}

impl Default for CinepakStrip {
    fn default() -> Self {
        Self {
            v4_codebook: [CodebookEntry::default(); 256],
            v1_codebook: [CodebookEntry::default(); 256],
        }
    }
}

/// Stateful Cinepak (`cvid`) decoder producing tightly packed `RGBA8` frames (`alpha = 0xFF`).
pub struct CinepakDecoder {
    width: u32,
    height: u32,
    strips: Vec<CinepakStrip>,
    rgba: Vec<u8>,
}

impl CinepakDecoder {
    pub fn new(width: u32, height: u32) -> Result<Self, VideoError> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(VideoError::InvalidFormat(format!(
                "invalid Cinepak dimensions {width}x{height}"
            )));
        }
        let byte_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| VideoError::InvalidFormat("Cinepak framebuffer overflow".to_owned()))?;
        let mut rgba = vec![0u8; byte_len];
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        Ok(Self {
            width,
            height,
            strips: Vec::new(),
            rgba,
        })
    }

    fn decode_strip_chunks(
        &mut self,
        strip_idx: usize,
        y1: u32,
        y2: u32,
        data: &[u8],
    ) -> Result<(), VideoError> {
        let mut pos = 0usize;
        while pos + 4 <= data.len() {
            let chunk_id = u16::from_be_bytes([data[pos], data[pos + 1]]);
            let chunk_size = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
            if chunk_size < 4 {
                return Err(VideoError::DecodeError(format!(
                    "invalid Cinepak chunk size {chunk_size}"
                )));
            }
            let chunk_end = pos.saturating_add(chunk_size).min(data.len());
            let payload = &data[pos + 4..chunk_end];

            match chunk_id {
                0x2000 => {
                    decode_codebook_full(&mut self.strips[strip_idx].v4_codebook, payload, true)
                }
                0x2100 => {
                    decode_codebook_partial(&mut self.strips[strip_idx].v4_codebook, payload, true)
                }
                0x2200 => {
                    decode_codebook_full(&mut self.strips[strip_idx].v1_codebook, payload, true)
                }
                0x2300 => {
                    decode_codebook_partial(&mut self.strips[strip_idx].v1_codebook, payload, true)
                }
                0x2400 => {
                    decode_codebook_full(&mut self.strips[strip_idx].v4_codebook, payload, false)
                }
                0x2500 => {
                    decode_codebook_partial(&mut self.strips[strip_idx].v4_codebook, payload, false)
                }
                0x2600 => {
                    decode_codebook_full(&mut self.strips[strip_idx].v1_codebook, payload, false)
                }
                0x2700 => {
                    decode_codebook_partial(&mut self.strips[strip_idx].v1_codebook, payload, false)
                }
                0x3000 => self.decode_vectors_flagged(strip_idx, y1, y2, payload, false),
                0x3100 => self.decode_vectors_flagged(strip_idx, y1, y2, payload, true),
                0x3200 => self.decode_vectors_v1_only(strip_idx, y1, y2, payload),
                _ => {
                    // Ignore unknown/padding chunk IDs safely.
                }
            }

            pos = chunk_end;
        }
        Ok(())
    }

    fn decode_vectors_flagged(
        &mut self,
        strip_idx: usize,
        y1: u32,
        y2: u32,
        data: &[u8],
        inter: bool,
    ) {
        let mut pos = 0usize;
        let mut flag = 0u32;
        let mut mask = 0u32;

        let next_bit = |pos: &mut usize, flag: &mut u32, mask: &mut u32| -> Option<bool> {
            if *mask == 0 {
                if *pos + 4 > data.len() {
                    return None;
                }
                *flag = u32::from_be_bytes([
                    data[*pos],
                    data[*pos + 1],
                    data[*pos + 2],
                    data[*pos + 3],
                ]);
                *pos += 4;
                *mask = 0x8000_0000;
            }
            let bit = (*flag & *mask) != 0;
            *mask >>= 1;
            Some(bit)
        };

        let y_end = y2.min(self.height);
        let mut y = y1;
        while y < y_end {
            let mut x = 0u32;
            while x < self.width {
                let Some(b0) = next_bit(&mut pos, &mut flag, &mut mask) else {
                    return;
                };
                if inter {
                    if !b0 {
                        x += 4;
                        continue;
                    }
                    let Some(b1) = next_bit(&mut pos, &mut flag, &mut mask) else {
                        return;
                    };
                    if b1 {
                        if pos + 4 > data.len() {
                            return;
                        }
                        let idx = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
                        pos += 4;
                        self.draw_v4_block(strip_idx, x, y, idx);
                    } else {
                        if pos >= data.len() {
                            return;
                        }
                        let idx = data[pos];
                        pos += 1;
                        self.draw_v1_block(strip_idx, x, y, idx);
                    }
                } else if b0 {
                    if pos + 4 > data.len() {
                        return;
                    }
                    let idx = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
                    pos += 4;
                    self.draw_v4_block(strip_idx, x, y, idx);
                } else {
                    if pos >= data.len() {
                        return;
                    }
                    let idx = data[pos];
                    pos += 1;
                    self.draw_v1_block(strip_idx, x, y, idx);
                }
                x += 4;
            }
            y += 4;
        }
    }

    fn decode_vectors_v1_only(&mut self, strip_idx: usize, y1: u32, y2: u32, data: &[u8]) {
        let mut pos = 0usize;
        let y_end = y2.min(self.height);
        let mut y = y1;
        while y < y_end {
            let mut x = 0u32;
            while x < self.width {
                if pos >= data.len() {
                    return;
                }
                self.draw_v1_block(strip_idx, x, y, data[pos]);
                pos += 1;
                x += 4;
            }
            y += 4;
        }
    }

    #[inline]
    fn put_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x < self.width && y < self.height {
            let off = ((y * self.width + x) * 4) as usize;
            self.rgba[off..off + 4].copy_from_slice(&rgba);
        }
    }

    #[inline]
    fn draw_v1_block(&mut self, strip_idx: usize, x: u32, y: u32, index: u8) {
        let p = self.strips[strip_idx].v1_codebook[index as usize].pixels;
        // Stretch 2x2 entry to 4x4 block.
        for dy in 0..2 {
            let p_l = p[dy * 2];
            let p_r = p[dy * 2 + 1];
            let py = y + (dy as u32) * 2;
            self.put_pixel(x, py, p_l);
            self.put_pixel(x + 1, py, p_l);
            self.put_pixel(x + 2, py, p_r);
            self.put_pixel(x + 3, py, p_r);
            self.put_pixel(x, py + 1, p_l);
            self.put_pixel(x + 1, py + 1, p_l);
            self.put_pixel(x + 2, py + 1, p_r);
            self.put_pixel(x + 3, py + 1, p_r);
        }
    }

    #[inline]
    fn draw_v4_block(&mut self, strip_idx: usize, x: u32, y: u32, indices: [u8; 4]) {
        let cb = &self.strips[strip_idx].v4_codebook;
        let q = [
            cb[indices[0] as usize].pixels,
            cb[indices[1] as usize].pixels,
            cb[indices[2] as usize].pixels,
            cb[indices[3] as usize].pixels,
        ];
        // Four 2x2 quadrants: TL(0), TR(1), BL(2), BR(3).
        for (qi, &(ox, oy)) in [(0u32, 0u32), (2, 0), (0, 2), (2, 2)].iter().enumerate() {
            let p = q[qi];
            self.put_pixel(x + ox, y + oy, p[0]);
            self.put_pixel(x + ox + 1, y + oy, p[1]);
            self.put_pixel(x + ox, y + oy + 1, p[2]);
            self.put_pixel(x + ox + 1, y + oy + 1, p[3]);
        }
    }
}

impl VideoDecoder for CinepakDecoder {
    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }

    fn current_rgba(&self) -> &[u8] {
        &self.rgba
    }

    fn decode_frame(&mut self, packet: &[u8]) -> Result<&[u8], VideoError> {
        if packet.is_empty() {
            return Ok(&self.rgba);
        }
        if packet.len() < 10 {
            return Err(VideoError::TruncatedStream("Cinepak frame header"));
        }

        let frame_flags = packet[0];
        let num_strips = (u16::from_be_bytes([packet[8], packet[9]]) as usize).min(MAX_STRIPS);
        if self.strips.len() < num_strips {
            self.strips.resize_with(num_strips, CinepakStrip::default);
        }

        let mut pos = 10usize;
        let mut prev_y2 = 0u32;
        for strip_idx in 0..num_strips {
            if pos + 12 > packet.len() {
                return Err(VideoError::TruncatedStream("Cinepak strip header"));
            }
            let strip_id = u16::from_be_bytes([packet[pos], packet[pos + 1]]);
            let strip_size = u16::from_be_bytes([packet[pos + 2], packet[pos + 3]]) as usize;
            let mut y1 = u16::from_be_bytes([packet[pos + 4], packet[pos + 5]]) as u32;
            let mut y2 = u16::from_be_bytes([packet[pos + 8], packet[pos + 9]]) as u32;

            if strip_size < 12 {
                return Err(VideoError::DecodeError(format!(
                    "invalid Cinepak strip size {strip_size}"
                )));
            }
            let strip_end = pos.saturating_add(strip_size).min(packet.len());

            if strip_idx > 0 && y1 == 0 {
                y1 = prev_y2;
                y2 = y2.saturating_add(prev_y2);
            }
            prev_y2 = y2;

            // Keyframe inter-strip inherits codebooks from the preceding strip.
            if strip_idx > 0 && (frame_flags & 1) == 0 && strip_id == 0x1100 {
                self.strips[strip_idx] = self.strips[strip_idx - 1].clone();
            }

            self.decode_strip_chunks(strip_idx, y1, y2, &packet[pos + 12..strip_end])?;
            pos = strip_end;
        }

        Ok(&self.rgba)
    }
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn yuv_entry(y: [u8; 4], u: i8, v: i8) -> CodebookEntry {
    // Matches FFmpeg `cinepak.c` (`r = y + 2*v`, `g = y - (u>>1) - v`, `b = y + 2*u`).
    let u = u as i32;
    let v = v as i32;
    let mut pixels = [[0u8; 4]; 4];
    for i in 0..4 {
        let yi = y[i] as i32;
        pixels[i] = [
            clamp_u8(yi + v * 2),
            clamp_u8(yi - (u >> 1) - v),
            clamp_u8(yi + u * 2),
            0xFF,
        ];
    }
    CodebookEntry { pixels }
}

#[inline]
fn grey_entry(y: [u8; 4]) -> CodebookEntry {
    CodebookEntry {
        pixels: [
            [y[0], y[0], y[0], 0xFF],
            [y[1], y[1], y[1], 0xFF],
            [y[2], y[2], y[2], 0xFF],
            [y[3], y[3], y[3], 0xFF],
        ],
    }
}

fn decode_codebook_full(cb: &mut [CodebookEntry; 256], data: &[u8], yuv: bool) {
    let stride = if yuv { 6 } else { 4 };
    let count = (data.len() / stride).min(256);
    for (i, entry) in cb.iter_mut().enumerate().take(count) {
        let base = i * stride;
        let y = [data[base], data[base + 1], data[base + 2], data[base + 3]];
        *entry = if yuv {
            yuv_entry(y, data[base + 4] as i8, data[base + 5] as i8)
        } else {
            grey_entry(y)
        };
    }
}

fn decode_codebook_partial(cb: &mut [CodebookEntry; 256], data: &[u8], yuv: bool) {
    let stride = if yuv { 6 } else { 4 };
    let mut pos = 0usize;
    let mut idx = 0usize;
    while idx < 256 && pos + 4 <= data.len() {
        let mask_word =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        pos += 4;
        for bit in 0..32 {
            if idx >= 256 {
                break;
            }
            if (mask_word & (0x8000_0000 >> bit)) != 0 {
                if pos + stride > data.len() {
                    return;
                }
                let y = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
                cb[idx] = if yuv {
                    yuv_entry(y, data[pos + 4] as i8, data[pos + 5] as i8)
                } else {
                    grey_entry(y)
                };
                pos += stride;
            }
            idx += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use openkor_vfs::HostFs;

    use super::*;
    use crate::video::avi::AviDemuxer;

    fn build_cinepak_frame(
        frame_flags: u8,
        strip_id: u16,
        w: u16,
        h: u16,
        chunks: &[(u16, &[u8])],
    ) -> Vec<u8> {
        let mut strip_body = Vec::new();
        for &(cid, payload) in chunks {
            let sz = (payload.len() + 4) as u16;
            strip_body.extend_from_slice(&cid.to_be_bytes());
            strip_body.extend_from_slice(&sz.to_be_bytes());
            strip_body.extend_from_slice(payload);
        }
        let strip_size = (strip_body.len() + 12) as u16;
        let total = 10 + strip_size as usize;
        let mut pkt = Vec::with_capacity(total);
        pkt.push(frame_flags);
        pkt.push(((total >> 16) & 0xFF) as u8);
        pkt.push(((total >> 8) & 0xFF) as u8);
        pkt.push((total & 0xFF) as u8);
        pkt.extend_from_slice(&w.to_be_bytes());
        pkt.extend_from_slice(&h.to_be_bytes());
        pkt.extend_from_slice(&1u16.to_be_bytes()); // 1 strip
        pkt.extend_from_slice(&strip_id.to_be_bytes());
        pkt.extend_from_slice(&strip_size.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes()); // y1
        pkt.extend_from_slice(&0u16.to_be_bytes()); // x1
        pkt.extend_from_slice(&h.to_be_bytes()); // y2
        pkt.extend_from_slice(&w.to_be_bytes()); // x2
        pkt.extend_from_slice(&strip_body);
        pkt
    }

    #[test]
    fn decodes_synthetic_intra_inter_and_greyscale_and_rejects_truncated() {
        let mut dec = CinepakDecoder::new(4, 4).unwrap();
        // Intra frame with 1 greyscale V1 codebook entry (0x2600) + V1-only vector (0x3200).
        let cb_grey = [10u8, 20, 30, 40];
        let intra = build_cinepak_frame(0, 0x1000, 4, 4, &[(0x2600, &cb_grey), (0x3200, &[0])]);
        let rgba = dec.decode_frame(&intra).unwrap();
        assert_eq!(&rgba[0..4], &[10, 10, 10, 255]);
        assert_eq!(&rgba[8..12], &[20, 20, 20, 255]);
        assert_eq!(&rgba[32..36], &[30, 30, 30, 255]);
        assert_eq!(&rgba[40..44], &[40, 40, 40, 255]);

        // Empty packet preserves previous frame.
        let same = dec.decode_frame(&[]).unwrap();
        assert_eq!(&same[0..4], &[10, 10, 10, 255]);

        // Inter frame skipping the single 4x4 block (flag bit 0 = 0) preserves previous frame.
        let inter_skip = build_cinepak_frame(1, 0x1100, 4, 4, &[(0x3100, &[0, 0, 0, 0])]);
        let skipped = dec.decode_frame(&inter_skip).unwrap();
        assert_eq!(&skipped[0..4], &[10, 10, 10, 255]);

        // Truncated packet returns error without panicking.
        assert!(dec.decode_frame(&[0, 0, 0]).is_err());
    }

    #[test]
    fn decodes_all_retail_cinepak_frames_when_game_dir_exists() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("kotr.avi").is_file() {
            return;
        }
        let vfs = HostFs::with_root(&game_dir);
        for name in ["kotr.avi", "kotrDemo.avi"] {
            let mut avi = AviDemuxer::open_vfs(&vfs, name).unwrap();
            let v = avi.video_info();
            let mut dec = CinepakDecoder::new(v.width, v.height).unwrap();
            let mut pkt = Vec::new();
            let mut non_black_frames = 0usize;
            for i in 0..v.frame_count {
                avi.read_video_frame(i, &mut pkt).unwrap();
                let rgba = dec.decode_frame(&pkt).unwrap();
                assert_eq!(rgba.len(), (v.width * v.height * 4) as usize);
                if rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
                {
                    non_black_frames += 1;
                }
            }
            assert!(
                non_black_frames > 100,
                "{name}: expected >100 non-black frames, got {non_black_frames}"
            );
        }
    }

    #[test]
    fn matches_ffmpeg_cinepak_pixels_on_retail_avi() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        let kotr = game_dir.join("kotr.avi");
        if !kotr.is_file() {
            return;
        }
        let Ok(out) = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-i",
                kotr.to_str().unwrap(),
                "-vframes",
                "60",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "pipe:1",
            ])
            .output()
        else {
            return;
        };
        if !out.status.success() {
            return;
        }
        let vfs = HostFs::with_root(&game_dir);
        let mut avi = AviDemuxer::open_vfs(&vfs, "kotr.avi").unwrap();
        let v = avi.video_info();
        let frame_bytes = (v.width * v.height * 4) as usize;
        assert_eq!(out.stdout.len(), frame_bytes * 60);

        let mut dec = CinepakDecoder::new(v.width, v.height).unwrap();
        let mut pkt = Vec::new();
        for f in 0..60 {
            avi.read_video_frame(f, &mut pkt).unwrap();
            let got = dec.decode_frame(&pkt).unwrap();
            let want = &out.stdout[f * frame_bytes..(f + 1) * frame_bytes];
            let mut max_diff = 0i32;
            let mut mse_sum = 0u64;
            for (&a, &b) in got.iter().zip(want.iter()) {
                let d = (a as i32 - b as i32).abs();
                max_diff = max_diff.max(d);
                mse_sum += (d * d) as u64;
            }
            let mse = mse_sum as f64 / frame_bytes as f64;
            assert!(
                max_diff <= 2 && mse < 0.5,
                "kotr.avi frame {f}: max_diff={max_diff}, mse={mse:.4}"
            );
        }
    }
}
