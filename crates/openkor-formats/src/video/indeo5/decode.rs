//! Core Intel Indeo 5 (`IV50`) frame, GOP, band, tile, macroblock, and block decoder.

use crate::video::{VideoDecoder, VideoError};

use super::bitstream::LsbBitReader;
use super::dsp;
use super::huffman::HuffSlot;
use super::tables::{
    BASE_QUANT_4X4_INTER, BASE_QUANT_4X4_INTRA, BASE_QUANT_8X8_INTER, BASE_QUANT_8X8_INTRA,
    COMMON_PIC_SIZES, DIRECT_SCAN_4X4, HORIZONTAL_SCAN_8X8, RVMAP_TABS, RvMapDesc,
    SCALE_QUANT_4X4_INTER, SCALE_QUANT_4X4_INTRA, SCALE_QUANT_8X8_INTER, SCALE_QUANT_8X8_INTRA,
    VERTICAL_SCAN_8X8, ZIGZAG_8X8,
};

const MAX_DIMENSION: usize = 4096;
const FRAMETYPE_INTRA: u8 = 0;
const FRAMETYPE_INTER: u8 = 1;
const FRAMETYPE_INTER_SCAL: u8 = 2;
const FRAMETYPE_NULL: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransformKind {
    Slant8x8,
    RowSlant8,
    ColSlant8,
    PutPixels8x8,
    Slant4x4,
}

impl TransformKind {
    const fn is_2d(self) -> bool {
        matches!(self, Self::Slant8x8 | Self::Slant4x4)
    }

    const fn block_size(self) -> usize {
        match self {
            Self::Slant4x4 => 4,
            _ => 8,
        }
    }

    const fn scan(self) -> &'static [u8] {
        match self {
            Self::Slant8x8 => &ZIGZAG_8X8,
            Self::RowSlant8 => &VERTICAL_SCAN_8X8,
            Self::ColSlant8 | Self::PutPixels8x8 => &HORIZONTAL_SCAN_8X8,
            Self::Slant4x4 => &DIRECT_SCAN_4X4,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PicConfig {
    pic_width: usize,
    pic_height: usize,
    chroma_width: usize,
    chroma_height: usize,
    tile_width: usize,
    tile_height: usize,
    luma_bands: usize,
    chroma_bands: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct MbInfo {
    xpos: usize,
    ypos: usize,
    buf_offs: usize,
    mb_type: u8,
    cbp: u8,
    q_delta: i8,
    mv_x: i32,
    mv_y: i32,
}

#[derive(Clone, Default)]
struct Tile {
    xpos: usize,
    ypos: usize,
    width: usize,
    height: usize,
    mbs: Vec<MbInfo>,
}

#[derive(Clone)]
struct Band {
    plane: usize,
    band_num: usize,
    width: usize,
    height: usize,
    pitch: usize,
    aheight: usize,
    bufs: [Vec<i16>; 3],
    mb_size: usize,
    blk_size: usize,
    is_halfpel: bool,
    inherit_mv: bool,
    inherit_qdelta: bool,
    qdelta_present: bool,
    quant_mat: usize,
    transform: TransformKind,
    glob_quant: i32,
    rvmap_sel: usize,
    num_corr: usize,
    corr: [u8; 122],
    blk_vlc: HuffSlot,
    tiles: Vec<Tile>,
}

impl Default for Band {
    fn default() -> Self {
        Self {
            plane: 0,
            band_num: 0,
            width: 0,
            height: 0,
            pitch: 0,
            aheight: 0,
            bufs: [Vec::new(), Vec::new(), Vec::new()],
            mb_size: 0,
            blk_size: 0,
            is_halfpel: false,
            inherit_mv: false,
            inherit_qdelta: false,
            qdelta_present: false,
            quant_mat: 0,
            transform: TransformKind::Slant8x8,
            glob_quant: 0,
            rvmap_sel: 8,
            num_corr: 0,
            corr: [0u8; 122],
            blk_vlc: HuffSlot::default(),
            tiles: Vec::new(),
        }
    }
}

impl Band {
    fn ensure_buf(&mut self, idx: usize) {
        let len = self.pitch * self.aheight;
        if self.bufs[idx].len() != len {
            self.bufs[idx].resize(len, 0);
        }
    }

    fn base_quant_table(blk_size: usize, quant_mat: usize, is_intra: bool) -> &'static [u16] {
        if blk_size == 8 {
            if is_intra {
                &BASE_QUANT_8X8_INTRA[quant_mat]
            } else {
                &BASE_QUANT_8X8_INTER[quant_mat]
            }
        } else if is_intra {
            &BASE_QUANT_4X4_INTRA
        } else {
            &BASE_QUANT_4X4_INTER
        }
    }

    fn scale_quant_val(blk_size: usize, quant_mat: usize, is_intra: bool, q: usize) -> u32 {
        let q = q.min(23);
        if blk_size == 8 {
            if is_intra {
                SCALE_QUANT_8X8_INTRA[quant_mat][q] as u32
            } else {
                SCALE_QUANT_8X8_INTER[quant_mat][q] as u32
            }
        } else if is_intra {
            SCALE_QUANT_4X4_INTRA[q] as u32
        } else {
            SCALE_QUANT_4X4_INTER[q] as u32
        }
    }
}

#[derive(Clone, Default)]
struct Plane {
    width: usize,
    height: usize,
    bands: Vec<Band>,
}

/// Stateful Intel Indeo 5 (`IV50`) decoder outputting tightly packed `RGBA8` frames.
pub struct Indeo5Decoder {
    width: u32,
    height: u32,
    pic_conf: PicConfig,
    planes: [Plane; 3],
    gop_flags: u8,
    gop_invalid: bool,
    is_scalable: bool,
    frame_type: u8,
    prev_frame_type: u8,
    frame_flags: u8,
    buf_switch: usize,
    inter_scal: bool,
    dst_buf: usize,
    ref_buf: usize,
    ref2_buf: usize,
    mb_vlc: HuffSlot,
    y_plane: Vec<u8>,
    u_plane: Vec<u8>,
    v_plane: Vec<u8>,
    rgba: Vec<u8>,
}

impl Indeo5Decoder {
    pub fn new(width: u32, height: u32) -> Result<Self, VideoError> {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
            return Err(VideoError::InvalidFormat(format!(
                "invalid Indeo 5 dimensions {width}x{height}"
            )));
        }
        let byte_len = w
            .checked_mul(h)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| VideoError::InvalidFormat("Indeo 5 framebuffer overflow".to_owned()))?;
        let mut rgba = vec![0u8; byte_len];
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        Ok(Self {
            width,
            height,
            pic_conf: PicConfig::default(),
            planes: [Plane::default(), Plane::default(), Plane::default()],
            gop_flags: 0,
            gop_invalid: true,
            is_scalable: false,
            frame_type: FRAMETYPE_INTRA,
            prev_frame_type: FRAMETYPE_INTRA,
            frame_flags: 0,
            buf_switch: 0,
            inter_scal: false,
            dst_buf: 0,
            ref_buf: 1,
            ref2_buf: 2,
            mb_vlc: HuffSlot::default(),
            y_plane: Vec::new(),
            u_plane: Vec::new(),
            v_plane: Vec::new(),
            rgba,
        })
    }

    fn init_planes(&mut self, cfg: PicConfig) -> Result<(), VideoError> {
        if cfg.pic_width == 0
            || cfg.pic_height == 0
            || cfg.pic_width > MAX_DIMENSION
            || cfg.pic_height > MAX_DIMENSION
            || cfg.luma_bands == 0
            || cfg.chroma_bands == 0
        {
            return Err(VideoError::InvalidFormat(format!(
                "invalid Indeo 5 picture config {}x{}",
                cfg.pic_width, cfg.pic_height
            )));
        }
        let dims = [
            (cfg.pic_width, cfg.pic_height, cfg.luma_bands, 16usize),
            (cfg.chroma_width, cfg.chroma_height, cfg.chroma_bands, 8),
            (cfg.chroma_width, cfg.chroma_height, cfg.chroma_bands, 8),
        ];
        for (p, &(pw, ph, num_bands, align)) in dims.iter().enumerate() {
            let bw = if num_bands == 1 { pw } else { pw.div_ceil(2) };
            let bh = if num_bands == 1 { ph } else { ph.div_ceil(2) };
            let pitch = align_up(bw, align);
            let aheight = align_up(bh, align);
            let mut bands = Vec::with_capacity(num_bands);
            for b in 0..num_bands {
                bands.push(Band {
                    plane: p,
                    band_num: b,
                    width: bw,
                    height: bh,
                    pitch,
                    aheight,
                    ..Band::default()
                });
            }
            self.planes[p] = Plane {
                width: pw,
                height: ph,
                bands,
            };
        }
        self.y_plane.resize(cfg.pic_width * cfg.pic_height, 0);
        self.u_plane
            .resize(cfg.chroma_width * cfg.chroma_height, 128);
        self.v_plane
            .resize(cfg.chroma_width * cfg.chroma_height, 128);
        Ok(())
    }

    fn init_tiles(&mut self, tile_w: usize, tile_h: usize) -> Result<(), VideoError> {
        let luma_bands = self.planes[0].bands.len();
        let mut ref_mb_counts: Vec<usize> = Vec::new();
        for (p, plane) in self.planes.iter_mut().enumerate() {
            let mut tw = if p == 0 { tile_w } else { tile_w.div_ceil(4) };
            let mut th = if p == 0 { tile_h } else { tile_h.div_ceil(4) };
            if p == 0 && luma_bands == 4 {
                if (tw & 1) != 0 || (th & 1) != 0 {
                    return Err(VideoError::UnsupportedFeature("odd wavelet tile size"));
                }
                tw >>= 1;
                th >>= 1;
            }
            if tw == 0 || th == 0 {
                return Err(VideoError::InvalidFormat(
                    "zero Indeo 5 tile size".to_owned(),
                ));
            }
            for (b, band) in plane.bands.iter_mut().enumerate() {
                if band.mb_size == 0 {
                    return Err(VideoError::InvalidFormat("zero macroblock size".to_owned()));
                }
                let mut tiles = Vec::new();
                let mut tile_idx = 0usize;
                let mut y = 0usize;
                while y < band.height {
                    let mut x = 0usize;
                    while x < band.width {
                        let w = (band.width - x).min(tw);
                        let h = (band.height - y).min(th);
                        let num_mbs = w.div_ceil(band.mb_size) * h.div_ceil(band.mb_size);
                        if p == 0 && b == 0 {
                            ref_mb_counts.push(num_mbs);
                        } else if ref_mb_counts.get(tile_idx).copied() != Some(num_mbs) {
                            return Err(VideoError::InvalidFormat(
                                "Indeo 5 reference tile macroblock count mismatch".to_owned(),
                            ));
                        }
                        tiles.push(Tile {
                            xpos: x,
                            ypos: y,
                            width: w,
                            height: h,
                            mbs: vec![MbInfo::default(); num_mbs],
                        });
                        tile_idx += 1;
                        x += tw;
                    }
                    y += th;
                }
                band.tiles = tiles;
            }
        }
        Ok(())
    }

    fn decode_gop_header(&mut self, br: &mut LsbBitReader<'_>) -> Result<(), VideoError> {
        let gop_flags = br.read_bits(8)? as u8;
        self.gop_flags = gop_flags;

        if (gop_flags & 1) != 0 {
            let _gop_hdr_size = br.read_bits(16)?;
        }
        if (gop_flags & 0x20) != 0 {
            let _lock_word = br.read_bits(32)?;
            return Err(VideoError::UnsupportedFeature(
                "Indeo 5 password-protected bitstream",
            ));
        }
        if (gop_flags & 0x08) != 0 {
            return Err(VideoError::UnsupportedFeature("Indeo 5 transparency plane"));
        }
        if (gop_flags & 0x02) != 0 {
            return Err(VideoError::UnsupportedFeature("Indeo 5 YV12 format"));
        }

        let tile_size = if (gop_flags & 0x40) != 0 {
            let sz = 64usize << br.read_bits(2)?;
            if sz > 256 {
                return Err(VideoError::InvalidFormat(format!(
                    "invalid Indeo 5 tile size {sz}"
                )));
            }
            sz
        } else {
            0
        };

        let luma_bands = (br.read_bits(2)? as usize) * 3 + 1;
        let chroma_bands = (br.read_bits(1)? as usize) * 3 + 1;
        let is_scalable = luma_bands != 1 || chroma_bands != 1;
        if is_scalable && (luma_bands != 4 || chroma_bands != 1) {
            return Err(VideoError::UnsupportedFeature(
                "Indeo 5 unsupported wavelet subdivision",
            ));
        }

        let pic_size_idx = br.read_bits(4)? as usize;
        let (pic_width, pic_height) = if pic_size_idx == 15 {
            let h = br.read_bits(13)? as usize;
            let w = br.read_bits(13)? as usize;
            (w, h)
        } else {
            let (w4, h4) = COMMON_PIC_SIZES[pic_size_idx];
            ((w4 as usize) << 2, (h4 as usize) << 2)
        };

        let pic_conf = PicConfig {
            pic_width,
            pic_height,
            chroma_width: pic_width.div_ceil(4),
            chroma_height: pic_height.div_ceil(4),
            tile_width: if tile_size == 0 { pic_width } else { tile_size },
            tile_height: if tile_size == 0 {
                pic_height
            } else {
                tile_size
            },
            luma_bands,
            chroma_bands,
        };

        let mut blk_size_changed = false;
        if pic_conf != self.pic_conf || self.gop_invalid {
            self.init_planes(pic_conf)?;
            self.pic_conf = pic_conf;
            self.is_scalable = is_scalable;
            blk_size_changed = true;
        }

        for (p, plane) in self.planes.iter_mut().enumerate().take(2) {
            let nb = if p == 0 { luma_bands } else { chroma_bands };
            for (i, band) in plane.bands.iter_mut().enumerate().take(nb) {
                let is_halfpel = br.read_bit()?;
                let mb_bit = br.read_bit()?;
                let blk_bit = br.read_bit()?;
                let blk_size = 8usize >> usize::from(blk_bit);
                let mb_size = blk_size << usize::from(!mb_bit);

                if p == 0 && blk_size == 4 {
                    return Err(VideoError::UnsupportedFeature("Indeo 5 4x4 luma blocks"));
                }
                if br.read_bit()? {
                    return Err(VideoError::UnsupportedFeature(
                        "Indeo 5 extended transform info",
                    ));
                }

                let transform = match (p << 2) + i {
                    0 => TransformKind::Slant8x8,
                    1 => TransformKind::RowSlant8,
                    2 => TransformKind::ColSlant8,
                    3 => TransformKind::PutPixels8x8,
                    4 => TransformKind::Slant4x4,
                    _ => {
                        return Err(VideoError::InvalidFormat(
                            "invalid Indeo 5 plane/band index".to_owned(),
                        ));
                    }
                };
                if transform.block_size() != blk_size {
                    return Err(VideoError::InvalidFormat(
                        "Indeo 5 transform/block size mismatch".to_owned(),
                    ));
                }

                let quant_mat = if p == 0 {
                    if luma_bands > 1 { i + 1 } else { 0 }
                } else {
                    5
                };
                if blk_size == 8 && quant_mat >= 5 {
                    return Err(VideoError::InvalidFormat(
                        "Indeo 5 quant_mat out of range for 8x8 block".to_owned(),
                    ));
                }

                if br.read_bits(2)? != 0 {
                    return Err(VideoError::InvalidFormat(
                        "missing Indeo 5 band GOP end marker".to_owned(),
                    ));
                }

                if band.mb_size != mb_size || band.blk_size != blk_size {
                    band.mb_size = mb_size;
                    band.blk_size = blk_size;
                    blk_size_changed = true;
                }
                band.is_halfpel = is_halfpel;
                band.transform = transform;
                band.quant_mat = quant_mat;
            }
        }

        // Copy chroma band parameters from plane 1 (V) to plane 2 (U).
        for i in 0..chroma_bands {
            let src = &self.planes[1].bands[i];
            let mb_size = src.mb_size;
            let blk_size = src.blk_size;
            let is_halfpel = src.is_halfpel;
            let transform = src.transform;
            let quant_mat = src.quant_mat;
            let dst = &mut self.planes[2].bands[i];
            dst.mb_size = mb_size;
            dst.blk_size = blk_size;
            dst.is_halfpel = is_halfpel;
            dst.transform = transform;
            dst.quant_mat = quant_mat;
        }

        if blk_size_changed {
            self.init_tiles(pic_conf.tile_width, pic_conf.tile_height)?;
        }

        br.align_byte();
        br.skip_bits(23)?;
        if br.read_bit()? {
            loop {
                let ext = br.read_bits(16)?;
                if (ext & 0x8000) == 0 {
                    break;
                }
            }
        }
        br.align_byte();
        Ok(())
    }

    fn decode_pic_hdr(&mut self, br: &mut LsbBitReader<'_>) -> Result<(), VideoError> {
        if br.read_bits(5)? != 0x1F {
            return Err(VideoError::InvalidFormat(
                "invalid Indeo 5 picture start code".to_owned(),
            ));
        }
        self.prev_frame_type = self.frame_type;
        self.frame_type = br.read_bits(3)? as u8;
        if self.frame_type >= 5 {
            self.frame_type = FRAMETYPE_INTRA;
            return Err(VideoError::InvalidFormat(
                "invalid Indeo 5 frame type".to_owned(),
            ));
        }
        let _frame_num = br.read_bits(8)?;

        if self.frame_type == FRAMETYPE_INTRA {
            if let Err(e) = self.decode_gop_header(br) {
                self.gop_invalid = true;
                return Err(e);
            }
            self.gop_invalid = false;
        }

        if self.frame_type == FRAMETYPE_INTER_SCAL && !self.is_scalable {
            return Err(VideoError::InvalidFormat(
                "scalable inter frame in non-scalable stream".to_owned(),
            ));
        }

        if self.frame_type != FRAMETYPE_NULL {
            self.frame_flags = br.read_bits(8)? as u8;
            if (self.frame_flags & 1) != 0 {
                let _pic_hdr_size = br.read_bits(24)?;
            }
            if (self.frame_flags & 0x10) != 0 {
                let _checksum = br.read_bits(16)?;
            }
            if (self.frame_flags & 0x20) != 0 {
                skip_hdr_extension(br)?;
            }
            self.mb_vlc
                .decode_desc(br, (self.frame_flags & 0x40) != 0)?;
            br.skip_bits(3)?;
        }
        br.align_byte();
        Ok(())
    }

    fn switch_buffers(&mut self) {
        match self.prev_frame_type {
            FRAMETYPE_INTRA | FRAMETYPE_INTER => {
                self.buf_switch ^= 1;
                self.dst_buf = self.buf_switch;
                self.ref_buf = self.buf_switch ^ 1;
            }
            FRAMETYPE_INTER_SCAL => {
                if !self.inter_scal {
                    self.ref2_buf = 2;
                    self.inter_scal = true;
                }
                std::mem::swap(&mut self.dst_buf, &mut self.ref2_buf);
                self.ref_buf = self.ref2_buf;
            }
            _ => {}
        }

        match self.frame_type {
            FRAMETYPE_INTRA => {
                self.buf_switch = 0;
                self.inter_scal = false;
                self.dst_buf = self.buf_switch;
                self.ref_buf = self.buf_switch ^ 1;
            }
            FRAMETYPE_INTER => {
                self.inter_scal = false;
                self.dst_buf = self.buf_switch;
                self.ref_buf = self.buf_switch ^ 1;
            }
            _ => {}
        }
    }

    fn decode_band(
        &mut self,
        br: &mut LsbBitReader<'_>,
        plane_idx: usize,
        band_idx: usize,
    ) -> Result<(), VideoError> {
        let dst_idx = self.dst_buf;
        let ref_idx = self.ref_buf;
        let frame_flags = self.frame_flags;
        let frame_type = self.frame_type;
        let luma_mb_size = self.planes[0].bands[0].mb_size;

        let band = &mut self.planes[plane_idx].bands[band_idx];
        band.ensure_buf(dst_idx);
        band.ensure_buf(ref_idx);

        // Decode band header.
        let band_flags = br.read_bits(8)? as u8;
        if (band_flags & 1) != 0 {
            return Err(VideoError::DecodeError("empty Indeo 5 band".to_owned()));
        }
        if (frame_flags & 0x80) != 0 {
            let _data_size = br.read_bits(24)?;
        }
        band.inherit_mv = (band_flags & 2) != 0;
        band.qdelta_present = (band_flags & 4) != 0;
        band.inherit_qdelta = if !band.qdelta_present {
            true
        } else {
            (band_flags & 8) != 0
        };

        band.num_corr = 0;
        if (band_flags & 0x10) != 0 {
            let num_corr = br.read_bits(8)? as usize;
            if num_corr > 61 {
                return Err(VideoError::InvalidFormat(format!(
                    "too many Indeo 5 rvmap corrections: {num_corr}"
                )));
            }
            band.num_corr = num_corr;
            for slot in band.corr.iter_mut().take(num_corr * 2) {
                *slot = br.read_bits(8)? as u8;
            }
        }

        band.rvmap_sel = if (band_flags & 0x40) != 0 {
            br.read_bits(3)? as usize
        } else {
            8
        };
        band.blk_vlc.decode_desc(br, (band_flags & 0x80) != 0)?;

        if br.read_bit()? {
            let _checksum = br.read_bits(16)?;
        }
        band.glob_quant = br.read_bits(5)? as i32;
        if (band_flags & 0x20) != 0 {
            br.align_byte();
            skip_hdr_extension(br)?;
        }
        br.align_byte();

        // Build effective rvmap copy with per-band probability swaps applied.
        let mut rvmap: RvMapDesc = RVMAP_TABS[band.rvmap_sel];
        for i in 0..band.num_corr {
            let idx1 = band.corr[i * 2] as usize;
            let idx2 = band.corr[i * 2 + 1] as usize;
            rvmap.runtab.swap(idx1, idx2);
            rvmap.valtab.swap(idx1, idx2);
            if idx1 == rvmap.eob_sym as usize || idx2 == rvmap.eob_sym as usize {
                rvmap.eob_sym ^= (idx1 ^ idx2) as u8;
            }
            if idx1 == rvmap.esc_sym as usize || idx2 == rvmap.esc_sym as usize {
                rvmap.esc_sym ^= (idx1 ^ idx2) as u8;
            }
        }

        // Borrow luma band 0 tiles and target band disjointly without cloning tables or MBs.
        let mb_vlc_table = self.mb_vlc.table(false);
        let (ref_tiles, band): (Option<&[Tile]>, &mut Band) = if plane_idx > 0 {
            let (head, tail) = self.planes.split_at_mut(plane_idx);
            (
                Some(head[0].bands[0].tiles.as_slice()),
                &mut tail[0].bands[band_idx],
            )
        } else if band_idx > 0 {
            let (head, tail) = self.planes[0].bands.split_at_mut(band_idx);
            (Some(head[0].tiles.as_slice()), &mut tail[0])
        } else {
            (None, &mut self.planes[0].bands[0])
        };

        let mv_scale = (luma_mb_size >> 3) as i32 - (band.mb_size >> 3) as i32;
        if luma_mb_size < band.mb_size {
            return Err(VideoError::InvalidFormat(
                "Indeo 5 band mb_size exceeds luma mb_size".to_owned(),
            ));
        }

        let num_tiles = band.tiles.len();

        for t in 0..num_tiles {
            let tile_start_bits = br.bits_consumed();
            let ref_mbs = ref_tiles
                .and_then(|rt| rt.get(t))
                .map(|tile| tile.mbs.as_slice());
            let is_empty = br.read_bit()?;
            if is_empty {
                process_empty_tile(band, t, ref_mbs, dst_idx, ref_idx, mv_scale)?;
                br.align_byte();
            } else {
                let tile_data_size = dec_tile_data_size(br)?;
                decode_mb_info(
                    br,
                    band,
                    t,
                    ref_mbs,
                    frame_type,
                    frame_flags,
                    mv_scale,
                    mb_vlc_table,
                )?;
                decode_tile_blocks(br, band, t, dst_idx, ref_idx, &rvmap)?;

                if tile_data_size > 0 {
                    let consumed_bytes = (br.bits_consumed().saturating_sub(tile_start_bits)) >> 3;
                    if consumed_bytes != tile_data_size {
                        return Err(VideoError::DecodeError(format!(
                            "Indeo 5 tile data_size mismatch: consumed {consumed_bytes}, expected {tile_data_size}"
                        )));
                    }
                }
            }
        }

        br.align_byte();
        Ok(())
    }

    fn output_planes_to_rgba(&mut self) {
        let w = self.pic_conf.pic_width;
        let h = self.pic_conf.pic_height;
        let dst_idx = self.dst_buf;

        if self.is_scalable {
            let y_band = &self.planes[0].bands;
            let pitch = y_band[0].pitch;
            dsp::recompose_53(
                [
                    &y_band[0].bufs[dst_idx],
                    &y_band[1].bufs[dst_idx],
                    &y_band[2].bufs[dst_idx],
                    &y_band[3].bufs[dst_idx],
                ],
                pitch,
                w,
                h,
                &mut self.y_plane,
            );
        } else {
            output_single_plane(&self.planes[0], dst_idx, &mut self.y_plane);
        }
        // YVU9: plane 1 is V (Cr), plane 2 is U (Cb).
        output_single_plane(&self.planes[2], dst_idx, &mut self.u_plane);
        output_single_plane(&self.planes[1], dst_idx, &mut self.v_plane);

        let cw = self.pic_conf.chroma_width;
        let out_w = (self.width as usize).min(w);
        let out_h = (self.height as usize).min(h);
        let stride = self.width as usize;

        for y in 0..out_h {
            let cy = y >> 2;
            let y_row = y * w;
            let c_row = cy * cw;
            let rgba_row = y * stride * 4;
            for x in 0..out_w {
                let cx = x >> 2;
                let yv = self.y_plane[y_row + x] as i32;
                let uv = self.u_plane[c_row + cx] as i32 - 128;
                let vv = self.v_plane[c_row + cx] as i32 - 128;
                // BT.601 studio-swing YUV -> RGB8 matching FFmpeg swscale on YUV410P.
                let c = (yv - 16).max(0) * 298;
                let r = ((c + 409 * vv + 128) >> 8).clamp(0, 255) as u8;
                let g = ((c - 100 * uv - 208 * vv + 128) >> 8).clamp(0, 255) as u8;
                let b = ((c + 516 * uv + 128) >> 8).clamp(0, 255) as u8;
                let off = rgba_row + x * 4;
                self.rgba[off] = r;
                self.rgba[off + 1] = g;
                self.rgba[off + 2] = b;
                self.rgba[off + 3] = 0xFF;
            }
        }
    }
}

impl VideoDecoder for Indeo5Decoder {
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
        let mut br = LsbBitReader::new(packet);
        self.decode_pic_hdr(&mut br)?;
        if self.gop_invalid {
            return Err(VideoError::InvalidFormat(
                "Indeo 5 frame arrived before valid GOP header".to_owned(),
            ));
        }
        if self.planes[0].bands.is_empty() {
            return Err(VideoError::InvalidFormat(
                "Indeo 5 color planes not initialized".to_owned(),
            ));
        }

        self.switch_buffers();

        if self.frame_type == FRAMETYPE_NULL {
            return Ok(&self.rgba);
        }

        for p in 0..3 {
            let nb = self.planes[p].bands.len();
            for b in 0..nb {
                self.decode_band(&mut br, p, b)?;
            }
        }

        self.output_planes_to_rgba();
        Ok(&self.rgba)
    }
}

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
const fn ivi_tosigned(val: u32) -> i32 {
    let v = val as i32;
    -((v >> 1) ^ -(v & 1))
}

#[inline]
const fn ivi_scale_mv(mv: i32, mv_scale: i32) -> i32 {
    (mv + (mv > 0) as i32 + (mv_scale - 1)) >> mv_scale
}

fn skip_hdr_extension(br: &mut LsbBitReader<'_>) -> Result<(), VideoError> {
    loop {
        let len = br.read_bits(8)? as usize;
        if len == 0 {
            break;
        }
        br.skip_bits(len * 8)?;
    }
    Ok(())
}

fn dec_tile_data_size(br: &mut LsbBitReader<'_>) -> Result<usize, VideoError> {
    let len = if br.read_bit()? {
        let b = br.read_bits(8)? as usize;
        if b == 255 {
            br.read_bits(24)? as usize
        } else {
            b
        }
    } else {
        0
    };
    br.align_byte();
    Ok(len)
}

#[allow(clippy::too_many_arguments)]
fn decode_mb_info(
    br: &mut LsbBitReader<'_>,
    band: &mut Band,
    tile_idx: usize,
    ref_mbs: Option<&[MbInfo]>,
    frame_type: u8,
    frame_flags: u8,
    mv_scale: i32,
    mb_vlc: &super::huffman::HuffTable,
) -> Result<(), VideoError> {
    if ref_mbs.is_none() && ((band.qdelta_present && band.inherit_qdelta) || band.inherit_mv) {
        return Err(VideoError::InvalidFormat(
            "Indeo 5 band inherits MV/qdelta without reference macroblocks".to_owned(),
        ));
    }

    let tile = &mut band.tiles[tile_idx];
    let mb_size = band.mb_size;
    let blk_size = band.blk_size;
    let pitch = band.pitch;
    let aheight = band.aheight;
    let is_halfpel = band.is_halfpel;
    let buf_len = pitch * aheight;
    let blks_per_mb = if mb_size != blk_size { 4 } else { 1 };
    let row_offset = mb_size * pitch;

    let mut offs = tile.ypos * pitch + tile.xpos;
    let mut mv_x = 0i32;
    let mut mv_y = 0i32;
    let mut mb_idx = 0usize;

    let mut y = tile.ypos;
    while y < tile.ypos + tile.height {
        let mut mb_offset = offs;
        let mut x = tile.xpos;
        while x < tile.xpos + tile.width {
            let ref_mb = ref_mbs.and_then(|r| r.get(mb_idx)).copied();
            let mb = &mut tile.mbs[mb_idx];
            mb.xpos = x;
            mb.ypos = y;
            mb.buf_offs = mb_offset;

            if br.read_bit()? {
                if frame_type == FRAMETYPE_INTRA {
                    return Err(VideoError::DecodeError(
                        "empty macroblock in Indeo 5 intra frame".to_owned(),
                    ));
                }
                mb.mb_type = 1;
                mb.cbp = 0;
                mb.q_delta = if band.plane == 0 && band.band_num == 0 && (frame_flags & 8) != 0 {
                    let sym = mb_vlc.decode(br)? as u32;
                    ivi_tosigned(sym) as i8
                } else {
                    0
                };
                if band.inherit_mv
                    && let Some(rmb) = ref_mb
                {
                    if mv_scale != 0 {
                        mb.mv_x = ivi_scale_mv(rmb.mv_x, mv_scale);
                        mb.mv_y = ivi_scale_mv(rmb.mv_y, mv_scale);
                    } else {
                        mb.mv_x = rmb.mv_x;
                        mb.mv_y = rmb.mv_y;
                    }
                } else {
                    mb.mv_x = 0;
                    mb.mv_y = 0;
                }
            } else {
                mb.mb_type = if band.inherit_mv
                    && let Some(rmb) = ref_mb
                {
                    rmb.mb_type
                } else if frame_type == FRAMETYPE_INTRA {
                    0
                } else {
                    u8::from(br.read_bit()?)
                };

                mb.cbp = br.read_bits(blks_per_mb)? as u8;
                mb.q_delta = 0;
                if band.qdelta_present {
                    if band.inherit_qdelta {
                        if let Some(rmb) = ref_mb {
                            mb.q_delta = rmb.q_delta;
                        }
                    } else if mb.cbp != 0
                        || (band.plane == 0 && band.band_num == 0 && (frame_flags & 8) != 0)
                    {
                        let sym = mb_vlc.decode(br)? as u32;
                        mb.q_delta = ivi_tosigned(sym) as i8;
                    }
                }

                if mb.mb_type == 0 {
                    mb.mv_x = 0;
                    mb.mv_y = 0;
                } else if band.inherit_mv
                    && let Some(rmb) = ref_mb
                {
                    if mv_scale != 0 {
                        mb.mv_x = ivi_scale_mv(rmb.mv_x, mv_scale);
                        mb.mv_y = ivi_scale_mv(rmb.mv_y, mv_scale);
                    } else {
                        mb.mv_x = rmb.mv_x;
                        mb.mv_y = rmb.mv_y;
                    }
                } else {
                    let dy = mb_vlc.decode(br)? as u32;
                    mv_y += ivi_tosigned(dy);
                    let dx = mb_vlc.decode(br)? as u32;
                    mv_x += ivi_tosigned(dx);
                    mb.mv_x = mv_x;
                    mb.mv_y = mv_y;
                }
            }

            if mb.mb_type != 0 {
                validate_mv(
                    x, y, mb.mv_x, mb.mv_y, mb_size, pitch, aheight, buf_len, is_halfpel,
                )?;
            }

            mb_idx += 1;
            mb_offset += mb_size;
            x += mb_size;
        }
        offs += row_offset;
        y += mb_size;
    }

    br.align_byte();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_mv(
    x: usize,
    y: usize,
    mv_x: i32,
    mv_y: i32,
    mb_size: usize,
    pitch: usize,
    aheight: usize,
    buf_len: usize,
    is_halfpel: bool,
) -> Result<(), VideoError> {
    let shift = i32::from(is_halfpel);
    let dmv_x = mv_x >> shift;
    let dmv_y = mv_y >> shift;
    let cx = mv_x & shift;
    let cy = mv_y & shift;

    let rx = x as i32 + dmv_x;
    let ry = y as i32 + dmv_y;
    if rx < 0
        || ry < 0
        || rx + mb_size as i32 + cx > pitch as i32
        || ry + mb_size as i32 + cy > aheight as i32
    {
        return Err(VideoError::DecodeError(format!(
            "Indeo 5 motion vector ({mv_x}, {mv_y}) outside reference bounds"
        )));
    }
    let last_idx =
        ((ry + mb_size as i32 - 1 + cy) as usize) * pitch + (rx + mb_size as i32 - 1 + cx) as usize;
    if last_idx >= buf_len {
        return Err(VideoError::DecodeError(
            "Indeo 5 motion vector exceeds buffer length".to_owned(),
        ));
    }
    Ok(())
}

fn decode_tile_blocks(
    br: &mut LsbBitReader<'_>,
    band: &mut Band,
    tile_idx: usize,
    dst_idx: usize,
    ref_idx: usize,
    rvmap: &RvMapDesc,
) -> Result<(), VideoError> {
    let blk_size = band.blk_size;
    let mb_size = band.mb_size;
    let pitch = band.pitch;
    let aheight = band.aheight;
    let is_halfpel = band.is_halfpel;
    let transform = band.transform;
    let glob_quant = band.glob_quant;
    let quant_mat = band.quant_mat;
    let num_blocks = if mb_size != blk_size { 4 } else { 1 };
    let num_coeffs = blk_size * blk_size;
    let col_mask = blk_size - 1;
    let scan = transform.scan();
    let blk_vlc = band.blk_vlc.table(true);
    let mbs = band.tiles[tile_idx].mbs.as_slice();
    let bufs = &mut band.bufs;

    let mut prev_dc = 0i32;

    for mb in mbs {
        let is_intra = mb.mb_type == 0;
        let mut cbp = mb.cbp;
        let mut buf_offs = mb.buf_offs;

        let q_idx = (glob_quant + mb.q_delta as i32).clamp(0, 23) as usize;
        let quant = Band::scale_quant_val(blk_size, quant_mat, is_intra, q_idx);
        let base_tab = Band::base_quant_table(blk_size, quant_mat, is_intra);

        let (mv_x, mv_y, mc_type) = if is_intra {
            (0i32, 0i32, 0u8)
        } else if is_halfpel {
            let mt = (((mb.mv_y & 1) << 1) | (mb.mv_x & 1)) as u8;
            (mb.mv_x >> 1, mb.mv_y >> 1, mt)
        } else {
            (mb.mv_x, mb.mv_y, 0u8)
        };

        for blk in 0..num_blocks {
            if (blk & 1) != 0 {
                buf_offs += blk_size;
            } else if blk == 2 {
                buf_offs -= blk_size;
                buf_offs += blk_size * pitch;
            }

            let min_size = (blk_size - 1) * pitch + blk_size;
            let avail = (pitch * aheight).saturating_sub(buf_offs);
            if min_size > avail {
                return Err(VideoError::DecodeError(
                    "Indeo 5 block offset out of bounds".to_owned(),
                ));
            }

            if (cbp & 1) != 0 {
                let mut trvec = [0i32; 64];
                let mut col_flags = [0u8; 8];
                let mut scan_pos: i32 = -1;
                let mut last_sym = rvmap.eob_sym;

                while scan_pos <= num_coeffs as i32 {
                    let sym = blk_vlc.decode(br)?;
                    last_sym = sym;
                    if sym == rvmap.eob_sym {
                        break;
                    }
                    let (run, mut val) = if sym == rvmap.esc_sym {
                        let r = blk_vlc.decode(br)? as i32 + 1;
                        let lo = blk_vlc.decode(br)? as u32;
                        let hi = blk_vlc.decode(br)? as u32;
                        (r, ivi_tosigned((hi << 6) | lo))
                    } else {
                        (
                            rvmap.runtab[sym as usize] as i32,
                            rvmap.valtab[sym as usize] as i32,
                        )
                    };

                    scan_pos += run;
                    if scan_pos < 0 || scan_pos >= num_coeffs as i32 {
                        break;
                    }
                    let pos = scan[scan_pos as usize] as usize;
                    let q = ((base_tab[pos] as u32) * quant) >> 9;
                    if q > 1 {
                        let q_i = q as i32;
                        let sign = if val < 0 { -1 } else { 1 };
                        val = val * q_i + sign * (((q_i ^ 1) - 1) >> 1);
                    }
                    trvec[pos] = val;
                    if val != 0 {
                        col_flags[pos & col_mask] = 1;
                    }
                }

                if scan_pos < 0 || (scan_pos >= num_coeffs as i32 && last_sym != rvmap.eob_sym) {
                    return Err(VideoError::DecodeError(
                        "corrupt Indeo 5 RLE block data".to_owned(),
                    ));
                }

                if is_intra && transform.is_2d() {
                    prev_dc = prev_dc.wrapping_add(trvec[0]);
                    trvec[0] = prev_dc;
                    if prev_dc != 0 {
                        col_flags[0] = 1;
                    }
                }

                let dst_buf = &mut bufs[dst_idx];
                match transform {
                    TransformKind::Slant8x8 => {
                        dsp::inverse_slant_8x8(&trvec, dst_buf, buf_offs, pitch, &col_flags);
                    }
                    TransformKind::Slant4x4 => {
                        dsp::inverse_slant_4x4(&trvec, dst_buf, buf_offs, pitch, &col_flags);
                    }
                    TransformKind::RowSlant8 => {
                        dsp::row_slant_8x8(&trvec, dst_buf, buf_offs, pitch);
                    }
                    TransformKind::ColSlant8 => {
                        dsp::col_slant_8x8(&trvec, dst_buf, buf_offs, pitch, &col_flags);
                    }
                    TransformKind::PutPixels8x8 => {
                        dsp::put_pixels_8x8(&trvec, dst_buf, buf_offs, pitch);
                    }
                }

                if !is_intra {
                    apply_band_mc(
                        bufs, dst_idx, ref_idx, buf_offs, mv_x, mv_y, pitch, aheight, blk_size,
                        mc_type, true,
                    )?;
                }
            } else if is_intra {
                let dst_buf = &mut bufs[dst_idx];
                match transform {
                    TransformKind::Slant8x8 | TransformKind::Slant4x4 => {
                        dsp::dc_slant_2d(prev_dc, dst_buf, buf_offs, pitch, blk_size);
                    }
                    TransformKind::RowSlant8 => {
                        dsp::dc_row_slant(prev_dc, dst_buf, buf_offs, pitch, blk_size);
                    }
                    TransformKind::ColSlant8 => {
                        dsp::dc_col_slant(prev_dc, dst_buf, buf_offs, pitch, blk_size);
                    }
                    TransformKind::PutPixels8x8 => {
                        dsp::put_dc_pixel_8x8(prev_dc, dst_buf, buf_offs, pitch);
                    }
                }
            } else {
                apply_band_mc(
                    bufs, dst_idx, ref_idx, buf_offs, mv_x, mv_y, pitch, aheight, blk_size,
                    mc_type, false,
                )?;
            }

            cbp >>= 1;
        }
    }

    br.align_byte();
    Ok(())
}

fn process_empty_tile(
    band: &mut Band,
    tile_idx: usize,
    ref_mbs: Option<&[MbInfo]>,
    dst_idx: usize,
    ref_idx: usize,
    mv_scale: i32,
) -> Result<(), VideoError> {
    let mb_size = band.mb_size;
    let blk_size = band.blk_size;
    let pitch = band.pitch;
    let aheight = band.aheight;
    let buf_len = pitch * aheight;
    let is_halfpel = band.is_halfpel;
    let clear_first = !band.qdelta_present && band.plane == 0 && band.band_num == 0;
    let glob_quant = band.glob_quant as i8;
    let inherit_qdelta = band.inherit_qdelta;
    let inherit_mv = band.inherit_mv;

    let tile = &mut band.tiles[tile_idx];
    let tile_xpos = tile.xpos;
    let tile_ypos = tile.ypos;
    let tile_w = tile.width;
    let tile_h = tile.height;
    let row_offset = mb_size * pitch;
    let mut offs = tile_ypos * pitch + tile_xpos;
    let mut need_mc = false;
    let mut mb_idx = 0usize;

    let mut y = tile_ypos;
    while y < tile_ypos + tile_h {
        let mut mb_offset = offs;
        let mut x = tile_xpos;
        while x < tile_xpos + tile_w {
            let mb = &mut tile.mbs[mb_idx];
            mb.xpos = x;
            mb.ypos = y;
            mb.buf_offs = mb_offset;
            mb.mb_type = 1;
            mb.cbp = 0;

            if clear_first {
                mb.q_delta = glob_quant;
                mb.mv_x = 0;
                mb.mv_y = 0;
            }
            if let Some(rmb) = ref_mbs.and_then(|r| r.get(mb_idx)) {
                if inherit_qdelta {
                    mb.q_delta = rmb.q_delta;
                }
                if inherit_mv {
                    if mv_scale != 0 {
                        mb.mv_x = ivi_scale_mv(rmb.mv_x, mv_scale);
                        mb.mv_y = ivi_scale_mv(rmb.mv_y, mv_scale);
                    } else {
                        mb.mv_x = rmb.mv_x;
                        mb.mv_y = rmb.mv_y;
                    }
                    need_mc |= mb.mv_x != 0 || mb.mv_y != 0;
                    validate_mv(
                        x, y, mb.mv_x, mb.mv_y, mb_size, pitch, aheight, buf_len, is_halfpel,
                    )?;
                }
            }
            mb_idx += 1;
            mb_offset += mb_size;
            x += mb_size;
        }
        offs += row_offset;
        y += mb_size;
    }

    if inherit_mv && need_mc {
        let num_blocks = if mb_size != blk_size { 4 } else { 1 };
        let mbs = band.tiles[tile_idx].mbs.as_slice();
        let bufs = &mut band.bufs;
        for mb in mbs {
            let (mv_x, mv_y, mc_type) = if is_halfpel {
                let mt = (((mb.mv_y & 1) << 1) | (mb.mv_x & 1)) as u8;
                (mb.mv_x >> 1, mb.mv_y >> 1, mt)
            } else {
                (mb.mv_x, mb.mv_y, 0u8)
            };
            for blk in 0..num_blocks {
                let boffs =
                    mb.buf_offs + blk_size * ((blk & 1) + usize::from((blk & 2) != 0) * pitch);
                apply_band_mc(
                    bufs, dst_idx, ref_idx, boffs, mv_x, mv_y, pitch, aheight, blk_size, mc_type,
                    false,
                )?;
            }
        }
    } else if dst_idx != ref_idx {
        let (dst, src) = borrow_two_mut(&mut band.bufs, dst_idx, ref_idx);
        for row in 0..tile_h {
            let s_off = (tile_ypos + row) * pitch + tile_xpos;
            dst[s_off..s_off + tile_w].copy_from_slice(&src[s_off..s_off + tile_w]);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_band_mc(
    bufs: &mut [Vec<i16>; 3],
    dst_idx: usize,
    ref_idx: usize,
    dst_offs: usize,
    mv_x: i32,
    mv_y: i32,
    pitch: usize,
    aheight: usize,
    blk_size: usize,
    mc_type: u8,
    add_delta: bool,
) -> Result<(), VideoError> {
    let ref_offs_i = dst_offs as i64 + (mv_y as i64) * (pitch as i64) + (mv_x as i64);
    let buf_size = pitch * aheight;
    let min_size = pitch * (blk_size - 1) + blk_size;
    let ref_extra = usize::from(mc_type > 1) * pitch + usize::from((mc_type & 1) != 0);
    if ref_offs_i < 0
        || dst_offs + min_size > buf_size
        || (ref_offs_i as usize) + min_size + ref_extra > buf_size
    {
        return Err(VideoError::DecodeError(
            "Indeo 5 MC reference offset out of bounds".to_owned(),
        ));
    }
    let ref_offs = ref_offs_i as usize;
    if dst_idx == ref_idx {
        let copy = bufs[ref_idx].clone();
        dsp::mc_block(
            &mut bufs[dst_idx],
            dst_offs,
            &copy,
            ref_offs,
            pitch,
            blk_size,
            mc_type,
            add_delta,
        );
    } else {
        let (dst, src) = borrow_two_mut(bufs, dst_idx, ref_idx);
        dsp::mc_block(
            dst, dst_offs, src, ref_offs, pitch, blk_size, mc_type, add_delta,
        );
    }
    Ok(())
}

fn borrow_two_mut(
    bufs: &mut [Vec<i16>; 3],
    dst_idx: usize,
    ref_idx: usize,
) -> (&mut [i16], &[i16]) {
    debug_assert_ne!(dst_idx, ref_idx);
    if dst_idx < ref_idx {
        let (left, right) = bufs.split_at_mut(ref_idx);
        (&mut left[dst_idx], &right[0])
    } else {
        let (left, right) = bufs.split_at_mut(dst_idx);
        (&mut right[0], &left[ref_idx])
    }
}

fn output_single_plane(plane: &Plane, buf_idx: usize, dst: &mut [u8]) {
    let band = &plane.bands[0];
    let src = &band.bufs[buf_idx];
    let pitch = band.pitch;
    let w = plane.width;
    for y in 0..plane.height {
        let s_row = &src[y * pitch..y * pitch + w];
        let d_row = &mut dst[y * w..y * w + w];
        for (d, &s) in d_row.iter_mut().zip(s_row.iter()) {
            *d = (s as i32 + 128).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use openkor_vfs::HostFs;

    use super::*;
    use crate::video::avi::AviDemuxer;

    #[test]
    fn rejects_protected_transparency_and_corrupt_bitstreams() {
        let mut dec = Indeo5Decoder::new(640, 480).unwrap();

        // Invalid magic (0x00 instead of 0x1F).
        assert!(dec.decode_frame(&[0x00, 0x00, 0x00, 0x00]).is_err());

        // Valid intra header (magic=0x1F, ftype=0, fnum=0) with gop_flags = 0x20 (protected).
        let protected = [0x1F, 0x00, 0x20, 0x11, 0x22, 0x33, 0x44, 0x00];
        assert!(matches!(
            dec.decode_frame(&protected),
            Err(VideoError::UnsupportedFeature(_))
        ));

        // Valid intra header with gop_flags = 0x08 (transparency).
        let transp = [0x1F, 0x00, 0x08, 0x00, 0x00];
        assert!(matches!(
            dec.decode_frame(&transp),
            Err(VideoError::UnsupportedFeature(_))
        ));

        // Empty packet is a safe no-op returning current buffer.
        assert_eq!(dec.decode_frame(&[]).unwrap().len(), 640 * 480 * 4);
    }

    #[test]
    fn decodes_multi_tile_band_with_empty_tile_followed_by_unsized_nonempty_tile() {
        let mut dec = Indeo5Decoder::new(32, 16).unwrap();
        let cfg = PicConfig {
            pic_width: 32,
            pic_height: 16,
            chroma_width: 8,
            chroma_height: 4,
            tile_width: 16,
            tile_height: 16,
            luma_bands: 1,
            chroma_bands: 1,
        };
        dec.init_planes(cfg).unwrap();
        dec.planes[0].bands[0].mb_size = 16;
        dec.planes[0].bands[0].blk_size = 8;
        dec.planes[0].bands[0].transform = TransformKind::Slant8x8;
        dec.planes[1].bands[0].mb_size = 4;
        dec.planes[1].bands[0].blk_size = 4;
        dec.planes[2].bands[0].mb_size = 4;
        dec.planes[2].bands[0].blk_size = 4;
        dec.init_tiles(16, 16).unwrap();
        assert_eq!(dec.planes[0].bands[0].tiles.len(), 2);

        // Pre-fill ref buffer so empty tile 0 copies a distinct value (77),
        // while non-empty intra tile 1 with cbp=0 overwrites with DC=0.
        dec.frame_type = FRAMETYPE_INTRA;
        dec.dst_buf = 0;
        dec.ref_buf = 1;
        dec.planes[0].bands[0].ensure_buf(0);
        dec.planes[0].bands[0].ensure_buf(1);
        dec.planes[0].bands[0].bufs[1].fill(77);
        dec.planes[0].bands[0].bufs[0].fill(-1);

        // Byte 0: band_flags=0; Byte 1: checksum=0, glob_quant=0;
        // Byte 2: tile 0 is_empty=1 (+ align_byte);
        // Byte 3: tile 1 is_empty=0, has_size=0 (+ align_byte in dec_tile_data_size);
        // Byte 4: tile 1 MB empty=0, intra cbp=0 (+ align_byte).
        let data = [0x00u8, 0x00, 0x01, 0x00, 0x00];
        let mut br = LsbBitReader::new(&data);
        dec.decode_band(&mut br, 0, 0).unwrap();

        let pitch = dec.planes[0].bands[0].pitch;
        let dst = &dec.planes[0].bands[0].bufs[0];
        assert_eq!(dst[0], 77, "empty tile 0 must copy from ref buffer");
        assert_eq!(
            dst[16], 0,
            "non-empty tile 1 must decode after empty tile alignment"
        );
        assert_eq!(dst[15 * pitch + 16], 0);
    }

    #[test]
    fn decodes_all_seven_retail_bne_clips_matching_ffmpeg_pixels() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("TRirr.bne").is_file() {
            return;
        }
        let vfs = HostFs::with_root(&game_dir);
        let clips = [
            "TRirr.bne",
            "TRw.bne",
            "TRw1.bne",
            "trbn.bne",
            "trml.bne",
            "trmm.bne",
            "trp.bne",
        ];

        for name in clips {
            let mut avi = AviDemuxer::open_vfs(&vfs, name).unwrap();
            let v = avi.video_info();
            let mut dec = Indeo5Decoder::new(v.width, v.height).unwrap();
            let mut pkt = Vec::new();
            let mut decoded_yuv: Vec<Vec<u8>> = Vec::with_capacity(v.frame_count);

            for i in 0..v.frame_count {
                avi.read_video_frame(i, &mut pkt).unwrap();
                let rgba = dec.decode_frame(&pkt).unwrap();
                assert_eq!(rgba.len(), (v.width * v.height * 4) as usize, "{name} f{i}");
                let mut yuv =
                    Vec::with_capacity(dec.y_plane.len() + dec.u_plane.len() + dec.v_plane.len());
                yuv.extend_from_slice(&dec.y_plane);
                yuv.extend_from_slice(&dec.u_plane);
                yuv.extend_from_slice(&dec.v_plane);
                decoded_yuv.push(yuv);
            }

            // Cross-check bit-exact YUV410P planes against FFmpeg when available on PATH.
            let full_path = game_dir.join(name);
            let Ok(out) = std::process::Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-i",
                    full_path.to_str().unwrap(),
                    "-fps_mode",
                    "passthrough",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv410p",
                    "pipe:1",
                ])
                .output()
            else {
                continue;
            };
            assert!(
                out.status.success(),
                "ffmpeg failed on {name}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let frame_bytes = decoded_yuv[0].len();
            let ff_count = out.stdout.len() / frame_bytes;
            let mut ff_idx = 0usize;
            let mut pkt_check = Vec::new();
            for (i, got) in decoded_yuv.iter().enumerate() {
                avi.read_video_frame(i, &mut pkt_check).unwrap();
                let is_null = pkt_check.is_empty()
                    || ((pkt_check[0] & 0x1F) == 0x1F && ((pkt_check[0] >> 5) & 7) == 4);
                if is_null && ff_count < v.frame_count {
                    continue;
                }
                assert!(ff_idx < ff_count, "{name}: ff_idx overflow at frame {i}");
                let want = &out.stdout[ff_idx * frame_bytes..(ff_idx + 1) * frame_bytes];
                ff_idx += 1;
                assert_eq!(
                    got.as_slice(),
                    want,
                    "{name} frame {i}: YUV410P output diverged from FFmpeg"
                );
            }
            assert_eq!(ff_idx, ff_count, "{name}: frame count sync mismatch");
        }
    }
}
