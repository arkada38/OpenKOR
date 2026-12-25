//! Pure-Rust 2D UI renderer (`UiRenderer`) and lazy `BTreeMap`-backed retail `.res`
//! asset bank submitting [`openkor_ui::UiDrawList`] batches directly into
//! [`RenderEngine::draw_2d_quads_scissored`] with all 9 retail `.fon`/`.sft` bitmap fonts,
//! retail `.txr`/`.msk` sprites (`COMMON/esc16.RES`, `COMMON/ind16.RES`, `LOAD.RES`),
//! and a built-in 8×8 fallback atlas (zero new WGSL shaders).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use openkor_formats::cp1251::encode_cp1251;
use openkor_formats::font::{BitmapFont, FonFont, SftFont, load_font};
use openkor_formats::plm::{Palette256, parse_plm};
use openkor_formats::png::decode_png_rgba8;
use openkor_formats::scene_res::{SceneResFile, parse_scene_res, resolve_scene_res_path};
use openkor_formats::txr::TxrPixelFormat;
use openkor_ui::{
    LogicalCanvas, TextAlign, TextBaseline, UiColor, UiDrawCmd, UiDrawList, UiFontId, UiImageRef,
    UiPackId, normalize_res_asset_name,
};
use openkor_vfs::Vfs;

use crate::dev_menu_font8x16::DEV_MENU_FONT_8X16;
use crate::engine::RenderEngine;
use crate::formats_upload::{
    upload_fon_atlas, upload_msk, upload_msk_with_space, upload_sft_atlas, upload_txr,
};
use crate::math::letterbox_rect;
use crate::types::{
    Draw2DBatchDesc, FilterMode, Quad2DSource, RenderError, Rgba8MipLevel, ScissorRect,
    TextureColorSpace, TextureId, Vertex2D,
};

const ALL_RETAIL_FONTS: [UiFontId; 9] = [
    UiFontId::MenuSft,
    UiFontId::D1Sft,
    UiFontId::MenuFon,
    UiFontId::LargeFon,
    UiFontId::MenuBlkFon,
    UiFontId::IconFon,
    UiFontId::MatrixFon,
    UiFontId::Matrix1Fon,
    UiFontId::Matrix2Fon,
];

#[derive(Debug, Clone, Copy)]
struct UploadedImage {
    texture: TextureId,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Copy)]
enum PackEntryRef {
    Texture(usize),
    Mask(usize),
}

struct LoadedResPack {
    raw: Vec<u8>,
    parsed: SceneResFile,
    local_palette: Option<Palette256>,
    index: BTreeMap<String, PackEntryRef>,
}

impl LoadedResPack {
    fn from_bytes(raw: Vec<u8>) -> Option<Self> {
        let parsed = parse_scene_res(&raw).ok()?;
        let local_palette = parsed.palette_files.first().and_then(|p| {
            let range = p.payload.as_ref()?;
            parse_plm(raw.get(range.clone())?).ok().map(|f| f.palette)
        });
        let mut index = BTreeMap::new();
        for (i, tf) in parsed.texture_files.iter().enumerate() {
            if tf.payload.is_some() {
                index.insert(normalize_res_asset_name(&tf.name), PackEntryRef::Texture(i));
            }
        }
        for (i, mf) in parsed.mask_files.iter().enumerate() {
            if mf.payload.is_some() {
                index.insert(normalize_res_asset_name(&mf.name), PackEntryRef::Mask(i));
            }
        }
        Some(Self {
            raw,
            parsed,
            local_palette,
            index,
        })
    }
}

enum FontAtlas {
    Sft {
        texture: TextureId,
        atlas_w: f32,
        atlas_h: f32,
        font: SftFont,
    },
    Fon {
        texture: TextureId,
        atlas_w: f32,
        atlas_h: f32,
        font: Box<FonFont>,
    },
    Mono8x16 {
        texture: TextureId,
    },
}

type BatchKey = (Quad2DSource, bool, FilterMode, bool);

#[derive(Clone, Copy)]
struct TextLayout {
    x: f32,
    y: f32,
    scale: f32,
    color: UiColor,
    align: TextAlign,
    baseline: TextBaseline,
    max_width: Option<f32>,
}

impl FontAtlas {
    fn texture(&self) -> TextureId {
        match self {
            Self::Sft { texture, .. } | Self::Fon { texture, .. } | Self::Mono8x16 { texture } => {
                *texture
            }
        }
    }

    /// Returns `true` when the atlas carries pre-colored retail RGBA art (16-bit/truecolor `.fon`
    /// such as `matrix*.fon`, `menublk.fon`, `icon.fon`) that must not be tinted by palette indices
    /// (`Font_DrawText` D3D blit path). 8-bit indexed front-end `.fon`
    /// fonts (`MENU.FON`, `LARGE.FON`) render as 1-bit palette-colored masks and accept tint.
    fn is_native_color(&self) -> bool {
        matches!(self, Self::Fon { font, .. } if font.atlas.format != TxrPixelFormat::Index8)
    }

    fn line_height(&self) -> f32 {
        match self {
            Self::Sft { font, .. } => f32::from(font.height.max(1)),
            Self::Fon { font, .. } => f32::from(font.height.max(1)),
            Self::Mono8x16 { .. } => 16.0,
        }
    }

    /// Horizontal advance of a single CP1251 byte (or default char width for `None` / space),
    /// matching retail `Font::GetGlyphWidth` .
    fn glyph_advance(&self, byte: Option<u8>, scale: f32) -> f32 {
        let w = match self {
            Self::Sft { font, .. } => {
                let def = f32::from(font.default_width.max(1));
                match byte {
                    Some(b) if b != b' ' && font.is_proportional => font
                        .glyph_advance(u16::from(b))
                        .map(f32::from)
                        .unwrap_or(def),
                    _ => def,
                }
            }
            Self::Fon { font, .. } => {
                let def = f32::from(font.default_width.max(1));
                match byte {
                    Some(b) if b != b' ' => {
                        let adv = f32::from(font.widths[b as usize]);
                        if adv > 0.0 { adv } else { def }
                    }
                    _ => def,
                }
            }
            Self::Mono8x16 { .. } => 8.0,
        };
        w * scale
    }

    /// Computes retail `TextField_Draw` (`SpriteTextBox.cpp:70-86`) horizontal scroll skip index
    /// and `(caret_offset_px, caret_width_px)` so the caret stays within `avail_w`.
    fn edit_scroll_layout(
        &self,
        cp1251: &[u8],
        cursor: usize,
        avail_w: f32,
        scale: f32,
    ) -> (usize, f32, f32) {
        let cur = cursor.min(cp1251.len());
        let caret_w = self
            .glyph_advance(cp1251.get(cur).copied(), scale)
            .max(4.0 * scale);
        let mut caret_off = self.measure_width(&cp1251[..cur], scale);
        let mut skip = 0usize;
        if avail_w > 0.0 {
            while caret_off + caret_w > avail_w && skip < cur {
                skip += 1;
                caret_off = self.measure_width(&cp1251[skip..cur], scale);
            }
        }
        (skip, caret_off, caret_w)
    }

    /// Exact retail `Font_TextWidth` (`src/engine/framework.cpp:882-900`): widest line across `\n`,
    /// summing `widths[c]` WITHOUT subtracting `pre_offsets[c]`.
    fn measure_width(&self, cp1251: &[u8], scale: f32) -> f32 {
        match self {
            Self::Sft { font, .. } => {
                let def = f32::from(font.default_width.max(1));
                if !font.is_proportional {
                    let mut widest = 0usize;
                    let mut cur = 0usize;
                    for &b in cp1251 {
                        if b == b'\n' {
                            widest = widest.max(cur);
                            cur = 0;
                        } else {
                            cur += 1;
                        }
                    }
                    return (widest.max(cur) as f32) * def * scale;
                }
                let mut widest = 0.0_f32;
                let mut w = 0.0_f32;
                for &b in cp1251 {
                    if b == b'\n' {
                        widest = widest.max(w);
                        w = 0.0;
                    } else {
                        let adv = font
                            .glyph_advance(u16::from(b))
                            .map(f32::from)
                            .unwrap_or(def);
                        w += adv;
                    }
                }
                widest.max(w) * scale
            }
            Self::Fon { font, .. } => {
                let mut widest = 0.0_f32;
                let mut w = 0.0_f32;
                for &b in cp1251 {
                    if b == b'\n' {
                        widest = widest.max(w);
                        w = 0.0;
                    } else {
                        w += f32::from(font.widths[b as usize]);
                    }
                }
                widest.max(w) * scale
            }
            Self::Mono8x16 { .. } => {
                let mut widest = 0usize;
                let mut cur = 0usize;
                for &b in cp1251 {
                    if b == b'\n' {
                        widest = widest.max(cur);
                        cur = 0;
                    } else {
                        cur += 1;
                    }
                }
                (widest.max(cur) as f32) * 8.0 * scale
            }
        }
    }

    /// Emits quads for `cp1251` matching `Font_DrawText` (`src/engine/framework.cpp:4630-4705`),
    /// with Deviation DEV-020 per-line `max_width` clipping:
    /// - `pre_offsets[c]` shifts `pen_x` left before drawing;
    /// - `.fon` source and dest quad width is `(adv - 1).max(1).min(default_width)` (half-open DDraw rect);
    /// - `pen_x` advances by `+adv` (net `adv - pre`);
    /// - `\n` returns to line start, clears `line_clipped`, and advances `y` by `line_height * scale`;
    /// - `max_width` clips the rest of the current line when `adv * scale >= rem_w` (Deviation DEV-020:
    ///   retail broke out of the whole string, dropping subsequent `\n`-separated lines)
    ///   and updates `rem_w += (pre - adv) * scale`.
    fn push_text_quads(&self, out: &mut Vec<Vertex2D>, cp1251: &[u8], layout: TextLayout) {
        let TextLayout {
            x,
            y,
            scale,
            color,
            align,
            baseline,
            max_width,
        } = layout;
        let total_w = self.measure_width(cp1251, scale);
        let align_w = max_width.map_or(total_w, |mw| total_w.min(mw));
        let snap_int = (scale - scale.round()).abs() < 1e-3;
        let line_start_x = match align {
            TextAlign::Left => x,
            TextAlign::Center => x - align_w * 0.5,
            TextAlign::Right => x - align_w,
        };
        let line_start_x = if snap_int {
            line_start_x.round()
        } else {
            line_start_x
        };
        let draw_color = if self.is_native_color() {
            UiColor::rgba(255, 255, 255, color.a)
        } else {
            color
        };
        let lh = self.line_height() * scale;
        let mut pen_x = line_start_x;
        let mut pen_y = if snap_int { y.round() } else { y };
        let mut rem_w = max_width;
        let mut line_clipped = false;

        for &byte in cp1251 {
            if byte == b'\n' {
                pen_x = line_start_x;
                rem_w = max_width;
                pen_y += lh;
                line_clipped = false;
                continue;
            }
            if line_clipped {
                // Deviation DEV-020: skip only the overflowed tail of the current line until '\n'.
                continue;
            }
            match self {
                Self::Fon {
                    atlas_w,
                    atlas_h,
                    font,
                    ..
                } => {
                    let pre = f32::from(font.pre_offsets[byte as usize]);
                    let adv = f32::from(font.widths[byte as usize]);
                    pen_x -= pre * scale;
                    if let Some(rw) = rem_w
                        && adv * scale >= rw
                    {
                        line_clipped = true;
                        continue;
                    }
                    let draw_w_px = f32::from(
                        font.widths[byte as usize]
                            .saturating_sub(1)
                            .max(1)
                            .min(font.default_width.max(1)),
                    );
                    let cell_h = f32::from(font.height.max(1));
                    let (ox, oy) = font.glyph_atlas_origin(byte);
                    let u0 = (ox as f32) / *atlas_w;
                    let v0 = (oy as f32) / *atlas_h;
                    let u1 = ((ox as f32) + draw_w_px) / *atlas_w;
                    let v1 = ((oy as f32) + cell_h) / *atlas_h;
                    let y0 = match baseline {
                        TextBaseline::Top => pen_y,
                        TextBaseline::Bottom => pen_y - cell_h * scale,
                    };
                    if draw_w_px > 0.0 && u1 > u0 && v1 > v0 {
                        push_quad_clamped(
                            out,
                            [pen_x, y0, pen_x + draw_w_px * scale, y0 + cell_h * scale],
                            [u0, v0, u1, v1],
                            uv_clamp_spec(u0, v0, u1, v1, *atlas_w, *atlas_h),
                            draw_color,
                        );
                    }
                    pen_x += adv * scale;
                    if let Some(ref mut rw) = rem_w {
                        *rw += (pre - adv) * scale;
                    }
                }
                Self::Sft {
                    atlas_w,
                    atlas_h,
                    font,
                    ..
                } => {
                    let code = u16::from(byte);
                    let cell_w = f32::from(font.default_width.max(1));
                    let cell_h = f32::from(font.height.max(1));
                    let adv = font.glyph_advance(code).map(f32::from).unwrap_or(cell_w);
                    if let Some(rw) = rem_w
                        && adv * scale >= rw
                    {
                        line_clipped = true;
                        continue;
                    }
                    if code >= font.first_char && code <= font.last_char {
                        let idx = (code - font.first_char) as u32;
                        let col = (idx % 16) as f32;
                        let row = (idx / 16) as f32;
                        let u0 = (col * cell_w) / *atlas_w;
                        let v0 = (row * cell_h) / *atlas_h;
                        let u1 = ((col + 1.0) * cell_w) / *atlas_w;
                        let v1 = ((row + 1.0) * cell_h) / *atlas_h;
                        let y0 = match baseline {
                            TextBaseline::Top => pen_y,
                            TextBaseline::Bottom => pen_y - cell_h * scale,
                        };
                        push_quad_clamped(
                            out,
                            [pen_x, y0, pen_x + cell_w * scale, y0 + cell_h * scale],
                            [u0, v0, u1, v1],
                            uv_clamp_spec(u0, v0, u1, v1, *atlas_w, *atlas_h),
                            draw_color,
                        );
                    }
                    pen_x += adv * scale;
                    if let Some(ref mut rw) = rem_w {
                        *rw -= adv * scale;
                    }
                }
                Self::Mono8x16 { .. } => {
                    let adv = 8.0_f32;
                    if let Some(rw) = rem_w
                        && adv * scale >= rw
                    {
                        line_clipped = true;
                        continue;
                    }
                    let col = (byte % 16) as f32;
                    let row = (byte / 16) as f32;
                    let u0 = (col * 8.0) / 128.0;
                    let v0 = (row * 16.0) / 256.0;
                    let u1 = ((col + 1.0) * 8.0) / 128.0;
                    let v1 = ((row + 1.0) * 16.0) / 256.0;
                    let y0 = match baseline {
                        TextBaseline::Top => pen_y,
                        TextBaseline::Bottom => pen_y - 16.0 * scale,
                    };
                    if byte >= 32 {
                        push_quad_clamped(
                            out,
                            [pen_x, y0, pen_x + 8.0 * scale, y0 + 16.0 * scale],
                            [u0, v0, u1, v1],
                            uv_clamp_spec(u0, v0, u1, v1, 128.0, 256.0),
                            draw_color,
                        );
                    }
                    pen_x += adv * scale;
                    if let Some(ref mut rw) = rem_w {
                        *rw -= adv * scale;
                    }
                }
            }
        }
    }
}

/// Pure-Rust 2D UI asset bank and [`UiDrawList`] submitter.
pub struct UiRenderer {
    fallback_tex: TextureId,
    fonts: BTreeMap<UiFontId, FontAtlas>,
    common_palette: Option<Palette256>,
    packs: BTreeMap<UiPackId, LoadedResPack>,
    vfs: Option<Arc<dyn Vfs>>,
    uploaded_images: BTreeMap<UiPackId, BTreeMap<String, Option<UploadedImage>>>,
    uploaded_srgb_masks: BTreeMap<UiPackId, BTreeMap<String, Option<UploadedImage>>>,
    /// Single reusable GPU texture slot for `UiDrawCmd::IndexedImage` (`(key, w, h, tex)`).
    dynamic_indexed_tex: Option<(u64, u32, u32, TextureId)>,
    vert_scratch: Vec<Vertex2D>,
}

impl UiRenderer {
    /// Creates a [`UiRenderer`] with the built-in 256-glyph CP1251 8×16 bitmap font atlas
    /// (`dev_menu_font8x16`, zero external files required).
    pub fn new(engine: &mut RenderEngine) -> Result<Self, RenderError> {
        let fallback_tex = upload_dev_menu_font_8x16(engine)?;
        let mut fonts = BTreeMap::new();
        fonts.insert(
            UiFontId::Mono8x16,
            FontAtlas::Mono8x16 {
                texture: fallback_tex,
            },
        );
        Ok(Self {
            fallback_tex,
            fonts,
            common_palette: None,
            packs: BTreeMap::new(),
            vfs: None,
            uploaded_images: BTreeMap::new(),
            uploaded_srgb_masks: BTreeMap::new(),
            dynamic_indexed_tex: None,
            vert_scratch: Vec::with_capacity(1024),
        })
    }

    /// Loads available retail bitmap fonts (`MENU.SFT`, `D1.SFT`, `MENU.FON`, `LARGE.FON`,
    /// `menublk.fon`, `icon.fon`, `matrix.fon`, `matrix1.fon`, `matrix2.fon`), `COMMON/COMMON.RES`
    /// shared palette, and indexes retail UI `.res` packs (`COMMON/esc16.RES`, `COMMON/ind16.RES`,
    /// `LOAD.RES`) via [`Vfs`]. Individual `.txr`/`.msk` entries are decoded and uploaded lazily on
    /// first draw. Missing optional assets fall back cleanly without failing.
    pub fn load_retail_assets(&mut self, engine: &mut RenderEngine, vfs: &dyn Vfs) {
        // Destroy any previously uploaded pack images before replacing packs to prevent GPU leaks.
        for img in self
            .uploaded_images
            .values()
            .flat_map(|pack| pack.values())
            .flatten()
        {
            if img.texture.is_valid() {
                engine.destroy_texture(img.texture);
            }
        }
        self.uploaded_images.clear();
        for img in self
            .uploaded_srgb_masks
            .values()
            .flat_map(|pack| pack.values())
            .flatten()
        {
            if img.texture.is_valid() {
                engine.destroy_texture(img.texture);
            }
        }
        self.uploaded_srgb_masks.clear();
        if let Some((_, _, _, tex)) = self.dynamic_indexed_tex.take()
            && tex.is_valid()
        {
            engine.destroy_texture(tex);
        }
        self.packs.clear();

        for font_id in ALL_RETAIL_FONTS {
            if let Some(filename) = font_id.vfs_filename() {
                self.try_load_font(engine, vfs, font_id, filename);
            }
        }
        self.common_palette = load_common_palette(vfs);
        for pack_id in [UiPackId::Esc16, UiPackId::Ind16, UiPackId::Load] {
            let resolved = resolve_ui_pack_path(vfs, pack_id);
            if let Ok(raw) = vfs.read(&resolved)
                && let Some(pack) = LoadedResPack::from_bytes(raw)
            {
                self.packs.insert(pack_id, pack);
            }
        }
    }

    /// Returns native `(width, height)` for an indexed retail image (uploading it if needed).
    pub fn resolve_image_size(
        &mut self,
        engine: &mut RenderEngine,
        image: &UiImageRef,
    ) -> Option<(u32, u32)> {
        self.get_or_upload_image(engine, image)
            .map(|u| (u.width, u.height))
    }

    /// Attaches a [`Vfs`] handle so [`UiPackId::VfsPng`] thumbnails (e.g.
    /// `vehicles/<id>/preview.png`) can be decoded and uploaded lazily on first draw.
    pub fn set_vfs(&mut self, vfs: Arc<dyn Vfs>) {
        self.vfs = Some(vfs);
    }

    /// Destroys all cached [`UiPackId::VfsPng`] GPU textures so hot reload (`Ctrl+F5`) picks up
    /// edited mod thumbnails without GPU leaks.
    pub fn evict_vfs_pngs(&mut self, engine: &mut RenderEngine) {
        if let Some(entries) = self.uploaded_images.remove(&UiPackId::VfsPng) {
            for img in entries.into_values().flatten() {
                if img.texture.is_valid() {
                    engine.destroy_texture(img.texture);
                }
            }
        }
    }

    /// Number of retail `.res` packs currently indexed in the asset bank.
    #[must_use]
    pub fn loaded_pack_count(&self) -> usize {
        self.packs.len()
    }

    /// Destroys all GPU textures owned by this [`UiRenderer`].
    pub fn clear_gpu_assets(&mut self, engine: &mut RenderEngine) {
        let fb = self.fallback_tex;
        if fb.is_valid() {
            engine.destroy_texture(fb);
            self.fallback_tex = TextureId::INVALID;
        }
        for atlas in self.fonts.values() {
            let tex = atlas.texture();
            if tex.is_valid() && tex != fb {
                engine.destroy_texture(tex);
            }
        }
        self.fonts.clear();
        for img in self
            .uploaded_images
            .values()
            .flat_map(|pack| pack.values())
            .flatten()
        {
            if img.texture.is_valid() {
                engine.destroy_texture(img.texture);
            }
        }
        self.uploaded_images.clear();
        for img in self
            .uploaded_srgb_masks
            .values()
            .flat_map(|pack| pack.values())
            .flatten()
        {
            if img.texture.is_valid() {
                engine.destroy_texture(img.texture);
            }
        }
        self.uploaded_srgb_masks.clear();
        if let Some((_, _, _, tex)) = self.dynamic_indexed_tex.take()
            && tex.is_valid()
        {
            engine.destroy_texture(tex);
        }
        self.packs.clear();
        self.common_palette = None;
    }

    /// Quantizes an `RGBA8` pixel buffer (e.g. downsampled `72×54` screenshot) to nearest-color
    /// 8-bit indices against the retail `LOAD.RES` palette (`Shell_WriteThumbnail` parity).
    #[must_use]
    pub fn quantize_rgba_to_load_palette(&self, rgba: &[u8]) -> Option<Vec<u8>> {
        let pal = self
            .packs
            .get(&UiPackId::Load)
            .and_then(|p| p.local_palette.as_ref())
            .or(self.common_palette.as_ref())?;
        let mut out = Vec::with_capacity(rgba.len() / 4);
        for px in rgba.as_chunks::<4>().0 {
            let r = i32::from(px[0]);
            let g = i32::from(px[1]);
            let b = i32::from(px[2]);
            let mut best_idx = 0u8;
            let mut best_dist = i32::MAX;
            for (idx, &[pr, pg, pb]) in pal.rgb.iter().enumerate() {
                let dr = r - i32::from(pr);
                let dg = g - i32::from(pg);
                let db = b - i32::from(pb);
                let dist = dr * dr + dg * dg + db * db;
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = idx as u8;
                    if dist == 0 {
                        break;
                    }
                }
            }
            out.push(best_idx);
        }
        Some(out)
    }

    fn get_or_upload_indexed(
        &mut self,
        engine: &mut RenderEngine,
        key: u64,
        width: u32,
        height: u32,
        palette_pack: UiPackId,
        pixels: &[u8],
    ) -> Option<TextureId> {
        let count = (width as usize).checked_mul(height as usize)?;
        if count == 0 || pixels.len() < count {
            return None;
        }
        if let Some((ck, cw, ch, tex)) = self.dynamic_indexed_tex
            && ck == key
            && cw == width
            && ch == height
            && tex.is_valid()
        {
            return Some(tex);
        }
        let pal = self
            .packs
            .get(&palette_pack)
            .and_then(|p| p.local_palette.as_ref())
            .or(self.common_palette.as_ref());
        let mut rgba = Vec::with_capacity(count * 4);
        for &idx in &pixels[..count] {
            let [r, g, b] = pal.map_or([idx, idx, idx], |p| p.rgb[idx as usize]);
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
        let existing = self
            .dynamic_indexed_tex
            .map_or(TextureId::INVALID, |(_, _, _, t)| t);
        let level = Rgba8MipLevel {
            width,
            height,
            data: &rgba,
        };
        let tex = engine
            .upload_rgba8_mips(existing, &[level], false, false)
            .ok()?;
        self.dynamic_indexed_tex = Some((key, width, height, tex));
        Some(tex)
    }

    fn try_load_font(
        &mut self,
        engine: &mut RenderEngine,
        vfs: &dyn Vfs,
        slot: UiFontId,
        path: &str,
    ) {
        let Ok(bm) = load_font(vfs, path) else {
            return;
        };
        match bm {
            BitmapFont::Sft(sft) => {
                if let Ok((tex, aw, ah)) = upload_sft_atlas(engine, TextureId::INVALID, &sft)
                    && let Some(prev) = self.fonts.insert(
                        slot,
                        FontAtlas::Sft {
                            texture: tex,
                            atlas_w: aw as f32,
                            atlas_h: ah as f32,
                            font: sft,
                        },
                    )
                    && prev.texture() != self.fallback_tex
                {
                    engine.destroy_texture(prev.texture());
                }
            }
            BitmapFont::Fon(fon) => {
                let aw = fon.atlas.mips.first().map_or(1, |m| m.width) as f32;
                let ah = fon.atlas.mips.first().map_or(1, |m| m.height) as f32;
                if let Ok(tex) = upload_fon_atlas(engine, TextureId::INVALID, &fon, Some(0))
                    && let Some(prev) = self.fonts.insert(
                        slot,
                        FontAtlas::Fon {
                            texture: tex,
                            atlas_w: aw,
                            atlas_h: ah,
                            font: fon,
                        },
                    )
                    && prev.texture() != self.fallback_tex
                {
                    engine.destroy_texture(prev.texture());
                }
            }
        }
    }

    /// Lazily decodes and uploads a retail `.msk` sprite from `pack` as `Rgba8UnormSrgb`
    /// (for linear-HDR 3D passes such as Modern 3D side-mirror bezels) and caches the handle.
    pub fn get_or_upload_mask_srgb(
        &mut self,
        engine: &mut RenderEngine,
        pack: UiPackId,
        name: &str,
    ) -> Option<(TextureId, u32, u32)> {
        let key = normalize_res_asset_name(name);
        if let Some(&cached) = self
            .uploaded_srgb_masks
            .get(&pack)
            .and_then(|p| p.get(key.as_str()))
        {
            return cached.map(|u| (u.texture, u.width, u.height));
        }
        let uploaded = self.packs.get(&pack).and_then(|loaded| {
            let entry = *loaded.index.get(&key)?;
            let pal = loaded
                .local_palette
                .as_ref()
                .or(self.common_palette.as_ref());
            match entry {
                PackEntryRef::Mask(idx) => {
                    let msk = loaded.parsed.decode_mask_payload(&loaded.raw, idx).ok()??;
                    let tex = upload_msk_with_space(
                        engine,
                        TextureId::INVALID,
                        &msk,
                        pal,
                        true,
                        TextureColorSpace::Srgb,
                    )
                    .ok()?;
                    Some(UploadedImage {
                        texture: tex,
                        width: msk.width,
                        height: msk.height,
                    })
                }
                PackEntryRef::Texture(_) => None,
            }
        });
        self.uploaded_srgb_masks
            .entry(pack)
            .or_default()
            .insert(key, uploaded);
        uploaded.map(|u| (u.texture, u.width, u.height))
    }

    fn get_or_upload_image(
        &mut self,
        engine: &mut RenderEngine,
        image: &UiImageRef,
    ) -> Option<UploadedImage> {
        if let Some(&cached) = self
            .uploaded_images
            .get(&image.pack)
            .and_then(|pack| pack.get(image.name.as_str()))
        {
            return cached;
        }
        let uploaded = if image.pack == UiPackId::VfsPng {
            self.vfs.as_ref().and_then(|vfs| {
                let raw = vfs.read(&image.name).ok()?;
                let decoded = decode_png_rgba8(&raw).ok()?;
                let tex = engine
                    .upload_rgba8_mips_with_space(
                        TextureId::INVALID,
                        &[Rgba8MipLevel {
                            width: decoded.width,
                            height: decoded.height,
                            data: &decoded.rgba,
                        }],
                        false,
                        false,
                        TextureColorSpace::Linear,
                    )
                    .ok()?;
                Some(UploadedImage {
                    texture: tex,
                    width: decoded.width,
                    height: decoded.height,
                })
            })
        } else {
            self.packs.get(&image.pack).and_then(|pack| {
                let entry = *pack.index.get(&image.name)?;
                let pal = pack.local_palette.as_ref().or(self.common_palette.as_ref());
                match entry {
                    PackEntryRef::Texture(idx) => {
                        let txr = pack.parsed.decode_texture_payload(&pack.raw, idx).ok()??;
                        let tex = upload_txr(engine, TextureId::INVALID, &txr, None, false).ok()?;
                        Some(UploadedImage {
                            texture: tex,
                            width: txr.width,
                            height: txr.height,
                        })
                    }
                    PackEntryRef::Mask(idx) => {
                        let msk = pack.parsed.decode_mask_payload(&pack.raw, idx).ok()??;
                        let tex = upload_msk(engine, TextureId::INVALID, &msk, pal, true).ok()?;
                        Some(UploadedImage {
                            texture: tex,
                            width: msk.width,
                            height: msk.height,
                        })
                    }
                }
            })
        };
        self.uploaded_images
            .entry(image.pack)
            .or_default()
            .insert(image.name.clone(), uploaded);
        uploaded
    }

    /// Submits a complete [`UiDrawList`] into `engine` (without calling `engine.present()`).
    pub fn submit(&mut self, engine: &mut RenderEngine, dl: &UiDrawList) {
        if dl.clear_black {
            engine.clear_ldr([0.0, 0.0, 0.0, 1.0]);
        }
        let (sw, sh) = engine.active_2d_target_size();
        if sw == 0 || sh == 0 {
            return;
        }

        let (logical_w, logical_h) = dl.canvas.size();
        let output_box = match dl.canvas {
            LogicalCanvas::Letterbox4x3 { width, height } => {
                letterbox_rect(sw, sh, width.max(1.0) as u32, height.max(1.0) as u32)
            }
            LogicalCanvas::FullViewport { .. } => ScissorRect {
                x: 0,
                y: 0,
                width: sw,
                height: sh,
            },
        };

        let mut cur_scissor: Option<ScissorRect> = None;
        let mut batch_source: Option<BatchKey> = None;
        self.vert_scratch.clear();

        let flush_batch = |engine: &mut RenderEngine,
                           verts: &mut Vec<Vertex2D>,
                           cur_state: &mut Option<BatchKey>,
                           scissor: Option<ScissorRect>| {
            if let Some((source, color_key, filter, sharp_2d)) = *cur_state
                && !verts.is_empty()
            {
                let desc = Draw2DBatchDesc {
                    source,
                    logical_width: logical_w.max(1.0) as u32,
                    logical_height: logical_h.max(1.0) as u32,
                    output_box,
                    filter,
                    color_key,
                    sharp_2d,
                };
                engine.draw_2d_quads_scissored(&desc, scissor, verts);
            }
            verts.clear();
            *cur_state = None;
        };

        for cmd in &dl.commands {
            match cmd {
                UiDrawCmd::SetScissor(opt_rect) => {
                    flush_batch(
                        engine,
                        &mut self.vert_scratch,
                        &mut batch_source,
                        cur_scissor,
                    );
                    cur_scissor = opt_rect.map(|r| {
                        let sx = output_box.width as f32 / logical_w.max(1.0);
                        let sy = output_box.height as f32 / logical_h.max(1.0);
                        let (fx0, fy0, fx1, fy1) = if r.x.is_finite()
                            && r.y.is_finite()
                            && r.w.is_finite()
                            && r.h.is_finite()
                        {
                            (
                                (r.x * sx).floor(),
                                (r.y * sy).floor(),
                                ((r.x + r.w) * sx).ceil(),
                                ((r.y + r.h) * sy).ceil(),
                            )
                        } else {
                            (0.0, 0.0, 0.0, 0.0)
                        };
                        let clamp_i32 = |v: f32| v.clamp(-1_000_000.0, 1_000_000.0) as i32;
                        let ox = i32::try_from(output_box.x).unwrap_or(i32::MAX);
                        let oy = i32::try_from(output_box.y).unwrap_or(i32::MAX);
                        let x0 = ox.saturating_add(clamp_i32(fx0));
                        let y0 = oy.saturating_add(clamp_i32(fy0));
                        let x1 = ox.saturating_add(clamp_i32(fx1));
                        let y1 = oy.saturating_add(clamp_i32(fy1));
                        let cx0 = x0.max(0);
                        let cy0 = y0.max(0);
                        ScissorRect {
                            x: cx0 as u32,
                            y: cy0 as u32,
                            width: x1.saturating_sub(cx0).max(0) as u32,
                            height: y1.saturating_sub(cy0).max(0) as u32,
                        }
                    });
                }
                UiDrawCmd::SolidRect { rect, color } => {
                    let key = (
                        Quad2DSource::Solid,
                        color.a < 255,
                        FilterMode::Nearest,
                        false,
                    );
                    if batch_source != Some(key) {
                        flush_batch(
                            engine,
                            &mut self.vert_scratch,
                            &mut batch_source,
                            cur_scissor,
                        );
                        batch_source = Some(key);
                    }
                    push_quad(
                        &mut self.vert_scratch,
                        [rect.x, rect.y, rect.x + rect.w, rect.y + rect.h],
                        *color,
                    );
                }
                UiDrawCmd::Line {
                    x0,
                    y0,
                    x1,
                    y1,
                    thickness,
                    color,
                } => {
                    // Always enable alpha blending so the 1 px outer anti-aliased fringes of
                    // `push_line_quad` blend smoothly even for opaque map road colors (`a == 255`).
                    let key = (Quad2DSource::Solid, true, FilterMode::Nearest, false);
                    if batch_source != Some(key) {
                        flush_batch(
                            engine,
                            &mut self.vert_scratch,
                            &mut batch_source,
                            cur_scissor,
                        );
                        batch_source = Some(key);
                    }
                    push_line_quad(
                        &mut self.vert_scratch,
                        *x0,
                        *y0,
                        *x1,
                        *y1,
                        *thickness,
                        *color,
                    );
                }
                UiDrawCmd::Image {
                    image,
                    rect,
                    src_rect,
                    scale,
                    tint,
                    color_key,
                    nearest,
                    centered,
                } => {
                    let Some(uploaded) = self.get_or_upload_image(engine, image) else {
                        continue;
                    };
                    let tw = uploaded.width.max(1) as f32;
                    let th = uploaded.height.max(1) as f32;
                    let (u0, v0, u1, v1, src_w, src_h) = if let Some(sr) = src_rect {
                        let sx0 = sr.x.clamp(0.0, tw);
                        let sy0 = sr.y.clamp(0.0, th);
                        let sx1 = (sr.x + sr.w).clamp(sx0, tw);
                        let sy1 = (sr.y + sr.h).clamp(sy0, th);
                        (
                            sx0 / tw,
                            sy0 / th,
                            sx1 / tw,
                            sy1 / th,
                            (sx1 - sx0).max(1.0),
                            (sy1 - sy0).max(1.0),
                        )
                    } else {
                        (0.0, 0.0, 1.0, 1.0, tw, th)
                    };
                    let (dst_x, dst_y, dst_w, dst_h) =
                        if image.pack == UiPackId::VfsPng && rect.w > 0.0 && rect.h > 0.0 {
                            // Aspect-fit and center VFS PNG thumbnails inside `rect` without stretching.
                            let fit = (rect.w / src_w).min(rect.h / src_h);
                            let fw = src_w * fit;
                            let fh = src_h * fit;
                            let bx = if *centered {
                                rect.x - rect.w * 0.5
                            } else {
                                rect.x
                            };
                            let by = if *centered {
                                rect.y - rect.h * 0.5
                            } else {
                                rect.y
                            };
                            (bx + (rect.w - fw) * 0.5, by + (rect.h - fh) * 0.5, fw, fh)
                        } else {
                            let dw = if rect.w > 0.0 { rect.w } else { src_w * *scale };
                            let dh = if rect.h > 0.0 { rect.h } else { src_h * *scale };
                            let dx = if *centered { rect.x - dw * 0.5 } else { rect.x };
                            let dy = if *centered { rect.y - dh * 0.5 } else { rect.y };
                            (dx, dy, dw, dh)
                        };
                    if dst_w <= 0.0 || dst_h <= 0.0 {
                        continue;
                    }
                    // Deviation DEV-028: use sharp-bilinear (`sharp_2d` + `Linear`) on crisp 2D
                    // HUD art (`nearest == true`) so integer scales stay bit-exact while fractional
                    // HiDPI scales anti-alias texel boundaries cleanly without uneven strokes.
                    let sharp_2d = *nearest;
                    let filter = FilterMode::Linear;
                    let alpha_blend = *color_key || tint.a < 255;
                    let key = (
                        Quad2DSource::Texture(uploaded.texture),
                        alpha_blend,
                        filter,
                        sharp_2d,
                    );
                    if batch_source != Some(key) {
                        flush_batch(
                            engine,
                            &mut self.vert_scratch,
                            &mut batch_source,
                            cur_scissor,
                        );
                        batch_source = Some(key);
                    }
                    push_quad_clamped(
                        &mut self.vert_scratch,
                        [dst_x, dst_y, dst_x + dst_w, dst_y + dst_h],
                        [u0, v0, u1, v1],
                        uv_clamp_spec(u0, v0, u1, v1, tw, th),
                        *tint,
                    );
                }
                UiDrawCmd::IndexedImage {
                    key,
                    width,
                    height,
                    palette_pack,
                    pixels,
                    rect,
                } => {
                    let Some(tex) = self.get_or_upload_indexed(
                        engine,
                        *key,
                        *width,
                        *height,
                        *palette_pack,
                        pixels,
                    ) else {
                        continue;
                    };
                    let bkey = (
                        Quad2DSource::Texture(tex),
                        false,
                        FilterMode::Nearest,
                        false,
                    );
                    if batch_source != Some(bkey) {
                        flush_batch(
                            engine,
                            &mut self.vert_scratch,
                            &mut batch_source,
                            cur_scissor,
                        );
                        batch_source = Some(bkey);
                    }
                    push_quad(
                        &mut self.vert_scratch,
                        [rect.x, rect.y, rect.x + rect.w, rect.y + rect.h],
                        UiColor::WHITE,
                    );
                }
                UiDrawCmd::GrabbedBackdrop => {
                    if !engine.has_grabbed_scene() {
                        continue;
                    }
                    let bkey = (
                        Quad2DSource::GrabbedScene,
                        false,
                        FilterMode::Nearest,
                        false,
                    );
                    if batch_source != Some(bkey) {
                        flush_batch(
                            engine,
                            &mut self.vert_scratch,
                            &mut batch_source,
                            cur_scissor,
                        );
                        batch_source = Some(bkey);
                    }
                    push_quad(
                        &mut self.vert_scratch,
                        [0.0, 0.0, logical_w, logical_h],
                        UiColor::WHITE,
                    );
                }
                UiDrawCmd::Text {
                    font,
                    x,
                    y,
                    scale,
                    color,
                    align,
                    baseline,
                    max_width,
                    text,
                } => {
                    let cp1251 = Cow::Owned(encode_cp1251(text));
                    self.submit_text_bytes(
                        (engine, &mut batch_source, cur_scissor),
                        &flush_batch,
                        *font,
                        &cp1251,
                        TextLayout {
                            x: *x,
                            y: *y,
                            scale: *scale,
                            color: *color,
                            align: *align,
                            baseline: *baseline,
                            max_width: *max_width,
                        },
                    );
                }
                UiDrawCmd::EditField {
                    font,
                    rect,
                    scale,
                    color,
                    text,
                    cursor_char_idx,
                    show_caret,
                } => {
                    let cp1251 = encode_cp1251(text);
                    let pad_x = 4.0 * *scale;
                    let text_x = rect.x + pad_x;
                    let limit_x = (rect.x + rect.w - pad_x).max(text_x + 4.0);
                    let avail_w = limit_x - text_x;
                    let baseline_y = rect.y + rect.h - 1.0 * *scale;
                    let fallback = FontAtlas::Mono8x16 {
                        texture: self.fallback_tex,
                    };
                    let atlas = self
                        .fonts
                        .get(font)
                        .or_else(|| self.fonts.get(&UiFontId::Mono8x16))
                        .unwrap_or(&fallback);
                    let (skip, caret_off, caret_w) =
                        atlas.edit_scroll_layout(&cp1251, *cursor_char_idx, avail_w, *scale);
                    self.submit_text_bytes(
                        (engine, &mut batch_source, cur_scissor),
                        &flush_batch,
                        *font,
                        &cp1251[skip..],
                        TextLayout {
                            x: text_x,
                            y: baseline_y,
                            scale: *scale,
                            color: *color,
                            align: TextAlign::Left,
                            baseline: TextBaseline::Bottom,
                            max_width: Some(avail_w),
                        },
                    );
                    if *show_caret {
                        let caret_x = (text_x + caret_off).min(limit_x - caret_w).max(text_x);
                        let key = (
                            Quad2DSource::Solid,
                            color.a < 255,
                            FilterMode::Nearest,
                            false,
                        );
                        if batch_source != Some(key) {
                            flush_batch(
                                engine,
                                &mut self.vert_scratch,
                                &mut batch_source,
                                cur_scissor,
                            );
                            batch_source = Some(key);
                        }
                        push_quad(
                            &mut self.vert_scratch,
                            [
                                caret_x,
                                baseline_y - 2.0 * *scale,
                                (caret_x + caret_w).min(limit_x),
                                baseline_y + 1.0 * *scale,
                            ],
                            *color,
                        );
                    }
                }
                UiDrawCmd::TooltipBanner {
                    pack,
                    prefix,
                    font,
                    pointer,
                    canvas_w,
                    scale,
                    text,
                } => {
                    let cp1251 = encode_cp1251(text);
                    let fallback = FontAtlas::Mono8x16 {
                        texture: self.fallback_tex,
                    };
                    let atlas = self
                        .fonts
                        .get(font)
                        .or_else(|| self.fonts.get(&UiFontId::Mono8x16))
                        .unwrap_or(&fallback);
                    let text_w = atlas.measure_width(&cp1251, *scale).max(12.0 * *scale);
                    let cw = 6.0 * *scale;
                    let lw = 8.0 * *scale;
                    let h = 18.0 * *scale;
                    let n = ((text_w / cw).floor() as usize + 1).max(1);
                    let total = n as f32 * cw;
                    let mut x = pointer.0;
                    if x + total + 20.0 * *scale >= *canvas_w {
                        x = (*canvas_w - (total + 20.0 * *scale)).max(lw);
                    }
                    let mut y = pointer.1 - 30.0 * *scale;
                    if y < 0.0 {
                        y += 40.0 * *scale;
                    }
                    let draw_piece = |renderer: &mut Self,
                                      engine: &mut RenderEngine,
                                      batch_source: &mut Option<BatchKey>,
                                      name: String,
                                      dx: f32,
                                      dy: f32,
                                      dw: f32,
                                      dh: f32| {
                        let img = UiImageRef::new(*pack, name);
                        let Some(uploaded) = renderer.get_or_upload_image(engine, &img) else {
                            return;
                        };
                        let key = (
                            Quad2DSource::Texture(uploaded.texture),
                            true,
                            FilterMode::Linear,
                            false,
                        );
                        if *batch_source != Some(key) {
                            flush_batch(
                                engine,
                                &mut renderer.vert_scratch,
                                batch_source,
                                cur_scissor,
                            );
                            *batch_source = Some(key);
                        }
                        push_quad(
                            &mut renderer.vert_scratch,
                            [dx, dy, dx + dw, dy + dh],
                            UiColor::WHITE,
                        );
                    };
                    draw_piece(
                        self,
                        engine,
                        &mut batch_source,
                        format!("{prefix}tip1_left.msk"),
                        x - lw,
                        y,
                        lw,
                        h,
                    );
                    if n > 0 {
                        let midd_ref = UiImageRef::new(*pack, format!("{prefix}tip1_midd.msk"));
                        if let Some(uploaded) = self.get_or_upload_image(engine, &midd_ref) {
                            let key = (
                                Quad2DSource::Texture(uploaded.texture),
                                true,
                                FilterMode::Linear,
                                false,
                            );
                            if batch_source != Some(key) {
                                flush_batch(
                                    engine,
                                    &mut self.vert_scratch,
                                    &mut batch_source,
                                    cur_scissor,
                                );
                                batch_source = Some(key);
                            }
                            for i in 0..n {
                                let dx = x + i as f32 * cw;
                                push_quad(
                                    &mut self.vert_scratch,
                                    [dx, y, dx + cw, y + h],
                                    UiColor::WHITE,
                                );
                            }
                        }
                    }
                    draw_piece(
                        self,
                        engine,
                        &mut batch_source,
                        format!("{prefix}tip1_right.msk"),
                        x + total,
                        y,
                        lw,
                        h,
                    );
                    self.submit_text_bytes(
                        (engine, &mut batch_source, cur_scissor),
                        &flush_batch,
                        *font,
                        &cp1251,
                        TextLayout {
                            x: x + total * 0.5,
                            y: y + h - 5.0 * *scale,
                            scale: *scale,
                            color: UiColor::BLACK,
                            align: TextAlign::Center,
                            baseline: TextBaseline::Bottom,
                            max_width: None,
                        },
                    );
                }
                UiDrawCmd::TextBytes {
                    font,
                    x,
                    y,
                    scale,
                    color,
                    align,
                    baseline,
                    max_width,
                    bytes,
                } => {
                    self.submit_text_bytes(
                        (engine, &mut batch_source, cur_scissor),
                        &flush_batch,
                        *font,
                        bytes,
                        TextLayout {
                            x: *x,
                            y: *y,
                            scale: *scale,
                            color: *color,
                            align: *align,
                            baseline: *baseline,
                            max_width: *max_width,
                        },
                    );
                }
            }
        }
        flush_batch(
            engine,
            &mut self.vert_scratch,
            &mut batch_source,
            cur_scissor,
        );
    }

    fn submit_text_bytes<F>(
        &mut self,
        (engine, batch_source, cur_scissor): (
            &mut RenderEngine,
            &mut Option<BatchKey>,
            Option<ScissorRect>,
        ),
        flush_batch: &F,
        font: UiFontId,
        cp1251: &[u8],
        layout: TextLayout,
    ) where
        F: Fn(&mut RenderEngine, &mut Vec<Vertex2D>, &mut Option<BatchKey>, Option<ScissorRect>),
    {
        let atlas = self
            .fonts
            .get(&font)
            .or_else(|| self.fonts.get(&UiFontId::Mono8x16));
        let fallback = FontAtlas::Mono8x16 {
            texture: self.fallback_tex,
        };
        let atlas = atlas.unwrap_or(&fallback);
        // Deviation DEV-028: enable `sharp_2d` + `Linear` with half-texel-clamped glyph UVs so
        // 1px bitmap font strokes stay razor-sharp at integer scales and legible at fractional HiDPI scales.
        let key = (
            Quad2DSource::Texture(atlas.texture()),
            true,
            FilterMode::Linear,
            true,
        );
        if *batch_source != Some(key) {
            flush_batch(engine, &mut self.vert_scratch, batch_source, cur_scissor);
            *batch_source = Some(key);
        }
        atlas.push_text_quads(&mut self.vert_scratch, cp1251, layout);
    }
}

fn resolve_ui_pack_path(vfs: &dyn Vfs, pack_id: UiPackId) -> String {
    let res_path = pack_id.vfs_path();
    res_path
        .strip_suffix(".RES")
        .or_else(|| res_path.strip_suffix(".res"))
        .and_then(|stem| {
            let rmp = format!("{stem}.rmp");
            vfs.stat(&rmp).is_ok_and(|m| !m.is_dir).then_some(rmp)
        })
        .unwrap_or_else(|| res_path.to_owned())
}

fn load_common_palette(vfs: &dyn Vfs) -> Option<Palette256> {
    let path = resolve_scene_res_path(vfs, "COMMON/COMMON")?;
    let raw = vfs.read(&path).ok()?;
    let res = parse_scene_res(&raw).ok()?;
    let pal = res.palette_files.first()?;
    if let Some(range) = pal.payload.as_ref() {
        return parse_plm(raw.get(range.clone())?).ok().map(|f| f.palette);
    }
    let rel = pal.name.trim_start_matches(['/', '\\']);
    let common_rel = format!("COMMON/{rel}");
    let pal_bytes = vfs
        .read(&common_rel)
        .or_else(|_| vfs.read(&pal.name))
        .ok()?;
    parse_plm(&pal_bytes).ok().map(|f| f.palette)
}

#[inline]
fn uv_clamp_spec(u0: f32, v0: f32, u1: f32, v1: f32, tex_w: f32, tex_h: f32) -> [f32; 4] {
    let hu = 0.5 / tex_w.max(1.0);
    let hv = 0.5 / tex_h.max(1.0);
    let mid_u = (u0 + u1) * 0.5;
    let mid_v = (v0 + v1) * 0.5;
    [
        (u0 + hu).min(mid_u),
        (v0 + hv).min(mid_v),
        (u1 - hu).max(mid_u),
        (v1 - hv).max(mid_v),
    ]
}

fn push_quad(out: &mut Vec<Vertex2D>, pos: [f32; 4], color: UiColor) {
    push_quad_clamped(out, pos, [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], color);
}

fn push_quad_clamped(
    out: &mut Vec<Vertex2D>,
    [x0, y0, x1, y1]: [f32; 4],
    [u0, v0, u1, v1]: [f32; 4],
    uv_clamp: [f32; 4],
    color: UiColor,
) {
    let rgba = color.to_f32_rgba();
    let v = |x: f32, y: f32, u: f32, v_coord: f32| {
        Vertex2D::from_f32_color([x, y], [u, v_coord], rgba, uv_clamp)
    };
    let tl = v(x0, y0, u0, v0);
    let tr = v(x1, y0, u1, v0);
    let bl = v(x0, y1, u0, v1);
    let br = v(x1, y1, u1, v1);
    out.extend_from_slice(&[tl, tr, bl, tr, br, bl]);
}

fn push_line_quad(
    out: &mut Vec<Vertex2D>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    thickness: f32,
    color: UiColor,
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len = dx.hypot(dy);
    if !len.is_finite() || len < 1e-4 {
        return;
    }
    let ux = -dy / len;
    let uy = dx / len;
    let core_half = (thickness - 0.5).max(0.5) * 0.5;
    let outer_half = core_half + 1.0;
    let rgba = color.to_f32_rgba();
    let edge_rgba = [rgba[0], rgba[1], rgba[2], 0.0];
    let v = |x: f32, y: f32, c: [f32; 4]| {
        Vertex2D::from_f32_color([x, y], [0.0, 0.0], c, [0.0, 0.0, 1.0, 1.0])
    };
    let c0_p = v(x0 + ux * core_half, y0 + uy * core_half, rgba);
    let c1_p = v(x1 + ux * core_half, y1 + uy * core_half, rgba);
    let c0_m = v(x0 - ux * core_half, y0 - uy * core_half, rgba);
    let c1_m = v(x1 - ux * core_half, y1 - uy * core_half, rgba);
    let o0_p = v(x0 + ux * outer_half, y0 + uy * outer_half, edge_rgba);
    let o1_p = v(x1 + ux * outer_half, y1 + uy * outer_half, edge_rgba);
    let o0_m = v(x0 - ux * outer_half, y0 - uy * outer_half, edge_rgba);
    let o1_m = v(x1 - ux * outer_half, y1 - uy * outer_half, edge_rgba);
    // 3 parallel strips (18 vertices): positive AA fringe, solid core, negative AA fringe.
    out.extend_from_slice(&[
        o0_p, o1_p, c0_p, o1_p, c1_p, c0_p, c0_p, c1_p, c0_m, c1_p, c1_m, c0_m, c0_m, c1_m, o0_m,
        c1_m, o1_m, o0_m,
    ]);
}

/// Uploads a compact built-in 16×6 (`128x48`) RGBA8 fallback bitmap font for printable ASCII
/// (`0x20..=0x7F`) using 5×7 stroke patterns centered in 8×8 cells.
/// Uploads the built-in 256-glyph CP1251 8×16 monospace bitmap font (`dev_menu_font8x16`)
/// into a `128×256` RGBA8 atlas (16×16 grid of `8×16` cells).
fn upload_dev_menu_font_8x16(engine: &mut RenderEngine) -> Result<TextureId, RenderError> {
    const ATLAS_W: usize = 128;
    const ATLAS_H: usize = 256;
    let mut rgba = vec![0u8; ATLAS_W * ATLAS_H * 4];
    // Pre-fill transparent pixels with white RGB (`[255,255,255,0]`) to avoid dark fringes under `sharp_2d`.
    for px in rgba.as_chunks_mut::<4>().0 {
        px[0] = 255;
        px[1] = 255;
        px[2] = 255;
    }
    for (code, glyph) in DEV_MENU_FONT_8X16.iter().enumerate().skip(32usize) {
        let col = code % 16;
        let row = code / 16;
        for (ry, &bits) in glyph.iter().enumerate() {
            let py = row * 16 + ry;
            for rx in 0..8usize {
                if (bits & (0x80 >> rx)) != 0 {
                    let px = col * 8 + rx;
                    let off = (py * ATLAS_W + px) * 4;
                    rgba[off] = 255;
                    rgba[off + 1] = 255;
                    rgba[off + 2] = 255;
                    rgba[off + 3] = 255;
                }
            }
        }
    }
    let level = Rgba8MipLevel {
        width: ATLAS_W as u32,
        height: ATLAS_H as u32,
        data: &rgba,
    };
    engine.upload_rgba8_mips(TextureId::INVALID, &[level], true, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LIB_GPU_TEST_LOCK;
    use crate::types::{ClearFlags, ReadbackFormat, ReadbackSource, RenderConfig};
    use openkor_ui::{HudSnapshot, MapMode, MapRoadSegment, UiController, UiRect};
    use openkor_vfs::HostFs;
    use std::path::PathBuf;

    #[test]
    fn fon_push_text_quads_matches_retail_pre_offset_width_clip_and_newline() {
        let mut pre_offsets = [0u8; 256];
        let mut widths = [0u8; 256];
        // 'A' (65): pre=2, width=8 -> draw_w=7, net advance=6
        pre_offsets[b'A' as usize] = 2;
        widths[b'A' as usize] = 8;
        // 'B' (66): pre=0, width=9 (== default_width + 1!) -> draw_w clamped to 8, no neighbor bleed
        pre_offsets[b'B' as usize] = 0;
        widths[b'B' as usize] = 9;
        let fon = FonFont {
            default_width: 8,
            height: 10,
            pre_offsets,
            widths,
            row_stride: 1,
            glyphs: vec![0; 256 * 10],
            atlas: openkor_formats::txr::TxrImage {
                width: 128,
                height: 176,
                format: openkor_formats::txr::TxrPixelFormat::Rgb565,
                palette: None,
                mips: Vec::new(),
            },
        };
        let atlas = FontAtlas::Fon {
            texture: TextureId::INVALID,
            atlas_w: 128.0,
            atlas_h: 176.0,
            font: Box::new(fon),
        };
        // 1. Pre-offset, width-1 (no cell bleed), Bottom baseline, and `\n` line break
        let mut verts = Vec::new();
        atlas.push_text_quads(
            &mut verts,
            b"AB\nA",
            TextLayout {
                x: 100.0,
                y: 50.0,
                scale: 1.0,
                color: UiColor::RETAIL_RED,
                align: TextAlign::Left,
                baseline: TextBaseline::Bottom,
                max_width: None,
            },
        );
        assert_eq!(verts.len(), 18, "3 visible glyphs = 18 vertices");
        // Glyph 0 ('A'): x = 100 - 2 = 98, x1 = 98 + 7 = 105; Bottom baseline y = [40, 50]
        assert!((verts[0].pos[0] - 98.0).abs() < 0.01);
        assert!((verts[1].pos[0] - 105.0).abs() < 0.01);
        assert!((verts[0].pos[1] - 40.0).abs() < 0.01);
        assert!((verts[2].pos[1] - 50.0).abs() < 0.01);
        // Native .fon color must stay white (un-tinted despite RETAIL_RED arg)
        assert_eq!(verts[0].color, [255, 255, 255, 255]);
        // Glyph 1 ('B'): pen_x = 98 + 8 = 106, draw_w = 8 (never 9)
        assert!((verts[6].pos[0] - 106.0).abs() < 0.01);
        assert!((verts[7].pos[0] - 114.0).abs() < 0.01);
        // Glyph 2 ('A' on second line): x resets to 98, y advances by +10 -> [50, 60]
        assert!((verts[12].pos[0] - 98.0).abs() < 0.01);
        assert!((verts[12].pos[1] - 50.0).abs() < 0.01);
        assert!((verts[14].pos[1] - 60.0).abs() < 0.01);

        // 2. max_width clipping: rem_w = 12 -> 'A' (adv 8 < 12, rem_w becomes 12 + 2 - 8 = 6) -> 'B' (adv 9 >= 6) breaks!
        verts.clear();
        atlas.push_text_quads(
            &mut verts,
            b"AB",
            TextLayout {
                x: 0.0,
                y: 20.0,
                scale: 1.0,
                color: UiColor::WHITE,
                align: TextAlign::Left,
                baseline: TextBaseline::Bottom,
                max_width: Some(12.0),
            },
        );
        assert_eq!(verts.len(), 6, "second glyph must clip when adv >= rem_w");

        // 3. 8-bit indexed front-end .fon (`MENU.FON`/`LARGE.FON`) MUST apply vertex tint color
        let mut idx_fon = match atlas {
            FontAtlas::Fon { font, .. } => font,
            _ => unreachable!(),
        };
        idx_fon.atlas.format = TxrPixelFormat::Index8;
        let idx_atlas = FontAtlas::Fon {
            texture: TextureId::INVALID,
            atlas_w: 128.0,
            atlas_h: 176.0,
            font: idx_fon,
        };
        verts.clear();
        idx_atlas.push_text_quads(
            &mut verts,
            b"A",
            TextLayout {
                x: 0.0,
                y: 20.0,
                scale: 1.0,
                color: UiColor::MENU_TEXT_SELECTED,
                align: TextAlign::Left,
                baseline: TextBaseline::Bottom,
                max_width: None,
            },
        );
        assert_eq!(verts.len(), 6);
        assert_eq!(
            verts[0].color,
            [
                UiColor::MENU_TEXT_SELECTED.r,
                UiColor::MENU_TEXT_SELECTED.g,
                UiColor::MENU_TEXT_SELECTED.b,
                UiColor::MENU_TEXT_SELECTED.a,
            ],
            "Index8 .fon must preserve vertex tint for front-end menu selection colors"
        );

        // 4. EditField horizontal scroll skips prefix chars when caret exceeds field width
        let (skip_short, off_short, _) = idx_atlas.edit_scroll_layout(b"AA", 2, 40.0, 1.0);
        assert_eq!(skip_short, 0);
        assert!((off_short - 16.0).abs() < 0.01);
        let (skip_long, off_long, cw_long) =
            idx_atlas.edit_scroll_layout(b"AAAAAAAA", 8, 32.0, 1.0);
        assert!(skip_long > 0, "long editbox text must scroll left");
        assert!(
            off_long + cw_long <= 32.0 + 0.01,
            "scrolled caret must remain inside available width"
        );
    }

    #[test]
    fn offscreen_ui_renderer_draws_4x3_menu_and_hor_plus_hud_with_scissor() {
        let _guard = LIB_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
            width: 320,
            height: 180,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            ..RenderConfig::default()
        }) else {
            return;
        };
        let mut ui_renderer = UiRenderer::new(&mut engine).unwrap();

        // 1. 4:3 Letterbox canvas on 16:9 (320x180 -> letterbox 240x180 at x=40..280)
        let mut dl_menu = UiDrawList::new(LogicalCanvas::menu_800x600(), true);
        dl_menu.panel(
            UiRect::new(100.0, 100.0, 600.0, 400.0),
            UiColor::PANEL_BG,
            UiColor::ACCENT,
        );
        dl_menu.text(
            UiFontId::Mono8x16,
            400.0,
            280.0,
            2.0,
            UiColor::WHITE,
            TextAlign::Center,
            "HT2 4:3 MENU",
        );
        ui_renderer.submit(&mut engine, &dl_menu);
        engine.flush();

        let mut rgba = vec![0u8; 320 * 180 * 4];
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                320,
                180,
                320 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        let pillar_off = (90 * 320 + 5) * 4;
        assert_eq!(&rgba[pillar_off..pillar_off + 3], &[0, 0, 0]);
        let non_black_center =
            (60..140)
                .flat_map(|y| (110..210).map(move |x| (x, y)))
                .any(|(x, y)| {
                    let o = (y * 320 + x) * 4;
                    rgba[o] > 20 || rgba[o + 1] > 20 || rgba[o + 2] > 20
                });
        assert!(
            non_black_center,
            "expected visible 4:3 menu pixels in center"
        );

        // 2. Full-viewport Hor+ HUD + green map road with scissor clip
        let mut ui_hud = UiController::new(false, "DRIVER.pl1");
        ui_hud.hud.map_mode = MapMode::Full;
        let snap_hud = HudSnapshot {
            world_loaded: true,
            speed_mps: 25.0,
            capital: 5000,
            map_bounds: [-100.0, -100.0, 100.0, 100.0],
            map_roads: vec![MapRoadSegment {
                x0: -90.0,
                y0: -90.0,
                x1: 90.0,
                y1: 90.0,
            }]
            .into(),
            ..HudSnapshot::default()
        };
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let dl_hud = ui_hud.build_draw_list(320, 180, &snap_hud);
        ui_renderer.submit(&mut engine, &dl_hud);
        engine.flush();

        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                320,
                180,
                320 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        let has_green_pixel = rgba.as_chunks::<4>().0.iter().any(|px| {
            px[1] > 150
                && u16::from(px[1]) > u16::from(px[0]) + 40
                && u16::from(px[1]) > u16::from(px[2]) + 40
        });
        assert!(has_green_pixel, "expected green road pixels on HUD map");

        // 3. Negative off-screen scissor must clip completely (no shifted leak at x=0)
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let mut dl_sc = UiDrawList::new(LogicalCanvas::full_viewport(320, 180), false);
        dl_sc.set_scissor(Some(UiRect::new(-100.0, 0.0, 50.0, 180.0)));
        dl_sc.rect(UiRect::new(0.0, 0.0, 320.0, 180.0), UiColor::RED);
        ui_renderer.submit(&mut engine, &dl_sc);
        engine.flush();
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                320,
                180,
                320 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        assert!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[0] == 0 && px[1] == 0 && px[2] == 0),
            "off-screen negative scissor must clip all pixels"
        );
        ui_renderer.clear_gpu_assets(&mut engine);
    }

    #[test]
    fn offscreen_retail_esc16_tablo_crop_mask_and_fon_render() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("COMMON/esc16.RES").is_file() {
            return;
        }
        let _guard = LIB_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
            width: 512,
            height: 128,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            ..RenderConfig::default()
        }) else {
            return;
        };
        let vfs = HostFs::with_root(&game_dir);
        let mut ui_renderer = UiRenderer::new(&mut engine).unwrap();
        ui_renderer.load_retail_assets(&mut engine, &vfs);
        assert!(ui_renderer.loaded_pack_count() >= 1);
        assert_eq!(
            ui_renderer.resolve_image_size(&mut engine, &UiImageRef::esc16("m16\\tablo.txr")),
            Some((1600, 50))
        );
        assert!(
            ui_renderer
                .resolve_image_size(&mut engine, &UiImageRef::esc16("m_16\\I_tr_my00_0.msk"))
                .is_some()
        );

        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(512, 128), false);
        dl.image_rect(
            UiImageRef::esc16("m16\\tablo.txr"),
            UiRect::new(0.0, 0.0, 512.0, 25.0),
            Some(UiRect::new(479.0, 0.0, 1024.0, 50.0)),
            UiColor::WHITE,
            false,
            true,
        );
        dl.image_native(
            UiImageRef::esc16("m_16\\I_tr_my00_0.msk"),
            10.0,
            40.0,
            2.0,
            true,
            true,
        );
        dl.text_bytes_retail(
            UiFontId::IconFon,
            80.0,
            90.0,
            1.0,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            b"?YOY123".to_vec(),
        );
        dl.text_retail(
            UiFontId::Matrix1Fon,
            200.0,
            90.0,
            1.0,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            "ПОЗИЦИЯ",
        );
        ui_renderer.submit(&mut engine, &dl);
        engine.flush();

        let mut rgba = vec![0u8; 512 * 128 * 4];
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                512,
                128,
                512 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        let tablo_lit = (2..22)
            .flat_map(|y| (20..490).map(move |x| (x, y)))
            .any(|(x, y)| {
                let o = (y * 512 + x) * 4;
                rgba[o] > 15 || rgba[o + 1] > 15 || rgba[o + 2] > 15
            });
        assert!(tablo_lit, "expected cropped retail tablo.txr pixels");
        let fon_lit = (60..95)
            .flat_map(|y| (80..300).map(move |x| (x, y)))
            .any(|(x, y)| {
                let o = (y * 512 + x) * 4;
                rgba[o] > 30 || rgba[o + 1] > 30 || rgba[o + 2] > 30
            });
        assert!(fon_lit, "expected native color icon.fon/matrix1.fon pixels");

        // Verify 8-bit Index8 `MENU.FON` modulates GPU pixels by exact vertex tint (`MENU_TEXT`,
        // `MENU_TEXT_SELECTED`, `RETAIL_RED`) rather than rendering flat white.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let mut dl_tint = UiDrawList::new(LogicalCanvas::full_viewport(512, 128), false);
        dl_tint.text_retail(
            UiFontId::MenuFon,
            10.0,
            40.0,
            2.0,
            UiColor::MENU_TEXT,
            TextAlign::Left,
            None,
            "MMMM",
        );
        dl_tint.text_retail(
            UiFontId::MenuFon,
            10.0,
            80.0,
            2.0,
            UiColor::MENU_TEXT_SELECTED,
            TextAlign::Left,
            None,
            "MMMM",
        );
        dl_tint.text_retail(
            UiFontId::MenuFon,
            10.0,
            115.0,
            2.0,
            UiColor::RETAIL_RED,
            TextAlign::Left,
            None,
            "MMMM",
        );
        ui_renderer.submit(&mut engine, &dl_tint);
        engine.flush();
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                512,
                128,
                512 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        let has_color = |y0: usize, y1: usize, target: UiColor| {
            (y0..y1)
                .flat_map(|y| (8..120).map(move |x| (x, y)))
                .any(|(x, y)| {
                    let o = (y * 512 + x) * 4;
                    rgba[o].abs_diff(target.r) <= 3
                        && rgba[o + 1].abs_diff(target.g) <= 3
                        && rgba[o + 2].abs_diff(target.b) <= 3
                })
        };
        assert!(
            has_color(10, 45, UiColor::MENU_TEXT),
            "expected MENU.FON GPU pixels tinted to MENU_TEXT (#8CFFAA)"
        );
        assert!(
            has_color(50, 85, UiColor::MENU_TEXT_SELECTED),
            "expected MENU.FON GPU pixels tinted to MENU_TEXT_SELECTED (#F5FF9B)"
        );
        assert!(
            has_color(85, 120, UiColor::RETAIL_RED),
            "expected MENU.FON GPU pixels tinted to RETAIL_RED (#FF0000)"
        );

        ui_renderer.clear_gpu_assets(&mut engine);
    }

    #[test]
    fn offscreen_load_res_indexed_thumbnail_and_grabbed_backdrop() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("LOAD.RES").is_file() {
            return;
        }
        let _guard = LIB_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
            width: 320,
            height: 240,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            ..RenderConfig::default()
        }) else {
            return;
        };
        let vfs = HostFs::with_root(&game_dir);
        let mut ui_renderer = UiRenderer::new(&mut engine).unwrap();
        ui_renderer.load_retail_assets(&mut engine, &vfs);

        // 1. Verify LOAD.RES 8-bit cmap=1 .txr and MASK .msk resolve cleanly.
        assert_eq!(
            ui_renderer.resolve_image_size(&mut engine, &UiImageRef::load("m\\back_main.txr")),
            Some((800, 600))
        );
        assert_eq!(
            ui_renderer.resolve_image_size(&mut engine, &UiImageRef::load("m\\singl_p.msk")),
            Some((125, 125))
        );

        // 2. GrabbedBackdrop before any snapshot must NOT flash solid white.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let mut dl_ungrabbed = UiDrawList::new(LogicalCanvas::full_viewport(320, 240), false);
        dl_ungrabbed.grabbed_backdrop();
        ui_renderer.submit(&mut engine, &dl_ungrabbed);
        engine.flush();
        let mut px_check = vec![0u8; 320 * 240 * 4];
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut px_check,
                320,
                240,
                320 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        assert_eq!(
            px_check[0], 0,
            "uncaptured GrabbedBackdrop must not paint white"
        );

        // 3. Snapshot a teal clear color, overwrite scene with black, then blit GrabbedBackdrop + IndexedImage.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.6, 0.7, 1.0], 1.0, None);
        engine.snapshot_scene();
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);

        let src_rgba = [240u8, 180, 40, 255].repeat(72 * 54);
        let quantized = ui_renderer
            .quantize_rgba_to_load_palette(&src_rgba)
            .expect("LOAD.RES palette present");
        assert_eq!(quantized.len(), 72 * 54);

        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(320, 240), false);
        dl.grabbed_backdrop();
        dl.indexed_image(
            1,
            72,
            54,
            UiPackId::Load,
            std::sync::Arc::from(quantized.as_slice()),
            UiRect::new(10.0, 10.0, 72.0, 54.0),
        );
        ui_renderer.submit(&mut engine, &dl);
        let first_tex = ui_renderer.dynamic_indexed_tex.expect("indexed slot").3;

        // Re-submitting with a new key reuses the same TextureId without leaking.
        let mut dl2 = UiDrawList::new(LogicalCanvas::full_viewport(320, 240), false);
        dl2.indexed_image(
            2,
            72,
            54,
            UiPackId::Load,
            std::sync::Arc::from(quantized.as_slice()),
            UiRect::new(10.0, 10.0, 72.0, 54.0),
        );
        ui_renderer.submit(&mut engine, &dl2);
        let second_tex = ui_renderer.dynamic_indexed_tex.expect("indexed slot").3;
        assert_eq!(
            first_tex, second_tex,
            "indexed thumbnail slot must reuse TextureId"
        );

        engine.flush();
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut px_check,
                320,
                240,
                320 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        let bg_off = (200 * 320 + 200) * 4;
        assert!(
            px_check[bg_off + 1] > 100 && px_check[bg_off + 2] > 120,
            "GrabbedBackdrop should reproduce captured teal frame"
        );
        let th_off = (30 * 320 + 30) * 4;
        assert!(
            px_check[th_off] > 150 && px_check[th_off + 1] > 100,
            "IndexedImage should render quantized warm yellow thumbnail"
        );
        ui_renderer.clear_gpu_assets(&mut engine);
        assert!(ui_renderer.dynamic_indexed_tex.is_none());
    }

    #[test]
    fn centered_image_quad_stays_exact_size_and_symmetric_around_anchor() {
        let _guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut engine = match RenderEngine::new_offscreen(RenderConfig {
            width: 64,
            height: 64,
            ..RenderConfig::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut rgba = Vec::with_capacity(10 * 10 * 4);
        for _ in 0..100 {
            rgba.extend_from_slice(&[255, 0, 0, 255]);
        }
        let tex = engine
            .upload_rgba8_mips(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: 10,
                    height: 10,
                    data: &rgba,
                }],
                false,
                false,
            )
            .expect("create 10x10 red sprite");
        let mut ui = UiRenderer::new(&mut engine).expect("ui renderer");
        ui.uploaded_images
            .entry(UiPackId::Esc16)
            .or_default()
            .insert(
                "i_test_icon".to_owned(),
                Some(UploadedImage {
                    texture: tex,
                    width: 10,
                    height: 10,
                }),
            );

        // Draw 10x10 icon scaled 2x (= 20x20) centered at (32, 32) -> spans [22..42) x [22..42).
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(64, 64), false);
        dl.image_native_centered(
            UiImageRef::esc16("i_test_icon"),
            32.0,
            32.0,
            2.0,
            true,
            false,
        );
        ui.submit(&mut engine, &dl);
        engine.flush();

        let mut px = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut px,
                64,
                64,
                64 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        let is_red = |x: usize, y: usize| -> bool {
            let off = (y * 64 + x) * 4;
            px[off] > 200 && px[off + 1] < 20 && px[off + 2] < 20
        };
        // Exact bounds: [22..42) x [22..42) is red; 1 px outside (21 and 42) is black!
        assert!(is_red(23, 23) && is_red(32, 32) && is_red(40, 40));
        assert!(!is_red(20, 32), "left edge must not extend past x=22");
        assert!(
            !is_red(43, 32),
            "right edge must not stretch to 1.5x (x=52)!"
        );
        assert!(!is_red(32, 20), "top edge must not extend past y=22");
        assert!(
            !is_red(32, 43),
            "bottom edge must not stretch to 1.5x (y=52)!"
        );
        ui.clear_gpu_assets(&mut engine);
    }

    #[test]
    fn push_text_quads_clips_per_line_without_truncating_subsequent_lines() {
        // 1. Mono8x16: width 8px per glyph, line_height 16px. With max_width = 25px,
        //    "ABCDEFGH\nXY" fits 3 glyphs on line 1 (24px < 25px; 4th sees rem_w=1 < 8)
        //    and MUST still emit both glyphs on line 2 at y = 16.
        let mono = FontAtlas::Mono8x16 {
            texture: TextureId(0),
        };
        let mut verts = Vec::new();
        mono.push_text_quads(
            &mut verts,
            b"ABCDEFGH\nXY",
            TextLayout {
                x: 0.0,
                y: 0.0,
                scale: 1.0,
                color: UiColor::WHITE,
                align: TextAlign::Left,
                baseline: TextBaseline::Top,
                max_width: Some(25.0),
            },
        );
        assert_eq!(verts.len(), 5 * 6, "3 clipped line-1 + 2 line-2 glyphs");
        let line2_quads: Vec<_> = verts
            .as_chunks::<6>()
            .0
            .iter()
            .filter(|q| (q[0].pos[1] - 16.0).abs() < 1e-3)
            .collect();
        assert_eq!(
            line2_quads.len(),
            2,
            "second line must render after first line clips"
        );
        assert!(
            line2_quads[0][0].pos[0].abs() < 1e-3,
            "line 2 must reset X to line_start_x=0.0"
        );

        // 2. Retail .fon: width 10px per glyph, height 12px. Give the clipped glyph `'C'` a non-zero
        //    pre_offset to ensure it does not leak onto line 2's X origin. With max_width = 21px,
        //    "ABCDE\nXY" fits 2 glyphs on line 1 and MUST still emit 2 glyphs on line 2 starting at x = 0.
        let mut fon_widths = [10u8; 256];
        fon_widths[b'\n' as usize] = 0;
        let mut fon_pre_offsets = [0u8; 256];
        fon_pre_offsets[b'C' as usize] = 3;
        let fon = FontAtlas::Fon {
            texture: TextureId(0),
            atlas_w: 160.0,
            atlas_h: 208.0,
            font: Box::new(FonFont {
                default_width: 10,
                height: 12,
                pre_offsets: fon_pre_offsets,
                widths: fon_widths,
                row_stride: 2,
                glyphs: Vec::new(),
                atlas: openkor_formats::txr::TxrImage {
                    width: 160,
                    height: 208,
                    format: openkor_formats::txr::TxrPixelFormat::Rgb565,
                    palette: None,
                    mips: Vec::new(),
                },
            }),
        };
        verts.clear();
        fon.push_text_quads(
            &mut verts,
            b"ABCDE\nXY",
            TextLayout {
                x: 0.0,
                y: 0.0,
                scale: 1.0,
                color: UiColor::WHITE,
                align: TextAlign::Left,
                baseline: TextBaseline::Top,
                max_width: Some(21.0),
            },
        );
        assert_eq!(verts.len(), 4 * 6);
        let fon_line2: Vec<_> = verts
            .as_chunks::<6>()
            .0
            .iter()
            .filter(|q| (q[0].pos[1] - 12.0).abs() < 1e-3)
            .collect();
        assert_eq!(fon_line2.len(), 2);
        assert!(
            fon_line2[0][0].pos[0].abs() < 1e-3,
            ".fon line 2 must reset X to 0.0 without leaking clipped glyph pre_offset"
        );

        // 3. Retail .sft: cell_w 10px, height 14px. With max_width = 21px,
        //    "ABCDE\nXY" fits 2 glyphs on line 1 and MUST still emit 2 glyphs on line 2 starting at x = 0.
        let sft = FontAtlas::Sft {
            texture: TextureId(0),
            atlas_w: 160.0,
            atlas_h: 224.0,
            font: SftFont {
                first_char: 32,
                last_char: 127,
                default_width: 10,
                height: 14,
                is_proportional: false,
                widths: vec![10u8; 96],
                row_stride: 2,
                glyphs: Vec::new(),
            },
        };
        verts.clear();
        sft.push_text_quads(
            &mut verts,
            b"ABCDE\nXY",
            TextLayout {
                x: 0.0,
                y: 0.0,
                scale: 1.0,
                color: UiColor::WHITE,
                align: TextAlign::Left,
                baseline: TextBaseline::Top,
                max_width: Some(21.0),
            },
        );
        assert_eq!(verts.len(), 4 * 6);
        let sft_line2: Vec<_> = verts
            .as_chunks::<6>()
            .0
            .iter()
            .filter(|q| (q[0].pos[1] - 14.0).abs() < 1e-3)
            .collect();
        assert_eq!(sft_line2.len(), 2);
        assert!(
            sft_line2[0][0].pos[0].abs() < 1e-3,
            ".sft line 2 must reset X to 0.0"
        );

        // 4. `edit_scroll_layout` with narrow spaces (`widths[b' '] < default_width`) keeps
        //    `caret_off + caret_w <= avail_w` without space-width under-scrolling.
        let mut sp_widths = [8u8; 256];
        sp_widths[b' ' as usize] = 4;
        let sp_fon = FontAtlas::Fon {
            texture: TextureId(0),
            atlas_w: 16.0,
            atlas_h: 16.0,
            font: Box::new(FonFont {
                height: 12,
                default_width: 10,
                widths: sp_widths,
                pre_offsets: [0u8; 256],
                row_stride: 2,
                glyphs: Vec::new(),
                atlas: openkor_formats::txr::TxrImage {
                    width: 16,
                    height: 16,
                    format: openkor_formats::txr::TxrPixelFormat::Index8,
                    palette: None,
                    mips: Vec::new(),
                },
            }),
        };
        let text = b"A B C D E F G";
        let (skip, caret_off, caret_w) = sp_fon.edit_scroll_layout(text, text.len(), 32.0, 1.0);
        assert!(skip > 0);
        assert!(
            caret_off + caret_w <= 32.0,
            "caret must fit within avail_w even with narrow spaces: off={caret_off}, w={caret_w}"
        );
    }

    #[test]
    fn load_common_palette_and_ui_packs_honor_rmp_res_pro_and_common_subpaths() {
        let make_plm = |entry0: [u8; 3]| -> Vec<u8> {
            let mut rgb = [0u8; 256 * 3];
            rgb[0..3].copy_from_slice(&entry0);
            let mut plm = Vec::new();
            plm.extend_from_slice(b"PLM\0");
            plm.extend_from_slice(&(8u32 + 768).to_le_bytes());
            plm.extend_from_slice(b"PALT");
            plm.extend_from_slice(&768u32.to_le_bytes());
            plm.extend_from_slice(&rgb);
            plm
        };
        let make_bin_pal_res = |entry0: [u8; 3]| -> Vec<u8> {
            let plm = make_plm(entry0);
            let mut buf = Vec::new();
            buf.extend_from_slice(b"PALETTEFILES 1\0common.plm\0");
            buf.extend_from_slice(&(plm.len() as i32).to_le_bytes());
            buf.extend_from_slice(&plm);
            buf
        };

        // 1. Plain-text COMMON/COMMON.pro referencing `plm\common.plm` resolves under `COMMON/plm/common.plm`.
        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.create_dir_all("COMMON/plm").unwrap();
        vfs.write("COMMON/plm/common.plm", &make_plm([11, 22, 33]))
            .unwrap();
        vfs.write("COMMON/COMMON.pro", b"PALETTEFILES 1\nplm\\common.plm\n")
            .unwrap();
        let pal_pro = load_common_palette(&vfs).expect("load palette from .pro subpath");
        assert_eq!(pal_pro.rgb[0], [11, 22, 33]);

        // 2. COMMON/COMMON.RES overrides .pro, and COMMON/COMMON.RMP overrides .RES.
        vfs.write("COMMON/COMMON.RES", &make_bin_pal_res([44, 55, 66]))
            .unwrap();
        assert_eq!(load_common_palette(&vfs).unwrap().rgb[0], [44, 55, 66]);

        vfs.write("COMMON/COMMON.RMP", &make_bin_pal_res([77, 88, 99]))
            .unwrap();
        assert_eq!(load_common_palette(&vfs).unwrap().rgb[0], [77, 88, 99]);

        // 3. UI pack loader prefers `.rmp` over `.RES` when present.
        let make_bin_tex_pack = |name: &str| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"TEXTUREFILES 1\0");
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
            buf.extend_from_slice(&4i32.to_le_bytes());
            buf.extend_from_slice(&[1, 2, 3, 4]);
            buf
        };
        vfs.write("COMMON/esc16.RES", &make_bin_tex_pack("from_res.txr"))
            .unwrap();
        vfs.write("COMMON/esc16.rmp", &make_bin_tex_pack("from_rmp.txr"))
            .unwrap();
        let resolved_esc = resolve_ui_pack_path(&vfs, UiPackId::Esc16);
        assert_eq!(resolved_esc, "COMMON/esc16.rmp");
        let pack = LoadedResPack::from_bytes(vfs.read(&resolved_esc).unwrap()).unwrap();
        assert!(pack.index.contains_key("from_rmp.txr"));
        assert!(!pack.index.contains_key("from_res.txr"));
    }

    #[test]
    fn uv_clamp_spec_insets_half_texel_and_never_inverts_thin_slices() {
        let s = uv_clamp_spec(
            16.0 / 256.0,
            17.0 / 256.0,
            24.0 / 256.0,
            32.0 / 256.0,
            256.0,
            256.0,
        );
        assert!((s[0] - 16.5 / 256.0).abs() < 1e-6);
        assert!((s[1] - 17.5 / 256.0).abs() < 1e-6);
        assert!((s[2] - 23.5 / 256.0).abs() < 1e-6);
        assert!((s[3] - 31.5 / 256.0).abs() < 1e-6);

        // 1px slice must clamp cleanly to its texel center rather than inverting min > max.
        let thin = uv_clamp_spec(4.0 / 64.0, 8.0 / 64.0, 5.0 / 64.0, 9.0 / 64.0, 64.0, 64.0);
        assert!(thin[0] <= thin[2] && thin[1] <= thin[3]);
        assert!((thin[0] - 4.5 / 64.0).abs() < 1e-6);
        assert!((thin[1] - 8.5 / 64.0).abs() < 1e-6);
    }

    #[test]
    fn integer_scale_text_snaps_fractional_origin_to_exact_pixels() {
        let atlas = FontAtlas::Mono8x16 {
            texture: TextureId::INVALID,
        };
        let mut verts = Vec::new();
        atlas.push_text_quads(
            &mut verts,
            b"A",
            TextLayout {
                x: 119.33,
                y: 22.5,
                scale: 1.0,
                color: UiColor::WHITE,
                align: TextAlign::Center,
                baseline: TextBaseline::Top,
                max_width: None,
            },
        );
        assert_eq!(verts.len(), 6);
        assert_eq!(verts[0].pos[0], 115.0);
        assert_eq!(verts[0].pos[1], 23.0);
    }

    #[test]
    fn offscreen_sharp_2d_fractional_scale_text_renders_crisp_without_marker_bleed() {
        let _guard = LIB_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
            width: 320,
            height: 96,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            ..RenderConfig::default()
        }) else {
            return;
        };

        // 1. Synthetic atlas: bright-red marker row (y=0) directly above pure-white glyph rows
        //    (y=1..9). Under `sharp_2d` + `uv_clamp_spec` at fractional 1.6x, zero red may bleed
        //    into the rendered glyph quad `[y0..y1]`.
        let (aw, ah) = (16usize, 16usize);
        let mut tex_rgba = vec![0u8; aw * ah * 4];
        for x in 0..aw {
            let o = x * 4;
            tex_rgba[o..o + 4].copy_from_slice(&[255, 0, 0, 255]);
        }
        for y in 1..9 {
            for x in 0..8 {
                let o = (y * aw + x) * 4;
                tex_rgba[o..o + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let synth_tex = engine
            .upload_rgba8_mips(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: aw as u32,
                    height: ah as u32,
                    data: &tex_rgba,
                }],
                true,
                false,
            )
            .expect("upload synth atlas");
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let (u0, v0, u1, v1) = (0.0, 1.0 / 16.0, 8.0 / 16.0, 9.0 / 16.0);
        let mut synth_verts = Vec::new();
        push_quad_clamped(
            &mut synth_verts,
            [10.0, 10.0, 10.0 + 8.0 * 1.6, 10.0 + 8.0 * 1.6],
            [u0, v0, u1, v1],
            uv_clamp_spec(u0, v0, u1, v1, aw as f32, ah as f32),
            UiColor::WHITE,
        );
        engine.draw_2d_quads_scissored(
            &Draw2DBatchDesc {
                source: Quad2DSource::Texture(synth_tex),
                logical_width: 320,
                logical_height: 96,
                output_box: ScissorRect {
                    x: 0,
                    y: 0,
                    width: 320,
                    height: 96,
                },
                filter: FilterMode::Linear,
                color_key: true,
                sharp_2d: true,
            },
            None,
            &synth_verts,
        );
        engine.flush();
        let mut rgba = vec![0u8; 320 * 96 * 4];
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                320,
                96,
                320 * 4,
                ReadbackFormat::Rgba8,
            )
            .expect("readback synth");
        let mut white_inside = 0usize;
        let mut red_bleed_inside = 0usize;
        for y in 10..23usize {
            for x in 10..23usize {
                let o = (y * 320 + x) * 4;
                if rgba[o] > 200 && rgba[o + 1] > 200 && rgba[o + 2] > 200 {
                    white_inside += 1;
                }
                if rgba[o] > rgba[o + 1].saturating_add(8) {
                    red_bleed_inside += 1;
                }
            }
        }
        assert!(
            white_inside >= 100,
            "expected white glyph pixels, got {white_inside}"
        );
        assert_eq!(
            red_bleed_inside, 0,
            "uv_clamp_spec must block marker-row red bleed inside glyph quad"
        );
        engine.destroy_texture(synth_tex);

        // 2. Retail `matrix.fon` at fractional 1.6x renders crisp dark ink on green LCD.
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("matrix.fon").is_file() {
            return;
        }
        let vfs = HostFs::with_root(&game_dir);
        let mut ui = UiRenderer::new(&mut engine).expect("ui renderer");
        ui.load_retail_assets(&mut engine, &vfs);

        let bg = [110u8, 130u8, 95u8];
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(320, 96), false);
        dl.rect(
            UiRect::new(0.0, 0.0, 320.0, 96.0),
            UiColor::rgba(bg[0], bg[1], bg[2], 255),
        );
        dl.text_retail(
            UiFontId::MatrixFon,
            16.0,
            64.0,
            1.6,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            "86 км/ч",
        );
        ui.submit(&mut engine, &dl);
        engine.flush();
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                320,
                96,
                320 * 4,
                ReadbackFormat::Rgba8,
            )
            .expect("readback retail");
        let ink_in_band = (32..66usize)
            .flat_map(|y| (16..180usize).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let o = (y * 320 + x) * 4;
                rgba[o].abs_diff(bg[0]) > 25
                    || rgba[o + 1].abs_diff(bg[1]) > 25
                    || rgba[o + 2].abs_diff(bg[2]) > 25
            })
            .count();
        assert!(
            ink_in_band >= 80,
            "expected crisp 1.6x sharp_2d matrix.fon ink pixels, got {ink_in_band}"
        );
        ui.clear_gpu_assets(&mut engine);
    }

    #[test]
    fn offscreen_retail_multiplayer_ui_screens_render_from_load_and_esc16_packs() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("LOAD.RES").is_file() || !game_dir.join("COMMON/esc16.RES").is_file() {
            return;
        }
        let _guard = LIB_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
            width: 800,
            height: 600,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            ..RenderConfig::default()
        }) else {
            return;
        };
        let vfs = HostFs::with_root(&game_dir);
        let mut ui_renderer = UiRenderer::new(&mut engine).unwrap();
        ui_renderer.load_retail_assets(&mut engine, &vfs);

        // Verify key retail MP textures/masks exist across LOAD.RES and COMMON/esc16.RES.
        for img in [
            UiImageRef::load("n\\backMult.txr"),
            UiImageRef::load("n\\backMultConn.txr"),
            UiImageRef::load("n\\Peter0.msk"),
            UiImageRef::load("h\\backHost.txr"),
            UiImageRef::load("h\\backHostNext.txr"),
            UiImageRef::load("p\\MenuPopupB.msk"),
            UiImageRef::load("p\\MenuPopupA1.msk"),
            UiImageRef::esc16("m_16\\BackConnect.txr"),
            UiImageRef::esc16("m_16\\backwin1.txr"),
            UiImageRef::esc16("m_16\\backloose3.txr"),
            UiImageRef::esc16("m_16\\backwin2.txr"),
            UiImageRef::esc16("m_16\\backloose4.txr"),
            UiImageRef::esc16("m_16\\backf2tball.txr"),
        ] {
            assert!(
                ui_renderer.resolve_image_size(&mut engine, &img).is_some(),
                "missing retail MP asset: {}",
                img.name
            );
        }

        let mut controller = openkor_ui::UiController::new(true, "Host.pl1");
        controller.load_mess(&vfs);
        controller.mp_mode = 1;
        let snap = openkor_ui::HudSnapshot {
            mp_mode: 1,
            mp_race_type: 2,
            score_rows: vec![
                openkor_ui::ScoreRow {
                    name: "Host".to_owned(),
                    value: 1000.0,
                    is_money: true,
                },
                openkor_ui::ScoreRow {
                    name: "Client".to_owned(),
                    value: 400.0,
                    is_money: true,
                },
            ],
            ..openkor_ui::HudSnapshot::default()
        };

        let screens: Vec<(
            &str,
            openkor_ui::UiScreen,
            Option<openkor_ui::EconomyDialog>,
        )> = vec![
            (
                "Multiplayer",
                openkor_ui::UiScreen::open_multiplayer(&controller.options),
                None,
            ),
            (
                "MpHost",
                openkor_ui::UiScreen::open_mp_host(&controller.options),
                None,
            ),
            (
                "MpPopup::HostLobby",
                openkor_ui::UiScreen::MpPopup {
                    kind: openkor_ui::MpPopupKind::HostLobby {
                        players: vec!["Host".to_owned(), "Client".to_owned()],
                    },
                    selected_btn: 0,
                },
                None,
            ),
            (
                "MpConnect",
                openkor_ui::UiScreen::open_mp_connect(
                    true,
                    vec![("Host".to_owned(), true), ("Client".to_owned(), false)],
                ),
                None,
            ),
            (
                "MpEndGame",
                openkor_ui::UiScreen::InGame,
                Some(openkor_ui::EconomyDialog::open_end_game(
                    openkor_ui::EndGameMode::MpTballWin,
                )),
            ),
        ];

        let mut rgba = vec![0u8; 800 * 600 * 4];
        for (label, screen, eco) in screens {
            controller.screen = screen;
            controller.economy = eco;
            engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            let dl = controller.build_draw_list(800, 600, &snap);
            assert!(
                !dl.commands.is_empty(),
                "expected draw commands for MP screen {label}"
            );
            ui_renderer.submit(&mut engine, &dl);
            engine.flush();
            engine
                .readback(
                    ReadbackSource::Scene,
                    None,
                    &mut rgba,
                    800,
                    600,
                    800 * 4,
                    ReadbackFormat::Rgba8,
                )
                .expect("readback MP screen");
            let non_black = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
                .count();
            assert!(
                non_black > 20_000,
                "expected non-empty rasterized retail MP screen for {label}, got {non_black} lit pixels"
            );
        }
        ui_renderer.clear_gpu_assets(&mut engine);
    }

    #[test]
    fn ui_line_aa_emits_three_strips_and_smooths_opaque_diagonals() {
        // 1. Unit geometry checks: 18 vertices (3 strips), degenerate skip, finite coordinates.
        let mut verts = Vec::new();
        push_line_quad(
            &mut verts,
            10.0,
            10.0,
            10.0,
            10.0,
            1.5,
            UiColor::MAP_ROAD_GREEN,
        );
        assert!(verts.is_empty(), "zero-length line must be skipped");
        push_line_quad(
            &mut verts,
            8.0,
            8.0,
            120.0,
            90.0,
            1.25,
            UiColor::MAP_ROAD_GREEN,
        );
        assert_eq!(verts.len(), 18, "3-strip AA line must emit 18 vertices");
        assert!(
            verts.iter().any(|v| v.color[3] == 0) && verts.iter().any(|v| v.color[3] == 255),
            "AA fringes must taper to 0 alpha while core stays opaque"
        );

        // 2. Offscreen GPU render: opaque diagonal road line (`a = 255`) blends smooth edge pixels
        //    while axis-aligned `rect_outline` stays crisp.
        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 128,
            height: 128,
            ..crate::RenderConfig::default()
        })
        .expect("offscreen engine");
        let mut ui = UiRenderer::new(&mut engine).expect("ui renderer");
        let mut dl = openkor_ui::UiDrawList::new(
            openkor_ui::LogicalCanvas::FullViewport {
                width: 128.0,
                height: 128.0,
            },
            false,
        );
        dl.line(12.0, 16.0, 112.0, 88.0, 1.25, UiColor::MAP_ROAD_GREEN);
        dl.rect_outline(
            openkor_ui::UiRect::new(4.0, 100.0, 40.0, 20.0),
            2.0,
            UiColor::MAP_BORDER_BLUE,
        );
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine.resolve_hdr_to_ldr();
        ui.submit(&mut engine, &dl);
        engine.flush();
        let mut rgba = vec![0u8; 128 * 128 * 4];
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut rgba,
                128,
                128,
                128 * 4,
                ReadbackFormat::Rgba8,
            )
            .expect("readback");
        let mut intermediate_green = 0usize;
        for y in 12..94usize {
            for x in 10..116usize {
                let g = rgba[(y * 128 + x) * 4 + 1];
                if g > 12 && g < 240 {
                    intermediate_green += 1;
                }
            }
        }
        assert!(
            intermediate_green >= 30,
            "opaque diagonal UiDrawCmd::Line must produce smooth anti-aliased edge pixels, got {intermediate_green}"
        );
        // Top edge of RectOutline at y=100, x=20 must stay pure crisp blue with zero green bleed.
        let r_off = (100 * 128 + 20) * 4;
        assert!(rgba[r_off + 2] >= 240 && rgba[r_off] == 0);
        ui.clear_gpu_assets(&mut engine);
    }
}
