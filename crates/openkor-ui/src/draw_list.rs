//! Resolution-independent 2D UI draw list (`UiDrawList`), retail `.txr`/`.msk` asset
//! references, all 9 retail bitmap fonts, and 4:3 letterbox / Hor+ layout math.

use std::sync::Arc;

/// RGBA8 color (`[r, g, b, a]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UiColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl UiColor {
    pub const WHITE: Self = Self::rgba(255, 255, 255, 255);
    pub const BLACK: Self = Self::rgba(0, 0, 0, 255);
    pub const PANEL_BG: Self = Self::rgba(14, 18, 24, 212);
    pub const PANEL_BORDER: Self = Self::rgba(92, 122, 152, 235);
    pub const ACCENT: Self = Self::rgba(240, 192, 64, 255);
    pub const ACCENT_DIM: Self = Self::rgba(160, 128, 44, 220);
    pub const BUTTON_BG: Self = Self::rgba(28, 36, 48, 224);
    pub const BUTTON_SEL: Self = Self::rgba(58, 86, 122, 245);
    pub const TEXT_MUTED: Self = Self::rgba(170, 182, 198, 255);
    pub const GREEN: Self = Self::rgba(64, 220, 96, 255);
    /// Retail `Map_Draw` road color `Pixel_Pack(0, 255, 120)` (`game_shell.cpp:10547`).
    pub const MAP_ROAD_GREEN: Self = Self::rgb(0, 255, 120);
    /// Retail `Map_Draw` minimap border color `Pixel_Pack(0, 120, 255)` (`game_shell.cpp:10521`).
    pub const MAP_BORDER_BLUE: Self = Self::rgb(0, 120, 255);
    /// Retail `COMMON.RES` `palette[5]` (`Hud_Fill` red bar).
    pub const RETAIL_RED: Self = Self::rgb(255, 0, 0);
    /// Retail `COMMON.RES` `palette[6]` (`Hud_Fill` yellow bar).
    pub const RETAIL_YELLOW: Self = Self::rgb(255, 255, 0);
    /// Retail `LOAD.RES` (`menu_.plm`) `palette[6]` (`gDefaultStateDataTmp2.mTextColor`): front-end normal text.
    pub const MENU_TEXT: Self = Self::rgb(140, 255, 170);
    /// Retail `LOAD.RES` (`menu_.plm`) `palette[7]` (`gDefaultStateDataTmp3.mTextColor`): front-end selected/hover text.
    pub const MENU_TEXT_SELECTED: Self = Self::rgb(245, 255, 155);
    pub const RED: Self = Self::rgba(235, 64, 64, 255);
    pub const AMBER: Self = Self::rgba(245, 178, 48, 255);
    pub const CYAN: Self = Self::rgba(72, 200, 235, 255);

    #[inline]
    #[must_use]
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    #[must_use]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    #[inline]
    #[must_use]
    pub fn to_f32_rgba(self) -> [f32; 4] {
        [
            f32::from(self.r) / 255.0,
            f32::from(self.g) / 255.0,
            f32::from(self.b) / 255.0,
            f32::from(self.a) / 255.0,
        ]
    }
}

/// Logical 2D rectangle (`x, y` top-left).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl UiRect {
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    #[must_use]
    pub fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    #[inline]
    #[must_use]
    pub fn inset(self, pad: f32) -> Self {
        Self {
            x: self.x + pad,
            y: self.y + pad,
            w: (self.w - 2.0 * pad).max(0.0),
            h: (self.h - 2.0 * pad).max(0.0),
        }
    }
}

/// Retail `.res` archive owning a 2D UI `.txr` or `.msk` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UiPackId {
    /// `COMMON/esc16.RES` (all in-game HUD, side panels, map icons, mirror frames, ESC & economy screens).
    Esc16,
    /// `COMMON/ind16.RES` (loading screen, popups, cursors, tooltips).
    Ind16,
    /// `LOAD.RES` (front-end menus & controls).
    Load,
    /// Loose PNG image read directly from [`openkor_vfs::Vfs`] (e.g. `vehicles/<id>/preview.png`).
    VfsPng,
}

impl UiPackId {
    #[inline]
    #[must_use]
    pub const fn vfs_path(self) -> &'static str {
        match self {
            Self::Esc16 => "COMMON/esc16.RES",
            Self::Ind16 => "COMMON/ind16.RES",
            Self::Load => "LOAD.RES",
            Self::VfsPng => "",
        }
    }
}

/// Named reference to a `.txr` or `.msk` entry inside a retail `.res` pack.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UiImageRef {
    pub pack: UiPackId,
    /// Normalized lowercase entry path with `\` separators (e.g. `"m16\\tablo.txr"`).
    pub name: String,
}

impl UiImageRef {
    #[must_use]
    pub fn new(pack: UiPackId, name: impl AsRef<str>) -> Self {
        Self {
            pack,
            name: normalize_res_asset_name(name.as_ref()),
        }
    }

    #[inline]
    #[must_use]
    pub fn esc16(name: impl AsRef<str>) -> Self {
        Self::new(UiPackId::Esc16, name)
    }

    #[inline]
    #[must_use]
    pub fn ind16(name: impl AsRef<str>) -> Self {
        Self::new(UiPackId::Ind16, name)
    }

    #[inline]
    #[must_use]
    pub fn load(name: impl AsRef<str>) -> Self {
        Self::new(UiPackId::Load, name)
    }

    /// Creates a VFS-backed PNG image reference, preserving forward `/` separators.
    #[inline]
    #[must_use]
    pub fn vfs_png(path: impl AsRef<str>) -> Self {
        Self {
            pack: UiPackId::VfsPng,
            name: path.as_ref().trim().replace('\\', "/"),
        }
    }
}

/// Normalizes a retail `.res` asset path to lowercase ASCII with `\` separators.
#[must_use]
pub fn normalize_res_asset_name(name: &str) -> String {
    let base = name.split_whitespace().next().unwrap_or(name);
    base.bytes()
        .map(|b| match b {
            b'/' => '\\',
            b'A'..=b'Z' => (b + 32) as char,
            other => other as char,
        })
        .collect()
}

/// All 9 retail bitmap fonts plus the built-in 8×8 fallback font.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum UiFontId {
    /// Retail `MENU.SFT` (fixed-width 1-bit CP1251 font).
    #[default]
    MenuSft,
    /// Retail `D1.SFT` (proportional 1-bit HUD font).
    D1Sft,
    /// Retail `MENU.FON` (8-bit paletted TGA menu font).
    MenuFon,
    /// Retail `LARGE.FON` (large title TGA font).
    LargeFon,
    /// Retail `menublk.fon` (dark menu TGA font).
    MenuBlkFon,
    /// Retail `icon.fon` (top dashboard LCD digits & status icon glyphs).
    IconFon,
    /// Retail `matrix.fon` (`Messages_Get1288()`, top dashboard labels & pager text).
    MatrixFon,
    /// Retail `matrix1.fon` (`g_hd_font`, F1–F3 overlays & map town labels).
    Matrix1Fon,
    /// Retail `matrix2.fon` (`g_hd_font2`, blinking urgent/illegal order highlight).
    Matrix2Fon,
    /// Crisp built-in 8×8 fallback font for `dev_menu` and unit tests without retail files.
    Mono8x16,
}

impl UiFontId {
    /// Retail VFS filename for this font slot (`None` for built-in [`UiFontId::Mono8x16`]).
    #[inline]
    #[must_use]
    pub const fn vfs_filename(self) -> Option<&'static str> {
        match self {
            Self::MenuSft => Some("MENU.SFT"),
            Self::D1Sft => Some("D1.SFT"),
            Self::MenuFon => Some("MENU.FON"),
            Self::LargeFon => Some("LARGE.FON"),
            Self::MenuBlkFon => Some("menublk.fon"),
            Self::IconFon => Some("icon.fon"),
            Self::MatrixFon => Some("matrix.fon"),
            Self::Matrix1Fon => Some("matrix1.fon"),
            Self::Matrix2Fon => Some("matrix2.fon"),
            Self::Mono8x16 => None,
        }
    }
}

/// Text horizontal alignment inside a target position or box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

/// Vertical anchor for text `y` coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextBaseline {
    /// `y` is the top edge of the glyph box `[y, y + h]`.
    #[default]
    Top,
    /// `y` is the retail `Font_DrawText` baseline/bottom edge `[y - h, y]`.
    Bottom,
}

/// Coordinate space of a [`UiDrawList`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LogicalCanvas {
    /// Centered 4:3 `800x600` logical canvas with black pillarboxes/letterboxes on widescreen.
    Letterbox4x3 { width: f32, height: f32 },
    /// Full native viewport in logical pixel coordinates (`Hor+` 3D HUD & overlays).
    FullViewport { width: f32, height: f32 },
}

impl LogicalCanvas {
    #[must_use]
    pub const fn menu_800x600() -> Self {
        Self::Letterbox4x3 {
            width: 800.0,
            height: 600.0,
        }
    }

    #[must_use]
    pub fn full_viewport(w: u32, h: u32) -> Self {
        Self::FullViewport {
            width: w.max(1) as f32,
            height: h.max(1) as f32,
        }
    }

    #[must_use]
    pub const fn size(self) -> (f32, f32) {
        match self {
            Self::Letterbox4x3 { width, height } | Self::FullViewport { width, height } => {
                (width, height)
            }
        }
    }

    /// Maps physical pixel coordinates `(px, py)` inside `(viewport_w, viewport_h)` to this canvas.
    #[must_use]
    pub fn physical_to_logical(
        self,
        px: f32,
        py: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) -> (f32, f32) {
        match self {
            Self::FullViewport { width, height } => {
                let vw = viewport_w.max(1.0);
                let vh = viewport_h.max(1.0);
                (
                    (px * width / vw).clamp(0.0, width),
                    (py * height / vh).clamp(0.0, height),
                )
            }
            Self::Letterbox4x3 { width, height } => {
                let lb = letterbox_4x3(viewport_w, viewport_h, width, height);
                let lx = ((px - lb.x) * width / lb.w.max(1.0)).clamp(0.0, width);
                let ly = ((py - lb.y) * height / lb.h.max(1.0)).clamp(0.0, height);
                (lx, ly)
            }
        }
    }
}

/// Computes the centered aspect-preserving letterbox rectangle for `logical_w x logical_h`
/// inside `viewport_w x viewport_h`.
#[must_use]
pub fn letterbox_4x3(viewport_w: f32, viewport_h: f32, logical_w: f32, logical_h: f32) -> UiRect {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let lw = logical_w.max(1.0);
    let lh = logical_h.max(1.0);
    let scale = (vw / lw).min(vh / lh);
    let rw = (lw * scale).max(1.0);
    let rh = (lh * scale).max(1.0);
    UiRect::new((vw - rw) * 0.5, (vh - rh) * 0.5, rw, rh)
}

/// Single 2D UI draw command emitted in deterministic painter order.
#[derive(Debug, Clone, PartialEq)]
pub enum UiDrawCmd {
    /// Filled rectangle (opaque when `color.a == 255`, alpha-blended otherwise).
    SolidRect { rect: UiRect, color: UiColor },
    /// 2D line segment expanded to a screen-space quad of `thickness` logical pixels.
    Line {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        thickness: f32,
        color: UiColor,
    },
    /// Retail `.txr` or `.msk` sprite resolved lazily by `UiAssetBank`.
    ///
    /// When `rect.w <= 0.0` or `rect.h <= 0.0`, the renderer substitutes the image's native
    /// width/height multiplied by `scale` (`Bitmap_Draw`/`Gfx_DrawImage` semantics).
    Image {
        image: UiImageRef,
        rect: UiRect,
        src_rect: Option<UiRect>,
        scale: f32,
        tint: UiColor,
        color_key: bool,
        nearest: bool,
        /// When `true`, `(rect.x, rect.y)` specifies the center of the resolved destination image
        /// rather than its top-left corner (used for resolution-independent map/minimap icons).
        centered: bool,
    },
    /// UTF-8 text rendered with the selected bitmap font (encoded to CP1251 at render time).
    Text {
        font: UiFontId,
        x: f32,
        y: f32,
        scale: f32,
        color: UiColor,
        align: TextAlign,
        baseline: TextBaseline,
        max_width: Option<f32>,
        text: String,
    },
    /// Retail single-line `EditBox` text + optional 300 ms blinking 3px underline caret
    /// (`TextField_Draw`): horizontally scrolls text by real glyph widths so the
    /// caret stays inside `rect`.
    EditField {
        font: UiFontId,
        rect: UiRect,
        scale: f32,
        color: UiColor,
        text: String,
        cursor_char_idx: usize,
        show_caret: bool,
    },
    /// Retail 500 ms hover tooltip pill (`tip1_left`/`tip1_midd`/`tip1_right` + `menublk.fon`
    /// text) sized dynamically from actual `FontAtlas` glyph widths (`Hud_Frame`).
    TooltipBanner {
        pack: UiPackId,
        prefix: &'static str,
        font: UiFontId,
        pointer: (f32, f32),
        canvas_w: f32,
        scale: f32,
        text: String,
    },
    /// Raw CP1251 byte-slice text rendered directly with a retail `.fon`/`.sft` font
    /// (supports `icon.fon` special glyph codes such as `Hd_Lit`, `?P..Y`, `OP..Y`, `KL`/`MN`).
    TextBytes {
        font: UiFontId,
        x: f32,
        y: f32,
        scale: f32,
        color: UiColor,
        align: TextAlign,
        baseline: TextBaseline,
        max_width: Option<f32>,
        bytes: Vec<u8>,
    },
    /// Palette-indexed 8-bit image (e.g., `72×54` `.pl1` / `.mvp` thumbnail decoded with
    /// `palette_pack`'s `.plm` palette into a single reusable GPU texture slot).
    IndexedImage {
        /// Deterministic content hash for GPU texture slot reuse.
        key: u64,
        width: u32,
        height: u32,
        palette_pack: UiPackId,
        pixels: Arc<[u8]>,
        rect: UiRect,
    },
    /// Full-viewport blit of the renderer's captured native 3D scene (`Quad2DSource::GrabbedScene`),
    /// matching retail `Screen_Grab` (`g_6ce4f4`) behind ESC menus and singleplayer `F1–F3` overlays.
    GrabbedBackdrop,
    /// Push a logical-coordinate scissor clip rectangle.
    SetScissor(Option<UiRect>),
}

/// Complete deterministic 2D draw list for one UI frame.
#[derive(Debug, Clone, PartialEq)]
pub struct UiDrawList {
    pub canvas: LogicalCanvas,
    pub clear_black: bool,
    pub commands: Vec<UiDrawCmd>,
}

impl UiDrawList {
    #[must_use]
    pub fn new(canvas: LogicalCanvas, clear_black: bool) -> Self {
        Self {
            canvas,
            clear_black,
            commands: Vec::new(),
        }
    }

    pub fn rect(&mut self, rect: UiRect, color: UiColor) {
        if rect.w > 0.0 && rect.h > 0.0 && color.a > 0 {
            self.commands.push(UiDrawCmd::SolidRect { rect, color });
        }
    }

    pub fn rect_outline(&mut self, rect: UiRect, thickness: f32, color: UiColor) {
        if rect.w <= 0.0 || rect.h <= 0.0 || thickness <= 0.0 {
            return;
        }
        let t = thickness;
        self.rect(UiRect::new(rect.x, rect.y, rect.w, t), color);
        self.rect(UiRect::new(rect.x, rect.y + rect.h - t, rect.w, t), color);
        self.rect(
            UiRect::new(rect.x, rect.y + t, t, (rect.h - 2.0 * t).max(0.0)),
            color,
        );
        self.rect(
            UiRect::new(
                rect.x + rect.w - t,
                rect.y + t,
                t,
                (rect.h - 2.0 * t).max(0.0),
            ),
            color,
        );
    }

    pub fn panel(&mut self, rect: UiRect, bg: UiColor, border: UiColor) {
        self.rect(rect, bg);
        self.rect_outline(rect, 1.5, border);
    }

    pub fn button(&mut self, rect: UiRect, label: &str, selected: bool, font: UiFontId) {
        let bg = if selected {
            UiColor::BUTTON_SEL
        } else {
            UiColor::BUTTON_BG
        };
        let border = if selected {
            UiColor::ACCENT
        } else {
            UiColor::PANEL_BORDER
        };
        let text_color = if selected {
            UiColor::ACCENT
        } else {
            UiColor::WHITE
        };
        self.panel(rect, bg, border);
        self.text(
            font,
            rect.x + rect.w * 0.5,
            rect.y + (rect.h - 14.0).max(2.0) * 0.5,
            1.0,
            text_color,
            TextAlign::Center,
            label,
        );
    }

    pub fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, thickness: f32, color: UiColor) {
        if thickness > 0.0 && color.a > 0 {
            self.commands.push(UiDrawCmd::Line {
                x0,
                y0,
                x1,
                y1,
                thickness,
                color,
            });
        }
    }

    /// Draws a retail `.txr` or `.msk` image into an explicit destination rectangle.
    pub fn image_rect(
        &mut self,
        image: UiImageRef,
        rect: UiRect,
        src_rect: Option<UiRect>,
        tint: UiColor,
        color_key: bool,
        nearest: bool,
    ) {
        if rect.w > 0.0 && rect.h > 0.0 && tint.a > 0 {
            self.commands.push(UiDrawCmd::Image {
                image,
                rect,
                src_rect,
                scale: 1.0,
                tint,
                color_key,
                nearest,
                centered: false,
            });
        }
    }

    /// Draws a retail `.txr` or `.msk` image at `(x, y)` using its native pixel size × `scale`
    /// (matching retail `Bitmap_Draw(surf, x, y, bmp)` and `Gfx_DrawImage(surf, x, y, msk, 0)`).
    pub fn image_native(
        &mut self,
        image: UiImageRef,
        x: f32,
        y: f32,
        scale: f32,
        color_key: bool,
        nearest: bool,
    ) {
        if scale > 0.0 {
            self.commands.push(UiDrawCmd::Image {
                image,
                rect: UiRect::new(x, y, 0.0, 0.0),
                src_rect: None,
                scale,
                tint: UiColor::WHITE,
                color_key,
                nearest,
                centered: false,
            });
        }
    }

    /// Draws a retail `.txr` or `.msk` image centered at `(cx, cy)` using its native pixel size × `scale`.
    pub fn image_native_centered(
        &mut self,
        image: UiImageRef,
        cx: f32,
        cy: f32,
        scale: f32,
        color_key: bool,
        nearest: bool,
    ) {
        if scale > 0.0 {
            self.commands.push(UiDrawCmd::Image {
                image,
                rect: UiRect::new(cx, cy, 0.0, 0.0),
                src_rect: None,
                scale,
                tint: UiColor::WHITE,
                color_key,
                nearest,
                centered: true,
            });
        }
    }

    /// Draws UTF-8 text with top-left vertical alignment (`TextBaseline::Top`).
    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        font: UiFontId,
        x: f32,
        y: f32,
        scale: f32,
        color: UiColor,
        align: TextAlign,
        text: impl Into<String>,
    ) {
        let s = text.into();
        if !s.is_empty() && color.a > 0 && scale > 0.0 {
            self.commands.push(UiDrawCmd::Text {
                font,
                x,
                y,
                scale,
                color,
                align,
                baseline: TextBaseline::Top,
                max_width: None,
                text: s,
            });
        }
    }

    /// Draws UTF-8 text with top-left vertical alignment clipped to `max_width`.
    #[allow(clippy::too_many_arguments)]
    pub fn text_clipped(
        &mut self,
        font: UiFontId,
        x: f32,
        y: f32,
        scale: f32,
        color: UiColor,
        align: TextAlign,
        max_width: f32,
        text: impl Into<String>,
    ) {
        let s = text.into();
        if !s.is_empty() && color.a > 0 && scale > 0.0 && max_width > 0.0 {
            self.commands.push(UiDrawCmd::Text {
                font,
                x,
                y,
                scale,
                color,
                align,
                baseline: TextBaseline::Top,
                max_width: Some(max_width),
                text: s,
            });
        }
    }

    /// Draws UTF-8 text using exact retail `Font_DrawText` bottom baseline (`TextBaseline::Bottom`).
    #[allow(clippy::too_many_arguments)]
    pub fn text_retail(
        &mut self,
        font: UiFontId,
        x: f32,
        y: f32,
        scale: f32,
        color: UiColor,
        align: TextAlign,
        max_width: Option<f32>,
        text: impl Into<String>,
    ) {
        let s = text.into();
        if !s.is_empty() && color.a > 0 && scale > 0.0 {
            self.commands.push(UiDrawCmd::Text {
                font,
                x,
                y,
                scale,
                color,
                align,
                baseline: TextBaseline::Bottom,
                max_width,
                text: s,
            });
        }
    }

    /// Emits a horizontally scrolling retail editbox (`TextField_Draw`) with optional 3px caret.
    #[allow(clippy::too_many_arguments)]
    pub fn edit_field(
        &mut self,
        font: UiFontId,
        rect: UiRect,
        scale: f32,
        color: UiColor,
        text: impl Into<String>,
        cursor_char_idx: usize,
        show_caret: bool,
    ) {
        self.commands.push(UiDrawCmd::EditField {
            font,
            rect,
            scale,
            color,
            text: text.into(),
            cursor_char_idx,
            show_caret,
        });
    }

    /// Emits a retail tooltip pill measured from exact `font` glyph widths (`Hud_Frame`).
    #[allow(clippy::too_many_arguments)]
    pub fn tooltip_banner(
        &mut self,
        pack: UiPackId,
        prefix: &'static str,
        font: UiFontId,
        pointer: (f32, f32),
        canvas_w: f32,
        scale: f32,
        text: impl Into<String>,
    ) {
        self.commands.push(UiDrawCmd::TooltipBanner {
            pack,
            prefix,
            font,
            pointer,
            canvas_w,
            scale,
            text: text.into(),
        });
    }

    /// Draws raw CP1251 bytes using exact retail `Font_DrawText` bottom baseline.
    #[allow(clippy::too_many_arguments)]
    pub fn text_bytes_retail(
        &mut self,
        font: UiFontId,
        x: f32,
        y: f32,
        scale: f32,
        color: UiColor,
        align: TextAlign,
        max_width: Option<f32>,
        bytes: impl Into<Vec<u8>>,
    ) {
        let b = bytes.into();
        if !b.is_empty() && color.a > 0 && scale > 0.0 {
            self.commands.push(UiDrawCmd::TextBytes {
                font,
                x,
                y,
                scale,
                color,
                align,
                baseline: TextBaseline::Bottom,
                max_width,
                bytes: b,
            });
        }
    }

    /// Emits a palette-indexed 8-bit image (`width * height` bytes decoded with `palette_pack`).
    pub fn indexed_image(
        &mut self,
        key: u64,
        width: u32,
        height: u32,
        palette_pack: UiPackId,
        pixels: Arc<[u8]>,
        rect: UiRect,
    ) {
        if width > 0
            && height > 0
            && rect.w > 0.0
            && rect.h > 0.0
            && pixels.len() >= (width as usize).saturating_mul(height as usize)
        {
            self.commands.push(UiDrawCmd::IndexedImage {
                key,
                width,
                height,
                palette_pack,
                pixels,
                rect,
            });
        }
    }

    /// Emits a full-viewport blit of the frozen captured 3D scene (`GrabbedScene`).
    pub fn grabbed_backdrop(&mut self) {
        self.commands.push(UiDrawCmd::GrabbedBackdrop);
    }

    pub fn set_scissor(&mut self, rect: Option<UiRect>) {
        self.commands.push(UiDrawCmd::SetScissor(rect));
    }

    /// Progress / gauge bar with background track and colored fill.
    pub fn progress_bar(&mut self, rect: UiRect, fraction: f32, fill: UiColor) {
        self.panel(rect, UiColor::rgba(10, 14, 18, 220), UiColor::PANEL_BORDER);
        let inner = rect.inset(2.0);
        let fill_w = inner.w * fraction.clamp(0.0, 1.0);
        if fill_w > 0.5 {
            self.rect(UiRect::new(inner.x, inner.y, fill_w, inner.h), fill);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_4x3_centers_on_16x9() {
        let lb = letterbox_4x3(1920.0, 1080.0, 800.0, 600.0);
        assert!((lb.x - 240.0).abs() < 0.01);
        assert!((lb.y - 0.0).abs() < 0.01);
        assert!((lb.w - 1440.0).abs() < 0.01);
        assert!((lb.h - 1080.0).abs() < 0.01);

        let canvas = LogicalCanvas::menu_800x600();
        let (lx, ly) = canvas.physical_to_logical(960.0, 540.0, 1920.0, 1080.0);
        assert!((lx - 400.0).abs() < 0.01);
        assert!((ly - 300.0).abs() < 0.01);
    }

    #[test]
    fn normalize_res_asset_name_lowercases_and_uses_backslash() {
        assert_eq!(
            normalize_res_asset_name("M_16/I_tr_my00_0.MSK"),
            "m_16\\i_tr_my00_0.msk"
        );
        assert_eq!(
            normalize_res_asset_name("m_16\\BackWin.txr noload"),
            "m_16\\backwin.txr"
        );
    }
}
