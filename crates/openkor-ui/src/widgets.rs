//! Headless 1:1 retail 2D UI widget primitives matching `src/engine/controls.cpp`,
//! `src/engine/media.cpp`, `src/truck/game_shell.cpp`, and `src/truck/helicopter.cpp`.
//!
//! Includes:
//! - 4/6-state image Push, Radio, and Check buttons (`_p/_a/_ap/_pp/_f/_ph`)
//! - Horizontal `0..=100` Sliders (left/right arrows + draggable `runner` thumb)
//! - Scrollable `ListBox`es (`atop`/`abot` or `mup`/`mrun`/`mdown`)
//! - CP1251 `EditBox` (`0x80000000` replace-on-first-char + 300 ms blinking underline)
//! - Context-aware cursors (`LOAD.RES` vs `COMMON/ind16.RES`) and 500 ms tooltip banners

use openkor_formats::cp1251::encode_cp1251;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiImageRef, UiPackId, UiRect};
use crate::input::UiKey;
use crate::mess::MessTable;

/// Visual & behavioral flavor of a retail image button (`controls.cpp:995-1143`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetailButtonKind {
    /// Fires on pointer release inside bounds (`_p/_a/_ap/_f`).
    Push,
    /// Fires on pointer press, shows `_pp`/`_ph` when selected (`_p/_a/_pp/_ap/_f/_ph`).
    Radio,
    /// Toggles on pointer press (`_p/_a/_pp/_ap/_ph`).
    Check,
}

/// File extension of retail button artwork.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonAssetExt {
    Txr,
    Msk,
}

impl ButtonAssetExt {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Txr => "txr",
            Self::Msk => "msk",
        }
    }

    #[inline]
    #[must_use]
    pub const fn color_key(self) -> bool {
        matches!(self, Self::Msk)
    }
}

/// Stateless descriptor for one retail image button rendered into [`UiDrawList`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetailButtonSpec {
    pub id: i32,
    pub pack: UiPackId,
    pub base: &'static str,
    pub ext: ButtonAssetExt,
    pub rect: UiRect,
    pub kind: RetailButtonKind,
    /// True when the `.res` pack actually contains a `*_f` disabled image.
    pub has_disabled_art: bool,
    /// True when the `.res` pack contains a `*_ph` pressed-held radio/check image.
    pub has_ph_art: bool,
}

impl RetailButtonSpec {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn push_txr(
        id: i32,
        pack: UiPackId,
        base: &'static str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        has_disabled_art: bool,
    ) -> Self {
        Self {
            id,
            pack,
            base,
            ext: ButtonAssetExt::Txr,
            rect: UiRect::new(x, y, w, h),
            kind: RetailButtonKind::Push,
            has_disabled_art,
            has_ph_art: false,
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn push_msk(
        id: i32,
        pack: UiPackId,
        base: &'static str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        has_disabled_art: bool,
    ) -> Self {
        Self {
            id,
            pack,
            base,
            ext: ButtonAssetExt::Msk,
            rect: UiRect::new(x, y, w, h),
            kind: RetailButtonKind::Push,
            has_disabled_art,
            has_ph_art: false,
        }
    }

    #[must_use]
    pub const fn radio_txr(
        id: i32,
        pack: UiPackId,
        base: &'static str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
    ) -> Self {
        Self {
            id,
            pack,
            base,
            ext: ButtonAssetExt::Txr,
            rect: UiRect::new(x, y, w, h),
            kind: RetailButtonKind::Radio,
            has_disabled_art: false,
            has_ph_art: true,
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn check_txr(
        id: i32,
        pack: UiPackId,
        base: &'static str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        has_ph_art: bool,
    ) -> Self {
        Self {
            id,
            pack,
            base,
            ext: ButtonAssetExt::Txr,
            rect: UiRect::new(x, y, w, h),
            kind: RetailButtonKind::Check,
            has_disabled_art: false,
            has_ph_art,
        }
    }

    /// Resolves the exact retail art suffix (`_p`, `_a`, `_ap`, `_pp`, `_f`, `_ph`) matching
    /// `Ctl_DrawFace` (`src/engine/controls.cpp:1333-1350`).
    #[must_use]
    pub fn asset_ref(
        &self,
        hovered: bool,
        pressed: bool,
        checked: bool,
        disabled: bool,
    ) -> UiImageRef {
        let suffix = if disabled {
            if self.has_disabled_art { "f" } else { "p" }
        } else {
            match self.kind {
                RetailButtonKind::Push => {
                    if pressed && hovered {
                        "ap"
                    } else if hovered {
                        "a"
                    } else {
                        "p"
                    }
                }
                RetailButtonKind::Radio | RetailButtonKind::Check => {
                    if pressed && hovered && self.has_ph_art {
                        "ph"
                    } else if checked && hovered {
                        "ap"
                    } else if checked {
                        "pp"
                    } else if hovered {
                        "a"
                    } else {
                        "p"
                    }
                }
            }
        };
        UiImageRef::new(
            self.pack,
            format!("{}_{suffix}.{}", self.base, self.ext.as_str()),
        )
    }

    /// Draws this button into `dl` at `rect` (optionally offset/scaled via `draw_rect`).
    pub fn draw(
        &self,
        dl: &mut UiDrawList,
        draw_rect: UiRect,
        hovered: bool,
        pressed: bool,
        checked: bool,
        disabled: bool,
    ) {
        let img = self.asset_ref(hovered, pressed, checked, disabled);
        let tint = if disabled && !self.has_disabled_art {
            UiColor::rgba(140, 140, 140, 255)
        } else {
            UiColor::WHITE
        };
        dl.image_rect(img, draw_rect, None, tint, self.ext.color_key(), false);
    }
}

/// Result of a pointer press on a [`RetailSliderSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliderPressResult {
    None,
    LeftArrow(i16),
    RightArrow(i16),
    TrackDrag(i16),
}

/// Active held-arrow repeat state for a [`RetailSliderSpec`] (`ScrollBar_Draw` `dragPart == 0/2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldSliderArrow {
    pub slider_id: i32,
    /// `-1` for left arrow, `+1` for right arrow.
    pub dir: i16,
    /// Accumulated hold time in milliseconds.
    pub accum_ms: f64,
    /// `false` during the initial delay (`220 ms`), `true` once repeating every `35 ms`.
    pub repeating: bool,
}

impl HeldSliderArrow {
    pub const INITIAL_DELAY_MS: f64 = 220.0;
    pub const REPEAT_INTERVAL_MS: f64 = 35.0;
    pub const REPEAT_STEP: i16 = 2;

    #[must_use]
    pub const fn new(slider_id: i32, dir: i16) -> Self {
        Self {
            slider_id,
            dir,
            accum_ms: 0.0,
            repeating: false,
        }
    }

    /// Advances the repeat timer by `dt_ms` and returns the signed delta to apply (`0` if not due).
    pub fn advance(&mut self, dt_ms: f64) -> i16 {
        if dt_ms <= 0.0 {
            return 0;
        }
        self.accum_ms += dt_ms;
        let mut steps = 0i16;
        if !self.repeating {
            if self.accum_ms >= Self::INITIAL_DELAY_MS {
                self.accum_ms -= Self::INITIAL_DELAY_MS;
                self.repeating = true;
                steps += 1;
            } else {
                return 0;
            }
        }
        while self.accum_ms >= Self::REPEAT_INTERVAL_MS {
            self.accum_ms -= Self::REPEAT_INTERVAL_MS;
            steps = steps.saturating_add(1);
        }
        steps
            .saturating_mul(Self::REPEAT_STEP)
            .saturating_mul(self.dir)
    }
}

/// Retail horizontal slider (`ScrollBar` with `sbKind = 1`, `range = 100`, `controls.cpp:1256-1493`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RetailSliderSpec {
    pub id: i32,
    pub pack: UiPackId,
    pub left_base: &'static str,
    pub right_base: &'static str,
    pub thumb_base: &'static str,
    /// Full bounding rectangle including left arrow, track, and right arrow.
    pub rect: UiRect,
    /// Width of each end arrow button in logical pixels (`29.0` front-end, `16.0` ESC).
    pub arrow_w: f32,
    /// Height of each end arrow button in logical pixels (`29.0` front-end, `28.0` ESC).
    pub arrow_h: f32,
    /// Width/height of the `runner` thumb (`12.0 x 22.0`).
    pub thumb_w: f32,
    pub thumb_h: f32,
}

impl RetailSliderSpec {
    /// Front-end slider (`LOAD.RES`: `aleft`, `aright`, `runner`, `29×29` arrows, `12×22` thumb).
    #[must_use]
    pub const fn front_end(id: i32, x: f32, y: f32, width: f32) -> Self {
        Self {
            id,
            pack: UiPackId::Load,
            left_base: "aleft",
            right_base: "aright",
            thumb_base: "runner",
            rect: UiRect::new(x, y, width, 29.0),
            arrow_w: 29.0,
            arrow_h: 29.0,
            thumb_w: 12.0,
            thumb_h: 22.0,
        }
    }

    /// ESC menu slider (`COMMON/esc16.RES`: `16×28` arrows, `12×22` `m_16\runner` thumb).
    #[must_use]
    pub const fn esc_menu(
        id: i32,
        left_base: &'static str,
        right_base: &'static str,
        x: f32,
        y: f32,
        width: f32,
    ) -> Self {
        Self {
            id,
            pack: UiPackId::Esc16,
            left_base,
            right_base,
            thumb_base: "m_16\\runner",
            rect: UiRect::new(x, y, width, 28.0),
            arrow_w: 16.0,
            arrow_h: 28.0,
            thumb_w: 12.0,
            thumb_h: 22.0,
        }
    }

    #[must_use]
    pub fn left_arrow_rect(&self, scale: f32, ox: f32, oy: f32) -> UiRect {
        UiRect::new(
            ox + self.rect.x * scale,
            oy + self.rect.y * scale,
            self.arrow_w * scale,
            self.arrow_h * scale,
        )
    }

    #[must_use]
    pub fn right_arrow_rect(&self, scale: f32, ox: f32, oy: f32) -> UiRect {
        UiRect::new(
            ox + (self.rect.x + self.rect.w - self.arrow_w) * scale,
            oy + self.rect.y * scale,
            self.arrow_w * scale,
            self.arrow_h * scale,
        )
    }

    #[must_use]
    pub fn track_rect(&self, scale: f32, ox: f32, oy: f32) -> UiRect {
        let tx = ox + (self.rect.x + self.arrow_w) * scale;
        let tw = (self.rect.w - 2.0 * self.arrow_w).max(1.0) * scale;
        UiRect::new(tx, oy + self.rect.y * scale, tw, self.arrow_h * scale)
    }

    #[must_use]
    pub fn thumb_rect(&self, value: i16, scale: f32, ox: f32, oy: f32) -> UiRect {
        let track = self.track_rect(scale, ox, oy);
        let tw = self.thumb_w * scale;
        let th = self.thumb_h * scale;
        let travel = (track.w - tw).max(0.0);
        let frac = f32::from(value.clamp(0, 100)) / 100.0;
        let x = track.x + travel * frac;
        let y = track.y + (track.h - th) * 0.5;
        UiRect::new(x, y, tw, th)
    }

    #[must_use]
    pub fn full_rect(&self, scale: f32, ox: f32, oy: f32) -> UiRect {
        UiRect::new(
            ox + self.rect.x * scale,
            oy + self.rect.y * scale,
            self.rect.w * scale,
            self.arrow_h * scale,
        )
    }

    /// Maps a pointer X coordinate along the slider track into `0..=100` (`Con_SliderMove`).
    #[must_use]
    pub fn value_from_pointer(&self, px: f32, scale: f32, ox: f32, oy: f32) -> i16 {
        let track = self.track_rect(scale, ox, oy);
        let tw = self.thumb_w * scale;
        let travel = (track.w - tw).max(1.0);
        let frac = ((px - track.x - tw * 0.5) / travel).clamp(0.0, 1.0);
        (frac * 100.0).round() as i16
    }

    /// Handles pointer press on arrows or track/thumb.
    #[must_use]
    pub fn handle_press(
        &self,
        px: f32,
        py: f32,
        current: i16,
        scale: f32,
        ox: f32,
        oy: f32,
    ) -> SliderPressResult {
        if self.left_arrow_rect(scale, ox, oy).contains(px, py) {
            return SliderPressResult::LeftArrow((current - 5).clamp(0, 100));
        }
        if self.right_arrow_rect(scale, ox, oy).contains(px, py) {
            return SliderPressResult::RightArrow((current + 5).clamp(0, 100));
        }
        if self.track_rect(scale, ox, oy).contains(px, py) {
            let v = self.value_from_pointer(px, scale, ox, oy);
            return SliderPressResult::TrackDrag(v);
        }
        SliderPressResult::None
    }

    /// Emits left arrow, right arrow, and `runner` thumb into `dl`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        dl: &mut UiDrawList,
        value: i16,
        pointer: (f32, f32),
        dragging: bool,
        held_arrow_dir: Option<i16>,
        kb_focused: bool,
        scale: f32,
        ox: f32,
        oy: f32,
    ) {
        let lr = self.left_arrow_rect(scale, ox, oy);
        let rr = self.right_arrow_rect(scale, ox, oy);
        let tr = self.thumb_rect(value, scale, ox, oy);

        let ls = if held_arrow_dir == Some(-1) {
            "ap"
        } else if lr.contains(pointer.0, pointer.1) {
            "a"
        } else {
            "p"
        };
        let rs = if held_arrow_dir == Some(1) {
            "ap"
        } else if rr.contains(pointer.0, pointer.1) {
            "a"
        } else {
            "p"
        };
        let ts = if dragging {
            "ap"
        } else if tr.contains(pointer.0, pointer.1) || kb_focused {
            "a"
        } else {
            "p"
        };

        dl.image_rect(
            UiImageRef::new(self.pack, format!("{}_{ls}.msk", self.left_base)),
            lr,
            None,
            UiColor::WHITE,
            true,
            false,
        );
        dl.image_rect(
            UiImageRef::new(self.pack, format!("{}_{rs}.msk", self.right_base)),
            rr,
            None,
            UiColor::WHITE,
            true,
            false,
        );
        dl.image_rect(
            UiImageRef::new(self.pack, format!("{}_{ts}.msk", self.thumb_base)),
            tr,
            None,
            UiColor::WHITE,
            true,
            false,
        );
    }
}

/// Result of a pointer press on a [`RetailListBox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListPressResult {
    None,
    RowSelected,
    ScrollUp,
    ScrollDown,
    TrackUp,
    TrackDown,
    ThumbDrag,
}

/// Active held-arrow or held-track repeat state for a [`RetailListBox`] vertical scrollbar
/// (`ScrollBar_Draw`, FPS-independent repeat matching [`HeldSliderArrow`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldListScroll {
    pub list_id: i32,
    /// Signed row delta per tick (`-1`/`+1` for up/down arrows, `-2`/`+2` for track clicks).
    pub step: isize,
    /// Optional target scroll offset for held track clicks so repeating stops under the pointer.
    pub target_scroll: Option<usize>,
    /// Accumulated hold time in milliseconds.
    pub accum_ms: f64,
    /// `false` during the initial delay (`220 ms`), `true` once repeating every `85 ms`.
    pub repeating: bool,
}

impl HeldListScroll {
    pub const INITIAL_DELAY_MS: f64 = 220.0;
    pub const REPEAT_INTERVAL_MS: f64 = 85.0;

    #[must_use]
    pub const fn new(list_id: i32, step: isize) -> Self {
        Self {
            list_id,
            step,
            target_scroll: None,
            accum_ms: 0.0,
            repeating: false,
        }
    }

    #[must_use]
    pub const fn with_target(list_id: i32, step: isize, target_scroll: usize) -> Self {
        Self {
            list_id,
            step,
            target_scroll: Some(target_scroll),
            accum_ms: 0.0,
            repeating: false,
        }
    }

    /// Advances the repeat timer by `dt_ms` and returns the signed row delta to apply (`0` if not due).
    pub fn advance(&mut self, dt_ms: f64) -> isize {
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return 0;
        }
        self.accum_ms += dt_ms;
        let mut ticks = 0isize;
        if !self.repeating {
            if self.accum_ms >= Self::INITIAL_DELAY_MS {
                self.accum_ms -= Self::INITIAL_DELAY_MS;
                self.repeating = true;
                ticks += 1;
            } else {
                return 0;
            }
        }
        while self.accum_ms >= Self::REPEAT_INTERVAL_MS {
            self.accum_ms -= Self::REPEAT_INTERVAL_MS;
            ticks = ticks.saturating_add(1);
        }
        ticks.saturating_mul(self.step)
    }
}

/// Scrollbar skin for [`RetailListBox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListScrollSkin {
    /// Front-end `LOAD.RES`: `atop_*.msk` and `abot_*.msk` (`29×29`, no thumb graphic).
    FrontEndMasks,
    /// ESC Load/Save `COMMON/esc16.RES`: `m_16\mup_*.txr`, `m_16\mrun_*.txr`, `m_16\mdown_*.txr` (`21×20`).
    EscTextures,
}

/// Retail scrollable single-column `ListBox` (`src/engine/media.cpp:2552-2587`).
#[derive(Debug, Clone, PartialEq)]
pub struct RetailListBox {
    pub id: i32,
    pub items: Vec<String>,
    pub selected: usize,
    pub scroll: usize,
    pub visible_rows: usize,
    pub row_pitch: f32,
}

impl RetailListBox {
    #[must_use]
    pub fn new(id: i32, visible_rows: usize, row_pitch: f32) -> Self {
        Self {
            id,
            items: Vec::new(),
            selected: 0,
            scroll: 0,
            visible_rows: visible_rows.max(1),
            row_pitch,
        }
    }

    pub fn set_items(&mut self, items: Vec<String>) {
        self.items = items;
        if self.items.is_empty() {
            self.selected = 0;
            self.scroll = 0;
        } else {
            self.selected = self.selected.min(self.items.len() - 1);
            self.ensure_selected_visible();
        }
    }

    #[must_use]
    pub fn selected_text(&self) -> Option<&str> {
        self.items.get(self.selected).map(String::as_str)
    }

    pub fn select_by_name(&mut self, name: &str) {
        if let Some(idx) = self
            .items
            .iter()
            .position(|it| it.eq_ignore_ascii_case(name))
        {
            self.selected = idx;
            self.ensure_selected_visible();
        }
    }

    pub fn move_up(&mut self) -> bool {
        if self.items.is_empty() || self.selected == 0 {
            return false;
        }
        self.selected -= 1;
        self.ensure_selected_visible();
        true
    }

    pub fn move_down(&mut self) -> bool {
        if self.items.is_empty() || self.selected + 1 >= self.items.len() {
            return false;
        }
        self.selected += 1;
        self.ensure_selected_visible();
        true
    }

    pub fn scroll_by(&mut self, delta: isize) {
        if self.items.len() <= self.visible_rows {
            self.scroll = 0;
            return;
        }
        let max_scroll = self.items.len() - self.visible_rows;
        self.scroll = self.scroll.saturating_add_signed(delta).min(max_scroll);
    }

    pub fn ensure_selected_visible(&mut self) {
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + self.visible_rows {
            self.scroll = self.selected + 1 - self.visible_rows;
        }
        let max_scroll = self.items.len().saturating_sub(self.visible_rows);
        self.scroll = self.scroll.min(max_scroll);
    }

    #[must_use]
    pub fn needs_scrollbar(&self) -> bool {
        self.items.len() > self.visible_rows
    }

    /// Computes `(up_arrow, down_arrow, thumb_opt)` rects for a scrollbar column `sb_rect`.
    #[must_use]
    pub fn scrollbar_rects(
        &self,
        sb_rect: UiRect,
        skin: ListScrollSkin,
        scale: f32,
    ) -> (UiRect, UiRect, Option<UiRect>) {
        let (aw, ah) = match skin {
            ListScrollSkin::FrontEndMasks => (29.0 * scale, 29.0 * scale),
            ListScrollSkin::EscTextures => (21.0 * scale, 20.0 * scale),
        };
        let up = UiRect::new(sb_rect.x, sb_rect.y, aw, ah);
        let down = UiRect::new(sb_rect.x, sb_rect.y + (sb_rect.h - ah).max(0.0), aw, ah);
        let thumb = if skin == ListScrollSkin::EscTextures && self.needs_scrollbar() {
            let max_scroll = (self.items.len() - self.visible_rows).max(1) as f32;
            let track_h = (sb_rect.h - 3.0 * ah).max(0.0);
            let ty = sb_rect.y + ah + track_h * (self.scroll as f32 / max_scroll);
            Some(UiRect::new(sb_rect.x, ty, aw, ah))
        } else {
            None
        };
        (up, down, thumb)
    }

    /// Maps a pointer Y coordinate along the vertical scrollbar track into `0..=max_scroll`.
    #[must_use]
    pub fn scroll_from_pointer(
        &self,
        py: f32,
        sb_rect: UiRect,
        skin: ListScrollSkin,
        scale: f32,
    ) -> usize {
        if !self.needs_scrollbar() {
            return 0;
        }
        let max_scroll = self.items.len() - self.visible_rows;
        let ah = match skin {
            ListScrollSkin::FrontEndMasks => 29.0 * scale,
            ListScrollSkin::EscTextures => 20.0 * scale,
        };
        let track_h = (sb_rect.h - 3.0 * ah).max(1.0);
        let frac = ((py - (sb_rect.y + ah + ah * 0.5)) / track_h).clamp(0.0, 1.0);
        (frac * max_scroll as f32).round() as usize
    }

    /// Handles a pointer press inside `text_rect` or `sb_rect`, returning which part was hit.
    #[must_use]
    pub fn handle_press(
        &mut self,
        px: f32,
        py: f32,
        text_rect: UiRect,
        sb_rect: UiRect,
        skin: ListScrollSkin,
        scale: f32,
    ) -> ListPressResult {
        if self.needs_scrollbar() {
            let (up, down, thumb) = self.scrollbar_rects(sb_rect, skin, scale);
            if up.contains(px, py) {
                if self.scroll > 0 {
                    self.scroll_by(-1);
                    return ListPressResult::ScrollUp;
                }
                return ListPressResult::None;
            }
            if down.contains(px, py) {
                if self.scroll + self.visible_rows < self.items.len() {
                    self.scroll_by(1);
                    return ListPressResult::ScrollDown;
                }
                return ListPressResult::None;
            }
            if let Some(tr) = thumb {
                if tr.contains(px, py) {
                    return ListPressResult::ThumbDrag;
                }
                if sb_rect.contains(px, py) {
                    if py < tr.y {
                        if self.scroll > 0 {
                            self.scroll_by(-2);
                            return ListPressResult::TrackUp;
                        }
                    } else if self.scroll + self.visible_rows < self.items.len() {
                        self.scroll_by(2);
                        return ListPressResult::TrackDown;
                    }
                    return ListPressResult::None;
                }
            }
        }
        if text_rect.contains(px, py) && !self.items.is_empty() {
            let pitch = (self.row_pitch * scale).max(1.0);
            let rel = ((py - text_rect.y) / pitch).floor() as usize;
            let idx = self.scroll + rel;
            if rel < self.visible_rows && idx < self.items.len() {
                self.selected = idx;
                return ListPressResult::RowSelected;
            }
        }
        ListPressResult::None
    }

    /// Renders visible rows + optional retail scrollbar into `dl`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        dl: &mut UiDrawList,
        text_rect: UiRect,
        sb_rect: UiRect,
        skin: ListScrollSkin,
        font: UiFontId,
        selected_font: UiFontId,
        normal_color: UiColor,
        selected_color: UiColor,
        pointer: (f32, f32),
        held_arrow_dir: Option<isize>,
        dragging_thumb: bool,
        scale: f32,
    ) {
        let pitch = self.row_pitch * scale;
        dl.set_scissor(Some(text_rect));
        for row in 0..self.visible_rows {
            let idx = self.scroll + row;
            let Some(label) = self.items.get(idx) else {
                break;
            };
            let is_sel = idx == self.selected;
            let f = if is_sel { selected_font } else { font };
            let col = if is_sel { selected_color } else { normal_color };
            let baseline_y = text_rect.y + (row as f32 + 1.0) * pitch - 2.0 * scale;
            dl.text_retail(
                f,
                text_rect.x + 2.0 * scale,
                baseline_y,
                scale,
                col,
                TextAlign::Left,
                Some(text_rect.w - 4.0 * scale),
                label.as_str(),
            );
        }
        dl.set_scissor(None);

        if self.needs_scrollbar() {
            let (up, down, thumb) = self.scrollbar_rects(sb_rect, skin, scale);
            let at_top = self.scroll == 0;
            let at_bot = self.scroll + self.visible_rows >= self.items.len();
            let us = if at_top {
                "f"
            } else if held_arrow_dir == Some(-1) {
                "ap"
            } else if up.contains(pointer.0, pointer.1) {
                "a"
            } else {
                "p"
            };
            let ds = if at_bot {
                "f"
            } else if held_arrow_dir == Some(1) {
                "ap"
            } else if down.contains(pointer.0, pointer.1) {
                "a"
            } else {
                "p"
            };
            match skin {
                ListScrollSkin::FrontEndMasks => {
                    dl.image_rect(
                        UiImageRef::load(format!("atop_{us}.msk")),
                        up,
                        None,
                        UiColor::WHITE,
                        true,
                        false,
                    );
                    dl.image_rect(
                        UiImageRef::load(format!("abot_{ds}.msk")),
                        down,
                        None,
                        UiColor::WHITE,
                        true,
                        false,
                    );
                }
                ListScrollSkin::EscTextures => {
                    dl.image_rect(
                        UiImageRef::esc16(format!("m_16\\mup_{us}.txr")),
                        up,
                        None,
                        UiColor::WHITE,
                        false,
                        false,
                    );
                    dl.image_rect(
                        UiImageRef::esc16(format!("m_16\\mdown_{ds}.txr")),
                        down,
                        None,
                        UiColor::WHITE,
                        false,
                        false,
                    );
                    if let Some(tr) = thumb {
                        let ts = if dragging_thumb {
                            "ap"
                        } else if tr.contains(pointer.0, pointer.1) {
                            "a"
                        } else {
                            "p"
                        };
                        dl.image_rect(
                            UiImageRef::esc16(format!("m_16\\mrun_{ts}.txr")),
                            tr,
                            None,
                            UiColor::WHITE,
                            false,
                            false,
                        );
                    }
                }
            }
        }
    }
}

/// Retail single-line CP1251 `EditBox` (`src/engine/controls.h:135-201`, `controls.cpp:1502-1534`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetailEditBox {
    pub id: i32,
    pub text: String,
    /// Character index (not byte index) in `0..=text.chars().count()`.
    pub cursor: usize,
    pub max_len: usize,
    /// Retail `flags & 0x80000000`: clear existing text on first printable keystroke.
    pub replace_on_first_char: bool,
    pub focused: bool,
}

impl RetailEditBox {
    #[must_use]
    pub fn new(id: i32, initial: impl Into<String>, max_len: usize) -> Self {
        let text = initial.into();
        let cursor = text.chars().count();
        Self {
            id,
            text,
            cursor,
            max_len: max_len.max(2),
            replace_on_first_char: true,
            focused: false,
        }
    }

    pub fn set_text(&mut self, text: impl Into<String>, arm_replace: bool) {
        self.text = text.into();
        self.cursor = self.text.chars().count();
        self.replace_on_first_char = arm_replace;
    }

    /// Inserts printable CP1251-representable text matching `EditBox::OnKey` (`key >= 32 && key <= 255`).
    pub fn insert_text(&mut self, s: &str) {
        let limit = self.max_len.saturating_sub(2).max(1);
        for ch in s.chars() {
            if ch.is_control() {
                continue;
            }
            // Reject characters that cannot encode to a valid CP1251 byte >= 32 (except literal '?').
            let cp = encode_cp1251(&ch.to_string());
            let Some(&b) = cp.first() else {
                continue;
            };
            if b < 32 || (b == b'?' && ch != '?') {
                continue;
            }
            if self.replace_on_first_char {
                self.replace_on_first_char = false;
                self.text.clear();
                self.cursor = 0;
            }
            let char_len = self.text.chars().count();
            if char_len >= limit {
                break;
            }
            let byte_idx = self
                .text
                .char_indices()
                .nth(self.cursor)
                .map_or(self.text.len(), |(i, _)| i);
            self.text.insert(byte_idx, ch);
            self.cursor += 1;
        }
    }

    /// Handles editing navigation keys (`Backspace`, `Delete`, `Left`, `Right`, `Home`, `End`, `Enter`).
    /// Returns `(consumed, submitted)`.
    pub fn handle_key(&mut self, key: UiKey) -> (bool, bool) {
        match key {
            UiKey::Backspace => {
                self.replace_on_first_char = false;
                if self.cursor > 0 {
                    let target = self.cursor - 1;
                    if let Some((byte_idx, _)) = self.text.char_indices().nth(target) {
                        self.text.remove(byte_idx);
                        self.cursor = target;
                    }
                }
                (true, false)
            }
            UiKey::Delete => {
                self.replace_on_first_char = false;
                if let Some((byte_idx, _)) = self.text.char_indices().nth(self.cursor) {
                    self.text.remove(byte_idx);
                }
                (true, false)
            }
            UiKey::Left => {
                self.replace_on_first_char = false;
                self.cursor = self.cursor.saturating_sub(1);
                (true, false)
            }
            UiKey::Right => {
                self.replace_on_first_char = false;
                let max_c = self.text.chars().count();
                self.cursor = (self.cursor + 1).min(max_c);
                (true, false)
            }
            UiKey::Home => {
                self.replace_on_first_char = false;
                self.cursor = 0;
                (true, false)
            }
            UiKey::End => {
                self.replace_on_first_char = false;
                self.cursor = self.text.chars().count();
                (true, false)
            }
            UiKey::Enter => {
                self.replace_on_first_char = false;
                (true, true)
            }
            _ => (false, false),
        }
    }

    /// Draws the editbox text (horizontally scrolling to keep the caret in view) + 300 ms blinking
    /// 3px underline cursor (`TextField_Draw`, `controls.cpp:1502-1534`).
    pub fn draw(
        &self,
        dl: &mut UiDrawList,
        rect: UiRect,
        font: UiFontId,
        color: UiColor,
        ui_time_ms: f64,
        scale: f32,
    ) {
        let blink_on = ((ui_time_ms / 300.0).floor() as i64) % 2 == 0;
        dl.set_scissor(Some(rect));
        dl.edit_field(
            font,
            rect,
            scale,
            color,
            self.text.as_str(),
            self.cursor,
            self.focused && blink_on,
        );
        dl.set_scissor(None);
    }
}

/// Retail tooltip & hover-cursor context (`LOAD.RES` for Front-End vs `COMMON/ind16.RES` for ESC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorContext {
    FrontEnd,
    InGameModal,
}

impl CursorContext {
    #[must_use]
    pub const fn pack(self) -> UiPackId {
        match self {
            Self::FrontEnd => UiPackId::Load,
            Self::InGameModal => UiPackId::Ind16,
        }
    }

    #[must_use]
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::FrontEnd => "",
            Self::InGameModal => "m_16\\",
        }
    }

    #[must_use]
    pub const fn tooltip_font(self) -> UiFontId {
        // Retail `Hud_Frame` (`helicopter.cpp:5983`): both front-end (`tip1_*.msk`) and in-game
        // (`m_16\tip1_*.msk`) tooltip pills have light backgrounds and use black `menublk.fon`.
        let _ = self;
        UiFontId::MenuBlkFon
    }
}

/// Tracks hovered control ID and elapsed idle time for retail 500 ms tooltips
/// (`Hud_Frame`, `src/truck/helicopter.cpp:5927-5986`).
#[derive(Debug, Clone, Default)]
pub struct TooltipTracker {
    pub hovered_control_id: Option<i32>,
    pub last_activity_ms: f64,
    pub ui_time_ms: f64,
}

impl TooltipTracker {
    pub fn tick(&mut self, dt_ms: f64) {
        if dt_ms.is_finite() && dt_ms > 0.0 {
            self.ui_time_ms += dt_ms;
        }
    }

    pub fn note_activity(&mut self) {
        self.last_activity_ms = self.ui_time_ms;
    }

    pub fn set_hovered(&mut self, id: Option<i32>) {
        if self.hovered_control_id != id {
            self.hovered_control_id = id;
            self.last_activity_ms = self.ui_time_ms;
        }
    }

    /// Resolves the retail `MessTable` string for `control_id` (`helicopter.cpp:5941-5949`).
    #[must_use]
    pub fn tooltip_text<'a>(&self, mess: &'a MessTable) -> Option<&'a str> {
        if self.ui_time_ms - self.last_activity_ms <= 500.0 {
            return None;
        }
        let id = self.hovered_control_id?;
        let mess_idx = if id == 2 {
            126
        } else if id == 1 {
            return None;
        } else if (101..1000).contains(&id) {
            (id + 26) as usize
        } else if id >= 1000 {
            170
        } else {
            return None;
        };
        let txt = mess.get_utf8(mess_idx);
        (!txt.is_empty()).then_some(txt)
    }

    /// Emits retail `tip1_left`/`tip1_midd`/`tip1_right` banner + text near `pointer` when due,
    /// sized dynamically from exact `menublk.fon` glyph widths in `UiRenderer`.
    pub fn draw_tooltip(
        &self,
        dl: &mut UiDrawList,
        mess: &MessTable,
        ctx: CursorContext,
        pointer: (f32, f32),
        canvas_w: f32,
        scale: f32,
    ) {
        let Some(text) = self.tooltip_text(mess) else {
            return;
        };
        dl.tooltip_banner(
            ctx.pack(),
            ctx.prefix(),
            ctx.tooltip_font(),
            pointer,
            canvas_w,
            scale,
            text,
        );
    }
}

/// Draws the retail software cursor (`cursor.msk` or `cursor_a.msk` when hovering an interactive control).
pub fn draw_retail_cursor(
    dl: &mut UiDrawList,
    ctx: CursorContext,
    pointer: (f32, f32),
    hovered_interactive: bool,
    scale: f32,
) {
    let name = if hovered_interactive {
        format!("{}cursor_a.msk", ctx.prefix())
    } else {
        format!("{}cursor.msk", ctx.prefix())
    };
    dl.image_rect(
        UiImageRef::new(ctx.pack(), name),
        UiRect::new(pointer.0, pointer.1, 14.0 * scale, 16.0 * scale),
        None,
        UiColor::WHITE,
        true,
        false,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw_list::LogicalCanvas;

    #[test]
    fn retail_button_suffixes_match_controls_draw_face() {
        let push =
            RetailButtonSpec::push_txr(110, UiPackId::Load, "s\\load", 0.0, 0.0, 154.0, 49.0, true);
        assert_eq!(
            push.asset_ref(false, false, false, false).name,
            "s\\load_p.txr"
        );
        assert_eq!(
            push.asset_ref(true, false, false, false).name,
            "s\\load_a.txr"
        );
        assert_eq!(
            push.asset_ref(true, true, false, false).name,
            "s\\load_ap.txr"
        );
        assert_eq!(
            push.asset_ref(true, false, false, true).name,
            "s\\load_f.txr"
        );

        let radio =
            RetailButtonSpec::radio_txr(111, UiPackId::Load, "s\\arcad", 0.0, 0.0, 92.0, 36.0);
        assert_eq!(
            radio.asset_ref(false, false, true, false).name,
            "s\\arcad_pp.txr"
        );
        assert_eq!(
            radio.asset_ref(true, false, true, false).name,
            "s\\arcad_ap.txr"
        );
        assert_eq!(
            radio.asset_ref(true, true, true, false).name,
            "s\\arcad_ph.txr"
        );
    }

    #[test]
    fn slider_arrows_and_track_drag_clamp_to_0_100() {
        let s = RetailSliderSpec::front_end(113, 350.0, 211.0, 187.0);
        assert_eq!(
            s.handle_press(360.0, 220.0, 2, 1.0, 0.0, 0.0),
            SliderPressResult::LeftArrow(0)
        );
        assert_eq!(
            s.handle_press(525.0, 220.0, 98, 1.0, 0.0, 0.0),
            SliderPressResult::RightArrow(100)
        );
        let SliderPressResult::TrackDrag(v) = s.handle_press(443.5, 220.0, 0, 1.0, 0.0, 0.0) else {
            panic!("expected TrackDrag");
        };
        assert!((48..=52).contains(&v));
    }

    #[test]
    fn editbox_replaces_on_first_cp1251_char_and_filters_unmappable() {
        let mut eb = RetailEditBox::new(126, "ВОДИТЕЛЬ", 16);
        assert!(eb.replace_on_first_char);
        eb.insert_text("😀"); // unmappable, ignored
        assert_eq!(eb.text, "ВОДИТЕЛЬ");
        assert!(eb.replace_on_first_char);
        eb.insert_text("Иван");
        assert_eq!(eb.text, "Иван");
        assert!(!eb.replace_on_first_char);
        let (c, sub) = eb.handle_key(UiKey::Backspace);
        assert!(c && !sub && eb.text == "Ива");
        let (c, sub) = eb.handle_key(UiKey::Enter);
        assert!(c && sub);
    }

    #[test]
    fn tooltip_appears_after_500ms_and_uses_id_plus_26() {
        let mut mess_entries = Vec::new();
        for i in 0..175 {
            mess_entries.push(format!("\"entry_{i}\""));
        }
        let mess = MessTable::parse_bytes(mess_entries.join("\n").as_bytes());
        let mut tt = TooltipTracker::default();
        tt.set_hovered(Some(102));
        tt.tick(499.0);
        assert_eq!(tt.tooltip_text(&mess), None);
        tt.tick(2.0);
        assert_eq!(tt.tooltip_text(&mess), Some("entry_128"));

        tt.set_hovered(Some(2));
        tt.tick(501.0);
        assert_eq!(tt.tooltip_text(&mess), Some("entry_126"));

        tt.set_hovered(Some(1005));
        tt.tick(501.0);
        assert_eq!(tt.tooltip_text(&mess), Some("entry_170"));

        let mut dl = UiDrawList::new(LogicalCanvas::menu_800x600(), false);
        tt.draw_tooltip(
            &mut dl,
            &mess,
            CursorContext::FrontEnd,
            (400.0, 300.0),
            800.0,
            1.0,
        );
        assert!(dl.commands.iter().any(|c| matches!(
            c,
            crate::draw_list::UiDrawCmd::TooltipBanner { text, .. } if text == "entry_170"
        )));
    }

    #[test]
    fn listbox_scrolls_and_selects_rows() {
        let mut lb = RetailListBox::new(116, 3, 18.0);
        lb.set_items((0..6).map(|i| format!("save_{i}")).collect());
        assert!(lb.needs_scrollbar());
        assert!(lb.move_down());
        assert!(lb.move_down());
        assert!(lb.move_down());
        assert_eq!(lb.selected, 3);
        assert_eq!(lb.scroll, 1);
        let text_r = UiRect::new(40.0, 100.0, 140.0, 54.0);
        let sb_r = UiRect::new(0.0, 100.0, 29.0, 54.0);
        assert_eq!(
            lb.handle_press(
                50.0,
                105.0,
                text_r,
                sb_r,
                ListScrollSkin::FrontEndMasks,
                1.0
            ),
            ListPressResult::RowSelected
        );
        assert_eq!(lb.selected, 1);

        // Esc scrollbar thumb drag & track click
        let mut esc_lb = RetailListBox::new(117, 3, 17.0);
        esc_lb.set_items((0..10).map(|i| format!("slot_{i}")).collect());
        let esc_text = UiRect::new(44.0, 511.0, 145.0, 152.0);
        let esc_sb = UiRect::new(16.0, 508.0, 21.0, 155.0);
        assert_eq!(
            esc_lb.handle_press(
                25.0,
                535.0,
                esc_text,
                esc_sb,
                ListScrollSkin::EscTextures,
                1.0
            ),
            ListPressResult::ThumbDrag
        );
        assert_eq!(
            esc_lb.scroll_from_pointer(635.0, esc_sb, ListScrollSkin::EscTextures, 1.0),
            7
        );
        assert_eq!(
            esc_lb.handle_press(
                25.0,
                620.0,
                esc_text,
                esc_sb,
                ListScrollSkin::EscTextures,
                1.0
            ),
            ListPressResult::TrackDown
        );
        assert_eq!(esc_lb.scroll, 2);

        // HeldListScroll initial delay + repeat timing
        let mut held = HeldListScroll::new(116, 1);
        assert_eq!(held.advance(100.0), 0);
        assert_eq!(held.advance(120.0), 1);
        assert_eq!(held.advance(170.0), 2);
    }
}
