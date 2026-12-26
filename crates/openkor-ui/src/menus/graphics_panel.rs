//! Shared scrollable Graphics Settings UI used by both Main Menu `UiScreen::GraphicsOptions`
//! (inside the Main Menu ring with retail `LOAD.RES` controls) and in-game
//! `UiScreen::OpenKorGraphics` (from `EscMenu` / `MpEscMenu` with `Esc16` scrollbar).

use openkor_vfs::Vfs;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiImageRef, UiPackId, UiRect};
use crate::input::{UiAction, UiOptions};
use crate::openkor_settings::{
    CAB_INERTIA_PCT_DEFAULT, CAB_INERTIA_PRESETS_PCT, DRAW_DISTANCE_PRESETS_PCT, FPS_CAP_PRESETS,
    GraphicsPreset, MAP_ICON_SCALE_PRESETS_PCT, MAP_LINE_WIDTH_PRESETS_PCT,
    MOUSE_LOOK_SENS_PRESETS_PCT, RENDER_SCALE_PCT_AUTO, RENDER_SCALE_PRESETS_PCT,
    STEERING_WHEEL_DEG_DEFAULT, STEERING_WHEEL_DEG_PRESETS, ZOOM_XPYRAMID_CENTI_DEFAULT,
    fps_cap_label, msaa_label, step_preset_u32, step_supported_msaa,
};
use crate::widgets::RetailButtonSpec;

use super::screen::MenuPointerState;
use super::specs::CMD_CANCEL;

/// Programmatic **«Графика»** button ID in `EscMenu` and `MpEscMenu` (index `8`, `y = 814.0`).
pub const CMD_ESC_GRAPHICS: i32 = 310;

/// Retail `c\def` («ПО УМОЛЧАНИЮ») button ID in Main Menu `GraphicsOptions`.
pub(super) const CMD_GFX_DEFAULT: i32 = 141;

/// Synthetic hover/press control IDs for the scrollable Graphics Settings panel.
pub(super) const ID_GFX_PRESET_LEFT: i32 = 320;
pub(super) const ID_GFX_PRESET_RIGHT: i32 = 321;
pub(super) const ID_GFX_SCROLL_UP: i32 = 322;
pub(super) const ID_GFX_SCROLL_DOWN: i32 = 323;
pub(super) const ID_GFX_SCROLL_TRACK: i32 = 324;
pub(super) const ID_GFX_BACK: i32 = 325;
pub(super) const ID_GFX_PRESET_BOX: i32 = 326;
/// Row left/right/body IDs: `340 + row * 3 + {0: body, 1: left, 2: right}`.
pub(super) const ID_GFX_ROW_BASE: i32 = 340;

/// Number of scrollable settings rows (`0..=25`).
pub const GFX_ROW_COUNT: usize = 26;
/// Number of simultaneously visible settings rows in the viewport.
pub const GFX_VISIBLE_ROWS: usize = 7;

/// Local rect of the programmatic **«Графика»** button inside `BackEscMain.txr` (`215×1200`).
pub(super) const ESC_GRAPHICS_BTN_RECT: UiRect = UiRect::new(18.0, 814.0, 150.0, 30.0);

/// Pixel heights of retail `.fon` atlases (`MENU.FON` = 8 px, `LARGE.FON` = 12 px) used for
/// vertical centering with bottom-aligned `UiDrawList::text_retail` (`y = top + h`).
const MENU_FON_H: f32 = 8.0;
const LARGE_FON_H: f32 = 12.0;

/// Palette matching `c\backCtrl.txr` / `g\backGrafOpt.txr` emerald-and-gold retail theme.
const PANEL_BG: UiColor = UiColor::rgba(7, 15, 11, 228);
const PANEL_BORDER_OUTER: UiColor = UiColor::rgba(72, 178, 106, 235);
const PANEL_BORDER_INNER: UiColor = UiColor::rgba(28, 76, 46, 220);
const HEADER_BG: UiColor = UiColor::rgba(11, 24, 17, 235);
const ROW_BG: UiColor = UiColor::rgba(10, 21, 15, 200);
const ROW_BG_ALT: UiColor = UiColor::rgba(14, 28, 20, 200);
const ROW_BG_ACTIVE: UiColor = UiColor::rgba(26, 56, 36, 235);
const ROW_BORDER: UiColor = UiColor::rgba(46, 116, 68, 175);
const ROW_BORDER_ACTIVE: UiColor = UiColor::RETAIL_YELLOW;
const VALUE_COLOR: UiColor = UiColor::rgba(182, 244, 196, 255);
const SCROLL_TRACK_BG: UiColor = UiColor::rgba(12, 28, 18, 220);
const SCROLL_THUMB: UiColor = UiColor::rgba(76, 186, 112, 235);
const SCROLL_THUMB_ACTIVE: UiColor = UiColor::rgba(126, 236, 158, 255);
const BTN_BG: UiColor = UiColor::rgba(13, 30, 20, 232);
const BTN_BG_HOVER: UiColor = UiColor::rgba(26, 62, 38, 245);
const BTN_BG_PRESSED: UiColor = UiColor::rgba(40, 92, 56, 250);

/// Mode controlling skinning and footer buttons of the shared graphics panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GraphicsPanelMode {
    /// Main Menu `GraphicsOptions` (`800×600` inside the ring, `LOAD.RES` buttons).
    FrontEnd,
    /// In-Game `OpenKorGraphics` (`FullViewport` centered modal, `Esc16` scrollbar + Back).
    InGameModal,
}

/// Computed layout geometry for one frame of the graphics panel.
#[derive(Debug, Clone, Copy)]
pub(super) struct GraphicsPanelLayout {
    pub mode: GraphicsPanelMode,
    pub scale: f32,
    pub panel: UiRect,
    pub preset_left: UiRect,
    pub preset_box: UiRect,
    pub preset_right: UiRect,
    pub list_area: UiRect,
    pub row_pitch: f32,
    pub row_h: f32,
    pub sb_up: UiRect,
    pub sb_track: UiRect,
    pub sb_down: UiRect,
    pub def_btn: Option<RetailButtonSpec>,
    pub canc_btn: Option<RetailButtonSpec>,
    pub back_rect: Option<UiRect>,
}

impl GraphicsPanelLayout {
    /// Computes layout in logical canvas coordinates (`(800, 600)` for FrontEnd, `(cw, ch)` for InGame).
    #[must_use]
    pub(super) fn compute(mode: GraphicsPanelMode, cw: f32, ch: f32) -> Self {
        match mode {
            GraphicsPanelMode::FrontEnd => {
                // Strictly inside x = 205..595 (zero overlap with MAIN_RING_BUTTONS).
                // Extends down to host `c\def` and `g\canc` side-by-side over the dark panel fill.
                let panel = UiRect::new(206.0, 148.0, 388.0, 338.0);
                let preset_left = UiRect::new(214.0, 156.0, 29.0, 29.0);
                let preset_right = UiRect::new(557.0, 156.0, 29.0, 29.0);
                let preset_box = UiRect::new(248.0, 157.0, 304.0, 27.0);
                let list_area = UiRect::new(214.0, 192.0, 338.0, 224.0);
                let sb_up = UiRect::new(557.0, 192.0, 29.0, 29.0);
                let sb_down = UiRect::new(557.0, 387.0, 29.0, 29.0);
                let sb_track = UiRect::new(564.0, 225.0, 15.0, 158.0);
                let def_btn = RetailButtonSpec::push_txr(
                    CMD_GFX_DEFAULT,
                    UiPackId::Load,
                    "c\\def",
                    257.0,
                    434.0,
                    100.0,
                    36.0,
                    false,
                );
                let canc_btn = RetailButtonSpec::push_txr(
                    CMD_CANCEL,
                    UiPackId::Load,
                    "g\\canc",
                    389.0,
                    427.0,
                    154.0,
                    49.0,
                    false,
                );
                Self {
                    mode,
                    scale: 1.0,
                    panel,
                    preset_left,
                    preset_box,
                    preset_right,
                    list_area,
                    row_pitch: 32.0,
                    row_h: 28.0,
                    sb_up,
                    sb_track,
                    sb_down,
                    def_btn: Some(def_btn),
                    canc_btn: Some(canc_btn),
                    back_rect: None,
                }
            }
            GraphicsPanelMode::InGameModal => {
                let top_margin = (ch * 0.08).clamp(36.0, 96.0);
                let avail_w = (cw - 24.0).max(260.0);
                let avail_h = (ch - top_margin - 24.0).max(260.0);
                let base_w = 480.0_f32;
                let base_h = 372.0_f32;
                let s = (ch / 768.0)
                    .clamp(0.70, 1.80)
                    .min(avail_w / base_w)
                    .min(avail_h / base_h)
                    .max(0.55);
                let pw = (base_w * s).round();
                let ph = (base_h * s).round();
                let px = ((cw - pw) * 0.5).floor();
                let py = (top_margin + ((ch - top_margin - ph) * 0.5).max(8.0)).floor();
                let pad = 12.0 * s;
                let hdr_h = 30.0 * s;
                let arr_s = 26.0 * s;
                let sb_w = 22.0 * s;
                let row_pitch = 34.0 * s;
                let row_h = 30.0 * s;
                let list_y = py + pad + hdr_h + 24.0 * s;
                let list_h = row_pitch * GFX_VISIBLE_ROWS as f32;
                let list_w = pw - pad * 2.0 - sb_w - 8.0 * s;

                let preset_y = py + pad + 18.0 * s;
                let preset_left = UiRect::new(px + pad, preset_y, arr_s, arr_s);
                let preset_right = UiRect::new(px + pw - pad - arr_s, preset_y, arr_s, arr_s);
                let preset_box = UiRect::new(
                    preset_left.x + preset_left.w + 6.0 * s,
                    preset_y,
                    (preset_right.x - (preset_left.x + preset_left.w) - 12.0 * s).max(40.0),
                    arr_s,
                );
                let list_area = UiRect::new(px + pad, list_y, list_w, list_h);
                let sb_x = list_area.x + list_area.w + 8.0 * s;
                let sb_btn_h = 20.0 * s;
                let sb_up = UiRect::new(sb_x, list_y, sb_w, sb_btn_h);
                let sb_down = UiRect::new(sb_x, list_y + list_h - sb_btn_h, sb_w, sb_btn_h);
                let sb_track = UiRect::new(
                    sb_x,
                    list_y + sb_btn_h + 2.0 * s,
                    sb_w,
                    (list_h - sb_btn_h * 2.0 - 4.0 * s).max(12.0),
                );
                let back_w = 156.0 * s;
                let back_h = 32.0 * s;
                let back_rect = UiRect::new(
                    px + (pw - back_w) * 0.5,
                    list_y + list_h + 12.0 * s,
                    back_w,
                    back_h,
                );
                Self {
                    mode,
                    scale: s,
                    panel: UiRect::new(px, py, pw, ph),
                    preset_left,
                    preset_box,
                    preset_right,
                    list_area,
                    row_pitch,
                    row_h,
                    sb_up,
                    sb_track,
                    sb_down,
                    def_btn: None,
                    canc_btn: None,
                    back_rect: Some(back_rect),
                }
            }
        }
    }

    /// Computes `(row_rect, left_arrow_rect, value_center_x, right_arrow_rect)` for visible slot `vis_idx`.
    #[must_use]
    pub(super) fn row_rects(&self, vis_idx: usize) -> (UiRect, UiRect, f32, UiRect) {
        let y = self.list_area.y + vis_idx as f32 * self.row_pitch;
        let row_r = UiRect::new(self.list_area.x, y, self.list_area.w, self.row_h);
        let arr = 22.0 * self.scale;
        let pad_r = 4.0 * self.scale;
        let val_w = 96.0 * self.scale;
        let right_r = UiRect::new(
            row_r.x + row_r.w - pad_r - arr,
            y + (self.row_h - arr) * 0.5,
            arr,
            arr,
        );
        let left_r = UiRect::new(right_r.x - val_w - arr, right_r.y, arr, arr);
        let val_cx = left_r.x + left_r.w + val_w * 0.5;
        (row_r, left_r, val_cx, right_r)
    }

    /// Maximum valid scroll offset.
    #[inline]
    #[must_use]
    pub(super) const fn max_scroll() -> usize {
        GFX_ROW_COUNT.saturating_sub(GFX_VISIBLE_ROWS)
    }

    /// Computes the scrollbar thumb rect inside `sb_track` for `scroll`.
    #[must_use]
    pub(super) fn thumb_rect(&self, scroll: usize) -> UiRect {
        let max_s = Self::max_scroll();
        if max_s == 0 {
            return self.sb_track;
        }
        let frac = (GFX_VISIBLE_ROWS as f32 / GFX_ROW_COUNT as f32).clamp(0.2, 1.0);
        let th = (self.sb_track.h * frac).max(18.0 * self.scale);
        let travel = (self.sb_track.h - th).max(0.0);
        let t = (scroll.min(max_s) as f32) / (max_s as f32);
        UiRect::new(
            self.sb_track.x,
            self.sb_track.y + travel * t,
            self.sb_track.w,
            th,
        )
    }

    /// Expanded hit-test rectangle for the scrollbar track (full column width matching `sb_up`).
    #[inline]
    #[must_use]
    pub(super) fn sb_track_hit_rect(&self) -> UiRect {
        UiRect::new(self.sb_up.x, self.sb_track.y, self.sb_up.w, self.sb_track.h)
    }

    /// Maps a pointer Y coordinate along `sb_track` to a clamped scroll offset (`0..=max_scroll()`).
    #[must_use]
    pub(super) fn scroll_from_pointer(&self, ly: f32) -> usize {
        let max_s = Self::max_scroll();
        if max_s == 0 {
            return 0;
        }
        let thumb_h = self.thumb_rect(0).h;
        let travel = (self.sb_track.h - thumb_h).max(1.0);
        let frac = ((ly - self.sb_track.y - thumb_h * 0.5) / travel).clamp(0.0, 1.0);
        (frac * max_s as f32).round() as usize
    }
}

/// Clamps `scroll` so row `row_idx` (`0..GFX_ROW_COUNT`) stays inside the visible window.
pub(super) fn ensure_row_visible(row_idx: usize, scroll: &mut usize) {
    let max_s = GraphicsPanelLayout::max_scroll();
    if *scroll > max_s {
        *scroll = max_s;
    }
    if row_idx < *scroll {
        *scroll = row_idx;
    } else if row_idx >= *scroll + GFX_VISIBLE_ROWS {
        *scroll = (row_idx + 1).saturating_sub(GFX_VISIBLE_ROWS).min(max_s);
    }
}

/// Scrolls the graphics list by `delta` (`-1` up, `+1` down), clamping to `[0, max_scroll]`.
pub(super) fn scroll_graphics_list(scroll: &mut usize, delta: isize) {
    let max_s = GraphicsPanelLayout::max_scroll();
    if delta < 0 {
        *scroll = scroll.saturating_sub(delta.unsigned_abs());
    } else if delta > 0 {
        *scroll = scroll.saturating_add(delta as usize).min(max_s);
    }
}

/// Returns `(label, formatted_value)` for row `row_idx` (`0..GFX_ROW_COUNT`).
#[must_use]
pub(super) fn row_label_and_value(row_idx: usize, options: &UiOptions) -> (&'static str, String) {
    match row_idx {
        0 => (
            "Сглаживание MSAA",
            msaa_label(options.openkor.msaa_samples).to_owned(),
        ),
        1 => (
            "Масштаб рендера",
            if options.openkor.render_scale_pct == RENDER_SCALE_PCT_AUTO {
                "Авто".to_owned()
            } else {
                format!("{}%", options.openkor.render_scale_pct)
            },
        ),
        2 => (
            "Без упрощения LOD",
            if options.openkor.no_lod {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        3 => (
            "Дальность прорисовки",
            format!("{}%", options.openkor.draw_distance_pct),
        ),
        4 => (
            "Освещение",
            if options.openkor.clustered_lighting {
                "Кластерное".to_owned()
            } else {
                "Классика".to_owned()
            },
        ),
        5 => ("Тени", options.openkor.shadows.label_ru().to_owned()),
        6 => (
            "Отражения",
            options.openkor.reflections.label_ru().to_owned(),
        ),
        7 => (
            "Свечение (Bloom)",
            if options.openkor.bloom {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        8 => (
            "Затенение (AO)",
            if cfg!(target_os = "android") {
                "Выкл (ПК)".to_owned()
            } else if options.openkor.ao {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        9 => (
            "FXAA (при MSAA Выкл)",
            if options.openkor.fxaa {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        10 => ("Спецэффекты", format!("{}%", options.gfx_quality)),
        11 => ("Детальность", format!("{}%", options.gfx_detail)),
        12 => (
            "Вертикальная синхр.",
            if options.openkor.vsync {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        13 => ("Лимит FPS", fps_cap_label(options.openkor.max_fps)),
        14 => (
            "Интерполяция кадров",
            if options.openkor.render_interpolation {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        15 => (
            "Атмосферный туман",
            if options.openkor.atmospheric_fog {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        16 => (
            "Дым от шин",
            if options.openkor.tire_smoke {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        17 => (
            "Единый зум (Home/End)",
            if options.openkor.unified_zoom {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        18 => (
            "Толщина дорог карты",
            format!("{}%", options.openkor.map_line_width_pct),
        ),
        19 => (
            "Масштаб иконок карты",
            format!("{}%", options.openkor.map_icon_scale_pct),
        ),
        20 => (
            "Угол поворота руля",
            format!("{}°", options.openkor.steering_wheel_deg),
        ),
        21 => (
            "Обзор мышью / тачем",
            if options.openkor.mouse_look {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        22 => (
            "Чувств. обзора",
            format!("{}%", options.openkor.mouse_look_sensitivity_pct),
        ),
        23 => (
            "Взгляд в поворот",
            if options.openkor.look_to_apex {
                "Вкл".to_owned()
            } else {
                "Выкл".to_owned()
            },
        ),
        24 => (
            "Инерция кабины",
            if options.openkor.cab_inertia_pct == 0 {
                "Выкл".to_owned()
            } else {
                format!("{}%", options.openkor.cab_inertia_pct)
            },
        ),
        _ => (
            "Физика столкн.",
            if options.openkor.collision_patches {
                "Улучш.".to_owned()
            } else {
                "Оригинал".to_owned()
            },
        ),
    }
}

/// Applies a step (`dir = -1` or `+1`) to the Preset header, persisting to `openkor.ini` and
/// emitting [`UiAction::SetOpenKorGraphics`].
pub(super) fn step_preset_header(
    dir: i32,
    options: &mut UiOptions,
    vfs: &dyn Vfs,
    actions: &mut Vec<UiAction>,
) {
    let next = options.openkor.preset.step(dir);
    options
        .openkor
        .apply_preset(next, options.supported_msaa_mask);
    options.openkor_cli_shadow.clear_graphics_shadows();
    options.save_openkor_ini(vfs);
    actions.push(options.graphics_action());
}

/// Applies a step (`dir = -1` or `+1`) to row `row_idx` (`0..GFX_ROW_COUNT`), persisting cleanly
/// to `openkor.ini` (OpenKOR settings) or `TRUCK.INI` via `ApplyOptions` (retail `grf`/`dtl`).
pub(super) fn step_graphics_row(
    row_idx: usize,
    dir: i32,
    options: &mut UiOptions,
    vfs: &dyn Vfs,
    actions: &mut Vec<UiAction>,
) {
    match row_idx {
        0 => {
            let mask = options.supported_msaa_mask | 0b001;
            let next = step_supported_msaa(options.openkor.msaa_samples, mask, dir);
            if next != options.openkor.msaa_samples {
                options.openkor.msaa_samples = next;
                options.openkor.preset = GraphicsPreset::Custom;
                options.openkor_cli_shadow.msaa_samples = None;
                options.openkor_cli_shadow.preset = None;
                options.save_openkor_ini(vfs);
                actions.push(options.graphics_action());
            }
        }
        1 => {
            let next = step_preset_u32(
                options.openkor.render_scale_pct,
                &RENDER_SCALE_PRESETS_PCT,
                dir,
            );
            options.openkor.render_scale_pct = next;
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.render_scale_pct = None;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        2 => {
            options.openkor.no_lod = !options.openkor.no_lod;
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.no_lod = None;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        3 => {
            let next = step_preset_u32(
                options.openkor.draw_distance_pct,
                &DRAW_DISTANCE_PRESETS_PCT,
                dir,
            );
            options.openkor.draw_distance_pct = next;
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        4 => {
            options.openkor.clustered_lighting = !options.openkor.clustered_lighting;
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        5 => {
            options.openkor.shadows = options.openkor.shadows.step(dir);
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.shadows = None;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        6 => {
            options.openkor.reflections = options.openkor.reflections.step(dir);
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.reflections = None;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        7 => {
            options.openkor.bloom = !options.openkor.bloom;
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.bloom = None;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        8 => {
            if !cfg!(target_os = "android") {
                options.openkor.ao = !options.openkor.ao;
                options.openkor.preset = GraphicsPreset::Custom;
                options.openkor_cli_shadow.ao = None;
                options.openkor_cli_shadow.preset = None;
                options.save_openkor_ini(vfs);
                actions.push(options.graphics_action());
            }
        }
        9 => {
            options.openkor.fxaa = !options.openkor.fxaa;
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.fxaa = None;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        10 => {
            let delta = if dir >= 0 { 10 } else { -10 };
            options.gfx_quality = (options.gfx_quality + delta).clamp(0, 100);
            actions.push(UiAction::ApplyOptions(options.clone()));
        }
        11 => {
            let delta = if dir >= 0 { 10 } else { -10 };
            options.gfx_detail = (options.gfx_detail + delta).clamp(0, 100);
            actions.push(UiAction::ApplyOptions(options.clone()));
        }
        12 => {
            options.openkor.vsync = !options.openkor.vsync;
            options.openkor_cli_shadow.vsync = None;
            options.save_openkor_ini(vfs);
            actions.push(options.pacing_action());
        }
        13 => {
            options.openkor.max_fps =
                step_preset_u32(options.openkor.max_fps, &FPS_CAP_PRESETS, dir);
            options.openkor_cli_shadow.max_fps = None;
            options.save_openkor_ini(vfs);
            actions.push(options.pacing_action());
        }
        14 => {
            options.openkor.render_interpolation = !options.openkor.render_interpolation;
            options.openkor_cli_shadow.render_interpolation = None;
            options.save_openkor_ini(vfs);
            actions.push(options.pacing_action());
        }
        15 => {
            options.openkor.atmospheric_fog = !options.openkor.atmospheric_fog;
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        16 => {
            options.openkor.tire_smoke = !options.openkor.tire_smoke;
            options.openkor.preset = GraphicsPreset::Custom;
            options.openkor_cli_shadow.preset = None;
            options.save_openkor_ini(vfs);
            actions.push(options.graphics_action());
        }
        17 => {
            options.openkor.unified_zoom = !options.openkor.unified_zoom;
            options.save_openkor_ini(vfs);
            actions.push(options.display_hud_polish_action());
        }
        18 => {
            options.openkor.map_line_width_pct = step_preset_u32(
                options.openkor.map_line_width_pct,
                &MAP_LINE_WIDTH_PRESETS_PCT,
                dir,
            );
            options.save_openkor_ini(vfs);
            actions.push(options.display_hud_polish_action());
        }
        19 => {
            options.openkor.map_icon_scale_pct = step_preset_u32(
                options.openkor.map_icon_scale_pct,
                &MAP_ICON_SCALE_PRESETS_PCT,
                dir,
            );
            options.save_openkor_ini(vfs);
            actions.push(options.display_hud_polish_action());
        }
        20 => {
            options.openkor.steering_wheel_deg = step_preset_u32(
                options.openkor.steering_wheel_deg,
                &STEERING_WHEEL_DEG_PRESETS,
                dir,
            );
            options.save_openkor_ini(vfs);
            actions.push(options.camera_settings_action());
        }
        21 => {
            options.openkor.mouse_look = !options.openkor.mouse_look;
            options.save_openkor_ini(vfs);
            actions.push(options.camera_settings_action());
        }
        22 => {
            options.openkor.mouse_look_sensitivity_pct = step_preset_u32(
                options.openkor.mouse_look_sensitivity_pct,
                &MOUSE_LOOK_SENS_PRESETS_PCT,
                dir,
            );
            options.save_openkor_ini(vfs);
            actions.push(options.camera_settings_action());
        }
        23 => {
            options.openkor.look_to_apex = !options.openkor.look_to_apex;
            options.save_openkor_ini(vfs);
            actions.push(options.camera_settings_action());
        }
        24 => {
            options.openkor.cab_inertia_pct = step_preset_u32(
                options.openkor.cab_inertia_pct,
                &CAB_INERTIA_PRESETS_PCT,
                dir,
            );
            options.save_openkor_ini(vfs);
            actions.push(options.camera_settings_action());
        }
        25 => {
            options.openkor.collision_patches = !options.openkor.collision_patches;
            options.openkor_cli_shadow.collision_patches = None;
            options.save_openkor_ini(vfs);
            actions.push(options.collision_patches_action());
        }
        _ => {}
    }
}

/// Resets graphics + display settings to `Classic` defaults (`c\def` in Main Menu).
pub(super) fn reset_graphics_defaults(
    options: &mut UiOptions,
    vfs: &dyn Vfs,
    actions: &mut Vec<UiAction>,
) {
    options
        .openkor
        .apply_preset(GraphicsPreset::Classic, options.supported_msaa_mask);
    options.openkor.vsync = true;
    options.openkor.max_fps = 0;
    options.openkor.render_interpolation = true;
    options.openkor.unified_zoom = false;
    options.openkor.zoom_xpyramid_centi = ZOOM_XPYRAMID_CENTI_DEFAULT;
    options.openkor.map_line_width_pct = 100;
    options.openkor.map_icon_scale_pct = 100;
    options.openkor.steering_wheel_deg = STEERING_WHEEL_DEG_DEFAULT;
    options.openkor.mouse_look = true;
    options.openkor.mouse_look_sensitivity_pct = 100;
    options.openkor.look_to_apex = false;
    options.openkor.cab_inertia_pct = CAB_INERTIA_PCT_DEFAULT;
    options.openkor.collision_patches = true;
    options.openkor_cli_shadow.clear_graphics_shadows();
    options.openkor_cli_shadow.vsync = None;
    options.openkor_cli_shadow.max_fps = None;
    options.openkor_cli_shadow.render_interpolation = None;
    options.openkor_cli_shadow.collision_patches = None;
    options.gfx_quality = 100;
    options.gfx_detail = 100;
    options.save_openkor_ini(vfs);
    actions.push(options.graphics_action());
    actions.push(options.pacing_action());
    actions.push(options.display_hud_polish_action());
    actions.push(options.camera_settings_action());
    actions.push(options.collision_patches_action());
    actions.push(UiAction::ApplyOptions(options.clone()));
}

/// Hit-tests interactive controls on the shared graphics panel, returning a control ID for cursor
/// swap and button release verification.
#[must_use]
pub(super) fn hit_test_graphics_panel(
    layout: &GraphicsPanelLayout,
    scroll: usize,
    lx: f32,
    ly: f32,
) -> Option<i32> {
    if layout.preset_left.contains(lx, ly) {
        return Some(ID_GFX_PRESET_LEFT);
    }
    if layout.preset_right.contains(lx, ly) {
        return Some(ID_GFX_PRESET_RIGHT);
    }
    if layout.preset_box.contains(lx, ly) {
        return Some(ID_GFX_PRESET_BOX);
    }
    if layout.sb_up.contains(lx, ly) {
        return Some(ID_GFX_SCROLL_UP);
    }
    if layout.sb_down.contains(lx, ly) {
        return Some(ID_GFX_SCROLL_DOWN);
    }
    if layout.sb_track_hit_rect().contains(lx, ly) {
        return Some(ID_GFX_SCROLL_TRACK);
    }
    for vis in 0..GFX_VISIBLE_ROWS {
        let row = scroll + vis;
        if row >= GFX_ROW_COUNT {
            break;
        }
        let (row_r, left_r, _, right_r) = layout.row_rects(vis);
        if left_r.contains(lx, ly) {
            return Some(ID_GFX_ROW_BASE + (row as i32) * 3 + 1);
        }
        if right_r.contains(lx, ly) {
            return Some(ID_GFX_ROW_BASE + (row as i32) * 3 + 2);
        }
        if row_r.contains(lx, ly) {
            return Some(ID_GFX_ROW_BASE + (row as i32) * 3);
        }
    }
    if let Some(btn) = layout.def_btn
        && btn.rect.contains(lx, ly)
    {
        return Some(btn.id);
    }
    if let Some(btn) = layout.canc_btn
        && btn.rect.contains(lx, ly)
    {
        return Some(btn.id);
    }
    if let Some(back) = layout.back_rect
        && back.contains(lx, ly)
    {
        return Some(ID_GFX_BACK);
    }
    None
}

/// Handles pointer press inside the graphics panel (immediate response on arrows, rows, and
/// scrollbar; deferred press-release on `c\def`, `g\canc`, and `Назад`).
#[allow(clippy::too_many_arguments)]
pub(super) fn handle_graphics_panel_press(
    layout: &GraphicsPanelLayout,
    selected: &mut usize,
    scroll: &mut usize,
    lx: f32,
    ly: f32,
    ptr: &mut MenuPointerState,
    options: &mut UiOptions,
    vfs: &dyn Vfs,
    actions: &mut Vec<UiAction>,
) {
    if layout.preset_left.contains(lx, ly) {
        *selected = 0;
        step_preset_header(-1, options, vfs, actions);
        return;
    }
    if layout.preset_right.contains(lx, ly) {
        *selected = 0;
        step_preset_header(1, options, vfs, actions);
        return;
    }
    if layout.preset_box.contains(lx, ly) {
        *selected = 0;
        step_preset_header(1, options, vfs, actions);
        return;
    }
    if layout.sb_up.contains(lx, ly) {
        scroll_graphics_list(scroll, -1);
        return;
    }
    if layout.sb_down.contains(lx, ly) {
        scroll_graphics_list(scroll, 1);
        return;
    }
    if layout.sb_track_hit_rect().contains(lx, ly) {
        let thumb = layout.thumb_rect(*scroll);
        if ly < thumb.y || ly >= thumb.y + thumb.h {
            *scroll = layout.scroll_from_pointer(ly);
        }
        ptr.dragging_list_id = Some(ID_GFX_SCROLL_TRACK);
        return;
    }
    for vis in 0..GFX_VISIBLE_ROWS {
        let row = *scroll + vis;
        if row >= GFX_ROW_COUNT {
            break;
        }
        let (row_r, left_r, _, right_r) = layout.row_rects(vis);
        if left_r.contains(lx, ly) {
            *selected = row + 1;
            step_graphics_row(row, -1, options, vfs, actions);
            return;
        }
        if right_r.contains(lx, ly) || row_r.contains(lx, ly) {
            *selected = row + 1;
            step_graphics_row(row, 1, options, vfs, actions);
            return;
        }
    }
    if let Some(btn) = layout.def_btn
        && btn.rect.contains(lx, ly)
    {
        *selected = GFX_ROW_COUNT + 1;
        ptr.pressed_button_id = Some(btn.id);
        return;
    }
    if let Some(btn) = layout.canc_btn
        && btn.rect.contains(lx, ly)
    {
        *selected = GFX_ROW_COUNT + 2;
        ptr.pressed_button_id = Some(btn.id);
        return;
    }
    if let Some(back) = layout.back_rect
        && back.contains(lx, ly)
    {
        *selected = GFX_ROW_COUNT + 1;
        ptr.pressed_button_id = Some(ID_GFX_BACK);
    }
}

/// Result of shared up/down/left/right/confirm navigation on the graphics panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GraphicsNavOutcome {
    Handled,
    /// Footer slot index (`0..footer_count`): Main Menu `0 = Default, 1 = Cancel`; In-Game `0 = Back`.
    ActivateFooter(usize),
}

/// Shared keyboard/gamepad navigation for both Main Menu `GraphicsOptions` and in-game
/// `OpenKorGraphics`.
#[allow(clippy::too_many_arguments)]
pub(super) fn handle_graphics_panel_nav(
    selected: &mut usize,
    scroll: &mut usize,
    footer_count: usize,
    up: bool,
    down: bool,
    left: bool,
    right: bool,
    confirm: bool,
    options: &mut UiOptions,
    vfs: &dyn Vfs,
    actions: &mut Vec<UiAction>,
) -> GraphicsNavOutcome {
    let total_slots = GFX_ROW_COUNT + 1 + footer_count;
    if up {
        *selected = selected.checked_sub(1).unwrap_or(total_slots - 1);
        if (1..=GFX_ROW_COUNT).contains(selected) {
            ensure_row_visible(*selected - 1, scroll);
        }
    } else if down {
        *selected = (*selected + 1) % total_slots;
        if (1..=GFX_ROW_COUNT).contains(selected) {
            ensure_row_visible(*selected - 1, scroll);
        }
    } else if left || right {
        let dir = if left { -1 } else { 1 };
        match *selected {
            0 => step_preset_header(dir, options, vfs, actions),
            r if (1..=GFX_ROW_COUNT).contains(&r) => {
                step_graphics_row(r - 1, dir, options, vfs, actions);
            }
            _ => {}
        }
    } else if confirm {
        match *selected {
            0 => step_preset_header(1, options, vfs, actions),
            r if (1..=GFX_ROW_COUNT).contains(&r) => {
                step_graphics_row(r - 1, 1, options, vfs, actions);
            }
            r => return GraphicsNavOutcome::ActivateFooter(r.saturating_sub(GFX_ROW_COUNT + 1)),
        }
    }
    GraphicsNavOutcome::Handled
}

/// Draws a single emerald-framed button in the `EscMenu`/`MpEscMenu` sidebar (`Графика`).
pub(super) fn draw_esc_graphics_button(
    dl: &mut UiDrawList,
    rect: UiRect,
    hovered: bool,
    pressed: bool,
    scale: f32,
) {
    let bg = if pressed {
        BTN_BG_PRESSED
    } else if hovered {
        BTN_BG_HOVER
    } else {
        BTN_BG
    };
    let border = if hovered {
        ROW_BORDER_ACTIVE
    } else {
        PANEL_BORDER_OUTER
    };
    let text_col = if hovered {
        UiColor::RETAIL_YELLOW
    } else {
        UiColor::WHITE
    };
    dl.panel(rect, bg, border);
    dl.text_retail(
        UiFontId::MenuFon,
        rect.x + rect.w * 0.5,
        rect.y + (rect.h + MENU_FON_H * scale) * 0.5,
        scale,
        text_col,
        TextAlign::Center,
        Some(rect.w - 8.0 * scale),
        "Графика",
    );
}

/// Renders the shared scrollable Graphics Settings panel into `dl`.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_graphics_panel(
    dl: &mut UiDrawList,
    layout: &GraphicsPanelLayout,
    selected: usize,
    scroll: usize,
    options: &UiOptions,
    ptr: &MenuPointerState,
    hovered_id: Option<i32>,
) {
    let s = layout.scale;

    // Outer emerald-framed panel (matching c\backCtrl.txr / g\backGrafOpt.txr palette)
    dl.panel(layout.panel, PANEL_BG, PANEL_BORDER_OUTER);
    dl.rect_outline(
        UiRect::new(
            layout.panel.x + 2.0,
            layout.panel.y + 2.0,
            (layout.panel.w - 4.0).max(1.0),
            (layout.panel.h - 4.0).max(1.0),
        ),
        1.0,
        PANEL_BORDER_INNER,
    );

    // Optional title for in-game modal (FrontEnd already shows highlighted "Графика" on the ring)
    if layout.mode == GraphicsPanelMode::InGameModal {
        dl.text_retail(
            UiFontId::LargeFon,
            layout.panel.x + layout.panel.w * 0.5,
            layout.panel.y + 10.0 * s + LARGE_FON_H * s,
            s,
            UiColor::RETAIL_YELLOW,
            TextAlign::Center,
            Some(layout.panel.w - 24.0 * s),
            "ГРАФИКА OPENKOR",
        );
    }

    // Preset header row (`selected == 0`)
    let preset_active = selected == 0
        || matches!(
            hovered_id,
            Some(ID_GFX_PRESET_LEFT | ID_GFX_PRESET_RIGHT | ID_GFX_PRESET_BOX)
        );
    dl.panel(
        layout.preset_box,
        HEADER_BG,
        if preset_active {
            ROW_BORDER_ACTIVE
        } else {
            PANEL_BORDER_OUTER
        },
    );
    draw_step_arrow(
        dl,
        layout.mode,
        false,
        layout.preset_left,
        hovered_id == Some(ID_GFX_PRESET_LEFT),
        s,
    );
    draw_step_arrow(
        dl,
        layout.mode,
        true,
        layout.preset_right,
        hovered_id == Some(ID_GFX_PRESET_RIGHT),
        s,
    );
    let preset_txt = format!("Пресет: {}", options.openkor.preset.as_ini_str());
    dl.text_retail(
        UiFontId::LargeFon,
        layout.preset_box.x + layout.preset_box.w * 0.5,
        layout.preset_box.y + (layout.preset_box.h + LARGE_FON_H * s) * 0.5,
        s,
        if preset_active {
            UiColor::RETAIL_YELLOW
        } else {
            UiColor::WHITE
        },
        TextAlign::Center,
        Some(layout.preset_box.w - 10.0 * s),
        preset_txt,
    );

    // Visible scrollable rows
    for vis in 0..GFX_VISIBLE_ROWS {
        let row = scroll + vis;
        if row >= GFX_ROW_COUNT {
            break;
        }
        let (row_r, left_r, val_cx, right_r) = layout.row_rects(vis);
        let base_id = ID_GFX_ROW_BASE + (row as i32) * 3;
        let is_selected = selected == row + 1;
        let is_hovered = matches!(
            hovered_id,
            Some(id) if id == base_id || id == base_id + 1 || id == base_id + 2
        );
        let active = is_selected || is_hovered;
        let bg = if active {
            ROW_BG_ACTIVE
        } else if row.is_multiple_of(2) {
            ROW_BG
        } else {
            ROW_BG_ALT
        };
        let border = if active {
            ROW_BORDER_ACTIVE
        } else {
            ROW_BORDER
        };
        dl.panel(row_r, bg, border);

        let (label, value) = row_label_and_value(row, options);
        let text_y = row_r.y + (row_r.h + MENU_FON_H * s) * 0.5;
        let label_max_w = (left_r.x - row_r.x - 12.0 * s).max(40.0);
        dl.text_retail(
            UiFontId::MenuFon,
            row_r.x + 8.0 * s,
            text_y,
            s,
            if active {
                UiColor::RETAIL_YELLOW
            } else {
                UiColor::WHITE
            },
            TextAlign::Left,
            Some(label_max_w),
            label,
        );
        draw_step_arrow(
            dl,
            layout.mode,
            false,
            left_r,
            hovered_id == Some(base_id + 1),
            s,
        );
        draw_step_arrow(
            dl,
            layout.mode,
            true,
            right_r,
            hovered_id == Some(base_id + 2),
            s,
        );
        dl.text_retail(
            UiFontId::MenuFon,
            val_cx,
            text_y,
            s,
            if active {
                UiColor::RETAIL_YELLOW
            } else {
                VALUE_COLOR
            },
            TextAlign::Center,
            Some(92.0 * s),
            value,
        );
    }

    // Vertical scrollbar (`LOAD.RES` atop/abot in FrontEnd, `Esc16` mup/mrun/mdown in InGame)
    draw_scrollbar(dl, layout, scroll, ptr, hovered_id);

    // Footer buttons
    if let Some(btn) = layout.def_btn {
        let is_hov = hovered_id == Some(btn.id) || selected == GFX_ROW_COUNT + 1;
        btn.draw(
            dl,
            btn.rect,
            is_hov,
            ptr.pressed_button_id == Some(btn.id),
            false,
            false,
        );
    }
    if let Some(btn) = layout.canc_btn {
        let is_hov = hovered_id == Some(btn.id) || selected == GFX_ROW_COUNT + 2;
        btn.draw(
            dl,
            btn.rect,
            is_hov,
            ptr.pressed_button_id == Some(btn.id),
            false,
            false,
        );
    }
    if let Some(back) = layout.back_rect {
        let is_hov = hovered_id == Some(ID_GFX_BACK) || selected == GFX_ROW_COUNT + 1;
        let pressed = ptr.pressed_button_id == Some(ID_GFX_BACK);
        let bg = if pressed {
            BTN_BG_PRESSED
        } else if is_hov {
            BTN_BG_HOVER
        } else {
            BTN_BG
        };
        dl.panel(
            back,
            bg,
            if is_hov {
                ROW_BORDER_ACTIVE
            } else {
                PANEL_BORDER_OUTER
            },
        );
        dl.text_retail(
            UiFontId::MenuFon,
            back.x + back.w * 0.5,
            back.y + (back.h + MENU_FON_H * s) * 0.5,
            s,
            if is_hov {
                UiColor::RETAIL_YELLOW
            } else {
                UiColor::WHITE
            },
            TextAlign::Center,
            Some(back.w - 10.0 * s),
            "Назад",
        );
    }
}

fn draw_step_arrow(
    dl: &mut UiDrawList,
    mode: GraphicsPanelMode,
    is_right: bool,
    rect: UiRect,
    hovered: bool,
    scale: f32,
) {
    match mode {
        GraphicsPanelMode::FrontEnd => {
            let suffix = if hovered { "a" } else { "p" };
            let name = if is_right {
                format!("aright_{suffix}.msk")
            } else {
                format!("aleft_{suffix}.msk")
            };
            dl.image_rect(
                UiImageRef::load(name),
                rect,
                None,
                UiColor::WHITE,
                true,
                false,
            );
        }
        GraphicsPanelMode::InGameModal => {
            dl.panel(
                rect,
                if hovered { BTN_BG_HOVER } else { BTN_BG },
                if hovered {
                    ROW_BORDER_ACTIVE
                } else {
                    PANEL_BORDER_OUTER
                },
            );
            dl.text_retail(
                UiFontId::MenuFon,
                rect.x + rect.w * 0.5,
                rect.y + (rect.h + MENU_FON_H * scale) * 0.5,
                scale,
                if hovered {
                    UiColor::RETAIL_YELLOW
                } else {
                    VALUE_COLOR
                },
                TextAlign::Center,
                None,
                if is_right { ">" } else { "<" },
            );
        }
    }
}

fn draw_scrollbar(
    dl: &mut UiDrawList,
    layout: &GraphicsPanelLayout,
    scroll: usize,
    ptr: &MenuPointerState,
    hovered_id: Option<i32>,
) {
    let max_s = GraphicsPanelLayout::max_scroll();
    let up_disabled = scroll == 0;
    let down_disabled = scroll >= max_s;
    let thumb = layout.thumb_rect(scroll);
    let thumb_active = ptr.dragging_list_id == Some(ID_GFX_SCROLL_TRACK)
        || hovered_id == Some(ID_GFX_SCROLL_TRACK);

    match layout.mode {
        GraphicsPanelMode::FrontEnd => {
            let up_suf = if up_disabled {
                "f"
            } else if hovered_id == Some(ID_GFX_SCROLL_UP) {
                "a"
            } else {
                "p"
            };
            let dn_suf = if down_disabled {
                "f"
            } else if hovered_id == Some(ID_GFX_SCROLL_DOWN) {
                "a"
            } else {
                "p"
            };
            dl.image_rect(
                UiImageRef::load(format!("atop_{up_suf}.msk")),
                layout.sb_up,
                None,
                UiColor::WHITE,
                true,
                false,
            );
            dl.panel(layout.sb_track, SCROLL_TRACK_BG, ROW_BORDER);
            dl.rect(
                thumb,
                if thumb_active {
                    SCROLL_THUMB_ACTIVE
                } else {
                    SCROLL_THUMB
                },
            );
            dl.image_rect(
                UiImageRef::load(format!("abot_{dn_suf}.msk")),
                layout.sb_down,
                None,
                UiColor::WHITE,
                true,
                false,
            );
        }
        GraphicsPanelMode::InGameModal => {
            let up_suf = if hovered_id == Some(ID_GFX_SCROLL_UP) && !up_disabled {
                "a"
            } else {
                "p"
            };
            let dn_suf = if hovered_id == Some(ID_GFX_SCROLL_DOWN) && !down_disabled {
                "a"
            } else {
                "p"
            };
            let thumb_suf = if thumb_active { "a" } else { "p" };
            dl.image_rect(
                UiImageRef::esc16(format!("m_16\\mup_{up_suf}.txr")),
                layout.sb_up,
                None,
                if up_disabled {
                    UiColor::rgba(140, 140, 140, 255)
                } else {
                    UiColor::WHITE
                },
                false,
                false,
            );
            dl.panel(layout.sb_track, SCROLL_TRACK_BG, ROW_BORDER);
            dl.image_rect(
                UiImageRef::esc16(format!("m_16\\mrun_{thumb_suf}.txr")),
                thumb,
                None,
                UiColor::WHITE,
                false,
                false,
            );
            dl.image_rect(
                UiImageRef::esc16(format!("m_16\\mdown_{dn_suf}.txr")),
                layout.sb_down,
                None,
                if down_disabled {
                    UiColor::rgba(140, 140, 140, 255)
                } else {
                    UiColor::WHITE
                },
                false,
                false,
            );
        }
    }
}
