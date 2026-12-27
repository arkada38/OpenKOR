//! Modular pure-Rust `dev_menu` (`F11` / `` ` ``):
//! draggable and corner-resizable window (`620×440` min, `900×600` clamped default),
//! header (`|| Пауза сим.`, `+1 кадр`, `Free Cam`, `X`), 7 Russian tabs (`1. Транспорт`,
//! `2. Игрок`, `3. Среда`, `4. Телепорт`, `5. Рендер`, `6. Профайлер`, `7. Сценарии`),
//! `Vfs`-backed `dev_menu.ini` persistence (`[DEBUG]` + `[BOOKMARKS]`), and persistent
//! background overlays (multi-mode Profiler HUD, 3D AI Traffic, 3D Lights, Scenario Banner).

use openkor_vfs::Vfs;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::{DevRenderOverrides, HudSnapshot, ProfilerHudMode};
use crate::input::{GamepadNav, UiAction, UiKey, UiOptions};
use crate::openkor_settings::normalize_msaa_samples;

mod layout;
mod overlay;
mod tabs;
#[cfg(test)]
mod tests;
mod widgets;

use layout::{
    ALL_TABS, DM_DEFAULT_H, DM_DEFAULT_W, DM_MIN_H, DM_MIN_W, EnvironmentLayout, ProfilerTabLayout,
    RenderTabLayout, ScenariosLayout, TeleportLayout, VehiclesLayout, WindowChromeLayout,
};
use widgets::{dm_button, dm_resize_grip};

pub const DM_MAX_BOOKMARKS: usize = 24;

/// Maximum simultaneous multi-view render debug tiles (`1` fullscreen, `2` `2×1`, `3..=4` `2×2`).
pub const MAX_RENDER_DEBUG_TILES: usize = 4;

/// Transient in-shader diagnostic visualization mode toggled from `dev_menu` Tab 5 (`5. Рендер`)
/// (never persisted to `dev_menu.ini` or `openkor.ini`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RenderDebugView {
    #[default]
    Off = 0,
    LightClusterHeatmap = 1,
    LinearDepth = 2,
    ShadowCascades = 3,
    ShadowAtlas = 4,
    PuddleMask = 5,
    Roughness = 6,
    Normals = 7,
    SSRConfidence = 8,
    AmbientOcclusion = 9,
    Overexposure = 10,
}

impl RenderDebugView {
    /// All active (non-`Off`) debug views in canonical ascending discriminant order.
    pub const ALL_ACTIVE: [Self; 10] = [
        Self::LightClusterHeatmap,
        Self::LinearDepth,
        Self::ShadowCascades,
        Self::ShadowAtlas,
        Self::PuddleMask,
        Self::Roughness,
        Self::Normals,
        Self::SSRConfidence,
        Self::AmbientOcclusion,
        Self::Overexposure,
    ];

    /// Bitmask value (`1 << (self as u32)`) for active views, or `0` for `Off`.
    #[inline]
    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Self::Off => 0,
            other => 1u32 << (other as u32),
        }
    }

    /// Cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Normals -> SSRConfidence -> AmbientOcclusion -> Overexposure -> Off`.
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::LightClusterHeatmap,
            Self::LightClusterHeatmap => Self::LinearDepth,
            Self::LinearDepth => Self::ShadowCascades,
            Self::ShadowCascades => Self::ShadowAtlas,
            Self::ShadowAtlas => Self::PuddleMask,
            Self::PuddleMask => Self::Roughness,
            Self::Roughness => Self::Normals,
            Self::Normals => Self::SSRConfidence,
            Self::SSRConfidence => Self::AmbientOcclusion,
            Self::AmbientOcclusion => Self::Overexposure,
            Self::Overexposure => Self::Off,
        }
    }

    /// Short Russian label for Tab 5 pills and tile headers.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Выкл",
            Self::LightClusterHeatmap => "Кластеры",
            Self::LinearDepth => "Глубина",
            Self::ShadowCascades => "Каскады",
            Self::ShadowAtlas => "Атлас",
            Self::PuddleMask => "Лужи",
            Self::Roughness => "Шерохов.",
            Self::Normals => "Нормали",
            Self::SSRConfidence => "SSR",
            Self::AmbientOcclusion => "AO",
            Self::Overexposure => "Пересвет",
        }
    }

    /// Concise Russian color-legend hint shown on persistent on-screen debug tiles.
    #[inline]
    #[must_use]
    pub const fn legend(self) -> &'static str {
        match self {
            Self::Off => "",
            Self::LightClusterHeatmap => "0..62 син-зел-красн, 63+ пурп",
            Self::LinearDepth => "лог. Z-срезы (близ темн, дал светл)",
            Self::ShadowCascades => "C0 зел | C1 жёлт | C2 оранж | C3 пурп",
            Self::ShadowAtlas => "4x4 глубина фар (зел=актив)",
            Self::PuddleMask => "зелён=мокро | голуб=лужа",
            Self::Roughness => "0 чёрн (гладк) .. 1 бел (мат)",
            Self::Normals => "N*0.5+0.5 в мире",
            Self::SSRConfidence => "син низк .. зел .. жёлт высок",
            Self::AmbientOcclusion => "GTAO: тёмн щели .. бел открыто",
            Self::Overexposure => "<1 сер | <2 жёл | <4 ор | <8 кр | >8 фиол",
        }
    }
}

/// Decodes a `u32` debug mask into `(count, views, clean_mask)` capped at `4` views in ascending
/// canonical order, matching `openkor_render::RenderDebugTiles::from_mask`.
#[must_use]
pub const fn render_debug_mask_tiles(
    raw_mask: u32,
) -> (usize, [RenderDebugView; MAX_RENDER_DEBUG_TILES], u32) {
    let mut views = [RenderDebugView::Off; MAX_RENDER_DEBUG_TILES];
    let mut count = 0usize;
    let mut clean_mask = 0u32;
    let mut i = 0usize;
    while i < RenderDebugView::ALL_ACTIVE.len() {
        let v = RenderDebugView::ALL_ACTIVE[i];
        let bit = v.bit();
        if (raw_mask & bit) != 0 && count < MAX_RENDER_DEBUG_TILES {
            views[count] = v;
            clean_mask |= bit;
            count += 1;
        }
        i += 1;
    }
    (count, views, clean_mask)
}

/// Computes the screen-space [`UiRect`] for `tile_idx` (`0..count`) in a `(cw, ch)` canvas.
#[must_use]
pub fn render_debug_tile_rect(tile_idx: usize, count: usize, cw: f32, ch: f32) -> UiRect {
    if count <= 1 {
        UiRect::new(0.0, 0.0, cw, ch)
    } else if count == 2 {
        let hw = (cw * 0.5).floor();
        if tile_idx == 0 {
            UiRect::new(0.0, 0.0, hw, ch)
        } else {
            UiRect::new(hw, 0.0, cw - hw, ch)
        }
    } else {
        let hw = (cw * 0.5).floor();
        let hh = (ch * 0.5).floor();
        let col = tile_idx & 1;
        let row = (tile_idx >> 1) & 1;
        let x = if col == 0 { 0.0 } else { hw };
        let y = if row == 0 { 0.0 } else { hh };
        let w = if col == 0 { hw } else { cw - hw };
        let h = if row == 0 { hh } else { ch - hh };
        UiRect::new(x, y, w, h)
    }
}

/// Active `dev_menu` tab (`1..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevMenuTab {
    #[default]
    Vehicles,
    Player,
    Environment,
    Teleport,
    Render,
    Profiler,
    Scenarios,
}

pub(crate) const WEATHER_ZONES: [&str; 8] = [
    "W1 Равнина",
    "W2 Лес",
    "W3 Север",
    "W4 Степь",
    "W5 Туннель",
    "W6 Горы",
    "W7 Террейн",
    "W8 Шахта",
];

/// Saved world bookmark persisted in `dev_menu.ini` `[BOOKMARKS]`.
#[derive(Debug, Clone, PartialEq)]
pub struct DevBookmark {
    pub name: String,
    pub pos: [f32; 3],
}

/// Active interactive slider drag target inside `dev_menu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActiveSlider {
    Hour,
    Weather,
    FreeCamSpeed,
}

/// Complete stateful pure-Rust `dev_menu` (`F11`).
#[derive(Debug, Clone)]
pub struct DevMenuState {
    pub open: bool,
    pub tab: DevMenuTab,
    pub win_x: f32,
    pub win_y: f32,
    pub win_w: f32,
    pub win_h: f32,
    pub dragging_window: bool,
    pub resizing_window: bool,
    drag_offset: (f32, f32),
    resize_origin: (f32, f32, f32, f32),
    last_canvas_size: (f32, f32),
    pub(crate) active_slider: Option<ActiveSlider>,
    pub active_edit_id: u32,
    pub pointer_pos: (f32, f32),
    pub pointer_down: bool,

    // Header & background persistent modes
    pub sim_paused: bool,
    pub god_mode: bool,
    pub inf_fuel: bool,
    pub ignore_police: bool,
    pub reveal_map: bool,
    pub freeze_time: bool,
    pub locked_hour: f64,
    pub time_speed_mult: f32,
    pub freeze_weather: bool,
    pub locked_weather: f32,

    // Persistent debug flags (`dev_menu.ini` `[DEBUG]`)
    pub mini_hud: bool,
    pub profiler_hud: ProfilerHudMode,
    pub world_traffic: bool,
    pub world_lights: bool,
    pub world_boxes: bool,
    pub ini_wireframe: bool,
    // Mirrored user display/MSAA fields (authoritative copy lives in `UiOptions::openkor` / `openkor.ini`)
    pub vsync: bool,
    pub max_fps: u32,
    pub render_interpolation: bool,
    pub msaa_samples: u32,
    /// Adapter-supported MSAA bitmask (`bit0=1x, bit1=2x, bit2=4x`), synced from `UiOptions`.
    pub supported_msaa_mask: u8,
    /// Primary transient in-shader diagnostic visualization mode (mirrors `render_debug_mask`).
    pub render_debug_view: RenderDebugView,
    /// Transient bitmask of up to `4` active diagnostic views (never written to INI).
    pub render_debug_mask: u32,
    /// Transient 3D CSM cascade bounds wireframe overlay toggle (never persisted).
    pub world_shadow_frusta: bool,
    /// Transient selected Light Inspector slot index for 3D volume wireframe (never persisted).
    pub selected_light_slot: Option<usize>,
    /// Transient `0.5 s` wall-clock auto-reload polling for active 3D `.glb` cabin (never persisted).
    pub cabin_auto_reload: bool,
    /// Transient live A/B render-pass bypass switches (never persisted; reset on world unload).
    pub render_overrides: DevRenderOverrides,
    /// Transient profiler freeze toggle mirrored from Tab 6 (never persisted).
    pub profiler_frozen: bool,

    // Tab 1: Vehicles & Trailers
    pub veh_cat_filter: i32, // -1 = all, 0 = car, 1 = truck, 2 = tractor
    pub veh_selected: usize,
    pub veh_skin: usize,
    pub veh_scroll: usize,
    pub tr_selected: usize,
    pub tr_skin: usize,
    pub tr_scroll: usize,

    // Tab 2: Player money edit
    pub money_buf: String,

    // Tab 4: Teleport, FreeCam, XYZ, Bookmarks
    pub town_scroll: usize,
    pub free_cam_speed: f32,
    pub xyz_buf: [String; 3],
    pub bm_name_buf: String,
    pub bookmarks: Vec<DevBookmark>,
    pub bm_scroll: usize,

    // Tab 5 & 6: Scrollable tables
    pub light_scroll: usize,
    pub pass_scroll: usize,

    // Tab 7: Scenarios
    pub scn_selected: usize,
    pub scn_scroll: usize,
    pub scn_path_buf: String,

    // Status toast (`4.5 s` display) & cursor blink timer
    pub status_msg: String,
    pub status_ttl_ms: f64,
    pub blink_ms: f64,
}

impl Default for DevMenuState {
    fn default() -> Self {
        Self {
            open: false,
            tab: DevMenuTab::Vehicles,
            win_x: 36.0,
            win_y: 36.0,
            win_w: DM_DEFAULT_W,
            win_h: DM_DEFAULT_H,
            dragging_window: false,
            resizing_window: false,
            drag_offset: (0.0, 0.0),
            resize_origin: (0.0, 0.0, DM_DEFAULT_W, DM_DEFAULT_H),
            last_canvas_size: (1280.0, 720.0),
            active_slider: None,
            active_edit_id: 0,
            pointer_pos: (0.0, 0.0),
            pointer_down: false,
            sim_paused: false,
            god_mode: false,
            inf_fuel: false,
            ignore_police: false,
            reveal_map: false,
            freeze_time: false,
            locked_hour: 12.0,
            time_speed_mult: 1.0,
            freeze_weather: false,
            locked_weather: 0.0,
            mini_hud: false,
            profiler_hud: ProfilerHudMode::Off,
            world_traffic: false,
            world_lights: false,
            world_boxes: false,
            ini_wireframe: false,
            vsync: true,
            max_fps: 0,
            render_interpolation: true,
            msaa_samples: 1,
            supported_msaa_mask: 0b111,
            render_debug_view: RenderDebugView::Off,
            render_debug_mask: 0,
            world_shadow_frusta: false,
            selected_light_slot: None,
            cabin_auto_reload: false,
            render_overrides: DevRenderOverrides::default(),
            profiler_frozen: false,
            veh_cat_filter: -1,
            veh_selected: 0,
            veh_skin: 0,
            veh_scroll: 0,
            tr_selected: 0,
            tr_skin: 0,
            tr_scroll: 0,
            money_buf: "100000".to_owned(),
            town_scroll: 0,
            free_cam_speed: 40.0,
            xyz_buf: ["0.0".to_owned(), "0.0".to_owned(), "0.0".to_owned()],
            bm_name_buf: "Точка 1".to_owned(),
            bookmarks: Vec::new(),
            bm_scroll: 0,
            light_scroll: 0,
            pass_scroll: 0,
            scn_selected: 0,
            scn_scroll: 0,
            scn_path_buf: "./scenario.scn".to_owned(),
            status_msg: String::new(),
            status_ttl_ms: 0.0,
            blink_ms: 0.0,
        }
    }
}

impl DevMenuState {
    /// Toggles `dev_menu` visibility (does NOT auto-pause simulation).
    pub fn toggle(&mut self) {
        self.open = !self.open;
        self.dragging_window = false;
        self.resizing_window = false;
        self.active_slider = None;
        self.active_edit_id = 0;
        self.pointer_down = false;
    }

    /// Sets the persistent detachable Profiler HUD overlay mode and keeps `mini_hud` in sync.
    pub fn set_profiler_hud(&mut self, mode: ProfilerHudMode) {
        self.profiler_hud = mode;
        self.mini_hud = mode != ProfilerHudMode::Off;
    }

    /// Resolves the effective Profiler HUD mode (honoring legacy direct `self.mini_hud = true` writes).
    #[inline]
    #[must_use]
    pub const fn effective_profiler_hud(&self) -> ProfilerHudMode {
        if !matches!(self.profiler_hud, ProfilerHudMode::Off) {
            self.profiler_hud
        } else if self.mini_hud {
            ProfilerHudMode::Compact
        } else {
            ProfilerHudMode::Off
        }
    }

    /// Resets world-only transient flags when unloading a world.
    pub fn on_world_unloaded(&mut self) {
        self.sim_paused = false;
        self.reveal_map = false;
        self.render_debug_view = RenderDebugView::Off;
        self.render_debug_mask = 0;
        self.world_shadow_frusta = false;
        self.selected_light_slot = None;
        self.cabin_auto_reload = false;
        self.render_overrides.reset();
        self.profiler_frozen = false;
    }

    /// Synchronizes `render_debug_mask` and primary `render_debug_view` from a raw bitmask.
    pub fn set_render_debug_mask(&mut self, raw_mask: u32) {
        let (count, views, clean_mask) = render_debug_mask_tiles(raw_mask);
        self.render_debug_mask = clean_mask;
        self.render_debug_view = if count == 0 {
            RenderDebugView::Off
        } else {
            views[0]
        };
    }

    /// Synchronizes both `render_debug_view` and `render_debug_mask` from a single view.
    pub fn set_render_debug_view(&mut self, view: RenderDebugView) {
        self.render_debug_view = view;
        self.render_debug_mask = view.bit();
    }

    /// Advances status toast fade & 400 ms editbox caret blink timer.
    pub fn tick(&mut self, dt_ms: f64) {
        self.blink_ms = (self.blink_ms + dt_ms) % 800.0;
        if self.status_ttl_ms > 0.0 {
            self.status_ttl_ms = (self.status_ttl_ms - dt_ms).max(0.0);
            if self.status_ttl_ms <= 0.0 {
                self.status_msg.clear();
            }
        }
    }

    pub fn set_status(&mut self, msg: impl Into<String>) {
        self.status_msg = msg.into();
        self.status_ttl_ms = 4500.0;
    }

    /// Mirrors user display & MSAA fields from [`UiOptions::openkor`] into Tab 5's display state.
    pub fn sync_from_openkor(&mut self, options: &UiOptions) {
        self.vsync = options.openkor.vsync;
        self.max_fps = options.openkor.max_fps;
        self.render_interpolation = options.openkor.render_interpolation;
        self.msaa_samples = normalize_msaa_samples(options.openkor.msaa_samples);
        self.supported_msaa_mask = options.supported_msaa_mask | 0b001;
    }

    /// Loads `[DEBUG]` debug-only flags and `[BOOKMARKS]` from `dev_menu.ini` via `Vfs`,
    /// mirroring user display/MSAA fields from `options.openkor`.
    ///
    /// Tracks `saw_profiler_hud` so an explicit `profiler_hud=<0..3>` always wins over
    /// `mini_hud=<0|1>` regardless of key order, while legacy `mini_hud=1` migrates to `Compact`.
    pub fn load_ini(&mut self, vfs: &dyn Vfs, options: &mut UiOptions) {
        self.sync_from_openkor(options);
        let Ok(bytes) = vfs.read("dev_menu.ini") else {
            return;
        };
        let text = String::from_utf8_lossy(&bytes);
        let mut section = String::new();
        let mut saw_profiler_hud = false;
        let mut legacy_mini_hud = false;
        self.bookmarks.clear();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_ascii_uppercase();
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match section.as_str() {
                "DEBUG" => match key.as_str() {
                    "mini_hud" => legacy_mini_hud = val != "0",
                    "profiler_hud" => {
                        if let Ok(raw) = val.parse::<u8>() {
                            saw_profiler_hud = true;
                            self.set_profiler_hud(ProfilerHudMode::from_u8(raw));
                        }
                    }
                    "world_traffic" => self.world_traffic = val != "0",
                    "world_lights" => self.world_lights = val != "0",
                    "world_boxes" => self.world_boxes = val != "0",
                    "wireframe" => {
                        self.ini_wireframe = val != "0";
                        options.wireframe = self.ini_wireframe;
                    }
                    _ => {}
                },
                "BOOKMARKS" if key.starts_with("bm") && self.bookmarks.len() < DM_MAX_BOOKMARKS => {
                    let mut parts = val.splitn(4, ';');
                    if let (Some(xs), Some(ys), Some(zs), Some(name)) =
                        (parts.next(), parts.next(), parts.next(), parts.next())
                        && let (Ok(x), Ok(y), Ok(z)) =
                            (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                    {
                        self.bookmarks.push(DevBookmark {
                            name: if name.is_empty() {
                                "Закладка".to_owned()
                            } else {
                                name.to_owned()
                            },
                            pos: [x, y, z],
                        });
                    }
                }
                _ => {}
            }
        }
        if !saw_profiler_hud {
            self.set_profiler_hud(if legacy_mini_hud {
                ProfilerHudMode::Compact
            } else {
                ProfilerHudMode::Off
            });
        }
    }

    /// Saves strictly `[DEBUG]` debug flags (`mini_hud`, `profiler_hud`, `world_traffic`,
    /// `world_lights`, `wireframe`) and `[BOOKMARKS]` to `dev_menu.ini` via `Vfs`.
    /// User preferences (`vsync`, `max_fps`, `msaa`, HUD, touch, graphics) live in `openkor.ini`.
    pub fn save_ini(&self, vfs: &dyn Vfs, options: &UiOptions) {
        let mode = self.effective_profiler_hud();
        let mut out = String::new();
        out.push_str("[DEBUG]\r\n");
        out.push_str(&format!(
            "mini_hud={}\r\n",
            i32::from(mode != ProfilerHudMode::Off)
        ));
        out.push_str(&format!("profiler_hud={}\r\n", mode.as_u8()));
        out.push_str(&format!(
            "world_traffic={}\r\n",
            i32::from(self.world_traffic)
        ));
        out.push_str(&format!(
            "world_lights={}\r\n",
            i32::from(self.world_lights)
        ));
        out.push_str(&format!("world_boxes={}\r\n", i32::from(self.world_boxes)));
        out.push_str(&format!("wireframe={}\r\n", i32::from(options.wireframe)));
        out.push_str("\r\n[BOOKMARKS]\r\n");
        out.push_str(&format!("count={}\r\n", self.bookmarks.len()));
        for (i, bm) in self.bookmarks.iter().take(DM_MAX_BOOKMARKS).enumerate() {
            out.push_str(&format!(
                "bm{i}={:.2};{:.2};{:.2};{}\r\n",
                bm.pos[0], bm.pos[1], bm.pos[2], bm.name
            ));
        }
        let _ = vfs.write_atomic("dev_menu.ini", out.as_bytes());
    }

    pub(crate) fn bg_flags_action(&self) -> UiAction {
        UiAction::DevSetBackgroundFlags {
            god_mode: self.god_mode,
            inf_fuel: self.inf_fuel,
            ignore_police: self.ignore_police,
            reveal_map: self.reveal_map,
            freeze_time: self.freeze_time,
            locked_hour: self.locked_hour,
            freeze_weather: self.freeze_weather,
            locked_weather: self.locked_weather,
        }
    }

    pub(crate) fn clamped_window(&self, cw: f32, ch: f32) -> UiRect {
        let max_w = (cw - 20.0).max(200.0);
        let max_h = (ch - 20.0).max(200.0);
        let w = self.win_w.clamp(DM_MIN_W.min(max_w), max_w);
        let h = self.win_h.clamp(DM_MIN_H.min(max_h), max_h);
        let x = self.win_x.clamp(4.0, (cw - w - 4.0).max(4.0));
        let y = self.win_y.clamp(4.0, (ch - h - 4.0).max(4.0));
        UiRect::new(x, y, w, h)
    }

    fn edit_buf_mut(&mut self) -> Option<&mut String> {
        match self.active_edit_id {
            201 => Some(&mut self.money_buf),
            410 => Some(&mut self.xyz_buf[0]),
            411 => Some(&mut self.xyz_buf[1]),
            412 => Some(&mut self.xyz_buf[2]),
            413 => Some(&mut self.bm_name_buf),
            601 => Some(&mut self.scn_path_buf),
            _ => None,
        }
    }

    /// Handles text input into the currently focused `dev_menu` editbox.
    pub fn handle_text_input(&mut self, text: &str) -> bool {
        if !self.open || self.active_edit_id == 0 {
            return false;
        }
        let numeric_only = matches!(self.active_edit_id, 201 | 410..=412);
        let max_len = match self.active_edit_id {
            201 => 12,
            410..=412 => 14,
            413 => 36,
            601 => 96,
            _ => 32,
        };
        if let Some(buf) = self.edit_buf_mut() {
            for ch in text.chars() {
                if ch.is_control() || buf.chars().count() >= max_len {
                    continue;
                }
                if numeric_only && !matches!(ch, '0'..='9' | '-' | '.') {
                    continue;
                }
                buf.push(ch);
            }
            return true;
        }
        false
    }

    /// Keyboard / gamepad handler (`1..7` tabs, `Left`/`Right`/`Tab` cycling, `Up`/`Down` scroll).
    pub fn handle_nav(
        &mut self,
        key: Option<UiKey>,
        pad: Option<GamepadNav>,
        snap: &HudSnapshot,
        _options: &mut UiOptions,
    ) -> Vec<UiAction> {
        let mut actions = Vec::new();
        if !self.open {
            return actions;
        }
        if key == Some(UiKey::Escape) || pad == Some(GamepadNav::Cancel) {
            if self.active_edit_id != 0 {
                self.active_edit_id = 0;
            } else {
                self.open = false;
            }
            return actions;
        }
        if key == Some(UiKey::F11) || (key == Some(UiKey::Grave) && self.active_edit_id == 0) {
            self.open = false;
            return actions;
        }

        if self.active_edit_id != 0 {
            match key {
                Some(UiKey::Backspace) => {
                    if let Some(buf) = self.edit_buf_mut() {
                        buf.pop();
                    }
                }
                Some(UiKey::Enter) => {
                    let id = self.active_edit_id;
                    self.active_edit_id = 0;
                    if id == 201
                        && let Ok(val) = self.money_buf.trim().parse::<i32>()
                    {
                        actions.push(UiAction::DevSetMoney { amount: val.max(0) });
                        self.set_status(format!("Баланс установлен: ${}", val.max(0)));
                    }
                }
                _ => {}
            }
            return actions;
        }

        let (cw, ch) = self.last_canvas_size;
        match key {
            Some(UiKey::Char('1')) => self.tab = DevMenuTab::Vehicles,
            Some(UiKey::Char('2')) => self.tab = DevMenuTab::Player,
            Some(UiKey::Char('3')) => self.tab = DevMenuTab::Environment,
            Some(UiKey::Char('4')) => self.tab = DevMenuTab::Teleport,
            Some(UiKey::Char('5')) => self.tab = DevMenuTab::Render,
            Some(UiKey::Char('6')) => self.tab = DevMenuTab::Profiler,
            Some(UiKey::Char('7')) => self.tab = DevMenuTab::Scenarios,
            Some(UiKey::Left) | None
                if pad == Some(GamepadNav::PrevTab) || key == Some(UiKey::Left) =>
            {
                let cur = ALL_TABS
                    .iter()
                    .position(|(t, _, _)| *t == self.tab)
                    .unwrap_or(0);
                self.tab = ALL_TABS[cur.checked_sub(1).unwrap_or(ALL_TABS.len() - 1)].0;
            }
            Some(UiKey::Right) | Some(UiKey::Tab)
                if matches!(key, Some(UiKey::Right | UiKey::Tab)) =>
            {
                let cur = ALL_TABS
                    .iter()
                    .position(|(t, _, _)| *t == self.tab)
                    .unwrap_or(0);
                self.tab = ALL_TABS[(cur + 1) % ALL_TABS.len()].0;
            }
            Some(UiKey::Up) => self.handle_wheel(1.0, snap, cw, ch),
            Some(UiKey::Down) => self.handle_wheel(-1.0, snap, cw, ch),
            _ => {
                if pad == Some(GamepadNav::NextTab) {
                    let cur = ALL_TABS
                        .iter()
                        .position(|(t, _, _)| *t == self.tab)
                        .unwrap_or(0);
                    self.tab = ALL_TABS[(cur + 1) % ALL_TABS.len()].0;
                }
            }
        }
        actions
    }

    /// Resize-aware, pointer-targeted mouse-wheel scrolling across all list/table panels.
    pub fn handle_wheel(&mut self, delta_y: f32, snap: &HudSnapshot, cw: f32, ch: f32) {
        if !self.open || delta_y == 0.0 {
            return;
        }
        self.last_canvas_size = (cw.max(200.0), ch.max(200.0));
        let chrome = WindowChromeLayout::compute(self.clamped_window(cw, ch));
        let (px, py) = self.pointer_pos;
        let step = 2usize;

        let apply = |scroll: &mut usize, max_scroll: usize, st: usize| {
            if delta_y > 0.0 {
                *scroll = scroll.saturating_sub(st);
            } else {
                *scroll = (*scroll + st).min(max_scroll);
            }
        };

        match self.tab {
            DevMenuTab::Vehicles => {
                let lay = VehiclesLayout::compute(chrome.content);
                let veh_max = self
                    .filtered_vehicles(snap)
                    .len()
                    .saturating_sub(lay.veh_vis_rows);
                let tr_max = snap.dev_trailers.len().saturating_sub(lay.tr_vis_rows);
                if lay.tr_list.contains(px, py) {
                    apply(&mut self.tr_scroll, tr_max, step);
                } else {
                    apply(&mut self.veh_scroll, veh_max, step);
                }
            }
            DevMenuTab::Teleport => {
                let lay = TeleportLayout::compute(chrome.content);
                let town_max = snap.map_towns.len().saturating_sub(lay.town_vis_rows);
                let bm_max = self.bookmarks.len().saturating_sub(lay.bm_vis_rows);
                if lay.bm_list.contains(px, py) {
                    apply(&mut self.bm_scroll, bm_max, 1);
                } else {
                    apply(&mut self.town_scroll, town_max, step);
                }
            }
            DevMenuTab::Render => {
                let lay = RenderTabLayout::compute(chrome.content);
                let max_l = snap
                    .dev_light_inspector
                    .len()
                    .saturating_sub(lay.light_vis_rows);
                apply(&mut self.light_scroll, max_l, step);
            }
            DevMenuTab::Profiler => {
                let lay = ProfilerTabLayout::compute(chrome.content);
                let total = snap
                    .frame_profile
                    .as_ref()
                    .map_or(snap.pass_timings.len(), |p| p.passes.len());
                let max_p = total.saturating_sub(lay.pass_vis_rows);
                apply(&mut self.pass_scroll, max_p, step);
            }
            DevMenuTab::Scenarios => {
                let lay = ScenariosLayout::compute(chrome.content);
                let max_s = snap.scenario_files.len().saturating_sub(lay.scn_vis_rows);
                apply(&mut self.scn_scroll, max_s, step);
            }
            DevMenuTab::Player | DevMenuTab::Environment => {}
        }
    }

    pub fn handle_pointer_move(
        &mut self,
        lx: f32,
        ly: f32,
        cw: f32,
        ch: f32,
        _options: &mut UiOptions,
    ) -> Vec<UiAction> {
        self.pointer_pos = (lx, ly);
        self.last_canvas_size = (cw.max(200.0), ch.max(200.0));
        let mut actions = Vec::new();
        if !self.open {
            return actions;
        }
        if self.dragging_window {
            self.win_x = lx - self.drag_offset.0;
            self.win_y = ly - self.drag_offset.1;
            return actions;
        }
        if self.resizing_window {
            let (ox, oy, ow, oh) = self.resize_origin;
            let max_w = (cw - self.win_x - 4.0).max(DM_MIN_W.min((cw - 20.0).max(200.0)));
            let max_h = (ch - self.win_y - 4.0).max(DM_MIN_H.min((ch - 20.0).max(200.0)));
            self.win_w = (ow + (lx - ox)).clamp(DM_MIN_W.min(max_w), max_w);
            self.win_h = (oh + (ly - oy)).clamp(DM_MIN_H.min(max_h), max_h);
            return actions;
        }
        if let Some(sl) = self.active_slider {
            let chrome = WindowChromeLayout::compute(self.clamped_window(cw, ch));
            match sl {
                ActiveSlider::Hour => {
                    let lay = EnvironmentLayout::compute(chrome.content);
                    let t = ((lx - lay.hour_slider_track.x) / lay.hour_slider_track.w.max(1.0))
                        .clamp(0.0, 1.0);
                    let h = f64::from(t) * 23.99;
                    self.locked_hour = h;
                    actions.push(UiAction::SetTimeOfDay { hour: h });
                    if self.freeze_time {
                        actions.push(self.bg_flags_action());
                    }
                }
                ActiveSlider::Weather => {
                    let lay = EnvironmentLayout::compute(chrome.content);
                    let t = ((lx - lay.weather_slider_track.x)
                        / lay.weather_slider_track.w.max(1.0))
                    .clamp(0.0, 1.0);
                    self.locked_weather = t;
                    actions.push(UiAction::DevSetWeatherIntensity { level: t, zone: -1 });
                    if self.freeze_weather {
                        actions.push(self.bg_flags_action());
                    }
                }
                ActiveSlider::FreeCamSpeed => {
                    let lay = TeleportLayout::compute(chrome.content);
                    let t = ((lx - lay.fcam_slider_track.x) / lay.fcam_slider_track.w.max(1.0))
                        .clamp(0.0, 1.0);
                    self.free_cam_speed = 5.0 + t * 395.0;
                    actions.push(UiAction::DevSetFreeCamSpeed {
                        speed: self.free_cam_speed,
                    });
                }
            }
        }
        actions
    }

    pub fn handle_pointer_release(&mut self, _options: &mut UiOptions, _vfs: &dyn Vfs) {
        self.dragging_window = false;
        self.resizing_window = false;
        self.active_slider = None;
        self.pointer_down = false;
    }

    /// Handles mouse/touch press inside `dev_menu`.
    #[allow(clippy::too_many_arguments)]
    pub fn handle_click(
        &mut self,
        lx: f32,
        ly: f32,
        cw: f32,
        ch: f32,
        snap: &HudSnapshot,
        options: &mut UiOptions,
        vfs: &dyn Vfs,
    ) -> Vec<UiAction> {
        self.pointer_pos = (lx, ly);
        self.last_canvas_size = (cw.max(200.0), ch.max(200.0));
        self.pointer_down = true;
        let mut actions = Vec::new();
        let win = self.clamped_window(cw, ch);
        if !win.contains(lx, ly) {
            self.active_edit_id = 0;
            return actions;
        }

        let chrome = WindowChromeLayout::compute(win);

        // Corner resize grip (bottom-right 16×16): sync clamped origin before resizing.
        if chrome.resize_grip.contains(lx, ly) {
            self.win_x = win.x;
            self.win_y = win.y;
            self.resizing_window = true;
            self.resize_origin = (lx, ly, win.w, win.h);
            return actions;
        }

        // Header buttons
        if chrome.close_btn.contains(lx, ly) {
            self.open = false;
            return actions;
        }
        if chrome.fcam_btn.contains(lx, ly) {
            actions.push(UiAction::ToggleFreeCam);
            self.set_status("Переключена свободная камера (Free Cam)");
            return actions;
        }
        if chrome.step_btn.contains(lx, ly) {
            self.sim_paused = true;
            actions.push(UiAction::DevToggleSimPause(true));
            actions.push(UiAction::DevStepSimOneFrame);
            self.set_status("Шаг симуляции +1 кадр");
            return actions;
        }
        if chrome.pause_btn.contains(lx, ly) {
            self.sim_paused = !self.sim_paused;
            actions.push(UiAction::DevToggleSimPause(self.sim_paused));
            self.set_status(if self.sim_paused {
                "Симуляция на паузе"
            } else {
                "Симуляция запущена"
            });
            return actions;
        }

        // Title bar drag
        if chrome.title_drag.contains(lx, ly) {
            self.dragging_window = true;
            self.drag_offset = (lx - win.x, ly - win.y);
            return actions;
        }

        // 7-Tab bar
        for &(tab, tr) in &chrome.tabs {
            if tr.contains(lx, ly) {
                self.tab = tab;
                self.active_edit_id = 0;
                return actions;
            }
        }

        let pos = (lx, ly);
        self.active_edit_id = 0;
        match self.tab {
            DevMenuTab::Vehicles => {
                self.click_tab_vehicles(pos, chrome.content, snap, &mut actions);
            }
            DevMenuTab::Player => {
                self.click_tab_player(pos, chrome.content, &mut actions);
            }
            DevMenuTab::Environment => {
                self.click_tab_environment(pos, chrome.content, snap, &mut actions);
            }
            DevMenuTab::Teleport => {
                self.click_tab_teleport(pos, chrome.content, snap, options, vfs, &mut actions);
            }
            DevMenuTab::Render => {
                self.click_tab_render(pos, chrome.content, snap, options, vfs, &mut actions);
            }
            DevMenuTab::Profiler => {
                self.click_tab_profiler(pos, chrome.content, options, vfs, &mut actions);
            }
            DevMenuTab::Scenarios => {
                self.click_tab_scenarios(pos, chrome.content, snap, &mut actions);
            }
        }
        actions
    }

    /// Emits persistent overlays and, when `self.open == true`, the full 7-tab `dev_menu` window.
    pub fn draw(&self, dl: &mut UiDrawList, snap: &HudSnapshot, options: &UiOptions) {
        self.draw_persistent_overlays_with_top_hud(dl, snap, options.top_hud);
        if !self.open {
            return;
        }
        let (cw, ch) = dl.canvas.size();
        let win = self.clamped_window(cw, ch);
        let chrome = WindowChromeLayout::compute(win);
        let (px, py) = self.pointer_pos;
        let caret_on = self.blink_ms < 400.0;

        // Window frame & header
        dl.panel(
            win,
            UiColor::rgba(22, 26, 34, 242),
            UiColor::rgba(88, 138, 198, 245),
        );
        dl.rect(chrome.header, UiColor::rgba(32, 42, 58, 250));
        dl.text_clipped(
            UiFontId::Mono8x16,
            win.x + 12.0,
            win.y + 9.0,
            1.0,
            UiColor::rgba(235, 244, 255, 255),
            TextAlign::Left,
            (chrome.title_drag.w - 16.0).max(40.0),
            "OPENKOR DEV MENU  [F11 / ~]",
        );

        dm_button(
            dl,
            chrome.pause_btn,
            if self.sim_paused {
                "> Пуск сим."
            } else {
                "|| Пауза сим."
            },
            self.sim_paused,
            chrome.pause_btn.contains(px, py),
        );
        dm_button(
            dl,
            chrome.step_btn,
            "+1 кадр",
            false,
            chrome.step_btn.contains(px, py),
        );
        dm_button(
            dl,
            chrome.fcam_btn,
            "Free Cam",
            snap.free_cam_active,
            chrome.fcam_btn.contains(px, py),
        );
        dm_button(
            dl,
            chrome.close_btn,
            "X",
            false,
            chrome.close_btn.contains(px, py),
        );

        // 7-Tab bar (switches to compact labels below 740 px so 620 px never overflows)
        for (i, &(tab, tr)) in chrome.tabs.iter().enumerate() {
            let label = if chrome.compact_tabs {
                ALL_TABS[i].2
            } else {
                ALL_TABS[i].1
            };
            dm_button(dl, tr, label, tab == self.tab, tr.contains(px, py));
        }

        match self.tab {
            DevMenuTab::Vehicles => self.draw_tab_vehicles(dl, chrome.content, snap),
            DevMenuTab::Player => self.draw_tab_player(dl, chrome.content, snap, caret_on),
            DevMenuTab::Environment => self.draw_tab_environment(dl, chrome.content, snap),
            DevMenuTab::Teleport => self.draw_tab_teleport(dl, chrome.content, snap, caret_on),
            DevMenuTab::Render => self.draw_tab_render(dl, chrome.content, snap, options),
            DevMenuTab::Profiler => {
                self.draw_tab_profiler(dl, chrome.content, snap, options.openkor.vsync)
            }
            DevMenuTab::Scenarios => self.draw_tab_scenarios(dl, chrome.content, snap, caret_on),
        }

        // Footer bar + bottom-right resize grip (text clipped away from grip)
        dl.rect(chrome.footer, UiColor::rgba(16, 20, 26, 245));
        let (foot_col, foot_txt) = if !self.status_msg.is_empty() {
            (UiColor::rgba(130, 235, 165, 255), self.status_msg.as_str())
        } else {
            (
                UiColor::rgba(145, 158, 178, 255),
                "1..7 — вкладки, колесо — скролл, угол — размер, Esc/F11/~ — закрыть",
            )
        };
        dl.text_clipped(
            UiFontId::Mono8x16,
            chrome.footer.x + 10.0,
            chrome.footer.y + 4.0,
            1.0,
            foot_col,
            TextAlign::Left,
            chrome.footer_text_max_w,
            foot_txt,
        );
        dm_resize_grip(
            dl,
            chrome.resize_grip,
            self.resizing_window,
            chrome.resize_grip.contains(px, py),
        );
    }
}
