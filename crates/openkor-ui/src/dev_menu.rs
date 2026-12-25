//! Pure-Rust 1:1 port of `src/engine/dev_menu.cpp` (`F11` / `` ` ``):
//! draggable `760×540` window, header (`|| Пауза сим.`, `+1 кадр`, `Free Cam`, `X`),
//! 6 Russian tabs (`1. Транспорт`, `2. Игрок`, `3. Среда`, `4. Телепорт`, `5. Отладка`,
//! `6. Сценарии`), `Vfs`-backed `dev_menu.ini` persistence (`[DEBUG]` + `[BOOKMARKS]`),
//! and persistent background overlays (Mini-HUD, 3D AI Traffic, 3D Lights, Scenario Banner).

use openkor_vfs::Vfs;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::{
    DevCatalogRow, HudSnapshot, TOP_HUD_ASYMMETRY_PX, TOP_HUD_MAX_GAP_PX, TOP_HUD_SCALE_PCT_MAX,
    TOP_HUD_SCALE_PCT_MIN, TopHudConfig,
};
use crate::input::{GamepadNav, UiAction, UiKey, UiOptions};
use crate::openkor_settings::{
    FPS_CAP_PRESETS, GraphicsPreset, fps_cap_label, msaa_label, normalize_msaa_samples,
    step_preset_u32, step_supported_msaa,
};

pub const DM_MAX_BOOKMARKS: usize = 24;

/// Transient in-shader diagnostic visualization mode toggled from `dev_menu` Tab 5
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
}

impl RenderDebugView {
    /// Cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Normals -> SSRConfidence -> AmbientOcclusion -> Off`.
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
            Self::AmbientOcclusion => Self::Off,
        }
    }

    /// Short Russian label for Tab 5 button and status toast.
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
        }
    }
}

/// Active `dev_menu` tab (`1..=6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevMenuTab {
    #[default]
    Vehicles,
    Player,
    Environment,
    Teleport,
    Debug,
    Scenarios,
}

const ALL_TABS: [(DevMenuTab, &str); 6] = [
    (DevMenuTab::Vehicles, "1. Транспорт"),
    (DevMenuTab::Player, "2. Игрок"),
    (DevMenuTab::Environment, "3. Среда"),
    (DevMenuTab::Teleport, "4. Телепорт"),
    (DevMenuTab::Debug, "5. Отладка"),
    (DevMenuTab::Scenarios, "6. Сценарии"),
];

const WEATHER_ZONES: [&str; 8] = [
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

/// Active interactive widget drag/edit target inside `dev_menu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveSlider {
    Hour,
    Weather,
    FreeCamSpeed,
    HudGap,
    HudScale,
}

/// Complete stateful pure-Rust `dev_menu` matching `src/engine/dev_menu.cpp`.
#[derive(Debug, Clone)]
pub struct DevMenuState {
    pub open: bool,
    pub tab: DevMenuTab,
    pub win_x: f32,
    pub win_y: f32,
    pub win_w: f32,
    pub win_h: f32,
    pub dragging_window: bool,
    drag_offset: (f32, f32),
    active_slider: Option<ActiveSlider>,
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
    pub world_traffic: bool,
    pub world_lights: bool,
    pub ini_wireframe: bool,
    // Mirrored user display/MSAA fields (authoritative copy lives in `UiOptions::openkor` / `openkor.ini`)
    pub vsync: bool,
    pub max_fps: u32,
    pub render_interpolation: bool,
    pub msaa_samples: u32,
    /// Adapter-supported MSAA bitmask (`bit0=1x, bit1=2x, bit2=4x`), synced from `UiOptions`.
    pub supported_msaa_mask: u8,
    /// Transient in-shader diagnostic visualization mode (never written to INI).
    pub render_debug_view: RenderDebugView,
    /// Transient `0.5 s` wall-clock auto-reload polling for active 3D `.glb` cabin (never persisted).
    pub cabin_auto_reload: bool,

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

    // Tab 6: Scenarios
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
            win_w: 760.0,
            win_h: 540.0,
            dragging_window: false,
            drag_offset: (0.0, 0.0),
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
            world_traffic: false,
            world_lights: false,
            ini_wireframe: false,
            vsync: true,
            max_fps: 0,
            render_interpolation: true,
            msaa_samples: 1,
            supported_msaa_mask: 0b111,
            render_debug_view: RenderDebugView::Off,
            cabin_auto_reload: false,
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
    /// Toggles `dev_menu` visibility (does NOT auto-pause simulation, matching `dev_menu.cpp`).
    pub fn toggle(&mut self) {
        self.open = !self.open;
        self.dragging_window = false;
        self.active_slider = None;
        self.active_edit_id = 0;
        self.pointer_down = false;
    }

    /// Resets world-only transient flags when unloading a world (`DevMenu_Tick:3056-3063`).
    pub fn on_world_unloaded(&mut self) {
        self.sim_paused = false;
        self.reveal_map = false;
        self.render_debug_view = RenderDebugView::Off;
        self.cabin_auto_reload = false;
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
    pub fn load_ini(&mut self, vfs: &dyn Vfs, options: &mut UiOptions) {
        self.sync_from_openkor(options);
        let Ok(bytes) = vfs.read("dev_menu.ini") else {
            return;
        };
        let text = String::from_utf8_lossy(&bytes);
        let mut section = String::new();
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
                    "mini_hud" => self.mini_hud = val != "0",
                    "world_traffic" => self.world_traffic = val != "0",
                    "world_lights" => self.world_lights = val != "0",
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
    }

    /// Saves strictly `[DEBUG]` debug flags and `[BOOKMARKS]` to `dev_menu.ini` via `Vfs`.
    /// User preferences (`vsync`, `max_fps`, `msaa`, HUD, touch, graphics) live in `openkor.ini`.
    pub fn save_ini(&self, vfs: &dyn Vfs, options: &UiOptions) {
        let mut out = String::new();
        out.push_str("[DEBUG]\r\n");
        out.push_str(&format!("mini_hud={}\r\n", i32::from(self.mini_hud)));
        out.push_str(&format!(
            "world_traffic={}\r\n",
            i32::from(self.world_traffic)
        ));
        out.push_str(&format!(
            "world_lights={}\r\n",
            i32::from(self.world_lights)
        ));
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

    fn bg_flags_action(&self) -> UiAction {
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

    fn clamped_window(&self, cw: f32, ch: f32) -> UiRect {
        let w = self.win_w.clamp(
            620.0_f32.min((cw - 20.0).max(200.0)),
            (cw - 20.0).max(200.0),
        );
        let h = self.win_h.clamp(
            440.0_f32.min((ch - 20.0).max(200.0)),
            (ch - 20.0).max(200.0),
        );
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

    /// Keyboard / gamepad handler matching `dev_menu.cpp:2757-2860`.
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

        // Direct tab keys `1..6` and `Left`/`Right` cycling (`dev_menu.cpp:2851-2860`)
        match key {
            Some(UiKey::Char('1')) => self.tab = DevMenuTab::Vehicles,
            Some(UiKey::Char('2')) => self.tab = DevMenuTab::Player,
            Some(UiKey::Char('3')) => self.tab = DevMenuTab::Environment,
            Some(UiKey::Char('4')) => self.tab = DevMenuTab::Teleport,
            Some(UiKey::Char('5')) => self.tab = DevMenuTab::Debug,
            Some(UiKey::Char('6')) => self.tab = DevMenuTab::Scenarios,
            Some(UiKey::Left) | None
                if pad == Some(GamepadNav::PrevTab) || key == Some(UiKey::Left) =>
            {
                let cur = ALL_TABS
                    .iter()
                    .position(|(t, _)| *t == self.tab)
                    .unwrap_or(0);
                self.tab = ALL_TABS[cur.checked_sub(1).unwrap_or(ALL_TABS.len() - 1)].0;
            }
            Some(UiKey::Right) | Some(UiKey::Tab)
                if matches!(key, Some(UiKey::Right | UiKey::Tab)) =>
            {
                let cur = ALL_TABS
                    .iter()
                    .position(|(t, _)| *t == self.tab)
                    .unwrap_or(0);
                self.tab = ALL_TABS[(cur + 1) % ALL_TABS.len()].0;
            }
            Some(UiKey::Up) => self.handle_wheel(1.0, snap),
            Some(UiKey::Down) => self.handle_wheel(-1.0, snap),
            _ => {
                if pad == Some(GamepadNav::NextTab) {
                    let cur = ALL_TABS
                        .iter()
                        .position(|(t, _)| *t == self.tab)
                        .unwrap_or(0);
                    self.tab = ALL_TABS[(cur + 1) % ALL_TABS.len()].0;
                }
            }
        }
        actions
    }

    pub fn handle_wheel(&mut self, delta_y: f32, snap: &HudSnapshot) {
        if !self.open {
            return;
        }
        let step = 2usize;
        match self.tab {
            DevMenuTab::Vehicles => {
                let veh_cnt = self.filtered_vehicles(snap).len();
                let max_v = veh_cnt.saturating_sub(11);
                let max_t = snap.dev_trailers.len().saturating_sub(11);
                if delta_y > 0.0 {
                    self.veh_scroll = self.veh_scroll.saturating_sub(step);
                    self.tr_scroll = self.tr_scroll.saturating_sub(step);
                } else if delta_y < 0.0 {
                    self.veh_scroll = (self.veh_scroll + step).min(max_v);
                    self.tr_scroll = (self.tr_scroll + step).min(max_t);
                }
            }
            DevMenuTab::Teleport => {
                let max_t = snap.map_towns.len().saturating_sub(16);
                let max_b = self.bookmarks.len().saturating_sub(5);
                if delta_y > 0.0 {
                    self.town_scroll = self.town_scroll.saturating_sub(step);
                    self.bm_scroll = self.bm_scroll.saturating_sub(1);
                } else if delta_y < 0.0 {
                    self.town_scroll = (self.town_scroll + step).min(max_t);
                    self.bm_scroll = (self.bm_scroll + 1).min(max_b);
                }
            }
            DevMenuTab::Scenarios => {
                let max_s = snap.scenario_files.len().saturating_sub(14);
                if delta_y > 0.0 {
                    self.scn_scroll = self.scn_scroll.saturating_sub(step);
                } else if delta_y < 0.0 {
                    self.scn_scroll = (self.scn_scroll + step).min(max_s);
                }
            }
            _ => {}
        }
    }

    pub fn handle_pointer_move(
        &mut self,
        lx: f32,
        ly: f32,
        cw: f32,
        ch: f32,
        options: &mut UiOptions,
    ) -> Vec<UiAction> {
        self.pointer_pos = (lx, ly);
        let mut actions = Vec::new();
        if !self.open {
            return actions;
        }
        if self.dragging_window {
            self.win_x = lx - self.drag_offset.0;
            self.win_y = ly - self.drag_offset.1;
            return actions;
        }
        if let Some(sl) = self.active_slider {
            let win = self.clamped_window(cw, ch);
            let cx = win.x + 14.0;
            let cw_in = win.w - 28.0;
            let left_w = (cw_in - 16.0) * 0.5;
            let right_x = cx + left_w + 16.0;
            let right_w = cw_in - left_w - 16.0;
            match sl {
                ActiveSlider::Hour => {
                    let t = ((lx - cx) / left_w.max(1.0)).clamp(0.0, 1.0);
                    let h = f64::from(t) * 23.99;
                    self.locked_hour = h;
                    actions.push(UiAction::SetTimeOfDay { hour: h });
                    if self.freeze_time {
                        actions.push(self.bg_flags_action());
                    }
                }
                ActiveSlider::Weather => {
                    let t = ((lx - right_x) / right_w.max(1.0)).clamp(0.0, 1.0);
                    self.locked_weather = t;
                    actions.push(UiAction::DevSetWeatherIntensity { level: t, zone: -1 });
                    if self.freeze_weather {
                        actions.push(self.bg_flags_action());
                    }
                }
                ActiveSlider::FreeCamSpeed => {
                    let rx = cx + (cw_in - 14.0) * 0.46 + 14.0;
                    let rw = cw_in - (cw_in - 14.0) * 0.46 - 14.0;
                    let t = ((lx - rx) / rw.max(1.0)).clamp(0.0, 1.0);
                    self.free_cam_speed = 5.0 + t * 395.0;
                    actions.push(UiAction::DevSetFreeCamSpeed {
                        speed: self.free_cam_speed,
                    });
                }
                ActiveSlider::HudGap => {
                    let (_, rx, rw) = debug_tab_columns(cx, cw_in);
                    options.top_hud.gap_px = hud_gap_from_slider(lx, rx, rw);
                    self.set_status(format_hud_gap_status(options.top_hud));
                }
                ActiveSlider::HudScale => {
                    let (_, rx, rw) = debug_tab_columns(cx, cw_in);
                    options.top_hud.scale_pct = hud_scale_from_slider(lx, rx, rw);
                    self.set_status(format_hud_scale_status(options.top_hud.scale_pct));
                }
            }
        }
        actions
    }

    pub fn handle_pointer_release(&mut self, options: &mut UiOptions, vfs: &dyn Vfs) {
        let persist_hud = matches!(
            self.active_slider,
            Some(ActiveSlider::HudGap | ActiveSlider::HudScale)
        );
        self.dragging_window = false;
        self.active_slider = None;
        self.pointer_down = false;
        if persist_hud {
            options.save_openkor_ini(vfs);
        }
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
        self.pointer_down = true;
        let mut actions = Vec::new();
        let win = self.clamped_window(cw, ch);
        if !win.contains(lx, ly) {
            self.active_edit_id = 0;
            return actions;
        }

        // Header buttons (`dev_menu.cpp:2684-2696`)
        let btn_y = win.y + 4.0;
        let close_r = UiRect::new(win.x + win.w - 32.0, btn_y, 26.0, 26.0);
        let fcam_r = UiRect::new(close_r.x - 94.0, btn_y, 88.0, 26.0);
        let step_r = UiRect::new(fcam_r.x - 90.0, btn_y, 84.0, 26.0);
        let pause_r = UiRect::new(step_r.x - 122.0, btn_y, 116.0, 26.0);
        if close_r.contains(lx, ly) {
            self.open = false;
            return actions;
        }
        if fcam_r.contains(lx, ly) {
            actions.push(UiAction::ToggleFreeCam);
            self.set_status("Переключена свободная камера (Free Cam)");
            return actions;
        }
        if step_r.contains(lx, ly) {
            self.sim_paused = true;
            actions.push(UiAction::DevToggleSimPause(true));
            actions.push(UiAction::DevStepSimOneFrame);
            self.set_status("Шаг симуляции +1 кадр");
            return actions;
        }
        if pause_r.contains(lx, ly) {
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
        let title_drag = UiRect::new(win.x, win.y, (win.w - 330.0).max(80.0), 34.0);
        if title_drag.contains(lx, ly) {
            self.dragging_window = true;
            self.drag_offset = (lx - win.x, ly - win.y);
            return actions;
        }

        // Tabs bar (`win.y + 40`, `h = 28`)
        let tab_y = win.y + 40.0;
        let tab_w = (win.w - 44.0) / 6.0;
        for (i, &(tab, _)) in ALL_TABS.iter().enumerate() {
            let tr = UiRect::new(win.x + 12.0 + i as f32 * (tab_w + 4.0), tab_y, tab_w, 28.0);
            if tr.contains(lx, ly) {
                self.tab = tab;
                self.active_edit_id = 0;
                return actions;
            }
        }

        let content = UiRect::new(
            win.x + 14.0,
            tab_y + 38.0,
            win.w - 28.0,
            win.h - (tab_y + 38.0 - win.y) - 32.0,
        );
        let pos = (lx, ly);

        self.active_edit_id = 0;
        match self.tab {
            DevMenuTab::Vehicles => {
                self.click_tab_vehicles(pos, content, snap, &mut actions);
            }
            DevMenuTab::Player => {
                self.click_tab_player(pos, content, &mut actions);
            }
            DevMenuTab::Environment => {
                self.click_tab_environment(pos, content, snap, &mut actions);
            }
            DevMenuTab::Teleport => {
                self.click_tab_teleport(pos, content, snap, options, vfs, &mut actions);
            }
            DevMenuTab::Debug => {
                self.click_tab_debug(pos, content, options, vfs, &mut actions);
            }
            DevMenuTab::Scenarios => {
                self.click_tab_scenarios(pos, content, snap, &mut actions);
            }
        }
        actions
    }

    fn filtered_vehicles<'a>(&self, snap: &'a HudSnapshot) -> Vec<&'a DevCatalogRow> {
        snap.dev_vehicles
            .iter()
            .filter(|v| self.veh_cat_filter < 0 || v.category == self.veh_cat_filter)
            .collect()
    }

    fn click_tab_vehicles(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
        actions: &mut Vec<UiAction>,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            h: ch_in,
        } = content;
        let left_w = (cw_in - 16.0) * 0.54;
        let right_x = cx + left_w + 16.0;
        let right_w = cw_in - left_w - 16.0;

        // 4 category filter buttons
        let f_w = (left_w - 12.0) / 4.0;
        for (i, cat) in [-1, 0, 1, 2].into_iter().enumerate() {
            let r = UiRect::new(cx + i as f32 * (f_w + 4.0), cy + 20.0, f_w, 24.0);
            if r.contains(lx, ly) {
                self.veh_cat_filter = cat;
                self.veh_selected = 0;
                self.veh_scroll = 0;
                self.veh_skin = 0;
                return;
            }
        }

        let list_y = cy + 50.0;
        let list_h = (ch_in - 120.0).max(120.0);
        let vis_rows = (list_h / 24.0).floor().max(1.0) as usize;
        let vehs = self.filtered_vehicles(snap);

        let vlist_r = UiRect::new(cx, list_y, left_w, list_h);
        if vlist_r.contains(lx, ly) {
            let row = ((ly - list_y) / 24.0) as usize + self.veh_scroll;
            if row < vehs.len() {
                self.veh_selected = row;
                self.veh_skin = 0;
            }
            return;
        }

        // Vehicle skin `<` / `>` and Spawn button
        let skin_y = list_y + list_h + 6.0;
        if UiRect::new(cx, skin_y, 32.0, 26.0).contains(lx, ly)
            && let Some(v) = vehs.get(self.veh_selected)
            && !v.skin_subs.is_empty()
        {
            self.veh_skin = (self.veh_skin + v.skin_subs.len() - 1) % v.skin_subs.len();
            return;
        }
        if UiRect::new(cx + left_w - 32.0, skin_y, 32.0, 26.0).contains(lx, ly)
            && let Some(v) = vehs.get(self.veh_selected)
            && !v.skin_subs.is_empty()
        {
            self.veh_skin = (self.veh_skin + 1) % v.skin_subs.len();
            return;
        }
        if UiRect::new(cx, skin_y + 32.0, left_w, 28.0).contains(lx, ly)
            && let Some(v) = vehs.get(self.veh_selected)
        {
            actions.push(UiAction::DevSpawnVehicle {
                veh_idx: v.index,
                skin_slot: self.veh_skin,
            });
            self.set_status(format!("Замена машины: {}", v.display_name));
            return;
        }

        // Trailer list
        let tlist_y = cy + 22.0;
        let tlist_h = (ch_in - 122.0).max(120.0);
        let _ = vis_rows;
        if UiRect::new(right_x, tlist_y, right_w, tlist_h).contains(lx, ly) {
            let row = ((ly - tlist_y) / 24.0) as usize + self.tr_scroll;
            if row < snap.dev_trailers.len() {
                self.tr_selected = row;
                self.tr_skin = 0;
            }
            return;
        }
        let tskin_y = tlist_y + tlist_h + 6.0;
        if UiRect::new(right_x, tskin_y, 32.0, 26.0).contains(lx, ly)
            && let Some(tr) = snap.dev_trailers.get(self.tr_selected)
            && !tr.skin_subs.is_empty()
        {
            self.tr_skin = (self.tr_skin + tr.skin_subs.len() - 1) % tr.skin_subs.len();
            return;
        }
        if UiRect::new(right_x + right_w - 32.0, tskin_y, 32.0, 26.0).contains(lx, ly)
            && let Some(tr) = snap.dev_trailers.get(self.tr_selected)
            && !tr.skin_subs.is_empty()
        {
            self.tr_skin = (self.tr_skin + 1) % tr.skin_subs.len();
            return;
        }
        if UiRect::new(right_x, tskin_y + 32.0, right_w, 28.0).contains(lx, ly)
            && let Some(tr) = snap.dev_trailers.get(self.tr_selected)
        {
            actions.push(UiAction::DevAttachTrailer {
                tr_idx: tr.index,
                skin_slot: self.tr_skin,
            });
            self.set_status(format!("Прицеплен полуприцеп: {}", tr.display_name));
            return;
        }
        if UiRect::new(right_x, tskin_y + 64.0, right_w, 28.0).contains(lx, ly) {
            actions.push(UiAction::DevDetachTrailer);
            self.set_status("Полуприцеп отцеплен");
        }
    }

    fn click_tab_player(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        actions: &mut Vec<UiAction>,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            ..
        } = content;
        let col_w = (cw_in - 18.0) * 0.5;
        let rx = cx + col_w + 18.0;

        // 6 instant action buttons (left column)
        for i in 0..6usize {
            let r = UiRect::new(cx, cy + 22.0 + i as f32 * 32.0, col_w, 27.0);
            if r.contains(lx, ly) {
                match i {
                    0 => {
                        actions.push(UiAction::ServiceRepair { free: true });
                        self.set_status("Выполнен полный ремонт");
                    }
                    1 => {
                        actions.push(UiAction::ServiceRefuel { free: true });
                        self.set_status("Бак заправлен полностью");
                    }
                    2 => {
                        actions.push(UiAction::DevPlaceOnRoad);
                        self.set_status("Машина возвращена на дорогу");
                    }
                    3 => {
                        actions.push(UiAction::DevInstallAllUpgrades);
                        self.set_status("Установлены все апгрейды СТО");
                    }
                    4 => {
                        actions.push(UiAction::DevGrantLicenses { count: 5 });
                        self.set_status("Выдано +5 лицензий на найм");
                    }
                    _ => {
                        actions.push(UiAction::ClearPoliceLaw);
                        self.set_status("Погоня и штрафы сброшены");
                    }
                }
                return;
            }
        }

        // Money block
        let my = cy + 244.0;
        let mb_w = (col_w - 8.0) / 3.0;
        for (i, amt) in [10_000, 100_000, 1_000_000].into_iter().enumerate() {
            let r = UiRect::new(cx + i as f32 * (mb_w + 4.0), my, mb_w, 26.0);
            if r.contains(lx, ly) {
                actions.push(UiAction::GrantMoneyCheat { amount: amt });
                self.set_status(format!("Начислено +${amt}"));
                return;
            }
        }
        let edit_r = UiRect::new(cx, my + 32.0, col_w - 118.0, 26.0);
        if edit_r.contains(lx, ly) {
            self.active_edit_id = 201;
            return;
        }
        let set_r = UiRect::new(cx + col_w - 112.0, my + 32.0, 112.0, 26.0);
        if set_r.contains(lx, ly)
            && let Ok(val) = self.money_buf.trim().parse::<i32>()
        {
            actions.push(UiAction::DevSetMoney { amount: val.max(0) });
            self.set_status(format!("Баланс установлен: ${}", val.max(0)));
            return;
        }

        // Right column: 4 persistent checkboxes
        for i in 0..4usize {
            let r = UiRect::new(rx, cy + 22.0 + i as f32 * 28.0, col_w, 24.0);
            if r.contains(lx, ly) {
                match i {
                    0 => self.god_mode = !self.god_mode,
                    1 => self.inf_fuel = !self.inf_fuel,
                    2 => self.ignore_police = !self.ignore_police,
                    _ => self.reveal_map = !self.reveal_map,
                }
                actions.push(self.bg_flags_action());
                return;
            }
        }

        // Road hazards (`+25 м`)
        let hy = cy + 166.0;
        let hw = (col_w - 8.0) * 0.5;
        if UiRect::new(rx, hy, hw, 28.0).contains(lx, ly) {
            self.ignore_police = false;
            actions.push(self.bg_flags_action());
            actions.push(UiAction::DevSpawnHazard { kind: 2, count: 1 });
            self.open = false;
            self.set_status("Шипы установлены (+25 м)");
            return;
        }
        if UiRect::new(rx + hw + 8.0, hy, hw, 28.0).contains(lx, ly) {
            self.ignore_police = false;
            actions.push(self.bg_flags_action());
            actions.push(UiAction::DevSpawnHazard { kind: 1, count: 3 });
            self.open = false;
            self.set_status("Мины (3 шт) установлены (+25 м)");
        }
    }

    fn click_tab_environment(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
        actions: &mut Vec<UiAction>,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            ..
        } = content;
        let left_w = (cw_in - 16.0) * 0.5;
        let rx = cx + left_w + 16.0;
        let right_w = cw_in - left_w - 16.0;

        // Hour slider
        let hr_r = UiRect::new(cx, cy + 40.0, left_w, 18.0);
        if hr_r.contains(lx, ly) {
            self.active_slider = Some(ActiveSlider::Hour);
            let t = ((lx - hr_r.x) / hr_r.w.max(1.0)).clamp(0.0, 1.0);
            let h = f64::from(t) * 23.99;
            self.locked_hour = h;
            actions.push(UiAction::SetTimeOfDay { hour: h });
            if self.freeze_time {
                actions.push(self.bg_flags_action());
            }
            return;
        }
        // 4 time presets
        let pw = (left_w - 8.0) * 0.5;
        for (i, hour) in [6.0, 12.0, 19.5, 0.0].into_iter().enumerate() {
            let r = UiRect::new(
                cx + (i % 2) as f32 * (pw + 8.0),
                cy + 68.0 + (i / 2) as f32 * 32.0,
                pw,
                26.0,
            );
            if r.contains(lx, ly) {
                self.locked_hour = hour;
                actions.push(UiAction::SetTimeOfDay { hour });
                if self.freeze_time {
                    actions.push(self.bg_flags_action());
                }
                self.set_status(format!("Время суток: {hour:04.1} ч"));
                return;
            }
        }
        // Freeze time checkbox
        if UiRect::new(cx, cy + 138.0, left_w, 24.0).contains(lx, ly) {
            self.freeze_time = !self.freeze_time;
            self.locked_hour = snap.hour;
            actions.push(self.bg_flags_action());
            return;
        }
        // 5 time speed multipliers
        let sw = (left_w - 16.0) / 5.0;
        for (i, mult) in [0.5_f32, 1.0, 5.0, 15.0, 60.0].into_iter().enumerate() {
            let r = UiRect::new(cx + i as f32 * (sw + 4.0), cy + 190.0, sw, 26.0);
            if r.contains(lx, ly) {
                self.time_speed_mult = mult;
                actions.push(UiAction::DevSetTimeSpeed { mult });
                self.set_status(format!("Скорость времени: x{mult}"));
                return;
            }
        }

        // Right column: weather intensity slider
        let wr_r = UiRect::new(rx, cy + 40.0, right_w, 18.0);
        if wr_r.contains(lx, ly) {
            self.active_slider = Some(ActiveSlider::Weather);
            let t = ((lx - wr_r.x) / wr_r.w.max(1.0)).clamp(0.0, 1.0);
            self.locked_weather = t;
            actions.push(UiAction::DevSetWeatherIntensity { level: t, zone: -1 });
            if self.freeze_weather {
                actions.push(self.bg_flags_action());
            }
            return;
        }
        // 4 weather presets
        let wpw = (right_w - 8.0) * 0.5;
        let presets = [
            (0.0_f32, 0, "Ясно"),
            (0.72, -1, "Туман"),
            (0.85, 0, "Дождь"),
            (1.0, 0, "Гроза"),
        ];
        for (i, &(lvl, zone, label)) in presets.iter().enumerate() {
            let r = UiRect::new(
                rx + (i % 2) as f32 * (wpw + 8.0),
                cy + 68.0 + (i / 2) as f32 * 32.0,
                wpw,
                26.0,
            );
            if r.contains(lx, ly) {
                self.locked_weather = lvl;
                actions.push(UiAction::DevSetWeatherIntensity { level: lvl, zone });
                if self.freeze_weather {
                    actions.push(self.bg_flags_action());
                }
                self.set_status(format!("Погода: {label}"));
                return;
            }
        }
        // Freeze weather checkbox
        if UiRect::new(rx, cy + 138.0, right_w, 24.0).contains(lx, ly) {
            self.freeze_weather = !self.freeze_weather;
            self.locked_weather = (snap.weather_intensity_pct * 0.01).clamp(0.0, 1.0);
            actions.push(self.bg_flags_action());
            return;
        }
        // 8 WEATHER1..8 zone palette buttons (2×4 grid)
        let zw = (right_w - 8.0) * 0.5;
        for (z, &zone_name) in WEATHER_ZONES.iter().enumerate() {
            let r = UiRect::new(
                rx + (z % 2) as f32 * (zw + 8.0),
                cy + 190.0 + (z / 2) as f32 * 30.0,
                zw,
                25.0,
            );
            if r.contains(lx, ly) {
                actions.push(UiAction::DevSetWeatherZone { zone: z as i32 });
                self.set_status(format!("Зона погоды: {zone_name}"));
                return;
            }
        }
    }

    fn click_tab_teleport(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
        options: &UiOptions,
        vfs: &dyn Vfs,
        actions: &mut Vec<UiAction>,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            h: ch_in,
        } = content;
        let left_w = (cw_in - 14.0) * 0.46;
        let rx = cx + left_w + 14.0;
        let rw = cw_in - left_w - 14.0;

        // Left: Town list
        let tlist = UiRect::new(cx, cy + 22.0, left_w, (ch_in - 26.0).max(120.0));
        if tlist.contains(lx, ly) {
            let row = ((ly - tlist.y) / 24.0) as usize + self.town_scroll;
            if let Some(t) = snap.map_towns.get(row) {
                actions.push(UiAction::TeleportTown {
                    town_index: t.index,
                });
                self.set_status(format!("Телепорт -> {}", t.name));
            }
            return;
        }

        // Right top: Free Cam checkbox, speed slider, teleport truck to cam
        if UiRect::new(rx, cy + 20.0, rw, 24.0).contains(lx, ly) {
            actions.push(UiAction::ToggleFreeCam);
            return;
        }
        let spd_r = UiRect::new(rx, cy + 68.0, rw, 16.0);
        if spd_r.contains(lx, ly) {
            self.active_slider = Some(ActiveSlider::FreeCamSpeed);
            let t = ((lx - spd_r.x) / spd_r.w.max(1.0)).clamp(0.0, 1.0);
            self.free_cam_speed = 5.0 + t * 395.0;
            actions.push(UiAction::DevSetFreeCamSpeed {
                speed: self.free_cam_speed,
            });
            return;
        }
        if UiRect::new(rx, cy + 92.0, rw, 26.0).contains(lx, ly) {
            actions.push(UiAction::DevTeleportToFreeCam);
            self.set_status("Грузовик перенесён к свободной камере");
            return;
        }

        // Right middle: XYZ editboxes & buttons
        let xyzy = cy + 146.0;
        let ew = (rw - 12.0) / 3.0;
        for i in 0..3usize {
            let r = UiRect::new(rx + i as f32 * (ew + 6.0), xyzy, ew, 24.0);
            if r.contains(lx, ly) {
                self.active_edit_id = 410 + i as u32;
                return;
            }
        }
        let bw = (rw - 8.0) * 0.5;
        if UiRect::new(rx, xyzy + 30.0, bw, 26.0).contains(lx, ly) {
            self.xyz_buf[0] = format!("{:.1}", snap.player_pos[0]);
            self.xyz_buf[1] = format!("{:.1}", snap.player_pos[1]);
            self.xyz_buf[2] = format!("{:.1}", snap.player_pos[2]);
            self.set_status("Координаты XYZ взяты с позиции игрока");
            return;
        }
        if UiRect::new(rx + bw + 8.0, xyzy + 30.0, bw, 26.0).contains(lx, ly) {
            if let (Ok(x), Ok(y), Ok(z)) = (
                self.xyz_buf[0].trim().parse::<f32>(),
                self.xyz_buf[1].trim().parse::<f32>(),
                self.xyz_buf[2].trim().parse::<f32>(),
            ) {
                actions.push(UiAction::DevTeleportXyz { x, y, z });
                self.set_status(format!("Телепорт в ({x:.1}, {y:.1}, {z:.1})"));
            }
            return;
        }

        // Right bottom: Bookmarks (`dev_menu.ini`)
        let bmy = xyzy + 82.0;
        let bm_edit = UiRect::new(rx, bmy, rw - 118.0, 24.0);
        if bm_edit.contains(lx, ly) {
            self.active_edit_id = 413;
            return;
        }
        if UiRect::new(rx + rw - 112.0, bmy, 112.0, 24.0).contains(lx, ly) {
            if self.bookmarks.len() < DM_MAX_BOOKMARKS {
                let name = if self.bm_name_buf.trim().is_empty() {
                    format!("Точка {}", self.bookmarks.len() + 1)
                } else {
                    self.bm_name_buf.trim().to_owned()
                };
                self.bookmarks.push(DevBookmark {
                    name,
                    pos: snap.player_pos,
                });
                self.bm_name_buf = format!("Точка {}", self.bookmarks.len() + 1);
                self.save_ini(vfs, options);
                self.set_status("Закладка сохранена в dev_menu.ini");
            }
            return;
        }

        let blist_y = bmy + 30.0;
        for vis in 0..5usize {
            let idx = self.bm_scroll + vis;
            if idx >= self.bookmarks.len() {
                break;
            }
            let ry = blist_y + vis as f32 * 24.0;
            let go_r = UiRect::new(rx + rw - 82.0, ry, 52.0, 21.0);
            let del_r = UiRect::new(rx + rw - 26.0, ry, 24.0, 21.0);
            if go_r.contains(lx, ly) {
                let p = self.bookmarks[idx].pos;
                let nm = self.bookmarks[idx].name.clone();
                actions.push(UiAction::DevTeleportXyz {
                    x: p[0],
                    y: p[1],
                    z: p[2],
                });
                self.set_status(format!("Телепорт -> {nm}"));
                return;
            }
            if del_r.contains(lx, ly) {
                self.bookmarks.remove(idx);
                self.save_ini(vfs, options);
                self.set_status("Закладка удалена");
                return;
            }
        }
    }

    fn click_tab_debug(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        options: &mut UiOptions,
        vfs: &dyn Vfs,
        actions: &mut Vec<UiAction>,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            ..
        } = content;
        let (left_w, rx, rw) = debug_tab_columns(cx, cw_in);
        for i in 0..4usize {
            let r = UiRect::new(cx, cy + 4.0 + i as f32 * 28.0, left_w, 24.0);
            if r.contains(lx, ly) {
                match i {
                    0 => self.mini_hud = !self.mini_hud,
                    1 => self.world_traffic = !self.world_traffic,
                    2 => self.world_lights = !self.world_lights,
                    _ => {
                        options.wireframe = !options.wireframe;
                        self.ini_wireframe = options.wireframe;
                        actions.push(UiAction::ApplyOptions(options.clone()));
                    }
                }
                self.save_ini(vfs, options);
                return;
            }
        }
        // Right column: VSync, Render Interpolation, and FPS Limit preset button.
        let r_vsync = UiRect::new(rx, cy + 4.0, rw, 24.0);
        if r_vsync.contains(lx, ly) {
            options.openkor.vsync = !options.openkor.vsync;
            options.openkor_cli_shadow.vsync = None;
            self.sync_from_openkor(options);
            actions.push(options.pacing_action());
            options.save_openkor_ini(vfs);
            self.set_status(if self.vsync {
                "VSync: ВКЛ"
            } else {
                "VSync: ВЫКЛ (разблокированный FPS)"
            });
            return;
        }
        let r_interp = UiRect::new(rx, cy + 32.0, rw, 24.0);
        if r_interp.contains(lx, ly) {
            options.openkor.render_interpolation = !options.openkor.render_interpolation;
            options.openkor_cli_shadow.render_interpolation = None;
            self.sync_from_openkor(options);
            actions.push(options.pacing_action());
            options.save_openkor_ini(vfs);
            self.set_status(if self.render_interpolation {
                "Интерполяция кадров: ВКЛ"
            } else {
                "Интерполяция кадров: ВЫКЛ (60 Гц lockstep)"
            });
            return;
        }
        let r_fps = UiRect::new(rx, cy + 60.0, rw, 24.0);
        if r_fps.contains(lx, ly) {
            options.openkor.max_fps = step_preset_u32(options.openkor.max_fps, &FPS_CAP_PRESETS, 1);
            options.openkor_cli_shadow.max_fps = None;
            self.sync_from_openkor(options);
            actions.push(options.pacing_action());
            options.save_openkor_ini(vfs);
            let lbl = fps_cap_label(self.max_fps);
            self.set_status(format!("Лимит FPS: {lbl}"));
            return;
        }
        let r_hud_gap = UiRect::new(rx, cy + 104.0, rw, 18.0);
        if r_hud_gap.contains(lx, ly) {
            self.active_slider = Some(ActiveSlider::HudGap);
            options.top_hud.gap_px = hud_gap_from_slider(lx, rx, rw);
            self.set_status(format_hud_gap_status(options.top_hud));
            return;
        }
        let r_hud_scale = UiRect::new(rx, cy + 140.0, rw, 18.0);
        if r_hud_scale.contains(lx, ly) {
            self.active_slider = Some(ActiveSlider::HudScale);
            options.top_hud.scale_pct = hud_scale_from_slider(lx, rx, rw);
            self.set_status(format_hud_scale_status(options.top_hud.scale_pct));
            return;
        }
        let r_debug_view = UiRect::new(rx, cy + 162.0, rw, 24.0);
        if r_debug_view.contains(lx, ly) {
            self.render_debug_view = self.render_debug_view.next();
            actions.push(UiAction::SetRenderDebugView(self.render_debug_view));
            self.set_status(format!(
                "Отладка рендера: {}",
                self.render_debug_view.label()
            ));
            return;
        }
        let (clr_rect, cam_rect) = debug_tab_traffic_cam_rects(cx, cy, left_w);
        if clr_rect.contains(lx, ly) {
            actions.push(UiAction::DevClearNearbyTraffic);
            self.set_status("Ближайший ИИ-трафик сброшен");
            return;
        }
        if cam_rect.contains(lx, ly) {
            actions.push(UiAction::CycleCabinCamera);
            self.set_status("Переключение камеры 3D-кабины...");
            return;
        }
        let (msaa_rect, reload_pbr_rect, auto_cab_rect) = debug_tab_row_rects(cx, cy, left_w);
        if msaa_rect.contains(lx, ly) {
            let mask = options.supported_msaa_mask | 0b001;
            let next = step_supported_msaa(options.openkor.msaa_samples, mask, 1);
            if next == options.openkor.msaa_samples && (mask & 0b110) == 0 {
                self.set_status("MSAA не поддерживается текущим GPU-адаптером");
            } else {
                options.openkor.msaa_samples = next;
                options.openkor.preset = GraphicsPreset::Custom;
                options.openkor_cli_shadow.msaa_samples = None;
                options.openkor_cli_shadow.preset = None;
                self.sync_from_openkor(options);
                actions.push(UiAction::SetMsaaSamples(next));
                options.save_openkor_ini(vfs);
                self.set_status(format!("MSAA: {}", msaa_label(next)));
            }
            return;
        }
        if reload_pbr_rect.contains(lx, ly) {
            actions.push(UiAction::DevReloadMaterials);
            self.set_status("Перезагрузка PBR и 3D-кабины...");
            return;
        }
        if auto_cab_rect.contains(lx, ly) {
            self.cabin_auto_reload = !self.cabin_auto_reload;
            actions.push(UiAction::SetDevCabinAutoReload(self.cabin_auto_reload));
            self.set_status(if self.cabin_auto_reload {
                "Авто-перезагрузка 3D-кабины (0.5с): ВКЛ"
            } else {
                "Авто-перезагрузка 3D-кабины: ВЫКЛ"
            });
        }
    }

    fn click_tab_scenarios(
        &mut self,
        (lx, ly): (f32, f32),
        content: UiRect,
        snap: &HudSnapshot,
        actions: &mut Vec<UiAction>,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            h: ch_in,
        } = content;
        let left_w = (cw_in - 16.0) * 0.48;
        let rx = cx + left_w + 16.0;
        let rw = cw_in - left_w - 16.0;

        let slist = UiRect::new(cx, cy + 22.0, left_w, (ch_in - 28.0).max(120.0));
        if slist.contains(lx, ly) {
            let row = ((ly - slist.y) / 24.0) as usize + self.scn_scroll;
            if row < snap.scenario_files.len() {
                self.scn_selected = row;
                self.scn_path_buf = snap.scenario_files[row].clone();
            }
            return;
        }

        if UiRect::new(rx, cy + 22.0, rw, 28.0).contains(lx, ly)
            && let Some(scn) = snap.scenario_files.get(self.scn_selected)
        {
            actions.push(UiAction::DevRunScenarioFile { path: scn.clone() });
            self.open = false;
            self.set_status(format!("Запущен сценарий: {scn}"));
            return;
        }
        if UiRect::new(rx, cy + 56.0, rw, 28.0).contains(lx, ly) {
            actions.push(UiAction::DevStopScenario);
            self.set_status("Сценарий остановлен");
            return;
        }
        let path_r = UiRect::new(rx, cy + 114.0, rw - 98.0, 26.0);
        if path_r.contains(lx, ly) {
            self.active_edit_id = 601;
            return;
        }
        if UiRect::new(rx + rw - 92.0, cy + 114.0, 92.0, 26.0).contains(lx, ly) {
            let path = self.scn_path_buf.trim().to_owned();
            if !path.is_empty() {
                actions.push(UiAction::DevRunScenarioFile { path: path.clone() });
                self.open = false;
                self.set_status(format!("Запущен сценарий: {path}"));
            }
        }
    }

    /// Draws persistent background overlays (Mini-HUD, 3D AI Traffic labels, 3D Light labels,
    /// Scenario Runner banner) even when the main `dev_menu` window is closed (`dev_menu.cpp:1612-1803`).
    pub fn draw_persistent_overlays(&self, dl: &mut UiDrawList, snap: &HudSnapshot) {
        let (cw, _ch) = dl.canvas.size();
        if self.world_traffic {
            for lbl in &snap.dev_traffic_labels {
                let w =
                    (lbl.line1.chars().count().max(lbl.line2.chars().count()) as f32) * 8.0 + 10.0;
                let r = UiRect::new(lbl.x - w * 0.5, lbl.y - 34.0, w, 34.0);
                dl.panel(r, UiColor::rgba(14, 18, 24, 190), lbl.color);
                dl.text(
                    UiFontId::Mono8x16,
                    r.x + 4.0,
                    r.y + 1.0,
                    1.0,
                    lbl.color,
                    TextAlign::Left,
                    &lbl.line1,
                );
                dl.text(
                    UiFontId::Mono8x16,
                    r.x + 4.0,
                    r.y + 17.0,
                    1.0,
                    UiColor::rgba(220, 228, 240, 255),
                    TextAlign::Left,
                    &lbl.line2,
                );
            }
        }
        if self.world_lights {
            for lbl in &snap.dev_light_labels {
                dl.rect(
                    UiRect::new(lbl.x - 3.0, lbl.y - 3.0, 6.0, 6.0),
                    UiColor::RETAIL_YELLOW,
                );
                if !lbl.dot_only {
                    dl.text(
                        UiFontId::Mono8x16,
                        lbl.x + 6.0,
                        lbl.y - 8.0,
                        1.0,
                        UiColor::RETAIL_YELLOW,
                        TextAlign::Left,
                        &lbl.line1,
                    );
                }
            }
        }
        if self.mini_hud {
            let r = UiRect::new(12.0, 12.0, 444.0, 58.0);
            dl.panel(
                r,
                UiColor::rgba(14, 18, 24, 200),
                UiColor::rgba(75, 120, 175, 210),
            );
            let mode_tag = if self.sim_paused {
                " [ПАУЗА]"
            } else if snap.free_cam_active {
                " [FREECAM]"
            } else {
                ""
            };
            let hh = (snap.hour.rem_euclid(24.0)) as i32;
            let mm = ((snap.hour.fract().abs()) * 60.0) as i32;
            let l1 = format!(
                "FPS:{:3.0} | {:3.0} км/ч | {}{mode_tag}",
                snap.fps, snap.speed_kmh, snap.current_module_room
            );
            let l2 = format!(
                "XYZ:({:.0},{:.0},{:.0}) | {:02}:{:02} | Осад:{:3.0}% (W{})",
                snap.player_pos[0],
                snap.player_pos[1],
                snap.player_pos[2],
                hh,
                mm,
                snap.weather_intensity_pct,
                snap.weather_zone + 1
            );
            let l3 = format!(
                "3D Draws: {} (lit:{}) | Lights: {}",
                snap.draw_calls_3d, snap.lit_draw_calls_3d, snap.active_lights_count
            );
            dl.text(
                UiFontId::Mono8x16,
                r.x + 6.0,
                r.y + 4.0,
                1.0,
                UiColor::rgba(235, 244, 255, 255),
                TextAlign::Left,
                l1,
            );
            dl.text(
                UiFontId::Mono8x16,
                r.x + 6.0,
                r.y + 21.0,
                1.0,
                UiColor::rgba(195, 218, 242, 255),
                TextAlign::Left,
                l2,
            );
            dl.text(
                UiFontId::Mono8x16,
                r.x + 6.0,
                r.y + 38.0,
                1.0,
                UiColor::rgba(165, 200, 230, 255),
                TextAlign::Left,
                l3,
            );
        }
        if let Some(scn) = &snap.dev_scenario_banner
            && scn.running
        {
            let r = UiRect::new((cw - 472.0).max(12.0), 12.0, 460.0, 44.0);
            dl.panel(
                r,
                UiColor::rgba(16, 22, 32, 220),
                UiColor::rgba(90, 170, 245, 235),
            );
            dl.text(
                UiFontId::Mono8x16,
                r.x + 8.0,
                r.y + 4.0,
                1.0,
                UiColor::rgba(130, 235, 165, 255),
                TextAlign::Left,
                format!(
                    "СЦЕНАРИЙ [{} / {}]  (F11 — управление)",
                    scn.current_step, scn.total_steps
                ),
            );
            dl.text(
                UiFontId::Mono8x16,
                r.x + 8.0,
                r.y + 22.0,
                1.0,
                UiColor::rgba(230, 238, 248, 255),
                TextAlign::Left,
                &scn.status_line,
            );
        }
    }

    /// Emits the complete 1:1 `dev_menu` window when `self.open == true`.
    pub fn draw(&self, dl: &mut UiDrawList, snap: &HudSnapshot, options: &UiOptions) {
        self.draw_persistent_overlays(dl, snap);
        if !self.open {
            return;
        }
        let (cw, ch) = dl.canvas.size();
        let win = self.clamped_window(cw, ch);
        let (px, py) = self.pointer_pos;
        let caret_on = self.blink_ms < 400.0;

        // Window backdrop, header, border (`dev_menu.cpp:2651-2733`)
        dl.panel(
            win,
            UiColor::rgba(22, 26, 34, 242),
            UiColor::rgba(88, 138, 198, 245),
        );
        dl.rect(
            UiRect::new(win.x + 1.0, win.y + 1.0, win.w - 2.0, 33.0),
            UiColor::rgba(32, 42, 58, 250),
        );
        dl.text(
            UiFontId::Mono8x16,
            win.x + 12.0,
            win.y + 9.0,
            1.0,
            UiColor::rgba(235, 244, 255, 255),
            TextAlign::Left,
            "OPENKOR DEV MENU  [F11 / ~]",
        );

        // Header buttons
        let btn_y = win.y + 4.0;
        let close_r = UiRect::new(win.x + win.w - 32.0, btn_y, 26.0, 26.0);
        let fcam_r = UiRect::new(close_r.x - 94.0, btn_y, 88.0, 26.0);
        let step_r = UiRect::new(fcam_r.x - 90.0, btn_y, 84.0, 26.0);
        let pause_r = UiRect::new(step_r.x - 122.0, btn_y, 116.0, 26.0);
        dm_button(
            dl,
            pause_r,
            if self.sim_paused {
                "> Пуск сим."
            } else {
                "|| Пауза сим."
            },
            self.sim_paused,
            pause_r.contains(px, py),
        );
        dm_button(dl, step_r, "+1 кадр", false, step_r.contains(px, py));
        dm_button(
            dl,
            fcam_r,
            "Free Cam",
            snap.free_cam_active,
            fcam_r.contains(px, py),
        );
        dm_button(dl, close_r, "X", false, close_r.contains(px, py));

        // 6 Tabs
        let tab_y = win.y + 40.0;
        let tab_w = (win.w - 44.0) / 6.0;
        for (i, &(tab, label)) in ALL_TABS.iter().enumerate() {
            let tr = UiRect::new(win.x + 12.0 + i as f32 * (tab_w + 4.0), tab_y, tab_w, 28.0);
            dm_button(dl, tr, label, tab == self.tab, tr.contains(px, py));
        }

        let cx = win.x + 14.0;
        let cy = tab_y + 38.0;
        let cw_in = win.w - 28.0;
        let ch_in = win.h - (cy - win.y) - 32.0;

        match self.tab {
            DevMenuTab::Vehicles => self.draw_tab_vehicles(dl, cx, cy, cw_in, ch_in, snap),
            DevMenuTab::Player => self.draw_tab_player(dl, cx, cy, cw_in, snap, caret_on),
            DevMenuTab::Environment => self.draw_tab_environment(dl, cx, cy, cw_in, snap),
            DevMenuTab::Teleport => {
                self.draw_tab_teleport(dl, UiRect::new(cx, cy, cw_in, ch_in), snap, caret_on)
            }
            DevMenuTab::Debug => {
                self.draw_tab_debug(dl, UiRect::new(cx, cy, cw_in, ch_in), snap, options)
            }
            DevMenuTab::Scenarios => {
                self.draw_tab_scenarios(dl, UiRect::new(cx, cy, cw_in, ch_in), snap, caret_on)
            }
        }

        // Footer bar
        let foot = UiRect::new(win.x + 1.0, win.y + win.h - 25.0, win.w - 2.0, 24.0);
        dl.rect(foot, UiColor::rgba(16, 20, 26, 245));
        if !self.status_msg.is_empty() {
            dl.text(
                UiFontId::Mono8x16,
                foot.x + 10.0,
                foot.y + 4.0,
                1.0,
                UiColor::rgba(130, 235, 165, 255),
                TextAlign::Left,
                &self.status_msg,
            );
        } else {
            dl.text(
                UiFontId::Mono8x16,
                foot.x + 10.0,
                foot.y + 4.0,
                1.0,
                UiColor::rgba(145, 158, 178, 255),
                TextAlign::Left,
                "Подсказка: 1..6 — вкладки, колесо мыши — прокрутка, Esc/F11/~ — закрыть",
            );
        }
    }

    fn draw_tab_vehicles(
        &self,
        dl: &mut UiDrawList,
        cx: f32,
        cy: f32,
        cw_in: f32,
        ch_in: f32,
        snap: &HudSnapshot,
    ) {
        let (px, py) = self.pointer_pos;
        let left_w = (cw_in - 16.0) * 0.54;
        let right_x = cx + left_w + 16.0;
        let right_w = cw_in - left_w - 16.0;

        dl.text(
            UiFontId::Mono8x16,
            cx,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Тягачи, грузовики и легковые:",
        );
        let f_w = (left_w - 12.0) / 4.0;
        for (i, (cat, lbl)) in [(-1, "Все"), (0, "Легковые"), (1, "Грузовые"), (2, "Тягачи")]
            .into_iter()
            .enumerate()
        {
            let r = UiRect::new(cx + i as f32 * (f_w + 4.0), cy + 20.0, f_w, 24.0);
            dm_button(dl, r, lbl, self.veh_cat_filter == cat, r.contains(px, py));
        }

        let list_y = cy + 50.0;
        let list_h = (ch_in - 120.0).max(120.0);
        let vis_rows = (list_h / 24.0).floor().max(1.0) as usize;
        let vehs = self.filtered_vehicles(snap);
        dl.panel(
            UiRect::new(cx, list_y, left_w, list_h),
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        for vis in 0..vis_rows {
            let idx = self.veh_scroll + vis;
            let Some(v) = vehs.get(idx) else {
                break;
            };
            let rr = UiRect::new(
                cx + 2.0,
                list_y + vis as f32 * 24.0 + 1.0,
                left_w - 10.0,
                22.0,
            );
            if idx == self.veh_selected {
                dl.rect(rr, UiColor::rgba(45, 105, 170, 235));
            } else if rr.contains(px, py) {
                dl.rect(rr, UiColor::rgba(42, 48, 60, 210));
            }
            let tag = match v.category {
                0 => "[Легк]",
                1 => "[Груз]",
                _ => "[Тяг]",
            };
            dl.text_clipped(
                UiFontId::Mono8x16,
                rr.x + 5.0,
                rr.y + 3.0,
                1.0,
                UiColor::rgba(235, 240, 248, 255),
                TextAlign::Left,
                rr.w - 8.0,
                format!("{tag} {} ({})", v.display_name, v.tech_name),
            );
        }

        let skin_y = list_y + list_h + 6.0;
        let l_r = UiRect::new(cx, skin_y, 32.0, 26.0);
        let r_r = UiRect::new(cx + left_w - 32.0, skin_y, 32.0, 26.0);
        dm_button(dl, l_r, "<", false, l_r.contains(px, py));
        dm_button(dl, r_r, ">", false, r_r.contains(px, py));
        let skin_txt = vehs.get(self.veh_selected).map_or_else(
            || "Скин: 0 / 0".to_owned(),
            |v| {
                let n = v.skin_subs.len().max(1);
                let sub = v.skin_subs.get(self.veh_skin).copied().unwrap_or(0);
                format!("Скин: {} / {} (sub={sub})", (self.veh_skin % n) + 1, n)
            },
        );
        dl.text(
            UiFontId::Mono8x16,
            cx + left_w * 0.5,
            skin_y + 5.0,
            1.0,
            UiColor::rgba(215, 224, 238, 255),
            TextAlign::Center,
            skin_txt,
        );
        let spawn_r = UiRect::new(cx, skin_y + 32.0, left_w, 28.0);
        dm_button(
            dl,
            spawn_r,
            "Заменить машину игрока (на месте)",
            false,
            spawn_r.contains(px, py),
        );

        // Right column: Semi-trailers
        dl.text(
            UiFontId::Mono8x16,
            right_x,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Полуприцепы (SEMI-TRAILERS):",
        );
        let tlist_y = cy + 22.0;
        let tlist_h = (ch_in - 122.0).max(120.0);
        let tvis = (tlist_h / 24.0).floor().max(1.0) as usize;
        dl.panel(
            UiRect::new(right_x, tlist_y, right_w, tlist_h),
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        for vis in 0..tvis {
            let idx = self.tr_scroll + vis;
            let Some(tr) = snap.dev_trailers.get(idx) else {
                break;
            };
            let rr = UiRect::new(
                right_x + 2.0,
                tlist_y + vis as f32 * 24.0 + 1.0,
                right_w - 10.0,
                22.0,
            );
            if idx == self.tr_selected {
                dl.rect(rr, UiColor::rgba(45, 105, 170, 235));
            } else if rr.contains(px, py) {
                dl.rect(rr, UiColor::rgba(42, 48, 60, 210));
            }
            dl.text_clipped(
                UiFontId::Mono8x16,
                rr.x + 5.0,
                rr.y + 3.0,
                1.0,
                UiColor::rgba(235, 240, 248, 255),
                TextAlign::Left,
                rr.w - 8.0,
                format!("{} ({})", tr.display_name, tr.tech_name),
            );
        }
        let tskin_y = tlist_y + tlist_h + 6.0;
        let tl_r = UiRect::new(right_x, tskin_y, 32.0, 26.0);
        let tr_r = UiRect::new(right_x + right_w - 32.0, tskin_y, 32.0, 26.0);
        dm_button(dl, tl_r, "<", false, tl_r.contains(px, py));
        dm_button(dl, tr_r, ">", false, tr_r.contains(px, py));
        let tskin_txt = snap.dev_trailers.get(self.tr_selected).map_or_else(
            || "Скин: 0 / 0".to_owned(),
            |tr| {
                let n = tr.skin_subs.len().max(1);
                format!("Скин: {} / {}", (self.tr_skin % n) + 1, n)
            },
        );
        dl.text(
            UiFontId::Mono8x16,
            right_x + right_w * 0.5,
            tskin_y + 5.0,
            1.0,
            UiColor::rgba(215, 224, 238, 255),
            TextAlign::Center,
            tskin_txt,
        );
        let att_r = UiRect::new(right_x, tskin_y + 32.0, right_w, 28.0);
        let det_r = UiRect::new(right_x, tskin_y + 64.0, right_w, 28.0);
        dm_button(
            dl,
            att_r,
            "Прицепить к тягачу",
            false,
            att_r.contains(px, py),
        );
        dm_button(
            dl,
            det_r,
            "Отцепить текущий прицеп",
            false,
            det_r.contains(px, py),
        );
    }

    fn draw_tab_player(
        &self,
        dl: &mut UiDrawList,
        cx: f32,
        cy: f32,
        cw_in: f32,
        snap: &HudSnapshot,
        caret_on: bool,
    ) {
        let (px, py) = self.pointer_pos;
        let col_w = (cw_in - 18.0) * 0.5;
        let rx = cx + col_w + 18.0;

        dl.text(
            UiFontId::Mono8x16,
            cx,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Мгновенные действия:",
        );
        let labels = [
            "Полный ремонт (машина + узлы + груз)",
            "Полная заправка бака",
            "Вернуть на дорогу / поставить на колёса",
            "Установить все апгрейды СТО",
            "Выдать лицензии на найм водителей (+5)",
            "Сбросить погоню полиции/мафии и штрафы",
        ];
        for (i, lbl) in labels.iter().enumerate() {
            let r = UiRect::new(cx, cy + 22.0 + i as f32 * 32.0, col_w, 27.0);
            dm_button(dl, r, lbl, false, r.contains(px, py));
        }

        dl.text(
            UiFontId::Mono8x16,
            cx,
            cy + 222.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            format!("Баланс игрока: ${}", snap.capital),
        );
        let my = cy + 244.0;
        let mb_w = (col_w - 8.0) / 3.0;
        for (i, lbl) in ["+$10 000", "+$100 000", "+$1 000 000"].iter().enumerate() {
            let r = UiRect::new(cx + i as f32 * (mb_w + 4.0), my, mb_w, 26.0);
            dm_button(dl, r, lbl, false, r.contains(px, py));
        }
        let edit_r = UiRect::new(cx, my + 32.0, col_w - 118.0, 26.0);
        dm_editbox(
            dl,
            edit_r,
            &self.money_buf,
            self.active_edit_id == 201,
            edit_r.contains(px, py),
            caret_on,
        );
        let set_r = UiRect::new(cx + col_w - 112.0, my + 32.0, 112.0, 26.0);
        dm_button(dl, set_r, "Установить $", false, set_r.contains(px, py));

        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Постоянные режимы (активны в фоне):",
        );
        let checks = [
            (self.god_mode, "Бессмертие (God Mode: тягач + груз)"),
            (self.inf_fuel, "Бесконечное топливо"),
            (self.ignore_police, "Игнор полиции, вертолёта, мин и мафии"),
            (self.reveal_map, "Открыть всю карту и секретные грузы"),
        ];
        for (i, &(val, lbl)) in checks.iter().enumerate() {
            let r = UiRect::new(rx, cy + 22.0 + i as f32 * 28.0, col_w, 24.0);
            dm_checkbox(dl, r, lbl, val, r.contains(px, py));
        }

        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy + 144.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Дорожные опасности (+25 м впереди):",
        );
        let hy = cy + 166.0;
        let hw = (col_w - 8.0) * 0.5;
        let r_sp = UiRect::new(rx, hy, hw, 28.0);
        let r_mn = UiRect::new(rx + hw + 8.0, hy, hw, 28.0);
        dm_button(dl, r_sp, "Шипы (+25 м)", false, r_sp.contains(px, py));
        dm_button(dl, r_mn, "Мины 3 шт (+25 м)", false, r_mn.contains(px, py));

        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy + 216.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Состояние текущей машины:",
        );
        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy + 238.0,
            1.0,
            UiColor::rgba(220, 228, 240, 255),
            TextAlign::Left,
            format!(
                "Модель: {} (grp={}, id={})",
                snap.vehicle_name, snap.player_grp, snap.player_res_id
            ),
        );
        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy + 258.0,
            1.0,
            UiColor::rgba(220, 228, 240, 255),
            TextAlign::Left,
            format!(
                "Топливо: {:.0} / {:.0} л | Износ: {:.2}",
                snap.fuel_liters, snap.tank_cap, snap.wear_norm
            ),
        );
        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy + 278.0,
            1.0,
            UiColor::rgba(220, 228, 240, 255),
            TextAlign::Left,
            format!(
                "Полуприцеп: {}",
                snap.trailer_name.as_deref().unwrap_or("нет")
            ),
        );
    }

    fn draw_tab_environment(
        &self,
        dl: &mut UiDrawList,
        cx: f32,
        cy: f32,
        cw_in: f32,
        snap: &HudSnapshot,
    ) {
        let (px, py) = self.pointer_pos;
        let left_w = (cw_in - 16.0) * 0.5;
        let rx = cx + left_w + 16.0;
        let right_w = cw_in - left_w - 16.0;

        let hh = snap.hour.rem_euclid(24.0) as i32;
        let mm = (snap.hour.fract().abs() * 60.0) as i32;
        dl.text(
            UiFontId::Mono8x16,
            cx,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            format!("Время суток (сейчас {hh:02}:{mm:02}):"),
        );
        dm_slider(
            dl,
            (cx, cy + 22.0, left_w),
            "Часы (0.0 – 24.0)",
            &format!("{:.2} ч", snap.hour),
            (snap.hour as f32 / 24.0).clamp(0.0, 1.0),
            UiRect::new(cx, cy + 40.0, left_w, 16.0).contains(px, py)
                || self.active_slider == Some(ActiveSlider::Hour),
        );

        let pw = (left_w - 8.0) * 0.5;
        for (i, lbl) in ["Утро 06:00", "День 12:00", "Закат 19:30", "Ночь 00:00"]
            .iter()
            .enumerate()
        {
            let r = UiRect::new(
                cx + (i % 2) as f32 * (pw + 8.0),
                cy + 68.0 + (i / 2) as f32 * 32.0,
                pw,
                26.0,
            );
            dm_button(dl, r, lbl, false, r.contains(px, py));
        }
        let ft_r = UiRect::new(cx, cy + 138.0, left_w, 24.0);
        dm_checkbox(
            dl,
            ft_r,
            "Заморозить ход времени",
            self.freeze_time,
            ft_r.contains(px, py),
        );

        dl.text(
            UiFontId::Mono8x16,
            cx,
            cy + 170.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Скорость течения времени:",
        );
        let sw = (left_w - 16.0) / 5.0;
        for (i, (m, lbl)) in [
            (0.5_f32, "x0.5"),
            (1.0, "x1"),
            (5.0, "x5"),
            (15.0, "x15"),
            (60.0, "x60"),
        ]
        .into_iter()
        .enumerate()
        {
            let r = UiRect::new(cx + i as f32 * (sw + 4.0), cy + 190.0, sw, 26.0);
            dm_button(
                dl,
                r,
                lbl,
                (self.time_speed_mult - m).abs() < 0.05,
                r.contains(px, py),
            );
        }

        // Right column: weather & zones
        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Погода, облачность и осадки:",
        );
        dm_slider(
            dl,
            (rx, cy + 22.0, right_w),
            "Интенсивность непогоды",
            &format!("{:.0}%", snap.weather_intensity_pct),
            (snap.weather_intensity_pct * 0.01).clamp(0.0, 1.0),
            UiRect::new(rx, cy + 40.0, right_w, 16.0).contains(px, py)
                || self.active_slider == Some(ActiveSlider::Weather),
        );
        let wpw = (right_w - 8.0) * 0.5;
        for (i, lbl) in ["Ясно", "Туман", "Дождь", "Гроза"].iter().enumerate() {
            let r = UiRect::new(
                rx + (i % 2) as f32 * (wpw + 8.0),
                cy + 68.0 + (i / 2) as f32 * 32.0,
                wpw,
                26.0,
            );
            dm_button(dl, r, lbl, false, r.contains(px, py));
        }
        let fw_r = UiRect::new(rx, cy + 138.0, right_w, 24.0);
        dm_checkbox(
            dl,
            fw_r,
            "Заморозить погоду",
            self.freeze_weather,
            fw_r.contains(px, py),
        );

        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy + 170.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Палитры зон WEATHER.INI (WEATHER1..8):",
        );
        let zw = (right_w - 8.0) * 0.5;
        for (z, lbl) in WEATHER_ZONES.iter().enumerate() {
            let r = UiRect::new(
                rx + (z % 2) as f32 * (zw + 8.0),
                cy + 190.0 + (z / 2) as f32 * 30.0,
                zw,
                25.0,
            );
            dm_button(
                dl,
                r,
                lbl,
                snap.weather_zone == z as i32,
                r.contains(px, py),
            );
        }
    }

    fn draw_tab_teleport(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
        caret_on: bool,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            h: ch_in,
        } = content;
        let (px, py) = self.pointer_pos;
        let left_w = (cw_in - 14.0) * 0.46;
        let rx = cx + left_w + 14.0;
        let rw = cw_in - left_w - 14.0;

        dl.text(
            UiFontId::Mono8x16,
            cx,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Города и базы (клик — телепорт):",
        );
        let tlist = UiRect::new(cx, cy + 22.0, left_w, (ch_in - 26.0).max(120.0));
        dl.panel(
            tlist,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        let vis_rows = (tlist.h / 24.0).floor().max(1.0) as usize;
        for vis in 0..vis_rows {
            let idx = self.town_scroll + vis;
            let Some(t) = snap.map_towns.get(idx) else {
                break;
            };
            let rr = UiRect::new(
                tlist.x + 2.0,
                tlist.y + vis as f32 * 24.0 + 1.0,
                tlist.w - 8.0,
                22.0,
            );
            if rr.contains(px, py) {
                dl.rect(rr, UiColor::rgba(45, 95, 155, 225));
            }
            dl.text_clipped(
                UiFontId::Mono8x16,
                rr.x + 5.0,
                rr.y + 3.0,
                1.0,
                UiColor::rgba(235, 240, 248, 255),
                TextAlign::Left,
                rr.w - 8.0,
                format!("{} ({:.0}, {:.0})", t.name, t.x, t.y),
            );
        }

        // Right top: Free Cam
        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Свободная камера (Free Cam):",
        );
        let fc_r = UiRect::new(rx, cy + 20.0, rw, 24.0);
        dm_checkbox(
            dl,
            fc_r,
            "Включить Free Cam (WASD + QE + ПКМ)",
            snap.free_cam_active,
            fc_r.contains(px, py),
        );
        dm_slider(
            dl,
            (rx, cy + 48.0, rw),
            "Скорость полёта камеры",
            &format!("{:.0} м/с", self.free_cam_speed),
            ((self.free_cam_speed - 5.0) / 395.0).clamp(0.0, 1.0),
            UiRect::new(rx, cy + 68.0, rw, 16.0).contains(px, py)
                || self.active_slider == Some(ActiveSlider::FreeCamSpeed),
        );
        let tpcam_r = UiRect::new(rx, cy + 92.0, rw, 26.0);
        dm_button(
            dl,
            tpcam_r,
            "Перенести грузовик к свободной камере",
            false,
            tpcam_r.contains(px, py),
        );

        // Right middle: XYZ
        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy + 124.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            format!(
                "Поза: ({:.0}, {:.0}, {:.0}) [{}]",
                snap.player_pos[0],
                snap.player_pos[1],
                snap.player_pos[2],
                snap.current_module_room
            ),
        );
        let xyzy = cy + 146.0;
        let ew = (rw - 12.0) / 3.0;
        for i in 0..3usize {
            let r = UiRect::new(rx + i as f32 * (ew + 6.0), xyzy, ew, 24.0);
            dm_editbox(
                dl,
                r,
                &self.xyz_buf[i],
                self.active_edit_id == 410 + i as u32,
                r.contains(px, py),
                caret_on,
            );
        }
        let bw = (rw - 8.0) * 0.5;
        let b1 = UiRect::new(rx, xyzy + 30.0, bw, 26.0);
        let b2 = UiRect::new(rx + bw + 8.0, xyzy + 30.0, bw, 26.0);
        dm_button(dl, b1, "Взять XYZ", false, b1.contains(px, py));
        dm_button(dl, b2, "Телепорт XYZ", false, b2.contains(px, py));

        // Right bottom: Bookmarks
        let bmy = xyzy + 62.0;
        dl.text(
            UiFontId::Mono8x16,
            rx,
            bmy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            format!("Закладки ({}/{DM_MAX_BOOKMARKS}):", self.bookmarks.len()),
        );
        let bm_edit = UiRect::new(rx, bmy + 20.0, rw - 118.0, 24.0);
        let bm_add = UiRect::new(rx + rw - 112.0, bmy + 20.0, 112.0, 24.0);
        dm_editbox(
            dl,
            bm_edit,
            &self.bm_name_buf,
            self.active_edit_id == 413,
            bm_edit.contains(px, py),
            caret_on,
        );
        dm_button(dl, bm_add, "+ В закладки", false, bm_add.contains(px, py));

        let blist_y = bmy + 50.0;
        for vis in 0..5usize {
            let idx = self.bm_scroll + vis;
            let Some(bm) = self.bookmarks.get(idx) else {
                break;
            };
            let ry = blist_y + vis as f32 * 24.0;
            dl.text_clipped(
                UiFontId::Mono8x16,
                rx + 2.0,
                ry + 3.0,
                1.0,
                UiColor::rgba(220, 228, 240, 255),
                TextAlign::Left,
                rw - 88.0,
                format!("{} ({:.0},{:.0})", bm.name, bm.pos[0], bm.pos[1]),
            );
            let go_r = UiRect::new(rx + rw - 82.0, ry, 52.0, 21.0);
            let del_r = UiRect::new(rx + rw - 26.0, ry, 24.0, 21.0);
            dm_button(dl, go_r, "Туда", false, go_r.contains(px, py));
            dm_button(dl, del_r, "X", false, del_r.contains(px, py));
        }
    }

    fn draw_tab_debug(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
        options: &UiOptions,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            h: ch_in,
        } = content;
        let (px, py) = self.pointer_pos;
        let (left_w, rx, rw) = debug_tab_columns(cx, cw_in);
        let checks = [
            (
                self.mini_hud,
                "Мини-HUD (FPS, модуль/комната, XYZ, погода, свет)",
            ),
            (
                self.world_traffic,
                "3D-метки ИИ-трафика (скорость / задний ход / роль)",
            ),
            (
                self.world_lights,
                "3D-метки точечных источников света в мире",
            ),
            (options.wireframe, "Каркасный режим 3D (Wireframe)"),
        ];
        for (i, &(val, lbl)) in checks.iter().enumerate() {
            let r = UiRect::new(cx, cy + 4.0 + i as f32 * 28.0, left_w, 24.0);
            dm_checkbox(dl, r, lbl, val, r.contains(px, py));
        }

        let r_vsync = UiRect::new(rx, cy + 4.0, rw, 24.0);
        dm_checkbox(
            dl,
            r_vsync,
            "VSync (верт. синхр.)",
            self.vsync,
            r_vsync.contains(px, py),
        );
        let r_interp = UiRect::new(rx, cy + 32.0, rw, 24.0);
        dm_checkbox(
            dl,
            r_interp,
            "Интерполяция (FPS > 60)",
            self.render_interpolation,
            r_interp.contains(px, py),
        );
        let r_fps = UiRect::new(rx, cy + 60.0, rw, 24.0);
        let fps_btn_lbl = format!("Лимит FPS: {}", fps_cap_label(self.max_fps));
        dm_button(dl, r_fps, &fps_btn_lbl, false, r_fps.contains(px, py));

        let top_hud = options.top_hud.clamped();
        let gap_val = if top_hud.gap_px == 0 {
            "0 px".to_owned()
        } else if top_hud.gap_px > TOP_HUD_ASYMMETRY_PX {
            format!("{} (выр.{})", top_hud.gap_px, top_hud.cutout_clearance_px())
        } else {
            format!("{} px", top_hud.gap_px)
        };
        let r_hud_gap = UiRect::new(rx, cy + 104.0, rw, 18.0);
        dm_slider(
            dl,
            (rx, cy + 88.0, rw),
            "Пробел HUD",
            &gap_val,
            top_hud.gap_px as f32 / TOP_HUD_MAX_GAP_PX as f32,
            r_hud_gap.contains(px, py) || self.active_slider == Some(ActiveSlider::HudGap),
        );
        let scale_val = if top_hud.scale_pct == 100 {
            "100% (авто)".to_owned()
        } else {
            format!("{}%", top_hud.scale_pct)
        };
        let r_hud_scale = UiRect::new(rx, cy + 140.0, rw, 18.0);
        dm_slider(
            dl,
            (rx, cy + 124.0, rw),
            "Масштаб HUD",
            &scale_val,
            (top_hud.scale_pct - TOP_HUD_SCALE_PCT_MIN) as f32
                / (TOP_HUD_SCALE_PCT_MAX - TOP_HUD_SCALE_PCT_MIN) as f32,
            r_hud_scale.contains(px, py) || self.active_slider == Some(ActiveSlider::HudScale),
        );
        let r_debug_view = UiRect::new(rx, cy + 162.0, rw, 24.0);
        let dbg_lbl = format!("Отладка рендера: {}", self.render_debug_view.label());
        dm_button(
            dl,
            r_debug_view,
            &dbg_lbl,
            self.render_debug_view != RenderDebugView::Off,
            r_debug_view.contains(px, py),
        );

        let (clr, cam_btn) = debug_tab_traffic_cam_rects(cx, cy, left_w);
        dm_button(
            dl,
            clr,
            "Сбросить ИИ-трафик рядом",
            false,
            clr.contains(px, py),
        );
        dm_button(dl, cam_btn, "Камера Каб", false, cam_btn.contains(px, py));
        let (msaa_rect, reload_pbr_rect, auto_cab_rect) = debug_tab_row_rects(cx, cy, left_w);
        let msaa_btn_lbl = format!("MSAA: {}", msaa_label(self.msaa_samples));
        dm_button(
            dl,
            msaa_rect,
            &msaa_btn_lbl,
            false,
            msaa_rect.contains(px, py),
        );
        dm_button(
            dl,
            reload_pbr_rect,
            "Reload PBR/Каб",
            false,
            reload_pbr_rect.contains(px, py),
        );
        dm_checkbox(
            dl,
            auto_cab_rect,
            "АвтоКаб",
            self.cabin_auto_reload,
            auto_cab_rect.contains(px, py),
        );

        let bottom_gap = 10.0;
        let half_w = ((cw_in - bottom_gap) * 0.5).floor();
        let right_box_x = cx + half_w + bottom_gap;
        let right_box_w = (cw_in - half_w - bottom_gap).max(80.0);
        let box_y = cy + 216.0;
        let box_h = (ch_in - 216.0).max(80.0);
        let left_box = UiRect::new(cx, box_y, half_w, box_h);
        let right_box = UiRect::new(right_box_x, box_y, right_box_w, box_h);

        dl.text_clipped(
            UiFontId::Mono8x16,
            left_box.x,
            cy + 196.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            left_box.w,
            format!(
                "Свет: 3D={} (lit={}) A={}",
                snap.draw_calls_3d, snap.lit_draw_calls_3d, snap.active_lights_count
            ),
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            right_box.x,
            cy + 196.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            right_box.w,
            "Проходы (CPU / GPU мс):",
        );

        dl.panel(
            left_box,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        dl.panel(
            right_box,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );

        let pad_top = 6.0;
        let row_h = 18.0;
        let vis_rows = ((box_h - pad_top * 2.0) / row_h).floor().max(1.0) as usize;

        if snap.dev_light_inspector.is_empty() {
            dl.text_clipped(
                UiFontId::Mono8x16,
                left_box.x + 7.0,
                left_box.y + pad_top,
                1.0,
                UiColor::rgba(155, 168, 185, 255),
                TextAlign::Left,
                left_box.w - 14.0,
                "(Нет активных источников света)",
            );
        } else {
            for (i, l) in snap.dev_light_inspector.iter().take(vis_rows).enumerate() {
                let row = format!(
                    "L#{} [{}] RGB({:.1},{:.1},{:.1}) R:{:.0}",
                    l.slot, l.kind, l.diffuse_rgb[0], l.diffuse_rgb[1], l.diffuse_rgb[2], l.range,
                );
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    left_box.x + 7.0,
                    left_box.y + pad_top + i as f32 * row_h,
                    1.0,
                    UiColor::rgba(225, 232, 244, 255),
                    TextAlign::Left,
                    left_box.w - 14.0,
                    row,
                );
            }
        }

        if snap.pass_timings.is_empty() {
            dl.text_clipped(
                UiFontId::Mono8x16,
                right_box.x + 7.0,
                right_box.y + pad_top,
                1.0,
                UiColor::rgba(155, 168, 185, 255),
                TextAlign::Left,
                right_box.w - 14.0,
                "(Нет замеров проходов)",
            );
        } else {
            for (i, p) in snap.pass_timings.iter().take(vis_rows).enumerate() {
                let row = match p.gpu_ms {
                    Some(g) => format!("{}: {:.2} / {:.2}", p.label, p.cpu_ms, g),
                    None => format!("{}: {:.2} / --", p.label, p.cpu_ms),
                };
                dl.text_clipped(
                    UiFontId::Mono8x16,
                    right_box.x + 7.0,
                    right_box.y + pad_top + i as f32 * row_h,
                    1.0,
                    UiColor::rgba(210, 238, 220, 255),
                    TextAlign::Left,
                    right_box.w - 14.0,
                    row,
                );
            }
        }
    }

    fn draw_tab_scenarios(
        &self,
        dl: &mut UiDrawList,
        content: UiRect,
        snap: &HudSnapshot,
        caret_on: bool,
    ) {
        let UiRect {
            x: cx,
            y: cy,
            w: cw_in,
            h: ch_in,
        } = content;
        let (px, py) = self.pointer_pos;
        let left_w = (cw_in - 16.0) * 0.48;
        let rx = cx + left_w + 16.0;
        let rw = cw_in - left_w - 16.0;

        dl.text(
            UiFontId::Mono8x16,
            cx,
            cy,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Кат-сцены, бенчмарк и сценарии (.scn):",
        );
        let slist = UiRect::new(cx, cy + 22.0, left_w, (ch_in - 28.0).max(120.0));
        dl.panel(
            slist,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        let vis_rows = (slist.h / 24.0).floor().max(1.0) as usize;
        for vis in 0..vis_rows {
            let idx = self.scn_scroll + vis;
            let Some(scn) = snap.scenario_files.get(idx) else {
                break;
            };
            let rr = UiRect::new(
                slist.x + 2.0,
                slist.y + vis as f32 * 24.0 + 1.0,
                slist.w - 8.0,
                22.0,
            );
            if idx == self.scn_selected {
                dl.rect(rr, UiColor::rgba(45, 105, 170, 235));
            } else if rr.contains(px, py) {
                dl.rect(rr, UiColor::rgba(42, 48, 60, 210));
            }
            dl.text_clipped(
                UiFontId::Mono8x16,
                rr.x + 5.0,
                rr.y + 3.0,
                1.0,
                UiColor::rgba(235, 240, 248, 255),
                TextAlign::Left,
                rr.w - 8.0,
                scn,
            );
        }

        let run_r = UiRect::new(rx, cy + 22.0, rw, 28.0);
        let stop_r = UiRect::new(rx, cy + 56.0, rw, 28.0);
        dm_button(
            dl,
            run_r,
            "Запустить выбранный сценарий",
            false,
            run_r.contains(px, py),
        );
        dm_button(
            dl,
            stop_r,
            "Остановить текущий сценарий",
            false,
            stop_r.contains(px, py),
        );

        dl.text(
            UiFontId::Mono8x16,
            rx,
            cy + 94.0,
            1.0,
            UiColor::rgba(180, 215, 250, 255),
            TextAlign::Left,
            "Файл сценария (.scn):",
        );
        let path_r = UiRect::new(rx, cy + 114.0, rw - 98.0, 26.0);
        let go_r = UiRect::new(rx + rw - 92.0, cy + 114.0, 92.0, 26.0);
        dm_editbox(
            dl,
            path_r,
            &self.scn_path_buf,
            self.active_edit_id == 601,
            path_r.contains(px, py),
            caret_on,
        );
        dm_button(dl, go_r, "Запустить", false, go_r.contains(px, py));

        let st_r = UiRect::new(rx, cy + 154.0, rw, 90.0);
        dl.panel(
            st_r,
            UiColor::rgba(18, 21, 28, 240),
            UiColor::rgba(65, 74, 90, 230),
        );
        let (st_hdr, st_line) = match &snap.dev_scenario_banner {
            Some(b) if b.running => (
                format!(
                    "Статус: ВЫПОЛНЯЕТСЯ | Шаг: {} / {}",
                    b.current_step, b.total_steps
                ),
                b.status_line.as_str(),
            ),
            Some(b) if b.error => ("Статус: ОШИБКА".to_owned(), b.status_line.as_str()),
            Some(b) => ("Статус: ГОТОВ".to_owned(), b.status_line.as_str()),
            None => (
                "Статус: ГОТОВ".to_owned(),
                "Выберите кат-сцену или .scn и нажмите Запустить",
            ),
        };
        dl.text(
            UiFontId::Mono8x16,
            st_r.x + 8.0,
            st_r.y + 8.0,
            1.0,
            UiColor::rgba(130, 235, 165, 255),
            TextAlign::Left,
            st_hdr,
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            st_r.x + 8.0,
            st_r.y + 32.0,
            1.0,
            UiColor::rgba(220, 228, 240, 255),
            TextAlign::Left,
            st_r.w - 16.0,
            st_line,
        );
    }
}

fn dm_button(dl: &mut UiDrawList, r: UiRect, label: &str, active: bool, hot: bool) {
    let bg = match (active, hot) {
        (true, true) => UiColor::rgba(58, 128, 198, 245),
        (true, false) => UiColor::rgba(42, 102, 168, 235),
        (false, true) => UiColor::rgba(64, 72, 86, 240),
        (false, false) => UiColor::rgba(40, 45, 54, 230),
    };
    let border = if active {
        UiColor::rgba(110, 185, 255, 255)
    } else if hot {
        UiColor::rgba(130, 145, 170, 255)
    } else {
        UiColor::rgba(75, 84, 100, 220)
    };
    dl.panel(r, bg, border);
    dl.text_clipped(
        UiFontId::Mono8x16,
        r.x + r.w * 0.5,
        r.y + (r.h - 16.0) * 0.5,
        1.0,
        UiColor::rgba(240, 244, 250, 255),
        TextAlign::Center,
        (r.w - 8.0).max(8.0),
        label,
    );
}

fn dm_checkbox(dl: &mut UiDrawList, r: UiRect, label: &str, checked: bool, hot: bool) {
    let box_r = UiRect::new(r.x, r.y + 2.0, 18.0, 18.0);
    let bg = if hot {
        UiColor::rgba(52, 58, 70, 240)
    } else {
        UiColor::rgba(30, 34, 42, 240)
    };
    let border = if checked {
        UiColor::rgba(90, 185, 255, 255)
    } else {
        UiColor::rgba(95, 105, 122, 220)
    };
    dl.panel(box_r, bg, border);
    if checked {
        dl.rect(
            UiRect::new(box_r.x + 4.0, box_r.y + 4.0, 10.0, 10.0),
            UiColor::rgba(75, 195, 120, 255),
        );
    }
    dl.text_clipped(
        UiFontId::Mono8x16,
        r.x + 26.0,
        r.y + 3.0,
        1.0,
        if hot {
            UiColor::WHITE
        } else {
            UiColor::rgba(222, 228, 238, 255)
        },
        TextAlign::Left,
        (r.w - 28.0).max(8.0),
        label,
    );
}

fn dm_slider(
    dl: &mut UiDrawList,
    (x, y, w): (f32, f32, f32),
    label: &str,
    value_str: &str,
    frac: f32,
    hot: bool,
) {
    dl.text(
        UiFontId::Mono8x16,
        x,
        y,
        1.0,
        UiColor::rgba(210, 218, 230, 255),
        TextAlign::Left,
        label,
    );
    dl.text(
        UiFontId::Mono8x16,
        x + w,
        y,
        1.0,
        UiColor::rgba(125, 205, 255, 255),
        TextAlign::Right,
        value_str,
    );
    let tr = UiRect::new(x, y + 18.0, w, 14.0);
    let border = if hot {
        UiColor::rgba(120, 185, 255, 255)
    } else {
        UiColor::rgba(72, 80, 96, 220)
    };
    dl.panel(tr, UiColor::rgba(26, 30, 38, 240), border);
    let fill_w = (tr.w - 2.0) * frac.clamp(0.0, 1.0);
    if fill_w > 0.5 {
        dl.rect(
            UiRect::new(tr.x + 1.0, tr.y + 1.0, fill_w, tr.h - 2.0),
            UiColor::rgba(52, 132, 205, 240),
        );
    }
}

fn dm_editbox(dl: &mut UiDrawList, r: UiRect, text: &str, active: bool, hot: bool, caret_on: bool) {
    let bg = if active {
        UiColor::rgba(20, 26, 36, 250)
    } else {
        UiColor::rgba(28, 32, 40, 235)
    };
    let border = if active {
        UiColor::rgba(95, 185, 255, 255)
    } else if hot {
        UiColor::rgba(120, 130, 150, 235)
    } else {
        UiColor::rgba(70, 78, 92, 220)
    };
    dl.panel(r, bg, border);
    let display = if active && caret_on {
        format!("{text}|")
    } else {
        text.to_owned()
    };
    dl.text_clipped(
        UiFontId::Mono8x16,
        r.x + 6.0,
        r.y + (r.h - 16.0) * 0.5,
        1.0,
        UiColor::rgba(245, 248, 255, 255),
        TextAlign::Left,
        (r.w - 10.0).max(8.0),
        display,
    );
}

fn debug_tab_columns(cx: f32, cw_in: f32) -> (f32, f32, f32) {
    let gap = 12.0;
    let left_w = ((cw_in - gap) * 0.61).floor();
    let rx = cx + left_w + gap;
    let rw = (cw_in - left_w - gap).max(120.0);
    (left_w, rx, rw)
}

fn debug_tab_traffic_cam_rects(cx: f32, cy: f32, left_w: f32) -> (UiRect, UiRect) {
    let gap = 6.0;
    let cam_w = 104.0;
    let clr_w = (left_w - cam_w - gap).max(180.0);
    let y = cy + 124.0;
    (
        UiRect::new(cx, y, clr_w, 28.0),
        UiRect::new(cx + clr_w + gap, y, cam_w, 28.0),
    )
}

fn debug_tab_row_rects(cx: f32, cy: f32, left_w: f32) -> (UiRect, UiRect, UiRect) {
    let gap = 6.0;
    let avail = (left_w - gap * 2.0).max(280.0);
    let msaa_w = (avail * 0.33).floor().clamp(96.0, 116.0);
    let auto_w = (avail * 0.29).floor().clamp(88.0, 101.0);
    let rel_w = (avail - msaa_w - auto_w).clamp(112.0, 124.0);
    let y = cy + 158.0;
    (
        UiRect::new(cx, y, msaa_w, 26.0),
        UiRect::new(cx + msaa_w + gap, y, rel_w, 26.0),
        UiRect::new(cx + msaa_w + gap + rel_w + gap, y, auto_w, 26.0),
    )
}

fn hud_gap_from_slider(lx: f32, rx: f32, rw: f32) -> u32 {
    let t = ((lx - rx) / rw.max(1.0)).clamp(0.0, 1.0);
    (((t * (TOP_HUD_MAX_GAP_PX as f32 / 2.0)).round() as u32) * 2).min(TOP_HUD_MAX_GAP_PX)
}

fn hud_scale_from_slider(lx: f32, rx: f32, rw: f32) -> u32 {
    let t = ((lx - rx) / rw.max(1.0)).clamp(0.0, 1.0);
    let span = TOP_HUD_SCALE_PCT_MAX - TOP_HUD_SCALE_PCT_MIN;
    let step = ((t * (span as f32 / 5.0)).round() as u32) * 5;
    (TOP_HUD_SCALE_PCT_MIN + step).clamp(TOP_HUD_SCALE_PCT_MIN, TOP_HUD_SCALE_PCT_MAX)
}

fn format_hud_gap_status(top_hud: TopHudConfig) -> String {
    let cfg = top_hud.clamped();
    if cfg.gap_px == 0 {
        "Пробел HUD: 0 px (оригинал)".to_owned()
    } else if cfg.gap_px > TOP_HUD_ASYMMETRY_PX {
        format!(
            "Пробел HUD: {} px (вырез до {} px)",
            cfg.gap_px,
            cfg.cutout_clearance_px()
        )
    } else {
        format!("Пробел HUD: {} px (выравнивание)", cfg.gap_px)
    }
}

fn format_hud_scale_status(scale_pct: u32) -> String {
    if scale_pct == 100 {
        "Масштаб HUD: 100% (авто)".to_owned()
    } else {
        format!("Масштаб HUD: {scale_pct}%")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud::MapTownMarker;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn dev_menu_f11_tabs_ini_roundtrip_and_teleport_dispatch() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot {
            map_towns: vec![MapTownMarker {
                index: 3,
                name: "Южный".to_owned(),
                x: 100.0,
                y: 200.0,
                flags: 0,
            }]
            .into(),
            player_pos: [12.5, 34.5, 5.0],
            ..HudSnapshot::default()
        };
        let mut dm = DevMenuState::default();
        let mut opts = UiOptions::default();
        dm.toggle();
        assert!(dm.open);
        assert!(!dm.sim_paused, "Opening dev_menu must not auto-pause sim");

        // Key '4' switches to Teleport tab
        let _ = dm.handle_nav(Some(UiKey::Char('4')), None, &snap, &mut opts);
        assert_eq!(dm.tab, DevMenuTab::Teleport);

        // Click first town -> TeleportTown(3)
        let acts = dm.handle_click(80.0, 145.0, 1280.0, 720.0, &snap, &mut opts, &vfs);
        assert!(acts.contains(&UiAction::TeleportTown { town_index: 3 }));

        // Save bookmark & INI round-trip via Vfs
        dm.mini_hud = true;
        dm.world_traffic = true;
        dm.bookmarks.push(DevBookmark {
            name: "База Южный".to_owned(),
            pos: [10.0, 20.0, 3.0],
        });
        dm.save_ini(&vfs, &opts);

        let mut dm2 = DevMenuState::default();
        let mut opts2 = UiOptions::default();
        dm2.load_ini(&vfs, &mut opts2);
        assert!(dm2.mini_hud && dm2.world_traffic);
        assert_eq!(dm2.bookmarks.len(), 1);
        assert_eq!(dm2.bookmarks[0].name, "База Южный");
    }

    #[test]
    fn dev_menu_tab5_pacing_controls_layout_actions_and_ini_roundtrip() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot::default();
        let mut dm = DevMenuState::default();
        let mut opts = UiOptions::default();
        dm.toggle();
        dm.tab = DevMenuTab::Debug;

        let win = dm.clamped_window(1280.0, 720.0);
        let cx = win.x + 14.0;
        let cy = win.y + 40.0 + 38.0;
        let cw_in = win.w - 28.0;
        let (left_w, rx, rw) = debug_tab_columns(cx, cw_in);
        assert!(
            cx + left_w < rx,
            "left and right Tab 5 columns must not overlap"
        );
        assert!(
            rx + rw <= cx + cw_in + 0.5,
            "right column must fit inside panel"
        );
        assert!(
            cy + 64.0 + 28.0 < cy + 124.0,
            "right column must sit above Clear Traffic"
        );

        // Click VSync checkbox -> off
        let acts = dm.handle_click(rx + 12.0, cy + 12.0, 1280.0, 720.0, &snap, &mut opts, &vfs);
        assert!(!dm.vsync);
        assert_eq!(
            acts,
            vec![UiAction::SetPresentationPacing {
                vsync: false,
                max_fps: 0,
                render_interpolation: true,
            }]
        );

        // Click Render Interpolation checkbox -> off
        let acts = dm.handle_click(rx + 12.0, cy + 40.0, 1280.0, 720.0, &snap, &mut opts, &vfs);
        assert!(!dm.render_interpolation);
        assert_eq!(
            acts,
            vec![UiAction::SetPresentationPacing {
                vsync: false,
                max_fps: 0,
                render_interpolation: false,
            }]
        );

        // Cycle FPS cap button through 0 -> 30 -> 60 -> 90 -> 120 -> 144 -> 240 -> 0
        let expected = [30, 60, 90, 120, 144, 240, 0];
        for cap in expected {
            let acts = dm.handle_click(rx + 20.0, cy + 74.0, 1280.0, 720.0, &snap, &mut opts, &vfs);
            assert_eq!(dm.max_fps, cap);
            assert_eq!(
                acts,
                vec![UiAction::SetPresentationPacing {
                    vsync: false,
                    max_fps: cap,
                    render_interpolation: false,
                }]
            );
        }

        // Leave cap at 144 and verify `openkor.ini` round-trip via `UiController::load_mess`.
        for _ in 0..5 {
            let _ = dm.handle_click(rx + 20.0, cy + 74.0, 1280.0, 720.0, &snap, &mut opts, &vfs);
        }
        assert_eq!(dm.max_fps, 144);
        assert!(vfs.stat(crate::OPENKOR_INI_PATH).is_ok());

        let mut ctrl2 = crate::UiController::default();
        ctrl2.load_mess(&vfs);
        assert!(!ctrl2.dev_menu.vsync);
        assert_eq!(ctrl2.dev_menu.max_fps, 144);
        assert!(!ctrl2.dev_menu.render_interpolation);

        // One-shot CLI override must NOT overwrite `openkor.ini` when toggling unrelated Mini-HUD
        // (and `dev_menu.ini` must stay strictly debug-only).
        ctrl2
            .options
            .openkor_cli_shadow
            .override_vsync(&mut ctrl2.options.openkor, true);
        ctrl2
            .options
            .openkor_cli_shadow
            .override_max_fps(&mut ctrl2.options.openkor, 60);
        ctrl2
            .options
            .openkor_cli_shadow
            .override_render_interpolation(&mut ctrl2.options.openkor, false);
        ctrl2.dev_menu.sync_from_openkor(&ctrl2.options);
        assert_eq!(
            (
                ctrl2.dev_menu.vsync,
                ctrl2.dev_menu.max_fps,
                ctrl2.dev_menu.render_interpolation
            ),
            (true, 60, false)
        );
        ctrl2.dev_menu.tab = DevMenuTab::Debug;
        let _ = ctrl2.dev_menu.handle_click(
            cx + 12.0,
            cy + 12.0,
            1280.0,
            720.0,
            &snap,
            &mut ctrl2.options,
            &vfs,
        );
        assert!(ctrl2.dev_menu.mini_hud);
        let dm_text = String::from_utf8(vfs.read("dev_menu.ini").unwrap()).unwrap();
        assert!(
            !dm_text.contains("vsync="),
            "dev_menu.ini must be debug-only"
        );
        assert!(
            !dm_text.contains("msaa="),
            "dev_menu.ini must be debug-only"
        );

        let mut ctrl3 = crate::UiController::default();
        ctrl3.load_mess(&vfs);
        assert!(
            ctrl3.dev_menu.mini_hud,
            "unrelated Mini-HUD toggle must persist"
        );
        assert!(
            !ctrl3.dev_menu.vsync
                && ctrl3.dev_menu.max_fps == 144
                && !ctrl3.dev_menu.render_interpolation,
            "CLI override must not clobber openkor.ini"
        );
    }

    #[test]
    fn debug_tab_hud_gap_and_scale_sliders_drag_and_roundtrip_ini() {
        let mut dm = DevMenuState {
            open: true,
            tab: DevMenuTab::Debug,
            ..DevMenuState::default()
        };
        let mut opts = UiOptions::default();
        let snap = HudSnapshot::default();
        let vfs = openkor_vfs::MemoryVfs::new();

        let win = dm.clamped_window(1280.0, 720.0);
        let cx = win.x + 14.0;
        let cy = win.y + 78.0;
        let cw_in = win.w - 28.0;
        let (_, rx, rw) = debug_tab_columns(cx, cw_in);

        // Press halfway along `Пробел HUD` slider (0..=400 -> 200 px) and drag to 57% (~228 px).
        let _ = dm.handle_click(
            rx + rw * 0.5,
            cy + 112.0,
            1280.0,
            720.0,
            &snap,
            &mut opts,
            &vfs,
        );
        assert_eq!(opts.top_hud.gap_px, 200);
        let _ = dm.handle_pointer_move(rx + rw * 0.57, cy + 112.0, 1280.0, 720.0, &mut opts);
        assert_eq!(opts.top_hud.gap_px, 228);
        assert_eq!(dm.status_msg, "Пробел HUD: 228 px (вырез до 200 px)");
        dm.handle_pointer_release(&mut opts, &vfs);

        // Press 75% along `Масштаб HUD` slider (50..=250 -> 200%) and release.
        let _ = dm.handle_click(
            rx + rw * 0.75,
            cy + 148.0,
            1280.0,
            720.0,
            &snap,
            &mut opts,
            &vfs,
        );
        assert_eq!(opts.top_hud.scale_pct, 200);
        dm.handle_pointer_release(&mut opts, &vfs);

        // Reload into fresh UiController from `openkor.ini`.
        let mut ctrl2 = crate::UiController::default();
        ctrl2.load_mess(&vfs);
        assert_eq!(ctrl2.options.top_hud.gap_px, 228);
        assert_eq!(ctrl2.options.top_hud.scale_pct, 200);

        // Out-of-range INI values clamp safely.
        vfs.write(
            crate::OPENKOR_INI_PATH,
            b"[HUD]\r\ntop_gap_px=9999\r\nscale_pct=5\r\n",
        )
        .unwrap();
        ctrl2.load_mess(&vfs);
        assert_eq!(ctrl2.options.top_hud.gap_px, TOP_HUD_MAX_GAP_PX);
        assert_eq!(ctrl2.options.top_hud.scale_pct, TOP_HUD_SCALE_PCT_MIN);
    }

    #[test]
    fn on_world_unloaded_clears_transient_sim_paused_and_reveal_map() {
        let mut dm = DevMenuState {
            sim_paused: true,
            reveal_map: true,
            ..DevMenuState::default()
        };
        dm.on_world_unloaded();
        assert!(!dm.sim_paused);
        assert!(!dm.reveal_map);
    }

    #[test]
    fn debug_tab_msaa_cycles_only_supported_presets_isolates_cli_and_avoids_overlap() {
        let mut ctrl = crate::UiController::default();
        ctrl.dev_menu.open = true;
        ctrl.dev_menu.tab = DevMenuTab::Debug;
        let snap = HudSnapshot::default();
        let vfs = openkor_vfs::MemoryVfs::new();

        let win = ctrl.dev_menu.clamped_window(1280.0, 720.0);
        let cx = win.x + 14.0;
        let cy = win.y + 78.0;
        let cw_in = win.w - 28.0;
        let (_left_w, rx, _rw) = debug_tab_columns(cx, cw_in);

        // Verify zero geometric overlap with Clear Traffic, right column, and Light Inspector.
        let clr_rect = UiRect::new(cx, cy + 124.0, 340.0, 28.0);
        let msaa_rect = UiRect::new(cx, cy + 158.0, 340.0, 26.0);
        let light_hdr_y = cy + 196.0;
        assert!(msaa_rect.y > clr_rect.y + clr_rect.h);
        assert!(msaa_rect.x + msaa_rect.w < rx);
        assert!(msaa_rect.y + msaa_rect.h < light_hdr_y);

        // Adapter supports `{1, 4}` (no 2x): clicking cycles `1 -> 4 -> 1` without getting stuck!
        ctrl.sync_msaa_capabilities(0b101, 1);
        let a1 = ctrl.dev_menu.handle_click(
            msaa_rect.x + 10.0,
            msaa_rect.y + 10.0,
            1280.0,
            720.0,
            &snap,
            &mut ctrl.options,
            &vfs,
        );
        assert_eq!(a1, vec![UiAction::SetMsaaSamples(4)]);
        assert_eq!(ctrl.dev_menu.msaa_samples, 4);
        assert_eq!(ctrl.options.openkor.preset, GraphicsPreset::Custom);

        // Verify `openkor.ini` persisted `msaa=4`.
        let mut ctrl_loaded = crate::UiController::default();
        ctrl_loaded.load_mess(&vfs);
        assert_eq!(ctrl_loaded.dev_menu.msaa_samples, 4);

        let a2 = ctrl.dev_menu.handle_click(
            msaa_rect.x + 10.0,
            msaa_rect.y + 10.0,
            1280.0,
            720.0,
            &snap,
            &mut ctrl.options,
            &vfs,
        );
        assert_eq!(a2, vec![UiAction::SetMsaaSamples(1)]);
        assert_eq!(ctrl.dev_menu.msaa_samples, 1);

        // CLI override (`msaa=4`) over persisted `msaa=1` must NOT clobber disk on unrelated toggle.
        ctrl.options
            .openkor_cli_shadow
            .override_msaa(&mut ctrl.options.openkor, 4);
        ctrl.dev_menu.sync_from_openkor(&ctrl.options);
        assert_eq!(ctrl.dev_menu.msaa_samples, 4);
        let _ = ctrl.dev_menu.handle_click(
            cx + 10.0,
            cy + 10.0,
            1280.0,
            720.0,
            &snap,
            &mut ctrl.options,
            &vfs,
        );
        let mut ctrl_check = crate::UiController::default();
        ctrl_check.load_mess(&vfs);
        assert_eq!(
            ctrl_check.dev_menu.msaa_samples, 1,
            "CLI --msaa override must not clobber persisted msaa=1 in openkor.ini"
        );

        // Software 1x-only adapter emits no SetMsaaSamples action and sets an informative toast,
        // without flipping persisted preset or overwriting openkor.ini.
        ctrl.options
            .openkor
            .apply_preset(GraphicsPreset::High, 0b111);
        ctrl.options.openkor_cli_shadow.clear_graphics_shadows();
        ctrl.options.save_openkor_ini(&vfs);
        ctrl.sync_msaa_capabilities(0b001, 1);
        assert_eq!(ctrl.dev_menu.msaa_samples, 1);
        assert_eq!(ctrl.options.openkor.preset, GraphicsPreset::High);
        ctrl.options.save_openkor_ini(&vfs);
        let mut ctrl_after_sw = crate::UiController::default();
        ctrl_after_sw.load_mess(&vfs);
        assert_eq!(ctrl_after_sw.options.openkor.preset, GraphicsPreset::High);
        assert_eq!(ctrl_after_sw.options.openkor.msaa_samples, 4);

        let a_sw = ctrl.dev_menu.handle_click(
            msaa_rect.x + 10.0,
            msaa_rect.y + 10.0,
            1280.0,
            720.0,
            &snap,
            &mut ctrl.options,
            &vfs,
        );
        assert!(a_sw.is_empty());
        assert!(ctrl.dev_menu.status_msg.contains("MSAA"));
    }

    #[test]
    fn touch_hud_settings_roundtrip_and_clamp_in_openkor_ini() {
        let vfs = MemoryVfs::new();
        let mut opts = UiOptions::default();
        opts.touch_hud.steer_mode = crate::TouchSteerMode::Slider;
        opts.touch_hud.safe_inset_px = 48;
        opts.save_openkor_ini(&vfs);

        let mut ctrl2 = crate::UiController::default();
        ctrl2.load_mess(&vfs);
        assert_eq!(
            ctrl2.options.touch_hud.steer_mode,
            crate::TouchSteerMode::Slider
        );
        assert_eq!(ctrl2.options.touch_hud.safe_inset_px, 48);

        // Out-of-range safe inset clamps cleanly to TOUCH_MAX_SAFE_INSET_PX.
        vfs.write(
            crate::OPENKOR_INI_PATH,
            b"[TOUCH]\r\nsteer_mode=buttons\r\nsafe_inset_px=999\r\n",
        )
        .unwrap();
        ctrl2.load_mess(&vfs);
        assert_eq!(
            ctrl2.options.touch_hud.steer_mode,
            crate::TouchSteerMode::Buttons
        );
        assert_eq!(
            ctrl2.options.touch_hud.safe_inset_px,
            crate::TOUCH_MAX_SAFE_INSET_PX
        );
    }

    #[test]
    fn debug_tab_pass_timings_and_light_inspector_layout_fits_min_and_default_sizes() {
        use crate::draw_list::{LogicalCanvas, UiDrawCmd};
        use crate::hud::{DevLightInspectRow, PassTimingEntry};

        let mut snap = HudSnapshot {
            draw_calls_3d: 42,
            lit_draw_calls_3d: 19,
            active_lights_count: 5,
            ..HudSnapshot::default()
        };
        for slot in 0..10 {
            snap.dev_light_inspector.push(DevLightInspectRow {
                slot,
                kind: "DIR",
                diffuse_rgb: [1.0, 0.9, 0.8],
                range: 500.0,
                pos_or_dir: [0.0, 0.0, -1.0],
            });
        }
        snap.pass_timings = vec![
            PassTimingEntry {
                label: "SceneHDR".to_string(),
                cpu_ms: 1.45,
                gpu_ms: Some(0.82),
            },
            PassTimingEntry {
                label: "GlassRefract".to_string(),
                cpu_ms: 0.12,
                gpu_ms: None,
            },
            PassTimingEntry {
                label: "Resolve+UI".to_string(),
                cpu_ms: 0.31,
                gpu_ms: Some(0.19),
            },
            PassTimingEntry {
                label: "ExtraA".to_string(),
                cpu_ms: 0.05,
                gpu_ms: None,
            },
            PassTimingEntry {
                label: "ExtraB".to_string(),
                cpu_ms: 0.07,
                gpu_ms: Some(0.04),
            },
            PassTimingEntry {
                label: "ExtraC".to_string(),
                cpu_ms: 0.08,
                gpu_ms: None,
            },
        ];

        for &(vw, vh, exp_w, exp_h) in &[
            (640.0_f32, 460.0_f32, 620.0_f32, 440.0_f32),
            (1280.0, 720.0, 760.0, 540.0),
            (640.0, 720.0, 620.0, 540.0),
            (1280.0, 460.0, 760.0, 440.0),
        ] {
            let mut dm = DevMenuState {
                open: true,
                tab: DevMenuTab::Debug,
                win_w: exp_w,
                win_h: exp_h,
                ..DevMenuState::default()
            };
            let win = dm.clamped_window(vw, vh);
            assert!(
                (win.w - exp_w).abs() <= 1.0 && (win.h - exp_h).abs() <= 1.0,
                "unexpected clamped window for {vw}x{vh}: {win:?}"
            );

            let mut dl = UiDrawList::new(
                LogicalCanvas::FullViewport {
                    width: vw,
                    height: vh,
                },
                false,
            );
            dm.draw(&mut dl, &snap, &UiOptions::default());

            let cy = win.y + 40.0 + 38.0;
            let footer_y = win.y + win.h - 25.0;
            let box_y = cy + 216.0;

            // Find the two side-by-side bottom panels (`Light Inspector` left, `Pass Timings` right).
            let bottom_panels: Vec<UiRect> = dl
                .commands
                .iter()
                .filter_map(|c| match c {
                    UiDrawCmd::SolidRect { rect, color }
                        if (rect.y - box_y).abs() < 0.5
                            && *color == UiColor::rgba(18, 21, 28, 240) =>
                    {
                        Some(*rect)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                bottom_panels.len(),
                2,
                "expected 2 side-by-side bottom panels at {exp_w}x{exp_h}"
            );
            let (left_box, right_box) = (bottom_panels[0], bottom_panels[1]);
            assert!(left_box.x >= win.x + 13.0);
            assert!(left_box.x + left_box.w + 8.0 <= right_box.x);
            assert!(right_box.x + right_box.w <= win.x + win.w - 13.0);
            assert!(
                left_box.y + left_box.h <= footer_y + 0.5,
                "bottom panels must stay above footer bar at {exp_w}x{exp_h}"
            );
            assert_eq!(left_box.h, right_box.h);

            // Verify GPU & CPU-only formatted rows appear strictly inside right_box and clipped.
            let mut saw_gpu = false;
            let mut saw_cpu_only = false;
            for cmd in &dl.commands {
                if let UiDrawCmd::Text {
                    x,
                    y,
                    text,
                    max_width,
                    ..
                } = cmd
                    && *y >= box_y
                    && *y < footer_y
                {
                    assert!(
                        max_width.is_some(),
                        "bottom table row must be clipped via text_clipped: '{text}'"
                    );
                    assert!(
                        *y + 16.0 <= left_box.y + left_box.h + 0.5,
                        "row '{text}' overflows bottom panel at {exp_w}x{exp_h}"
                    );
                    if *x >= right_box.x {
                        if text.contains("SceneHDR: 1.45 / 0.82") {
                            saw_gpu = true;
                        }
                        if text.contains("GlassRefract: 0.12 / --") {
                            saw_cpu_only = true;
                        }
                    }
                }
            }
            assert!(saw_gpu, "missing GPU pass timing row at {exp_w}x{exp_h}");
            assert!(
                saw_cpu_only,
                "missing CPU-only (`--`) pass timing row at {exp_w}x{exp_h}"
            );

            // Verify right-column Tab 5 controls (including Render Debug View at cy+162..186)
            // never overlap each other or the section header (`cy+196`) / bottom box (`cy+216`).
            let (_, rx, rw) = debug_tab_columns(win.x + 14.0, win.w - 28.0);
            let r_fps = UiRect::new(rx, cy + 60.0, rw, 24.0);
            let r_gap_top = cy + 88.0;
            let r_gap_bot = cy + 104.0 + 18.0;
            let r_scale_top = cy + 124.0;
            let r_scale_bot = cy + 140.0 + 18.0;
            let r_dbg = UiRect::new(rx, cy + 162.0, rw, 24.0);
            assert!(r_fps.y + r_fps.h < r_gap_top);
            assert!(r_gap_bot < r_scale_top);
            assert!(r_scale_bot < r_dbg.y);
            assert!(r_dbg.y + r_dbg.h < cy + 196.0);
            assert!(cy + 196.0 + 16.0 < box_y);
            dm.open = false;
        }

        // Verify clicking Render Debug View cycles
        // Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Normals -> SSRConfidence -> Off
        // and NEVER persists to dev_menu.ini or openkor.ini.
        let vfs = MemoryVfs::new();
        let mut dm = DevMenuState {
            open: true,
            tab: DevMenuTab::Debug,
            ..DevMenuState::default()
        };
        let mut opts = UiOptions::default();
        let win = dm.clamped_window(1280.0, 720.0);
        let cx = win.x + 14.0;
        let cy = win.y + 78.0;
        let (_, rx, rw) = debug_tab_columns(cx, win.w - 28.0);
        let all_views = [
            RenderDebugView::LightClusterHeatmap,
            RenderDebugView::LinearDepth,
            RenderDebugView::ShadowCascades,
            RenderDebugView::ShadowAtlas,
            RenderDebugView::PuddleMask,
            RenderDebugView::Roughness,
            RenderDebugView::Normals,
            RenderDebugView::SSRConfidence,
            RenderDebugView::AmbientOcclusion,
            RenderDebugView::Off,
        ];
        for exp in all_views {
            let acts = dm.handle_click(
                rx + rw * 0.5,
                cy + 174.0,
                1280.0,
                720.0,
                &snap,
                &mut opts,
                &vfs,
            );
            assert_eq!(dm.render_debug_view, exp);
            assert_eq!(acts, vec![UiAction::SetRenderDebugView(exp)]);
        }
        assert_eq!(RenderDebugView::ShadowCascades.label(), "Каскады");
        assert_eq!(RenderDebugView::ShadowAtlas.label(), "Атлас");
        assert_eq!(RenderDebugView::PuddleMask.label(), "Лужи");
        assert_eq!(RenderDebugView::Roughness.label(), "Шерохов.");
        assert_eq!(RenderDebugView::Normals.label(), "Нормали");
        assert_eq!(RenderDebugView::SSRConfidence.label(), "SSR");
        assert_eq!(RenderDebugView::AmbientOcclusion.label(), "AO");
        // Verify every Tab 5 debug view button label fits comfortably inside the right column
        // even at 620x440 minimum panel width.
        let min_win = dm.clamped_window(620.0, 440.0);
        let (_, _, min_rw) = debug_tab_columns(min_win.x + 14.0, min_win.w - 28.0);
        for view in all_views {
            let label = format!("Отладка рендера: {}", view.label());
            assert!(
                (label.chars().count() as f32) * 8.0 + 12.0 <= min_rw,
                "Tab 5 debug button label {label:?} must fit in min_rw={min_rw}"
            );
        }
        assert!(vfs.stat("dev_menu.ini").is_err());
        assert!(vfs.stat(crate::OPENKOR_INI_PATH).is_err());

        // Verify Tab 5 row cy+158 (`MSAA`, `Reload PBR/Каб`, `[x] АвтоКаб`) fits cleanly inside
        // `left_w` at both 620x440 and 1280x720 with zero overlap and zero config writes.
        for (vw, vh) in [(620.0_f32, 440.0_f32), (1280.0_f32, 720.0_f32)] {
            let w_rect = dm.clamped_window(vw, vh);
            let lx0 = w_rect.x + 14.0;
            let (lw, right_x, _) = debug_tab_columns(lx0, w_rect.w - 28.0);
            let (r_msaa, r_rel, r_auto) = debug_tab_row_rects(lx0, w_rect.y + 78.0, lw);
            assert!(r_msaa.x + r_msaa.w < r_rel.x);
            assert!(r_rel.x + r_rel.w < r_auto.x);
            assert!(r_auto.x + r_auto.w <= lx0 + lw + 0.5);
            assert!(r_auto.x + r_auto.w < right_x);
            assert!(w_rect.h - 78.0 - 216.0 >= 110.0);
        }

        // Clicking `Reload PBR/Каб` and `[x] АвтоКаб` dispatches actions without writing any INI.
        let (lw_def, _, _) = debug_tab_columns(cx, win.w - 28.0);
        let (_, r_rel_def, r_auto_def) = debug_tab_row_rects(cx, cy, lw_def);
        let acts_rel = dm.handle_click(
            r_rel_def.x + 10.0,
            r_rel_def.y + 10.0,
            1280.0,
            720.0,
            &snap,
            &mut opts,
            &vfs,
        );
        assert_eq!(acts_rel, vec![UiAction::DevReloadMaterials]);
        let acts_auto = dm.handle_click(
            r_auto_def.x + 10.0,
            r_auto_def.y + 10.0,
            1280.0,
            720.0,
            &snap,
            &mut opts,
            &vfs,
        );
        assert!(dm.cabin_auto_reload);
        assert_eq!(acts_auto, vec![UiAction::SetDevCabinAutoReload(true)]);
        let (_, r_cam_def) = debug_tab_traffic_cam_rects(cx, cy, lw_def);
        let acts_cam = dm.handle_click(
            r_cam_def.x + 10.0,
            r_cam_def.y + 10.0,
            1280.0,
            720.0,
            &snap,
            &mut opts,
            &vfs,
        );
        assert_eq!(acts_cam, vec![UiAction::CycleCabinCamera]);
        dm.on_world_unloaded();
        assert!(!dm.cabin_auto_reload);
        assert!(vfs.stat("dev_menu.ini").is_err());
        assert!(vfs.stat(crate::OPENKOR_INI_PATH).is_err());
        assert!(vfs.stat("TRUCK.INI").is_err());
    }
}
