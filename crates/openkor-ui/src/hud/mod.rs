//! Strict 1:1 pure-Rust ports of the retail in-game HUD (`Heli_Dash_Draw`, `Hud_DrawOverlays`,
//! `Hud_DrawLights`, `CarList_Draw`, `Scores_Draw`, `Radio_Update` pager, `CopterNotice`,
//! mirror frame overlay, and `Map_Draw`) using real retail `.txr`/`.msk`/`.fon` assets and
//! `mess.txt` CP1251 localization.

use std::borrow::Cow;
use std::sync::Arc;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiImageRef, UiRect};
use crate::economy::{
    CbTargetSnapshot, CbVehicleOrderSnapshot, ExchangeScreenSnapshot, GasStationSnapshot,
    ServiceScreenSnapshot,
};
use crate::input::{TouchDriveState, TouchHudConfig};
use crate::menus::{DEFAULT_RETAIL_KEYS, vk_to_retail_key_name};
use crate::mess::MessTable;

mod map_touch_vtr;
mod panels;
pub mod profiler;
#[cfg(test)]
mod tests;

pub use profiler::{
    DevClusterLightStats, DevRenderOverrides, FramePhaseBreakdown, FrameProfileSnapshot,
    GpuTimelineSpan, PassProfileRow, ProfileScopeSample, ProfileTrackId, ProfilerHudMode,
    ProfilerResourceStats,
};

pub(crate) use map_touch_vtr::draw_modal_touch_quick_buttons;
pub use map_touch_vtr::{draw_replay_vtr_hud, vtr_hit_test, vtr_panel_layout};
pub(crate) use panels::draw_mp_score_rows;
pub use panels::{draw_car_list_rows, draw_hud_lights};

use map_touch_vtr::{draw_retail_map, draw_touch_overlay};
use panels::{
    draw_copter_panel, draw_f1_keys_panel, draw_f2_cars_or_scores_panel, draw_f3_status_panel,
    draw_heli_dash_bar, draw_notice_card,
};
/// 2D road segment in world XY coordinates (`world_x, world_y`; `Map_Draw` negates Y).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapRoadSegment {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// Named town/fuel/gas-holder marker on the map (`Town_Flags` bit 0 = gas holder, bit 1 = fuel).
#[derive(Debug, Clone, PartialEq)]
pub struct MapTownMarker {
    pub index: usize,
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub flags: u32,
}

/// Active road obstacle marker on the map (`m_16\I_debris.msk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapObstacle {
    pub x: f32,
    pub y: f32,
}

/// Retail map roadside present kind (`Map_Draw`, `game_shell.cpp:10672-10682`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapPresentKind {
    /// Yellow semitrailer cargo pickup (`m_16\I_trailer.msk`, `(flags & 64) && (flags & 32)`).
    Trailer,
    /// Roadside cargo box (`m_16\I_box.msk`, `(flags & 64) && map_reveal`).
    Box,
    /// Roadside tank/fuel pickup (`m_16\I_tank.msk`, `(flags & 16) && map_reveal`).
    Tank,
}

/// Roadside present marker on the map (`I_trailer.msk` / `I_box.msk` / `I_tank.msk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapPresentMarker {
    pub x: f32,
    pub y: f32,
    pub kind: MapPresentKind,
}

/// Retail map service/parking node kind (`mapSto` vs `mapPark`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapServiceKind {
    Repair,
    Parking,
}

/// Service station or parking marker on the map (`m_16\I_repair.msk` / `m_16\I_park.msk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapServiceNode {
    pub x: f32,
    pub y: f32,
    pub kind: MapServiceKind,
}

/// Other vehicle marker on the map (`m_16\I_tr_myc.msk` for hired/own, `I_tr_opp.msk` for AI).
#[derive(Debug, Clone, PartialEq)]
pub struct MapVehicleMarker {
    pub x: f32,
    pub y: f32,
    pub is_owned: bool,
    pub label: String,
}

/// Active carried order displayed in F3 status panel (`Hud_DrawOverlays:2056-2090`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ActiveOrderHud {
    pub cargo_name: String,
    pub illegal_name: Option<String>,
    pub destination: String,
    pub dest_town_idx: Option<usize>,
    pub full_pay: f64,
    pub remaining_pay: f64,
    pub load_mass_px: i32,
    pub load_vol_px: i32,
}

/// One row of the F2 competitor vehicle list (`CarList_DrawLine`, `helicopter.cpp:864-880`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CarListRow {
    pub name: String,
    pub progress_pct: i32,
    pub licences: i32,
    pub distance_km: f32,
    pub icon_idx: Option<usize>,
    pub is_player: bool,
}

/// One row of the F2 race/money scores board (`Scores_Draw`, `helicopter.cpp:558-577`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScoreRow {
    pub name: String,
    pub value: f64,
    pub is_money: bool,
}

/// One row of the Mode `19` Town Orders Board (`BackInfo.txr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TownBoardRow {
    pub cargo_name: String,
    pub company_bay: String,
    pub destination: String,
    pub duration_secs: i32,
}

/// Live non-modal context panel (`CopterPanel_Draw`, `helicopter.cpp:3155-3316`).
#[derive(Debug, Clone, PartialEq)]
pub enum ContextPanelSnapshot {
    WarehouseUnload {
        town_sort_key: i32,
        has_order_for_town: bool,
    },
    WarehouseOrder {
        town_sort_key: i32,
        bay: usize,
        cargo_name: String,
        illegal_name: Option<String>,
        destination: String,
        reward: i32,
        duration_secs: i32,
        weight_tons: f32,
        volume_m3: f32,
        fragility_pct: i32,
    },
    TownBoard {
        town_sort_key: i32,
        rows: Vec<TownBoardRow>,
    },
    RoadsidePresent {
        present_id: u32,
        is_trailer: bool,
        cargo_name: String,
        illegal_name: Option<String>,
        destination: String,
        reward: i32,
        duration_secs: i32,
        weight_tons: f32,
        volume_m3: f32,
        fragility_pct: i32,
    },
    ParkedCarForSale {
        target_pid: u32,
        model_name: String,
        price: f64,
        power: i32,
        payload: i32,
        is_stolen: bool,
        is_used: bool,
    },
    FreelanceDriverForHire {
        target_pid: u32,
        driver_name: String,
        tariff: f64,
        vehicle_name: String,
        vehicle_price: f64,
        vehicle_power: i32,
        vehicle_payload: i32,
        photo_idx: i32,
    },
}

/// Active cab side-mirror bezel overlay (`m16\mirrLL.msk` or `m16\mirrRL.msk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SideMirrorOverlay {
    pub frame_rect: UiRect,
    pub is_left: bool,
}

/// Active right-side `CopterNotice` card (`Notice_Draw` kinds `5` & `10`, 3000 ms timeout).
#[derive(Debug, Clone, PartialEq)]
pub enum NoticeCardSnapshot {
    /// Kind `5`: `m16\mess4.msk` (delivery) or `m16\mess1/2.msk` (license).
    DeliveryOrLicense {
        kind_arg: i32,
        arg_b: i32,
        gross_pay: i32,
        penalty: i32,
        has_license_flag: bool,
    },
    /// Kind `10`: `m16\mess%d.msk` (police fine / road event).
    EventBanner {
        event_id: i32,
        value: i32,
        message: String,
        fine_limit: i32,
        fine_speed: i32,
    },
}

/// Vehicle/trailer catalog row exposed to `dev_menu` Tab 1 (`DmCatalog`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DevCatalogRow {
    pub index: usize,
    pub category: i32,
    pub grp: i32,
    pub tech_name: String,
    pub display_name: String,
    pub skin_subs: Vec<i32>,
}

/// Projected 2D screen label for `dev_menu` Tab 5 persistent 3D traffic & light overlays.
#[derive(Debug, Clone, PartialEq)]
pub struct DevProjectedLabel {
    pub x: f32,
    pub y: f32,
    pub line1: String,
    pub line2: String,
    pub color: UiColor,
    pub dot_only: bool,
}

/// Projected 2D screen-space wireframe segment emitted by 3D debug overlays (light volumes,
/// vehicle physics-vs-visual OBBs, CSM cascade bounds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DevProjectedLine {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub color: UiColor,
}

/// Active scene light entry for `dev_menu` Tab 5 Light Inspector table & 3D volume wireframe.
#[derive(Debug, Clone, PartialEq)]
pub struct DevLightInspectRow {
    pub slot: usize,
    pub kind: &'static str,
    pub origin: &'static str,
    pub fate: &'static str,
    pub dropped: bool,
    pub diffuse_rgb: [f32; 3],
    pub range: f32,
    pub dist_m: f32,
    /// World position for `PNT`/`SPOT`, or normalized direction for `DIR`.
    pub pos_or_dir: [f32; 3],
    /// Normalized world-space cone direction for `SPOT` (or directional light direction).
    pub direction: [f32; 3],
    /// Full inner cone angle in radians (`SPOT` only).
    pub inner_cone_rad: f32,
    /// Full outer cone angle in radians (`SPOT` only).
    pub outer_cone_rad: f32,
    /// Number of frustum clusters intersected by this light (`0` for `DIR` or Classic).
    pub cluster_hits: u32,
}

/// Live Scenario Runner status banner (`dev_menu` Tab 6 & persistent top-right overlay).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DevScenarioBanner {
    pub running: bool,
    pub error: bool,
    pub name: String,
    pub current_step: usize,
    pub total_steps: usize,
    pub status_line: String,
}

/// Read-only vehicle light/wear/ramp telemetry matching `VehicleHudLightsSnapshot` +
/// `VehicleShell_SumAbs9`/`HasInput` (`helicopter.cpp:1798-1910`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HudLightsData {
    pub cab_type: i32,
    pub is_passenger_car: bool,
    pub flags_15508: u8,
    pub i15504: i32,
    pub i15512: i32,
    pub f15552: f32,
    pub ramp_16060: f32,
    pub ramp_16164: f32,
    pub ramp_16216: f32,
    pub sum_abs9: i32,
    pub has_input: bool,
    /// `AiWorld::player_get_state` 19 slot `.on` values (`0`, `1`, or `2`).
    pub ai_lights: [i32; 19],
}

/// Retail radio pager scrolling state (`RadioPanel` in `helicopter.cpp:4123-4163, 5628-5663`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RadioPagerState {
    /// Active message text shown in the top-right pager bar.
    pub current_text: String,
    /// Retail `i1196` scroll character counter (`1` = idle, `2..1000` = typing/scrolling, `1000..=1100` = dwell).
    pub scroll_chars: usize,
    /// True when the pager frame should stay visible while holding a message.
    pub visible: bool,
}

/// Retail map display mode (`CWnd6cec6c::m_1292`: `0` = Off, `1` = Full Map, `2` = Minimap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MapMode {
    #[default]
    Off,
    Full,
    Minimap,
}

impl MapMode {
    /// Advances retail `Tab` (action 35) map cycle: `Off -> Full -> Minimap -> Off`.
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::Full,
            Self::Full => Self::Minimap,
            Self::Minimap => Self::Off,
        }
    }
}

/// Live `(primary, secondary)` key bindings for bottom-screen HUD prompt actions (`DEV-017`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptKeyBindings {
    /// Action `33`: Buy / Trade / Refuel / Service (retail default `Num+`, `0x6B`).
    pub buy: (i32, i32),
    /// Action `34`: Sell / Drop order / Unload (retail default `Num-`, `0x6D`).
    pub sell: (i32, i32),
    /// Action `41`: Ignition / Start engine (retail default `Space`, `0x20`).
    pub start_engine: (i32, i32),
}

impl Default for PromptKeyBindings {
    fn default() -> Self {
        Self {
            buy: (i32::from(DEFAULT_RETAIL_KEYS[33]), -1),
            sell: (i32::from(DEFAULT_RETAIL_KEYS[34]), -1),
            start_engine: (i32::from(DEFAULT_RETAIL_KEYS[41]), -1),
        }
    }
}

#[derive(Clone, Copy)]
enum PromptKeyAction {
    Buy,
    Sell,
    StartEngine,
}

fn resolve_prompt_key_override(pair: (i32, i32), default_vk: u8) -> Option<String> {
    let default_i32 = i32::from(default_vk);
    let (primary, secondary) = pair;
    if (1..=255).contains(&primary) {
        if primary == default_i32 {
            None
        } else {
            Some(vk_to_retail_key_name(primary as u8))
        }
    } else if (1..=255).contains(&secondary) && secondary != default_i32 {
        Some(vk_to_retail_key_name(secondary as u8))
    } else {
        None
    }
}

/// Rewrites hardcoded retail key tokens in bottom-screen key prompts (`mess[57]`, `58`, `72`,
/// `118`, `306`) to show the player's currently bound key (`<Key>`) when rebound away from
/// retail defaults (Deviation DEV-017).
///
/// Uses a single-pass left-to-right scanner so swapped or cross-token bindings (e.g. `Buy = '-'`
/// emitting `<->` alongside `Sell = 'E'`) never trigger double-substitution.
#[must_use]
pub fn bind_key_hints<'a>(text: &'a str, bindings: PromptKeyBindings) -> Cow<'a, str> {
    // Longest tokens first so `<->` does not steal the tail of `Num<->` / `Num <->`.
    const TOKENS: [(&str, PromptKeyAction, bool); 10] = [
        ("Num <+>", PromptKeyAction::Buy, false),
        ("Num<+>", PromptKeyAction::Buy, false),
        ("Num <->", PromptKeyAction::Sell, false),
        ("Num<->", PromptKeyAction::Sell, false),
        ("<Space Bar>", PromptKeyAction::StartEngine, false),
        ("<пробел>", PromptKeyAction::StartEngine, false),
        ("минус", PromptKeyAction::Sell, true),
        ("плюс", PromptKeyAction::Buy, true),
        ("<+>", PromptKeyAction::Buy, false),
        ("<->", PromptKeyAction::Sell, false),
    ];

    let mut out: Option<String> = None;
    let mut pos = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        let mut matched = false;
        for &(token, action, whole_word) in &TOKENS {
            if !rest.starts_with(token) {
                continue;
            }
            if whole_word {
                let prev_alpha = text[..pos]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphabetic);
                let next_alpha = text[pos + token.len()..]
                    .chars()
                    .next()
                    .is_some_and(char::is_alphabetic);
                if prev_alpha || next_alpha {
                    continue;
                }
            }
            let replacement = match action {
                PromptKeyAction::Buy => {
                    resolve_prompt_key_override(bindings.buy, DEFAULT_RETAIL_KEYS[33])
                }
                PromptKeyAction::Sell => {
                    resolve_prompt_key_override(bindings.sell, DEFAULT_RETAIL_KEYS[34])
                }
                PromptKeyAction::StartEngine => {
                    resolve_prompt_key_override(bindings.start_engine, DEFAULT_RETAIL_KEYS[41])
                }
            };
            if let Some(name) = replacement {
                let buf = out.get_or_insert_with(|| {
                    let mut s = String::with_capacity(text.len() + 16);
                    s.push_str(&text[..pos]);
                    s
                });
                buf.push('<');
                buf.push_str(&name);
                buf.push('>');
            } else if let Some(buf) = out.as_mut() {
                buf.push_str(token);
            }
            pos += token.len();
            matched = true;
            break;
        }
        if !matched {
            let ch = rest.chars().next().expect("pos < text.len()");
            if let Some(buf) = out.as_mut() {
                buf.push(ch);
            }
            pos += ch.len_utf8();
        }
    }
    match out {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(text),
    }
}

/// Live `.tr` replay playback state for the retail VTR panel (`MenuRecordHud`, `m16\vtrpanel.msk`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ReplayHudSnapshot {
    pub active: bool,
    pub elapsed_ms: f64,
    pub speed: f64,
    pub paused: bool,
    /// Active camera LED slot (`0..=3`: Chase=0, Cab=1, Far/Right=2, Free/Left=3).
    pub camera_led: u8,
}

/// Headless per-pass CPU + optional GPU frame timing telemetry displayed in `dev_menu` Tab 5.
#[derive(Debug, Clone, PartialEq)]
pub struct PassTimingEntry {
    pub label: String,
    pub cpu_ms: f32,
    pub gpu_ms: Option<f32>,
}

/// Read-only `F7` Photo Mode overlay snapshot rendered by `openkor-ui` (Deviation DEV-044).
#[derive(Debug, Clone, PartialEq)]
pub struct PhotoModeOverlay {
    pub show_ui: bool,
    pub show_grid: bool,
    pub fov_xpyramid: f32,
    pub roll_deg: f32,
    pub hour: f32,
    pub weather_pct: u32,
    pub saved_notice: Option<String>,
}

/// Read-only snapshot populated by `openkor-app` from `NativeWorldHost` before UI input/draw.
/// Reading this snapshot never mutates simulation state (Oracle invariance).
#[derive(Debug, Clone, Default)]
pub struct HudSnapshot {
    pub world_loaded: bool,
    pub paused: bool,
    pub wrecked: bool,
    pub driver_name: String,
    pub player_is_female: bool,
    pub vehicle_name: String,
    /// Player velocity magnitude in **m/s** (matches `Vec3_Length(dash.vel)`).
    pub speed_mps: f32,
    /// Convenience km/h mirror (`speed_mps * 3.6`) kept for `dev_menu`/tests.
    pub speed_kmh: f32,
    /// Raw retail `dash.rpm_20968` (multiplied by `0.6` for `x100 об/м` readout in `Heli_Dash_Draw`).
    pub rpm_20968: f32,
    /// Normalized `[0..1]` RPM for `dev_menu`.
    pub rpm_norm: f32,
    /// Retail `dash.gear_20996` (`0` = R, `1` = N, `2+` = forward gear `1..9`).
    pub gear: i32,
    pub auto_gearbox: bool,
    /// Retail `dash.i21020` (differential lock / blinking `[\` indicator).
    pub diff_lock_flag: i32,
    pub fuel_norm: f32,
    pub wear_norm: f32,
    pub mph_mode: bool,
    /// Semitrailer state (`0` = detached `KL`, `1` = coupled `MN`, `2` = detached warning blink).
    pub trailer_state: i32,
    pub capital: i32,
    pub virtual_capital: i32,
    pub player_value: f64,
    pub player_cargo_value: f64,
    pub player_profit: f64,
    pub profit: i32,
    pub licences: i32,
    /// Retail `g_hdPos` (`-1` when not in an active race, else 1-based place).
    pub race_standing: i32,
    /// Retail `g_hdOf` (total racers when `race_standing >= 0`).
    pub race_total: i32,
    /// Retail `g_hdTime` (remaining order/race seconds).
    pub remaining_time_secs: f64,
    /// Retail `g_hdBest` (licence countdown seconds when `licences > 0`).
    pub licence_time_secs: f64,
    /// Retail `Player_TurnSignal` (`0` = none, `1..=4` = `<`, `]`, `;`, `=`).
    pub turn_signal: u32,
    pub cargo_summary: String,
    pub cargo_value: i32,
    pub has_illegal_order: bool,
    pub active_order: Option<ActiveOrderHud>,
    pub active_order_dest_towns: Vec<usize>,
    pub hour: f64,
    pub game_time_secs: f64,
    pub frame_counter: u64,
    pub weather_zone: i32,
    pub raining: bool,
    pub camera_chase: bool,
    pub free_cam_active: bool,
    pub headlights_on: bool,
    /// Retail `v.engine_state_21012` (`0` = off/stalled, `1` = cranking, `2`/`3` = running).
    pub engine_state: i32,
    /// True when windshield wipers are actively sweeping (`windscreen.wipers_off == 0`).
    pub wipers_on: bool,
    /// True when the player's handbrake is engaged (either latched by touch or held via input).
    pub handbrake_on: bool,
    pub trailer_hitched: bool,
    /// True when the player drives an unhitched tractor near a free semitrailer.
    pub nearby_trailer_attachable: bool,
    pub diff_lock: bool,
    pub brake_active: bool,
    pub police_law_flags: u32,
    pub fps: f32,
    pub player_pos: [f32; 3],
    /// Player vehicle world forward vector `(fx, fy, fz)` for exact 24-heading map icon math.
    pub player_forward: [f32; 3],
    pub player_yaw: f32,
    pub nearby_town: String,
    pub lights: HudLightsData,
    pub pager: RadioPagerState,
    pub car_list: Vec<CarListRow>,
    pub score_rows: Vec<ScoreRow>,
    /// Optional screen-space rectangle of the rear-view mirror bezel (`m16\mirrTL.msk`).
    pub mirror_frame_rect: Option<UiRect>,
    /// Active cab side-mirror bezel overlays (`m16\mirrLL.msk` / `m16\mirrRL.msk`, Pass 1).
    pub side_mirrors: Vec<SideMirrorOverlay>,
    /// F1 Help control rows `(mess_id, key_name)` resolved from live input bindings
    /// matching `ShellControlsScreen` (`game_shell.cpp:4257-4262`).
    pub f1_key_bindings: Vec<(usize, String)>,
    /// Live `(primary, secondary)` bindings for bottom-screen prompt actions (`DEV-017`).
    pub prompt_key_bindings: PromptKeyBindings,
    pub radio_messages: Vec<String>,
    /// Unpadded retail road bounds `[min_x, min_neg_y, max_x, max_neg_y]` in `(world_x, -world_y)`.
    pub map_bounds: [f32; 4],
    pub map_roads: Arc<[MapRoadSegment]>,
    pub map_towns: Arc<[MapTownMarker]>,
    pub map_presents: Vec<MapPresentMarker>,
    pub map_obstacles: Vec<MapObstacle>,
    pub map_service_nodes: Arc<[MapServiceNode]>,
    pub map_vehicles: Vec<MapVehicleMarker>,
    pub scenario_files: Arc<[String]>,
    /// Retail `CopterPanel` live context (warehouse/town/present/sale/hire).
    pub context_panel: Option<ContextPanelSnapshot>,
    /// Active retail `CopterNotice` kind 5/10 card (`m16\mess*.msk`).
    pub active_notice_card: Option<NoticeCardSnapshot>,
    /// Active retail `CopterNotice` level 9 bottom screen message (`m_16\MessTop.txr`,
    /// e.g. race overtake `"Поздравляем, вы N-й по счету в гонке"`, 4000 ms `g_hel64fe58`).
    pub active_screen_notice: Option<String>,
    /// Active retail Gas Station (`BackGas.txr`) live telemetry.
    pub gas_station: GasStationSnapshot,
    /// Active retail Service Station (`BackService.txr`) live telemetry.
    pub service_screen: ServiceScreenSnapshot,
    /// Active F4 Company / Exchange (`BackMy.txr`) snapshot.
    pub exchange: ExchangeScreenSnapshot,
    /// Last 100 m CB Radio 5-class scan (`F5`).
    pub cb_targets: [Option<CbTargetSnapshot>; 5],
    /// Prepared custom truck order preview (`BackF5tru.msk`).
    pub cb_vehicle_order: Option<CbVehicleOrderSnapshot>,
    /// Active player portrait index (`0..50` -> `escphoto01..51`).
    pub player_photo_idx: i32,
    pub arcade_mode: bool,
    /// Active multiplayer role (`0` = singleplayer, `1` = host, `2` = client).
    pub mp_mode: u8,
    /// Active multiplayer race type (`0` = Ring, `1` = Trial, `2` = Truckball).
    pub mp_race_type: u8,
    pub fuel_liters: f32,
    pub tank_cap: f32,
    pub player_grp: i32,
    pub player_res_id: i32,
    pub trailer_name: Option<String>,
    pub current_module_room: String,
    pub weather_intensity_pct: f32,
    pub free_cam_speed: f32,
    pub draw_calls_3d: u32,
    pub lit_draw_calls_3d: u32,
    pub active_lights_count: u32,
    pub dev_vehicles: Arc<[DevCatalogRow]>,
    pub dev_trailers: Arc<[DevCatalogRow]>,
    pub dev_traffic_labels: Vec<DevProjectedLabel>,
    pub dev_light_labels: Vec<DevProjectedLabel>,
    pub dev_box_labels: Vec<DevProjectedLabel>,
    pub dev_world_lines: Vec<DevProjectedLine>,
    pub dev_light_inspector: Vec<DevLightInspectRow>,
    pub dev_cluster_stats: Option<DevClusterLightStats>,
    pub dev_scenario_banner: Option<DevScenarioBanner>,
    /// Bounded per-pass CPU/GPU timings forwarded from `PassProfiler` (compat mirror).
    pub pass_timings: Vec<PassTimingEntry>,
    /// Rich completed-frame CPU/GPU profiler snapshot for `dev_menu` Tab 6 and Profiler HUD.
    pub frame_profile: Option<FrameProfileSnapshot>,
    /// Live `.tr` replay playback HUD state (`MenuRecordHud`).
    pub replay: ReplayHudSnapshot,
    /// Full-map and minimap road line thickness percentage (`75..=200`; `0` treated as `100` for `Default`).
    pub map_line_width_pct: u32,
    /// Full-map and minimap icon and label scale percentage (`75..=175`; `0` treated as `100` for `Default`).
    pub map_icon_scale_pct: u32,
    /// True while `F7` Photo Mode is active (hides gameplay HUD & mirrors cleanly, DEV-044).
    pub photo_mode_active: bool,
    /// True while a built-in Dev Menu showcase cutscene is running (hides driving HUD, DEV-045).
    pub cutscene_active: bool,
    /// Active Photo Mode overlay (`None` when hidden or during the 1-frame native capture).
    pub photo_mode: Option<PhotoModeOverlay>,
    /// Active localized achievement unlock toast (`DEV-054`, rendered on `FullViewport` except in Photo Mode).
    pub active_achievement_toast: Option<crate::achievements::AchievementToastView>,
}

/// Persistent in-game HUD toggles (`F1`–`F3`, map mode `M`) plus the retail non-pausing
/// timed F3 auto-peek (`Game_568f90`, `gf_64b5f0 = 10_000 ms` on cargo load/unload).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HudState {
    pub show_f1_keys: bool,
    pub show_f2_cars: bool,
    pub show_f3_status: bool,
    /// Remaining ms for non-pausing F3 status peek triggered on cargo load/unload (`0` = inactive).
    pub f3_peek_timer_ms: u32,
    pub map_mode: MapMode,
}

/// Exact retail F3 auto-hide duration (`gf_64b5f0 = 0x40c3880000000000` = `10_000.0` ms,
/// `src/truck/world_objects.cpp:4087, 4363`).
pub const RETAIL_F3_PEEK_MS: u32 = 10_000;

impl HudState {
    #[must_use]
    pub fn new_default() -> Self {
        Self {
            map_mode: MapMode::Off,
            ..Self::default()
        }
    }

    /// Triggers the retail non-pausing F3 status peek (`Game_568f90`, `10_000 ms`) when no
    /// manual `F1–F3` overlay is open.
    pub fn trigger_f3_peek(&mut self) {
        if !self.any_side_panel_open() {
            self.f3_peek_timer_ms = RETAIL_F3_PEEK_MS;
        }
    }

    /// Advances the non-pausing F3 peek timer by `dt_ms` milliseconds.
    pub fn tick(&mut self, dt_ms: f64) {
        if self.f3_peek_timer_ms > 0 && dt_ms > 0.0 && dt_ms.is_finite() {
            let sub = dt_ms.round() as u32;
            self.f3_peek_timer_ms = self.f3_peek_timer_ms.saturating_sub(sub.max(1));
        }
    }

    pub fn toggle_f1(&mut self) {
        let next = !self.show_f1_keys;
        self.show_f1_keys = next;
        self.f3_peek_timer_ms = 0;
        if next {
            self.show_f2_cars = false;
            self.show_f3_status = false;
        }
    }

    pub fn toggle_f2(&mut self) {
        let next = !self.show_f2_cars;
        self.show_f2_cars = next;
        self.f3_peek_timer_ms = 0;
        if next {
            self.show_f1_keys = false;
            self.show_f3_status = false;
        }
    }

    pub fn toggle_f3(&mut self) {
        // Retail `world_objects.cpp:4276`: pressing F3 while timed F3 peek is visible dismisses it
        // immediately without pausing.
        if !self.show_f3_status && self.f3_peek_timer_ms > 0 {
            self.f3_peek_timer_ms = 0;
            return;
        }
        let next = !self.show_f3_status;
        self.show_f3_status = next;
        self.f3_peek_timer_ms = 0;
        if next {
            self.show_f1_keys = false;
            self.show_f2_cars = false;
        }
    }

    pub fn cycle_map(&mut self) {
        self.map_mode = self.map_mode.next();
        if self.map_mode != MapMode::Off {
            self.close_side_panels();
        }
    }

    /// Returns `true` when any of the retail singleplayer `F1`/`F2`/`F3` side overlays is open.
    /// Intentionally excludes `f3_peek_timer_ms > 0` so timed cargo F3 peeks never pause gameplay.
    #[inline]
    #[must_use]
    pub const fn any_side_panel_open(&self) -> bool {
        self.show_f1_keys || self.show_f2_cars || self.show_f3_status
    }

    /// Closes all `F1`/`F2`/`F3` side overlays (and any active F3 peek); returns `true` if a
    /// manual pausing overlay was open.
    pub fn close_side_panels(&mut self) -> bool {
        let was_open = self.any_side_panel_open();
        self.show_f1_keys = false;
        self.show_f2_cars = false;
        self.show_f3_status = false;
        self.f3_peek_timer_ms = 0;
        was_open
    }
}

/// Horizontal split X inside the active `1024 px` strip of `m16\tablo.txr` (`[479..1503]`):
/// sits between the semitrailer icon (`448..495`) and fuel icon (`502..536`), leaving `498 px`
/// on the left and `526 px` on the right (`28 px` left-side deficit).
pub(crate) const TOP_HUD_SPLIT_X: f32 = 498.0;
/// Left-side deficit (`526 - 498 = 28 px`) absorbed first by any positive top-bar gap so the
/// widened bar stays strictly centered (`left_margin == right_margin` to the pixel).
pub(crate) const TOP_HUD_ASYMMETRY_PX: u32 = 28;
/// Maximum configurable cloned-LCD spacer width in logical `tablo.txr` pixels.
pub(crate) const TOP_HUD_MAX_GAP_PX: u32 = 400;
/// Minimum / default / maximum user HUD scale percentage (`100` = automatic height scale).
pub(crate) const TOP_HUD_SCALE_PCT_MIN: u32 = 50;
pub(crate) const TOP_HUD_SCALE_PCT_DEFAULT: u32 = 100;
pub(crate) const TOP_HUD_SCALE_PCT_MAX: u32 = 250;

/// User-configurable top HUD spacer & scale settings (`dev_menu.ini` `[DEBUG]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopHudConfig {
    /// Cloned green-LCD spacer inserted at `x = 498` in logical `tablo.txr` pixels (`0..=400`).
    /// The first `28 px` equalize left (`498`) and right (`526`) halves; every pixel above `28`
    /// opens `(gap_px - 28) / 2` symmetrically on each side of screen center.
    pub gap_px: u32,
    /// User scale multiplier percentage (`50..=250`, `100` = automatic height-based scale).
    pub scale_pct: u32,
}

impl Default for TopHudConfig {
    fn default() -> Self {
        Self {
            gap_px: 0,
            scale_pct: TOP_HUD_SCALE_PCT_DEFAULT,
        }
    }
}

impl TopHudConfig {
    /// Returns a clamped copy within valid slider/INI bounds.
    #[must_use]
    pub const fn clamped(self) -> Self {
        let gap_px = if self.gap_px > TOP_HUD_MAX_GAP_PX {
            TOP_HUD_MAX_GAP_PX
        } else {
            self.gap_px
        };
        let scale_pct = if self.scale_pct < TOP_HUD_SCALE_PCT_MIN {
            TOP_HUD_SCALE_PCT_MIN
        } else if self.scale_pct > TOP_HUD_SCALE_PCT_MAX {
            TOP_HUD_SCALE_PCT_MAX
        } else {
            self.scale_pct
        };
        Self { gap_px, scale_pct }
    }

    /// Pure symmetric cutout clearance around screen center in logical `tablo.txr` pixels
    /// (`gap_px.saturating_sub(28)`).
    #[must_use]
    pub const fn cutout_clearance_px(self) -> u32 {
        self.clamped().gap_px.saturating_sub(TOP_HUD_ASYMMETRY_PX)
    }
}

/// Computed top dashboard bar placement in viewport pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopDashBarLayout {
    pub bar_left: f32,
    pub bar_h: f32,
    pub scale: f32,
    /// Cloned green-LCD spacer width in logical `tablo.txr` pixels (`0.0` = classic 1:1 strip).
    pub gap_px: f32,
}

/// Computes the top dashboard bar placement with configurable center spacer & scale
/// (Deviation DEV-028: continuous height scaling above `900 px` with no `2.0x` ceiling,
/// optional `gap_px` cloned-LCD spacer at `x = 498` keeping exact left/right screen symmetry).
#[must_use]
pub fn top_dash_bar_layout_ex(vw: f32, vh: f32, cfg: TopHudConfig) -> TopDashBarLayout {
    let cfg = cfg.clamped();
    let clamped_vw = vw.max(1.0);
    // Deviation DEV-028: grow smoothly above 900 px (1.0x at 720p/768p, 2.4x at 4K, 3.2x at 5K).
    let base_auto = if vh > 900.0 { vh / 900.0 } else { 1.0 };
    let user_mult = cfg.scale_pct as f32 / 100.0;
    let gap_px = cfg.gap_px as f32;
    let total_logical_w = 1024.0 + gap_px;
    let scale = (base_auto * user_mult).min(clamped_vw / total_logical_w);
    let bar_w = total_logical_w * scale;
    let bar_left = ((clamped_vw - bar_w) * 0.5).max(0.0).round();
    let bar_h = 50.0 * scale;
    TopDashBarLayout {
        bar_left,
        bar_h,
        scale,
        gap_px,
    }
}

/// Computes the default top dashboard bar `(bar_left, bar_h, scale)` with zero spacer and `100%` scale.
#[must_use]
pub fn top_dash_bar_layout(vw: f32, vh: f32) -> (f32, f32, f32) {
    let l = top_dash_bar_layout_ex(vw, vh, TopHudConfig::default());
    (l.bar_left, l.bar_h, l.scale)
}

/// Emits the complete 1:1 retail in-game HUD into `dl` (full native viewport).
pub fn draw_hud(
    dl: &mut UiDrawList,
    snap: &HudSnapshot,
    hud: &HudState,
    mess: &MessTable,
    show_hud: bool,
    show_touch: bool,
    touch_state: TouchDriveState,
) {
    draw_hud_ex(
        dl,
        snap,
        hud,
        mess,
        show_hud,
        show_touch,
        touch_state,
        false,
        TopHudConfig::default(),
        TouchHudConfig::default(),
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_hud_ex(
    dl: &mut UiDrawList,
    snap: &HudSnapshot,
    hud: &HudState,
    mess: &MessTable,
    show_hud: bool,
    show_touch: bool,
    touch_state: TouchDriveState,
    modal_open: bool,
    top_hud: TopHudConfig,
    touch_cfg: TouchHudConfig,
    touch_drawer_open: bool,
) {
    let (vw, vh) = dl.canvas.size();
    let blink = ((snap.game_time_secs * 2.0).floor() as i64 & 1) != 0;

    // Deviation DEV-044: `F7` Photo Mode suppresses gameplay HUD/mirrors and renders only
    // its optional 3x3 rule-of-thirds composition grid and compact control bar (both hidden
    // automatically during the 100%-resolution capture frame).
    if snap.photo_mode_active {
        if let Some(ref pm) = snap.photo_mode {
            draw_photo_mode_overlay(dl, vw, vh, pm);
        }
        return;
    }
    if snap.cutscene_active {
        return;
    }

    if show_hud {
        // 1. Rear-view mirror bezels (`m16\mirrT[L|H].msk` top + `m16\mirr[L|R][L|H].msk` side)
        let hi_res = vh >= 900.0;
        if let Some(mr) = snap.mirror_frame_rect {
            let top_asset = if hi_res {
                "m16\\mirrth.msk"
            } else {
                "m16\\mirrtl.msk"
            };
            dl.image_rect(
                UiImageRef::esc16(top_asset),
                mr,
                None,
                UiColor::WHITE,
                true,
                true,
            );
        }
        for sm in &snap.side_mirrors {
            let asset = match (sm.is_left, hi_res) {
                (true, true) => "m16\\mirrlh.msk",
                (true, false) => "m16\\mirrll.msk",
                (false, true) => "m16\\mirrrh.msk",
                (false, false) => "m16\\mirrrl.msk",
            };
            dl.image_rect(
                UiImageRef::esc16(asset),
                sm.frame_rect,
                None,
                UiColor::WHITE,
                true,
                true,
            );
        }

        // 2. Retail map / minimap (`Map_Draw`, `game_shell.cpp:10474-10779`)
        match hud.map_mode {
            MapMode::Off => {}
            MapMode::Full => draw_retail_map(dl, snap, mess, vw, vh, false),
            MapMode::Minimap => draw_retail_map(dl, snap, mess, vw, vh, true),
        }

        // 3. Retail F1–F3 left-side overlays (`Hud_DrawOverlays`, `helicopter.cpp:1944-2128`)
        //    plus timed non-pausing F3 peek (`Game_568f90`, suppressed when a modal is open).
        if !snap.paused {
            if hud.show_f1_keys {
                draw_f1_keys_panel(dl, snap, mess, vh);
            } else if hud.show_f2_cars {
                draw_f2_cars_or_scores_panel(dl, snap, vh);
            } else if hud.show_f3_status || (!modal_open && hud.f3_peek_timer_ms > 0) {
                draw_f3_status_panel(dl, snap, vh, blink);
            }
        }

        // 4. Retail top dashboard bar + radio pager (`Heli_Dash_Draw`, `helicopter.cpp:5352-5663`)
        draw_heli_dash_bar(dl, snap, mess, vw, vh, blink, top_hud);
    }

    // 5. Retail pause banner (`m16\pause.msk`, 1600x50 centered, `game_shell.cpp:784-797`)
    //    or bottom notice (`CopterNotice` / `m_16\MessTop.txr`, 1600x50 unstretched at bottom).
    //    Retail NEVER draws a bottom `MessTop.txr` prompt for flipped/in-water vehicles.
    if snap.paused {
        let scale = top_dash_bar_layout_ex(
            vw,
            vh,
            TopHudConfig {
                gap_px: 0,
                ..top_hud
            },
        )
        .scale;
        let strip_w = 1600.0 * scale;
        let strip_h = 50.0 * scale;
        dl.image_native(
            UiImageRef::esc16("m16\\pause.msk"),
            ((vw - strip_w) * 0.5).round(),
            ((vh - strip_h) * 0.5).round(),
            scale,
            true,
            true,
        );
    } else if show_hud && !modal_open && !hud.any_side_panel_open() {
        // Retail `Notice_Draw` level 9 bottom screen message (`m_16\MessTop.txr`, e.g.
        // `"Поздравляем, вы N-й по счету в гонке"`) takes precedence over passive bay/station prompts
        // (`helicopter.cpp:3429-3432, 5065, 5110`).
        if let Some(notice) = snap.active_screen_notice.as_deref()
            && !notice.is_empty()
        {
            draw_bottom_notice_strip(dl, vw, vh, top_hud, notice, None);
        } else {
            // Retail interactive bottom prompt (`mess[306]` at gas/service, `mess[57]` order, `mess[58]` sale, `mess[72]` hire)
            let prompt_id = if (snap.gas_station.in_gas_zone && !snap.arcade_mode)
                || snap.service_screen.in_service_zone
            {
                Some(306)
            } else {
                match snap.context_panel.as_ref() {
                    Some(ContextPanelSnapshot::WarehouseOrder { .. })
                    | Some(ContextPanelSnapshot::RoadsidePresent {
                        is_trailer: false, ..
                    }) => Some(57),
                    Some(ContextPanelSnapshot::ParkedCarForSale { .. }) => Some(58),
                    Some(ContextPanelSnapshot::FreelanceDriverForHire { .. }) => Some(72),
                    _ => None,
                }
            };
            if let Some(id) = prompt_id {
                let line = mess.get_utf8(id);
                if !line.is_empty() {
                    // Deviation DEV-017: substitute rebound key names only on actual key prompts.
                    let bound = bind_key_hints(line, snap.prompt_key_bindings);
                    draw_bottom_notice_strip(dl, vw, vh, top_hud, &bound, None);
                }
            }
        }
    }

    // 6. Full-height right-side context panel (`CopterPanel_Draw`) & notice cards (`Notice_Draw` 5/10)
    //    drawn ABOVE top bar, mirror, and bottom notice strip so side panels span full `0..vh` cleanly.
    if show_hud && !modal_open && !snap.paused && !hud.any_side_panel_open() {
        if let Some(ctx) = &snap.context_panel {
            draw_copter_panel(dl, ctx, snap, mess, vw, vh, blink);
        }
        if let Some(card) = &snap.active_notice_card {
            draw_notice_card(dl, card, snap, vw, vh, top_hud);
        }
    }

    if show_touch && !modal_open {
        draw_touch_overlay(
            dl,
            vw,
            vh,
            touch_state,
            snap,
            hud,
            top_hud,
            touch_cfg,
            touch_drawer_open,
            blink,
        );
    }
}

fn draw_bottom_notice_strip(
    dl: &mut UiDrawList,
    vw: f32,
    vh: f32,
    top_hud: TopHudConfig,
    line1: &str,
    line2: Option<&str>,
) {
    let scale = top_dash_bar_layout_ex(
        vw,
        vh,
        TopHudConfig {
            gap_px: 0,
            ..top_hud
        },
    )
    .scale;
    let strip_w = 1600.0 * scale;
    let strip_h = 50.0 * scale;
    let bx = ((vw - strip_w) * 0.5).round();
    let by = (vh - strip_h).round();
    let text_max_w = Some((strip_w.min(vw) - 40.0).max(64.0));
    dl.image_rect(
        UiImageRef::esc16("m_16\\messtop.txr"),
        UiRect::new(bx, by, strip_w, strip_h),
        None,
        UiColor::WHITE,
        false,
        true,
    );
    dl.text_retail(
        UiFontId::Matrix1Fon,
        vw * 0.5,
        by + 24.0 * scale,
        scale,
        UiColor::RETAIL_YELLOW,
        TextAlign::Center,
        text_max_w,
        line1,
    );
    if let Some(l2) = line2 {
        dl.text_retail(
            UiFontId::Matrix1Fon,
            vw * 0.5,
            by + 42.0 * scale,
            scale,
            UiColor::RETAIL_YELLOW,
            TextAlign::Center,
            text_max_w,
            l2,
        );
    }
}

/// Renders the `F7` Photo Mode rule-of-thirds composition grid and compact bottom control strip
/// (Deviation DEV-044). Completely skipped during the 1-frame 100%-resolution PNG capture.
fn draw_photo_mode_overlay(dl: &mut UiDrawList, vw: f32, vh: f32, pm: &PhotoModeOverlay) {
    if pm.show_grid {
        let grid_col = UiColor::rgba(255, 255, 255, 76);
        let x1 = (vw / 3.0).round();
        let x2 = (vw * 2.0 / 3.0).round();
        let y1 = (vh / 3.0).round();
        let y2 = (vh * 2.0 / 3.0).round();
        dl.rect(UiRect::new(x1, 0.0, 1.0, vh), grid_col);
        dl.rect(UiRect::new(x2, 0.0, 1.0, vh), grid_col);
        dl.rect(UiRect::new(0.0, y1, vw, 1.0), grid_col);
        dl.rect(UiRect::new(0.0, y2, vw, 1.0), grid_col);
    }

    if let Some(ref notice) = pm.saved_notice {
        let nw = (vw - 40.0).clamp(200.0, 460.0);
        let nx = ((vw - nw) * 0.5).floor();
        let ny = if pm.show_ui { vh - 102.0 } else { vh - 46.0 };
        let nr = UiRect::new(nx, ny, nw, 28.0);
        dl.panel(
            nr,
            UiColor::rgba(14, 42, 24, 232),
            UiColor::rgba(92, 224, 134, 240),
        );
        dl.text_clipped(
            UiFontId::Mono8x16,
            nr.x + nr.w * 0.5,
            nr.y + 6.0,
            1.0,
            UiColor::rgba(185, 252, 204, 255),
            TextAlign::Center,
            nr.w - 16.0,
            notice,
        );
    }

    if !pm.show_ui {
        return;
    }

    let bar_h = 56.0;
    let bar_w = (vw - 24.0).clamp(320.0, 1140.0);
    let bx = ((vw - bar_w) * 0.5).floor();
    let by = (vh - bar_h - 12.0).max(8.0).floor();
    let bar = UiRect::new(bx, by, bar_w, bar_h);
    dl.panel(
        bar,
        UiColor::rgba(12, 16, 22, 224),
        UiColor::rgba(82, 168, 120, 220),
    );

    let total_mins = (pm.hour.rem_euclid(24.0) * 60.0).round() as u32 % (24 * 60);
    let hh = total_mins / 60;
    let mm = total_mins % 60;
    let grid_lbl = if pm.show_grid { "Вкл" } else { "Выкл" };
    let line1 = format!(
        "ФОТОРЕЖИМ [F7/Esc]  |  Время: {hh:02}:{mm:02} (,/.)  |  Погода: {}% (-/=)  |  FOV: {:.2} ([/]/Колесо)  |  Крен: {:+.0}° (Q/E)  |  Сетка: {grid_lbl} (G)",
        pm.weather_pct, pm.fov_xpyramid, pm.roll_deg
    );
    let line2 = "WASD/Space/C: полёт  |  ЛКМ/ПКМ: обзор  |  Shift/Alt: скорость  |  H: скрыть UI  |  R: сброс  |  Enter/F6: снимок 100%";

    dl.text_clipped(
        UiFontId::Mono8x16,
        bar.x + 12.0,
        bar.y + 8.0,
        1.0,
        UiColor::rgba(220, 246, 228, 255),
        TextAlign::Left,
        bar.w - 24.0,
        line1,
    );
    dl.text_clipped(
        UiFontId::Mono8x16,
        bar.x + 12.0,
        bar.y + 30.0,
        1.0,
        UiColor::rgba(165, 188, 205, 255),
        TextAlign::Left,
        bar.w - 24.0,
        line2,
    );
}
