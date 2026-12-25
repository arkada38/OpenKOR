//! Strict 1:1 retail `COMMON/esc16.RES` in-game economy, communication, station,
//! and end-of-game screens (`ShellRefuelScreen`, `ShellColumnsScreen`,
//! `ShellExchangeScreen`, `ShellRadioScreen`, `ShellDealerScreen`, `ShellViewerScreen`).

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiImageRef, UiRect};
use crate::hud::{
    HudSnapshot, TopHudConfig, draw_car_list_rows, draw_hud_lights, top_dash_bar_layout_ex,
};
use crate::input::{GamepadNav, UiAction, UiKey};
use crate::menus::{MenuPointerState, esc_sidebar_transform};
use crate::mess::MessTable;
use crate::widgets::HeldListScroll;

/// Exact retail CB Radio truck-order preview mask prefixes (27 models).
pub const CB_TRUCK_MASK_PREFIXES: [&str; 27] = [
    "Daf",
    "Freightliner",
    "International",
    "Kamaz",
    "Kenworth",
    "Mack",
    "Mercedes",
    "Peterbilt",
    "Renault",
    "Scania",
    "Storm",
    "Volvo",
    "Zil",
    "DafR",
    "Sobol",
    "KamazR",
    "MercedesR",
    "RenaultR",
    "ScaniaR",
    "StormR",
    "VolvoR",
    "ZilR",
    "BmwM5",
    "Patrol",
    "Gazelle",
    "Toyota",
    "Cayman",
];

/// Retail `g_doOffers675c50` (`4×4` offer bitmasks per CB Radio variant `0..=3`).
const CB_OFFER_MASKS: [[i32; 4]; 4] = [
    [1, 2, 4, -1],
    [8, 4, 4, -1],
    [32, 16, -1, -1],
    [64, 64, -1, -1],
];

/// Live Filling Station snapshot (`ShellRefuelScreen`, `BackGas.txr`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GasStationSnapshot {
    pub fuel_liters: f32,
    pub tank_cap: f32,
    pub price_per_liter: f32,
    pub cash: i32,
    pub in_gas_zone: bool,
    pub stopped: bool,
}

/// Live Service Station snapshot (`ShellColumnsScreen`, `BackService.txr`).
#[derive(Debug, Clone, PartialEq)]
pub struct ServiceScreenSnapshot {
    pub vehicle_name: String,
    pub cash: i32,
    pub in_service_zone: bool,
    pub stopped: bool,
    pub upgrade_available: [bool; 19],
    pub upgrade_installed: [bool; 19],
    pub upgrade_prices: [i32; 19],
    pub repair_prices: [i32; 7],
    pub used_car_surcharge: i32,
    pub has_used_car_flag: bool,
}

impl Default for ServiceScreenSnapshot {
    fn default() -> Self {
        Self {
            vehicle_name: String::new(),
            cash: 0,
            in_service_zone: false,
            stopped: false,
            upgrade_available: [false; 19],
            upgrade_installed: [false; 19],
            upgrade_prices: [-1; 19],
            repair_prices: [-1; 7],
            used_car_surcharge: 0,
            has_used_car_flag: false,
        }
    }
}

/// One hired driver row in F4 Company / Exchange (`BackMy.txr`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExchangeDriverRow {
    pub player_id: u32,
    pub name: String,
    pub skill_norm: f32,
    pub profit: i32,
    pub vehicle_name: String,
    pub photo_idx: i32,
    pub can_swap: bool,
}

/// Complete F4 Company / Exchange snapshot (`ShellExchangeScreen`, `BackMy.txr`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExchangeScreenSnapshot {
    pub total_capital: i32,
    pub cash: i32,
    pub assets: i32,
    pub max_bar_value: f64,
    pub licences: i32,
    pub company_logo_idx: i32,
    pub is_licensed: bool,
    pub drivers: Vec<ExchangeDriverRow>,
}

/// One scanned CB Radio target class (`CbRadio_Open`, `game_shell.cpp:8766-8808`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CbTargetSnapshot {
    pub class_idx: usize,
    pub variant: u8,
    pub player_id: u32,
    pub name: String,
    pub portrait_idx: i32,
    pub is_female: bool,
    pub offer_disabled: [bool; 4],
    pub offer_refusal_flag: [bool; 4],
    pub offer_prices: [i32; 4],
    pub can_order_truck: bool,
}

/// Prepared CB Radio custom truck order preview (`BackF5tru.msk`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CbVehicleOrderSnapshot {
    pub model_idx: usize,
    pub color_idx: usize,
    pub total_models: usize,
    pub total_colors: usize,
    pub mask_name: String,
    pub preview_vfs_path: Option<String>,
    pub model_display_name: String,
    /// Retail `ShellDealerInfo::d32` (engine power hp, `Dealer_Draw:7101`).
    pub power_hp: i32,
    /// Retail `ShellDealerInfo::price` (payload capacity kg, `Dealer_Draw:7103`).
    pub payload_kg: i32,
    pub location: String,
    pub order_fee: i32,
}

/// Retail `ShellViewerScreen` end-of-game mode (`Shell_SetMode`, `game_shell.cpp:5569-5633`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndGameMode {
    /// Mode `0` — Truck wrecked or drowned (`m_16\BackLoose2.txr`).
    Wrecked,
    /// Mode `1` — AI competitor won (`m_16\BackLoose1.txr`).
    AiWin,
    /// Mode `2` — Player won / King of the Road (`m_16\BackWin.txr`).
    PlayerWin,
    /// Mode `5` — Bankruptcy (`m_16\BackLoose5.txr`).
    Bankrupt,
    /// Multiplayer Ring/Trial win (`m_16\BackWin1.txr`).
    MpRaceWin,
    /// Multiplayer Ring/Trial loss (`m_16\BackLoose3.txr`).
    MpRaceLose,
    /// Multiplayer Truckball win (`m_16\BackWin2.txr`).
    MpTballWin,
    /// Multiplayer Truckball loss (`m_16\BackLoose4.txr`).
    MpTballLose,
}

impl EndGameMode {
    #[must_use]
    pub const fn is_multiplayer(self) -> bool {
        matches!(
            self,
            Self::MpRaceWin | Self::MpRaceLose | Self::MpTballWin | Self::MpTballLose
        )
    }
}

/// Active retail in-game modal economy / radio / station / end-game screen.
#[derive(Debug, Clone, PartialEq)]
pub enum EconomyDialog {
    /// Filling Station (`ShellRefuelScreen`, `m_16\BackGas.txr`, live 3D world + parked cab).
    Refuel {
        initial_liters: f32,
        target_pct: i16,
        remaining_to_pump: f32,
        pumped_liters: f32,
        pumping: bool,
        dragging_slider: bool,
    },
    /// Service Station (`ShellColumnsScreen`, `m_16\BackService.txr`, live 3D world + parked cab).
    Service {
        selected_upgrades: [bool; 19],
        all_upgrades: bool,
        selected_repairs: [bool; 7],
        all_repairs: bool,
    },
    /// F4 Company / Hired Drivers / Vehicle Exchange (`ShellExchangeScreen`, `m_16\BackMy.txr`, frozen).
    Exchange {
        selected_idx: usize,
        scroll_offset: usize,
        driver_count: usize,
        dragging_scroll: bool,
    },
    /// F5 CB Radio Target Selector (`ShellRadioScreen`, `m_16\BackF5cbradio.msk`, frozen).
    CbRadio { selected_cls: usize },
    /// F5 CB Radio Conversation & Truck Order (`ShellDealerScreen`, `m_16\BackF5{pol,maf,opp,nei,tru}.msk`, frozen).
    CbConversation {
        target: CbTargetSnapshot,
        /// Retail `i372`: `0` greeting, `1` ask, `2` confirm, `3` truck picker, `4` refusal,
        /// `12/13/14` partner reply voice, `22/23/24` player voice.
        state: u8,
        state_timer_ms: f64,
        active_offer_idx: usize,
        active_offer_mask: u32,
        active_offer_price: i32,
        used_ask_buttons: [bool; 4],
        truck_model_idx: usize,
        truck_color_idx: usize,
        nav_idx: Option<usize>,
    },
    /// End-of-Game Fullscreen Viewer (`ShellViewerScreen`, `BackWin`/`BackLoose{1,2,5}`).
    EndGame { mode: EndGameMode, selected: usize },
}

impl EconomyDialog {
    /// Creates a new Filling Station modal pre-initialized to current fuel percentage.
    #[must_use]
    pub fn open_refuel(gas: &GasStationSnapshot) -> Self {
        let cap = gas.tank_cap.max(1.0);
        let init_pct = ((gas.fuel_liters / cap) * 100.0).round().clamp(0.0, 100.0) as i16;
        Self::Refuel {
            initial_liters: gas.fuel_liters.clamp(0.0, cap),
            target_pct: init_pct,
            remaining_to_pump: 0.0,
            pumped_liters: 0.0,
            pumping: false,
            dragging_slider: false,
        }
    }

    /// Creates a new Service Station modal (`ShellColumnsScreen`).
    #[must_use]
    pub fn open_service() -> Self {
        Self::Service {
            selected_upgrades: [false; 19],
            all_upgrades: false,
            selected_repairs: [false; 7],
            all_repairs: false,
        }
    }

    /// Creates a new F4 Company / Exchange modal (`ShellExchangeScreen`).
    #[must_use]
    pub fn open_exchange() -> Self {
        Self::Exchange {
            selected_idx: 0,
            scroll_offset: 0,
            driver_count: 0,
            dragging_scroll: false,
        }
    }

    /// Creates a new F5 CB Radio channel selector (`ShellRadioScreen`), preselecting the first found class.
    #[must_use]
    pub fn open_cb_radio(targets: &[Option<CbTargetSnapshot>; 5]) -> Self {
        let first = targets.iter().position(Option::is_some).unwrap_or(0);
        Self::CbRadio {
            selected_cls: first,
        }
    }

    /// Creates a new End-of-Game viewer (`ShellViewerScreen`).
    #[must_use]
    pub const fn open_end_game(mode: EndGameMode) -> Self {
        Self::EndGame { mode, selected: 0 }
    }

    /// Returns `true` when this modal freezes the 3D world behind `GrabbedBackdrop`
    /// (`F4`, `F5`, `CbConversation`, `EndGame`). Returns `false` for live-3D parked-cab
    /// stations (`Refuel`, `Service`).
    #[must_use]
    pub const fn freezes_world_with_backdrop(&self) -> bool {
        matches!(
            self,
            Self::Exchange { .. }
                | Self::CbRadio { .. }
                | Self::CbConversation { .. }
                | Self::EndGame { .. }
        )
    }

    /// Returns `true` for full-screen end-of-game screens that hide the top HUD bar.
    #[must_use]
    pub const fn is_fullscreen_viewer(&self) -> bool {
        matches!(self, Self::EndGame { .. })
    }

    /// Advances animated fuel pumping (`10 L/s`) and CB Radio conversation timers (`3000 ms` greeting/refusal,
    /// voice delays). Returns `(actions, should_close)`.
    pub fn tick(&mut self, dt_ms: f64) -> (Vec<UiAction>, bool) {
        let mut actions = Vec::new();
        match self {
            Self::Refuel {
                initial_liters,
                remaining_to_pump,
                pumped_liters,
                pumping,
                ..
            } => {
                if *pumping {
                    let step = (dt_ms * 0.001 * 10.0) as f32;
                    let delta = step.min(*remaining_to_pump);
                    *remaining_to_pump -= delta;
                    *pumped_liters += delta;
                    if *remaining_to_pump <= 0.001 {
                        *pumping = false;
                        actions.push(UiAction::GasStationFinishPump {
                            initial_liters: *initial_liters,
                            pumped_liters: *pumped_liters,
                        });
                        actions.push(UiAction::LeaveStationCabRestore);
                        return (actions, true);
                    }
                }
            }
            Self::CbConversation {
                target,
                state,
                state_timer_ms,
                truck_model_idx,
                truck_color_idx,
                ..
            } => {
                *state_timer_ms += dt_ms;
                match *state {
                    0 if *state_timer_ms >= 3000.0 => {
                        *state = 1;
                        *state_timer_ms = 0.0;
                    }
                    22..=24 if *state_timer_ms >= 2100.0 => {
                        let next = *state - 10;
                        *state = next;
                        *state_timer_ms = 0.0;
                        // Retail `Dealer_Draw` (`game_shell.cpp:7117-7127`):
                        // `12` (price) -> slot 2 for police/mafia, slot 3 for opponent/driver;
                        // `13` (truck order) -> slot 3 for mafia, slot 5 for driver;
                        // `14` (refusal) -> slot 2 (`oponent2`/`driver2`).
                        let voice_slot = match next {
                            12 => {
                                if target.variant < 2 {
                                    2
                                } else {
                                    3
                                }
                            }
                            13 => {
                                if target.variant == 1 {
                                    3
                                } else {
                                    5
                                }
                            }
                            _ => 2,
                        };
                        actions.push(cb_partner_voice_action(target, voice_slot));
                    }
                    12..=14 if *state_timer_ms >= 1700.0 => {
                        let next = *state - 10;
                        *state = next;
                        *state_timer_ms = 0.0;
                        if next == 3 {
                            actions.push(UiAction::RequestCbVehicleOrderPreview {
                                target_pid: target.player_id,
                                model_idx: *truck_model_idx,
                                color_idx: *truck_color_idx,
                                step_dir: 1,
                            });
                        }
                    }
                    4 if *state_timer_ms >= 3000.0 => {
                        *state = 1;
                        *state_timer_ms = 0.0;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        (actions, false)
    }

    /// Advances held vertical scrollbar arrow repeat (`mup`/`mdown`) in `F4` Exchange.
    pub fn tick_held_scroll(&mut self, dt_ms: f64, ptr: &mut MenuPointerState) {
        if let Self::Exchange {
            scroll_offset,
            driver_count,
            ..
        } = self
            && let Some(held) = ptr.held_list_scroll.as_mut()
            && matches!(held.list_id, 901 | 902)
        {
            let steps = held.advance(dt_ms);
            if steps != 0 {
                let max_off = driver_count.saturating_sub(10);
                if steps < 0 {
                    *scroll_offset = scroll_offset.saturating_sub((-steps) as usize);
                } else {
                    *scroll_offset = (*scroll_offset + steps as usize).min(max_off);
                }
            }
        }
    }

    /// Clears active pointer drag state (used on touch cancellation or focus loss).
    pub fn clear_pointer_drags(&mut self) {
        match self {
            Self::Refuel {
                dragging_slider, ..
            } => *dragging_slider = false,
            Self::Exchange {
                dragging_scroll, ..
            } => *dragging_scroll = false,
            _ => {}
        }
    }

    /// Keyboard / gamepad navigation handler for active retail modal.
    pub fn handle_nav(
        &mut self,
        key: Option<UiKey>,
        pad: Option<GamepadNav>,
        snap: &HudSnapshot,
    ) -> (Vec<UiAction>, bool) {
        let mut actions = Vec::new();
        let cancel = key == Some(UiKey::Escape) || pad == Some(GamepadNav::Cancel);
        let confirm = key == Some(UiKey::Enter) || pad == Some(GamepadNav::Confirm);
        let up = key == Some(UiKey::Up) || pad == Some(GamepadNav::Up);
        let down = key == Some(UiKey::Down) || pad == Some(GamepadNav::Down);
        let left = key == Some(UiKey::Left) || pad == Some(GamepadNav::Left);
        let right = key == Some(UiKey::Right) || pad == Some(GamepadNav::Right);

        match self {
            Self::Refuel {
                initial_liters,
                target_pct,
                remaining_to_pump,
                pumping,
                ..
            } => {
                if cancel {
                    actions.push(UiAction::LeaveStationCabRestore);
                    return (actions, true);
                }
                if !*pumping {
                    if left {
                        *target_pct = (*target_pct - 5).clamp(0, 100);
                    } else if right {
                        *target_pct = (*target_pct + 5).clamp(0, 100);
                    } else if confirm {
                        Self::start_refuel_pump(
                            *initial_liters,
                            *target_pct,
                            &snap.gas_station,
                            remaining_to_pump,
                            pumping,
                            &mut actions,
                        );
                    }
                }
            }
            Self::Service {
                selected_upgrades,
                selected_repairs,
                all_repairs,
                ..
            } => {
                if cancel {
                    actions.push(UiAction::LeaveStationCabRestore);
                    return (actions, true);
                }
                if confirm {
                    actions.push(UiAction::ServiceApplyTransaction {
                        upgrades: *selected_upgrades,
                        repairs: *selected_repairs,
                        all_repairs: *all_repairs,
                    });
                }
            }
            Self::Exchange {
                selected_idx,
                scroll_offset,
                driver_count,
                ..
            } => {
                if cancel || key == Some(UiKey::F4) {
                    return (actions, true);
                }
                let n = snap.exchange.drivers.len();
                *driver_count = n;
                if n > 0 {
                    if *selected_idx >= n {
                        *selected_idx = n - 1;
                    }
                    if up {
                        *selected_idx = selected_idx.saturating_sub(1);
                    } else if down {
                        *selected_idx = (*selected_idx + 1).min(n - 1);
                    }
                    if *selected_idx < *scroll_offset {
                        *scroll_offset = *selected_idx;
                    } else if *selected_idx >= *scroll_offset + 10 {
                        *scroll_offset = *selected_idx - 9;
                    }
                    if confirm
                        && let Some(drv) = snap.exchange.drivers.get(*selected_idx)
                        && drv.can_swap
                    {
                        actions.push(UiAction::SwapVehicleWithDriver {
                            target_pid: drv.player_id,
                        });
                        return (actions, true);
                    }
                }
            }
            Self::CbRadio { selected_cls } => {
                if cancel || key == Some(UiKey::F5) {
                    return (actions, true);
                }
                if left || right || up || down {
                    *selected_cls = next_populated_cb_class(&snap.cb_targets, *selected_cls);
                } else if confirm
                    && let Some(target) = snap.cb_targets.get(*selected_cls).and_then(Clone::clone)
                {
                    actions.push(cb_partner_voice_action(&target, 1));
                    *self = Self::CbConversation {
                        target,
                        state: 0,
                        state_timer_ms: 0.0,
                        active_offer_idx: 0,
                        active_offer_mask: 0,
                        active_offer_price: 0,
                        used_ask_buttons: [false; 4],
                        truck_model_idx: 0,
                        truck_color_idx: 0,
                        nav_idx: None,
                    };
                }
            }
            Self::CbConversation {
                target,
                state,
                used_ask_buttons,
                nav_idx,
                ..
            } => {
                if key == Some(UiKey::F5) {
                    return (actions, true);
                }
                if cancel {
                    if *state == 3 {
                        return self.activate_cb_conversation_control(207, snap);
                    }
                    return (actions, true);
                }
                match *state {
                    1 => {
                        let count = cb_ask_count(target.variant);
                        let enabled_slots: Vec<usize> = (0..count)
                            .filter(|&i| !target.offer_disabled[i] && !used_ask_buttons[i])
                            .collect();
                        if !enabled_slots.is_empty() {
                            if up {
                                let next = match nav_idx
                                    .and_then(|cur| enabled_slots.iter().position(|&i| i == cur))
                                {
                                    Some(pos) => {
                                        enabled_slots
                                            [(pos + enabled_slots.len() - 1) % enabled_slots.len()]
                                    }
                                    None => *enabled_slots.last().unwrap_or(&0),
                                };
                                *nav_idx = Some(next);
                            } else if down {
                                let next = match nav_idx
                                    .and_then(|cur| enabled_slots.iter().position(|&i| i == cur))
                                {
                                    Some(pos) => enabled_slots[(pos + 1) % enabled_slots.len()],
                                    None => enabled_slots[0],
                                };
                                *nav_idx = Some(next);
                            } else if confirm {
                                let chosen = nav_idx
                                    .filter(|i| enabled_slots.contains(i))
                                    .unwrap_or(enabled_slots[0]);
                                let id = cb_ask_base_id(target.variant) + chosen as i32;
                                return self.activate_cb_conversation_control(id, snap);
                            }
                        }
                    }
                    2 => {
                        if up || down || left || right {
                            let cur = nav_idx.unwrap_or(0).min(1);
                            *nav_idx = Some(1 - cur);
                        } else if confirm {
                            let id = if nav_idx.unwrap_or(0) == 0 { 206 } else { 207 };
                            return self.activate_cb_conversation_control(id, snap);
                        }
                    }
                    3 => {
                        if left {
                            return self.activate_cb_conversation_control(121, snap);
                        } else if right {
                            return self.activate_cb_conversation_control(120, snap);
                        } else if up || down {
                            return self.activate_cb_conversation_control(122, snap);
                        } else if confirm {
                            return self.activate_cb_conversation_control(206, snap);
                        }
                    }
                    _ => {}
                }
            }
            Self::EndGame { mode, selected } => {
                if mode.is_multiplayer() {
                    if cancel {
                        actions.push(UiAction::MpReturnToMainMenu);
                    }
                    return (actions, false);
                }
                let count = if *mode == EndGameMode::PlayerWin {
                    3
                } else {
                    2
                };
                if left {
                    *selected = (*selected + count - 1) % count;
                } else if right || key == Some(UiKey::Tab) {
                    *selected = (*selected + 1) % count;
                } else if confirm {
                    let act = if *mode == EndGameMode::PlayerWin {
                        match *selected {
                            0 => UiAction::RestartGame,
                            1 => UiAction::ContinueAfterWin,
                            _ => UiAction::ReturnToMainMenu,
                        }
                    } else if *selected == 0 {
                        UiAction::RestartGame
                    } else {
                        UiAction::ReturnToMainMenu
                    };
                    actions.push(act);
                    return (actions, true);
                } else if cancel {
                    actions.push(UiAction::ReturnToMainMenu);
                    return (actions, true);
                }
            }
        }
        (actions, false)
    }

    /// Mouse wheel scrolling for F4 hired driver list.
    pub fn handle_wheel(&mut self, delta_y: f32, snap: &HudSnapshot) {
        if let Self::Exchange {
            scroll_offset,
            driver_count,
            ..
        } = self
        {
            *driver_count = snap.exchange.drivers.len();
            let max_off = snap.exchange.drivers.len().saturating_sub(10);
            if delta_y > 0.0 {
                *scroll_offset = scroll_offset.saturating_sub(1);
            } else if delta_y < 0.0 {
                *scroll_offset = (*scroll_offset + 1).min(max_off);
            }
        }
    }

    /// Pointer move handler (tracks gas slider drag and `F4` Exchange scrollbar thumb drag).
    pub fn handle_pointer_move(&mut self, lx: f32, ly: f32, vw: f32, vh: f32) {
        match self {
            Self::Refuel {
                target_pct,
                dragging_slider,
                pumping,
                ..
            } if *dragging_slider && !*pumping => {
                let (s, _, _) = esc_sidebar_transform(vh);
                let gx = vw - 225.0 * s;
                let track_x = gx + 43.0 * s;
                let track_w = (121.0 * s).max(1.0);
                let frac = ((lx - track_x) / track_w).clamp(0.0, 1.0);
                *target_pct = (frac * 100.0).round() as i16;
            }
            Self::Exchange {
                scroll_offset,
                driver_count,
                dragging_scroll,
                ..
            } if *dragging_scroll => {
                let (s, _, oy) = esc_sidebar_transform(vh);
                *scroll_offset = exchange_scroll_offset_from_y(ly, oy, s, *driver_count);
            }
            _ => {}
        }
    }

    /// Pointer press handler (starts slider/scrollbar drag, held scroll repeat, or captures pressed button ID).
    pub fn handle_pointer_press(
        &mut self,
        lx: f32,
        ly: f32,
        vw: f32,
        vh: f32,
        snap: &HudSnapshot,
        ptr: &mut MenuPointerState,
    ) {
        ptr.pos = (lx, ly);
        if let Self::Refuel {
            target_pct,
            dragging_slider,
            pumping,
            ..
        } = self
            && !*pumping
        {
            let (s, _, oy) = esc_sidebar_transform(vh);
            let gx = vw - 225.0 * s;
            let slider_rect = UiRect::new(gx + 37.0 * s, oy + 655.0 * s, 133.0 * s, 22.0 * s);
            if slider_rect.contains(lx, ly) {
                *dragging_slider = true;
                let frac = ((lx - (gx + 43.0 * s)) / (121.0 * s).max(1.0)).clamp(0.0, 1.0);
                *target_pct = (frac * 100.0).round() as i16;
                ptr.pressed_button_id = Some(278);
                return;
            }
        }
        let hit = self.hit_test_control_id(lx, ly, vw, vh, snap);
        if let Self::Exchange {
            scroll_offset,
            driver_count,
            dragging_scroll,
            ..
        } = self
        {
            *driver_count = snap.exchange.drivers.len();
            let max_off = driver_count.saturating_sub(10);
            match hit {
                Some(901) => {
                    *scroll_offset = scroll_offset.saturating_sub(1);
                    ptr.held_list_scroll = Some(HeldListScroll::new(901, -1));
                    ptr.pressed_button_id = Some(901);
                    return;
                }
                Some(902) => {
                    *scroll_offset = (*scroll_offset + 1).min(max_off);
                    ptr.held_list_scroll = Some(HeldListScroll::new(902, 1));
                    ptr.pressed_button_id = Some(902);
                    return;
                }
                Some(903) => {
                    let (s, _, oy) = esc_sidebar_transform(vh);
                    *dragging_scroll = true;
                    *scroll_offset = exchange_scroll_offset_from_y(ly, oy, s, *driver_count);
                    ptr.pressed_button_id = Some(903);
                    return;
                }
                _ => {}
            }
        }
        if hit.is_none() && matches!(self, Self::CbRadio { .. }) {
            let (s, _, _) = esc_sidebar_transform(vh);
            let bx = (vw - 245.0 * s) * 0.5;
            let by = (vh - 435.0 * s) * 0.5;
            if !UiRect::new(bx, by, 245.0 * s, 435.0 * s).contains(lx, ly) {
                ptr.pressed_button_id = Some(-188);
                return;
            }
        }
        ptr.pressed_button_id = hit;
    }

    /// Pointer release handler (activates retail Push/Toggle buttons on release inside bounds).
    pub fn handle_pointer_release(
        &mut self,
        lx: f32,
        ly: f32,
        vw: f32,
        vh: f32,
        snap: &HudSnapshot,
        ptr: &mut MenuPointerState,
    ) -> (Vec<UiAction>, bool) {
        let mut actions = Vec::new();
        let pressed = ptr.pressed_button_id.take();
        ptr.held_list_scroll = None;
        self.clear_pointer_drags();
        let hit = self.hit_test_control_id(lx, ly, vw, vh, snap);
        if hit.is_none() && pressed == Some(-188) && matches!(self, Self::CbRadio { .. }) {
            let (s, _, _) = esc_sidebar_transform(vh);
            let bx = (vw - 245.0 * s) * 0.5;
            let by = (vh - 435.0 * s) * 0.5;
            if !UiRect::new(bx, by, 245.0 * s, 435.0 * s).contains(lx, ly) {
                return (actions, true);
            }
        }
        if hit.is_none() || hit != pressed {
            return (actions, false);
        }
        let id = hit.unwrap_or(0);

        match self {
            Self::Refuel {
                initial_liters,
                target_pct,
                remaining_to_pump,
                pumping,
                ..
            } => match id {
                2 => {
                    actions.push(UiAction::LeaveStationCabRestore);
                    return (actions, true);
                }
                276 if !*pumping => {
                    *target_pct = 100;
                }
                275 if !*pumping => {
                    Self::start_refuel_pump(
                        *initial_liters,
                        *target_pct,
                        &snap.gas_station,
                        remaining_to_pump,
                        pumping,
                        &mut actions,
                    );
                }
                _ => {}
            },
            Self::Service {
                selected_upgrades,
                all_upgrades,
                selected_repairs,
                all_repairs,
            } => match id {
                2 => {
                    actions.push(UiAction::LeaveStationCabRestore);
                    return (actions, true);
                }
                279 => {
                    actions.push(UiAction::ServiceApplyTransaction {
                        upgrades: *selected_upgrades,
                        repairs: *selected_repairs,
                        all_repairs: *all_repairs,
                    });
                }
                // 20 Upgrade checkboxes (`217..=255` odd)
                217..=255 if id % 2 == 1 => {
                    let k = ((id - 217) / 2) as usize;
                    if k == 19 {
                        *all_upgrades = !*all_upgrades;
                        for (idx, sel) in selected_upgrades.iter_mut().enumerate() {
                            if idx == 10 {
                                // Retail `ServiceScreen_Command`: "Select All" skips k=10 so tire k=9 wins.
                                *sel = false;
                            } else if snap.service_screen.upgrade_available[idx] {
                                *sel = *all_upgrades;
                            }
                        }
                    } else if k < 19 && snap.service_screen.upgrade_available[k] {
                        selected_upgrades[k] = !selected_upgrades[k];
                        if selected_upgrades[k] && k == 9 {
                            selected_upgrades[10] = false;
                        } else if selected_upgrades[k] && k == 10 {
                            selected_upgrades[9] = false;
                        }
                        if !selected_upgrades[k] {
                            *all_upgrades = false;
                        }
                    }
                }
                // 8 Repair checkboxes (`257..=271` odd)
                257..=271 if id % 2 == 1 => {
                    let i = ((id - 257) / 2) as usize;
                    if i == 7 {
                        *all_repairs = !*all_repairs;
                        for (idx, sel) in selected_repairs.iter_mut().enumerate() {
                            if snap.service_screen.repair_prices[idx] >= 0 {
                                *sel = *all_repairs;
                            }
                        }
                    } else if i < 7 && snap.service_screen.repair_prices[i] >= 0 {
                        selected_repairs[i] = !selected_repairs[i];
                        if !selected_repairs[i] {
                            *all_repairs = false;
                        }
                    }
                }
                _ => {}
            },
            Self::Exchange {
                selected_idx,
                scroll_offset,
                driver_count,
                ..
            } => match id {
                186 => {
                    if let Some(drv) = snap.exchange.drivers.get(*selected_idx) {
                        actions.push(UiAction::FireHiredDriver {
                            target_pid: drv.player_id,
                        });
                        let remaining = snap.exchange.drivers.len().saturating_sub(1);
                        *driver_count = remaining;
                        if *selected_idx >= remaining {
                            *selected_idx = remaining.saturating_sub(1);
                        }
                        *scroll_offset = (*scroll_offset).min(remaining.saturating_sub(10));
                    }
                }
                185 => {
                    if let Some(drv) = snap.exchange.drivers.get(*selected_idx)
                        && drv.can_swap
                    {
                        actions.push(UiAction::SwapVehicleWithDriver {
                            target_pid: drv.player_id,
                        });
                        return (actions, true);
                    }
                }
                // `901`/`902`/`903` already applied on press/hold/drag.
                1000..=1009 => {
                    let row = *scroll_offset + (id - 1000) as usize;
                    if row < snap.exchange.drivers.len() {
                        *selected_idx = row;
                    }
                }
                _ => {}
            },
            Self::CbRadio { selected_cls } => match id {
                188 => {
                    *selected_cls = next_populated_cb_class(&snap.cb_targets, *selected_cls);
                }
                189 => {
                    if let Some(target) = snap.cb_targets.get(*selected_cls).and_then(Clone::clone)
                    {
                        actions.push(cb_partner_voice_action(&target, 1));
                        *self = Self::CbConversation {
                            target,
                            state: 0,
                            state_timer_ms: 0.0,
                            active_offer_idx: 0,
                            active_offer_mask: 0,
                            active_offer_price: 0,
                            used_ask_buttons: [false; 4],
                            truck_model_idx: 0,
                            truck_color_idx: 0,
                            nav_idx: None,
                        };
                    }
                }
                _ => {}
            },
            Self::CbConversation { .. } => {
                return self.activate_cb_conversation_control(id, snap);
            }
            Self::EndGame { .. } => match id {
                163 => {
                    actions.push(UiAction::ReturnToMainMenu);
                    return (actions, true);
                }
                168 => {
                    actions.push(UiAction::RestartGame);
                    return (actions, true);
                }
                172 => {
                    actions.push(UiAction::ContinueAfterWin);
                    return (actions, true);
                }
                _ => {}
            },
        }
        (actions, false)
    }

    fn activate_cb_conversation_control(
        &mut self,
        id: i32,
        snap: &HudSnapshot,
    ) -> (Vec<UiAction>, bool) {
        let mut actions = Vec::new();
        let Self::CbConversation {
            target,
            state,
            state_timer_ms,
            active_offer_idx,
            active_offer_mask,
            active_offer_price,
            used_ask_buttons,
            truck_model_idx,
            truck_color_idx,
            nav_idx,
        } = self
        else {
            return (actions, false);
        };
        match (*state, id) {
            (1, 190..=205) => {
                let base = cb_ask_base_id(target.variant);
                if id >= base && (id - base) < cb_ask_count(target.variant) as i32 {
                    let idx = (id - base) as usize;
                    if target.offer_disabled[idx] || used_ask_buttons[idx] {
                        return (actions, false);
                    }
                    let mask = CB_OFFER_MASKS[target.variant as usize][idx];
                    used_ask_buttons[idx] = true;
                    let (first, _) = cb_player_voice_base(target.variant);
                    actions.push(cb_player_voice_action(first + idx, snap.player_is_female));
                    if mask < 0 {
                        return (actions, true);
                    }
                    let is_truck_order =
                        (target.variant == 1 && idx == 2) || (target.variant == 3 && idx == 1);
                    if is_truck_order {
                        *active_offer_idx = idx;
                        *state = 23;
                        *state_timer_ms = 0.0;
                    } else if target.offer_refusal_flag[idx] {
                        if target.variant == 0 {
                            // Police immediate accept/offer
                            actions.push(UiAction::ExecuteCbOffer {
                                target_pid: target.player_id,
                                offer_mask: mask as u32,
                            });
                            return (actions, true);
                        }
                        *state = 24;
                        *state_timer_ms = 0.0;
                    } else {
                        *active_offer_idx = idx;
                        *active_offer_mask = mask as u32;
                        *active_offer_price = target.offer_prices[idx];
                        *nav_idx = None;
                        *state = 22;
                        *state_timer_ms = 0.0;
                    }
                }
            }
            (2, 206) => {
                let (first, step) = cb_player_voice_base(target.variant);
                actions.push(cb_player_voice_action(first + step, snap.player_is_female));
                if target.variant == 3 && *active_offer_idx == 0 {
                    actions.push(UiAction::ExecuteCbRoadsideRepair);
                } else {
                    actions.push(UiAction::ExecuteCbOffer {
                        target_pid: target.player_id,
                        offer_mask: *active_offer_mask,
                    });
                }
                if *active_offer_mask == 16 {
                    return (actions, true);
                }
                *state = 1;
                *state_timer_ms = 0.0;
                *nav_idx = None;
            }
            (2, 207) => {
                let (first, step) = cb_player_voice_base(target.variant);
                actions.push(cb_player_voice_action(
                    first + step + 1,
                    snap.player_is_female,
                ));
                if target.variant == 0 {
                    return (actions, true);
                }
                *state = 1;
                *state_timer_ms = 0.0;
                *nav_idx = None;
            }
            (3, 121) => {
                let total_models = snap
                    .cb_vehicle_order
                    .as_ref()
                    .map_or(27, |o| o.total_models.max(27));
                *truck_model_idx = (*truck_model_idx + total_models - 1) % total_models;
                actions.push(UiAction::RequestCbVehicleOrderPreview {
                    target_pid: target.player_id,
                    model_idx: *truck_model_idx,
                    color_idx: *truck_color_idx,
                    step_dir: -1,
                });
            }
            (3, 120) => {
                let total_models = snap
                    .cb_vehicle_order
                    .as_ref()
                    .map_or(27, |o| o.total_models.max(27));
                *truck_model_idx = (*truck_model_idx + 1) % total_models;
                actions.push(UiAction::RequestCbVehicleOrderPreview {
                    target_pid: target.player_id,
                    model_idx: *truck_model_idx,
                    color_idx: *truck_color_idx,
                    step_dir: 1,
                });
            }
            (3, 122) => {
                let total_colors = snap
                    .cb_vehicle_order
                    .as_ref()
                    .map_or(4, |o| o.total_colors.max(1));
                *truck_color_idx = (*truck_color_idx + 1) % total_colors;
                actions.push(UiAction::RequestCbVehicleOrderPreview {
                    target_pid: target.player_id,
                    model_idx: *truck_model_idx,
                    color_idx: *truck_color_idx,
                    step_dir: 1,
                });
            }
            (3, 206) => {
                if let Some(ord) = snap.cb_vehicle_order.as_ref() {
                    actions.push(cb_player_voice_action(23, snap.player_is_female));
                    actions.push(UiAction::ExecuteCbOrderVehicle {
                        target_pid: target.player_id,
                        model_idx: ord.model_idx,
                        color_idx: ord.color_idx,
                    });
                    // Retail `BribeDialog_Command` (`game_shell.cpp:8706-8726`): `Bd_Back(s)`
                    // returns to the offer menu (`state = 1`) rather than closing the dialog.
                    *state = 1;
                    *state_timer_ms = 0.0;
                    *nav_idx = None;
                }
            }
            (3, 207) => {
                actions.push(cb_player_voice_action(24, snap.player_is_female));
                *state = 1;
                *state_timer_ms = 0.0;
                *nav_idx = None;
            }
            _ => {}
        }
        (actions, false)
    }

    fn start_refuel_pump(
        initial_liters: f32,
        target_pct: i16,
        gas: &GasStationSnapshot,
        remaining_to_pump: &mut f32,
        pumping: &mut bool,
        actions: &mut Vec<UiAction>,
    ) {
        let cap = gas.tank_cap.max(1.0);
        let desired = (f32::from(target_pct) * cap * 0.01 - initial_liters).max(0.0);
        let price = gas.price_per_liter.max(0.5);
        let max_afford = ((gas.cash.max(0) as f32) / price - 0.5).max(0.0);
        let to_pump = desired.min(max_afford);
        if to_pump > 0.05 {
            *remaining_to_pump = to_pump;
            *pumping = true;
            actions.push(UiAction::GasStationStartPump);
        }
    }

    /// Hit-tests interactive control ID under logical pointer `(lx, ly)`.
    #[must_use]
    pub fn hit_test_control_id(
        &self,
        lx: f32,
        ly: f32,
        vw: f32,
        vh: f32,
        snap: &HudSnapshot,
    ) -> Option<i32> {
        let (s, _, oy) = esc_sidebar_transform(vh);
        match self {
            Self::Refuel { pumping, .. } => {
                let gx = vw - 225.0 * s;
                let r_canc = UiRect::new(gx + 123.0 * s, oy + 755.0 * s, 80.0 * s, 30.0 * s);
                if r_canc.contains(lx, ly) {
                    return Some(2);
                }
                if !*pumping {
                    let r_pay = UiRect::new(gx + 52.0 * s, oy + 755.0 * s, 70.0 * s, 30.0 * s);
                    if r_pay.contains(lx, ly) {
                        return Some(275);
                    }
                    let r_full = UiRect::new(gx + 175.0 * s, oy + 655.0 * s, 21.0 * s, 21.0 * s);
                    if r_full.contains(lx, ly) {
                        return Some(276);
                    }
                    let r_sl = UiRect::new(gx + 37.0 * s, oy + 655.0 * s, 133.0 * s, 22.0 * s);
                    if r_sl.contains(lx, ly) {
                        return Some(278);
                    }
                }
                None
            }
            Self::Service { .. } => {
                let sx = vw - 640.0 * s;
                if UiRect::new(sx + 209.0 * s, oy + 800.0 * s, 130.0 * s, 30.0 * s).contains(lx, ly)
                {
                    return Some(279);
                }
                if UiRect::new(sx + 349.0 * s, oy + 800.0 * s, 130.0 * s, 30.0 * s).contains(lx, ly)
                {
                    return Some(2);
                }
                let svc = &snap.service_screen;
                for k in 0..20usize {
                    if svc.upgrade_available.get(k).is_some_and(|&avail| !avail) {
                        continue;
                    }
                    let (cx, cy) = service_upgrade_checkbox_pos(k);
                    let r = UiRect::new(
                        sx + (231.0 + cx) * s,
                        oy + (613.0 + cy) * s,
                        19.0 * s,
                        17.0 * s,
                    );
                    if r.contains(lx, ly) {
                        return Some(217 + (k as i32) * 2);
                    }
                }
                for i in 0..8usize {
                    if svc.repair_prices.get(i).is_some_and(|&p| p <= 0) {
                        continue;
                    }
                    let (cx, cy) = service_repair_checkbox_pos(i);
                    let r = UiRect::new(
                        sx + (412.0 + cx) * s,
                        oy + (481.0 + cy) * s,
                        19.0 * s,
                        17.0 * s,
                    );
                    if r.contains(lx, ly) {
                        return Some(257 + (i as i32) * 2);
                    }
                }
                None
            }
            Self::Exchange {
                selected_idx,
                scroll_offset,
                ..
            } => {
                let drivers = &snap.exchange.drivers;
                let selected_drv = drivers.get(*selected_idx);
                if selected_drv.is_some()
                    && UiRect::new(85.0 * s, oy + 774.0 * s, 100.0 * s, 30.0 * s).contains(lx, ly)
                {
                    return Some(186);
                }
                if selected_drv.is_some_and(|d| d.can_swap)
                    && UiRect::new(186.0 * s, oy + 774.0 * s, 166.0 * s, 30.0 * s).contains(lx, ly)
                {
                    return Some(185);
                }
                if *scroll_offset > 0
                    && UiRect::new(339.0 * s, oy + 525.0 * s, 21.0 * s, 20.0 * s).contains(lx, ly)
                {
                    return Some(901);
                }
                if *scroll_offset + 10 < drivers.len()
                    && UiRect::new(339.0 * s, oy + 724.0 * s, 21.0 * s, 20.0 * s).contains(lx, ly)
                {
                    return Some(902);
                }
                if drivers.len() > 10
                    && UiRect::new(339.0 * s, oy + 545.0 * s, 21.0 * s, 179.0 * s).contains(lx, ly)
                {
                    return Some(903);
                }
                for row in 0..10usize {
                    if *scroll_offset + row >= drivers.len() {
                        break;
                    }
                    let r = UiRect::new(
                        20.0 * s,
                        oy + (545.0 + row as f32 * 20.0) * s,
                        315.0 * s,
                        20.0 * s,
                    );
                    if r.contains(lx, ly) {
                        return Some(1000 + row as i32);
                    }
                }
                None
            }
            Self::CbRadio { .. } => {
                if !snap.cb_targets.iter().any(Option::is_some) {
                    return None;
                }
                let bx = (vw - 245.0 * s) * 0.5;
                let by = (vh - 435.0 * s) * 0.5;
                if UiRect::new(bx + 30.0 * s, by + 135.0 * s, 99.0 * s, 36.0 * s).contains(lx, ly) {
                    return Some(188);
                }
                if UiRect::new(bx + 137.0 * s, by + 146.0 * s, 84.0 * s, 84.0 * s).contains(lx, ly)
                {
                    return Some(189);
                }
                None
            }
            Self::CbConversation {
                target,
                state,
                used_ask_buttons,
                ..
            } => {
                let bx = (vw - 280.0 * s) * 0.5;
                let by = (vh - 405.0 * s) * 0.5;
                match *state {
                    1 => {
                        let count = cb_ask_count(target.variant);
                        let base = cb_ask_base_id(target.variant);
                        for i in 0..count {
                            if target.offer_disabled[i] || used_ask_buttons[i] {
                                continue;
                            }
                            let r = UiRect::new(
                                bx + 11.0 * s,
                                by + (205.0 + i as f32 * 45.0) * s,
                                258.0 * s,
                                44.0 * s,
                            );
                            if r.contains(lx, ly) {
                                return Some(base + i as i32);
                            }
                        }
                        None
                    }
                    2 => {
                        if UiRect::new(bx + 11.0 * s, by + 250.0 * s, 258.0 * s, 44.0 * s)
                            .contains(lx, ly)
                        {
                            return Some(206);
                        }
                        if UiRect::new(bx + 11.0 * s, by + 295.0 * s, 258.0 * s, 44.0 * s)
                            .contains(lx, ly)
                        {
                            return Some(207);
                        }
                        None
                    }
                    3 => {
                        if snap.cb_vehicle_order.is_some()
                            && UiRect::new(bx + 59.0 * s, by + 356.0 * s, 80.0 * s, 30.0 * s)
                                .contains(lx, ly)
                        {
                            return Some(206);
                        }
                        if UiRect::new(bx + 141.0 * s, by + 356.0 * s, 80.0 * s, 30.0 * s)
                            .contains(lx, ly)
                        {
                            return Some(207);
                        }
                        if UiRect::new(bx + 35.0 * s, by + 84.0 * s, 20.0 * s, 30.0 * s)
                            .contains(lx, ly)
                        {
                            return Some(121);
                        }
                        if UiRect::new(bx + 225.0 * s, by + 84.0 * s, 20.0 * s, 30.0 * s)
                            .contains(lx, ly)
                        {
                            return Some(120);
                        }
                        if UiRect::new(bx + 106.0 * s, by + 186.0 * s, 68.0 * s, 30.0 * s)
                            .contains(lx, ly)
                        {
                            return Some(122);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Self::EndGame { mode, .. } => {
                if mode.is_multiplayer() {
                    return None;
                }
                // Retail `ShellViewer51eea0_Construct` (`game_shell.cpp:3545-3563`):
                // `Ctl_AddChildTo` prepends so `o_rest`/`ow_rest` (`168`) lays out on the LEFT
                // (`x = 589`), `ow_cont` (`172`) in the middle (`x = 734`), and `o_main`/`ow_main`
                // (`163`) on the RIGHT (`x = 879`).
                let (es, ex, ey) = endgame_backdrop_transform(vw, vh);
                if *mode == EndGameMode::PlayerWin {
                    if UiRect::new(ex + 589.0 * es, ey + 687.0 * es, 130.0 * es, 30.0 * es)
                        .contains(lx, ly)
                    {
                        return Some(168);
                    }
                    if UiRect::new(ex + 734.0 * es, ey + 687.0 * es, 130.0 * es, 30.0 * es)
                        .contains(lx, ly)
                    {
                        return Some(172);
                    }
                    if UiRect::new(ex + 879.0 * es, ey + 687.0 * es, 130.0 * es, 30.0 * es)
                        .contains(lx, ly)
                    {
                        return Some(163);
                    }
                } else {
                    if UiRect::new(ex + 589.0 * es, ey + 687.0 * es, 130.0 * es, 30.0 * es)
                        .contains(lx, ly)
                    {
                        return Some(168);
                    }
                    if UiRect::new(ex + 879.0 * es, ey + 687.0 * es, 130.0 * es, 30.0 * es)
                        .contains(lx, ly)
                    {
                        return Some(163);
                    }
                }
                let _ = snap;
                None
            }
        }
    }

    /// Resolves the retail `MessTable` tooltip control ID under `(lx, ly)`.
    /// Differs from [`Self::hit_test_control_id`] in two retail ways:
    /// - Service Station still explains unavailable/installed upgrade & repair slots on hover.
    /// - `F4` Exchange maps hired-driver rows and its scrollbar to retail ID `187` (`mess[213]`),
    ///   never returning `1000..=1009` (which `TooltipTracker` maps to `Controls` rebind hint `170`).
    #[must_use]
    pub fn tooltip_control_id(
        &self,
        lx: f32,
        ly: f32,
        vw: f32,
        vh: f32,
        snap: &HudSnapshot,
    ) -> Option<i32> {
        let (s, _, oy) = esc_sidebar_transform(vh);
        match self {
            Self::Service { .. } => {
                if let Some(id) = self.hit_test_control_id(lx, ly, vw, vh, snap) {
                    return Some(id);
                }
                let sx = vw - 640.0 * s;
                for k in 0..20usize {
                    let (cx, cy) = service_upgrade_checkbox_pos(k);
                    if UiRect::new(
                        sx + (231.0 + cx) * s,
                        oy + (613.0 + cy) * s,
                        19.0 * s,
                        17.0 * s,
                    )
                    .contains(lx, ly)
                    {
                        return Some(217 + (k as i32) * 2);
                    }
                }
                for i in 0..8usize {
                    let (cx, cy) = service_repair_checkbox_pos(i);
                    if UiRect::new(
                        sx + (412.0 + cx) * s,
                        oy + (481.0 + cy) * s,
                        19.0 * s,
                        17.0 * s,
                    )
                    .contains(lx, ly)
                    {
                        return Some(257 + (i as i32) * 2);
                    }
                }
                None
            }
            Self::Exchange { .. } => match self.hit_test_control_id(lx, ly, vw, vh, snap) {
                Some(901..=903 | 1000..=1009) => Some(187),
                other => other,
            },
            _ => self.hit_test_control_id(lx, ly, vw, vh, snap),
        }
    }

    /// Emits exact 1:1 retail `COMMON/esc16.RES` draw commands for the active modal.
    pub fn draw(
        &self,
        dl: &mut UiDrawList,
        snap: &HudSnapshot,
        mess: &MessTable,
        ptr: &MenuPointerState,
    ) {
        self.draw_with_top_hud(dl, snap, mess, ptr, TopHudConfig::default());
    }

    pub(crate) fn draw_with_top_hud(
        &self,
        dl: &mut UiDrawList,
        snap: &HudSnapshot,
        mess: &MessTable,
        ptr: &MenuPointerState,
        top_hud: TopHudConfig,
    ) {
        let (vw, vh) = dl.canvas.size();
        let (s, _, oy) = esc_sidebar_transform(vh);
        let bar_h = top_dash_bar_layout_ex(vw, vh, top_hud).bar_h;
        let hovered = self.hit_test_control_id(ptr.pos.0, ptr.pos.1, vw, vh, snap);
        let pressed = ptr.pressed_button_id;
        let ctx = EconomyDrawCtx {
            snap,
            mess,
            vw,
            vh,
            s,
            oy,
            bar_h,
            hovered,
            pressed,
        };
        match self {
            Self::Refuel { .. } => self.draw_refuel(dl, ctx),
            Self::Service { .. } => self.draw_service(dl, ctx),
            Self::Exchange { .. } => self.draw_exchange(dl, ctx),
            Self::CbRadio { .. } => self.draw_cb_radio(dl, ctx),
            Self::CbConversation { .. } => self.draw_cb_conversation(dl, ctx),
            Self::EndGame { .. } => self.draw_end_game(dl, ctx),
        }
    }

    fn draw_refuel(&self, dl: &mut UiDrawList, ctx: EconomyDrawCtx<'_>) {
        let EconomyDrawCtx {
            snap,
            vw,
            s,
            oy,
            hovered,
            pressed,
            ..
        } = ctx;
        match self {
            Self::Refuel {
                initial_liters,
                target_pct,
                pumped_liters,
                pumping,
                ..
            } => {
                let gx = vw - 225.0 * s;
                dl.image_native(
                    UiImageRef::esc16("m_16\\backgas.txr"),
                    gx,
                    oy,
                    s,
                    false,
                    true,
                );

                let gas = &snap.gas_station;
                let cap = gas.tank_cap.max(1.0);
                let fill_w = (((*initial_liters + *pumped_liters) * 121.0) / cap).clamp(0.0, 121.0);
                dl.rect(
                    UiRect::new(gx + 40.0 * s, oy + 645.0 * s, fill_w * s, 9.0 * s),
                    UiColor::RETAIL_RED,
                );

                // 3 `icon.fon` `+128`-shifted digital counter readouts right-aligned to `gx + 176`.
                let price = gas.price_per_liter.max(0.5);
                let cost_now = price * *pumped_liters;
                for (row_y, val) in [(493.0, cost_now), (543.0, *pumped_liters), (593.0, price)] {
                    let bytes = icon_digital_bytes(val);
                    dl.text_bytes_retail(
                        UiFontId::IconFon,
                        gx + 176.0 * s,
                        oy + row_y * s,
                        s,
                        UiColor::WHITE,
                        TextAlign::Right,
                        None,
                        bytes,
                    );
                }

                // Tank labels and purchase preview (`matrix1.fon`).
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    gx + 39.0 * s,
                    oy + 675.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    "0",
                );
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    gx + 135.0 * s,
                    oy + 675.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    format!("{:4}", cap.round() as i32),
                );

                let delta = (f32::from(*target_pct) * cap * 0.01 - *initial_liters).max(0.0);
                if delta > 0.01 {
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        gx + 75.0 * s,
                        oy + 724.0 * s,
                        s,
                        UiColor::WHITE,
                        TextAlign::Left,
                        None,
                        format!("{delta:3.2}"),
                    );
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        gx + 155.0 * s,
                        oy + 724.0 * s,
                        s,
                        UiColor::WHITE,
                        TextAlign::Left,
                        None,
                        format!("{:3.2}", delta * price),
                    );
                }

                // Fuel target % horizontal slider (`id = 278`): retail `Shell_MakeScrollBar`
                // uses NO `scrb0.msk` background (the groove/ticks are baked into `BackGas.txr`),
                // only drawing `m_16\runner_{p,a,ap}.msk` (`12×22`, `color_key = true`) over `[37..158]`.
                let frac = f32::from(*target_pct).clamp(0.0, 100.0) / 100.0;
                let thumb_x = gx + (37.0 + frac * 121.0) * s;
                let runner_img = if pressed == Some(278) {
                    "m_16\\runner_ap.msk"
                } else if hovered == Some(278) {
                    "m_16\\runner_a.msk"
                } else {
                    "m_16\\runner_p.msk"
                };
                dl.image_native(
                    UiImageRef::esc16(runner_img),
                    thumb_x,
                    oy + 655.0 * s,
                    s,
                    true,
                    true,
                );

                // `gasfull` toggle (`276`), `gaspay` (`275`), `gascanc` (`2`)
                let full_suffix = if *target_pct >= 100 {
                    if hovered == Some(276) { "ap" } else { "pp" }
                } else if hovered == Some(276) {
                    "a"
                } else {
                    "p"
                };
                dl.image_native(
                    UiImageRef::esc16(format!("m_16\\gasfull_{full_suffix}.txr")),
                    gx + 175.0 * s,
                    oy + 655.0 * s,
                    s,
                    false,
                    true,
                );
                ctx.draw_push(dl, 275, "gaspay", gx + 52.0 * s, oy + 755.0 * s, !*pumping);
                ctx.draw_push(dl, 2, "gascanc", gx + 123.0 * s, oy + 755.0 * s, true);
            }

            _ => unreachable!("routed by EconomyDialog::draw_with_top_hud"),
        }
    }

    fn draw_service(&self, dl: &mut UiDrawList, ctx: EconomyDrawCtx<'_>) {
        let EconomyDrawCtx {
            snap,
            vw,
            s,
            oy,
            hovered,
            ..
        } = ctx;
        match self {
            Self::Service {
                selected_upgrades,
                all_upgrades,
                selected_repairs,
                all_repairs,
            } => {
                let sx = vw - 640.0 * s;
                let g_q86 = vw - 224.0 * s;
                dl.image_native(
                    UiImageRef::esc16("m_16\\backservice.txr"),
                    sx,
                    oy,
                    s,
                    false,
                    true,
                );

                // Schematic vehicle lights (`m_16\servtruck.txr` / `servcar.txr` + 21 `up_*`)
                draw_hud_lights(
                    dl,
                    &snap.lights,
                    (g_q86 / s) - 362.0,
                    (oy / s) - 233.0,
                    s,
                    true,
                );

                let svc = &snap.service_screen;
                let mut selected_total = 0i32;
                let mut avail_upgrades_remaining = 0i32;
                for k in 0..19usize {
                    if svc.upgrade_available[k] && svc.upgrade_prices[k] >= 0 {
                        if selected_upgrades[k] {
                            selected_total += svc.upgrade_prices[k];
                        } else if !*all_upgrades && k != 10 {
                            avail_upgrades_remaining += svc.upgrade_prices[k];
                        }
                    }
                }
                let mut avail_repairs_remaining = 0i32;
                for i in 0..7usize {
                    if svc.repair_prices[i] >= 0 {
                        if selected_repairs[i] {
                            selected_total += svc.repair_prices[i];
                        } else if !*all_repairs {
                            avail_repairs_remaining += svc.repair_prices[i];
                        }
                    }
                }
                // Retail `Gsh_Stats_Draw` (`game_shell.cpp:5446`) + `ServiceScreen_Command`
                // (`game_shell.cpp:7256-7285`): hidden used-car surcharge (`Driver_CargoFactor`)
                // is NOT shown in `i376` ("To pay") beforehand; it is only added on Pay (`279`).

                // 20 Upgrade checkboxes (`check_{p,a,ap,pp,n}.txr`) + prices
                for k in 0..20usize {
                    let id = 217 + (k as i32) * 2;
                    let (cx, cy) = service_upgrade_checkbox_pos(k);
                    let already_installed = k < 19 && svc.upgrade_installed[k];
                    let enabled = if k == 19 {
                        true
                    } else {
                        svc.upgrade_available[k]
                    };
                    let checked = if k == 19 {
                        *all_upgrades
                    } else {
                        already_installed || selected_upgrades[k]
                    };
                    let suffix = if already_installed {
                        "pp"
                    } else if !enabled {
                        "n"
                    } else if checked {
                        if hovered == Some(id) { "ap" } else { "pp" }
                    } else if hovered == Some(id) {
                        "a"
                    } else {
                        "p"
                    };
                    dl.image_native(
                        UiImageRef::esc16(format!("m_16\\check_{suffix}.txr")),
                        sx + (231.0 + cx) * s,
                        oy + (613.0 + cy) * s,
                        s,
                        false,
                        true,
                    );
                    let price_val = if k == 19 {
                        avail_upgrades_remaining
                    } else {
                        svc.upgrade_prices[k]
                    };
                    if k == 19 || price_val > 0 {
                        dl.text_retail(
                            UiFontId::Matrix1Fon,
                            g_q86 + (cx - 221.0) * s,
                            oy + (cy + 631.0) * s,
                            s,
                            UiColor::WHITE,
                            TextAlign::Left,
                            None,
                            format!("{price_val:4}"),
                        );
                    }
                }

                // 8 Repair checkboxes (`check_{p,a,ap,pp,ok}.txr`) + prices
                // Retail `ServiceScreen_Open` (`game_shell.cpp:6977-6988`): `i == 7` ("Full repair",
                // id 271) is ALWAYS an active checkbox (never `check_ok.txr`) so hidden used-car
                // overhaul (`0x2000000`) remains selectable even when all 7 visible parts are OK.
                for i in 0..8usize {
                    let id = 257 + (i as i32) * 2;
                    let (cx, cy) = service_repair_checkbox_pos(i);
                    let price_val = if i == 7 {
                        avail_repairs_remaining
                    } else {
                        svc.repair_prices[i]
                    };
                    let enabled = i == 7 || price_val > 0;
                    let checked = if i == 7 {
                        *all_repairs
                    } else {
                        selected_repairs[i]
                    };
                    let suffix = if !enabled {
                        "ok"
                    } else if checked {
                        if hovered == Some(id) { "ap" } else { "pp" }
                    } else if hovered == Some(id) {
                        "a"
                    } else {
                        "p"
                    };
                    dl.image_native(
                        UiImageRef::esc16(format!("m_16\\check_{suffix}.txr")),
                        sx + (412.0 + cx) * s,
                        oy + (481.0 + cy) * s,
                        s,
                        false,
                        true,
                    );
                    if price_val > 0 {
                        dl.text_retail(
                            UiFontId::Matrix1Fon,
                            g_q86 + (cx - 40.0) * s,
                            oy + (cy + 499.0) * s,
                            s,
                            UiColor::WHITE,
                            TextAlign::Left,
                            None,
                            format!("{price_val:4}"),
                        );
                    }
                }

                // Cash, Total, Model Name (`matrix1.fon`, `Gsh_Stats_Draw:5436-5472`)
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    g_q86 - 140.0 * s,
                    oy + 764.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    format!("${}", svc.cash),
                );
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    g_q86 + 40.0 * s,
                    oy + 764.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    format!("${selected_total}"),
                );
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    g_q86 - 300.0 * s,
                    oy + 478.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    &svc.vehicle_name,
                );

                ctx.draw_push(dl, 279, "servpay", sx + 209.0 * s, oy + 800.0 * s, true);
                ctx.draw_push(dl, 2, "servcanc", sx + 349.0 * s, oy + 800.0 * s, true);
            }

            _ => unreachable!("routed by EconomyDialog::draw_with_top_hud"),
        }
    }

    fn draw_exchange(&self, dl: &mut UiDrawList, ctx: EconomyDrawCtx<'_>) {
        let EconomyDrawCtx {
            snap,
            vw,
            vh,
            s,
            oy,
            bar_h,
            pressed,
            ..
        } = ctx;
        match self {
            Self::Exchange {
                selected_idx,
                scroll_offset,
                dragging_scroll,
                ..
            } => {
                dl.set_scissor(Some(UiRect::new(0.0, bar_h, vw, (vh - bar_h).max(1.0))));
                dl.image_native(
                    UiImageRef::esc16("m_16\\backmy.txr"),
                    0.0,
                    oy,
                    s,
                    false,
                    true,
                );

                let ex = &snap.exchange;
                // Company capital & licences
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    208.0 * s,
                    oy + 496.0 * s,
                    s,
                    UiColor::CYAN,
                    TextAlign::Left,
                    None,
                    format!("${}", ex.total_capital),
                );
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    292.0 * s,
                    oy + 496.0 * s,
                    s,
                    UiColor::CYAN,
                    TextAlign::Left,
                    None,
                    ex.licences.to_string(),
                );

                // Cash (red) vs Assets (yellow) split bar (`32..204`, span `172 px`)
                let denom = ex.max_bar_value.max(1.0);
                let bar1 = ((f64::from(ex.cash.max(0)) / denom) * 172.0).clamp(0.0, 172.0) as f32;
                let bar2 = ((f64::from(ex.assets.max(0)) / denom) * 172.0).clamp(0.0, 172.0) as f32;
                if bar1 > 0.5 {
                    dl.rect(
                        UiRect::new(32.0 * s, oy + 479.0 * s, bar1 * s, 19.0 * s),
                        UiColor::RETAIL_RED,
                    );
                }
                if bar2 > 0.5 {
                    dl.rect(
                        UiRect::new((204.0 - bar2) * s, oy + 479.0 * s, bar2 * s, 19.0 * s),
                        UiColor::RETAIL_YELLOW,
                    );
                }
                dl.text_retail(
                    UiFontId::MatrixFon,
                    35.0 * s,
                    oy + 496.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    format!("${}", ex.cash),
                );
                dl.text_retail(
                    UiFontId::MatrixFon,
                    199.0 * s,
                    oy + 496.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Right,
                    None,
                    format!("${}", ex.assets),
                );

                // Licensed company logo (`m_16\icon{1..8}.msk`)
                if ex.is_licensed && (0..8).contains(&ex.company_logo_idx) {
                    dl.image_native(
                        UiImageRef::esc16(format!("m_16\\icon{}.msk", ex.company_logo_idx + 1)),
                        31.0 * s,
                        oy + 420.0 * s,
                        s,
                        true,
                        true,
                    );
                }

                // Visible hired driver rows (10 rows, step 20 px)
                for vis in 0..10usize {
                    let idx = *scroll_offset + vis;
                    let Some(drv) = ex.drivers.get(idx) else {
                        break;
                    };
                    let row_y = 545.0 + vis as f32 * 20.0;
                    let is_sel = idx == *selected_idx;
                    if is_sel {
                        dl.rect(
                            UiRect::new(18.0 * s, oy + row_y * s, 316.0 * s, 19.0 * s),
                            UiColor::rgba(35, 85, 130, 140),
                        );
                    }
                    dl.text_retail(
                        if is_sel {
                            UiFontId::Matrix2Fon
                        } else {
                            UiFontId::Matrix1Fon
                        },
                        20.0 * s,
                        oy + (row_y + 18.0) * s,
                        s,
                        UiColor::WHITE,
                        TextAlign::Left,
                        Some(66.0 * s),
                        &drv.name,
                    );
                    let skill_w = (drv.skill_norm.clamp(0.0, 1.0) * 71.0).max(1.0);
                    dl.rect(
                        UiRect::new(89.0 * s, oy + row_y * s, skill_w * s, 18.0 * s),
                        UiColor::RETAIL_RED,
                    );
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        163.0 * s,
                        oy + (row_y + 18.0) * s,
                        s,
                        UiColor::CYAN,
                        TextAlign::Left,
                        None,
                        format!("${}", drv.profit),
                    );
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        228.0 * s,
                        oy + (row_y + 18.0) * s,
                        s,
                        UiColor::CYAN,
                        TextAlign::Left,
                        Some(105.0 * s),
                        &drv.vehicle_name,
                    );
                }

                // Scrollbar arrows (`mup`/`mdown`) and thumb (`mrun`, `SetupScrollerArrowMasks`)
                let can_up = *scroll_offset > 0;
                let can_down = *scroll_offset + 10 < ex.drivers.len();
                let scrollable = ex.drivers.len() > 10;
                ctx.draw_push(dl, 901, "mup", 339.0 * s, oy + 525.0 * s, can_up);
                let max_off = ex.drivers.len().saturating_sub(10);
                let frac = if max_off == 0 {
                    0.0
                } else {
                    ((*scroll_offset).min(max_off) as f32) / (max_off as f32)
                };
                let thumb_y = oy + (545.0 + frac * 159.0) * s;
                let thumb_suffix = if !scrollable {
                    "f"
                } else if *dragging_scroll || pressed == Some(903) {
                    "ap"
                } else {
                    "p"
                };
                dl.image_native(
                    UiImageRef::esc16(format!("m_16\\mrun_{thumb_suffix}.txr")),
                    339.0 * s,
                    thumb_y,
                    s,
                    false,
                    true,
                );
                ctx.draw_push(dl, 902, "mdown", 339.0 * s, oy + 724.0 * s, can_down);

                // Selected hired driver portrait (`100×100` -> `50×50`, `COPY_STEP2`) & action buttons
                let selected_drv = ex.drivers.get(*selected_idx);
                if let Some(drv) = selected_drv {
                    let photo = drv.photo_idx.clamp(1, 51);
                    dl.image_native(
                        UiImageRef::esc16(format!("m16\\escphoto{photo:02}.txr")),
                        33.0 * s,
                        oy + 761.0 * s,
                        s * 0.5,
                        false,
                        true,
                    );
                }
                let has_sel = selected_drv.is_some();
                let can_swap = selected_drv.is_some_and(|d| d.can_swap);
                ctx.draw_push(dl, 186, "fire", 85.0 * s, oy + 774.0 * s, has_sel);
                ctx.draw_push(dl, 185, "chan", 186.0 * s, oy + 774.0 * s, can_swap);
                dl.set_scissor(None);
            }

            _ => unreachable!("routed by EconomyDialog::draw_with_top_hud"),
        }
    }

    fn draw_cb_radio(&self, dl: &mut UiDrawList, ctx: EconomyDrawCtx<'_>) {
        let EconomyDrawCtx {
            snap,
            mess,
            vw,
            vh,
            s,
            ..
        } = ctx;
        match self {
            Self::CbRadio { selected_cls } => {
                let bx = (vw - 245.0 * s) * 0.5;
                let by = (vh - 435.0 * s) * 0.5;
                dl.image_native(
                    UiImageRef::esc16("m_16\\backf5cbradio.msk"),
                    bx,
                    by,
                    s,
                    true,
                    true,
                );
                let any_found = snap.cb_targets.iter().any(Option::is_some);
                let caption = if any_found && snap.cb_targets[*selected_cls % 5].is_some() {
                    let m = mess.get_utf8(112 + (*selected_cls % 5));
                    if m.is_empty() {
                        match *selected_cls % 5 {
                            0 => "МИЛИЦИЯ",
                            1 => "МАФИЯ",
                            2 => "СОПЕРНИК",
                            3 => "ПРОДАВЕЦ",
                            _ => "ДРУГОЙ ВОДИТЕЛЬ",
                        }
                    } else {
                        m
                    }
                } else {
                    let m = mess.get_utf8(111);
                    if m.is_empty() {
                        "НИКОГО НЕТ"
                    } else {
                        m
                    }
                };
                dl.text_retail(
                    UiFontId::MatrixFon,
                    bx + 51.0 * s,
                    by + 116.0 * s,
                    s,
                    UiColor::CYAN,
                    TextAlign::Left,
                    None,
                    caption,
                );
                ctx.draw_push(
                    dl,
                    188,
                    "f5search",
                    bx + 30.0 * s,
                    by + 135.0 * s,
                    any_found,
                );
                ctx.draw_push(dl, 189, "f5talk", bx + 137.0 * s, by + 146.0 * s, any_found);
            }

            _ => unreachable!("routed by EconomyDialog::draw_with_top_hud"),
        }
    }

    fn draw_cb_conversation(&self, dl: &mut UiDrawList, ctx: EconomyDrawCtx<'_>) {
        let EconomyDrawCtx {
            snap,
            vw,
            vh,
            s,
            hovered,
            pressed,
            ..
        } = ctx;
        match self {
            Self::CbConversation {
                target,
                state,
                state_timer_ms,
                active_offer_price,
                used_ask_buttons,
                truck_model_idx,
                truck_color_idx,
                nav_idx,
                ..
            } => {
                let bx = (vw - 280.0 * s) * 0.5;
                let by = (vh - 405.0 * s) * 0.5;
                let (bg_msk, prefix, partner_badge, greet_txr, cost_txr, refuse_txr) =
                    match target.variant {
                        0 => (
                            "m_16\\backf5pol.msk",
                            "f5p",
                            "m_16\\f5p_pol.txr",
                            "m_16\\f5p_ans_whats.txr",
                            "m_16\\f5p_ans_cost.txr",
                            None,
                        ),
                        1 => (
                            "m_16\\backf5maf.msk",
                            "f5m",
                            "m_16\\f5m_maf.txr",
                            "m_16\\f5m_ans_hell.txr",
                            "m_16\\f5m_ans_cost.txr",
                            None,
                        ),
                        2 => (
                            "m_16\\backf5opp.msk",
                            "f5o",
                            "m_16\\f5o_opp.txr",
                            "m_16\\f5o_ans_probl.txr",
                            "m_16\\f5o_ans_cost.txr",
                            Some("m_16\\f5o_ans_noway.txr"),
                        ),
                        _ => (
                            "m_16\\backf5nei.msk",
                            "f5n",
                            "m_16\\f5n_nei.txr",
                            "m_16\\f5n_ans_need.txr",
                            "m_16\\f5n_ans_cost.txr",
                            Some("m_16\\f5n_ans_nochan.txr"),
                        ),
                    };

                if *state == 3 {
                    // Custom Truck Order sub-panel (`m_16\BackF5tru.msk`)
                    dl.image_native(
                        UiImageRef::esc16("m_16\\backf5tru.msk"),
                        bx,
                        by,
                        s,
                        true,
                        true,
                    );
                    if let Some(preview_path) = snap
                        .cb_vehicle_order
                        .as_ref()
                        .and_then(|o| o.preview_vfs_path.as_deref())
                    {
                        // Fit arbitrary mod preview.png inside the retail preview card box.
                        dl.image_rect(
                            UiImageRef::vfs_png(preview_path),
                            UiRect::new(bx + 60.0 * s, by + 18.0 * s, 210.0 * s, 140.0 * s),
                            None,
                            UiColor::WHITE,
                            false,
                            false,
                        );
                    } else {
                        let mask_name = snap
                            .cb_vehicle_order
                            .as_ref()
                            .filter(|o| !o.mask_name.is_empty())
                            .map(|o| o.mask_name.clone())
                            .unwrap_or_else(|| {
                                format!(
                                    "m16\\{}{}.msk",
                                    CB_TRUCK_MASK_PREFIXES[*truck_model_idx % 27],
                                    (*truck_color_idx % 4) + 1
                                )
                            });
                        dl.image_native(
                            UiImageRef::esc16(mask_name),
                            bx + 60.0 * s,
                            by + 18.0 * s,
                            s,
                            true,
                            true,
                        );
                    }
                    if let Some(info) = &snap.cb_vehicle_order {
                        dl.text_retail(
                            UiFontId::Matrix1Fon,
                            bx + 103.0 * s,
                            by + 235.0 * s,
                            s,
                            UiColor::CYAN,
                            TextAlign::Left,
                            None,
                            &info.model_display_name,
                        );
                        dl.text_retail(
                            UiFontId::Matrix1Fon,
                            bx + 143.0 * s,
                            by + 255.0 * s,
                            s,
                            UiColor::CYAN,
                            TextAlign::Left,
                            None,
                            info.power_hp.to_string(),
                        );
                        dl.text_retail(
                            UiFontId::Matrix1Fon,
                            bx + 143.0 * s,
                            by + 275.0 * s,
                            s,
                            UiColor::CYAN,
                            TextAlign::Left,
                            None,
                            info.payload_kg.to_string(),
                        );
                        // Retail `Dealer_Draw` (`game_shell.cpp:7105`, `g_vdBlink64b770 = 0.002` =
                        // 500 ms half-period): blinks on wall-clock `state_timer_ms` while sim is frozen.
                        let blink_on = ((*state_timer_ms * 0.002).floor() as i64 & 1) == 0;
                        if blink_on {
                            dl.text_retail(
                                UiFontId::Matrix1Fon,
                                bx + 143.0 * s,
                                by + 295.0 * s,
                                s,
                                UiColor::CYAN,
                                TextAlign::Left,
                                None,
                                &info.location,
                            );
                        }
                        dl.text_retail(
                            UiFontId::Matrix1Fon,
                            bx + 143.0 * s,
                            by + 335.0 * s,
                            s,
                            UiColor::CYAN,
                            TextAlign::Left,
                            None,
                            info.order_fee.to_string(),
                        );
                    }
                    ctx.draw_push(dl, 121, "f5tr_l", bx + 35.0 * s, by + 84.0 * s, true);
                    ctx.draw_push(dl, 120, "f5tr_r", bx + 225.0 * s, by + 84.0 * s, true);
                    ctx.draw_push(dl, 122, "f5tr_col", bx + 106.0 * s, by + 186.0 * s, true);
                    ctx.draw_push(
                        dl,
                        206,
                        "f5tr_ok",
                        bx + 59.0 * s,
                        by + 356.0 * s,
                        snap.cb_vehicle_order.is_some(),
                    );
                    ctx.draw_push(dl, 207, "f5tr_canc", bx + 141.0 * s, by + 356.0 * s, true);
                } else {
                    dl.image_native(UiImageRef::esc16(bg_msk), bx, by, s, true, true);

                    // Speaker badge + portrait (`Dealer_Draw:7145-7168`)
                    let partner_speaking = *state == 0
                        || *state == 12
                        || (target.variant >= 2 && (*state == 13 || *state == 14));
                    if partner_speaking {
                        dl.image_native(
                            UiImageRef::esc16(partner_badge),
                            bx + 19.0 * s,
                            by + 20.0 * s,
                            s,
                            false,
                            true,
                        );
                        let p_asset = match target.variant {
                            0 => {
                                format!("m16\\escpolice{:02}.txr", target.portrait_idx.clamp(1, 15))
                            }
                            1 => format!("m16\\escmafia{:02}.txr", target.portrait_idx.clamp(1, 8)),
                            _ => {
                                format!("m16\\escphoto{:02}.txr", target.portrait_idx.clamp(1, 51))
                            }
                        };
                        dl.image_native(
                            UiImageRef::esc16(p_asset),
                            bx + 25.0 * s,
                            by + 26.0 * s,
                            s,
                            false,
                            true,
                        );
                    } else {
                        dl.image_native(
                            UiImageRef::esc16(format!("m_16\\{prefix}_player.txr")),
                            bx + 149.0 * s,
                            by + 90.0 * s,
                            s,
                            false,
                            true,
                        );
                        let player_photo = (snap.player_photo_idx + 1).clamp(1, 51);
                        dl.image_native(
                            UiImageRef::esc16(format!("m16\\escphoto{player_photo:02}.txr")),
                            bx + 155.0 * s,
                            by + 96.0 * s,
                            s,
                            false,
                            true,
                        );
                    }

                    // Partner response overlay at `(bx + 132, by + 20)`
                    match *state {
                        0 => {
                            dl.image_native(
                                UiImageRef::esc16(greet_txr),
                                bx + 132.0 * s,
                                by + 20.0 * s,
                                s,
                                false,
                                true,
                            );
                        }
                        2 | 12 => {
                            dl.image_native(
                                UiImageRef::esc16(cost_txr),
                                bx + 132.0 * s,
                                by + 20.0 * s,
                                s,
                                false,
                                true,
                            );
                            dl.text_retail(
                                UiFontId::Matrix1Fon,
                                bx + 170.0 * s,
                                by + 75.0 * s,
                                s,
                                UiColor::CYAN,
                                TextAlign::Left,
                                None,
                                active_offer_price.to_string(),
                            );
                        }
                        4 | 14 => {
                            if let Some(refuse) = refuse_txr {
                                dl.image_native(
                                    UiImageRef::esc16(refuse),
                                    bx + 132.0 * s,
                                    by + 20.0 * s,
                                    s,
                                    false,
                                    true,
                                );
                            }
                        }
                        _ => {}
                    }

                    // Ask column (`st == 1`) or Confirm column (`st == 2`)
                    if *state == 1 {
                        let count = cb_ask_count(target.variant);
                        let base = cb_ask_base_id(target.variant);
                        for i in 0..count {
                            let id = base + i as i32;
                            let enabled = !target.offer_disabled[i] && !used_ask_buttons[i];
                            let kb_focus = enabled && hovered.is_none() && *nav_idx == Some(i);
                            let suffix = if !enabled {
                                "f"
                            } else if pressed == Some(id) && hovered == Some(id) {
                                "ap"
                            } else if hovered == Some(id) || kb_focus {
                                "a"
                            } else {
                                "p"
                            };
                            dl.image_native(
                                UiImageRef::esc16(format!(
                                    "m_16\\{prefix}_ask{}_{suffix}.txr",
                                    i + 1
                                )),
                                bx + 11.0 * s,
                                by + (205.0 + i as f32 * 45.0) * s,
                                s,
                                false,
                                true,
                            );
                        }
                    } else if *state == 2 {
                        for (btn_idx, (id, suffix_base, y_off)) in
                            [(206, "ok", 250.0), (207, "canc", 295.0)]
                                .into_iter()
                                .enumerate()
                        {
                            let kb_focus = hovered.is_none() && *nav_idx == Some(btn_idx);
                            let suffix = if pressed == Some(id) && hovered == Some(id) {
                                "ap"
                            } else if hovered == Some(id) || kb_focus {
                                "a"
                            } else {
                                "p"
                            };
                            dl.image_native(
                                UiImageRef::esc16(format!(
                                    "m_16\\{prefix}_{suffix_base}_{suffix}.txr"
                                )),
                                bx + 11.0 * s,
                                by + y_off * s,
                                s,
                                false,
                                true,
                            );
                        }
                    }
                }
            }

            _ => unreachable!("routed by EconomyDialog::draw_with_top_hud"),
        }
    }

    fn draw_end_game(&self, dl: &mut UiDrawList, ctx: EconomyDrawCtx<'_>) {
        let EconomyDrawCtx {
            snap,
            mess,
            vw,
            vh,
            hovered,
            pressed,
            ..
        } = ctx;
        match self {
            Self::EndGame { mode, selected } => {
                let (es, ex, ey) = endgame_backdrop_transform(vw, vh);
                let bg = match mode {
                    EndGameMode::Wrecked => "m_16\\backloose2.txr",
                    EndGameMode::AiWin => "m_16\\backloose1.txr",
                    EndGameMode::PlayerWin => "m_16\\backwin.txr",
                    EndGameMode::Bankrupt => "m_16\\backloose5.txr",
                    EndGameMode::MpRaceWin => "m_16\\backwin1.txr",
                    EndGameMode::MpRaceLose => "m_16\\backloose3.txr",
                    EndGameMode::MpTballWin => "m_16\\backwin2.txr",
                    EndGameMode::MpTballLose => "m_16\\backloose4.txr",
                };
                dl.image_native(UiImageRef::esc16(bg), ex, ey, es, false, true);

                if mode.is_multiplayer() {
                    crate::hud::draw_mp_score_rows(
                        dl,
                        &snap.score_rows,
                        ex + 622.0 * es,
                        ey + 470.0 * es,
                        es,
                    );
                    let hint = mess.get_utf8(74);
                    let hint_txt = if hint.is_empty() {
                        "Please wait..."
                    } else {
                        hint
                    };
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        vw * 0.5,
                        (vh - 30.0 * es).max(0.0),
                        es,
                        UiColor::WHITE,
                        TextAlign::Center,
                        None,
                        hint_txt,
                    );
                    return;
                }

                if matches!(
                    mode,
                    EndGameMode::AiWin | EndGameMode::PlayerWin | EndGameMode::Bankrupt
                ) {
                    draw_car_list_rows(dl, snap, ex + 622.0 * es, ey + 440.0 * es, es, 3);
                }

                let draw_end_btn =
                    |dl: &mut UiDrawList, id: i32, idx: usize, base: &str, x: f32, y: f32| {
                        let is_pressed = pressed == Some(id) && hovered == Some(id);
                        let is_active =
                            hovered == Some(id) || (hovered.is_none() && *selected == idx);
                        let suffix = if is_pressed {
                            "ap"
                        } else if is_active {
                            "a"
                        } else {
                            "p"
                        };
                        let asset = format!("m_16\\{base}_{suffix}.txr");
                        dl.image_native(UiImageRef::esc16(asset), x, y, es, false, true);
                    };

                if *mode == EndGameMode::PlayerWin {
                    draw_end_btn(dl, 168, 0, "ow_rest", ex + 589.0 * es, ey + 687.0 * es);
                    draw_end_btn(dl, 172, 1, "ow_cont", ex + 734.0 * es, ey + 687.0 * es);
                    draw_end_btn(dl, 163, 2, "ow_main", ex + 879.0 * es, ey + 687.0 * es);
                } else {
                    draw_end_btn(dl, 168, 0, "o_rest", ex + 589.0 * es, ey + 687.0 * es);
                    draw_end_btn(dl, 163, 1, "o_main", ex + 879.0 * es, ey + 687.0 * es);
                }
            }
            _ => unreachable!("routed by EconomyDialog::draw_with_top_hud"),
        }
    }
}

#[derive(Clone, Copy)]
struct EconomyDrawCtx<'a> {
    snap: &'a HudSnapshot,
    mess: &'a MessTable,
    vw: f32,
    vh: f32,
    s: f32,
    oy: f32,
    bar_h: f32,
    hovered: Option<i32>,
    pressed: Option<i32>,
}

impl EconomyDrawCtx<'_> {
    fn draw_push(self, dl: &mut UiDrawList, id: i32, base: &str, x: f32, y: f32, enabled: bool) {
        // Only `chan`, `mup`, `mdown`, and `f5*_ask*` have `_f.txr` in `COMMON/esc16.RES`;
        // other buttons (`gaspay`, `f5search`, `f5talk`, `f5tr_ok`, `fire`) fall back to `_p.txr`.
        let has_f_tex = matches!(base, "chan" | "mup" | "mdown") || base.contains("_ask");
        let suffix = if !enabled {
            if has_f_tex { "f" } else { "p" }
        } else if self.pressed == Some(id) && self.hovered == Some(id) {
            "ap"
        } else if self.hovered == Some(id) {
            "a"
        } else {
            "p"
        };
        let asset = format!("m_16\\{base}_{suffix}.txr");
        dl.image_native(UiImageRef::esc16(asset), x, y, self.s, false, true);
    }
}

/// Retail `Station_Draw` (`game_shell.cpp:9260-9293`): formats `"%04d.%01d"` and shifts every ASCII
/// character by `+128` to select the upper-half digital LCD glyphs in `icon.fon`.
#[must_use]
pub fn icon_digital_bytes(val: f32) -> Vec<u8> {
    let clamped = val.clamp(0.0, 9999.9);
    let whole = (clamped as u32).min(9999);
    let frac = (((clamped - whole as f32) * 10.0).max(0.0) as u32).min(9);
    format!("{whole:04}.{frac:01}")
        .bytes()
        .map(|b| b.wrapping_add(128))
        .collect()
}

/// Exact retail upgrade checkbox offset `(col_x, row_y)` relative to `(231, 613)` (`game_shell.cpp:3604-3616`).
#[must_use]
const fn service_upgrade_checkbox_pos(k: usize) -> (f32, f32) {
    if k < 6 {
        (0.0, (k as f32) * 19.0)
    } else if k < 13 {
        (181.0, ((k as i32) - 7) as f32 * 19.0)
    } else {
        (362.0, ((k as i32) - 14) as f32 * 19.0)
    }
}

/// Exact retail repair checkbox offset `(col_x, row_y)` relative to `(412, 481)` (`game_shell.cpp:3619-3628`).
#[must_use]
const fn service_repair_checkbox_pos(i: usize) -> (f32, f32) {
    let col = (i / 4) as f32;
    let row = (i % 4) as f32;
    (col * 181.0, row * 19.0)
}

#[must_use]
const fn cb_ask_base_id(variant: u8) -> i32 {
    match variant {
        0 => 190,
        1 => 194,
        2 => 198,
        _ => 202,
    }
}

#[must_use]
const fn cb_ask_count(variant: u8) -> usize {
    match variant {
        0 | 1 => 4,
        _ => 3,
    }
}

#[must_use]
fn next_populated_cb_class(targets: &[Option<CbTargetSnapshot>; 5], cur: usize) -> usize {
    for step in 1..=5 {
        let next = (cur + step) % 5;
        if targets[next].is_some() {
            return next;
        }
    }
    cur % 5
}

#[must_use]
fn cb_partner_voice_action(target: &CbTargetSnapshot, slot: usize) -> UiAction {
    let kind = match target.variant {
        0 => "police",
        1 => "mafia",
        2 => "oponent",
        _ => "driver",
    };
    let sex = if target.is_female { "f" } else { "m" };
    UiAction::PlayNamedSfx {
        alias: format!("{kind}{slot}_{sex}Sound"),
        gain: 0.75,
    }
}

/// Retail `Dealer_Open` (`game_shell.cpp:7919-7952`) player voice slot `(first, step)` per variant:
/// Police `(1, 4)` (`01..06`), Mafia `(7, 4)` (`07..12`), Opponent `(13, 3)` (`13..17`),
/// Seller/Driver `(18, 3)` (`18..22`). Truck order (`state == 3`) uses `23` (OK) and `24` (Cancel).
#[must_use]
const fn cb_player_voice_base(variant: u8) -> (usize, usize) {
    match variant {
        0 => (1, 4),
        1 => (7, 4),
        2 => (13, 3),
        _ => (18, 3),
    }
}

#[must_use]
fn cb_player_voice_action(slot: usize, is_female: bool) -> UiAction {
    let sex = if is_female { "f" } else { "m" };
    UiAction::PlayNamedSfx {
        alias: format!("{slot:02}{sex}Sound"),
        gain: 0.75,
    }
}

/// Maps a logical pointer Y inside the `F4` Exchange scrollbar track (`545..724`, thumb `20 px`)
/// to a clamped scroll offset in `0..=driver_count.saturating_sub(10)`.
#[must_use]
fn exchange_scroll_offset_from_y(ly: f32, oy: f32, s: f32, driver_count: usize) -> usize {
    let max_off = driver_count.saturating_sub(10);
    if max_off == 0 {
        return 0;
    }
    let track_top = oy + 555.0 * s;
    let track_span = (159.0 * s).max(1.0);
    let frac = ((ly - track_top) / track_span).clamp(0.0, 1.0);
    (frac * max_off as f32).round() as usize
}

/// Centers the `1600×1200` `BackWin`/`BackLoose*` backdrop covering viewport height cleanly.
#[must_use]
fn endgame_backdrop_transform(vw: f32, vh: f32) -> (f32, f32, f32) {
    let s = (vh / 768.0).clamp(0.4, 3.0);
    let ox = (vw - 1600.0 * s) * 0.5;
    let oy = (vh - 1200.0 * s) * 0.5;
    (s, ox, oy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw_list::{LogicalCanvas, UiDrawCmd};

    fn has_image(dl: &UiDrawList, needle: &str) -> bool {
        dl.commands.iter().any(|c| {
            matches!(c, UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case(needle))
        })
    }

    #[test]
    fn gas_station_renders_backgas_shifted_counters_and_animates_pump() {
        let mut snap = HudSnapshot {
            world_loaded: true,
            gas_station: GasStationSnapshot {
                fuel_liters: 40.0,
                tank_cap: 200.0,
                price_per_liter: 2.0,
                cash: 5000,
                in_gas_zone: true,
                stopped: true,
            },
            ..HudSnapshot::default()
        };
        let mut dlg = EconomyDialog::open_refuel(&snap.gas_station);
        assert!(!dlg.freezes_world_with_backdrop());
        let mess = MessTable::empty_with_defaults();
        let mut ptr = MenuPointerState::default();

        // Click `gasfull` (276) -> target_pct = 100
        let (s, _, oy) = esc_sidebar_transform(720.0);
        let gx = 1280.0 - 225.0 * s;
        dlg.handle_pointer_press(
            gx + 180.0 * s,
            oy + 662.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        let (acts, close) = dlg.handle_pointer_release(
            gx + 180.0 * s,
            oy + 662.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        assert!(acts.is_empty() && !close);

        // Click `gaspay` (275) -> starts pump
        dlg.handle_pointer_press(
            gx + 70.0 * s,
            oy + 768.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        let (acts2, close2) = dlg.handle_pointer_release(
            gx + 70.0 * s,
            oy + 768.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        assert!(acts2.contains(&UiAction::GasStationStartPump) && !close2);

        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl, &snap, &mess, &ptr);
        assert!(has_image(&dl, "m_16\\backgas.txr"));
        assert!(has_image(&dl, "m_16\\runner_p.msk"));
        assert!(!has_image(&dl, "m16\\scrb0.msk"));
        assert!(has_image(&dl, "m_16\\gaspay_p.txr"));
        assert_eq!(icon_digital_bytes(12.5)[0], b'0' + 128);

        // Advance pump past 160 L @ 10 L/s = 16.5 s
        let (finish_acts, finished) = dlg.tick(16_500.0);
        assert!(finished);
        assert!(finish_acts.iter().any(|a| matches!(
            a,
            UiAction::GasStationFinishPump { pumped_liters, .. } if (*pumped_liters - 160.0).abs() < 0.5
        )));
        assert!(finish_acts.contains(&UiAction::LeaveStationCabRestore));
        let _ = &mut snap;
    }

    #[test]
    fn service_station_mutually_exclusive_tires_and_pay_transaction() {
        let mut svc = ServiceScreenSnapshot {
            vehicle_name: "ЗИЛ-133540".to_owned(),
            cash: 20_000,
            in_service_zone: true,
            stopped: true,
            ..ServiceScreenSnapshot::default()
        };
        svc.upgrade_available[9] = true;
        svc.upgrade_prices[9] = 1500;
        svc.upgrade_available[10] = true;
        svc.upgrade_prices[10] = 2500;
        svc.repair_prices[0] = 800;
        let snap = HudSnapshot {
            world_loaded: true,
            service_screen: svc,
            ..HudSnapshot::default()
        };
        let mut dlg = EconomyDialog::open_service();
        let mess = MessTable::empty_with_defaults();
        let mut ptr = MenuPointerState::default();
        let (s, _, oy) = esc_sidebar_transform(720.0);
        let sx = 1280.0 - 640.0 * s;

        // Check tire k=9 then k=10 -> k=9 must automatically uncheck!
        for k in [9usize, 10usize] {
            let (cx, cy) = service_upgrade_checkbox_pos(k);
            let x = sx + (231.0 + cx + 8.0) * s;
            let y = oy + (613.0 + cy + 8.0) * s;
            dlg.handle_pointer_press(x, y, 1280.0, 720.0, &snap, &mut ptr);
            let _ = dlg.handle_pointer_release(x, y, 1280.0, 720.0, &snap, &mut ptr);
        }
        // Click `servpay` (279)
        dlg.handle_pointer_press(
            sx + 250.0 * s,
            oy + 810.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        let (acts, _) = dlg.handle_pointer_release(
            sx + 250.0 * s,
            oy + 810.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        assert!(acts.iter().any(|a| matches!(
            a,
            UiAction::ServiceApplyTransaction { upgrades, .. } if !upgrades[9] && upgrades[10]
        )));

        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl, &snap, &mess, &ptr);
        assert!(has_image(&dl, "m_16\\backservice.txr"));
        assert!(has_image(&dl, "m_16\\servtruck.txr"));
    }

    #[test]
    fn service_used_car_full_repair_checkbox_stays_active_and_hides_surcharge_until_pay() {
        let svc = ServiceScreenSnapshot {
            vehicle_name: "Сафари".to_owned(),
            cash: 25_000,
            in_service_zone: true,
            stopped: true,
            repair_prices: [-1; 7],
            used_car_surcharge: 9400,
            has_used_car_flag: true,
            ..ServiceScreenSnapshot::default()
        };
        let snap = HudSnapshot {
            world_loaded: true,
            service_screen: svc,
            ..HudSnapshot::default()
        };
        let mut dlg = EconomyDialog::open_service();
        let mess = MessTable::empty_with_defaults();
        let mut ptr = MenuPointerState::default();
        let (s, _, oy) = esc_sidebar_transform(720.0);
        let sx = 1280.0 - 640.0 * s;

        // Before clicking "Full repair" (`i == 7`, id 271): 7 visible parts are `check_ok.txr`,
        // while `i == 7` is an active empty checkbox (`check_p.txr`) and total is `$0`.
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl, &snap, &mess, &ptr);
        let ok_count = dl
            .commands
            .iter()
            .filter(|c| matches!(c, UiDrawCmd::Image { image, .. } if image.name.eq_ignore_ascii_case("m_16\\check_ok.txr")))
            .count();
        assert_eq!(
            ok_count, 7,
            "only the 7 visible repair slots should show OK"
        );
        assert!(has_image(&dl, "m_16\\check_p.txr"));

        // Click "Full repair" (`i == 7`, id 271): checked (`check_pp.txr`), but hidden used-car
        // surcharge ($9400) must NOT appear in "To pay" (`$0` remains displayed until Pay).
        let (cx, cy) = service_repair_checkbox_pos(7);
        let rx = sx + (412.0 + cx + 8.0) * s;
        let ry = oy + (481.0 + cy + 8.0) * s;
        dlg.handle_pointer_press(rx, ry, 1280.0, 720.0, &snap, &mut ptr);
        let _ = dlg.handle_pointer_release(rx, ry, 1280.0, 720.0, &snap, &mut ptr);

        let mut dl_checked = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl_checked, &snap, &mess, &ptr);
        assert!(has_image(&dl_checked, "m_16\\check_ap.txr"));
        ptr.pos = (0.0, 0.0);
        let mut dl_checked_idle = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl_checked_idle, &snap, &mess, &ptr);
        assert!(has_image(&dl_checked_idle, "m_16\\check_pp.txr"));
        let texts: Vec<&str> = dl_checked
            .commands
            .iter()
            .filter_map(|c| match c {
                UiDrawCmd::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(texts.contains(&"$0"), "expected $0 to pay, got {texts:?}");
        assert!(
            !texts.iter().any(|t| t.contains("9400")),
            "hidden used-car surcharge must not be shown before Pay: {texts:?}"
        );

        // Pay (`279`) still sends `all_repairs: true` so `ui_apply_service` charges hidden surcharge.
        dlg.handle_pointer_press(
            sx + 250.0 * s,
            oy + 810.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        let (acts, _) = dlg.handle_pointer_release(
            sx + 250.0 * s,
            oy + 810.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        assert!(acts.iter().any(|a| matches!(
            a,
            UiAction::ServiceApplyTransaction {
                all_repairs: true,
                ..
            }
        )));
    }

    #[test]
    fn f4_exchange_and_f5_cb_radio_flow_emit_retail_assets() {
        let snap = HudSnapshot {
            world_loaded: true,
            exchange: ExchangeScreenSnapshot {
                total_capital: 85_000,
                cash: 45_000,
                assets: 40_000,
                max_bar_value: 100_000.0,
                licences: 2,
                company_logo_idx: 1,
                is_licensed: true,
                drivers: vec![ExchangeDriverRow {
                    player_id: 7,
                    name: "Иван".to_owned(),
                    skill_norm: 0.75,
                    profit: 3200,
                    vehicle_name: "КамАЗ".to_owned(),
                    photo_idx: 3,
                    can_swap: true,
                }],
            },
            cb_targets: [
                None,
                Some(CbTargetSnapshot {
                    class_idx: 1,
                    variant: 1,
                    player_id: 42,
                    name: "Mafia".to_owned(),
                    portrait_idx: 2,
                    is_female: false,
                    offer_disabled: [false; 4],
                    offer_refusal_flag: [false; 4],
                    offer_prices: [2000, 1500, 0, 0],
                    can_order_truck: true,
                }),
                None,
                None,
                None,
            ],
            ..HudSnapshot::default()
        };
        let mess = MessTable::empty_with_defaults();
        let ptr = MenuPointerState::default();

        // F4 Exchange
        let mut ex = EconomyDialog::open_exchange();
        assert!(ex.freezes_world_with_backdrop());
        let mut dl_ex = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        ex.draw(&mut dl_ex, &snap, &mess, &ptr);
        assert!(has_image(&dl_ex, "m_16\\backmy.txr"));
        assert!(has_image(&dl_ex, "m16\\escphoto03.txr"));
        let (swap_acts, closed) = ex.handle_nav(Some(UiKey::Enter), None, &snap);
        assert!(closed);
        assert_eq!(
            swap_acts,
            vec![UiAction::SwapVehicleWithDriver { target_pid: 7 }]
        );

        // F5 CB Radio -> Talk -> Mafia greeting -> Ask
        let mut cb = EconomyDialog::open_cb_radio(&snap.cb_targets);
        let mut dl_cb = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        cb.draw(&mut dl_cb, &snap, &mess, &ptr);
        assert!(has_image(&dl_cb, "m_16\\backf5cbradio.msk"));
        let (talk_acts, _) = cb.handle_nav(Some(UiKey::Enter), None, &snap);
        assert!(talk_acts.iter().any(
            |a| matches!(a, UiAction::PlayNamedSfx { alias, .. } if alias == "mafia1_mSound")
        ));
        assert!(matches!(cb, EconomyDialog::CbConversation { state: 0, .. }));
        let _ = cb.tick(3100.0);
        assert!(matches!(cb, EconomyDialog::CbConversation { state: 1, .. }));
        let mut dl_conv = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        cb.draw(&mut dl_conv, &snap, &mess, &ptr);
        assert!(has_image(&dl_conv, "m_16\\backf5maf.msk"));
        assert!(has_image(&dl_conv, "m_16\\f5m_ask1_p.txr"));
    }

    #[test]
    fn endgame_car_list_caps_at_3_rows_and_pins_player_in_last_slot() {
        use crate::hud::CarListRow;
        let snap = HudSnapshot {
            world_loaded: true,
            car_list: vec![
                CarListRow {
                    name: "A".into(),
                    progress_pct: 10,
                    ..CarListRow::default()
                },
                CarListRow {
                    name: "B".into(),
                    progress_pct: 9,
                    ..CarListRow::default()
                },
                CarListRow {
                    name: "C".into(),
                    progress_pct: 8,
                    ..CarListRow::default()
                },
                CarListRow {
                    name: "D".into(),
                    progress_pct: 7,
                    ..CarListRow::default()
                },
                CarListRow {
                    name: "Player".into(),
                    progress_pct: 1,
                    is_player: true,
                    ..CarListRow::default()
                },
            ],
            ..HudSnapshot::default()
        };
        let dlg = EconomyDialog::open_end_game(EndGameMode::PlayerWin);
        let mess = MessTable::empty_with_defaults();
        let ptr = MenuPointerState::default();
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl, &snap, &mess, &ptr);

        let names: Vec<&str> = dl
            .commands
            .iter()
            .filter_map(|c| match c {
                UiDrawCmd::Text {
                    text,
                    max_width: Some(_),
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, vec!["A", "B", "Player"]);
    }

    #[test]
    fn endgame_wrecked_buttons_order_hover_and_keyboard_highlight() {
        let snap = HudSnapshot::default();
        let mess = MessTable::empty_with_defaults();
        let mut dlg = EconomyDialog::open_end_game(EndGameMode::Wrecked);
        let (vw, vh) = (1280.0_f32, 720.0_f32);
        let (es, ex, ey) = endgame_backdrop_transform(vw, vh);

        // Retail left->right order: `o_rest` (168) LEFT at 589, `o_main` (163) RIGHT at 879.
        let rest_pt = (ex + 620.0 * es, ey + 700.0 * es);
        let main_pt = (ex + 910.0 * es, ey + 700.0 * es);
        assert_eq!(
            dlg.hit_test_control_id(rest_pt.0, rest_pt.1, vw, vh, &snap),
            Some(168)
        );
        assert_eq!(
            dlg.hit_test_control_id(main_pt.0, main_pt.1, vw, vh, &snap),
            Some(163)
        );

        // Hovering `o_main` highlights `o_main_a.txr` and leaves `o_rest_p.txr` passive.
        let ptr = MenuPointerState {
            pos: main_pt,
            ..MenuPointerState::default()
        };
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), true);
        dlg.draw(&mut dl, &snap, &mess, &ptr);
        let images: Vec<String> = dl
            .commands
            .iter()
            .filter_map(|c| match c {
                UiDrawCmd::Image { image, .. } => Some(image.name.clone()),
                _ => None,
            })
            .collect();
        assert!(images.iter().any(|s| s == "m_16\\o_main_a.txr"));
        assert!(images.iter().any(|s| s == "m_16\\o_rest_p.txr"));

        // Keyboard Right + Enter moves selection to `o_main` -> ReturnToMainMenu.
        let (acts_r, close_r) = dlg.handle_nav(Some(UiKey::Right), None, &snap);
        assert!(acts_r.is_empty() && !close_r);
        let (acts_e, close_e) = dlg.handle_nav(Some(UiKey::Enter), None, &snap);
        assert!(close_e);
        assert!(matches!(acts_e.as_slice(), [UiAction::ReturnToMainMenu]));
    }

    #[test]
    fn service_upgrade_prices_align_18px_below_checkboxes_and_hide_zero_prices() {
        let mut svc = ServiceScreenSnapshot::default();
        svc.upgrade_available[0] = true;
        svc.upgrade_prices[0] = 1000;
        svc.upgrade_available[6] = true;
        svc.upgrade_prices[6] = 1500;
        svc.upgrade_available[13] = true;
        svc.upgrade_prices[13] = 2000;
        svc.upgrade_available[1] = false;
        svc.upgrade_prices[1] = 0;
        let snap = HudSnapshot {
            world_loaded: true,
            service_screen: svc,
            ..HudSnapshot::default()
        };
        let dlg = EconomyDialog::open_service();
        let mess = MessTable::empty_with_defaults();
        let ptr = MenuPointerState::default();
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl, &snap, &mess, &ptr);

        let (s, _, oy) = esc_sidebar_transform(720.0);
        let texts: Vec<(String, f32)> = dl
            .commands
            .iter()
            .filter_map(|c| match c {
                UiDrawCmd::Text { text, y, .. } => Some((text.trim().to_owned(), *y)),
                _ => None,
            })
            .collect();
        // k=0 (cy=0): price at oy + 631*s; k=6 & k=13 (cy=-19): price at oy + 612*s; k=19 (total=4500, cy=95): oy + 726*s
        assert!(
            texts
                .iter()
                .any(|(t, y)| t == "1000" && (*y - (oy + 631.0 * s)).abs() < 0.01)
        );
        assert!(
            texts
                .iter()
                .any(|(t, y)| t == "1500" && (*y - (oy + 612.0 * s)).abs() < 0.01)
        );
        assert!(
            texts
                .iter()
                .any(|(t, y)| t == "2000" && (*y - (oy + 612.0 * s)).abs() < 0.01)
        );
        assert!(
            texts
                .iter()
                .any(|(t, y)| t == "4500" && (*y - (oy + 726.0 * s)).abs() < 0.01)
        );
        assert!(
            !texts.iter().any(|(t, _)| t == "0"),
            "zero-priced unavailable upgrades must stay hidden"
        );
    }

    #[test]
    fn cb_radio_voice_slots_match_retail_per_variant_and_gender() {
        let mut snap = HudSnapshot {
            world_loaded: true,
            player_is_female: true,
            cb_vehicle_order: Some(CbVehicleOrderSnapshot {
                model_idx: 2,
                color_idx: 1,
                total_models: 27,
                total_colors: 4,
                mask_name: "m16\\volvo2.msk".into(),
                preview_vfs_path: None,
                model_display_name: "Volvo".into(),
                power_hp: 420,
                payload_kg: 14_000,
                location: "Южный".into(),
                order_fee: 5_000,
            }),
            // Odd frozen `game_time_secs` previously hid delivery location forever!
            game_time_secs: 13.0,
            ..HudSnapshot::default()
        };
        let driver = CbTargetSnapshot {
            class_idx: 4,
            variant: 3,
            player_id: 99,
            name: "Водитель".into(),
            portrait_idx: 5,
            is_female: false,
            offer_disabled: [false; 4],
            offer_refusal_flag: [false, false, false, false],
            offer_prices: [1200, 0, 0, 0],
            can_order_truck: true,
        };
        snap.cb_targets[4] = Some(driver.clone());

        let mut dlg = EconomyDialog::CbConversation {
            target: driver,
            state: 1,
            state_timer_ms: 0.0,
            active_offer_idx: 0,
            active_offer_mask: 0,
            active_offer_price: 0,
            used_ask_buttons: [false; 4],
            truck_model_idx: 0,
            truck_color_idx: 0,
            nav_idx: None,
        };
        let (s, _, _) = esc_sidebar_transform(720.0);
        let bx = (1280.0 - 280.0 * s) * 0.5;
        let by = (720.0 - 405.0 * s) * 0.5;
        let mut ptr = MenuPointerState::default();

        // Driver (variant 3): ask1 (roadside repair) = `18fSound`, partner price = `driver3_mSound`, OK = `21fSound`.
        dlg.handle_pointer_press(
            bx + 50.0 * s,
            by + 220.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        let (ask_acts, _) = dlg.handle_pointer_release(
            bx + 50.0 * s,
            by + 220.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        assert!(
            ask_acts
                .iter()
                .any(|a| matches!(a, UiAction::PlayNamedSfx { alias, .. } if alias == "18fSound")),
            "driver ask1 must play 18fSound, got {ask_acts:?}"
        );
        let (partner_acts, _) = dlg.tick(2150.0);
        assert!(
            partner_acts.iter().any(
                |a| matches!(a, UiAction::PlayNamedSfx { alias, .. } if alias == "driver3_mSound")
            ),
            "driver price quote must play driver3_mSound, got {partner_acts:?}"
        );
        let _ = dlg.tick(1750.0);
        dlg.handle_pointer_press(
            bx + 50.0 * s,
            by + 265.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        let (ok_acts, _) = dlg.handle_pointer_release(
            bx + 50.0 * s,
            by + 265.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        assert!(
            ok_acts
                .iter()
                .any(|a| matches!(a, UiAction::PlayNamedSfx { alias, .. } if alias == "21fSound")),
            "driver OK must play 21fSound, got {ok_acts:?}"
        );

        // Truck order (ask2, id = 203): player `19fSound`, partner `driver5_mSound`, truck OK `23fSound`.
        dlg.handle_pointer_press(
            bx + 50.0 * s,
            by + 265.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        let (ord_ask, _) = dlg.handle_pointer_release(
            bx + 50.0 * s,
            by + 265.0 * s,
            1280.0,
            720.0,
            &snap,
            &mut ptr,
        );
        assert!(
            ord_ask
                .iter()
                .any(|a| matches!(a, UiAction::PlayNamedSfx { alias, .. } if alias == "19fSound"))
        );
        let (ord_partner, _) = dlg.tick(2150.0);
        assert!(ord_partner.iter().any(
            |a| matches!(a, UiAction::PlayNamedSfx { alias, .. } if alias == "driver5_mSound")
        ));
        let _ = dlg.tick(1750.0);
        // Verify delivery city blinks at 500 ms half-period on `state_timer_ms` even with frozen odd `game_time_secs`,
        // and displays `power_hp` (420) + `payload_kg` (14000).
        let mess = MessTable::empty_with_defaults();
        let mut dl_on = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl_on, &snap, &mess, &ptr);
        let texts_on: Vec<&str> = dl_on
            .commands
            .iter()
            .filter_map(|c| match c {
                UiDrawCmd::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(texts_on.contains(&"420"));
        assert!(texts_on.contains(&"14000"));
        assert!(
            texts_on.contains(&"Южный"),
            "delivery city must be visible on even 500 ms half-period: {texts_on:?}"
        );
        let _ = dlg.tick(550.0);
        let mut dl_off = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg.draw(&mut dl_off, &snap, &mess, &ptr);
        assert!(
            !dl_off
                .commands
                .iter()
                .any(|c| matches!(c, UiDrawCmd::Text { text, .. } if text == "Южный")),
            "delivery city must blink off on odd 500 ms half-period"
        );

        let (truck_ok, closed) = dlg.handle_nav(Some(UiKey::Enter), None, &snap);
        assert!(
            !closed,
            "retail BribeDialog_Command(206) returns to offer menu (Bd_Back)"
        );
        assert!(matches!(
            dlg,
            EconomyDialog::CbConversation { state: 1, .. }
        ));
        assert!(
            truck_ok
                .iter()
                .any(|a| matches!(a, UiAction::PlayNamedSfx { alias, .. } if alias == "23fSound"))
        );
    }

    #[test]
    fn gas_slider_thumb_at_100_percent_is_hoverable_and_draggable() {
        let mut dlg = EconomyDialog::Refuel {
            target_pct: 100,
            pumping: false,
            remaining_to_pump: 0.0,
            pumped_liters: 0.0,
            initial_liters: 10.0,
            dragging_slider: false,
        };
        let snap = HudSnapshot::default();
        let mut ptr = MenuPointerState::default();
        let (vw, vh) = (1280.0_f32, 720.0_f32);
        let (s, _, oy) = esc_sidebar_transform(vh);
        let gx = vw - 225.0 * s;
        // At 100%, the 12x22 thumb renders at `gx + [158..170] * s`; click right on its center (`164`).
        let thumb_cx = gx + 164.0 * s;
        let thumb_cy = oy + 666.0 * s;
        assert_eq!(
            dlg.hit_test_control_id(thumb_cx, thumb_cy, vw, vh, &snap),
            Some(278),
            "thumb at 100% must remain hoverable"
        );
        dlg.handle_pointer_press(thumb_cx, thumb_cy, vw, vh, &snap, &mut ptr);
        assert_eq!(ptr.pressed_button_id, Some(278));
        dlg.handle_pointer_move(gx + 43.0 * s, thumb_cy, vw, vh);
        assert!(
            matches!(
                dlg,
                EconomyDialog::Refuel {
                    target_pct: 0,
                    dragging_slider: true,
                    ..
                }
            ),
            "dragging from 100% thumb back to left edge must reach 0%, got {dlg:?}"
        );
    }

    #[test]
    fn service_installed_upgrades_exchange_scrollbar_tooltip_and_cb_keyboard_nav() {
        let mess = MessTable::empty_with_defaults();
        let (vw, vh) = (1280.0_f32, 720.0_f32);
        let (s, _, oy) = esc_sidebar_transform(vh);

        // 1. Service Station: installed upgrade renders `check_pp.txr`, is non-interactive in
        //    `hit_test_control_id`, yet still exposes retail tooltip ID in `tooltip_control_id`.
        let mut svc = ServiceScreenSnapshot::default();
        svc.upgrade_installed[0] = true;
        svc.upgrade_available[0] = false;
        let snap_svc = HudSnapshot {
            world_loaded: true,
            service_screen: svc,
            ..HudSnapshot::default()
        };
        let dlg_svc = EconomyDialog::open_service();
        let sx = vw - 640.0 * s;
        let (cx0, cy0) = service_upgrade_checkbox_pos(0);
        let px0 = sx + (231.0 + cx0 + 8.0) * s;
        let py0 = oy + (613.0 + cy0 + 8.0) * s;
        assert_eq!(
            dlg_svc.hit_test_control_id(px0, py0, vw, vh, &snap_svc),
            None
        );
        assert_eq!(
            dlg_svc.tooltip_control_id(px0, py0, vw, vh, &snap_svc),
            Some(217)
        );
        let mut dl_svc = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg_svc.draw(&mut dl_svc, &snap_svc, &mess, &MenuPointerState::default());
        assert!(has_image(&dl_svc, "m_16\\check_pp.txr"));

        // 2. F4 Exchange: 15 drivers -> thumb `mrun_p.txr`, hold-repeat `mdown`, thumb drag `903`,
        //    driver rows map tooltip to `187` (NOT `1000..=1009`), disabled `chan` excluded from hover.
        let drivers: Vec<ExchangeDriverRow> = (0..15)
            .map(|i| ExchangeDriverRow {
                player_id: i as u32 + 1,
                name: format!("Водитель {i}"),
                skill_norm: 0.5,
                profit: 1000 * (i + 1),
                vehicle_name: "КамАЗ".to_owned(),
                photo_idx: 2,
                can_swap: false,
            })
            .collect();
        let snap_ex = HudSnapshot {
            world_loaded: true,
            exchange: ExchangeScreenSnapshot {
                drivers,
                ..ExchangeScreenSnapshot::default()
            },
            ..HudSnapshot::default()
        };
        let mut dlg_ex = EconomyDialog::open_exchange();
        let mut ptr = MenuPointerState::default();
        // Disabled `chan` (can_swap = false) returns None
        assert_eq!(
            dlg_ex.hit_test_control_id(220.0 * s, oy + 788.0 * s, vw, vh, &snap_ex),
            None
        );
        // Driver row 0 returns `1000` for click, `187` for tooltip
        assert_eq!(
            dlg_ex.hit_test_control_id(50.0 * s, oy + 555.0 * s, vw, vh, &snap_ex),
            Some(1000)
        );
        assert_eq!(
            dlg_ex.tooltip_control_id(50.0 * s, oy + 555.0 * s, vw, vh, &snap_ex),
            Some(187)
        );
        let mut dl_ex = UiDrawList::new(LogicalCanvas::full_viewport(1280, 720), false);
        dlg_ex.draw(&mut dl_ex, &snap_ex, &mess, &ptr);
        assert!(has_image(&dl_ex, "m_16\\mrun_p.txr"));
        assert!(dl_ex.commands.iter().any(|c| matches!(
            c,
            UiDrawCmd::Text {
                font: UiFontId::Matrix2Fon,
                text,
                ..
            } if text == "Водитель 0"
        )));

        // Press & hold `mdown` (902) -> immediate step + hold repeat
        dlg_ex.handle_pointer_press(349.0 * s, oy + 734.0 * s, vw, vh, &snap_ex, &mut ptr);
        assert!(matches!(
            dlg_ex,
            EconomyDialog::Exchange {
                scroll_offset: 1,
                ..
            }
        ));
        dlg_ex.tick_held_scroll(450.0, &mut ptr);
        assert!(matches!(
            dlg_ex,
            EconomyDialog::Exchange { scroll_offset, .. } if scroll_offset >= 3
        ));
        let _ =
            dlg_ex.handle_pointer_release(349.0 * s, oy + 734.0 * s, vw, vh, &snap_ex, &mut ptr);

        // Drag scrollbar thumb (`903`) to bottom -> scroll_offset reaches 5 (15 - 10)
        dlg_ex.handle_pointer_press(349.0 * s, oy + 714.0 * s, vw, vh, &snap_ex, &mut ptr);
        assert!(matches!(
            dlg_ex,
            EconomyDialog::Exchange {
                scroll_offset: 5,
                dragging_scroll: true,
                ..
            }
        ));

        // 3. F5 CbRadio empty -> buttons disabled (no hover cursor)
        let empty_snap = HudSnapshot::default();
        let dlg_cb_empty = EconomyDialog::open_cb_radio(&empty_snap.cb_targets);
        let bx = (vw - 245.0 * s) * 0.5;
        let by = (vh - 435.0 * s) * 0.5;
        assert_eq!(
            dlg_cb_empty.hit_test_control_id(bx + 50.0 * s, by + 150.0 * s, vw, vh, &empty_snap),
            None
        );

        // 4. F5 CbConversation keyboard/gamepad nav across states 1 -> 2 -> 1
        let target = CbTargetSnapshot {
            class_idx: 1,
            variant: 1,
            player_id: 99,
            name: "Mafia".to_owned(),
            portrait_idx: 1,
            is_female: false,
            offer_disabled: [true, false, false, false],
            offer_refusal_flag: [false; 4],
            offer_prices: [0, 1500, 0, 0],
            can_order_truck: true,
        };
        let mut dlg_conv = EconomyDialog::CbConversation {
            target,
            state: 1,
            state_timer_ms: 0.0,
            active_offer_idx: 0,
            active_offer_mask: 0,
            active_offer_price: 0,
            used_ask_buttons: [false; 4],
            truck_model_idx: 0,
            truck_color_idx: 0,
            nav_idx: None,
        };
        // Offer 0 is disabled, so Enter activates first enabled offer (1)
        let _ = dlg_conv.handle_nav(Some(UiKey::Enter), None, &empty_snap);
        assert!(matches!(
            dlg_conv,
            EconomyDialog::CbConversation {
                state: 22,
                active_offer_idx: 1,
                active_offer_price: 1500,
                ..
            }
        ));
        let _ = dlg_conv.tick(2200.0);
        let _ = dlg_conv.tick(1800.0);
        assert!(matches!(
            dlg_conv,
            EconomyDialog::CbConversation { state: 2, .. }
        ));
        // Down switches from OK (0) to Cancel (1), Enter returns to state 1
        let _ = dlg_conv.handle_nav(Some(UiKey::Down), None, &empty_snap);
        let (canc_acts, closed) = dlg_conv.handle_nav(Some(UiKey::Enter), None, &empty_snap);
        assert!(!closed && !canc_acts.is_empty());
        assert!(matches!(
            dlg_conv,
            EconomyDialog::CbConversation { state: 1, .. }
        ));
    }

    #[test]
    fn cb_radio_supports_mod_models_dynamic_colors_and_vfs_png_preview() {
        let target = CbTargetSnapshot {
            class_idx: 1,
            variant: 1,
            player_id: 77,
            name: "Dealer".to_owned(),
            portrait_idx: 1,
            is_female: false,
            offer_disabled: [false; 4],
            offer_refusal_flag: [false; 4],
            offer_prices: [0; 4],
            can_order_truck: true,
        };
        let snap = HudSnapshot {
            world_loaded: true,
            cb_vehicle_order: Some(CbVehicleOrderSnapshot {
                model_idx: 27,
                color_idx: 0,
                total_models: 28,
                total_colors: 2,
                mask_name: "m16\\daf1.msk".into(),
                preview_vfs_path: Some("vehicles/scania_r500/preview.png".into()),
                model_display_name: "Scania R500".into(),
                power_hp: 500,
                payload_kg: 18_500,
                location: "Almazniy".into(),
                order_fee: 4_000,
            }),
            ..HudSnapshot::default()
        };
        let mut dlg = EconomyDialog::CbConversation {
            target,
            state: 3,
            state_timer_ms: 0.0,
            active_offer_idx: 2,
            active_offer_mask: 4,
            active_offer_price: 0,
            used_ask_buttons: [false; 4],
            truck_model_idx: 27,
            truck_color_idx: 0,
            nav_idx: None,
        };

        // Next model wraps 27 -> 0 over total_models = 28; prev wraps 0 -> 27.
        let (acts_next, _) = dlg.activate_cb_conversation_control(120, &snap);
        assert!(matches!(
            acts_next.as_slice(),
            [UiAction::RequestCbVehicleOrderPreview {
                model_idx: 0,
                step_dir: 1,
                ..
            }]
        ));
        let (acts_prev, _) = dlg.activate_cb_conversation_control(121, &snap);
        assert!(matches!(
            acts_prev.as_slice(),
            [UiAction::RequestCbVehicleOrderPreview {
                model_idx: 27,
                step_dir: -1,
                ..
            }]
        ));

        // Color cycles over dynamic total_colors = 2 (0 -> 1 -> 0).
        let (acts_c1, _) = dlg.activate_cb_conversation_control(122, &snap);
        assert!(matches!(
            acts_c1.as_slice(),
            [UiAction::RequestCbVehicleOrderPreview { color_idx: 1, .. }]
        ));
        let (acts_c2, _) = dlg.activate_cb_conversation_control(122, &snap);
        assert!(matches!(
            acts_c2.as_slice(),
            [UiAction::RequestCbVehicleOrderPreview { color_idx: 0, .. }]
        ));

        // Rendering emits UiImageRef::vfs_png with preserved `/` separators.
        let mut dl = UiDrawList::new(
            LogicalCanvas::FullViewport {
                width: 1280.0,
                height: 720.0,
            },
            false,
        );
        dlg.draw(
            &mut dl,
            &snap,
            &MessTable::default(),
            &MenuPointerState::default(),
        );
        assert!(dl.commands.iter().any(|cmd| matches!(
            cmd,
            UiDrawCmd::Image { image, .. }
                if image.pack == crate::UiPackId::VfsPng
                    && image.name == "vehicles/scania_r500/preview.png"
        )));
    }
}
