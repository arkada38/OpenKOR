use crate::input::{GamepadNav, UiAction, UiKey, UiOptions};
use crate::mess::MessTable;
use openkor_vfs::Vfs;

use super::graphics_panel::{
    CMD_ESC_GRAPHICS, CMD_GFX_DEFAULT, GraphicsNavOutcome, ID_GFX_BACK, handle_graphics_panel_nav,
};
use super::saves::read_pl1_avatar;
use super::screen::{
    DriverFocus, MpPopupKind, OpenKorGraphicsOrigin, RecordsFocus, SinglePlayerFocus, UiScreen,
};
use super::specs::{
    CMD_CANCEL, CMD_ESC_MAIN, CMD_LOAD_SAVE, CMD_NEW_GAME, CONTROLS_GRID_ROWS, ESC_MAIN_BUTTONS,
    MAIN_RING_BUTTONS, apply_esc_sound_slider, esc_leave_buttons, esc_load_buttons,
    esc_save_buttons, get_esc_sound_slider, mp_connect_buttons, mp_esc_buttons, mp_popup_buttons,
};

struct NavCtx<'a> {
    key: Option<UiKey>,
    vk: u8,
    pad: Option<GamepadNav>,
    text: Option<&'a str>,
    up: bool,
    down: bool,
    left: bool,
    right: bool,
    confirm: bool,
    cancel: bool,
    options: &'a mut UiOptions,
    vfs: &'a dyn Vfs,
    mess: &'a MessTable,
    active_driver: &'a mut String,
    active_profile: &'a mut String,
    active_keys: &'a mut [u8; 47],
    active_alt_keys: &'a mut [u8; 47],
    actions: &'a mut Vec<UiAction>,
}

impl UiScreen {
    /// Handles keyboard, raw VK (for Controls rebinding), gamepad nav, or text input.
    #[allow(clippy::too_many_arguments)]
    pub fn handle_nav(
        &mut self,
        key: Option<UiKey>,
        vk: u8,
        pad: Option<GamepadNav>,
        text: Option<&str>,
        options: &mut UiOptions,
        vfs: &dyn Vfs,
        mess: &MessTable,
        active_driver: &mut String,
        active_profile: &mut String,
        active_keys: &mut [u8; 47],
        active_alt_keys: &mut [u8; 47],
    ) -> Vec<UiAction> {
        let mut actions = Vec::new();
        let ctx = NavCtx {
            key,
            vk,
            pad,
            text,
            up: key == Some(UiKey::Up) || pad == Some(GamepadNav::Up),
            down: key == Some(UiKey::Down) || pad == Some(GamepadNav::Down),
            left: key == Some(UiKey::Left) || pad == Some(GamepadNav::Left),
            right: key == Some(UiKey::Right) || pad == Some(GamepadNav::Right),
            confirm: key == Some(UiKey::Enter) || pad == Some(GamepadNav::Confirm),
            cancel: key == Some(UiKey::Escape) || pad == Some(GamepadNav::Cancel),
            options,
            vfs,
            mess,
            active_driver,
            active_profile,
            active_keys,
            active_alt_keys,
            actions: &mut actions,
        };

        match self {
            Self::MainMenu { .. }
            | Self::SinglePlayer { .. }
            | Self::DriverChoice { .. }
            | Self::ExitConfirm { .. } => self.handle_nav_front_end(ctx),
            Self::GraphicsOptions { .. } | Self::Controls { .. } | Self::Records { .. } => {
                self.handle_nav_options_and_records(ctx)
            }
            Self::Multiplayer { .. }
            | Self::MpHost { .. }
            | Self::MpPopup { .. }
            | Self::MpConnect { .. }
            | Self::MpEscMenu { .. } => self.handle_nav_multiplayer(ctx),
            Self::EscMenu { .. }
            | Self::EscSave { .. }
            | Self::EscLoad { .. }
            | Self::EscLeaveConfirm { .. }
            | Self::EscSound { .. }
            | Self::EscControls { .. }
            | Self::OpenKorGraphics { .. } => self.handle_nav_esc_pause(ctx),
            Self::Loading { .. } | Self::InGame => {}
        }
        actions
    }

    fn handle_nav_front_end(&mut self, ctx: NavCtx<'_>) {
        let NavCtx {
            key,
            pad,
            text,
            up,
            down,
            left,
            right,
            confirm,
            cancel,
            options,
            vfs,
            mess,
            active_driver,
            active_profile,
            active_keys,
            active_alt_keys,
            actions,
            ..
        } = ctx;

        match self {
            Self::MainMenu {
                selected_ring,
                notice,
            } => {
                if notice.is_some() {
                    if confirm || cancel {
                        *notice = None;
                    }
                    return;
                }
                if up || left {
                    *selected_ring = selected_ring
                        .checked_sub(1)
                        .unwrap_or(MAIN_RING_BUTTONS.len() - 1);
                } else if down || right {
                    *selected_ring = (*selected_ring + 1) % MAIN_RING_BUTTONS.len();
                } else if confirm {
                    let cmd = MAIN_RING_BUTTONS[*selected_ring].id;
                    self.activate_main_cmd(
                        cmd,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        active_keys,
                        active_alt_keys,
                        actions,
                    );
                } else if cancel {
                    *self = Self::ExitConfirm { selected: 0 };
                }
            }
            Self::SinglePlayer {
                saves,
                list,
                focus,
                nav_row,
                ..
            } => {
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                    return;
                }
                if key == Some(UiKey::Tab) {
                    *focus = match *focus {
                        SinglePlayerFocus::NewGame => SinglePlayerFocus::LoadGame,
                        SinglePlayerFocus::LoadGame => SinglePlayerFocus::NewGame,
                    };
                } else if *focus == SinglePlayerFocus::LoadGame {
                    if up {
                        if !list.move_up() {
                            *focus = SinglePlayerFocus::NewGame;
                            *nav_row = 5;
                        }
                    } else if down {
                        list.move_down();
                    } else if confirm {
                        let btn_id = if !saves.is_empty() {
                            CMD_LOAD_SAVE
                        } else {
                            CMD_NEW_GAME
                        };
                        self.activate_button_id(
                            btn_id,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                    }
                } else if up {
                    *nav_row = nav_row.checked_sub(1).unwrap_or(6);
                } else if down {
                    if *nav_row == 5 && !saves.is_empty() {
                        *focus = SinglePlayerFocus::LoadGame;
                    } else {
                        *nav_row = (*nav_row + 1) % 7;
                    }
                } else if left || right {
                    let delta = if left { -5 } else { 5 };
                    match *nav_row {
                        1 => options.sp.arcade = !options.sp.arcade,
                        2 => options.sp.traffic = (options.sp.traffic + delta).clamp(0, 100),
                        3 => options.sp.day_length = (options.sp.day_length + delta).clamp(0, 100),
                        4 => options.sp.weather = (options.sp.weather + delta).clamp(0, 100),
                        5 => options.sp.start_car = !options.sp.start_car,
                        _ => {}
                    }
                } else if confirm {
                    match *nav_row {
                        1 => options.sp.arcade = !options.sp.arcade,
                        5 => options.sp.start_car = !options.sp.start_car,
                        6 => self.activate_button_id(
                            CMD_CANCEL,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        _ => self.activate_button_id(
                            CMD_NEW_GAME,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                    }
                }
            }
            Self::DriverChoice {
                edit,
                list,
                logo_idx,
                photo_idx,
                focus,
                nav_row,
                ..
            } => {
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                    return;
                }
                let tab_next = key == Some(UiKey::Tab) || pad == Some(GamepadNav::NextTab);
                let tab_prev = pad == Some(GamepadNav::PrevTab);
                if tab_next || tab_prev {
                    let slots = if list.items.len() > 1 { 5 } else { 4 };
                    *nav_row = if tab_prev {
                        (*nav_row + slots - 1) % slots
                    } else {
                        (*nav_row + 1) % slots
                    };
                    edit.focused = *nav_row == 0;
                    *focus = if *nav_row >= 3 {
                        DriverFocus::RecentList
                    } else {
                        DriverFocus::CurrentDriver
                    };
                    return;
                }
                if *nav_row == 0 {
                    if let Some(s) = text {
                        edit.insert_text(s);
                        return;
                    }
                    if let Some(k) = key {
                        let (consumed, submitted) = edit.handle_key(k);
                        if submitted {
                            self.commit_on_tab_switch(
                                options,
                                active_driver,
                                active_profile,
                                active_keys,
                                active_alt_keys,
                                actions,
                            );
                            *self = Self::MainMenu {
                                selected_ring: 6,
                                notice: None,
                            };
                            return;
                        }
                        if consumed {
                            return;
                        }
                    }
                }
                match *nav_row {
                    0 => {
                        if down {
                            *nav_row = 1;
                            edit.focused = false;
                            *focus = DriverFocus::CurrentDriver;
                        } else if up {
                            *nav_row = if list.items.len() > 1 { 4 } else { 3 };
                            edit.focused = false;
                            *focus = DriverFocus::RecentList;
                        } else if confirm {
                            self.commit_on_tab_switch(
                                options,
                                active_driver,
                                active_profile,
                                active_keys,
                                active_alt_keys,
                                actions,
                            );
                            *self = Self::MainMenu {
                                selected_ring: 6,
                                notice: None,
                            };
                        }
                    }
                    1 => {
                        if left {
                            *logo_idx = (*logo_idx + 7) % 8;
                        } else if right || confirm {
                            *logo_idx = (*logo_idx + 1) % 8;
                        } else if up {
                            *nav_row = 0;
                            edit.focused = true;
                        } else if down {
                            *nav_row = 2;
                        }
                    }
                    2 => {
                        if left {
                            *photo_idx = (*photo_idx + 50) % 51;
                        } else if right || confirm {
                            *photo_idx = (*photo_idx + 1) % 51;
                        } else if up {
                            *nav_row = 1;
                        } else if down {
                            *nav_row = 3;
                            *focus = DriverFocus::RecentList;
                        }
                    }
                    4 => {
                        if confirm {
                            self.activate_button_id(
                                127,
                                options,
                                vfs,
                                mess,
                                active_driver,
                                active_profile,
                                actions,
                            );
                        } else if up {
                            *nav_row = 3;
                        } else if down {
                            *nav_row = 0;
                            edit.focused = true;
                            *focus = DriverFocus::CurrentDriver;
                        }
                    }
                    _ => {
                        if up {
                            if list.move_up() {
                                if let Some(sel) = list.selected_text().map(str::to_owned) {
                                    edit.set_text(&sel, true);
                                    if let Some(av) = read_pl1_avatar(vfs, &format!("{sel}.pl1")) {
                                        *logo_idx = av.logo_idx;
                                        *photo_idx = av.photo_idx;
                                    }
                                }
                            } else {
                                *nav_row = 2;
                                *focus = DriverFocus::CurrentDriver;
                            }
                        } else if down {
                            if list.move_down() {
                                if let Some(sel) = list.selected_text().map(str::to_owned) {
                                    edit.set_text(&sel, true);
                                    if let Some(av) = read_pl1_avatar(vfs, &format!("{sel}.pl1")) {
                                        *logo_idx = av.logo_idx;
                                        *photo_idx = av.photo_idx;
                                    }
                                }
                            } else if list.items.len() > 1 {
                                *nav_row = 4;
                            } else {
                                *nav_row = 0;
                                edit.focused = true;
                                *focus = DriverFocus::CurrentDriver;
                            }
                        } else if key == Some(UiKey::Delete) {
                            self.activate_button_id(
                                127,
                                options,
                                vfs,
                                mess,
                                active_driver,
                                active_profile,
                                actions,
                            );
                        } else if confirm {
                            self.commit_on_tab_switch(
                                options,
                                active_driver,
                                active_profile,
                                active_keys,
                                active_alt_keys,
                                actions,
                            );
                            *self = Self::MainMenu {
                                selected_ring: 6,
                                notice: None,
                            };
                        }
                    }
                }
            }
            Self::ExitConfirm { selected } => {
                if cancel {
                    self.activate_button_id(
                        154,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if left || right || up || down {
                    *selected = 1 - (*selected).min(1);
                } else if confirm {
                    let id = if *selected == 0 { 153 } else { 154 };
                    self.activate_button_id(
                        id,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            _ => unreachable!("routed by UiScreen::handle_nav"),
        }
    }

    fn handle_nav_options_and_records(&mut self, ctx: NavCtx<'_>) {
        let NavCtx {
            key,
            vk,
            pad,
            text,
            up,
            down,
            left,
            right,
            confirm,
            cancel,
            options,
            vfs,
            mess,
            active_driver,
            active_profile,
            active_keys,
            active_alt_keys,
            actions,
        } = ctx;

        match self {
            Self::GraphicsOptions {
                selected, scroll, ..
            } => {
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if let GraphicsNavOutcome::ActivateFooter(idx) = handle_graphics_panel_nav(
                    selected, scroll, 2, up, down, left, right, confirm, options, vfs, actions,
                ) {
                    let cmd = if idx == 0 {
                        CMD_GFX_DEFAULT
                    } else {
                        CMD_CANCEL
                    };
                    self.activate_button_id(
                        cmd,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            Self::Controls {
                keys,
                alt_keys,
                devices,
                device_idx,
                pad_keys,
                capturing,
                selected_row,
                selected_alt,
                ..
            } => {
                if let Some((act, is_alt)) = *capturing {
                    if cancel {
                        *capturing = None;
                        return;
                    }
                    if *device_idx == 0 && vk != 0 && vk != 0x1B && act < keys.len() {
                        // Retail `Keys_Bind` + DEV-016: clear duplicate across both primary and
                        // secondary columns for all actions (including `act`) before binding.
                        for i in 0..keys.len() {
                            if keys[i] == vk {
                                keys[i] = 0;
                            }
                            if alt_keys[i] == vk {
                                alt_keys[i] = 0;
                            }
                        }
                        if is_alt {
                            alt_keys[act] = vk;
                        } else {
                            keys[act] = vk;
                        }
                        *capturing = None;
                    }
                    return;
                }
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if pad == Some(GamepadNav::PrevTab) || key == Some(UiKey::PageUp) {
                    if *device_idx > 0 {
                        *device_idx -= 1;
                        *selected_alt = false;
                    }
                } else if pad == Some(GamepadNav::NextTab) || key == Some(UiKey::PageDown) {
                    if *device_idx + 1 < devices.len() {
                        *device_idx += 1;
                        *selected_alt = false;
                    }
                } else if up {
                    *selected_row = selected_row
                        .checked_sub(1)
                        .unwrap_or(CONTROLS_GRID_ROWS.len() - 1);
                } else if down {
                    *selected_row = (*selected_row + 1) % CONTROLS_GRID_ROWS.len();
                } else if left {
                    *selected_alt = false;
                } else if right {
                    *selected_alt = *device_idx == 0;
                } else if confirm {
                    let is_alt = *device_idx == 0 && *selected_alt;
                    *capturing = Some((CONTROLS_GRID_ROWS[*selected_row].1, is_alt));
                } else if key == Some(UiKey::Backspace) || key == Some(UiKey::Delete) {
                    let act = CONTROLS_GRID_ROWS[*selected_row].1;
                    if *device_idx > 0 {
                        pad_keys[act] = -1;
                    } else if *selected_alt {
                        alt_keys[act] = 0;
                    } else {
                        keys[act] = 0;
                    }
                } else if key == Some(UiKey::Tab) {
                    // Commit (when changed) and return to MainMenu
                    self.commit_on_tab_switch(
                        options,
                        active_driver,
                        active_profile,
                        active_keys,
                        active_alt_keys,
                        actions,
                    );
                    *self = Self::MainMenu {
                        selected_ring: 1,
                        notice: None,
                    };
                }
            }
            Self::Records {
                replays,
                list,
                record_enabled,
                film_edit,
                focus,
                notice,
            } => {
                if notice.is_some() {
                    if confirm || cancel {
                        *notice = None;
                    }
                    return;
                }
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                    return;
                }
                if key == Some(UiKey::Tab)
                    || matches!(pad, Some(GamepadNav::NextTab | GamepadNav::PrevTab))
                {
                    *focus = match *focus {
                        RecordsFocus::Replay => {
                            film_edit.focused = pad.is_none();
                            RecordsFocus::Record
                        }
                        RecordsFocus::Record => {
                            film_edit.focused = false;
                            RecordsFocus::Replay
                        }
                    };
                    return;
                }
                if film_edit.focused {
                    if let Some(s) = text {
                        film_edit.insert_text(s);
                        return;
                    }
                    if let Some(k) = key {
                        let (consumed, submitted) = film_edit.handle_key(k);
                        if submitted {
                            film_edit.focused = false;
                            return;
                        }
                        if consumed {
                            return;
                        }
                    }
                }
                if up {
                    list.move_up();
                    if !list.items.is_empty() {
                        *focus = RecordsFocus::Replay;
                    }
                } else if down {
                    list.move_down();
                    if !list.items.is_empty() {
                        *focus = RecordsFocus::Replay;
                    }
                } else if *focus == RecordsFocus::Record
                    && !film_edit.focused
                    && (left || right || key == Some(UiKey::Space) || confirm)
                {
                    *record_enabled = !*record_enabled;
                    actions.push(UiAction::SetRecordReplay {
                        enabled: *record_enabled,
                        film_name: film_edit.text.clone(),
                    });
                } else if *focus == RecordsFocus::Replay && !replays.is_empty() {
                    if confirm {
                        self.activate_button_id(
                            145,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                    } else if key == Some(UiKey::Delete) {
                        self.activate_button_id(
                            281,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                    }
                }
            }
            _ => unreachable!("routed by UiScreen::handle_nav"),
        }
    }

    fn handle_nav_multiplayer(&mut self, ctx: NavCtx<'_>) {
        let NavCtx {
            key,
            text,
            up,
            down,
            left,
            right,
            confirm,
            cancel,
            options,
            vfs,
            mess,
            active_driver,
            active_profile,
            actions,
            ..
        } = ctx;

        match self {
            Self::Multiplayer {
                conn_list, nav_row, ..
            } => {
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                    return;
                }
                if up {
                    *nav_row = nav_row.checked_sub(1).unwrap_or(5);
                } else if down {
                    *nav_row = (*nav_row + 1) % 6;
                } else {
                    match *nav_row {
                        0 if left => self.activate_button_id(
                            121,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        0 if right || confirm => self.activate_button_id(
                            120,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        1 if left || right || confirm => self.activate_button_id(
                            122,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        2 if left || right || confirm => {
                            conn_list.selected = 1 - conn_list.selected.min(1);
                            options.mp.use_ip_address = conn_list.selected != 0;
                        }
                        3 if confirm => self.activate_button_id(
                            119,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        4 if confirm => self.activate_button_id(
                            118,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        5 if confirm => self.activate_button_id(
                            CMD_CANCEL,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        _ => {}
                    }
                }
            }
            Self::MpHost { nav_row, .. } => {
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                    return;
                }
                if up {
                    *nav_row = nav_row.checked_sub(1).unwrap_or(6);
                } else if down {
                    *nav_row = (*nav_row + 1) % 7;
                } else {
                    match *nav_row {
                        0 if left => options.mp.race_type = (options.mp.race_type + 2) % 3,
                        0 if right || confirm => {
                            options.mp.race_type = (options.mp.race_type + 1) % 3
                        }
                        1 if left || right || confirm => options.mp.arcade = !options.mp.arcade,
                        2 if left => options.mp.traffic = (options.mp.traffic - 5).clamp(0, 100),
                        2 if right => options.mp.traffic = (options.mp.traffic + 5).clamp(0, 100),
                        3 if left => {
                            options.mp.day_length = (options.mp.day_length - 5).clamp(0, 100)
                        }
                        3 if right => {
                            options.mp.day_length = (options.mp.day_length + 5).clamp(0, 100)
                        }
                        4 if left => options.mp.weather = (options.mp.weather - 5).clamp(0, 100),
                        4 if right => options.mp.weather = (options.mp.weather + 5).clamp(0, 100),
                        5 if confirm => self.activate_button_id(
                            124,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        6 if confirm => self.activate_button_id(
                            CMD_CANCEL,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        ),
                        _ => {}
                    }
                }
            }
            Self::MpPopup { kind, selected_btn } => {
                if let MpPopupKind::Address { edit } = kind {
                    if cancel {
                        self.activate_button_id(
                            CMD_CANCEL,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                        return;
                    }
                    if let Some(s) = text {
                        edit.insert_text(s);
                        return;
                    }
                    if let Some(k) = key {
                        let (consumed, submitted) = edit.handle_key(k);
                        if submitted {
                            self.activate_button_id(
                                1,
                                options,
                                vfs,
                                mess,
                                active_driver,
                                active_profile,
                                actions,
                            );
                            return;
                        }
                        if consumed {
                            return;
                        }
                    }
                    if confirm {
                        self.activate_button_id(
                            1,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                    }
                    return;
                }
                let btns = mp_popup_buttons(kind);
                let count = btns.len().max(1);
                if cancel {
                    self.activate_button_id(
                        155,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if (left || right || up || down) && count > 1 {
                    *selected_btn = (*selected_btn + 1) % count;
                } else if confirm {
                    let id = btns[(*selected_btn).min(count - 1)].id;
                    self.activate_button_id(
                        id,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            Self::MpConnect {
                is_host,
                selected_btn,
                ..
            } => {
                if cancel {
                    self.activate_button_id(
                        CMD_ESC_MAIN,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if *is_host {
                    if up || down {
                        *selected_btn = 1 - (*selected_btn).min(1);
                    } else if confirm {
                        let id = mp_connect_buttons()[(*selected_btn).min(1)].id;
                        self.activate_button_id(
                            id,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                    }
                }
            }
            Self::MpEscMenu { selected, is_host } => {
                let btns = mp_esc_buttons(*is_host);
                let count = btns.len() + 1; // +1 for programmatic Graphics button
                if cancel {
                    *self = Self::InGame;
                } else if up {
                    *selected = selected.checked_sub(1).unwrap_or(count - 1);
                } else if down {
                    *selected = (*selected + 1) % count;
                } else if confirm {
                    let id = if *selected >= btns.len() {
                        CMD_ESC_GRAPHICS
                    } else {
                        btns[*selected].id
                    };
                    self.activate_button_id(
                        id,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            _ => unreachable!("routed by UiScreen::handle_nav"),
        }
    }

    fn handle_nav_esc_pause(&mut self, ctx: NavCtx<'_>) {
        let NavCtx {
            key,
            pad,
            text,
            up,
            down,
            left,
            right,
            confirm,
            cancel,
            options,
            vfs,
            mess,
            active_driver,
            active_profile,
            actions,
            ..
        } = ctx;

        match self {
            Self::EscMenu { selected } => {
                let total = ESC_MAIN_BUTTONS.len() + 1; // 0..8 retail + 8=Graphics
                if cancel {
                    *self = Self::InGame;
                    actions.push(UiAction::SetPaused(false));
                } else if up {
                    *selected = selected.checked_sub(1).unwrap_or(total - 1);
                } else if down {
                    *selected = (*selected + 1) % total;
                } else if confirm {
                    let id = if *selected >= ESC_MAIN_BUTTONS.len() {
                        CMD_ESC_GRAPHICS
                    } else {
                        ESC_MAIN_BUTTONS[*selected].id
                    };
                    self.activate_button_id(
                        id,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            Self::OpenKorGraphics {
                return_to,
                selected,
                scroll,
            } => {
                if cancel {
                    *self = match *return_to {
                        OpenKorGraphicsOrigin::EscMenu => Self::EscMenu {
                            selected: ESC_MAIN_BUTTONS.len(),
                        },
                        OpenKorGraphicsOrigin::MpEscMenu { is_host } => Self::MpEscMenu {
                            selected: mp_esc_buttons(is_host).len(),
                            is_host,
                        },
                    };
                } else if let GraphicsNavOutcome::ActivateFooter(_) = handle_graphics_panel_nav(
                    selected, scroll, 1, up, down, left, right, confirm, options, vfs, actions,
                ) {
                    self.activate_button_id(
                        ID_GFX_BACK,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            Self::EscSave {
                edit,
                list,
                focus_btn,
                ..
            } => {
                if cancel {
                    *self = Self::EscMenu { selected: 0 };
                    return;
                }
                if key == Some(UiKey::Tab)
                    || matches!(pad, Some(GamepadNav::NextTab | GamepadNav::PrevTab))
                {
                    *focus_btn = match *focus_btn {
                        None => Some(0),
                        Some(0) if !list.items.is_empty() => Some(1),
                        Some(0) | Some(1) => Some(2),
                        Some(_) => None,
                    };
                    edit.focused = focus_btn.is_none();
                    return;
                }
                if let Some(bi) = *focus_btn {
                    if left || up {
                        *focus_btn = match bi {
                            0 => None,
                            1 => Some(0),
                            _ if !list.items.is_empty() => Some(1),
                            _ => Some(0),
                        };
                        edit.focused = focus_btn.is_none();
                    } else if right || down {
                        *focus_btn = match bi {
                            0 if !list.items.is_empty() => Some(1),
                            0 | 1 => Some(2),
                            _ => None,
                        };
                        edit.focused = focus_btn.is_none();
                    } else if confirm {
                        let id = esc_save_buttons()[bi.min(2)].id;
                        self.activate_button_id(
                            id,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                    }
                    return;
                }
                if let Some(s) = text {
                    edit.insert_text(s);
                    return;
                }
                if let Some(k) = key {
                    let (consumed, submitted) = edit.handle_key(k);
                    if submitted {
                        self.activate_button_id(
                            173,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                        return;
                    }
                    if consumed {
                        return;
                    }
                }
                if up
                    && list.move_up()
                    && let Some(sel) = list.selected_text().map(str::to_owned)
                {
                    edit.set_text(sel, false);
                } else if down
                    && list.move_down()
                    && let Some(sel) = list.selected_text().map(str::to_owned)
                {
                    edit.set_text(sel, false);
                }
            }
            Self::EscLoad {
                list, focus_btn, ..
            } => {
                if cancel {
                    *self = Self::EscMenu { selected: 1 };
                } else if key == Some(UiKey::Tab)
                    || matches!(pad, Some(GamepadNav::NextTab | GamepadNav::PrevTab))
                {
                    *focus_btn = match *focus_btn {
                        None if !list.items.is_empty() => Some(0),
                        None => Some(2),
                        Some(0) if !list.items.is_empty() => Some(1),
                        Some(0) | Some(1) => Some(2),
                        Some(_) => None,
                    };
                } else if let Some(bi) = *focus_btn {
                    if left {
                        *focus_btn = if list.items.is_empty() {
                            None
                        } else {
                            match bi {
                                0 => None,
                                1 => Some(0),
                                _ => Some(1),
                            }
                        };
                    } else if right {
                        *focus_btn = if list.items.is_empty() {
                            None
                        } else {
                            match bi {
                                0 => Some(1),
                                1 => Some(2),
                                _ => None,
                            }
                        };
                    } else if up {
                        *focus_btn = None;
                        list.move_up();
                    } else if down {
                        *focus_btn = None;
                        list.move_down();
                    } else if confirm {
                        let id = esc_load_buttons()[bi.min(2)].id;
                        self.activate_button_id(
                            id,
                            options,
                            vfs,
                            mess,
                            active_driver,
                            active_profile,
                            actions,
                        );
                    }
                } else if up {
                    list.move_up();
                } else if down {
                    list.move_down();
                } else if key == Some(UiKey::Delete) && !list.items.is_empty() {
                    self.activate_button_id(
                        282,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if confirm {
                    self.activate_button_id(
                        CMD_LOAD_SAVE,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            Self::EscLeaveConfirm { selected, .. } => {
                if cancel {
                    self.activate_button_id(
                        172,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if up {
                    *selected = selected.checked_sub(1).unwrap_or(2);
                } else if down {
                    *selected = (*selected + 1) % 3;
                } else if confirm {
                    let id = esc_leave_buttons()[*selected].id;
                    self.activate_button_id(
                        id,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            Self::EscSound { selected, .. } => {
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if up {
                    *selected = selected.checked_sub(1).unwrap_or(3);
                } else if down {
                    *selected = (*selected + 1) % 4;
                } else if left || right {
                    let delta = if left { -5 } else { 5 };
                    let sid = [180, 181, 182, 183][*selected];
                    let nv = (get_esc_sound_slider(options, sid) + delta).clamp(0, 100);
                    apply_esc_sound_slider(options, sid, nv);
                    actions.push(UiAction::ApplyOptions(options.clone()));
                } else if confirm {
                    self.activate_button_id(
                        184,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            Self::EscControls { selected, .. } => {
                if cancel {
                    self.activate_button_id(
                        CMD_CANCEL,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                } else if up {
                    *selected = selected.checked_sub(1).unwrap_or(3);
                } else if down {
                    *selected = (*selected + 1) % 4;
                } else if left || right {
                    let delta = if left { -5 } else { 5 };
                    match *selected {
                        0 => options.steer_sens = (options.steer_sens + delta).clamp(0, 100),
                        1 => options.steer_center = (options.steer_center + delta).clamp(0, 100),
                        2 => options.ffb_force = (options.ffb_force + delta).clamp(0, 100),
                        3 => options.auto_gearbox = !options.auto_gearbox,
                        _ => {}
                    }
                    actions.push(UiAction::ApplyOptions(options.clone()));
                } else if confirm {
                    self.activate_button_id(
                        184,
                        options,
                        vfs,
                        mess,
                        active_driver,
                        active_profile,
                        actions,
                    );
                }
            }
            _ => unreachable!("routed by UiScreen::handle_nav"),
        }
    }
}
