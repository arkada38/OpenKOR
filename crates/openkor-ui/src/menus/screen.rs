use crate::input::{
    MultiplayerStartOptions, SinglePlayerStartOptions, UiAction, UiMovieMode, UiOptions,
};
use crate::mess::MessTable;
use crate::openkor_settings::{OpenKorCliShadow, OpenKorSettings};
use crate::widgets::{HeldListScroll, HeldSliderArrow, RetailEditBox, RetailListBox};
use openkor_formats::wire::truck::Pl1Avatar8;
use openkor_vfs::Vfs;

use super::saves::{
    SaveEntry, SaveThumbnailPreview, list_pl1_drivers, list_pl1_saves, list_replays,
    read_pl1_avatar,
};
use super::specs::{
    CMD_CONTROLS, CMD_DEMO, CMD_DRIVER, CMD_EXIT, CMD_GRAPHICS, CMD_MULTIPLAYER, CMD_RECORDS,
    CMD_SINGLE_PLAYER, DEFAULT_GAMEPAD_KEYS, DRIVER_NAME_EDIT_RECT, ESC_SAVE_EDIT_RECT,
    MP_POPUP_ADDR_EDIT_RECT, RECORDS_FILM_EDIT_RECT, esc_sidebar_transform, scale_rect,
};

/// Active sub-panel focus on `SinglePlayer` (`s\backSingNew.txr` vs `s\backSingLoad.txr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinglePlayerFocus {
    NewGame,
    LoadGame,
}

/// Active sub-panel focus on `DriverChoice` (`d\backDrivCurr.msk` vs `d\backDrivRcnt.msk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverFocus {
    CurrentDriver,
    RecentList,
}

/// Active sub-panel focus on `Records` (`r\backRcrdReplay.txr` vs `r\backRcrdRec.txr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordsFocus {
    Replay,
    Record,
}

/// Retail leave target for `EscLeaveConfirm` (`1` = MainMenu, `2` = Quit OS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscLeaveTarget {
    MainMenu,
    QuitToOs,
}

impl EscLeaveTarget {
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::MainMenu => 1,
            Self::QuitToOs => 2,
        }
    }
}

/// 11 multiplayer tractor mask prefixes in `LOAD.RES` (`n\%s%d.msk`, `MenuMultiplayer.cpp:27`).
pub const MP_VEHICLE_MASK_NAMES: [&str; 11] = [
    "Peter", "Mers", "Frei", "Volvo", "Scania", "Zil", "Daf", "Kamaz", "Reno", "Kenw", "Mack",
];

/// Origin screen to return to when closing in-game [`UiScreen::OpenKorGraphics`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenKorGraphicsOrigin {
    EscMenu,
    MpEscMenu { is_host: bool },
}

/// Active modal popup state for retail `MenuNode` (`p\MenuPopup{A0,A1,A2,A3,B}.msk`).
#[derive(Debug, Clone, PartialEq)]
pub enum MpPopupKind {
    /// Direct `IP[:port]` entry (`p\MenuPopupB.msk` + 62-char `EditBox` + `p\4ok`).
    Address { edit: RetailEditBox },
    /// Client connecting (`mess[74]`) or connected waiting for host start (`mess[75]`) (`p\MenuPopupA0.msk` + `p\0canc`).
    ClientConnecting { connected: bool },
    /// Host lobby showing joined nicknames in 2 rows (`p\MenuPopupA1.msk` + `p\1ok` + `p\1canc`).
    HostLobby { players: Vec<String> },
    /// Error/status notice (`p\MenuPopupA2.msk` + `p\2ok`).
    Notice { mess_id: usize, fallback: String },
    /// Server not found after 10 s (`p\MenuPopupA3.msk` + `p\3wait` + `p\3canc`).
    WaitOrCancel,
}

/// Active menu/screen state in the 1:1 retail pure-Rust UI.
#[derive(Debug, Clone, PartialEq)]
pub enum UiScreen {
    /// Front-end Main Menu (`m\back_main.txr` + 8 outer ring buttons `101..108`).
    MainMenu {
        selected_ring: usize,
        notice: Option<String>,
    },
    /// Retail `SinglePlayer` (`102`, `s\backSing.txr`, `s\backSingNew.txr`, `s\backSingLoad.txr`).
    SinglePlayer {
        driver_name: String,
        profile_path: String,
        saves: Vec<SaveEntry>,
        list: RetailListBox,
        focus: SinglePlayerFocus,
        /// Active keyboard/gamepad row in `NewGame` (`0`=New, `1`=Mode, `2..=4`=Sliders, `5`=Car/Truck, `6`=Cancel).
        nav_row: usize,
        saved_sp: SinglePlayerStartOptions,
    },
    /// Retail `DriverChoice` (`105`, `d\backDriv.txr`, `d\backDrivCurr.msk`, `d\backDrivRcnt.msk`).
    DriverChoice {
        edit: RetailEditBox,
        list: RetailListBox,
        logo_idx: i32,
        photo_idx: i32,
        orig_logo: i32,
        orig_photo: i32,
        focus: DriverFocus,
        /// Active keyboard/gamepad slot (`0`=Name edit, `1`=Logo, `2`=Photo, `3`=Recent list, `4`=Delete).
        nav_row: usize,
    },
    /// Unified canonical scrollable Graphics screen (`107`, inside Main Menu ring).
    GraphicsOptions {
        saved_res: u32,
        saved_quality: i16,
        saved_detail: i16,
        saved_openkor: Box<OpenKorSettings>,
        saved_cli_shadow: Box<OpenKorCliShadow>,
        /// Active keyboard/gamepad slot (`0`=Preset, `1..=9`=Rows, `10`=Default, `11`=Cancel).
        selected: usize,
        /// First visible scrollable row (`0..=max_scroll`).
        scroll: usize,
    },
    /// Retail `Controls` (`103`, `c\backCtrl.txr`, `c\backCtrlOpt.txr`, 2×11 action grid).
    Controls {
        keys: [u8; 47],
        alt_keys: [u8; 47],
        orig_keys: [u8; 47],
        orig_alt_keys: [u8; 47],
        /// Available input device names (`devices[0] = "Keyboard"`, `1..` = connected gamepads/wheels).
        devices: Vec<String>,
        /// Active device tab index (`0` = Keyboard, `> 0` = Gamepad/Wheel).
        device_idx: usize,
        /// Per-action gamepad button slot (`0..=15` -> `J B1..J B16`, `-1` = unbound).
        pad_keys: Box<[i16; 47]>,
        orig_pad_keys: Box<[i16; 47]>,
        /// Currently capturing `(action_idx, is_alt)`, or `None`.
        capturing: Option<(usize, bool)>,
        selected_row: usize,
        /// `false` = primary column, `true` = secondary (`alt_keys`) column.
        selected_alt: bool,
    },
    /// Retail `Records` / Replays (`101`, `r\backRcrd.txr`, `r\backRcrdReplay.txr`, `r\backRcrdRec.txr`).
    Records {
        replays: Vec<(String, Option<SaveThumbnailPreview>)>,
        list: RetailListBox,
        record_enabled: bool,
        film_edit: RetailEditBox,
        focus: RecordsFocus,
        notice: Option<String>,
    },
    /// Retail `ExitConfirm` (`108`, `e\backExit.txr`, `e\backExitDoit.txr`).
    ExitConfirm { selected: usize },
    /// Retail `Loading` screen (`COMMON/ind16.RES`: `m16\loadpix.txr` + `m16\loadrunner.txr`).
    Loading { progress: f32 },
    /// Live gameplay (`HUD` + optional `F1–F3` / `Map` / `Pause`).
    InGame,
    /// Retail ESC Main Menu (`m_16\BackEscMain.txr` over `GrabbedBackdrop`).
    EscMenu { selected: usize },
    /// Retail ESC Save (`m_16\BackEscSave.txr`).
    EscSave {
        profile_path: String,
        edit: RetailEditBox,
        list: RetailListBox,
        /// `0` = resume game, `1` = MainMenu, `2` = Quit OS.
        after_save: u8,
        /// Focused action button index (`Some(0..=2)` = Save/Delete/Back) when tabbed out of edit/list.
        focus_btn: Option<usize>,
    },
    /// Retail ESC Load (`m_16\BackEscLoad.txr`).
    EscLoad {
        profile_path: String,
        list: RetailListBox,
        /// Focused action button index (`Some(0..=2)` = Load/Delete/Back) when tabbed out of list.
        focus_btn: Option<usize>,
    },
    /// Retail ESC Leave / Exit Confirmation (`m_16\BackEscMain.txr` + `exsave`/`exnsave`/`excanc`).
    EscLeaveConfirm {
        target: EscLeaveTarget,
        selected: usize,
    },
    /// Retail ESC Sound Options (`m_16\BackEscSnd.txr`, 4 sliders).
    EscSound {
        saved_sfx: i16,
        saved_music: i16,
        saved_engine: i16,
        saved_skid: i16,
        selected: usize,
    },
    /// Retail ESC Controls / Wheel / Gearbox Options (`m_16\BackEscCtrl.txr`, 3 sliders + `agear`).
    EscControls {
        saved_sens: i16,
        saved_center: i16,
        saved_force: i16,
        saved_autgb: bool,
        selected: usize,
    },
    /// Retail `MenuMultiplayer` (`104`, `n\backMult.txr`, `n\backMultConn.txr`, 11×4 `n\%s%d.msk`).
    Multiplayer {
        conn_list: RetailListBox,
        selected_vehicle: usize,
        selected_color: usize,
        /// Keyboard/gamepad focus row (`0`=Vehicle, `1`=Color, `2`=Conn list, `3`=Host, `4`=Join, `5`=Cancel).
        nav_row: usize,
    },
    /// Retail `MenuHost` (`h\backHost.txr`, `h\backHostNext.txr`, mode/race/sliders/Next/Cancel).
    MpHost {
        saved_mp: MultiplayerStartOptions,
        /// Keyboard/gamepad focus row (`0`=RaceType, `1`=Arcade/Sim, `2..=4`=Sliders, `5`=Next, `6`=Cancel).
        nav_row: usize,
    },
    /// Retail `MenuNode` multiplayer popups (`p\MenuPopup{A0,A1,A2,A3,B}.msk` at `(153, 249)`).
    MpPopup {
        kind: MpPopupKind,
        selected_btn: usize,
    },
    /// Retail `MenuInGameConnect` (`m_16\BackConnect.txr` host readiness sidebar / client wait banner).
    MpConnect {
        is_host: bool,
        players: Vec<(String, bool)>,
        selected_btn: usize,
    },
    /// Multiplayer ESC menu sidebar (`m_16\BackEscMain.txr`, live world, Save/Load disabled).
    MpEscMenu { selected: usize, is_host: bool },
    /// In-game scrollable Graphics modal opened from `EscMenu` or `MpEscMenu`.
    OpenKorGraphics {
        return_to: OpenKorGraphicsOrigin,
        /// Active keyboard/gamepad slot (`0`=Preset, `1..=9`=Rows, `10`=Back).
        selected: usize,
        /// First visible scrollable row (`0..=max_scroll`).
        scroll: usize,
    },
}

pub fn sanitize_driver_name(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty()
        || t == "."
        || t == ".."
        || t.chars()
            .any(|c| c < ' ' || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
    {
        return None;
    }
    Some(t.to_owned())
}

impl UiScreen {
    /// Returns `true` when this screen currently has a focused `RetailEditBox` accepting text.
    #[must_use]
    pub const fn wants_text_input(&self) -> bool {
        match self {
            Self::DriverChoice { edit, nav_row, .. } => edit.focused && *nav_row == 0,
            Self::EscSave {
                edit, focus_btn, ..
            } => edit.focused && focus_btn.is_none(),
            Self::Records {
                film_edit, notice, ..
            } => notice.is_none() && film_edit.focused,
            Self::MpPopup {
                kind: MpPopupKind::Address { edit },
                ..
            } => edit.focused,
            _ => false,
        }
    }

    /// Returns `true` when logical coordinates `(lx, ly)` hit an active `RetailEditBox` on this screen.
    #[must_use]
    pub(crate) fn hit_test_edit_box(&self, lx: f32, ly: f32, ch: f32) -> bool {
        match self {
            Self::DriverChoice { .. } => DRIVER_NAME_EDIT_RECT.contains(lx, ly),
            Self::Records { notice, .. } => {
                notice.is_none() && RECORDS_FILM_EDIT_RECT.contains(lx, ly)
            }
            Self::MpPopup {
                kind: MpPopupKind::Address { .. },
                ..
            } => MP_POPUP_ADDR_EDIT_RECT.contains(lx, ly),
            Self::EscSave { .. } => {
                let (s, ox, oy) = esc_sidebar_transform(ch);
                scale_rect(ESC_SAVE_EDIT_RECT, s, ox, oy).contains(lx, ly)
            }
            _ => false,
        }
    }
}

impl Default for UiScreen {
    fn default() -> Self {
        Self::MainMenu {
            selected_ring: 4, // CMD_SINGLE_PLAYER (`102`) initially selected per `startup.cpp`
            notice: None,
        }
    }
}

/// Interactive pointer state tracked across press/move/release for retail Push buttons and Sliders.
#[derive(Debug, Clone, Default)]
pub struct MenuPointerState {
    /// Logical pointer position in active canvas coordinates.
    pub pos: (f32, f32),
    /// Button ID currently held down (Push buttons fire on release inside bounds).
    pub pressed_button_id: Option<i32>,
    /// Slider ID currently being dragged.
    pub dragging_slider_id: Option<i32>,
    /// Slider left/right arrow currently held down for continuous repeat (`ScrollBar_Draw`).
    pub held_slider_arrow: Option<HeldSliderArrow>,
    /// Listbox ID whose vertical scrollbar thumb (`m_16\mrun`) is currently being dragged.
    pub dragging_list_id: Option<i32>,
    /// Listbox scrollbar arrow or track currently held down for continuous repeat (`ScrollBar_Draw`).
    pub held_list_scroll: Option<HeldListScroll>,
}

impl MenuPointerState {
    /// Clears all transient press, drag, and held-repeat states (keeping `pos`).
    pub fn clear_active(&mut self) {
        self.pressed_button_id = None;
        self.dragging_slider_id = None;
        self.held_slider_arrow = None;
        self.dragging_list_id = None;
        self.held_list_scroll = None;
    }

    /// Returns the held up/down arrow direction (`-1` or `+1`) for `list_id`, ignoring track holds.
    #[must_use]
    pub fn held_list_arrow_dir(&self, list_id: i32) -> Option<isize> {
        self.held_list_scroll
            .filter(|h| h.list_id == list_id && h.step.abs() == 1)
            .map(|h| h.step)
    }
}

impl UiScreen {
    /// Returns `true` when this screen is a full-screen 2D front-end `800×600` menu.
    #[must_use]
    pub fn is_front_end(&self) -> bool {
        matches!(
            self,
            Self::MainMenu { .. }
                | Self::SinglePlayer { .. }
                | Self::DriverChoice { .. }
                | Self::GraphicsOptions { .. }
                | Self::Controls { .. }
                | Self::Records { .. }
                | Self::ExitConfirm { .. }
                | Self::Multiplayer { .. }
                | Self::MpHost { .. }
                | Self::MpPopup { .. }
        )
    }

    /// Returns `true` when this screen is the retail `LOAD` loading screen.
    #[must_use]
    pub fn is_loading(&self) -> bool {
        matches!(self, Self::Loading { .. })
    }

    /// Returns `true` when this screen is an in-game ESC pause menu or sub-screen.
    #[must_use]
    pub fn is_esc_modal(&self) -> bool {
        matches!(
            self,
            Self::EscMenu { .. }
                | Self::EscSave { .. }
                | Self::EscLoad { .. }
                | Self::EscLeaveConfirm { .. }
                | Self::EscSound { .. }
                | Self::EscControls { .. }
                | Self::OpenKorGraphics {
                    return_to: OpenKorGraphicsOrigin::EscMenu,
                    ..
                }
        )
    }

    /// Opens retail `MenuMultiplayer` (`104`, `n\backMult.txr` + 11×4 tractors + LAN/IP list).
    #[must_use]
    pub fn open_multiplayer(options: &UiOptions) -> Self {
        let mut conn_list = RetailListBox::new(123, 2, 18.0);
        conn_list.set_items(vec!["Local network".to_owned(), "IP address".to_owned()]);
        conn_list.selected = usize::from(options.mp.use_ip_address);
        Self::Multiplayer {
            conn_list,
            selected_vehicle: options.mp.selected_vehicle % MP_VEHICLE_MASK_NAMES.len(),
            selected_color: options.mp.selected_color % 4,
            nav_row: 0,
        }
    }

    /// Opens retail `MenuHost` (`h\backHost.txr`, preserving snapshot for Cancel rollback).
    #[must_use]
    pub fn open_mp_host(options: &UiOptions) -> Self {
        Self::MpHost {
            saved_mp: options.mp.clone(),
            nav_row: 0,
        }
    }

    /// Opens retail `MenuPopupB` direct `IP[:port]` entry modal (62-char `EditBox`).
    #[must_use]
    pub fn open_mp_address_popup(initial_ip: &str) -> Self {
        let mut edit = RetailEditBox::new(1, initial_ip, 62);
        edit.focused = true;
        Self::MpPopup {
            kind: MpPopupKind::Address { edit },
            selected_btn: 0,
        }
    }

    /// Opens retail `MenuInGameConnect` (`m_16\BackConnect.txr`).
    #[must_use]
    pub fn open_mp_connect(is_host: bool, players: Vec<(String, bool)>) -> Self {
        Self::MpConnect {
            is_host,
            players,
            selected_btn: 0,
        }
    }

    /// Opens the ESC Save screen populated from `vfs` (`default_profile`).
    #[must_use]
    pub fn open_esc_save(
        vfs: &dyn Vfs,
        profile_path: &str,
        after_save: u8,
        mess: &MessTable,
    ) -> Self {
        let saves = list_pl1_saves(vfs, profile_path);
        let names: Vec<String> = saves.into_iter().map(|s| s.save_name).collect();
        let default_name = names.first().cloned().unwrap_or_else(|| {
            let m = mess.get_utf8(103);
            if m.is_empty() {
                "Б.СОХР".to_owned()
            } else {
                m.to_owned()
            }
        });
        let mut list = RetailListBox::new(117, 9, 16.5);
        list.set_items(names);
        let mut edit = RetailEditBox::new(174, default_name, 32);
        edit.focused = true;
        Self::EscSave {
            profile_path: profile_path.to_owned(),
            edit,
            list,
            after_save,
            focus_btn: None,
        }
    }

    /// Opens the ESC Load screen populated from `vfs` (`default_profile`).
    #[must_use]
    pub fn open_esc_load(vfs: &dyn Vfs, profile_path: &str) -> Self {
        let saves = list_pl1_saves(vfs, profile_path);
        let names: Vec<String> = saves.into_iter().map(|s| s.save_name).collect();
        let mut list = RetailListBox::new(116, 11, 17.0);
        list.set_items(names);
        Self::EscLoad {
            profile_path: profile_path.to_owned(),
            list,
            focus_btn: None,
        }
    }

    /// Opens the Front-End SinglePlayer screen populated from `vfs`.
    #[must_use]
    pub fn open_single_player(
        vfs: &dyn Vfs,
        driver_name: &str,
        profile_path: &str,
        options: &UiOptions,
    ) -> Self {
        let saves = list_pl1_saves(vfs, profile_path);
        let names: Vec<String> = saves.iter().map(|s| s.save_name.clone()).collect();
        let mut list = RetailListBox::new(116, 3, 17.0);
        list.set_items(names);
        Self::SinglePlayer {
            driver_name: driver_name.to_owned(),
            profile_path: profile_path.to_owned(),
            saves,
            list,
            focus: SinglePlayerFocus::NewGame,
            nav_row: 0,
            saved_sp: options.sp,
        }
    }

    /// Opens the Front-End Driver Choice screen (`105`).
    #[must_use]
    pub fn open_driver_choice(vfs: &dyn Vfs, driver_name: &str, options: &UiOptions) -> Self {
        let mut drivers = list_pl1_drivers(vfs);
        if drivers.is_empty() {
            drivers.push(driver_name.to_owned());
        }
        let mut list = RetailListBox::new(125, 7, 17.0);
        list.set_items(drivers);
        list.select_by_name(driver_name);
        let mut edit = RetailEditBox::new(126, driver_name, 34);
        edit.focused = true;
        let avatar = read_pl1_avatar(vfs, &format!("{driver_name}.pl1")).unwrap_or(Pl1Avatar8 {
            logo_idx: options.driver_logo,
            photo_idx: options.driver_photo,
        });
        Self::DriverChoice {
            edit,
            list,
            logo_idx: avatar.logo_idx.clamp(0, 7),
            photo_idx: avatar.photo_idx.clamp(0, 50),
            orig_logo: avatar.logo_idx.clamp(0, 7),
            orig_photo: avatar.photo_idx.clamp(0, 50),
            focus: DriverFocus::CurrentDriver,
            nav_row: 0,
        }
    }

    /// Opens the Front-End Controls screen (`103`) with default `"Keyboard"` only.
    #[must_use]
    pub fn open_controls(keys: [u8; 47], alt_keys: [u8; 47]) -> Self {
        Self::open_controls_with_devices(
            keys,
            alt_keys,
            vec!["Keyboard".to_owned()],
            DEFAULT_GAMEPAD_KEYS,
        )
    }

    /// Opens the Front-End Controls screen (`103`) with enumerated input devices and gamepad bindings.
    #[must_use]
    pub fn open_controls_with_devices(
        keys: [u8; 47],
        alt_keys: [u8; 47],
        mut devices: Vec<String>,
        pad_keys: [i16; 47],
    ) -> Self {
        if devices.is_empty() {
            devices.push("Keyboard".to_owned());
        }
        Self::Controls {
            keys,
            alt_keys,
            orig_keys: keys,
            orig_alt_keys: alt_keys,
            devices,
            device_idx: 0,
            pad_keys: Box::new(pad_keys),
            orig_pad_keys: Box::new(pad_keys),
            capturing: None,
            selected_row: 0,
            selected_alt: false,
        }
    }

    /// Captures a raw gamepad button (`0..16`) when `Controls` is awaiting input on a gamepad tab.
    pub fn bind_gamepad_button(&mut self, btn: u8) -> bool {
        let Self::Controls {
            device_idx,
            pad_keys,
            capturing,
            ..
        } = self
        else {
            return false;
        };
        let Some((act, _)) = *capturing else {
            return false;
        };
        if *device_idx == 0 || btn >= 16 || act >= pad_keys.len() {
            return false;
        }
        let code = i16::from(btn);
        for slot in pad_keys.iter_mut() {
            if *slot == code {
                *slot = -1;
            }
        }
        pad_keys[act] = code;
        *capturing = None;
        true
    }

    /// Opens the Front-End Records/Replays screen (`101`), preserving armed record toggle & name.
    #[must_use]
    pub fn open_records(vfs: &dyn Vfs, mess: &MessTable, options: &UiOptions) -> Self {
        let replays = list_replays(vfs);
        let names: Vec<String> = replays.iter().map(|(n, _)| n.clone()).collect();
        let mut list = RetailListBox::new(149, 6, 17.5);
        list.set_items(names);
        let default_film = if !options.record_replay_name.trim().is_empty() {
            options.record_replay_name.clone()
        } else {
            let m = mess.get_utf8(81);
            if m.is_empty() {
                "фильм".to_owned()
            } else {
                m.to_owned()
            }
        };
        let film_edit = RetailEditBox::new(148, default_film, 34);
        Self::Records {
            replays,
            list,
            record_enabled: options.record_replay_enabled,
            film_edit,
            focus: RecordsFocus::Replay,
            notice: None,
        }
    }

    /// Auto-commits pending edits when switching tabs on the Front-End ring (`Screen::SetChild`).
    pub(super) fn commit_on_tab_switch(
        &self,
        options: &mut UiOptions,
        active_driver: &mut String,
        active_profile: &mut String,
        active_keys: &mut [u8; 47],
        active_alt_keys: &mut [u8; 47],
        actions: &mut Vec<UiAction>,
    ) {
        match self {
            Self::DriverChoice {
                edit,
                logo_idx,
                photo_idx,
                ..
            } => {
                if let Some(name) = sanitize_driver_name(&edit.text) {
                    *active_driver = name.clone();
                    *active_profile = format!("{name}.pl1");
                    options.driver_logo = *logo_idx;
                    options.driver_photo = *photo_idx;
                    actions.push(UiAction::SaveDriverProfile {
                        driver_name: name,
                        logo_idx: *logo_idx,
                        photo_idx: *photo_idx,
                    });
                }
            }
            Self::Controls {
                keys,
                alt_keys,
                orig_keys,
                orig_alt_keys,
                devices,
                device_idx,
                pad_keys,
                orig_pad_keys,
                ..
            } => {
                *active_keys = *keys;
                *active_alt_keys = *alt_keys;
                if keys != orig_keys || alt_keys != orig_alt_keys {
                    actions.push(UiAction::SaveKeyBindings {
                        profile_path: active_profile.clone(),
                        keys: *keys,
                        alt_keys: *alt_keys,
                    });
                }
                if pad_keys != orig_pad_keys {
                    let dev_name = devices
                        .get(*device_idx)
                        .filter(|_| *device_idx > 0)
                        .or_else(|| devices.get(1))
                        .cloned()
                        .unwrap_or_else(|| "Gamepad".to_owned());
                    actions.push(UiAction::SaveGamepadBindings {
                        profile_path: active_profile.clone(),
                        device_name: dev_name,
                        button_keys: **pad_keys,
                    });
                }
            }
            Self::GraphicsOptions { .. } => {
                actions.push(UiAction::ApplyOptions(options.clone()));
            }
            Self::Records {
                record_enabled,
                film_edit,
                ..
            } => {
                options.record_replay_enabled = *record_enabled;
                options.record_replay_name = film_edit.text.clone();
                actions.push(UiAction::SetRecordReplay {
                    enabled: *record_enabled,
                    film_name: film_edit.text.clone(),
                });
            }
            _ => {}
        }
    }

    /// Activates one of the 8 retail Main Menu ring commands (`101..108`).
    #[allow(clippy::too_many_arguments)]
    pub fn activate_main_cmd(
        &mut self,
        cmd: i32,
        options: &mut UiOptions,
        vfs: &dyn Vfs,
        mess: &MessTable,
        active_driver: &mut String,
        active_profile: &mut String,
        active_keys: &mut [u8; 47],
        active_alt_keys: &mut [u8; 47],
        actions: &mut Vec<UiAction>,
    ) {
        self.commit_on_tab_switch(
            options,
            active_driver,
            active_profile,
            active_keys,
            active_alt_keys,
            actions,
        );
        match cmd {
            CMD_RECORDS => {
                *self = Self::open_records(vfs, mess, options);
            }
            CMD_SINGLE_PLAYER => {
                *self = Self::open_single_player(vfs, active_driver, active_profile, options);
            }
            CMD_CONTROLS => {
                *self = Self::open_controls(*active_keys, *active_alt_keys);
            }
            CMD_MULTIPLAYER => {
                *self = Self::open_multiplayer(options);
            }
            CMD_DRIVER => {
                *self = Self::open_driver_choice(vfs, active_driver, options);
            }
            CMD_DEMO => {
                *self = Self::MainMenu {
                    selected_ring: 2,
                    notice: None,
                };
                actions.push(UiAction::PlayMovie {
                    filename: "KotrDemo.avi".to_owned(),
                    mode: UiMovieMode::Demo,
                });
            }
            CMD_GRAPHICS => {
                *self = Self::GraphicsOptions {
                    saved_res: options.gfx_res_flag,
                    saved_quality: options.gfx_quality,
                    saved_detail: options.gfx_detail,
                    saved_openkor: Box::new(options.openkor),
                    saved_cli_shadow: Box::new(options.openkor_cli_shadow),
                    selected: 0,
                    scroll: 0,
                };
            }
            CMD_EXIT => {
                *self = Self::ExitConfirm { selected: 0 };
            }
            _ => {}
        }
    }
}
