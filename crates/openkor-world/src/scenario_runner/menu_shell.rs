use std::sync::Arc;

use openkor_formats::cfbf::OpenMode;
use openkor_oracle::rec::RecEvent;
use openkor_vfs::Vfs;

use crate::native_host::NativeWorldHost;
use crate::pl1_save::{Pl1Profile, Pl1SaveEntryName};

// Win32 message & VK constants used in `.rec` recordings and `.scn` key injections.
pub(super) const WM_KEYDOWN: i16 = 0x0100;
const WM_KEYUP: i16 = 0x0101;
pub(super) const WM_SYSKEYDOWN: i16 = 0x0104;
pub(super) const WM_LBUTTONDOWN: i16 = 0x0201;
pub(super) const WM_LBUTTONUP: i16 = 0x0202;

const VK_RETURN: i16 = 0x0D;
pub(super) const VK_PAUSE: i16 = 0x13;
pub(super) const VK_ESCAPE: i16 = 0x1B;
const VK_UP: i16 = 0x26;
const VK_DOWN: i16 = 0x28;
pub(super) const VK_F1: i16 = 0x70;
pub(super) const VK_F2: i16 = 0x71;
pub(super) const VK_F3: i16 = 0x72;
pub(super) const VK_F4: i16 = 0x73;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HudPanelFlags {
    pub f1: bool,
    pub f2: bool,
    pub f3: bool,
    pub f4: bool,
    pub radio: bool,
    pub map: bool,
    pub paused: bool,
    pub wrecked: bool,
}

impl HudPanelFlags {
    pub fn reset_transient(&mut self) {
        self.f1 = false;
        self.f2 = false;
        self.f3 = false;
        self.f4 = false;
        self.radio = false;
        self.map = false;
        self.paused = false;
    }
}

// ---------------------------------------------------------------------------
// Headless 800x600 Menu Shell (`src/truck/game_shell.cpp` & `media.cpp`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MenuScreen {
    MainMenu {
        selected: i32,
    },
    SinglePlayer {
        saves: Vec<Pl1SaveEntryName>,
        scroll_pos: usize,
        selected: usize,
        /// Retail `ScrollBar::dragPart`: `-1` idle, `0` down arrow (`abot`), `2` up arrow (`atop`).
        drag_part: i32,
        /// Button ID pressed on `WM_LBUTTONDOWN` (`109` New, `110` Load, `2` Cancel, `0` none).
        btn_down: i32,
    },
    InGame,
    EscMenu {
        selected: usize,
    },
    ExitConfirm {
        selected: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MenuAction {
    StartNewGame,
    LoadSaveCp1251(Vec<u8>),
    QuitApp,
}

#[derive(Debug, Clone)]
pub struct HeadlessMenuShell {
    pub screen: MenuScreen,
    pub hud: HudPanelFlags,
    pub profile_path: String,
    pub driver_name: String,
}

impl Default for HeadlessMenuShell {
    fn default() -> Self {
        Self {
            screen: MenuScreen::MainMenu { selected: 102 },
            hud: HudPanelFlags::default(),
            profile_path: "DRIVER.pl1".to_owned(),
            driver_name: "DRIVER".to_owned(),
        }
    }
}

impl HeadlessMenuShell {
    #[must_use]
    pub fn new(profile_path: impl Into<String>, driver_name: impl Into<String>) -> Self {
        Self {
            profile_path: profile_path.into(),
            driver_name: driver_name.into(),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn is_world_ticking(&self) -> bool {
        matches!(self.screen, MenuScreen::InGame) && !self.hud.paused && !self.hud.wrecked
    }

    /// Runs `ScrollBar_Draw` auto-scroll during `v_Execute()` while an arrow button is held.
    pub fn tick_execute(&mut self) {
        if let MenuScreen::SinglePlayer {
            saves,
            scroll_pos,
            drag_part,
            ..
        } = &mut self.screen
        {
            let max_scroll = saves.len().saturating_sub(3);
            if *drag_part == 0 {
                *scroll_pos = (*scroll_pos + 1).min(max_scroll);
            } else if *drag_part == 2 {
                *scroll_pos = scroll_pos.saturating_sub(1);
            }
        }
    }

    fn open_single_player(&mut self, vfs: &Arc<dyn Vfs>) {
        let saves = Pl1Profile::open(Arc::clone(vfs), &self.profile_path, OpenMode::Read)
            .and_then(|p| p.list_saves())
            .unwrap_or_default();
        self.screen = MenuScreen::SinglePlayer {
            saves,
            scroll_pos: 0,
            selected: 0,
            drag_part: -1,
            btn_down: 0,
        };
    }

    /// Processes one recorded/injected event during `CGameApp::ProcessInput()`.
    pub fn process_event(
        &mut self,
        ev: RecEvent,
        host: &mut NativeWorldHost,
    ) -> Option<MenuAction> {
        if ev.msg == WM_SYSKEYDOWN && ev.key == VK_F4 {
            return Some(MenuAction::QuitApp);
        }

        // `VK_PAUSE` toggles `CGameApp::m_bPaused` globally (`main_loop.cpp:309`).
        if ev.msg == WM_KEYDOWN && ev.key == VK_PAUSE {
            self.hud.paused = !self.hud.paused;
            host.env.paused = self.hud.paused;
            return None;
        }

        match &mut self.screen {
            MenuScreen::MainMenu { selected } => {
                if ev.msg == WM_KEYDOWN {
                    if ev.key == VK_RETURN && *selected == 102 {
                        let vfs = Arc::clone(&host.env.vfs);
                        self.open_single_player(&vfs);
                    } else if ev.key == VK_DOWN {
                        // Retail button cycle order from 102 -> 104 -> 105 -> 108 -> ...
                        *selected = match *selected {
                            102 => 104,
                            104 => 105,
                            105 => 108,
                            108 => 101,
                            101 => 106,
                            106 => 103,
                            103 => 107,
                            _ => 102,
                        };
                    } else if ev.key == VK_UP {
                        *selected = match *selected {
                            102 => 107,
                            107 => 103,
                            103 => 106,
                            106 => 101,
                            101 => 108,
                            108 => 105,
                            105 => 104,
                            _ => 102,
                        };
                    }
                } else if ev.msg == WM_LBUTTONUP
                    && (596..=720).contains(&ev.x)
                    && (82..=206).contains(&ev.y)
                {
                    let vfs = Arc::clone(&host.env.vfs);
                    self.open_single_player(&vfs);
                }
            }
            MenuScreen::SinglePlayer {
                saves,
                scroll_pos,
                selected,
                drag_part,
                btn_down,
            } => {
                if ev.msg == WM_LBUTTONDOWN {
                    // Scrollbar up arrow (`atop`): x=[315, 343], y=[409, 437]
                    if (315..=343).contains(&ev.x) && (409..=437).contains(&ev.y) {
                        *drag_part = 2;
                        *btn_down = 0;
                    // Scrollbar down arrow (`abot`): x=[315, 343], y=[440, 468]
                    } else if (315..=343).contains(&ev.x) && (440..=468).contains(&ev.y) {
                        *drag_part = 0;
                        *btn_down = 0;
                    // Save list rows (`Med_ListMouse`): x=[357, 439], y=[417, 467], step=13
                    } else if (357..=439).contains(&ev.x) && (417..=467).contains(&ev.y) {
                        let row = ((ev.y - 417) / 13) as usize;
                        let idx = *scroll_pos + row;
                        if idx < saves.len() {
                            *selected = idx;
                        }
                        *btn_down = 0;
                    } else if (323..=476).contains(&ev.x) && (120..=168).contains(&ev.y) {
                        *btn_down = 109;
                    } else if (323..=476).contains(&ev.x) && (355..=403).contains(&ev.y) {
                        *btn_down = 110;
                    } else if (323..=476).contains(&ev.x) && (485..=533).contains(&ev.y) {
                        *btn_down = 2;
                    } else {
                        *btn_down = 0;
                    }
                } else if ev.msg == WM_LBUTTONUP {
                    let prev_btn = *btn_down;
                    *drag_part = -1;
                    *btn_down = 0;
                    if prev_btn == 109 && (323..=476).contains(&ev.x) && (120..=168).contains(&ev.y)
                    {
                        return Some(MenuAction::StartNewGame);
                    }
                    if prev_btn == 110 && (323..=476).contains(&ev.x) && (355..=403).contains(&ev.y)
                    {
                        if let Some(entry) = saves.get(*selected) {
                            return Some(MenuAction::LoadSaveCp1251(entry.cp1251.clone()));
                        }
                    } else if prev_btn == 2
                        && (323..=476).contains(&ev.x)
                        && (485..=533).contains(&ev.y)
                    {
                        self.screen = MenuScreen::MainMenu { selected: 102 };
                    } else if (357..=439).contains(&ev.x) && (417..=467).contains(&ev.y) {
                        let row = ((ev.y - 417) / 13) as usize;
                        let idx = *scroll_pos + row;
                        if idx < saves.len() {
                            *selected = idx;
                        }
                    }
                } else if ev.msg == WM_KEYDOWN && ev.key == VK_ESCAPE {
                    self.screen = MenuScreen::MainMenu { selected: 102 };
                }
            }
            MenuScreen::InGame => {
                if ev.msg == WM_KEYDOWN {
                    if ev.key == VK_ESCAPE {
                        if self.hud.radio
                            || self.hud.f1
                            || self.hud.f2
                            || self.hud.f3
                            || self.hud.f4
                            || self.hud.map
                        {
                            self.hud.radio = false;
                            self.hud.f1 = false;
                            self.hud.f2 = false;
                            self.hud.f3 = false;
                            self.hud.f4 = false;
                            self.hud.map = false;
                            return None;
                        }
                        host.env.input.clear_keys();
                        self.screen = MenuScreen::EscMenu { selected: 0 };
                        return None;
                    }
                    if let Ok(vk) = usize::try_from(ev.key) {
                        host.env.input.set_key(vk, true);
                        self.handle_ingame_hud_toggle(ev.key, host);
                    }
                } else if ev.msg == WM_KEYUP
                    && let Ok(vk) = usize::try_from(ev.key)
                {
                    host.env.input.set_key(vk, false);
                }
            }
            MenuScreen::EscMenu { selected } => {
                if ev.msg == WM_KEYDOWN {
                    match ev.key {
                        VK_DOWN => *selected = (*selected + 1) % 8,
                        VK_UP => *selected = (*selected + 7) % 8,
                        VK_ESCAPE => self.screen = MenuScreen::InGame,
                        VK_RETURN if *selected == 7 => {
                            self.screen = MenuScreen::ExitConfirm { selected: 0 };
                        }
                        _ => {}
                    }
                }
            }
            MenuScreen::ExitConfirm { selected } => {
                if ev.msg == WM_KEYDOWN {
                    match ev.key {
                        VK_DOWN => *selected = (*selected + 1) % 3,
                        VK_UP => *selected = (*selected + 2) % 3,
                        VK_ESCAPE => self.screen = MenuScreen::EscMenu { selected: 7 },
                        VK_RETURN if *selected == 1 => return Some(MenuAction::QuitApp),
                        VK_RETURN if *selected == 0 => {
                            self.screen = MenuScreen::EscMenu { selected: 7 };
                        }
                        _ => {}
                    }
                }
            }
        }
        None
    }

    fn handle_ingame_hud_toggle(&mut self, vk: i16, host: &NativeWorldHost) {
        let Ok(vk_u8) = u8::try_from(vk) else {
            return;
        };
        let is_act = |act_idx: usize, fallback_vk: i16| {
            host.env
                .input
                .resolve_vk_for_action(act_idx)
                .map_or(vk == fallback_vk, |bound| {
                    bound == vk_u8 || vk == fallback_vk
                })
        };
        if is_act(39, VK_F1) {
            self.hud.f1 = !self.hud.f1;
        } else if is_act(36, VK_F2) {
            self.hud.f2 = !self.hud.f2;
        } else if is_act(37, VK_F3) {
            self.hud.f3 = !self.hud.f3;
        } else if is_act(44, VK_F4) {
            self.hud.f4 = !self.hud.f4;
        } else if is_act(35, 0x09) || vk == b'M' as i16 {
            self.hud.map = !self.hud.map;
        } else if is_act(31, 0x74) || vk == b'R' as i16 {
            self.hud.radio = !self.hud.radio;
        }
    }
}
