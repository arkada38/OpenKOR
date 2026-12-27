//! Top-level [`UiController`] composing retail front-end/loading/ESC menus, HUD,
//! singleplayer `F1–F3` overlay freeze, economy/radio dialogs, `dev_menu`, tooltips,
//! and virtual touch controls into a single deterministic headless state machine.

use openkor_formats::wire::truck::DEFAULT_COMPACT_ALT_KEYS;
use openkor_vfs::Vfs;

use crate::dev_menu::DevMenuState;
use crate::draw_list::{LogicalCanvas, UiDrawList};
use crate::economy::EconomyDialog;
use crate::hud::{ContextPanelSnapshot, HudSnapshot, HudState};
use crate::input::{
    GamepadNav, TouchContextButton, TouchDrawerButton, TouchDriveState, TouchGearButton,
    TouchHudHit, TouchPhase, TouchQuickButton, UiAction, UiInputEvent, UiKey, UiMouseButton,
    UiOptions, VirtualTouchControls,
};
use crate::menus::{DEFAULT_GAMEPAD_KEYS, DEFAULT_RETAIL_KEYS, MenuPointerState, UiScreen};
use crate::mess::MessTable;
use crate::openkor_settings::{OpenKorSettings, normalize_msaa_samples};
use crate::widgets::{CursorContext, TooltipTracker, draw_retail_cursor};

/// Complete headless UI controller owned by `openkor-app` (`LiveGameSession`).
#[derive(Debug, Clone)]
pub struct UiController {
    pub screen: UiScreen,
    pub hud: HudState,
    pub mess: MessTable,
    pub economy: Option<EconomyDialog>,
    pub dev_menu: DevMenuState,
    pub options: UiOptions,
    pub touch: VirtualTouchControls,
    pub touch_drive: TouchDriveState,
    pub active_driver: String,
    pub default_profile: String,
    pub active_keys: [u8; 47],
    pub active_alt_keys: [u8; 47],
    /// Enumerated input devices for `Controls` (`["Keyboard", ...gamepads]`).
    pub control_devices: Vec<String>,
    /// Active gamepad button bindings (`0..=15` -> `J B1..J B16`, `-1` = unbound).
    pub active_gamepad_keys: [i16; 47],
    pub pointer_pos: (f32, f32),
    pub menu_ptr: MenuPointerState,
    pub tooltip: TooltipTracker,
    /// Active multiplayer role (`0` = singleplayer, `1` = host, `2` = client).
    pub mp_mode: u8,
    /// One-shot flag set when a pointer/touch press hits an active text-edit box so a user who
    /// manually hid the Android soft keyboard can reopen it by tapping the box again.
    ime_reopen_requested: bool,
}

impl Default for UiController {
    fn default() -> Self {
        Self::new(true, "DRIVER.pl1")
    }
}

impl UiController {
    #[must_use]
    pub fn new(start_in_menu: bool, default_profile: impl Into<String>) -> Self {
        let prof = default_profile.into();
        let driver = prof
            .strip_suffix(".pl1")
            .or_else(|| prof.strip_suffix(".PL1"))
            .unwrap_or(&prof)
            .to_owned();
        Self {
            screen: if start_in_menu {
                UiScreen::default()
            } else {
                UiScreen::InGame
            },
            hud: HudState::new_default(),
            mess: MessTable::empty_with_defaults(),
            economy: None,
            dev_menu: DevMenuState::default(),
            options: UiOptions::default(),
            touch: VirtualTouchControls::default(),
            touch_drive: TouchDriveState::default(),
            active_driver: if driver.is_empty() {
                "Driver".to_owned()
            } else {
                driver
            },
            default_profile: prof,
            active_keys: DEFAULT_RETAIL_KEYS,
            // Deviation DEV-016: initialize compact secondary alternates (`Shift`, `[`, `]`, `Q`, `E`, `=`, `-`).
            active_alt_keys: DEFAULT_COMPACT_ALT_KEYS,
            control_devices: vec!["Keyboard".to_owned()],
            active_gamepad_keys: DEFAULT_GAMEPAD_KEYS,
            pointer_pos: (0.0, 0.0),
            menu_ptr: MenuPointerState::default(),
            tooltip: TooltipTracker::default(),
            mp_mode: 0,
            ime_reopen_requested: false,
        }
    }

    /// Updates enumerated input devices and active gamepad bindings on `UiController` and any open `Controls` screen.
    pub fn set_control_devices(&mut self, mut devices: Vec<String>, pad_keys: [i16; 47]) {
        if devices.is_empty() {
            devices.push("Keyboard".to_owned());
        }
        self.control_devices = devices;
        self.active_gamepad_keys = pad_keys;
        if let UiScreen::Controls {
            devices: screen_devs,
            device_idx,
            pad_keys: screen_pad,
            orig_pad_keys,
            ..
        } = &mut self.screen
        {
            *screen_devs = self.control_devices.clone();
            if *device_idx >= screen_devs.len() {
                *device_idx = 0;
            }
            if **screen_pad == **orig_pad_keys {
                **screen_pad = pad_keys;
                **orig_pad_keys = pad_keys;
            }
        }
    }

    fn sync_newly_opened_controls(&mut self, was_controls: bool, actions: &[UiAction]) {
        for act in actions {
            if let UiAction::SaveGamepadBindings { button_keys, .. } = act {
                self.active_gamepad_keys = *button_keys;
            }
        }
        if !was_controls
            && let UiScreen::Controls {
                devices,
                pad_keys,
                orig_pad_keys,
                ..
            } = &mut self.screen
        {
            *devices = self.control_devices.clone();
            **pad_keys = self.active_gamepad_keys;
            **orig_pad_keys = self.active_gamepad_keys;
        }
    }

    /// Loads retail `mess.txt` localization entries, `openkor.ini` (migrating legacy user keys
    /// from `dev_menu.ini` once if absent), and `dev_menu.ini` debug flags/bookmarks via `vfs`.
    pub fn load_mess(&mut self, vfs: &dyn Vfs) {
        self.mess = MessTable::load_from_vfs(vfs);
        let (openkor, _) = OpenKorSettings::load_or_migrate(vfs);
        self.options.openkor = openkor;
        self.options.top_hud = openkor.top_hud;
        self.options.touch_hud = openkor.touch_hud;
        self.dev_menu.load_ini(vfs, &mut self.options);
    }

    /// Synchronizes adapter MSAA capabilities (`bit0=1x, bit1=2x, bit2=4x`) and the effective
    /// active sample count reported by `RenderEngine` across `UiOptions` and `DevMenuState`.
    ///
    /// When the adapter clamps MSAA below the loaded/persisted value (e.g. a `1x`-only software
    /// adapter), the clamp stays runtime-only without flipping persisted `preset` to `Custom` or
    /// overwriting `openkor.ini`.
    pub fn sync_msaa_capabilities(&mut self, supported_mask: u8, active_samples: u32) {
        let norm = normalize_msaa_samples(active_samples);
        self.options.supported_msaa_mask = supported_mask | 0b001;
        if norm != self.options.openkor.msaa_samples {
            self.options
                .openkor_cli_shadow
                .preset
                .get_or_insert(self.options.openkor.preset);
            self.options
                .openkor_cli_shadow
                .msaa_samples
                .get_or_insert(self.options.openkor.msaa_samples);
            self.options.openkor.msaa_samples = norm;
        }
        self.dev_menu.sync_from_openkor(&self.options);
    }

    /// Advances monotonic UI time (in ms) for EditBox 300 ms cursor blink, Controls 500 ms
    /// rebind blink, 500 ms retail hover tooltips, held slider arrow repeat, animated Gas pump,
    /// CB Radio conversation timers, and `dev_menu` toast/caret timers.
    pub fn tick(&mut self, dt_ms: f64) -> Vec<UiAction> {
        self.tooltip.tick(dt_ms);
        self.dev_menu.tick(dt_ms);
        self.hud.tick(dt_ms);
        let mut actions =
            self.screen
                .tick_held_controls(dt_ms, &mut self.menu_ptr, &mut self.options);
        if let Some(dlg) = self.economy.as_mut() {
            dlg.tick_held_scroll(dt_ms, &mut self.menu_ptr);
            let (dlg_acts, should_close) = dlg.tick(dt_ms);
            actions.extend(dlg_acts);
            if should_close {
                self.economy = None;
            }
        }
        actions
    }

    /// Returns `true` when the active UI blocks vehicle driving inputs (menus, modal dialogs, `dev_menu`, or frozen singleplayer `F1–F3`).
    #[must_use]
    pub fn captures_gameplay_input(&self) -> bool {
        self.screen != UiScreen::InGame
            || self.economy.is_some()
            || self.dev_menu.open
            || (self.mp_mode == 0 && self.hud.any_side_panel_open())
    }

    /// Returns `true` when the active screen is a full-screen 2D front-end or loading screen (no 3D world behind it).
    #[must_use]
    pub fn is_front_end(&self) -> bool {
        self.screen.is_front_end() || self.screen.is_loading()
    }

    /// Returns `true` when the 3D world should be frozen behind a captured `GrabbedScene` backdrop
    /// (ESC pause menus, singleplayer `F1–F3` side overlays, `F4` Exchange, `F5` CB Radio/Conversation,
    /// or End-Game viewer — NOT live-3D Gas/Service stations, `dev_menu`, or active multiplayer).
    #[must_use]
    pub fn freezes_world_with_backdrop(&self) -> bool {
        if self.mp_mode != 0 {
            return self
                .economy
                .as_ref()
                .is_some_and(EconomyDialog::freezes_world_with_backdrop);
        }
        self.screen.is_esc_modal()
            || (self.screen == UiScreen::InGame && self.hud.any_side_panel_open())
            || self
                .economy
                .as_ref()
                .is_some_and(EconomyDialog::freezes_world_with_backdrop)
    }

    /// Returns `true` when an active text-editing control accepts OS/mobile IME text input.
    ///
    /// Precedence matches [`Self::handle_input`]: an open `dev_menu` intercepts all text input
    /// before underlying screens, active `EconomyDialog`s have no text boxes, and otherwise only
    /// an unobstructed focused `RetailEditBox` requests IME input.
    #[must_use]
    pub fn wants_text_input(&self) -> bool {
        if self.dev_menu.open {
            return self.dev_menu.active_edit_id != 0;
        }
        if self.economy.is_some() {
            return false;
        }
        self.screen.wants_text_input()
    }

    /// Consumes a pending one-shot request to re-show the OS/mobile IME after an edit-box tap.
    pub fn take_ime_reopen_request(&mut self) -> bool {
        std::mem::take(&mut self.ime_reopen_requested)
    }

    /// Clears transient touch and pointer press/drag states (call on Android `Suspended` or screen transitions).
    /// Preserves any latched parking brake across modal visits so the truck stays braked upon return.
    pub fn clear_touches(&mut self) {
        self.touch.clear();
        self.touch_drive = TouchDriveState {
            active: self.touch.handbrake_latched,
            handbrake: self.touch.handbrake_latched,
            ..TouchDriveState::default()
        };
        self.menu_ptr.clear_active();
        if let Some(dlg) = self.economy.as_mut() {
            dlg.clear_pointer_drags();
        }
    }

    /// Full touchscreen session reset (clears active touches, collapses Cab Drawer, and releases
    /// any latched parking brake when leaving a world or loading a fresh game).
    pub fn reset_touch_session(&mut self) {
        self.touch.reset_session();
        self.touch_drive = TouchDriveState::default();
        self.menu_ptr.clear_active();
    }

    /// Computes the active [`LogicalCanvas`] for the given physical viewport size.
    #[must_use]
    pub fn active_canvas(&self, viewport_w: u32, viewport_h: u32) -> LogicalCanvas {
        if self.screen.is_front_end() {
            LogicalCanvas::menu_800x600()
        } else {
            LogicalCanvas::full_viewport(viewport_w, viewport_h)
        }
    }

    /// Resolves effective Win32 virtual key for an input event (falling back to the canonical
    /// VK of `key` when synthetic tests pass `vk == 0`).
    fn effective_vk(key: UiKey, vk: u8) -> u8 {
        if vk != 0 {
            return vk;
        }
        match key {
            UiKey::Tab => 0x09,
            UiKey::F1 => 0x70,
            UiKey::F2 => 0x71,
            UiKey::F3 => 0x72,
            UiKey::F4 => 0x73,
            UiKey::F5 => 0x74,
            UiKey::F6 => 0x75,
            UiKey::NumAdd => 0x6B,
            UiKey::NumSub => 0x6D,
            UiKey::Char(ch) if ch.is_ascii_alphabetic() => ch.to_ascii_uppercase() as u8,
            _ => 0,
        }
    }

    /// Returns `true` when `(key, vk)` matches the player's primary or secondary key binding
    /// for retail action slot `action` (`0..47`).
    #[must_use]
    fn matches_action(&self, action: usize, key: UiKey, vk: u8) -> bool {
        let evk = Self::effective_vk(key, vk);
        evk != 0
            && action < self.active_keys.len()
            && (self.active_keys[action] == evk || self.active_alt_keys[action] == evk)
    }

    /// Processes a [`UiInputEvent`], mutates UI state, and returns `(consumed, actions)`.
    pub fn handle_input(
        &mut self,
        event: &UiInputEvent,
        viewport_w: u32,
        viewport_h: u32,
        snap: &HudSnapshot,
        vfs: &dyn Vfs,
    ) -> (bool, Vec<UiAction>) {
        let vw = viewport_w.max(1) as f32;
        let vh = viewport_h.max(1) as f32;
        let canvas = self.active_canvas(viewport_w, viewport_h);
        let (cw, ch) = canvas.size();

        match event {
            UiInputEvent::PointerMove { x, y } => {
                self.pointer_pos = (*x, *y);
                let (lx, ly) = canvas.physical_to_logical(*x, *y, vw, vh);
                self.menu_ptr.pos = (lx, ly);
                self.tooltip.note_activity();
                if self.dev_menu.open {
                    let acts = self
                        .dev_menu
                        .handle_pointer_move(lx, ly, cw, ch, &mut self.options);
                    return (true, acts);
                }
                if let Some(dlg) = self.economy.as_mut() {
                    let hov = dlg.tooltip_control_id(lx, ly, cw, ch, snap);
                    self.tooltip.set_hovered(hov);
                    dlg.handle_pointer_move(lx, ly, cw, ch);
                    return (true, Vec::new());
                }
                if self.screen != UiScreen::InGame {
                    let hov = self.screen.hovered_control_id(lx, ly, cw, ch);
                    self.tooltip.set_hovered(hov);
                    let acts = self.screen.handle_pointer_move(
                        lx,
                        ly,
                        cw,
                        ch,
                        &mut self.menu_ptr,
                        &mut self.options,
                    );
                    return (true, acts);
                }
                if snap.replay.active {
                    let hov = crate::hud::vtr_hit_test(lx, ly, cw, ch).map(|(id, _)| id);
                    self.tooltip.set_hovered(hov);
                    let (_, _, _, panel_r) = crate::hud::vtr_panel_layout(cw, ch);
                    return (panel_r.contains(lx, ly), Vec::new());
                }
                self.tooltip.set_hovered(None);
                (self.captures_gameplay_input(), Vec::new())
            }
            UiInputEvent::PointerButton {
                button: UiMouseButton::Left,
                pressed: true,
                x,
                y,
            } => {
                self.pointer_pos = (*x, *y);
                self.tooltip.note_activity();
                let (lx, ly) = canvas.physical_to_logical(*x, *y, vw, vh);
                self.menu_ptr.pos = (lx, ly);
                if self.dev_menu.open {
                    let acts =
                        self.dev_menu
                            .handle_click(lx, ly, cw, ch, snap, &mut self.options, vfs);
                    if self.dev_menu.active_edit_id != 0 {
                        self.ime_reopen_requested = true;
                    }
                    return (true, acts);
                }
                if let Some(dlg) = self.economy.as_mut() {
                    dlg.handle_pointer_press(lx, ly, cw, ch, snap, &mut self.menu_ptr);
                    return (true, Vec::new());
                }
                if self.screen != UiScreen::InGame {
                    let acts = self.screen.handle_pointer_press(
                        lx,
                        ly,
                        cw,
                        ch,
                        &mut self.menu_ptr,
                        &mut self.options,
                        vfs,
                    );
                    self.dev_menu.sync_from_openkor(&self.options);
                    if self.screen.hit_test_edit_box(lx, ly, ch) && self.wants_text_input() {
                        self.ime_reopen_requested = true;
                    }
                    return (true, acts);
                }
                if snap.replay.active {
                    let (_, _, _, panel_r) = crate::hud::vtr_panel_layout(cw, ch);
                    if let Some((id, _)) = crate::hud::vtr_hit_test(lx, ly, cw, ch) {
                        self.menu_ptr.clear_active();
                        self.menu_ptr.pressed_button_id = Some(id);
                        return (true, Vec::new());
                    }
                    if panel_r.contains(lx, ly) {
                        return (true, Vec::new());
                    }
                }
                (false, Vec::new())
            }
            UiInputEvent::PointerButton {
                button: UiMouseButton::Left,
                pressed: false,
                x,
                y,
            } => {
                self.pointer_pos = (*x, *y);
                self.tooltip.note_activity();
                let (lx, ly) = canvas.physical_to_logical(*x, *y, vw, vh);
                self.menu_ptr.pos = (lx, ly);
                if self.dev_menu.open {
                    self.dev_menu.handle_pointer_release(&mut self.options, vfs);
                    return (true, Vec::new());
                }
                if let Some(dlg) = self.economy.as_mut() {
                    let (acts, close) =
                        dlg.handle_pointer_release(lx, ly, cw, ch, snap, &mut self.menu_ptr);
                    if close {
                        self.economy = None;
                    }
                    return (true, acts);
                }
                if self.screen != UiScreen::InGame {
                    let was_controls = matches!(self.screen, UiScreen::Controls { .. });
                    let acts = self.screen.handle_pointer_release(
                        lx,
                        ly,
                        cw,
                        ch,
                        &mut self.menu_ptr,
                        &mut self.options,
                        vfs,
                        &self.mess,
                        &mut self.active_driver,
                        &mut self.default_profile,
                        &mut self.active_keys,
                        &mut self.active_alt_keys,
                    );
                    self.sync_newly_opened_controls(was_controls, &acts);
                    self.dev_menu.sync_from_openkor(&self.options);
                    if snap.mp_mode != 0 && matches!(self.screen, UiScreen::EscMenu { .. }) {
                        self.screen = UiScreen::MpEscMenu {
                            selected: 0,
                            is_host: snap.mp_mode == 1,
                        };
                    }
                    return (true, acts);
                }
                if snap.replay.active {
                    let pressed = self.menu_ptr.pressed_button_id.take();
                    self.menu_ptr.clear_active();
                    if let Some(pid) = pressed
                        && let Some((hid, cmd)) = crate::hud::vtr_hit_test(lx, ly, cw, ch)
                        && hid == pid
                    {
                        return (true, vec![UiAction::ReplayControl(cmd)]);
                    }
                    let (_, _, _, panel_r) = crate::hud::vtr_panel_layout(cw, ch);
                    return (panel_r.contains(lx, ly), Vec::new());
                }
                self.menu_ptr.clear_active();
                (false, Vec::new())
            }
            UiInputEvent::PointerButton {
                button: UiMouseButton::Right,
                pressed: true,
                x,
                y,
            } => {
                self.pointer_pos = (*x, *y);
                self.tooltip.note_activity();
                let (lx, ly) = canvas.physical_to_logical(*x, *y, vw, vh);
                self.menu_ptr.pos = (lx, ly);
                if self.dev_menu.open || self.economy.is_some() {
                    return (true, Vec::new());
                }
                if self.screen != UiScreen::InGame {
                    self.screen.handle_secondary_pointer_press(lx, ly);
                    return (true, Vec::new());
                }
                (false, Vec::new())
            }
            UiInputEvent::Wheel { delta_y } => {
                self.tooltip.note_activity();
                if self.dev_menu.open {
                    let (cw, ch) = canvas.size();
                    self.dev_menu.handle_wheel(*delta_y, snap, cw, ch);
                    return (true, Vec::new());
                }
                if let Some(dlg) = self.economy.as_mut() {
                    dlg.handle_wheel(*delta_y, snap);
                    return (true, Vec::new());
                }
                if self.screen != UiScreen::InGame {
                    self.screen.handle_wheel(*delta_y);
                    return (true, Vec::new());
                }
                (false, Vec::new())
            }
            UiInputEvent::Touch { id, phase, x, y } => {
                if self.captures_gameplay_input() {
                    // Tap anywhere while a frozen singleplayer F1–F3 side overlay is open to
                    // dismiss it cleanly on touchscreens (mirroring keyboard Esc/F1–F3).
                    if *phase == TouchPhase::Started
                        && self.options.show_touch_controls
                        && self.screen == UiScreen::InGame
                        && !self.dev_menu.open
                        && self.economy.is_none()
                        && self.hud.any_side_panel_open()
                    {
                        self.hud.close_side_panels();
                        return (true, Vec::new());
                    }
                    // Allow tapping the matching quick toggle (`CB`/`F4`) or modal close (`X`)
                    // button to dismiss escapable in-game economy modals on touchscreens.
                    if *phase == TouchPhase::Started
                        && self.options.show_touch_controls
                        && self.screen == UiScreen::InGame
                        && !self.dev_menu.open
                        && let Some(dlg) = self.economy.as_ref()
                        && !matches!(dlg, EconomyDialog::EndGame { .. })
                        && let Some(qb) = crate::input::hit_test_quick_button_ex(
                            *x,
                            *y,
                            vw,
                            vh,
                            self.options.top_hud,
                            self.options.touch_hud,
                        )
                    {
                        let close_toggle = matches!(
                            (qb, dlg),
                            (
                                TouchQuickButton::Radio,
                                EconomyDialog::CbRadio { .. }
                                    | EconomyDialog::CbConversation { .. },
                            ) | (TouchQuickButton::CompanyF4, EconomyDialog::Exchange { .. })
                        );
                        if close_toggle {
                            self.economy = None;
                            self.menu_ptr.clear_active();
                            return (true, Vec::new());
                        }
                        if qb == TouchQuickButton::Pause {
                            self.menu_ptr.clear_active();
                            let (acts, close) =
                                self.economy.as_mut().map_or((Vec::new(), false), |d| {
                                    d.handle_nav(Some(UiKey::Escape), None, snap)
                                });
                            if close {
                                self.economy = None;
                            }
                            return (true, acts);
                        }
                    }
                    // Full modal touch routing so Push buttons (activate on release) and Sliders
                    // (track drag) work seamlessly on Android / touchscreens.
                    let mapped = match phase {
                        TouchPhase::Started => Some(UiInputEvent::PointerButton {
                            button: UiMouseButton::Left,
                            pressed: true,
                            x: *x,
                            y: *y,
                        }),
                        TouchPhase::Moved => Some(UiInputEvent::PointerMove { x: *x, y: *y }),
                        TouchPhase::Ended => Some(UiInputEvent::PointerButton {
                            button: UiMouseButton::Left,
                            pressed: false,
                            x: *x,
                            y: *y,
                        }),
                        TouchPhase::Cancelled => {
                            self.menu_ptr.clear_active();
                            if let Some(dlg) = self.economy.as_mut() {
                                dlg.clear_pointer_drags();
                            }
                            None
                        }
                    };
                    if let Some(ev) = mapped {
                        return self.handle_input(&ev, viewport_w, viewport_h, snap, vfs);
                    }
                    return (true, Vec::new());
                }
                if !self.options.show_touch_controls {
                    return (false, Vec::new());
                }
                // In-game virtual touch driving controls (3-layer HUD + interactive zones)
                let was_tracked = self.touch.tracks_touch(*id);
                let (drive, hit) = self.touch.handle_touch_ex(
                    *id,
                    *phase,
                    *x,
                    *y,
                    vw,
                    vh,
                    self.options.top_hud,
                    self.options.touch_hud,
                    snap,
                    self.hud.map_mode,
                );
                let is_tracked = self.touch.tracks_touch(*id);
                let consumed = was_tracked || is_tracked || hit.is_some();
                self.touch_drive = drive;
                let mut acts = Vec::new();
                if let Some(hit) = hit {
                    let is_mp = snap.mp_mode != 0;
                    let is_truckball = is_mp && snap.mp_race_type == 2;
                    match hit {
                        TouchHudHit::Quick(qb) => match qb {
                            TouchQuickButton::Drawer => {
                                self.touch.drawer_open = !self.touch.drawer_open;
                                if !self.touch.drawer_open {
                                    self.touch.clear_horn_touches();
                                    self.touch_drive = self.touch.compute_drive_state_ex(
                                        vw,
                                        vh,
                                        self.options.touch_hud,
                                    );
                                }
                            }
                            TouchQuickButton::Pause => {
                                self.clear_touches();
                                if is_mp {
                                    self.screen = UiScreen::MpEscMenu {
                                        selected: 0,
                                        is_host: snap.mp_mode == 1,
                                    };
                                } else {
                                    self.screen = UiScreen::EscMenu { selected: 0 };
                                    acts.push(UiAction::SetPaused(true));
                                }
                            }
                            TouchQuickButton::Map if !is_truckball => self.hud.cycle_map(),
                            TouchQuickButton::CompanyF4 if !is_mp => {
                                self.clear_touches();
                                self.hud.close_side_panels();
                                self.economy = Some(EconomyDialog::open_exchange());
                            }
                            TouchQuickButton::Radio if !is_mp => {
                                self.clear_touches();
                                self.hud.close_side_panels();
                                self.economy = Some(EconomyDialog::open_cb_radio(&snap.cb_targets));
                                acts.push(UiAction::RequestCbRadioScan);
                            }
                            TouchQuickButton::Camera => acts.push(UiAction::ToggleCameraMode),
                            _ => {}
                        },
                        TouchHudHit::Context(cb) => match cb {
                            TouchContextButton::Interact if !is_mp => {
                                acts.extend(self.trigger_num_add_interaction(snap));
                            }
                            TouchContextButton::StartEngine => {
                                acts.push(UiAction::ToggleIgnition);
                            }
                            TouchContextButton::Emergency911 if !is_mp => {
                                acts.push(UiAction::Call911Recovery);
                            }
                            TouchContextButton::Wipers => acts.push(UiAction::ToggleWipers),
                            TouchContextButton::Lights => acts.push(UiAction::ToggleHeadlights),
                            TouchContextButton::Trailer => acts.push(UiAction::ToggleHitch),
                            _ => {}
                        },
                        TouchHudHit::Drawer(db) => match db {
                            TouchDrawerButton::Engine => acts.push(UiAction::ToggleIgnition),
                            TouchDrawerButton::Wipers => acts.push(UiAction::ToggleWipers),
                            TouchDrawerButton::Lights => acts.push(UiAction::ToggleHeadlights),
                            TouchDrawerButton::Trailer => acts.push(UiAction::ToggleHitch),
                            TouchDrawerButton::Handbrake => {
                                self.touch.handbrake_latched = !self.touch.handbrake_latched;
                                self.touch_drive = self.touch.compute_drive_state_ex(
                                    vw,
                                    vh,
                                    self.options.touch_hud,
                                );
                            }
                            TouchDrawerButton::Horn => {}
                            TouchDrawerButton::Pager => acts.push(UiAction::CyclePager),
                            TouchDrawerButton::HudF2
                                if !snap.paused && (!is_mp || is_truckball) =>
                            {
                                self.clear_touches();
                                self.hud.toggle_f2();
                            }
                            TouchDrawerButton::HudF3 if !snap.paused && !is_mp => {
                                self.clear_touches();
                                self.hud.toggle_f3();
                            }
                            TouchDrawerButton::DropOrder
                                if !is_mp && snap.active_order.is_some() =>
                            {
                                acts.push(UiAction::DropOrdersForfeit);
                            }
                            TouchDrawerButton::SteerMode => {
                                self.options.touch_hud.steer_mode =
                                    self.options.touch_hud.steer_mode.toggled();
                                self.touch.clear_slider_touches();
                                self.options.save_openkor_ini(vfs);
                                self.touch_drive = self.touch.compute_drive_state_ex(
                                    vw,
                                    vh,
                                    self.options.touch_hud,
                                );
                            }
                            TouchDrawerButton::Emergency911 if !is_mp => {
                                self.touch.drawer_open = false;
                                acts.push(UiAction::Call911Recovery);
                            }
                            _ => {}
                        },
                        TouchHudHit::Gear(TouchGearButton::Up) => acts.push(UiAction::GearUp),
                        TouchHudHit::Gear(TouchGearButton::Down) => acts.push(UiAction::GearDown),
                        TouchHudHit::PagerZone => acts.push(UiAction::CyclePager),
                        TouchHudHit::MinimapZone if !is_truckball => self.hud.cycle_map(),
                        TouchHudHit::BottomPromptZone if !is_mp => {
                            acts.extend(self.trigger_num_add_interaction(snap));
                        }
                        _ => {}
                    }
                }
                // Emit TouchDrive *after* quick/drawer handling so modal opens that call
                // `clear_touches()` flush a cleared TouchDriveState instead of stuck pedals.
                if consumed {
                    acts.insert(0, UiAction::TouchDrive(self.touch_drive));
                }
                (consumed, acts)
            }
            UiInputEvent::TextInput(s) => {
                self.tooltip.note_activity();
                if self.dev_menu.open {
                    let _ = self.dev_menu.handle_text_input(s);
                    return (true, Vec::new());
                }
                if self.screen != UiScreen::InGame {
                    let acts = self.screen.handle_nav(
                        None,
                        0,
                        None,
                        Some(s.as_str()),
                        &mut self.options,
                        vfs,
                        &self.mess,
                        &mut self.active_driver,
                        &mut self.default_profile,
                        &mut self.active_keys,
                        &mut self.active_alt_keys,
                    );
                    return (true, acts);
                }
                (false, Vec::new())
            }
            UiInputEvent::Key {
                key,
                vk,
                pressed: true,
                shift,
                ctrl,
            } => {
                self.tooltip.note_activity();
                // Unified PBR + 3D cabin hot-reload shortcut (`Ctrl+F5`) works globally ahead of
                // `dev_menu.open` and bare `F5` (`CbRadio`).
                if *ctrl && *key == UiKey::F5 {
                    self.dev_menu.set_status("Перезагрузка PBR и 3D-кабины...");
                    return (true, vec![UiAction::DevReloadMaterials]);
                }
                // Named 3D cabin camera preset shortcuts (`Ctrl+F6` cycle, `Ctrl+Shift+F6` lean-out,
                // `Ctrl+Home` reset to `Cam_Driver`), keeping bare `F6` (screenshot) untouched.
                if *ctrl && *key == UiKey::F6 && self.screen == UiScreen::InGame {
                    let act = if *shift {
                        UiAction::ToggleCabinLeanOut
                    } else {
                        UiAction::CycleCabinCamera
                    };
                    return (true, vec![act]);
                }
                if *ctrl && *key == UiKey::Home && self.screen == UiScreen::InGame {
                    return (true, vec![UiAction::ResetCabinSeatOffset]);
                }
                // Dev menu toggle (`F11` / `~`) works on any screen (`dev_menu.cpp:2757-2763`)
                if *key == UiKey::F11
                    || (*key == UiKey::Grave
                        && self.dev_menu.active_edit_id == 0
                        && self.screen == UiScreen::InGame)
                {
                    self.dev_menu.toggle();
                    return (true, Vec::new());
                }
                if self.dev_menu.open {
                    let acts = self
                        .dev_menu
                        .handle_nav(Some(*key), None, snap, &mut self.options);
                    return (true, acts);
                }
                if let Some(dlg) = self.economy.as_mut() {
                    let (acts, close) = dlg.handle_nav(Some(*key), None, snap);
                    if close {
                        self.economy = None;
                    }
                    return (true, acts);
                }
                if self.screen != UiScreen::InGame {
                    let was_controls = matches!(self.screen, UiScreen::Controls { .. });
                    let acts = self.screen.handle_nav(
                        Some(*key),
                        *vk,
                        None,
                        None,
                        &mut self.options,
                        vfs,
                        &self.mess,
                        &mut self.active_driver,
                        &mut self.default_profile,
                        &mut self.active_keys,
                        &mut self.active_alt_keys,
                    );
                    self.sync_newly_opened_controls(was_controls, &acts);
                    self.dev_menu.sync_from_openkor(&self.options);
                    if snap.mp_mode != 0 && matches!(self.screen, UiScreen::EscMenu { .. }) {
                        self.screen = UiScreen::MpEscMenu {
                            selected: 0,
                            is_host: snap.mp_mode == 1,
                        };
                    }
                    return (true, acts);
                }
                let is_mp = snap.mp_mode != 0;
                let is_truckball = is_mp && snap.mp_race_type == 2;
                // Retail singleplayer `F1–F3` overlay-freeze dismiss (`King_OnInput` `startup.cpp:716-720`
                // + `Shell_5116c0` `game_shell.cpp:2345-2352`): while any `F1–F3` overlay is open,
                // pressing `F1`, `F2`, `F3`, or `Esc` closes all `F1–F3` overlays and resumes gameplay
                // WITHOUT opening `EscMenu` on the first `Esc`.
                let is_f1 = self.matches_action(39, *key, *vk);
                let is_f2 = self.matches_action(36, *key, *vk);
                let is_f3 = self.matches_action(37, *key, *vk);
                if self.hud.any_side_panel_open()
                    && (is_f1 || is_f2 || (!is_mp && is_f3) || *key == UiKey::Escape)
                {
                    self.hud.close_side_panels();
                    return (true, Vec::new());
                }
                // In-game UI hotkeys respecting player keybindings (`active_keys` / `active_alt_keys`)
                if *key == UiKey::Escape {
                    self.clear_touches();
                    self.hud.f3_peek_timer_ms = 0;
                    if is_mp {
                        self.screen = UiScreen::MpEscMenu {
                            selected: 0,
                            is_host: snap.mp_mode == 1,
                        };
                        return (true, Vec::new());
                    }
                    self.screen = UiScreen::EscMenu { selected: 0 };
                    return (true, vec![UiAction::SetPaused(true)]);
                }
                if is_f1 && !snap.paused {
                    self.hud.toggle_f1();
                    return (true, Vec::new());
                }
                if is_f2 && !snap.paused && (!is_mp || is_truckball) {
                    self.hud.toggle_f2();
                    return (true, Vec::new());
                }
                if is_f3 && !snap.paused && !is_mp {
                    self.hud.toggle_f3();
                    return (true, Vec::new());
                }
                if !is_mp && !snap.paused && self.matches_action(44, *key, *vk) {
                    self.clear_touches();
                    self.hud.close_side_panels();
                    self.economy = Some(EconomyDialog::open_exchange());
                    return (true, Vec::new());
                }
                if !is_mp && !snap.paused && self.matches_action(31, *key, *vk) {
                    self.clear_touches();
                    self.hud.close_side_panels();
                    self.economy = Some(EconomyDialog::open_cb_radio(&snap.cb_targets));
                    return (true, vec![UiAction::RequestCbRadioScan]);
                }
                // Retail action `28` (`M`): toggle top rear-view mirror (`world_objects.cpp:4306`).
                if self.matches_action(28, *key, *vk) {
                    self.options.show_mirror = !self.options.show_mirror;
                    return (true, vec![UiAction::ApplyOptions(self.options.clone())]);
                }
                // Retail action `35` (`Tab`): cycle map `Off -> Full -> Minimap -> Off`
                // (`world_objects.cpp:4241-4253`); disabled in Truckball.
                if !is_truckball && self.matches_action(35, *key, *vk) {
                    self.hud.cycle_map();
                    return (true, Vec::new());
                }
                // Retail action `33` (`Num+`): buy / load / enter station (`world_objects.cpp:4221`).
                if !is_mp && !snap.paused && self.matches_action(33, *key, *vk) {
                    let acts = self.trigger_num_add_interaction(snap);
                    return (!acts.is_empty() || self.economy.is_some(), acts);
                }
                // Retail action `34` (`Num-`): forfeit / unload (`world_objects.cpp:4233`).
                if !is_mp && !snap.paused && self.matches_action(34, *key, *vk) {
                    return (true, vec![UiAction::DropOrdersForfeit]);
                }
                // Retail action `40` (`T`): trailer hitch / roadside trailer pickup.
                if !snap.paused
                    && self.matches_action(40, *key, *vk)
                    && let Some(ContextPanelSnapshot::RoadsidePresent {
                        present_id,
                        is_trailer: true,
                        ..
                    }) = snap.context_panel
                {
                    return (false, vec![UiAction::InteractPresent { present_id }]);
                }
                (false, Vec::new())
            }
            UiInputEvent::Gamepad(nav) => {
                self.tooltip.note_activity();
                if self.dev_menu.open {
                    let acts = self
                        .dev_menu
                        .handle_nav(None, Some(*nav), snap, &mut self.options);
                    return (true, acts);
                }
                if let Some(dlg) = self.economy.as_mut() {
                    let (acts, close) = dlg.handle_nav(None, Some(*nav), snap);
                    if close {
                        self.economy = None;
                    }
                    return (true, acts);
                }
                if self.screen != UiScreen::InGame {
                    let was_controls = matches!(self.screen, UiScreen::Controls { .. });
                    let acts = self.screen.handle_nav(
                        None,
                        0,
                        Some(*nav),
                        None,
                        &mut self.options,
                        vfs,
                        &self.mess,
                        &mut self.active_driver,
                        &mut self.default_profile,
                        &mut self.active_keys,
                        &mut self.active_alt_keys,
                    );
                    self.sync_newly_opened_controls(was_controls, &acts);
                    self.dev_menu.sync_from_openkor(&self.options);
                    if snap.mp_mode != 0 && matches!(self.screen, UiScreen::EscMenu { .. }) {
                        self.screen = UiScreen::MpEscMenu {
                            selected: 0,
                            is_host: snap.mp_mode == 1,
                        };
                    }
                    return (true, acts);
                }
                if *nav == GamepadNav::Menu {
                    if self.hud.close_side_panels() {
                        return (true, Vec::new());
                    }
                    if snap.mp_mode != 0 {
                        self.screen = UiScreen::MpEscMenu {
                            selected: 0,
                            is_host: snap.mp_mode == 1,
                        };
                        return (true, Vec::new());
                    }
                    self.screen = UiScreen::EscMenu { selected: 0 };
                    return (true, vec![UiAction::SetPaused(true)]);
                }
                (false, Vec::new())
            }
            UiInputEvent::GamepadButton(btn) => {
                self.tooltip.note_activity();
                (self.screen.bind_gamepad_button(*btn), Vec::new())
            }
            _ => (self.captures_gameplay_input(), Vec::new()),
        }
    }

    /// Builds the complete deterministic 2D [`UiDrawList`] for the current frame.
    /// Read-only with respect to simulation state.
    #[must_use]
    pub fn build_draw_list(
        &self,
        viewport_w: u32,
        viewport_h: u32,
        snap: &HudSnapshot,
    ) -> UiDrawList {
        let canvas = self.active_canvas(viewport_w, viewport_h);
        let clear_black = self.is_front_end() || self.freezes_world_with_backdrop();
        let mut dl = UiDrawList::new(canvas, clear_black);

        if self.is_front_end() {
            self.screen.draw(
                &mut dl,
                &self.options,
                &self.mess,
                &self.menu_ptr,
                &self.tooltip,
            );
            if self.dev_menu.open
                || self.dev_menu.effective_profiler_hud() != crate::hud::ProfilerHudMode::Off
            {
                self.dev_menu.draw(&mut dl, snap, &self.options);
            }
            return dl;
        }

        // Fullscreen End-Game Viewer (`BackWin` / `BackLoose{1,2,5}` hides top HUD bar)
        if let Some(dlg) = &self.economy
            && dlg.is_fullscreen_viewer()
        {
            dlg.draw_with_top_hud(
                &mut dl,
                snap,
                &self.mess,
                &self.menu_ptr,
                self.options.top_hud,
            );
            let hovered = dlg
                .hit_test_control_id(
                    self.menu_ptr.pos.0,
                    self.menu_ptr.pos.1,
                    viewport_w as f32,
                    viewport_h as f32,
                    snap,
                )
                .is_some();
            let tip_s = (viewport_h as f32 / 768.0).clamp(0.4, 3.0);
            self.tooltip.draw_tooltip(
                &mut dl,
                &self.mess,
                CursorContext::InGameModal,
                self.menu_ptr.pos,
                viewport_w as f32,
                tip_s,
            );
            draw_retail_cursor(
                &mut dl,
                CursorContext::InGameModal,
                self.menu_ptr.pos,
                hovered,
                tip_s,
            );
            self.dev_menu.draw(&mut dl, snap, &self.options);
            if !snap.photo_mode_active
                && self.options.openkor.achievement_toasts
                && let Some(ref toast) = snap.active_achievement_toast
            {
                crate::achievements::draw_achievement_toast(
                    &mut dl,
                    viewport_w as f32,
                    viewport_h as f32,
                    toast,
                );
            }
            return dl;
        }

        // Emit GrabbedBackdrop FIRST (before `draw_hud` and before ESC/F4/F5 modals) so the
        // retail top dashboard bar (`m16\tablo.txr`) remains visible above modals.
        // Live-3D stations (`Refuel`/`Service`) and manual pause do NOT emit `GrabbedBackdrop`.
        if self.freezes_world_with_backdrop() {
            dl.grabbed_backdrop();
        }

        // In-game 3D HUD layer (suppresses non-modal context panels & bottom prompts when modal is active)
        let side_panel_modal = self.mp_mode == 0 && self.hud.any_side_panel_open();
        crate::hud::draw_hud_ex(
            &mut dl,
            snap,
            &self.hud,
            &self.mess,
            self.options.show_hud,
            self.options.show_touch_controls,
            self.touch_drive,
            self.economy.is_some() || self.screen != UiScreen::InGame || side_panel_modal,
            self.options.top_hud,
            self.options.touch_hud,
            self.touch.drawer_open,
        );
        if self.options.show_touch_controls
            && self.screen == UiScreen::InGame
            && self.economy.is_none()
            && side_panel_modal
        {
            crate::hud::draw_modal_touch_quick_buttons(
                &mut dl,
                viewport_w as f32,
                viewport_h as f32,
                None,
                self.options.top_hud,
                self.options.touch_hud,
            );
        }

        // Modal overlays above HUD
        if let Some(dlg) = &self.economy {
            dlg.draw_with_top_hud(
                &mut dl,
                snap,
                &self.mess,
                &self.menu_ptr,
                self.options.top_hud,
            );
            if self.options.show_touch_controls
                && self.screen == UiScreen::InGame
                && !matches!(dlg, EconomyDialog::EndGame { .. })
            {
                let active_toggle = match dlg {
                    EconomyDialog::CbRadio { .. } | EconomyDialog::CbConversation { .. } => {
                        Some(TouchQuickButton::Radio)
                    }
                    EconomyDialog::Exchange { .. } => Some(TouchQuickButton::CompanyF4),
                    _ => None,
                };
                crate::hud::draw_modal_touch_quick_buttons(
                    &mut dl,
                    viewport_w as f32,
                    viewport_h as f32,
                    active_toggle,
                    self.options.top_hud,
                    self.options.touch_hud,
                );
            }
            let hovered = dlg
                .hit_test_control_id(
                    self.menu_ptr.pos.0,
                    self.menu_ptr.pos.1,
                    viewport_w as f32,
                    viewport_h as f32,
                    snap,
                )
                .is_some();
            let tip_s = (viewport_h as f32 / 768.0).clamp(0.4, 3.0);
            self.tooltip.draw_tooltip(
                &mut dl,
                &self.mess,
                CursorContext::InGameModal,
                self.menu_ptr.pos,
                viewport_w as f32,
                tip_s,
            );
            draw_retail_cursor(
                &mut dl,
                CursorContext::InGameModal,
                self.menu_ptr.pos,
                hovered,
                tip_s,
            );
        }
        if self.screen != UiScreen::InGame {
            self.screen.draw(
                &mut dl,
                &self.options,
                &self.mess,
                &self.menu_ptr,
                &self.tooltip,
            );
        } else if snap.replay.active && self.economy.is_none() {
            crate::hud::draw_replay_vtr_hud(
                &mut dl,
                snap.replay,
                self.menu_ptr.pos,
                self.menu_ptr.pressed_button_id,
            );
            let hovered = crate::hud::vtr_hit_test(
                self.menu_ptr.pos.0,
                self.menu_ptr.pos.1,
                viewport_w as f32,
                viewport_h as f32,
            )
            .is_some();
            let s = (viewport_h as f32 / 768.0).clamp(0.4, 3.0);
            self.tooltip.draw_tooltip(
                &mut dl,
                &self.mess,
                CursorContext::InGameModal,
                self.menu_ptr.pos,
                viewport_w as f32,
                s,
            );
            draw_retail_cursor(
                &mut dl,
                CursorContext::InGameModal,
                self.menu_ptr.pos,
                hovered,
                s,
            );
        }
        // Always call `dev_menu.draw` so persistent Mini-HUD / 3D labels / Scenario banner render
        // even when closed, except during `F7` Photo Mode where only the Photo Mode overlay is shown.
        if !snap.photo_mode_active {
            self.dev_menu.draw(&mut dl, snap, &self.options);
            if self.options.openkor.achievement_toasts
                && let Some(ref toast) = snap.active_achievement_toast
            {
                crate::achievements::draw_achievement_toast(
                    &mut dl,
                    viewport_w as f32,
                    viewport_h as f32,
                    toast,
                );
            }
        }
        dl
    }

    /// Executes retail `Num+` (`gf_6f33f4`) context interaction: Gas Station, Service Station,
    /// Warehouse Bay load/unload, Roadside Present, Parked Sale Truck, or Freelance Driver Hire.
    fn trigger_num_add_interaction(&mut self, snap: &HudSnapshot) -> Vec<UiAction> {
        if snap.gas_station.in_gas_zone && snap.gas_station.stopped && !snap.arcade_mode {
            self.clear_touches();
            self.hud.close_side_panels();
            self.economy = Some(EconomyDialog::open_refuel(&snap.gas_station));
            return vec![UiAction::EnterStationCabPark];
        }
        if snap.service_screen.in_service_zone && snap.service_screen.stopped {
            self.clear_touches();
            self.hud.close_side_panels();
            self.economy = Some(EconomyDialog::open_service());
            return vec![UiAction::EnterStationCabPark];
        }
        match snap.context_panel.as_ref() {
            Some(ContextPanelSnapshot::WarehouseOrder {
                town_sort_key, bay, ..
            }) => vec![UiAction::InteractWarehouseBay {
                town_sort_key: *town_sort_key,
                bay: *bay,
                unload: false,
            }],
            Some(ContextPanelSnapshot::WarehouseUnload { town_sort_key, .. }) => {
                vec![UiAction::InteractWarehouseBay {
                    town_sort_key: *town_sort_key,
                    bay: 0,
                    unload: true,
                }]
            }
            Some(ContextPanelSnapshot::RoadsidePresent {
                present_id,
                is_trailer: false,
                ..
            }) => vec![UiAction::InteractPresent {
                present_id: *present_id,
            }],
            Some(ContextPanelSnapshot::ParkedCarForSale { target_pid, .. }) => {
                vec![UiAction::BuyParkedVehicle {
                    target_pid: *target_pid,
                }]
            }
            Some(ContextPanelSnapshot::FreelanceDriverForHire { target_pid, .. }) => {
                vec![UiAction::HireNearbyDriver {
                    target_pid: *target_pid,
                }]
            }
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw_list::UiDrawCmd;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn controller_full_lifecycle_menu_to_game_to_pause_to_radio() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot::default();
        let mut ui = UiController::new(true, "DRIVER.pl1");
        assert!(ui.is_front_end());
        assert!(ui.captures_gameplay_input());

        // Enter Single Player (102 is default selected ring) -> Enter New Game -> Loading
        ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Enter,
                vk: 0x0D,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        let (_, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Enter,
                vk: 0x0D,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(
            acts.iter()
                .any(|a| matches!(a, UiAction::StartNewGame { .. }))
        );
        assert!(ui.screen.is_loading());
        assert_eq!(
            ui.active_canvas(1280, 720),
            LogicalCanvas::full_viewport(1280, 720)
        );

        // Simulate host finishing load into InGame
        ui.screen = UiScreen::InGame;
        assert!(!ui.is_front_end());
        assert!(!ui.captures_gameplay_input());

        // Open F5 CB Radio -> emits RequestCbRadioScan and freezes via GrabbedBackdrop
        let (consumed, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F5,
                vk: 0x74,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(consumed);
        assert!(ui.captures_gameplay_input());
        assert!(ui.freezes_world_with_backdrop());
        assert_eq!(acts, vec![UiAction::RequestCbRadioScan]);

        // Press F5 again -> closes CB Radio and resumes
        let (_, _) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F5,
                vk: 0x74,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(!ui.captures_gameplay_input());

        // Build draw list deterministically
        let dl1 = ui.build_draw_list(1280, 720, &snap);
        let dl2 = ui.build_draw_list(1280, 720, &snap);
        assert_eq!(dl1, dl2);
        assert!(!dl1.commands.is_empty());
    }

    #[test]
    fn f1_f3_freezes_without_pause_banner_and_esc_dismisses_before_esc_menu() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot {
            world_loaded: true,
            paused: false,
            ..HudSnapshot::default()
        };
        let mut ui = UiController::new(false, "DRIVER.pl1");
        assert!(!ui.freezes_world_with_backdrop());

        // Press F1 -> opens F1 overlay, freezes world via GrabbedBackdrop, does NOT emit pause.msk
        let (c, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F1,
                vk: 0x70,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c && acts.is_empty());
        assert!(ui.hud.show_f1_keys);
        assert!(ui.freezes_world_with_backdrop());
        let dl = ui.build_draw_list(1280, 720, &snap);
        assert!(matches!(
            dl.commands.first(),
            Some(UiDrawCmd::GrabbedBackdrop)
        ));
        assert!(!dl.commands.iter().any(|cmd| matches!(
            cmd,
            UiDrawCmd::Image { image, .. } if image.name == "m16\\pause.msk"
        )));

        // First Esc dismisses F1 and resumes gameplay WITHOUT opening EscMenu
        let (c, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Escape,
                vk: 0x1B,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c && acts.is_empty());
        assert!(!ui.hud.any_side_panel_open());
        assert_eq!(ui.screen, UiScreen::InGame);
        assert!(!ui.freezes_world_with_backdrop());

        // Second Esc opens EscMenu and emits GrabbedBackdrop BEFORE top tablo bar
        let (c, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Escape,
                vk: 0x1B,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c && acts == vec![UiAction::SetPaused(true)]);
        assert!(matches!(ui.screen, UiScreen::EscMenu { .. }));
        let dl_esc = ui.build_draw_list(1280, 720, &snap);
        assert!(matches!(
            dl_esc.commands.first(),
            Some(UiDrawCmd::GrabbedBackdrop)
        ));
    }

    #[test]
    fn modal_touch_press_and_release_activates_push_button() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot::default();
        let mut ui = UiController::new(true, "DRIVER.pl1");
        // SinglePlayer ring button `m\singl` is at logical (596..721, 82..207) on 800x600.
        // On an 800x600 viewport, physical == logical.
        let (c1, _) = ui.handle_input(
            &UiInputEvent::Touch {
                id: 1,
                phase: TouchPhase::Started,
                x: 650.0,
                y: 140.0,
            },
            800,
            600,
            &snap,
            &vfs,
        );
        assert!(c1);
        assert!(matches!(ui.screen, UiScreen::MainMenu { .. })); // Push activates on release
        let (c2, _) = ui.handle_input(
            &UiInputEvent::Touch {
                id: 1,
                phase: TouchPhase::Ended,
                x: 650.0,
                y: 140.0,
            },
            800,
            600,
            &snap,
            &vfs,
        );
        assert!(c2);
        assert!(matches!(ui.screen, UiScreen::SinglePlayer { .. }));
    }

    #[test]
    fn dev_menu_blocks_pointer_clicks_from_reaching_dialogs_behind() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot::default();
        let mut ui = UiController::new(false, "DRIVER.pl1");
        ui.economy = Some(EconomyDialog::CbRadio { selected_cls: 0 });
        ui.dev_menu.open = true;

        let (consumed, _) = ui.handle_input(
            &UiInputEvent::PointerButton {
                button: UiMouseButton::Left,
                pressed: true,
                x: 10.0,
                y: 10.0,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(consumed);
        assert!(
            ui.economy.is_some(),
            "click while dev_menu is open must not pass through to economy dialog"
        );
    }

    #[test]
    fn manual_pause_blocks_f1_f3_and_does_not_emit_grabbed_backdrop() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot {
            paused: true,
            ..HudSnapshot::default()
        };
        let mut ui = UiController::new(false, "DRIVER.pl1");
        let (consumed, _) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F1,
                vk: 0x70,
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(
            !consumed,
            "F1 while manually paused must not toggle hidden overlay"
        );
        assert!(!ui.hud.any_side_panel_open());
        assert!(!ui.captures_gameplay_input());

        let dl = ui.build_draw_list(1280, 720, &snap);
        assert!(
            !dl.commands
                .iter()
                .any(|c| matches!(c, UiDrawCmd::GrabbedBackdrop)),
            "manual pause must not freeze scene behind GrabbedBackdrop (FreeCam remains live)"
        );
    }

    #[test]
    fn f4_f5_and_context_numpad_shortcuts_route_through_controller() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot {
            world_loaded: true,
            context_panel: Some(ContextPanelSnapshot::WarehouseOrder {
                town_sort_key: 1,
                bay: 0,
                cargo_name: "Cargo".into(),
                illegal_name: None,
                destination: "Town".into(),
                reward: 5000,
                duration_secs: 600,
                weight_tons: 8.0,
                volume_m3: 20.0,
                fragility_pct: 10,
            }),
            ..HudSnapshot::default()
        };
        let mut ui = UiController::new(false, "DRIVER.pl1");

        // NumAdd accepts active warehouse order context panel
        let (c_add, acts_add) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::NumAdd,
                vk: 0x6B,
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_add);
        assert_eq!(
            acts_add,
            vec![UiAction::InteractWarehouseBay {
                town_sort_key: 1,
                bay: 0,
                unload: false,
            }]
        );

        // F4 opens Exchange (freezes world) and second F4 closes it
        let (c_f4, _) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F4,
                vk: 0x73,
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_f4);
        assert!(matches!(ui.economy, Some(EconomyDialog::Exchange { .. })));
        assert!(ui.freezes_world_with_backdrop());

        let (c_f4_close, _) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F4,
                vk: 0x73,
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_f4_close);
        assert!(ui.economy.is_none());

        // F5 opens CB Radio (freezes world and triggers 100 m scan)
        let (c_f5, acts_f5) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F5,
                vk: 0x74,
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_f5);
        assert!(matches!(ui.economy, Some(EconomyDialog::CbRadio { .. })));
        assert!(ui.freezes_world_with_backdrop());
        assert_eq!(acts_f5, vec![UiAction::RequestCbRadioScan]);
    }

    #[test]
    fn retail_shortcuts_m_toggles_mirror_tab_cycles_map_and_respects_rebind() {
        let mut ui = UiController::new(false, "Driver.pl1");
        let snap = HudSnapshot {
            world_loaded: true,
            ..HudSnapshot::default()
        };
        let vfs = MemoryVfs::default();

        let prev_mirror = ui.options.show_mirror;
        let (c_m, acts_m) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Char('m'),
                vk: b'M',
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_m);
        assert_eq!(ui.options.show_mirror, !prev_mirror);
        assert_eq!(ui.hud.map_mode, crate::hud::MapMode::Off);
        assert!(matches!(acts_m.as_slice(), [UiAction::ApplyOptions(_)]));

        // Tab cycles map and closes open F1-F3 panels.
        ui.hud.toggle_f1();
        assert!(ui.hud.show_f1_keys);
        let (c_tab, _) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Tab,
                vk: 0x09,
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_tab);
        assert_eq!(ui.hud.map_mode, crate::hud::MapMode::Full);
        assert!(!ui.hud.show_f1_keys);

        // Rebinding action 28 (Mirror) from M to K stops M and activates K.
        ui.active_keys[28] = b'K';
        let mirror_before = ui.options.show_mirror;
        let (c_old_m, _) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Char('m'),
                vk: b'M',
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(!c_old_m);
        assert_eq!(ui.options.show_mirror, mirror_before);

        let (c_new_k, _) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Char('k'),
                vk: b'K',
                shift: false,
                ctrl: false,
                pressed: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_new_k);
        assert_eq!(ui.options.show_mirror, !mirror_before);
    }

    #[test]
    fn service_station_hover_emits_retail_500ms_tooltip_banner() {
        let vfs = openkor_vfs::MemoryVfs::new();
        let mut ui = UiController::new(false, "Driver.pl1");
        let mut lines = String::new();
        for idx in 0..310usize {
            let s = match idx {
                243 => "сохранит хрупкий груз",
                297 => "полный ремонт",
                _ => "",
            };
            lines.push_str(&format!("\"{s}\"\r\n"));
        }
        ui.mess =
            crate::mess::MessTable::parse_bytes(&openkor_formats::cp1251::encode_cp1251(&lines));
        ui.economy = Some(EconomyDialog::open_service());
        let snap = HudSnapshot {
            world_loaded: true,
            ..HudSnapshot::default()
        };

        // Hover over upgrade checkbox k=0 (id=217 -> mess[243])
        let s = (720.0_f32 / 768.0).clamp(0.4, 3.0);
        let oy = -216.0 * s;
        let sx = 1280.0 - 640.0 * s;
        let ux = sx + (231.0 + 8.0) * s;
        let uy = oy + (613.0 + 8.0) * s;
        let _ = ui.handle_input(
            &UiInputEvent::PointerMove { x: ux, y: uy },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert_eq!(ui.tooltip.hovered_control_id, Some(217));

        // Before 500 ms -> no tooltip yet
        let _ = ui.tick(300.0);
        let dl_early = ui.build_draw_list(1280, 720, &snap);
        assert!(
            !dl_early.commands.iter().any(|c| matches!(
                c,
                crate::draw_list::UiDrawCmd::TooltipBanner { text, .. } if text == "сохранит хрупкий груз"
            ))
        );

        // After > 500 ms -> retail tooltip pill (`m_16\tip1_*.msk`) + text
        let _ = ui.tick(300.0);
        let dl_tip = ui.build_draw_list(1280, 720, &snap);
        assert!(dl_tip.commands.iter().any(|c| matches!(
            c,
            crate::draw_list::UiDrawCmd::TooltipBanner {
                pack: crate::draw_list::UiPackId::Ind16,
                prefix: "m_16\\",
                font: crate::draw_list::UiFontId::MenuBlkFon,
                text,
                ..
            } if text == "сохранит хрупкий груз"
        )));
    }

    #[test]
    fn right_click_on_controls_clears_slot_and_respects_dev_menu_overlay() {
        let vfs = MemoryVfs::new();
        let mut ui = UiController::new(true, "Driver");
        let snap = HudSnapshot::default();
        // Compact secondary defaults must be active immediately on new controller.
        assert_eq!(ui.active_alt_keys[33], 0xBB); // '='
        assert_eq!(ui.active_alt_keys[34], 0xBD); // '-'

        ui.screen = UiScreen::open_controls(ui.active_keys, ui.active_alt_keys);
        // Row 19 (col 1, row 8) is action 33 (Buy/Trade = Num+ / '=').
        let rx = 221.0 + 180.0;
        let ry = 199.0 + 8.0 * 20.0;
        let click_x = rx + 150.0; // secondary column
        let click_y = ry + 10.0;

        // While dev_menu is open, right-click must NOT leak through to Controls.
        ui.dev_menu.open = true;
        let (consumed, _) = ui.handle_input(
            &UiInputEvent::PointerButton {
                button: UiMouseButton::Right,
                pressed: true,
                x: click_x,
                y: click_y,
            },
            800,
            600,
            &snap,
            &vfs,
        );
        assert!(consumed);
        if let UiScreen::Controls { alt_keys, .. } = &ui.screen {
            assert_eq!(alt_keys[33], 0xBB, "dev_menu must block right-click clear");
        }

        // With dev_menu closed, right-click clears alt_keys[33] cleanly.
        ui.dev_menu.open = false;
        let (consumed, _) = ui.handle_input(
            &UiInputEvent::PointerButton {
                button: UiMouseButton::Right,
                pressed: true,
                x: click_x,
                y: click_y,
            },
            800,
            600,
            &snap,
            &vfs,
        );
        assert!(consumed);
        if let UiScreen::Controls { alt_keys, .. } = &ui.screen {
            assert_eq!(alt_keys[33], 0);
        }
    }

    #[test]
    fn in_game_compact_equals_and_minus_dispatch_and_respect_unbinding() {
        let vfs = MemoryVfs::new();
        let mut ui = UiController::new(false, "Driver");
        let snap = HudSnapshot {
            world_loaded: true,
            context_panel: Some(ContextPanelSnapshot::WarehouseOrder {
                town_sort_key: 1,
                bay: 0,
                cargo_name: "Cargo".into(),
                illegal_name: None,
                destination: "Town".into(),
                reward: 5000,
                duration_secs: 600,
                weight_tons: 8.0,
                volume_m3: 20.0,
                fragility_pct: 10,
            }),
            ..HudSnapshot::default()
        };

        // Default compact secondary '=' (0xBB) triggers action 33 (accept warehouse order).
        let (consumed, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Other,
                vk: 0xBB,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(consumed);
        assert_eq!(
            acts,
            vec![UiAction::InteractWarehouseBay {
                town_sort_key: 1,
                bay: 0,
                unload: false,
            }],
            "'=' (0xBB) must trigger action 33 warehouse interaction by default"
        );

        // Default compact secondary '-' (0xBD) triggers action 34 (DropOrdersForfeit).
        let (consumed, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Other,
                vk: 0xBD,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(consumed);
        assert!(
            acts.iter()
                .any(|a| matches!(a, UiAction::DropOrdersForfeit))
        );

        // Clearing active_alt_keys[33]/[34] stops '=' and '-' from firing actions 33/34.
        ui.active_alt_keys[33] = 0;
        ui.active_alt_keys[34] = 0;
        let (c_eq, acts_eq) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Other,
                vk: 0xBB,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(!c_eq && acts_eq.is_empty() && ui.economy.is_none());
        let (c_min, acts_min) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Other,
                vk: 0xBD,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(!c_min && acts_min.is_empty());
    }

    #[test]
    fn touch_cancelled_clears_list_drag_and_held_scroll() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot::default();
        let mut ui = UiController::new(true, "DRIVER.pl1");
        ui.menu_ptr.pressed_button_id = Some(109);
        ui.menu_ptr.dragging_slider_id = Some(113);
        ui.menu_ptr.held_slider_arrow = Some(crate::widgets::HeldSliderArrow::new(113, 1));
        ui.menu_ptr.dragging_list_id = Some(117);
        ui.menu_ptr.held_list_scroll = Some(crate::widgets::HeldListScroll::new(116, 1));

        let (consumed, acts) = ui.handle_input(
            &UiInputEvent::Touch {
                id: 1,
                phase: TouchPhase::Cancelled,
                x: 100.0,
                y: 100.0,
            },
            800,
            600,
            &snap,
            &vfs,
        );
        assert!(consumed && acts.is_empty());
        assert_eq!(ui.menu_ptr.pressed_button_id, None);
        assert_eq!(ui.menu_ptr.dragging_slider_id, None);
        assert_eq!(ui.menu_ptr.held_slider_arrow, None);
        assert_eq!(ui.menu_ptr.dragging_list_id, None);
        assert_eq!(ui.menu_ptr.held_list_scroll, None);
    }

    #[test]
    fn replay_vtr_panel_renders_clock_led_and_dispatches_commands() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot {
            world_loaded: true,
            replay: crate::hud::ReplayHudSnapshot {
                active: true,
                elapsed_ms: 125_000.0, // 02:05
                speed: 1.0,
                paused: false,
                camera_led: 1,
            },
            ..HudSnapshot::default()
        };
        let mut ui = UiController::new(false, "DRIVER.pl1");
        // Panel at 1024x768: s=1, x=624, y=698. Stop button `vtrstp` is at (162..186, 8..42).
        let dl = ui.build_draw_list(1024, 768, &snap);
        assert!(dl.commands.iter().any(|cmd| matches!(
            cmd,
            UiDrawCmd::Image { image, .. } if image.name == "m16\\vtrpanel.msk"
        )));
        assert!(dl.commands.iter().any(|cmd| matches!(
            cmd,
            UiDrawCmd::Image { image, .. } if image.name == "m16\\big2.msk"
        )));
        assert!(dl.commands.iter().any(|cmd| matches!(
            cmd,
            UiDrawCmd::Image { image, .. } if image.name == "m16\\big5.msk"
        )));
        assert!(dl.commands.iter().any(|cmd| matches!(
            cmd,
            UiDrawCmd::Image { image, .. } if image.name == "m16\\vtrfrw_ap.txr"
        )));

        let (c_down, a_down) = ui.handle_input(
            &UiInputEvent::PointerButton {
                button: UiMouseButton::Left,
                pressed: true,
                x: 624.0 + 174.0,
                y: 698.0 + 24.0,
            },
            1024,
            768,
            &snap,
            &vfs,
        );
        assert!(c_down && a_down.is_empty());
        let (c_up, a_up) = ui.handle_input(
            &UiInputEvent::PointerButton {
                button: UiMouseButton::Left,
                pressed: false,
                x: 624.0 + 174.0,
                y: 698.0 + 24.0,
            },
            1024,
            768,
            &snap,
            &vfs,
        );
        assert!(c_up);
        assert_eq!(
            a_up,
            vec![UiAction::ReplayControl(crate::input::ReplayCommand::Stop)]
        );

        // Hovering Stop (`212`) for > 500 ms emits retail `mess[238]` ("пауза") tooltip banner.
        let mut lines = String::new();
        for idx in 0..=245 {
            let s = if idx == 238 { "пауза" } else { "" };
            lines.push_str(&format!("\"{s}\"\r\n"));
        }
        ui.mess =
            crate::mess::MessTable::parse_bytes(&openkor_formats::cp1251::encode_cp1251(&lines));
        let _ = ui.handle_input(
            &UiInputEvent::PointerMove {
                x: 624.0 + 174.0,
                y: 698.0 + 24.0,
            },
            1024,
            768,
            &snap,
            &vfs,
        );
        assert_eq!(ui.tooltip.hovered_control_id, Some(212));
        let _ = ui.tick(600.0);
        let dl_tip = ui.build_draw_list(1024, 768, &snap);
        assert!(dl_tip.commands.iter().any(|cmd| matches!(
            cmd,
            UiDrawCmd::TooltipBanner { text, .. } if text == "пауза"
        )));
    }

    #[test]
    fn multiplayer_hud_restrictions_esc_no_pause_and_truckball_scoreboard() {
        let vfs = MemoryVfs::new();
        let mut ui = UiController::new(false, "Driver.pl1");
        ui.mp_mode = 1;
        let mut snap = HudSnapshot {
            mp_mode: 1,
            mp_race_type: 2, // Truckball
            score_rows: vec![
                crate::hud::ScoreRow {
                    name: "Host".to_owned(),
                    value: 20_000.0,
                    is_money: true,
                },
                crate::hud::ScoreRow {
                    name: "Client".to_owned(),
                    value: 10_000.0,
                    is_money: true,
                },
            ],
            ..HudSnapshot::default()
        };

        // F3 / F4 / F5 / Num+ / Num- / Tab(map in Truckball) are all suppressed in MP.
        for key in [
            UiKey::F3,
            UiKey::F4,
            UiKey::F5,
            UiKey::NumAdd,
            UiKey::NumSub,
            UiKey::Tab,
        ] {
            let (_consumed, acts) = ui.handle_input(
                &UiInputEvent::Key {
                    key,
                    vk: 0,
                    pressed: true,
                    shift: false,
                    ctrl: false,
                },
                1024,
                768,
                &snap,
                &vfs,
            );
            assert!(
                acts.is_empty(),
                "key {key:?} must not emit SP actions in MP"
            );
            assert!(
                ui.economy.is_none(),
                "key {key:?} must not open economy dialog in MP"
            );
            assert!(!ui.hud.show_f3_status);
            assert_eq!(ui.hud.map_mode, crate::hud::MapMode::Off);
        }

        // F2 opens live Truckball scoreboard WITHOUT freezing the world or capturing driving input.
        let (consumed, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F2,
                vk: 0,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1024,
            768,
            &snap,
            &vfs,
        );
        assert!(consumed && acts.is_empty());
        assert!(ui.hud.show_f2_cars);
        assert!(!ui.freezes_world_with_backdrop());
        assert!(!ui.captures_gameplay_input());
        let dl_f2 = ui.build_draw_list(1024, 768, &snap);
        assert!(dl_f2.commands.iter().any(|c| matches!(
            c,
            UiDrawCmd::Image { image, .. } if image.name == "m_16\\backf2tball.txr"
        )));

        // Dismiss F2, then press Esc -> opens MpEscMenu WITHOUT SetPaused(true) or backdrop freeze.
        let _ = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Escape,
                vk: 0,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1024,
            768,
            &snap,
            &vfs,
        );
        assert!(!ui.hud.show_f2_cars);
        let (consumed_esc, acts_esc) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Escape,
                vk: 0,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1024,
            768,
            &snap,
            &vfs,
        );
        assert!(consumed_esc && acts_esc.is_empty());
        assert!(matches!(
            ui.screen,
            UiScreen::MpEscMenu { is_host: true, .. }
        ));
        assert!(!ui.freezes_world_with_backdrop());

        // Ring race (`mp_race_type == 0`): Tab map works, F2 is disabled.
        ui.screen = UiScreen::InGame;
        snap.mp_race_type = 0;
        let _ = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F2,
                vk: 0,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1024,
            768,
            &snap,
            &vfs,
        );
        assert!(!ui.hud.show_f2_cars);
        let _ = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Tab,
                vk: 0,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1024,
            768,
            &snap,
            &vfs,
        );
        assert_ne!(ui.hud.map_mode, crate::hud::MapMode::Off);

        // MP EndGame viewer renders backwin2.txr + 2x4 score rows and DOES freeze fullscreen backdrop.
        ui.economy = Some(EconomyDialog::open_end_game(
            crate::economy::EndGameMode::MpTballWin,
        ));
        assert!(ui.freezes_world_with_backdrop());
        let dl_end = ui.build_draw_list(1024, 768, &snap);
        assert!(dl_end.commands.iter().any(|c| matches!(
            c,
            UiDrawCmd::Image { image, .. } if image.name == "m_16\\backwin2.txr"
        )));
        assert!(dl_end.commands.iter().any(|c| matches!(
            c,
            UiDrawCmd::Text { text, .. } if text == "Host"
        )));

        // Touch quick buttons in MP must obey the same restrictions (no SP EscMenu/pause/F4/F5,
        // and no Map in Truckball).
        ui.options.show_touch_controls = true;
        ui.economy = None;
        ui.screen = UiScreen::InGame;
        ui.hud.map_mode = crate::hud::MapMode::Off;
        snap.mp_race_type = 2; // Truckball
        let quick_rects = crate::input::touch_quick_button_rects(1024.0, 768.0);
        for (qb, _, r) in quick_rects {
            let cx = r.x + r.w * 0.5;
            let cy = r.y + r.h * 0.5;
            let (_c, acts) = ui.handle_input(
                &UiInputEvent::Touch {
                    id: 1,
                    phase: crate::input::TouchPhase::Started,
                    x: cx,
                    y: cy,
                },
                1024,
                768,
                &snap,
                &vfs,
            );
            let _ = ui.handle_input(
                &UiInputEvent::Touch {
                    id: 1,
                    phase: crate::input::TouchPhase::Ended,
                    x: cx,
                    y: cy,
                },
                1024,
                768,
                &snap,
                &vfs,
            );
            match qb {
                TouchQuickButton::Pause => {
                    assert!(matches!(
                        ui.screen,
                        UiScreen::MpEscMenu { is_host: true, .. }
                    ));
                    assert!(
                        !acts.iter().any(|a| matches!(a, UiAction::SetPaused(true))),
                        "touch Pause must not emit SetPaused(true) in MP"
                    );
                    ui.screen = UiScreen::InGame;
                }
                TouchQuickButton::Map => {
                    assert_eq!(ui.hud.map_mode, crate::hud::MapMode::Off);
                }
                TouchQuickButton::CompanyF4 | TouchQuickButton::Radio => {
                    assert!(ui.economy.is_none());
                    assert!(!ui.freezes_world_with_backdrop());
                }
                TouchQuickButton::Camera | TouchQuickButton::Drawer => {}
            }
        }
    }

    #[test]
    fn wants_text_input_respects_overlay_precedence_and_edit_focus() {
        let mut ui = UiController::new(true, "Driver.pl1");
        assert!(!ui.wants_text_input());

        // Gameplay and non-text menus do not request IME.
        ui.screen = UiScreen::InGame;
        assert!(!ui.wants_text_input());
        ui.screen = UiScreen::EscMenu { selected: 0 };
        assert!(!ui.wants_text_input());
        ui.screen = UiScreen::Multiplayer {
            conn_list: crate::widgets::RetailListBox::new(1, 4, 20.0),
            selected_vehicle: 0,
            selected_color: 0,
            nav_row: 0,
        };
        assert!(!ui.wants_text_input());

        // DriverChoice: only active when edit is focused on row 0.
        let mut driver_edit = crate::widgets::RetailEditBox::new(126, "Driver", 34);
        driver_edit.focused = true;
        ui.screen = UiScreen::DriverChoice {
            edit: driver_edit.clone(),
            list: crate::widgets::RetailListBox::new(127, 4, 20.0),
            logo_idx: 0,
            photo_idx: 0,
            orig_logo: 0,
            orig_photo: 0,
            focus: crate::menus::DriverFocus::CurrentDriver,
            nav_row: 0,
        };
        assert!(ui.wants_text_input());

        // An open dev_menu without an active text field suppresses underlying DriverChoice IME.
        ui.dev_menu.open = true;
        ui.dev_menu.active_edit_id = 0;
        assert!(!ui.wants_text_input());
        ui.dev_menu.active_edit_id = 201;
        assert!(ui.wants_text_input());
        ui.dev_menu.open = false;
        assert!(ui.wants_text_input());

        // An open EconomyDialog suppresses underlying screen IME.
        ui.economy = Some(EconomyDialog::open_exchange());
        assert!(!ui.wants_text_input());
        ui.economy = None;

        // Moving off row 0 in DriverChoice disables IME.
        ui.screen = UiScreen::DriverChoice {
            edit: driver_edit,
            list: crate::widgets::RetailListBox::new(127, 4, 20.0),
            logo_idx: 0,
            photo_idx: 0,
            orig_logo: 0,
            orig_photo: 0,
            focus: crate::menus::DriverFocus::CurrentDriver,
            nav_row: 1,
        };
        assert!(!ui.wants_text_input());

        // EscSave: active when focused and no action button holds focus.
        let mut save_edit = crate::widgets::RetailEditBox::new(174, "Save1", 32);
        save_edit.focused = true;
        ui.screen = UiScreen::EscSave {
            profile_path: "Driver.pl1".to_owned(),
            edit: save_edit.clone(),
            list: crate::widgets::RetailListBox::new(175, 4, 20.0),
            after_save: 0,
            focus_btn: None,
        };
        assert!(ui.wants_text_input());
        ui.screen = UiScreen::EscSave {
            profile_path: "Driver.pl1".to_owned(),
            edit: save_edit,
            list: crate::widgets::RetailListBox::new(175, 4, 20.0),
            after_save: 0,
            focus_btn: Some(0),
        };
        assert!(!ui.wants_text_input());

        // Records: active when film_edit is focused and no modal notice covers it.
        let mut film_edit = crate::widgets::RetailEditBox::new(148, "film", 34);
        film_edit.focused = true;
        ui.screen = UiScreen::Records {
            replays: Vec::new(),
            list: crate::widgets::RetailListBox::new(149, 4, 20.0),
            record_enabled: true,
            film_edit: film_edit.clone(),
            focus: crate::menus::RecordsFocus::Record,
            notice: None,
        };
        assert!(ui.wants_text_input());
        ui.screen = UiScreen::Records {
            replays: Vec::new(),
            list: crate::widgets::RetailListBox::new(149, 4, 20.0),
            record_enabled: true,
            film_edit,
            focus: crate::menus::RecordsFocus::Record,
            notice: Some("msg".to_owned()),
        };
        assert!(!ui.wants_text_input());

        // MpPopup::Address: active when focused, other MP popups are false.
        let mut addr_edit = crate::widgets::RetailEditBox::new(1, "127.0.0.1", 62);
        addr_edit.focused = true;
        ui.screen = UiScreen::MpPopup {
            kind: crate::menus::MpPopupKind::Address { edit: addr_edit },
            selected_btn: 0,
        };
        assert!(ui.wants_text_input());
        ui.screen = UiScreen::MpPopup {
            kind: crate::menus::MpPopupKind::WaitOrCancel,
            selected_btn: 0,
        };
        assert!(!ui.wants_text_input());
    }

    #[test]
    fn touch_quick_buttons_and_outside_tap_dismiss_cb_radio_and_exchange() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot::default();
        let mut ui = UiController::new(false, "Driver.pl1");
        ui.screen = UiScreen::InGame;
        ui.options.show_touch_controls = true;

        let quick = crate::input::touch_quick_button_rects(2400.0, 1080.0);
        let (_, _, cb_r) = quick
            .iter()
            .copied()
            .find(|(b, _, _)| *b == TouchQuickButton::Radio)
            .unwrap();
        let (_, _, f4_r) = quick
            .iter()
            .copied()
            .find(|(b, _, _)| *b == TouchQuickButton::CompanyF4)
            .unwrap();
        let (_, _, pause_r) = quick
            .iter()
            .copied()
            .find(|(b, _, _)| *b == TouchQuickButton::Pause)
            .unwrap();

        let tap = |ui: &mut UiController, x: f32, y: f32| {
            let _ = ui.handle_input(
                &UiInputEvent::Touch {
                    id: 1,
                    phase: TouchPhase::Started,
                    x,
                    y,
                },
                2400,
                1080,
                &snap,
                &vfs,
            );
            let _ = ui.handle_input(
                &UiInputEvent::Touch {
                    id: 1,
                    phase: TouchPhase::Ended,
                    x,
                    y,
                },
                2400,
                1080,
                &snap,
                &vfs,
            );
        };

        // 1. Tap CB opens CbRadio; tapping CB again closes it.
        tap(&mut ui, cb_r.x + cb_r.w * 0.5, cb_r.y + cb_r.h * 0.5);
        assert!(matches!(ui.economy, Some(EconomyDialog::CbRadio { .. })));
        tap(&mut ui, cb_r.x + cb_r.w * 0.5, cb_r.y + cb_r.h * 0.5);
        assert!(ui.economy.is_none());

        // 2. Tapping modal close (`X` at Pause slot) closes CbRadio.
        tap(&mut ui, cb_r.x + cb_r.w * 0.5, cb_r.y + cb_r.h * 0.5);
        assert!(matches!(ui.economy, Some(EconomyDialog::CbRadio { .. })));
        tap(
            &mut ui,
            pause_r.x + pause_r.w * 0.5,
            pause_r.y + pause_r.h * 0.5,
        );
        assert!(ui.economy.is_none());

        // 3. Tapping outside the CbRadio handset also closes it.
        tap(&mut ui, cb_r.x + cb_r.w * 0.5, cb_r.y + cb_r.h * 0.5);
        assert!(matches!(ui.economy, Some(EconomyDialog::CbRadio { .. })));
        tap(&mut ui, 40.0, 500.0);
        assert!(ui.economy.is_none());

        // 4. Tap F4 opens Exchange; tapping F4 again closes it.
        tap(&mut ui, f4_r.x + f4_r.w * 0.5, f4_r.y + f4_r.h * 0.5);
        assert!(matches!(ui.economy, Some(EconomyDialog::Exchange { .. })));
        tap(&mut ui, f4_r.x + f4_r.w * 0.5, f4_r.y + f4_r.h * 0.5);
        assert!(ui.economy.is_none());

        // 5. Holding GAS while tapping CB emits a cleared TouchDriveState (no stuck throttle).
        let (_, _, gas_r) = crate::input::touch_control_rects(2400.0, 1080.0);
        let (_, gas_acts) = ui.handle_input(
            &UiInputEvent::Touch {
                id: 10,
                phase: TouchPhase::Started,
                x: gas_r.x + gas_r.w * 0.5,
                y: gas_r.y + gas_r.h * 0.5,
            },
            2400,
            1080,
            &snap,
            &vfs,
        );
        assert!(gas_acts.iter().any(|a| matches!(
            a,
            UiAction::TouchDrive(td) if td.active && td.gas > 0.5
        )));
        let (_, cb_acts) = ui.handle_input(
            &UiInputEvent::Touch {
                id: 11,
                phase: TouchPhase::Started,
                x: cb_r.x + cb_r.w * 0.5,
                y: cb_r.y + cb_r.h * 0.5,
            },
            2400,
            1080,
            &snap,
            &vfs,
        );
        assert!(matches!(ui.economy, Some(EconomyDialog::CbRadio { .. })));
        assert!(!ui.touch_drive.active);
        assert!(cb_acts.iter().any(|a| matches!(
            a,
            UiAction::TouchDrive(td) if !td.active && td.gas == 0.0
        )));
    }

    #[test]
    fn tapping_already_focused_edit_box_requests_ime_reopen_once() {
        let vfs = MemoryVfs::new();
        let snap = HudSnapshot::default();
        let mut ui = UiController::new(false, "Driver.pl1");

        // 1. EscSave: already focused; tapping outside does not request reopen, tapping edit box does.
        let mut save_edit = crate::widgets::RetailEditBox::new(174, "Save1", 32);
        save_edit.focused = true;
        ui.screen = UiScreen::EscSave {
            profile_path: "Driver.pl1".to_owned(),
            edit: save_edit,
            list: crate::widgets::RetailListBox::new(175, 4, 20.0),
            after_save: 0,
            focus_btn: None,
        };
        assert!(ui.wants_text_input());
        assert!(!ui.take_ime_reopen_request());
        let _ = ui.handle_input(
            &UiInputEvent::Touch {
                id: 1,
                phase: TouchPhase::Started,
                x: 900.0,
                y: 400.0,
            },
            1280,
            768,
            &snap,
            &vfs,
        );
        assert!(!ui.take_ime_reopen_request());
        // ESC_SAVE_EDIT_RECT is (44, 468, 145, 20); at ch=768 (s=1, oy=-216) -> (44..189, 252..272).
        let _ = ui.handle_input(
            &UiInputEvent::Touch {
                id: 2,
                phase: TouchPhase::Started,
                x: 116.0,
                y: 262.0,
            },
            1280,
            768,
            &snap,
            &vfs,
        );
        assert!(ui.take_ime_reopen_request());
        assert!(!ui.take_ime_reopen_request());

        // 2. MpPopup::Address: tapping the IP edit box requests IME reopen once.
        ui.screen = UiScreen::open_mp_address_popup("192.168.1.10");
        assert!(ui.wants_text_input());
        // MP_POPUP_ADDR_EDIT_RECT is (271, 333, 283, 18) on the 800x600 menu canvas.
        let _ = ui.handle_input(
            &UiInputEvent::Touch {
                id: 3,
                phase: TouchPhase::Started,
                x: 400.0,
                y: 342.0,
            },
            800,
            600,
            &snap,
            &vfs,
        );
        assert!(ui.take_ime_reopen_request());
        assert!(!ui.take_ime_reopen_request());
    }

    #[test]
    fn frozen_backdrop_modals_set_clear_black_while_live_hud_keeps_it_false() {
        let mut ui = UiController::new(false, "Driver");
        let snap = HudSnapshot::default();

        // Live in-game HUD renders over the live 3D scene -> clear_black must be false.
        ui.screen = UiScreen::InGame;
        let dl_live = ui.build_draw_list(1280, 720, &snap);
        assert!(!dl_live.clear_black);

        // Frozen ESC modal emits fullscreen GrabbedBackdrop -> clear_black must be true so
        // RenderEngine stays single-pass without MSAA reseeding.
        ui.screen = UiScreen::EscMenu { selected: 0 };
        assert!(ui.freezes_world_with_backdrop());
        assert!(ui.build_draw_list(1280, 720, &snap).clear_black);

        // SP F1 side panel freezes world with GrabbedBackdrop -> clear_black == true.
        ui.screen = UiScreen::InGame;
        ui.hud.show_f1_keys = true;
        assert!(ui.freezes_world_with_backdrop());
        assert!(ui.build_draw_list(1280, 720, &snap).clear_black);

        // MP F1 side panel and MpEscMenu overlay the live 3D world (no GrabbedBackdrop) -> clear_black == false.
        ui.mp_mode = 1;
        assert!(!ui.freezes_world_with_backdrop());
        assert!(!ui.build_draw_list(1280, 720, &snap).clear_black);
        ui.hud.show_f1_keys = false;
        ui.screen = UiScreen::MpEscMenu {
            selected: 0,
            is_host: true,
        };
        assert!(!ui.freezes_world_with_backdrop());
        assert!(!ui.build_draw_list(1280, 720, &snap).clear_black);

        // Economy Exchange modal freezes with GrabbedBackdrop in both SP and MP -> clear_black == true.
        ui.screen = UiScreen::InGame;
        ui.economy = Some(EconomyDialog::open_exchange());
        assert!(ui.freezes_world_with_backdrop());
        assert!(ui.build_draw_list(1280, 720, &snap).clear_black);
        ui.mp_mode = 0;
        assert!(ui.freezes_world_with_backdrop());
        assert!(ui.build_draw_list(1280, 720, &snap).clear_black);
    }

    #[test]
    fn layered_touch_gears_context_cab_drawer_and_interactive_hud_zones() {
        let vfs = MemoryVfs::new();
        let mut ui = UiController::new(false, "Driver.pl1");
        ui.screen = UiScreen::InGame;
        ui.options.show_touch_controls = true;

        let mut snap = HudSnapshot {
            world_loaded: true,
            auto_gearbox: true,
            gear: 1, // N
            engine_state: 0,
            fuel_norm: 0.6,
            raining: true,
            wipers_on: false,
            headlights_on: false,
            nearby_trailer_attachable: true,
            hour: 22.0,
            active_order: Some(crate::hud::ActiveOrderHud {
                cargo_name: "Cargo".to_owned(),
                ..Default::default()
            }),
            pager: crate::hud::RadioPagerState {
                current_text: "TEST MSG".to_owned(),
                scroll_chars: 10,
                visible: true,
            },
            context_panel: Some(ContextPanelSnapshot::WarehouseOrder {
                town_sort_key: 1,
                bay: 2,
                cargo_name: "Steel".to_owned(),
                illegal_name: None,
                destination: "Yuzhny".to_owned(),
                reward: 5000,
                duration_secs: 600,
                weight_tons: 10.0,
                volume_m3: 20.0,
                fragility_pct: 0,
            }),
            ..HudSnapshot::default()
        };

        let tap = |ui: &mut UiController, snap: &HudSnapshot, id: u64, x: f32, y: f32| {
            let (_, acts) = ui.handle_input(
                &UiInputEvent::Touch {
                    id,
                    phase: TouchPhase::Started,
                    x,
                    y,
                },
                1280,
                720,
                snap,
                &vfs,
            );
            let _ = ui.handle_input(
                &UiInputEvent::Touch {
                    id,
                    phase: TouchPhase::Ended,
                    x,
                    y,
                },
                1280,
                720,
                snap,
                &vfs,
            );
            acts
        };

        // 1. Gear buttons (`R`/`D`) emit GearDown / GearUp.
        let (dn_r, up_r) = crate::input::touch_gear_rects_ex(1280.0, 720.0, ui.options.touch_hud);
        let acts_dn = tap(
            &mut ui,
            &snap,
            1,
            dn_r.x + dn_r.w * 0.5,
            dn_r.y + dn_r.h * 0.5,
        );
        assert!(acts_dn.contains(&UiAction::GearDown));
        let acts_up = tap(
            &mut ui,
            &snap,
            2,
            up_r.x + up_r.w * 0.5,
            up_r.y + up_r.h * 0.5,
        );
        assert!(acts_up.contains(&UiAction::GearUp));

        // 2. Contextual buttons emit Ignition, Wipers, Lights, Trailer, and Interact.
        let ctx_btns = crate::input::touch_context_button_rects(
            1280.0,
            720.0,
            ui.options.top_hud,
            ui.options.touch_hud,
            &snap,
        );
        for (btn, _, r) in ctx_btns {
            let acts = tap(&mut ui, &snap, 10, r.x + r.w * 0.5, r.y + r.h * 0.5);
            match btn {
                TouchContextButton::StartEngine => {
                    assert!(acts.contains(&UiAction::ToggleIgnition));
                }
                TouchContextButton::Wipers => assert!(acts.contains(&UiAction::ToggleWipers)),
                TouchContextButton::Lights => assert!(acts.contains(&UiAction::ToggleHeadlights)),
                TouchContextButton::Trailer => assert!(acts.contains(&UiAction::ToggleHitch)),
                TouchContextButton::Interact => {
                    assert!(acts.iter().any(|a| matches!(
                        a,
                        UiAction::InteractWarehouseBay {
                            town_sort_key: 1,
                            bay: 2,
                            unload: false
                        }
                    )));
                }
                TouchContextButton::Emergency911 => {
                    assert!(acts.contains(&UiAction::Call911Recovery));
                }
            }
        }

        // 3. Open Cab Drawer via `...`: latch Handbrake, hold Horn, drop order, toggle SteerMode.
        let quick = crate::input::touch_quick_button_rects_ex(
            1280.0,
            720.0,
            ui.options.top_hud,
            ui.options.touch_hud,
        );
        let (_, _, drawer_r) = quick
            .iter()
            .copied()
            .find(|(b, _, _)| *b == TouchQuickButton::Drawer)
            .unwrap();
        let _ = tap(
            &mut ui,
            &snap,
            20,
            drawer_r.x + drawer_r.w * 0.5,
            drawer_r.y + drawer_r.h * 0.5,
        );
        assert!(ui.touch.drawer_open);

        let (_, drawer_btns) = crate::input::touch_drawer_layout(
            1280.0,
            720.0,
            ui.options.top_hud,
            ui.options.touch_hud,
        );
        let find_db = |target: TouchDrawerButton| {
            drawer_btns
                .iter()
                .copied()
                .find(|(b, _, _)| *b == target)
                .unwrap()
                .2
        };

        // Handbrake latches ON and stays active after finger release.
        let hnd_r = find_db(TouchDrawerButton::Handbrake);
        let _ = tap(
            &mut ui,
            &snap,
            21,
            hnd_r.x + hnd_r.w * 0.5,
            hnd_r.y + hnd_r.h * 0.5,
        );
        assert!(ui.touch.handbrake_latched);
        assert!(ui.touch_drive.active && ui.touch_drive.handbrake);

        // Hold Horn -> horn == true; closing drawer clears stuck horn!
        let hrn_r = find_db(TouchDrawerButton::Horn);
        let _ = ui.handle_input(
            &UiInputEvent::Touch {
                id: 22,
                phase: TouchPhase::Started,
                x: hrn_r.x + hrn_r.w * 0.5,
                y: hrn_r.y + hrn_r.h * 0.5,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(ui.touch_drive.horn);

        // Drop order emits DropOrdersForfeit.
        let drop_r = find_db(TouchDrawerButton::DropOrder);
        let drop_acts = tap(
            &mut ui,
            &snap,
            23,
            drop_r.x + drop_r.w * 0.5,
            drop_r.y + drop_r.h * 0.5,
        );
        assert!(drop_acts.contains(&UiAction::DropOrdersForfeit));

        // SteerMode switches Buttons -> Slider and persists to openkor.ini.
        let steer_r = find_db(TouchDrawerButton::SteerMode);
        let _ = tap(
            &mut ui,
            &snap,
            24,
            steer_r.x + steer_r.w * 0.5,
            steer_r.y + steer_r.h * 0.5,
        );
        assert_eq!(
            ui.options.touch_hud.steer_mode,
            crate::input::TouchSteerMode::Slider
        );
        let ini_text = String::from_utf8(vfs.read(crate::OPENKOR_INI_PATH).unwrap()).unwrap();
        assert!(ini_text.contains("steer_mode=slider"));
        assert!(vfs.stat("dev_menu.ini").is_err());

        // Opening F2 from drawer freezes world and tapping anywhere dismisses it.
        let f2_r = find_db(TouchDrawerButton::HudF2);
        let _ = tap(
            &mut ui,
            &snap,
            25,
            f2_r.x + f2_r.w * 0.5,
            f2_r.y + f2_r.h * 0.5,
        );
        assert!(ui.hud.show_f2_cars);
        assert!(!ui.touch.drawer_open);
        assert!(!ui.touch_drive.horn);
        let _ = tap(&mut ui, &snap, 26, 640.0, 360.0);
        assert!(!ui.hud.show_f2_cars);

        // 4. Interactive native HUD zones: Pager, Minimap, and Bottom Prompt strip.
        let pager_r = crate::input::touch_pager_rect(1280.0, 720.0, ui.options.top_hud);
        let pgr_acts = tap(
            &mut ui,
            &snap,
            30,
            pager_r.x + pager_r.w * 0.5,
            pager_r.y + pager_r.h * 0.5,
        );
        assert!(pgr_acts.contains(&UiAction::CyclePager));

        ui.hud.map_mode = crate::hud::MapMode::Minimap;
        let mm_r = crate::input::touch_minimap_rect(1280.0, 720.0);
        let _ = tap(
            &mut ui,
            &snap,
            31,
            mm_r.x + mm_r.w * 0.5,
            mm_r.y + mm_r.h * 0.5,
        );
        assert_eq!(ui.hud.map_mode, crate::hud::MapMode::Off);

        let prompt_r = crate::input::touch_bottom_prompt_rect(
            1280.0,
            720.0,
            ui.options.top_hud,
            ui.options.touch_hud,
        );
        let pr_acts = tap(
            &mut ui,
            &snap,
            32,
            prompt_r.x + prompt_r.w * 0.5,
            prompt_r.y + prompt_r.h * 0.5,
        );
        assert!(pr_acts.iter().any(|a| matches!(
            a,
            UiAction::InteractWarehouseBay {
                town_sort_key: 1,
                bay: 2,
                unload: false
            }
        )));

        // 5. Render emits gear badge, PARK badge, contextual buttons, and manual G-/G+ labels.
        snap.auto_gearbox = false;
        snap.gear = 4; // 3rd gear
        ui.touch.drawer_open = true;
        let dl = ui.build_draw_list(1280, 720, &snap);
        let labels: Vec<&str> = dl
            .commands
            .iter()
            .filter_map(|c| match c {
                crate::draw_list::UiDrawCmd::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        for expected in [
            "G-",
            "G+",
            "M:3",
            "PARK",
            "START",
            "WIPER",
            "LIGHT",
            "TRAIL",
            "STEER: SLIDE",
        ] {
            assert!(
                labels.contains(&expected),
                "missing expected touch HUD label {expected:?} in {labels:?}"
            );
        }
    }

    #[test]
    fn touch_open_viewport_unconsumed_for_camera_while_pedals_consume() {
        let mut ui = UiController::new(true, "Driver.pl1");
        ui.screen = UiScreen::InGame;
        let snap = HudSnapshot::default();
        let vfs = MemoryVfs::new();

        // 1. With virtual touch controls visible, open viewport touches stay unconsumed so
        // the live session can drive touch camera look/pinch without tripping gas/brake.
        ui.options.show_touch_controls = true;
        let (consumed_open, acts_open) = ui.handle_input(
            &UiInputEvent::Touch {
                id: 10,
                phase: crate::input::TouchPhase::Started,
                x: 640.0,
                y: 320.0,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(
            !consumed_open && acts_open.is_empty(),
            "open viewport touch must not be consumed by virtual driving HUD"
        );
        assert!(!ui.touch.tracks_touch(10));

        // Touching the throttle pedal region must be consumed and emit TouchDrive.
        let (_, _, gas) = crate::input::touch_control_rects_ex(1280.0, 720.0, ui.options.touch_hud);
        let (consumed_gas, acts_gas) = ui.handle_input(
            &UiInputEvent::Touch {
                id: 11,
                phase: crate::input::TouchPhase::Started,
                x: gas.x + gas.w * 0.5,
                y: gas.y + gas.h * 0.5,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(consumed_gas, "gas pedal touch must be consumed by HUD");
        assert!(
            acts_gas
                .iter()
                .any(|a| matches!(a, UiAction::TouchDrive(_)))
        );
        assert!(ui.touch.tracks_touch(11));

        // 2. With virtual touch controls hidden (desktop touchscreen), even the pedal region
        // must remain unconsumed so invisible pedals never steal touch camera gestures.
        ui.clear_touches();
        ui.options.show_touch_controls = false;
        let (consumed_hidden, acts_hidden) = ui.handle_input(
            &UiInputEvent::Touch {
                id: 12,
                phase: crate::input::TouchPhase::Started,
                x: gas.x + gas.w * 0.5,
                y: gas.y + gas.h * 0.5,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(
            !consumed_hidden && acts_hidden.is_empty(),
            "hidden touch HUD must not consume touches"
        );
    }

    #[test]
    fn ctrl_f5_dispatches_reload_globally_while_bare_f5_stays_cb_radio() {
        let mut ui = UiController {
            screen: UiScreen::InGame,
            ..UiController::default()
        };
        let snap = HudSnapshot::default();
        let vfs = MemoryVfs::new();

        // 1. Ctrl+F5 in-game emits DevReloadMaterials and does NOT open CbRadio.
        let (consumed, acts) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F5,
                vk: 0x74,
                pressed: true,
                shift: false,
                ctrl: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(consumed);
        assert_eq!(acts, vec![UiAction::DevReloadMaterials]);
        assert!(!ui.freezes_world_with_backdrop());

        // 2. Ctrl+F5 even while dev_menu is open still emits DevReloadMaterials cleanly.
        ui.dev_menu.open = true;
        let (consumed_dm, acts_dm) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F5,
                vk: 0x74,
                pressed: true,
                shift: false,
                ctrl: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(consumed_dm);
        assert_eq!(acts_dm, vec![UiAction::DevReloadMaterials]);
        ui.dev_menu.open = false;

        // 3. Bare F5 (ctrl: false) toggles retail CbRadio and never emits DevReloadMaterials.
        let (consumed_f5, acts_f5) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F5,
                vk: 0x74,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(consumed_f5);
        assert_eq!(acts_f5, vec![UiAction::RequestCbRadioScan]);
        assert!(ui.freezes_world_with_backdrop());
    }

    #[test]
    fn cabin_camera_shortcuts_leave_bare_f6_untouched() {
        let mut ui = UiController {
            screen: UiScreen::InGame,
            ..UiController::default()
        };
        let snap = HudSnapshot::default();
        let vfs = MemoryVfs::new();

        // Bare F6 is NOT consumed by UiController (stays free for retail screenshot).
        let (c_bare, a_bare) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F6,
                vk: 0x75,
                pressed: true,
                shift: false,
                ctrl: false,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(!c_bare);
        assert!(a_bare.is_empty());

        // Ctrl+F6 cycles cabin camera presets.
        let (c_cyc, a_cyc) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F6,
                vk: 0x75,
                pressed: true,
                shift: false,
                ctrl: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_cyc);
        assert_eq!(a_cyc, vec![UiAction::CycleCabinCamera]);

        // Ctrl+Shift+F6 toggles lean-out preset.
        let (c_lean, a_lean) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::F6,
                vk: 0x75,
                pressed: true,
                shift: true,
                ctrl: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_lean);
        assert_eq!(a_lean, vec![UiAction::ToggleCabinLeanOut]);

        // Ctrl+Home resets cabin seat/preset back to Driver.
        let (c_home, a_home) = ui.handle_input(
            &UiInputEvent::Key {
                key: UiKey::Home,
                vk: 0x24,
                pressed: true,
                shift: false,
                ctrl: true,
            },
            1280,
            720,
            &snap,
            &vfs,
        );
        assert!(c_home);
        assert_eq!(a_home, vec![UiAction::ResetCabinSeatOffset]);
    }
}
