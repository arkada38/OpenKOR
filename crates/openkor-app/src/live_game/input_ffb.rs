use crate::gamepad::{FfbCommand, FfbType, GamepadManager};
use openkor_formats::cfbf::OpenMode;
use openkor_formats::ini::IniDocument;
use openkor_formats::wire::truck::KeyBindings376;
use openkor_ui::vk_to_retail_key_name;
use openkor_vfs::Vfs;
use openkor_world::pl1_save::{PL1_STREAM_DEV_001, Pl1Profile};
use openkor_world::tr_replay::TrReplay;
use std::sync::Arc;

/// Configurable wheel/joystick/gamepad axis & button mapping (`kmjin.ini` + `$dev_001`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControllerProfile {
    pub steer_axis: usize,
    pub gas_axis: usize,
    pub brake_axis: usize,
    pub invert_steer: bool,
    pub invert_gas: bool,
    pub invert_brake: bool,
    /// Maps controller button index (`0..16`) -> retail action index (`0..47`, or `-1` = unbound).
    pub button_actions: [i32; 16],
}

impl Default for ControllerProfile {
    fn default() -> Self {
        let mut button_actions = [-1i32; 16];
        button_actions[0] = 4; // A -> pedal boost / clutch
        button_actions[1] = 21; // B -> horn (`H`, retail action 21)
        button_actions[2] = 6; // X -> gear down
        button_actions[3] = 5; // Y -> gear up
        button_actions[4] = 20; // LB -> camera toggle
        button_actions[5] = 23; // RB -> headlights
        button_actions[6] = 35; // Back -> map (`Tab`, retail action 35)
        button_actions[7] = 41; // Start -> ignition / starter
        Self {
            steer_axis: 0,
            gas_axis: 5,
            brake_axis: 4,
            invert_steer: false,
            invert_gas: false,
            invert_brake: false,
            button_actions,
        }
    }
}

impl ControllerProfile {
    /// Converts `button_actions[0..16] -> action` into per-action `[i16; 47]` codes for `Controls` UI.
    #[must_use]
    pub fn to_action_buttons(&self) -> [i16; 47] {
        let mut out = [-1i16; 47];
        for (btn, &act) in self.button_actions.iter().enumerate() {
            if (0..47).contains(&act) {
                out[act as usize] = btn as i16;
            }
        }
        out
    }

    /// Applies per-action `[i16; 47]` button codes (`0..=15`) back into `button_actions[0..16]`.
    pub fn apply_action_buttons(&mut self, action_buttons: &[i16; 47]) {
        self.button_actions = [-1; 16];
        for (act, &btn) in action_buttons.iter().enumerate() {
            if (0..16).contains(&btn) {
                self.button_actions[btn as usize] = act as i32;
            }
        }
    }

    /// Loads optional `kmjin.ini` and `$dev_001` `.pl1` device bindings via `Vfs`.
    #[must_use]
    pub fn load_from_vfs(vfs: &Arc<dyn Vfs>, profile_path: &str) -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = vfs.read("kmjin.ini") {
            let doc = IniDocument::parse(&raw);
            let parse_axis = |key: &str, cur: usize| -> usize {
                doc.get_utf8("AXES", key)
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|&i| i < 8)
                    .unwrap_or(cur)
            };
            let parse_bool = |sec: &str, key: &str, cur: bool| -> bool {
                doc.get_utf8(sec, key)
                    .and_then(|s| s.trim().parse::<i32>().ok())
                    .map_or(cur, |v| v != 0)
            };
            cfg.steer_axis = parse_axis("steer", cfg.steer_axis);
            cfg.gas_axis = parse_axis("gas", cfg.gas_axis);
            cfg.brake_axis = parse_axis("brake", cfg.brake_axis);
            cfg.invert_steer = parse_bool("AXES", "invert_steer", cfg.invert_steer);
            cfg.invert_gas = parse_bool("AXES", "invert_gas", cfg.invert_gas);
            cfg.invert_brake = parse_bool("AXES", "invert_brake", cfg.invert_brake);
            for (b, slot) in cfg.button_actions.iter_mut().enumerate() {
                let key = format!("btn{b}");
                if let Some(act) = doc
                    .get_utf8("BUTTONS", &key)
                    .and_then(|s| s.trim().parse::<i32>().ok())
                    && (-1..47).contains(&act)
                {
                    *slot = act;
                }
            }
        }
        // Overlay `$dev_001` primary key entries (joystick button codes `0..15`) if populated in `.pl1`.
        if let Ok(prof) = Pl1Profile::open(Arc::clone(vfs), profile_path, OpenMode::Read)
            && let Ok(Some(dev1)) = prof.read_device_bindings(PL1_STREAM_DEV_001)
            && dev1.raw_header.name[0] != 0
        {
            // Clear defaults first so unbound or reassigned buttons are not resurrected on reload.
            cfg.button_actions = [-1; 16];
            for (act_idx, &code) in dev1.bindings.primary_keys.iter().enumerate() {
                if (0..16).contains(&code) {
                    cfg.button_actions[code as usize] = act_idx as i32;
                }
            }
        }
        cfg
    }
}

/// Live playback state for a decoded `.tr` replay (`Records -> Play`).
#[derive(Debug, Clone)]
pub(super) struct ActiveReplayPlayback {
    pub(super) replay_name: String,
    pub(super) replay: TrReplay,
    pub(super) cursor: usize,
    pub(super) speed_scale: f64,
    pub(super) paused: bool,
    pub(super) step_once: bool,
    pub(super) elapsed_ms: f64,
}

impl ActiveReplayPlayback {
    pub(super) fn new(replay_name: String, replay: TrReplay) -> Self {
        Self {
            replay_name,
            replay,
            cursor: 0,
            speed_scale: 1.0,
            paused: false,
            step_once: false,
            elapsed_ms: 0.0,
        }
    }
}

/// Manages all 6 retail DirectInput Force Feedback channels (`vehicle.cpp:3434-3692`):
/// `0=offRoad`, `1=Center`, `2=Resist`, `3=Driftage`, `4=SteerDamage`, `5=Bounce`.
#[derive(Debug, Clone, Default)]
pub(super) struct RetailFfbState {
    pub(super) slots: [i32; 6],
    pub(super) paused: bool,
}

impl RetailFfbState {
    pub(super) fn ensure_slots(&mut self, gamepads: &mut GamepadManager) -> bool {
        if self.slots[0] == 0 {
            self.slots[0] = gamepads.ffb_create_effect(FfbType::Periodic, 0);
        }
        if self.slots[0] == 0 {
            return false;
        }
        if self.slots[1] == 0 {
            self.slots[1] = gamepads.ffb_create_effect(FfbType::Condition, 0);
        }
        if self.slots[2] == 0 {
            self.slots[2] = gamepads.ffb_create_effect(FfbType::Damper, 0);
        }
        if self.slots[3] == 0 {
            self.slots[3] = gamepads.ffb_create_effect(FfbType::Constant, 0);
        }
        if self.slots[4] == 0 {
            self.slots[4] = gamepads.ffb_create_effect(FfbType::Constant, 0);
        }
        if self.slots[5] == 0 {
            self.slots[5] = gamepads.ffb_create_effect(FfbType::Periodic, 0);
        }
        true
    }

    pub(super) fn set_paused(&mut self, gamepads: &mut GamepadManager, paused: bool, now_ms: u64) {
        if self.paused == paused {
            return;
        }
        self.paused = paused;
        let cmd = if paused {
            FfbCommand::PAUSE
        } else {
            FfbCommand::CONTINUE
        };
        let _ = gamepads.ffb_send_command(cmd, now_ms);
    }

    pub(super) fn reset(&mut self, gamepads: &mut GamepadManager, now_ms: u64) {
        gamepads.ffb_destroy_all(now_ms);
        self.slots = [0; 6];
        self.paused = false;
    }
}

/// Synchronizes `host.env.input.bindings` (`i32` retail slots) into `UiController`'s
/// `active_keys` / `active_alt_keys` (`u8` VK slots) so HUD/menu hotkeys match the active profile.
pub(super) fn sync_ui_keybindings(
    bindings: &KeyBindings376,
    active_keys: &mut [u8; 47],
    active_alt_keys: &mut [u8; 47],
) {
    for i in 0..47 {
        let p = bindings.primary_keys[i];
        let s = bindings.secondary_keys[i];
        active_keys[i] = if (1..=255).contains(&p) { p as u8 } else { 0 };
        active_alt_keys[i] = if (1..=255).contains(&s) { s as u8 } else { 0 };
    }
}

/// Formats a keyboard action's primary and optional secondary VK codes for F1 Help (`<p>/<a>`),
/// deduplicating identical keys and ignoring non-keyboard codes (`<= 0` or `>= 256`).
pub(super) fn format_f1_binding_label(primary: i32, secondary: i32) -> String {
    let p = (1..=255).contains(&primary).then_some(primary as u8);
    let s = (1..=255).contains(&secondary).then_some(secondary as u8);
    match (p, s) {
        (Some(pk), Some(sk)) if pk != sk => {
            format!(
                "{}/{}",
                vk_to_retail_key_name(pk),
                vk_to_retail_key_name(sk)
            )
        }
        (Some(k), _) | (None, Some(k)) => vk_to_retail_key_name(k),
        (None, None) => "-".to_owned(),
    }
}
