use crate::copter::CopterTuning;
use crate::host::HostNodeHandle;
use crate::pl1_save::Pl1SaveError;
use crate::player_view::VehicleSoundEvent;
use crate::resource_table::ResourceTableError;
use crate::startup::StartupError;
use openkor_ai::host::AiDiagnostic;
use openkor_formats::cp1251::encode_cp1251;
use openkor_formats::wire::truck::{KeyBindings376, VehicleResDesc300};
use openkor_scene::SceneError;
use openkor_vfs::VfsError;
use std::cell::Cell;
use std::fmt;

/// Retail oracle constant `render_flags` (`0x04004064`).
pub const RETAIL_ORACLE_RENDER_FLAGS: i32 = 67_125_348;
/// Retail `Vehicle_TimeOver` free-budget thresholds per `video_mode` (`g_67b738`,
/// `src/truck/game_shell.cpp:5943-5949`).
pub(super) const VIDEO_MODE_FREE_THRESHOLDS: [u32; 5] =
    [71_680, 122_880, 163_840, 163_840, 460_800];
/// Retail `Game_StartWorld` video-mode memory budgets (`src/truck/helicopter.cpp:2306-2312`).
pub(super) const VIDEO_MODE_BUDGETS: [u32; 5] =
    [460_800, 716_800, 1_536_000, 2_048_000, 0x005d_c000];

/// Exact retail police helicopter tuning constants from `king.exe` (`g_67b284..g_67b2a8`).
#[must_use]
pub fn retail_copter_tuning() -> CopterTuning {
    let tilt_step = f32::from_bits(0x3e49_0fdb); // PI / 16
    let pitch_bias = f32::from_bits(0x3db2_b8c2); // 5 deg
    let turn_accel = f32::from_bits(0x3fc9_0fdb); // PI / 2
    let max_turn_rate = f32::from_bits(0x4006_0a92); // 2*PI / 3
    let lift_scale = f32::from_bits(0x4120_0000); // 10.0
    let max_pitch = f32::from_bits(0x3ec9_0fdb); // PI / 8
    let max_roll = f32::from_bits(0x3f06_0a92); // PI / 6
    let wobble_amp = f32::from_bits(0x3e4c_cccd); // 0.2
    let turn_sim_horizon = (f64::from(max_turn_rate) / f64::from(turn_accel)) as f32;
    CopterTuning {
        tilt_step,
        pitch_bias,
        turn_accel,
        max_turn_rate,
        lift_scale,
        max_pitch,
        max_roll,
        wobble_amp,
        turn_sim_horizon,
    }
}

/// Typed errors returned by [`super::NativeWorldHost`] boot, load, save, and streaming operations.
#[derive(Debug)]
pub enum NativeHostError {
    Vfs(VfsError),
    Scene(SceneError),
    Startup(StartupError),
    ResourceTable(ResourceTableError),
    Pl1(Pl1SaveError),
    RoadLoad(String),
    Fatal(String),
}

impl fmt::Display for NativeHostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "native host VFS error: {e}"),
            Self::Scene(e) => write!(f, "native host scene error: {e}"),
            Self::Startup(e) => write!(f, "native host startup error: {e}"),
            Self::ResourceTable(e) => write!(f, "native host resource table error: {e}"),
            Self::Pl1(e) => write!(f, "native host .pl1 error: {e}"),
            Self::RoadLoad(msg) => write!(f, "native host AI/road load error: {msg}"),
            Self::Fatal(msg) => write!(f, "native host fatal error: {msg}"),
        }
    }
}

impl std::error::Error for NativeHostError {}

impl From<VfsError> for NativeHostError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}
impl From<SceneError> for NativeHostError {
    fn from(e: SceneError) -> Self {
        Self::Scene(e)
    }
}
impl From<StartupError> for NativeHostError {
    fn from(e: StartupError) -> Self {
        Self::Startup(e)
    }
}
impl From<ResourceTableError> for NativeHostError {
    fn from(e: ResourceTableError) -> Self {
        Self::ResourceTable(e)
    }
}
impl From<Pl1SaveError> for NativeHostError {
    fn from(e: Pl1SaveError) -> Self {
        Self::Pl1(e)
    }
}

/// Optional retail SinglePlayer menu options (`s\backSingNew.txr`) applied after `boot_assets`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetailStartOptions {
    pub arcade: bool,
    pub start_car: bool,
    pub traffic_pct: i16,
    pub day_pct: i16,
    pub weather_pct: i16,
}

/// Simulation clock mirroring `View_BeginFrame` (`src/engine/framework.cpp:3841`)
/// and `Oracle_OverrideTime` (`sub_ms` tie-breaker).
#[derive(Debug, Clone)]
pub struct SimClock {
    pub main_view_time: f64,
    pub main_view_dt: f64,
    pub game_time: f64,
    pub frame_time: f64,
    prev_raw_s: Option<f64>,
    pub frame_now_ms: f64,
    /// Interior-mutable sub-ms counter so `AiDriverHost::tsc_now_ms(&self)` can advance
    /// cleanly under `&self` without `unsafe`.
    sub_ms: Cell<f64>,
}

impl Default for SimClock {
    fn default() -> Self {
        Self {
            main_view_time: 0.0,
            main_view_dt: 0.0,
            game_time: 0.0,
            frame_time: 0.0,
            prev_raw_s: None,
            frame_now_ms: 0.0,
            sub_ms: Cell::new(0.0),
        }
    }
}

impl SimClock {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Retail `World_Reset` (`framework.cpp:3568-3573`): resets `game_time = 0.0`
    /// and anchors `prev_raw_s` to the current frame timestamp (`now_ms * 0.001`).
    pub fn world_reset(&mut self, now_ms: f64) {
        self.main_view_time = 0.0;
        self.main_view_dt = 0.1;
        self.game_time = 0.0;
        self.frame_time = 0.1;
        self.frame_now_ms = now_ms;
        self.prev_raw_s = if now_ms > 0.0 {
            Some(now_ms * 0.001)
        } else {
            None
        };
        self.sub_ms.set(0.0);
    }

    /// Advances the clock for a new frame timestamp `now_ms`, applying retail
    /// `View_BeginFrame` dt clamping (`> 0.3 -> 0.05`, `< 0 || > 100 -> 0.0`).
    pub fn begin_frame(&mut self, now_ms: f64, paused: bool) {
        self.frame_now_ms = now_ms;
        self.sub_ms.set(0.0);
        let now_s = now_ms * 0.001;
        let raw_dt = match self.prev_raw_s {
            Some(prev) => now_s - prev,
            None => 0.0,
        };
        self.prev_raw_s = Some(now_s);

        let dt = if paused || !(0.0..=100.0).contains(&raw_dt) {
            0.0
        } else if raw_dt > 0.3 {
            0.05
        } else {
            raw_dt
        };
        self.main_view_dt = dt;
        self.main_view_time += dt;
        self.game_time = self.main_view_time;
        self.frame_time = if dt > 0.25 { 0.25 } else { dt };
    }

    /// Retail `Tsc_Now()` / `Oracle_OverrideTime`: returns `frame_now_ms + sub_ms`
    /// and advances `sub_ms += 0.001`.
    #[must_use]
    pub fn tsc_now_ms(&self) -> f64 {
        let cur = self.sub_ms.get();
        self.sub_ms.set(cur + 0.001);
        self.frame_now_ms + cur
    }
}

/// Digital touchscreen driving overlay state OR'd with physical keyboard actions without
/// clobbering `keys_down` or depending on user key rebinds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TouchDrivingKeys {
    pub left: bool,
    pub right: bool,
    pub gas: bool,
    pub brake: bool,
    pub boost: bool,
    pub horn: bool,
    pub handbrake: bool,
    /// Single-sim-tick rising pulses consumed after one fixed simulation frame executes.
    pub pulse_gear_up: bool,
    pub pulse_gear_down: bool,
    pub pulse_camera: bool,
    pub pulse_wipers: bool,
    pub pulse_ignition: bool,
}

/// Keyboard / control profile input state (`g_6d1948` + `KeyBindings376`).
#[derive(Debug, Clone)]
pub struct KeyInputState {
    pub keys_down: [bool; 256],
    /// Virtual touchscreen driving state OR'd cleanly with `keys_down` without clobbering keyboard.
    pub touch_driving: TouchDrivingKeys,
    pub bindings: KeyBindings376,
    pub screen_size: (i32, i32),
    pub pedal_sens_pct: i16,
    pub grip_ease_pct: i16,
    pub auto_gearbox: i32,
    pub net_game_mode: i32,
    pub net_player_count: i32,
    pub full_sim_enabled: bool,
    pub has_3d_cab_view: bool,
    pub camera_view_angle: f32,
    pub key_profile_flag_692: i32,
    /// Clamped analog steering axis in `[-1.0, 1.0]` (`0.0` = neutral).
    pub steer_axis: f32,
    /// Clamped analog gas/combined pedal axis in `[-1.0, 1.0]` (`0.0` = neutral).
    pub gas_axis: f32,
    /// Clamped analog split-brake pedal axis in `[-1.0, 1.0]` (`0.0` = neutral).
    pub brake_axis: f32,
    /// Retail split-pedal mode (`false` = combined `gas_axis` resting at `0.0`).
    pub split_pedals: bool,
}

impl KeyInputState {
    /// Retail `ControlPreset_Default` keyboard bindings (`src/truck/vehicle.cpp:302-309`).
    #[must_use]
    pub fn retail_default_bindings() -> KeyBindings376 {
        let mut bindings = KeyBindings376::default();
        // Each retail table offset in `ControlPreset_Default` is `2 * VK`.
        const DEFAULT_BINDINGS: [(usize, i32); 43] = [
            (0, 0x26),  // Up = gas
            (1, 0x25),  // Left = steer left
            (2, 0x27),  // Right = steer right
            (3, 0x28),  // Down = brake/reverse
            (4, 0x11),  // Ctrl = pedal boost / clutch
            (5, 0x41),  // A = gear up / forward
            (6, 0x5A),  // Z = gear down / reverse
            (7, 0x58),  // X
            (8, 0x31),  // 1
            (9, 0x32),  // 2
            (10, 0x33), // 3
            (11, 0x34), // 4
            (12, 0x35), // 5
            (13, 0x36), // 6
            (14, 0x37), // 7
            (15, 0x38), // 8
            (16, 0x39), // 9
            (17, 0x30), // 0
            (20, 0x56), // V
            (21, 0x48), // H = horn
            (22, 0x42), // B = handbrake
            (23, 0x4C), // L = lights
            (24, 0x24), // Home
            (25, 0x23), // End
            (26, 0x2E), // Delete
            (27, 0x22), // PageDown
            (28, 0x4D), // M = monitor / mirror
            (29, 0x77), // F8 (quicksave)
            (30, 0x78), // F9 (quickload)
            (31, 0x74), // F5 (radio)
            (32, 0x75), // F6
            (33, 0x6B), // Numpad + (board/load)
            (34, 0x6D), // Numpad - (drop cargo)
            (35, 0x09), // Tab (map)
            (36, 0x71), // F2
            (37, 0x72), // F3
            (38, 0x57), // W (wipers)
            (39, 0x70), // F1
            (40, 0x54), // T (hitch)
            (41, 0x20), // Space (ignition/starter)
            (42, 0x08), // Backspace
            (43, 0x50), // P (pager)
            (44, 0x73), // F4
        ];
        bindings.primary_keys.fill(-1);
        bindings.secondary_keys.fill(-1);
        for (slot, vk) in DEFAULT_BINDINGS {
            bindings.primary_keys[slot] = vk;
        }
        // Deviation DEV-016: populate compact-keyboard secondary alternates (`Shift`, `[`, `]`, `Q`, `E`, `=`, `-`).
        bindings.apply_compact_alt_fallbacks();
        bindings
    }

    /// Replaces active bindings from a loaded `.pl1` `$dev_000` payload, resetting to
    /// [`Self::retail_default_bindings`] when missing or completely unbound across both
    /// primary and secondary arrays, and filling compact alternates in memory for legacy profiles.
    pub fn apply_loaded_bindings(&mut self, loaded: Option<KeyBindings376>) {
        self.bindings = Self::retail_default_bindings();
        if let Some(mut kb) = loaded
            && kb
                .primary_keys
                .iter()
                .chain(&kb.secondary_keys)
                .any(|&k| k > 0)
        {
            kb.apply_compact_alt_fallbacks();
            self.bindings = kb;
        }
    }
}

impl Default for KeyInputState {
    fn default() -> Self {
        Self {
            keys_down: [false; 256],
            touch_driving: TouchDrivingKeys::default(),
            bindings: Self::retail_default_bindings(),
            screen_size: (800, 600),
            pedal_sens_pct: 50,
            grip_ease_pct: 50,
            auto_gearbox: 1,
            net_game_mode: 0,
            net_player_count: 1,
            full_sim_enabled: true,
            has_3d_cab_view: false,
            camera_view_angle: 1.0,
            key_profile_flag_692: 0,
            steer_axis: 0.0,
            gas_axis: 0.0,
            brake_axis: 0.0,
            split_pedals: false,
        }
    }
}

impl KeyInputState {
    pub fn set_key(&mut self, vk: usize, down: bool) {
        if vk < self.keys_down.len() {
            self.keys_down[vk] = down;
        }
    }

    pub fn clear_keys(&mut self) {
        self.keys_down.fill(false);
        self.touch_driving = TouchDrivingKeys::default();
    }

    /// Updates all continuous touchscreen driving actions (`Up`/`Left`/`Right`/`Down`/`Ctrl`/
    /// `Horn`/`Handbrake`) without clobbering physical `keys_down` or pending 1-frame touch pulses.
    #[allow(clippy::too_many_arguments)]
    pub fn set_touch_driving(
        &mut self,
        left: bool,
        right: bool,
        gas: bool,
        brake: bool,
        boost: bool,
        horn: bool,
        handbrake: bool,
    ) {
        self.touch_driving.left = left;
        self.touch_driving.right = right;
        self.touch_driving.gas = gas;
        self.touch_driving.brake = brake;
        self.touch_driving.boost = boost;
        self.touch_driving.horn = horn;
        self.touch_driving.handbrake = handbrake;
    }

    /// Queues a 1-sim-frame touch action pulse (`5`=gear up, `6`=gear down, `20`=camera,
    /// `38`=wipers, `41`=ignition) independent of keyboard bindings.
    pub fn pulse_touch_action(&mut self, action_id: i32) {
        match action_id {
            5 => self.touch_driving.pulse_gear_up = true,
            6 => self.touch_driving.pulse_gear_down = true,
            20 => self.touch_driving.pulse_camera = true,
            38 => self.touch_driving.pulse_wipers = true,
            41 => self.touch_driving.pulse_ignition = true,
            _ => {}
        }
    }

    /// Clears all pending 1-sim-frame touch action pulses after a simulation tick consumes them.
    pub fn consume_touch_pulses(&mut self) {
        self.touch_driving.pulse_gear_up = false;
        self.touch_driving.pulse_gear_down = false;
        self.touch_driving.pulse_camera = false;
        self.touch_driving.pulse_wipers = false;
        self.touch_driving.pulse_ignition = false;
    }

    /// Releases continuous virtual touchscreen driving actions while preserving any pending
    /// 1-sim-frame tap pulses queued in the same event batch.
    pub fn clear_touch_driving(&mut self) {
        self.touch_driving.left = false;
        self.touch_driving.right = false;
        self.touch_driving.gas = false;
        self.touch_driving.brake = false;
        self.touch_driving.boost = false;
        self.touch_driving.horn = false;
        self.touch_driving.handbrake = false;
    }

    /// Updates only the analog steering axis (`[-1.0, 1.0]`, `NaN` -> `0.0`) for touch slider
    /// steering without modifying pedal axes or `split_pedals`.
    pub fn set_touch_steer_axis(&mut self, steer: f32) {
        self.steer_axis = if steer.is_finite() {
            steer.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }

    /// Updates analog driving axes with finite clamping to `[-1.0, 1.0]` (`NaN` -> `0.0`).
    pub fn set_analog_axes(&mut self, steer: f32, gas: f32, brake: f32, split_pedals: bool) {
        let clamp_axis = |v: f32| {
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        };
        self.steer_axis = clamp_axis(steer);
        self.gas_axis = clamp_axis(gas);
        self.brake_axis = clamp_axis(brake);
        self.split_pedals = split_pedals;
    }

    /// Resets all analog driving axes back to neutral keyboard-only defaults.
    pub fn clear_analog_axes(&mut self) {
        self.steer_axis = 0.0;
        self.gas_axis = 0.0;
        self.brake_axis = 0.0;
        self.split_pedals = false;
    }

    #[must_use]
    pub fn action_pressed(&self, action_id: i32) -> i32 {
        let Ok(idx) = usize::try_from(action_id) else {
            return 0;
        };
        if idx >= 47 {
            return 0;
        }
        let k1 = self.bindings.primary_keys[idx];
        let k2 = self.bindings.secondary_keys[idx];
        let p1 = usize::try_from(k1)
            .ok()
            .is_some_and(|k| k < 256 && self.keys_down[k]);
        let p2 = usize::try_from(k2)
            .ok()
            .is_some_and(|k| k < 256 && self.keys_down[k]);
        let touch = match action_id {
            0 => self.touch_driving.gas,
            1 => self.touch_driving.left,
            2 => self.touch_driving.right,
            3 => self.touch_driving.brake,
            4 => self.touch_driving.boost,
            5 => self.touch_driving.pulse_gear_up,
            6 => self.touch_driving.pulse_gear_down,
            20 => self.touch_driving.pulse_camera,
            21 => self.touch_driving.horn,
            22 => self.touch_driving.handbrake,
            38 => self.touch_driving.pulse_wipers,
            41 => self.touch_driving.pulse_ignition,
            _ => false,
        };
        i32::from(p1 || p2 || touch)
    }

    /// Resolves a retail action index (`0..47`) to its bound primary (or secondary) Win32 VK code.
    #[must_use]
    pub fn resolve_vk_for_action(&self, action_idx: usize) -> Option<u8> {
        if action_idx >= 47 {
            return None;
        }
        let k1 = self.bindings.primary_keys[action_idx];
        if (1..256).contains(&k1) {
            return Some(k1 as u8);
        }
        let k2 = self.bindings.secondary_keys[action_idx];
        if (1..256).contains(&k2) {
            return Some(k2 as u8);
        }
        None
    }
}

/// Interactive world item (`row in 1..=4`: mine, spike strip, speed radar, race gate).
#[derive(Debug, Clone)]
pub struct InteractiveWorldItem {
    pub kind: i32,
    pub resource_id: i32,
    pub item_id: i32,
    pub state: i32,
    pub lit_mask: i32,
    pub is_local: i32,
    /// Simulation timestamp (`main_view_time`) when a speed radar (`row == 3`) last flashed.
    pub trigger_time: f64,
    pub mod_name: String,
    pub item_name: String,
    pub node: HostNodeHandle,
}

/// Recorded outbound diagnostic / HUD / event log for headless inspection & tests.
#[derive(Debug, Clone, Default)]
pub struct HostLog {
    pub screen_messages: Vec<String>,
    pub hud_messages: Vec<String>,
    pub diagnostics: Vec<AiDiagnostic>,
    pub sound_events: Vec<VehicleSoundEvent>,
    pub fatal_message: Option<String>,
}

const MAX_HOST_LOG_ENTRIES: usize = 4096;

impl HostLog {
    fn push_bounded<T>(buf: &mut Vec<T>, item: T) {
        if buf.len() >= MAX_HOST_LOG_ENTRIES {
            buf.drain(..MAX_HOST_LOG_ENTRIES / 2);
        }
        buf.push(item);
    }

    pub fn push_screen_message(&mut self, msg: String) {
        Self::push_bounded(&mut self.screen_messages, msg);
    }

    pub fn push_hud_message(&mut self, msg: String) {
        Self::push_bounded(&mut self.hud_messages, msg);
    }

    pub fn push_diagnostic(&mut self, diag: AiDiagnostic) {
        Self::push_bounded(&mut self.diagnostics, diag);
    }

    pub fn push_sound_event(&mut self, event: VehicleSoundEvent) {
        Self::push_bounded(&mut self.sound_events, event);
    }
}

pub(crate) fn write_cstr_bytes(dst: &mut [u8], s: &str) {
    dst.fill(0);
    if dst.is_empty() {
        return;
    }
    let cp = encode_cp1251(s);
    let n = cp.len().min(dst.len() - 1);
    dst[..n].copy_from_slice(&cp[..n]);
}

/// Builds a fresh [`VehicleResDesc300`] matching retail `Fx_ObjectInit(..., NULL)` + `Car_ResetSetup`
/// (`ramps = [1.0; 4]`, `extra_val13 = 1.0`, `cab_settings[28..35] = [1.0; 7]` — full fuel & intact parts).
pub(crate) fn fresh_vehicle_desc(
    type_and_variant: i32,
    slot_id: i32,
    mat: [f32; 12],
    room_name: &str,
) -> VehicleResDesc300 {
    let mut desc = VehicleResDesc300 {
        type_and_variant,
        slot_id,
        mat,
        ..VehicleResDesc300::default()
    };
    desc.setup.ramps = [1.0; 4];
    desc.setup.extra_val13 = 1.0;
    desc.setup.cab_settings[28..35].fill(1.0);
    write_cstr_bytes(&mut desc.room_name, room_name);
    desc
}
