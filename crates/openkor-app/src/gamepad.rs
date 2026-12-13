//! Unified controller (gamepad, steering wheel, joystick) and Force Feedback mixer.
//!
//! Uses `gilrs` on Windows, Linux, and macOS (skipped completely in headless mode and gated
//! off on Android where `gilrs 0.11` lacks a backend). Deterministic `VirtualGamepad`
//! injection and the 16-slot `FfbMixer` work identically on all platforms.

#[cfg(not(target_os = "android"))]
use gilrs::{
    Axis as GilrsAxis, Button as GilrsButton, GamepadId, Gilrs, GilrsBuilder, MappingSource,
    ff::{BaseEffect, BaseEffectType, Effect, EffectBuilder, Repeat, Replay, Ticks},
};

/// Maximum enumerated gamepads/controllers (matches `MAX_SDL_JOYSTICKS` in `platform_sdl.cpp`).
pub const MAX_GAMEPADS: usize = 10;

/// Maximum concurrent Force Feedback effect slots (matches `MAX_FFB_EFFECTS`).
pub const MAX_FFB_EFFECTS: usize = 16;

/// DirectInput centered POV hat sentinel.
pub const POV_CENTERED: u32 = 0xFFFF_FFFF;

/// DirectInput device type constants matching `platform_sdl.cpp:1453-1460`.
pub const DEVTYPE_GAMEPAD: i32 = 0x0404;
pub const DEVTYPE_WHEEL: i32 = 0x0604;
pub const DEVTYPE_FLIGHT_STICK: i32 = 0x0304;
pub const DEVTYPE_JOYSTICK: i32 = 0x0204;

/// Enumerated controller metadata (matches `PlatformJoyInfo`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoyInfo {
    pub name: String,
    pub dev_type: i32,
    pub num_axes: i32,
    pub num_buttons: i32,
    pub num_hats: i32,
    pub num_sliders: i32,
    pub axis_mask: u32,
    pub has_ffb: bool,
}

impl Default for JoyInfo {
    fn default() -> Self {
        Self {
            name: String::new(),
            dev_type: DEVTYPE_GAMEPAD,
            num_axes: 0,
            num_buttons: 0,
            num_hats: 0,
            num_sliders: 0,
            axis_mask: 0,
            has_ffb: false,
        }
    }
}

/// Polled controller state matching DirectInput / `JoyState` conventions.
///
/// Axes are scaled to `[-1000, 1000]` (triggers `[0, 1000]`), POV angles are in hundredths of
/// a degree (`0..=31500` or [`POV_CENTERED`]), and pressed buttons hold `0x80`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JoyState {
    pub axis: [i32; 8],
    pub pov: [u32; 4],
    pub buttons: [u8; 32],
}

impl Default for JoyState {
    fn default() -> Self {
        Self {
            axis: [0; 8],
            pov: [POV_CENTERED; 4],
            buttons: [0; 32],
        }
    }
}

/// Force Feedback effect kind (matches `PlatformFfbType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum FfbType {
    Periodic = 1,
    Constant = 2,
    Condition = 3,
    Damper = 4,
}

impl FfbType {
    #[must_use]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            1 => Some(Self::Periodic),
            2 => Some(Self::Constant),
            3 => Some(Self::Condition),
            4 => Some(Self::Damper),
            _ => None,
        }
    }
}

/// DirectInput FFB command bitflags (`DISFFC_*`).
pub struct FfbCommand;

impl FfbCommand {
    pub const RESET: i32 = 0x01;
    pub const STOP_ALL: i32 = 0x02;
    pub const PAUSE: i32 = 0x04;
    pub const CONTINUE: i32 = 0x08;
}

/// Scales a normalized axis value (`[-1.0, 1.0]` for sticks/wheels, `[0.0, 1.0]` for triggers)
/// with deadzone `deadzone_10000` (`0..=9500`, representing `0%..=95%`) into `[-1000, 1000]`
/// (or `[0, 1000]` for triggers), matching `ScaleAxisWithDeadZone` in `platform_sdl.cpp`.
#[must_use]
pub fn scale_axis_with_deadzone(raw: f32, deadzone_10000: i32, is_trigger: bool) -> i32 {
    let dz = f64::from(deadzone_10000.clamp(0, 9500)) / 10_000.0;
    if is_trigger {
        let norm = f64::from(raw.clamp(0.0, 1.0));
        if norm <= dz {
            return 0;
        }
        let scaled = (((norm - dz) / (1.0 - dz)) * 1000.0).min(1000.0);
        return (scaled + 0.5) as i32;
    }

    let norm = f64::from(raw.clamp(-1.0, 1.0));
    let abs_norm = norm.abs();
    if abs_norm <= dz {
        return 0;
    }
    let scaled = (((abs_norm - dz) / (1.0 - dz)) * 1000.0).min(1000.0);
    let mag = (scaled + 0.5) as i32;
    if norm < 0.0 { -mag } else { mag }
}

/// Converts 4 directional D-pad booleans into a DirectInput POV angle (`0..=31500`) or
/// [`POV_CENTERED`] when centered or when opposing directions are pressed simultaneously.
#[must_use]
pub const fn dpad_to_pov(up: bool, right: bool, down: bool, left: bool) -> u32 {
    if (up && down) || (left && right) {
        return POV_CENTERED;
    }
    match (up, right, down, left) {
        (true, false, false, false) => 0,
        (true, true, false, false) => 4_500,
        (false, true, false, false) => 9_000,
        (false, true, true, false) => 13_500,
        (false, false, true, false) => 18_000,
        (false, false, true, true) => 22_500,
        (false, false, false, true) => 27_000,
        (true, false, false, true) => 31_500,
        _ => POV_CENTERED,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct FfbSlot {
    in_use: bool,
    running: bool,
    kind: Option<FfbType>,
    gain_10000: i32,
    mag_10000: i32,
    period_us: u32,
    one_shot_end_ms: u64,
}

/// Pure deterministic 16-slot Force Feedback mixer and dual-motor rumble synthesizer.
///
/// Mirrors `platform_sdl.cpp:1323-1900`:
/// - `create_effect` returns 1-based slot IDs `1..=16` (`0` when full).
/// - `FfbType::Constant` initializes `gain_10000 = param.abs().clamp(0, 10000)`.
/// - `FfbCommand::RESET` / `STOP_ALL` stop running effects while preserving slot allocation (`in_use`);
///   only `destroy_all()` frees slots.
/// - `restart_periodic` clamps timed one-shot duration to `60..=1500 ms`.
#[derive(Debug, Clone, Default)]
pub struct FfbMixer {
    slots: [FfbSlot; MAX_FFB_EFFECTS],
    paused: bool,
}

impl FfbMixer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn create_effect(&mut self, kind: FfbType, param: i32) -> i32 {
        let Some(idx) = self.slots.iter().position(|s| !s.in_use) else {
            return 0;
        };
        let gain_10000 = if kind == FfbType::Constant {
            param.saturating_abs().clamp(0, 10_000)
        } else {
            10_000
        };
        self.slots[idx] = FfbSlot {
            in_use: true,
            running: false,
            kind: Some(kind),
            gain_10000,
            mag_10000: param,
            period_us: 1_000_000,
            one_shot_end_ms: 0,
        };
        (idx + 1) as i32
    }

    pub fn destroy_all(&mut self) {
        self.slots = [FfbSlot::default(); MAX_FFB_EFFECTS];
    }

    fn slot_mut(&mut self, effect_id: i32) -> Option<&mut FfbSlot> {
        let idx = usize::try_from(effect_id.checked_sub(1)?).ok()?;
        let slot = self.slots.get_mut(idx)?;
        slot.in_use.then_some(slot)
    }

    pub fn stop_effect(&mut self, effect_id: i32) {
        if let Some(s) = self.slot_mut(effect_id) {
            s.running = false;
            s.one_shot_end_ms = 0;
        }
    }

    /// Returns `1` (`DIEGES_PLAYING`) if active and not expired, `0` otherwise.
    pub fn status(&mut self, effect_id: i32, now_ms: u64) -> i32 {
        if self.paused {
            return 0;
        }
        let Some(s) = self.slot_mut(effect_id) else {
            return 0;
        };
        if !s.running {
            return 0;
        }
        if s.one_shot_end_ms != 0 && now_ms >= s.one_shot_end_ms {
            s.running = false;
            s.one_shot_end_ms = 0;
            return 0;
        }
        1
    }

    pub fn set_gain(&mut self, effect_id: i32, gain_10000: i32) {
        if let Some(s) = self.slot_mut(effect_id) {
            s.gain_10000 = gain_10000.clamp(0, 10_000);
            s.running = true;
            s.one_shot_end_ms = 0;
        }
    }

    pub fn set_magnitude(&mut self, effect_id: i32, mag_10000: i32) {
        if let Some(s) = self.slot_mut(effect_id) {
            s.mag_10000 = mag_10000.clamp(-10_000, 10_000);
            s.running = true;
            s.one_shot_end_ms = 0;
        }
    }

    pub fn set_periodic(
        &mut self,
        effect_id: i32,
        mag_10000: i32,
        _offset_10000: i32,
        period_us: u32,
    ) {
        if let Some(s) = self.slot_mut(effect_id) {
            s.mag_10000 = mag_10000.clamp(-10_000, 10_000);
            s.period_us = period_us.max(1_000);
            s.running = true;
            s.one_shot_end_ms = 0;
        }
    }

    pub fn set_condition(&mut self, effect_id: i32, gain_10000: i32, _coeff_10000: i32) {
        if let Some(s) = self.slot_mut(effect_id) {
            s.gain_10000 = gain_10000.clamp(0, 10_000);
            s.running = true;
            s.one_shot_end_ms = 0;
        }
    }

    pub fn restart_periodic(
        &mut self,
        effect_id: i32,
        mag_10000: i32,
        period_us: u32,
        now_ms: u64,
    ) {
        if let Some(s) = self.slot_mut(effect_id) {
            s.mag_10000 = mag_10000.clamp(-10_000, 10_000);
            s.period_us = period_us.max(1_000);
            s.running = true;
            let dur_ms = (u64::from(s.period_us) / 1_000).clamp(60, 1_500);
            s.one_shot_end_ms = now_ms.saturating_add(dur_ms);
        }
    }

    /// Processes DirectInput `DISFFC_*` bitflag commands (`RESET`, `STOP_ALL`, `PAUSE`, `CONTINUE`).
    ///
    /// Returns `0` (`S_OK`). Note that `RESET`/`STOP_ALL` stop running slots without freeing `in_use`.
    pub fn send_command(&mut self, command: i32) -> i32 {
        if (command & (FfbCommand::RESET | FfbCommand::STOP_ALL)) != 0 {
            for s in &mut self.slots {
                if s.in_use {
                    s.running = false;
                    s.one_shot_end_ms = 0;
                }
            }
        }
        if (command & FfbCommand::PAUSE) != 0 {
            self.paused = true;
        }
        if (command & FfbCommand::CONTINUE) != 0 {
            self.paused = false;
        }
        0
    }

    /// Computes combined dual-motor rumble intensities `(low_freq, high_freq)` in `0..=65535`,
    /// expiring finished one-shot slots against `now_ms`.
    pub fn compute_rumble(&mut self, now_ms: u64) -> (u16, u16) {
        if self.paused {
            return (0, 0);
        }
        let mut low_acc = 0.0f64;
        let mut high_acc = 0.0f64;
        for s in &mut self.slots {
            if !s.in_use || !s.running {
                continue;
            }
            if s.one_shot_end_ms != 0 && now_ms >= s.one_shot_end_ms {
                s.running = false;
                s.one_shot_end_ms = 0;
                continue;
            }
            let gain = f64::from(s.gain_10000.clamp(0, 10_000)) / 10_000.0;
            let mag = f64::from(s.mag_10000.clamp(-10_000, 10_000)).abs() / 10_000.0;
            let amp = gain * mag;
            if amp <= 0.001 {
                continue;
            }
            match s.kind {
                Some(FfbType::Constant) => {
                    low_acc += amp * 0.85;
                    high_acc += amp * 0.35;
                }
                Some(FfbType::Periodic) => {
                    if s.one_shot_end_ms != 0 || s.period_us >= 80_000 {
                        low_acc += amp;
                        high_acc += amp * 0.6;
                    } else {
                        low_acc += amp * 0.35;
                        high_acc += amp;
                    }
                }
                _ => {}
            }
        }
        let low16 = (low_acc.min(1.0) * 65_535.0) as u16;
        let high16 = (high_acc.min(1.0) * 65_535.0) as u16;
        (low16, high16)
    }
}

/// Deterministic synthetic controller for headless and CI unit/host tests (replaces
/// `SDL_AttachVirtualJoystick` without requiring physical hardware).
#[derive(Debug, Clone)]
pub struct VirtualGamepad {
    pub info: JoyInfo,
    /// Raw normalized axes: `[-1.0, 1.0]` for sticks/wheels, `[0.0, 1.0]` for triggers.
    pub raw_axes: [f32; 8],
    /// Marks which axes use `[0.0, 1.0]` trigger scaling (e.g. indices 4 and 5 for standard pads).
    pub is_trigger_axis: [bool; 8],
    pub buttons: [bool; 32],
    pub pov: [u32; 4],
    pub connected: bool,
    pub last_rumble: (u16, u16),
    pub rumble_calls: u64,
}

impl VirtualGamepad {
    /// Creates a standard 6-axis, 11-button, 1-hat gamepad with FFB enabled.
    #[must_use]
    pub fn standard_gamepad(name: impl Into<String>) -> Self {
        Self {
            info: JoyInfo {
                name: name.into(),
                dev_type: DEVTYPE_GAMEPAD,
                num_axes: 6,
                num_buttons: 11,
                num_hats: 1,
                num_sliders: 0,
                axis_mask: 0x3F,
                has_ffb: true,
            },
            raw_axes: [0.0; 8],
            is_trigger_axis: [false, false, false, false, true, true, false, false],
            buttons: [false; 32],
            pov: [POV_CENTERED; 4],
            connected: true,
            last_rumble: (0, 0),
            rumble_calls: 0,
        }
    }

    /// Creates a steering wheel descriptor with `axes` axes, `buttons` buttons, `hats` hats, and FFB.
    #[must_use]
    pub fn steering_wheel(
        name: impl Into<String>,
        axes: i32,
        buttons: i32,
        hats: i32,
        has_ffb: bool,
    ) -> Self {
        let clamped_axes = axes.clamp(0, 8);
        let num_axes = clamped_axes.min(6);
        let num_sliders = (clamped_axes - 6).max(0);
        let axis_mask = if clamped_axes > 0 {
            (1u32 << clamped_axes) - 1
        } else {
            0
        };
        Self {
            info: JoyInfo {
                name: name.into(),
                dev_type: DEVTYPE_WHEEL,
                num_axes,
                num_buttons: buttons.clamp(0, 32),
                num_hats: hats.clamp(0, 4),
                num_sliders,
                axis_mask,
                has_ffb,
            },
            raw_axes: [0.0; 8],
            is_trigger_axis: [false; 8],
            buttons: [false; 32],
            pov: [POV_CENTERED; 4],
            connected: true,
            last_rumble: (0, 0),
            rumble_calls: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceSource {
    Virtual(usize),
    #[cfg(not(target_os = "android"))]
    Hardware(GamepadId),
}

struct EnumeratedDevice {
    source: DeviceSource,
    info: JoyInfo,
}

/// Manages hardware (`gilrs`) and virtual controllers, deadzones, polling, and Force Feedback.
pub struct GamepadManager {
    #[cfg_attr(target_os = "android", allow(dead_code))]
    headless: bool,
    #[cfg(not(target_os = "android"))]
    gilrs: Option<Gilrs>,
    #[cfg(not(target_os = "android"))]
    gilrs_init_attempted: bool,
    #[cfg(not(target_os = "android"))]
    active_ff_effect: Option<Effect>,
    #[cfg(not(target_os = "android"))]
    last_hw_rumble: (u16, u16),
    virtual_devices: Vec<VirtualGamepad>,
    enumerated: Vec<EnumeratedDevice>,
    active_source: Option<DeviceSource>,
    deadzones: [i32; 8],
    auto_center: bool,
    ffb: FfbMixer,
}

impl Default for GamepadManager {
    fn default() -> Self {
        Self::new(false)
    }
}

impl GamepadManager {
    /// Creates a new controller manager. When `headless == true`, `gilrs` OS backends are never
    /// initialized (keeping headless oracle runs completely deterministic and hardware-free).
    #[must_use]
    pub fn new(headless: bool) -> Self {
        Self {
            headless,
            #[cfg(not(target_os = "android"))]
            gilrs: None,
            #[cfg(not(target_os = "android"))]
            gilrs_init_attempted: false,
            #[cfg(not(target_os = "android"))]
            active_ff_effect: None,
            #[cfg(not(target_os = "android"))]
            last_hw_rumble: (0, 0),
            virtual_devices: Vec::new(),
            enumerated: Vec::new(),
            active_source: None,
            deadzones: [0; 8],
            auto_center: true,
            ffb: FfbMixer::new(),
        }
    }

    /// Attaches a synthetic controller for deterministic testing and returns its virtual index.
    pub fn attach_virtual(&mut self, dev: VirtualGamepad) -> usize {
        let idx = self.virtual_devices.len();
        self.virtual_devices.push(dev);
        idx
    }

    /// Returns a mutable handle to an attached virtual controller.
    pub fn virtual_mut(&mut self, idx: usize) -> Option<&mut VirtualGamepad> {
        self.virtual_devices.get_mut(idx)
    }

    /// Returns a shared handle to an attached virtual controller.
    #[must_use]
    pub fn virtual_ref(&self, idx: usize) -> Option<&VirtualGamepad> {
        self.virtual_devices.get(idx)
    }

    /// Removes all attached virtual controllers and closes any active virtual selection.
    pub fn clear_virtual(&mut self) {
        if matches!(self.active_source, Some(DeviceSource::Virtual(_))) {
            self.close();
        }
        self.virtual_devices.clear();
    }

    #[cfg(not(target_os = "android"))]
    fn ensure_gilrs(&mut self) {
        if self.headless || self.gilrs_init_attempted {
            return;
        }
        self.gilrs_init_attempted = true;
        // Disable gilrs's hardcoded 10% deadzone / 1% jitter filter so steering wheels and
        // our configurable `scale_axis_with_deadzone` remain authoritative.
        match GilrsBuilder::new().with_default_filters(false).build() {
            Ok(g) => self.gilrs = Some(g),
            Err(err) => {
                log::warn!("openkor-app: gilrs initialization unavailable: {err}");
            }
        }
    }

    #[cfg(not(target_os = "android"))]
    fn drain_gilrs_events(&mut self) {
        if let Some(g) = self.gilrs.as_mut() {
            while g.next_event().is_some() {}
        }
    }

    /// Refreshes the list of connected controllers (virtual devices first, then `gilrs` devices,
    /// capped at [`MAX_GAMEPADS`], skipping devices with zero axes/sliders/buttons).
    pub fn refresh(&mut self) -> usize {
        self.enumerated.clear();

        for (idx, vdev) in self.virtual_devices.iter().enumerate() {
            if self.enumerated.len() >= MAX_GAMEPADS {
                break;
            }
            if !vdev.connected {
                continue;
            }
            if vdev.info.num_axes == 0 && vdev.info.num_sliders == 0 && vdev.info.num_buttons == 0 {
                continue;
            }
            self.enumerated.push(EnumeratedDevice {
                source: DeviceSource::Virtual(idx),
                info: vdev.info.clone(),
            });
        }

        #[cfg(not(target_os = "android"))]
        if !self.headless {
            self.ensure_gilrs();
            self.drain_gilrs_events();
            if let Some(g) = self.gilrs.as_ref() {
                // Collect and sort deterministically by GamepadId (never depend on HashMap order).
                let mut hw: Vec<(usize, GamepadId, JoyInfo)> = Vec::new();
                for (id, pad) in g.gamepads() {
                    if !pad.is_connected() {
                        continue;
                    }
                    let info = build_gilrs_joy_info(&pad);
                    if info.num_axes == 0 && info.num_sliders == 0 && info.num_buttons == 0 {
                        continue;
                    }
                    hw.push((usize::from(id), id, info));
                }
                hw.sort_by_key(|(ord, _, _)| *ord);
                for (_, id, info) in hw {
                    if self.enumerated.len() >= MAX_GAMEPADS {
                        break;
                    }
                    self.enumerated.push(EnumeratedDevice {
                        source: DeviceSource::Hardware(id),
                        info,
                    });
                }
            }
        }

        self.enumerated.len()
    }

    #[must_use]
    pub fn count(&self) -> usize {
        self.enumerated.len()
    }

    #[must_use]
    pub fn info(&self, index: usize) -> Option<&JoyInfo> {
        self.enumerated.get(index).map(|d| &d.info)
    }

    #[must_use]
    pub fn is_open(&self) -> bool {
        self.active_source.is_some()
    }

    /// Opens enumerated device `index` (auto-refreshing if the list is currently empty).
    pub fn open(&mut self, index: usize) -> bool {
        if self.enumerated.is_empty() {
            self.refresh();
        }
        let Some(src) = self.enumerated.get(index).map(|d| d.source) else {
            return false;
        };
        self.close();
        self.active_source = Some(src);
        true
    }

    /// Closes the active controller, stops and unpauses FFB, and resets deadzones to `0`.
    pub fn close(&mut self) {
        self.ffb_destroy_all(0);
        self.ffb = FfbMixer::new();
        #[cfg(not(target_os = "android"))]
        {
            self.active_ff_effect = None;
            self.last_hw_rumble = (0, 0);
        }
        self.active_source = None;
        self.deadzones = [0; 8];
    }

    pub fn set_deadzone(&mut self, axis: usize, deadzone_10000: i32) {
        if let Some(slot) = self.deadzones.get_mut(axis) {
            *slot = deadzone_10000.clamp(0, 9_500);
        }
    }

    pub fn set_auto_center(&mut self, enabled: bool) {
        self.auto_center = enabled;
    }

    #[must_use]
    pub const fn auto_center(&self) -> bool {
        self.auto_center
    }

    /// Auto-opens device `0` if none is open, then polls it (matches `Platform_PollGamepad`).
    pub fn poll_default(&mut self, now_ms: u64) -> Option<JoyState> {
        if self.active_source.is_none() && self.refresh() > 0 {
            self.open(0);
        }
        self.poll(now_ms)
    }

    /// Polls the currently open controller and synchronizes Force Feedback rumble.
    pub fn poll(&mut self, now_ms: u64) -> Option<JoyState> {
        let src = self.active_source?;
        let mut out = JoyState::default();

        match src {
            DeviceSource::Virtual(vidx) => {
                let Some(vdev) = self.virtual_devices.get(vidx) else {
                    self.close();
                    return None;
                };
                if !vdev.connected {
                    self.close();
                    return None;
                }
                let total_axes = ((vdev.info.num_axes + vdev.info.num_sliders) as usize).min(8);
                for a in 0..total_axes {
                    out.axis[a] = scale_axis_with_deadzone(
                        vdev.raw_axes[a],
                        self.deadzones[a],
                        vdev.is_trigger_axis[a],
                    );
                }
                let btns = (vdev.info.num_buttons as usize).min(32);
                for b in 0..btns {
                    if vdev.buttons[b] {
                        out.buttons[b] = 0x80;
                    }
                }
                let hats = (vdev.info.num_hats as usize).min(4);
                out.pov[..hats].copy_from_slice(&vdev.pov[..hats]);
                self.sync_rumble(now_ms);
                Some(out)
            }
            #[cfg(not(target_os = "android"))]
            DeviceSource::Hardware(gid) => {
                self.drain_gilrs_events();
                let Some(g) = self.gilrs.as_ref() else {
                    self.close();
                    return None;
                };
                let pad = g.gamepad(gid);
                if !pad.is_connected() {
                    self.close();
                    return None;
                }
                poll_gilrs_gamepad(&pad, &self.deadzones, &mut out);
                self.sync_rumble(now_ms);
                Some(out)
            }
        }
    }

    fn sync_rumble(&mut self, now_ms: u64) {
        let Some(src) = self.active_source else {
            return;
        };
        let (low, high) = self.ffb.compute_rumble(now_ms);

        match src {
            DeviceSource::Virtual(vidx) => {
                if let Some(vdev) = self.virtual_devices.get_mut(vidx) {
                    vdev.last_rumble = (low, high);
                    vdev.rumble_calls = vdev.rumble_calls.saturating_add(1);
                }
            }
            #[cfg(not(target_os = "android"))]
            DeviceSource::Hardware(gid) => {
                // shortcut: dual-motor rumble synthesis via gilrs::ff::Effect (Strong/Weak);
                // upgrade to direct Spring/Damper/Constant wheel axes when gilrs exposes native condition effects.
                if (low, high) == (0, 0) {
                    self.active_ff_effect = None;
                    self.last_hw_rumble = (0, 0);
                    return;
                }
                if (low, high) == self.last_hw_rumble && self.active_ff_effect.is_some() {
                    if let Some(eff) = self.active_ff_effect.as_ref() {
                        let _ = eff.play();
                    }
                    return;
                }
                let Some(g) = self.gilrs.as_mut() else {
                    return;
                };
                if !g.gamepad(gid).is_ff_supported() {
                    return;
                }
                let dur = Ticks::from_ms(250);
                let mut builder = EffectBuilder::new();
                if low > 0 {
                    builder.add_effect(BaseEffect {
                        kind: BaseEffectType::Strong { magnitude: low },
                        scheduling: Replay {
                            play_for: dur,
                            ..Default::default()
                        },
                        envelope: Default::default(),
                    });
                }
                if high > 0 {
                    builder.add_effect(BaseEffect {
                        kind: BaseEffectType::Weak { magnitude: high },
                        scheduling: Replay {
                            play_for: dur,
                            ..Default::default()
                        },
                        envelope: Default::default(),
                    });
                }
                builder.repeat(Repeat::For(dur));
                builder.gamepads(&[gid]);
                match builder.finish(g) {
                    Ok(eff) => {
                        let _ = eff.play();
                        self.active_ff_effect = Some(eff);
                        self.last_hw_rumble = (low, high);
                    }
                    Err(err) => {
                        log::debug!("openkor-app: gilrs FF rumble update failed: {err}");
                    }
                }
            }
        }
    }

    // --- FFB pass-through API (syncs active rumble immediately on mutation) ---

    pub fn ffb_create_effect(&mut self, kind: FfbType, param: i32) -> i32 {
        if self.active_source.is_none() {
            return 0;
        }
        self.ffb.create_effect(kind, param)
    }

    pub fn ffb_destroy_all(&mut self, now_ms: u64) {
        self.ffb.destroy_all();
        self.sync_rumble(now_ms);
    }

    pub fn ffb_stop_effect(&mut self, effect_id: i32, now_ms: u64) {
        self.ffb.stop_effect(effect_id);
        self.sync_rumble(now_ms);
    }

    pub fn ffb_status(&mut self, effect_id: i32, now_ms: u64) -> i32 {
        self.ffb.status(effect_id, now_ms)
    }

    pub fn ffb_set_gain(&mut self, effect_id: i32, gain_10000: i32, now_ms: u64) {
        self.ffb.set_gain(effect_id, gain_10000);
        self.sync_rumble(now_ms);
    }

    pub fn ffb_set_magnitude(&mut self, effect_id: i32, mag_10000: i32, now_ms: u64) {
        self.ffb.set_magnitude(effect_id, mag_10000);
        self.sync_rumble(now_ms);
    }

    pub fn ffb_set_periodic(
        &mut self,
        effect_id: i32,
        mag_10000: i32,
        offset_10000: i32,
        period_us: u32,
        now_ms: u64,
    ) {
        self.ffb
            .set_periodic(effect_id, mag_10000, offset_10000, period_us);
        self.sync_rumble(now_ms);
    }

    pub fn ffb_set_condition(
        &mut self,
        effect_id: i32,
        gain_10000: i32,
        coeff_10000: i32,
        now_ms: u64,
    ) {
        self.ffb.set_condition(effect_id, gain_10000, coeff_10000);
        self.sync_rumble(now_ms);
    }

    pub fn ffb_restart_periodic(
        &mut self,
        effect_id: i32,
        mag_10000: i32,
        period_us: u32,
        now_ms: u64,
    ) {
        self.ffb
            .restart_periodic(effect_id, mag_10000, period_us, now_ms);
        self.sync_rumble(now_ms);
    }

    pub fn ffb_send_command(&mut self, command: i32, now_ms: u64) -> i32 {
        let rc = self.ffb.send_command(command);
        self.sync_rumble(now_ms);
        rc
    }
}

#[cfg(not(target_os = "android"))]
fn build_gilrs_joy_info(pad: &gilrs::Gamepad<'_>) -> JoyInfo {
    let raw_name = pad.name();
    let is_mapped = pad.mapping_source() != MappingSource::None;
    let name = if raw_name.is_empty() {
        if is_mapped {
            "Gamepad".to_string()
        } else {
            "Controller".to_string()
        }
    } else {
        raw_name.to_string()
    };

    let lower = name.to_ascii_lowercase();
    let dev_type = if lower.contains("wheel")
        || lower.contains("g27")
        || lower.contains("g29")
        || lower.contains("g920")
        || lower.contains("t150")
        || lower.contains("t300")
    {
        DEVTYPE_WHEEL
    } else if is_mapped {
        DEVTYPE_GAMEPAD
    } else {
        DEVTYPE_JOYSTICK
    };

    if is_mapped {
        JoyInfo {
            name,
            dev_type,
            num_axes: 6,
            num_buttons: 11,
            num_hats: 1,
            num_sliders: 0,
            axis_mask: 0x3F,
            has_ffb: pad.is_ff_supported(),
        }
    } else {
        let axes = pad.state().axes().count().min(8) as i32;
        let btns = pad.state().buttons().count().min(32) as i32;
        let num_axes = axes.min(6);
        let num_sliders = (axes - 6).max(0);
        let axis_mask = if axes > 0 { (1u32 << axes) - 1 } else { 0 };
        JoyInfo {
            name,
            dev_type,
            num_axes,
            num_buttons: btns,
            num_hats: 0,
            num_sliders,
            axis_mask,
            has_ffb: pad.is_ff_supported(),
        }
    }
}

#[cfg(not(target_os = "android"))]
fn poll_gilrs_gamepad(pad: &gilrs::Gamepad<'_>, deadzones: &[i32; 8], out: &mut JoyState) {
    if pad.mapping_source() != MappingSource::None {
        // Note: gilrs Y-axes report Up = +1.0, Down = -1.0; negate to match DirectInput/SDL (-1000 = Up).
        out.axis[0] =
            scale_axis_with_deadzone(pad.value(GilrsAxis::LeftStickX), deadzones[0], false);
        out.axis[1] =
            scale_axis_with_deadzone(-pad.value(GilrsAxis::LeftStickY), deadzones[1], false);
        out.axis[2] =
            scale_axis_with_deadzone(pad.value(GilrsAxis::RightStickX), deadzones[2], false);
        out.axis[3] =
            scale_axis_with_deadzone(-pad.value(GilrsAxis::RightStickY), deadzones[3], false);

        // Only rescale fallback Z-axes when gilrs actually reported axis data (avoids 50%
        // phantom brake/throttle at startup when `button_data` is None and `value()` is 0.0).
        let lt = pad
            .button_data(GilrsButton::LeftTrigger2)
            .map(|b| b.value())
            .or_else(|| {
                pad.axis_data(GilrsAxis::LeftZ)
                    .map(|a| (a.value() + 1.0) * 0.5)
            })
            .unwrap_or(0.0);
        let rt = pad
            .button_data(GilrsButton::RightTrigger2)
            .map(|b| b.value())
            .or_else(|| {
                pad.axis_data(GilrsAxis::RightZ)
                    .map(|a| (a.value() + 1.0) * 0.5)
            })
            .unwrap_or(0.0);
        out.axis[4] = scale_axis_with_deadzone(lt, deadzones[4], true);
        out.axis[5] = scale_axis_with_deadzone(rt, deadzones[5], true);

        // Exact 11-button order matching `s_btnMap[]` in `platform_sdl.cpp:1625-1637`.
        const BTN_MAP: [GilrsButton; 11] = [
            GilrsButton::South,
            GilrsButton::East,
            GilrsButton::West,
            GilrsButton::North,
            GilrsButton::LeftTrigger,  // LB / L1
            GilrsButton::RightTrigger, // RB / R1
            GilrsButton::Select,
            GilrsButton::Start,
            GilrsButton::LeftThumb,
            GilrsButton::RightThumb,
            GilrsButton::Mode,
        ];
        for (i, &btn) in BTN_MAP.iter().enumerate() {
            if pad.is_pressed(btn) {
                out.buttons[i] = 0x80;
            }
        }

        let dpad_y = pad.value(GilrsAxis::DPadY);
        let dpad_x = pad.value(GilrsAxis::DPadX);
        let up = pad.is_pressed(GilrsButton::DPadUp) || dpad_y > 0.5;
        let down = pad.is_pressed(GilrsButton::DPadDown) || dpad_y < -0.5;
        let right = pad.is_pressed(GilrsButton::DPadRight) || dpad_x > 0.5;
        let left = pad.is_pressed(GilrsButton::DPadLeft) || dpad_x < -0.5;
        out.pov[0] = dpad_to_pov(up, right, down, left);
    } else {
        // Deterministic code-sorted fallback for unmapped wheels / flight sticks.
        let mut axes: Vec<(u32, f32)> = pad
            .state()
            .axes()
            .map(|(code, data)| (code.into_u32(), data.value()))
            .collect();
        axes.sort_by_key(|(c, _)| *c);
        for (i, (_, val)) in axes.into_iter().take(8).enumerate() {
            out.axis[i] = scale_axis_with_deadzone(val, deadzones[i], false);
        }

        let mut btns: Vec<(u32, bool)> = pad
            .state()
            .buttons()
            .map(|(code, data)| (code.into_u32(), data.is_pressed()))
            .collect();
        btns.sort_by_key(|(c, _)| *c);
        for (i, (_, pressed)) in btns.into_iter().take(32).enumerate() {
            if pressed {
                out.buttons[i] = 0x80;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_deadzone_and_dpad_pov_match_directinput_conventions() {
        // 20% deadzone (2000): inside deadzone -> 0; halfway outside (0.6) -> 500; full -> +/-1000
        assert_eq!(scale_axis_with_deadzone(0.19, 2000, false), 0);
        assert_eq!(scale_axis_with_deadzone(-0.20, 2000, false), 0);
        assert_eq!(scale_axis_with_deadzone(0.60, 2000, false), 500);
        assert_eq!(scale_axis_with_deadzone(-1.0, 2000, false), -1000);
        // Trigger [0.0..1.0]
        assert_eq!(scale_axis_with_deadzone(-0.5, 1000, true), 0);
        assert_eq!(scale_axis_with_deadzone(0.10, 1000, true), 0);
        assert_eq!(scale_axis_with_deadzone(0.55, 1000, true), 500);
        assert_eq!(scale_axis_with_deadzone(1.0, 1000, true), 1000);

        // 8-way POV + centered + opposing directions
        assert_eq!(dpad_to_pov(false, false, false, false), POV_CENTERED);
        assert_eq!(dpad_to_pov(true, false, false, false), 0);
        assert_eq!(dpad_to_pov(true, true, false, false), 4_500);
        assert_eq!(dpad_to_pov(false, true, false, false), 9_000);
        assert_eq!(dpad_to_pov(false, true, true, false), 13_500);
        assert_eq!(dpad_to_pov(false, false, true, false), 18_000);
        assert_eq!(dpad_to_pov(false, false, true, true), 22_500);
        assert_eq!(dpad_to_pov(false, false, false, true), 27_000);
        assert_eq!(dpad_to_pov(true, false, false, true), 31_500);
        assert_eq!(dpad_to_pov(true, false, true, false), POV_CENTERED);
        assert_eq!(dpad_to_pov(false, true, false, true), POV_CENTERED);
    }

    #[test]
    fn ffb_mixer_preserves_slots_on_reset_clamps_oneshot_and_mixes_rumble() {
        let mut mixer = FfbMixer::new();
        // Constant initializes gain from abs(param)
        let c_id = mixer.create_effect(FfbType::Constant, -5000);
        assert_eq!(c_id, 1);
        mixer.set_magnitude(c_id, 10_000);
        assert_eq!(mixer.status(c_id, 100), 1);
        // gain=0.5, mag=1.0 -> amp=0.5 -> low=0.425*65535=27852, high=0.175*65535=11468
        let (low, high) = mixer.compute_rumble(100);
        assert!((27_850..=27_855).contains(&low), "low={low}");
        assert!((11_465..=11_470).contains(&high), "high={high}");

        // Periodic timed one-shot clamps duration to 60..=1500 ms
        let p_id = mixer.create_effect(FfbType::Periodic, 0);
        assert_eq!(p_id, 2);
        mixer.restart_periodic(p_id, 8_000, 10_000, 1_000); // 10ms -> clamped to 60ms (ends at 1060)
        assert_eq!(mixer.status(p_id, 1_059), 1);
        assert_eq!(mixer.status(p_id, 1_060), 0);

        // High-cap 5000ms -> clamped to 1500ms (ends at 3500)
        mixer.restart_periodic(p_id, 10_000, 5_000_000, 2_000);
        assert_eq!(mixer.status(p_id, 3_499), 1);
        assert_eq!(mixer.status(p_id, 3_500), 0);

        // PAUSE zeroes output without deleting slots; CONTINUE resumes
        mixer.send_command(FfbCommand::PAUSE);
        assert_eq!(mixer.compute_rumble(2_100), (0, 0));
        assert_eq!(mixer.status(c_id, 2_100), 0);
        mixer.send_command(FfbCommand::CONTINUE);
        assert_eq!(mixer.status(c_id, 2_100), 1);

        // RESET/STOP_ALL stops running slots while KEEPING slots allocated (in_use)
        mixer.send_command(FfbCommand::RESET | FfbCommand::STOP_ALL);
        assert_eq!(mixer.status(c_id, 2_100), 0);
        assert_eq!(mixer.compute_rumble(2_100), (0, 0));
        // Next created effect gets slot 3 (proving slots 1 & 2 stayed allocated!)
        assert_eq!(mixer.create_effect(FfbType::Damper, 1000), 3);
        // Existing slot 1 can be restarted directly without re-creating
        mixer.set_magnitude(c_id, 8_000);
        assert_eq!(mixer.status(c_id, 2_200), 1);

        // destroy_all frees all slots -> next create returns 1; verify 16-slot exhaustion and bad IDs
        mixer.destroy_all();
        for expected in 1..=(MAX_FFB_EFFECTS as i32) {
            assert_eq!(mixer.create_effect(FfbType::Constant, 10_000), expected);
        }
        assert_eq!(
            mixer.create_effect(FfbType::Constant, 10_000),
            0,
            "17th FFB slot must fail"
        );
        assert_eq!(mixer.status(0, 0), 0);
        assert_eq!(mixer.status(-1, 0), 0);
        assert_eq!(mixer.status(i32::MIN, 0), 0);
        assert_eq!(mixer.status(99, 0), 0);
        mixer.stop_effect(i32::MIN);
        mixer.set_gain(i32::MIN, 5000);
    }

    #[test]
    fn headless_gamepad_manager_works_with_virtual_steering_wheel() {
        let mut mgr = GamepadManager::new(true);
        assert_eq!(mgr.refresh(), 0);
        assert_eq!(mgr.ffb_create_effect(FfbType::Constant, 5000), 0);

        let vidx = mgr.attach_virtual(VirtualGamepad::steering_wheel("Test Wheel", 4, 8, 1, true));
        // poll_default auto-refreshes and opens device 0
        assert!(mgr.poll_default(400).is_some());
        assert!(mgr.is_open());
        assert_eq!(mgr.info(0).unwrap().dev_type, DEVTYPE_WHEEL);
        mgr.set_deadzone(0, 2000);

        {
            let v = mgr.virtual_mut(vidx).unwrap();
            v.raw_axes[0] = -0.60; // 20% dz -> -500
            v.raw_axes[1] = 1.0;
            v.buttons[2] = true;
            v.pov[0] = 9_000;
        }
        let st = mgr.poll(500).unwrap();
        assert_eq!(st.axis[0], -500);
        assert_eq!(st.axis[1], 1000);
        assert_eq!(st.buttons[2], 0x80);
        assert_eq!(st.pov[0], 9_000);

        let eff = mgr.ffb_create_effect(FfbType::Constant, 10_000);
        assert_eq!(eff, 1);
        mgr.ffb_set_magnitude(eff, 10_000, 510);
        let v = mgr.virtual_ref(vidx).unwrap();
        assert!(v.last_rumble.0 > 50_000 && v.rumble_calls >= 1);

        // Pausing FFB then disconnecting + reopening must unpause FFB on the next session
        mgr.ffb_send_command(FfbCommand::PAUSE, 515);
        assert_eq!(mgr.ffb_status(eff, 515), 0);
        mgr.virtual_mut(vidx).unwrap().connected = false;
        assert!(mgr.poll(520).is_none());
        assert!(!mgr.is_open());

        mgr.virtual_mut(vidx).unwrap().connected = true;
        assert_eq!(mgr.refresh(), 1);
        assert!(mgr.open(0));
        let eff2 = mgr.ffb_create_effect(FfbType::Constant, 10_000);
        assert_eq!(eff2, 1);
        mgr.ffb_set_magnitude(eff2, 10_000, 600);
        assert_eq!(
            mgr.ffb_status(eff2, 600),
            1,
            "close() must clear FFB pause state"
        );
    }
}
