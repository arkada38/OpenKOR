//! Interactive `F7` Photo Mode (`Deviation DEV-044`): strictly presentation-only free camera
//! with roll, FOV zoom, rule-of-thirds composition grid, temporary time-of-day/weather preview,
//! and native 100%-resolution PNG screenshot capture (`screenshots/ddphotoNNNN.png`).
//!
//! Zero simulation or save-file impact: entering Photo Mode pauses single-player simulation
//! cleanly (camera-only in multiplayer) and all environment overrides are evaluated on a cloned
//! `WeatherRuntime` without mutating simulation state.

use std::collections::BTreeSet;

use openkor_math::{Mat3x4, Vec3};
use openkor_ui::PhotoModeOverlay;

use crate::event::KeyCode;

use super::config::FreeCamState;

/// Default Photo Mode perspective `xpyramid` (`~55°` balanced framing).
pub const PHOTO_DEFAULT_FOV_XPYRAMID: f32 = 1.80;
/// Minimum telephoto Photo Mode `xpyramid`.
pub const PHOTO_MIN_FOV_XPYRAMID: f32 = 0.85;
/// Maximum wide-angle Photo Mode `xpyramid`.
pub const PHOTO_MAX_FOV_XPYRAMID: f32 = 2.40;
/// Maximum camera roll angle (`±45°`).
pub const PHOTO_MAX_ROLL_RAD: f32 = core::f32::consts::FRAC_PI_4;

/// Presentation-only environment override (never mutates simulation weather/clock).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PresentationEnvOverride {
    pub hour: Option<f64>,
    pub weather_level: Option<f32>,
}

/// Multi-frame native-resolution screenshot capture state machine for Photo Mode.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum PhotoCapturePhase {
    #[default]
    Idle,
    /// Armed: next `render()` switches temporarily to `100%` native render scale (if lower/Auto),
    /// hides Photo Mode UI & composition grid, captures `screenshots/ddphotoNNNN.png`, and transitions
    /// to `RestoreScale` for the following frame.
    ArmedNative,
    /// Next `render()` restores the user's original `(auto_render_scale, explicit_scale)` cleanly.
    RestoreScale { auto_scale: bool, scale: f32 },
}

/// Self-contained `F7` Photo Mode state owned by `LiveGameSession`.
#[derive(Debug, Clone)]
pub struct PhotoModeState {
    pub active: bool,
    pub cam: FreeCamState,
    pub show_ui: bool,
    pub show_grid: bool,
    pub saved_paused: bool,
    pub override_hour: Option<f64>,
    pub override_weather: Option<f32>,
    pub base_hour: f64,
    pub base_weather: f32,
    pub capture_phase: PhotoCapturePhase,
    pub last_saved_banner: Option<(String, f32)>,
}

impl Default for PhotoModeState {
    fn default() -> Self {
        Self {
            active: false,
            cam: FreeCamState {
                speed: 25.0,
                fov_xpyramid: Some(PHOTO_DEFAULT_FOV_XPYRAMID),
                ..FreeCamState::default()
            },
            show_ui: true,
            show_grid: false,
            saved_paused: false,
            override_hour: None,
            override_weather: None,
            base_hour: 12.0,
            base_weather: 0.0,
            capture_phase: PhotoCapturePhase::Idle,
            last_saved_banner: None,
        }
    }
}

impl PhotoModeState {
    /// Enters Photo Mode from the active world camera matrix and live environment snapshot.
    pub fn enter(
        &mut self,
        cam_world: &Mat3x4,
        current_hour: f64,
        current_weather: f32,
        was_paused: bool,
    ) {
        self.active = true;
        self.cam.active = true;
        self.cam.sync_from_camera_world(cam_world);
        self.cam.speed = 25.0;
        self.cam.roll = 0.0;
        self.cam.fov_xpyramid = Some(PHOTO_DEFAULT_FOV_XPYRAMID);
        self.show_ui = true;
        self.show_grid = false;
        self.saved_paused = was_paused;
        self.base_hour = current_hour.rem_euclid(24.0);
        self.base_weather = current_weather.clamp(0.0, 1.0);
        self.override_hour = None;
        self.override_weather = None;
        self.capture_phase = PhotoCapturePhase::Idle;
        self.last_saved_banner = None;
    }

    /// Exits Photo Mode and returns the original `saved_paused` flag for restoration.
    pub fn exit(&mut self) -> bool {
        let restore_paused = self.saved_paused;
        self.active = false;
        self.cam.active = false;
        self.cam.roll = 0.0;
        self.cam.fov_xpyramid = None;
        self.override_hour = None;
        self.override_weather = None;
        self.last_saved_banner = None;
        restore_paused
    }

    /// Active presentation-only environment override (empty if user hasn't tweaked time/weather).
    #[must_use]
    pub fn env_override(&self) -> Option<PresentationEnvOverride> {
        if !self.active || (self.override_hour.is_none() && self.override_weather.is_none()) {
            return None;
        }
        Some(PresentationEnvOverride {
            hour: self.override_hour,
            weather_level: self.override_weather,
        })
    }

    /// Active displayed hour (`override` or live base hour).
    #[inline]
    #[must_use]
    pub fn effective_hour(&self) -> f64 {
        self.override_hour.unwrap_or(self.base_hour)
    }

    /// Active displayed weather intensity `[0..1]`.
    #[inline]
    #[must_use]
    pub fn effective_weather(&self) -> f32 {
        self.override_weather.unwrap_or(self.base_weather)
    }

    /// Active FOV `xpyramid`.
    #[inline]
    #[must_use]
    pub fn effective_fov_xpyramid(&self) -> f32 {
        self.cam
            .fov_xpyramid
            .unwrap_or(PHOTO_DEFAULT_FOV_XPYRAMID)
            .clamp(PHOTO_MIN_FOV_XPYRAMID, PHOTO_MAX_FOV_XPYRAMID)
    }

    /// Adjusts Photo Mode FOV (`xpyramid`) by `delta`.
    pub fn adjust_fov(&mut self, delta: f32) {
        if !delta.is_finite() {
            return;
        }
        let next = (self.effective_fov_xpyramid() + delta)
            .clamp(PHOTO_MIN_FOV_XPYRAMID, PHOTO_MAX_FOV_XPYRAMID);
        self.cam.fov_xpyramid = Some(next);
    }

    /// Adjusts Photo Mode time-of-day preview by `delta_hours` (wrapping `0..24`).
    pub fn adjust_hour(&mut self, delta_hours: f64) {
        if !delta_hours.is_finite() {
            return;
        }
        let next = (self.effective_hour() + delta_hours).rem_euclid(24.0);
        self.override_hour = Some(next);
    }

    /// Adjusts Photo Mode weather/rain preview by `delta_level` (`0..1`).
    pub fn adjust_weather(&mut self, delta_level: f32) {
        if !delta_level.is_finite() {
            return;
        }
        let next = (self.effective_weather() + delta_level).clamp(0.0, 1.0);
        self.override_weather = Some(next);
    }

    /// Resets only camera roll and FOV back to defaults (preserving time/weather overrides).
    pub fn reset_camera_lens(&mut self) {
        self.cam.roll = 0.0;
        self.cam.fov_xpyramid = Some(PHOTO_DEFAULT_FOV_XPYRAMID);
    }

    /// Resets roll, FOV, and temporary time/weather overrides back to defaults.
    pub fn reset_camera_and_env(&mut self) {
        self.reset_camera_lens();
        self.override_hour = None;
        self.override_weather = None;
    }

    /// Applies mouse or 1-finger touch drag `(dx, dy)` to rotate the Photo Mode camera.
    pub fn apply_mouse_drag(&mut self, dx: f32, dy: f32) {
        if !self.active || !dx.is_finite() || !dy.is_finite() {
            return;
        }
        self.cam.yaw -= dx * 0.004;
        self.cam.pitch = (self.cam.pitch - dy * 0.004).clamp(-1.45, 1.45);
    }

    /// Applies 2-finger touch pan `(dx, dy)` in pixels to translate the Photo Mode camera smoothly
    /// across its local right/up plane without requiring a keyboard.
    pub fn apply_touch_pan(&mut self, dx: f32, dy: f32) {
        if !self.active || !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let rot = Mat3x4::rotation_x(self.cam.pitch).mul_mat(&Mat3x4::rotation_z(self.cam.yaw));
        let right = Vec3::new(rot.m[0], rot.m[1], rot.m[2]);
        let up = Vec3::new(rot.m[6], rot.m[7], rot.m[8]);
        let scale = (self.cam.speed.clamp(3.0, 250.0) * 0.003).clamp(0.02, 0.5);
        self.cam.pos += right * (-dx * scale) + up * (dy * scale);
    }

    /// Handles discrete keypresses inside Photo Mode. Returns `true` if the key requested exit.
    pub fn handle_key_press(&mut self, code: KeyCode) -> bool {
        match code {
            KeyCode::F7 | KeyCode::Escape => return true,
            KeyCode::H => self.show_ui = !self.show_ui,
            KeyCode::G => self.show_grid = !self.show_grid,
            KeyCode::R => self.reset_camera_and_env(),
            KeyCode::Comma => self.adjust_hour(-0.5),
            KeyCode::Period => self.adjust_hour(0.5),
            KeyCode::Minus => self.adjust_weather(-0.1),
            KeyCode::Equal => self.adjust_weather(0.1),
            KeyCode::BracketLeft | KeyCode::Home => self.adjust_fov(-0.10),
            KeyCode::BracketRight | KeyCode::End => self.adjust_fov(0.10),
            KeyCode::F6 | KeyCode::Enter | KeyCode::P
                if self.capture_phase == PhotoCapturePhase::Idle =>
            {
                self.capture_phase = PhotoCapturePhase::ArmedNative;
            }
            _ => {}
        }
        false
    }

    /// Steps Photo Mode camera movement, roll (`Q`/`E`), and toast timer at real wall-clock `dt`.
    pub fn step(&mut self, dt_secs: f32, held_keys: &BTreeSet<u32>) {
        if !self.active || !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }
        let dt = dt_secs.min(0.1);
        if let Some((_, ttl)) = self.last_saved_banner.as_mut() {
            *ttl -= dt;
            if *ttl <= 0.0 {
                self.last_saved_banner = None;
            }
        }
        let held = |c: KeyCode| held_keys.contains(&(c as u32));
        let base = self.cam.speed.clamp(3.0, 250.0);
        let speed = if held(KeyCode::LShift) || held(KeyCode::RShift) {
            (base * 3.0).min(250.0)
        } else if held(KeyCode::LAlt) || held(KeyCode::RAlt) {
            (base * 0.25).max(3.0)
        } else {
            base
        };
        let rot = Mat3x4::rotation_x(self.cam.pitch).mul_mat(&Mat3x4::rotation_z(self.cam.yaw));
        let right = Vec3::new(rot.m[0], rot.m[1], rot.m[2]);
        let fwd = Vec3::new(rot.m[3], rot.m[4], rot.m[5]);
        let mut delta = Vec3::ZERO;
        if held(KeyCode::W) || held(KeyCode::ArrowUp) {
            delta += fwd;
        }
        if held(KeyCode::S) || held(KeyCode::ArrowDown) {
            delta -= fwd;
        }
        if held(KeyCode::D) || held(KeyCode::ArrowRight) {
            delta += right;
        }
        if held(KeyCode::A) || held(KeyCode::ArrowLeft) {
            delta -= right;
        }
        if held(KeyCode::Space) {
            delta.z += 1.0;
        }
        if held(KeyCode::C) || held(KeyCode::LCtrl) {
            delta.z -= 1.0;
        }
        let len = delta.length() as f32;
        if len > 1e-4 {
            self.cam.pos += delta * (speed * dt / len);
        }
        // Smooth camera roll via `Q` / `E`.
        let roll_rate = 0.85 * dt;
        if held(KeyCode::Q) {
            self.cam.roll =
                (self.cam.roll - roll_rate).clamp(-PHOTO_MAX_ROLL_RAD, PHOTO_MAX_ROLL_RAD);
        }
        if held(KeyCode::E) {
            self.cam.roll =
                (self.cam.roll + roll_rate).clamp(-PHOTO_MAX_ROLL_RAD, PHOTO_MAX_ROLL_RAD);
        }
    }

    /// Builds a read-only overlay snapshot for `openkor-ui` (`None` while hidden or capturing).
    #[must_use]
    pub fn build_overlay(&self) -> Option<PhotoModeOverlay> {
        if !self.active || self.capture_phase == PhotoCapturePhase::ArmedNative {
            return None;
        }
        Some(PhotoModeOverlay {
            show_ui: self.show_ui,
            show_grid: self.show_grid,
            fov_xpyramid: self.effective_fov_xpyramid(),
            roll_deg: self.cam.roll.to_degrees(),
            hour: self.effective_hour() as f32,
            weather_pct: (self.effective_weather() * 100.0).round() as u32,
            saved_notice: self.last_saved_banner.as_ref().map(|(s, _)| s.clone()),
        })
    }
}
