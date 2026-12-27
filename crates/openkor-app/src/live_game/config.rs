use openkor_formats::cfbf::OpenMode;
use openkor_formats::cp1251::encode_cp1251;
use openkor_formats::ini::{IniDocument, mutate_raw_ini};
use openkor_formats::wire::truck::SaveThumbHdr100;
use openkor_math::{Mat3x4, Vec3};
use openkor_net::session::DEFAULT_SEND_RATE_HZ;
use openkor_net::transport::DEFAULT_PORT;
use openkor_render::MarineRenderer;
use openkor_scene::ClusterId;
use openkor_ui::UiOptions;
use openkor_vfs::Vfs;
use openkor_world::native_host::NativeWorldHost;
use openkor_world::pl1_save::{Pl1Profile, THUMB_HEIGHT, THUMB_WIDTH};
use std::collections::BTreeMap;
use std::sync::Arc;

use super::{FIXED_SIM_DT_SECS, MAX_STEP_DT_SECS};

/// Resolved presentation pacing settings shared between `LiveGameSession`, `dev_menu` Tab 5,
/// and the desktop `openkor` window/pacer loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresentationPacing {
    pub vsync: bool,
    pub max_fps: u32,
    pub render_interpolation: bool,
}

impl Default for PresentationPacing {
    fn default() -> Self {
        Self {
            vsync: true,
            max_fps: 0,
            render_interpolation: true,
        }
    }
}

/// Configuration for initializing a [`super::LiveGameSession`].
#[derive(Debug, Clone)]
pub struct LiveGameConfig {
    pub driver_name: String,
    pub profile_path: Option<String>,
    pub save_name: Option<String>,
    pub quicksave_profile: String,
    pub quicksave_name: String,
    pub fixed_dt_secs: f64,
    pub max_frame_dt_secs: f64,
    pub silent_audio: bool,
    pub music_enabled: bool,
    pub show_mirror: bool,
    pub start_chase_camera: bool,
    pub start_in_menu: bool,
    /// Optional tri-state CLI override for swapchain VSync (`None` honors `openkor.ini`).
    pub vsync_override: Option<bool>,
    /// Optional tri-state CLI override for FPS cap `0..=1000` (`None` honors `openkor.ini`).
    pub max_fps_override: Option<u32>,
    /// Optional tri-state CLI override for render interpolation (`None` honors `openkor.ini`).
    pub render_interpolation_override: Option<bool>,
    /// Strict 1:1 60 Hz lockstep mode (`max_fps = 60`, `render_interpolation = false`, `alpha = 1.0`).
    pub lockstep_60hz: bool,
    /// Optional tri-state CLI override for scene MSAA (`1`, `2`, or `4`; `None` honors `openkor.ini`).
    pub msaa_samples_override: Option<u32>,
    /// Optional tri-state CLI override for decoupled 3D render scale (`0.50..=1.50`; `None` honors `openkor.ini`).
    pub render_scale_override: Option<f32>,
    /// Optional tri-state CLI override for "No LOD" mode (`None` honors `openkor.ini`).
    pub no_lod_override: Option<bool>,
    /// Optional tri-state CLI override for CSM shadow quality (`--shadows`; `None` honors `openkor.ini`).
    pub shadows_override: Option<openkor_ui::ShadowQuality>,
    /// Optional tri-state CLI override for reflection quality (`--reflections`; `None` honors `openkor.ini`).
    pub reflections_override: Option<openkor_ui::ReflectionQuality>,
    /// Optional tri-state CLI override for HDR Bloom (`--bloom`; `None` honors `openkor.ini`).
    pub bloom_override: Option<bool>,
    /// Optional tri-state CLI override for Desktop GTAO (`--ao`; `None` honors `openkor.ini`).
    pub ao_override: Option<bool>,
    /// Optional tri-state CLI override for 3D-only FXAA (`--fxaa`; `None` honors `openkor.ini`).
    pub fxaa_override: Option<bool>,
    /// Optional tri-state CLI override for DEV-052 surgical collision patches (`--collision-patches`; `None` honors `openkor.ini`).
    // Deviation DEV-052: CLI override for patched vs exact retail collisions.
    pub collision_patches_override: Option<bool>,
    /// Enables retail `.avi` / `.bne` movie playback (intro, demo, in-game, end-game).
    pub enable_movies: bool,
    /// Enables spawning the out-of-process `openkor-steam-bridge` helper (`DEV-056`, desktop interactive only).
    pub enable_steam_bridge: bool,
    /// Optional retail game directory passed to `openkor-steam-bridge` (`--game-dir`) for library lookup.
    pub steam_game_dir: Option<std::path::PathBuf>,
    /// UDP game port for King Enhanced-compatible multiplayer (`--mp-port`, default `27877`).
    pub mp_port: u16,
    /// Network world-state send cadence in Hz (`--mp-send-rate`, default `30`, `0` = every sim tick).
    pub mp_send_rate_hz: u32,
}

impl Default for LiveGameConfig {
    fn default() -> Self {
        Self {
            driver_name: "Driver".to_owned(),
            profile_path: None,
            save_name: None,
            quicksave_profile: "Driver.pl1".to_owned(),
            // Empty resolves from retail `mess.txt[103]` (`"Б.СОХР"` / `"QSAVE"`) on open.
            quicksave_name: String::new(),
            fixed_dt_secs: FIXED_SIM_DT_SECS,
            max_frame_dt_secs: MAX_STEP_DT_SECS,
            silent_audio: false,
            music_enabled: true,
            show_mirror: true,
            start_chase_camera: false,
            start_in_menu: false,
            vsync_override: None,
            max_fps_override: None,
            render_interpolation_override: None,
            lockstep_60hz: false,
            msaa_samples_override: None,
            render_scale_override: None,
            no_lod_override: None,
            shadows_override: None,
            reflections_override: None,
            bloom_override: None,
            ao_override: None,
            fxaa_override: None,
            collision_patches_override: None,
            enable_movies: true,
            enable_steam_bridge: false,
            steam_game_dir: None,
            mp_port: DEFAULT_PORT,
            mp_send_rate_hz: DEFAULT_SEND_RATE_HZ,
        }
    }
}

/// Optional diagnostic Free Cam / Photo Mode / Cutscene override that inspects the live world
/// without mutating `NativeWorldHost` camera or vehicle simulation state.
#[derive(Debug, Clone, Copy)]
pub struct FreeCamState {
    pub active: bool,
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    /// Optional roll angle in radians around the camera forward axis (Photo Mode `Q`/`E`).
    pub roll: f32,
    pub speed: f32,
    /// Optional perspective `xpyramid` override (`Some(0.85..=2.4)` in Photo Mode / cutscenes).
    pub fov_xpyramid: Option<f32>,
}

impl Default for FreeCamState {
    fn default() -> Self {
        Self {
            active: false,
            pos: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            speed: 40.0,
            fov_xpyramid: None,
        }
    }
}

impl FreeCamState {
    /// Initializes Free Cam pose from a retail Z-up camera-to-world matrix (`cam_mat_1424`).
    pub fn sync_from_camera_world(&mut self, cam_world: &Mat3x4) {
        self.pos = Vec3::new(cam_world.m[9], cam_world.m[10], cam_world.m[11]);
        let fwd = Vec3::new(cam_world.m[3], cam_world.m[4], cam_world.m[5]);
        self.yaw = extract_camera_yaw(fwd);
        let horiz = (f64::from(fwd.x).hypot(f64::from(fwd.y))) as f32;
        self.pitch = fwd.z.atan2(horiz.max(1e-4)).clamp(-1.45, 1.45);
        self.roll = 0.0;
    }

    /// Points the camera from `pos` toward `target` with zero roll.
    pub fn look_at(&mut self, pos: Vec3, target: Vec3) {
        self.pos = pos;
        let d = target - pos;
        let horiz = (f64::from(d.x).hypot(f64::from(d.y))) as f32;
        if horiz > 1e-4 || d.z.abs() > 1e-4 {
            self.yaw = extract_camera_yaw(d);
            self.pitch = d.z.atan2(horiz.max(1e-4)).clamp(-1.45, 1.45);
        }
        self.roll = 0.0;
    }

    #[must_use]
    pub fn view_matrix(&self) -> Mat3x4 {
        let mut vm = Mat3x4::translation(-self.pos)
            .mul_mat(&Mat3x4::rotation_z(-self.yaw))
            .mul_mat(&Mat3x4::rotation_x(-self.pitch));
        if self.roll.abs() > 1e-5 {
            vm = vm.mul_mat(&Mat3x4::rotation_y(-self.roll));
        }
        vm
    }
}

/// Wraps an angle in radians cleanly into `[-pi, pi]` (for 360° modular 3D cabins).
#[inline]
#[must_use]
pub fn wrap_angle_pi(mut rad: f32) -> f32 {
    if !rad.is_finite() {
        return 0.0;
    }
    let tau = core::f32::consts::TAU;
    rad = (rad + core::f32::consts::PI).rem_euclid(tau) - core::f32::consts::PI;
    rad
}

/// Optional camera look limits & driver eye offset supplied by an active 3D `.glb` cabin manifest
/// (`[CAMERA]`, Deviation DEV-047).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CabLookLimits {
    pub max_yaw_rad: f32,
    pub max_pitch_up_rad: f32,
    pub max_pitch_down_rad: f32,
    pub wrap_yaw: bool,
    pub eye_offset: Vec3,
}

/// Strictly presentation-only driving feel & camera state (`openkor.ini` `[CAMERA]`, Deviation DEV-043).
///
/// Stepped solely inside `step_sim` at real render `dt` and read immutably during `render()`.
/// Never mutates simulation, vehicle physics, `.pl1`, `.tr`, `TRUCK.INI`, or Oracle v2 state.
#[derive(Debug, Clone, Copy)]
pub struct CameraFeelState {
    pub steering_wheel_deg: u32,
    pub mouse_look_enabled: bool,
    pub mouse_look_sensitivity: f32,
    pub look_to_apex: bool,
    pub cab_inertia_scale: f32,

    pub steer_visual: f32,
    pub cab_mouse_yaw: f32,
    pub cab_mouse_pitch: f32,
    pub cab_apex_yaw: f32,
    pub cab_mouse_idle_secs: f32,
    pub chase_orbit_yaw: f32,
    pub chase_orbit_pitch: f32,
    pub chase_zoom_delta: f32,
    pub chase_mouse_idle_secs: f32,
    pub inertia_prev_vel: Option<Vec3>,
    pub inertia_offset_local: Vec3,
    pub inertia_pitch_rad: f32,
    pub inertia_roll_rad: f32,
    /// Active cab projection `xpyramid` (`1.0..=2.4`) used to clamp in-cab look within modeled interior bounds.
    pub cab_xpyr: f32,
    /// Active viewport aspect ratio (`width / height`) used to tighten in-cab look on widescreens.
    pub viewport_aspect: f32,
    /// Active 3D `.glb` cabin look limits & eye offset (`None` for retail `CABINES.B3D`).
    pub custom_cab_limits: Option<CabLookLimits>,
    /// Deviation DEV-050: per-cabin measured retail cylinder wall coverage `(left_rad, right_rad)`
    /// minus safety margin (`None` falls back to conservative `88°/96°`).
    pub retail_cab_walls_rad: Option<(f32, f32)>,
    /// Deviation DEV-050: clamp discrete + combined retail cylinder look yaw on Hor+ widescreen
    /// (`aspect > 1.34`, disabled in `Classic` and on 360° `.glb` cabins).
    pub clamp_retail_widescreen_yaw: bool,
    /// Target offset (m, cab-eye relative) from active `Cam_*` interior camera preset.
    pub target_cab_preset_offset: Vec3,
    /// Target yaw (rad) from active `Cam_*` interior camera preset.
    pub target_cab_preset_yaw: f32,
    /// Target pitch (rad) from active `Cam_*` interior camera preset.
    pub target_cab_preset_pitch: f32,
    /// Smoothly damped current `Cam_*` interior preset eye offset.
    pub cur_cab_preset_offset: Vec3,
    /// Smoothly damped current `Cam_*` interior preset yaw (rad).
    pub cur_cab_preset_yaw: f32,
    /// Smoothly damped current `Cam_*` interior preset pitch (rad).
    pub cur_cab_preset_pitch: f32,
}

impl Default for CameraFeelState {
    fn default() -> Self {
        Self {
            steering_wheel_deg: openkor_ui::STEERING_WHEEL_DEG_DEFAULT,
            mouse_look_enabled: true,
            mouse_look_sensitivity: 1.0,
            look_to_apex: false,
            cab_inertia_scale: (openkor_ui::CAB_INERTIA_PCT_DEFAULT as f32) / 100.0,
            steer_visual: 0.0,
            cab_mouse_yaw: 0.0,
            cab_mouse_pitch: 0.0,
            cab_apex_yaw: 0.0,
            cab_mouse_idle_secs: 0.0,
            chase_orbit_yaw: 0.0,
            chase_orbit_pitch: 0.0,
            chase_zoom_delta: 0.0,
            chase_mouse_idle_secs: 0.0,
            inertia_prev_vel: None,
            inertia_offset_local: Vec3::ZERO,
            inertia_pitch_rad: 0.0,
            inertia_roll_rad: 0.0,
            cab_xpyr: 1.6,
            viewport_aspect: 4.0 / 3.0,
            custom_cab_limits: None,
            retail_cab_walls_rad: None,
            clamp_retail_widescreen_yaw: false,
            target_cab_preset_offset: Vec3::ZERO,
            target_cab_preset_yaw: 0.0,
            target_cab_preset_pitch: 0.0,
            cur_cab_preset_offset: Vec3::ZERO,
            cur_cab_preset_yaw: 0.0,
            cur_cab_preset_pitch: 0.0,
        }
    }
}

/// Computes FOV- and aspect-aware safe in-cab look limits `(min_yaw, max_yaw, min_pitch, max_pitch)`
/// in radians (`+yaw` = left, `-yaw` = right, `+pitch` = up, `-pitch` = down) for explicit
/// cylinder wall angles `(left_wall_rad, right_wall_rad)` (`DEV-050`) so the outer edges of the
/// Hor+ widescreen frustum stay inside the modeled `CABINES.B3D` interior walls/dash/roof without
/// exposing empty void behind the open back of the cylinder.
#[must_use]
pub fn cab_safe_look_bounds_for_walls(
    xpyramid: f32,
    aspect: f32,
    left_wall_rad: f32,
    right_wall_rad: f32,
) -> (f32, f32, f32, f32) {
    let xpyr = if xpyramid.is_finite() {
        xpyramid.clamp(1.0, 2.4)
    } else {
        1.6
    };
    let asp = if aspect.is_finite() {
        aspect.clamp(1.0, 3.5)
    } else {
        4.0 / 3.0
    };
    let widescreen_scale = if asp > 1.34 { asp / (4.0 / 3.0) } else { 1.0 };
    let half_hfov = (xpyr * 0.5 * widescreen_scale).atan();
    let half_vfov = (xpyr * 0.375).atan();

    const CAB_FLOOR_RAD: f32 = 33.5_f32.to_radians();
    const CAB_ROOF_RAD: f32 = 45.0_f32.to_radians();

    let lw = if left_wall_rad.is_finite() {
        left_wall_rad.clamp(80.0_f32.to_radians(), 150.0_f32.to_radians())
    } else {
        88.0_f32.to_radians()
    };
    let rw = if right_wall_rad.is_finite() {
        right_wall_rad.clamp(80.0_f32.to_radians(), 150.0_f32.to_radians())
    } else {
        96.0_f32.to_radians()
    };

    let max_left_yaw = (lw - half_hfov).clamp(0.14, core::f32::consts::FRAC_PI_2);
    let max_right_yaw = (rw - half_hfov).clamp(0.18, core::f32::consts::FRAC_PI_2);
    let max_down_pitch = (CAB_FLOOR_RAD - half_vfov).clamp(0.0, 0.20);
    let max_up_pitch = (CAB_ROOF_RAD - half_vfov).clamp(0.05, 0.34);

    (-max_right_yaw, max_left_yaw, -max_down_pitch, max_up_pitch)
}

/// Computes FOV- and aspect-aware safe in-cab look limits `(min_yaw, max_yaw, min_pitch, max_pitch)`
/// in radians (`+yaw` = left, `-yaw` = right, `+pitch` = up, `-pitch` = down) using conservative
/// default retail cylinder wall angles (`88°` left, `96°` right).
#[must_use]
pub fn cab_safe_look_bounds(xpyramid: f32, aspect: f32) -> (f32, f32, f32, f32) {
    cab_safe_look_bounds_for_walls(
        xpyramid,
        aspect,
        88.0_f32.to_radians(),
        96.0_f32.to_radians(),
    )
}

impl CameraFeelState {
    /// Synchronizes user preferences from `openkor.ini` `[CAMERA]`.
    pub fn sync_from_openkor(&mut self, cfg: &openkor_ui::OpenKorSettings) {
        self.steering_wheel_deg = openkor_ui::normalize_steering_wheel_deg(cfg.steering_wheel_deg);
        self.mouse_look_enabled = cfg.mouse_look;
        self.mouse_look_sensitivity = (cfg.mouse_look_sensitivity_pct.clamp(
            openkor_ui::MOUSE_LOOK_SENS_PCT_MIN,
            openkor_ui::MOUSE_LOOK_SENS_PCT_MAX,
        ) as f32)
            / 100.0;
        self.look_to_apex = cfg.look_to_apex;
        self.cab_inertia_scale =
            (cfg.cab_inertia_pct.min(openkor_ui::CAB_INERTIA_PCT_MAX) as f32) / 100.0;
        if !self.mouse_look_enabled {
            self.reset_look();
            self.chase_zoom_delta = 0.0;
        }
        if !self.look_to_apex {
            self.cab_apex_yaw = 0.0;
        }
        if self.cab_inertia_scale <= 1e-4 {
            self.reset_inertia();
        }
    }

    /// Half-lock steering wheel angle in radians (`180° -> pi/2`, `900° -> 2.5*pi`).
    #[inline]
    #[must_use]
    pub fn steering_wheel_half_lock_rad(&self) -> f32 {
        (openkor_ui::normalize_steering_wheel_deg(self.steering_wheel_deg) as f32).to_radians()
            * 0.5
    }

    /// Updates active custom 3D `.glb` cabin look limits (`None` restores retail `CABINES.B3D` bounds)
    /// and re-clamps/wraps active mouse look cleanly.
    pub fn set_custom_cab_limits(&mut self, limits: Option<CabLookLimits>) {
        self.custom_cab_limits = limits;
        if limits.is_none() {
            self.clear_cab_camera_preset();
        }
        self.clamp_cab_mouse_look();
    }

    /// Sets the target `Cam_*` interior camera preset offset & look orientation.
    /// When `snap` is `true`, updates the current pose immediately without damping.
    pub fn set_cab_camera_preset(
        &mut self,
        offset: Vec3,
        yaw_rad: f32,
        pitch_rad: f32,
        snap: bool,
    ) {
        let off = if offset.x.is_finite() && offset.y.is_finite() && offset.z.is_finite() {
            offset
        } else {
            Vec3::ZERO
        };
        let yaw = wrap_angle_pi(yaw_rad);
        let pitch = if pitch_rad.is_finite() {
            pitch_rad.clamp(-1.45, 1.45)
        } else {
            0.0
        };
        self.target_cab_preset_offset = off;
        self.target_cab_preset_yaw = yaw;
        self.target_cab_preset_pitch = pitch;
        if snap {
            self.cur_cab_preset_offset = off;
            self.cur_cab_preset_yaw = yaw;
            self.cur_cab_preset_pitch = pitch;
        }
    }

    /// Clears any active `Cam_*` interior camera preset offset/angles immediately.
    pub fn clear_cab_camera_preset(&mut self) {
        self.target_cab_preset_offset = Vec3::ZERO;
        self.target_cab_preset_yaw = 0.0;
        self.target_cab_preset_pitch = 0.0;
        self.cur_cab_preset_offset = Vec3::ZERO;
        self.cur_cab_preset_yaw = 0.0;
        self.cur_cab_preset_pitch = 0.0;
    }

    /// Updates per-cabin retail cylinder widescreen look clamp settings (`DEV-050`).
    pub fn set_retail_cab_widescreen_clamp(&mut self, enabled: bool, walls: Option<(f32, f32)>) {
        self.clamp_retail_widescreen_yaw = enabled;
        self.retail_cab_walls_rad = walls;
        self.clamp_cab_mouse_look();
    }

    #[inline]
    #[must_use]
    pub fn retail_safe_look_bounds(&self) -> (f32, f32, f32, f32) {
        if let Some((lw, rw)) = self.retail_cab_walls_rad {
            cab_safe_look_bounds_for_walls(self.cab_xpyr, self.viewport_aspect, lw, rw)
        } else {
            cab_safe_look_bounds(self.cab_xpyr, self.viewport_aspect)
        }
    }

    fn clamp_cab_mouse_look(&mut self) {
        if let Some(lim) = self.custom_cab_limits {
            if lim.wrap_yaw {
                self.cab_mouse_yaw = wrap_angle_pi(self.cab_mouse_yaw);
            } else {
                self.cab_mouse_yaw = self.cab_mouse_yaw.clamp(-lim.max_yaw_rad, lim.max_yaw_rad);
            }
            self.cab_mouse_pitch = self
                .cab_mouse_pitch
                .clamp(-lim.max_pitch_down_rad, lim.max_pitch_up_rad);
        } else {
            let (min_yaw, max_yaw, min_pitch, max_pitch) = self.retail_safe_look_bounds();
            self.cab_mouse_yaw = self.cab_mouse_yaw.clamp(min_yaw, max_yaw);
            self.cab_mouse_pitch = self.cab_mouse_pitch.clamp(min_pitch, max_pitch);
        }
    }

    /// Updates active cab projection FOV (`xpyramid`) and viewport aspect ratio, re-clamping
    /// any active in-cab look offset so widening the window or zooming out never exposes cab gaps.
    pub fn sync_cab_view_geometry(&mut self, cab_xpyr: f32, viewport_aspect: f32) {
        if cab_xpyr.is_finite() {
            self.cab_xpyr = cab_xpyr.clamp(1.0, 2.4);
        }
        if viewport_aspect.is_finite() {
            self.viewport_aspect = viewport_aspect.clamp(1.0, 3.5);
        }
        self.clamp_cab_mouse_look();
    }

    /// Applies mouse/trackpad/touch drag delta `(dx, dy)` in pixels to cab look or exterior chase orbit.
    pub fn apply_mouse_drag(&mut self, dx: f32, dy: f32, in_cab: bool) {
        if !self.mouse_look_enabled || !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let sens = 0.0042 * self.mouse_look_sensitivity.clamp(0.25, 2.0);
        if in_cab {
            if let Some(lim) = self.custom_cab_limits {
                let raw_yaw = self.cab_mouse_yaw - dx * sens;
                self.cab_mouse_yaw = if lim.wrap_yaw {
                    wrap_angle_pi(raw_yaw)
                } else {
                    raw_yaw.clamp(-lim.max_yaw_rad, lim.max_yaw_rad)
                };
                self.cab_mouse_pitch = (self.cab_mouse_pitch - dy * sens)
                    .clamp(-lim.max_pitch_down_rad, lim.max_pitch_up_rad);
            } else {
                let (min_yaw, max_yaw, min_pitch, max_pitch) = self.retail_safe_look_bounds();
                self.cab_mouse_yaw = (self.cab_mouse_yaw - dx * sens).clamp(min_yaw, max_yaw);
                // Side door panels have slightly higher bottom borders than the center dashboard;
                // taper downward pitch gently toward 0 near the side look limits.
                let side_frac = if self.cab_mouse_yaw >= 0.0 {
                    (self.cab_mouse_yaw / max_yaw.max(1e-4)).clamp(0.0, 1.0)
                } else {
                    (-self.cab_mouse_yaw / (-min_yaw).max(1e-4)).clamp(0.0, 1.0)
                };
                let eff_min_pitch = min_pitch * (1.0 - 0.8 * side_frac);
                self.cab_mouse_pitch =
                    (self.cab_mouse_pitch - dy * sens).clamp(eff_min_pitch, max_pitch);
            }
            self.cab_mouse_idle_secs = 0.0;
        } else {
            let mut y = self.chase_orbit_yaw - dx * sens;
            let tau = core::f32::consts::TAU;
            while y > core::f32::consts::PI {
                y -= tau;
            }
            while y < -core::f32::consts::PI {
                y += tau;
            }
            self.chase_orbit_yaw = y;
            self.chase_orbit_pitch = (self.chase_orbit_pitch + dy * sens).clamp(-0.28, 0.85);
            self.chase_mouse_idle_secs = 0.0;
        }
    }

    /// Applies mouse wheel zoom delta to the exterior chase camera.
    pub fn apply_chase_zoom(&mut self, delta_y: f32) {
        if !self.mouse_look_enabled || !delta_y.is_finite() {
            return;
        }
        self.chase_zoom_delta = (self.chase_zoom_delta - delta_y * 0.85).clamp(-4.5, 9.0);
    }

    /// Instantly recenters cab mouse look and exterior chase orbit angles (preserving chase zoom).
    pub fn reset_look(&mut self) {
        self.cab_mouse_yaw = 0.0;
        self.cab_mouse_pitch = 0.0;
        self.cab_mouse_idle_secs = 0.0;
        self.chase_orbit_yaw = 0.0;
        self.chase_orbit_pitch = 0.0;
        self.chase_mouse_idle_secs = 0.0;
    }

    /// Instantly returns the camera to the exact default retail view (angles + exterior chase zoom).
    pub fn reset_camera_view(&mut self) {
        self.reset_look();
        self.chase_zoom_delta = 0.0;
    }

    /// Clears transient acceleration-derived inertia state (e.g. on teleport or world load).
    pub fn reset_inertia(&mut self) {
        self.inertia_prev_vel = None;
        self.inertia_offset_local = Vec3::ZERO;
        self.inertia_pitch_rad = 0.0;
        self.inertia_roll_rad = 0.0;
    }

    /// Clears transient feel state after teleports, vehicle swaps, or world reloads.
    pub fn reset_on_snap(&mut self) {
        self.reset_inertia();
        self.cab_apex_yaw = 0.0;
        self.steer_visual = 0.0;
    }

    /// Advances smooth steering slew, look-to-apex, driving auto-center, and cab head inertia
    /// at real render `dt` so behavior stays invariant across 60 / 144 / 240+ Hz.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt_secs: f32,
        steer_pedal: f32,
        truck_world: Option<Mat3x4>,
        truck_vel: Vec3,
        fwd_speed_mps: f32,
        in_cab: bool,
        rmb_held: bool,
    ) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }
        let dt = dt_secs.min(0.05);

        // 1. Slewed multi-turn steering wheel visual angle (`[-1, 1]` pedal).
        let target_steer = if steer_pedal.is_finite() {
            steer_pedal.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let steer_diff = target_steer - self.steer_visual;
        if steer_diff.abs() <= 1e-4 {
            self.steer_visual = target_steer;
        } else {
            self.steer_visual += steer_diff * (1.0 - (-16.0 * dt).exp());
        }

        // 2. Opt-in Look-to-Apex yaw bias when driving forward in cab view.
        let target_apex = if self.look_to_apex && in_cab && fwd_speed_mps > 1.5 {
            let speed_fac = ((fwd_speed_mps - 1.5) / 14.0).clamp(0.0, 1.0);
            self.steer_visual * 0.22 * speed_fac
        } else {
            0.0
        };
        let apex_diff = target_apex - self.cab_apex_yaw;
        if apex_diff.abs() <= 1e-4 {
            self.cab_apex_yaw = target_apex;
        } else {
            self.cab_apex_yaw += apex_diff * (1.0 - (-7.5 * dt).exp());
        }

        // 3. Gentle auto-return for mouse look while driving without RMB held.
        if !rmb_held {
            if in_cab {
                if self.cab_mouse_yaw.abs() > 1e-4 || self.cab_mouse_pitch.abs() > 1e-4 {
                    if fwd_speed_mps.abs() > 2.5 {
                        self.cab_mouse_idle_secs += dt;
                    }
                    if self.cab_mouse_idle_secs >= 1.8 {
                        let decay = (-4.5 * dt).exp();
                        self.cab_mouse_yaw *= decay;
                        self.cab_mouse_pitch *= decay;
                        if self.cab_mouse_yaw.abs() < 1e-3 && self.cab_mouse_pitch.abs() < 1e-3 {
                            self.cab_mouse_yaw = 0.0;
                            self.cab_mouse_pitch = 0.0;
                            self.cab_mouse_idle_secs = 0.0;
                        }
                    }
                } else {
                    self.cab_mouse_idle_secs = 0.0;
                }
            } else if self.chase_orbit_yaw.abs() > 1e-4 || self.chase_orbit_pitch.abs() > 1e-4 {
                if fwd_speed_mps.abs() > 3.5 {
                    self.chase_mouse_idle_secs += dt;
                }
                if self.chase_mouse_idle_secs >= 2.2 {
                    let decay = (-3.5 * dt).exp();
                    self.chase_orbit_yaw *= decay;
                    self.chase_orbit_pitch *= decay;
                    if self.chase_orbit_yaw.abs() < 1e-3 && self.chase_orbit_pitch.abs() < 1e-3 {
                        self.chase_orbit_yaw = 0.0;
                        self.chase_orbit_pitch = 0.0;
                        self.chase_mouse_idle_secs = 0.0;
                    }
                }
            } else {
                self.chase_mouse_idle_secs = 0.0;
            }
        }

        // 4. Presentation-only acceleration-driven cab camera inertia.
        if in_cab
            && self.cab_inertia_scale > 1e-4
            && let Some(tw) = truck_world
        {
            if let Some(prev_vel) = self.inertia_prev_vel {
                let inv_dt = 1.0 / dt.max(1.0 / 240.0);
                let accel_w = (truck_vel - prev_vel) * inv_dt;
                let right = Vec3::new(tw.m[0], tw.m[1], tw.m[2]);
                let fwd = Vec3::new(tw.m[3], tw.m[4], tw.m[5]);
                let up = Vec3::new(tw.m[6], tw.m[7], tw.m[8]);
                let a_lat = (accel_w.dot(right) as f32).clamp(-16.0, 16.0);
                let a_lon = (accel_w.dot(fwd) as f32).clamp(-16.0, 16.0);
                let a_ver = (accel_w.dot(up) as f32).clamp(-16.0, 16.0);
                let s = self.cab_inertia_scale.clamp(0.0, 1.0);
                let target_off = Vec3::new(
                    (-a_lat * 0.0028 * s).clamp(-0.040, 0.040),
                    (-a_lon * 0.0032 * s).clamp(-0.045, 0.045),
                    (-a_ver * 0.0022 * s).clamp(-0.030, 0.030),
                );
                let target_pitch = (a_lon * 0.0018 * s).clamp(-0.025, 0.025);
                let target_roll = (-a_lat * 0.0016 * s).clamp(-0.022, 0.022);
                let k = 1.0 - (-8.0 * dt).exp();
                self.inertia_offset_local =
                    self.inertia_offset_local + (target_off - self.inertia_offset_local) * k;
                self.inertia_pitch_rad += (target_pitch - self.inertia_pitch_rad) * k;
                self.inertia_roll_rad += (target_roll - self.inertia_roll_rad) * k;
            }
            self.inertia_prev_vel = Some(truck_vel);
        } else {
            self.reset_inertia();
        }
        // 5. Smoothly damp named `Cam_*` interior camera preset transitions (`Ctrl+F6` / lean-out).
        let pk = 1.0 - (-10.0 * dt).exp();
        let off_diff = self.target_cab_preset_offset - self.cur_cab_preset_offset;
        if off_diff.length_sq() <= 1e-8 {
            self.cur_cab_preset_offset = self.target_cab_preset_offset;
        } else {
            self.cur_cab_preset_offset += off_diff * pk;
        }
        let yaw_diff = wrap_angle_pi(self.target_cab_preset_yaw - self.cur_cab_preset_yaw);
        if yaw_diff.abs() <= 1e-4 {
            self.cur_cab_preset_yaw = self.target_cab_preset_yaw;
        } else {
            self.cur_cab_preset_yaw = wrap_angle_pi(self.cur_cab_preset_yaw + yaw_diff * pk);
        }
        let pitch_diff = self.target_cab_preset_pitch - self.cur_cab_preset_pitch;
        if pitch_diff.abs() <= 1e-4 {
            self.cur_cab_preset_pitch = self.target_cab_preset_pitch;
        } else {
            self.cur_cab_preset_pitch += pitch_diff * pk;
        }
    }

    /// Evaluates the effective combined interior cab look yaw (`DEV-050`), applying combined
    /// Hor+ widescreen cylinder clamping on retail `CABINES.B3D` cabins (`aspect > 1.34`) so
    /// `slewed_discrete_yaw + free_yaw` never double-stacks past the measured cylinder walls.
    #[must_use]
    pub fn effective_cab_yaw(&self, slewed_discrete_yaw: f32) -> f32 {
        if let Some(lim) = self.custom_cab_limits {
            let raw_yaw = slewed_discrete_yaw
                + self.cab_mouse_yaw
                + self.cab_apex_yaw
                + self.cur_cab_preset_yaw;
            if lim.wrap_yaw {
                wrap_angle_pi(raw_yaw)
            } else {
                raw_yaw.clamp(-lim.max_yaw_rad, lim.max_yaw_rad)
            }
        } else {
            let (min_yaw, max_yaw, _, _) = self.retail_safe_look_bounds();
            let free_yaw = (self.cab_mouse_yaw + self.cab_apex_yaw).clamp(min_yaw, max_yaw);
            let combined = slewed_discrete_yaw + free_yaw;
            if self.clamp_retail_widescreen_yaw && self.viewport_aspect > 1.34 {
                combined.clamp(min_yaw, max_yaw)
            } else {
                combined
            }
        }
    }

    /// Builds the local cab head transform `R_roll * R_pitch * R_yaw * T_shift` applied identically
    /// to world `cam_world` (forward) and 3D `cab_view_mat` (inverse) so cabin pillars stay locked.
    ///
    /// Always subtracts `Cab_EyeFrame`'s unclamped `retail_target_yaw` (`DEV-050`) so widescreen
    /// combined clamping never leaks the un-clamped `±90°` world rotation.
    #[must_use]
    pub fn cab_local_head_matrix_for(
        &self,
        slewed_discrete_yaw: f32,
        retail_target_yaw: f32,
    ) -> Option<Mat3x4> {
        let total_yaw = self.effective_cab_yaw(slewed_discrete_yaw) - retail_target_yaw;
        let (clamped_pitch, eye_offset) = if let Some(lim) = self.custom_cab_limits {
            let cp = (self.cab_mouse_pitch + self.cur_cab_preset_pitch)
                .clamp(-lim.max_pitch_down_rad, lim.max_pitch_up_rad);
            (cp, lim.eye_offset + self.cur_cab_preset_offset)
        } else {
            let (_, _, min_pitch, max_pitch) = self.retail_safe_look_bounds();
            (self.cab_mouse_pitch.clamp(min_pitch, max_pitch), Vec3::ZERO)
        };
        let total_pitch = clamped_pitch + self.inertia_pitch_rad;
        let total_roll = self.inertia_roll_rad;
        let shift = self.inertia_offset_local + eye_offset;
        let has_rot = total_yaw.abs() > 1e-5 || total_pitch.abs() > 1e-5 || total_roll.abs() > 1e-5;
        let has_shift = shift.x.abs() > 1e-5 || shift.y.abs() > 1e-5 || shift.z.abs() > 1e-5;
        if !has_rot && !has_shift {
            return None;
        }
        let mut m = Mat3x4::IDENTITY;
        if total_roll.abs() > 1e-5 {
            m = m.mul_mat(&Mat3x4::rotation_y(total_roll));
        }
        if total_pitch.abs() > 1e-5 {
            m = m.mul_mat(&Mat3x4::rotation_x(total_pitch));
        }
        if total_yaw.abs() > 1e-5 {
            m = m.mul_mat(&Mat3x4::rotation_z(total_yaw));
        }
        if has_shift {
            m = m.mul_mat(&Mat3x4::translation(shift));
        }
        Some(m)
    }

    /// Compatibility wrapper when only `discrete_yaw_delta` is supplied (`retail_target_yaw = 0`).
    #[must_use]
    pub fn cab_local_head_matrix(&self, discrete_yaw_delta: f32) -> Option<Mat3x4> {
        self.cab_local_head_matrix_for(discrete_yaw_delta, 0.0)
    }

    /// Returns `true` when any exterior chase mouse orbit or zoom offset is active.
    #[inline]
    #[must_use]
    pub fn has_chase_offset(&self) -> bool {
        self.chase_orbit_yaw.abs() > 1e-4
            || self.chase_orbit_pitch.abs() > 1e-4
            || self.chase_zoom_delta.abs() > 1e-4
    }

    /// Applies presentation-only orbital rotation and wheel zoom around the player truck pivot
    /// in exterior chase views while preserving exact retail `base_cam` when offsets are zero.
    #[must_use]
    pub fn apply_chase_orbit(&self, base_cam: &Mat3x4, truck_world_pos: Vec3) -> Mat3x4 {
        if !self.has_chase_offset() {
            return *base_cam;
        }
        let pivot = truck_world_pos + Vec3::new(0.0, 0.0, 2.3);
        let base_pos = Vec3::new(base_cam.m[9], base_cam.m[10], base_cam.m[11]);
        let rel = base_pos - pivot;
        let base_dist = rel.length() as f32;
        if base_dist < 2.2 {
            return *base_cam;
        }
        let horiz = (rel.x * rel.x + rel.y * rel.y).sqrt().max(1e-4);
        let base_az = rel.y.atan2(rel.x);
        let base_el = rel.z.atan2(horiz);
        let az = base_az + self.chase_orbit_yaw;
        let el = (base_el + self.chase_orbit_pitch).clamp(-0.18, 1.15);
        let dist = (base_dist + self.chase_zoom_delta).clamp(3.2, 28.0);
        let cos_el = el.cos();
        let cam_pos = pivot
            + Vec3::new(
                az.cos() * cos_el * dist,
                az.sin() * cos_el * dist,
                el.sin() * dist,
            );
        let fwd = (pivot - cam_pos).normalized();
        let mut right = fwd.cross(Vec3::new(0.0, 0.0, 1.0));
        if right.length() < 1e-4 {
            right = Vec3::new(1.0, 0.0, 0.0);
        } else {
            right = right.normalized();
        }
        let up = right.cross(fwd).normalized();
        Mat3x4 {
            m: [
                right.x, right.y, right.z, fwd.x, fwd.y, fwd.z, up.x, up.y, up.z, cam_pos.x,
                cam_pos.y, cam_pos.z,
            ],
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TouchCamFinger {
    x: f32,
    y: f32,
    moved_px: f32,
}

/// Multi-touch camera gesture emitted by [`TouchCameraState::on_touch`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TouchCameraGesture {
    /// 1-finger drag delta in pixels (rotate camera yaw/pitch).
    pub drag_dx: f32,
    pub drag_dy: f32,
    /// 2-finger pinch delta in wheel-equivalent units (`> 0` spreading fingers -> zoom in).
    pub pinch_delta: f32,
    /// 2-finger centroid pan delta in pixels (Photo Mode / Free Cam touch panning).
    pub pan_dx: f32,
    pub pan_dy: f32,
    /// Quick double-tap in the open viewport (recenters camera look).
    pub double_tap: bool,
}

/// Deterministic `BTreeMap`-backed multi-touch camera gesture tracker for Android / touchscreens
/// (1-finger look/orbit, 2-finger pinch-to-zoom & pan, double-tap recenter; Deviation DEV-043/044).
#[derive(Debug, Clone, Default)]
pub struct TouchCameraState {
    fingers: BTreeMap<u64, TouchCamFinger>,
    had_multi_touch: bool,
    last_pinch_dist: Option<f32>,
    last_centroid: Option<(f32, f32)>,
    last_tap: Option<(f64, f32, f32)>,
}

impl TouchCameraState {
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        !self.fingers.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn tracks(&self, id: u64) -> bool {
        self.fingers.contains_key(&id)
    }

    pub fn clear(&mut self) {
        self.fingers.clear();
        self.had_multi_touch = false;
        self.last_pinch_dist = None;
        self.last_centroid = None;
        self.last_tap = None;
    }

    fn pair_metrics(&self) -> Option<(f32, (f32, f32))> {
        if self.fingers.len() != 2 {
            return None;
        }
        let mut it = self.fingers.values();
        let a = *it.next()?;
        let b = *it.next()?;
        let dist = (a.x - b.x).hypot(a.y - b.y);
        let centroid = ((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
        Some((dist, centroid))
    }

    /// Processes a physical-pixel touch event owned by the open viewport camera layer,
    /// normalizing coordinates against `viewport_h` (`720p = 1.0x`) so drag speed, pinch zoom,
    /// and double-tap slop stay consistent across 720p, 1080p, HiDPI phones, and 4K screens.
    pub fn on_touch(
        &mut self,
        id: u64,
        phase: crate::event::AppTouchPhase,
        x: f32,
        y: f32,
        viewport_h: f32,
        now_ms: f64,
    ) -> TouchCameraGesture {
        let mut out = TouchCameraGesture::default();
        if !x.is_finite() || !y.is_finite() {
            return out;
        }
        let scale = if viewport_h.is_finite() && viewport_h > 0.0 {
            (viewport_h / 720.0).clamp(0.75, 3.0)
        } else {
            1.0
        };
        let nx = x / scale;
        let ny = y / scale;
        match phase {
            crate::event::AppTouchPhase::Started => {
                self.fingers.insert(
                    id,
                    TouchCamFinger {
                        x: nx,
                        y: ny,
                        moved_px: 0.0,
                    },
                );
                if self.fingers.len() >= 2 {
                    self.had_multi_touch = true;
                    self.last_tap = None;
                }
                if self.fingers.len() == 2 {
                    if let Some((dist, centroid)) = self.pair_metrics() {
                        self.last_pinch_dist = Some(dist);
                        self.last_centroid = Some(centroid);
                    }
                } else {
                    self.last_pinch_dist = None;
                    self.last_centroid = None;
                }
            }
            crate::event::AppTouchPhase::Moved => {
                let Some(f) = self.fingers.get_mut(&id) else {
                    return out;
                };
                let dx = nx - f.x;
                let dy = ny - f.y;
                f.x = nx;
                f.y = ny;
                f.moved_px += dx.hypot(dy);
                if self.fingers.len() == 1 {
                    out.drag_dx = dx;
                    out.drag_dy = dy;
                } else if self.fingers.len() == 2
                    && let Some((dist, centroid)) = self.pair_metrics()
                {
                    if let Some(prev_dist) = self.last_pinch_dist {
                        out.pinch_delta = (dist - prev_dist) / 48.0;
                    }
                    if let Some((pcx, pcy)) = self.last_centroid {
                        out.pan_dx = centroid.0 - pcx;
                        out.pan_dy = centroid.1 - pcy;
                    }
                    self.last_pinch_dist = Some(dist);
                    self.last_centroid = Some(centroid);
                }
            }
            crate::event::AppTouchPhase::Ended => {
                let removed = self.fingers.remove(&id);
                self.last_pinch_dist = None;
                self.last_centroid = None;
                if self.fingers.is_empty() {
                    let was_multi = self.had_multi_touch;
                    self.had_multi_touch = false;
                    if !was_multi
                        && let Some(f) = removed
                        && f.moved_px < 16.0
                    {
                        if let Some((prev_ms, px, py)) = self.last_tap
                            && (now_ms - prev_ms) >= 0.0
                            && (now_ms - prev_ms) <= 350.0
                            && (nx - px).hypot(ny - py) <= 48.0
                        {
                            out.double_tap = true;
                            self.last_tap = None;
                        } else {
                            self.last_tap = Some((now_ms, nx, ny));
                        }
                    }
                } else if self.fingers.len() == 2
                    && let Some((dist, centroid)) = self.pair_metrics()
                {
                    self.last_pinch_dist = Some(dist);
                    self.last_centroid = Some(centroid);
                }
            }
            crate::event::AppTouchPhase::Cancelled => {
                self.fingers.remove(&id);
                if self.fingers.is_empty() {
                    self.had_multi_touch = false;
                }
                self.last_pinch_dist = None;
                self.last_centroid = None;
                self.last_tap = None;
            }
        }
        out
    }
}

/// Extracts retail Z-up yaw (`Mat3x4::rotation_z(yaw)` forward row 1 = `(-sin(yaw), cos(yaw), 0)`).
#[inline]
#[must_use]
pub fn extract_camera_yaw(forward: Vec3) -> f32 {
    (-forward.x).atan2(forward.y)
}

/// Retail `Gf_Sea` (`src/truck/world_objects.cpp:4121-4124, 4366-4385`): the coastal sea
/// (`MarineTask` / `mat_sea0` / `mat_horizon`) is active strictly inside modules `bd`, `be`, `bf`, `bg`.
#[inline]
pub(super) fn is_sea_module(code: &str) -> bool {
    code.eq_ignore_ascii_case("bd")
        || code.eq_ignore_ascii_case("be")
        || code.eq_ignore_ascii_case("bf")
        || code.eq_ignore_ascii_case("bg")
}

/// Resolves the active coastal sea cluster (`mat_sea0` / `mat_horizon`) following retail `Gf_Sea`.
/// In Free Cam (`camera_module` stays pinned to the player vehicle), checks the camera's live
/// world position against the sea basin so flying inland stops surf audio and marine rendering.
pub(super) fn active_sea_cluster(
    host: &NativeWorldHost,
    free_cam_active: bool,
    cam_pos: Vec3,
) -> Option<ClusterId> {
    if free_cam_active {
        if !MarineRenderer::is_camera_in_sea_zone(cam_pos) {
            return None;
        }
        return ["bd", "be", "bf", "bg"]
            .iter()
            .find_map(|m| host.env.scene.map_cluster_id(m));
    }
    let cur_mod = host.env.scene.camera_module.as_str();
    if is_sea_module(cur_mod) {
        return host.env.scene.map_cluster_id(cur_mod);
    }
    None
}

/// Retail discrete cab look yaw angles matching `Cab_EyeFrame` (`cab_dynamics.rs:54-57`).
#[inline]
#[must_use]
pub(super) fn discrete_cab_look_yaw(look_dir: i32) -> f32 {
    match look_dir {
        -2 => f32::from_bits(3_217_625_051), // -pi/2 (-90 deg)
        -1 => f32::from_bits(3_208_357_990), // -0.733038 rad (-42 deg)
        1 => f32::from_bits(1_057_360_530),  // +0.523599 rad (+30 deg)
        2 => f32::from_bits(1_070_141_403),  // +pi/2 (+90 deg)
        _ => 0.0,
    }
}

/// Widescreen-aware discrete cab look yaw target (`DEV-050`): clamps retail `±90°` glance angles
/// inside the cabin's measured cylinder walls on Hor+ widescreen (`aspect > 1.34`) when enabled,
/// preserving exact retail `±90°` on `4:3`, `Classic`, and 360° `.glb` cabins.
#[inline]
#[must_use]
pub(super) fn discrete_cab_look_yaw_clamped(
    look_dir: i32,
    xpyramid: f32,
    aspect: f32,
    walls: Option<(f32, f32)>,
    clamp_widescreen: bool,
) -> f32 {
    let raw = discrete_cab_look_yaw(look_dir);
    if !clamp_widescreen || !aspect.is_finite() || aspect <= 1.34 {
        return raw;
    }
    let (min_yaw, max_yaw, _, _) = if let Some((lw, rw)) = walls {
        cab_safe_look_bounds_for_walls(xpyramid, aspect, lw, rw)
    } else {
        cab_safe_look_bounds(xpyramid, aspect)
    };
    raw.clamp(min_yaw, max_yaw)
}

/// Smoothly slews interior cab look yaw toward `target` (matching retail 3D cabin turn pace,
/// ~0.30s for a 90-degree head turn) with a crisp deadband snap at exact target.
#[inline]
#[must_use]
pub(super) fn slew_cab_look_yaw(current: f32, target: f32, dt: f32) -> f32 {
    let diff = target - current;
    if diff.abs() <= 1e-4 || dt <= 0.0 {
        return target;
    }
    let exp_step = diff * (1.0 - (-10.0 * dt).exp());
    let min_step = 2.4 * dt * diff.signum();
    let max_step = 6.2 * dt * diff.signum();
    let step = if diff > 0.0 {
        exp_step.clamp(min_step, max_step).min(diff)
    } else {
        exp_step.clamp(max_step, min_step).max(diff)
    };
    current + step
}

/// Latched per-cycle radar-detector timer (`Deviation DEV-002`: continuous `f64` seconds + reset on signal clear).
/// Holds `(cycle_start, cycle_period)` constant for one full ON+OFF cycle (`k = 1 / (5*x + 2)`) so
/// beeps start ON immediately when entering radar range and never thrash when distance changes.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct RadarDetectorState {
    pub(super) cycle_start: f64,
    pub(super) cycle_period: f64,
    pub(super) lamp_slot: i32,
    pub(super) beep_on: bool,
}

impl RadarDetectorState {
    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Advances the radar detector state and returns `(rd_key_slot, rd_lamp_slot, beep_on)`.
    pub(super) fn step(&mut self, active: bool, signal: f32, now_secs: f64) -> (i32, i32, bool) {
        if !active {
            self.reset();
            return (0, 0, false);
        }
        if signal <= 0.0 || !signal.is_finite() || !now_secs.is_finite() {
            self.reset();
            return (1, 0, false);
        }
        let x = signal.clamp(0.0, 1.0);
        let lamps = (1 - ((x * -3.0) as i32)).clamp(1, 3);
        if self.cycle_period <= 0.0
            || now_secs < self.cycle_start
            || now_secs >= self.cycle_start + self.cycle_period
        {
            self.cycle_start = now_secs;
            self.cycle_period = 1.0 / (f64::from(x) * 5.0 + 2.0);
        }
        let beep_on = (now_secs - self.cycle_start) < self.cycle_period * 0.5;
        let lamp_slot = if beep_on { lamps } else { 0 };
        self.lamp_slot = lamp_slot;
        self.beep_on = beep_on;
        (1, lamp_slot, beep_on)
    }
}

/// Computes UTC civil date/time for retail `SaveThumbHdr100` (`DD-MM HH:MM`)
/// from a Unix epoch timestamp using Howard Hinnant's civil-from-days formula.
#[must_use]
pub(super) fn thumb_hdr_from_unix_secs(secs: u64) -> SaveThumbHdr100 {
    let sec = (secs % 60) as u8;
    let min = ((secs / 60) % 60) as u8;
    let hour = ((secs / 3600) % 24) as u8;
    let z = (secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u8;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u8;
    let year = y + i64::from(month <= 2);
    SaveThumbHdr100 {
        width: THUMB_WIDTH as u8,
        height: THUMB_HEIGHT as u8,
        day,
        month,
        year_mod100: (year.rem_euclid(100)) as u8,
        hour,
        minute: min,
        second: sec,
        reserved: [0u8; 92],
    }
}

/// Computes current UTC civil date/time for retail `SaveThumbHdr100`.
#[must_use]
pub(super) fn current_utc_thumb_hdr() -> SaveThumbHdr100 {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    thumb_hdr_from_unix_secs(secs)
}

/// Computes retail `rainSound` gain from `WeatherAdvanceOutput::cricket_sound_vol` (`cloud_dark > 0.70`)
/// with exact `470..475 m` snow-altitude linear fade (`weather.cpp:1508-1522`) and roof/tunnel suppression.
#[must_use]
pub fn rain_sound_gain_for_altitude(cricket_vol: f32, cam_z: f32, suppressed: bool) -> f32 {
    if suppressed || !cricket_vol.is_finite() || cricket_vol <= 0.0 || !cam_z.is_finite() {
        return 0.0;
    }
    let alt_fade = if cam_z <= 470.0 {
        1.0
    } else if cam_z >= 475.0 {
        0.0
    } else {
        (475.0 - cam_z) * 0.2
    };
    (cricket_vol * alt_fade).clamp(0.0, 1.0)
}

/// Parses retail `TRUCK.INI` `[INSTALL] music` plus `[RENDER]` (fallback `[EFFECTS]`) `skyzb`/`skyfun`
/// in a single pass (`MainView_Construct`, `src/engine/framework.cpp:4117-4118`).
#[must_use]
pub(super) fn parse_truck_ini_render_and_music(
    doc: &IniDocument,
) -> (Option<String>, Option<f32>, Option<f32>) {
    let read_f32 = |sec: &[u8], key: &[u8]| -> Option<f32> {
        let raw = doc.get_bytes(sec, key)?;
        let v = std::str::from_utf8(raw).ok()?.trim().parse::<f32>().ok()?;
        v.is_finite().then_some(v)
    };
    let music_dir = doc.get_utf8("INSTALL", "music");
    let sky_zb = read_f32(b"RENDER", b"skyzb").or_else(|| read_f32(b"EFFECTS", b"skyzb"));
    let sky_fun = read_f32(b"RENDER", b"skyfun").or_else(|| read_f32(b"EFFECTS", b"skyfun"));
    (music_dir, sky_zb, sky_fun)
}

/// Formats retail ring-race HUD notices (`Notice_Draw`, `src/truck/helicopter.cpp:3413-3427`)
/// using retail `mess.txt` entries `3`, `4`+`5`, and `6`.
#[must_use]
pub(super) fn format_race_notice(
    mess: &openkor_ui::MessTable,
    kind: i32,
    lap: i32,
    total_laps: i32,
) -> String {
    match kind {
        3 => {
            let tpl = mess.get_utf8(3);
            if tpl.contains("%d") {
                tpl.replacen("%d", &lap.to_string(), 1)
                    .replacen("%d", &total_laps.to_string(), 1)
            } else {
                format!("{} {lap}/{total_laps}", tpl.trim())
            }
        }
        6 => format!("{} {}", mess.get_utf8(4).trim(), mess.get_utf8(5).trim())
            .trim()
            .to_owned(),
        _ => {
            let tpl = mess.get_utf8(6);
            if tpl.contains("%d") {
                tpl.replacen("%d", &lap.to_string(), 1)
            } else {
                tpl.to_owned()
            }
        }
    }
}

/// Resolves the retail `F9` quickload slot in `profile_path` (`game_shell.cpp:1791-1819`):
/// prefers `primary` (`mess.txt[103]`, e.g. `"Б.СОХР"`), falling back to `"QSAVE"` or legacy
/// `"quicksave"`, and returns `None` if the profile or slot does not exist.
pub(super) fn resolve_quickload_slot_in_vfs(
    vfs: &Arc<dyn Vfs>,
    profile_path: &str,
    primary: &str,
) -> Option<String> {
    let prof = Pl1Profile::open(Arc::clone(vfs), profile_path, OpenMode::Read).ok()?;
    let saves = prof.list_saves().ok()?;
    for candidate in [primary, "QSAVE", "quicksave"] {
        if !candidate.is_empty()
            && let Some(found) = saves
                .iter()
                .find(|s| s.utf8.eq_ignore_ascii_case(candidate))
        {
            return Some(found.utf8.clone());
        }
    }
    None
}

fn parse_ini_bool_flag(raw: &[u8]) -> Option<bool> {
    let head = raw.split(|&b| b == b';').next()?;
    let t = std::str::from_utf8(head).ok()?.trim();
    if t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true") {
        Some(true)
    } else if t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        t.parse::<i32>().ok().map(|v| v != 0)
    }
}

fn parse_truck_ini_fullscreen(doc: &IniDocument) -> Option<bool> {
    doc.get_bytes(b"EFFECTS", b"fullscreen")
        .and_then(parse_ini_bool_flag)
        .or_else(|| {
            doc.get_bytes(b"ENV", b"fullscreen")
                .and_then(parse_ini_bool_flag)
        })
}

pub(super) fn load_truck_ini_fullscreen(vfs: &dyn Vfs) -> Option<bool> {
    let doc = IniDocument::read_from_vfs(vfs, "TRUCK.INI").ok()?;
    parse_truck_ini_fullscreen(&doc)
}

/// Reads retail `TRUCK.INI` `[EFFECTS]` menu preferences into `UiOptions` via `Vfs`.
pub(super) fn load_truck_ini_options(
    vfs: &dyn Vfs,
    opts: &mut UiOptions,
    driver_name: &mut String,
) {
    let Ok(doc) = IniDocument::read_from_vfs(vfs, "TRUCK.INI") else {
        return;
    };
    let read_i32 = |key: &str| -> Option<i32> {
        let raw = doc.get_bytes(b"EFFECTS", key.as_bytes())?;
        std::str::from_utf8(raw).ok()?.trim().parse::<i32>().ok()
    };
    if let Some(s) = doc.get_utf8("EFFECTS", "lastp")
        && let Some(clean) = openkor_ui::menus::sanitize_driver_name(&s)
    {
        *driver_name = clean;
    }
    if let Some(v) = read_i32("logo") {
        opts.driver_logo = v.clamp(0, 7);
    }
    if let Some(v) = read_i32("photo") {
        opts.driver_photo = v.clamp(0, 50);
    }
    if let Some(v) = read_i32("arcad") {
        opts.sp.arcade = v != 0;
        opts.mp.arcade = opts.sp.arcade;
    }
    if let Some(v) = read_i32("cartruck") {
        opts.sp.start_car = v != 0;
    }
    if let Some(v) = read_i32("trafs") {
        opts.sp.traffic = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("days") {
        opts.sp.day_length = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("weats") {
        opts.sp.weather = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("trafm") {
        opts.mp.traffic = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("daym") {
        opts.mp.day_length = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("weatm") {
        opts.mp.weather = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("video") {
        let f = (v as u32) & 0xF0;
        if matches!(f, 16 | 32 | 48 | 64) {
            opts.gfx_res_flag = f;
        }
    }
    if let Some(v) = read_i32("grf") {
        opts.gfx_quality = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("dtl") {
        opts.gfx_detail = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("sfxvol") {
        opts.sfx_vol = v.clamp(0, 100) as i16;
        opts.master_volume = f32::from(opts.sfx_vol) / 100.0;
    }
    if let Some(v) = read_i32("midivol") {
        opts.music_vol = v.clamp(0, 100) as i16;
        opts.music_enabled = opts.music_vol >= 5;
    }
    if let Some(v) = read_i32("engvol") {
        opts.engine_vol = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("skivol") {
        opts.skid_vol = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("sens") {
        opts.steer_sens = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("power") {
        opts.steer_center = v.clamp(0, 100) as i16;
    }
    if let Some(v) = read_i32("force") {
        opts.ffb_force = v.clamp(0, 100) as i16;
    }
    if let Some(raw) = doc.get_bytes(b"EFFECTS", b"autgb")
        && let Ok(s) = std::str::from_utf8(raw)
    {
        let t = s.trim();
        // Retail `[EFFECTS] autgb` is `"on"`/`"off"` (`game_shell.cpp:1220, 3440`);
        // also accept legacy `"1"`/`"0"` so previously written INI files self-heal.
        if t.eq_ignore_ascii_case("on") || t == "1" {
            opts.auto_gearbox = true;
        } else if t.eq_ignore_ascii_case("off") || t == "0" {
            opts.auto_gearbox = false;
        }
    }
    if let Some(v) = read_i32("shuffle") {
        opts.music_shuffle = v != 0;
    }
    if let Some(v) = read_i32("deadzone") {
        opts.deadzone_pct = v.clamp(0, 40) as i16;
    }
    if let Some(v) = read_i32("splitped") {
        opts.split_pedals = v != 0;
    }
    if let Some(v) = parse_truck_ini_fullscreen(&doc) {
        opts.fullscreen = v;
    }
    if let Some(raw) = doc.get_utf8("EFFECTS", "xpyramid")
        && let Ok(val) = raw.trim().parse::<f32>()
        && val.is_finite()
    {
        opts.cab_xpyramid = val.clamp(1.2, 2.0);
    }
}

/// Persists retail `TRUCK.INI` `[EFFECTS]` menu preferences in a single atomic `Vfs` write
/// (non-fatal on read-only FS).
pub(super) fn save_truck_ini_options(vfs: &dyn Vfs, opts: &UiOptions, driver_name: &str) {
    let pairs: [(&[u8], String); 27] = [
        (b"lastp", driver_name.to_owned()),
        (b"logo", opts.driver_logo.to_string()),
        (b"photo", opts.driver_photo.to_string()),
        (b"arcad", i32::from(opts.sp.arcade).to_string()),
        (b"cartruck", i32::from(opts.sp.start_car).to_string()),
        (b"trafs", opts.sp.traffic.to_string()),
        (b"days", opts.sp.day_length.to_string()),
        (b"weats", opts.sp.weather.to_string()),
        (b"trafm", opts.mp.traffic.to_string()),
        (b"daym", opts.mp.day_length.to_string()),
        (b"weatm", opts.mp.weather.to_string()),
        // Retail `Shell_SetVideoMode` (`game_shell.cpp:5809-5819, 6019-6042`) requires bit `0x100`
        // + resolution bits `(16|32|48|64)` + 16-bit depth `0x02` (`274/290/306/322`); writing
        // bare `32` leaves `king_rev` with `sx == 0, depth == 1` and crashes `Dd_SurfaceFromPixels`.
        (
            b"video",
            (0x100 | (opts.gfx_res_flag & 0xF0) | 0x02).to_string(),
        ),
        (b"grf", opts.gfx_quality.to_string()),
        (b"dtl", opts.gfx_detail.to_string()),
        (b"sfxvol", opts.sfx_vol.to_string()),
        (b"midivol", opts.music_vol.to_string()),
        (b"engvol", opts.engine_vol.to_string()),
        (b"skivol", opts.skid_vol.to_string()),
        (b"sens", opts.steer_sens.to_string()),
        (b"power", opts.steer_center.to_string()),
        (b"force", opts.ffb_force.to_string()),
        // Retail `Shell517d40_Destroy` (`game_shell.cpp:1220`) writes `"on"`/`"off"` for `autgb`;
        // `"1"`/`"0"` breaks `Shell_IniFlag` (`strcmp(buf, "on") == 0`) in C++ `king_rev` and `NativeWorldHost`.
        (
            b"autgb",
            if opts.auto_gearbox { "on" } else { "off" }.to_owned(),
        ),
        (b"shuffle", i32::from(opts.music_shuffle).to_string()),
        (b"deadzone", opts.deadzone_pct.to_string()),
        (b"splitped", i32::from(opts.split_pedals).to_string()),
        (b"fullscreen", i32::from(opts.fullscreen).to_string()),
        (
            b"xpyramid",
            format!("{:.3}", opts.cab_xpyramid.clamp(1.2, 2.0)),
        ),
    ];
    let mut buf: Option<Vec<u8>> = match vfs.read("TRUCK.INI") {
        Ok(bytes) => Some(bytes),
        Err(openkor_vfs::VfsError::NotFound(_)) => None,
        Err(err) => {
            log::warn!(
                "live_game: TRUCK.INI read failed, aborting save to preserve existing file: {err}"
            );
            return;
        }
    };
    for (k, val) in pairs {
        let cp = encode_cp1251(&val);
        if let Some(next) = mutate_raw_ini(buf.as_deref(), b"EFFECTS", Some(k), Some(&cp)) {
            buf = Some(next);
        }
    }
    if let Some(bytes) = buf
        && let Err(err) = vfs.write_atomic("TRUCK.INI", &bytes)
    {
        log::warn!("live_game: TRUCK.INI write skipped: {err}");
    }
}

/// Maps retail `TRUCK.INI` `video` resolution flag (`16/32/48/64`) to logical window dimensions.
#[must_use]
pub const fn resolution_from_video_flag(video_flag: u32) -> (u32, u32) {
    match video_flag {
        16 => (640, 480),
        48 => (1024, 768),
        64 => (1280, 1024),
        _ => (800, 600),
    }
}

/// Returns the next unused screenshot path (`screenshots/ddphoto0000.png..`).
///
/// Deviation DEV-029: scans both `.png` and legacy `.bmp` files case-insensitively
/// so sequential numbering continues past pre-existing retail BMP screenshots.
#[must_use]
pub fn next_screenshot_path(vfs: &dyn Vfs) -> String {
    let mut max_seen: Option<u32> = None;
    if let Ok(entries) = vfs.list_dir("screenshots") {
        for e in entries {
            let lower = e.name.to_ascii_lowercase();
            let stem = lower
                .strip_prefix("ddphoto")
                .and_then(|s| s.strip_suffix(".png").or_else(|| s.strip_suffix(".bmp")));
            if let Some(stem) = stem
                && !stem.is_empty()
                && stem.bytes().all(|b| b.is_ascii_digit())
                && let Ok(n) = stem.parse::<u32>()
            {
                max_seen = Some(max_seen.map_or(n, |cur| cur.max(n)));
            }
        }
    }
    let next = max_seen.map_or(0, |n| n.saturating_add(1));
    format!("screenshots/ddphoto{next:04}.png")
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use openkor_ui::UiOptions;
    use openkor_vfs::{MemoryVfs, Vfs, VfsDirEntry, VfsError, VfsMetadata};

    use super::{load_truck_ini_options, save_truck_ini_options};

    #[test]
    fn truck_ini_sanitizes_lastp_and_preserves_existing_file_on_io_error() {
        let vfs = MemoryVfs::new();
        vfs.write("TRUCK.INI", b"[EFFECTS]\r\nlastp=../../evil\r\n")
            .unwrap();
        let mut opts = UiOptions::default();
        let mut driver = "Driver".to_owned();
        load_truck_ini_options(&vfs, &mut opts, &mut driver);
        assert!(
            !driver.contains('/') && !driver.contains('\\') && !driver.contains(".."),
            "TRUCK.INI lastp must be sanitized against traversal, got {driver:?}"
        );

        struct DenyReadVfs {
            wrote: AtomicBool,
        }
        impl Vfs for DenyReadVfs {
            fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
                Err(VfsError::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    path,
                )))
            }
            fn write(&self, _path: &str, _data: &[u8]) -> Result<(), VfsError> {
                self.wrote.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn write_atomic(&self, _path: &str, _data: &[u8]) -> Result<(), VfsError> {
                self.wrote.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
                Err(VfsError::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    path,
                )))
            }
            fn list_dir(&self, _path: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
                Ok(Vec::new())
            }
            fn create_dir_all(&self, _path: &str) -> Result<(), VfsError> {
                Ok(())
            }
            fn remove_file(&self, _path: &str) -> Result<(), VfsError> {
                Ok(())
            }
        }

        let locked = DenyReadVfs {
            wrote: AtomicBool::new(false),
        };
        save_truck_ini_options(&locked, &opts, "Driver");
        assert!(
            !locked.wrote.load(Ordering::SeqCst),
            "save_truck_ini_options must abort without overwriting TRUCK.INI on non-NotFound read error"
        );
    }

    #[test]
    fn cabin_camera_preset_smoothly_interpolates_and_clears_on_retail() {
        use openkor_math::Vec3;

        use super::{CabLookLimits, CameraFeelState};

        let mut feel = CameraFeelState::default();
        feel.set_custom_cab_limits(Some(CabLookLimits {
            max_yaw_rad: core::f32::consts::PI,
            max_pitch_up_rad: 1.0,
            max_pitch_down_rad: 1.0,
            wrap_yaw: true,
            eye_offset: Vec3::new(0.0, 0.05, 0.0),
        }));
        feel.set_cab_camera_preset(Vec3::new(-0.4, -0.1, 0.02), 1.5, -0.1, false);
        assert!(feel.cur_cab_preset_offset.nearly_equal(Vec3::ZERO));
        for _ in 0..80 {
            feel.step(0.02, 0.0, None, Vec3::ZERO, 0.0, true, false);
        }
        assert!((feel.cur_cab_preset_offset.x - (-0.4)).abs() < 1e-3);
        assert!((feel.cur_cab_preset_yaw - 1.5).abs() < 1e-3);
        assert!((feel.cur_cab_preset_pitch - (-0.1)).abs() < 1e-3);
        let head = feel
            .cab_local_head_matrix(0.0)
            .expect("head matrix with preset");
        assert!((head.m[9] - (-0.4)).abs() < 1e-3);
        assert!((head.m[10] - (-0.05)).abs() < 1e-3);
        // Switching back to retail cabin clears preset immediately.
        feel.set_custom_cab_limits(None);
        assert!(feel.cur_cab_preset_offset.nearly_equal(Vec3::ZERO));
        assert_eq!(feel.cur_cab_preset_yaw, 0.0);
    }
}
