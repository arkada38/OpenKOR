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
    /// Enables retail `.avi` / `.bne` movie playback (intro, demo, in-game, end-game).
    pub enable_movies: bool,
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
            enable_movies: true,
            mp_port: DEFAULT_PORT,
            mp_send_rate_hz: DEFAULT_SEND_RATE_HZ,
        }
    }
}

/// Optional diagnostic Free Cam override (toggled with `F2`) that inspects the live world
/// without mutating `NativeWorldHost` camera or vehicle simulation state.
#[derive(Debug, Clone, Copy)]
pub struct FreeCamState {
    pub active: bool,
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub speed: f32,
}

impl Default for FreeCamState {
    fn default() -> Self {
        Self {
            active: false,
            pos: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            speed: 40.0,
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
    }

    #[must_use]
    pub fn view_matrix(&self) -> Mat3x4 {
        Mat3x4::translation(-self.pos)
            .mul_mat(&Mat3x4::rotation_z(-self.yaw))
            .mul_mat(&Mat3x4::rotation_x(-self.pitch))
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
}
