//! Pure-Rust startup configuration (`TRUCK.INI`) and autonomous startup
//! utilities migrated from `src/truck/startup.cpp` and `src/truck/world.cpp`.
//!
//! All file I/O routes through [`openkor_vfs::Vfs`] and [`openkor_formats::ini::IniDocument`],
//! keeping internal strings UTF-8 while preserving exact CP1251/Win32 INI parity.

use std::fmt;

use openkor_formats::cp1251::decode_cp1251;
use openkor_formats::ini::IniDocument;
use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::{PlacedObjRes160, SceneryCarRes156};
use openkor_math::{Mat3x4, Vec3, WORLD_MATHERR_PI};
use openkor_vfs::{Vfs, VfsError};

use crate::{arr3, ge_or_unordered, le_or_unordered, v3};

/// Retail `g_radToDeg` (`Ht2_Global_6735d0` = `0x42652ee1` = `57.29578f`).
pub const RAD_TO_DEG: f32 = f32::from_bits(0x4265_2ee1);

/// Retail `[CAR]` default friction coefficient (`g_su696bdc`).
pub const DEFAULT_FRICTION_COEFF: f32 = 1.4;
/// Retail `[CAR]` default steering sensitivity (`g_su696be0`).
pub const DEFAULT_STEERING_SENSE: f32 = 0.5;
/// Retail `[CAR]` default short flag (`g_su696bda`).
pub const DEFAULT_CAR_FLAG_SHORT: i16 = 1;
/// Retail `[CAR]` default road width reducement (`g_su696c44`).
pub const DEFAULT_ROAD_WIDTH_REDUCEMENT: f32 = 1.5;

/// Retail maximum linear speed for `check_object_still` (`0x447a0000` = `1000.0f`).
pub const STILL_MAX_SPEED: f32 = 1000.0;
/// Retail maximum angular speed for `check_object_still` (`0x42c80000` = `100.0f`).
pub const STILL_MAX_SPIN: f32 = 100.0;

/// Retail bus fare win threshold (`0x408f400000000000` = `1000.0`).
pub const BUS_FARE_WIN_THRESHOLD: f64 = 1000.0;

/// Retail world up basis vector (`Ht2_Global_702630` = `(0, 0, 1)`).
const WORLD_UP: Vec3 = Vec3::new(0.0, 0.0, 1.0);

/// Number of vehicle sound slots populated by `VehicleSounds_Find`.
pub const VEHICLE_SOUND_SLOT_COUNT: usize = 45;

/// Exact lookup order `(slot_index, sound_name)` matching `VehicleSounds_Find`
/// (`src/truck/startup.cpp:969-1028`).
///
/// Note that slot `31` deliberately looks up `"pssSound"` a second time (after
/// slot `27`), and if non-null replaces slot `31` with slot `28` (`"pss2Sound"`).
pub const VEHICLE_SOUND_LOOKUPS: [(usize, &str); VEHICLE_SOUND_SLOT_COUNT] = [
    (11, "explosSound"),
    (8, "startSound"),
    (9, "start0Sound"),
    (10, "stop_engSound"),
    (7, "shakeSound"),
    (0, "breakSound"),
    (1, "hitSound"),
    (2, "crash2Sound"),
    (3, "crash4aSound"),
    (4, "crash9Sound"),
    (5, "hitmeSound"),
    (6, "hitgrndSound"),
    (17, "hornSound"),
    (18, "bighornSound"),
    (19, "extcarSound"),
    (22, "helicopterSound"),
    (20, "stonesSound"),
    (21, "waterSound"),
    (12, "idleSound"),
    (13, "fullSound"),
    (14, "jidleSound"),
    (15, "jfullSound"),
    (16, "gearSound"),
    (23, "repairSound"),
    (24, "applauseSound"),
    (25, "carhornSound"),
    (26, "ovationSound"),
    (28, "pss2Sound"),
    (27, "pssSound"),
    (29, "antiradarSound"),
    (30, "startglochSound"),
    (31, "pssSound"),
    (32, "kriakSound"),
    (44, "squeakSound"),
    (33, "hit_gluh_fSound"),
    (34, "hit_gluh_mSound"),
    (35, "hit_gluh_rSound"),
    (36, "hit_gluh_squeakSound"),
    (37, "hit_def1Sound"),
    (38, "hit_def2Sound"),
    (39, "hit_def_faraSound"),
    (40, "hit_suspensionSound"),
    (41, "hit_signSound"),
    (42, "hit_ironpillarSound"),
    (43, "hit_bulletSound"),
];

/// Installation mode from `[INSTALL] mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum InstallMode {
    Minimal = 0,
    Medium = 1,
    Maximum = 2,
}

/// Typed errors returned while loading `TRUCK.INI` startup configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartupError {
    Io(String),
    MissingTchFile,
    InvalidIntToken {
        section: String,
        key: String,
        token: String,
    },
}

impl fmt::Display for StartupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "startup INI I/O error: {msg}"),
            Self::MissingTchFile => write!(f, "There is NO appointed tch_file in INI_FILE"),
            Self::InvalidIntToken {
                section,
                key,
                token,
            } => write!(f, "[{section}] {key}: invalid integer token '{token}'"),
        }
    }
}

impl std::error::Error for StartupError {}

impl From<VfsError> for StartupError {
    fn from(err: VfsError) -> Self {
        Self::Io(err.to_string())
    }
}

/// `[ENV]` startup options read by `Startup_ReadOptions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupEnvOptions {
    pub prn_joy: bool,
    pub prn_slave: bool,
    pub prn_dynamics: bool,
    pub prn_time_statistics: bool,
    pub joy_deadzone: i32,
}

impl Default for StartupEnvOptions {
    fn default() -> Self {
        Self {
            prn_joy: false,
            prn_slave: false,
            prn_dynamics: false,
            prn_time_statistics: false,
            joy_deadzone: -1,
        }
    }
}

/// `[CAR]` startup options read by `Startup_ReadSection`.
#[derive(Debug, Clone, PartialEq)]
pub struct StartupCarSection {
    pub tch_file: String,
    pub tch_path: String,
    pub f5f6f7: bool,
    pub friction_coeff: f32,
    pub steering_sense: f32,
    pub car_flag_short: i16,
    pub bolvan_show: bool,
    pub trace_road: bool,
    pub trace_veh: bool,
    pub mask_x_view0: [i32; 5],
    pub mask_y_view0: [i32; 5],
    pub mask_y_view1: [i32; 5],
    pub mask_y_tile: [i32; 5],
    pub road_width_reducement: f32,
    pub kmph: bool,
    pub asss: bool,
    pub asts: bool,
    pub asbs: bool,
    pub helicopters: bool,
    pub turn_head: bool,
    pub show_guilty: bool,
}

/// Complete startup configuration parsed from `TRUCK.INI`.
#[derive(Debug, Clone, PartialEq)]
pub struct StartupConfig {
    pub env: StartupEnvOptions,
    pub car: StartupCarSection,
    pub install_mode: InstallMode,
}

#[inline]
pub(crate) const fn is_c_space(b: u8) -> bool {
    b == b' ' || (b >= 9 && b <= 13)
}

/// Parses a C `strtol(buf, NULL, 0)` prefix clamped to 32-bit signed `i32`
/// (matching Windows/MSVC `long` range across all 4 target OSes).
fn parse_c_strtol_prefix(bytes: &[u8]) -> i32 {
    let (val, _) = parse_c_strtol_inner(bytes);
    val
}

/// Strict full-token C `strtol(word, &end, 0)` matching `Ini_ReadInts`
/// (`if (*end) Setup_Fatal(...)`).
pub(crate) fn parse_c_strtol_exact(word: &[u8]) -> Option<i32> {
    let (val, consumed) = parse_c_strtol_inner(word);
    if consumed == 0 || consumed != word.len() {
        return None;
    }
    Some(val)
}

/// Returns `(clamped_i32, bytes_consumed)`. `bytes_consumed == 0` when no
/// digits were parsed.
fn parse_c_strtol_inner(bytes: &[u8]) -> (i32, usize) {
    let mut i = 0;
    while i < bytes.len() && is_c_space(bytes[i]) {
        i += 1;
    }
    if i >= bytes.len() {
        return (0, 0);
    }
    let mut neg = false;
    if bytes[i] == b'-' {
        neg = true;
        i += 1;
    } else if bytes[i] == b'+' {
        i += 1;
    }

    let radix: u64 = if i < bytes.len() && bytes[i] == b'0' {
        if i + 2 < bytes.len()
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            && bytes[i + 2].is_ascii_hexdigit()
        {
            i += 2;
            16
        } else {
            8
        }
    } else {
        10
    };

    let limit = if neg {
        u64::from(i32::MIN.unsigned_abs())
    } else {
        i32::MAX as u64
    };

    let mut acc: u64 = 0;
    let mut saw_digit = false;
    let mut overflow = false;
    while i < bytes.len() {
        let Some(d) = decode_digit(bytes[i], radix) else {
            break;
        };
        saw_digit = true;
        if !overflow {
            let next = acc.saturating_mul(radix).saturating_add(d);
            if next > limit {
                overflow = true;
                acc = limit;
            } else {
                acc = next;
            }
        }
        i += 1;
    }

    if !saw_digit {
        return (0, 0);
    }
    let val = if neg {
        if overflow || acc >= u64::from(i32::MIN.unsigned_abs()) {
            i32::MIN
        } else {
            -(acc as i32)
        }
    } else if overflow || acc >= i32::MAX as u64 {
        i32::MAX
    } else {
        acc as i32
    };
    (val, i)
}

#[inline]
const fn decode_digit(b: u8, radix: u64) -> Option<u64> {
    let d = match b {
        b'0'..=b'9' => (b - b'0') as u64,
        b'a'..=b'f' => (b - b'a' + 10) as u64,
        b'A'..=b'F' => (b - b'A' + 10) as u64,
        _ => return None,
    };
    if d < radix { Some(d) } else { None }
}

fn ini_opt_is_on(doc: &IniDocument, section: &[u8], key: &[u8], default_on: bool) -> bool {
    match doc.get_bytes(section, key) {
        Some(raw) => {
            let truncated = &raw[..raw.len().min(15)];
            truncated == b"on"
        }
        None => default_on,
    }
}

pub(crate) fn ini_read_int(doc: &IniDocument, section: &[u8], key: &[u8], default: i32) -> i32 {
    let Some(raw) = doc.get_bytes(section, key) else {
        return default;
    };
    let truncated = &raw[..raw.len().min(95)];
    if truncated.is_empty() || truncated[0] == b'N' {
        return default;
    }
    parse_c_strtol_prefix(truncated)
}

fn ini_read_ints<const N: usize>(
    doc: &IniDocument,
    section: &[u8],
    key: &[u8],
    fill: i32,
) -> Result<[i32; N], StartupError> {
    let mut out = [fill; N];
    let Some(raw) = doc.get_bytes(section, key) else {
        return Ok(out);
    };
    let line = &raw[..raw.len().min(99)];
    if line == b"off" {
        return Ok(out);
    }

    let mut pos = 0;
    for slot in &mut out {
        while pos < line.len() && is_c_space(line[pos]) {
            pos += 1;
        }
        if pos >= line.len() {
            continue;
        }
        let start = pos;
        while pos < line.len() && !is_c_space(line[pos]) {
            pos += 1;
        }
        let word = &line[start..pos];
        if word[0] == b'#' {
            continue;
        }
        let Some(v) = parse_c_strtol_exact(word) else {
            return Err(StartupError::InvalidIntToken {
                section: decode_cp1251(section),
                key: decode_cp1251(key),
                token: decode_cp1251(word),
            });
        };
        *slot = v;
    }
    Ok(out)
}

/// Parses `[INSTALL] mode` from an [`IniDocument`], matching Win32 default
/// `"minimal"` (`InstallMode::Minimal`) when the key or file is absent.
#[must_use]
pub fn parse_install_mode_doc(doc: &IniDocument) -> InstallMode {
    let raw = doc.get_bytes(b"INSTALL", b"mode").unwrap_or(b"minimal");
    let truncated = &raw[..raw.len().min(29)];
    if truncated == b"minimal" {
        InstallMode::Minimal
    } else if truncated == b"medium" {
        InstallMode::Medium
    } else {
        InstallMode::Maximum
    }
}

/// Parses `[INSTALL] mode` from raw INI bytes.
#[must_use]
pub fn parse_install_mode_bytes(bytes: &[u8]) -> InstallMode {
    let doc = IniDocument::parse(bytes);
    parse_install_mode_doc(&doc)
}

/// Reads `[INSTALL] mode` from any [`Vfs`], returning [`InstallMode::Minimal`]
/// if the file or key does not exist (matching Win32 `GetPrivateProfileStringA`
/// default `"minimal"`).
#[must_use]
pub fn load_install_mode_from_vfs(vfs: &dyn Vfs, path: &str) -> InstallMode {
    match IniDocument::read_from_vfs(vfs, path) {
        Ok(doc) => parse_install_mode_doc(&doc),
        Err(_) => InstallMode::Minimal,
    }
}

impl StartupConfig {
    /// Reads and parses `TRUCK.INI` from any [`Vfs`].
    pub fn load_from_vfs(vfs: &dyn Vfs, path: &str) -> Result<Self, StartupError> {
        let raw = vfs.read(path)?;
        Self::parse_bytes(&raw)
    }

    /// Parses raw `TRUCK.INI` bytes into [`StartupConfig`].
    pub fn parse_bytes(bytes: &[u8]) -> Result<Self, StartupError> {
        let doc = IniDocument::parse(bytes);
        Self::from_ini(&doc)
    }

    /// Extracts [`StartupConfig`] from an already-parsed [`IniDocument`].
    pub fn from_ini(doc: &IniDocument) -> Result<Self, StartupError> {
        let env = StartupEnvOptions {
            prn_joy: ini_opt_is_on(doc, b"ENV", b"prn_joy", false),
            prn_slave: ini_opt_is_on(doc, b"ENV", b"prn_slave", false),
            prn_dynamics: ini_opt_is_on(doc, b"ENV", b"prn_dynamics", false),
            prn_time_statistics: ini_opt_is_on(doc, b"ENV", b"prn_time_statistics", false),
            joy_deadzone: ini_read_int(doc, b"ENV", b"joydeadzone", -1),
        };

        let raw_tch = doc
            .get_bytes(b"CAR", b"tch_file")
            .ok_or(StartupError::MissingTchFile)?;
        let tch_trunc = &raw_tch[..raw_tch.len().min(69)];
        if tch_trunc == b"$$$.$$$" {
            return Err(StartupError::MissingTchFile);
        }
        let tch_file = decode_cp1251(tch_trunc);
        let tch_path = format!(".\\{tch_file}");

        let car = StartupCarSection {
            tch_file,
            tch_path,
            f5f6f7: ini_opt_is_on(doc, b"CAR", b"f5f6f7", false),
            friction_coeff: DEFAULT_FRICTION_COEFF,
            steering_sense: DEFAULT_STEERING_SENSE,
            car_flag_short: DEFAULT_CAR_FLAG_SHORT,
            bolvan_show: ini_opt_is_on(doc, b"CAR", b"bolvan_show", false),
            trace_road: ini_opt_is_on(doc, b"CAR", b"trace_road", false),
            trace_veh: ini_opt_is_on(doc, b"CAR", b"trace_veh", false),
            mask_x_view0: ini_read_ints(doc, b"CAR", b"maskXview0", 0)?,
            mask_y_view0: ini_read_ints(doc, b"CAR", b"maskYview0", 10)?,
            mask_y_view1: ini_read_ints(doc, b"CAR", b"maskYview1", 380)?,
            mask_y_tile: ini_read_ints(doc, b"CAR", b"maskYtile", 430)?,
            road_width_reducement: DEFAULT_ROAD_WIDTH_REDUCEMENT,
            kmph: ini_opt_is_on(doc, b"CAR", b"kmph", true),
            asss: ini_opt_is_on(doc, b"CAR", b"ASSS", false),
            asts: ini_opt_is_on(doc, b"CAR", b"ASTS", false),
            asbs: ini_opt_is_on(doc, b"CAR", b"ASBS", false),
            helicopters: ini_opt_is_on(doc, b"CAR", b"helicopters", true),
            turn_head: ini_opt_is_on(doc, b"CAR", b"turnHead", false),
            show_guilty: ini_opt_is_on(doc, b"CAR", b"show_guilty", false),
        };

        let install_mode = parse_install_mode_doc(doc);
        Ok(Self {
            env,
            car,
            install_mode,
        })
    }
}

// ---------------------------------------------------------------------------
// Pure startup utilities

/// Joins the prefix of `drive_b` (up to its first `'\\'`) with the suffix of
/// `path_a` (starting at its first `'\\'`), operating on raw CP1251-safe bytes
/// to match `St_Path_Join` (`src/truck/startup.cpp:148`).
#[must_use]
pub fn st_path_join_bytes(path_a: &[u8], drive_b: &[u8]) -> Vec<u8> {
    let b_end = drive_b
        .iter()
        .position(|&c| c == b'\\')
        .unwrap_or(drive_b.len());
    let a_start = path_a
        .iter()
        .position(|&c| c == b'\\')
        .unwrap_or(path_a.len());
    let mut out = Vec::with_capacity(b_end + (path_a.len() - a_start));
    out.extend_from_slice(&drive_b[..b_end]);
    out.extend_from_slice(&path_a[a_start..]);
    out
}

/// UTF-8 wrapper around [`st_path_join_bytes`].
#[must_use]
pub fn st_path_join(path_a: &str, drive_b: &str) -> String {
    let b_end = drive_b.find('\\').unwrap_or(drive_b.len());
    let a_start = path_a.find('\\').unwrap_or(path_a.len());
    let mut out = String::with_capacity(b_end + (path_a.len() - a_start));
    out.push_str(&drive_b[..b_end]);
    out.push_str(&path_a[a_start..]);
    out
}

/// Builds the 360-entry sine lookup table matching `Startup_InitTables`
/// (`src/truck/startup.cpp:904`).
#[must_use]
pub fn build_sin_table_360() -> [f32; 360] {
    let mut table = [0.0_f32; 360];
    let tau = WORLD_MATHERR_PI + WORLD_MATHERR_PI;
    for (i, slot) in table.iter_mut().enumerate() {
        *slot = ((i as f64) * tau / 360.0).sin() as f32;
    }
    table
}

/// Evaluates the 360-degree sine table for `angle_rad`, matching `Table360_At`
/// (`src/truck/world.cpp:80`). Non-finite angles
/// return `0.0` (matching x86 `__ftol(NaN) == i32::MIN < 0`).
#[must_use]
pub fn table360_at(table: &[f32; 360], angle_rad: f32) -> f32 {
    let deg = f64::from(angle_rad) * f64::from(RAD_TO_DEG);
    if !deg.is_finite() {
        return 0.0;
    }
    let idx = deg as i32;
    if !(0..360).contains(&idx) {
        return 0.0;
    }
    table[idx as usize]
}

/// Divides each component of `v` by `k` in `f64` and rounds to `f32`,
/// matching `Vec3_DivScalar` (`src/truck/startup.cpp:1115`).
#[must_use]
pub fn vec3_div_scalar(v: [f32; 3], k: f32) -> [f32; 3] {
    let kd = f64::from(k);
    [
        (f64::from(v[0]) / kd) as f32,
        (f64::from(v[1]) / kd) as f32,
        (f64::from(v[2]) / kd) as f32,
    ]
}

/// Computes the startup main-window viewport `[left, top, right, bottom]`
/// matching `App_Start` (`src/truck/startup.cpp:1490-1512`).
#[must_use]
pub fn startup_window_rect(width: i32, height: i32) -> [i32; 4] {
    let mut top = 90;
    let mut bottom = 390;
    if height < 480 {
        top = (480 - height) / 2;
        bottom = top + 300;
        if top < 0 {
            top = 0;
        }
        if bottom > height {
            bottom = height;
        }
    }
    [0, top, width, bottom]
}

/// Inputs for advancing a sprite-sheet scene texture (`SceneTexture_Advance`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneTextureStepInput {
    pub elapsed: f32,
    pub frame_period_bits: u32,
    pub cur_frame: i32,
    pub frame_count: i32,
    pub flags: i32,
    pub duration: f32,
    pub frame_dt: f64,
}

/// Result of advancing a sprite-sheet scene texture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneTextureStepOutput {
    pub frame_idx: i32,
    pub expired: bool,
    pub next_elapsed: f32,
}

/// Advances a scene texture animation frame, matching `SceneTexture_Advance`
/// (`src/truck/startup.cpp:275`) while guarding
/// `frame_count <= 0` and `(i32::MIN, -1)` against panics.
#[must_use]
pub fn scene_texture_advance(input: SceneTextureStepInput) -> SceneTextureStepOutput {
    let period = f32::from_bits(input.frame_period_bits);
    let raw_frame =
        (f64::from(input.elapsed) / f64::from(period) + f64::from(input.cur_frame)) as i32;
    let frame_idx = if input.frame_count <= 0 {
        0
    } else if (input.flags & 1) != 0 {
        if raw_frame >= input.frame_count {
            input.frame_count - 1
        } else {
            raw_frame
        }
    } else {
        raw_frame.wrapping_rem(input.frame_count)
    };
    let expired = input.elapsed > input.duration;
    let next_elapsed = if expired {
        input.elapsed
    } else {
        (input.frame_dt + f64::from(input.elapsed)) as f32
    };
    SceneTextureStepOutput {
        frame_idx,
        expired,
        next_elapsed,
    }
}

/// Encoded resource payload generated by [`net_create_by_id_payload`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NetCreatePayload {
    Class2SceneryCar {
        res_id: i32,
        payload: [u8; 156],
    },
    Class3PlacedObj {
        res_id: i32,
        code: [u8; 3],
        payload: [u8; 160],
    },
}

pub(crate) fn copy_c_field_31(src: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let end = src
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(src.len())
        .min(31);
    out[..end].copy_from_slice(&src[..end]);
    out
}

/// Builds the 156-byte (class 2) or 160-byte (class 3) creation resource
/// payload matching `Net_CreateById` (`src/truck/startup.cpp:315`,
/// ), operating on CP1251 bytes and reusing
/// `openkor_formats::wire::truck` codecs.
#[must_use]
pub fn net_create_by_id_payload(
    id: i32,
    extra: i32,
    state: [f32; 12],
    room_name: &[u8],
    model_name: &[u8],
    type_class5: i32,
    car_type_count: i32,
) -> Option<NetCreatePayload> {
    let low = id % 1000;
    let cls = id / 100_000;
    let mid = (id % 100_000) / 1000;
    if cls == 2 {
        let msg = SceneryCarRes156 {
            car_type_num: mid,
            sub_id: low,
            flags8: 1,
            state12: 0,
            extra16: extra,
            vel: [0.0; 3],
            ang_vel: [0.0; 3],
            mat: state,
            room_name: copy_c_field_31(room_name),
            model_name: copy_c_field_31(model_name),
        };
        let encoded = msg.to_bytes();
        let mut payload = [0u8; 156];
        payload.copy_from_slice(&encoded);
        return Some(NetCreatePayload::Class2SceneryCar {
            res_id: id,
            payload,
        });
    }
    if cls != 3 {
        return None;
    }

    let oid = low + 300_000;
    let mut msg = PlacedObjRes160 {
        type_idx: if type_class5 < car_type_count {
            type_class5
        } else {
            0
        },
        kind: 11,
        other_id: 0,
        field12: 1,
        field16: extra,
        vel: [0.0; 3],
        ang_vel: [0.0; 3],
        mat: state,
        param92: 0,
        room_name: copy_c_field_31(room_name),
        obj_name: copy_c_field_31(b"k50"),
    };
    msg.set_radius_or_speed(600.0);
    let encoded = msg.to_bytes();
    let mut payload = [0u8; 160];
    payload.copy_from_slice(&encoded);

    let room_len = room_name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(room_name.len());
    let mut code = [0u8; 3];
    if room_len > 5 {
        let copy_len = (room_len - 5).min(2);
        code[..copy_len].copy_from_slice(&room_name[5..5 + copy_len]);
    }
    Some(NetCreatePayload::Class3PlacedObj {
        res_id: oid,
        code,
        payload,
    })
}

/// Returns `true` when linear and angular velocities are within retail still
/// thresholds (`!(len(vel) > 1000.0f) && !(len(ang_vel) > 100.0f)`), matching
/// `Ld_Still` (`src/truck/startup.cpp:1190`).
#[must_use]
pub fn check_object_still(vel: [f32; 3], ang_vel: [f32; 3]) -> bool {
    let speed = v3(vel).length();
    let spin = v3(ang_vel).length();
    le_or_unordered(speed, f64::from(STILL_MAX_SPEED))
        && le_or_unordered(spin, f64::from(STILL_MAX_SPIN))
}

/// Slope push velocity and angular velocity returned by [`tree_box_slope_impulse`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeBoxImpulse {
    pub linear_vel: [f32; 3],
    pub angular_vel: [f32; 3],
}

/// Computes the initial linear and angular push applied to a tree box spawned
/// on sloped ground, matching `TreeBox_CreateHost` (`src/truck/startup.cpp:1644-1670`).
#[must_use]
pub fn tree_box_slope_impulse(
    vel: [f32; 3],
    ground_normal: [f32; 3],
    inv_mat: &Mat3x4,
) -> Option<TreeBoxImpulse> {
    let v = v3(vel);
    let d = v3(ground_normal);
    let lv = v.length();
    let len = lv as f32;
    if le_or_unordered(lv, 0.0) {
        return None;
    }

    let c0 = f64::from(v.z) * f64::from(d.y) - f64::from(d.z) * f64::from(v.y);
    let c1 = f64::from(d.z) * f64::from(v.x) - f64::from(v.z) * f64::from(d.x);
    let c2 = f64::from(v.y) * f64::from(d.x) - f64::from(d.y) * f64::from(v.x);
    let e = Vec3::new(
        (c1 * f64::from(d.z) - c2 * f64::from(d.y)) as f32,
        (c2 * f64::from(d.x) - f64::from(d.z) * c0) as f32,
        (f64::from(d.y) * c0 - c1 * f64::from(d.x)) as f32,
    );
    let n = e.normalized();

    const K20: f32 = f32::from_bits(0x3e4c_cccd); // 0.2f
    let g = Vec3::new(
        (f64::from(WORLD_UP.x) * f64::from(K20)) as f32,
        (f64::from(WORLD_UP.y) * f64::from(K20)) as f32,
        (f64::from(WORLD_UP.z) * f64::from(K20)) as f32,
    );
    let h = Vec3::new(
        (f64::from(g.x) + f64::from(n.x)) as f32,
        (f64::from(g.y) + f64::from(n.y)) as f32,
        (f64::from(g.z) + f64::from(n.z)) as f32,
    );
    let hn = h.normalized();
    let k = Vec3::new(
        (f64::from(len) * f64::from(hn.x)) as f32,
        (f64::from(len) * f64::from(hn.y)) as f32,
        (f64::from(len) * f64::from(hn.z)) as f32,
    );
    let linear = Vec3::new(
        (f64::from(k.x) * f64::from(K20)) as f32,
        (f64::from(k.y) * f64::from(K20)) as f32,
        (f64::from(k.z) * f64::from(K20)) as f32,
    );
    let m = Vec3::new(
        (f64::from(n.y) * f64::from(d.z) - f64::from(n.z) * f64::from(d.y)) as f32,
        (f64::from(n.z) * f64::from(d.x) - f64::from(d.z) * f64::from(n.x)) as f32,
        (f64::from(d.y) * f64::from(n.x) - f64::from(n.y) * f64::from(d.x)) as f32,
    );
    let w = m.scale(len).scale(0.01_f32);
    let rw = w.transform_dir(inv_mat);

    Some(TreeBoxImpulse {
        linear_vel: arr3(linear),
        angular_vel: arr3(rw),
    })
}

/// Outcome of a bus fare credit matching `Bus_OnFare` (`src/truck/startup.cpp:1709`,
/// ).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BusFareOutcome {
    pub new_money: f64,
    pub money_int: i32,
    pub game_won: bool,
    pub msg_953: [u8; 5],
    /// Only sent when `game_won` is `true`; preserves retail `buf[1..3]` carrying
    /// the low two bytes of `money_int`.
    pub msg_952: [u8; 3],
}

/// Applies `amount` to `current_money` for `player_idx` and constructs the
/// exact retail network payloads (`953` always, `952` when `!(new_money < 1000.0)`).
#[must_use]
pub fn bus_on_fare_step(player_idx: i32, current_money: f64, amount: f64) -> BusFareOutcome {
    let new_money = current_money + amount;
    let game_won = ge_or_unordered(new_money, BUS_FARE_WIN_THRESHOLD);
    let money_int = new_money as i32;
    let t_le = money_int.to_le_bytes();
    let msg_953 = [player_idx as u8, t_le[0], t_le[1], t_le[2], t_le[3]];
    let msg_952 = [3, t_le[0], t_le[1]];
    BusFareOutcome {
        new_money,
        money_int,
        game_won,
        msg_953,
        msg_952,
    }
}

/// Resolves all 45 vehicle sound slots in the exact retail lookup order and
/// applies the 5 retail fallbacks (`22<-19`, `29<-17`, `30<-24`,
/// `31<-(present ? 28 : None)`, `32<-23`), matching `VehicleSounds_Find`.
pub fn resolve_vehicle_sounds<T: Copy>(
    mut lookup: impl FnMut(&str) -> Option<T>,
) -> [Option<T>; VEHICLE_SOUND_SLOT_COUNT] {
    let mut slots: [Option<T>; VEHICLE_SOUND_SLOT_COUNT] = [None; VEHICLE_SOUND_SLOT_COUNT];
    for &(slot, name) in &VEHICLE_SOUND_LOOKUPS {
        slots[slot] = lookup(name);
        match slot {
            22 if slots[22].is_none() => slots[22] = slots[19],
            29 if slots[29].is_none() => slots[29] = slots[17],
            30 if slots[30].is_none() => slots[30] = slots[24],
            31 if slots[31].is_some() => slots[31] = slots[28],
            32 if slots[32].is_none() => slots[32] = slots[23],
            _ => {}
        }
    }
    slots
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use openkor_vfs::HostFs;

    use super::*;

    #[test]
    fn parse_startup_defaults_and_flags() {
        let ini = b"[CAR]\ntch_file=truck2.tch\n";
        let cfg = StartupConfig::parse_bytes(ini).expect("valid minimal ini");
        assert!(!cfg.env.prn_joy);
        assert!(!cfg.env.prn_slave);
        assert!(!cfg.env.prn_dynamics);
        assert!(!cfg.env.prn_time_statistics);
        assert_eq!(cfg.env.joy_deadzone, -1);

        assert_eq!(cfg.car.tch_file, "truck2.tch");
        assert_eq!(cfg.car.tch_path, ".\\truck2.tch");
        assert!(!cfg.car.f5f6f7);
        assert_eq!(cfg.car.friction_coeff, 1.4);
        assert_eq!(cfg.car.steering_sense, 0.5);
        assert_eq!(cfg.car.car_flag_short, 1);
        assert_eq!(cfg.car.road_width_reducement, 1.5);
        assert_eq!(cfg.car.mask_x_view0, [0; 5]);
        assert_eq!(cfg.car.mask_y_view0, [10; 5]);
        assert_eq!(cfg.car.mask_y_view1, [380; 5]);
        assert_eq!(cfg.car.mask_y_tile, [430; 5]);
        assert!(cfg.car.kmph);
        assert!(cfg.car.helicopters);
        assert!(!cfg.car.asss);
        assert!(!cfg.car.turn_head);
        // Missing [INSTALL] mode defaults to Minimal (0) matching Win32 "minimal"
        assert_eq!(cfg.install_mode, InstallMode::Minimal);
    }

    #[test]
    fn parse_startup_missing_or_sentinel_tch_file_errors() {
        assert_eq!(
            StartupConfig::parse_bytes(b"[ENV]\nprn_joy=on\n"),
            Err(StartupError::MissingTchFile)
        );
        assert_eq!(
            StartupConfig::parse_bytes(b"[CAR]\ntch_file=$$$.$$$\n"),
            Err(StartupError::MissingTchFile)
        );
    }

    #[test]
    fn parse_joydeadzone_edge_cases() {
        let mk = |v: &str| format!("[ENV]\njoydeadzone={v}\n[CAR]\ntch_file=a.tch\n");
        assert_eq!(
            StartupConfig::parse_bytes(mk("N").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            -1
        );
        assert_eq!(
            StartupConfig::parse_bytes(mk("None").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            -1
        );
        assert_eq!(
            StartupConfig::parse_bytes(mk("").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            -1
        );
        // Lowercase 'n' does NOT match uppercase 'N' sentinel -> strtol -> 0
        assert_eq!(
            StartupConfig::parse_bytes(mk("n").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            0
        );
        // Permissive prefix parsing stops at non-digit
        assert_eq!(
            StartupConfig::parse_bytes(mk("12abc").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            12
        );
        assert_eq!(
            StartupConfig::parse_bytes(mk("0x10;comment").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            16
        );
        assert_eq!(
            StartupConfig::parse_bytes(mk("012").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            10
        );
        // Overflow clamps to i32::MAX / i32::MIN
        assert_eq!(
            StartupConfig::parse_bytes(mk("9999999999999").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            i32::MAX
        );
        assert_eq!(
            StartupConfig::parse_bytes(mk("-9999999999999").as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            i32::MIN
        );
        // 95-byte cap: "0x" + 92 zeros + "79" truncates to 95 bytes ("0x00..07" -> 7, not 0x79)
        let padded = format!("0x{}79", "0".repeat(92));
        assert_eq!(
            StartupConfig::parse_bytes(mk(&padded).as_bytes())
                .unwrap()
                .env
                .joy_deadzone,
            7
        );
    }

    #[test]
    fn parse_mask_arrays_hash_continue_and_octal_rejection() {
        // '#' skips only that single slot k and continues reading subsequent slots
        let ini =
            b"[CAR]\ntch_file=t.tch\nmaskXview0=1 #skip 0x10 -010 5\nmaskYview0=off\nmaskYview1=\n";
        let cfg = StartupConfig::parse_bytes(ini).unwrap();
        assert_eq!(cfg.car.mask_x_view0, [1, 0, 16, -8, 5]);
        assert_eq!(cfg.car.mask_y_view0, [10; 5]);
        assert_eq!(cfg.car.mask_y_view1, [380; 5]);

        // Strict C strtol base-0 rejects "08" (invalid octal), "0x", "+", "12abc"
        for bad in ["08", "0x", "+", "12abc"] {
            let src = format!("[CAR]\ntch_file=t.tch\nmaskXview0=1 {bad} 3\n");
            let err = StartupConfig::parse_bytes(src.as_bytes()).unwrap_err();
            assert_eq!(
                err,
                StartupError::InvalidIntToken {
                    section: "CAR".to_string(),
                    key: "maskXview0".to_string(),
                    token: bad.to_string(),
                }
            );
        }
    }

    #[test]
    fn parse_install_mode_variants() {
        assert_eq!(parse_install_mode_bytes(b""), InstallMode::Minimal);
        assert_eq!(
            parse_install_mode_bytes(b"[INSTALL]\nmode=minimal\n"),
            InstallMode::Minimal
        );
        assert_eq!(
            parse_install_mode_bytes(b"[INSTALL]\nmode=medium\n"),
            InstallMode::Medium
        );
        assert_eq!(
            parse_install_mode_bytes(b"[INSTALL]\nmode=maximum\n"),
            InstallMode::Maximum
        );
        assert_eq!(
            parse_install_mode_bytes(b"[INSTALL]\nmode=\n"),
            InstallMode::Maximum
        );
        assert_eq!(
            parse_install_mode_bytes(b"[INSTALL]\nmode=MINIMAL\n"),
            InstallMode::Maximum
        );
    }

    #[test]
    fn retail_truck_ini_if_present() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("truck.ini").is_file() {
            return;
        }
        let vfs = HostFs::with_root(&game_dir);
        let cfg = StartupConfig::load_from_vfs(&vfs, "truck.ini").expect("retail truck.ini");
        assert_eq!(cfg.car.tch_file, "truck2.tch");
        assert_eq!(cfg.car.tch_path, ".\\truck2.tch");
        assert_eq!(cfg.car.mask_x_view0, [0, 0, -30, 0, 0]);
        assert_eq!(cfg.car.mask_y_view0, [0, 0, 44, 0, 0]);
        assert_eq!(cfg.car.mask_y_view1, [350, 400, 250, 400, 370]);
        assert_eq!(cfg.car.mask_y_tile, [540, 500, 460, 500, 540]);
        assert!(cfg.car.kmph);
        assert!(cfg.car.helicopters);
        assert_eq!(cfg.install_mode, InstallMode::Maximum);
    }

    #[test]
    fn st_path_join_ascii_and_cp1251() {
        assert_eq!(st_path_join("C:\\game\\data", "D:\\"), "D:\\game\\data");
        assert_eq!(st_path_join("relative", "E:\\"), "E:");
        assert_eq!(st_path_join("\\tail", "F:"), "F:\\tail");
        // CP1251 non-UTF8 bytes survive untouched
        let a = b"C:\\\xcf\xf3\xf2\xfc";
        let b = b"D:\\";
        assert_eq!(st_path_join_bytes(a, b), b"D:\\\xcf\xf3\xf2\xfc");
    }

    #[test]
    fn sin_table_and_table360_edge_cases() {
        let mut table = build_sin_table_360();
        assert_eq!(table[0], 0.0);
        assert!((table[90] - 1.0).abs() < 1e-6);
        assert!(table[180].abs() < 1e-6);
        assert!((table[270] + 1.0).abs() < 1e-6);

        // Put non-zero sentinel at index 0 to catch NaN -> 0 bugs
        table[0] = 0.75;
        assert_eq!(table360_at(&table, f32::NAN), 0.0);
        assert_eq!(table360_at(&table, f32::INFINITY), 0.0);
        assert_eq!(table360_at(&table, f32::NEG_INFINITY), 0.0);
        assert_eq!(table360_at(&table, -0.001), 0.75);
        assert_eq!(table360_at(&table, -1.0 / RAD_TO_DEG - 1e-4), 0.0);
        assert_eq!(table360_at(&table, 360.0 / RAD_TO_DEG + 1e-3), 0.0);
    }

    #[test]
    fn scene_texture_advance_modes_and_guards() {
        let period = 0.1_f32.to_bits();
        // Loop mode
        let s = scene_texture_advance(SceneTextureStepInput {
            elapsed: 0.55,
            frame_period_bits: period,
            cur_frame: 2,
            frame_count: 5,
            flags: 0,
            duration: 2.0,
            frame_dt: 0.05,
        });
        assert_eq!(s.frame_idx, 2); // (5 + 2) % 5
        assert!(!s.expired);
        assert!((s.next_elapsed - 0.60).abs() < 1e-6);

        // One-shot clamp + expired
        let s2 = scene_texture_advance(SceneTextureStepInput {
            elapsed: 3.0,
            frame_period_bits: period,
            cur_frame: 0,
            frame_count: 4,
            flags: 1,
            duration: 2.0,
            frame_dt: 0.1,
        });
        assert_eq!(s2.frame_idx, 3);
        assert!(s2.expired);
        assert_eq!(s2.next_elapsed, 3.0);

        // Zero / negative frame count guard (must not panic)
        let s3 = scene_texture_advance(SceneTextureStepInput {
            elapsed: 1.0,
            frame_period_bits: period,
            cur_frame: 0,
            frame_count: 0,
            flags: 0,
            duration: 2.0,
            frame_dt: 0.1,
        });
        assert_eq!(s3.frame_idx, 0);
        let s4 = scene_texture_advance(SceneTextureStepInput {
            elapsed: 0.0,
            frame_period_bits: period,
            cur_frame: i32::MIN,
            frame_count: -1,
            flags: 0,
            duration: 1.0,
            frame_dt: 0.1,
        });
        assert_eq!(s4.frame_idx, 0);
    }

    #[test]
    fn net_create_by_id_class2_class3_and_other() {
        let mut mat = [0.0_f32; 12];
        mat[0] = 1.0;
        mat[4] = 1.0;
        mat[8] = 1.0;
        mat[9] = 10.0;

        let p2 = net_create_by_id_payload(205_017, 9, mat, b"room_01", b"PBmwM5", 4, 43).unwrap();
        let NetCreatePayload::Class2SceneryCar { res_id, payload } = p2 else {
            panic!("expected class 2");
        };
        assert_eq!(res_id, 205_017);
        let dec2 = SceneryCarRes156::decode_exact(&payload).unwrap();
        assert_eq!(dec2.car_type_num, 5);
        assert_eq!(dec2.sub_id, 17);
        assert_eq!(dec2.flags8, 1);
        assert_eq!(dec2.extra16, 9);
        assert_eq!(&dec2.room_name[..7], b"room_01");
        assert_eq!(&dec2.model_name[..6], b"PBmwM5");

        let p3 =
            net_create_by_id_payload(300_042, 7, mat, b"room_AB_x", b"ignored", 40, 43).unwrap();
        let NetCreatePayload::Class3PlacedObj {
            res_id,
            code,
            payload,
        } = p3
        else {
            panic!("expected class 3");
        };
        assert_eq!(res_id, 300_042);
        assert_eq!(code, *b"AB\0");
        let dec3 = PlacedObjRes160::decode_exact(&payload).unwrap();
        assert_eq!(dec3.type_idx, 40);
        assert_eq!(dec3.kind, 11);
        assert_eq!(dec3.radius_or_speed(), 600.0);
        assert_eq!(&dec3.obj_name[..3], b"k50");

        // Short room_name must not panic
        let p3_short = net_create_by_id_payload(300_001, 0, mat, b"ab", b"", 50, 43).unwrap();
        let NetCreatePayload::Class3PlacedObj { code, payload, .. } = p3_short else {
            panic!("expected class 3");
        };
        assert_eq!(code, [0, 0, 0]);
        let dec3s = PlacedObjRes160::decode_exact(&payload).unwrap();
        assert_eq!(dec3s.type_idx, 0);

        assert!(net_create_by_id_payload(100_001, 0, mat, b"r", b"m", 0, 43).is_none());
    }

    #[test]
    fn check_object_still_and_tree_box_impulse() {
        assert!(check_object_still([1000.0, 0.0, 0.0], [0.0, 100.0, 0.0]));
        assert!(!check_object_still([1000.1, 0.0, 0.0], [0.0, 0.0, 0.0]));
        assert!(!check_object_still([0.0, 0.0, 0.0], [0.0, 0.0, 100.1]));
        // Retail `!(len > limit)` returns true on NaN
        assert!(check_object_still([f32::NAN, 0.0, 0.0], [0.0; 3]));

        let ident = Mat3x4::IDENTITY;
        assert!(tree_box_slope_impulse([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], &ident).is_none());
        let imp = tree_box_slope_impulse([10.0, 0.0, 0.0], [0.0, 0.0, 1.0], &ident).unwrap();
        // Projected along +X + 0.2*Z, normalized, scaled by 10 * 0.2 = 2
        assert!(imp.linear_vel[0] > 1.9 && imp.linear_vel[2] > 0.3);
        assert!(imp.angular_vel[1].abs() > 0.05);
    }

    #[test]
    fn bus_on_fare_retains_low_bytes_in_msg_952() {
        let b1 = bus_on_fare_step(2, 400.0, 150.0);
        assert!(!b1.game_won);
        assert_eq!(b1.new_money, 550.0);
        assert_eq!(b1.msg_953, [2, 0x26, 0x02, 0x00, 0x00]);

        let b2 = bus_on_fare_step(1, 900.0, 100.0);
        assert!(b2.game_won);
        assert_eq!(b2.money_int, 1000);
        assert_eq!(b2.msg_953, [1, 0xE8, 0x03, 0x00, 0x00]);
        assert_eq!(b2.msg_952, [3, 0xE8, 0x03]);
    }

    #[test]
    fn vehicle_sounds_fallbacks_and_exact_order() {
        let mut seen = Vec::new();
        let resolved = resolve_vehicle_sounds(|name| {
            seen.push(name.to_string());
            match name {
                "extcarSound" => Some(190u32),
                "hornSound" => Some(170u32),
                "applauseSound" => Some(240u32),
                "repairSound" => Some(230u32),
                "pss2Sound" => Some(280u32),
                "pssSound" => Some(270u32),
                _ => None,
            }
        });
        assert_eq!(seen.len(), 45);
        assert_eq!(seen[0], "explosSound");
        assert_eq!(seen[44], "hit_bulletSound");
        // Missing fallback targets inherit their fallbacks
        assert_eq!(resolved[22], Some(190)); // helicopter -> extcar
        assert_eq!(resolved[29], Some(170)); // antiradar -> horn
        assert_eq!(resolved[30], Some(240)); // startgloch -> applause
        assert_eq!(resolved[31], Some(280)); // pss present -> pss2
        assert_eq!(resolved[32], Some(230)); // kriak -> repair

        // When pssSound is absent, slot 31 remains None even if pss2Sound exists
        let resolved2 = resolve_vehicle_sounds(|name| {
            if name == "pss2Sound" {
                Some(280u32)
            } else {
                None
            }
        });
        assert_eq!(resolved2[28], Some(280));
        assert_eq!(resolved2[31], None);
    }

    #[test]
    fn startup_window_rect_and_vec3_div() {
        assert_eq!(startup_window_rect(1024, 768), [0, 90, 1024, 390]);
        assert_eq!(startup_window_rect(640, 400), [0, 40, 640, 340]);
        assert_eq!(startup_window_rect(320, 200), [0, 140, 320, 200]);
        assert_eq!(vec3_div_scalar([6.0, -9.0, 3.0], 3.0), [2.0, -3.0, 1.0]);
    }
}
