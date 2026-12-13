//! Pure-Rust headless weather simulation engine (`WEATHER.INI`, zone blending,
//! time-of-day clock, sky/fog/lights/16 switches, daylight, water waves, and
//! windscreen/flake/sheet-anim/sun-flare kinematics).
//!
//! Preserves 1:1 original parity (`src/truck/weather.cpp`).

use openkor_formats::ini::IniDocument;
use openkor_formats::wire::truck::Pl1TimeStream;
use openkor_math::{Mat3x4, safe_sqrt};
use openkor_vfs::{Vfs, VfsError};

use crate::ids::WEATHER_PRESET_COUNT;
use crate::{ge_or_unordered, gt_or_unordered, lt_or_unordered, v3};

// ---------------------------------------------------------------------------
// Retail IEEE-754 constants (exact bit patterns from / `weather.cpp`)

pub const TWO_PI_RETAIL: f64 = f64::from_bits(0x4019_21fb_4d12_d84a); // 6.2831852
pub const NEG_TWO_PI_RETAIL: f64 = f64::from_bits(0xc019_21fb_4d12_d84a); // -6.2831852
pub const PI_RETAIL: f64 = f64::from_bits(0x4009_21fb_4d12_d84a); // 3.1415926
pub const NEG_PI_RETAIL: f64 = f64::from_bits(0xc009_21fb_4d12_d84a); // -3.1415926
pub const HALF_PI_RETAIL: f64 = f64::from_bits(0x3ff9_21fb_4d12_d84a); // 1.5707963
pub const QUARTER_PI_RETAIL: f64 = f64::from_bits(0x3fe9_21fb_4d12_d84a); // 0.78539815
pub const THREE_QUARTER_PI_RETAIL: f64 = f64::from_bits(0x4002_d97c_79ce_2238); // 2.35619445
pub const INV_TWO_PI_RETAIL: f64 = f64::from_bits(0x3fc4_5f30_739e_4f68); // 1 / 6.2831852

const INV_255: f64 = 0.003_921_568_627_450_98;
const MIX_LO: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
const MIX_HI: f64 = f64::from_bits(0x3fef_ae14_7ae1_47ae); // 0.99
const WATER_WIND_DECAY: f64 = f64::from_bits(0x3fef_ef9d_b22d_0e56); // 0.998

/// Initial value of smoothed water wind .
pub const WATER_WIND_SMOOTH_INIT: f64 = 1.0;

/// Exact 16 switch-hour offsets from.
pub const DEFAULT_SWITCH_OFFSETS: [f64; 16] = [
    f64::from_bits(0x3fb9_9999_9999_999a), // 0.1
    f64::from_bits(0x3fe3_3333_3333_3333), // 0.6
    f64::from_bits(0x3fe9_9999_9999_999a), // 0.8
    f64::from_bits(0x3fd3_3333_3333_3333), // 0.3
    f64::from_bits(0x3fe0_0000_0000_0000), // 0.5
    f64::from_bits(0x3fd9_9999_9999_999a), // 0.4
    f64::from_bits(0x3fec_cccc_cccc_cccd), // 0.9
    f64::from_bits(0x3fe6_6666_6666_6666), // 0.7
    f64::from_bits(0x3fe6_6666_6666_6666), // 0.7
    f64::from_bits(0x3fe9_9999_9999_999a), // 0.8
    f64::from_bits(0x3fec_cccc_cccc_cccd), // 0.9
    f64::from_bits(0x3fd9_9999_9999_999a), // 0.4
    f64::from_bits(0x3fe0_0000_0000_0000), // 0.5
    f64::from_bits(0x3fd3_3333_3333_3333), // 0.3
    f64::from_bits(0x3fe3_3333_3333_3333), // 0.6
    f64::from_bits(0x3fe0_0000_0000_0000), // 0.5
];

/// Builds the default 16 `[on_hour, off_hour]` table from [`DEFAULT_SWITCH_OFFSETS`].
#[must_use]
pub fn default_switch_levels() -> [[f64; 2]; 16] {
    const EVENING_BASE: f64 = f64::from_bits(0x4035_8000_0000_0000); // 21.5
    const NIGHT_BASE: f64 = f64::from_bits(0x4037_8000_0000_0000); // 23.5
    let mut out = [[0.0; 2]; 16];
    for (i, &off) in DEFAULT_SWITCH_OFFSETS.iter().enumerate() {
        out[i][0] = off + EVENING_BASE;
        out[i][1] = if i < 8 { off + NIGHT_BASE } else { -1.0 };
    }
    out
}

// ---------------------------------------------------------------------------
// Parsing helpers matching `NextToken` + `atoi` / `Ini_GetDouble` (`atof`)

fn next_token<'a>(input: &'a [u8], cursor: &mut usize) -> Option<&'a [u8]> {
    let mut i = *cursor;
    while i < input.len() && (input[i] == b' ' || input[i] == b'\t') {
        i += 1;
    }
    if i >= input.len() || input[i] < 32 {
        *cursor = input.len();
        return None;
    }
    let start = i;
    while i < input.len() && input[i] > 32 {
        i += 1;
    }
    let end = i;
    if i >= input.len() || (input[i] != b' ' && input[i] != b'\t') {
        *cursor = input.len();
    } else {
        i += 1;
        if i >= input.len() || (input[i] < 32 && input[i] != b'\t') {
            *cursor = input.len();
        } else {
            *cursor = i;
        }
    }
    Some(&input[start..end])
}

/// Parses C `atoi` leading signed base-10 integer prefix (returns `0` if none).
pub(crate) fn parse_c_atoi(tok: &[u8]) -> i32 {
    let mut i = 0;
    while i < tok.len() && tok[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= tok.len() {
        return 0;
    }
    let mut neg = false;
    if tok[i] == b'-' {
        neg = true;
        i += 1;
    } else if tok[i] == b'+' {
        i += 1;
    }
    let mut acc: i64 = 0;
    while i < tok.len() && tok[i].is_ascii_digit() {
        acc = acc
            .saturating_mul(10)
            .saturating_add(i64::from(tok[i] - b'0'));
        i += 1;
    }
    if neg {
        (-acc).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    } else {
        acc.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }
}

/// Parses C `atof` leading floating-point prefix (tolerates trailing `;comment`).
pub(crate) fn parse_c_atof(raw: &[u8]) -> f64 {
    let mut i = 0;
    while i < raw.len() && raw[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < raw.len() && (raw[i] == b'+' || raw[i] == b'-') {
        i += 1;
    }
    let mut has_digits = false;
    while i < raw.len() && raw[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < raw.len() && raw[i] == b'.' {
        i += 1;
        while i < raw.len() && raw[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return 0.0;
    }
    let mut end = i;
    if i < raw.len() && (raw[i] == b'e' || raw[i] == b'E') {
        let mut j = i + 1;
        if j < raw.len() && (raw[j] == b'+' || raw[j] == b'-') {
            j += 1;
        }
        let exp_start = j;
        while j < raw.len() && raw[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_start {
            end = j;
        }
    }
    core::str::from_utf8(&raw[start..end])
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0)
}

/// Parses `"r g b"` (`0..255`, tolerating inline `;...` comments) into `[f32; 3]`
/// (`Color_Parse`).
#[must_use]
pub fn color_parse(text: &[u8]) -> [f32; 3] {
    let mut cursor = 0;
    let mut out = [0.0_f32; 3];
    for ch in &mut out {
        let v = next_token(text, &mut cursor).map_or(0, parse_c_atoi);
        *ch = (f64::from(v) * INV_255) as f32;
    }
    out
}

/// Parses an INI double matching `Ini_GetDouble` (`src/sound/timer.cpp`):
/// missing, empty, or `'N'`-prefixed values return `default`; otherwise C `atof`.
fn ini_get_double(doc: &IniDocument, section: &[u8], key: &[u8], default: f64) -> f64 {
    match doc.get_bytes(section, key) {
        Some(raw) if !raw.is_empty() && raw[0] != b'N' => parse_c_atof(raw),
        _ => default,
    }
}

/// Parses a weather toggle matching `Weather_On` (`weather.cpp:1182`):
/// missing key defaults to `"on"` (`true`); present key matches `"on"` case-sensitively.
fn ini_weather_on(doc: &IniDocument, section: &[u8], key: &[u8]) -> bool {
    match doc.get_bytes(section, key) {
        Some(raw) => raw == b"on",
        None => true,
    }
}

// ---------------------------------------------------------------------------
// Weather INI settings (`WEATHER1..8`)

/// Color table selector matching the 7 tables in `weather.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherColorTable {
    Fog,
    SunEnv,
    SunSky,
    SunCld,
    SkyAmb,
    EnvAmb,
    Moon,
}

/// Scalar table selector matching the 3 4-float tables in `weather.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherScalarTable {
    FarPlane,
    FogNear,
    FogFar,
}

/// One weather preset (`WEATHER1..WEATHER8`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherPreset {
    pub fog: [[f32; 3]; 8],
    pub sun_env: [[f32; 3]; 8],
    pub sun_sky: [[f32; 3]; 8],
    pub sun_cld: [[f32; 3]; 8],
    pub sky_amb: [[f32; 3]; 8],
    pub env_amb: [[f32; 3]; 8],
    pub moon: [[f32; 3]; 8],
    pub far_plane: [f32; 4],
    pub fog_near: [f32; 4],
    pub fog_far: [f32; 4],
    /// Bit 0 = rain, Bit 1 = sun, Bit 2 = thunder.
    pub flags: u32,
}

impl Default for WeatherPreset {
    fn default() -> Self {
        Self {
            fog: [[0.0; 3]; 8],
            sun_env: [[0.0; 3]; 8],
            sun_sky: [[0.0; 3]; 8],
            sun_cld: [[0.0; 3]; 8],
            sky_amb: [[0.0; 3]; 8],
            env_amb: [[0.0; 3]; 8],
            moon: [[0.0; 3]; 8],
            far_plane: [1.0, 1.0, 1.0, 1.0],
            fog_near: [20.0, 50.0, 500.0, 800.0],
            fog_far: [100.0, 250.0, 800.0, 1300.0],
            flags: 7,
        }
    }
}

impl WeatherPreset {
    #[must_use]
    pub fn color_table(&self, kind: WeatherColorTable) -> &[[f32; 3]; 8] {
        match kind {
            WeatherColorTable::Fog => &self.fog,
            WeatherColorTable::SunEnv => &self.sun_env,
            WeatherColorTable::SunSky => &self.sun_sky,
            WeatherColorTable::SunCld => &self.sun_cld,
            WeatherColorTable::SkyAmb => &self.sky_amb,
            WeatherColorTable::EnvAmb => &self.env_amb,
            WeatherColorTable::Moon => &self.moon,
        }
    }

    #[must_use]
    pub fn scalar_table(&self, kind: WeatherScalarTable) -> [f32; 4] {
        match kind {
            WeatherScalarTable::FarPlane => self.far_plane,
            WeatherScalarTable::FogNear => self.fog_near,
            WeatherScalarTable::FogFar => self.fog_far,
        }
    }
}

/// Complete 8-preset weather configuration loaded from `WEATHER.INI`.
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherSettings {
    pub presets: [WeatherPreset; WEATHER_PRESET_COUNT],
}

impl Default for WeatherSettings {
    fn default() -> Self {
        Self {
            presets: [WeatherPreset::default(); WEATHER_PRESET_COUNT],
        }
    }
}

impl WeatherSettings {
    /// Loads `WEATHER1..8` presets from a [`Vfs`] path.
    pub fn load_from_vfs(vfs: &dyn Vfs, path: &str) -> Result<Self, VfsError> {
        let doc = IniDocument::read_from_vfs(vfs, path)?;
        Ok(Self::from_ini_doc(&doc))
    }

    /// Parses `WEATHER1..8` presets from raw INI bytes.
    #[must_use]
    pub fn from_ini_bytes(bytes: &[u8]) -> Self {
        let doc = IniDocument::parse(bytes);
        Self::from_ini_doc(&doc)
    }

    /// Parses `WEATHER1..8` presets from a parsed [`IniDocument`].
    #[must_use]
    pub fn from_ini_doc(doc: &IniDocument) -> Self {
        const COLOR_SUFFIXES: [&str; 8] = [
            "badnight",
            "badsrise",
            "badday",
            "badsset",
            "goodnight",
            "goodsrise",
            "goodday",
            "goodsset",
        ];
        const SCALAR_SUFFIXES: [&str; 4] = ["badnight", "badday", "goodnight", "goodday"];
        const FRPL_DEFS: [f64; 4] = [1.0, 1.0, 1.0, 1.0];
        const FOGN_DEFS: [f64; 4] = [20.0, 50.0, 500.0, 800.0];
        const FOGF_DEFS: [f64; 4] = [100.0, 250.0, 800.0, 1300.0];

        let mut settings = Self::default();
        for (k, preset) in settings.presets.iter_mut().enumerate() {
            let sect = format!("WEATHER{}", k + 1);
            let sb = sect.as_bytes();

            let load_colors = |prefix: &str| -> [[f32; 3]; 8] {
                let mut tbl = [[0.0_f32; 3]; 8];
                for (i, suf) in COLOR_SUFFIXES.iter().enumerate() {
                    let key = format!("{prefix}_{suf}");
                    let raw = doc.get_bytes(sb, key.as_bytes()).unwrap_or(b"0 0 0");
                    tbl[i] = color_parse(raw);
                }
                tbl
            };

            preset.fog = load_colors("fog");
            preset.sun_env = load_colors("sunenv");
            preset.sun_sky = load_colors("sunsky");
            preset.sun_cld = load_colors("suncld");
            preset.sky_amb = load_colors("skyamb");
            preset.env_amb = load_colors("envamb");
            preset.moon = load_colors("moon");

            let load_scalars = |prefix: &str, defs: [f64; 4]| -> [f32; 4] {
                let mut out = [0.0_f32; 4];
                for (i, suf) in SCALAR_SUFFIXES.iter().enumerate() {
                    let key = format!("{prefix}_{suf}");
                    out[i] = ini_get_double(doc, sb, key.as_bytes(), defs[i]) as f32;
                }
                out
            };

            preset.far_plane = load_scalars("frpl", FRPL_DEFS);
            preset.fog_near = load_scalars("fogn", FOGN_DEFS);
            preset.fog_far = load_scalars("fogf", FOGF_DEFS);

            let mut flags = 0u32;
            if ini_weather_on(doc, sb, b"rain") {
                flags |= 1;
            }
            if ini_weather_on(doc, sb, b"sun") {
                flags |= 2;
            }
            if ini_weather_on(doc, sb, b"thund") {
                flags |= 4;
            }
            preset.flags = flags;
        }
        settings
    }

    #[inline]
    fn preset_at(&self, raw_idx: u32) -> &WeatherPreset {
        self.presets
            .get(raw_idx as usize)
            .unwrap_or(&self.presets[0])
    }
}

// ---------------------------------------------------------------------------
// Color, gradient, and 2x2 weather-zone mixing (`Color_Lerp`, `Blend4`, etc.)

/// Linearly blends `a` and `b` with `t` clamped to `[0, 1]`, matching `Color_Lerp`:
/// `out = t * a + (1 - t) * b`.
#[must_use]
pub fn color_lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let mut x = f64::from(t);
    if x > 1.0 {
        x = 1.0;
    } else if lt_or_unordered(x, 0.0) {
        x = 0.0;
    }
    let u = 1.0 - x;
    [
        (x * f64::from(a[0]) + u * f64::from(b[0])) as f32,
        (u * f64::from(b[1]) + x * f64::from(a[1])) as f32,
        (u * f64::from(b[2]) + x * f64::from(a[2])) as f32,
    ]
}

/// Bilinear blend of 4 floats with `a` folded at `0.5` (`Blend4`).
#[must_use]
pub fn blend4(a: f32, b: f32, p: [f32; 4]) -> f64 {
    let mut x = f64::from(a) + f64::from(a);
    if x > 1.0 {
        x = 2.0 - x;
    }
    let nb = 1.0 - f64::from(b);
    let l = nb * f64::from(p[2]) + f64::from(b) * f64::from(p[0]);
    let r = nb * f64::from(p[3]) + f64::from(b) * f64::from(p[1]);
    l * (1.0 - x) + r * x
}

/// 3-stop color gradient between `a` (`f0`), `b` (midpoint), and `c` (`f1`) (`Gradient3`).
#[must_use]
pub fn gradient3(a: [f32; 3], b: [f32; 3], c: [f32; 3], f0: f32, x: f32, f1: f32) -> [f32; 3] {
    let mid = f64::from(f0 + f1) * 0.5;
    if gt_or_unordered(x, f1) {
        return c;
    }
    if lt_or_unordered(x, f0) {
        return a;
    }
    let mut out = [0.0_f32; 3];
    if f64::from(x) > mid {
        let u = (f64::from(x) - mid) / (f64::from(f1) - mid);
        let w = 1.0 - u;
        for k in 0..3 {
            out[k] = (w * f64::from(b[k]) + u * f64::from(c[k])) as f32;
        }
    } else {
        let u = (mid - f64::from(x)) / (mid - f64::from(f0));
        let w = 1.0 - u;
        for k in 0..3 {
            out[k] = (u * f64::from(a[k]) + w * f64::from(b[k])) as f32;
        }
    }
    out
}

/// Evaluates bad/good 3-stop sky gradient from an 8-color table (`Sky_Color`).
#[must_use]
pub fn sky_color(x: f32, day_phase: f32, t: f32, table: &[[f32; 3]; 8], mode: i32) -> [f32; 3] {
    const HI0: f64 = f64::from_bits(0xbfc9_9999_9999_999a); // -0.2
    const LO0: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
    const LO1: f64 = f64::from_bits(0x3fa9_9999_9999_999a); // 0.05
    let (hi, lo) = if mode == 1 { (0.0, LO1) } else { (HI0, LO0) };
    let m = if f64::from(day_phase) > 0.5 { 3 } else { 1 };
    let f0 = hi as f32;
    let f1 = lo as f32;
    let c1 = gradient3(table[0], table[m], table[2], f0, x, f1);
    let c2 = gradient3(table[4], table[4 + m], table[6], f0, x, f1);
    color_lerp(c1, c2, t)
}

#[inline]
fn mv_lerp(a: f64, b: f64, t: f64) -> f64 {
    let af = a as f32;
    (1.0 - t) * f64::from(af) + b * t
}

/// 2x2 weather-zone blender (`6fb3d0..6fb3dc`, `u = 6fb3e0`, `v = 6fb3e8`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherMix {
    pub zones: [u32; 4],
    pub u: f64,
    pub v: f64,
}

impl Default for WeatherMix {
    fn default() -> Self {
        Self {
            zones: [0; 4],
            u: 1.0,
            v: 1.0,
        }
    }
}

impl WeatherMix {
    /// Updates active weather zone and vertical blend factor (`Set6fb3e8`).
    pub fn set_zone_mix(&mut self, zone: i32, mix_v: f32) {
        self.v = f64::from(mix_v);
        self.zones[2] = zone as u32;
        self.zones[0] = zone as u32;
    }

    #[inline]
    fn regime(val: f64) -> i32 {
        if val < MIX_LO {
            0
        } else if val < MIX_HI {
            1
        } else {
            2
        }
    }

    /// Evaluates blended sky/light RGB across the 4 active zones (`Sky_MixColor`).
    #[must_use]
    pub fn mix_sky_color(
        &self,
        settings: &WeatherSettings,
        kind: WeatherColorTable,
        x: f32,
        y: f32,
        t: f32,
        mode: i32,
    ) -> [f32; 3] {
        let ku = Self::regime(self.u);
        let kv = Self::regime(self.v);

        let eval_row = |lo: usize, hi: usize| -> [f32; 3] {
            let mut out = [0.0_f32; 3];
            if ku != 2 {
                out = sky_color(
                    x,
                    y,
                    t,
                    settings.preset_at(self.zones[lo]).color_table(kind),
                    mode,
                );
            }
            if ku == 1 {
                let tmp = sky_color(
                    x,
                    y,
                    t,
                    settings.preset_at(self.zones[hi]).color_table(kind),
                    mode,
                );
                out = color_lerp(tmp, out, self.u as f32);
            } else if ku == 2 {
                out = sky_color(
                    x,
                    y,
                    t,
                    settings.preset_at(self.zones[hi]).color_table(kind),
                    mode,
                );
            }
            out
        };

        let mut c = [0.0_f32; 3];
        if kv != 2 {
            c = eval_row(0, 2);
        }
        if kv == 1 {
            let c2 = eval_row(1, 3);
            c = color_lerp(c2, c, self.v as f32);
        } else if kv == 2 {
            c = eval_row(1, 3);
        }
        c
    }

    /// Evaluates blended scalar value across the 4 active zones (`Weather_MixValue`).
    #[must_use]
    pub fn mix_scalar(
        &self,
        settings: &WeatherSettings,
        kind: WeatherScalarTable,
        a: f32,
        b: f32,
    ) -> f64 {
        let ku = Self::regime(self.u);
        let kv = Self::regime(self.v);
        let mv = |slot: usize| -> f64 {
            blend4(
                a,
                b,
                settings.preset_at(self.zones[slot]).scalar_table(kind),
            )
        };

        let (lo, hi) = if kv == 2 { (1, 3) } else { (0, 2) };
        if kv != 1 {
            if ku != 1 {
                return mv(if ku == 0 { lo } else { hi });
            }
            let x = mv(lo);
            return mv_lerp(x, mv(hi), self.u);
        }
        if ku == 1 {
            let x0 = mv(0);
            let r0 = mv_lerp(x0, mv(2), self.u) as f32;
            let x1 = mv(1);
            let r1 = mv_lerp(x1, mv(3), self.u);
            return r1 * self.v + (1.0 - self.v) * f64::from(r0);
        }
        let col = if ku == 0 { 0 } else { 2 };
        let x = mv(col);
        mv_lerp(x, mv(col + 1), self.v)
    }
}

// ---------------------------------------------------------------------------
// Core weather state (`WeatherState`, `Wave_Value`, `ApplySky`, `Daylight`, `Frame`)

/// Pure-Rust weather simulation state mirroring `WeatherObjLayout` fields +
/// private module globals (`demo_phase`, `no_thunder`).
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherState {
    pub day_light: f64,
    pub sun_elev: f64,
    pub cloud_dark: f64,
    pub cloud_blend: f64,
    pub day_phase: f64,
    pub hour: f64,
    pub day_len: f64,
    pub sun_angle: f64,
    pub sun_period: f64,
    pub moon_angle: f64,
    pub switch_levels: [[f64; 2]; 16],
    pub sky_rgb: [f32; 3],
    pub lamp_level: f32,
    pub stillness: f32,
    pub sun_intensity: f32,
    pub wave_scale: f32,
    pub brightness: f32,
    pub cricket_gain: f32,
    pub sun_dir: [f32; 3],
    pub demo_mode: bool,
    pub demo_phase: i32,
    pub flags: u32,
    pub fog_flag: i32,
    pub no_thunder: i32,
}

impl Default for WeatherState {
    fn default() -> Self {
        Self {
            day_light: 0.0,
            sun_elev: 0.0,
            cloud_dark: 0.0,
            cloud_blend: 0.0,
            day_phase: 0.0,
            hour: 0.0,
            day_len: 24.0,
            sun_angle: 0.0,
            sun_period: 1.0,
            moon_angle: f64::from_bits((3_220_775_419u64 << 32) | 1_293_080_650u64),
            switch_levels: default_switch_levels(),
            sky_rgb: [1.0, 1.0, 1.0],
            lamp_level: 0.0,
            stillness: 0.0,
            sun_intensity: 1.0,
            wave_scale: 0.5,
            brightness: 1.0,
            cricket_gain: 1.0,
            sun_dir: [0.0; 3],
            demo_mode: false,
            demo_phase: 0,
            flags: 0,
            fog_flag: 0,
            no_thunder: 0,
        }
    }
}

/// Output of [`WeatherState::apply_sky`].
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherSkyOutput {
    pub clear_windscreen_rain: bool,
    pub lightning_disabled: bool,
    pub no_thunder: i32,
    pub sky_amb_rgb: [f32; 3],
    pub env_amb_rgb: [f32; 3],
    pub fog_start: f64,
    pub fog_end: f64,
    pub fog_density: f64,
    pub sky_fog_d56: f64,
    pub sky_fog_d64: f64,
    pub sky_fog_palette_rgb: [u8; 3],
    pub sun_light_rgb: [f32; 3],
    pub sun_light_bright: i32,
    pub sun_light_alpha: f32,
    pub fill_light_rgb: [f32; 3],
    pub rim_light_rgb: [f32; 3],
    pub amb_light_rgb: [f32; 3],
    pub amb_light_bright: i32,
    pub sun_obj_hide_128: bool,
    pub sun_obj_azimuth: f64,
    pub sun_obj_elevation: f64,
    pub sun_dir: [f32; 3],
    pub updated_flags: u32,
    pub brightness: f32,
    pub fog_set_color_word: u32,
    pub fog_set_lo: i32,
    pub fog_set_hi: i32,
    pub switch_states: [i32; 16],
}

/// Output of [`WeatherState::compute_daylight`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherDaylightOutput {
    pub stillness: f32,
    pub root_palette_grey: u8,
}

/// Output of [`WeatherState::advance_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherAdvanceOutput {
    pub star_dome_rot_y: f32,
    pub lamp_level: f32,
    pub wind_sound_vol: f32,
    pub cricket_on: bool,
    pub cricket_sound_vol: f32,
}

/// Combined output of headless [`WeatherState::step_frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherFrameOutput {
    pub sky: WeatherSkyOutput,
    pub daylight: WeatherDaylightOutput,
    pub advance: WeatherAdvanceOutput,
}

/// Pure wave value formula (`Wave_Value`).
#[must_use]
pub fn wave_value(wave_scale: f32, moon_angle: f64, sun_angle: f64, phase: f64) -> f64 {
    let w = 1.0 - (f64::from(wave_scale) + f64::from(wave_scale));
    let s = moon_angle.sin() * 0.3 + 1.0;
    let m = s * (1.0 - w.abs());
    let v = (m * (sun_angle - HALF_PI_RETAIL + phase).sin() + w + 1.0) * 0.5;
    if v > 1.0 {
        return 1.0;
    }
    if lt_or_unordered(v, 0.0) {
        return 0.0;
    }
    v
}

#[inline]
fn wrap_above(val: &mut f64, full: f64) {
    if !val.is_finite() || full <= 0.0 {
        return;
    }
    while *val > full {
        *val -= full;
    }
}

impl WeatherState {
    /// Evaluates the current weather wave at `phase` (`Wave_Value`).
    #[must_use]
    pub fn wave_value(&self, phase: f64) -> f64 {
        wave_value(self.wave_scale, self.moon_angle, self.sun_angle, phase)
    }

    /// Configures clock & weather cycle (`Obj5a8960_Set`).
    pub fn set_schedule(&mut self, hour: f64, freq: f64, day_len: f64, sun_period: f64) {
        self.hour = hour;
        self.day_len = day_len;
        self.sun_angle = freq * TWO_PI_RETAIL;
        self.sun_period = sun_period;
    }

    /// Packs current weather clock/wave into [`Pl1TimeStream`] (`Save_WriteGame`).
    #[must_use]
    pub fn to_pl1_time(&self) -> Pl1TimeStream {
        Pl1TimeStream {
            hour: self.hour,
            day_scaled: self.sun_angle * INV_TWO_PI_RETAIL,
            weather_speed: f64::from(self.wave_scale),
        }
    }

    /// Applies a decoded [`Pl1TimeStream`] (`day_len = 24.0`, `sun_period = 1.0`).
    pub fn apply_pl1_time(&mut self, ts: Pl1TimeStream, day_len: f64, sun_period: f64) {
        self.set_schedule(ts.hour, ts.day_scaled, day_len, sun_period);
        self.wave_scale = ts.weather_speed as f32;
    }

    /// Packs network message 955 `(hour, day_scaled, wave_scale)` floats.
    #[must_use]
    pub fn pack_net_weather(&self) -> [f32; 3] {
        [
            self.hour as f32,
            (self.sun_angle * INV_TWO_PI_RETAIL) as f32,
            self.wave_scale,
        ]
    }

    /// Unpacks network message 955 (`CopterNet_Handle` case 955).
    pub fn apply_net_weather(&mut self, hour: f32, day_scaled: f32, wave_scale: Option<f32>) {
        self.set_schedule(f64::from(hour), f64::from(day_scaled), 24.0, 1.0);
        if let Some(ws) = wave_scale {
            self.wave_scale = ws;
        }
    }

    /// Phase 1 of `Weather_Frame` (before `Weather_ApplySky`): computes
    /// `day_phase`, `sun_elev`, `cloud_dark`, `cloud_blend`, `day_light`.
    pub fn prepare_frame(&mut self) {
        const INV_24: f64 = f64::from_bits(0x3fa5_5555_5555_5555); // 1/24
        let t = self.hour - 2.0;
        self.day_phase = if t < 0.0 { t + 24.0 } else { t };
        let x = self.day_phase * INV_24;
        self.day_phase = x;
        self.sun_elev = (x * TWO_PI_RETAIL - HALF_PI_RETAIL).sin() + 0.5;
        let v = self.wave_value(0.0);
        self.cloud_dark = v;
        let w = (v - 0.5) * 2.0;
        self.cloud_blend = if w < 0.0 { 0.0 } else { w };
        self.day_light = self.sun_elev;
    }

    /// Computes sky/ambient/fog/lights/sun direction/brightness/16 switches
    /// (`Weather_ApplySky`).
    pub fn apply_sky(
        &mut self,
        settings: &WeatherSettings,
        mix: &mut WeatherMix,
        lightning_flags: u32,
        game_time: f64,
        has_sun_obj: bool,
    ) -> WeatherSkyOutput {
        const THRESH_95: f64 = f64::from_bits(0x3fee_6666_6666_6666); // 0.95
        const THRESH_80: f64 = f64::from_bits(0x3fe9_9999_9999_999a); // 0.8
        const TRANSITION_PHASE: f64 = f64::from_bits(0x3fa9_9999_a000_0000); // f64::from(0.05_f32)
        const TRANSITION_SCALE: f64 = f64::from_bits(0x4033_ffff_fb00_0001); // ~20.0
        const FOG_SCALE: f64 = f64::from_bits(0x3fb1_1111_1111_1111); // 1/15
        const SUN_ELEV_SCALE: f64 = f64::from_bits(0x3fe4_1b2f_70db_e03c); // ~0.6283185
        const LUMA_R: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
        const LUMA_G: f64 = f64::from_bits(0x3fe2_e147_ae14_7ae1); // 0.59
        const LUMA_B: f64 = f64::from_bits(0x3fbc_28f5_c28f_5c29); // 0.11
        const MORNING_SHIFT: f64 = 17.0;

        let flag_slot = if mix.v > THRESH_95 { 3 } else { 2 };
        let fl = settings.preset_at(mix.zones[flag_slot]).flags;
        let clear_windscreen_rain = (fl & 1) == 0;
        let lightning_disabled = !(ge_or_unordered(self.cloud_dark, THRESH_80) && (fl & 4) != 0);
        let no_thunder = i32::from((fl & 4) == 0);
        self.no_thunder = no_thunder;

        if self.day_phase < TRANSITION_PHASE {
            mix.zones[3] = mix.zones[1].wrapping_add(1) % 4;
            mix.u = self.day_phase * TRANSITION_SCALE;
        } else {
            mix.u = 1.0;
            mix.zones[1] = mix.zones[3];
        }

        let x = self.day_light as f32;
        let y = self.day_phase as f32;
        let t = self.cloud_blend as f32;
        let mut sky_amb_rgb = mix.mix_sky_color(settings, WeatherColorTable::SkyAmb, x, y, t, 0);
        let mut env_amb_rgb = mix.mix_sky_color(settings, WeatherColorTable::EnvAmb, x, y, t, 0);

        if (lightning_flags & 2) != 0 && ((game_time * 5.0) as i32) % 2 == 0 {
            sky_amb_rgb = [0.9, 1.0, 1.0];
            env_amb_rgb = [0.9, 1.0, 1.0];
        }
        self.sky_rgb = env_amb_rgb;

        let fog_start = mix.mix_scalar(settings, WeatherScalarTable::FogFar, y, t);
        let fog_end = mix.mix_scalar(settings, WeatherScalarTable::FogNear, y, t);
        let fog_density = mix.mix_scalar(settings, WeatherScalarTable::FarPlane, y, t) * fog_start;

        let sky_fog_d56 = fog_end * FOG_SCALE;
        let sky_fog_d64 = fog_start * FOG_SCALE;
        let mut k = self.cloud_blend + self.cloud_blend;
        if k > 1.0 {
            k = 1.0;
        }
        let fog_rgb = mix.mix_sky_color(settings, WeatherColorTable::Fog, x, y, k as f32, 0);
        let sky_fog_palette_rgb = [
            ((f64::from(fog_rgb[0]) * 255.0) as i32) as u8,
            ((f64::from(fog_rgb[1]) * 255.0) as i32) as u8,
            ((f64::from(fog_rgb[2]) * 255.0) as i32) as u8,
        ];

        let sun_light_rgb = mix.mix_sky_color(settings, WeatherColorTable::SunEnv, x, y, t, 1);
        let sun_light_bright = i32::from(ge_or_unordered(
            f64::from(sun_light_rgb[0]) + f64::from(sun_light_rgb[1]) + f64::from(sun_light_rgb[2]),
            MIX_LO,
        ));
        let fill_light_rgb = mix.mix_sky_color(settings, WeatherColorTable::SunSky, x, y, t, 0);
        let rim_light_rgb = mix.mix_sky_color(settings, WeatherColorTable::SunCld, x, y, t, 0);
        let amb_light_rgb = mix.mix_sky_color(settings, WeatherColorTable::Moon, x, y, t, 0);
        let amb_light_bright = i32::from(ge_or_unordered(
            f64::from(amb_light_rgb[0]) + f64::from(amb_light_rgb[1]) + f64::from(amb_light_rgb[2]),
            MIX_LO,
        ));

        let sun_light_alpha = if (self.flags & 64) != 0 && (self.flags & 0x100) != 0 {
            self.sun_intensity
        } else {
            1.0
        };

        let mut sun_obj_hide_128 = true;
        let mut sun_obj_azimuth = 0.0;
        let mut sun_obj_elevation = 0.0;
        if has_sun_obj {
            sun_obj_hide_128 =
                !(self.day_light > 0.2 && self.cloud_dark < 0.2 && (self.flags & 128) == 0);
            sun_obj_azimuth = self.day_phase * NEG_TWO_PI_RETAIL;
            sun_obj_elevation = self.sun_elev * SUN_ELEV_SCALE;
            let c36 = sun_obj_elevation.cos();
            self.sun_dir = [
                (sun_obj_azimuth.cos() * c36) as f32,
                (sun_obj_azimuth.sin() * c36) as f32,
                sun_obj_elevation.sin() as f32,
            ];
        }

        self.flags &= 0xffff_fe3f;
        if (fl & 2) == 0 {
            if has_sun_obj {
                sun_obj_hide_128 = true;
            }
            self.flags |= 64;
        }

        let mut v = f64::from(sun_light_rgb[0]) * LUMA_R
            + f64::from(sun_light_rgb[2]) * LUMA_B
            + f64::from(sun_light_rgb[1]) * LUMA_G;
        v += f64::from(amb_light_rgb[0]) * LUMA_R
            + f64::from(amb_light_rgb[2]) * LUMA_B
            + f64::from(amb_light_rgb[1]) * LUMA_G;
        v += f64::from(self.sky_rgb[1]) * LUMA_G
            + f64::from(self.sky_rgb[0]) * LUMA_R
            + f64::from(self.sky_rgb[2]) * LUMA_B;
        self.brightness = if v > 1.0 { 1.0 } else { v as f32 };

        let fog_bits = f64::from(self.lamp_level).to_bits();
        let fog_set_lo = fog_bits as u32 as i32;
        let fog_set_hi = (fog_bits >> 32) as u32 as i32;
        let grey = (f64::from(self.brightness) * 255.0) as i32 as u32;
        let fog_set_color_word = ((((grey | 0xffff_ff00) << 8) | grey) << 8) | grey;

        let mut switch_states = [0i32; 16];
        let h = self.hour;
        for (i, sw) in switch_states.iter_mut().enumerate() {
            let d = self.switch_levels[i];
            *sw = if i < 8 {
                if h > d[0] && h < d[1] {
                    1
                } else if ge_or_unordered(d[0] - MORNING_SHIFT, h) {
                    0
                } else {
                    i32::from(d[1] - MORNING_SHIFT > h)
                }
            } else if h > d[0] {
                1
            } else {
                i32::from(d[0] - MORNING_SHIFT > h)
            };
        }

        WeatherSkyOutput {
            clear_windscreen_rain,
            lightning_disabled,
            no_thunder,
            sky_amb_rgb,
            env_amb_rgb,
            fog_start,
            fog_end,
            fog_density,
            sky_fog_d56,
            sky_fog_d64,
            sky_fog_palette_rgb,
            sun_light_rgb,
            sun_light_bright,
            sun_light_alpha,
            fill_light_rgb,
            rim_light_rgb,
            amb_light_rgb,
            amb_light_bright,
            sun_obj_hide_128,
            sun_obj_azimuth,
            sun_obj_elevation,
            sun_dir: self.sun_dir,
            updated_flags: self.flags,
            brightness: self.brightness,
            fog_set_color_word,
            fog_set_lo,
            fog_set_hi,
            switch_states,
        }
    }

    /// Computes road wetness/stillness and root-surface palette tint (`Weather_Daylight`).
    pub fn compute_daylight(&mut self) -> WeatherDaylightOutput {
        const THRESH_07: f64 = f64::from_bits(0x3fe6_6666_6666_6666); // 0.7
        const INV_03: f64 = f64::from_bits(0x400a_aaaa_aaaa_aaaa); // 10/3
        const ONE_THIRD: f64 = f64::from_bits(0x3fd5_5555_5555_5555); // 1/3

        let mut t = 0.0;
        if self.sun_angle > HALF_PI_RETAIL {
            t = if self.sun_angle < THREE_QUARTER_PI_RETAIL {
                self.sun_angle - HALF_PI_RETAIL
            } else {
                QUARTER_PI_RETAIL
            };
        }
        let v = (self.wave_value(-t) - THRESH_07) * INV_03;
        let mut s = v as f32;
        if v < 0.0 {
            s = 0.0;
        }
        if s > 1.0 {
            s = 1.0;
        }
        self.stillness = safe_sqrt(f64::from(s)) as f32;

        let mut g = f64::from(self.stillness) * 3.0;
        if g > 1.0 {
            g = 1.0;
        }
        let root_palette_grey = (((1.0 - g * ONE_THIRD) * 255.0) as i32) as u8;
        WeatherDaylightOutput {
            stillness: self.stillness,
            root_palette_grey,
        }
    }

    /// Phase 2 of `Weather_Frame` (after `Weather_ApplySky` & `Weather_Daylight`):
    /// advances/wraps clock/sun/moon (normal or 7-phase demo mode), rotates star dome,
    /// updates `lamp_level`, and computes wind/cricket sound levels.
    pub fn advance_frame(&mut self, dt: f64, game_time: f64, mix_v: f64) -> WeatherAdvanceOutput {
        const SEC_PER_HOUR: f64 = 3600.0;
        const MOON_RATIO: f64 = f64::from_bits(0x3fc6_74c5_9d31_674c);
        const STAR_SCALE: f64 = f64::from_bits(0x3feb_ecde_55a3_2936);
        const STAR_BIAS: f64 = f64::from_bits(0x3fdb_ecde_55a3_2936);
        const DARK_070: f64 = f64::from_bits(0x3fe6_6666_6666_6666); // 0.7
        const DARK_065: f64 = f64::from_bits(0x3fe4_cccc_cccc_cccd); // 0.65
        const DARK_020: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // 0.2
        const RAMP_HI: f64 = f64::from_bits(0x4054_0000_0000_0008); // 80.0
        const RAMP_LO: f64 = f64::from_bits(0x402a_aaaa_aaaa_aaab); // 13.3333...
        // Preserves 1:1 original (`weather.cpp:2342`, `0x00000000u` = 0.0f);
        // retail is `6.0` (deferred to dedicated bugfix commit).
        const LAMP_BASE_CPP_REF: f64 = 0.0;

        if self.demo_mode {
            const DEMO_HOURS: [f64; 4] = [2.0, 6.0, 16.0, 26.0];
            const DEMO_SUN: [f64; 3] = [0.0, HALF_PI_RETAIL, PI_RETAIL];
            match self.demo_phase {
                0..=2 => {
                    self.sun_angle = DEMO_SUN[self.demo_phase as usize];
                    self.hour += dt * 24.0 / (self.day_len * SEC_PER_HOUR);
                    if self.hour > 24.0 {
                        self.demo_phase += 1;
                        if self.demo_phase == 3 {
                            self.sun_angle = 0.0;
                        }
                    }
                }
                3..=6 => {
                    self.hour = DEMO_HOURS[(self.demo_phase - 3) as usize];
                    self.sun_angle += dt * TWO_PI_RETAIL / (self.sun_period * SEC_PER_HOUR);
                    if self.sun_angle > TWO_PI_RETAIL {
                        if self.demo_phase == 6 {
                            self.demo_phase = 0;
                            self.hour = 0.0;
                        } else {
                            self.demo_phase += 1;
                        }
                    }
                }
                _ => {}
            }
        } else if (self.flags & 0x10000) == 0 {
            self.hour += dt * 24.0 / (self.day_len * SEC_PER_HOUR);
            let d = self.sun_period * SEC_PER_HOUR;
            self.sun_angle += dt * TWO_PI_RETAIL / d;
            self.moon_angle += dt * TWO_PI_RETAIL / d * MOON_RATIO;
        }

        wrap_above(&mut self.sun_angle, TWO_PI_RETAIL);
        wrap_above(&mut self.moon_angle, TWO_PI_RETAIL);
        wrap_above(&mut self.hour, 24.0);

        let star_dome_rot_y = (self.cloud_dark * STAR_SCALE - STAR_BIAS) as f32;

        let dark = self.cloud_dark;
        let third = ((game_time * 0.5) as i32) % 3 == 0;
        if dark > DARK_070 {
            self.lamp_level = if third { 4.0 } else { 2.0 };
        } else if dark > DARK_065 || dark > DARK_020 {
            let lv = if dark > DARK_065 {
                LAMP_BASE_CPP_REF - (dark - DARK_065) * RAMP_HI
            } else {
                (dark - DARK_020) * RAMP_LO
            };
            self.lamp_level = if third { (lv * 3.0) as f32 } else { lv as f32 };
        } else {
            self.lamp_level = 0.0;
        }

        let mut wind_vol = self.cloud_dark * 0.25;
        wind_vol = if wind_vol < 0.1 {
            0.0
        } else {
            (wind_vol - 0.1) * 2.0
        };
        if self.no_thunder != 0 && wind_vol > mix_v {
            wind_vol = mix_v;
        }

        let cricket_on = self.cloud_dark > DARK_070;
        let cricket_sound_vol = if cricket_on {
            let mut v2 = (self.cloud_dark - DARK_070) * f64::from(self.cricket_gain);
            if self.no_thunder != 0 && v2 > mix_v {
                v2 = mix_v;
            }
            v2 as f32
        } else {
            0.0
        };

        WeatherAdvanceOutput {
            star_dome_rot_y,
            lamp_level: self.lamp_level,
            wind_sound_vol: wind_vol as f32,
            cricket_on,
            cricket_sound_vol,
        }
    }

    /// Composed single-call weather tick for pure-Rust headless callers.
    pub fn step_frame(
        &mut self,
        settings: &WeatherSettings,
        mix: &mut WeatherMix,
        dt: f64,
        game_time: f64,
        lightning_flags: u32,
        has_sun_obj: bool,
    ) -> WeatherFrameOutput {
        self.prepare_frame();
        let sky = self.apply_sky(settings, mix, lightning_flags, game_time, has_sun_obj);
        let daylight = self.compute_daylight();
        let advance = self.advance_frame(dt, game_time, mix.v);
        WeatherFrameOutput {
            sky,
            daylight,
            advance,
        }
    }
}

// ---------------------------------------------------------------------------
// Water wave height, normal, and wind-smoothed amplitude (`Water_Height`, etc.)

/// Water wave parameters (`WeatherWater` fields needed for height/normal).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterWaveParams {
    pub dir1: [f32; 3],
    pub dir2: [f32; 3],
    pub wave_len1: f64,
    pub wave_len2: f64,
    pub amplitude: f64,
    pub world_time: f64,
}

/// Evaluates coupled dual-wave water height at `(px, py)` (`Water_Height`).
#[must_use]
pub fn water_height(params: &WaterWaveParams, px: f32, py: f32) -> f64 {
    const SPEED_K: f32 = 5.0;
    let t = params.world_time;
    let tf = t as f32;
    let d = params.dir1;
    let ax = d[0] * SPEED_K;
    let ay = d[1] * SPEED_K;
    let az = d[2] * SPEED_K;
    let tax = (f64::from(ax) * t) as f32;
    let tay = (f64::from(ay) * t) as f32;
    let taz = t * f64::from(az);
    let qx = px - tax;
    let qy = py - tay;
    let dot1 =
        f64::from(qy) * f64::from(d[1]) + -taz * f64::from(d[2]) + f64::from(qx) * f64::from(d[0]);
    let ph1 = dot1 * TWO_PI_RETAIL / params.wave_len1;

    let e = params.dir2;
    let bx = f64::from(e[0]) * f64::from(SPEED_K);
    let by = e[1] * SPEED_K;
    let bz = e[2] * SPEED_K;
    let bxt = bx * f64::from(tf);
    let byt = by * tf;
    let bzt = bz * tf;
    let rx = f64::from(px) - bxt;
    let ry = f64::from(py) - f64::from(byt);
    let dot2 = ry * f64::from(e[1]) + f64::from(-bzt) * f64::from(e[2]) + rx * f64::from(e[0]);
    let ph2 = dot2 * TWO_PI_RETAIL / params.wave_len2;

    let a = params.amplitude;
    let t1 = ((ph2 * 0.5).sin() * PI_RETAIL + ph1).sin() * a;
    let t2 = ((ph1 * 0.5).sin() * PI_RETAIL + ph2).sin() * a;
    t1 + t2
}

/// Evaluates water surface height and finite-difference normal (`Surface_HeightNormal`).
#[must_use]
pub fn water_height_normal(params: &WaterWaveParams, x: f32, y: f32) -> (f64, [f32; 3]) {
    const STEP: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
    const INV_STEP: f64 = 10.0;
    let h0 = water_height(params, x, y);
    let x1 = (f64::from(x) + STEP) as f32;
    let h1 = water_height(params, x1, y);
    let x2 = (f64::from(x1) - STEP) as f32;
    let y2 = (f64::from(y) + STEP) as f32;
    let h2 = water_height(params, x2, y2);
    let nx = ((h0 - h1) * INV_STEP) as f32;
    let ny = (h0 - h2) * INV_STEP;
    let nz = safe_sqrt(1.0 - f64::from(nx * nx) - ny * ny) as f32;
    (h0, [nx, ny as f32, nz])
}

/// Wind-smoothed water wave level outputs (`Water_Draw`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterWindLevels {
    pub smooth: f64,
    pub wave_level96: f64,
    pub wave_level64: f64,
    pub amplitude: f64,
    pub wave_level80: f64,
}

/// Updates smoothed wind (`67e8d0`) and derives `WeatherWater` wave levels.
#[must_use]
pub fn step_water_wind_level(smooth: f64, lamp_level: f32, wave_level88: f64) -> WaterWindLevels {
    const LAMP_SCALE: f32 = f32::from_bits(0x3e4c_cccd); // 0.2f
    const AMP_FACTOR: f64 = f64::from_bits(0x3fe6_6666_6666_6666); // 0.7
    const LEVEL80_FACTOR: f64 = f64::from_bits(0x3ff3_3333_3333_3333); // 1.2

    let v = (1.0 - WATER_WIND_DECAY) * (f64::from(lamp_level) * f64::from(LAMP_SCALE))
        + WATER_WIND_DECAY * smooth;
    let mut wl96 = v * wave_level88;
    if wl96 < 0.0 {
        wl96 = 0.0;
    }
    let wl64 = wl96 * 0.5;
    let amplitude = wl64 * AMP_FACTOR;
    let wl80 = wl64 * LEVEL80_FACTOR;
    WaterWindLevels {
        smooth: v,
        wave_level96: wl96,
        wave_level64: wl64,
        amplitude,
        wave_level80: wl80,
    }
}

// ---------------------------------------------------------------------------
// Windscreen, flake, sheet-anim, sun-flare, and layer-follow kinematics

/// Inputs to [`step_windscreen_kinematics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindscreenStepInput {
    pub dt: f64,
    pub flags: u32,
    pub wiper_angle: f64,
    pub wiper_dir: i32,
    pub wiper_min: f64,
    pub wiper_done: i32,
    pub rain_rate: f64,
    pub speed: f64,
    pub drop_accum: f64,
    pub splash_accum: f64,
    pub has_surfaces: bool,
    pub active_drops: i32,
}

/// Outputs of [`step_windscreen_kinematics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindscreenStepOutput {
    pub old_angle: f64,
    pub wiper_angle: f64,
    pub wiper_dir: i32,
    pub wiper_done: i32,
    pub post_event1_and_return: bool,
    pub drop_accum: f64,
    pub drop_spawns: i32,
    pub splash_accum: f64,
    pub splash_spawns: i32,
}

/// Steps wiper sweep and drop/splash accumulation (`Windscreen_Frame`).
#[must_use]
pub fn step_windscreen_kinematics(input: &WindscreenStepInput) -> WindscreenStepOutput {
    const WIPER_SPEED: f64 = THREE_QUARTER_PI_RETAIL;
    const WIPER_MAX: f64 = HALF_PI_RETAIL;
    const SPEED_LIM: f64 = 20.0;
    const SPEED_K: f64 = f64::from_bits(0x3fa9_9999_9999_999a); // 0.05

    let old_angle = input.wiper_angle;
    let mut wiper_angle = input.wiper_angle;
    let mut wiper_dir = input.wiper_dir;
    let mut wiper_done = input.wiper_done;

    if (input.flags & 4) != 0 {
        if wiper_dir != 0 {
            wiper_angle -= input.dt * WIPER_SPEED;
            if wiper_angle < input.wiper_min {
                wiper_angle = input.wiper_min;
                wiper_dir = 0;
            }
        } else {
            wiper_angle += input.dt * WIPER_SPEED;
            if gt_or_unordered(wiper_angle, WIPER_MAX) {
                wiper_angle = WIPER_MAX;
                wiper_done = 1;
                wiper_dir = 1;
            }
        }
    } else {
        wiper_done = 1;
    }

    if (input.flags & 1) != 0 && input.active_drops == 0 {
        return WindscreenStepOutput {
            old_angle,
            wiper_angle,
            wiper_dir,
            wiper_done,
            post_event1_and_return: true,
            drop_accum: input.drop_accum,
            drop_spawns: 0,
            splash_accum: input.splash_accum,
            splash_spawns: 0,
        };
    }

    if !input.has_surfaces {
        return WindscreenStepOutput {
            old_angle,
            wiper_angle,
            wiper_dir,
            wiper_done,
            post_event1_and_return: false,
            drop_accum: input.drop_accum,
            drop_spawns: 0,
            splash_accum: input.splash_accum,
            splash_spawns: 0,
        };
    }

    let mut drop_accum = input.drop_accum;
    let mut splash_accum = input.splash_accum;
    let raining = (input.flags & 2) != 0 && (input.flags & 8) != 0;

    if raining {
        let mut x = input.dt * input.rain_rate;
        if input.speed <= SPEED_LIM {
            x *= 1.0 - input.speed * SPEED_K;
        } else {
            x = 0.0;
        }
        drop_accum += x;
    }
    let mut drop_spawns = 0;
    if gt_or_unordered(drop_accum, 1.0) && drop_accum.is_finite() {
        let n = drop_accum as i32;
        drop_accum -= f64::from(n);
        drop_spawns = n.max(0);
    }

    if raining {
        let mut x = input.dt * input.rain_rate;
        if input.speed <= SPEED_LIM {
            x *= input.speed * SPEED_K + 1.0;
        } else {
            x = 2.0;
        }
        splash_accum += x;
    }
    let mut splash_spawns = 0;
    if gt_or_unordered(splash_accum, 1.0) && splash_accum.is_finite() {
        let n = splash_accum as i32;
        splash_accum -= f64::from(n);
        splash_spawns = n.max(0);
    }

    WindscreenStepOutput {
        old_angle,
        wiper_angle,
        wiper_dir,
        wiper_done,
        post_event1_and_return: false,
        drop_accum,
        drop_spawns,
        splash_accum,
        splash_spawns,
    }
}

/// Computes one wiper blade segment `(x2, y2, x1, y1)` at angle `a` (`Wd_Wiper`).
#[must_use]
pub fn wiper_blade_segment(
    angle: f64,
    pivot_x: i32,
    pivot_y: i32,
    inner_radius: i32,
    outer_radius: i32,
) -> [i32; 4] {
    const ANG_OFF_OUTER: f64 = f64::from_bits(0x3fb4_1b2f_70db_e03b);
    const ANG_OFF_INNER: f64 = f64::from_bits(0x3fcf_46bb_931d_23eb);
    let cx = f64::from(pivot_y);
    let ang1 = angle - ANG_OFF_OUTER;
    let r1 = f64::from(outer_radius);
    let x0 = f64::from(pivot_x);
    let ang2 = angle - ANG_OFF_INNER;
    let r2 = f64::from(inner_radius);
    let y1 = (cx - ang1.cos() * r1) as i32;
    let x1 = (ang1.sin() * r1 + x0) as i32;
    let y2 = (cx - ang2.cos() * r2) as i32;
    let x2 = (ang2.sin() * r2 + x0) as i32;
    [x2, y2, x1, y1]
}

/// Output of [`step_flake`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlakeStepOutput {
    pub trail: [[i32; 2]; 3],
    pub new_x: i32,
    pub new_y: i32,
    pub alive: bool,
}

/// Computes a falling raindrop/flake drift and 3-point trail (`Flake_Step`).
#[must_use]
pub fn step_flake(
    dt: f64,
    pos_x: i32,
    pos_y: i32,
    surf_w: i32,
    surf_h: i32,
    wind: f32,
    rand_mod8: i32,
) -> FlakeStepOutput {
    const FALL_SPEED: f64 = 50.0;
    const DRIFT_K: f64 = f64::from_bits(0x3fec_cccc_cccc_cccd); // 0.9
    let dy = (dt * FALL_SPEED) as i32;
    let dx = if surf_w > 0 {
        ((((f64::from(pos_x) / f64::from(surf_w) - 0.5) * f64::from(wind)) * DRIFT_K)
            + f64::from(rand_mod8 - 4)) as i32
    } else {
        rand_mod8 - 4
    };
    let trail = [
        [pos_x + dx / 3, pos_y + dy / 3],
        [pos_x + dx * 2 / 3, pos_y + dy * 2 / 3],
        [pos_x + dx, pos_y + dy],
    ];
    let new_x = pos_x + dx;
    let new_y = pos_y + dy;
    let alive = surf_h > new_y && new_x > 0 && new_x < surf_w;
    FlakeStepOutput {
        trail,
        new_x,
        new_y,
        alive,
    }
}

/// Inputs to [`step_sheet_anim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheetAnimStepInput {
    pub count: i32,
    pub flags: i32,
    pub frame_count: i32,
    pub cols: i32,
    pub quad_count: i32,
    pub frame_time: f64,
    pub duration: f64,
    pub elapsed: f64,
    pub cell_w: f64,
    pub cell_h: f64,
    pub dt: f64,
}

/// Scalar outputs of [`step_sheet_anim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheetAnimStepOutput {
    pub clear_mesh_hidden: bool,
    pub cur_frame: i32,
    pub next_elapsed: f64,
    pub should_finish: bool,
}

/// Computes sprite-sheet frame and fills `out_u`/`out_v` (4 floats per quad) (`SheetAnim_Step`).
pub fn step_sheet_anim(
    input: &SheetAnimStepInput,
    out_u: &mut [[f32; 4]],
    out_v: &mut [[f32; 4]],
) -> SheetAnimStepOutput {
    let clear_mesh_hidden = input.count == 0;
    let elapsed = if clear_mesh_hidden {
        0.0
    } else {
        input.elapsed
    };

    let cur_frame = if input.frame_count <= 0 {
        0
    } else {
        let f = (elapsed / input.frame_time) as i32;
        if (input.flags & 1) != 0 {
            if f < input.frame_count {
                f
            } else {
                input.frame_count - 1
            }
        } else {
            f % input.frame_count
        }
    };

    let (row, col) = if input.cols > 0 {
        (cur_frame / input.cols, cur_frame % input.cols)
    } else {
        (0, 0)
    };

    let n = input.quad_count;
    if n > 0 {
        let count = (n as usize).min(out_u.len()).min(out_v.len());
        let w = input.cell_w;
        let h = input.cell_h;
        let nf = f64::from(n);
        let col_off = f64::from(col) * w;
        for i in 0..count {
            let i_f = i as f64;
            let i1_f = (i + 1) as f64;
            let u0 = (i_f * w / nf + col_off) as f32;
            let u1 = (i1_f * w / nf + col_off) as f32;
            out_u[i] = [u0, u1, u1, u0];
            let v_hi = (f64::from(row + 1) * h) as f32;
            let v_lo = (f64::from(row) * h) as f32;
            out_v[i] = [v_hi, v_hi, v_lo, v_lo];
        }
    }

    let should_finish = input.duration > 0.0 && elapsed > input.duration;
    let next_elapsed = if should_finish {
        elapsed
    } else {
        input.dt + elapsed
    };

    SheetAnimStepOutput {
        clear_mesh_hidden,
        cur_frame,
        next_elapsed,
        should_finish,
    }
}

#[inline]
fn wrap_pi_f64(mut a: f64) -> f64 {
    if !a.is_finite() {
        return a;
    }
    while a > PI_RETAIL {
        a -= TWO_PI_RETAIL;
    }
    while a < NEG_PI_RETAIL {
        a += TWO_PI_RETAIL;
    }
    a
}

#[inline]
fn wrap_pi_f32(mut a: f32) -> f32 {
    if f64::from(a) < NEG_PI_RETAIL {
        a = (f64::from(a) + TWO_PI_RETAIL) as f32;
    }
    if f64::from(a) > PI_RETAIL {
        a = (f64::from(a) - TWO_PI_RETAIL) as f32;
    }
    a
}

#[inline]
fn flare_strength(v: f64) -> f64 {
    let mut x = if v > 1.0 { 1.0 } else { v };
    x *= x;
    x *= x;
    x *= x;
    x *= x;
    x * x
}

/// Inputs to [`sun_flare_pre_apply`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunFlareInput {
    pub azimuth: f64,
    pub elevation: f64,
    pub cam_yaw: f64,
    pub cam_pitch: f64,
    pub viewer_world: Mat3x4,
    pub fov_h: f32,
    pub fov_w: f32,
    pub flags: i32,
    pub ring_count: i32,
    pub game_time: f64,
}

/// Outputs of [`sun_flare_pre_apply`] (Phase 1 of `Sun_FlareStep`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunFlareOutput {
    pub strength: f64,
    pub flare0_mat: Mat3x4,
    pub glow1_hidden: bool,
    pub ring_offsets: [[f32; 3]; 8],
    pub ring_offset_count: usize,
    pub blink_switch_idx: i32,
}

/// Phase 1 of `Sun_FlareStep`: computes strength, `flareNodes[0]` transform,
/// visibility, and standard ring offsets (up to 8) or blink index.
#[must_use]
pub fn sun_flare_pre_apply(input: &SunFlareInput) -> SunFlareOutput {
    let d1 = wrap_pi_f64(input.azimuth - input.cam_yaw);
    let d2 = wrap_pi_f64(input.elevation - input.cam_pitch);
    let v = (d1.cos() + d2.cos() + 2.0) * 0.25;
    let strength = flare_strength(v);

    let inv_cam = input.viewer_world.inverse();
    let rx = Mat3x4::rotation_x(input.elevation as f32);
    let p = openkor_math::Vec3::new(0.0, 1.0, 0.0).transform_point(&rx);
    let rz = Mat3x4::rotation_z(input.azimuth as f32);
    let q_world = crate::arr3(p.transform_point(&rz));
    let mut q = v3(q_world).transform_dir(&inv_cam);

    let (az0, pol0) = q.to_angles();
    let az = wrap_pi_f32((f64::from(az0) - HALF_PI_RETAIL) as f32);
    let pol = wrap_pi_f32((HALF_PI_RETAIL - f64::from(pol0)) as f32);
    q = q.scale(50.0);

    let tr = Mat3x4::translation(q);
    let m_rz = Mat3x4::rotation_z(az);
    let m_rx = Mat3x4::rotation_x(pol);
    let flare0_mat = m_rx.mul_mat(&m_rz).mul_mat(&tr);

    let mut glow1_hidden = false;
    let mut ring_offsets = [[0.0_f32; 3]; 8];
    let mut ring_offset_count = 0usize;
    let mut blink_switch_idx = 0i32;

    if (input.flags & 4) == 0 {
        let hidden = lt_or_unordered(f64::from(q.y), 0.1)
            || f64::from(input.fov_h) * 0.5 < (f64::from(q.x) / f64::from(q.y)).abs()
            || f64::from(input.fov_w) * 0.5 < (f64::from(q.z) / f64::from(q.y)).abs();
        glow1_hidden = hidden || (input.flags & 128) != 0;

        let q2 = q.transform_dir(&flare0_mat);
        let qx = (-f64::from(q2.x)) as f32;
        let qz = (-f64::from(q2.z)) as f32;
        let n = input.ring_count.clamp(0, 8);
        ring_offset_count = n as usize;
        if n > 0 {
            let dn = f64::from(n);
            for (idx, dst) in ring_offsets.iter_mut().take(ring_offset_count).enumerate() {
                let t = f64::from((idx + 2) as i32);
                let tx = (t * f64::from(qx)) as f32;
                let tz = t * f64::from(qz);
                *dst = [(f64::from(tx) / dn) as f32, 0.0, (tz / dn) as f32];
            }
        }
    } else if input.ring_count > 0 {
        blink_switch_idx = ((input.game_time * 10.0) as i32) % input.ring_count;
    }

    SunFlareOutput {
        strength,
        flare0_mat,
        glow1_hidden,
        ring_offsets,
        ring_offset_count,
        blink_switch_idx,
    }
}

/// Phase 2 of `Sun_FlareStep` (`flags & 4` branch after `Node_GetWorld(flareNodes[0])`).
#[must_use]
pub fn sun_flare_ring1_offset(flare0_world: &Mat3x4, elevation: f64) -> [f32; 3] {
    let inv = flare0_world.inverse();
    let i = &inv.m;
    let dx = f64::from(i[6]);
    let dy = i[7];
    let dz = i[8];
    let k = (elevation.sin() * -50.0) as f32;
    [
        (dx * f64::from(k)) as f32,
        (f64::from(dy) * f64::from(k)) as f32,
        (f64::from(dz) * f64::from(k)) as f32,
    ]
}

/// Computes translation offset for `Layer_Follow` .
#[must_use]
pub fn layer_follow_offset(
    a_pos: [f32; 3],
    b_pos: [f32; 3],
    dir: [f32; 3],
    layer_height: f32,
) -> [f32; 3] {
    const EPS_DIST: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
    const SMALL_K: f32 = f32::from_bits(0x3dcc_cccd); // 0.1f

    let dist = (f64::from(b_pos[2]) - f64::from(a_pos[2])) * f64::from(dir[2])
        + (f64::from(b_pos[1]) - f64::from(a_pos[1])) * f64::from(dir[1])
        + (f64::from(b_pos[0]) - f64::from(a_pos[0])) * f64::from(dir[0]);
    if dist.abs() > EPS_DIST {
        let t = dist.abs();
        [
            (t * f64::from(dir[0])) as f32,
            (t * f64::from(dir[1])) as f32,
            (t * f64::from(dir[2])) as f32,
        ]
    } else {
        let x = f64::from(dir[0]) * f64::from(SMALL_K);
        let y = dir[1] * SMALL_K;
        let z = dir[2] * SMALL_K;
        [
            (x * f64::from(layer_height)) as f32,
            y * layer_height,
            z * layer_height,
        ]
    }
}

// ---------------------------------------------------------------------------
// Unit tests

#[cfg(test)]
mod tests {
    use openkor_vfs::MemoryVfs;

    use super::*;

    const SAMPLE_WEATHER_INI: &[u8] = b"\
[WEATHER1]\r\n\
frpl_badnight\t=1\r\n\
frpl_goodnight\t=0.6 ; trailing comment\r\n\
fogn_badnight\t=20\r\n\
fogn_goodday\t=N_SENTINEL\r\n\
fog_badnight\t=  17 22 25\r\n\
moon_goodnight\t=  25 51 64\t;46 92 115\r\n\
envamb_goodsrise=  81 68 102\t;64 54 80\t;96 92 102\r\n\
rain=on\r\n\
sun=ON\r\n\
thund=off\r\n\
[WEATHER2]\r\n\
fog_goodday=255 128 0\r\n";

    #[test]
    fn settings_parse_inline_comments_defaults_and_case_sensitive_flags() {
        let vfs = MemoryVfs::new();
        vfs.write("WEATHER.INI", SAMPLE_WEATHER_INI).unwrap();
        let settings = WeatherSettings::load_from_vfs(&vfs, ".\\weather.ini").unwrap();

        let w1 = &settings.presets[0];
        assert!((w1.far_plane[0] - 1.0).abs() < 1e-6);
        assert!((w1.far_plane[2] - 0.6).abs() < 1e-6);
        assert!((w1.fog_near[0] - 20.0).abs() < 1e-6);
        // 'N' sentinel falls back to retail default 800.0
        assert!((w1.fog_near[3] - 800.0).abs() < 1e-6);
        // Missing keys keep defaults
        assert!((w1.fog_far[3] - 1300.0).abs() < 1e-6);
        // Inline comment ignored cleanly
        assert!((w1.moon[4][0] - (25.0 * INV_255) as f32).abs() < 1e-6);
        assert!((w1.moon[4][2] - (64.0 * INV_255) as f32).abs() < 1e-6);
        assert!((w1.env_amb[5][0] - (81.0 * INV_255) as f32).abs() < 1e-6);
        // rain="on" -> 1, sun="ON" -> 0 (case-sensitive!), thund="off" -> 0
        assert_eq!(w1.flags, 1);

        // Missing rain/sun/thund keys in WEATHER2 default to "on" -> flags == 7
        assert_eq!(settings.presets[1].flags, 7);
        assert!((settings.presets[1].fog[6][0] - 1.0).abs() < 1e-6);

        // Missing file returns VfsError::NotFound
        assert!(WeatherSettings::load_from_vfs(&vfs, "missing.ini").is_err());
    }

    #[test]
    fn settings_zone_mix_regimes_and_blend4() {
        let settings = WeatherSettings::from_ini_bytes(SAMPLE_WEATHER_INI);
        assert_eq!(color_parse(b"255 0"), [1.0, 0.0, 0.0]);
        assert_eq!(
            color_lerp([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5),
            [0.5, 0.5, 0.0]
        );
        assert_eq!(
            color_lerp([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], f32::NAN),
            [0.0, 1.0, 0.0]
        );

        // Folded a > 0.5 equals 1 - a
        let b1 = blend4(0.25, 0.4, [10.0, 20.0, 30.0, 40.0]);
        let b2 = blend4(0.75, 0.4, [10.0, 20.0, 30.0, 40.0]);
        assert!((b1 - b2).abs() < 1e-12);

        let mut mix = WeatherMix {
            zones: [0, 1, 0, 1],
            u: 0.5,
            v: 0.5,
        };
        let c = mix.mix_sky_color(&settings, WeatherColorTable::Fog, 0.0, 0.6, 0.8, 0);
        assert!(c.iter().all(|ch| ch.is_finite()));
        let s = mix.mix_scalar(&settings, WeatherScalarTable::FogFar, 0.3, 0.7);
        assert!(s.is_finite() && s > 0.0);

        mix.set_zone_mix(5, 0.25);
        assert_eq!(mix.zones[0], 5);
        assert_eq!(mix.zones[2], 5);
        assert!((mix.v - 0.25).abs() < 1e-6);

        // Out-of-range zone index does not panic
        mix.zones = [99, 99, 99, 99];
        let safe = mix.mix_scalar(&settings, WeatherScalarTable::FarPlane, 0.2, 0.5);
        assert!(safe.is_finite());
    }

    #[test]
    fn state_wave_sky_daylight_demo_and_pl1_roundtrip() {
        let settings = WeatherSettings::from_ini_bytes(SAMPLE_WEATHER_INI);
        let mut mix = WeatherMix::default();
        let mut st = WeatherState::default();
        st.set_schedule(12.0, 0.25, 24.0, 1.0);
        assert!((st.sun_angle - 0.25 * TWO_PI_RETAIL).abs() < 1e-12);

        // Pl1TimeStream & net-955 round-trip
        let ts = st.to_pl1_time();
        assert!((ts.hour - 12.0).abs() < 1e-12);
        assert!((ts.day_scaled - 0.25).abs() < 1e-6);
        assert!((ts.weather_speed - 0.5).abs() < 1e-6);
        let mut st2 = WeatherState::default();
        st2.apply_pl1_time(ts, 24.0, 1.0);
        assert!((st2.hour - 12.0).abs() < 1e-12);
        assert!((st2.sun_angle - st.sun_angle).abs() < 1e-6);

        let net = st.pack_net_weather();
        st2.apply_net_weather(net[0], net[1], Some(net[2]));
        assert!((st2.wave_scale - 0.5).abs() < 1e-6);

        // NaN wave clamps to 0.0
        assert_eq!(wave_value(0.5, 0.0, f64::NAN, 0.0), 0.0);

        // Composed step_frame & lightning flash override
        let out = st.step_frame(&settings, &mut mix, 0.05, 0.0, 2, true);
        assert_eq!(out.sky.sky_amb_rgb, [0.9, 1.0, 1.0]);
        assert_eq!(out.sky.env_amb_rgb, [0.9, 1.0, 1.0]);
        assert!(out.daylight.stillness >= 0.0 && out.daylight.stillness <= 1.0);

        // Evening switch activation around 22.0h
        st.hour = 22.0;
        let out_night = st.step_frame(&settings, &mut mix, 0.0, 1.0, 0, true);
        assert_eq!(out_night.sky.switch_states[0], 1); // 21.6 < 22.0 < 23.6

        // Demo cycle transitions through phases without hanging on Inf
        st.demo_mode = true;
        st.demo_phase = 2;
        st.hour = 23.999;
        st.day_len = 0.001;
        let _ = st.advance_frame(1.0, 1.0, 1.0);
        assert_eq!(st.demo_phase, 3);
        st.hour = f64::INFINITY;
        let _ = st.advance_frame(0.0, 1.0, 1.0);
    }

    #[test]
    fn water_windscreen_flake_sheet_flare_and_layer_follow() {
        let params = WaterWaveParams {
            dir1: [1.0, 0.0, 0.0],
            dir2: [0.0, 1.0, 0.0],
            wave_len1: 20.0,
            wave_len2: 25.0,
            amplitude: 0.35,
            world_time: 12.5,
        };
        let (h, n) = water_height_normal(&params, 3.0, 4.0);
        assert!((h - water_height(&params, 3.0, 4.0)).abs() < 1e-12);
        assert!(n[2] > 0.5 && n.iter().all(|c| c.is_finite()));

        // Water wind smoothing starts from 1.0
        let wl = step_water_wind_level(WATER_WIND_SMOOTH_INIT, 2.0, 1.5);
        assert!((wl.smooth - (0.002 * 0.4 + 0.998 * 1.0)).abs() < 1e-9);
        assert!((wl.wave_level64 - wl.wave_level96 * 0.5).abs() < 1e-12);

        // Windscreen wiper updates even when post_event1_and_return triggers
        let ws = step_windscreen_kinematics(&WindscreenStepInput {
            dt: 0.1,
            flags: 4 | 1,
            wiper_angle: 1.0,
            wiper_dir: 1,
            wiper_min: -0.5,
            wiper_done: 0,
            rain_rate: 20.0,
            speed: 5.0,
            drop_accum: 0.0,
            splash_accum: 0.0,
            has_surfaces: true,
            active_drops: 0,
        });
        assert!(ws.post_event1_and_return);
        assert!(ws.wiper_angle < 1.0);
        let seg = wiper_blade_segment(1.0, 64, 234, 61, 190);
        assert_ne!(seg, [0; 4]);

        // Flake step
        let fl = step_flake(0.1, 100, 50, 256, 256, 10.0, 4);
        assert!(fl.alive);
        assert_eq!(fl.new_y, 55);

        // Sheet anim guards zero counts cleanly
        let mut u = [[0.0; 4]; 2];
        let mut v = [[0.0; 4]; 2];
        let sh = step_sheet_anim(
            &SheetAnimStepInput {
                count: 1,
                flags: 0,
                frame_count: 0,
                cols: 0,
                quad_count: 2,
                frame_time: 0.1,
                duration: 1.0,
                elapsed: 0.2,
                cell_w: 0.25,
                cell_h: 0.5,
                dt: 0.05,
            },
            &mut u,
            &mut v,
        );
        assert_eq!(sh.cur_frame, 0);
        assert!(!sh.should_finish);

        // Sun flare guards Inf without hanging
        let sf = sun_flare_pre_apply(&SunFlareInput {
            azimuth: f64::INFINITY,
            elevation: 0.3,
            cam_yaw: 0.0,
            cam_pitch: 0.0,
            viewer_world: Mat3x4::IDENTITY,
            fov_h: 1.0,
            fov_w: 1.0,
            flags: 0,
            ring_count: 4,
            game_time: 1.0,
        });
        assert_eq!(sf.ring_offset_count, 4);
        let r1 = sun_flare_ring1_offset(&Mat3x4::IDENTITY, 0.5);
        assert!((r1[2] - (0.5_f64.sin() * -50.0) as f32).abs() < 1e-5);

        // Layer follow offset
        let off = layer_follow_offset([0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 1.0], 10.0);
        assert!((off[2] - 5.0).abs() < 1e-5);
        let small = layer_follow_offset([0.0, 0.0, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, 1.0], 10.0);
        assert!((small[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn apply_sky_zone_rotation_wraps_unsigned_without_overflow() {
        let settings = WeatherSettings::default();
        let mut st = WeatherState {
            hour: 2.5, // day_phase = 0.5 / 24 < 0.05
            ..WeatherState::default()
        };
        st.prepare_frame();

        let mut mix = WeatherMix::default();
        mix.zones[1] = i32::MAX as u32; // 0x7fff_ffff -> wraps to 0x8000_0000 % 4 == 0
        let _ = st.apply_sky(&settings, &mut mix, 0, 1.0, true);
        assert_eq!(mix.zones[3], 0);

        mix.zones[1] = u32::MAX - 1; // 0xffff_fffe -> wraps to 0xffff_ffff % 4 == 3
        let _ = st.apply_sky(&settings, &mut mix, 0, 1.0, true);
        assert_eq!(mix.zones[3], 3);
    }
}
