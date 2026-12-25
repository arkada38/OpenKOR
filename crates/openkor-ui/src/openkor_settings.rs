//! Unified OpenKOR user preferences (`openkor.ini`) with one-time non-destructive migration
//! from legacy `dev_menu.ini` user keys and per-field CLI-override shadow tracking.
//!
//! Strictly pure-Rust & zero external config dependencies: parsed via
//! `openkor_formats::ini::IniDocument` and persisted atomically over `openkor_vfs::Vfs`.
//! Retail `TRUCK.INI` is never touched by OpenKOR-only keys.

use openkor_formats::ini::IniDocument;
use openkor_vfs::Vfs;

use crate::hud::{TOP_HUD_MAX_GAP_PX, TOP_HUD_SCALE_PCT_MAX, TOP_HUD_SCALE_PCT_MIN, TopHudConfig};
use crate::input::{TOUCH_MAX_SAFE_INSET_PX, TouchHudConfig, TouchSteerMode};

/// VFS filename for OpenKOR user-facing preferences.
pub const OPENKOR_INI_PATH: &str = "openkor.ini";

/// Sentinel value for HiDPI-aware automatic 3D internal render scaling (`"auto"` in `openkor.ini`).
/// Deviation DEV-041.
pub const RENDER_SCALE_PCT_AUTO: u32 = 0;
/// Minimum explicit 3D internal render scale percentage (`50%` = `0.50x`).
pub const RENDER_SCALE_PCT_MIN: u32 = 50;
/// Maximum explicit 3D internal render scale percentage (`150%` = `1.50x`).
pub const RENDER_SCALE_PCT_MAX: u32 = 150;
/// Minimum draw-distance scale percentage (`100%` = `1.0x`, bit-identical to retail).
pub const DRAW_DISTANCE_PCT_MIN: u32 = 100;
/// Maximum draw-distance scale percentage (`200%` = `2.0x`).
pub const DRAW_DISTANCE_PCT_MAX: u32 = 200;
/// Minimum unified zoom `xpyramid` in centi-units (`100` = `1.00`, narrow telephoto zoom via `Home`).
pub const ZOOM_XPYRAMID_CENTI_MIN: u32 = 100;
/// Maximum unified zoom `xpyramid` in centi-units (`240` = `2.40`, wide FOV via `End`).
pub const ZOOM_XPYRAMID_CENTI_MAX: u32 = 240;
/// Default unified zoom `xpyramid` in centi-units (`160` = `1.60`, retail baseline).
pub const ZOOM_XPYRAMID_CENTI_DEFAULT: u32 = 160;
/// Minimum map/minimap road line thickness percentage (`75%`).
pub const MAP_LINE_WIDTH_PCT_MIN: u32 = 75;
/// Maximum map/minimap road line thickness percentage (`200%`).
pub const MAP_LINE_WIDTH_PCT_MAX: u32 = 200;
/// Minimum map/minimap icon and label scale percentage (`75%`).
pub const MAP_ICON_SCALE_PCT_MIN: u32 = 75;
/// Maximum map/minimap icon and label scale percentage (`175%`).
pub const MAP_ICON_SCALE_PCT_MAX: u32 = 175;
/// Default full lock-to-lock 3D cabin steering wheel rotation in degrees (`900°` = 2.5 turns).
pub const STEERING_WHEEL_DEG_DEFAULT: u32 = 900;
/// Discrete UI presets for full lock-to-lock 3D cabin steering wheel rotation (`180°` = Classic retail).
pub const STEERING_WHEEL_DEG_PRESETS: [u32; 4] = [180, 540, 720, 900];
/// Minimum mouse-look sensitivity percentage (`25%`).
pub const MOUSE_LOOK_SENS_PCT_MIN: u32 = 25;
/// Maximum mouse-look sensitivity percentage (`200%`).
pub const MOUSE_LOOK_SENS_PCT_MAX: u32 = 200;
/// Discrete UI presets for mouse-look sensitivity (`%`).
pub const MOUSE_LOOK_SENS_PRESETS_PCT: [u32; 6] = [50, 75, 100, 125, 150, 200];
/// Maximum presentation-only cab camera inertia percentage (`100%`).
pub const CAB_INERTIA_PCT_MAX: u32 = 100;
/// Default presentation-only cab camera inertia percentage (`50%`).
pub const CAB_INERTIA_PCT_DEFAULT: u32 = 50;
/// Discrete UI presets for cab camera inertia (`0%` = Classic rigid cab).
pub const CAB_INERTIA_PRESETS_PCT: [u32; 5] = [0, 25, 50, 75, 100];

/// Clamps steering wheel lock-to-lock angle to the valid range `[180, 900]` degrees.
#[inline]
#[must_use]
pub const fn normalize_steering_wheel_deg(deg: u32) -> u32 {
    if deg < 180 {
        180
    } else if deg > 900 {
        900
    } else {
        deg
    }
}

/// Discrete UI presets for 3D Render Scale (`0` = HiDPI Auto, otherwise explicit `%`).
pub const RENDER_SCALE_PRESETS_PCT: [u32; 9] =
    [RENDER_SCALE_PCT_AUTO, 50, 60, 75, 85, 100, 115, 125, 150];
/// Discrete UI presets for Draw Distance (`%`).
pub const DRAW_DISTANCE_PRESETS_PCT: [u32; 5] = [100, 125, 150, 175, 200];
/// Discrete UI presets for FPS Cap (`0` = uncapped).
pub const FPS_CAP_PRESETS: [u32; 7] = [0, 30, 60, 90, 120, 144, 240];
/// Discrete UI presets for map/minimap road line thickness (`%`).
pub const MAP_LINE_WIDTH_PRESETS_PCT: [u32; 5] = [75, 100, 125, 150, 200];
/// Discrete UI presets for map/minimap icon and label scale (`%`).
pub const MAP_ICON_SCALE_PRESETS_PCT: [u32; 5] = [75, 100, 125, 150, 175];

/// Normalizes a requested MSAA sample count to `{1, 2, 4}`.
#[inline]
#[must_use]
pub const fn normalize_msaa_samples(samples: u32) -> u32 {
    if samples >= 4 {
        4
    } else if samples >= 2 {
        2
    } else {
        1
    }
}

/// Clamps a requested MSAA sample count to the highest adapter-supported sample count `<= samples`.
#[inline]
#[must_use]
pub const fn clamp_msaa_to_supported(samples: u32, supported_mask: u8) -> u32 {
    let mask = supported_mask | 0b001;
    let norm = normalize_msaa_samples(samples);
    if norm >= 4 && (mask & 0b100) != 0 {
        4
    } else if norm >= 2 && (mask & 0b010) != 0 {
        2
    } else {
        1
    }
}

/// Steps MSAA through adapter-supported sample counts (`dir >= 0` forward, `dir < 0` backward).
#[must_use]
pub fn step_supported_msaa(curr: u32, supported_mask: u8, dir: i32) -> u32 {
    const PRESETS: [(u32, u8); 3] = [(1, 0b001), (2, 0b010), (4, 0b100)];
    let mask = supported_mask | 0b001;
    let norm = normalize_msaa_samples(curr);
    let start = PRESETS.iter().position(|&(v, _)| v == norm).unwrap_or(0);
    let len = PRESETS.len();
    for step in 1..=len {
        let idx = if dir >= 0 {
            (start + step) % len
        } else {
            (start + len - (step % len)) % len
        };
        let (val, bit) = PRESETS[idx];
        if (mask & bit) != 0 {
            return val;
        }
    }
    1
}

/// Steps a `u32` value forward or backward through a sorted preset table (wrapping around).
#[must_use]
pub fn step_preset_u32(curr: u32, presets: &[u32], dir: i32) -> u32 {
    if presets.is_empty() {
        return curr;
    }
    if let Some(pos) = presets.iter().position(|&v| v == curr) {
        let len = presets.len();
        let next = if dir >= 0 {
            (pos + 1) % len
        } else {
            (pos + len - 1) % len
        };
        presets[next]
    } else if dir >= 0 {
        presets
            .iter()
            .copied()
            .find(|&v| v > curr)
            .unwrap_or(presets[0])
    } else {
        presets
            .iter()
            .rev()
            .copied()
            .find(|&v| v < curr)
            .unwrap_or(presets[presets.len() - 1])
    }
}

/// Human-readable MSAA label for UI rows and `dev_menu` Tab 5.
#[must_use]
pub const fn msaa_label(samples: u32) -> &'static str {
    match normalize_msaa_samples(samples) {
        2 => "2x",
        4 => "4x",
        _ => "Выкл",
    }
}

/// Human-readable FPS cap label for UI rows and `dev_menu` Tab 5.
#[must_use]
pub fn fps_cap_label(cap: u32) -> String {
    if cap == 0 {
        "Без лим.".to_owned()
    } else {
        cap.to_string()
    }
}

/// High-level graphics quality preset (`openkor.ini` `[GRAPHICS] preset`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GraphicsPreset {
    #[default]
    Classic,
    Low,
    Medium,
    High,
    Ultra,
    Custom,
}

impl GraphicsPreset {
    /// Parses a preset name case-insensitively, defaulting to [`Self::Classic`].
    #[must_use]
    pub fn from_ini_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "ultra" => Self::Ultra,
            "custom" => Self::Custom,
            _ => Self::Classic,
        }
    }

    /// Canonical ASCII INI token written to `openkor.ini`.
    #[must_use]
    pub const fn as_ini_str(self) -> &'static str {
        match self {
            Self::Classic => "Classic",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
            Self::Custom => "Custom",
        }
    }

    /// Steps through selectable presets (`Classic -> Low -> Medium -> High -> Ultra`, wrapping).
    #[must_use]
    pub const fn step(self, dir: i32) -> Self {
        const ORDER: [GraphicsPreset; 5] = [
            GraphicsPreset::Classic,
            GraphicsPreset::Low,
            GraphicsPreset::Medium,
            GraphicsPreset::High,
            GraphicsPreset::Ultra,
        ];
        let idx = match self {
            Self::Classic => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
            Self::Ultra => 4,
            Self::Custom => {
                return if dir >= 0 { Self::Classic } else { Self::Ultra };
            }
        };
        let next = if dir >= 0 {
            (idx + 1) % ORDER.len()
        } else {
            (idx + ORDER.len() - 1) % ORDER.len()
        };
        ORDER[next]
    }
}

/// Dynamic sun/moon Cascaded Shadow Map quality (`openkor.ini` `[GRAPHICS] shadows`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShadowQuality {
    #[default]
    Off = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Ultra = 4,
}

impl ShadowQuality {
    /// Parses a case-insensitive INI/CLI token (`off`/`low`/`medium`/`high`/`ultra`).
    #[must_use]
    pub fn from_ini_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(Self::Off),
            "low" | "1" => Some(Self::Low),
            "medium" | "med" | "2" => Some(Self::Medium),
            "high" | "3" => Some(Self::High),
            "ultra" | "4" => Some(Self::Ultra),
            _ => None,
        }
    }

    /// Canonical lowercase ASCII INI token written to `openkor.ini`.
    #[must_use]
    pub const fn as_ini_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Ultra => "ultra",
        }
    }

    /// Russian UI label for Graphics Settings screen.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Off => "Выкл",
            Self::Low => "Низкие",
            Self::Medium => "Средние",
            Self::High => "Высокие",
            Self::Ultra => "Ультра",
        }
    }

    /// Preset-derived default shadow quality (used by `apply_preset` and pre-Phase-4 INI upgrade).
    #[must_use]
    pub const fn default_for_preset(preset: GraphicsPreset) -> Self {
        match preset {
            GraphicsPreset::Classic | GraphicsPreset::Custom => Self::Off,
            GraphicsPreset::Low => Self::Low,
            GraphicsPreset::Medium => Self::Medium,
            GraphicsPreset::High => Self::High,
            GraphicsPreset::Ultra => Self::Ultra,
        }
    }

    /// Steps through `Off -> Low -> Medium -> High -> Ultra` (wrapping).
    #[must_use]
    pub const fn step(self, dir: i32) -> Self {
        const ORDER: [ShadowQuality; 5] = [
            ShadowQuality::Off,
            ShadowQuality::Low,
            ShadowQuality::Medium,
            ShadowQuality::High,
            ShadowQuality::Ultra,
        ];
        let idx = self as usize;
        let next = if dir >= 0 {
            (idx + 1) % ORDER.len()
        } else {
            (idx + ORDER.len() - 1) % ORDER.len()
        };
        ORDER[next]
    }
}

/// Dynamic environment cubemap & wet-road reflection quality (`openkor.ini` `[GRAPHICS] reflections`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReflectionQuality {
    #[default]
    Off = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Ultra = 4,
}

impl ReflectionQuality {
    /// Parses a case-insensitive INI/CLI token (`off`/`low`/`medium`/`high`/`ultra`).
    #[must_use]
    pub fn from_ini_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(Self::Off),
            "low" | "1" => Some(Self::Low),
            "medium" | "med" | "2" => Some(Self::Medium),
            "high" | "3" => Some(Self::High),
            "ultra" | "4" => Some(Self::Ultra),
            _ => None,
        }
    }

    /// Canonical lowercase ASCII INI token written to `openkor.ini`.
    #[must_use]
    pub const fn as_ini_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Ultra => "ultra",
        }
    }

    /// Russian UI label for Graphics Settings screen.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Off => "Выкл",
            Self::Low => "Низкие",
            Self::Medium => "Средние",
            Self::High => "Высокие",
            Self::Ultra => "Ультра",
        }
    }

    /// Preset-derived default reflection quality (used by `apply_preset` and pre-Phase-5 INI upgrade).
    #[must_use]
    pub const fn default_for_preset(preset: GraphicsPreset) -> Self {
        match preset {
            GraphicsPreset::Classic | GraphicsPreset::Custom => Self::Off,
            GraphicsPreset::Low => Self::Low,
            GraphicsPreset::Medium => Self::Medium,
            GraphicsPreset::High => Self::High,
            GraphicsPreset::Ultra => Self::Ultra,
        }
    }

    /// Steps through `Off -> Low -> Medium -> High -> Ultra` (wrapping).
    #[must_use]
    pub const fn step(self, dir: i32) -> Self {
        const ORDER: [ReflectionQuality; 5] = [
            ReflectionQuality::Off,
            ReflectionQuality::Low,
            ReflectionQuality::Medium,
            ReflectionQuality::High,
            ReflectionQuality::Ultra,
        ];
        let idx = self as usize;
        let next = if dir >= 0 {
            (idx + 1) % ORDER.len()
        } else {
            (idx + ORDER.len() - 1) % ORDER.len()
        };
        ORDER[next]
    }
}

/// Collision physics solver backend preference (`openkor.ini` `[PHYSICS] collision_solver`).
///
/// Kept as a leaf UI/config enum so `openkor-ui` stays independent of `openkor-physics`.
// Deviation DEV-049: user-selectable Modern vs Classic collision solver preference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CollisionPhysicsMode {
    Classic = 0,
    #[default]
    Modern = 1,
}

impl CollisionPhysicsMode {
    /// Parses a case-insensitive INI/CLI token (`modern` | `classic`).
    #[must_use]
    pub fn from_ini_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "classic" => Some(Self::Classic),
            "modern" => Some(Self::Modern),
            _ => None,
        }
    }

    /// Canonical lowercase ASCII INI token written to `openkor.ini`.
    #[must_use]
    pub const fn as_ini_str(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Modern => "modern",
        }
    }

    /// Russian UI label for Settings screen.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Classic => "Классическая",
            Self::Modern => "Современная",
        }
    }

    /// Toggles between [`Self::Modern`] and [`Self::Classic`].
    #[must_use]
    pub const fn toggle(self) -> Self {
        match self {
            Self::Classic => Self::Modern,
            Self::Modern => Self::Classic,
        }
    }
}

/// Unified OpenKOR user-facing preferences persisted in `openkor.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenKorSettings {
    // [GRAPHICS]
    pub preset: GraphicsPreset,
    pub msaa_samples: u32,
    pub render_scale_pct: u32,
    pub no_lod: bool,
    pub draw_distance_pct: u32,
    pub clustered_lighting: bool,
    pub shadows: ShadowQuality,
    pub reflections: ReflectionQuality,
    pub bloom: bool,
    pub ao: bool,
    pub fxaa: bool,
    pub atmospheric_fog: bool,
    pub tire_smoke: bool,
    // [DISPLAY]
    pub vsync: bool,
    pub max_fps: u32,
    pub render_interpolation: bool,
    pub unified_zoom: bool,
    /// Unified `Home`/`End` zoom `xpyramid` stored in centi-units (`100..=240` -> `1.00..=2.40`)
    /// so [`OpenKorSettings`] preserves `Eq`.
    pub zoom_xpyramid_centi: u32,
    // [HUD]
    pub top_hud: TopHudConfig,
    /// Full-map and minimap road line thickness scale (`75..=200`, default `100`).
    pub map_line_width_pct: u32,
    /// Full-map and minimap icon/label scale (`75..=175`, default `100`).
    pub map_icon_scale_pct: u32,
    // [CAMERA] (Deviation DEV-043: strictly presentation-only driving feel & camera controls)
    /// Full lock-to-lock 3D cabin steering wheel rotation in degrees (`180` Classic .. `900`, default `900`).
    pub steering_wheel_deg: u32,
    /// Enables RMB-drag mouse look in cab & exterior chase views + mouse-wheel chase zoom.
    pub mouse_look: bool,
    /// Mouse-look sensitivity percentage (`25..=200`, default `100`).
    pub mouse_look_sensitivity_pct: u32,
    /// Gently turns the in-cab camera into the steering direction when driving forward.
    pub look_to_apex: bool,
    /// Presentation-only cab head inertia intensity (`0..=100`, `0` = Classic rigid cab, default `50`).
    pub cab_inertia_pct: u32,
    // [TOUCH]
    pub touch_hud: TouchHudConfig,
    // [PHYSICS] (Deviation DEV-049: orthogonal to graphics presets)
    pub collision_solver: CollisionPhysicsMode,
}

impl Default for OpenKorSettings {
    fn default() -> Self {
        Self {
            preset: GraphicsPreset::Classic,
            msaa_samples: 1,
            render_scale_pct: 100,
            no_lod: false,
            draw_distance_pct: 100,
            clustered_lighting: false,
            shadows: ShadowQuality::Off,
            reflections: ReflectionQuality::Off,
            bloom: false,
            ao: false,
            fxaa: false,
            atmospheric_fog: false,
            tire_smoke: false,
            vsync: true,
            max_fps: 0,
            render_interpolation: true,
            unified_zoom: false,
            zoom_xpyramid_centi: ZOOM_XPYRAMID_CENTI_DEFAULT,
            top_hud: TopHudConfig::default(),
            map_line_width_pct: 100,
            map_icon_scale_pct: 100,
            steering_wheel_deg: STEERING_WHEEL_DEG_DEFAULT,
            mouse_look: true,
            mouse_look_sensitivity_pct: 100,
            look_to_apex: false,
            cab_inertia_pct: CAB_INERTIA_PCT_DEFAULT,
            touch_hud: TouchHudConfig {
                steer_mode: TouchSteerMode::Buttons,
                safe_inset_px: if cfg!(target_os = "android") { 36 } else { 0 },
            },
            collision_solver: CollisionPhysicsMode::Modern,
        }
    }
}

impl OpenKorSettings {
    /// Returns the unified zoom `xpyramid` in `[1.00, 2.40]`.
    #[inline]
    #[must_use]
    pub fn zoom_xpyramid(&self) -> f32 {
        (self
            .zoom_xpyramid_centi
            .clamp(ZOOM_XPYRAMID_CENTI_MIN, ZOOM_XPYRAMID_CENTI_MAX) as f32)
            / 100.0
    }

    /// Updates `zoom_xpyramid_centi` from a floating-point `xpyramid` clamped to `[1.00, 2.40]`.
    #[inline]
    pub fn set_zoom_xpyramid(&mut self, value: f32) {
        if value.is_finite() {
            self.zoom_xpyramid_centi = ((value.clamp(1.0, 2.4) * 100.0).round() as u32)
                .clamp(ZOOM_XPYRAMID_CENTI_MIN, ZOOM_XPYRAMID_CENTI_MAX);
        }
    }
    /// Returns `true` when 3D internal render scale is set to HiDPI automatic mode (`"auto"`).
    #[inline]
    #[must_use]
    pub const fn is_auto_render_scale(&self) -> bool {
        self.render_scale_pct == RENDER_SCALE_PCT_AUTO
    }

    /// Returns the explicit 3D render scale multiplier in `[0.50, 1.50]` (`1.0` fallback when in
    /// HiDPI automatic mode without a viewport size).
    #[inline]
    #[must_use]
    pub fn render_scale(&self) -> f32 {
        if self.is_auto_render_scale() {
            1.0
        } else {
            (self
                .render_scale_pct
                .clamp(RENDER_SCALE_PCT_MIN, RENDER_SCALE_PCT_MAX) as f32)
                / 100.0
        }
    }

    /// Returns the draw-distance scale multiplier in `[1.0, 2.0]`.
    #[inline]
    #[must_use]
    pub fn draw_distance_scale(&self) -> f32 {
        (self
            .draw_distance_pct
            .clamp(DRAW_DISTANCE_PCT_MIN, DRAW_DISTANCE_PCT_MAX) as f32)
            / 100.0
    }

    /// Applies a [`GraphicsPreset`], clamping MSAA to `supported_msaa_mask`.
    pub fn apply_preset(&mut self, preset: GraphicsPreset, supported_msaa_mask: u8) {
        self.preset = preset;
        match preset {
            GraphicsPreset::Classic => {
                self.msaa_samples = 1;
                self.render_scale_pct = 100;
                self.no_lod = false;
                self.draw_distance_pct = 100;
                self.clustered_lighting = false;
                self.shadows = ShadowQuality::Off;
                self.reflections = ReflectionQuality::Off;
                self.bloom = false;
                self.ao = false;
                self.fxaa = false;
                self.atmospheric_fog = false;
                self.tire_smoke = false;
            }
            GraphicsPreset::Low => {
                self.msaa_samples = 1;
                self.render_scale_pct = 75;
                self.no_lod = false;
                self.draw_distance_pct = 100;
                self.clustered_lighting = true;
                self.shadows = ShadowQuality::Low;
                self.reflections = ReflectionQuality::Low;
                self.bloom = true;
                self.ao = false;
                self.fxaa = true;
                self.atmospheric_fog = true;
                self.tire_smoke = true;
            }
            GraphicsPreset::Medium => {
                self.msaa_samples = clamp_msaa_to_supported(2, supported_msaa_mask);
                self.render_scale_pct = RENDER_SCALE_PCT_AUTO;
                self.no_lod = false;
                self.draw_distance_pct = 125;
                self.clustered_lighting = true;
                self.shadows = ShadowQuality::Medium;
                self.reflections = ReflectionQuality::Medium;
                self.bloom = true;
                self.ao = false;
                self.fxaa = true;
                self.atmospheric_fog = true;
                self.tire_smoke = true;
            }
            GraphicsPreset::High => {
                self.msaa_samples = clamp_msaa_to_supported(4, supported_msaa_mask);
                self.render_scale_pct = RENDER_SCALE_PCT_AUTO;
                self.no_lod = true;
                self.draw_distance_pct = 150;
                self.clustered_lighting = true;
                self.shadows = ShadowQuality::High;
                self.reflections = ReflectionQuality::High;
                self.bloom = true;
                self.ao = !cfg!(target_os = "android");
                self.fxaa = true;
                self.atmospheric_fog = true;
                self.tire_smoke = true;
            }
            GraphicsPreset::Ultra => {
                self.msaa_samples = clamp_msaa_to_supported(4, supported_msaa_mask);
                self.render_scale_pct = RENDER_SCALE_PCT_AUTO;
                self.no_lod = true;
                self.draw_distance_pct = 200;
                self.clustered_lighting = true;
                self.shadows = ShadowQuality::Ultra;
                self.reflections = ReflectionQuality::Ultra;
                self.bloom = true;
                self.ao = !cfg!(target_os = "android");
                self.fxaa = true;
                self.atmospheric_fog = true;
                self.tire_smoke = true;
            }
            GraphicsPreset::Custom => {}
        }
    }

    /// Parses `openkor.ini` via `openkor_formats::ini::IniDocument`.
    ///
    /// Integer fields use strict `get_utf8` + `.parse::<u32>()` so malformed strings fall back to
    /// safe defaults rather than clamping `0`. Unknown keys are ignored for forward compatibility.
    #[must_use]
    pub fn parse_openkor_ini(bytes: &[u8]) -> Self {
        let doc = IniDocument::parse(bytes);
        let mut s = Self::default();

        if let Some(v) = doc.get_utf8("GRAPHICS", "preset") {
            s.preset = GraphicsPreset::from_ini_str(&v);
            // Preset defaults for pre-Phase 3/4 INI files lacking explicit `clustered_lighting` or `shadows`:
            s.clustered_lighting = matches!(
                s.preset,
                GraphicsPreset::Low
                    | GraphicsPreset::Medium
                    | GraphicsPreset::High
                    | GraphicsPreset::Ultra
            );
            s.shadows = ShadowQuality::default_for_preset(s.preset);
            s.reflections = ReflectionQuality::default_for_preset(s.preset);
            s.bloom = matches!(
                s.preset,
                GraphicsPreset::Low
                    | GraphicsPreset::Medium
                    | GraphicsPreset::High
                    | GraphicsPreset::Ultra
            );
            s.ao = !cfg!(target_os = "android")
                && matches!(s.preset, GraphicsPreset::High | GraphicsPreset::Ultra);
            s.fxaa = s.bloom;
            s.atmospheric_fog = s.bloom;
            s.tire_smoke = s.bloom;
        }
        if let Some(v) = parse_u32_field(&doc, "GRAPHICS", "msaa") {
            s.msaa_samples = normalize_msaa_samples(v);
        }
        if let Some(raw) = doc.get_utf8("GRAPHICS", "render_scale_pct") {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("auto") {
                s.render_scale_pct = RENDER_SCALE_PCT_AUTO;
            } else if let Ok(v) = trimmed.parse::<u32>() {
                s.render_scale_pct = if v == RENDER_SCALE_PCT_AUTO {
                    RENDER_SCALE_PCT_AUTO
                } else {
                    v.clamp(RENDER_SCALE_PCT_MIN, RENDER_SCALE_PCT_MAX)
                };
            }
        }
        if let Some(v) = parse_bool_field(&doc, "GRAPHICS", "no_lod") {
            s.no_lod = v;
        }
        if let Some(v) = parse_u32_field(&doc, "GRAPHICS", "draw_distance_pct") {
            s.draw_distance_pct = v.clamp(DRAW_DISTANCE_PCT_MIN, DRAW_DISTANCE_PCT_MAX);
        }
        if let Some(v) = parse_bool_field(&doc, "GRAPHICS", "clustered_lighting") {
            s.clustered_lighting = v;
        }
        if let Some(v) = doc.get_utf8("GRAPHICS", "shadows")
            && let Some(q) = ShadowQuality::from_ini_str(&v)
        {
            s.shadows = q;
        }
        if let Some(v) = doc.get_utf8("GRAPHICS", "reflections")
            && let Some(q) = ReflectionQuality::from_ini_str(&v)
        {
            s.reflections = q;
        }
        if let Some(v) = parse_bool_field(&doc, "GRAPHICS", "bloom") {
            s.bloom = v;
        }
        if let Some(v) = parse_bool_field(&doc, "GRAPHICS", "ao") {
            s.ao = v;
        }
        if let Some(v) = parse_bool_field(&doc, "GRAPHICS", "fxaa") {
            s.fxaa = v;
        }
        if let Some(v) = parse_bool_field(&doc, "GRAPHICS", "atmospheric_fog") {
            s.atmospheric_fog = v;
        }
        if let Some(v) = parse_bool_field(&doc, "GRAPHICS", "tire_smoke") {
            s.tire_smoke = v;
        }

        if let Some(v) = parse_bool_field(&doc, "DISPLAY", "vsync") {
            s.vsync = v;
        }
        if let Some(v) = parse_u32_field(&doc, "DISPLAY", "max_fps") {
            s.max_fps = v.min(1000);
        }
        if let Some(v) = parse_bool_field(&doc, "DISPLAY", "render_interpolation") {
            s.render_interpolation = v;
        }
        if let Some(v) = parse_bool_field(&doc, "DISPLAY", "unified_zoom") {
            s.unified_zoom = v;
        }
        if let Some(v) = parse_f32_field(&doc, "DISPLAY", "zoom_xpyramid") {
            s.set_zoom_xpyramid(v);
        }

        if let Some(v) = parse_u32_field(&doc, "HUD", "top_gap_px") {
            s.top_hud.gap_px = v.min(TOP_HUD_MAX_GAP_PX);
        }
        if let Some(v) = parse_u32_field(&doc, "HUD", "scale_pct") {
            s.top_hud.scale_pct = v.clamp(TOP_HUD_SCALE_PCT_MIN, TOP_HUD_SCALE_PCT_MAX);
        }
        if let Some(v) = parse_u32_field(&doc, "HUD", "map_line_width_pct") {
            s.map_line_width_pct = v.clamp(MAP_LINE_WIDTH_PCT_MIN, MAP_LINE_WIDTH_PCT_MAX);
        }
        if let Some(v) = parse_u32_field(&doc, "HUD", "map_icon_scale_pct") {
            s.map_icon_scale_pct = v.clamp(MAP_ICON_SCALE_PCT_MIN, MAP_ICON_SCALE_PCT_MAX);
        }

        if let Some(v) = parse_u32_field(&doc, "CAMERA", "steering_wheel_deg") {
            s.steering_wheel_deg = normalize_steering_wheel_deg(v);
        }
        if let Some(v) = parse_bool_field(&doc, "CAMERA", "mouse_look") {
            s.mouse_look = v;
        }
        if let Some(v) = parse_u32_field(&doc, "CAMERA", "mouse_look_sensitivity_pct") {
            s.mouse_look_sensitivity_pct =
                v.clamp(MOUSE_LOOK_SENS_PCT_MIN, MOUSE_LOOK_SENS_PCT_MAX);
        }
        if let Some(v) = parse_bool_field(&doc, "CAMERA", "look_to_apex") {
            s.look_to_apex = v;
        }
        if let Some(v) = parse_u32_field(&doc, "CAMERA", "cab_inertia_pct") {
            s.cab_inertia_pct = v.min(CAB_INERTIA_PCT_MAX);
        }

        if let Some(v) = doc.get_utf8("TOUCH", "steer_mode") {
            let trimmed = v.trim();
            if trimmed.eq_ignore_ascii_case("slider") {
                s.touch_hud.steer_mode = TouchSteerMode::Slider;
            } else if trimmed.eq_ignore_ascii_case("buttons") {
                s.touch_hud.steer_mode = TouchSteerMode::Buttons;
            }
        }
        if let Some(v) = parse_u32_field(&doc, "TOUCH", "safe_inset_px") {
            s.touch_hud.safe_inset_px = v.min(TOUCH_MAX_SAFE_INSET_PX);
        }

        if let Some(v) = doc.get_utf8("PHYSICS", "collision_solver")
            && let Some(mode) = CollisionPhysicsMode::from_ini_str(&v)
        {
            s.collision_solver = mode;
        }

        s
    }

    /// Extracts legacy user-preference keys from `dev_menu.ini` `[DEBUG]` for one-time migration.
    #[must_use]
    pub fn parse_legacy_dev_menu_ini(bytes: &[u8]) -> Self {
        let doc = IniDocument::parse(bytes);
        let mut s = Self::default();

        if let Some(v) = parse_bool_field(&doc, "DEBUG", "vsync") {
            s.vsync = v;
        }
        if let Some(v) = parse_u32_field(&doc, "DEBUG", "max_fps") {
            s.max_fps = v.min(1000);
        }
        if let Some(v) = parse_bool_field(&doc, "DEBUG", "render_interpolation") {
            s.render_interpolation = v;
        }
        if let Some(v) = parse_u32_field(&doc, "DEBUG", "msaa") {
            s.msaa_samples = normalize_msaa_samples(v);
            if s.msaa_samples != 1 {
                s.preset = GraphicsPreset::Custom;
            }
        }
        if let Some(v) = parse_u32_field(&doc, "DEBUG", "hud_top_gap") {
            s.top_hud.gap_px = v.min(TOP_HUD_MAX_GAP_PX);
        }
        if let Some(v) = parse_u32_field(&doc, "DEBUG", "hud_scale_pct") {
            s.top_hud.scale_pct = v.clamp(TOP_HUD_SCALE_PCT_MIN, TOP_HUD_SCALE_PCT_MAX);
        }
        if let Some(v) = doc.get_utf8("DEBUG", "touch_steer_mode") {
            let trimmed = v.trim();
            if trimmed.eq_ignore_ascii_case("slider") {
                s.touch_hud.steer_mode = TouchSteerMode::Slider;
            } else if trimmed.eq_ignore_ascii_case("buttons") {
                s.touch_hud.steer_mode = TouchSteerMode::Buttons;
            }
        }
        if let Some(v) = parse_u32_field(&doc, "DEBUG", "touch_safe_inset") {
            s.touch_hud.safe_inset_px = v.min(TOUCH_MAX_SAFE_INSET_PX);
        }

        s
    }

    /// Encodes settings to deterministic CRLF `openkor.ini` text.
    #[must_use]
    pub fn encode_ini(&self) -> String {
        let top_hud = self.top_hud.clamped();
        let touch_hud = self.touch_hud.clamped();
        let steer_str = match touch_hud.steer_mode {
            TouchSteerMode::Buttons => "buttons",
            TouchSteerMode::Slider => "slider",
        };
        let mut out = String::with_capacity(320);
        out.push_str("[GRAPHICS]\r\n");
        out.push_str(&format!("preset={}\r\n", self.preset.as_ini_str()));
        out.push_str(&format!(
            "msaa={}\r\n",
            normalize_msaa_samples(self.msaa_samples)
        ));
        if self.render_scale_pct == RENDER_SCALE_PCT_AUTO {
            out.push_str("render_scale_pct=auto\r\n");
        } else {
            out.push_str(&format!(
                "render_scale_pct={}\r\n",
                self.render_scale_pct
                    .clamp(RENDER_SCALE_PCT_MIN, RENDER_SCALE_PCT_MAX)
            ));
        }
        out.push_str(&format!("no_lod={}\r\n", i32::from(self.no_lod)));
        out.push_str(&format!(
            "draw_distance_pct={}\r\n",
            self.draw_distance_pct
                .clamp(DRAW_DISTANCE_PCT_MIN, DRAW_DISTANCE_PCT_MAX)
        ));
        out.push_str(&format!(
            "clustered_lighting={}\r\n",
            i32::from(self.clustered_lighting)
        ));
        out.push_str(&format!("shadows={}\r\n", self.shadows.as_ini_str()));
        out.push_str(&format!(
            "reflections={}\r\n",
            self.reflections.as_ini_str()
        ));
        out.push_str(&format!("bloom={}\r\n", i32::from(self.bloom)));
        out.push_str(&format!("ao={}\r\n", i32::from(self.ao)));
        out.push_str(&format!("fxaa={}\r\n", i32::from(self.fxaa)));
        out.push_str(&format!(
            "atmospheric_fog={}\r\n",
            i32::from(self.atmospheric_fog)
        ));
        out.push_str(&format!("tire_smoke={}\r\n", i32::from(self.tire_smoke)));
        out.push_str("\r\n[DISPLAY]\r\n");
        out.push_str(&format!("vsync={}\r\n", i32::from(self.vsync)));
        out.push_str(&format!("max_fps={}\r\n", self.max_fps.min(1000)));
        out.push_str(&format!(
            "render_interpolation={}\r\n",
            i32::from(self.render_interpolation)
        ));
        out.push_str(&format!(
            "unified_zoom={}\r\n",
            i32::from(self.unified_zoom)
        ));
        out.push_str(&format!("zoom_xpyramid={:.2}\r\n", self.zoom_xpyramid()));
        out.push_str("\r\n[HUD]\r\n");
        out.push_str(&format!("top_gap_px={}\r\n", top_hud.gap_px));
        out.push_str(&format!("scale_pct={}\r\n", top_hud.scale_pct));
        out.push_str(&format!(
            "map_line_width_pct={}\r\n",
            self.map_line_width_pct
                .clamp(MAP_LINE_WIDTH_PCT_MIN, MAP_LINE_WIDTH_PCT_MAX)
        ));
        out.push_str(&format!(
            "map_icon_scale_pct={}\r\n",
            self.map_icon_scale_pct
                .clamp(MAP_ICON_SCALE_PCT_MIN, MAP_ICON_SCALE_PCT_MAX)
        ));
        out.push_str("\r\n[CAMERA]\r\n");
        out.push_str(&format!(
            "steering_wheel_deg={}\r\n",
            normalize_steering_wheel_deg(self.steering_wheel_deg)
        ));
        out.push_str(&format!("mouse_look={}\r\n", i32::from(self.mouse_look)));
        out.push_str(&format!(
            "mouse_look_sensitivity_pct={}\r\n",
            self.mouse_look_sensitivity_pct
                .clamp(MOUSE_LOOK_SENS_PCT_MIN, MOUSE_LOOK_SENS_PCT_MAX)
        ));
        out.push_str(&format!(
            "look_to_apex={}\r\n",
            i32::from(self.look_to_apex)
        ));
        out.push_str(&format!(
            "cab_inertia_pct={}\r\n",
            self.cab_inertia_pct.min(CAB_INERTIA_PCT_MAX)
        ));
        out.push_str("\r\n[TOUCH]\r\n");
        out.push_str(&format!("steer_mode={steer_str}\r\n"));
        out.push_str(&format!("safe_inset_px={}\r\n", touch_hud.safe_inset_px));
        out.push_str("\r\n[PHYSICS]\r\n");
        out.push_str(&format!(
            "collision_solver={}\r\n",
            self.collision_solver.as_ini_str()
        ));
        out
    }

    /// Loads `openkor.ini` from `vfs`, or performs a one-time non-destructive migration from
    /// legacy `dev_menu.ini` user keys when `openkor.ini` does not exist.
    ///
    /// Returns `(settings, migrated_from_dev_menu)`. If `vfs` is read-only during migration,
    /// the migrated values are still returned cleanly in memory.
    #[must_use]
    pub fn load_or_migrate(vfs: &dyn Vfs) -> (Self, bool) {
        if let Ok(bytes) = vfs.read(OPENKOR_INI_PATH) {
            return (Self::parse_openkor_ini(&bytes), false);
        }
        if let Ok(bytes) = vfs.read("dev_menu.ini") {
            let migrated = Self::parse_legacy_dev_menu_ini(&bytes);
            let _ = vfs.write_atomic(OPENKOR_INI_PATH, migrated.encode_ini().as_bytes());
            return (migrated, true);
        }
        (Self::default(), false)
    }
}

/// Per-field persisted shadow for CLI overrides so runtime CLI flags (`--no-vsync`, `--max-fps`,
/// `--no-interp`/`--lockstep`, `--msaa`, `--render-scale`, `--no-lod`/`--lod`) never clobber
/// unrelated `openkor.ini` fields or flip persisted `preset` to `Custom`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpenKorCliShadow {
    pub preset: Option<GraphicsPreset>,
    pub msaa_samples: Option<u32>,
    pub render_scale_pct: Option<u32>,
    pub no_lod: Option<bool>,
    pub shadows: Option<ShadowQuality>,
    pub reflections: Option<ReflectionQuality>,
    pub bloom: Option<bool>,
    pub ao: Option<bool>,
    pub fxaa: Option<bool>,
    pub vsync: Option<bool>,
    pub max_fps: Option<u32>,
    pub render_interpolation: Option<bool>,
    pub collision_solver: Option<CollisionPhysicsMode>,
}

impl OpenKorCliShadow {
    /// Applies a CLI `--vsync`/`--no-vsync` override without clobbering disk `vsync`.
    pub fn override_vsync(&mut self, active: &mut OpenKorSettings, vsync: bool) {
        if active.vsync != vsync {
            self.vsync.get_or_insert(active.vsync);
            active.vsync = vsync;
        }
    }

    /// Applies a CLI `--max-fps` override without clobbering disk `max_fps`.
    pub fn override_max_fps(&mut self, active: &mut OpenKorSettings, max_fps: u32) {
        let clamped = max_fps.min(1000);
        if active.max_fps != clamped {
            self.max_fps.get_or_insert(active.max_fps);
            active.max_fps = clamped;
        }
    }

    /// Applies a CLI `--lockstep`/`--no-interp` override without clobbering disk `render_interpolation`.
    pub fn override_render_interpolation(&mut self, active: &mut OpenKorSettings, interp: bool) {
        if active.render_interpolation != interp {
            self.render_interpolation
                .get_or_insert(active.render_interpolation);
            active.render_interpolation = interp;
        }
    }

    /// Applies a CLI `--msaa` override without clobbering disk `msaa` or persisted `preset`.
    pub fn override_msaa(&mut self, active: &mut OpenKorSettings, samples: u32) {
        let norm = normalize_msaa_samples(samples);
        if active.msaa_samples != norm {
            self.preset.get_or_insert(active.preset);
            self.msaa_samples.get_or_insert(active.msaa_samples);
            active.msaa_samples = norm;
        }
    }

    /// Applies a CLI `--render-scale` override without clobbering disk `render_scale_pct` or `preset`.
    pub fn override_render_scale(&mut self, active: &mut OpenKorSettings, scale: f32) {
        let pct = if scale.is_finite() {
            ((scale.clamp(0.50, 1.50) * 100.0).round() as u32)
                .clamp(RENDER_SCALE_PCT_MIN, RENDER_SCALE_PCT_MAX)
        } else {
            100
        };
        if active.render_scale_pct != pct {
            self.preset.get_or_insert(active.preset);
            self.render_scale_pct.get_or_insert(active.render_scale_pct);
            active.render_scale_pct = pct;
        }
    }

    /// Applies a CLI `--no-lod`/`--lod` override without clobbering disk `no_lod` or `preset`.
    pub fn override_no_lod(&mut self, active: &mut OpenKorSettings, no_lod: bool) {
        if active.no_lod != no_lod {
            self.preset.get_or_insert(active.preset);
            self.no_lod.get_or_insert(active.no_lod);
            active.no_lod = no_lod;
        }
    }

    /// Applies a CLI `--shadows` override without clobbering disk `shadows` or `preset`.
    pub fn override_shadows(&mut self, active: &mut OpenKorSettings, shadows: ShadowQuality) {
        if active.shadows != shadows {
            self.preset.get_or_insert(active.preset);
            self.shadows.get_or_insert(active.shadows);
            active.shadows = shadows;
        }
    }

    /// Applies a CLI `--reflections` override without clobbering disk `reflections` or `preset`.
    pub fn override_reflections(
        &mut self,
        active: &mut OpenKorSettings,
        reflections: ReflectionQuality,
    ) {
        if active.reflections != reflections {
            self.preset.get_or_insert(active.preset);
            self.reflections.get_or_insert(active.reflections);
            active.reflections = reflections;
        }
    }

    /// Applies a CLI `--bloom` override without clobbering disk `bloom` or `preset`.
    pub fn override_bloom(&mut self, active: &mut OpenKorSettings, bloom: bool) {
        if active.bloom != bloom {
            self.preset.get_or_insert(active.preset);
            self.bloom.get_or_insert(active.bloom);
            active.bloom = bloom;
        }
    }

    /// Applies a CLI `--ao` override without clobbering disk `ao` or `preset`.
    pub fn override_ao(&mut self, active: &mut OpenKorSettings, ao: bool) {
        if active.ao != ao {
            self.preset.get_or_insert(active.preset);
            self.ao.get_or_insert(active.ao);
            active.ao = ao;
        }
    }

    /// Applies a CLI `--fxaa` override without clobbering disk `fxaa` or `preset`.
    pub fn override_fxaa(&mut self, active: &mut OpenKorSettings, fxaa: bool) {
        if active.fxaa != fxaa {
            self.preset.get_or_insert(active.preset);
            self.fxaa.get_or_insert(active.fxaa);
            active.fxaa = fxaa;
        }
    }

    /// Applies a CLI `--collision-solver` override without clobbering disk `collision_solver`.
    pub fn override_collision_solver(
        &mut self,
        active: &mut OpenKorSettings,
        mode: CollisionPhysicsMode,
    ) {
        if active.collision_solver != mode {
            self.collision_solver.get_or_insert(active.collision_solver);
            active.collision_solver = mode;
        }
    }

    /// Clears all graphics CLI shadows when the user explicitly selects a [`GraphicsPreset`] in UI.
    pub fn clear_graphics_shadows(&mut self) {
        self.preset = None;
        self.msaa_samples = None;
        self.render_scale_pct = None;
        self.no_lod = None;
        self.shadows = None;
        self.reflections = None;
        self.bloom = None;
        self.ao = None;
        self.fxaa = None;
    }

    /// Produces the [`OpenKorSettings`] snapshot to write to `openkor.ini`, preserving any active
    /// CLI-overridden field's persisted disk value.
    #[must_use]
    pub fn settings_for_disk(&self, active: &OpenKorSettings) -> OpenKorSettings {
        let mut out = *active;
        if let Some(p) = self.preset {
            out.preset = p;
        }
        if let Some(m) = self.msaa_samples {
            out.msaa_samples = normalize_msaa_samples(m);
        }
        if let Some(rs) = self.render_scale_pct {
            out.render_scale_pct = if rs == RENDER_SCALE_PCT_AUTO {
                RENDER_SCALE_PCT_AUTO
            } else {
                rs.clamp(RENDER_SCALE_PCT_MIN, RENDER_SCALE_PCT_MAX)
            };
        }
        if let Some(nl) = self.no_lod {
            out.no_lod = nl;
        }
        if let Some(sh) = self.shadows {
            out.shadows = sh;
        }
        if let Some(rf) = self.reflections {
            out.reflections = rf;
        }
        if let Some(bl) = self.bloom {
            out.bloom = bl;
        }
        if let Some(ao) = self.ao {
            out.ao = ao;
        }
        if let Some(fx) = self.fxaa {
            out.fxaa = fx;
        }
        if let Some(v) = self.vsync {
            out.vsync = v;
        }
        if let Some(f) = self.max_fps {
            out.max_fps = f.min(1000);
        }
        if let Some(i) = self.render_interpolation {
            out.render_interpolation = i;
        }
        if let Some(cs) = self.collision_solver {
            out.collision_solver = cs;
        }
        out
    }
}

fn parse_u32_field(doc: &IniDocument, section: &str, key: &str) -> Option<u32> {
    let raw = doc.get_utf8(section, key)?;
    raw.trim().parse::<u32>().ok()
}

fn parse_f32_field(doc: &IniDocument, section: &str, key: &str) -> Option<f32> {
    let raw = doc.get_utf8(section, key)?;
    raw.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

fn parse_bool_field(doc: &IniDocument, section: &str, key: &str) -> Option<bool> {
    let raw = doc.get_utf8(section, key)?;
    let trimmed = raw.trim();
    if trimmed == "1" || trimmed.eq_ignore_ascii_case("true") {
        Some(true)
    } else if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::{MemoryVfs, VfsDirEntry, VfsError, VfsMetadata};

    struct ReadOnlyVfs(MemoryVfs);

    impl Vfs for ReadOnlyVfs {
        fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
            self.0.read(path)
        }
        fn write(&self, _path: &str, _data: &[u8]) -> Result<(), VfsError> {
            Err(VfsError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "read-only vfs",
            )))
        }
        fn write_atomic(&self, _path: &str, _data: &[u8]) -> Result<(), VfsError> {
            Err(VfsError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "read-only vfs",
            )))
        }
        fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
            self.0.stat(path)
        }
        fn list_dir(&self, dir: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
            self.0.list_dir(dir)
        }
        fn create_dir_all(&self, _dir: &str) -> Result<(), VfsError> {
            Err(VfsError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "read-only vfs",
            )))
        }
        fn remove_file(&self, _path: &str) -> Result<(), VfsError> {
            Err(VfsError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "read-only vfs",
            )))
        }
    }

    #[test]
    fn openkor_ini_roundtrip_malformed_fallback_and_presets() {
        let mut s = OpenKorSettings::default();
        assert_eq!(s.preset, GraphicsPreset::Classic);
        assert!(!s.clustered_lighting);
        assert_eq!(s.render_scale(), 1.0);
        assert_eq!(s.draw_distance_scale(), 1.0);

        s.apply_preset(GraphicsPreset::Low, 0b111);
        assert!(s.clustered_lighting);
        assert_eq!(s.shadows, ShadowQuality::Low);
        assert_eq!(s.reflections, ReflectionQuality::Low);
        assert!(s.bloom && !s.ao && s.fxaa);
        assert!(s.atmospheric_fog && s.tire_smoke);
        s.apply_preset(GraphicsPreset::Classic, 0b111);
        assert!(!s.clustered_lighting);
        assert_eq!(s.shadows, ShadowQuality::Off);
        assert_eq!(s.reflections, ReflectionQuality::Off);
        assert!(!s.bloom && !s.ao && !s.fxaa);
        assert!(!s.atmospheric_fog && !s.tire_smoke);

        s.apply_preset(GraphicsPreset::High, 0b111);
        assert_eq!(s.preset, GraphicsPreset::High);
        assert_eq!(s.msaa_samples, 4);
        assert_eq!(s.render_scale_pct, RENDER_SCALE_PCT_AUTO);
        assert!(s.is_auto_render_scale());
        assert!(s.no_lod);
        assert_eq!(s.draw_distance_pct, 150);
        assert!(s.clustered_lighting);
        assert_eq!(s.shadows, ShadowQuality::High);
        assert_eq!(s.reflections, ReflectionQuality::High);
        assert!(s.bloom && s.ao == !cfg!(target_os = "android") && s.fxaa);
        assert!(s.atmospheric_fog && s.tire_smoke);

        s.apply_preset(GraphicsPreset::Ultra, 0b011); // adapter only supports 1x/2x
        assert_eq!(s.msaa_samples, 2);
        assert_eq!(s.render_scale_pct, RENDER_SCALE_PCT_AUTO);
        assert!(s.is_auto_render_scale());
        assert_eq!(s.draw_distance_pct, 200);
        assert!(s.clustered_lighting);
        assert_eq!(s.shadows, ShadowQuality::Ultra);
        assert_eq!(s.reflections, ReflectionQuality::Ultra);
        assert!(s.bloom && s.ao == !cfg!(target_os = "android") && s.fxaa);
        assert!(s.atmospheric_fog && s.tire_smoke);

        s.unified_zoom = true;
        s.set_zoom_xpyramid(1.35);
        s.map_line_width_pct = 150;
        s.map_icon_scale_pct = 125;

        let encoded = s.encode_ini();
        assert!(encoded.contains("render_scale_pct=auto"));
        assert!(encoded.contains("clustered_lighting=1"));
        assert!(encoded.contains("shadows=ultra"));
        assert!(encoded.contains("reflections=ultra"));
        assert!(encoded.contains("bloom=1"));
        assert!(encoded.contains("fxaa=1"));
        assert!(encoded.contains("atmospheric_fog=1"));
        assert!(encoded.contains("tire_smoke=1"));
        assert!(encoded.contains("unified_zoom=1"));
        assert!(encoded.contains("zoom_xpyramid=1.35"));
        assert!(encoded.contains("map_line_width_pct=150"));
        assert!(encoded.contains("map_icon_scale_pct=125"));
        let parsed = OpenKorSettings::parse_openkor_ini(encoded.as_bytes());
        assert_eq!(parsed, s);
        assert!((parsed.zoom_xpyramid() - 1.35).abs() < 1e-4);

        // Numeric `0` and case-insensitive `AUTO` both parse as `RENDER_SCALE_PCT_AUTO`.
        assert_eq!(
            OpenKorSettings::parse_openkor_ini(b"[GRAPHICS]\r\nrender_scale_pct=0\r\n")
                .render_scale_pct,
            RENDER_SCALE_PCT_AUTO
        );
        assert_eq!(
            OpenKorSettings::parse_openkor_ini(b"[GRAPHICS]\r\nrender_scale_pct=AUTO\r\n")
                .render_scale_pct,
            RENDER_SCALE_PCT_AUTO
        );
        // Pre-7.1 INI without `render_scale_pct` preserves explicit `100` rather than forcing auto.
        let legacy_high_rs = OpenKorSettings::parse_openkor_ini(b"[GRAPHICS]\r\npreset=High\r\n");
        assert_eq!(legacy_high_rs.render_scale_pct, 100);
        assert!(!legacy_high_rs.is_auto_render_scale());

        // Legacy pre-Phase-6.2 INI files without Phase 6.2 keys derive cleanly from `preset`.
        let legacy_custom = OpenKorSettings::parse_openkor_ini(b"[GRAPHICS]\r\npreset=Custom\r\n");
        assert!(!legacy_custom.clustered_lighting);
        assert_eq!(legacy_custom.shadows, ShadowQuality::Off);
        assert_eq!(legacy_custom.reflections, ReflectionQuality::Off);
        assert!(!legacy_custom.bloom && !legacy_custom.ao && !legacy_custom.fxaa);
        assert!(!legacy_custom.atmospheric_fog && !legacy_custom.tire_smoke);
        assert!(!legacy_custom.unified_zoom);
        assert_eq!(
            legacy_custom.zoom_xpyramid_centi,
            ZOOM_XPYRAMID_CENTI_DEFAULT
        );
        assert_eq!(legacy_custom.map_line_width_pct, 100);
        assert_eq!(legacy_custom.map_icon_scale_pct, 100);
        let legacy_high = OpenKorSettings::parse_openkor_ini(b"[GRAPHICS]\r\npreset=High\r\n");
        assert!(legacy_high.clustered_lighting);
        assert_eq!(legacy_high.shadows, ShadowQuality::High);
        assert_eq!(legacy_high.reflections, ReflectionQuality::High);
        assert!(
            legacy_high.bloom && legacy_high.ao == !cfg!(target_os = "android") && legacy_high.fxaa
        );
        assert!(legacy_high.atmospheric_fog && legacy_high.tire_smoke);
        assert!(!legacy_high.unified_zoom);
        assert_eq!(legacy_high.zoom_xpyramid_centi, ZOOM_XPYRAMID_CENTI_DEFAULT);
        assert_eq!(legacy_high.map_line_width_pct, 100);
        assert_eq!(legacy_high.map_icon_scale_pct, 100);

        // Malformed integers/floats and unknown future keys must keep safe defaults, never clamp 0.
        let malformed = concat!(
            "[GRAPHICS]\r\n",
            "preset=UnknownFuturePreset\r\n",
            "msaa=abc\r\n",
            "render_scale_pct=notanumber\r\n",
            "no_lod=maybe\r\n",
            "draw_distance_pct=xyz\r\n",
            "atmospheric_fog=maybe\r\n",
            "tire_smoke=nope\r\n",
            "shadows_quality=ultra\r\n",
            "[DISPLAY]\r\n",
            "max_fps=fast\r\n",
            "unified_zoom=idk\r\n",
            "zoom_xpyramid=NaN\r\n",
            "[HUD]\r\n",
            "scale_pct=huge\r\n",
            "map_line_width_pct=wide\r\n",
            "map_icon_scale_pct=big\r\n",
        );
        let fallback = OpenKorSettings::parse_openkor_ini(malformed.as_bytes());
        assert_eq!(fallback, OpenKorSettings::default());
    }

    #[test]
    fn legacy_dev_menu_migration_writable_and_readonly_vfs() {
        let legacy = concat!(
            "[DEBUG]\r\n",
            "mini_hud=1\r\n",
            "vsync=0\r\n",
            "max_fps=144\r\n",
            "render_interpolation=0\r\n",
            "msaa=4\r\n",
            "hud_top_gap=64\r\n",
            "hud_scale_pct=85\r\n",
            "touch_steer_mode=slider\r\n",
            "touch_safe_inset=48\r\n",
            "[BOOKMARKS]\r\n",
            "count=1\r\n",
            "bm0=10.00;20.00;30.00;Test\r\n",
        );

        let vfs = MemoryVfs::new();
        vfs.write_atomic("dev_menu.ini", legacy.as_bytes()).unwrap();
        let (migrated, did_migrate) = OpenKorSettings::load_or_migrate(&vfs);
        assert!(did_migrate);
        assert_eq!(migrated.preset, GraphicsPreset::Custom);
        assert_eq!(migrated.msaa_samples, 4);
        assert!(!migrated.vsync);
        assert_eq!(migrated.max_fps, 144);
        assert!(!migrated.render_interpolation);
        assert_eq!(migrated.top_hud.gap_px, 64);
        assert_eq!(migrated.top_hud.scale_pct, 85);
        assert_eq!(migrated.touch_hud.steer_mode, TouchSteerMode::Slider);
        assert_eq!(migrated.touch_hud.safe_inset_px, 48);
        assert!(vfs.stat(OPENKOR_INI_PATH).is_ok());

        // Second load reads openkor.ini directly without re-migrating.
        let (reloaded, did_migrate_again) = OpenKorSettings::load_or_migrate(&vfs);
        assert!(!did_migrate_again);
        assert_eq!(reloaded, migrated);

        // Read-only VFS retains migrated values in memory without error.
        let ro_inner = MemoryVfs::new();
        ro_inner
            .write_atomic("dev_menu.ini", legacy.as_bytes())
            .unwrap();
        let ro = ReadOnlyVfs(ro_inner);
        let (ro_migrated, ro_flag) = OpenKorSettings::load_or_migrate(&ro);
        assert!(ro_flag);
        assert_eq!(ro_migrated, migrated);
        assert!(ro.stat(OPENKOR_INI_PATH).is_err());
    }

    #[test]
    fn cli_shadow_isolates_per_field_overrides_and_preset() {
        let mut active = OpenKorSettings::default();
        active.apply_preset(GraphicsPreset::High, 0b111);
        let mut shadow = OpenKorCliShadow::default();

        // CLI overrides --no-vsync, --render-scale 0.75, --msaa 1, --lod, --shadows low
        shadow.override_vsync(&mut active, false);
        shadow.override_render_scale(&mut active, 0.75);
        shadow.override_msaa(&mut active, 1);
        shadow.override_no_lod(&mut active, false);
        shadow.override_shadows(&mut active, ShadowQuality::Low);
        shadow.override_reflections(&mut active, ReflectionQuality::Low);
        shadow.override_bloom(&mut active, false);
        shadow.override_ao(&mut active, false);
        shadow.override_fxaa(&mut active, false);

        assert!(!active.vsync);
        assert_eq!(active.render_scale_pct, 75);
        assert_eq!(active.msaa_samples, 1);
        assert!(!active.no_lod);
        assert_eq!(active.shadows, ShadowQuality::Low);
        assert_eq!(active.reflections, ReflectionQuality::Low);
        assert!(!active.bloom && !active.ao && !active.fxaa);
        assert_eq!(active.preset, GraphicsPreset::High);

        // Changing max_fps in UI must NOT clobber --no-vsync or graphics overrides on disk.
        active.max_fps = 144;
        shadow.max_fps = None;
        let disk = shadow.settings_for_disk(&active);
        assert_eq!(disk.max_fps, 144);
        assert!(
            disk.vsync,
            "CLI --no-vsync must not clobber persisted vsync"
        );
        assert_eq!(disk.preset, GraphicsPreset::High);
        assert_eq!(disk.msaa_samples, 4);
        assert_eq!(
            disk.render_scale_pct, RENDER_SCALE_PCT_AUTO,
            "CLI --render-scale 0.75 must preserve persisted Auto (0) without clamping to 50"
        );
        assert!(disk.no_lod);
        assert_eq!(disk.shadows, ShadowQuality::High);
        assert_eq!(disk.reflections, ReflectionQuality::High);
        assert!(disk.bloom && disk.ao == !cfg!(target_os = "android") && disk.fxaa);

        // Explicitly choosing a preset clears graphics shadows while keeping --no-vsync shadow.
        active.apply_preset(GraphicsPreset::Medium, 0b111);
        shadow.clear_graphics_shadows();
        let disk2 = shadow.settings_for_disk(&active);
        assert_eq!(disk2.preset, GraphicsPreset::Medium);
        assert_eq!(disk2.msaa_samples, 2);
        assert_eq!(disk2.render_scale_pct, RENDER_SCALE_PCT_AUTO);
        assert!(!disk2.no_lod);
        assert_eq!(disk2.shadows, ShadowQuality::Medium);
        assert_eq!(disk2.reflections, ReflectionQuality::Medium);
        assert!(disk2.bloom && !disk2.ao && disk2.fxaa);
        assert!(disk2.vsync, "unrelated --no-vsync shadow remains intact");
    }

    #[test]
    fn camera_feel_settings_roundtrip_and_clamp() {
        let mut s = OpenKorSettings::default();
        assert_eq!(s.steering_wheel_deg, STEERING_WHEEL_DEG_DEFAULT);
        assert!(s.mouse_look);
        assert_eq!(s.mouse_look_sensitivity_pct, 100);
        assert!(!s.look_to_apex);
        assert_eq!(s.cab_inertia_pct, CAB_INERTIA_PCT_DEFAULT);

        s.steering_wheel_deg = 720;
        s.mouse_look = false;
        s.mouse_look_sensitivity_pct = 150;
        s.look_to_apex = true;
        s.cab_inertia_pct = 75;
        let ini = s.encode_ini();
        assert!(ini.contains("[CAMERA]"));
        let parsed = OpenKorSettings::parse_openkor_ini(ini.as_bytes());
        assert_eq!(parsed, s);

        let clamped = OpenKorSettings::parse_openkor_ini(
            b"[CAMERA]\r\nsteering_wheel_deg=9999\r\nmouse_look_sensitivity_pct=5\r\ncab_inertia_pct=500\r\n",
        );
        assert_eq!(clamped.steering_wheel_deg, 900);
        assert_eq!(clamped.mouse_look_sensitivity_pct, MOUSE_LOOK_SENS_PCT_MIN);
        assert_eq!(clamped.cab_inertia_pct, CAB_INERTIA_PCT_MAX);
    }

    #[test]
    fn physics_collision_solver_roundtrip_malformed_fallback_preset_orthogonality_and_cli_shadow() {
        let mut s = OpenKorSettings::default();
        assert_eq!(s.collision_solver, CollisionPhysicsMode::Modern);

        // Roundtrip Classic & Modern.
        s.collision_solver = CollisionPhysicsMode::Classic;
        let ini = s.encode_ini();
        assert!(ini.contains("[PHYSICS]\r\ncollision_solver=classic\r\n"));
        assert_eq!(
            OpenKorSettings::parse_openkor_ini(ini.as_bytes()).collision_solver,
            CollisionPhysicsMode::Classic
        );

        // Malformed value falls back cleanly to Modern.
        let malformed =
            OpenKorSettings::parse_openkor_ini(b"[PHYSICS]\r\ncollision_solver=banana\r\n");
        assert_eq!(malformed.collision_solver, CollisionPhysicsMode::Modern);

        // Orthogonal to GraphicsPreset::apply_preset.
        let mut p = OpenKorSettings {
            collision_solver: CollisionPhysicsMode::Classic,
            ..OpenKorSettings::default()
        };
        p.apply_preset(GraphicsPreset::Ultra, 0b111);
        assert_eq!(p.collision_solver, CollisionPhysicsMode::Classic);
        p.apply_preset(GraphicsPreset::Classic, 0b111);
        assert_eq!(p.collision_solver, CollisionPhysicsMode::Classic);

        // CLI shadow preserves disk value when unrelated settings are saved.
        let mut active = OpenKorSettings::default(); // disk: Modern
        let mut shadow = OpenKorCliShadow::default();
        shadow.override_collision_solver(&mut active, CollisionPhysicsMode::Classic);
        assert_eq!(active.collision_solver, CollisionPhysicsMode::Classic);
        assert_eq!(
            shadow.settings_for_disk(&active).collision_solver,
            CollisionPhysicsMode::Modern
        );
    }
}
