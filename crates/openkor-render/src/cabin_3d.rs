//! Modular 3D `.glb` interior cabin loader, animator, and depth-tested renderer (`Cabin3dBank`).
//!
//! Loads `cabins/<Prefix>/cabin.glb` (via [`openkor_formats::gltf`]) and optional
//! `cabins/<Prefix>/cabin.ini` (`schema_version = 1`, via [`openkor_formats::ini`] over [`Vfs`]),
//! uploading geometry into a single GPU [`StaticBufferId`] slab and PBR/albedo textures with
//! automatic glTF `(G, B)` → OpenKOR `(R, G)` roughness/metallic swizzling.

use std::collections::BTreeSet;

use openkor_formats::gltf::{GltfAlphaMode, GltfScene, mat4_mul_col, parse_glb_vfs};
use openkor_formats::ini::IniDocument;
use openkor_formats::png::decode_png_rgba8;
use openkor_vfs::Vfs;

use crate::engine::RenderEngine;
pub use crate::gltf_upload::swizzle_gltf_metallic_roughness;
use crate::gltf_upload::{
    GltfTexCache, GpuGltfMaterial, apply_gltf_alpha_mode, bake_vertex_color_with_base_factor,
    mat3_cofactor_from_col4, mat4_has_non_uniform_scale, normalize3, transform_point_col4,
    transform_vec3_col3, upload_gltf_material, upload_white_fallback_tex,
};
use crate::pixels::linear_to_srgb_f32;
use crate::semantic_material::{SemanticMaterial, SurfaceClass, SurfaceFlags};
use crate::types::{
    BlendFactor, CompareFunc, CullMode, Draw3DState, FilterMode, LightDesc, LightType,
    LogicalViewport, MaterialDesc, PBR_MAP_EMISSIVE, PbrTextureMaps, PixelViewport, PrimitiveType,
    Rgba8MipLevel, StageState, StaticBufferId, TexAddress, TextureColorSpace, TextureId, Vertex3D,
};

/// Exact retail wiper sweep arc (`HALF_PI_RETAIL - RETAIL_WIPER_MIN` ≈ `1.9269908` rad ≈ `110.41°`).
pub const RETAIL_WIPER_SWEEP_RAD: f32 = 1.926_990_8;

/// Converts retail `wiper_rot_y` (`0.0` parked → `-1.9269908 rad` full sweep) into normalized `0..=1`.
#[inline]
#[must_use]
pub fn normalize_wiper_sweep(wiper_rot_y: f32) -> f32 {
    if wiper_rot_y.is_finite() {
        (-wiper_rot_y / RETAIL_WIPER_SWEEP_RAD).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Supported local rotation axes for animated 3D `.glb` cabin nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CabinAxis {
    X,
    #[default]
    Y,
    Z,
    NegX,
    NegY,
    NegZ,
}

impl CabinAxis {
    /// Parses `"x"`, `"y"`, `"z"`, `"-x"`, `"-y"`, `"-z"` (case-insensitive).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "x" | "+x" => Some(Self::X),
            "y" | "+y" => Some(Self::Y),
            "z" | "+z" => Some(Self::Z),
            "-x" => Some(Self::NegX),
            "-y" => Some(Self::NegY),
            "-z" => Some(Self::NegZ),
            _ => None,
        }
    }

    /// Column-major right-handed 4×4 rotation matrix around this local axis.
    #[must_use]
    pub fn rotation_col(self, angle_rad: f32) -> [f32; 16] {
        let a = match self {
            Self::NegX | Self::NegY | Self::NegZ => -angle_rad,
            Self::X | Self::Y | Self::Z => angle_rad,
        };
        let (s, c) = a.sin_cos();
        match self {
            Self::X | Self::NegX => [
                1.0, 0.0, 0.0, 0.0, // col 0
                0.0, c, s, 0.0, // col 1
                0.0, -s, c, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
            Self::Y | Self::NegY => [
                c, 0.0, -s, 0.0, // col 0
                0.0, 1.0, 0.0, 0.0, // col 1
                s, 0.0, c, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
            Self::Z | Self::NegZ => [
                c, s, 0.0, 0.0, // col 0
                -s, c, 0.0, 0.0, // col 1
                0.0, 0.0, 1.0, 0.0, // col 2
                0.0, 0.0, 0.0, 1.0, // col 3
            ],
        }
    }
}

/// Source mode for hybrid cabin parts (hood and wipers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CabinPartMode {
    RetailB3d,
    Glb,
    None,
}

impl CabinPartMode {
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "retail_b3d" | "retail" | "b3d" => Some(Self::RetailB3d),
            "glb" | "3d" => Some(Self::Glb),
            "none" | "off" => Some(Self::None),
            _ => None,
        }
    }
}

/// Coordinate space of a modular 3D `.glb` cabin (`[CABIN] space`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CabinSpace {
    /// Legacy cab-local coordinates where driver eye is at `(0, 0, 0)`.
    #[default]
    Cab,
    /// Unified metric vehicle coordinates (`1 unit = 1 m`, matching exterior `TRUCKS.B3D` origin).
    Vehicle,
}

impl CabinSpace {
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cab" | "cab_local" | "local" => Some(Self::Cab),
            "vehicle" | "truck" | "world_local" => Some(Self::Vehicle),
            _ => None,
        }
    }
}

/// Named interior camera preset parsed from a `Cam_<Name>` Empty node in `cabin.glb`.
#[derive(Debug, Clone, PartialEq)]
pub struct CabinCameraPreset {
    /// Canonical preset name without the `Cam_` prefix (e.g. `"Driver"`, `"LeanOutL"`, `"Dash"`).
    pub name: String,
    /// Camera eye position in cabin-root space (after `[CABIN] scale` and `offset`).
    pub position: [f32; 3],
    /// Horizontal look offset in radians (`+` CCW / left around `+Z`).
    pub yaw_rad: f32,
    /// Vertical look offset in radians (`+` up around local `+X`).
    pub pitch_rad: f32,
}

/// Paint adaptation mode for `[PAINT]` in `cabin.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CabinPaintMode {
    #[default]
    None,
    Tint,
    Texture,
}

impl CabinPaintMode {
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Some(Self::None),
            "tint" => Some(Self::Tint),
            "texture" => Some(Self::Texture),
            _ => None,
        }
    }
}

/// Rotation specification for a gauge needle or wiper pivot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PivotSweepSpec {
    pub axis: CabinAxis,
    pub zero_deg: f32,
    pub sweep_deg: f32,
}

impl PivotSweepSpec {
    #[inline]
    #[must_use]
    pub fn angle_rad(self, norm: f32) -> f32 {
        let n = if norm.is_finite() {
            norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (self.zero_deg + self.sweep_deg * n).to_radians()
    }

    /// Evaluates a signed normalized input (`-1.0..=1.0`, e.g. turn-signal stalk).
    #[inline]
    #[must_use]
    pub fn signed_angle_rad(self, signed_norm: f32) -> f32 {
        let n = if signed_norm.is_finite() {
            signed_norm.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        (self.zero_deg + self.sweep_deg * n).to_radians()
    }
}

/// Active gearbox position for `Prop_gear_*` / `Indicator_gear_*` nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum CabinGear {
    Reverse,
    #[default]
    Neutral,
    Forward(u8),
}

/// Live vehicle condition driving `Prop_<cond>` and `Indicator_<cond>` visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CabinCondition {
    Ignition,
    Headlights,
    HighBeam,
    ExtraLights,
    FuelLow,
    Handbrake,
    Trailer,
    AutoGearbox,
    RadarInstalled,
    RadarAlert,
    AbsInstalled,
    NitroInstalled,
    NitroActive,
    ArmorInstalled,
    EngineUpgraded,
    BrakesOn,
    Reversing,
    DamageHigh,
    TurnLeft,
    TurnRight,
    Hazard,
    ParkingLights,
    WipersActive,
    Gear(CabinGear),
}

impl CabinCondition {
    /// Parses a condition suffix from `Prop_<cond>` or `Indicator_<cond>` (case-insensitive).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "ignition" => Some(Self::Ignition),
            "headlights" | "lights" => Some(Self::Headlights),
            "highbeam" | "high_beam" => Some(Self::HighBeam),
            "extra_lights" | "extralights" => Some(Self::ExtraLights),
            "fuel_low" | "fuellow" => Some(Self::FuelLow),
            "handbrake" | "park" => Some(Self::Handbrake),
            "trailer" => Some(Self::Trailer),
            "auto_gearbox" | "autogearbox" | "auto" => Some(Self::AutoGearbox),
            "radar_installed" | "radar" => Some(Self::RadarInstalled),
            "radar_alert" | "radaralert" => Some(Self::RadarAlert),
            "abs_installed" | "abs" => Some(Self::AbsInstalled),
            "nitro_installed" | "nitro" => Some(Self::NitroInstalled),
            "nitro_active" | "nitroactive" => Some(Self::NitroActive),
            "armor_installed" | "armor" => Some(Self::ArmorInstalled),
            "engine_upgraded" | "engine" => Some(Self::EngineUpgraded),
            "brakes_on" | "brakes" => Some(Self::BrakesOn),
            "reversing" | "reverse" => Some(Self::Reversing),
            "damage_high" | "damage" => Some(Self::DamageHigh),
            "turn_left" | "turnleft" | "blinker_left" => Some(Self::TurnLeft),
            "turn_right" | "turnright" | "blinker_right" => Some(Self::TurnRight),
            "hazard" | "hazards" => Some(Self::Hazard),
            "parking_lights" | "parking" | "sidelights" => Some(Self::ParkingLights),
            "wipers_active" | "wipers" => Some(Self::WipersActive),
            _ => {
                let gear_str = lower
                    .strip_prefix("gear:")
                    .or_else(|| lower.strip_prefix("gear_"))?;
                match gear_str {
                    "r" => Some(Self::Gear(CabinGear::Reverse)),
                    "n" => Some(Self::Gear(CabinGear::Neutral)),
                    d if d.len() == 1 => {
                        let b = d.as_bytes()[0];
                        if (b'1'..=b'9').contains(&b) {
                            Some(Self::Gear(CabinGear::Forward(b - b'0')))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
        }
    }

    #[must_use]
    pub fn is_active(self, frame: &Cabin3dFrameState) -> bool {
        match self {
            Self::Ignition => frame.ignition,
            Self::Headlights => frame.headlights,
            Self::HighBeam => frame.high_beam,
            Self::ExtraLights => frame.extra_lights,
            Self::FuelLow => frame.fuel_low,
            Self::Handbrake => frame.handbrake,
            Self::Trailer => frame.trailer,
            Self::AutoGearbox => frame.auto_gearbox,
            Self::RadarInstalled => frame.radar_installed,
            Self::RadarAlert => frame.radar_alert,
            Self::AbsInstalled => frame.abs_installed,
            Self::NitroInstalled => frame.nitro_installed,
            Self::NitroActive => frame.nitro_active,
            Self::ArmorInstalled => frame.armor_installed,
            Self::EngineUpgraded => frame.engine_upgraded,
            Self::BrakesOn => frame.brakes_on,
            Self::Reversing => frame.reversing,
            Self::DamageHigh => frame.damage_high,
            Self::TurnLeft => frame.turn_left,
            Self::TurnRight => frame.turn_right,
            Self::Hazard => frame.hazard,
            Self::ParkingLights => frame.parking_lights,
            Self::WipersActive => frame.wipers_active,
            Self::Gear(g) => frame.gear == g,
        }
    }
}

/// Optional `cabins/<Prefix>/cabin.ini` manifest (`schema_version = 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct Cabin3dManifest {
    pub schema_version: u32,
    pub model_file: String,
    pub space: CabinSpace,
    pub scale: f32,
    pub offset: [f32; 3],
    pub max_yaw_deg: f32,
    pub max_pitch_up_deg: f32,
    pub max_pitch_down_deg: f32,
    pub eye_offset: [f32; 3],
    pub backlight_gain: f32,
    pub backlight_day_gain: f32,
    pub backlight_color: [f32; 3],
    pub interior_light: bool,
    pub interior_light_pos: [f32; 3],
    pub interior_light_range: f32,
    pub interior_light_intensity: f32,
    pub hood_mode: Option<CabinPartMode>,
    pub wipers_mode: Option<CabinPartMode>,
    pub wipers: [PivotSweepSpec; 4],
    pub wheel_axis: CabinAxis,
    pub wheel_scale: f32,
    pub gauge_speed: PivotSweepSpec,
    pub gauge_tacho: PivotSweepSpec,
    pub gauge_fuel: PivotSweepSpec,
    pub gauge_temp: PivotSweepSpec,
    pub gauge_oil: PivotSweepSpec,
    pub gauge_air: PivotSweepSpec,
    pub pedal_gas: PivotSweepSpec,
    pub pedal_brake: PivotSweepSpec,
    pub pedal_clutch: PivotSweepSpec,
    pub shifter: PivotSweepSpec,
    pub handbrake_lever: PivotSweepSpec,
    pub stalk_turn: PivotSweepSpec,
    pub stalk_wiper: PivotSweepSpec,
    pub paint_mode: CabinPaintMode,
    pub paint_material: String,
}

impl Default for Cabin3dManifest {
    fn default() -> Self {
        let default_wiper = PivotSweepSpec {
            axis: CabinAxis::Y,
            zero_deg: 0.0,
            sweep_deg: -RETAIL_WIPER_SWEEP_RAD.to_degrees(),
        };
        Self {
            schema_version: 1,
            model_file: "cabin.glb".to_owned(),
            space: CabinSpace::Cab,
            scale: 1.0,
            offset: [0.0, 0.0, 0.0],
            max_yaw_deg: 180.0,
            max_pitch_up_deg: 55.0,
            max_pitch_down_deg: 65.0,
            eye_offset: [0.0, 0.0, 0.0],
            backlight_gain: 1.4,
            backlight_day_gain: 0.0,
            backlight_color: [1.0, 0.92, 0.78],
            interior_light: false,
            interior_light_pos: [0.0, 0.35, 0.10],
            interior_light_range: 2.5,
            interior_light_intensity: 0.35,
            hood_mode: None,
            wipers_mode: None,
            wipers: [default_wiper; 4],
            wheel_axis: CabinAxis::Z,
            wheel_scale: 1.0,
            gauge_speed: PivotSweepSpec {
                axis: CabinAxis::Y,
                zero_deg: 0.0,
                sweep_deg: -240.0,
            },
            gauge_tacho: PivotSweepSpec {
                axis: CabinAxis::Y,
                zero_deg: 0.0,
                sweep_deg: -240.0,
            },
            gauge_fuel: PivotSweepSpec {
                axis: CabinAxis::Y,
                zero_deg: 0.0,
                sweep_deg: -90.0,
            },
            gauge_temp: PivotSweepSpec {
                axis: CabinAxis::Y,
                zero_deg: -120.0,
                sweep_deg: 240.0,
            },
            gauge_oil: PivotSweepSpec {
                axis: CabinAxis::Y,
                zero_deg: -120.0,
                sweep_deg: 240.0,
            },
            gauge_air: PivotSweepSpec {
                axis: CabinAxis::Y,
                zero_deg: -120.0,
                sweep_deg: 240.0,
            },
            pedal_gas: PivotSweepSpec {
                axis: CabinAxis::X,
                zero_deg: 0.0,
                sweep_deg: -18.0,
            },
            pedal_brake: PivotSweepSpec {
                axis: CabinAxis::X,
                zero_deg: 0.0,
                sweep_deg: -18.0,
            },
            pedal_clutch: PivotSweepSpec {
                axis: CabinAxis::X,
                zero_deg: 0.0,
                sweep_deg: -20.0,
            },
            shifter: PivotSweepSpec {
                axis: CabinAxis::X,
                zero_deg: -8.0,
                sweep_deg: 16.0,
            },
            handbrake_lever: PivotSweepSpec {
                axis: CabinAxis::X,
                zero_deg: 0.0,
                sweep_deg: 32.0,
            },
            stalk_turn: PivotSweepSpec {
                axis: CabinAxis::Y,
                zero_deg: 0.0,
                sweep_deg: 18.0,
            },
            stalk_wiper: PivotSweepSpec {
                axis: CabinAxis::X,
                zero_deg: 0.0,
                sweep_deg: 18.0,
            },
            paint_mode: CabinPaintMode::None,
            paint_material: "Paint".to_owned(),
        }
    }
}

impl Cabin3dManifest {
    /// Parses a `cabin.ini` text string via [`IniFile`], returning `Err` on unsupported
    /// `schema_version` or invalid model path traversal.
    pub fn parse_ini(text: &str) -> Result<Self, String> {
        let ini = IniDocument::parse(text.as_bytes());
        let mut m = Self::default();

        if let Some(ver_raw) = ini.get_utf8("CABIN", "schema_version") {
            let ver = ver_raw
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid schema_version '{ver_raw}'"))?;
            if ver != 1 {
                return Err(format!("unsupported cabin.ini schema_version {ver}"));
            }
            m.schema_version = ver;
        }
        if let Some(model) = ini.get_utf8("CABIN", "model") {
            let trimmed = model.trim();
            if trimmed.is_empty()
                || trimmed.contains("..")
                || trimmed.starts_with('/')
                || trimmed.starts_with('\\')
            {
                return Err(format!("invalid cabin.ini model path '{trimmed}'"));
            }
            m.model_file = trimmed.to_owned();
        }
        if let Some(space) = ini
            .get_utf8("CABIN", "space")
            .and_then(|s| CabinSpace::parse(&s))
        {
            m.space = space;
        }
        if let Some(v) = ini_f32(&ini, "CABIN", "scale")
            && v.is_finite()
            && v > 0.01
            && v < 100.0
        {
            m.scale = v;
        }
        if let Some(v) = ini_vec3(&ini, "CABIN", "offset") {
            m.offset = v;
        }

        if let Some(v) = ini_f32(&ini, "CAMERA", "max_yaw_deg") {
            m.max_yaw_deg = v.clamp(15.0, 180.0);
        }
        if let Some(v) = ini_f32(&ini, "CAMERA", "max_pitch_up_deg") {
            m.max_pitch_up_deg = v.clamp(5.0, 89.0);
        }
        if let Some(v) = ini_f32(&ini, "CAMERA", "max_pitch_down_deg") {
            m.max_pitch_down_deg = v.clamp(5.0, 89.0);
        }
        if let Some(v) = ini_vec3(&ini, "CAMERA", "eye_offset") {
            m.eye_offset = v;
        }

        if let Some(v) = ini_f32(&ini, "LIGHTING", "backlight_gain") {
            m.backlight_gain = v.clamp(0.0, 8.0);
        }
        if let Some(v) = ini_f32(&ini, "LIGHTING", "backlight_day_gain") {
            m.backlight_day_gain = v.clamp(0.0, 8.0);
        }
        if let Some(v) = ini_vec3(&ini, "LIGHTING", "backlight_color") {
            m.backlight_color = [
                v[0].clamp(0.0, 4.0),
                v[1].clamp(0.0, 4.0),
                v[2].clamp(0.0, 4.0),
            ];
        }
        if let Some(b) = ini_bool(&ini, "LIGHTING", "interior_light") {
            m.interior_light = b;
        }
        if let Some(v) = ini_vec3(&ini, "LIGHTING", "interior_light_pos") {
            m.interior_light_pos = v;
        }
        if let Some(v) = ini_f32(&ini, "LIGHTING", "interior_light_range") {
            m.interior_light_range = v.clamp(0.25, 10.0);
        }
        if let Some(v) = ini_f32(&ini, "LIGHTING", "interior_light_intensity") {
            m.interior_light_intensity = v.clamp(0.0, 4.0);
        }

        if let Some(raw) = ini.get_utf8("HOOD", "mode") {
            m.hood_mode = CabinPartMode::parse(&raw);
        }
        if let Some(raw) = ini.get_utf8("WIPERS", "mode") {
            m.wipers_mode = CabinPartMode::parse(&raw);
        }
        let mut base_wiper = m.wipers[0];
        if let Some(ax) = ini
            .get_utf8("WIPERS", "axis")
            .and_then(|s| CabinAxis::parse(&s))
        {
            base_wiper.axis = ax;
        }
        if let Some(v) = ini_f32(&ini, "WIPERS", "zero_deg") {
            base_wiper.zero_deg = v;
        }
        if let Some(v) = ini_f32(&ini, "WIPERS", "sweep_deg") {
            base_wiper.sweep_deg = v;
        }
        m.wipers = [base_wiper; 4];
        for (i, slot) in m.wipers.iter_mut().enumerate() {
            let sec = format!("WIPER.{i}");
            if let Some(ax) = ini
                .get_utf8(&sec, "axis")
                .and_then(|s| CabinAxis::parse(&s))
            {
                slot.axis = ax;
            }
            if let Some(v) = ini_f32(&ini, &sec, "zero_deg") {
                slot.zero_deg = v;
            }
            if let Some(v) = ini_f32(&ini, &sec, "sweep_deg") {
                slot.sweep_deg = v;
            }
        }

        if let Some(ax) = ini
            .get_utf8("WHEEL", "axis")
            .and_then(|s| CabinAxis::parse(&s))
        {
            m.wheel_axis = ax;
        }
        if let Some(v) = ini_f32(&ini, "WHEEL", "scale") {
            m.wheel_scale = v.clamp(-4.0, 4.0);
        }

        parse_gauge_section(&ini, "GAUGE.SPEED", &mut m.gauge_speed);
        parse_gauge_section(&ini, "GAUGE.TACHO", &mut m.gauge_tacho);
        parse_gauge_section(&ini, "GAUGE.FUEL", &mut m.gauge_fuel);
        parse_gauge_section(&ini, "GAUGE.TEMP", &mut m.gauge_temp);
        parse_gauge_section(&ini, "GAUGE.OIL", &mut m.gauge_oil);
        parse_gauge_section(&ini, "GAUGE.AIR", &mut m.gauge_air);
        parse_gauge_section(&ini, "PEDAL.GAS", &mut m.pedal_gas);
        parse_gauge_section(&ini, "PEDAL.BRAKE", &mut m.pedal_brake);
        parse_gauge_section(&ini, "PEDAL.CLUTCH", &mut m.pedal_clutch);
        parse_gauge_section(&ini, "SHIFTER", &mut m.shifter);
        parse_gauge_section(&ini, "HANDBRAKE", &mut m.handbrake_lever);
        parse_gauge_section(&ini, "STALK.TURN", &mut m.stalk_turn);
        parse_gauge_section(&ini, "STALK.WIPER", &mut m.stalk_wiper);

        if let Some(mode) = ini
            .get_utf8("PAINT", "mode")
            .and_then(|s| CabinPaintMode::parse(&s))
        {
            m.paint_mode = mode;
        }
        if let Some(mat) = ini.get_utf8("PAINT", "material") {
            let t = mat.trim();
            if !t.is_empty() {
                m.paint_material = t.to_owned();
            }
        }

        Ok(m)
    }

    /// Resolves effective hood mode (`Glb` if `.glb` defines `Hood*`, else `RetailB3d`, unless overridden).
    #[inline]
    #[must_use]
    pub fn effective_hood_mode(&self, has_glb_hood: bool) -> CabinPartMode {
        self.hood_mode.unwrap_or(if has_glb_hood {
            CabinPartMode::Glb
        } else {
            CabinPartMode::RetailB3d
        })
    }

    /// Resolves effective wipers mode (`Glb` if `.glb` defines `Wiper0..3`, else `RetailB3d`, unless overridden).
    #[inline]
    #[must_use]
    pub fn effective_wipers_mode(&self, has_glb_wipers: bool) -> CabinPartMode {
        self.wipers_mode.unwrap_or(if has_glb_wipers {
            CabinPartMode::Glb
        } else {
            CabinPartMode::RetailB3d
        })
    }

    /// Root transform matrix `[scale, offset]` applied to all `.glb` cabin nodes.
    #[must_use]
    pub fn root_matrix_col(&self) -> [f32; 16] {
        let s = self.scale;
        [
            s,
            0.0,
            0.0,
            0.0,
            0.0,
            s,
            0.0,
            0.0,
            0.0,
            0.0,
            s,
            0.0,
            self.offset[0],
            self.offset[1],
            self.offset[2],
            1.0,
        ]
    }

    /// Cab-camera-space root transform for Pass 5.5 (`CabMsaa`): subtracts `vehicle_cam_origin`
    /// when `space == CabinSpace::Vehicle` so 1:1 metric vehicle-authored cabins align seamlessly
    /// with the retail cab eye & exterior world.
    #[must_use]
    pub fn cab_pass_root_matrix_col(&self, vehicle_cam_origin: [f32; 3]) -> [f32; 16] {
        let mut m = self.root_matrix_col();
        if self.space == CabinSpace::Vehicle {
            m[12] -= vehicle_cam_origin[0];
            m[13] -= vehicle_cam_origin[1];
            m[14] -= vehicle_cam_origin[2];
        }
        m
    }

    /// Vehicle-local root transform for rendering `ExteriorInterior` (`LOD1`) inside the exterior
    /// player truck in the world pass (`truck_world * vehicle_local_root`).
    #[must_use]
    pub fn vehicle_local_root_matrix_col(&self, vehicle_cam_origin: [f32; 3]) -> [f32; 16] {
        let mut m = self.root_matrix_col();
        if self.space == CabinSpace::Cab {
            m[12] += vehicle_cam_origin[0];
            m[13] += vehicle_cam_origin[1];
            m[14] += vehicle_cam_origin[2];
        }
        m
    }
}

/// Per-frame live state supplied by `openkor-app` when rendering an active 3D `.glb` cabin.
#[derive(Debug, Clone)]
pub struct Cabin3dFrameState {
    pub view_matrix: [f32; 16],
    pub proj_matrix: [f32; 16],
    pub pixel_viewport: PixelViewport,
    pub logical_viewport: LogicalViewport,
    /// Retail driver eye origin inside the exterior vehicle (`player_view.camera_origin_604()`),
    /// used to align `CabinSpace::Vehicle` cabins and `ExteriorInterior` (`LOD1`) meshes.
    pub vehicle_cam_origin: [f32; 3],
    pub wheel_angle_rad: f32,
    pub speed_norm: f32,
    pub tacho_norm: f32,
    pub fuel_norm: f32,
    pub temp_norm: f32,
    pub oil_norm: f32,
    pub air_norm: f32,
    pub throttle_norm: f32,
    pub brake_norm: f32,
    pub clutch_norm: f32,
    pub shifter_norm: f32,
    pub turn_stalk: f32,
    pub wiper_stalk: f32,
    pub wiper_rot_y: f32,
    pub damage_fc_slot: i32,
    pub show_glass: bool,
    pub glass_tex: Option<TextureId>,
    pub glass_env_tex: Option<TextureId>,
    pub mirror_l_tex: Option<TextureId>,
    pub mirror_r_tex: Option<TextureId>,
    pub paint_rgb: [f32; 3],
    pub backlight_intensity: f32,
    pub ignition: bool,
    pub headlights: bool,
    pub high_beam: bool,
    pub extra_lights: bool,
    pub fuel_low: bool,
    pub handbrake: bool,
    pub trailer: bool,
    pub auto_gearbox: bool,
    pub radar_installed: bool,
    pub radar_alert: bool,
    pub abs_installed: bool,
    pub nitro_installed: bool,
    pub nitro_active: bool,
    pub armor_installed: bool,
    pub engine_upgraded: bool,
    pub brakes_on: bool,
    pub reversing: bool,
    pub damage_high: bool,
    pub turn_left: bool,
    pub turn_right: bool,
    pub hazard: bool,
    pub parking_lights: bool,
    pub wipers_active: bool,
    pub gear: CabinGear,
}

impl Default for Cabin3dFrameState {
    fn default() -> Self {
        let id = StageState::identity_matrix();
        Self {
            view_matrix: id,
            proj_matrix: id,
            pixel_viewport: PixelViewport::full(1, 1),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 1.0, 1.0),
            vehicle_cam_origin: [0.0, 0.0, 0.0],
            wheel_angle_rad: 0.0,
            speed_norm: 0.0,
            tacho_norm: 0.0,
            fuel_norm: 1.0,
            temp_norm: 0.5,
            oil_norm: 0.5,
            air_norm: 0.8,
            throttle_norm: 0.0,
            brake_norm: 0.0,
            clutch_norm: 0.0,
            shifter_norm: 0.5,
            turn_stalk: 0.0,
            wiper_stalk: 0.0,
            wiper_rot_y: 0.0,
            damage_fc_slot: 0,
            show_glass: false,
            glass_tex: None,
            glass_env_tex: None,
            mirror_l_tex: None,
            mirror_r_tex: None,
            paint_rgb: [1.0, 1.0, 1.0],
            backlight_intensity: 0.0,
            ignition: true,
            headlights: false,
            high_beam: false,
            extra_lights: false,
            fuel_low: false,
            handbrake: false,
            trailer: false,
            auto_gearbox: false,
            radar_installed: false,
            radar_alert: false,
            abs_installed: false,
            nitro_installed: false,
            nitro_active: false,
            armor_installed: false,
            engine_upgraded: false,
            brakes_on: false,
            reversing: false,
            damage_high: false,
            turn_left: false,
            turn_right: false,
            hazard: false,
            parking_lights: false,
            wipers_active: false,
            gear: CabinGear::Neutral,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeRole {
    Static,
    Wheel,
    GaugeSpeed,
    GaugeTacho,
    GaugeFuel,
    GaugeTemp,
    GaugeOil,
    GaugeAir,
    PedalGas,
    PedalBrake,
    PedalClutch,
    Shifter,
    HandbrakeLever,
    StalkTurn,
    StalkWiper,
    Wiper(u8),
    Glass,
    MirrorGlassL,
    MirrorGlassR,
    Hood(u8),
    ExteriorInterior,
    Prop(CabinCondition),
    Indicator(CabinCondition),
}

impl NodeRole {
    fn classify(name: &str) -> Self {
        let trimmed = name.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower == "wheel" || lower == "steeringwheel" || lower == "rule" {
            return Self::Wheel;
        }
        if lower == "speed" || lower == "needlespeed" {
            return Self::GaugeSpeed;
        }
        if lower == "tacho" || lower == "needletacho" {
            return Self::GaugeTacho;
        }
        if lower == "fuel" || lower == "needlefuel" {
            return Self::GaugeFuel;
        }
        if lower == "temp" || lower == "needletemp" || lower == "coolant" {
            return Self::GaugeTemp;
        }
        if lower == "oil" || lower == "needleoil" {
            return Self::GaugeOil;
        }
        if lower == "air" || lower == "needleair" || lower == "pressure" {
            return Self::GaugeAir;
        }
        if lower == "pedal_gas" || lower == "pedalgas" || lower == "gaspedal" || lower == "throttle"
        {
            return Self::PedalGas;
        }
        if lower == "pedal_brake" || lower == "pedalbrake" || lower == "brakepedal" {
            return Self::PedalBrake;
        }
        if lower == "pedal_clutch" || lower == "pedalclutch" || lower == "clutchpedal" {
            return Self::PedalClutch;
        }
        if lower == "shifter"
            || lower == "gearshift"
            || lower == "gearstick"
            || lower == "gear_lever"
        {
            return Self::Shifter;
        }
        if lower == "handbrake" || lower == "handbrake_lever" || lower == "parkbrake" {
            return Self::HandbrakeLever;
        }
        if lower == "stalk_turn" || lower == "turnstalk" || lower == "turn_stalk" {
            return Self::StalkTurn;
        }
        if lower == "stalk_wiper" || lower == "wiperstalk" || lower == "wiper_stalk" {
            return Self::StalkWiper;
        }
        if lower == "wiper" || lower == "wiper0" {
            return Self::Wiper(0);
        }
        if lower == "wiper1" {
            return Self::Wiper(1);
        }
        if lower == "wiper2" {
            return Self::Wiper(2);
        }
        if lower == "wiper3" {
            return Self::Wiper(3);
        }
        if lower == "glass" || lower == "windshield" {
            return Self::Glass;
        }
        if lower == "mirrorglassl" || lower == "mirrorl_glass" {
            return Self::MirrorGlassL;
        }
        if lower == "mirrorglassr" || lower == "mirrorr_glass" {
            return Self::MirrorGlassR;
        }
        if lower == "hood" || lower == "hood0" {
            return Self::Hood(0);
        }
        if lower == "hood_dmg1" || lower == "hood1" {
            return Self::Hood(1);
        }
        if lower == "hood_dmg2" || lower == "hood2" {
            return Self::Hood(2);
        }
        if lower == "exteriorinterior"
            || lower == "exterior_lod_interior"
            || lower == "lod1_interior"
            || lower.starts_with("exteriorinterior_")
            || lower.starts_with("exterior_lod_interior_")
            || lower.starts_with("lod1_interior_")
        {
            return Self::ExteriorInterior;
        }
        if let Some(rest) = lower.strip_prefix("prop_")
            && let Some(cond) = CabinCondition::parse(rest)
        {
            return Self::Prop(cond);
        }
        if let Some(rest) = lower.strip_prefix("indicator_")
            && let Some(cond) = CabinCondition::parse(rest)
        {
            return Self::Indicator(cond);
        }
        if lower == "radar" || lower == "radardetector" {
            return Self::Prop(CabinCondition::RadarInstalled);
        }
        Self::Static
    }

    const fn is_animated(self) -> bool {
        matches!(
            self,
            Self::Wheel
                | Self::GaugeSpeed
                | Self::GaugeTacho
                | Self::GaugeFuel
                | Self::GaugeTemp
                | Self::GaugeOil
                | Self::GaugeAir
                | Self::PedalGas
                | Self::PedalBrake
                | Self::PedalClutch
                | Self::Shifter
                | Self::HandbrakeLever
                | Self::StalkTurn
                | Self::StalkWiper
                | Self::Wiper(_)
        )
    }
}

struct GpuCabinNode {
    role: NodeRole,
    local_matrix: [f32; 16],
    local_det_negative: bool,
    children: Vec<usize>,
    batches: Vec<GpuCabinBatch>,
}

struct GpuCabinBatch {
    first_index: u32,
    index_count: u32,
    material_idx: Option<usize>,
    prebaked_world: bool,
    is_translucent: bool,
    node_role: NodeRole,
}

#[derive(Clone, Copy)]
struct EvalNodePose {
    world_col: [f32; 16],
    det_negative: bool,
    visible: bool,
}

/// Cab-local axis-aligned bounding box `(min, max)` for a `.glb` mirror glass surface.
pub type CabinMirrorAabb = ([f32; 3], [f32; 3]);

struct EvalStackItem {
    node_idx: usize,
    parent_mat: [f32; 16],
    parent_det_neg: bool,
    parent_visible: bool,
    parent_anim_role: Option<NodeRole>,
    in_exterior_lod: bool,
}

struct LoadedCabin3d {
    vehicle_id: Option<String>,
    cabin_model_override: Option<String>,
    cabin_ini_override: Option<String>,
    prefix: String,
    cache_key: (String, String),
    base_dir: String,
    manifest: Cabin3dManifest,
    static_buffer: Option<StaticBufferId>,
    owned_textures: Vec<TextureId>,
    white_tex: TextureId,
    materials: Vec<GpuGltfMaterial>,
    nodes: Vec<GpuCabinNode>,
    roots: Vec<usize>,
    cameras: Vec<CabinCameraPreset>,
    has_glb_hood: bool,
    has_glb_wipers: bool,
    has_exterior_lod: bool,
    mirror_l_bounds: Option<CabinMirrorAabb>,
    mirror_r_bounds: Option<CabinMirrorAabb>,
    tracked_files: Vec<(String, u64, i128)>,
    ini_path: String,
    ini_existed: bool,
}

/// GPU-resident modular 3D `.glb` cabin bank with leak-free hot reload.
#[derive(Default)]
pub struct Cabin3dBank {
    active: Option<LoadedCabin3d>,
    missing_keys: BTreeSet<(String, String)>,
    pose_scratch: Vec<EvalNodePose>,
    eval_stack: Vec<EvalStackItem>,
}

impl Cabin3dBank {
    /// Creates an empty [`Cabin3dBank`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when a 3D `.glb` cabin is currently loaded and active.
    #[must_use]
    pub fn has_active_cabin(&self) -> bool {
        self.active.is_some()
    }

    /// Returns the loaded cabin's manifest if active.
    #[must_use]
    pub fn active_manifest(&self) -> Option<&Cabin3dManifest> {
        self.active.as_ref().map(|c| &c.manifest)
    }

    /// Returns the loaded cabin's coordinate space (`Cab` when no cabin is active).
    #[must_use]
    pub fn active_space(&self) -> CabinSpace {
        self.active
            .as_ref()
            .map_or(CabinSpace::Cab, |c| c.manifest.space)
    }

    /// Returns all `Cam_*` interior camera presets discovered in the active `.glb` cabin,
    /// deterministically ordered (`Driver`, `LeanOutL`, `LeanOutR`, `Dash`, `Passenger`, `Sleeper`,
    /// then custom presets alphabetically).
    #[must_use]
    pub fn active_cameras(&self) -> &[CabinCameraPreset] {
        self.active.as_ref().map_or(&[], |c| &c.cameras)
    }

    /// Returns `true` when the active `.glb` cabin contains at least one mesh batch under an
    /// `ExteriorInterior` (`LOD1`) node for rendering inside the exterior truck in 3rd-person view.
    #[must_use]
    pub fn has_exterior_lod_interior(&self) -> bool {
        self.active.as_ref().is_some_and(|c| c.has_exterior_lod)
    }

    /// Resolves `(eye_offset_rel_to_driver_origin, yaw_rad, pitch_rad)` for camera preset
    /// `preset_idx`, converting from `CabinSpace::Vehicle` into cab-camera-relative offsets when
    /// needed.
    #[must_use]
    pub fn camera_preset_pose(
        &self,
        preset_idx: usize,
        vehicle_cam_origin: [f32; 3],
    ) -> Option<([f32; 3], f32, f32)> {
        let c = self.active.as_ref()?;
        let cam = c.cameras.get(preset_idx)?;
        let pos = if c.manifest.space == CabinSpace::Vehicle {
            [
                cam.position[0] - vehicle_cam_origin[0],
                cam.position[1] - vehicle_cam_origin[1],
                cam.position[2] - vehicle_cam_origin[2],
            ]
        } else {
            cam.position
        };
        Some((pos, cam.yaw_rad, cam.pitch_rad))
    }

    /// Returns `(has_mirror_glass_l, has_mirror_glass_r)` for the active `.glb` cabin.
    #[must_use]
    pub fn active_mirror_glass_flags(&self) -> (bool, bool) {
        self.active.as_ref().map_or((false, false), |c| {
            (c.mirror_l_bounds.is_some(), c.mirror_r_bounds.is_some())
        })
    }

    /// Returns cab-camera-space AABBs `(min, max)` for `MirrorGlassL` and `MirrorGlassR` when
    /// present in the active `.glb` cabin, shifting by `-vehicle_cam_origin` in `Vehicle` space.
    #[must_use]
    pub fn active_mirror_bounds_for(
        &self,
        vehicle_cam_origin: [f32; 3],
    ) -> (Option<CabinMirrorAabb>, Option<CabinMirrorAabb>) {
        let Some(c) = self.active.as_ref() else {
            return (None, None);
        };
        let shift = |b: CabinMirrorAabb| -> CabinMirrorAabb {
            if c.manifest.space == CabinSpace::Vehicle {
                (
                    [
                        b.0[0] - vehicle_cam_origin[0],
                        b.0[1] - vehicle_cam_origin[1],
                        b.0[2] - vehicle_cam_origin[2],
                    ],
                    [
                        b.1[0] - vehicle_cam_origin[0],
                        b.1[1] - vehicle_cam_origin[1],
                        b.1[2] - vehicle_cam_origin[2],
                    ],
                )
            } else {
                b
            }
        };
        (c.mirror_l_bounds.map(shift), c.mirror_r_bounds.map(shift))
    }

    /// Returns cab-local AABBs `(min, max)` for `MirrorGlassL` and `MirrorGlassR` when present in
    /// the active `.glb` cabin (assuming zero `vehicle_cam_origin` shift).
    #[must_use]
    pub fn active_mirror_bounds(&self) -> (Option<CabinMirrorAabb>, Option<CabinMirrorAabb>) {
        self.active_mirror_bounds_for([0.0; 3])
    }

    /// Returns the effective hood mode (`RetailB3d` / `Glb` / `None`) for the active cabin.
    #[must_use]
    pub fn active_hood_mode(&self) -> Option<CabinPartMode> {
        self.active
            .as_ref()
            .map(|c| c.manifest.effective_hood_mode(c.has_glb_hood))
    }

    /// Returns the effective wipers mode (`RetailB3d` / `Glb` / `None`) for the active cabin.
    #[must_use]
    pub fn active_wipers_mode(&self) -> Option<CabinPartMode> {
        self.active
            .as_ref()
            .map(|c| c.manifest.effective_wipers_mode(c.has_glb_wipers))
    }

    /// Returns the count of GPU textures owned by the currently loaded cabin (`0` when unloaded).
    #[must_use]
    pub fn active_texture_count(&self) -> usize {
        self.active.as_ref().map_or(0, |c| c.owned_textures.len())
    }

    /// Returns an optional cab-camera-space `ForwardHemi` `PointLight` when
    /// `[LIGHTING] interior_light = true` and effective backlight intensity is positive,
    /// shifting `interior_light_pos` by `-vehicle_cam_origin` when `space == Vehicle`.
    #[must_use]
    pub fn interior_point_light_for(
        &self,
        backlight_intensity: f32,
        vehicle_cam_origin: [f32; 3],
    ) -> Option<LightDesc> {
        let c = self.active.as_ref()?;
        if !c.manifest.interior_light {
            return None;
        }
        let intensity = c.manifest.interior_light_intensity * backlight_intensity.clamp(0.0, 1.0);
        if intensity <= 1e-4 {
            return None;
        }
        let pos = if c.manifest.space == CabinSpace::Vehicle {
            [
                c.manifest.interior_light_pos[0] - vehicle_cam_origin[0],
                c.manifest.interior_light_pos[1] - vehicle_cam_origin[1],
                c.manifest.interior_light_pos[2] - vehicle_cam_origin[2],
            ]
        } else {
            c.manifest.interior_light_pos
        };
        let col = c.manifest.backlight_color;
        Some(LightDesc {
            kind: LightType::Point,
            position: pos,
            direction: [0.0, 0.0, -1.0],
            diffuse: [
                col[0] * intensity,
                col[1] * intensity,
                col[2] * intensity,
                1.0,
            ],
            ambient: [0.0; 4],
            attenuation: [1.0, 0.4, 0.25],
            range: c.manifest.interior_light_range,
            falloff: 1.0,
            theta: 0.0,
            phi: 0.0,
            grazing_lift: 0.0,
            shadow_slot: -1,
            shadow_strength: 0.0,
        })
    }

    /// Returns an optional cab-local `ForwardHemi` `PointLight` assuming zero `vehicle_cam_origin`.
    #[must_use]
    pub fn interior_point_light(&self, backlight_intensity: f32) -> Option<LightDesc> {
        self.interior_point_light_for(backlight_intensity, [0.0; 3])
    }

    /// Clears negative-lookup entries so newly added mod cabins are discovered immediately.
    pub fn invalidate_missing_cache(&mut self) {
        self.missing_keys.clear();
    }

    /// Returns the resolved VFS base directory (`vehicles/<id>` or `cabins/<Prefix>`) of the
    /// currently loaded 3D cabin, if active.
    #[must_use]
    pub fn active_base_dir(&self) -> Option<&str> {
        self.active.as_ref().map(|c| c.base_dir.as_str())
    }

    /// Ensures the 3D `.glb` cabin for `prefix` (e.g. `"Zil"`) is loaded from `cabins/<Prefix>/`.
    /// Returns `true` if an active `.glb` cabin is ready for `prefix`.
    pub fn ensure_loaded(
        &mut self,
        engine: &mut RenderEngine,
        vfs: &dyn Vfs,
        prefix: &str,
    ) -> bool {
        self.ensure_loaded_for_vehicle(engine, vfs, None, prefix)
    }

    /// Ensures the 3D `.glb` cabin is loaded for modular `vehicle_id` (probing
    /// `vehicles/<vehicle_id>/cabin.glb` first) or falling back to `cabins/<fallback_prefix>/`.
    pub fn ensure_loaded_for_vehicle(
        &mut self,
        engine: &mut RenderEngine,
        vfs: &dyn Vfs,
        vehicle_id: Option<&str>,
        fallback_prefix: &str,
    ) -> bool {
        self.ensure_loaded_for_vehicle_with_overrides(
            engine,
            vfs,
            vehicle_id,
            None,
            None,
            fallback_prefix,
        )
    }

    /// Same as [`Self::ensure_loaded_for_vehicle`] with optional explicit `[CABIN] model` and
    /// `[CABIN] ini` relative filenames from `vehicles/<id>/vehicle.ini`.
    pub fn ensure_loaded_for_vehicle_with_overrides(
        &mut self,
        engine: &mut RenderEngine,
        vfs: &dyn Vfs,
        vehicle_id: Option<&str>,
        cabin_model_override: Option<&str>,
        cabin_ini_override: Option<&str>,
        fallback_prefix: &str,
    ) -> bool {
        let vid_trimmed = vehicle_id.map(str::trim).filter(|s| !s.is_empty());
        let pfx_trimmed = fallback_prefix.trim();
        let vid_key = vid_trimmed.map_or_else(String::new, str::to_ascii_lowercase);
        let pfx_key = pfx_trimmed.to_ascii_lowercase();
        if vid_key.is_empty() && pfx_key.is_empty() {
            self.unload_all(engine);
            return false;
        }
        let cache_key = (vid_key, pfx_key);
        if let Some(cur) = &self.active
            && cur.cache_key == cache_key
        {
            return true;
        }
        if self.missing_keys.contains(&cache_key) {
            self.unload_all(engine);
            return false;
        }
        self.unload_all(engine);
        match load_cabin_3d_for_vehicle(
            engine,
            vfs,
            vid_trimmed,
            cabin_model_override,
            cabin_ini_override,
            pfx_trimmed,
            cache_key.clone(),
        ) {
            Ok(Some(loaded)) => {
                self.active = Some(loaded);
                true
            }
            Ok(None) => {
                self.missing_keys.insert(cache_key);
                false
            }
            Err(err) => {
                log::warn!(
                    "Cabin3dBank: failed to load 3D cabin (vehicle={:?}, prefix='{}'): {err}",
                    vid_trimmed,
                    pfx_trimmed
                );
                self.missing_keys.insert(cache_key);
                false
            }
        }
    }

    /// Returns `true` when any tracked `.glb` / `cabin.ini` file changed `(size, mtime_nanos)`
    /// on disk. Safely returns `false` when `Vfs::stat` reports `mtime_nanos == 0` (Android APK).
    #[must_use]
    pub fn has_changed_on_disk(&self, vfs: &dyn Vfs) -> bool {
        let Some(cur) = &self.active else {
            return false;
        };
        for (path, prev_size, prev_mtime) in &cur.tracked_files {
            let Ok(meta) = vfs.stat(path) else {
                return true;
            };
            if meta.mtime_nanos == 0 {
                continue;
            }
            if meta.size != *prev_size || meta.mtime_nanos != *prev_mtime {
                return true;
            }
        }
        if !cur.ini_existed
            && let Ok(meta) = vfs.stat(&cur.ini_path)
            && meta.mtime_nanos != 0
        {
            return true;
        }
        false
    }

    /// Reloads the active cabin atomically: parses and uploads the new version before releasing
    /// old GPU resources, keeping the previous cabin active (with refreshed file metadata) if an
    /// in-progress Blender export is momentarily unreadable. Returns `true` if a cabin is active.
    pub fn reload_active(&mut self, engine: &mut RenderEngine, vfs: &dyn Vfs) -> bool {
        self.missing_keys.clear();
        let Some((vehicle_id, model_ov, ini_ov, prefix, cache_key, prev_ini_path)) =
            self.active.as_ref().map(|c| {
                (
                    c.vehicle_id.clone(),
                    c.cabin_model_override.clone(),
                    c.cabin_ini_override.clone(),
                    c.prefix.clone(),
                    c.cache_key.clone(),
                    c.ini_path.clone(),
                )
            })
        else {
            return false;
        };
        match load_cabin_3d_for_vehicle(
            engine,
            vfs,
            vehicle_id.as_deref(),
            model_ov.as_deref(),
            ini_ov.as_deref(),
            &prefix,
            cache_key.clone(),
        ) {
            Ok(Some(loaded)) => {
                self.unload_all(engine);
                self.active = Some(loaded);
                true
            }
            Ok(None) => {
                self.unload_all(engine);
                self.missing_keys.insert(cache_key);
                false
            }
            Err(err) => {
                log::warn!(
                    "Cabin3dBank: reload of (vehicle={:?}, prefix='{}') failed (keeping previous cabin active): {err}",
                    vehicle_id,
                    prefix
                );
                if let Some(cur) = self.active.as_mut() {
                    for (path, size, mtime) in &mut cur.tracked_files {
                        if let Ok(st) = vfs.stat(path) {
                            *size = st.size;
                            *mtime = st.mtime_nanos;
                        }
                    }
                    if let Ok(st) = vfs.stat(&prev_ini_path) {
                        cur.ini_existed = true;
                        if !cur
                            .tracked_files
                            .iter()
                            .any(|(p, _, _)| p == &prev_ini_path)
                        {
                            cur.tracked_files
                                .push((prev_ini_path, st.size, st.mtime_nanos));
                        }
                    } else {
                        cur.ini_existed = false;
                    }
                }
                true
            }
        }
    }

    /// Destroys all GPU static buffers and textures owned by the active cabin with zero leaks.
    pub fn unload_all(&mut self, engine: &mut RenderEngine) {
        if let Some(cur) = self.active.take() {
            if let Some(sb) = cur.static_buffer {
                engine.destroy_static_buffer(sb);
            }
            for tex in cur.owned_textures {
                engine.destroy_texture(tex);
            }
        }
        self.pose_scratch.clear();
        self.eval_stack.clear();
    }

    /// Evaluates animated node poses for the current frame and renders all opaque & `MASK` `.glb`
    /// batches (plus `MirrorGlassL/R`, `Indicator_*`, active `Hood*`, `Wiper0..3`, `Prop_*`)
    /// with Reversed-Z `CompareFunc::LessEqual` depth test and write enabled.
    /// Nodes under `ExteriorInterior` (`LOD1`) are automatically hidden in this 1st-person pass.
    pub fn render_opaque_and_cutout(
        &mut self,
        engine: &mut RenderEngine,
        frame: &Cabin3dFrameState,
    ) -> Result<usize, crate::RenderError> {
        let Some(root_mat) = self.active.as_ref().map(|c| {
            c.manifest
                .cab_pass_root_matrix_col(frame.vehicle_cam_origin)
        }) else {
            return Ok(0);
        };
        self.eval_poses(frame, root_mat, false);
        self.render_pass_subset(engine, frame, false, root_mat)
    }

    /// Renders all translucent (`BLEND`) `.glb` batches and the `Glass` raindrop mesh with
    /// `z_enable = true, z_write_enable = false, z_func = CompareFunc::LessEqual`.
    /// Must be called after [`Self::render_opaque_and_cutout`] (and after hybrid `retail_b3d` wipers).
    pub fn render_translucent(
        &mut self,
        engine: &mut RenderEngine,
        frame: &Cabin3dFrameState,
    ) -> Result<usize, crate::RenderError> {
        let Some(root_mat) = self.active.as_ref().map(|c| {
            c.manifest
                .cab_pass_root_matrix_col(frame.vehicle_cam_origin)
        }) else {
            return Ok(0);
        };
        if self.pose_scratch.len() != self.active.as_ref().map_or(0, |c| c.nodes.len()) {
            self.eval_poses(frame, root_mat, false);
        }
        self.render_pass_subset(engine, frame, true, root_mat)
    }

    /// Renders ONLY opaque & `MASK` `ExteriorInterior` (`LOD1`) meshes inside the player's
    /// exterior truck (safe for Pass 3 `Prepass` and Pass 5 `MainOpaque` before SSR/glass).
    pub fn render_exterior_lod_interior_opaque(
        &mut self,
        engine: &mut RenderEngine,
        frame: &Cabin3dFrameState,
        truck_world_col: [f32; 16],
    ) -> Result<usize, crate::RenderError> {
        let Some(world_root) = self.active.as_ref().and_then(|c| {
            c.has_exterior_lod.then(|| {
                let veh_root = c
                    .manifest
                    .vehicle_local_root_matrix_col(frame.vehicle_cam_origin);
                mat4_mul_col(&truck_world_col, &veh_root)
            })
        }) else {
            return Ok(0);
        };
        self.eval_poses(frame, world_root, true);
        self.render_pass_subset(engine, frame, false, world_root)
    }

    /// Renders ONLY translucent (`BLEND`) `ExteriorInterior` (`LOD1`) meshes inside the player's
    /// exterior truck (safe for Pass 7 `PostSsr1x` / post-opaque before exterior `Glass_Ext`).
    pub fn render_exterior_lod_interior_translucent(
        &mut self,
        engine: &mut RenderEngine,
        frame: &Cabin3dFrameState,
        truck_world_col: [f32; 16],
    ) -> Result<usize, crate::RenderError> {
        let Some(world_root) = self.active.as_ref().and_then(|c| {
            c.has_exterior_lod.then(|| {
                let veh_root = c
                    .manifest
                    .vehicle_local_root_matrix_col(frame.vehicle_cam_origin);
                mat4_mul_col(&truck_world_col, &veh_root)
            })
        }) else {
            return Ok(0);
        };
        if self.pose_scratch.len() != self.active.as_ref().map_or(0, |c| c.nodes.len()) {
            self.eval_poses(frame, world_root, true);
        }
        self.render_pass_subset(engine, frame, true, world_root)
    }

    /// Renders both opaque and translucent `ExteriorInterior` (`LOD1`) subtrees inside the
    /// player's exterior truck in a single call.
    pub fn render_exterior_lod_interior(
        &mut self,
        engine: &mut RenderEngine,
        frame: &Cabin3dFrameState,
        truck_world_col: [f32; 16],
    ) -> Result<usize, crate::RenderError> {
        let mut draws = self.render_exterior_lod_interior_opaque(engine, frame, truck_world_col)?;
        draws += self.render_exterior_lod_interior_translucent(engine, frame, truck_world_col)?;
        Ok(draws)
    }

    fn eval_poses(
        &mut self,
        frame: &Cabin3dFrameState,
        root_mat: [f32; 16],
        exterior_lod_mode: bool,
    ) {
        let Some(cabin) = &self.active else {
            self.pose_scratch.clear();
            return;
        };
        let n = cabin.nodes.len();
        self.pose_scratch.resize(
            n,
            EvalNodePose {
                world_col: StageState::identity_matrix(),
                det_negative: false,
                visible: false,
            },
        );
        let wiper_norm = normalize_wiper_sweep(frame.wiper_rot_y);
        let hood_mode = cabin.manifest.effective_hood_mode(cabin.has_glb_hood);
        let wipers_mode = cabin.manifest.effective_wipers_mode(cabin.has_glb_wipers);

        self.eval_stack.clear();
        for &r in cabin.roots.iter().rev() {
            self.eval_stack.push(EvalStackItem {
                node_idx: r,
                parent_mat: root_mat,
                parent_det_neg: false,
                parent_visible: true,
                parent_anim_role: None,
                in_exterior_lod: false,
            });
        }

        while let Some(item) = self.eval_stack.pop() {
            let node = &cabin.nodes[item.node_idx];
            let next_in_ext = item.in_exterior_lod || node.role == NodeRole::ExteriorInterior;
            let self_visible = match node.role {
                NodeRole::ExteriorInterior => exterior_lod_mode,
                NodeRole::Hood(slot) => {
                    !exterior_lod_mode
                        && hood_mode == CabinPartMode::Glb
                        && i32::from(slot) == frame.damage_fc_slot
                }
                NodeRole::Wiper(_) => !exterior_lod_mode && wipers_mode == CabinPartMode::Glb,
                NodeRole::Glass => {
                    !exterior_lod_mode && frame.show_glass && frame.glass_tex.is_some()
                }
                NodeRole::MirrorGlassL => !exterior_lod_mode && frame.mirror_l_tex.is_some(),
                NodeRole::MirrorGlassR => !exterior_lod_mode && frame.mirror_r_tex.is_some(),
                NodeRole::Indicator(cond) => !exterior_lod_mode && cond.is_active(frame),
                NodeRole::Prop(cond) => cond.is_active(frame),
                NodeRole::Static
                | NodeRole::Wheel
                | NodeRole::GaugeSpeed
                | NodeRole::GaugeTacho
                | NodeRole::GaugeFuel
                | NodeRole::GaugeTemp
                | NodeRole::GaugeOil
                | NodeRole::GaugeAir
                | NodeRole::PedalGas
                | NodeRole::PedalBrake
                | NodeRole::PedalClutch
                | NodeRole::Shifter
                | NodeRole::HandbrakeLever
                | NodeRole::StalkTurn
                | NodeRole::StalkWiper => true,
            };
            let traverse_visible = item.parent_visible && self_visible;
            let render_visible = traverse_visible && (!exterior_lod_mode || next_in_ext);
            let skip_dup_anim = item.parent_anim_role == Some(node.role) && node.role.is_animated();
            let local_anim = if skip_dup_anim {
                node.local_matrix
            } else {
                match node.role {
                    NodeRole::Wheel => {
                        let ang = frame.wheel_angle_rad * cabin.manifest.wheel_scale;
                        let rot = cabin.manifest.wheel_axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::GaugeSpeed => {
                        let ang = cabin.manifest.gauge_speed.angle_rad(frame.speed_norm);
                        let rot = cabin.manifest.gauge_speed.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::GaugeTacho => {
                        let ang = cabin.manifest.gauge_tacho.angle_rad(frame.tacho_norm);
                        let rot = cabin.manifest.gauge_tacho.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::GaugeFuel => {
                        let ang = cabin.manifest.gauge_fuel.angle_rad(frame.fuel_norm);
                        let rot = cabin.manifest.gauge_fuel.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::GaugeTemp => {
                        let ang = cabin.manifest.gauge_temp.angle_rad(frame.temp_norm);
                        let rot = cabin.manifest.gauge_temp.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::GaugeOil => {
                        let ang = cabin.manifest.gauge_oil.angle_rad(frame.oil_norm);
                        let rot = cabin.manifest.gauge_oil.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::GaugeAir => {
                        let ang = cabin.manifest.gauge_air.angle_rad(frame.air_norm);
                        let rot = cabin.manifest.gauge_air.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::PedalGas => {
                        let ang = cabin.manifest.pedal_gas.angle_rad(frame.throttle_norm);
                        let rot = cabin.manifest.pedal_gas.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::PedalBrake => {
                        let ang = cabin.manifest.pedal_brake.angle_rad(frame.brake_norm);
                        let rot = cabin.manifest.pedal_brake.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::PedalClutch => {
                        let ang = cabin.manifest.pedal_clutch.angle_rad(frame.clutch_norm);
                        let rot = cabin.manifest.pedal_clutch.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::Shifter => {
                        let ang = cabin.manifest.shifter.angle_rad(frame.shifter_norm);
                        let rot = cabin.manifest.shifter.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::HandbrakeLever => {
                        let v = if frame.handbrake { 1.0 } else { 0.0 };
                        let ang = cabin.manifest.handbrake_lever.angle_rad(v);
                        let rot = cabin.manifest.handbrake_lever.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::StalkTurn => {
                        let ang = cabin.manifest.stalk_turn.signed_angle_rad(frame.turn_stalk);
                        let rot = cabin.manifest.stalk_turn.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::StalkWiper => {
                        let ang = cabin.manifest.stalk_wiper.angle_rad(frame.wiper_stalk);
                        let rot = cabin.manifest.stalk_wiper.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    NodeRole::Wiper(slot) => {
                        let spec = cabin.manifest.wipers[usize::from(slot).min(3)];
                        let ang = spec.angle_rad(wiper_norm);
                        let rot = spec.axis.rotation_col(ang);
                        mat4_mul_col(&node.local_matrix, &rot)
                    }
                    _ => node.local_matrix,
                }
            };
            let next_anim_role = if node.role.is_animated() {
                Some(node.role)
            } else {
                item.parent_anim_role
            };
            let world_col = mat4_mul_col(&item.parent_mat, &local_anim);
            let det_negative = item.parent_det_neg ^ node.local_det_negative;
            self.pose_scratch[item.node_idx] = EvalNodePose {
                world_col,
                det_negative,
                visible: render_visible,
            };
            for &child in node.children.iter().rev() {
                self.eval_stack.push(EvalStackItem {
                    node_idx: child,
                    parent_mat: world_col,
                    parent_det_neg: det_negative,
                    parent_visible: traverse_visible,
                    parent_anim_role: next_anim_role,
                    in_exterior_lod: next_in_ext,
                });
            }
        }
    }

    fn render_pass_subset(
        &self,
        engine: &mut RenderEngine,
        frame: &Cabin3dFrameState,
        translucent_pass: bool,
        root_mat: [f32; 16],
    ) -> Result<usize, crate::RenderError> {
        let Some(cabin) = &self.active else {
            return Ok(0);
        };
        let Some(sb) = cabin.static_buffer else {
            return Ok(0);
        };
        let bl = frame.backlight_intensity.clamp(0.0, 1.0);
        let eff_backlight =
            bl * cabin.manifest.backlight_gain + (1.0 - bl) * cabin.manifest.backlight_day_gain;

        let mut draws = 0usize;
        for (node_idx, node) in cabin.nodes.iter().enumerate() {
            let pose = self.pose_scratch[node_idx];
            if !pose.visible || node.batches.is_empty() {
                continue;
            }
            for batch in &node.batches {
                if batch.is_translucent != translucent_pass {
                    continue;
                }
                let world_matrix = if batch.prebaked_world {
                    root_mat
                } else {
                    pose.world_col
                };
                let flipped_det = !batch.prebaked_world && pose.det_negative;
                let mat = batch.material_idx.and_then(|i| cabin.materials.get(i));
                let double_sided = mat.is_some_and(|m| m.double_sided);
                let cull_mode = if double_sided {
                    CullMode::None
                } else if flipped_det {
                    CullMode::Ccw
                } else {
                    CullMode::Cw
                };

                let mut st = Draw3DState {
                    is_rhw: false,
                    has_diffuse: true,
                    has_normal: true,
                    lighting_enable: true,
                    z_enable: true,
                    z_write_enable: !translucent_pass,
                    z_func: CompareFunc::LessEqual,
                    cull_mode,
                    primitive: PrimitiveType::TriangleList,
                    world_matrix,
                    view_matrix: frame.view_matrix,
                    proj_matrix: frame.proj_matrix,
                    pixel_viewport: frame.pixel_viewport,
                    logical_viewport: frame.logical_viewport,
                    ..Default::default()
                };

                match batch.node_role {
                    NodeRole::MirrorGlassL | NodeRole::MirrorGlassR => {
                        let mirror_tex = if matches!(batch.node_role, NodeRole::MirrorGlassL) {
                            frame.mirror_l_tex
                        } else {
                            frame.mirror_r_tex
                        };
                        let Some(mtex) = mirror_tex else {
                            continue;
                        };
                        st.lighting_enable = false;
                        st.has_normal = false;
                        st.has_diffuse = false;
                        st.z_enable = true;
                        st.z_write_enable = true;
                        st.unlit_tint_rgba = [1.0, 1.0, 1.0, 1.0];
                        st.stages[0] = StageState {
                            texture: mtex,
                            color_op: 2,   // SELECTARG1
                            color_arg1: 2, // TEXTURE
                            color_arg2: 0,
                            alpha_op: 1, // DISABLE
                            alpha_arg1: 2,
                            alpha_arg2: 0,
                            tex_coord_index: 0,
                            address_u: TexAddress::Clamp,
                            address_v: TexAddress::Clamp,
                            mag_filter: FilterMode::Linear,
                            min_filter: FilterMode::Linear,
                            mip_enabled: false,
                            ..StageState::default_stage(0)
                        };
                    }
                    NodeRole::Glass => {
                        let Some(gtex) = frame.glass_tex else {
                            continue;
                        };
                        st.lighting_enable = false;
                        st.has_normal = false;
                        st.has_diffuse = false;
                        st.z_enable = true;
                        st.z_write_enable = false;
                        st.alpha_blend_enable = true;
                        st.src_blend = BlendFactor::SrcAlpha;
                        st.dst_blend = BlendFactor::InvSrcAlpha;
                        st.cull_mode = CullMode::None;
                        st.unlit_tint_rgba = [1.0, 1.0, 1.0, 1.0];
                        st.stages[0] = StageState {
                            texture: gtex,
                            color_op: 2,   // SELECTARG1
                            color_arg1: 2, // TEXTURE
                            color_arg2: 0,
                            alpha_op: 2,   // SELECTARG1
                            alpha_arg1: 2, // TEXTURE
                            alpha_arg2: 0,
                            tex_coord_index: 0,
                            address_u: TexAddress::Wrap,
                            address_v: TexAddress::Clamp,
                            mag_filter: FilterMode::Linear,
                            min_filter: FilterMode::Linear,
                            mip_enabled: false,
                            ..StageState::default_stage(0)
                        };
                        if let Some(env_tex) = frame.glass_env_tex {
                            // Stage 1: color = glass_env.txr (uv1 normalized), alpha = Current (Stage 0 raindrop alpha).
                            st.stages[1] = StageState {
                                texture: env_tex,
                                color_op: 2,   // SELECTARG1 (TEXTURE)
                                color_arg1: 2, // TEXTURE
                                color_arg2: 1, // CURRENT
                                alpha_op: 3,   // SELECTARG2 (CURRENT -> Stage 0 raindrop alpha!)
                                alpha_arg1: 2,
                                alpha_arg2: 1, // CURRENT
                                tex_coord_index: 1,
                                address_u: TexAddress::Clamp,
                                address_v: TexAddress::Clamp,
                                mag_filter: FilterMode::Linear,
                                min_filter: FilterMode::Linear,
                                mip_enabled: false,
                                ..StageState::default_stage(1)
                            };
                            st.semantic_material = SemanticMaterial::from_class(
                                SurfaceClass::Glass,
                                SurfaceFlags::REFRACTIVE_GLASS,
                            );
                        }
                    }
                    NodeRole::Indicator(_) => {
                        // Self-lit dashboard indicator (Bloom-independent, unlit).
                        st.lighting_enable = false;
                        st.has_normal = false;
                        st.has_diffuse = false;
                        let (tex, tint, alpha_mode) = if let Some(m) = mat {
                            let use_em = m.emissive_factor[0] > 1e-4
                                || m.emissive_factor[1] > 1e-4
                                || m.emissive_factor[2] > 1e-4;
                            let rgb = if use_em {
                                [
                                    (m.base_color_factor[0] * m.emissive_factor[0])
                                        .max(m.emissive_factor[0]),
                                    (m.base_color_factor[1] * m.emissive_factor[1])
                                        .max(m.emissive_factor[1]),
                                    (m.base_color_factor[2] * m.emissive_factor[2])
                                        .max(m.emissive_factor[2]),
                                ]
                            } else {
                                [
                                    m.base_color_factor[0],
                                    m.base_color_factor[1],
                                    m.base_color_factor[2],
                                ]
                            };
                            (
                                m.base_color_tex,
                                [rgb[0], rgb[1], rgb[2], m.base_color_factor[3]],
                                m.alpha_mode,
                            )
                        } else {
                            (cabin.white_tex, [1.0, 1.0, 1.0, 1.0], GltfAlphaMode::Opaque)
                        };
                        st.unlit_tint_rgba = tint;
                        apply_gltf_alpha_mode(&mut st, alpha_mode);
                        st.stages[0] = StageState {
                            texture: tex,
                            color_op: 4,   // MODULATE (TEXTURE * unlit_tint_rgba)
                            color_arg1: 2, // TEXTURE
                            color_arg2: 0, // DIFFUSE
                            alpha_op: 4,   // MODULATE
                            alpha_arg1: 2,
                            alpha_arg2: 0,
                            tex_coord_index: 0,
                            address_u: TexAddress::Wrap,
                            address_v: TexAddress::Wrap,
                            mag_filter: FilterMode::Linear,
                            min_filter: FilterMode::Linear,
                            mip_enabled: true,
                            ..StageState::default_stage(0)
                        };
                    }
                    _ => {
                        let (tex, bc, pbr_maps, alpha_mode, is_paint) = if let Some(m) = mat {
                            (
                                m.base_color_tex,
                                m.base_color_factor,
                                m.pbr_maps,
                                m.alpha_mode,
                                m.is_paint_target,
                            )
                        } else {
                            (
                                cabin.white_tex,
                                [1.0, 1.0, 1.0, 1.0],
                                PbrTextureMaps::default(),
                                GltfAlphaMode::Opaque,
                                false,
                            )
                        };
                        let use_paint_tint =
                            is_paint && cabin.manifest.paint_mode == CabinPaintMode::Tint;
                        if use_paint_tint {
                            let bc_srgb = [
                                linear_to_srgb_f32(bc[0].clamp(0.0, 1.0)),
                                linear_to_srgb_f32(bc[1].clamp(0.0, 1.0)),
                                linear_to_srgb_f32(bc[2].clamp(0.0, 1.0)),
                            ];
                            let diff = [
                                bc_srgb[0] * frame.paint_rgb[0],
                                bc_srgb[1] * frame.paint_rgb[1],
                                bc_srgb[2] * frame.paint_rgb[2],
                                bc[3],
                            ];
                            st.color_vertex = false;
                            st.diff_mat_src = 0;
                            st.amb_mat_src = 0;
                            st.material = MaterialDesc {
                                diffuse: diff,
                                ambient: diff,
                                emissive: [0.0; 4],
                            };
                        } else {
                            // `Vertex3D.color` holds `COLOR_0 * baseColorFactor` (sRGB RGBA8), so
                            // routing both diffuse and ambient material sources to vertex color
                            // honors glTF `baseColorFactor * COLOR_0 * baseColorTexture` cleanly.
                            st.color_vertex = true;
                            st.diff_mat_src = 1;
                            st.amb_mat_src = 1;
                            st.material = MaterialDesc {
                                diffuse: [1.0, 1.0, 1.0, 1.0],
                                ambient: [1.0, 1.0, 1.0, 1.0],
                                emissive: [0.0; 4],
                            };
                        }
                        apply_gltf_alpha_mode(&mut st, alpha_mode);
                        // Always keep Stage 0 active (`Modulate` with `white_tex` fallback when
                        // untextured) so `RenderEngine`'s `pbr_eligible` check stays active!
                        st.stages[0] = StageState {
                            texture: tex,
                            color_op: 4,   // MODULATE
                            color_arg1: 2, // TEXTURE
                            color_arg2: 0, // DIFFUSE
                            alpha_op: 4,   // MODULATE
                            alpha_arg1: 2,
                            alpha_arg2: 0,
                            tex_coord_index: 0,
                            address_u: TexAddress::Wrap,
                            address_v: TexAddress::Wrap,
                            mag_filter: FilterMode::Linear,
                            min_filter: FilterMode::Linear,
                            mip_enabled: matches!(alpha_mode, GltfAlphaMode::Opaque),
                            ..StageState::default_stage(0)
                        };
                        let mut eff_pbr = pbr_maps;
                        let mut sem = SemanticMaterial::from_class(
                            if is_paint {
                                SurfaceClass::CarPaint
                            } else {
                                SurfaceClass::CabInterior
                            },
                            0,
                        );
                        if (eff_pbr.mask & PBR_MAP_EMISSIVE) != 0 {
                            if eff_backlight <= 1e-4 {
                                // `scene_3d.wgsl` maps `emissive_gain <= 0.0 -> 1.0`, so clear the
                                // emissive mask bit cleanly when backlight is off!
                                eff_pbr.mask &= !PBR_MAP_EMISSIVE;
                            } else {
                                sem.emissive_gain = eff_backlight.clamp(1e-3, 8.0);
                            }
                        }
                        st.pbr_maps = eff_pbr;
                        st.semantic_material = sem;
                    }
                }

                engine.draw_3d_static(&st, sb, batch.first_index, batch.index_count)?;
                draws += 1;
            }
        }
        Ok(draws)
    }
}

#[allow(clippy::too_many_arguments)]
fn load_cabin_from_dir(
    engine: &mut RenderEngine,
    vfs: &dyn Vfs,
    dir: &str,
    vehicle_id: Option<String>,
    cabin_model_override: Option<String>,
    cabin_ini_override: Option<String>,
    prefix: String,
    cache_key: (String, String),
) -> Result<Option<LoadedCabin3d>, String> {
    let ini_name = cabin_ini_override.as_deref().unwrap_or("cabin.ini");
    let ini_path = format!("{dir}/{ini_name}");
    let mut tracked_files: Vec<(String, u64, i128)> = Vec::new();
    let (mut manifest, ini_existed) = if vfs.stat(&ini_path).is_ok() {
        let raw = vfs
            .read(&ini_path)
            .map_err(|e| format!("failed to read '{ini_path}': {e}"))?;
        let text = String::from_utf8_lossy(&raw);
        let parsed = Cabin3dManifest::parse_ini(&text)?;
        if let Ok(st) = vfs.stat(&ini_path) {
            tracked_files.push((ini_path.clone(), st.size, st.mtime_nanos));
        }
        (parsed, true)
    } else {
        (Cabin3dManifest::default(), false)
    };
    if let Some(ref model_ov) = cabin_model_override
        && manifest.model_file == "cabin.glb"
    {
        manifest.model_file = model_ov.clone();
    }

    let glb_path = format!("{dir}/{}", manifest.model_file);
    if vfs.stat(&glb_path).is_err() {
        return Ok(None);
    }
    if let Ok(st) = vfs.stat(&glb_path) {
        tracked_files.push((glb_path.clone(), st.size, st.mtime_nanos));
    }

    let scene =
        parse_glb_vfs(vfs, &glb_path).map_err(|e| format!("failed to parse '{glb_path}': {e}"))?;
    let loaded = upload_gltf_cabin(
        engine,
        vfs,
        dir,
        vehicle_id,
        cabin_model_override,
        cabin_ini_override,
        prefix,
        cache_key,
        manifest,
        &scene,
        tracked_files,
        ini_path,
        ini_existed,
    )?;
    Ok(Some(loaded))
}

#[allow(clippy::too_many_arguments)]
fn load_cabin_3d_for_vehicle(
    engine: &mut RenderEngine,
    vfs: &dyn Vfs,
    vehicle_id: Option<&str>,
    cabin_model_override: Option<&str>,
    cabin_ini_override: Option<&str>,
    fallback_prefix: &str,
    cache_key: (String, String),
) -> Result<Option<LoadedCabin3d>, String> {
    if let Some(vid) = vehicle_id {
        let veh_dir = format!("vehicles/{vid}");
        if let Some(loaded) = load_cabin_from_dir(
            engine,
            vfs,
            &veh_dir,
            Some(vid.to_owned()),
            cabin_model_override.map(str::to_owned),
            cabin_ini_override.map(str::to_owned),
            fallback_prefix.to_owned(),
            cache_key.clone(),
        )? {
            return Ok(Some(loaded));
        }
    }
    if !fallback_prefix.is_empty() {
        let cab_dir = format!("cabins/{fallback_prefix}");
        return load_cabin_from_dir(
            engine,
            vfs,
            &cab_dir,
            vehicle_id.map(str::to_owned),
            cabin_model_override.map(str::to_owned),
            cabin_ini_override.map(str::to_owned),
            fallback_prefix.to_owned(),
            cache_key,
        );
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn upload_gltf_cabin(
    engine: &mut RenderEngine,
    vfs: &dyn Vfs,
    dir: &str,
    vehicle_id: Option<String>,
    cabin_model_override: Option<String>,
    cabin_ini_override: Option<String>,
    prefix: String,
    cache_key: (String, String),
    manifest: Cabin3dManifest,
    scene: &GltfScene,
    mut tracked_files: Vec<(String, u64, i128)>,
    ini_path: String,
    ini_existed: bool,
) -> Result<LoadedCabin3d, String> {
    let mut owned_textures: Vec<TextureId> = Vec::new();
    let white_tex = upload_white_fallback_tex(engine)?;
    owned_textures.push(white_tex);

    let mut tex_cache = GltfTexCache::default();
    let mut gpu_materials: Vec<GpuGltfMaterial> = Vec::with_capacity(scene.materials.len());

    // Optional loose paint texture override (`[PAINT] mode = texture`, `paint.png`).
    let mut loose_paint_tex: Option<TextureId> = None;
    if manifest.paint_mode == CabinPaintMode::Texture {
        let paint_path = format!("{dir}/paint.png");
        if vfs.stat(&paint_path).is_ok()
            && let Ok(raw) = vfs.read(&paint_path)
            && let Ok(img) = decode_png_rgba8(&raw)
            && let Ok(tid) = engine.upload_rgba8_mips_with_space(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: img.width,
                    height: img.height,
                    data: &img.rgba,
                }],
                false,
                true,
                TextureColorSpace::Srgb,
            )
        {
            if let Ok(st) = vfs.stat(&paint_path) {
                tracked_files.push((paint_path, st.size, st.mtime_nanos));
            }
            owned_textures.push(tid);
            loose_paint_tex = Some(tid);
        }
    }

    let upload_res: Result<(), String> = (|| {
        for mat in &scene.materials {
            let gpu_mat = upload_gltf_material(
                engine,
                scene,
                mat,
                white_tex,
                loose_paint_tex,
                &manifest.paint_material,
                &mut tex_cache,
                &mut owned_textures,
            )?;
            gpu_materials.push(gpu_mat);
        }
        Ok(())
    })();
    if let Err(err) = upload_res {
        for tex in owned_textures {
            engine.destroy_texture(tex);
        }
        return Err(err);
    }

    // Precompute node roles, rest world transforms, and whether each node sits under an animated ancestor.
    let node_count = scene.nodes.len();
    let mut roles: Vec<NodeRole> = scene
        .nodes
        .iter()
        .map(|n| NodeRole::classify(&n.name))
        .collect();
    let mut rest_world = vec![StageState::identity_matrix(); node_count];
    let mut rest_det_neg = vec![false; node_count];
    let mut has_anim_ancestor = vec![false; node_count];
    let mut in_exterior_lod = vec![false; node_count];
    let mut visited = vec![false; node_count];

    struct PrepItem {
        idx: usize,
        parent_world: [f32; 16],
        parent_det_neg: bool,
        parent_anim: bool,
        parent_in_ext: bool,
        inherited_render_role: Option<NodeRole>,
    }
    let mut prep_stack: Vec<PrepItem> = Vec::with_capacity(node_count);
    for &r in scene.roots.iter().rev() {
        prep_stack.push(PrepItem {
            idx: r,
            parent_world: StageState::identity_matrix(),
            parent_det_neg: false,
            parent_anim: false,
            parent_in_ext: false,
            inherited_render_role: None,
        });
    }
    while let Some(it) = prep_stack.pop() {
        if visited[it.idx] {
            continue;
        }
        visited[it.idx] = true;
        if roles[it.idx] == NodeRole::Static
            && let Some(inh) = it.inherited_render_role
        {
            roles[it.idx] = inh;
        }
        let next_inh = match roles[it.idx] {
            r @ (NodeRole::Glass
            | NodeRole::MirrorGlassL
            | NodeRole::MirrorGlassR
            | NodeRole::Indicator(_)) => Some(r),
            _ => it.inherited_render_role,
        };
        let node = &scene.nodes[it.idx];
        let world = mat4_mul_col(&it.parent_world, &node.local_matrix);
        let det_neg = it.parent_det_neg ^ node.local_det_negative;
        let anim = it.parent_anim || roles[it.idx].is_animated();
        let ext = it.parent_in_ext || roles[it.idx] == NodeRole::ExteriorInterior;
        rest_world[it.idx] = world;
        rest_det_neg[it.idx] = det_neg;
        has_anim_ancestor[it.idx] = anim;
        in_exterior_lod[it.idx] = ext;
        for &ch in node.children.iter().rev() {
            prep_stack.push(PrepItem {
                idx: ch,
                parent_world: world,
                parent_det_neg: det_neg,
                parent_anim: anim,
                parent_in_ext: ext,
                inherited_render_role: next_inh,
            });
        }
    }

    // Pack all primitives into one GPU StaticBufferId slab.
    let mut all_verts: Vec<Vertex3D> = Vec::new();
    let mut all_indices: Vec<u32> = Vec::new();
    let mut gpu_nodes: Vec<GpuCabinNode> = Vec::with_capacity(node_count);
    let mut cameras: Vec<CabinCameraPreset> = Vec::new();
    let mut has_glb_hood = false;
    let mut has_glb_wipers = false;
    let mut has_exterior_lod = false;
    let mut mirror_l_bounds: Option<([f32; 3], [f32; 3])> = None;
    let mut mirror_r_bounds: Option<([f32; 3], [f32; 3])> = None;
    let root_mat = manifest.root_matrix_col();

    for (idx, node) in scene.nodes.iter().enumerate() {
        let role = roles[idx];
        match role {
            NodeRole::Hood(_) => has_glb_hood = true,
            NodeRole::Wiper(_) => has_glb_wipers = true,
            _ => {}
        }
        let cam_world = mat4_mul_col(&root_mat, &rest_world[idx]);
        if let Some(preset) = extract_camera_preset(&node.name, &cam_world) {
            cameras.push(preset);
        }
        let mut batches = Vec::new();
        if let Some(mesh_idx) = node.mesh
            && let Some(mesh) = scene.meshes.get(mesh_idx)
        {
            let non_uniform = mat4_has_non_uniform_scale(&rest_world[idx]);
            let prebake = !has_anim_ancestor[idx] && (rest_det_neg[idx] || non_uniform);
            let normal_mat = if prebake {
                mat3_cofactor_from_col4(&rest_world[idx])
            } else {
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            };

            for prim in &mesh.primitives {
                if prim.vertices.is_empty() || prim.indices.len() < 3 {
                    continue;
                }
                let base_vertex = all_verts.len() as u32;

                // Automatic `TEXCOORD_1` normalization fallback for multi-wiper `Glass` meshes.
                let (u_min, u_span, v_min, v_span, synth_uv1) =
                    if role == NodeRole::Glass && !prim.has_uv1 {
                        let mut u0 = f32::INFINITY;
                        let mut u1 = f32::NEG_INFINITY;
                        let mut v0 = f32::INFINITY;
                        let mut v1 = f32::NEG_INFINITY;
                        for gv in &prim.vertices {
                            u0 = u0.min(gv.uv0[0]);
                            u1 = u1.max(gv.uv0[0]);
                            v0 = v0.min(gv.uv0[1]);
                            v1 = v1.max(gv.uv0[1]);
                        }
                        (u0, u1 - u0, v0, v1 - v0, true)
                    } else {
                        (0.0, 1.0, 0.0, 1.0, false)
                    };

                for gv in &prim.vertices {
                    let (pos, normal) = if prebake {
                        let p = transform_point_col4(&rest_world[idx], gv.pos);
                        let n = normalize3(transform_vec3_col3(&normal_mat, gv.normal));
                        (p, n)
                    } else {
                        (gv.pos, gv.normal)
                    };
                    if matches!(role, NodeRole::MirrorGlassL | NodeRole::MirrorGlassR) {
                        let rest_p = if prebake {
                            pos
                        } else {
                            transform_point_col4(&rest_world[idx], gv.pos)
                        };
                        let cab_p = transform_point_col4(&root_mat, rest_p);
                        let slot = if role == NodeRole::MirrorGlassL {
                            &mut mirror_l_bounds
                        } else {
                            &mut mirror_r_bounds
                        };
                        match slot {
                            Some((bmin, bmax)) => {
                                bmin[0] = bmin[0].min(cab_p[0]);
                                bmin[1] = bmin[1].min(cab_p[1]);
                                bmin[2] = bmin[2].min(cab_p[2]);
                                bmax[0] = bmax[0].max(cab_p[0]);
                                bmax[1] = bmax[1].max(cab_p[1]);
                                bmax[2] = bmax[2].max(cab_p[2]);
                            }
                            None => *slot = Some((cab_p, cab_p)),
                        }
                    }
                    let uv1 = if synth_uv1 {
                        let nu = if u_span > 1e-5 {
                            ((gv.uv0[0] - u_min) / u_span).clamp(0.0, 1.0)
                        } else {
                            gv.uv0[0].clamp(0.0, 1.0)
                        };
                        let nv = if v_span > 1e-5 && (v_min < -1e-4 || (v_min + v_span) > 1.0001) {
                            ((gv.uv0[1] - v_min) / v_span).clamp(0.0, 1.0)
                        } else {
                            gv.uv0[1].clamp(0.0, 1.0)
                        };
                        [nu, nv]
                    } else {
                        gv.uv1
                    };
                    let color = if matches!(
                        role,
                        NodeRole::MirrorGlassL | NodeRole::MirrorGlassR | NodeRole::Glass
                    ) {
                        gv.color
                    } else if let Some(mat) = prim.material.and_then(|mi| gpu_materials.get(mi)) {
                        bake_vertex_color_with_base_factor(gv.color, mat.base_color_factor)
                    } else {
                        gv.color
                    };
                    all_verts.push(Vertex3D {
                        pos,
                        normal,
                        color,
                        uv0: gv.uv0,
                        uv1,
                    });
                }

                let first_index = all_indices.len() as u32;
                let tri_count = prim.indices.len() / 3;
                let flip_winding = prebake && rest_det_neg[idx];
                all_indices.reserve(tri_count * 3);
                for tri in prim.indices.as_chunks::<3>().0 {
                    if flip_winding {
                        all_indices.push(base_vertex + tri[0]);
                        all_indices.push(base_vertex + tri[2]);
                        all_indices.push(base_vertex + tri[1]);
                    } else {
                        all_indices.push(base_vertex + tri[0]);
                        all_indices.push(base_vertex + tri[1]);
                        all_indices.push(base_vertex + tri[2]);
                    }
                }
                let index_count = (tri_count * 3) as u32;
                let is_translucent = role == NodeRole::Glass
                    || prim
                        .material
                        .and_then(|mi| gpu_materials.get(mi))
                        .is_some_and(|m| {
                            matches!(m.alpha_mode, GltfAlphaMode::Blend)
                                && !matches!(role, NodeRole::MirrorGlassL | NodeRole::MirrorGlassR)
                        });
                batches.push(GpuCabinBatch {
                    first_index,
                    index_count,
                    material_idx: prim.material,
                    prebaked_world: prebake,
                    is_translucent,
                    node_role: role,
                });
            }
        }
        if in_exterior_lod[idx] && !batches.is_empty() {
            has_exterior_lod = true;
        }
        gpu_nodes.push(GpuCabinNode {
            role,
            local_matrix: node.local_matrix,
            local_det_negative: node.local_det_negative,
            children: node.children.clone(),
            batches,
        });
    }

    cameras.sort_by(|a, b| {
        camera_preset_sort_key(&a.name)
            .cmp(&camera_preset_sort_key(&b.name))
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
    });

    let static_buffer = if !all_verts.is_empty() && !all_indices.is_empty() {
        match engine.upload_static_buffer(&all_verts, &all_indices) {
            Ok(sb) => Some(sb),
            Err(err) => {
                for tex in owned_textures {
                    engine.destroy_texture(tex);
                }
                return Err(format!("cabin static buffer upload failed: {err}"));
            }
        }
    } else {
        None
    };

    Ok(LoadedCabin3d {
        vehicle_id,
        cabin_model_override,
        cabin_ini_override,
        prefix,
        cache_key,
        base_dir: dir.to_owned(),
        manifest,
        static_buffer,
        owned_textures,
        white_tex,
        materials: gpu_materials,
        nodes: gpu_nodes,
        roots: scene.roots.clone(),
        cameras,
        has_glb_hood,
        has_glb_wipers,
        has_exterior_lod,
        mirror_l_bounds,
        mirror_r_bounds,
        tracked_files,
        ini_path,
        ini_existed,
    })
}

fn ini_f32(ini: &IniDocument, section: &str, key: &str) -> Option<f32> {
    ini.get_utf8(section, key)?
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
}

fn ini_bool(ini: &IniDocument, section: &str, key: &str) -> Option<bool> {
    match ini
        .get_utf8(section, key)?
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn ini_vec3(ini: &IniDocument, section: &str, key: &str) -> Option<[f32; 3]> {
    let raw = ini.get_utf8(section, key)?;
    let mut vals = [0.0f32; 3];
    let mut count = 0usize;
    for part in raw.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if count >= 3 {
            return None;
        }
        let v = p.parse::<f32>().ok()?;
        if !v.is_finite() {
            return None;
        }
        vals[count] = v;
        count += 1;
    }
    if count == 3 { Some(vals) } else { None }
}

fn parse_gauge_section(ini: &IniDocument, section: &str, out: &mut PivotSweepSpec) {
    if let Some(ax) = ini
        .get_utf8(section, "axis")
        .and_then(|s| CabinAxis::parse(&s))
    {
        out.axis = ax;
    }
    if let Some(v) = ini_f32(ini, section, "zero_deg") {
        out.zero_deg = v;
    }
    if let Some(v) = ini_f32(ini, section, "sweep_deg") {
        out.sweep_deg = v;
    }
}

/// Extracts a [`CabinCameraPreset`] from a `Cam_<Name>` node's world column-major matrix
/// (in OpenKOR Z-up space, where local `+Y` is the camera forward direction).
fn extract_camera_preset(node_name: &str, world_col: &[f32; 16]) -> Option<CabinCameraPreset> {
    let trimmed = node_name.trim();
    if trimmed.len() <= 4 || !trimmed[..4].eq_ignore_ascii_case("cam_") {
        return None;
    }
    let name = trimmed[4..].trim();
    if name.is_empty() {
        return None;
    }
    let pos = [world_col[12], world_col[13], world_col[14]];
    if !pos.iter().all(|v| v.is_finite()) {
        return None;
    }
    let fwd = normalize3([world_col[4], world_col[5], world_col[6]]);
    let pitch_rad = fwd[2].clamp(-1.0, 1.0).asin();
    let yaw_rad = if fwd[0] * fwd[0] + fwd[1] * fwd[1] > 1e-8 {
        (-fwd[0]).atan2(fwd[1])
    } else {
        0.0
    };
    Some(CabinCameraPreset {
        name: name.to_owned(),
        position: pos,
        yaw_rad,
        pitch_rad,
    })
}

fn camera_preset_sort_key(name: &str) -> u8 {
    match name.trim().to_ascii_lowercase().as_str() {
        "driver" => 0,
        "leanoutl" | "lean_out_l" | "leanleft" => 1,
        "leanoutr" | "lean_out_r" | "leanright" => 2,
        "dash" | "dashboard" | "gauges" => 3,
        "passenger" => 4,
        "sleeper" | "bunk" => 5,
        _ => 10,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_parses_schema_v1_and_rejects_bad_version_or_traversal() {
        let ini = r#"
[CABIN]
schema_version = 1
model = zil_custom.glb
scale = 1.05
offset = 0.0, 0.1, -0.05

[CAMERA]
max_yaw_deg = 180.0
max_pitch_up_deg = 60.0
max_pitch_down_deg = 70.0
eye_offset = 0.0, 0.02, 0.04

[LIGHTING]
backlight_gain = 1.8
backlight_day_gain = 0.1
backlight_color = 0.9, 1.0, 0.7
interior_light = true
interior_light_pos = 0.0, 0.3, 0.15
interior_light_range = 3.0
interior_light_intensity = 0.45

[HOOD]
mode = retail_b3d

[WIPERS]
mode = glb
axis = y
zero_deg = 5.0
sweep_deg = -110.0

[WIPER.2]
axis = -y
zero_deg = -3.0
sweep_deg = 105.0

[WHEEL]
axis = z
scale = 1.5

[GAUGE.SPEED]
axis = y
zero_deg = 10.0
sweep_deg = -260.0

[PAINT]
mode = tint
material = CabBody
"#;
        let m = Cabin3dManifest::parse_ini(ini).expect("valid cabin.ini");
        assert_eq!(m.model_file, "zil_custom.glb");
        assert!((m.scale - 1.05).abs() < 1e-5);
        assert_eq!(m.offset, [0.0, 0.1, -0.05]);
        assert_eq!(m.max_yaw_deg, 180.0);
        assert_eq!(m.hood_mode, Some(CabinPartMode::RetailB3d));
        assert_eq!(m.wipers_mode, Some(CabinPartMode::Glb));
        assert_eq!(m.wipers[0].axis, CabinAxis::Y);
        assert_eq!(m.wipers[2].axis, CabinAxis::NegY);
        assert_eq!(m.wipers[2].sweep_deg, 105.0);
        assert_eq!(m.wheel_axis, CabinAxis::Z);
        assert!((m.wheel_scale - 1.5).abs() < 1e-5);
        assert_eq!(m.paint_mode, CabinPaintMode::Tint);
        assert_eq!(m.paint_material, "CabBody");
        assert!(m.interior_light);

        assert!(Cabin3dManifest::parse_ini("[CABIN]\nschema_version = 2\n").is_err());
        assert!(Cabin3dManifest::parse_ini("[CABIN]\nmodel = ../evil.glb\n").is_err());
    }

    #[test]
    fn wiper_sweep_normalization_and_conditions_match_spec() {
        assert_eq!(normalize_wiper_sweep(0.0), 0.0);
        assert!((normalize_wiper_sweep(-RETAIL_WIPER_SWEEP_RAD) - 1.0).abs() < 1e-6);
        assert!((normalize_wiper_sweep(-RETAIL_WIPER_SWEEP_RAD * 0.5) - 0.5).abs() < 1e-5);
        assert_eq!(normalize_wiper_sweep(f32::NAN), 0.0);

        assert_eq!(
            CabinCondition::parse("handbrake"),
            Some(CabinCondition::Handbrake)
        );
        assert_eq!(
            CabinCondition::parse("gear:r"),
            Some(CabinCondition::Gear(CabinGear::Reverse))
        );
        assert_eq!(
            CabinCondition::parse("gear_3"),
            Some(CabinCondition::Gear(CabinGear::Forward(3)))
        );
        assert_eq!(
            NodeRole::classify("Prop_radar_installed"),
            NodeRole::Prop(CabinCondition::RadarInstalled)
        );
        assert_eq!(
            NodeRole::classify("Indicator_handbrake"),
            NodeRole::Indicator(CabinCondition::Handbrake)
        );
        assert_eq!(NodeRole::classify("Wiper2"), NodeRole::Wiper(2));
        assert_eq!(NodeRole::classify("MirrorGlassL"), NodeRole::MirrorGlassL);
    }

    #[test]
    fn swizzle_gltf_metallic_roughness_maps_gb_to_rg() {
        let src = [10u8, 200, 100, 255, 0, 50, 255, 255];
        let dst = swizzle_gltf_metallic_roughness(&src, 0.5, 0.5);
        assert_eq!(dst, [100, 50, 0, 255, 25, 128, 0, 255]);
    }

    #[test]
    fn bake_vertex_color_multiplies_linear_base_color_factor() {
        // White vertex color * red linear baseColorFactor -> crisp sRGB red (not white!).
        let red = bake_vertex_color_with_base_factor([255, 255, 255, 255], [0.62, 0.07, 0.05, 1.0]);
        assert!(red[0] > 190 && red[1] < 90 && red[2] < 80 && red[3] == 255);
        // Dark AO vertex color * dark charcoal baseColorFactor stays dark.
        let dark =
            bake_vertex_color_with_base_factor([200, 200, 200, 255], [0.08, 0.08, 0.08, 1.0]);
        assert!(dark[0] < 80 && dark[1] < 80 && dark[2] < 80);
    }

    #[test]
    fn vehicle_space_manifest_controls_and_camera_extraction() {
        let ini = r#"
[CABIN]
schema_version = 1
space = vehicle
offset = 0.0, 0.05, -0.02

[GAUGE.TEMP]
axis = y
zero_deg = -110.0
sweep_deg = 220.0

[GAUGE.OIL]
axis = -y
zero_deg = 45.0
sweep_deg = -90.0

[GAUGE.AIR]
axis = y
zero_deg = -90.0
sweep_deg = 180.0

[PEDAL.GAS]
axis = x
zero_deg = 0.0
sweep_deg = -22.0

[PEDAL.BRAKE]
axis = x
zero_deg = 0.0
sweep_deg = -16.0

[PEDAL.CLUTCH]
axis = x
zero_deg = 0.0
sweep_deg = -24.0

[SHIFTER]
axis = x
zero_deg = -10.0
sweep_deg = 20.0

[HANDBRAKE]
axis = x
zero_deg = 0.0
sweep_deg = 35.0

[STALK.TURN]
axis = y
zero_deg = 0.0
sweep_deg = 15.0

[STALK.WIPER]
axis = x
zero_deg = 0.0
sweep_deg = 20.0
"#;
        let m = Cabin3dManifest::parse_ini(ini).expect("valid vehicle cabin.ini");
        assert_eq!(m.space, CabinSpace::Vehicle);
        assert_eq!(m.gauge_temp.sweep_deg, 220.0);
        assert_eq!(m.gauge_oil.axis, CabinAxis::NegY);
        assert_eq!(m.gauge_air.zero_deg, -90.0);
        assert_eq!(m.pedal_gas.sweep_deg, -22.0);
        assert_eq!(m.pedal_brake.sweep_deg, -16.0);
        assert_eq!(m.pedal_clutch.sweep_deg, -24.0);
        assert_eq!(m.shifter.sweep_deg, 20.0);
        assert_eq!(m.handbrake_lever.sweep_deg, 35.0);
        assert_eq!(m.stalk_turn.sweep_deg, 15.0);
        assert_eq!(m.stalk_wiper.sweep_deg, 20.0);

        let origin = [-0.55, 0.35, 2.25];
        let cab_root = m.cab_pass_root_matrix_col(origin);
        assert!((cab_root[12] - 0.55).abs() < 1e-5);
        assert!((cab_root[13] - (-0.30)).abs() < 1e-5);
        assert!((cab_root[14] - (-2.27)).abs() < 1e-5);
        let veh_root = m.vehicle_local_root_matrix_col(origin);
        assert!((veh_root[12] - 0.0).abs() < 1e-5);
        assert!((veh_root[13] - 0.05).abs() < 1e-5);
        assert!((veh_root[14] - (-0.02)).abs() < 1e-5);

        assert_eq!(NodeRole::classify("Temp"), NodeRole::GaugeTemp);
        assert_eq!(NodeRole::classify("NeedleOil"), NodeRole::GaugeOil);
        assert_eq!(NodeRole::classify("Air"), NodeRole::GaugeAir);
        assert_eq!(NodeRole::classify("Pedal_Gas"), NodeRole::PedalGas);
        assert_eq!(NodeRole::classify("Pedal_Brake"), NodeRole::PedalBrake);
        assert_eq!(NodeRole::classify("Pedal_Clutch"), NodeRole::PedalClutch);
        assert_eq!(NodeRole::classify("Shifter"), NodeRole::Shifter);
        assert_eq!(NodeRole::classify("Handbrake"), NodeRole::HandbrakeLever);
        assert_eq!(NodeRole::classify("Stalk_Turn"), NodeRole::StalkTurn);
        assert_eq!(NodeRole::classify("Stalk_Wiper"), NodeRole::StalkWiper);
        assert_eq!(
            NodeRole::classify("ExteriorInterior"),
            NodeRole::ExteriorInterior
        );
        assert_eq!(
            NodeRole::classify("LOD1_Interior_Seats"),
            NodeRole::ExteriorInterior
        );
        assert_eq!(
            NodeRole::classify("Indicator_turn_left"),
            NodeRole::Indicator(CabinCondition::TurnLeft)
        );
        assert_eq!(
            NodeRole::classify("Indicator_hazard"),
            NodeRole::Indicator(CabinCondition::Hazard)
        );
        assert_eq!(
            NodeRole::classify("Indicator_wipers_active"),
            NodeRole::Indicator(CabinCondition::WipersActive)
        );

        // Camera extraction: rotated +90 deg CCW around Z (looking left) and -10 deg pitch down.
        let yaw = 90.0_f32.to_radians();
        let pitch = (-10.0_f32).to_radians();
        let rz = CabinAxis::Z.rotation_col(yaw);
        let rx = CabinAxis::X.rotation_col(pitch);
        let mut cam_m = mat4_mul_col(&rz, &rx);
        cam_m[12] = -0.95;
        cam_m[13] = 0.20;
        cam_m[14] = 2.28;
        let preset = extract_camera_preset("Cam_LeanOutL", &cam_m).expect("camera preset");
        assert_eq!(preset.name, "LeanOutL");
        assert_eq!(preset.position, [-0.95, 0.20, 2.28]);
        assert!((preset.yaw_rad - yaw).abs() < 1e-5);
        assert!((preset.pitch_rad - pitch).abs() < 1e-5);
        assert!(extract_camera_preset("Camera", &cam_m).is_none());

        assert!(camera_preset_sort_key("Driver") < camera_preset_sort_key("LeanOutL"));
        assert!(camera_preset_sort_key("LeanOutL") < camera_preset_sort_key("Dash"));
        assert!(camera_preset_sort_key("Dash") < camera_preset_sort_key("Sleeper"));
        assert!(camera_preset_sort_key("Sleeper") < camera_preset_sort_key("CustomRoof"));
    }
}
