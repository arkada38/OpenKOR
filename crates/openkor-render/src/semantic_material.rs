//! Semantic surface classification (`SurfaceClass`, `SurfaceFlags`, `SemanticMaterial`)
//! and optional `materials.ini` overrides loaded via `openkor-formats::ini` over `Vfs`.

use std::collections::BTreeMap;

use openkor_formats::ini::IniDocument;
use openkor_formats::scene_res::MaterialSpec;
use openkor_vfs::Vfs;

use crate::formats_upload::TextureAlphaKind;

/// High-level surface category inferred from retail material metadata or `materials.ini`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SurfaceClass {
    #[default]
    Default = 0,
    Asphalt = 1,
    Dirt = 2,
    Terrain = 3,
    CarPaint = 4,
    Chrome = 5,
    Glass = 6,
    Water = 7,
    Foliage = 8,
    Emissive = 9,
    Decal = 10,
    CabInterior = 11,
}

impl SurfaceClass {
    /// Parses a case-insensitive class identifier from `materials.ini`.
    #[must_use]
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" => Some(Self::Default),
            "asphalt" | "road" => Some(Self::Asphalt),
            "dirt" | "gravel" | "sand" => Some(Self::Dirt),
            "terrain" | "ground" => Some(Self::Terrain),
            "car_paint" | "carpaint" | "paint" => Some(Self::CarPaint),
            "chrome" | "metal" => Some(Self::Chrome),
            "glass" => Some(Self::Glass),
            "water" => Some(Self::Water),
            "foliage" | "vegetation" => Some(Self::Foliage),
            "emissive" | "lamp" => Some(Self::Emissive),
            "decal" => Some(Self::Decal),
            "cab_interior" | "cabinterior" | "interior" => Some(Self::CabInterior),
            _ => None,
        }
    }

    /// Returns default `(roughness, metallic, clearcoat, emissive_gain)` for this class.
    ///
    /// `CarPaint` intentionally defaults to a grounded matte/satin response (`roughness = 0.55`,
    /// `clearcoat = 0.0`) preserving the 2001 atmosphere; glossy clearcoat is opt-in via
    /// `materials.ini`.
    #[inline]
    #[must_use]
    pub const fn default_pbr(self) -> (f32, f32, f32, f32) {
        match self {
            Self::Default => (0.78, 0.0, 0.0, 0.0),
            Self::Asphalt => (0.82, 0.0, 0.0, 0.0),
            Self::Dirt => (0.92, 0.0, 0.0, 0.0),
            Self::Terrain => (0.90, 0.0, 0.0, 0.0),
            Self::CarPaint => (0.55, 0.05, 0.0, 0.0),
            Self::Chrome => (0.20, 0.90, 0.0, 0.0),
            Self::Glass => (0.12, 0.0, 0.0, 0.0),
            Self::Water => (0.10, 0.0, 0.0, 0.0),
            Self::Foliage => (0.80, 0.0, 0.0, 0.0),
            Self::Emissive => (0.40, 0.0, 0.0, 1.5),
            Self::Decal => (0.85, 0.0, 0.0, 0.0),
            Self::CabInterior => (0.72, 0.0, 0.0, 0.0),
        }
    }
}

/// Bitmask constants describing per-material rendering semantics packed into `u32` for WGSL.
pub struct SurfaceFlags;

impl SurfaceFlags {
    pub const NONE: u32 = 0;
    /// Binary cutout surface (`OpaqueCutout` foliage/fences/wires) eligible for MSAA A2C.
    pub const ALPHA_TO_COVERAGE: u32 = 1 << 0;
    /// Coplanar surface decal (skidmarks, vehicle/tree shadows, wall decals) receiving Z-bias.
    pub const IS_DECAL: u32 = 1 << 1;
    pub const DOUBLE_SIDED: u32 = 1 << 2;
    pub const CASTS_SHADOW: u32 = 1 << 3;
    pub const RECEIVES_SHADOW: u32 = 1 << 4;
    pub const WET_SURFACE: u32 = 1 << 5;
    pub const REFLECTIVE: u32 = 1 << 6;
    pub const EMISSIVE: u32 = 1 << 7;
    pub const REFRACTIVE_GLASS: u32 = 1 << 8;
    /// Foliage/vegetation surface receiving soft wrap diffuse lighting in modern modes.
    pub const IS_FOLIAGE: u32 = 1 << 9;
    /// Sky-dome / celestial / horizon-dome surface isolated from world clustered lights.
    pub const IS_SKY: u32 = 1 << 10;
    /// Water surface (rivers, lakes, sea) receiving directional CSM shadow attenuation.
    pub const IS_WATER: u32 = 1 << 11;
    /// Legacy sRGB-authored soft translucent FX sprite (`mvapor`, `msmoke`, `dust`, `mat_l_noise*`):
    /// squares perceptual sRGB alpha (`a * a`) before linear HDR blending so faint edges stay
    /// soft instead of brightening 2x-6x after linear-to-sRGB resolve.
    pub const SRGB_ALPHA_BLEND: u32 = 1 << 12;
}

/// Resolved presentation/material semantics attached to a cluster material slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemanticMaterial {
    pub class: SurfaceClass,
    pub flags: u32,
    pub roughness: f32,
    pub metallic: f32,
    pub clearcoat: f32,
    pub emissive_gain: f32,
}

impl Default for SemanticMaterial {
    fn default() -> Self {
        Self::from_class(
            SurfaceClass::Default,
            SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW,
        )
    }
}

impl SemanticMaterial {
    #[inline]
    #[must_use]
    pub const fn from_class(class: SurfaceClass, flags: u32) -> Self {
        let (roughness, metallic, clearcoat, emissive_gain) = class.default_pbr();
        Self {
            class,
            flags,
            roughness,
            metallic,
            clearcoat,
            emissive_gain,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_decal(&self) -> bool {
        (self.flags & SurfaceFlags::IS_DECAL) != 0
    }

    #[inline]
    #[must_use]
    pub const fn wants_alpha_to_coverage(&self) -> bool {
        (self.flags & SurfaceFlags::ALPHA_TO_COVERAGE) != 0
    }
}

/// One parsed `[material]` or `[prefix*]` override rule from `materials.ini`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MaterialOverrideRule {
    pub class: Option<SurfaceClass>,
    pub roughness: Option<f32>,
    pub metallic: Option<f32>,
    pub clearcoat: Option<f32>,
    pub emissive_gain: Option<f32>,
    pub flags_set: u32,
    pub flags_clear: u32,
}

impl MaterialOverrideRule {
    /// Merges a higher-priority override rule onto `self` (used when stacking multiple `materials.ini`
    /// layers bottom-to-top). When `higher` replaces `class`, lower-layer scalar overrides and
    /// conflicting class-implied `flags_clear` bits are reset before applying `higher`'s own fields.
    pub fn merge_from(&mut self, higher: &Self) {
        if let Some(cls) = higher.class {
            self.class = Some(cls);
            self.roughness = None;
            self.metallic = None;
            self.clearcoat = None;
            self.emissive_gain = None;
            let class_implied = match cls {
                SurfaceClass::Decal => SurfaceFlags::IS_DECAL,
                SurfaceClass::Emissive => SurfaceFlags::EMISSIVE,
                SurfaceClass::Foliage => SurfaceFlags::IS_FOLIAGE,
                SurfaceClass::Water => SurfaceFlags::IS_WATER,
                _ => SurfaceFlags::NONE,
            };
            self.flags_clear &= !class_implied;
        }
        if higher.roughness.is_some() {
            self.roughness = higher.roughness;
        }
        if higher.metallic.is_some() {
            self.metallic = higher.metallic;
        }
        if higher.clearcoat.is_some() {
            self.clearcoat = higher.clearcoat;
        }
        if higher.emissive_gain.is_some() {
            self.emissive_gain = higher.emissive_gain;
        }
        self.flags_clear = (self.flags_clear & !higher.flags_set) | higher.flags_clear;
        self.flags_set = (self.flags_set & !higher.flags_clear) | higher.flags_set;
    }

    fn apply_to(&self, mat: &mut SemanticMaterial) {
        if let Some(cls) = self.class {
            mat.class = cls;
            let (r, m, c, e) = cls.default_pbr();
            mat.roughness = r;
            mat.metallic = m;
            mat.clearcoat = c;
            mat.emissive_gain = e;
            if cls == SurfaceClass::Decal {
                mat.flags |= SurfaceFlags::IS_DECAL;
            }
            if cls == SurfaceClass::Emissive {
                mat.flags |= SurfaceFlags::EMISSIVE;
            }
            if cls == SurfaceClass::Foliage {
                mat.flags |= SurfaceFlags::IS_FOLIAGE;
            }
            if cls == SurfaceClass::Water {
                mat.flags |= SurfaceFlags::IS_WATER;
            }
        }
        if let Some(r) = self.roughness {
            mat.roughness = r;
        }
        if let Some(m) = self.metallic {
            mat.metallic = m;
        }
        if let Some(c) = self.clearcoat {
            mat.clearcoat = c;
        }
        if let Some(e) = self.emissive_gain {
            mat.emissive_gain = e;
        }
        mat.flags = (mat.flags & !self.flags_clear) | self.flags_set;
    }
}

/// Deterministic `BTreeMap`-backed `materials.ini` override table.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MaterialOverrides {
    /// Lowercased exact material name -> rule.
    pub exact: BTreeMap<String, MaterialOverrideRule>,
    /// Lowercased prefix (stripped of trailing `*`) -> rule.
    pub prefixes: BTreeMap<String, MaterialOverrideRule>,
}

impl MaterialOverrides {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.exact.is_empty() && self.prefixes.is_empty()
    }

    /// Total number of exact and prefix override rules currently loaded.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.exact.len() + self.prefixes.len()
    }

    /// Merges all rules from a higher-priority [`MaterialOverrides`] table onto `self`.
    pub fn merge_from(&mut self, higher: &Self) {
        for (name, rule) in &higher.exact {
            self.exact
                .entry(name.clone())
                .and_modify(|existing| existing.merge_from(rule))
                .or_insert_with(|| rule.clone());
        }
        for (prefix, rule) in &higher.prefixes {
            self.prefixes
                .entry(prefix.clone())
                .and_modify(|existing| existing.merge_from(rule))
                .or_insert_with(|| rule.clone());
        }
    }

    /// Loads and deterministically merges `materials.ini` across all stacked `vfs` layers in
    /// bottom-to-top precedence order (`base` -> lowest `--mod-dir` -> highest `--mod-dir`).
    /// Returns an empty table when absent from all layers or on VFS error.
    #[must_use]
    pub fn load_from_vfs(vfs: &dyn Vfs, path: &str) -> Self {
        let layers = match vfs.read_all_layers(path) {
            Ok(layers) => layers,
            Err(err) => {
                log::warn!("materials.ini read_all_layers({path}) failed: {err}");
                return Self::default();
            }
        };
        let mut merged = Self::default();
        for bytes in layers {
            let parsed = Self::parse_ini(&bytes);
            merged.merge_from(&parsed);
        }
        merged
    }

    /// Parses raw `materials.ini` bytes safely; malformed entries warn and fall back cleanly.
    #[must_use]
    pub fn parse_ini(bytes: &[u8]) -> Self {
        let doc = IniDocument::parse(bytes);
        Self::from_ini_doc(&doc)
    }

    #[must_use]
    pub fn from_ini_doc(doc: &IniDocument) -> Self {
        let mut out = Self::default();
        for sec_bytes in doc.section_names() {
            let sec_raw = String::from_utf8_lossy(sec_bytes);
            let sec_trimmed = sec_raw.trim();
            if sec_trimmed.is_empty() {
                continue;
            }
            let mut rule = MaterialOverrideRule::default();
            let mut any_valid = false;
            for key_bytes in doc.section_keys(sec_bytes) {
                let key = String::from_utf8_lossy(key_bytes)
                    .trim()
                    .to_ascii_lowercase();
                let Some(val_bytes) = doc.get_bytes(sec_bytes, key_bytes) else {
                    continue;
                };
                let val_str = String::from_utf8_lossy(val_bytes);
                let val = val_str.trim();
                match key.as_str() {
                    "class" => {
                        if let Some(cls) = SurfaceClass::parse_str(val) {
                            rule.class = Some(cls);
                            any_valid = true;
                        } else {
                            log::warn!("materials.ini [{sec_trimmed}]: unknown class '{val}'");
                        }
                    }
                    "roughness" => {
                        if let Some(v) = parse_clamped_f32(val, 0.0, 1.0) {
                            rule.roughness = Some(v);
                            any_valid = true;
                        } else {
                            log::warn!("materials.ini [{sec_trimmed}]: invalid roughness '{val}'");
                        }
                    }
                    "metallic" => {
                        if let Some(v) = parse_clamped_f32(val, 0.0, 1.0) {
                            rule.metallic = Some(v);
                            any_valid = true;
                        } else {
                            log::warn!("materials.ini [{sec_trimmed}]: invalid metallic '{val}'");
                        }
                    }
                    "clearcoat" => {
                        if let Some(v) = parse_clamped_f32(val, 0.0, 1.0) {
                            rule.clearcoat = Some(v);
                            any_valid = true;
                        } else {
                            log::warn!("materials.ini [{sec_trimmed}]: invalid clearcoat '{val}'");
                        }
                    }
                    "emissive_gain" => {
                        if let Some(v) = parse_clamped_f32(val, 0.0, 16.0) {
                            rule.emissive_gain = Some(v);
                            any_valid = true;
                        } else {
                            log::warn!(
                                "materials.ini [{sec_trimmed}]: invalid emissive_gain '{val}'"
                            );
                        }
                    }
                    "is_decal" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::IS_DECAL,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "alpha_to_coverage" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::ALPHA_TO_COVERAGE,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "double_sided" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::DOUBLE_SIDED,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "casts_shadow" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::CASTS_SHADOW,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "receives_shadow" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::RECEIVES_SHADOW,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "wet_surface" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::WET_SURFACE,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "reflective" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::REFLECTIVE,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "emissive" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::EMISSIVE,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "refractive_glass" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::REFRACTIVE_GLASS,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "is_foliage" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::IS_FOLIAGE,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "is_sky" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::IS_SKY,
                        &mut rule,
                        &mut any_valid,
                    ),
                    "is_water" => apply_flag_key(
                        sec_trimmed,
                        &key,
                        val,
                        SurfaceFlags::IS_WATER,
                        &mut rule,
                        &mut any_valid,
                    ),
                    _ => {
                        log::warn!("materials.ini [{sec_trimmed}]: unknown key '{key}'");
                    }
                }
            }
            if !any_valid {
                continue;
            }
            let lower = sec_trimmed.to_ascii_lowercase();
            if let Some(prefix) = lower.strip_suffix('*') {
                if !prefix.is_empty() {
                    out.prefixes.insert(prefix.to_string(), rule);
                }
            } else {
                out.exact.insert(lower, rule);
            }
        }
        out
    }

    /// Applies matching prefix rules (in deterministic `BTreeMap` order, shorter prefix to longer)
    /// followed by exact material-name rule (if any).
    pub fn apply(&self, material_name: &str, mat: &mut SemanticMaterial) {
        if self.is_empty() {
            return;
        }
        let lower = material_name.trim().to_ascii_lowercase();
        let mut matched_prefixes: Vec<(&str, &MaterialOverrideRule)> = self
            .prefixes
            .iter()
            .filter(|(prefix, _)| lower.starts_with(prefix.as_str()))
            .map(|(p, r)| (p.as_str(), r))
            .collect();
        // Shorter prefix first, longer (more specific) prefix overrides; ties stay BTreeMap-ordered.
        matched_prefixes.sort_by_key(|(p, _)| p.len());
        for (_, rule) in matched_prefixes {
            rule.apply_to(mat);
        }
        if let Some(rule) = self.exact.get(&lower) {
            rule.apply_to(mat);
        }
    }
}

fn parse_clamped_f32(s: &str, lo: f32, hi: f32) -> Option<f32> {
    let v: f32 = s.parse().ok()?;
    v.is_finite().then(|| v.clamp(lo, hi))
}

fn parse_bool_flag(s: &str) -> Option<bool> {
    match s.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn apply_flag_key(
    sec: &str,
    key: &str,
    val: &str,
    bit: u32,
    rule: &mut MaterialOverrideRule,
    any_valid: &mut bool,
) {
    if let Some(b) = parse_bool_flag(val) {
        if b {
            rule.flags_set |= bit;
            rule.flags_clear &= !bit;
        } else {
            rule.flags_clear |= bit;
            rule.flags_set &= !bit;
        }
        *any_valid = true;
    } else {
        log::warn!("materials.ini [{sec}]: invalid boolean for '{key}': '{val}'");
    }
}

/// Checks whether a lowercased material/texture name matches a retail decal/shadow pattern.
#[must_use]
pub fn is_retail_decal_name(name_lower: &str) -> bool {
    name_lower == "trace0"
        || name_lower == "trace1"
        || name_lower == "effect_shadow"
        || name_lower == "bshadow"
        || name_lower.starts_with("shadtree")
        || name_lower.starts_with("mat_l_noise")
        || name_lower.starts_with("stos_")
        || name_lower.starts_with("fx_beam")
        || name_lower.starts_with("skid")
        || name_lower.ends_with("_sh")
        || name_lower.contains("decal")
        || name_lower.contains("_shadow")
}

fn tex_stem_lower(tex_name: Option<&str>) -> String {
    let Some(raw) = tex_name else {
        return String::new();
    };
    let file = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let stem = file.split('.').next().unwrap_or(file);
    stem.to_ascii_lowercase()
}

/// Classifies a retail cluster material deterministically from its name, optional texture filename,
/// [`MaterialSpec`], probed [`TextureAlphaKind`], and optional `materials.ini` [`MaterialOverrides`].
#[must_use]
pub(crate) fn classify_retail_material(
    name: &str,
    tex_name: Option<&str>,
    spec: &MaterialSpec,
    alpha_kind: Option<TextureAlphaKind>,
    overrides: &MaterialOverrides,
) -> SemanticMaterial {
    let n = name.trim().to_ascii_lowercase();
    let t = tex_stem_lower(tex_name);
    let has_any = |needles: &[&str]| needles.iter().any(|k| n.contains(k) || t.contains(k));

    let mut mat = if is_retail_decal_name(&n) || is_retail_decal_name(&t) {
        SemanticMaterial::from_class(
            SurfaceClass::Decal,
            SurfaceFlags::IS_DECAL | SurfaceFlags::RECEIVES_SHADOW,
        )
    } else if has_any(&["water", "river", "sea", "lake", "wf_", "refl_water"]) {
        SemanticMaterial::from_class(
            SurfaceClass::Water,
            SurfaceFlags::REFLECTIVE
                | SurfaceFlags::WET_SURFACE
                | SurfaceFlags::RECEIVES_SHADOW
                | SurfaceFlags::IS_WATER,
        )
    } else if has_any(&["glass", "windshield", "window", "steklo"]) {
        let mut flags = SurfaceFlags::REFRACTIVE_GLASS
            | SurfaceFlags::REFLECTIVE
            | SurfaceFlags::RECEIVES_SHADOW;
        // Opaque building window facades (`MaterialSpec::alpha <= 0.01`, non-translucent texture)
        // cast shadows while translucent glass receives shadows without casting solid ones.
        if alpha_kind != Some(TextureAlphaKind::SoftTranslucent) && spec.alpha <= 0.01 {
            flags |= SurfaceFlags::CASTS_SHADOW;
        }
        SemanticMaterial::from_class(SurfaceClass::Glass, flags)
    } else if has_any(&[
        "tree",
        "kust",
        "leaf",
        "bush",
        "vetk",
        "mat_forest",
        "for22",
        "krona",
        "derev",
        "branch",
    ]) || matches!(n.as_str(), "aa2" | "aa3")
        || matches!(t.as_str(), "aa2" | "aa3")
    {
        let mut flags = SurfaceFlags::CASTS_SHADOW
            | SurfaceFlags::RECEIVES_SHADOW
            | SurfaceFlags::DOUBLE_SIDED
            | SurfaceFlags::IS_FOLIAGE;
        if alpha_kind == Some(TextureAlphaKind::OpaqueCutout) {
            flags |= SurfaceFlags::ALPHA_TO_COVERAGE;
        }
        SemanticMaterial::from_class(SurfaceClass::Foliage, flags)
    } else if has_any(&[
        "lamp",
        "glow",
        "flare",
        "glare",
        "fara",
        "headlight",
        "sizelight",
        "copglow",
        "neon",
        "fire",
        "spark",
        "svet",
        "stop_l",
        "mat_l_",
        "mat_lg_",
    ]) || (spec.flags & 0x2_0000) != 0
    {
        SemanticMaterial::from_class(SurfaceClass::Emissive, SurfaceFlags::EMISSIVE)
    } else if has_any(&[
        "mat_road",
        "mat_refl_road",
        "asphalt",
        "asfalt",
        "road",
        "highway",
    ]) {
        // Deviation DEV-037: all retail asphalt surfaces opt into `WET_SURFACE` so weather-driven
        // wetness, procedural puddles, and GGX wet-road streaks work across all highways (inert at
        // `wetness == 0.0` or vertical normals `N.z <= 0.75`).
        let mut flags =
            SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW | SurfaceFlags::WET_SURFACE;
        if spec.reflect > 0.0 || (spec.flags & 0x2000) != 0 {
            flags |= SurfaceFlags::REFLECTIVE;
        }
        SemanticMaterial::from_class(SurfaceClass::Asphalt, flags)
    } else if has_any(&["dirt", "gravel", "sand", "mud", "grunt", "pesok", "snow"]) {
        SemanticMaterial::from_class(
            SurfaceClass::Dirt,
            SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW,
        )
    } else if has_any(&["chrome", "hrom", "bumper", "metal", "steel", "rim"]) {
        SemanticMaterial::from_class(
            SurfaceClass::Chrome,
            SurfaceFlags::REFLECTIVE | SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW,
        )
    } else if has_any(&["salon", "panel", "dash", "pribor", "rul", "interior"]) {
        SemanticMaterial::from_class(SurfaceClass::CabInterior, SurfaceFlags::RECEIVES_SHADOW)
    } else if has_any(&[
        "car", "truck", "cab", "kuzov", "paint", "kamaz", "zil", "volvo", "scania", "merced",
        "daf", "renault", "freight", "peter", "kenw", "storm", "gazel", "bmw", "lada", "trailer",
        "fura",
    ]) {
        let mut flags = SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW;
        if spec.reflect > 0.0 {
            flags |= SurfaceFlags::REFLECTIVE;
        }
        SemanticMaterial::from_class(SurfaceClass::CarPaint, flags)
    } else if has_any(&[
        "terr", "ter0", "ter1", "grass", "ground", "field", "rock", "cliff", "hill", "mountain",
        "zeml", "trava",
    ]) {
        SemanticMaterial::from_class(
            SurfaceClass::Terrain,
            SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW,
        )
    } else {
        let mut flags = SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW;
        if alpha_kind == Some(TextureAlphaKind::OpaqueCutout) {
            flags |= SurfaceFlags::ALPHA_TO_COVERAGE | SurfaceFlags::DOUBLE_SIDED;
        }
        if spec.reflect > 0.0 {
            flags |= SurfaceFlags::REFLECTIVE;
        }
        SemanticMaterial::from_class(SurfaceClass::Default, flags)
    };

    // Binary cutout non-decal/non-water/non-glass surfaces opt into MSAA alpha_to_coverage.
    if alpha_kind == Some(TextureAlphaKind::OpaqueCutout)
        && !matches!(
            mat.class,
            SurfaceClass::Decal
                | SurfaceClass::Water
                | SurfaceClass::Glass
                | SurfaceClass::Emissive
        )
    {
        mat.flags |= SurfaceFlags::ALPHA_TO_COVERAGE;
    }

    overrides.apply(&n, &mut mat);
    mat
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_heuristics_classify_carpaint_decals_foliage_water_and_glass() {
        let empty = MaterialOverrides::new();
        let spec = MaterialSpec::default();

        // CarPaint defaults to satin/matte (roughness 0.45..=0.65, clearcoat = 0.0).
        let car = classify_retail_material("mat_kamaz_body", None, &spec, None, &empty);
        assert_eq!(car.class, SurfaceClass::CarPaint);
        assert!((0.45..=0.65).contains(&car.roughness));
        assert_eq!(car.clearcoat, 0.0);
        assert!(!car.is_decal());

        // All retail asphalt materials carry WET_SURFACE (DEV-037).
        for road_name in ["mat_road01", "mat_refl_road", "asphalt_main", "highway_02"] {
            let rd = classify_retail_material(road_name, None, &spec, None, &empty);
            assert_eq!(rd.class, SurfaceClass::Asphalt);
            assert_ne!(rd.flags & SurfaceFlags::WET_SURFACE, 0);
        }

        // Retail decal patterns must set IS_DECAL and NOT shadow-cast.
        for decal_name in [
            "trace0",
            "trace1",
            "effect_Shadow",
            "shadtree01",
            "mat_l_noise_02",
            "mat_store_sh",
            "bshadow",
            "stos_lrepair",
            "road_decal_1",
        ] {
            let m = classify_retail_material(
                decal_name,
                None,
                &spec,
                Some(TextureAlphaKind::SoftTranslucent),
                &empty,
            );
            assert_eq!(
                m.class,
                SurfaceClass::Decal,
                "expected Decal for {decal_name}"
            );
            assert!(m.is_decal(), "expected IS_DECAL for {decal_name}");
        }

        // Water & Glass must NOT get IS_DECAL.
        let water = classify_retail_material(
            "river_01",
            None,
            &spec,
            Some(TextureAlphaKind::SoftTranslucent),
            &empty,
        );
        assert_eq!(water.class, SurfaceClass::Water);
        assert!(!water.is_decal());

        let glass = classify_retail_material(
            "cab_glass",
            None,
            &spec,
            Some(TextureAlphaKind::SoftTranslucent),
            &empty,
        );
        assert_eq!(glass.class, SurfaceClass::Glass);
        assert!(!glass.is_decal());

        // OpaqueCutout foliage/fences get ALPHA_TO_COVERAGE, and Foliage sets IS_FOLIAGE.
        let foliage = classify_retail_material(
            "For22_01",
            None,
            &spec,
            Some(TextureAlphaKind::OpaqueCutout),
            &empty,
        );
        assert_eq!(foliage.class, SurfaceClass::Foliage);
        assert!(foliage.wants_alpha_to_coverage());
        assert!((foliage.flags & SurfaceFlags::IS_FOLIAGE) != 0);
        assert!(!foliage.is_decal());

        let fence = classify_retail_material(
            "wire_fence",
            None,
            &spec,
            Some(TextureAlphaKind::OpaqueCutout),
            &empty,
        );
        assert!(fence.wants_alpha_to_coverage());
    }

    #[test]
    fn materials_ini_overrides_prefix_exact_and_malformed_fallback() {
        let ini = br"
[mat_kamaz*]
class = car_paint
roughness = 0.48
clearcoat = 0.25

[mat_kamaz_gloss]
clearcoat = 0.8
roughness = 0.2

[broken_mat]
class = not_a_real_class
roughness = NaN
metallic = abc
is_decal = maybe
unknown_key = 42
";
        let ov = MaterialOverrides::parse_ini(ini);
        let spec = MaterialSpec::default();

        // Prefix match applies to mat_kamaz_door
        let door = classify_retail_material("mat_kamaz_door", None, &spec, None, &ov);
        assert_eq!(door.class, SurfaceClass::CarPaint);
        assert!((door.roughness - 0.48).abs() < 1e-6);
        assert!((door.clearcoat - 0.25).abs() < 1e-6);

        // Exact match overrides prefix match
        let gloss = classify_retail_material("mat_kamaz_gloss", None, &spec, None, &ov);
        assert!((gloss.roughness - 0.2).abs() < 1e-6);
        assert!((gloss.clearcoat - 0.8).abs() < 1e-6);

        // Malformed section falls back cleanly without panicking
        let broken = classify_retail_material("broken_mat", None, &spec, None, &ov);
        assert_eq!(broken, SemanticMaterial::default());

        // `is_foliage` and `is_sky` boolean overrides and `class = foliage` propagation
        let phase3_ini = br"
[custom_bush]
class = foliage

[sky_cloud*]
is_sky = true
is_foliage = false
";
        let ov3 = MaterialOverrides::parse_ini(phase3_ini);
        let bush = classify_retail_material("custom_bush", None, &spec, None, &ov3);
        assert_eq!(bush.class, SurfaceClass::Foliage);
        assert!((bush.flags & SurfaceFlags::IS_FOLIAGE) != 0);
        let cloud = classify_retail_material("sky_cloud_01", None, &spec, None, &ov3);
        assert!((cloud.flags & SurfaceFlags::IS_SKY) != 0);
        assert_eq!(cloud.flags & SurfaceFlags::IS_FOLIAGE, 0);
    }

    #[test]
    fn phase4_shadow_and_foliage_classification_invariants() {
        let empty = MaterialOverrides::new();
        let opaque_spec = MaterialSpec::default();
        let trans_spec = MaterialSpec {
            alpha: 0.5,
            ..MaterialSpec::default()
        };

        // Bridges/overpasses (Asphalt), Dirt, Terrain (ter000/ter100/mat_grass_1) cast & receive shadows.
        let road = classify_retail_material("mat_road", None, &opaque_spec, None, &empty);
        assert_eq!(road.class, SurfaceClass::Asphalt);
        assert_ne!(road.flags & SurfaceFlags::CASTS_SHADOW, 0);
        assert_ne!(road.flags & SurfaceFlags::RECEIVES_SHADOW, 0);

        let ter100 = classify_retail_material("ter100", None, &opaque_spec, None, &empty);
        assert_eq!(ter100.class, SurfaceClass::Terrain);
        assert_ne!(ter100.flags & SurfaceFlags::CASTS_SHADOW, 0);

        // Flat ground mat_grass* must be Terrain (NOT IS_FOLIAGE) so hills keep full shadow bias.
        let grass = classify_retail_material("mat_grass_1", None, &opaque_spec, None, &empty);
        assert_eq!(grass.class, SurfaceClass::Terrain);
        assert_ne!(grass.flags & SurfaceFlags::CASTS_SHADOW, 0);
        assert_eq!(grass.flags & SurfaceFlags::IS_FOLIAGE, 0);

        // mat_forest* and exact-stem aa2/aa3 classify as Foliage (IS_FOLIAGE | DOUBLE_SIDED | CASTS_SHADOW).
        for name in ["mat_forest1", "aa2", "aa3", "kust"] {
            let f = classify_retail_material(
                name,
                None,
                &opaque_spec,
                Some(TextureAlphaKind::OpaqueCutout),
                &empty,
            );
            assert_eq!(
                f.class,
                SurfaceClass::Foliage,
                "expected Foliage for {name}"
            );
            assert_ne!(f.flags & SurfaceFlags::IS_FOLIAGE, 0);
            assert_ne!(f.flags & SurfaceFlags::DOUBLE_SIDED, 0);
            assert_ne!(f.flags & SurfaceFlags::CASTS_SHADOW, 0);
        }
        // Non-exact substring "baa20" must NOT falsely match exact-stem "aa2".
        let baa20 = classify_retail_material("baa20", None, &opaque_spec, None, &empty);
        assert_ne!(baa20.class, SurfaceClass::Foliage);

        // Opaque building window facade casts & receives shadows; translucent glass receives
        // shadows without casting solid ones, and Water carries IS_WATER | RECEIVES_SHADOW.
        let op_win = classify_retail_material("mat_window", None, &opaque_spec, None, &empty);
        assert_eq!(op_win.class, SurfaceClass::Glass);
        assert_ne!(op_win.flags & SurfaceFlags::CASTS_SHADOW, 0);
        assert_ne!(op_win.flags & SurfaceFlags::RECEIVES_SHADOW, 0);

        let tr_win = classify_retail_material(
            "cab_glass",
            None,
            &opaque_spec,
            Some(TextureAlphaKind::SoftTranslucent),
            &empty,
        );
        assert_eq!(tr_win.flags & SurfaceFlags::CASTS_SHADOW, 0);
        assert_ne!(tr_win.flags & SurfaceFlags::RECEIVES_SHADOW, 0);
        let tr_spec_win = classify_retail_material("mat_window", None, &trans_spec, None, &empty);
        assert_eq!(tr_spec_win.flags & SurfaceFlags::CASTS_SHADOW, 0);
        assert_ne!(tr_spec_win.flags & SurfaceFlags::RECEIVES_SHADOW, 0);

        let river = classify_retail_material("mat_river_01", None, &opaque_spec, None, &empty);
        assert_eq!(river.class, SurfaceClass::Water);
        assert_ne!(river.flags & SurfaceFlags::IS_WATER, 0);
        assert_ne!(river.flags & SurfaceFlags::RECEIVES_SHADOW, 0);

        let water_ov = MaterialOverrides::parse_ini(
            b"[custom_pond]\nclass = water\n\n[not_water]\nclass = water\nis_water = false\n",
        );
        let pond = classify_retail_material("custom_pond", None, &opaque_spec, None, &water_ov);
        assert_eq!(pond.class, SurfaceClass::Water);
        assert_ne!(pond.flags & SurfaceFlags::IS_WATER, 0);
        let non_water = classify_retail_material("not_water", None, &opaque_spec, None, &water_ov);
        assert_eq!(non_water.flags & SurfaceFlags::IS_WATER, 0);
    }

    #[test]
    fn stacked_materials_ini_merges_bottom_to_top_and_resets_lower_class_conflicts() {
        use openkor_vfs::{MemoryVfs, OverlayVfs};
        use std::sync::Arc;

        let base = Arc::new(MemoryVfs::new());
        base.write(
            "materials.ini",
            b"[mat_truck]\nroughness = 0.35\nreflective = true\n\n[mat_sign]\nroughness = 0.80\nemissive = false\n",
        )
        .unwrap();

        let mod1 = Arc::new(MemoryVfs::new());
        mod1.write(
            "MATERIALS.INI",
            b"[mat_truck]\nclearcoat = 0.50\n\n[mat_sign]\nclass = emissive\n",
        )
        .unwrap();

        let mod2 = Arc::new(MemoryVfs::new());
        mod2.write(
            "Materials.Ini",
            b"[mat_truck]\nreflective = false\n\n[mat_extra*]\nclass = chrome\nroughness = 0.15\n",
        )
        .unwrap();

        // mod2 > mod1 > base
        let vfs = OverlayVfs::new(vec![mod2, mod1], base);
        let ov = MaterialOverrides::load_from_vfs(&vfs, "materials.ini");
        let spec = MaterialSpec::default();

        // mat_truck preserves base roughness (0.35), inherits mod1 clearcoat (0.50), clears reflective from mod2.
        let truck = classify_retail_material("mat_truck", None, &spec, None, &ov);
        assert!((truck.roughness - 0.35).abs() < 1e-6);
        assert!((truck.clearcoat - 0.50).abs() < 1e-6);
        assert_eq!(truck.flags & SurfaceFlags::REFLECTIVE, 0);

        // mat_sign had base roughness=0.80 & emissive=false; mod1 changed class=emissive ->
        // lower scalar (0.80) and conflicting flags_clear (EMISSIVE) must reset to Emissive defaults (0.40, EMISSIVE set).
        let sign = classify_retail_material("mat_sign", None, &spec, None, &ov);
        assert_eq!(sign.class, SurfaceClass::Emissive);
        assert!((sign.roughness - 0.40).abs() < 1e-6);
        assert_ne!(sign.flags & SurfaceFlags::EMISSIVE, 0);

        // Prefix rule from mod2 applies cleanly.
        let extra = classify_retail_material("mat_extra_bumper", None, &spec, None, &ov);
        assert_eq!(extra.class, SurfaceClass::Chrome);
        assert!((extra.roughness - 0.15).abs() < 1e-6);
    }
}
