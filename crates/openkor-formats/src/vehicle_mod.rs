//! Pure-Rust modular vehicle package manifest (`vehicles/<id>/vehicle.ini`, `schema_version = 1`)
//! and headless CPU `.glb` vehicle geometry/marker probe (`probe_glb_vehicle_geometry`).
//!
//! Designed strictly for headless domain crates (`#![forbid(unsafe_code)]`, zero `serde`/`toml`,
//! deterministic `BTreeMap` ordering) so `openkor-world` can synthesize physics, collision hulls,
//! wheel mounts, hitch points, eye origins, mirror anchors, and lamps without GPU dependencies.

use std::collections::BTreeMap;

use crate::gltf::{GltfScene, mat4_mul_col};
use crate::ini::IniDocument;

/// Maximum byte length of a modular vehicle ID (fits retail 30-byte NUL-terminated `type_name`).
pub const MAX_VEHICLE_MOD_ID_BYTES: usize = 29;

/// Maximum number of paint presets per modular vehicle (matches `CarModelRuntime::has_cluster_984`).
pub const MAX_VEHICLE_PAINT_PRESETS: usize = 6;

/// Drivable vehicle category supported by modular vehicle packages (Stage 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VehicleModCategory {
    /// Passenger car / SUV / van (`CarTypeRecord::category == 0`).
    Car = 0,
    /// Rigid box / flatbed lorry (`CarTypeRecord::category == 1`).
    Lorry = 1,
    /// Semi-trailer tractor (`CarTypeRecord::category == 2`).
    Tractor = 2,
}

impl VehicleModCategory {
    /// Parses `"car"`, `"lorry"` / `"truck"`, or `"tractor"` / `"semi_tractor"` (case-insensitive).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "car" | "sedan" | "jeep" | "passenger" => Some(Self::Car),
            "lorry" | "truck" | "rigid" => Some(Self::Lorry),
            "tractor" | "semi_tractor" | "semitractor" => Some(Self::Tractor),
            _ => None,
        }
    }

    /// Returns the numeric retail `CarTypeRecord::category` code (`0..=2`).
    #[inline]
    #[must_use]
    pub const fn as_category_i32(self) -> i32 {
        self as i32
    }
}

/// Validates a modular vehicle folder/package identifier (`[a-z0-9_-]`, `1..=29` ASCII bytes).
pub fn validate_vehicle_mod_id(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("vehicle mod id must not be empty".to_owned());
    }
    if trimmed.len() > MAX_VEHICLE_MOD_ID_BYTES {
        return Err(format!(
            "vehicle mod id '{trimmed}' exceeds {MAX_VEHICLE_MOD_ID_BYTES} ASCII bytes"
        ));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "vehicle mod id '{trimmed}' must contain only ASCII [a-zA-Z0-9_-]"
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validates a relative asset path inside `vehicles/<id>/` (rejects traversal and absolute paths).
fn validate_rel_path(field: &str, raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains("..")
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains(':')
    {
        return Err(format!("invalid {field} path '{trimmed}'"));
    }
    Ok(trimmed.to_owned())
}

/// Validated `vehicles/<id>/vehicle.ini` manifest (`schema_version = 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleModManifest {
    pub schema_version: u32,
    pub id: String,
    pub inherit: String,
    pub category: VehicleModCategory,
    pub display_name: String,
    pub model_file: String,
    pub preview_file: String,
    pub scale: f32,
    pub offset: [f32; 3],
    // [PHYSICS] optional overrides
    pub mass_kg: Option<f32>,
    pub power_hp: Option<f32>,
    pub top_speed_kmh: Option<f32>,
    pub gear_count: Option<i32>,
    pub wheel_radius: Option<f32>,
    pub hitch_pos: Option<[f32; 3]>,
    pub eye_pos: Option<[f32; 3]>,
    // [ECONOMY]
    pub price: Option<f32>,
    pub payload_kg: Option<f32>,
    pub buyable: bool,
    pub ai_traffic: bool,
    // [PAINT]
    pub paint_material: String,
    pub paint_presets: Vec<[f32; 3]>,
    // [LIGHTS]
    pub headlight_color: [f32; 3],
    pub headlight_range: f32,
    // [AUDIO]
    pub sound_profile: Option<String>,
    // [CABIN]
    pub cabin_model: Option<String>,
    pub cabin_ini: Option<String>,
}

/// Parses a UTF-8 INI value without CP1251 re-decoding (`vehicle.ini` is UTF-8).
fn get_ini_utf8<'a>(ini: &'a IniDocument, section: &str, key: &str) -> Option<&'a str> {
    let bytes = ini.get_bytes(section.as_bytes(), key.as_bytes())?;
    std::str::from_utf8(bytes).ok()
}

/// Parses a semantic exterior wheel node name into a `0..=5` slot index, stripping Blender
/// `.001` suffixes and rejecting unsupported 8-wheel (`Wheel6+`) slots.
pub fn parse_vehicle_wheel_slot(raw: &str) -> Result<Option<u8>, String> {
    let lower = raw.trim().to_ascii_lowercase();
    let base = lower.split('.').next().unwrap_or(&lower);
    match base {
        "wheel0" | "wheel_0" | "wheelfl" | "wheel_fl" => return Ok(Some(0)),
        "wheel1" | "wheel_1" | "wheelfr" | "wheel_fr" => return Ok(Some(1)),
        "wheel2" | "wheel_2" | "wheelrl" | "wheel_rl" | "wheelrl1" | "wheel_rl1" => {
            return Ok(Some(2));
        }
        "wheel3" | "wheel_3" | "wheelrr" | "wheel_rr" | "wheelrr1" | "wheel_rr1" => {
            return Ok(Some(3));
        }
        "wheel4" | "wheel_4" | "wheelrl2" | "wheel_rl2" => return Ok(Some(4)),
        "wheel5" | "wheel_5" | "wheelrr2" | "wheel_rr2" => return Ok(Some(5)),
        _ => {}
    }
    let suffix = base
        .strip_prefix("wheel_")
        .or_else(|| base.strip_prefix("wheel"));
    if let Some(s) = suffix
        && s.len() == 1
        && s.as_bytes()[0].is_ascii_digit()
    {
        let slot = s.as_bytes()[0] - b'0';
        if slot >= 6 {
            return Err(format!(
                "unsupported wheel node '{raw}': Stage 1 supports Wheel0..Wheel5 only"
            ));
        }
        return Ok(Some(slot));
    }
    Ok(None)
}

/// Returns `true` if `raw` names an exterior-visible interior LOD subtree (`ExteriorInterior`).
#[must_use]
pub fn is_exterior_interior_node_name(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    let base = lower.split('.').next().unwrap_or(&lower);
    matches!(
        base,
        "exteriorinterior"
            | "exterior_interior"
            | "exterior_lod_interior"
            | "interiorlod"
            | "interior_lod"
            | "cablod1"
    ) || base.starts_with("lod1_interior")
}

impl VehicleModManifest {
    /// Parses a `vehicle.ini` string for package directory `folder_id` using [`IniDocument`].
    pub fn parse_ini(folder_id: &str, text: &str) -> Result<Self, String> {
        let id = validate_vehicle_mod_id(folder_id)?;
        let ini = IniDocument::parse(text.as_bytes());

        let schema_version = if let Some(raw) = get_ini_utf8(&ini, "VEHICLE", "schema_version") {
            let v = raw
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid schema_version '{raw}'"))?;
            if v != 1 {
                return Err(format!("unsupported vehicle.ini schema_version {v}"));
            }
            v
        } else {
            1
        };

        let inherit = get_ini_utf8(&ini, "VEHICLE", "inherit")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing required [VEHICLE] inherit key".to_owned())?;

        let category_raw = get_ini_utf8(&ini, "VEHICLE", "category")
            .ok_or_else(|| "missing required [VEHICLE] category key".to_owned())?;
        let category = VehicleModCategory::parse(category_raw)
            .ok_or_else(|| format!("unsupported [VEHICLE] category '{category_raw}'"))?;

        let display_name = get_ini_utf8(&ini, "VEHICLE", "display_name")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| id.clone());

        let model_file = if let Some(m) = get_ini_utf8(&ini, "VEHICLE", "model") {
            validate_rel_path("[VEHICLE] model", m)?
        } else {
            "exterior.glb".to_owned()
        };

        let preview_file = if let Some(p) = get_ini_utf8(&ini, "VEHICLE", "preview") {
            validate_rel_path("[VEHICLE] preview", p)?
        } else {
            "preview.png".to_owned()
        };

        let scale = if let Some(raw) = get_ini_utf8(&ini, "VEHICLE", "scale") {
            parse_f32_range("[VEHICLE] scale", raw, 0.01, 100.0)?
        } else {
            1.0
        };
        let offset = if let Some(raw) = get_ini_utf8(&ini, "VEHICLE", "offset") {
            parse_vec3("[VEHICLE] offset", raw)?
        } else {
            [0.0, 0.0, 0.0]
        };

        // [PHYSICS]
        let mass_kg = opt_f32_range(&ini, "PHYSICS", "mass_kg", 100.0, 100_000.0)?;
        let power_hp = opt_f32_range(&ini, "PHYSICS", "power_hp", 20.0, 5_000.0)?;
        let top_speed_kmh = opt_f32_range(&ini, "PHYSICS", "top_speed_kmh", 30.0, 400.0)?;
        let gear_count = if let Some(raw) = get_ini_utf8(&ini, "PHYSICS", "gear_count") {
            let g = raw
                .trim()
                .parse::<i32>()
                .map_err(|_| format!("invalid [PHYSICS] gear_count '{raw}'"))?;
            if !(1..=14).contains(&g) {
                return Err(format!("[PHYSICS] gear_count {g} out of range 1..=14"));
            }
            Some(g)
        } else {
            None
        };
        let wheel_radius = opt_f32_range(&ini, "PHYSICS", "wheel_radius", 0.15, 2.0)?;
        let hitch_pos = if let Some(raw) = get_ini_utf8(&ini, "PHYSICS", "hitch_pos") {
            Some(parse_vec3("[PHYSICS] hitch_pos", raw)?)
        } else {
            None
        };
        let eye_pos = if let Some(raw) = get_ini_utf8(&ini, "PHYSICS", "eye_pos") {
            Some(parse_vec3("[PHYSICS] eye_pos", raw)?)
        } else {
            None
        };

        // [ECONOMY]
        let price = opt_f32_range(&ini, "ECONOMY", "price", 0.0, 10_000_000.0)?;
        let payload_kg = opt_f32_range(&ini, "ECONOMY", "payload_kg", 0.0, 200_000.0)?;
        let buyable = opt_bool(&ini, "ECONOMY", "buyable")?.unwrap_or(true);
        let ai_traffic = opt_bool(&ini, "ECONOMY", "ai_traffic")?.unwrap_or(false);

        // [PAINT]
        let paint_material = get_ini_utf8(&ini, "PAINT", "material")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "CabPaint".to_owned());

        let mut paint_presets = Vec::new();
        if let Some(raw) = get_ini_utf8(&ini, "PAINT", "presets")
            .or_else(|| get_ini_utf8(&ini, "PAINT", "paint_presets"))
        {
            for entry in raw.split(';') {
                let t = entry.trim();
                if t.is_empty() {
                    continue;
                }
                let rgb = parse_rgb("[PAINT] presets", t)?;
                paint_presets.push(rgb);
            }
        }
        for i in 0..=MAX_VEHICLE_PAINT_PRESETS {
            let key = format!("preset.{i}");
            if let Some(raw) = get_ini_utf8(&ini, "PAINT", &key) {
                let rgb = parse_rgb(&format!("[PAINT] {key}"), raw)?;
                paint_presets.push(rgb);
            }
        }
        if paint_presets.len() > MAX_VEHICLE_PAINT_PRESETS {
            return Err(format!(
                "[PAINT] defines {} presets, exceeding maximum {MAX_VEHICLE_PAINT_PRESETS}",
                paint_presets.len()
            ));
        }
        if paint_presets.is_empty() {
            paint_presets.push([1.0, 1.0, 1.0]);
        }

        // [LIGHTS]
        let headlight_color = if let Some(raw) = get_ini_utf8(&ini, "LIGHTS", "headlight_color") {
            parse_rgb("[LIGHTS] headlight_color", raw)?
        } else {
            [1.0, 0.96, 0.88]
        };
        let headlight_range =
            opt_f32_range(&ini, "LIGHTS", "headlight_range", 10.0, 300.0)?.unwrap_or(95.0);

        // [AUDIO]
        let sound_profile = get_ini_utf8(&ini, "AUDIO", "sound_profile")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        // [CABIN]
        let cabin_model = if let Some(raw) = get_ini_utf8(&ini, "CABIN", "model") {
            Some(validate_rel_path("[CABIN] model", raw)?)
        } else {
            None
        };
        let cabin_ini = if let Some(raw) = get_ini_utf8(&ini, "CABIN", "ini") {
            Some(validate_rel_path("[CABIN] ini", raw)?)
        } else {
            None
        };

        Ok(Self {
            schema_version,
            id,
            inherit,
            category,
            display_name,
            model_file,
            preview_file,
            scale,
            offset,
            mass_kg,
            power_hp,
            top_speed_kmh,
            gear_count,
            wheel_radius,
            hitch_pos,
            eye_pos,
            price,
            payload_kg,
            buyable,
            ai_traffic,
            paint_material,
            paint_presets,
            headlight_color,
            headlight_range,
            sound_profile,
            cabin_model,
            cabin_ini,
        })
    }

    /// Root transform `[scale, offset]` in OpenKOR Z-up vehicle space.
    #[must_use]
    pub const fn root_matrix_col(&self) -> [f32; 16] {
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
}

/// Extracted wheel mount hub position and radius from `Wheel0..5` in `exterior.glb`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlbWheelProbe {
    pub slot: u8,
    pub hub_pos: [f32; 3],
    pub radius: f32,
}

/// Semantic exterior light emitter marker discovered in `exterior.glb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GlbLampKind {
    HeadL,
    HeadR,
    TailL,
    TailR,
    BrakeL,
    BrakeR,
    ReverseL,
    ReverseR,
}

impl GlbLampKind {
    #[must_use]
    pub fn parse_node_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "lamp_headl" | "lamp_head_l" | "fara_fl" => Some(Self::HeadL),
            "lamp_headr" | "lamp_head_r" | "fara_fr" => Some(Self::HeadR),
            "lamp_taill" | "lamp_tail_l" | "fara_bl" => Some(Self::TailL),
            "lamp_tailr" | "lamp_tail_r" | "fara_br" => Some(Self::TailR),
            "lamp_brakel" | "lamp_brake_l" | "fara_bls" => Some(Self::BrakeL),
            "lamp_braker" | "lamp_brake_r" | "fara_brs" => Some(Self::BrakeR),
            "lamp_reversel" | "lamp_reverse_l" | "fara_revl" => Some(Self::ReverseL),
            "lamp_reverser" | "lamp_reverse_r" | "fara_revr" => Some(Self::ReverseR),
            _ => None,
        }
    }
}

/// Position and normalized forward direction (`+Y`) of an exterior `Lamp_*` marker in Z-up meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlbLampProbe {
    pub pos: [f32; 3],
    pub dir: [f32; 3],
}

/// Pure-CPU vehicle geometry metrics extracted from `exterior.glb` in OpenKOR Z-up meters.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GlbVehicleProbe {
    /// Sorted wheel mounts (`len == 0`, `4`, or `6`; `slot == 0..len`).
    pub wheels: Vec<GlbWheelProbe>,
    /// Axis-aligned bounding box `(min, max)` of non-wheel, non-marker hull geometry.
    pub body_bbox: Option<([f32; 3], [f32; 3])>,
    /// Fifth-wheel hitch point from `Hitch` / `FifthWheel` Empty node.
    pub hitch_pos: Option<[f32; 3]>,
    /// Driver eye origin from `Cam_Driver` Empty node.
    pub driver_eye: Option<[f32; 3]>,
    /// Left exterior side-mirror camera anchor from `MirrorL` Empty node.
    pub mirror_l: Option<[f32; 3]>,
    /// Right exterior side-mirror camera anchor from `MirrorR` Empty node.
    pub mirror_r: Option<[f32; 3]>,
    /// Exterior light emitters discovered from `Lamp_*` Empty nodes.
    pub lamps: BTreeMap<GlbLampKind, GlbLampProbe>,
    /// True when `exterior.glb` contains at least one mesh under an `ExteriorInterior` node.
    pub has_exterior_interior: bool,
}

/// Extracts wheel hubs/radii, body hull bounds, hitch, driver eye, mirrors, and lamp markers
/// purely on CPU from a validated [`GltfScene`]. Validates 4-wheel and 6-wheel physical layout
/// constraints upfront so `PhysBody_Construct` never encounters an invalid axle configuration.
pub fn probe_glb_vehicle_geometry(
    scene: &GltfScene,
    scale: f32,
    offset: [f32; 3],
) -> Result<GlbVehicleProbe, String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err("probe_glb_vehicle_geometry requires positive finite scale".to_owned());
    }
    let root_mat = [
        scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, offset[0], offset[1],
        offset[2], 1.0,
    ];

    struct StackItem {
        idx: usize,
        parent_world: [f32; 16],
        wheel_slot: Option<u8>,
        in_exterior_interior: bool,
    }

    let mut wheel_bounds: BTreeMap<u8, ([f32; 3], [f32; 3])> = BTreeMap::new();
    let mut wheel_origins: BTreeMap<u8, [f32; 3]> = BTreeMap::new();
    let mut body_bbox: Option<([f32; 3], [f32; 3])> = None;
    let mut hitch_pos = None;
    let mut driver_eye = None;
    let mut mirror_l = None;
    let mut mirror_r = None;
    let mut lamps: BTreeMap<GlbLampKind, GlbLampProbe> = BTreeMap::new();
    let mut has_exterior_interior = false;
    let mut visited = vec![false; scene.nodes.len()];
    let mut stack = Vec::with_capacity(scene.nodes.len());

    for &r in scene.roots.iter().rev() {
        stack.push(StackItem {
            idx: r,
            parent_world: root_mat,
            wheel_slot: None,
            in_exterior_interior: false,
        });
    }

    while let Some(it) = stack.pop() {
        if it.idx >= scene.nodes.len() || visited[it.idx] {
            continue;
        }
        visited[it.idx] = true;
        let node = &scene.nodes[it.idx];
        let world = mat4_mul_col(&it.parent_world, &node.local_matrix);
        let lower = node.name.trim().to_ascii_lowercase();

        let own_wheel = parse_vehicle_wheel_slot(&node.name)?;
        let wheel_slot = own_wheel.or(it.wheel_slot);
        let is_ext_int = it.in_exterior_interior || is_exterior_interior_node_name(&node.name);

        let pos = [world[12], world[13], world[14]];
        if let Some(slot) = own_wheel {
            wheel_origins.entry(slot).or_insert(pos);
        } else if lower == "hitch" || lower == "fifthwheel" || lower == "fifth_wheel" {
            hitch_pos = Some(pos);
        } else if lower == "cam_driver" {
            driver_eye = Some(pos);
        } else if lower == "mirrorl" || lower == "mirror_l" {
            mirror_l = Some(pos);
        } else if lower == "mirrorr" || lower == "mirror_r" {
            mirror_r = Some(pos);
        } else if let Some(lk) = GlbLampKind::parse_node_name(&lower) {
            let dir = normalize3([world[4], world[5], world[6]]);
            lamps.insert(lk, GlbLampProbe { pos, dir });
        }

        let is_marker = lower.starts_with("cam_")
            || lower.starts_with("lamp_")
            || lower == "hitch"
            || lower == "fifthwheel"
            || lower == "fifth_wheel";

        if let Some(mesh_idx) = node.mesh
            && let Some(mesh) = scene.meshes.get(mesh_idx)
        {
            if is_ext_int
                && mesh
                    .primitives
                    .iter()
                    .any(|p| !p.vertices.is_empty() && p.indices.len() >= 3)
            {
                has_exterior_interior = true;
            }
            for prim in &mesh.primitives {
                for v in &prim.vertices {
                    let wp = transform_point_col4(&world, v.pos);
                    if let Some(slot) = wheel_slot {
                        extend_aabb(wheel_bounds.entry(slot), wp);
                    } else if !is_ext_int && !is_marker {
                        extend_aabb_opt(&mut body_bbox, wp);
                    }
                }
            }
        }

        for &ch in node.children.iter().rev() {
            stack.push(StackItem {
                idx: ch,
                parent_world: world,
                wheel_slot,
                in_exterior_interior: is_ext_int,
            });
        }
    }

    let mut wheels = Vec::new();
    if !wheel_origins.is_empty() {
        let count = wheel_origins.len();
        if count != 4 && count != 6 {
            return Err(format!(
                "exterior.glb defines {count} Wheel nodes; Stage 1 supports 4- or 6-wheel layouts"
            ));
        }
        for slot in 0..(count as u8) {
            let Some(&orig) = wheel_origins.get(&slot) else {
                return Err(format!(
                    "exterior.glb is missing contiguous Wheel{slot} (expected Wheel0..Wheel{})",
                    count - 1
                ));
            };
            let (hub_pos, radius) = if let Some(&(bmin, bmax)) = wheel_bounds.get(&slot) {
                let center = [
                    0.5 * (bmin[0] + bmax[0]),
                    0.5 * (bmin[1] + bmax[1]),
                    0.5 * (bmin[2] + bmax[2]),
                ];
                let dy = (bmax[1] - bmin[1]).abs();
                let dz = (bmax[2] - bmin[2]).abs();
                let dx = (bmax[0] - bmin[0]).abs();
                let r = 0.5 * dy.max(dz);
                let r = if r > 0.05 { r } else { 0.5 * dx.max(0.5) };
                (center, r)
            } else {
                (orig, 0.5)
            };
            if !radius.is_finite() || !(0.12..=2.2).contains(&radius) {
                return Err(format!(
                    "Wheel{slot} derived radius {radius:.3} m is outside valid range 0.12..=2.2 m"
                ));
            }
            wheels.push(GlbWheelProbe {
                slot,
                hub_pos,
                radius,
            });
        }
        validate_wheel_layout(&wheels)?;
    }

    Ok(GlbVehicleProbe {
        wheels,
        body_bbox,
        hitch_pos,
        driver_eye,
        mirror_l,
        mirror_r,
        lamps,
        has_exterior_interior,
    })
}

/// Validates retail `PhysBody_Construct` (`cab/lifecycle.rs:307-328`) axle sign & symmetry rules.
fn validate_wheel_layout(wheels: &[GlbWheelProbe]) -> Result<(), String> {
    let h = |i: usize| wheels[i].hub_pos;
    if wheels.len() == 4 {
        if h(0)[0] > 0.0 || h(2)[0] > 0.0 || h(1)[0] < 0.0 || h(3)[0] < 0.0 {
            return Err(
                "4-wheel layout must place Wheel0/Wheel2 on left (-X) and Wheel1/Wheel3 on right (+X)"
                    .to_owned(),
            );
        }
        if h(0)[1] <= h(2)[1] || h(1)[1] <= h(3)[1] {
            return Err(
                "4-wheel layout must place front axle Wheel0/Wheel1 ahead (+Y) of rear axle Wheel2/Wheel3"
                    .to_owned(),
            );
        }
    } else if wheels.len() == 6 {
        // Exact retail `PhysBody_Construct` 6-wheel checks (`cab/lifecycle.rs:307-328`):
        if h(0)[0] > 0.0
            || h(2)[0] > 0.0
            || h(4)[0] > 0.0
            || h(1)[0] < 0.0
            || h(3)[0] < 0.0
            || h(5)[0] < 0.0
        {
            return Err(
                "6-wheel layout must place Wheel0/2/4 on left (-X) and Wheel1/3/5 on right (+X)"
                    .to_owned(),
            );
        }
        if h(0)[1] < 0.0
            || h(1)[1] < 0.0
            || h(2)[1] > 0.0
            || h(3)[1] > 0.0
            || h(4)[1] > 0.0
            || h(5)[1] > 0.0
        {
            return Err(
                "6-wheel layout must place front axle Wheel0/1 at Y >= 0 and rear tandem Wheel2..5 at Y <= 0"
                    .to_owned(),
            );
        }
        for pair in [(0, 1), (2, 3), (4, 5)] {
            let yl = f64::from(h(pair.0)[1]);
            let yr = f64::from(h(pair.1)[1]);
            // Exact match for `cab/lifecycle.rs:319-324` (`PhysBody_Construct` 20% tolerance, no floor).
            if (yr - yl).abs() > yl.abs() * 0.2 {
                return Err(format!(
                    "6-wheel axle Wheel{}/Wheel{} Y asymmetry ({yl:.3} vs {yr:.3}) exceeds 20% tolerance",
                    pair.0, pair.1
                ));
            }
        }
    }
    Ok(())
}

fn extend_aabb(
    entry: std::collections::btree_map::Entry<'_, u8, ([f32; 3], [f32; 3])>,
    p: [f32; 3],
) {
    entry
        .and_modify(|(mn, mx)| {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        })
        .or_insert((p, p));
}

fn extend_aabb_opt(slot: &mut Option<([f32; 3], [f32; 3])>, p: [f32; 3]) {
    match slot {
        Some((mn, mx)) => {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        None => *slot = Some((p, p)),
    }
}

fn transform_point_col4(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 > 1e-12 && l2.is_finite() {
        let inv = l2.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn parse_f32_range(field: &str, raw: &str, lo: f32, hi: f32) -> Result<f32, String> {
    let v = raw
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid {field} float '{raw}'"))?;
    if !v.is_finite() || v < lo || v > hi {
        return Err(format!("{field} value {v} out of range {lo}..={hi}"));
    }
    Ok(v)
}

fn opt_f32_range(
    ini: &IniDocument,
    section: &str,
    key: &str,
    lo: f32,
    hi: f32,
) -> Result<Option<f32>, String> {
    match get_ini_utf8(ini, section, key) {
        Some(raw) => Ok(Some(parse_f32_range(
            &format!("[{section}] {key}"),
            raw,
            lo,
            hi,
        )?)),
        None => Ok(None),
    }
}

fn opt_bool(ini: &IniDocument, section: &str, key: &str) -> Result<Option<bool>, String> {
    let Some(raw) = get_ini_utf8(ini, section, key) else {
        return Ok(None);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(Some(true)),
        "0" | "false" | "no" | "off" => Ok(Some(false)),
        _ => Err(format!("invalid [{section}] {key} boolean '{raw}'")),
    }
}

fn parse_vec3(field: &str, raw: &str) -> Result<[f32; 3], String> {
    let mut vals = [0.0f32; 3];
    let mut n = 0usize;
    for part in raw.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if n >= 3 {
            return Err(format!("{field} expects 3 floats, got '{raw}'"));
        }
        let v = p
            .parse::<f32>()
            .map_err(|_| format!("invalid float '{p}' in {field}"))?;
        if !v.is_finite() {
            return Err(format!("non-finite float in {field}"));
        }
        vals[n] = v;
        n += 1;
    }
    if n != 3 {
        return Err(format!("{field} expects 3 floats, got '{raw}'"));
    }
    Ok(vals)
}

fn parse_rgb(field: &str, raw: &str) -> Result<[f32; 3], String> {
    let v = parse_vec3(field, raw)?;
    for c in v {
        if !(0.0..=4.0).contains(&c) {
            return Err(format!("{field} color component {c} out of range 0..=4"));
        }
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf::{GltfMesh, GltfNode, GltfPrimitive, GltfVertex};

    fn identity_col4() -> [f32; 16] {
        [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]
    }

    fn trans_col4(t: [f32; 3]) -> [f32; 16] {
        [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, t[0], t[1], t[2], 1.0,
        ]
    }

    fn box_mesh(name: &str, mn: [f32; 3], mx: [f32; 3]) -> GltfMesh {
        let verts = [
            [mn[0], mn[1], mn[2]],
            [mx[0], mn[1], mn[2]],
            [mx[0], mx[1], mx[2]],
            [mn[0], mx[1], mx[2]],
        ]
        .into_iter()
        .map(|pos| GltfVertex {
            pos,
            normal: [0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            uv1: [0.0, 0.0],
            color: [255, 255, 255, 255],
        })
        .collect();
        GltfMesh {
            name: name.to_owned(),
            primitives: vec![GltfPrimitive {
                vertices: verts,
                indices: vec![0, 1, 2, 0, 2, 3],
                material: None,
                has_uv1: false,
            }],
        }
    }

    #[test]
    fn vehicle_mod_manifest_parses_valid_and_rejects_malformed() {
        let ini = r#"
[VEHICLE]
schema_version = 1
inherit = Zil
category = tractor
display_name = KamAZ 54115 Custom
model = ext.glb
preview = thumb.png
scale = 1.0
offset = 0.0, 0.1, 0.0

[PHYSICS]
mass_kg = 9200
power_hp = 360
top_speed_kmh = 115
gear_count = 10
wheel_radius = 0.54

[ECONOMY]
price = 85000
payload_kg = 18000
buyable = true
ai_traffic = false

[PAINT]
material = CabPaint
presets = 0.85, 0.20, 0.18; 0.18, 0.45, 0.25; 0.22, 0.34, 0.68

[LIGHTS]
headlight_color = 1.0, 0.95, 0.85
headlight_range = 110

[AUDIO]
sound_profile = Kamaz

[CABIN]
model = cabin.glb
ini = cabin.ini
"#;
        let m = VehicleModManifest::parse_ini("kamaz_54115", ini).expect("valid manifest");
        assert_eq!(m.id, "kamaz_54115");
        assert_eq!(m.inherit, "Zil");
        assert_eq!(m.category, VehicleModCategory::Tractor);
        assert_eq!(m.display_name, "KamAZ 54115 Custom");
        assert_eq!(m.model_file, "ext.glb");
        assert_eq!(m.preview_file, "thumb.png");
        assert_eq!(m.mass_kg, Some(9200.0));
        assert_eq!(m.power_hp, Some(360.0));
        assert_eq!(m.gear_count, Some(10));
        assert_eq!(m.price, Some(85000.0));
        assert!(m.buyable);
        assert!(!m.ai_traffic);
        assert_eq!(m.paint_presets.len(), 3);
        assert_eq!(m.sound_profile.as_deref(), Some("Kamaz"));
        assert_eq!(m.cabin_model.as_deref(), Some("cabin.glb"));

        // Reject invalid IDs, versions, paths, negative physics, >6 paint presets.
        assert!(VehicleModManifest::parse_ini("a".repeat(30).as_str(), ini).is_err());
        assert!(VehicleModManifest::parse_ini("bad/id", ini).is_err());
        assert!(
            VehicleModManifest::parse_ini(
                "ok",
                "[VEHICLE]\nschema_version=2\ninherit=Zil\ncategory=tractor\n"
            )
            .is_err()
        );
        assert!(
            VehicleModManifest::parse_ini(
                "ok",
                "[VEHICLE]\ninherit=Zil\ncategory=tractor\nmodel=../evil.glb\n"
            )
            .is_err()
        );
        assert!(
            VehicleModManifest::parse_ini("ok", "[VEHICLE]\ninherit=Zil\ncategory=spaceship\n")
                .is_err()
        );
        assert!(
            VehicleModManifest::parse_ini(
                "ok",
                "[VEHICLE]\ninherit=Zil\ncategory=tractor\n[PHYSICS]\nmass_kg=-10\n"
            )
            .is_err()
        );
        assert!(
            VehicleModManifest::parse_ini(
                "ok",
                "[VEHICLE]\ninherit=Zil\ncategory=tractor\n[PAINT]\npresets=1,1,1;1,0,0;0,1,0;0,0,1;1,1,0;1,0,1;0,1,1\n"
            )
            .is_err()
        );
    }

    #[test]
    fn probe_glb_vehicle_geometry_extracts_6_wheels_hull_and_markers() {
        let mut meshes = Vec::new();
        let mut nodes = Vec::new();
        let mut roots = Vec::new();

        // Body mesh: X [-1.2, 1.2], Y [-3.0, 3.2], Z [0.3, 2.7]
        meshes.push(box_mesh("Body", [-1.2, -3.0, 0.3], [1.2, 3.2, 2.7]));
        roots.push(nodes.len());
        nodes.push(GltfNode {
            name: "Body".to_owned(),
            mesh: Some(0),
            children: Vec::new(),
            local_matrix: identity_col4(),
            local_det_negative: false,
        });

        // 6 symmetric wheels with radius 0.55 m
        let wheel_coords = [
            (-1.05, 2.10, 0.55),
            (1.05, 2.10, 0.55),
            (-1.05, -1.10, 0.55),
            (1.05, -1.10, 0.55),
            (-1.05, -2.40, 0.55),
            (1.05, -2.40, 0.55),
        ];
        for (i, &(x, y, z)) in wheel_coords.iter().enumerate() {
            let mi = meshes.len();
            meshes.push(box_mesh(
                &format!("Wheel{i}"),
                [-0.18, -0.55, -0.55],
                [0.18, 0.55, 0.55],
            ));
            roots.push(nodes.len());
            nodes.push(GltfNode {
                name: format!("Wheel{i}"),
                mesh: Some(mi),
                children: Vec::new(),
                local_matrix: trans_col4([x, y, z]),
                local_det_negative: false,
            });
        }

        // Markers: Hitch, Cam_Driver, MirrorL, MirrorR, Lamp_HeadL, Lamp_ReverseR, ExteriorInterior
        let markers = [
            ("Hitch", [0.0, -1.65, 1.15]),
            ("Cam_Driver", [-0.55, 1.05, 2.10]),
            ("MirrorL", [-1.25, 1.25, 1.90]),
            ("MirrorR", [1.25, 1.25, 1.90]),
            ("Lamp_HeadL", [-0.95, 3.20, 0.90]),
            ("Lamp_ReverseR", [0.85, -3.00, 0.80]),
        ];
        for (nm, p) in markers {
            roots.push(nodes.len());
            nodes.push(GltfNode {
                name: nm.to_owned(),
                mesh: None,
                children: Vec::new(),
                local_matrix: trans_col4(p),
                local_det_negative: false,
            });
        }

        let ext_mi = meshes.len();
        meshes.push(box_mesh("LOD1", [-0.9, 0.0, 1.0], [0.9, 1.4, 2.2]));
        roots.push(nodes.len());
        nodes.push(GltfNode {
            name: "ExteriorInterior".to_owned(),
            mesh: Some(ext_mi),
            children: Vec::new(),
            local_matrix: identity_col4(),
            local_det_negative: false,
        });

        let scene = GltfScene {
            nodes,
            roots,
            meshes,
            materials: Vec::new(),
            textures: Vec::new(),
        };
        let probe = probe_glb_vehicle_geometry(&scene, 1.0, [0.0; 3]).expect("valid 6-wheel probe");
        assert_eq!(probe.wheels.len(), 6);
        assert!((probe.wheels[0].radius - 0.55).abs() < 1e-5);
        assert_eq!(probe.wheels[0].hub_pos, [-1.05, 2.10, 0.55]);
        assert_eq!(probe.body_bbox, Some(([-1.2, -3.0, 0.3], [1.2, 3.2, 2.7])));
        assert_eq!(probe.hitch_pos, Some([0.0, -1.65, 1.15]));
        assert_eq!(probe.driver_eye, Some([-0.55, 1.05, 2.10]));
        assert_eq!(probe.mirror_l, Some([-1.25, 1.25, 1.90]));
        assert_eq!(probe.mirror_r, Some([1.25, 1.25, 1.90]));
        assert!(probe.lamps.contains_key(&GlbLampKind::HeadL));
        assert!(probe.lamps.contains_key(&GlbLampKind::ReverseR));
        assert!(probe.has_exterior_interior);

        // Reject asymmetric 6-wheel axle & unsupported Wheel6.
        let mut bad_scene = scene.clone();
        bad_scene.nodes[4].local_matrix = trans_col4([1.05, -2.0, 0.55]); // Wheel3 Y mismatch
        assert!(probe_glb_vehicle_geometry(&bad_scene, 1.0, [0.0; 3]).is_err());

        let mut bad8 = scene;
        bad8.roots.push(bad8.nodes.len());
        bad8.nodes.push(GltfNode {
            name: "Wheel6".to_owned(),
            mesh: None,
            children: Vec::new(),
            local_matrix: trans_col4([-1.0, -3.0, 0.55]),
            local_det_negative: false,
        });
        assert!(probe_glb_vehicle_geometry(&bad8, 1.0, [0.0; 3]).is_err());
    }

    #[test]
    fn utf8_cyrillic_display_name_wheel_aliases_and_strict_6wheel_zero_y_symmetry() {
        let ini = "[VEHICLE]\nschema_version = 1\ninherit = Kamaz\ncategory = tractor\ndisplay_name = КамАЗ-54115\n";
        let m = VehicleModManifest::parse_ini("kamaz_54115", ini).expect("UTF-8 Cyrillic manifest");
        assert_eq!(m.display_name, "КамАЗ-54115");

        assert_eq!(parse_vehicle_wheel_slot("WheelFL.001").unwrap(), Some(0));
        assert_eq!(parse_vehicle_wheel_slot("Wheel_RR2.002").unwrap(), Some(5));
        assert!(parse_vehicle_wheel_slot("Wheel6").is_err());
        assert!(is_exterior_interior_node_name("Exterior_Interior"));
        assert!(is_exterior_interior_node_name("CabLOD1"));

        // Exact PhysBody_Construct parity: Wheel0.y == 0.0 and Wheel1.y == 0.005 MUST fail!
        let bad_zero_y = [
            GlbWheelProbe {
                slot: 0,
                hub_pos: [-1.0, 0.0, 0.5],
                radius: 0.5,
            },
            GlbWheelProbe {
                slot: 1,
                hub_pos: [1.0, 0.005, 0.5],
                radius: 0.5,
            },
            GlbWheelProbe {
                slot: 2,
                hub_pos: [-1.0, -1.5, 0.5],
                radius: 0.5,
            },
            GlbWheelProbe {
                slot: 3,
                hub_pos: [1.0, -1.5, 0.5],
                radius: 0.5,
            },
            GlbWheelProbe {
                slot: 4,
                hub_pos: [-1.0, -2.8, 0.5],
                radius: 0.5,
            },
            GlbWheelProbe {
                slot: 5,
                hub_pos: [1.0, -2.8, 0.5],
                radius: 0.5,
            },
        ];
        assert!(validate_wheel_layout(&bad_zero_y).is_err());
    }
}
