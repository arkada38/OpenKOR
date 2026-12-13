//! Pure-Rust textual `.tch` vehicle and trashbox catalog parser.
//!
//! Implements retail `CarTypes_Read` and `ObjTypes_Read`
//! directly over [`openkor_vfs::Vfs`] without requiring `qhdll.dll`
//! or writing `vehicle.tech` cache files on disk, while supporting arbitrary
//! counts beyond the legacy 80 vehicle-type and 35 scenery-model ceilings.

use std::collections::BTreeMap;
use std::fmt;

use openkor_formats::cp1251::{decode_cp1251, encode_cp1251};
use openkor_formats::ini::IniDocument;
use openkor_math::Mat3x4;
use openkor_physics::drivetrain::{cruise_gear, cruise_ratio, top_speed_ratio};
use openkor_vfs::{Vfs, VfsError, normalize_separators};

use crate::catalog::{
    CarCatalog, CarModelCatalog, CarModelDesc, CarTypeCatalog, CarTypeRecord,
    compute_object_bbox_inertia, finalize_object_planes_and_shadow,
};
use crate::startup::{ini_read_int, is_c_space, parse_c_strtol_exact};
use crate::v3;
use crate::weather::{parse_c_atof, parse_c_atoi};

/// Retail sentinel string used for omitted `.tch` list / cockpit entries.
const NO_MORE_SENTINEL: &str = "ThereIsNoMoreAnything";

/// Retail vehicle class INI sections in exact `CarTypeRecord::category` order (`0..=5`).
const VEHICLE_CLASS_SECTIONS: [&[u8]; 6] = [
    b"CARS",
    b"LORRIES",
    b"TRACTORS",
    b"SEMI-TRAILERS",
    b"TRAILERS",
    b"HELICOPTERS",
];

/// Retail `[TECH%02d]` trashbox category bases and inclusive upper bounds
/// .
///
/// Categories `0..=5` (`TECH01..TECH90`) provide 90 scenery slots with full
/// `car_type_number`/`car_type_from_number` resource-row mapping (`201..=290`).
/// Categories `6..=7` (`TECH91..TECH100`, `TECH101..`) are loaded for name
/// lookup without colliding with helicopter resource row `300`.
const TRASH_CATEGORY_RANGES: [(i32, i32); 8] = [
    (0, 30),
    (30, 40),
    (40, 50),
    (50, 60),
    (60, 80),
    (80, 90),
    (90, 100),
    (100, 1000),
];

// Retail constants decoded directly from .
const INV_SIXTY_F32: f32 = f32::from_bits(0x3c88_8889); // = 1/60
const GEAR_DECAY_F64: f64 = f64::from_bits(0x3fe6_db6d_b6db_6db7); // = 5/7
const INV_THREE_F32: f32 = f32::from_bits(0x3eaa_aaab); // = 1/3
const ENGINE_BRAKE_RATIO_F64: f64 = f64::from_bits(0x3fc9_9999_9999_999a); // = 0.2
const MILLI_F32: f32 = f32::from_bits(0x3a83_126f); // = 0.001
const TACH_SCALE_REV_F32: f32 = f32::from_bits(0x3fd5_5555); // = 100/60
const DEG_TO_RAD_F64: f64 = f64::from_bits(0x3f91_df46_9d35_3918); // = 3.1415926/180
const KMPH_TO_MPS_F64: f64 = f64::from_bits(0x3fd1_c71c_71c7_1c72); // = 10/36
const BBOX_LO_INIT: f32 = 10_000.0;
const BBOX_HI_INIT: f32 = -10_000.0;
const MAX_COLLISION_PLANES: usize = 20;

const DEFAULT_CAB_FRONT_WINDOW: [f32; 4] = [
    f32::from_bits(1_068_205_343),
    f32::from_bits(1_066_275_963),
    f32::from_bits(1_072_902_963),
    f32::from_bits(3_206_293_750),
];

const DEFAULT_DRIVERS_NECK_ANGLES: [f32; 7] = [70.0, 20.0, 10.0, 0.0, -10.0, -20.0, -70.0];

/// Typed errors returned while parsing textual `.tch` catalog files.
#[derive(Debug, Clone, PartialEq)]
pub enum TchError {
    Io {
        path: String,
        message: String,
    },
    EmptyCatalog {
        path: String,
    },
    MissingKey {
        file: String,
        section: String,
        key: String,
    },
    InvalidNumber {
        file: String,
        section: String,
        key: String,
        token: String,
    },
    PartialRsCorners {
        file: String,
        section: String,
        count: usize,
    },
    TrashBboxTooSmall {
        file: String,
        section: String,
        dx: f32,
        dy: f32,
        dz: f32,
    },
}

impl fmt::Display for TchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "failed to read .tch '{path}': {message}"),
            Self::EmptyCatalog { path } => {
                write!(f, ".tch '{path}' defines zero vehicles and zero trashboxes")
            }
            Self::MissingKey { file, section, key } => {
                write!(f, "{file}-[{section}]: required key '{key}' is missing")
            }
            Self::InvalidNumber {
                file,
                section,
                key,
                token,
            } => write!(
                f,
                "{file}-[{section}]-{key}: invalid numeric token '{token}'"
            ),
            Self::PartialRsCorners {
                file,
                section,
                count,
            } => write!(
                f,
                "{file}-[{section}]: number of rs0..rs3 entries is less than 4 ({count})"
            ),
            Self::TrashBboxTooSmall {
                file,
                section,
                dx,
                dy,
                dz,
            } => write!(
                f,
                "{file}-[{section}]: trashbox bounding box extent < 1.0 (x={dx}, y={dy}, z={dz})"
            ),
        }
    }
}

impl std::error::Error for TchError {}

/// Loads both vehicle types and `[TECH%02d]` trashbox models from a master `.tch`
/// file via [`Vfs`].
///
/// Returns `Err(TchError::EmptyCatalog)` if the master `.tch` defines neither
/// vehicles nor `[TECH%02d]` scenery models. Partial `.tch` files (vehicles-only
/// or scenery-only) succeed with the omitted half left empty so callers can
/// optionally merge stock `vehicle.tech` records.
pub fn load_catalog_from_tch(vfs: &dyn Vfs, master_path: &str) -> Result<CarCatalog, TchError> {
    let mut cache = TchDocCache::new(vfs, master_path);
    let master_norm = normalize_tch_path(master_path);
    cache.ensure_loaded(&master_norm)?;

    let types = parse_vehicle_types(&master_norm, &mut cache)?;
    let master_doc = cache.get_loaded(&master_norm);
    let models = parse_trash_models(master_doc, &master_norm)?;

    if types.active_count() == 0 && models.active_count() == 0 {
        return Err(TchError::EmptyCatalog {
            path: master_path.to_owned(),
        });
    }

    Ok(CarCatalog { types, models })
}

// ---------------------------------------------------------------------------
// VFS sub-.tch resolution & deterministic BTreeMap cache

fn normalize_tch_path(raw: &str) -> String {
    let mut s = normalize_separators(raw.trim());
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_owned();
    }
    s
}

fn parent_dir(norm_path: &str) -> &str {
    match norm_path.rfind('/') {
        Some(idx) => &norm_path[..idx],
        None => "",
    }
}

struct TchDocCache<'a> {
    vfs: &'a dyn Vfs,
    master_dir: String,
    docs: BTreeMap<String, IniDocument>,
}

impl<'a> TchDocCache<'a> {
    fn new(vfs: &'a dyn Vfs, master_path: &str) -> Self {
        let norm = normalize_tch_path(master_path);
        Self {
            vfs,
            master_dir: parent_dir(&norm).to_owned(),
            docs: BTreeMap::new(),
        }
    }

    fn ensure_loaded(&mut self, norm_path: &str) -> Result<String, TchError> {
        let key = norm_path.to_ascii_lowercase();
        if !self.docs.contains_key(&key) {
            let bytes = self.vfs.read(norm_path).map_err(|e| TchError::Io {
                path: norm_path.to_owned(),
                message: e.to_string(),
            })?;
            self.docs.insert(key.clone(), IniDocument::parse(&bytes));
        }
        Ok(key)
    }

    fn get_loaded(&self, norm_path: &str) -> &IniDocument {
        self.docs
            .get(&norm_path.to_ascii_lowercase())
            .expect("document must be loaded first")
    }

    fn load_sub_file(&mut self, raw_sub_path: &str) -> Result<(String, &IniDocument), TchError> {
        let norm_sub = normalize_tch_path(raw_sub_path);
        if !self.master_dir.is_empty() {
            let joined = format!("{}/{norm_sub}", self.master_dir);
            let joined_key = joined.to_ascii_lowercase();
            if self.docs.contains_key(&joined_key) {
                return Ok((joined, self.docs.get(&joined_key).expect("present")));
            }
            match self.vfs.read(&joined) {
                Ok(bytes) => {
                    self.docs
                        .insert(joined_key.clone(), IniDocument::parse(&bytes));
                    return Ok((joined, self.docs.get(&joined_key).expect("just inserted")));
                }
                Err(VfsError::NotFound(_)) => {}
                Err(e) => {
                    return Err(TchError::Io {
                        path: joined,
                        message: e.to_string(),
                    });
                }
            }
        }
        let key = self.ensure_loaded(&norm_sub)?;
        Ok((norm_sub, self.docs.get(&key).expect("just loaded")))
    }
}

// ---------------------------------------------------------------------------
// Retail INI token readers

fn read_f32(doc: &IniDocument, section: &[u8], key: &[u8], default: f64) -> f32 {
    let Some(raw) = doc.get_bytes(section, key) else {
        return default as f32;
    };
    let truncated = &raw[..raw.len().min(95)];
    if truncated.is_empty() || truncated[0] == b'N' {
        return default as f32;
    }
    parse_c_atof(truncated) as f32
}

fn read_string(doc: &IniDocument, section: &[u8], key: &[u8], max_len: usize) -> Option<String> {
    let raw = doc.get_bytes(section, key)?;
    let truncated = &raw[..raw.len().min(max_len)];
    Some(decode_cp1251(truncated))
}

fn parse_c_strtod_exact(word: &[u8]) -> Option<f64> {
    let s = core::str::from_utf8(word).ok()?;
    let v = s.parse::<f64>().ok()?;
    if v.is_finite() { Some(v) } else { None }
}

/// Parses up to `N` whitespace-separated tokens matching.
/// Returns `Ok((true, ...))` when key exists and is neither empty nor `"off"`.
fn read_array<T: Copy, const N: usize>(
    doc: &IniDocument,
    file: &str,
    section: &[u8],
    key: &[u8],
    defaults: [T; N],
    parse_tok: impl Fn(&[u8]) -> Option<T>,
) -> Result<(bool, [T; N]), TchError> {
    let mut out = defaults;
    let Some(line) = doc.get_bytes(section, key) else {
        return Ok((false, out));
    };
    if line.is_empty() || line == b"off" {
        return Ok((false, out));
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
        let Some(v) = parse_tok(word) else {
            return Err(TchError::InvalidNumber {
                file: file.to_owned(),
                section: decode_cp1251(section),
                key: decode_cp1251(key),
                token: decode_cp1251(word),
            });
        };
        *slot = v;
    }
    Ok((true, out))
}

fn read_f32_array<const N: usize>(
    doc: &IniDocument,
    file: &str,
    section: &[u8],
    key: &[u8],
    defaults: [f32; N],
) -> Result<(bool, [f32; N]), TchError> {
    read_array(doc, file, section, key, defaults, |w| {
        parse_c_strtod_exact(w).map(|v| v as f32)
    })
}

fn read_i32_array<const N: usize>(
    doc: &IniDocument,
    file: &str,
    section: &[u8],
    key: &[u8],
    defaults: [i32; N],
) -> Result<(bool, [i32; N]), TchError> {
    read_array(doc, file, section, key, defaults, parse_c_strtol_exact)
}

fn read_vec3(
    doc: &IniDocument,
    file: &str,
    section: &[u8],
    key: &[u8],
    default: [f32; 3],
) -> Result<(bool, [f32; 3]), TchError> {
    read_f32_array::<3>(doc, file, section, key, default)
}

fn normalize_or_zero(v: [f32; 3]) -> [f32; 3] {
    let len = v3(v).length() as f32;
    if len > 0.0 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        v
    }
}

fn copy_cp1251_cstr<const N: usize>(text: &str) -> [u8; N] {
    let mut out = [0u8; N];
    let encoded = encode_cp1251(text);
    let len = encoded.len().min(N.saturating_sub(1));
    out[..len].copy_from_slice(&encoded[..len]);
    out
}

// ---------------------------------------------------------------------------
// Vehicle types loader ( / `CarTypes_Read`)

struct VehicleEntryRef {
    category: i32,
    section: String,
    sub_file: String,
}

fn parse_vehicle_types(
    master_path: &str,
    cache: &mut TchDocCache<'_>,
) -> Result<CarTypeCatalog, TchError> {
    let mut entries: Vec<VehicleEntryRef> = Vec::new();
    let mut type_groups = [0_i32; 8];

    {
        let master_doc = cache.get_loaded(master_path);
        for (cat_idx, &class_sec) in VEHICLE_CLASS_SECTIONS.iter().enumerate() {
            type_groups[cat_idx + 1] = entries.len() as i32;
            let mut num = 1usize;
            loop {
                let veh_key = format!("{num}veh");
                let Some(sec_name) = read_string(master_doc, class_sec, veh_key.as_bytes(), 29)
                else {
                    break;
                };
                if sec_name.is_empty() || sec_name == NO_MORE_SENTINEL {
                    break;
                }
                let tch_key = format!("{num}tch");
                let sub_file = master_doc
                    .get_bytes(class_sec, tch_key.as_bytes())
                    .map(decode_cp1251)
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_default();
                entries.push(VehicleEntryRef {
                    category: cat_idx as i32,
                    section: sec_name,
                    sub_file,
                });
                num += 1;
            }
        }
    }

    let total = entries.len() as i32;
    type_groups[0] = total;
    type_groups[7] = total;

    let mut records = Vec::with_capacity(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        let is_car_class = (idx as i32) >= type_groups[1] && (idx as i32) < type_groups[2];
        let rec = if entry.sub_file.is_empty() {
            let doc = cache.get_loaded(master_path);
            parse_one_vehicle(
                doc,
                master_path,
                &entry.section,
                entry.category,
                is_car_class,
            )?
        } else {
            let (resolved_file, doc) = cache.load_sub_file(&entry.sub_file)?;
            parse_one_vehicle(
                doc,
                &resolved_file,
                &entry.section,
                entry.category,
                is_car_class,
            )?
        };
        records.push(rec);
    }

    Ok(CarTypeCatalog {
        type_groups,
        records,
        cache_valid: true,
    })
}

fn parse_one_vehicle(
    doc: &IniDocument,
    file: &str,
    section_name: &str,
    category: i32,
    is_car_class: bool,
) -> Result<CarTypeRecord, TchError> {
    let sec = encode_cp1251(section_name);
    let mut rec = CarTypeRecord {
        ini_path_2212: file.to_owned(),
        section_name_2242: section_name.to_owned(),
        tech_name: section_name.to_owned(),
        category,
        ..CarTypeRecord::default()
    };

    // --- Scalar mass, wheel, aero, engine, gearbox ---
    rec.mass_96 = read_f32(doc, &sec, b"mass", 1000.0);
    rec.max_torque = read_f32(doc, &sec, b"maxrotmomentum", 500.0);
    rec.engine_param_200 = read_f32(doc, &sec, b"breakpower", 6000.0);
    rec.wheel_radius = read_f32(doc, &sec, b"rwheel", 0.3);
    rec.wheel_param_104 = read_f32(doc, &sec, b"rwheel1", 0.3);
    rec.susp_184 = read_f32(doc, &sec, b"front_wheel_thickness", 0.2);
    rec.susp_188 = read_f32(doc, &sec, b"rear_wheel_thickness", 0.4);
    rec.roll_speed_factor = read_f32(doc, &sec, b"air_press_coeff", 0.3);
    rec.air_drag = read_f32(doc, &sec, b"air_resist_coeff", 0.3);
    rec.drag_param_180 = read_f32(doc, &sec, b"air_side_resist_coeff", 0.8);
    rec.torque_rpm = read_f32(doc, &sec, b"tach_with_max_power", 1200.0) * INV_SIXTY_F32;
    rec.final_drive = read_f32(doc, &sec, b"rear_axle_coeff", 5.0);
    rec.gear_ratio[0] = read_f32(doc, &sec, b"reverse_trans_coeff", -4.0);
    rec.gear_ratio[1] = 0.0;

    rec.gear_count = 1;
    for i in 2..15 {
        let key = format!("gear_trans_coeff{}", i - 1);
        let val = read_f32(doc, &sec, key.as_bytes(), -100.0);
        if val < -99.0 {
            rec.gear_ratio[i] = (f64::from(rec.gear_ratio[i - 1]) * GEAR_DECAY_F64) as f32;
            if rec.gear_count == 1 {
                rec.gear_count = (i as i32).min(11);
            }
        } else {
            rec.gear_ratio[i] = val;
        }
    }

    // --- Fuel & drivetrain performance calculation chain ---
    rec.fuel_coeff_12 = read_f32(
        doc,
        &sec,
        b"tank",
        f64::from(rec.max_torque * INV_THREE_F32),
    );
    rec.fuel_coeff_16 = read_f32(doc, &sec, b"fuelTimeEndurance", 1200.0);
    rec.engine_brake = ((f64::from(rec.max_torque) * ENGINE_BRAKE_RATIO_F64)
        / f64::from(rec.torque_rpm + rec.torque_rpm)) as f32;

    let cg1 = cruise_gear(&rec.drivetrain_spec(), rec.mass_96, rec.gear_count);
    rec.cruise_speed_128 = cg1.speed;
    rec.cruise_rpm_136 = cg1.rpm;
    rec.cruise_throttle_140 = cg1.throttle;
    if cg1.entry_valid {
        rec.gear_count = cg1.gear;
    }

    rec.top_param_168 = read_f32(doc, &sec, b"kilometrage", 50.0);
    let base_cons = rec.mass_96 * MILLI_F32;
    let fuel_cons = read_f32(doc, &sec, b"fuelConsumption", f64::from(base_cons * 10.0));
    rec.load_mass_160 = fuel_cons / 10.0;
    let default_tank2 = rec.load_mass_160 * rec.top_param_168;
    rec.fuel_coeff_12 = read_f32(doc, &sec, b"tank", f64::from(default_tank2));

    let num = rec.cruise_throttle_140 * rec.fuel_coeff_12;
    let den = (rec.load_mass_160 * rec.cruise_speed_128 * MILLI_F32)
        / (rec.cruise_rpm_136 / rec.torque_rpm);
    rec.fuel_coeff_16 = num / den;

    let tsr = top_speed_ratio(&rec.drivetrain_spec(), rec.mass_96);
    rec.fuel_factor = tsr.ratio as f32;
    rec.top_speed_124 = tsr.speed;
    rec.top_rpm_132 = tsr.rpm;
    rec.top_gear_148 = tsr.gear;
    if let Some(inv) = tsr.inverse {
        rec.top_inv_164 = inv;
    }

    let cr = cruise_ratio(&rec.drivetrain_spec(), rec.mass_96, 0);
    rec.load_mass_160 = cr.ratio as f32;
    rec.cruise_speed_128 = cr.speed;
    rec.cruise_rpm_136 = cr.rpm;
    rec.cruise_throttle_140 = cr.throttle;
    if cr.entry_valid {
        rec.cruise_gear_152 = cr.gear;
    }
    if let Some(inv) = cr.inverse {
        rec.top_param_168 = inv;
    }

    rec.top_ratio_120 = (rec.top_inv_164 * 1000.0) / rec.top_speed_124;
    rec.cruise_ratio_116 = (rec.top_param_168 * 1000.0) / rec.cruise_speed_128;

    // --- Driver view, inertia, wheel corners & suspension ---
    rec.cg_offset_396 = read_vec3(doc, file, &sec, b"OV", [0.0, 0.0, 0.5])?.1;
    let tang_deg = read_f32(doc, &sec, b"tangViewer", -0.125);
    rec.cg_pitch_408 = (f64::from(tang_deg) * DEG_TO_RAD_F64) as f32;
    rec.inertia_412 = read_vec3(doc, file, &sec, b"I", [500.0, 200.0, 500.0])?.1;

    let rs_defaults = [
        [-0.6_f32, 1.0, -0.15],
        [0.6, 1.0, -0.15],
        [-0.6, -1.0, -0.15],
        [0.6, -1.0, -0.15],
    ];
    let rs_keys: [&[u8]; 4] = [b"rs0", b"rs1", b"rs2", b"rs3"];
    let mut rs_present = 0usize;
    for i in 0..4 {
        let (ok, v) = read_vec3(doc, file, &sec, rs_keys[i], rs_defaults[i])?;
        rec.wheel_mounts_424[i] = v;
        if ok {
            rs_present += 1;
        }
    }
    if rs_present > 0 && rs_present < 4 {
        return Err(TchError::PartialRsCorners {
            file: file.to_owned(),
            section: section_name.to_owned(),
            count: rs_present,
        });
    }
    rec.has_corners_712 = i32::from(rs_present == 4);

    rec.susp_travel_748 = read_f32_array(doc, file, &sec, b"suspension", [0.3; 8])?.1;
    rec.susp_min_716 = [0.0; 8];
    rec.wheel_stiffness_780 = read_f32_array(doc, file, &sec, b"ks", [12_500.0; 8])?.1;
    rec.wheel_damping_812 = read_f32_array(doc, file, &sec, b"cs", [1.0; 8])?.1;

    let rubber = read_f32(doc, &sec, b"rubber_collision_coeff", 0.5);
    rec.steer_param_864 = if !(0.0..=1.0).contains(&rubber) {
        0.2
    } else {
        rubber
    };
    let slide = read_f32(doc, &sec, b"slide_collision_coeff", 0.5);
    rec.steer_param_868 = if !(0.0..=1.0).contains(&slide) {
        0.5
    } else {
        slide
    };

    rec.wheel_drive_flags = read_i32_array(doc, file, &sec, b"driving_wheels", [1; 8])?.1;
    rec.wheel_brake_flags = read_i32_array(doc, file, &sec, b"touching_road_wheels", [1; 8])?.1;
    rec.wheel_steer_flags = read_i32_array(
        doc,
        file,
        &sec,
        b"steering_wheels",
        [1, 1, 0, 0, 0, 0, 0, 0],
    )?
    .1;

    // --- CenterMassInB3D (mandatory), collision center/radius, economy, hitches ---
    let (has_cm, cm_pos) = read_vec3(doc, file, &sec, b"CenterMassInB3D", [0.0; 3])?;
    if !has_cm {
        return Err(TchError::MissingKey {
            file: file.to_owned(),
            section: section_name.to_owned(),
            key: "CenterMassInB3D".to_owned(),
        });
    }
    let init_mat = Mat3x4::translation(v3(cm_pos));
    rec.init_mat = init_mat.m;
    rec.init_inv_mat = init_mat.inverse().m;
    rec.has_init_pos_860 = 1;

    rec.hull_center_848 = read_vec3(doc, file, &sec, b"CollisionCenter", [0.0; 3])?.1;
    rec.mass_scale_844 = read_f32(doc, &sec, b"CollisionRadius", 1.0);
    rec.int_params_1988[0] = ini_read_int(doc, &sec, b"horse_power", 150);
    rec.int_params_1988[1] = ini_read_int(doc, &sec, b"price", 10_000);
    rec.short_param_1996 = read_i16(doc, &sec, b"glowwing", 1);

    let low_saddle = read_vec3(doc, file, &sec, b"lowSaddle", [0.0, -2.0, 0.0])?.1;
    rec.tractor_pt = [low_saddle[0], low_saddle[1], low_saddle[2] - 0.3];
    let top_saddle = read_vec3(doc, file, &sec, b"topSaddle", [0.0, 2.0, -1.0])?.1;
    rec.trailer_pt = [top_saddle[0], top_saddle[1], top_saddle[2] - 0.3];
    rec.hitch_z = read_f32(doc, &sec, b"shiftSaddle", 0.0);
    rec.hitch_aux_a = read_vec3(doc, file, &sec, b"TowHook", [0.0, -3.0, 0.0])?.1;
    rec.hitch_aux_b = read_vec3(doc, file, &sec, b"Coupler", [0.0, 2.0, 0.0])?.1;
    rec.hitch_len_2052 = read_f32(doc, &sec, b"CouplerLength", 2.0);

    // --- Collision corners, AABB, outer_radius ---
    for i in 0..4 {
        let key = format!("Corner_Mark_W{}", i + 1);
        let (ok, p) = read_vec3(doc, file, &sec, key.as_bytes(), [0.0; 3])?;
        if !ok {
            break;
        }
        rec.pts_4[i] = p;
        rec.num_pts_4 += 1;
    }
    for i in 0..20 {
        let key = format!("Corner_Mark_{}", i + 1);
        let (ok, p) = read_vec3(doc, file, &sec, key.as_bytes(), [0.0; 3])?;
        if !ok {
            break;
        }
        rec.pts_a[i] = p;
        rec.num_pts_a += 1;
    }
    for i in 0..20 {
        let key = format!("AddColPnts{i}");
        let (ok, p) = read_vec3(doc, file, &sec, key.as_bytes(), [0.0; 3])?;
        if !ok {
            break;
        }
        rec.pts_b[i] = p;
        rec.num_pts_b += 1;
    }

    let mut lo = [BBOX_LO_INIT; 3];
    let mut hi = [BBOX_HI_INIT; 3];
    let mut outer_radius = 0.0_f32;
    for p in &rec.pts_a[..rec.num_pts_a as usize] {
        for c in 0..3 {
            if p[c] < lo[c] {
                lo[c] = p[c];
            }
            if p[c] > hi[c] {
                hi[c] = p[c];
            }
        }
        let d = [
            p[0] - rec.hull_center_848[0],
            p[1] - rec.hull_center_848[1],
            p[2] - rec.hull_center_848[2],
        ];
        let l = v3(d).length() as f32;
        if l > outer_radius {
            outer_radius = l;
        }
    }
    rec.bbox_size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    rec.bbox_max = hi;
    rec.bbox_min = lo;
    rec.outer_radius = outer_radius;

    // --- Cargo / body dimensions ---
    if is_car_class {
        rec.base_cost = read_f32(doc, &sec, b"cargo_and_body_pick_load", 500.0);
        rec.cargo_center_288 = cm_pos;
        rec.cargo_mass_276 = rec.mass_96 * MILLI_F32;
        rec.capacity = read_f32(
            doc,
            &sec,
            b"body_height",
            f64::from(rec.bbox_size[2] * INV_THREE_F32),
        );
        rec.price_per_cap = read_f32(
            doc,
            &sec,
            b"body_square",
            f64::from(rec.bbox_size[1] * rec.bbox_size[0] * INV_THREE_F32),
        );
    } else {
        rec.base_cost = read_f32(doc, &sec, b"cargo_and_body_pick_load", 6000.0);
        rec.cargo_center_288 = read_vec3(doc, file, &sec, b"center_of_cargo_bottom", [0.0; 3])?.1;
        rec.cargo_mass_276 = read_f32(doc, &sec, b"body_mass", 1000.0);
        rec.capacity = read_f32(doc, &sec, b"body_height", 2.0);
        rec.price_per_cap = read_f32(doc, &sec, b"body_square", 10.0);
    }

    // --- Collision planes (explicit or pure-Rust convex hull) ---
    let mut explicit_planes = Vec::new();
    for i in 0..MAX_COLLISION_PLANES {
        let key = format!("CollisionPlane{i}");
        let (ok, pl) = read_f32_array(doc, file, &sec, key.as_bytes(), [1.0; 4])?;
        if !ok {
            break;
        }
        explicit_planes.push(pl);
    }
    let planes = if !explicit_planes.is_empty() {
        explicit_planes
    } else {
        let mut hull_pts = Vec::with_capacity((rec.num_pts_a + rec.num_pts_b) as usize);
        hull_pts.extend_from_slice(&rec.pts_a[..rec.num_pts_a as usize]);
        hull_pts.extend_from_slice(&rec.pts_b[..rec.num_pts_b as usize]);
        build_convex_hull_planes(&hull_pts)
    };
    let mut inner_radius = rec.outer_radius;
    for (dst, &pl) in rec.planes.iter_mut().zip(planes.iter()) {
        *dst = pl;
        let w = -pl[3];
        let d = [
            pl[0] * w - rec.hull_center_848[0],
            pl[1] * w - rec.hull_center_848[1],
            pl[2] * w - rec.hull_center_848[2],
        ];
        let l = v3(d).length() as f32;
        if l < inner_radius {
            inner_radius = l;
        }
    }
    rec.num_planes = planes.len() as i32;
    rec.inner_radius = inner_radius;

    // --- Cameras, exhaust smoke, flame, lamps ---
    for i in 0..5 {
        let key = format!("tvCameraPosition{}", i + 1);
        let (ok, p) = read_vec3(doc, file, &sec, key.as_bytes(), [0.0; 3])?;
        if !ok {
            break;
        }
        rec.points[i] = p;
        rec.num_points += 1;
    }
    rec.point_neg1 = read_vec3(doc, file, &sec, b"tvCameraRightConer", [0.0; 3])?.1;

    rec.cam_lamp_vecs_1856[0] = read_vec3(doc, file, &sec, b"SmokePosition", [0.0, 0.0, 20.0])?.1;
    let smoke_dir1 = read_vec3(doc, file, &sec, b"SmokeDirection", [-1.0, 0.0, 0.0])?.1;
    rec.cam_lamp_vecs_1856[2] = read_vec3(doc, file, &sec, b"SmokePosition2", [0.0, 0.0, 20.0])?.1;
    let smoke_dir2 = read_vec3(doc, file, &sec, b"SmokeDirection2", smoke_dir1)?.1;
    rec.cam_lamp_vecs_1856[1] = normalize_or_zero(smoke_dir1);
    rec.cam_lamp_vecs_1856[3] = normalize_or_zero(smoke_dir2);
    rec.cam_lamp_vecs_1856[4] = read_vec3(doc, file, &sec, b"flame_place", [0.0; 3])?.1;
    rec.cam_lamp_vecs_1856[5] = read_vec3(doc, file, &sec, b"Fara_FL", [0.0; 3])?.1;
    rec.cam_lamp_vecs_1856[6] = read_vec3(doc, file, &sec, b"Fara_FR", [0.0; 3])?.1;
    rec.cam_lamp_vecs_1856[7] = read_vec3(doc, file, &sec, b"Fara_BLs", [0.0; 3])?.1;
    // Retail swaps `Fara_BL` (+1964, slot 9) and `Fara_BRs` (+1952, slot 8).
    rec.cam_lamp_vecs_1856[9] = read_vec3(doc, file, &sec, b"Fara_BL", [0.0; 3])?.1;
    rec.cam_lamp_vecs_1856[8] = read_vec3(doc, file, &sec, b"Fara_BRs", [0.0; 3])?.1;
    rec.cam_lamp_vecs_1856[10] = read_vec3(doc, file, &sec, b"Fara_BR", [0.0; 3])?.1;

    // --- Node prefixes, cockpit, gauges, windows, neck, lamp cones, trailer_type ---
    let prefix = read_string(doc, &sec, b"prefix", 28)
        .filter(|s| !s.is_empty() && s != NO_MORE_SENTINEL)
        .or_else(|| {
            read_string(doc, &sec, b"car_node", 28)
                .filter(|s| !s.is_empty() && s != NO_MORE_SENTINEL)
        })
        .ok_or_else(|| TchError::MissingKey {
            file: file.to_owned(),
            section: section_name.to_owned(),
            key: "prefix/car_node".to_owned(),
        })?;
    rec.name_698166 = prefix.clone();
    rec.type_name = prefix.clone();
    rec.cab_cl_name = read_string(doc, &sec, b"prefixCab", 28)
        .filter(|s| !s.is_empty())
        .unwrap_or(prefix);
    rec.extra_name_2152 = read_string(doc, &sec, b"cockpit_space", 28)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| NO_MORE_SENTINEL.to_owned());

    let tach = read_f32_array(doc, file, &sec, b"TachScale", [50.0, 240.0])?.1;
    rec.gauge_params_2056[2] = tach[0] * TACH_SCALE_REV_F32;
    rec.gauge_params_2056[3] = (f64::from(tach[1]) * DEG_TO_RAD_F64) as f32;

    let speed = read_f32_array(doc, file, &sec, b"SpeedScale", [100.0, 240.0])?.1;
    rec.gauge_params_2056[0] = (f64::from(speed[0]) * KMPH_TO_MPS_F64) as f32;
    rec.gauge_params_2056[1] = (f64::from(speed[1]) * DEG_TO_RAD_F64) as f32;

    let fuel = read_f32_array(doc, file, &sec, b"FuelScale", [1.0, 90.0])?.1;
    rec.gauge_params_2056[4] = if fuel[0] != 0.0 {
        ((1.0 / f64::from(fuel[0])) * f64::from(fuel[1]) * DEG_TO_RAD_F64) as f32
    } else {
        0.0
    };

    let cab_r = read_f32_array(doc, file, &sec, b"CabRWindow", [1.75, 2.0, 5.0])?.1;
    rec.gauge_params_2056[5..8].copy_from_slice(&cab_r);
    let cab_l = read_f32_array(doc, file, &sec, b"CabLWindow", [1.75, 0.5, 5.0])?.1;
    rec.gauge_params_2056[8..11].copy_from_slice(&cab_l);
    let cab_f = read_f32_array(doc, file, &sec, b"CabFrontWindow", DEFAULT_CAB_FRONT_WINDOW)?.1;
    rec.gauge_params_2056[11..15].copy_from_slice(&cab_f);
    let neck = read_f32_array(
        doc,
        file,
        &sec,
        b"Drivers_neck_Angles",
        DEFAULT_DRIVERS_NECK_ANGLES,
    )?
    .1;
    rec.gauge_params_2056[15..22].copy_from_slice(&neck);

    let fara_dir = read_f32_array(doc, file, &sec, b"Fara_Dir", [0.0, 0.0])?.1;
    let fwd_rot = Mat3x4::rotation_z((f64::from(fara_dir[0]) * DEG_TO_RAD_F64) as f32);
    // Row-vector `(0, 1, 0) * rotation_z(a)` -> row 1 (`[-sin a, cos a, 0]`).
    rec.fwd_dir_2380 = [fwd_rot.m[3], fwd_rot.m[4], fwd_rot.m[5]];
    let back_rot = Mat3x4::rotation_z((f64::from(fara_dir[1]) * DEG_TO_RAD_F64) as f32);
    // Row-vector `(0, -1, 0) * rotation_z(b)` -> `-row 1` (`[sin b, -cos b, 0]`).
    rec.back_dir_2392 = [-back_rot.m[3], -back_rot.m[4], -back_rot.m[5]];

    rec.tail_params_2404 = read_f32_array(doc, file, &sec, b"Fara_Width", [0.3, 0.2, 0.2])?.1;

    rec.fuel_flag = if category == 3 || category == 4 {
        let tt = read_string(doc, &sec, b"trailer_type", 29).unwrap_or_default();
        if tt.eq_ignore_ascii_case("platform") {
            2
        } else if tt.eq_ignore_ascii_case("tank") {
            3
        } else {
            1
        }
    } else {
        0
    };

    Ok(rec)
}

fn read_i16(doc: &IniDocument, section: &[u8], key: &[u8], default: i16) -> i16 {
    let Some(raw) = doc.get_bytes(section, key) else {
        return default;
    };
    let truncated = &raw[..raw.len().min(95)];
    if truncated.is_empty() || truncated[0] == b'N' {
        return default;
    }
    parse_c_atoi(truncated).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

// ---------------------------------------------------------------------------
// Trashbox / scenery models loader ( / `ObjTypes_Read`)

fn parse_trash_models(
    master_doc: &IniDocument,
    master_path: &str,
) -> Result<CarModelCatalog, TchError> {
    let mut records: Vec<CarModelDesc> = Vec::new();
    let mut obj_groups = [0_i32; 8];

    for (cat_idx, &(base, max_num)) in TRASH_CATEGORY_RANGES.iter().enumerate() {
        let mut idx = 1_i32;
        while base + idx <= max_num {
            let tech_num = base + idx;
            let section_name = format!("TECH{tech_num:02}");
            let sec = section_name.as_bytes();
            let mass = read_f32(master_doc, sec, b"mass", -1000.0);
            if mass < 0.0 {
                break;
            }
            let desc = parse_one_trash_model(
                master_doc,
                master_path,
                &section_name,
                tech_num,
                cat_idx as i32,
                mass,
            )?;
            records.push(desc);
            idx += 1;
        }
        if cat_idx <= 5 {
            let count = records.len() as i32;
            for slot in &mut obj_groups[(cat_idx + 2)..8] {
                *slot = count;
            }
        }
    }
    obj_groups[0] = records.len() as i32;

    Ok(CarModelCatalog {
        obj_groups,
        records,
    })
}

fn parse_one_trash_model(
    doc: &IniDocument,
    file: &str,
    section_name: &str,
    tech_num: i32,
    cat_idx: i32,
    mass: f32,
) -> Result<CarModelDesc, TchError> {
    let sec = section_name.as_bytes();
    let class_name = format!("Class_trash_box{tech_num:02}");
    let name = read_string(doc, sec, b"node", 19)
        .filter(|s| !s.is_empty() && s != "off")
        .unwrap_or_else(|| format!("AnmObj02{tech_num:02}"));

    let cm_pos = read_vec3(doc, file, sec, b"CenterMassInB3D", [0.0; 3])?.1;
    let init_mat = Mat3x4::translation(v3(cm_pos));
    let base_mat = init_mat.inverse();

    let center = read_vec3(doc, file, sec, b"CollisionCenter", [0.0; 3])?.1;
    let model_param = read_f32(doc, sec, b"CollisionRadius", 1.0);
    let mut inertia = read_vec3(doc, file, sec, b"I", [500.0, 200.0, 500.0])?.1;

    let mut pts_a = [[0.0_f32; 3]; 20];
    let mut num_pts_a = 0_i32;
    for (i, slot) in pts_a.iter_mut().enumerate() {
        let key = format!("Corner_Mark_{}", i + 1);
        let (ok, p) = read_vec3(doc, file, sec, key.as_bytes(), [0.0; 3])?;
        if !ok {
            break;
        }
        *slot = p;
        num_pts_a += 1;
    }

    // Retail checks `cat_idx + 2 == 5` -> `cat_idx == 3` (`TECH51..60`) skips bbox/inertia.
    let (bbox_size, bbox_max, bbox_min, outer_radius, num_pts_b, pts_b) =
        match compute_object_bbox_inertia(&pts_a[..num_pts_a as usize], center, mass, cat_idx) {
            Ok(Some(geom)) => {
                inertia = geom.inertia;
                (
                    geom.bbox_size,
                    geom.bbox_max,
                    geom.bbox_min,
                    geom.outer_radius,
                    geom.num_pts_b,
                    geom.pts_b,
                )
            }
            Ok(None) => ([0.0; 3], [0.0; 3], [0.0; 3], 0.0, 0, [[0.0; 3]; 4]),
            Err(err) => {
                return Err(TchError::TrashBboxTooSmall {
                    file: file.to_owned(),
                    section: section_name.to_owned(),
                    dx: err.dx,
                    dy: err.dy,
                    dz: err.dz,
                });
            }
        };

    let mut explicit_planes = Vec::new();
    for i in 0..MAX_COLLISION_PLANES {
        let key = format!("CollisionPlane{i}");
        let (ok, pl) = read_f32_array(doc, file, sec, key.as_bytes(), [1.0; 4])?;
        if !ok {
            break;
        }
        explicit_planes.push(pl);
    }
    let plane_list = if !explicit_planes.is_empty() {
        explicit_planes
    } else {
        build_convex_hull_planes(&pts_a[..num_pts_a as usize])
    };
    let mut planes = [[0.0_f32; 4]; 20];
    for (dst, &pl) in planes.iter_mut().zip(plane_list.iter()) {
        *dst = pl;
    }
    let num_planes = plane_list.len() as i32;

    let damp_raw = read_f32(doc, sec, b"rubber_collision_coeff", 0.5);
    let texture_bytes = doc.get_int(sec, b"texture_Bytes", 0);
    let shadow_bytes = doc
        .get_bytes(sec, b"circular_shadow")
        .map(|b| &b[..b.len().min(29)])
        .unwrap_or(b"");
    let phase2 = finalize_object_planes_and_shadow(
        &planes[..num_planes as usize],
        center,
        outer_radius,
        damp_raw,
        shadow_bytes,
    );

    Ok(CarModelDesc {
        raw_name: copy_cp1251_cstr::<35>(&name),
        raw_class_name: copy_cp1251_cstr::<37>(&class_name),
        name,
        class_name,
        init_mat: init_mat.m,
        base_mat: base_mat.m,
        inertia,
        center,
        mass,
        model_param_bits: model_param.to_bits(),
        damp_param_bits: phase2.damp_param.to_bits(),
        pts_a,
        bbox_size,
        bbox_max,
        bbox_min,
        num_pts_a,
        num_pts_b,
        pts_b,
        planes,
        num_planes,
        outer_radius,
        inner_radius: phase2.inner_radius,
        texture_bytes,
        shadow_kind: phase2.shadow_kind,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust 3D convex-hull half-space plane generator (replaces `qhdll.dll`)

#[derive(Clone, Copy)]
struct Vec3d([f64; 3]);

impl Vec3d {
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
        ])
    }

    fn dot(self, rhs: Self) -> f64 {
        self.0[0] * rhs.0[0] + self.0[1] * rhs.0[1] + self.0[2] * rhs.0[2]
    }

    fn cross(self, rhs: Self) -> Self {
        Self([
            self.0[1] * rhs.0[2] - self.0[2] * rhs.0[1],
            self.0[2] * rhs.0[0] - self.0[0] * rhs.0[2],
            self.0[0] * rhs.0[1] - self.0[1] * rhs.0[0],
        ])
    }

    fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

#[derive(Clone, Copy)]
struct HullFace {
    verts: [usize; 3],
    normal: Vec3d,
    d: f64,
    area: f64,
}

fn make_outward_face(
    pts: &[Vec3d],
    a: usize,
    b: usize,
    c: usize,
    interior: Vec3d,
) -> Option<HullFace> {
    let ab = pts[b].sub(pts[a]);
    let ac = pts[c].sub(pts[a]);
    let raw_n = ab.cross(ac);
    let len = raw_n.norm();
    if len <= 1e-12 || !len.is_finite() {
        return None;
    }
    let mut normal = Vec3d([raw_n.0[0] / len, raw_n.0[1] / len, raw_n.0[2] / len]);
    let mut verts = [a, b, c];
    let mut d = -normal.dot(pts[a]);
    if normal.dot(interior) + d > 0.0 {
        normal = Vec3d([-normal.0[0], -normal.0[1], -normal.0[2]]);
        d = -d;
        verts.swap(1, 2);
    }
    Some(HullFace {
        verts,
        normal,
        d,
        area: 0.5 * len,
    })
}

/// Builds a directed face `(a, b, c)` without flipping winding; returns `None`
/// if degenerate or if `interior` is not strictly behind the face plane.
fn make_directed_face(
    pts: &[Vec3d],
    a: usize,
    b: usize,
    c: usize,
    interior: Vec3d,
) -> Option<HullFace> {
    let raw_n = pts[b].sub(pts[a]).cross(pts[c].sub(pts[a]));
    let len = raw_n.norm();
    if len <= 1e-12 || !len.is_finite() {
        return None;
    }
    let normal = Vec3d([raw_n.0[0] / len, raw_n.0[1] / len, raw_n.0[2] / len]);
    let d = -normal.dot(pts[a]);
    if normal.dot(interior) + d >= -1e-12 {
        return None;
    }
    Some(HullFace {
        verts: [a, b, c],
        normal,
        d,
        area: 0.5 * len,
    })
}

fn aabb_planes(pts: &[Vec3d]) -> Vec<[f32; 4]> {
    if pts.is_empty() {
        return Vec::new();
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for c in 0..3 {
            lo[c] = lo[c].min(p.0[c]);
            hi[c] = hi[c].max(p.0[c]);
        }
    }
    if !(0..3).any(|c| hi[c] > lo[c]) {
        return Vec::new();
    }
    vec![
        [1.0, 0.0, 0.0, -(hi[0] as f32)],
        [-1.0, 0.0, 0.0, lo[0] as f32],
        [0.0, 1.0, 0.0, -(hi[1] as f32)],
        [0.0, -1.0, 0.0, lo[1] as f32],
        [0.0, 0.0, 1.0, -(hi[2] as f32)],
        [0.0, 0.0, -1.0, lo[2] as f32],
    ]
}

/// Builds up to 20 outward-facing unit-normal collision half-space planes
/// (`n · x + d <= 0` for all input points) using deterministic `f64`
/// incremental 3D convex hull, falling back to 6 point-derived AABB planes when
/// vertices are coplanar or degenerate.
#[must_use]
pub fn build_convex_hull_planes(points: &[[f32; 3]]) -> Vec<[f32; 4]> {
    let mut pts: Vec<Vec3d> = Vec::with_capacity(points.len());
    for &p in points {
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let cand = Vec3d([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
        if !pts.iter().any(|&q| cand.sub(q).norm_sq() < 1e-10) {
            pts.push(cand);
        }
    }
    if pts.is_empty() {
        return Vec::new();
    }
    if pts.len() < 4 {
        return aabb_planes(&pts);
    }

    // 1. Pick maximal-distance pair (i0, i1).
    let (mut i0, mut i1) = (0usize, 1usize);
    let mut best_d2 = -1.0_f64;
    for a in 0..pts.len() {
        for b in (a + 1)..pts.len() {
            let d2 = pts[b].sub(pts[a]).norm_sq();
            if d2 > best_d2 {
                best_d2 = d2;
                i0 = a;
                i1 = b;
            }
        }
    }
    if best_d2 <= 1e-12 {
        return aabb_planes(&pts);
    }

    // 2. Pick point i2 farthest from line (i0, i1).
    let line = pts[i1].sub(pts[i0]);
    let mut i2 = None;
    let mut best_area2 = 1e-12_f64;
    for (idx, &p) in pts.iter().enumerate() {
        if idx == i0 || idx == i1 {
            continue;
        }
        let a2 = line.cross(p.sub(pts[i0])).norm_sq();
        if a2 > best_area2 {
            best_area2 = a2;
            i2 = Some(idx);
        }
    }
    let Some(i2) = i2 else {
        return aabb_planes(&pts);
    };

    // 3. Pick point i3 farthest from plane (i0, i1, i2).
    let base_n = line.cross(pts[i2].sub(pts[i0]));
    let base_len = base_n.norm();
    let mut i3 = None;
    let mut best_dist = 1e-9_f64;
    for (idx, &p) in pts.iter().enumerate() {
        if idx == i0 || idx == i1 || idx == i2 {
            continue;
        }
        let dist = base_n.dot(p.sub(pts[i0])).abs() / base_len;
        if dist > best_dist {
            best_dist = dist;
            i3 = Some(idx);
        }
    }
    let Some(i3) = i3 else {
        return aabb_planes(&pts);
    };

    let centroid = Vec3d([
        0.25 * (pts[i0].0[0] + pts[i1].0[0] + pts[i2].0[0] + pts[i3].0[0]),
        0.25 * (pts[i0].0[1] + pts[i1].0[1] + pts[i2].0[1] + pts[i3].0[1]),
        0.25 * (pts[i0].0[2] + pts[i1].0[2] + pts[i2].0[2] + pts[i3].0[2]),
    ]);

    let mut faces: Vec<HullFace> = Vec::new();
    for (a, b, c) in [(i0, i1, i2), (i0, i1, i3), (i0, i2, i3), (i1, i2, i3)] {
        if let Some(f) = make_outward_face(&pts, a, b, c, centroid) {
            faces.push(f);
        }
    }
    if faces.len() < 4 {
        return aabb_planes(&pts);
    }

    // 4. Quickhull farthest-point expansion with manifold horizon repair.
    let mut visited = vec![false; pts.len()];
    visited[i0] = true;
    visited[i1] = true;
    visited[i2] = true;
    visited[i3] = true;

    loop {
        let mut next_pt = None;
        let mut best_outside = 1e-7_f64;
        for (p_idx, &p) in pts.iter().enumerate() {
            if visited[p_idx] {
                continue;
            }
            let max_dist = faces
                .iter()
                .map(|f| f.normal.dot(p) + f.d)
                .fold(f64::NEG_INFINITY, f64::max);
            if max_dist > best_outside {
                best_outside = max_dist;
                next_pt = Some(p_idx);
            }
        }
        let Some(p_idx) = next_pt else {
            break;
        };
        visited[p_idx] = true;
        let p = pts[p_idx];

        let mut visible: Vec<bool> = faces.iter().map(|f| f.normal.dot(p) + f.d > 1e-7).collect();

        // Expand `visible` until every horizon triangle `(u, v, p_idx)` is strictly
        // outward and non-degenerate, keeping the hull closed and manifold under f32 noise.
        let new_faces = loop {
            let mut vis_edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            for (f, &is_vis) in faces.iter().zip(visible.iter()) {
                if !is_vis {
                    continue;
                }
                for e in 0..3 {
                    let u = f.verts[e];
                    let v = f.verts[(e + 1) % 3];
                    *vis_edges.entry((u, v)).or_insert(0) += 1;
                }
            }
            let horizon: Vec<(usize, usize)> = vis_edges
                .keys()
                .copied()
                .filter(|&(u, v)| !vis_edges.contains_key(&(v, u)))
                .collect();

            let mut built = Vec::with_capacity(horizon.len());
            let mut expanded = false;
            for &(u, v) in &horizon {
                if let Some(f) = make_directed_face(&pts, u, v, p_idx, centroid) {
                    built.push(f);
                } else {
                    for (fi, f) in faces.iter().enumerate() {
                        if visible[fi] {
                            continue;
                        }
                        if (0..3).any(|e| f.verts[e] == v && f.verts[(e + 1) % 3] == u) {
                            visible[fi] = true;
                            expanded = true;
                        }
                    }
                }
            }
            if !expanded {
                break built;
            }
        };

        let mut next_faces = Vec::with_capacity(faces.len() + new_faces.len());
        for (f, &is_vis) in faces.iter().zip(visible.iter()) {
            if !is_vis {
                next_faces.push(*f);
            }
        }
        next_faces.extend(new_faces);
        faces = next_faces;
    }

    // 5. Merge coplanar faces and tighten `d = -max_q (n · q)` strictly.
    let mut merged: Vec<(Vec3d, f64, f64)> = Vec::new(); // (normal, d, total_area)
    for f in &faces {
        if let Some(existing) = merged
            .iter_mut()
            .find(|(n, d, _)| n.dot(f.normal) > 0.9999 && (*d - f.d).abs() < 1e-4)
        {
            existing.2 += f.area;
        } else {
            merged.push((f.normal, f.d, f.area));
        }
    }

    let mut planes_with_area: Vec<([f32; 4], f64)> = merged
        .into_iter()
        .map(|(n, _, area)| {
            let max_proj = pts
                .iter()
                .map(|&q| n.dot(q))
                .fold(f64::NEG_INFINITY, f64::max);
            let pl = [
                n.0[0] as f32,
                n.0[1] as f32,
                n.0[2] as f32,
                (-max_proj) as f32,
            ];
            (pl, area)
        })
        .collect();

    if planes_with_area.is_empty() {
        return aabb_planes(&pts);
    }

    if planes_with_area.len() > MAX_COLLISION_PLANES {
        planes_with_area.sort_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| {
                let ka = a.0.map(f32::to_bits);
                let kb = b.0.map(f32::to_bits);
                ka.cmp(&kb)
            })
        });
        planes_with_area.truncate(MAX_COLLISION_PLANES);
    }

    planes_with_area.into_iter().map(|(pl, _)| pl).collect()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use openkor_vfs::{HostFs, MemoryVfs};

    use super::*;
    use crate::catalog::{CarTypeCatalog, TrashBoxKind};
    use crate::ids::ModelId;

    fn minimal_vehicle_section(name: &str, extra: &str) -> String {
        format!(
            "[{name}]\n\
             prefix={name}\n\
             CenterMassInB3D=0.0 0.0 0.5\n\
             Corner_Mark_1=-1.0 -2.0 0.0\n\
             Corner_Mark_2=1.0 -2.0 0.0\n\
             Corner_Mark_3=1.0 2.0 0.0\n\
             Corner_Mark_4=-1.0 2.0 0.0\n\
             Corner_Mark_5=-1.0 -2.0 1.5\n\
             Corner_Mark_6=1.0 -2.0 1.5\n\
             Corner_Mark_7=1.0 2.0 1.5\n\
             Corner_Mark_8=-1.0 2.0 1.5\n\
             {extra}\n"
        )
    }

    fn put(vfs: &MemoryVfs, path: &str, data: &[u8]) {
        if let Some(idx) = path.rfind('/') {
            vfs.create_dir_all(&path[..idx]).expect("create parent dir");
        }
        vfs.write(path, data).expect("write memory vfs");
    }

    #[test]
    fn parses_master_and_sub_tch_across_all_classes_and_trashboxes() {
        let vfs = MemoryVfs::new();
        let master = "\
[WHAT]
what=tech
[CARS]
1veh=MyCar
1tch=subs\\car.tch
[LORRIES]
1veh=MyLorry
[TRACTORS]
1veh=MyTractor
[SEMI-TRAILERS]
1veh=MySemi
[TRAILERS]
1veh=MyTrailer
[HELICOPTERS]
1veh=MyCopter

[MyLorry]
prefix=LorryNode
prefixCab=LorryCab
cockpit_space=LorryCockpit
CenterMassInB3D=0 0.2 0.8
mass=7200
maxrotmomentum=2250
breakpower=36000
rear_axle_coeff=5.29
tach_with_max_power=1200
gear_trans_coeff1=7.44
gear_trans_coeff2=4.1
gear_trans_coeff3=2.29
gear_trans_coeff4=1.47
gear_trans_coeff5=1.0
Fara_FL=-0.8 2.5 0.6
Fara_FR=0.8 2.5 0.6
Fara_BLs=-0.7 -2.5 0.5
Fara_BL=-0.6 -2.5 0.4
Fara_BRs=0.7 -2.5 0.5
Fara_BR=0.6 -2.5 0.4
Fara_Dir=10 -15
SmokeDirection=0 2 0
SmokeDirection2=# 0 3
TachScale=60 270
SpeedScale=120 240
FuelScale=2 90
driving_wheels=0 # 1 1 0 0 0 0
Corner_Mark_1=-1.2 -3.5 0.0
Corner_Mark_2=1.2 -3.5 0.0
Corner_Mark_3=1.2 3.5 0.0
Corner_Mark_4=-1.2 3.5 0.0
Corner_Mark_5=-1.2 -3.5 2.5
Corner_Mark_6=1.2 -3.5 2.5
Corner_Mark_7=1.2 3.5 2.5
Corner_Mark_8=-1.2 3.5 2.5

[MyTractor]
car_node=TractorNode
CenterMassInB3D=0 0 1
lowSaddle=0 -1.5 1.0
topSaddle=0 2.0 1.2

[MySemi]
prefix=SemiNode
CenterMassInB3D=0 0 1
trailer_type=platform

[MyTrailer]
prefix=TrlNode
CenterMassInB3D=0 0 1
trailer_type=tank

[MyCopter]
prefix=K50Node
CenterMassInB3D=0 0 1

[TECH01]
mass=1200
CenterMassInB3D=0 0 0.5
Corner_Mark_1=-1 -2 0
Corner_Mark_2=1 -2 0
Corner_Mark_3=1 2 0
Corner_Mark_4=-1 2 0
Corner_Mark_5=-1 -2 1.5
Corner_Mark_6=1 -2 1.5
Corner_Mark_7=1 2 1.5
Corner_Mark_8=-1 2 1.5
circular_shadow=Y
texture_Bytes=4096

[TECH81]
node=Tree_Fir
mass=300
CenterMassInB3D=0 0 2
Corner_Mark_1=-1 -1 0
Corner_Mark_2=1 -1 0
Corner_Mark_3=1 1 0
Corner_Mark_4=-1 1 0
Corner_Mark_5=-1 -1 4
Corner_Mark_6=1 -1 4
Corner_Mark_7=1 1 4
Corner_Mark_8=-1 1 4
";
        let sub_car = "\
[MyCar]
prefix=CarNode
CenterMassInB3D=0 0 0.4
mass=1500
Corner_Mark_1=-0.9 -2.0 0.0
Corner_Mark_2=0.9 -2.0 0.0
Corner_Mark_3=0.9 2.0 0.0
Corner_Mark_4=-0.9 2.0 0.0
Corner_Mark_5=-0.9 -2.0 1.4
Corner_Mark_6=0.9 -2.0 1.4
Corner_Mark_7=0.9 2.0 1.4
Corner_Mark_8=-0.9 2.0 1.4
";
        put(&vfs, "mods/truck2.tch", master.as_bytes());
        put(&vfs, "mods/subs/car.tch", sub_car.as_bytes());

        let cat = load_catalog_from_tch(&vfs, "mods/truck2.tch").expect("parse tch");
        assert_eq!(cat.types.type_groups, [6, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(cat.types.active_count(), 6);
        assert_eq!(cat.types.records[0].type_name, "CarNode");
        assert_eq!(cat.types.records[0].base_cost, 500.0); // [CARS] default
        assert!((cat.types.records[0].cargo_mass_276 - 1.5).abs() < 1e-5);

        let lorry = &cat.types.records[1];
        assert_eq!(lorry.name_698166, "LorryNode");
        assert_eq!(lorry.type_name, "LorryNode");
        assert_eq!(lorry.cab_cl_name, "LorryCab");
        assert_eq!(lorry.extra_name_2152, "LorryCockpit");
        assert_eq!(lorry.base_cost, 6000.0); // non-[CARS] default
        assert_eq!(lorry.wheel_drive_flags, [0, 1, 1, 1, 0, 0, 0, 0]);
        // Retail Fara_BL / Fara_BRs slot swap
        assert_eq!(lorry.cam_lamp_vecs_1856[7], [-0.7, -2.5, 0.5]); // Fara_BLs
        assert_eq!(lorry.cam_lamp_vecs_1856[8], [0.7, -2.5, 0.5]); // Fara_BRs
        assert_eq!(lorry.cam_lamp_vecs_1856[9], [-0.6, -2.5, 0.4]); // Fara_BL
        assert_eq!(lorry.cam_lamp_vecs_1856[10], [0.6, -2.5, 0.4]); // Fara_BR
        assert!((lorry.cam_lamp_vecs_1856[1][1] - 1.0).abs() < 1e-6); // normalized SmokeDirection
        assert!((lorry.cam_lamp_vecs_1856[3][2] - 1.0).abs() < 1e-6); // normalized SmokeDirection2 (# kept 0)
        // Fara_Dir=10 -15 -> rotation_z on (0, +1, 0) and (0, -1, 0)
        let rad10 = (10.0_f64 * DEG_TO_RAD_F64) as f32;
        let rad_m15 = (-15.0_f64 * DEG_TO_RAD_F64) as f32;
        assert!((lorry.fwd_dir_2380[0] - (-rad10.sin())).abs() < 1e-5);
        assert!((lorry.fwd_dir_2380[1] - rad10.cos()).abs() < 1e-5);
        assert!((lorry.back_dir_2392[0] - rad_m15.sin()).abs() < 1e-5);
        assert!((lorry.back_dir_2392[1] - (-rad_m15.cos())).abs() < 1e-5);
        assert_eq!(lorry.num_planes, 6);
        assert!(lorry.inner_radius >= 0.0 && lorry.inner_radius <= lorry.outer_radius);

        let tractor = &cat.types.records[2];
        assert_eq!(tractor.type_name, "TractorNode");
        assert_eq!(tractor.tractor_pt, [0.0, -1.5, 0.7]);
        assert_eq!(tractor.trailer_pt[0], 0.0);
        assert_eq!(tractor.trailer_pt[1], 2.0);
        assert!((tractor.trailer_pt[2] - 0.9).abs() < 1e-6);
        assert_eq!(tractor.extra_name_2152, NO_MORE_SENTINEL);

        assert_eq!(cat.types.records[3].fuel_flag, 2); // platform
        assert_eq!(cat.types.records[4].fuel_flag, 3); // tank
        assert_eq!(cat.types.records[5].fuel_flag, 0); // helicopter

        // Trashboxes: TECH01 in cat 0, TECH81 in cat 5
        assert_eq!(cat.models.obj_groups, [2, 0, 1, 1, 1, 1, 1, 2]);
        assert_eq!(cat.models.records[0].name, "AnmObj0201");
        assert_eq!(cat.models.records[0].class_name, "Class_trash_box01");
        assert_eq!(cat.models.records[0].shadow_kind, 2); // Y
        assert_eq!(cat.models.records[0].texture_bytes, 4096);
        assert_eq!(cat.models.records[0].num_planes, 6);
        assert_eq!(cat.models.records[1].name, "Tree_Fir");
        assert_eq!(cat.models.type_number(0), 1);
        assert_eq!(cat.models.type_number(1), 81);
        assert_eq!(cat.models.type_from_number(81), 1);
        assert_eq!(cat.models.classify_trash_kind(0), TrashBoxKind::Car);
        assert_eq!(cat.models.classify_trash_kind(1), TrashBoxKind::None);
    }

    #[test]
    fn retail_vehicle_tech_drivetrain_fuel_chain_matches_gazelle_and_strailer() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("vehicle.tech").is_file() {
            return;
        }
        let host_fs = HostFs::with_root(&game_dir);
        let raw = host_fs.read("vehicle.tech").expect("read vehicle.tech");
        let stock = CarTypeCatalog::parse_vehicle_tech(&raw).expect("parse vehicle.tech");

        let gazelle_stock = &stock.records[0];
        let strailer_stock = &stock.records[42];

        // Reconstruct Gazelle & STrailerP drivetrain keys from stock record into a `.tch`.
        let tch = format!(
            "[WHAT]\nwhat=tech\n[CARS]\n1veh=Gazelle\n[SEMI-TRAILERS]\n1veh=STrailerP\n\
             [Gazelle]\n\
             prefix=Gazelle\n\
             CenterMassInB3D=0 0 0\n\
             mass={}\n\
             maxrotmomentum={}\n\
             breakpower={}\n\
             rwheel={}\n\
             rwheel1={}\n\
             air_press_coeff={}\n\
             air_resist_coeff={}\n\
             air_side_resist_coeff={}\n\
             tach_with_max_power={}\n\
             rear_axle_coeff={}\n\
             reverse_trans_coeff={}\n\
             gear_trans_coeff1={}\n\
             gear_trans_coeff2={}\n\
             gear_trans_coeff3={}\n\
             gear_trans_coeff4={}\n\
             gear_trans_coeff5={}\n\
             fuelConsumption=11\n\
             tank={}\n\
             [STrailerP]\n\
             prefix=STrailerP\n\
             CenterMassInB3D=0 0 0\n\
             mass={}\n\
             maxrotmomentum={}\n\
             breakpower={}\n\
             rwheel={}\n\
             rear_axle_coeff={}\n\
             reverse_trans_coeff={}\n\
             trailer_type=platform\n",
            gazelle_stock.mass_96,
            gazelle_stock.max_torque,
            gazelle_stock.engine_param_200,
            gazelle_stock.wheel_radius,
            gazelle_stock.wheel_param_104,
            gazelle_stock.roll_speed_factor,
            gazelle_stock.air_drag,
            gazelle_stock.drag_param_180,
            gazelle_stock.torque_rpm * 60.0,
            gazelle_stock.final_drive,
            gazelle_stock.gear_ratio[0],
            gazelle_stock.gear_ratio[2],
            gazelle_stock.gear_ratio[3],
            gazelle_stock.gear_ratio[4],
            gazelle_stock.gear_ratio[5],
            gazelle_stock.gear_ratio[6],
            gazelle_stock.fuel_coeff_12,
            strailer_stock.mass_96,
            strailer_stock.max_torque,
            strailer_stock.engine_param_200,
            strailer_stock.wheel_radius,
            strailer_stock.final_drive,
            strailer_stock.gear_ratio[0],
        );

        let vfs = MemoryVfs::new();
        put(&vfs, "truck2.tch", tch.as_bytes());
        let parsed = load_catalog_from_tch(&vfs, "truck2.tch").expect("parse parity tch");

        let g = &parsed.types.records[0];
        assert_eq!(g.gear_count, gazelle_stock.gear_count);
        assert_eq!(g.top_gear_148, gazelle_stock.top_gear_148);
        assert_eq!(g.cruise_gear_152, gazelle_stock.cruise_gear_152);
        assert!((g.fuel_coeff_12 - gazelle_stock.fuel_coeff_12).abs() < 1e-4);
        assert!((g.fuel_coeff_16 - gazelle_stock.fuel_coeff_16).abs() < 1e-2);
        assert!((g.fuel_factor - gazelle_stock.fuel_factor).abs() < 1e-4);
        assert!((g.load_mass_160 - gazelle_stock.load_mass_160).abs() < 1e-4);
        assert!((g.top_speed_124 - gazelle_stock.top_speed_124).abs() < 1e-3);
        assert!((g.cruise_speed_128 - gazelle_stock.cruise_speed_128).abs() < 1e-3);
        assert!((g.top_inv_164 - gazelle_stock.top_inv_164).abs() < 1e-3);
        assert!((g.top_param_168 - gazelle_stock.top_param_168).abs() < 1e-3);
        assert!((g.top_ratio_120 - gazelle_stock.top_ratio_120).abs() < 1e-2);
        assert!((g.cruise_ratio_116 - gazelle_stock.cruise_ratio_116).abs() < 1e-2);

        let s = &parsed.types.records[1];
        assert_eq!(s.gear_count, 2);
        assert_eq!(s.top_gear_148, 0);
        assert_eq!(s.cruise_gear_152, 0);
        assert_eq!(s.fuel_coeff_12, 100.0);
        assert!(s.fuel_coeff_16.is_nan());
        assert!(s.top_ratio_120.is_nan());
        assert!(s.cruise_ratio_116.is_infinite() && s.cruise_ratio_116.is_sign_positive());
        assert_eq!(s.top_param_168, 50.0);
        assert_eq!(s.fuel_flag, 2);
    }

    #[test]
    fn exceeds_80_vehicles_and_35_scenery_models_without_truncation() {
        let mut text = String::from("[WHAT]\nwhat=tech\n[CARS]\n");
        for i in 1..=90 {
            text.push_str(&format!("{i}veh=ModCar{i}\n"));
        }
        for i in 1..=90 {
            text.push_str(&minimal_vehicle_section(&format!("ModCar{i}"), ""));
        }
        // 30 in cat 0 (TECH01..30) + 15 in cat 4 (TECH61..75) = 45 models within TECH01..TECH90
        for num in (1..=30).chain(61..=75) {
            text.push_str(&format!(
                "[TECH{num:02}]\n\
                 node=Scenery{num:02}\n\
                 mass=500\n\
                 Corner_Mark_1=-1 -1 0\n\
                 Corner_Mark_2=1 -1 0\n\
                 Corner_Mark_3=1 1 0\n\
                 Corner_Mark_4=-1 1 0\n\
                 Corner_Mark_5=-1 -1 2\n\
                 Corner_Mark_6=1 -1 2\n\
                 Corner_Mark_7=1 1 2\n\
                 Corner_Mark_8=-1 1 2\n"
            ));
        }

        let vfs = MemoryVfs::new();
        put(&vfs, "truck2.tch", text.as_bytes());
        let cat = load_catalog_from_tch(&vfs, "truck2.tch").expect("parse expanded tch");

        assert_eq!(cat.types.active_count(), 90);
        assert_eq!(cat.types.find_by_name("ModCar90"), Some(89));
        assert_eq!(cat.models.active_count(), 45);
        assert_eq!(cat.models.obj_groups, [45, 0, 30, 30, 30, 30, 45, 45]);
        assert_eq!(cat.models.find_by_name("Scenery75"), Some(44));
        assert_eq!(cat.models.type_number(44), 75);
        assert_eq!(cat.models.type_from_number(75), 44);
        let mid = ModelId::from_catalog(44).expect("extended ModelId 44");
        assert_eq!(
            cat.models
                .records
                .get(mid.catalog_index().expect("index 44"))
                .map(|m| m.name.as_str()),
            Some("Scenery75")
        );
    }

    #[test]
    fn convex_hull_generates_outward_planes_and_handles_coplanar_and_explicit() {
        // Octahedron (8 faces)
        let octa = [
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -2.0],
        ];
        let planes = build_convex_hull_planes(&octa);
        assert_eq!(planes.len(), 8);
        for pl in &planes {
            let nlen = (pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]).sqrt();
            assert!((nlen - 1.0).abs() < 1e-5);
            for p in &octa {
                let signed = pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3];
                assert!(signed <= 1e-4, "vertex outside hull plane: {signed}");
            }
        }

        // Coplanar quad on z=0 falls back cleanly to 6 AABB planes
        let quad = [
            [-1.0, -2.0, 0.0],
            [1.0, -2.0, 0.0],
            [1.0, 2.0, 0.0],
            [-1.0, 2.0, 0.0],
        ];
        let quad_planes = build_convex_hull_planes(&quad);
        assert_eq!(quad_planes.len(), 6);
        for pl in &quad_planes {
            assert!(pl.iter().all(|v| v.is_finite()));
            for p in &quad {
                let signed = pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3];
                assert!(signed <= 1e-4);
            }
        }

        // Explicit CollisionPlane0..1 preserved verbatim over convex hull
        let vfs = MemoryVfs::new();
        let tch = format!(
            "[CARS]\n1veh=Expl\n{}",
            minimal_vehicle_section(
                "Expl",
                "CollisionPlane0=0 0 1 -1.5\nCollisionPlane1=0 0 -1 0\n"
            )
        );
        put(&vfs, "t.tch", tch.as_bytes());
        let cat = load_catalog_from_tch(&vfs, "t.tch").expect("parse explicit planes");
        assert_eq!(cat.types.records[0].num_planes, 2);
        assert_eq!(cat.types.records[0].planes[0], [0.0, 0.0, 1.0, -1.5]);
        assert_eq!(cat.types.records[0].planes[1], [0.0, 0.0, -1.0, 0.0]);
    }

    #[test]
    fn error_paths_return_typed_errors() {
        // 1. Empty catalog
        let vfs = MemoryVfs::new();
        put(&vfs, "empty.tch", b"[WHAT]\nwhat=tech\n");
        assert!(matches!(
            load_catalog_from_tch(&vfs, "empty.tch"),
            Err(TchError::EmptyCatalog { .. })
        ));

        // 2. Missing CenterMassInB3D
        put(&vfs, "nocm.tch", b"[CARS]\n1veh=V1\n[V1]\nprefix=V1\n");
        assert!(matches!(
            load_catalog_from_tch(&vfs, "nocm.tch"),
            Err(TchError::MissingKey { ref key, .. }) if key == "CenterMassInB3D"
        ));

        // 3. Partial rs0..rs3
        put(
            &vfs,
            "rs.tch",
            b"[CARS]\n1veh=V1\n[V1]\nprefix=V1\nCenterMassInB3D=0 0 0\nrs0=0 0 0\nrs1=1 0 0\n",
        );
        assert!(matches!(
            load_catalog_from_tch(&vfs, "rs.tch"),
            Err(TchError::PartialRsCorners { count: 2, .. })
        ));

        // 4. Missing prefix & car_node
        put(
            &vfs,
            "nopfx.tch",
            b"[CARS]\n1veh=V1\n[V1]\nCenterMassInB3D=0 0 0\n",
        );
        assert!(matches!(
            load_catalog_from_tch(&vfs, "nopfx.tch"),
            Err(TchError::MissingKey { ref key, .. }) if key == "prefix/car_node"
        ));

        // 5. Non-numeric token in array
        put(
            &vfs,
            "badnum.tch",
            b"[CARS]\n1veh=V1\n[V1]\nprefix=V1\nCenterMassInB3D=0 abc 0\n",
        );
        assert!(matches!(
            load_catalog_from_tch(&vfs, "badnum.tch"),
            Err(TchError::InvalidNumber { ref token, .. }) if token == "abc"
        ));

        // 6. Missing sub-.tch file
        put(
            &vfs,
            "missingsub.tch",
            b"[CARS]\n1veh=V1\n1tch=does_not_exist.tch\n",
        );
        assert!(matches!(
            load_catalog_from_tch(&vfs, "missingsub.tch"),
            Err(TchError::Io { .. })
        ));

        // 7. Trashbox bbox < 1.0
        put(
            &vfs,
            "smalltb.tch",
            b"[TECH01]\nmass=100\nCorner_Mark_1=0 0 0\nCorner_Mark_2=0.5 0.5 0.5\n",
        );
        assert!(matches!(
            load_catalog_from_tch(&vfs, "smalltb.tch"),
            Err(TchError::TrashBboxTooSmall { .. })
        ));
    }

    #[test]
    fn group3_trashbox_skips_bbox_inertia_and_cp1251_names_roundtrip() {
        let vfs = MemoryVfs::new();
        let mut raw = Vec::new();
        raw.extend_from_slice(b"[CARS]\n1veh=");
        raw.extend_from_slice(&encode_cp1251("ЗилТест"));
        raw.extend_from_slice(b"\n[");
        raw.extend_from_slice(&encode_cp1251("ЗилТест"));
        raw.extend_from_slice(b"]\nprefix=");
        raw.extend_from_slice(&encode_cp1251("Камаз"));
        raw.extend_from_slice(
            b"\nCenterMassInB3D=0 0 0.5\n\
              [TECH51]\n\
              node=BusProp\n\
              mass=8000\n\
              I=1000 2000 3000\n\
              Corner_Mark_1=-1 -2 0\n\
              Corner_Mark_2=1 -2 0\n\
              Corner_Mark_3=1 2 0\n\
              Corner_Mark_4=-1 2 0\n\
              Corner_Mark_5=-1 -2 3\n\
              Corner_Mark_6=1 -2 3\n\
              Corner_Mark_7=1 2 3\n\
              Corner_Mark_8=-1 2 3\n",
        );
        put(&vfs, "cp1251.tch", &raw);
        let cat = load_catalog_from_tch(&vfs, "cp1251.tch").expect("parse cp1251 + TECH51");
        assert_eq!(cat.types.records[0].tech_name, "ЗилТест");
        assert_eq!(cat.types.records[0].type_name, "Камаз");
        assert_eq!(cat.models.records.len(), 1);
        let bus = &cat.models.records[0];
        assert_eq!(bus.name, "BusProp");
        // Group 3 (TECH51) preserves INI inertia and leaves bbox zeroed while still generating hull planes.
        assert_eq!(bus.inertia, [1000.0, 2000.0, 3000.0]);
        assert_eq!(bus.bbox_size, [0.0; 3]);
        assert_eq!(bus.num_planes, 6);
        assert_eq!(cat.models.classify_trash_kind(0), TrashBoxKind::Bus);
    }

    #[test]
    fn hull_handles_rotated_f32_coplanar_roof_and_20_plane_cap() {
        // 14-point box + sloped roof rotated by an irrational angle in f32 (exercises f32 noise).
        let base_pts: [[f32; 3]; 14] = [
            [-1.2, -3.0, 0.0],
            [1.2, -3.0, 0.0],
            [1.2, 3.0, 0.0],
            [-1.2, 3.0, 0.0],
            [-1.2, -3.0, 1.2],
            [1.2, -3.0, 1.2],
            [1.2, 3.0, 1.2],
            [-1.2, 3.0, 1.2],
            [-1.0, -1.5, 2.2],
            [1.0, -1.5, 2.2],
            [1.0, 1.0, 2.2],
            [-1.0, 1.0, 2.2],
            [0.0, -3.0, 0.6], // mid-face coplanar point
            [0.0, 3.0, 0.6],  // mid-face coplanar point
        ];
        let rot = Mat3x4::rotation_z(0.731_f32).mul_mat(&Mat3x4::rotation_x(0.419_f32));
        let rotated: Vec<[f32; 3]> = base_pts
            .iter()
            .map(|&p| {
                let m = &rot.m;
                [
                    p[0] * m[0] + p[1] * m[3] + p[2] * m[6],
                    p[0] * m[1] + p[1] * m[4] + p[2] * m[7],
                    p[0] * m[2] + p[1] * m[5] + p[2] * m[8],
                ]
            })
            .collect();

        // Test multiple deterministic input orderings (forward, reverse, stride-5 permutation).
        let mut rev = rotated.clone();
        rev.reverse();
        let stride5: Vec<[f32; 3]> = (0..rotated.len())
            .map(|k| rotated[(k * 5) % rotated.len()])
            .collect();

        for perm in [&rotated, &rev, &stride5] {
            let planes = build_convex_hull_planes(perm);
            assert!(
                (8..=12).contains(&planes.len()),
                "expected ~10 hull faces for box+roof, got {}",
                planes.len()
            );
            // Centroid of the rotated mesh must be strictly inside every plane.
            let c = [
                perm.iter().map(|p| p[0]).sum::<f32>() / perm.len() as f32,
                perm.iter().map(|p| p[1]).sum::<f32>() / perm.len() as f32,
                perm.iter().map(|p| p[2]).sum::<f32>() / perm.len() as f32,
            ];
            for pl in &planes {
                assert!(pl[0] * c[0] + pl[1] * c[1] + pl[2] * c[2] + pl[3] < -0.1);
                for p in perm {
                    assert!(pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3] <= 1e-4);
                }
            }
        }

        // >20-face polyhedron (32 Fibonacci sphere points) truncates deterministically to 20 planes.
        let mut sphere_pts = Vec::with_capacity(32);
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        for i in 0..32 {
            let y = 1.0 - (i as f64 / 31.0) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f64;
            sphere_pts.push([(theta.cos() * r) as f32, y as f32, (theta.sin() * r) as f32]);
        }
        let p1 = build_convex_hull_planes(&sphere_pts);
        let p2 = build_convex_hull_planes(&sphere_pts);
        assert_eq!(p1.len(), 20);
        assert_eq!(p1, p2);
        for pl in &p1 {
            for p in &sphere_pts {
                assert!(pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3] <= 1e-4);
            }
        }
    }

    #[test]
    fn long_float_lines_nested_subpaths_root_fallback_and_hex_texture_bytes() {
        let vfs = MemoryVfs::new();
        let long_sub = "vehicles/russian_trucks/kamaz_54115_custom.tch";
        let master = format!(
            "[WHAT]\nwhat=tech\n[CARS]\n\
             1veh=LongSub\n1tch=.//{long_sub}\n\
             2veh=RootSub\n2tch=SHARED\\\\ROOT_CAR.TCH\n\
             [TECH01]\nnode=HexBox\nmass=500\ntexture_Bytes=0x1000\n\
             Corner_Mark_1=-1 -1 0\nCorner_Mark_2=1 1 2\n"
        );
        // 8 scientific-notation floats (> 100 bytes) verifying no 99-byte truncation.
        let long_ks = "1.250000e+04 1.300000e+04 1.350000e+04 1.400000e+04 \
                       1.450000e+04 1.500000e+04 1.550000e+04 1.600000e+04";
        assert!(long_ks.len() > 100);
        let sub_long =
            format!("[LongSub]\nprefix=Kamaz54115\nCenterMassInB3D=0 0 1\nks={long_ks}\n");
        let sub_root = "[RootSub]\nprefix=RootCar\nCenterMassInB3D=0 0 0.5\n";

        put(&vfs, "mods/truck2.tch", master.as_bytes());
        put(&vfs, &format!("mods/{long_sub}"), sub_long.as_bytes());
        put(&vfs, "shared/root_car.tch", sub_root.as_bytes());

        let cat = load_catalog_from_tch(&vfs, "mods/truck2.tch").expect("parse long/nested tch");
        assert_eq!(cat.types.active_count(), 2);
        assert_eq!(cat.types.records[0].type_name, "Kamaz54115");
        assert_eq!(cat.types.records[0].wheel_stiffness_780[7], 16_000.0);
        assert_eq!(cat.types.records[1].type_name, "RootCar");
        assert_eq!(cat.models.records[0].texture_bytes, 0x1000);
    }
}
