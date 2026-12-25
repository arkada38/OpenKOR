//! Typed read-only movable object / scenery car model catalog (`CarModelDesc`,
//! 876 bytes each, 35 slots) and `vehicle.tech` binary object-section decoder.
//!
//! Replaces `VehTech_Load` , `ObjTypes_Read` pure geometry math,
//! `CarType_Number` / `CarType_FromNumber`, `Tb_Kind`, and
//! `Bridge_CarModelIndexByName` with safe, lossless pure Rust.

use std::fmt;

use openkor_formats::cp1251::decode_cp1251;
use openkor_formats::wire::truck::ObjTechSectionHdr;
use openkor_formats::wire::{LeReader, LeWriter, WireCodec, WireError};
use openkor_physics::drivetrain::{
    BestGearResult, CruiseGearResult, CruiseRatioResult, DrivetrainSpec, GEAR_SLOT_COUNT,
    SpeedRatioResult, TopSpeedResult,
};
use openkor_vfs::{Vfs, VfsError};

use crate::v3;

/// Fixed wire size of one `CarTypeRecord` entry in bytes (`0x697868` stride).
pub const CAR_TYPE_RECORD_SIZE: usize = 2416;

/// Fixed number of `CarTypeRecord` slots stored in `vehicle.tech`.
pub const CAR_TYPE_SLOTS: usize = 80;

/// Fixed wire size of one `CarModelDesc` (`ObjectTechRecord`) entry in bytes.
pub const CAR_MODEL_RECORD_SIZE: usize = 876;

/// Fixed number of `CarModelDesc` slots stored in `vehicle.tech`.
pub const CAR_MODEL_SLOTS: usize = 35;

/// Fixed byte offset from the end of `name[name_len]` + `car_type_count * 4`
/// to the `ObjTechSectionHdr` inside `vehicle.tech` (`4 + 40 + 80 * 2416`).
pub const OBJ_TECH_FIXED_OFFSET: usize = 193_324;

/// Retail 1/12 inertia constant (`0x3daaaaab`, `g_ot64daf4`).
const INV_TWELVE_F32: f32 = f32::from_bits(0x3daa_aaab);
/// Retail bbox min sentinel (`+10000.0f`, `0x461C4000`).
const BBOX_LO_INIT: f32 = f32::from_bits(0x461c_4000);
/// Retail bbox max sentinel (`-10000.0f`, `0xC61C4000`).
const BBOX_HI_INIT: f32 = f32::from_bits(0xc61c_4000);
/// Retail fallback damping parameter (`0.2f`, `0x3E4CCCCD`).
const DAMP_FALLBACK: f32 = f32::from_bits(0x3e4c_cccd);

/// Trash-box object classification matching `Tb_Kind` (`src/truck/startup.cpp:1361`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum TrashBoxKind {
    None = -1,
    Car = 0,
    Bus = 1,
    Truck = 2,
}

/// Typed errors returned while decoding `vehicle.tech` object catalog data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogError {
    Io(String),
    InvalidHeader(&'static str),
    BadRecordSize { expected: i32, actual: i32 },
    Truncated { needed: usize, actual: usize },
    Wire(WireError),
}

impl fmt::Display for CatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "catalog I/O error: {msg}"),
            Self::InvalidHeader(msg) => write!(f, "invalid vehicle.tech header: {msg}"),
            Self::BadRecordSize { expected, actual } => {
                write!(f, "bad obj record size: expected {expected}, got {actual}")
            }
            Self::Truncated { needed, actual } => {
                write!(
                    f,
                    "truncated vehicle.tech: needed {needed} bytes, got {actual}"
                )
            }
            Self::Wire(err) => write!(f, "wire decode error: {err}"),
        }
    }
}

impl std::error::Error for CatalogError {}

impl From<VfsError> for CatalogError {
    fn from(err: VfsError) -> Self {
        Self::Io(err.to_string())
    }
}

impl From<WireError> for CatalogError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

fn decode_cstr_cp1251(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    decode_cp1251(&bytes[..end])
}

/// Typed 876-byte movable object / scenery model descriptor (`CarModelDesc`).
///
/// Stores decoded UTF-8 `name` and `class_name` alongside verbatim `raw_name`
/// (`[u8; 35]`) and `raw_class_name` (`[u8; 37]`) so retail `vehicle.tech`
/// entries (which contain non-zero stack bytes after NUL) round-trip
/// bit-identically.
#[derive(Debug, Clone, PartialEq)]
pub struct CarModelDesc {
    pub name: String,
    pub class_name: String,
    pub raw_name: [u8; 35],
    pub raw_class_name: [u8; 37],
    pub init_mat: [f32; 12],
    pub base_mat: [f32; 12],
    pub inertia: [f32; 3],
    pub center: [f32; 3],
    pub mass: f32,
    pub model_param_bits: u32,
    pub damp_param_bits: u32,
    pub pts_a: [[f32; 3]; 20],
    pub bbox_size: [f32; 3],
    pub bbox_max: [f32; 3],
    pub bbox_min: [f32; 3],
    pub num_pts_a: i32,
    pub num_pts_b: i32,
    pub pts_b: [[f32; 3]; 4],
    pub planes: [[f32; 4]; 20],
    pub num_planes: i32,
    pub outer_radius: f32,
    pub inner_radius: f32,
    pub texture_bytes: i32,
    pub shadow_kind: i32,
}

impl CarModelDesc {
    /// Decodes one 876-byte little-endian `CarModelDesc` record.
    pub fn from_wire_bytes(bytes: &[u8; CAR_MODEL_RECORD_SIZE]) -> Result<Self, WireError> {
        let mut r = LeReader::new(bytes);
        let raw_name = r.read_array::<35>()?;
        let raw_class_name = r.read_array::<37>()?;
        let init_mat = r.read_f32_array::<12>()?;
        let base_mat = r.read_f32_array::<12>()?;
        let inertia = r.read_f32_array::<3>()?;
        let center = r.read_f32_array::<3>()?;
        let mass = r.read_f32()?;
        let model_param_bits = r.read_u32()?;
        let damp_param_bits = r.read_u32()?;
        let mut pts_a = [[0.0_f32; 3]; 20];
        for p in &mut pts_a {
            *p = r.read_f32_array::<3>()?;
        }
        let bbox_size = r.read_f32_array::<3>()?;
        let bbox_max = r.read_f32_array::<3>()?;
        let bbox_min = r.read_f32_array::<3>()?;
        let num_pts_a = r.read_i32()?;
        let num_pts_b = r.read_i32()?;
        let mut pts_b = [[0.0_f32; 3]; 4];
        for p in &mut pts_b {
            *p = r.read_f32_array::<3>()?;
        }
        let mut planes = [[0.0_f32; 4]; 20];
        for pl in &mut planes {
            *pl = r.read_f32_array::<4>()?;
        }
        let num_planes = r.read_i32()?;
        let outer_radius = r.read_f32()?;
        let inner_radius = r.read_f32()?;
        let texture_bytes = r.read_i32()?;
        let shadow_kind = r.read_i32()?;
        debug_assert!(r.is_empty());

        Ok(Self {
            name: decode_cstr_cp1251(&raw_name),
            class_name: decode_cstr_cp1251(&raw_class_name),
            raw_name,
            raw_class_name,
            init_mat,
            base_mat,
            inertia,
            center,
            mass,
            model_param_bits,
            damp_param_bits,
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
            inner_radius,
            texture_bytes,
            shadow_kind,
        })
    }

    /// Encodes `self` back into the exact 876-byte little-endian wire layout.
    #[must_use]
    pub fn to_wire_bytes(&self) -> [u8; CAR_MODEL_RECORD_SIZE] {
        let mut w = LeWriter::with_capacity(CAR_MODEL_RECORD_SIZE);
        w.write_bytes(&self.raw_name);
        w.write_bytes(&self.raw_class_name);
        w.write_f32_array(&self.init_mat);
        w.write_f32_array(&self.base_mat);
        w.write_f32_array(&self.inertia);
        w.write_f32_array(&self.center);
        w.write_f32(self.mass);
        w.write_u32(self.model_param_bits);
        w.write_u32(self.damp_param_bits);
        for p in &self.pts_a {
            w.write_f32_array(p);
        }
        w.write_f32_array(&self.bbox_size);
        w.write_f32_array(&self.bbox_max);
        w.write_f32_array(&self.bbox_min);
        w.write_i32(self.num_pts_a);
        w.write_i32(self.num_pts_b);
        for p in &self.pts_b {
            w.write_f32_array(p);
        }
        for pl in &self.planes {
            w.write_f32_array(pl);
        }
        w.write_i32(self.num_planes);
        w.write_f32(self.outer_radius);
        w.write_f32(self.inner_radius);
        w.write_i32(self.texture_bytes);
        w.write_i32(self.shadow_kind);
        let bytes = w.into_vec();
        let mut out = [0u8; CAR_MODEL_RECORD_SIZE];
        out.copy_from_slice(&bytes);
        out
    }

    /// Returns `model_param_bits` interpreted as `f32`.
    #[must_use]
    #[inline]
    pub const fn model_param(&self) -> f32 {
        f32::from_bits(self.model_param_bits)
    }

    /// Returns `damp_param_bits` interpreted as `f32`.
    #[must_use]
    #[inline]
    pub const fn damp_param(&self) -> f32 {
        f32::from_bits(self.damp_param_bits)
    }
}

/// Read-only 35-slot movable object / scenery car catalog decoded from
/// `vehicle.tech`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CarModelCatalog {
    /// `[count, class1, class2, class3, class4, class5, class6, class_end]`
    /// corresponding to `g_6ce34c..g_6ce368`.
    pub obj_groups: [i32; 8],
    pub records: Vec<CarModelDesc>,
}

impl CarModelCatalog {
    /// Reads `vehicle.tech` from any [`Vfs`] and decodes the object-tech
    /// section (`VehTech_Load`).
    pub fn load_from_vfs(
        vfs: &dyn Vfs,
        path: &str,
        car_type_count: i32,
    ) -> Result<Self, CatalogError> {
        let data = vfs.read(path)?;
        Self::parse_vehicle_tech(&data, car_type_count)
    }

    /// Decodes the object-tech section from raw `vehicle.tech` bytes.
    pub fn parse_vehicle_tech(data: &[u8], car_type_count: i32) -> Result<Self, CatalogError> {
        if data.len() < 4 {
            return Err(CatalogError::Truncated {
                needed: 4,
                actual: data.len(),
            });
        }
        let name_len = i32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if name_len < 0 {
            return Err(CatalogError::InvalidHeader("negative name_len"));
        }
        if car_type_count < 0 {
            return Err(CatalogError::InvalidHeader("negative car_type_count"));
        }
        let car_bytes = (car_type_count as usize)
            .checked_mul(4)
            .ok_or(CatalogError::InvalidHeader("car_type_count overflow"))?;
        let sec_off = (name_len as usize)
            .checked_add(car_bytes)
            .and_then(|v| v.checked_add(OBJ_TECH_FIXED_OFFSET))
            .ok_or(CatalogError::InvalidHeader("section offset overflow"))?;

        let total_needed = sec_off
            .checked_add(ObjTechSectionHdr::WIRE_SIZE)
            .and_then(|v| v.checked_add(CAR_MODEL_SLOTS * CAR_MODEL_RECORD_SIZE))
            .ok_or(CatalogError::InvalidHeader("total size overflow"))?;
        if data.len() < total_needed {
            return Err(CatalogError::Truncated {
                needed: total_needed,
                actual: data.len(),
            });
        }

        let hdr_slice = &data[sec_off..sec_off + ObjTechSectionHdr::WIRE_SIZE];
        let hdr = ObjTechSectionHdr::decode_exact(hdr_slice)?;
        if hdr.obj_record_size != CAR_MODEL_RECORD_SIZE as i32 {
            return Err(CatalogError::BadRecordSize {
                expected: CAR_MODEL_RECORD_SIZE as i32,
                actual: hdr.obj_record_size,
            });
        }

        let rec_base = sec_off + ObjTechSectionHdr::WIRE_SIZE;
        let mut records = Vec::with_capacity(CAR_MODEL_SLOTS);
        for i in 0..CAR_MODEL_SLOTS {
            let start = rec_base + i * CAR_MODEL_RECORD_SIZE;
            let mut raw = [0u8; CAR_MODEL_RECORD_SIZE];
            raw.copy_from_slice(&data[start..start + CAR_MODEL_RECORD_SIZE]);
            records.push(CarModelDesc::from_wire_bytes(&raw)?);
        }

        Ok(Self {
            obj_groups: hdr.obj_groups,
            records,
        })
    }

    /// Number of active models (`obj_groups[0]`), clamped to `0..=records.len()`.
    #[must_use]
    pub fn active_count(&self) -> usize {
        if self.obj_groups[0] <= 0 {
            0
        } else {
            (self.obj_groups[0] as usize).min(self.records.len())
        }
    }

    /// Returns the 7 class boundaries `[class1..class_end]` (`obj_groups[1..8]`).
    #[must_use]
    pub fn class_groups(&self) -> [i32; 7] {
        [
            self.obj_groups[1],
            self.obj_groups[2],
            self.obj_groups[3],
            self.obj_groups[4],
            self.obj_groups[5],
            self.obj_groups[6],
            self.obj_groups[7],
        ]
    }

    /// Finds the active model index matching `name` (exact UTF-8 match).
    #[must_use]
    pub fn find_by_name(&self, name: &str) -> Option<usize> {
        let count = self.active_count();
        self.records[..count].iter().position(|r| r.name == name)
    }

    /// Serializes all 35 `CarModelDesc` records into a contiguous `35 * 876`-byte buffer.
    #[must_use]
    pub fn to_raw_records(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.records.len() * CAR_MODEL_RECORD_SIZE);
        for rec in &self.records {
            out.extend_from_slice(&rec.to_wire_bytes());
        }
        out
    }

    /// Maps internal type index `t` to its 1-based list number (`CarType_Number`).
    #[must_use]
    pub fn type_number(&self, type_idx: i32) -> i32 {
        car_type_number(type_idx, &self.class_groups())
    }

    /// Maps 1-based list number `n` back to its internal type index (`CarType_FromNumber`).
    #[must_use]
    pub fn type_from_number(&self, num: i32) -> i32 {
        car_type_from_number(num, &self.class_groups())
    }

    /// Classifies `type_idx` into [`TrashBoxKind`] (`Tb_Kind`).
    #[must_use]
    pub fn classify_trash_kind(&self, type_idx: i32) -> TrashBoxKind {
        trash_box_kind(type_idx, &self.class_groups())
    }

    /// Loads `obj_groups` and raw 876-byte `CarModelDesc` records synced from startup.
    pub fn load_from_raw(&mut self, groups: [i32; 8], raw_table: &[u8]) -> Result<(), WireError> {
        let count = raw_table.len() / CAR_MODEL_RECORD_SIZE;
        let mut records = Vec::with_capacity(count);
        for i in 0..count {
            let start = i * CAR_MODEL_RECORD_SIZE;
            let mut raw = [0u8; CAR_MODEL_RECORD_SIZE];
            raw.copy_from_slice(&raw_table[start..start + CAR_MODEL_RECORD_SIZE]);
            records.push(CarModelDesc::from_wire_bytes(&raw)?);
        }
        self.obj_groups = groups;
        self.records = records;
        Ok(())
    }
}

/// Decoded read-only vehicle tech-type metadata and physics/drivetrain parameters
/// from one 2416-byte `CarTypeRecord` (`0x697868` stride; `CarType` starts at `+96`).
#[derive(Debug, Clone, PartialEq)]
pub struct CarTypeRecord {
    // --- Base transform (+0..+96) ---
    pub init_mat: [f32; 12],
    pub init_inv_mat: [f32; 12],

    // --- Drivetrain / CarType (+96..+272) ---
    pub mass_96: f32,
    pub wheel_radius: f32,
    pub wheel_param_104: f32,
    pub fuel_coeff_12: f32,
    pub fuel_coeff_16: f32,
    pub cruise_ratio_116: f32,
    pub top_ratio_120: f32,
    pub top_speed_124: f32,
    pub cruise_speed_128: f32,
    pub top_rpm_132: f32,
    pub cruise_rpm_136: f32,
    pub cruise_throttle_140: f32,
    pub gear_count: i32,
    pub top_gear_148: i32,
    pub cruise_gear_152: i32,
    pub fuel_factor: f32,
    pub load_mass_160: f32,
    pub top_inv_164: f32,
    pub top_param_168: f32,
    pub roll_speed_factor: f32,
    pub air_drag: f32,
    pub drag_param_180: f32,
    pub susp_184: f32,
    pub susp_188: f32,
    pub max_torque: f32,
    pub engine_brake: f32,
    pub engine_param_200: f32,
    pub final_drive: f32,
    pub gear_ratio: [f32; GEAR_SLOT_COUNT],
    pub torque_rpm: f32,

    // --- Economy & wheel control flags (+272..+396) ---
    pub base_cost: f32,
    pub cargo_mass_276: f32,
    pub capacity: f32,
    pub price_per_cap: f32,
    pub cargo_center_288: [f32; 3],
    pub wheel_drive_flags: [i32; 8],
    pub wheel_steer_flags: [i32; 8],
    pub wheel_brake_flags: [i32; 8],

    // --- CG, inertia, wheel mounts, suspension (+396..+872) ---
    pub cg_offset_396: [f32; 3],
    pub cg_pitch_408: f32,
    pub inertia_412: [f32; 3],
    pub wheel_mounts_424: [[f32; 3]; 8],
    pub spare_wheel_mounts_520: [[f32; 3]; 8],
    pub has_corners_712: i32,
    pub susp_min_716: [f32; 8],
    pub susp_travel_748: [f32; 8],
    pub wheel_stiffness_780: [f32; 8],
    pub wheel_damping_812: [f32; 8],
    pub mass_scale_844: f32,
    pub hull_center_848: [f32; 3],
    pub has_init_pos_860: i32,
    pub steer_param_864: f32,
    pub steer_param_868: f32,

    // --- Collision hull (+872..+1780) ---
    pub num_pts_a: i32,
    pub num_pts_b: i32,
    pub pts_a: [[f32; 3]; 20],
    pub pts_b: [[f32; 3]; 20],
    pub bbox_size: [f32; 3],
    pub bbox_max: [f32; 3],
    pub bbox_min: [f32; 3],
    pub num_pts_4: i32,
    pub pts_4: [[f32; 3]; 4],
    pub planes: [[f32; 4]; 20],
    pub num_planes: i32,
    pub outer_radius: f32,
    pub inner_radius: f32,

    // --- Points, lamps, hitch, gauges, wheel counts (+1780..+2152) ---
    pub points: [[f32; 3]; 5],
    pub num_points: i32,
    pub point_neg1: [f32; 3],
    pub cam_lamp_vecs_1856: [[f32; 3]; 11],
    pub int_params_1988: [i32; 2],
    pub short_param_1996: i16,
    pub tractor_pt: [f32; 3],
    pub trailer_pt: [f32; 3],
    pub hitch_aux_a: [f32; 3],
    pub hitch_aux_b: [f32; 3],
    pub hitch_z: f32,
    pub hitch_len_2052: f32,
    pub gauge_params_2056: [f32; 22],
    pub wheel_count_2144: i32,
    pub total_wheel_count_2148: i32,

    // --- Names, category, tail directions (+2152..+2416) ---
    pub extra_name_2152: String,
    pub ini_path_2212: String,
    pub section_name_2242: String,
    pub tech_name: String,
    pub name_698166: String,
    pub cab_cl_name: String,
    pub type_name: String,
    pub category: i32,
    pub fuel_flag: i32,
    pub fwd_dir_2380: [f32; 3],
    pub back_dir_2392: [f32; 3],
    pub tail_params_2404: [f32; 3],
}

impl Default for CarTypeRecord {
    fn default() -> Self {
        Self::from_wire_bytes(&[0u8; CAR_TYPE_RECORD_SIZE])
    }
}

fn read_le_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_le_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_le_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_le_vec3(buf: &[u8], off: usize) -> [f32; 3] {
    [
        read_le_f32(buf, off),
        read_le_f32(buf, off + 4),
        read_le_f32(buf, off + 8),
    ]
}

fn read_le_f32_array<const N: usize>(buf: &[u8], off: usize) -> [f32; N] {
    let mut out = [0.0_f32; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = read_le_f32(buf, off + i * 4);
    }
    out
}

fn read_le_i32_array<const N: usize>(buf: &[u8], off: usize) -> [i32; N] {
    let mut out = [0_i32; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = read_le_i32(buf, off + i * 4);
    }
    out
}

fn read_le_vec3_array<const N: usize>(buf: &[u8], off: usize) -> [[f32; 3]; N] {
    let mut out = [[0.0_f32; 3]; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = read_le_vec3(buf, off + i * 12);
    }
    out
}

fn read_le_vec4_array<const N: usize>(buf: &[u8], off: usize) -> [[f32; 4]; N] {
    let mut out = [[0.0_f32; 4]; N];
    for (i, slot) in out.iter_mut().enumerate() {
        let base = off + i * 16;
        *slot = [
            read_le_f32(buf, base),
            read_le_f32(buf, base + 4),
            read_le_f32(buf, base + 8),
            read_le_f32(buf, base + 12),
        ];
    }
    out
}

impl CarTypeRecord {
    /// Decodes all verified catalog, drivetrain, suspension, hull, hitch, and
    /// metadata fields from one 2416-byte `CarTypeRecord` wire slice.
    #[must_use]
    pub fn from_wire_bytes(raw: &[u8; CAR_TYPE_RECORD_SIZE]) -> Self {
        Self {
            init_mat: read_le_f32_array(raw, 0),
            init_inv_mat: read_le_f32_array(raw, 48),
            mass_96: read_le_f32(raw, 96),
            wheel_radius: read_le_f32(raw, 100),
            wheel_param_104: read_le_f32(raw, 104),
            fuel_coeff_12: read_le_f32(raw, 108),
            fuel_coeff_16: read_le_f32(raw, 112),
            cruise_ratio_116: read_le_f32(raw, 116),
            top_ratio_120: read_le_f32(raw, 120),
            top_speed_124: read_le_f32(raw, 124),
            cruise_speed_128: read_le_f32(raw, 128),
            top_rpm_132: read_le_f32(raw, 132),
            cruise_rpm_136: read_le_f32(raw, 136),
            cruise_throttle_140: read_le_f32(raw, 140),
            gear_count: read_le_i32(raw, 144),
            top_gear_148: read_le_i32(raw, 148),
            cruise_gear_152: read_le_i32(raw, 152),
            fuel_factor: read_le_f32(raw, 156),
            load_mass_160: read_le_f32(raw, 160),
            top_inv_164: read_le_f32(raw, 164),
            top_param_168: read_le_f32(raw, 168),
            roll_speed_factor: read_le_f32(raw, 172),
            air_drag: read_le_f32(raw, 176),
            drag_param_180: read_le_f32(raw, 180),
            susp_184: read_le_f32(raw, 184),
            susp_188: read_le_f32(raw, 188),
            max_torque: read_le_f32(raw, 192),
            engine_brake: read_le_f32(raw, 196),
            engine_param_200: read_le_f32(raw, 200),
            final_drive: read_le_f32(raw, 204),
            gear_ratio: read_le_f32_array(raw, 208),
            torque_rpm: read_le_f32(raw, 268),
            base_cost: read_le_f32(raw, 272),
            cargo_mass_276: read_le_f32(raw, 276),
            capacity: read_le_f32(raw, 280),
            price_per_cap: read_le_f32(raw, 284),
            cargo_center_288: read_le_vec3(raw, 288),
            wheel_drive_flags: read_le_i32_array(raw, 300),
            wheel_steer_flags: read_le_i32_array(raw, 332),
            wheel_brake_flags: read_le_i32_array(raw, 364),
            cg_offset_396: read_le_vec3(raw, 396),
            cg_pitch_408: read_le_f32(raw, 408),
            inertia_412: read_le_vec3(raw, 412),
            wheel_mounts_424: read_le_vec3_array(raw, 424),
            spare_wheel_mounts_520: read_le_vec3_array(raw, 520),
            has_corners_712: read_le_i32(raw, 712),
            susp_min_716: read_le_f32_array(raw, 716),
            susp_travel_748: read_le_f32_array(raw, 748),
            wheel_stiffness_780: read_le_f32_array(raw, 780),
            wheel_damping_812: read_le_f32_array(raw, 812),
            mass_scale_844: read_le_f32(raw, 844),
            hull_center_848: read_le_vec3(raw, 848),
            has_init_pos_860: read_le_i32(raw, 860),
            steer_param_864: read_le_f32(raw, 864),
            steer_param_868: read_le_f32(raw, 868),
            num_pts_a: read_le_i32(raw, 872),
            num_pts_b: read_le_i32(raw, 876),
            pts_a: read_le_vec3_array(raw, 880),
            pts_b: read_le_vec3_array(raw, 1120),
            bbox_size: read_le_vec3(raw, 1360),
            bbox_max: read_le_vec3(raw, 1372),
            bbox_min: read_le_vec3(raw, 1384),
            num_pts_4: read_le_i32(raw, 1396),
            pts_4: read_le_vec3_array(raw, 1400),
            planes: read_le_vec4_array(raw, 1448),
            num_planes: read_le_i32(raw, 1768),
            outer_radius: read_le_f32(raw, 1772),
            inner_radius: read_le_f32(raw, 1776),
            points: read_le_vec3_array(raw, 1780),
            num_points: read_le_i32(raw, 1840),
            point_neg1: read_le_vec3(raw, 1844),
            cam_lamp_vecs_1856: read_le_vec3_array(raw, 1856),
            int_params_1988: read_le_i32_array(raw, 1988),
            short_param_1996: read_le_i16(raw, 1996),
            tractor_pt: read_le_vec3(raw, 2000),
            trailer_pt: read_le_vec3(raw, 2012),
            hitch_aux_a: read_le_vec3(raw, 2024),
            hitch_aux_b: read_le_vec3(raw, 2036),
            hitch_z: read_le_f32(raw, 2048),
            hitch_len_2052: read_le_f32(raw, 2052),
            gauge_params_2056: read_le_f32_array(raw, 2056),
            wheel_count_2144: read_le_i32(raw, 2144),
            total_wheel_count_2148: read_le_i32(raw, 2148),
            extra_name_2152: decode_cstr_cp1251(&raw[2152..2182]),
            ini_path_2212: decode_cstr_cp1251(&raw[2212..2242]),
            section_name_2242: decode_cstr_cp1251(&raw[2242..2272]),
            tech_name: decode_cstr_cp1251(&raw[2272..2302]),
            name_698166: decode_cstr_cp1251(&raw[2302..2322]),
            cab_cl_name: decode_cstr_cp1251(&raw[2322..2342]),
            type_name: decode_cstr_cp1251(&raw[2342..2372]),
            category: read_le_i32(raw, 2372),
            fuel_flag: read_le_i32(raw, 2376),
            fwd_dir_2380: read_le_vec3(raw, 2380),
            back_dir_2392: read_le_vec3(raw, 2392),
            tail_params_2404: read_le_vec3(raw, 2404),
        }
    }

    /// Extracts the [`DrivetrainSpec`] slice matching `src/truck/car.h` (`0x6978c8`).
    #[must_use]
    pub const fn drivetrain_spec(&self) -> DrivetrainSpec {
        DrivetrainSpec {
            wheel_radius: self.wheel_radius,
            fuel_coeff_12: self.fuel_coeff_12,
            fuel_coeff_16: self.fuel_coeff_16,
            gear_count: self.gear_count,
            roll_speed_factor: self.roll_speed_factor,
            air_drag: self.air_drag,
            max_torque: self.max_torque,
            engine_brake: self.engine_brake,
            final_drive: self.final_drive,
            gear_ratio: self.gear_ratio,
            torque_rpm: self.torque_rpm,
        }
    }

    /// Returns `(base_cost, price_per_cap * capacity)` matching `CarCatalog_GetTypeCosts`.
    #[must_use]
    pub fn costs(&self) -> (f64, f64) {
        (
            f64::from(self.base_cost),
            f64::from(self.price_per_cap) * f64::from(self.capacity),
        )
    }

    /// Returns point `-1` or `0..5` matching `CarCatalog_GetTypePoint`.
    #[must_use]
    pub fn point(&self, point_idx: i32) -> Option<[f32; 3]> {
        if point_idx == -1 {
            Some(self.point_neg1)
        } else if (0..5).contains(&point_idx) {
            Some(self.points[point_idx as usize])
        } else {
            None
        }
    }

    /// Tractor fifth-wheel hitch arm length (`g_th697f9c + 204`, offset `+2048`).
    #[must_use]
    #[inline]
    pub const fn tractor_hitch_len(&self) -> f32 {
        self.hitch_z
    }

    /// Tachometer redline RPM cap (`g_bs697f9c + 220`, offset `+2064` = `gauge_params_2056[2]`).
    #[must_use]
    #[inline]
    pub const fn tach_rpm_cap(&self) -> f32 {
        self.gauge_params_2056[2]
    }
}

/// Owned 80-slot vehicle tech-type catalog (`0x6ce32c..0x6ce348` + `0x697868`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CarTypeCatalog {
    pub type_groups: [i32; 8],
    pub records: Vec<CarTypeRecord>,
    pub cache_valid: bool,
}

impl CarTypeCatalog {
    /// Active type count (`type_groups[0]`), clamped to `0..=records.len()`.
    #[must_use]
    pub fn active_count(&self) -> usize {
        if self.type_groups[0] <= 0 {
            0
        } else {
            (self.type_groups[0] as usize).min(self.records.len())
        }
    }

    /// Ingests raw `[i32; 8]` group counts and `N * 2416`-byte `CarTypeRecord` table.
    pub fn load_from_raw(&mut self, groups: [i32; 8], raw_table: &[u8], cache_valid: bool) {
        let count = raw_table.len() / CAR_TYPE_RECORD_SIZE;
        let mut records = Vec::with_capacity(count);
        for i in 0..count {
            let start = i * CAR_TYPE_RECORD_SIZE;
            let mut raw = [0u8; CAR_TYPE_RECORD_SIZE];
            raw.copy_from_slice(&raw_table[start..start + CAR_TYPE_RECORD_SIZE]);
            records.push(CarTypeRecord::from_wire_bytes(&raw));
        }
        self.type_groups = groups;
        self.records = records;
        self.cache_valid = cache_valid;
    }

    /// Parses the `CarType` section directly from raw `vehicle.tech` bytes.
    pub fn parse_vehicle_tech(data: &[u8]) -> Result<Self, CatalogError> {
        if data.len() < 4 {
            return Err(CatalogError::Truncated {
                needed: 4,
                actual: data.len(),
            });
        }
        let name_len = read_le_i32(data, 0);
        if name_len < 0 {
            return Err(CatalogError::InvalidHeader("negative name_len"));
        }
        let hdr_off = 4_usize
            .checked_add(name_len as usize)
            .ok_or(CatalogError::InvalidHeader("name_len overflow"))?;
        let table_off = hdr_off
            .checked_add(4 + 4 + 32)
            .ok_or(CatalogError::InvalidHeader("car type header overflow"))?;
        let needed = table_off
            .checked_add(CAR_TYPE_SLOTS * CAR_TYPE_RECORD_SIZE)
            .ok_or(CatalogError::InvalidHeader("car type table overflow"))?;
        if data.len() < needed {
            return Err(CatalogError::Truncated {
                needed,
                actual: data.len(),
            });
        }
        let rec_size = read_le_i32(data, hdr_off + 4);
        if rec_size != CAR_TYPE_RECORD_SIZE as i32 {
            return Err(CatalogError::BadRecordSize {
                expected: CAR_TYPE_RECORD_SIZE as i32,
                actual: rec_size,
            });
        }
        let mut groups = [0_i32; 8];
        for (k, slot) in groups.iter_mut().enumerate() {
            *slot = read_le_i32(data, hdr_off + 8 + k * 4);
        }
        let mut out = Self::default();
        out.load_from_raw(groups, &data[table_off..needed], true);
        Ok(out)
    }

    #[must_use]
    pub fn get(&self, tech_idx: usize) -> Option<&CarTypeRecord> {
        if tech_idx < self.active_count() {
            self.records.get(tech_idx)
        } else {
            None
        }
    }

    /// Exact match on `+2342` (`CarCatalog_FindTypeByName`).
    #[must_use]
    pub fn find_by_name(&self, name: &str) -> Option<usize> {
        let count = self.active_count();
        self.records[..count]
            .iter()
            .position(|r| r.type_name == name)
    }

    /// Exact match on `+2302` (`CarCatalog_FindTypeByName698166`).
    #[must_use]
    pub fn find_by_name_698166(&self, name: &str) -> Option<usize> {
        let count = self.active_count();
        self.records[..count]
            .iter()
            .position(|r| r.name_698166 == name)
    }

    /// Returns the vehicle category for `car_type`:
    /// `0` = car/police, `1` = lorry/truck, `2` = tractor, `3` = semi-trailer,
    /// `4` = trailer, `5` = helicopter.
    ///
    /// Retail slots (`[type_groups[k], type_groups[k+1])`) evaluate the immutable
    /// `type_groups[1..=7]` boundaries (preserving 100% parity with retail and
    /// synthetic tests where `rec.category` is left zeroed). Appended modular
    /// vehicles (`type_groups[7] > 0 && car_type >= type_groups[7]`) read
    /// `rec.category` directly so `type_groups[1..=7]` never need mutation.
    #[must_use]
    pub fn category_of(&self, car_type: i32) -> Option<i32> {
        if car_type < 0 || car_type >= self.active_count() as i32 {
            return None;
        }
        let g = &self.type_groups;
        for cat in 0..6 {
            if car_type >= g[cat + 1] && car_type < g[cat + 2] {
                return Some(cat as i32);
            }
        }
        if g[7] > 0 && car_type >= g[7] {
            return self.records.get(car_type as usize).map(|r| r.category);
        }
        None
    }
}

/// Unified vehicle tech-type and movable-model catalog owned by `TruckCore`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CarCatalog {
    pub types: CarTypeCatalog,
    pub models: CarModelCatalog,
}

impl CarCatalog {
    /// Loads the object-tech section (`CarModelCatalog`) from `vehicle.tech` via `Vfs`.
    pub fn load_obj_tech_from_vfs(
        &mut self,
        vfs: &dyn Vfs,
        path: &str,
        car_type_count: i32,
    ) -> Result<&CarModelCatalog, CatalogError> {
        self.models = CarModelCatalog::load_from_vfs(vfs, path, car_type_count)?;
        Ok(&self.models)
    }

    #[must_use]
    pub fn find_type_by_name(&self, name: &str) -> Option<usize> {
        self.types.find_by_name(name)
    }

    #[must_use]
    pub fn find_type_by_name_698166(&self, name: &str) -> Option<usize> {
        self.types.find_by_name_698166(name)
    }

    #[must_use]
    pub fn find_model_by_name(&self, name: &str) -> Option<usize> {
        self.models.find_by_name(name)
    }

    #[must_use]
    pub fn type_costs(&self, tech_idx: usize) -> Option<(f64, f64)> {
        self.types.get(tech_idx).map(CarTypeRecord::costs)
    }

    #[must_use]
    pub fn type_fuel_factor(&self, tech_idx: usize) -> f32 {
        self.types.get(tech_idx).map_or(0.0, |r| r.fuel_factor)
    }

    #[must_use]
    pub fn type_category(&self, tech_idx: usize) -> i32 {
        self.types.get(tech_idx).map_or(-1, |r| r.category)
    }

    #[must_use]
    pub fn type_fuel_flag(&self, tech_idx: usize) -> i32 {
        self.types.get(tech_idx).map_or(0, |r| r.fuel_flag)
    }

    #[must_use]
    pub fn type_number(&self, type_idx: i32) -> i32 {
        self.models.type_number(type_idx)
    }

    #[must_use]
    pub fn type_from_number(&self, num: i32) -> i32 {
        self.models.type_from_number(num)
    }

    #[must_use]
    pub fn classify_trash_kind(&self, type_idx: i32) -> TrashBoxKind {
        self.models.classify_trash_kind(type_idx)
    }

    #[must_use]
    pub fn wheel_force(&self, tech_idx: usize, torque: f32, gear: i32) -> Option<f64> {
        let spec = self.types.get(tech_idx)?.drivetrain_spec();
        Some(openkor_physics::drivetrain::wheel_force(
            &spec, torque, gear,
        ))
    }

    #[must_use]
    pub fn resistance(&self, tech_idx: usize, speed: f32, load: f32) -> Option<f64> {
        let spec = self.types.get(tech_idx)?.drivetrain_spec();
        Some(openkor_physics::drivetrain::resistance(&spec, speed, load))
    }

    #[must_use]
    pub fn top_speed_in_gear(
        &self,
        tech_idx: usize,
        gear: i32,
        load: f32,
    ) -> Option<TopSpeedResult> {
        let spec = self.types.get(tech_idx)?.drivetrain_spec();
        Some(openkor_physics::drivetrain::top_speed_in_gear(
            &spec, gear, load,
        ))
    }

    #[must_use]
    pub fn best_gear(&self, tech_idx: usize, load: f32) -> Option<BestGearResult> {
        let spec = self.types.get(tech_idx)?.drivetrain_spec();
        Some(openkor_physics::drivetrain::best_gear(&spec, load))
    }

    #[must_use]
    pub fn cruise_gear(
        &self,
        tech_idx: usize,
        load: f32,
        initial_gear: i32,
    ) -> Option<CruiseGearResult> {
        let spec = self.types.get(tech_idx)?.drivetrain_spec();
        Some(openkor_physics::drivetrain::cruise_gear(
            &spec,
            load,
            initial_gear,
        ))
    }

    #[must_use]
    pub fn top_speed_ratio(&self, tech_idx: usize, load: f32) -> Option<SpeedRatioResult> {
        let spec = self.types.get(tech_idx)?.drivetrain_spec();
        Some(openkor_physics::drivetrain::top_speed_ratio(&spec, load))
    }

    #[must_use]
    pub fn cruise_ratio(
        &self,
        tech_idx: usize,
        load: f32,
        initial_gear: i32,
    ) -> Option<CruiseRatioResult> {
        let spec = self.types.get(tech_idx)?.drivetrain_spec();
        Some(openkor_physics::drivetrain::cruise_ratio(
            &spec,
            load,
            initial_gear,
        ))
    }
}

/// Maps internal object type index `t` to its retail list number using
/// `groups = [class1, class2, class3, class4, class5, class6, class_end]`,
/// matching `CarType_Number` (`src/truck/scenery.cpp:162`).
#[must_use]
pub const fn car_type_number(t: i32, groups: &[i32; 7]) -> i32 {
    if t >= groups[0] && t < groups[1] {
        return t - groups[0] + 1;
    }
    if t >= groups[1] && t < groups[2] {
        return t - groups[1] + 31;
    }
    if t >= groups[2] && t < groups[3] {
        return t - groups[2] + 41;
    }
    if t >= groups[3] && t < groups[4] {
        return t - groups[3] + 51;
    }
    if t >= groups[4] && t < groups[5] {
        return t - groups[4] + 61;
    }
    if t >= groups[5] && t < groups[6] {
        return t - groups[5] + 81;
    }
    0
}

/// Maps retail list number `n` to its internal object type index using
/// `groups = [class1, class2, class3, class4, class5, class6, class_end]`,
/// matching `CarType_FromNumber` (`src/truck/scenery.cpp:179`).
#[must_use]
pub const fn car_type_from_number(n: i32, groups: &[i32; 7]) -> i32 {
    if n >= 1 && n <= 30 {
        return groups[0] + n - 1;
    }
    if n >= 31 && n <= 40 {
        return groups[1] + n - 31;
    }
    if n >= 41 && n <= 50 {
        return groups[2] + n - 41;
    }
    if n >= 51 && n <= 60 {
        return groups[3] + n - 51;
    }
    if n >= 61 && n <= 80 {
        return groups[4] + n - 61;
    }
    if n >= 81 && n <= 90 {
        return groups[5] + n - 81;
    }
    0
}

/// Classifies `type_idx` into [`TrashBoxKind`] using
/// `groups = [class1, class2, class3, class4, class5, class6, class_end]`,
/// matching `Tb_Kind` (`src/truck/startup.cpp:1361`).
#[must_use]
pub const fn trash_box_kind(type_idx: i32, groups: &[i32; 7]) -> TrashBoxKind {
    // groups[0] = g_tb6ce350, groups[3] = g_tb6ce35c, groups[4] = g_tb6ce360, groups[5] = g_tb6ce364
    if type_idx >= groups[0] && type_idx < groups[3] {
        return TrashBoxKind::Car;
    }
    if type_idx >= groups[3] && type_idx < groups[4] {
        return TrashBoxKind::Bus;
    }
    if type_idx >= groups[4] && type_idx < groups[5] {
        return TrashBoxKind::Truck;
    }
    TrashBoxKind::None
}

// ---------------------------------------------------------------------------
// Two-phase pure ObjTypes_Read geometry helpers (game_shell.cpp:10216-10283)

/// Error returned by [`compute_object_bbox_inertia`] when any bounding-box
/// extent is `< 1.0`, carrying `(dx, dy, dz)` for the retail fatal message.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BboxTooSmallError {
    pub dx: f32,
    pub dy: f32,
    pub dz: f32,
}

/// Phase-1 bounding box, outer radius, base quad, and diagonal inertia computed
/// before the optional `qhdll.dll` convex-hull hook.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectBboxInertia {
    pub bbox_size: [f32; 3],
    pub bbox_max: [f32; 3],
    pub bbox_min: [f32; 3],
    pub outer_radius: f32,
    pub num_pts_b: i32,
    pub pts_b: [[f32; 3]; 4],
    pub inertia: [f32; 3],
}

/// Phase 1 of `ObjTypes_Read` geometry (`src/truck/game_shell.cpp:10216-10254`).
///
/// Returns `Ok(None)` when `group == 3` (leaving INI inertia and zeroed bbox /
/// `pts_b` / `outer_radius` untouched), `Err(BboxTooSmallError)` when any
/// extent `< 1.0`, or `Ok(Some(ObjectBboxInertia))`.
pub fn compute_object_bbox_inertia(
    pts: &[[f32; 3]],
    center: [f32; 3],
    mass: f32,
    group: i32,
) -> Result<Option<ObjectBboxInertia>, BboxTooSmallError> {
    if group == 3 {
        return Ok(None);
    }

    let mut lo = [BBOX_LO_INIT; 3];
    let mut hi = [BBOX_HI_INIT; 3];
    let mut outer_radius = 0.0_f32;
    for p in pts {
        for c in 0..3 {
            if p[c] < lo[c] {
                lo[c] = p[c];
            }
            if p[c] > hi[c] {
                hi[c] = p[c];
            }
        }
        let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
        let l = v3(d).length() as f32;
        if l > outer_radius {
            outer_radius = l;
        }
    }

    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    if dx < 1.0 || dy < 1.0 || dz < 1.0 {
        return Err(BboxTooSmallError { dx, dy, dz });
    }

    let y2 = dy * dy;
    let x2 = dx * dx;
    let z2 = dz * dz;
    let inertia = [
        (y2 + z2) * mass * INV_TWELVE_F32,
        (x2 + z2) * mass * INV_TWELVE_F32,
        (x2 + y2) * mass * INV_TWELVE_F32,
    ];
    let pts_b = [
        [lo[0], hi[1], 0.0],
        [hi[0], hi[1], 0.0],
        [lo[0], lo[1], 0.0],
        [hi[0], lo[1], 0.0],
    ];

    Ok(Some(ObjectBboxInertia {
        bbox_size: [dx, dy, dz],
        bbox_max: hi,
        bbox_min: lo,
        outer_radius,
        num_pts_b: 4,
        pts_b,
        inertia,
    }))
}

/// Phase-2 plane inner radius, clamped damping parameter, and shadow kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectPlanesShadow {
    pub inner_radius: f32,
    pub damp_param: f32,
    pub shadow_kind: i32,
}

/// Phase 2 of `ObjTypes_Read` geometry (`src/truck/game_shell.cpp:10257-10283`),
/// run after `Plane0..19` have been read.
#[must_use]
pub fn finalize_object_planes_and_shadow(
    planes: &[[f32; 4]],
    center: [f32; 3],
    outer_radius: f32,
    damp_param: f32,
    shadow_kind_bytes: &[u8],
) -> ObjectPlanesShadow {
    let mut inner_radius = outer_radius;
    for pl in planes {
        let w = -pl[3];
        let d = [
            pl[0] * w - center[0],
            pl[1] * w - center[1],
            pl[2] * w - center[2],
        ];
        let l = v3(d).length() as f32;
        if l < inner_radius {
            inner_radius = l;
        }
    }

    let clamped_damp = if damp_param < 0.0 || damp_param > 1.0 {
        DAMP_FALLBACK
    } else {
        damp_param
    };

    let end = shadow_kind_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(shadow_kind_bytes.len());
    let s = &shadow_kind_bytes[..end];
    let shadow_kind = if s.eq_ignore_ascii_case(b"x") {
        1
    } else if s.eq_ignore_ascii_case(b"y") {
        2
    } else if s.eq_ignore_ascii_case(b"z") {
        3
    } else {
        0
    };

    ObjectPlanesShadow {
        inner_radius,
        damp_param: clamped_damp,
        shadow_kind,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use openkor_vfs::HostFs;

    use super::*;

    #[test]
    fn retail_vehicle_tech_roundtrip_and_queries() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("vehicle.tech").is_file() {
            return;
        }
        let vfs = HostFs::with_root(&game_dir);
        let raw_file = vfs.read("vehicle.tech").expect("read retail vehicle.tech");
        let catalog =
            CarModelCatalog::parse_vehicle_tech(&raw_file, 43).expect("decode retail catalog");

        assert_eq!(catalog.obj_groups, [29, 0, 9, 10, 11, 12, 28, 29]);
        assert_eq!(catalog.active_count(), 29);
        assert_eq!(catalog.records.len(), CAR_MODEL_SLOTS);
        assert_eq!(catalog.records[0].name, "AnmObj0201");
        assert_eq!(catalog.records[0].class_name, "Class_trash_box01");
        assert_eq!(catalog.records[12].name, "PBmwM5");
        assert_eq!(catalog.records[28].name, "Tree_Fir");

        // Bit-identical round-trip of all 35 * 876 bytes (including post-NUL stack bytes)
        let name_len =
            i32::from_le_bytes([raw_file[0], raw_file[1], raw_file[2], raw_file[3]]) as usize;
        let rec_start = name_len + 43 * 4 + OBJ_TECH_FIXED_OFFSET + ObjTechSectionHdr::WIRE_SIZE;
        let expected_raw =
            &raw_file[rec_start..rec_start + CAR_MODEL_SLOTS * CAR_MODEL_RECORD_SIZE];
        let reencoded = catalog.to_raw_records();
        assert_eq!(reencoded.as_slice(), expected_raw);

        // Name lookup
        assert_eq!(catalog.find_by_name("PBmwM5"), Some(12));
        assert_eq!(catalog.find_by_name("Tree_Fir"), Some(28));
        assert_eq!(catalog.find_by_name("NonExistent"), None);

        // CarType_Number / CarType_FromNumber / Tb_Kind
        assert_eq!(catalog.type_number(0), 1);
        assert_eq!(catalog.type_number(9), 31);
        assert_eq!(catalog.type_number(10), 41);
        assert_eq!(catalog.type_number(11), 51);
        assert_eq!(catalog.type_number(12), 61);
        assert_eq!(catalog.type_number(28), 81);
        assert_eq!(catalog.type_number(29), 0);

        assert_eq!(catalog.type_from_number(1), 0);
        assert_eq!(catalog.type_from_number(31), 9);
        assert_eq!(catalog.type_from_number(61), 12);
        assert_eq!(catalog.type_from_number(81), 28);
        assert_eq!(catalog.type_from_number(99), 0);

        assert_eq!(catalog.classify_trash_kind(0), TrashBoxKind::Car);
        assert_eq!(catalog.classify_trash_kind(10), TrashBoxKind::Car);
        assert_eq!(catalog.classify_trash_kind(11), TrashBoxKind::Bus);
        assert_eq!(catalog.classify_trash_kind(12), TrashBoxKind::Truck);
        assert_eq!(catalog.classify_trash_kind(27), TrashBoxKind::Truck);
        assert_eq!(catalog.classify_trash_kind(28), TrashBoxKind::None);
    }

    #[test]
    fn parse_vehicle_tech_rejects_corrupt_and_overflow_inputs() {
        assert!(matches!(
            CarModelCatalog::parse_vehicle_tech(&[0, 1], 43),
            Err(CatalogError::Truncated {
                needed: 4,
                actual: 2
            })
        ));
        // Negative name_len
        assert!(matches!(
            CarModelCatalog::parse_vehicle_tech(&(-1_i32).to_le_bytes(), 43),
            Err(CatalogError::InvalidHeader(_))
        ));
        // Negative car_type_count
        assert!(matches!(
            CarModelCatalog::parse_vehicle_tech(&0_i32.to_le_bytes(), -1),
            Err(CatalogError::InvalidHeader(_))
        ));
        // Bad obj_record_size
        let total = OBJ_TECH_FIXED_OFFSET
            + ObjTechSectionHdr::WIRE_SIZE
            + CAR_MODEL_SLOTS * CAR_MODEL_RECORD_SIZE;
        let mut buf = vec![0u8; total];
        buf[OBJ_TECH_FIXED_OFFSET..OBJ_TECH_FIXED_OFFSET + 4]
            .copy_from_slice(&123_i32.to_le_bytes());
        assert_eq!(
            CarModelCatalog::parse_vehicle_tech(&buf, 0),
            Err(CatalogError::BadRecordSize {
                expected: 876,
                actual: 123
            })
        );
    }

    #[test]
    fn object_geometry_two_phase_and_edge_cases() {
        // group == 3 skips bbox/inertia
        assert_eq!(
            compute_object_bbox_inertia(&[], [0.0; 3], 100.0, 3),
            Ok(None)
        );

        // Empty pts with group != 3 triggers ±10000 sentinel -> dx=dy=dz=-20000
        let err = compute_object_bbox_inertia(&[], [0.0; 3], 100.0, 0).unwrap_err();
        assert_eq!(
            err,
            BboxTooSmallError {
                dx: -20000.0,
                dy: -20000.0,
                dz: -20000.0
            }
        );

        // Normal box [-1,1] x [-2,2] x [0,2], mass 120
        let pts = [[-1.0, -2.0, 0.0], [1.0, 2.0, 2.0]];
        let g = compute_object_bbox_inertia(&pts, [0.0, 0.0, 1.0], 120.0, 1)
            .unwrap()
            .unwrap();
        assert_eq!(g.bbox_size, [2.0, 4.0, 2.0]);
        assert_eq!(g.bbox_max, [1.0, 2.0, 2.0]);
        assert_eq!(g.bbox_min, [-1.0, -2.0, 0.0]);
        assert_eq!(g.num_pts_b, 4);
        assert_eq!(g.pts_b[0], [-1.0, 2.0, 0.0]);
        assert_eq!(g.pts_b[3], [1.0, -2.0, 0.0]);
        assert!((g.inertia[0] - (16.0 + 4.0) * 120.0 * INV_TWELVE_F32).abs() < 1e-4);

        // Phase 2: plane inner radius, damp clamp (including NaN untouched), case-insensitive shadow
        let planes = [[1.0, 0.0, 0.0, -0.5]];
        let p2 =
            finalize_object_planes_and_shadow(&planes, [0.0, 0.0, 0.0], g.outer_radius, 1.5, b"Z");
        assert!((p2.inner_radius - 0.5).abs() < 1e-6);
        assert_eq!(p2.damp_param, DAMP_FALLBACK);
        assert_eq!(p2.shadow_kind, 3);

        let p2_nan = finalize_object_planes_and_shadow(&[], [0.0; 3], 2.0, f32::NAN, b"x");
        assert!(p2_nan.damp_param.is_nan());
        assert_eq!(p2_nan.shadow_kind, 1);

        let p2_y = finalize_object_planes_and_shadow(&[], [0.0; 3], 2.0, 0.75, b"Y\0extra");
        assert_eq!(p2_y.damp_param, 0.75);
        assert_eq!(p2_y.shadow_kind, 2);
    }

    #[test]
    fn find_by_name_clamps_out_of_bounds_active_count() {
        let mut raw = [0u8; CAR_MODEL_RECORD_SIZE];
        raw[..4].copy_from_slice(b"CarA");
        let rec = CarModelDesc::from_wire_bytes(&raw).unwrap();
        let cat = CarModelCatalog {
            obj_groups: [999, 0, 0, 0, 0, 0, 0, 0],
            records: vec![rec],
        };
        assert_eq!(cat.active_count(), 1);
        assert_eq!(cat.find_by_name("CarA"), Some(0));
        assert_eq!(cat.find_by_name("Missing"), None);
    }

    #[test]
    fn retail_vehicle_tech_car_types_and_unified_catalog() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("vehicle.tech").is_file() {
            return;
        }
        let vfs = HostFs::with_root(&game_dir);
        let raw_file = vfs.read("vehicle.tech").expect("read retail vehicle.tech");
        let types = CarTypeCatalog::parse_vehicle_tech(&raw_file).expect("parse car types");
        assert!(types.cache_valid);
        assert_eq!(types.active_count(), 43);
        assert_eq!(types.records.len(), CAR_TYPE_SLOTS);

        let mut catalog = CarCatalog {
            types,
            models: CarModelCatalog::default(),
        };
        catalog
            .load_obj_tech_from_vfs(&vfs, "vehicle.tech", catalog.types.type_groups[0])
            .expect("load obj tech");

        let first = catalog.types.get(0).expect("first car type");
        assert!(!first.type_name.is_empty());
        assert!(!first.tech_name.is_empty());
        assert_eq!(catalog.find_type_by_name(&first.type_name), Some(0));
        if !first.name_698166.is_empty() {
            assert_eq!(
                catalog.find_type_by_name_698166(&first.name_698166),
                Some(0)
            );
        }
        let (base_cost, cap_cost) = catalog.type_costs(0).expect("type 0 costs");
        assert!(base_cost.is_finite());
        assert!(cap_cost.is_finite());
        assert!(catalog.type_fuel_factor(0).is_finite());
        assert!(catalog.type_category(0) >= 0);
        assert_eq!(catalog.type_category(999), -1);
        assert_eq!(catalog.type_fuel_flag(999), 0);
        assert_eq!(catalog.type_costs(999), None);
        assert_eq!(catalog.type_fuel_factor(999), 0.0);
        assert!(first.point(-1).is_some());
        assert!(first.point(0).is_some());
        assert!(first.point(4).is_some());
        assert_eq!(first.point(-2), None);
        assert_eq!(first.point(5), None);

        assert_eq!(catalog.find_model_by_name("PBmwM5"), Some(12));
        assert_eq!(catalog.type_number(12), 61);
        assert_eq!(catalog.type_from_number(61), 12);
        assert_eq!(catalog.classify_trash_kind(12), TrashBoxKind::Truck);

        // Verify expanded drivetrain, wheel, and hull fields across all 43 retail types.
        for idx in 0..catalog.types.active_count() {
            let rec = catalog.types.get(idx).expect("active car type");
            assert!(rec.wheel_radius > 0.0, "type {idx} wheel_radius");
            assert!(rec.gear_count >= 1, "type {idx} gear_count");
            assert!(rec.torque_rpm > 0.0, "type {idx} torque_rpm");
            assert!(rec.outer_radius >= 0.0, "type {idx} outer_radius");
            assert!(rec.num_pts_a >= 0 && rec.num_pts_a <= 20);
            assert!(rec.num_planes >= 0 && rec.num_planes <= 20);
            assert!(!rec.ini_path_2212.is_empty());
            assert!(!rec.section_name_2242.is_empty());

            // Drivetrain composition parity: recomputed TopSpeedRatio matches stored fuel_factor (+156).
            // Stock Steam `vehicle.tech` tweaks Patrol's physics without regenerating its cached
            // `(top_speed_124, top_rpm_132, fuel_factor)`; for that case verify cached consistency.
            let ts = catalog
                .top_speed_ratio(idx, rec.mass_96)
                .expect("top_speed_ratio");
            assert!(ts.ratio.is_finite());
            let is_steam_stale_patrol = rec.type_name == "Patrol"
                && (ts.speed - rec.top_speed_124).abs() > 1e-3
                && (ts.rpm - rec.top_rpm_132).abs() > 1e-3;
            if is_steam_stale_patrol {
                let cached_ratio = f64::from(rec.fuel_coeff_12)
                    / (f64::from(rec.top_speed_124)
                        * f64::from(rec.fuel_coeff_16)
                        * f64::from(0.001_f32)
                        / (f64::from(rec.top_rpm_132) / f64::from(rec.torque_rpm)));
                assert!(
                    (cached_ratio as f32 - rec.fuel_factor).abs() <= 1e-4,
                    "type {idx} ({}) cached fuel_factor mismatch: calc={} stored={}",
                    rec.type_name,
                    cached_ratio,
                    rec.fuel_factor
                );
            } else {
                assert!(
                    (ts.ratio as f32 - rec.fuel_factor).abs() <= 1e-4,
                    "type {idx} ({}) top_speed_ratio mismatch: calc={} stored={}",
                    rec.type_name,
                    ts.ratio,
                    rec.fuel_factor
                );
            }
            let cr = catalog
                .cruise_ratio(idx, rec.mass_96, rec.gear_count)
                .expect("cruise_ratio");
            assert!(cr.ratio.is_finite());
            assert!(catalog.best_gear(idx, rec.mass_96).is_some());
            assert!(catalog.resistance(idx, 20.0, rec.mass_96).is_some());
            assert!(catalog.wheel_force(idx, rec.max_torque, 2).is_some());
        }
        assert_eq!(catalog.best_gear(999, 1000.0), None);
    }

    #[test]
    fn car_type_record_exact_offsets_and_corrupt_rejection() {
        let mut raw = [0u8; CAR_TYPE_RECORD_SIZE];
        raw[0..4].copy_from_slice(&1.0_f32.to_le_bytes());
        raw[48..52].copy_from_slice(&2.0_f32.to_le_bytes());
        raw[96..100].copy_from_slice(&5000.0_f32.to_le_bytes());
        raw[100..104].copy_from_slice(&0.45_f32.to_le_bytes());
        raw[108..112].copy_from_slice(&12.5_f32.to_le_bytes());
        raw[112..116].copy_from_slice(&0.85_f32.to_le_bytes());
        raw[144..148].copy_from_slice(&6_i32.to_le_bytes());
        raw[156..160].copy_from_slice(&1.75_f32.to_le_bytes());
        raw[172..176].copy_from_slice(&0.25_f32.to_le_bytes());
        raw[176..180].copy_from_slice(&0.35_f32.to_le_bytes());
        raw[192..196].copy_from_slice(&600.0_f32.to_le_bytes());
        raw[196..200].copy_from_slice(&1.5_f32.to_le_bytes());
        raw[204..208].copy_from_slice(&4.1_f32.to_le_bytes());
        raw[208..212].copy_from_slice(&(-3.5_f32).to_le_bytes());
        raw[216..220].copy_from_slice(&3.2_f32.to_le_bytes());
        raw[268..272].copy_from_slice(&220.0_f32.to_le_bytes());
        raw[272..276].copy_from_slice(&25000.0_f32.to_le_bytes());
        raw[280..284].copy_from_slice(&10.0_f32.to_le_bytes());
        raw[284..288].copy_from_slice(&500.0_f32.to_le_bytes());
        raw[300..304].copy_from_slice(&1_i32.to_le_bytes());
        raw[332..336].copy_from_slice(&1_i32.to_le_bytes());
        raw[364..368].copy_from_slice(&1_i32.to_le_bytes());
        raw[424 + 7 * 12..424 + 7 * 12 + 4].copy_from_slice(&(-1.5_f32).to_le_bytes());
        raw[520 + 7 * 12..520 + 7 * 12 + 4].copy_from_slice(&2.5_f32.to_le_bytes());
        raw[712..716].copy_from_slice(&1_i32.to_le_bytes());
        raw[716 + 7 * 4..716 + 7 * 4 + 4].copy_from_slice(&0.15_f32.to_le_bytes());
        raw[748 + 7 * 4..748 + 7 * 4 + 4].copy_from_slice(&0.35_f32.to_le_bytes());
        raw[780..784].copy_from_slice(&12500.0_f32.to_le_bytes());
        raw[812..816].copy_from_slice(&1.2_f32.to_le_bytes());
        raw[872..876].copy_from_slice(&4_i32.to_le_bytes());
        raw[1768..1772].copy_from_slice(&6_i32.to_le_bytes());
        raw[1772..1776].copy_from_slice(&5.25_f32.to_le_bytes());
        raw[1776..1780].copy_from_slice(&1.75_f32.to_le_bytes());
        for (i, v) in [1.0_f32, 2.0, 3.0].into_iter().enumerate() {
            raw[1780 + i * 4..1784 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [4.0_f32, 5.0, 6.0].into_iter().enumerate() {
            raw[1844 + i * 4..1848 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        raw[1996..1998].copy_from_slice(&3_i16.to_le_bytes());
        for (i, v) in [7.0_f32, 8.0, 9.0].into_iter().enumerate() {
            raw[2000 + i * 4..2004 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [10.0_f32, 11.0, 12.0].into_iter().enumerate() {
            raw[2012 + i * 4..2016 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        raw[2048..2052].copy_from_slice(&1.25_f32.to_le_bytes());
        raw[2144..2148].copy_from_slice(&4_i32.to_le_bytes());
        raw[2148..2152].copy_from_slice(&6_i32.to_le_bytes());
        raw[2212..2221].copy_from_slice(b"truck.ini");
        raw[2242..2247].copy_from_slice(b"SEC01");
        raw[2272..2277].copy_from_slice(b"TECH0");
        raw[2302..2308].copy_from_slice(b"ALT698");
        raw[2322..2327].copy_from_slice(b"CABCL");
        raw[2342..2347].copy_from_slice(b"ZIL54");
        raw[2372..2376].copy_from_slice(&3_i32.to_le_bytes());
        raw[2376..2380].copy_from_slice(&1_i32.to_le_bytes());
        raw[2404..2408].copy_from_slice(&0.3_f32.to_le_bytes());

        let rec = CarTypeRecord::from_wire_bytes(&raw);
        assert_eq!(rec.init_mat[0], 1.0);
        assert_eq!(rec.init_inv_mat[0], 2.0);
        assert_eq!(rec.mass_96, 5000.0);
        assert_eq!(rec.wheel_radius, 0.45);
        assert_eq!(rec.fuel_coeff_12, 12.5);
        assert_eq!(rec.fuel_coeff_16, 0.85);
        assert_eq!(rec.gear_count, 6);
        assert_eq!(rec.fuel_factor, 1.75);
        assert_eq!(rec.roll_speed_factor, 0.25);
        assert_eq!(rec.air_drag, 0.35);
        assert_eq!(rec.max_torque, 600.0);
        assert_eq!(rec.engine_brake, 1.5);
        assert_eq!(rec.final_drive, 4.1);
        assert_eq!(rec.gear_ratio[0], -3.5);
        assert_eq!(rec.gear_ratio[2], 3.2);
        assert_eq!(rec.torque_rpm, 220.0);
        assert_eq!(rec.drivetrain_spec().wheel_radius, 0.45);
        assert_eq!(rec.drivetrain_spec().fuel_coeff_12, 12.5);
        assert_eq!(rec.drivetrain_spec().fuel_coeff_16, 0.85);
        assert_eq!(rec.wheel_drive_flags[0], 1);
        assert_eq!(rec.wheel_steer_flags[0], 1);
        assert_eq!(rec.wheel_brake_flags[0], 1);
        assert_eq!(rec.wheel_mounts_424[7][0], -1.5);
        assert_eq!(rec.spare_wheel_mounts_520[7][0], 2.5);
        assert_eq!(rec.has_corners_712, 1);
        assert_eq!(rec.susp_min_716[7], 0.15);
        assert_eq!(rec.susp_travel_748[7], 0.35);
        assert_eq!(rec.wheel_stiffness_780[0], 12500.0);
        assert_eq!(rec.wheel_damping_812[0], 1.2);
        assert_eq!(rec.num_pts_a, 4);
        assert_eq!(rec.num_planes, 6);
        assert_eq!(rec.outer_radius, 5.25);
        assert_eq!(rec.inner_radius, 1.75);
        assert_eq!(rec.short_param_1996, 3);
        assert_eq!(rec.wheel_count_2144, 4);
        assert_eq!(rec.total_wheel_count_2148, 6);
        assert_eq!(rec.ini_path_2212, "truck.ini");
        assert_eq!(rec.section_name_2242, "SEC01");
        assert_eq!(rec.tail_params_2404[0], 0.3);
        assert_eq!(rec.costs(), (25000.0, 5000.0));
        assert_eq!(rec.point(0), Some([1.0, 2.0, 3.0]));
        assert_eq!(rec.point(-1), Some([4.0, 5.0, 6.0]));
        assert_eq!(rec.tractor_pt, [7.0, 8.0, 9.0]);
        assert_eq!(rec.trailer_pt, [10.0, 11.0, 12.0]);
        assert_eq!(rec.hitch_z, 1.25);
        assert_eq!(rec.tractor_hitch_len(), 1.25);
        assert_eq!(rec.tach_rpm_cap(), rec.gauge_params_2056[2]);
        assert_eq!(rec.tech_name, "TECH0");
        assert_eq!(rec.name_698166, "ALT698");
        assert_eq!(rec.cab_cl_name, "CABCL");
        assert_eq!(rec.type_name, "ZIL54");
        assert_eq!(rec.category, 3);
        assert_eq!(rec.fuel_flag, 1);

        assert!(matches!(
            CarTypeCatalog::parse_vehicle_tech(&[0, 1]),
            Err(CatalogError::Truncated {
                needed: 4,
                actual: 2
            })
        ));
        assert!(matches!(
            CarTypeCatalog::parse_vehicle_tech(&(-5_i32).to_le_bytes()),
            Err(CatalogError::InvalidHeader(_))
        ));
    }

    #[test]
    fn dynamic_catalog_accepts_over_80_types_and_over_35_models() {
        let mut raw_types = vec![0u8; 85 * CAR_TYPE_RECORD_SIZE];
        let last_type_off = 84 * CAR_TYPE_RECORD_SIZE;
        raw_types[last_type_off + 2342..last_type_off + 2347].copy_from_slice(b"MOD85");
        let mut types = CarTypeCatalog::default();
        types.load_from_raw([85, 0, 85, 85, 85, 85, 85, 85], &raw_types, true);
        assert_eq!(types.active_count(), 85);
        assert_eq!(types.find_by_name("MOD85"), Some(84));

        let mut raw_models = vec![0u8; 42 * CAR_MODEL_RECORD_SIZE];
        let last_model_off = 41 * CAR_MODEL_RECORD_SIZE;
        raw_models[last_model_off..last_model_off + 6].copy_from_slice(b"OBJ_42");
        let mut models = CarModelCatalog::default();
        models
            .load_from_raw([42, 0, 30, 30, 30, 30, 42, 42], &raw_models)
            .expect("load 42 models");
        assert_eq!(models.active_count(), 42);
        assert_eq!(models.find_by_name("OBJ_42"), Some(41));
        let idx = crate::ids::ModelId::from_catalog(41)
            .and_then(crate::ids::ModelId::catalog_index)
            .expect("id 41");
        assert_eq!(
            models.records.get(idx).map(|m| m.name.as_str()),
            Some("OBJ_42")
        );
    }

    #[test]
    fn category_of_preserves_retail_groups_and_reads_mod_record_category() {
        let mut types = CarTypeCatalog {
            type_groups: [9, 0, 1, 2, 3, 4, 5, 6],
            records: vec![CarTypeRecord::default(); 9],
            cache_valid: true,
        };
        // Retail slots ignore zeroed `rec.category` (preserving synthetic test parity).
        for expected in 0..6 {
            assert_eq!(types.category_of(expected), Some(expected));
        }
        // Appended modular slots (`>= type_groups[7]`) read `rec.category` directly.
        types.records[6].category = 0; // car
        types.records[7].category = 1; // lorry
        types.records[8].category = 2; // tractor
        assert_eq!(types.category_of(6), Some(0));
        assert_eq!(types.category_of(7), Some(1));
        assert_eq!(types.category_of(8), Some(2));
        assert_eq!(types.category_of(-1), None);
        assert_eq!(types.category_of(9), None);
    }
}
