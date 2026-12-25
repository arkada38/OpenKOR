//! Modular vehicle package discovery (`vehicles/<id>/vehicle.ini` + `.glb` CPU probe),
//! physics/collision `CarTypeRecord` synthesis, and `CarModelRuntime` registration.
//!
//! Pure headless domain code (`#![forbid(unsafe_code)]`, zero GPU/UI/audio dependencies,
//! deterministic `BTreeMap` ordering, `Vfs`-only I/O).

use std::collections::BTreeMap;

use openkor_ai::saveload::{
    DriverRecWire, PlayerBody, PlydSubchunk, PresentSubchunk, TotlSection, TotlStream,
};
use openkor_ai::world::AiWorld;
use openkor_formats::gltf::parse_glb_vfs;
use openkor_formats::vehicle_mod::{
    GlbLampKind, GlbVehicleProbe, MAX_VEHICLE_PAINT_PRESETS, VehicleModManifest,
    probe_glb_vehicle_geometry,
};
use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::VehicleResDesc300;
use openkor_math::Mat3x4;
use openkor_physics::drivetrain::{cruise_ratio, top_speed_ratio};
use openkor_physics::vehicle_physics::MAX_WHEELS;
use openkor_vfs::Vfs;

use crate::catalog::{
    CarCatalog, CarTypeRecord, compute_object_bbox_inertia, finalize_object_planes_and_shadow,
};
use crate::pl1_save::{OkorVehCarTypeEntry, OkorVehDescrEntry, OkorVehMap, Pl1SaveStreams};
use crate::resource_table::WorldResourceTable;
use crate::v3;
use crate::vehicle::CarModelRuntime;

/// Hard upper bound on active `CarTypeCatalog` entries (`type_and_variant = car_type + sub * 1000`).
pub const MAX_ACTIVE_CAR_TYPES: usize = 999;

/// Single validated modular vehicle package discovered under `vehicles/<id>/`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModVehicleEntry {
    pub id: String,
    pub dir_path: String,
    pub model_path: String,
    pub preview_path: Option<String>,
    pub cabin_model_path: Option<String>,
    pub cabin_ini_path: Option<String>,
    pub manifest: VehicleModManifest,
    pub probe: GlbVehicleProbe,
    /// Assigned slot in `CarTypeCatalog` (`< retail_type_count` for override, `>=` for added).
    pub car_type_idx: usize,
    /// Retail template slot (`< retail_type_count`) resolved from `manifest.inherit`.
    pub inherit_car_type_idx: usize,
    /// True when `id` matched an existing retail `type_name` (opt-in Modern override).
    pub is_retail_override: bool,
    /// Active wheel count (`4` or `6`).
    pub wheel_count: usize,
    /// World rest wheel hubs in OpenKOR Z-up meters (from `.glb` probe, or inherited mounts).
    pub glb_wheel_hubs: [[f32; 3]; MAX_WHEELS],
    /// Paint RGB presets (`1..=6`).
    pub paint_presets: Vec<[f32; 3]>,
}

impl ModVehicleEntry {
    /// Returns the `[R, G, B]` paint tint for `sub_model` (`0..paint_presets.len()`), defaulting
    /// to white when out of range.
    #[must_use]
    pub fn paint_tint(&self, sub_model: i32) -> [f32; 3] {
        let idx = usize::try_from(sub_model).unwrap_or(0);
        self.paint_presets
            .get(idx)
            .or_else(|| self.paint_presets.first())
            .copied()
            .unwrap_or([1.0, 1.0, 1.0])
    }
}

/// Deterministic registry of all validated modular vehicle packages loaded at boot.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModVehicleCatalog {
    /// Snapshot of `CarTypeCatalog::active_count()` before any mod appends (`== type_groups[7]`).
    pub retail_type_count: usize,
    /// Validated entries sorted deterministically by lowercase `id`.
    pub entries: Vec<ModVehicleEntry>,
    /// Non-fatal discovery/validation warnings recorded for skipped packages.
    pub warnings: Vec<String>,
    by_car_type: BTreeMap<usize, usize>,
    by_id_lower: BTreeMap<String, usize>,
}

impl ModVehicleCatalog {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn get_by_car_type(&self, car_type: i32) -> Option<&ModVehicleEntry> {
        let idx = usize::try_from(car_type).ok()?;
        let &pos = self.by_car_type.get(&idx)?;
        self.entries.get(pos)
    }

    #[must_use]
    pub fn get_by_id(&self, id: &str) -> Option<&ModVehicleEntry> {
        let &pos = self.by_id_lower.get(&id.to_ascii_lowercase())?;
        self.entries.get(pos)
    }

    pub fn iter(&self) -> impl Iterator<Item = &ModVehicleEntry> {
        self.entries.iter()
    }

    /// Returns newly added (`!is_retail_override`) entries in deterministic alphabetical order.
    pub fn added_entries(&self) -> impl Iterator<Item = &ModVehicleEntry> {
        self.entries.iter().filter(|e| !e.is_retail_override)
    }

    /// Returns newly added `buyable = true` entries in deterministic order (used by CB Radio).
    pub fn buyable_added_entries(&self) -> impl Iterator<Item = &ModVehicleEntry> {
        self.entries
            .iter()
            .filter(|e| !e.is_retail_override && e.manifest.buyable)
    }
}

fn find_retail_type_index(catalog: &CarCatalog, retail_count: usize, name: &str) -> Option<usize> {
    let needle = name.trim();
    if needle.is_empty() {
        return None;
    }
    let slice = &catalog.types.records[..retail_count.min(catalog.types.records.len())];
    slice
        .iter()
        .position(|r| r.type_name.eq_ignore_ascii_case(needle))
        .or_else(|| {
            slice
                .iter()
                .position(|r| r.name_698166.eq_ignore_ascii_case(needle))
        })
        .or_else(|| {
            slice
                .iter()
                .position(|r| r.tech_name.eq_ignore_ascii_case(needle))
        })
}

fn vfs_file_exists(vfs: &dyn Vfs, path: &str) -> bool {
    vfs.stat(path).is_ok_and(|m| !m.is_dir)
}

/// Scans `vehicles/*/vehicle.ini` deterministically across the mounted [`Vfs`], probes each
/// package's `exterior.glb` purely on CPU, synthesizes `CarTypeRecord` physics/hull/markers
/// for added vehicles (appending at `>= retail_count` without mutating `type_groups[1..=7]`),
/// and records opt-in retail overrides without mutating vanilla geometry.
pub fn discover_and_register_mod_vehicles(
    vfs: &dyn Vfs,
    catalog: &mut CarCatalog,
) -> ModVehicleCatalog {
    let retail_count = catalog.types.active_count();
    let mut out = ModVehicleCatalog {
        retail_type_count: retail_count,
        entries: Vec::new(),
        warnings: Vec::new(),
        by_car_type: BTreeMap::new(),
        by_id_lower: BTreeMap::new(),
    };

    let Ok(dir_entries) = vfs.list_dir("vehicles") else {
        return out;
    };

    // Deterministic alphabetical discovery across all OSes and OverlayVfs layers.
    let mut folders: BTreeMap<String, String> = BTreeMap::new();
    for entry in dir_entries {
        if entry.is_dir {
            folders.insert(entry.name.to_ascii_lowercase(), entry.name);
        }
    }

    for (id_lower, folder_name) in folders {
        let dir_path = format!("vehicles/{folder_name}");
        let ini_path = format!("{dir_path}/vehicle.ini");
        let Ok(ini_bytes) = vfs.read(&ini_path) else {
            continue;
        };
        let Ok(ini_text) = std::str::from_utf8(&ini_bytes) else {
            out.warnings.push(format!(
                "mod_vehicles: skipping '{ini_path}' (invalid UTF-8)"
            ));
            continue;
        };
        let manifest = match VehicleModManifest::parse_ini(&folder_name, ini_text) {
            Ok(m) => m,
            Err(err) => {
                out.warnings
                    .push(format!("mod_vehicles: skipping '{ini_path}': {err}"));
                continue;
            }
        };

        let Some(inherit_idx) = find_retail_type_index(catalog, retail_count, &manifest.inherit)
        else {
            out.warnings.push(format!(
                "mod_vehicles: skipping '{}' — unknown retail inherit '{}'",
                manifest.id, manifest.inherit
            ));
            continue;
        };

        let existing_retail_idx = catalog.types.records
            [..retail_count.min(catalog.types.records.len())]
            .iter()
            .position(|r| r.type_name.eq_ignore_ascii_case(&manifest.id));
        let is_retail_override = existing_retail_idx.is_some();

        if !is_retail_override && catalog.types.active_count() >= MAX_ACTIVE_CAR_TYPES {
            out.warnings.push(format!(
                "mod_vehicles: skipping '{}' — active car type count reached ceiling {MAX_ACTIVE_CAR_TYPES}",
                manifest.id
            ));
            continue;
        }

        let model_path = format!("{dir_path}/{}", manifest.model_file);
        let scene = match parse_glb_vfs(vfs, &model_path) {
            Ok(s) => s,
            Err(err) => {
                out.warnings.push(format!(
                    "mod_vehicles: skipping '{}' — failed to parse '{model_path}': {err}",
                    manifest.id
                ));
                continue;
            }
        };
        let probe = match probe_glb_vehicle_geometry(&scene, manifest.scale, manifest.offset) {
            Ok(p) => p,
            Err(err) => {
                out.warnings.push(format!(
                    "mod_vehicles: skipping '{}' — invalid .glb vehicle geometry in '{model_path}': {err}",
                    manifest.id
                ));
                continue;
            }
        };

        let preview_candidate = format!("{dir_path}/{}", manifest.preview_file);
        let preview_path = vfs_file_exists(vfs, &preview_candidate).then_some(preview_candidate);

        let cabin_model_candidate = manifest
            .cabin_model
            .as_ref()
            .map(|rel| format!("{dir_path}/{rel}"))
            .unwrap_or_else(|| format!("{dir_path}/cabin.glb"));
        let cabin_model_path =
            vfs_file_exists(vfs, &cabin_model_candidate).then_some(cabin_model_candidate);

        let cabin_ini_candidate = manifest
            .cabin_ini
            .as_ref()
            .map(|rel| format!("{dir_path}/{rel}"))
            .unwrap_or_else(|| format!("{dir_path}/cabin.ini"));
        let cabin_ini_path =
            vfs_file_exists(vfs, &cabin_ini_candidate).then_some(cabin_ini_candidate);

        let inherit_rec = catalog.types.records[inherit_idx].clone();
        let wheel_count = if probe.wheels.len() == 4 || probe.wheels.len() == 6 {
            probe.wheels.len()
        } else {
            usize::try_from(inherit_rec.wheel_count_2144)
                .unwrap_or(4)
                .clamp(4, 6)
        };
        let mut glb_wheel_hubs = [[0.0_f32; 3]; MAX_WHEELS];
        if probe.wheels.len() == 4 || probe.wheels.len() == 6 {
            for w in &probe.wheels {
                if (w.slot as usize) < MAX_WHEELS {
                    glb_wheel_hubs[w.slot as usize] = w.hub_pos;
                }
            }
        } else {
            glb_wheel_hubs[..wheel_count]
                .copy_from_slice(&inherit_rec.wheel_mounts_424[..wheel_count]);
        }

        let car_type_idx = if let Some(ridx) = existing_retail_idx {
            // Retail override: preserve vanilla CarTypeRecord geometry so GraphicsPreset::Classic
            // restores unmodified TRUCKS.B3D cleanly.
            ridx
        } else {
            let new_idx = catalog.types.active_count();
            let rec = synthesize_car_type_record(&inherit_rec, &manifest, &probe);
            if new_idx < catalog.types.records.len() {
                catalog.types.records[new_idx] = rec;
            } else {
                catalog.types.records.push(rec);
            }
            // Update ONLY type_groups[0]; keep type_groups[1..=7] immutable.
            catalog.types.type_groups[0] = (new_idx + 1) as i32;
            new_idx
        };

        let paint_presets = manifest.paint_presets.clone();
        let entry_pos = out.entries.len();
        out.by_car_type.insert(car_type_idx, entry_pos);
        out.by_id_lower.insert(id_lower, entry_pos);
        out.entries.push(ModVehicleEntry {
            id: manifest.id.clone(),
            dir_path,
            model_path,
            preview_path,
            cabin_model_path,
            cabin_ini_path,
            manifest,
            probe,
            car_type_idx,
            inherit_car_type_idx: inherit_idx,
            is_retail_override,
            wheel_count,
            glb_wheel_hubs,
            paint_presets,
        });
    }

    out
}

/// Synthesizes a complete [`CarTypeRecord`] for a newly added modular vehicle from its retail
/// template `inherit`, validated [`VehicleModManifest`], and CPU [`GlbVehicleProbe`].
#[must_use]
pub fn synthesize_car_type_record(
    inherit: &CarTypeRecord,
    manifest: &VehicleModManifest,
    probe: &GlbVehicleProbe,
) -> CarTypeRecord {
    let mut rec = inherit.clone();
    rec.type_name = manifest.id.clone();
    rec.tech_name = manifest.display_name.clone();
    rec.name_698166 = manifest.id.clone();
    // Preserve inherited retail `CABINES.B3D` cabin prefix so vehicles without a custom `cabin.glb`
    // fall back to their donor's interior (`Bmw`/`Gazel`/`Daf`/`Zil`) instead of always `ZilCab`.
    rec.cab_cl_name = if !inherit.cab_cl_name.is_empty() {
        inherit.cab_cl_name.clone()
    } else {
        inherit.type_name.clone()
    };
    rec.category = manifest.category.as_category_i32();
    rec.init_mat = Mat3x4::IDENTITY.m;
    rec.init_inv_mat = Mat3x4::IDENTITY.m;
    rec.has_init_pos_860 = 1;
    rec.has_corners_712 = 1;

    if let Some(mass) = manifest.mass_kg {
        rec.mass_96 = mass;
    }
    if let Some(payload) = manifest.payload_kg {
        // Retail offset +272 (`base_cost`) stores `cargo_and_body_pick_load` (kg).
        rec.base_cost = payload;
    }

    // Power override: scale `max_torque` proportionally from the inherited category baseline.
    if let Some(hp) = manifest.power_hp {
        let baseline_hp = match inherit.category {
            0 => 150.0_f32,
            1 => 220.0_f32,
            _ => 360.0_f32,
        };
        if rec.max_torque > 0.0 {
            rec.max_torque = (rec.max_torque * (hp / baseline_hp)).clamp(40.0, 25_000.0);
        } else {
            rec.max_torque = (hp * 3.0).clamp(40.0, 25_000.0);
        }
    }

    // Gear count override: interpolate monotonically decreasing ratios when expanding gears.
    if let Some(gc) = manifest.gear_count {
        let gc = gc.clamp(1, 14);
        let old_gc = rec.gear_count.clamp(1, 14);
        let first_ratio = rec.gear_ratio[1].max(3.5);
        let mut last_ratio = 0.85_f32;
        for i in (1..=old_gc as usize).rev() {
            if rec.gear_ratio[i] > 0.05 {
                last_ratio = rec.gear_ratio[i];
                break;
            }
        }
        let needs_interp = gc > old_gc
            || (1..=gc as usize)
                .any(|i| !rec.gear_ratio[i].is_finite() || rec.gear_ratio[i] <= 0.05);
        if needs_interp {
            if gc == 1 {
                rec.gear_ratio[1] = first_ratio;
            } else {
                let ratio_span = (last_ratio / first_ratio).clamp(0.05, 0.99);
                for (i, slot) in rec
                    .gear_ratio
                    .iter_mut()
                    .enumerate()
                    .take(gc as usize + 1)
                    .skip(1)
                {
                    let t = (i - 1) as f32 / (gc - 1) as f32;
                    *slot = first_ratio * ratio_span.powf(t);
                }
            }
        }
        for i in (gc as usize + 1)..rec.gear_ratio.len() {
            rec.gear_ratio[i] = 0.0;
        }
        rec.gear_count = gc;
    }

    // Wheel mounts & 4/6-wheel suspension copy.
    if probe.wheels.len() == 4 || probe.wheels.len() == 6 {
        let n = probe.wheels.len();
        rec.wheel_count_2144 = n as i32;
        rec.total_wheel_count_2148 = n as i32;

        let avg_radius = probe.wheels.iter().map(|w| w.radius).sum::<f32>() / (n as f32);
        rec.wheel_radius = manifest
            .wheel_radius
            .unwrap_or_else(|| avg_radius.clamp(0.15, 2.0));

        rec.wheel_mounts_424 = [[0.0; 3]; 8];
        for w in &probe.wheels {
            rec.wheel_mounts_424[w.slot as usize] = w.hub_pos;
        }

        let inherit_awd = inherit.wheel_drive_flags[0] != 0 || inherit.wheel_drive_flags[1] != 0;
        rec.wheel_drive_flags = [0; 8];
        rec.wheel_steer_flags = [0; 8];
        rec.wheel_brake_flags = [0; 8];
        for i in 0..n {
            rec.wheel_brake_flags[i] = 1;
            if i < 2 {
                rec.wheel_steer_flags[i] = 1;
                if inherit_awd {
                    rec.wheel_drive_flags[i] = 1;
                }
            } else {
                rec.wheel_drive_flags[i] = 1;
            }
        }

        // Copy rear-axle suspension into [4..6] when a 6-wheel mod inherits a 4-wheel donor.
        if n == 6
            && (inherit.wheel_count_2144 < 6
                || rec.wheel_stiffness_780[4] <= 0.0
                || rec.wheel_stiffness_780[5] <= 0.0)
        {
            for k in 0..2 {
                rec.susp_min_716[4 + k] = rec.susp_min_716[2 + k];
                rec.susp_travel_748[4 + k] = rec.susp_travel_748[2 + k];
                rec.wheel_stiffness_780[4 + k] = rec.wheel_stiffness_780[2 + k];
                rec.wheel_damping_812[4 + k] = rec.wheel_damping_812[2 + k];
            }
        }
    } else if let Some(r) = manifest.wheel_radius {
        rec.wheel_radius = r;
    }

    // Top-speed override: scale final_drive proportionally and recompute cached drivetrain curves.
    if let Some(target_kmh) = manifest.top_speed_kmh {
        let target_mps = target_kmh / 3.6;
        let current_ts = top_speed_ratio(&rec.drivetrain_spec(), rec.mass_96.max(500.0));
        let cur_mps = if current_ts.speed > 1.0 {
            current_ts.speed
        } else if rec.top_speed_124 > 1.0 {
            rec.top_speed_124
        } else {
            target_mps
        };
        if rec.final_drive > 0.0 && target_mps > 1.0 {
            rec.final_drive = (rec.final_drive * (cur_mps / target_mps)).clamp(0.4, 25.0);
        }
    }

    // Recompute cached drivetrain top/cruise parameters when drivetrain fields changed.
    if manifest.mass_kg.is_some()
        || manifest.power_hp.is_some()
        || manifest.top_speed_kmh.is_some()
        || manifest.gear_count.is_some()
        || manifest.wheel_radius.is_some()
        || !probe.wheels.is_empty()
    {
        let mass = rec.mass_96.max(500.0);
        let tsr = top_speed_ratio(&rec.drivetrain_spec(), mass);
        if tsr.speed > 0.5 && tsr.speed.is_finite() {
            rec.fuel_factor = tsr.ratio as f32;
            rec.top_speed_124 = tsr.speed;
            rec.top_rpm_132 = tsr.rpm;
            rec.top_gear_148 = tsr.gear;
            if let Some(inv) = tsr.inverse {
                rec.top_inv_164 = inv;
            }
            rec.top_ratio_120 = (rec.top_inv_164 * 1000.0) / rec.top_speed_124;
        } else if let Some(kmh) = manifest.top_speed_kmh {
            rec.top_speed_124 = kmh / 3.6;
        }
        let cr = cruise_ratio(&rec.drivetrain_spec(), mass, 0);
        if cr.speed > 0.5 && cr.speed.is_finite() {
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
            rec.cruise_ratio_116 = (rec.top_param_168 * 1000.0) / rec.cruise_speed_128;
        }
    }

    // Explicit 8-corner / 4-base / 6-plane AABB collision hull synthesis from `.glb` body bounds.
    if let Some((mut lo, mut hi)) = probe.body_bbox {
        for c in 0..3 {
            if hi[c] - lo[c] < 1.05 {
                let mid = 0.5 * (lo[c] + hi[c]);
                lo[c] = mid - 0.525;
                hi[c] = mid + 0.525;
            }
        }
        let corners = [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [lo[0], hi[1], hi[2]],
            [hi[0], hi[1], hi[2]],
        ];
        rec.pts_a = [[0.0; 3]; 20];
        rec.pts_b = [[0.0; 3]; 20];
        rec.pts_a[..8].copy_from_slice(&corners);
        rec.num_pts_a = 8;
        rec.num_pts_b = 0;

        rec.pts_4 = [
            [lo[0], hi[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
        ];
        rec.num_pts_4 = 4;

        let planes = [
            [1.0, 0.0, 0.0, -hi[0]],
            [-1.0, 0.0, 0.0, lo[0]],
            [0.0, 1.0, 0.0, -hi[1]],
            [0.0, -1.0, 0.0, lo[1]],
            [0.0, 0.0, 1.0, -hi[2]],
            [0.0, 0.0, -1.0, lo[2]],
        ];
        rec.planes = [[0.0; 4]; 20];
        rec.planes[..6].copy_from_slice(&planes);
        rec.num_planes = 6;

        let center = [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ];
        rec.hull_center_848 = center;

        if let Ok(Some(bi)) =
            compute_object_bbox_inertia(&corners, center, rec.mass_96.max(500.0), rec.category)
        {
            rec.bbox_size = bi.bbox_size;
            rec.bbox_min = bi.bbox_min;
            rec.bbox_max = bi.bbox_max;
            rec.outer_radius = bi.outer_radius;
            rec.inertia_412 = bi.inertia;
            let ps = finalize_object_planes_and_shadow(&planes, center, bi.outer_radius, 0.5, b"z");
            rec.inner_radius = ps.inner_radius;
        }
    }

    // Optional marker overrides (manifest takes precedence over `.glb` Empty markers).
    if let Some(hitch) = manifest.hitch_pos.or(probe.hitch_pos) {
        rec.tractor_pt = hitch;
        rec.hitch_z = hitch[2].abs().max(0.5);
    }
    if let Some(eye) = manifest.eye_pos.or(probe.driver_eye) {
        rec.cg_offset_396 = eye;
    }
    if let Some(ml) = probe.mirror_l {
        rec.points[0] = ml;
        rec.num_points = rec.num_points.max(1);
    }
    if let Some(mr) = probe.mirror_r {
        rec.points[2] = mr;
        rec.num_points = rec.num_points.max(3);
    }
    if let Some(l) = probe.lamps.get(&GlbLampKind::HeadL) {
        rec.cam_lamp_vecs_1856[5] = l.pos;
    }
    if let Some(l) = probe.lamps.get(&GlbLampKind::HeadR) {
        rec.cam_lamp_vecs_1856[6] = l.pos;
    }
    if let Some(l) = probe.lamps.get(&GlbLampKind::BrakeL) {
        rec.cam_lamp_vecs_1856[7] = l.pos;
    }
    if let Some(l) = probe.lamps.get(&GlbLampKind::BrakeR) {
        rec.cam_lamp_vecs_1856[8] = l.pos;
    }
    if let Some(l) = probe.lamps.get(&GlbLampKind::ReverseL) {
        rec.cam_lamp_vecs_1856[9] = l.pos;
    }
    if let Some(l) = probe.lamps.get(&GlbLampKind::ReverseR) {
        rec.cam_lamp_vecs_1856[10] = l.pos;
    }

    rec
}

/// Builds a [`CarModelRuntime`] for a newly added (`!is_retail_override`) modular vehicle so
/// `rebuild_wheel_mats` and `set_sub_model` work identically to `TRUCKS.B3D` retail models.
#[must_use]
pub fn synthesize_car_model_runtime(
    entry: &ModVehicleEntry,
    rec: &CarTypeRecord,
) -> CarModelRuntime {
    let mut model = CarModelRuntime {
        body_frame_704: Mat3x4::IDENTITY,
        body_frame_inv_752: Mat3x4::IDENTITY,
        cg_offset_800: v3(rec.hull_center_848),
        body_node_radius: rec.outer_radius.max(1.0),
        ..CarModelRuntime::default()
    };
    for i in 0..entry.wheel_count.min(MAX_WHEELS) {
        model.wheel_frames_272[i] = Mat3x4::translation(v3(entry.glb_wheel_hubs[i]));
    }
    let cluster_count = entry
        .paint_presets
        .len()
        .clamp(1, MAX_VEHICLE_PAINT_PRESETS);
    for slot in model.has_cluster_984.iter_mut().take(cluster_count) {
        *slot = true;
    }
    model
}

fn visit_totl_driver_recs_mut(totl: &mut TotlStream, mut f: impl FnMut(&mut DriverRecWire)) {
    for sec in &mut totl.sections {
        match sec {
            TotlSection::Plrs(players) => {
                for pl in players {
                    if let PlayerBody::Plyd(subs) = &mut pl.body {
                        for sub in subs {
                            match sub {
                                PlydSubchunk::Pveh(drv) | PlydSubchunk::Sveh(drv) => f(drv),
                                _ => {}
                            }
                        }
                    }
                }
            }
            TotlSection::Prss(presents) => {
                for pr in presents {
                    for sub in &mut pr.subchunks {
                        if let PresentSubchunk::Vhcl(drv) = sub {
                            f(drv);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Scans saved `ANM` resource entries and `XAI` `TotlStream` (`Pveh`, `Sveh`,
/// `PresentSubchunk::Vhcl` across both `vehicle_a` and `vehicle_b`). Returns `None` when
/// zero modular vehicles are referenced so vanilla `.pl1` saves omit `OKOR_VEH` completely.
#[must_use]
pub fn build_okor_veh_map_for_save(
    resources: &WorldResourceTable,
    xai_bytes: &[u8],
    catalog: &CarCatalog,
    mod_vehicles: &ModVehicleCatalog,
    ai: &AiWorld,
) -> Option<OkorVehMap> {
    if mod_vehicles.is_empty() {
        return None;
    }
    let retail_types = mod_vehicles.retail_type_count;
    let retail_descrs = ai.retail_vehicle_descr_count;
    let mut map = OkorVehMap::default();

    let mut record_car_type = |ct: usize| {
        if ct < retail_types || map.car_types.contains_key(&ct) {
            return;
        }
        if let Some(entry) = mod_vehicles.get_by_car_type(ct as i32) {
            let inherit_retail_name = catalog
                .types
                .get(entry.inherit_car_type_idx)
                .map(|r| r.type_name.clone())
                .unwrap_or_else(|| entry.manifest.inherit.clone());
            map.car_types.insert(
                ct,
                OkorVehCarTypeEntry {
                    vehicle_id: entry.id.clone(),
                    inherit_retail_name,
                },
            );
        }
    };

    for entry in resources.iter_entries() {
        if entry.id / 1000 != 100 || entry.data.len() != VehicleResDesc300::WIRE_SIZE {
            continue;
        }
        if let Ok(desc) = VehicleResDesc300::decode_exact(&entry.data) {
            let ct = desc.type_and_variant % 1000;
            if let Ok(ct_u) = usize::try_from(ct) {
                record_car_type(ct_u);
            }
        }
    }

    if let Ok(mut totl) = TotlStream::decode(xai_bytes) {
        let mut seen_descrs = std::collections::BTreeSet::<usize>::new();
        visit_totl_driver_recs_mut(&mut totl, |drv| {
            for raw in [drv.vehicle_a, drv.vehicle_b] {
                if raw < i32::MAX as u32 {
                    let idx = raw as usize;
                    if idx >= retail_descrs && idx < ai.vehicles.len() {
                        seen_descrs.insert(idx);
                    }
                }
            }
        });
        for idx in seen_descrs {
            let vd = &ai.vehicles[idx];
            if let Some(entry) = mod_vehicles.get_by_car_type(vd.tech_type_idx) {
                let inherit_retail_name = catalog
                    .types
                    .get(entry.inherit_car_type_idx)
                    .map(|r| r.type_name.clone())
                    .unwrap_or_else(|| entry.manifest.inherit.clone());
                record_car_type(entry.car_type_idx);
                map.vehicle_descrs.insert(
                    idx,
                    OkorVehDescrEntry {
                        vehicle_id: entry.id.clone(),
                        paint_slot: vd.owner_kind.max(0),
                        inherit_retail_name,
                    },
                );
            }
        }
    }

    (!map.is_empty()).then_some(map)
}

/// Remaps saved `ANM` `VehicleResDesc300::type_and_variant` and `XAI` `TotlStream`
/// (`Pveh`, `Sveh`, `PresentSubchunk::Vhcl` across both `vehicle_a` and `vehicle_b`) using
/// the save's `OKOR_VEH` stream. Missing mods fall back cleanly to their saved `inherit`
/// retail vehicle with `sub_variant = 0` and return non-fatal warnings.
pub fn remap_loaded_save_mod_vehicles(
    streams: &mut Pl1SaveStreams,
    catalog: &CarCatalog,
    mod_vehicles: &ModVehicleCatalog,
    ai: &AiWorld,
) -> Vec<String> {
    let Some(okor_veh) = streams.okor_veh.as_ref().filter(|m| !m.is_empty()) else {
        return Vec::new();
    };
    let retail_types = mod_vehicles
        .retail_type_count
        .max(usize::try_from(catalog.types.type_groups[7]).unwrap_or(0));
    let retail_descrs = ai.retail_vehicle_descr_count.min(ai.vehicles.len());
    let mut warnings = Vec::new();
    let mut warned_missing = std::collections::BTreeSet::<String>::new();

    // 1. Build CarType remap table: saved_ct -> (resolved_ct, fell_back).
    let mut ct_remap = BTreeMap::<usize, (usize, bool)>::new();
    for (&saved_ct, entry) in &okor_veh.car_types {
        if let Some(cur) = mod_vehicles.get_by_id(&entry.vehicle_id) {
            ct_remap.insert(saved_ct, (cur.car_type_idx, false));
        } else {
            let fallback_ct =
                find_retail_type_index(catalog, retail_types, &entry.inherit_retail_name)
                    .unwrap_or(0);
            ct_remap.insert(saved_ct, (fallback_ct, true));
            if warned_missing.insert(entry.vehicle_id.to_ascii_lowercase()) {
                warnings.push(format!(
                    "Modular vehicle '{}' is not installed; falling back to '{}'",
                    entry.vehicle_id, entry.inherit_retail_name
                ));
            }
        }
    }

    // 2. Build VehicleDescr remap table: saved_descr -> resolved_descr.
    let mut descr_remap = BTreeMap::<u32, u32>::new();
    for (&saved_idx, entry) in &okor_veh.vehicle_descrs {
        let resolved = ai
            .vehicles
            .iter()
            .position(|v| {
                v.tech_name.eq_ignore_ascii_case(&entry.vehicle_id)
                    && v.owner_kind == entry.paint_slot
            })
            .or_else(|| {
                ai.vehicles
                    .iter()
                    .position(|v| v.tech_name.eq_ignore_ascii_case(&entry.vehicle_id))
            });
        if let Some(cur_idx) = resolved {
            descr_remap.insert(saved_idx as u32, cur_idx as u32);
        } else {
            let fallback_idx = ai.vehicles[..retail_descrs]
                .iter()
                .position(|v| v.tech_name.eq_ignore_ascii_case(&entry.inherit_retail_name))
                .or_else(|| {
                    find_retail_type_index(catalog, retail_types, &entry.inherit_retail_name)
                        .and_then(|ct| {
                            ai.vehicles[..retail_descrs]
                                .iter()
                                .position(|v| v.tech_type_idx == ct as i32)
                        })
                })
                .unwrap_or(0);
            descr_remap.insert(saved_idx as u32, fallback_idx as u32);
            if warned_missing.insert(entry.vehicle_id.to_ascii_lowercase()) {
                warnings.push(format!(
                    "Modular vehicle '{}' is not installed; falling back to '{}'",
                    entry.vehicle_id, entry.inherit_retail_name
                ));
            }
        }
    }

    // 3. Remap ANM `VehicleResDesc300::type_and_variant` (resetting sub_variant = 0 on fallback).
    if !ct_remap.is_empty() {
        for res in streams.resources.iter_entries_mut() {
            if res.id / 1000 != 100 || res.data.len() != VehicleResDesc300::WIRE_SIZE {
                continue;
            }
            if let Ok(mut desc) = VehicleResDesc300::decode_exact(&res.data) {
                let saved_ct = desc.type_and_variant % 1000;
                let saved_sub = desc.type_and_variant / 1000;
                if let Ok(ct_u) = usize::try_from(saved_ct)
                    && let Some(&(new_ct, fell_back)) = ct_remap.get(&ct_u)
                {
                    let new_sub = if fell_back { 0 } else { saved_sub };
                    desc.type_and_variant = new_ct as i32 + new_sub * 1000;
                    res.data = desc.to_bytes().to_vec();
                }
            }
        }
    }

    // 4. Remap XAI `TotlStream` (`Pveh`, `Sveh`, `PresentSubchunk::Vhcl` across vehicle_a & vehicle_b).
    if !descr_remap.is_empty()
        && let Ok(mut totl) = TotlStream::decode(&streams.xai_bytes)
    {
        let mut changed = false;
        visit_totl_driver_recs_mut(&mut totl, |drv| {
            if let Some(&new_a) = descr_remap.get(&drv.vehicle_a) {
                drv.vehicle_a = new_a;
                changed = true;
            }
            if let Some(&new_b) = descr_remap.get(&drv.vehicle_b) {
                drv.vehicle_b = new_b;
                changed = true;
            }
        });
        if changed {
            streams.xai_bytes = totl.encode();
        }
    }

    warnings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{CarModelCatalog, CarTypeCatalog};
    use openkor_vfs::MemoryVfs;

    fn build_minimal_6wheel_glb() -> Vec<u8> {
        let mut bin = Vec::<u8>::new();
        let mut accessors = Vec::<String>::new();
        let mut buffer_views = Vec::<String>::new();
        let mut meshes = Vec::<String>::new();
        let mut nodes = Vec::<String>::new();

        let mut push_box = |name: &str, min: [f32; 3], max: [f32; 3]| {
            let verts = [
                [min[0], min[1], min[2]],
                [max[0], min[1], min[2]],
                [max[0], max[1], max[2]],
                [min[0], max[1], max[2]],
            ];
            let byte_off = bin.len();
            for v in &verts {
                for &f in v {
                    bin.extend_from_slice(&f.to_le_bytes());
                }
            }
            let bv_idx = buffer_views.len();
            buffer_views.push(format!(
                r#"{{"buffer":0,"byteOffset":{byte_off},"byteLength":48}}"#
            ));
            let acc_idx = accessors.len();
            accessors.push(format!(
                r#"{{"bufferView":{bv_idx},"componentType":5126,"count":4,"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
                min[0], min[1], min[2], max[0], max[1], max[2]
            ));
            let mesh_idx = meshes.len();
            meshes.push(format!(
                r#"{{"name":"{name}_mesh","primitives":[{{"attributes":{{"POSITION":{acc_idx}}}}}]}}"#
            ));
            nodes.push(format!(r#"{{"name":"{name}","mesh":{mesh_idx}}}"#));
        };

        // Note: glTF is Y-up (X_ok = x, Y_ok = -z, Z_ok = y).
        push_box("Hull", [-1.2, 0.4, -3.5], [1.2, 2.8, 3.0]);
        // 6 symmetric wheels: front (y_ok=+2.2 => z_gltf=-2.2), rear1 (y_ok=-1.5 => z_gltf=+1.5), rear2 (y_ok=-2.9 => z_gltf=+2.9)
        let hubs_gltf = [
            ("Wheel0", [-1.1, 0.55, -2.2]),
            ("Wheel1", [1.1, 0.55, -2.2]),
            ("Wheel2", [-1.1, 0.55, 1.5]),
            ("Wheel3", [1.1, 0.55, 1.5]),
            ("Wheel4", [-1.1, 0.55, 2.9]),
            ("Wheel5", [1.1, 0.55, 2.9]),
        ];
        for (name, c) in hubs_gltf {
            push_box(
                name,
                [c[0] - 0.15, c[1] - 0.55, c[2] - 0.55],
                [c[0] + 0.15, c[1] + 0.55, c[2] + 0.55],
            );
        }
        nodes.push(r#"{"name":"Hitch","translation":[0.0,1.2,2.0]}"#.to_owned());
        nodes.push(r#"{"name":"Cam_Driver","translation":[-0.6,2.1,-1.4]}"#.to_owned());
        nodes.push(r#"{"name":"MirrorL","translation":[-1.35,2.0,-1.8]}"#.to_owned());
        nodes.push(r#"{"name":"MirrorR","translation":[1.35,2.0,-1.8]}"#.to_owned());
        nodes.push(r#"{"name":"Lamp_HeadL","translation":[-0.9,0.9,-3.0]}"#.to_owned());
        nodes.push(r#"{"name":"Lamp_ReverseL","translation":[-0.8,0.8,3.5]}"#.to_owned());

        let root_children: String = (0..nodes.len())
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[{root_children}]}}],"nodes":[{}],"meshes":[{}],"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,
            nodes.join(","),
            meshes.join(","),
            accessors.join(","),
            buffer_views.join(","),
            bin.len()
        );
        let mut json_bytes = json.into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    fn retail_catalog_with_zil() -> CarCatalog {
        let mut zil = CarTypeRecord {
            type_name: "Zil".to_owned(),
            name_698166: "Zil".to_owned(),
            tech_name: "ZIL 133540".to_owned(),
            category: 1,
            mass_96: 8000.0,
            max_torque: 900.0,
            final_drive: 5.0,
            torque_rpm: 2200.0,
            gear_count: 5,
            ..CarTypeRecord::default()
        };
        zil.gear_ratio[0] = -4.5;
        zil.gear_ratio[1] = 5.0;
        zil.gear_ratio[2] = 3.2;
        zil.gear_ratio[3] = 2.0;
        zil.gear_ratio[4] = 1.3;
        zil.gear_ratio[5] = 0.9;
        zil.wheel_radius = 0.5;
        zil.wheel_count_2144 = 4;
        zil.total_wheel_count_2148 = 4;
        zil.susp_min_716 = [0.1, 0.1, 0.12, 0.12, 0.0, 0.0, 0.0, 0.0];
        zil.susp_travel_748 = [0.3, 0.3, 0.35, 0.35, 0.0, 0.0, 0.0, 0.0];
        zil.wheel_stiffness_780 = [50000.0, 50000.0, 65000.0, 65000.0, 0.0, 0.0, 0.0, 0.0];
        zil.wheel_damping_812 = [4000.0, 4000.0, 5500.0, 5500.0, 0.0, 0.0, 0.0, 0.0];
        zil.wheel_mounts_424[0] = [-1.0, 2.0, 0.5];
        zil.wheel_mounts_424[1] = [1.0, 2.0, 0.5];
        zil.wheel_mounts_424[2] = [-1.0, -2.0, 0.5];
        zil.wheel_mounts_424[3] = [1.0, -2.0, 0.5];

        let mut records = vec![CarTypeRecord::default(); 80];
        records[0] = zil;
        CarCatalog {
            types: CarTypeCatalog {
                type_groups: [1, 0, 0, 1, 1, 1, 1, 1],
                records,
                cache_valid: true,
            },
            models: CarModelCatalog::default(),
        }
    }

    #[test]
    fn mod_vehicles_discovers_synthesizes_6wheel_hull_and_preserves_retail_override() {
        let vfs = MemoryVfs::new();
        let glb = build_minimal_6wheel_glb();
        vfs.create_dir_all("vehicles/scania_r500").unwrap();
        vfs.create_dir_all("vehicles/Zil").unwrap();
        vfs.create_dir_all("vehicles/bad_mod").unwrap();

        // 1. Added 6-wheel tractor inheriting 4-wheel Zil.
        vfs.write(
            "vehicles/scania_r500/vehicle.ini",
            b"[VEHICLE]\nschema_version = 1\ninherit = Zil\ncategory = tractor\ndisplay_name = Scania R500\n\n[PHYSICS]\nmass_kg = 9500\npower_hp = 500\ntop_speed_kmh = 125\ngear_count = 8\n\n[ECONOMY]\nprice = 95000\npayload_kg = 18000\nbuyable = true\nai_traffic = false\n\n[PAINT]\npreset.0 = 0.85, 0.12, 0.10\npreset.1 = 0.12, 0.25, 0.65\n",
        )
        .unwrap();
        vfs.write("vehicles/scania_r500/exterior.glb", &glb)
            .unwrap();
        vfs.write(
            "vehicles/scania_r500/preview.png",
            &[0x89, b'P', b'N', b'G'],
        )
        .unwrap();

        // 2. Retail override for `Zil` (must keep retail wheel_mounts_424 untouched for Classic).
        vfs.write(
            "vehicles/Zil/vehicle.ini",
            b"[VEHICLE]\nschema_version = 1\ninherit = Zil\ncategory = lorry\ndisplay_name = ZIL Remaster\n",
        )
        .unwrap();
        vfs.write("vehicles/Zil/exterior.glb", &glb).unwrap();

        // 3. Invalid inherit must fail closed and be skipped without panicking.
        vfs.write(
            "vehicles/bad_mod/vehicle.ini",
            b"[VEHICLE]\nschema_version = 1\ninherit = NonExistentTruck\ncategory = lorry\n",
        )
        .unwrap();
        vfs.write("vehicles/bad_mod/exterior.glb", &glb).unwrap();

        let mut catalog = retail_catalog_with_zil();
        let orig_zil_mount0 = catalog.types.records[0].wheel_mounts_424[0];
        let mods = discover_and_register_mod_vehicles(&vfs, &mut catalog);

        assert_eq!(mods.retail_type_count, 1);
        assert_eq!(mods.entries.len(), 2);
        assert_eq!(mods.warnings.len(), 1);
        assert!(mods.warnings[0].contains("NonExistentTruck"));
        assert_eq!(catalog.types.active_count(), 2);
        // type_groups[1..=7] MUST remain untouched!
        assert_eq!(catalog.types.type_groups[1..=7], [0, 0, 1, 1, 1, 1, 1]);

        // Retail override preserved vanilla CarTypeRecord geometry.
        let zil_mod = mods.get_by_id("zil").expect("Zil override");
        assert!(zil_mod.is_retail_override);
        assert_eq!(zil_mod.car_type_idx, 0);
        assert_eq!(
            catalog.types.records[0].wheel_mounts_424[0],
            orig_zil_mount0
        );

        // Added Scania R500 synthesized at index 1 with category 2 (tractor), 6 wheels,
        // copied rear suspension into [4..6], 8-corner/6-plane hull, and 8 monotonic gears.
        let scania = mods.get_by_id("scania_r500").expect("Scania mod");
        assert!(!scania.is_retail_override);
        assert_eq!(scania.car_type_idx, 1);
        assert_eq!(
            scania.preview_path.as_deref(),
            Some("vehicles/scania_r500/preview.png")
        );
        assert_eq!(catalog.types.category_of(1), Some(2));

        let rec = catalog.types.get(1).expect("rec 1");
        assert_eq!(rec.wheel_count_2144, 6);
        assert_eq!(rec.total_wheel_count_2148, 6);
        assert_eq!(rec.wheel_stiffness_780[4], 65000.0);
        assert_eq!(rec.wheel_stiffness_780[5], 65000.0);
        assert_eq!(rec.num_pts_a, 8);
        assert_eq!(rec.num_pts_4, 4);
        assert_eq!(rec.num_planes, 6);
        assert!(rec.outer_radius > 1.0 && rec.inner_radius > 0.5);
        assert_eq!(rec.gear_count, 8);
        for g in 1..8usize {
            assert!(
                rec.gear_ratio[g] > rec.gear_ratio[g + 1] && rec.gear_ratio[g + 1] > 0.0,
                "gear ratios must strictly decrease: {:?}",
                &rec.gear_ratio[1..=8]
            );
        }
        assert_eq!(rec.base_cost, 18000.0);
        assert_eq!(rec.cab_cl_name, "Zil");
        assert_eq!(rec.points[0], [-1.35, 1.8, 2.0]);
        assert_eq!(rec.points[2], [1.35, 1.8, 2.0]);
        assert_eq!(rec.cam_lamp_vecs_1856[5], [-0.9, 3.0, 0.9]);

        let cm = synthesize_car_model_runtime(scania, rec);
        assert_eq!(cm.body_frame_704, Mat3x4::IDENTITY);
        assert_eq!(cm.has_cluster_984, [true, true, false, false, false, false]);
        assert_eq!(
            [
                cm.wheel_frames_272[4].m[9],
                cm.wheel_frames_272[4].m[10],
                cm.wheel_frames_272[4].m[11],
            ],
            scania.glb_wheel_hubs[4]
        );
    }

    #[test]
    fn okor_veh_save_roundtrip_omits_vanilla_remaps_shifted_and_falls_back_on_removal() {
        use crate::pl1_save::{Pl1GameState, Pl1Profile, SAVE_STREAM_OKOR_VEH};
        use openkor_ai::saveload::{PlayerChunk, PresentChunk, PresentHeaderWire};
        use openkor_ai::world::types::{VehicleClass, VehicleDescr};
        use openkor_formats::cfbf::{CfbfStorage, OpenMode};
        use openkor_formats::wire::truck::Pl1TimeStream;
        use std::sync::Arc;

        let make_driver_rec = |va: u32, vb: u32| DriverRecWire {
            vehicle_a: va,
            vehicle_b: vb,
            id0: 1,
            slots: Vec::new(),
            orders: Vec::new(),
            flags40: 0,
        };
        let make_totl = |pveh_a: u32, pveh_b: u32, sveh_a: u32, prnt_a: u32, prnt_b: u32| {
            TotlStream {
                sections: vec![
                    TotlSection::Plrs(vec![PlayerChunk {
                        name: "Driver".to_owned(),
                        recovered_legacy_name: false,
                        body: PlayerBody::Plyd(vec![
                            PlydSubchunk::Pveh(make_driver_rec(pveh_a, pveh_b)),
                            PlydSubchunk::Sveh(make_driver_rec(sveh_a, u32::MAX)),
                        ]),
                    }]),
                    TotlSection::Prss(vec![PresentChunk {
                        header: PresentHeaderWire::decode_exact(
                            &[0u8; PresentHeaderWire::WIRE_SIZE],
                        )
                        .unwrap(),
                        subchunks: vec![PresentSubchunk::Vhcl(make_driver_rec(prnt_a, prnt_b))],
                    }]),
                ],
            }
            .encode()
        };

        let make_anm = |type_and_variant: i32| {
            let mut tbl = WorldResourceTable::default();
            tbl.ensure_row(100).unwrap();
            tbl.create_entry(100_000, "ap").unwrap();
            let desc = VehicleResDesc300 {
                type_and_variant,
                ..VehicleResDesc300::default()
            };
            tbl.set_data(100_000, "ap", desc.to_bytes().to_vec())
                .unwrap();
            tbl
        };

        let make_vanilla_ai = || {
            let mut ai = AiWorld::new();
            ai.vehicles.push(VehicleDescr {
                index: 0,
                id: "ZIL_1".to_owned(),
                tech_name: "Zil".to_owned(),
                class: VehicleClass::Lorry,
                tech_type_idx: 0,
                owner_kind: 0,
                ..VehicleDescr::default()
            });
            ai.retail_vehicle_descr_count = 1;
            ai
        };

        // 1. Vanilla save MUST omit OKOR_VEH completely.
        let vanilla_vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
        let vanilla_cat = retail_catalog_with_zil();
        let vanilla_mods = ModVehicleCatalog {
            retail_type_count: 1,
            ..ModVehicleCatalog::default()
        };
        let vanilla_ai = make_vanilla_ai();
        let vanilla_res = make_anm(0);
        let vanilla_xai = make_totl(0, 0, 0, 0, 0);
        assert!(
            build_okor_veh_map_for_save(
                &vanilla_res,
                &vanilla_xai,
                &vanilla_cat,
                &vanilla_mods,
                &vanilla_ai,
            )
            .is_none()
        );
        let prof = Pl1Profile::create(Arc::clone(&vanilla_vfs), "vanilla.pl1").unwrap();
        prof.write_save(
            "slot1",
            &Pl1SaveStreams {
                xai_bytes: vanilla_xai,
                env: Pl1TimeStream::default(),
                stat: Pl1GameState::default(),
                resources: vanilla_res,
                thumbnail: None,
                okor_veh: None,
            },
        )
        .unwrap();
        // Verify raw CFBF storage has NO `OKOR_VEH` stream.
        let cfbf =
            CfbfStorage::open(Arc::clone(&vanilla_vfs), "vanilla.pl1", OpenMode::Read).unwrap();
        let list = cfbf.open_sub("listofgames", OpenMode::Read).unwrap();
        let slot = list.open_sub("slot1", OpenMode::Read).unwrap();
        assert!(slot.read_stream_all(SAVE_STREAM_OKOR_VEH).is_err());

        // 2. Modded save with Scania at car_type=1, descr_idx=1 (paint 0) & 2 (paint 1).
        let glb = build_minimal_6wheel_glb();
        let vfs_a: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
        vfs_a.create_dir_all("vehicles/scania_r500").unwrap();
        vfs_a
            .write(
                "vehicles/scania_r500/vehicle.ini",
                b"[VEHICLE]\nschema_version = 1\ninherit = Zil\ncategory = tractor\n[PAINT]\npreset.0 = 1,0,0\npreset.1 = 0,0,1\n",
            )
            .unwrap();
        vfs_a
            .write("vehicles/scania_r500/exterior.glb", &glb)
            .unwrap();

        let mut cat_a = retail_catalog_with_zil();
        let mods_a = discover_and_register_mod_vehicles(vfs_a.as_ref(), &mut cat_a);
        let mut ai_a = make_vanilla_ai();
        for sub in 0..2 {
            ai_a.register_mod_vehicle_descr(
                VehicleDescr {
                    id: format!("MOD_SCANIA_R500_{}", sub + 1),
                    tech_name: "scania_r500".to_owned(),
                    class: VehicleClass::Tractor,
                    tech_type_idx: 1,
                    owner_kind: sub,
                    ..VehicleDescr::default()
                },
                "Zil",
            );
        }

        let mod_res = make_anm(1 + 1000); // car_type=1, sub_variant=1
        let mod_xai = make_totl(2, 1, 2, 1, 2);
        let okor_veh =
            build_okor_veh_map_for_save(&mod_res, &mod_xai, &cat_a, &mods_a, &ai_a).unwrap();
        assert_eq!(okor_veh.car_types[&1].vehicle_id, "scania_r500");
        assert_eq!(okor_veh.vehicle_descrs[&1].paint_slot, 0);
        assert_eq!(okor_veh.vehicle_descrs[&2].paint_slot, 1);

        let mod_prof = Pl1Profile::create(Arc::clone(&vfs_a), "modded.pl1").unwrap();
        mod_prof
            .write_save(
                "mod_slot",
                &Pl1SaveStreams {
                    xai_bytes: mod_xai,
                    env: Pl1TimeStream::default(),
                    stat: Pl1GameState::default(),
                    resources: mod_res,
                    thumbnail: None,
                    okor_veh: Some(okor_veh),
                },
            )
            .unwrap();

        // 3. Reload into a session where `alpha_truck` sorts BEFORE `scania_r500`, shifting Scania
        //    from car_type=1 -> car_type=2 and descr_idx=1,2 -> descr_idx=2,3!
        let vfs_b = Arc::new(MemoryVfs::new());
        vfs_b.create_dir_all("vehicles/alpha_truck").unwrap();
        vfs_b.create_dir_all("vehicles/scania_r500").unwrap();
        vfs_b
            .write(
                "vehicles/alpha_truck/vehicle.ini",
                b"[VEHICLE]\nschema_version = 1\ninherit = Zil\ncategory = lorry\n",
            )
            .unwrap();
        vfs_b
            .write("vehicles/alpha_truck/exterior.glb", &glb)
            .unwrap();
        vfs_b
            .write(
                "vehicles/scania_r500/vehicle.ini",
                b"[VEHICLE]\nschema_version = 1\ninherit = Zil\ncategory = tractor\n[PAINT]\npreset.0 = 1,0,0\npreset.1 = 0,0,1\n",
            )
            .unwrap();
        vfs_b
            .write("vehicles/scania_r500/exterior.glb", &glb)
            .unwrap();

        let mut cat_b = retail_catalog_with_zil();
        let mods_b = discover_and_register_mod_vehicles(vfs_b.as_ref(), &mut cat_b);
        assert_eq!(mods_b.get_by_id("scania_r500").unwrap().car_type_idx, 2);
        let mut ai_b = make_vanilla_ai();
        ai_b.register_mod_vehicle_descr(
            VehicleDescr {
                id: "MOD_ALPHA_TRUCK_1".to_owned(),
                tech_name: "alpha_truck".to_owned(),
                class: VehicleClass::Lorry,
                tech_type_idx: 1,
                owner_kind: 0,
                ..VehicleDescr::default()
            },
            "Zil",
        );
        for sub in 0..2 {
            ai_b.register_mod_vehicle_descr(
                VehicleDescr {
                    id: format!("MOD_SCANIA_R500_{}", sub + 1),
                    tech_name: "scania_r500".to_owned(),
                    class: VehicleClass::Tractor,
                    tech_type_idx: 2,
                    owner_kind: sub,
                    ..VehicleDescr::default()
                },
                "Zil",
            );
        }

        let mut loaded = mod_prof.load_save("mod_slot").unwrap();
        let warnings = remap_loaded_save_mod_vehicles(&mut loaded, &cat_b, &mods_b, &ai_b);
        assert!(warnings.is_empty());
        let remapped_desc =
            VehicleResDesc300::decode_exact(&loaded.resources.get(100_000).unwrap().data).unwrap();
        assert_eq!(remapped_desc.type_and_variant, 2 + 1000); // shifted to car_type=2, paint preserved
        let remapped_totl = TotlStream::decode(&loaded.xai_bytes).unwrap();
        let mut seen = Vec::new();
        let mut totl_copy = remapped_totl;
        visit_totl_driver_recs_mut(&mut totl_copy, |d| seen.push((d.vehicle_a, d.vehicle_b)));
        // Pveh(3,2), Sveh(3,MAX), Present::Vhcl(2,3)
        assert_eq!(seen, vec![(3, 2), (3, u32::MAX), (2, 3)]);

        // 4. Reload with `scania_r500` REMOVED -> falls back to `Zil` (0) with sub_variant=0 + warning!
        let mut loaded_missing = mod_prof.load_save("mod_slot").unwrap();
        let fb_warnings = remap_loaded_save_mod_vehicles(
            &mut loaded_missing,
            &vanilla_cat,
            &vanilla_mods,
            &vanilla_ai,
        );
        assert_eq!(fb_warnings.len(), 1);
        assert!(fb_warnings[0].contains("scania_r500"));
        let fb_desc =
            VehicleResDesc300::decode_exact(&loaded_missing.resources.get(100_000).unwrap().data)
                .unwrap();
        assert_eq!(fb_desc.type_and_variant, 0); // car_type=0 (Zil), sub_variant=0!
        let mut fb_totl = TotlStream::decode(&loaded_missing.xai_bytes).unwrap();
        let mut fb_seen = Vec::new();
        visit_totl_driver_recs_mut(&mut fb_totl, |d| fb_seen.push((d.vehicle_a, d.vehicle_b)));
        assert_eq!(fb_seen, vec![(0, 0), (0, u32::MAX), (0, 0)]);
    }
}
