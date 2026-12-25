use crate::ai_driver::AiVehicleId;
use crate::catalog::{CarCatalog, CarModelCatalog, CarTypeCatalog};
use crate::fleet::{MoverKind, SpawnMoverParams};
use crate::host::{HostNodeHandle, SceneQueryKind, WorldEventItem};
use crate::ids::{ModelId, MoverId, TruckCarId};
use crate::mod_vehicles::{
    ModVehicleCatalog, build_okor_veh_map_for_save, discover_and_register_mod_vehicles,
    synthesize_car_model_runtime,
};
use crate::native_scene::NativeSceneAdapter;
use crate::pl1_save::{PL1_STREAM_DEV_000, Pl1Profile, Pl1SaveStreams, Pl1Thumbnail};
use crate::player_view::{PlayerControlInput, PlayerFrameOutput};
use crate::startup::StartupConfig;
use crate::truck_world::TruckWorld;
use crate::vehicle::{CarModelRuntime, VehicleKind};
use openkor_ai::ids::VehicleId;
use openkor_formats::cfbf::OpenMode;
use openkor_formats::cp1251::encode_cp1251;
use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::PlacedObjRes160;
use openkor_math::{Mat3x4, Vec3};
use openkor_oracle::dump::{
    OracleFrameSnapshot, PlayerCarSnapshot as DumpCarSnap, PlayerSlotSnapshot as DumpPlayerSnap,
    PlayersSnapshot, TruckSnapshot,
};
use openkor_vfs::{Vfs, VfsError};
use std::sync::Arc;

use super::ai_bridge::{BorrowedNativeAiHost, CatalogAiCache, SplitNativeAiHost};
use super::env::NativeHostEnv;
use super::events::{
    FallingTreeVisual, INITIAL_FX_RNG_STATE, UiActiveTrigger, UiEndGameKind, UiNoticeCardEvent,
    UiTriggerKind,
};
use super::load_session::{WorldLoadRequest, WorldLoadSession};
use super::types::{
    NativeHostError, RETAIL_ORACLE_RENDER_FLAGS, RetailStartOptions, VIDEO_MODE_BUDGETS,
    retail_copter_tuning, write_cstr_bytes,
};

/// Retail spare-wheel vertical drop (`g_cp64ca78 = 0.2`).
const SPARE_WHEEL_DROP: f64 = 0.2;

/// Retail police helicopter initial spawn points (`Helicopters_Init` / `Way_Add`,
/// `src/truck/helicopter.cpp:450-455`). Empty room strings resolve via `ai.road_get_parameters`.
const RETAIL_COPTER_WAYPOINTS: [([f32; 3], &str, &str); 6] = [
    ([2650.0, -2400.0, 550.0], "db", ""),
    ([-2205.0, -1983.0, 65.0], "al", "room_al_082"),
    ([-3400.0, -3800.0, 20.0], "aq", "room_aq_008"),
    ([-4107.0, -393.0, 40.0], "at", "room_at_004"),
    ([-600.0, -2850.0, 100.0], "am", ""),
    ([-3800.0, 4000.0, 20.0], "bb", ""),
];

/// Retail helicopter patrol radius (`600.0f` bit pattern passed to `Way_Add`).
const RETAIL_COPTER_PATROL_RADIUS_BITS: i32 = 600.0_f32.to_bits() as i32;

/// Top-level pure-Rust headless world host composing [`TruckWorld`] and [`NativeHostEnv`].
pub struct NativeWorldHost {
    pub world: TruckWorld,
    pub env: NativeHostEnv,
    pub mod_vehicles: ModVehicleCatalog,
    assets_booted: bool,
}

/// Loads `CarCatalog` from `[CAR] tch_file` when present in `Vfs` (failing closed
/// on parse/I/O errors and merging omitted halves from `vehicle.tech` when present),
/// or falls back to binary `vehicle.tech` unchanged when `tch_file` is absent.
pub(super) fn load_catalog_for_boot(
    vfs: &dyn Vfs,
    tch_file: &str,
) -> Result<CarCatalog, NativeHostError> {
    let tch_path = tch_file.trim();
    let use_tch = if tch_path.is_empty() {
        false
    } else {
        match vfs.stat(tch_path) {
            Ok(meta) => !meta.is_dir,
            Err(VfsError::NotFound(_)) => false,
            Err(err) => return Err(NativeHostError::Vfs(err)),
        }
    };

    if use_tch {
        let mut catalog = crate::tch::load_catalog_from_tch(vfs, tch_path)
            .map_err(|e| NativeHostError::Fatal(format!("tch catalog parse: {e}")))?;
        let need_types = catalog.types.active_count() == 0;
        let need_models = catalog.models.active_count() == 0;
        if need_types || need_models {
            match vfs.read("vehicle.tech") {
                Ok(veh_bytes) => {
                    let stock_types =
                        CarTypeCatalog::parse_vehicle_tech(&veh_bytes).map_err(|e| {
                            NativeHostError::Fatal(format!("vehicle.tech CarType parse: {e}"))
                        })?;
                    if need_models {
                        let stock_count = stock_types.active_count() as i32;
                        catalog.models = CarModelCatalog::parse_vehicle_tech(
                            &veh_bytes,
                            stock_count,
                        )
                        .map_err(|e| {
                            NativeHostError::Fatal(format!("vehicle.tech CarModel parse: {e}"))
                        })?;
                    }
                    if need_types {
                        catalog.types = stock_types;
                    }
                }
                Err(VfsError::NotFound(_)) => {}
                Err(err) => return Err(NativeHostError::Vfs(err)),
            }
        }
        return Ok(catalog);
    }

    let tch_bytes = vfs.read("vehicle.tech")?;
    let types = CarTypeCatalog::parse_vehicle_tech(&tch_bytes)
        .map_err(|e| NativeHostError::Fatal(format!("vehicle.tech CarType parse: {e}")))?;
    let type_count = types.active_count() as i32;
    let models = CarModelCatalog::parse_vehicle_tech(&tch_bytes, type_count)
        .map_err(|e| NativeHostError::Fatal(format!("vehicle.tech CarModel parse: {e}")))?;
    Ok(CarCatalog { types, models })
}

impl NativeWorldHost {
    #[must_use]
    pub fn new(vfs: Arc<dyn Vfs>) -> Self {
        Self {
            world: TruckWorld::new(),
            env: NativeHostEnv::new(vfs),
            mod_vehicles: ModVehicleCatalog::default(),
            assets_booted: false,
        }
    }

    /// Loads `TRUCK.INI`, `vehicle.tech`, `WEATHER.INI`, retail `CopterTuning`,
    /// `COMMON/{COMMON,TRUCKS,CABINES}.B3D`, `CarModels_Load`, `Cars_LoadCollision`,
    /// and initializes `AiWorld("ENV/")`.
    pub fn boot_assets(&mut self) -> Result<(), NativeHostError> {
        if self.assets_booted {
            return Ok(());
        }
        let vfs = Arc::clone(&self.env.vfs);

        // 1. TRUCK.INI + [EFFECTS] schedule/controls + vehicle.tech + WEATHER.INI + retail CopterTuning
        let startup_cfg = StartupConfig::load_from_vfs(vfs.as_ref(), "TRUCK.INI")?;
        self.env.restitution = startup_cfg.car.steering_sense;
        self.world.core.startup.config = Some(startup_cfg);
        if let Ok(ini_bytes) = vfs.read("TRUCK.INI") {
            let doc = openkor_formats::ini::IniDocument::parse(&ini_bytes);
            fn strip_val(v: &[u8]) -> Option<&str> {
                let before_comment = v.split(|&b| b == b';').next()?;
                let first_tok = before_comment
                    .split(|&b| b == b' ' || b == b'\t' || b == b'\r' || b == b'\n')
                    .find(|s| !s.is_empty())?;
                std::str::from_utf8(first_tok).ok()
            }
            let get_i = |k: &[u8], def: i32| -> i32 {
                doc.get_bytes(b"EFFECTS", k)
                    .and_then(strip_val)
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(def)
            };
            let get_f = |k: &[u8], def: f64| -> f64 {
                doc.get_bytes(b"EFFECTS", k)
                    .and_then(strip_val)
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(def)
            };
            // Retail `helicopter.cpp:2329-2342` & `game_shell.cpp:7809-7813`.
            const SCALE_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);
            const SCALE_0_25: f64 = f64::from_bits(0x3fd0_0000_0000_0000);
            const SCALE_0_50: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
            const BASE_0_02: f64 = f64::from_bits(0x3f94_7ae1_47ae_147b);
            let trafs = get_i(b"trafs", 50);
            let days = get_i(b"days", 50);
            let weats = get_i(b"weats", 60);
            self.env.traffic_scale = f64::from(trafs) * SCALE_0_01;
            self.env.wave_scale = f64::from(weats) * SCALE_0_01;
            self.env.start_hour = get_f(b"timestart", 10.0);
            self.env.start_day_scaled = self.env.wave_scale * SCALE_0_25;
            self.env.day_len = (f64::from(days) * SCALE_0_01) * SCALE_0_50 + BASE_0_02;
            self.env.sun_period = get_f(b"wtemp", 0.1);
            self.env.input.pedal_sens_pct = get_i(b"sens", 40) as i16;
            self.env.input.grip_ease_pct = get_i(b"power", 60) as i16;
            if let Some(autgb) = doc.get_bytes(b"EFFECTS", b"autgb") {
                let s = String::from_utf8_lossy(autgb);
                self.env.input.auto_gearbox = i32::from(s.trim().eq_ignore_ascii_case("on"));
            }
            // Retail `[EFFECTS] wdemo = on` toggles accelerated 7-phase weather demo mode.
            self.world.core.weather.state.demo_mode = parse_effects_wdemo(&doc);
        }
        let tch_file = self
            .world
            .core
            .startup
            .config
            .as_ref()
            .map_or("", |c| c.car.tch_file.as_str());
        self.world.core.catalog = load_catalog_for_boot(vfs.as_ref(), tch_file)?;
        self.mod_vehicles =
            discover_and_register_mod_vehicles(vfs.as_ref(), &mut self.world.core.catalog);
        let tc = self.world.core.catalog.types.active_count();
        let mc = self.world.core.catalog.models.active_count();
        self.env.sync_catalog_capacity(tc, mc);
        self.world.core.vehicles.ensure_car_model_capacity(tc);
        // Build CatalogAiCache strictly AFTER modular vehicle discovery & registration.
        self.env.catalog_cache = Some(Arc::new(CatalogAiCache::from_catalog(
            &self.world.core.catalog,
        )));

        if vfs.stat("WEATHER.INI").is_ok() {
            let _ = self
                .world
                .core
                .weather
                .load_ini(vfs.as_ref(), "WEATHER.INI");
        }
        self.world.set_copter_tuning(retail_copter_tuning());

        // 2. Mount common scene clusters (`COMMON`, `TRUCKS`, `CABINES`).
        self.env.scene.mount_common_clusters(vfs.as_ref())?;

        // 3. Retail `CarModels_Load` & `Cars_LoadCollision` + modular `CarModelRuntime` synthesis.
        self.load_car_models_from_scene();
        self.synthesize_mod_car_models();
        self.load_scenery_collision_from_scene();

        // 4. `AiWorld::initialize("ENV/")` + modular vehicle AI descriptors.
        let init_res = self.world.with_ai(&mut self.env, |ai, ai_host| {
            ai.initialize(vfs.as_ref(), "ENV/", ai_host)
        });
        init_res.map_err(|e| NativeHostError::RoadLoad(format!("{e}")))?;
        self.env.ai_loaded_subdir = "ENV/".to_owned();
        self.register_mod_vehicles_into_ai();

        self.assets_booted = true;
        Ok(())
    }

    /// Registers all newly added modular vehicles into `self.world.ai` (idempotent).
    /// Must be invoked immediately after every `AiWorld::initialize(...)` call (boot & MP↔SP switch).
    pub(crate) fn register_mod_vehicles_into_ai(&mut self) {
        use openkor_ai::world::types::{VehicleClass, VehicleDescr};
        use openkor_formats::vehicle_mod::VehicleModCategory;

        for entry in self.mod_vehicles.added_entries() {
            let inherit_tech = self
                .world
                .core
                .catalog
                .types
                .get(entry.inherit_car_type_idx)
                .map(|r| r.type_name.clone())
                .unwrap_or_default();
            let (inherit_price, inherit_hp) = self
                .world
                .ai
                .vehicles
                .iter()
                .take(self.world.ai.retail_vehicle_descr_count)
                .find(|v| v.tech_type_idx == entry.inherit_car_type_idx as i32)
                .map_or((35_000.0_f64, 240.0_f64), |v| {
                    (v.weight_param.max(1_000.0), v.value_param.max(60.0))
                });
            let class = match entry.manifest.category {
                VehicleModCategory::Car => VehicleClass::Car,
                VehicleModCategory::Lorry => VehicleClass::Lorry,
                VehicleModCategory::Tractor => VehicleClass::Tractor,
            };
            let price = entry.manifest.price.map_or(inherit_price, f64::from);
            let power_hp = entry.manifest.power_hp.map_or(inherit_hp, f64::from);
            let allowed_kinds = if entry.manifest.ai_traffic {
                vec![2, 7]
            } else {
                Vec::new()
            };
            let preset_count = entry.paint_presets.len().clamp(1, 6);
            for sub in 0..preset_count {
                let id = format!("MOD_{}_{}", entry.id.to_ascii_uppercase(), sub + 1);
                let descr = VehicleDescr {
                    index: -1,
                    extra_i4: 0,
                    id,
                    tech_name: entry.id.clone(),
                    class,
                    allowed_kinds: allowed_kinds.clone(),
                    weight_param: price,
                    value_param: power_hp,
                    tech_type_idx: entry.car_type_idx as i32,
                    owner_kind: sub as i32,
                    display_name: entry.manifest.display_name.clone(),
                    trailer_id_names: Vec::new(),
                    trailer_indices: Vec::new(),
                    active_count: 0,
                    cost_ratio: 1.0,
                    is_mod_buyable: entry.manifest.buyable,
                    allow_ai_traffic: entry.manifest.ai_traffic,
                };
                self.world
                    .ai
                    .register_mod_vehicle_descr(descr, &inherit_tech);
            }
        }
    }

    /// Loads player keyboard bindings (`$dev_000`) from `<profile_path>` if present,
    /// resetting to retail defaults (`ControlPreset_Default` + compact alternates) first so
    /// switching profiles never leaks stale bindings or zeroes out controls.
    pub fn load_profile_bindings(&mut self, profile_path: &str) -> Result<(), NativeHostError> {
        // Reset unconditionally first so a missing or corrupt `.pl1` never leaks a previous
        // driver's custom bindings when callers ignore the error.
        self.env.input.apply_loaded_bindings(None);
        if self.env.vfs.stat(profile_path).is_err() {
            return Ok(());
        }
        let prof = Pl1Profile::open(Arc::clone(&self.env.vfs), profile_path, OpenMode::Read)?;
        let dev = prof.read_device_bindings(PL1_STREAM_DEV_000)?;
        self.env
            .input
            .apply_loaded_bindings(dev.map(|d| d.bindings));
        Ok(())
    }

    /// Ports retail `CarModels_Load` (`src/truck/vehicle.cpp:2537-2877`) onto `COMMON/TRUCKS.B3D`.
    pub(super) fn load_car_models_from_scene(&mut self) {
        let count = self.world.core.catalog.types.active_count();
        self.env.sync_catalog_capacity(count, 0);
        self.world.core.vehicles.ensure_car_model_capacity(count);
        for i in 0..count {
            let Some(rec) = self.world.core.catalog.types.get(i).cloned() else {
                continue;
            };
            let body_id = self.env.scene.graph.find_by_name(&rec.type_name);
            self.env.car_body_nodes[i] = body_id;
            let Some(body_nid) = body_id else {
                continue;
            };

            let mut model = CarModelRuntime::default();
            if let Some(n) = self.env.scene.graph.node(body_nid) {
                model.body_node_radius = n.sphere.radius.max(1.0);
                model.body_node_is_bmw_m5 =
                    n.name.len() >= 4 && n.name[..4].eq_ignore_ascii_case("bmwM");
            }

            // Locate wheel spaces (`%sWheel%dSpace` / spare `%sAddWheel%dSpace`, `vehicle.cpp:2558-2593`).
            let mut wheel_count = 0i32;
            let mut total_wheels = 0i32;
            for (j, wheel_frame) in model.wheel_frames_272.iter_mut().enumerate() {
                let primary = format!("{}Wheel{}Space", rec.name_698166, j);
                let found = self.env.scene.graph.find_by_name(&primary);
                if let Some(wnid) = found
                    && total_wheels == wheel_count
                {
                    if let Some(m) = self.env.scene.graph.node_local_matrix(wnid) {
                        *wheel_frame = m;
                    }
                    wheel_count += 1;
                } else {
                    let spare = format!("{}AddWheel{}Space", rec.name_698166, j);
                    let Some(snid) = self.env.scene.graph.find_by_name(&spare) else {
                        break;
                    };
                    if let Some(m) = self.env.scene.graph.node_local_matrix(snid) {
                        *wheel_frame = m;
                    }
                }
                total_wheels += 1;
            }

            // Compute `body_frame_704`, `body_frame_inv_752`, and wheel mounts (`vehicle.cpp:2594-2634`).
            let mut wheel_mounts = rec.wheel_mounts_424;
            let mut spare_mounts = rec.spare_wheel_mounts_520;
            if rec.has_init_pos_860 != 0 {
                model.body_frame_704 = Mat3x4 { m: rec.init_mat };
                model.body_frame_inv_752 = model.body_frame_704.inverse();
                if rec.has_corners_712 == 0 {
                    for j in 0..(total_wheels as usize).min(8) {
                        let w = if j < 2 { rec.susp_184 } else { rec.susp_188 };
                        let sign = if j == 0 || (j >= 2 && (j & 1) == 0) {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        let t = &model.wheel_frames_272[j].m;
                        let p = [t[9] + sign * w, t[10], t[11]];
                        if (j as i32) < wheel_count {
                            wheel_mounts[j] = p;
                        } else {
                            let si = j - wheel_count as usize;
                            if si < 8 {
                                spare_mounts[si] = p;
                            }
                        }
                    }
                    if (wheel_count as usize) < 8 {
                        wheel_mounts[wheel_count as usize] = [
                            rec.trailer_pt[0],
                            rec.trailer_pt[1],
                            (f64::from(wheel_mounts[0][2]) - SPARE_WHEEL_DROP) as f32,
                        ];
                    }
                }
            } else {
                let hx = rec.susp_184 * 0.5;
                let t = &model.wheel_frames_272[0].m;
                let p0 = wheel_mounts[0];
                let rx = (t[9] - hx) - p0[0];
                let ry = t[10] - p0[1];
                let rz = t[11] - p0[2];
                model.body_frame_704 = Mat3x4::translation(Vec3::new(rx, ry, rz));
                model.body_frame_inv_752 = model.body_frame_704.inverse();
            }

            // Copy retail `cgOffset800` (`vehicle.cpp:2699`).
            model.cg_offset_800 = Vec3::new(
                rec.hull_center_848[0],
                rec.hull_center_848[1],
                rec.hull_center_848[2],
            );

            // Retail `CarModels_Load` switches & red CG points (`vehicle.cpp:2742-2826`):
            // `hit_%s` -> `CollisionKey`, `CopSirenKey`, `SupportKey`, `%scgRedSpace%d`.
            if let Some(hit_root) = self
                .env
                .scene
                .graph
                .find_by_name(&format!("hit_{}", rec.name_698166))
                && let Some(sw) = self
                    .env
                    .scene
                    .graph
                    .find_in_subtree(hit_root, "CollisionKey")
            {
                model.sub_group_switch_72 = NativeSceneAdapter::encode_node(sw);
                // Retail default vehicle `net_mode_10168 == 3` selects slot `1` (exact Polygons)
                // via `Car_546ad0` (`src/truck/vehicle.cpp:778-782`), not `.b3d` default slot `0` (SphereInside).
                let _ = self.env.scene.graph.select_switch(sw, 1);
            }
            if let Some(siren) = self
                .env
                .scene
                .graph
                .find_in_subtree(body_nid, "CopSirenKey")
            {
                model.siren_switch_1064 = NativeSceneAdapter::encode_node(siren);
            }
            if let Some(supp) = self.env.scene.graph.find_in_subtree(body_nid, "SupportKey") {
                model.switch_264 = NativeSceneAdapter::encode_node(supp);
            }
            for (q, dst) in model.point_pos_a_1076.iter_mut().enumerate() {
                let pname = format!("{}cgRedSpace{}", rec.type_name, q + 1);
                if let Some(pnid) = self.env.scene.graph.find_by_name(&pname)
                    && let Some(m) = self.env.scene.graph.node_local_matrix(pnid)
                {
                    *dst = Vec3::new(m.m[9], m.m[10], m.m[11]);
                }
            }

            // Look up `.ovl` overlay budget sizes (`%s_car_cl`, fallback `%s1_car_cl..%s6_car_cl`,
            // `vehicle.cpp:2805-2819`).
            let base_cl = format!("{}_car_cl", rec.type_name);
            if let Some(sz) = self.env.scene.graph.overlay_size(&base_cl) {
                model.has_cluster_984[0] = true;
                self.env.car_cluster_sizes[i].fill(sz);
            } else {
                for k in 1..=6usize {
                    let sub_cl = format!("{}{}_car_cl", rec.type_name, k);
                    if let Some(sz) = self.env.scene.graph.overlay_size(&sub_cl) {
                        model.has_cluster_984[k - 1] = true;
                        self.env.car_cluster_sizes[i][k - 1] = sz;
                    }
                }
            }

            self.world.sync_car_model_and_type(
                i,
                model,
                wheel_count,
                total_wheels,
                wheel_mounts,
                spare_mounts,
            );
        }
    }

    /// Synthesizes [`CarModelRuntime`] entries and `car_body_nodes` template bindings for newly
    /// added modular vehicles immediately after `load_car_models_from_scene()`.
    /// Retail overrides keep their vanilla `TRUCKS.B3D` `CarModelRuntime` untouched so
    /// `GraphicsPreset::Classic` restores vanilla geometry without drift.
    pub(super) fn synthesize_mod_car_models(&mut self) {
        let count = self.world.core.catalog.types.active_count();
        self.env.sync_catalog_capacity(count, 0);
        self.world.core.vehicles.ensure_car_model_capacity(count);
        for entry in self.mod_vehicles.added_entries() {
            let ct = entry.car_type_idx;
            let Some(rec) = self.world.core.catalog.types.get(ct) else {
                continue;
            };
            let model = synthesize_car_model_runtime(entry, rec);
            if ct < self.world.core.vehicles.car_models.len() {
                self.world.core.vehicles.car_models[ct] = model;
            }
            if ct < self.env.car_body_nodes.len() {
                self.env.car_body_nodes[ct] = self
                    .env
                    .car_body_nodes
                    .get(entry.inherit_car_type_idx)
                    .copied()
                    .flatten();
            }
            if ct < self.env.car_cluster_sizes.len() {
                self.env.car_cluster_sizes[ct] = [4_096; 6];
            }
        }
    }

    /// Ports retail `Cars_LoadCollision` (`src/truck/startup.cpp:2172-2199`) for all scenery models.
    pub(super) fn load_scenery_collision_from_scene(&mut self) {
        let count = self.world.core.catalog.models.active_count();
        self.env.sync_catalog_capacity(0, count);
        for i in 0..count {
            let Some(m) = self.world.core.catalog.models.records.get(i) else {
                continue;
            };
            let node = self.env.scene.graph.find_by_name(&m.name).or_else(|| {
                self.env
                    .scene
                    .graph
                    .find_by_name(&format!("hit_{}", m.name))
            });
            self.env.scenery_model_nodes[i] = node;
            let base_cl = format!("{}_car_cl", m.name);
            let sz = self.env.scene.graph.overlay_size(&base_cl).or_else(|| {
                (1..=5usize).find_map(|k| {
                    self.env
                        .scene
                        .graph
                        .overlay_size(&format!("{}{}_car_cl", m.name, k))
                })
            });
            if let Some(sz) = sz
                && sz > 0
            {
                self.env.scenery_cluster_sizes[i] = sz;
            }
        }
    }

    pub(crate) fn init_world_rows_and_budget(&mut self) {
        self.env.resources.clear_all();
        self.env.resources.total_bytes = VIDEO_MODE_BUDGETS[self.env.video_mode.min(4)];
        self.env.res_players.clear();
        self.env.res_to_car.clear();
        self.env.res_to_mover.clear();
        self.env.mover_to_res.clear();
        self.env.car_to_mover.clear();
        self.env.ai_logged_cars.clear();
        self.env.police_cars.clear();
        self.env.human_cars.clear();
        self.env.world_items.clear();
        self.env.falling_trees.clear();
        self.env.pending_tree_knocks.clear();
        self.env.pending_tree_crashes.clear();
        self.env.active_gas_explosions.clear();
        self.env.fx_rng_state = INITIAL_FX_RNG_STATE;
        self.env.next_vid_slot = 0;
        self.env.last_player_vid = -1;
        self.env.pending_init_module.clear();
        self.env.pending_init_room.clear();

        for row in [1usize, 2, 3, 4, 100, 101, 300] {
            let _ = self.env.resources.ensure_row(row);
        }
        let model_count = self.world.core.catalog.models.active_count();
        for i in 0..model_count {
            let num = self.world.core.catalog.models.type_number(i as i32);
            if num >= 0 {
                let row = (200 + num) as usize;
                let _ = self.env.resources.ensure_row(row);
            }
        }
    }

    pub(crate) fn register_retail_copter_waypoints(&mut self, register_resources: bool) {
        self.env.way_points.clear();
        let active_types = self.world.core.catalog.types.active_count() as i32;
        let g6 = self.world.core.catalog.types.type_groups[6];
        // Retail `Net_CreatePlacedObject` : falls back to 0 when `g6 >= active_types`.
        let copter_type = if g6 >= 0 && g6 < active_types { g6 } else { 0 };
        let k50_size = self
            .env
            .scene
            .graph
            .overlay_size("k50_car_cl")
            .unwrap_or(16_384);
        for (idx, &(pos, mod_name, room_name)) in RETAIL_COPTER_WAYPOINTS.iter().enumerate() {
            let rid = 300_000 + idx as i32;
            self.env.way_points.push((pos, VehicleId::from_raw(rid)));
            if register_resources && self.env.resources.get(rid).is_none() {
                let resolved_room = if !room_name.is_empty() {
                    room_name.to_owned()
                } else {
                    let mut ai_host = BorrowedNativeAiHost::new(&self.world.core, &self.env);
                    let pid = self
                        .world
                        .ai
                        .get_position_id_v(pos[0], pos[1], pos[2], &mut ai_host);
                    self.world
                        .ai
                        .road_get_parameters(pid, &mut ai_host)
                        .room_name
                        .unwrap_or_default()
                        .to_owned()
                };
                let _ = self.env.resources.create_entry(rid, mod_name);
                let mut desc = PlacedObjRes160 {
                    type_idx: copter_type,
                    kind: 11,
                    mat: Mat3x4::translation(Vec3::new(pos[0], pos[1], pos[2])).m,
                    param92: RETAIL_COPTER_PATROL_RADIUS_BITS,
                    ..PlacedObjRes160::default()
                };
                write_cstr_bytes(&mut desc.room_name, &resolved_room);
                write_cstr_bytes(&mut desc.obj_name, "k50");
                let _ = self.env.resources.set_data(rid, mod_name, desc.to_bytes());
                if let Some(e) = self.env.resources.get_mut(rid) {
                    e.size = k50_size;
                }
            }
        }
    }

    /// Retail `Weather_Frame` (`weather.cpp:1536-1541`) + `Lightning_Update` (`weather.cpp:1096-1121`).
    pub(super) fn step_lightning_layer(
        flags: &mut u32,
        last_time: &mut f64,
        lightning_disabled: bool,
        main_view_time: f64,
    ) {
        if lightning_disabled {
            *flags |= 1;
        } else {
            *flags &= !1;
        }
        if *last_time + 10.0 < main_view_time && (*flags & 1) == 0 {
            *last_time = main_view_time;
            *flags |= 2;
        }
        if *last_time + 1.0 < main_view_time {
            *flags &= !2;
        }
    }

    /// Unloads any currently active world (vehicles, movers, fader lights, map clusters, weather).
    pub fn unload_world(&mut self) {
        // 0. Remove any spawned multiplayer guest items before unmounting clusters.
        let guest_ids: Vec<i32> = self
            .env
            .mp_sync
            .as_ref()
            .map(|mp| mp.guest_items.keys().copied().collect())
            .unwrap_or_default();
        for net_id in guest_ids {
            self.remove_guest_item(net_id);
        }
        // 1. Deactivate active modules and run entity destructors BEFORE unmounting map clusters.
        let active_mods: Vec<String> = self
            .env
            .resources
            .active_module_names()
            .into_iter()
            .map(str::to_owned)
            .collect();
        for m in &active_mods {
            self.env
                .deactivate_module_resources(&mut self.world.core, &mut self.world.ai, m, &[]);
        }
        let car_rids: Vec<i32> = self.env.res_to_car.keys().copied().collect();
        for rid in car_rids {
            self.env
                .mission_obj_event(&mut self.world.core, &mut self.world.ai, rid);
        }
        let mover_rids: Vec<i32> = self.env.res_to_mover.keys().copied().collect();
        for rid in mover_rids {
            self.env
                .mission_obj_event(&mut self.world.core, &mut self.world.ai, rid);
        }
        // Destroy any active fader lights (via `sparks_reset` + residual map cleanup) and detach player view.
        self.world.sparks_reset(&mut self.env);
        let faders: Vec<HostNodeHandle> = self.env.fader_lights.values().copied().collect();
        self.env.fader_lights.clear();
        for nh in faders {
            if let Some(nid) = NativeSceneAdapter::decode_node(nh) {
                self.env.scene.graph.destroy_dynamic_node(nid);
            }
        }
        self.env.next_fader_handle = 1;
        self.world.core.player_view.detach_car(
            &mut self.world.core.vehicles,
            &mut self.world.core.fleet,
            &mut self.world.core.cabs,
        );

        // Destroy any free `FallingTree` movers BEFORE resetting `id_pool` and unmounting map
        // clusters so knocked-down trees never leak with tombstoned room handles across restarts.
        let falling_mids: Vec<MoverId> = self.env.falling_trees.keys().copied().collect();
        self.env.falling_trees.clear();
        for mid in falling_mids {
            self.env.scene.destroy_mover_node(mid);
            self.world.core.destroy_mover(mid);
        }
        // 2. Unmount map clusters and reset transient registries.
        let _ = self.env.scene.unload_map_clusters();
        self.world.core.weather.clear_active_slot();
        self.world.core.weather.clear_world_slot();
        self.world.core.id_pool.reset();
        self.world.core.ai_drivers = crate::ai_driver::AiDriverGlobals::default();
        self.env.game_state = crate::pl1_save::Pl1GameState::default();
        self.env.paused = false;
        self.env.log = crate::native_host::HostLog::default();
        self.env.resources.clear_all();
        self.env.world_items.clear();
        self.env.pending_tree_knocks.clear();
        self.env.pending_tree_crashes.clear();
        self.env.active_gas_explosions.clear();
        self.env.fx_rng_state = INITIAL_FX_RNG_STATE;
        self.env.way_points.clear();
        self.env.res_players.clear();
        self.env.res_to_car.clear();
        self.env.res_to_mover.clear();
        self.env.mover_to_res.clear();
        self.env.car_to_mover.clear();
        self.env.ai_logged_cars.clear();
        self.env.police_cars.clear();
        self.env.human_cars.clear();
        self.env.play_trirr_movie = false;
        self.env.ui_events.active_triggers.clear();
        self.env.ui_events.pending_notices.clear();
        self.env.ui_events.pending_radio_cmds.clear();
        self.env.ui_events.pending_movies.clear();
        self.env.ui_events.clear_transient_fx();
        self.env.ui_events.pending_end_game = None;
        self.env.ui_events.map_roads_dirty = false;
        self.env.ui_events.map_reveal = false;
        self.env.mine_explosion_count = 0;
        self.env.lightning_flags = 1;
        self.env.last_lightning_time = 0.0;
        self.env.last_weather = None;
        self.env.traffic_light_state = Some(0);
        self.env.traffic_light_green_passed = 0;
        self.env.race_checkpoint = -1;
        self.env.race_lap = 0;
        self.env.roof_cover_active = false;
        self.env.coastal_surf_timer = 0.0;
        self.env.last_fine_limit = 0;
        self.env.last_fine_speed = 0;
        self.env.world_loaded = false;
        self.env.input.net_game_mode = 0;
        self.env.input.net_player_count = 1;
        self.env.mp_sync = None;
        self.env.pending_mp_car_net_sends.clear();
        self.env.scene.scene_subdir = "ENV/".to_owned();
        self.world.core.player_view.flags_1404 = 254;
        self.world.core.player_view.start_lights = crate::player_view::StartLightsState::default();
        self.world.core.weather.state.flags &= !0x0001_0000;
    }

    /// Enables or disables analog gamepad/wheel steering & pedal physics on the player cab
    /// (`engine_key_auto_6d205c` + `engine_key_cruise_6d2060` -> `apply_engine_keys`).
    /// Keep `false` for keyboard-only play to preserve exact retail keyboard self-centering.
    pub fn set_gamepad_analog_enabled(&mut self, enabled: bool) {
        self.world.core.player_view.engine_key_auto_6d205c = enabled;
        self.world.core.player_view.engine_key_cruise_6d2060 = enabled;
        self.world
            .core
            .player_view
            .apply_engine_keys(&self.world.core.vehicles, &mut self.world.core.cabs);
    }

    /// Enables or disables analog steering (`engine_key_cruise_6d2060`) for touch slider mode
    /// without altering digital pedal mode (`engine_key_auto_6d205c`).
    pub fn set_touch_analog_steer_enabled(&mut self, enabled: bool) {
        self.world.core.player_view.engine_key_cruise_6d2060 = enabled;
        self.world
            .core
            .player_view
            .apply_engine_keys(&self.world.core.vehicles, &mut self.world.core.cabs);
    }

    /// Starts a fresh single-player game (`Game_StartWorld` with `saved = nullptr`),
    /// preserving exact headless Oracle v2 default settings (`jeep_mode: false`).
    pub fn start_new_game(&mut self, driver_name: &str) -> Result<(), NativeHostError> {
        let mut session = WorldLoadSession::new(WorldLoadRequest::NewGame {
            driver_name: driver_name.to_owned(),
            retail_options: None,
        });
        session.run_to_completion(self)
    }

    /// Applies retail SinglePlayer menu options (`s\backSingNew.txr`) using the exact
    /// formulas from `Game_StartWorld` (`helicopter.cpp:2329-2342` & `game_shell.cpp:7809-7813`).
    pub fn apply_retail_start_options(
        &mut self,
        arcade: bool,
        traffic_pct: i16,
        day_pct: i16,
        weather_pct: i16,
    ) {
        const SCALE_0_01: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);
        const SCALE_0_25: f64 = f64::from_bits(0x3fd0_0000_0000_0000);
        const SCALE_0_50: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
        const BASE_0_02: f64 = f64::from_bits(0x3f94_7ae1_47ae_147b);
        let trafs = i32::from(traffic_pct.clamp(0, 100));
        let days = i32::from(day_pct.clamp(0, 100));
        let weats = i32::from(weather_pct.clamp(0, 100));
        self.env.input.full_sim_enabled = !arcade;
        self.env.traffic_scale = f64::from(trafs) * SCALE_0_01;
        self.env.wave_scale = f64::from(weats) * SCALE_0_01;
        self.env.start_day_scaled = self.env.wave_scale * SCALE_0_25;
        self.env.day_len = (f64::from(days) * SCALE_0_01) * SCALE_0_50 + BASE_0_02;
    }

    /// Starts a fresh single-player game applying retail SinglePlayer menu options
    /// (`s\backSingNew.txr`: Arcade/Simulator, Car/Truck `jeep_mode`, Traffic/Day/Weather).
    pub fn start_new_game_with_options(
        &mut self,
        driver_name: &str,
        arcade: bool,
        start_car: bool,
        traffic_pct: i16,
        day_pct: i16,
        weather_pct: i16,
    ) -> Result<(), NativeHostError> {
        let mut session = WorldLoadSession::new(WorldLoadRequest::NewGame {
            driver_name: driver_name.to_owned(),
            retail_options: Some(RetailStartOptions {
                arcade,
                start_car,
                traffic_pct,
                day_pct,
                weather_pct,
            }),
        });
        session.run_to_completion(self)
    }

    /// Loads a saved game entry (`listofgames/<save_name>`) from `<profile_path>`
    /// (`Game_StartWorld` + `Copter_LoadStreams` + `Ai_StartGame(saved)`).
    pub fn load_save(
        &mut self,
        profile_path: &str,
        save_name: &str,
    ) -> Result<(), NativeHostError> {
        let cp = encode_cp1251(save_name);
        self.load_save_cp1251(profile_path, &cp)
    }

    /// Loads a CP1251-named save entry (`listofgames/<save_name_cp1251>`) from `<profile_path>`.
    pub fn load_save_cp1251(
        &mut self,
        profile_path: &str,
        save_name_cp1251: &[u8],
    ) -> Result<(), NativeHostError> {
        let mut session = WorldLoadSession::new(WorldLoadRequest::LoadSave {
            profile_path: profile_path.to_owned(),
            save_name_cp1251: save_name_cp1251.to_vec(),
        });
        session.run_to_completion(self)
    }

    /// Mirrors retail `MarineParticlePool_Construct` (`marine_core.cpp:1290`) and
    /// `TerrainView_Construct` (`compute_tile_normals`), run at the end of `Game_StartWorld`
    /// before initial room load.
    pub(crate) fn load_world_terrain_and_marine(
        &mut self,
        vfs: &dyn Vfs,
        reset_ms: f64,
    ) -> Result<(), NativeHostError> {
        self.env.rng_state = if reset_ms.is_finite() && reset_ms > 0.0 {
            (reset_ms % 4_294_967_296.0) as u64 as u32
        } else {
            0
        };
        for _ in 0..(120 * 7) {
            let _ = self.env.next_rng_i32();
        }
        let rng = &mut self.env.rng_state;
        self.env.scene.load_terrain(vfs, || {
            *rng = rng.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((*rng >> 16) & 0x7fff) as i32
        })?;
        Ok(())
    }

    /// Mirrors retail `King_EnterWorld` (`startup.cpp:766`) -> `Effects_SetupWorld`
    /// (`effects.cpp:5007`) -> `Terrain_CreateDecals` (`terrain.cpp:190`): constructs 5
    /// `TerrainDecals` sets, each calling `Noise_Seed(2158)` -> `srand(2158)` + `NoiseTables::reseed`.
    pub(crate) fn setup_world_decals_rng(&mut self) {
        self.env.rng_state = 2158;
        let mut noise = openkor_terrain::NoiseTables::new();
        noise.reseed(|| self.env.next_rng_i32());
    }

    /// Retail `CopterScreen_Start` (`src/truck/helicopter.cpp:2983-2992`): hitches any saved
    /// trailer (`AiPlayerData::i24 >= 0`) and applies cargo orders + upgrade switches.
    pub(crate) fn finish_copter_screen_start(&mut self) {
        if let Some(car) = self
            .world
            .core
            .player_view
            .validated_player_car(&self.world.core.vehicles)
            && let Some(pid) = self.world.core.vehicles.get(car).and_then(|v| v.player)
        {
            let pd = self.world.with_ai(&mut self.env, |ai, ai_host| {
                ai.get_player_data(pid, ai_host)
            });
            if pd.trailer_tech_type >= 0 {
                let _ = self.world.core.vehicles.find_trailer_taker(
                    car,
                    0,
                    &mut self.world.core.fleet,
                    &mut self.world.core.cabs,
                    &self.world.core.catalog,
                    &self.world.core.startup,
                    &mut self.env,
                );
            }
        }
        self.env
            .handle_apply_cargo(&mut self.world.core, &mut self.world.ai);
    }

    pub(super) fn finish_sp_start_area(
        &mut self,
        saved_env: Option<openkor_formats::wire::truck::Pl1TimeStream>,
    ) -> Result<(), NativeHostError> {
        let vfs = Arc::clone(&self.env.vfs);
        let init_mod = if self.env.pending_init_module.is_empty() {
            "ap".to_owned()
        } else {
            self.env.pending_init_module.clone()
        };
        let init_room = if self.env.pending_init_room.is_empty() {
            "room_ap_044".to_owned()
        } else {
            self.env.pending_init_room.clone()
        };
        let plan = self
            .env
            .scene
            .load_room(vfs.as_ref(), &init_mod, &init_room)?;
        self.env
            .apply_stream_plan(&mut self.world.core, &mut self.world.ai, &plan);
        self.world.core.weather.bind_world_presenter();
        self.world.core.weather.bind_active_presenter();
        if let Some(env_stream) = saved_env {
            self.world.core.weather.state.apply_pl1_time(
                env_stream,
                self.env.day_len,
                self.env.sun_period,
            );
        } else {
            self.world.core.weather.state.set_schedule(
                self.env.start_hour,
                self.env.start_day_scaled,
                self.env.day_len,
                self.env.sun_period,
            );
            self.world.core.weather.state.wave_scale = self.env.wave_scale as f32;
        }
        self.finish_copter_screen_start();
        self.setup_world_decals_rng();
        self.world.core.fleet.invalidate_all_modern_hulls();
        self.env.world_loaded = true;
        Ok(())
    }

    /// Saves the current world state into `listofgames/<save_name>` inside `<profile_path>`
    /// (`Save_WriteEntry` + `Save_WriteGame` + `Fx_PlaceObjects`; blank headless thumbnail for Oracle v2).
    pub fn save_game(
        &mut self,
        profile_path: &str,
        save_name: &str,
    ) -> Result<(), NativeHostError> {
        let cp = encode_cp1251(save_name);
        self.save_game_cp1251_with_thumbnail(profile_path, &cp, None)
    }

    /// Saves the current world state into `listofgames/<save_name>` with an optional captured
    /// `72×54` palette-indexed [`Pl1Thumbnail`] (`Shell_WriteThumbnail` parity).
    pub fn save_game_with_thumbnail(
        &mut self,
        profile_path: &str,
        save_name: &str,
        thumbnail: Option<Pl1Thumbnail>,
    ) -> Result<(), NativeHostError> {
        let cp = encode_cp1251(save_name);
        self.save_game_cp1251_with_thumbnail(profile_path, &cp, thumbnail)
    }

    /// Saves the current world state into `listofgames/<save_name_cp1251>` inside `<profile_path>`.
    pub fn save_game_cp1251(
        &mut self,
        profile_path: &str,
        save_name_cp1251: &[u8],
    ) -> Result<(), NativeHostError> {
        self.save_game_cp1251_with_thumbnail(profile_path, save_name_cp1251, None)
    }

    fn save_game_cp1251_with_thumbnail(
        &mut self,
        profile_path: &str,
        save_name_cp1251: &[u8],
        thumbnail: Option<Pl1Thumbnail>,
    ) -> Result<(), NativeHostError> {
        // 1. Flush all live vehicle/mover/scenery poses into `env.resources` (`Fx_PlaceObjects`).
        self.world.fx_place_objects(&mut self.env);

        // 2. Serialize `XAI` (`AiWorld::save_to_xai`).
        let xai_bytes = self
            .world
            .with_ai(&mut self.env, |ai, ai_host| ai.save_to_xai(ai_host));

        // 3. Gather `env`, `stat`, `anm`, `cont`.
        let env_stream = self.world.core.weather.state.to_pl1_time();
        let mut stat = self.env.game_state;
        if let Some(pcar) = self
            .world
            .core
            .player_view
            .validated_player_car(&self.world.core.vehicles)
            && let Some(v) = self.world.core.vehicles.get(pcar)
        {
            stat.cam_mode = v.sync.flags_20920;
        }
        stat.shell_mode = i32::from(!self.env.input.full_sim_enabled);

        let okor_veh = build_okor_veh_map_for_save(
            &self.env.resources,
            &xai_bytes,
            &self.world.core.catalog,
            &self.mod_vehicles,
            &self.world.ai,
        );

        let streams = Pl1SaveStreams {
            xai_bytes,
            env: env_stream,
            stat,
            resources: self.env.resources.clone(),
            thumbnail: Some(thumbnail.unwrap_or_else(Pl1Thumbnail::blank)),
            okor_veh,
        };

        let vfs = Arc::clone(&self.env.vfs);
        let prof = match vfs.stat(profile_path) {
            Ok(_) => Pl1Profile::open(vfs, profile_path, OpenMode::ReadWrite)?,
            Err(openkor_vfs::VfsError::NotFound(_)) => Pl1Profile::create(vfs, profile_path)?,
            Err(err) => {
                return Err(crate::pl1_save::Pl1SaveError::Cfbf(
                    openkor_formats::cfbf::CfbfError::from(err),
                )
                .into());
            }
        };
        prof.write_save_cp1251(save_name_cp1251, &streams)?;
        Ok(())
    }

    /// Executes one full simulation frame at timestamp `now_ms` in exact retail
    /// descending-priority order (`PreExecute` -> `View_BeginFrame` -> `100` -> `99` -> `98`).
    pub fn step_frame(&mut self, now_ms: f64) -> Option<PlayerFrameOutput> {
        if !self.env.world_loaded {
            self.env.clock.begin_frame(now_ms, true);
            return None;
        }

        // 1. `CKingApp::PreExecute`: `Player_Controls` (`truck_entity_shells.cpp:644-675`)
        let act0 = self.env.input.action_pressed(0);
        let act1 = self.env.input.action_pressed(1);
        let act2 = self.env.input.action_pressed(2);
        let act3 = self.env.input.action_pressed(3);
        let act4 = self.env.input.action_pressed(4);
        let control_in = PlayerControlInput {
            split_pedals: self.env.input.split_pedals,
            gas_btn: act0 as i16,
            brake_btn: act3 as i16,
            pedal_boost: act4 != 0,
            steer_axis: self.env.input.steer_axis,
            gas_axis: self.env.input.gas_axis,
            brake_axis: self.env.input.brake_axis,
            key_hold: act4 as u8,
            key_up: act1 as u8,
            key_down: act2 as u8,
            active_count: self.world.core.player_view.frame_count,
            ..PlayerControlInput::default()
        };
        let _ = self.world.player_controls(&control_in, &mut self.env);

        // 2. `View_BeginFrame`: advance simulation clock
        self.env.clock.begin_frame(now_ms, self.env.paused);
        if self.env.paused {
            return None;
        }

        // Retail `CoreQueue::tick == 0` (`core.cpp:449`): all world tasks are posted with
        // `Queue_PostEvent2(..., 0, 1)` (`due = 1`), so tick 0 runs only `View_BeginFrame`
        // and increments `queue_tick` to 1.
        if self.env.queue_tick == 0 {
            self.env.queue_tick = 1;
            return None;
        }
        self.env.queue_tick += 1;

        // 3. Priority 100: Weather, active Vehicles, free Movers
        let w_out = self.world.core.weather.step_frame(
            self.env.clock.main_view_dt,
            self.env.clock.main_view_time,
            self.env.lightning_flags,
            true,
        );
        // Retail `Weather_Frame` (`weather.cpp:1536-1541`) + `Lightning_Update` (`weather.cpp:1096-1121`):
        // bit 0 = lightning disabled (`cloud_dark < 0.80` or `thund=off`), bit 1 = active 1.0 s flash
        // triggered every 10.0 s of `main_view_time` during a thunderstorm.
        Self::step_lightning_layer(
            &mut self.env.lightning_flags,
            &mut self.env.last_lightning_time,
            w_out.sky.lightning_disabled,
            self.env.clock.main_view_time,
        );
        self.env.last_weather = Some(w_out);

        if self.env.mp_sync.is_some() {
            self.advance_guest_pose_tracks(now_ms);
        }
        // Deviation DEV-049: in Modern mode, run phased Phase A -> Phase B (joint convex-hull SAT
        // + PGS + Split Impulse) -> Phase C stepping; Classic mode runs the untouched retail loop.
        if self.world.core.fleet.collision_solver()
            == openkor_physics::collision_solver::CollisionSolverMode::Modern
        {
            self.step_modern_physics_frame();
        } else {
            self.step_active_vehicles();
            self.drain_pending_tree_knocks();
            self.step_free_movers();
        }

        // 4. Priority 99: `PlayerView::player_frame` + post-return `Light_Set -> Game_PlayerMessage`
        //    (`truck_entity_shells.cpp:762-783`, `helicopter.cpp:4795,4951`) + trigger-`4095` streaming.
        let p_out = {
            let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
            let out = self.world.player_frame(&mut ai_host, &mut self.env);
            let deferred = std::mem::take(&mut ai_host.deferred);
            self.env
                .flush_deferred_ai(&mut self.world.core, &mut self.world.ai, deferred);
            out
        };
        self.env.ui_events.active_triggers.clear();
        self.env.roof_cover_active = false;
        self.env.coastal_surf_timer =
            (self.env.coastal_surf_timer - self.env.clock.main_view_dt as f32).max(0.0);
        if let Some(pcar) = self
            .world
            .core
            .player_view
            .validated_player_car(&self.world.core.vehicles)
        {
            if let Some((car_room, m)) = self
                .world
                .core
                .vehicles
                .get(pcar)
                .and_then(|v| self.world.core.fleet.get(v.body))
                .map(|b| (b.item.room, b.item.mat500.m))
            {
                let d = self.world.core.player_view.camera_delta_556();
                let (lx, ly, lz) = (f64::from(d[0]), f64::from(d[1]), f64::from(d[2] - 1.0));
                let lw = Vec3::new(
                    (lz * f64::from(m[6])
                        + ly * f64::from(m[3])
                        + lx * f64::from(m[0])
                        + f64::from(m[9])) as f32,
                    (lx * f64::from(m[1])
                        + lz * f64::from(m[7])
                        + ly * f64::from(m[4])
                        + f64::from(m[10])) as f32,
                    (lx * f64::from(m[2])
                        + lz * f64::from(m[8])
                        + ly * f64::from(m[5])
                        + f64::from(m[11])) as f32,
                );
                let bg = self.env.scene.find_node(HostNodeHandle::NULL, "background");
                for probe_root in [car_room, bg] {
                    if probe_root.is_null() {
                        continue;
                    }
                    for ev in self.env.scene.query_world_events(probe_root, lw) {
                        self.handle_player_world_event(pcar, &m, &ev);
                    }
                }
            }
            // Retail `Game_Frame` (`world_objects.cpp:4340-4358`):
            // refuel and repair every active non-player vehicle whenever `(int)main_view_time % 60 == 0`.
            self.step_periodic_ai_maintenance();

            // Retail `Game_Frame` (`world_objects.cpp:4361`): `Car_555500(car) > 0.9`.
            let health = self.world.core.vehicles.car_health_555500(
                pcar,
                &self.world.core.fleet,
                &self.world.core.cabs,
            );
            if health > f64::from_bits(0x3fec_cccc_cccc_cccd) {
                if self.env.mp_sync.is_some() {
                    self.recover_mp_player_vehicle(pcar, None);
                } else {
                    self.env.play_trirr_movie = true;
                    self.env.ui_events.pending_end_game = Some(UiEndGameKind::Wrecked);
                }
            }
        }

        // 5. Priority 98: split `StartLights` (`Sl_Go` parity) + `SparksPool` / `FaderList`
        let is_truckball = self.env.mp_sync.as_ref().is_some_and(|mp| {
            mp.config.race_type == crate::mp_sync::MultiplayerRaceType::Truckball
        });
        let sl_out = self.world.core.player_view.start_lights_update(
            &self.world.core.vehicles,
            &mut self.world.core.cabs,
            &mut self.env,
        );
        if sl_out.triggered_go {
            let net_mode = self.env.input.net_game_mode;
            if !is_truckball {
                self.world.with_ai(&mut self.env, |ai, ai_host| {
                    for pl in ai.players.values_mut() {
                        if (pl.flags & 0x4000) != 0 {
                            pl.flags &= !4;
                        }
                    }
                    let _ = ai.start_races(ai_host);
                });
            }
            if net_mode != 0 {
                self.world.core.weather.state.flags &= 0xfffe_ffff;
                if let Some(mp) = self.env.mp_sync.as_mut() {
                    mp.race_started = true;
                }
            }
        }
        self.world.sparks_step_frame(&mut self.env);

        // 6. Priority 0: `Eff_TrafficLight` (`effects.cpp:3802-3838`), speed-radar cooldown
        //    (`Hel_573810`, `helicopter.cpp:1375`), and `doXCycle` (`truck_world_host_bridge.cpp:1291`).
        self.step_traffic_light_and_radars();
        if let Some(mp) = self.env.mp_sync.as_mut() {
            mp.update_send_due(now_ms);
            self.world.ai.net_tick_enabled = mp.net_send_due;
        }
        if !is_truckball {
            self.world
                .with_ai(&mut self.env, |ai, ai_host| ai.tick(ai_host));
        }
        if self.env.mp_sync.is_some() {
            self.step_multiplayer_post_tick();
        }

        // 7. Post-tick neighbor streaming (`Loader_Request` commits after Frame 1 `doXCycle`).
        //    Deactivate outgoing modules BEFORE unmounting their B3D clusters so entity
        //    destructors (e.g. `Vehicle_Destruct` for row-300 police helicopters) still read
        //    live room names and owning map cluster names .
        let vfs = Arc::clone(&self.env.vfs);
        if let Some((to_unmount, target_mod)) = self.env.scene.find_streaming_transition() {
            for unmounted in &to_unmount {
                self.env.deactivate_module_resources(
                    &mut self.world.core,
                    &mut self.world.ai,
                    unmounted,
                    &[],
                );
            }
            if let Ok(plan) =
                self.env
                    .scene
                    .commit_streaming_transition(vfs.as_ref(), &to_unmount, &target_mod)
                && (plan.mounted_module.is_some() || !plan.unmounted_modules.is_empty())
            {
                self.env
                    .apply_stream_plan(&mut self.world.core, &mut self.world.ai, &plan);
            }
        }

        Some(p_out)
    }

    /// Deactivates currently mounted simulation map modules BEFORE `load_room` unmounts their
    /// B3D clusters so entity teardowns still see live room/cluster names, while preserving any
    /// resource IDs in `skip_ids` (e.g. the player truck and hitched trailer on neighbor teleports).
    pub(crate) fn reload_room_with_deactivation(
        &mut self,
        mod_name: &str,
        room_name: &str,
        skip_ids: &[i32],
    ) {
        let vfs = Arc::clone(&self.env.vfs);
        let old_mods = self.env.scene.mounted_sim_map_modules();
        for old_mod in &old_mods {
            self.env.deactivate_module_resources(
                &mut self.world.core,
                &mut self.world.ai,
                old_mod,
                skip_ids,
            );
        }
        if let Ok(plan) = self.env.scene.load_room(vfs.as_ref(), mod_name, room_name) {
            self.env
                .apply_stream_plan(&mut self.world.core, &mut self.world.ai, &plan);
        }
    }

    /// Retail `Game_Frame` (`src/truck/world_objects.cpp:4340-4358`):
    /// refuels and repairs every active AI vehicle at 60-second boundaries (`60s, 120s, ...`).
    pub(crate) fn step_periodic_ai_maintenance(&mut self) {
        let sec = self.env.clock.main_view_time as i32;
        if sec <= 0 || (sec % 60) != 0 {
            return;
        }
        let player_car = self
            .world
            .core
            .player_view
            .validated_player_car(&self.world.core.vehicles);
        let ai_cars: Vec<TruckCarId> = self
            .world
            .ai
            .players
            .values()
            .filter_map(|pl| {
                let cid = *self.env.res_to_car.get(&pl.vr_id)?;
                (Some(cid) != player_car).then_some(cid)
            })
            .collect();
        for cid in ai_cars {
            if let Some(cab_id) = self.world.core.vehicles.get(cid).and_then(|v| v.cab)
                && let Some(cab) = self.world.core.cabs.get_mut(cab_id)
            {
                cab.wear.ramps[2].set_position(1.0);
                cab.wear.ramps[3].set_position(1.0);
            }
            self.world
                .core
                .vehicles
                .refuel_full(cid, &mut self.world.core.cabs);
            let hitch_partner = self
                .world
                .core
                .vehicles
                .get(cid)
                .filter(|v| v.kind == VehicleKind::Tractor)
                .and_then(|v| v.hitch_partner);
            if let Some(tid) = hitch_partner {
                let mut tx = 1.0f32;
                let _ = self.world.core.vehicles.vehicle_lower_step(
                    tid,
                    &mut tx,
                    &mut self.world.core.fleet,
                    &mut self.world.core.cabs,
                    &self.world.core.catalog,
                );
            }
            let mut x = 1.0f32;
            let _ = self.world.core.vehicles.vehicle_lower_step(
                cid,
                &mut x,
                &mut self.world.core.fleet,
                &mut self.world.core.cabs,
                &self.world.core.catalog,
            );
        }
    }

    /// Retail `Eff_TrafficLight` (`src/truck/effects.cpp:3802-3838`) and speed-radar cooldown
    /// (`Hel_573810`, `src/truck/helicopter.cpp:1375-1380`).
    pub(crate) fn step_traffic_light_and_radars(&mut self) {
        const TL_RATE: f64 = f64::from_bits(0x3fd9_9999_9999_999a); // 0.4
        const RADAR_COOLDOWN: f64 = f64::from_bits(0x4008_0000_0000_0000); // 3.0 s
        let t = self.env.clock.main_view_time;
        let ph = ((t * TL_RATE) as i32).rem_euclid(12);
        let (state36, a, b) = if ph < 4 {
            (0, 0, 3)
        } else if ph == 4 {
            let k = ((t + t) as i32).rem_euclid(2);
            (0, k, i32::from(k != 0) + 3)
        } else if ph == 5 {
            (0, 2, 5)
        } else if ph < 10 {
            (1, 3, 0)
        } else if ph == 10 {
            let k = ((t + t) as i32).rem_euclid(2);
            (1, i32::from(k != 0) + 3, k)
        } else {
            (0, 5, 2)
        };
        self.env.traffic_light_state = Some(state36);
        let k0 = self
            .env
            .scene
            .find_node(HostNodeHandle::NULL, "TrafficLightKey0");
        if !k0.is_null() {
            self.env.scene.switch_select(k0, a);
        }
        let k1 = self
            .env
            .scene
            .find_node(HostNodeHandle::NULL, "TrafficLightKey1");
        if !k1.is_null() {
            self.env.scene.switch_select(k1, b);
        }
        let mut cooled_radars = Vec::new();
        for (&id, item) in &self.env.world_items {
            if item.kind == 3
                && item.state > 0
                && crate::lt_or_unordered(item.trigger_time + RADAR_COOLDOWN, t)
            {
                cooled_radars.push(id);
            }
        }
        for id in cooled_radars {
            self.env.update_hazard_entry_state(id, 0, false, true);
        }
        self.env
            .step_gas_station_explosions(self.env.clock.main_view_dt as f32);
    }

    /// Retail `Game_PlayerMessage` (`src/truck/helicopter.cpp:4790-5255`) player trigger handler:
    /// ring-race checkpoints/start/finish (`7`, `26`), station/bay/present triggers (`14/21`, `15`,
    /// `17`, `19`, `20`, `25`), roof cover (`22`), `50 m` weather-zone blend (`23`), deep water
    /// (`16`), out-of-bounds (`3264`), red-light violation (`29`), and speed radar (`30`).
    pub(crate) fn handle_player_world_event(
        &mut self,
        pcar: TruckCarId,
        m: &[f32; 12],
        ev: &WorldEventItem,
    ) {
        match ev.a {
            4 => {
                // Retail tunnel/canopy rain & glare suppress (`helicopter.cpp:4809-4815`).
                self.env.roof_cover_active = true;
                self.world.core.weather.state.flags |= 128;
            }
            5 => {
                // Retail sun-flare suppress (`helicopter.cpp:4816-4819`).
                self.world.core.weather.state.flags |= 128;
            }
            6 => {
                // Retail `skyIdx76` / `fog_flag` override (`helicopter.cpp:4820-4824`).
                self.world.core.weather.set_active_fog_flag(ev.b);
            }
            7 => {
                // Retail ring-race checkpoint sequence (`helicopter.cpp:4830-4865`):
                // checkpoints 1..4 per lap across 3 laps; `AI_MarkHuman` + `Ai_FinishPlayer`.
                let Some(pl) = self.world.core.vehicles.get(pcar).and_then(|v| v.player) else {
                    return;
                };
                if self.world.ai.race_state() != 1 || (self.world.ai.player_flags(pl) & 0x4000) == 0
                {
                    return;
                }
                let lap = ev.b;
                if lap != self.env.race_checkpoint + 1 {
                    if lap == 2 && self.env.race_checkpoint == 0 {
                        self.env
                            .ui_events
                            .push_notice(UiNoticeCardEvent::RaceNotice {
                                kind: 6,
                                lap: 0,
                                total_laps: 3,
                            });
                    }
                    return;
                }
                self.world.ai.mark_human(lap);
                self.env.race_checkpoint = lap;
                let is_trial = self.env.mp_sync.as_ref().is_some_and(|mp| {
                    mp.config.race_type == crate::mp_sync::MultiplayerRaceType::Trial
                });
                let last_checkpoint: i32 = if is_trial { 2 } else { 4 };
                let total_laps: i32 = if is_trial { 1 } else { 3 };
                if self.env.race_checkpoint != last_checkpoint {
                    if self.env.race_checkpoint > 0 {
                        self.env
                            .ui_events
                            .push_notice(UiNoticeCardEvent::RaceNotice {
                                kind: 7,
                                lap: self.env.race_checkpoint,
                                total_laps,
                            });
                    }
                    return;
                }
                self.env.race_lap += 1;
                if self.env.race_lap == total_laps {
                    self.env.race_lap = 0;
                    let deferred = {
                        let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
                        let _ = self.world.ai.finish_player(pl, &mut ai_host);
                        ai_host.deferred
                    };
                    self.env
                        .flush_deferred_ai(&mut self.world.core, &mut self.world.ai, deferred);
                    if self.env.mp_sync.is_some() {
                        if let Some(player) = self.world.ai.players.get_mut(&pl) {
                            player.dirty_sync = true;
                            player.flags &= !0x4000;
                        }
                        let savex = self.world.ai.encode_player_net_savex(pl);
                        if let Some(mp) = self.env.mp_sync.as_mut() {
                            let mut msg = openkor_net::inet_message::InetMessage::new();
                            if let Some(bytes) = savex {
                                let _ = msg
                                    .add_data_block(openkor_net::records::MSG_PLAYER_STATE, &bytes);
                            }
                            let end_rec = openkor_net::records::EndGameRecord {
                                phase: openkor_net::records::END_GAME_PHASE_NET_RESTART,
                            }
                            .encode();
                            let _ =
                                msg.add_data_block(openkor_net::records::MSG_END_GAME, &end_rec);
                            mp.enqueue_broadcast(&msg);
                            mp.pending_mp_end_game =
                                Some(openkor_net::records::END_GAME_PHASE_NET_RESTART);
                        }
                    }
                } else {
                    self.env
                        .ui_events
                        .push_notice(UiNoticeCardEvent::RaceNotice {
                            kind: 3,
                            lap: self.env.race_lap,
                            total_laps,
                        });
                }
                self.env.race_checkpoint = -1;
            }
            14 | 21 => {
                self.env.ui_events.active_triggers.push(UiActiveTrigger {
                    kind: UiTriggerKind::GasStation,
                    sub: ev.b,
                });
            }
            15 => {
                self.env.ui_events.active_triggers.push(UiActiveTrigger {
                    kind: UiTriggerKind::ServiceStation,
                    sub: ev.b,
                });
            }
            17 => {
                self.env.ui_events.active_triggers.push(UiActiveTrigger {
                    kind: UiTriggerKind::WarehouseBay,
                    sub: ev.b,
                });
            }
            19 => {
                self.env.ui_events.active_triggers.push(UiActiveTrigger {
                    kind: UiTriggerKind::TownBoard,
                    sub: ev.b,
                });
            }
            20 => {
                self.env.ui_events.active_triggers.push(UiActiveTrigger {
                    kind: UiTriggerKind::CargoPresent,
                    sub: ev.b,
                });
            }
            22 => {
                // Retail roof/tunnel cover (`helicopter.cpp:5130-5141`): suppress windscreen rain,
                // wipers, and sun flare while under cover.
                self.world.core.weather.state.flags |= 128 | 64;
                self.env.roof_cover_active = true;
            }
            23 => {
                // Retail `50 m` plane-distance smooth weather-zone blend (`helicopter.cpp:5142-5155`).
                if !ev.has_data {
                    return;
                }
                let p = ev.data;
                let d = ((f64::from(m[11]) * f64::from(p[2])
                    + f64::from(m[10]) * f64::from(p[1])
                    + f64::from(m[9]) * f64::from(p[0])
                    + f64::from(p[3]))
                    * 0.02)
                    .clamp(0.0, 1.0);
                self.world
                    .core
                    .weather
                    .mix
                    .set_zone_mix(ev.b - 1, (1.0 - d) as f32);
            }
            25 => {
                self.env.ui_events.active_triggers.push(UiActiveTrigger {
                    kind: UiTriggerKind::TrailerPresent,
                    sub: ev.b,
                });
            }
            26 => {
                // Retail ring-race start light / finish gate (`helicopter.cpp:5156-5167`).
                if ev.b == 0 {
                    if self.world.ai.race_pending() {
                        self.world
                            .core
                            .player_view
                            .start_lights_restart(&mut self.env);
                    }
                    return;
                }
                if let Some(pl) = self.world.core.vehicles.get(pcar).and_then(|v| v.player)
                    && (self.world.ai.player_flags(pl) & 0x4000) != 0
                {
                    let deferred = {
                        let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
                        let _ = self.world.ai.human_finished(&mut ai_host);
                        ai_host.deferred
                    };
                    self.env
                        .flush_deferred_ai(&mut self.world.core, &mut self.world.ai, deferred);
                }
            }
            28 => {
                // Retail coastal surf ambience timer (`gm_6f34c8 = 0.4`, `helicopter.cpp:5168-5170`).
                self.env.coastal_surf_timer = 0.4;
            }
            3264 => {
                if self.env.mp_sync.is_some() {
                    self.recover_mp_player_vehicle(pcar, None);
                } else {
                    self.env.play_trirr_movie = true;
                    self.env.ui_events.pending_end_game = Some(UiEndGameKind::Wrecked);
                }
            }
            16 => {
                if ev.has_data && m[11] < ev.data[0] {
                    if self.env.mp_sync.is_some() {
                        self.recover_mp_player_vehicle(pcar, Some(ev.data[0]));
                    } else {
                        self.env.play_trirr_movie = true;
                        self.env.ui_events.pending_end_game = Some(UiEndGameKind::Wrecked);
                    }
                }
            }
            29 => {
                const RED_LIGHT_FINE: f64 = f64::from_bits(0x4089_f000_0000_0000); // 830.0
                let Some(tl_state) = self.env.traffic_light_state else {
                    return;
                };
                let a = ev.b;
                let mut on = if a % 10 == 0 { tl_state } else { tl_state ^ 1 };
                let k = a / 10;
                if k == 4 {
                    if self.env.traffic_light_green_passed == 0 {
                        let pos = Vec3::new(m[9], m[10], m[11]);
                        if crate::ai_driver::fx_vehicle_near(
                            &self.world.core,
                            &self.world.ai,
                            pos,
                            &self.env,
                        ) && let Some(pl) =
                            self.world.core.vehicles.get(pcar).and_then(|v| v.player)
                        {
                            let mut law = self.world.ai.player_law(pl);
                            law.tail.d48 += RED_LIGHT_FINE;
                            self.world.ai.player_set_law(pl, law);
                        }
                    }
                    self.env.traffic_light_green_passed = 1;
                } else {
                    if k == 1 || k == 3 {
                        on ^= 1;
                    }
                    self.env.traffic_light_green_passed = i32::from(on != 0);
                }
            }
            30 => {
                if !ev.has_data {
                    return;
                }
                let Some((cab_id, player_opt)) = self
                    .world
                    .core
                    .vehicles
                    .get(pcar)
                    .and_then(|v| v.cab.map(|c| (c, v.player)))
                else {
                    return;
                };
                let p = ev.data;
                // Retail `Gm_Facing` (`helicopter.cpp:4729`): world forward vector `m * (0,1,0)`.
                let dot = f64::from(p[3]) * f64::from(m[5])
                    + f64::from(p[2]) * f64::from(m[4])
                    + f64::from(p[1]) * f64::from(m[3]);
                if ev.b == -1 {
                    if dot > 0.0
                        && let Some(v) = self.world.core.vehicles.get_mut(pcar)
                    {
                        v.sync.player_dist_20952 = 0.5;
                    }
                    return;
                }
                let Some(pl) = player_opt else {
                    return;
                };
                if self
                    .world
                    .ai
                    .player_get_state(pl)
                    .is_some_and(|slots| slots[16].dw0 != 0)
                {
                    return;
                }
                if crate::le_or_unordered(dot, 0.0) {
                    return;
                }
                if let Some(v) = self.world.core.vehicles.get_mut(pcar) {
                    v.sync.player_dist_20952 = 0.5;
                }
                let speed = self
                    .world
                    .core
                    .cabs
                    .get(cab_id)
                    .map_or(0.0, |c| f64::from(c.snap.saved_proj_speed_13100));
                const MPS_TO_KMPH: f64 = f64::from_bits(0x400c_cccc_cccc_cccd); // 3.6
                const KMPH_TO_MPS: f64 = f64::from_bits(0x3fd1_c71c_71c7_1c72); // 1/3.6
                const RADAR_MARGIN: f32 = f32::from_bits(0x40a0_0000); // 5.0
                const OVER_TIER2: f32 = f32::from_bits(0x41a0_0000); // 20.0
                const OVER_TIER3: f32 = f32::from_bits(0x4220_0000); // 40.0
                const FINE_UNIT: f64 = f64::from_bits(0x406f_4000_0000_0000); // 250.0
                let lim = speed * MPS_TO_KMPH;
                if crate::ge_or_unordered(f64::from(p[0]), lim) {
                    return;
                }
                let can_fire = self.env.world_items.get(&ev.b).is_some_and(|it| {
                    it.state == 0
                        && NativeSceneAdapter::decode_node(it.node)
                            .is_none_or(|nid| !self.env.scene.graph.is_node_hidden(nid))
                });
                if !can_fire {
                    return;
                }
                if let Some(item) = self.env.world_items.get_mut(&ev.b) {
                    item.trigger_time = self.env.clock.main_view_time;
                }
                self.env.update_hazard_entry_state(ev.b, 1, false, true);
                self.world.core.ai_drivers.fine_limit_6f3488 = (p[0] as i32) - 5;
                self.world.core.ai_drivers.fine_speed_6f348c = lim as i32;
                self.env.last_fine_limit = self.world.core.ai_drivers.fine_limit_6f3488;
                self.env.last_fine_speed = self.world.core.ai_drivers.fine_speed_6f348c;
                let over = f64::from(p[0]) - f64::from(RADAR_MARGIN);
                let tier = if (over + f64::from(OVER_TIER3)) * KMPH_TO_MPS < speed {
                    3.0
                } else if (over + f64::from(OVER_TIER2)) * KMPH_TO_MPS < speed {
                    2.0
                } else {
                    1.0
                };
                let fine = tier * FINE_UNIT;
                let deferred = {
                    let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
                    let _ = self.world.ai.fine_for_speeding(pl, fine, &mut ai_host);
                    ai_host.deferred
                };
                self.env
                    .flush_deferred_ai(&mut self.world.core, &mut self.world.ai, deferred);
            }
            _ => {}
        }
    }

    fn step_active_vehicles(&mut self) {
        let active: Vec<TruckCarId> = self.world.core.vehicles.iter_active().collect();
        let player_car = self
            .world
            .core
            .player_view
            .validated_player_car(&self.world.core.vehicles);

        for car_id in active {
            let Some((kind, is_police, is_ai)) = self.world.core.vehicles.get(car_id).map(|v| {
                (
                    v.kind,
                    self.env.police_cars.contains(&car_id),
                    self.env.ai_logged_cars.contains(&car_id),
                )
            }) else {
                continue;
            };

            let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
            if is_police {
                let _ = self
                    .world
                    .cop_step(AiVehicleId::from(car_id), &mut ai_host, &mut self.env);
            } else {
                match kind {
                    VehicleKind::Trailer => {
                        // Retail `CoreQueue`: hitched trailers are unscheduled from the
                        // independent queue and stepped exclusively inside `tractor_frame`.
                        if self
                            .world
                            .core
                            .vehicles
                            .get(car_id)
                            .is_some_and(|v| v.hitch_partner.is_some())
                        {
                            continue;
                        }
                        let _ = self.world.core.car_55edf0_with_driver(
                            car_id,
                            player_car,
                            &mut self.world.ai,
                            &mut ai_host,
                            &mut self.env,
                        );
                    }
                    _ if is_ai => {
                        let mut flags = 0u32;
                        let should_step = self.world.ai_car_frame(
                            AiVehicleId::from(car_id),
                            &mut flags,
                            &mut ai_host,
                            &mut self.env,
                        );
                        if should_step {
                            if kind == VehicleKind::Tractor {
                                let _ = self.world.core.tractor_frame_with_driver(
                                    car_id,
                                    player_car,
                                    &mut self.world.ai,
                                    &mut ai_host,
                                    &mut self.env,
                                );
                            } else {
                                let _ = self.world.core.car_body_step_with_driver(
                                    car_id,
                                    player_car,
                                    &mut self.world.ai,
                                    &mut ai_host,
                                    &mut self.env,
                                );
                            }
                            self.world.car_hits_and_frame(
                                AiVehicleId::from(car_id),
                                flags,
                                &mut ai_host,
                                &mut self.env,
                            );
                        }
                    }
                    VehicleKind::Tractor => {
                        let _ = self.world.core.tractor_frame_with_driver(
                            car_id,
                            player_car,
                            &mut self.world.ai,
                            &mut ai_host,
                            &mut self.env,
                        );
                    }
                    VehicleKind::Standard => {
                        let _ = self.world.core.car_body_step_with_driver(
                            car_id,
                            player_car,
                            &mut self.world.ai,
                            &mut ai_host,
                            &mut self.env,
                        );
                    }
                }
            }
            let deferred = std::mem::take(&mut ai_host.deferred);
            self.env
                .flush_deferred_ai(&mut self.world.core, &mut self.world.ai, deferred);
        }
    }

    /// Retail `TreeBox_CreateHost` (`src/truck/startup.cpp:1414-1453`) +
    /// `Scenery_CreateTreeBox` (`src/truck/vehicle_seam.cpp:1402-1432`):
    /// spawns a physical `MoverKind::FallingTree` rigid body (`Tree_Fir`, `obj_groups[6]`),
    /// probes ground normal below the stump, applies `tree_box_slope_impulse` from the
    /// colliding vehicle's pre-bounce velocity (`saved_vel_452`), and detaches the old
    /// `"sharpTerrainTree"` line collider.
    pub(super) fn drain_pending_tree_knocks(&mut self) {
        const PROBE_UP: f32 = f32::from_bits(0x4120_0000); // 10.0 (`g_tr64c450`)
        const PROBE_DN: f32 = f32::from_bits(0xc120_0000); // -10.0 (`g_tr64c968`)
        const CONTACT_DIST_SQ_MAX: f32 = f32::from_bits(0x447a_0000); // 1000.0 (`g_tr64d7b8`)

        let knocks = std::mem::take(&mut self.env.pending_tree_knocks);
        if knocks.is_empty() {
            return;
        }
        let tree_type_id = {
            let g6 = self.world.core.catalog.models.obj_groups[6];
            if g6 >= 0 && (g6 as usize) < self.world.core.catalog.models.active_count() {
                g6
            } else {
                self.world
                    .core
                    .catalog
                    .models
                    .find_by_name("Tree_Fir")
                    .map_or(28, |i| i as i32)
            }
        };

        for knock in knocks {
            let _ = self.env.scene.graph.detach_node(knock.line_node);
            let _ = self.env.scene.graph.destroy_dynamic_node(knock.line_node);

            let local_mat = Mat3x4::translation(knock.base);
            let (placed_mat, model_param) = self
                .world
                .core
                .catalog
                .models
                .records
                .get(usize::try_from(tree_type_id).unwrap_or(usize::MAX))
                .map_or((local_mat, 1.0_f32), |m| {
                    (
                        (Mat3x4 { m: m.base_mat }).mul_mat(&local_mat),
                        m.model_param(),
                    )
                });
            let mover_params = SpawnMoverParams {
                kind: MoverKind::FallingTree,
                host_node: HostNodeHandle::NULL,
                room: knock.room,
                parent_mat: placed_mat,
                local_mat,
                scale: model_param,
                net_id: 0,
                resource_id: tree_type_id,
                preallocated_object_id: None,
                node_name: format!("ftree_{}", knock.tree_node.0),
                resource_cluster_name: String::new(),
            };
            let mover = self.world.core.spawn_mover(&mover_params, &mut self.env);
            let host_node = self.env.scene.spawn_mover_node(
                mover,
                format!("ftree_{}", knock.tree_node.0),
                None,
                knock.room,
                placed_mat,
                knock.radius,
            );
            if let Some(m) = self.world.core.fleet.get_mut(mover) {
                m.item.host_node = host_node;
            }
            if let Some(mid) = ModelId::from_catalog(tree_type_id) {
                let _ = self.world.core.parked_setup(mover, mid, 0, &mut self.env);
            }
            self.world.core.fleet.dispatch_find_neighbours(mover);

            let from = Vec3::new(knock.base.x, knock.base.y, knock.base.z + PROBE_UP);
            let to = Vec3::new(knock.base.x, knock.base.y, knock.base.z + PROBE_DN);
            let ground_nrm = self
                .env
                .scene
                .query_scene(
                    SceneQueryKind::GroundRay,
                    Some(mover),
                    knock.room,
                    from,
                    to,
                    0.0,
                )
                .map_or([0.0, 0.0, 1.0], |h| [h.normal.x, h.normal.y, h.normal.z]);

            if let Some(vel) = self
                .world
                .core
                .fleet
                .find_tree_contact_vel(mover, CONTACT_DIST_SQ_MAX)
                && let Some(inv) = self.world.core.fleet.get(mover).map(|b| b.item.mat596)
                && let Some(imp) = crate::startup::tree_box_slope_impulse(vel, ground_nrm, &inv)
            {
                self.world.core.fleet.set_velocity(
                    mover,
                    imp.linear_vel,
                    "TreeBox_CreateHost",
                    &mut self.env,
                );
                self.world.core.fleet.set_spin(
                    mover,
                    imp.angular_vel,
                    "TreeBox_CreateHost",
                    &mut self.env,
                );
            }
            self.world.core.fleet.movite_586180(mover, &mut self.env);
            self.env.falling_trees.insert(
                mover,
                FallingTreeVisual {
                    cluster: knock.cluster,
                    tree_node: knock.tree_node,
                    flags: knock.flags,
                    height: knock.radius,
                },
            );
            let intensity = ((knock.impulse.length() as f32) / 180_000.0).clamp(0.45, 1.0);
            if self.env.pending_tree_crashes.len() >= 128 {
                self.env.pending_tree_crashes.drain(..64);
            }
            self.env
                .pending_tree_crashes
                .push(([knock.base.x, knock.base.y, knock.base.z], intensity));
        }
    }

    pub(super) fn step_free_movers(&mut self) {
        let movers: Vec<(MoverId, MoverKind)> = self
            .world
            .core
            .fleet
            .iter_active()
            .filter_map(|mid| {
                let m = self.world.core.fleet.get(mid)?;
                // Retail `Item_Rest` (`moving_items.cpp:747`): sleeping movers (`state_1200 == 0`)
                // do not repost per-frame physics until awakened by `Box_ReceiveHit` / `Movite_586180`.
                (m.kind != MoverKind::VehicleBody && m.item.state_1200 != 0)
                    .then_some((mid, m.kind))
            })
            .collect();

        for (mid, kind) in movers {
            match kind {
                MoverKind::FallingTree | MoverKind::ParkedCar => {
                    self.world.core.fleet.ftree_run(mid, &mut self.env);
                }
                MoverKind::TrashBox => {
                    self.world.core.fleet.trash_box_run(mid, &mut self.env);
                }
                MoverKind::SceneryEvent => {
                    self.world.core.fleet.scenery_run(mid, &mut self.env);
                }
                MoverKind::PlainItem | MoverKind::RigidBody | MoverKind::VehicleBody => {
                    self.world.core.fleet.item_rest(mid, &mut self.env);
                }
            }
        }

        // Drain deferred mover -> vehicle kinematics, poses & hits (`truck_world_fleet.rs:877-895`).
        self.world.core.vehicles.sync_dirty_cab_kinematics(
            &mut self.world.core.fleet,
            &mut self.world.core.cabs,
            Some(&mut self.world.core.copters),
            &mut self.env,
        );
        let dirty_pos = self.world.core.fleet.drain_dirty_vehicle_pos();
        for (mid, room, mat, _flags) in dirty_pos {
            if let Some(car) = self.world.core.vehicles.find_by_body(mid) {
                self.world.core.vehicles.car_54c8d0(
                    car,
                    room,
                    &mat,
                    &mut self.world.core.fleet,
                    &mut self.world.core.cabs,
                    &mut self.world.core.copters,
                    &self.world.core.catalog,
                    &self.world.core.startup,
                    &mut self.env,
                );
            }
        }
        let pending_hits = self.world.core.fleet.drain_pending_vehicle_hits();
        for (mid, pt, dir) in pending_hits {
            if let Some(car) = self.world.core.vehicles.find_by_body(mid) {
                let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
                self.world.core.vehicles.car_hit(
                    car,
                    pt,
                    dir,
                    &mut self.world.core.fleet,
                    &mut self.world.core.cabs,
                    &self.world.core.catalog,
                    &mut self.world.ai,
                    &mut ai_host,
                    &mut self.env,
                );
                self.env.flush_deferred_ai(
                    &mut self.world.core,
                    &mut self.world.ai,
                    ai_host.deferred,
                );
            }
        }
    }

    /// Captures a canonical [`OracleFrameSnapshot`] matching `Oracle_EndFrame` (`src/engine/oracle.cpp`).
    #[must_use]
    pub fn oracle_frame_snapshot(&self, frame_index: u64, paused: bool) -> OracleFrameSnapshot {
        if !self.env.world_loaded {
            return OracleFrameSnapshot {
                frame_index: frame_index as i64,
                paused,
                no_frame: false,
                render_flags: RETAIL_ORACLE_RENDER_FLAGS as u32,
                world_loaded: 0,
                money: 0.0,
                hd_time: 0.0,
                ai_time: 0.0,
                state_dump_pos: 0,
                truck: None,
                player_car: None,
                players: Some(PlayersSnapshot {
                    logged: Vec::new(),
                    total_count: 0,
                }),
            };
        }
        let w = self.world.core.weather.oracle_snapshot();
        let pcar = self.world.oracle_player_car_snapshot();
        let ai_snap = self.world.ai.oracle_snapshot();

        let logged: Vec<DumpPlayerSnap> = ai_snap.players[..ai_snap.logged_players.min(8)]
            .iter()
            .map(|p| DumpPlayerSnap {
                vrid: p.vr_id,
                kind: p.kind,
                place: p.place,
                pos: p.pos,
            })
            .collect();

        OracleFrameSnapshot {
            frame_index: frame_index as i64,
            paused,
            no_frame: false,
            render_flags: RETAIL_ORACLE_RENDER_FLAGS as u32,
            world_loaded: i32::from(ai_snap.world_loaded),
            // Retail `Oracle_GetStateRefs` binds `money` to multiplayer score `g_6f3338[0]` (`0.0` in SP).
            money: 0.0,
            hd_time: 0.0,
            ai_time: ai_snap.ai_time,
            state_dump_pos: 0,
            truck: w.has_truck.then_some(TruckSnapshot {
                hour: w.truck_hour,
                stillness: w.truck_stillness,
            }),
            player_car: pcar.has_car.then_some(DumpCarSnap {
                pos: pcar.pos,
                vel: pcar.vel,
                angvel: pcar.angvel,
                fwd: pcar.fwd,
                up: pcar.up,
                fuel: pcar.fuel,
                wear: pcar.wear,
            }),
            players: Some(PlayersSnapshot {
                logged,
                total_count: ai_snap.player_count,
            }),
        }
    }
}

/// Parses retail `TRUCK.INI` `[EFFECTS] wdemo` (`on` case-insensitive, stripping `;` comments).
#[must_use]
pub(super) fn parse_effects_wdemo(doc: &openkor_formats::ini::IniDocument) -> bool {
    doc.get_bytes(b"EFFECTS", b"wdemo")
        .and_then(|v| {
            let before_comment = v.split(|&b| b == b';').next()?;
            let tok = before_comment
                .split(|&b| b == b' ' || b == b'\t' || b == b'\r' || b == b'\n')
                .find(|s| !s.is_empty())?;
            std::str::from_utf8(tok).ok()
        })
        .is_some_and(|s| s.eq_ignore_ascii_case("on"))
}
