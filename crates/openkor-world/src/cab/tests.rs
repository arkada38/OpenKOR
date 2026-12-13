use crate::catalog::{CarCatalog, CarTypeCatalog, CarTypeRecord};
use crate::host::{
    HostNodeHandle, SceneFxEvent, SceneHost, SceneKnockOverCmd, SceneQueryHit, SceneQueryKind,
    SurfaceMaterial,
};
use crate::ids::MoverId;
use crate::truck_world::{HistoryRegistry, StartupRuntime};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::hitch::{ExactJointRequest, ExactJointResponse};

use super::lifecycle::*;
use super::types::*;

/// Deterministic mock [`SceneHost`] with flat ground plane at `z = ground_z`,
/// optional per-query override, and recorded fatal/query traces.
struct MockCabHost {
    game_time: f64,
    frame_time: f64,
    main_view_time: f64,
    main_view_dt: f64,
    rng_state: u32,
    ground_z: f32,
    ground_normal: Vec3,
    ground_material: Option<SurfaceMaterial>,
    ground_raw_flags: u32,
    ground_room: HostNodeHandle,
    ground_hits: bool,
    parts1_returns_kind12: bool,
    slide_miss_room: Option<HostNodeHandle>,
    slide_miss_raw_flags: u32,
    room_transition_target: Option<HostNodeHandle>,
    camera_mat: Mat3x4,
    fatals: Vec<String>,
    queries: Vec<(SceneQueryKind, Vec3, Vec3)>,
}

impl Default for MockCabHost {
    fn default() -> Self {
        Self {
            game_time: 100.0,
            frame_time: 1.0 / 60.0,
            main_view_time: 200.0,
            main_view_dt: 1.0 / 60.0,
            rng_state: 12345,
            ground_z: 0.0,
            ground_normal: Vec3::new(0.0, 0.0, 1.0),
            ground_material: Some(SurfaceMaterial {
                kind0: 1,
                kind1: 1,
                param_count: 1,
                params_bits: [0.5_f32.to_bits(), 0, 0, 0],
            }),
            ground_raw_flags: 1,
            ground_room: HostNodeHandle(10),
            ground_hits: true,
            parts1_returns_kind12: false,
            slide_miss_room: None,
            slide_miss_raw_flags: 0,
            room_transition_target: None,
            camera_mat: Mat3x4::IDENTITY,
            fatals: Vec::new(),
            queries: Vec::new(),
        }
    }
}

impl SceneHost for MockCabHost {
    fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        node
    }
    fn node_parent(&mut self, _node: HostNodeHandle) -> HostNodeHandle {
        HostNodeHandle::NULL
    }
    fn node_name(&mut self, _node: HostNodeHandle) -> Option<String> {
        None
    }
    fn query_room_transition(
        &mut self,
        room: HostNodeHandle,
        _from: Vec3,
        _to: Vec3,
    ) -> Option<HostNodeHandle> {
        Some(self.room_transition_target.unwrap_or(room))
    }
    fn lookup_room_with_flag(
        &mut self,
        room: HostNodeHandle,
        _from: Vec3,
        _to: Vec3,
    ) -> (Option<HostNodeHandle>, bool) {
        (Some(self.room_transition_target.unwrap_or(room)), false)
    }
    fn node_get_local_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
        Mat3x4::IDENTITY
    }
    fn node_get_world_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
        Mat3x4::IDENTITY
    }
    fn node_apply_matrix(&mut self, _node: HostNodeHandle, _mat: Mat3x4, _checked: bool) {}
    fn switch_select(&mut self, _node: HostNodeHandle, _idx: i32, _checked: bool) {}
    fn query_scene(
        &mut self,
        kind: SceneQueryKind,
        _skip: Option<MoverId>,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        _radius: f32,
    ) -> Option<SceneQueryHit> {
        self.queries.push((kind, from, to));
        if kind == SceneQueryKind::SlideMove {
            if let Some(next_room) = self.slide_miss_room {
                return Some(SceneQueryHit {
                    raw_flags: self.slide_miss_raw_flags,
                    hit_node: next_room,
                    point: to,
                    normal: self.ground_normal,
                    ..SceneQueryHit::default()
                });
            }
            return None;
        }
        if kind == SceneQueryKind::WheelGroundParts2 && self.parts1_returns_kind12 {
            return None;
        }
        if kind == SceneQueryKind::WheelGroundParts1 && self.parts1_returns_kind12 {
            return Some(SceneQueryHit {
                raw_flags: 1,
                point: Vec3::new(from.x, from.y, self.ground_z + 0.25),
                normal: self.ground_normal,
                hit_node: self.ground_room,
                material: None,
                ..SceneQueryHit::default()
            });
        }
        if !self.ground_hits {
            if (self.ground_raw_flags & 2) != 0 {
                return Some(SceneQueryHit {
                    raw_flags: self.ground_raw_flags,
                    hit_node: self.ground_room,
                    point: to,
                    normal: self.ground_normal,
                    ..SceneQueryHit::default()
                });
            }
            return None;
        }
        // Intersect segment from -> to with plane z = ground_z (or return plane point directly).
        let dz = to.z - from.z;
        let t = if dz.abs() > 1e-6 {
            ((self.ground_z - from.z) / dz).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let pt = Vec3::new(
            from.x + (to.x - from.x) * t,
            from.y + (to.y - from.y) * t,
            self.ground_z,
        );
        Some(SceneQueryHit {
            raw_flags: self.ground_raw_flags,
            point: pt,
            normal: self.ground_normal,
            hit_node: if self.ground_room.is_null() {
                room
            } else {
                self.ground_room
            },
            material: self.ground_material,
            ..SceneQueryHit::default()
        })
    }
    fn game_time(&mut self) -> f64 {
        self.game_time
    }
    fn frame_time(&mut self) -> f64 {
        self.frame_time
    }
    fn main_view_time(&mut self) -> f64 {
        self.main_view_time
    }
    fn main_view_dt(&mut self) -> f64 {
        self.main_view_dt
    }
    fn rng_i32(&mut self) -> i32 {
        // Standard MSVCRT LCG (`rand() & 0x7fff`).
        self.rng_state = self.rng_state.wrapping_mul(214_013).wrapping_add(2_531_011);
        ((self.rng_state >> 16) & 0x7fff) as i32
    }
    fn gravity(&self) -> Vec3 {
        Vec3::new(0.0, 0.0, -9.81)
    }
    fn restitution(&self) -> f32 {
        0.4
    }
    fn camera_matrix(&self) -> Mat3x4 {
        self.camera_mat
    }
    fn is_net_guest(&self) -> bool {
        false
    }
    fn on_fx_event(&mut self, _event: SceneFxEvent) {}
    fn on_knock_over_node(&mut self, _cmd: SceneKnockOverCmd) {}
    fn on_fatal(&mut self, msg: &str) {
        self.fatals.push(msg.to_owned());
    }
}

#[derive(Default)]
struct MockHitchBridge {
    exact_calls: usize,
    align_calls: usize,
    align_result: bool,
}

impl<H: SceneHost> HitchBridge<H> for MockHitchBridge {
    fn solve_exact_joint(&mut self, _req: &ExactJointRequest) -> ExactJointResponse {
        self.exact_calls += 1;
        ExactJointResponse::default()
    }
    fn align_and_place(
        &mut self,
        _cabs: &mut CabFleet,
        _catalog: &CarCatalog,
        _host: &mut H,
        _mat_t: Mat3x4,
        _mat_r: Mat3x4,
    ) -> bool {
        self.align_calls += 1;
        self.align_result
    }
}

fn synthetic_truck_record(wheels: i32) -> CarTypeRecord {
    let mut r = CarTypeRecord {
        type_name: "TestTruck".to_owned(),
        name_698166: "TestTruck".to_owned(),
        mass_96: 5000.0,
        inertia_412: [1.5, 2.5, 1.2],
        wheel_radius: 0.55,
        wheel_param_104: 0.35,
        wheel_count_2144: wheels,
        total_wheel_count_2148: wheels,
        gear_count: 6,
        gear_ratio: [
            0.0, -3.5, 3.2, 2.1, 1.4, 1.0, 0.78, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        final_drive: 3.7,
        max_torque: 650.0,
        torque_rpm: 40.0,
        engine_brake: 0.08,
        engine_param_200: 0.05,
        air_drag: 1.2,
        drag_param_180: 0.8,
        roll_speed_factor: 0.015,
        susp_184: 0.0,
        susp_188: 0.0,
        fuel_factor: 0.01,
        load_mass_160: 10000.0,
        hitch_z: 3.25,
        tractor_pt: [0.0, -2.5, 0.8],
        trailer_pt: [0.0, 2.5, 0.8],
        steer_param_864: 0.65,
        steer_param_868: 0.65,
        mass_scale_844: 1.0,
        ..CarTypeRecord::default()
    };
    r.gauge_params_2056[2] = 4800.0;
    let mounts_4 = [
        [-1.1_f32, 2.0, -0.3],
        [1.1, 2.0, -0.3],
        [-1.1, -2.0, -0.3],
        [1.1, -2.0, -0.3],
    ];
    let mounts_6 = [
        [-1.1_f32, 2.2, -0.3],
        [1.1, 2.2, -0.3],
        [-1.1, -1.0, -0.3],
        [1.1, -1.0, -0.3],
        [-1.1, -2.4, -0.3],
        [1.1, -2.4, -0.3],
    ];
    let mounts = if wheels == 6 {
        &mounts_6[..]
    } else {
        &mounts_4[..]
    };
    for (i, &m) in mounts.iter().enumerate() {
        r.wheel_mounts_424[i] = m;
        r.wheel_drive_flags[i] = if i >= 2 { 1 } else { 0 };
        r.wheel_steer_flags[i] = if i < 2 { 1 } else { 0 };
        r.wheel_brake_flags[i] = 1;
        r.susp_min_716[i] = 0.15;
        r.susp_travel_748[i] = 0.35;
        r.wheel_stiffness_780[i] = 45_000.0;
        r.wheel_damping_812[i] = 3_500.0;
    }
    r
}

fn synthetic_catalog(wheels: i32) -> CarCatalog {
    CarCatalog {
        types: CarTypeCatalog {
            type_groups: [1, 0, 0, 0, 0, 0, 0, 0],
            records: vec![synthetic_truck_record(wheels)],
            cache_valid: true,
        },
        ..CarCatalog::default()
    }
}

fn spawn_mat(z: f32) -> Mat3x4 {
    let mut m = Mat3x4::IDENTITY;
    m.m[11] = z;
    m
}

#[test]
fn cab_physics_globals_match_retail_bit_constants() {
    let g = CabPhysicsGlobals::default();
    assert_eq!(g.lateral_scale.to_bits(), 0x4000_0000);
    assert_eq!(g.quarter_pi.to_bits(), 0x3f49_0fdb);
    assert_eq!(g.gb67440c.to_bits(), 0x403e_b852);
    assert_eq!(g.gb674410.to_bits(), 0x3f19_999a);
    assert_eq!(g.spring_scale.to_bits(), 0x3f40_0000);
    assert_eq!(g.puncture_scale.to_bits(), 0x4000_0000);
    assert_eq!(g.damp_bump.to_bits(), 0x3f4c_cccd);
    assert_eq!(g.damp_rebound.to_bits(), 0x3f80_0000);
    assert_eq!(g.lift_scale.to_bits(), 0x3e4c_cccd);
    assert_eq!(g.ease_base.to_bits(), 0x3f00_0000);
    assert!(g.substep_enabled);
    assert_eq!(g.pd_scale.to_bits(), 0x3e4c_cccd);
    assert_eq!(g.axle_tol_scale.to_bits(), 0x3d37_02d3);
    assert_eq!(g.weather_wet, 0);
    assert!(!g.plain_step_pitch_hack);
    assert!(!g.enable_exact_joint);
    assert_eq!(g.tuning_26.len(), 28);
    assert_eq!(g.tuning_78.len(), 84);
    assert_eq!(g.tuning_26[1], 1036831949); // 0.1f
    assert_eq!(g.tuning_78[1], 1058642330); // 0.6f
}

#[test]
fn cab_lifecycle_histories_symmetry_and_fatal_guards() {
    let catalog4 = synthetic_catalog(4);
    let mut fleet = CabFleet::new();
    let mut histories = HistoryRegistry::default();
    let startup = StartupRuntime::default();
    let mut host = MockCabHost::default();

    // Spawn 4-wheel cab cleanly.
    let id1 = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        Some(MoverId::new(1, 1).unwrap()),
        &catalog4,
        &mut histories,
        &startup,
        &mut host,
    );
    assert!(host.fatals.is_empty(), "fatals: {:?}", host.fatals);
    assert_eq!(fleet.len(), 1);
    assert_eq!(histories.len(), 2);

    let cab = fleet.get(id1).expect("live cab");
    assert_eq!(cab.wheels.wheel_count_3540, 4);
    assert_ne!(cab.drivetrain.hist_force, 0);
    assert_ne!(cab.drivetrain.hist_rpm, 0);
    assert_eq!(cab.wheels.base_hubs_7848[0], cab.wheels.hubs_7356[0]);
    assert_eq!(cab.wear.triggers.len(), 4);
    for (k, tr) in cab.wear.triggers.iter().enumerate() {
        assert_eq!(tr.kind, k as i32);
        assert!(!tr.done);
        assert!(tr.next_time > tr.last_time);
    }
    // `count_type` adds the +1 hitch wheel (`Body_CountType`).
    fleet.count_type(id1, &catalog4, &mut host);
    assert_eq!(fleet.get(id1).unwrap().wheels.wheel_count_3540, 5);

    // Destroy frees both HistoryRegistry handles and rejects stale CabId.
    assert!(fleet.destroy_cab(id1, &mut histories));
    assert_eq!(fleet.len(), 0);
    assert_eq!(histories.len(), 0);
    assert!(fleet.get(id1).is_none());
    assert!(!fleet.destroy_cab(id1, &mut histories));

    // Slot reuse increments generation.
    let id2 = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog4,
        &mut histories,
        &startup,
        &mut host,
    );
    assert_eq!(id2.index(), id1.index());
    assert!(id2.generation() > id1.generation());
    assert!(fleet.get(id1).is_none());
    fleet.clear(&mut histories);
    assert!(fleet.is_empty());
    assert_eq!(histories.len(), 0);

    // Valid 6-wheel cab succeeds.
    let catalog6 = synthetic_catalog(6);
    let id6 = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog6,
        &mut histories,
        &startup,
        &mut host,
    );
    assert!(host.fatals.is_empty());
    assert_eq!(fleet.get(id6).unwrap().wheels.wheel_count_3540, 6);
    fleet.clear(&mut histories);

    // Bad 6-wheel symmetry triggers fatal.
    let mut bad6 = synthetic_catalog(6);
    bad6.types.records[0].wheel_mounts_424[3][1] = -0.5;
    let _ = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &bad6,
        &mut histories,
        &startup,
        &mut host,
    );
    assert!(
        host.fatals.iter().any(|m| m.contains("bad 6-wheel layout")),
        "expected bad 6-wheel layout fatal, got {:?}",
        host.fatals
    );
    host.fatals.clear();
    fleet.clear(&mut histories);

    // >= 8 wheels on semitrailer class (`[type_groups[4], type_groups[5])`) triggers fatal.
    let mut catalog7 = synthetic_catalog(7);
    catalog7.types.type_groups[4] = 0;
    catalog7.types.type_groups[5] = 1;
    let _ = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog7,
        &mut histories,
        &startup,
        &mut host,
    );
    assert!(
        host.fatals.iter().any(|m| m.contains("too many wheels")),
        "expected too many wheels fatal, got {:?}",
        host.fatals
    );
    host.fatals.clear();
    fleet.clear(&mut histories);

    // Null room triggers fatal.
    let _ = fleet.spawn_cab(
        HostNodeHandle::NULL,
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog4,
        &mut histories,
        &startup,
        &mut host,
    );
    assert!(
        host.fatals.iter().any(|m| m.contains("null owner room")),
        "expected null owner room fatal, got {:?}",
        host.fatals
    );
    host.fatals.clear();
    fleet.clear(&mut histories);

    // Regression test (#2): negative `car_type` must trigger fatal instead of aliasing record 0.
    let _ = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        -1,
        Mat3x4::IDENTITY,
        None,
        &catalog4,
        &mut histories,
        &startup,
        &mut host,
    );
    assert!(
        host.fatals
            .iter()
            .any(|m| m.contains("invalid car_type -1")),
        "expected invalid car_type -1 fatal, got {:?}",
        host.fatals
    );
    host.fatals.clear();
    fleet.clear(&mut histories);

    // Regression test (#1): `spawn_cab` and `reset_engine` must preserve `grip_ease_10024` (0.6 / custom)
    // and write `1.0` to `f10028` (`Engine_Reset` offset +44 = cab + 10028).
    let id_ge = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog4,
        &mut histories,
        &startup,
        &mut host,
    );
    assert_eq!(fleet.get(id_ge).unwrap().engine.grip_ease_10024, 0.6);
    assert_eq!(fleet.get(id_ge).unwrap().engine.f10028, 1.0);
    fleet.get_mut(id_ge).unwrap().engine.grip_ease_10024 = 0.35;
    fleet.get_mut(id_ge).unwrap().engine.f10028 = 0.25;
    fleet.reset_engine(id_ge, &mut host);
    assert_eq!(fleet.get(id_ge).unwrap().engine.grip_ease_10024, 0.35);
    assert_eq!(fleet.get(id_ge).unwrap().engine.f10028, 1.0);
    fleet.clear(&mut histories);
}

#[test]
fn cab_spawns_from_patched_retail_vehicle_tech_if_present() {
    let tech_path = std::path::Path::new(r"..\game\vehicle.tech");
    if !tech_path.exists() {
        return;
    }
    let bytes = std::fs::read(tech_path).expect("read vehicle.tech");
    let mut catalog = CarCatalog {
        types: CarTypeCatalog::parse_vehicle_tech(&bytes).expect("parse vehicle.tech"),
        ..CarCatalog::default()
    };
    assert!(catalog.types.active_count() > 0);
    // Retail `vehicle.tech` leaves `wheel_count_2144 == 0` until B3D init.
    let rec = &mut catalog.types.records[0];
    if rec.wheel_count_2144 == 0 {
        rec.wheel_count_2144 = 4;
        rec.wheel_mounts_424[0] = [-1.0, 2.0, -0.3];
        rec.wheel_mounts_424[1] = [1.0, 2.0, -0.3];
        rec.wheel_mounts_424[2] = [-1.0, -2.0, -0.3];
        rec.wheel_mounts_424[3] = [1.0, -2.0, -0.3];
    }
    let mut fleet = CabFleet::new();
    let mut histories = HistoryRegistry::default();
    let startup = StartupRuntime::default();
    let mut host = MockCabHost::default();
    let id = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.5),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
    );
    assert!(host.fatals.is_empty(), "fatals: {:?}", host.fatals);
    assert_eq!(fleet.get(id).unwrap().wheels.wheel_count_3540, 4);
    assert!(fleet.destroy_cab(id, &mut histories));
    assert_eq!(histories.len(), 0);
}

#[test]
fn drivetrain_wear_damage_and_main_view_clock_parity() {
    let catalog = synthetic_catalog(4);
    let mut fleet = CabFleet::new();
    let mut histories = HistoryRegistry::default();
    let startup = StartupRuntime::default();
    let mut host = MockCabHost::default();
    let id = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
    );

    // Drivetrain queries & brake_flag_7208 parity in engine_brake_torque.
    assert!(fleet.top_speed(id, 2, &catalog) > 0.0);
    assert!(fleet.best_gear_now(id, &catalog) > 0.0);
    assert!(fleet.wheel_force_in(id, 400.0, 2, &catalog) > 0.0);
    assert!(fleet.torque_at(id, 40.0) > 0.0);
    assert!(fleet.drive_force(id) >= 0.0);
    {
        let cab = fleet.get_mut(id).unwrap();
        cab.drivetrain.gear_7196 = 2;
        cab.drivetrain.brake_flag_7208 = 0;
    }
    let brk_off = fleet.engine_brake_torque(id, 20.0);
    fleet.get_mut(id).unwrap().drivetrain.brake_flag_7208 = 1;
    let brk_on = fleet.engine_brake_torque(id, 20.0);
    assert_ne!(brk_off.to_bits(), brk_on.to_bits());

    // Start engine & drive step record history using `main_view_time` (200.0), NOT `game_time` (100.0).
    fleet.start_engine(id, &mut histories, &mut host);
    let hist_rpm = fleet.get(id).unwrap().drivetrain.hist_rpm;
    host.main_view_time += 0.05;
    fleet.update_tach(id, 42.0, &mut histories, &mut host);
    // Sample is present in the window around `main_view_time` (~200.05), absent around `game_time` (100.0).
    assert!(
        histories.filter_value(hist_rpm, host.main_view_time) > 1.0,
        "expected hist_rpm recorded at main_view_time"
    );
    assert_eq!(
        histories.filter_value(hist_rpm, host.game_time),
        0.0,
        "hist_rpm must not be recorded on game_time clock"
    );
    host.main_view_time += 0.05;
    fleet.engine_set_keys(id, true, false);
    fleet.car_drive_step(id, &catalog, &mut histories, &startup, &mut host);
    assert!(host.fatals.is_empty());

    // 27-slot wear settings & backup-preserving check_damage (idempotent across repeated calls).
    let orig_rad0 = fleet.get(id).unwrap().wheels.wheel_radii_7028[0];
    let orig_bak_rad0 = fleet.get(id).unwrap().wheels.base_wheel_radii_7520[0];
    let orig_bak_shift0 = fleet.get(id).unwrap().drivetrain.base_shift_times_7708[0];
    assert_eq!(orig_rad0, orig_bak_rad0);
    fleet.set_setting(id, 0, 1.0);
    fleet.set_setting(id, 1, 1.0); // gearbox wear (max_level=2 -> 5x shift time, gear_max - 3)
    fleet.set_setting(id, 3, 1.0); // wheel 0 tire wear (max_level=3 -> flat radius 0.35)
    fleet.set_setting(id, 11, 1.0); // wheel 0 brake/wobble ramp
    let snap = fleet.get_settings(id);
    assert_eq!(snap[0], 1.0);
    assert_eq!(snap[3], 1.0);
    assert_eq!(snap[11], 1.0);
    assert!(fleet.min_wear_factor(id) <= 1.0);
    let settings35 = fleet.read_settings_35(id);
    assert_eq!(settings35.len(), 35);
    fleet.check_damage(id, &startup, &mut host);
    let after_rad0 = fleet.get(id).unwrap().wheels.wheel_radii_7028[0];
    let after_shift0 = fleet.get(id).unwrap().drivetrain.shift_times_7216[0];
    assert!(
        after_rad0 < orig_rad0,
        "wheel 0 wear should shrink active wheel radius from backup ({after_rad0} vs {orig_rad0})"
    );
    assert!(
        after_shift0 > orig_bak_shift0,
        "gearbox wear should scale shift_times_7216 from backup ({after_shift0} vs {orig_bak_shift0})"
    );
    assert_eq!(
        fleet.get(id).unwrap().wheels.base_wheel_radii_7520[0],
        orig_bak_rad0,
        "base_wheel_radii_7520 must remain untouched"
    );
    assert_eq!(
        fleet.get(id).unwrap().drivetrain.base_shift_times_7708[0],
        orig_bak_shift0,
        "base_shift_times_7708 must remain untouched"
    );
    // Repeated call at unchanged wear must be idempotent (recomputes from backups, not compounding).
    fleet.check_damage(id, &startup, &mut host);
    assert_eq!(
        fleet.get(id).unwrap().wheels.wheel_radii_7028[0].to_bits(),
        after_rad0.to_bits()
    );
    assert_eq!(
        fleet.get(id).unwrap().drivetrain.shift_times_7216[0].to_bits(),
        after_shift0.to_bits()
    );
    assert!(fleet.car_axle_flat(id, 0) >= 0);

    // `cab_hit` updates hit flag / wear cleanly.
    fleet.cab_hit(
        id,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        0.5,
        &catalog,
        &mut host,
    );
    let reset35 = CabFleet::reset_settings_35();
    assert_eq!(reset35[0], 0.0);
    let cleared = CabFleet::clear_settings();
    fleet.set_settings(id, &cleared);
    assert_eq!(fleet.get_settings(id)[0], 0.0);
}

#[test]
fn ground_surface_patch_debounce_ray_and_slide_parity() {
    let catalog = synthetic_catalog(4);
    let mut fleet = CabFleet::new();
    let mut histories = HistoryRegistry::default();
    let startup = StartupRuntime::default();
    let mut host = MockCabHost::default();
    let id = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
    );

    // 1. `wheel_surface` zeros outputs even when `material.is_none()`.
    {
        let cab = fleet.get_mut(id).unwrap();
        cab.wheels.drag_scalar_3816[0] = 99.0;
        cab.wheels.slip_mark_13520[0] = 7;
    }
    let no_mat_hit = SceneQueryHit {
        raw_flags: 1,
        material: None,
        ..SceneQueryHit::default()
    };
    let _ = fleet.wheel_surface(id, &no_mat_hit, 0, &startup, &mut host);
    assert_eq!(fleet.get(id).unwrap().wheels.drag_scalar_3816[0], 0.0);
    assert_eq!(fleet.get(id).unwrap().wheels.slip_mark_13520[0], 0);

    // 2. Patch quad override forces `kind = 13` while keeping `mat1` table lookup.
    {
        let cab = fleet.get_mut(id).unwrap();
        cab.wheels.prev_wheels[0].touching = 1;
        cab.wheels.prev_wheels[0].point = Vec3::new(-3.0, 0.0, 0.0);
        cab.engine.patch_count_10704 = 1;
        cab.engine.patch_quads_10496[0] = [
            Vec3::new(-2.0, -2.0, 0.0),
            Vec3::new(2.0, -2.0, 0.0),
            Vec3::new(2.0, 2.0, 0.0),
            Vec3::new(-2.0, 2.0, 0.0),
        ];
    }
    let asphalt_hit = SceneQueryHit {
        raw_flags: 1,
        point: Vec3::new(3.0, 0.0, 0.0),
        normal: Vec3::new(0.0, 0.0, 1.0),
        material: Some(SurfaceMaterial {
            kind0: 1,
            kind1: 1,
            param_count: 1,
            params_bits: [0.5_f32.to_bits(), 0, 0, 0],
        }),
        ..SceneQueryHit::default()
    };
    let surf_kind = fleet.wheel_surface(id, &asphalt_hit, 0, &startup, &mut host);
    assert_eq!(surf_kind, 13);

    // 3. `wheel_find_ground` tests two-frame touch debounce AND fallback from `WheelGroundParts2` miss to `WheelGroundParts1` (`kind0=1, kind1=12`).
    {
        let cab = fleet.get_mut(id).unwrap();
        cab.engine.parts_query_9992 = 1;
        cab.wheels.wheels[0].touching = 0;
        cab.wheels.wheels[0].flags26 = 0;
    }
    host.parts1_returns_kind12 = true;
    host.queries.clear();
    let first_res = fleet.wheel_find_ground(
        id,
        true,
        Vec3::new(-1.1, 2.0, 0.7),
        HostNodeHandle(10),
        0,
        &catalog,
        &startup,
        &mut host,
    );
    assert_eq!(first_res, 0);
    assert_eq!(fleet.get(id).unwrap().wheels.wheels[0].flags26, 1);
    let second_res = fleet.wheel_find_ground(
        id,
        true,
        Vec3::new(-1.1, 2.0, 0.7),
        HostNodeHandle(10),
        0,
        &catalog,
        &startup,
        &mut host,
    );
    assert_ne!(second_res, 0);
    assert!(
        host.queries
            .iter()
            .any(|(k, _, _)| *k == SceneQueryKind::WheelGroundParts2)
    );
    assert!(
        host.queries
            .iter()
            .any(|(k, _, _)| *k == SceneQueryKind::WheelGroundParts1)
    );
    let fallback_mat = fleet.get(id).unwrap().wheels.wheels[0]
        .query
        .material
        .expect("synthesized parts1 material");
    assert_eq!(fallback_mat.kind0, 1);
    assert_eq!(fallback_mat.kind1, 12);
    host.parts1_returns_kind12 = false;
    fleet.get_mut(id).unwrap().engine.parts_query_9992 = 0;

    // 4. `vehicle_ray_test` returns resolved room on `raw_flags & 2`, and sets `room_replaced_15444` when room becomes null.
    host.ground_hits = false;
    host.ground_raw_flags = 2;
    host.ground_room = HostNodeHandle(42);
    let mut target = Vec3::new(0.0, 0.0, 1.0);
    let (clear, resolved) = fleet.vehicle_ray_test(id, &mut target, &mut host);
    assert!(clear);
    assert_eq!(resolved, HostNodeHandle(42));
    host.ground_room = HostNodeHandle::NULL;
    let mut target2 = Vec3::new(0.0, 0.0, 1.0);
    let _ = fleet.vehicle_ray_test(id, &mut target2, &mut host);
    assert_eq!(fleet.get(id).unwrap().snap.room_replaced_15444, 1);

    // 5. `body_slide_move` updates `room244` when `raw_flags & 2` on miss.
    host.slide_miss_room = Some(HostNodeHandle(99));
    host.slide_miss_raw_flags = 2;
    let _ = fleet.body_slide_move(id, &mut host);
    assert_eq!(fleet.get(id).unwrap().pose.room244, HostNodeHandle(99));

    // 6. `body_in_water` & `wheel_roll_drag` water surface height (`params_bits[2]` when `param_count > 2` vs `<= 2`).
    let water_mat_deep = SurfaceMaterial {
        kind0: 1,
        kind1: 7,
        param_count: 3,
        params_bits: [0, 0, 2.5_f32.to_bits(), 0],
    };
    let water_hit_deep = SceneQueryHit {
        raw_flags: 1,
        point: Vec3::new(0.0, 0.0, 0.0),
        normal: Vec3::new(0.0, 0.0, 1.0),
        material: Some(water_mat_deep),
        ..SceneQueryHit::default()
    };
    let water_mat_short = SurfaceMaterial {
        kind0: 1,
        kind1: 7,
        param_count: 2,
        params_bits: [0, 0, 2.5_f32.to_bits(), 0],
    };
    let water_hit_short = SceneQueryHit {
        material: Some(water_mat_short),
        ..water_hit_deep
    };
    {
        let cab = fleet.get_mut(id).unwrap();
        cab.wheels.wheels[0].touching = 1;
        cab.wheels.wheels[0].query = water_hit_deep;
        cab.wheels.speed_6500[0] = 10.0;
        cab.wheels.slope_speed_6532[0] = 10.0;
        cab.wheels.contact_dir_6404[0] = Vec3::new(0.0, 1.0, 0.0);
        cab.wheels.surface_grip_9840[0] = 0.6;
        cab.wheels.normal_load_3360[0] = 12_000.0;
        cab.wheels.rough_load_9872[0] = 0.2;
        cab.snap.water_drag_coeff_13492 = 0.5;
        cab.pose.mat16.m[11] = -0.5;
    }
    fleet.body_in_water(id);
    assert_eq!(fleet.get(id).unwrap().snap.in_water_15436, 1);
    fleet.get_mut(id).unwrap().pose.mat16.m[11] = 1.0;
    fleet.wheel_roll_drag(id, &water_hit_deep, 0, 7, &mut host);
    let drag_deep = fleet.get(id).unwrap().wheels.drag_scalar_3816[0];
    assert!(
        drag_deep < 0.0,
        "expected negative water drag, got {drag_deep}"
    );
    fleet.get_mut(id).unwrap().wheels.drag_scalar_3816[0] = 0.0;
    fleet.wheel_roll_drag(id, &water_hit_short, 0, 7, &mut host);
    let drag_short = fleet.get(id).unwrap().wheels.drag_scalar_3816[0];
    assert_ne!(
        drag_deep.to_bits(),
        drag_short.to_bits(),
        "param_count <= 2 must not read water height from params_bits[2]"
    );

    // 7. `wheel_find_ground` no-hit `line_project` fallback (`it > 3`) preserves contact on first miss.
    {
        let cab = fleet.get_mut(id).unwrap();
        cab.snap.room_replaced_15444 = 0;
        cab.wheels.wheels[0].touching = 1;
        cab.wheels.wheels[0].flags26 = 0;
        cab.wheels.wheels[0].point = Vec3::new(-1.1, 2.0, 0.1);
        cab.wheels.wheels[0].normal = Vec3::new(0.0, 0.0, 1.0);
    }
    host.ground_hits = false;
    host.ground_raw_flags = 0;
    let miss_res = fleet.wheel_find_ground(
        id,
        true,
        Vec3::new(-1.1, 2.0, 0.5),
        HostNodeHandle(10),
        0,
        &catalog,
        &startup,
        &mut host,
    );
    assert_eq!(miss_res, 1, "expected line_project fallback on first miss");
    assert_eq!(fleet.get(id).unwrap().wheels.wheels[0].flags26, 1);
    assert_eq!(fleet.get(id).unwrap().wheels.wheels[0].touching, 1);
}

#[test]
fn stepping_plain_substep_pedal_triggers_and_upright() {
    let catalog = synthetic_catalog(4);
    let mut fleet = CabFleet::new();
    let mut histories = HistoryRegistry::default();
    let startup = StartupRuntime::default();
    let mut host = MockCabHost::default();
    let id = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
    );

    // Plain mode (`mode <= 1` or `substep_enabled == 0`).
    fleet.set_mode(id, 1);
    {
        let cab = fleet.get_mut(id).unwrap();
        cab.engine.gear_req_10054 = 3;
        cab.snap.gravel_hit_15448 = 1;
        cab.snap.puncture_flag_15492 = 1;
    }
    fleet.engine_set_keys(id, true, false);
    fleet.pedal_step(id, &catalog, &mut histories, &startup, &mut host);
    // Post-clearing zeroes one-shot request/event flags in pedal_step.
    assert_eq!(fleet.get(id).unwrap().engine.gear_req_10054, 0);
    assert_eq!(fleet.get(id).unwrap().snap.gravel_hit_15448, 0);
    assert_eq!(fleet.get(id).unwrap().snap.puncture_flag_15492, 0);
    let plain_res = fleet.state_step(id, &catalog, &mut histories, &startup, &mut host);
    assert_eq!(plain_res, 0);
    assert!(host.fatals.is_empty());

    // Full substep cycle (`mode = 2`, `substep_enabled = 1`).
    fleet.set_mode(id, 2);
    fleet.get_mut(id).unwrap().pose.pivot_6652.z = 5.0;
    let mut saw_neg1 = false;
    let mut finished = false;
    for _ in 0..32 {
        let st = fleet.state_step(id, &catalog, &mut histories, &startup, &mut host);
        if st == -1 {
            saw_neg1 = true;
        }
        if saw_neg1 && st == 0 {
            finished = true;
            break;
        }
    }
    assert!(
        saw_neg1 && finished,
        "expected full substep cycle to complete"
    );
    assert_eq!(fleet.get(id).unwrap().pose.pivot_6652.z, 0.0);
    assert!(host.fatals.is_empty());

    // Forward `0..4` noise trigger order.
    host.game_time = 2000.0;
    fleet.step_noise_triggers(id, &mut host);
    for tr in &fleet.get(id).unwrap().wear.triggers {
        assert!(tr.next_time > 2000.0);
    }

    // Tipped-over detection (`is_tipped` -> `check_upright` -> `set_upright`).
    {
        let cab = fleet.get_mut(id).unwrap();
        cab.pose.mat16.m[8] = -1.0; // upside down Z axis
        cab.snap.tipped_13124 = 1;
    }
    assert!(fleet.is_tipped(id));
    assert!(!fleet.check_upright(id));
    assert_eq!(fleet.set_upright(id, &catalog, &startup, &mut host), 0);
    assert!(!fleet.is_tipped(id));
    assert_eq!(fleet.get(id).unwrap().snap.tipped_13124, 0);

    // `update_hitch` (`keep=0` vs `keep=1`).
    fleet.update_hitch(id, &catalog, 0);
    fleet.update_hitch(id, &catalog, 1);
}

#[test]
fn hitch_saddle_load_solve_and_towed_sync_parity() {
    let catalog = synthetic_catalog(4);
    let mut fleet = CabFleet::new();
    let mut histories = HistoryRegistry::default();
    let startup = StartupRuntime::default();
    let mut host = MockCabHost::default();

    let tractor = fleet.spawn_cab(
        HostNodeHandle(10),
        spawn_mat(1.0),
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
    );
    let mut trailer_mat = spawn_mat(1.0);
    trailer_mat.m[10] = -6.0;
    let trailer = fleet.spawn_cab(
        HostNodeHandle(10),
        trailer_mat,
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
    );

    // `trailer_saddle_load` on 3-wheel, 5-wheel, and invalid wheel count.
    {
        let tc = fleet.get_mut(trailer).unwrap();
        tc.wheels.hubs_7356[0].y = -2.0;
        tc.wheels.hubs_7356[2].y = -3.0;
        tc.wheels.hubs_7356[4].y = 2.5;
        tc.wheels.wheel_count_3540 = 3;
    }
    let load3 = fleet.trailer_saddle_load(trailer, Vec3::new(0.0, 1.0, 0.0), &catalog, &mut host);
    assert!(load3.is_finite() && load3 > 0.0);
    fleet.get_mut(trailer).unwrap().wheels.wheel_count_3540 = 5;
    let load5 = fleet.trailer_saddle_load(trailer, Vec3::new(0.0, 1.0, 0.0), &catalog, &mut host);
    assert!(load5.is_finite() && load5 > 0.0);
    fleet.get_mut(trailer).unwrap().wheels.wheel_count_3540 = 4;
    let _ = fleet.trailer_saddle_load(trailer, Vec3::new(0.0, 1.0, 0.0), &catalog, &mut host);
    assert!(host.fatals.iter().any(|m| m.contains("Trailer_SaddleLoad")));
    host.fatals.clear();
    // Restore valid 5-wheel trailer layout for `solve_hitch`.
    fleet.get_mut(trailer).unwrap().wheels.wheel_count_3540 = 5;

    // Self-hitch rejection (`tractor == trailer`).
    let pair = HitchPairParams {
        tractor_body_mat: spawn_mat(1.0),
        trailer_body_mat: trailer_mat,
        tractor_mass: 5000.0,
        trailer_mass: 8000.0,
        tractor_inertia: Vec3::new(1.5, 2.5, 1.2),
        trailer_inertia: Vec3::new(2.0, 3.5, 1.5),
    };
    let mut hitch_state = 0_i64;
    let mut bridge = MockHitchBridge {
        align_result: true,
        ..MockHitchBridge::default()
    };
    assert!(!fleet.solve_hitch(
        tractor,
        tractor,
        &pair,
        &mut hitch_state,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
        &mut bridge,
    ));

    // Valid tractor + trailer solve exercises `FleetHitchHost` and `HitchBridge`.
    fleet.set_mode(tractor, 2);
    fleet.set_mode(trailer, 2);
    let solved = fleet.solve_hitch(
        tractor,
        trailer,
        &pair,
        &mut hitch_state,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
        &mut bridge,
    );
    assert!(host.fatals.is_empty(), "fatals: {:?}", host.fatals);
    assert!(
        solved || bridge.align_calls > 0 || hitch_state != 0,
        "expected solve_hitch to advance hitch state or invoke align_and_place"
    );

    // `copy_to_towed` bit-exact `f9996`/`f10000` & `hitch_nonzero` zeroing (`ctrl16` + `gear22`).
    {
        let tc = fleet.get_mut(tractor).unwrap();
        tc.engine.manual_throttle_9996 = 0.42;
        tc.engine.pedal_brake_10000 = 0.75;
        tc.engine.manual_gas_10004 = 1;
        tc.engine.brake_key_10006 = 1;
    }
    let out_zero = fleet
        .copy_to_towed(tractor, trailer, false, 11, 22)
        .expect("both live");
    assert_eq!(out_zero.sync_20860, 11);
    assert_eq!(out_zero.sync_20916, 22);
    assert_eq!(
        fleet
            .get(trailer)
            .unwrap()
            .engine
            .manual_throttle_9996
            .to_bits(),
        0.42_f32.to_bits()
    );
    assert_eq!(
        fleet
            .get(trailer)
            .unwrap()
            .engine
            .pedal_brake_10000
            .to_bits(),
        0.75_f32.to_bits()
    );
    assert_eq!(fleet.get(trailer).unwrap().engine.brake_key_10006, 1);
    let _ = fleet
        .copy_to_towed(tractor, trailer, true, 11, 22)
        .expect("both live");
    assert_eq!(
        fleet
            .get(trailer)
            .unwrap()
            .engine
            .manual_throttle_9996
            .to_bits(),
        0.42_f32.to_bits()
    );
    assert_eq!(
        fleet
            .get(trailer)
            .unwrap()
            .engine
            .pedal_brake_10000
            .to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(fleet.get(trailer).unwrap().engine.brake_key_10006, 0);

    // Attach & unhitch lifecycle helpers.
    fleet.attach_cab_pre(tractor, Vec3::new(0.0, -2.5, 0.8));
    assert_eq!(fleet.get(tractor).unwrap().engine.towed_flag_10096, 1);
    fleet.attach_cab_post(trailer);
    assert_eq!(fleet.get(trailer).unwrap().engine.brake_key_10006, 0);
    fleet.unhitch_tractor_cab(tractor, &catalog, &mut host);
    fleet.unhitch_trailer_cab(trailer, &catalog, &mut host);
    assert_eq!(fleet.get(tractor).unwrap().engine.towed_flag_10096, 0);
    assert_eq!(fleet.get(trailer).unwrap().engine.brake_key_10006, 1);
}

#[test]
fn cab_ai_driver_defaults_and_init_match_retail_constructor() {
    let catalog = synthetic_catalog(4);
    let mut histories = HistoryRegistry::default();
    let startup = StartupRuntime::default();
    let mut host = MockCabHost::default();
    let mut fleet = CabFleet::new();

    let cab_id = fleet.spawn_cab(
        HostNodeHandle(1),
        Mat3x4::IDENTITY,
        0,
        Mat3x4::IDENTITY,
        None,
        &catalog,
        &mut histories,
        &startup,
        &mut host,
    );

    let initial = &fleet.get(cab_id).unwrap().ai_driver;
    assert_eq!(initial.lane_step_16552.to_bits(), 0x400c_0000_0000_0000);
    assert_eq!(initial.room_left_16560, -1.0);
    assert_eq!(initial.swing_steps_16480, 10);
    assert_eq!(initial.i16512, -1);
    assert_eq!(initial.i16516, -1);

    // Mutate state, then initialize via Effect4d2790_Construct parity helper.
    {
        let cab = fleet.get_mut(cab_id).unwrap();
        cab.ai_driver.stuck_flag_16428 = 1;
        cab.ai_driver.flags_16496 = 0xff;
        cab.ai_driver.room_left_16560 = 42.0;
        cab.engine.auto_pedal_9988 = 0;
        cab.engine.cruise_9990 = 0;
    }
    host.rng_state = 10; // next rng_i32() returns 11 -> 11 % 4 = 3
    fleet.init_ai_driver_defaults(cab_id, true, &mut host);

    let cab = fleet.get(cab_id).unwrap();
    assert_eq!(cab.engine.full_sim_10088, 0);
    assert_eq!(cab.engine.auto_pedal_9988, 1);
    assert_eq!(cab.engine.cruise_9990, 1);
    assert_eq!(cab.ai_driver.max_lane_16508, 3);
    assert_eq!(cab.ai_driver.lane_slot_16476, 6);
    assert_eq!(cab.ai_driver.stuck_flag_16428, 0);
    assert_eq!(cab.ai_driver.flags_16496, 0);
    assert_eq!(cab.ai_driver.lane_step_16552, 3.5);
    assert_eq!(cab.ai_driver.room_left_16560, -1.0);
    assert_eq!(cab.ai_driver.swing_steps_16480, 10);
    assert_eq!(cab.ai_driver.i16512, -1);
    assert_eq!(cab.ai_driver.i16516, -1);
}
