use std::collections::BTreeMap;

use openkor_ai::host::{AiDiagnostic, AiHost, FinishEventInfo};
use openkor_ai::ids::VehicleId;
use openkor_ai::saveload::{GiltChunk, ServiceSlotWire, WaypointWire};
use openkor_ai::world::AiWorld;
use openkor_ai::world::types::{
    Ambush, AmbushKind, DriverVehicle, Merchandise, ModuleRecord, OrderTemplateNode, Player,
    PlayerRef, Present, VehicleDescr,
};
use openkor_math::DVec3;
use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom};

use super::driver_fsm::AS_SMOOTH_BASE;
use super::law_cop::COP_BULLET_POWER;
use super::*;
use crate::catalog::CarTypeRecord;
use crate::fleet::SpawnMoverParams;
use crate::host::{SceneFxEvent, SceneKnockOverCmd, SceneQueryHit};
use crate::truck_world::TruckWorld;

struct DummyAiHost;

impl AiHost for DummyAiHost {
    fn game_time(&self) -> f64 {
        100.0
    }
    fn time_of_day_hours(&self) -> f64 {
        12.0
    }
    fn weather_wave(&self, _phase: f64) -> f64 {
        0.0
    }
    fn road_level(&self) -> i32 {
        1
    }
    fn update_switch(&mut self, _module: &str, _switch: &str, _state: i32) {}
    fn show_screen_message(&mut self, _message: &str) {}
    fn show_event_banner(&mut self, _event_id: i32, _value: f64, _message: &str) {}
    fn vehicle_exists(&self, _vehicle: VehicleId) -> bool {
        true
    }
    fn vehicle_load_resource(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) {}
    fn vehicle_release(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) {}
    fn vehicle_value(&self, _vehicle: VehicleId) -> f64 {
        10000.0
    }
    fn vehicle_target_speed(&mut self, _world: &mut AiWorld, _vehicle: VehicleId) -> f64 {
        25.0
    }
    fn on_present_changed(&mut self, _world: &mut AiWorld, _present_id: u32, _added: bool) {}
    fn on_ai_event(
        &mut self,
        _world: &mut AiWorld,
        _player: PlayerId,
        _kind: i32,
        _arg: i64,
    ) -> i32 {
        0
    }
    fn on_diagnostic(&mut self, _diag: AiDiagnostic) {}
    fn car_type_index_by_name(&self, _name: &str) -> Option<usize> {
        Some(0)
    }
    fn car_model_index_by_name(&self, _name: &str) -> Option<usize> {
        Some(0)
    }
    fn car_type_costs(&self, _tech_index: usize) -> Option<(f64, f64)> {
        Some((10000.0, 5000.0))
    }
    fn car_type_fuel_factor(&self, _tech_index: usize) -> f32 {
        1.0
    }
    fn vehicle_flag_4012(&self, _vehicle: VehicleId) -> bool {
        false
    }
    fn vehicle_time_over(&self, _vehicle: Option<VehicleId>) -> bool {
        false
    }
    fn fallback_camera_player(&self) -> Option<PlayerId> {
        None
    }
    fn on_loading_step(&mut self) {}
    fn on_hud_message(&mut self, _message: &str) {}
    fn on_apply_cargo(&mut self, _world: &mut AiWorld) {}
    fn on_road_discovered(&mut self, _kind: i32, _edge_id: i32) {}
    fn on_service_sound(&mut self, _sound_id: u32) {}
    fn on_ambush_light(&mut self, _is_police: bool, _light_id: u32, _state: i32) {}
    fn way_point_count(&self) -> usize {
        0
    }
    fn way_point(&self, _index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
        None
    }
    fn on_net_send(&mut self, _msg_id: u32, _payload: &[u8]) {}
    fn net_poll_peers(&mut self) -> (u32, Vec<u32>) {
        (0, Vec::new())
    }
    fn on_player_finish_event(
        &mut self,
        _world: &mut AiWorld,
        _player: PlayerId,
        _info: Option<&FinishEventInfo>,
    ) {
    }
}

struct MockDriverHost {
    vehicles: BTreeMap<AiVehicleId, AiVehicleInfo>,
    active_order: Vec<AiVehicleId>,
    player_vehicle: Option<AiVehicleId>,
    healths: BTreeMap<AiVehicleId, f64>,
    working_orders: BTreeMap<AiVehicleId, f64>,
    pending_hits: BTreeMap<AiVehicleId, AiHitInfo>,
    pending_event29: BTreeMap<AiVehicleId, (bool, i32, i32, f32)>,
    sharp_spheres: Vec<Vec3>,
    ray_hits: Vec<Option<SceneQueryHit>>,
    ray_cursor: usize,
    room_along: Option<String>,
    tsc_ms: f64,
    timer_val: f64,
    frame_dt_val: f64,
    main_view_dt_val: f64,
    root_node_override: Option<HostNodeHandle>,
    rng_val: i32,
    radio_cmds: Vec<i32>,
    bullets: Vec<(Vec3, Vec3, f32)>,
    in_modes: Vec<(AiVehicleId, i32)>,
    stepped_bodies: Vec<AiVehicleId>,
    bump_sounds: Vec<(AiVehicleId, Vec3)>,
    fatals: Vec<String>,
    lights: Vec<(AiVehicleId, HostNodeHandle, Vec3)>,
}

impl MockDriverHost {
    fn new() -> Self {
        Self {
            vehicles: BTreeMap::new(),
            active_order: Vec::new(),
            player_vehicle: None,
            healths: BTreeMap::new(),
            working_orders: BTreeMap::new(),
            pending_hits: BTreeMap::new(),
            pending_event29: BTreeMap::new(),
            sharp_spheres: Vec::new(),
            ray_hits: Vec::new(),
            ray_cursor: 0,
            room_along: None,
            tsc_ms: 1000.0,
            timer_val: 50.0,
            frame_dt_val: 0.01,
            main_view_dt_val: 0.05,
            root_node_override: None,
            rng_val: 50,
            radio_cmds: Vec::new(),
            bullets: Vec::new(),
            in_modes: Vec::new(),
            stepped_bodies: Vec::new(),
            bump_sounds: Vec::new(),
            fatals: Vec::new(),
            lights: Vec::new(),
        }
    }

    fn insert_vehicle(&mut self, info: AiVehicleInfo) {
        self.vehicles.insert(info.id, info);
        self.active_order.push(info.id);
    }
}

impl SceneHost for MockDriverHost {
    fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.root_node_override.unwrap_or(node)
    }
    fn node_parent(&mut self, _node: HostNodeHandle) -> HostNodeHandle {
        HostNodeHandle::NULL
    }
    fn node_name(&mut self, _node: HostNodeHandle) -> Option<String> {
        Some("r_main".to_owned())
    }
    fn query_room_transition(
        &mut self,
        room: HostNodeHandle,
        _from: Vec3,
        _to: Vec3,
    ) -> Option<HostNodeHandle> {
        Some(room)
    }
    fn lookup_room_with_flag(
        &mut self,
        room: HostNodeHandle,
        _from: Vec3,
        _to: Vec3,
    ) -> (Option<HostNodeHandle>, bool) {
        (Some(room), false)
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
        _kind: SceneQueryKind,
        _skip: Option<MoverId>,
        _room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        _radius: f32,
    ) -> Option<SceneQueryHit> {
        let idx = self.ray_cursor;
        self.ray_cursor += 1;
        let mut hit = self.ray_hits.get(idx).copied().flatten()?;
        hit.start_pos = from;
        hit.dir = to;
        Some(hit)
    }
    fn game_time(&mut self) -> f64 {
        100.0
    }
    fn frame_time(&mut self) -> f64 {
        self.frame_dt_val
    }
    fn main_view_time(&mut self) -> f64 {
        100.0
    }
    fn main_view_dt(&mut self) -> f64 {
        self.main_view_dt_val
    }
    fn rng_i32(&mut self) -> i32 {
        self.rng_val
    }
    fn gravity(&self) -> Vec3 {
        Vec3::new(0.0, 0.0, -9.8)
    }
    fn restitution(&self) -> f32 {
        0.3
    }
    fn camera_matrix(&self) -> Mat3x4 {
        Mat3x4::IDENTITY
    }
    fn is_net_guest(&self) -> bool {
        false
    }
    fn on_fx_event(&mut self, _event: SceneFxEvent) {}
    fn on_knock_over_node(&mut self, _cmd: SceneKnockOverCmd) {}
    fn on_fatal(&mut self, msg: &str) {
        self.fatals.push(msg.to_string());
    }
}

impl AiDriverHost for MockDriverHost {
    fn player_vehicle_id(&self, _core: &TruckCore) -> Option<AiVehicleId> {
        self.player_vehicle
    }
    fn vehicle_by_resource_id(&self, _core: &TruckCore, resource_id: i32) -> Option<AiVehicleId> {
        self.vehicles
            .values()
            .find(|v| v.resource_id == resource_id)
            .map(|v| v.id)
    }
    fn vehicle_info(&self, _core: &TruckCore, vehicle: AiVehicleId) -> Option<AiVehicleInfo> {
        self.vehicles.get(&vehicle).copied()
    }
    fn iter_active_vehicles(&self, _core: &TruckCore) -> Vec<AiVehicleId> {
        self.active_order.iter().rev().copied().collect()
    }
    fn update_vehicle_sync(
        &mut self,
        _core: &mut TruckCore,
        vehicle: AiVehicleId,
        sync: AiVehicleSync,
    ) {
        if let Some(v) = self.vehicles.get_mut(&vehicle) {
            v.sync = sync;
        }
    }
    fn vehicle_health(&self, _core: &TruckCore, vehicle: AiVehicleId) -> f64 {
        self.healths.get(&vehicle).copied().unwrap_or(1.0)
    }
    fn vehicle_working_order(&self, _core: &TruckCore, vehicle: AiVehicleId) -> f64 {
        self.working_orders.get(&vehicle).copied().unwrap_or(1.0)
    }
    fn vehicle_take_hit(
        &mut self,
        _core: &mut TruckCore,
        vehicle: AiVehicleId,
    ) -> Option<AiHitInfo> {
        self.pending_hits.remove(&vehicle)
    }
    fn vehicle_consume_event29(
        &mut self,
        _core: &mut TruckCore,
        vehicle: AiVehicleId,
    ) -> Option<f32> {
        let (blocked, i0, i4, v) = self.pending_event29.get(&vehicle).copied()?;
        if !blocked && i0 == 29 {
            self.pending_event29.remove(&vehicle);
            if v > 0.0 && i4 == 0 {
                return Some(v);
            }
        }
        None
    }
    fn query_sharp_spheres(
        &mut self,
        _room: HostNodeHandle,
        _center: Vec3,
        _radius: f32,
    ) -> Vec<Vec3> {
        self.sharp_spheres.clone()
    }
    fn find_room_name_along(
        &mut self,
        _room: HostNodeHandle,
        _from: Vec3,
        _to: Vec3,
    ) -> Option<String> {
        self.room_along.clone()
    }
    fn tsc_now_ms(&self) -> f64 {
        self.tsc_ms
    }
    fn timer_now(&self) -> f64 {
        self.timer_val
    }
    fn set_vehicle_in_mode(&mut self, _core: &mut TruckCore, vehicle: AiVehicleId, mode: i32) {
        self.in_modes.push((vehicle, mode));
    }
    fn step_vehicle_body(
        &mut self,
        _core: &mut TruckCore,
        _ai: &mut AiWorld,
        vehicle: AiVehicleId,
    ) -> bool {
        self.stepped_bodies.push(vehicle);
        false
    }
    fn on_radio_command(&mut self, _core: &mut TruckCore, _ai: &mut AiWorld, cmd: i32) {
        self.radio_cmds.push(cmd);
    }
    fn bullet_fly(
        &mut self,
        _core: &mut TruckCore,
        _ai: &mut AiWorld,
        _room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        _skip_body: MoverId,
        power: f32,
    ) {
        self.bullets.push((from, to, power));
    }
    fn query_world_events(
        &mut self,
        room: HostNodeHandle,
        pos: Vec3,
    ) -> (Option<i32>, Vec<WorldEventItem>) {
        self.lights.push((AiVehicleId::NULL, room, pos));
        (None, Vec::new())
    }
    fn play_vehicle_bump_sound(&mut self, vehicle: AiVehicleId, _horn_kind: i32, rel_pos: Vec3) {
        self.bump_sounds.push((vehicle, rel_pos));
    }
}

fn make_straight_road_world(shoulder_d24: f64, curved: bool) -> (TruckWorld, PlayerId, PlayerId) {
    let mut tw = TruckWorld::new();
    let mut rec = CarTypeRecord {
        mass_96: 2000.0,
        wheel_radius: 0.5,
        wheel_param_104: 0.35,
        wheel_count_2144: 4,
        total_wheel_count_2148: 4,
        gear_count: 5,
        gear_ratio: [
            0.0, -3.5, 3.0, 2.0, 1.4, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        final_drive: 3.5,
        max_torque: 600.0,
        torque_rpm: 40.0,
        engine_brake: 0.08,
        engine_param_200: 0.05,
        air_drag: 1.2,
        drag_param_180: 0.8,
        roll_speed_factor: 0.015,
        fuel_factor: 0.01,
        mass_scale_844: 1.0,
        bbox_size: [2.2, 6.0, 2.5],
        ..CarTypeRecord::default()
    };
    rec.gauge_params_2056[2] = 4800.0;
    let mounts = [
        [-1.0_f32, 2.0, -0.5],
        [1.0, 2.0, -0.5],
        [-1.0, -2.0, -0.5],
        [1.0, -2.0, -0.5],
    ];
    for (i, &m) in mounts.iter().enumerate() {
        rec.wheel_mounts_424[i] = m;
        rec.wheel_drive_flags[i] = if i >= 2 { 1 } else { 0 };
        rec.wheel_steer_flags[i] = if i < 2 { 1 } else { 0 };
        rec.wheel_brake_flags[i] = 1;
        rec.susp_min_716[i] = 0.15;
        rec.susp_travel_748[i] = 0.35;
        rec.wheel_stiffness_780[i] = 45_000.0;
        rec.wheel_damping_812[i] = 3_500.0;
    }
    tw.core.catalog.types.records.push(rec);
    tw.core.catalog.types.type_groups[0] = 1;
    tw.core.catalog.types.cache_valid = true;

    let bits = shoulder_d24.to_bits();
    let param_a = (bits & 0xffff_ffff) as u32;
    let param_b = (bits >> 32) as u32;

    tw.ai.room_name_map.insert("r_main".to_owned(), 0);
    tw.ai.modules.push(ModuleRecord {
        name: "r_main".to_owned(),
        index: 0,
        total_len: 400.0,
    });
    tw.ai.road_net.rooms.push(RoomGeom {
        name: Some("r_main".to_owned()),
        module_name: Some("r_main".to_owned()),
        objects: vec![(0, 0)],
        edges: vec![0],
    });
    let poly = if curved {
        vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.0, 100.0, 0.0),
            DVec3::new(100.0, 200.0, 0.0),
            DVec3::new(200.0, 200.0, 0.0),
        ]
    } else {
        vec![DVec3::new(0.0, 0.0, 0.0), DVec3::new(0.0, 400.0, 0.0)]
    };
    let end_pos = *poly.last().unwrap();
    let total_len: f64 = poly
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            (d.x * d.x + d.y * d.y + d.z * d.z).sqrt()
        })
        .sum();
    tw.ai.road_net.nodes.push(RoadNodeGeom {
        pos: DVec3::new(0.0, 0.0, 0.0),
        room_id: 0,
        module_id: 0,
        room_name: Some("r_main".to_owned()),
        module_name: Some("r_main".to_owned()),
        edges_out: vec![0],
        ..Default::default()
    });
    tw.ai.road_net.nodes.push(RoadNodeGeom {
        pos: end_pos,
        room_id: 0,
        module_id: 0,
        room_name: Some("r_main".to_owned()),
        module_name: Some("r_main".to_owned()),
        edges_in: vec![0],
        ..Default::default()
    });
    let shape = RoadObjectShape::from_polyline(poly);
    let mut obj = RoadObjectGeom::new(0, 0, shape);
    obj.edge_id = 0;
    obj.object_index = 0;
    obj.width_range = [14.0, 14.0];
    obj.param_a = param_a;
    obj.param_b = param_b;
    obj.surface_kind = 1;
    let mut edge = RoadEdgeGeom {
        id: 0,
        from_node: 0,
        to_node: 1,
        length: total_len,
        cumulative_length: total_len,
        objects: vec![obj],
        ..Default::default()
    };
    edge.bounds.extend(DVec3::new(-50.0, -50.0, -20.0));
    edge.bounds.extend(DVec3::new(250.0, 450.0, 60.0));
    tw.ai.road_net.edges.push(edge);

    let p_human = PlayerId::new(1);
    let p_ai = PlayerId::new(2);
    let mut init_host = DummyAiHost;
    let start_pos = tw.ai.road_start_of(0, &mut init_host);
    let mut d_human = 50.0;
    let human_pos = tw
        .ai
        .road_advance_position(start_pos, &mut d_human, &mut init_host);
    let mut d_ai = 80.0;
    let ai_pos = tw
        .ai
        .road_advance_position(start_pos, &mut d_ai, &mut init_host);

    let mut human = Player::new(p_human, "Human");
    human.kind = 1;
    human.pos = human_pos;
    human.vr_id = 1001;
    human.smoothed_speed = 15.0;
    tw.ai.vehicles.push(VehicleDescr {
        index: 0,
        tech_type_idx: 0,
        ..VehicleDescr::default()
    });
    let drv = DriverVehicle {
        vehicle_descr_idx: 0,
        slots: vec![ServiceSlotWire::default(); 19],
        ..DriverVehicle::default()
    };
    human.primary_vehicle = Some(drv);

    let mut ai_pl = Player::new(p_ai, "TrafficAI");
    ai_pl.kind = 7;
    ai_pl.pos = ai_pos;
    ai_pl.vr_id = 1002;
    ai_pl.smoothed_speed = 25.0;
    ai_pl.flags = 1;

    tw.ai.players.insert(p_human, human);
    tw.ai.players.insert(p_ai, ai_pl);
    (tw, p_human, p_ai)
}

fn spawn_test_vehicle(
    tw: &mut TruckWorld,
    host: &mut MockDriverHost,
    vid: AiVehicleId,
    player: Option<PlayerId>,
    resource_id: i32,
    pos: Vec3,
) -> AiVehicleInfo {
    let mut mat = Mat3x4::IDENTITY;
    mat.m[9] = pos.x;
    mat.m[10] = pos.y;
    mat.m[11] = pos.z;
    let body = tw.core.spawn_mover(
        &SpawnMoverParams {
            host_node: HostNodeHandle(1),
            room: HostNodeHandle(1),
            local_mat: mat,
            ..SpawnMoverParams::default()
        },
        host,
    );
    if let Some(b) = tw.core.fleet.get_mut(body) {
        b.active_pts = vec![
            [-1.0, 3.0, 0.5],
            [1.0, 3.0, 0.5],
            [-1.0, -3.0, 0.5],
            [1.0, -3.0, 0.5],
        ];
    }
    let cab = tw.core.spawn_cab(
        HostNodeHandle(1),
        mat,
        0,
        Mat3x4::IDENTITY,
        Some(body),
        host,
    );
    tw.core.cabs.init_ai_driver_defaults(cab, false, host);
    let sync = AiVehicleSync {
        mat_20640: mat,
        ..AiVehicleSync::default()
    };
    let info = AiVehicleInfo {
        id: vid,
        cab: Some(cab),
        body,
        player,
        car_type: 0,
        resource_id,
        anchor_offset_21040: Vec3::ZERO,
        launch_speed_20964: 12.0,
        is_tractor: false,
        has_trailer: false,
        copter: None,
        cop_kind_21880: 0,
        sync,
    };
    host.insert_vehicle(info);
    info
}

#[test]
fn road_lateral_offset_turn_ahead_and_lifted_matrix_match_retail() {
    let (mut tw, _p_human, p_ai) = make_straight_road_world(0.5, true);
    let mut ai_host = DummyAiHost;

    let pos = tw.ai.player_position(p_ai, &mut ai_host);
    let mut mat = Mat3x4::IDENTITY;
    mat.m[9] = 3.25;
    mat.m[10] = 80.0;
    let lat_fwd = road_lateral_offset(&tw.ai, pos, &mat, false, &mut ai_host);
    // Right of road (+X when heading +Y) has negative retail lateral offset (`Road_LateralOffset`),
    // canceling `(lane_slot + 1) * lane_step * 0.5` in `Ai_DriverStep`.
    assert!((lat_fwd.lat + 3.25).abs() < 1e-4, "lat={}", lat_fwd.lat);
    assert!((lat_fwd.half_width - 7.0).abs() < 1e-6);
    assert!((lat_fwd.v24 - 5.0).abs() < 1e-6);

    let lat_rev = road_lateral_offset(&tw.ai, pos, &mat, true, &mut ai_host);
    assert!((lat_rev.lat - 3.25).abs() < 1e-4);

    let turn_info = road_turn_ahead(&mut tw.ai, pos, p_ai, 120.0, false, &mut ai_host);
    assert_ne!(
        turn_info.flags & 1,
        0,
        "expected sharp turn flag on 90deg bend"
    );
    assert!(turn_info.turn.abs() > 0.005);

    let lifted = fx_vehicle_matrix_at(&tw.core, &mut tw.ai, p_ai, &mut ai_host);
    // width = 14 -> half = 7 -> n = ((7 + 1.75)/3.5) = 2 -> level = 1 -> h = 1.5 * 3.5 = 5.25 along AXIS_X
    assert!(
        (lifted.m[9] - 5.25).abs() < 1e-3,
        "lifted.x={}",
        lifted.m[9]
    );

    assert_eq!(fx_even_step(0), 0);
    assert_eq!(fx_even_step(1), -1);
    assert_eq!(fx_even_step(4), -1);
    assert_eq!(fx_even_step(5), 0);
}

#[test]
fn car_gear_block_mask_gear_choose_and_swing_bump_sound() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.2, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();

    let pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(0.0, 50.0, 0.0),
    );
    host.player_vehicle = Some(pv.id);

    let mut ai_v = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 80.0, 0.0),
    );
    ai_v.sync.vel_20700 = Vec3::new(0.0, 20.0, 0.0);
    host.update_vehicle_sync(&mut tw.core, ai_v.id, ai_v.sync);
    // Blocker 25m ahead in the same lane moving slower (closing speed vr = -10 m/s).
    let mut blocker = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(3),
        None,
        1003,
        Vec3::new(0.0, 105.0, 0.0),
    );
    blocker.sync.vel_20700 = Vec3::new(0.0, 10.0, 0.0);
    host.update_vehicle_sync(&mut tw.core, blocker.id, blocker.sync);

    let block = car_gear_block_mask(
        &tw.core,
        &mut tw.ai,
        ai_v.id,
        20.0,
        false,
        true,
        7.0,
        3.5,
        0.0,
        &mut ai_host,
        &host,
    );
    assert_ne!(
        block.mask, 0,
        "expected blocked lane bits for car directly ahead"
    );
    assert!(block.nearest_dist < 30.0);

    // When blocker is pulling away faster (vr > 1 && own_speed > 3), it must not block.
    blocker.sync.vel_20700 = Vec3::new(0.0, 25.0, 0.0);
    host.update_vehicle_sync(&mut tw.core, blocker.id, blocker.sync);
    let clear_block = car_gear_block_mask(
        &tw.core,
        &mut tw.ai,
        ai_v.id,
        20.0,
        false,
        true,
        7.0,
        3.5,
        0.0,
        &mut ai_host,
        &host,
    );
    assert_eq!(clear_block.mask, 0);

    // Restore slower blocker and verify Gear_Choose + Fx_SwingStep bump sound.
    blocker.sync.vel_20700 = Vec3::new(0.0, 10.0, 0.0);
    host.update_vehicle_sync(&mut tw.core, blocker.id, blocker.sync);
    // Lock flags bit 16 so Gear_Choose sets bit 8 (blocked) and Fx_SwingStep plays bump sound.
    tw.core
        .cabs
        .get_mut(ai_v.cab.unwrap())
        .unwrap()
        .ai_driver
        .flags_16496 = 16;
    let _ = fx_swing_step(
        &mut tw.core,
        &mut tw.ai,
        ai_v.id,
        ai_v.cab.unwrap(),
        0,
        7.0,
        2.0,
        0,
        0.0,
        &mut ai_host,
        &mut host,
    );
    assert_ne!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .flags_16496
            & 8,
        0
    );
    assert_eq!(host.bump_sounds.len(), 1);
}

#[test]
fn ai_look_ahead_rays_moving_body_and_sharp_sphere_fold() {
    let (mut tw, _p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut host = MockDriverHost::new();
    let ai_v = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 80.0, 0.0),
    );
    let other_v = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(3),
        None,
        1003,
        Vec3::new(0.0, 85.0, 0.0),
    );

    // Middle probe (k=1) hits a wall 0.9m ahead -> flags 8 | 4 | 16 -> folds 16 into 2 => 14.
    host.ray_cursor = 0;
    host.ray_hits = vec![
        None,
        Some(SceneQueryHit {
            point: Vec3::new(0.0, 84.5, 0.5),
            normal: Vec3::new(0.0, -1.0, 0.0),
            raw_flags: 1,
            ..SceneQueryHit::default()
        }),
        None,
    ];
    let f = ai_look_ahead(&tw.core, ai_v.cab.unwrap(), ai_v.body, 0, &mut host);
    assert_eq!(f, 8 | 4 | 2);

    // Left probe (k=0) hits a stationary moving body 1.4m ahead -> flags 8 | 4 | 1.
    tw.core
        .cabs
        .get_mut(ai_v.cab.unwrap())
        .unwrap()
        .snap
        .saved_proj_speed_13100 = 10.0;
    host.ray_cursor = 0;
    host.ray_hits = vec![
        Some(SceneQueryHit {
            point: Vec3::new(-1.2, 0.0, 0.6), // local to other_v at y=85 -> world y=85 (1.4m from 83.6)
            normal: Vec3::new(0.0, -1.0, 0.0),
            hit_mover: Some(other_v.body),
            raw_flags: 1,
            ..SceneQueryHit::default()
        }),
        None,
        None,
    ];
    let f_mov = ai_look_ahead(&tw.core, ai_v.cab.unwrap(), ai_v.body, 0, &mut host);
    assert_eq!(f_mov, 8 | 4 | 1);

    // Sharp sphere on the left side 1.5m ahead -> flags 8 | 4 | 1.
    tw.core
        .cabs
        .get_mut(ai_v.cab.unwrap())
        .unwrap()
        .snap
        .saved_proj_speed_13100 = 0.0;
    host.ray_hits.clear();
    host.ray_cursor = 0;
    host.sharp_spheres = vec![Vec3::new(-0.5, 81.5, 0.0)];
    let f2 = ai_look_ahead(&tw.core, ai_v.cab.unwrap(), ai_v.body, 0, &mut host);
    assert_eq!(f2, 8 | 4 | 1);
}

#[test]
fn ai_car_frame_convoy_tractor_300m_lamps_and_event29() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();

    let pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(0.0, 0.0, 0.0),
    );
    host.player_vehicle = Some(pv.id);

    // Hitched convoy tractor (kind == 8) at 220m must stay live (beyond 170m leave threshold).
    tw.ai.players.get_mut(&p_ai).unwrap().kind = 8;
    let mut convoy = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 220.0, 0.0),
    );
    convoy.is_tractor = true;
    convoy.has_trailer = true;
    host.vehicles.insert(convoy.id, convoy);

    assert!(!effect_too_far(&tw.core, &tw.ai, convoy.id, &host));
    // Beyond 300m even convoy tractor parks.
    tw.core.fleet.get_mut(convoy.body).unwrap().item.mat500.m[10] = 350.0;
    assert!(effect_too_far(&tw.core, &tw.ai, convoy.id, &host));

    // Standard traffic hysteresis (DEV-027): enters full physics at 150m, leaves at 170m.
    let traffic = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(3),
        None,
        1003,
        Vec3::new(0.0, 140.0, 0.0),
    );
    assert!(fx_near_truck(&tw.core, traffic.id, &host));
    assert!(!effect_too_far(&tw.core, &tw.ai, traffic.id, &host));

    tw.core.fleet.get_mut(traffic.body).unwrap().item.mat500.m[10] = 160.0;
    assert!(!fx_near_truck(&tw.core, traffic.id, &host));
    assert!(!effect_too_far(&tw.core, &tw.ai, traffic.id, &host));

    tw.core.fleet.get_mut(traffic.body).unwrap().item.mat500.m[10] = 180.0;
    assert!(!fx_near_truck(&tw.core, traffic.id, &host));
    assert!(effect_too_far(&tw.core, &tw.ai, traffic.id, &host));

    tw.core.fleet.get_mut(traffic.body).unwrap().item.mat500.m[10] = 310.0;
    assert!(effect_too_far(&tw.core, &tw.ai, traffic.id, &host));

    // Night time (> 22.0) + event 29 speed cap + active frame.
    tw.core.weather.bind_active_presenter();
    tw.core.weather.state.hour = 23.0;
    tw.core.fleet.get_mut(convoy.body).unwrap().item.mat500.m[10] = 150.0;
    host.pending_event29.insert(convoy.id, (false, 29, 0, 12.5));
    let mut flags = 0u32;
    assert!(ai_car_frame(
        &mut tw.core,
        &mut tw.ai,
        convoy.id,
        &mut flags,
        &mut ai_host,
        &mut host,
    ));
    assert_eq!(
        host.vehicle_info(&tw.core, convoy.id)
            .unwrap()
            .sync
            .flags_20920,
        1
    );
    assert_eq!(
        tw.core
            .cabs
            .get(convoy.cab.unwrap())
            .unwrap()
            .ai_driver
            .room_left_16560,
        12.5
    );
    assert!(host.pending_event29.is_empty());
}

#[test]
fn ai_driver_step_player_stopped_mismatch_and_active_fsm() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.5, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();

    let pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(10.0, 50.0, 0.0),
    );
    host.player_vehicle = Some(pv.id);

    // 1) Human player road lateral margin: |10.0| - (7.0 + 5.0) = -2.0.
    tw.ai_driver_step(pv.id, &mut ai_host, &mut host);
    assert!((tw.core.ai_drivers.player_lat_margin_696348 + 2.0).abs() < 1e-4);

    // Demo race bypass sets margin = 10.0.
    tw.core.ai_drivers.net_game_1316 = true;
    tw.core.ai_drivers.display_race_mode_384 = 2;
    tw.ai_driver_step(pv.id, &mut ai_host, &mut host);
    assert_eq!(tw.core.ai_drivers.player_lat_margin_696348, 10.0);
    tw.core.ai_drivers.net_game_1316 = false;
    tw.core.ai_drivers.display_race_mode_384 = 0;

    // 2) Stopped AI player (flags & 4) applies full brake.
    let ai_v = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 80.0, 0.0),
    );
    tw.ai.players.get_mut(&p_ai).unwrap().flags = 4;
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .engine
            .pedal_brake_10000,
        1.0
    );
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .engine
            .manual_throttle_9996,
        0.0
    );

    // 3) Active AI player drives forward and computes target speed via ai_car_target_speed.
    tw.ai.players.get_mut(&p_ai).unwrap().flags = 1;
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert!(host.fatals.is_empty());
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .state_16492,
        1
    );

    let tgt = tw.ai_car_target_speed(1002, &mut ai_host, &host);
    assert!(tgt > 0.0, "expected positive target speed, got {tgt}");

    // 4) Mismatched vehicle resource_id triggers on_fatal.
    tw.ai.players.get_mut(&p_ai).unwrap().vr_id = 9999;
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert_eq!(host.fatals.len(), 1);
}

#[test]
fn car_hits_and_frame_law_tallies_expiry_and_cop_step_speeding() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();

    // Turn p_ai into a chasing police cruiser (kind == 5, flag 0x80000) with a 90 km/h ambush.
    let start_pos = tw.ai.road_start_of(0, &mut ai_host);
    let mut d_cop = 65.0;
    let cop_pos = tw
        .ai
        .road_advance_position(start_pos, &mut d_cop, &mut ai_host);
    {
        let cop_pl = tw.ai.players.get_mut(&p_ai).unwrap();
        cop_pl.kind = 5;
        cop_pl.flags = 0x80001;
        cop_pl.pos = cop_pos;
    }
    tw.ai.ambushes.push(Ambush {
        kind: AmbushKind::Police,
        assigned_player: PlayerRef {
            id: Some(p_ai),
            name: Some("TrafficAI".to_owned()),
        },
        distance_limit: 90.0,
        ..Ambush::default()
    });

    let pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(0.0, 50.0, 0.0),
    );
    host.player_vehicle = Some(pv.id);

    let mut cop = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 65.0, 0.0),
    );
    cop.cop_kind_21880 = 5;
    host.vehicles.insert(cop.id, cop);

    // Hit against police car -> doubles fine into cglt0 and escalates warn_cnt_20944 to 1.
    host.pending_hits.insert(
        pv.id,
        AiHitInfo {
            kind: 2,
            amount: 1.0,
            other_vehicle: Some(cop.id),
            other_resource_id: None,
        },
    );
    host.room_along = Some("r_main".to_string());
    tw.car_hits_and_frame(pv.id, 1, &mut ai_host, &mut host);
    let law = tw.ai.player_law(p_human);
    assert!(law.cglt0.d0 > 1000.0);
    assert_eq!(law.cglt0.i8, eff_kind_flag(2));
    assert_eq!(
        host.vehicle_info(&tw.core, pv.id)
            .unwrap()
            .sync
            .warn_cnt_20944,
        1
    );

    // Advance past 180000ms -> law expires and warn_cnt returns to 0.
    host.tsc_ms += 200_000.0;
    tw.car_hits_and_frame(pv.id, 1, &mut ai_host, &mut host);
    assert_eq!(tw.ai.player_law(p_human).cglt0.d0, 0.0);
    assert_eq!(
        host.vehicle_info(&tw.core, pv.id)
            .unwrap()
            .sync
            .warn_cnt_20944,
        0
    );

    // Speeding player past 90 km/h (35 m/s = 126 km/h) -> cop_step issues speeding fine & radio warning.
    tw.core
        .cabs
        .get_mut(pv.cab.unwrap())
        .unwrap()
        .snap
        .saved_proj_speed_13100 = 35.0;
    tw.cop_step(cop.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(pv.cab.unwrap())
            .unwrap()
            .ai_driver
            .aggressive_16504,
        0
    );
    assert_eq!(tw.core.ai_drivers.fine_limit_6f3488, 85);
    assert_eq!(tw.core.ai_drivers.fine_speed_6f348c, 126);
    assert!(tw.ai.player_law(p_human).tail.d40 > 0.0);
    assert_eq!(host.stepped_bodies, vec![cop.id]);

    // Damaged cop cruiser (working_order <= 0.3) sets brake bit 1 and clears lane.
    host.working_orders.insert(cop.id, 0.2);
    tw.cop_step(cop.id, &mut ai_host, &mut host);
    assert_ne!(
        tw.core
            .cabs
            .get(cop.cab.unwrap())
            .unwrap()
            .ai_driver
            .brake_mask_16488
            & 1,
        0
    );

    // Scenery hit (class 201 -> amount * 300.0) when police are nearby adds to cglt0 without stamping last_hit.
    tw.core
        .cabs
        .get_mut(pv.cab.unwrap())
        .unwrap()
        .ai_driver
        .last_hit_16544 = host.tsc_ms;
    host.tsc_ms += 1000.0;
    let prev_stamp = tw
        .core
        .cabs
        .get(pv.cab.unwrap())
        .unwrap()
        .ai_driver
        .last_hit_16544;
    host.pending_hits.insert(
        pv.id,
        AiHitInfo {
            kind: 3,
            amount: 2.0,
            other_vehicle: None,
            other_resource_id: Some(201_005),
        },
    );
    tw.car_hits_and_frame(pv.id, 1, &mut ai_host, &mut host);
    let law_after_scenery = tw.ai.player_law(p_human);
    assert_eq!(law_after_scenery.cglt0.d0, 600.0);
    assert_eq!(law_after_scenery.cglt0.i8, eff_kind_flag(3));
    assert_eq!(
        tw.core
            .cabs
            .get(pv.cab.unwrap())
            .unwrap()
            .ai_driver
            .last_hit_16544,
        prev_stamp
    );

    // Bandit vehicle hit (kind == 6) routes to cglt1 (double fine) and escalates warn_cnt to 21 when calm.
    tw.ai.player_set_law(p_human, GiltChunk::default());
    let mut p_sync = host.vehicle_info(&tw.core, pv.id).unwrap().sync;
    p_sync.warn_cnt_20944 = 0;
    host.update_vehicle_sync(&mut tw.core, pv.id, p_sync);
    tw.ai.players.get_mut(&p_ai).unwrap().kind = 6;
    host.pending_hits.insert(
        pv.id,
        AiHitInfo {
            kind: 6,
            amount: 1.0,
            other_vehicle: Some(cop.id),
            other_resource_id: None,
        },
    );
    tw.car_hits_and_frame(pv.id, 1, &mut ai_host, &mut host);
    assert!(tw.ai.player_law(p_human).cglt1.d0 > 1000.0);
    assert_eq!(tw.ai.player_law(p_human).cglt1.i8, eff_kind_flag(6));
    assert_eq!(
        host.vehicle_info(&tw.core, pv.id)
            .unwrap()
            .sync
            .warn_cnt_20944,
        21
    );

    // Radar bypass (slot 16 dw0 == 1) suppresses speeding fine for kind == 5 cruiser.
    tw.ai.players.get_mut(&p_ai).unwrap().kind = 5;
    tw.ai.player_set_law(p_human, GiltChunk::default());
    tw.ai
        .players
        .get_mut(&p_human)
        .unwrap()
        .primary_vehicle
        .as_mut()
        .unwrap()
        .slots[16]
        .dw0 = 1;
    host.working_orders.insert(cop.id, 1.0);
    tw.core.ai_drivers.fine_limit_6f3488 = 0;
    tw.core.ai_drivers.fine_speed_6f348c = 0;
    let mut p_sync2 = host.vehicle_info(&tw.core, pv.id).unwrap().sync;
    p_sync2.warn_cnt_20944 = 0;
    host.update_vehicle_sync(&mut tw.core, pv.id, p_sync2);
    tw.cop_step(cop.id, &mut ai_host, &mut host);
    assert_eq!(tw.core.ai_drivers.fine_limit_6f3488, 0);
    assert_eq!(tw.ai.player_law(p_human).tail.d40, 0.0);
}

#[test]
fn fx_attach_vehicle_and_car_launch_sync_cab_fleet_and_timer() {
    let (mut tw, _p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();
    host.timer_val = 777.5;

    let ai_v = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 80.0, 0.0),
    );
    tw.core.ai_drivers.follow_flag_696328 = true;
    tw.core.ai_drivers.follow_player_6962cc = Some(p_ai);

    tw.fx_attach_vehicle(
        ai_v.id,
        ai_v.cab.unwrap(),
        Some(p_ai),
        &mut ai_host,
        &mut host,
    );
    assert_eq!(tw.core.ai_drivers.last_attach_car_696340, Some(ai_v.id));
    let cab = tw.core.cabs.get(ai_v.cab.unwrap()).unwrap();
    // rail_speed = 25.0 capped to 18.0 along +Y road tangent!
    assert!((cab.pose.vel_64.y - 18.0).abs() < 1e-4);
    assert_eq!(cab.ai_driver.last_hit_16544, 777.5);
    assert_eq!(tw.core.fleet.get(ai_v.body).unwrap().pending_move_mode, 0);
    assert_eq!(host.in_modes.last().copied(), Some((ai_v.id, 1)));
}

#[test]
fn ai_car_frame_rail_smoothing_uses_main_view_dt_node_root_and_park_launch() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();
    host.frame_dt_val = 0.001; // intentionally distinct from main_view_dt_val
    host.main_view_dt_val = 0.2;
    host.root_node_override = Some(HostNodeHandle(999));

    let pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(0.0, 0.0, 0.0),
    );
    host.player_vehicle = Some(pv.id);

    // Parked rail AI vehicle (flags = 0, > 150m from player so it stays on rails, DEV-027).
    tw.ai.players.get_mut(&p_ai).unwrap().flags = 0;
    let ai_v = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 200.0, 0.0),
    );
    // Set distinct stale body room vs host_node root to verify node_root(host_node) is used.
    tw.core.fleet.get_mut(ai_v.body).unwrap().item.room = HostNodeHandle(42);
    tw.core
        .cabs
        .get_mut(ai_v.cab.unwrap())
        .unwrap()
        .ai_driver
        .max_lane_16508 = 1;
    host.pending_event29.insert(ai_v.id, (false, 29, 0, 15.0));

    let mut flags = 0u32;
    assert!(tw.ai_car_frame(ai_v.id, &mut flags, &mut ai_host, &mut host));
    assert_eq!(flags & 1, 0);

    // Verify rail smoothing used main_view_dt (0.2), NOT frame_time (0.001):
    // width = 14 -> half = 7 -> lvl = 1, lane_step = 3.5, target_x = 1.5 * 3.5 = 5.25, hx = 0.0
    let f_expected = (AS_SMOOTH_BASE.ln() * 0.2 * LR_TEN).exp();
    let expected_x = 5.25 * (1.0 - f_expected);
    let synced = host.vehicle_info(&tw.core, ai_v.id).unwrap().sync;
    assert!(
        (f64::from(synced.mat_20640.m[9]) - expected_x).abs() < 1e-4,
        "got x={}, expected {}",
        synced.mat_20640.m[9],
        expected_x
    );
    assert!((synced.rail_vel_20688.y - 18.0).abs() < 1e-4);
    assert_eq!(tw.ai.players[&p_ai].current_road_slot, 1);
    // Event 29 cap = 15.0 > 0 -> player_set_976 sets b968 = false, d976 = 15.0.
    assert!(!tw.ai.players[&p_ai].b968);
    assert_eq!(tw.ai.players[&p_ai].d976, 15.0);
    // Light hook received node_root(host_node) = 999, not stale item.room = 42.
    assert_eq!(host.lights.last().unwrap().1, HostNodeHandle(999));

    // Move within 150m -> ai_car_frame launches onto live physics (flags |= 1, DEV-027).
    tw.core.fleet.get_mut(ai_v.body).unwrap().item.mat500.m[10] = 120.0;
    assert!(tw.ai_car_frame(ai_v.id, &mut flags, &mut ai_host, &mut host));
    assert_ne!(flags & 1, 0);
    assert_eq!(host.in_modes.last().copied(), Some((ai_v.id, 1)));

    // Move past 350m -> ai_car_frame parks back onto rails (flags &= !1).
    tw.core.fleet.get_mut(ai_v.body).unwrap().item.mat500.m[10] = 350.0;
    assert!(tw.ai_car_frame(ai_v.id, &mut flags, &mut ai_host, &mut host));
    assert_eq!(flags & 1, 0);
    assert_eq!(host.in_modes.last().copied(), Some((ai_v.id, 2)));
}

#[test]
fn gear_choose_all_branches_and_waypoint_block_mask() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();

    // Give p_ai active waypoints to exercise the 4-step find_position_on_trajectory2 loop.
    tw.ai
        .players
        .get_mut(&p_ai)
        .unwrap()
        .hops
        .push(WaypointWire {
            dir: 1,
            node: 1,
            edge_id: 0,
        });

    let pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(0.0, 20.0, 0.0),
    );
    host.player_vehicle = Some(pv.id);

    let mut ai_v = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 80.0, 0.0),
    );
    ai_v.sync.vel_20700 = Vec3::new(0.0, 20.0, 0.0);
    host.update_vehicle_sync(&mut tw.core, ai_v.id, ai_v.sync);

    // Blocker in the middle lane (x = 0, y = 105) -> blocks bits around slot 4 (`g = 0`).
    let mut blocker = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(3),
        None,
        1003,
        Vec3::new(0.0, 105.0, 0.0),
    );
    blocker.sync.vel_20700 = Vec3::new(0.0, 8.0, 0.0);
    host.update_vehicle_sync(&mut tw.core, blocker.id, blocker.sync);

    // 1) Waypoint trajectory loop produces non-zero block mask.
    let wp_block = car_gear_block_mask(
        &tw.core,
        &mut tw.ai,
        ai_v.id,
        20.0,
        false,
        false,
        7.0,
        3.5,
        0.0,
        &mut ai_host,
        &host,
    );
    assert_ne!(wp_block.mask, 0);

    // 2) Higher lane chosen when `g = 0` is blocked and `step[0] <= v`.
    let r_higher = gear_choose(
        &tw.core,
        &mut tw.ai,
        ai_v.id,
        0,
        10.0,
        5.0,
        3.5,
        0,
        -1.0,
        20.0,
        false,
        false,
        0,
        0,
        0.0,
        &mut ai_host,
        &host,
    );
    assert_ne!(r_higher.flags & 2, 0);
    assert!(r_higher.chosen_slot > 0, "got {}", r_higher.chosen_slot);

    // 3) Lower lane chosen when `g = 2` is blocked and `g - i >= 0` is free.
    blocker.sync.mat_20640.m[9] = 3.5; // lat = -3.5? Wait: latg = lat/1.75 + 4 -> +3.5 -> slot 6
    blocker.sync.mat_20640.m[9] = -3.5;
    host.update_vehicle_sync(&mut tw.core, blocker.id, blocker.sync);
    let r_lower = gear_choose(
        &tw.core,
        &mut tw.ai,
        ai_v.id,
        2,
        10.0,
        5.0,
        3.5,
        0,
        -1.0,
        20.0,
        false,
        false,
        2,
        2,
        0.0,
        &mut ai_host,
        &host,
    );
    assert!(r_lower.chosen_slot <= 2);

    // 4) Pedal-off (< 0) with `(shift & 12) == 0` allows negative lane fallback when `v` is narrow;
    //    with `(shift & 12) != 0` and narrow `v + win`, falls back to blocked flag `8` preserving `prev_slot`.
    blocker.sync.mat_20640.m[9] = 0.0;
    host.update_vehicle_sync(&mut tw.core, blocker.id, blocker.sync);
    let r_pedal_off = gear_choose(
        &tw.core,
        &mut tw.ai,
        ai_v.id,
        0,
        1.0,
        1.0,
        3.5,
        0,
        -1.0,
        20.0,
        false,
        false,
        0,
        7,
        0.0,
        &mut ai_host,
        &host,
    );
    assert!(
        r_pedal_off.chosen_slot < 0,
        "expected negative fallback lane"
    );

    let r_blocked = gear_choose(
        &tw.core,
        &mut tw.ai,
        ai_v.id,
        0,
        1.0,
        1.0,
        3.5,
        12,
        -1.0,
        20.0,
        false,
        false,
        0,
        7,
        0.0,
        &mut ai_host,
        &host,
    );
    assert_ne!(r_blocked.flags & 8, 0);
    assert_eq!(r_blocked.chosen_slot, 7);
}

#[test]
fn ai_driver_step_stuck_reverse_turnaround_side1_lookahead_and_catchup() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();
    host.frame_dt_val = 0.01;
    host.main_view_dt_val = 6.0; // > 5.0s stuck threshold; proves main_view_dt is used!

    let pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(0.0, 20.0, 0.0),
    );
    host.player_vehicle = Some(pv.id);

    let ai_v = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 80.0, 0.0),
    );

    // 1) Stuck recovery: first step arms stuck_flag=1, second adds main_view_dt (6.0), third enters state 2.
    tw.core
        .cabs
        .get_mut(ai_v.cab.unwrap())
        .unwrap()
        .ai_driver
        .state_16492 = 1;
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .stuck_flag_16428,
        1
    );
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .stuck_timer_16440,
        6.0
    );
    host.main_view_dt_val = 1.0; // entering state 2 sets stuck_timer=3.0 -> left=2.0 -> stays in state 2!
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .state_16492,
        2
    );
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .stuck_timer_16440,
        2.0
    );
    // Advancing another 3.0s exits reverse state 2 back to state 1.
    host.main_view_dt_val = 3.0;
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .state_16492,
        1
    );

    // 2) Turnaround state 3 when vehicle faces backwards (-Y) while road tangent is +Y.
    host.main_view_dt_val = 0.05;
    {
        let cab = tw.core.cabs.get_mut(ai_v.cab.unwrap()).unwrap();
        cab.pose.mat16.m[0] = -1.0;
        cab.pose.mat16.m[4] = -1.0; // forward = (0, -1, 0)
        cab.ai_driver.state_16492 = 1;
    }
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .state_16492,
        3
    );

    // 3) State 0 when brake_mask != 0.
    tw.core
        .cabs
        .get_mut(ai_v.cab.unwrap())
        .unwrap()
        .ai_driver
        .brake_mask_16488 = 1;
    tw.ai_driver_step(ai_v.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .ai_driver
            .state_16492,
        0
    );
    assert_eq!(
        tw.core
            .cabs
            .get(ai_v.cab.unwrap())
            .unwrap()
            .engine
            .manual_throttle_9996,
        0.0
    );

    // 4) ai_look_ahead with side = 1 uses rear active_pts[2..4] for rays, front active_pts[0..2] for spheres.
    host.ray_cursor = 0;
    host.ray_hits = vec![
        Some(SceneQueryHit {
            point: Vec3::new(-1.2, 75.5, 0.5), // 0.9m behind rear bumper (80 - 3.6 = 76.4)
            normal: Vec3::new(0.0, 1.0, 0.0),
            raw_flags: 1,
            ..SceneQueryHit::default()
        }),
        None,
        None,
    ];
    let f_rear = ai_look_ahead(&tw.core, ai_v.cab.unwrap(), ai_v.body, 1, &mut host);
    assert_eq!(f_rear, 8 | 4 | 1);

    // 5) ai_target_speed with 0x80 catchup (`listed_flag = 1`) scales speed upward when human is ahead (`d496`).
    tw.ai.players.get_mut(&p_human).unwrap().d496 = 500.0;
    tw.ai.players.get_mut(&p_ai).unwrap().d496 = 100.0;
    tw.ai.players.get_mut(&p_ai).unwrap().listed_flag = 1;
    let sp_catchup = ai_target_speed(
        &mut tw.ai,
        p_ai,
        Some(p_human),
        1,
        12.0,
        0.0,
        1.0,
        0.0,
        false,
        12.0,
        -1.0,
        &mut ai_host,
    );
    assert!(
        sp_catchup > 12.0,
        "expected catchup speed > 12, got {sp_catchup}"
    );
}

#[test]
fn car_hits_and_frame_present_231_and_unknown_room_fallback() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();

    tw.ai.players.get_mut(&p_ai).unwrap().kind = 5;
    let pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(0.0, 50.0, 0.0),
    );
    host.player_vehicle = Some(pv.id);
    let cop = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 60.0, 0.0),
    );
    let _ = cop;

    // Seed merchandise + a class-231 present (state_flags = 64, vehicle id = 231_007).
    tw.ai.merchandise.push(Merchandise {
        id: "cargo0".to_owned(),
        base_price: 5000.0,
        max_price: 5000.0,
        price_scale: 1.0,
        weight_per_unit: 1.0,
        volume_per_unit: 1.0,
        ..Merchandise::default()
    });
    let p_pos = tw.ai.players[&p_human].pos;
    tw.ai.presents.insert(
        7,
        Present {
            id: 7,
            category_flags: 231_007,
            state_flags: 64,
            node_id: 0,
            pos: DVec3::new(0.0, 52.0, 0.0),
            road_pos: p_pos,
            order_node: Some(OrderTemplateNode {
                cargo_id: 0,
                illegal_cargo_id: 0,
                disguised_cargo_id: 0,
                dest_town: 0,
                timestamp: 0.0,
                duration: 100.0,
                reserved0: 0,
                reserved1: 0,
            }),
            vehicle: None,
            ..Present::default()
        },
    );
    tw.core
        .cabs
        .get_mut(pv.cab.unwrap())
        .unwrap()
        .ai_driver
        .last_hit_16544 = host.tsc_ms;
    // 1) Missing class-231 present skips fine cleanly.
    host.pending_hits.insert(
        pv.id,
        AiHitInfo {
            kind: 1,
            amount: 1.0,
            other_vehicle: None,
            other_resource_id: Some(231_999),
        },
    );
    host.room_along = None; // room_id == -1
    tw.car_hits_and_frame(pv.id, 1, &mut ai_host, &mut host);
    assert_eq!(tw.ai.player_law(p_human).cglt0.d0, 0.0);

    // 2) Matching class-231 present (`category_flags == 231_007`) adds `amount * pay_base * 0.1` to cglt0.
    host.pending_hits.insert(
        pv.id,
        AiHitInfo {
            kind: 4,
            amount: 2.0,
            other_vehicle: None,
            other_resource_id: Some(231_007),
        },
    );
    tw.car_hits_and_frame(pv.id, 1, &mut ai_host, &mut host);
    assert!(
        tw.ai.player_law(p_human).cglt0.d0 > 0.0,
        "expected positive present-231 fine"
    );
    assert_eq!(tw.ai.player_law(p_human).cglt0.i8, eff_kind_flag(4));

    // 3) For AI vehicle with room_id == -1, set_player_matrix updates player world_pos.
    tw.core.fleet.get_mut(cop.body).unwrap().item.mat500.m[10] = 123.0;
    tw.car_hits_and_frame(cop.id, 1, &mut ai_host, &mut host);
    assert!((tw.ai.players[&p_ai].world_pos.y - 123.0).abs() < 1e-3);
}

#[test]
fn cop_step_kind6_shooting_ambush_and_lane_select() {
    let (mut tw, p_human, p_ai) = make_straight_road_world(0.0, false);
    let mut ai_host = DummyAiHost;
    let mut host = MockDriverHost::new();
    host.frame_dt_val = 0.001;
    host.main_view_dt_val = 1.0;

    // Place cop kind 6 at y=40 facing +Y, player at y=50 (10m ahead of cop, within 30m ambush range).
    {
        let cop_pl = tw.ai.players.get_mut(&p_ai).unwrap();
        cop_pl.kind = 6;
        cop_pl.flags = 0x80001;
    }
    let mut pv = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(1),
        Some(p_human),
        1001,
        Vec3::new(0.0, 50.0, 0.0),
    );
    pv.sync.warn_cnt_20944 = 23; // kind 6 mode 2 shooting slot (% 10 == 3)
    host.update_vehicle_sync(&mut tw.core, pv.id, pv.sync);
    host.player_vehicle = Some(pv.id);

    let mut cop = spawn_test_vehicle(
        &mut tw,
        &mut host,
        AiVehicleId(2),
        Some(p_ai),
        1002,
        Vec3::new(0.0, 40.0, 0.0),
    );
    cop.cop_kind_21880 = 6;
    cop.sync.cop_timer_21912 = 5.0;
    cop.sync.cop_shot_21924 = 0;
    host.vehicles.insert(cop.id, cop);

    // Give player active bandit guilt (`cglt1.d0 > 0`) and set warn_stamp old enough to trigger shooting + ambush + lane select.
    let mut law = GiltChunk::default();
    law.cglt1.d0 = 500.0;
    tw.ai.player_set_law(p_human, law);
    tw.core
        .cabs
        .get_mut(pv.cab.unwrap())
        .unwrap()
        .ai_driver
        .warn_stamp_16536 = 0.0;
    host.tsc_ms = 50_000.0;
    // Player moving (> 1 m/s) so kind 6 fires bullet_fly (power = 0.1f) and runs ambush + lane select.
    tw.core
        .cabs
        .get_mut(pv.cab.unwrap())
        .unwrap()
        .snap
        .saved_proj_speed_13100 = 15.0;

    tw.cop_step(cop.id, &mut ai_host, &mut host);
    assert_eq!(host.bullets.len(), 1, "expected kind-6 cop to fire bullet");
    assert_eq!(host.bullets[0].2.to_bits(), COP_BULLET_POWER.to_bits());
    // Cop at y=40 behind player at y=50 -> rel.y = -10, dot < 0 -> lane 0.
    assert_eq!(
        tw.core
            .cabs
            .get(cop.cab.unwrap())
            .unwrap()
            .ai_driver
            .reverse_lane_16500,
        0
    );
    // Move cop to y=90 (40m ahead of player, > 30m) -> rel.y = +40, dot > 0 -> lane 1.
    tw.core.fleet.get_mut(cop.body).unwrap().item.mat500.m[10] = 90.0;
    tw.cop_step(cop.id, &mut ai_host, &mut host);
    assert_eq!(
        tw.core
            .cabs
            .get(cop.cab.unwrap())
            .unwrap()
            .ai_driver
            .reverse_lane_16500,
        1
    );
    tw.core.fleet.get_mut(cop.body).unwrap().item.mat500.m[10] = 40.0;

    // Verify kind 5 chase timer increments by main_view_dt (1.0), NOT frame_time (0.001).
    cop.cop_kind_21880 = 5;
    cop.sync.cop_timer_21912 = 5.0;
    host.vehicles.insert(cop.id, cop);
    tw.ai.players.get_mut(&p_ai).unwrap().kind = 5;
    pv.sync.warn_cnt_20944 = 1;
    host.update_vehicle_sync(&mut tw.core, pv.id, pv.sync);
    tw.cop_step(cop.id, &mut ai_host, &mut host);
    assert!(
        (host
            .vehicle_info(&tw.core, cop.id)
            .unwrap()
            .sync
            .cop_timer_21912
            - 6.0)
            .abs()
            < 1e-9,
        "cop_timer must use main_view_dt (1.0), got {}",
        host.vehicle_info(&tw.core, cop.id)
            .unwrap()
            .sync
            .cop_timer_21912
    );
    assert!(host.radio_cmds.contains(&0));
}
