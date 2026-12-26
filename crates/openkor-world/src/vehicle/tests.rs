use crate::ai_driver::{AiDriverHost, AiVehicleId, ai_car_frame};
use crate::cab::AXIS_Z;
use crate::catalog::CarTypeRecord;
use crate::copter::CopterSyncFrame;
use crate::fleet::{MoverKind, SpawnMoverParams};
use crate::host::{
    HostNodeHandle, SceneFxEvent, SceneHost, SceneKnockOverCmd, SceneQueryHit, SceneQueryKind,
    SurfaceMaterial,
};
use crate::ids::{MoverId, TruckCarId};
use crate::player_view::{CarSceneEvent, VehicleHost};
use crate::truck_world::TruckWorld;
use openkor_ai::host::NullAiHost;
use openkor_ai::ids::PlayerId;
use openkor_ai::world::AiWorld;
use openkor_ai::world::types::ModuleRecord;
use openkor_formats::wire::WireCodec;
use openkor_math::{DVec3, Mat3x4, Vec3};
use openkor_physics::hitch::ExactJointRequest;
use openkor_physics::vehicle_physics::{ControlRamp, MAX_WHEELS};
use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom};
use std::collections::BTreeMap;

use super::physics_step::*;
use super::registry::*;
use super::snapshots::*;
use super::types::*;

struct MockVehHost {
    game_t: f64,
    frame_dt: f64,
    mv_t: f64,
    mv_dt: f64,
    rng: u32,
    room_transition_miss: bool,
    events: Vec<CarSceneEvent>,
    fx_events: Vec<SceneFxEvent>,
    switches: Vec<(HostNodeHandle, i32)>,
    mines: Vec<i32>,
    trails: Vec<usize>,
    skids: usize,
    sprays: Vec<(Vec3, Vec3, f32, bool)>,
    lamps_sent: usize,
    cargo_sent: usize,
    states_sent: usize,
    net_packets: Vec<Vec<u8>>,
    cluster_refs: Vec<(i32, i32, bool)>,
    fatals: Vec<String>,
    resources: BTreeMap<i32, (String, i32, Vec<u8>)>,
    rehomes: Vec<(i32, String, String)>,
    node_names: BTreeMap<HostNodeHandle, String>,
    node_parents: BTreeMap<HostNodeHandle, HostNodeHandle>,
    node_owners: BTreeMap<HostNodeHandle, HostNodeHandle>,
    named_nodes: BTreeMap<String, HostNodeHandle>,
    applied_mats: Vec<(HostNodeHandle, Mat3x4)>,
    look_at_hit: Option<SceneQueryHit>,
}

impl Default for MockVehHost {
    fn default() -> Self {
        Self {
            game_t: 25.0,
            frame_dt: 0.05,
            mv_t: 25.0,
            mv_dt: 0.05,
            rng: 777,
            room_transition_miss: false,
            events: Vec::new(),
            fx_events: Vec::new(),
            switches: Vec::new(),
            mines: Vec::new(),
            trails: Vec::new(),
            skids: 0,
            sprays: Vec::new(),
            lamps_sent: 0,
            cargo_sent: 0,
            states_sent: 0,
            net_packets: Vec::new(),
            cluster_refs: Vec::new(),
            fatals: Vec::new(),
            resources: BTreeMap::new(),
            rehomes: Vec::new(),
            node_names: BTreeMap::new(),
            node_parents: BTreeMap::new(),
            node_owners: BTreeMap::new(),
            named_nodes: BTreeMap::new(),
            applied_mats: Vec::new(),
            look_at_hit: None,
        }
    }
}

impl SceneHost for MockVehHost {
    fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        node
    }
    fn node_parent(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.node_parents
            .get(&node)
            .copied()
            .unwrap_or(HostNodeHandle::NULL)
    }
    fn node_owner(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.node_owners
            .get(&node)
            .copied()
            .unwrap_or(HostNodeHandle::NULL)
    }
    fn node_name(&mut self, node: HostNodeHandle) -> Option<String> {
        if let Some(s) = self.node_names.get(&node) {
            return Some(s.clone());
        }
        (!node.is_null()).then(|| "room0".to_owned())
    }
    fn query_room_transition(
        &mut self,
        room: HostNodeHandle,
        _from: Vec3,
        _to: Vec3,
    ) -> Option<HostNodeHandle> {
        if self.room_transition_miss {
            None
        } else {
            Some(room)
        }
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
    fn node_apply_matrix(&mut self, node: HostNodeHandle, mat: Mat3x4, _checked: bool) {
        self.applied_mats.push((node, mat));
    }
    fn switch_select(&mut self, node: HostNodeHandle, idx: i32, _checked: bool) {
        self.switches.push((node, idx));
    }
    fn scene_find_node(&mut self, _root: HostNodeHandle, name: &str) -> HostNodeHandle {
        self.named_nodes
            .get(name)
            .copied()
            .unwrap_or(HostNodeHandle::NULL)
    }
    fn query_scene(
        &mut self,
        kind: SceneQueryKind,
        _skip: Option<MoverId>,
        room: HostNodeHandle,
        from: Vec3,
        _to: Vec3,
        _radius: f32,
    ) -> Option<SceneQueryHit> {
        if kind == SceneQueryKind::LookAtSign {
            return self.look_at_hit;
        }
        Some(SceneQueryHit {
            point: Vec3::new(from.x, from.y, 0.0),
            normal: AXIS_Z,
            hit_node: room,
            raw_flags: 1,
            ..SceneQueryHit::default()
        })
    }
    fn game_time(&mut self) -> f64 {
        self.game_t
    }
    fn frame_time(&mut self) -> f64 {
        self.frame_dt
    }
    fn main_view_time(&mut self) -> f64 {
        self.mv_t
    }
    fn main_view_dt(&mut self) -> f64 {
        self.mv_dt
    }
    fn rng_i32(&mut self) -> i32 {
        self.rng = self.rng.wrapping_mul(214_013).wrapping_add(2_531_011);
        ((self.rng >> 16) & 0x7fff) as i32
    }
    fn gravity(&self) -> Vec3 {
        Vec3::new(0.0, 0.0, -9.8)
    }
    fn restitution(&self) -> f32 {
        0.5
    }
    fn camera_matrix(&self) -> Mat3x4 {
        Mat3x4::IDENTITY
    }
    fn is_net_guest(&self) -> bool {
        false
    }
    fn on_fx_event(&mut self, event: SceneFxEvent) {
        self.fx_events.push(event);
    }
    fn on_knock_over_node(&mut self, _cmd: SceneKnockOverCmd) {}
    fn on_fatal(&mut self, msg: &str) {
        self.fatals.push(msg.to_owned());
    }
}

impl VehicleHost for MockVehHost {
    fn query_light_set_events(&mut self, _room: HostNodeHandle, _pos: Vec3) -> Vec<CarSceneEvent> {
        self.events.clone()
    }
    fn on_mine_explode(&mut self, mine_id: i32) {
        self.mines.push(mine_id);
    }
    fn on_trail_follow(
        &mut self,
        wheel_idx: usize,
        _speed: f32,
        _trail_kind: i32,
        _hit: &SceneQueryHit,
    ) {
        self.trails.push(wheel_idx);
    }
    fn on_skid_fx(&mut self, _point: Vec3, _vel: Vec3) {
        self.skids += 1;
    }
    fn wheel_spray_enabled(&mut self) -> bool {
        true
    }
    fn on_wheel_spray(&mut self, pos: Vec3, dir: Vec3, span: f32, alt: bool) {
        self.sprays.push((pos, dir, span, alt));
    }
    fn on_car_net_send(&mut self, bytes: &[u8]) {
        self.net_packets.push(bytes.to_vec());
        if bytes.len() >= 8 {
            let kind = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            match kind {
                5 => self.states_sent += 1,
                7 => self.lamps_sent += 1,
                11 => self.cargo_sent += 1,
                _ => {}
            }
        }
    }
    fn read_resource_entry(&self, resource_id: i32) -> Option<(String, Vec<u8>)> {
        self.resources
            .get(&resource_id)
            .map(|(m, _, d)| (m.clone(), d.clone()))
    }
    fn write_resource_entry(
        &mut self,
        resource_id: i32,
        kind: i32,
        module_name: &str,
        data: &[u8],
        _in_place: bool,
    ) {
        self.resources
            .insert(resource_id, (module_name.to_owned(), kind, data.to_vec()));
    }
    fn rehome_resource_entry(
        &mut self,
        resource_id: i32,
        old_module: &str,
        new_module: &str,
        kind: i32,
        data: &[u8],
    ) {
        self.rehomes
            .push((resource_id, old_module.to_owned(), new_module.to_owned()));
        self.resources
            .insert(resource_id, (new_module.to_owned(), kind, data.to_vec()));
    }
    fn on_model_cluster_ref(&mut self, car_type: i32, sub_model: i32, acquire: bool) {
        self.cluster_refs.push((car_type, sub_model, acquire));
    }
}

/// Minimal `AiDriverHost` relying 100% on default `TruckCore` vehicle methods!
#[derive(Default)]
struct DefaultVehicleAiDriverHost {
    inner: MockVehHost,
    mode_switches: Vec<(AiVehicleId, i32)>,
}

impl SceneHost for DefaultVehicleAiDriverHost {
    fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.inner.node_root(node)
    }
    fn node_parent(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.inner.node_parent(node)
    }
    fn node_name(&mut self, node: HostNodeHandle) -> Option<String> {
        self.inner.node_name(node)
    }
    fn query_room_transition(
        &mut self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> Option<HostNodeHandle> {
        self.inner.query_room_transition(room, from, to)
    }
    fn lookup_room_with_flag(
        &mut self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> (Option<HostNodeHandle>, bool) {
        self.inner.lookup_room_with_flag(room, from, to)
    }
    fn node_get_local_matrix(&mut self, node: HostNodeHandle) -> Mat3x4 {
        self.inner.node_get_local_matrix(node)
    }
    fn node_get_world_matrix(&mut self, node: HostNodeHandle) -> Mat3x4 {
        self.inner.node_get_world_matrix(node)
    }
    fn node_apply_matrix(&mut self, node: HostNodeHandle, mat: Mat3x4, checked: bool) {
        self.inner.node_apply_matrix(node, mat, checked);
    }
    fn switch_select(&mut self, node: HostNodeHandle, idx: i32, checked: bool) {
        self.inner.switch_select(node, idx, checked);
    }
    fn query_scene(
        &mut self,
        kind: SceneQueryKind,
        skip: Option<MoverId>,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        radius: f32,
    ) -> Option<SceneQueryHit> {
        self.inner.query_scene(kind, skip, room, from, to, radius)
    }
    fn game_time(&mut self) -> f64 {
        self.inner.game_time()
    }
    fn frame_time(&mut self) -> f64 {
        self.inner.frame_time()
    }
    fn main_view_time(&mut self) -> f64 {
        self.inner.main_view_time()
    }
    fn main_view_dt(&mut self) -> f64 {
        self.inner.main_view_dt()
    }
    fn rng_i32(&mut self) -> i32 {
        self.inner.rng_i32()
    }
    fn gravity(&self) -> Vec3 {
        self.inner.gravity()
    }
    fn restitution(&self) -> f32 {
        self.inner.restitution()
    }
    fn camera_matrix(&self) -> Mat3x4 {
        self.inner.camera_matrix()
    }
    fn is_net_guest(&self) -> bool {
        self.inner.is_net_guest()
    }
    fn on_fx_event(&mut self, event: SceneFxEvent) {
        self.inner.on_fx_event(event);
    }
    fn on_knock_over_node(&mut self, cmd: SceneKnockOverCmd) {
        self.inner.on_knock_over_node(cmd);
    }
    fn on_fatal(&mut self, msg: &str) {
        self.inner.on_fatal(msg);
    }
}

impl AiDriverHost for DefaultVehicleAiDriverHost {
    fn query_sharp_spheres(
        &mut self,
        _room: HostNodeHandle,
        _center: Vec3,
        _radius: f32,
    ) -> Vec<Vec3> {
        Vec::new()
    }
    fn find_room_name_along(
        &mut self,
        _room: HostNodeHandle,
        _from: Vec3,
        _to: Vec3,
    ) -> Option<String> {
        Some("room0".to_owned())
    }
    fn tsc_now_ms(&self) -> f64 {
        1000.0
    }
    fn timer_now(&self) -> f64 {
        25.0
    }
    fn set_vehicle_in_mode(
        &mut self,
        core: &mut crate::truck_world::TruckCore,
        vehicle: AiVehicleId,
        mode: i32,
    ) {
        self.mode_switches.push((vehicle, mode));
        if let Ok(id) = TruckCarId::try_from(vehicle) {
            core.vehicles.car_set_in_mode(
                id,
                mode,
                &mut core.fleet,
                &mut core.cabs,
                &core.catalog,
                &core.startup,
                &mut self.inner,
            );
        }
    }
    fn step_vehicle_body(
        &mut self,
        _core: &mut crate::truck_world::TruckCore,
        _ai: &mut AiWorld,
        _vehicle: AiVehicleId,
    ) -> bool {
        false
    }
    fn on_radio_command(
        &mut self,
        _core: &mut crate::truck_world::TruckCore,
        _ai: &mut AiWorld,
        _cmd: i32,
    ) {
    }
    fn bullet_fly(
        &mut self,
        _core: &mut crate::truck_world::TruckCore,
        _ai: &mut AiWorld,
        _room: HostNodeHandle,
        _from: Vec3,
        _to: Vec3,
        _skip_body: MoverId,
        _power: f32,
    ) {
    }
}

fn seed_truck_record(wheels: i32, hitch_y: f32) -> CarTypeRecord {
    let mut r = CarTypeRecord {
        mass_96: 6000.0,
        inertia_412: [2.0, 4.0, 1.8],
        wheel_radius: 0.55,
        wheel_count_2144: wheels,
        total_wheel_count_2148: wheels,
        gear_count: 5,
        bbox_size: [2.5, 7.0, 3.0],
        base_cost: 20.0,
        capacity: 20.0,
        tractor_pt: [0.0, hitch_y, 1.0],
        trailer_pt: [0.0, -hitch_y, 1.0],
        hitch_z: 0.0,
        hitch_len_2052: 1.0,
        ..CarTypeRecord::default()
    };
    r.gear_ratio[1] = -3.5;
    r.gear_ratio[2] = 3.2;
    r.gear_ratio[3] = 2.0;
    r.gear_ratio[4] = 1.3;
    r.gear_ratio[5] = 1.0;
    r.wheel_mounts_424 = [
        [-1.0, 2.0, 0.0],
        [1.0, 2.0, 0.0],
        [-1.0, -2.0, 0.0],
        [1.0, -2.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0; 3],
        [0.0; 3],
        [0.0; 3],
    ];
    r
}

fn seed_road(tw: &mut TruckWorld) {
    tw.ai.room_name_map.insert("room0".to_owned(), 0);
    tw.ai.modules.push(ModuleRecord {
        name: "room0".to_owned(),
        index: 0,
        total_len: 200.0,
    });
    tw.ai.road_net.rooms.push(RoomGeom {
        name: Some("room0".to_owned()),
        module_name: Some("room0".to_owned()),
        objects: vec![(0, 0)],
        edges: vec![0],
    });
    tw.ai.road_net.nodes.push(RoadNodeGeom {
        pos: DVec3::new(0.0, 0.0, 0.0),
        room_id: 0,
        module_id: 0,
        room_name: Some("room0".to_owned()),
        module_name: Some("room0".to_owned()),
        edges_out: vec![0],
        ..Default::default()
    });
    tw.ai.road_net.nodes.push(RoadNodeGeom {
        pos: DVec3::new(0.0, 200.0, 0.0),
        room_id: 0,
        module_id: 0,
        room_name: Some("room0".to_owned()),
        module_name: Some("room0".to_owned()),
        edges_in: vec![0],
        ..Default::default()
    });
    let mut obj = RoadObjectGeom::new(
        0,
        0,
        RoadObjectShape::from_polyline(vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.0, 200.0, 0.0),
        ]),
    );
    obj.edge_id = 0;
    obj.width_range = [10.0, 10.0];
    let mut edge = RoadEdgeGeom {
        id: 0,
        from_node: 0,
        to_node: 1,
        length: 200.0,
        cumulative_length: 200.0,
        objects: vec![obj],
        ..Default::default()
    };
    edge.bounds.extend(DVec3::new(-30.0, -30.0, -30.0));
    edge.bounds.extend(DVec3::new(30.0, 230.0, 60.0));
    tw.ai.road_net.edges.push(edge);
}

fn spawn_full_vehicle(
    tw: &mut TruckWorld,
    host: &mut MockVehHost,
    kind: VehicleKind,
    car_type: i32,
    rid: i32,
    pos: Vec3,
) -> TruckCarId {
    let mat = Mat3x4::translation(pos);
    let body = tw.core.fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::VehicleBody,
            room: HostNodeHandle(1),
            host_node: HostNodeHandle(rid as u64),
            parent_mat: mat,
            ..SpawnMoverParams::default()
        },
        &mut tw.core.id_pool,
        host,
    );
    let cab = tw.core.cabs.spawn_cab(
        HostNodeHandle(1),
        mat,
        car_type,
        Mat3x4::IDENTITY,
        Some(body),
        &tw.core.catalog,
        &mut tw.core.histories,
        &tw.core.startup,
        host,
    );
    let id = tw.spawn_vehicle(SpawnVehicleParams {
        kind,
        cab_dispatch: CabDispatchKind::PhysicsOnly,
        body,
        cab: Some(cab),
        car_type,
        resource_id: rid,
    });
    tw.core.vehicles.car_reset(
        id,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &tw.core.startup,
        host,
    );
    id
}

#[test]
fn lifecycle_reverse_active_order_and_all_six_seam_snapshots() {
    let mut host = MockVehHost::default();
    let mut tw = TruckWorld::new();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;

    let c1 = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        101,
        Vec3::ZERO,
    );
    let c2 = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        102,
        Vec3::new(10.0, 0.0, 0.0),
    );
    let c3 = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        103,
        Vec3::new(20.0, 0.0, 0.0),
    );

    // Reverse-insertion traversal matching `g_6ef1f8`.
    let active: Vec<TruckCarId> = tw.core.vehicles.iter_active().collect();
    assert_eq!(active, vec![c3, c2, c1]);
    assert_eq!(tw.core.vehicles.find_by_resource_id(102), Some(c2));

    // Oracle snapshot picks `mat1792` when `in_step_1440 != 0` and `cab.ramps[1].pos` for fuel.
    tw.attach_player_vehicle(c2, &mut host);
    let b2 = tw.core.vehicles.get(c2).unwrap().body;
    let cab2 = tw.core.vehicles.get(c2).unwrap().cab.unwrap();
    tw.core.fleet.get_mut(b2).unwrap().item.in_step_1440 = 1;
    tw.core.fleet.get_mut(b2).unwrap().item.mat1792 =
        Mat3x4::translation(Vec3::new(11.0, 22.0, 33.0));
    tw.core.cabs.get_mut(cab2).unwrap().wear.ramps[1].pos = 0.75;
    let ora = tw.oracle_player_car_snapshot();
    assert!(ora.has_car);
    assert_eq!(ora.pos, [11.0, 22.0, 33.0]);
    assert_eq!(ora.fuel, 0.75);

    // Water snapshot accepts surface kind `9` (in addition to `4`/`7`).
    tw.core.cabs.get_mut(cab2).unwrap().wheels.wheels[0]
        .query
        .material = Some(SurfaceMaterial {
        kind0: 1,
        kind1: 9,
        param_count: 0,
        params_bits: [0; 4],
    });
    let ws = tw.vehicle_water_snapshot(c2);
    assert!(ws.has_cab);
    assert_eq!(ws.wheel_water_surf, 9);

    // Debug row detects `is_copter` from `i9548 == 5`.
    tw.core.vehicles.get_mut(c3).unwrap().i9548 = 5;
    assert!(tw.vehicle_debug_row(c3).is_copter);
    assert!(!tw.vehicle_debug_row(c2).is_copter);

    // HUD lights, dash, and bullet snapshots.
    assert!(tw.vehicle_hud_lights_snapshot(c2).has_cab);
    assert!(tw.vehicle_dash_snapshot(c2).has_car);
    assert!(tw.vehicle_bullet_kinematics(c2).mass_3268 > 0.0);

    // Destroy bumps generation and invalidates stale handle.
    assert!(tw.destroy_vehicle(c2));
    assert!(!tw.core.vehicles.contains(c2));
    assert_eq!(tw.core.player_view.player_car, None);
    assert!(!tw.destroy_vehicle(c2));
}

#[test]
fn switch3_set_upgrade_switches_cab_seam_and_cargo_hold() {
    let mut host = MockVehHost::default();
    let mut tw = TruckWorld::new();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;
    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        200,
        Vec3::ZERO,
    );
    let cab_id = tw.core.vehicles.get(car).unwrap().cab.unwrap();

    // Configure 3 slots on all car & cab ramps (`count = 2`).
    for r in &mut tw.core.vehicles.get_mut(car).unwrap().ramps_21152 {
        r.set_range(0, 0.0, 1.0, 1.0);
        r.set_range(1, 0.0, 2.0, 1.0);
        r.set_range(2, 0.0, 4.0, 1.0);
        r.flags_48 = 2;
    }
    for r in &mut tw.core.cabs.get_mut(cab_id).unwrap().wear.ramps {
        r.set_range(0, 0.0, 1.0, 1.0);
        r.set_range(1, 0.0, 2.0, 1.0);
        r.set_range(2, 0.0, 4.0, 1.0);
        r.flags_48 = 0;
    }

    let mut vals = [0_i32; 19];
    vals[2] = 1; // -> `car.ramps_21152[5]` + `cab.engine.abs_fitted` (`DEV-011`)
    vals[9] = 2; // dual-pass `case 9` / `case 10` -> selects range 2 on `cab.ramps[2]`.
    vals[6] = 1; // -> `car.ramps_21152[0]`
    tw.core
        .vehicles
        .apply_upgrade_switches(car, &vals, &mut tw.core.cabs, &mut host);
    assert!(host.fatals.is_empty());
    assert_eq!(tw.core.cabs.get(cab_id).unwrap().wear.ramps[2].range, 2);
    assert_eq!(tw.core.vehicles.get(car).unwrap().ramps_21152[0].range, 1);
    assert_eq!(tw.core.vehicles.get(car).unwrap().ramps_21152[5].range, 1);
    assert!(tw.core.cabs.get(cab_id).unwrap().engine.abs_fitted);

    // Removing ABS clears `cab.engine.abs_fitted`.
    vals[2] = 0;
    tw.core
        .vehicles
        .apply_upgrade_switches(car, &vals, &mut tw.core.cabs, &mut host);
    assert_eq!(tw.core.vehicles.get(car).unwrap().ramps_21152[5].range, 0);
    assert!(!tw.core.cabs.get(cab_id).unwrap().engine.abs_fitted);

    // Out-of-range switch triggers fatal.
    let mut bad_ramp = ControlRamp::new();
    switch3_set(&mut bad_ramp, 3, &mut host);
    assert_eq!(host.fatals.len(), 1);

    // Cab seam helpers & bullet slot 10.
    tw.core
        .vehicles
        .claim_cab_for_player(car, &mut tw.core.cabs);
    assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.is_player_10048, 1);
    tw.core
        .vehicles
        .park_cab_for_service(car, &mut tw.core.cabs);
    assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 21);
    tw.core
        .vehicles
        .release_cab_for_ai_swap(car, true, &mut tw.core.cabs);
    assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 100);

    tw.core.cabs.get_mut(cab_id).unwrap().wheels.punctured_9920[2] = 1;
    assert_eq!(
        tw.core.vehicles.cab_puncture_mask(car, &tw.core.cabs),
        1 << 2
    );
    tw.core
        .vehicles
        .clear_cab_damage_and_punctures(car, true, &mut tw.core.cabs);
    assert_eq!(tw.core.vehicles.cab_puncture_mask(car, &tw.core.cabs), 0);

    tw.core
        .vehicles
        .record_bullet_hit(car, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(tw.core.vehicles.get(car).unwrap().hit_slots[10].active, 1);

    // Cargo hold fill/take.
    let rec = tw.core.catalog.types.records[0].clone();
    let hold = &mut tw.core.vehicles.get_mut(car).unwrap().cargo_hold;
    hold.init_from_type(&rec);
    hold.start(2.0, 5.0, 2.0);
    let (mut a, mut b) = (4.0_f32, 6.0_f32);
    assert_eq!(hold.tanks_fill(&mut a, &mut b), 0);
    let (mut ta, mut tb) = (0.0, 0.0);
    hold.take(0.5, &mut ta, &mut tb);
    assert!((ta - 2.0).abs() < 1e-5);
    assert!((tb - 3.0).abs() < 1e-5);
}

#[test]
fn working_order_uses_body_mat500_m8_hits_and_frame_step_work() {
    let mut host = MockVehHost::default();
    let mut tw = TruckWorld::new();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;
    seed_road(&mut tw);

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        301,
        Vec3::new(0.0, 50.0, 1.0),
    );
    let body = tw.core.vehicles.get(car).unwrap().body;
    let cab = tw.core.vehicles.get(car).unwrap().cab.unwrap();

    // Uprightness (`mat500.m[8]`): 1.0 -> working_order == 1.0; flipped (-1.0) -> 0.0.
    assert!((tw.core.vehicles.car_working_order(car, &tw.core.fleet) - 1.0).abs() < 1e-6);
    tw.core.fleet.get_mut(body).unwrap().item.mat500.m[8] = -1.0;
    assert_eq!(tw.core.vehicles.car_working_order(car, &tw.core.fleet), 0.0);
    tw.core.fleet.get_mut(body).unwrap().item.mat500.m[8] = 1.0;

    // `car_step` + `car_handle_event` + `car_take_contacts` (horn quirk clears 0x10000).
    host.events = vec![
        CarSceneEvent::SpeedLimit { speed_arg: 120 },
        CarSceneEvent::EdgeHold,
        CarSceneEvent::RopeStrip {
            a: Vec3::new(0.0, 0.0, 0.0),
            b: Vec3::new(0.0, 5.0, 0.0),
            width: 0.5,
        },
    ];
    let mut ai_host = NullAiHost::default();
    let (ok, flags) = tw.core.vehicles.car_step(
        car,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &mut tw.ai,
        &mut ai_host,
        &mut host,
    );
    assert!(ok);
    assert_ne!(flags & 32, 0);
    assert_eq!(tw.core.cabs.get(cab).unwrap().engine.patch_count_10704, 1);

    tw.core.cabs.get_mut(cab).unwrap().engine.rev_key_10010 = 2;
    tw.core.vehicles.car_take_contacts(
        car,
        false,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &mut tw.ai,
        &mut ai_host,
        &mut host,
    );
    assert_eq!(
        tw.core.vehicles.get(car).unwrap().net_flags_10164 & 0x10000,
        0
    );

    // `car_hit` applies directional damage and emits `SceneFxEvent::DebrisBurst`.
    tw.core.vehicles.car_hit(
        car,
        Vec3::new(0.0, 52.0, 1.0),
        Vec3::new(0.0, -50_000.0, 0.0),
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &mut tw.ai,
        &mut ai_host,
        &mut host,
    );
    assert!(
        host.fx_events
            .iter()
            .any(|e| matches!(e, SceneFxEvent::DebrisBurst { .. }))
    );

    // `vehicle_frame_step` mode 5 syncs copter pose, and `car_place_on_road` succeeds.
    tw.core.vehicles.get_mut(car).unwrap().in_mode_10924 = 5;
    let cs = CopterSyncFrame {
        room: HostNodeHandle(1),
        mat: Mat3x4::translation(Vec3::new(1.0, 60.0, 10.0)),
        vel: Vec3::new(0.0, 15.0, 0.0),
        ang_vel: Vec3::ZERO,
    };
    tw.vehicle_frame_step(car, Some(cs), &mut ai_host, &mut host);
    assert_eq!(tw.core.fleet.get(body).unwrap().item.vel[1], 15.0);

    let place_res = tw.car_place_on_road(car, true, &mut ai_host, &mut host);
    assert_eq!(place_res, 0);
    assert!(host.fatals.is_empty());
}

#[test]
fn tractor_trailer_hitch_joint_solver_align_and_separation_unhitch() {
    let mut host = MockVehHost::default();
    let mut tw = TruckWorld::new();
    // Type 0: 4-wheel tractor; Type 1: 4-wheel trailer (`count_type` adds +1 virtual landing leg = 5).
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 2;
    seed_road(&mut tw);

    let tractor = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Tractor,
        0,
        401,
        Vec3::new(0.0, 40.0, 1.0),
    );
    let trailer = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Trailer,
        1,
        402,
        Vec3::new(0.0, 36.0, 1.0),
    );

    // `trailer_hitch_check` returns 0 when aligned and close, and 2 when reversed roles.
    assert_eq!(
        tw.core
            .vehicles
            .trailer_hitch_check(tractor, trailer, &tw.core.fleet, &tw.core.catalog),
        0
    );
    assert_eq!(
        tw.core
            .vehicles
            .trailer_hitch_check(trailer, tractor, &tw.core.fleet, &tw.core.catalog),
        2
    );

    // `find_trailer_taker` wakes and hitches `trailer` to `tractor`.
    let res = tw.core.vehicles.find_trailer_taker(
        tractor,
        1,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &tw.core.startup,
        &mut host,
    );
    assert_eq!(res, 0);
    assert_eq!(
        tw.core.vehicles.get(tractor).unwrap().hitch_partner,
        Some(trailer)
    );
    assert_eq!(
        tw.core.vehicles.get(trailer).unwrap().hitch_partner,
        Some(tractor)
    );

    // `body_pair_impulse`: non-singular asymmetric system across modes 0, 1, 2,
    // plus singular identity system returning inputs unchanged.
    let rot_r = Mat3x4::rotation_z(0.5);
    let req = ExactJointRequest {
        tractor_mass: 6000.0,
        trailer_mass: 9000.0,
        r_t: Vec3::new(0.2, -2.0, 0.5),
        r_r: Vec3::new(-0.3, 2.5, 0.4),
        vel_t: Vec3::new(0.0, 12.0, 0.0),
        vel_r: Vec3::new(0.0, 10.0, 0.0),
        spin_t: Vec3::new(0.0, 0.0, 100.0),
        spin_r: Vec3::ZERO,
        mat_t: Mat3x4::IDENTITY,
        mat_r: rot_r,
        inv_mat_t: Mat3x4::IDENTITY,
        inv_mat_r: rot_r.inverse(),
        inertia_t: Vec3::new(8_000.0, 12_000.0, 15_000.0),
        inertia_r: Vec3::new(14_000.0, 6_000.0, 19_000.0),
    };
    for mode in [0, 1, 2] {
        let resp = body_pair_impulse(&req, mode);
        assert!(resp.out_vel_t.x.is_finite() && resp.out_vel_t.y.is_finite());
        if mode == 2 {
            assert_eq!(resp.out_vel_r, Vec3::ZERO);
            assert_eq!(resp.out_spin_r, Vec3::ZERO);
        }
    }
    let singular_req = ExactJointRequest {
        tractor_mass: 6000.0,
        trailer_mass: 6000.0,
        r_t: Vec3::new(0.0, -2.0, 0.5),
        r_r: Vec3::new(0.0, 2.0, 0.5),
        vel_t: Vec3::new(0.0, 12.0, 0.0),
        vel_r: Vec3::new(0.0, 10.0, 0.0),
        spin_t: Vec3::ZERO,
        spin_r: Vec3::ZERO,
        mat_t: Mat3x4::IDENTITY,
        mat_r: Mat3x4::IDENTITY,
        inv_mat_t: Mat3x4::IDENTITY,
        inv_mat_r: Mat3x4::IDENTITY,
        inertia_t: Vec3::new(10_000.0, 10_000.0, 10_000.0),
        inertia_r: Vec3::new(10_000.0, 10_000.0, 10_000.0),
    };
    let sing_resp = body_pair_impulse(&singular_req, 2);
    assert_eq!(sing_resp.out_vel_t, singular_req.vel_t);
    assert_eq!(sing_resp.out_vel_r, singular_req.vel_r);

    // `hitch_align` triggers hard detach when relative yaw exceeds `3*pi/4`.
    let mut m1 = Mat3x4::IDENTITY;
    let mut m2 = Mat3x4::rotation_z(2.6);
    assert!(tw.core.vehicles.hitch_align(
        tractor,
        trailer,
        &mut m1,
        &mut m2,
        &tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &mut host,
    ));

    // `tractor_frame` runs mode 3 `CabFleet::solve_hitch` via `VehicleHitchBridge`,
    // then completes separation unhitch when `state_21892 == 1` and distance > 3.0m.
    let mut ai_host = NullAiHost::default();
    tw.tractor_frame(tractor, &mut ai_host, &mut host);
    assert_eq!(host.fatals, Vec::<String>::new());

    tw.core.vehicles.get_mut(tractor).unwrap().hitch.state_21892 = 1;
    let tl_body = tw.core.vehicles.get(trailer).unwrap().body;
    tw.core.fleet.set_frame(
        tl_body,
        HostNodeHandle(1),
        &Mat3x4::translation(Vec3::new(0.0, 10.0, 1.0)),
    );
    tw.tractor_frame(tractor, &mut ai_host, &mut host);
    assert_eq!(tw.core.vehicles.get(tractor).unwrap().hitch_partner, None);
    assert_eq!(tw.core.vehicles.get(trailer).unwrap().hitch_partner, None);
}

#[test]
fn default_ai_driver_host_reads_and_updates_truck_core_vehicles_directly() {
    let mut dhost = DefaultVehicleAiDriverHost::default();
    let mut tw = TruckWorld::new();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;
    seed_road(&mut tw);

    let car = spawn_full_vehicle(
        &mut tw,
        &mut dhost.inner,
        VehicleKind::Standard,
        0,
        501,
        Vec3::new(0.0, 80.0, 0.0),
    );
    tw.core.weather.state.hour = 23.0; // night -> turns on lights in `ai_car_frame`
    tw.core.vehicles.get_mut(car).unwrap().event29_pending = Some((0, 14.5));

    let ai_vid = AiVehicleId::from(car);
    assert_eq!(dhost.vehicle_by_resource_id(&tw.core, 501), Some(ai_vid));
    assert_eq!(dhost.iter_active_vehicles(&tw.core), vec![ai_vid]);

    let mut flags = 0u32;
    let mut ai_host = NullAiHost::default();
    let ran = ai_car_frame(
        &mut tw.core,
        &mut tw.ai,
        ai_vid,
        &mut flags,
        &mut ai_host,
        &mut dhost,
    );
    assert!(ran);
    assert_eq!(tw.core.vehicles.get(car).unwrap().sync.flags_20920, 1);
    let cab_id = tw.core.vehicles.get(car).unwrap().cab.unwrap();
    assert_eq!(
        tw.core.cabs.get(cab_id).unwrap().ai_driver.room_left_16560,
        14.5
    );
}

#[test]
fn regression_vehicle_hitch_pivot_add_mass_health_contacts_and_frame_step() {
    let mut host = MockVehHost::default();
    let mut tw = TruckWorld::new();
    let mut tr_rec = seed_truck_record(4, -2.0);
    tr_rec.susp_travel_748 = [0.6; 8];
    tr_rec.susp_min_716 = [0.1; 8];
    tr_rec.spare_wheel_mounts_520[0] = [-1.2, -3.5, 0.25];
    tr_rec.num_pts_a = 2;
    tr_rec.pts_a[0] = [-1.5, 2.0, 0.0];
    tr_rec.pts_a[1] = [1.5, -2.0, 0.0];
    tr_rec.num_pts_4 = 1;
    tr_rec.pts_4[0] = [0.2, 0.5, 0.1];
    tr_rec.total_wheel_count_2148 = 5; // 4 driven + 1 extra spare
    let mut tl_rec = seed_truck_record(4, -2.0);
    tl_rec.susp_travel_748 = [0.6; 8];
    tl_rec.susp_min_716 = [0.1; 8];
    tw.core.catalog.types.records.push(tr_rec);
    tw.core.catalog.types.records.push(tl_rec);
    tw.core.catalog.types.type_groups[0] = 2;
    seed_road(&mut tw);

    let tractor = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Tractor,
        0,
        601,
        Vec3::new(0.0, 40.0, 1.0),
    );
    let trailer = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Trailer,
        1,
        602,
        Vec3::new(0.0, 36.0, 1.0),
    );

    // 1. `car_reset` reads `spare_wheel_mounts_520`, fills `susp_travel_10584`, and computes
    //    `radius_3280` from `pts_a`/`pts_b` (`(1.5 - -1.5)*0.5 = 1.5`), NOT `pts_4`.
    {
        let v = tw.core.vehicles.get(tractor).unwrap();
        assert_eq!(v.extra_wheel_pos_10616[0], Vec3::new(-1.2, -3.5, 0.25));
        assert!((v.susp_travel_10584[0] - 0.5).abs() < 1e-5);
        assert!((v.susp_travel_10584[4] - 0.5).abs() < 1e-5);
        assert!(v.rest_height_21048.abs() > 0.1);
        let b = tw.core.fleet.get(v.body).unwrap();
        assert!((b.item.radius_3280 - 1.5).abs() < 1e-5);
    }

    // 2. `car_add_mass` is idempotent on `first_pts` / `active_pts` (no compounding drift).
    let tr_body = tw.core.vehicles.get(tractor).unwrap().body;
    let pts_before = tw.core.fleet.get(tr_body).unwrap().first_pts.clone();
    let active_before = tw.core.fleet.get(tr_body).unwrap().active_pts.clone();
    for _ in 0..3 {
        let _ = tw.core.vehicles.car_add_mass(
            tractor,
            1000.0,
            Vec3::new(0.0, 1.0, 0.5),
            &mut tw.core.fleet,
            &mut tw.core.cabs,
            &tw.core.catalog,
            &tw.core.startup,
            &mut host,
        );
    }
    let pts_after_1 = tw.core.fleet.get(tr_body).unwrap().first_pts.clone();
    let _ = tw.core.vehicles.car_add_mass(
        tractor,
        1000.0,
        Vec3::new(0.0, 1.0, 0.5),
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &tw.core.startup,
        &mut host,
    );
    let pts_after_2 = tw.core.fleet.get(tr_body).unwrap().first_pts.clone();
    assert_eq!(pts_after_1, pts_after_2);
    assert_ne!(pts_before, pts_after_1);
    assert_eq!(
        active_before.len(),
        tw.core.fleet.get(tr_body).unwrap().active_pts.len()
    );

    // 3. `hud_lights_snapshot.f15552` reads `cab.wear.wear_ramps[1].frac`.
    let tr_cab = tw.core.vehicles.get(tractor).unwrap().cab.unwrap();
    tw.core.cabs.get_mut(tr_cab).unwrap().wear.wear_ramps[1].frac = 0.725;
    assert!(
        (tw.core
            .vehicles
            .hud_lights_snapshot(tractor, &tw.core.cabs)
            .f15552
            - 0.725)
            .abs()
            < 1e-6
    );

    // 4. `car_handle_event(31)` produces retail quad winding `[a-s, a+s, b+s, b-s]`.
    let a = Vec3::new(0.0, 0.0, 0.0);
    let b = Vec3::new(0.0, 10.0, 0.0);
    assert_eq!(
        tw.core.vehicles.car_handle_event(
            tractor,
            CarSceneEvent::RopeStrip { a, b, width: 0.5 },
            &tw.core.fleet,
            &mut tw.core.cabs,
            &tw.core.catalog,
            &mut host,
        ),
        1
    );
    let q = tw.core.cabs.get(tr_cab).unwrap().engine.patch_quads_10496[0];
    // `dir = +Y`, `R_z(+pi/2) * +Y = (-1, 0, 0)` (in row-vector: `+X` or `-X`), `q[0]+q[1] == 2*a`, `q[2]+q[3] == 2*b`, `q[0]-a == q[3]-b`.
    assert!((q[0].x + q[1].x).abs() < 1e-5);
    assert!((q[0].x - q[3].x).abs() < 1e-5);
    assert!((q[1].x - q[2].x).abs() < 1e-5);

    // 5. Hitch tractor+trailer, verify `car_health_555500` sums (not averages) tractor + trailer.
    let h_tr = tw
        .core
        .vehicles
        .car_health_single(tractor, &tw.core.fleet, &tw.core.cabs);
    let h_tl = tw
        .core
        .vehicles
        .car_health_single(trailer, &tw.core.fleet, &tw.core.cabs);
    assert_eq!(
        tw.core.vehicles.find_trailer_taker(
            tractor,
            1,
            &mut tw.core.fleet,
            &mut tw.core.cabs,
            &tw.core.catalog,
            &tw.core.startup,
            &mut host,
        ),
        0
    );
    let h_sum = tw
        .core
        .vehicles
        .car_health_555500(tractor, &tw.core.fleet, &tw.core.cabs);
    assert!(
        (h_sum - (f64::from(h_tr as f32) + h_tl)).abs() < 1e-5,
        "h_sum={h_sum} h_tr={h_tr} h_tl={h_tl}"
    );

    // 6. `hitch_align` pivot invariance: rotating about `h1`/`h2` via `Mat3x4::look_at` keeps
    //    the world hitch pivot invariant instead of flinging bodies away.
    let (h1, h2) = tw
        .core
        .vehicles
        .hitch_anchors_local(tractor, trailer, &tw.core.fleet, &tw.core.catalog)
        .unwrap();
    let mut m1 = Mat3x4::translation(Vec3::new(10.0, 50.0, 1.0));
    let p_world_before = transform_point_mat(&m1, h1);
    let yaw_angle = 1.3_f32; // > yaw_lim (pi/3 ~= 1.047) and < 3*pi/4
    let mut m2 = Mat3x4::rotation_z(yaw_angle);
    let h2_rot = rotate_dir_mat(&m2, h2);
    m2.m[9] = p_world_before.x - h2_rot.x;
    m2.m[10] = p_world_before.y - h2_rot.y;
    m2.m[11] = p_world_before.z - h2_rot.z;
    let detached = tw.core.vehicles.hitch_align(
        tractor,
        trailer,
        &mut m1,
        &mut m2,
        &tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &mut host,
    );
    assert!(!detached);
    let p1_after = transform_point_mat(&m1, h1);
    let p2_after = transform_point_mat(&m2, h2);
    assert!(
        (p1_after - p_world_before).length() < 1e-3,
        "tractor hitch pivot drifted: before={p_world_before:?} after={p1_after:?}"
    );
    assert!(
        (p2_after - p_world_before).length() < 1e-3,
        "trailer hitch pivot drifted: before={p_world_before:?} after={p2_after:?}"
    );

    // 7. `vehicle_frame_step` (mode 1) sets `launch_speed_20964`, `speed_20960 = steer / (pi/4)`,
    //    `net_steer_10180 = (steer / (pi/4) * 127) as i8`, and `car_after_physics` uses integer hour `22.5 -> 22` (day).
    {
        let cab = tw.core.cabs.get_mut(tr_cab).unwrap();
        cab.snap.saved_fwd_speed_13104 = 24.5;
        cab.snap.saved_steer_13160 = QUARTER_PI_F32 * 0.5;
        cab.snap.skid_flag_15384 = 1;
    }
    {
        let v = tw.core.vehicles.get_mut(tractor).unwrap();
        v.in_mode_10924 = 1;
        v.sync_flags_20900 |= 64;
        v.not_towed_20936 = 0; // skip take_mode overwrite
    }
    let mut ai_host = NullAiHost::default();
    tw.vehicle_frame_step(tractor, None, &mut ai_host, &mut host);
    {
        let v = tw.core.vehicles.get(tractor).unwrap();
        assert!((v.launch_speed_20964 - 24.5).abs() < 1e-5);
        assert!(
            (v.speed_20960 - 0.5).abs() < 1e-4,
            "speed_20960={}",
            v.speed_20960
        );
        assert_eq!(v.net_steer_10180, 63);
        assert_ne!(v.net_flags_10164 & 0x8000, 0);
    }
    assert_eq!(tw.core.cabs.get(tr_cab).unwrap().snap.skid_flag_15384, 0);

    tw.core.weather.active_slot_present = true;
    tw.core.weather.state.hour = 22.5;
    tw.core.vehicles.car_after_physics(
        tractor,
        &mut tw.core.fleet,
        &tw.core.cabs,
        Some(&mut tw.core.copters),
        &tw.core.weather,
        &tw.ai,
        &mut ai_host,
        &mut host,
    );
    assert_eq!(
        tw.core
            .vehicles
            .get(tractor)
            .unwrap()
            .sync_lights_night_20916,
        0
    );
    tw.core.weather.state.hour = 23.0;
    tw.core.vehicles.car_after_physics(
        tractor,
        &mut tw.core.fleet,
        &tw.core.cabs,
        Some(&mut tw.core.copters),
        &tw.core.weather,
        &tw.ai,
        &mut ai_host,
        &mut host,
    );
    assert_eq!(
        tw.core
            .vehicles
            .get(tractor)
            .unwrap()
            .sync_lights_night_20916,
        1
    );
}

#[test]
fn pl1_setup_roundtrip_car_body_step_history_ring_and_car_query() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    let mut ai_host = NullAiHost::default();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        100_005,
        Vec3::new(0.0, 0.0, 1.0),
    );
    let cab = tw.core.vehicles.get(car).unwrap().cab.unwrap();

    // 1. 49-float `.pl1` setup round-trip (`car_apply_setup` <-> `car_get_state`),
    //    verifying exact bit-cast `9596` (`CargoHoldState::flag_40`) and all 35 cab settings.
    let mut vals = [0.0f32; 49];
    for (i, v) in vals.iter_mut().enumerate().take(9) {
        *v = 0.1 * (i as f32 + 1.0);
    }
    vals[9] = 0.25;
    vals[10] = 0.50;
    vals[11] = 0.75;
    vals[12] = 0.90;
    vals[13] = 42.5_f32;
    for (i, v) in vals[14..49].iter_mut().enumerate() {
        *v = (i as f32 + 1.0) * 0.02;
    }
    let n = tw.car_apply_setup(car, &vals);
    assert_eq!(n, 49);
    assert!(host.fatals.is_empty());
    assert_eq!(tw.core.vehicles.car_get_9596(car), 42.5);
    assert_eq!(
        tw.core.vehicles.get(car).unwrap().cargo_hold.state.flag_40,
        42.5_f32.to_bits() as i32
    );

    let st = tw
        .core
        .vehicles
        .car_get_state(car, &tw.core.fleet, &tw.core.cabs);
    assert!((st[0] - 0.1).abs() < 1e-6);
    assert!((st[9] - 0.25).abs() < 1e-6);
    assert!((st[12] - 0.90).abs() < 1e-6);
    assert_eq!(st[13], 42.5);
    assert!((st[14] - 0.02).abs() < 1e-6);
    assert!((st[48] - 0.70).abs() < 1e-6);

    // 2. `car_body_step` triggers `on_car_lamp_shadows` when `lamp_shadow_dirty_10580 != 0`
    //    and populates history ring (5-stable-sample mode-1 checkpoint vs immediate mode-2 checkpoint).
    {
        let v = tw.core.vehicles.get_mut(car).unwrap();
        v.lamp_shadow_dirty_10580 = 1;
        v.in_mode_10924 = 1;
        v.hist_interval_10928 = 0.1;
        v.hist_last_time_10932 = 0.0;
    }
    let mut lamp_shadow_hits = 0usize;
    for step in 0..6 {
        host.game_t = 10.0 + f64::from(step) * 0.5;
        if let Some(c) = tw.core.cabs.get_mut(cab) {
            c.snap.tipped_13124 = 0;
            c.snap.saved_any_airborne_13416 = 0;
            for w in &mut c.wheels.saved_wheels[..4] {
                w.touching = 1;
            }
        }
        if tw.car_body_step(car, &mut ai_host, &mut host) {
            lamp_shadow_hits += 1;
        }
    }
    assert_eq!(lamp_shadow_hits, 1);
    let v = tw.core.vehicles.get(car).unwrap();
    assert_eq!(v.lamp_shadow_dirty_10580, 0);
    assert_eq!(v.history_ring.head_10936, 6);
    assert_eq!(v.reset_room_20260, "room0");

    // Mode-2 immediate checkpoint
    {
        let v_mut = tw.core.vehicles.get_mut(car).unwrap();
        v_mut.in_mode_10924 = 2;
        v_mut.reset_room_20260.clear();
    }
    host.game_t = 20.0;
    tw.car_body_step(car, &mut ai_host, &mut host);
    assert_eq!(tw.core.vehicles.get(car).unwrap().reset_room_20260, "room0");

    // 3. `car_query` returns `Some(hit)` without inverting `mat4`
    let hit = tw
        .core
        .vehicles
        .car_query(car, &tw.core.fleet, &tw.core.cabs, &mut host);
    assert!(hit.is_some());
}

#[test]
fn resource_store_fx_place_objects_and_vehicle_destruct_copter_160b() {
    use openkor_formats::wire::truck::{PlacedObjRes160, SceneryCarRes156, VehicleResDesc300};

    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;

    let room1 = HostNodeHandle(1);
    let mod_new = HostNodeHandle(11);
    host.node_names.insert(room1, "r_highway".to_owned());
    host.node_names.insert(mod_new, "mod_b".to_owned());
    host.node_owners.insert(room1, mod_new);

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        100_010,
        Vec3::new(0.0, 0.0, 1.0),
    );
    tw.core.player_view.player_car = Some(car);

    // Seed existing 300B vehicle resource in `mod_a`
    let mut seed_desc = VehicleResDesc300 {
        type_and_variant: 0,
        ..Default::default()
    };
    seed_desc.room_name[..4].copy_from_slice(b"old0");
    host.resources.insert(
        100_010,
        ("mod_a".to_owned(), 100, seed_desc.to_bytes().to_vec()),
    );

    // Seed parked scenery body (`body_type_392 == 2 && slot_3568 == 1`) with 156B resource
    let sc_mat = Mat3x4::from_array([
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 12.0, 34.0, 56.0,
    ]);
    let sc_body = tw.core.fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::ParkedCar,
            room: room1,
            local_mat: sc_mat,
            resource_id: 200_005,
            ..SpawnMoverParams::default()
        },
        &mut tw.core.id_pool,
        &mut host,
    );
    if let Some(m) = tw.core.fleet.get_mut(sc_body) {
        m.item.body_type_392 = 2;
        m.scenery.slot_3568 = 1;
    }
    let sc_seed = SceneryCarRes156::default();
    host.resources.insert(
        200_005,
        ("mod_a".to_owned(), 200, sc_seed.to_bytes().to_vec()),
    );

    // 1. `fx_place_objects` rehomes player car from `mod_a` -> `mod_b` and patches scenery 156B
    tw.fx_place_objects(&mut host);
    assert_eq!(
        host.rehomes,
        vec![(100_010, "mod_a".to_owned(), "mod_b".to_owned())]
    );
    let (_, _, sc_raw) = host.resources.get(&200_005).expect("scenery updated");
    let sc_dec = SceneryCarRes156::decode_exact(sc_raw).expect("valid 156B");
    assert!((sc_dec.mat[9] - 12.0).abs() < 1e-6);
    assert_eq!(
        openkor_formats::cp1251::decode_cp1251(&sc_dec.room_name[..9]),
        "r_highway"
    );

    // 2. `eff_parked_car_store` writes exact 300B `VehicleResDesc300`
    tw.eff_parked_car_store(car, &mut host);
    let (_, _, parked_raw) = host.resources.get(&100_010).expect("parked stored");
    assert_eq!(parked_raw.len(), 300);

    // 3. Copter vehicle teardown writes `PlacedObjRes160` at `copter_res_id_20948 + 300_000`
    let cop_mat = Mat3x4::from_array([
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 99.0, 88.0, 77.0,
    ]);
    let copter_id = tw
        .core
        .copters
        .insert_for_test(crate::copter::PoliceCopter {
            room: room1,
            chase_radius_bits: 1_142_292_480, // 600.0f
            target: Some(car),
            m0: cop_mat,
            ..Default::default()
        });
    tw.core.vehicles.get_mut(car).unwrap().i9544 = 777;
    let c_body = tw.core.fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::VehicleBody,
            room: room1,
            local_mat: cop_mat,
            ..SpawnMoverParams::default()
        },
        &mut tw.core.id_pool,
        &mut host,
    );
    tw.core.fleet.get_mut(c_body).unwrap().item.i364 = 123;
    let c_car = tw.core.vehicles.spawn_copter_vehicle(
        c_body,
        copter_id,
        0,
        100_099,
        &mut tw.core.fleet,
        &tw.core.copters,
        &mut host,
    );
    tw.core.vehicles.get_mut(c_car).unwrap().copter_res_id_20948 = 42;
    assert!(tw.vehicle_destruct_full(c_car, &mut host));
    assert_eq!(tw.core.vehicles.globals.copter_cluster_ref_6ef1f0, 0);
    assert!(
        host.cluster_refs
            .contains(&(COPTER_CLUSTER_CAR_TYPE, 0, true))
    );
    assert!(
        host.cluster_refs
            .contains(&(COPTER_CLUSTER_CAR_TYPE, 0, false))
    );
    let (_, _, cop_raw) = host
        .resources
        .get(&300_042)
        .expect("copter 160B saved at res_id + 300_000");
    let cop_rec = PlacedObjRes160::decode_exact(cop_raw).expect("valid 160B");
    assert_eq!(cop_rec.param92, 1_142_292_480); // 600.0f
    assert_eq!(cop_rec.other_id, 777);
    assert_eq!(cop_rec.field16, 123);
    assert!((cop_rec.mat[9] - 99.0).abs() < 1e-6);

    // 4. Copter teardown with dynamic `host_node` owned by `"common"` must resolve
    //    the room's map cluster (or previous `mod_name`/`room_name` if room was unmounted)
    //    and keep `model_node` (`"k50"`), never `"common"` / `""` / `"copter_2"`.
    let common_cluster = HostNodeHandle(800);
    let dyn_host_node = HostNodeHandle(801);
    let k50_model_node = HostNodeHandle(802);
    let dead_room = HostNodeHandle::NULL;
    host.node_names.insert(common_cluster, "common".to_owned());
    host.node_owners.insert(dyn_host_node, common_cluster);
    host.node_names.insert(k50_model_node, "k50".to_owned());
    let mut prev_cop = PlacedObjRes160 {
        type_idx: 0,
        kind: 11,
        param92: 1_142_292_480,
        ..PlacedObjRes160::default()
    };
    prev_cop.room_name[..11].copy_from_slice(b"room_aq_008");
    prev_cop.obj_name[..3].copy_from_slice(b"k50");
    host.resources
        .insert(300_002, ("aq".to_owned(), 300, prev_cop.to_bytes()));

    let copter_id2 = tw
        .core
        .copters
        .insert_for_test(crate::copter::PoliceCopter {
            room: dead_room,
            chase_radius_bits: 1_142_292_480,
            m0: cop_mat,
            ..Default::default()
        });
    let c_body2 = tw.core.fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::VehicleBody,
            host_node: dyn_host_node,
            room: dead_room,
            local_mat: cop_mat,
            node_name: "copter_2".to_owned(),
            ..SpawnMoverParams::default()
        },
        &mut tw.core.id_pool,
        &mut host,
    );
    tw.core.fleet.get_mut(c_body2).unwrap().item.model_node = k50_model_node;
    let c_car2 = tw.core.vehicles.spawn_copter_vehicle(
        c_body2,
        copter_id2,
        0,
        300_002,
        &mut tw.core.fleet,
        &tw.core.copters,
        &mut host,
    );
    tw.core
        .vehicles
        .get_mut(c_car2)
        .unwrap()
        .copter_res_id_20948 = 2;
    assert!(tw.vehicle_destruct_full(c_car2, &mut host));
    let (saved_mod, _, saved_raw) = host.resources.get(&300_002).expect("300002 saved");
    assert_eq!(saved_mod, "aq");
    let saved_rec = PlacedObjRes160::decode_exact(saved_raw).expect("valid 160B");
    assert_eq!(&saved_rec.room_name[..11], b"room_aq_008");
    assert_eq!(&saved_rec.obj_name[..3], b"k50");
    assert_eq!(saved_rec.type_idx, 0);

    // 5. Same check with a LIVE room (`room1` in `"mod_b"`) while `host_node` is in `"common"`.
    let copter_id3 = tw
        .core
        .copters
        .insert_for_test(crate::copter::PoliceCopter {
            room: room1,
            chase_radius_bits: 1_142_292_480,
            m0: cop_mat,
            ..Default::default()
        });
    let c_body3 = tw.core.fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::VehicleBody,
            host_node: dyn_host_node,
            room: room1,
            local_mat: cop_mat,
            node_name: "copter_3".to_owned(),
            ..SpawnMoverParams::default()
        },
        &mut tw.core.id_pool,
        &mut host,
    );
    tw.core.fleet.get_mut(c_body3).unwrap().item.model_node = k50_model_node;
    let c_car3 = tw.core.vehicles.spawn_copter_vehicle(
        c_body3,
        copter_id3,
        0,
        300_003,
        &mut tw.core.fleet,
        &tw.core.copters,
        &mut host,
    );
    tw.core
        .vehicles
        .get_mut(c_car3)
        .unwrap()
        .copter_res_id_20948 = 3;
    assert!(tw.vehicle_destruct_full(c_car3, &mut host));
    let (saved_mod3, _, saved_raw3) = host.resources.get(&300_003).expect("300003 saved");
    assert_eq!(saved_mod3, "mod_b");
    let saved_rec3 = PlacedObjRes160::decode_exact(saved_raw3).expect("valid 160B");
    assert_eq!(&saved_rec3.room_name[..9], b"r_highway");
    assert_eq!(&saved_rec3.obj_name[..3], b"k50");
}

#[test]
fn service_screen_7_buttons_cargo_hold_tractor_and_look_at_sign() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;
    let room = HostNodeHandle(1);

    let tractor = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Tractor,
        0,
        100_020,
        Vec3::new(0.0, 0.0, 1.0),
    );
    let tr_body = tw.core.vehicles.get(tractor).unwrap().body;

    // Unhitched tractor CargoHold getter returns 0.0, and `car_set_9596` writes tractor's own hold
    assert_eq!(tw.core.vehicles.car_get_9596(tractor), 0.0);
    tw.core.vehicles.car_set_9596(tractor, 777.0_f32.to_bits());
    assert_eq!(
        tw.core
            .vehicles
            .get(tractor)
            .unwrap()
            .cargo_hold
            .state
            .flag_40,
        777.0_f32.to_bits() as i32
    );
    assert_eq!(tw.core.vehicles.car_get_9596(tractor), 0.0);

    // Hitch a trailer and verify `Car_PlusTrailer` + `Car_ThenTrailer` mutable amount threading
    let trailer = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Trailer,
        0,
        100_021,
        Vec3::new(0.0, -8.0, 1.0),
    );
    let tl_body = tw.core.vehicles.get(trailer).unwrap().body;
    tw.core.vehicles.get_mut(tractor).unwrap().hitch_partner = Some(trailer);
    tw.core.vehicles.get_mut(trailer).unwrap().hitch_partner = Some(tractor);
    tw.core.vehicles.car_set_9596(trailer, 999.0_f32.to_bits());
    assert_eq!(tw.core.vehicles.car_get_9596(tractor), 999.0);

    // Seed weights & body damage on both tractor and trailer -> button 5 (`Car_ControlSum9`)
    // queries both (`Car_PlusTrailer`) and threads mutable `amount` (`Car_ThenTrailer`).
    tw.core.vehicles.get_mut(tractor).unwrap().weights_10432[0] = 1.0;
    tw.core.vehicles.get_mut(trailer).unwrap().weights_10432[0] = 1.0;
    tw.core.fleet.get_mut(tr_body).unwrap().damage_slots[0]
        .progress
        .part = 0.4;
    tw.core.fleet.get_mut(tl_body).unwrap().damage_slots[0]
        .progress
        .part = 0.3;
    let q5 = tw.service_query(tractor, 5);
    assert!((q5 - 0.7).abs() < 1e-5, "q5={q5}");
    let mut budget = 0.5_f32;
    tw.service_repair(tractor, 5, &mut budget);
    assert!(budget < 0.5);

    // `Car_LookAtSign`: hit material kind0 = 77, kind1 = 7, normal = (0, -1, 0) -> side 1
    let hflag = HostNodeHandle(501);
    let flag = HostNodeHandle(502);
    host.named_nodes.insert("K_HFLAG_007".to_owned(), hflag);
    host.named_nodes.insert("K_FLAG_007".to_owned(), flag);
    host.look_at_hit = Some(SceneQueryHit {
        normal: Vec3::new(0.0, -1.0, 0.0),
        raw_flags: 1,
        material: Some(SurfaceMaterial {
            kind0: 77,
            kind1: 7,
            ..Default::default()
        }),
        ..SceneQueryHit::default()
    });
    tw.core
        .vehicles
        .get_mut(tractor)
        .unwrap()
        .look_at_node_10920 = room;
    tw.core
        .vehicles
        .car_look_at_sign(tractor, &tw.core.fleet, &mut host);
    assert!(host.switches.contains(&(hflag, 1)));
    assert!(host.switches.contains(&(flag, 1)));
}

#[test]
fn ai_queries_net_veh_in_get_message_dispatch_and_presentation_snapshots() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        100_055,
        Vec3::new(0.0, 0.0, 1.0),
    );
    let body = tw.core.vehicles.get(car).unwrap().body;
    tw.core.fleet.get_mut(body).unwrap().item.net_id_1188 = 77;
    let pl5 = PlayerId::new(5);
    tw.core.vehicles.get_mut(car).unwrap().player = Some(pl5);
    tw.core.player_view.player_car = Some(car);

    // 1. Direct AI-bridge queries (`Vehicle_Exists`, `Vehicle_Value4cd730` live + offline, `fallback_camera_player`)
    assert!(tw.vehicle_exists_by_res_id(100_055));
    assert!(!tw.vehicle_exists_by_res_id(999_999));
    let _ = tw.vehicle_value_by_res_id(100_055, &host);
    let mut offline_res = vec![0u8; 300];
    offline_res[244..248].copy_from_slice(&0.65_f32.to_le_bytes());
    host.resources
        .insert(100_088, ("mod0".to_owned(), 100, offline_res));
    assert!((tw.vehicle_value_by_res_id(100_088, &host) - 0.65).abs() < 1e-6);
    assert_eq!(tw.fallback_camera_player(), Some(pl5));

    // 2. `net_veh_in_get` unpack: `kind > 4` yields `kind_10176 = None`, `<= 4` yields `Some`,
    //    plus 3-bit dust, `lamp_dir.z = 1 - sqrt(x^2 + y^2)`, and gear/lamp nibbles.
    let hdr = NetVehInHeader {
        expected_non_player_size: 36,
        expected_player_size: 46,
        wheel_channels: 4,
        version_w20: 64,
        version_w22: 0,
        lamp_base_z: 1.0,
    };
    let mut pkt = [0u8; 46];
    pkt[0..4].copy_from_slice(&46_u32.to_le_bytes());
    pkt[4..8].copy_from_slice(&0x0000_0101_u32.to_le_bytes());
    pkt[8] = 5; // kind = 5 (> 4 => None)
    let u5 = tw
        .car_apply_settings(car, &hdr, &pkt, &mut host)
        .expect("valid 46B with kind > 4");
    assert_eq!(u5.kind_10176, None);

    pkt[8] = 2; // valid kind <= 4
    // Wheel 0: id=3, angle=0, dust=7 (bits 10..12 = 7 << 10 = 0x1c00)
    pkt[10] = 3;
    pkt[11..13].copy_from_slice(&0x1c00_u16.to_le_bytes());
    // Lamp 0 dir: x=127 (~1.0), y=0 -> z = 1 - sqrt(1^2 + 0^2) = 0.0
    // Offset: 10 + 4*3 + 1 (flags) + 4 (pos_z) = 27
    pkt[27] = 127;
    pkt[28] = 0;
    // Gear/lamp nibbles at offset 27 + 8 = 35
    pkt[35] = 0x3A; // gear=3, lamp_mask=10
    let unpacked = tw
        .car_apply_settings(car, &hdr, &pkt, &mut host)
        .expect("valid 46B");
    assert_eq!(unpacked.kind_10176, Some(2));
    assert_eq!(unpacked.mode_10168, 2);
    assert_eq!(unpacked.wheel_ids_10181[0], 3);
    assert!((unpacked.dust_rumble_10224[0] - 1.0).abs() < 1e-4);
    assert!((unpacked.lamp_dir_10332[0].z).abs() < 1e-4);
    assert_eq!(unpacked.gear_10272, 3);
    assert_eq!(unpacked.lamp_mask_10273, 10);

    // 3. `scene_obj_dispatch_command` -> `Car_OnMessage` (msg 8 command, msg 9 fatal OOB)
    let mut msg8 = Vec::new();
    msg8.extend_from_slice(&77i32.to_le_bytes());
    msg8.extend_from_slice(&8i32.to_le_bytes());
    msg8.extend_from_slice(&1i32.to_le_bytes());
    msg8.extend_from_slice(&42i32.to_le_bytes());
    assert!(tw.scene_obj_dispatch_command(120, 120, &msg8, &mut host));
    assert_eq!(tw.core.vehicles.get(car).unwrap().i9544, 42);

    let mut msg9_oob = Vec::new();
    msg9_oob.extend_from_slice(&77i32.to_le_bytes());
    msg9_oob.extend_from_slice(&9i32.to_le_bytes());
    msg9_oob.extend_from_slice(&21_880i32.to_le_bytes());
    msg9_oob.extend_from_slice(&4i32.to_le_bytes());
    msg9_oob.extend_from_slice(&0i32.to_le_bytes());
    assert!(tw.scene_obj_dispatch_command(120, 120, &msg9_oob, &mut host));
    assert_eq!(host.fatals.len(), 1);

    // 4. Presentation snapshots & sound event consumption
    tw.core.vehicles.set_lamp_flicker_phase(car, 2, 1.25);
    {
        let v = tw.core.vehicles.get_mut(car).unwrap();
        v.sync.player_dist_20952 = 0.45;
        v.hit_slots[0].active = 1;
        v.hit_slots[1].active = 1;
    }
    let draw_s = tw.vehicle_draw_snapshot(car, 0.05).expect("draw snap");
    assert_eq!(draw_s.car_type, 0);
    let lamp_s = tw.vehicle_lamp_snapshot(car).expect("lamp snap");
    assert!((lamp_s.lamp_flicker_phase[2] - 1.25).abs() < 1e-9);
    let snd_s = tw.vehicle_sound_snapshot(car).expect("sound snap");
    assert!((snd_s.player_dist_20952 - 0.45).abs() < 1e-6);
    assert_eq!(snd_s.hit_slots[0].active, 1);
    tw.consume_sound_frame_events(car, true, 0b01);
    let snd_after = tw.vehicle_sound_snapshot(car).expect("sound snap after");
    assert_eq!(snd_after.player_dist_20952, 0.0);
    assert_eq!(snd_after.hit_slots[0].active, 0);
    assert_eq!(snd_after.hit_slots[1].active, 1);
}

#[test]
fn regression_review_slot41_history_speed_net_non_player_flasher_and_reset_sane() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    let mut ai_host = NullAiHost::default();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;

    // 1. Finding #1: `car_hold_load_slot41` on tractor returns `2 * car_hold_load(trailer)` (NOT `value2`)
    let tractor = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Tractor,
        0,
        100_060,
        Vec3::new(0.0, 0.0, 1.0),
    );
    let trailer = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Trailer,
        0,
        100_061,
        Vec3::new(0.0, -8.0, 1.0),
    );
    tw.core.vehicles.get_mut(tractor).unwrap().hitch_partner = Some(trailer);
    tw.core.vehicles.get_mut(trailer).unwrap().hitch_partner = Some(tractor);
    {
        let tl = tw.core.vehicles.get_mut(trailer).unwrap();
        tl.cargo_hold.active_44 = 1;
        tl.cargo_hold.state.level2_24 = 7.5; // `car_hold_load`
        tl.cargo_hold.state.level1_36 = 99.0; // `car_hold_value2`
    }
    assert!((tw.core.vehicles.car_hold_load_slot41(tractor) - 15.0).abs() < 1e-6);

    // 2. Finding #2: `vehicle_record_history` uses `mat596.m[1,4,7]` (independent of Z translation `m[11]`)
    let tr_body = tw.core.vehicles.get(tractor).unwrap().body;
    {
        let b = tw.core.fleet.get_mut(tr_body).unwrap();
        b.item.mat596 =
            Mat3x4::from_array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 500.0]);
        b.item.vel = [2.0, 12.0, 3.0];
    }
    tw.core
        .vehicles
        .get_mut(tractor)
        .unwrap()
        .hist_last_time_10932 = 0.0;
    host.game_t = 5.0;
    tw.core
        .vehicles
        .vehicle_record_history(tractor, &tw.core.fleet, &tw.core.cabs, &mut host);
    let v = tw.core.vehicles.get(tractor).unwrap();
    let entry = &v.history_ring.entries[v.history_ring.head_10936];
    let recorded_spd = f32::from_bits(entry.d as u32);
    assert!(
        (recorded_spd - 12.0).abs() < 1e-5,
        "recorded_spd={recorded_spd}"
    );

    // 3. Finding #6: non-player `car_apply_settings` preserves `wear_20992` (`net_wear_10416`)
    //    and does NOT wipe persisted player-tail fields (`fuel_20988`, `rpm_20968`, `odo_20980`).
    {
        let v_mut = tw.core.vehicles.get_mut(tractor).unwrap();
        v_mut.net_wear_10416 = 0.77;
        v_mut.fuel_20988 = 0.88;
        v_mut.rpm_20968 = 1800.0;
        v_mut.odo_20980 = 4200.0;
    }
    let hdr = NetVehInHeader {
        expected_non_player_size: 36,
        expected_player_size: 46,
        wheel_channels: 4,
        version_w20: 36,
        version_w22: 0,
        lamp_base_z: 1.0,
    };
    let mut non_pl_pkt = [0u8; 36];
    non_pl_pkt[0..4].copy_from_slice(&36_u32.to_le_bytes());
    non_pl_pkt[4..8].copy_from_slice(&0x0000_0000_u32.to_le_bytes()); // bit 0 = 0 (non-player)
    non_pl_pkt[8] = 1;
    let u_np = tw
        .car_apply_settings(tractor, &hdr, &non_pl_pkt, &mut host)
        .expect("valid 36B non-player");
    assert!(!u_np.has_player_tail);
    let v_after = tw.core.vehicles.get(tractor).unwrap();
    assert!((v_after.wear_20992 - 0.77).abs() < 1e-6);
    assert!((v_after.fuel_20988 - 0.88).abs() < 1e-6);
    assert!((v_after.rpm_20968 - 1800.0).abs() < 1e-5);
    assert!((v_after.odo_20980 - 4200.0).abs() < 1e-5);

    // 4. Finding #9: `car_flasher_kick` mode 0 subtracts 1.0 from `vel.z`; mode 1 stops flasher (`state = 4`).
    tw.core
        .vehicles
        .get_mut(tractor)
        .unwrap()
        .effect_21568
        .state_10176 = 1;
    tw.core.fleet.get_mut(tr_body).unwrap().item.vel = [0.0, 0.0, 5.0];
    tw.core.vehicles.car_flasher_kick(
        tractor,
        Vec3::new(0.0, 1.0, 0.0),
        0,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &mut tw.ai,
        &mut ai_host,
        &mut host,
    );
    assert!((tw.core.fleet.get(tr_body).unwrap().item.vel[2] - 4.0).abs() < 1e-5);
    tw.core.vehicles.car_flasher_kick(
        tractor,
        Vec3::ZERO,
        1,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &mut tw.ai,
        &mut ai_host,
        &mut host,
    );
    assert_eq!(
        tw.core
            .vehicles
            .get(tractor)
            .unwrap()
            .effect_21568
            .state_10176,
        4
    );

    // 5. Finding #9: `car_reset_sane` clamps `vel > 100` to `50.0` (when saved_v also > 100) and fatals when both mats > 15000.
    {
        let b = tw.core.fleet.get_mut(tr_body).unwrap();
        b.item.mat500 = Mat3x4::translation(Vec3::new(20_000.0, 0.0, 0.0));
        b.item.mat548 = Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0));
        b.item.vel = [200.0, 0.0, 0.0];
        b.item.saved_vel_452 = [300.0, 0.0, 0.0];
    }
    tw.core.vehicles.car_reset_sane(
        tractor,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &mut tw.core.copters,
        &tw.core.catalog,
        &tw.core.startup,
        &mut host,
    );
    assert!(host.fatals.is_empty());
    assert!((tw.core.fleet.get(tr_body).unwrap().item.mat500.m[9] - 10.0).abs() < 1e-5);
    assert!((tw.core.fleet.get(tr_body).unwrap().item.vel[0] - 50.0).abs() < 1e-5);

    // 6. Finding #10: `car_on_message` fires `on_fatal` exactly ONCE on target ID mismatch.
    tw.core.fleet.get_mut(tr_body).unwrap().item.net_id_1188 = 10;
    let mut bad_msg = Vec::new();
    bad_msg.extend_from_slice(&999_i32.to_le_bytes());
    bad_msg.extend_from_slice(&8_i32.to_le_bytes());
    assert!(!tw.core.vehicles.car_on_message(
        tractor,
        &bad_msg,
        &mut tw.core.fleet,
        &tw.core.catalog,
        &mut host
    ));
    assert_eq!(host.fatals.len(), 1);
}

#[test]
fn cutover2_event29_gate_law_near_sync_and_effect_flash() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    let mut ai_host = NullAiHost::default();
    let mut rec = seed_truck_record(4, -2.0);
    rec.cam_lamp_vecs_1856[4] = [1.0, 2.0, 3.0];
    tw.core.catalog.types.records.push(rec);
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        100_001,
        Vec3::new(10.0, 20.0, 5.0),
    );
    let body = tw.core.vehicles.get(car).unwrap().body;
    let cop_car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        100_002,
        Vec3::new(12.0, 20.0, 5.0),
    );

    // 1. Two-slot event29 push & consume shift (`rec21876 = rec21872; rec21872 = new`):
    //    single push consumes cleanly; back-to-back push populates `rec21876` and blocks consume.
    tw.core.vehicles.push_event29(car, 0, 12.5);
    assert_eq!(tw.core.vehicles.consume_event29(car), Some(12.5));
    assert_eq!(tw.core.vehicles.consume_event29(car), None);
    tw.core.vehicles.push_event29(car, 0, 15.0);
    tw.core.vehicles.push_event29(car, 0, 18.0);
    assert_eq!(tw.core.vehicles.consume_event29(car), None);

    // 2. `fx_vehicle_near` matches police kind-5 car within 200 units and ignores distant/civilian cars.
    assert!(!tw.fx_vehicle_near(Vec3::new(10.5, 20.0, 5.0)));
    let cop_pl = PlayerId::new(2);
    let mut cop_player = openkor_ai::world::types::Player::new(cop_pl, "cop");
    cop_player.kind = 5;
    tw.ai.players.insert(cop_pl, cop_player);
    tw.core.vehicles.get_mut(cop_car).unwrap().player = Some(cop_pl);
    assert!(tw.fx_vehicle_near(Vec3::new(10.5, 20.0, 5.0)));
    assert!(!tw.fx_vehicle_near(Vec3::new(500.0, 500.0, 5.0)));

    // 3. `sync_car_model_and_type` updates both `car_models[0]` and `catalog.types.records[0]`.
    let model_rt = CarModelRuntime {
        cg_offset_800: Vec3::new(0.1, 0.2, 0.3),
        ..CarModelRuntime::default()
    };
    let mut mounts = [[0.0_f32; 3]; 8];
    mounts[0] = [1.5, 2.5, 3.5];
    tw.sync_car_model_and_type(0, model_rt, 4, 6, mounts, [[0.0; 3]; 8]);
    assert_eq!(
        tw.core.vehicles.car_models[0].cg_offset_800,
        Vec3::new(0.1, 0.2, 0.3)
    );
    assert_eq!(tw.core.catalog.types.records[0].wheel_count_2144, 4);
    assert_eq!(tw.core.catalog.types.records[0].total_wheel_count_2148, 6);
    assert_eq!(
        tw.core.catalog.types.records[0].wheel_mounts_424[0],
        [1.5, 2.5, 3.5]
    );

    // 4. `trigger_effect_flash` fires once per mode, computes world pos, and skips on repeat.
    {
        let b = tw.core.fleet.get_mut(body).unwrap();
        b.item.mat500 = Mat3x4::translation(Vec3::new(10.0, 20.0, 5.0));
        b.item.mat548 = b.item.mat500;
        b.item.mat692 = Mat3x4::IDENTITY;
    }
    let p = tw
        .core
        .vehicles
        .trigger_effect_flash(
            car,
            1,
            false,
            &mut tw.core.fleet,
            &mut tw.core.cabs,
            &tw.core.catalog,
        )
        .expect("first flash fires");
    assert!((p.x - 11.0).abs() < 1e-4);
    assert!((p.y - 22.0).abs() < 1e-4);
    assert!((p.z - 8.0).abs() < 1e-4);
    assert!(
        tw.core
            .vehicles
            .trigger_effect_flash(
                car,
                1,
                false,
                &mut tw.core.fleet,
                &mut tw.core.cabs,
                &tw.core.catalog,
            )
            .is_none()
    );

    // 5. Gate-pass `AiWorld` law bonus (`+6200.0`, `|= 32`) inside `car_body_step`.
    let pl = PlayerId::new(1);
    tw.ai
        .players
        .insert(pl, openkor_ai::world::types::Player::new(pl, "p"));
    tw.core.vehicles.get_mut(car).unwrap().player = Some(pl);
    tw.core.player_view.player_car = Some(car);
    {
        let b = tw.core.fleet.get_mut(body).unwrap();
        b.item.body_type_392 = 2;
        b.scenery.slot_3568 = 2;
        b.item.gate_bonus_hits = 2;
        b.item.net_slave_372 = 0;
        b.item.vel = [10.0, 0.0, 0.0];
    }
    let _ = tw.core.vehicles.car_body_step(
        car,
        Some(car),
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        Some(&mut tw.core.copters),
        &tw.core.catalog,
        &tw.core.weather,
        &mut tw.core.histories,
        &tw.core.startup,
        &mut tw.ai,
        &mut ai_host,
        &mut host,
    );
    let law = tw.ai.player_law(pl);
    assert!((law.cglt0.d0 - 12_400.0).abs() < 1e-6);
    assert_ne!(law.cglt0.i8 & 32, 0);
    assert_eq!(tw.core.fleet.get(body).unwrap().item.gate_bonus_hits, 0);
}

impl VehicleHost for DefaultVehicleAiDriverHost {}

#[test]
fn cutover2_review_tractor_detach_gate_bonus_and_road_overlap() {
    let mut dhost = DefaultVehicleAiDriverHost::default();
    let mut tw = TruckWorld::new();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 2;
    seed_road(&mut tw);

    let mut ai_host = NullAiHost::default();

    // 1. Coupled tractor detach drains `gate_bonus_hits` and unhitches cleanly when separated.
    let tractor = spawn_full_vehicle(
        &mut tw,
        &mut dhost.inner,
        VehicleKind::Tractor,
        0,
        602,
        Vec3::new(0.0, 80.0, 1.0),
    );
    let trailer = spawn_full_vehicle(
        &mut tw,
        &mut dhost.inner,
        VehicleKind::Trailer,
        1,
        603,
        Vec3::new(0.0, 76.0, 1.0),
    );
    let pl = PlayerId::new(9);
    tw.ai
        .players
        .insert(pl, openkor_ai::world::types::Player::new(pl, "tr"));
    tw.core.vehicles.get_mut(tractor).unwrap().player = Some(pl);
    tw.core.player_view.player_car = Some(tractor);
    tw.core.vehicles.get_mut(tractor).unwrap().hitch_partner = Some(trailer);
    tw.core.vehicles.get_mut(tractor).unwrap().hitch.state_21892 = 1;
    tw.core.vehicles.get_mut(trailer).unwrap().hitch_partner = Some(tractor);
    let tr_body = tw.core.vehicles.get(tractor).unwrap().body;
    let tl_body = tw.core.vehicles.get(trailer).unwrap().body;
    {
        let b = tw.core.fleet.get_mut(tr_body).unwrap();
        b.item.body_type_392 = 2;
        b.scenery.slot_3568 = 2;
        b.item.gate_bonus_hits = 1;
    }
    // Separate tractor and trailer far enough that `!bodies_pair` holds and triggers unhitch.
    tw.core.fleet.set_frame(
        tl_body,
        HostNodeHandle(1),
        &Mat3x4::translation(Vec3::new(40.0, 40.0, 1.0)),
    );
    tw.tractor_frame_with_driver(tractor, &mut ai_host, &mut dhost);
    assert_eq!(tw.core.vehicles.get(tractor).unwrap().hitch_partner, None);
    assert_eq!(tw.core.vehicles.get(trailer).unwrap().hitch_partner, None);
    assert!((tw.ai.player_law(pl).cglt0.d0 - 6200.0).abs() < 1e-6);
    assert_eq!(tw.core.fleet.get(tr_body).unwrap().item.gate_bonus_hits, 0);

    // 2. `car_place_on_road` skips a candidate slot overlapping another live mover.
    let ai_car = spawn_full_vehicle(
        &mut tw,
        &mut dhost.inner,
        VehicleKind::Tractor,
        0,
        601,
        Vec3::new(0.0, 50.0, 1.0),
    );
    let blocker = tw.core.fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::RigidBody,
            room: HostNodeHandle(1),
            local_mat: Mat3x4::translation(Vec3::new(0.0, 50.0, 1.0)),
            net_id: 604,
            ..SpawnMoverParams::default()
        },
        &mut tw.core.id_pool,
        &mut dhost.inner,
    );
    if let Some(bb) = tw.core.fleet.get_mut(blocker) {
        bb.item.mat500 = Mat3x4::translation(Vec3::new(0.0, 50.0, 1.0));
        bb.item.mat692 = Mat3x4::IDENTITY;
        bb.item.radius_3280 = 4.0;
    }
    let place_res = tw.car_place_on_road(ai_car, false, &mut ai_host, &mut dhost.inner);
    assert_eq!(place_res, 0);
    assert!(dhost.inner.fatals.is_empty());
}

#[test]
fn model_cluster_refcount_tracks_sub_models_0_through_5() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;
    tw.core.vehicles.car_models[0].has_cluster_984 = [true; 6];

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Tractor,
        0,
        100_050,
        Vec3::new(0.0, 0.0, 1.0),
    );
    assert_eq!(host.cluster_refs, vec![(0, 0, true)]);
    // Switch paint cluster to sub_model 5 (the 6th slot) and verify 0->release, 5->acquire.
    tw.core
        .vehicles
        .car_set_view(car, 5, &tw.core.fleet, &mut host);
    assert_eq!(
        host.cluster_refs,
        vec![(0, 0, true), (0, 0, false), (0, 5, true)]
    );
    assert!(tw.vehicle_destruct_full(car, &mut host));
    assert_eq!(
        host.cluster_refs,
        vec![(0, 0, true), (0, 0, false), (0, 5, true), (0, 5, false)]
    );
}

#[test]
fn semitrailer_extra_axle_touches_ground_plane() {
    // Regression test for raised extra axle on 6-wheel semitrailers (`car_take_contacts`):
    // `vec3_plane_hit_t` takes `(plane_pt, plane_nrm, ray_orig, ray_dir)`.
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    let mut ai_host = NullAiHost::default();
    let rec = seed_truck_record(4, -2.0);
    tw.core.catalog.types.records.push(rec);
    tw.core.catalog.types.type_groups[0] = 1;

    let trailer = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Trailer,
        0,
        101_016,
        Vec3::new(10.0, 20.0, 1.0),
    );
    let cab_id = tw.core.vehicles.get(trailer).unwrap().cab.unwrap();
    {
        let v = tw.core.vehicles.get_mut(trailer).unwrap();
        v.wheel_count_10424 = 6;
        v.driven_wheels_10428 = 4;
        for k in 0..6 {
            v.susp_travel_10584[k] = 0.6;
            v.sync_wheel_comp_20740[k] = 0.0;
        }
        // Extra axle hub positions (wheels 4 and 5) in cab local space at z = 0.35 above chassis origin.
        v.extra_wheel_local_10712[0] = Vec3::new(-1.1, -3.5, 0.35);
        v.extra_wheel_local_10712[1] = Vec3::new(1.1, -3.5, 0.35);
    }
    {
        let c = tw.core.cabs.get_mut(cab_id).unwrap();
        let pose = Mat3x4::translation(Vec3::new(10.0, 20.0, 1.0));
        c.snap.mat10736 = pose;
        c.snap.mat10784 = pose.inverse();
        c.snap.water_drag_coeff_13492 = 0.5; // wheel radius
        // 4 driven wheels resting on flat road z = 0.45 (local z = -0.55).
        let contact_pts = [
            Vec3::new(8.9, 21.5, 0.45),
            Vec3::new(11.1, 21.5, 0.45),
            Vec3::new(8.9, 18.0, 0.45),
            Vec3::new(11.1, 18.0, 0.45),
        ];
        for (j, pt) in contact_pts.iter().enumerate() {
            c.wheels.saved_wheels[j].touching = 1;
            c.wheels.saved_wheels[j].point = *pt;
            c.wheels.saved_wheels[j].normal = Vec3::new(0.0, 0.0, 1.0);
        }
    }

    tw.core.vehicles.car_take_contacts(
        trailer,
        false,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &tw.core.catalog,
        &mut tw.ai,
        &mut ai_host,
        &mut host,
    );

    let v = tw.core.vehicles.get(trailer).unwrap();
    // Expected h = q.z (0.35) - radius (0.50) - local_hit_z (-0.55) = 0.40 (within [0, 0.6]).
    // With the swapped-argument bug, hit_pt landed at wrong z and clamped wheel_comp to 0.0 (lifted!).
    for (k, &comp) in v.sync_wheel_comp_20740.iter().enumerate().take(6).skip(4) {
        assert!(
            (comp - 0.40).abs() < 1e-4,
            "extra wheel {k} must sit on road plane (expected 0.40, got {comp})"
        );
    }
}

#[test]
fn copter_dirty_pose_kinematics_and_after_physics_sync_to_copter_manager() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    let mut ai_host = NullAiHost::default();
    let rec = seed_truck_record(4, -2.0);
    tw.core.catalog.types.records.push(rec);
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        200_001,
        Vec3::new(0.0, 0.0, 25.0),
    );
    let body = tw.core.vehicles.get(car).unwrap().body;
    let copter_id = tw
        .core
        .copters
        .insert_for_test(crate::copter::PoliceCopter {
            room: HostNodeHandle(1),
            m0: Mat3x4::translation(Vec3::new(0.0, 0.0, 25.0)),
            car_body: Some(body),
            ..Default::default()
        });
    {
        let v = tw.core.vehicles.get_mut(car).unwrap();
        v.cab = None;
        v.copter = Some(copter_id);
        v.in_mode_10924 = 5;
    }

    // Dirty pose, velocity, and spin from MoverFleet must propagate into CopterManager.
    let new_mat = Mat3x4::translation(Vec3::new(12.0, 34.0, 56.0));
    tw.core
        .fleet
        .set_position_v35(body, HostNodeHandle(42), &new_mat, &mut host);
    tw.core
        .fleet
        .set_velocity(body, [3.0, -4.0, 5.0], "copter_test", &mut host);
    tw.core
        .fleet
        .set_spin(body, [0.1, 0.2, -0.3], "copter_test", &mut host);
    tw.core.vehicles.sync_dirty_cab_poses(
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        Some(&mut tw.core.copters),
        &tw.core.catalog,
        &tw.core.startup,
        &mut host,
    );
    tw.core.vehicles.sync_dirty_cab_kinematics(
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        Some(&mut tw.core.copters),
        &mut host,
    );
    {
        let c = tw.core.copters.get(copter_id).unwrap();
        assert_eq!(c.room, HostNodeHandle(42));
        assert!((c.m0.m[9] - 12.0).abs() < 1e-5);
        assert!((c.vel.x - 3.0).abs() < 1e-5 && (c.vel.z - 5.0).abs() < 1e-5);
        assert!((c.ang_vel.z + 0.3).abs() < 1e-5);
        assert_eq!(c.flag_3488, 0);
    }

    // Collision (`flags_892 != 0`) in `car_after_physics` must set `copter.flag_3488 = 1`.
    tw.core.fleet.get_mut(body).unwrap().item.flags_892 = 1;
    tw.core.vehicles.car_after_physics(
        car,
        &mut tw.core.fleet,
        &tw.core.cabs,
        Some(&mut tw.core.copters),
        &tw.core.weather,
        &tw.ai,
        &mut ai_host,
        &mut host,
    );
    assert_eq!(tw.core.copters.get(copter_id).unwrap().flag_3488, 1);
}

#[test]
fn police_sync_and_after_physics_activate_roof_siren_and_beacon() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    let mut ai_host = NullAiHost::default();
    let rec = seed_truck_record(4, -2.0);
    tw.core.catalog.types.records.push(rec);
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        200_002,
        Vec3::new(0.0, 0.0, 1.0),
    );
    tw.core.vehicles.car_models[0].siren_switch_1064 = HostNodeHandle(777);
    tw.core.vehicles.get_mut(car).unwrap().cop_kind_21880 = 5;

    let mut sync = tw.core.vehicles.get(car).unwrap().sync;
    sync.cop_shot_21924 = 1;
    tw.core.vehicles.update_ai_vehicle_sync(car, sync);
    assert_eq!(tw.core.vehicles.get(car).unwrap().sync_siren_20924, 1);

    tw.core.vehicles.car_after_physics(
        car,
        &mut tw.core.fleet,
        &tw.core.cabs,
        Some(&mut tw.core.copters),
        &tw.core.weather,
        &tw.ai,
        &mut ai_host,
        &mut host,
    );
    let v = tw.core.vehicles.get(car).unwrap();
    assert_eq!(v.siren_active_20520, 1);
    assert!(v.siren_phase_20512.is_finite());
    assert!(v.beacon_angle_20516.is_finite());
}

#[test]
fn car_effect_start_records_game_time_and_guards_reentry() {
    let mut eff = CarEffectState::default();
    eff.start(12.5, 42.25);
    assert_eq!(eff.state_10176, 1);
    assert_eq!(eff.timer_4, 42.25);
    assert!((eff.burn_scale_28 - 12.7).abs() < 1e-5);
    // Re-entry while active must not overwrite `timer_4` or `burn_scale_28`.
    eff.start(99.0, 100.0);
    assert_eq!(eff.state_10176, 1);
    assert_eq!(eff.timer_4, 42.25);
    assert!((eff.burn_scale_28 - 12.7).abs() < 1e-5);
    // `step_light` computes elapsed time (`now - timer_4`), keeping curve at t=0 on start frame.
    eff.step_light(42.25, 30.0);
    assert!((eff.elapsed_8 - 0.0).abs() < 1e-6);
    let (_, out0, _) = eff.curve();
    assert!(
        (out0 - 0.6).abs() < 1e-6,
        "curve at elapsed=0 must equal base 0.6 (below flash threshold), got {out0}"
    );
    eff.step_light(73.0, 30.0);
    assert_eq!(eff.state_10176, 3);
}

#[test]
fn car_reset_binds_headlight_and_horn_switches_into_draw_snapshot() {
    let mut host = MockVehHost::default();
    host.named_nodes
        .insert("HeadLightKey".to_string(), HostNodeHandle(0xBEEF_2050));
    host.named_nodes
        .insert("HornKey".to_string(), HostNodeHandle(0xBEEF_2054));

    let mut tw = TruckWorld::new();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        200_099,
        Vec3::new(0.0, 0.0, 1.0),
    );
    let snap = tw
        .core
        .vehicles
        .draw_snapshot(car, 0.016, &tw.core.fleet, &tw.core.cabs, &tw.ai)
        .unwrap();
    assert_eq!(snap.cab_light_switch, HostNodeHandle(0xBEEF_2050));
    assert_eq!(snap.extra_switch, HostNodeHandle(0xBEEF_2054));
}

#[test]
fn engine_fire_requires_extinguisher_and_preserves_stop_time_on_end() {
    let mut host = MockVehHost::default();
    let mut tw = TruckWorld::new();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        200_100,
        Vec3::new(0.0, 0.0, 1.0),
    );
    tw.core
        .vehicles
        .get_mut(car)
        .unwrap()
        .effect_21568
        .start(40.0, 10.0);
    tw.core
        .vehicles
        .get_mut(car)
        .unwrap()
        .effect_21568
        .step_light(16.0, 30.0);

    // Without fire extinguisher (`ramps_21152[4].range == 0`), auto-extinguish (`keep = 0`)
    // must leave the fire burning instead of killing it at 5 s.
    assert_eq!(
        tw.core.vehicles.car_effect_end_at(car, 0, 16.0),
        (false, false)
    );
    assert_eq!(
        tw.core.vehicles.get(car).unwrap().effect_21568.state_10176,
        1
    );

    // Service/repair (`keep = 1`) through `car_effect_end` derives `now = timer_4 + elapsed_8`
    // so `stop_time_8` drives the full 5 s retail smoke fade (`state 4 -> 0`).
    assert_eq!(tw.core.vehicles.car_effect_end(car, 1), (true, false));
    let eff = &tw.core.vehicles.get(car).unwrap().effect_21568;
    assert_eq!(eff.state_10176, 4);
    assert!((eff.stop_time_8 - 16.0).abs() < 1e-4);

    // With an extinguisher (`range = 1, value = 1.0`), `keep = 0` extinguishes and reports empty.
    let v = tw.core.vehicles.get_mut(car).unwrap();
    v.effect_21568.reset();
    v.effect_21568.start(40.0, 20.0);
    v.ramps_21152[4].range = 1;
    v.ramps_21152[4].count = 1;
    v.ramps_21152[4].lo[0] = 0.0;
    v.ramps_21152[4].hi[0] = 1.0;
    v.ramps_21152[4].rate[0] = 1.0;
    v.ramps_21152[4].pos = 1.0;
    assert_eq!(
        tw.core.vehicles.car_effect_end_at(car, 0, 26.0),
        (true, true)
    );
    let eff = &tw.core.vehicles.get(car).unwrap().effect_21568;
    assert_eq!(eff.state_10176, 4);
    assert!((eff.stop_time_8 - 26.0).abs() < 1e-4);

    // DEV-008: `apply_player_upgrade_slots` restores persisted extinguisher charge stock (`d8`),
    // and recovers legacy retail `.pl1` saves where `dw0 == 1` with `d8 == 0.0` / `NaN` to full `1.0`.
    let mut slots = [openkor_ai::ServiceSlotWire::default(); 19];
    slots[12].dw0 = 1;
    slots[12].d8 = 0.5;
    tw.core
        .vehicles
        .apply_player_upgrade_slots(car, &slots, &mut tw.core.cabs, &mut host);
    let ramp4 = tw.core.vehicles.get(car).unwrap().ramps_21152[4];
    assert_eq!(ramp4.range, 1);
    assert!((ramp4.position() - 0.5).abs() < 1e-5);

    for legacy_stock in [0.0_f64, -0.25, f64::NAN] {
        slots[12].d8 = legacy_stock;
        tw.core
            .vehicles
            .apply_player_upgrade_slots(car, &slots, &mut tw.core.cabs, &mut host);
        let ramp4 = tw.core.vehicles.get(car).unwrap().ramps_21152[4];
        assert_eq!(ramp4.range, 1);
        assert!(
            (ramp4.position() - 1.0).abs() < 1e-5,
            "legacy stock {legacy_stock:?} must recover to full 1.0"
        );
    }
}

#[test]
fn steer_and_suspension_bytes_clamp_on_overshoot() {
    let mut host = MockVehHost::default();
    let mut tw = TruckWorld::new();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        200_200,
        Vec3::new(0.0, 0.0, 1.0),
    );
    let cab_id = tw.core.vehicles.get(car).unwrap().cab.unwrap();
    let travel = 0.5_f32;
    {
        let v = tw.core.vehicles.get_mut(car).unwrap();
        v.in_mode_10924 = 1;
        v.not_towed_20936 = 0;
        v.susp_travel_10584 = [travel; MAX_WHEELS];
    }
    {
        let cab = tw.core.cabs.get_mut(cab_id).unwrap();
        cab.snap.saved_steer_13160 = QUARTER_PI_F32 * 1.5;
        cab.snap.saved_spring_13128[0] = travel * 1.5;
        cab.snap.saved_spring_13128[1] = -travel * 0.5;
    }

    let mut ai_host = NullAiHost::default();
    tw.vehicle_frame_step(car, None, &mut ai_host, &mut host);
    {
        let v = tw.core.vehicles.get(car).unwrap();
        // Positive steer overshoot clamps to 127 instead of wrapping negative as `i8`.
        assert_eq!(v.net_steer_10180, 127);
        // Suspension compression above travel clamps to 255 (`wf.z - travel`), below 0 clamps to 0 (`wf.z`).
        assert!((v.wheel_mats_9652[0].m[11] - (-travel)).abs() < 1e-4);
        assert!(v.wheel_mats_9652[1].m[11].abs() < 1e-4);
    }

    // Negative steer overshoot clamps to -127 instead of wrapping positive as `i8`.
    tw.core.cabs.get_mut(cab_id).unwrap().snap.saved_steer_13160 = -QUARTER_PI_F32 * 1.5;
    tw.vehicle_frame_step(car, None, &mut ai_host, &mut host);
    assert_eq!(tw.core.vehicles.get(car).unwrap().net_steer_10180, -127);
}

#[test]
fn wheel_mud_spray_rotates_by_steered_wheel_flags() {
    let mut host = MockVehHost::default();
    let mut tw = TruckWorld::new();
    let mut rec = seed_truck_record(4, -2.0);
    // Non-standard axle layout: wheel 2 is steered, wheel 0 is unsteered.
    rec.wheel_steer_flags = [0, 0, 1, 0, 0, 0, 0, 0];
    tw.core.catalog.types.records.push(rec);
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        200_201,
        Vec3::new(0.0, 0.0, 1.0),
    );
    let cab_id = tw.core.vehicles.get(car).unwrap().cab.unwrap();
    let mud_mat = Some(crate::host::SurfaceMaterial {
        kind0: 1,
        kind1: 2,
        ..crate::host::SurfaceMaterial::default()
    });
    {
        let v = tw.core.vehicles.get_mut(car).unwrap();
        v.in_mode_10924 = 1;
        v.not_towed_20936 = 0;
        v.sync_flags_20900 |= 4;
        v.sync_wheel_flags_20864[0] = 1;
        v.sync_wheel_flags_20864[2] = 1;
    }
    {
        let cab = tw.core.cabs.get_mut(cab_id).unwrap();
        cab.snap.tipped_13124 = 0;
        cab.snap.saved_steer_13160 = 0.5_f32;
        cab.snap.saved_locked_13452[0] = 1;
        cab.snap.saved_locked_13452[2] = 1;
        cab.wheels.saved_wheels[0].touching = 1;
        cab.wheels.saved_wheels[0].point = Vec3::new(0.0, 0.0, 0.0);
        cab.wheels.saved_wheels[0].query.material = mud_mat;
        cab.wheels.saved_wheels[2].touching = 1;
        cab.wheels.saved_wheels[2].point = Vec3::new(2.0, 0.0, 0.0);
        cab.wheels.saved_wheels[2].query.material = mud_mat;
    }

    let mut ai_host = NullAiHost::default();
    tw.vehicle_frame_step(car, None, &mut ai_host, &mut host);

    assert_eq!(host.sprays.len(), 2, "expected sprays for wheels 0 and 2");
    let (pos0, dir0, _, _) = host.sprays[0];
    let (pos2, dir2, _, _) = host.sprays[1];
    assert!((pos0.x - 0.0).abs() < 1e-4);
    assert!((pos2.x - 2.0).abs() < 1e-4);
    // Wheel 0 is NOT steered -> spray stays body-aligned (x ~ 0, y ~ -1).
    assert!(
        dir0.x.abs() < 1e-4 && (dir0.y + 1.0).abs() < 1e-4,
        "unsteered wheel 0 spray must remain unrotated, got {dir0:?}"
    );
    // Wheel 2 IS steered by +0.5 rad -> spray yaw rotates by +0.5 rad (x ~ sin(0.5), y ~ -cos(0.5)).
    let expected_x = 0.5_f32.sin();
    let expected_y = -0.5_f32.cos();
    assert!(
        (dir2.x - expected_x).abs() < 1e-4 && (dir2.y - expected_y).abs() < 1e-4,
        "steered wheel 2 spray must rotate by steer angle, got {dir2:?} (expected x={expected_x}, y={expected_y})"
    );
}

#[test]
fn gas_station_fire_zone_recognizes_all_three_blown_pumps_in_station_frame() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    tw.core
        .catalog
        .types
        .records
        .push(seed_truck_record(4, -2.0));
    tw.core.catalog.types.type_groups[0] = 1;
    let station_origin = Vec3::new(500.0, -300.0, 10.0);
    let station_mat = Mat3x4::translation(station_origin);

    let spawn_at = |tw: &mut TruckWorld, host: &mut MockVehHost, res_id: i32, pos: Vec3| {
        let car = spawn_full_vehicle(tw, host, VehicleKind::Standard, 0, res_id, pos);
        let body_id = tw.core.vehicles.get(car).unwrap().body;
        tw.core.fleet.get_mut(body_id).unwrap().item.mat500 = Mat3x4::translation(pos);
        car
    };

    // Helper to step FireZone exposure in 0.1 s increments up to `duration_secs`.
    let step_fire_zone = |tw: &mut TruckWorld,
                          host: &mut MockVehHost,
                          car: TruckCarId,
                          mask: i32,
                          smat: Mat3x4,
                          duration_secs: f64| {
        let steps = (duration_secs / 0.1).round() as usize;
        let t0 = host.game_t + 10.0; // start after a fresh gap so exposure begins at 0
        for i in 0..=steps {
            host.game_t = t0 + i as f64 * 0.1;
            tw.core.vehicles.car_handle_event(
                car,
                CarSceneEvent::FireZone {
                    mask,
                    station_mat: smat,
                },
                &tw.core.fleet,
                &mut tw.core.cabs,
                &tw.core.catalog,
                host,
            );
        }
    };

    // Pump 0 burning (`mask = 0b00_00_01`, local `(-9, 1, 1)`): brief pass (1.0 s) must NOT ignite,
    // sustained dwell (2.1 s) within 2.5 m MUST ignite.
    let car_p0 = spawn_at(
        &mut tw,
        &mut host,
        200_300,
        station_origin + Vec3::new(-9.0, 2.0, 1.0),
    );
    step_fire_zone(&mut tw, &mut host, car_p0, 0b00_00_01, station_mat, 1.0);
    assert_eq!(
        tw.core
            .vehicles
            .get(car_p0)
            .unwrap()
            .effect_21568
            .state_10176,
        0,
        "brief 1.0s pass near burning pump 0 must not instantly ignite"
    );
    step_fire_zone(&mut tw, &mut host, car_p0, 0b00_00_01, station_mat, 2.1);
    assert_eq!(
        tw.core
            .vehicles
            .get(car_p0)
            .unwrap()
            .effect_21568
            .state_10176,
        1,
        "lingering >2.0s inside burning pump 0 flame zone must ignite vehicle"
    );

    // Pump 1 burning (`mask = 0b00_01_00`, local `(0, 1, 1)`) ignites lingering nearby vehicle.
    let car_p1 = spawn_at(
        &mut tw,
        &mut host,
        200_301,
        station_origin + Vec3::new(0.0, 2.5, 1.0),
    );
    step_fire_zone(&mut tw, &mut host, car_p1, 0b00_01_00, station_mat, 2.1);
    assert_eq!(
        tw.core
            .vehicles
            .get(car_p1)
            .unwrap()
            .effect_21568
            .state_10176,
        1,
        "burning pump 1 must ignite lingering nearby vehicle"
    );

    // Pump 2 burning (`mask = 0b01_00_00`, local `(8, 1, 1)`) on a 90° Z-rotated station.
    let rot_station_mat = Mat3x4::rotation_z(core::f32::consts::FRAC_PI_2).mul_mat(&station_mat);
    let rot_p2_world = transform_point_mat(&rot_station_mat, Vec3::new(8.0, 1.0, 1.0));
    assert!(
        (rot_p2_world.x - station_origin.x).abs() < 1.5
            && (rot_p2_world.y - station_origin.y).abs() > 7.5,
        "90-degree rotated pump 2 must move off X onto Y axis"
    );
    let car_p2 = spawn_at(
        &mut tw,
        &mut host,
        200_302,
        rot_p2_world + Vec3::new(1.0, 0.0, 0.0),
    );
    step_fire_zone(&mut tw, &mut host, car_p2, 0b01_00_00, rot_station_mat, 2.1);
    assert_eq!(
        tw.core
            .vehicles
            .get(car_p2)
            .unwrap()
            .effect_21568
            .state_10176,
        1,
        "burning pump 2 on rotated station must ignite lingering nearby vehicle"
    );

    // Burnt-out pump (`mask = 0b11_11_11`) or highway-lane vehicle (3.0 m away, outside 2.5 m radius)
    // must NOT ignite even after lingering > 2 s.
    let car_burnt = spawn_at(
        &mut tw,
        &mut host,
        200_303,
        station_origin + Vec3::new(-9.0, 1.0, 1.0),
    );
    step_fire_zone(&mut tw, &mut host, car_burnt, 0b11_11_11, station_mat, 2.5);
    assert_eq!(
        tw.core
            .vehicles
            .get(car_burnt)
            .unwrap()
            .effect_21568
            .state_10176,
        0,
        "burnt-out pumps must not ignite vehicle"
    );

    let car_far = spawn_at(
        &mut tw,
        &mut host,
        200_304,
        station_origin + Vec3::new(-9.0, -2.25, 1.0), // 3.25 m from pump at y=1.0 (highway lane)
    );
    step_fire_zone(&mut tw, &mut host, car_far, 0b00_00_01, station_mat, 3.0);
    assert_eq!(
        tw.core
            .vehicles
            .get(car_far)
            .unwrap()
            .effect_21568
            .state_10176,
        0,
        "vehicle on adjacent highway lane (> 2.5 m from burning pump) must not ignite"
    );

    // Overlapping twin gas stations (like retail `cc.b3d` stations 4033/4034): a second
    // non-burning FireZone event on the same tick (in either order) must NOT cancel the burning
    // station's dwell timer.
    let twin_mat = Mat3x4::translation(station_origin + Vec3::new(0.0, 29.0, 0.0));
    for (order_idx, burning_first) in [true, false].into_iter().enumerate() {
        let car_twin = spawn_at(
            &mut tw,
            &mut host,
            200_310 + order_idx as i32,
            station_origin + Vec3::new(-9.0, 2.0, 1.0),
        );
        let t0 = host.game_t + 10.0;
        for i in 0..=21 {
            host.game_t = t0 + i as f64 * 0.1;
            let events = if burning_first {
                [
                    CarSceneEvent::FireZone {
                        mask: 0b00_00_01,
                        station_mat,
                    },
                    CarSceneEvent::FireZone {
                        mask: 0,
                        station_mat: twin_mat,
                    },
                ]
            } else {
                [
                    CarSceneEvent::FireZone {
                        mask: 0,
                        station_mat: twin_mat,
                    },
                    CarSceneEvent::FireZone {
                        mask: 0b00_00_01,
                        station_mat,
                    },
                ]
            };
            for ev in events {
                tw.core.vehicles.car_handle_event(
                    car_twin,
                    ev,
                    &tw.core.fleet,
                    &mut tw.core.cabs,
                    &tw.core.catalog,
                    &mut host,
                );
            }
        }
        assert_eq!(
            tw.core
                .vehicles
                .get(car_twin)
                .unwrap()
                .effect_21568
                .state_10176,
            1,
            "overlapping non-burning twin station (burning_first={burning_first}) must not cancel ignition"
        );
    }
}

#[test]
fn dev052_overlap_shifted_syncs_cab_pose_without_contact_flags_and_clears_flag() {
    let mut tw = TruckWorld::new();
    let mut host = MockVehHost::default();
    let rec = seed_truck_record(4, -2.0);
    tw.core.catalog.types.records.push(rec);
    tw.core.catalog.types.type_groups[0] = 1;

    let car = spawn_full_vehicle(
        &mut tw,
        &mut host,
        VehicleKind::Standard,
        0,
        500_001,
        Vec3::new(0.0, 0.0, 2.0),
    );
    let (body, cab) = {
        let v = tw.core.vehicles.get_mut(car).unwrap();
        v.in_mode_10924 = 1;
        (v.body, v.cab.unwrap())
    };
    let initial_cab_x = tw.core.cabs.get(cab).unwrap().pose.mat16.m[9];

    // 1. With `flags_892 == 0` and `overlap_shifted == false`, `sync_dirty_cab_poses` leaves cab untouched.
    let unshifted_mat = Mat3x4::translation(Vec3::new(3.0, 0.0, 2.0));
    if let Some(b) = tw.core.fleet.get_mut(body) {
        b.item.flags_892 = 0;
        b.overlap_shifted = false;
    }
    tw.core
        .fleet
        .set_position_v35(body, HostNodeHandle(1), &unshifted_mat, &mut host);
    tw.core.vehicles.sync_dirty_cab_poses(
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        None,
        &tw.core.catalog,
        &tw.core.startup,
        &mut host,
    );
    assert!(
        (tw.core.cabs.get(cab).unwrap().pose.mat16.m[9] - initial_cab_x).abs() < 1e-4,
        "cab pose must not update when flags_892 == 0 and overlap_shifted == false"
    );

    // 2. With `flags_892 == 0` and `overlap_shifted == true`, `sync_dirty_cab_poses` pushes pose to CabFleet and clears flag.
    let shifted_mat_1 = Mat3x4::translation(Vec3::new(4.5, 0.0, 2.0));
    if let Some(b) = tw.core.fleet.get_mut(body) {
        b.item.flags_892 = 0;
        b.overlap_shifted = true;
    }
    tw.core
        .fleet
        .set_position_v35(body, HostNodeHandle(1), &shifted_mat_1, &mut host);
    tw.core.vehicles.sync_dirty_cab_poses(
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        None,
        &tw.core.catalog,
        &tw.core.startup,
        &mut host,
    );
    assert!(
        (tw.core.cabs.get(cab).unwrap().pose.mat16.m[9] - 4.5).abs() < 1e-3,
        "sync_dirty_cab_poses must forward overlap_shifted pose to CabFleet"
    );
    assert!(
        !tw.core.fleet.get(body).unwrap().overlap_shifted,
        "sync_dirty_cab_poses must clear overlap_shifted"
    );

    // 3. `car_54c8d0` also forwards `overlap_shifted == true` with `flags_892 == 0` and clears the flag.
    let shifted_mat_2 = Mat3x4::translation(Vec3::new(7.25, 0.0, 2.0));
    if let Some(b) = tw.core.fleet.get_mut(body) {
        b.item.flags_892 = 0;
        b.overlap_shifted = true;
    }
    tw.core.vehicles.car_54c8d0(
        car,
        HostNodeHandle(1),
        &shifted_mat_2,
        &mut tw.core.fleet,
        &mut tw.core.cabs,
        &mut tw.core.copters,
        &tw.core.catalog,
        &tw.core.startup,
        &mut host,
    );
    assert!(
        (tw.core.cabs.get(cab).unwrap().pose.mat16.m[9] - 7.25).abs() < 1e-3,
        "car_54c8d0 must forward overlap_shifted pose to CabFleet"
    );
    assert!(
        !tw.core.fleet.get(body).unwrap().overlap_shifted,
        "car_54c8d0 must clear overlap_shifted"
    );
}
