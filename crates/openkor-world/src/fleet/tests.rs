use crate::catalog::{CAR_MODEL_RECORD_SIZE, CarCatalog, CarModelCatalog, CarModelDesc};
use crate::host::{
    HostNodeHandle, SceneFxEvent, SceneHost, SceneKnockOverCmd, SceneQueryHit, SceneQueryKind,
    SharpPointMessage,
};
use crate::ids::{ModelId, MoverId, ObjectId};
use crate::moving_bodies::{ContactSample, DamageProgress, plane_set_with_point};
use crate::object_ids::ObjectIdPool;
use crate::scenery::scenery_car_res_key;
use openkor_math::{Mat3x4, Vec3};
use std::collections::BTreeMap;

use super::registry::*;
use super::sweeps::*;
use super::types::*;

#[derive(Default)]
struct MockSceneHost {
    game_t: f64,
    frame_dt: f64,
    mv_time: f64,
    mv_dt: f64,
    gravity: Vec3,
    restitution: f32,
    cam_mat: Mat3x4,
    net_guest: bool,
    local_mats: BTreeMap<u64, Mat3x4>,
    world_mats: BTreeMap<u64, Mat3x4>,
    parents: BTreeMap<u64, HostNodeHandle>,
    roots: BTreeMap<u64, HostNodeHandle>,
    names: BTreeMap<u64, String>,
    scene_hit: Option<SceneQueryHit>,
    hull_floor_z: Option<f32>,
    hull_always_hit: bool,
    last_query_kind: Option<SceneQueryKind>,
    room_out_of_world: bool,
    room_lookup_none: bool,
    fatals: Vec<String>,
    switches: Vec<(HostNodeHandle, i32, bool)>,
    fx_events: Vec<SceneFxEvent>,
    knock_overs: Vec<SceneKnockOverCmd>,
    applied_mats: Vec<(HostNodeHandle, Mat3x4)>,
}

impl MockSceneHost {
    fn standard() -> Self {
        Self {
            game_t: 100.0,
            frame_dt: 1.0 / 60.0,
            mv_time: 100.0,
            mv_dt: 1.0 / 60.0,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            restitution: 0.4,
            cam_mat: Mat3x4::IDENTITY,
            ..Self::default()
        }
    }
}

impl SceneHost for MockSceneHost {
    fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.roots.get(&node.0).copied().unwrap_or(node)
    }
    fn node_parent(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.parents
            .get(&node.0)
            .copied()
            .unwrap_or(HostNodeHandle::NULL)
    }
    fn node_name(&mut self, node: HostNodeHandle) -> Option<String> {
        self.names.get(&node.0).cloned()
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
        (
            (!self.room_lookup_none).then_some(room),
            self.room_out_of_world,
        )
    }
    fn node_get_local_matrix(&mut self, node: HostNodeHandle) -> Mat3x4 {
        self.local_mats
            .get(&node.0)
            .copied()
            .unwrap_or(Mat3x4::IDENTITY)
    }
    fn node_get_world_matrix(&mut self, node: HostNodeHandle) -> Mat3x4 {
        self.world_mats
            .get(&node.0)
            .copied()
            .unwrap_or(Mat3x4::IDENTITY)
    }
    fn node_apply_matrix(&mut self, node: HostNodeHandle, mat: Mat3x4, _checked: bool) {
        self.applied_mats.push((node, mat));
    }
    fn switch_select(&mut self, node: HostNodeHandle, idx: i32, checked: bool) {
        self.switches.push((node, idx, checked));
    }
    fn query_scene(
        &mut self,
        kind: SceneQueryKind,
        _skip: Option<MoverId>,
        _room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        _radius: f32,
    ) -> Option<SceneQueryHit> {
        self.last_query_kind = Some(kind);
        if kind == SceneQueryKind::HullScene
            && let Some(floor_z) = self.hull_floor_z
        {
            if self.hull_always_hit || (from.z > floor_z && to.z < floor_z) {
                return Some(SceneQueryHit {
                    point: Vec3::new(to.x, to.y, floor_z),
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    dir: to,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                });
            }
            return None;
        }
        self.scene_hit
    }
    fn game_time(&mut self) -> f64 {
        self.game_t
    }
    fn frame_time(&mut self) -> f64 {
        self.frame_dt
    }
    fn main_view_time(&mut self) -> f64 {
        self.mv_time
    }
    fn main_view_dt(&mut self) -> f64 {
        self.mv_dt
    }
    fn rng_i32(&mut self) -> i32 {
        16384
    }
    fn gravity(&self) -> Vec3 {
        self.gravity
    }
    fn restitution(&self) -> f32 {
        self.restitution
    }
    fn camera_matrix(&self) -> Mat3x4 {
        self.cam_mat
    }
    fn is_net_guest(&self) -> bool {
        self.net_guest
    }
    fn on_fx_event(&mut self, event: SceneFxEvent) {
        self.fx_events.push(event);
    }
    fn on_knock_over_node(&mut self, cmd: SceneKnockOverCmd) {
        self.knock_overs.push(cmd);
    }
    fn on_fatal(&mut self, msg: &str) {
        self.fatals.push(msg.to_owned());
    }
}

fn make_unit_cube_body(fleet: &mut MoverFleet, id: MoverId) {
    let pts = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    for p in pts {
        fleet.add_point(id, 0, p, 0);
    }
    let planes = [
        [1.0, 0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, -1.0],
        [0.0, -1.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, -1.0],
        [0.0, 0.0, -1.0, -1.0],
    ];
    {
        let b = fleet.get_mut(id).unwrap();
        b.local_planes = planes.into_iter().map(plane_set_with_point).collect();
        b.item.radius_3272 = 2.0;
        b.item.radius_3280 = 1.0;
    }
    fleet.update_planes(id);
}

fn test_catalog() -> CarCatalog {
    let mut raw = [0u8; CAR_MODEL_RECORD_SIZE];
    raw[..6].copy_from_slice(b"PBmwM5");
    raw[72..76].copy_from_slice(&1.0_f32.to_le_bytes());
    raw[88..92].copy_from_slice(&1.0_f32.to_le_bytes());
    raw[104..108].copy_from_slice(&1.0_f32.to_le_bytes());
    raw[168..172].copy_from_slice(&200.0_f32.to_le_bytes());
    raw[172..176].copy_from_slice(&250.0_f32.to_le_bytes());
    raw[176..180].copy_from_slice(&300.0_f32.to_le_bytes());
    raw[180..184].copy_from_slice(&0.5_f32.to_le_bytes());
    raw[192..196].copy_from_slice(&1200.0_f32.to_le_bytes());
    raw[196..200].copy_from_slice(&2.5_f32.to_le_bytes());
    raw[200..204].copy_from_slice(&0.3_f32.to_le_bytes());
    // 1 point A at (1, 2, -0.5), 1 plane z = -0.5 (normal [0,0,-1], d = -0.5)
    raw[204..208].copy_from_slice(&1.0_f32.to_le_bytes());
    raw[208..212].copy_from_slice(&2.0_f32.to_le_bytes());
    raw[212..216].copy_from_slice(&(-0.5_f32).to_le_bytes());
    raw[480..484].copy_from_slice(&1_i32.to_le_bytes()); // num_pts_a
    raw[536 + 8..536 + 12].copy_from_slice(&(-1.0_f32).to_le_bytes());
    raw[536 + 12..536 + 16].copy_from_slice(&(-0.5_f32).to_le_bytes());
    raw[856..860].copy_from_slice(&1_i32.to_le_bytes()); // num_planes
    raw[860..864].copy_from_slice(&3.0_f32.to_le_bytes()); // outer_radius
    raw[864..868].copy_from_slice(&1.0_f32.to_le_bytes()); // inner_radius

    let desc = CarModelDesc::from_wire_bytes(&raw).expect("valid model desc");
    let mut records = Vec::new();
    for _ in 0..13 {
        records.push(desc.clone());
    }
    CarCatalog {
        types: Default::default(),
        models: CarModelCatalog {
            obj_groups: [13, 0, 2, 4, 6, 8, 12, 13],
            records,
        },
    }
}

#[test]
fn lifecycle_lifo_order_non_compacting_slots6_and_id_recycling() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let p = |node: u64, name: &str| SpawnMoverParams {
        kind: MoverKind::RigidBody,
        host_node: HostNodeHandle(node),
        room: HostNodeHandle(10),
        node_name: name.to_owned(),
        ..SpawnMoverParams::default()
    };

    let m1 = fleet.spawn_body(&p(101, "A"), &mut ids, &mut host);
    let m2 = fleet.spawn_body(&p(102, "B"), &mut ids, &mut host);
    let m3 = fleet.spawn_body(&p(103, "C"), &mut ids, &mut host);
    assert!(host.fatals.is_empty());

    let rev: Vec<MoverId> = fleet.active_ids_rev().collect();
    assert_eq!(rev, vec![m3, m2, m1]);
    assert_eq!(fleet.find_by_host_node(HostNodeHandle(102)), Some(m2));
    assert_eq!(fleet.find_by_object_id(ObjectId::from_raw(100)), Some(m1));

    {
        let b1 = fleet.get_mut(m1).unwrap();
        b1.item.contact_slots[0] = Some(m2);
        b1.item.contact_slots[1] = Some(m3);
        b1.attached_body = Some(m2);
    }

    // Destroy m2: clears slot 0 in place WITHOUT shifting slot 1!
    assert!(fleet.destroy_body(m2, &mut ids));
    assert!(fleet.get(m2).is_none());
    assert!(!fleet.destroy_body(m2, &mut ids));
    let b1 = fleet.get(m1).unwrap();
    assert_eq!(b1.item.contact_slots[0], None);
    assert_eq!(b1.item.contact_slots[1], Some(m3));
    assert_eq!(b1.attached_body, None);

    let m4 = fleet.spawn_body(&p(104, "D"), &mut ids, &mut host);
    assert_eq!(m4.index(), m2.index());
    assert_ne!(m4.generation(), m2.generation());
    assert_eq!(fleet.get(m4).unwrap().item.object_id.raw(), 101);
    assert!(fleet.get(m2).is_none());
}

#[test]
fn init_moving_item_enforces_400_fatal_guard() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    for _ in 0..300 {
        let _ = ids.alloc();
    }
    let _ = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    assert!(
        host.fatals
            .iter()
            .any(|m| m.contains("Moving_Priority>=BEGIN_PRIOR"))
    );
}

#[test]
fn find_neighbours_sorts_6_nearest_and_skips_attached_body() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let me = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    let trailer = fleet.spawn_body(
        &SpawnMoverParams {
            local_mat: Mat3x4::translation(Vec3::new(1.0, 0.0, 0.0)),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    fleet.get_mut(me).unwrap().attached_body = Some(trailer);

    let mut others = Vec::new();
    for dist in [30.0_f32, 5.0, 20.0, 2.0, 50.0, 10.0, 15.0] {
        let o = fleet.spawn_body(
            &SpawnMoverParams {
                local_mat: Mat3x4::translation(Vec3::new(dist, 0.0, 0.0)),
                ..SpawnMoverParams::default()
            },
            &mut ids,
            &mut host,
        );
        others.push((dist, o));
    }

    fleet.find_neighbours(me);
    let b = fleet.get(me).unwrap();
    // Attached trailer at x=1.0 MUST be excluded; closest 6 sorted ascending by d^2: 2, 5, 10, 15, 20, 30.
    assert!(!b.item.contact_slots.contains(&Some(trailer)));
    assert_eq!(b.item.contact_slots[0], Some(others[3].1)); // dist 2 -> d^2 = 4
    assert_eq!(b.item.slot_dist_sq[0], 4.0);
    assert_eq!(b.item.contact_slots[1], Some(others[1].1)); // dist 5 -> d^2 = 25
    assert_eq!(b.item.contact_slots[5], Some(others[0].1)); // dist 30 -> d^2 = 900
    assert!(!b.item.contact_slots.contains(&Some(others[4].1))); // dist 50 evicted
}

#[test]
fn attached_in_reach_checks_sphere_proximity_and_stops_at_none() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let a = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    let far = fleet.spawn_body(
        &SpawnMoverParams {
            local_mat: Mat3x4::translation(Vec3::new(50.0, 0.0, 0.0)),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    let close = fleet.spawn_body(
        &SpawnMoverParams {
            local_mat: Mat3x4::translation(Vec3::new(1.0, 0.0, 0.0)),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    fleet.get_mut(a).unwrap().item.contact_slots[0] = Some(far);
    fleet.get_mut(a).unwrap().item.contact_slots[1] = Some(close);
    assert_eq!(fleet.attached_in_reach(a), Some(close));

    // Non-compacted None in slot 0 stops scan before reaching slot 1!
    fleet.get_mut(a).unwrap().item.contact_slots[0] = None;
    assert_eq!(fleet.attached_in_reach(a), None);
}

#[test]
fn set_contact_mode_sweeps_static_geometry_and_ignores_neighbor_vehicles() {
    // 1. Overlapping neighbor vehicles MUST NOT teleport a body when switching to mode 0.
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let a = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    let b_mat = Mat3x4::translation(Vec3::new(1.6, 0.0, 0.0));
    let b = fleet.spawn_body(
        &SpawnMoverParams {
            parent_mat: b_mat,
            local_mat: b_mat,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    make_unit_cube_body(&mut fleet, a);
    make_unit_cube_body(&mut fleet, b);
    fleet.add_point(a, 0, [1.0, 0.0, 0.0], 0);
    fleet.find_neighbours(a);
    assert_eq!(fleet.find_overlap(a), Some(b));

    fleet.get_mut(a).unwrap().contact_mode_3588 = 1;
    fleet.set_contact_mode(a, 0, &mut host);
    let pos_a = fleet.get(a).unwrap().pos536();
    assert_eq!(
        pos_a,
        [0.0, 0.0, 0.0],
        "neighbor vehicle overlap must not push body in set_contact_mode"
    );
    assert_eq!(fleet.get(a).unwrap().contact_mode_3588, 0);

    // 2. Static `HullScene` floor penetration (`z = 0.0`) pushes the body up out of the road
    //    and switches to mode 0 once clear.
    let mut floor_host = MockSceneHost::standard();
    floor_host.hull_floor_z = Some(0.0);
    let c_mat = Mat3x4::translation(Vec3::new(0.0, 0.0, 0.7));
    let c = fleet.spawn_body(
        &SpawnMoverParams {
            parent_mat: c_mat,
            local_mat: c_mat,
            room: HostNodeHandle(1),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut floor_host,
    );
    make_unit_cube_body(&mut fleet, c); // bottom corner at z = -1.0 -> world z = -0.3 (depth 0.3)
    fleet.get_mut(c).unwrap().contact_mode_3588 = 1;
    fleet.set_contact_mode(c, 0, &mut floor_host);
    let pos_c = fleet.get(c).unwrap().pos536();
    assert!(
        (pos_c[2] - 1.01).abs() < 1e-3,
        "expected push-out to z=1.01, got {pos_c:?}"
    );
    assert_eq!(fleet.get(c).unwrap().contact_mode_3588, 0);

    // 3. Persistent static embedding after 3 attempts reverts pose and keeps mode = 1.
    floor_host.hull_always_hit = true;
    fleet.get_mut(c).unwrap().contact_mode_3588 = 1;
    fleet.set_contact_mode(c, 0, &mut floor_host);
    let pos_c_reverted = fleet.get(c).unwrap().pos536();
    assert!(
        (pos_c_reverted[2] - 1.01).abs() < 1e-3,
        "expected revert to z=1.01, got {pos_c_reverted:?}"
    );
    assert_eq!(fleet.get(c).unwrap().contact_mode_3588, 1);
}

#[test]
fn portal_neighbor_hit_node_is_not_misclassified_as_moving_body() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    let id = fleet.spawn_body(
        &SpawnMoverParams {
            room: HostNodeHandle(1),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    {
        let b = fleet.get_mut(id).unwrap();
        b.contacts[0] = SceneQueryHit {
            point: Vec3::new(1.0, 2.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            hit_node: HostNodeHandle(42), // portal neighbor room (`pb104`), NOT a moving body
            hit_mover: None,
            raw_flags: 3,
            ..SceneQueryHit::default()
        };
        let infos = b.point_contact_infos();
        assert!(!infos[0].has_obj);
    }
}

#[test]
fn onto_plane_uses_ahead_axis_settles_hull_and_clamps_z_via_set_position() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let id = fleet.spawn_body(
        &SpawnMoverParams {
            host_node: HostNodeHandle(88),
            room: HostNodeHandle(1),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    // Empty planes early-return (no crash, no move).
    fleet.onto_plane(id, [0.0, 0.0, 5.0], [0.0, 0.0, 1.0], true, &mut host);
    assert_eq!(fleet.get(id).unwrap().pos536()[2], 0.0);

    make_unit_cube_body(&mut fleet, id);
    fleet.onto_plane(id, [0.0, 0.0, 5.0], [0.0, 0.0, 1.0], true, &mut host);
    // Cube bottom is at z=-1 local -> settled on z=5 plane with retail 0.01 clearance -> z=6.01.
    assert!((fleet.get(id).unwrap().pos536()[2] - 6.01).abs() < 1e-3);
    assert!(!host.applied_mats.is_empty());

    // SceneObj_SetPosition Z < -2000 clamp -> -1000 and zeroes vel/spin.
    fleet.set_velocity(id, [10.0, 0.0, -5.0], "pre-clamp", &mut host);
    fleet.set_position(
        id,
        HostNodeHandle(1),
        &Mat3x4::translation(Vec3::new(0.0, 0.0, -2500.0)),
        &mut host,
    );
    assert_eq!(fleet.get(id).unwrap().pos536()[2], -1000.0);
    assert_eq!(fleet.get(id).unwrap().item.vel, [0.0; 3]);
}

#[test]
fn flight_speeds_end_leg_reset_points_and_receive_hit_parity() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let id = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    {
        let b = fleet.get_mut(id).unwrap();
        b.item.flight_dt_1448 = 0.02;
        b.item.step_dt_1452 = 0.01;
        b.item.vel = [5.0, 0.0, 0.0];
        b.item.local_spin = [0.0, 0.0, 2.0];
    }
    fleet.flight_speeds(id);
    let b = fleet.get(id).unwrap();
    // step_dt_1452 preserved, spin_len_1444 written with spin length.
    assert_eq!(b.item.step_dt_1452, 0.01);
    assert!(b.item.spin_len_1444 > 0.0);

    // end_leg commits mat1696 when hist_idx <= max_hist + extra_hist, else reverts to mat548.
    fleet.get_mut(id).unwrap().item.mat1696 = Mat3x4::translation(Vec3::new(3.0, 4.0, 5.0));
    fleet.get_mut(id).unwrap().item.hist_idx_1432 = 1;
    assert!(!fleet.end_leg(id, &mut host));
    assert_eq!(fleet.get(id).unwrap().pos536(), [3.0, 4.0, 5.0]);
    assert_eq!(fleet.get(id).unwrap().item.mat3172.m[9], 3.0);

    fleet.save_state(id);
    assert_eq!(fleet.get(id).unwrap().item.saved_vel_452, [5.0, 0.0, 0.0]);
    fleet.get_mut(id).unwrap().item.hist_idx_1432 = 10;
    assert!(fleet.end_leg(id, &mut host));

    // reset_points clears flags & lifts mat1696 when hist_idx > 0 && (flags & 6) != 0.
    {
        let b = fleet.get_mut(id).unwrap();
        b.item.hist_idx_1432 = 1;
        b.item.hit_flags_1672 = 2;
        b.item.v1996 = [0.0, 0.0, 0.0];
        b.item.v2008 = [0.0, 0.0, 0.0];
        b.item.q1464 = SceneQueryHit {
            point: Vec3::new(0.0, 0.0, 1.0),
            normal: AXIS_Z,
            ..SceneQueryHit::default()
        };
    }
    fleet.reset_points(id, 2, &mut host);
    assert_eq!(fleet.get(id).unwrap().item.step_k_1456, 1.0);
    assert_eq!(fleet.get(id).unwrap().item.i1208, 0);

    // Box_ReceiveHit wakes state_1200 with upward hop & negates q912.normal.
    fleet.get_mut(id).unwrap().item.state_1200 = 0;
    fleet.set_velocity(id, [10.0, 0.0, 0.0], "pre-hit", &mut host);
    let hit = SceneQueryHit {
        point: Vec3::new(1.0, 0.0, 0.0),
        normal: Vec3::new(0.0, 0.0, 1.0),
        ..SceneQueryHit::default()
    };
    fleet.receive_hit(id, &hit, None, 1.0 / 60.0, &mut host);
    let b = fleet.get(id).unwrap();
    assert_eq!(b.item.state_1200, 1);
    assert!(b.item.vel[2] > 0.5);
    assert_eq!(b.item.q912.normal.z, -1.0);
    assert_ne!(b.item.flags_892 & 2, 0);
}

#[test]
fn world_checkpoint_is_xy_only_so_high_z_does_not_fatal() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    let id = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    // Retail World_CheckPoint ignores Z: vel.z = 500 must NOT trigger fatal!
    fleet.set_velocity(id, [10.0, -20.0, 500.0], "z-only", &mut host);
    assert!(host.fatals.is_empty());
    // XY > 150 DOES trigger fatal.
    fleet.set_velocity(id, [200.0, 0.0, 0.0], "xy-oob", &mut host);
    assert_eq!(host.fatals.len(), 1);
}

#[test]
fn frame_moving_item_keeps_unsoftened_spin_and_handles_carried_and_guest() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    let id = fleet.spawn_body(
        &SpawnMoverParams {
            host_node: HostNodeHandle(40),
            room: HostNodeHandle(1),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    fleet.get_mut(id).unwrap().item.world_spin = [0.0, 0.0, 8.0];
    host.net_guest = true;
    fleet.frame_moving_item(id, &mut host);
    // Fast spin (8.0 > 5.0) must NOT be softened by frame_moving_item!
    assert!((fleet.get(id).unwrap().item.local_spin[2] - 8.0).abs() < 1e-5);
    assert!((fleet.get(id).unwrap().item.world_spin[2] - 8.0).abs() < 1e-5);

    host.net_guest = false;
    host.mv_time = 105.0; // > creation_ts_808 + 1.0 -> timeout drag runs
    fleet.set_velocity(id, [2.0, 0.0, 0.0], "carry-test", &mut host);
    fleet.frame_moving_item(id, &mut host);
    assert!(fleet.get(id).unwrap().item.vel[0] < 2.0);
}

#[test]
fn knock_over_uses_parent_world_mat_probe_mat_c_and_ground_ray() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let sign_frame = HostNodeHandle(500);
    let parent = HostNodeHandle(501);
    host.parents.insert(sign_frame.0, parent);
    host.names.insert(sign_frame.0, "Sign01".to_owned());
    host.local_mats.insert(sign_frame.0, Mat3x4::IDENTITY);
    host.world_mats.insert(parent.0, Mat3x4::IDENTITY);

    let id = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    {
        let b = fleet.get_mut(id).unwrap();
        b.item.i1208 = 1;
        b.item.sign_frame = sign_frame;
        b.item.mass = 5000.0;
        b.item.vel = [25.0, 0.0, 0.0];
        b.item.hit_pt_1220 = [0.0, 0.0, 1.0];
        b.item.q912.point = Vec3::new(0.0, 0.0, 1.0);
    }
    let fell = fleet.knock_over(id, &mut host);
    assert_eq!(host.last_query_kind, Some(SceneQueryKind::GroundRay));
    assert!(!host.knock_overs.is_empty());
    assert_eq!(host.knock_overs[0].fell, fell);
}

#[test]
fn two_body_impulse_and_point_bounce_compose_cleanly() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let a = fleet.spawn_body(
        &SpawnMoverParams {
            local_mat: Mat3x4::translation(Vec3::new(-2.0, 0.0, 0.0)),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    let b = fleet.spawn_body(
        &SpawnMoverParams {
            local_mat: Mat3x4::translation(Vec3::new(2.0, 0.0, 0.0)),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    for id in [a, b] {
        let ent = fleet.get_mut(id).unwrap();
        ent.item.mass_3268 = 5000.0;
        ent.item.inertia_3288 = [2000.0; 3];
    }
    fleet.set_velocity(a, [10.0, 0.0, 0.0], "test", &mut host);
    fleet.set_velocity(b, [-10.0, 0.0, 0.0], "test", &mut host);

    assert!(!fleet.resolve_bodies_impulse(a, a, [0.0; 3], [1.0, 0.0, 0.0], &mut host));
    assert!(fleet.resolve_bodies_impulse(a, b, [0.0, 0.0, 0.2], [1.0, 0.0, 0.0], &mut host));
    assert!(fleet.get(a).unwrap().item.vel[0] < 0.0);
    assert!(fleet.get(b).unwrap().item.vel[0] > 0.0);

    let pre = fleet.get(a).unwrap().item.vel;
    fleet.point_bounce(a, [0.0, 0.0, -0.5], [0.0, 0.0, 1.0], &mut host);
    assert!(
        fleet.get(a).unwrap().item.vel != pre || fleet.get(a).unwrap().item.local_spin != [0.0; 3]
    );
    fleet.fixed_point_contact(b, [0.0, 0.0, -0.5], [0.0, 0.0, 1.0], &mut host);
    assert!(host.fatals.is_empty());
}

#[test]
fn step_moving_item_preserves_old_q912_rail_and_surface_response_precedence() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let id = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::ParkedCar,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    {
        let b = fleet.get_mut(id).unwrap();
        b.item.body_type_392 = 1;
        b.item.q912 = SceneQueryHit {
            point: Vec3::new(0.0, 0.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 0.9),
            material: Some(crate::host::SurfaceMaterial {
                kind0: 1,
                ..crate::host::SurfaceMaterial::default()
            }),
            ..SceneQueryHit::default()
        };
        b.item.q1464 = SceneQueryHit {
            query_radius: 0.75,
            point: Vec3::new(1.0, 0.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            ..SceneQueryHit::default()
        };
    }
    fleet.set_velocity(id, [5.0, 0.0, -4.0], "pre-step", &mut host);
    fleet.step_moving_item(id, 0, 0.5, &mut host);

    let b = fleet.get(id).unwrap();
    assert!(b.item.on_rail_1676);
    assert!(b.item.vel[2] > 0.0);
    assert!(host.fatals.is_empty());

    // Rail branch (fl & 4) uses q912.query_radius (0.75), not k (0.5).
    fleet.step_moving_item(id, 4, 0.1, &mut host);
    assert!((fleet.get(id).unwrap().pos536()[2] - 0.751).abs() < 0.05);
}

#[test]
fn parked_setup_scenery_hit_sr32_run_slave_guard_and_resource_pack_parity() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    let catalog = test_catalog();

    let id = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::TrashBox,
            host_node: HostNodeHandle(55),
            room: HostNodeHandle(7),
            node_name: "PBmwM5".to_owned(),
            resource_cluster_name: "road01".to_owned(),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    assert!(fleet.parked_setup(
        id,
        ModelId::from_catalog(12).unwrap(),
        3,
        &catalog,
        &mut host
    ));
    {
        let b = fleet.get_mut(id).unwrap();
        assert_eq!(b.item.mass, 1200.0);
        // SceneObj_57e030 sets all four radii to scale_f400 (model_param = 2.5).
        assert_eq!(b.item.radius_3272, 2.5);
        assert_eq!(b.item.radius_3276, 2.5);
        assert_eq!(b.item.radius_3280, 2.5);
        assert_eq!(b.item.radius_3284, 2.5);
        assert_eq!(b.first_pts.len(), 1);
        assert_eq!(b.planes.len(), 1);
        b.damage_slots = (0..4)
            .map(|s| DamageSlot {
                progress: DamageProgress {
                    step: 0,
                    max_step: 3,
                    part: 0.0,
                    rate: 1.0,
                },
                switch_node: HostNodeHandle(200 + s),
            })
            .collect();
    }

    // Per-entity net_slave_372 != 0 skips local scenery_hit damage!
    fleet.get_mut(id).unwrap().item.net_slave_372 = 1;
    assert!(!fleet.scenery_hit(id, [0.5, 0.5, 0.2], [50_000.0, 0.0, 0.0], &mut host));
    fleet.get_mut(id).unwrap().item.net_slave_372 = 0;

    assert!(fleet.scenery_hit(id, [0.5, 0.5, 0.2], [50_000.0, 0.0, 0.0], &mut host));
    assert!(!host.switches.is_empty());
    assert_eq!(host.fx_events.len(), 1);
    assert!(matches!(
        host.fx_events[0],
        SceneFxEvent::DebrisBurst { .. }
    ));

    // TrashBox_Run vs Scenery_Run (contact_mode_3588 cleared only on with_checks=true; Item_Rest runs).
    fleet.get_mut(id).unwrap().contact_mode_3588 = 1;
    fleet.scenery_run(id, &mut host);
    assert_eq!(fleet.get(id).unwrap().contact_mode_3588, 1);
    fleet.trash_box_run(id, &mut host);
    assert_eq!(fleet.get(id).unwrap().contact_mode_3588, 0);

    {
        let row = fleet.collision_slots.row_mut(12);
        row.present = [true, true, true, false, false];
        row.uses[0] = 1;
    }
    let sel = fleet.car_part_select(id, 0, 2).expect("select action");
    assert!(sel.changed);
    assert_eq!(sel.new_col, 2);
    assert!(sel.call_vcall10_new);
    let rel = fleet.part_release(id).expect("release action");
    assert!(rel.valid);
    assert!(rel.call_vcall9);

    // `slot_construct` initializes unseen rows with default present slots and refcounts 0->1->2->1->0.
    let prev_mid = fleet.get(id).unwrap().scenery.model_id;
    fleet.get_mut(id).unwrap().scenery.model_id = ModelId::from_catalog(15);
    let (r1, c1) = fleet.slot_construct(id).expect("slot construct 1");
    assert_eq!((r1, c1.col, c1.call_vcall10, c1.new_uses), (15, 0, true, 1));
    let (r2, c2) = fleet.slot_construct(id).expect("slot construct 2");
    assert_eq!(
        (r2, c2.col, c2.call_vcall10, c2.new_uses),
        (15, 0, false, 2)
    );
    let rel1 = fleet.part_release(id).expect("release 1");
    assert!(rel1.valid && !rel1.call_vcall9 && rel1.new_uses == 1);
    let rel2 = fleet.part_release(id).expect("release 2");
    assert!(rel2.valid && rel2.call_vcall9 && rel2.new_uses == 0);
    fleet.get_mut(id).unwrap().scenery.model_id = prev_mid;

    // net_slave_372 propagates into packed 156-byte snapshot (offset +8).
    fleet.get_mut(id).unwrap().item.net_slave_372 = 1;
    let scy_pack = fleet
        .pack_scenery_body_resource(id, "room_a", &catalog)
        .expect("scenery pack");
    assert!(scy_pack.only_if_existing);
    assert_eq!(
        i32::from_le_bytes(scy_pack.payload[8..12].try_into().unwrap()),
        1
    );

    assert!(fleet.car_set_model(
        id,
        ModelId::from_catalog(12).unwrap(),
        1,
        &catalog,
        &mut host
    ));
    assert_eq!(fleet.get(id).unwrap().item.radius_3280, 2.5);
    let pk_pack = fleet
        .pack_parked_car_resource(id, "room_a", &catalog)
        .expect("parked pack");
    assert!(!pk_pack.only_if_existing);
    assert_eq!(pk_pack.payload.len(), 156);
}

#[test]
fn settle_body_uses_q912_normal_and_flag_6f6568() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    host.scene_hit = Some(SceneQueryHit {
        point: Vec3::new(0.0, 0.0, 1.0),
        normal: Vec3::new(0.0, 0.0, 1.0),
        ..SceneQueryHit::default()
    });
    let id = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    fleet.race.flag_6f6568 = true;
    {
        let b = fleet.get_mut(id).unwrap();
        b.item.flags_1196 |= 2;
        b.item.flags_892 = 1;
        b.item.q912.normal = Vec3::new(0.0, 0.0, 0.9);
        b.item.vel = [0.0; 3];
        b.item.local_spin = [0.0; 3];
    }
    fleet.settle_body(id, &mut host);
    let b = fleet.get(id).unwrap();
    assert_ne!(b.item.flags_892 & 32, 0);
    assert_eq!(b.item.settled_1192, 1);

    // MovingItem_Settle rest path also commits via set_position.
    fleet.get_mut(id).unwrap().item.settled_1192 = 0;
    fleet.settle_moving_item(id, &mut host);
    assert_eq!(fleet.get(id).unwrap().item.settled_1192, 1);
}

#[test]
fn shape_sweep_sphere_outside_matches_scene_case1() {
    // Nearly-equal inside sphere -> returns `to` without Sh_Back.
    let (p, n) = shape_sweep_sphere_outside(
        Vec3::ZERO,
        2.0,
        2,
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(1.5, 0.0, 0.0),
        0.5,
    )
    .expect("inside nearly-equal should hit");
    assert!((p.x - 1.5).abs() < 1e-5);
    assert!((n.x - 1.0).abs() < 1e-5);

    // Swept hit from x=10 toward origin against sphere R=2 with sweep margin m=0.5:
    // R_total = 2.5 -> hit_p = (2.5, 0, 0), Sh_Back by m=0.5 along +X -> out_p = (2.0, 0, 0).
    let (p2, n2) = shape_sweep_sphere_outside(
        Vec3::ZERO,
        2.0,
        2,
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        0.5,
    )
    .expect("swept hit");
    assert!(
        (p2.x - 2.0).abs() < 1e-4,
        "expected Sh_Back x=2.0, got {}",
        p2.x
    );
    assert!((n2.x - 1.0).abs() < 1e-4);

    // Miss passing far above sphere.
    assert!(
        shape_sweep_sphere_outside(
            Vec3::ZERO,
            1.0,
            0,
            Vec3::new(-5.0, 0.0, 10.0),
            Vec3::new(5.0, 0.0, 10.0),
            0.0,
        )
        .is_none()
    );
}

#[test]
fn sweep_points_saturation_and_item_on_message_gates_and_signs() {
    struct GateHost {
        inner: MockSceneHost,
        gates: Vec<i32>,
        queued: Vec<(MoverId, i32)>,
    }
    impl SceneHost for GateHost {
        fn node_root(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_root(n)
        }
        fn node_parent(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_parent(n)
        }
        fn node_name(&mut self, n: HostNodeHandle) -> Option<String> {
            self.inner.node_name(n)
        }
        fn query_room_transition(
            &mut self,
            r: HostNodeHandle,
            a: Vec3,
            b: Vec3,
        ) -> Option<HostNodeHandle> {
            self.inner.query_room_transition(r, a, b)
        }
        fn lookup_room_with_flag(
            &mut self,
            r: HostNodeHandle,
            a: Vec3,
            b: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            self.inner.lookup_room_with_flag(r, a, b)
        }
        fn node_get_local_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_local_matrix(n)
        }
        fn node_get_world_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_world_matrix(n)
        }
        fn node_apply_matrix(&mut self, n: HostNodeHandle, m: Mat3x4, c: bool) {
            self.inner.node_apply_matrix(n, m, c)
        }
        fn switch_select(&mut self, n: HostNodeHandle, i: i32, c: bool) {
            self.inner.switch_select(n, i, c)
        }
        fn query_scene(
            &mut self,
            kind: SceneQueryKind,
            _skip: Option<MoverId>,
            _room: HostNodeHandle,
            _from: Vec3,
            to: Vec3,
            _radius: f32,
        ) -> Option<SceneQueryHit> {
            if kind == SceneQueryKind::HullScene {
                Some(SceneQueryHit {
                    point: Vec3::new(0.0, 0.0, 0.0),
                    normal: AXIS_Z,
                    dir: to,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                })
            } else {
                None
            }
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
        fn on_fx_event(&mut self, e: SceneFxEvent) {
            self.inner.on_fx_event(e)
        }
        fn on_knock_over_node(&mut self, c: SceneKnockOverCmd) {
            self.inner.on_knock_over_node(c)
        }
        fn on_fatal(&mut self, m: &str) {
            self.inner.on_fatal(m)
        }
        fn on_gate_passed(&mut self, _room: HostNodeHandle, _pos: Vec3, gate_slot: i32) -> bool {
            self.gates.push(gate_slot);
            true
        }
        fn on_queue_post_event_mover(&mut self, mover: MoverId, tag: i32) {
            self.queued.push((mover, tag));
        }
    }

    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = GateHost {
        inner: MockSceneHost::standard(),
        gates: Vec::new(),
        queued: Vec::new(),
    };
    let id = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    fleet.add_point(id, 0, [1.0, 0.0, -1.0], 0);
    fleet.add_point(id, 0, [-1.0, 0.0, -1.0], 0);

    // Pre-fill 62 slots -> only 1 more fits before CONTACT_SET_LIMIT (63) saturation.
    let mut cs = ContactSet::new();
    for _ in 0..62 {
        cs.push(
            ContactSample::default(),
            None,
            HostNodeHandle::NULL,
            None,
            Mat3x4::IDENTITY,
        );
    }
    let added = fleet.sweep_points(id, &Mat3x4::IDENTITY, &mut cs, 512, &mut host);
    assert_eq!(added, 1);
    assert_eq!(cs.len(), CONTACT_SET_LIMIT);
    assert_eq!(fleet.get(id).unwrap().first_cursor, 0);

    // Race gate k==3 ignored below 5.0 speed, triggers at >= 5.0.
    let gate_msg = SharpPointMessage {
        msg: 2,
        kind: 3,
        value_word: 1,
        target_handle: HostNodeHandle::NULL,
        text_pair: (String::new(), String::new()),
    };
    fleet.get_mut(id).unwrap().item.saved_vel_452 = [3.0, 0.0, 0.0];
    assert_eq!(
        fleet.item_on_message(
            id,
            &gate_msg,
            HostNodeHandle::NULL,
            HostNodeHandle::NULL,
            [0.0; 3],
            &mut host
        ),
        1
    );
    assert!(host.gates.is_empty());

    fleet.get_mut(id).unwrap().item.saved_vel_452 = [6.0, 0.0, 0.0];
    assert_eq!(
        fleet.item_on_message(
            id,
            &gate_msg,
            HostNodeHandle::NULL,
            HostNodeHandle::NULL,
            [0.0; 3],
            &mut host
        ),
        1
    );
    assert_eq!(host.gates, vec![1]);
    assert_eq!(fleet.get(id).unwrap().item.gate_bonus_hits, 1);

    // Box_ReceiveHitSet wakes sleeping item and posts event 1.
    fleet.get_mut(id).unwrap().item.state_1200 = 0;
    fleet.box_receive_hit_set(
        id,
        [0.0; 3],
        [0.0, 0.0, 1.0],
        None,
        0.016,
        [2.0, 0.0, 0.0],
        [0.0; 3],
        &mut host,
    );
    assert_eq!(fleet.get(id).unwrap().item.state_1200, 1);
    assert!(host.queued.iter().any(|&(m, t)| m == id && t == 1));

    // find_scenery_for_deliver matches 2xxxxx scenery key.
    let mut catalog = CarCatalog::default();
    catalog.types.type_groups = [0, 5, 10, 15, 20, 25, 30, 35];
    {
        let b = fleet.get_mut(id).unwrap();
        b.item.body_type_392 = 2;
        b.scenery.slot_3568 = 1;
        b.scenery.model_id = ModelId::from_catalog(2);
        b.scenery.parked_mode = 7;
    }
    let expected_key = scenery_car_res_key(2, 7, &[5, 10, 15, 20, 25, 30, 35]);
    assert_eq!(
        fleet.find_scenery_for_deliver(expected_key, None, &catalog),
        Some(id)
    );
    assert_eq!(
        fleet.find_scenery_for_deliver(100_007, None, &catalog),
        None
    );
}

#[test]
fn regression_review_sweeps_neighbours_run_steps_object_query_and_messages() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    host.frame_dt = 0.05;

    // 1. `item_point_contact` / `item_sphere_contact` use `[0, 0, 0]` end_pt on sphere-sweep
    //    so `share` is computed against retail `wq->d88 == [0,0,0]` rather than `to`.
    let sphere_body = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::PlainItem,
            room: HostNodeHandle(1),
            local_mat: Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)),
            net_id: 50,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    fleet.get_mut(sphere_body).unwrap().item.radius_3284 = 1.0;
    let mut cs = ContactSet::new();
    let n_pt = fleet.item_point_contact(
        [6.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        &mut cs,
        sphere_body,
        &mut host,
    );
    assert_eq!(n_pt, 1);
    assert_eq!(cs.len(), 1);
    // Retail `record_contact` denominator uses `end_pt - from = [0,0,0] - [6,0,0] = [-6,0,0]`,
    // hit point = [9,0,0], `dist(hit, from) = 3.0`, `share = 3.0 / 6.0 = 0.5`.
    assert!(
        (cs.samples[0].share - 0.5).abs() < 1e-4,
        "share={}",
        cs.samples[0].share
    );

    // 2. `box_point_contacts` fallback (`body_segment_contact`) + `body_neighbour_contacts` `break`
    let box_a = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::RigidBody,
            room: HostNodeHandle(1),
            local_mat: Mat3x4::translation(Vec3::new(0.0, 0.0, 0.0)),
            net_id: 51,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    let box_b = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::RigidBody,
            room: HostNodeHandle(1),
            local_mat: Mat3x4::translation(Vec3::new(1.5, 0.0, 0.0)),
            net_id: 52,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    make_unit_cube_body(&mut fleet, box_a);
    make_unit_cube_body(&mut fleet, box_b);
    fleet.get_mut(box_a).unwrap().item.contact_slots[0] = Some(box_b);
    fleet.get_mut(box_a).unwrap().item.slot_dist_sq[0] = 2.25;
    let mut nb_cs = ContactSet::new();
    let _ = fleet.body_neighbour_contacts(
        box_a,
        &Mat3x4::translation(Vec3::new(0.6, 0.0, 0.0)),
        &mut nb_cs,
        &mut host,
    );
    // Far neighbor (> d*d) breaks immediately with 0 contacts.
    fleet.get_mut(box_a).unwrap().item.slot_dist_sq[0] = 1_000_000.0;
    let mut far_cs = ContactSet::new();
    assert_eq!(
        fleet.body_neighbour_contacts(
            box_a,
            &Mat3x4::translation(Vec3::new(0.6, 0.0, 0.0)),
            &mut far_cs,
            &mut host,
        ),
        0
    );

    // 3. `run_steps_with_hit`: `hit_flags == 0` preserves `mat1792`, returns `false` on 0 hits,
    //    and `plain_item_place` checks 15000 bounds & lifts on `hist_idx > 0`.
    let plain = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::PlainItem,
            room: HostNodeHandle(1),
            local_mat: Mat3x4::translation(Vec3::new(0.0, 0.0, 5.0)),
            net_id: 53,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    {
        let b = fleet.get_mut(plain).unwrap();
        b.item.vel = [10.0, 0.0, 0.0];
        b.item.frame_move_3148 = [0.5, 0.0, 0.0];
    }
    let mut hit_count = 0usize;
    let res = fleet.run_steps_with_hit(plain, 0, &mut host, &mut |_, _, _, _, _| {
        hit_count += 1;
    });
    assert!(!res);
    assert_eq!(hit_count, 0);
    // `mat1696` advanced along velocity while `mat1792` stayed at `mat500` (`Item582920_HasLink` parity).
    let p_item = &fleet.get(plain).unwrap().item;
    assert!(
        p_item.mat1696.m[9] > 0.1,
        "mat1696.x={}",
        p_item.mat1696.m[9]
    );
    assert!(
        p_item.mat1792.m[9].abs() < 1e-5,
        "mat1792.x={}",
        p_item.mat1792.m[9]
    );

    // 4. `object_query_shape`, `cars_apply_update`, and `scene_obj_place_by_name`
    assert!(fleet.object_query_shape(box_a, &mut host).is_none());
    let mut upd = vec![0u8; 8 + 288];
    upd[0..4].copy_from_slice(&51_i32.to_le_bytes()); // target net_id = 51 (`box_a`)
    upd[4..8].copy_from_slice(&1_i32.to_le_bytes()); // msg 1 (`Cars_ApplyUpdate`)
    upd[8..12].copy_from_slice(&52_i32.to_le_bytes()); // hitter net_id = 52 (`box_b`)
    upd[8 + 264..8 + 268].copy_from_slice(&3.0_f32.to_le_bytes()); // v1.x
    fleet.get_mut(box_a).unwrap().item.state_1200 = 0;
    assert!(fleet.scene_obj_dispatch_command(120, 120, &upd, &mut host));
    assert_eq!(fleet.get(box_a).unwrap().item.state_1200, 1);

    // `SceneObj_PlaceByName`: name >= 100 triggers `on_fatal`
    let long_rec = vec![b'A'; 105];
    MoverFleet::scene_obj_place_by_name(&long_rec, &mut host);
    assert!(!host.fatals.is_empty());
}

#[test]
fn cutover2_review_world_spin_set_position_v35_and_knock_over_sign_obj() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();

    let body = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::RigidBody,
            room: HostNodeHandle(1),
            host_node: HostNodeHandle(10),
            local_mat: Mat3x4::translation(Vec3::new(1.0, 2.0, 3.0)),
            net_id: 70,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    {
        let b = fleet.get_mut(body).unwrap();
        b.item.mass = 2000.0;
        b.item.inertia_v404 = [1000.0, 2000.0, 4000.0];
    }

    // `set_world_spin` stores world angular momentum directly without double-multiplying inertia.
    fleet.set_world_spin(body, [200.0, -400.0, 800.0]);
    {
        let b = fleet.get(body).unwrap();
        assert_eq!(b.item.world_spin, [200.0, -400.0, 800.0]);
        assert!((b.item.local_spin[0] - 0.2).abs() < 1e-5);
        assert!((b.item.local_spin[1] + 0.2).abs() < 1e-5);
        assert!((b.item.local_spin[2] - 0.2).abs() < 1e-5);
    }

    // `set_position_v35` updates room and frame matrices.
    let target_mat = Mat3x4::translation(Vec3::new(25.0, -15.0, 4.0));
    fleet.set_position_v35(body, HostNodeHandle(7), &target_mat, &mut host);
    {
        let b = fleet.get(body).unwrap();
        assert_eq!(b.item.room, HostNodeHandle(7));
        assert!((b.item.mat500.m[9] - 25.0).abs() < 1e-4);
        assert!((b.item.mat500.m[10] + 15.0).abs() < 1e-4);
    }

    // `knock_over` populates `sign_obj` and `over` in `SceneKnockOverCmd`.
    let tree = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::FallingTree,
            room: HostNodeHandle(1),
            host_node: HostNodeHandle(77),
            local_mat: Mat3x4::translation(Vec3::new(5.0, 0.0, 0.0)),
            net_id: 71,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    host.parents.insert(77, HostNodeHandle(70));
    host.local_mats.insert(77, Mat3x4::IDENTITY);
    host.world_mats.insert(70, Mat3x4::IDENTITY);
    {
        let b = fleet.get_mut(tree).unwrap();
        b.item.i1208 = 1;
        b.item.sign_frame = HostNodeHandle(77);
        b.item.sign_obj = HostNodeHandle(777);
        b.item.vel = [25.0, 0.0, 0.0];
        b.item.mass = 5000.0;
        b.item.hit_pt_1220 = [0.0, 0.0, 1.0];
    }
    let _ = fleet.knock_over(tree, &mut host);
    let cmd = host.knock_overs.last().expect("knock_over emitted");
    assert_eq!(cmd.sign_obj, HostNodeHandle(777));
    assert!(cmd.over);
    assert!(host.fatals.is_empty());
}

#[test]
fn ftree_run_integrates_velocity_and_spin() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    host.frame_dt = 0.05;
    host.mv_dt = 0.05;
    let tree = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::ParkedCar,
            room: HostNodeHandle(1),
            host_node: HostNodeHandle(88),
            parent_mat: Mat3x4::translation(Vec3::new(10.0, 20.0, 2.0)),
            local_mat: Mat3x4::translation(Vec3::new(10.0, 20.0, 2.0)),
            scale: 1.5,
            net_id: 88,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    // Seed `Parked_Setup`-like body state with a ground contact point at trunk base.
    if let Some(b) = fleet.get_mut(tree) {
        b.move_mode = 3;
        b.item.mass = 200.0;
        b.item.inertia_v404 = [100.0, 100.0, 20.0];
        b.first_pts.push([0.5, 0.0, -2.0]);
        b.first_vals.push(0);
        b.contacts[0].point = Vec3::new(10.5, 20.0, 0.0);
        b.contacts[0].normal = Vec3::new(0.0, 0.0, 1.0);
    }
    fleet.set_velocity(tree, [6.0, 0.0, -1.0], "test_tree", &mut host);
    fleet.set_spin(tree, [0.0, 2.0, 0.0], "test_tree", &mut host);

    let before = fleet.get(tree).unwrap().item.mat500;
    fleet.ftree_run(tree, &mut host);
    let after = fleet.get(tree).unwrap().item.mat500;

    // `ftree_run` must run `item_apply_84`, translating and tilting the tree rather than snapping back.
    assert!(
        after.m[9] > before.m[9] + 0.1,
        "tree must advance along velocity: before={} after={}",
        before.m[9],
        after.m[9]
    );
    assert!(
        (after.m[8] - before.m[8]).abs() > 1e-3 || (after.m[6] - before.m[6]).abs() > 1e-3,
        "tree must tilt under spin: before={:?} after={:?}",
        before.m,
        after.m
    );
    assert!(host.fatals.is_empty());
}

#[test]
fn tree_fir_parked_setup_and_multi_frame_fall_topples_to_ground() {
    // Retail `Tree_Fir` (`vehicle.tech` Model[28]) parameters:
    // base_mat = (0, 0, -3.5), mass = 1000, damp_param = 0.1,
    // inertia = (4416.667, 4416.667, 666.667), 6 octahedron points.
    let mut raw = [0u8; CAR_MODEL_RECORD_SIZE];
    raw[..8].copy_from_slice(b"Tree_Fir");
    // base_mat at offset 120..168: identity rotation + translation (0, 0, -3.5)
    raw[120..124].copy_from_slice(&1.0_f32.to_le_bytes());
    raw[136..140].copy_from_slice(&1.0_f32.to_le_bytes());
    raw[152..156].copy_from_slice(&1.0_f32.to_le_bytes());
    raw[164..168].copy_from_slice(&(-3.5_f32).to_le_bytes());
    raw[168..172].copy_from_slice(&4416.667_f32.to_le_bytes());
    raw[172..176].copy_from_slice(&4416.667_f32.to_le_bytes());
    raw[176..180].copy_from_slice(&666.667_f32.to_le_bytes());
    raw[192..196].copy_from_slice(&1000.0_f32.to_le_bytes());
    raw[196..200].copy_from_slice(&1.0_f32.to_le_bytes()); // model_param
    raw[200..204].copy_from_slice(&0.1_f32.to_le_bytes()); // damp_param
    let pts: [[f32; 3]; 6] = [
        [0.0, 1.0, 2.0],
        [0.0, -1.0, 2.0],
        [1.0, 0.0, 2.0],
        [-1.0, 0.0, 2.0],
        [0.0, 0.0, 7.0],
        [0.0, 0.0, 0.0],
    ];
    for (i, p) in pts.iter().enumerate() {
        let off = 204 + i * 12;
        raw[off..off + 4].copy_from_slice(&p[0].to_le_bytes());
        raw[off + 4..off + 8].copy_from_slice(&p[1].to_le_bytes());
        raw[off + 8..off + 12].copy_from_slice(&p[2].to_le_bytes());
    }
    raw[480..484].copy_from_slice(&6_i32.to_le_bytes()); // num_pts_a
    // 8 outward planes of the octahedron in model space (stump at z=0, crown at z=7).
    let inv_l = 1.0_f32 / (2.0_f32 * 2.0 + 2.0 * 2.0 + 1.0).sqrt(); // lower faces
    let inv_u = 1.0_f32 / (5.0_f32 * 5.0 + 5.0 * 5.0 + 1.0).sqrt(); // upper faces
    let planes: [[f32; 4]; 8] = [
        [2.0 * inv_l, 2.0 * inv_l, -inv_l, 0.0],
        [-2.0 * inv_l, 2.0 * inv_l, -inv_l, 0.0],
        [2.0 * inv_l, -2.0 * inv_l, -inv_l, 0.0],
        [-2.0 * inv_l, -2.0 * inv_l, -inv_l, 0.0],
        [5.0 * inv_u, 5.0 * inv_u, inv_u, -7.0 * inv_u],
        [-5.0 * inv_u, 5.0 * inv_u, inv_u, -7.0 * inv_u],
        [5.0 * inv_u, -5.0 * inv_u, inv_u, -7.0 * inv_u],
        [-5.0 * inv_u, -5.0 * inv_u, inv_u, -7.0 * inv_u],
    ];
    for (i, pl) in planes.iter().enumerate() {
        let off = 536 + i * 16;
        for c in 0..4 {
            raw[off + c * 4..off + c * 4 + 4].copy_from_slice(&pl[c].to_le_bytes());
        }
    }
    raw[856..860].copy_from_slice(&8_i32.to_le_bytes());
    raw[860..864].copy_from_slice(&4.0_f32.to_le_bytes());
    raw[864..868].copy_from_slice(&1.0_f32.to_le_bytes());

    let desc = CarModelDesc::from_wire_bytes(&raw).expect("valid Tree_Fir desc");
    let base_mat = Mat3x4::from_array(desc.base_mat);
    let catalog = CarCatalog {
        types: Default::default(),
        models: CarModelCatalog {
            obj_groups: [1, 0, 0, 0, 0, 0, 0, 1],
            records: vec![desc],
        },
    };

    struct FlatGroundHost {
        inner: MockSceneHost,
    }
    impl SceneHost for FlatGroundHost {
        fn node_parent(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_parent(n)
        }
        fn node_root(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_root(n)
        }
        fn node_get_local_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_local_matrix(n)
        }
        fn node_get_world_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_world_matrix(n)
        }
        fn node_name(&mut self, n: HostNodeHandle) -> Option<String> {
            self.inner.node_name(n)
        }
        fn node_apply_matrix(&mut self, n: HostNodeHandle, m: Mat3x4, c: bool) {
            self.inner.local_mats.insert(n.0, m);
            self.inner.node_apply_matrix(n, m, c);
        }
        fn switch_select(&mut self, n: HostNodeHandle, i: i32, c: bool) {
            self.inner.switch_select(n, i, c);
        }
        fn query_scene(
            &mut self,
            kind: SceneQueryKind,
            _skip: Option<MoverId>,
            _room: HostNodeHandle,
            from: Vec3,
            to: Vec3,
            radius: f32,
        ) -> Option<SceneQueryHit> {
            // Flat terrain plane z = 0 with upward normal +Z.
            let dz = to.z - from.z;
            let z_hit = radius;
            let hits_plane = match kind {
                SceneQueryKind::ProbeGround
                | SceneQueryKind::GroundRay
                | SceneQueryKind::RestRay => from.z >= z_hit && to.z <= z_hit && dz.abs() > 1e-6,
                SceneQueryKind::HullScene | SceneQueryKind::HullSceneFallback => {
                    to.z <= z_hit && (from.z >= z_hit || to.z < z_hit)
                }
                _ => false,
            };
            if !hits_plane {
                return None;
            }
            let t = if dz.abs() > 1e-6 {
                ((z_hit - from.z) / dz).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let pt = Vec3::new(
                from.x + (to.x - from.x) * t,
                from.y + (to.y - from.y) * t,
                0.0,
            );
            Some(SceneQueryHit {
                point: pt,
                normal: AXIS_Z,
                dir: to,
                raw_flags: 1,
                ..SceneQueryHit::default()
            })
        }
        fn query_room_transition(
            &mut self,
            room: HostNodeHandle,
            _from: Vec3,
            _to: Vec3,
        ) -> Option<HostNodeHandle> {
            Some(room)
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
        fn is_net_guest(&self) -> bool {
            false
        }
        fn gravity(&self) -> Vec3 {
            Vec3::new(0.0, 0.0, -9.81)
        }
        fn restitution(&self) -> f32 {
            0.8
        }
        fn camera_matrix(&self) -> Mat3x4 {
            Mat3x4::IDENTITY
        }
        fn lookup_room_with_flag(
            &mut self,
            room: HostNodeHandle,
            _from: Vec3,
            _to: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            (Some(room), false)
        }
        fn place_world_relink(
            &mut self,
            node: HostNodeHandle,
            _room: HostNodeHandle,
            mat_world: Mat3x4,
            _oow: bool,
        ) {
            self.inner.local_mats.insert(node.0, mat_world);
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

    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = FlatGroundHost {
        inner: MockSceneHost::standard(),
    };
    host.inner.frame_dt = 1.0 / 30.0;
    host.inner.mv_dt = 1.0 / 30.0;
    host.inner.roots.insert(99, HostNodeHandle(1));

    let local_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 0.0));
    let placed_mat = base_mat * local_mat;
    host.inner.local_mats.insert(99, placed_mat);

    let tree = fleet.spawn_body(
        &SpawnMoverParams {
            kind: MoverKind::ParkedCar,
            room: HostNodeHandle(1),
            host_node: HostNodeHandle(99),
            parent_mat: placed_mat,
            local_mat,
            scale: 1.0,
            net_id: 0,
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    assert!(fleet.parked_setup(
        tree,
        ModelId::from_catalog(0).unwrap(),
        0,
        &catalog,
        &mut host
    ));

    {
        let b = fleet.get(tree).unwrap();
        // `parked_setup` must propagate `desc.damp_param()` (`0.1`) rather than host restitution (`0.8`).
        assert!((b.item.bounce_1424 - 0.1).abs() < 1e-6);
        // `Points_Add(second=1)` activates all `pts_b` stump base contact points.
        assert_eq!(b.active_flags, vec![1; b.active_pts.len()]);
        // `ProbeGround` must lift the tree's CG to ~3.5m above the ground (stump resting at z=0).
        assert!(
            (b.item.mat500.m[11] - 3.5).abs() < 0.25,
            "Tree_Fir CG must sit at z~3.5 after ProbeGround, got {}",
            b.item.mat500.m[11]
        );
    }

    // Apply retail `TreeBox_CreateHost` impulse from a 20 m/s truck hit along +X.
    let inv = fleet.get(tree).unwrap().item.mat596;
    let imp = crate::startup::tree_box_slope_impulse([20.0, 0.0, 0.0], [0.0, 0.0, 1.0], &inv)
        .expect("non-zero slope impulse");
    fleet.set_velocity(tree, imp.linear_vel, "tree_test", &mut host);
    fleet.set_spin(tree, imp.angular_vel, "tree_test", &mut host);

    let start_x = fleet.get(tree).unwrap().item.mat500.m[9];
    for step in 0..180 {
        host.inner.game_t = f64::from(step) * host.inner.frame_dt;
        host.inner.mv_time = host.inner.game_t;
        fleet.ftree_run(tree, &mut host);
    }
    let end = fleet.get(tree).unwrap().item.mat500;
    let dx = end.m[9] - start_x;
    // Tree should topple over (up-axis Z drops well below upright 1.0) and stay near the ground
    // rather than launching away into the air.
    assert!(
        end.m[8] < 0.6,
        "Tree_Fir should topple over: up_z={} pos=({}, {}, {}) dx={}",
        end.m[8],
        end.m[9],
        end.m[10],
        end.m[11],
        dx
    );
    assert!(
        end.m[11] > 0.0 && end.m[11] < 4.5,
        "Tree_Fir CG must stay grounded while falling: z={}",
        end.m[11]
    );
    assert!(host.inner.fatals.is_empty());
}

#[test]
fn body_place_step_only_marks_oow_from_lookup_flag() {
    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    host.room_lookup_none = true;
    let id = fleet.spawn_body(
        &SpawnMoverParams {
            room: HostNodeHandle(7),
            host_node: HostNodeHandle(11),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    if let Some(b) = fleet.get_mut(id) {
        b.move_mode = 0;
        b.item.saved_room = HostNodeHandle(7);
    }
    let mut flags = 0u32;
    assert!(!fleet.body_place_step(id, &mut flags, &mut host));
    let b = fleet.get(id).unwrap();
    assert_eq!(b.item.room, HostNodeHandle(7));
    assert!(!b.item.out_of_world_b1132);
}

#[test]
fn place_world_preserves_cg_physics_room_across_portal_boundary() {
    // Regression test for `Obj580ff0_Place` :
    // When CG (`mat500`) crosses into Room B (`x >= 2450`) while the visual origin
    // (`mat692 * mat500`) lags in Room A (`x < 2450`), `place_world` must relink the
    // visual node to Room A without overwriting `b.item.room` back to Room A.
    struct PortalHost {
        inner: MockSceneHost,
        last_relink_room: Option<HostNodeHandle>,
    }
    impl SceneHost for PortalHost {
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
            if room == HostNodeHandle(2) && from.x >= 2450.0 && to.x < 2450.0 {
                (Some(HostNodeHandle(1)), false)
            } else {
                (Some(room), false)
            }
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
        fn is_net_guest(&self) -> bool {
            false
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
        fn place_world_relink(
            &mut self,
            _node: HostNodeHandle,
            room: HostNodeHandle,
            _mat_world: Mat3x4,
            _oow: bool,
        ) {
            self.last_relink_room = Some(room);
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

    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = PortalHost {
        inner: MockSceneHost::standard(),
        last_relink_room: None,
    };
    let id = fleet.spawn_body(
        &SpawnMoverParams {
            room: HostNodeHandle(2),
            host_node: HostNodeHandle(99),
            ..SpawnMoverParams::default()
        },
        &mut ids,
        &mut host,
    );
    if let Some(b) = fleet.get_mut(id) {
        b.item.room = HostNodeHandle(2);
        b.item.mat500 = Mat3x4::translation(Vec3::new(2450.2, -550.0, 210.0));
        // Visual origin trails CG by -1.0m along X, sitting on the Room 1 side of x = 2450.
        b.item.mat692 = Mat3x4::translation(Vec3::new(-1.0, 0.0, 0.0));
    }
    fleet.place_world(id, &mut host);
    assert_eq!(host.last_relink_room, Some(HostNodeHandle(1)));
    assert_eq!(fleet.get(id).unwrap().item.room, HostNodeHandle(2));
}

fn setup_convex_vehicle_box(
    fleet: &mut MoverFleet,
    ids: &mut ObjectIdPool,
    host: &mut MockSceneHost,
    kind: MoverKind,
    pos: Vec3,
    half: [f32; 3],
    mass: f32,
) -> MoverId {
    let id = fleet.spawn_body(
        &SpawnMoverParams {
            kind,
            room: HostNodeHandle(1),
            host_node: HostNodeHandle(100 + fleet.len() as u64),
            local_mat: Mat3x4::translation(pos),
            ..SpawnMoverParams::default()
        },
        ids,
        host,
    );
    let [hx, hy, hz] = half;
    let corners = [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [-hx, hy, -hz],
        [hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [-hx, hy, hz],
        [hx, hy, hz],
    ];
    for c in corners {
        fleet.add_point(id, 0, c, 0);
    }
    if let Some(b) = fleet.get_mut(id) {
        b.item.body_type_392 = 2;
        b.move_mode = 3;
        b.item.mass = mass;
        b.item.mass_3268 = mass;
        b.item.radius_3272 = (hx * hx + hy * hy + hz * hz).sqrt();
        b.item.radius_3280 = hx;
        b.item.mat500 = Mat3x4::translation(pos);
        b.item.mat596 = b.item.mat500.inverse();
        b.item.mat548 = b.item.mat500;
        b.item.mat644 = b.item.mat596;
        b.item.saved_room = HostNodeHandle(1);
        b.item.step_room = HostNodeHandle(1);
        b.local_planes = vec![
            plane_set_with_point([-1.0, 0.0, 0.0, -hx]),
            plane_set_with_point([1.0, 0.0, 0.0, -hx]),
            plane_set_with_point([0.0, -1.0, 0.0, -hy]),
            plane_set_with_point([0.0, 1.0, 0.0, -hy]),
            plane_set_with_point([0.0, 0.0, -1.0, -hz]),
            plane_set_with_point([0.0, 0.0, 1.0, -hz]),
        ];
    }
    fleet.update_planes(id);
    id
}

#[test]
fn dev052_convex_sweeps_corner_deflection_piercing_and_tractor_trailer_exclusion() {
    struct SnagHost {
        inner: MockSceneHost,
        body_local_calls: usize,
    }
    impl SceneHost for SnagHost {
        fn node_root(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_root(n)
        }
        fn node_parent(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_parent(n)
        }
        fn node_name(&mut self, n: HostNodeHandle) -> Option<String> {
            self.inner.node_name(n)
        }
        fn query_room_transition(
            &mut self,
            r: HostNodeHandle,
            f: Vec3,
            t: Vec3,
        ) -> Option<HostNodeHandle> {
            self.inner.query_room_transition(r, f, t)
        }
        fn lookup_room_with_flag(
            &mut self,
            r: HostNodeHandle,
            f: Vec3,
            t: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            self.inner.lookup_room_with_flag(r, f, t)
        }
        fn node_get_local_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_local_matrix(n)
        }
        fn node_get_world_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_world_matrix(n)
        }
        fn node_apply_matrix(&mut self, n: HostNodeHandle, m: Mat3x4, c: bool) {
            self.inner.node_apply_matrix(n, m, c);
        }
        fn switch_select(&mut self, n: HostNodeHandle, i: i32, c: bool) {
            self.inner.switch_select(n, i, c);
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
            if kind == SceneQueryKind::BodyLocalSegment {
                self.body_local_calls += 1;
                // Simulate concave ZIL rear taillight bar end-cap returning a dead-stop normal.
                return Some(SceneQueryHit {
                    point: from,
                    normal: Vec3::new(0.0, -1.0, 0.0),
                    dir: to,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                });
            }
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
        fn is_net_guest(&self) -> bool {
            false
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
        fn place_world_relink(&mut self, _: HostNodeHandle, _: HostNodeHandle, _: Mat3x4, _: bool) {
        }
        fn on_fx_event(&mut self, _: SceneFxEvent) {}
        fn on_knock_over_node(&mut self, _: SceneKnockOverCmd) {}
        fn on_fatal(&mut self, msg: &str) {
            self.inner.on_fatal(msg);
        }
    }

    let mut fleet = MoverFleet::new();
    assert!(
        !fleet.collision_patches(),
        "MoverFleet default must be retail false"
    );
    let mut ids = ObjectIdPool::new();
    let mut base_host = MockSceneHost::standard();
    let zil = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut base_host,
        MoverKind::VehicleBody,
        Vec3::new(0.0, 0.0, 1.0),
        [1.3, 4.0, 1.2],
        10_000.0,
    );
    let car = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut base_host,
        MoverKind::VehicleBody,
        Vec3::new(2.15, -6.3, 1.0),
        [0.9, 2.2, 0.7],
        1_200.0,
    );

    // 1. Corner deflection vs centered bumper hit in `body_segment_contact_patched`.
    let corner_hit = fleet
        .body_segment_contact_patched([1.25, -4.3, 1.0], [1.25, -3.9, 1.0], zil, 0.01)
        .expect("outer corner hit should register");
    assert!(
        corner_hit.normal.x > 0.55 && corner_hit.normal.y < -0.4,
        "outer corner hit must deflect strongly laterally: {:?}",
        corner_hit.normal
    );
    let center_hit = fleet
        .body_segment_contact_patched([0.0, -4.3, 1.0], [0.0, -3.9, 1.0], zil, 0.01)
        .expect("centered bumper hit should register");
    assert!(
        center_hit.normal.x.abs() < 1e-4 && center_hit.normal.y < -0.99,
        "centered bumper hit must remain 100% head-on: {:?}",
        center_hit.normal
    );

    // 2. Fast corner-piercing segment (`!from_inside && !to_inside`) is caught by Cyrus-Beck.
    let pierce_hit = fleet
        .body_segment_contact_patched([1.0, -4.4, 1.0], [1.6, -3.6, 1.0], zil, 0.01)
        .expect("corner-piercing segment must not tunnel");
    assert!(pierce_hit.point.y < -3.9 && pierce_hit.normal.x > 0.3);

    // 3. Already-inside tangential slide returns None (no false floor/side sticking).
    assert!(
        fleet
            .body_segment_contact_patched([1.28, -1.0, 1.0], [1.28, 1.0, 1.0], zil, 0.01)
            .is_none(),
        "tangential slide inside expanded hull must not produce false contact"
    );

    // 4. `box_point_contacts`: with `collision_patches = true`, VehicleBody <-> VehicleBody
    // skips concave `BodyLocalSegment` (0 calls); with `false`, retail calls `BodyLocalSegment`.
    fleet.set_collision_patches(true);
    let mut snag_host = SnagHost {
        inner: MockSceneHost::standard(),
        body_local_calls: 0,
    };
    let mut cs = ContactSet::new();
    let step_m = Mat3x4::translation(Vec3::new(2.15, -6.0, 1.0));
    let n_patched = fleet.box_point_contacts(car, &step_m, &mut cs, zil, 1, &mut snag_host);
    assert_eq!(
        snag_host.body_local_calls, 0,
        "patched vehicle sweep must bypass B3D"
    );
    assert!(n_patched > 0);
    assert!(
        cs.samples[0].normal[0] > 0.5,
        "glancing sweep must carry corner-deflected lateral normal: {:?}",
        cs.samples[0].normal
    );

    // 5. Tractor <-> Trailer keeps retail B3D `BodyLocalSegment` clearance.
    fleet.get_mut(zil).unwrap().is_tractor = true;
    fleet.get_mut(car).unwrap().is_trailer = true;
    let mut cs_tt = ContactSet::new();
    let _ = fleet.box_point_contacts(car, &step_m, &mut cs_tt, zil, 1, &mut snag_host);
    assert!(
        snag_host.body_local_calls > 0,
        "tractor<->trailer must retain retail B3D sweep"
    );

    // 6. Retail (`collision_patches = false`) always calls `BodyLocalSegment`.
    fleet.get_mut(zil).unwrap().is_tractor = false;
    fleet.get_mut(car).unwrap().is_trailer = false;
    fleet.set_collision_patches(false);
    snag_host.body_local_calls = 0;
    let mut cs_retail = ContactSet::new();
    let _ = fleet.box_point_contacts(car, &step_m, &mut cs_retail, zil, 1, &mut snag_host);
    assert!(snag_host.body_local_calls > 0);
}

#[test]
fn dev052_anti_sticking_substep_projection_end_leg_rest_guard_and_mass_overlap() {
    struct WallHost {
        inner: MockSceneHost,
        block_wall: bool,
    }
    impl SceneHost for WallHost {
        fn node_root(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_root(n)
        }
        fn node_parent(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_parent(n)
        }
        fn node_name(&mut self, n: HostNodeHandle) -> Option<String> {
            self.inner.node_name(n)
        }
        fn query_room_transition(
            &mut self,
            r: HostNodeHandle,
            f: Vec3,
            t: Vec3,
        ) -> Option<HostNodeHandle> {
            self.inner.query_room_transition(r, f, t)
        }
        fn lookup_room_with_flag(
            &mut self,
            r: HostNodeHandle,
            f: Vec3,
            t: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            self.inner.lookup_room_with_flag(r, f, t)
        }
        fn node_get_local_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_local_matrix(n)
        }
        fn node_get_world_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_world_matrix(n)
        }
        fn node_apply_matrix(&mut self, n: HostNodeHandle, m: Mat3x4, c: bool) {
            self.inner.node_apply_matrix(n, m, c);
        }
        fn switch_select(&mut self, n: HostNodeHandle, i: i32, c: bool) {
            self.inner.switch_select(n, i, c);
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
            if self.block_wall
                && matches!(
                    kind,
                    SceneQueryKind::HullScene | SceneQueryKind::HullSceneFallback
                )
            {
                return Some(SceneQueryHit {
                    point: from,
                    normal: Vec3::new(1.0, 0.0, 0.0),
                    dir: to,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                });
            }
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
        fn is_net_guest(&self) -> bool {
            false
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
        fn place_world_relink(&mut self, _: HostNodeHandle, _: HostNodeHandle, _: Mat3x4, _: bool) {
        }
        fn on_fx_event(&mut self, _: SceneFxEvent) {}
        fn on_knock_over_node(&mut self, _: SceneKnockOverCmd) {}
        fn on_fatal(&mut self, msg: &str) {
            self.inner.on_fatal(msg);
        }
    }

    let mut fleet = MoverFleet::new();
    fleet.set_collision_patches(true);
    let mut ids = ObjectIdPool::new();
    let mut host = WallHost {
        inner: MockSceneHost::standard(),
        block_wall: false,
    };
    host.inner.frame_dt = 0.05;

    let heavy = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host.inner,
        MoverKind::VehicleBody,
        Vec3::new(0.0, 0.0, 1.0),
        [1.2, 3.0, 1.0],
        10_000.0,
    );
    let light = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host.inner,
        MoverKind::VehicleBody,
        Vec3::new(2.0, 0.0, 1.0), // 0.4m overlap (1.2 + 1.2 - 2.0)
        [1.2, 2.0, 1.0],
        1_000.0,
    );
    fleet.get_mut(heavy).unwrap().item.contact_slots[0] = Some(light);
    fleet.get_mut(light).unwrap().item.contact_slots[0] = Some(heavy);

    // 1. Substep translation projection removes inward component while keeping forward slide.
    {
        let b = fleet.get_mut(heavy).unwrap();
        b.item.vel = [4.0, 10.0, 0.0];
        b.item.flight_dt_1448 = 0.05;
        b.item.step_dt_1452 = 0.05;
        b.item.hist_idx_1432 = 0;
        b.item.mat1792 = b.item.mat500;
        b.item.step_queries[0] = SceneQueryHit {
            point: Vec3::new(1.2, 0.0, 1.0),
            normal: Vec3::new(-1.0, 0.0, 0.0),
            hit_mover: Some(light),
            ..SceneQueryHit::default()
        };
    }
    fleet.flight_speeds(heavy);
    let fm = fleet.get(heavy).unwrap().item.frame_move_3148;
    assert!(
        fm[0].abs() < 1e-4,
        "inward step into neighbor must be zeroed: {fm:?}"
    );
    assert!(
        fm[1] > 0.45,
        "tangential forward slide must be preserved: {fm:?}"
    );

    // 2. `end_leg` commits `mat1792` (not `mat548`) when substep budget expires on a live mover.
    {
        let b = fleet.get_mut(heavy).unwrap();
        b.item.hist_idx_1432 = 5;
        b.item.max_hist_1680 = 4;
        b.item.extra_hist_1684 = 0;
        b.item.mat548 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.0));
        b.item.mat1792 = Mat3x4::translation(Vec3::new(0.0, 0.3, 1.0));
        b.item.q912.hit_mover = Some(light);
        b.item.vel = [0.0, 6.0, 0.0];
    }
    assert!(fleet.end_leg(heavy, &mut host));
    let b = fleet.get(heavy).unwrap();
    assert!(
        (b.item.mat500.m[10] - 0.3).abs() < 1e-4,
        "must commit mat1792"
    );
    assert!(
        (b.item.speed_888 - 6.0).abs() < 1e-3,
        "speed_888 must refresh"
    );

    // 3. Mass-weighted horizontal overlap separation for awake `VehicleBody` pairs (`state_1200 == 0`).
    fleet.get_mut(heavy).unwrap().item.mat500 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.0));
    fleet.get_mut(heavy).unwrap().item.mat596 = fleet.get(heavy).unwrap().item.mat500.inverse();
    fleet.get_mut(heavy).unwrap().item.mat548 = fleet.get(heavy).unwrap().item.mat500;
    fleet.get_mut(heavy).unwrap().item.vel = [0.0; 3];
    fleet.get_mut(heavy).unwrap().item.local_spin = [0.0; 3];
    fleet.get_mut(heavy).unwrap().item.flags_1196 = 8 | 2;
    fleet.get_mut(heavy).unwrap().item.flags_892 = 1;
    // Flat ground contact on q912 would trigger RestPose unless guarded by `shifted_out_of_overlap`.
    fleet.get_mut(heavy).unwrap().item.q912.hit_mover = None;
    fleet.get_mut(heavy).unwrap().item.q912.normal = Vec3::new(0.0, 0.0, 1.0);

    fleet.settle_body(heavy, &mut host);
    let heavy_dx = -fleet.get(heavy).unwrap().item.mat500.m[9];
    assert!(
        heavy_dx > 0.01 && heavy_dx < 0.025,
        "heavy truck (10t vs 1t) must take clamped 0.15 mutual share (~0.0146m) and not revert in RestPose: dx={heavy_dx}"
    );
    assert!(fleet.get(heavy).unwrap().overlap_shifted);

    // Light car gets the complementary large share (~0.85 capped by max_shift = 1.5*0.05 = 0.075).
    fleet.get_mut(heavy).unwrap().item.mat500 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.0));
    fleet.get_mut(heavy).unwrap().item.mat596 = fleet.get(heavy).unwrap().item.mat500.inverse();
    fleet.settle_body(light, &mut host);
    let light_dx = fleet.get(light).unwrap().item.mat500.m[9] - 2.0;
    assert!(
        light_dx > heavy_dx * 3.0,
        "lighter car must shift much further than heavy truck: light_dx={light_dx} heavy_dx={heavy_dx}"
    );

    // 4. Static wall blocks overlap shift cleanly.
    fleet.get_mut(heavy).unwrap().item.mat500 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.0));
    fleet.get_mut(heavy).unwrap().item.mat596 = fleet.get(heavy).unwrap().item.mat500.inverse();
    host.block_wall = true;
    assert!(!fleet.shift_out_of_neighbour_overlap(heavy, &mut host));
    assert!((fleet.get(heavy).unwrap().item.mat500.m[9]).abs() < 1e-6);

    // 5. Coupled tractor-trailer skips own `attached_body` while still separating from third-party traffic.
    host.block_wall = false;
    let trailer = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host.inner,
        MoverKind::VehicleBody,
        Vec3::new(0.0, -4.0, 1.0),
        [1.2, 3.0, 1.0],
        8_000.0,
    );
    fleet.get_mut(heavy).unwrap().attached_body = Some(trailer);
    fleet.get_mut(heavy).unwrap().item.contact_slots[0] = Some(trailer);
    fleet.get_mut(heavy).unwrap().item.contact_slots[1] = Some(light);
    fleet.get_mut(light).unwrap().item.mat500 = Mat3x4::translation(Vec3::new(2.0, 0.0, 1.0));
    fleet.get_mut(light).unwrap().item.mat596 = fleet.get(light).unwrap().item.mat500.inverse();
    assert!(fleet.shift_out_of_neighbour_overlap(heavy, &mut host));
    assert!(
        fleet.get(heavy).unwrap().item.mat500.m[9] < -0.005,
        "rig must still shift horizontally away from third-party car while skipping attached trailer"
    );

    // 6. Unhitched tractor <-> semitrailer skips horizontal overlap push-out (fifth-wheel clearance),
    // and a `None` hole in slot 0 does not skip remaining neighbors in slot 1.
    fleet.get_mut(heavy).unwrap().attached_body = None;
    fleet.get_mut(heavy).unwrap().is_tractor = true;
    fleet.get_mut(trailer).unwrap().is_trailer = true;
    fleet.get_mut(heavy).unwrap().item.mat500 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.0));
    fleet.get_mut(heavy).unwrap().item.mat596 = fleet.get(heavy).unwrap().item.mat500.inverse();
    fleet.get_mut(trailer).unwrap().item.mat500 = Mat3x4::translation(Vec3::new(2.0, 0.0, 1.0));
    fleet.get_mut(trailer).unwrap().item.mat596 = fleet.get(trailer).unwrap().item.mat500.inverse();
    fleet.get_mut(heavy).unwrap().item.contact_slots =
        [Some(trailer), None, None, None, None, None];
    assert!(
        !fleet.shift_out_of_neighbour_overlap(heavy, &mut host),
        "unhitched tractor <-> semitrailer must not be pushed apart horizontally"
    );

    // Slot 0 = None (despawned hole), Slot 1 = overlapping car -> still separates!
    fleet.get_mut(heavy).unwrap().item.contact_slots = [None, Some(light), None, None, None, None];
    assert!(
        fleet.shift_out_of_neighbour_overlap(heavy, &mut host),
        "None hole in contact_slots[0] must not stop overlap separation for slot 1"
    );

    // 7. Upward sloped-road normal on wheel-mount points (`first_vals == 3`) with `on_wheel_suspension`
    // must NOT abort overlap separation (while vertical walls still do).
    struct SlopedRoadHost {
        inner: MockSceneHost,
    }
    impl SceneHost for SlopedRoadHost {
        fn node_root(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_root(n)
        }
        fn node_parent(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_parent(n)
        }
        fn node_name(&mut self, n: HostNodeHandle) -> Option<String> {
            self.inner.node_name(n)
        }
        fn query_room_transition(
            &mut self,
            r: HostNodeHandle,
            f: Vec3,
            t: Vec3,
        ) -> Option<HostNodeHandle> {
            self.inner.query_room_transition(r, f, t)
        }
        fn lookup_room_with_flag(
            &mut self,
            r: HostNodeHandle,
            f: Vec3,
            t: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            self.inner.lookup_room_with_flag(r, f, t)
        }
        fn node_get_local_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_local_matrix(n)
        }
        fn node_get_world_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_world_matrix(n)
        }
        fn node_apply_matrix(&mut self, n: HostNodeHandle, m: Mat3x4, c: bool) {
            self.inner.node_apply_matrix(n, m, c);
        }
        fn switch_select(&mut self, n: HostNodeHandle, i: i32, c: bool) {
            self.inner.switch_select(n, i, c);
        }
        fn query_scene(
            &mut self,
            kind: SceneQueryKind,
            _skip: Option<MoverId>,
            _room: HostNodeHandle,
            from: Vec3,
            to: Vec3,
            _radius: f32,
        ) -> Option<SceneQueryHit> {
            if kind == SceneQueryKind::HullScene && from.z < 0.3 {
                // Upward sloped road normal under compressed wheel point.
                return Some(SceneQueryHit {
                    point: from,
                    normal: Vec3::new(0.2, 0.0, 0.98),
                    dir: to,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                });
            }
            None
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
        fn is_net_guest(&self) -> bool {
            false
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
        fn place_world_relink(&mut self, _: HostNodeHandle, _: HostNodeHandle, _: Mat3x4, _: bool) {
        }
        fn on_fx_event(&mut self, _: SceneFxEvent) {}
        fn on_knock_over_node(&mut self, _: SceneKnockOverCmd) {}
        fn on_fatal(&mut self, msg: &str) {
            self.inner.on_fatal(msg);
        }
    }
    let mut slope_host = SlopedRoadHost {
        inner: MockSceneHost::standard(),
    };
    slope_host.inner.frame_dt = 0.05;
    {
        let b = fleet.get_mut(heavy).unwrap();
        b.is_tractor = false;
        b.on_wheel_suspension = true;
        b.item.mat500 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.0));
        b.item.mat596 = b.item.mat500.inverse();
        b.first_pts = vec![[1.0, 1.0, -0.9], [1.0, 1.0, 0.5]];
        b.first_vals = vec![3, 0];
    }
    assert!(
        fleet.shift_out_of_neighbour_overlap(heavy, &mut slope_host),
        "upward road hit on wheel point must not abort horizontal overlap separation"
    );
}

#[test]
fn dev052_anti_catapult_wall_response_wheel_support_filter_and_vertical_wall_friction() {
    struct GuardrailHost {
        inner: MockSceneHost,
    }
    impl SceneHost for GuardrailHost {
        fn node_root(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_root(n)
        }
        fn node_parent(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_parent(n)
        }
        fn node_name(&mut self, n: HostNodeHandle) -> Option<String> {
            self.inner.node_name(n)
        }
        fn query_room_transition(
            &mut self,
            r: HostNodeHandle,
            f: Vec3,
            t: Vec3,
        ) -> Option<HostNodeHandle> {
            self.inner.query_room_transition(r, f, t)
        }
        fn lookup_room_with_flag(
            &mut self,
            r: HostNodeHandle,
            f: Vec3,
            t: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            self.inner.lookup_room_with_flag(r, f, t)
        }
        fn node_get_local_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_local_matrix(n)
        }
        fn node_get_world_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_world_matrix(n)
        }
        fn node_apply_matrix(&mut self, n: HostNodeHandle, m: Mat3x4, c: bool) {
            self.inner.node_apply_matrix(n, m, c);
        }
        fn switch_select(&mut self, n: HostNodeHandle, i: i32, c: bool) {
            self.inner.switch_select(n, i, c);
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
            match kind {
                SceneQueryKind::HullScene => Some(SceneQueryHit {
                    point: from,
                    normal: Vec3::new(0.0, 0.0, 1.0), // upward road asphalt hit
                    dir: to,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                }),
                SceneQueryKind::HullSceneFallback => Some(SceneQueryHit {
                    point: from,
                    normal: Vec3::new(-1.0, 0.0, 0.0), // lateral guardrail hit
                    dir: to,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                }),
                _ => self.inner.query_scene(kind, skip, room, from, to, radius),
            }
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
        fn is_net_guest(&self) -> bool {
            false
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
        fn place_world_relink(&mut self, _: HostNodeHandle, _: HostNodeHandle, _: Mat3x4, _: bool) {
        }
        fn on_fx_event(&mut self, _: SceneFxEvent) {}
        fn on_knock_over_node(&mut self, _: SceneKnockOverCmd) {}
        fn on_fatal(&mut self, msg: &str) {
            self.inner.on_fatal(msg);
        }
    }

    let mut fleet = MoverFleet::new();
    fleet.set_collision_patches(true);
    let mut ids = ObjectIdPool::new();
    let mut host = GuardrailHost {
        inner: MockSceneHost::standard(),
    };
    let truck = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host.inner,
        MoverKind::VehicleBody,
        Vec3::new(0.0, 0.0, 1.5),
        [1.2, 3.0, 1.0],
        8_000.0,
    );
    {
        let b = fleet.get_mut(truck).unwrap();
        b.on_wheel_suspension = true;
        b.item.mat3172 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.5));
        b.first_pts = vec![[1.1, 2.0, -0.9]];
        b.first_vals = vec![3]; // wheel-mount point
    }

    // 1. `wall_response_point`: lateral wall projects to COM Z (1.5), head-on preserves low bumper Z (0.4).
    let side_pt = fleet.wall_response_point(truck, [1.2, 0.5, 0.4], [-1.0, 0.0, 0.0]);
    assert!(
        (side_pt[2] - 1.5).abs() < 1e-5,
        "lateral hit must project to COM height"
    );
    let head_pt = fleet.wall_response_point(truck, [0.0, 3.0, 0.4], [0.0, -1.0, 0.0]);
    assert!(
        (head_pt[2] - 0.4).abs() < 1e-5,
        "head-on hit must preserve bumper pitch height"
    );

    // 2. `sweep_points`: upward asphalt hit on wheel point (`first_vals == 3`) is discarded,
    // allowing `HullSceneFallback` lateral guardrail hit to register instead.
    let mut cs = ContactSet::new();
    let step_m = Mat3x4::translation(Vec3::new(0.2, 1.0, 1.4));
    let hits = fleet.sweep_points(truck, &step_m, &mut cs, 0, &mut host);
    assert_eq!(hits, 1);
    assert!(
        cs.samples[0].normal[0] < -0.9,
        "upward asphalt hit must be dropped so fallback lateral guardrail hit registers: {:?}",
        cs.samples[0].normal
    );

    // 3. Vertical-wall friction uses mu = 0.35 (much less forward speed loss than retail mu = 2.0),
    // while ground/roof contact (`|n.z| >= 0.5`) stays bit-identical to retail mu = 2.0.
    let run_bounce = |patched: bool, normal: [f32; 3], vel: [f32; 3]| -> [f32; 3] {
        let mut f = MoverFleet::new();
        f.set_collision_patches(patched);
        let mut p = ObjectIdPool::new();
        let mut h = MockSceneHost::standard();
        let id = setup_convex_vehicle_box(
            &mut f,
            &mut p,
            &mut h,
            MoverKind::VehicleBody,
            Vec3::new(0.0, 0.0, 1.5),
            [1.2, 3.0, 1.0],
            8_000.0,
        );
        if let Some(b) = f.get_mut(id) {
            b.item.mat3172 = b.item.mat500;
            b.item.vel = vel;
            b.item.inertia_3288 = [20_000.0, 20_000.0, 20_000.0];
        }
        f.point_bounce(id, [1.2, 0.0, 1.5], normal, &mut h);
        f.get(id).unwrap().item.vel
    };

    let v_wall_retail = run_bounce(false, [-1.0, 0.0, 0.0], [4.0, 20.0, 0.0]);
    let v_wall_patched = run_bounce(true, [-1.0, 0.0, 0.0], [4.0, 20.0, 0.0]);
    assert!(
        v_wall_patched[1] > v_wall_retail[1] + 4.0,
        "vertical wall must preserve much more sliding speed: patched={} retail={}",
        v_wall_patched[1],
        v_wall_retail[1]
    );

    let v_ground_retail = run_bounce(false, [0.0, 0.0, 1.0], [0.0, 20.0, -4.0]);
    let v_ground_patched = run_bounce(true, [0.0, 0.0, 1.0], [0.0, 20.0, -4.0]);
    assert_eq!(
        v_ground_patched, v_ground_retail,
        "ground/roof bounce must remain bit-exact retail"
    );
}

#[test]
fn dev052_bus_malformed_planes_deep_interior_neighbour_scan_and_no_tractor_somersault() {
    use crate::moving_bodies::plane_set_with_point;

    let mut fleet = MoverFleet::new();
    fleet.set_collision_patches(true);
    let mut ids = ObjectIdPool::new();
    let mut host = MockSceneHost::standard();
    host.frame_dt = 1.0 / 60.0;
    host.restitution = 0.5;

    // 1. Reproduce retail `[8] Bus` exact corrupted planes (`planes[0]` has `+3.2` instead of `-3.2`,
    // making its half-space intersection empty). Patched sweep and overlap separation must fall back
    // to valid `box_bounds` planes so Storm cannot drive through the Bus (head-on or broadside).
    let bus = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host,
        MoverKind::VehicleBody,
        Vec3::new(0.0, 14.0, 1.0),
        [1.48, 6.19, 1.675],
        6_535.0,
    );
    {
        let b = fleet.get_mut(bus).unwrap();
        b.item.mat692 = Mat3x4::IDENTITY;
        b.first_pts = vec![
            [1.48, 6.38, 3.2],
            [1.48, 6.38, 0.2],
            [-1.48, 6.38, 3.2],
            [-1.48, 6.38, 0.2],
            [1.48, -6.0, 3.2],
            [1.48, -6.0, 0.2],
            [-1.48, -6.0, 3.2],
            [-1.48, -6.0, 0.2],
            [-1.44, 3.2, -0.15],
            [1.44, 3.2, -0.15],
            [-1.49, -3.0, -0.15],
            [1.49, -3.0, -0.15],
        ];
        b.first_vals = vec![0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3];
        b.local_planes = vec![
            plane_set_with_point([0.0, 0.0, 1.0, 3.2]), // retail sign bug: z <= -3.2
            plane_set_with_point([0.0, 1.0, 0.0, -6.0]),
            plane_set_with_point([-1.0, 0.0, 0.0, -1.48]),
            plane_set_with_point([1.0, 0.0, 0.0, -1.48]),
            plane_set_with_point([0.0, -1.0, 0.0, -6.38]),
            plane_set_with_point([0.0, 0.0, -1.0, 0.2]),
        ];
        b.item.radius_3272 = 6.57;
    }
    fleet.update_planes(bus);

    // Broadside sweep into the Bus's 6.2m vertex-free middle section MUST hit Bus's side face.
    let side_hit = fleet
        .body_segment_contact_patched([-2.0, 14.0, 1.5], [-1.0, 14.0, 1.5], bus, 0.01)
        .expect("malformed Bus planes must fall back to valid AABB hull");
    assert!(
        side_hit.normal.x < -0.95,
        "broadside sweep must hit Bus -X side: {:?}",
        side_hit.normal
    );

    // Overlap separation against the Bus MUST work despite Bus's corrupted retail planes.
    let storm = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host,
        MoverKind::VehicleBody,
        Vec3::new(0.0, 3.0, 1.0),
        [1.58, 5.35, 1.4],
        12_000.0,
    );
    {
        let s = fleet.get_mut(storm).unwrap();
        s.item.mat692 = Mat3x4::IDENTITY;
        s.item.radius_3272 = 5.89;
        s.item.contact_slots[0] = Some(bus);
    }
    fleet.update_planes(storm);
    assert!(
        fleet.shift_out_of_neighbour_overlap(storm, &mut host),
        "overlap separation must separate Storm from malformed-plane Bus"
    );
    assert!(
        fleet.get(storm).unwrap().item.mat500.m[10] < 3.0,
        "Storm must be pushed backward away from Bus"
    );

    // 2. Deep-interior anti-tunneling: a vertex already embedded 0.35m inside the Bus rear
    // and closer to the side wall (0.20m) moving deeper along +Y must hit the rear entry face,
    // while reversing out along -Y must return None so vehicles never stick.
    let deep_in = fleet
        .body_segment_contact_patched([1.28, 8.35, 1.5], [1.28, 8.95, 1.5], bus, 0.01)
        .expect("deeply embedded inward-moving vertex must not phase through hull");
    assert!(
        deep_in.normal.y < -0.9,
        "deep-interior hit must select rear entry face: {:?}",
        deep_in.normal
    );
    assert!(
        fleet
            .body_segment_contact_patched([1.28, 8.35, 1.5], [1.28, 7.85, 1.5], bus, 0.01)
            .is_none(),
        "reversing out of deep overlap must not stick"
    );

    // 3. `body_neighbour_contacts`: a nearby small car in slot 0 failing the sphere reach check
    // must NOT prevent a larger oncoming Bus in slot 1 from registering under `collision_patches`.
    let small_car = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host,
        MoverKind::ParkedCar,
        Vec3::new(8.5, 2.0, 1.0),
        [0.8, 1.6, 0.7],
        1_000.0,
    );
    fleet.get_mut(small_car).unwrap().item.radius_3272 = 1.9;
    {
        let s = fleet.get_mut(storm).unwrap();
        s.item.mat500 = Mat3x4::translation(Vec3::new(0.0, 2.5, 1.0));
        s.item.mat596 = s.item.mat500.inverse();
        s.item.saved_vel_3300 = [0.0, 36.0, 0.0];
        s.item.contact_slots = [Some(small_car), Some(bus), None, None, None, None];
        // Slot 0 distance 8.5m > (36/60 + 1.9 + 5.89 = 8.39m), slot 1 distance 11.5m < (56/60 + 6.57 + 5.89 = 13.39m).
        s.item.slot_dist_sq = [8.5 * 8.5, 11.5 * 11.5, 1e7, 1e7, 1e7, 1e7];
    }
    fleet.get_mut(bus).unwrap().item.saved_vel_3300 = [0.0, -20.0, 0.0];
    let step_m = Mat3x4::translation(Vec3::new(0.0, 3.1, 1.0));
    let mut cs_patched = ContactSet::new();
    let hits_patched = fleet.body_neighbour_contacts(storm, &step_m, &mut cs_patched, &mut host);
    assert!(
        hits_patched > 0,
        "slot 1 Bus must be detected even when slot 0 small car fails reach check"
    );
    // Retail parity (`collision_patches = false`) preserves the original `break` on slot 0.
    fleet.set_collision_patches(false);
    let mut cs_retail = ContactSet::new();
    let hits_retail = fleet.body_neighbour_contacts(storm, &step_m, &mut cs_retail, &mut host);
    assert_eq!(hits_retail, 0, "retail mode must preserve slot-0 break");
    fleet.set_collision_patches(true);

    // 4. Sloped hood ramp flattening: Freightliner's 64° sloped hood `(0, 0.43, 0.90)` hit
    // horizontally must flatten to horizontal `(0, 1, 0)`, while a flat roof stays vertical.
    let freight = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host,
        MoverKind::VehicleBody,
        Vec3::new(0.0, 20.0, 1.0),
        [1.38, 3.16, 1.46],
        7_000.0,
    );
    {
        let f = fleet.get_mut(freight).unwrap();
        f.item.mat692 = Mat3x4::IDENTITY;
        f.first_pts = vec![
            [-1.38, -3.05, -0.5],
            [1.38, -3.05, -0.5],
            [-1.38, -3.05, 0.0],
            [1.38, -3.05, 0.0],
            [-1.38, 3.26, -0.5],
            [1.38, 3.26, -0.5],
            [-1.38, 3.26, 0.6],
            [1.38, 3.26, 0.6],
            [-1.38, -0.6, 2.43],
            [1.38, -0.6, 2.43],
        ];
        f.local_planes = vec![
            plane_set_with_point([-1.0, 0.0, 0.0, -1.38]),
            plane_set_with_point([1.0, 0.0, 0.0, -1.38]),
            plane_set_with_point([0.0, 1.0, 0.0, -3.26]),
            plane_set_with_point([0.0, -1.0, 0.0, -3.05]),
            plane_set_with_point([0.0, 0.43, 0.90, -1.94]),
            plane_set_with_point([0.0, 0.0, -1.0, -1.02]),
            plane_set_with_point([0.0, -0.70, 0.71, -2.15]),
        ];
    }
    fleet.update_planes(freight);
    // Horizontal sweep into Freightliner's sloped front hood at z = 1.2 (world 2.2):
    let ramp_hit = fleet
        .body_segment_contact_patched([0.0, 24.0, 2.2], [0.0, 21.5, 2.2], freight, 0.01)
        .expect("horizontal sweep into Freightliner hood must register");
    assert!(
        ramp_hit.normal.z.abs() < 1e-4 && ramp_hit.normal.y > 0.99,
        "sloped hood hit horizontally must flatten to horizontal normal: {:?}",
        ramp_hit.normal
    );
    // Vertical drop onto the sloped hood preserves upward normal component.
    let drop_hit = fleet
        .body_segment_contact_patched([0.0, 21.0, 4.5], [0.0, 21.0, 2.0], freight, 0.01)
        .expect("vertical drop onto hood must register");
    assert!(
        drop_hit.normal.z > 0.8,
        "vertical drop must preserve upward hood normal: {:?}",
        drop_hit.normal
    );

    // 5. Grounded high-speed Storm (12t, +35 m/s) vs oncoming Kamaz tractor (5.1t, -20 m/s):
    // even with a sloped ramp normal and high corner contact point, patched `resolve_bodies_impulse`
    // must prevent sky launches (`vz <= 2.0 m/s`) and somersault pitch/roll (`|wx| <= 1.6`, `|wy| <= 2.0`)
    // while keeping strong horizontal yaw spin on offset corner impacts.
    let kamaz = setup_convex_vehicle_box(
        &mut fleet,
        &mut ids,
        &mut host,
        MoverKind::VehicleBody,
        Vec3::new(0.0, 8.6, 1.0),
        [1.30, 3.235, 1.4],
        5_100.0,
    );
    let setup_pair = |f: &mut MoverFleet| {
        if let Some(s) = f.get_mut(storm) {
            s.item.mat500 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.0));
            s.item.mat596 = s.item.mat500.inverse();
            s.item.mat3172 = s.item.mat500;
            s.item.vel = [0.0, 35.0, 0.0];
            s.item.saved_vel_3300 = [0.0, 35.0, 0.0];
            s.item.local_spin = [0.0; 3];
            s.item.saved_spin_3312 = [0.0; 3];
            s.item.mass = 12_000.0;
            s.item.mass_3268 = 12_000.0;
            s.item.inertia_v404 = [29_622.0, 10_986.0, 38_608.0];
            s.item.inertia_3288 = [29_622.0, 10_986.0, 38_608.0];
        }
        if let Some(k) = f.get_mut(kamaz) {
            k.item.mat500 = Mat3x4::translation(Vec3::new(0.0, 8.6, 1.0));
            k.item.mat596 = k.item.mat500.inverse();
            k.item.mat3172 = k.item.mat500;
            k.item.vel = [0.0, -20.0, 0.0];
            k.item.saved_vel_3300 = [0.0, -20.0, 0.0];
            k.item.local_spin = [0.0; 3];
            k.item.saved_spin_3312 = [0.0; 3];
            k.item.mass = 5_100.0;
            k.item.mass_3268 = 5_100.0;
            k.item.inertia_v404 = [4_873.0, 3_298.0, 7_321.0];
            k.item.inertia_3288 = [4_873.0, 3_298.0, 7_321.0];
        }
    };

    // Retail path reproduces the catastrophic launch & somersault on a sloped ramp hit.
    fleet.set_collision_patches(false);
    setup_pair(&mut fleet);
    assert!(fleet.resolve_bodies_impulse(
        storm,
        kamaz,
        [0.0, 5.35, 2.0],
        [0.0, -0.43, -0.90],
        &mut host,
    ));
    let retail_vz = fleet.get(kamaz).unwrap().item.vel[2];
    let retail_pitch = fleet.get(kamaz).unwrap().item.local_spin[0].abs();
    assert!(
        retail_vz > 10.0 && retail_pitch > 5.0,
        "retail baseline must reproduce ramp launch/somersault: vz={retail_vz} pitch={retail_pitch}"
    );

    // Patched path keeps the tractor grounded and somersault-free on both sloped and offset corner hits.
    fleet.set_collision_patches(true);
    setup_pair(&mut fleet);
    assert!(fleet.resolve_bodies_impulse(
        storm,
        kamaz,
        [0.0, 5.35, 2.0],
        [0.0, -0.43, -0.90],
        &mut host,
    ));
    let patched_v = fleet.get(kamaz).unwrap().item.vel;
    let patched_w = fleet.get(kamaz).unwrap().item.local_spin;
    assert!(
        patched_v[2].abs() < 0.5,
        "patched co-planar impact must not launch tractor upward: {patched_v:?}"
    );
    assert!(
        patched_w[0].abs() <= 1.6 + 1e-4 && patched_w[1].abs() <= 2.0 + 1e-4,
        "patched heavy tractor pitch/roll spin must stay grounded: {patched_w:?}"
    );
    assert!(
        patched_v[1] > 15.0,
        "patched impact must still transfer full horizontal momentum: {patched_v:?}"
    );

    // Offset corner hit preserves dramatic horizontal yaw spin while suppressing pitch somersault.
    setup_pair(&mut fleet);
    assert!(fleet.resolve_bodies_impulse(
        storm,
        kamaz,
        [1.3, 5.35, 2.0],
        [0.0, -1.0, 0.0],
        &mut host,
    ));
    let corner_w = fleet.get(kamaz).unwrap().item.local_spin;
    assert!(
        corner_w[2].abs() > 4.0,
        "offset corner hit must preserve strong yaw spin: {corner_w:?}"
    );
    assert!(
        corner_w[0].abs() <= 1.6 + 1e-4,
        "offset corner hit must suppress pitch somersault: {corner_w:?}"
    );

    // 6. Mover-to-mover step must skip infinite-plane `points_below_plane` teleportation.
    setup_pair(&mut fleet);
    {
        let s = fleet.get_mut(storm).unwrap();
        s.item.mat548 = s.item.mat500;
        s.item.mat644 = s.item.mat596;
        s.item.mat1888 = s.item.mat500;
        s.item.mat1696 = Mat3x4::translation(Vec3::new(0.0, 0.5, 1.0));
        s.item.frame_move_3148 = [0.0, 0.5, 0.0];
        s.item.frame_spin_3160 = [0.0; 3];
        s.item.hist_idx_1432 = 0;
        s.item.max_hist_1680 = 4;
        s.item.allow_body_contact_1688 = false; // isolate step pose pushout
        s.item.q1464 = SceneQueryHit {
            point: Vec3::new(1.58, 5.35, 1.0),
            normal: Vec3::new(0.819, -0.574, 0.0), // 55° corner-deflected plane
            hit_mover: Some(kamaz),
            raw_flags: 1,
            ..SceneQueryHit::default()
        };
    }
    fleet.step_moving_item(storm, 0, 0.2, &mut host);
    let pos_after = fleet.get(storm).unwrap().item.mat1792;
    assert!(
        pos_after.m[9].abs() < 0.05 && (pos_after.m[10] - 0.1).abs() < 0.05,
        "mover-to-mover step must not teleport Storm sideways via infinite-plane pushout: pos=({}, {}, {})",
        pos_after.m[9],
        pos_after.m[10],
        pos_after.m[11]
    );

    // 7. End-to-end multi-frame head-on simulation (30 frames @ 60 Hz):
    // Storm (12t, +36 m/s) collides head-on with oncoming malformed-plane Bus (6.5t, -20 m/s):
    // Storm must NEVER tunnel past the Bus center (`storm.y < bus.y - 4.0` every frame).
    {
        let s = fleet.get_mut(storm).unwrap();
        s.item.mat500 = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.0));
        s.item.mat596 = s.item.mat500.inverse();
        s.item.mat548 = s.item.mat500;
        s.item.mat644 = s.item.mat596;
        s.item.mat3172 = s.item.mat500;
        s.item.vel = [0.0, 36.0, 0.0];
        s.item.saved_vel_3300 = [0.0, 36.0, 0.0];
        s.item.local_spin = [0.0; 3];
        s.item.saved_spin_3312 = [0.0; 3];
        s.item.allow_body_contact_1688 = true;
        s.item.contact_slots = [Some(bus), None, None, None, None, None];
        s.item.slot_dist_sq = [12.0 * 12.0, 1e7, 1e7, 1e7, 1e7, 1e7];
    }
    {
        let b = fleet.get_mut(bus).unwrap();
        b.item.mat500 = Mat3x4::translation(Vec3::new(0.0, 12.0, 1.0));
        b.item.mat596 = b.item.mat500.inverse();
        b.item.mat548 = b.item.mat500;
        b.item.mat644 = b.item.mat596;
        b.item.mat3172 = b.item.mat500;
        b.item.vel = [0.0, -20.0, 0.0];
        b.item.saved_vel_3300 = [0.0, -20.0, 0.0];
        b.item.local_spin = [0.0; 3];
        b.item.saved_spin_3312 = [0.0; 3];
        b.item.mass = 6_535.0;
        b.item.mass_3268 = 6_535.0;
        b.item.inertia_v404 = [21_358.0, 5_319.0, 25_588.0];
        b.item.inertia_3288 = [21_358.0, 5_319.0, 25_588.0];
        b.item.contact_slots = [Some(storm), None, None, None, None, None];
        b.item.slot_dist_sq = [12.0 * 12.0, 1e7, 1e7, 1e7, 1e7, 1e7];
    }
    let dt = host.frame_dt as f32;
    for frame in 0..30 {
        host.game_t += host.frame_dt;
        let sy = fleet.get(storm).unwrap().item.mat500.m[10];
        let by = fleet.get(bus).unwrap().item.mat500.m[10];
        let dy = by - sy;
        for (id, other) in [(storm, bus), (bus, storm)] {
            if let Some(m) = fleet.get_mut(id) {
                m.item.saved_vel_3300 = m.item.vel;
                m.item.saved_spin_3312 = m.item.local_spin;
                m.item.mat548 = m.item.mat500;
                m.item.mat644 = m.item.mat596;
                m.item.frame_move_3148 =
                    [m.item.vel[0] * dt, m.item.vel[1] * dt, m.item.vel[2] * dt];
                m.item.frame_spin_3160 = [
                    m.item.local_spin[0] * dt,
                    m.item.local_spin[1] * dt,
                    m.item.local_spin[2] * dt,
                ];
                m.item.contact_slots = [Some(other), None, None, None, None, None];
                m.item.slot_dist_sq = [dy * dy, 1e7, 1e7, 1e7, 1e7, 1e7];
            }
        }
        fleet.item_apply_84(storm, dt, 0, &mut host);
        fleet.item_apply_84(bus, dt, 0, &mut host);
        let sy_after = fleet.get(storm).unwrap().item.mat500.m[10];
        let by_after = fleet.get(bus).unwrap().item.mat500.m[10];
        let bus_vz = fleet.get(bus).unwrap().item.vel[2];
        let bus_pitch = fleet.get(bus).unwrap().item.local_spin[0].abs();
        assert!(
            by_after - sy_after > 8.0,
            "frame {frame}: Storm must never drive through Bus: storm_y={sy_after:.2} bus_y={by_after:.2}"
        );
        assert!(
            bus_vz < 3.0 && bus_pitch <= 2.0,
            "frame {frame}: Bus must stay grounded without somersault: vz={bus_vz:.2} pitch={bus_pitch:.2}"
        );
    }
}

#[test]
fn dev053_gas_pump_detonation_requires_real_impact_not_parallel_graze() {
    use super::sweeps::is_real_pump_impact;

    // Retail ZilR CG-local bounds: half-width 1.30 m, length [-5.69, +6.03].
    let zil_bounds = [-1.30_f32, 1.30, 6.03, -5.69, 3.15, -0.69];
    let inv_id = Mat3x4::IDENTITY;

    // 1. Direct frontal impact (>= 5 m/s, pump within bumper width) -> detonates.
    assert!(is_real_pump_impact(
        [0.0, 10.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 6.4, 0.75],
        &inv_id,
        zil_bounds,
    ));
    // Off-center front bumper impact (x = 1.10 within ±1.30) -> detonates.
    assert!(is_real_pump_impact(
        [0.0, 8.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.10, 6.4, 0.75],
        &inv_id,
        zil_bounds,
    ));
    // Broadside skid impact (vx = 7.5 m/s into pump along body length) -> detonates.
    assert!(is_real_pump_impact(
        [7.5, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.7, 1.0, 0.75],
        &inv_id,
        zil_bounds,
    ));
    // 45-degree world-angle direct approach into pump -> detonates.
    let rot45 = Mat3x4::rotation_z(core::f32::consts::FRAC_PI_4);
    let inv45 = rot45.inverse();
    let fwd45 = openkor_math::Vec3::new(0.0, 1.0, 0.0).transform_point(&rot45);
    assert!(is_real_pump_impact(
        [fwd45.x * 9.0, fwd45.y * 9.0, 0.0],
        [-fwd45.x, -fwd45.y, 0.0],
        [fwd45.x * 6.4, fwd45.y * 6.4, 0.75],
        &inv45,
        zil_bounds,
    ));

    // 2. Slow frontal bump (< 5.0 m/s) -> must NOT detonate.
    assert!(!is_real_pump_impact(
        [0.0, 4.5, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 6.4, 0.75],
        &inv_id,
        zil_bounds,
    ));

    // 3. High-speed parallel side-wall graze (20 m/s forward, normal purely lateral) -> must NOT detonate.
    assert!(!is_real_pump_impact(
        [0.0, 20.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.65, 0.0, 0.75],
        &inv_id,
        zil_bounds,
    ));

    // 4. Tight roadside corner-aura clip (au_030 / aj_025 highway right lane: dx = 1.65 m outside
    //    ±1.30 m bumper, normal = (-0.78, -0.62, 0) at 18 m/s) -> must NOT detonate.
    assert!(!is_real_pump_impact(
        [0.0, 18.0, 0.0],
        [-0.78, -0.62, 0.0],
        [1.65, 6.3, 0.75],
        &inv_id,
        zil_bounds,
    ));
    // Same check for wide Storm (half-width 1.58 m) passing on au_030 (dx = 1.65 m):
    let storm_bounds = [-1.58_f32, 1.58, 5.35, -5.35, 3.0, -0.7];
    assert!(!is_real_pump_impact(
        [0.0, 18.0, 0.0],
        [-0.60, -0.80, 0.0],
        [1.65, 5.6, 0.75],
        &inv_id,
        storm_bounds,
    ));

    // 5. Asset-free end-to-end `item_point_contacts` wiring check (covers `item_sphere_contact` ->
    //    `record_contact` normal flip -> `is_real_pump_impact` -> `on_gate_passed`).
    use crate::host::SharpPointGroup;
    struct PumpContactHost {
        inner: MockSceneHost,
        sharp_groups: Vec<SharpPointGroup>,
        sphere_hit_normal: Vec3,
        gates: Vec<i32>,
    }
    impl SceneHost for PumpContactHost {
        fn node_root(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_root(n)
        }
        fn node_parent(&mut self, n: HostNodeHandle) -> HostNodeHandle {
            self.inner.node_parent(n)
        }
        fn node_name(&mut self, n: HostNodeHandle) -> Option<String> {
            self.inner.node_name(n)
        }
        fn query_room_transition(
            &mut self,
            r: HostNodeHandle,
            a: Vec3,
            b: Vec3,
        ) -> Option<HostNodeHandle> {
            self.inner.query_room_transition(r, a, b)
        }
        fn lookup_room_with_flag(
            &mut self,
            r: HostNodeHandle,
            a: Vec3,
            b: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            self.inner.lookup_room_with_flag(r, a, b)
        }
        fn node_get_local_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_local_matrix(n)
        }
        fn node_get_world_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
            self.inner.node_get_world_matrix(n)
        }
        fn node_apply_matrix(&mut self, n: HostNodeHandle, m: Mat3x4, c: bool) {
            self.inner.node_apply_matrix(n, m, c)
        }
        fn switch_select(&mut self, n: HostNodeHandle, i: i32, c: bool) {
            self.inner.switch_select(n, i, c)
        }
        fn query_scene(
            &mut self,
            kind: SceneQueryKind,
            _skip: Option<MoverId>,
            _room: HostNodeHandle,
            from: Vec3,
            to: Vec3,
            _radius: f32,
        ) -> Option<SceneQueryHit> {
            if kind == SceneQueryKind::BodySharpSphere {
                Some(SceneQueryHit {
                    point: from,
                    normal: self.sphere_hit_normal,
                    dir: to,
                    raw_flags: 1,
                    ..SceneQueryHit::default()
                })
            } else {
                None
            }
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
        fn on_fx_event(&mut self, e: SceneFxEvent) {
            self.inner.on_fx_event(e)
        }
        fn on_knock_over_node(&mut self, c: SceneKnockOverCmd) {
            self.inner.on_knock_over_node(c)
        }
        fn on_fatal(&mut self, m: &str) {
            self.inner.on_fatal(m)
        }
        fn query_sharp_points(
            &mut self,
            _room: HostNodeHandle,
            _center: Vec3,
            _radius: f32,
        ) -> Vec<SharpPointGroup> {
            self.sharp_groups.clone()
        }
        fn on_gate_passed(&mut self, _room: HostNodeHandle, _pos: Vec3, gate_slot: i32) -> bool {
            self.gates.push(gate_slot);
            true
        }
    }

    let mut fleet = MoverFleet::new();
    let mut ids = ObjectIdPool::new();
    let mut host = PumpContactHost {
        inner: MockSceneHost::standard(),
        sharp_groups: Vec::new(),
        sphere_hit_normal: Vec3::new(1.0, 0.0, 0.0),
        gates: Vec::new(),
    };
    let id = fleet.spawn_body(&SpawnMoverParams::default(), &mut ids, &mut host);
    {
        let b = fleet.get_mut(id).unwrap();
        b.item.body_type_392 = 2;
        b.move_mode = 3;
        b.item.radius_3272 = 8.0;
        b.item.speed_3460 = 15.0;
        b.item.mat500 = Mat3x4::IDENTITY;
        b.item.mat596 = Mat3x4::IDENTITY;
        b.item.saved_vel_452 = [0.0, 15.0, 0.0];
        b.box_bounds = zil_bounds;
    }
    let pump_msg = SharpPointMessage {
        msg: 2,
        kind: 3,
        value_word: 2,
        target_handle: HostNodeHandle::NULL,
        text_pair: (String::new(), String::new()),
    };
    let step_m = Mat3x4::translation(Vec3::new(0.0, 0.25, 0.0));

    // (a) Parallel side-graze (outward truck normal +X -> record_contact flips to -X, pump at x=1.65):
    // solid contact & flags_892 |= 4 are preserved, but on_gate_passed must NOT fire.
    host.sphere_hit_normal = Vec3::new(1.0, 0.0, 0.0);
    host.sharp_groups = vec![SharpPointGroup {
        node: HostNodeHandle::NULL,
        list_obj: HostNodeHandle::NULL,
        node_world_mat: Mat3x4::IDENTITY,
        local_points: vec![Vec3::new(1.65, 0.0, 0.75)],
        is_sphere: true,
        radius: 0.45,
        message: Some(pump_msg.clone()),
    }];
    let mut cs_graze = ContactSet::new();
    let res_graze = fleet.item_point_contacts(id, &step_m, &mut cs_graze, &mut host);
    assert_eq!(
        res_graze, -1,
        "solid sharp-sphere contact must still record"
    );
    assert_eq!(cs_graze.len(), 1);
    assert_ne!(fleet.get(id).unwrap().item.flags_892 & 4, 0);
    assert!(
        host.gates.is_empty(),
        "parallel graze in item_point_contacts must NOT trigger gas pump detonation"
    );

    // (b) Direct frontal ram (outward truck normal +Y -> record_contact flips to -Y, pump at x=0.0):
    // MUST trigger on_gate_passed(slot=2) and increment gate_bonus_hits.
    host.sphere_hit_normal = Vec3::new(0.0, 1.0, 0.0);
    host.sharp_groups[0].local_points = vec![Vec3::new(0.0, 6.4, 0.75)];
    let mut cs_ram = ContactSet::new();
    let res_ram = fleet.item_point_contacts(id, &step_m, &mut cs_ram, &mut host);
    assert_eq!(res_ram, -1);
    assert_eq!(host.gates, vec![2]);
    assert_eq!(fleet.get(id).unwrap().item.gate_bonus_hits, 1);
}
