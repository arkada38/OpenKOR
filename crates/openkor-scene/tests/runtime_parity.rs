use openkor_formats::b3d::{B3dInts3, B3dLightKind};
use openkor_math::{Mat3x4, Plane, Vec3};
use openkor_scene::{
    BoundingSphere, CamAvoidState, CamNearContext, CamProbeResult, ChaseCamera, ChaseCameraInput,
    ClusterId, ClusterRefEdge, EffectFadeMode, EffectInstance, EffectKind, EffectPool, FaderList,
    FaderManager, GlowConeMode, MAX_SHARP_POINTS, MatrixApplyMode, MatrixMode, NodeId,
    PortalGeometry, QueryFlags, SceneGraph, SceneNode, SceneNodeKind, ScenePolygon, SceneShape,
    SpatialQuery, SwitchAnimator, TracksideCameraPoint, TvCamera, TvCameraMode, VehGlowCone,
    VehGlowTable, VisibilityCamera, WayPath, cam_avoid_objects, cam_avoid_objects_with,
    cast_ray_node, collect_visible, compute_pyramid_fov, matrix_from_pose, node_world_matrix,
    trace_ray_pushout,
};

fn make_node(
    cluster: ClusterId,
    name: &str,
    raw_kind: u32,
    parent: Option<NodeId>,
    sphere: BoundingSphere,
    slots: Vec<Vec<NodeId>>,
    kind: SceneNodeKind,
) -> SceneNode {
    SceneNode {
        id: NodeId(0),
        cluster,
        alive: true,
        name: name.to_owned(),
        raw_kind,
        parent,
        flags: 0,
        sphere,
        slots,
        kind,
    }
}

fn make_wall_room(g: &mut SceneGraph, c: ClusterId, name: &str, wall_y: f32) -> NodeId {
    let poly = ScenePolygon::from_points(vec![
        Vec3::new(-10.0, wall_y, -5.0),
        Vec3::new(10.0, wall_y, -5.0),
        Vec3::new(10.0, wall_y, 5.0),
        Vec3::new(-10.0, wall_y, 5.0),
    ]);
    let trig = g.insert_node(make_node(
        c,
        "wall_proxy",
        9,
        None,
        BoundingSphere::new(Vec3::new(0.0, wall_y, 0.0), 20.0),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Polygons(vec![poly]),
            info: B3dInts3 {
                a: 1,
                b: 2,
                values: vec![],
            },
        },
    ));
    let wall_grp = g.insert_node(make_node(
        c,
        "wall_grp",
        5,
        None,
        BoundingSphere::new(Vec3::new(0.0, wall_y, 0.0), 20.0),
        vec![vec![]],
        SceneNodeKind::NamedGroup {
            target_ref: "wall_proxy".to_owned(),
            target_node: Some(trig),
        },
    ));
    let room = g.insert_node(make_node(
        c,
        name,
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![wall_grp]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    if let Some(n) = g.node_mut(wall_grp) {
        n.parent = Some(room);
    }
    room
}

#[test]
fn cluster_refcount_unmount_portal_unlink_and_duplicate_name_restoration() {
    let mut g = SceneGraph::new();
    let c_a = g.add_empty_cluster("mod_a");
    let c_b = g.add_empty_cluster("mod_b");

    // Refcount transitions: starts at 1 -> release 1->0 -> acquire 0->1 -> acquire 1->2 -> release 2->1
    assert_eq!(g.release_cluster(c_a), ClusterRefEdge::Released);
    assert!(!g.cluster(c_a).unwrap().ram_loaded);
    assert_eq!(g.release_cluster(c_a), ClusterRefEdge::NoChange);
    assert_eq!(g.acquire_cluster(c_a), ClusterRefEdge::Acquired);
    assert!(g.cluster(c_a).unwrap().ram_loaded);
    assert_eq!(g.acquire_cluster(c_a), ClusterRefEdge::NoChange);
    assert_eq!(g.release_cluster(c_a), ClusterRefEdge::NoChange);

    // Duplicate name across two clusters + cross-cluster portal from c_a -> c_b
    let room_a = g.insert_node(make_node(
        c_a,
        "room_a",
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 20.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let dup_b = g.insert_node(make_node(
        c_b,
        "shared_obj",
        15,
        None,
        BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 20.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let dup_a = g.insert_node(make_node(
        c_a,
        "shared_obj",
        15,
        None,
        BoundingSphere::new(Vec3::new(0.0, 40.0, 0.0), 20.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let portal = g.insert_node(make_node(
        c_a,
        "door_ab",
        14,
        Some(room_a),
        BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 5.0),
        vec![],
        SceneNodeKind::Portal(PortalGeometry::from_corners(
            Vec3::new(-2.0, 10.0, -2.0),
            Vec3::new(2.0, 10.0, 2.0),
            false,
            Some("mod_b".to_owned()),
            "shared_obj".to_owned(),
        )),
    ));
    g.attach_child(room_a, 0, portal);
    g.resolve_links();

    // First-registered `dup_b` wins; portal resolves to `dup_b`.
    assert_eq!(g.find_by_name("shared_obj"), Some(dup_b));
    match &g.node(portal).unwrap().kind {
        SceneNodeKind::Portal(p) => assert_eq!(p.resolved_target, Some(dup_b)),
        _ => panic!("expected portal"),
    }

    // Unmount `c_b`: portal target clears, `shared_obj` restores to surviving `dup_a`,
    // `dup_b` is tombstoned while surviving IDs remain stable.
    assert!(g.unmount_cluster(c_b));
    assert!(g.cluster(c_b).is_none());
    assert!(g.node(dup_b).is_none());
    assert_eq!(g.find_by_name("shared_obj"), Some(dup_a));
    match &g.node(portal).unwrap().kind {
        SceneNodeKind::Portal(p) => assert_eq!(p.resolved_target, None),
        _ => panic!("expected portal"),
    }
    // Spatial and visibility queries safely skip tombstoned nodes.
    let mut q = SpatialQuery::new(Vec3::ZERO, Vec3::new(0.0, 5.0, 0.0), 0.0);
    assert_eq!(cast_ray_node(&g, dup_b, QueryFlags(4), &mut q, None), 0);
    let vis = collect_visible(&g, dup_b, &VisibilityCamera::default());
    assert!(vis.packets.is_empty());
}

#[test]
fn bsp_and_portal_straddle_splitting_and_split_piece_recycling() {
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("world");

    // Empty room refuses insertion unless `disable_split == true` (retail `SceneNode5fcaf0_Pass`).
    let empty_room = g.insert_node(make_node(
        c,
        "empty_room",
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let (inst, _mat) = g.spawn_dynamic_instance(
        c,
        "truck",
        Mat3x4::translation(Vec3::new(0.5, 0.0, 0.0)),
        None,
        BoundingSphere::new(Vec3::ZERO, 2.0),
        Some(10),
    );
    assert!(!g.insert_into_room(empty_room, inst, false));
    assert!(g.node(inst).unwrap().parent.is_none());
    assert!(g.insert_into_room(empty_room, inst, true));
    assert_eq!(g.node(inst).unwrap().parent, Some(empty_room));
    g.detach_node(inst);

    // Room with BSP plane x = 0 (normal +X, d = 0)
    let bsp = g.insert_node(make_node(
        c,
        "bsp_x",
        7,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![], vec![], vec![]],
        SceneNodeKind::PlaneOrder {
            plane: Plane::new(Vec3::new(1.0, 0.0, 0.0), 0.0),
        },
    ));
    let room_bsp = g.insert_node(make_node(
        c,
        "room_bsp",
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    g.attach_child(room_bsp, 0, bsp);

    // Place `inst` at x = 0.5 with radius 2.0 -> straddles x = 0!
    assert!(g.place_world_relink(
        inst,
        Some(room_bsp),
        Mat3x4::translation(Vec3::new(0.5, 0.0, 0.0)),
        false,
        false,
        true
    ));
    assert_eq!(g.node(inst).unwrap().parent, Some(bsp));
    assert!(g.node(bsp).unwrap().slots[0].contains(&inst));

    let (piece_id, orig_clip) = match &g.node(inst).unwrap().kind {
        SceneNodeKind::Instance {
            split_sibling,
            clip_plane,
            ..
        } => (
            split_sibling.expect("split piece created"),
            clip_plane.expect("orig clip"),
        ),
        _ => panic!("expected instance"),
    };
    assert!(g.node(bsp).unwrap().slots[2].contains(&piece_id));
    match &g.node(piece_id).unwrap().kind {
        SceneNodeKind::Instance {
            split_piece,
            target_node,
            clip_plane,
            ..
        } => {
            assert!(*split_piece);
            assert_eq!(*target_node, Some(inst));
            let pc = clip_plane.expect("piece clip");
            assert!((pc.normal.x + orig_clip.normal.x).abs() < 1e-6);
        }
        _ => panic!("expected split instance"),
    }

    // Repeated relinking recycles the exact same split-piece NodeId slot (zero node leak!).
    let nodes_before = g.nodes().len();
    for step in 0..20 {
        let x = 0.25 + (step % 2) as f32 * 0.25;
        assert!(g.place_world_relink(
            inst,
            Some(room_bsp),
            Mat3x4::translation(Vec3::new(x, 0.0, 0.0)),
            false,
            false,
            false
        ));
    }
    assert_eq!(g.nodes().len(), nodes_before);

    // Out-of-world detach cleans up `split_sibling` and clears `clip_plane`.
    assert!(g.place_world_relink(inst, None, Mat3x4::IDENTITY, true, false, true));
    assert!(g.node(piece_id).is_none());
    match &g.node(inst).unwrap().kind {
        SceneNodeKind::Instance {
            split_sibling,
            clip_plane,
            ..
        } => {
            assert!(split_sibling.is_none());
            assert!(clip_plane.is_none());
        }
        _ => panic!("expected instance"),
    }

    // Portal straddle splitting across two rooms.
    let room_left = g.insert_node(make_node(
        c,
        "room_left",
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let room_right = g.insert_node(make_node(
        c,
        "room_right",
        15,
        None,
        BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let dummy_child = g.insert_node(make_node(
        c,
        "right_marker",
        9,
        Some(room_right),
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::PointCloud { points: vec![] },
    ));
    g.attach_child(room_right, 0, dummy_child);

    let mut portal_geom = PortalGeometry::from_corners(
        Vec3::new(-5.0, 10.0, -5.0),
        Vec3::new(5.0, 10.0, 5.0),
        false,
        None,
        "room_right".to_owned(),
    );
    portal_geom.resolved_target = Some(room_right);
    let portal = g.insert_node(make_node(
        c,
        "p_lr",
        14,
        Some(room_left),
        BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 10.0),
        vec![],
        SceneNodeKind::Portal(portal_geom),
    ));
    g.attach_child(room_left, 0, portal);

    assert!(g.place_world_relink(
        inst,
        Some(room_left),
        Mat3x4::translation(Vec3::new(0.0, 9.5, 0.0)),
        false,
        false,
        true
    ));
    let portal_piece = match &g.node(inst).unwrap().kind {
        SceneNodeKind::Instance { split_sibling, .. } => split_sibling.expect("portal split piece"),
        _ => panic!("expected instance"),
    };
    assert_eq!(g.node(portal_piece).unwrap().parent, Some(room_right));
    assert_eq!(g.node(inst).unwrap().parent, Some(room_left));
}

#[test]
fn runtime_mutations_and_retail_exact_probe_walk() {
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("env");

    // Matrix apply modes (0=overwrite, 1=pre, 2=post) + DynamicPoseSlot
    let mat_node = g.spawn_dynamic_matrix(c, "m0", Mat3x4::IDENTITY, MatrixMode::WorldOnly);
    assert!(g.apply_matrix(
        mat_node,
        Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)),
        MatrixApplyMode::Overwrite,
        true
    ));
    assert!(g.apply_matrix(
        mat_node,
        Mat3x4::translation(Vec3::new(0.0, 5.0, 0.0)),
        MatrixApplyMode::PostMultiply,
        false
    ));
    let (wm, _) = node_world_matrix(&g, mat_node);
    assert!((wm.m[9] - 10.0).abs() < 1e-5 && (wm.m[10] - 5.0).abs() < 1e-5);
    match &g.node(mat_node).unwrap().kind {
        SceneNodeKind::Matrix { pose, .. } => {
            let mid = pose.interpolate(0.5);
            assert!((mid.m[9] - 10.0).abs() < 1e-5 && (mid.m[10] - 2.5).abs() < 1e-5);
        }
        _ => panic!("expected matrix"),
    }

    // Switch + refer_* indirection
    let sw_ref = g.insert_node(make_node(
        c,
        "sw_ref",
        18,
        None,
        BoundingSphere::default(),
        vec![vec![], vec![]],
        SceneNodeKind::Switch {
            active_slot: 0,
            refer_target: None,
            refer_node: None,
        },
    ));
    let sw_child = g.insert_node(make_node(
        c,
        "sw_child",
        18,
        None,
        BoundingSphere::default(),
        vec![vec![], vec![]],
        SceneNodeKind::Switch {
            active_slot: 0,
            refer_target: Some("sw_ref".to_owned()),
            refer_node: Some(sw_ref),
        },
    ));
    assert!(g.select_switch(sw_ref, 1));
    assert!(!g.select_switch(sw_ref, 2)); // out of bounds
    assert_eq!(g.selected_switch(sw_ref), 1);
    assert_eq!(g.effective_switch_slot(sw_child), Some(1));

    // Light RGB (`extra`) vs opacity (`color[3]`) + `global_pass` (`i140`)
    let lamp = g.spawn_dynamic_light(
        c,
        "lamp",
        B3dLightKind::Point,
        Vec3::ZERO,
        Vec3::ZERO,
        [1.0, 0.0, 0.02, 1.0],
        [0.8, 0.6, 0.4],
        true,
    );
    assert!(g.set_light_color(lamp, [1.0, 0.5, 0.25]));
    assert_eq!(g.light_color(lamp), Some([1.0, 0.5, 0.25]));
    assert!(g.set_light_alpha(lamp, 0.35));
    assert!((g.light_alpha(lamp).unwrap() - 0.35).abs() < 1e-6);

    // Hidden flag & pending-delete reap
    assert!(g.set_node_hidden(lamp, true));
    assert!(g.is_node_hidden(lamp));
    let root = g.insert_node(make_node(
        c,
        "root",
        15,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    g.attach_child(root, 0, lamp);
    g.mark_pending_delete(lamp);
    assert_eq!(g.reap_pending_deletes(root), 1);
    assert!(g.node(lamp).is_none());

    // Retail-exact `probe_walk`:
    // - PlaneOrder walks slots 0 & 1 ONLY (not slot 2)
    // - Instance skips ONLY `(flags & 8) != 0` (NOT `flags & 1`)
    // - TransformGroup / Instance transform probe point by `inv(world_node)`
    let trig_s0 = g.insert_node(make_node(
        c,
        "t0",
        9,
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::SphereInside {
                center: Vec3::ZERO,
                radius: 5.0,
            },
            info: B3dInts3 {
                a: 10,
                b: 1,
                values: vec![],
            },
        },
    ));
    let trig_s2 = g.insert_node(make_node(
        c,
        "t2",
        9,
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::SphereInside {
                center: Vec3::ZERO,
                radius: 5.0,
            },
            info: B3dInts3 {
                a: 20,
                b: 2,
                values: vec![],
            },
        },
    ));
    let bsp = g.insert_node(make_node(
        c,
        "bsp",
        7,
        None,
        BoundingSphere::default(),
        vec![vec![trig_s0], vec![], vec![trig_s2]],
        SceneNodeKind::PlaneOrder {
            plane: Plane::new(Vec3::new(1.0, 0.0, 0.0), 0.0),
        },
    ));
    let trig_inst_target = g.insert_node(make_node(
        c,
        "t_inst",
        9,
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::SphereInside {
                center: Vec3::ZERO,
                radius: 2.0,
            },
            info: B3dInts3 {
                a: 30,
                b: 3,
                values: vec![],
            },
        },
    ));
    let (inst_hidden_bit0, _) = g.spawn_dynamic_instance(
        c,
        "inst_bit0",
        Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)),
        Some(trig_inst_target),
        BoundingSphere::default(),
        None,
    );
    g.set_node_hidden(inst_hidden_bit0, true); // bit 0 must NOT skip probe_walk!
    let (inst_skip_bit8, _) = g.spawn_dynamic_instance(
        c,
        "inst_bit8",
        Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0)),
        Some(trig_inst_target),
        BoundingSphere::default(),
        None,
    );
    g.node_mut(inst_skip_bit8).unwrap().flags = 8; // bit 3 MUST skip probe_walk!

    g.attach_child(root, 0, bsp);
    g.attach_child(root, 0, inst_hidden_bit0);
    g.attach_child(root, 0, inst_skip_bit8);

    let hits_origin = g.probe_walk(root, Vec3::ZERO);
    assert_eq!(hits_origin.len(), 1);
    assert_eq!(hits_origin[0].a, 10); // slot 2 (`a == 20`) MUST NOT trigger!

    let hits_at_10 = g.probe_walk(root, Vec3::new(10.5, 0.0, 0.0));
    assert_eq!(hits_at_10.len(), 1);
    assert_eq!(hits_at_10[0].a, 30); // `inst_hidden_bit0` triggers once; `inst_skip_bit8` skipped!
}

#[test]
fn tv_camera_chase_camera_occlusion_and_pyramid_fov() {
    // Pyramid FOV
    let (fw0, fh0) = compute_pyramid_fov(false, -1.0, 1280, 960);
    assert!((fh0 - 1.6).abs() < 1e-6);
    assert!((fw0 - 1.2).abs() < 1e-6);
    let (fw1, fh1) = compute_pyramid_fov(true, 1.6, 1600, 900);
    assert!((fh1 - 2.0).abs() < 1e-6);
    assert!((fw1 - 1.125).abs() < 1e-6);

    // Shot cycle order [2, 4, 1, 0, 3, 1]
    assert_eq!(
        TvCameraMode::FixedRear.next_in_cycle(),
        TvCameraMode::Circle
    );
    assert_eq!(
        TvCameraMode::CarFollow.next_in_cycle(),
        TvCameraMode::RoadLow
    );
    assert_eq!(
        TvCameraMode::Circle.next_in_cycle(),
        TvCameraMode::CarFollow
    );
    assert_eq!(
        TvCameraMode::RoadAbove.next_in_cycle(),
        TvCameraMode::FixedRear
    );
    assert_eq!(
        TvCameraMode::RoadLow.next_in_cycle(),
        TvCameraMode::RoadAbove
    );
    assert_eq!(
        TvCameraMode::Trackside.next_in_cycle(),
        TvCameraMode::CarFollow
    );

    // Build a room with a solid wall at y = 5.0 and a road WayPath along +Y.
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("cam_test");
    let room = make_wall_room(&mut g, c, "cam_room", 5.0);
    if let Some(SceneNodeKind::Room { ways, .. }) = g.node_mut(room).map(|n| &mut n.kind) {
        ways.push(WayPath {
            name: "way0".to_owned(),
            points: vec![Vec3::new(0.0, -50.0, 0.0), Vec3::new(0.0, 50.0, 0.0)],
            a: 0,
            b: 0,
            width: 10.0,
        });
    }

    // `trace_ray_pushout`: ray from (0, 0, 0) -> (0, 10, 0) hits wall at y = 5.0 and pushes back!
    let (hit_room, pushed, hit_any) = trace_ray_pushout(
        &g,
        room,
        Vec3::ZERO,
        Vec3::new(0.0, 10.0, 0.0),
        4,
        None,
        None,
    );
    assert_eq!(hit_room, room);
    assert!(hit_any);
    assert!(pushed.y < 5.0, "expected pushed.y < 5.0, got {}", pushed.y);

    // `cam_avoid_objects` avoids wall and updates persistent hysteresis state.
    let mut avoid = CamAvoidState::default();
    let car_mat = Mat3x4::IDENTITY;
    let (_, safe_pos) = cam_avoid_objects(
        &g,
        room,
        &car_mat,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 10.0, 1.0),
        CamNearContext::default(),
        &mut avoid,
        None,
    );
    assert!(safe_pos.y < 5.0 || safe_pos.x.abs() > 0.1 || safe_pos.z > 1.2);

    // `TvCamera`: trackside proximity (< 20.0) switches to Trackside mode; circle & follow step cleanly.
    let mut tv = TvCamera::new();
    let trackside = [TracksideCameraPoint {
        pos: Vec3::new(0.0, -30.0, 0.0),
        frame: Mat3x4::translation(Vec3::new(5.0, -30.0, 3.0)),
        room_name: "cam_room".to_owned(),
    }];
    let car_far = Mat3x4::translation(Vec3::new(0.0, -100.0, 0.0));
    tv.start_mode(
        &g,
        TvCameraMode::Circle,
        room,
        car_far,
        Vec3::ZERO,
        1.0,
        0.016,
        None,
        None,
    );
    let res = tv.update(
        &g,
        0.016,
        1.016,
        true,
        false,
        car_far,
        room,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::ZERO,
        CamNearContext::default(),
        &trackside,
        None,
    );
    assert!(res.is_some());
    assert_eq!(tv.mode, TvCameraMode::Circle);

    // Move car within 20.0 units of trackside point -> switches to Trackside mode.
    let car_near = Mat3x4::translation(Vec3::new(0.0, -25.0, 0.0));
    tv.update(
        &g,
        0.016,
        1.032,
        true,
        false,
        car_near,
        room,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::ZERO,
        CamNearContext::default(),
        &trackside,
        None,
    );
    assert_eq!(tv.mode, TvCameraMode::Trackside);

    // `ChaseCamera`: trailer vs non-trailer zoom limits + smoothing.
    let mut chase = ChaseCamera::new();
    chase.reset(12.0);
    let (_, pose_a) = chase.step(
        &g,
        0.1,
        0.5,
        ChaseCameraInput {
            zoom_out: true,
            allow_zoom: true,
            ..Default::default()
        },
        &car_far,
        Vec3::new(0.0, 0.0, 1.0),
        false,
        room,
        CamNearContext::default(),
        None,
    );
    assert!(chase.distance > 12.0);
    assert!(pose_a.m[10] < -100.0); // behind the car along -Y

    // With trailer (`farZ = 25`), zooming out from 20.0 advances further; without trailer (`farZ = 15`), stops.
    chase.distance = 20.0;
    chase.step(
        &g,
        0.1,
        0.5,
        ChaseCameraInput {
            zoom_out: true,
            allow_zoom: true,
            ..Default::default()
        },
        &car_far,
        Vec3::new(0.0, 0.0, 1.0),
        false,
        room,
        CamNearContext::default(),
        None,
    );
    assert!((chase.distance - 20.0).abs() < 1e-9);
    chase.step(
        &g,
        0.1,
        0.5,
        ChaseCameraInput {
            zoom_out: true,
            allow_zoom: true,
            ..Default::default()
        },
        &car_far,
        Vec3::new(0.0, 0.0, 1.0),
        true,
        room,
        CamNearContext::default(),
        None,
    );
    assert!((chase.distance - 21.5).abs() < 1e-9);
}

#[test]
fn effects_pool_glow_cones_switch_animator_and_faders() {
    // 1. EffectPool kinematics, spark_count, BallisticPiece `n == 1` guard, determinism.
    let mut pool = EffectPool::new();
    let h_smoke = pool.spawn(EffectInstance {
        kind: EffectKind::SmokePuff,
        fade_mode: EffectFadeMode::Fade,
        pos: Vec3::new(0.0, 0.0, 1.0),
        anchor: Vec3::new(0.0, 0.0, 0.5),
        vel: Vec3::new(0.0, 0.0, 2.0),
        spin_vec: Vec3::new(0.1, 0.0, 0.0),
        duration: 5.0,
        start_width: 1.0,
        end_width: 3.0,
        start_height: 1.0,
        end_height: 3.0,
        spin_rate: 1.5,
        spin_growth: 0.2,
        ..Default::default()
    });
    assert_eq!(pool.spark_count(), 1);

    let h_piece = pool.spawn(EffectInstance {
        kind: EffectKind::BallisticPiece,
        pos: Vec3::new(0.0, 0.0, 1.0),
        sphere_pos: Vec3::new(0.0, 0.0, 1.0),
        vel: Vec3::new(0.0, 1.5, 0.0), // moves 0.15 in 0.1s -> n == 1 trail!
        emit_trail: true,
        floor_z: -50.0,
        ..Default::default()
    });

    let mut seed: u32 = 12345;
    let next_rng = |s: &mut u32| -> i32 {
        *s = s.wrapping_mul(214_013).wrapping_add(2_531_011);
        ((*s >> 16) & 0x7fff) as i32
    };

    let out = pool.step_all(0.1, Some(3.0), Some(2.0), || next_rng(&mut seed));
    assert_eq!(out.expired_count, 0);
    // `n == 1` trail must be finite (no `0/0` NaN!).
    assert_eq!(out.spawned_trails.len(), 1);
    assert!(out.spawned_trails[0].size.is_finite());
    assert!(out.spawned_trails[0].size > 0.0);
    // SmokePuff duration override applied (`g_6f6a70 = 2.0`).
    assert!((pool.get(h_smoke).unwrap().duration - 2.0).abs() < 1e-6);
    assert!(pool.get(h_piece).unwrap().pos.z < 1.0);

    // Expire SmokePuff and verify `spark_count` decrements & stale handle is rejected.
    let out2 = pool.step_all(2.5, Some(3.0), Some(2.0), || next_rng(&mut seed));
    assert_eq!(out2.expired_count, 1);
    assert_eq!(pool.spark_count(), 0);
    assert!(pool.get(h_smoke).is_none());

    // 2. VehGlowTable: 50-slot cap, narrow/wide cones, vertical-ray fallback, clip_segment, ratio, pack.
    let cone_long = VehGlowCone::from_ray(
        1,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 1.0, 0.0),
        GlowConeMode::NarrowLong,
    );
    assert!((cone_long.spread_far - 3.3).abs() < 1e-5);
    let t_inside = cone_long.clip_segment(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, 2.0, 0.0));
    assert_eq!(t_inside, Some(1.0));
    let t_exit = cone_long.clip_segment(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, 10.0, 0.0));
    assert!(t_exit.is_some() && t_exit.unwrap() > 0.0 && t_exit.unwrap() < 1.0);
    assert!(
        cone_long
            .clip_segment(Vec3::new(0.0, -2.0, 0.0), Vec3::new(0.0, 1.0, 0.0))
            .is_none()
    );
    let ratio_mid = cone_long.distance_ratio(Vec3::new(0.0, 1.675, 0.0));
    assert!((ratio_mid - 0.5).abs() < 1e-4);

    // Vertical ray (`|cross(dir, Z)| < 0.005`) falls back to `AXIS_X` without NaN.
    let cone_vert = VehGlowCone::from_ray(
        2,
        0,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, 1.0),
        GlowConeMode::Wide,
    );
    for pl in &cone_vert.planes {
        assert!(pl.normal.x.is_finite() && pl.normal.y.is_finite() && pl.normal.z.is_finite());
        assert!(pl.d.is_finite());
    }

    let mut glow_tbl = VehGlowTable::new();
    assert!(glow_tbl.upsert(cone_long).is_some());
    assert!(glow_tbl.find_active(1, 0).is_some());
    glow_tbl.pack();
    assert_eq!(glow_tbl.len(), 1);
    assert!(glow_tbl.find_active(1, 0).is_none()); // `active` cleared after pack
    glow_tbl.pack();
    assert!(glow_tbl.is_empty());

    // 3. SwitchAnimator (`Wob5a3e00`)
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("fx");
    let sw = g.insert_node(make_node(
        c,
        "anim_sw",
        18,
        None,
        BoundingSphere::default(),
        vec![vec![], vec![], vec![], vec![]],
        SceneNodeKind::Switch {
            active_slot: 0,
            refer_target: None,
            refer_node: None,
        },
    ));
    let anim = SwitchAnimator {
        target: sw,
        frame_count: 4,
        period: 2.0,
    };
    assert_eq!(anim.step(&mut g, 1.25), Some(2)); // frac(1.25 / 2.0) * 4 = 2.5 -> 2
    assert_eq!(g.selected_switch(sw), 2);

    // 4. FaderManager (`WobFader` / `"ThrowLamp"`)
    let lights_root = g.insert_node(make_node(
        c,
        "background",
        15,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let mut faders = FaderManager::new();
    assert!(
        faders
            .start(
                &mut g,
                c,
                Some(lights_root),
                Vec3::ZERO,
                f32::NAN,
                1.0,
                0.01,
                10.0
            )
            .is_none()
    );
    assert!(
        faders
            .start(
                &mut g,
                c,
                Some(lights_root),
                Vec3::ZERO,
                0.04,
                1.0,
                0.01,
                10.0
            )
            .is_none()
    );

    let l_clamped = faders
        .start(
            &mut g,
            c,
            Some(lights_root),
            Vec3::new(1.0, 2.0, 3.0),
            2.5,
            2.0,
            0.02,
            10.0,
        )
        .expect("spawned clamped fader");
    assert_eq!(g.node(l_clamped).unwrap().parent, Some(lights_root));
    assert_eq!(g.light_color(l_clamped).unwrap()[0], 1.0); // clamped from 2.5 -> 1.0
    match &g.node(l_clamped).unwrap().kind {
        SceneNodeKind::Light { global_pass, .. } => assert!(*global_pass),
        _ => panic!("expected light"),
    }

    // Halfway decay: alpha = 1.0 - (11.0 - 10.0) / 2.0 = 0.5
    assert_eq!(faders.step(&mut g, 11.0), 0);
    assert!((g.light_alpha(l_clamped).unwrap() - 0.5).abs() < 1e-6);

    // Zero-duration fader expires cleanly without NaN hang.
    let l_zero = faders
        .start(
            &mut g,
            c,
            Some(lights_root),
            Vec3::ZERO,
            0.5,
            0.0,
            0.01,
            11.0,
        )
        .expect("spawned zero-duration fader");
    assert_eq!(faders.step(&mut g, 11.0), 1);
    assert!(g.node(l_zero).is_none());
    assert!(g.node(l_clamped).is_some());

    // Past expiry (`12.1 > 10.0 + 2.0`): detaches and tombstones light node.
    assert_eq!(faders.step(&mut g, 12.1), 1);
    assert!(faders.is_empty());
    assert!(g.node(l_clamped).is_none());
    assert!(g.node(lights_root).unwrap().slots[0].is_empty());

    // `clear` tears down remaining faders cleanly.
    let l_clear = faders
        .start(
            &mut g,
            c,
            Some(lights_root),
            Vec3::ZERO,
            0.6,
            5.0,
            0.01,
            20.0,
        )
        .unwrap();
    faders.clear(&mut g);
    assert!(faders.is_empty());
    assert!(g.node(l_clear).is_none());
}

#[test]
fn regression_review_split_test_dispatch_non_zero_sphere_and_portal_unmount_cleanup() {
    let mut g = SceneGraph::new();
    let c_a = g.add_empty_cluster("mod_a");
    let c_b = g.add_empty_cluster("mod_b");

    // Room A has NamedGroup(Some), Switch, TransformGroup, Lod, MidGroup, Matrix BEFORE EnvFog -> PlaneOrder BSP.
    // Retail vtbl[7] returns false on all 6, passes through EnvFog, and sorts into PlaneOrder BSP!
    let dummy_proxy = g.insert_node(make_node(
        c_a,
        "dummy_proxy",
        9,
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::PointCloud { points: vec![] },
    ));
    let ng_bound = g.insert_node(make_node(
        c_a,
        "ng_bound",
        5,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::NamedGroup {
            target_ref: "dummy_proxy".to_owned(),
            target_node: Some(dummy_proxy),
        },
    ));
    let sw = g.insert_node(make_node(
        c_a,
        "sw_skip",
        18,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::Switch {
            active_slot: 0,
            refer_target: None,
            refer_node: None,
        },
    ));
    let mat_skip = g.spawn_dynamic_matrix(c_a, "m_skip", Mat3x4::IDENTITY, MatrixMode::WorldOnly);
    let bsp = g.insert_node(make_node(
        c_a,
        "bsp_x",
        7,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![], vec![], vec![]],
        SceneNodeKind::PlaneOrder {
            plane: Plane::new(Vec3::new(1.0, 0.0, 0.0), 0.0),
        },
    ));
    let fog = g.insert_node(make_node(
        c_a,
        "env_fog",
        24,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![]],
        SceneNodeKind::EnvFog {
            d56: 0.0,
            d64: 0.0,
            d72: 0.0,
            d80: 0.0,
            d88: 0.0,
            i96: 0,
        },
    ));
    g.attach_child(fog, 0, bsp);

    let room_a = g.insert_node(make_node(
        c_a,
        "room_a",
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    // Attach in reverse because `attach_child` pushes to head (`Buckets_Push`), so order is ng_bound, sw, mat_skip, fog.
    g.attach_child(room_a, 0, fog);
    g.attach_child(room_a, 0, mat_skip);
    g.attach_child(room_a, 0, sw);
    g.attach_child(room_a, 0, ng_bound);

    // Instance with NON-ZERO local sphere.center = (3.0, 0, 0), placed at world (-2.5, 0, 0)
    // -> world center is (+0.5, 0, 0), radius 2.0 -> straddles x = 0 BSP plane!
    let (inst, _) = g.spawn_dynamic_instance(
        c_a,
        "offset_trailer",
        Mat3x4::translation(Vec3::new(-2.5, 0.0, 0.0)),
        None,
        BoundingSphere::new(Vec3::new(3.0, 0.0, 0.0), 2.0),
        Some(42),
    );
    assert!(g.insert_into_room(room_a, inst, false));
    assert_eq!(g.node(inst).unwrap().parent, Some(bsp));
    assert!(g.node(bsp).unwrap().slots[0].contains(&inst));
    match &g.node(inst).unwrap().kind {
        SceneNodeKind::Instance {
            split_sibling: Some(piece),
            ..
        } => {
            assert!(g.node(bsp).unwrap().slots[2].contains(piece));
        }
        _ => panic!("expected BSP split sibling for non-zero local sphere center"),
    }
    g.detach_node(inst);

    // SortedGroup directly attaches to slot 0 without descending (`SoundSource_Call20`).
    let room_sg = g.insert_node(make_node(
        c_a,
        "room_sg",
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let sg = g.insert_node(make_node(
        c_a,
        "sg",
        3,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::SortedGroup,
    ));
    g.attach_child(room_sg, 0, sg);
    assert!(g.insert_into_room(room_sg, inst, false));
    assert_eq!(g.node(inst).unwrap().parent, Some(sg));
    g.detach_node(inst);

    // Cross-cluster portal split piece cleanup when target cluster B unmounts.
    let room_b = g.insert_node(make_node(
        c_b,
        "room_b",
        15,
        None,
        BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let leaf_b = g.insert_node(make_node(
        c_b,
        "leaf_b",
        9,
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::PointCloud { points: vec![] },
    ));
    g.attach_child(room_b, 0, leaf_b);
    let portal_ab = g.insert_node(make_node(
        c_a,
        "p_ab",
        14,
        None,
        BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 10.0),
        vec![],
        SceneNodeKind::Portal(PortalGeometry::from_corners(
            Vec3::new(-5.0, 10.0, -5.0),
            Vec3::new(5.0, 10.0, 5.0),
            false,
            Some("mod_b".to_owned()),
            "room_b".to_owned(),
        )),
    ));
    g.attach_child(room_a, 0, portal_ab);
    g.resolve_links();

    assert!(g.place_world_relink(
        inst,
        Some(room_a),
        Mat3x4::translation(Vec3::new(-3.0, 9.5, 0.0)), // world center (0.0, 9.5, 0.0)
        false,
        false,
        true
    ));
    let piece_b = match &g.node(inst).unwrap().kind {
        SceneNodeKind::Instance {
            split_sibling: Some(p),
            clip_plane: Some(_),
            ..
        } => *p,
        _ => panic!("expected cross-cluster portal split piece"),
    };
    assert_eq!(g.node(piece_b).unwrap().parent, Some(room_b));

    // Unmount `c_b`: surviving `inst` in `c_a` must have `split_sibling` and `clip_plane` cleared!
    assert!(g.unmount_cluster(c_b));
    assert!(g.node(piece_b).is_none());
    match &g.node(inst).unwrap().kind {
        SceneNodeKind::Instance {
            split_sibling,
            clip_plane,
            ..
        } => {
            assert!(split_sibling.is_none());
            assert!(clip_plane.is_none());
        }
        _ => panic!("expected instance"),
    }
}

#[test]
fn regression_review_lookup_room_with_flag_and_subtree_destroy() {
    let mut g = SceneGraph::new();
    let c_a = g.add_empty_cluster("mod_a");
    let c_b = g.add_empty_cluster("mod_b");

    let room_a = g.insert_node(make_node(
        c_a,
        "room_a",
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let room_b = g.insert_node(make_node(
        c_b,
        "room_b",
        15,
        None,
        BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let portal = g.insert_node(make_node(
        c_a,
        "door_ab",
        14,
        None,
        BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 10.0),
        vec![],
        SceneNodeKind::Portal(PortalGeometry::from_corners(
            Vec3::new(-5.0, 10.0, -5.0),
            Vec3::new(5.0, 10.0, 5.0),
            false,
            Some("mod_b".to_owned()),
            "room_b".to_owned(),
        )),
    ));
    g.attach_child(room_a, 0, portal);
    g.resolve_links();

    // Resolved cross-cluster portal: `query_room_transition` and `lookup_room_with_flag` return `room_b`.
    let from = Vec3::new(0.0, 8.0, 0.0);
    let to = Vec3::new(0.0, 12.0, 0.0);
    assert_eq!(
        g.query_room_transition(room_a, from, to, None),
        Some(room_b)
    );
    assert_eq!(
        g.lookup_room_with_flag(room_a, from, to, None),
        (Some(room_b), false)
    );

    // Unmount `c_b`: portal is now unresolved -> `lookup_room_with_flag` MUST report `(None, true)`!
    assert!(g.unmount_cluster(c_b));
    assert_eq!(g.query_room_transition(room_a, from, to, None), None);
    assert_eq!(
        g.lookup_room_with_flag(room_a, from, to, None),
        (None, true)
    );

    // Subtree destruction via `reap_pending_deletes` must destroy child nodes cleanly.
    let parent_grp = g.insert_node(make_node(
        c_a,
        "dyn_parent",
        5,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    ));
    let child_leaf = g.insert_node(make_node(
        c_a,
        "dyn_child",
        9,
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::PointCloud { points: vec![] },
    ));
    g.attach_child(parent_grp, 0, child_leaf);
    g.attach_child(room_a, 0, parent_grp);
    assert_eq!(g.find_by_name("dyn_child"), Some(child_leaf));

    g.mark_pending_delete(parent_grp);
    assert_eq!(g.reap_pending_deletes(room_a), 1);
    assert!(g.node(parent_grp).is_none());
    assert!(g.node(child_leaf).is_none());
    assert_eq!(g.find_by_name("dyn_child"), None);
}

#[test]
fn regression_review_camera_obj_road_subtrees_and_effect_kinematics() {
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("ap");

    // Build two rooms with retail naming (`room_ap_001` -> `obj_ap_001`, `room_ap_002` -> `obj_ap_002`)
    // linked by a portal at y = 5.0, with a solid wall at y = 8.0 inside `obj_ap_002`.
    let wall_poly = ScenePolygon::from_points(vec![
        Vec3::new(-10.0, 8.0, -5.0),
        Vec3::new(10.0, 8.0, -5.0),
        Vec3::new(10.0, 8.0, 5.0),
        Vec3::new(-10.0, 8.0, 5.0),
    ]);
    let wall_trig = g.insert_node(make_node(
        c,
        "wall2_proxy",
        9,
        None,
        BoundingSphere::new(Vec3::new(0.0, 8.0, 0.0), 20.0),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Polygons(vec![wall_poly]),
            info: B3dInts3 {
                a: 1,
                b: 0,
                values: vec![],
            },
        },
    ));
    let obj_002 = g.insert_node(make_node(
        c,
        "obj_ap_002",
        5,
        None,
        BoundingSphere::new(Vec3::new(0.0, 8.0, 0.0), 20.0),
        vec![vec![]],
        SceneNodeKind::NamedGroup {
            target_ref: "wall2_proxy".to_owned(),
            target_node: Some(wall_trig),
        },
    ));
    let room_002 = g.insert_node(make_node(
        c,
        "room_ap_002",
        15,
        None,
        BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    g.attach_child(room_002, 0, obj_002);

    let obj_001 = g.insert_node(make_node(
        c,
        "obj_ap_001",
        5,
        None,
        BoundingSphere::new(Vec3::ZERO, 20.0),
        vec![vec![]],
        SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    ));
    let room_001 = g.insert_node(make_node(
        c,
        "room_ap_001",
        15,
        None,
        BoundingSphere::new(Vec3::ZERO, 50.0),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let portal = g.insert_node(make_node(
        c,
        "p_01_02",
        14,
        None,
        BoundingSphere::new(Vec3::new(0.0, 5.0, 0.0), 10.0),
        vec![],
        SceneNodeKind::Portal(PortalGeometry::from_corners(
            Vec3::new(-5.0, 5.0, -5.0),
            Vec3::new(5.0, 5.0, 5.0),
            false,
            None,
            "room_ap_002".to_owned(),
        )),
    ));
    g.attach_child(room_001, 0, obj_001);
    g.attach_child(room_001, 0, portal);
    g.resolve_links();

    // Trailer neighbor right at (0, 2, 0) with `owner_tag = Some(99)` — Phase 1 MUST skip it!
    let trailer_poly = ScenePolygon::from_points(vec![
        Vec3::new(-3.0, 2.0, -3.0),
        Vec3::new(3.0, 2.0, -3.0),
        Vec3::new(3.0, 2.0, 3.0),
        Vec3::new(-3.0, 2.0, 3.0),
    ]);
    let trailer_trig = g.insert_node(make_node(
        c,
        "tr_proxy",
        9,
        None,
        BoundingSphere::new(Vec3::new(0.0, 2.0, 0.0), 6.0),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Polygons(vec![trailer_poly]),
            info: B3dInts3 {
                a: 1,
                b: 0,
                values: vec![],
            },
        },
    ));
    let trailer_grp = g.insert_node(make_node(
        c,
        "tr_grp",
        5,
        None,
        BoundingSphere::new(Vec3::new(0.0, 2.0, 0.0), 6.0),
        vec![vec![]],
        SceneNodeKind::NamedGroup {
            target_ref: "tr_proxy".to_owned(),
            target_node: Some(trailer_trig),
        },
    ));
    let (trailer_inst, _) = g.spawn_dynamic_instance(
        c,
        "trailer_inst",
        Mat3x4::IDENTITY,
        Some(trailer_grp),
        BoundingSphere::new(Vec3::new(0.0, 2.0, 0.0), 6.0),
        Some(99),
    );

    let mut avoid = CamAvoidState::default();
    let (_, pos_cross) = cam_avoid_objects(
        &g,
        room_001,
        &Mat3x4::IDENTITY,
        Vec3::new(0.0, 3.0, 0.0), // crosses trailer at y=2 (skipped via owner_tag 99)
        Vec3::new(0.0, 12.0, 0.0), // crosses portal at y=5 and hits wall at y=8 inside obj_ap_002!
        CamNearContext {
            neighbor_nodes: &[trailer_inst],
            ignore_owner_tag: Some(99),
        },
        &mut avoid,
        None,
    );
    assert!(
        pos_cross.y < 8.0 || pos_cross.x.abs() > 0.1,
        "expected cross-portal wall in obj_ap_002 to be avoided, got {:?}",
        pos_cross
    );

    // ChaseCamera non-finite `orbit_yaw` must not hang.
    let mut chase = ChaseCamera::new();
    chase.orbit_yaw = f64::INFINITY;
    chase.step(
        &g,
        0.016,
        0.5,
        ChaseCameraInput::default(),
        &Mat3x4::IDENTITY,
        Vec3::ZERO,
        false,
        room_001,
        CamNearContext::default(),
        None,
    );
    assert!(chase.orbit_yaw.is_finite());

    // `PuffDrift` & `PuffCircle` sideways axis (`V x Z`, NOT `Z x V`):
    // For `vel = (0, 2, 0)`, `V x Z = (+2, 0, 0)` -> positive lateral_accel moves +X!
    let mut pool = EffectPool::new();
    let h_drift = pool.spawn(EffectInstance {
        kind: EffectKind::PuffDrift,
        vel: Vec3::new(0.0, 2.0, 0.0),
        lateral_accel: 10.0,
        duration: 5.0,
        ..Default::default()
    });
    let h_circle = pool.spawn(EffectInstance {
        kind: EffectKind::PuffCircle,
        vel: Vec3::new(0.0, 2.0, 0.0),
        orbit_angle: 0.0,
        orbit_rate: 0.0,
        duration: 5.0,
        ..Default::default()
    });
    // Also exercise remaining EffectKind variants cleanly.
    for kind in [
        EffectKind::AnimateQuad,
        EffectKind::MoveQuad,
        EffectKind::LeafA,
        EffectKind::LeafB,
        EffectKind::LeafDrag,
        EffectKind::PuffBlow,
        EffectKind::SpriteDrift,
        EffectKind::Swirl,
        EffectKind::Smoke,
        EffectKind::Flake,
        EffectKind::SplashDrift,
    ] {
        pool.spawn(EffectInstance {
            kind,
            vel: Vec3::new(1.0, 1.0, 0.5),
            drag: 0.5,
            duration: 3.0,
            step_count: 1,
            frame_idx: 15,
            frame_count: 20,
            ..Default::default()
        });
    }
    pool.step_all(0.1, Some(5.0), None, || 16384);
    assert!(
        pool.get(h_drift).unwrap().vel.x > 0.0,
        "PuffDrift sideways acceleration must be along V x Z (+X)"
    );
    assert!(
        pool.get(h_circle).unwrap().pos.x > 0.0,
        "PuffCircle cos(0) offset must be along V x Z (+X)"
    );
}

#[test]
fn chase_camera_generic_step_reset_and_phase_skip_parity() {
    let mut chase = ChaseCamera::new();
    let car_node_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 2.0));
    let car_body_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 1.5));
    let car_pt1 = Vec3::new(0.0, 0.0, 1.2);
    let mut skip_flags = Vec::new();

    let room = chase.reset_with(
        0.016,
        ChaseCameraInput::default(),
        &car_node_mat,
        &car_body_mat,
        car_pt1,
        false,
        77_u64,
        |r, _s, _e, _rad, use_skip| {
            skip_flags.push(use_skip);
            CamProbeResult {
                flags: 0,
                hit_room: r,
                hit_point: Vec3::ZERO,
                hit_normal: Vec3::new(0.0, 0.0, 1.0),
                hit_mat: Mat3x4::IDENTITY,
            }
        },
    );
    assert_eq!(room, 77_u64);
    assert!((chase.distance - 11.5).abs() < 1e-9);
    assert_eq!(chase.look_az, 0.0);
    assert_eq!(chase.look_pol, 0.0);
    assert!(chase.reset_flag);
    assert_eq!(
        skip_flags,
        vec![false, true],
        "Phase 1 uses skip=false, Phase 2 uses skip=true"
    );
    // `reset_with` writes output pose back into `smoothed_mat`: `k = (1e-5)^(0.016 * 10)`.
    let expected_k = 1e-5_f64.powf(0.016 * 10.0);
    let expected_y = (20.0 - 11.5 * (1.0 - expected_k)) as f32;
    assert!((chase.smoothed_mat.m[10] - expected_y).abs() < 1e-3);

    // Subsequent step with zoom-out consumes `reset_flag` and moves camera cleanly.
    let (r2, out2) = chase.step_with(
        0.05,
        0.85,
        ChaseCameraInput {
            zoom_out: true,
            allow_zoom: true,
            ..Default::default()
        },
        &car_node_mat,
        &car_body_mat,
        car_pt1,
        false,
        77_u64,
        |r, _s, _e, _rad, _use_skip| CamProbeResult {
            flags: 0,
            hit_room: r,
            hit_point: Vec3::ZERO,
            hit_normal: Vec3::new(0.0, 0.0, 1.0),
            hit_mat: Mat3x4::IDENTITY,
        },
    );
    assert_eq!(r2, 77_u64);
    assert!(!chase.reset_flag);
    assert!(chase.distance > 11.5);
    assert!(out2.m[10] < car_body_mat.m[10]);
    // Positive pitch tilts camera forward (+Y) downward (-Z), matching retail `Matrix_FromPose`.
    assert!(matrix_from_pose(0.0, 0.0, 0.0, 0.0, 0.25, 0.0).m[5] < -0.2);
    assert!(
        out2.m[5] < 0.0,
        "chase camera above truck must pitch downward (m[5] < 0), got {}",
        out2.m[5]
    );

    // `cam_avoid_objects_with` handles NaN-free pushout when blocked on Phase 1.
    let mut avoid_state = CamAvoidState::default();
    let mut hits = 0usize;
    let (r3, pos3) = cam_avoid_objects_with(
        9_u32,
        &car_body_mat,
        Vec3::new(10.0, 20.0, 3.0),
        Vec3::new(10.0, 10.0, 3.0),
        &mut avoid_state,
        |r, _s, _e, _rad, use_skip| {
            if !use_skip && hits == 0 {
                hits += 1;
                CamProbeResult {
                    flags: 1,
                    hit_room: r,
                    hit_point: Vec3::new(10.0, 20.0, 2.5),
                    hit_normal: Vec3::new(0.0, 0.0, -1.0),
                    hit_mat: Mat3x4::IDENTITY,
                }
            } else {
                CamProbeResult {
                    flags: 0,
                    hit_room: r,
                    hit_point: Vec3::ZERO,
                    hit_normal: Vec3::new(0.0, 0.0, 1.0),
                    hit_mat: Mat3x4::IDENTITY,
                }
            }
        },
    );
    assert_eq!(r3, 9_u32);
    assert!(pos3.y < 15.0);
}

#[test]
fn fader_list_generic_lifecycle_and_glow_table_retail_upsert() {
    let mut faders: FaderList<i32> = FaderList::new();
    let mut next_id = 1_i32;
    let mut alphas = Vec::new();
    let mut destroyed = Vec::new();

    // NaN and < 0.05 rejected.
    assert!(
        faders
            .start_with(Vec3::ZERO, f32::NAN, 0.5, 0.08, 10.0, |_| Some(99))
            .is_none()
    );
    assert!(
        faders
            .start_with(Vec3::ZERO, 0.04, 0.5, 0.08, 10.0, |_| Some(99))
            .is_none()
    );

    // Strength > 1.0 clamps to 1.0.
    let mut spawned_rgb = [0.0_f32; 3];
    let h1 = faders
        .start_with(Vec3::new(1.0, 2.0, 3.0), 1.5, 0.5, 0.08, 10.0, |desc| {
            spawned_rgb = desc.rgb;
            let id = next_id;
            next_id += 1;
            Some(id)
        })
        .expect("valid fader");
    assert_eq!(h1, 1);
    assert_eq!(spawned_rgb[0], 1.0);
    let h2 = faders
        .start_with(Vec3::ZERO, 0.5, 0.0, 0.08, 10.0, |_| {
            let id = next_id;
            next_id += 1;
            Some(id)
        })
        .expect("zero-duration fader expires cleanly on step");
    assert_eq!(h2, 2);

    let exp = faders.step_with(10.25, |h, alpha| match alpha {
        Some(a) => alphas.push((h, a)),
        None => destroyed.push(h),
    });
    assert_eq!(exp, 1);
    assert_eq!(destroyed, vec![2]);
    assert_eq!(alphas.len(), 1);
    assert_eq!(alphas[0].0, 1);
    assert!((alphas[0].1 - 0.5).abs() < 1e-6);

    faders.clear_with(|h| destroyed.push(h));
    assert!(faders.is_empty());
    assert_eq!(destroyed, vec![2, 1]);

    // VehGlowTable retail Table124_Add parity:
    // After `pack()` sets active=false, re-upserting same (owner, key) appends an active entry
    // without overwriting the previous-frame inactive entry's `hit_count`.
    let mut table = VehGlowTable::new();
    let cone = VehGlowCone::from_ray(
        42,
        7,
        Vec3::ZERO,
        Vec3::new(0.0, 1.0, 0.0),
        GlowConeMode::NarrowLong,
    );
    assert_eq!(table.upsert(cone), Some(0));
    let center = Vec3::new(0.0, 1.0, 0.0);
    let inside_pts = [
        Vec3::new(-0.05, 1.0, -0.05),
        Vec3::new(0.05, 1.0, -0.05),
        Vec3::new(0.05, 1.0, 0.05),
        Vec3::new(-0.05, 1.0, 0.05),
    ];
    let (ts, ratio) = table
        .clip_and_ratio_active(42, 7, center, inside_pts)
        .expect("center inside cone");
    assert!(ts.iter().all(|&t| t > 0.0));
    assert!(ratio > 0.0 && ratio < 1.0);
    assert_eq!(table.hit_count(42, 7), 1);

    // Outside center returns None WITHOUT incrementing hit_count.
    assert!(
        table
            .clip_and_ratio_active(42, 7, Vec3::new(0.0, -5.0, 0.0), inside_pts)
            .is_none()
    );
    assert_eq!(table.hit_count(42, 7), 1);

    // End of frame: pack retains active cone and clears `active = false`.
    table.pack();
    assert_eq!(table.len(), 1);
    assert_eq!(table.hit_count(42, 7), 1);

    // Next frame: upsert appends new active entry at index 1 while index 0 preserves hit_count=1.
    assert_eq!(table.upsert(cone), Some(1));
    assert_eq!(table.len(), 2);
    assert_eq!(table.hit_count(42, 7), 1);
    // Same-frame second upsert overwrites the active entry at index 1.
    assert_eq!(table.upsert(cone), Some(1));
    assert_eq!(table.len(), 2);

    // MAX_CONES guard runs BEFORE lookup: when 50 entries exist, upsert returns None.
    for i in 0..48 {
        assert!(
            table
                .upsert(VehGlowCone::from_ray(
                    100 + i as u64,
                    0,
                    Vec3::ZERO,
                    Vec3::new(0.0, 1.0, 0.0),
                    GlowConeMode::Wide,
                ))
                .is_some()
        );
    }
    assert_eq!(table.len(), VehGlowTable::MAX_CONES);
    assert_eq!(table.upsert(cone), None);

    table.clear();
    assert!(table.is_empty());
}

#[test]
fn query_sharp_points_matches_enum_56f3f0_parity() {
    let mut g = SceneGraph::new();
    let cl = g.add_empty_cluster("sharp_test");
    let room = g.insert_node(make_node(
        cl,
        "room_0",
        19,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));

    // Kind-4 TransformGroup WITH world_node at x = +100.
    let mat_k4 = g.spawn_dynamic_matrix(
        cl,
        "k4_mat",
        Mat3x4::translation(Vec3::new(100.0, 0.0, 0.0)),
        MatrixMode::WorldOnly,
    );
    let grp_k4 = g.insert_node(make_node(
        cl,
        "grp_k4",
        4,
        Some(room),
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::TransformGroup {
            world_ref: String::new(),
            hit_ref: String::new(),
            world_node: Some(mat_k4),
            hit_node: None,
            hit_tag: 0,
        },
    ));
    let sharp_k4 = g.insert_node(make_node(
        cl,
        "sharp_gate",
        9,
        Some(grp_k4),
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::WallChain(vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)]),
            info: B3dInts3 {
                a: 1,
                b: 250, // rad = 2.5
                values: vec![5.0_f32.to_bits() as i32, 0x0003_0002, 1],
            },
        },
    ));
    g.attach_child(grp_k4, 0, sharp_k4);
    g.attach_child(room, 0, grp_k4);

    // Kind-17 Instance with transform_node at x = +100 containing a sharp trigger AND a kind-4
    // child with `world_node == None` (must use identity, NOT inherit instance frame!).
    let inst_root = g.insert_node(make_node(
        cl,
        "inst_target",
        5,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    ));
    let sharp_in_inst = g.insert_node(make_node(
        cl,
        "sharp_sign",
        9,
        Some(inst_root),
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::WallChain(vec![Vec3::new(0.0, 0.0, 0.0)]),
            info: B3dInts3 {
                a: 0,
                b: 50,
                values: vec![2.0_f32.to_bits() as i32, 0x0002_0002],
            },
        },
    ));
    let grp_k4_null = g.insert_node(make_node(
        cl,
        "grp_k4_null",
        4,
        Some(inst_root),
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::TransformGroup {
            world_ref: String::new(),
            hit_ref: String::new(),
            world_node: None,
            hit_node: None,
            hit_tag: 0,
        },
    ));
    let sharp_at_origin = g.insert_node(make_node(
        cl,
        "sharp_origin",
        9,
        Some(grp_k4_null),
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::WallChain(vec![Vec3::new(0.0, 0.0, 0.0)]),
            info: B3dInts3 {
                a: 0,
                b: 100,
                values: vec![1.0_f32.to_bits() as i32],
            },
        },
    ));
    g.attach_child(grp_k4_null, 0, sharp_at_origin);
    g.attach_child(inst_root, 0, sharp_in_inst);
    g.attach_child(inst_root, 0, grp_k4_null);

    let inst_xform = Mat3x4::translation(Vec3::new(100.0, 0.0, 0.0));
    let (inst, _) = g.spawn_dynamic_instance(
        cl,
        "inst_visible",
        inst_xform,
        Some(inst_root),
        BoundingSphere::default(),
        None,
    );
    g.attach_child(room, 0, inst);

    // Probe-skip instance (`flags & 8`) must be ignored.
    let (inst_skip, _) = g.spawn_dynamic_instance(
        cl,
        "inst_skip",
        inst_xform,
        Some(inst_root),
        BoundingSphere::default(),
        None,
    );
    g.node_mut(inst_skip).unwrap().flags |= 8;
    g.attach_child(room, 0, inst_skip);

    // Kind-18 Switch with 2 slots; active_slot=99 clamps to slot 1.
    let sw = g.insert_node(make_node(
        cl,
        "sw_sharp",
        18,
        Some(room),
        BoundingSphere::default(),
        vec![vec![], vec![]],
        SceneNodeKind::Switch {
            active_slot: 99,
            refer_target: None,
            refer_node: None,
        },
    ));
    let sw_s0 = g.insert_node(make_node(
        cl,
        "sharp_s0",
        9,
        Some(sw),
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::WallChain(vec![Vec3::new(100.0, 0.0, 0.0)]),
            info: B3dInts3 {
                a: 0,
                b: 10,
                values: vec![2.0_f32.to_bits() as i32],
            },
        },
    ));
    let sw_s1 = g.insert_node(make_node(
        cl,
        "sharp_s1",
        9,
        Some(sw),
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::WallChain(vec![Vec3::new(100.0, 0.0, 0.0)]),
            info: B3dInts3 {
                a: 0,
                b: 10,
                values: vec![2.0_f32.to_bits() as i32],
            },
        },
    ));
    g.attach_child(sw, 0, sw_s0);
    g.attach_child(sw, 1, sw_s1);
    g.attach_child(room, 0, sw);

    let hits = g.query_sharp_points(room, Vec3::new(100.0, 0.0, 0.0), 3.0);
    let hit_nodes: Vec<NodeId> = hits.iter().map(|h| h.node).collect();
    assert!(hit_nodes.contains(&sharp_k4));
    assert!(hit_nodes.contains(&sharp_in_inst));
    assert!(hit_nodes.contains(&sw_s1));
    assert!(!hit_nodes.contains(&sw_s0), "inactive switch slot skipped");
    assert!(
        !hit_nodes.contains(&sharp_at_origin),
        "kind-4 parent with world_node=None uses identity (at 0,0,0), not instance frame at 100"
    );
    assert_eq!(
        hits.len(),
        3,
        "probe-skip instance (flags & 8) must not add hits"
    );

    let k4_hit = hits.iter().find(|h| h.node == sharp_k4).unwrap();
    assert_eq!(k4_hit.frame_node, Some(mat_k4));
    assert_eq!(k4_hit.is_sphere_flag, 1);
    assert!((k4_hit.radius - 2.5).abs() < 1e-9);
    assert_eq!(k4_hit.extra_words, vec![0x0003_0002, 1]);

    // Linked kind-18 switch (`refer_node` indirection): own active_slot=0, master has active_slot=1.
    let room_sw = g.insert_node(make_node(
        cl,
        "room_sw",
        19,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    ));
    let master_sw = g.insert_node(make_node(
        cl,
        "master_sw",
        18,
        Some(room_sw),
        BoundingSphere::default(),
        vec![vec![], vec![]],
        SceneNodeKind::Switch {
            active_slot: 1,
            refer_target: None,
            refer_node: None,
        },
    ));
    let linked_sw = g.insert_node(make_node(
        cl,
        "linked_sw",
        18,
        Some(room_sw),
        BoundingSphere::default(),
        vec![vec![], vec![]],
        SceneNodeKind::Switch {
            active_slot: 0,
            refer_target: None,
            refer_node: Some(master_sw),
        },
    ));
    let mk_sharp = |name: &str, parent: NodeId| {
        make_node(
            cl,
            name,
            9,
            Some(parent),
            BoundingSphere::default(),
            vec![],
            SceneNodeKind::Trigger {
                shape: SceneShape::WallChain(vec![Vec3::new(0.0, 0.0, 0.0)]),
                info: B3dInts3 {
                    a: 0,
                    b: 10,
                    values: vec![2.0_f32.to_bits() as i32],
                },
            },
        )
    };
    let ls0 = g.insert_node(mk_sharp("sharp_ls0", linked_sw));
    let ls1 = g.insert_node(mk_sharp("sharp_ls1", linked_sw));
    g.attach_child(linked_sw, 0, ls0);
    g.attach_child(linked_sw, 1, ls1);
    g.attach_child(room_sw, 0, linked_sw);

    // Switch with `active_slot = -1` visits ALL slots (matching retail `Sce_Visit` negative return).
    let neg_sw = g.insert_node(make_node(
        cl,
        "neg_sw",
        18,
        Some(room_sw),
        BoundingSphere::default(),
        vec![vec![], vec![]],
        SceneNodeKind::Switch {
            active_slot: -1,
            refer_target: None,
            refer_node: None,
        },
    ));
    let ns0 = g.insert_node(mk_sharp("sharp_ns0", neg_sw));
    let ns1 = g.insert_node(mk_sharp("sharp_ns1", neg_sw));
    g.attach_child(neg_sw, 0, ns0);
    g.attach_child(neg_sw, 1, ns1);
    g.attach_child(room_sw, 0, neg_sw);

    // Hidden (`flags & 1`) switch still descends into all slots (`Sce_Visit` returns -1 on flags & 1).
    let hid_sw = g.insert_node(make_node(
        cl,
        "hid_sw",
        18,
        Some(room_sw),
        BoundingSphere::default(),
        vec![vec![], vec![]],
        SceneNodeKind::Switch {
            active_slot: 0,
            refer_target: None,
            refer_node: None,
        },
    ));
    g.node_mut(hid_sw).unwrap().flags |= 1;
    let hs0 = g.insert_node(mk_sharp("sharp_hs0", hid_sw));
    let hs1 = g.insert_node(mk_sharp("sharp_hs1", hid_sw));
    g.attach_child(hid_sw, 0, hs0);
    g.attach_child(hid_sw, 1, hs1);
    g.attach_child(room_sw, 0, hid_sw);

    let sw_hits: Vec<NodeId> = g
        .query_sharp_points(room_sw, Vec3::ZERO, 3.0)
        .into_iter()
        .map(|h| h.node)
        .collect();
    assert!(
        !sw_hits.contains(&ls0),
        "linked switch must follow master_sw=1, not own 0"
    );
    assert!(
        sw_hits.contains(&ls1),
        "linked switch must visit master_sw slot 1"
    );
    assert!(
        sw_hits.contains(&ns0) && sw_hits.contains(&ns1),
        "active_slot=-1 visits all slots"
    );
    assert!(
        sw_hits.contains(&hs0) && sw_hits.contains(&hs1),
        "hidden switch visits all slots"
    );

    // Verify 30-entry cap.
    let room_cap = g.insert_node(make_node(
        cl,
        "room_cap",
        19,
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    for i in 0..35 {
        let t = g.insert_node(make_node(
            cl,
            &format!("sharp_{i}"),
            9,
            Some(room_cap),
            BoundingSphere::default(),
            vec![],
            SceneNodeKind::Trigger {
                shape: SceneShape::WallChain(vec![Vec3::ZERO]),
                info: B3dInts3 {
                    a: 0,
                    b: 100,
                    values: vec![1.0_f32.to_bits() as i32],
                },
            },
        ));
        g.attach_child(room_cap, 0, t);
    }
    assert_eq!(
        g.query_sharp_points(room_cap, Vec3::ZERO, 5.0).len(),
        MAX_SHARP_POINTS
    );
}
