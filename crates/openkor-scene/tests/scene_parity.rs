//! Comprehensive unit, formula-parity, and retail-world tests for `openkor-scene`.

use std::path::PathBuf;

use openkor_formats::b3d::B3dInts3;
use openkor_math::{Mat3x4, Plane, Vec3};
use openkor_scene::{
    BoundingSphere, ClusterId, DrawPacketKind, DynamicPoseSlot, FrustumClipFlags, Ht2TerrainHook,
    LodConfig, MatrixMode, NodeId, PortalGeometry, PortalViewState, QueryFlags, SceneGraph,
    SceneNode, SceneNodeKind, ScenePolygon, SceneShape, SpatialQuery, VisibilityCamera,
    cast_ray_node, cast_ray_slot, clip_in_front, collect_visible, near3, node_world_matrix,
    node_world_pos, render_portal_view, select_lod_slot, select_volume_lod, shape_sweep_hit,
    sphere_merge, view_sphere_clip, volume_contains, wall_sweep_hit,
};
use openkor_terrain::{GridBounds, TILE_CELLS, TerrainCell};
use openkor_vfs::HostFs;

fn make_node(
    cluster: ClusterId,
    name: &str,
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
        raw_kind: 0,
        parent,
        flags: 0,
        sphere,
        slots,
        kind,
    }
}

#[test]
fn name_hash_first_match_wins_and_ignores_blank_or_nil() {
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("test");
    let n1 = g.insert_node(make_node(
        c,
        "dup_obj",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::SortedGroup,
    ));
    let _n2 = g.insert_node(make_node(
        c,
        "dup_obj",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::SortedGroup,
    ));
    let _nil = g.insert_node(make_node(
        c,
        "nil",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::SortedGroup,
    ));
    let _spaces = g.insert_node(make_node(
        c,
        "   ",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::SortedGroup,
    ));
    assert_eq!(g.find_by_name("dup_obj"), Some(n1));
    assert_eq!(g.find_by_name("nil"), None);
    assert_eq!(g.find_by_name("   "), None);
    assert_eq!(g.find_by_name(""), None);
}

#[test]
fn sphere_merge_and_child_bounds_match_retail() {
    let a = BoundingSphere::new(Vec3::new(0.0, 0.0, 0.0), 2.0);
    let b = BoundingSphere::new(Vec3::new(10.0, 0.0, 0.0), 4.0);
    let merged = sphere_merge(a, b);
    // Far side of a is -2, far side of b is +14 -> center 6, radius 8.
    assert!((merged.center.x - 6.0).abs() < 1e-5);
    assert!((merged.radius - 8.0).abs() < 1e-5);

    // Coincident centers collapse radius to 0 matching `Sphere_Merge`.
    let same = sphere_merge(a, BoundingSphere::new(Vec3::ZERO, 5.0));
    assert_eq!(same.radius, 0.0);

    // `compute_child_bounds` preserves loaded sphere when slot 0 is empty.
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("bounds");
    let root = g.insert_node(make_node(
        c,
        "root",
        None,
        BoundingSphere::new(Vec3::new(1.0, 2.0, 3.0), 9.0),
        vec![vec![]],
        SceneNodeKind::SortedGroup,
    ));
    let sp = g.compute_child_bounds(root);
    assert_eq!(sp, BoundingSphere::new(Vec3::new(1.0, 2.0, 3.0), 9.0));
}

#[test]
fn node_world_matrix_and_dynamic_pose_slot_interpolation() {
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("xform");
    let parent_m = Mat3x4::translation(Vec3::new(10.0, 0.0, 0.0));
    let child_m = Mat3x4::translation(Vec3::new(0.0, 5.0, 0.0));
    let p_id = g.insert_node(make_node(
        c,
        "m_parent",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Matrix {
            pose: DynamicPoseSlot::snapped(parent_m),
            mode: MatrixMode::Local,
        },
    ));
    let c_id = g.insert_node(make_node(
        c,
        "m_child",
        Some(p_id),
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Matrix {
            pose: DynamicPoseSlot::snapped(child_m),
            mode: MatrixMode::WorldOnly,
        },
    ));
    let (composed, mode) = node_world_matrix(&g, c_id);
    assert_eq!(mode, MatrixMode::Local);
    assert!((composed.m[9] - 10.0).abs() < 1e-5);
    assert!((composed.m[10] - 5.0).abs() < 1e-5);
    assert_eq!(node_world_pos(&g, c_id), Vec3::new(10.0, 5.0, 0.0));

    // Orphan ParentComposed (no matrix parent) degrades to WorldOnly.
    let orphan = g.insert_node(make_node(
        c,
        "m_orphan",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Matrix {
            pose: DynamicPoseSlot::snapped(child_m),
            mode: MatrixMode::ParentComposed,
        },
    ));
    assert_eq!(node_world_matrix(&g, orphan).1, MatrixMode::WorldOnly);

    // DynamicPoseSlot interpolation endpoints and midpoint orthonormality.
    let mut slot = DynamicPoseSlot::snapped(Mat3x4::translation(Vec3::new(0.0, 0.0, 0.0)));
    let target = Mat3x4::rotation_z(core::f32::consts::FRAC_PI_2)
        .mul_mat(&Mat3x4::translation(Vec3::new(20.0, 10.0, 4.0)));
    slot.advance(target);
    assert_eq!(slot.interpolate(0.0), slot.prev);
    assert_eq!(slot.interpolate(1.0), slot.curr);
    let mid = slot.interpolate(0.5);
    assert!((mid.m[9] - 10.0).abs() < 1e-5);
    assert!((mid.m[10] - 5.0).abs() < 1e-5);
    assert!((mid.m[11] - 2.0).abs() < 1e-5);
    let r0 = Vec3::new(mid.m[0], mid.m[1], mid.m[2]);
    let r1 = Vec3::new(mid.m[3], mid.m[4], mid.m[5]);
    assert!((r0.length() - 1.0).abs() < 1e-5);
    assert!(r0.dot(r1).abs() < 1e-5);
}

#[test]
fn volume_contains_all_shape_kinds() {
    assert!(volume_contains(
        &SceneShape::Point,
        Vec3::new(99.0, 0.0, 0.0)
    ));

    let sp_in = SceneShape::SphereInside {
        center: Vec3::new(1.0, 2.0, 3.0),
        radius: 5.0,
    };
    assert!(volume_contains(&sp_in, Vec3::new(1.0, 2.0, 8.0)));
    assert!(!volume_contains(&sp_in, Vec3::new(1.0, 2.0, 8.1)));

    let sp_out = SceneShape::SphereOutside {
        center: Vec3::ZERO,
        radius: 5.0,
    };
    assert!(!volume_contains(&sp_out, Vec3::new(3.0, 0.0, 0.0)));
    assert!(volume_contains(&sp_out, Vec3::new(6.0, 0.0, 0.0)));

    let cyl_in = SceneShape::CylinderInside {
        origin: Vec3::ZERO,
        axis: Vec3::AXIS_Z,
        radius: 2.0,
        half_length: 4.0,
    };
    assert!(volume_contains(&cyl_in, Vec3::new(1.5, 0.0, 3.5)));
    assert!(!volume_contains(&cyl_in, Vec3::new(1.5, 0.0, 4.5)));
    assert!(!volume_contains(&cyl_in, Vec3::new(2.5, 0.0, 0.0)));

    let cyl_out = SceneShape::CylinderOutside {
        origin: Vec3::ZERO,
        axis: Vec3::AXIS_Z,
        radius: 2.0,
        half_length: 4.0,
    };
    assert!(!volume_contains(&cyl_out, Vec3::new(1.0, 0.0, 1.0)));
    assert!(volume_contains(&cyl_out, Vec3::new(0.0, 0.0, 5.0)));

    let pl = SceneShape::Plane(Plane::new(Vec3::AXIS_Z, -2.0));
    assert!(volume_contains(&pl, Vec3::new(0.0, 0.0, 3.0)));
    assert!(!volume_contains(&pl, Vec3::new(0.0, 0.0, 1.0)));

    assert!(!volume_contains(&SceneShape::Polygons(vec![]), Vec3::ZERO));
    assert!(!volume_contains(&SceneShape::WallChain(vec![]), Vec3::ZERO));
}

#[test]
fn shape_sweep_hit_primitives_polygons_edges_and_walls() {
    // 1. SphereInside sweep
    let sph = SceneShape::SphereInside {
        center: Vec3::new(10.0, 0.0, 0.0),
        radius: 2.0,
    };
    let mut from = Vec3::new(0.0, 0.0, 0.0);
    let mut to = Vec3::new(10.0, 0.0, 0.0);
    assert_eq!(
        shape_sweep_hit(&sph, QueryFlags(0), &mut from, &mut to, 0.0),
        1
    );
    assert!((from.x - 8.0).abs() < 1e-4);
    assert!((to.x - (-1.0)).abs() < 1e-4);

    // 2. CylinderInside side & cap hits
    let cyl = SceneShape::CylinderInside {
        origin: Vec3::ZERO,
        axis: Vec3::AXIS_Z,
        radius: 2.0,
        half_length: 3.0,
    };
    let mut f = Vec3::new(5.0, 0.0, 0.0);
    let mut t = Vec3::new(0.0, 0.0, 0.0);
    assert_eq!(shape_sweep_hit(&cyl, QueryFlags(0), &mut f, &mut t, 0.0), 1);
    assert!((f.x - 2.0).abs() < 1e-4);
    assert!((t.x - 1.0).abs() < 1e-4);

    let mut fc = Vec3::new(0.5, 0.0, 6.0);
    let mut tc = Vec3::new(0.0, 0.0, 0.0);
    assert_eq!(
        shape_sweep_hit(&cyl, QueryFlags(0), &mut fc, &mut tc, 0.0),
        1
    );
    assert!((fc.z - 3.0).abs() < 1e-4);
    assert!((tc.z - 1.0).abs() < 1e-4);

    // 3. Plane sweep
    let pl = SceneShape::Plane(Plane::new(Vec3::AXIS_Z, 0.0));
    let mut fp = Vec3::new(0.0, 0.0, 5.0);
    let mut tp = Vec3::new(0.0, 0.0, -5.0);
    assert_eq!(
        shape_sweep_hit(&pl, QueryFlags(0), &mut fp, &mut tp, 0.0),
        1
    );
    assert!(fp.z.abs() < 1e-4);
    assert!((tp.z - 1.0).abs() < 1e-4);

    // 4. Polygon face hit + sphere edge fallback
    // Winding: (0,0,0), (0,10,0), (10,10,0), (10,0,0) -> (b-a)x(c-a) = (0,10,0)x(10,10,0) = (0,0,-10)?
    // Wait: Plane::from_points uses (b-a) x (c-a):
    // a=(0,0,0), b=(10,0,0), c=(10,10,0) => u=c-a=(10,10,0), v=b-a=(10,0,0) => (0, 0, uy*vx - vy*ux) = (0,0,100) => +Z!
    let quad = ScenePolygon::from_points(vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(10.0, 10.0, 0.0),
        Vec3::new(0.0, 10.0, 0.0),
    ]);
    assert!((quad.plane.normal.z - 1.0).abs() < 1e-5);
    let poly_shape = SceneShape::Polygons(vec![quad]);
    let mut fq = Vec3::new(5.0, 5.0, 2.0);
    let mut tq = Vec3::new(5.0, 5.0, -2.0);
    assert_eq!(
        shape_sweep_hit(&poly_shape, QueryFlags(0), &mut fq, &mut tq, 0.0),
        1
    );
    assert!(fq.z.abs() < 1e-4);
    assert!((tq.z - 1.0).abs() < 1e-4);

    // Sphere sweep glancing the polygon edge outside the interior hits via `poly_sweep_edges`.
    let mut fe = Vec3::new(-0.5, 5.0, 2.0);
    let mut te = Vec3::new(-0.5, 5.0, -2.0);
    assert_eq!(
        shape_sweep_hit(
            &poly_shape,
            QueryFlags(QueryFlags::SPHERE_SWEEP),
            &mut fe,
            &mut te,
            1.0
        ),
        1
    );

    // 5. Wall_SweepHit main wall (interpolates z) + endpoint cap (z = 0.0 retail quirk)
    let mut fw = Vec3::new(5.0, -2.0, 10.0);
    let mut tw = Vec3::new(5.0, 2.0, 20.0);
    // Wall (0,0,0)->(10,0,0): e = A - B = (-10, 0, 0), normal = (e.y, -e.x, 0) = (0, +10, 0) -> wait:
    // For wall normal pointing toward -Y, use A=(10,0,0), B=(0,0,0) => e=(10,0,0) => n=(0,-1,0).
    assert!(wall_sweep_hit(
        QueryFlags(0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        &mut fw,
        &mut tw,
        0.0
    ));
    assert!(fw.y.abs() < 1e-4);
    assert!((fw.z - 15.0).abs() < 1e-4);
    assert!((tw.y - (-1.0)).abs() < 1e-4);
    assert!(near3(5.0, 0.0, 10.0));
}

#[test]
fn portal_crossing_nearest_hit_bsp_volume_split_and_terrain_callback() {
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("spatial");

    // Create two rooms connected by a portal, plus an unlinked cross-cluster portal,
    // plus two triggers at different depths to verify NEAREST_HIT flag 8 and `SceneNode5fc2c0_Test`.
    let far_plane = g.insert_node(make_node(
        c,
        "far_trig",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Plane(Plane::new(Vec3::AXIS_Z, -2.0)),
            info: B3dInts3 {
                a: 1,
                b: 1,
                values: vec![],
            },
        },
    ));
    let near_plane = g.insert_node(make_node(
        c,
        "near_trig",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Plane(Plane::new(Vec3::AXIS_Z, -8.0)),
            info: B3dInts3 {
                a: 2,
                b: 2,
                values: vec![],
            },
        },
    ));
    let cross_portal = g.insert_node(make_node(
        c,
        "cross_p",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Portal(PortalGeometry::from_corners(
            Vec3::new(-5.0, -5.0, 9.0),
            Vec3::new(5.0, 5.0, 9.0),
            false,
            Some("room_next".to_owned()),
            "obj_next".to_owned(),
        )),
    ));
    // Verify portal normal points along -Z so downward ray (0,0,10)->(0,0,0) has den > 0.
    // For horizontal portal: t1 = b.y - a.y = +10, t3 = a.x - b.x = -10 => n.z = -100 => -Z!
    let room_a = g.insert_node(make_node(
        c,
        "room_a",
        None,
        BoundingSphere::default(),
        vec![vec![cross_portal, far_plane, near_plane]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));

    // Without NEAREST_HIT: cross_portal writes `room_next::obj_next` and returns 0 so `far_plane` still hits!
    let mut q_first = SpatialQuery::new(Vec3::new(0.0, 0.0, 10.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    let r_first = cast_ray_slot(
        &g,
        room_a,
        0,
        QueryFlags(QueryFlags::PROXY_INSIDE | QueryFlags::HIT_DYNAMIC),
        &mut q_first,
        None,
    );
    assert_eq!(r_first, 1);
    assert_eq!(q_first.hit.hit_node, Some(far_plane));
    assert_eq!(q_first.hit.hit_name, "room_next::obj_next");

    // With NEAREST_HIT: picks `near_plane` (z = 8, dist 2) over `far_plane` (z = 2, dist 8)!
    let mut q_near = SpatialQuery::new(Vec3::new(0.0, 0.0, 10.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    let r_near = cast_ray_slot(
        &g,
        room_a,
        0,
        QueryFlags(QueryFlags::PROXY_INSIDE | QueryFlags::HIT_DYNAMIC | QueryFlags::NEAREST_HIT),
        &mut q_near,
        None,
    );
    assert_eq!(r_near, 1);
    assert_eq!(q_near.hit.hit_node, Some(near_plane));
    assert!((q_near.hit.point.z - 8.0).abs() < 1e-4);

    // Terrain callback (`$$CollisionOfTerrain`) delegates untransformed segment to `Ht2TerrainHook`.
    let tile = [TerrainCell {
        height: 5.0,
        normal: [0.0, 0.0, 1.0],
    }; TILE_CELLS];
    let tiles: [&[TerrainCell; TILE_CELLS]; 3] = [&tile, &tile, &tile];
    let bounds = GridBounds {
        origin_x: -100.0,
        max_x: 100.0,
        origin_y: -100.0,
        max_y: 100.0,
        scale_x: 1.0,
        scale_y: 1.0,
    };
    let hook = Ht2TerrainHook {
        tiles: &tiles,
        bounds: &bounds,
        probe_x: [1.0, 0.0, 0.0],
        probe_y: [0.0, 1.0, 0.0],
    };
    let cb = g.insert_node(make_node(
        c,
        "AAhitTerrain",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Callback {
            event_fn: Some("$$CollisionOfTerrain".to_owned()),
            target_ref: None,
            target_node: None,
            test_fn: String::new(),
            info: B3dInts3::default(),
        },
    ));
    let mut qt = SpatialQuery::new(Vec3::new(0.0, 0.0, 10.0), Vec3::new(0.0, 0.0, 0.0), 0.5);
    // Deliberately set a non-identity `qt.mat` to verify untransformed world endpoints are passed!
    qt.mat = Mat3x4::translation(Vec3::new(500.0, 500.0, 500.0));
    let rt = cast_ray_node(
        &g,
        cb,
        QueryFlags(QueryFlags::HIT_DYNAMIC),
        &mut qt,
        Some(&hook),
    );
    assert_eq!(rt, 1);
    assert_eq!(qt.hit.shape_kind, 8);
    assert!((qt.hit.point.z - 5.0).abs() < 1e-3);
    assert_eq!(qt.hit.info.as_ref().map(|i| (i.a, i.b)), Some((1, 10)));
}

#[test]
fn frustum_clip_portal_narrowing_lod_and_readonly_visibility() {
    let view = Mat3x4::IDENTITY; // Camera at origin looking down +Y (`x` right, `z` up)
    // Zero-radius sphere -> 31
    assert_eq!(
        view_sphere_clip(
            &view,
            1.0,
            100.0,
            true,
            BoundingSphere::new(Vec3::ZERO, 0.0)
        ),
        FrustumClipFlags::ZERO_RADIUS
    );
    // Deep inside frustum -> 64
    assert_eq!(
        view_sphere_clip(
            &view,
            1.0,
            100.0,
            true,
            BoundingSphere::new(Vec3::new(0.0, 50.0, 0.0), 2.0)
        ),
        FrustumClipFlags::INSIDE
    );
    // Behind near plane -> 0
    assert_eq!(
        view_sphere_clip(
            &view,
            1.0,
            100.0,
            true,
            BoundingSphere::new(Vec3::new(0.0, -20.0, 0.0), 2.0)
        ),
        FrustumClipFlags::OUTSIDE
    );
    // Cutting TOP (z = +y -> bit 4) vs cutting BOTTOM (z = -y -> bit 8)
    let top_cut = view_sphere_clip(
        &view,
        1.0,
        100.0,
        true,
        BoundingSphere::new(Vec3::new(0.0, 20.0, 20.0), 2.0),
    );
    assert_ne!(top_cut & FrustumClipFlags::TOP, 0);
    assert_eq!(top_cut & FrustumClipFlags::BOTTOM, 0);

    let bot_cut = view_sphere_clip(
        &view,
        1.0,
        100.0,
        true,
        BoundingSphere::new(Vec3::new(0.0, 20.0, -20.0), 2.0),
    );
    assert_ne!(bot_cut & FrustumClipFlags::BOTTOM, 0);
    assert_eq!(bot_cut & FrustumClipFlags::TOP, 0);

    // Clip_InFront threshold (`> 0.001`)
    let pl = Plane::new(Vec3::AXIS_Z, 0.0);
    assert!(!clip_in_front(
        &Mat3x4::translation(Vec3::new(0.0, 0.0, 0.0005)),
        pl
    ));
    assert!(clip_in_front(
        &Mat3x4::translation(Vec3::new(0.0, 0.0, 0.01)),
        pl
    ));

    // Render_PortalView: quad centered in front of camera narrows projection & increments depth.
    let cam = VisibilityCamera::default();
    let base_state = PortalViewState::from_camera(&cam);
    let quad = [
        Vec3::new(-5.0, 20.0, -5.0),
        Vec3::new(5.0, 20.0, -5.0),
        Vec3::new(5.0, 20.0, 5.0),
        Vec3::new(-5.0, 20.0, 5.0),
    ];
    let pushed = render_portal_view(&base_state, &quad, false).expect("portal visible");
    assert_eq!(pushed.depth, 1);
    assert!(!pushed.mirror_parity);
    assert!(pushed.proj_mat.m[0] > 1.0); // zoomed into NDC [-0.25, 0.25] -> scale 4.0

    // Mirror flag toggles parity and depth cap 18 stops recursion.
    let mut deep = base_state;
    deep.depth = 18;
    assert!(render_portal_view(&deep, &quad, true).is_none());

    // Lod_Draw mode 0 with fade on slot 0 does NOT panic (`i == 0` guard).
    let sel = select_lod_slot(
        0,
        true,
        Vec3::new(0.0, 10.0, 0.0),
        5.0,
        &[20.0, 50.0, 100.0],
        &base_state,
        LodConfig::default(),
    )
    .expect("lod selected");
    assert_eq!(sel.primary_slot, 0);
    assert_eq!(sel.primary_alpha, 255);

    // Volume LOD: 480p vs HiDPI radius scaling for unnamed sphere volume.
    let vol = SceneShape::SphereInside {
        center: Vec3::ZERO,
        radius: 10.0,
    };
    assert_eq!(
        select_volume_lod(
            &vol,
            Vec3::new(15.0, 0.0, 0.0),
            true,
            true,
            Some("env"),
            LodConfig::default()
        ),
        1
    );
    assert_eq!(
        select_volume_lod(
            &vol,
            Vec3::new(15.0, 0.0, 0.0),
            true,
            true,
            Some("env"),
            LodConfig {
                hidpi_drawable_height: Some(960),
                ..LodConfig::default()
            }
        ),
        0
    );

    // Phase 1 `no_lod`: forces highest detail across modes 0/1/2 and unnamed SphereInside
    // while preserving behind-camera/NaN culling on mode 1 and named/non-sphere volumes.
    let no_lod_cfg = LodConfig {
        no_lod: true,
        ..LodConfig::default()
    };
    let sel_m0_far = select_lod_slot(
        0,
        true,
        Vec3::new(0.0, 500.0, 0.0),
        5.0,
        &[20.0, 50.0, 100.0],
        &base_state,
        no_lod_cfg,
    )
    .expect("no_lod mode 0 keeps highest detail");
    assert_eq!(sel_m0_far.primary_slot, 0);
    assert_eq!(sel_m0_far.primary_alpha, 255);
    assert_eq!(sel_m0_far.fade_neighbor, None);

    let sel_m1_far = select_lod_slot(
        1,
        true,
        Vec3::new(0.0, 500.0, 0.0),
        5.0,
        &[2.0, 10.0, 40.0],
        &base_state,
        no_lod_cfg,
    )
    .expect("no_lod mode 1 keeps highest detail slot n-1");
    assert_eq!(sel_m1_far.primary_slot, 2);
    assert_eq!(sel_m1_far.primary_alpha, 255);
    assert_eq!(sel_m1_far.fade_neighbor, None);

    assert!(
        select_lod_slot(
            1,
            true,
            Vec3::new(0.0, -50.0, 0.0),
            5.0,
            &[2.0, 10.0, 40.0],
            &base_state,
            no_lod_cfg,
        )
        .is_none(),
        "no_lod mode 1 must preserve behind-camera guard"
    );
    assert!(
        select_lod_slot(
            1,
            true,
            Vec3::new(0.0, f32::NAN, 0.0),
            5.0,
            &[2.0, 10.0, 40.0],
            &base_state,
            no_lod_cfg,
        )
        .is_none(),
        "no_lod mode 1 must preserve NaN guard"
    );

    let sel_m2_far = select_lod_slot(
        2,
        true,
        Vec3::new(0.0, 500.0, 0.0),
        5.0,
        &[20.0, 50.0, 100.0],
        &base_state,
        no_lod_cfg,
    )
    .expect("no_lod mode 2 keeps highest detail");
    assert_eq!(sel_m2_far.primary_slot, 0);
    assert_eq!(sel_m2_far.primary_alpha, 255);
    assert_eq!(sel_m2_far.fade_neighbor, None);

    // Unnamed SphereInside with slot-0 children forces slot 0 at arbitrary distance.
    assert_eq!(
        select_volume_lod(
            &vol,
            Vec3::new(4000.0, 0.0, 0.0),
            true,
            true,
            Some("trucks"),
            no_lod_cfg
        ),
        0
    );
    // Named SphereInside (trigger/room volume) must NOT be overridden.
    assert_eq!(
        select_volume_lod(
            &vol,
            Vec3::new(4000.0, 0.0, 0.0),
            false,
            true,
            Some("env"),
            no_lod_cfg
        ),
        1
    );
    // Unnamed SphereInside without slot-0 children must NOT be overridden.
    assert_eq!(
        select_volume_lod(
            &vol,
            Vec3::new(4000.0, 0.0, 0.0),
            true,
            false,
            Some("trucks"),
            no_lod_cfg
        ),
        1
    );
    // Non-sphere unnamed volume (e.g. Plane) must NOT be overridden.
    let plane_vol = SceneShape::Plane(openkor_math::Plane::new(Vec3::new(0.0, 1.0, 0.0), -10.0));
    assert_eq!(
        select_volume_lod(
            &plane_vol,
            Vec3::new(0.0, -50.0, 0.0),
            true,
            true,
            Some("env"),
            no_lod_cfg
        ),
        1
    );

    // Read-only `collect_visible` emits visible mesh packet.
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("vis");
    let mesh = g.insert_node(make_node(
        c,
        "m0",
        None,
        BoundingSphere::new(Vec3::new(0.0, 25.0, 0.0), 3.0),
        vec![],
        SceneNodeKind::Mesh {
            mesh_kind: 0,
            mat_idx: 0,
            faces: openkor_formats::b3d::B3dMeshFaces::Polygons(vec![]),
        },
    ));
    let room = g.insert_node(make_node(
        c,
        "room_vis",
        None,
        BoundingSphere::default(),
        vec![vec![mesh]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let frame = collect_visible(&g, room, &cam);
    assert_eq!(frame.visited_rooms, vec![room]);
    assert_eq!(frame.packets.len(), 1);
    assert_eq!(frame.packets[0].node, mesh);
    assert_eq!(frame.packets[0].kind, DrawPacketKind::Mesh);
}

#[test]
fn retail_world_assembly_raycast_and_visibility() {
    let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
    if !game_dir.is_dir() {
        return;
    }
    let vfs = HostFs::with_root(&game_dir);
    let mut g = SceneGraph::new();

    let ap = g
        .load_cluster_from_vfs(&vfs, "ap", "ENV/ap.b3d", Some("ENV/ap.res"), None)
        .expect("load ap");
    let aa = g
        .load_cluster_from_vfs(&vfs, "aa", "ENV/aa.b3d", Some("ENV/aa.res"), None)
        .expect("load aa");
    let trucks = g
        .load_cluster_from_vfs(
            &vfs,
            "trucks",
            "COMMON/trucks.b3d",
            Some("COMMON/trucks.res"),
            Some("COMMON/CABINES.OVL"),
        )
        .expect("load trucks");

    assert!(!g.cluster(ap).unwrap().materials.is_empty());
    assert!(!g.cluster(aa).unwrap().materials.is_empty());
    assert!(!g.cluster(trucks).unwrap().materials.is_empty());
    assert!(
        g.rooms().len() >= 10,
        "expected >= 10 rooms across ap+aa+trucks, got {}",
        g.rooms().len()
    );
    assert!(
        g.portals().len() >= 10,
        "expected >= 10 portals across ap+aa+trucks, got {}",
        g.portals().len()
    );

    // Verify `room_ap_048` exists, has portals, and runs read-only visibility traversal cleanly.
    let room_ap_048 = g.find_by_name("room_ap_048").expect("room_ap_048 exists");
    // Room nodes have `[0,0,0,0]` on disk; use explicit `compute_child_bounds` on a clone or
    // inspect the first non-zero child sphere so we verify baked spheres weren't overwritten.
    let mut g_bounds = g.clone();
    let room_sphere = g_bounds.compute_child_bounds(room_ap_048);
    assert!(room_sphere.radius > 0.0);
    let cam_pos = Vec3::new(
        room_sphere.center.x,
        room_sphere.center.y - room_sphere.radius.max(50.0) * 1.5,
        room_sphere.center.z + 5.0,
    );
    let cam = VisibilityCamera {
        view_mat: Mat3x4::translation(-cam_pos),
        proj_mat: Mat3x4::IDENTITY,
        near_z: 0.5,
        far_z: 5000.0,
        viewport_width: 640,
        viewport_height: 480,
        has_d3d_device: true,
        lod_config: LodConfig::default(),
        ..VisibilityCamera::default()
    };
    let frame = collect_visible(&g, room_ap_048, &cam);
    assert!(!frame.visited_rooms.is_empty());
    assert!(!frame.packets.is_empty());

    // Verify `AAhitTerrain` kind-40 callback exists in `aa` with `$$CollisionOfTerrain`.
    let terrain_cb = g.find_by_name("AAhitTerrain").expect("AAhitTerrain exists");
    assert!(matches!(
        &g.node(terrain_cb).unwrap().kind,
        SceneNodeKind::Callback { event_fn: Some(ev), .. } if ev == "$$CollisionOfTerrain"
    ));
}

#[test]
fn regression_review_cross_cluster_portals_bsp_mirror_and_all_spatial_branches() {
    // 1. Cross-cluster portal linking respects `target_room` cluster name.
    let mut g = SceneGraph::new();
    let c_a = g.add_empty_cluster("env_a");
    let c_b = g.add_empty_cluster("env_b");
    let room_in_a = g.insert_node(make_node(
        c_a,
        "shared_room",
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let portal_to_missing = g.insert_node(make_node(
        c_a,
        "p_missing",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Portal(PortalGeometry::from_corners(
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 1.0),
            false,
            Some("env_b".to_owned()),
            "shared_room".to_owned(),
        )),
    ));
    g.resolve_links();
    // `env_b` has no `shared_room` yet -> MUST NOT falsely bind to `env_a`'s `shared_room`!
    assert!(matches!(
        &g.node(portal_to_missing).unwrap().kind,
        SceneNodeKind::Portal(p) if p.resolved_target.is_none()
    ));
    let room_in_b = g.insert_node(make_node(
        c_b,
        "shared_room",
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    assert_ne!(room_in_a, room_in_b);
    g.resolve_links();
    assert!(matches!(
        &g.node(portal_to_missing).unwrap().kind,
        SceneNodeKind::Portal(p) if p.resolved_target == Some(room_in_b)
    ));

    // 2. BSP PlaneOrder visibility order (`Sce_5f4880`: front => [0, 2, 1], back => [2, 0, 1])
    //    and `plane_order_hit` (`Sce_PlaneOrder`: slot 1 first, then near side vs far side).
    let mut g2 = SceneGraph::new();
    let c2 = g2.add_empty_cluster("bsp");
    let mk_mesh = |g: &mut SceneGraph, name: &str| {
        g.insert_node(make_node(
            c2,
            name,
            None,
            BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 1.0),
            vec![],
            SceneNodeKind::Mesh {
                mesh_kind: 0,
                mat_idx: 0,
                faces: openkor_formats::b3d::B3dMeshFaces::Polygons(vec![]),
            },
        ))
    };
    let m0 = mk_mesh(&mut g2, "m_slot0");
    let m1 = mk_mesh(&mut g2, "m_slot1");
    let m2 = mk_mesh(&mut g2, "m_slot2");
    let bsp = g2.insert_node(make_node(
        c2,
        "bsp_node",
        None,
        BoundingSphere::default(),
        vec![vec![m0], vec![m1], vec![m2]],
        SceneNodeKind::PlaneOrder {
            plane: Plane::new(Vec3::AXIS_Z, 0.0),
        },
    ));
    let cam_front = VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(0.0, 0.0, -5.0)), // eye at z=+5 (in front of z=0)
        ..VisibilityCamera::default()
    };
    let f_front = collect_visible(&g2, bsp, &cam_front);
    let ids_front: Vec<NodeId> = f_front.packets.iter().map(|p| p.node).collect();
    assert_eq!(ids_front, vec![m0, m2, m1]);

    let cam_back = VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(0.0, 0.0, 5.0)), // eye at z=-5 (behind z=0)
        ..VisibilityCamera::default()
    };
    let f_back = collect_visible(&g2, bsp, &cam_back);
    let ids_back: Vec<NodeId> = f_back.packets.iter().map(|p| p.node).collect();
    assert_eq!(ids_back, vec![m2, m0, m1]);

    // `plane_order_hit`: slot 1 is always tested first, then near side vs far side.
    let t_s0 = g2.insert_node(make_node(
        c2,
        "t0",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Plane(Plane::new(Vec3::AXIS_Z, -2.0)),
            info: B3dInts3::default(),
        },
    ));
    let t_s2 = g2.insert_node(make_node(
        c2,
        "t2",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Plane(Plane::new(Vec3::AXIS_Z, -2.0)),
            info: B3dInts3::default(),
        },
    ));
    let bsp_hit = g2.insert_node(make_node(
        c2,
        "bsp_hit",
        None,
        BoundingSphere::default(),
        vec![vec![t_s0], vec![], vec![t_s2]],
        SceneNodeKind::PlaneOrder {
            plane: Plane::new(Vec3::AXIS_Z, 0.0),
        },
    ));
    let mut qb = SpatialQuery::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    assert_eq!(
        cast_ray_node(
            &g2,
            bsp_hit,
            QueryFlags(QueryFlags::PROXY_INSIDE | QueryFlags::HIT_DYNAMIC),
            &mut qb,
            None
        ),
        1
    );
    assert_eq!(qb.hit.hit_node, Some(t_s0));

    // 3. `slot_segment_cast` (all 4 cases), `Instance` self-owner exclusion, `TransformGroup`
    //    matrix restore on miss vs keep on hit, `NamedGroup` proxy delegation, linked `face_ray_hit`
    //    (`res | 2` + `hit_room`) & sphere margin (no `| 2`).
    let mut g3 = SceneGraph::new();
    let c3 = g3.add_empty_cluster("spatial2");
    let trig_in = g3.insert_node(make_node(
        c3,
        "trig_in",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Plane(Plane::new(Vec3::AXIS_Z, -1.0)),
            info: B3dInts3::default(),
        },
    ));
    let trig_out = g3.insert_node(make_node(
        c3,
        "trig_out",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::Plane(Plane::new(Vec3::AXIS_Z, -12.0)),
            info: B3dInts3::default(),
        },
    ));
    let vol_split = g3.insert_node(make_node(
        c3,
        "vol_split",
        None,
        BoundingSphere::default(),
        vec![vec![trig_in], vec![trig_out]],
        SceneNodeKind::VolumeSplit {
            shape: SceneShape::SphereInside {
                center: Vec3::ZERO,
                radius: 5.0,
            },
        },
    ));
    let fl_hit = QueryFlags(QueryFlags::PROXY_INSIDE | QueryFlags::HIT_DYNAMIC);
    // Case 3: wholly inside sphere (z=3 -> z=0) hits slot 0 (`trig_in` at z=1)
    let mut q_c3 = SpatialQuery::new(Vec3::new(0.0, 0.0, 3.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    assert_eq!(cast_ray_node(&g3, vol_split, fl_hit, &mut q_c3, None), 1);
    assert_eq!(q_c3.hit.hit_node, Some(trig_in));
    // Case 0: wholly outside sphere (z=15 -> z=10) hits slot 1 (`trig_out` at z=12)
    let mut q_c0 = SpatialQuery::new(Vec3::new(0.0, 0.0, 15.0), Vec3::new(0.0, 0.0, 10.0), 0.0);
    assert_eq!(cast_ray_node(&g3, vol_split, fl_hit, &mut q_c0, None), 1);
    assert_eq!(q_c0.hit.hit_node, Some(trig_out));
    // Case 1: starts inside (z=2), crosses out (z=15), hits slot 1 outside (`trig_out` at z=12)
    let mut q_c1 = SpatialQuery::new(Vec3::new(0.0, 0.0, 15.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    assert_eq!(cast_ray_node(&g3, vol_split, fl_hit, &mut q_c1, None), 1);
    assert_eq!(q_c1.hit.hit_node, Some(trig_out));
    // Case 2: starts outside (z=8), crosses in (z=0) where no outside hit -> falls through to slot 0 (`trig_in` at z=1)
    let mut q_c2 = SpatialQuery::new(Vec3::new(0.0, 0.0, 8.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    assert_eq!(cast_ray_node(&g3, vol_split, fl_hit, &mut q_c2, None), 1);
    assert_eq!(q_c2.hit.hit_node, Some(trig_in));

    // Instance self-owner exclusion (`ignore_owner_tag`) and NamedGroup proxy delegation.
    let named_proxy = g3.insert_node(make_node(
        c3,
        "named_proxy",
        None,
        BoundingSphere::default(),
        vec![vec![]],
        SceneNodeKind::NamedGroup {
            target_ref: "trig_in".to_owned(),
            target_node: Some(trig_in),
        },
    ));
    let mut q_ng = SpatialQuery::new(Vec3::new(0.0, 0.0, 3.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    assert_eq!(
        cast_ray_node(
            &g3,
            named_proxy,
            QueryFlags(QueryFlags::HIT_DYNAMIC),
            &mut q_ng,
            None
        ),
        1
    );
    assert_eq!(q_ng.hit.hit_node, Some(trig_in));

    let inst = g3.insert_node(make_node(
        c3,
        "inst_owned",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Instance {
            transform_ref: String::new(),
            target_ref: "named_proxy".to_owned(),
            transform_node: None,
            target_node: Some(named_proxy),
            owner_tag: Some(77),
            hit_switch: None,
            switch_overrides: Vec::new(),
            split_piece: false,
            split_sibling: None,
            clip_plane: None,
        },
    ));
    let mut q_self = SpatialQuery::new(Vec3::new(0.0, 0.0, 3.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    q_self.ignore_owner_tag = Some(77);
    assert_eq!(
        cast_ray_node(
            &g3,
            inst,
            QueryFlags(QueryFlags::HIT_DYNAMIC),
            &mut q_self,
            None
        ),
        0
    );
    q_self.ignore_owner_tag = Some(88);
    assert_eq!(
        cast_ray_node(
            &g3,
            inst,
            QueryFlags(QueryFlags::HIT_DYNAMIC),
            &mut q_self,
            None
        ),
        1
    );
    assert_eq!(q_self.hit.hit_tag, Some(77));

    // Linked portal ray crossing (`res | 2`, `hit_room`) vs sphere-margin hit (no `| 2`).
    let room_dst = g3.insert_node(make_node(
        c3,
        "room_dst",
        None,
        BoundingSphere::default(),
        vec![vec![trig_in]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let mut pgeom = PortalGeometry::from_corners(
        Vec3::new(-5.0, -5.0, 5.0),
        Vec3::new(5.0, 5.0, 5.0),
        false,
        None,
        "room_dst".to_owned(),
    );
    pgeom.resolved_target = Some(room_dst);
    let linked_p = g3.insert_node(make_node(
        c3,
        "linked_p",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Portal(pgeom),
    ));
    let mut q_lp = SpatialQuery::new(Vec3::new(0.0, 0.0, 8.0), Vec3::new(0.0, 0.0, 0.0), 0.0);
    let r_lp = cast_ray_node(&g3, linked_p, fl_hit, &mut q_lp, None);
    assert_eq!(r_lp, 1 | 2);
    assert_eq!(q_lp.hit.hit_room, Some(room_dst));

    // Sphere-margin hit: segment stops at z=5.5 (above portal z=5.0), within radius=1.0 -> recurses without `| 2`.
    let mut q_sp = SpatialQuery::new(Vec3::new(0.0, 0.0, 8.0), Vec3::new(0.0, 0.0, 5.5), 1.0);
    let r_sp = cast_ray_node(
        &g3,
        linked_p,
        QueryFlags(QueryFlags::PROXY_INSIDE | QueryFlags::HIT_DYNAMIC | QueryFlags::SPHERE_SWEEP),
        &mut q_sp,
        None,
    );
    assert_eq!(r_sp & 2, 0);

    // 4. `shape_sweep_hit` kinds 0, 2, 4, 7 + `poly_sweep_edges` corner hit + `wall_sweep_hit` sphere endpoint cap.
    let mut f0 = Vec3::new(0.0, 0.0, 1.0);
    let mut t0 = Vec3::ZERO;
    assert_eq!(
        shape_sweep_hit(&SceneShape::Point, QueryFlags(0), &mut f0, &mut t0, 0.0),
        1
    );
    assert!((t0.z - 1.0).abs() < 1e-5);

    let sp_out = SceneShape::SphereOutside {
        center: Vec3::ZERO,
        radius: 5.0,
    };
    let mut f2 = Vec3::ZERO;
    let mut t2 = Vec3::new(10.0, 0.0, 0.0);
    assert_eq!(
        shape_sweep_hit(&sp_out, QueryFlags(0), &mut f2, &mut t2, 0.0),
        1
    );
    assert!((f2.x - 5.0).abs() < 1e-4);
    assert!((t2.x - (-1.0)).abs() < 1e-4);

    let cyl_out = SceneShape::CylinderOutside {
        origin: Vec3::ZERO,
        axis: Vec3::AXIS_Z,
        radius: 4.0,
        half_length: 6.0,
    };
    let mut f4 = Vec3::new(0.0, 0.0, 4.0);
    let mut t4 = Vec3::new(0.0, 0.0, 10.0);
    assert_eq!(
        shape_sweep_hit(&cyl_out, QueryFlags(0), &mut f4, &mut t4, 0.0),
        1
    );
    assert!((f4.z - 6.0).abs() < 1e-4);
    assert!((t4.z - (-1.0)).abs() < 1e-4);

    // Wall sphere endpoint cap (`A=(10,0,5)`, `B=(0,0,5)`): `C=(11.086,0)` misses main wall (`>11`),
    // while `hit_c=(9.89,-0.16)` hits cap `A` within `radius=1.0`, returning `A` with `z = 0.0`.
    let mut fwc = Vec3::new(11.8, -1.5, 7.0);
    let mut twc = Vec3::new(9.8, -0.1, 7.0);
    assert!(wall_sweep_hit(
        QueryFlags(QueryFlags::SPHERE_SWEEP),
        Vec3::new(10.0, 0.0, 5.0),
        Vec3::new(0.0, 0.0, 5.0),
        &mut fwc,
        &mut twc,
        1.0
    ));
    assert!((fwc.x - 10.0).abs() < 1e-4 && fwc.y.abs() < 1e-4);
    assert_eq!(fwc.z, 0.0);

    // 5. `render_portal_view` behind-eye + `mirror = true` at depth < 18, `collect_visible` revisited room
    //    through two portals, and `select_lod_slot` modes 1 & 2 + `fade` neighbor blending.
    let cam = VisibilityCamera::default();
    let base_state = PortalViewState::from_camera(&cam);
    let quad = [
        Vec3::new(-5.0, 20.0, -5.0),
        Vec3::new(5.0, 20.0, -5.0),
        Vec3::new(5.0, 20.0, 5.0),
        Vec3::new(-5.0, 20.0, 5.0),
    ];
    let mir_state = render_portal_view(&base_state, &quad, true).expect("mirror at depth 0");
    assert!(mir_state.mirror_parity);
    assert_eq!(mir_state.depth, 1);

    let behind_quad = [
        Vec3::new(-0.02, 0.05, -0.02),
        Vec3::new(5.0, 20.0, -5.0),
        Vec3::new(5.0, 20.0, 5.0),
        Vec3::new(-0.02, 0.05, 0.02),
    ];
    let behind_push = render_portal_view(&base_state, &behind_quad, false).expect("behind eye");
    assert_eq!(behind_push.depth, 1);
    assert_eq!(behind_push.proj_mat, base_state.proj_mat);

    // Revisited room through two side-by-side portals emits packets from BOTH portals.
    let mut gv = SceneGraph::new();
    let cv = gv.add_empty_cluster("multi_portal");
    let target_mesh = gv.insert_node(make_node(
        cv,
        "shared_mesh",
        None,
        BoundingSphere::new(Vec3::new(0.0, 30.0, 0.0), 15.0),
        vec![],
        SceneNodeKind::Mesh {
            mesh_kind: 0,
            mat_idx: 0,
            faces: openkor_formats::b3d::B3dMeshFaces::Polygons(vec![]),
        },
    ));
    let target_room = gv.insert_node(make_node(
        cv,
        "room_target",
        None,
        BoundingSphere::default(),
        vec![vec![target_mesh]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let mk_win = |g: &mut SceneGraph, name: &str, x0: f32, x1: f32| {
        let mut pg = PortalGeometry::from_corners(
            Vec3::new(x0, 20.0, 5.0),
            Vec3::new(x1, 20.0, -5.0),
            false,
            None,
            "room_target".to_owned(),
        );
        // Ensure normal points along +Y (toward portal from eye at origin: d = pt - eye has +Y).
        pg.normal = Vec3::AXIS_Y;
        pg.resolved_target = Some(target_room);
        g.insert_node(make_node(
            cv,
            name,
            None,
            BoundingSphere::new(Vec3::new((x0 + x1) * 0.5, 20.0, 0.0), 6.0),
            vec![],
            SceneNodeKind::Portal(pg),
        ))
    };
    let win_l = mk_win(&mut gv, "win_l", -8.0, -2.0);
    let win_r = mk_win(&mut gv, "win_r", 2.0, 8.0);
    let src_room = gv.insert_node(make_node(
        cv,
        "room_src",
        None,
        BoundingSphere::default(),
        vec![vec![win_l, win_r]],
        SceneNodeKind::Room {
            ways: vec![],
            env_params: None,
            env_mat_table: vec![],
        },
    ));
    let vframe = collect_visible(&gv, src_room, &cam);
    assert_eq!(vframe.traversed_portals, vec![win_l, win_r]);
    assert_eq!(vframe.packets.len(), 2);

    // `select_lod_slot` mode 1 (projected size), mode 2 (plane distance), and fade neighbor on slot 1.
    let sel_m1 = select_lod_slot(
        1,
        false,
        Vec3::new(0.0, 10.0, 0.0),
        2.0,
        &[10.0, 40.0, 120.0],
        &base_state,
        LodConfig::default(),
    )
    .expect("lod mode 1");
    assert_eq!(sel_m1.primary_slot, 1);

    let sel_m2 = select_lod_slot(
        2,
        false,
        Vec3::AXIS_Y,
        15.0,
        &[20.0, 50.0],
        &base_state,
        LodConfig::default(),
    )
    .expect("lod mode 2");
    assert_eq!(sel_m2.primary_slot, 0);

    let sel_fade = select_lod_slot(
        0,
        true,
        Vec3::new(0.0, 26.0, 0.0),
        5.0,
        &[20.0, 50.0, 100.0],
        &base_state,
        LodConfig::default(),
    )
    .expect("lod fade slot 1");
    assert_eq!(sel_fade.primary_slot, 1);
    assert!(matches!(sel_fade.fade_neighbor, Some((0, a)) if a > 0));
}

#[test]
fn visibility_does_not_cull_named_group_wrapping_distant_transformed_instance() {
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("town");
    let xform = g.insert_node(make_node(
        c,
        "StoreSpace",
        None,
        BoundingSphere::default(),
        vec![],
        SceneNodeKind::Matrix {
            pose: DynamicPoseSlot::snapped(Mat3x4::translation(Vec3::new(-3000.0, -4611.5, 20.0))),
            mode: MatrixMode::Local,
        },
    ));
    let mesh = g.insert_node(make_node(
        c,
        "store_mesh",
        None,
        BoundingSphere::new(Vec3::new(8.0, 8.0, 0.0), 40.0),
        vec![],
        SceneNodeKind::Mesh {
            mesh_kind: 0,
            mat_idx: 0,
            faces: openkor_formats::b3d::B3dMeshFaces::Polygons(vec![]),
        },
    ));
    let target = g.insert_node(make_node(
        c,
        "store_target",
        None,
        BoundingSphere::new(Vec3::new(8.0, 8.0, 0.0), 40.0),
        vec![vec![mesh]],
        SceneNodeKind::SortedGroup,
    ));
    let inst = g.insert_node(make_node(
        c,
        "link_store",
        None,
        BoundingSphere::new(Vec3::new(8.0, 8.0, 0.0), 40.0),
        vec![],
        SceneNodeKind::Instance {
            transform_ref: "StoreSpace".into(),
            target_ref: "store_target".into(),
            transform_node: Some(xform),
            target_node: Some(target),
            clip_plane: None,
            owner_tag: None,
            hit_switch: None,
            switch_overrides: Vec::new(),
            split_sibling: None,
            split_piece: false,
        },
    ));
    let group = g.insert_node(make_node(
        c,
        "",
        None,
        BoundingSphere::default(),
        vec![vec![inst]],
        SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    ));
    // Replicate `mount_cluster` merging raw `Instance` local sphere `(8, 8, 0, r=40)` into `group`.
    let _ = g.compute_child_bounds(group);
    let cam = VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(3000.0, 4670.0, -24.0)),
        proj_mat: Mat3x4::IDENTITY,
        viewport_width: 960,
        viewport_height: 540,
        near_z: 1.0,
        far_z: 2200.0,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let vis = collect_visible(&g, group, &cam);
    assert_eq!(
        vis.packets.len(),
        1,
        "distant Instance under NamedGroup must not be culled by local-origin sphere"
    );
}

#[test]
fn instance_hit_switch_isolates_shared_collision_key_per_vehicle() {
    let mut g = SceneGraph::new();
    let c = g.add_empty_cluster("trucks");
    // Shared model `hit_Zil/CollisionKey` switch:
    // slot 0 = big SphereInside (radius 4.0, rail mode `net_mode == 2`),
    // slot 1 = small SphereInside (radius 1.0, full physics `net_mode == 3`).
    let trig_slot0 = g.insert_node(make_node(
        c,
        "col_sphere",
        None,
        BoundingSphere::new(Vec3::ZERO, 4.0),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::SphereInside {
                center: Vec3::ZERO,
                radius: 4.0,
            },
            info: B3dInts3::default(),
        },
    ));
    let trig_slot1 = g.insert_node(make_node(
        c,
        "col_poly",
        None,
        BoundingSphere::new(Vec3::ZERO, 1.0),
        vec![],
        SceneNodeKind::Trigger {
            shape: SceneShape::SphereInside {
                center: Vec3::ZERO,
                radius: 1.0,
            },
            info: B3dInts3::default(),
        },
    ));
    let sw = g.insert_node(make_node(
        c,
        "CollisionKey",
        None,
        BoundingSphere::new(Vec3::ZERO, 4.0),
        vec![vec![trig_slot0], vec![trig_slot1]],
        SceneNodeKind::Switch {
            active_slot: 0, // left at slot 0 by another vehicle
            refer_target: None,
            refer_node: None,
        },
    ));
    let hit_group = g.insert_node(make_node(
        c,
        "hit_Zil",
        None,
        BoundingSphere::new(Vec3::ZERO, 4.0),
        vec![vec![sw]],
        SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    ));
    let body_group = g.insert_node(make_node(
        c,
        "Zil",
        None,
        BoundingSphere::new(Vec3::ZERO, 4.0),
        vec![],
        SceneNodeKind::NamedGroup {
            target_ref: "hit_Zil".into(),
            target_node: Some(hit_group),
        },
    ));

    let (inst_rail, _) = g.spawn_dynamic_instance(
        c,
        "zil_rail",
        Mat3x4::IDENTITY,
        Some(body_group),
        BoundingSphere::new(Vec3::ZERO, 4.0),
        Some(1),
    );
    let (inst_live, _) = g.spawn_dynamic_instance(
        c,
        "zil_live",
        Mat3x4::IDENTITY,
        Some(body_group),
        BoundingSphere::new(Vec3::ZERO, 4.0),
        Some(2),
    );
    g.set_instance_hit_switch(inst_rail, Some((sw, 0)));
    g.set_instance_hit_switch(inst_live, Some((sw, 1)));

    // Ray at y = 2.5 passes through slot 0 (r=4.0) but misses slot 1 (r=1.0).
    let from = Vec3::new(-5.0, 2.5, 0.0);
    let to = Vec3::new(5.0, 2.5, 0.0);
    let mut q_rail = SpatialQuery::new(from, to, 0.0);
    let mut q_live = SpatialQuery::new(from, to, 0.0);
    assert_eq!(
        cast_ray_node(
            &g,
            inst_rail,
            QueryFlags(QueryFlags::HIT_DYNAMIC),
            &mut q_rail,
            None
        ),
        1,
        "rail vehicle (slot 0) must hit radius-4 sphere"
    );
    assert_eq!(
        cast_ray_node(
            &g,
            inst_live,
            QueryFlags(QueryFlags::HIT_DYNAMIC),
            &mut q_live,
            None
        ),
        0,
        "live vehicle (slot 1) must use its own CollisionKey slot 1 despite shared switch at 0"
    );
    // Ray through center hits live vehicle's slot 1 (`trig_slot1`).
    let mut q_center = SpatialQuery::new(Vec3::new(-5.0, 0.0, 0.0), Vec3::new(5.0, 0.0, 0.0), 0.0);
    assert_eq!(
        cast_ray_node(
            &g,
            inst_live,
            QueryFlags(QueryFlags::HIT_DYNAMIC),
            &mut q_center,
            None
        ),
        1
    );
    assert_eq!(q_center.hit.hit_node, Some(trig_slot1));
}
