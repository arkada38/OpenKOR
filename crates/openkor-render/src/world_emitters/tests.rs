use crate::engine::RenderEngine;
use crate::formats_upload::SceneAssetBank;
use crate::scene_submit::{FrameRenderParams, SceneSubmitter};
use crate::types::Draw3DState;
use openkor_math::{Mat3x4, Vec3};
use openkor_scene::{
    BoundingSphere, ClusterId, DrawCompileOptions, NodeId, SceneGraph, SceneNodeKind,
    ScopedFogAmbient, VisibilityCamera,
};
use openkor_terrain::tile_location;

use super::precipitation::*;
use super::terrain::*;
use super::*;

#[test]
fn weather_presets_update_shared_palette_entry_8_and_storm_flash_cycles() {
    let mut g = SceneGraph::new();
    let mut assets = SceneAssetBank::new();
    let mut weather = WeatherVisuals::new(WeatherPreset::Day);
    let day = weather.apply(&mut g, &mut assets, 0.0);
    assert!(!day.lightning_flash_active);
    assert_eq!(assets.base_palette().rgb[8], [138, 178, 224]);

    weather.preset = WeatherPreset::Storm;
    let flash = weather.apply(&mut g, &mut assets, 0.05);
    assert!(flash.lightning_flash_active);
    assert_eq!(assets.base_palette().rgb[8], [235, 235, 255]);

    let calm = weather.apply(&mut g, &mut assets, 1.0);
    assert!(!calm.lightning_flash_active);
    assert_eq!(assets.base_palette().rgb[8], [42, 48, 64]);
}

#[test]
fn weather_apply_live_updates_switches_and_backup_restores_unset_slots() {
    use openkor_scene::{SceneNode, SceneNodeKind};

    let mut g = SceneGraph::new();
    let make_sw = |g: &mut SceneGraph, name: &str, initial_slot: i32| {
        g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: ClusterId(0),
            alive: true,
            name: name.to_owned(),
            raw_kind: 21,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
            slots: vec![Vec::new(), Vec::new()],
            kind: SceneNodeKind::Switch {
                active_slot: initial_slot,
                refer_target: None,
                refer_node: None,
            },
        })
    };
    let rain_key = make_sw(&mut g, "rain_key", -1);
    let illum0 = make_sw(&mut g, "ILLUM_LEVEL_00", -1);
    let illum1 = make_sw(&mut g, "ILLUM_LEVEL_01", 0);
    let sun_gr = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "sun_gr".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::SortedGroup,
    });
    let observer = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "Observer".to_owned(),
        raw_kind: 24,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Matrix {
            pose: openkor_scene::DynamicPoseSlot::identity(),
            mode: openkor_scene::MatrixMode::WorldOnly,
        },
    });
    let sun_s0 = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "sun_s0".to_owned(),
        raw_kind: 24,
        parent: Some(observer),
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Matrix {
            pose: openkor_scene::DynamicPoseSlot::identity(),
            mode: openkor_scene::MatrixMode::ParentComposed,
        },
    });
    let sun_g0 = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "sun_g0".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::SortedGroup,
    });
    let moon_g0 = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "moon_g0".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::SortedGroup,
    });
    let sun_g1 = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "sun_g1".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::SortedGroup,
    });
    let sun_s1 = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "sun_s1".to_owned(),
        raw_kind: 24,
        parent: Some(sun_s0),
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Matrix {
            pose: openkor_scene::DynamicPoseSlot::identity(),
            mode: openkor_scene::MatrixMode::ParentComposed,
        },
    });

    let mut assets = SceneAssetBank::new();
    let mut sw = [0i32; 16];
    sw[0] = 1;
    let obs_pose = Mat3x4::translation(Vec3::new(1200.0, -3400.0, 45.0));
    let flare0 = Mat3x4::translation(Vec3::new(0.0, 50.0, 20.0));
    let mut ring_offsets = [[0.0; 3]; 8];
    ring_offsets[0] = [3.0, 0.0, -4.0];
    let params = WeatherLiveParams {
        fog_palette_rgb: [80, 95, 110],
        sky_color_rgb: [0.3, 0.35, 0.45],
        env_amb_rgb: [0.3, 0.35, 0.4],
        fog_start: 500.0, // deliberately swapped (near > far) to verify normalization
        fog_end: 120.0,
        sun_light_rgb: [0.8, 0.7, 0.6],
        sun_dir: Vec3::new(0.0, 0.0, 0.0), // degenerate -> fallback normalized
        switch_states: sw,
        is_night: true,
        raining: true,
        lightning_flash: true,
        sky_idx: 1,
        observer_world_mat: Some(obs_pose),
        sun_flare_hide_all: false,
        sun_flare_mat: Some(flare0),
        sun_flare_glow1_hidden: true,
        sun_flare_ring_offsets: ring_offsets,
        sun_flare_ring_count: 1,
        ..WeatherLiveParams::default()
    };
    let (out, backup) = WeatherVisuals::apply_live(&mut g, &mut assets, &params);
    assert!(out.lightning_flash_active);
    assert_eq!(assets.base_palette().rgb[8], [235, 235, 255]);
    assert!(out.fog_scope.fog_start < out.fog_scope.fog_end);
    assert!(out.directional_light.direction.length() > 0.99);
    assert_eq!(g.selected_switch(rain_key), 1);
    assert_eq!(g.selected_switch(illum0), 1);
    assert_eq!(g.selected_switch(illum1), 0);
    // Retail never hides `sun_gr`/`sun_g0`/`moon_g0` at night (moon/sun are antipodes on
    // `sun_s0`), while `sun_g1` lens flare rings stay gated off and `sun_s1` is skipped.
    assert!(!g.is_node_hidden(sun_gr));
    assert!(!g.is_node_hidden(sun_g0));
    assert!(!g.is_node_hidden(moon_g0));
    assert!(g.is_node_hidden(sun_g1));
    assert_eq!(g.node_local_matrix(observer), Some(obs_pose));
    assert_eq!(g.node_local_matrix(sun_s0), Some(flare0));
    assert_eq!(g.node_local_matrix(sun_s1), Some(Mat3x4::IDENTITY));

    // Backup must restore even initial `-1` switch slots and `Observer`/`sun_s0` losslessly.
    backup.restore(&mut g);
    assert_eq!(g.selected_switch(rain_key), -1);
    assert_eq!(g.selected_switch(illum0), -1);
    assert_eq!(g.selected_switch(illum1), 0);
    assert!(!g.is_node_hidden(sun_gr));
    assert!(!g.is_node_hidden(sun_g0));
    assert!(!g.is_node_hidden(moon_g0));
    assert!(!g.is_node_hidden(sun_g1));
    assert_eq!(g.node_local_matrix(observer), Some(Mat3x4::IDENTITY));
    assert_eq!(g.node_local_matrix(sun_s0), Some(Mat3x4::IDENTITY));

    // When `sun_flare_hide_all` is true (e.g. frame 0 before weather step), hide `moon_g0` too.
    let (_, hide_backup) =
        WeatherVisuals::apply_live(&mut g, &mut assets, &WeatherLiveParams::default());
    assert!(g.is_node_hidden(sun_g0));
    assert!(g.is_node_hidden(moon_g0));
    assert!(g.is_node_hidden(sun_g1));
    hide_backup.restore(&mut g);
    assert!(!g.is_node_hidden(moon_g0));
}

#[test]
fn render_world_vehicle_overwrites_wheels_and_restores_template_offscreen() {
    use crate::types::RenderConfig;
    use openkor_scene::{SceneNode, SceneNodeKind};

    let _guard = crate::LIB_GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let cfg = RenderConfig {
        width: 64,
        height: 64,
        ..RenderConfig::default()
    };
    let mut engine = match RenderEngine::new_offscreen(cfg) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut g = SceneGraph::new();
    let root = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "testtruck".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 5.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::SortedGroup,
    });
    let rest_wheel = Mat3x4::translation(Vec3::new(-1.0, 2.0, -0.5));
    let wheel0 = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "testtruckWheel0Space".to_owned(),
        raw_kind: 24,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Matrix {
            pose: openkor_scene::DynamicPoseSlot::snapped(rest_wheel),
            mode: openkor_scene::MatrixMode::Local,
        },
    });
    let rest_cab = Mat3x4::translation(Vec3::new(0.0, 0.5, 1.2));
    let cab_node = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "testtruckBoothSpace".to_owned(),
        raw_kind: 24,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Matrix {
            pose: openkor_scene::DynamicPoseSlot::snapped(rest_cab),
            mode: openkor_scene::MatrixMode::Local,
        },
    });
    let hl_sw = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: ClusterId(0),
        alive: true,
        name: "testtruckFFaraL".to_owned(),
        raw_kind: 21,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: vec![Vec::new(), Vec::new()],
        kind: SceneNodeKind::Switch {
            active_slot: -1,
            refer_target: None,
            refer_node: None,
        },
    });
    g.attach_child(root, 0, wheel0);
    g.attach_child(root, 0, cab_node);
    g.attach_child(root, 0, hl_sw);

    let visuals = VehicleVisuals::discover(&g, ClusterId(0));
    assert_eq!(visuals.find_model_index_by_root(root), Some(0));
    assert_eq!(visuals.find_model_index_by_name("TESTTRUCK"), Some(0));
    let wheel_nodes = VehicleVisuals::resolve_wheel_nodes(&g, "testtruck");
    assert_eq!(wheel_nodes.len(), 1);
    assert_eq!(wheel_nodes[0], wheel0);

    let mut assets = SceneAssetBank::new();
    let mut submitter = SceneSubmitter::new();
    let cam = VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(0.0, -15.0, -3.0)),
        proj_mat: crate::scene_submit::build_perspective_proj(1.5, 1.125, false, Some(1.0)),
        near_z: 0.5,
        far_z: 500.0,
        viewport_width: 64,
        viewport_height: 64,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let live_wheel =
        Mat3x4::rotation_x(0.8).mul_mat(&Mat3x4::translation(Vec3::new(-1.0, 2.0, -0.35)));
    let desc = WorldVehicleRenderDesc {
        body_node: root,
        model_idx: Some(0),
        sub_model: 0,
        visual_world_mat: Mat3x4::translation(Vec3::new(10.0, 20.0, 1.0)),
        wheel_nodes: &wheel_nodes,
        wheel_mats: &[live_wheel],
        wheel_count: 1,
        cab_node: Some((cab_node, rest_cab)),
        rock_x: 0.05,
        rock_y: -0.03,
        headlights_on: true,
        brakes_on: false,
        is_copter: false,
        draw_shadow: false,
        shadow_z_local: Some(-0.8),
        shadow_ground_plane: None,
        switch_overrides: &[(hl_sw, 1)],
        hidden_overrides: &[(wheel0, true)],
        matrix_overrides: &[],
        shadow_mesh_verts: None,
    };
    let params = FrameRenderParams::full_target(64, 64);
    let opts = DrawCompileOptions::default();

    let _ = visuals
        .render_world_vehicle(
            &mut submitter,
            &mut engine,
            &mut assets,
            &mut g,
            &desc,
            &cam,
            &[],
            &[],
            &opts,
            &params,
            None,
        )
        .unwrap();
    // Also test raw-node fallback (`model_idx: None`, `is_copter: true`).
    let copter_desc = WorldVehicleRenderDesc {
        model_idx: None,
        is_copter: true,
        switch_overrides: &[],
        hidden_overrides: &[],
        ..desc
    };
    let _ = visuals
        .render_world_vehicle(
            &mut submitter,
            &mut engine,
            &mut assets,
            &mut g,
            &copter_desc,
            &cam,
            &[],
            &[],
            &opts,
            &params,
            None,
        )
        .unwrap();

    // Shared template transforms, switches (including `-1`), and hidden flags must be restored identically.
    assert_eq!(g.node_local_matrix(wheel0), Some(rest_wheel));
    assert_eq!(g.node_local_matrix(cab_node), Some(rest_cab));
    assert_eq!(g.selected_switch(hl_sw), -1);
    assert!(!g.is_node_hidden(wheel0));

    // Verify exact `VehicleLampGeometry` headlight positioning & damage gating.
    let lamps = VehicleLampGeometry {
        headlight_left: Vec3::new(-0.87, 3.47, -0.21),
        headlight_right: Vec3::new(0.87, 3.47, -0.21),
        headlight_size: 0.30,
        headlight_mode: 1,
        left_headlight_intact: true,
        right_headlight_intact: false,
        is_player: true,
    };
    let world_mat = Mat3x4::translation(Vec3::new(100.0, 200.0, 20.0));
    let lights = visuals.build_world_headlights(&world_mat, true, Some(lamps), None);
    assert_eq!(
        lights.len(),
        1,
        "low beam emits 1 overhead road pool spotlight"
    );
    assert!(
        (lights[0].position.y - 220.0).abs() < 1e-3,
        "20m ahead along +Y"
    );
    assert!((lights[0].position.z - 50.0).abs() < 1e-3, "30m above road");
    assert!(
        lights[0].direction.z < -0.99,
        "points straight down at road"
    );
    assert_eq!(lights[0].fader_priority, 150);
    // Damaged right headlight dims diffuse by 0.65x; both broken disables headlights.
    assert!(lights[0].diffuse[0] < 1.3);
    let mut both_broken = lamps;
    both_broken.left_headlight_intact = false;
    assert!(
        visuals
            .build_world_headlights(&world_mat, true, Some(both_broken), None)
            .is_empty()
    );
    // High beam emits 2 overhead spotlights (20m and 65m ahead).
    let mut high = lamps;
    high.headlight_mode = 2;
    high.right_headlight_intact = true;
    let high_lights = visuals.build_world_headlights(&world_mat, true, Some(high), None);
    assert_eq!(high_lights.len(), 2);
    assert!(high_lights[1].position.y > high_lights[0].position.y + 40.0);
    assert_eq!(high_lights[1].fader_priority, 140);
}

#[test]
fn project_vehicle_shadow_quad_stays_flat_on_ground_when_rolled_over() {
    let bmin = Vec3::new(-1.2, -3.5, -0.5);
    let bmax = Vec3::new(1.2, 3.5, 2.8);
    // Roll the truck 90 degrees around its forward (+Y) axis at height z = 1.5 over flat road z = 0.0.
    let rolled = Mat3x4::rotation_y(core::f32::consts::FRAC_PI_2)
        .mul_mat(&Mat3x4::translation(Vec3::new(10.0, 20.0, 1.5)));
    let corners = project_vehicle_shadow_quad(
        bmin,
        bmax,
        &rolled,
        (Vec3::new(10.0, 20.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),
    );
    for c in &corners {
        assert!(
            (c.z - 0.035).abs() < 1e-4,
            "rolled truck shadow corner must stay flat on asphalt, got z={}",
            c.z
        );
    }
    // Horizontal width must cover the rolled body height (~3.3m + 0.9m padding = ~4.2m).
    let span_x = corners[1].x - corners[0].x;
    assert!(
        span_x > 3.5,
        "expected rolled silhouette width, got {span_x}"
    );
}

#[test]
fn terrain_step4_checkerboard_grid_matches_sample_height_and_stays_static() {
    let mut tiles = [
        alloc_terrain_tile(),
        alloc_terrain_tile(),
        alloc_terrain_tile(),
    ];
    // Flat base at 450.0 with step-4 ridge at `(gx=0, gy=572)` and `(gx=4, gy=572)`.
    for tile in &mut tiles {
        for cell in tile.iter_mut() {
            cell.height = 450.0;
            cell.normal = [0.0, 0.0, 1.0];
        }
    }
    let loc_a = tile_location(0, 572);
    tiles[loc_a.tile_index][loc_a.cell_offset].height = 464.5;
    let loc_b = tile_location(4, 576);
    tiles[loc_b.tile_index][loc_b.cell_offset].height = 468.0;

    let mut terrain = TerrainRenderer::from_decoded_tiles(tiles, TERRAIN_GRID_BOUNDS);
    let _guard = crate::LIB_GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let cfg = crate::types::RenderConfig {
        width: 64,
        height: 64,
        ..crate::types::RenderConfig::default()
    };
    let Ok(mut engine) = RenderEngine::new_offscreen(cfg) else {
        return;
    };
    let mut assets = SceneAssetBank::new();
    let g = SceneGraph::new();
    let cam = VisibilityCamera::default();
    let ctx = WorldEmitterCamera {
        camera: &cam,
        camera_world_pos: Vec3::new(2050.0, -3750.0, 453.0),
        camera_yaw: -core::f32::consts::FRAC_PI_2,
        fog_scope: ScopedFogAmbient {
            fog_start: cam.fog_start,
            fog_end: cam.fog_end,
            fog_palette_idx: cam.fog_palette_idx,
            ambient: cam.ambient,
        },
        global_lights: &[],
        frame_time_secs: 0.0,
        params: FrameRenderParams::full_target(64, 64),
    };
    let tris = terrain
        .render(
            &mut engine,
            &mut assets,
            &g,
            ClusterId(0),
            &ctx,
            false,
            None,
        )
        .unwrap();
    assert_eq!(tris, 192 * 192 * 2);
    assert!(terrain.has_gpu_slab());
    let (verts_low, idx_low, verts_high, _idx_high) = terrain.build_compacted_plateau_meshes();
    // Compacted high split only stores vertices referenced by ridge triangles (<< full 37,249).
    assert!(verts_high.len() < 32);
    assert!(verts_low.len() <= 193 * 193);
    // Exact step-4 vertex at `(gx=0, gy=572)` matches `sample_height`.
    let expected_y = TERRAIN_GRID_BOUNDS.origin_y + 572.0 * TERRAIN_GRID_BOUNDS.scale_y;
    let found_ridge = verts_high.iter().any(|v| {
        (v.pos[0] - TERRAIN_GRID_BOUNDS.origin_x).abs() < 1e-2
            && (v.pos[1] - expected_y).abs() < 1e-2
            && (v.pos[2] - 464.5).abs() < 1e-2
    });
    assert!(
        found_ridge,
        "step-4 ridge vertex must retain exact height 464.5"
    );
    // Verify checkerboard diagonal flips between `(gx=0, gy=0)` (`!cross`: diag v00->v11)
    // and `(gx=4, gy=0)` (`cross`: diag v10->v01).
    let step_x = 4.0 * TERRAIN_GRID_BOUNDS.scale_x;
    let step_y = 4.0 * TERRAIN_GRID_BOUNDS.scale_y;
    let p = |i: usize| verts_low[idx_low[i] as usize].pos;
    // Quad (0, 0) tri 0 = [v00, v10, v11]
    assert!((p(0)[0] - TERRAIN_GRID_BOUNDS.origin_x).abs() < 1e-2);
    assert!((p(2)[0] - (TERRAIN_GRID_BOUNDS.origin_x + step_x)).abs() < 1e-2);
    assert!((p(2)[1] - (TERRAIN_GRID_BOUNDS.origin_y + step_y)).abs() < 1e-2);
    // Quad (4, 0) tri 0 = [v00, v10, v01]
    assert!((p(6)[0] - (TERRAIN_GRID_BOUNDS.origin_x + step_x)).abs() < 1e-2);
    assert!((p(7)[0] - (TERRAIN_GRID_BOUNDS.origin_x + 2.0 * step_x)).abs() < 1e-2);
    assert!((p(8)[0] - (TERRAIN_GRID_BOUNDS.origin_x + step_x)).abs() < 1e-2);
    assert!((p(8)[1] - (TERRAIN_GRID_BOUNDS.origin_y + step_y)).abs() < 1e-2);
}

#[test]
fn weather_apply_live_updates_and_restores_palette4_road_refl_and_cab_helpers() {
    let mut g = SceneGraph::new();
    let clu = g.add_empty_cluster("ap_test");
    assert!(g.push_cluster_material(
        clu,
        openkor_scene::SceneMaterial {
            name: "mat_refl_road".into(),
            spec: openkor_formats::scene_res::parse_material_spec(
                "tex 1 env 0.07 0.07 notile coord 2",
                false,
            ),
        },
    ));
    assert!(g.push_cluster_material(
        clu,
        openkor_scene::SceneMaterial {
            name: "mat_road0".into(),
            spec: openkor_formats::scene_res::parse_material_spec("tex 2 col 7", false),
        },
    ));
    assert!(g.set_cluster_road_material(clu, 0, Some(openkor_scene::MaterialId(1))));
    let mut assets = SceneAssetBank::new();
    let prev_p4 = assets.shared_palette_entry(4);
    let params = WeatherLiveParams {
        root_palette_grey: 120,
        stillness: 0.75,
        sky_idx: 1,
        ..WeatherLiveParams::default()
    };
    let (out, backup) = WeatherVisuals::apply_live(&mut g, &mut assets, &params);
    assert_eq!(out.sky_idx, 1);
    assert_eq!(assets.shared_palette_entry(4), [120, 120, 120]);
    let m_wet = &g.cluster(clu).unwrap().materials[0].spec;
    assert_ne!(
        m_wet.flags & 0x2000,
        0,
        "Copter_OnModuleLoad parity must enable 0x2000 on mat_refl_road"
    );
    assert!((m_wet.reflect - 0.15).abs() < 1e-5);
    assert_eq!(
        g.cluster(clu).unwrap().materials[1].spec.color,
        4,
        "Weather_ApplyDaylightPresenter must bind road_materials[0..6] to palette slot 4"
    );
    backup.restore_with_assets(&mut g, &mut assets);
    assert_eq!(assets.shared_palette_entry(4), prev_p4);
    assert_eq!(g.cluster(clu).unwrap().materials[0].spec.flags & 0x2000, 0);
    assert_eq!(g.cluster(clu).unwrap().materials[1].spec.color, 6);

    // Retail tree shadow specs & quad generation (`shadtree0` for 0/4, `shadtree1` for 1/2/3/5/6).
    assert_eq!(retail_tree_shadow_spec(0 << 8), (false, 0.50));
    assert_eq!(retail_tree_shadow_spec(1 << 8), (true, 0.75));
    assert_eq!(retail_tree_shadow_spec(2 << 8), (true, 2.0 / 3.0));
    assert_eq!(retail_tree_shadow_spec(3 << 8), (true, 0.80));
    assert_eq!(retail_tree_shadow_spec(4 << 8), (false, 0.80));
    assert_eq!(retail_tree_shadow_spec(5 << 8), (true, 0.55));
    assert_eq!(retail_tree_shadow_spec(6 << 8), (true, 1.00));
    let mut tshad = Vec::new();
    append_tree_shadow_quad(
        &mut tshad,
        Vec3::new(10.0, 20.0, 1.0),
        Vec3::new(0.0, 0.0, 1.0),
        6.0,
        [0.0, 0.0],
        [0.8, 0.8, 0.7],
        0.9,
    );
    assert_eq!(tshad.len(), 6);
    assert!((tshad[0].pos[2] - 1.10).abs() < 1e-5);
    assert!((f32::from(tshad[0].color[3]) / 255.0 - 0.80).abs() < 0.01);

    // Retail odometer digits (`123_456` -> `[1, 2, 3, 4, 5]` for 100k..10s drums).
    assert_eq!(compute_odometer_digits(123_456.0, true), [1, 2, 3, 4, 5]);
    assert_eq!(compute_odometer_digits(-5.0, true), [0, 0, 0, 0, 0]);
    let off = compute_chase_panel_local_offset(1280, 720);
    assert!(off.x < 0.0 && off.z < 0.0);
    let mut beams = Vec::new();
    VehicleVisuals::append_headlight_beam_quads(
        &Mat3x4::IDENTITY,
        None,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        true,
        1.0,
        &mut beams,
    );
    assert_eq!(beams.len(), 2 * 6 * 6);
    // Zeroed lamp offsets (e.g. semitrailer without headlights) emit zero volumetric puffs.
    let mut trailer_beams = Vec::new();
    VehicleVisuals::append_headlight_beam_quads(
        &Mat3x4::IDENTITY,
        Some(VehicleLampGeometry {
            headlight_left: Vec3::ZERO,
            headlight_right: Vec3::ZERO,
            headlight_size: 0.0,
            headlight_mode: 1,
            left_headlight_intact: true,
            right_headlight_intact: true,
            is_player: false,
        }),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        false,
        1.0,
        &mut trailer_beams,
    );
    assert!(trailer_beams.is_empty());
}

#[test]
fn police_siren_spotlights_rotate_in_place_around_rest_pos_with_high_priority() {
    use openkor_formats::b3d::B3dLightKind;
    use openkor_scene::SceneNode;

    let mut g = SceneGraph::new();
    let cid = g.add_empty_cluster("trucks");
    let mk_light = |g: &mut SceneGraph, name: &str, dir: Vec3, rgb: [f32; 3]| {
        g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: cid,
            alive: true,
            name: name.to_owned(),
            raw_kind: 33,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
            slots: Vec::new(),
            kind: SceneNodeKind::Light {
                i136: 1,
                global_pass: true,
                light_kind: B3dLightKind::Spot,
                pos: Vec3::ZERO,
                dir,
                color: [1.0, 0.0, 0.002, 1.0],
                cone_inner: 0.5,
                cone_outer: 1.5,
                extra: rgb,
                legacy_lamp: false,
            },
        })
    };
    let cl1 = mk_light(&mut g, "cl1", Vec3::new(0.0, 1.0, 0.0), [1.0, 0.0, 0.0]);
    let cl2 = mk_light(&mut g, "cl2", Vec3::new(0.0, -1.0, 0.0), [0.0, 0.0, 1.0]);
    let rest_r = Vec3::new(-0.25, 0.0, 1.5);
    let rest_b = Vec3::new(0.25, 0.0, 1.5);
    let parts = VehicleCarParts {
        beacon_nodes: [Some((NodeId(1), rest_r)), Some((NodeId(2), rest_b))],
        beacon_lights: [Some(cl1), Some(cl2)],
        ..Default::default()
    };
    let visuals = VehicleVisuals::default();
    let world_mat = Mat3x4::translation(Vec3::new(100.0, 200.0, 10.0));
    // `beacon_angle = PI / 4` -> `rot = rotation_z(PI / 2)`: directions rotate 90 deg,
    // while positions stay fixed at `world_origin + rest_pos`.
    let lights =
        visuals.build_police_siren_spotlights(&g, &parts, &world_mat, std::f32::consts::FRAC_PI_4);
    assert_eq!(lights.len(), 2);
    assert!((lights[0].position - Vec3::new(99.75, 200.0, 11.5)).length() < 1e-4);
    assert!((lights[1].position - Vec3::new(100.25, 200.0, 11.5)).length() < 1e-4);
    assert!(lights[0].direction.x.abs() > 0.99 && lights[0].direction.y.abs() < 1e-4);
    assert!(lights[0].direction.dot(lights[1].direction) < -0.99);
    assert_eq!(lights[0].fader_priority, 140);
    assert_eq!(lights[1].fader_priority, 140);
}

#[test]
fn wind_particles_spawn_leaves_and_dust_and_respect_biome_suppression() {
    let mut wp = WindParticlesVisuals::default();
    let dry_input = WindParticlesLiveInput {
        dt_secs: 1.0 / 30.0,
        wind_y: 12.0,
        weather_wave: 0.2,
        under_roof: false,
        suppress_leaves: false,
        enabled: true,
        anchor_pos: Vec3::new(100.0, 200.0, 10.0),
        player_vel: Vec3::new(0.0, 15.0, 0.0),
        heading_yaw: 0.0,
        brightness: 1.0,
    };
    for _ in 0..30 {
        wp.step(&dry_input);
    }
    let (leaves, puffs) = wp.active_counts();
    assert!(leaves > 0, "dry gust wind must spawn leave01..04 particles");
    assert!(puffs > 0, "dry gust wind must spawn dust02 billows");

    // Desert/Alpine/snow biome suppresses leaves while still allowing wind dust billows.
    wp.reset();
    let suppressed = WindParticlesLiveInput {
        suppress_leaves: true,
        ..dry_input
    };
    for _ in 0..30 {
        wp.step(&suppressed);
    }
    let (sup_leaves, sup_puffs) = wp.active_counts();
    assert_eq!(sup_leaves, 0, "desert/snow biomes must suppress leaves");
    assert!(
        sup_puffs > 0,
        "wind dust billows still spawn when leaves are suppressed"
    );

    // Spinning leaf quad UVs must remain strictly inside `[0.0, 1.0]` at all angles (no wrap).
    for deg in [0.0_f32, 30.0, 45.0, 90.0, 135.0, 225.0] {
        let quad = WindParticlesVisuals::build_leaf_quad(
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            0.24,
            deg.to_radians(),
            [1.0; 4],
        );
        for v in &quad {
            assert!(
                (0.0..=1.0).contains(&v.uv0[0]) && (0.0..=1.0).contains(&v.uv0[1]),
                "leaf UV escaped [0, 1] at {deg} deg: {:?}",
                v.uv0
            );
        }
    }

    // Police beacon glow shift must be symmetric between red and blue (no windshield float).
    let parts = VehicleCarParts {
        cop_glow_red: Some(NodeId(1)),
        cop_glow_blue: Some(NodeId(2)),
        cop_glow_red_pts: [
            Some(Vec3::new(-0.135, 0.0, 1.35)),
            Some(Vec3::new(-0.273, 0.0, 1.35)),
            Some(Vec3::new(-0.410, 0.0, 1.35)),
        ],
        cop_glow_blue_pts: [
            Some(Vec3::new(0.135, 0.0, 1.35)),
            Some(Vec3::new(0.273, 0.0, 1.35)),
            Some(Vec3::new(0.410, 0.0, 1.35)),
        ],
        ..Default::default()
    };
    let flares = VehicleVisuals::build_police_siren_glow_instances(
        &parts,
        &Mat3x4::IDENTITY,
        Vec3::new(0.0, 6.0, 3.0),
        0.0,
    );
    for &(_, mat) in &flares {
        assert!(
            mat.m[10].abs() < 0.35,
            "beacon glow must stay anchored on roof lightbar (Y < 0.35 m), got Y={}",
            mat.m[10]
        );
    }
}

#[test]
fn precipitation_and_wind_dust_respect_snow_brightness_and_uv_spin() {
    use crate::types::RenderConfig;

    let _guard = crate::LIB_GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let cfg = RenderConfig {
        width: 64,
        height: 64,
        ..RenderConfig::default()
    };
    let mut engine = match RenderEngine::new_offscreen(cfg) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut assets = SceneAssetBank::new();
    let graph = SceneGraph::new();
    let clu = ClusterId(0);
    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        proj_mat: crate::scene_submit::build_perspective_proj(1.5, 1.125, false, Some(1.0)),
        near_z: 0.5,
        far_z: 500.0,
        viewport_width: 64,
        viewport_height: 64,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let fog = ScopedFogAmbient {
        fog_start: 100.0,
        fog_end: 500.0,
        fog_palette_idx: 8,
        ambient: [0.5, 0.5, 0.5],
    };
    let params = FrameRenderParams::full_target(64, 64);

    let mut precip = PrecipitationVisuals::new();
    let snow_ctx = WorldEmitterCamera {
        camera: &cam,
        camera_world_pos: Vec3::new(0.0, 0.0, 500.0),
        camera_yaw: 0.0,
        fog_scope: fog,
        global_lights: &[],
        params,
        frame_time_secs: 0.0,
    };
    let night_snow = PrecipitationLiveInput {
        dt_secs: 0.05,
        weather_wave: 1.0,
        under_roof: false,
        wind_y: -4.0,
        vehicle_speed_mps: 0.0,
        fog_palette_rgb: [30, 35, 45],
        brightness: 0.10,
    };
    let snow_tris = precip
        .step_and_render(
            &mut engine,
            &mut assets,
            &graph,
            clu,
            &snow_ctx,
            &night_snow,
            None,
            |_, _, _| None,
        )
        .unwrap();
    assert!(snow_tris > 0 && precip.falling.iter().all(|p| p.is_snow));
    // Night snow greyscale clamps at 0.25 (`(0.10 * 1.25).clamp(0.25, 0.76)`), vertex alpha 1.0
    // so falling snow uses unattenuated `snow.txr` alpha (`BlockSnow` `MATERIAL_HAS_TTX`).
    let sample_col = precip.scratch_snow[0].color;
    assert!((f32::from(sample_col[0]) / 255.0 - 0.25).abs() < 0.01);
    assert_eq!(sample_col[3], 255);

    // Daylight brightness clamps snow greyscale at retail 0.76 (`0xC0/0xC2`).
    let day_snow = PrecipitationLiveInput {
        brightness: 1.0,
        ..night_snow
    };
    let _ = precip
        .render_only(
            &mut engine,
            &mut assets,
            &graph,
            clu,
            &snow_ctx,
            &day_snow,
            None,
        )
        .unwrap();
    assert!((f32::from(precip.scratch_snow[0].color[0]) / 255.0 - 0.76).abs() < 0.01);

    // Wind dust puffs spin continuously (`uv_ang` advances with `uv_rate`).
    let mut wp = WindParticlesVisuals::default();
    let wind_in = WindParticlesLiveInput {
        dt_secs: 0.05,
        wind_y: 12.0,
        weather_wave: 0.2,
        under_roof: false,
        suppress_leaves: true,
        enabled: true,
        anchor_pos: Vec3::new(0.0, 0.0, 10.0),
        player_vel: Vec3::new(0.0, 15.0, 0.0),
        heading_yaw: 0.0,
        brightness: 1.0,
    };
    for _ in 0..30 {
        wp.step(&wind_in);
    }
    assert!(!wp.puffs.is_empty());
    let ang_before = wp.puffs[0].uv_ang;
    let rate = wp.puffs[0].uv_rate;
    wp.step(&wind_in);
    assert!(
        rate.abs() > 0.0 && (wp.puffs[0].uv_ang - ang_before).abs() > 1e-4,
        "wind dust puff must rotate continuously"
    );
}

#[test]
fn marine_renderer_respects_bukhta_cutout_and_weather_amplitude() {
    use crate::types::RenderConfig;

    let _guard = crate::LIB_GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut marine = MarineRenderer::new();
    // Starts calm (0.30 m), ramps toward storm (1.50 m) under high `world_lamp_level`
    // (`SMOOTH_ALPHA = 0.9995`), decays back down in clear weather, and resets immediately.
    assert!((marine.current_amplitude() - 0.30).abs() < 0.02);
    for _ in 0..5000 {
        marine.step_weather(10.0);
    }
    assert!(marine.current_amplitude() > 1.35);
    for _ in 0..5000 {
        marine.step_weather(0.0);
    }
    assert!(marine.current_amplitude() < 0.45);
    for _ in 0..5000 {
        marine.step_weather(10.0);
    }
    assert!(marine.current_amplitude() > 1.35);
    marine.reset();
    assert!((marine.current_amplitude() - 0.30).abs() < 0.02);

    // Bukhta left-turn tunnel (`room_bd02`, `(-1750, 3660)`) & Klyuchi road (`room_ba10`,
    // `(-2400, 3100)`) fall strictly inside `MarineGrid_Outside` (`x <= -1700 && y <= 3750`).
    assert!(marine.sample_sea_height(-1750.0, 3660.0, 1.0).is_none());
    assert!(marine.sample_sea_height(-2400.0, 3100.0, 1.0).is_none());
    // Open sea north of `y = 3750` and east of `x = -1700` still samples cleanly.
    assert!(marine.sample_sea_height(-1750.0, 3900.0, 1.0).is_some());
    assert!(marine.sample_sea_height(-1500.0, 3500.0, 1.0).is_some());

    // Offscreen render centered over Bukhta tunnel emits zero wave triangles inside the cutout.
    let cfg = RenderConfig {
        width: 64,
        height: 64,
        ..RenderConfig::default()
    };
    let Ok(mut engine) = RenderEngine::new_offscreen(cfg) else {
        return;
    };
    let mut assets = SceneAssetBank::new();
    let graph = SceneGraph::new();
    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        proj_mat: crate::scene_submit::build_perspective_proj(1.5, 1.125, false, Some(1.0)),
        near_z: 0.5,
        far_z: 1000.0,
        viewport_width: 64,
        viewport_height: 64,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let ctx = WorldEmitterCamera {
        camera: &cam,
        camera_world_pos: Vec3::new(-1750.0, 3660.0, -3.0),
        camera_yaw: 0.0,
        fog_scope: ScopedFogAmbient {
            fog_start: 100.0,
            fog_end: 500.0,
            fog_palette_idx: 8,
            ambient: [0.5, 0.5, 0.5],
        },
        global_lights: &[],
        params: FrameRenderParams::full_target(64, 64),
        frame_time_secs: 1.0,
    };
    let (tris, _) = marine
        .render(
            &mut engine,
            &mut assets,
            &graph,
            ClusterId(0),
            None,
            &ctx,
            None,
        )
        .unwrap();
    assert!(tris > 4);
    for tri in marine.scratch_indices.as_chunks::<3>().0 {
        let v0 = marine.scratch_verts[tri[0] as usize].pos;
        let v1 = marine.scratch_verts[tri[1] as usize].pos;
        let v2 = marine.scratch_verts[tri[2] as usize].pos;
        let cx = (v0[0] + v1[0] + v2[0]) / 3.0;
        let cy = (v0[1] + v1[1] + v2[1]) / 3.0;
        assert!(
            !MarineRenderer::is_excluded_land(cx, cy),
            "sea wave triangle leaked into Bukhta/Klyuchi cutout at ({cx}, {cy})"
        );
    }
}

#[test]
fn packet_b_ground_snow_flakes_and_road_headlight_cones_emit_geometry() {
    let _guard = crate::LIB_GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
        width: 64,
        height: 64,
        ..crate::RenderConfig::default()
    })
    .expect("offscreen engine");
    let mut assets = SceneAssetBank::new();
    let mut graph = SceneGraph::new();
    let clu = graph.add_empty_cluster("common");
    let cam = VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(0.0, 0.0, -500.0)),
        ..VisibilityCamera::default()
    };
    let params = FrameRenderParams::full_target(64, 64);
    let ctx = WorldEmitterCamera {
        camera: &cam,
        camera_world_pos: Vec3::new(0.0, 0.0, 500.0),
        camera_yaw: 0.0,
        fog_scope: ScopedFogAmbient {
            fog_start: 100.0,
            fog_end: 500.0,
            fog_palette_idx: -1,
            ambient: [0.6, 0.6, 0.6],
        },
        global_lights: &[],
        frame_time_secs: 1.0,
        params,
    };
    let mut precip = PrecipitationVisuals::new();
    let input = PrecipitationLiveInput {
        dt_secs: 0.05,
        weather_wave: 0.9,
        wind_y: 4.0,
        brightness: 0.7,
        fog_palette_rgb: [200, 200, 215],
        under_roof: false,
        vehicle_speed_mps: 10.0,
    };
    for _ in 0..4 {
        let _ = precip.step_and_render(
            &mut engine,
            &mut assets,
            &graph,
            clu,
            &ctx,
            &input,
            None,
            |_x, _y, z| Some((z - 2.0, false)),
        );
    }
    assert!(
        !precip.ground_snow.is_empty(),
        "expected stationary DropEmitterSnow ground snow flakes to spawn at z=500m"
    );

    let mut beam_verts = Vec::new();
    VehicleVisuals::append_road_headlight_cone_quads(
        &Mat3x4::IDENTITY,
        None,
        0.0,
        true,
        0.8,
        &mut beam_verts,
    );
    assert_eq!(beam_verts.len(), 12, "two headlights -> 2 quads = 12 verts");
    assert!((beam_verts[0].pos[2] - 0.09).abs() < 1e-4);
}

#[test]
fn stage4d5_packet_b_headlight_layers_sky_mirror_cab_daylight_and_effects_table() {
    // 1. Layer 1 Fx_Beam ray clipping: stops cleanly at wall distance & skips when wall <= 1.85 m.
    let mut unclipped = Vec::new();
    VehicleVisuals::append_road_headlight_cone_quads_clipped(
        &Mat3x4::IDENTITY,
        None,
        0.0,
        true,
        1.0,
        None,
        &mut unclipped,
    );
    let mut clipped = Vec::new();
    VehicleVisuals::append_road_headlight_cone_quads_clipped(
        &Mat3x4::IDENTITY,
        None,
        0.0,
        true,
        1.0,
        Some(6.0),
        &mut clipped,
    );
    let max_y_unclipped = unclipped
        .iter()
        .map(|v| v.pos[1])
        .fold(f32::NEG_INFINITY, f32::max);
    let max_y_clipped = clipped
        .iter()
        .map(|v| v.pos[1])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(max_y_unclipped > 25.0 && max_y_clipped < 9.5);
    let mut blocked = Vec::new();
    VehicleVisuals::append_road_headlight_cone_quads_clipped(
        &Mat3x4::IDENTITY,
        None,
        0.0,
        true,
        1.0,
        Some(1.5),
        &mut blocked,
    );
    assert!(
        blocked.is_empty(),
        "wall right at bumper must suppress beam"
    );

    // 2. Layer 3 VehGlowTable volumetric cones (`NarrowLong` headlight + `Wide` brake/reverse).
    let mut table = openkor_scene::VehGlowTable::new();
    let mut cone_verts = Vec::new();
    let emitted_head = VehicleVisuals::append_veh_glow_cone_quads(
        &mut table,
        42,
        0,
        Vec3::new(0.0, 3.0, 0.8),
        Vec3::new(0.0, 1.0, -0.05),
        openkor_scene::GlowConeMode::NarrowLong,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        None,
        [1.0, 0.97, 0.88],
        0.9,
        None,
        &mut cone_verts,
    );
    assert!(emitted_head && !cone_verts.is_empty());
    assert!(table.hit_count(42, 0) > 0);
    let mut stop_verts = Vec::new();
    assert!(VehicleVisuals::append_veh_glow_cone_quads(
        &mut table,
        42,
        2,
        Vec3::new(-0.8, -3.0, 0.8),
        Vec3::new(0.0, -1.0, 0.0),
        openkor_scene::GlowConeMode::Wide,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        None,
        [1.0, 0.18, 0.12],
        0.8,
        None,
        &mut stop_verts,
    ));
    assert!(!stop_verts.is_empty());

    // 3. `skyMirrorKey` switch update & clean restore in `WeatherVisuals::apply_live`.
    let mut g = SceneGraph::new();
    let clu = ClusterId(0);
    let child0 = g.insert_node(openkor_scene::SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "s0".into(),
        raw_kind: 0,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        parent: None,
        slots: Vec::new(),
        kind: SceneNodeKind::SortedGroup,
    });
    let sw = g.insert_node(openkor_scene::SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "skyMirrorKey".into(),
        raw_kind: 21,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        parent: None,
        slots: vec![vec![child0], vec![child0], vec![child0], vec![child0]],
        kind: SceneNodeKind::Switch {
            active_slot: 0,
            refer_target: None,
            refer_node: None,
        },
    });
    let mut assets = SceneAssetBank::new();
    let (_, backup) = WeatherVisuals::apply_live(
        &mut g,
        &mut assets,
        &WeatherLiveParams {
            wave_value: 0.76,
            ..WeatherLiveParams::default()
        },
    );
    assert_eq!(g.selected_switch(sw), 3);
    backup.restore(&mut g);
    assert_eq!(g.selected_switch(sw), 0);

    // 4. Retail cab daylight modulation (`sin(hour*pi/24)^2*0.5+0.5`).
    assert!((retail_cab_daylight_scale(0.0) - 0.5).abs() < 1e-6);
    assert!((retail_cab_daylight_scale(12.0) - 1.0).abs() < 1e-6);
    assert!((retail_cab_daylight_scale(6.0) - 0.75).abs() < 1e-6);

    // 5. Retail `Effects_FromSettings` 23 thresholds.
    let low = EffectsQualityTable::from_settings(0, 0);
    assert!(!low.wheel_dust && !low.car_shadows && !low.road_headlight_beams);
    assert_eq!(low.always_one, 1.0);
    let mid = EffectsQualityTable::from_settings(25, 25);
    assert!(mid.wheel_dust && mid.car_shadows && mid.vapor_smoke);
    assert!(!mid.skidmarks && !mid.road_drops && !mid.volumetric_cones);
    let high = EffectsQualityTable::from_settings(60, 60);
    assert!(high.skidmarks && high.road_drops && high.water_drops && high.glare_ext);
    assert!(!high.volumetric_cones && !high.wind_leaves);
    let max = EffectsQualityTable::from_settings(100, 100);
    assert!(max.volumetric_cones && max.wind_leaves && max.wind_debris && max.max_fx);
    assert!((max.scale_grf_48 - 1.0).abs() < 1e-4 && (max.scale_dtl_6c - 1.0).abs() < 1e-4);

    // 6. Regression (review #2): `clear()` per frame sustains >25 active cones across frames without flickering.
    let mut busy_table = openkor_scene::VehGlowTable::new();
    for _frame in 0..2 {
        busy_table.clear();
        let mut emitted_count = 0usize;
        for owner in 0..32u64 {
            let mut v = Vec::new();
            if VehicleVisuals::append_veh_glow_cone_quads(
                &mut busy_table,
                owner,
                0,
                Vec3::new(0.0, 3.0, 0.8),
                Vec3::new(0.0, 1.0, -0.05),
                openkor_scene::GlowConeMode::Wide,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                None,
                [1.0, 0.97, 0.88],
                0.9,
                None,
                &mut v,
            ) {
                emitted_count += 1;
            }
        }
        assert_eq!(
            emitted_count, 32,
            "all 32 active cones must emit every frame with zero alternating-frame drops"
        );
    }
}

#[test]
fn precipitation_splash_probe_budget_is_fps_invariant() {
    let mut p60 = PrecipitationVisuals::new();
    let mut p240 = PrecipitationVisuals::new();
    let mut p600 = PrecipitationVisuals::new();

    // Frame 1 gets the full initial burst immediately (headless parity).
    assert_eq!(p60.take_splash_probe_count(1.0 / 60.0, true), 10);
    assert_eq!(p240.take_splash_probe_count(1.0 / 240.0, true), 10);
    assert_eq!(p600.take_splash_probe_count(1.0 / 600.0, true), 10);

    // Over the next 1.0 second, 60 Hz, 240 Hz, and 600 Hz all issue ~600 rain probes.
    let sum60: usize = (0..60)
        .map(|_| p60.take_splash_probe_count(1.0 / 60.0, true))
        .sum();
    let sum240: usize = (0..240)
        .map(|_| p240.take_splash_probe_count(1.0 / 240.0, true))
        .sum();
    let sum600: usize = (0..600)
        .map(|_| p600.take_splash_probe_count(1.0 / 600.0, true))
        .sum();
    assert!((598..=602).contains(&sum60), "sum60={sum60}");
    assert!((598..=602).contains(&sum240), "sum240={sum240}");
    assert!((598..=602).contains(&sum600), "sum600={sum600}");

    // Snow caps at 360 probes/sec.
    p240.reset();
    let _ = p240.take_splash_probe_count(1.0 / 240.0, false);
    let snow240: usize = (0..240)
        .map(|_| p240.take_splash_probe_count(1.0 / 240.0, false))
        .sum();
    assert!((358..=362).contains(&snow240), "snow240={snow240}");
}

#[test]
fn ground_snow_is_stationary_019m_vertical_and_fades_over_1s_and_rain_splash_preserves_002m() {
    let _guard = crate::LIB_GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
        width: 64,
        height: 64,
        ..crate::RenderConfig::default()
    })
    .expect("offscreen engine");
    let mut assets = SceneAssetBank::new();
    let mut graph = SceneGraph::new();
    let clu = graph.add_empty_cluster("common");
    let make_cam = |z: f32| VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(0.0, 0.0, -z)),
        proj_mat: crate::scene_submit::build_perspective_proj(1.5, 1.125, false, Some(1.0)),
        near_z: 0.5,
        far_z: 500.0,
        viewport_width: 64,
        viewport_height: 64,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let fog = ScopedFogAmbient {
        fog_start: 100.0,
        fog_end: 500.0,
        fog_palette_idx: -1,
        ambient: [0.5, 0.5, 0.5],
    };
    let params = FrameRenderParams::full_target(64, 64);

    // 1. Spawn ground snow over flat surface z = 498.0 m under wind_y = 4.0
    //    (dt = 0.055 s leaves a 0.5 fractional remainder in `ground_snow_accum`).
    let cam500 = make_cam(500.0);
    let ctx500 = WorldEmitterCamera {
        camera: &cam500,
        camera_world_pos: Vec3::new(0.0, 0.0, 500.0),
        camera_yaw: 0.0,
        fog_scope: fog,
        global_lights: &[],
        params,
        frame_time_secs: 0.0,
    };
    let mut precip = PrecipitationVisuals::new();
    let snow_spawn_in = PrecipitationLiveInput {
        dt_secs: 0.055,
        weather_wave: 0.9,
        under_roof: false,
        wind_y: 4.0,
        vehicle_speed_mps: 0.0,
        fog_palette_rgb: [200, 200, 215],
        brightness: 1.0,
    };
    precip
        .step_and_render(
            &mut engine,
            &mut assets,
            &graph,
            clu,
            &ctx500,
            &snow_spawn_in,
            None,
            |_x, _y, _z| Some((498.0, false)),
        )
        .unwrap();
    assert!(
        !precip.ground_snow.is_empty(),
        "ground snow must spawn over sampled surface"
    );
    assert!(
        precip.ground_snow_accum > 0.0,
        "fractional dt must leave a non-zero remainder before !is_snow reset test"
    );
    let spawned_positions: Vec<Vec3> = precip.ground_snow.iter().map(|g| g.pos).collect();
    for p in &spawned_positions {
        assert!(
            (p.z - 498.25).abs() < 1e-4,
            "ground snow must spawn at gz + 0.25 m, got {}",
            p.z
        );
    }

    // Isolate ground snow vertices at phase = 1.0 and verify 0.19 m geometry, UVs, and alpha.
    precip.falling.clear();
    precip
        .render_only(
            &mut engine,
            &mut assets,
            &graph,
            clu,
            &ctx500,
            &snow_spawn_in,
            None,
        )
        .unwrap();
    assert_eq!(precip.scratch_snow.len(), spawned_positions.len() * 3);
    let expected_alpha_full = 191.25 / 255.0;
    for tri in precip.scratch_snow.as_chunks::<3>().0 {
        let v0 = Vec3::new(tri[0].pos[0], tri[0].pos[1], tri[0].pos[2]);
        let v1 = Vec3::new(tri[1].pos[0], tri[1].pos[1], tri[1].pos[2]);
        let v2 = Vec3::new(tri[2].pos[0], tri[2].pos[1], tri[2].pos[2]);
        assert!((v0.z - v1.z - 0.19).abs() < 1e-4, "height must be 0.19 m");
        assert!(
            (v1.z - v2.z).abs() < 1e-4,
            "base vertices must be horizontal"
        );
        assert!(
            ((v1 - v2).length() - 0.19).abs() < 1e-4,
            "width must be 0.19 m, got {}",
            (v1 - v2).length()
        );
        assert_eq!(tri[0].uv0, [0.0, 0.0]);
        assert_eq!(tri[1].uv0, [0.5, 1.0]);
        assert_eq!(tri[2].uv0, [1.0, 0.0]);
        assert!((f32::from(tri[0].color[0]) / 255.0 - 0.76).abs() < 0.01);
        assert!((f32::from(tri[0].color[3]) / 255.0 - expected_alpha_full).abs() < 0.01);
    }

    // 2. Disable further spawning and advance 0.5 s in 0.1 s steps: flakes stay stationary and
    //    alpha drops linearly to half.
    let decay_in = PrecipitationLiveInput {
        dt_secs: 0.1,
        weather_wave: 0.0,
        ..snow_spawn_in
    };
    for _ in 0..5 {
        precip
            .step_and_render(
                &mut engine,
                &mut assets,
                &graph,
                clu,
                &ctx500,
                &decay_in,
                None,
                |_x, _y, _z| Some((498.0, false)),
            )
            .unwrap();
    }
    assert_eq!(
        precip.ground_snow_accum, 0.0,
        "accumulator must reset when !is_snow"
    );
    assert_eq!(precip.ground_snow.len(), spawned_positions.len());
    for (g, expected_pos) in precip.ground_snow.iter().zip(&spawned_positions) {
        assert!(
            (g.pos - *expected_pos).length() < 1e-5,
            "ground snow must remain stationary under wind: {:?} vs {:?}",
            g.pos,
            expected_pos
        );
        assert!((g.phase - 0.5).abs() < 1e-4);
    }
    precip.falling.clear();
    precip
        .render_only(
            &mut engine,
            &mut assets,
            &graph,
            clu,
            &ctx500,
            &decay_in,
            None,
        )
        .unwrap();
    assert!(
        (f32::from(precip.scratch_snow[0].color[3]) / 255.0 - 0.5 * expected_alpha_full).abs()
            < 0.01,
        "alpha at 0.5 s must be half of 191.25/255"
    );

    // 3. Advance another 0.6 s (total 1.1 s > 1.0 s): all ground snow flakes expire.
    for _ in 0..6 {
        precip
            .step_and_render(
                &mut engine,
                &mut assets,
                &graph,
                clu,
                &ctx500,
                &decay_in,
                None,
                |_x, _y, _z| Some((498.0, false)),
            )
            .unwrap();
    }
    assert!(
        precip.ground_snow.is_empty(),
        "ground snow must expire after 1.0 s"
    );

    // 4. Overlap altitude band (470..475 m): shared hit_ring spawns rain splashes at gz + 0.02 m
    //    and ground snow at gz + 0.25 m.
    let cam472 = make_cam(472.0);
    let ctx472 = WorldEmitterCamera {
        camera: &cam472,
        camera_world_pos: Vec3::new(0.0, 0.0, 472.0),
        camera_yaw: 0.0,
        fog_scope: fog,
        global_lights: &[],
        params,
        frame_time_secs: 0.0,
    };
    precip.reset();
    precip
        .step_and_render(
            &mut engine,
            &mut assets,
            &graph,
            clu,
            &ctx472,
            &snow_spawn_in,
            None,
            |_x, _y, _z| Some((470.0, false)),
        )
        .unwrap();
    assert!(
        !precip.splashes.is_empty(),
        "rain splashes must spawn in 470..475 m overlap"
    );
    assert!(
        !precip.ground_snow.is_empty(),
        "ground snow must spawn in 470..475 m overlap"
    );
    assert!(
        precip
            .splashes
            .iter()
            .all(|s| (s.pos.z - 470.02).abs() < 1e-4),
        "rain splashes must preserve exact gz + 0.02 m offset"
    );
    assert!(
        precip
            .ground_snow
            .iter()
            .all(|g| (g.pos.z - 470.25).abs() < 1e-4),
        "ground snow must use exact gz + 0.25 m offset"
    );
}

#[test]
fn snow_pass_draw_state_forces_modulate_only_when_textured() {
    use crate::TextureId;

    // Textured "snow" with MATERIAL_HAS_TTX (SELECTARG1 = 2) -> forced to MODULATE (4).
    let mut st_tex = Draw3DState::default();
    st_tex.stages[0].texture = TextureId(1);
    st_tex.stages[0].alpha_op = 2; // SELECTARG1
    st_tex.stages[0].alpha_arg1 = 2; // TEXTURE
    st_tex.stages[0].alpha_arg2 = 1; // CURRENT
    st_tex.color_key_enable = true;
    PrecipitationVisuals::configure_pass_draw_state("snow", &mut st_tex, true);
    assert_eq!(st_tex.stages[0].alpha_op, 4);
    assert_eq!(st_tex.stages[0].alpha_arg1, 2);
    assert_eq!(st_tex.stages[0].alpha_arg2, 0);
    assert!(
        st_tex.alpha_blend_enable
            && st_tex.z_enable
            && !st_tex.z_write_enable
            && !st_tex.color_key_enable
    );

    // Untextured "snow" fallback (alpha_op = 2 SELECTARG1 DIFFUSE) -> untouched so alpha is not squared.
    let mut st_untex = Draw3DState::default();
    st_untex.stages[0].texture = TextureId::INVALID;
    st_untex.stages[0].alpha_op = 2;
    st_untex.stages[0].alpha_arg1 = 0;
    PrecipitationVisuals::configure_pass_draw_state("snow", &mut st_untex, false);
    assert_eq!(st_untex.stages[0].alpha_op, 2);
    assert_eq!(st_untex.stages[0].alpha_arg1, 0);
    assert!(!st_untex.fog_enable);

    // Non-snow pass ("rain") keeps its compiled stage-0 alpha_op untouched.
    let mut st_rain = Draw3DState::default();
    st_rain.stages[0].texture = TextureId(2);
    st_rain.stages[0].alpha_op = 2;
    st_rain.stages[0].alpha_arg1 = 2;
    PrecipitationVisuals::configure_pass_draw_state("rain", &mut st_rain, true);
    assert_eq!(st_rain.stages[0].alpha_op, 2);
}

#[test]
fn phase3_clustered_vehicle_lights_hemisphere_ambient_and_downward_lightning() {
    use crate::types::LightType;

    let mut graph = SceneGraph::new();
    let clu = ClusterId(0);
    let red_spot = graph.insert_node(openkor_scene::SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "cl1".into(),
        raw_kind: 33,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 36.0),
        parent: None,
        slots: Vec::new(),
        kind: SceneNodeKind::Light {
            i136: 1,
            global_pass: false,
            light_kind: openkor_formats::b3d::B3dLightKind::Spot,
            pos: Vec3::ZERO,
            dir: Vec3::new(0.0, 1.0, -0.15),
            color: [1.0, 0.05, 0.002, 1.0],
            cone_inner: 0.6,
            cone_outer: 1.2,
            extra: [1.0, 0.1, 0.1],
            legacy_lamp: false,
        },
    });
    let beacon_space = graph.insert_node(openkor_scene::SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "copclRedSpace".into(),
        raw_kind: 24,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        parent: None,
        slots: Vec::new(),
        kind: SceneNodeKind::Matrix {
            pose: openkor_scene::DynamicPoseSlot::snapped(Mat3x4::translation(Vec3::new(
                -0.4, 0.0, 2.1,
            ))),
            mode: openkor_scene::MatrixMode::Local,
        },
    });
    let mut parts = VehicleCarParts::default();
    parts.beacon_nodes[0] = Some((beacon_space, Vec3::new(-0.4, 0.0, 2.1)));
    parts.beacon_lights[0] = Some(red_spot);

    let visuals = VehicleVisuals::default();
    let world_mat = Mat3x4::translation(Vec3::new(10.0, 20.0, 0.0));
    let intact_low = VehicleLampGeometry {
        headlight_left: Vec3::new(-0.9, 3.0, 0.9),
        headlight_right: Vec3::new(0.9, 3.0, 0.9),
        headlight_size: 0.25,
        headlight_mode: 1,
        left_headlight_intact: true,
        right_headlight_intact: true,
        is_player: true,
    };
    let stop_locals = [Vec3::new(-0.85, -3.2, 0.8), Vec3::new(0.85, -3.2, 0.8)];
    let rev_locals = [Vec3::new(-0.6, -3.2, 0.8)];

    // 1. Intact low-beam + brake + reverse + police siren
    let lights = visuals.build_world_vehicle_lights_clustered(
        &graph,
        Some(&parts),
        None,
        &world_mat,
        true,
        Some(intact_low),
        &stop_locals,
        &rev_locals,
        true,
        true,
        true,
        true,
        0.5,
    );
    // 2 headlights + 2 brake + 1 reverse + 1 siren = 6 lights
    assert_eq!(lights.len(), 6);
    assert_eq!(lights[0].role, VehicleLightRole::HeadlightLeft);
    assert_eq!(lights[1].role, VehicleLightRole::HeadlightRight);
    assert_eq!(lights[0].light.kind, LightType::Spot);
    assert!(
        (lights[0].light.position[1] - 23.15).abs() < 1e-4,
        "headlight nudged +0.15 m forward"
    );
    assert!((lights[0].light.grazing_lift - 0.55).abs() < 1e-5);
    assert!(lights[0].light.direction[1] > 0.9 && lights[0].light.direction[2] < -0.05);
    assert!((lights[0].light.range - 75.0).abs() < 1e-4);
    // Brake lights
    assert_eq!(lights[2].role, VehicleLightRole::TailBrake);
    assert!((lights[2].light.range - 10.0).abs() < 1e-4);
    assert!(lights[2].light.diffuse[0] > 1.0 && lights[2].light.diffuse[1] < 0.2);
    assert!((lights[2].light.grazing_lift - 0.25).abs() < 1e-5);
    // Reverse light
    assert_eq!(lights[4].role, VehicleLightRole::Reverse);
    assert!((lights[4].light.range - 14.0).abs() < 1e-4);
    assert!(lights[4].light.diffuse[0] > 1.0 && lights[4].light.diffuse[2] > 1.0);
    // Siren spotlight
    assert_eq!(lights[5].role, VehicleLightRole::Siren);
    assert!((lights[5].light.grazing_lift - 0.28).abs() < 1e-5);

    // 2. Single broken lamp + high beam + subtle night taillights (brakes off)
    let one_broken_high = VehicleLampGeometry {
        headlight_mode: 2,
        right_headlight_intact: false,
        ..intact_low
    };
    let lights_hi = visuals.build_world_vehicle_lights_clustered(
        &graph,
        None,
        None,
        &world_mat,
        true,
        Some(one_broken_high),
        &stop_locals,
        &rev_locals,
        false,
        true,
        false,
        false,
        0.0,
    );
    // 1 surviving left headlight + 2 subtle night taillights = 3 lights
    assert_eq!(lights_hi.len(), 3);
    assert_eq!(lights_hi[0].role, VehicleLightRole::HeadlightLeft);
    assert!((lights_hi[0].light.range - 145.0).abs() < 1e-4);
    assert!(
        lights_hi[0].light.direction[2] > lights[0].light.direction[2],
        "high beam pitches flatter than low beam"
    );
    assert_eq!(lights_hi[1].role, VehicleLightRole::TailBrake);
    assert!(
        (lights_hi[1].light.range - 4.5).abs() < 1e-4,
        "night taillight range is 4.5 m"
    );

    // 3. Classic overhead spotlight helper stays preserved
    let classic_low = visuals.build_world_headlights(&world_mat, true, Some(intact_low), None);
    assert_eq!(classic_low.len(), 1);
    assert!(classic_low[0].position.z > 25.0 && classic_low[0].direction.z < -0.9);

    // 4. Hemisphere ambient & downward storm lightning directional pulse
    let (sky_day, ground_day) =
        compute_hemisphere_ambient([0.46, 0.56, 0.72], [0.52, 0.54, 0.58], false, false);
    assert!(sky_day[2] > ground_day[2] && ground_day[0] > 0.2 && ground_day[0] < sky_day[0]);
    let (sky_flash, ground_flash) =
        compute_hemisphere_ambient([0.1, 0.1, 0.1], [0.1, 0.1, 0.1], true, true);
    assert!(sky_flash[2] > 0.9 && sky_flash[2] > ground_flash[2]);

    assert!(build_storm_lightning_directional_light(false, None).is_none());
    let bolt = build_storm_lightning_directional_light(true, Some(Vec3::new(1.0, 0.0, 0.5)))
        .expect("lightning flash must emit downward directional light");
    assert_eq!(bolt.kind, LightType::Directional);
    assert!(
        bolt.direction[2] < -0.25,
        "lightning must point downward (z < 0): {:?}",
        bolt.direction
    );
}

#[test]
fn terrain_renderer_shadow_and_mirror_preserve_last_solid_trees() {
    let mut tiles = [
        alloc_terrain_tile(),
        alloc_terrain_tile(),
        alloc_terrain_tile(),
    ];
    for tile in &mut tiles {
        for cell in tile.iter_mut() {
            cell.height = 480.0; // above tree_min_height = 467.0
        }
    }
    let mut terrain = TerrainRenderer::from_decoded_tiles(tiles, TERRAIN_GRID_BOUNDS);
    let cam_pos = Vec3::new(3550.0, -4480.0, 485.0);

    // 1. Warmup guard (`update_solid_trees = false`) leaves `last_solid_trees` empty.
    terrain.update_main_camera_foliage(cam_pos, 0.0, [0.8, 0.8, 0.8], false);
    assert!(
        terrain.last_solid_trees.is_empty(),
        "warmup update_solid_trees=false must not populate last_solid_trees"
    );

    // 2. Main-camera foliage update (`update_solid_trees = true`) populates `last_solid_trees`.
    terrain.update_main_camera_foliage(cam_pos, 0.0, [0.8, 0.8, 0.8], true);
    let baseline = terrain.last_solid_trees.clone();
    assert!(
        !baseline.is_empty(),
        "main-camera foliage update on forested plateau must populate last_solid_trees"
    );

    // 3. Subsequent GPU shadow pass and mirror pass (at a completely different pose!) must NOT mutate `last_solid_trees`.
    let _guard = crate::LIB_GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(mut engine) = RenderEngine::new_offscreen(crate::RenderConfig {
        width: 64,
        height: 64,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 1.0,
        ..crate::RenderConfig::default()
    }) else {
        return;
    };
    engine.set_shadow_quality(crate::ShadowQuality::Low);
    let mut g = SceneGraph::new();
    let clu = g.add_empty_cluster("aa");
    let mut assets = SceneAssetBank::new();

    let id = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    engine.begin_shadow_cascade(0, &id);
    let shadow_tris = terrain
        .render_shadow_casters(
            &mut engine,
            &mut assets,
            &g,
            clu,
            Vec3::new(3800.0, -4200.0, 485.0),
            1.2,
            0.5,
            true,
            None,
        )
        .expect("terrain shadow casters must render");
    engine.end_shadow_cascade();
    assert!(
        shadow_tris > 0,
        "terrain shadow casters must emit triangles"
    );
    assert_eq!(
        terrain.last_solid_trees, baseline,
        "render_shadow_casters must never mutate last_solid_trees"
    );

    // Mirror pass (`use_cached_main_foliage = false`, shifted pose) must also leave `last_solid_trees` untouched.
    let mut mirror_cam = VisibilityCamera::default();
    mirror_cam.proj_mat.m[0] = -1.0;
    let ctx = WorldEmitterCamera {
        camera: &mirror_cam,
        camera_world_pos: Vec3::new(3900.0, -4100.0, 485.0),
        camera_yaw: 2.4,
        fog_scope: ScopedFogAmbient {
            fog_start: 100.0,
            fog_end: 500.0,
            fog_palette_idx: -1,
            ambient: [0.8, 0.8, 0.8],
        },
        global_lights: &[],
        frame_time_secs: 0.0,
        params: FrameRenderParams::full_target(64, 64),
    };
    terrain
        .render_terrain_and_foliage(&mut engine, &mut assets, &g, clu, &ctx, true, false, None)
        .expect("mirror terrain render");
    assert_eq!(
        terrain.last_solid_trees, baseline,
        "mirror render_terrain_and_foliage must never mutate last_solid_trees"
    );
}

#[test]
fn dynamic_reflections_suppress_legacy_mat_refl_road_planar_reflect() {
    let mut g = SceneGraph::new();
    let clu = g.add_empty_cluster("env");
    let base_spec = openkor_formats::scene_res::MaterialSpec::default();
    assert!(g.push_cluster_material(
        clu,
        openkor_scene::SceneMaterial {
            name: "mat_refl_road".to_owned(),
            spec: base_spec.clone(),
        },
    ));
    let mut assets = SceneAssetBank::new();

    // Dynamic reflections OFF: rain sets planar reflect > 0.0.
    let mut params = WeatherLiveParams {
        stillness: 1.0,
        reflections_enabled: true,
        dynamic_reflections_active: false,
        ..WeatherLiveParams::default()
    };
    let mut ov_off = openkor_scene::SceneOverrides::default();
    let _ = WeatherVisuals::populate_overrides(&g, &mut assets, &params, &mut ov_off);
    let mat_off = ov_off
        .materials
        .get(&(clu, 0))
        .expect("mat_refl_road override expected")
        .apply_to(&base_spec);
    assert!(
        mat_off.reflect > 0.15,
        "legacy mat_refl_road reflect should be active when dynamic reflections are off"
    );

    // Dynamic reflections ON: legacy planar sky-stretch is suppressed to 0.0.
    params.dynamic_reflections_active = true;
    let mut ov_on = openkor_scene::SceneOverrides::default();
    let _ = WeatherVisuals::populate_overrides(&g, &mut assets, &params, &mut ov_on);
    let mat_on = ov_on
        .materials
        .get(&(clu, 0))
        .expect("mat_refl_road override expected")
        .apply_to(&base_spec);
    assert_eq!(
        mat_on.reflect, 0.0,
        "legacy mat_refl_road planar reflect must be suppressed when dynamic reflections are active"
    );
}

#[test]
fn streetlamp_glow_cone_emitter_caps_filters_sorts_and_fades_near_camera() {
    use crate::{LightDesc, LightType, Vertex3D};
    let cam_pos = Vec3::new(0.0, 0.0, 2.0);
    let cam_right = Vec3::new(1.0, 0.0, 0.0);
    let cam_up = Vec3::new(0.0, 0.0, 1.0);

    let mut lamps = Vec::new();
    // 20 downward streetlamps at 10..105 m (16 within 85 m, 4 beyond 85 m).
    for i in 0..20usize {
        lamps.push(LightDesc {
            kind: LightType::Spot,
            position: [0.0, 10.0 + (i as f32) * 5.0, 8.0],
            direction: [0.0, 0.0, -1.0],
            diffuse: [1.0, 0.9, 0.7, 1.0],
            ambient: [0.0; 4],
            attenuation: [1.0, 0.05, 0.0],
            range: 30.0,
            falloff: 1.0,
            theta: 0.4,
            phi: 1.0,
            grazing_lift: 0.0,
            shadow_slot: -1,
            shadow_strength: 0.0,
        });
    }
    // 2 upward spotlights (must be excluded).
    for i in 0..2usize {
        lamps.push(LightDesc {
            kind: LightType::Spot,
            position: [2.0, 12.0 + (i as f32) * 4.0, 1.0],
            direction: [0.0, 0.0, 1.0],
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [0.0; 4],
            attenuation: [1.0, 0.05, 0.0],
            range: 25.0,
            falloff: 1.0,
            theta: 0.4,
            phi: 1.0,
            grazing_lift: 0.0,
            shadow_slot: -1,
            shadow_strength: 0.0,
        });
    }
    // 2 eligible point streetlamps close to camera.
    for i in 0..2usize {
        lamps.push(LightDesc {
            kind: LightType::Point,
            position: [5.0, 8.0 + (i as f32) * 3.0, 8.0],
            direction: [0.0, 0.0, 0.0],
            diffuse: [0.9, 0.95, 1.0, 1.0],
            ambient: [0.0; 4],
            attenuation: [1.0, 0.05, 0.0],
            range: 25.0,
            falloff: 1.0,
            theta: 0.0,
            phi: 0.0,
            grazing_lift: 0.0,
            shadow_slot: -1,
            shadow_strength: 0.0,
        });
    }

    // Clear dry day (`intensity = 0.0`) emits zero vertices.
    let mut verts_clear = Vec::new();
    let count_clear = VehicleVisuals::append_streetlamp_glow_cone_quads(
        &lamps,
        cam_pos,
        cam_right,
        cam_up,
        0.0,
        &mut verts_clear,
    );
    assert_eq!(count_clear, 0);
    assert!(verts_clear.is_empty());

    // Rainy night caps at <= 16 nearest eligible lamps within 85 m, deterministically sorted.
    let mut verts_a = Vec::new();
    let mut verts_b = Vec::new();
    let count_a = VehicleVisuals::append_streetlamp_glow_cone_quads(
        &lamps,
        cam_pos,
        cam_right,
        cam_up,
        0.85,
        &mut verts_a,
    );
    let count_b = VehicleVisuals::append_streetlamp_glow_cone_quads(
        &lamps,
        cam_pos,
        cam_right,
        cam_up,
        0.85,
        &mut verts_b,
    );
    assert_eq!(count_a, 16);
    assert_eq!(count_a, count_b);
    assert_eq!(verts_a, verts_b);
    assert!(verts_a.len() <= 16 * 4 * 6);

    // Upward-only spotlight list emits 0 cones.
    let upward_only = &lamps[20..22];
    let mut verts_up = Vec::new();
    assert_eq!(
        VehicleVisuals::append_streetlamp_glow_cone_quads(
            upward_only,
            cam_pos,
            cam_right,
            cam_up,
            0.9,
            &mut verts_up,
        ),
        0
    );
    assert!(verts_up.is_empty());

    // Near-camera vehicle cone fades smoothly when camera sits right inside the cone.
    let mut tbl = openkor_scene::VehGlowTable::new();
    let mut far_v = Vec::new();
    let mut near_v = Vec::new();
    assert!(VehicleVisuals::append_veh_glow_cone_quads(
        &mut tbl,
        1,
        0,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 0.0),
        openkor_scene::GlowConeMode::NarrowLong,
        cam_right,
        cam_up,
        Some(Vec3::new(0.0, 50.0, 1.0)),
        [1.0, 0.97, 0.88],
        0.9,
        None,
        &mut far_v,
    ));
    tbl.clear();
    let _ = VehicleVisuals::append_veh_glow_cone_quads(
        &mut tbl,
        1,
        0,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 0.0),
        openkor_scene::GlowConeMode::NarrowLong,
        cam_right,
        cam_up,
        Some(Vec3::new(0.0, 1.5, 1.0)),
        [1.0, 0.97, 0.88],
        0.9,
        None,
        &mut near_v,
    );
    let max_a = |vs: &[Vertex3D]| vs.iter().map(|v| v.color[3]).max().unwrap_or(0);
    assert!(
        max_a(&near_v) < max_a(&far_v),
        "near-camera headlight cone must attenuate smoothly: near={} far={}",
        max_a(&near_v),
        max_a(&far_v)
    );
}
